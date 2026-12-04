"""Chat with every toolset behind an mcp-toolsets index URL.

Point ``mcp-agent`` at an index root (anything serving a ``connections`` map
shaped like the index's) or directly at a single MCP endpoint;
it loads every server's tools and lets a chat model drive them in an
interactive chat.

The model is provider-agnostic and no provider ships by default: pick one by
setting ``PROVIDER_MODEL`` to a ``provider:model`` string for LangChain's
``init_chat_model`` (e.g. ``openai:gpt-4o-mini``,
``anthropic:claude-3-5-haiku-latest``) and installing that provider's package
(``uv add langchain-openai``). ``PROVIDER_API_KEY`` (the chosen provider's key)
and ``PROVIDER_MODEL`` are read from the environment or a ``.env`` file.

**Session state is on.** Large tool values are kept out of the model's context
by :mod:`mcp_state` — captured into ``tool_state`` on the way back, injected
into the tools that take them on the way out (see ``docs/SESSION-STATE.md``).
Set ``MCP_AGENT_STATE=0`` to build the plain agent instead: no capture, no
injection, every value through the transcript as before.

**The agent can ask.** The ``interrupt`` tool (see :mod:`mcp_agent.interrupt_gate`)
stops the run on a question with options, and the answer returns as that
tool's result. Set ``MCP_AGENT_INTERRUPT_GATE=0`` to leave the tool out.

**Conversations are checkpointed**, so a caller keeps a ``thread_id`` rather
than a message list, and both the transcript and ``tool_state`` persist under
it. ``MCP_AGENT_CHECKPOINT`` selects the store: ``memory`` (the default — fine
for local dev, demos and a single-replica deployment) or a PostgreSQL URL for
anything that has to survive a restart or run more than one replica. A caller
embedding this can pass any LangGraph checkpointer to :func:`build_agent`
instead.
"""

import asyncio
import os
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AsyncExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Annotated, Any, NamedTuple, cast

import httpx
import httpx2
import typer
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.chat_models import init_chat_model
from langchain.mcp import MCPAdapter, as_langchain_tool
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from mcp.client.streamable_http import create_mcp_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import Tool as MCPToolSpec
from pydantic import Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape

from mcp_agent.interrupt_gate import (
    INTERRUPT_GATE_PROMPT,
    MAX_OPTIONS,
    MIN_OPTIONS,
    TOOL_NAME,
    make_interrupt_gate,
    options_of,
    response_from_reply,
)
from mcp_agent.history import CheckpointHistory
from mcp_agent.host import for_model
from mcp_agent.interrupted_tool_calls import repair_interrupted_tool_calls
from mcp_agent.interrupts import CANCELLED, PendingInterrupt, pending, turn_input
from mcp_agent.model_retry import RetrySettings, model_retry
from mcp_agent.run_lock import (
    DeferredRunLock,
    InProcessRunLock,
    PostgresRunLock,
    RunLock,
)
from mcp_state import (
    SESSION_STATE_PROMPT,
    StateCaptureMiddleware,
    bind_all_injected,
    describe_receipt,
    make_inspect_state,
    owners,
    publications,
    receipts_of,
    state_keys,
    with_server_name,
)
from mcp_state.state import TOOL_STATE_KEY, StateEntry

# How to set PROVIDER_MODEL when it is missing; shown in the error message.
PROVIDER_HELP = (
    "Set PROVIDER_MODEL (e.g. openai:gpt-4o-mini) and PROVIDER_API_KEY in the "
    "environment or .env, and install the provider package "
    "(e.g. uv add langchain-openai)."
)
# The demo agent's own instruction, free of any session-state vocabulary — it
# is all the plain (MCP_AGENT_STATE=0) agent gets, since a prompt describing
# notes that never appear would only mislead the model.
BASE_PROMPT = (
    "You are a helpful assistant with tools from one or more MCP toolsets. "
    "Use them whenever they can ground your answer; otherwise answer directly."
)
# What the state-wired agent runs with: the instruction above plus the
# host-agnostic fragment explaining breadcrumbs, @state:<key> handles,
# host-filled parameters, inspect_state, and the provenance the state notes
# record. A host's own prompt gets the fragment from `with_session_state`.
SYSTEM_PROMPT = f"{BASE_PROMPT}\n\n{SESSION_STATE_PROMPT}"


@dynamic_prompt
def todays_date(request: ModelRequest) -> str:
    """Append today's date to the system prompt on every model call.

    Without it, a model whose training ends before today treats recent data
    as the future. Not baked into the prompt: the agent is built once per
    process, and a server runs for days, so a date read at build time goes
    stale after midnight.
    """
    today = datetime.now(UTC).date()
    return (
        f"{request.system_prompt or ''}\n\n"
        f"Today's date is {today.isoformat()} ({today:%A}, UTC)."
    )


app = typer.Typer(no_args_is_help=True, help=__doc__)
console = Console()


@app.callback()
def _root() -> None:
    """Keep ``chat`` an explicit subcommand (and leave room for more).

    Typer collapses a group down to its one command when only one is left, so
    without this ``mcp-agent chat <url>`` would parse ``chat`` as the URL.
    """


class AgentSettings(BaseSettings):
    """Agent configuration, validated from the environment or a .env file.

    The CLI takes the URL and model as arguments, and ``mcp_agent_api.app``
    reads all three fields from here. ``PROVIDER_MODEL`` and
    ``PROVIDER_API_KEY`` are both required: there is no default provider, and
    ``PROVIDER_API_KEY`` is passed straight to ``init_chat_model``.

    ``extra="allow"`` so credential headers named only by the connected
    toolsets (``X_DEMO_TOKEN`` and friends) survive from a ``.env`` into
    ``model_extra``, where :func:`resolve_credentials` reads them.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="allow")

    provider_api_key: SecretStr
    provider_model: str
    mcp_url: str = "http://localhost:8000/mcp"


class StateSettings(BaseSettings):
    """Whether the agent keeps large tool values out of the model's context.

    Its own settings class, not a field on :class:`AgentSettings`, because
    :func:`build_agent` is also called by hosts that never construct
    ``AgentSettings`` and so have no ``provider_api_key`` to satisfy it.

    On by default: an agent driving toolsets that declare what they publish
    should use those declarations, and the failure mode of leaving it off is
    silent — a large value burns context on every subsequent turn and nothing
    reports it. ``MCP_AGENT_STATE=0`` opts out, for a host that renders tool
    results straight from the transcript or wires its own middleware.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    mcp_agent_state: bool = True


class InterruptGateSettings(BaseSettings):
    """Whether the agent gets the ``interrupt`` tool, and the limits it works to.

    On by default: a model with no way to ask either guesses or writes the
    question into its answer, and neither fails loudly.
    ``MCP_AGENT_INTERRUPT_GATE=0`` opts out, for a host with no client able to
    show a question.

    ``MCP_AGENT_INTERRUPT_GATE_MIN_OPTIONS`` and
    ``MCP_AGENT_INTERRUPT_GATE_MAX_OPTIONS`` set how many options one question
    may offer, for a client that draws them in a narrower space or takes a
    longer list. The tool description states the limits in force.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    mcp_agent_interrupt_gate: bool = True
    mcp_agent_interrupt_gate_min_options: int = Field(default=MIN_OPTIONS, ge=1)
    mcp_agent_interrupt_gate_max_options: int = Field(default=MAX_OPTIONS, ge=1)

    @model_validator(mode="after")
    def _max_holds_the_minimum(self) -> "InterruptGateSettings":
        if (
            self.mcp_agent_interrupt_gate_max_options
            < self.mcp_agent_interrupt_gate_min_options
        ):
            raise ValueError(
                "MCP_AGENT_INTERRUPT_GATE_MAX_OPTIONS is below "
                "MCP_AGENT_INTERRUPT_GATE_MIN_OPTIONS"
            )
        return self


def with_interrupt_gate_prompt(prompt: str, interrupt_gate: bool) -> str:
    """``prompt``, with
    :data:`~mcp_agent.interrupt_gate.INTERRUPT_GATE_PROMPT` where the tool is.

    A prompt telling the model to call a tool it does not have would only make
    it try.
    """
    return f"{prompt}\n\n{INTERRUPT_GATE_PROMPT}" if interrupt_gate else prompt


def with_interrupt_gate(
    extra_tools: Sequence[BaseTool], checkpointer: BaseCheckpointSaver | None
) -> list[BaseTool]:
    """``extra_tools`` with the ``interrupt`` tool added, where it can work.

    Not added without a checkpointer, because ``interrupt()`` raises without
    one; and not added twice, so a host passing its own ``interrupt`` tool keeps
    it. The option limits come from :class:`InterruptGateSettings`.
    """
    tools = list(extra_tools)
    if checkpointer is None or any(tool.name == TOOL_NAME for tool in tools):
        return tools
    limits = InterruptGateSettings()
    return [
        *tools,
        make_interrupt_gate(
            limits.mcp_agent_interrupt_gate_min_options,
            limits.mcp_agent_interrupt_gate_max_options,
        ),
    ]


#: ``MCP_AGENT_CHECKPOINT`` value selecting the in-process store.
MEMORY_CHECKPOINT = "memory"

#: URL schemes understood as "a PostgreSQL checkpointer". Matched explicitly so
#: a typo'd value fails with a list of what is supported, rather than being
#: handed to a driver as a DSN and failing somewhere less legible.
POSTGRES_SCHEMES = ("postgres://", "postgresql://")


def checkpoint_target(value: str) -> str:
    """Validate a ``MCP_AGENT_CHECKPOINT`` value, returning it stripped.

    Pure and I/O-free, so it can run before anything is started — which is the
    point: "that is not a checkpointer" is a startup error, and separating it
    from "the database did not answer" means the two fail in the places they
    can actually be reported.
    """
    target = value.strip()
    if target == MEMORY_CHECKPOINT or target.startswith(POSTGRES_SCHEMES):
        return target
    raise ValueError(
        f"MCP_AGENT_CHECKPOINT={target!r} is not a checkpointer: use "
        f"{MEMORY_CHECKPOINT!r} or a URL starting with "
        f"{' / '.join(POSTGRES_SCHEMES)}."
    )


class LimitSettings(BaseSettings):
    """Caps on what one turn takes in and writes. Unset, there are none.

    ``MCP_AGENT_MAX_MESSAGE_CHARS`` is the longest user message ``POST /runs``
    accepts; a longer one is refused with ``413`` before the model sees it.
    Characters, not tokens, so the check needs no tokenizer and is the same
    for every provider.

    ``MCP_AGENT_MAX_TOKENS`` is the most the model may write in one call,
    passed to ``init_chat_model`` as ``max_tokens``. It caps every call, the
    tool-calling steps included, so size it for the longest answer. An answer
    that reaches it stops mid-sentence.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    mcp_agent_max_message_chars: int | None = Field(default=None, ge=1)
    mcp_agent_max_tokens: int | None = Field(default=None, ge=1)


class ModelSettings(BaseSettings):
    """How the model is asked to work, beside which model it is.

    ``PROVIDER_REASONING_EFFORT`` is how hard a reasoning model thinks before
    it answers, passed to the model as ``reasoning_effort``, for a provider
    whose API takes one. Which levels are valid is the provider's to say, so
    the value goes as written; ``low``, ``medium`` and ``high`` are common.
    Unset, nothing is sent and the model keeps its own default. A model that
    always reasons can take minutes per answer at its default.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    provider_reasoning_effort: str = ""


def model_options(
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """The ``init_chat_model`` arguments beside the model and its key.

    Each one left as ``None`` comes from the environment: ``max_tokens`` from
    :class:`LimitSettings`, ``reasoning_effort`` from :class:`ModelSettings`,
    ``timeout`` from :class:`~mcp_agent.model_retry.RetrySettings`.
    One that is unset is left out rather than passed as ``None``: a provider
    whose own default is a number (Anthropic's ``max_tokens`` is) may not take
    ``None``. A host building its own model passes these to
    ``init_chat_model`` to be configured the way :func:`build_agent` is.
    """
    if max_tokens is None:
        max_tokens = LimitSettings().mcp_agent_max_tokens
    if reasoning_effort is None:
        reasoning_effort = ModelSettings().provider_reasoning_effort
    if timeout is None:
        timeout = RetrySettings().mcp_agent_model_timeout
    options: dict[str, Any] = {"timeout": timeout}
    if max_tokens:
        options["max_tokens"] = max_tokens
    if reasoning_effort:
        options["model_kwargs"] = {"reasoning_effort": reasoning_effort}
    return options


class CheckpointSettings(BaseSettings):
    """Where conversation state is kept.

    ``memory`` (the default) holds threads in the process: everything is lost
    on restart and a second replica knows nothing of the first, which is fine
    for local dev, demos, and a single-replica deployment nobody expects to
    resume. A PostgreSQL URL survives both, and needs the
    ``[checkpointing-postgres]`` extra.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    mcp_agent_checkpoint: str = MEMORY_CHECKPOINT


class Checkpointing:
    """Owns one checkpointer and whatever it holds open.

    A checkpointer is *process*-scoped, not agent-scoped: a host may build an
    agent per session and again on every model change, and a Postgres saver
    owns a connection pool, so building one per agent would open pools without
    bound. Conversations are kept apart by ``thread_id``, never by separate
    savers.

    That scope is a lifetime, not a global — this is an object an entry point
    creates, holds for as long as it serves turns, and closes. Use it as an
    async context manager where there is a scope to hang it on::

        async with Checkpointing() as checkpointing:
            built = await build_agent(url, model, key,
                                      checkpointer=await checkpointing.saver())

    A framework that owns the process instead, with callbacks hanging off a
    module rather than a scope, can hold one and drive :meth:`open` /
    :meth:`aclose` from its startup and shutdown hooks.

    ``target`` defaults to ``MCP_AGENT_CHECKPOINT``. The value is only read
    when a saver is actually built, so constructing this is free and cannot
    fail on a misconfigured environment.
    """

    def __init__(self, target: str | None = None) -> None:
        self._target = target
        self._saver: BaseCheckpointSaver | None = None
        self._lock: RunLock | None = None
        self._resources = AsyncExitStack()

    async def saver(self) -> BaseCheckpointSaver:
        """The checkpointer, built on first use and reused after."""
        if self._saver is None:
            self._saver = await self._build()
        return self._saver

    def validate(self) -> str:
        """Check the configured target without opening anything.

        For an entry point that wants a bad value to fail before it starts
        serving. The alternative is a chat that greets the user and then fails
        the moment they say anything.
        """
        return checkpoint_target(
            self._target
            if self._target is not None
            else CheckpointSettings().mcp_agent_checkpoint
        )

    async def _build(self) -> BaseCheckpointSaver:
        target = self.validate()
        if target == MEMORY_CHECKPOINT:
            return InMemorySaver()
        return await self._postgres(target)

    async def _postgres(self, url: str) -> BaseCheckpointSaver:
        """A Postgres saver held open until this object is closed.

        ``from_conn_string`` is an async context manager owning a connection
        pool, and the agent needs it for as long as it serves turns — hence
        the exit stack, rather than a ``with`` block that would close the pool
        before the first message arrived.
        """
        try:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        except ImportError:
            raise RuntimeError(
                "MCP_AGENT_CHECKPOINT names a PostgreSQL URL but the driver is "
                "not installed. Add the extra: "
                "mcp-toolsets-runtime[checkpointing-postgres]."
            ) from None
        saver = await self._resources.enter_async_context(
            AsyncPostgresSaver.from_conn_string(url)
        )
        await saver.setup()  # idempotent: creates the checkpoint tables if absent
        return saver

    def run_lock(self) -> RunLock:
        """The run lock matching this checkpointer (see :mod:`mcp_agent.run_lock`).

        :class:`~mcp_agent.run_lock.InProcessRunLock` for the in-memory target,
        :class:`~mcp_agent.run_lock.PostgresRunLock` for a PostgreSQL URL. The
        target is read on the lock's first use.
        """
        return DeferredRunLock(self._run_lock)

    async def _run_lock(self) -> RunLock:
        if self._lock is None:
            target = self.validate()
            self._lock = (
                InProcessRunLock()
                if target == MEMORY_CHECKPOINT
                else PostgresRunLock(target)
            )
        return self._lock

    async def open(self) -> BaseCheckpointSaver:
        """Build the saver eagerly, so a bad DSN fails at startup not mid-chat."""
        return await self.saver()

    async def aclose(self) -> None:
        """Release the connection pool and the lock's connection, if opened."""
        await self._resources.aclose()
        self._resources = AsyncExitStack()
        self._saver = None
        if isinstance(self._lock, PostgresRunLock):
            await self._lock.aclose()
        self._lock = None

    async def __aenter__(self) -> "Checkpointing":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


def new_thread_id() -> str:
    """A fresh conversation id. One per CLI run, one per web session."""
    return uuid.uuid4().hex


def connections_from(url: str, payload: Any) -> dict[str, Any]:
    """Extract an index payload's connections map, else treat url as one server."""
    if isinstance(payload, dict) and isinstance(payload.get("connections"), dict):
        return payload["connections"]
    return {"server": {"transport": "streamable_http", "url": url}}


def credential_headers_from(payload: Any) -> dict[str, list[str]] | None:
    """Per-toolset credential header names from an index payload.

    ``None`` means the payload was not an index (a direct single-server URL),
    so no declarations are available.
    """
    if not (isinstance(payload, dict) and isinstance(payload.get("toolsets"), list)):
        return None
    return {
        entry["name"]: [
            header.lower() for header in entry.get("credential_headers", [])
        ]
        for entry in payload["toolsets"]
        if isinstance(entry, dict) and entry.get("name")
    }


# Connection failures an agent should report rather than crash on.
CONNECT_ERRORS = (httpx.HTTPError, httpx2.HTTPError, OSError, MCPError)


def first_leaf(error: BaseException) -> BaseException:
    """Unwrap (possibly nested) ExceptionGroups to the first real exception."""
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


def connect_failure(error: BaseException) -> BaseException | None:
    """The connection failure behind ``error``, or ``None`` if it is not one.

    fastmcp reports a connection that never came up as a bare ``RuntimeError``
    (``Client failed to connect: ...``) with the transport's own exception as
    its ``__cause__`` — anything that is not an HTTP status or an MCP error
    gets that wrapping, so a refused port arrives as ``RuntimeError`` and no
    ``except`` on the transport's types sees it. Read the cause, and report
    that: it is the one naming the port.
    """
    leaf = first_leaf(error)
    if isinstance(leaf, CONNECT_ERRORS):
        return leaf
    if isinstance(leaf, RuntimeError) and isinstance(leaf.__cause__, CONNECT_ERRORS):
        return leaf.__cause__
    return None


def connect_error_hint(url: str) -> str:
    """A nudge for the most common misconfiguration: a missing /mcp path."""
    if url.rstrip("/").endswith("/mcp"):
        return ""
    return (
        " Hint: single-toolset servers serve MCP under /mcp "
        "(e.g. http://localhost:8000/mcp); only an index is served at the root."
    )


def health_url_for(url: str) -> str | None:
    """Derive a direct MCP endpoint's sibling /health URL, if there is one."""
    base = url.rstrip("/")
    return base.removesuffix("/mcp") + "/health" if base.endswith("/mcp") else None


async def single_server_credential_headers(
    client: httpx.AsyncClient, url: str
) -> dict[str, list[str]] | None:
    """Ask a direct MCP endpoint's /health which credential headers it reads.

    Returns ``None`` when there is no health route or it doesn't advertise
    credentials (e.g. a non-mcp-toolsets server).
    """
    health_url = health_url_for(url)
    if health_url is None:
        return None
    try:
        health = (await client.get(health_url)).json()
        headers = health.get("credential_headers")
    except (httpx.HTTPError, ValueError, AttributeError):
        return None
    if not isinstance(headers, list):
        return None
    return {"server": [str(header).lower() for header in headers]}


async def fetch_connections(
    url: str,
) -> tuple[dict[str, Any], dict[str, list[str]] | None]:
    """Resolve a URL to a connections map plus credential needs."""
    async with httpx.AsyncClient(follow_redirects=True, timeout=10.0) as client:
        try:
            payload = (await client.get(url)).json()
        except (httpx.HTTPError, ValueError):
            payload = None
        connections = connections_from(url, payload)
        required = credential_headers_from(payload)
        if required is None:
            required = await single_server_credential_headers(client, url)
    return connections, required


_credentials: ContextVar[dict[str, str] | None] = ContextVar(
    "user_credentials", default=None
)


@contextmanager
def user_credentials(headers: dict[str, str] | None) -> Iterator[None]:
    """Provide the calling user's credential headers for the duration.

    This is how an agent passes a user's secrets to the tools without the
    model ever seeing them: they ride the MCP transport, not the conversation.
    The agent is built once; wrap each turn (``run_turn``) in this and the
    tool calls made inside read the values at request time, so one long-lived
    agent serves many users with different credentials.
    """
    token = _credentials.set(headers)
    try:
        yield
    finally:
        _credentials.reset(token)


def credential_client_factory(allowed: list[str] | None) -> Any:
    """Build an httpx client factory injecting the current user's credentials.

    Only headers named in ``allowed`` (the toolset's advertised declaration)
    are injected, so unrelated toolsets never receive them; ``None`` means no
    declaration was discoverable (a server the user pointed at directly) and
    every provided header is sent.
    """
    wanted = None if allowed is None else {header.lower() for header in allowed}

    def factory(
        headers: dict[str, str] | None = None,
        timeout: httpx2.Timeout | None = None,
        auth: httpx2.Auth | None = None,
        **transport_options: Any,
    ) -> httpx2.AsyncClient:
        """Build the client for one connection attempt.

        ``**transport_options`` absorbs what the caller sets on the client
        itself rather than on the MCP session — fastmcp passes
        ``follow_redirects``. ``create_mcp_http_client`` takes none of them,
        and the SDK stopped reading ``follow_redirects`` off a supplied client
        in 2.2.0 (it follows same-origin redirects and no others regardless),
        so dropping them changes nothing about the requests that go out. The
        parameter is here so a new one does not break the connection.
        """
        provided = _credentials.get() or {}
        send = {
            header: value
            for header, value in provided.items()
            if wanted is None or header.lower() in wanted
        }
        return create_mcp_http_client(
            headers={**(headers or {}), **send}, timeout=timeout, auth=auth
        )

    return factory


def with_credential_support(
    connections: dict[str, Any], required: dict[str, list[str]] | None
) -> dict[str, Client]:
    """A client per connection, injecting per-user credentials at call time.

    The transport is constructed here rather than left to ``Client(url)``
    because the credential factory has to be handed to it: that factory is
    what turns the credentials a caller supplied for this turn into headers on
    the outbound request, for the headers a toolset declared and no others.

    List tools from these with :func:`list_tools`, not ``MCPAdapter``: see
    there for why a tool must not call through a shared client. Each client is
    still armed the way ``MCPAdapter`` arms one, so a tool that asks the user a
    question (MCP elicitation) pauses the run on a LangGraph interrupt instead
    of failing the call.
    """
    # ``.client`` is typed for a group of clients too; one in is one out.
    return {
        name: cast(
            Client,
            MCPAdapter(
                Client(
                    StreamableHttpTransport(
                        connection["url"],
                        headers=connection.get("headers"),
                        httpx_client_factory=credential_client_factory(
                            None if required is None else required.get(name, [])
                        ),
                    )
                )
            ).client,
        )
        for name, connection in connections.items()
    }


def _on_its_own_session(tool: BaseTool, spec: MCPToolSpec, client: Client) -> BaseTool:
    """``tool`` with each call made through a fresh client of ``client``'s shape."""

    async def call(**arguments: Any) -> Any:
        # Built on a connected client: whether a call can pause on an
        # elicitation is decided when the tool is built, from the protocol
        # version the client negotiated, and a client that has not connected
        # has none.
        fresh = client.new()
        async with fresh:
            built = await as_langchain_tool(spec, fresh)
            return await cast(Any, built).coroutine(**arguments)

    return tool.model_copy(update={"coroutine": call})


async def list_tools(client: Client) -> list[BaseTool]:
    """The server's tools as LangChain tools, each call on a session of its own.

    ``MCPAdapter(client).list_tools()`` builds tools that call through the one
    client they were listed from, and a fastmcp client is reentrant: a call
    that starts while another is in flight joins that session instead of
    opening its own. The session's HTTP client was built by
    :func:`credential_client_factory` when the session connected, with the
    credentials of whoever connected it — so a second user's call, overlapping
    the first's, would go out carrying the first user's headers. Each call
    here opens a client of its own (``Client.new``: the same transport, no
    session), so its headers are read for its own turn.
    """
    async with client:
        listed = await client.list_tools()
        tools = [await as_langchain_tool(spec, client) for spec in listed]
    return [
        _on_its_own_session(tool, spec, client)
        for tool, spec in zip(tools, listed, strict=True)
    ]


def credential_env_var(header: str) -> str:
    """Env var a credential header falls back to (``x-demo-token`` -> ``X_DEMO_TOKEN``)."""
    return header.upper().replace("-", "_")


def headers_from_flags(flags: list[str]) -> dict[str, str]:
    """Parse repeated ``--header NAME=VALUE`` options into a header map.

    Names are lowercased to match the toolsets' advertised (lowercase)
    declarations; a later flag wins over an earlier one for the same name.
    """
    parsed: dict[str, str] = {}
    for flag in flags:
        name, sep, value = flag.partition("=")
        name = name.strip().lower()
        if not sep or not name:
            raise typer.BadParameter(
                f"expected NAME=VALUE, got {flag!r}", param_hint="--header"
            )
        parsed[name] = value
    return parsed


def resolve_credentials(
    required: dict[str, list[str]] | None,
    flags: dict[str, str],
    dotenv_extra: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Resolve credential headers from explicit flags, then the environment.

    A flag always wins. For each header a connected toolset advertises
    (``required``) and no flag supplied, the matching env var (see
    :func:`credential_env_var`) is used when set — the real process
    environment first, then ``dotenv_extra``, so an exported variable beats a
    ``.env`` one. ``dotenv_extra`` takes ``BaseSettings.model_extra``, whose
    keys are lower-cased.

    Flags naming headers no toolset declared still pass through: with a direct
    URL ``required`` is ``None`` and the per-toolset gate in
    :func:`credential_client_factory` forwards everything anyway.
    """
    resolved = dict(flags)
    for header in {name for names in (required or {}).values() for name in names}:
        if header in resolved:
            continue
        var = credential_env_var(header)
        value = os.environ.get(var) or (dotenv_extra or {}).get(var.lower())
        if value:
            resolved[header] = str(value)
    return resolved


def receipt_lines(arguments: dict[str, Any], result: BaseMessage | None) -> list[str]:
    """What a printed tool call shows as a handle, resolved to what it named.

    The argument above reads ``@state:raster-ops/clip/aoi``; this says which
    tool published that and confirms the key existed. One line each, or none
    for a tool that took nothing from state.
    """
    received = receipts_of(getattr(result, "artifact", None))
    return [
        describe_receipt(parameter, receipt)
        for parameter, receipt in sorted(received.items())
    ]


def with_session_state(
    model: Any,
    tools: list[BaseTool],
    checkpointer: BaseCheckpointSaver | None = None,
    system_prompt: str | None = None,
    extra_tools: Sequence[BaseTool] = (),
    middleware: Sequence[Any] = (),
    interrupt_gate: bool = True,
    state_prompt: str | None = SESSION_STATE_PROMPT,
) -> Any:
    """Build the agent with :mod:`mcp_state` wired in.

    The three pieces are interdependent and all three are needed (the pattern
    ``docs/CONSUMING.md`` documents for anyone assembling their own agent): the
    middleware brings the ``tool_state`` namespace and captures into it,
    ``bind_all_injected`` reads back out of it, and ``inspect_state`` lets the
    model read a value it was only told the key of.

    ``system_prompt``, ``extra_tools`` and ``middleware`` are the seams a host
    with its own prompt, its own local tools, or its own callbacks builds on.
    ``state_prompt`` is appended to a host's ``system_prompt``, since this
    function always wires the machinery it describes. It defaults to
    :data:`mcp_state.SESSION_STATE_PROMPT`; a host with its own wording for
    state passes that, or ``None`` to append nothing. A prompt that already
    contains it is left as is, so a host that appended it itself does not
    get it twice.
    ``extra_tools`` are added as given — they are the host's own, not MCP
    tools, so they are neither bound to session state nor checked against it.
    ``middleware`` runs after :class:`~mcp_state.StateCaptureMiddleware`.
    :data:`~mcp_agent.interrupted_tool_calls.repair_interrupted_tool_calls` is
    always wired in, between the two, so a thread a cancelled run left with an unanswered tool call
    heals on its next turn instead of failing at the provider from then on.
    So is :class:`~mcp_agent.model_retry.RetryModel`, unless
    ``MCP_AGENT_MODEL_RETRIES`` is ``0``: a busy or stalled provider is asked
    again before the run fails.

    ``interrupt_gate`` adds the ``interrupt`` tool (see
    :mod:`mcp_agent.interrupt_gate`), only when there is a ``checkpointer`` to
    hold the paused run. Left as ``None``, ``system_prompt`` is
    :data:`SYSTEM_PROMPT`, with
    :data:`~mcp_agent.interrupt_gate.INTERRUPT_GATE_PROMPT` appended when the
    tool is added.

    A ``checkpointer`` does double duty. Besides holding the conversation, it
    is what ``inspect_state`` reads a key's *earlier* values out of — session
    state keeps one value per key, so without it a model asked to compare a
    result with the one it found two turns ago can only compare the current
    value with itself. See :class:`mcp_agent.history.CheckpointHistory`.
    """
    published = publications(tools)
    if system_prompt is None:
        system_prompt = with_interrupt_gate_prompt(
            f"{BASE_PROMPT}\n\n{state_prompt}" if state_prompt else BASE_PROMPT,
            interrupt_gate and checkpointer is not None,
        )
    elif state_prompt and state_prompt not in system_prompt:
        system_prompt = f"{system_prompt}\n\n{state_prompt}"
    return create_agent(
        model,
        [
            *bind_all_injected(for_model(tools)),
            make_inspect_state(
                state_keys(published),
                # Only where there is a past to read. A key holds one value, so
                # a model comparing what a tool found earlier with what it
                # finds now has nothing to compare against unless the
                # conversation is being kept — and where it is, the saver in
                # hand is the whole of what that takes.
                CheckpointHistory(checkpointer) if checkpointer else None,
            ),
            *(
                with_interrupt_gate(extra_tools, checkpointer)
                if interrupt_gate
                else extra_tools
            ),
        ],
        system_prompt=system_prompt,
        middleware=[
            StateCaptureMiddleware(published, owners=owners(tools)),
            repair_interrupted_tool_calls,
            *model_retry(),
            *middleware,
        ],
        checkpointer=checkpointer,
    )


class BuiltAgent(NamedTuple):
    """An agent and what it was built from.

    ``tools`` are as loaded, *before* binding — a UI reads each tool's
    ``_meta`` off these, and binding is an agent-side concern. ``required`` is
    the per-toolset
    credential-header declaration discovered along with the connections, or
    ``None`` for a direct URL that advertised none; a caller resolving
    credentials wants the same declaration the agent was wired with, rather
    than a second lookup that could disagree with it.
    """

    agent: Any
    connections: dict[str, Any]
    tools: list[BaseTool]
    required: dict[str, list[str]] | None


async def build_agent(
    url: str,
    model: str,
    api_key: SecretStr,
    session_state: bool | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    system_prompt: str | None = None,
    extra_tools: Sequence[BaseTool] = (),
    middleware: Sequence[Any] = (),
    interrupt_gate: bool | None = None,
    max_tokens: int | None = None,
    state_prompt: str | None = SESSION_STATE_PROMPT,
    reasoning_effort: str | None = None,
) -> BuiltAgent:
    """Discover the servers behind ``url`` and build a tool-calling agent.

    Built once per process/session: per-user credentials are not baked in but
    read from :func:`user_credentials` on every tool call. ``model`` is a
    ``provider:model`` string for :func:`init_chat_model` and ``api_key`` is
    that provider's key, so the agent is provider-agnostic.

    ``session_state`` keeps large tool values out of the model's context; it
    defaults to :class:`StateSettings` (``MCP_AGENT_STATE``, on unless set
    otherwise). Pass it explicitly to ignore the environment.

    ``checkpointer`` is where conversations live, keyed by ``thread_id``. Any
    LangGraph saver does — pass a configured ``AsyncPostgresSaver`` (or your
    own) and this makes no assumptions about it.

    Omitted, each call gets a *fresh in-process* saver. That is right for
    building one agent and wrong for building several, since two agents with
    separate savers cannot see each other's threads: a caller that rebuilds an
    agent (on a model change, say) and expects the conversation to survive
    must own one :class:`Checkpointing` and pass its saver every time, as both
    entry points here do. There is deliberately no shared default doing it
    invisibly — which saver an agent writes to is worth being able to see.

    ``system_prompt``, ``extra_tools`` and ``middleware`` let a host layer its
    own prompt, local tools and callbacks over the discovered MCP tools; see
    :func:`with_session_state`. They apply whether or not session state is on.
    Left as ``None``, the prompt follows the wiring: the state-wired agent
    gets :data:`SYSTEM_PROMPT` (the base instruction plus
    :data:`mcp_state.SESSION_STATE_PROMPT`), the plain agent just
    :data:`BASE_PROMPT`. A host passing its own prompt with state on gets
    ``state_prompt`` appended to it, as :func:`with_session_state` does.

    ``interrupt_gate`` defaults to :class:`InterruptGateSettings`
    (``MCP_AGENT_INTERRUPT_GATE``, on unless set otherwise), with or without
    session state. The default prompt then ends with
    :data:`~mcp_agent.interrupt_gate.INTERRUPT_GATE_PROMPT`; a host passing its
    own prompt appends it the same way.

    The default prompt also gets today's date on every model call, from
    :data:`todays_date`. A host passing its own prompt adds it to
    ``middleware`` if it wants the same.

    ``max_tokens`` caps what the model writes in one call; it defaults to
    :class:`LimitSettings` (``MCP_AGENT_MAX_TOKENS``, no cap unless set).
    ``reasoning_effort`` defaults to :class:`ModelSettings`
    (``PROVIDER_REASONING_EFFORT``, the model's own default unless set). See
    :func:`model_options`.

    Returns a :class:`BuiltAgent`.
    """
    if session_state is None:
        session_state = StateSettings().mcp_agent_state
    # The default prompt has to match the wiring: only the state-wired agent is
    # told about breadcrumbs, handles and filled parameters, and only an agent
    # with the interrupt tool is told to ask.
    default_prompt = system_prompt is None
    if system_prompt is None:
        system_prompt = (
            f"{BASE_PROMPT}\n\n{state_prompt}"
            if session_state and state_prompt
            else BASE_PROMPT
        )
    if checkpointer is None:
        checkpointer = InMemorySaver()
    if interrupt_gate is None:
        interrupt_gate = InterruptGateSettings().mcp_agent_interrupt_gate
    if default_prompt:
        system_prompt = with_interrupt_gate_prompt(system_prompt, interrupt_gate)
        middleware = [todays_date, *middleware]
    connections, required = await fetch_connections(url)
    # Adapted per server rather than through one `ClientGroup`, so each tool
    # can be stamped with where it came from: the adapter records the serving
    # server on the tool's metadata, not in a form an undeclared capture can
    # key a value by the same way a declared one is keyed.
    clients = with_credential_support(connections, required)
    tools = [
        with_server_name(tool, server)
        for server, client in clients.items()
        for tool in await list_tools(client)
    ]
    chat_model = init_chat_model(
        model,
        api_key=api_key.get_secret_value(),
        **model_options(max_tokens, reasoning_effort),
    )
    if not session_state:
        return BuiltAgent(
            create_agent(
                chat_model,
                [
                    *for_model(tools),
                    *(
                        with_interrupt_gate(extra_tools, checkpointer)
                        if interrupt_gate
                        else extra_tools
                    ),
                ],
                system_prompt=system_prompt,
                middleware=[repair_interrupted_tool_calls, *model_retry(), *middleware],
                checkpointer=checkpointer,
            ),
            connections,
            tools,
            required,
        )
    agent = with_session_state(
        chat_model,
        tools,
        checkpointer,
        system_prompt=system_prompt,
        extra_tools=extra_tools,
        middleware=middleware,
        interrupt_gate=interrupt_gate,
        state_prompt=state_prompt,
    )
    return BuiltAgent(agent, connections, tools, required)


@dataclass
class TurnResult:
    """What one :func:`run_turn` produced.

    ``history`` is the thread's full transcript, ``new_messages`` just this
    turn's replies. ``answer`` is the final message flattened to plain text.
    ``sidecar`` is the thread's ``tool_state``, which a UI needs to render this
    turn's views (:func:`mcp_state.restore_structured`); it is ``None`` when
    the agent has no state namespace.

    ``interrupts`` is what the turn stopped on, oldest first; empty for a turn
    that ran to its end. A host answers them with the next turn's ``resume``.
    """

    history: list[BaseMessage]
    new_messages: list[BaseMessage]
    answer: str
    sidecar: dict[str, StateEntry] | None = None
    #: Ids the model cited on ``reference`` content blocks, in first-seen
    #: order; empty when the answer is plain text carrying no blocks.
    citations: list[str] = field(default_factory=list)
    #: Questions the agent offers to answer next, read from the final message
    #: (:func:`answer_follow_ups`); empty when it offered none.
    follow_ups: list[str] = field(default_factory=list)
    interrupts: list[PendingInterrupt] = field(default_factory=list)


def _block_citations(block: dict[str, Any]) -> Iterator[str]:
    """Every citation id one standardised content block carries.

    The standard annotation is ``{"type": "citation", ...}``, which is what
    :func:`answer_citations` gets by reading ``content_blocks``. A ``Citation``
    need not carry every field, so identity falls back ``id`` -> ``title`` ->
    ``url`` -> ``cited_text``: a citation with only an excerpt is still worth
    surfacing.

    ``reference``/``reference_ids`` is Mistral's, and survives translation
    because opaque reference ids have nowhere to go in ``Citation`` — it has
    ``url``, ``title`` and ``cited_text``, none of which an id is.
    """
    reference = block.get("reference")
    if isinstance(reference, dict):
        yield from reference.get("reference_ids") or []
    for annotation in block.get("annotations") or []:
        if not isinstance(annotation, dict) or annotation.get("type") != "citation":
            continue
        extras = annotation.get("extras")
        if isinstance(extras, dict) and extras.get("reference_ids"):
            yield from extras["reference_ids"]
            continue
        for name in ("id", "title", "url", "cited_text"):
            if value := annotation.get(name):
                yield value
                break


def answer_citations(message: BaseMessage) -> list[str]:
    """Ids a message cited, in first-seen order and without duplicates.

    Read off ``content_blocks``, not ``content``: on ``content`` every provider
    keeps its own shape — Anthropic a native ``citations`` key, OpenAI
    ``url_citation`` annotations, Mistral ``reference`` blocks — so matching
    there means matching one provider and silently missing the rest.
    ``content_blocks`` is the standardised view, where all of them arrive as
    ``citation`` annotations.

    Falls back to ``content`` where that accessor is unavailable, and plain
    string content carries no blocks and yields nothing either way.
    """
    blocks = getattr(message, "content_blocks", None)
    if not isinstance(blocks, list):
        blocks = message.content
    if not isinstance(blocks, list):
        return []
    ordered: dict[str, None] = {}
    for block in blocks:
        if not isinstance(block, dict):
            continue
        for ref in _block_citations(block):
            if isinstance(ref, str) and ref:
                ordered.setdefault(ref, None)
    return list(ordered)


#: The ``additional_kwargs`` key on an assistant message under which an agent
#: puts the questions it offers to answer next, as a list of strings.
#:
#: Data, not text: a host draws them as it likes (the bundled web client as
#: buttons that send the question), and the model never reads them back as
#: part of its own answer. Unlike the ``interrupt`` tool they do not pause the
#: thread — the person can ignore them and type something else.
FOLLOW_UPS_KEY = "follow_ups"


def answer_follow_ups(message: BaseMessage) -> list[str]:
    """The follow-up questions a message offers, in order and without duplicates.

    Read from ``additional_kwargs[FOLLOW_UPS_KEY]``. Anything there that is not
    a list of strings is ignored rather than refused: a malformed suggestion
    is not worth failing an answer over. Blank entries are dropped and the
    rest stripped.
    """
    offered = message.additional_kwargs.get(FOLLOW_UPS_KEY)
    if not isinstance(offered, list):
        return []
    ordered: dict[str, None] = {}
    for question in offered:
        if isinstance(question, str) and (question := question.strip()):
            ordered.setdefault(question, None)
    return list(ordered)


async def run_turn(
    agent: Any,
    text: str | None,
    thread_id: str,
    config: dict[str, Any] | None = None,
    resume: Mapping[str, Any] | None = None,
) -> TurnResult:
    """Run one chat turn on ``thread_id``.

    Only the new message is sent. The thread's transcript and its ``tool_state``
    both live in the checkpointer, so a caller keeps an id rather than a message
    list, and a value captured on one turn is still there on the next — which
    was previously the caller's job to arrange, and silent to get wrong.

    ``config`` is the runnable config handed to ``ainvoke``, for a host
    attaching per-turn callbacks or metadata (tracing, say). ``thread_id`` is
    merged into its ``configurable`` and wins over any set there.

    ``resume`` answers the interrupts the last turn stopped on
    (``TurnResult.interrupts``), as ``{interrupt id: response}`` with AG-UI's
    ``{"status": "resolved", "payload": ...}`` or ``{"status": "cancelled"}``.
    ``text`` is then ``None``: a turn answers or asks, not both. A ``text`` sent
    to a thread with open interrupts is refused with
    :class:`~mcp_agent.interrupts.ResumeMismatch`; see
    :mod:`mcp_agent.interrupts` for why.

    The thread is read before the turn purely to know where this turn's messages
    begin — its length is the boundary, and it is cheap next to the model call.
    """
    merged = dict(config or {})
    merged["configurable"] = {
        **(merged.get("configurable") or {}),
        "thread_id": thread_id,
    }
    before = await agent.aget_state(cast(Any, merged))
    seen = len((getattr(before, "values", None) or {}).get("messages") or [])
    message = HumanMessage(text) if text is not None else None
    result = await agent.ainvoke(
        cast(Any, turn_input(before, message, resume)), cast(Any, merged)
    )
    history: list[BaseMessage] = result["messages"]
    # "New" means the agent's replies: +1 skips the message this turn added,
    # and a turn that only answered added none.
    new_messages = history[seen + (1 if message is not None else 0) :]
    last = next(
        (m for m in reversed(new_messages) if getattr(m, "type", None) == "ai"), None
    )
    return TurnResult(
        history=history,
        new_messages=new_messages,
        # ``.text`` flattens list-structured content (a model may interleave
        # text with reference blocks); ``str(.content)`` would render the raw
        # block list as a Python repr.
        answer=str(last.text) if last is not None else "",
        sidecar=result.get(TOOL_STATE_KEY),
        citations=answer_citations(last) if last is not None else [],
        follow_ups=answer_follow_ups(last) if last is not None else [],
        interrupts=pending(result.get("__interrupt__")),
    )


async def chat_loop(
    url: str,
    model: str,
    api_key: SecretStr,
    headers: dict[str, str] | None = None,
    dotenv_extra: dict[str, Any] | None = None,
) -> None:
    """One run of the interactive CLI chat.

    The whole process is one scope here — one agent, one conversation — so the
    checkpointer is a local held for the duration and closed on the way out,
    which is the shape :class:`Checkpointing` exists for.
    """
    checkpointing = Checkpointing()
    try:
        checkpointing.validate()
    except ValueError as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(2) from None
    async with checkpointing:
        await _chat_loop(
            url,
            model,
            api_key,
            await checkpointing.open(),
            headers or {},
            dotenv_extra,
        )


async def _chat_loop(
    url: str,
    model: str,
    api_key: SecretStr,
    checkpointer: BaseCheckpointSaver,
    headers: dict[str, str],
    dotenv_extra: dict[str, Any] | None = None,
) -> None:
    try:
        built = await build_agent(url, model, api_key, checkpointer=checkpointer)
    except* (*CONNECT_ERRORS, RuntimeError) as group:
        failure = connect_failure(group)
        if failure is None:
            raise
        console.print(
            f"[red]Could not reach the MCP server(s) behind {url}: {failure}[/red]"
        )
        if hint := connect_error_hint(url):
            console.print(f"[yellow]{hint.strip()}[/yellow]")
        raise typer.Exit(1) from None

    credentials = resolve_credentials(built.required, headers, dotenv_extra) or None
    console.print(
        f"Connected to [bold]{len(built.connections)}[/bold] server(s): "
        f"{', '.join(built.connections)}"
    )
    console.print(
        f"[dim]{len(built.tools)} tools: {', '.join(t.name for t in built.tools)}[/dim]"
    )
    if credentials:
        console.print(f"[dim]credentials: {', '.join(sorted(credentials))}[/dim]")
    if missing := sorted(
        {name for names in (built.required or {}).values() for name in names}
        - set(credentials or {})
    ):
        console.print(
            f"[yellow]no value for {', '.join(missing)} "
            "(pass --header NAME=VALUE, or set the matching env var)[/yellow]"
        )
    console.print("[dim]Type a message, or quit to exit.[/dim]")

    # One thread for the run. With an in-process checkpointer that is the whole
    # lifetime anyway; against Postgres it is what a `--thread` option would
    # resume, which is left for whoever wants it.
    thread_id = new_thread_id()
    while True:
        try:
            line = console.input("[bold cyan]you>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("quit", "exit"):
            break
        try:
            with user_credentials(credentials):
                turn = await run_turn(built.agent, line, thread_id)
                print_turn(turn)
                # A turn that stopped on a question is answered here, before
                # the next prompt: the thread refuses a message until it is.
                while turn.interrupts:
                    resume = {
                        asked.id: ask_in_terminal(asked) for asked in turn.interrupts
                    }
                    turn = await run_turn(built.agent, None, thread_id, resume=resume)
                    print_turn(turn)
        except Exception as error:  # noqa: BLE001 - keep the chat alive
            console.print(f"[red]{error}[/red]")
            continue


def print_turn(turn: TurnResult) -> None:
    """A turn's tool calls, their receipts, and the answer, for the terminal."""
    results = {
        msg.tool_call_id: msg
        for msg in turn.new_messages
        if isinstance(msg, ToolMessage)
    }
    for message in turn.new_messages:
        for call in getattr(message, "tool_calls", None) or []:
            console.print(f"[dim]→ {call['name']} {call['args']}[/dim]")
            for line in receipt_lines(call["args"], results.get(call["id"])):
                console.print(f"[dim]  {line}[/dim]")
    if turn.answer:
        console.print(Markdown(turn.answer))
    if turn.citations:
        console.print(f"[dim]Sources: {', '.join(turn.citations)}[/dim]")
    if turn.follow_ups:
        console.print("[dim]You can also ask:[/dim]")
        for question in turn.follow_ups:
            console.print(f"[dim]  - {escape(question)}[/dim]")


def ask_in_terminal(asked: PendingInterrupt) -> dict[str, Any]:
    """Put one open question to the person at the terminal; their response.

    Numbered options, read back by :func:`~mcp_agent.interrupt_gate.response_from_reply`
    until the reply is one. An empty reply, end of input, or an interrupt that
    is not a choice this can draw (an MCP tool's free-form question), cancels.
    """
    value = asked.value if isinstance(asked.value, dict) else {}
    schema = value.get("responseSchema")
    schema = schema if isinstance(schema, dict) else {}
    options, multiple = options_of(schema)
    if not options:
        console.print(f"[yellow]cannot answer {asked.value!r} here; cancelled[/yellow]")
        return {"status": CANCELLED}
    console.print(f"[bold]{value.get('message') or 'Choose one'}[/bold]")
    for number, (_, label) in enumerate(options, start=1):
        console.print(f"  {number}. {label}")
    hint = "numbers, e.g. 1 3" if multiple else "a number"
    while True:
        try:
            reply = console.input(f"[bold cyan]choose ({hint}; Enter to skip)>[/] ")
        except (EOFError, KeyboardInterrupt):
            return {"status": CANCELLED}
        if (response := response_from_reply(reply, schema)) is not None:
            return response
        console.print(f"[yellow]type {hint} from the list, or press Enter[/yellow]")


@app.command()
def chat(
    url: Annotated[
        str | None,
        typer.Argument(
            help="Index URL serving a connections map, or a single MCP endpoint. "
            "Defaults to MCP_URL from the environment / .env.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="Chat model as provider:model (e.g. openai:gpt-4o-mini). "
            "Overrides PROVIDER_MODEL from the environment / .env.",
        ),
    ] = None,
    header: Annotated[
        list[str] | None,
        typer.Option(
            "--header",
            help="Credential header as NAME=VALUE, repeatable. Any header a "
            "toolset advertises and no flag supplies falls back to its env "
            "var (x-demo-token -> X_DEMO_TOKEN).",
        ),
    ] = None,
) -> None:
    """Discover the MCP servers behind URL and chat with their tools.

    URL and model are read from the environment / .env (the same place as
    PROVIDER_API_KEY) when omitted, so the agent can be configured entirely
    by a .env file; CLI arguments override it.

    Credential headers ride the MCP transport, so the model never sees them.
    """
    try:
        settings = AgentSettings(provider_model=model) if model else AgentSettings()
    except ValidationError:
        console.print(f"[red]{PROVIDER_HELP}[/red]")
        raise typer.Exit(1) from None
    asyncio.run(
        chat_loop(
            url or settings.mcp_url,
            settings.provider_model,
            settings.provider_api_key,
            headers_from_flags(header or []),
            settings.model_extra,
        )
    )

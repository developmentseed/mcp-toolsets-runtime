"""Asking the model again when its provider is busy or stalls.

Two failures pass a model call that would succeed if asked again a little
later, and the provider's own client retries neither on the path an agent
streams through:

- **Busy:** HTTP 429 or 5xx, or whichever statuses
  ``MCP_AGENT_MODEL_RETRY_STATUSES`` lists. ``langchain-mistralai`` raises
  these at once.
- **Stalled:** the provider accepts the request and sends nothing until the
  client's read timeout. Clients retry a network error while they open a
  stream, not while they read it.

:class:`RetryModel` asks again, :class:`RetrySettings` says how often and how
far apart. It never asks again once text has streamed: the user has seen the
answer start, and a second attempt would show it from the beginning again.

The read timeout is the longest wait between bytes, not a limit on the whole
answer. Mistral streams from its first second, even while it reasons (first
byte in under 2 s, longest silence 3.6 s, measured 4 Dec 2026), so the
default of 60 s is only reached by a stall. :func:`~mcp_agent.main.
model_options` passes it to the model client.
"""

import asyncio
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Annotated, Any

import httpx
from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.tracers.context import register_configure_hook
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

#: The HTTP statuses of a provider that is busy, not of a request it refused.
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


class RetrySettings(BaseSettings):
    """How long to wait for the model, and how often to ask it again.

    ``MCP_AGENT_MODEL_TIMEOUT`` is the longest wait, in seconds, for the next
    bytes of an answer. ``MCP_AGENT_MODEL_RETRIES`` is how many times a busy
    or stalled call is asked again, ``0`` for never, and
    ``MCP_AGENT_MODEL_RETRY_DELAY`` the seconds between attempts.
    ``MCP_AGENT_MODEL_RETRY_STATUSES`` are the HTTP statuses that mean busy,
    comma-separated; add 529 for Anthropic's "overloaded".
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    mcp_agent_model_timeout: float = Field(default=60, gt=0)
    mcp_agent_model_retries: int = Field(default=2, ge=0)
    mcp_agent_model_retry_delay: float = Field(default=30, ge=0)
    mcp_agent_model_retry_statuses: Annotated[frozenset[int], NoDecode] = RETRY_STATUSES

    @field_validator("mcp_agent_model_retry_statuses", mode="before")
    @classmethod
    def _comma_separated(cls, value: Any) -> Any:
        if isinstance(value, str):
            return frozenset(int(part) for part in value.split(",") if part.strip())
        return value


def _causes(error: BaseException) -> list[BaseException]:
    """``error`` and what it was raised from. A provider's SDK can wrap the
    ``httpx`` error, as the OpenAI and Anthropic clients wrap a timeout."""
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _status(error: BaseException) -> int | None:
    """The HTTP status an error carries: ``httpx``'s on its response, the
    OpenAI and Anthropic clients' as ``status_code``."""
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def worth_retrying(
    error: BaseException, statuses: frozenset[int] = RETRY_STATUSES
) -> bool:
    """Whether the provider was busy or stalled, not whether it refused."""
    return any(
        isinstance(cause, httpx.TimeoutException) or _status(cause) in statuses
        for cause in _causes(error)
    )


class _Streamed(AsyncCallbackHandler):
    """Notes whether a model call has streamed any text, which the user sees."""

    def __init__(self) -> None:
        self.text = False

    async def on_llm_new_token(
        self, token: str | list[str | dict[str, Any]], **kwargs: Any
    ) -> None:
        # A list is content blocks; only text blocks reach the user, not
        # reasoning or a tool call's arguments.
        if isinstance(token, list):
            token = "".join(
                block if isinstance(block, str) else str(block.get("text") or "")
                for block in token
            )
        if token:
            self.text = True


#: Set per attempt by :class:`RetryModel`. LangChain adds it to the callbacks
#: of every run it configures while set, the model call's included.
_streamed: ContextVar[_Streamed | None] = ContextVar("mcp_agent_streamed", default=None)
register_configure_hook(_streamed, inheritable=True)


class RetryModel(AgentMiddleware):
    """Ask the model again when its provider is busy or stalls, before any
    text of the answer has streamed. See the module docstring."""

    def __init__(
        self, retries: int, delay: float, statuses: frozenset[int] = RETRY_STATUSES
    ) -> None:
        super().__init__()
        self.retries = retries
        self.delay = delay
        self.statuses = statuses

    async def awrap_model_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        for attempt in range(self.retries + 1):
            streamed = _Streamed()
            token = _streamed.set(streamed)
            try:
                return await handler(request)
            except Exception as error:
                if (
                    streamed.text
                    or attempt == self.retries
                    or not worth_retrying(error, self.statuses)
                ):
                    raise
            finally:
                _streamed.reset(token)
            await asyncio.sleep(self.delay)
        raise AssertionError("unreachable")


def model_retry(settings: RetrySettings | None = None) -> list[AgentMiddleware]:
    """The retry middleware :class:`RetrySettings` asks for, or none."""
    settings = settings or RetrySettings()
    if not settings.mcp_agent_model_retries:
        return []
    return [
        RetryModel(
            settings.mcp_agent_model_retries,
            settings.mcp_agent_model_retry_delay,
            settings.mcp_agent_model_retry_statuses,
        )
    ]

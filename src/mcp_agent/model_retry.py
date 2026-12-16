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
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Annotated, Any

import httpx
from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.tracers.context import register_configure_hook
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from mcp_agent.errors import ProviderUnavailable
from mcp_agent.notices import Notice, notify

#: The HTTP statuses of a provider that is busy, not of a request it refused.
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

#: The longest ``Retry-After`` honoured, in seconds. A provider asking for
#: longer is asked again after this anyway: the user is already waiting.
MAX_RETRY_AFTER = 120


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
    ``httpx`` error, as the OpenAI and Anthropic clients wrap a timeout, with
    ``raise ... from``. An error only raised while another was being handled
    (``__context__``) is not one of its causes, so it is not followed."""
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__
    return chain


def _status(error: BaseException) -> int | None:
    """The HTTP status an error carries: ``httpx``'s on its response, the
    OpenAI and Anthropic clients' as ``status_code``."""
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def retry_after(error: BaseException) -> float | None:
    """The seconds a provider's ``Retry-After`` header asks for, as a number
    of seconds or an HTTP date, or ``None`` if it sent none that parses."""
    for cause in _causes(error):
        headers = getattr(getattr(cause, "response", None), "headers", None)
        value = headers.get("retry-after") if headers is not None else None
        if not isinstance(value, str):
            continue
        try:
            return max(0.0, float(value))
        except ValueError:
            pass
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        return max(0.0, (when - datetime.now(UTC)).total_seconds())
    return None


def worth_retrying(
    error: BaseException, statuses: frozenset[int] = RETRY_STATUSES
) -> bool:
    """Whether the provider was busy or stalled, not whether it refused."""
    return any(
        isinstance(cause, httpx.TimeoutException) or _status(cause) in statuses
        for cause in _causes(error)
    )


def _first_status(error: BaseException) -> int | None:
    """The HTTP status of ``error`` or of what it was raised from, if any."""
    return next(
        (code for cause in _causes(error) if (code := _status(cause)) is not None),
        None,
    )


def gave_up(error: BaseException, attempts: int) -> ProviderUnavailable:
    """What the user is told once ``attempts`` calls were all busy or stalled.

    Says whose problem it is and what to do, since the user cannot fix it and
    asking again at once is likely to fail the same way.
    """
    status = _first_status(error)
    said = (
        f"The AI model provider was busy ({status})"
        if status is not None
        else "The AI model provider did not respond"
    )
    return ProviderUnavailable(
        f"{said}, {attempts} times in a row. The problem is on their side:"
        " please try again in a few minutes."
    )


#: The ``kind`` of the :class:`~mcp_agent.notices.Notice` sent before each wait.
RETRYING = "model.retrying"


def retrying_notice(
    error: BaseException, wait: float, attempt: int, attempts: int
) -> Notice:
    """What to tell the user before waiting ``wait`` seconds to ask again.

    ``attempt`` is the one about to be made, counting the first, of
    ``attempts`` in all.
    """
    status = _first_status(error)
    seconds = round(wait)
    when = f"Trying again in {seconds} s, attempt {attempt} of {attempts}."
    if status is None:
        reason, said = "stalled", "The AI model provider is not responding."
    else:
        reason, said = "busy", f"The AI model provider is busy ({status})."
    return Notice(
        kind=RETRYING,
        display=f"{said} {when}",
        detail={
            "reason": reason,
            "status": status,
            "wait": seconds,
            "attempt": attempt,
            "attempts": attempts,
        },
    )


class _Streamed(AsyncCallbackHandler):
    """Notes whether a model call has streamed any text, which the user sees."""

    def __init__(self) -> None:
        self.text = False

    async def on_llm_new_token(
        self, token: str | list[str | dict[str, Any]], **kwargs: Any
    ) -> None:
        # The chunk's ``text`` is what :func:`mcp_agent.streaming.stream_turn`
        # sends the user: text blocks only, not reasoning or a tool call's
        # arguments. A model streaming without chunks only has the token.
        message = getattr(kwargs.get("chunk"), "message", None)
        if message is not None:
            text = str(getattr(message, "text", "") or "")
        else:
            text = token if isinstance(token, str) else ""
        if text:
            self.text = True


#: Set per attempt by :class:`RetryModel`. LangChain adds it to the callbacks
#: of every run it configures while set, the model call's included.
_streamed: ContextVar[_Streamed | None] = ContextVar("mcp_agent_streamed", default=None)
register_configure_hook(_streamed, inheritable=True)


class RetryModel(AgentMiddleware):
    """Ask the model again when its provider is busy or stalls, before any
    text of the answer has streamed. It waits ``delay`` seconds between
    attempts, or what a ``Retry-After`` header asks for, up to
    :data:`MAX_RETRY_AFTER`, and tells the user before each wait with a
    :data:`RETRYING` notice. When the last attempt fails the same way it
    raises :class:`~mcp_agent.errors.ProviderUnavailable`, from the provider's
    error, so the user is told why. See the module docstring."""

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
                if streamed.text or not worth_retrying(error, self.statuses):
                    raise
                if attempt == self.retries:
                    raise gave_up(error, self.retries + 1) from error
                asked = retry_after(error)
                wait = self.delay if asked is None else min(asked, MAX_RETRY_AFTER)
                notify(retrying_notice(error, wait, attempt + 2, self.retries + 1))
            finally:
                _streamed.reset(token)
            await asyncio.sleep(wait)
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

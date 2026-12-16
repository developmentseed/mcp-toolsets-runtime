"""A busy or stalled provider is asked again, until text has streamed."""

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from mcp_agent.main import with_session_state
from mcp_agent.model_retry import RETRYING, RetryModel, RetrySettings, model_retry
from mcp_agent.errors import ProviderUnavailable
from mcp_agent.notices import Notice
from mcp_agent.streaming import stream_turn


class Stall(Exception):
    """Stands for any failure, as the model raises it."""


def _status(code: int, retry_after: str | None = None) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.mistral.ai/v1/chat/completions")
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    return httpx.HTTPStatusError(
        f"Error response {code}",
        request=request,
        response=httpx.Response(code, request=request, headers=headers),
    )


class Scripted(BaseChatModel):
    """Each call streams its text, then raises its error, if it has one."""

    script: list[tuple[str, Exception | None]] = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "Scripted":
        return self

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    async def _agenerate(self, *args: Any, **kwargs: Any) -> ChatResult:
        chunks = [chunk async for chunk in self._astream(*args, **kwargs)]
        text = "".join(str(chunk.message.content) for chunk in chunks)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text))])

    async def _astream(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        text, error = self.script.pop(0) if self.script else ("answered", None)
        for word in text.split():
            yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))
        if error is not None:
            raise error


class Overloaded(Exception):
    """Stands for an SDK's own status error, as the Anthropic client raises."""

    status_code = 529


async def _run(
    script: list[tuple[str, Exception | None]],
    monkeypatch,
    statuses: frozenset[int] | None = None,
) -> Any:
    """Drive the retry with a model that streams and fails as ``script`` says.
    Returns the outcome, the model and the waits between attempts."""
    sleep = AsyncMock()
    monkeypatch.setattr("mcp_agent.model_retry.asyncio.sleep", sleep)
    model = Scripted(script=list(script))
    retry = RetryModel(
        retries=2, delay=30, **({"statuses": statuses} if statuses else {})
    )

    async def handler(_request: Any) -> Any:
        return [chunk async for chunk in model.astream("q")]

    try:
        outcome: Any = await retry.awrap_model_call(None, handler)
    except Exception as error:  # noqa: BLE001 - the outcome under test
        outcome = error
    return outcome, model, [call.args for call in sleep.await_args_list]


STALL = httpx.ReadTimeout("no bytes for 60 s")


async def test_a_stall_before_any_text_is_asked_again(monkeypatch):
    outcome, model, waits = await _run([("", STALL), ("", STALL)], monkeypatch)

    assert not isinstance(outcome, Exception)
    assert model.calls == 3
    assert waits == [(30,), (30,)]


async def test_a_stall_after_text_has_streamed_is_not(monkeypatch):
    """The user has seen the answer start; asking again would repeat it."""
    outcome, model, _ = await _run([("The ERA5", STALL)], monkeypatch)

    assert outcome is STALL
    assert model.calls == 1


@pytest.mark.parametrize("code", [429, 503])
async def test_a_busy_provider_is_asked_again(monkeypatch, code):
    outcome, model, _ = await _run([("", _status(code))], monkeypatch)

    assert not isinstance(outcome, Exception)
    assert model.calls == 2


@pytest.mark.parametrize("error", [_status(400), Stall("not a provider error")])
async def test_anything_else_fails_at_once(monkeypatch, error):
    outcome, model, _ = await _run([("", error)], monkeypatch)

    assert outcome is error
    assert model.calls == 1


async def test_a_timeout_a_provider_sdk_wrapped_is_asked_again(monkeypatch):
    """The OpenAI and Anthropic clients raise their own error from httpx's."""
    try:
        try:
            raise STALL
        except httpx.ReadTimeout as cause:
            raise Stall("Request timed out.") from cause
    except Stall as wrapped:
        error = wrapped
    outcome, model, _ = await _run([("", error)], monkeypatch)

    assert not isinstance(outcome, Exception)
    assert model.calls == 2


async def test_an_error_raised_while_handling_a_timeout_is_not_one(monkeypatch):
    """Only ``raise ... from`` makes a cause; ``__context__`` is not followed."""
    try:
        try:
            raise STALL
        except httpx.ReadTimeout:
            raise Stall("a bug in the handler")  # noqa: B904 - the case under test
    except Stall as unrelated:
        error = unrelated
    outcome, model, _ = await _run([("", error)], monkeypatch)

    assert outcome is error
    assert model.calls == 1


@pytest.mark.parametrize(("header", "wait"), [("5", 5), ("600", 120), ("soon", 30)])
async def test_a_retry_after_header_sets_the_wait(monkeypatch, header, wait):
    """Honoured up to 120 s; one that does not parse leaves the usual 30 s."""
    _, model, waits = await _run([("", _status(429, header))], monkeypatch)

    assert model.calls == 2
    assert waits == [(wait,)]


async def test_a_retry_after_date_is_read_as_the_time_until_it(monkeypatch):
    when = datetime.now(UTC) + timedelta(seconds=10)
    _, _, waits = await _run(
        [("", _status(503, format_datetime(when, usegmt=True)))], monkeypatch
    )

    assert 0 < waits[0][0] <= 10


class Reasoning(Scripted):
    """Streams a reasoning block, which the user does not see, then stalls."""

    async def _astream(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        if self.calls == 1:
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=[{"type": "reasoning", "text": "hmm"}])
            )
            raise STALL
        yield ChatGenerationChunk(message=AIMessageChunk(content="answered"))


async def test_reasoning_that_streamed_does_not_stop_a_retry(monkeypatch):
    """Text is what the user is sent: the chunk's text blocks, nothing else."""
    monkeypatch.setattr("mcp_agent.model_retry.asyncio.sleep", AsyncMock())
    model = Reasoning()

    async def handler(_request: Any) -> Any:
        return [chunk async for chunk in model.astream("q")]

    await RetryModel(retries=2, delay=30).awrap_model_call(None, handler)

    assert model.calls == 2


async def test_a_model_stalled_throughout_fails_saying_why(monkeypatch):
    outcome, model, _ = await _run([("", STALL)] * 5, monkeypatch)

    assert isinstance(outcome, ProviderUnavailable)
    assert outcome.__cause__ is STALL
    assert str(outcome) == (
        "The AI model provider did not respond, 3 times in a row. The problem is"
        " on their side: please try again in a few minutes."
    )
    assert model.calls == 3


async def test_a_provider_busy_throughout_names_its_status(monkeypatch):
    outcome, _, _ = await _run([("", _status(503))] * 3, monkeypatch)

    assert isinstance(outcome, ProviderUnavailable)
    assert str(outcome).startswith("The AI model provider was busy (503), 3 times")


async def test_an_sdk_status_counts_once_it_is_listed(monkeypatch):
    """529 is Anthropic's "overloaded", not in the default list."""
    error = Overloaded()
    outcome, model, _ = await _run([("", error)], monkeypatch)
    assert (outcome, model.calls) == (error, 1)

    outcome, model, _ = await _run(
        [("", Overloaded())], monkeypatch, frozenset({429, 529})
    )
    assert not isinstance(outcome, Exception)
    assert model.calls == 2


def test_the_statuses_are_read_comma_separated(monkeypatch):
    monkeypatch.setenv("MCP_AGENT_MODEL_RETRY_STATUSES", "429, 503,529")
    statuses = RetrySettings(_env_file=None).mcp_agent_model_retry_statuses
    assert statuses == {429, 503, 529}
    assert model_retry(RetrySettings(_env_file=None))[0].statuses == statuses


def test_no_retries_wires_no_middleware():
    assert model_retry(RetrySettings(mcp_agent_model_retries=0)) == []


@pytest.mark.parametrize(
    ("script", "outcome", "calls"),
    [([("", STALL)], "answered", 2), ([("The ERA5", STALL)], "ReadTimeout", 1)],
)
async def test_a_streamed_turn_retries_only_before_text(
    monkeypatch, script, outcome, calls
):
    """Through the agent and the token stream the API reads, not just
    ``astream``: the text it checks for is the text the user would see."""
    monkeypatch.setattr("mcp_agent.model_retry.asyncio.sleep", AsyncMock())
    model = Scripted(script=list(script))
    agent = with_session_state(
        model, [], checkpointer=InMemorySaver(), interrupt_gate=False
    )
    try:
        async for _ in stream_turn(agent, "hi", thread_id="t"):
            pass
        result = "answered"
    except httpx.ReadTimeout:
        result = "ReadTimeout"

    assert (result, model.calls) == (outcome, calls)


async def test_a_streamed_turn_tells_the_user_before_each_wait(monkeypatch):
    monkeypatch.setattr("mcp_agent.model_retry.asyncio.sleep", AsyncMock())
    model = Scripted(script=[("", STALL), ("", _status(503))])
    agent = with_session_state(
        model, [], checkpointer=InMemorySaver(), interrupt_gate=False
    )

    notices = [
        event
        async for event in stream_turn(agent, "hi", thread_id="t")
        if isinstance(event, Notice)
    ]

    assert [notice.display for notice in notices] == [
        "The AI model provider is not responding. Trying again in 30 s,"
        " attempt 2 of 3.",
        "The AI model provider is busy (503). Trying again in 30 s, attempt 3 of 3.",
    ]
    assert notices[1].kind == RETRYING
    assert notices[1].detail == {
        "reason": "busy",
        "status": 503,
        "wait": 30,
        "attempt": 3,
        "attempts": 3,
    }


async def test_no_notice_when_the_retries_are_spent(monkeypatch):
    """The last failure is the run's error, not a promise to try again."""
    monkeypatch.setattr("mcp_agent.model_retry.asyncio.sleep", AsyncMock())
    model = Scripted(script=[("", STALL)] * 3)
    agent = with_session_state(
        model, [], checkpointer=InMemorySaver(), interrupt_gate=False
    )
    notices: list[Notice] = []

    with pytest.raises(ProviderUnavailable):
        async for event in stream_turn(agent, "hi", thread_id="t"):
            if isinstance(event, Notice):
                notices.append(event)

    assert [notice.detail["attempt"] for notice in notices] == [2, 3]

"""A busy or stalled provider is asked again, until text has streamed."""

from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from mcp_agent.main import with_session_state
from mcp_agent.model_retry import RetryModel, RetrySettings, model_retry
from mcp_agent.streaming import stream_turn


class Stall(Exception):
    """Stands for any failure, as the model raises it."""


def _status(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.mistral.ai/v1/chat/completions")
    return httpx.HTTPStatusError(
        f"Error response {code}",
        request=request,
        response=httpx.Response(code, request=request),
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


async def test_a_model_stalled_throughout_still_fails(monkeypatch):
    outcome, model, _ = await _run([("", STALL)] * 5, monkeypatch)

    assert outcome is STALL
    assert model.calls == 3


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

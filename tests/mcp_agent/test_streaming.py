"""``stream_turn``: one turn delivered as it happens.

``StreamingScriptedModel`` lives here for other suites to import, the way
``tests.mcp_state.test_injection`` is shared. It exists because
``GenericFakeChatModel`` — the stub the rest of these tests use — drops
``tool_calls`` on its streaming path: the moment ``messages`` is among the
stream modes LangGraph streams the model, so an agent driven by that stub emits
no tool call, runs no tool, produces no artifact, and a test asserting on
receipts passes while exercising nothing at all. Hence
``test_a_tool_actually_ran``, which is the guard against that whole class of
false green.
"""

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from mcp_agent.main import (
    FOLLOW_UPS_KEY,
    answer_follow_ups,
    run_turn,
    with_session_state,
)
from mcp_agent.streaming import (
    AnswerChunk,
    StateChanged,
    ToolFinished,
    ToolStarted,
    TurnFinished,
    stream_turn,
)
from mcp_runtime.declarations import NOT_AUTHORED_META_KEY, PRODUCES_META_KEY

AOI = {"type": "FeatureCollection", "features": [{"id": "polygon"}]}
STATE_KEY = "dataset-search/geometry"


class StreamingScriptedModel(BaseChatModel):
    """Replays a script, streaming it the way a real provider does.

    Tool calls go out as real ``tool_call_chunks`` so a tool actually runs, and
    text goes out word by word so token order is observable.
    """

    script: list[BaseMessage]
    index: int = 0

    @property
    def _llm_type(self) -> str:
        return "streaming-scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        """The non-streaming path, so the same script can drive ``run_turn`` —
        which is how ``stream_turn`` is checked against the sibling it claims to
        be. A real provider serves both; a stub that served only one would make
        that comparison impossible to write."""
        message = self.script[self.index]
        self.index += 1
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        message = self.script[self.index]
        self.index += 1
        if calls := (getattr(message, "tool_calls", None) or []):
            for position, call in enumerate(calls):
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {
                                "name": call["name"],
                                "args": json.dumps(call.get("args") or {}),
                                "id": call.get("id"),
                                "index": position,
                                "type": "tool_call_chunk",
                            }
                        ],
                    )
                )
            return
        if isinstance(message.content, list):
            # Structured content (reference blocks and the like) arrives whole:
            # splitting it would change its shape, not just its timing.
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=message.content,
                    additional_kwargs=dict(message.additional_kwargs),
                )
            )
            return
        # Split so the chunks concatenate back to exactly the original text:
        # a trailing separator on the last word would show up in the answer.
        words = str(message.content).split(" ")
        for position, word in enumerate(words):
            suffix = " " if position < len(words) - 1 else ""
            yield ChatGenerationChunk(message=AIMessageChunk(content=word + suffix))
        # Data on the message (follow-up questions, say) arrives on a closing
        # chunk with no text, which is where a middleware rewriting the stream
        # puts it.
        if message.additional_kwargs:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="", additional_kwargs=dict(message.additional_kwargs)
                )
            )


def _publisher_named(name: str, key: str) -> StructuredTool:
    """A second publisher, so two writes land under two different keys."""

    async def call() -> tuple[str, dict[str, Any]]:
        return "ok", {"structured_content": {"message": "ok", "geometry": AOI}}

    return StructuredTool(
        name=name,
        description=name,
        args_schema={"type": "object", "properties": {}},
        coroutine=call,
        response_format="content_and_artifact",
        metadata={
            "_meta": {PRODUCES_META_KEY: [{"stateKey": key, "field": "geometry"}]}
        },
    )


def _publisher() -> StructuredTool:
    """Publishes a geometry into state, under the key its server declared.

    Takes a query, so the entry it writes has a producing call with an argument
    to record — which is the ordinary case and the one worth exercising.
    """

    async def call(q: str = "") -> tuple[str, dict[str, Any]]:
        return "found 3", {
            "structured_content": {"message": "found 3", "geometry": AOI}
        }

    return StructuredTool(
        name="search",
        description="search",
        args_schema={"type": "object", "properties": {"q": {"type": "string"}}},
        coroutine=call,
        response_format="content_and_artifact",
        metadata={
            "_meta": {PRODUCES_META_KEY: [{"stateKey": STATE_KEY, "field": "geometry"}]}
        },
    )


def _consumer() -> StructuredTool:
    """Takes that geometry on a parameter only a handle fits."""

    async def call(**arguments: Any) -> tuple[str, dict[str, Any]]:
        return "clipped", {"structured_content": {"ok": True}}

    return StructuredTool(
        name="clip",
        description="clip",
        args_schema={"type": "object", "properties": {"aoi": {"type": "object"}}},
        coroutine=call,
        response_format="content_and_artifact",
        metadata={"_meta": {NOT_AUTHORED_META_KEY: ["aoi"]}},
    )


def _tool_call(
    name: str, call_id: str, args: dict[str, Any] | None = None
) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args or {}, "id": call_id, "type": "tool_call"}
        ],
    )


ANSWER = "Clipped chirps to your area."


def _agent(script: list[BaseMessage] | None = None) -> Any:
    if script is None:
        script = [
            _tool_call("search", "c1", {"q": "rainfall"}),
            _tool_call("clip", "c2", {"aoi": f"@state:{STATE_KEY}"}),
            AIMessage(content=ANSWER),
        ]
    return with_session_state(
        StreamingScriptedModel(script=script),
        [_publisher(), _consumer()],
        InMemorySaver(),
    )


async def _collect(
    agent: Any,
    text: str = "clip chirps",
    thread: str = "t1",
    message_id: str | None = None,
) -> list:
    return [
        event async for event in stream_turn(agent, text, thread, message_id=message_id)
    ]


async def test_a_tool_actually_ran():
    """The guard on every other assertion here. With a stub that drops
    ``tool_calls`` when streaming, no tool runs and the receipt tests below pass
    against an empty stream."""
    events = await _collect(_agent())

    started = [event for event in events if isinstance(event, ToolStarted)]
    finished = [event for event in events if isinstance(event, ToolFinished)]
    assert [event.name for event in started] == ["search", "clip"]
    assert [event.name for event in finished] == ["search", "clip"]
    assert [event.id for event in started] == ["c1", "c2"]


async def test_what_the_client_holds_reaches_a_tool_by_handle():
    agent = _agent(
        [_tool_call("clip", "c1", {"aoi": "@state:studio"}), AIMessage(content=ANSWER)]
    )

    events = [
        event
        async for event in stream_turn(agent, "clip it", "t1", state={"studio": AOI})
    ]

    clip = next(event for event in events if isinstance(event, ToolFinished))
    assert clip.received == {"aoi": {"key": "studio", "tool": "client"}}


async def test_a_client_key_shaped_like_a_tool_key_is_refused():
    agent = _agent([AIMessage(content=ANSWER)])

    with pytest.raises(ValueError, match="may not contain"):
        await anext(stream_turn(agent, "clip it", "t1", state={"a/b/c": AOI}))


async def test_tokens_carry_the_answer_and_not_the_tool_output():
    """Tool results reach the message channel too, and they have content. A loop
    that yields every chunk with text prints tool output into the answer."""
    events = await _collect(_agent())

    streamed = "".join(event.text for event in events if isinstance(event, AnswerChunk))
    assert streamed.strip() == ANSWER
    assert "found 3" not in streamed
    assert "clipped" not in streamed
    assert "state updated" not in streamed


async def test_tokens_arrive_before_the_turn_finishes():
    """Otherwise this is `run_turn` with extra steps."""
    events = await _collect(_agent())

    kinds = [type(event).__name__ for event in events]
    assert kinds[-1] == "TurnFinished"
    assert kinds.index("AnswerChunk") < len(kinds) - 1
    assert kinds.index("ToolFinished") < kinds.index("AnswerChunk")


async def test_a_handle_is_reported_on_the_tool_that_received_it():
    events = await _collect(_agent())

    clip = next(
        event
        for event in events
        if isinstance(event, ToolFinished) and event.name == "clip"
    )
    assert clip.received == {"aoi": {"key": STATE_KEY, "tool": "search"}}


def test_the_call_carries_the_key_but_never_the_value():
    """Why `received` has to exist: the argument names a value without saying
    anything about it, so the tool step would otherwise show only a string."""
    call = _tool_call("clip", "c2", {"aoi": f"@state:{STATE_KEY}"})
    assert call.tool_calls[0]["args"]["aoi"] == f"@state:{STATE_KEY}"
    assert "FeatureCollection" not in str(call.tool_calls[0]["args"])


async def test_what_a_tool_published_is_reported_too():
    events = await _collect(_agent())

    search = next(
        event
        for event in events
        if isinstance(event, ToolFinished) and event.name == "search"
    )
    assert search.published == {"geometry": f"{STATE_KEY}:1"}
    assert search.received == {}


async def test_the_artifact_is_passed_through_for_view_props():
    events = await _collect(_agent())

    search = next(
        event
        for event in events
        if isinstance(event, ToolFinished) and event.name == "search"
    )
    assert search.artifact["structured_content"] == {"message": "found 3"}


async def test_a_tool_answering_in_blocks_reaches_the_caller_as_text():
    """An MCP server serving structured content makes ``ToolMessage.content`` a
    list, and ``str()`` on that is a Python repr — braces, quotes and all —
    reaching whatever renders the tool's output."""

    async def call() -> list[dict[str, Any]]:
        return [{"type": "text", "text": "1 feature, 2000 vertices"}]

    blocks = StructuredTool(
        name="describe",
        description="describe",
        args_schema={"type": "object", "properties": {}},
        coroutine=call,
    )
    agent = with_session_state(
        StreamingScriptedModel(
            script=[_tool_call("describe", "c1"), AIMessage(content=ANSWER)]
        ),
        [blocks],
        InMemorySaver(),
    )

    events = await _collect(agent)

    finished = next(event for event in events if isinstance(event, ToolFinished))
    assert finished.content == "1 feature, 2000 vertices"


async def test_state_changes_are_a_running_total_not_the_latest_write():
    """An update names only what its own node wrote. Two tools publishing two
    keys arrive as two updates naming one key each, so a consumer taking
    ``tool_state`` straight off an update sees the newest and believes it is the
    only one."""
    second = _publisher_named("second", "b/geometry")
    agent = with_session_state(
        StreamingScriptedModel(
            script=[
                _tool_call("search", "c1", {"q": "rainfall"}),
                _tool_call("second", "c2"),
                AIMessage(content="done"),
            ]
        ),
        [_publisher(), second],
        InMemorySaver(),
    )

    events = [event async for event in stream_turn(agent, "go", "t1")]

    changes = [event.state for event in events if isinstance(event, StateChanged)]
    assert [sorted(state) for state in changes] == [
        [f"{STATE_KEY}:1"],
        ["b/geometry:1", f"{STATE_KEY}:1"],
    ]


async def test_a_later_turns_running_total_starts_from_the_thread():
    """ "The whole of it" has to mean the thread's state, not this turn's writes.

    The update channel names only what the node that ran wrote, so a total
    seeded empty would announce a second turn's one key as though the thread
    held nothing else — and every consumer would have to merge to undo it.
    """
    agent = with_session_state(
        StreamingScriptedModel(
            script=[
                _tool_call("first", "c1"),
                AIMessage(content="done"),
                _tool_call("second", "c2"),
                AIMessage(content="done"),
            ]
        ),
        [
            _publisher_named("first", "a/geometry"),
            _publisher_named("second", "b/geometry"),
        ],
        InMemorySaver(),
    )

    assert [event async for event in stream_turn(agent, "one", "t2")]
    events = [event async for event in stream_turn(agent, "two", "t2")]

    changes = [event.state for event in events if isinstance(event, StateChanged)]
    assert [sorted(state) for state in changes] == [["a/geometry:1", "b/geometry:1"]]


async def test_a_state_change_carries_the_value_a_display_needs():
    """The shape in a receipt line is read off the stored value, so the state a
    consumer holds has to include it — metadata alone could not describe it."""
    events = [event async for event in stream_turn(_agent(), "go", "t1")]

    change = next(event for event in events if isinstance(event, StateChanged))
    assert change.state[f"{STATE_KEY}:1"]["value"] == AOI
    assert change.state[f"{STATE_KEY}:1"]["tool"] == "search"


async def test_a_turn_that_writes_no_state_reports_no_change():
    events = [
        event
        async for event in stream_turn(_agent([AIMessage(content="hi")]), "go", "t1")
    ]

    assert not [event for event in events if isinstance(event, StateChanged)]


async def test_the_final_state_is_read_back_not_accumulated():
    """``tool_state`` reaches the update channel only on the updates that changed
    it — the second tool call carries none — so the turn's state cannot be taken
    from the last update."""
    events = await _collect(_agent())

    finished = events[-1]
    assert isinstance(finished, TurnFinished)
    assert finished.result.sidecar is not None
    assert f"{STATE_KEY}:1" in finished.result.sidecar
    assert finished.result.sidecar[f"{STATE_KEY}:1"]["value"] == AOI


async def test_it_ends_where_run_turn_would_have():
    """The sibling claim, asserted rather than asserted-about: the same script
    through both paths produces the same result."""
    streamed = await _collect(_agent())
    invoked = await run_turn(_agent(), "clip chirps", "t1")

    result = streamed[-1].result
    assert result.answer == invoked.answer == ANSWER
    assert result.citations == invoked.citations
    assert [type(m).__name__ for m in result.new_messages] == [
        type(m).__name__ for m in invoked.new_messages
    ]
    assert (result.sidecar or {}).keys() == (invoked.sidecar or {}).keys()


async def test_follow_ups_reach_the_end():
    """Questions an agent puts in ``additional_kwargs`` survive the chunks being
    merged, so ``TurnFinished`` carries them — and ``run_turn`` agrees."""
    script = [
        AIMessage(
            content="ERA5 covers it.",
            additional_kwargs={FOLLOW_UPS_KEY: ["Which variables?", "How big?"]},
        )
    ]
    events = await _collect(_agent(script))
    invoked = await run_turn(_agent(script), "clip chirps", "t1")

    assert events[-1].result.follow_ups == ["Which variables?", "How big?"]
    assert events[-1].result.answer == "ERA5 covers it."
    assert invoked.follow_ups == events[-1].result.follow_ups


async def test_an_answer_offering_nothing_has_no_follow_ups():
    events = await _collect(_agent())

    assert events[-1].result.follow_ups == []


def test_follow_ups_are_cleaned_not_refused():
    """A malformed suggestion is not worth failing an answer over."""
    offered = [" Which variables? ", "", 3, "Which variables?", "How big?"]

    assert answer_follow_ups(
        AIMessage(content="", additional_kwargs={FOLLOW_UPS_KEY: offered})
    ) == ["Which variables?", "How big?"]
    assert (
        answer_follow_ups(
            AIMessage(content="", additional_kwargs={FOLLOW_UPS_KEY: "How big?"})
        )
        == []
    )


async def test_citations_reach_the_end():
    """Structured content survives the stream intact, so the ids are still there
    to be read. The reference rides a text block, which is where Mistral puts it
    — see ``test_citations_survive_the_mistral_normalisation``."""
    script = [
        AIMessage(
            content=[
                {"type": "text", "text": "Two datasets match. "},
                {
                    "type": "text",
                    "text": "See the catalogue.",
                    "reference": {"reference_ids": ["chirps", "era5"]},
                },
            ]
        )
    ]
    events = await _collect(_agent(script))

    assert events[-1].result.citations == ["chirps", "era5"]
    assert events[-1].result.answer == "Two datasets match. See the catalogue."


async def test_a_second_turn_continues_the_thread():
    """Only the new message is sent; the transcript lives in the checkpointer."""
    agent = _agent(
        [AIMessage(content="First answer."), AIMessage(content="Second answer.")]
    )

    first = await _collect(agent, "one", "t1")
    second = await _collect(agent, "two", "t1")

    assert first[-1].result.answer == "First answer."
    assert second[-1].result.answer == "Second answer."
    # Four: two human turns and two replies. `new_messages` is only the latest.
    assert len(second[-1].result.history) == 4
    assert [m.text for m in second[-1].result.new_messages] == ["Second answer."]


async def test_the_question_keeps_the_id_its_client_gave_it():
    """So a client's own copy and a readback are the same message, which is what
    lets a MESSAGES_SNAPSHOT reconcile rather than rebuild."""
    agent = _agent([AIMessage(content="Answer.")])

    events = [
        event async for event in stream_turn(agent, "one", "t1", message_id="client-1")
    ]

    human = [m for m in events[-1].result.history if m.type == "human"]
    assert [m.id for m in human] == ["client-1"]


async def test_an_id_the_thread_already_holds_is_not_reused():
    """LangGraph's reducer matches on id, so reusing one *replaces* that message
    rather than adding this one. A client numbering messages per session, or
    retrying with the same id, would silently rewrite its own history."""
    agent = _agent([AIMessage(content="First."), AIMessage(content="Second.")])

    await _collect(agent, "one", "t1", message_id="same")
    events = [
        event async for event in stream_turn(agent, "two", "t1", message_id="same")
    ]

    human = [m for m in events[-1].result.history if m.type == "human"]
    assert [m.text for m in human] == ["one", "two"], "the first must survive"
    assert human[0].id == "same"
    assert human[1].id != "same"


async def test_a_turn_with_no_tools_yields_only_text():
    events = await _collect(_agent([AIMessage(content="No tools needed.")]))

    assert not [event for event in events if isinstance(event, ToolStarted)]
    assert events[-1].result.answer == "No tools needed."
    assert (
        "".join(
            event.text for event in events if isinstance(event, AnswerChunk)
        ).strip()
        == "No tools needed."
    )

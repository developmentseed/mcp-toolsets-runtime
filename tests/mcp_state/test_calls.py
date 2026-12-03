"""Several calls to one tool each keep what they returned."""

from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from mcp_agent.main import with_session_state
from mcp_agent.streaming import StateChanged, stream_turn
from mcp_runtime.declarations import PRODUCES_META_KEY
from mcp_state.handles import dereference
from mcp_state.inspect import read_state_key
from mcp_state.middleware import restore_structured
from mcp_state.state import (
    MAX_TOOL_STATE_BYTES,
    TOOL_STATE_KEY,
    StateEntry,
    merge_tool_state,
)

KEY = "t/find/items"


class Scripted(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> "Scripted":
        return self


def call(name: str) -> dict[str, Any]:
    return {"name": "find", "args": {"area": name}, "id": name, "type": "tool_call"}


@tool(response_format="content_and_artifact")
def find(area: str) -> tuple[str, dict[str, Any]]:
    """Find what is in an area."""
    payload = {"message": f"found {area}", "items": [area]}
    return area, {"structured_content": payload}


find.metadata = {"_meta": {PRODUCES_META_KEY: [{"field": "items", "stateKey": KEY}]}}


async def test_every_call_keeps_its_own_value() -> None:
    """Together in one step, later in the same turn, and in a later turn."""
    model = Scripted(
        messages=iter(
            [
                AIMessage("", tool_calls=[call("a"), call("b")]),
                AIMessage("", tool_calls=[call("c")]),
                AIMessage("done"),
                AIMessage("", tool_calls=[call("d")]),
                AIMessage("done"),
            ]
        ),
        disable_streaming=True,
    )
    agent = with_session_state(
        model, [find], checkpointer=InMemorySaver(), interrupt_gate=False
    )
    live: dict[str, StateEntry] = {}
    for question in ("first", "second"):
        async for event in stream_turn(agent, question, thread_id="t"):
            if isinstance(event, StateChanged):
                live = event.state

    values = (await agent.aget_state({"configurable": {"thread_id": "t"}})).values
    stored = values[TOOL_STATE_KEY]
    results = {m.tool_call_id: m for m in values["messages"] if m.type == "tool"}

    assert stored[KEY]["value"] == ["d"], "the plain key is still the latest"
    assert live.keys() == stored.keys(), "the stream's total matches the thread"
    for name in "abcd":
        message: ToolMessage = results[name]
        assert restore_structured(message.artifact, stored) == {
            "message": f"found {name}",
            "items": [name],
        }
        handle = {"x": f"@state:{KEY}:{name}"}
        assert dereference(handle, stored) == {"x": [name]}
        assert f'["{name}"]' in read_state_key(f"{KEY}:{name}", values)

    # Calls made together say which value is theirs; a later one says where the
    # value it displaced went.
    assert f"{KEY}:a]" in results["a"].content
    assert f"{KEY}:b]" in results["b"].content
    assert f"The previous value is now {KEY}:" in results["c"].content
    assert f"The value from turn 1 is now {KEY}:c]" in results["d"].content


def test_displaced_values_are_dropped_before_current_ones() -> None:
    big = "x" * (MAX_TOOL_STATE_BYTES // 3)
    state = merge_tool_state({}, {"other": StateEntry(value="keep", call="0")})
    for number in range(1, 6):
        state = merge_tool_state(state, {KEY: StateEntry(value=big, call=str(number))})
    assert {"other", KEY} <= state.keys()
    assert f"{KEY}:1" not in state

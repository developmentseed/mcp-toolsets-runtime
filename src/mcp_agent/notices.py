"""Telling the user what is happening during a turn, outside the answer.

A middleware or tool calls :func:`notify`, and
:func:`~mcp_agent.streaming.stream_turn` yields the :class:`Notice` where it
falls in the turn. The API sends it as a ``run.notice`` activity.

A notice is not kept in the thread. It says what is happening now, such as
"trying again in 30 s", which is no longer true once the turn moves on. A
client that applies the run's closing ``MESSAGES_SNAPSHOT`` drops it with the
other local messages the thread does not hold. A run that fails sends no
snapshot, so the notice stays above the error it explains.

Outside a streamed turn (``run_turn``, a test calling a middleware directly) a
notice goes nowhere.
"""

from dataclasses import dataclass, field
from typing import Any

from langgraph.config import get_stream_writer


@dataclass
class Notice:
    """Something the user should know while they wait.

    ``kind`` says what it is about, for a client that styles one kind its own
    way; ``display`` is a sentence a client can show as it is; ``detail`` holds
    the facts behind it.
    """

    kind: str
    display: str
    detail: dict[str, Any] = field(default_factory=dict)


def notify(notice: Notice) -> None:
    """Send ``notice`` to the turn's stream, if there is one."""
    try:
        writer = get_stream_writer()
    except RuntimeError:  # not inside a graph run
        return
    writer(notice)

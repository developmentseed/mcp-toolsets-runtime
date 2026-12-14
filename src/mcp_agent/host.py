"""What a chat host needs to present a turn, with no UI framework in it.

A host embedding this agent has to answer two questions each turn: which tool
results carry a ``ui://`` view and what to feed it (:func:`view_props`, over
:func:`view_bundles` and :func:`view_uri_for`; :func:`view_sources` also says
which connection served each view), and what a tool call was
actually given once session state had its say (:func:`step_input`) — both the
parameters the model never saw and the ones it pointed at by name.

Nothing here imports a UI framework, so it is reachable from a base install.
A host built on a framework that registers callbacks at import time keeps that
import to itself, rather than making it a side effect of reading a tool's
``_meta``.
"""

import logging
from collections.abc import Iterable
from typing import Any, Protocol, runtime_checkable

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool


from mcp_state import (
    tool_meta,
    Receipt,
    describe,
    receipts_of,
    restore_structured,
)
from mcp_state.state import StateEntry, authored, entry_for
from mcp_runtime.titles import TITLE_ARGUMENT_META_KEY

logger = logging.getLogger(__name__)

# The _meta convention a UI-capable host reads (mcp-ui / Apps-SDK style):
# tool.metadata["_meta"]["ui"]["resourceUri"] names a ui:// resource to render.
VIEW_META_KEY = "ui"

# Who a tool is for when its ``_meta.ui`` says nothing: the MCP Apps spec's
# default, both the model and the app.
DEFAULT_VISIBILITY: tuple[str, ...] = ("model", "app")

# How many turns of view props :func:`remember_views` keeps. Bounded because a
# snapshot can hold a large image data URI.
MAX_VIEW_HISTORY = 20


@runtime_checkable
class Carries(Protocol):
    """Anything holding a tool artifact.

    ``step_input`` reads the artifact and nothing else, so it does not require a
    ``ToolMessage`` — a streamed :class:`mcp_agent.streaming.ToolFinished`
    carries the same artifact and renders identically. Stated as a protocol so
    the two surfaces cannot drift into two renderings of one receipt.
    """

    artifact: Any


async def view_sources(
    connections: dict[str, Any], required: dict[str, list[str]] | None
) -> dict[str, tuple[str, str]]:
    """Read every ``ui://`` view bundle the toolsets serve, with the connection
    each came from, as ``{uri: (connection, html)}``.

    The connection is what a view's ``tools/call`` goes to: MCP Apps proxies a
    view's calls to "the server the view came from", which is not always the
    name in its URI. A direct URL names its one connection ``server``, and an
    index may list a toolset under another name. Where two connections serve
    the same URI, the later one wins, as in :func:`view_bundles`.
    """
    # Here rather than at the top: mcp_agent.main imports this module.
    from mcp_agent.main import with_credential_support

    sources: dict[str, tuple[str, str]] = {}
    for name, client in with_credential_support(connections, required).items():
        try:
            async with client:
                for resource in await client.list_resources():
                    uri = str(resource.uri)
                    if not uri.startswith("ui://"):
                        continue
                    blocks = await client.read_resource(uri)
                    sources[uri] = (
                        name,
                        "".join(getattr(block, "text", "") for block in blocks),
                    )
        except Exception:  # noqa: BLE001, S112 - views are optional; degrade to text
            continue
    return sources


async def view_bundles(
    connections: dict[str, Any], required: dict[str, list[str]] | None
) -> dict[str, str]:
    """Read every ``ui://`` view bundle the toolsets serve, as ``{uri: html}``.

    Standard MCP: the runtime registers each view as a ``ui://<toolset>/<view>``
    resource and stamps the owning tool's ``_meta`` with that URI. A tool with
    no view has no such resource, so it renders as text exactly as before.
    :func:`view_sources` also says which connection served each one.
    """
    return {
        uri: html
        for uri, (_, html) in (await view_sources(connections, required)).items()
    }


def view_uri_for(tool: BaseTool | None) -> str | None:
    """The ``ui://`` resource a tool declares via its ``_meta``, if any."""
    ui = tool_meta(tool).get(VIEW_META_KEY)
    return ui.get("resourceUri") if isinstance(ui, dict) else None


def visibility_of(tool: BaseTool) -> tuple[str, ...]:
    """Who ``tool`` is for, by its ``_meta.ui.visibility``, or the spec's default.

    Read from the tool as the agent listed it, through :func:`tool_meta` like
    every other server declaration. **Absent**, it is the spec's default,
    :data:`DEFAULT_VISIBILITY`. **Present but unreadable** — a string, a list
    with something other than strings in it, ``null``, a ``ui`` that is not an
    object — it is nobody, and a warning names the tool. That fails closed on
    purpose: a server that wrote ``"visibility": "model"`` meant something by
    it, and of the two guesses the one that lets a view in is the one that can
    do harm. The same check decides what the agent is offered
    (:func:`for_model`) and what a view may call.
    """
    ui = tool_meta(tool).get(VIEW_META_KEY)
    if ui is None or (isinstance(ui, dict) and "visibility" not in ui):
        return DEFAULT_VISIBILITY
    declared = ui.get("visibility") if isinstance(ui, dict) else ui
    if isinstance(declared, list) and all(isinstance(each, str) for each in declared):
        return tuple(declared)
    logger.warning(
        "tool %r declares _meta.ui.visibility as %r, which is not a list of "
        "strings: treating it as visible to nobody",
        tool.name,
        declared,
    )
    return ()


def title_of(tool: BaseTool) -> tuple[str | None, str | None]:
    """The display title and argument ``tool``'s toolset declares in ``TITLES``.

    The title is read from ``annotations.title``, not the MCP tool's top-level
    ``title``: LangChain's MCP adapter keeps only the first, under
    ``metadata["mcp"]["tool"]``. ``(None, None)`` for a tool with no title; a
    client shows it by its name.
    """
    metadata = getattr(tool, "metadata", None) or {}
    annotations = ((metadata.get("mcp") or {}).get("tool") or {}).get("annotations")
    title = annotations.get("title") if isinstance(annotations, dict) else None
    if not isinstance(title, str) or not title:
        return None, None
    argument = tool_meta(tool).get(TITLE_ARGUMENT_META_KEY)
    return title, argument if isinstance(argument, str) else None


def for_model(tools: Iterable[BaseTool]) -> list[BaseTool]:
    """The tools the agent is offered: those whose visibility includes "model".

    The spec: a host "MUST NOT include tools in the agent's tool list when
    their visibility does not include "model"". An ``["app"]``-only tool is
    still listed, so a view can call it; only the model never sees it.
    """
    return [tool for tool in tools if "model" in visibility_of(tool)]


def tool_name(message: ToolMessage, new_messages: list[BaseMessage]) -> str | None:
    """The name of the tool a ToolMessage answers (its own, or from the call)."""
    if message.name:
        return message.name
    for candidate in new_messages:
        if isinstance(candidate, AIMessage):
            for call in candidate.tool_calls:
                if call["id"] == message.tool_call_id:
                    return call["name"]
    return None


def view_props(
    new_messages: list[BaseMessage],
    tool_outputs: dict[str, ToolMessage],
    view_html: dict[str, str],
    tools_by_name: dict[str, BaseTool],
    tool_state: dict[str, StateEntry] | None = None,
) -> list[dict[str, Any]]:
    """This turn's view props (``{"html", "data"}``), newest first.

    One entry per tool result whose tool declares a ``ui://`` resource that the
    session actually holds HTML for; every other result renders as text alone.

    Each view is fed its tool's *whole* structured content, reassembled by
    :func:`~mcp_state.restore_structured` from what stayed on the message and
    what capture moved into ``tool_state``. A view is written against its
    tool's return, so it must not be able to tell whether the value took the
    long way round — and with state off there is nothing to put back, which is
    the same call with an empty map.
    """
    views: list[dict[str, Any]] = []
    for message in tool_outputs.values():
        tool = tools_by_name.get(tool_name(message, new_messages) or "")
        uri = view_uri_for(tool)
        html = view_html.get(uri) if uri else None
        if not html:
            continue
        data = restore_structured(message.artifact, tool_state)
        views.insert(0, {"html": html, "data": data})
    return views


def remember_views(
    history: dict[str, list[dict[str, Any]]],
    turn_id: str,
    views: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Record a turn's views, dropping the oldest beyond :data:`MAX_VIEW_HISTORY`."""
    history[turn_id] = views
    for stale in list(history)[:-MAX_VIEW_HISTORY]:  # bound memory, keep newest
        del history[stale]
    return history


def _from_handle(
    handle: Any, receipt: Receipt, tool_state: dict[str, StateEntry] | None
) -> str:
    """A handle the model wrote, and what it turned out to hold.

    Leads with the handle as written, because that *is* the argument. Adding
    ``← <key>`` would print the key immediately to the right of itself, so only
    what the handle does not already say is appended.

    The value itself is deliberately not shown — it is in state precisely
    because it is too big for a transcript, and a step panel is no different.
    Its shape stands in for it.

    Where the call that produced the value was given a model-authored
    argument, the parameter is named. A reader looking at a result wants to
    know what it rests on, and "the model chose this" is the part that decides
    how much to trust it.

    One line summarising one call, so it names only that. The whole of
    ``entry["inputs"]`` belongs on a surface that lists stored values rather
    than calls — there the state-sourced half is what makes the chain
    walkable, and nothing else is showing it.
    """
    parts = [str(handle)]
    entry = entry_for(tool_state, receipt["key"])
    if entry:
        parts.append(describe(entry.get("value")))
    if tool := receipt.get("tool"):
        parts.append(f"from {tool}")
    if written := authored(entry):
        parts.append(f"{', '.join(written)} written by the model")
    return " · ".join(parts)


def step_input(
    arguments: dict[str, Any],
    result: Carries | None,
    tool_state: dict[str, StateEntry] | None,
) -> dict[str, Any]:
    """A tool call's arguments, with whatever session state supplied made plain.

    A handle is present in the arguments the model wrote, but only as the key:
    ``@state:dataset-search/search_datasets/area_of_interest`` names a value
    without describing it, and a reader cannot expand it into what it held or
    which tool put it there. Both are on the receipt, so both are added to it.

    Nothing of this is echoed to the model — it wrote the handle itself. A
    panel has no such cost and a reader has no such memory.
    """
    receipts = receipts_of(getattr(result, "artifact", None))
    handles = {
        parameter: receipt
        for parameter, receipt in receipts.items()
        if parameter in arguments
    }
    if not handles:
        return arguments
    return {
        **arguments,
        **{
            parameter: _from_handle(arguments[parameter], receipt, tool_state)
            for parameter, receipt in handles.items()
        },
    }

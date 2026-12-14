"""Optional per-tool display titles: how a client names a tool call to a person.

A tool's ``name`` is for the model (``search_knowledge``) and its description
is for the model too. A chat UI showing what the agent is doing needs neither:
it needs a short line a person reads, such as *Search the documentation*, and
often the one argument that tells one call from the next (*ERA5-Land
evaporation*). A toolset declares both beside its tools, in a ``TITLES``
export::

    TITLES = {
        "search_knowledge": {
            "title": "Search the documentation",
            "argument": "query",
        },
        "check_credentials": {"title": "Check your API key"},
    }

The runtime puts each title on the MCP tool twice: as ``title``, the field the
spec has a client read first, and as ``annotations.title``, its fallback. Both,
because LangChain's MCP adapter keeps a tool's ``annotations`` and ``_meta`` but
drops its top-level ``title``, so an agent built on it sees only the second.
The argument has no field in the spec, so it goes in ``_meta`` under
:data:`TITLE_ARGUMENT_META_KEY`.

All of it is advisory: a client that reads none of it shows the tool's name,
as before. ``build_server`` checks every entry at startup, so a renamed tool or
argument fails there rather than quietly showing nothing.
"""

import importlib
from collections.abc import Mapping
from typing import NotRequired, TypedDict

from mcp.server.mcpserver.tools import Tool as MCPTool
from mcp.types import ToolAnnotations

# Reverse-DNS per the MCP ``_meta`` convention, like the state keys in
# :mod:`mcp_runtime.declarations`.
TITLE_ARGUMENT_META_KEY = "io.developmentseed.toolsets/titleArgument"


class TitleDeclaration(TypedDict):
    """What a ``TITLES`` entry declares about one tool."""

    #: A short line a person reads, e.g. "Search the documentation".
    title: str
    #: The input argument whose value tells one call from another, if any.
    argument: NotRequired[str]


_KEYS = frozenset(TitleDeclaration.__annotations__)


def load_titles(module_name: str) -> dict[str, TitleDeclaration]:
    """A tools module's optional ``TITLES`` export (tool name -> title declaration).

    Raises, naming the entry at fault, unless it is a dict of tool name ->
    ``{"title": ..., "argument": ...}`` with a non-empty string ``title`` and,
    when given, a non-empty string ``argument``. Whether each tool and argument
    is real is :func:`with_title_meta`'s check, which has the tools to hand.
    """
    declared = getattr(importlib.import_module(module_name), "TITLES", {})
    where = f"{module_name}.TITLES"
    if not isinstance(declared, dict):
        raise RuntimeError(f"{where} must be a dict of tool name -> title declaration")
    checked: dict[str, TitleDeclaration] = {}
    for tool_name, entry in declared.items():
        if (
            not isinstance(tool_name, str)
            or not isinstance(entry, dict)
            or not set(entry) <= _KEYS
            or not _non_empty(entry.get("title"))
            or ("argument" in entry and not _non_empty(entry["argument"]))
        ):
            raise RuntimeError(
                f'{where}[{tool_name!r}] must be {{"title": <text>}}, optionally '
                f'with "argument": <parameter name>, not {entry!r}'
            )
        checked[tool_name] = TitleDeclaration(**entry)  # type: ignore[typeddict-item]
    return checked


def _non_empty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def with_title_meta(
    module_name: str,
    tools: list[MCPTool],
    titles: Mapping[str, TitleDeclaration],
) -> list[MCPTool]:
    """Return ``tools`` with each declared title and argument stamped on.

    Pure: inputs are left untouched; each tool ``titles`` names is replaced by
    a copy carrying ``title``, ``annotations.title`` and, when it declares an
    argument, ``_meta[TITLE_ARGUMENT_META_KEY]``. Raises, naming the offender,
    when an entry names a tool not in ``tools`` or an argument not in that
    tool's input schema.
    """
    by_name = {tool.name: tool for tool in tools}
    for tool_name, entry in titles.items():
        tool = by_name.get(tool_name)
        if tool is None:
            raise RuntimeError(
                f"{module_name}.TITLES names tool {tool_name!r}, which is not in TOOLS"
            )
        argument = entry.get("argument")
        if argument is not None and argument not in tool.parameters.get(
            "properties", {}
        ):
            raise RuntimeError(
                f"{module_name}.TITLES[{tool_name!r}] names argument {argument!r}, "
                f"which tool {tool_name!r} does not take"
            )

    def stamped(tool: MCPTool) -> MCPTool:
        entry = titles.get(tool.name)
        if entry is None:
            return tool
        annotations = tool.annotations.model_dump() if tool.annotations else {}
        update: dict[str, object] = {
            "title": entry["title"],
            "annotations": ToolAnnotations(**{**annotations, "title": entry["title"]}),
        }
        if "argument" in entry:
            update["meta"] = {
                **(tool.meta or {}),
                TITLE_ARGUMENT_META_KEY: entry["argument"],
            }
        return tool.model_copy(update=update)

    return [stamped(tool) for tool in tools]

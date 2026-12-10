"""Titles: a tool's display title and argument, stamped onto the MCP tool.

Uses a synthetic tools module, so the tests never import a real toolset.
"""

import sys
import types

import httpx
import pytest
from langchain_core.tools import tool
from mcp.types import ToolAnnotations
from starlette.testclient import TestClient

import mcp_runtime.index
from mcp_runtime.bridge import to_mcp_tool
from mcp_runtime.discovery import ToolsetService
from mcp_runtime.server import build_server
from mcp_runtime.titles import (
    TITLE_ARGUMENT_META_KEY,
    load_titles,
    with_title_meta,
)
from mcp_runtime.tool_result import ToolResult


@tool
def search(query: str, limit: int = 5) -> ToolResult:
    """Search for the query."""
    return ToolResult(message=query)


@tool
def ping() -> ToolResult:
    """Check the service."""
    return ToolResult(message="pong")


SEARCH = {"title": "Search the documentation", "argument": "query"}


def toolset_with_titles(
    monkeypatch: pytest.MonkeyPatch, package: str, titles: object = None
) -> str:
    """Register a synthetic ``<package>.tools`` and return its name.

    ``titles``, when given, is set as the module's ``TITLES``; left out, the
    module has no such export at all, as every toolset written before it.
    """
    monkeypatch.setitem(sys.modules, package, types.ModuleType(package))
    module_name = f"{package}.tools"
    module = types.ModuleType(module_name)
    module.TOOLS = [search, ping]  # type: ignore[attr-defined]
    if titles is not None:
        module.TITLES = titles  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module_name, module)
    return module_name


def test_without_the_export_there_are_no_titles(monkeypatch):
    assert load_titles(toolset_with_titles(monkeypatch, "none")) == {}


def test_load_titles_reads_the_export(monkeypatch):
    module = toolset_with_titles(
        monkeypatch, "reads", {"search": SEARCH, "ping": {"title": "Check"}}
    )
    assert load_titles(module) == {"search": SEARCH, "ping": {"title": "Check"}}


@pytest.mark.parametrize(
    "titles",
    [
        ["search"],
        {"search": "Search the documentation"},
        {"search": {}},
        {"search": {"title": ""}},
        {"search": {"title": "  "}},
        {"search": {"title": 3}},
        {"search": {"title": "Search", "argument": ""}},
        {"search": {"title": "Search", "argument": ["query"]}},
        {"search": {"title": "Search", "label": "Search"}},
    ],
)
def test_load_titles_refuses_a_bad_entry(monkeypatch, titles):
    module = toolset_with_titles(monkeypatch, "bad", titles)
    with pytest.raises(RuntimeError, match="TITLES"):
        load_titles(module)


def test_with_title_meta_stamps_and_is_pure(monkeypatch):
    tools = [to_mcp_tool(search), to_mcp_tool(ping)]
    out = with_title_meta("pure.tools", tools, {"search": SEARCH})

    stamped, untouched = out
    assert stamped.title == "Search the documentation"
    assert stamped.annotations == ToolAnnotations(title="Search the documentation")
    assert stamped.meta == {TITLE_ARGUMENT_META_KEY: "query"}
    assert untouched is tools[1]
    # The inputs are left as they were.
    assert tools[0].title is None
    assert tools[0].annotations is None
    assert tools[0].meta is None


def test_a_title_without_an_argument_adds_no_meta():
    (stamped,) = with_title_meta(
        "plain.tools", [to_mcp_tool(ping)], {"ping": {"title": "Check the service"}}
    )
    assert stamped.title == "Check the service"
    assert stamped.meta is None


def test_with_title_meta_keeps_other_meta_and_annotations():
    tool = to_mcp_tool(search).model_copy(
        update={
            "meta": {"ui": {"resourceUri": "ui://kept/panel"}},
            "annotations": ToolAnnotations(readOnlyHint=True),
        }
    )
    (stamped,) = with_title_meta("kept.tools", [tool], {"search": SEARCH})
    assert stamped.meta == {
        "ui": {"resourceUri": "ui://kept/panel"},
        TITLE_ARGUMENT_META_KEY: "query",
    }
    assert stamped.annotations == ToolAnnotations(
        title="Search the documentation", readOnlyHint=True
    )


def test_with_title_meta_refuses_an_unknown_tool():
    with pytest.raises(RuntimeError, match="'ghost', which is not in TOOLS"):
        with_title_meta("ghost.tools", [to_mcp_tool(search)], {"ghost": SEARCH})


def test_with_title_meta_refuses_an_unknown_argument():
    """A renamed parameter fails at startup, not silently in a client."""
    with pytest.raises(RuntimeError, match="argument 'q'"):
        with_title_meta(
            "renamed.tools",
            [to_mcp_tool(search)],
            {"search": {"title": "Search", "argument": "q"}},
        )


async def test_build_server_stamps_titles_and_lists_them(monkeypatch):
    toolset_with_titles(monkeypatch, "titled", {"search": SEARCH})
    server = build_server("titled", module_name="titled.tools")

    listed = {tool.name: tool for tool in await server.list_tools()}
    assert listed["search"].title == "Search the documentation"
    assert listed["search"].annotations == ToolAnnotations(
        title="Search the documentation"
    )
    assert listed["search"].meta == {TITLE_ARGUMENT_META_KEY: "query"}
    assert listed["ping"].title is None

    with TestClient(server.streamable_http_app()) as client:
        assert client.get("/health").json()["titles"] == {"search": SEARCH}


def test_build_server_refuses_a_title_for_an_unknown_tool(monkeypatch):
    toolset_with_titles(monkeypatch, "typo", {"serch": SEARCH})
    with pytest.raises(RuntimeError, match="'serch'"):
        build_server("typo", module_name="typo.tools")


def test_health_of_a_toolset_without_titles(monkeypatch):
    toolset_with_titles(monkeypatch, "untitled")
    server = build_server("untitled", module_name="untitled.tools")
    with TestClient(server.streamable_http_app()) as client:
        assert client.get("/health").json()["titles"] == {}


async def describe(health_json: dict) -> mcp_runtime.index.ToolsetEntry:
    """The index's entry for a toolset whose ``/health`` answers ``health_json``."""

    def health(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=health_json)

    async with httpx.AsyncClient(transport=httpx.MockTransport(health)) as client:
        return await mcp_runtime.index.describe(
            client,
            ToolsetService("docs", "http://mcp-docs:8000"),
            "https://mcp.example.com",
        )


async def test_the_index_carries_titles_from_health():
    entry = await describe(
        {"status": "ok", "tools": ["search"], "titles": {"search": SEARCH}}
    )
    assert entry.model_dump()["titles"] == {"search": SEARCH}


async def test_the_index_lists_no_titles_for_an_older_toolset():
    entry = await describe({"status": "ok", "tools": ["search"]})
    assert entry.titles == {}


@pytest.mark.parametrize("titles", [["search"], {"search": "Search"}, {"search": {}}])
async def test_the_index_survives_titles_it_cannot_read(titles):
    """One toolset's odd ``titles`` costs it its titles, not the whole index."""
    entry = await describe({"status": "ok", "tools": ["search"], "titles": titles})
    assert entry.status == "ok"
    assert entry.tools == ["search"]
    assert entry.titles == {}

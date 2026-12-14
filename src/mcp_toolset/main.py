"""Scaffold a new toolset: ``mcp-toolset new [--with-ui] <name>`` (kebab-case).

Run it from a consumer repo's root (one that installs ``mcp-toolsets-runtime``).
It lays down ``toolsets/<name>/`` — a Python package exporting ``TOOLS`` for the
runtime to serve — and, with ``--with-ui``, a Vite + React ``ui/`` project with
one example view wired to the example tool via a ``VIEWS`` export. The view's
bridge comes from ``@developmentseed/mcp-view`` (no vendored ``host.ts``).

The generated toolset depends on ``mcp-toolsets-runtime``; the workspace root's
``[tool.uv.sources]`` (its git tag / index pin) resolves it, so the new member
inherits whatever version the repo already tracks.
"""

import re
import shutil
import subprocess
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

app = typer.Typer(no_args_is_help=True, help=__doc__)
console = Console()


@app.callback()
def _root() -> None:
    """Keep ``new`` an explicit subcommand (and leave room for more)."""


# kebab-case: lowercase alnum groups joined by single hyphens, no leading/trailing.
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")

# Templates use __NAME__ / __PKG__ / __MCP_VIEW__ sentinels and are rendered
# with str.replace (not str.format) so TS/JSON braces and ${VITE} vars survive
# verbatim.
PYPROJECT = """\
[project]
name = "__NAME__"
version = "0.1.0"
description = "TODO: describe the __NAME__ toolset."
requires-python = ">=3.12,<3.14"
dependencies = [
    "langchain-core<2.0.0,>=1.4.6",
    "mcp-toolsets-runtime",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
"""

# Appended for --with-ui: ship the vite-built (git-ignored) bundles in the wheel.
PYPROJECT_UI_EXTRA = """
[tool.hatch.build.targets.wheel]
# Views are built by ui/ (vite) into the package's views/ dir; they are
# git-ignored build artifacts, so force them into the wheel.
artifacts = ["src/__PKG__/views/*.html"]
"""

# A toolset's deployment config file is the consuming repo's, not this
# package's: it names that repo's directories, and its shape follows whatever
# reads it. So a repo can declare its own, and the built-in templates below are
# only what a repo that declares nothing falls back to.
#
#   [tool.mcp-toolset]
#   deployment-config = [
#     { path = "toolset.yaml",     template = "infra/k8s/toolset.template.yaml" },
#     { path = "toolset.aws.yaml", template = "infra/cdk/toolset.template.yaml" },
#   ]
#
# An empty list means a new toolset gets no deployment file at all.
CONFIG_TABLE = "mcp-toolset"
CONFIG_KEY = "deployment-config"

# The fallback, for a repo that declares nothing: write the file matching the
# deployment directory it has. The two are not translations of each other —
# Helm values name Kubernetes concepts and the AWS file names Fargate ones — so
# a repo gets the file it can act on and nothing pointing at a directory it
# does not have.
CHARTS_DIR = "charts"
INFRA_DIR = "infra"

TOOLSET_YAML = """\
# Optional Helm values overrides for this toolset (see charts/mcp-toolset/values.yaml).
{}
"""

TOOLSET_AWS_YAML = """\
# Optional deployment overrides for this toolset, read by the stack in infra/.
#
#   size:    a Fargate cpu/memory combination; omit for the smallest
#   env:     plain environment variables
#   secrets: environment variables read from Parameter Store, one path each
#
# size: { cpu: 256, memory: 512 }
# env:
#   EXAMPLE_URL: https://example.org
# secrets:
#   API_TOKEN: /mcp-toolsets/<instance>/__NAME__/api-token
{}
"""


def _declared_files(root: Path) -> list[tuple[str, str]] | None:
    """Read ``[tool.mcp-toolset] deployment-config``, if the repo declares one.

    ``None`` means it declares nothing, which is not the same as declaring an
    empty list: the first falls back to guessing from directories, the second
    says "write no deployment file".
    """
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return None
    table = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    entries = table.get("tool", {}).get(CONFIG_TABLE, {}).get(CONFIG_KEY)
    if entries is None:
        return None
    if not isinstance(entries, list):
        raise ValueError(f"{CONFIG_KEY} must be a list of {{path, template}} tables")

    files = []
    for entry in entries:
        if not isinstance(entry, dict) or {"path", "template"} - entry.keys():
            raise ValueError(
                f"each {CONFIG_KEY} entry needs a path and a template, got {entry!r}"
            )
        path, template = str(entry["path"]), str(entry["template"])
        if Path(path).is_absolute() or ".." in Path(path).parts:
            raise ValueError(f"{CONFIG_KEY} path must stay inside the toolset: {path}")
        source = root / template
        if not source.is_file():
            # Loudly, because the alternative is a toolset scaffolded without
            # the one file its deployment reads.
            raise ValueError(f"{CONFIG_KEY} template not found: {template}")
        files.append((path, source.read_text(encoding="utf-8")))
    return files


def deployment_files(root: Path) -> list[tuple[str, str]]:
    """The deployment config files a new toolset in this repo should get.

    What the repo declares, if it declares anything. Otherwise the file
    matching the deployment directory it has: a repo that chose one target has
    pruned the other, so writing both would leave a file naming a directory
    that is gone — inert, and noticed only when someone edits it and nothing
    happens.

    A repo with neither directory still gets the Helm file. That is what every
    consumer got before any of this existed, and a repo laid out some third way
    is one to declare rather than guess at.
    """
    declared = _declared_files(root)
    if declared is not None:
        return declared

    files = []
    if (root / CHARTS_DIR).is_dir():
        files.append(("toolset.yaml", TOOLSET_YAML))
    if (root / INFRA_DIR).is_dir():
        files.append(("toolset.aws.yaml", TOOLSET_AWS_YAML))
    return files or [("toolset.yaml", TOOLSET_YAML)]


INIT_PY = '"""__NAME__ toolset."""\n'

TOOLS_PY = '''\
"""LangChain tools for __NAME__."""

from langchain_core.tools import tool

from mcp_runtime.tool_result import ToolResult


# Tools are ``async def`` by default: a tool that does any I/O must be, and
# almost every real tool does. Declare one ``def`` only when it is pure
# computation, which the runtime runs in a thread pool at a thread per call.
@tool
async def example(query: str) -> ToolResult:
    """TODO: describe what this tool does (the docstring is the MCP schema)."""
    return ToolResult(message=f"you said: {query}")


TOOLS = [example]

# How a chat UI names a call of a tool to a person, instead of its name, and
# the argument whose value tells one call from the next (optional):
# TITLES = {"example": {"title": "Echo a query", "argument": "query"}}
'''

TOOLS_PY_UI = '''\
"""LangChain tools for __NAME__."""

from typing import NotRequired

from langchain_core.tools import tool

from mcp_runtime.tool_result import ToolResult


class ExampleResult(ToolResult):
    """A greeting plus who it was for — the data the panel view renders."""

    name: NotRequired[str]


# Tools are ``async def`` by default: a tool that does any I/O must be, and
# almost every real tool does. Declare one ``def`` only when it is pure
# computation, which the runtime runs in a thread pool at a thread per call.
@tool
async def example(name: str = "world") -> ExampleResult:
    """TODO: describe what this tool does (the docstring is the MCP schema)."""
    return ExampleResult(message=f"Hello, {name}!", name=name)


TOOLS = [example]

# How a chat UI names a call of a tool to a person, instead of its name, and
# the argument whose value tells one call from the next (optional):
# TITLES = {"example": {"title": "Greet someone", "argument": "name"}}

# Map a tool to a UI view. The view is built from ui/ into
# src/__PKG__/views/<view-id>.html and rendered by any MCP Apps host (Claude.ai,
# ChatGPT, ...), fed this tool's structuredContent. Views are progressive
# enhancement: the message + data above still stand alone in a plain client.
VIEWS = {"example": "panel"}

# A view runs under the host's Content Security Policy, which by default blocks
# every remote fetch. If it loads data, tiles, fonts or scripts from elsewhere,
# declare those origins per view (served as its _meta.ui.csp):
# VIEW_CSP = {"panel": {"connectDomains": ["https://api.example.com"]}}
'''

TEST_PY = """\
import asyncio

from mcp_runtime.budget import assert_result_fits

from __PKG__.tools import example


# ``asyncio.run`` keeps this working under plain pytest. A repo that configures
# pytest-asyncio in auto mode can write ``async def test_example()`` and await.
def test_example():
    result = asyncio.run(example.ainvoke({"query": "hi"}))
    assert result == {"message": "you said: hi"}


# A plain MCP client shows its model the whole result. Call each tool with its
# largest input here: this fails over the size budget and warns when the
# message doesn't answer on its own.
def test_example_fits_a_plain_client():
    assert_result_fits(asyncio.run(example.ainvoke({"query": "hi"})))
"""

TEST_PY_UI = """\
import asyncio

from mcp_runtime.budget import assert_result_fits

from __PKG__.tools import example


# ``asyncio.run`` keeps this working under plain pytest. A repo that configures
# pytest-asyncio in auto mode can write ``async def test_example()`` and await.
def test_example():
    result = asyncio.run(example.ainvoke({"name": "dev"}))
    assert result == {"message": "Hello, dev!", "name": "dev"}


# A plain MCP client shows its model the whole result. Call each tool with its
# largest input here: this fails over the size budget and warns when the
# message doesn't answer on its own.
def test_example_fits_a_plain_client():
    assert_result_fits(asyncio.run(example.ainvoke({"name": "dev"})))
"""

UI_PACKAGE_JSON = """\
{
  "name": "__NAME__-ui",
  "private": true,
  "version": "0.1.0",
  "type": "module",
  "scripts": {
    "typecheck": "tsc --noEmit",
    "build": "tsc --noEmit && VIEW=panel vite build",
    "dev": "VIEW=${VIEW:-panel} vite"
  },
  "dependencies": {
    "@developmentseed/mcp-view": "__MCP_VIEW__",
    "react": "^18.3.1",
    "react-dom": "^18.3.1"
  },
  "devDependencies": {
    "@types/node": "^22.10.2",
    "@types/react": "^18.3.12",
    "@types/react-dom": "^18.3.1",
    "@vitejs/plugin-react": "^4.3.4",
    "typescript": "^5.6.3",
    "vite": "^6.0.7",
    "vite-plugin-singlefile": "^2.1.0"
  }
}
"""

UI_TSCONFIG = """\
{
  "compilerOptions": {
    "target": "ES2020",
    "useDefineForClassFields": true,
    "lib": ["ES2020", "DOM", "DOM.Iterable"],
    "module": "ESNext",
    "skipLibCheck": true,
    "moduleResolution": "bundler",
    "allowImportingTsExtensions": true,
    "isolatedModules": true,
    "moduleDetection": "force",
    "noEmit": true,
    "jsx": "react-jsx",
    "strict": true,
    "noUnusedLocals": true,
    "noUnusedParameters": true,
    "noFallthroughCasesInSwitch": true
  },
  "include": ["src", "vite.config.ts"]
}
"""

UI_VITE_CONFIG = """\
import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

// Build one self-contained view per pass (VIEW=<id>), inlined into a single
// HTML file in the Python package's views/ dir, where the runtime serves it as
// ui://<toolset>/<id>. Add a view: a new <id>.html + src/<id>.tsx, a VIEWS
// entry in tools.py, and a build pass in package.json's "build" script.
const view = process.env.VIEW;
if (!view) {
  throw new Error("set VIEW=<view-id> (e.g. VIEW=panel vite build)");
}

export default defineConfig({
  plugins: [react(), viteSingleFile()],
  build: {
    outDir: resolve(__dirname, "../src/__PKG__/views"),
    emptyOutDir: false,
    rollupOptions: {
      input: { [view]: resolve(__dirname, `${view}.html`) },
    },
  },
});
"""

UI_PANEL_HTML = """\
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>panel</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/panel.tsx"></script>
  </body>
</html>
"""

UI_PANEL_TSX = """\
import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { onData, sendMessage } from "@developmentseed/mcp-view";

import "./styles.css";

// Mirror the tool's ToolResult (ExampleResult in tools.py). The host injects
// the whole structuredContent as this view's payload.
interface ExampleResult {
  message: string;
  name?: string;
}

function App() {
  const [data, setData] = useState<ExampleResult | null>(null);
  useEffect(() => {
    onData<ExampleResult>(setData);
  }, []);

  if (!data) return <div className="panel">Loading…</div>;
  return (
    <div className="panel">
      <p>{data.message}</p>
      {/* Interactions advance the chat: this becomes a user message, which the
          model reads and can act on with another tool. */}
      <button onClick={() => sendMessage(`Greet ${data.name ?? "everyone"} again`)}>
        Again
      </button>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
"""

UI_STYLES_CSS = """\
:root {
  color-scheme: light dark;
}
body {
  margin: 0;
  font: 14px/1.5 system-ui, -apple-system, sans-serif;
}
.panel {
  padding: 16px;
  display: flex;
  flex-direction: column;
  align-items: start;
  gap: 12px;
}
.panel button {
  border: 0;
  border-radius: 8px;
  padding: 8px 14px;
  background: #2563eb;
  color: #fff;
  font-weight: 600;
  cursor: pointer;
}
.panel button:hover {
  filter: brightness(1.08);
}
"""


def mcp_view_range() -> str:
    """The npm range for the bridge that matches this runtime.

    ``@developmentseed/mcp-view`` is released from this repo in the same
    version as the wheel, so the version installed here names the bridge to
    scaffold against. A hard-coded range is what went stale: the scaffold sat
    on ``^0.1.0`` through eight minor releases.

    Only the release triple is used, so a local build whose version carries a
    suffix still names a published range.
    """
    try:
        installed = version("mcp-toolsets-runtime")
    except PackageNotFoundError:  # pragma: no cover - the wheel is what ships this
        return "*"
    triple = re.match(r"(\d+\.\d+\.\d+)", installed)
    return f"^{triple.group(1)}" if triple else "*"


def _render(template: str, name: str, pkg: str) -> str:
    return (
        template.replace("__NAME__", name)
        .replace("__PKG__", pkg)
        .replace("__MCP_VIEW__", mcp_view_range())
    )


def scaffold(root: Path, name: str, with_ui: bool) -> list[Path]:
    """Write a new toolset under ``root/toolsets/<name>``; return files written.

    Pure filesystem work — no ``uv``/network — so it's unit-testable. Raises
    ``ValueError`` on a non-kebab name or an existing toolset directory.
    """
    if not NAME_RE.match(name):
        raise ValueError(
            "toolset name must be kebab-case (lowercase letters, digits, hyphens)"
        )
    pkg = name.replace("-", "_")
    toolset = root / "toolsets" / name
    if toolset.exists():
        raise ValueError(f"{toolset} already exists")

    pkg_dir = toolset / "src" / pkg
    pkg_dir.mkdir(parents=True)
    (toolset / "tests").mkdir()

    def write(rel: str, template: str) -> Path:
        dest = toolset / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(_render(template, name, pkg), encoding="utf-8")
        return dest

    pyproject = PYPROJECT + (PYPROJECT_UI_EXTRA if with_ui else "")
    written = [
        write("pyproject.toml", pyproject),
        *(write(rel, template) for rel, template in deployment_files(root)),
        write(f"src/{pkg}/__init__.py", INIT_PY),
        write(f"src/{pkg}/tools.py", TOOLS_PY_UI if with_ui else TOOLS_PY),
        write(f"tests/test_{pkg}.py", TEST_PY_UI if with_ui else TEST_PY),
    ]
    if with_ui:
        written += [
            write("ui/package.json", UI_PACKAGE_JSON),
            write("ui/tsconfig.json", UI_TSCONFIG),
            write("ui/vite.config.ts", UI_VITE_CONFIG),
            write("ui/panel.html", UI_PANEL_HTML),
            write("ui/src/panel.tsx", UI_PANEL_TSX),
            write("ui/src/styles.css", UI_STYLES_CSS),
        ]
    return written


@app.command()
def new(
    name: Annotated[str, typer.Argument(help="Toolset name (kebab-case).")],
    with_ui: Annotated[
        bool,
        typer.Option("--with-ui", help="Also scaffold a Vite + React ui/ view."),
    ] = False,
) -> None:
    """Scaffold ``toolsets/<name>/`` in the current repo and register it."""
    root = Path.cwd()
    try:
        written = scaffold(root, name, with_ui)
    except ValueError as error:
        console.print(f"[red]error: {error}[/red]")
        raise typer.Exit(1) from None

    pkg = name.replace("-", "_")
    for path in written:
        console.print(f"[green]created[/green] {path.relative_to(root)}")

    # Register it in the workspace (adds it to the root's dependencies). Best
    # effort: the scaffold above is the real work, so a missing/failed uv only
    # downgrades to a printed manual step.
    uv = shutil.which("uv")
    if uv is not None:
        try:
            subprocess.run([uv, "add", name], check=True)  # noqa: S603
            console.print(f"[green]registered[/green] {name} in the workspace")
        except (subprocess.CalledProcessError, OSError):
            console.print(f"[yellow]run `uv add {name}` to register it[/yellow]")
    else:
        console.print(
            f"[yellow]uv not found — run `uv add {name}` to register it[/yellow]"
        )

    console.print(
        f"\nNext: edit toolsets/{name}/src/{pkg}/tools.py, then run your tests."
    )
    if with_ui:
        console.print(
            "Build the view before serving (needs node):\n"
            f"  cd toolsets/{name}/ui && npm install && npm run build\n"
            f"Then: TOOLSET={name} uv run mcp-serve"
        )


#: The authoring skill, shipped in the wheel so it matches the pinned version.
SKILL = Path(__file__).parent / "skill" / "SKILL.md"

#: Where an agent looks for skills in a repo.
SKILL_DIR = Path(".claude") / "skills" / "writing-mcp-toolsets"

#: The installed skill, as a consuming repo's documents should spell it.
#: ``as_posix`` because this goes into markdown, which uses forward slashes
#: wherever it is written.
SKILL_PATH = SKILL_DIR.joinpath(SKILL.name).as_posix()

#: The file read by agents that do not discover `.claude/skills/` themselves.
#: Codex reads it, and so does Cursor — whose documentation calls it an
#: alternative to `.cursor/rules`. Claude Code needs no pointer at all. So one
#: file covers the field, and it is the only extra thing `--install` writes:
#: a `.cursor/rules/*.mdc` would be a third format, carrying a `description`
#: of its own to keep current, for a tool that already reads this one.
AGENTS_FILE = Path("AGENTS.md")

#: What `--install` leaves in AGENTS_FILE. Only the path is load-bearing: the
#: skill's content stays in SKILL.md, so this never goes stale and is not a
#: second place to keep current.
#: Wrapped for the rendered text, not for this source: SKILL_PATH is 48
#: characters, so wrapping the f-string evenly would leave the file ragged.
AGENTS_POINTER = f"""\
## Writing an MCP toolset

Read `{SKILL_PATH}` first.

It covers the plugin contract, typed returns, the async rule, session state,
per-user credentials and UI views.
"""


def point_agents_file_at_skill(root: Path) -> tuple[Path, bool]:
    """Point ``AGENTS.md`` at the installed skill. Returns it, and whether it changed.

    Appends rather than replacing, which is the opposite of how the skill
    itself is installed: that file is our copy and a re-run should overwrite
    it, while this one belongs to the consuming repo and may be long.

    ``SKILL_PATH`` is the marker a re-run looks for, so the line survives being
    reworded or moved without a second copy appearing underneath it — a repo
    re-runs this after every runtime bump.
    """
    target = root / AGENTS_FILE
    if target.is_file():
        existing = target.read_text(encoding="utf-8")
        if SKILL_PATH in existing:
            return target, False
        body = existing.rstrip("\n") + "\n\n" + AGENTS_POINTER
    else:
        body = AGENTS_POINTER
    target.write_text(body, encoding="utf-8")
    return target, True


@app.command()
def skill(
    install: Annotated[
        bool,
        typer.Option(
            "--install",
            help=f"Copy it to {SKILL_DIR}, and point {AGENTS_FILE} at it.",
        ),
    ] = False,
) -> None:
    """Print the authoring skill's path, or install it into this repo.

    The skill ships inside the wheel, so it always matches the runtime version
    the repo pins rather than whatever is on a branch somewhere.

    ``--install`` also leaves a pointer in ``AGENTS.md``, creating it or
    appending to one already there: an agent that reads that file never looks
    under ``.claude/skills/`` and would otherwise not know the skill exists.
    """
    if not install:
        console.print(str(SKILL))
        return

    root = Path.cwd()
    if not (root / "pyproject.toml").is_file():
        # Both writes are relative to the working directory, and getting that
        # wrong fails silently rather than loudly: a `.claude/skills/` nested
        # in a subdirectory is never read, while the `AGENTS.md` beside it is
        # — Cursor takes nested ones — so the pointer resolves correctly to a
        # skill no agent loads. Refusing beats writing that.
        console.print(
            "[red]error: no pyproject.toml here, so this is not the repo "
            "root[/red]\n"
            "--install writes .claude/skills/ and AGENTS.md relative to the "
            "working directory, and an agent reads neither from a "
            "subdirectory. Re-run from the root."
        )
        raise typer.Exit(1)

    destination = root / SKILL_DIR / SKILL.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(SKILL.read_text(encoding="utf-8"), encoding="utf-8")
    console.print(f"[green]installed[/green] {destination.relative_to(root)}")

    agents, written = point_agents_file_at_skill(root)
    relative = agents.relative_to(root)
    console.print(
        f"[green]pointed[/green] {relative} at it"
        if written
        else f"{relative} already points at it"
    )
    console.print(
        "Re-run after a runtime bump — this is a copy, not a link, so it does "
        "not follow the pin on its own."
    )

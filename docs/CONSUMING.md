# Consuming `mcp-toolsets-runtime`

This is what a repo that installs the runtime has to do. There are four
personas. Most repos are the first, and the rest combine freely.

**1. Serving tools.** You have toolsets and want to expose them as MCP
servers. You need `mcp_runtime` and the plugin contract, and nothing else.

**2. Rendering tool results as UI views.** A view follows the **MCP Apps**
standard, so what you render it in decides how much work there is
([UI views](#3-ui-views-rendered-by-any-mcp-apps-host)):

| Where it renders | What you need |
| --- | --- |
| an external host (Claude.ai, ChatGPT, Goose, VS Code) | [3a](#3a-declare--build-the-bundle) and [3b](#3b-the-view-side-bridge-developmentseedmcp-view), nothing more |
| your own frontend | the host end of the same `ui/*` bridge, or a standard MCP Apps client ([3c](#3c-rendering-views-in-your-own-frontend)) |

Your own frontend is a host like any other. Views you build yourself want the
`@developmentseed/mcp-view` npm bridge in every case.

**3. Running your own agent.** You drive MCP tools from your own LangGraph
agent rather than the bundled chat host. You need the `[state]` extra to keep
large tool values out of the model's context
([Session state](#4-session-state-keeping-large-values-out-of-the-model)).

**4. Serving an agent over HTTP.** You want a chat backend rather than a chat
UI: your own frontend, with AG-UI over SSE between them. You need the `[api]`
extra ([Serving the agent over HTTP](#5-serving-the-agent-over-http-mcp_agent_api)).
This layers over persona 3 but does not require it. The bundled agent serves as
it is, with no agent code of your own.

Personas 2 and 3 are independent. Your own frontend can talk to the bundled
agent, and your own agent can serve an external host. Doing both means
[3a](#3a-declare--build-the-bundle) and
[3b](#3b-the-view-side-bridge-developmentseedmcp-view) plus
[4](#4-session-state-keeping-large-values-out-of-the-model).

## The provider is the deployment's

`build_agent` takes the model and the key as arguments, so how they reach it
is yours to decide. The two bundled entry points, `mcp-agent` and
`create_app`'s default factory, read `PROVIDER_MODEL` and `PROVIDER_API_KEY`
from the environment or a `.env` at startup.

Either way, a hosted deployment holds a provider key and every visitor's turn
spends it. So put authentication in front of anything you expose. Supply your
own `build=` factory if you want the key to come from somewhere else.

The package ships no provider package, so install the one you need at
image-build time, such as `uv pip install langchain-anthropic`.

Deployment scaffolding is a consumer concern. For a Dockerfile and a Helm chart
for the hosted chat, see `Dockerfile.chat` and `charts/mcp-chat` in
[`mcp-toolsets`](https://github.com/developmentseed/mcp-toolsets).

---

## 1. Install

[![PyPI](https://img.shields.io/pypi/v/mcp-toolsets-runtime?label=PyPI)](https://pypi.org/project/mcp-toolsets-runtime/)

It's on PyPI, so it is an ordinary dependency with no source override:

```toml
# pyproject.toml
dependencies = [
    "mcp-toolsets-runtime",          # base: mcp_runtime + mcp_cli
    # "mcp-toolsets-runtime[state]", # your own agent (see "Session state")
    # "mcp-toolsets-runtime[agent]", # build_agent/run_turn + host helpers
    # "mcp-toolsets-runtime[api]",   # the agent over HTTP, on top
]
```

```bash
uv lock && uv sync
```

`uv.lock` pins the exact version that resolved. That pin, not a number in
this document, is what makes your builds reproducible. **Upgrade** with
`uv lock --upgrade-package mcp-toolsets-runtime`.

The package is pre-1.0, where a minor release may break. If you'd rather take
those deliberately, bound the dependency at the next minor in your own
`pyproject.toml`. What 0.11 breaks, and what to check, is in
[6](#6-upgrading-from-010-to-011-mcp-2); what 0.12 changes is in
[7](#7-upgrading-from-011-to-012); what 0.14 changes is in
[8](#8-upgrading-from-013-to-014).

The console scripts are `mcp-serve`, `mcp-serve-local`, `mcp-index` and
`mcp-cli` (all in the base install), and `mcp-agent` (needs `[agent]`). The HTTP
API has no script of its own. It is an ASGI application, served with
`uvicorn mcp_agent_api.app:app` (needs `[api]`).

---

## 2. Author a toolset (the plugin contract)

**Working with a coding agent?** This package ships a skill covering this
section as a procedure: the contract, the async rule, errors, naming, and a
mapping table for porting an existing codebase into tools. It ships in the
wheel, so it matches the version the repo pins.

```bash
uv run mcp-toolset skill --install   # writes the skill, and points AGENTS.md at it
uv run mcp-toolset skill             # or just print its path
```

Run `--install` from your repo root. Both paths it writes are relative to the
working directory. From a subdirectory neither is read: a nested
`.claude/skills/` is never loaded, while a nested `AGENTS.md` is. It refuses
where there is no `pyproject.toml` rather than install somewhere silent.

`--install` writes `.claude/skills/writing-mcp-toolsets/`, then adds a pointer
to `AGENTS.md`. It creates that file, or appends to one already there. An agent
that reads it never looks under `.claude/skills/`, and would otherwise not know
the skill exists. The pointer names the path and nothing else, so it does not go
stale as the skill changes. A re-run recognises one that is already there rather
than adding a second.

Re-run `--install` after a runtime bump. It copies the skill rather than linking
it. One pointer is enough for the field: Codex reads `AGENTS.md`, and so does
Cursor, whose own documentation calls it an alternative to `.cursor/rules`.
Claude Code finds the skill without a pointer at all. So no `.cursor/rules` file
is written, and a repo using Cursor needs no extra step.

Scaffold one with the bundled generator, run from your repo root. It lays down
the package and its tests, adds a Vite view wired to
`@developmentseed/mcp-view` if you pass `--with-ui`, then runs `uv add` to put
it in the workspace:

```bash
mcp-toolset new my-toolset            # or: mcp-toolset new my-toolset --with-ui
```

It also writes a **deployment config file**: the one your deployment reads for
that toolset's secrets, size and variables. That file belongs to your repo, not
to this package. It names your directories, and its shape follows whatever
reads it. So declare it, and the scaffolder copies your own template:

```toml
# your repo's root pyproject.toml
[tool.mcp-toolset]
deployment-config = [
  { path = "toolset.yaml",     template = "infra/k8s/toolset.template.yaml" },
  { path = "toolset.aws.yaml", template = "infra/cdk/toolset.template.yaml" },
]
```

`path` is where the file lands inside the new toolset. `template` is a file in
your repo, copied with `__NAME__` and `__PKG__` substituted. An empty list means
a new toolset gets no deployment file at all. A missing template is an error
rather than a warning, because the alternative is a toolset scaffolded without
the one file its deployment reads.

Declare nothing and the scaffolder guesses from your layout, which is enough
for a repo laid out the way this package's own template is:

- `toolset.yaml` (Helm values) if there is a `charts/` directory;
- `toolset.aws.yaml` if there is an `infra/` one;
- both if you have both, and the Helm file if you have neither.

The rest of this section is what that scaffold contains. `mcp_runtime` discovers
a toolset by convention. Given `TOOLSET=my-toolset`, it imports
`my_toolset.tools` and reads module-level exports:

```python
# toolsets/my-toolset/src/my_toolset/tools.py
from typing import NotRequired

from langchain_core.tools import tool
from mcp_runtime.tool_result import ToolError, ToolResult


class SearchResult(ToolResult):
    """One data key per thing the tool publishes."""

    datasets: NotRequired[list[dict]]


@tool
async def search(query: str) -> SearchResult | ToolError:
    """One-line docstring. It becomes the tool's MCP description (required)."""
    return SearchResult(message=f"results for {query}", datasets=[...])


TOOLS = [search]  # required: non-empty list of tools
# VIEWS = {"search": "gallery"}  # optional: tool_name -> view_id (see "UI views")
# VIEW_CSP = {"gallery": {"resourceDomains": ["https://cdn.example.com"]}}  # optional
# VISIBILITY = {"search": ["model"]}  # optional: tool_name -> who it is for
# TITLES = {"search": {"title": "Search the catalogue", "argument": "query"}}  # optional
# CREDENTIAL_HEADERS = ["X-My-Token"]  # optional: headers read off the transport
```

- **`TOOLS`**: every tool must return a `ToolResult`. Its annotations become
  the MCP output schema, and `build_server` rejects a tool that doesn't at
  startup. Declare tools `async def`. A tool that does I/O has to be, and the
  runtime hands a sync one to a thread pool, at a thread per call. Keep `def`
  for pure computation.
- **`ToolError`**: the failure half of the same contract, with an `error` kind
  and a `detail` the model reads. Union it into the return annotation of any
  tool that can fail in a way the model should see and act on, and return it
  rather than raising.

  Two failures stay exceptions: a missing credential
  (`MissingCredentialError`, which tells the *caller* to send a header) and a
  bug in the tool. The model sees the first one's message but not the second's.
  A raised exception reaches it as `Error executing tool <name>` and nothing
  more, with the traceback in the server log. So a failure the model should
  read is a returned `ToolError`, or a raised
  `mcp.server.mcpserver.exceptions.ToolError`, which keeps its text.
- **`CREDENTIAL_HEADERS`**: names of headers the tools read off the transport.
  The runtime derives the server `instructions` from these, so the model is
  told that a credential rides the connection and it shouldn't ask the user for
  it. The credential never enters the model context.
- **`VIEWS`**, **`VIEW_CSP`** and **`VISIBILITY`**: see
  [UI views](#3-ui-views-rendered-by-any-mcp-apps-host).
- **`TITLES`**: how a client shows a call of the tool to a person, for a chat
  UI that lists what the agent is doing. `title` is a short line such as
  *Search the catalogue*; `argument`, optional, names the input whose value
  tells one call from the next, such as `query`. The runtime puts the title on
  the MCP tool as `title` and as `annotations.title`, and the argument in
  `_meta["io.developmentseed.toolsets/titleArgument"]`, since MCP has no field
  for it. Both titles, because LangChain's MCP adapter keeps `annotations` and
  `_meta` but drops the top-level `title`: an agent built on it reads
  `tool.metadata["mcp"]["tool"]["annotations"]["title"]`. The agent API's
  `GET /connections` lists them per tool. A tool left out shows its name, as
  before.

**A tool can ask the user.** When a tool needs something only the user can
give, call `ask` with the question and a pydantic model of the answer:

```python
from pydantic import BaseModel, Field

from mcp_runtime.questions import ask


class Year(BaseModel):
    year: int = Field(ge=1940, le=2026, description="The year to download")


@tool
async def pick_year() -> ToolResult:
    """Pick a year, asking the user which."""
    chosen = ask("Which year?", Year)  # None when the user declined
    return ToolResult(message=f"picked {chosen.year}" if chosen else "no year chosen")
```

The first time through, the call ends at `ask` and the agent puts the question
to the user. The agent then calls the tool again, from the start, and this time
`ask` returns an instance of the model, or `None` if they declined. So ask
before any work that should happen once, and ask once per call: several things
go in one model, not in a sequence of asks. Fields are strings, numbers,
booleans and `Literal` choices, optional or with defaults, which is what an MCP
client can draw; `Field` bounds, lengths, patterns and descriptions reach the
client too, as do `date` and `HttpUrl`. A JSON schema dict in place of the
model is answered as a dict. Tests reach the second half with `answered`, as
`header_context` gives a credential:

```python
with answered({"year": 2024}):
    assert pick_year.invoke({}) == {"message": "picked 2024"}
with answered(None):
    assert pick_year.invoke({}) == {"message": "no year chosen"}
```

Which clients can answer is in [5g](#5g-questions-from-the-agent-interrupt).

A tool may also tag a parameter `NotAuthored` (see
[Session state](#4-session-state-keeping-large-values-out-of-the-model)). Which
half of that is optional depends on which end you control:

- **The tag is optional.** An agent built on `mcp_state` keeps large values out
  of the model's context whether or not you use it. Tagging makes it cheaper and
  safer.
- **The agent is not.** Keeping a value out of the context is entirely the
  client's work. Serve the same toolset to Claude.ai, ChatGPT or any other MCP
  client and none of it happens. The tag is advertised in `_meta`, nothing reads
  it, and large values land in the transcript as they always would.

So tag for the benefit of agents that understand it, and size your tool returns
on the assumption that a client might not.

Serve it:

```bash
TOOLSET=my-toolset mcp-serve         # serves this toolset's tools over MCP
```

`HOST` and `PORT` say where it listens. `MCP_PATH_PREFIX` says where it
*answers*. Unset, the endpoint is `/mcp` and health is `/health`. Set to
`/my-toolset`, they move to `/my-toolset/mcp` and `/my-toolset/health`.

Use it when many toolsets share one domain and whatever routes them cannot
rewrite a path away. A Kubernetes Ingress can, which is why the charts strip
`/<toolset>` and the container sees `/mcp`. An AWS Application Load
Balancer cannot. A forward action passes on the path it received, so each
toolset has to answer on its own.

`/health` keeps answering at the root as well as under the prefix, because the
two have different callers. A load balancer's health check and `mcp-index`
reach the container directly, below whatever routing added the prefix. The
prefixed one is what the published URL promises a person.

### Serving all of them at once, locally

`mcp-serve` runs one toolset per process, which is what production wants: every
toolset its own service, behind one entry point, with `mcp-index` presenting
them as one directory. Locally you have neither, so `mcp-serve-local` builds
that same shape in a single process:

```bash
mcp-serve-local                      # from your repo root
```

Each toolset is mounted at `/<toolset>`, so `/<toolset>/mcp` and
`/<toolset>/health` are the paths production serves. `/` returns the same
directory document `mcp-index` returns. `mcp-cli`, `mcp-agent` and any MCP
client already consume it:

```bash
mcp-cli call forecast city=Lisbon --url http://localhost:8000/weather/mcp
mcp-agent chat http://localhost:8000/     # every toolset, one agent
```

With no `TOOLSETS` set, it serves every directory under `./toolsets` that has a
`pyproject.toml`, which is the layout `mcp-toolset new` produces. That only
supplies the *names*. Each one is still resolved by importing `<name>.tools`, so
they must be installed in the environment you run from.

If your toolsets live somewhere else, either name them (`TOOLSETS=a,b`), in
which case the directory is never read, or point `TOOLSETS_DIR` at them. `HOST`
and `PORT` work as they do for `mcp-serve`.

### Serving the directory in production (`mcp-index`)

`mcp-index` is the deployed counterpart of that `/` route. It is one service
beside the toolsets that:

1. asks the platform which toolsets are **running**;
2. asks each one's `/health` for its tool names;
3. serves the aggregate.

It asks every time rather than reading a list fixed at deploy time. So a toolset
that failed to start is absent from the directory instead of advertised.

```bash
PUBLIC_URL=https://mcp.example.com mcp-index
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `PUBLIC_URL` | *required* | External base URL the toolsets are served under |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Where the index itself listens |
| `MCP_INDEX_DISCOVERY` | `kubernetes` | `kubernetes` or `ecs` |
| `MCP_ECS_CLUSTER` | none | Cluster to list; required when discovery is `ecs` |
| `MCP_ECS_TOOLSET_PORT` | `8000` | Port to address a toolset on when its registration names none |

**`kubernetes`** lists Services in the index's own namespace that carry the
`mcp-toolsets/toolset` label, and addresses each by its Service name. It needs
nothing installed and no credentials beyond the pod's service account, which
must be allowed to `get` and `list` services in that namespace.

**`ecs`** lists services on `MCP_ECS_CLUSTER` tagged `mcp-toolsets/toolset`, and
addresses each by the Cloud Map registration ECS made for it. So a service must
be both tagged and registered to appear. Install the extra
(`mcp-toolsets-runtime[aws]`) and give the index's task role:

```
ecs:ListServices, ecs:DescribeServices,
servicediscovery:GetService, servicediscovery:GetNamespace
```

Selecting `ecs` without the extra, or without a cluster, fails at startup
rather than serving an empty directory with a 200.

`/?network=internal` lists each toolset at its own address (`http://<service>:8000/mcp`)
instead of under `PUBLIC_URL`. Point an agent running beside the toolsets at
it, so it reaches them directly. That matters once the public routes are
gated, below.

### Gating the toolsets for public MCP clients (`MCP_GATE_*`)

A toolset authenticates no one. Inside a platform that is right; on a public
host it means anyone can call it. Claude, ChatGPT and Gemini can connect to a
remote MCP server, but only one that runs the MCP authorization flow. An
organisation's identity provider rarely lets clients register themselves for
that, so the index can run the flow itself, in front of one confidential
OpenID Connect client of yours:

```bash
pip install "mcp-toolsets-runtime[gate]"
PUBLIC_URL=https://mcp.example.com \
MCP_GATE_OIDC_DISCOVERY_URL=https://idp.example.com/realms/r/.well-known/openid-configuration \
MCP_GATE_CLIENT_ID=... MCP_GATE_CLIENT_SECRET=... MCP_GATE_KEY=... \
mcp-index
```

With `MCP_GATE_*` set, the index serves the OAuth metadata, `/oauth/register`,
`/oauth/authorize` and `/oauth/token`, and `/<toolset>/mcp` itself. It hands
each sign-in on to the provider with your client, verifies the provider's
token on every call (signature, issuer, expiry, `azp`), and forwards the call
to the toolset without the token. So route the public host's paths to the
index alone, not to the toolsets.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MCP_GATE_OIDC_DISCOVERY_URL` | *required* | The provider's `.well-known/openid-configuration` |
| `MCP_GATE_CLIENT_ID` / `_SECRET` | *required* | Your client. Its redirect URIs must allow `<PUBLIC_URL>/oauth/callback` |
| `MCP_GATE_KEY` | *required*, 32+ chars | Seals client IDs and codes. Changing it makes every client sign in again |
| `MCP_GATE_ACCEPTED_AZP` | `[client id]` | JSON list: the clients whose tokens a toolset accepts |
| `MCP_GATE_SCOPE` | `openid email` | Asked of the provider |
| `MCP_GATE_REDIRECT_URIS` | Claude's and ChatGPT's callbacks | JSON list of where clients may be sent back to; `*` at the end is a prefix. Loopback is always allowed |
| `MCP_GATE_CLIENTS` | `[]` | JSON list of `{client_id, client_secret, redirect_uris}`, for a client that cannot register itself |

How each client identifies itself:

| Client | How | Callback |
| --- | --- | --- |
| Claude Code | client ID metadata document | loopback, any port |
| Claude (web) | metadata document or `/oauth/register` | `https://claude.ai/api/mcp/auth_callback` |
| ChatGPT | metadata document or `/oauth/register` | `https://chatgpt.com/connector_platform_oauth_redirect` |
| Gemini CLI | `/oauth/register` | loopback |
| Gemini Enterprise | `MCP_GATE_CLIENTS`; enter the endpoints, ID and secret in its admin console | `https://vertexaisearch.cloud.google.com/oauth-redirect` |

`MCP_GATE_REDIRECT_URIS` is the setting to get right. A client may only be
sent back to a URI on that list, and a metadata document is only fetched from
a host on it. Widen it to an arbitrary site, and anyone can register a client,
send a signed-in user a link, and receive that user's token.

The gate keeps no state: any replica serves any step, and a restart signs no
one out. It returns the provider's own tokens, so a refresh goes to the
provider, and tokens are checked by `azp` rather than bound to one server as
the MCP spec would like: most realms mint no audience a server can ask for.

**Per-user credentials.** A toolset that reads `CREDENTIAL_HEADERS` gets them
from the gate too, if you build the index yourself and pass `credentials`: a
function from the toolset's name, the verified token and its claims to the
headers to add. Use it to swap the user's token for that user's API key:

```python
from mcp_runtime.gate import GateSettings
from mcp_runtime.index import build_app, discovery_backend


async def credentials(toolset: str, token: str, claims: dict) -> dict[str, str]:
    if toolset != "my-toolset":
        return {}
    return {"x-my-token": await api_key_for(claims["sub"], token)}


app = build_app(public_url, discovery_backend(settings), GateSettings(), credentials)
```

An exception from it answers the call with a 503; return `{}` when the user
simply has no key, so the toolset reports the credential as missing.

### How the runtime finds your toolset

Discovery is a **Python import**, not a directory scan. `TOOLSET=<name>` is
converted from kebab case to snake case, and the runtime imports `<name>.tools`
(`my-toolset` becomes `import my_toolset.tools`). So the one requirement is
that your toolset package is **installed in the environment** you serve from.
It has to be on the Python import path, not in any particular folder.
`mcp-toolset new` handles this by running `uv add`, which adds the toolset to
your dependencies so that `uv sync` installs it editable.

A typical consumer repo:

```text
your-repo/
├── pyproject.toml            # deps: mcp-toolsets-runtime
│                             # [tool.uv.workspace] members = ["toolsets/*"]
├── uv.lock
└── toolsets/
    └── my-toolset/
        ├── pyproject.toml    # name = "my-toolset"; deps: mcp-toolsets-runtime
        └── src/
            └── my_toolset/   # importable package ("my-toolset" → "my_toolset")
                ├── __init__.py
                └── tools.py   # exports TOOLS (+ optional VIEWS / CREDENTIAL_HEADERS)
```

The `src/` layout is just the standard Python "src layout". The folder path
plays no part in discovery; only the installed, importable package name does.
That's why a toolset can live wherever you like (a nested path, or even a
separate distribution) as long as it ends up on the import path.

**Custom module or non-conventional layout.** To point the runtime at a module
that doesn't match the `<name>.tools` convention, set `TOOLSET_MODULE`:

```bash
TOOLSET=my-toolset TOOLSET_MODULE=my_pkg.mcp_tools mcp-serve
```

### Testing the contract

You don't write the assertions: **`build_server` is the conformance check**.
Every clause is validated there, and each one raises at startup rather than on
a user's call:

| Checked | Raised by |
| --- | --- |
| the module imports, and exports a non-empty `TOOLS` | `load_tools` |
| every entry is a LangChain `BaseTool` | `load_tools` |
| every tool returns a `ToolResult`, with a required `message` | `to_mcp_tool` |
| `CREDENTIAL_HEADERS` is a list of header names | `load_credential_headers` |
| every `VIEWS` entry names a real tool, with a built bundle on disk | `load_views` |
| every `VIEW_CSP` entry names a served view, with known fields and only origins | `load_view_csp` |
| `VISIBILITY` maps tool names to non-empty lists of `"model"` and `"app"` | `load_visibility` |
| every `VISIBILITY` entry names a real tool | `with_view_meta` |
| `TITLES` maps tool names to `{"title": ...}`, optionally with an `"argument"` | `load_titles` |
| every `TITLES` entry names a real tool, and an argument that tool takes | `with_title_meta` |
| every `NotAuthored` sits on a parameter that exists | `with_state_meta` |

What the runtime *can't* ship is the **list of toolsets**. Discovery is by
Python import, not a directory scan, so only your repo knows which toolsets
exist and where their names come from. That makes the test about three lines:

```python
import pytest
from mcp_runtime.server import build_server

TOOLSETS = ["my-toolset", "other-toolset"]  # or read [tool.uv.workspace] members


@pytest.mark.parametrize("toolset", TOOLSETS)
def test_toolset_conforms(toolset: str) -> None:
    build_server(toolset)  # raises if the toolset breaks the contract
```

`build_server` binds no port and starts nothing, so this is a fast unit test.
[`mcp-toolsets`](https://github.com/developmentseed/mcp-toolsets) has a
`test_contract.py` that does exactly this over its workspace members.

### Sizing results

The runtime agent moves a result's data fields into session state, so its
model reads the `message` alone. A plain MCP client (Claude Code, ChatGPT,
Gemini CLI) gets the `message` as the result's text, and may also show its
model `structuredContent`, with every data field. Clients cap what they take:
Claude Code cuts off at 25,000 tokens, Gemini CLI at 40,000 characters, and a
client on the Python SDK fails the call past 1 MiB. So:

- **The `message` answers on its own.** Data fields are for state, views and
  other tools. A tool whose answer is only in its data ("Found 6 records.")
  costs the agent an `inspect_state` call and gives a plain client less.
- **A result stays under about 20,000 characters**, text and structured
  together. Move a large payload (a geometry, an image) behind an app-only
  tool that the view calls (`VISIBILITY`, see
  [UI views](#3-ui-views-rendered-by-any-mcp-apps-host)), and return an id
  instead.

`mcp-serve` logs a warning for a result over `MCP_RESULT_BUDGET` (default
20,000 characters), naming the tool, and at startup for a `tools/list` over
`MCP_DEFINITIONS_BUDGET` (default 20,000). A client sends the definitions with
every request, so a long docstring costs on every call. A tool's docstring is
sent once, as its `description`.

Check a tool's worst case in its tests:

```python
from mcp_runtime.budget import assert_result_fits


async def test_the_largest_search_fits():
    result = await search.ainvoke({"query": "temperature", "limit": 50})
    assert_result_fits(result)  # fails over budget; warns on a stub message
```

---

## 3. UI views (rendered by any MCP Apps host)

A view is a pre-built HTML bundle. The runtime serves it as an MCP resource,
`ui://<toolset>/<id>` (MIME `text/html;profile=mcp-app`), and stamps it onto the
owning tool's `_meta`.

Because it follows the **MCP Apps** standard
(`modelcontextprotocol/ext-apps`), it renders inline in **any MCP Apps host**,
such as Claude.ai, ChatGPT, Goose and VS Code. That takes no host-specific work
from you, because the runtime already serves the spec's MIME type and speaks
the `ui/*` postMessage bridge.

Views are progressive enhancement. A tool's `message` and structured content
still stand alone in a plain MCP client that can't render them.

A toolset with views also advertises the MCP Apps extension,
`io.modelcontextprotocol/ui`, in its capabilities. The runtime serves views
through the MCP SDK's own `mcp.server.apps`, so this happens with no work from
you. Only a client speaking the 2026-07-28 protocol sees it, because the older
handshake has no field for extensions.

For the common case (your server connected to Claude.ai or ChatGPT), you only do
**[3a](#3a-declare--build-the-bundle) and
[3b](#3b-the-view-side-bridge-developmentseedmcp-view)**.
[3c](#3c-rendering-views-in-your-own-frontend) is for when the host is a
frontend of your own.

### 3a. Declare + build the bundle

Declare `VIEWS = {tool_name: view_id}` and ship a built bundle at
`<package>/views/<view_id>.html`. `build_server` validates the wiring at
startup: an unknown tool or a missing bundle stops it. How you build the bundle
(Vite or anything else) is your repo's concern. See the `toolsets/*/ui/` setup
in [`mcp-toolsets`](https://github.com/developmentseed/mcp-toolsets).

**Declaring what a view may fetch (`VIEW_CSP`).** A host renders a view under
a Content Security Policy. When the `ui://` resource declares none, the MCP
Apps spec has the host apply a restrictive default: `connect-src 'none'`, and
scripts, styles, images and fonts from the bundle itself only. A view that
fetches data, or loads tiles, fonts or scripts from elsewhere, declares those
origins:

```python
VIEWS = {"places_find": "map"}
VIEW_CSP = {
    "map": {
        "connectDomains": ["https://tiles.openfreemap.org"],
        "resourceDomains": ["https://tiles.openfreemap.org", "blob:"],
    }
}
```

The runtime serves each entry as that view's `_meta.ui.csp`, on
`resources/list` and `resources/read` alike. The fields are the spec's:

| Field | Becomes, in the host's CSP |
| --- | --- |
| `connectDomains` | `connect-src`: `fetch`, XHR, WebSocket |
| `resourceDomains` | `script-src`, `style-src`, `img-src`, `font-src`, `media-src` |
| `frameDomains` | `frame-src`: nested iframes |
| `baseUriDomains` | `base-uri` |

`build_server` checks every entry and stops on one that is wrong, naming it:
the key must be a view id that `VIEWS` serves, the field one of the four
above, and each value an `https://` origin, a `wss://` origin in
`connectDomains`, or `blob:` or `data:` in `resourceDomains` or
`connectDomains`. An origin may carry a port (1 to 65535) and a `*.` wildcard
over at least two labels (`https://*.example.com`, not `https://*.com`), and
no path. A host builds its policy from these strings and must not allow
anything you did not declare, so a declaration is the most a view can reach.
A host may still allow less.

**`http://` and `ws://` cannot be declared, `http://localhost` included.** A
view runs inside a host served over HTTPS, where plain HTTP is mixed content
that browsers block or a host refuses anyway. To point a view at a service on
your machine, serve it over HTTPS (a local certificate, for example from
`mkcert`, or a tunnel that gives it an `https://` URL) and declare that origin.

`blob:` is there for map libraries. MapLibre GL starts its tile worker from a
`blob:` URL, and the spec's policy has no `worker-src`, so the worker falls
back to `script-src`, which only `resourceDomains` widens. Listing `blob:`
there lets the worker start. Note what that costs: `blob:` or `data:` in
`resourceDomains` goes into `script-src` too, as well as into the image,
style, font and media directives.

`/health` lists each view's declaration under `views`
(`{"map": {"csp": {...}}}`, with `null` for a view that declared none), and the
index carries it per toolset. So you can review what a deployment's views may
fetch without reading their code. A toolset without `VIEW_CSP` serves its views
with no `_meta.ui.csp`, exactly as before.

A view fetching its own toolset's data needs no `connectDomains`: `callTool`
([3b](#3b-the-view-side-bridge-developmentseedmcp-view)) goes to the host over
`postMessage`, not over the network. `VIEW_CSP` is for third-party assets,
such as a basemap's tiles, fonts and styles.

**Declaring who a tool is for (`VISIBILITY`).** MCP Apps puts
`_meta.ui.visibility` on a tool: `"model"` is the agent's tool list, `"app"` a
view's `tools/call`. A tool that declares none is for both, the spec's
default. Name a tool in `VISIBILITY` to narrow it:

```python
VISIBILITY = {
    "request_data": ["model"],  # writes or spends: never from a view
    "boundary_for_map": ["app"],  # only a view calls it; the model never sees it
}
```

The runtime stamps each entry into the tool's `_meta.ui`, beside its
`resourceUri` when it has a view. `build_server` stops on an entry that names a
tool not in `TOOLS`, or whose value is not a non-empty list of `"model"` and
`"app"`. Per tool rather than per view, because the spec puts visibility on the
tool. `/health` lists the declarations under `visibility`, and the index
carries them per toolset.

The bundled agent honours both halves: it leaves a tool whose visibility does
not include `"model"` out of the model's tool list, as the spec requires of a
host, and the view-call route ([5c](#5c-the-routes)) refuses one whose
visibility does not include `"app"`.

### 3b. The view-side bridge (`@developmentseed/mcp-view`)

[![npm](https://img.shields.io/npm/v/%40developmentseed%2Fmcp-view?label=npm)](https://www.npmjs.com/package/@developmentseed/mcp-view)

Your bundle talks to whatever host embeds it through the standard `ui/*`
protocol. Import that bridge from the npm package instead of vendoring `host.ts`:

```ts
import { callTool, onData, sendMessage } from "@developmentseed/mcp-view";

onData((data) => render(data));       // the tool's structuredContent, from the host
button.onclick = () => sendMessage("run the next thing"); // a user turn back to the chat
const more = await callTool("places_get", { place_id }); // a tool's result, for the view alone
```

`callTool` is MCP Apps' `tools/call`. The host runs the tool on the server the
view came from and answers the view alone, so nothing enters the conversation
and no model turn is spent. Use it for what the view needs to draw itself, such
as a geometry too large for the model's context. A host runs only tools whose
`_meta.ui.visibility` includes `"app"`; a tool that declares none is visible to
both, which is the spec's default. `callTool` resolves with the result, including
one with `isError: true`, as the SDK's `callServerTool` does, and rejects when
the host refuses the call. The bundled web client answers a view's calls only where the deployment has turned
them on ([5c](#5c-the-routes)).

A third thing happens with no code of yours. The bridge watches your document
and tells the host how tall it is, using the `ui/notifications/size-changed`
notification the MCP Apps protocol defines. A host that acts on it sizes your
view to its content; the bundled web client does, between 44 and 1000 pixels. A
host that ignores it keeps whatever sizing it already had. Either way your
bundle stays the same, so do not measure or post a height yourself.

This works with any host: the exact same bundle runs in Claude.ai, ChatGPT and
any host of your own. It's a public package on npm, so it needs no registry
configuration or auth, in your repo or in CI. From your `ui/` project:

```bash
npm install @developmentseed/mcp-view
```

It shares its version with the Python package, so the two move together.

### 3c. Rendering views in your own frontend

Your own frontend is a host like any other. You have two ways in, and neither
changes your toolsets or their bundles:

- **Embed with a standard MCP Apps client**, which handles the `ui/*` protocol
  for you.
- **Implement the host end yourself.** Fetch the `ui://<toolset>/<id>`
  resource, render it in an iframe, and speak the `ui/*` postMessage protocol
  back. The web client this package ships does exactly that, so read
  `js/agent-ui` as the reference implementation.

  If the frame is yours to size, act on `ui/notifications/size-changed`. The
  `View` component in `js/agent-ui/src/chat.tsx` shows one way, clamped at both
  ends. If the frame is fixed, ignore it.

Either way you do
**[3a](#3a-declare--build-the-bundle) and [3b](#3b-the-view-side-bridge-developmentseedmcp-view)**.
If your frontend also drives its own agent, add
[Session state](#4-session-state-keeping-large-values-out-of-the-model).

---

## 4. Session state (keeping large values out of the model)

Some tool inputs and outputs are too large for a model to handle: a clip
geometry, an item collection, a raster footprint. `mcp_state` moves such a value
from the tool that produced it to the tool that needs it. It travels through
your agent's state and never enters the conversation.

All of this happens in the **client**, and the difference between the two ends
matters:

- **Any server works, unmodified**, including ones that know nothing about this
  runtime. [Tagging](#4c-naming-things-and-the-one-tag-worth-adding) makes it
  cheaper and safer, but it is not what makes it work.
- **Only an `mcp_state` client works**: the bundled agent, or your own wired up
  as below. An external MCP host does none of it, so a toolset served to
  Claude.ai or ChatGPT gets no benefit from being tagged.

The full contract, with two decision flowcharts and four worked scenarios, is in
[SESSION-STATE.md](./SESSION-STATE.md). A runnable version is in
[`examples/session-state/`](../examples/session-state/).

**The bundled agent has this on already.** `mcp-agent` and the HTTP API wire
everything in 4b for you, so pointing either at your toolsets is the fastest way
to see tagging pay off.

Set `MCP_AGENT_STATE=0` (in the environment or `.env`) to build the plain agent
instead. Every value then goes through the transcript, with no capture and no
injection. That is what you want if your host renders tool results straight off
the message, or installs middleware of its own.

It also checkpoints conversations, so both the transcript and `tool_state`
belong to a `thread_id` rather than to the caller:

| `MCP_AGENT_CHECKPOINT` | Store | Use it for |
| --- | --- | --- |
| unset / `memory` | in-process | local dev, demos, a single replica nobody expects to resume |
| a `postgres://` URL | PostgreSQL, via the `[checkpointing-postgres]` extra | anything that restarts, or runs more than one replica |

Embedding it in your own process instead? `build_agent(..., checkpointer=...)`
takes any LangGraph saver and makes no assumptions about it. Configure the
connection pool, schema and lifecycle however you already do; the environment
variable never comes into it.

Omit it and each call gets a fresh in-process saver. That is right for building
one agent and wrong for building several, because two agents with separate
savers cannot see each other's threads. If you rebuild agents and expect
conversations to survive, hold one `Checkpointing` (an async context manager)
and pass its `saver()` every time.

### 4a. Extending the bundled agent

Before assembling your own agent (below), check whether the options on
`build_agent` cover you. A host with its own system prompt, its own local tools
or its own callbacks does not need to fork anything:

```python
built = await build_agent(
    url,
    model,
    api_key,
    # Replaces the bundled default. With state on, SESSION_STATE_PROMPT is
    # appended to it: it tells the model how state notes, @state:<key> handles
    # and host-filled parameters work, and asks it to carry the provenance the
    # state notes record into its answers. Pass state_prompt= to use your own
    # wording, or None to append nothing.
    system_prompt=MY_PROMPT,
    extra_tools=[load_skill],  # your own tools, added as given
    middleware=[TracingMiddleware()],  # runs after StateCaptureMiddleware
)
```

The bundled default is built exactly this way, from
`mcp_agent.main.BASE_PROMPT` plus `SESSION_STATE_PROMPT`. The plain agent
(`MCP_AGENT_STATE=0`) gets `BASE_PROMPT` alone, so the prompt never describes
machinery that is not wired. Assembling your own agent instead
([4b](#4b-wiring-it-into-your-own-agent))? The fragment works with any host, so
append it to your prompt whenever the three state pieces are installed.

The bundled default also gets today's date on every model call, from the
`mcp_agent.main.todays_date` middleware, so a model whose training ends before
today does not treat recent data as the future. Your own prompt does not get
it: add `todays_date` to `middleware` if you want it.

`extra_tools` are yours, not MCP tools. They are neither bound to session state
nor rewritten. `middleware` runs on top of `StateCaptureMiddleware` rather than
replacing it, so capture and handles keep working.

Both agents, with session state on or off, also carry
`mcp_agent.interrupted_tool_calls.repair_interrupted_tool_calls`. A run can be
cancelled while a tool is running: a client closes the stream, or a pod is
rolled mid-turn. The checkpoint then holds the model's tool call with no result,
and providers reject every later turn on that thread. The repair closes such a
call with an error `ToolMessage` at the start of the next turn, so the thread
heals instead.

`build_agent` returns a `BuiltAgent` with four fields:

- `agent`;
- `connections`;
- `tools`, as loaded, before binding;
- `required`, the credential headers each toolset declares, discovered with the
  connections.

Take `required` from here rather than looking it up again. A second lookup can
disagree with what the agent was actually wired with.

`run_turn` returns a `TurnResult`:

- `history` and `new_messages`;
- `answer`;
- `sidecar`, the thread's `tool_state`;
- `citations`, the ids the model put on `reference` content blocks;
- `follow_ups`, the questions the agent offers to answer next (see
  [5h](#5h-follow-up-questions-follow_ups));
- `interrupts`, the questions the turn stopped on (see
  [5g](#5g-questions-from-the-agent-interrupt)).

`run_turn` also takes a `config`, merged into the runnable config passed to
`ainvoke`, for attaching per-turn callbacks or metadata. `thread_id` always wins
over anything set in its `configurable`.

**Streaming the same turn.** `mcp_agent.streaming.stream_turn` takes the same
arguments and is an async generator, for a surface that shows a token before the
turn ends. It yields, in order of arrival:

| Event | What it carries |
| --- | --- |
| `AnswerChunk` | `text`, a piece of the answer |
| `ToolStarted` | `id`, `name`, and the `arguments` the model wrote |
| `ToolFinished` | `id`, `name`, `content`, `artifact`, plus `received` (receipts for what session state supplied) and `published` (`{field: state key}` for what it stored) |
| `StateChanged` | `state`, the session state after a tool wrote to it, accumulated |
| `Notice` | `kind`, `display` and `detail`: something the user should know while they wait, such as a model call being asked again |
| `TurnFinished` | `result`, the identical `TurnResult`, always last |

```python
async for event in stream_turn(agent, "clip chirps to my area", thread_id):
    match event:
        case AnswerChunk(text):
            print(text, end="", flush=True)
        case ToolFinished(name=name, received=received) if received:
            print(f"\n{name} was handed {list(received)} from state")
        case TurnFinished(result):
            sources = result.citations
```

A caller wanting one answer can consume the stream and keep only
`TurnFinished`. That is what makes this a superset of `run_turn` rather than a
fork of it.

It gets three things right that a loop of your own would have to:

- Tool results reach the token channel as well as the update channel. So answer
  text is `AIMessageChunk` from the model node and nothing else.
- Receipts ride `ToolMessage.artifact` rather than content.
- An update's `tool_state` names only what that node wrote. So `StateChanged`
  carries a running total, and the turn's final state is read back from the
  checkpointer.

### 4b. Wiring it into your own agent

You only need this if you are *not* using the bundled agent. It needs the
`[agent]` extra, because `with_credential_support` comes from `mcp_agent` and is
what builds one client per connection.

There are three pieces, and all three are required:

```python
from langchain.agents import create_agent
from mcp_agent.main import list_tools, with_credential_support
from mcp_state import (
    SESSION_STATE_PROMPT,
    StateCaptureMiddleware,
    bind_all_injected,
    make_inspect_state,
    owners,
    publications,
    state_keys,
    with_server_name,
)

# Loaded per server, so each tool records where it came from. langchain.mcp
# records the serving server on metadata, but not in this form. Without this,
# an undeclared capture cannot be keyed `<toolset>/<tool>/<field>` like a
# declared one. `with_credential_support` builds one client per connection, and
# `list_tools` gives each call a session of its own. Through a shared session,
# a call that overlapped another user's would carry that user's credentials.
tools = [
    with_server_name(tool, server)
    for server, client in with_credential_support(connections, None).items()
    for tool in await list_tools(client)
]
published = publications(tools)

agent = create_agent(
    model,
    [
        *bind_all_injected(tools),
        # Pass `CheckpointHistory(saver)` as the second argument if you keep
        # conversations. See "Reading a key as it stood earlier" below.
        make_inspect_state(state_keys(published)),
    ],
    system_prompt=MY_PROMPT + "\n\n" + SESSION_STATE_PROMPT,
    middleware=[StateCaptureMiddleware(published, owners=owners(tools))],
)
```

- **`StateCaptureMiddleware`** moves large values out of tool returns into
  `tool_state`, and leaves a `[state updated: …]` note in their place. It
  declares `mcp_state.AgentState` as its `state_schema`. So adding it is what
  puts the `tool_state` namespace and its reducer on the graph, and you do not
  pass `state_schema` yourself.

  That reducer caps the namespace at `MAX_TOOL_STATE_BYTES` (8 MB of stored
  values), evicting the oldest writes first. Nothing else limits it, and capture
  writes on every tool call.
- **`bind_all_injected`** rewrites tool schemas so that a model can name a
  stored value. It substitutes the value at call time, and refuses the calls it
  cannot serve.
- **`make_inspect_state`** makes an `inspect_state` tool, for when the *model*
  needs to read a stored value rather than pass it on. Everything in
  `tool_state` is readable. `state_keys(published)` is passed so that a read
  that misses can say "declared, but no tool has published it yet" instead of
  "no such key".

**`inspect_state` is a coroutine, so drive the graph asynchronously.** Use
`await agent.ainvoke(...)` or `stream_turn`, not `agent.invoke(...)`. A tool
that reads a key as it stood at an earlier turn has to reach the host's
conversation store, and there is no synchronous way in. A graph invoked
synchronously does not fail when it is built. It fails when the model first
calls the tool, which is in front of a user.

The fourth piece is optional, but do not skip it: append `SESSION_STATE_PROMPT`
to your system prompt. The machinery works without it. But the model then meets
state notes, `@state:<key>` handles and handle-only parameters with no
explanation, and nothing asks it to carry provenance into its answers.

**Reading a key as it stood earlier.** This is optional, and only worth wiring
if you keep conversations. The plain key reads as the latest call's value, so a
model that reads it to compare with an earlier one gets a well-formed value and
compares the current one with itself.

`make_inspect_state` takes a second argument for that: anything satisfying
`mcp_state.ThreadHistory`, which is one async method returning what state held
at a given turn. If you checkpoint with LangGraph, `mcp_agent` has the adapter:

```python
from mcp_agent.history import CheckpointHistory

make_inspect_state(state_keys(published), CheckpointHistory(saver))
```

It takes the *saver*, not the agent, because tools are built before the graph
they run in. `mcp_agent.with_session_state` does this for you whenever it is
given a checkpointer.

Omit it, and `inspect_state` reads the present and nothing else. A `turn=`
argument then answers that the deployment keeps no turn history.

Pass one, and the model can ask for a key as it stood at turn *n*. When there is
no value, it is also told which of two things happened: the conversation never
had that turn, or the turn has been pruned. Pruned means the value existed and
is gone. That is an answer. Reading the current value instead would be a wrong
answer stated confidently.

Your own store works just as well. Implement `snapshot(thread_id, turn)`,
returning `Snapshot(state={key: entry}, retained=<turn numbers you still hold>,
total=<turns the thread has had>)`. All three fields matter:

- `state` of `None`, with the turn inside `total`, is what says *pruned* rather
  than *never happened*.
- `retained` is what a pruned answer offers instead of a value: the turns that
  are still worth asking about.
- `total` is what tells those two cases apart.

It takes the turn so that only one turn's state has to travel. On a thread
carrying geometries, the difference between that and every turn's state is an
order of magnitude of memory. The count a read reports is of turns that *wrote*
the key, so every turn it names is one your `snapshot` can serve.

**Rendering a tool call in your own host.** A handle *is* in the arguments the
model produced, but only as the `@state:<key>` string. That names a value
without saying what it held or which tool published it, and a reader cannot
expand it.

`receipts_of(message.artifact)` returns `{parameter: Receipt}` for everything
session state supplied: the key it came from, and the tool that published it.
The entry that key holds adds one more thing, `inputs`: where each argument of
the call that *produced* it came from, either another key or `"model"`.

`authored(entry)` narrows that to the parameters the model wrote, which is the
part worth showing. "This value rests on something the model chose" is what
decides how much to trust a result. `mcp_agent.host.step_input` is the worked
example. That module holds the host-side helpers and imports no UI framework,
so a base install can reach it.

`inputs` is recorded and never enforced. Nothing refuses a call on it, and
`NotAuthored` does not consult it. A value the model wrote, laundered through a
tool that echoed it, still resolves. What changes is that you can see it.

**If your agent has state of its own**, pass a `state_schema` subclassing
`mcp_state.AgentState`. LangChain merges a middleware's schema with the one you
pass, so both sets of channels are present:

```python
class HostState(AgentState):
    run_id: str


agent = create_agent(model, tools, state_schema=HostState, middleware=[...])
```

> **The one thing that bites.** Handle resolution is a LangGraph
> `InjectedState` mechanism, so it runs wherever a tool executes. But
> **capture is agent middleware**. Assemble a bare `StateGraph`/`ToolNode`
> instead of `create_agent`, and you get resolution with no capture. Nothing is
> ever stored, so there is never anything to name, and no error tells you.

> **Compile with a checkpointer.** `tool_state` lives on graph state, so
> without one every turn starts empty. Capture runs, the next turn finds nothing
> to name, and no error says so. With one, state and transcript both belong to
> the `thread_id` and persist for free. Pass `create_agent(..., checkpointer=...)`.
> `InMemorySaver` is enough for local dev, and `AsyncPostgresSaver` for anything
> that restarts or scales past one replica.
>
> A checkpointed agent should also carry
> `mcp_agent.interrupted_tool_calls.repair_interrupted_tool_calls` in its
> `middleware`. Without it, a run cancelled mid-tool leaves a tool call with no
> result, and every later turn on that thread fails at the provider
> ("Not the same number of function calls and responses", on Mistral).

> **If you also render UI views.** Capture moves the payload off the tool
> message, so rebuild each view's data with
> `restore_structured(message.artifact, tool_state)` rather than reading
> `ToolMessage.artifact` directly. It does nothing to an uncaptured message, so
> call it unconditionally. See `view_props` in `mcp_agent/host.py` for a worked
> version, and "Sharp edges and limits" in
> [SESSION-STATE.md](./SESSION-STATE.md).

Capture is by size (`DEFAULT_CAPTURE_BYTES`, 2 kB) as well as by declaration.
`StateCaptureMiddleware(published, capture_undeclared=None)` turns the size path
off, if you want capture strictly as declared.

### 4c. Naming things, and the one tag worth adding

**A `ToolResult` data key is a public name.** Every field except `message` is
captured into session state under `<toolset>/<tool>/<field>`. The agent's model
reads that key when it decides which stored value a later call should use, and
that call may be in a different toolset. Nothing else passes between two
toolsets: no shared vocabulary, no imports, no registry.

So name for what the value is, not what type it is:

```python
class SearchResult(ToolResult):
    area_of_interest: NotRequired[dict]  # not `geometry`
```

`geometry` is a poor name because a coverage footprint is also a geometry, and
the two are identical JSON. A model handed the wrong one produces confident
nonsense, and nothing in this system will notice.

**`NotAuthored` is the one tag.** It says a model must not write this
parameter's value. It says nothing about types, and nothing about session
state:

```python
from typing import Annotated

from langchain_core.tools import tool
from mcp_runtime.declarations import NotAuthored
from mcp_runtime.tool_result import ToolResult


@tool
async def clip_raster(
    dataset_id: str,
    aoi: Annotated[dict, NotAuthored()],
) -> ToolResult: ...
```

Use it where a plausible-looking invention is worse than no answer: a
2000-vertex catchment boundary, an item collection, a bounding box that has to
be *the* one under discussion. A 2000-vertex boundary and four numbers are both
"geometry", and only you know which of them a model could produce.

It requires nothing of a client. How much it does depends on how much of this
the client implements:

| Client | Effect |
| --- | --- |
| ignores `_meta` | the parameter behaves normally, and the model fills it |
| reads the description | advisory: the served schema says the value must already exist |
| implements `mcp_state` | the schema accepts only `@state:<key>` |

Tagging something that is not a parameter fails at `build_server`, rather than
going unnoticed until a client connects. Toolsets advertise what they publish
and what they will not write on `/health` (`state.produces`,
`state.not_authored`), and the index aggregates them. So you can see a
deployment's data flow without speaking MCP.

---

## 5. Serving the agent over HTTP (`mcp_agent_api`)

This needs the `[api]` extra, which is `[agent]` plus `ag-ui-protocol`. An API
deployment installs no UI framework, because the web client it serves is a
prebuilt bundle.

The setup is your frontend, this runtime's agent, and
[AG-UI](https://github.com/ag-ui-protocol/ag-ui) over Server-Sent Events between
them. There are three layers, plus the web client, and you enter at whichever
layer you already have an application for:

| Module | What it is | What you supply |
| --- | --- | --- |
| `mcp_agent_api.app` | a `FastAPI`, agent connected in its lifespan, page included | nothing, or a build factory |
| `mcp_agent_api.routes` | an `APIRouter` over an already-built agent | your app, lifespan and middleware |
| `mcp_agent_api.events` | one turn as AG-UI events | your transport |
| `mcp_agent_api.ui` | the built web client, as two more routes | where your routes are |

Each layer is the one below it plus a decision: `create_app` calls
`create_router`, which calls `agui_events`. So entering at the top costs nothing
you cannot undo by dropping a layer later.

A runnable version of all of it, with a backend laid out the way a deployment
is, is in [`examples/agui-events/`](../examples/agui-events/).

**You may not need a frontend at all.** `[api]` ships one (see
[5f](#5f-the-bundled-web-client)) and `create_app` serves it. So the first thing
you can deploy here is a container, not a project.

**This one holds the provider key.** `PROVIDER_MODEL` and `PROVIDER_API_KEY`
are read from the environment at startup and belong to the deployment. A
visitor is never asked for one. The credential headers in
[5e](#5e-credentials) are a separate case: a visitor may supply those, and the
client keeps them in the browser.

### 5a. The whole service

```bash
uv run uvicorn mcp_agent_api.app:app --port 8000
```

`MCP_URL`, `PROVIDER_MODEL` and `PROVIDER_API_KEY` come from the environment or
a `.env`. `MCP_AGENT_STATE` and `MCP_AGENT_CHECKPOINT` mean here exactly what
they mean in [4](#4-session-state-keeping-large-values-out-of-the-model). So an
API deployment gets session state and resumable threads on the same terms as the
bundled host.

`MCP_AGENT_API_VIEW_CALLS` (default off) lets views call the tools of the
toolset that served them through `POST /views/{toolset}/{view}/call`. It takes `true`, `1`, `yes`
or `on`, and `false`, `0`, `no`, `off` or empty; anything else stops the
process at startup. Read [5c](#5c-the-routes) for what that call bypasses
before you turn it on.

`MCP_AGENT_API_CORS_ORIGINS` is
comma-separated (`https://a,https://b`) rather than JSON, because that is what
someone writes in a Helm values file. Leave it unset for a UI on the same
origin, or one reached through a dev server's proxy, and no CORS middleware is
added at all.

`MCP_AGENT_API_REFRESH_SECONDS` (default `1800`) is how often the agent is
built again. When the tools' names, descriptions or arguments have changed, the
new agent replaces the old one, so a redeployed toolset reaches the model
without restarting the API. A turn already running finishes on the agent it
started with, and a failed build keeps the current agent. The view bundles
behind `/views` are re-read on the same interval. `0` reads both once, as
before.

`MCP_AGENT_MAX_MESSAGE_CHARS` and `MCP_AGENT_MAX_TOKENS` limit a turn; both
are unset, and so unlimited, by default. A user message longer than
`MCP_AGENT_MAX_MESSAGE_CHARS` characters is refused with `413` before the model
runs ([5c](#5c-the-routes)). `MCP_AGENT_MAX_TOKENS` is passed to the model as
`max_tokens`. It caps every model call, the tool-calling steps included, so
size it for the longest answer you want: an answer that reaches it stops
mid-sentence. A factory of your own reads the same settings by default:
`build_agent` takes `max_tokens=` and `create_router` takes
`max_message_chars=`, and either one given explicitly wins over the
environment.

`PROVIDER_REASONING_EFFORT` sets how hard a reasoning model thinks before it
answers, passed to the model as `reasoning_effort` for a provider whose API
takes one. The value goes as written, since which levels are valid is the
provider's to say; `low`, `medium` and `high` are common. Unset, nothing is sent
and the model keeps its own default. A model that always reasons can take
minutes per answer at its default, and a lower level brings that back to
seconds. `build_agent` takes `reasoning_effort=`. A host that builds its own
model gets the same arguments from `model_options()`, every setting here included.

A model call whose provider is busy or stalls is asked again. Busy is an HTTP
status in `MCP_AGENT_MODEL_RETRY_STATUSES` (default `429,500,502,503,504`; add
`529` for Anthropic's "overloaded"), whichever client raised it. `MCP_AGENT_MODEL_RETRIES` (default `2`) is how many times, `0` for never,
and `MCP_AGENT_MODEL_RETRY_DELAY` (default `30`) the seconds between attempts.
A provider's `Retry-After` header replaces the delay, up to 120 s.
A stall is a read that waits longer than `MCP_AGENT_MODEL_TIMEOUT` (default
`60`) for the next bytes, which `model_options()` passes to the model client.
It is the wait between bytes, not a limit on the whole answer. A call is never
asked again once text has streamed: the user has seen the answer start, and a
second attempt would show it from the beginning. `with_session_state` and
`build_agent` wire this in; `RetryModel` in `mcp_agent.model_retry` is the
middleware.

Before each wait it sends a `Notice` of kind `model.retrying`, which the API
sends as a `run.notice` activity. Its `display` is a sentence such as "The AI
model provider is busy (503). Trying again in 30 s, attempt 2 of 3."; its other
fields are `reason` (`busy` or `stalled`), `status`, `wait`, `attempt` and
`attempts`. Another middleware or a tool can send its own with
`mcp_agent.notices.notify`.

When the last attempt fails the same way, it raises `ProviderUnavailable`
(`mcp_agent.errors`), from the provider's error, and the run ends in
`RUN_ERROR` with code `provider_unavailable` and its message: "The AI model
provider did not respond, 3 times in a row. The problem is on their side:
please try again in a few minutes." The API usually sends `RUN_ERROR` with only
a fixed sentence, since an exception's text can be a provider's raw response. A
`UserFacingError` is the exception: its message and `code` go to the client as
they stand, so a host can raise its own with a sentence written for the user.

It allows one run per thread at a time ([5c](#5c-the-routes)), using the lock
that matches `MCP_AGENT_CHECKPOINT`. That is an in-process lock for the
in-memory checkpointer, and a PostgreSQL advisory lock for a Postgres one. With
a factory of your own, it uses the in-process lock unless you pass `run_lock=`.

To build the agent yourself instead (extra tools, your own system prompt, a
checkpointer you already own), pass a factory:

```python
from mcp_agent.main import build_agent
from mcp_agent_api.app import create_app


async def build():
    return await build_agent(url, model, key, extra_tools=[load_skill])


app = create_app(build)
```

**The factory is async and awaited during startup**, not called by
`create_app`. Connecting to MCP servers needs a running loop, and there is none
at import. Until the factory returns, the routes answer `503`. A failure inside
it stops the process, because a container that starts, reports healthy and
answers 503 forever is harder to notice than one that refuses to start.

That shapes what you report to an orchestrator. Readiness should reflect the
agent being built. Liveness deliberately should not, or a restart lands on a
process that was merely still connecting. `create_app` hands back a `FastAPI`
that is still yours, so both probes are yours to add:

```python
app = create_app(build)


@app.get("/health/readiness")
async def readiness():
    if getattr(app.state, "built", None) is None:
        raise HTTPException(503, "the agent is still connecting")
    return {"status": "ready"}
```

### 5b. Mounting the routes into your own application

A deployment with its own FastAPI application (its own auth, its own
middleware, its own everything) takes the router and keeps all of it:

```python
from mcp_agent_api.routes import create_router

app.include_router(create_router(lambda: app.state.built, prefix="/agent"))
```

**The agent arrives through a callable**, called on each request rather than
passed once. The reason is the same as for `create_app`'s factory: the router is
built and mounted before anything has connected. Raising from the callable is
how you say "not yet", and that surfaces as `503`. An agent rebuilt behind it,
on a model change or a reconnect, is picked up without remounting.

**Your lifespan owns the refresh.** `create_app` rebuilds the agent when the
toolsets change ([5a](#5a-the-whole-service)); with your own application, start
the same task beside your `yield`:

```python
from mcp_agent_api.refresh import keep_fresh, refresh_seconds

app.state.built = await build()
every = refresh_seconds()
refresh = asyncio.create_task(keep_fresh(app, build, every)) if every else None
try:
    yield
finally:
    if refresh:
        refresh.cancel()
```

The views behind `/views` are re-read on the same interval either way.

The callable may return anything with `.agent`, `.connections`, `.tools` and
`.required`, which `build_agent`'s `BuiltAgent` already has. They are read by
attribute rather than unpacked. `BuiltAgent` is a `NamedTuple`, and a consumer's
equivalent may order its fields differently, so positional unpacking would
silently pair the wrong ones.

**`turn_context` is where anything that wraps a run goes**: tracing callbacks, a
correlation id, per-request metadata. It is a context manager, entered inside
the stream and given the request and both ids. Whatever it yields becomes the
turn's runnable config:

```python
@contextmanager
def traced(request, thread_id, run_id):
    trace = uuid.uuid4().hex
    with correlation_id(trace):  # a ContextVar your httpx hook reads
        yield {"callbacks": [handler(trace)], "metadata": {"thread": thread_id}}


app.include_router(create_router(provider, turn_context=traced))
```

This is a context manager rather than a config factory, because the two
things a host wants here differ in kind. A config is a value handed to the
turn. A correlation id stamped onto outgoing MCP calls is a context variable,
which has to stay set for a duration.

Both have to be in force while the turn runs, not while the handler is on the
stack. By the time the first tool is called, the handler has long returned.
That is why this is entered beside `user_credentials` rather than around the
route. `create_app` takes the same argument and passes it straight through.

**`run_lock` allows one run per thread at a time** ([5c](#5c-the-routes)). It
defaults to an in-process lock, which covers one process. With a checkpointer
shared by several replicas, pass a lock that covers them. `Checkpointing`
returns the one matching its target:

```python
checkpointing = Checkpointing()  # MCP_AGENT_CHECKPOINT
app.include_router(create_router(provider, run_lock=checkpointing.run_lock()))
```

For Postgres this is an advisory lock per thread, on one extra connection per
process. If a lock query fails, the claim falls back to the in-process lock and
the failure is logged. For another store, implement `mcp_agent.run_lock.RunLock`
(four methods). With the in-process lock, runs on different replicas are not
kept apart.

**`owner` records who started each thread.** It is a function from the request
to an opaque identifier, or `None` for a caller with none. The routes only
compare it for equality. It is called in the handler, after your dependencies,
so it can read what your auth put on `request.state`:

```python
def caller(request):
    return getattr(request.state, "user_id", None)


app.include_router(create_router(provider, owner=caller))
```

The first run on a thread records the caller under the `owner` key of its
checkpoints' metadata. Later runs leave it alone, so the owner is whoever sent
the first message, not whoever wrote last. A caller with no identity is
recorded as `""`. A thread from before you passed `owner` has no key at all.

`GET /threads` then lists the caller's own threads, and refuses a caller with no
identity. Nothing is enforced: whoever holds a thread's id can still read it.
The listing filters the checkpoint metadata, which has no index, so on Postgres
it reads the whole `checkpoints` table.

**`feedback` records a verdict on a run.** It is an async function of the
request and the posted body, and with it `POST /feedback` exists. The runtime
has no store for feedback; the hook is where it goes, a Langfuse score for
instance:

```python
async def score(request, body):
    langfuse.create_score(
        name="user-feedback",
        trace_id=trace_id_for(body.run_id),
        value=body.score,
        comment=body.comment,
    )


app.include_router(create_router(provider, feedback=score))
```

The body carries `threadId`, `runId`, `score` (`1` or `-1`), an optional
`reason` (`not-helpful`, `incorrect`, `broken` or `other`) and an optional
`comment`. A `reason` on a thumbs up is refused with `422`. The route checks
the thread exists, hands the body to the hook, and answers `204`.
`runId` is the id `RUN_STARTED` announced; every run also writes it into its
checkpoints' metadata under `run_id`, and `GET /threads/{id}/turns` reports it
per turn as `runId`, so a client can rate a turn it restored. A resume is a new
run on the same turn, and the turn names the run that finished it.

**The AG-UI types come from AG-UI.** `messages` on `POST /runs`, and the
transcript `GET /threads/{id}` hands back, are `ag_ui.core.Message`. That is
the protocol's own discriminated union. It includes the `activity` role this
server emits, so a client echoing its history back validates.

The stream is documented as `ag_ui.core.Event`: every event type the protocol
defines, discriminated on `type`, under `text/event-stream` rather than a
nominal `application/json`. Nothing is re-described by hand, so none of it can
drift from the protocol.

One consequence is worth knowing. The protocol requires an `id` on every
message, so a client that omits one gets a `422`. Any string will do, and a
fresh uuid per message is the obvious choice. Nothing here reads it: history is
the server's, and the id you post is discarded rather than stored.

**The read routes document their own shapes.** `ThreadResponse`,
`TurnsResponse`, `StateValueResponse`, and the `StateEntryInfo` all three share,
are exported from `mcp_agent_api`. So a Python client validates against them
rather than re-declaring them, and the generated OpenAPI carries them instead
of a bare `object`.

They are attached through FastAPI's `responses=` rather than `response_model=`,
and that is deliberate. A response model would re-serialise, and two details
would not survive that. `seq` is left out of a state entry until it is known,
because a client sorting by it must never sort nulls. And `tool: null` is
meaningful, so it has to stay. Documenting without re-serialising keeps both.

### 5c. The routes

| | |
| --- | --- |
| `POST /runs` | one turn, streamed as AG-UI SSE. The whole conversation happens here; `resume` answers a question |
| `GET /threads` | the caller's own threads, newest first; only with `owner` |
| `GET /threads/{id}` | the thread's messages, activities and open questions, so a page reload restores it, and whether a run holds it now |
| `GET /threads/{id}/idle` | answers once no run holds the thread, or `running: true` after a wait; ask again |
| `GET /threads/{id}/turns` | its turns, and what session state held at the end of each |
| `GET /threads/{id}/state/{key}` | one session-state value in full; `?turn=N` for the value as of then |
| `GET /views/{toolset}/{view}` | the HTML for a `ui://` bundle a tool declared |
| `POST /views/{toolset}/{view}/call` | one tool call for that view, MCP Apps' `tools/call`: the result goes to the view, nothing to the thread; only with `view_calls` |
| `GET /connections` | what the agent connected to, its tools, and the credential headers it wants |
| `POST /feedback` | a thumbs up or down on one run, with a reason and a comment; only with `feedback` |

Every route answers `503` while the agent is not built.

`POST /runs` accepts a `RunAgentInput` from `@ag-ui/client` as posted. It also
accepts a hand-written `{"threadId": …, "messages": […]}`, because the fields
that model requires but this endpoint never reads are optional here. A client
that omits `threadId` learns the one it was given from `RUN_STARTED`, which is
always the first event.

**History is the server's.** Only the last user message of the request is read.
The rest of `messages` is ignored, and the checkpointer's transcript is the
truth. That departs from AG-UI's convention that the client is authoritative,
on purpose. Otherwise the values that session state exists to keep out of the
model's context would have to live in the browser and be posted back every turn.

The stream says so, rather than leaving a client to discover it. A
`MESSAGES_SNAPSHOT` closes every run, with the thread as the server holds it.
It closes the run rather than opening it, because a snapshot drops every local
message it does not name. One sent before the turn was checkpointed would take
the user's own question off their screen.

The ids line up: the question keeps the client's `id`, and the answer carries
the id the thread will store. So a client reconciles in place rather than
rebuilding its list.

**A message over the limit.** With `MCP_AGENT_MAX_MESSAGE_CHARS` set, a user
message longer than that is `413`, with `reason: message_too_long`, the
message's `length` and the `limit` in the detail. The thread is not touched, so
the client can send a shorter message at once. The bundled client puts the text
back in the input and says how much to cut.

**State the client holds.** A run's `state` is stored in session state before
the model runs, one entry per top-level key, so a tool takes the value as
`@state:<key>` and the model never copies it into a call. A key sent again
replaces its value. `toolState`, the namespace the stream sends state under, is
skipped, since an AG-UI client posts back what it was sent. A key containing
`/` is refused with `422`: every key a tool stores is `<toolset>/<tool>/<field>`,
so a client cannot replace a tool's value or store one in its place. A run with
`resume` stores no state.

**One run per thread at a time.** Each run reads the thread when it starts and
writes it back when it ends, so two overlapping runs would lose one turn. A
`POST /runs` on a thread another run holds is refused with `409` before
anything streams, with `{"reason": "run_in_progress"}` in the detail. The
`409`s for unanswered questions on the same route have a string detail. A
refused run is not queued. A run with `resume` is claimed the same way.

`GET /threads/{id}` reports `running`. `GET /threads/{id}/idle` waits until no
run holds the thread and then answers `{"running": false}`, or answers
`{"running": true}` after 25 seconds. A client waiting for another run calls it
until it answers `false`, then reads the thread again. The bundled web client
does this ([5f](#5f-the-bundled-web-client)).

**The read routes serve what the stream deliberately leaves out.** The state
channel carries `{tool, bytes, inputs}` for each key and never the payload. A
client that has decided it wants the 38 kB geometry comes to `/state/{key}` for
it. The key is qualified by the toolset and tool that published it
(`dataset-search/search_datasets/area_of_interest`), and those slashes are part
of the key, not path separators.

**Per-turn state needs no new storage.** The state channel is cumulative: the
patches take a client to every key the thread holds. So the stream cannot answer
"which keys did *this* turn add" or "what did this turn run on". What LangGraph
already keeps can: an immutable checkpoint per super-step, with every past value
retained. `/turns` and `?turn=N` read that back.

`/turns` reports `turns` (the ones retained) alongside `total` (how many there
have been), because a missing turn has two meanings that a client cannot
otherwise tell apart. A turn the thread never had is a `404`. A turn the
checkpointer has since pruned is a `410`.

**A thread id is the only credential on a state read.**
`/threads/{id}/state/{key}` returns whatever that thread published to whoever
names the thread. That is what lets an anonymous conversation draw its own map.
It also means the id must be treated as a secret, since it leaks through logs,
referrers and browser history like any other part of a URL. If a thread belongs
to a user, put your own dependency in front of the router
([5b](#5b-mounting-the-routes-into-your-own-application)).

**`POST /views/{toolset}/{view}/call` is a view's tool call, and it is off
unless you turn it on**: `create_router(..., view_calls=True)`, or
`create_app(view_calls=True)`, or `MCP_AGENT_API_VIEW_CALLS=true` for the
bundled app. It is opt-in because the call runs outside the agent. Your
`middleware`, the interrupt gate, `turn_context` and session state are all
agent-side, and none of them sees it. Nor does any wrapping you put on the MCP
clients, such as tracing hooks: the route builds its own. What stands between a
view and a tool is
the tool's `_meta.ui.visibility` and the credentials the request carries. So
before you turn it on, make any tool that writes, spends money or is slow
`["model"]`-only in its toolset's `VISIBILITY` export, and rate-limit the
route as you would any other route that
calls a toolset: a view can call as often as its code likes.

The body is the
`params` of the view's `tools/call`, `{"name": …, "arguments": {…}}`, and the
answer is MCP's `CallToolResult` as the toolset sent it, for the host to post
back to its view. It names no thread: nothing is checkpointed, no message is
added and the model does not run. Session state is out of it too, because
capture and injection happen inside the agent and this call does not go
through it. An `@state:` handle in the arguments reaches the toolset as a
plain string, and nothing the tool returns is stored.

The tool has to belong to the connection the view was read from, since MCP
Apps proxies a view's calls to the server it came from, and its
`_meta.ui.visibility` has to include `"app"`. That connection is not always the
toolset in the view's URI: a direct `MCP_URL` names its one connection
`server`, and an index may list a toolset under another name. A tool is picked
by its name and that connection together, so two toolsets with a tool of the
same name do not stand in for each other. A tool
for the model only is `403`, and so is one whose visibility is present but not
a list of strings: that fails closed, with a warning in the log. An unknown view, or a tool
the connection that served the view does not serve, is `404`. A tool that ran and failed is a
`200` with `isError: true`, because that is the tool's answer to the view. A
toolset that cannot be reached is `502`, with a detail naming only the toolset
and the tool; the transport's own error goes to the log. A call that takes
longer than `view_call_timeout` (30 seconds unless you pass another) is `504`.
The call carries the same credential headers as a run, resolved the same way,
on a client of its own.

**`GET /connections` is the one route that is not about a conversation.** It
answers the two questions a client has before there is one: what can this agent
do, and what does it need from me?

Each tool comes with the `title` and `argument` its toolset declares in
`TITLES`, or `null` for both. A chat showing what the agent is doing names a
call *Search the catalogue: ERA5* rather than `search(query="ERA5")`, and a
tool with no title by its name.

Credential headers are reported with a `supplied` flag rather than a value. A
deployment holding one shared key should not make every visitor paste it. A
visitor with an account of their own can still override it, because a request
header beats the environment.

The flag is resolved per request, the same way a run resolves it. Say a
deployment sets a per-user credential header for a signed-in caller, through a
dependency in front of the router
([5b](#5b-mounting-the-routes-into-your-own-application)). It should set the
header on this route too, and then those callers are not asked for it.

### 5d. The event stream

`mcp_agent_api.events.agui_events` maps one turn onto AG-UI. It imports no
FastAPI and opens no socket, so a consumer with its own transport can use it
directly:

```python
from ag_ui.encoder import EventEncoder
from mcp_agent.streaming import stream_turn
from mcp_agent_api.events import agui_events

encoder = EventEncoder()
turn = stream_turn(built.agent, question, thread_id)
async for event in agui_events(
    turn,
    thread_id=thread_id,
    run_id=run_id,
    tools={tool.name: tool for tool in built.tools},
):
    yield encoder.encode(event)  # already `data: {...}\n\n`
```

AG-UI covers tokens, tool calls and state natively. It has no vocabulary for the
things this runtime exists to make visible, so those ride `ACTIVITY_*` events.
In AG-UI an activity *is* a message. So a client rendering messages in order
shows them in the right place, with no code to correlate them:

| `activityType` | content |
| --- | --- |
| `state.consumed` | `toolCallId`, `tool`, `received`: each receipt's fields plus a `display` line |
| `state.published` | `toolCallId`, `tool`, `published` |
| `mcp.view` | `toolCallId`, `tool`, `uri`: the `ui://` bundle, fetched separately and cached |
| `answer.citations` | `ids`, sent after the answer, since that is where they belong |
| `answer.follow_ups` | `questions`, sent after the answer (see [5h](#5h-follow-up-questions-follow_ups)) |
| `run.notice` | `kind` plus its facts, sent while the user waits; not kept in the thread, so the run's closing `MESSAGES_SNAPSHOT` removes it, and a failed run, which sends none, leaves it above the error |

Every activity carries a `display` string as well as its fields. A minimal
client prints it. A custom one styles the fields and ignores it. For receipts,
that string is the output of `mcp_agent.host.step_input`, so the wire says
exactly what the `mcp_agent.host` helpers render:

```
@state:dataset-search/search_datasets/area_of_interest · 1 feature(s), 4 vertices · from search_datasets · query written by the model
```

**Read the fields, never that string.** A receipt is `{key, tool}`: the state
key the value came from, and the tool that published it. The trailing clause
appears only when the producing call was itself given an argument the model
wrote, and it names the parameter rather than repeating its value.

`state.published` carries `{toolCallId, tool, published: {field: key}}`. That
is enough to link a key in a state panel back to the call that wrote it, with no
bookkeeping of your own. The example UI's cross-highlighting is that mapping
and nothing else.

`STATE_DELTA` carries metadata only (`tool`, `bytes`, `inputs`, and `seq` once
known), never the stored value. A frontend fetches the value when it actually
wants to draw it. The metadata sits under `toolState` inside AG-UI's state
object.

**Patched rather than snapshotted, and that is the point.** A `STATE_SNAPSHOT`
replaces the whole `state` object, and that object is shared. Everything the
client keeps in it would go every time a tool wrote. Every operation sent here
names a path under `toolState` instead, so the client's own keys are never
touched.

Each run opens with one `add` of the whole namespace. That is the point where
the client resynchronises, and it carries the thread's state, not merely this
turn's writes. What follows is one `add` or `remove` for each key that changed.
State that has not changed sends no event at all.

A client meets two details:

- **Escaping.** A state key is `toolset/name`, and `/` is JSON Pointer's own
  separator. So `gazet/candidates` arrives as `/toolState/gazet~1candidates`
  (RFC 6901, with `~` as `~0`).
- **`seq`** is assigned when a write is merged. So mid-turn entries leave it
  out, and the delta that closes the turn adds it.

Four protocol rules shape the event order. Each is checked against
`@ag-ui/client`'s own verifier rather than read off the specification:

- nothing may precede `RUN_STARTED`
- **a message's position is fixed when it is created**, so everything belonging
  to a tool call is emitted before the answer's text message opens
- activity deltas fail silently, so only snapshots are sent
- activity content is always a JSON object, never a bare list

### 5e. Credentials

**From the environment.** `resolve_credentials(required, flags, dotenv_extra)`
resolves each header a connected toolset advertises. It takes an explicit flag
first, then the process environment (`X_DEMO_TOKEN` for `x-demo-token`), then
the same key from a `.env`. The CLI exposes it as a repeatable
`--header NAME=VALUE`. `GET /connections` reports it, so a client can skip
asking for anything the deployment already supplies.

**From the request.** `POST /runs`, and a view's
`POST /views/{toolset}/{view}/call`, call `credentials_for(request.headers,
built.required)`. That takes off the request only the headers a connected
toolset actually declared, and falls back to the environment for the rest.

Forwarding everything would put this request's `Authorization` onto an outbound
MCP call. That header belongs to *your* API, not to a toolset, and the MCP
authorization spec says plainly that a server must not pass on a token
addressed to somebody else.

A deployment that sets the environment fallback gives every caller that account.
That is right for local development and for a single shared service credential.
It is wrong for per-user access, where a deployment leaves the variable unset
and lets each request carry its own header.

---

### 5f. The bundled web client

`[api]` installs a built single-page client alongside the routes, and
`create_app` serves it at the root. A container running
`uvicorn mcp_agent_api.app:app` is a chat over your toolsets. It shows the
transcript, tool calls as they happen, `ui://` views sized to what they drew,
and the session-state panel with each value a click away.

Every tool's result is in the transcript, folded away. It is drawn the same way
whether or not that tool ships a view, because a view is a nicer reading of a
result, not a more important one.

Opening the session-state panel also shows the receipts beside the results.
That is one switch rather than two, because the panel and the receipts describe
the same thing from two ends: what the tools exchanged without the model reading
it. The panel starts closed, and closed, the page is a chat.

With an `owner` hook, a collapsible column on the right lists the caller's
threads (`GET /threads`), each by its first question and when it was started.
Without one, or for a caller with no identity, the column is not drawn.

Where the deployment has turned view calls on, a view drawn in the page can
call the tools of the toolset that served it (`callTool` in
`@developmentseed/mcp-view`). The
page tells its views so (`serverTools` in `ui/initialize`), forwards each
`tools/call` to `POST /views/{toolset}/{view}/call` with the visitor's
credential headers, the same ones a run sends, and posts the result back to the
view. Nothing is added to the transcript. A reply is dropped if the view has
reloaded since it asked. Where view calls are off, the page does not offer
`serverTools` and answers a `tools/call` with an error. `create_app` sets this
from its `view_calls`; a host mounting the page itself sets
`UiConfig.view_calls` from its own.

**New chat** in the header starts a new thread. Nothing is deleted, and the old
thread keeps its own `?thread=` URL. What the new one gives you is empty session
state, which is per thread.

With a `feedback` hook, thumbs up and down sit under each turn's last answer.
A press opens a short form, a reason for a thumbs down and a comment for
either, and **send** posts it to `POST /feedback`. `create_app` turns the
thumbs on exactly when it has the hook. A host that mounts the page itself sets
`UiConfig.feedback` from its own hook, as below, since the page cannot tell
before a visitor presses a thumb.

**Two windows on one conversation.** Say one window opens while another
window's run holds the thread, or sends a question and is refused because of
it. It shows "Answering in another window" and disables send. A question that
was refused goes back into the input, unsent. When the run ends, the window
reloads the thread. A window that becomes visible reloads the thread if it has
new messages.

Configure it from the environment, with text and one colour:

| | |
| --- | --- |
| `MCP_AGENT_UI_TITLE` | the name in the header and the browser tab |
| `MCP_AGENT_UI_TAGLINE` | one line beside it |
| `MCP_AGENT_UI_GREETING` | the opening paragraph; unset, the page describes what `GET /connections` reports |
| `MCP_AGENT_UI_EXAMPLES` | questions offered as buttons, one per line or as a JSON array |
| `MCP_AGENT_UI_ACCENT` | a CSS colour |
| `MCP_AGENT_UI_LOGOUT_URL` | where **sign out** goes, e.g. `/oauth2/sign_out` behind oauth2-proxy; unset, there is no sign-out. Signing out also forgets the keys typed into the page |

Mounting it into an application of your own is one call, and it is separate
from `create_app` on purpose:

```python
from mcp_agent_api.routes import create_router
from mcp_agent_api.ui import mount_ui

app.include_router(create_router(provider, prefix="/api"))
mount_ui(app, api="/api")  # the page at /, pointed at your prefix
mount_ui(app, api="/api", path="/chat")  # or under a path of its own
```

With a `feedback` hook on the router, tell the page the route exists:

```python
from dataclasses import replace

from mcp_agent_api.ui import config_from_environment

config = replace(config_from_environment("/api"), feedback=True)
mount_ui(app, api="/api", config=config)
```

`api` is where *the browser* reaches the routes. The client speaks those routes
and the AG-UI wire and nothing else. So serving it is a question about your
routes rather than about your application. What forces a fork is diverging from
the routes.

Three things to know before you deploy it:

- **The page is the agent's front door.** `create_app(ui=False)` turns it off
  where the front end is yours. `ui=True` insists on it, and fails at import if
  the installation has none, which is better than a home page that 404s.
- **The provider key is the deployment's.** Anyone who can open the page can
  spend it. Put authentication in front of the application
  ([5b](#5b-mounting-the-routes-into-your-own-application)) if that is not what
  you want.
- **Assets are compressed in the process**, once, at mount. Not by
  `GZipMiddleware`, which would also compress `POST /runs`, and buffering a
  token stream is the one thing a chat must not do.

The source is [`js/agent-ui`](../js/agent-ui) in this repository. It is built by
`./scripts/build-js` into `src/mcp_agent_api/ui` and carried in the wheel from
there. Anything structural, such as a different layout or a map beside the
transcript, is a change to it.

### 5g. Questions from the agent (`interrupt`)

The agent has a tool, `interrupt`. The agent calls it with a question and its
options. The run stops. The user picks an option. The next run sends the
choice, and the choice becomes the result of that tool call. The model does not
see the choice as a new user message.

`build_agent` adds the tool when there is a checkpointer, which is always.
`with_session_state` adds it when you give a `checkpointer`. To remove it, set
`MCP_AGENT_INTERRUPT_GATE=0` or give `interrupt_gate=False`.

A question has 2 to 10 options by default. For other limits, set
`MCP_AGENT_INTERRUPT_GATE_MIN_OPTIONS` and
`MCP_AGENT_INTERRUPT_GATE_MAX_OPTIONS`, or build the tool with
`make_interrupt_gate(min_options, max_options)` and give it in `extra_tools`.
The tool description states the limits in force, and the runtime does not add a
second `interrupt` tool.

**The prompt.** The tool description alone is not enough. A model with options
to offer can write them into its reply and not call the tool. So the default
system prompt ends with `INTERRUPT_GATE_PROMPT` (from
`mcp_agent.interrupt_gate`) when the agent has the tool. If you give your own
`system_prompt`, add it yourself:

```python
system_prompt = f"{MY_PROMPT}\n\n{INTERRUPT_GATE_PROMPT}"
```

**The tool.** The model writes:

```python
interrupt(
    question="Which Cordoba?",
    options=[
        {"value": "ESP.2_1", "label": "Cordoba, Spain"},
        {"value": "ARG.6_1", "label": "Cordoba, Argentina"},
    ],
    multiple=False,  # True: the user can choose more than one
)
```

If the arguments are not correct (fewer than 2 options, more than the maximum,
or two options with the same value), the tool does not stop the run. It returns
an error message, and the model can call it again.

**The run stops.** The turn ends with `TurnResult.interrupts`. Each item has the
LangGraph interrupt `id` and a `value`:

```python
{
    "reason": "input_required",
    "message": "Which Cordoba?",
    "toolCallId": "call_1",
    "responseSchema": {
        "type": "object",
        "properties": {
            "choice": {
                "type": "string",
                "oneOf": [
                    {"const": "ESP.2_1", "title": "Cordoba, Spain"},
                    {"const": "ARG.6_1", "title": "Cordoba, Argentina"},
                ],
            }
        },
        "required": ["choice"],
    },
}
```

The schema uses the MCP elicitation enum shape. For `multiple=True`, `choice` is
an array of `anyOf` items, and the answer is a list: `{"choice": ["a", "b"]}`.
Use `options_of(schema)` from `mcp_agent.interrupt_gate` to get the
`(value, label)` pairs.

`answer_model(options, multiple)` builds the pydantic model the schema comes
from: `choice` is a titled `Literal` for each option. Use it to validate an
answer with pydantic instead of with the schema.

**The next run answers.** Give `resume`, with one response for each open
interrupt, and no text:

```python
turn = await run_turn(agent, "find Cordoba", thread_id)
if turn.interrupts:
    [asked] = turn.interrupts
    turn = await run_turn(
        agent,
        None,
        thread_id,
        resume={asked.id: {"status": "resolved", "payload": {"choice": "ARG.6_1"}}},
    )
```

`stream_turn` takes the same `resume` argument. A response is
`{"status": "resolved", "payload": {...}}` or `{"status": "cancelled"}`. The
model reads `User chose: Cordoba, Argentina (value: ARG.6_1)`, or
`User did not answer the question.`

These turns raise `ResumeMismatch` (from `mcp_agent.interrupts`):

- A resume that does not give one response for each open interrupt.
- A resume when no interrupt is open.
- A new message while an interrupt is open. The user must answer or cancel
  first. If LangGraph accepts the message, it removes the interrupt and keeps a
  tool call that has no result, and the provider refuses the next model call.

A turn with a message and a resume raises `ValueError`.

**On the wire.** A run that stops ends with:

```json
{"type": "RUN_FINISHED", "threadId": "t1", "runId": "r1",
 "outcome": {"type": "interrupt", "interrupts": [
   {"id": "8eb6…", "reason": "input_required", "message": "Which Cordoba?",
    "toolCallId": "call_1", "responseSchema": {"…": "…"}}]}}
```

Other runs end with `"outcome": {"type": "success"}`. The client answers with
the next `POST /runs`:

```json
{"threadId": "t1", "messages": [],
 "resume": [{"interruptId": "8eb6…", "status": "resolved",
             "payload": {"choice": "ARG.6_1"}}]}
```

`@ag-ui/client` does this for you: `HttpAgent.pendingInterrupts` holds the open
questions, and `agent.runAgent({ resume })` sends the answers. The client can
send its full history in `messages`. The server ignores a user message that the
thread already has.

| Status | When |
| --- | --- |
| `409` | the resume does not match the open interrupts, or a new message arrives while an interrupt is open |
| `422` | an answer does not match its `responseSchema`, or the resume also has a new user message |

`GET /threads/{id}` has an `interrupts` list with the same objects. After a page
reload, a client uses it to show the question again. An answered question stays
in `messages`: the `interrupt` tool call has the question, and its tool
message has the answer.

**Clients.** The bundled web client shows the question with one button for each
option, and a skip button. The text box is disabled until the user answers or
skips. The terminal agent (`mcp-agent`) prints numbered options and reads a
number.

**A toolset tool can ask too.** A tool that calls `ask` (see
[2](#2-author-a-toolset-the-plugin-contract)), or any MCP tool that returns an
`InputRequiredResult`, stops the run in the same way. The question has the request's `message`, its requested schema as
`responseSchema`, and the tool's name as `metadata.tool`. It has no
`toolCallId`: what pauses the run names the tool, not the call. Several requests
in one round become one question, with each request's schema under its key. A
`url` request puts its address in the message and has no schema to fill.

The answer is a resume like any other. A resolved response accepts each
request, with its part of the `payload` as the content; for a `url` request,
accepting means the user agreed to open it. A cancelled response, which is the
user skipping the question, declines every request, as does a resolved one
that leaves a request's part out.

**Only the 2026-07-28 protocol is supported.** The agent tells every server it
can answer questions, and a server on that revision asks by returning the
elicitation as a result. A server on an older revision asks by calling the
client back mid-call instead, which the agent cannot answer, so that tool call
fails.

**Clients.** The web client draws a form request as one native input per
property: a text, number, email, URL or date box, a checkbox, a select for an
enum, and a multiple select for an array of one. `default` fills the input,
`description` is its placeholder, and `required`, `minimum`, `maximum`,
`minLength`, `maxLength`, `pattern` and `format` are checked by the browser
before the answer is sent; the API checks it again against the schema. It can
only offer a skip for a round that asked several things at once, since that
schema nests an object per request. The terminal agent cancels any question
that is not a choice. A client of your own draws it from `responseSchema`.

### 5h. Follow-up questions (`follow_ups`)

An agent can offer questions that the user can ask next. The bundled web client
shows each question as a button under the answer. A click sends the question as
a new user message. The run does not stop, and the thread does not wait for an
answer. The user can ignore the questions and type a different message.

Use `interrupt` ([5g](#5g-questions-from-the-agent-interrupt)) when the run
must stop until the user decides, for example before a step that uses quota or
that you cannot undo. Use follow-up questions when the choice is only a
suggestion.

**The agent.** Put the questions on the final assistant message, as a list of
strings, in `additional_kwargs["follow_ups"]`. The key is
`mcp_agent.main.FOLLOW_UPS_KEY`. Usually a middleware does this after the
model call:

```python
message.additional_kwargs[FOLLOW_UPS_KEY] = [
    "Which variables does ERA5 have?",
    "How do I download one month?",
]
```

The runtime does not ask the model for follow-up questions, and it does not
change the system prompt. How the model writes them, and how the agent removes
them from the answer text, is the agent's decision. Do not also write the
questions into the answer text: the client shows them, and the model reads its
own answer on the next turn.

`answer_follow_ups(message)` reads the list. It ignores a value that is not a
list, ignores items that are not strings or are blank, strips each item, and
removes duplicates. `TurnResult.follow_ups` has the result for the final
message of the turn. The terminal agent (`mcp-agent`) prints the questions
under the answer.

**On the wire.** After the answer, the run sends one activity:

```json
{"type": "ACTIVITY_SNAPSHOT", "messageId": "act_r1_4",
 "activityType": "answer.follow_ups",
 "content": {"questions": ["Which variables does ERA5 have?",
                           "How do I download one month?"],
             "display": "You can also ask: Which variables does ERA5 have? | How do I download one month?"}}
```

An answer without questions sends no activity. The activity comes after the
`answer.citations` activity, if there is one, and before `MESSAGES_SNAPSHOT`.

`GET /threads/{id}` returns the same activity in `messages`, directly after its
assistant message. Thus a client can show the questions again after a page
reload. The `content` is the same as in the stream.

Why an activity and not a field on the assistant message: AG-UI's
`AssistantMessage` has no field for it, and a text message event cannot carry
one. An activity is a message, so it has a position after the answer, and it
comes back with the thread.

**Clients.** The bundled web client shows the buttons only under the last
answer of the thread. When the user sends a different message, the buttons go
away, because the questions were about the previous answer. While a run
continues, or while an `interrupt` question is open, the buttons are disabled.
With the session-state panel open, older follow-up activities show as a usual
activity line. A client of your own reads `content.questions`.

---

## 6. Upgrading from 0.10 to 0.11 (mcp 2)

0.11 moves to **mcp 2** and off `langchain-mcp-adapters`, which was retired in
September. Its successor, `langchain[mcp]`, needs fastmcp 4, which needs mcp 2,
so the two move together. What that touches depends on which persona you are.

```bash
uv lock --upgrade-package mcp-toolsets-runtime
```

A `mcp<2` bound of your own blocks that resolve, because the runtime now pins
`mcp>=2.3,<3`. Drop `langchain-mcp-adapters` from your dependencies if you had
it directly.

**Everyone: a raised exception no longer reaches the model.** mcp 1 sent a
tool's exception text to the client. mcp 2 sends `Error executing tool <name>`
and keeps the text in the server log. A tool that *raises* to tell the model
something, such as a store that is down or a quota exceeded, now tells it
nothing. Return a `ToolError` instead
([2](#2-author-a-toolset-the-plugin-contract)), or raise
`mcp.server.mcpserver.exceptions.ToolError`, which keeps its message.
`MissingCredentialError` already does. Grep your tools for `raise` on paths the
model is meant to read.

**Everyone: a loopback server checks the `Host` header.** mcp 2 turns on
DNS-rebinding protection for a server built for `127.0.0.1` or `localhost`, so
a request addressed by any other name gets a 421. `mcp-serve` and
`mcp-serve-local` default to `127.0.0.1`. So a container port-forward or a
`host.docker.internal` URL that worked before now needs `HOST=0.0.0.0`. The
Helm chart sets that already. `build_local_app` takes `host` for the same
reason: pass the address you serve on.

**Persona 3, your own agent:** `MultiServerMCPClient` is gone. In its place is
one fastmcp `Client` per connection from `with_credential_support`, with tools
loaded through `list_tools`. `list_tools` opens a session per call, so
overlapping users keep their own credentials. The code is in
[4b](#4b-wiring-it-into-your-own-agent). Three other things change around it:

- A tool's `_meta` is nested under `metadata["mcp"]["tool"]`. Read it with
  `mcp_state.tool_meta(tool)`, never `metadata["_meta"]`. The old read finds
  nothing and fails nothing, which silently turns off `NotAuthored`,
  publications and views.
- Outbound MCP calls go over **httpx2**, mcp 2's HTTP stack. An event hook, a
  mock (`respx`) or a timeout typed against `httpx` does not see them.
  `credential_client_factory` builds an `httpx2.AsyncClient`, and a factory of
  your own must accept `**kwargs`, because fastmcp passes `follow_redirects`.
- `McpError` is now `MCPError`. Loading MCP tools needs the `[agent]` extra,
  which brings `langchain[mcp]`, `fastmcp` and `httpx2`. The old adapter came
  with the base package.

**Serving a built server yourself:** `build_server` returns a `ToolsetServer`.
That is an `MCPServer` that remembers its host, path and stateless transport, so
`streamable_http_app()` and `run()` give what they gave before. A raw `FastMCP`
of your own is now `mcp.server.mcpserver.MCPServer`. The SDK's wire fields are
snake_case now (`input_schema`, `output_schema`, `is_error`,
`structured_content`, `mime_type`). `mcp_runtime.fastmcp_output.to_fastmcp` is
now `mcp_runtime.bridge.to_mcp_tool`.

**Toolset authors:** nothing to rewrite. Tools, `ToolResult`, `VIEWS`,
`CREDENTIAL_HEADERS` and `NotAuthored` are written the same way. Only the
exception point above applies.

A grep that finds the rest:

```bash
grep -rn 'langchain_mcp_adapters\|MultiServerMCPClient\|McpError\|mcp.server.fastmcp\|fastmcp_output\|\["_meta"\]' --include='*.py' .
```

Then run the contract tests ([2](#testing-the-contract)) and smoke-test a
toolset server and the agent.

## 7. Upgrading from 0.11 to 0.12

```bash
uv lock --upgrade-package mcp-toolsets-runtime
```

Nothing has to be rewritten. Two behaviours change.

**A toolset tool can ask the user a question.** The agent now tells every
server it can answer one. A server on the 2026-07-28 protocol asks by returning
the question, which works. A server on an older revision asks by calling the
client back mid-call, which the agent cannot answer, so that tool call now
fails. A server that used to skip its question for a client that couldn't
answer will now ask. See [5g](#5g-questions-from-the-agent-interrupt).

**`POST /runs` reads `state`.** Each top-level key a client posts is stored in
session state for tools to take as `@state:<key>`. A client that posts nothing,
or only posts back the `toolState` the stream sent it, sees no change. A key
containing `/` is refused with `422`. See
[5c](#5c-the-routes).

## 8. Upgrading from 0.13 to 0.14

```bash
uv lock --upgrade-package mcp-toolsets-runtime
```

**A result's text is its `message`.** The text content of a tool result used to
be the whole return as indented JSON, beside the same dict as
`structuredContent`. It is now the `message` alone (`<error>: <detail>` for a
`ToolError`), and the data fields travel once, as `structuredContent`. A client
that showed its model both now sends each field once.

- **A tool whose answer is only in its data fields** gives a text-only client
  no answer. Put the answer in the `message`; the scaffolded test's
  `assert_result_fits` warns on a stub (see [Sizing results](#sizing-results)).
- **Code that parses a result's text as JSON** gets the message instead. Read
  `structuredContent` (`result.structured_content` in the Python SDK).
- The bundled agent reads `structuredContent` and is unaffected.

# Changelog

## [0.15.5](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.15.4...mcp-toolsets-runtime-v0.15.5) (2026-12-16)


### Documentation

* add the middleware animation ([#307](https://github.com/developmentseed/mcp-toolsets-runtime/issues/307)) ([126a489](https://github.com/developmentseed/mcp-toolsets-runtime/commit/126a48989841ed51f9982aeca671827e042ac83f))

## [0.15.4](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.15.3...mcp-toolsets-runtime-v0.15.4) (2026-12-16)


### Features

* **agent:** say why a run failed when the model provider never answered ([#305](https://github.com/developmentseed/mcp-toolsets-runtime/issues/305)) ([4e273c1](https://github.com/developmentseed/mcp-toolsets-runtime/commit/4e273c16c2dcda7a139047b9e326d38547ab0a59))

## [0.15.3](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.15.2...mcp-toolsets-runtime-v0.15.3) (2026-12-16)


### Features

* **agent:** tell the user while a model call waits to be asked again ([#303](https://github.com/developmentseed/mcp-toolsets-runtime/issues/303)) ([0a43f45](https://github.com/developmentseed/mcp-toolsets-runtime/commit/0a43f45e7e6a1428be5b82b1ae82505c9b7be209))

## [0.15.2](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.15.1...mcp-toolsets-runtime-v0.15.2) (2026-12-16)


### Features

* **agent:** ask the model again when its provider is busy or stalls ([#290](https://github.com/developmentseed/mcp-toolsets-runtime/issues/290)) ([cdef005](https://github.com/developmentseed/mcp-toolsets-runtime/commit/cdef0058864f4313839e0df11b4062e67a9dc5e9))

## [0.15.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.15.0...mcp-toolsets-runtime-v0.15.1) (2026-12-14)


### Features

* **runtime:** stamp display titles on tools that declare TITLES ([#298](https://github.com/developmentseed/mcp-toolsets-runtime/issues/298)) ([aedbffc](https://github.com/developmentseed/mcp-toolsets-runtime/commit/aedbffc37f0b02adb57fbd975f3f6865f7ff724a))

## [0.15.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.14.2...mcp-toolsets-runtime-v0.15.0) (2026-12-04)


### ⚠ BREAKING CHANGES

* **state:** `tool_state` stores each call's value under `<key>:<n>` and no longer holds the plain key. Read a plain key with `mcp_state.state.entry_for`.

### Bug Fixes

* **state:** keep what every call to a tool stored ([#288](https://github.com/developmentseed/mcp-toolsets-runtime/issues/288)) ([ec09f69](https://github.com/developmentseed/mcp-toolsets-runtime/commit/ec09f69a76320851133905fa5f5a4ca56b0d4998))

## [0.14.2](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.14.1...mcp-toolsets-runtime-v0.14.2) (2026-11-30)


### Bug Fixes

* **runtime:** strip docstring indentation, and leave _meta out of the definitions budget ([#279](https://github.com/developmentseed/mcp-toolsets-runtime/issues/279)) ([614ebc1](https://github.com/developmentseed/mcp-toolsets-runtime/commit/614ebc1d5650a538eb51f660589501d4d36aea33))

## [0.14.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.14.0...mcp-toolsets-runtime-v0.14.1) (2026-11-18)


### Features

* **agent:** set a reasoning model's effort with PROVIDER_REASONING_EFFORT ([#272](https://github.com/developmentseed/mcp-toolsets-runtime/issues/272)) ([14962af](https://github.com/developmentseed/mcp-toolsets-runtime/commit/14962af3ebaa812553ce1ca71b53571bed8ab1b6))

## [0.14.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.13.3...mcp-toolsets-runtime-v0.14.0) (2026-11-11)


### ⚠ BREAKING CHANGES

* **runtime:** a tool result's text content is the `message`, not the result as JSON. Read `structuredContent` instead of parsing the text. A tool whose answer is only in its data fields gives a text-only client no answer.

### Features

* **runtime:** a tool result's text is its message alone ([#265](https://github.com/developmentseed/mcp-toolsets-runtime/issues/265)) ([897b6f3](https://github.com/developmentseed/mcp-toolsets-runtime/commit/897b6f3303fe7508316db73e301509780aa04465))

## [0.13.3](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.13.2...mcp-toolsets-runtime-v0.13.3) (2026-11-11)


### Bug Fixes

* **runtime:** drop the docstring copy from every input schema ([#263](https://github.com/developmentseed/mcp-toolsets-runtime/issues/263)) ([3729995](https://github.com/developmentseed/mcp-toolsets-runtime/commit/3729995e5efccdbd4335aac57dbe0e9dc5cc3854))

## [0.13.2](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.13.1...mcp-toolsets-runtime-v0.13.2) (2026-11-11)


### Features

* **runtime:** budget results and tool definitions, and send each docstring once ([#261](https://github.com/developmentseed/mcp-toolsets-runtime/issues/261)) ([208231c](https://github.com/developmentseed/mcp-toolsets-runtime/commit/208231cf07b85e4d0e403b46f84b00203569b210))

## [0.13.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.13.0...mcp-toolsets-runtime-v0.13.1) (2026-11-09)


### Bug Fixes

* **api:** route a view's calls to the connection that served the view ([#250](https://github.com/developmentseed/mcp-toolsets-runtime/issues/250)) ([6952aca](https://github.com/developmentseed/mcp-toolsets-runtime/commit/6952aca57343967273d50372df1ceff418ecd585))

## [0.13.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.12.6...mcp-toolsets-runtime-v0.13.0) (2026-11-09)


### ⚠ BREAKING CHANGES

* **agent:** a host passing its own `system_prompt` to `with_session_state` or `build_agent` now gets `SESSION_STATE_PROMPT` appended. Pass `state_prompt=None` to keep the old behaviour.

### Features

* **agent:** append the session-state prompt to a host's own prompt ([#247](https://github.com/developmentseed/mcp-toolsets-runtime/issues/247)) ([6420962](https://github.com/developmentseed/mcp-toolsets-runtime/commit/6420962e89b3c8ac9c9cc5e0aac0331dc0fbed9c))
* **api:** limit a user message's length and what the model writes ([#248](https://github.com/developmentseed/mcp-toolsets-runtime/issues/248)) ([142d049](https://github.com/developmentseed/mcp-toolsets-runtime/commit/142d0497a0d022561218fe3c2967f972847be6d5))
* let a view call a tool ([#243](https://github.com/developmentseed/mcp-toolsets-runtime/issues/243)) ([91ae189](https://github.com/developmentseed/mcp-toolsets-runtime/commit/91ae18926b1666ca4847dd9582b4e1a8bdce2c44))
* **runtime:** let a toolset declare its views' CSP ([#244](https://github.com/developmentseed/mcp-toolsets-runtime/issues/244)) ([882e6c4](https://github.com/developmentseed/mcp-toolsets-runtime/commit/882e6c4b0768d89595fafe2e32c137058dfb1bf9))

## [0.12.6](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.12.5...mcp-toolsets-runtime-v0.12.6) (2026-11-05)


### Features

* **api:** follow-up questions as data, shown as buttons in the web client ([#245](https://github.com/developmentseed/mcp-toolsets-runtime/issues/245)) ([ae98f61](https://github.com/developmentseed/mcp-toolsets-runtime/commit/ae98f61a75f55ce7ba142a19d50c2f23846b2db2))

## [0.12.5](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.12.4...mcp-toolsets-runtime-v0.12.5) (2026-11-04)


### Features

* **agent:** tell the default prompt today's date on every model call ([#241](https://github.com/developmentseed/mcp-toolsets-runtime/issues/241)) ([03f157b](https://github.com/developmentseed/mcp-toolsets-runtime/commit/03f157b434066cc03508640739bf3af7c750df84))

## [0.12.4](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.12.3...mcp-toolsets-runtime-v0.12.4) (2026-11-04)


### Bug Fixes

* **agent-ui:** drop the value panel's collapse button, which hid the state panel ([#237](https://github.com/developmentseed/mcp-toolsets-runtime/issues/237)) ([cac4be1](https://github.com/developmentseed/mcp-toolsets-runtime/commit/cac4be1b72e9e772177c68d3a44bcc2645b4b0f4))
* **agent-ui:** scroll a new question to the top, then leave the reader be ([#236](https://github.com/developmentseed/mcp-toolsets-runtime/issues/236)) ([0b80488](https://github.com/developmentseed/mcp-toolsets-runtime/commit/0b804889ad4f54c68dc14e0b28af12dee4cda74d))

## [0.12.3](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.12.2...mcp-toolsets-runtime-v0.12.3) (2026-11-03)


### Bug Fixes

* **state:** keep the injected runtime out of what tracers record ([#227](https://github.com/developmentseed/mcp-toolsets-runtime/issues/227)) ([966ef81](https://github.com/developmentseed/mcp-toolsets-runtime/commit/966ef81f1f0597ebd622c52ff500899e20814083))

## [0.12.2](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.12.1...mcp-toolsets-runtime-v0.12.2) (2026-11-03)


### Features

* **agent-ui:** a button that shows or hides the views, hidden to start ([#223](https://github.com/developmentseed/mcp-toolsets-runtime/issues/223)) ([34af494](https://github.com/developmentseed/mcp-toolsets-runtime/commit/34af494d694f807623d38b9e14601b3d9176b2e3))
* **agent-ui:** a New chat button with an icon, one press ([#225](https://github.com/developmentseed/mcp-toolsets-runtime/issues/225)) ([db98246](https://github.com/developmentseed/mcp-toolsets-runtime/commit/db98246ea186d3f61f52109d0b9977b901667ada))
* **api:** a feedback hook and route, and thumbs under each answer in the web client ([#226](https://github.com/developmentseed/mcp-toolsets-runtime/issues/226)) ([6671a1a](https://github.com/developmentseed/mcp-toolsets-runtime/commit/6671a1a7be23fc39a6844ab4477e3f8e510480bb))

## [0.12.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.12.0...mcp-toolsets-runtime-v0.12.1) (2026-10-28)


### Features

* **api:** rebuild the agent when the toolsets' tools change ([#218](https://github.com/developmentseed/mcp-toolsets-runtime/issues/218)) ([e1b5707](https://github.com/developmentseed/mcp-toolsets-runtime/commit/e1b5707effe378b5e41b4042a385af7a8d37feaa))

## [0.12.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.11.1...mcp-toolsets-runtime-v0.12.0) (2026-10-20)


### Features

* a toolset tool can ask the user a question ([#201](https://github.com/developmentseed/mcp-toolsets-runtime/issues/201)) ([4d8ace3](https://github.com/developmentseed/mcp-toolsets-runtime/commit/4d8ace3ff66e6f8c9cca995d2c42b5e283381d8a))
* **api:** store the state a client posts with a run, for tools to read by handle ([#202](https://github.com/developmentseed/mcp-toolsets-runtime/issues/202)) ([1f605d3](https://github.com/developmentseed/mcp-toolsets-runtime/commit/1f605d3dae1ebaab32f5a402bdbdb40eef0184b0))
* **views:** serve views through mcp 2's Apps extension ([#199](https://github.com/developmentseed/mcp-toolsets-runtime/issues/199)) ([8214689](https://github.com/developmentseed/mcp-toolsets-runtime/commit/82146897afabbfe5c288c2dc4aa4433cb33552e9))


### Documentation

* **consuming:** what changes when upgrading to 0.12 ([#203](https://github.com/developmentseed/mcp-toolsets-runtime/issues/203)) ([d527f47](https://github.com/developmentseed/mcp-toolsets-runtime/commit/d527f479344398d283ee625e05874f8e25bd3ac3))

## [0.11.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.11.0...mcp-toolsets-runtime-v0.11.1) (2026-10-16)


### Documentation

* plain English for the long docs, and keep the npm lock's version in step ([#197](https://github.com/developmentseed/mcp-toolsets-runtime/issues/197)) ([7991742](https://github.com/developmentseed/mcp-toolsets-runtime/commit/7991742c93dcc3146f911cb583d12add6ac040c8))

## [0.11.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.10.7...mcp-toolsets-runtime-v0.11.0) (2026-10-16)


### ⚠ BREAKING CHANGES

* mcp 2, and the tool bridge off the retired adapter ([#165](https://github.com/developmentseed/mcp-toolsets-runtime/issues/165))

### Features

* mcp 2, and the tool bridge off the retired adapter ([#165](https://github.com/developmentseed/mcp-toolsets-runtime/issues/165)) ([9cd1705](https://github.com/developmentseed/mcp-toolsets-runtime/commit/9cd1705044598479bb1f0a8658b84a8babb87f65))

## [0.10.7](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.10.6...mcp-toolsets-runtime-v0.10.7) (2026-10-13)


### Bug Fixes

* **api:** tell the client a run failed, never why ([#186](https://github.com/developmentseed/mcp-toolsets-runtime/issues/186)) ([e6adce5](https://github.com/developmentseed/mcp-toolsets-runtime/commit/e6adce51d175cbfbbc8de200cb0f51078ef10e15))

## [0.10.6](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.10.5...mcp-toolsets-runtime-v0.10.6) (2026-10-13)


### Features

* **api:** record who started each thread, and list them in the web client ([#184](https://github.com/developmentseed/mcp-toolsets-runtime/issues/184)) ([d076d88](https://github.com/developmentseed/mcp-toolsets-runtime/commit/d076d8846e932cb7afdef6d7ec00929e536514ab))

## [0.10.5](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.10.4...mcp-toolsets-runtime-v0.10.5) (2026-10-07)


### Documentation

* **readme:** say why the runtime exists before what it is ([#182](https://github.com/developmentseed/mcp-toolsets-runtime/issues/182)) ([a7c77fe](https://github.com/developmentseed/mcp-toolsets-runtime/commit/a7c77fe014f27ba1f4cd33573a23ed5efd5c2f14))

## [0.10.4](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.10.3...mcp-toolsets-runtime-v0.10.4) (2026-10-07)


### Bug Fixes

* **agent:** heal threads left with an unanswered tool call ([#174](https://github.com/developmentseed/mcp-toolsets-runtime/issues/174)) ([6578d4d](https://github.com/developmentseed/mcp-toolsets-runtime/commit/6578d4d648e5578684cc72b386dd9a15c0dbc132))

## [0.10.3](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.10.2...mcp-toolsets-runtime-v0.10.3) (2026-09-24)


### Features

* **ui:** a sign-out control, configured by MCP_AGENT_UI_LOGOUT_URL ([#156](https://github.com/developmentseed/mcp-toolsets-runtime/issues/156)) ([978b496](https://github.com/developmentseed/mcp-toolsets-runtime/commit/978b49636ae732d662119ec10abbdb728cdf0d1f))

## [0.10.2](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.10.1...mcp-toolsets-runtime-v0.10.2) (2026-09-21)


### Bug Fixes

* **toolset:** scaffold the view bridge at this runtime's own version ([#154](https://github.com/developmentseed/mcp-toolsets-runtime/issues/154)) ([d42171b](https://github.com/developmentseed/mcp-toolsets-runtime/commit/d42171be7e1b69ef7fe9bd9bdcedef14c41ea3fd))

## [0.10.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.10.0...mcp-toolsets-runtime-v0.10.1) (2026-09-18)


### Features

* **api:** one run per thread, and a signal when it ends ([#153](https://github.com/developmentseed/mcp-toolsets-runtime/issues/153)) ([350b21b](https://github.com/developmentseed/mcp-toolsets-runtime/commit/350b21b88f31227df93db25d31c9cec70fa5a6ad))


### Bug Fixes

* **api:** answer /connections per caller, and reload the page on a 401 ([#152](https://github.com/developmentseed/mcp-toolsets-runtime/issues/152)) ([c55a0fc](https://github.com/developmentseed/mcp-toolsets-runtime/commit/c55a0fcfd8751ff48b6a6acba2ed10e436792062))
* **state:** describe a state handle by its shape, not an example key ([#150](https://github.com/developmentseed/mcp-toolsets-runtime/issues/150)) ([163bfac](https://github.com/developmentseed/mcp-toolsets-runtime/commit/163bfaccf35794f965b76f871455053eeabdeaeb))

## [0.10.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.9.1...mcp-toolsets-runtime-v0.10.0) (2026-09-18)


### ⚠ BREAKING CHANGES

* the `[web]` extra, the `mcp_agent.web` module, the `mcp-agent-web` entry point, the packaged `McpView.jsx` element and the `mcp-agent install-elements` command are removed. A deployment that served the Chainlit chat should serve `mcp_agent_api.app` instead, which ships its own web client; a host that wants Chainlit specifically can build one against the HTTP API. `AgentSettings` also loses `chainlit_port`.

### Features

* **agent-ui:** size views by their content, and stop re-teaching the state rules ([#149](https://github.com/developmentseed/mcp-toolsets-runtime/issues/149)) ([454eb10](https://github.com/developmentseed/mcp-toolsets-runtime/commit/454eb10b0167e87492fed340086bbf5e7488ef96))
* **agent:** let the agent ask the user with an interrupt tool and AG-UI interrupts ([#147](https://github.com/developmentseed/mcp-toolsets-runtime/issues/147)) ([09e8c14](https://github.com/developmentseed/mcp-toolsets-runtime/commit/09e8c14b079a7ce90be8694c8b0447a27d141712))
* remove the bundled Chainlit host ([#140](https://github.com/developmentseed/mcp-toolsets-runtime/issues/140)) ([b0c0922](https://github.com/developmentseed/mcp-toolsets-runtime/commit/b0c09227d65c2f0c94b7ed84cb188747d1405fe2))


### Documentation

* plain English, and fix what the docs get wrong ([#139](https://github.com/developmentseed/mcp-toolsets-runtime/issues/139)) ([289a6fb](https://github.com/developmentseed/mcp-toolsets-runtime/commit/289a6fb3125e34ceccb7084bb092dcb987ff3fa7))
* **toolset:** ship a toolset-authoring skill with the package ([#138](https://github.com/developmentseed/mcp-toolsets-runtime/issues/138)) ([1e8be98](https://github.com/developmentseed/mcp-toolsets-runtime/commit/1e8be98c49da6fbadbcb8303bc377e28662e7fdb))

## [0.9.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.9.0...mcp-toolsets-runtime-v0.9.1) (2026-09-14)


### Features

* **toolset:** scaffold tools as async by default ([#135](https://github.com/developmentseed/mcp-toolsets-runtime/issues/135)) ([5c68443](https://github.com/developmentseed/mcp-toolsets-runtime/commit/5c684435bb89d6b7888a298d1ec99a1644c0f593))

## [0.9.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.8.5...mcp-toolsets-runtime-v0.9.0) (2026-09-10)


### ⚠ BREAKING CHANGES

* **state:** `inspect_state` is async. A host invoking its graph synchronously must switch to `ainvoke` or `stream_turn`. `read_state_key` also appends its turn note after the JSON on a key more than one turn wrote, so that output is no longer parseable as JSON.

### Features

* **state:** read a state key as it stood at an earlier turn ([#114](https://github.com/developmentseed/mcp-toolsets-runtime/issues/114)) ([6fc5f2b](https://github.com/developmentseed/mcp-toolsets-runtime/commit/6fc5f2b40ec834432d57a34b356a39c053b6a443))


### Documentation

* **state:** inspect_state is a coroutine, so the graph must be awaited ([#134](https://github.com/developmentseed/mcp-toolsets-runtime/issues/134)) ([e1e7f93](https://github.com/developmentseed/mcp-toolsets-runtime/commit/e1e7f936847d7de0362e52ee88c747604ab8856a))

## [0.8.5](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.8.4...mcp-toolsets-runtime-v0.8.5) (2026-09-09)


### Features

* **agent-ui:** let a deployment choose where a typed credential is kept ([#132](https://github.com/developmentseed/mcp-toolsets-runtime/issues/132)) ([5fca200](https://github.com/developmentseed/mcp-toolsets-runtime/commit/5fca200591454ef1f38cf5fd8bbf42ac0f3b90c2))


### Bug Fixes

* **agent-ui:** a spinner on the send button, in place of the ellipsis ([#130](https://github.com/developmentseed/mcp-toolsets-runtime/issues/130)) ([3a5f320](https://github.com/developmentseed/mcp-toolsets-runtime/commit/3a5f320c85a173cac4c6e9813056fab284fd1c08))

## [0.8.4](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.8.3...mcp-toolsets-runtime-v0.8.4) (2026-09-08)


### Features

* **api:** ship an AGUI web client ([#124](https://github.com/developmentseed/mcp-toolsets-runtime/issues/124)) ([ecef409](https://github.com/developmentseed/mcp-toolsets-runtime/commit/ecef409b653600b6adf6f7df831d416526b5d967))

## [0.8.3](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.8.2...mcp-toolsets-runtime-v0.8.3) (2026-09-04)


### Features

* **toolset:** let a repo declare its own deployment config files ([#122](https://github.com/developmentseed/mcp-toolsets-runtime/issues/122)) ([1bf873e](https://github.com/developmentseed/mcp-toolsets-runtime/commit/1bf873e371beecfc74b7209872d6ac06209fce0b))

## [0.8.2](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.8.1...mcp-toolsets-runtime-v0.8.2) (2026-09-04)


### Features

* **index:** discover toolsets on ECS as well as Kubernetes ([#118](https://github.com/developmentseed/mcp-toolsets-runtime/issues/118)) ([d3167ad](https://github.com/developmentseed/mcp-toolsets-runtime/commit/d3167ad927076b907a94014c988574e11e9e3ab1))
* **server:** serve a toolset under a path prefix ([#120](https://github.com/developmentseed/mcp-toolsets-runtime/issues/120)) ([dcbd184](https://github.com/developmentseed/mcp-toolsets-runtime/commit/dcbd1845fd526e806cb33f8bf6b7c85d7dc1bc5c))
* **toolset:** scaffold the deployment file the repo can act on ([#121](https://github.com/developmentseed/mcp-toolsets-runtime/issues/121)) ([3f2ade5](https://github.com/developmentseed/mcp-toolsets-runtime/commit/3f2ade531b0424aad40eefe250fd91f7cff9d2c6))

## [0.8.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.8.0...mcp-toolsets-runtime-v0.8.1) (2026-08-26)


### Bug Fixes

* **fastmcp:** refuse an undeclared tool argument instead of dropping it ([#106](https://github.com/developmentseed/mcp-toolsets-runtime/issues/106)) ([82e6bf7](https://github.com/developmentseed/mcp-toolsets-runtime/commit/82e6bf79e46e35223a7939c4f3597da0fdc7ebbc))

## [0.8.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.7.1...mcp-toolsets-runtime-v0.8.0) (2026-08-25)


### ⚠ BREAKING CHANGES

* **state:** `Kind`, `mcp_runtime.kinds`, `mcp_state.wiring`, `detect_kind`, `entries_of_kind`, `published_kinds`, `publishers`, `BY_DECLARATION`, `BY_HANDLE`, `supplied`, `offers_handles` and `BuiltAgent.withheld` are removed, along with the `tools.withheld` AG-UI activity and `kind` on every state entry the API serves. `offer_handles` loses its `skip` argument. State keys gain the producing tool, so a two-part key is now three parts.

### Features

* **state:** remove Kind; a name is the contract ([#99](https://github.com/developmentseed/mcp-toolsets-runtime/issues/99)) ([148492d](https://github.com/developmentseed/mcp-toolsets-runtime/commit/148492d15840395cf990e58a35811f981c7529f7))

## [0.7.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.7.0...mcp-toolsets-runtime-v0.7.1) (2026-08-24)


### Bug Fixes

* **state:** count every vertex, not every ring ([#97](https://github.com/developmentseed/mcp-toolsets-runtime/issues/97)) ([3c09325](https://github.com/developmentseed/mcp-toolsets-runtime/commit/3c09325496e515dc1b89f693a506f7b2912c5a8d))

## [0.7.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.6.0...mcp-toolsets-runtime-v0.7.0) (2026-08-20)


### ⚠ BREAKING CHANGES

* **api:** patch the shared state object rather than replace it ([#88](https://github.com/developmentseed/mcp-toolsets-runtime/issues/88))

### Features

* **api:** patch the shared state object rather than replace it ([#88](https://github.com/developmentseed/mcp-toolsets-runtime/issues/88)) ([066a6e7](https://github.com/developmentseed/mcp-toolsets-runtime/commit/066a6e7ed043d9b97913dd627b9b00ed169a4601))

## [0.6.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.5.7...mcp-toolsets-runtime-v0.6.0) (2026-08-17)


### ⚠ BREAKING CHANGES

* **api:** say history is the server's, and share the state object ([#86](https://github.com/developmentseed/mcp-toolsets-runtime/issues/86))

### Features

* **api:** read a thread back with its activities, not just its messages ([#87](https://github.com/developmentseed/mcp-toolsets-runtime/issues/87)) ([d0549ea](https://github.com/developmentseed/mcp-toolsets-runtime/commit/d0549ea96fe5c72e31be5862bb9b6803b73657fd))
* **api:** say history is the server's, and share the state object ([#86](https://github.com/developmentseed/mcp-toolsets-runtime/issues/86)) ([701d488](https://github.com/developmentseed/mcp-toolsets-runtime/commit/701d488d2f775ff674648874cdc741135b139d80))


### Bug Fixes

* **state:** teach the two ways to name state apart ([#84](https://github.com/developmentseed/mcp-toolsets-runtime/issues/84)) ([9ea9ef1](https://github.com/developmentseed/mcp-toolsets-runtime/commit/9ea9ef122ce0e6c6caa6cb67fec9a76c3316e65a))

## [0.5.7](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.5.6...mcp-toolsets-runtime-v0.5.7) (2026-08-14)


### Features

* **api:** type the HTTP wire from AG-UI and the read routes from their shapes ([#81](https://github.com/developmentseed/mcp-toolsets-runtime/issues/81)) ([097e162](https://github.com/developmentseed/mcp-toolsets-runtime/commit/097e162dbc9d45a766f28b402fe3edb0b453dbfd))

## [0.5.6](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.5.5...mcp-toolsets-runtime-v0.5.6) (2026-08-13)


### Features

* **api:** a per-run hook for callbacks and context ([#79](https://github.com/developmentseed/mcp-toolsets-runtime/issues/79)) ([5474256](https://github.com/developmentseed/mcp-toolsets-runtime/commit/5474256e33a9cdbfd428f6472ab0bdbbd8a7540b))

## [0.5.5](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.5.4...mcp-toolsets-runtime-v0.5.5) (2026-08-13)


### Documentation

* **examples:** the agui-events service needs the [api] extra ([#77](https://github.com/developmentseed/mcp-toolsets-runtime/issues/77)) ([c76a274](https://github.com/developmentseed/mcp-toolsets-runtime/commit/c76a2743bcd4016bbaa476884a596e5b6b663176))

## [0.5.4](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.5.3...mcp-toolsets-runtime-v0.5.4) (2026-08-13)


### Features

* **api:** a thread's turns, and a state value as it stood at one of them ([#73](https://github.com/developmentseed/mcp-toolsets-runtime/issues/73)) ([7eb61e5](https://github.com/developmentseed/mcp-toolsets-runtime/commit/7eb61e57325f1d2a0d68b63b499995ee392d1f79))
* **api:** mcp_agent_api.app, the routes as a service that starts itself ([#71](https://github.com/developmentseed/mcp-toolsets-runtime/issues/71)) ([49c7456](https://github.com/developmentseed/mcp-toolsets-runtime/commit/49c7456c6bbb37d93c7d153fc519794608b662db))
* **api:** mcp_agent_api.routes, the agent behind four HTTP routes ([#68](https://github.com/developmentseed/mcp-toolsets-runtime/issues/68)) ([78b3d91](https://github.com/developmentseed/mcp-toolsets-runtime/commit/78b3d915f11bcdfdae6d881ec6a95f43c084ab94))
* **examples:** a React chat client on mcp_agent_api, and the service behind it ([#75](https://github.com/developmentseed/mcp-toolsets-runtime/issues/75)) ([c53954b](https://github.com/developmentseed/mcp-toolsets-runtime/commit/c53954b4b4d0bea2e6ee8a677060fa49efcbc061))
* **state:** SESSION_STATE_PROMPT, the model's half of the contract in prompt form ([#72](https://github.com/developmentseed/mcp-toolsets-runtime/issues/72)) ([6b086d8](https://github.com/developmentseed/mcp-toolsets-runtime/commit/6b086d8bca19c7b18aa196b73f0dbc8adf10c0e5))


### Bug Fixes

* **state:** deliver a refusal to the model instead of raising it ([#74](https://github.com/developmentseed/mcp-toolsets-runtime/issues/74)) ([811143f](https://github.com/developmentseed/mcp-toolsets-runtime/commit/811143f79568e9917ad1700d67bbc4525b5cc46f))


### Documentation

* **api:** the agent over HTTP, as a section a consumer can follow ([#76](https://github.com/developmentseed/mcp-toolsets-runtime/issues/76)) ([cd60246](https://github.com/developmentseed/mcp-toolsets-runtime/commit/cd602463a7ba25d2303335fdfbb8be960063c60a))
* **state:** audit SESSION-STATE.md against the source, and make the demo prove it ([#70](https://github.com/developmentseed/mcp-toolsets-runtime/issues/70)) ([3f69563](https://github.com/developmentseed/mcp-toolsets-runtime/commit/3f69563c11d7fdc58d146f0baa3f6525c0a8ab82))

## [0.5.3](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.5.2...mcp-toolsets-runtime-v0.5.3) (2026-08-11)


### Bug Fixes

* **api:** withheld takes the declarations partition_usable returns ([#60](https://github.com/developmentseed/mcp-toolsets-runtime/issues/60)) ([255766a](https://github.com/developmentseed/mcp-toolsets-runtime/commit/255766a3f56dc2f1a6dc6f7d02010ae34e6c2f85))
* **state:** refuse a call carrying a handle nothing substituted ([#62](https://github.com/developmentseed/mcp-toolsets-runtime/issues/62)) ([3e845be](https://github.com/developmentseed/mcp-toolsets-runtime/commit/3e845beb2bd48d34aa75f1278bf7839fa7fe61ad))

## [0.5.2](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.5.1...mcp-toolsets-runtime-v0.5.2) (2026-08-11)


### Features

* **api:** mcp_agent_api.events, one turn as AG-UI events ([#58](https://github.com/developmentseed/mcp-toolsets-runtime/issues/58)) ([26f043a](https://github.com/developmentseed/mcp-toolsets-runtime/commit/26f043a4964c68b15619b34b9b49498c6c8b1a83))

## [0.5.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.5.0...mcp-toolsets-runtime-v0.5.1) (2026-08-11)


### Features

* **mcp-agent:** stream_turn, one turn delivered as it happens ([#56](https://github.com/developmentseed/mcp-toolsets-runtime/issues/56)) ([916f9d8](https://github.com/developmentseed/mcp-toolsets-runtime/commit/916f9d8bf7367d7610b087ed9b3dc6595ed91b66))

## [0.5.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.4.2...mcp-toolsets-runtime-v0.5.0) (2026-08-11)


### ⚠ BREAKING CHANGES

* **packaging:** split [agent] from the Chainlit host, add [web] ([#54](https://github.com/developmentseed/mcp-toolsets-runtime/issues/54))

### Features

* **packaging:** split [agent] from the Chainlit host, add [web] ([#54](https://github.com/developmentseed/mcp-toolsets-runtime/issues/54)) ([8b76e98](https://github.com/developmentseed/mcp-toolsets-runtime/commit/8b76e989297c1d413356114a35b57fdf83488142))

## [0.4.2](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.4.1...mcp-toolsets-runtime-v0.4.2) (2026-08-11)


### Features

* **mcp-agent:** say what a handle resolved to in the tool step ([#52](https://github.com/developmentseed/mcp-toolsets-runtime/issues/52)) ([95c25c2](https://github.com/developmentseed/mcp-toolsets-runtime/commit/95c25c2d87925b5384fde40e9fbfd09206dc8e19))

## [0.4.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.4.0...mcp-toolsets-runtime-v0.4.1) (2026-08-11)


### Documentation

* **state:** count the receipt's fields correctly ([#51](https://github.com/developmentseed/mcp-toolsets-runtime/issues/51)) ([1e7e6d5](https://github.com/developmentseed/mcp-toolsets-runtime/commit/1e7e6d56abc6d0ddd4c2cdc2c7ba4295820eca37))
* **state:** name the two paths in both vocabularies ([#49](https://github.com/developmentseed/mcp-toolsets-runtime/issues/49)) ([9eecd7e](https://github.com/developmentseed/mcp-toolsets-runtime/commit/9eecd7ee0b0d42b0b1a993bb8887aabec8c04440))

## [0.4.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.3.0...mcp-toolsets-runtime-v0.4.0) (2026-08-11)


### Features

* **agent:** host helpers that need no Chainlit ([#44](https://github.com/developmentseed/mcp-toolsets-runtime/issues/44)) ([1f21746](https://github.com/developmentseed/mcp-toolsets-runtime/commit/1f21746174dc0f8339bbb7d53c22c6f5e3dec466))


### Bug Fixes

* **ci:** validate the commit body release-please will parse ([#47](https://github.com/developmentseed/mcp-toolsets-runtime/issues/47)) ([9ecc07d](https://github.com/developmentseed/mcp-toolsets-runtime/commit/9ecc07deb6bf46dfa07e8d6ccf3422c0d41fa8d2))

## [0.3.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.2.1...mcp-toolsets-runtime-v0.3.0) (2026-08-03)


### ⚠ BREAKING CHANGES

* **mcp-agent:** extension points for hosts that layer their own agent ([#42](https://github.com/developmentseed/mcp-toolsets-runtime/issues/42))

### Features

* **mcp-agent:** extension points for hosts that layer their own agent ([#42](https://github.com/developmentseed/mcp-toolsets-runtime/issues/42)) ([a2631ab](https://github.com/developmentseed/mcp-toolsets-runtime/commit/a2631abc68b24819eb897e467cd25b15909a9b81))

## [0.2.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.2.0...mcp-toolsets-runtime-v0.2.1) (2026-07-31)


### Features

* **state:** record what a tool was given from session state ([#40](https://github.com/developmentseed/mcp-toolsets-runtime/issues/40)) ([946dfa1](https://github.com/developmentseed/mcp-toolsets-runtime/commit/946dfa16258b14ad35bf2c796eba2839b0dbc3d5))

## [0.2.0](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.1.8...mcp-toolsets-runtime-v0.2.0) (2026-07-31)


### ⚠ BREAKING CHANGES

* **state:** three defects in binding tools and wiring the state channel ([#38](https://github.com/developmentseed/mcp-toolsets-runtime/issues/38))

### Bug Fixes

* **state:** three defects in binding tools and wiring the state channel ([#38](https://github.com/developmentseed/mcp-toolsets-runtime/issues/38)) ([995a0a6](https://github.com/developmentseed/mcp-toolsets-runtime/commit/995a0a6acb3ce814eb594632841730f0a711aa2e))

## [0.1.8](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.1.7...mcp-toolsets-runtime-v0.1.8) (2026-07-31)


### Bug Fixes

* **mcp-agent:** describe where the BYOM key actually goes ([#36](https://github.com/developmentseed/mcp-toolsets-runtime/issues/36)) ([28b823e](https://github.com/developmentseed/mcp-toolsets-runtime/commit/28b823eb8688268f579cfa1c4f6d73e9eaa7329d))

## [0.1.7](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.1.6...mcp-toolsets-runtime-v0.1.7) (2026-07-31)


### Features

* **mcp-agent:** checkpoint conversations, in memory by default ([#35](https://github.com/developmentseed/mcp-toolsets-runtime/issues/35)) ([1f4abe6](https://github.com/developmentseed/mcp-toolsets-runtime/commit/1f4abe60a447685d94d2a13f6f7921f4c21659a1))
* **mcp-agent:** wire session state into the bundled agent ([#32](https://github.com/developmentseed/mcp-toolsets-runtime/issues/32)) ([1e20568](https://github.com/developmentseed/mcp-toolsets-runtime/commit/1e20568dccd0d6334229e014809b8dca15bbc020))


### Bug Fixes

* **state:** read every stored key, and bound the namespace ([#34](https://github.com/developmentseed/mcp-toolsets-runtime/issues/34)) ([9762592](https://github.com/developmentseed/mcp-toolsets-runtime/commit/976259274e13d484e715e994ef6d204bf01987de))

## [0.1.6](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.1.5...mcp-toolsets-runtime-v0.1.6) (2026-07-31)


### Features

* **runtime:** serve several toolsets in one local process ([#30](https://github.com/developmentseed/mcp-toolsets-runtime/issues/30)) ([4a1760d](https://github.com/developmentseed/mcp-toolsets-runtime/commit/4a1760d56432fe98735eb3c1fadd2cc6912cc963))
* **state:** keep large tool values out of the model, on any MCP server ([#17](https://github.com/developmentseed/mcp-toolsets-runtime/issues/17)) ([4cd1f56](https://github.com/developmentseed/mcp-toolsets-runtime/commit/4cd1f5623a17dd98bc02dd79c655ebe8edf9c7ad))

## [0.1.5](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.1.4...mcp-toolsets-runtime-v0.1.5) (2026-07-30)


### Features

* **mcp-agent:** render tool views in the side panel, not inline ([#29](https://github.com/developmentseed/mcp-toolsets-runtime/issues/29)) ([7a3c6f2](https://github.com/developmentseed/mcp-toolsets-runtime/commit/7a3c6f26a72c84acedf0798cd352524daab12d6a))


### Documentation

* install from PyPI, with badges instead of pinned versions ([#22](https://github.com/developmentseed/mcp-toolsets-runtime/issues/22)) ([9b696bc](https://github.com/developmentseed/mcp-toolsets-runtime/commit/9b696bc84810b3489846e6750245ad4990b57b58))

## [0.1.4](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.1.3...mcp-toolsets-runtime-v0.1.4) (2026-07-30)


### Bug Fixes

* **mcp-view:** report the package's real version to the host ([#20](https://github.com/developmentseed/mcp-toolsets-runtime/issues/20)) ([7cfabc8](https://github.com/developmentseed/mcp-toolsets-runtime/commit/7cfabc8375a45671cdad4bd1a7bdcfff3cdd71d6))

## [0.1.3](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.1.2...mcp-toolsets-runtime-v0.1.3) (2026-07-30)


### Features

* **publish:** release via App token, publish to PyPI and public npm ([#14](https://github.com/developmentseed/mcp-toolsets-runtime/issues/14)) ([b1da2e0](https://github.com/developmentseed/mcp-toolsets-runtime/commit/b1da2e0439d4525274b7d83a379e74a4078198d8))

## [0.1.2](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.1.1...mcp-toolsets-runtime-v0.1.2) (2026-07-28)


### Bug Fixes

* **release:** publish the npm bridge inline and lock versions in step ([#12](https://github.com/developmentseed/mcp-toolsets-runtime/issues/12)) ([ee28bc2](https://github.com/developmentseed/mcp-toolsets-runtime/commit/ee28bc208b4f8af0022a4796dad08d7da54570bb))

## [0.1.1](https://github.com/developmentseed/mcp-toolsets-runtime/compare/mcp-toolsets-runtime-v0.1.0...mcp-toolsets-runtime-v0.1.1) (2026-07-28)


### Features

* extract shared runtime into an installable package ([#1](https://github.com/developmentseed/mcp-toolsets-runtime/issues/1)) ([ca9ec3d](https://github.com/developmentseed/mcp-toolsets-runtime/commit/ca9ec3d37893b54dfd53409d4e4c13c7fef1b762))

## Changelog

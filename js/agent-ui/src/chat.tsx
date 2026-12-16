import {
  buildResumeArray,
  HttpAgent,
  type Interrupt,
  type Message,
  type ResumeEntry,
} from "@ag-ui/client";
import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

import {
  callForView,
  declaredCredentials,
  readConnections,
  readState,
  readThread,
  readThreads,
  readTurns,
  REASONS,
  sendFeedback,
  type Reason,
  refusedAsBusy,
  refusedAsTooLong,
  type ThreadInfo,
  ViewCallError,
  waitForIdle,
} from "./agui";
import { apiUrl, config, type CredentialStore } from "./config";
import {
  type Declared,
  forget as forgetCredentials,
  headersFor,
  load as loadCredentials,
  outstanding,
  save as saveCredentials,
} from "./credentials";
import { apiFetch } from "./session";

/** What `GET /connections` says this deployment is. */
type Connected = Awaited<ReturnType<typeof readConnections>>;

/** Session state as the stream describes it: no payloads, one line per key. */
type StateEntry = {
  tool?: string;
  bytes?: number;
  seq?: number;
  /** Parameter -> the state key it came from, or "model". Absent when the
   * producing call took no arguments. */
  inputs?: Record<string, string>;
  /** The turn this value was written in. */
  turn?: number;
  /** How many turns hold a value for this key, this one included. Absent when
   * it is one, so its presence *is* the signal: a key shows one value, and
   * without this a panel cannot say an earlier turn holds another. Each turn
   * it counts is one `?turn=N` can fetch. */
  turnsWritten?: number;
};

/** Every argument of the call that produced an entry, in a stable order.
 *
 * Both halves, not just the model's. The listing a *refusal* shows the model
 * names only what the model wrote, because every line there costs context and
 * "this one came from state" is the unremarkable case. A panel has neither
 * constraint and a reader has no memory of the call, which by now has scrolled
 * away — dropping half the record here would leave the chain unreadable from
 * the one surface built to show it.
 *
 * One level, deliberately: this reads the call that produced the entry and
 * follows nothing further. The reader follows it by clicking, since every
 * state-sourced input names a key that is itself a row in this panel. */
function producedBy(entry: StateEntry): [string, string][] {
  // Model-authored first: it is the caveat, and a reader scanning a column of
  // these is looking for it rather than for the unremarkable half.
  return Object.entries(entry.inputs ?? {}).sort(
    ([a, from], [b, other]) =>
      Number(other === "model") - Number(from === "model") ||
      a.localeCompare(b),
  );
}

/** `state key -> the arguments of the call that produced it`.
 *
 * The value a model wrote is deliberately *not* on the wire: `inputs` carries
 * parameter names and state keys and nothing else, because an argument can be
 * arbitrarily large and the state channel is re-sent every turn. A client does
 * not need it to be — it already holds the call. `state.published` names the
 * `toolCallId`, the transcript holds that call, and this is the join.
 *
 * Read across every message rather than one turn's, so a key published three
 * turns ago still resolves.
 */
function producedArguments(
  all: readonly Message[],
): Record<string, Record<string, unknown>> {
  const calls: Record<string, Record<string, unknown>> = {};
  for (const message of all) {
    for (const call of (message as any).toolCalls ?? []) {
      try {
        calls[call.id] = JSON.parse(call.function.arguments || "{}");
      } catch {
        calls[call.id] = {};
      }
    }
  }
  const found: Record<string, Record<string, unknown>> = {};
  for (const message of all) {
    if ((message as any).activityType !== "state.published") continue;
    const content = (message as any).content;
    const args = calls[content?.toolCallId];
    if (!args) continue;
    for (const key of Object.values<string>(content?.published ?? {})) {
      found[key] = args;
    }
  }
  return found;
}

/** How much of a model-authored value fits on a line before it is folded. */
const INLINE = 56;

/** Whether a value is a string holding JSON — an object or an array.
 *
 * Providers differ on whether a structured argument arrives as an object or
 * as the text of one, and the server coerces either. Rendering the text form
 * with `JSON.stringify` escapes it a second time, which helps nobody. Only
 * objects and arrays qualify: a model that wrote the string "4" wrote a
 * string, and quoting it is the honest rendering. */
function isJsonText(value: unknown): value is string {
  if (typeof value !== "string") return false;
  try {
    const parsed: unknown = JSON.parse(value);
    return typeof parsed === "object" && parsed !== null;
  } catch {
    return false;
  }
}

/** A value as the tool received it, indented. */
function pretty(value: unknown): string {
  return isJsonText(value)
    ? JSON.stringify(JSON.parse(value), null, 2)
    : JSON.stringify(value, null, 2);
}

/** A value with every stringified-JSON field inside it parsed back.
 *
 * `isJsonText` spots the trick for one value; a tool call's arguments can
 * nest it at any depth (`{"terms": "[\"fire\"]"}`), because a provider that
 * encodes one structured argument as text does it wherever one appears. So
 * this walks the whole tree rather than the top level, and a reader sees the
 * list the model wrote instead of the escaping it arrived in.
 */
function unescaped(value: unknown): unknown {
  if (isJsonText(value)) return unescaped(JSON.parse(value));
  if (Array.isArray(value)) return value.map(unescaped);
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value).map(([key, entry]) => [key, unescaped(entry)]),
    );
  }
  return value;
}

/** A call's own arguments, indented and unescaped.
 *
 * Malformed JSON falls back to the raw string: a provider that wrote it badly
 * is a thing to see rather than to hide behind an empty object, and the tool's
 * own result says what was wrong with it.
 */
function prettyArgs(argumentsJson: string): string {
  try {
    return JSON.stringify(unescaped(JSON.parse(argumentsJson || "{}")), null, 2);
  } catch {
    return argumentsJson;
  }
}

/** The value the model wrote, shown whole or folded.
 *
 * The case worth seeing is the expensive one — a model inlining a large
 * literal into an untagged parameter — and that is exactly the case that
 * would fill the panel. `<details>` because collapsing is what the element is
 * for, and the keyboard and screen-reader behaviour comes with it.
 */
function Wrote({ value }: { value: unknown }) {
  if (value === undefined) {
    // The producing call has left the transcript, so what it wrote cannot be
    // recovered — only that the model wrote it, which the colour already says.
    return (
      <code className="wrote" title="written by the model; the call it was written in is no longer in the transcript">
        —
      </code>
    );
  }
  // Quoted, so a string reads as a value rather than as a second identifier
  // beside the parameter — except where it is the text of an object, which
  // `JSON.stringify` would escape twice.
  const whole = isJsonText(value) ? value : JSON.stringify(value);
  if (whole.length <= INLINE) {
    return <code className="wrote">{whole}</code>;
  }
  return (
    <details className="folded">
      <summary>
        <code className="wrote">{whole.slice(0, INLINE)}…</code>
        <span className="dim"> · {whole.length} chars</span>
      </summary>
      <pre>{pretty(value)}</pre>
    </details>
  );
}

/** A state key that may wrap, preferring its own separators.
 *
 * `<toolset>/<tool>/<field>` has no spaces, so a narrow column breaks it
 * mid-word — `datas / ets` — unless it is told where the seams are. `<wbr>`
 * marks them; `overflow-wrap: break-word` remains the fallback for a segment
 * too long to fit on its own. */
function Key({ value }: { value: string }) {
  const parts = value.split("/");
  return (
    <>
      {parts.map((part, index) => (
        <Fragment key={index}>
          {index > 0 ? (
            <>
              /<wbr />
            </>
          ) : null}
          {part}
        </Fragment>
      ))}
    </>
  );
}

/** Every key the thread holds, which is what the state channel describes. */
type Snapshot = Record<string, StateEntry>;

/**
 * Key inside AG-UI's `state` object holding session-state metadata. The rest
 * of that object belongs to the client, and every operation the server sends
 * names a path inside this one key — so whatever a client keeps beside it
 * survives a run untouched.
 */
const TOOL_STATE = "toolState";

/** What a reader is told when a run fails and the server did not say why,
 * as when the request itself failed. The server says why only when its
 * reason is written for the user (a `UserFacingError`); otherwise it sends
 * this same sentence, and logs the cause against the thread id, which is in
 * this page's URL. */
const RUN_FAILED = "The assistant could not answer. Please try again.";

/** One JSON Patch operation, as `STATE_DELTA` carries them. */
type Operation = { op: string; path: string; value?: StateEntry };

/**
 * Our `toolState`, moved on by one delta.
 *
 * Short because the server only ever sends two shapes: `add` of the whole
 * namespace, which opens every run and is the resynchronisation point, and
 * `add`/`remove` of one key under it. RFC 6901 escaping has to be undone —
 * state keys are `toolset/name`, and `/` is the pointer's own separator.
 */
function applyDelta(state: Snapshot, delta: Operation[]): Snapshot {
  let next = state;
  for (const { op, path, value } of delta) {
    if (path === `/${TOOL_STATE}`) {
      next = { ...((value ?? {}) as unknown as Snapshot) };
      continue;
    }
    const key = path
      .slice(`/${TOOL_STATE}/`.length)
      .replace(/~1/g, "/")
      .replace(/~0/g, "~");
    next = { ...next };
    if (op === "remove") delete next[key];
    else if (value) next[key] = value;
  }
  return next;
}

/** The activity messages naming one tool call — `mcp.view` and both state
 * halves alike.
 *
 * A turn's `published` origins reach only `state.published`, because that is
 * the one activity keyed by what it wrote. A view is published under no key
 * and a `state.consumed` writes none, so neither is in that map. Every
 * activity carries the `toolCallId` it belongs to, and an activity is a
 * message, so reading the messages is what covers all three.
 */
function activitiesOf(all: readonly Message[], toolCallId: string): string[] {
  return all
    .filter(
      (message) =>
        (message as any).role === "activity" &&
        (message as any).content?.toolCallId === toolCallId,
    )
    .map((message) => String(message.id));
}

/** Where a key came from, read off the `state.published` that announced it.
 *
 * The announcing activity is not held here: both hover paths resolve
 * activities through `activitiesOf`, which finds all three rather than only
 * the one that named a key. */
type Origin = { toolCallId: string; tool: string };

/** One question and what it did.
 *
 * The stream has no turn boundary in it — `RUN_STARTED` and `RUN_FINISHED`
 * bracket a run, but a client that reloads mid-thread never saw them. So a
 * turn is marked here, at the point the question is asked, and `from` is where
 * its messages begin.
 */
type Turn = {
  n: number;
  question: string;
  /** The question's own message id, so scrolling to a turn needs no index. */
  questionId: string;
  from: number;
  /** Cumulative, not a delta: everything in state as of this turn. */
  state: Snapshot;
  /** Only the keys *this* turn wrote, and which call wrote each. */
  published: Record<string, Origin>;
  /** The run that finished the turn, from `RUN_STARTED` or the turns route.
   * What feedback on the turn names. Null until the run starts, and where
   * the turn's checkpoints carry no run id. */
  runId: string | null;
};

/** What a hover has lit up, on all three sides at once. */
type Linked = { keys: string[]; calls: string[]; activities: string[] };

const NOTHING: Linked = { keys: [], calls: [], activities: [] };

/** The line a minimal client prints. Every activity carries one, generated by
 * the `mcp_agent.host` helpers, so the wire and this client cannot drift. A
 * client with opinions reads the fields beside it instead. */
function shown(content: any): string {
  if (typeof content?.display === "string") return content.display;
  // state.consumed carries one receipt per parameter, each with its own line.
  if (content?.received) {
    return Object.entries<any>(content.received)
      .map(([parameter, receipt]) => `${parameter} ${receipt.display}`)
      .join("   ·   ");
  }
  return JSON.stringify(content);
}

/** A tool's result as something to read rather than as the string it arrived
 * as: indented where it is JSON, untouched where it is prose.
 *
 * Nested stringified JSON is parsed back here too, for the reason it is in a
 * call's arguments — a provider that encodes structured data as text does it
 * on the way out as well as on the way in.
 *
 * Which of the two it turned out to be is not returned, because nothing needs
 * telling: the block is a tool's result either way, and whether it is a
 * structure or a sentence is the first thing a reader sees in it.
 */
function prettyResult(result: string): string {
  try {
    const parsed: unknown = JSON.parse(result);
    if (typeof parsed === "object" && parsed !== null) {
      return JSON.stringify(unescaped(parsed), null, 2);
    }
  } catch {
    // A tool that answered in prose, which is most of them.
  }
  return result;
}

function bytes(size?: number): string {
  if (size === undefined) return "";
  return size < 1024 ? `${size} B` : `${(size / 1024).toFixed(1)} kB`;
}

/** What one answer to a question is: a choice, or no answer at all. */
type Response =
  { status: "resolved"; payload: unknown } | { status: "cancelled" };

/** An `interrupt` call, drawn as the question it asks.
 *
 * Drawn from the call's own arguments rather than from the interrupt, so the
 * question still reads after it is answered and after a reload. The interrupt
 * only says whether it is still open, and `result` — the tool message for this
 * call — is the answer once there is one.
 *
 * `given` is this question's answer while it waits, disabled, for the others:
 * a run that asked two questions takes both answers in one resume. It is held
 * by the chat rather than here, so a resume the server refuses clears it and
 * the buttons come back.
 */
function Question({
  call,
  open,
  given,
  result,
  onAnswer,
}: {
  call: any;
  open: Interrupt | undefined;
  given: Response | undefined;
  result: string | undefined;
  onAnswer: (interruptId: string, response: Response) => void;
}) {
  const [picked, setPicked] = useState<string[]>([]);
  let args: {
    question?: string;
    options?: { value: string; label: string }[];
    multiple?: boolean;
  } = {};
  try {
    args = JSON.parse(call.function.arguments || "{}");
  } catch {
    // A call the model wrote badly draws as an empty question; the tool's own
    // result says what was wrong with it.
  }
  const active = Boolean(open) && result === undefined && !given;
  const answer = (response: Response) => {
    if (open) onAnswer(open.id, response);
  };
  return (
    <div className="question">
      <p>{args.question}</p>
      <div className="choices">
        {(args.options ?? []).map((option) => (
          <button
            key={option.value}
            className={picked.includes(option.value) ? "choice on" : "choice"}
            disabled={!active}
            aria-pressed={
              args.multiple ? picked.includes(option.value) : undefined
            }
            onClick={() =>
              args.multiple
                ? setPicked((held) =>
                    held.includes(option.value)
                      ? held.filter((value) => value !== option.value)
                      : [...held, option.value],
                  )
                : answer({
                    status: "resolved",
                    payload: { choice: option.value },
                  })
            }
          >
            {option.label}
          </button>
        ))}
      </div>
      {active ? (
        <div className="choices">
          {args.multiple ? (
            <button
              disabled={picked.length === 0}
              onClick={() =>
                answer({ status: "resolved", payload: { choice: picked } })
              }
            >
              send
            </button>
          ) : null}
          <button
            className="link"
            onClick={() => answer({ status: "cancelled" })}
          >
            skip
          </button>
        </div>
      ) : null}
      {result !== undefined ? (
        <p className="dim">{result}</p>
      ) : given ? (
        <p className="dim">waiting for the other answers</p>
      ) : null}
    </div>
  );
}

/** A question no `interrupt` call holds: one a tool asked mid-call.
 *
 * Drawn from `responseSchema`. An MCP form request asks for a flat object of
 * strings, numbers, booleans and enums, one or several, so a native input per
 * property is the whole form, and the browser's constraint validation
 * (required, min, max, length, pattern, email) is the validation. Anything
 * else — a round that asked several things at once nests an object per
 * request — can only be skipped.
 */
function Asked({
  open,
  given,
  onAnswer,
}: {
  open: Interrupt;
  given: Response | undefined;
  onAnswer: (interruptId: string, response: Response) => void;
}) {
  const schema = (open.responseSchema ?? {}) as Record<string, any>;
  // An optional field comes as `anyOf: [the type, null]` (pydantic's shape);
  // the input is the type's, and a null default is no default.
  const plain = (field: any) => {
    const typed = field.anyOf?.find((one: any) => one.type !== "null");
    const own = field.anyOf?.length === 2 && typed ? { ...field, ...typed } : field;
    return own.default === null ? { ...own, default: undefined } : own;
  };
  const fields = Object.entries(
    (schema.properties ?? {}) as Record<string, any>,
  ).map(([name, field]) => [name, plain(field)] as [string, any]);
  const required = new Set<string>(schema.required ?? []);
  const [values, setValues] = useState<Record<string, string | string[]>>(
    () =>
      Object.fromEntries(
        fields
          .filter(([, field]) => field.default !== undefined)
          .map(([name, field]) => [
            name,
            Array.isArray(field.default)
              ? field.default.map(String)
              : String(field.default),
          ]),
      ),
  );
  // The choices of an enum, titled or not, single or (an array of) several.
  const choices = (field: any): [string, string][] | undefined => {
    const of = field.type === "array" ? (field.items ?? {}) : field;
    return (
      of.enum?.map((value: unknown) => [String(value), String(value)]) ??
      of.oneOf?.map((one: any) => [
        String(one.const),
        one.title ?? String(one.const),
      ])
    );
  };
  const flat =
    fields.length > 0 &&
    fields.every(
      ([, field]) =>
        choices(field) ||
        ["string", "number", "integer", "boolean"].includes(field.type),
    );
  const active = !given;
  const set = (name: string, value: string | string[]) =>
    setValues((held) => ({ ...held, [name]: value }));
  const send = (form: HTMLFormElement) => {
    if (!form.reportValidity()) return;
    const payload: Record<string, unknown> = {};
    for (const [name, field] of fields) {
      const raw = values[name];
      if (field.type === "boolean") payload[name] = raw === "true";
      else if (raw === undefined || raw === "") continue;
      else if (field.type === "number" || field.type === "integer")
        payload[name] = Number(raw);
      else payload[name] = raw;
    }
    onAnswer(open.id, { status: "resolved", payload });
  };
  const control = (name: string, field: any) => {
    const common = {
      disabled: !active,
      required: required.has(name),
      title: field.description,
    };
    const options = choices(field);
    if (options && field.type === "array") {
      return (
        <select
          {...common}
          multiple
          value={(values[name] as string[]) ?? []}
          onChange={(event) =>
            set(
              name,
              Array.from(event.target.selectedOptions, (each) => each.value),
            )
          }
        >
          {options.map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      );
    }
    if (options) {
      return (
        <select
          {...common}
          value={(values[name] as string) ?? ""}
          onChange={(event) => set(name, event.target.value)}
        >
          <option value=""></option>
          {options.map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      );
    }
    if (field.type === "boolean") {
      return (
        <input
          {...common}
          required={false}
          type="checkbox"
          checked={values[name] === "true"}
          onChange={(event) => set(name, String(event.target.checked))}
        />
      );
    }
    const kinds: Record<string, string> = {
      email: "email",
      uri: "url",
      date: "date",
      "date-time": "datetime-local",
    };
    return (
      <input
        {...common}
        type={
          field.type === "string" ? (kinds[field.format] ?? "text") : "number"
        }
        step={field.type === "integer" ? 1 : "any"}
        min={field.minimum}
        max={field.maximum}
        minLength={field.minLength}
        maxLength={field.maxLength}
        pattern={field.pattern}
        placeholder={field.description}
        value={(values[name] as string) ?? ""}
        onChange={(event) => set(name, event.target.value)}
      />
    );
  };
  return (
    <div className="question">
      <p>{open.message}</p>
      <form
        className="fields"
        onSubmit={(event) => {
          event.preventDefault();
          send(event.currentTarget);
        }}
      >
        {flat ? (
          fields.map(([name, field]) => (
            <label key={name}>
              {field.title ?? name}
              {control(name, field)}
            </label>
          ))
        ) : (
          <p className="dim">This question cannot be answered here.</p>
        )}
        {active ? (
          <div className="choices">
            {flat ? <button type="submit">send</button> : null}
            <button
              type="button"
              className="link"
              onClick={() => onAnswer(open.id, { status: "cancelled" })}
            >
              skip
            </button>
          </div>
        ) : (
          <p className="dim">waiting for the other answers</p>
        )}
      </form>
    </div>
  );
}

/** ext-apps `LATEST_PROTOCOL_VERSION`, which the view's SDK checks. */
const UI_PROTOCOL_VERSION = "2026-01-26";

/** How tall a view is allowed to be, in pixels.
 *
 * `initial` is what it gets before it has said anything, so a view whose SDK
 * never reports a size still renders in a usable box. The floor is a line of
 * text: a view whose answer is one sentence — an empty result, a failed call —
 * should take one sentence's room rather than a panel's. The ceiling is what
 * keeps a 500-row table from owning the scrollback; past it the frame scrolls
 * inside itself.
 */
const HEIGHT = { initial: 240, min: 44, max: 1000 };

/** A tool's `ui://` bundle, mounted and driven over MCP Apps `ui/*`.
 *
 * This is the host end of the same JSON-RPC-over-postMessage protocol Claude,
 * ChatGPT, Goose and VS Code implement — the view's end is the standard
 * `@modelcontextprotocol/ext-apps` SDK, wrapped by `@developmentseed/mcp-view`.
 * The exchange is four messages:
 *
 *     view "ui/initialize"                 -> host info and capabilities
 *     view "ui/notifications/initialized"  -> host pushes tool-input, then
 *                                             tool-result (that order is
 *                                             required, and the view only
 *                                             needs the second)
 *     view "ui/message"                    -> a turn back into the chat
 *
 * and, whenever the view wants more than its tool's result:
 *
 *     view "tools/call"                    -> one tool's result, for the view
 *
 * which goes to `POST /views/{toolset}/{view}/call` with the visitor's
 * credential headers — the ones a run sends — and comes back as the answer.
 * The API refuses a tool whose `_meta.ui.visibility` leaves out `"app"`, or
 * one another toolset serves; the refusal is the view's JSON-RPC error. The
 * result goes to the frame alone: nothing is added to the transcript, and no
 * turn runs. `hostCapabilities.serverTools` is what tells the view it may ask,
 * and it is only sent where the deployment takes the call (`config.view_calls`);
 * elsewhere a `tools/call` is answered "method not found".
 *
 * A reply is only posted to the document that asked. The frame keeps its
 * window across a reload, and JSON-RPC ids start again in the new document,
 * so a slow answer to the old one would land on the new one's request of the
 * same id. Each `ui/initialize` starts a new document, so it starts a new
 * generation, and an answer from an earlier one is dropped.
 *
 * Another message runs the other way and is not part of that sequence:
 *
 *     view "ui/notifications/size-changed" -> the height the view wants
 *
 * The SDK sends it on its own — `@modelcontextprotocol/ext-apps` observes the
 * document and reports every change, so a view built on
 * `@developmentseed/mcp-view` needs no code for this. A host may act on it or
 * ignore it; this one acts, within `HEIGHT`.
 *
 * `src` is the view route rather than `srcdoc`, so the bundle really is fetched
 * over HTTP — that route exists because a bundle is hundreds of kilobytes and
 * does not change between turns. `allow-scripts` without `allow-same-origin`
 * gives the frame an opaque origin: it can run, and it can reach nothing.
 */
function View({
  uri,
  data,
  headers,
  onMessage,
}: {
  uri: string;
  data: unknown;
  /** The credential headers a run sends, for the view's `tools/call`. */
  headers: Record<string, string>;
  onMessage: (text: string) => void;
}) {
  const frame = useRef<HTMLIFrameElement>(null);
  // What the view has asked for, starting at what it gets before it has asked.
  const [height, setHeight] = useState(HEIGHT.initial);
  const [toolset, view] = uri.replace("ui://", "").split("/");
  // The turn's data never changes once rendered, but the listener is mounted
  // once — so it reads through a ref rather than closing over the first value.
  const latest = useRef(data);
  latest.current = data;
  const reply = useRef(onMessage);
  reply.current = onMessage;
  // Read at call time rather than mount time, so a key typed after the view
  // was drawn is the one its next call carries.
  const credentials = useRef(headers);
  credentials.current = headers;
  // Which document of the frame is current; see the note on stale replies.
  const generation = useRef(0);

  useEffect(() => {
    const iframe = frame.current;
    if (!iframe) return;
    const post = (message: unknown) =>
      iframe.contentWindow?.postMessage(message, "*");

    function handle(event: MessageEvent) {
      if (event.source !== iframe?.contentWindow) return;
      const message = event.data;
      if (!message || message.jsonrpc !== "2.0") return;

      if (message.method === "ui/initialize") {
        generation.current += 1;
        post({
          jsonrpc: "2.0",
          id: message.id,
          result: {
            protocolVersion: UI_PROTOCOL_VERSION,
            hostInfo: { name: "mcp-agent-ui", version: "1.0.0" },
            hostCapabilities: config.view_calls
              ? { message: { text: {} }, serverTools: {} }
              : { message: { text: {} } },
            hostContext: {},
          },
        });
      } else if (message.method === "ui/notifications/initialized") {
        post({
          jsonrpc: "2.0",
          method: "ui/notifications/tool-input",
          params: { arguments: {} },
        });
        post({
          jsonrpc: "2.0",
          method: "ui/notifications/tool-result",
          params: { content: [], structuredContent: latest.current },
        });
      } else if (message.method === "ui/notifications/size-changed") {
        const asked = message.params?.height;
        if (typeof asked === "number" && Number.isFinite(asked)) {
          setHeight(Math.min(Math.max(asked, HEIGHT.min), HEIGHT.max));
        }
      } else if (message.method === "ui/message" && message.id !== undefined) {
        const text = (message.params?.content ?? [])
          .filter((block: any) => block?.type === "text")
          .map((block: any) => block.text)
          .join("");
        if (text) reply.current(text);
        post({ jsonrpc: "2.0", id: message.id, result: {} });
      } else if (message.method === "tools/call" && message.id !== undefined) {
        const asked = generation.current;
        const answer = (body: object) => {
          // The frame reloaded since it asked: this is not the new document's.
          if (generation.current === asked) {
            post({ jsonrpc: "2.0", id: message.id, ...body });
          }
        };
        if (!config.view_calls) {
          answer({
            error: {
              code: -32601,
              message: "this host does not run tools for views",
            },
          });
          return;
        }
        callForView(toolset, view, message.params ?? {}, credentials.current)
          .then((result) => answer({ result }))
          .catch((error: unknown) =>
            answer({
              error: {
                // -32602 when the API refused the call (403, 404, 422); -32603 otherwise.
                code:
                  error instanceof ViewCallError &&
                  [403, 404, 422].includes(error.status)
                    ? -32602
                    : -32603,
                message: error instanceof Error ? error.message : String(error),
              },
            }),
          );
      }
    }

    window.addEventListener("message", handle);
    return () => window.removeEventListener("message", handle);
  }, []);

  return (
    <iframe
      ref={frame}
      className="view"
      style={{ height }}
      title={uri}
      src={apiUrl(`/views/${toolset}/${view}`)}
      sandbox="allow-scripts"
    />
  );
}

/** Three dots for a run that is waiting on something.
 *
 * With the receipts folded away a run is otherwise silent between the question
 * and the answer. The dots sit under the call they wait on, so the transcript
 * itself says which call is running; with no call in flight the model has the
 * turn, and they sit at the end of the log instead. Decoration for a screen
 * reader: the send button's `aria-busy` says the run is going. */
function Dots({ thinking = false }: { thinking?: boolean }) {
  return (
    <i className={thinking ? "dots thinking" : "dots"} aria-hidden="true">
      <b />
      <b />
      <b />
    </i>
  );
}

/** The screen before anyone has asked anything.
 *
 * A deployment can write the paragraph and the example questions; failing
 * that, this says what the agent is actually connected to. A greeting written
 * into the client would be wrong in every repository that installs it, and
 * "connected to nothing" is worth seeing rather than hiding behind a welcome.
 */
/** Thumbs under a turn's last answer, and the form a press opens.
 *
 * Nothing is sent on the press itself: the form is where a thumbs down names
 * a reason and either adds a comment, and a verdict with neither is still a
 * verdict — "send" with the form empty records the thumb alone. Sent, the
 * chosen thumb stays lit and the other goes, so a reload is the only way to
 * say it twice, and the server takes that as two.
 */
function Feedback({ threadId, runId }: { threadId: string; runId: string }) {
  const [score, setScore] = useState<1 | -1 | null>(null);
  const [reason, setReason] = useState<Reason | "">("");
  const [comment, setComment] = useState("");
  const [stage, setStage] = useState<"closed" | "open" | "sending" | "sent" | "failed">(
    "closed",
  );
  const done = stage === "sent";
  // The form opens under the last answer, which is at the foot of the log,
  // so without this the textarea and send sit below the fold.
  const form = useRef<HTMLFormElement>(null);
  useEffect(() => {
    if (stage === "open") {
      form.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [stage]);

  const pick = (value: 1 | -1) => {
    if (done || stage === "sending") return;
    setScore(value);
    setStage("open");
  };

  async function send() {
    if (score === null) return;
    setStage("sending");
    try {
      await sendFeedback({
        threadId,
        runId,
        score,
        reason: score < 0 && reason ? reason : undefined,
        comment: comment.trim() || undefined,
      });
      setStage("sent");
    } catch {
      setStage("failed");
    }
  }

  const thumb = (value: 1 | -1, label: string) => (
    <button
      type="button"
      className={score === value ? "thumb on" : "thumb"}
      aria-pressed={score === value}
      aria-label={label}
      title={label}
      disabled={done || stage === "sending"}
      onClick={() => pick(value)}
    >
      <svg viewBox="0 0 16 16" aria-hidden="true">
        <path
          d="M2.5 7h2.5v6.5H2.5zM5 7.5l3-5c1.2 0 2 .8 2 2L9.5 7h3.3c.9 0 1.5.8 1.3 1.6l-1 4.3c-.2.9-.8 1.6-1.7 1.6H5"
          transform={value < 0 ? "rotate(180 8 8)" : undefined}
        />
      </svg>
    </button>
  );

  return (
    <div className="feedback">
      <div className="thumbs">
        {thumb(1, "Good answer")}
        {thumb(-1, "Bad answer")}
        {done ? <span className="dim">Thanks for the feedback!</span> : null}
      </div>
      {(stage === "open" || stage === "sending" || stage === "failed") && score !== null ? (
        <form
          ref={form}
          className="verdict"
          onSubmit={(event) => {
            event.preventDefault();
            void send();
          }}
        >
          {score < 0 ? (
            <label>
              <span>What went wrong?</span>
              <select
                value={reason}
                onChange={(event) => setReason(event.target.value as Reason | "")}
              >
                <option value="">choose, or leave it</option>
                {REASONS.map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
          ) : null}
          <textarea
            rows={2}
            value={comment}
            placeholder={
              score > 0 ? "What was good about it? (optional)" : "What was wrong? (optional)"
            }
            onChange={(event) => setComment(event.target.value)}
          />
          <div className="choices">
            <button type="submit" disabled={stage === "sending"}>
              send
            </button>
            <button
              type="button"
              className="link"
              onClick={() => {
                setScore(null);
                setStage("closed");
              }}
            >
              cancel
            </button>
            {stage === "failed" ? (
              <span className="dim">not recorded, try again</span>
            ) : null}
          </div>
        </form>
      ) : null}
    </div>
  );
}

/** Questions the agent offers to answer next, as buttons under its answer.
 *
 * A click is a new question like any typed one, not an answer to anything: the
 * run did not stop for these, so the box stays open and the visitor is free to
 * ask something else instead.
 */
function FollowUps({
  questions,
  disabled,
  onAsk,
}: {
  questions: string[];
  disabled: boolean;
  onAsk: (text: string) => void;
}) {
  return (
    <div className="said follow-ups">
      <span className="dim">You can also ask</span>
      <div className="examples">
        {questions.map((each) => (
          <button
            key={each}
            className="example"
            disabled={disabled}
            onClick={() => onAsk(each)}
          >
            {each}
          </button>
        ))}
      </div>
    </div>
  );
}

function Opening({
  connected,
  missing,
  onAsk,
  onKeys,
}: {
  connected: Connected | null;
  missing: Declared[];
  onAsk: (text: string) => void;
  onKeys: () => void;
}) {
  const names = connected?.toolsets.map((each) => each.name) ?? [];
  return (
    <div className="opening">
      {config.greeting ? (
        <p>{config.greeting}</p>
      ) : names.length > 0 ? (
        <p className="dim">
          Connected to{" "}
          {names.map((name, index) => (
            <Fragment key={name}>
              {index ? ", " : ""}
              <code>{name}</code>
            </Fragment>
          ))}
          {connected ? ` · ${connected.tools.length} tools` : null}
        </p>
      ) : (
        <p className="dim">Ask something.</p>
      )}

      {missing.length > 0 ? (
        <p className="warn">
          {missing.length === 1
            ? "A connected toolset wants a key"
            : `Connected toolsets want ${missing.length} keys`}{" "}
          before those tools can run.{" "}
          <button className="link" onClick={onKeys}>
            add {missing.length === 1 ? "it" : "them"}
          </button>
        </p>
      ) : null}

      {config.examples.length > 0 ? (
        <div className="examples">
          {config.examples.map((each) => (
            <button key={each} className="example" onClick={() => onAsk(each)}>
              {each}
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}

/** How long what is typed here survives, in the visitor's terms.
 *
 * The deployment chooses the store; the person handing over a key is the one
 * who needs to know what was chosen, and they cannot see a container's
 * environment. Saying "kept in this browser" under every setting would be
 * false for `none` and would hide the tab-closing part of `session` — which is
 * the half of that setting a visitor on a shared machine actually cares about.
 */
const KEPT: Record<CredentialStore, string> = {
  local: "Remembered on this browser, including after it closes.",
  session: "Remembered until this tab closes.",
  none: "Kept only while this page is open, and never stored.",
};

/** The caller's threads, newest first, in a right-hand column that collapses
 * to a spine.
 *
 * Each is labelled by its first question, with the time it was started. The
 * open thread is marked rather than offered.
 */
function Threads({
  threads,
  current,
  shut,
  onToggle,
  onOpen,
}: {
  threads: ThreadInfo[];
  current: string;
  shut: boolean;
  onToggle: () => void;
  onOpen: (threadId: string) => void;
}) {
  return (
    <nav className={shut ? "threads shut" : "threads"}>
      <h2>
        <button
          className="shutter"
          onClick={onToggle}
          aria-expanded={!shut}
          title={shut ? "Expand your threads" : "Collapse your threads"}
        >
          {shut ? "‹" : "›"} <span className="edge">threads</span>
        </button>
      </h2>
      {threads.length === 0 ? (
        <p className="dim">Your threads are listed here once they have a reply.</p>
      ) : (
        <ul>
          {threads.map((each) => (
            <li key={each.threadId}>
              <button
                className={each.threadId === current ? "thread on" : "thread"}
                aria-current={each.threadId === current ? "page" : undefined}
                onClick={() => onOpen(each.threadId)}
                title={each.question}
              >
                <span className="question">
                  {each.question || `thread ${each.threadId.slice(0, 8)}`}
                </span>
                <time className="dim" dateTime={each.createdAt}>
                  {new Date(each.createdAt).toLocaleString(undefined, {
                    dateStyle: "medium",
                    timeStyle: "short",
                  })}
                </time>
              </button>
            </li>
          ))}
        </ul>
      )}
    </nav>
  );
}

/** One field per credential header a connected toolset declared.
 *
 * A header the server already holds is shown rather than hidden: a value
 * given here *wins* over the deployment's own, so a visitor with their own
 * account needs somewhere to say so, and someone wondering why a tool works
 * without a key needs to be able to see that one is already in force.
 */
function Keys({
  declared,
  values,
  onChange,
  onClose,
}: {
  declared: Declared[];
  values: Record<string, string>;
  onChange: (values: Record<string, string>) => void;
  onClose: () => void;
}) {
  return (
    <div className="panel">
      <p className="dim">
        Sent as headers with every question, and only ever to the toolset that
        asked for them. {KEPT[config.credentials]}
      </p>
      {declared.map((each) => (
        <label key={each.header}>
          <span>
            <code>{each.header}</code>
            <span className="dim">
              {" · "}
              {each.toolsets.join(", ")}
              {each.supplied ? " · the server has one" : ""}
            </span>
          </span>
          <input
            type="password"
            autoComplete="off"
            value={values[each.header] ?? ""}
            placeholder={each.supplied ? "using the server's" : "paste a key"}
            onChange={(changed) =>
              onChange({ ...values, [each.header]: changed.target.value })
            }
          />
        </label>
      ))}
      <button onClick={onClose}>done</button>
    </div>
  );
}

export function Chat() {
  // The reference client, not a parser of our own: `HttpAgent` POSTs a
  // `RunAgentInput`, runs the SSE through `verifyEvents`, and applies each
  // event to `messages` and `state`. If this server emitted anything the
  // protocol disallows, the run would fail here rather than render wrongly.
  // `?thread=` if the URL names one, so a reload comes back to the same
  // conversation rather than a fresh one — the thread lives in the
  // checkpointer, and the id is the only thing a client needs to keep.
  const [threadId, setThreadId] = useState(
    () =>
      new URLSearchParams(location.search).get("thread") || crypto.randomUUID(),
  );
  const agent = useMemo(
    () => new HttpAgent({ url: apiUrl("/runs"), threadId, fetch: apiFetch }),
    [threadId],
  );
  const log = useRef<HTMLDivElement>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [showing, setShowing] = useState(0);
  // Whether the turn selector is pinned to a past turn. A new turn steals focus
  // only while it is not — otherwise reading turn 1 is interrupted by turn 3.
  const pinned = useRef(false);
  const [opened, setOpened] = useState<{
    key: string;
    turn: number | null;
    value?: unknown;
    error?: string;
  } | null>(null);
  // Whether the state panel is open — and with it, whether the transcript
  // shows the wire underneath it: the receipts, and the text behind a view.
  //
  // One switch rather than two, because they are one question. The panel and
  // the receipts describe the same thing from two ends — what the tools
  // exchanged without the model reading it — and a reader who wants either
  // wants both. Closed, this is a chat; open, it is the wire. It starts
  // closed: the wire is a reference rather than the output.
  const [panel, setPanel] = useState(false);
  // Whether a `ui://` view is drawn where its tool answered. Off, which is the
  // start, the answer is still in the transcript as the folded result every
  // call gets, so nothing is lost — only the drawing. Pressing the button
  // draws every view in the thread; pressing again folds them back.
  const [views, setViews] = useState(false);
  const [linked, setLinked] = useState<Linked>(NOTHING);
  const [running, setRunning] = useState(false);
  // A run from another window holds this thread. Send is disabled until the
  // run ends and the thread is reloaded.
  const [elsewhere, setElsewhere] = useState(false);
  // Why the last message was refused, shown until the next one is sent.
  const [refused, setRefused] = useState<string | null>(null);
  // The message currently receiving tokens, or null. Bracketed by the stream's
  // own TEXT_MESSAGE_START/END rather than inferred from the transcript: "the
  // newest assistant message" is a different claim, and it is wrong twice —
  // before this turn has written anything it names the last turn's answer, and
  // a tool call with no preamble is an assistant message with no text.
  const [writing, setWriting] = useState<string | null>(null);
  const busy = useRef(false);
  const [question, setQuestion] = useState("");
  // The questions the last run stopped on. Mirrors `agent.pendingInterrupts`,
  // which the library fills from RUN_FINISHED — held in state so the page
  // re-renders when it changes.
  const [pending, setPending] = useState<Interrupt[]>([]);
  // Answers given so far, by interrupt id. A resume must answer every open
  // question at once, so they are collected until the last one arrives.
  const [answers, setAnswers] = useState<Record<string, Response>>({});
  // What this deployment is connected to. Fetched once: it describes the
  // deployment rather than the conversation, and neither changes underneath a
  // running client.
  const [connected, setConnected] = useState<Connected | null>(null);
  const [keys, setKeys] = useState<Record<string, string>>(loadCredentials);
  const [askingKeys, setAskingKeys] = useState(false);
  // The caller's threads, or null where the deployment does not list them.
  const [threads, setThreads] = useState<ThreadInfo[] | null>(null);
  const [threadsShut, setThreadsShut] = useState(false);

  // Rendered message elements, so a turn can be scrolled to by the question
  // that started it. Keyed by message id rather than index: ids are stable and
  // indices shift as a turn fills in beneath them.
  const nodes = useRef(new Map<string, HTMLElement>());

  // The newest question the log has been scrolled to.
  const scrolledTo = useRef<string | null>(null);
  // Empty space after the last message. A new question sits at the bottom
  // with nothing under it yet, so without this the log cannot scroll far
  // enough to put it at the top.
  const room = useRef<HTMLDivElement>(null);

  useEffect(() => {
    // Scroll once per question, putting it at the top so the answer is read
    // from its start. Following the stream would move the text under the
    // reader; they scroll down themselves if they want to watch it.
    const question = messages.filter((message) => message.role === "user").at(-1);
    const id = question ? String(question.id) : null;
    // Exactly enough room for the newest question to reach the top. It
    // shrinks as the answer grows into it, so the scroll height holds still.
    const node = id ? nodes.current.get(id) : undefined;
    if (room.current && log.current) {
      const below = node ? room.current.offsetTop - node.offsetTop : Infinity;
      const height = Math.max(0, log.current.clientHeight - 12 - below);
      room.current.style.height = `${height}px`;
    }
    if (id === scrolledTo.current) return;
    scrolledTo.current = id;
    // Not while a past turn is pinned: that would drag the reader off the
    // turn they went back to look at.
    if (id && !pinned.current) scrollToQuestion(id);
  }, [messages]);

  useEffect(() => {
    document.title = config.title;
    if (config.accent) {
      document.documentElement.style.setProperty("--accent", config.accent);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    readConnections()
      .then((found) => {
        if (!cancelled) setConnected(found);
      })
      // Not fatal, and deliberately not surfaced: this decorates the opening
      // screen and names the credential headers. A deployment needing none is
      // a working chat without it.
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  // After each run as well as on load: a thread is listed from its first
  // message, so the one just started appears once its run ends.
  useEffect(() => {
    if (running) return;
    let cancelled = false;
    readThreads()
      .then((found) => {
        if (!cancelled) setThreads(found);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [running]);

  // Put the thread in the URL, so reloading the page restores it. Replace
  // rather than push: this is not a navigation, and a back button that stepped
  // through thread ids would be nonsense.
  useEffect(() => {
    const url = new URL(location.href);
    if (url.searchParams.get("thread") === threadId) return;
    url.searchParams.set("thread", threadId);
    history.replaceState(null, "", url);
  }, [threadId]);

  const declared = useMemo(
    () => (connected ? declaredCredentials(connected.toolsets) : []),
    [connected],
  );

  // The turn each pair of thumbs is about, by the id of the answer it sits
  // under: a turn's last assistant message. A turn still running has no
  // last answer yet, and a turn with no run id has nothing to rate.
  const rated = useMemo(() => {
    const byMessage = new Map<string, Turn>();
    if (!config.feedback) return byMessage;
    turns.forEach((turn, index) => {
      if (!turn.runId || (running && index === turns.length - 1)) return;
      const end = turns[index + 1]?.from ?? messages.length;
      for (let at = end - 1; at >= turn.from; at--) {
        if (messages[at]?.role === "assistant") {
          byMessage.set(String(messages[at].id), turn);
          break;
        }
      }
    });
    return byMessage;
  }, [turns, messages, running]);
  const missing = outstanding(declared, keys);

  // One set of credential headers for the runs and for the views' own tool
  // calls, so a view's call goes out with exactly what a run would have.
  const credentialHeaders = useMemo(
    () => headersFor(declared, keys),
    [declared, keys],
  );
  // Assigned wholesale rather than merged: a header cleared here has to leave
  // the agent too, and `headersFor` has already dropped anything no toolset
  // declared — which the API would drop anyway, and for better reasons.
  useEffect(() => {
    agent.headers = credentialHeaders;
  }, [agent, credentialHeaders]);

  /** Rebuild the conversation from the thread id alone.
   *
   * Two routes, because the stream has no turn boundary a reloaded client
   * could have seen: `/threads/{id}` is the transcript **and its activities**,
   * `/threads/{id}/turns` is what state held at the end of each turn. They are
   * joined on the question — turn *n* starts at the *n*th user message.
   *
   * The activities come back as messages, which is what an activity is in
   * AG-UI, so `origins` folds them into the same `key -> origin` map the live
   * client builds and the cross-highlighting works with no special case. Each
   * turn is bounded by the next one's start: unbounded, turn 1 would claim
   * every later turn's publications too.
   *
   * Nothing is applied once `stale()` is true, or with `onlyIfNew` when the
   * thread has no messages this page lacks. Returns whether a run holds the
   * thread.
   */
  async function load(
    stale: () => boolean,
    onlyIfNew = false,
  ): Promise<boolean> {
    const thread = await readThread(threadId).catch(() => null);
    if (stale() || !thread || thread.messages.length === 0) return false;
    const known = new Set(agent.messages.map((message) => message.id));
    if (onlyIfNew && thread.messages.every((message) => known.has(message.id))) {
      return Boolean(thread.running);
    }
    const past = await readTurns(threadId).catch(() => null);
    if (stale()) return false;

    const all = thread.messages as unknown as Message[];
    const starts = thread.messages
      .map((message, index) => ({ message, index }))
      .filter(({ message }) => message.role === "user");
    const restored: Turn[] = starts.map(({ message, index }, n) => ({
      n: n + 1,
      question: message.content || "",
      questionId: message.id,
      from: index,
      state: (past?.history[n]?.state ?? {}) as Snapshot,
      published: origins(
        all.slice(0, starts[n + 1]?.index ?? all.length),
        index,
      ),
      runId: past?.history[n]?.runId ?? null,
    }));

    agent.setMessages(all);
    // A thread reloaded mid-question is still waiting for the answer, and
    // the library refuses to start a run that does not give one.
    agent.pendingInterrupts = thread.interrupts ?? [];
    setPending([...agent.pendingInterrupts]);
    setMessages([...agent.messages]);
    setTurns(restored);
    setShowing(Math.max(restored.length - 1, 0));
    return Boolean(thread.running);
  }

  useEffect(() => {
    let cancelled = false;
    void load(() => cancelled).then((held) => {
      if (!cancelled && held) setElsewhere(true);
    });
    return () => {
      cancelled = true;
    };
  }, [agent, threadId]);

  /** While `elsewhere`, wait on `/threads/{id}/idle` until it answers
   * `false`, then reload the thread and clear `elsewhere`. */
  useEffect(() => {
    if (!elsewhere) return;
    let cancelled = false;
    (async () => {
      while (!cancelled) {
        const still = await waitForIdle(threadId).catch(async () => {
          // On a failed request, wait 5 s before asking again.
          await new Promise((settle) => setTimeout(settle, 5000));
          return true;
        });
        if (!still) break;
      }
      if (cancelled) return;
      await load(() => cancelled);
      if (!cancelled) setElsewhere(false);
    })();
    return () => {
      cancelled = true;
    };
  }, [elsewhere, agent, threadId]);

  /** When the tab becomes visible and is not running a turn, reload the
   * thread if it has new messages, and set `elsewhere` if a run holds it. */
  useEffect(() => {
    function returned() {
      if (document.visibilityState !== "visible" || busy.current) return;
      void load(() => busy.current, true).then((held) => {
        if (held) setElsewhere(true);
      });
    }
    document.addEventListener("visibilitychange", returned);
    return () => document.removeEventListener("visibilitychange", returned);
  }, [agent, threadId]);

  /** Start a new conversation, by abandoning this thread rather than by
   * deleting it.
   *
   * Nothing is removed server-side: there is no route that drops a
   * checkpointer record, and the old thread stays reachable by its own
   * `?thread=` URL. What a new id buys is a new *session state* — that is per
   * thread, so a stale value a tool published cannot follow you across.
   *
   * Everything the turn machinery holds is reset with it. `agent` is memoised
   * on the id, so a new id is a new `HttpAgent` with an empty transcript; what
   * would otherwise survive is this component's own state, and a leftover turn
   * list would index into messages that no longer exist. The open questions go
   * with it: they belong to a run in the thread being left behind.
   */
  function clearSession() {
    openThread(crypto.randomUUID());
  }

  /** Show another thread, which the restore effect then loads by its id. */
  function openThread(id: string) {
    setThreadId(id);
    setMessages([]);
    setTurns([]);
    setShowing(0);
    setOpened(null);
    setLinked(NOTHING);
    setWriting(null);
    setPending([]);
    setAnswers({});
    setElsewhere(false);
    pinned.current = false;
  }

  /** Put the question that started a turn at the top of the log.
   *
   * `scrollTo` on the log rather than `scrollIntoView` on the message, which
   * scrolls every scrollable ancestor as well — including, at narrow widths,
   * the page itself.
   */
  function scrollToQuestion(questionId: string) {
    const node = nodes.current.get(questionId);
    if (!node || !log.current) return;
    // `offsetTop` counts from inside the log's padding, so a bare scroll puts
    // the question flush against the edge. The browser clamps at 0.
    log.current.scrollTo({ top: node.offsetTop - 12, behavior: "smooth" });
  }

  /** Fold this turn's `state.published` activities into `key -> origin`. */
  function origins(
    all: readonly Message[],
    from: number,
  ): Record<string, Origin> {
    const found: Record<string, Origin> = {};
    for (const message of all.slice(from)) {
      const content = (message as any).content;
      if (
        (message as any).role !== "activity" ||
        (message as any).activityType !== "state.published"
      ) {
        continue;
      }
      for (const key of Object.values<string>(content?.published ?? {})) {
        found[key] = { toolCallId: content.toolCallId, tool: content.tool };
      }
    }
    return found;
  }

  /** Run one turn. Called by the form, and by a view over `ui/message`.
   *
   * A ref rather than the `running` state for the guard: a view's button is
   * driven from a listener mounted once, so it closes over the first render's
   * value of anything held in state and would happily start a second turn on
   * top of the first.
   */
  async function run(text: string) {
    // Not while a question is open: the server refuses the message, so the
    // question is answered or skipped first.
    if (!text || busy.current || agent.pendingInterrupts.length > 0) return;
    busy.current = true;
    setRunning(true);
    setRefused(null);

    const from = agent.messages.length;
    const questionId = crypto.randomUUID();
    agent.addMessage({ id: questionId, role: "user", content: text });
    setMessages([...agent.messages]);
    setTurns((held) => {
      const started: Turn = {
        n: held.length + 1,
        question: text,
        questionId,
        from,
        // Carried forward: state is cumulative, so a turn starts holding
        // everything the last one ended with.
        state: held[held.length - 1]?.state ?? {},
        published: {},
        runId: null,
      };
      if (!pinned.current) setShowing(held.length);
      return [...held, started];
    });

    const refusal = await drive();
    if (refusal) {
      // Refused: another run holds the thread, or the message is too long.
      // Remove the question from the transcript and put it back in the input
      // unsent.
      agent.setMessages(agent.messages.slice(0, from));
      setMessages([...agent.messages]);
      setTurns((held) => {
        const kept = held.slice(0, -1);
        setShowing(Math.max(kept.length - 1, 0));
        return kept;
      });
      setQuestion(text);
      if (refusal === "busy") setElsewhere(true);
    }
  }

  /** One answer to an open question; the resume goes once all are in. */
  async function respond(interruptId: string, response: Response) {
    if (busy.current) return;
    const given = { ...answers, [interruptId]: response };
    setAnswers(given);
    const open = agent.pendingInterrupts;
    if (!open.every((each) => given[each.id])) return;
    busy.current = true;
    setRunning(true);
    // The answers carry on the turn that asked: no new question, no new turn.
    if ((await drive(buildResumeArray(open, given))) === "busy") setElsewhere(true);
  }

  /** Run the agent — for a question, or with `resume` for the answers.
   *
   * Returns `"busy"` if the server answered `409 run_in_progress`, and
   * `"too_long"` if it answered `413 message_too_long`; otherwise `false`.
   * No error message is added to the transcript in either case.
   */
  async function drive(
    resume?: ResumeEntry[],
  ): Promise<"busy" | "too_long" | false> {
    const patch = (change: (turn: Turn) => Turn) =>
      setTurns((held) =>
        held.map((turn, index) =>
          index === held.length - 1 ? change(turn) : turn,
        ),
      );

    const failed = (reason: string = RUN_FAILED) => {
      agent.addMessage({
        id: crypto.randomUUID(),
        role: "assistant",
        content: reason,
      });
      setMessages([...agent.messages]);
    };
    // `RUN_ERROR` does not reject `runAgent`: the run ends as if it finished.
    // Its message is the reason to show.
    let errored = null as string | null;

    try {
      // One subscriber, called after each event is applied. Rendering from
      // `messages` rather than from the events is the point of the library:
      // an activity *is* a message, so it already sits where it belongs.
      await agent.runAgent(resume ? { resume } : undefined, {
        onEvent: ({ messages }) => {
          setMessages([...messages]);
          patch((turn) => ({
            ...turn,
            published: origins(messages, turn.from),
          }));
        },
        // Where the caret goes. The protocol brackets one assistant message's
        // text with these two, which is exactly what the caret claims.
        onTextMessageStartEvent: ({ event }) => setWriting(event.messageId),
        onTextMessageEndEvent: () => setWriting(null),
        // A resume is a new run on the same turn, so the turn ends up naming
        // the run that finished it, as the server's turns route does.
        onRunStartedEvent: ({ event }) =>
          patch((turn) => ({ ...turn, runId: event.runId })),
        onRunErrorEvent: ({ event }) => {
          errored = event.message || RUN_FAILED;
        },
        // Session state arrives on AG-UI's standard `state` channel as
        // patches, every one of them under `toolState`. Each entry carries
        // `{tool, bytes, seq, inputs}`; see the README.
        //
        // Applied rather than merged: the operations say what changed,
        // including a key leaving, which a merge could not express. The one
        // that opens a run replaces the namespace whole — that is the
        // resynchronisation point, and it carries the thread's state, not just
        // this turn's writes.
        onStateDeltaEvent: ({ event }) => {
          patch((turn) => ({
            ...turn,
            state: applyDelta(turn.state, event.delta as Operation[]),
          }));
        },
      });
      if (errored !== null) failed(errored);
      return false;
    } catch (error) {
      if (refusedAsBusy(error)) return "busy";
      const tooLong = refusedAsTooLong(error);
      if (tooLong) {
        setRefused(tooLong);
        return "too_long";
      }
      console.error(error);
      failed();
      return false;
    } finally {
      busy.current = false;
      setRunning(false);
      // Filled from RUN_FINISHED, and left as it was by a run that failed —
      // so a refused answer can be given again.
      setAnswers({});
      setPending([...agent.pendingInterrupts]);
      // A run that fails between START and END never sends the END, which
      // would otherwise leave the caret blinking on a message nothing is
      // writing to.
      setWriting(null);
    }
  }

  function ask(submitted: React.FormEvent) {
    submitted.preventDefault();
    const text = question.trim();
    setQuestion("");
    void run(text);
  }

  const turn: Turn | undefined = turns[showing];
  const latest = showing === turns.length - 1;

  /** Fetch a key's value *as of the turn being shown*, not as of now.
   *
   * Passing the turn is the whole difference: a key a later turn overwrote
   * reads back as the later value without it, which is the wrong answer to
   * "what did this turn run on".
   */
  async function open(key: string) {
    const at = turn?.n;
    try {
      const got = await readState(agent.threadId, key, at);
      setOpened({ key, turn: got.turn, value: got.value });
    } catch (error) {
      // A turn the checkpointer has pruned answers 410 with a sentence saying
      // so. Showing it beats a blank panel: "gone" and "never existed" are
      // different facts and the API has already told them apart.
      setOpened({
        key,
        turn: at ?? null,
        error: (error as Error).message,
      });
    }
  }

  /** Light a key, and with it the call and every activity about that call.
   *
   * The same set `litByCall` lights, deliberately: one relationship should
   * light identically whichever end of it is hovered, or the pair reads as two
   * coincidences rather than one link.
   */
  function litByKey(key: string) {
    const origin = turn?.published[key];
    setLinked(
      origin
        ? {
            keys: [key],
            calls: [origin.toolCallId],
            activities: activitiesOf(messages, origin.toolCallId),
          }
        : { ...NOTHING, keys: [key] },
    );
  }

  /** Light a call, and with it every key it wrote and every activity about it.
   *
   * Every activity, not only the ones announcing a key: a call's `mcp.view`
   * is the row hardest to attribute by eye, since several tools in a turn
   * each produce one and the rows are identical but for the URI.
   */
  function litByCall(toolCallId: string) {
    const wrote = Object.entries(turn?.published ?? {}).filter(
      ([, origin]) => origin.toolCallId === toolCallId,
    );
    setLinked({
      keys: wrote.map(([key]) => key),
      calls: [toolCallId],
      activities: activitiesOf(messages, toolCallId),
    });
  }

  /** Light a call and everything about it, from an activity of any shape.
   *
   * Whatever the activity is, not only `state.published`: the question a
   * reader has in front of a view or a consumed receipt is which call it
   * belongs to, and the `toolCallId` answering it is on all three. `keys`
   * stays empty for the two that publish nothing.
   */
  function litByActivity(content: any) {
    if (!content?.toolCallId) return;
    setLinked({
      keys: Object.values<string>(content.published ?? {}),
      calls: [content.toolCallId],
      activities: activitiesOf(messages, content.toolCallId),
    });
  }

  const entries = Object.entries(turn?.state ?? {}).sort(
    ([leftKey, left], [rightKey, right]) =>
      (left.seq ?? 0) - (right.seq ?? 0) || leftKey.localeCompare(rightKey),
  );
  // What the model actually wrote, recovered from the calls the transcript
  // holds. Nothing on the wire carries it; see `producedArguments`.
  const wroteFor = useMemo(() => producedArguments(messages), [messages]);
  // A call with no result yet is a call still running: the stream has no
  // "tool started" event, so the absence of its result is the only signal.
  //
  // Read from the newest turn rather than from the whole transcript, and the
  // newest rather than the *shown* one. A run that failed between a call and
  // its result leaves that call unsettled for good, and across the transcript
  // it would then show as running in every later run; scoped to the turn in
  // flight it is only ever a call this run made.
  const turnStart = turns[turns.length - 1]?.from ?? 0;
  const inFlight = useMemo(() => {
    if (!running) return new Set<string>();
    const thisTurn = messages.slice(turnStart);
    const settled = new Set(
      thisTurn
        .filter((message) => message.role === "tool")
        .map((message) => (message as any).toolCallId),
    );
    return new Set<string>(
      thisTurn.flatMap((message) =>
        ((message as any).toolCalls ?? [])
          .filter((call: any) => !settled.has(call.id))
          .map((call: any) => String(call.id)),
      ),
    );
  }, [messages, turnStart, running]);
  // The `interrupt` calls in the transcript, whose results are their answers.
  const asked = useMemo(
    () =>
      new Set(
        messages.flatMap((message) =>
          ((message as any).toolCalls ?? [])
            .filter((call: any) => call.function.name === "interrupt")
            .map((call: any) => String(call.id)),
        ),
      ),
    [messages],
  );

  // A tool's question sits under the call that asked it. The interrupt names
  // the tool, not the call, so the call is the one of that tool with no result
  // yet. One the transcript has no such call for is drawn after the messages.
  const unplaced = pending.filter(
    (open) => !asked.has(String(open.toolCallId ?? "")),
  );
  const placed = new Map<string, Interrupt>();
  for (const message of messages) {
    for (const call of (message as any).toolCalls ?? []) {
      const done = messages.some(
        (each) => each.role === "tool" && (each as any).toolCallId === call.id,
      );
      const index = unplaced.findIndex(
        (open) => (open.metadata as any)?.tool === call.function.name,
      );
      if (call.function.name !== "interrupt" && !done && index >= 0) {
        placed.set(String(call.id), unplaced.splice(index, 1)[0]);
      }
    }
  }

  // Only the thread's last answer offers its follow-ups. Once anything else
  // has been asked they answer a conversation that has moved on, and pressing
  // one would ask about an answer that is no longer the one on screen.
  const offered = useMemo(() => {
    for (let index = messages.length - 1; index >= 0; index--) {
      const message = messages[index] as any;
      if (message.role === "user") return null;
      if (
        message.role === "activity" &&
        message.activityType === "answer.follow_ups"
      )
        return String(message.id);
    }
    return null;
  }, [messages]);

  const page = (
    <main
      className={
        [opened ? "opened" : "", panel ? "" : "shut"]
          .filter(Boolean)
          .join(" ") || undefined
      }
    >
      <div className="chat">
        <header>
          <span className="name">
            <b>{config.title}</b>
            {config.tagline ? (
              <span className="dim"> · {config.tagline}</span>
            ) : null}
          </span>
          {/* Beside the name rather than among the buttons: it is what this
              page *is* right now, not something to press. It keeps its own
              element so a long title ellipsises without taking the id with
              it. */}
          <span className="dim thread">· thread {agent.threadId.slice(0, 8)}</span>
          {/* The right end of the row is for things to press, and nothing
              else. */}
          <span className="legend">
            {declared.length > 0 ? (
              <button
                className="link"
                onClick={() => setAskingKeys(!askingKeys)}
                title="credential headers the connected toolsets declared"
              >
                keys{missing.length > 0 ? ` · ${missing.length} needed` : ""}
              </button>
            ) : null}
            <button
              className="toggle"
              onClick={() => setViews(!views)}
              aria-pressed={!views}
              title={
                views
                  ? "Stop drawing views — each tool's result stays in the transcript, folded"
                  : "Draw views where their tools answered"
              }
            >
              {views ? "hide views" : "show views"}
            </button>
            <button
              className="toggle iconed"
              // Nothing is deleted — see `clearSession`. A run in flight is
              // still writing to the thread it started in, so wait for it.
              disabled={running}
              onClick={clearSession}
              title="Start a new chat — this one keeps its own URL, and its session state stays with it"
            >
              <svg viewBox="0 0 16 16" aria-hidden="true">
                <path d="M8 3H3.5v9.5H13V8M12.5 2.5l1 1L9 8l-1.5.5L8 7z" />
              </svg>
              New chat
            </button>
            {/* A link, not a button: signing out is a navigation to whatever
                ends the session, and the page goes with it. The keys a visitor
                typed go first, or the next person at the keyboard gets them. */}
            {config.logout_url ? (
              <a
                className="toggle iconed signout"
                href={config.logout_url}
                onClick={forgetCredentials}
                title="Sign out, and forget the keys typed into this page"
              >
                <svg viewBox="0 0 16 16" aria-hidden="true">
                  <path d="M6 2.5H3.5v11H6M10 5l3 3-3 3M13 8H6" />
                </svg>
                sign out
              </a>
            ) : null}
          </span>
        </header>

        {askingKeys ? (
          <Keys
            declared={declared}
            values={keys}
            onChange={(next) => {
              setKeys(next);
              saveCredentials(next);
            }}
            onClose={() => setAskingKeys(false)}
          />
        ) : null}

        <div className="log" ref={log}>
          {messages.map((message) =>
            message.role === "user" || message.role === "assistant" ? (
              <div
                key={message.id}
                className={`said ${message.role}`}
                ref={(node) => {
                  const id = String(message.id);
                  if (node) nodes.current.set(id, node);
                  else nodes.current.delete(id);
                }}
              >
                {/* Models answer in markdown whether or not you asked, and a
                    half-written stream is half-written markdown — an unclosed
                    ** or a table with one row. react-markdown re-parses each
                    delta, so it degrades to plain text rather than showing
                    syntax, and renders no raw HTML, which matters when the
                    text came from a model.

                    GFM because a model asked to compare things answers with a
                    table, and tables are not CommonMark — without this the
                    pipes are the output. Strikethrough and bare URLs come with
                    it. */}
                <Markdown remarkPlugins={[remarkGfm]}>
                  {String(message.content ?? "")}
                </Markdown>
                {(message as any).toolCalls?.map((call: any) =>
                  call.function.name === "interrupt" ? (
                    <Question
                      key={call.id}
                      call={call}
                      open={pending.find((each) => each.toolCallId === call.id)}
                      given={
                        answers[
                          pending.find((each) => each.toolCallId === call.id)
                            ?.id ?? ""
                        ]
                      }
                      result={
                        messages.find(
                          (each) =>
                            each.role === "tool" &&
                            (each as any).toolCallId === call.id,
                        )?.content as string | undefined
                      }
                      onAnswer={(id, response) => void respond(id, response)}
                    />
                  ) : (
                    <Fragment key={call.id}>
                      {/* <details> rather than state: collapsing is what the
                          element is for, and the keyboard and screen-reader
                          behaviour comes with it. */}
                      <details
                        className={`tool ${linked.calls.includes(call.id) ? "lit" : ""}`}
                        onMouseEnter={() => litByCall(call.id)}
                        onMouseLeave={() => setLinked(NOTHING)}
                      >
                        <summary>
                          <code>{call.function.name}</code>
                        </summary>
                        <pre>{prettyArgs(call.function.arguments)}</pre>
                      </details>
                      {inFlight.has(String(call.id)) ? <Dots /> : null}
                      {placed.has(String(call.id)) ? (
                        <Asked
                          open={placed.get(String(call.id))!}
                          given={answers[placed.get(String(call.id))!.id]}
                          onAnswer={(id, response) => void respond(id, response)}
                        />
                      ) : null}
                    </Fragment>
                  ),
                )}
                {message.id === writing ? <i className="caret" /> : null}
                {rated.has(String(message.id)) ? (
                  <Feedback
                    key={rated.get(String(message.id))!.runId}
                    threadId={agent.threadId}
                    runId={rated.get(String(message.id))!.runId!}
                  />
                ) : null}
              </div>
            ) : message.role === "tool" &&
              // An answer is drawn inside its question, not again here.
              !asked.has(String((message as any).toolCallId)) ? (
              // What the tool answered, drawn where a view is drawn and on
              // the same terms — whether or not this tool happens to ship one.
              // A view is a nicer reading of the result, not a more important
              // one, and a toolset that wrote a view for three of its tools
              // and not the fourth has not thereby said the fourth matters
              // less. Where there is a view, both are here: the drawing and
              // the thing it was drawn from.
              //
              // Folded until asked for. Every call draws one of these, so
              // opening them all would put the answer a screen further down
              // than the question that earned it — and the model's reply says
              // what the result was. This is where you go to check that reply
              // against the thing it is about. Capped and draggable once open;
              // see the stylesheet.
              <details
                key={message.id}
                className={`said shown-result ${
                  linked.calls.includes(String((message as any).toolCallId))
                    ? "lit"
                    : ""
                }`}
                onMouseEnter={() =>
                  litByCall(String((message as any).toolCallId))
                }
                onMouseLeave={() => setLinked(NOTHING)}
              >
                <summary>
                  <span className="dim">result</span>
                </summary>
                <pre>{prettyResult(String(message.content ?? ""))}</pre>
              </details>
            ) : message.role === "activity" ? (
              String(message.id) === offered &&
              Array.isArray((message as any).content?.questions) ? (
                <FollowUps
                  key={message.id}
                  questions={(message as any).content.questions.map(String)}
                  // Not while a run holds the thread, here or elsewhere, nor
                  // while a question is open: `run` would refuse it anyway.
                  disabled={running || elsewhere || pending.length > 0}
                  onAsk={(text) => void run(text)}
                />
              ) : (message as any).activityType === "run.notice" ? (
                // Said while the user waits, such as a model call being asked
                // again. The thread does not keep it, so the run's closing
                // snapshot takes it away; a failed run leaves it above the
                // error.
                <p key={message.id} className="notice" role="status">
                  {String((message as any).content?.display ?? "")}
                </p>
              ) : (message as any).content?.uri && views ? (
                // A view is the tool's answer, so it sits where an answer
                // sits: a sibling of the messages at the same level, with no
                // summary to open and no receipt wrapped around it. It keeps
                // the hover link all the same — a view is the activity
                // hardest to attribute by eye, since a turn with three tools
                // in it draws three of them.
                <div
                  key={message.id}
                  className={`said shown-view ${
                    linked.activities.includes(String(message.id)) ? "lit" : ""
                  }`}
                  onMouseEnter={() => litByActivity((message as any).content)}
                  onMouseLeave={() => setLinked(NOTHING)}
                >
                  <View
                    uri={(message as any).content.uri}
                    data={(message as any).content.data}
                    // A view's own `tools/call` carries what a run carries.
                    headers={credentialHeaders}
                    // `ui/message` starts the turn rather than filling the
                    // box: a host may send it, and a button
                    // that only types for you is a view that cannot act.
                    onMessage={run}
                  />
                </div>
              ) : panel ? (
                <details
                  key={message.id}
                  className={`activity ${
                    linked.activities.includes(String(message.id)) ? "lit" : ""
                  }`}
                  onMouseEnter={() => litByActivity((message as any).content)}
                  onMouseLeave={() => setLinked(NOTHING)}
                >
                  <summary>
                    <em>{(message as any).activityType}</em>
                    {(message as any).content?.tool ? (
                      <>
                        {" "}
                        <code>{(message as any).content.tool}</code>
                      </>
                    ) : null}
                  </summary>
                  <span>{shown((message as any).content)}</span>
                  <pre className="dim">
                    {JSON.stringify((message as any).content, null, 2)}
                  </pre>
                </details>
              ) : null
            ) : null,
          )}
          {unplaced.map((open) => (
              <Asked
                key={open.id}
                open={open}
                given={answers[open.id]}
                onAnswer={(id, response) => void respond(id, response)}
              />
          ))}
          {/* No call to wait on, so the model has the turn. Not while it
              writes: the caret already says text is arriving. */}
          {running && inFlight.size === 0 && writing === null ? (
            <Dots thinking />
          ) : null}
          {refused ? (
            <p className="elsewhere" role="status">
              {refused}
            </p>
          ) : null}
          {elsewhere ? (
            <p className="elsewhere" role="status">
              <Dots thinking />
              Answering in another window. This one will show it when it is
              done.
            </p>
          ) : null}
          {messages.length === 0 ? (
            <Opening
              connected={connected}
              missing={missing}
              onAsk={(text) => void run(text)}
              onKeys={() => setAskingKeys(true)}
            />
          ) : null}
          <div className="room" ref={room} aria-hidden="true" />
        </div>

        <form onSubmit={ask}>
          <input
            value={question}
            onChange={(changed) => setQuestion(changed.target.value)}
            placeholder={
              pending.length > 0
                ? "answer or skip the question above first"
                : "ask something"
            }
            disabled={pending.length > 0}
            autoFocus
          />
          {/* The spinner covers the label rather than sitting beside it: the
              button cannot be pressed while a turn runs, so the word is not
              telling anyone anything they can act on. The label stays in the
              markup all the same — hidden, holding the width (see the CSS).
              `busy` overrides the disabled dimming, since a half-faded spinner
              reads as broken rather than as working, and `aria-busy` with a
              label keeps the state announced: a hidden span leaves the button
              with no accessible name of its own. */}
          <button
            className={running ? "busy" : undefined}
            disabled={
              running || elsewhere || pending.length > 0 || !question.trim()
            }
            aria-busy={running}
            aria-label={running ? "answering" : undefined}
          >
            <span className="label">send</span>
            {running ? <i className="spinner" aria-hidden="true" /> : null}
          </button>
        </form>
      </div>

      <aside>
        {/* The heading is the collapse button: expanded, the two said the same
            words in the same column, and a title you can press is the shorter
            of the two ways to say it. */}
        <h2>
          <button
            className="shutter"
            onClick={() => setPanel(!panel)}
            aria-expanded={panel}
            title={panel ? "Collapse the state panel" : "Expand the state panel"}
          >
            {panel ? "›" : "‹"} <span className="edge">session state</span>
          </button>
        </h2>

        {/* Where every argument below came from, in the two colours the rows
            themselves use. Written in those colours rather than described in
            prose beside a swatch: the sample and the legend are then the same
            object, and a reader matching one to the other has nothing to
            carry across. Only drawn where there is something to read it
            against. */}
        {entries.length > 0 ? (
          <p className="origins">
            <code className="wrote">the model wrote it</code>
            <code className="sourced">← a tool produced it</code>
          </p>
        ) : null}

        {turns.length > 0 ? (
          <>
            {/* State is cumulative, so a turn is a position in it rather than
                a slice of it. Switching turns rewinds the panel to what the
                thread held then. */}
            <div className="turns">
              {turns.map((each, index) => (
                <button
                  key={each.n}
                  className={index === showing ? "turn on" : "turn"}
                  title={each.question}
                  onClick={() => {
                    setShowing(index);
                    pinned.current = index !== turns.length - 1;
                    setLinked(NOTHING);
                    scrollToQuestion(each.questionId);
                  }}
                >
                  {each.n}
                </button>
              ))}
            </div>
            <p className="asked dim">
              {turn?.question}
              {latest ? null : " · past turn"}
            </p>
          </>
        ) : (
          <p className="dim">
            What the tools exchanged without the model reading it. The stream
            carries this much per key and no payload; the value is a fetch away.
          </p>
        )}

        {entries.map(([key, entry]) => {
          const origin = turn?.published[key];
          return (
            <div
              key={key}
              className={`slot ${linked.keys.includes(key) ? "lit" : ""}`}
              onMouseEnter={() => litByKey(key)}
              onMouseLeave={() => setLinked(NOTHING)}
            >
              <div className="card">
                <button
                  className="key"
                  title={`GET /threads/…/state/${key}?turn=${turn?.n}`}
                  onClick={() => void open(key)}
                >
                  <code>
                    <Key value={key} />
                  </code>
                </button>
                {/* Under the key rather than beside it: the key is what the
                    row is, and these are facts about it. The tool is not among
                    them — a key is `<toolset>/<tool>/<field>`, so naming it
                    here would print it twice. */}
                <div className="chips">
                  {origin ? <b className="chip fresh">new</b> : null}
                  {entry.bytes === undefined ? null : (
                    <span className="chip">{bytes(entry.bytes)}</span>
                  )}
                  {entry.turnsWritten ? (
                    // Only ever shown when more than one turn wrote the key,
                    // because the server omits the field otherwise. The panel
                    // shows the *current* value, so this is the one thing here
                    // saying an earlier turn holds another.
                    <b className="chip again">
                      {entry.turnsWritten} turns
                    </b>
                  ) : null}
                </div>
                {producedBy(entry).length > 0 ? (
                  <>
                    <p className="inputs-label">
                      inputs to <code>{entry.tool}</code>
                    </p>
                    <ul className="inputs">
                      {producedBy(entry).map(([parameter, from]) => (
                        <li key={parameter}>
                          <code className="param">{parameter}</code>
                          <span className="rel">
                            {from === "model" ? " = " : " ← "}
                          </span>
                          {from === "model" ? (
                            <Wrote value={wroteFor[key]?.[parameter]} />
                          ) : (
                            <button
                              className="from"
                              title={`from ${from} — click to open it`}
                              onMouseEnter={() => litByKey(from)}
                              onClick={() => void open(from)}
                            >
                              <Key value={from} />
                            </button>
                          )}
                        </li>
                      ))}
                    </ul>
                  </>
                ) : null}
              </div>
            </div>
          );
        })}

        {turns.length > 0 && entries.length === 0 ? (
          <p className="dim">nothing published yet</p>
        ) : null}
      </aside>

      {opened ? (
        <section className="value">
          <header>
            <code>{opened.key}</code>
            <button className="fold" onClick={() => setOpened(null)}>
              ✕
            </button>
          </header>
          <p className="dim">
            <b>
              GET /threads/…/state/{opened.key}
              {opened.turn === null ? "" : `?turn=${opened.turn}`}
            </b>
            <br />
            {/* Which turn this is, said plainly: several of these panels
                over a conversation are otherwise indistinguishable, and
                the value genuinely differs between turns. */}
            {opened.turn === null
              ? "as state stands now"
              : `as it stood at the end of turn ${opened.turn}`}
          </p>
          {opened.error ? (
            <p className="error">{opened.error}</p>
          ) : (
            <pre>{JSON.stringify(opened.value, null, 2)}</pre>
          )}
        </section>
      ) : null}
    </main>
  );

  return (
    <div className="frame">
      {page}
      {threads !== null ? (
        <Threads
          threads={threads}
          current={threadId}
          shut={threadsShut}
          onToggle={() => setThreadsShut(!threadsShut)}
          onOpen={(id) => {
            if (id !== threadId && !running) openThread(id);
          }}
        />
      ) : null}
    </div>
  );
}

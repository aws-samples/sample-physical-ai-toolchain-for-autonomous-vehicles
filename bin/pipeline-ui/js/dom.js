// The page's base: DOM building (data goes in as textContent and attributes), masks, formats and status marks. It
// imports no other module.

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";   // createElementNS makes the SVG marks (index.html holds no URL)
// --- Parts --------------------------------------------------------------------------------------------------------
// A desktop app's relay (bin/desktop_app.py APP_URL=, PAGES): loopback only, at / or CDS's /v1/docs. It accepts both
// Host forms, so a UI on localhost links localhost.
const LOOPBACK_APP = /^http:\/\/(127\.0\.0\.1|localhost):\d{4,5}\/(v1\/docs)?$/;
function safeHref(v) {
  // Only this UI's pages, https (the AWS console) and a desktop app's relay
  const s = String(v);
  return s.startsWith("#") || s.startsWith("/api/") || s.startsWith("https://") || LOOPBACK_APP.test(s) ? s : "#/";
}

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "href" || k === "src") el.setAttribute(k, safeHref(v));
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false || kid === "") continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

function svg(tag, attrs, ...kids) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, String(v));
  for (const kid of kids.flat()) el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  return el;
}

const enc = encodeURIComponent;
const keep = (nodes) => nodes.flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false && x !== "");
// Text masks the account ID of an ARN or bucket (pai-auto-<purpose>-<account>-<region>-an) to its last 4 digits, as
// /api/config does. Link targets and copied text keep the full value.
const ARN_ACCT = /\b(arn:aws[a-z-]*:[a-z0-9-]*:[a-z0-9-]*:)\d{8}(\d{4})(?=:)/g;
const BUCKET_ACCT = /(-)\d{8}(\d{4})(?=-[a-z]{2}(?:-gov)?-[a-z]+-\d)/g;
const mask = (s) => String(s ?? "").replace(ARN_ACCT, "$1••••••••$2").replace(BUCKET_ACCT, "$1••••••••$2");
// Error text also masks a bare 12-digit account ID. The hyphen before a UUID's last 12 digits keeps them out.
const ACCT_BARE = /(^|[^\w-])\d{8}(\d{4})(?![\w-])/g;
const maskErr = (s) => mask(s).replace(ACCT_BARE, "$1••••••••$2");
const link = (href, text, cls) => h("a", {href, text, class: cls});
const code = (text) => h("code", {text});
// Wraps after a slash but not after "://" (no line ends in s3://), and after an image's "@" so its digest fits
const pathCode = (text) => h("code", {class: "path"}, String(text).split(/(?<=\/)(?<!:\/\/)(?!\/)|(?<=@)/)
  .map((p) => h("span", {class: "seg", text: p})));
// What the operator types shows as code. All but a setting (it has spaces) stay on one line.
const PATH_RE = /(^|[\s(])((?:[\w.<>-]+\/)+(?:[\w<>-]+\.\w+)?)(?=$|[\s),.;:])/g;
const LITERAL_RE = new RegExp("(^|[\\s(])(\\[[\\w.-]+\\] [\\w-]+ = [\\w\"-]+(?:\\.[\\w\"-]+)*|-c \\w+=[\\w-]+|--[a-z][\\w-]*|" +
  "[A-Z][A-Z0-9]*_[A-Z0-9_]*[A-Z0-9](?:=[\\w-]+)?|[A-Z][A-Z0-9]+=[\\w-]+)(?=$|[\\s),.;:])", "g");
// The name is /api/config's cli (api.js loadConfig)
let CLI_RE = null;
let CLI_WORD = "";   // cap keeps a text that starts with a command lower case
function setCli(name) {
  const n = String(name).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  CLI_RE = new RegExp(`(^|[\\s(])(${n}(?: [a-z][\\w-]*){1,2}(?: --[a-z][\\w-]*)*)(?=$|[\\s),.;:])`, "g");
  CLI_WORD = String(name);
}
// Breaks only between "[table]" and "key = value": a setting is wider than some boxes
const settingCode = (lit) => {
  const m = /^(\[[^\]]+\])\s+(.+)$/.exec(String(lit));
  return m ? h("code", {}, h("span", {class: "nowrap", text: m[1]}), " ", h("span", {class: "nowrap", text: m[2]}))
    : h("code", {text: lit});
};
function prose(text) {
  const s = String(text || ""), out = [];
  // A `…` span is code as it is, without its backticks
  const ticks = [...s.matchAll(/`([^`\n]+)`/g)].map((m) => [m.index, m[0], m[1], m[1].length <= 32]);
  const hits = [...ticks, ...[...(CLI_RE ? s.matchAll(CLI_RE) : []), ...s.matchAll(PATH_RE), ...s.matchAll(LITERAL_RE)]
    .map((m) => [m.index + m[1].length, m[2], m[2], true])].sort((a, b) => a[0] - b[0]);
  let at = 0;
  for (const [start, span, lit, whole] of hits) {
    if (start < at) continue;   // an overlap (such as capitals in a path): the first match wins
    // A pai.toml setting may break between its table and its key in a narrow box (the others are one word)
    out.push(s.slice(at, start), lit.startsWith("[") ? settingCode(lit) : h("code", {class: whole ? "nowrap" : null, text: lit}));
    at = start + span.length;
  }
  out.push(s.slice(at));
  return out.filter((x) => x !== "");
}
// A sentence's flags (--scene-map) as prose shows them, code that does not wrap, so that a narrow line never breaks one
// at its hyphen; the rest as it is (a long path in it may wrap)
const FLAG_RE = /(^|[\s(])(--[a-z][\w-]*)(?=$|[\s),.;:])/g;
function flagWords(text) {
  const s = String(text ?? ""), out = [];
  let at = 0;
  for (const m of s.matchAll(FLAG_RE)) {
    const start = m.index + m[1].length;
    out.push(s.slice(at, start), h("code", {class: "nowrap", text: m[2]}));
    at = start + m[2].length;
  }
  out.push(s.slice(at));
  return out.filter((x) => x !== "");
}
// The mark of a link that opens a new tab (the external icon, drawn as the console's: a box and an arrow out of it,
// and a phrase for screen readers) tells it apart from a link in the page
const extMark = () => [h("span", {class: "ext-mark", "aria-hidden": "true"}, svg("svg", {viewBox: "0 0 16 16", width: 12, height: 12,
  focusable: "false"}, svg("path", {d: "M14 8.01v-6H8M14.02 2 8 8.01M6 2.01H2v12h12v-3.99"}))),
h("span", {class: "sr-only", text: " (opens in a new tab)"})];
const ext = (href, text, title) => h("a", {href, class: "btn quiet", target: "_blank", rel: "noopener noreferrer",
  title: title || "Opens the AWS console in a new tab"}, text, extMark());
const runHref = (b, dir, id) => `#/run/${b}/${enc(dir)}/${enc(id)}`;
// A stage's run folder as the layout names it (the prefix to type or copy): runs/stage=<dir>/
const runsDir = (d) => `runs/stage=${d}/`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
// The indefinite article (an improve-loop key, a nurec key)
const stageKey = (of) => `${/^[aeiou]/i.test(of) ? "an" : "a"} ${of} key`;
const WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
const countWord = (n) => WORDS[n] || String(n);
const cap = (s) => (s && !(CLI_WORD && s.startsWith(`${CLI_WORD} `)) ? s[0].toUpperCase() + s.slice(1) : s);

// Show a server text (a note, summary, plan or explanation) as a sentence: a capital letter first, a full stop last
function sentence(s) {
  s = String(s || "").trim();
  if (!s) return "";
  s = cap(s);
  return /[.!?…]$/.test(s) ? s : `${s}.`;
}
// A, B and C. When an item of a list of three or more holds " and " itself (Validation's closed and open loops), a
// comma goes before the last "and" too, so the items read apart (two items need none: A and B and C)
function listJoin(xs) {
  xs = xs.filter(Boolean);
  const serial = xs.length > 2 && xs.some((x) => String(x).includes(" and ")) ? "," : "";
  return xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")}${serial} and ${xs[xs.length - 1]}`;
}

const NBSP = String.fromCharCode(0xa0);   // a no-break space
// A time that the page can show: a record's time that does not parse (a hand-edited or cut run.json) reads as no time
// (a dash), so one bad record never stops the page (toISOString throws on an invalid date)
const okTime = (iso) => !!iso && !Number.isNaN(Date.parse(iso));
// Round down (12 h 49 min ago shows as 12 h ago): then it agrees with 12 h 49 min so far on the same page. A no-break
// space holds the number to its unit, as in dur
function ago(iso) {
  if (!okTime(iso)) return "";
  const s = Math.max(0, (Date.now() - Date.parse(iso)) / 1000);
  if (s < 45) return "just now";
  if (s < 120) return `1${NBSP}min ago`;
  if (s < 5400) return `${Math.floor(s / 60)}${NBSP}min ago`;
  if (s < 172800) return `${Math.floor(s / 3600)}${NBSP}h ago`;
  return `${Math.floor(s / 86400)}${NBSP}d ago`;
}
// For a running item, show how long it runs, not since when (the short form on the pipeline strip). It gives the same
// number as the tables (… so far). It does not use ago, because ago rounds down.
function forTime(iso) {
  if (!okTime(iso)) return "";
  const s = Math.max(0, (Date.now() - Date.parse(iso)) / 1000);
  return s < 45 ? "just started" : `for ${dur(s)}`;
}
// Times are in UTC (as in run.json and AWS). The local time goes into the title, in one form in every browser locale:
// day, month and year, then the 24-hour time (30 Oct 2026, 10:00 local)
const when = (iso) => (okTime(iso) ? `${new Date(iso).toISOString().slice(0, 16).replace("T", " ")} UTC` : "");
const LOCAL = {day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23"};
const local = (iso) => (okTime(iso) ? `${new Date(iso).toLocaleString("en-GB", LOCAL)} local` : "");
// The UTC time with the local time in brackets, its date only when it is another day than the UTC date:
// 2026-10-30 09:00 UTC (10:00 local)
const whenLocal = (iso) => {
  if (!okTime(iso)) return "";
  const d = new Date(iso);
  const same = d.getFullYear() === d.getUTCFullYear() && d.getMonth() === d.getUTCMonth() && d.getDate() === d.getUTCDate();
  const at = same ? d.toLocaleTimeString("en-GB", {hour: "2-digit", minute: "2-digit", hourCycle: "h23"}) : d.toLocaleString("en-GB", LOCAL);
  return `${when(iso)} (${at} local)`;
};
const dash = () => h("span", {class: "missing dash", text: "—"});
const none = (text) => h("span", {class: "missing", text});
const timeEl = (iso) => (okTime(iso) ? h("span", {title: whenLocal(iso), text: ago(iso)}) : dash());
const whenEl = (iso) => (okTime(iso) ? h("span", {title: local(iso), text: when(iso)}) : dash());
// A time column of a table (its heading says UTC): the date and time, with the age and the local time in the title.
// about is the source of an estimated time (a log, the run ID).
const utcCell = (iso, about) => (okTime(iso) ? h("span", {class: "nowrap", title: [when(iso), ago(iso), local(iso), about].filter(Boolean).join(", "),
  text: when(iso).replace(/ UTC$/, "")}) : dash());

function dur(s) {
  if (s === null || s === undefined || s === "" || Number.isNaN(Number(s))) return "";
  // Round the seconds once, before the split into minutes: 299.6 gives 5 min, a round after the split gives 4 min 60 s
  s = Math.round(Math.max(0, Number(s)));
  // From 48 hours, show days and hours. This is the limit of ago too: 171 h 3 min so far next to 7 d ago would use two
  // units for one span.
  // A no-break space holds each number to its unit: "30 min" never breaks between "30" and "min"
  const u = (n, unit) => `${n}${NBSP}${unit}`;
  if (s >= 172800) return `${u(Math.floor(s / 86400), "d")} ${u(Math.floor((s % 86400) / 3600), "h")}`;
  const hh = Math.floor(s / 3600), mm = Math.floor((s % 3600) / 60), ss = s % 60;
  return hh ? `${u(hh, "h")} ${u(mm, "min")}` : mm >= 10 || (mm && !ss) ? u(mm, "min")
    : mm ? `${u(mm, "min")} ${u(ss, "s")}` : u(ss, "s");
}
const between = (a, b) => (okTime(a) && okTime(b) ? dur((Date.parse(b) - Date.parse(a)) / 1000) : "");
const soFar = (a) => (okTime(a) ? `${dur((Date.now() - Date.parse(a)) / 1000)} so far` : "");

function size(n) {
  if (n === null || n === undefined) return "";
  const u = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(i ? 1 : 0)} ${u[i]}`;
}

// --- Marks (○ △ ×) and states: the marks of a check sheet. Colour alone never carries a state (shape and word) ------
// × is a job that did not complete; ⊘ one that completed with a negative verdict (a NO-GO, a check that did not pass,
// a rollout off its path): done, the result is no; (i) a count to look at in which nothing is broken
const MARKS = {
  ok: () => [svg("circle", {cx: 7, cy: 7, r: 5.25})],
  // A partly drawn ○ (270° clockwise from the top: at 14 px the gap still tells it apart from ○). Only on the pipeline
  // strip does CSS animate the upper arc. The faint lower arc does not move, so the mark stays during a redraw.
  running: () => [svg("path", {d: "M7 1.75A5.25 5.25 0 1 1 1.75 7", class: "base"}),
    svg("path", {d: "M7 1.75A5.25 5.25 0 1 1 1.75 7", class: "draw", pathLength: 100})],
  failed: () => [svg("path", {d: "M3.5 3.5L10.5 10.5M10.5 3.5L3.5 10.5"})],
  negative: () => [svg("circle", {cx: 7, cy: 7, r: 5.25}), svg("path", {d: "M3.29 10.71L10.71 3.29"})],
  info: () => [svg("circle", {cx: 7, cy: 7, r: 5.25}), svg("path", {d: "M7 6.4V10"}),
    svg("circle", {cx: 7, cy: 4.4, r: .8, class: "dot"})],
  caution: () => [svg("path", {d: "M7 2L12.2 11.5H1.8Z"})],
  idle: () => [svg("path", {d: "M4 7H10"})],
  // Moved (an upstream that went past its pin, with no release to compare): an arrow forward, nothing broken
  moved: () => [svg("path", {d: "M2.5 7H11.25M8.25 4L11.25 7L8.25 10"})],
  // Stopped (aborted or cancelled: a stop that someone chose, not a failure): a square, as on a stop button
  stopped: () => [svg("path", {d: "M3.75 3.75H10.25V10.25H3.75Z"})],
  // Draw the question mark with 1.5 px lines too: a font glyph looks like a small dot next to ○ × △
  unknown: () => [svg("path", {d: "M4.4 4.9a2.6 2.6 0 1 1 3.9 2.25c-.8.45-1.3 1-1.3 1.85v.6"}),
    svg("circle", {cx: 7, cy: 11.8, r: 1, class: "dot"})],
  inactive: () => [svg("circle", {cx: 7, cy: 7, r: 5.25, "stroke-dasharray": "2 2.1"})],
};
// The state of a stage or a row → the kind of mark (serious / warn / error get △, off / unavailable a dotted ring)
const KIND = {ok: "ok", running: "running", failed: "failed", negative: "negative", info: "info", look: "info",
  caution: "caution", serious: "caution", warn: "caution", error: "caution", idle: "idle", moved: "moved", stopped: "stopped",
  unknown: "unknown", off: "inactive", unavailable: "inactive", inactive: "inactive"};
const kindOf = (cls) => KIND[cls] || "unknown";

// The theme's marks (--marks: icons draws the status icons of Cloudscape's status indicator: a check, a cross or a
// dash in a ring and ! in a triangle; sheet draws the check sheet's ○ × △ –). Each keeps its own shape, so the state
// never rests on colour. Read once: a theme changes only with a new page
let MARK_SET = null;
const markSet = () => (MARK_SET ??= getComputedStyle(document.documentElement).getPropertyValue("--marks").trim() || "sheet");
const ring = () => svg("circle", {cx: 7, cy: 7, r: 5.75});
const ICONS = {
  ok: () => [ring(), svg("path", {d: "M4.4 7.3L6.2 9.1L9.7 5.2"})],
  failed: () => [ring(), svg("path", {d: "M5 5L9 9M9 5L5 9"})],
  // The slash meets the ring: a ring with a cross inside is failed, a ring cut through is done with a negative result
  negative: () => [ring(), svg("path", {d: "M2.93 11.07L11.07 2.93"})],
  info: () => [ring(), svg("path", {d: "M7 6.3V9.9"}), svg("circle", {cx: 7, cy: 4.3, r: .85, class: "dot"})],
  caution: () => [svg("path", {d: "M7 1.6L12.7 11.9H1.3Z"}), svg("path", {d: "M7 5.4V8.2"}),
    svg("circle", {cx: 7, cy: 10.1, r: .85, class: "dot"})],
  idle: () => [ring(), svg("path", {d: "M4.7 7H9.3"})],
  moved: () => [ring(), svg("path", {d: "M4.4 7H9.4M7.4 5L9.4 7L7.4 9"})],
  stopped: () => [ring(), svg("path", {d: "M5.1 5.1H8.9V8.9H5.1Z", class: "dot"})],
};
function mark(kind) {
  const k = MARKS[kind] ? kind : "unknown";
  const draw = (markSet() === "icons" && ICONS[k]) || MARKS[k];
  return svg("svg", {viewBox: "0 0 14 14", width: 14, height: 14, "aria-hidden": "true", focusable: "false", class: `mk mk-${k}`},
    draw());
}
// A mark always comes with its word (never a mark alone)
function status(cls, label, opts) {
  const k = kindOf(cls);
  return h("span", {class: `status is-${k}${opts && opts.lg ? " lg" : ""}`}, mark(k), h("span", {class: "word", text: label}));
}

const STEP_LABEL = {ok: "Succeeded", running: "Running", failed: "Failed", negative: "Did not pass",
  caution: "Needs a look", idle: "No runs yet", stopped: "Stopped", unknown: "Unknown", off: "Off",
  unavailable: "Not deployed", error: "Error"};
// Aborted and Cancelled are stopped (Cloudscape's stopped status type): a stop that someone chose (pai runs cancel, the
// console), so it is not called a failure and needs no action
const STATUS = {
  SUCCEEDED: ["ok", "Succeeded"], PASS: ["ok", "Passed"], RUNNING: ["running", "Running"],
  SUBMITTED: ["running", "Submitted"], PENDING: ["running", "Pending"], RUNNABLE: ["running", "Waiting for capacity"],
  STARTING: ["running", "Starting"], PENDING_REDRIVE: ["running", "Pending redrive"], FAILED: ["failed", "Failed"],
  FAIL: ["negative", "Quarantined"], TIMED_OUT: ["failed", "Timed out"], ABORTED: ["stopped", "Aborted"],
  NO_RUN_JSON: ["caution", "Ended without its run record"], NO_RESULT: ["caution", "Ended without a result"],
  // Allocated: a launch or a pipeline reserved the run ID and no compute has it yet, so it is not running (a dash)
  ALLOCATED: ["idle", "Allocated"], INTERRUPTED: ["running", "Interrupted"], CANCELLED: ["stopped", "Cancelled"],
  LOST: ["caution", "Lost"], UNKNOWN: ["unknown", "No status yet"],
};
function statusPill(st, lg) {
  const [cls, label] = STATUS[String(st || "UNKNOWN").toUpperCase()] || ["unknown", String(st)];
  return status(cls, label, {lg});
}
const stateOf = (st) => (STATUS[String(st || "").toUpperCase()] || ["unknown"])[0];
// The states that come from the latest item of a stage (the word, time and counts are of that item). caution is a
// result that needs a look ((i) with look: nothing is broken) or an end without run.json (△); negative a newest run or
// check that completed with a negative verdict (⊘: a NO-GO, a QC quarantine).
const LIVE_STATES = ["ok", "running", "failed", "negative", "caution", "stopped"];
const isLive = (s) => LIVE_STATES.includes(s.state);
function stepLabel(s) {
  // The server's word of what a station found (Compare and decide: what waits for you, or Nothing waits)
  if (s.word) return s.word;
  if (s.state === "negative") return STEP_LABEL.negative;   // its newest run succeeded: the verdict is the word
  if (isLive(s) && s.latest_status) return (STATUS[s.latest_status] || [null, STEP_LABEL[s.state]])[1];
  return s.state === "ok" ? "Ready" : STEP_LABEL[s.state] || s.state;   // ok, no latest: data, no execution (Ingest)
}
// A station's or a line's mark: a caution whose results only need a look (look: nothing is broken) gets (i), not △
const stepKind = (s) => (s.look && s.state === "caution" ? "info" : s.state);
// The mark of a completed result's own kind (the Outcome, a result line, a result block and its jump, a run lamp that
// says its result): a caution there is a result that needs a look (a variant rejected, an advisory gate that did not
// pass, a metric that fell, a scene still undecided), so (i), as Needs a look beside it: nothing is broken. △ stays for
// a warning: an ok result with warnings or a caveat (the Outcome's GO, 1 warning), a row or check that warns, a run
// without its record, a run past its time limit
const lookKind = (k) => (k === "caution" ? "info" : k);
const stepPill = (s, lg) => status(stepKind(s), stepLabel(s), {lg});
const stepStatus = (s) => status(stepKind(s), stepLabel(s));

// Counts (the title on the pipeline strip, the stage page): 1 drive, 1 job / 3 runs. Ingest's drives are its drive
// records; the older raw/ drives without one are counted apart (unrecorded: 1 older drive without a record), and with
// none of them No drive records, not 0 drives. As on the stage page, the runs also count the executions without a run
// folder (the line's folderless_count), and the runs of an aside part (aside: their count n and words, Training's 2
// performance benches) are counted apart from the station's runs
const unrecordedText = (n) => `${plural(n, "older drive")} without a record`;
const drivesText = (c) => (!c.drives && c.unrecorded ? "No drive records" : plural(c.drives, "drive"));
function countsText(s, aside) {
  const c = s.counts || {};
  const [n, words] = aside || [0, null];
  const runs = (c.runs || 0) + (s.folderless_count || 0) - n;
  const parts = [];
  if (c.drives !== undefined) parts.push(drivesText(c));
  if (c.unrecorded) parts.push(unrecordedText(c.unrecorded));
  if (c.runs !== undefined && (runs || !c.jobs)) parts.push(plural(runs, "run"));
  if (words) parts.push(words);
  // Jobs that wrote a run (job_runs) count as runs already: the rest are other jobs
  if (c.jobs) parts.push(plural(c.jobs, c.job_runs ? "other job" : "job"));
  return parts.join(", ");
}
// Why a stage is not live: the first phrase of its summary (Not built / AccessDenied), or the name of the missing stack
function reasonText(s) {
  const first = String(s.summary || "").split(/ \(|;/)[0].trim();
  const stack = s.state === "unavailable" && /^(\S+) (?:is )?not deployed/.exec(first);
  return stack ? stack[1] : cap(first);
}
// The gate of an off stage (the pai.toml line, [section] key = value, in brackets in its summary). The page names the
// gate that turns the stage on, and does not show Off and Not deployed together.
const gateOf = (s) => (/\((\[[\w.-]+\] [^)]+)\)/.exec(String(s.summary || "")) || [])[1] || "";
const stackOf = (s) => (/STACKS=(\w+)/.exec(String(s.hint || "")) || [])[1] || "";

const limitText = (min) => dur(min * 60).replace(new RegExp(` 0${NBSP}(min|h)$`), "");   // 660 → 11 h, 2880 → 2 d
// A billing limit in hours and minutes only: a worst case of two attempts reads in the unit of one attempt
// (limitText turns 48 h and more into days: 26 h 3 min per attempt next to 2 d 4 h)
const limitHours = (min) => {
  const m = Math.round(min), hh = Math.floor(m / 60), mm = m % 60;
  return hh ? `${hh}${NBSP}h${mm ? ` ${mm}${NBSP}min` : ""}` : `${mm}${NBSP}min`;
};
// The name of a bucket alias of the server (gpu, lake, restricted), in words that say what it holds (no one
// knows what "restricted" means). The restricted bucket holds the drives' originals before blurring and what is made
// from them; only its readable keys open.
const bucketWord = (b) => ({lake: "Data lake", restricted: "Originals bucket"})[b] || "Artifacts bucket";

export {$, h, svg, enc, keep, mask, maskErr, link, code, pathCode, prose, flagWords, settingCode, setCli, ext, extMark, runHref, runsDir, plural, stageKey, countWord, cap,
  sentence, listJoin, okTime, ago, forTime, when, local, whenLocal, dash, none, timeEl, whenEl, utcCell, dur, between, soFar, size, kindOf,
  mark, status, statusPill, stateOf, isLive, stepLabel, stepKind, lookKind, stepPill, countsText, unrecordedText, drivesText, reasonText, gateOf, stackOf, limitText, limitHours,
  bucketWord};

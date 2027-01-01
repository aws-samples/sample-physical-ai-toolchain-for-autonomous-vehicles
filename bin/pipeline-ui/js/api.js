// Reads and writes of /api/* and /api/config (CONFIG).

import {maskErr, setCli} from "./dom.js";
import {recheckHealth} from "./router.js";

let CONFIG = null;
// Expired or missing credentials: botocore exceptions and AWS error codes
const CRED_RE = /ExpiredToken|TokenRetrieval|NoCredentials|Unable to locate credentials|InvalidClientTokenId|UnrecognizedClient|security token|token has expired|SSO session/i;
const credErr = (m) => CRED_RE.test(String(m || ""));
// e.status: Refresh does not fix a 400 or a 404. The account ID is masked here, once.
async function failed(r) {
  const body = await r.json().catch(() => ({error: `HTTP ${r.status}`}));
  const e = new Error(maskErr(body.error || `HTTP ${r.status}`));
  e.status = r.status;
  if (credErr(e.message)) recheckHealth();   // the lamp now, not after the 60 s poll
  return e;
}
// Answers of seen views, in this tab's memory only: the data can be confidential. Read data only, no live state or
// file text. Refresh clears them.
const KEPT_PATHS = new Set(["/api/pipeline", "/api/step", "/api/runs", "/api/run", "/api/other", "/api/list",
  "/api/lineage", "/api/execution", "/api/job", "/api/drive", "/api/drives", "/api/overview", "/api/activity",
  "/api/statemachine", "/api/explain", "/api/clips", "/api/clip"]);
const KEPT_MAX = 200;           // answers, and views in SEEN
const KEPT_BYTES = 64 << 20;    // of answer text
const KEPT = new Map();         // path and query → JSON text, oldest first
const SEEN = new Map();         // location.hash → the keys that its view read
let keptBytes = 0;
let FROM_KEPT = false;          // while the router draws from KEPT
function keepAnswer(key, text) {
  if (KEPT.has(key)) keptBytes -= KEPT.get(key).length;
  KEPT.delete(key);
  KEPT.set(key, text);
  keptBytes += text.length;
  while (KEPT.size > KEPT_MAX || keptBytes > KEPT_BYTES) {
    const [k, v] = KEPT.entries().next().value;
    KEPT.delete(k);
    keptBytes -= v.length;
  }
}
function noteRead(key) {
  const here = location.hash;
  if (!SEEN.has(here)) {
    if (SEEN.size >= KEPT_MAX) SEEN.delete(SEEN.keys().next().value);
    SEEN.set(here, new Set());
  }
  SEEN.get(here).add(key);
}
// X-Pai-Refreshing: the server answered stale kept values and reads them again. ON_BEHIND, the router's catch-up,
// then redraws the view
let ON_BEHIND = null;
function whenBehind(fn) { ON_BEHIND = fn; }
// Back-off of background redraws: one that saw a 502, 503 or X-Pai-Throttled doubles the next wait, up to 5 min. One
// that saw none resets it
let TROUBLES = 0, SLOW = 1, THROTTLED_UNTIL = 0;
const SLOW_MAX_MS = 300000;
const slower = (ms) => Math.min(ms * SLOW, Math.max(ms, SLOW_MAX_MS));
const throttled = () => Date.now() < THROTTLED_UNTIL;
const redrawStart = () => ({n: TROUBLES, slow: SLOW});
// Two redraws that saw the same failure double the wait once (from the wait at their start)
function redrawEnd(began) { SLOW = TROUBLES > began.n ? Math.min(Math.max(SLOW, began.slow * 2), 32) : 1; }
// An idle page redraws every IDLE_REDRAW_MS (router.js) and its reads send X-Pai-Idle (server.py IDLE_HEADER), so
// they do not keep the server's keep-warm loop reading
const IDLE_AFTER_MS = 10 * 60000;
const IDLE_REDRAW_MS = 5 * 60000;
let LAST_INPUT = Date.now();
const pageIdle = () => Date.now() - LAST_INPUT >= IDLE_AFTER_MS;
// true when the input ends an idle time
function noteInput() {
  const was = pageIdle();
  LAST_INPUT = Date.now();
  return was;
}
async function fetchJson(url) {
  const r = await fetch(url, {headers: {Accept: "application/json", ...(pageIdle() ? {"X-Pai-Idle": "1"} : {})}});
  const wait = Number(r.headers.get("X-Pai-Throttled")) || 0;
  if (wait > 0) THROTTLED_UNTIL = Date.now() + wait * 1000;
  if (wait > 0 || r.status === 502 || r.status === 503) TROUBLES += 1;
  if (!r.ok) throw await failed(r);
  const text = await r.text();
  if (Number(r.headers.get("X-Pai-Refreshing")) > 0 && ON_BEHIND) ON_BEHIND();
  return text;
}
async function api(path, params) {
  const url = new URL(path, location.origin);
  for (const [k, v] of Object.entries(params || {})) if (v !== undefined && v !== null) url.searchParams.set(k, v);
  const key = url.pathname + url.search;
  const kept = KEPT_PATHS.has(url.pathname) && !url.searchParams.has("refresh");
  if (kept) noteRead(key);
  if (kept && FROM_KEPT && KEPT.has(key)) return JSON.parse(KEPT.get(key));   // a new object: views add to it
  const text = await fetchJson(url);
  if (kept) keepAnswer(key, text);
  return JSON.parse(text);
}
const keptView = (hash) => SEEN.has(hash) && [...SEEN.get(hash)].every((k) => KEPT.has(k));
function fromKept(on) { FROM_KEPT = on; }
function clearKept() { KEPT.clear(); keptBytes = 0; }
// true when a kept answer changed (a failed read keeps the old one)
async function reread(hash) {
  const keys = [...(SEEN.get(hash) || [])];
  const got = await Promise.all(keys.map((k) => fetchJson(new URL(k, location.origin)).catch(() => null)));
  let changed = false;
  keys.forEach((k, i) => {
    if (got[i] === null) return;
    if (KEPT.get(k) !== got[i]) changed = true;
    keepAnswer(k, got[i]);
  });
  return changed;
}

async function post(path, payload) {
  const r = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload)});
  if (!r.ok) throw await failed(r);
  return r.json();
}

// launchOf: a launch that this UI started, or null
const launchOf = async (id) => ((await api("/api/launches")).launches || []).find((y) => y.id === id) || null;
async function launchEnd(id) {
  for (;;) {
    const x = await launchOf(id);
    if (!x || x.exit_code !== null) return x;
    await new Promise((ok) => setTimeout(ok, 1500));
  }
}

// Only this module can write CONFIG: an imported binding is read-only.
async function loadConfig() {
  CONFIG = await api("/api/config");
  setCli(CONFIG.cli);
  return CONFIG;
}

const stepOfDir = (b, dir) => CONFIG.steps.find((s) => s.dirs.some(([bb, d]) => bb === b && d === dir));
const stepCrumb = (s) => (s ? [s.title, `#/step/${s.id}`] : ["Other run folders", null, "label"]);
// CONFIG.cli: from [project.scripts] in pyproject.toml
const cli = (words) => `${CONFIG.cli} ${words}`;
const isCmd = (line) => String(line).startsWith(`${CONFIG.cli} `);
// A shown CLI line that calls AWS (aws_paths) gets the UI's --region and --profile unless it names its own, so it runs
// in the page's account and region. A line with ` -- ` stays as it is.
let AWS_PATHS = null;
function withFlags(line) {
  const s = String(line);
  if (!CONFIG || !isCmd(s) || / -- /.test(s)) return s;
  if (!AWS_PATHS || AWS_PATHS.src !== CONFIG.aws_paths) AWS_PATHS = {src: CONFIG.aws_paths, set: new Set(CONFIG.aws_paths || [])};
  const words = s.slice(CONFIG.cli.length + 1).split(" ");
  if (![1, 2, 3].some((n) => AWS_PATHS.set.has(words.slice(0, n).join(" ")))) return s;
  const flags = CONFIG.aws_flags || "", has = (f) => new RegExp(`(^| )${f}( |=|$)`).test(s);
  const add = [["--region", /--region \S+/], ["--profile", /--profile \S+/]]
    .map(([f, re]) => (has(f) || (f === "--region" && has("--src-region")) ? "" : (flags.match(re) || [""])[0])).filter(Boolean);
  return add.length ? `${s} ${add.join(" ")}` : s;
}
const cliCopy = (words) => withFlags(cli(words));

export {CONFIG, credErr, api, post, launchOf, launchEnd, loadConfig, stepOfDir, stepCrumb, cli, cliCopy, isCmd, withFlags,
  keptView, fromKept, clearKept, reread, whenBehind, slower, throttled, redrawStart, redrawEnd, pageIdle, noteInput,
  IDLE_REDRAW_MS};

// Pages that run local scripts: the GPU desktop, Checks, Cache and Launch (--operate)

import {$, h, enc, mask, maskErr, link, code, prose, ext, extMark, runHref, plural, stageKey, cap, sentence, listJoin, ago, when,
  local, dash, none, timeEl, whenEl, between, soFar, size, kindOf, mark, status, statusPill, limitText, utcCell, pathCode, okTime,
  dur, limitHours} from "./dom.js";
import {CONFIG, api, post, launchOf, launchEnd, stepOfDir, stepCrumb, cli, cliCopy, isCmd} from "./api.js";
import {render, section, closePopovers, wirePopover, popover, infoButton, dgroup, renderDetail, factsPanel, facts, note, nextFor, errorBlock,
  errorBox, loading, confirmDialog, copyCmd, cmdWords, empty, crumbs, pageHeader, table, kv, monoLink, OUT_LIVE, setOutLive,
  rememberOpener, announce, readOnlyBody, operateNote, RO_TITLE, openViewer, idLink, readout, copyButton, commandsGroup, swapCommands, nextCmd,
  timesLine, lampGroup, stageWord, driverName} from "./parts.js";
import {LAUNCH_TIMER, again, pollAgain, HEALTH, route, deskInMenu} from "./router.js";
import {indexCamName} from "./cams.js";
const buildLink = (name, rg) => h("a", {href: `https://${rg}.console.aws.amazon.com/codesuite/codebuild/projects/${encodeURIComponent(name)}/history?region=${rg}`,
  target: "_blank", rel: "noopener noreferrer", title: `${name} (${rg})`}, "Cache-fill build project", extMark());

const OPEN_OUT = new Map();   // open state of each launch output, kept across the 3 s redraw
const DESK_LIVE = new Set();  // running desktop launches (when one ends, the list reloads)
const DESK_MSG = new Map();   // row → its launch {id, label}, kept across rebuilds
// A run's NCore component group (pai_*.json) to its desktop path: the desktop mounts the bucket's runs/ read-only at
// /mnt/runs
const ncorePath = (b, key) => (b === "gpu" && /^runs\/[^/]+\/[^/]+\/(?:.+\/)?pai_[^/]+\.json$/.test(key) && !/\/scores\//.test(key)
  && appFileOk(`/mnt/${key}`)
  ? `/mnt/${key}` : null);
// Open a file in ncore_vis from a run page. With no desktop running, the path waits in the ncore row's field
async function openInNcore(file, msg) {
  msg.replaceChildren();
  const toDesk = () => h("div", {class: "actions"}, link("#/desktop/ncore", "Open GPU workbench", "btn"));
  const say = (...kids) => { msg.replaceChildren(...kids, toDesk()); msg.scrollIntoView({block: "nearest"}); };
  let d, ls;
  try { [d, ls] = await Promise.all([api("/api/desktops"), api("/api/launches")]); } catch (e) {
    msg.replaceChildren(errorBlock("Could not read the workbenches.", e.message || String(e), nextFor(e.message, e.status)));
    return;
  }
  const open = ls.launches.find((x) => x.exit_code === null && x.desktop === "app" && x.app === "ncore");
  if (open && open.file === file) { DESK_FOCUS = "ncore"; location.hash = "#/desktop/ncore"; return; }
  if (open) {
    say(note("warn", ["ncore_vis is open on ", code(open.file || "another file"), ` (launch #${open.id}). Disconnect it on the ` +
      "GPU workbench page first."]));
    return;
  }
  const up = d.desktops.find((x) => x.state === "running");
  if (!up) {
    NCORE_FILE = file;
    say(note("warn", "No workbench is running. Start one on the GPU workbench page; ncore_vis keeps this path there."));
    return;
  }
  const a = deskApp("ncore");
  if (!(await confirmDialog(appTitle(a), appConfirmRows(a, file, deskUntil(up.id)), `Open ${a.title}`, "primary"))) return;
  try {
    const r = await post("/api/desktop", {action: "app", app: "ncore", file, confirm: true});
    NCORE_FILE = file;   // after the server accepts it: a refused file does not stay
    DESK_MSG.set("ncore", {id: r.launch.id, label: r.launch.label});
    DESK_FOCUS = "ncore";
    location.hash = "#/desktop/ncore";
  } catch (e) {
    say(errorBlock("Could not open ncore_vis.", e.message || String(e)));
  }
}
// --- Desktop paths (files the browser does not show) -----------------------------------------------------------------
// Commands only for files that a repository tool takes (scripts/desktop/bin). Lichtblick and rerun take no file.
// tests/test_pipeline_ui.py compares the commands with the tools
const DESK_PATH_OK = /^\/mnt\/runs\/[A-Za-z0-9._/@+=-]+$/;   // as in pai-ui usdz and ncore (commands take it unquoted)
const DESK_FILES = [
  {re: /\.(mcap|bag|db3)$/i, what: "an MCAP or ROS bag recording", app: "Lichtblick", start: "pai-ui lichtblick",
    map: "Lichtblick's Map panel loads public map tiles (OpenStreetMap, Esri), and each tile request names the area on " +
      "screen: do not use it over confidential drives."},
  {re: /\.rrd$/i, what: "a rerun recording", app: "rerun", start: "pai-ui rerun",
    map: "rerun's map view loads public map tiles (OpenStreetMap, Mapbox), and each tile request names the area on " +
      "screen: do not use it over confidential drives."},
  {re: /\.usdz$/i, what: "a USDZ scene", cmds: (p, k) => [["Inspect it (OpenUSD):", `pai-usdz info ${p}`],
    ...(/^\/mnt\/runs\/nurec\/.+\/last\.usdz$/.test(p) ? [["Open it in Isaac Sim:", `nurec-view ${p}`],
      // The script needs only the standard library. /etc/profile.d/pai.sh sets PAI_REPO (docs/openscenario.md)
      ["List its tracks (OPENSCENARIO_TRACKS, scene edit):", `python3 -I "$PAI_REPO/scripts/scene_edit_usdz.py" assets ${p}`]] : []),
    ...(/\.usdz$/.test(k) ? [["If /mnt/runs is not mounted, pai-usdz reads it from S3:", `pai-usdz info s3://$BUCKET/${k}`]] : [])]},
];
const deskFile = (b, key) => (b === "gpu" && key.startsWith("runs/") ? DESK_FILES.find((f) => f.re.test(key)) : null);
// name: the key relative to the run, as in the Files table
function deskButton(b, o, name) {
  const f = deskFile(b, o.key);
  if (!f) return null;
  const path = `/mnt/${o.key}`, safe = DESK_PATH_OK.test(path) && !path.includes("..");
  const pop = popover(`${name} on the GPU desktop`,
    h("p", {class: "pop-title", text: "On the GPU workbench"}),
    h("p", {}, `This is ${f.what}, which the browser does not show. With S3 Files on (the default), the workbench mounts ` +
      "this bucket's ", code("runs/"), " read-only at ", code("/mnt/runs"), ", so it is at:"),
    safe ? copyCmd(path) : [h("p", {}, code(path)), h("p", {class: "empty-text", text: "Its name has characters a shell " +
      "would read, so there is no Copy and no command: browse to it in the viewer's file dialog."})],
    safe && f.cmds ? f.cmds(path, o.key).map(([say, cmd]) => [h("p", {text: say}), copyCmd(cmd)]) : null,
    f.start ? [h("p", {text: `In a workbench terminal, start ${f.app}:`}), copyCmd(f.start),
      h("p", {text: "Then open the path above from its file dialog."})] : null,
    f.map ? note("warn", f.map) : null);
  pop.classList.add("wide");
  const btn = h("button", {type: "button", class: "small", "aria-label": `Desktop path of ${name}`,
    title: "Its path on the GPU workbench and how to open it there"}, "Workbench path");
  wirePopover(btn, pop);
  return h("span", {class: "info-wrap"}, btn, pop);
}

// --- GPU desktop -----------------------------------------------------------------------------------------------------
const DESKTOP_STATE = {running: ["running", "Running, billed"], pending: ["running", "Starting"], stopping: ["running", "Stopping"],
  "shutting-down": ["running", "Terminating"], stopped: ["stopped", "Stopped"]};
// Run instances (direct EC2) use the same words
const INSTANCE_STATE = {...DESKTOP_STATE, terminated: ["idle", "Terminated"]};

// The Check of Start and of Apply: bin/desktop.sh launch with DRY_RUN=1. Start or Apply unlocks only while a passed
// Check (DESK_DRY) matches the options now. The server refuses a start without it
// The launcher's defaults (bin/desktop.sh IDLE_MINUTES, DESKTOP_HOURS): the plan sends hours only when they differ
const DESK_DEFAULT = {idle: 30, hours: 8};
const DESK_OPTS = {persist: null, idleOff: false, hours: String(DESK_DEFAULT.hours), changed: {idle: false, hours: false}};
const DESK_DRY = {start: null, apply: null};
// Why Start and Apply wait for their Check: in their title and description only
const DESK_GATE = {start: "Start unlocks when a check of these options passes.",
  apply: "Apply unlocks when a check of these limits passes."};
let DESK_SYNC = null;   // the drawn page's sync: a Check that ends after a redraw updates the new page
let DESK_HEAD = null;   // the drawn page's head state, for the same reason
// Hour limits of the running workbenches (/api/desktop/status), read at most once each DESK_LIMIT_MS so that a redraw
// does not run the status again. A failed read keeps the last limits and retries after DESK_RETRY_MS
const DESK_LIMITS = {at: 0, ids: "", limits: {}, busy: false, retry: 0, failed: false};
const DESK_LIMIT_MS = 300000, DESK_RETRY_MS = 60000;
let DESK_ON_SHOW = null;   // the one read that waits for a hidden tab to show (the newest page's)
const deskUntil = (id) => {
  const x = Date.now() - DESK_LIMITS.at < DESK_LIMIT_MS && DESK_LIMITS.limits[id];
  return x && okTime(x.hard_limit) ? when(x.hard_limit) : null;
};
// The head's [kind, text, short] of a running workbench (short: a table row's caution word). A caution says that it
// may not stop by itself: past its hour limit, or past the default when a read gave none or failed. A pending read
// gives none: it may have a longer --hours
function deskRunWord(id, launched, now = Date.now()) {
  const until = deskUntil(id);
  const last = DESK_LIMITS.limits[id];   // the last limit read, however old
  const hard = last && okTime(last.hard_limit) ? Date.parse(last.hard_limit) : null;
  const ran = launched && okTime(launched) ? (now - Date.parse(launched)) / 1000 : null;
  const text = `Running, billed${ran !== null ? ` for ${dur(ran)}` : ""}`;
  if (hard !== null && now > hard) {
    return ["caution", `${text}\u00a0· past its hour limit (${when(last.hard_limit)})`, "Running past its hour limit"];
  }
  if (until) return ["running", `${text}\u00a0· stops by ${until}`];
  const none = hard === null && (DESK_LIMITS.failed || (DESK_LIMITS.at > 0 && DESK_LIMITS.ids.split(" ").includes(id)));
  if (none && ran !== null && ran > DESK_DEFAULT.hours * 3600) {
    return ["caution", `${text}\u00a0· past the ${DESK_DEFAULT.hours} h default limit: check its stop time`,
      `Running past the ${DESK_DEFAULT.hours} h default`];
  }
  return ["running", DESK_LIMITS.failed ? `${text}\u00a0· stop time not read` : text];
}
// The plan in a Check's DRY_RUN lines. never: persistent workbenches whose first setup never reached DESKTOP READY.
// why: the ERROR lines, else the last line
function deskPlanOf(lines, exit) {
  const xs = (lines || []).map(String);
  const find = (re) => xs.map((l) => re.exec(l)).find(Boolean) || null;
  const ok = find(/^DRY_RUN ok: request would have succeeded \(([^,()]+), ([a-z-]+)\)$/);
  const tries = find(/^DRY_RUN: would launch a desktop \(([^;()]+); ([^()]+)\)/);
  const own = find(/^DRY_RUN: would start the persistent desktop (i-[0-9a-f]+) /);
  const limits = find(/^DRY_RUN: would apply (.+) to the running desktop (i-[0-9a-f]+) /);
  const never = xs.map((l) => /^note: the persistent desktop (i-[0-9a-f]+) .*never finished its first setup/.exec(l))
    .filter(Boolean).map((m) => m[1]);
  const errs = xs.filter((l) => l.startsWith("ERROR: ")).map((l) => l.slice("ERROR: ".length));
  const words = (s) => (s ? s.trim().split(/\s+/) : []);
  return {ok: exit === 0, type: ok && ok[1], market: ok && ok[2], markets: words(tries && tries[1]), types: words(tries && tries[2]),
    start: own && own[1], never, apply: limits && {what: limits[1].trim(), id: limits[2]},
    why: exit === 0 ? null : errs.join(" ") || xs.filter((l) => l.trim()).pop() || `Exit ${exit}`};
}
// The word joiner keeps On-Demand whole in a narrow (480 px) confirmation
const MARKET_WORD = {spot: "Spot", "on-demand": "On-\u2060Demand"};
const marketWord = (m) => MARKET_WORD[m] || m;
// What a passed Check of Start bills, in hours of one type, never a price. kept: the stopped persistent workbench.
// sent: the start sends --hours (else a persistent workbench renews its own limit: scripts/desktop/lib.sh). No
// capacity falls back to the next type, then the next market, which can bill more (pai_launch_first)
function deskBilled(p, n, kept, sent = true) {
  const type = p.start ? kept && kept.id === p.start && kept.type : p.type;
  if (!type) return null;
  if (p.start && !sent) return `Up to its own hour limit of ${type} (${marketWord("on-demand")}).`;
  const after = (xs, x) => xs.indexOf(x) >= 0 && xs.indexOf(x) < xs.length - 1;
  const next = p.start ? [] : [after(p.types, p.type) ? "the next type" : null,
    after(p.markets, p.market) ? marketWord(p.markets[p.markets.length - 1]) : null].filter(Boolean);
  return `Up to ${n} h of ${type} (${marketWord(p.start ? "on-demand" : p.market)})` +
    `${next.length ? `, or of ${next.join(" or ")} if it has no capacity at the start` : ""}.`;
}
// The Stops line of a start or Apply. n: null when not whole hours. apply: counted from now. own: a kept workbench
// started without --hours, whose limit the page does not know
function deskStopText(n, idle, apply, own, now = Date.now()) {
  if (!n) return "Enter whole hours from 1 to 168: the hour limit always stays.";
  const how = idle ? "Runs while idle and stops" : "Stops when idle, and";
  if (own) return `${how} at the latest at its own hour limit, from the start.`;
  const t = new Date(now + n * 3600e3).toISOString().replace("T", " ").slice(0, 16);
  return `${how} at the latest at ${t} UTC (its ${n} h limit, from ${apply ? "now" : "the start"}).`;
}
const deskPassedOver = (p) => p.never.map((id) => [id, "its first setup did not finish."]);
// A row of its own, so that Billed stays one short line
const costRow = () => ["Rough costs", [code("docs/cost-model.md"), " (GPU desktop)"]];
// Start's description (aria-describedby): its label does not say billed
const DESK_BILLED = "Billed while it runs.";
// A workbench row's own action (--operate). n: how many run. A row's Stop shows only while one runs: desktop stop
// stops every running workbench, so with two only the head's Stop (which names each) does
const deskRowAction = (x, n) => (x.state === "running" ? (n === 1 ? "stop" : null)
  : x.state === "stopped" && x.persistent && !n ? "start" : null);
// Why a row's Start does not start that workbench (p: a passed Check with Keep the disk): desktop launch --persist
// starts the first stopped persistent workbench whose first setup finished
const deskRowWhy = (x, p) => (p.never.includes(x.id) ? "Its first setup did not finish, so it does not start."
  : p.start === x.id ? null : p.start ? `desktop launch --persist starts ${p.start} first.`
    : "desktop launch --persist launches a new workbench.");
// The words of Stop for the running workbenches (up). The workspace is saved at shutdown (scripts/desktop/cleanup.sh)
function stopWords(up) {
  const gone = up.filter((x) => !x.persistent);
  return {title: gone.length ? "Stop and terminate the workbench?" : "Stop the workbench?",
    ok: gone.length ? "Stop and terminate" : "Stop workbench",
    disk: gone.length ? gone.map((x) => `${gone.length > 1 ? `${x.id}: deleted` : "Deleted"} with the instance. The workspace is ` +
      `saved to desktop/workspace/ in the artifacts bucket first; ${cli(`desktop pull --iid ${x.id}`)} gets it back.`)
      : ["Kept. The workspace is saved first."]};
}

// Web apps on the desktop (bin/desktop_app.py). port: the local proxy's default (APPS in pipeline_cli/lib/desktop.py).
// Apps on the same port open one at a time. start, idle: the confirm rows that differ
const DESK_APPS = [
  {id: "fiftyone", title: "FiftyOne", port: 5151, about: "FiftyOne with the datasets on the workbench."},
  {id: "fiftyone-review", title: "FiftyOne review", port: 5151,
    about: "FiftyOne with the review plugin (@pai-auto/review) over the auto-label, annotation and search " +
      "datasets that pai-fiftyone loads on the workbench. It shares 127.0.0.1:5151 with FiftyOne: one of the two at a time. " +
      "The plugin's billed actions (Search clips, Render overlay videos, Generate variants) ask on the workbench's own " +
      "screen, so from this browser they start nothing; use them, and Review in CVAT, in the DCV session (Connect)."},
  {id: "ncore", title: "ncore_vis", port: 8888, file: true,
    about: "The NCore viewer on one component group (pai_<clip>.json) under /mnt/runs (the artifacts bucket's runs/, read-only " +
      "on the workbench) or /mnt/cache. Run pages offer it on a run's pai_*.json files. Another file restarts it on the workbench."},
  {id: "cds", title: "Cosmos Dataset Search", port: 8890,
    about: "The workbench's Cosmos Dataset Search (pai-cds): its REST API, with Swagger at /v1/docs (collections, ingest, " +
      "search). Install it once in the DCV session (its icon, or pai-install cds), where you read and accept its licence terms.",
    start: "Starts CDS there (pai-cds up) if it is not running, which can take minutes. It does not install CDS: without " +
      "pai-install cds in the DCV session (its licence terms) it stops and says so.",
    idle: "CDS keeps no connection open between requests, so an open tab does not hold off the idle stop: without a DCV " +
      "connection the workbench stops after its idle minutes (--idle-minutes). Its hour limit (--hours) still ends it."}];
const deskApp = (id) => DESK_APPS.find((a) => a.id === id);
// Same format as APP_FILE_RE in bin/desktop.sh (.. is refused separately). The server and the script decide
const APP_FILE = /^\/mnt\/(runs|cache)\/[A-Za-z0-9._\/@+=-]+\.json$/;
const appFileOk = (v) => APP_FILE.test(v) && !v.includes("..") && v.length <= 512;
let NCORE_FILE = "";   // the ncore_vis field's value, kept across redraws
// The Billing row of a connection. until: the hour limit's time, when known. held: the tab holds off the idle stop (a
// CDS tab does not)
const keepsBilling = (until, held, tab) => (held
  ? `Nothing new. While ${tab} is open, the workbench keeps billing until ${until || "its hour limit (--hours)"}${until ? " (its hour limit)" : ""}.`
  : `Nothing new. The workbench bills until it stops: after its idle minutes without a DCV connection, or ${until ? `at ${until} (its hour limit)` : "at its hour limit (--hours)"} at the latest.`);
// The confirm panel of an app. The launch can restart a running app (bin/desktop.sh APP_START), which the UI cannot
// know before, so it says what can occur
function appConfirmRows(a, file, until) {
  const twin = DESK_APPS.find((x) => x.id !== a.id && x.port === a.port);
  const restart = a.file ? " If ncore_vis there shows another file, it is restarted on this one."
    : twin ? ` If an earlier Open started FiftyOne there as ${twin.title}, it is restarted as ${a.title}; a FiftyOne started on ` +
      "the workbench is used as it is." : "";
  return [["Runs", code(appCommand(a, file))],
    ["Workbench", a.start || `Starts ${a.title} there if it is not running; the first use installs it, which takes minutes.${restart}`],
    ["Opens", `An SSM port forward and a guarded proxy on 127.0.0.1:${a.port}, in your browser.`],
    ["Data", "Confidential. It stays on this computer's screen only."],
    ["While open", `Anything on this computer can reach 127.0.0.1:${a.port}: the app has no login. Disconnect closes it.`],
    ["Idle stop", prose(a.idle || "While a browser tab shows the app, the workbench counts as busy and its idle stop waits; its hour " +
      "limit (--hours) still ends it. With no tab open it stops after its idle minutes (--idle-minutes) without a DCV connection.")],
    // Plain FiftyOne has no billed actions (pai-fiftyone confirm_billed)
    a.id === "fiftyone-review" ? ["Billed actions", "Search clips, Render overlay videos and Generate variants " +
      "ask on the workbench's own screen, so from this browser they start nothing. Use them, and Review in CVAT, in the DCV " +
      "session."] : null,
    ["Billing", prose(keepsBilling(until, !a.idle, "this tab"))]].filter(Boolean);
}
const appTitle = (a) => `Open ${a.title} on this computer?`;
// The CLI line that does the same. copy: with the UI's region and profile
const appCommand = (a, file, copy) => (copy ? cliCopy : cli)(`desktop app ${a.id}${a.file && file && appFileOk(file) ? ` --file ${file}` : ""}`);
// On a UI at localhost the app link uses localhost too: 127.0.0.1 is another site, and the proxy (bin/desktop_app.py)
// refuses navigation from another site
const appHref = (url) => (location.hostname === "localhost" ? url.replace(/^http:\/\/127\.0\.0\.1:/, "http://localhost:") : url);
const appAt = (url) => appHref(url).replace(/^http:\/\/|\/$/g, "");
const appLink = (url, title) => h("a", {href: appHref(url), class: "btn quiet", target: "_blank", rel: "noopener noreferrer",
  title: "Opens the app in a new tab", "aria-label": `Open ${title || "the app"} at ${appAt(url)} (new tab)`}, appAt(url),
  extMark()[0]);
// The desktop row that takes the focus after the next draw, not the heading
let DESK_FOCUS = null;
// Read-only, from the ☰ menu: the head command whose Copy takes the focus
let DESK_CMD = null;
function takeFocus() {
  // After searchWith: Search, else the query box (two queries: a selector list gives the first in page order). From
  // Results the controls are above, so they scroll in first. The redraw made a new live region, so announce
  if (SEARCH.focusGo) {
    SEARCH.focusGo = false;
    const go = document.querySelector("#stage-form .se-go:not(:disabled)") || document.querySelector("#stage-form #se-query:not(:disabled)");
    if (go) {
      go.focus({preventScroll: true});
      const ctl = go.closest(".se-controls");
      if (ctl) ctl.scrollIntoView({block: "nearest"});
      go.scrollIntoView({block: "nearest"});
      if (SEARCH.flow.said) announce(SEARCH.flow.said);
      return true;
    }
  }
  if (DESK_CMD) {
    const heads = [...document.querySelectorAll(".head-cmds button")];
    const b = heads.find((x) => x.dataset.key === `copy|${DESK_CMD}`) || heads[0];
    DESK_CMD = null;
    if (b) { b.focus({preventScroll: true}); return true; }
  }
  const row = DESK_FOCUS && $(`desktop-${DESK_FOCUS}`);
  DESK_FOCUS = null;
  const t = row && row.querySelector(".row-extra button, .msg");
  if (!t) return false;
  t.focus({preventScroll: true});
  return true;
}

// What a desktop is and how it is reached (also before its stack is deployed)
const deskFacts = () => [
  // first: before the stack is deployed, the page has no other line on it
  ["For", "A GPU desktop in your account, for the tools that need a screen"],
  ["Access", "Amazon DCV through an SSM port forward to localhost:8443"],
  ["Apps", "FiftyOne on 127.0.0.1:5151, ncore_vis on 127.0.0.1:8888 and Cosmos Dataset Search on 127.0.0.1:8890, " +
    "through an SSM port forward and a proxy on this computer"],
  // CVAT stays in the desktop: its pages would put data derived from PhysicalAI-AV into this browser's cache
  // CDS is installed there, where its licence terms are accepted
  ["In the DCV session", "CVAT (its icon; http://localhost:8080 in the workbench's Firefox, user pai-admin; not opened " +
    "on this computer), and the first install of Cosmos Dataset Search (its icon, or pai-install cds: its licence terms)."],
  ["Network", "No public address and no inbound connections"],
  // the launcher's defaults, not the form's value
  ["Stops itself", [`After ${DESK_DEFAULT.idle} idle minutes without a DCV connection, and after ${DESK_DEFAULT.hours} hours at most `,
    "(the defaults: ", code("--idle-minutes"), ", ", code("--hours"), ")"]],
  ["Disk", ["Kept on stop with ", code("--persist"), ", otherwise removed"]]];

async function viewDesktop(action) {
  let d;
  try { d = await api("/api/desktops"); } catch (e) {
    // Not deployed: a setup step, not a load error to refresh
    if (e.status !== 404 || !/ not deployed in /.test(e.message || "")) throw e;
    render(crumbs(["Overview", "#/"], ["GPU workbench"]), pageHeader("GPU workbench", {status: status("inactive", "Not deployed")}),
      section("Set up the workbench", {id: "desktop-setup"}, empty("Deploy the workbench first:",
        copyCmd(cliCopy("infra deploy PhysicalAiAutoDesktop")),
        h("div", {class: "actions"}, link("#/checks", "Open checks", "btn")))));
    renderDetail(factsPanel("Workbench facts", deskFacts()),
      commandsGroup([["Deploy the workbench stack", cli("infra deploy PhysicalAiAutoDesktop")]]));
    return;
  }
  const off = !CONFIG.operate;
  const up = d.desktops.filter((x) => x.state === "running");
  const running = up.length > 0;
  deskInMenu(running);
  // A stopped workbench with a kept disk starts again with --persist: without it, a second workbench starts while the
  // kept disk still bills
  const kept = running ? null : d.desktops.find((x) => x.persistent && x.state === "stopped") || null;
  const launchWords = kept ? "desktop launch --persist" : "desktop launch";
  // A caution goes on its own row too, since the head names the first workbench only
  const stateCell = (x) => {
    if (x.state !== "running") return status(...(DESKTOP_STATE[x.state] || ["unknown", x.state]));
    const [kind, , short] = deskRunWord(x.id, x.launched);
    return kind === "caution" ? status("caution", short) : status(...DESKTOP_STATE.running);
  };
  const cells = [];
  // Row actions use the page's flows (startRow, the head's Stop), and syncRows holds them. A narrow plate hides the
  // action column, so the button also goes under the ID: [under the ID, its cell]
  const acts = off ? [] : d.desktops.map((x) => deskRowAction(x, up.length));
  const withActs = acts.some(Boolean);
  const rowActs = [];
  const rowAct = (x, key) => {
    if (!key) return [null, ""];
    // One word: the Disk cell and the confirmation say what a stop does to the disk
    const label = key === "start" ? "Start" : "Stop";
    const why = h("span", {class: "sr-only", id: `desk-act-${x.id}`});
    const gone = key === "stop" && !x.persistent
      ? h("span", {class: "sr-only", id: `desk-gone-${x.id}`, text: "Terminates it; its disk goes."}) : null;
    const mk = () => {
      const b = h("button", {type: "button", class: key === "start" ? "small billed" : "small danger",
        "aria-label": `${label} ${x.id}`,
        "aria-describedby": [key === "start" ? "desktop-billed" : null, gone && gone.id, why.id].filter(Boolean).join(" "),
        onclick: () => {
          if (b.getAttribute("aria-disabled") === "true") return;
          if (key === "start") startRow(x);
          else if (!ctl.stop.btn.disabled) ctl.stop.btn.click();
        }}, label);
      return b;
    };
    const btns = [mk(), mk()];
    rowActs.push({key, x, btns, why});
    return [h("span", {class: "cell-sub narrow-only desk-act-sub"}, btns[1]), h("span", {class: "row-acts"}, btns[0], gone, why)];
  };
  const list = d.desktops.length
    // Narrow: Market and Zone go (the EC2 console has them). Disk and run time go under the ID: they matter for Stop
    // and billing. With row actions, a mid plate puts the zone under the ID so that the ID stays whole
    ? table([{t: "Instance", grow: true}, "State", {t: "Type", cls: "narrow-hide"}, {t: "Market", cls: "narrow-hide"},
      {t: "Disk", cls: "narrow-hide"}, {t: "Zone", cls: withActs ? "wide-only" : "narrow-hide"},
      {t: "Running for", num: true, cls: "narrow-hide"},
      ...(withActs ? [{t: "", act: true, cls: "narrow-hide"}] : [])],
    d.desktops.map((x, i) => {
      const up = x.state === "running" && x.launched ? soFar(x.launched).replace(/ so far$/, "") : "";
      const at = x.launched ? `Launched ${when(x.launched)}, ${local(x.launched)}` : null;
      const [actSub, actCell] = withActs ? rowAct(x, acts[i]) : [null, null];
      return [[h("span", {class: "id nowrap", title: x.id, text: x.id}),
        withActs && x.az ? h("span", {class: "cell-sub mid-only", text: x.az}) : null, h("span", {class: "cell-sub narrow-only",
          text: `${x.type} · disk ${x.persistent ? "kept on stop" : "removed on stop"}${up ? ` · running for ${up}` : ""}`}),
      actSub],
      ((el) => { cells.push({x, el}); return el; })(stateCell(x)), x.type, x.market,
      x.persistent ? "kept on stop" : "removed on stop", x.az,
      up ? h("span", {title: at, text: up}) : h("span", {class: "missing", title: at, text: "Not running"}),
      ...(withActs ? [actCell] : [])];
    }))
    // Read-only: the head commands hold desktop launch
    : off ? empty("No workbench. Start one with the command above.")
      : empty("No workbench. Start one with Start workbench above, or from a terminal:", copyCmd(cliCopy("desktop launch")));
  const statusOut = h("div", {class: "desk-out"});
  const statusBtn = h("button", {type: "button", title: "Runs bin/desktop.sh status", onclick: async () => {
    statusOut.replaceChildren(loading("Reading bin/desktop.sh status…"));
    try {
      const st = await api("/api/desktop/status");
      statusOut.replaceChildren(h("pre", {text: mask(st.text) || "(no output)"}));
      keepLimits(st);
    } catch (e) { statusOut.replaceChildren(errorBlock("Could not read the setup status.", e.message || String(e), nextFor(e.message, e.status))); }
  }}, "Check setup and disk cost");
  const first = up[0];
  const deskHeadState = () => {
    const [kind, text] = deskRunWord(first.id, first.launched);
    return status(kind, text);
  };
  let headState = running ? deskHeadState() : kept ? status("stopped", "Stopped · disk kept")
    : status("idle", "None running");
  // A late limit read updates the page drawn then
  DESK_HEAD = () => {
    if (!running || !headState.isConnected) return;
    const n = deskHeadState();
    headState.replaceWith(n);
    headState = n;
    for (const c of cells) {
      const el = stateCell(c.x);
      c.el.replaceWith(el);
      c.el = el;
    }
  };
  // A status that timed out or failed keeps the last limits: it is not a read that found none
  const keepLimits = (st) => {
    if (!st || st.exit_code !== 0) Object.assign(DESK_LIMITS, {retry: Date.now() + DESK_RETRY_MS, failed: true});
    else {
      Object.assign(DESK_LIMITS, {at: Date.now(), ids: up.map((x) => x.id).join(" "), limits: st.limits || {},
        failed: false});
    }
    if (DESK_HEAD) DESK_HEAD();
  };
  // A hidden tab reads once when it shows: the page does not redraw by itself then
  const readLimits = () => {
    if (DESK_LIMITS.busy) return;
    DESK_LIMITS.busy = true;
    api("/api/desktop/status").then(keepLimits, () => {
      Object.assign(DESK_LIMITS, {retry: Date.now() + DESK_RETRY_MS, failed: true});
      if (DESK_HEAD) DESK_HEAD();
    })
      .finally(() => { DESK_LIMITS.busy = false; });
  };
  if (running && Date.now() >= DESK_LIMITS.retry
      && (Date.now() - DESK_LIMITS.at >= DESK_LIMIT_MS || DESK_LIMITS.ids !== up.map((x) => x.id).join(" "))) {
    if (document.visibilityState !== "hidden") readLimits();
    else {
      // One waiting read: a redraw while hidden replaces the older page's
      if (DESK_ON_SHOW) document.removeEventListener("visibilitychange", DESK_ON_SHOW);
      const onShow = () => {
        if (document.visibilityState === "hidden") return;
        document.removeEventListener("visibilitychange", onShow);
        DESK_ON_SHOW = null;
        if (headState.isConnected) readLimits();
      };
      DESK_ON_SHOW = onShow;
      document.addEventListener("visibilitychange", onShow);
    }
  }
  const launches = h("div", {});
  // Workbench actions shows only once this session has one
  let actionsSec = null;
  const items = new Map();
  const listMsg = h("div", {class: "msg", "aria-live": "polite"});   // failures of Disconnect and Stop following
  // ctl: each row's parts (button, reason, extra, result line). head: the head button of the same action
  const ctl = {}, head = {};
  const seen = {mine: [], read: false};   // syncRows' last launches (an option's change syncs with them)
  // What holds Start, beside the head buttons (the wait for its Check: screen readers only)
  const startGate = h("p", {class: "gate desk-gate", id: "desktop-start-gate", "aria-live": "polite"});
  const notUp = off ? "Needs --operate." : !running ? "No workbench is running." : null;
  const base = {start: off ? "Needs --operate." : running ? "A workbench is already running." : null, connect: notUp, stop: notUp,
    apply: off ? "Needs --operate." : running ? null : "No workbench is running."};
  for (const a of DESK_APPS) base[a.id] = notUp;
  const LIVE = {start: (l) => `Starting, launch #${l.id}.`, connect: (l) => `Connected, launch #${l.id}.`,
    stop: (l) => `Stopping, launch #${l.id}.`, apply: (l) => `Applying, launch #${l.id}.`};
  for (const a of DESK_APPS) {
    LIVE[a.id] = (l) => (l.app_url ? `Open, launch #${l.id}.` : `Opening, launch #${l.id}. The address appears here once the forward is up.`);
  }
  const ROWS = ["start", "apply", "connect", "stop", ...DESK_APPS.map((a) => a.id)];
  const liveOf = (mine, key) => mine.find((x) => x.exit_code === null && (deskApp(key) ? x.desktop === "app" && x.app === key
    : x.desktop === key));

  async function act(key, payload, title, rows, ok, kind) {
    const c = ctl[key];
    c.msg.replaceChildren();
    delete c.msg.dataset.said;
    DESK_MSG.delete(key);
    if (!(await confirmDialog(title, rows, ok, kind))) return;
    try {
      const r = await post("/api/desktop", {...payload, confirm: true});
      // A passed Check is good for one start
      if (key in DESK_DRY) DESK_DRY[key] = null;
      DESK_MSG.set(key, {id: r.launch.id, label: r.launch.label});
      delete c.msg.dataset.said;
      c.msg.replaceChildren(startedNote(r.launch.label, r.launch.id, items));
      await poll();
      // The pressed button stays disabled while it runs, so focus Disconnect or the result line
      (c.extra.querySelector("button") || c.msg).focus({preventScroll: true});
    } catch (e) {
      c.msg.replaceChildren(errorBlock("Could not start this.", e.message || String(e)));
      // A refused Start or Apply (a Check older than the server's 30 minutes, or a launch of the same kind) needs a
      // new Check
      if (key in DESK_DRY && DESK_DRY[key]) { DESK_DRY[key] = null; syncRows(seen.mine, seen.read); }
    }
    c.msg.scrollIntoView({block: "nearest"});
  }
  function disconnect(key, x) {
    return h("button", {type: "button", class: "danger", "data-id": x.id, title: x.desktop === "app"
      ? "Closes the proxy and the SSM port forward; the app keeps running on the workbench" : "Ends the SSM port forward", onclick: async () => {
      try { await post("/api/launch/stop", {id: x.id}); await poll(); } catch (e) {
        ctl[key].msg.replaceChildren(errorBlock("Could not disconnect.", e.message || String(e)));
      }
    }}, "Disconnect");
  }
  // A running launch disables its row's button. A connection adds Disconnect and an app's APP_URL
  function syncRows(mine, read = true) {   // read: mine is from /api/launches (false on the first, empty call)
    seen.mine = mine;
    seen.read = read;
    for (const a of ROWS) {
      const app = deskApp(a);
      const l = liveOf(mine, a);
      const twin = app && !l && mine.find((x) => x.exit_code === null && x.desktop === "app" && x.app !== a
        && deskApp(x.app) && deskApp(x.app).port === app.port);
      // Start and Apply also wait for a passed Check (gateWhy)
      const busy = l ? LIVE[a](l) : base[a];
      const why = busy || (a in DESK_DRY ? gateWhy(a) : null) || (twin ? `${deskApp(twin.app).title} is ${twin.app_url ? "open" : "opening"} on ` +
        `127.0.0.1:${app.port} (launch #${twin.id}). Disconnect it first.` : null);
      const c = ctl[a];
      if (c.check) {
        const d = DESK_DRY[a], on = !!d && d.sig === sigOf(a);
        c.check.disabled = !!(busy || holdOf(a) || (on && !d.done));
        // After a pass, Start or Apply is next, so Check becomes the second button
        c.check.className = passed(a) ? "" : "primary";
        if (head.check && a === "start") { head.check.disabled = c.check.disabled; head.check.className = c.check.className; }
        if (a === "start" && startGate.textContent !== (busy ? "" : why || "")) startGate.textContent = busy ? "" : why || "";
        if (a === "start") startGate.classList.toggle("sr-only", startGate.textContent === DESK_GATE.start);
        renderPlan(a);
      }
      c.btn.disabled = !!why;
      if (c.why.textContent !== (why || "")) c.why.textContent = why || "";
      if (head[a]) { head[a].disabled = !!why; if (why) head[a].title = why; else head[a].removeAttribute("title"); }
      // Read-only, or a wait for the Check: the reason is in the title and for screen readers only (the masthead lamp
      // says read-only once)
      const ro = off && !l, waits = !!why && why === DESK_GATE[a];
      c.why.className = ro || waits ? "why sr-only" : "why";
      if (ro) c.btn.title = RO_TITLE; else if (waits) c.btn.title = why; else c.btn.removeAttribute("title");
      // The options go off with the row button, but not while only a Check holds Start: they are what it checks.
      // Read-only, the field stays on: it builds the command's --file
      for (const opt of [a === "start" ? persist : null, a === "ncore" && !off ? fileIn : null].filter(Boolean)) {
        const stop = a === "start" ? busy : why;
        opt.disabled = !!stop;
        if (stop) opt.title = ro ? RO_TITLE : stop; else opt.removeAttribute("title");
      }
      // While ncore_vis is open, the disabled field shows its file. After it ends, the typed value returns
      if (a === "ncore" && l && l.file) {
        if (fileIn.value !== l.file) fileIn.value = l.file;
        fileIn.title = l.file;
        fileIn.dataset.live = "1";
      } else if (a === "ncore" && fileIn.dataset.live) {
        delete fileIn.dataset.live;
        fileIn.value = NCORE_FILE;
      }
      // The result line says how the launch ended: it does not go away without a word
      const m = read && DESK_MSG.get(a), x = m && mine.find((y) => y.id === m.id);
      if (m && !x) DESK_MSG.delete(a);
      if (x) {
        const ok = x.exit_code === null || x.exit_code === 0;
        // The result line also gives the app address, for screen readers
        const at = x.exit_code === null && x.app_url ? ` Open: ${appAt(x.app_url)}.` : "";
        const rest = x.exit_code === null ? ` started, launch #${m.id}.${at}` : ok ? ` finished, launch #${m.id}: Done.`
          : ` finished, launch #${m.id}: Exit ${x.exit_code}.`;
        // The same text is not rebuilt, so the button keeps its focus
        if (c.msg.dataset.said !== m.label + rest) {
          c.msg.dataset.said = m.label + rest;
          c.msg.replaceChildren(note(ok ? "info" : "warn", [code(m.label), rest,
            x.exit_code === 0 ? null : [" ", showOutputButton(items, m.id)]]));
        }
      }
      if (a !== "connect" && !app) continue;
      // Rebuilt only when the launch or the APP_URL changes, so the 3 s redraw keeps the focus
      const key = l ? `${l.id}|${l.app_url || ""}` : "";
      if (c.extra.dataset.key === key) continue;
      const focused = c.extra.contains(document.activeElement) ? document.activeElement : null;
      c.extra.dataset.key = key;
      c.extra.replaceChildren(...(l ? [l.app_url ? appLink(l.app_url, app && app.title) : null, disconnect(a, l)].filter(Boolean) : []));
      if (focused) {
        const same = focused.tagName === "BUTTON" ? c.extra.querySelector("button") : c.extra.querySelector("a");
        (same || (c.btn.disabled ? c.msg : c.btn)).focus({preventScroll: true});
      }
    }
    // Row actions wait with the head's Check and Stop. aria-disabled keeps the focus on the button while its Check runs
    const own = passed("start") && persist.checked ? deskPlanOf(DESK_DRY.start.lines, DESK_DRY.start.code) : null;
    for (const r of rowActs) {
      const l = liveOf(mine, r.key);
      const why = r.key === "stop" ? (ctl.stop.btn.disabled ? ctl.stop.why.textContent || base.stop : null)
        : l ? LIVE.start(l) : base.start || holdOf("start")
          || (DESK_DRY.start && !DESK_DRY.start.done && DESK_DRY.start.sig === sigOf("start") ? "Its check runs." : null)
          || (own ? deskRowWhy(r.x, own) : null);
      for (const b of r.btns) {
        if (why) { b.setAttribute("aria-disabled", "true"); b.title = why; }
        else { b.removeAttribute("aria-disabled"); b.removeAttribute("title"); }
      }
      if (r.why.textContent !== (why || "")) r.why.textContent = why || "";
    }
  }
  async function poll() {
    clearTimeout(LAUNCH_TIMER);
    let r;
    try { r = await api("/api/launches"); } catch (e) { return; }
    const mine = r.launches.filter((x) => x.desktop);
    syncLaunches(launches, mine, items, listMsg);
    if (actionsSec) actionsSec.hidden = !mine.length;
    syncRows(mine);
    // When a launch ends, reload: after Stop, the page must not still say Running
    const ended = [...DESK_LIVE].some((id) => { const x = mine.find((y) => y.id === id); return !x || x.exit_code !== null; });
    // No redraw while the confirm dialog is open: its result would go to a detached row
    if (ended && $("confirm").open && location.hash.startsWith("#/desktop")) { pollAgain(poll); return; }
    // An ended Start or Apply can change an hour limit: read it again
    if ([...DESK_LIVE].some((id) => { const x = mine.find((y) => y.id === id); return !x || (x.exit_code !== null && ["start", "apply"].includes(x.desktop)); })) {
      DESK_LIMITS.at = 0;
    }
    DESK_LIVE.clear();
    // A Check (desktop plan) is not a live launch: its own wait (launchEnd) syncs the page
    for (const x of mine) if (x.exit_code === null && x.desktop !== "plan") DESK_LIVE.add(x.id);
    if (!location.hash.startsWith("#/desktop")) return;
    if (ended) route();
    else if (DESK_LIVE.size) pollAgain(poll);
  }
  // The options reset when the workbenches change: Apply's changes are for the running one, and an old Check was of
  // other workbenches
  const state = `${up.map((x) => x.id).join(" ")}|${kept ? kept.id : ""}`;
  if (DESK_OPTS.state !== state) {
    Object.assign(DESK_OPTS, {state, persist: null, idleOff: false, hours: String(DESK_DEFAULT.hours), changed: {idle: false, hours: false}});
    DESK_DRY.start = DESK_DRY.apply = null;
  }
  const changed = DESK_OPTS.changed;
  const persist = h("input", {type: "checkbox", id: "persist", checked: DESK_OPTS.persist === null ? !!kept : DESK_OPTS.persist});
  // --no-idle-stop and --hours (1-168). The hour limit always stays
  const idleOff = h("input", {type: "checkbox", id: "idle-off", checked: DESK_OPTS.idleOff});
  const hoursIn = h("input", {type: "number", id: "desk-hours", min: "1", max: "168", step: "1", value: DESK_OPTS.hours, class: "num-field"});
  const stopAt = h("p", {class: "field-hint", id: "desk-stop-at", "aria-live": "polite"});
  const hoursOf = () => { const n = Number(hoursIn.value); return Number.isInteger(n) && n >= 1 && n <= 168 ? n : null; };
  const stopText = (apply, own) => deskStopText(hoursOf(), idleOff.checked, apply, own);
  // The hint is for a start. Apply's confirmation gives the time from now
  const syncStop = () => {
    const t = stopText();
    stopAt.textContent = hoursOf() ? `For a new start: ${t.charAt(0).toLowerCase()}${t.slice(1)}` : t;
  };
  // Apply sends only the changed fields: the defaults are not the running desktop's settings, so an untouched field
  // must not reset them. A change locks Start and Apply until a new Check passes
  const optsChanged = () => { syncStop(); syncRows(seen.mine, seen.read); };
  persist.addEventListener("change", () => { DESK_OPTS.persist = persist.checked; optsChanged(); });
  idleOff.addEventListener("change", () => { changed.idle = true; DESK_OPTS.idleOff = idleOff.checked; optsChanged(); });
  hoursIn.addEventListener("input", () => { changed.hours = true; DESK_OPTS.hours = hoursIn.value; optsChanged(); });
  syncStop();
  const limitBody = (apply) => (apply
    ? {...(changed.idle ? {idle_stop: !idleOff.checked} : {}), ...(changed.hours && hoursOf() ? {hours: hoursOf()} : {})}
    : {...(idleOff.checked ? {idle_stop: false} : {}), ...(hoursOf() && hoursOf() !== DESK_DEFAULT.hours ? {hours: hoursOf()} : {})});
  const startBody = () => ({action: "start", persist: persist.checked, ...limitBody(false)});
  const applyBody = () => ({action: "apply", ...limitBody(true)});
  const sigOf = (key) => JSON.stringify(key === "start" ? startBody() : applyBody());
  const passed = (key) => { const x = DESK_DRY[key]; return !!x && x.sig === sigOf(key) && x.done && x.ok; };
  const holdOf = (key) => (!hoursOf() && (key === "start" || changed.hours) ? "Enter whole hours from 1 to 168: the hour limit always stays."
    : key === "apply" && !changed.idle && !changed.hours
      ? "Change Keep running while idle or the hour limit first: Apply sends only what you change." : null);
  const gateWhy = (key) => holdOf(key) || (passed(key) ? null : DESK_GATE[key]);
  // A Check's end syncs the page drawn then, on this address only
  const syncNow = (list) => { if (DESK_SYNC && location.hash.startsWith("#/desktop")) DESK_SYNC(list); };
  async function check(key) {
    const sig = sigOf(key), c = ctl[key];
    c.msg.replaceChildren();
    delete c.msg.dataset.said;
    DESK_MSG.delete(key);
    // Set before the request, so a second press starts no second plan
    const d = DESK_DRY[key] = {sig, id: null, done: false, ok: false, lines: [], code: null, command: null};
    syncNow(false);
    let r;
    try {
      r = await post("/api/desktop", {...(key === "start" ? startBody() : applyBody()), dry_run: true});
    } catch (e) {
      if (DESK_DRY[key] === d) { Object.assign(d, {done: true, error: e.message || String(e)}); syncNow(false); }
      return;
    }
    if (DESK_DRY[key] !== d) return;   // a newer Check took its place
    Object.assign(d, {id: r.launch.id, command: r.plan.command});
    syncNow(true);
    const x = await launchEnd(d.id).catch(() => null);
    if (DESK_DRY[key] !== d) return;
    Object.assign(d, {done: true, ok: !!x && x.exit_code === 0, lines: (x && x.lines) || [], code: x ? x.exit_code : null,
      error: x ? null : "Its output is gone: the UI keeps the last 50 launches. Check again."});
    syncNow(true);
  }
  // Rebuilt only when the Check or its options change, so Copy keeps its focus. tabindex: a row's Start focuses the
  // plan when the launcher starts another workbench
  const planBox = {start: h("div", {class: "desk-plan", "aria-live": "polite", tabindex: -1}),
    apply: h("div", {class: "desk-plan", "aria-live": "polite"})};
  // The stopped workbench that a passed plan starts (its type bills)
  const startsOf = (p) => (p.start && d.desktops.find((x) => x.id === p.start)) || null;
  function planFacts(key, d, p) {
    const n = hoursOf();
    const idWord = (id) => h("span", {class: "nowrap", text: id});   // an instance ID never breaks at its hyphen
    // A visible line each: a row's Start on one focuses here, and its row gives the reason to screen readers only
    const out = key === "start"
      ? [["Starts", p.start ? ["The stopped ", idWord(p.start), ", with its disk and workspace."]
        : `A new workbench${persist.checked ? " that keeps its disk" : ""}.`],
      ["Passes over", p.never.length ? deskPassedOver(p).map(([id, why]) => h("div", {}, idWord(id), `: ${why}`)) : null],
      ["Billed", deskBilled(p, n, startsOf(p), n !== DESK_DEFAULT.hours)
        || (p.start && n === DESK_DEFAULT.hours ? "Up to its own hour limit." : `Up to ${n} h.`)]]
      : [["Applies", p.apply ? [prose(`${p.apply.what} to `), idWord(p.apply.id), "."] : null],
        ["Billed", changed.hours ? `Up to ${n} h more of ${up.map((x) => x.type).join(", ")}, from now.`
          : `As before, until its hour limit${first && deskUntil(first.id) ? ` (${deskUntil(first.id)})` : ""}.`]];
    return [["Command", copyCmd(d.command)], ...out.filter((x) => x && x[1])];
  }
  function renderPlan(key) {
    const box = planBox[key], d = DESK_DRY[key], same = !!d && d.sig === sigOf(key);
    const sig = same ? `${d.id}|${d.done}|${d.ok}|${d.error || ""}` : "";
    if (box.dataset.key === sig) return;
    box.dataset.key = sig;
    if (!same) { box.replaceChildren(); return; }
    const output = () => (d.lines.length ? h("details", {class: "disclosure", "data-key": `desk-plan-${key}`},
      h("summary", {text: "Check output"}), h("pre", {text: mask(d.lines.join("\n"))})) : null);
    if (d.error) { box.replaceChildren(errorBlock("Could not run the check.", d.error)); return; }
    if (!d.done) { box.replaceChildren(status("running", "Check running: the plan of desktop launch, which starts nothing")); return; }
    const p = deskPlanOf(d.lines, d.code);
    box.replaceChildren(...(p.ok ? [status("ok", `Check passed. ${key === "start" ? "Start" : "Apply"} is unlocked.`), kv(planFacts(key, d, p)), output()]
      : [errorBlock("The check did not pass. Nothing was started.", p.why), output()]).filter(Boolean));
  }
  const fileIn = h("input", {type: "text", id: "ncore-file", value: NCORE_FILE, spellcheck: "false",
    autocomplete: "off", placeholder: "/mnt/runs/stage=<dir>/dt=<dt>/run_id=<run>/…/pai_<clip>.json", "aria-describedby": "ncore-file-hint"});
  const fileHint = h("p", {class: "field-hint", id: "ncore-file-hint"}, "An NCore component group under ", code("/mnt/runs"),
    " or ", code("/mnt/cache"), ".");
  const fileErr = h("p", {class: "field-error", id: "ncore-file-error", hidden: true});
  fileIn.addEventListener("input", () => { NCORE_FILE = fileIn.value.trim(); if (!fileErr.hidden) checkFile(); });
  // Format check of the field (the server and the script check it too)
  function checkFile() {
    const v = fileIn.value.trim();
    const text = !v ? "Enter the path of an NCore component group (pai_<clip>.json)."
      : !appFileOk(v) ? "Use a path under /mnt/runs or /mnt/cache that ends in .json, with letters, digits and ._/@+=- only (no ..)." : "";
    fileErr.hidden = !text;
    fileErr.replaceChildren(...(text ? [mark("caution"), h("span", {}, prose(text))] : []));
    if (text) { fileIn.setAttribute("aria-invalid", "true"); fileIn.setAttribute("aria-describedby", "ncore-file-error ncore-file-hint"); }
    else { fileIn.removeAttribute("aria-invalid"); fileIn.setAttribute("aria-describedby", "ncore-file-hint"); }
    return text ? null : v;
  }
  // Start, Connect and Stop are mainly head buttons: their result lines and Disconnect show below the head
  const HEAD_ROWS = new Set(["start", "connect", "stop"]);
  // checkLabel: the row's Check before its button
  const control = (id, btn, checkLabel) => {
    const chk = checkLabel ? h("button", {type: "button", class: "primary", onclick: () => check(id)}, checkLabel) : null;
    ctl[id] = {btn, check: chk, why: h("span", {class: "why", id: `desktop-${id}-why`}), extra: h("span", {class: "row-extra"}),
      msg: h("div", {class: "msg", id: `desktop-${id}-msg`, "aria-live": "polite", tabindex: -1})};
    btn.setAttribute("aria-describedby", `desktop-${id}-why`);
    return h("div", {class: "actions"}, chk, btn, HEAD_ROWS.has(id) ? null : ctl[id].extra, ctl[id].why);
  };
  // The ⓘ at the row head explains the row. The row shows only the actions
  const row = (id, title, text, ...kids) => h("div", {class: `drow${id === action ? " selected" : ""}`, id: `desktop-${id}`},
    h("div", {class: "drow-head"}, h("h3", {text: title}), infoButton(`About ${/^[A-Z][a-z]+$/.test(title) ? title.toLowerCase() : title}`,
      ...text)),
    h("div", {class: "drow-body"}, ...kids, HEAD_ROWS.has(id) ? null : ctl[id].msg));
  const startCtl = control("start", h("button", {type: "button", class: "billed",
    onclick: () => { const dd = DESK_DRY.start; if (!passed("start")) return;
      const p = deskPlanOf(dd.lines, dd.code), n = hoursOf(), sent = n !== DESK_DEFAULT.hours, own = !!p.start && !sent;
      // Billed and Stops name the same limit: a kept workbench started without --hours keeps its own (own)
      act("start", startBody(), "Start a billed GPU workbench?", [
        ["Runs", h("code", {}, cmdWords(dd.command))],
        // The workbench that the launcher chose, else the stopped one that stays
        ...(p.start ? [["Workbench", `Starts the stopped ${p.start}; its disk and workspace are kept.`]]
          : kept ? [["Workbench", `Launches a new one${persist.checked ? " that keeps its disk" : ""}; the stopped ${kept.id} ` +
            "stays, and its disk is still billed."]] : []),
        ["Billed", prose(deskBilled(p, n, startsOf(p), sent) || (own ? "Up to its own hour limit." : `Up to ${n} h.`))],
        costRow(),
        ["Stops", stopText(false, own)],
        ["Disk", persist.checked ? "Kept when it stops; the disk is billed while stopped."
          : "Deleted with the instance when it stops; the workspace is saved to desktop/workspace/ in the artifacts bucket first."]],
      "Start workbench", "billed"); }}, "Start workbench"), "Check plan");
  ctl.start.btn.setAttribute("aria-describedby", "desktop-billed desktop-start-why");
  // A row's Start: Keep the disk on, a Check, then Start workbench for this workbench only. If the plan starts another,
  // the focus goes to the plan
  async function startRow(x) {
    if (!persist.checked) { persist.checked = true; DESK_OPTS.persist = true; optsChanged(); }
    if (!passed("start")) await check("start");
    const dd = DESK_DRY.start;
    if (!ctl.start.btn.isConnected || $("confirm").open || !dd || !dd.done) return;
    if (passed("start") && !ctl.start.btn.disabled && deskPlanOf(dd.lines, dd.code).start === x.id) {
      ctl.start.btn.click();
      return;
    }
    if (planBox.start.isConnected && planBox.start.childElementCount) {
      planBox.start.focus({preventScroll: true});
      planBox.start.scrollIntoView({block: "nearest"});
    }
  }
  const applyCtl = control("apply", h("button", {type: "button", class: "billed",
    onclick: () => { const dd = DESK_DRY.apply; if (!passed("apply")) return;
      act("apply", applyBody(), "Change the running workbench's limits?", [
        ["Runs", h("code", {}, cmdWords(dd.command))],
        ["Workbench", up.map((x) => h("div", {}, code(x.id), ` (${x.type})`))],
        ["Applies", prose("Over SSM Run Command, as root; the hour limit counts from now. The hard limit always stays.")],
        ["Stops", changed.hours ? stopText(true) : "At its hour limit, which stays as it is."],
        ["Billed", prose(changed.hours ? `Up to ${hoursOf()} h more of ${up.map((x) => x.type).join(", ")}, from now.`
          : "As before, until its hour limit.")], costRow()],
      "Apply limits", "billed"); }}, "Apply to the running workbench"), "Check limits");
  const connectCtl = control("connect", h("button", {type: "button",
    onclick: () => act("connect", {action: "connect"}, "Connect to the workbench?", [["Runs", code(cli("desktop connect"))],
      ["Opens", "An SSM port forward on localhost:8443, then the DCV page in your browser."],
      ["Billing", prose(keepsBilling(first ? deskUntil(first.id) : null, true, "the DCV tab"))]],
    "Connect", "primary")}, "Connect"));
  const sw = stopWords(up);
  const stopCtl = control("stop", h("button", {type: "button", class: "danger",
    onclick: () => act("stop", {action: "stop"}, sw.title, [
      ["Runs", code(cli("desktop stop"))],
      ["Workbench", up.map((x) => h("div", {}, code(x.id), ` (${x.type}): ${x.persistent ? "persistent, so it stops and keeps its disk"
        : "terminated"}`))],
      ["Disk", sw.disk.map((t) => h("div", {}, prose(t)))]], sw.ok, "danger")}, sw.ok));
  const appCtl = (a) => control(a.id, h("button", {type: "button", onclick: () => {
    const file = a.file ? checkFile() : "";
    if (file === null) { fileIn.focus({preventScroll: true}); return; }
    act(a.id, {action: "app", app: a.id, ...(a.file ? {file} : {})}, appTitle(a), appConfirmRows(a, file, first ? deskUntil(first.id) : null),
      `Open ${a.title}`, "primary");
  }}, `Open ${a.title}`));
  const appAbout = (a) => [h("p", {}, "Runs ", code(cli(`desktop app ${a.id}`)), `: ${a.about}`),
    h("p", {}, prose(`It opens in your browser through an SSM port forward and a guarded proxy on 127.0.0.1:${a.port}, ` +
      "and keeps running on the workbench after Disconnect. The data is confidential: keep it on this screen. While it is " +
      "open, anything on this computer can reach the port (the app has no login)."))];
  // Read-only: the command line instead of the disabled button
  const appCmd = (a) => {
    const box = h("div", {class: "cmds"});
    const set = () => box.replaceChildren(copyCmd(appCommand(a, NCORE_FILE, true)));
    if (a.file) fileIn.addEventListener("input", set);
    set();
    return box;
  };
  const appRows = DESK_APPS.map((a) => {
    const ctlEl = appCtl(a);
    return row(a.id, a.title, appAbout(a), a.file ? h("div", {class: "field-wrap path-field"},
      h("label", {class: "field", for: "ncore-file"}, "Component group", fileIn), fileHint, fileErr) : null, off ? appCmd(a) : ctlEl);
  });
  // A head button clicks its row button, so it gets the same Check or confirmation
  const headBtn = (key, label, cls) => {
    head[key] = h("button", {type: "button", class: cls, onclick: () => { if (!ctl[key].btn.disabled) ctl[key].btn.click(); }}, label);
    return head[key];
  };
  const headCheck = () => {
    head.check = h("button", {type: "button", class: "primary", "aria-describedby": "desktop-start-gate",
      onclick: () => { if (!ctl.start.check.disabled) ctl.start.check.click(); }}, "Check plan");
    return head.check;
  };
  // Read-only: the terminal commands instead of the buttons. The ⓘ says why: a screen reader cannot read a disabled
  // button's title
  const roWhy = infoButton("Why this page does not start it", readOnlyBody());
  const roCmds = running ? [["Connect from your terminal (a port forward to the workbench):", cliCopy("desktop connect")],
    ["Stop it (billing stops; the disk stays with --persist):", cliCopy("desktop stop")]]
    : kept ? [[`Start the stopped workbench ${kept.id} from your terminal (its disk and workspace are kept; billed while ` +
      "it runs):", cliCopy(launchWords)]]
      : [["Start one from your terminal (billed while it runs; --persist keeps its disk when it stops):", cliCopy("desktop launch")]];
  const headActions = off ? [h("div", {class: "cmds head-cmds"}, roCmds.map(([say, c], i) => [h("p", {class: "cmd-say"}, prose(say),
    i === roCmds.length - 1 ? roWhy : null), copyCmd(c)]))]
    : running ? [headBtn("connect", "Connect", "primary"), headBtn("stop", sw.ok, "danger")]
      : [headBtn("start", "Start workbench", "billed"), headCheck()];
  if (head.start) head.start.setAttribute("aria-describedby", "desktop-billed desktop-start-gate");
  // The billed cue of every Start workbench, for screen readers
  const billedSay = h("span", {class: "sr-only", id: "desktop-billed", text: DESK_BILLED});
  const headOut = h("div", {class: "desk-head-out"}, [...HEAD_ROWS].map((k) => [ctl[k].extra, ctl[k].msg]),
    off ? null : billedSay, off || running ? null : [startGate, planBox.start]);
  syncRows([], false);
  DESK_SYNC = (list) => { syncRows(seen.mine, seen.read); if (list) poll(); };
  const para = (...xs) => h("p", {}, xs);
  actionsSec = section("Workbench actions", {note: "this session", cls: "launches"}, listMsg, launches);
  actionsSec.hidden = !launches.querySelector(".launch-item");
  render(crumbs(["Overview", "#/"], ["GPU workbench"]),
    pageHeader("GPU workbench", {status: headState, actions: headActions, links: CONFIG.vew_url ? ext(CONFIG.vew_url,
      "Open Virtual Engineering Workbench", "Opens the Virtual Engineering Workbench in a new tab (pai.toml [ui] vew_url)")
      : null}), headOut,
    section("Workbenches", {count: d.desktops.length, tools: [ext(d.console, "EC2 console")]}, list),
    // A closed disclosure, since the head has the same actions. Read-only has none: it would hold only disabled buttons
    h("div", {class: "split"}, h("div", {class: "desk-ops"}, off ? null : h("details", {class: "disclosure desk-controls", id: "desktop-controls",
      "data-key": "desk-controls", open: HEAD_ROWS.has(action)}, h("summary", {}, h("span", {class: "record-title",
      text: "Start, connect and stop options"})),
      row("start", "Start", [para("Runs ", code(cli("desktop launch")), " and waits until it is ready. Billed while it runs; it ",
        "stops itself after its idle minutes (", code("--idle-minutes"), ") without a connection and at its hour limit (",
        code("--hours"), ")."),
      para("Keep the disk (", code("--persist"), ") starts the stopped persistent workbench, or launches an On-Demand one whose disk is ",
        "kept. The disk is billed while it is stopped."),
      para("Check plan runs the plan of ", code(cli("desktop launch")), " for these options, which starts nothing: what ",
        "starts and what it bills. Start unlocks when that check passes; a change of an option needs a new check. Apply to a ",
        "running workbench has its own check (Check limits).")],
      h("div", {class: "check"}, persist, h("label", {class: "check-label", for: "persist"}, "Keep the disk when it stops (",
        code("--persist"), ")")),
      h("div", {class: "check"}, idleOff, h("label", {class: "check-label", for: "idle-off"}, "Keep running while idle (",
        code("--no-idle-stop"), "; the hour limit stays)")),
      // One span: the flex-column label would put each part on a line of its own
      h("div", {class: "field-wrap"}, h("label", {class: "field", for: "desk-hours"},
        h("span", {}, "Hour limit (", code("--hours"), ", 1-168)"), hoursIn), stopAt),
      startCtl, applyCtl, planBox.apply, ctl.apply.msg),
      row("connect", "Connect", [para("Runs ", code(cli("desktop connect")), ": an SSM port forward to localhost:8443, then the DCV ",
        "page opens in your browser with this launch's token. The token is not shown here. Disconnect ends it.")], connectCtl),
      row("stop", "Stop", [para("Runs ", code(cli("desktop stop")), ". A persistent workbench stops and keeps its disk; any other is ",
        "terminated. The workspace is saved first.")], stopCtl)),
    // The apps need a running workbench: while none runs, they go in a closed disclosure
    section("Apps", {id: "desktop-apps", selected: action === "apps"}, running || action === "apps" ? appRows
      : [h("p", {class: "empty-text", text: "The apps open on a running workbench."}),
        h("details", {class: "disclosure", "data-key": "desk-apps"}, h("summary", {text: `The ${plural(appRows.length, "app")}`}), appRows)]),
    // The setup state and what a kept disk costs (a read, in both modes)
    h("div", {class: "desk-status"}, h("div", {class: "actions"}, statusBtn), statusOut)),
    actionsSec));
  renderDetail(
    factsPanel("Workbench facts", [
      ["Running", up.length ? up.map((x) => h("div", {}, code(x.id), ` (${x.type})`)) : none("None")], ...deskFacts()]),
    // Every command of the page, in both modes (the repeats are on purpose)
    commandsGroup([["Start the workbench", cli(launchWords)], ["Connect: a port forward, then the DCV page", cli("desktop connect")],
      ...DESK_APPS.map((a) => [`Open ${a.title} in your browser (a port forward to the workbench)`, appCommand(a, NCORE_FILE)]),
      ["The CVAT password", cli("desktop password --cvat")], ["Stop it (a persistent workbench keeps its disk)", cli("desktop stop")]]));
  // With nothing running, Connect also leads to the start command
  if (off && HEAD_ROWS.has(action)) {
    DESK_CMD = cliCopy({start: launchWords, connect: running ? "desktop connect" : launchWords, stop: "desktop stop"}[action]);
  }
  const sel = action && !(off && HEAD_ROWS.has(action)) ? $(`desktop-${action}`) : null;
  if (sel) sel.scrollIntoView({block: "nearest"});
  await poll();
}

// --- Readiness checks (Checks in the ☰ menu: setup / preflight / status / smoke) -------------------------------------
// All checks are read-only (bin/lib/checks.sh). The server runs one at a time and adds the fixes
// (pipeline_cli/ui/checks.py). This page sends only a name. A fix that writes is a command to copy, never a button
// about, calls: its Check facts lines. net: it invokes the PreflightCheck Lambda (bin/lib/net_check.sh). needs: its
// exit 2 reason. nothing: its exit 10 reason
const CHECKS = [
  {id: "setup", script: "bin/setup.sh", lead: "First-time setup, feature by feature",
    about: ["Each feature in setup order, with the next command to copy.", "A feature waits for the one it needs."],
    calls: ["Describe, list, get and head."], net: true, needs: "No aws CLI, python3, valid credentials or region."},
  {id: "preflight", script: "bin/preflight.sh", lead: "Before you deploy or launch",
    about: ["What a deploy or a launch needs, in the account and on this computer."],
    calls: ["Describe, list, get and head."], net: true},
  {id: "status", script: "bin/status.sh", lead: "What is deployed and billing",
    about: ["Stacks and what bills now, in each region.", "What bills is a warning.",
      "A stack in a failed state or a failed read does not pass.", "A failed HyperPod read is a warning: its billing is unknown."],
    calls: ["Describe, list and get."], nothing: "Nothing is deployed or billing, or every check warned or was skipped."},
  {id: "smoke", script: "bin/smoke.sh", lead: "After a deploy",
    about: ["That the resources of each deployed stack answer.", "A stack that is not deployed is skipped."],
    calls: ["Describe, list, get and head."]}];
const factLines = (xs) => h("span", {class: "chk-lines"}, xs.map((x) => h("span", {}, x)));
const checkOf = (id) => CHECKS.find((c) => c.id === id);
// A check that said no did not pass (⊘). One that could not run or complete failed (×)
const CHECK_LEVEL = {PASS: ["ok", "Pass"], WARN: ["caution", "Warning"], FAIL: ["negative", "Did not pass"],
  SKIP: ["idle", "Skipped"], ERROR: ["failed", "Cannot run"]};
const CHECK_OUTCOME = {running: ["running", "Running"], passed: ["ok", "Passed"], warnings: ["caution", "Passed with warnings"],
  nothing: ["idle", "Nothing checked"], failed: ["negative", "Did not pass"], precondition: ["failed", "Could not run"],
  usage: ["failed", "Could not run"], timeout: ["failed", "Timed out"], error: ["failed", "Could not start"],
  other: ["failed", "Ended"]};
const outcomeOf = (r) => (r ? CHECK_OUTCOME[r.outcome] || CHECK_OUTCOME.other : ["idle", "Not run yet"]);
// The results whose mark says what the exit code means (no Exit line under it)
const CHECK_MARKED = ["passed", "warnings", "failed"];
// The results that home's Set-up row shows
const CHECK_BAD = ["failed", "precondition", "usage", "timeout", "error", "other"];
// In words: 64/85 beside Did not pass read as 64 that did not pass
const passOf = (pass, total) => h("span", {class: "chk-of"}, `${pass} of ${total} passed`);
const countsTotal = (c) => ["pass", "warn", "skip", "fail"].reduce((n, k) => n + ((c && c[k]) || 0), 0);
// A group's lamp: the worst level of its lines
function groupLamp(xs) {
  const has = (...ls) => xs.some((x) => ls.includes(x.level));
  const el = has("ERROR") ? status("failed", "Failed") : has("FAIL") ? status("negative", "Did not pass")
    : has("WARN") ? status("caution", "Warnings")
    : !xs.length || xs.every((x) => x.level === "SKIP") ? status("idle", "Not run") : status("ok", "Passed");
  el.title = el.textContent;
  return el;
}
let CHECK_LIVE = null;   // the check that the user started: its end is announced

function fixLink([label, href]) {
  // Same form as an outside link, so a row of them lines up
  if (String(href).startsWith("#/")) return link(href, label, "btn quiet");
  let host = "";
  try { host = new URL(href).hostname; } catch (e) { host = ""; }
  return ext(href, label, /(^|\.)console\.aws\.amazon\.com$/.test(host) ? undefined : `Opens ${host} in a new tab`);
}
// setup: a PASS line's command is the next step, and a SKIP line's starts the feature
const fixLabel = (level, setup) => (level === "PASS" ? "Next" : level === "SKIP" ? (setup ? "To use it" : "How to check")
  : level === "WARN" ? "What to do" : "How to fix");
// A fix: text, commands to copy (this page does not run them), links and docs. lines: how many lines share it
function fixBlock(f, level, setup, lines) {
  const docs = f.docs.flatMap((d, i) => [i ? (i === f.docs.length - 1 ? " and " : ", ") : null, prose(d)]);
  const label = `${fixLabel(level, setup)}${lines > 1 ? ` (${lines} lines)` : ""}`;
  // A copied command runs with the terminal's credentials, so the line names the UI's account and role. The server adds
  // the profile
  const aws = f.commands.some((x) => { const c = x.replace(/^AWS_PROFILE=\S+ /, ""); return /^(aws|npx) /.test(c) || isCmd(c); });
  const as = HEALTH && HEALTH.account_masked ? ` (account ${HEALTH.account_masked}${HEALTH.role ? `, role ${HEALTH.role}` : ""})` : "";
  return h("div", {class: "fix"}, h("p", {class: "fix-label", text: label}),
    f.text ? h("p", {class: "fix-text"}, prose(f.text)) : null,
    f.commands.length ? h("div", {class: "cmds"}, f.commands.map((x) => copyCmd(x))) : null,
    aws ? h("p", {class: "fix-as", text: `Run these with the UI's credentials${as}.`}) : null,
    f.links.length ? h("div", {class: "links"}, f.links.map(fixLink)) : null,
    docs.length ? h("p", {class: "fix-docs"}, "See ", docs, ".") : null);
}
// bare: one of several lines that share one fix (checkRows shows it once)
function checkRow(x, setup, bare) {
  const [k, w] = CHECK_LEVEL[x.level] || ["unknown", x.level];
  return h("div", {class: `chk-row${bare ? "" : " chk-split"} is-${kindOf(k)}`}, h("div", {class: "chk-main"},
    h("span", {class: "chk-status"}, status(k, w)),
    h("div", {class: "chk-body"}, h("p", {class: "chk-msg"}, prose(maskErr(x.message))),
      x.detail.length ? h("div", {class: "chk-detail"}, x.detail.map((l) => h("code", {text: maskErr(l)}))) : null)),
  x.fix && !bare ? h("div", {class: "chk-side"}, fixBlock(x.fix, x.level, setup)) : null);
}
// The same fix: the same text, commands, links, docs and label (a failed and a warned line share How to fix)
const fixKey = (x, setup) => (x.fix ? JSON.stringify([CHECK_NEED.includes(x.level) ? "need" : fixLabel(x.level, setup),
  x.fix.text, x.fix.commands, x.fix.links, x.fix.docs]) : null);
// Lines that share one fix go together, at the place of the first
function fixRuns(xs, setup) {
  const runs = new Map();
  for (const x of xs) {
    const k = fixKey(x, setup);
    if (k) runs.set(k, [...(runs.get(k) || []), x]);
  }
  return xs.flatMap((x) => {
    const run = runs.get(fixKey(x, setup));
    return !run ? [[x]] : run[0] === x ? [run] : [];
  });
}
// The lines of a part: a run's fix shows once, and each line keeps its own text and detail
const checkRows = (xs, setup) => fixRuns(xs, setup).map((run) => (run.length < 2 ? checkRow(run[0], setup)
  : h("div", {class: "chk-row chk-split chk-run"}, h("div", {class: "chk-run-lines"}, run.map((y) => checkRow(y, setup, true))),
    h("div", {class: "chk-side"}, fixBlock(run[0].fix, run[0].level, setup, run.length)))));
// A section with a line that did not pass or warned opens on those lines, the others in a closed part. Any other
// section is closed
const CHECK_NEED = ["FAIL", "WARN"];
const FIX_FIRST = ["ERROR", "FAIL", "WARN", "PASS", "SKIP"];   // the order of the fixes in the Commands group
const CHECK_SAID = [["FAIL", (n) => `${n} did not pass`], ["WARN", (n) => `${n} ${n === 1 ? "warning" : "warnings"}`],
  ["PASS", (n) => `${n} passed`], ["SKIP", (n) => `${n} skipped`]];
// A result's counts in the same words, for the end announcement and home's Setup row. levels: only these counts
const checkCounts = (c, levels) => CHECK_SAID.filter(([l]) => (!levels || levels.includes(l)) && c && c[l.toLowerCase()])
  .map(([l, say]) => say(c[l.toLowerCase()])).join(", ");
// The open-part key names whether lines need a look, so a section that gets one in a new run opens even where an
// earlier run left it closed
function groupParts(title, checks) {
  const need = checks.filter((x) => CHECK_NEED.includes(x.level))
    .sort((a, b) => CHECK_NEED.indexOf(a.level) - CHECK_NEED.indexOf(b.level));
  const said = CHECK_SAID.map(([l, say]) => [checks.filter((x) => x.level === l).length, say]).filter(([n]) => n)
    .map(([n, say]) => say(n));
  return {need, rest: checks.filter((x) => !CHECK_NEED.includes(x.level)), said, open: need.length > 0,
    key: `${need.length ? "chk-need" : "chk-more"}|${title}`};
}
// Whether a line of the result did not pass or warned (then the sections are one column)
const needsLook = (sections) => sections.some((s) => s.checks.some((x) => CHECK_NEED.includes(x.level)));
function checkSection(s, setup) {
  const title = maskErr(s.title) || "Checks";
  const {need, rest, said, open, key} = groupParts(title, s.checks);
  // No passed of total here: the words say the same
  const head = [h("span", {class: "chk-fold-lamp"}, groupLamp(s.checks)), h("span", {class: "chk-fold-text"},
    h("span", {class: "chk-fold-title", text: title}),
    said.length ? [" ", h("span", {class: "chk-fold-said"}, said.flatMap((x, i) => [i ? " · " : null, h("span", {text: x})]))] : null)];
  if (!s.checks.length && !s.notes.length) return h("p", {class: "chk-sec chk-fold is-line"}, head);
  const notes = s.notes.length ? h("div", {class: "chk-detail chk-notes"}, s.notes.map((l) => h("code", {text: maskErr(l)}))) : null;
  if (!open) return h("details", {class: "chk-sec chk-fold", "data-key": key}, h("summary", {}, head), checkRows(rest, setup), notes);
  const has = (l) => rest.some((x) => x.level === l);
  return h("details", {class: "chk-sec chk-fold", "data-key": key, open: true}, h("summary", {}, head),
    checkRows(need, setup),
    rest.length ? h("details", {class: "chk-rest", "data-key": `chk-rest|${title}`},
      h("summary", {text: has("PASS") && has("SKIP") ? "Passed and skipped" : has("PASS") ? "Passed" : "Skipped"}),
      checkRows(rest, setup)) : null,
    notes);
}
// Setup's order is the order to set up. Two columns (the first half on the left), so a section that opens moves only
// its own column. one: a section needs a look, so one column with each fix on the right
function checkGroups(xs, one) {
  const half = one ? xs.length : Math.ceil(xs.length / 2);
  return h("div", {class: `chk-groups${one ? " is-one" : ""}`}, h("div", {class: "chk-col"}, xs.slice(0, half)),
    xs.length > half ? h("div", {class: "chk-col"}, xs.slice(half)) : null);
}
// The raw output in the viewer (the server masks tokens and account IDs). running: each redraw updates the open viewer
// (OUT_LIVE)
function showOutput(title, text, lines, running) {
  const dlg = $("viewer"), body = $("viewer-body");
  if (!dlg.open) rememberOpener();
  $("viewer-title").textContent = title;
  $("viewer-title").title = title;
  $("viewer-title").classList.remove("is-words");
  $("viewer-meta").textContent = `${plural(lines, "line")}${running ? " so far" : ""}`;
  $("viewer-tail").hidden = true;
  body.classList.remove("media");
  for (const [k, v] of [["tabindex", "0"], ["role", "region"], ["aria-label", `Output of ${title}`]]) body.setAttribute(k, v);
  const was = dlg.open ? [body.scrollTop, body.scrollHeight - body.clientHeight - body.scrollTop < 8] : null;
  // The same text is not touched, so the selection stays. The scroll position, or the end, stays
  const t = maskErr(text) || "(no output)";
  const pre = body.querySelector(":scope > pre");
  if (was && pre && pre.textContent === t) return;
  body.replaceChildren(h("pre", {text: t}));
  if (!dlg.open) dlg.showModal();
  body.scrollTop = !was ? 0 : was[1] ? body.scrollHeight : was[0];
}

let CHECK_SIG = null;   // key of the last Checks content: the same key does not rebuild
async function viewChecks(id) {
  // An unknown check name still shows Checks, never another page under a #/checks address
  if (id && !checkOf(id)) {
    render(crumbs(["Overview", "#/"], ["Checks"]), pageHeader("Checks", {explain: "page:checks"}),
      h("nav", {class: "chk-pick", "aria-label": "Checks"}, CHECKS.map((c) => h("a", {href: `#/checks/${c.id}`, class: "chk-tab"},
        h("span", {class: "chk-tab-name", text: c.lead}), h("code", {class: "chk-tab-lead", text: cli(c.id)})))),
      errorBlock(`No check named ${id}.`, null, `Pick one of the four checks above: ${CHECKS.map((c) => c.id).join(", ")}.`));
    renderDetail(commandsGroup(CHECKS.map((c) => [c.lead, cli(c.id)])));
    return;
  }
  const d = await api("/api/checks");
  // Without a tab: setup if it has not run in this session, else preflight
  const cur = checkOf(id || (d.checks.setup || d.running === "setup" ? "preflight" : "setup"));
  const r = d.checks[cur.id];
  const busy = d.running;
  const [k, w] = outcomeOf(r);
  // Announce the end of the user's check once
  if (CHECK_LIVE && busy !== CHECK_LIVE) {
    const x = d.checks[CHECK_LIVE];
    if (x) announce(`${cli(CHECK_LIVE)} finished: ${outcomeOf(x)[1]}${checkCounts(x.counts) ? `, ${checkCounts(x.counts)}` : ""}.`);
    CHECK_LIVE = null;
  }
  const name = cli(cur.id);
  if (r && OUT_LIVE === cur.id && $("viewer").open) showOutput(name, r.text, r.lines, r.state === "running");
  // Reload every 2 s while a check runs. No change: update only the elapsed time
  const sig = JSON.stringify([location.hash, CONFIG.operate, Object.entries(d.checks).map(([n, x]) =>
    [n, x && [x.state, x.lines, x.exit_code, x.finished]]), busy]);
  const same = sig === CHECK_SIG && $("view").querySelector(".chk-pick");
  CHECK_SIG = sig;
  if (same) {
    const t = $("view").querySelector("#check-time");
    if (t && r && r.state === "running") t.textContent = soFar(r.started);
    if (busy && location.hash.startsWith("#/checks")) again(2000);
    return;
  }
  const pick = h("nav", {class: "chk-pick", "aria-label": "Checks"}, CHECKS.map((c) => {
    const [kk, ww] = busy === c.id ? CHECK_OUTCOME.running : outcomeOf(d.checks[c.id]);
    const x = d.checks[c.id];
    const total = x ? countsTotal(x.counts) : 0;
    return h("a", {href: `#/checks/${c.id}`, class: "chk-tab", "aria-current": c.id === cur.id ? "page" : null},
      h("span", {class: "chk-tab-name", text: c.lead}), h("code", {class: "chk-tab-lead", text: cli(c.id)}),
      h("span", {class: "chk-tab-state"}, busy === c.id || x ? status(kk, ww) : status("idle", "Not run yet"),
        total ? passOf(x.counts.pass || 0, total) : null));
  }));
  const msg = h("div", {class: "msg", "aria-live": "polite"});
  // Why Run is off: in its title and description only (the running tab says that a check runs)
  const busyWhy = busy ? `${cli(busy)} is running. One check at a time.` : "";
  const why = busy ? h("span", {class: "sr-only", id: "check-why", text: busyWhy}) : null;
  const runBtn = h("button", {type: "button", class: busy ? null : "primary", disabled: !!busy, "aria-describedby": why ? "check-why" : null,
    title: busyWhy || `Runs ${cur.script}: read-only`, onclick: async () => {
      runBtn.disabled = true;
      try {
        await post("/api/checks/run", {name: cur.id});
        CHECK_LIVE = cur.id;
        announce(`${name} started.`);
        route();
      } catch (e) {
        runBtn.disabled = false;
        msg.replaceChildren(errorBlock(`Could not start ${name}.`, e.message || String(e), nextFor(e.message, e.status)));
      }
    }}, `Run ${name}`);
  const outBtn = r ? h("button", {type: "button", class: "quiet", title: "The script's output as it printed it", "data-key": "check-output",
    onclick: () => { setOutLive(cur.id); showOutput(name, r.text, r.lines, r.state === "running"); }}, "Output") : null;
  const time = !r ? null : r.state === "running" ? h("span", {class: "context", id: "check-time", text: soFar(r.started)})
    : h("span", {class: "context"}, timeEl(r.finished), r.finished ? `, took ${between(r.started, r.finished)}` : "");
  // Each count stays whole on a narrow plate
  const total = r ? countsTotal(r.counts) : 0;
  const rest = r ? CHECK_SAID.filter(([l]) => l !== "PASS" && r.counts && r.counts[l.toLowerCase()])
    .map(([l, say]) => [" · ", h("span", {class: "nowrap", text: say(r.counts[l.toLowerCase()])})]) : [];
  const counts = total ? h("span", {class: "chk-counts"}, h("span", {class: "nowrap"}, passOf(r.counts.pass || 0, total)), rest) : null;
  // The summary line only when it is not counts (status's nothing-deployed line)
  const said = r && r.summary && !/^\d+ pass, /.test(r.summary) ? maskErr(sentence(r.summary)) : "";
  // The exit code's meaning, only where the mark does not say it
  const meant = r ? [CHECK_MARKED.includes(r.outcome) ? "" : r.meaning, said].filter(Boolean).join(" ") : "";
  // The tab and Run name the command: in the sentence, prose would take "<cli> setup only" as one command
  const body = !r ? [empty("Not run since the UI started. It only reads and takes about a minute.")]
    : [h("div", {class: "chk-result"}, status(k, w, {lg: true}), counts, time),
      meant ? h("p", {class: "chk-meaning", text: `${r.exit_code !== null ? `Exit ${r.exit_code}: ` : ""}${meant}`}) : null,
      r.state === "running" ? loading(`Running ${name}… ${plural(r.lines, "line")} so far`) : null,
      // No role=alert: a screen reader would read it on each redraw. announce says the end once
      r.errors.map((x) => h("div", {class: "error"}, h("div", {class: "error-title"}, mark("failed"),
        h("span", {text: `${name} could not run.`})), h("div", {class: "error-msg", text: maskErr(sentence(x.message))}),
        x.fix ? fixBlock(x.fix, x.level) : null)),
      r.notes.length ? h("div", {class: "chk-detail chk-notes"}, r.notes.map((l) => h("code", {text: maskErr(l)}))) : null,
      r.sections.length ? checkGroups(r.sections.map((s) => checkSection(s, cur.id === "setup")), needsLook(r.sections)) : null];
  render(crumbs(["Overview", "#/"], ["Checks"]),
    // page:checks describes all four tabs, so a new user can read what the others do
    pageHeader("Checks", {explain: "page:checks"}),
    pick,
    section("Results", {tools: [outBtn, why, runBtn]}, msg, ...body));
  const regions = CONFIG.region === CONFIG.src_region ? CONFIG.region : `GPU ${CONFIG.region}, data lake ${CONFIG.src_region}`;
  // Named as the other pages' facts, so About this page over it is the panel's only About
  renderDetail(
    // One group: its fact lists look alike
    dgroup("Check facts", {}, facts([["Runs", code(cli(cur.id))], ["Checks", factLines(cur.about)],
      ["Time limit", `${Math.round(d.timeout_s / 60)} min`]]),
    h("details", {class: "disclosure chk-about", "data-key": "chk-about-more"},
      h("summary", {text: "Calls, role, regions and exit codes"}), facts([
      ["Calls", factLines([...cur.calls, ...(cur.net ? ["Lambda invoke, if PhysicalAiAutoBase is deployed: its in-account " +
        "check tests the network, the HF token and the NGC key."] : []), "Creates and changes nothing."])],
      ["Secrets", cur.net ? "Their values never reach this computer." : "Their values are never read."],
      ["Role", CONFIG.role || dash()], ["Regions", regions],
      ...(cur.id === "preflight" ? [["HF_TOKEN", d.hf_token ? "Set in the shell that started the UI: the licence check uses it."
        : "Not set in the shell that started the UI: no licence check."]] : []),
      ["Output", "Kept in memory until the UI stops."],
      // bin/lib/checks.sh finish and precondition. 10: no pass and no failed line, and status's own 10
      ["Exit 0", "Passed. Warnings and skips are allowed."], ["Exit 2", cur.needs || "No aws CLI, valid credentials or region."],
      ["Exit 4", "At least one check did not pass."], ["Exit 10", cur.nothing || "Every check warned or was skipped."]]))),
    // Then the shown result's fixes, a failure first (many fixes are reads: no run note)
    commandsGroup([...CHECKS.map((c) => [c.lead, cli(c.id)]), ...(r ? [...r.errors, ...r.sections.flatMap((s) => s.checks)] : [])
      .filter((x) => x.fix && x.fix.commands.length)
      .sort((a, b) => FIX_FIRST.indexOf(a.level) - FIX_FIRST.indexOf(b.level))
      .map((x) => x.fix.commands.map((c, i) => [i ? null : `${fixLabel(x.level, cur.id === "setup")}: ${maskErr(x.message)}`, c]))]));
  if (busy && location.hash.startsWith("#/checks")) again(2000);
}

// --- Shared cache (Cache in the ☰ menu: cache fill builds and the state of each pins/cache.json entry) ---------------
// The page does not read build logs: it links to the console. A fill starts only after a Dry run of the same input
// The deployed tag's caption image is there, but the checkout pins another. Same word as app.py CACHE_IMAGE_DIFFERS
const IMAGE_DIFFERS = "Caption image: checkout differs";
// A runner's condition in a cache entry's used_by, in words (MODE: the launches in backticks after it say which).
// Another key stays as it is
const driverWord = (v) => driverName(String(v).replace(/\*$/, ""));
const USED_IF = {DRIVER: (v) => `with the ${driverWord(v)} driver`, INSTANT_NUREC: () => "with InstantNuRec",
  HARVEST: () => "with asset harvesting", QUALITY_GATE: () => "with its quality gate", MODE: () => ""};
// The search runtime's note in words
const USED_SAY = [[/, containers\/search_runtime\/server\.py reads the stacks\/pins\.py EMBED_TEXT_FILES of this revision\)/,
  "): the text embedding files of this revision"]];
const usedWords = (t) => USED_SAY.reduce((x, [re, w]) => x.replace(re, w), String(t ?? "")).replace(/\brun_([a-z0-9_]+)\.sh((?: [A-Z][A-Z0-9_]*=[^\s,;()]+)*)/g, (m, stem, conds) =>
  [stageWord(stem.replace(/_/g, "-")), ...conds.trim().split(/\s+/).filter(Boolean).map((c) => {
    const [k, v] = c.split("=");
    return USED_IF[k] ? USED_IF[k](v) : `\`${c}\``;
  })].filter(Boolean).join(" "));
// A launch key in words (START_OFFSET_US: Start offset (µs)). The key stays in the field's title and the text lines
const KEY_PARTS = {ID: "ID", IDS: "IDs", URI: "URI", UUID: "UUID", SHA256: "sha256", NUREC: "NuRec", ALPASIM: "AlpaSim",
  ALPAGYM: "AlpaGym", NCORE: "NCore", USDZ: "USDZ", CKPT: "checkpoint", A2E: "Alpamayo (2 Edge)", HF: "Hugging Face", GPU: "GPU",
  GPUS: "GPUs", LLM: "LLM", ONNX: "ONNX", SFT: "SFT", RL: "RL", MV: "multiview", FPS: "FPS", CSV: "CSV", JSON: "JSON",
  MCAP: "MCAP", ROS: "ROS", EC2: "EC2", KL: "KL", LR: "learning rate", VLM: "VLM", CATK: "CATK", DCV: "DCV", CPU: "CPU",
  OPENSCENARIO: "OpenSCENARIO", WIZ: "wizard", NRE: "NRE", WSM: "WSM", OPENPCDET: "OpenPCDet", AUTOLABEL: "auto-label",
  LEN: "length", THRESH: "threshold", ALGO: "algorithm", ARGS: "arguments", REV: "revision", DIMS: "dimensions",
  DIR: "folder", NAV: "navigation", OUT: "output", NUM: "number of", MIN: "minimum", MAX: "maximum", AUX: "auxiliary",
  INIT: "initial", EVAL: "evaluation", EMBED: "embedding"};
// Whole keys whose words the UI uses elsewhere
const KEY_WHOLE = {INSTANT_NUREC: "InstantNuRec", INSTANT_NUREC_MODEL: "InstantNuRec model", NUM_STEPS: "Number of steps"};
const KEY_UNITS = {US: "µs", MS: "ms", S: "s", MIN: "min", GB: "GB", S3: "S3 URI", PCT: "%"};
function keyLabel(k) {
  if (KEY_WHOLE[k]) return KEY_WHOLE[k];
  const ws = String(k).split("_").filter(Boolean);
  const unit = ws.length > 1 && KEY_UNITS[ws[ws.length - 1]];
  const s = (unit ? ws.slice(0, -1) : ws).map((w) => KEY_PARTS[w] || w.toLowerCase()).join(" ");
  return `${s.charAt(0).toUpperCase()}${s.slice(1)}${unit ? ` (${unit})` : ""}`;
}
// A key's flag: the CLI's own name (--samples for ALPAMAYO_SAMPLES)
const flagOf = (k) => (((CONFIG.launch || {}).flags || {})[k]) || `--${String(k).toLowerCase().replace(/_/g, "-")}`;
// What a choice row chooses, by the first key of its group (stages.py one_of and excludes of plain keys)
const PICK_NAME = {CLIPS: "Input", CLIP_ID: "Input", NUREC_RUN: "Scene", SCENE_IDS: "Scene", NUREC_RUNS: "Scenes",
  DRIVER_CKPT_S3: "Driver checkpoint", REWARD: "Reward"};
const pickName = (ks) => ([ks].flat(Infinity).includes("NUREC_RUNS") ? "Scenes" : PICK_NAME[[ks].flat(Infinity)[0]]) || "Choose one";
// What a choice row's Default runs: the runner's own default (run_alpasim.sh, run_alpagym.sh)
const PICK_DEFAULT = {
  alpasim: {SCENE_IDS: "the scenes of AlpaSim's own configuration, NVIDIA's PhysicalAI-AV NuRec scenes (their outputs are "
    + "confidential)", DRIVER_CKPT_S3: "the driver's own weights from the shared cache (the driver is VaVAM unless Driver, under "
    + "More options, names another)"},
  alpagym: {NUREC_RUN: "the scenes of AlpaGym's default experiment (its smoke test), NVIDIA's PhysicalAI-AV NuRec scenes "
    + "(their outputs are confidential)",
    REWARD: "AlpaGym's progress and safety reward (progress_safety)"},
};
// The Input row of a step that reads PhysicalAI-AV clips when no input is set (stages.py HF_REPOS_SOME_INPUTS). pav:
// keys of other PhysicalAI-AV clips (confidential outputs too). own: keys of other data. both: the pav keys are one
// input together (validate_params takes one input)
const INPUT_DEFAULT = {
  autolabel: {says: "a PhysicalAI-AV sample clip (its outputs are confidential)", pav: ["CLIP_ID"],
    pavPick: "picks another PhysicalAI-AV clip", pavSays: "a PhysicalAI-AV clip (its outputs are confidential)",
    own: {DATASET_S3: "your own data", POINTS_S3: "your own data"}, ownPick: "takes your own data"},
  "autolabel-train": {says: "PhysicalAI-AV sample clips to train on and to score (their outputs are confidential)",
    pav: ["TRAIN_CLIPS", "EVAL_CLIPS"], pavPick: "pick other PhysicalAI-AV clips", both: true,
    pavSays: "PhysicalAI-AV clips (their outputs are confidential)",
    own: {DATASET_S3: "your own data", LABELS_S3: "a reviewed label set (its outputs are confidential if it holds "
      + "PhysicalAI-AV frames)"}, ownPick: "takes your own data or a reviewed label set"},
};
// The Backend field's values stay the keys
const BACKEND_WORD = {ec2: "EC2", batch: "AWS Batch", hyperpod: "SageMaker HyperPod"};
const CACHE_STATE = {cached: ["ok", "Cached"], stale: ["caution", "Stale"], missing: ["idle", "Missing"], unknown: ["unknown", "Unknown"],
  differs: ["caution", IMAGE_DIFFERS]};
// A missing entry that runs need is a caution. One that only a pick or its own fill builds is idle
const cacheState = (s, off, need) => (off && s === "missing" ? ["inactive", "Not deployed"]
  : need && s === "missing" ? ["caution", "Missing"] : CACHE_STATE[s] || CACHE_STATE.unknown);
const CACHE_MODE = {writable: "Writable: GPU runs also fill what is missing", "read-only": "Read-only: only cache fill writes"};
// Images: AlpaSim's on the GPU side, the caption image on the data-lake side
const FILL_WORD = {all: "Models and images (--fill all)", models: "Models only (--fill models)",
  image: "Images only (--fill image)", curator: "Curator image only (--fill curator)",
  nurec: "NuRec images only (--fill nurec)", scenario: "Scenario image only (--fill scenario)"};
// Fills run one at a time, over both sides
const fillBuilds = (d) => [...d.builds, ...(d.lake ? d.lake.builds : [])];
const FILL_ST = {mode: "default", picked: null, fill: "all", force: false, dry: null, started: null, run: null};
const FILL_ITEMS = new Map();
let CACHE_SIG = null;
// The stack of each image fill's ECR repository (bin/cache_fill.py REPO_STACK)
const REPO_STACK = {scenario: "PhysicalAiAutoScenario"};
const repoStack = (fill) => REPO_STACK[fill] || "PhysicalAiAutoBase";
const NO_REPO = (fill) => `No ECR repository: deploy ${repoStack(fill)}, then a fill builds it`;
const gbText = (gb) => (gb === null || gb === undefined ? "Not measured" : `About ${gb} GB`);
const rev12 = (r) => String(r || "").slice(0, 12);
// The read-only Fill section's lines. For a caption image that differs, the deploy comes first: a data-lake fill before
// it builds the deployed tag again
function fillSteps(cmds) {
  const at = cmds.findIndex((x) => x.kind === "fill"), dep = cmds.findIndex((x) => x.kind === "deploy");
  if (at < 0) return [];
  const lines = dep >= 0 && cmds[dep + 1] && cmds[dep + 1].kind === "fill" ? [cmds[dep], cmds[dep + 1]] : [cmds[at]];
  return lines.map((x) => ({say: `${x.say}.`, cmd: x.cmd, billed: x.kind === "fill"}));
}

function cacheFillForm(d) {
  // A fill takes the keys of each deployed side
  const ms = [...(d.project ? d.contents.models : []), ...(d.lake && d.lake.project ? d.lake.models : [])];
  const all = ms.map((m) => m.key), defaults = ms.filter((m) => m.default).map((m) => m.key);
  if (FILL_ST.picked === null) FILL_ST.picked = ms.filter((m) => m.state !== "cached").map((m) => m.key);
  let flow = null;
  const sel = (id, value, opts, set) => {
    const el = h("select", {id, "aria-describedby": `${id}-hint`}, opts.map(([v, t]) => h("option", {value: v, text: t})));
    el.value = value;
    el.addEventListener("change", () => { set(el.value); update(); });
    return el;
  };
  const modeSel = sel("cf-models", FILL_ST.mode, [["default", "Default"], ["all", "All"],
    ["pick", "Picked below"]], (v) => { FILL_ST.mode = v; });
  // What to fill comes first, so that All and Default do not read as one choice. Only the confirmation shows --fill
  const fillSel = sel("cf-fill", FILL_ST.fill, Object.entries(FILL_WORD).map(([v, t]) => [v, t.replace(/ \(--fill \w+\)$/, "")]),
    (v) => { FILL_ST.fill = v; });
  // An image fill stops without its ECR repository (bin/cache_fill.py), so its choice is off
  const noRepo = Object.entries({curator: d.contents.curator || [], nurec: d.contents.nurec || [],
    scenario: d.contents.scenario || []}).filter(([, xs]) => xs.some((x) => x.no_repo)).map(([k]) => k);
  // Without PhysicalAiAutoScenario the cache read lists no scenario image (app_ops.py), so an empty list is no_repo
  if (Array.isArray(d.contents.scenario) && !d.contents.scenario.length) noRepo.push("scenario");
  for (const o of fillSel.options) if (noRepo.includes(o.value)) o.disabled = true;
  if (noRepo.includes(FILL_ST.fill)) { FILL_ST.fill = "all"; fillSel.value = "all"; }
  const forceBox = h("input", {type: "checkbox", id: "cf-force", "aria-describedby": "cf-force-hint"});
  forceBox.checked = FILL_ST.force;
  forceBox.addEventListener("change", () => { FILL_ST.force = forceBox.checked; update(); });
  const boxes = ms.map((m) => {
    const box = h("input", {type: "checkbox", id: `cf-key-${m.key}`});
    box.checked = FILL_ST.picked.includes(m.key);
    box.addEventListener("change", () => {
      FILL_ST.picked = all.filter((k) => (k === m.key ? box.checked : FILL_ST.picked.includes(k)));
      update();
    });
    return [box, h("label", {class: "check", for: box.id}, box, h("span", {class: "check-label"}, code(m.key), ` ${gbText(m.approx_gb)}`,
      m.state === "cached" ? "" : `, ${CACHE_STATE[m.state][1].toLowerCase()}`))];
  });
  const image = () => FILL_ST.fill === "image" || FILL_ST.fill === "curator" || FILL_ST.fill === "nurec" ||
    FILL_ST.fill === "scenario";
  // Picked models build no Curator, NuRec or scenario image
  const whole = (r) => r.fill === "all" && (r.models === "default" || r.models === "all");
  const keysOf = () => (image() ? [] : FILL_ST.mode === "all" ? all : FILL_ST.mode === "default" ? defaults : FILL_ST.picked);
  // The Hugging Face download: approx_gb of the manifest, unmeasured ones as a count
  const download = () => {
    // A picked key of a side that went away meanwhile counts as not measured
    const keys = keysOf(), gbOf = (k) => (ms.find((m) => m.key === k) || {}).approx_gb;
    return {keys, gb: keys.reduce((n, k) => n + (gbOf(k) || 0), 0), unmeasured: keys.filter((k) => gbOf(k) == null).length};
  };
  const modelsHint = `Default (${defaults.join(", ")}), every model, or the ones picked below.`;
  const modelsField = formField("Models", "cf-models", modeSel, modelsHint);
  // Only for Picked below: other modes would repeat the Contents table
  const keysBox = h("div", {class: "cache-keys", role: "group", "aria-label": "Models to fill"}, boxes.map(([, l]) => l));
  // A running build disables Start (the server refuses too) until the 10 s reload sees its end
  const busy = fillBuilds(d).find((x) => x.status === "IN_PROGRESS");
  function update() {
    modeSel.disabled = image();
    modelsField.querySelector(".field-hint").textContent = image() ? "Not used: this fill builds an image only." : modelsHint;
    forceBox.disabled = image();
    for (const [box] of boxes) box.disabled = image() || FILL_ST.mode !== "pick";
    keysBox.hidden = image() || FILL_ST.mode !== "pick";
    flow.sync();
  }
  // Image fills take no --models (the request sends the default), and --force applies only to models
  const req = (dryRun) => ({models: image() ? "default" : FILL_ST.mode === "pick" ? FILL_ST.picked.join(",") : FILL_ST.mode,
    fill: FILL_ST.fill, force: !image() && FILL_ST.force, dry_run: dryRun});
  flow = dryRunForm({st: FILL_ST, items: FILL_ITEMS, route: "/api/cache/fill", start: "Start fill", again: "fill",
    what: "the fill", many: "fills", here: "#/cache", mine: (y) => y.cache_fill, req,
    // A running build holds only Start (a Dry run only makes the start-build request)
    blank: () => (!image() && FILL_ST.mode === "pick" && !FILL_ST.picked.length ? "Pick a model to run a dry run." : ""),
    hold: () => (busy ? ["Start waits for ", link(`#/cache/${enc(busy.id)}`, `Build #${busy.number}`), " to end: one fill at a time."]
      : null),
    // Next to a passed Dry run: what bills and downloads, as the confirmation says
    says: () => {
      const {keys, gb, unmeasured} = download();
      return `Start begins a billed CodeBuild build (at most 8 h)${keys.length ? ` that downloads up to about ${gb} GB from ` +
        `Hugging Face${unmeasured ? `, plus ${unmeasured} not measured` : ""}` : ""}.`;
    },
    confirm: (r0) => {
      const {keys, gb, unmeasured} = download();
      // A deployed data-lake side builds in its own region too. Curator, NuRec and scenario fills are GPU-side only
      const gpuOnly = r0.fill === "curator" || r0.fill === "nurec" || r0.fill === "scenario";
      const lake = d.lake && d.lake.project && !gpuOnly;
      // bin/cache_fill.py NUREC_COMPUTE
      const nurecOn = `the NuRec build runs on ${d.contents.nurec_compute}, which has more memory and disk than the project's type`;
      // A whole fill's own builds: the repository exists and ECR lacks an image (bin/cache_fill.py plan_own)
      const has = (xs) => xs.length > 0 && xs.every((x) => !x.no_repo) && xs.some((x) => x.state !== "cached");
      const own = whole(r0) ? [has(d.contents.curator) ? `the Curator image (about ${d.contents.curator_gb} GB)` : null,
        has(d.contents.nurec || []) ? "the NuRec run and tools images from NuRec's source" : null,
        has(d.contents.scenario || []) ? "the scenario preview image" : null].filter(Boolean) : [];
      const nurecOwn = own.length > 0 && has(d.contents.nurec || []);
      return confirmDialog("Start the cache fill?", [["Runs", code(cli("cache fill"))],
        ["Project", [d.project ? buildLink(d.project, d.region) : null, lake ? [d.project ? " and, for the data-lake side, " : "The data-lake side's ",
          buildLink(d.lake.project, d.lake.region)] : null]],
        ["What to fill", FILL_WORD[r0.fill]], keys.length ? ["Models", keys.join(", ")] : null,
        keys.length ? ["Download", `About ${gb} GB from Hugging Face${unmeasured ? `, plus ${unmeasured} not measured` : ""}. ` +
          (r0.force ? "--force downloads the cached ones again." : "Models already in the cache are skipped.")] : null,
        r0.fill === "all" || r0.fill === "image" ? ["Images", "Builds the images that are not in ECR yet: the AlpaSim images" +
          (own.length ? `, and in builds of their own ${listJoin(own)}` : "") +
          (lake ? `${own.length ? "; " : " and, "}on the data-lake side, the caption image` : "")] : null,
        r0.fill === "curator" ? ["Image", `Builds the Curator image if it is not in ECR yet: a build of about ` +
          `${d.contents.curator_gb} GB`] : null,
        r0.fill === "nurec" ? ["Images", "Builds the NuRec run and tools images from NuRec's source at the pinned commit, if " +
          "they are not in ECR yet"] : null,
        r0.fill === "scenario" ? ["Image", "Builds the scenario preview image if it is not in ECR yet"] : null,
        ["Billing", r0.fill === "nurec" ? `Billed to this account: the CodeBuild build's minutes on ${d.contents.nurec_compute} ` +
          "(more memory and disk than the project's type; at most 8 h) and the writes to ECR."
          : r0.fill === "curator" || r0.fill === "scenario"
            ? "Billed to this account: the CodeBuild build's minutes (at most 8 h) and the writes to ECR."
            : "Billed to this account: the CodeBuild minutes (at most 8 h for each build" + (nurecOwn ? `; ${nurecOn}` : "") +
              `), the downloads, and the writes to ${d.writes}.`]].filter(Boolean), "Start fill", "billed");
    },
    // Opens the started build once (the server reads its ID into build_id)
    follow: (run) => {
      if (!run.build_id || FILL_ST.run.shown) return;
      FILL_ST.run.shown = true;
      location.hash = `#/cache/${enc(run.build_id)}`;
    }});
  update();
  return [h("div", {class: "fields fill-fields"},
    formField("What to fill", "cf-fill", fillSel, "Images are built only when ECR does not have them yet. Models and " +
      "images with Default or All models also builds the Curator, NuRec and scenario images; picked models build none of " +
      "them." +
      (noRepo.length ? ` ${listJoin(noRepo.map((k) => FILL_WORD[k].replace(/ \(--fill \w+\)$/, "")))} ` +
        `${noRepo.length > 1 ? "wait" : "waits"} for ${noRepo.length > 1 ? "their" : "its"} ECR repository: deploy ` +
        `${listJoin([...new Set(noRepo.map(repoStack))])}.` : "")),
    modelsField,
    h("div", {class: "field-wrap"}, h("label", {class: "field", for: "cf-force"}, "Force",
      h("span", {class: "check"}, forceBox, h("span", {class: "check-label", text: "Fill cached models again"}))),
    h("p", {class: "field-hint", id: "cf-force-hint", text: "--force. Images are never rebuilt: their tags are immutable."}))),
  keysBox, flow.actions, flow.msg, flow.list];
}

async function viewCache(id) {
  const d = await api("/api/cache", id ? {build: id} : {});
  const b = d.build, c = d.contents, L = d.lake, running = !!b && b.status === "IN_PROGRESS";
  // With only the data-lake side deployed, a fill fills that side alone
  const lakeUp = !!(L && L.project);
  // A running build of either side keeps the 10 s reload on
  const busy = fillBuilds(d).some((x) => x.status === "IN_PROGRESS");
  // A reload that changed nothing updates only the elapsed time
  const sig = JSON.stringify([location.hash, CONFIG.operate, d]);
  const same = sig === CACHE_SIG && $("view").querySelector("#cache-contents");
  CACHE_SIG = sig;
  if (same) {
    const t = $("view").querySelector("#cache-time");
    if (t && running) t.textContent = soFar(b.start);
  } else {
    const keys = (x) => ["MODELS", "FILL", "FORCE"].filter((k) => x.params[k]);
    // The build input as cache fill flags, to paste after cache fill
    const params = (x) => keys(x).filter((k) => k !== "FORCE" || x.params[k] === "1")
      .map((k) => (k === "FORCE" ? "--force" : `--${k.toLowerCase()} ${x.params[k]}`)).join(" ");
    const input = (x) => (keys(x).length ? h("div", {class: "build-input"}, h("div", {class: "build-input-head"},
      h("span", {class: "param-head", text: "Input"}), copyButton(params(x), "Copy", `Copy the build's input as ${cli("cache fill")} takes it`)),
    kv(keys(x).map((k) => [code(k), code(x.params[k])]), "fit")) : null);
    const label = (s) => (d.heads.find((x) => x.side === s) || {label: s}).label;
    // A build names its side and region when it is the data-lake side's or while both sides are deployed
    const lakeBuild = d.side === "lake", named = lakeBuild || (!!d.project && lakeUp);
    const buildBody = !b ? [empty("No builds yet. A fill starts the first one.")]
      : [h("div", {class: "chk-result"}, status(b.lamp, b.word, {lg: true}), b.phase ? h("span", {class: "context", text: `Phase: ${b.phase}`}) : null,
        named ? h("span", {class: "context", text: `${label(d.side)}, ${lakeBuild ? L.region : d.region}`}) : null,
        h("span", {class: "fact-copy build-id"}, code(b.id), copyButton(b.id, "Copy", "Copy the build ID"))),
      timesLine(b.start, b.end, running ? h("span", {id: "cache-time", text: soFar(b.start)}) : between(b.start, b.end) || dash()),
      input(b)];
    const buildTools = b ? [b.logs_url ? ext(b.logs_url, "CloudWatch log") : null, ext(b.build_url, "CodeBuild build")] : null;
    const buildsTable = (list) => table(["Status", "Build", {t: "Started", shrink: true, title: "In UTC"}, {t: "Duration", num: true}, {t: "Input", rest: true, cls: "soft"}],
      list.map((x) => [status(x.lamp, x.word),
        h("a", {href: `#/cache/${enc(x.id)}`, class: "mono", title: x.id, "aria-current": b && x.id === b.id ? "page" : null}, `#${x.number}`),
        // A model list wraps after a comma, so the whole input shows
        utcCell(x.start), x.end ? between(x.start, x.end) : x.status === "IN_PROGRESS" ? soFar(x.start) : dash(),
        params(x) ? mask(params(x)).split(/(?<=,)/).flatMap((p, i) => (i ? [h("wbr"), p] : [p])) : dash()]));
    const recent = d.order.map((s) => [s, s === "lake" ? (L ? L.builds : []) : d.builds])
      .filter(([, list]) => list.some((x) => !b || x.id !== b.id))
      .map(([s, list]) => section(`${label(s)}: recent builds`, {count: list.length}, buildsTable(list)));
    const state = (s, off, need) => status(...cacheState(s, off, need));
    // Narrow: each entry is a block, so its fill command keeps its words together
    const tableOf = (rs) => table(["State", {t: "Entry", grow: true, cls: "wrap"}, {t: "Pinned and size", cls: "wrap"}], rs, {stack: true});
    // A `…` part of used_by is a launch line: code with the CLI's name, so that it can be copied
    const noteParts = (t) => String(t).split(/`([^`]+)`/).map((x, i) => (i % 2 ? code(/^launch /.test(x) ? cli(x) : x) : x));
    // The first note (who uses it) names each runner by its stage and its condition in words (run_alpasim.sh
    // DRIVER=alpamayo1_5*: AlpaSim with the Alpamayo (1.5) driver); the note's title keeps the text of pins/cache.json
    // A list of launch lines in brackets after the stage words ((`launch cosmos3`, `launch cosmos3-auto`)) goes: the
    // words name the stages, and the commands are in Commands
    const noLaunches = (x) => x.replace(/ \((?:`launch [^`]+`(?:, )?)+\)/g, "");
    const two = (top, ...notes) => [h("span", {class: "item-name"}, top),
      ...notes.filter(Boolean).map((t, i) => {
        if (t instanceof Element) return t;
        const w = i ? t : noLaunches(usedWords(t)).replace(/^((?:Default\. )?)([a-z])/, (m, d, c) => d + c.toUpperCase());
        return h("span", {class: "item-note", title: i || usedWords(t) === t ? null : t}, noteParts(w));
      })];
    const also = (xs) => (xs.length ? `Also in the cache: ${xs.join(", ")}` : null);
    // What runs need first. In each: missing, stale, then the rest. Not filled comes last
    const need = {missing: 0, stale: 1, unknown: 2, cached: 3};
    const rank = (x, needed) => (needed ? 0 : 10) + (need[x.state] ?? 2);
    const models = c.models, off = !d.project;
    const nurec = c.nurec || [];
    // One NuRec build makes both images: while one repository is missing, neither image gets built
    const gone = nurec.filter((x) => x.no_repo);
    const nurecHint = (i) => (i.no_repo ? NO_REPO("nurec") : gone.length ? `Waits for the ECR repository of ${listJoin(gone.map((x) => x.name))}: ` +
      "deploy PhysicalAiAutoBase" : "--fill all or --fill nurec builds it");
    // A model outside the default set is Not filled: no run needs it until it is picked
    const optional = (m) => !m.default && m.state === "missing" && !off;
    // An older contents payload has no scenario list
    const scenario = c.scenario || [];
    const ranked = [...c.models.map((m) => (optional(m) ? 20 : rank(m, m.default))), ...c.images.map((i) => rank(i, true)),
      ...c.curator.map((i) => rank(i, false)), ...nurec.map((i) => rank(i, true)), ...scenario.map((i) => rank(i, false))];
    const rows0 = [...models.map((m) => [optional(m) ? status("idle", "Not filled") : state(m.state, off, m.default),
      two(code(m.key), `${m.default ? "Default. " : ""}${m.used_by}`,
        optional(m) ? h("span", {class: "item-note"}, copyCmd(cli(`cache fill --models ${m.key} --fill models`))) : null),
      two(code(m.repo_id), `At ${rev12(m.revision)}. ${gbText(m.approx_gb)}`, also(m.found.map(rev12)))]),
    ...c.images.map((i) => [state(i.state, off, true), two(code(i.name), i.used_by),
      two(code(i.tag), `ECR ${c.repo}${i.size ? `. ${size(i.size)}` : ""}`, also(i.found))]),
    ...c.curator.map((i) => [state(i.state, off), two(code(i.name), i.used_by, i.no_repo ? NO_REPO("curator") : "--fill all or --fill curator builds it"),
      two(code(i.tag), `ECR ${c.curator_repo}. cosmos-curate ${i.ref} at ${rev12(i.commit)}${i.size ? `. ${size(i.size)}` : ""}`,
        also(i.found))]),
    ...nurec.map((i) => [state(i.state, off, true), two(code(i.name), i.used_by, nurecHint(i)),
      two(code(i.tag), `ECR ${i.repo}. Built from NuRec's source at commit ${rev12(i.commit)}${i.size ? `. ${size(i.size)}` : ""}`,
        also(i.found))]),
    ...scenario.map((i) => [state(i.state, off), two(code(i.name), i.used_by, i.no_repo ? NO_REPO("scenario") : "--fill all or --fill scenario builds it"),
      two(code(i.tag), `ECR ${c.scenario_repo}${i.size ? `. ${size(i.size)}` : ""}`, also(i.found))]),
    c.buildkit ? [status("idle", "Not cached"), two(code("buildkit_image"), "Each build pulls it from Docker Hub by its pinned digest"),
      two(code(c.buildkit.split("@")[0]), `At ${c.buildkit.split("@")[1].slice(0, 19)}`)] : null].filter(Boolean);
    const order = rows0.map((r, i) => [r, ranked[i] ?? 99, i]).sort((p, q) => p[1] - q[1] || p[2] - q[2]);
    const rows = order.map(([r]) => r);
    // Counts go in the Cache facts, not the side's head: its rows say each state
    const entries = [...c.models, ...c.images, ...c.curator, ...nurec, ...scenario];
    const of = (xs, k) => xs.filter((x) => x.state === k).length;
    const needMiss = of([...c.models.filter((m) => m.default), ...c.images, ...nurec], "missing"), miss = of(entries, "missing");
    const notFilled = models.filter(optional).length;
    const counted = [[needMiss, "missing that runs need"], [miss - needMiss - notFilled, needMiss ? "other missing" : "missing"],
      [notFilled, "not filled"],
      ...["stale", "cached", "unknown"].map((k) => [of(entries, k), k]), [c.buildkit ? 1 : 0, "not cached"]]
      .filter(([n]) => n).map(([n, k]) => `${n} ${k}`);
    // Each count stays whole when the line wraps
    const wholeCounts = (xs, tail) => [...xs.flatMap((x, i) => [i ? ", " : null, h("span", {class: "nowrap", text: x})]),
      tail ? [xs.length ? ", " : null, tail] : null];
    // Read-only: the billing note goes before the fill line, not only in the ⓘ
    const steps = fillSteps(d.commands);
    const fillBusy = fillBuilds(d).find((x) => x.status === "IN_PROGRESS");
    const roCmds = fillBusy ? [note("warn", `Build #${fillBusy.number} is still running: one fill at a time, so wait for it to end ` +
      "before you start another.")]
      : steps.length ? steps.flatMap((x) => [x.billed ? note("warn", d.billed) : null, nextCmd(x.say, x.cmd)])
        : d.nothing ? [note("", d.nothing)] : [];
    const fillInfo = [`${cli("cache fill")} starts a CodeBuild build of PhysicalAiAutoCacheFill, the GPU side (${d.setting}). ` +
      "It is billed: the build's minutes, the Hugging Face downloads and the writes to the artifacts bucket's cache/ and to ECR.",
    "With PhysicalAiAutoLakeCacheFill, the same fill also starts a build in the data-lake region (--src-region): the word " +
      "lists of the Cosmos text check and the caption image. Model keys of one side only start only that side.",
    "In a terminal the command first prints the start-build request and starts nothing; it starts the build only when you " +
      "confirm it. Models that have a fill marker are skipped unless --force.",
    `--fill all with the default or every model also builds, each in a build of its own, the Curator image (about ` +
      `${c.curator_gb} GB), the NuRec run and tools images from NuRec's source at the pinned commit, and the scenario ` +
      "preview image ([stages.scenario] enabled = true), into this account's private ECR. An image whose tag ECR has is " +
      "skipped, also with --force. Picked models (--models a,b) build none of them.",
    "--fill curator, --fill nurec and --fill scenario build only that image."];
    const neither = !d.project && !lakeUp;
    const fill = neither ? null : CONFIG.operate ? section("Fill", {info: fillInfo}, ...cacheFillForm(d))
      : section("Fill", {info: fillInfo}, roCmds, operateNote("start a fill"));
    // The data-lake side: PhysicalAiAutoLakeCacheFill in --src-region
    const img = L && L.image;
    const lakeRows = !L ? [] : [...L.models.map((m) => [state(m.state, false, m.default), two(code(m.key), `${m.default ? "Default. " : ""}${m.used_by}`),
      two(code(m.repo_id), `At ${rev12(m.revision)}. ${gbText(m.approx_gb)}`, also(m.found.map(rev12)))]),
    img ? [state(img.state, false, true), two(code(img.name), img.used_by),
      two(code(img.tag), `ECR ${img.repo}${img.size ? `. ${size(img.size)}` : ""}`,
        img.tag !== img.pinned ? `The checkout pins ${img.pinned}. Deploy PhysicalAiAutoIngest, then fill this side: until ` +
          "the fill ends, the caption jobs store nothing" : null)]
      : null].filter(Boolean);
    const lakeEntries = !L ? [] : [...L.models, ...(img ? [img] : [])];
    // The one caption image that differs is its state word, not a count
    const lakeCounted = ["missing", "stale", "cached", "unknown"].map((k) => [lakeEntries.filter((x) => x.state === k).length, k])
      .filter(([n]) => n).map(([n, k]) => `${n} ${k}`);
    const lakeDiffers = img && img.state === "differs" ? IMAGE_DIFFERS : null;
    // A side's head names its region only when the page shows two regions
    const twoRegions = !!d.project && lakeUp && L.region !== d.region;
    const lakeSection = !L ? null : section("Data-lake side", {id: "cache-lake", note: twoRegions ? L.region : null},
      ...(L.unread ? L.errors.map((e) => note("warn", maskErr(e)))
        : !lakeUp ? [note("warn", "The data lake's cache fill is not deployed: the Cosmos text check of the captions needs its word lists."),
          L.deploy ? fixBlock(L.deploy, "WARN") : null]
        : [L.errors.map((e) => note("warn", maskErr(e))), tableOf(lakeRows)]));
    // Not deployed (the default), the GPU side is one line with the pai.toml setting it needs, the rest closed
    const set = /^(\[[^\]]+\] .+?) in (pai\.toml)$/.exec(d.setting || "");
    const gpuSide = d.project ? section("GPU side", {id: "cache-contents", note: twoRegions ? d.region : null},
      c.errors.map((e) => note("warn", maskErr(e))),
      tableOf(rows))
      // no pill in the head: the page head says it
      : section("GPU side", {id: "cache-contents"},
        note("", "The GPU cache fill is not deployed: it needs ", set ? [code(set[1]), " in ", code(set[2])] : d.setting, "."),
        h("details", {class: "disclosure", "data-key": "cache-gpu-off"},
          h("summary", {}, h("span", {text: "Its entries and deploy"}), h("span", {class: "note-text", text: `${rows.length} entries`})),
          d.deploy ? fixBlock(d.deploy, "WARN") : null, c.errors.map((e) => note("warn", maskErr(e))), tableOf(rows)));
    const headState = d.heads.map((x) => lampGroup(x.label, status(x.kind, x.word)));
    const last = d.last;
    // A GPU fill that succeeded while entries that runs need are missing: they came after it, so Out of date, not
    // Succeeded
    const behind = last && last.side === "gpu" && last.lamp === "ok" && needMiss ? needMiss : 0;
    const lastLine = last ? h("p", {class: "cache-last"}, behind ? status("caution", "Out of date") : status(last.lamp, last.word),
      behind ? ` ${behind} ${behind === 1 ? "entry" : "entries"} that runs need, missing since fill${last.number ? ` #${last.number}` : ""} · ${last.label}`
        : ` Last fill${last.number ? ` #${last.number}` : ""} · ${last.label}`,
      last.end ? [", ", h("span", {class: "nowrap"}, timeEl(last.end))] : last.status === "IN_PROGRESS" ? ", running" : null) : null;
    // Closed unless a build runs or failed, or the address names it. Its state shows only when it is not the head's
    // last fill
    const buildOpen = running || (b && b.lamp === "failed") || !!id;
    const isLast = !!last && b && b.id === last.id;
    const build = neither ? null : !b ? section("Build", {}, ...buildBody)
      : h("details", {class: "disclosure", "data-key": "cache-build", open: buildOpen || null},
        h("summary", {}, h("span", {text: `Build #${b.number}`}),
          h("span", {class: "note-text", text: [isLast ? null : b.word, named ? label(d.side) : null].filter(Boolean).join(" · ")})),
        section("Build", {tools: buildTools}, ...buildBody), ...recent);
    const sides = {gpu: gpuSide, lake: lakeSection};
    render(crumbs(["Overview", "#/"], ["Cache"]),
      pageHeader("Cache", {status: headState, context: lastLine}), ...d.order.map((s) => sides[s]), fill, build);
    // Paths wrap only after a slash
    const folder = (b, bucket, key) => h("a", {href: `#/browse/${b}/${enc(key)}`, title: `s3://${mask(bucket)}/${key}`},
      pathCode(key));
    renderDetail(factsPanel("Cache facts", [["Project", d.project ? buildLink(d.project, d.region) : none("Not deployed")], ["GPU Region", d.region],
      d.project && counted.length ? ["GPU entries", wholeCounts(counted)] : null,
      // the page does not browse the GPU cache/ (core/prefixes.py)
      ["Models", c.bucket ? pathCode(`s3://${mask(c.bucket)}/cache/hf/`) : dash()],
      ["Images", pathCode(`ECR ${c.repo}`)], ["Curator image", pathCode(`ECR ${c.curator_repo}`)],
      L ? ["Data-lake side", lakeUp ? [code(L.project), ` in ${L.region}`] : none("Not deployed")] : null,
      lakeUp && (lakeCounted.length || lakeDiffers) ? ["Data-lake entries", wholeCounts(lakeCounted, lakeDiffers)] : null,
      L && L.bucket ? ["Word lists", folder("lake", L.bucket, "models/family=nvidia/")] : null,
      c.mode ? ["Cache mode", CACHE_MODE[c.mode] || c.mode] : null, ["Pinned in", pathCode("pins/cache.json")]].filter(Boolean)),
    commandsGroup(d.commands.map((x) => [x.say, x.cmd]), {info: fillInfo}));
  }
  if ((running || busy) && location.hash.startsWith("#/cache")) again(10000);
}

// --- Launch (--operate) ----------------------------------------------------------------------------------------------
// One way to read KEY=VALUE lines, so that the page and the request agree. Split on CR too: a link fragment can have
// CR, and a key must not hide after one
const paramLines = (text) => text.split(/\r\n?|\n/);
const keyOf = (raw) => { const l = raw.trim(), i = l.indexOf("="); return l && !l.startsWith("#") && i > 0 ? l.slice(0, i).trim() : null; };
const valueOf = (raw) => raw.slice(raw.indexOf("=") + 1).trim();
function parseParams(text) {
  const out = {};
  paramLines(text).forEach((raw, n) => {
    const line = raw.trim();
    if (!line || line.startsWith("#")) return;
    const k = keyOf(line);
    if (!k) throw new Error(`Line ${n + 1} is not KEY=VALUE: ${line.replace(/\.$/, "")}. Write one KEY=VALUE per line.`);
    out[k] = valueOf(line);
  });
  return out;
}

// min: one attempt's limit (attemptMin). types: null when DRIVER picks them. The limit is a time, never a price.
// Attempts: on Batch a Spot reclaim retries the job once, then sends it once to the On-Demand queue
// (stacks/stage_machine.py); elsewhere a run relaunches once (stages.SPOT_RELAUNCHES)
const attemptMin = (st, backend) => (backend === "batch" && st.batch_wait_min) || st.max_wait_min;
const attemptsOf = (backend) => (backend === "batch" ? 3 : 2);
const worstText = (min, types, backend) => `Worst case: ${limitHours(attemptsOf(backend) * min)}${types && types.length ? ` on ${orJoin(types)}` : ""} (${backend === "batch" ? "three" : "two"} attempts).`;
// One line, the whole sentence in its ⓘ (which stays on the line of the last words)
const billingLine = (min, types, backend) => [min ? `At most ${limitHours(min)} per attempt, ${limitHours(attemptsOf(backend) * min)} worst ` : "Until the billing guard ",
  h("span", {class: "nowrap"}, min ? "case " : "stops the run ", infoButton("About billing", h("p", {}, ...billingText(min, types, backend))))];
const billingText = (min, types, backend) => ["Billed from launch until the runner exits. ", ...(min
  ? [`It stops by itself after at most ${limitHours(min)} per attempt (`, ...(backend === "batch"
    ? ["the timeout of its Batch job); after a Spot reclaim, one more attempt on Spot and then one On-Demand. "]
    : ["billing guard, ", code("shutdown -h"), "); a Spot relaunch adds one more attempt. "]), worstText(min, types, backend), " ", ...prose("Rough cost: docs/cost-model.md.")]
  : ["Its billing guard (", code("shutdown -h"), ") stops it by itself."])];
// In a capacity reservation: no Spot, so no relaunch, and the reservation bills, not the run
// (stages.reservation_launch)
const reservedText = (min) => ["The run takes the reservation's type, with no Spot. The reservation bills: an On-Demand ",
  "Capacity Reservation while it is active, used or not; a Capacity Block is paid in advance. ", ...(min
  ? [`The run stops by itself after at most ${limitHours(min)} (billing guard, `, code("shutdown -h"), "): one attempt. "]
  : ["Its billing guard (", code("shutdown -h"), ") stops it by itself. "]),
  "If the reservation ends first, the instance of an On-Demand Capacity Reservation runs on as On-Demand until the ",
  "billing guard stops it, and EC2 terminates the instance of a Capacity Block before the block ends. The dry run's ",
  "output warns. ", ...prose("Rough cost: docs/cost-model.md.")];
const reservedLine = (min) => [min ? `At most ${limitHours(min)}, one attempt in the ` : "Until the billing guard stops the run, in the ",
  h("span", {class: "nowrap"}, "reservation ", infoButton("About billing", h("p", {}, ...reservedText(min))))];

// The improve loop's limit is the sum of its steps' limits, as the loop's Step Functions bound
const LOOP_STEPS = [["nurec", ""], ["alpasim", ""], ["alpagym", ""], ["alpasim", " on the trained weights"]];
const loopSteps = (stages) => LOOP_STEPS.map(([k, more]) => [`${(stages[k] || {}).step || k}${more}`, (stages[k] || {}).max_wait_min || 0]);
const loopMin = (stages) => (loopSteps(stages).every(([, m]) => m) ? loopSteps(stages).reduce((a, [, m]) => a + m, 0) : 0);
const loopText = (stages) => ["Billed while each step runs. The steps run one after another, and each stops by itself after its "
  + "own limit per attempt (billing guard, ", code("shutdown -h"), "): ",
  loopSteps(stages).map(([w, m]) => `${w} ${limitHours(m)}`).join(", "), ". A Spot relaunch adds one more attempt of a step. ",
  `Worst case: ${limitHours(2 * loopMin(stages))} (two attempts of each step). `, ...prose("Rough cost: docs/cost-model.md.")];
const loopBilling = (stages) => (!loopMin(stages) ? "Each step stops at its own limit"
  : [`At most ${limitHours(loopMin(stages))} over its steps, ${limitHours(2 * loopMin(stages))} worst `,
    h("span", {class: "nowrap"}, "case ", infoButton("About billing", h("p", {}, ...loopText(stages))))]);

const orJoin = (xs) => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} or ${xs[xs.length - 1]}`);
// stages.FORMATS in words. Each key's format matches an entry, and each entry is the first match of some key's format
// (tests/test_pipeline_ui_launch.py checks both)
const FORMAT_SAY = [
  [/^\[0-9a-f\]\{8\}-\[0-9a-f\]\{4\}/, () => "a UUID", "like 0123abcd-0123-4567-89ab-0123456789ab"],
  [/^\[0-9a-f\]\{40\}$/, () => "a 40-character commit hash"],
  [/^\[0-9a-f\]\{64\}$/, () => "a SHA-256 hash"],
  [/^\[01\]$/, () => "0 or 1"],
  [/^\[(\d)-(\d)\]$/, (f, m) => `${m[1]} to ${m[2]}`],
  [/^\[(\d)-9\]\|1\[0-9\](?:\|(\d+))?$/, (f, m) => `${m[1]} to ${m[2] || 19}`],
  [/^\[1-9\]\[0-9\]\*m$/, () => "minutes", "like 30m"],
  [/^\[1-9\]\[0-9\]\{0,\d+\}$/, () => "a whole number from 1"],
  [/^\[1-9\]\[0-9\]\{1,(\d)\}$/, (f, m) => `a whole number from 10 to ${"9".repeat(Number(m[1]) + 1)}`],
  [/^\[1-9\]\[0-9\]\?$/, () => "1 to 99"],
  [/^0\|\[1-9\]\[0-9\]\{0,\d+\}$/, () => "a whole number from 0"],
  [/^\[0-9\]\{1,\d+\}$/, () => "a whole number"],
  [/^0\(\\\.\[0-9\]\{1,3\}\)\?\|1/, () => "a number from 0 to 1"],
  [/^\[0-9\]\{1,2\}\(\\\./, () => "a number", "like 1.5"],
  [/^[\w-]+(\|[\w-]+)+$/, (f) => orJoin(f.split("|"))],
  [/^([\w-]+)\(([\w-]+(?:\|[\w-]+)+)\)$/, (f, m) => orJoin(m[2].split("|").map((x) => m[1] + x))],
  [/^\[0-7\]\[0-9a-hjkmnp-tv-z\]\{25\}$/, () => "a run ID (a lower-case ULID)", "like 01mcc5rm0000000000000000fm"],
  [/^\[0-7\]\[0-9a-hjkmnp-tv-z\]\{25\}\(,/, () => "run IDs separated by commas"],
  [/^\(([\w|-]+)\)\/\[0-7\]\[0-9a-hjkmnp-tv-z\]\{25\}$/, (f, m) => `<stage>/<run ID> of ${orJoin(m[1].split("|"))}`,
   "like alpasim-batch/01mcc5rm0000000000000000fm"],
  [/^\[a-z0-9_\.\]\{1,\d+\}=/, () => "key=value pairs separated by commas", "like cosmos.train.optm_lr=1.0e-6"],
  [/^\[A-Za-z\]\[A-Za-z0-9\._:-\]\{0,\d+\}\(,/, () => "IDs separated by commas, each starting with a letter", "like REQ-12,REQ-13"],
  [/^\[A-Za-z0-9_\.:-\]\{1,\d+\}\(,/, () => "IDs separated by commas"],
  [/^s3:\/\/.*\\\.(\w+)$/, (f, m) => `an s3:// URI ending in .${m[1]}`],
  [/^s3:\/\//, () => "an s3:// URI"],
  [/^\[[^\]]*,[^\]]*\][*+]$/, () => "names separated by commas"],
  [/^\[([^\]]+)\]\+\(,\[\1\]\+\)\*$/, () => "names separated by commas"],
  [/^\[([^\]]+)\]\+:\[\1\]\+\(,/, () => "from:to pairs separated by commas"],
  [/^\[a-z0-9\]\[a-z0-9_-\]\{0,\d+\}$/, () => "a camera ID of the drive", "like front"],
  [/^\[a-z0-9\]\[a-z0-9_\]\{0,\d+\}$/, () => "a camera ID of the scene", "like camera_front_wide_120fov"],
  [/^\[a-z\]\[a-z0-9_\]\{1,\d+\}$/, () => "an ID of lower-case letters, digits and _, starting with a letter"],
  [/^\[A-Za-z0-9_\.-\][*+]$/, () => "a name without spaces"],
  [/^\[A-Za-z0-9_\]\+$/, () => "one ID of letters, digits and _", "like lidar_top"],
  [/^\/\[A-Za-z0-9\._\/-\]\+$/, () => "an absolute path on the instance, without spaces", "like /data/usdz"],
  [/^\[A-Za-z0-9 [^\]]*\]\{1,(\d+)\}$/, (f, m) => `plain text, up to ${m[1]} characters`],
];
// {noun, like} (null for a format that it cannot read)
function sayFormat(f) {
  for (const [re, noun, like] of FORMAT_SAY) { const m = re.exec(String(f)); if (m) return {noun: noun(f, m), like}; }
  return null;
}
const mustBe = (key, f) => { const say = sayFormat(f); return say ? `${key} must be ${say.noun}${say.like ? `, ${say.like}` : ""}`
  : `${key} is not in the expected format`; };
// A format with a fixed set of choices gets a select field (else null)
function choicesOf(f) {
  const s = String(f || "");
  if (/^[\w-]+(\|[\w-]+)+$/.test(s)) return s.split("|");
  let m = /^\[(\d)(-?)(\d)\]$/.exec(s);
  if (m) return m[2] ? Array.from({length: Number(m[3]) - Number(m[1]) + 1}, (_, i) => String(Number(m[1]) + i)) : [m[1], m[3]];
  m = /^([\w-]+)\(([\w-]+(?:\|[\w-]+)+)\)$/.exec(s);
  return m ? m[2].split("|").map((x) => m[1] + x) : null;
}

// A stage's rules, read as in stages.rule_errors: an item is a key, KEY=VALUE or a list (any of them). This page only
// warns: the server check decides
const ruleHolds = (item, set) => (Array.isArray(item) ? item.some((i) => ruleHolds(i, set))
  : item.includes("=") ? set[item.slice(0, item.indexOf("="))] === item.slice(item.indexOf("=") + 1) : !!set[item]);
const ruleText = (item, sep) => (Array.isArray(item) ? item.join(sep) : item);
const ruleKeys = (item) => (Array.isArray(item) ? item.flatMap(ruleKeys) : [item.split("=")[0]]);
// A rule item in the form's words (Backend batch). ruleGap: the first rule that fails, in the server's order
const ruleWord = (i) => (Array.isArray(i) ? i.map(ruleWord).join(" / ")
  : ((k, v) => (v ? `${keyLabel(k)} ${v}` : keyLabel(k)))(...String(i).split("=")));
function ruleGap(st, stage, set) {
  const why = st.why || {}, says = (g) => orJoin(g.map(ruleWord));
  const miss = (st.required || []).filter((k) => !set[k]);
  if (miss.length) return `${listJoin(miss.map(keyLabel))} ${miss.length === 1 ? "is" : "are"} required for ${stage}.`;
  for (const g of st.excludes || []) {
    if (g.filter((i) => ruleHolds(i, set)).length > 1) return sentence(why[ruleText(g[0], " / ")] || `Set only one of ${says(g)}`);
  }
  for (const g of st.one_of || []) {
    const n = g.filter((i) => ruleHolds(i, set)).length;
    if (n !== 1) return sentence(why[ruleText(g[0], " / ")] || `Set ${n ? "only " : ""}one of ${says(g)}`);
  }
  for (const [k, items] of Object.entries(st.needs || {})) {
    const lack = ruleHolds(k, set) ? items.filter((i) => !ruleHolds(i, set)) : [];
    if (lack.length) return sentence(why[k] || `${ruleWord(k)} needs ${listJoin(lack.map((i) => (Array.isArray(i) ? orJoin(i.map(ruleWord)) : ruleWord(i))))}`);
  }
  return null;
}
const lookupEntry = (e) => [h("code", {class: "lookup-value", text: maskErr(e.value)}),
  h("span", {class: "lookup-meta"}, e.status ? statusPill(e.status) : null,
    e.time ? h("span", {title: when(e.time), text: ago(e.time)}) : null, e.note ? h("span", {text: maskErr(e.note)}) : null)];
// Browse a field's existing values. It only reads, so it opens read-only too
function lookupPicker(name, kind, fits, pick) {
  const filter = h("input", {type: "search", class: "filter", placeholder: "Filter", spellcheck: "false", autocomplete: "off",
    "aria-label": `Filter the ${name} values`});
  const said = h("p", {class: "lookup-said", "aria-live": "polite"});
  const found = h("ul", {class: "lookup-list"});
  const pop = popover(`Existing ${name} values`, h("p", {class: "pop-title", text: `Existing ${name} values`}), filter, said, found);
  pop.classList.add("wide", "lookup");
  const btn = h("button", {type: "button", class: "quiet lookup-btn", title: `Browse the existing ${name} values`}, "Browse");
  wirePopover(btn, pop);
  let rows = null;
  function show() {
    if (!rows) return;
    const q = filter.value.trim().toLowerCase();
    const hits = rows.filter((e) => !q || `${e.value} ${e.note || ""}`.toLowerCase().includes(q));
    said.textContent = !rows.length ? `No ${name} values found yet.` : `${hits.length} of ${plural(rows.length, "value")}, newest first.`;
    found.replaceChildren(...hits.map((e) => h("li", {},
      h("button", {type: "button", class: "lookup-item", onclick: () => pick(e)}, lookupEntry(e)))));
  }
  async function opened() {
    filter.focus({preventScroll: true});
    if (rows) return;
    said.textContent = "Loading…";
    try { rows = (await api("/api/lookup", {kind})).entries.filter((e) => fits(e.value)); } catch (e) {
      said.textContent = `Could not list them: ${maskErr(e.message || String(e))}`;
      return;
    }
    show();
  }
  pop.addEventListener("toggle", (e) => { if (e.newState === "open") opened(); });
  btn.addEventListener("click", () => { if (!pop.hasAttribute("popover") && !pop.hidden) opened(); });   // no popover
  filter.addEventListener("input", show);
  filter.addEventListener("keydown", (e) => {
    const first = found.querySelector("button");
    if (e.key === "Enter" && first) { e.preventDefault(); first.click(); }
    if (e.key === "ArrowDown" && first) { e.preventDefault(); first.focus(); }
  });
  const wrap = h("span", {class: "lookup-wrap"}, btn, pop);
  wrap.btn = btn;
  return wrap;
}
// key → {by, rule} for each key that a set key needs: it is in Required while that holds
function neededBy(st, set) {
  const out = new Map();
  for (const [k, items] of Object.entries(st.needs || {})) {
    if (!ruleHolds(k, set)) continue;
    for (const i of items) for (const x of ruleKeys(i)) if (!out.has(x)) out.set(x, {by: k.split("=")[0], rule: `${k} needs ${ruleText(i, " or ")}`});
  }
  return out;
}
// Each s3:// URI wraps only after a "/", never at a bucket name's hyphen. Trailing punctuation is not part of it
const uriText = (text) => String(text).split(/(s3:\/\/\S*[^\s.,;:)'"\]])/).map((p, i) => (i % 2 ? pathCode(p) : p));
// No command line yet: the line's space says why, and the disabled Copy command (read-only) gives the same words as
// its title
function noCmd(box, copy, ...kids) {
  const p = h("p", {class: "field-hint"}, ...kids);
  box.replaceChildren(p);
  if (copy) copy.title = p.textContent;
}
// The one key that an error names, and the text under its field, else null. fs: the form's formats, which win where
// they are narrower (NuRec's LIDAR)
function keyError(msg, fs = {}) {
  let m = /^([A-Z][A-Z0-9_]*)(?:=.*?)?: (?:expected|does not match) (.+)$/.exec(msg);
  if (m) return {key: m[1], text: `${mustBe(m[1], fs[m[1]] || m[2])}.`};
  m = /^[^:]+: ([A-Z][A-Z0-9_]*) must (.+)$/.exec(msg);
  return m ? {key: m[1], text: sentence(`${m[1]} must ${m[2]}`)} : null;
}
// A launch check error (a raw Python list or regex) as a sentence that says what to fix, else null
function launchError(msg) {
  let m = /^(.+?): unknown parameter\(s\) \[(.*?)\] \(allowed/.exec(msg);
  if (m) {
    const ks = [...m[2].matchAll(/'([^']*)'/g)].map((x) => x[1]);
    const of = m[1] === "improve loop" ? "improve-loop" : m[1];
    return ks.length === 1 ? `${ks[0]} is not ${stageKey(of)}. Remove it, or use one of the keys under Parameters.`
      : `${listJoin(ks)} are not ${of} keys. Remove them, or use the keys under Parameters.`;
  }
  const k = keyError(msg);
  if (k) return `${k.text} Fix it under Parameters.`;
  // stages.validate_params: "cosmos3-auto: ['WSM_RUN', 'CAPTIONS_S3'] required"
  m = /^(.+?): \[(.*?)\] required/.exec(msg);
  if (m) {
    const ks = [...m[2].matchAll(/'([^']*)'/g)].map((x) => x[1]);
    const one = ks.length === 1;
    return `${listJoin(ks)} ${one ? "is" : "are"} required for ${m[1]}. Add ${one ? "it" : "them"} under Parameters.`;
  }
  return null;
}
// A readable error gets an id, so that the field can point to it (aria-describedby)
const PARAMS_SERVER_ERR = "params-server-error";
function launchErrorBlock(title, msg) {
  const said = launchError(msg);
  const box = errorBlock(title, said || msg);
  if (said) {
    box.id = PARAMS_SERVER_ERR;
    box.append(h("details", {class: "error-raw"}, h("summary", {text: "Details"}), h("pre", {text: msg})));
  }
  return box;
}

// src: [b, dir, id] of the source run, used only when its form is valid
const SRC_RUN = /^[A-Za-z0-9._-]{1,128}$/;
// Any site can write a #/launch link, so a free-form key's line becomes a # comment: only the operator can send it, by
// removing the #
const fragmentParams = (text, freeForm) => paramLines(text).map((raw) => {
  const k = keyOf(raw);
  return k && freeForm.includes(k.toUpperCase()) ? `# ${raw.trim()}` : raw;
}).join("\n");
// Key → the note under its empty field, from the source run's # lines (run.js namedLines). A free-form key says only
// that the run set it, never its value. A refused named input gets the server's words (named_refused): only fixed
// words, never the link's own text. The caller masks it
const sourceNotes = (text, freeForm, named, refused) => {
  const lines = paramLines(text).map((raw) => raw.trim());
  const no = new Set(lines.flatMap((l) => {
    const m = /^#\s*([A-Z][A-Z0-9_]*) from the source run:\s(.*)$/.exec(l);
    return m && refused && m[2].endsWith(refused) ? [m[1]] : [];
  }));
  return new Map(lines.flatMap((l) => {
    const m = /^#\s*([A-Z][A-Z0-9_]*)=(.*)$/.exec(l);
    if (!m) return [];
    if (freeForm.includes(m[1])) return [[m[1], "Source run: set (see Parameters); free text, so it is not filled in."]];
    return named.includes(m[1]) && /^\S+$/.test(m[2])
      ? [[m[1], `Source run: ${m[2]}, ${no.has(m[1]) ? refused : "not filled in: check it first"}.`]] : [];
  }));
};
// Parameters as text does not wrap: .scrolls and .at-end let app.css fade the right edge, inside the border and the
// scroll bars. A closed one has no size
function textFade(ta) {
  if (!ta.offsetHeight) return;
  ta.classList.toggle("scrolls", ta.scrollWidth > ta.clientWidth + 1);
  ta.classList.toggle("at-end", ta.scrollLeft + ta.clientWidth >= ta.scrollWidth - 2);
  const box = ta.parentElement.style;
  box.setProperty("--fade-right", `${ta.offsetWidth - ta.clientWidth - ta.clientLeft}px`);
  box.setProperty("--fade-bottom", `${ta.offsetHeight - ta.clientHeight - ta.clientTop}px`);
}
async function viewLaunch(preStage, preParams, src) {
  const [sb, sd, sid] = src || [];
  const from = ["gpu", "lake"].includes(sb) && /^[a-z0-9][a-z0-9-]{0,40}$/.test(sd || "") && SRC_RUN.test(sid || "") ? [sb, sd, sid] : null;
  const ro = !CONFIG.operate;
  const fromLink = from ? idLink(runHref(...from), `${from[1]}/${from[2]}`) : null;
  const head = [from ? crumbs(["Overview", "#/"], stepCrumb(stepOfDir(from[0], from[1])), [from[2], runHref(...from)], ["Launch"])
    : crumbs(["Overview", "#/"], ["Launch a run"]),
    // Two lines at most, also on a phone: the head clamps to two
    pageHeader("Launch a run", {context: ro ? "Choose a step: its form builds the command to copy and shows what it bills."
      : "A billed start needs a passing Dry run of its settings."}),
    // The values come from the source run's run.json and must be read before the request
    from ? note("", preParams ? ["Parameters from ", fromLink, `. Read them before ${ro ? "you copy the command" : "the dry run"}.`]
      : [fromLink, " recorded no parameters: the form has the stage defaults."]) : null,
    // Read-only says itself once, at the copy button
    null];
  const spec = CONFIG.launch;
  if (!spec) {   // no launch table (an older server): show the actions, disabled
    render(...head, h("div", {class: "actions"}, h("button", {type: "button", class: "primary", disabled: true}, "Dry run"),
      h("button", {type: "button", class: "billed", disabled: true}, "Start billed run")));
    renderDetail(factsPanel("Launch facts", [["Runs", "The step that you choose"]]));
    return;
  }
  // The improve loop spans stations, so it is last. Nothing is selected: no billed launch is the default
  const stationOf = (k) => stepOfDir("gpu", spec.stages[k].runs_dir);
  const byStation = new Map();
  for (const k of Object.keys(spec.stages)) {
    const st = stationOf(k);
    const id = st ? st.id : "";
    byStation.set(id, [...(byStation.get(id) || []), k]);
  }
  const order = (id) => { const i = CONFIG.steps.findIndex((x) => x.id === id); return i < 0 ? 99 : i; };
  const kindSel = h("select", {id: "kind"}, h("option", {value: "", text: "Choose a step", disabled: true, selected: true}),
    [...byStation].sort((a, b) => order(a[0]) - order(b[0])).map(([id, ks]) => {
      const st = CONFIG.steps.find((x) => x.id === id);
      return h("optgroup", {label: st ? st.title : "Other"},
        // The optgroup names the station, so the option names only the step
        ks.map((k) => h("option", {value: k, text: spec.stages[k].step || k})));
    }), h("optgroup", {label: "Across stations"}, h("option", {value: "improve", text: "Improve loop"})));
  const kindHint = h("p", {class: "field-hint", id: "kind-hint"});
  kindSel.setAttribute("aria-describedby", "kind-hint");
  // A choice changes the stage: cosmos3-transfer has its own keys and rules
  const TRANSFER_MODELS = {"transfer2.5": "transfer", "cosmos3": "cosmos3-transfer"};
  const modelSel = h("select", {id: "transfer-model", "aria-describedby": "model-hint"},
    h("option", {value: "transfer2.5", text: "Cosmos (Transfer 2.5)"}), h("option", {value: "cosmos3", text: "Cosmos 3 (Nano)"}));
  const modelHint = h("p", {class: "field-hint", id: "model-hint"});
  const modelWrap = h("div", {class: "field-wrap", hidden: true},
    h("label", {class: "field", for: "transfer-model"}, "Transfer model", modelSel), modelHint);
  // Direct EC2 (--orch ec2) is for stages only
  const pathSel = h("select", {id: "path"}, h("option", {value: "sfn", text: "Step Functions"}),
    h("option", {value: "ec2", text: "Direct EC2"}));
  const backendSel = h("select", {id: "backend"});
  // No placeholder: in monospace the default types look like a value and get cut
  const typesIn = h("input", {id: "types", spellcheck: "false", "aria-describedby": "types-hint"});
  const typesHint = h("p", {class: "field-hint", id: "types-hint"});
  // The Dry run's plan says whether the reservation can take the run: the page has no check of its own
  const resIn = h("input", {id: "reservation", spellcheck: "false", autocomplete: "off", "aria-describedby": "reservation-hint"});
  const resHint = h("p", {class: "field-hint", id: "reservation-hint"}, ...(spec.reservation
    ? ["Default: ", code(spec.reservation), " of pai.toml, on EC2 without Instance types. ", code("none"), " runs without it."]
    : ["Default: none. A ", code("cr-…"), " ID runs on EC2 in that reservation, without Instance types."]));
  // wrap off: the rest of a wrapped # line would look like a line without its "#"
  const paramsTa = h("textarea", {id: "params", rows: 6, wrap: "off", placeholder: "KEY=VALUE, one per line", spellcheck: "false",
    "aria-label": "Parameters as KEY=VALUE lines"});
  const paramsErr = h("p", {class: "field-error", id: "params-error", hidden: true});
  // The KEY=VALUE text holds the values: a field rewrites its line and the fields follow the text, so pasted text and #
  // lines stay as they are
  const groupHead = (text) => h("p", {class: "param-head", text});
  const reqRows = h("div", {class: "param-rows"}), pickRows = h("div", {class: "param-picks"}), moreRows = h("div", {class: "param-rows"});
  const reqGroup = h("div", {class: "param-group", role: "group", "aria-label": "Required"}, groupHead("Required"), reqRows);
  // Each choice row names what it chooses, so the group has no head
  const pickGroup = h("div", {class: "param-group", role: "group", "aria-label": "Choices"}, pickRows);
  const moreSum = h("summary", {});
  const moreGroup = h("details", {class: "param-group param-more"}, moreSum, moreRows);
  const textSum = h("summary", {text: "Parameters as text"});
  const textGroup = h("details", {class: "param-text"}, textSum, h("div", {class: "block-4 ta-fade"}, paramsTa));
  // The text grows to hold all its lines and the sideways scroll bar. Closed, it has no height: fit it on open
  const fitText = () => {
    if (!paramsTa.offsetHeight) return;
    paramsTa.style.height = "";
    paramsTa.style.height = `${paramsTa.scrollHeight + paramsTa.offsetHeight - paramsTa.clientHeight}px`;
    textFade(paramsTa);
  };
  textGroup.addEventListener("toggle", fitText);
  paramsTa.addEventListener("scroll", () => textFade(paramsTa), {passive: true});
  if (typeof ResizeObserver === "function") new ResizeObserver(() => textFade(paramsTa)).observe(paramsTa);
  const groupsBox = h("div", {class: "param-groups"}, reqGroup, pickGroup, moreGroup);
  const paramRows = new Map();   // key to {el, input, tag, hint}
  let picks = [];                // choice button groups {keys, optional, chosen, buttons, slot, el}
  let inputNote = null;          // the Input row of an INPUT_DEFAULT step
  const memo = new Map();        // values of keys that a choice button removed (they come back with that key)
  let moreTouched = false, moreAuto = false;   // More options opened or closed by hand stays so until the stage changes
  moreGroup.addEventListener("toggle", () => { if (moreGroup.open !== moreAuto) moreTouched = true; });
  const field = (label, forId, el) => h("label", {class: "field", for: forId}, label, el);
  // The improve loop fixes Backend and Instance types per step: one readout replaces the fields
  const pathWrap = field("Path", "path", pathSel);
  // EC2 is the default (no --backend). A stage with EC2 only gets a readout
  const backendHint = h("p", {class: "field-hint", id: "backend-hint", hidden: true,
    text: "Under Step Functions: an EC2 instance or an AWS Batch job."});
  const backendWrap = h("div", {class: "field-wrap"}, field("Backend", "backend", backendSel), backendHint);
  const backendOne = h("div", {class: "field readout", hidden: true}, h("span", {text: "Backend"}),
    h("p", {class: "per-step-value", text: BACKEND_WORD.ec2}));
  // The server makes the command line from the same argv as the launch: this page does not build it
  const cmdBox = h("div", {class: "launch-cmd", "aria-live": "polite"});
  let cmdT = null, cmdN = 0;
  let previewTypes = null;   // the default instance types of the last checked command line
  let previewRes = "";   // its capacity reservation ("" for none)
  let roActs = null;   // read-only head actions, hidden until a stage is chosen
  let paramsBox = null;   // hidden until a step is chosen
  const typesWrap = h("div", {class: "field-wrap"}, field("Instance types", "types", typesIn), typesHint);
  const resWrap = h("div", {class: "field-wrap res-field"}, field("Capacity reservation", "reservation", resIn), resHint);
  const perStep = h("div", {class: "field per-step", hidden: true}, h("span", {text: "Backend and instance types"}),
    h("p", {class: "per-step-value", text: "Set per step by the loop."}));
  // All keys go in a closed part, so that many not set lines do not push Launch facts down
  const keyVals = h("dl", {class: "kv keyvals"});
  const keyNone = h("p", {class: "empty-text", text: "Nothing set yet: the step runs with its defaults."});
  const allVals = h("dl", {class: "kv keyvals"});
  const allSum = h("summary", {});
  const allKeys = h("details", {class: "all-keys", "data-key": "launch-all-keys"}, allSum, allVals);
  const keyCount = h("span", {class: "meta"});
  const dryBtn = h("button", {type: "button", class: ro ? "" : "primary"}, "Dry run");
  const startBtn = h("button", {type: "button", class: "billed", disabled: true}, "Start billed run");
  // Read-only: the fields stay editable, and the one button copies the command line
  let shownCmd = null;
  const copyBtn = ro ? h("button", {type: "button", class: "primary", disabled: true, title: "Choose a step and fill in its settings first"},
    "Copy command") : null;
  if (copyBtn) {
    copyBtn.addEventListener("click", async () => {
      if (!shownCmd) return;
      try { await navigator.clipboard.writeText(shownCmd); copyBtn.textContent = "Copied"; } catch (e) { copyBtn.textContent = "Select and copy"; }
      announce(copyBtn.textContent);
      setTimeout(() => { copyBtn.textContent = "Copy command"; }, 1600);
    });
  }
  const setCmd = (c) => {
    shownCmd = c;
    // A late answer after the page changed touches nothing. Read-only, the panel does not repeat the line
    if (!c || cmdBox.isConnected) swapCommands(c && !ro ? [["The launch you built", c]] : []);
    if (!copyBtn) return;
    copyBtn.disabled = !c;
    if (c) copyBtn.removeAttribute("title"); else copyBtn.title = "Choose a step and fill in its settings first";
  };
  const roInfo = ro ? infoButton("Why this page does not launch", ...readOnlyBody()) : null;
  const [gate, why, off] = gateNodes();
  const msg = h("div", {class: "msg", "aria-live": "polite", tabindex: -1});
  // This page's launches first. The station fields' launches go in a closed disclosure
  const list = launchLists("Other launches this session", "launch-others");
  const items = new Map();
  let dry = null;   // {sig, id, ok, done}
  let started = null;   // {sig, id, label}: the input of the billed launch, so the same input cannot start twice
  let bad = null;   // a syntax error in the parameters: Dry run is off
  let checkT = null;
  let rowMark = null;   // the refused key's field {r, err}, until the check or Dry run passes

  const chosen = () => kindSel.value !== "";
  const isStage = () => chosen() && kindSel.value !== "improve";
  // The improve loop is a Step Functions loop
  const direct = () => isStage() && pathSel.value === "ec2";
  // The same as the server's launch label
  const runsWhat = () => (!isStage() ? cli("pipeline improve") : cli(`launch ${kindSel.value}${direct() ? " --orch ec2" : ""}`));
  // Keys that the user can set: the allowlist of the stage (the same for both paths)
  const keyNames = () => (!chosen() ? [] : !isStage() ? spec.improve : spec.stages[kindSel.value].env);
  const formatsOf = () => (!chosen() ? {} : isStage() ? spec.stages[kindSel.value].formats : spec.improve_formats) || {};
  const requiredOf = () => (isStage() ? spec.stages[kindSel.value].required || [] : []);
  // key → /api/lookup kind (stages.LOOKUP)
  const lookupsOf = () => (!chosen() ? {} : isStage() ? spec.stages[kindSel.value].lookups : spec.improve_lookups) || {};
  // Dry run is off until the first failing rule holds
  const gapOf = () => (isStage() ? ruleGap(spec.stages[kindSel.value], kindSel.value, looseParams()) : null);
  const neededNow = () => (isStage() ? neededBy(spec.stages[kindSel.value], looseParams()) : new Map());
  // The when rules of the set values (stages.py), as RENDERER=omnidreams: the keys it hides and their hints
  function whenNow(set) {
    const out = {hide: new Set(), hints: {}};
    for (const [rule, x] of Object.entries((isStage() && spec.stages[kindSel.value].when) || {})) {
      if (!ruleHolds(rule, set)) continue;
      for (const k of x.hide || []) out.hide.add(k);
      Object.assign(out.hints, x.hints || {});
    }
    return out;
  }
  function formatErrors() {
    const fs = formatsOf(), set = looseParams();
    const errs = Object.entries(set).filter(([k, v]) => {
      if (!v || !fs[k]) return false;
      try { return !new RegExp(`^(?:${fs[k]})$`).test(v); } catch (e) { return false; }
    }).map(([k]) => `${mustBe(k, fs[k])}.`);
    // Unknown keys come first: in a narrow layout the detail panel's △ is far below. Same words as the Dry run refusal
    const names = keyNames(), of = isStage() ? kindSel.value : "improve-loop";
    const extra = chosen() ? Object.keys(set).filter((k) => !names.includes(k)) : [];
    if (extra.length) errs.unshift(extra.length === 1 ? `${extra[0]} is not ${stageKey(of)}.` : `${listJoin(extra)} are not ${of} keys.`);
    return errs.length ? errs.join(" ") : null;
  }
  const signature = () => JSON.stringify([kindSel.value, isStage() ? pathSel.value : "", paramsTa.value.trim(),
    direct() ? "" : backendSel.value, typesIn.value.trim(), resIn.value.trim()]);
  // An empty value removes the line. Later lines of the same key go too. A new key goes at the end
  function setLine(k, v) {
    const lines = paramLines(paramsTa.value);
    const at = lines.flatMap((l, i) => (keyOf(l) === k ? [i] : []));
    const out = lines.filter((_, i) => !at.slice(v ? 1 : 0).includes(i));
    if (v && at.length) out[at[0]] = `${k}=${v}`;
    else if (v) {
      while (out.length && !out[out.length - 1].trim()) out.pop();
      out.push(`${k}=${v}`);
    }
    paramsTa.value = out.join("\n");
  }
  function paramRow(k) {
    const id = `param-${k}`, f = formatsOf()[k], opts = choicesOf(f);
    const say = f && sayFormat(f), lists = (isStage() && spec.stages[kindSel.value].lists) || {};
    const input = opts ? h("select", {id}, h("option", {value: "", text: "Default"}), opts.map((o) => h("option", {value: o, text: o})))
      : h("input", {id, spellcheck: "false", autocomplete: "off"});
    input.setAttribute("aria-describedby", `${id}-hint`);
    input.addEventListener(opts ? "change" : "input", () => { setLine(k, input.value.trim()); onParams(); });
    const tag = h("span", {class: "param-tag"});
    const kind = !opts && lookupsOf()[k];
    // The hint: the key's own words, else its format unless a select field shows the values
    const about = [lists[k] ? cap(lists[k]) : say && !opts ? cap(say.noun) + (say.like ? `, ${say.like}` : "") : "",
      (lists[k] || (spec.lookup_comma || []).includes(k)) && kind ? "Browse adds one" : ""].filter(Boolean);
    const base = about.length ? `${about.join(". ")}.` : "";
    const hint = h("p", {class: "field-hint", id: `${id}-hint`, text: base});
    // Selects and numbers are short: the width tells the value's length
    const short = !!opts || (!!say && /number|^minutes$|^\d+ to \d+$|^0 or 1$/.test(say.noun));
    const el = h("div", {class: "param-row"}, h("label", {class: "param-label", for: id, title: k}, keyLabel(k), " ",
      h("code", {class: "param-flag", text: flagOf(k)}), tag),
      h("div", {class: `param-input${short && !kind ? " short" : ""}`}, input, kind ? lookupButton(k, kind, input) : null), hint);
    return {el, input, tag, hint, base};
  }
  function unmarkRow() {
    if (!rowMark) return;
    rowMark.r.input.removeAttribute("aria-invalid");
    rowMark.r.input.setAttribute("aria-describedby", `${rowMark.r.input.id}-hint`);
    rowMark.err.remove();
    rowMark = null;
  }
  // No field on the page for the key: false, and the error goes to the text field
  function markRow(k) {
    const r = k && paramRows.get(k.key);
    if (!r || !groupsBox.contains(r.el)) return false;
    if (rowMark && rowMark.r === r && rowMark.text === k.text) return true;
    unmarkRow();
    const err = h("p", {class: "field-error", id: `${r.input.id}-error`}, mark("caution"), h("span", {}, uriText(maskErr(k.text))));
    r.el.append(err);
    r.input.setAttribute("aria-invalid", "true");
    r.input.setAttribute("aria-describedby", `${r.input.id}-hint ${err.id}`);
    if (moreRows.contains(r.el)) moreGroup.open = true;
    rowMark = {r, err, text: k.text};
    return true;
  }
  // Browse offers only values that match the field format. A list key gets one more value
  function lookupButton(k, kind, input) {
    const fs = formatsOf()[k];
    const fits = (v) => { try { return !fs || new RegExp(`^(?:${fs})$`).test(v); } catch (e) { return true; } };
    return lookupPicker(k, kind, fits, (e) => pickLookup(k, e, input));
  }
  function pickLookup(k, e, input) {
    const cur = looseParams()[k] || "";
    const sep = (spec.lookup_comma || []).includes(k) ? "," : (spec.lookup_lists || []).includes(k) ? " " : null;
    setLine(k, sep ? [...new Set([...cur.split(/[\s,]+/).filter(Boolean), e.value])].join(sep) : e.value);
    for (const [ak, av] of Object.entries(e.also || {})) if (keyNames().includes(ak)) setLine(ak, String(av));
    closePopovers();
    onParams();
    input.focus();
  }
  // one_of: exactly one. excludes: at most one, and Default sets none
  function pickOf(ks, optional) {
    const p = {keys: ks, optional, chosen: optional ? "" : ks[0]};
    p.buttons = [...(optional ? [""] : []), ...ks].map((k) => h("button", {type: "button", "data-pick": k, "aria-pressed": "false",
      title: k || null, onclick: () => choose(p, k)}, k ? keyLabel(k) : "Default"));
    p.slot = h("div", {class: "pick-slot"});
    p.hint = h("p", {class: "field-hint"});
    const name = pickName(ks), words = ks.map(keyLabel);
    p.el = h("div", {class: "param-pick"}, h("p", {class: "param-label", text: name}), h("div", {class: "pick-buttons", role: "group",
      "aria-label": `${name}: ${optional ? `at most one of ${orJoin(words)}` : `one of ${orJoin(words)}`}`}, p.buttons), p.hint, p.slot);
    return p;
  }
  // The other keys' values wait in memo and come back with their key
  function choose(p, k) {
    const set = looseParams();
    for (const x of p.keys) if (x !== k && set[x]) { memo.set(x, set[x]); setLine(x, ""); }
    if (k && !set[k] && memo.has(k)) setLine(k, memo.get(k));
    p.chosen = k;
    onParams();
    const r = paramRows.get(k);
    (r ? r.input : p.buttons[0]).focus();
  }
  // The values stay in the text
  function buildFields() {
    paramRows.clear();
    rowMark = null;
    picks = [];
    memo.clear();
    moreTouched = false;
    groupsBox.hidden = !chosen();
    const names = keyNames();
    for (const k of names) paramRows.set(k, paramRow(k));
    const st = isStage() ? spec.stages[kindSel.value] : {}, taken = new Set();
    for (const [g, optional] of [...(st.one_of || []).map((g) => [g, false]), ...(st.excludes || []).map((g) => [g, true])]) {
      const ks = ruleKeys(g);
      if (g.flat(Infinity).some((i) => i.includes("=")) || ks.some((k) => !names.includes(k) || taken.has(k))) continue;
      ks.forEach((k) => taken.add(k));
      const p = pickOf(ks, optional);
      // NuRec's CLIP_ID reads a PhysicalAI-AV sample clip when unset
      p.pav = optional && ks.some((k) => (st.pav_default || []).includes(k));
      p.def = (optional && (PICK_DEFAULT[kindSel.value] || {})[ks[0]]) || "";
      picks.push(p);
    }
    const dflt = isStage() && INPUT_DEFAULT[kindSel.value];
    inputNote = dflt && [...dflt.pav, ...Object.keys(dflt.own)].every((k) => names.includes(k))
      ? {...dflt, hint: h("p", {class: "field-hint"})} : null;
    if (inputNote) inputNote.el = h("div", {class: "param-pick"}, h("p", {class: "param-label", text: "Input"}), inputNote.hint);
    reqRows.replaceChildren();
    moreRows.replaceChildren();
    pickRows.replaceChildren(...picks.map((p) => p.el), ...(inputNote ? [inputNote.el] : []));
    // A # line or an unknown key opens the text. Only the user closes it
    if (/^\s*#/m.test(paramsTa.value) || Object.keys(looseParams()).some((k) => !names.includes(k))) textGroup.open = true;
    syncFields();
  }
  // The fields follow the text, except the field in focus
  function syncFields() {
    if (!chosen()) return;
    const set = looseParams(), need = neededNow(), req = new Set(requiredOf());
    const focus = document.activeElement, [s0, s1] = [focus && focus.selectionStart, focus && focus.selectionEnd];
    const inPick = new Set(picks.flatMap((p) => p.keys));
    const w = whenNow(set), picked = new Set(picks.map((p) => p.chosen));
    const src = from ? sourceNotes(paramsTa.value, spec.free_form || [], spec.named_inputs || [], spec.named_refused) : new Map();
    for (const [k, r] of paramRows) {
      const v = set[k] || "";
      if (r.input !== focus && r.input.value !== v) {
        if (r.input.tagName === "SELECT" && v && ![...r.input.options].some((o) => o.value === v)) r.input.append(h("option", {value: v, text: v}));
        r.input.value = v;
      }
      // A choice group's note says needed, so its field does not
      const must = req.has(k) || (need.has(k) && !inPick.has(k));
      r.tag.textContent = req.has(k) ? "required" : must ? `needed by ${need.get(k).by}` : "";
      r.hint.textContent = [must && !req.has(k) ? sentence(need.get(k).rule) : "", r.base, w.hints[k] || "",
        !v && src.has(k) ? mask(src.get(k)) : ""].filter(Boolean).join(" ");
      if (must) r.input.setAttribute("aria-required", "true"); else r.input.removeAttribute("aria-required");
      // A refused key hides while it is empty. With a value it stays, and the check says why
      r.el.hidden = w.hide.has(k) && !v && !picked.has(k);
    }
    for (const p of picks) {
      const on = p.keys.find((k) => set[k]);
      if (on) p.chosen = on;
      for (const b of p.buttons) b.hidden = w.hide.has(b.dataset.pick) && b.dataset.pick !== p.chosen;
      for (const b of p.buttons) b.setAttribute("aria-pressed", String(b.dataset.pick === p.chosen));
      const r = paramRows.get(p.chosen);
      if (p.slot.firstChild !== (r ? r.el : null)) p.slot.replaceChildren(...(r ? [r.el] : []));
      const by = p.keys.map((k) => need.get(k)).find(Boolean);
      p.el.classList.toggle("needed", !!by);
      p.hint.textContent = by ? sentence(by.rule) : p.def ? `Default: ${p.def}.`
        : p.pav ? "Default: a PhysicalAI-AV sample clip (its outputs are confidential)."
        : p.optional ? "One at most. Default leaves them unset, so the step uses its own." : "Exactly one.";
    }
    if (inputNote) {
      const n = inputNote, words = (ks) => ks.map(keyLabel), pav = n.pav.filter((k) => set[k]);
      const own = Object.keys(n.own).filter((k) => set[k]);
      // Another PhysicalAI-AV clip keeps the confidential note, your own data does not. The step takes one input
      // (both's two clip lists count as one)
      const inputs = (pav.length ? (n.both ? 1 : pav.length) : 0) + own.length;
      const half = n.both && pav.length === 1 ? n.pav.find((k) => !set[k]) : null;
      inputNote.hint.textContent = inputs
        ? `${[pav.length ? `${listJoin(words(pav))}: ${n.pavSays}` : "", ...own.map((k) => `${keyLabel(k)}: ${n.own[k]}`)]
          .filter(Boolean).join("; ")}.${inputs > 1 ? " Set only one of them." : half ? ` Set ${keyLabel(half)} too.` : ""}`
        : `Not set, so the step reads ${n.says}. Under More options, ${listJoin(words(n.pav))} ${n.pavPick}, and `
          + `${orJoin(words(Object.keys(n.own)))} ${n.ownPick}.`;
    }
    // Only a field that changes group moves, so that the field in focus stays
    const last = new Map();
    for (const k of keyNames()) {
      if (inPick.has(k)) continue;
      const r = paramRows.get(k), box = req.has(k) || need.has(k) ? reqRows : moreRows;
      const at = last.has(box) ? last.get(box).nextSibling : box.firstChild;
      if (at !== r.el) box.insertBefore(r.el, at);
      last.set(box, r.el);
    }
    if (focus && focus !== document.activeElement && focus.isConnected) {
      focus.focus({preventScroll: true});
      if (typeof s0 === "number") focus.setSelectionRange(s0, s1);
    }
    reqGroup.hidden = !reqRows.childElementCount;
    pickGroup.hidden = !picks.length && !inputNote;
    const shown = [...moreRows.children].filter((e) => !e.hidden).length;
    moreGroup.hidden = !shown;
    const filled = keyNames().filter((k) => set[k] && moreRows.contains(paramRows.get(k).el)).length;
    // A step with no required key runs on its defaults, so its keys must not read as a list to fill in
    const first = reqRows.childElementCount || picks.length || inputNote;
    moreSum.textContent = first ? `More options (${shown}${filled ? `, ${filled} set` : ""})`
      : `All ${plural(shown, "setting")} (optional${filled ? `, ${filled} set` : ""})`;
    if (!moreTouched) moreGroup.open = moreAuto = filled > 0;
  }
  // A syntax error stops Dry run. A format error does not: the server check decides
  function check() {
    try { parseParams(paramsTa.value); bad = null; } catch (e) { bad = e.message; }
    if (bad) textGroup.open = true;
    const text = bad || formatErrors();
    paramsErr.hidden = !text;
    paramsErr.replaceChildren(...(text ? [mark("caution"), h("span", {text})] : []));
    if (text) { paramsTa.setAttribute("aria-invalid", "true"); paramsTa.setAttribute("aria-describedby", "params-error"); }
    else { paramsTa.removeAttribute("aria-invalid"); paramsTa.removeAttribute("aria-describedby"); }
  }
  function refreshKind() {
    const model = Object.keys(TRANSFER_MODELS).find((m) => TRANSFER_MODELS[m] === kindSel.value);
    modelWrap.hidden = !model || !spec.stages[TRANSFER_MODELS.cosmos3];
    if (model) modelSel.value = model;
    modelHint.textContent = model === "cosmos3" ? "An A/B against the default" : "The default";
    check();   // formats are per stage
    kindHint.replaceChildren();
    buildFields();
    const def = isStage() ? spec.stages[kindSel.value].types : null;
    typesIn.placeholder = isStage() ? "Leave empty for the defaults" : "";
    resIn.placeholder = isStage() ? "Leave empty for the default" : "";
    typesHint.replaceChildren(h("span", {}, typesDefault(def)));
    // replaceChildren does not flatten an array: spread it. EC2 is the default (no --backend), so it is one option
    const backs = (isStage() ? spec.stages[kindSel.value].backends : []).filter((x) => x !== "ec2");
    backendSel.replaceChildren(h("option", {value: "", text: `${BACKEND_WORD.ec2} (default)`}),
      ...backs.map((x) => h("option", {value: x, text: BACKEND_WORD[x] || x})));
    backendHint.hidden = !backs.includes("batch");
    if (backendHint.hidden) backendSel.removeAttribute("aria-describedby");
    else backendSel.setAttribute("aria-describedby", "backend-hint");
    backendSel.disabled = typesIn.disabled = resIn.disabled = pathSel.disabled = !isStage();
    pathWrap.hidden = typesWrap.hidden = resWrap.hidden = !isStage();
    // Direct EC2 is EC2 only: the types field takes the Backend space
    backendWrap.hidden = !isStage() || direct() || !backs.length;
    backendOne.hidden = !isStage() || direct() || !!backs.length;
    typesWrap.classList.toggle("span-2", direct());
    perStep.hidden = !chosen() || isStage();
    // Read-only without a stage: no command line and no actions
    if (ro) cmdBox.hidden = !chosen();
    if (roActs) roActs.hidden = !chosen();
    if (paramsBox) paramsBox.hidden = !chosen();
    syncStart();
    launchDetail();
    syncCommand();
  }
  // The GET only checks and returns the text, so read-only uses it too. A stale answer is dropped
  function syncCommand(wait = 400) {
    clearTimeout(cmdT);
    const n = ++cmdN;
    setCmd(null);
    previewTypes = null;
    // An error or a gap gives the stage's own default types and no reservation
    const setRes = (rid) => {
      if (rid === previewRes) return;
      previewRes = rid;
      launchDetail();
      syncStart();   // the line of a passed dry run names the reservation too
    };
    const stageTypes = () => {
      typesHint.replaceChildren(h("span", {}, typesDefault(isStage() ? spec.stages[kindSel.value].types : null)));
      setRes("");
    };
    if (!chosen()) {
      cmdBox.replaceChildren();
      return;
    }
    if (bad || gapOf()) {   // no need to ask the server
      unmarkRow();
      stageTypes();
      noCmd(cmdBox, copyBtn, bad ? "The command appears once the parameters are fixed."
        : `The command appears once the parameters are complete: ${gapOf()}`);
      return;
    }
    cmdT = setTimeout(async () => {
      let r;
      try { r = await api("/api/launch/command", {req: JSON.stringify(request(false))}); } catch (e) {
        if (n !== cmdN) return;
        stageTypes();
        const raw = e.message || String(e), k = keyError(raw, formatsOf());
        // An error on one key shows under its field
        if (markRow(k)) {
          noCmd(cmdBox, copyBtn, "No command yet: fix ", code(k.key), " under Parameters.");
          return;
        }
        unmarkRow();
        noCmd(cmdBox, copyBtn, "No command yet: ", h("span", {}, uriText(maskErr(launchError(raw) || raw))));
        return;
      }
      if (n !== cmdN) return;
      unmarkRow();
      setCmd(r.command);
      // Say why a KEY=VALUE that the user did not type is in the line (a stage default such as PRESET)
      const set = looseParams();
      const filled = Object.entries(r.params || {}).filter(([k]) => !set[k]).map(([k, v]) => `${k}=${v}`);
      // Read-only: Copy command is the only copy
      cmdBox.replaceChildren(...[h("p", {class: "field-hint", text: ro ? "Command to run in your terminal"
        : direct() ? "Command (Direct EC2), the same launch as Start" : "Command, the same launch from a terminal"}),
      ro ? h("div", {class: "cmd"}, h("code", {}, cmdWords(r.command))) : copyCmd(r.command),
      filled.length ? h("p", {class: "field-hint launch-defaults"}, `Stage default${filled.length > 1 ? "s" : ""}, not typed: `,
        filled.flatMap((a, i) => [i ? ", " : null, code(a)]), ". Set the key under Parameters to change it.") : null,
      // A world-model renderer's plan lines, as the CLI's plan prints them (lib/launch.py renderer_notes: its renderer,
      // driver, scenes, instance types, backend, guardrail, pins, the licence note and any warning)
      (r.notes || []).length ? h("div", {class: "launch-notes"}, h("p", {class: "field-hint", text: "The plan says:"}),
        h("pre", {class: "launch-plan", text: mask(r.notes.join("\n"))})) : null]
        .filter(Boolean));
      // In a capacity reservation the run takes the reservation's type, and the panel's Billing follows it
      const rid = r.reservation || "";
      if ((r.types || []).length) {
        previewTypes = r.types;
        typesHint.replaceChildren(h("span", {}, typesDefault(r.types)));
      } else {
        typesHint.replaceChildren(h("span", {}, rid ? "The reservation's type (the dry run's plan names it)."
          : typesDefault(isStage() ? spec.stages[kindSel.value].types : null)));
      }
      setRes(rid);
    }, wait);
  }
  // Only the lines that read, also while the user types: the text under Parameters gives the errors
  function looseParams() {
    const out = {};
    for (const raw of paramLines(paramsTa.value)) {
      const k = keyOf(raw);
      if (k) out[k] = valueOf(raw);
    }
    return out;
  }
  // A key outside the stage gets △: Dry run refuses it
  function syncKeyVals() {
    const names = keyNames();
    const set = looseParams();
    const of = isStage() ? kindSel.value : "improve-loop";
    const fs = formatsOf();
    // Only a short example: the UUID one does not fit the panel
    const req = requiredOf(), needed = neededNow();
    // A list key without a format gets the server's words
    const lists = (isStage() && spec.stages[kindSel.value].lists) || {};
    const unset = (k) => {
      const say = fs[k] && sayFormat(fs[k]);
      const need = req.includes(k) ? ", required" : needed.has(k) ? `, needed by ${needed.get(k).by}` : "";
      return none(!say ? `not set${need}${lists[k] ? `, ${lists[k]}` : ""}`
        : `not set${need}, ${say.noun}${say.like && say.like.length <= 12 ? `, ${say.like}` : ""}`);
    };
    const extra = Object.keys(set).filter((k) => !names.includes(k));
    const row = (k) => [h("dt", {title: k}, keyLabel(k)), h("dd", {}, set[k] ? code(set[k]) : unset(k))];
    const shown = names.filter((k) => set[k] || req.includes(k) || needed.has(k));
    // An unset exactly-one group is required: the step cannot run on its defaults
    const st0 = isStage() ? spec.stages[kindSel.value] : null;
    const oneOf = ((st0 && st0.one_of) || []).filter((g) => !g.some((i) => ruleHolds(i, set)));
    const oneRows = oneOf.flatMap((g) => [h("dt", {}, pickName(ruleKeys(g))),
      h("dd", {}, none(`not set, required: one of ${orJoin(g.map(ruleWord))}`))]);
    keyVals.replaceChildren(...oneRows, ...shown.flatMap(row),
      ...extra.flatMap((k) => [h("dt", {}, code(k)), h("dd", {}, status("caution", `Not ${stageKey(of)}`))]));
    keyVals.hidden = !shown.length && !extra.length && !oneRows.length;
    keyNone.hidden = true;
    allVals.replaceChildren(...names.flatMap(row));
    const n = names.filter((k) => set[k]).length;
    // With none set, no fold: the form's All N settings lists the same keys
    keyCount.textContent = n ? `${n} of ${plural(names.length, "setting")} set` : "None set";
    allSum.textContent = `All ${plural(names.length, "setting")}`;
    allKeys.hidden = !n;
  }
  const backendNow = () => (direct() ? "" : backendSel.value);
  // The default types are in the field's note, not here
  function launchDetail() {
    const st = isStage() ? spec.stages[kindSel.value] : null;
    // the step's name as its option says it
    const label = isStage() ? st.step || stageWord(kindSel.value) : "Improve loop";
    syncKeyVals();
    if (!chosen()) {
      const stations = [...byStation.keys()].filter(Boolean).length;
      renderDetail(factsPanel("Launch facts", [["Steps", `${plural(Object.keys(spec.stages).length + 1, "step")} in ` +
        `${plural(stations, "station")}`], ["Billing", "Each step's worst case shows when you choose it"]]));
      return;
    }
    renderDetail(
      dgroup(`Settings of ${label}`, {tools: keyCount}, keyVals, keyNone, allKeys),
      factsPanel("Launch facts", [
        ["Path", !st ? "Step Functions" : direct()
          ? "Direct EC2 with your credentials and its billing guards, this page following the log"
          : "Step Functions when the orchestration stack is deployed, otherwise its own EC2 instance"],
        ["Writes to", st ? code(`runs/stage=${st.runs_dir}/`) : "runs/stage=nurec/, runs/stage=alpasim/ and runs/stage=alpagym/"],
        ["Steps", st ? null : "NuRec, AlpaSim, AlpaGym, then AlpaSim on the trained weights"],
        ["Waits on", st && (st.waits || []).length ? st.waits.map((w) => h("div", {}, prose(maskErr(sentence(w))))) : null],
        ["Billing", !st ? loopBilling(spec.stages) : previewRes ? reservedLine(st.max_wait_min)
          : billingLine(attemptMin(st, backendNow()), st.types, backendNow())],
        ["Start", CONFIG.operate ? "Needs a passing dry run of the same input" : null]]));
  }
  function startSays() {
    const min = isStage() && attemptMin(spec.stages[kindSel.value], backendNow());
    // In a reservation the reservation bills, and there is one attempt (reservedText)
    if (isStage() && previewRes) {
      return `Start launches ${runsWhat()} in the reservation, which bills${min ? ` (the run: at most ${limitText(min)}, one attempt)` : ""}.`;
    }
    return `Start launches ${runsWhat()}, billed ` +
      `until the runner exits${min ? ` (at most ${limitText(min)} per attempt)` : ""}.`;
  }
  // Start opens only after a passed Dry run of the same input. Why a button is off is in its title and description
  function syncStart() {
    const same = dry && dry.sig === signature();
    const gap = gapOf();
    dryBtn.disabled = ro || !!bad || !chosen() || !!gap;
    startBtn.disabled = ro || !!bad || !chosen() || !!gap || !(same && dry.ok);
    if (ro) { gate.replaceChildren(); sayOff(startBtn, why, ""); return; }
    sayOff(dryBtn, off, !chosen() ? "Choose a step to run a dry run." : bad ? "Fix the parameters to run a dry run." : gap || "");
    // After a pass, or a launch of the same input, Dry run is the second button
    dryBtn.className = (same && dry.ok && dry.done) || (!dry && started && started.sig === signature()) ? "" : "primary";
    sayOff(startBtn, why, !dry && started && started.sig === signature()
      ? "Run a dry run again to start another."
      : !dry ? "Start unlocks when a dry run of this exact input passes."
        : !same ? "The input changed. Run the dry run again to unlock Start." : "");
    gate.replaceChildren(...[dryBtn.disabled || !dry || !same ? null
        : !dry.done ? status("running", "Dry run running") : dry.ok ? [status("ok", "Dry run passed."), " ", startSays()]
          : status("failed", "Dry run failed. Its output is below.")].flat().filter((x) => x !== null));
  }
  // Do not complain at each typed character: check 400 ms after the last input
  function onParams() {
    clearTimeout(checkT);
    // An edit clears the server error's mark. The result lines stay as a record
    if (String(paramsTa.getAttribute("aria-describedby")).includes(PARAMS_SERVER_ERR)) {
      paramsTa.removeAttribute("aria-invalid");
      paramsTa.removeAttribute("aria-describedby");
    }
    syncFields();
    syncStart();
    syncKeyVals();
    fitText();
    checkT = setTimeout(() => { check(); syncStart(); syncCommand(0); }, 400);
  }
  function request(dryRun) {
    const req = {kind: isStage() ? "stage" : "improve", params: parseParams(paramsTa.value), dry_run: dryRun};
    if (isStage()) {
      Object.assign(req, {stage: kindSel.value, path: pathSel.value, backend: direct() ? "" : backendSel.value,
        types: typesIn.value.trim(), reservation: resIn.value.trim()});
    }
    return req;
  }
  function typesDefault(def) {
    if (!isStage()) return ["Set per step."];
    return def ? ["Default: ", def.flatMap((t, n) => [n ? ", " : null, code(t)])] : ["Chosen by ", code("DRIVER"), "."];
  }
  function typesRow() {
    const t = typesIn.value.trim();
    return t ? code(t) : typesDefault(previewTypes || (isStage() ? spec.stages[kindSel.value].types : null));
  }
  async function send(dryRun) {
    if (ro) return;
    msg.replaceChildren();
    clearTimeout(checkT);
    check(); syncStart();
    if (!chosen()) { kindSel.focus(); return; }
    if (bad) { paramsTa.focus(); return; }
    const req = request(dryRun);
    try {
      if (!dryRun) {
        const c = await api("/api/launch/command", {req: JSON.stringify(req)});
        // The worst case names the types it tries. In a reservation the run takes its type, so no types
        const rid = isStage() && c.reservation ? c.reservation : "";
        const typed = typesIn.value.trim();
        const tried = !isStage() || rid ? null : typed ? typed.split(/[\s,]+/).filter(Boolean)
          : (c.types || []).length ? c.types : previewTypes || spec.stages[kindSel.value].types;
        const min = isStage() && attemptMin(spec.stages[kindSel.value], req.backend);
        if (!(await confirmDialog("Start a billed run?", [
          ["Path", direct() ? "Direct EC2" : "Step Functions"],
          // A block per word, so that a flag and an ID stay whole (app.css #confirm-body pre .tok)
          ["Command", h("pre", {}, c.command.split(" ").flatMap((w, i) => [i ? " " : null, h("span", {class: "tok", text: w})]))],
          ...(rid ? [["Capacity reservation", code(rid)], ["Instance types", "The reservation's type (the dry run's plan names it)."]]
            : isStage() ? [["Instance types", typesRow()]] : [["Backend and instance types", "Set per step by the loop."]]),
          ["Billing", rid ? reservedText(min) : isStage() || !loopMin(spec.stages) ? billingText(min, tried, req.backend)
            : loopText(spec.stages)]], "Start billed run", "billed"))) return;
      }
      const r = await post("/api/launch", req);
      if (dryRun) dry = {sig: signature(), id: r.launch.id, ok: false, done: false};
      else {
        // A passed Dry run is good for one launch
        dry = null;
        started = {sig: signature(), id: r.launch.id, label: r.launch.label, el: startedNote(r.launch.label, r.launch.id, items)};
        msg.replaceChildren(started.el);
      }
      syncStart();
      await pollLaunches();
    } catch (e) {
      const k = keyError(e.message || String(e), formatsOf());
      if (markRow(k)) {
        rowMark.r.input.focus();
        return;
      }
      const box = launchErrorBlock(dryRun ? "Could not start the dry run." : "Could not start the billed run.", e.message || String(e));
      msg.replaceChildren(box);
      // A server parameter error is tied to the text field, as one that this page found
      if (box.id) {
        paramsTa.setAttribute("aria-invalid", "true");
        paramsTa.setAttribute("aria-describedby", paramsErr.hidden ? box.id : `params-error ${box.id}`);
        paramsTa.focus({preventScroll: true});
      }
    }
    if (msg.firstChild) msg.scrollIntoView({block: "nearest"});
  }
  async function pollLaunches() {
    clearTimeout(LAUNCH_TIMER);
    let r;
    try { r = await api("/api/launches"); } catch (e) {
      list.fail(errorBox(e, "Could not load the launches."), items);
      return;
    }
    if (dry) {
      const x = r.launches.find((y) => y.id === dry.id);
      dry.done = !!x && x.exit_code !== null;
      dry.ok = !!x && x.exit_code === 0;
    }
    syncStart();
    const mine = r.launches.filter((x) => !x.desktop);
    list.sync(mine.filter((x) => x.command), mine.filter((x) => !x.command), items, msg, "None yet.");
    // Open run and Open execution once known, unless an error took the note's place
    const x = started && r.launches.find((y) => y.id === started.id);
    const dir = x && x.stage && spec.stages[x.stage] ? spec.stages[x.stage].runs_dir : null;
    const key = x ? `${x.run_id}|${x.execution_arn}` : "";
    if (x && (x.run_id && dir || x.execution_arn) && key !== started.key && msg.firstChild === started.el) {
      started.key = key;
      started.el = startedNote(x.label, started.id, items, [x.run_id && dir ? link(runHref("gpu", dir, x.run_id), "Open run", "btn primary") : null,
        x.execution_arn ? link(`#/exec/${enc(x.execution_arn)}`, "Open execution", "btn") : null]);
      msg.replaceChildren(started.el);
    }
    if (mine.some((x) => x.exit_code === null) && location.hash.startsWith("#/launch")) pollAgain(pollLaunches);
  }

  kindSel.addEventListener("change", refreshKind);
  modelSel.addEventListener("change", () => { kindSel.value = TRANSFER_MODELS[modelSel.value]; refreshKind(); });
  paramsTa.addEventListener("input", onParams);
  typesIn.addEventListener("input", () => { syncStart(); syncCommand(); });
  resIn.addEventListener("input", () => { syncStart(); syncCommand(); });
  backendSel.addEventListener("change", () => { syncStart(); syncCommand(0); launchDetail(); });
  // A path change changes the keys, Backend and the panel
  pathSel.addEventListener("change", refreshKind);
  dryBtn.addEventListener("click", () => send(true));
  startBtn.addEventListener("click", () => send(false));
  if (preStage && (preStage === "improve" || spec.stages[preStage])) kindSel.value = preStage;
  if (preParams) paramsTa.value = fragmentParams(preParams, spec.free_form || []);
  check();
  refreshKind();
  const acts = ro ? h("div", {class: "actions"}, copyBtn, roInfo) : h("div", {class: "actions"}, dryBtn, startBtn, gate, why, off);
  if (ro) { roActs = acts; acts.hidden = !chosen(); }
  render(...head, h("div", {class: "split"},
    h("div", {class: `form${ro ? " ro-launch" : ""}`},
      h("div", {class: "fields"}, h("div", {class: "field-wrap"}, field("Step", "kind", kindSel), kindHint), modelWrap, pathWrap,
        backendWrap, backendOne, typesWrap, resWrap, perStep),
      // The ⓘ is outside the label (no button inside a label element)
      paramsBox = h("div", {class: "params-field", hidden: !chosen()}, h("div", {class: "field field-label"}, h("span", {text: "Parameters"}),
        infoButton("About parameters", h("p", {}, "Required keys come first, then the keys where you pick one, then the rest ",
          "under More options. A key you fill can make others required: they move up to Required. The rules come from ",
          code("stacks/sfn_runner/stages.py"), ", which checks them again before anything runs."), h("p", {},
          "Parameters as text holds the same values as ", code("KEY=VALUE"), " lines, for pasting; a billed start needs a ",
          "passing dry run of the same input."))),
      groupsBox, paramsErr, textGroup), cmdBox, acts,
      msg),
    ro ? null : section("Launches", {note: "this session", cls: "launches"}, list)));
  if (!ro) await pollLaunches();
}

// --- Station forms (--operate): Dry run → confirm → Start --------------------------------------------------------------
// Only a passed Dry run of the same input (o.req) unlocks Start, and one launch uses it up. o.st is a module variable,
// so a redraw keeps it. o.says: what Start bills. o.hold: a reason to hold Start. o.dry: the dry run's name. o.follow:
// runs on each read of the launch list
let GATE_N = 0;
// The gate line, why (Start waits) and off (Dry run is off). why and off are for screen readers
function gateNodes() {
  const n = ++GATE_N;
  return [h("span", {class: "gate", id: `gate-${n}`, "aria-live": "polite"}),
    h("span", {class: "sr-only", id: `gate-why-${n}`, "aria-live": "polite"}),
    h("span", {class: "sr-only", id: `gate-off-${n}`, "aria-live": "polite"})];
}
// The text changes only when the reason does, so that the live node does not say it again
function sayOff(btn, why, text) {
  if (why.textContent !== text) why.textContent = text;
  if (text) { btn.title = text; btn.setAttribute("aria-describedby", why.id); return; }
  btn.removeAttribute("title");
  btn.removeAttribute("aria-describedby");
}
const formField = (label, id, el, hint) => h("div", {class: "field-wrap"}, h("label", {class: "field", for: id}, label, el),
  hint ? h("p", {class: "field-hint", id: `${id}-hint`, text: hint}) : null);

function dryRunForm(o) {
  const st = o.st;
  const Dw = o.dry || "Dry run", dw = Dw.toLowerCase();
  const dryBtn = h("button", {type: "button", class: "primary"}, Dw);
  // o.unbilled: a write that starts no compute (a saved set)
  const startBtn = h("button", {type: "button", class: o.unbilled ? "primary" : "billed", disabled: true}, o.start);
  const [gate, why, off] = gateNodes();
  const msg = h("div", {class: "msg", "aria-live": "polite", tabindex: -1});
  // Older attempts go in a closed part, so that Dry run passed does not show under an empty field
  const list = launchLists("Earlier attempts this session", `earlier|${o.here}`);
  list.classList.add("uploads");
  list.hidden = true;
  const sig = () => JSON.stringify(o.req(false));
  let marked = null;   // the field that the server named {input, err, sig}
  function sync() {
    const d = st.dry, same = d && d.sig === sig(), blank = o.blank(), held = o.hold && o.hold();
    if (marked && marked.sig !== sig()) unmark();
    dryBtn.disabled = !!blank;
    sayOff(dryBtn, off, blank || "");
    startBtn.disabled = !(same && d.done && d.ok) || !!held;
    dryBtn.className = (same && d.done && d.ok) || (!d && st.started === sig()) ? "" : "primary";
    if (o.unbilled) startBtn.className = same && d.done && d.ok ? "primary" : "";
    sayOff(startBtn, why, !d ? (st.started === sig() ? `Run a ${dw} again to ${o.again} again.`
      : `${o.start} unlocks when a ${dw} of this exact input passes.`)
      : !same ? `The input changed. Run the ${dw} again to unlock ${o.start}.` : "");
    gate.replaceChildren(...[blank ? null : (!d ? held || null : !same ? null
        : !d.done ? status("running", `${Dw} running`)
          : d.ok ? [status("ok", held || o.says ? `${Dw} passed.` : `${Dw} passed. ${o.start} is unlocked.`), " ",
            // Say what Start bills even when a reason holds it
            o.says ? o.says(d) : null, o.says && held ? " " : null, held]
            : status("failed", `${Dw} failed. Its output is below.`))]
      .flat(Infinity).filter((x) => x !== null && x !== undefined));
  }
  // o.next: the next step for that error
  const lastError = (x, title) => {
    const err = ((x && x.lines) || []).filter((l) => l.startsWith("ERROR: ")).pop();
    if (err) msg.replaceChildren(errorBlock(title, err.slice("ERROR: ".length), o.next && o.next(err)));
  };
  // o.fields: the server's field name → [field, label], so that a refusal shows under its field
  function unmark() {
    marked.input.removeAttribute("aria-invalid");
    marked.input.setAttribute("aria-describedby", `${marked.input.id}-hint`);
    marked.err.remove();
    marked = null;
  }
  function fieldError(text) {
    const m = /^([a-z_]+)(?=: | is | must )/.exec(text), f = m && o.fields && o.fields[m[1]];
    if (!f) return false;
    if (marked) unmark();
    const [input, label] = f;
    const err = h("p", {class: "field-error", id: `${input.id}-error`}, mark("caution"),
      h("span", {text: maskErr(sentence(label + text.slice(m[1].length)))}));
    input.closest(".field-wrap").append(err);
    input.setAttribute("aria-invalid", "true");
    input.setAttribute("aria-describedby", `${input.id}-hint ${err.id}`);
    marked = {input, err, sig: sig()};
    input.focus();
    return true;
  }
  async function send(dryRun) {
    msg.replaceChildren();
    const r0 = o.req(dryRun);
    // The confirm may add to r0, so r0 is what is posted
    if (!dryRun && !(await o.confirm(r0, st.dry))) return;
    try {
      const r = await post(o.route, r0);
      if (dryRun) {
        st.dry = {sig: sig(), id: r.launch.id, ok: false, done: false, label: r.launch.label.replace(" (dry run)", "")};
      } else {
        st.dry = null;
        st.started = sig();
        st.run = {id: r.launch.id, at: Date.now()};
        msg.replaceChildren(startedNote(r.launch.label, r.launch.id, o.items));
      }
      sync();
      // The start is disabled now, so the focus goes to its note, not the page's top
      if (!dryRun && [startBtn, document.body].includes(document.activeElement)) msg.focus({preventScroll: true});
      await poll();
    } catch (e) {
      const text = e.message || String(e);
      if (!fieldError(text)) msg.replaceChildren(errorBlock(dryRun ? `Could not start the ${dw}.` : `Could not start ${o.what}.`, text));
    }
  }
  // A form that outlives its page (the set tray) brings its own o.timer ({id}), so that neither form stops the other's
  // poll
  const stopPoll = () => clearTimeout(o.timer ? o.timer.id : LAUNCH_TIMER);
  const pollLater = (fn) => { if (o.timer) o.timer.id = setTimeout(fn, 3000); else pollAgain(fn); };
  async function poll() {
    stopPoll();
    let r;
    try { r = await api("/api/launches"); } catch (e) {
      list.hidden = false;
      list.fail(errorBox(e, `Could not load the ${o.many}.`), o.items);
      return;
    }
    const d = st.dry, x = d && r.launches.find((y) => y.id === d.id);
    // start_words: what the start will run, from the plan (null: nothing)
    if (d) Object.assign(d, {done: !!x && x.exit_code !== null, ok: !!x && x.exit_code === 0, backend: x ? x.backend : null,
      start_words: x ? x.start_words : undefined, start_why: x ? x.start_why : undefined,
      lines: x ? x.lines : undefined});
    sync();
    if (d && d.done && !d.ok && !d.said) { d.said = true; lastError(x, `The ${dw} failed.`); }
    const run = st.run && r.launches.find((y) => y.id === st.run.id);
    if (run && run.exit_code !== null && run.exit_code !== 0) {
      if (!st.run.said) { st.run.said = true; lastError(run, `${run.label} failed.`); }
    } else if (run && o.follow) o.follow(run, msg);
    const mine = r.launches.filter(o.mine), now = st.dry ? st.dry.id : st.run && st.run.id;
    list.sync(mine.filter((y) => y.id === now), mine.filter((y) => y.id !== now), o.items, msg);
    list.hidden = !mine.length;
    if (mine.some((y) => y.exit_code === null) && location.hash.startsWith(o.here)) pollLater(poll);
  }
  dryBtn.addEventListener("click", () => send(true));
  startBtn.addEventListener("click", () => send(false));
  sync();
  setTimeout(poll, 0);
  return {sync, actions: h("div", {class: "actions"}, dryBtn, startBtn, gate, why, off), msg, list};
}

// --- Ingest station: upload commands to copy and, with --operate, upload from a path on this computer ----------------
// The user types the path: a browser cannot give a file's real path. The server and the Dry run check it
const UPLOAD_KEYS = ["source", "rig", "camera", "start", "vehicle", "mount", "calibration", "drive"];
const UPLOAD = {path: "", source: "", rig: "", camera: "", start: "", vehicle: "", mount: "", calibration: "", drive: "",
  dry: null, started: null, run: null};
const UPLOAD_ITEMS = new Map();
// A public dataset comes in with data import, not as an upload. The server refuses a path that names PhysicalAI-AV
const pavBlock = () => [note("", ["Public datasets come in with ", code(cli("data import")), ", not as an upload: ",
  link("#/data", "Datasets, Import a public dataset"), " lists each one and takes you through it."])];

function uploadSection(u) {
  const ro = !CONFIG.operate;
  const dest = u.restricted ? mask(u.restricted) : "the restricted bucket";
  const pav = pavBlock();
  // Read-only: the stage page's commands hold the upload lines
  if (ro) return null;
  let flow = null;
  const input = (id, key, placeholder) => {
    const el = h("input", {id, spellcheck: "false", autocomplete: "off", placeholder, value: UPLOAD[key],
      "aria-describedby": `${id}-hint`});
    el.addEventListener("input", () => { UPLOAD[key] = el.value; flow.sync(); });
    return el;
  };
  // [key, label, placeholder, hint]
  const FIELDS = [
    ["source", "Source", "own", "Empty: own. Without a source record: opaque IDs and the file names, with a warning."],
    ["rig", "Rig file", "/data/drives/rig.yaml", "A recording: its rig.yaml (else the catalogue's mount on Vehicle)."],
    ["camera", "Camera", "front", "A video: its camera ID."],
    ["start", "Start (UTC)", "YYYY-MM-DDThh:mm:ssZ", "A video without a creation time."],
    ["vehicle", "Vehicle", "van01", "Without a rig file, a recording takes the mount on it that holds at its start."],
    ["mount", "Mount", "kit-m001", "A recording without a rig file: instead of the mount by time."],
    ["calibration", "Calibration", "kit-cal001", "A recording without a rig file: instead of the newest by time."],
    ["drive", "Drive ID", "", "Empty: from the source's drive_id_format."]];
  const pathIn = input("up-path", "path", "/data/drives/front_cam.mp4");
  const ins = Object.fromEntries(FIELDS.map(([k, , ph]) => [k, input(`up-${k}`, k, ph)]));
  const where = (r0) => r0.drive ? `drive ${r0.drive}` : `a new drive of ${r0.source || "your own"}`;
  flow = dryRunForm({st: UPLOAD, items: UPLOAD_ITEMS, route: "/api/ingest", start: "Start upload", again: "upload",
    what: "the upload", many: "uploads", here: "#/step/ingest", mine: (y) => y.ingest,
    fields: {path: [pathIn, "Local path"], ...Object.fromEntries(FIELDS.map(([k, label]) => [k, [ins[k], label]]))},
    says: () => ["Start uploads ", code(where({drive: UPLOAD.drive.trim(), source: UPLOAD.source.trim()})),
      ` to ${dest} and starts the billed ingest jobs.`],
    req: (dryRun) => ({path: UPLOAD.path.trim(),
      ...Object.fromEntries(UPLOAD_KEYS.map((k) => [k, UPLOAD[k].trim()]).filter(([, v]) => v)), dry_run: dryRun}),
    blank: () => (!UPLOAD.path.trim() ? "Type a path to run a dry run." : ""),
    // The server chose what runs by the kind of path: the passed Dry run's name
    confirm: (r0, d) => confirmDialog("Upload to the restricted bucket?", [["Runs", code(d.label)], ["From", code(r0.path)],
      ["As", code(where(r0))], ["To", code(`${dest}: raw/source=${r0.source || "own"}/`)],
      ["Billing", "The upload starts the ingest jobs (Fargate), billed to this account."]],
    "Start upload", "billed")});
  // Closed under the drives, open while an upload or a dry run is on its way
  const busy = !!(UPLOAD.dry || UPLOAD.started || UPLOAD_ITEMS.size || UPLOAD.path);
  return h("details", {class: "disclosure upload-form", "data-key": "upload-form", open: busy || null},
    h("summary", {}, h("span", {class: "record-title", text: "Upload a drive from this computer"}),
      h("span", {class: "record-hint", text: "a camera video, or an MCAP or ROS bag recording with its rig"})),
    h("div", {class: "fields stage-form upload-fields"},
      formField("Local path", "up-path", pathIn, "A video (.mp4, .mov, .m4v), one .mcap, .db3 or .bag file, or a recording folder."),
      FIELDS.map(([k, label, , hint]) => formField(label, `up-${k}`, ins[k], hint))),
    flow.actions, flow.msg, pav, flow.list);
}

// --- Search station: one control set, read-only and --operate --------------------------------------------------------
// With --operate, Search first runs its check (the launcher's dry run, which the server requires). Only a search
// instance asks first: it bills for minutes. The search runtime answers in seconds, billed per session
// SEARCH is a module variable, so a redraw keeps it
const SEARCH = {query: "", example: "", k: "10", mode: "hybrid", filters: new Map(), same: false, pre: null,
  setup: {camera: new Set(), camera_set: new Set(), source: "", vehicle: "", rig: ""}, hitCams: new Set(), cams: null,
  flow: {phase: "idle"}, busy: false, followN: 0, answered: null, reading: null, paint: null, list: null, focusGo: false,
  // Drawn again at once on a redraw, so that nothing under it moves
  mine: new Set(), launches: null, cmd: null};
// [field, Browse's lookup kind, placeholder, the form in words, what Browse lists]. A rig is a rig ID (any revision) or
// one revision (clip_index RIG_FILTER_RE)
const SETUP_INPUTS = [["rig", "search-rig", "Any rig, such as rig1 or rig1-r01", "a rig, such as rig1 (any revision) or rig1-r01",
  "rigs"],
  ["vehicle", "search-vehicle", "Any vehicle", "a vehicle ID of the catalogue", "vehicles"],
  ["source", "search-source", "Any source", "a source ID, such as own", "sources"]];
const SEARCH_ITEMS = new Map();
// [mode, label, the choice's title]
const MATCH = [["hybrid", "Both", "Clips that look like it, ranked higher when the captions say it too."],
  ["vector", "Meaning", "Cosmos Embed compares your words with each clip's video; it finds uncaptioned clips too."],
  ["keyword", "Words", "Caption words (BM25): only captioned clips."]];
const matchLabel = (m) => (MATCH.find(([k]) => k === m) || [m, m])[1];
const K_CHOICES = [5, 10, 20, 50, 100];
const CMD_WAIT_MS = 300;   // read the command once typing stops this long
// Caption and tag coverage, read once per page load: Words' title and the filter warning say how many clips they find
let COVERAGE = null;
// FILTER: the setup parts, then the tag parts. camera=a|b is any of them. camera_set repeats for each camera that the
// window must have, so they AND
const setupParts = () => {
  const s = SEARCH.setup;
  return [s.camera.size ? `camera=${[...s.camera].join("|")}` : "", ...[...s.camera_set].map((c) => `camera_set=${c}`),
    ...SETUP_INPUTS.map(([k]) => (s[k].trim() ? `${k}=${s[k].trim()}` : ""))].filter(Boolean);
};
const filterText = () => [...setupParts(),
  ...[...SEARCH.filters].filter(([, vs]) => vs.size).map(([f, vs]) => `${f}=${[...vs].join("|")}`)].join(",");
const exampleCam = (key) => (/\/([^/]+)\.mp4$/.exec(key) || [])[1] || "";
const valWords = (v) => (/^\d+-$/.test(v) ? `${v.slice(0, -1)} or more` : String(v).replace(/_/g, " "));
// <drive> · clip 000020 · <camera>, the camera named as its chip names it
const exampleWords = (key) => {
  const m = /drive_id=([^/]+)\/.*clip=(\d+)\/([^/]+)\.mp4$/.exec(key);
  return m ? `${m[1]} · clip ${m[2]} · ${indexCamName(m[3], [...new Set([...((CONFIG && CONFIG.cameras) || []), m[3]])])}` : key;
};

// --- A search's conditions in words, and the Search station's state of a search ------------------------------------
// conds: _search_of's {field, values, label, name}, in the words of their chips
const SETUP_SAY = {camera_set: "Recorded with", source: "Source", vehicle: "Vehicle"};
const condCams = (conds) => [...new Set([...((CONFIG && CONFIG.cameras) || []),
  ...(conds || []).filter((c) => c.field === "camera" || c.field === "camera_set").flatMap((c) => c.values || [])])];
// labelled: a camera and a rig say their field too, where no chip label is beside them
function condWords(c, cams, labelled) {
  const vs = c.values || [];
  if (c.name) return c.name;
  if (c.field === "camera" || c.field === "camera_set") {
    const names = vs.map((v) => indexCamName(v, cams)).join(" or ");
    return c.field === "camera" ? `${labelled ? "Camera: " : ""}${names}` : `${SETUP_SAY.camera_set} ${names}`;
  }
  if (c.field === "rig") return `${labelled ? "Rig: " : ""}${vs.join(" or ")}`;
  if (SETUP_SAY[c.field]) return `${SETUP_SAY[c.field]}${labelled ? ":" : ""} ${vs.join(" or ")}`;
  const label = c.label || cap(c.field.replace(/_/g, " "));
  return vs.length === 1 && vs[0] === "true" ? label : `${label}: ${vs.map(valWords).join(" or ")}`;
}
const condsWords = (conds, labelled) => { const cams = condCams(conds); return (conds || []).map((c) => condWords(c, cams, labelled)); };
// A pointer when the server left parts out, so that the words never read as the whole filter
const CONDS_REST = "other filter parts (Parameters has the whole filter)";
const searchWords = (s, labelled) => [...condsWords((s && s.conditions) || [], labelled), ...(s && s.whole === false ? [CONDS_REST] : [])];
const searchCamWords = (res) => {
  const cs = (res && res.search && res.search.conditions) || [], c = cs.find((x) => x.field === "camera");
  return c ? condWords(c, condCams(cs)) : "";
};
// null when the controls cannot hold the search. o.drop: a condition's index to leave out. o.fresh: the conditions
// only. An example clip searches by Meaning only (bin/search.sh), so its fresh state takes the default match
function stationOf(s, o) {
  o = o || {};
  const left = ((s && s.conditions) || []).length - (o.drop === undefined ? 0 : 1);
  if (!s || !s.whole || (!o.fresh && !s.query && !s.example && (o.drop === undefined || left < 1))) return null;
  const ex = o.fresh ? "" : s.example || "";
  const mode = o.mode || (o.fresh && s.example ? "hybrid" : s.mode) || "hybrid";
  const st = {query: ex || o.fresh ? "" : s.query || "", example: ex, mode, k: String(s.k || 10),
    same: !!ex && !!s.same_drive, camera: [], camera_set: [], source: "", vehicle: "", rig: "", filters: []};
  const seen = new Set();
  for (const [i, c] of (s.conditions || []).entries()) {
    const vs = c.values || [];
    if (i === o.drop) continue;
    if (c.field === "camera_set") {
      if (vs.length !== 1) return null;
      st.camera_set.push(vs[0]);
      continue;
    }
    if (seen.has(c.field)) return null;
    seen.add(c.field);
    if (c.field === "camera") st.camera = [...vs];
    else if (SETUP_INPUTS.some(([k]) => k === c.field)) {
      if (vs.length !== 1) return null;
      st[c.field] = vs[0];
    } else st.filters.push([c.field, [...vs]]);
  }
  return st;
}
// For each condition, a search without it. Meaning only after Words: Both ran the Meaning side already. o.ro: no
// button, so the text names the search again
const MEANING_LABEL = "Search again with Meaning", MEANING_WHY = "also finds clips without a caption";
const GO_SAY = "Press Search to run it.";
function noHitsSay(res, o) {
  o = o || {};
  const s = res.search || {}, nh = res.nohits || {}, conds = s.conditions || [];
  const meaning = !!nh.meaning && s.mode === "keyword";
  const named = condsWords(conds);
  const again = [...conds.map((c, i) => ({label: `Search again without ${named[i]}`, said: `${named[i]} removed. ${GO_SAY}`,
    st: stationOf(s, {drop: i})})),
  ...(meaning ? [{label: MEANING_LABEL, said: `Match set to Meaning. ${GO_SAY}`, st: stationOf(s, {mode: "vector"}),
    meaning: true}] : [])]
    .filter((a) => a.st);
  const button = !o.ro && again.some((a) => a.meaning);
  const text = meaning ? (button ? `Meaning ${MEANING_WHY}.` : `${MEANING_LABEL}: it ${MEANING_WHY}.`) : "";
  return {text, again};
}

function searchBilling(backend, guard) {
  if (backend === "runtime") {
    return [["Runs on", "The search runtime (AgentCore): it answers in seconds"], ["Billing", "Billed per session; this search is one."]];
  }
  if (backend === "instance") {
    // The fields pass neither RUNTIME nor SYNC: a search instance runs only when the contract has no runtime
    return [["Search runtime", status("caution", "The search runtime is not deployed")],
      ["Runs on", "A search instance in the data lake's region (Spot first, then On-Demand), for minutes instead of seconds"],
      ["Billing", ["Billed until it stops itself; its billing guard ", code(`shutdown -h +${guard}`),
        ` stops it after ${guard} minutes at the latest.`]]];
  }
  return [["Runs on", "The search runtime, or a search instance when the runtime is not deployed"],
    ["Billing", `Per session on the search runtime; on a search instance until it stops itself (at most ${guard} min).`]];
}

// No text and no example: the filter alone (the server's implied mode filter, no ranking)
const searchIsEx = () => !!SEARCH.example.trim();
const searchAlone = () => !searchIsEx() && !SEARCH.query.trim();
const searchReq = () => {
  const base = {k: Number(SEARCH.k), filter: filterText()};
  return searchIsEx() ? {example: SEARCH.example.trim(), mode: "vector", same_drive: SEARCH.same, ...base}
    : searchAlone() ? base : {query: SEARCH.query.trim(), mode: SEARCH.mode, ...base};
};
// The newest answered run ID: the Input and output block shows it until the listing has a newer one
const searchAnswered = () => SEARCH.answered;
// This UI's search run IDs: Your search
const searchMine = () => SEARCH.mine;
// The Input and output block folds a search of another clip or query
const searchExample = () => SEARCH.example.trim();
// Camera also offers the hits' cameras outside the NCore set. The chips are drawn again only when they change
function searchHitCams(items) {
  const cams = [...new Set((items || []).map((it) => it.camera).filter((c) => typeof c === "string" && c))].sort();
  if (cams.join("|") === [...SEARCH.hitCams].join("|")) return;
  SEARCH.hitCams = new Set(cams);
  if (SEARCH.cams) SEARCH.cams();
}
// said: what changed, for the status line. --operate only: read-only keeps no state. An example clip matches by Meaning
// only, so it keeps the station's Match
function searchWith(st, said) {
  if (!CONFIG.operate || !st) return;
  Object.assign(SEARCH, {query: st.query, example: st.example, k: st.k, same: st.same, focusGo: true});
  if (!st.example) SEARCH.mode = st.mode;
  Object.assign(SEARCH.setup, {camera: new Set(st.camera), camera_set: new Set(st.camera_set)});
  for (const [k] of SETUP_INPUTS) SEARCH.setup[k] = st[k] || "";
  SEARCH.filters = new Map(st.filters.map(([f, vs]) => [f, new Set(vs)]));
  if (said && ["idle", "failed", "answered"].includes(SEARCH.flow.phase)) {
    SEARCH.flow = {phase: "idle", said, sig: JSON.stringify(searchReq())};
  }
  if (location.hash === "#/step/search") route().then(takeFocus).catch(() => { /* the next redraw draws it */ });
  else location.hash = "#/step/search";
}
// After an example clip's search, Match is back on the default, and the line says so
const condsSaid = (s) => `Conditions set. ${s && s.example ? `Match: ${matchLabel("hybrid")}. ` : ""}Type what the scene ` +
  "shows, or press Search for these conditions alone.";
// A search without hits (noHitsSay) in the page. On the run's own page one button is primary, since a search is the
// fix: Meaning when it is there (it widens the most), else the first
function noHitsParts(res, o) {
  const here = !!(o && o.here), ro = !CONFIG.operate, say = noHitsSay(res || {}, {ro});
  const roLine = () => h("p", {class: "operate-note"}, prose(`To search again without a condition, start ${cli("ui --operate")} ` +
    "(the Read-only button at the top shows the command)."));
  const lead = here ? Math.max(0, say.again.findIndex((a) => a.meaning)) : -1;
  const kids = !say.again.length ? [] : ro ? (here ? [roLine()] : [])
    : [h("ul", {class: "se-again", "aria-label": "Search again"}, say.again.map((a, i) => h("li", {},
      h("button", {type: "button", class: i === lead ? "primary" : "quiet", onclick: () => searchWith(a.st, a.said)}, mask(a.label)))))];
  return {text: mask(say.text), kids, fix: !ro && say.again.length > 0};
}
const searchHere = () => location.hash.startsWith("#/step/search");
const nap = (ms) => new Promise((ok) => setTimeout(ok, ms));
const lastErrorLine = (x) => {
  const ls = ((x && x.lines) || []).filter(Boolean), err = ls.filter((l) => l.startsWith("ERROR: ")).pop();
  return err ? err.slice("ERROR: ".length) : ls.pop() || "";
};
function setSearchFlow(f) {
  SEARCH.flow = f;
  if (SEARCH.paint) SEARCH.paint();
}
function failSearch(title, text, sig, y, next) {
  SEARCH.busy = false;
  setSearchFlow({phase: "failed", sig, title, text, next,
    out: y ? {id: y.id, label: y.label, lines: y.lines || []} : null});
}
// A running search instance stays open: it runs for minutes. drawing: not yet on the page. A saved set is a
// search-query run too (bin/search_save.py)
const searchOurs = (y) => (y.search || y.search_save) && !y.dry_run && !!y.run_id;
function syncSearchList(ls, drawing) {
  const list = SEARCH.list;
  SEARCH.launches = ls;
  const mine = ls.filter((y) => y.search && !y.dry_run), open = (y) => y.exit_code === null && y.backend === "instance";
  for (const y of ls.filter(searchOurs)) SEARCH.mine.add(y.run_id);
  if (!list || (!list.isConnected && !drawing)) return;
  list.sync(mine.filter(open), mine.filter((y) => !open(y)), SEARCH_ITEMS, null);
  list.hidden = !mine.length;
}
// The check is a dry run of seconds
async function searchCheck(id) {
  for (let i = 0; i < 300; i++) {
    await nap(i < 10 ? 400 : 1000);
    const y = await launchOf(id);
    if (!y || y.exit_code !== null) return y;
  }
  return null;
}
async function runSearch(x, onHits) {
  const r0 = searchReq(), sig = JSON.stringify(r0);
  if (SEARCH.busy) return;
  SEARCH.busy = true;
  setSearchFlow({phase: "checking", sig});
  const next = (err) => (r0.example && / not found$/.test(err) ? "Pick an indexed clip with Find similar to a clip." : null);
  let chk;
  try {
    chk = await searchCheck((await post("/api/search", {...r0, dry_run: true})).launch.id);
  } catch (e) {
    failSearch("The search did not start.", e.message || String(e), sig);
    return;
  }
  if (!chk || chk.exit_code !== 0) {
    const err = chk ? lastErrorLine(chk) : "Its check did not end within 5 minutes.";
    failSearch("The search did not pass its check.", err, sig, chk, next(err));
    return;
  }
  if (!searchHere()) {
    SEARCH.busy = false;
    setSearchFlow({phase: "idle", said: "Not started: you left the Search page during its check."});
    return;
  }
  // A search instance bills minutes, so it asks first. So does a path that the check did not name
  if (chk.backend !== "runtime") {
    setSearchFlow({phase: "confirm", sig, backend: chk.backend});
    const ok = await confirmDialog(chk.backend === "instance" ? "Start a search instance?" : "Run the search?",
      [["Runs", code(cli("search query"))],
        r0.query ? ["Query", mask(r0.query)] : ["Example", code(r0.example)], ["Results", String(r0.k)], ["Match", matchLabel(r0.mode)],
        r0.filter ? ["Filter", code(r0.filter)] : null,
        r0.example ? ["Its drive", r0.same_drive ? "Included (--same-drive)" : "Left out"] : null,
        ...searchBilling(chk.backend, x.guard_min)].filter(Boolean), "Start search", "billed");
    if (!ok) {
      SEARCH.busy = false;
      setSearchFlow({phase: "idle", sig, said: "Not started."});
      return;
    }
  }
  setSearchFlow({phase: "searching", sig, backend: chk.backend, at: Date.now()});
  try {
    const r = await post("/api/search", {...r0, dry_run: false});
    setSearchFlow({...SEARCH.flow, id: r.launch.id});
  } catch (e) {
    failSearch("Could not start the search.", e.message || String(e), sig);
    return;
  }
  followSearch(onHits);
}
// The runtime writes result.json before its RUN_ID= line, so its hits show at once. A search instance prints RUN_ID= at
// launch and writes result.json minutes later, so Search is free again after the launch. Only the newest loop follows
async function followSearch(onHits) {
  const me = ++SEARCH.followN, current = () => me === SEARCH.followN;
  while (searchHere() && current()) {
    const f = SEARCH.flow;
    if (!["searching", "launched"].includes(f.phase) || !f.id) return;
    let ls = null;
    try { ls = (await api("/api/launches")).launches || []; } catch (e) { /* read again on the next round */ }
    // A newer search (or a newer loop) took over while this read was on its way
    if (!current() || SEARCH.flow !== f) return;
    if (ls) {
      syncSearchList(ls);
      const y = ls.find((z) => z.id === f.id);
      if (!y) { SEARCH.busy = false; setSearchFlow({phase: "idle"}); return; }   // the UI was started again
      if (y.exit_code !== null && y.exit_code !== 0) { failSearch(`${y.label} failed.`, lastErrorLine(y), f.sig, y); return; }
      const backend = y.backend || f.backend;
      if (y.run_id && (backend === "runtime" || y.exit_code === 0)) {
        SEARCH.busy = false;
        SEARCH.answered = y.run_id;
        SEARCH.mine.add(y.run_id);
        setSearchFlow({phase: "answered", sig: f.sig, run_id: y.run_id, backend, secs: Math.max(1, Math.round((Date.now() - f.at) / 1000)),
          hits: onHits ? "reading" : "unread"});
        if (onHits) readHits(onHits);
        // The runtime's launch ends just after its RUN_ID= line: the list follows it to its end
        for (let i = 0; i < 20 && y.exit_code === null && searchHere() && current(); i++) {
          await nap(1000);
          try {
            const zs = (await api("/api/launches")).launches || [];
            syncSearchList(zs);
            if ((zs.find((z) => z.id === y.id) || {}).exit_code !== null) break;
          } catch (e) { break; }
        }
        return;
      }
      if (y.exit_code === 0) {
        SEARCH.busy = false;
        setSearchFlow({phase: "idle", said: "The search ended without a run ID: its output is under Searches this session."});
        return;
      }
      if (y.run_id && f.phase === "searching") {
        SEARCH.busy = false;
        setSearchFlow({...f, phase: "launched", run_id: y.run_id, backend});
      }
    }
    await nap(SEARCH.flow.phase === "searching" ? 800 : 3000);
  }
}
// The server keeps a read of the result file for about 20 s, so /api/run is read again for about 30 s
const HITS_WAITS = [0, 2000, 2000, 2000, 3000, 5000, 5000, 5000, 6000];
async function readHits(onHits) {
  const id = SEARCH.flow.run_id;
  if (SEARCH.reading === id) return;
  SEARCH.reading = id;
  let shown = null;
  try {
    for (const ms of HITS_WAITS) {
      if (ms) await nap(ms);
      if (!searchHere() || SEARCH.answered !== id) return;
      shown = await onHits(id);
      if (shown) break;
    }
  } finally {
    if (SEARCH.reading === id) SEARCH.reading = null;
  }
  // The input may have changed meanwhile: the line then says nothing of this search
  const f = SEARCH.flow;
  if (f.phase === "answered" && f.run_id === id) {
    setSearchFlow({...f, hits: shown ? "shown" : "unread", result: shown && shown.kind ? shown : null});
  }
}

// --- Lineage station: lineage build (bin/lineage.sh, one runner from a launch template) ------------------------------
const LINEAGE = {dry: null, started: null, run: null};
const LINEAGE_ITEMS = new Map();
function lineageSection(x) {
  const info = [h("p", {}, prose("The lineage runner, one t3.large from PhysicalAiAutoLineage's launch template, reads the " +
    "data lake and every run.json, writes the Iceberg tables, the Neptune graph and lineage/brief/latest.json, and " +
    "terminates itself (at most 2 h). It is billed while it runs; Neptune bills while PhysicalAiAutoLineage exists."))];
  const busy = x.runner ? note("info", ["Runner ", code(x.runner.instance_id), " is building the graph",
    x.runner.launched ? `, started ${ago(x.runner.launched)}` : "", "."]) : null;
  const log = x.log_key ? h("div", {class: "actions"},
    h("button", {type: "button", onclick: () => openViewer("lake", x.log_key, "text")}, "Read runner log"),
    x.log_modified ? h("span", {class: "gate", text: `Updated ${ago(x.log_modified)}.`}) : null)
    : h("p", {class: "note", text: "No runner log yet. A runner writes lineage/brief/runner.log every 30 s while it runs."});
  if (!CONFIG.operate) {
    return section("Build the graph", {info}, busy, log,
      nextCmd("Build the graph again (billed: one runner, at most 2 h). The line prints its plan:", cli("lineage build")),
      operateNote("build the graph"));
  }
  const flow = dryRunForm({st: LINEAGE, items: LINEAGE_ITEMS, route: "/api/lineage", start: "Build the graph",
    again: "build the graph", what: "the lineage build", many: "lineage builds", here: "#/step/lineage",
    mine: (y) => y.lineage, req: (dryRun) => ({dry_run: dryRun}),
    says: () => "Start launches one t3.large runner, billed while it runs (at most 2 h).",
    blank: () => (x.runner ? "A runner is still building the graph." : ""),
    confirm: () => confirmDialog("Build the lineage graph?", [["Runs", code(cli("lineage build"))],
      ["Starts", ["One t3.large from the ", code("pai-auto-lineage-runner"), " launch template; it terminates itself."]],
      ["Billing", "Billed to this account while it runs: minutes, at most 2 h."]], "Build the graph", "billed")});
  return section("Build the graph", {info}, busy, log, flow.actions, flow.msg, flow.list);
}

// onHits(run ID) shows that search's hits as Results
function searchSection(x, pre, onHits) {
  const ro = !CONFIG.operate;
  const exRe = new RegExp(`^(?:${x.example_re})$`);
  const exOk = (v) => exRe.test(v) && !v.includes("..");
  const like = pre && exOk(pre) ? pre : null;
  // A new example clip starts with no camera condition (its own camera is a chip to press)
  if (like && SEARCH.pre !== like) { Object.assign(SEARCH, {pre: like, example: like, query: ""}); SEARCH.setup.camera.clear(); }
  const tagFields = x.tags || [];
  const setupBy = new Map((x.setup || []).map((f) => [f.field, f]));
  const formOf = (k) => (setupBy.has(k) ? new RegExp(`^(?:${setupBy.get(k).pattern})$`) : null);
  const byField = new Map(tagFields.map((t) => [t.field, t]));
  for (const f of [...SEARCH.filters.keys()]) if (!byField.has(f)) SEARCH.filters.delete(f);   // a field the schema lost
  const isEx = searchIsEx;
  const off = !x.indexed;
  // Read-only: the same controls, off, so that the page shows what --operate adds
  const dis = off || ro;
  const info = [`${cli("search query")} searches the clip index that ${cli("search embed")} builds: Cosmos Embed (Embed1) vectors, ` +
    "captions and tags in an S3 Vectors index. Meaning compares the embedding of your words (or of an example clip) with " +
    "each clip's video embedding, approximate nearest neighbours by cosine. Words ranks the caption words with BM25. Both " +
    "takes 0.6 × meaning + 0.4 × words, each divided by its best score. A filter keeps only clips with those tags: any of " +
    "the values of one field, and every field.",
  "Camera keeps the clips of any of the pressed cameras (All: every camera). Rig, Vehicle and Source keep the clips of " +
    "that rig (or rig revision), vehicle or source. Recorded with cameras, under Add filter, keeps the clips whose window was " +
    "also recorded with each ticked camera.",
  `With [stages.search-runtime] enabled = true it answers in seconds from the search runtime, billed per session. ` +
    `Otherwise it launches a search instance in the data lake's region, about 8–12 minutes for a text query, billed until it stops itself (at ` +
    `most ${x.guard_min} minutes). Its result is runs/stage=search-query/dt=<dt>/run_id=<RUN_ID>/result.json, shown on the run's page.`];
  const noIndex = off ? nextCmd(note("warn", prose(`No index yet: no ${cli("search embed")} run has built the index of the ` +
    `pinned model, so a search stops before it starts anything. Build it first.`)), x.embed_cmd) : null;
  if (noIndex) noIndex.id = "se-no-index";   // Search's description while there is no index
  const noRuntime = x.runtime ? null : [h("p", {class: "note se-runtime"}, prose("Each search starts a billed search " +
    `instance (about 8–12 minutes, at most ${x.guard_min} min): the always-on search runtime is not deployed.`)),
  h("details", {class: "disclosure", "data-key": "search-runtime"}, h("summary", {text: "Deploy the search runtime"}),
    h("div", {class: "cmds"}, h("p", {class: "cmd-say"}, prose("For answers in seconds, fill the model cache and deploy " +
      "PhysicalAiAutoSearchRuntime (keep its gate on in pai.toml: [stages.search-runtime] enabled = true), then map its " +
      "read-only role once (docs/search-tools.md, The search runtime):")), ...x.runtime_steps.map((c) => copyCmd(c))))];
  // × stays on in read-only: it changes only the page
  // The server checks the form again
  const setupForm = (k) => (SEARCH.setup[k].trim() && formOf(k) && !formOf(k).test(SEARCH.setup[k].trim())
    ? SETUP_INPUTS.find(([f]) => f === k)[3] : "");
  const badSetup = () => SETUP_INPUTS.find(([k]) => setupForm(k));
  const setupWhy = () => (badSetup() ? `${setupBy.get(badSetup()[0]).label}: use ${setupForm(badSetup()[0])}.` : "");
  const blank = () => (off ? "Build the index first." : searchAlone() && !filterText()
    ? "Type what the scene shows, use Find similar on a clip, or pick a filter."
    : isEx() && !exOk(SEARCH.example.trim()) ? "The example clip must be a data lake key clips/source=…/drive_id=…/window=…/clip=…/<camera>.mp4."
      : setupWhy());
  const goBtn = h("button", {type: "button", class: "billed fill se-go", title: ro ? RO_TITLE : null,
    onclick: () => runSearch(x, onHits)}, "Search");
  // A screen reader reads it with the button, so the page needs no line for it
  const goWhy = h("span", {class: "sr-only", id: "se-go-why"});
  const queryIn = h("input", {type: "search", id: "se-query", class: "se-query", value: SEARCH.query, maxlength: x.max_query,
    placeholder: "Describe the scene", spellcheck: "false",
    autocomplete: "off", "aria-label": "Search clips", disabled: dis || null, title: ro ? RO_TITLE : null});
  queryIn.addEventListener("input", () => { SEARCH.query = queryIn.value; changed(); });
  queryIn.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.isComposing && !goBtn.disabled) { e.preventDefault(); runSearch(x, onHits); }
  });
  const browse = lookupPicker("clip", "search-clip", exOk, (e) => {
    closePopovers();
    Object.assign(SEARCH, {example: e.value, query: ""});
    SEARCH.setup.camera.clear();
    drawBox();
    changed();
  });
  browse.btn.textContent = "Find similar";
  browse.btn.className = "lookup-btn se-find";
  browse.btn.disabled = dis;
  browse.btn.title = ro ? RO_TITLE : "Pick a clip to find the clips that look like it";
  const box = h("div", {class: "se-box"});
  const sameBox = h("input", {type: "checkbox", id: "se-same", disabled: ro || null});
  sameBox.addEventListener("change", () => { SEARCH.same = sameBox.checked; changed(); });
  // Search and Find similar stay together
  const acts = h("span", {class: "se-acts"}, goBtn, browse);
  function drawBox() {
    drawCams();
    if (!isEx()) {
      box.replaceChildren(queryIn, acts);
      return;
    }
    sameBox.checked = SEARCH.same;
    box.replaceChildren(h("span", {class: `se-like${ro ? " is-off" : ""}`}, h("span", {class: "se-like-word", text: "Like"}),
      h("span", {class: "se-like-clip", title: mask(SEARCH.example), text: mask(exampleWords(SEARCH.example))}),
      h("button", {type: "button", class: "quiet se-x", "aria-label": "Search by text instead", onclick: () => {
        Object.assign(SEARCH, {example: "", pre: SEARCH.pre});
        // Without the example, the closed Input and output block opens again (pipeline.js stageIo)
        const fold = document.querySelector("details.io-fold#stage-io");
        const sec = fold && fold.querySelector(":scope > .io-block");
        if (sec) { fold.replaceWith(sec); sec.id = "stage-io"; }
        drawBox();
        changed();
        queryIn.focus();
      }}, "×")), acts);
  }
  const matchBtns = MATCH.map(([m, label, what]) => h("button", {type: "button", class: "quiet", "data-mode": m, title: what,
    onclick: () => { SEARCH.mode = m; changed(); }}, label));
  const matchGroup = h("span", {class: "view-toggle se-match", role: "group", "aria-label": "Match"}, matchBtns);
  // One tab stop: the pressed choice. Arrow keys, Home and End move in the group
  matchGroup.addEventListener("keydown", (e) => {
    const all = matchBtns.filter((b) => !b.disabled), i = all.indexOf(document.activeElement);
    const k = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[e.key];
    if (i < 0 || (!k && e.key !== "Home" && e.key !== "End")) return;
    e.preventDefault();
    const to = e.key === "Home" ? all[0] : e.key === "End" ? all[all.length - 1] : all[(i + k + all.length) % all.length];
    for (const b of matchBtns) b.tabIndex = b === to ? 0 : -1;
    to.focus();
  });
  const matchSlot = h("span", {class: "se-match-slot"});
  const sameSlot = h("span", {class: "se-hint", hidden: true});
  const sameRow = h("label", {class: "check se-same", for: "se-same"}, sameBox,
    h("span", {class: "check-label", text: "Include clips from its drive"}));
  const kSel = h("select", {id: "se-k", "aria-label": "Results", disabled: dis || null},
    [...new Set([...K_CHOICES.filter((n) => n <= x.max_k), Number(SEARCH.k)])]
      .sort((a, b) => a - b).map((n) => h("option", {value: String(n), text: String(n)})));
  kSel.value = SEARCH.k;
  kSel.addEventListener("change", () => { SEARCH.k = kSel.value; changed(); });
  const quick = (x.quick || []).map((q) => {
    const vs = q.value.split("|");
    const on = () => vs.every((v) => (SEARCH.filters.get(q.field) || new Set()).has(v));
    const b = h("button", {type: "button", class: "se-chip quick", "data-key": `quick|${q.field}|${q.value}`, onclick: () => {
      const cur = SEARCH.filters.get(q.field) || new Set();
      if (on()) vs.forEach((v) => cur.delete(v)); else vs.forEach((v) => cur.add(v));
      if (cur.size) SEARCH.filters.set(q.field, cur); else SEARCH.filters.delete(q.field);
      changed();
    }}, q.label);
    Object.assign(b, {on, quickField: q.field, quickValues: vs});
    return b;
  });
  // A filter that pressed quick chips hold in full gets no second chip with ×
  const byQuick = (fd, vs) => {
    const on = quick.filter((q) => q.quickField === fd && q.on()), got = new Set(on.flatMap((q) => q.quickValues));
    return on.length > 0 && got.size === vs.size && [...vs].every((v) => got.has(v));
  };
  // An example clip's camera is not pressed: a query by example has no camera condition until you press it. Only a
  // camera that the filter takes gets a chip (clip_index._setup_value)
  const camField = setupBy.get("camera"), setField = setupBy.get("camera_set");
  const camOk = (c) => !!camField && formOf("camera").test(c);
  const camAll = h("button", {type: "button", class: "se-chip", onclick: () => { SEARCH.setup.camera.clear(); changed(); }}, "All");
  const camBox = h("div", {class: "se-cams", role: "group", "aria-label": "Camera"});
  let camChips = [];
  // The rig's order, front first: the index has no counts. A pressed camera and the example's always show
  const CAM_CHIPS = 6;
  let camsOpen = false;
  // Drawn again only when the example changes or N more opens, so a pressed chip keeps the focus
  function drawCams() {
    const ex = isEx() ? exampleCam(SEARCH.example.trim()) : "";
    const known = camField ? camField.values : [];
    const names = [...new Set([...(ex && camOk(ex) && !known.includes(ex) ? [ex] : []), ...known,
      ...[...SEARCH.hitCams].filter(camOk), ...SEARCH.setup.camera])];
    const shown = names.filter((c, i) => camsOpen || i < CAM_CHIPS || c === ex || SEARCH.setup.camera.has(c));
    const rest = names.length - shown.length;
    const more = names.length > CAM_CHIPS && (camsOpen || rest) ? h("button", {type: "button", class: "quiet se-cams-more",
      "aria-expanded": String(camsOpen), onclick: () => {
        camsOpen = !camsOpen;
        drawCams();
        changed();
        const b = camBox.querySelector(".se-cams-more");
        if (b) b.focus();
      }}, camsOpen ? "‹ Fewer" : `${rest} more ›`) : null;
    camChips = shown.map((c) => h("button", {type: "button", class: "se-chip", "data-cam": c,
      title: c === ex ? `${c}: the example clip's camera` : c, onclick: () => {
        const s = SEARCH.setup.camera;
        if (s.has(c)) s.delete(c); else s.add(c);
        changed();
      }}, indexCamName(c, names), c === ex ? h("span", {class: "se-chip-note", text: " · example"}) : null));
    camBox.replaceChildren(...[h("span", {class: "se-label", text: "Camera"}), camAll, ...camChips, more].filter(Boolean));
    roveCams();
  }
  // One tab stop: the pressed chip, else All. So Tab passes the whole list at once
  const roveCams = (at) => {
    const all = [camAll, ...camChips].filter((b) => !b.disabled);
    const stop = at || all.find((b) => b.getAttribute("aria-pressed") === "true" && b !== camAll) || camAll;
    for (const b of [camAll, ...camChips]) b.tabIndex = b === stop ? 0 : -1;
  };
  camBox.addEventListener("keydown", (e) => {
    const all = [camAll, ...camChips].filter((b) => !b.disabled), i = all.indexOf(document.activeElement);
    const k = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[e.key];
    if (i < 0 || (!k && e.key !== "Home" && e.key !== "End")) return;
    e.preventDefault();
    const to = e.key === "Home" ? all[0] : e.key === "End" ? all[all.length - 1] : all[(i + k + all.length) % all.length];
    roveCams(to);
    to.focus();
  });
  // A form error shows on blur or Enter, not at each key: a value is often wrong on the way to a right one. A fix
  // clears it at once. The error's line is kept free, so the row does not move
  const setupIns = SETUP_INPUTS.filter(([k]) => setupBy.has(k)).map(([k, kind, ph, , what]) => {
    const f = setupBy.get(k);
    const input = h("input", {type: "text", id: `se-${k}`, class: "se-setup-in", value: SEARCH.setup[k], placeholder: ph,
      maxlength: 64, spellcheck: "false", autocomplete: "off", disabled: dis || null, title: ro ? RO_TITLE : null});
    let shown = !!setupForm(k);
    const err = h("p", {class: "field-error", id: `se-${k}-error`});
    const check = () => {
      const form = shown ? setupForm(k) : "";
      err.replaceChildren(...(form ? [mark("caution"), h("span", {text: `Use ${form}.`})] : []));
      if (form) { input.setAttribute("aria-invalid", "true"); input.setAttribute("aria-describedby", err.id); }
      else { input.removeAttribute("aria-invalid"); input.removeAttribute("aria-describedby"); }
    };
    const show = () => { shown = !!setupForm(k); check(); };
    input.addEventListener("input", () => { SEARCH.setup[k] = input.value; if (!setupForm(k)) shown = false; changed(); });
    input.addEventListener("blur", show);
    input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); show(); } });
    const pick = lookupPicker(f.label.toLowerCase(), kind, (v) => formOf(k).test(v), (e) => {
      closePopovers();
      SEARCH.setup[k] = e.value;
      input.value = e.value;
      changed();
    });
    pick.btn.disabled = dis;
    pick.btn.setAttribute("aria-label", `Browse ${what}`);
    if (ro) pick.btn.title = RO_TITLE;
    return {check, el: h("span", {class: "se-setup-field"}, h("label", {class: "se-label", for: `se-${k}`, text: f.label}),
      input, pick, err)};
  });
  const moreSay = () => {
    const set = SETUP_INPUTS.filter(([k]) => setupBy.has(k) && SEARCH.setup[k].trim()).map(([k]) => `${k} ${SEARCH.setup[k].trim()}`);
    return set.length ? `More filters: ${set.join(" · ")}` : "More filters";
  };
  const moreSum = setupIns.length ? h("summary", {text: moreSay()}) : null;
  const setupRow = setupIns.length ? h("details", {class: "disclosure se-setup-more", "data-key": "se-setup-more",
    open: SETUP_INPUTS.some(([k]) => setupBy.has(k) && SEARCH.setup[k].trim()) || null},
  moreSum, h("div", {class: "se-setup-row"}, setupIns.map((s) => s.el))) : null;
  const setupBox = camField || setupRow ? h("div", {class: "se-setup", role: "group", "aria-label": "Setup"},
    camField ? camBox : null, setupRow) : null;
  const active = h("div", {class: "se-active", "aria-label": "Filters", role: "group"});
  const coverage = h("div", {class: "se-coverage"});
  // Any of a field's values matches. A number takes its smallest value (N or more)
  const fieldFilter = h("input", {type: "search", class: "filter", placeholder: "Filter fields", spellcheck: "false",
    autocomplete: "off", "aria-label": "Filter the tag fields"});
  const groupsBox = h("div", {class: "se-groups"});
  const addPop = popover("Add filter", h("p", {class: "pop-title", text: "Add a filter"}), fieldFilter, groupsBox);
  addPop.classList.add("wide", "se-add");
  const addBtn = h("button", {type: "button", class: "quiet se-add-btn", disabled: dis || (!tagFields.length && !setField) || null,
    title: ro ? RO_TITLE : null}, "+ Add filter");
  wirePopover(addBtn, addPop);
  const toggleValue = (f, v, only) => {
    const cur = SEARCH.filters.get(f) || new Set();
    if (cur.has(v)) cur.delete(v); else { if (only) cur.clear(); cur.add(v); }
    if (cur.size) SEARCH.filters.set(f, cur); else SEARCH.filters.delete(f);
    changed();
  };
  const GROUP_WORDS = {road_users: "Road users", edge_case: "Edge case", other: "Other"};
  // Its words differ from the Camera chips on purpose: it is a condition on the window, not the clip's own camera
  const SET_LABEL = "Recorded with cameras";
  function setGroup(q) {
    const names = setField ? setField.values : [];
    if (!names.length || (q && !`${SET_LABEL} ${names.map((c) => indexCamName(c, names)).join(" ")}`.toLowerCase().includes(q))) return null;
    const cur = SEARCH.setup.camera_set;
    const count = () => [SET_LABEL, ...(cur.size ? [h("span", {class: "count", text: String(cur.size)})] : [])];
    const sum = h("summary", {}, count());
    const valuesBox = h("div", {class: "se-values"}, names.map((c) => {
      const id = `se-set-${c}`.replace(/[^A-Za-z0-9_-]/g, "_");
      const box_ = h("input", {type: "checkbox", id, checked: cur.has(c) || null});
      box_.addEventListener("change", () => {
        if (box_.checked) cur.add(c); else cur.delete(c);
        sum.replaceChildren(...count());
        changed();
      });
      return h("label", {class: "check", for: id, title: c}, box_, h("span", {class: "check-label", text: indexCamName(c, names)}));
    }));
    return h("div", {class: "se-group"}, h("p", {class: "se-group-name", text: "Setup"}),
      h("ul", {class: "plain-list"}, h("li", {}, h("details", {class: "se-field", open: cur.size || q ? true : null}, sum,
        h("p", {class: "field-hint", text: "The clip's window was also recorded with each ticked camera."}), valuesBox))));
  }
  function drawGroups() {
    const q = fieldFilter.value.trim().toLowerCase();
    const groups = [...new Set(tagFields.map((t) => t.group))];
    groupsBox.replaceChildren(...[...groups.map((g) => {
      const fs = tagFields.filter((t) => t.group === g && (!q || `${t.label} ${t.values.join(" ")}`.toLowerCase().includes(q)));
      if (!fs.length) return null;
      return h("div", {class: "se-group"}, h("p", {class: "se-group-name", text: GROUP_WORDS[g] || cap(g.replace(/_/g, " "))}),
        h("ul", {class: "plain-list"}, fs.map((t) => {
          const cur = SEARCH.filters.get(t.field) || new Set();
          if (t.kind === "bool") {
            return h("li", {}, h("button", {type: "button", class: "lookup-item", "aria-pressed": String(cur.has("true")),
              onclick: () => { toggleValue(t.field, "true", true); drawGroups(); }}, t.label));
          }
          const vals = t.kind === "integer" ? t.values.map((v) => `${v}-`) : t.values;
          const count = (n) => [t.label, ...(n ? [h("span", {class: "count", text: String(n)})] : [])];
          const sum = h("summary", {}, count(cur.size));
          const valuesBox = h("div", {class: "se-values"});
          valuesBox.append(...vals.map((v) => {
            const id = `se-v-${t.field}-${v}`.replace(/[^A-Za-z0-9_-]/g, "_");
            const c = h("input", {type: "checkbox", id, checked: cur.has(v) || null});
            // The box's own state decides, so a box never inverts the filter
            c.addEventListener("change", () => {
              const now = SEARCH.filters.get(t.field) || new Set();
              if (t.kind === "integer") {
                now.clear();
                for (const o of valuesBox.querySelectorAll("input")) if (o !== c) o.checked = false;
              }
              if (c.checked) now.add(v); else now.delete(v);
              if (now.size) SEARCH.filters.set(t.field, now); else SEARCH.filters.delete(t.field);
              sum.replaceChildren(...count(now.size));
              changed();
            });
            return h("label", {class: "check", for: id}, c, h("span", {class: "check-label", text: valWords(v)}));
          }));
          return h("li", {}, h("details", {class: "se-field", open: cur.size || q ? true : null}, sum, valuesBox));
        })));
    }), setGroup(q)].filter(Boolean));
    if (!groupsBox.children.length) groupsBox.append(h("p", {class: "empty-text", text: "No field matches."}));
  }
  fieldFilter.addEventListener("input", drawGroups);
  // Drawn before the first open too: the popover is placed by its height
  drawGroups();
  addPop.addEventListener("toggle", (e) => { if (e.newState === "open") { drawGroups(); fieldFilter.focus({preventScroll: true}); } });
  addBtn.addEventListener("click", () => { if (!addPop.hasAttribute("popover") && !addPop.hidden) drawGroups(); });
  const slot = h("div", {class: "se-status", "aria-live": "polite"});
  const exCmd = ro && !off && isEx() && exOk(SEARCH.example.trim()) ? h("div", {class: "se-cmd"}) : null;
  if (exCmd) {
    api("/api/search/command", {req: JSON.stringify(searchReq())})
      .then((r) => { exCmd.replaceChildren(nextCmd(null, r.command)); paint(); })
      .catch(() => { /* the page's last part has the search with a placeholder */ });
  }
  const roLine = h("p", {class: "operate-note"});
  const roSay = (ex) => prose(ex ? `Read-only: copy this search to run it in a terminal, or start ${cli("ui --operate")} to ` +
    "search here." : `To search here and see the command for these settings, start ${cli("ui --operate")} (the Read-only ` +
    "button at the top shows the command).");
  // A setup value that is not of its form yet gets a line at once that says what the command waits for
  const liveCmd = h("div", {class: "se-live"});
  let cmdSig = null, cmdN = 0, cmdTimer = 0, waitShown = false;
  function drawCmd() {
    const sig = ro || blank() ? null : JSON.stringify(searchReq());
    const bad = !ro && !sig && blank() === setupWhy() ? badSetup() : null;
    const wait = bad ? `The command for these settings shows when ${setupBy.get(bad[0]).label} is ${setupForm(bad[0])}.` : "";
    if ((sig || wait || null) === cmdSig) return;
    cmdSig = sig || wait || null;
    const n = ++cmdN;
    clearTimeout(cmdTimer);
    if (!sig || waitShown) liveCmd.replaceChildren(...(wait ? [h("p", {class: "se-wait", text: wait})] : []));
    waitShown = !!wait;
    if (!sig) return;
    // Read before (a redraw): drawn at once, so nothing under it moves
    if (SEARCH.cmd && SEARCH.cmd.sig === sig) {
      liveCmd.replaceChildren(nextCmd("The search for these settings.", SEARCH.cmd.command));
      return;
    }
    cmdTimer = setTimeout(() => api("/api/search/command", {req: sig})
      .then((r) => {
        SEARCH.cmd = {sig, command: r.command};
        if (n === cmdN) liveCmd.replaceChildren(nextCmd("The search for these settings.", r.command));
      })
      .catch(() => { if (n === cmdN) liveCmd.replaceChildren(); }), CMD_WAIT_MS);
  }
  const runLink = (id) => monoLink(runHref("lake", "search-query", id), id);
  const answeredLine = (f) => {
    const none = !!f.result && f.result.kind === "idle", took = f.backend === "runtime" ? `Answered in ${f.secs} s` : "Answered";
    return [status(none ? "idle" : "ok", f.result ? `${took}: ${none ? "no hits" : f.result.word},` : `${took}:`), " run ",
      runLink(f.run_id), f.hits === "shown" ? (none ? ". Your search below names its conditions." : ". Its hits are below, in Your search.")
        : f.hits === "unread" ? ". Its hits did not load here: open its run." : ". Reading its hits…"];
  };
  function paint() {
    const f = SEARCH.flow, why = blank();
    goBtn.disabled = ro || !!why || SEARCH.busy;
    // no index has its own note above the form
    const near = ro || off ? "" : why || (x.runtime ? "Search answers in seconds from the search runtime, billed per session." : "");
    if (!ro) goBtn.title = why || (SEARCH.busy ? "A search is on its way." : near);
    goWhy.textContent = near;
    const about = near ? "se-go-why" : !ro && off ? "se-no-index" : "";
    if (about) goBtn.setAttribute("aria-describedby", about); else goBtn.removeAttribute("aria-describedby");
    for (const s of setupIns) s.check();
    drawCmd();
    // Only while the example's chip is in the box, and once its command has read
    if (ro) {
      const ex = !!exCmd && isEx() && !!exCmd.firstChild;
      roLine.replaceChildren(...roSay(ex));
      slot.replaceChildren(roLine, ...(ex ? [exCmd] : []));
      return;
    }
    const searchFail = () => {
      const eb = errorBlock(f.title, f.text, f.next);
      if (f.out) {
        eb.append(h("div", {class: "error-next"}, h("button", {type: "button", class: "quiet show-output", onclick: () =>
          showOutput(`${f.out.label}, launch #${f.out.id}`, f.out.lines.join("\n"), f.out.lines.length)}, "Show output")));
      }
      return eb;
    };
    const said = f.phase === "checking" ? [status("running", "Checking the search…")]
      : f.phase === "confirm" ? [h("span", {class: "se-said", text: f.backend === "instance"
        ? "A search instance bills for minutes: it starts after you confirm." : "The search starts after you confirm."})]
        : f.phase === "searching" ? [status("running", f.backend === "runtime" ? "Searching…" : "Launching a search instance…")]
          : f.phase === "launched" ? [note("info", [code(cli("search query")), " launched a search instance: ", runLink(f.run_id),
            ". Input and output shows its hits when it ends, about 8–12 minutes for a text query (keyword and example " +
            "searches load no model and are faster). Its page shows it running until then."])]
            // The run link alone until showHits puts the hits in Input and output (readHits)
            : f.phase === "answered" ? answeredLine(f)
              : f.phase === "failed" ? [searchFail()]
                : f.said ? [h("span", {class: "se-said", text: f.said})]
                  // why Search is off, or what it costs, is in goWhy, not here
                  : [];
    slot.replaceChildren(...said.filter(Boolean));
  }
  const list = launchLists("Searches this session", "earlier|#/step/search");
  list.classList.add("uploads");
  list.hidden = true;
  // An answer or a failure belongs to the input it was for
  function changed() {
    const ex = isEx();
    const f = SEARCH.flow;
    if (["failed", "answered"].includes(f.phase) || f.said) {
      if (f.sig !== JSON.stringify(searchReq())) SEARCH.flow = {phase: "idle"};
    }
    for (const b of matchBtns) {
      b.setAttribute("aria-pressed", String(!ex && b.dataset.mode === SEARCH.mode));
      b.disabled = dis;
      b.tabIndex = b.dataset.mode === SEARCH.mode ? 0 : -1;
    }
    // An empty form keeps Match, so a match can be picked before the text
    const alone = searchAlone() && !!filterText();
    // Putting the same node back blurs its focused choice. A span takes no focus, so its title alone is not read
    const aloneSay = "No ranking: the first clips that match the filter, in clip key order.";
    const want = ex ? h("span", {class: "se-match-ex", text: "Visual similarity"})
      : alone ? h("span", {class: "se-match-ex", title: aloneSay}, "Filter only",
        h("span", {class: "sr-only", text: `. ${aloneSay}`})) : matchGroup;
    if (matchSlot.firstChild !== want) matchSlot.replaceChildren(want);
    // Words finds captioned clips only
    const cov = COVERAGE, wordsBtn = matchBtns.find((b) => b.dataset.mode === "keyword");
    const words = cov && cov.windows ? ` ${cov.captioned} of ${plural(cov.windows, "clip")} here have a caption.` : "";
    if (wordsBtn) wordsBtn.title = MATCH.find(([m]) => m === "keyword")[2] + words;
    if (ex) sameSlot.replaceChildren(sameRow); else sameSlot.replaceChildren();
    sameSlot.hidden = !ex;
    for (const q of quick) { q.setAttribute("aria-pressed", String(q.on())); q.disabled = dis; if (ro) q.title = RO_TITLE; }
    camAll.setAttribute("aria-pressed", String(!SEARCH.setup.camera.size));
    if (moreSum) moreSum.textContent = moreSay();
    for (const b of [camAll, ...camChips]) { b.disabled = dis; if (ro) b.title = RO_TITLE; }
    for (const b of camChips) b.setAttribute("aria-pressed", String(SEARCH.setup.camera.has(b.dataset.cam)));
    roveCams(camBox.contains(document.activeElement) ? document.activeElement : undefined);
    const chip = (say, drop) => h("button", {type: "button", class: "se-chip on", "aria-label": `Remove the filter ${say}`,
      disabled: dis || null, onclick: () => { drop(); changed(); }}, say, h("span", {class: "se-chip-x", "aria-hidden": "true", text: "×"}));
    // Clear all leaves the filters of pressed quick chips to those chips
    const shownTags = [...SEARCH.filters].filter(([fd, vs]) => vs.size && !byQuick(fd, vs));
    const tagChips = shownTags.map(([fd, vs]) => {
      const t = byField.get(fd);
      return chip(t && t.kind === "bool" ? t.label : `${t ? t.label : fd}: ${[...vs].map(valWords).join(" or ")}`,
        () => SEARCH.filters.delete(fd));
    });
    // One chip for all the Recorded with cameras: they AND
    const sets = [...SEARCH.setup.camera_set], setNames = setField ? setField.values : [];
    const setCams = [...new Set([...setNames, ...sets])];
    const filterChips = [...tagChips, ...(sets.length ? [chip(`Recorded with: ${sets.map((c) => indexCamName(c, setCams)).join(" and ")}`,
      () => SEARCH.setup.camera_set.clear())] : [])];
    // Only nodes: replaceChildren writes a null as the text "null"
    active.replaceChildren(...filterChips, ...(filterChips.length > 1 ? [h("button", {type: "button", class: "quiet se-clear", disabled: dis || null,
      onclick: () => { for (const [fd] of shownTags) SEARCH.filters.delete(fd); SEARCH.setup.camera_set.clear(); changed(); }}, "Clear all")] : []));
    active.hidden = !filterChips.length;
    coverage.replaceChildren(...([...SEARCH.filters].some(([, vs]) => vs.size) && cov && cov.windows && !cov.tagged
      ? [nextCmd(note("warn", "No clip is tagged yet, so a filter matches nothing. Tag the clips first."), x.tags_cmd)] : []));
    paint();
  }
  drawBox();
  SEARCH.paint = paint;
  SEARCH.list = list;
  // A redraw keeps the keyboard focus on the chip that had it
  SEARCH.cams = () => {
    if (!camBox.isConnected) return;
    const was = camBox.contains(document.activeElement) ? document.activeElement : null;
    drawCams();
    changed();
    const again = !was ? null : was === camAll ? camAll : camChips.find((b) => b.dataset.cam === was.dataset.cam);
    if (again) again.focus();
  };
  changed();
  // A search still on its way follows on after a redraw or a return to the page
  if (!ro) {
    if (SEARCH.launches) syncSearchList(SEARCH.launches, true);
    api("/api/launches").then((r) => syncSearchList(r.launches || [])).catch(() => { /* the list stays hidden */ });
    if (["searching", "launched"].includes(SEARCH.flow.phase)) followSearch(onHits);
    else if (SEARCH.flow.phase === "answered" && SEARCH.flow.hits === "reading" && onHits) readHits(onHits);
  }
  if (!COVERAGE) {
    api("/api/data/sources").then((d) => {
      const c = (d.sources || []).map((s) => s.captions || {}).reduce((a, s) => ({windows: a.windows + (+s.windows || 0),
        captioned: a.captioned + (+s.captioned || 0), tagged: a.tagged + (+s.tagged || 0)}), {windows: 0, captioned: 0, tagged: 0});
      COVERAGE = c;
      if (box.isConnected) changed();
    }).catch(() => { /* coverage is a hint only: without it the warnings stay off */ });
  }
  // The Setup row comes before the tag filters: the camera is the first thing to narrow
  const controls = h("div", {class: "se-controls"}, box, goWhy,
    h("div", {class: "se-row"}, h("span", {class: "se-match-wrap"}, h("span", {class: "se-label", text: "Match"}), matchSlot),
      h("label", {class: "se-k", for: "se-k"}, "Results", kSel), sameSlot),
    setupBox,
    h("div", {class: "se-quick", role: "group", "aria-label": "Quick filters"}, quick,
      h("span", {class: "lookup-wrap"}, addBtn, addPop)),
    active, coverage);
  return section("Search clips", {info, cls: "se-section"}, noIndex, controls, slot, ro ? null : liveCmd, ro ? null : list, noRuntime);
}

// The launch note (the same form on every page that launches)
function startedNote(label, id, items, links) {
  const n = note("info", [code(label), ` started, launch #${id}. `, showOutputButton(items, id)]);
  const ls = (links || []).filter(Boolean);
  return ls.length ? h("div", {class: "started-note"}, n, h("div", {class: "actions"}, ls)) : n;
}
const showOutputButton = (items, id) => h("button", {type: "button", class: "quiet show-output",
  "aria-label": `Show the output of launch #${id}`, onclick: () => showLaunch(items, id)}, "Show output");
// Focus the summary too, so the screen reader goes to the same place
function showLaunch(items, id) {
  const el = items.get(id);
  if (!el) return;
  const outer = el.parentElement && el.parentElement.closest("details");   // a launch in a closed Earlier attempts
  if (outer) outer.open = true;
  const det = el.querySelector("details");
  if (det) { det.open = true; OPEN_OUT.set(id, true); }
  el.scrollIntoView({block: "start"});
  const sum = det && det.querySelector(":scope > summary");
  if (sum) sum.focus({preventScroll: true});
}

// Not redrawn: each item changes only its content, so focus, open state and output scroll survive the update every 3 s
function syncLaunches(list, xs, items, msg) {
  if (!xs.length) {
    items.clear();
    list.replaceChildren(h("p", {class: "empty-text", text: "None yet."}));   // the section note says this session
    return;
  }
  placeLaunches(list, xs, items, msg);
}
function placeLaunches(list, xs, items, msg) {
  for (const el of [...list.children]) if (!el.classList.contains("launch-item")) el.remove();
  xs.forEach((x, i) => {
    let el = items.get(x.id);
    if (el) el.update(x); else { el = launchItem(x, msg); items.set(x.id, el); }
    if (list.children[i] !== el) list.insertBefore(el, list.children[i] || null);
  });
  while (list.children.length > xs.length) list.lastElementChild.remove();
}
// One items map, so an item that moves between the two lists is not rebuilt. empty: the top list's text when empty
function launchLists(title, key) {
  const now = h("div", {}), restList = h("div", {}), sum = h("summary");
  const rest = h("details", {class: "disclosure launch-rest", "data-key": key, hidden: true}, sum, restList);
  const el = h("div", {class: "launch-lists"}, now, rest);
  el.sync = (xs, ys, items, msg, empty) => {
    if (!xs.length && !ys.length) items.clear();
    placeLaunches(now, xs, items, msg);
    if (!xs.length && empty) now.replaceChildren(h("p", {class: "empty-text", text: empty}));
    placeLaunches(restList, ys, items, msg);
    rest.hidden = !ys.length;
    sum.textContent = `${title} (${ys.length})`;
  };
  el.fail = (box, items) => {
    items.clear();
    restList.replaceChildren();
    rest.hidden = true;
    now.replaceChildren(box);
  };
  return el;
}

function launchItem(x, msg) {
  // Connect and the desktop apps are port forwards, so the stop button is Disconnect
  const app = x.desktop === "app";
  const connect = x.desktop === "connect" || app;
  const st = h("span", {class: "launch-status"});
  const links = h("span", {class: "launch-links"});
  const at = h("span", {class: "launch-meta"});
  const stopSlot = h("span", {class: "launch-stop"});
  const pre = h("pre", {tabindex: 0, role: "region", "aria-label": `Output of ${x.label}`});
  const sum = h("summary");
  const what = x.command || x.what;
  const whatEl = what ? h("div", {class: "launch-what"}, h("code", {text: maskErr(what)}),
    x.command ? copyButton(x.command, "Copy", "Copy the command") : null) : null;
  const det = h("details", {}, sum, pre);
  let auto = null;   // the open state that the code set. Only a change by the user goes into OPEN_OUT
  det.addEventListener("toggle", () => { if (det.open !== auto) OPEN_OUT.set(x.id, det.open); });
  const stop = h("button", {type: "button", class: connect ? "danger small" : "quiet small",
    title: app ? "Closes the proxy and the SSM port forward; the app keeps running on the workbench"
      : connect ? "Ends the SSM port forward" : x.desktop ? "Stops following; the AWS work keeps running"
        : "Stops following; the AWS work keeps running. On the direct EC2 path a Spot reclaim after this is not relaunched",
    onclick: async () => {
      try { await post("/api/launch/stop", {id: x.id}); } catch (e) {
        if (msg) msg.replaceChildren(errorBlock(connect ? "Could not disconnect." : "Could not stop following.", e.message || String(e)));
      }
    }}, connect ? "Disconnect" : "Stop following");
  // A workbench plan is a Check on its page, so its line says Check, not Dry run
  const dryWord = x.desktop === "plan" ? "Check" : "Dry run";
  const label = x.desktop === "plan" ? String(x.label).replace(/ \(dry run\)$/, " (check)") : x.label;
  const el = h("div", {class: "launch-item"}, h("div", {class: "launch-head"}, h("code", {class: "label", text: label}), st, links,
    h("span", {class: "spacer"}), h("span", {class: "launch-meta", text: `#${x.id}`}), at, stopSlot), whatEl, det);
  let was, linked;
  el.update = (y) => {
    const exit = `${y.exit_code}|${y.app_url || ""}`;
    if (exit !== was) {
      const first = was === undefined;
      was = exit;
      st.replaceChildren(y.exit_code === null ? status("running", app ? (y.app_url ? "Open" : "Opening") : connect ? "Connected"
        : y.dry_run ? `${dryWord} running` : "Running")
        : y.exit_code === 0 ? status("ok", y.dry_run ? `${dryWord} passed` : "Done")
          : status("failed", y.dry_run ? `${dryWord} failed` : `Exit ${y.exit_code}`));
      const focused = stopSlot.contains(document.activeElement);
      stopSlot.replaceChildren(...(y.exit_code === null ? [stop] : []));
      if (focused && y.exit_code !== null) sum.focus({preventScroll: true});
      // Keep it open while it runs and when it fails (after the user opens or closes it, follow the user)
      if (first && OPEN_OUT.has(y.id)) { auto = OPEN_OUT.get(y.id); det.open = auto; }
      else if (!OPEN_OUT.has(y.id)) { auto = y.exit_code === null || y.exit_code !== 0; det.open = auto; }
    }
    const dir = y.stage && CONFIG.launch && CONFIG.launch.stages[y.stage] ? CONFIG.launch.stages[y.stage].runs_dir : null;
    const url = y.exit_code === null && y.app_url ? y.app_url : "";
    const key = `${y.run_id}|${y.execution_arn}|${url}`;
    if (key !== linked) {
      linked = key;
      // An upload is not a run: its drive ID links to the drive page
      const openRun = (b, d) => h("a", {href: runHref(b, d, y.run_id), title: `RUN_ID=${y.run_id}`}, "Open run");
      links.replaceChildren(...[y.run_id && dir && !y.dry_run ? openRun("gpu", dir) : null,
        (y.search || y.search_save) && y.run_id && !y.dry_run ? openRun("lake", "search-query") : null,
        y.ingest && y.drive && !y.dry_run ? monoLink(`#/drive/${enc(y.drive)}`, `drive ${y.drive}`) : null,
        y.execution_arn ? link(`#/exec/${enc(y.execution_arn)}`, "Execution") : null,
        url ? appLink(url, deskApp(y.app) && deskApp(y.app).title) : null].filter(Boolean));
    }
    at.textContent = ago(y.started);
    if (y.started) at.title = `${when(y.started)}, ${local(y.started)}`;
    const text = mask(y.lines.join("\n")) || "(no output yet)";
    if (pre.textContent !== text) {
      const atEnd = pre.scrollHeight - pre.clientHeight - pre.scrollTop < 8;
      pre.textContent = text;
      if (atEnd) pre.scrollTop = pre.scrollHeight;
    }
    sum.textContent = `Output, ${plural(y.lines.length, "line")}`;
  };
  el.update(x);
  setTimeout(() => { pre.scrollTop = pre.scrollHeight; }, 0);
  return el;
}

export {ncorePath, openInNcore, deskButton, INSTANCE_STATE, takeFocus, viewDesktop, CHECKS, outcomeOf, CHECK_BAD, dryRunForm,
  checkCounts, viewChecks, viewCache, viewLaunch, uploadSection, pavBlock, searchSection, searchAnswered, searchMine, searchExample, searchOurs, searchHitCams,
  searchWith, condsSaid, stationOf, condsWords, searchWords, searchCamWords, noHitsParts, lineageSection, showOutput, uriText,
  driverWord, keyLabel, formField, exampleWords};

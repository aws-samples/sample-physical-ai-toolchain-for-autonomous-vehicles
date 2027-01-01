// Routing (#/…), the menu, the masthead lamps and the page start.

import {$, h, enc, keep, link, code, prose, sentence, status, bucketWord, runsDir} from "./dom.js";
import {CONFIG, api, loadConfig, stepOfDir, stepCrumb, keptView, fromKept, clearKept, reread, whenBehind, slower, throttled,
  redrawStart, redrawEnd, pageIdle, noteInput, IDLE_REDRAW_MS} from "./api.js";
import {render, closePopovers, wirePopover, forgetPopover, openPopover, onPopoverClosed, popover, dgroup, renderDetail,
  fitDetail, moreBelow, errorBlock, errorBox, pageSkeleton, crumbs, pageHeader, returnFocus, closeViewer, FOCUSABLE, focusKey,
  markScrollers, readOnlyBody, jumpTo, dockCommands} from "./parts.js";
import {CHART_DATA, ACTIVITY, SM_P, SM_VAL, EXEC_VAL} from "./graphs.js";
import {stripSkeleton, wireStripToggle, pendingLine, updated, stripAgain, setUpdating, setRefreshing, paintStations, renderStrip, lineInfo, connNext,
  connFacts, viewHome, viewStep} from "./pipeline.js";
import {viewRun, viewExec, viewDrive, viewJob, viewBrowse, viewDir} from "./run.js";
import {viewClip, clipFocus} from "./hits.js";
import {takeFocus, viewDesktop, viewChecks, viewCache, viewLaunch} from "./ops.js";
import {renderBand, viewFlywheel} from "./flywheel.js";
import {viewBench} from "./bench.js";
import {viewPins} from "./pins.js";
import {viewData, viewCoverage} from "./data.js";
import {viewAgent} from "./agent.js";
import {viewScenarios} from "./scenarios.js";

let TIMER = null;      // reloads the current view
let LAUNCH_TIMER = null;
let TICK = null;       // start's next redraw
// The redraw of the line, home and the Flywheel page. The server's SHARED_S (pipeline_cli/ui/app.py) must stay
// below it.
const REDRAW_MS = 60000;
// again: the view's next reload after ms. While hold() is true it waits: a redraw must not disturb typing. The next
// route() stops it and pollAgain. This module owns the timers because an imported binding is read-only. Only a reload
// of 10 s or more reads AWS, so only it backs off (api.js slower).
let POLL = null;       // {hash, ms, hold}: the poll that this address's view asked for
let AGAIN_N = 0;       // so that route() sees whether its view called again()
function again(ms, hold, retry) {
  AGAIN_N += 1;
  if (!retry) POLL = {hash: location.hash, ms, hold};
  TIMER = setTimeout(() => {
    if (document.visibilityState !== "visible" || mediaInUse() || (hold && hold())) { again(ms, hold, retry); return; }
    const began = redrawStart();
    route().catch((e) => { console.error(e); }).finally(() => { if (ms >= 10000) redrawEnd(began); });
  }, ms >= 10000 ? Math.max(slower(ms), pageIdle() ? IDLE_REDRAW_MS : 0) : ms);
}
// A redraw would end full screen, move a playing video (data-bar, data-held) or lose the place of one paused outside a
// kept block (data-keep). Hover previews have no transport (data-bar).
const mediaInUse = () => !!document.fullscreenElement
  || [...document.querySelectorAll("#view video[data-bar], #detail video[data-bar]")]
    .some((v) => (!v.paused && !v.ended) || v.dataset.held
      || (!v.closest("[data-keep]") && v.currentTime > 0 && !v.ended));
function pollAgain(fn) { LAUNCH_TIMER = setTimeout(fn, 3000); }
let HERE = null;       // "you are here" of a job or execution view, known after it loads
// A slow view can end after the user opened another. A stale route puts SHOWN back in the same task, before the browser
// paints.
let GEN = 0;
let FIRST_DRAW = true;   // the first skeleton counts its wait from the page's load
let DRAWN = 0;         // the newest route that drew (SHOWN holds its draw)
let SHOWN = null;      // {hash, view, detail, hidden, focus}
const shownNow = (hash) => ({hash, view: [...$("view").childNodes], detail: [...$("detail").childNodes], hidden: $("detail").hidden,
  focus: document.activeElement});
function putBack() {
  const x = SHOWN;
  if (!x || x.hash !== location.hash) return;
  const same = (el, nodes) => el.childNodes.length === nodes.length && nodes.every((n, i) => el.childNodes[i] === n);
  const main = $("view"), d = $("detail");
  if (same(main, x.view) && same(d, x.detail)) return;
  main.replaceChildren(...x.view);
  d.replaceChildren(...x.detail);
  d.hidden = x.hidden;
  if (x.focus && x.focus.isConnected && (!document.activeElement || document.activeElement === document.body)) {
    x.focus.focus({preventScroll: true});
  }
  // The stale draw dropped the newer view's charts and graphs: draw it again
  if (main.querySelector("canvas") || d.querySelector(".sfn-graph")) route();
}
let ROUTED = false;    // after the first view, a new view focuses its heading
let HEALTH = null;     // /api/health and its read time (every 60 s)
// --- Menu (☰) --------------------------------------------------------------------------------------------------------
function setupMenu() {
  const btn = $("menu-button"), menu = $("menu");
  const show = (open) => {
    menu.hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
    btn.setAttribute("aria-label", open ? "Close menu" : "Menu");
    btn.title = open ? "Close menu" : "Menu";
    if (open) { const first = menu.querySelector("a"); if (first) first.focus(); }
  };
  btn.addEventListener("click", (e) => { e.stopPropagation(); show(menu.hidden); });
  menu.addEventListener("click", (e) => { if (e.target.closest("a")) show(false); });
  document.addEventListener("click", (e) => { if (!menu.hidden && !menu.contains(e.target)) show(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !menu.hidden) { show(false); btn.focus(); } });
  menu.addEventListener("focusout", (e) => { if (!menu.contains(e.relatedTarget) && e.relatedTarget !== btn) show(false); });
  // Shift+Tab out of ☰ closes it too. Opening moves focus inside, so it stays open.
  btn.addEventListener("focusout", (e) => { if (!menu.hidden && e.relatedTarget && !menu.contains(e.relatedTarget)) show(false); });
  // Focus goes back to ☰ first, so a keyboard user keeps their place
  $("refresh-all").addEventListener("click", () => { btn.focus(); show(false); refreshAll(null, true); });
  placeMenuButton();
  if (HEAD_MQ) HEAD_MQ.addEventListener("change", placeMenuButton);
}
// Below 1024 px ☰ is on the masthead's first row, so the DOM puts it before the readouts: Tab follows the rows.
// moveBefore keeps focus and the open state. Without it, focus is restored after the move.
const HEAD_MQ = typeof matchMedia !== "undefined" ? matchMedia("(max-width: 1023px)") : null;
function placeMenuButton() {
  const btn = $("menu-button"), menu = $("menu"), meta = document.querySelector(".head-meta");
  if (!btn || !menu || !meta || meta.parentElement !== btn.parentElement) return;
  const head = btn.parentElement;
  const narrow = !!HEAD_MQ && HEAD_MQ.matches;
  if (narrow ? btn.nextElementSibling === menu && menu.nextElementSibling === meta : meta.nextElementSibling === btn) return;
  const had = document.activeElement;
  const put = (el, ref) => (typeof head.moveBefore === "function" ? head.moveBefore(el, ref) : head.insertBefore(el, ref));
  if (narrow) { put(btn, meta); put(menu, meta); } else { put(btn, meta.nextSibling); put(menu, btn.nextSibling); }
  if (had && had !== document.activeElement && (btn === had || menu.contains(had))) had.focus({preventScroll: true});
}
function markMenu(view, rest) {
  const here = view === "launch" ? "#/launch" : view === "checks" ? "#/checks"
    : view === "cache" ? "#/cache" : view === "pins" ? "#/pins" : view === "flywheel" ? "#/flywheel" : view === "bench" ? "#/bench"
    : view === "data" || view === "coverage" ? "#/data" : view === "scenarios" ? "#/scenarios"
    : view === "agent" ? "#/agent"
    : view === "desktop" ? `#/desktop${rest[0] ? `/${rest[0]}` : ""}` : !view ? "#/" : null;
  for (const a of [...$("menu").querySelectorAll("a"), $("line-title")]) {
    if (a.getAttribute("href") === here) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
}
// Fix typed or kept addresses in place (Back does not return to them). A ?mode= after the # moves before it, where the
// server reads it.
const OLD_OVERVIEW = "#/overview";
const SHORT = {"#/search": "#/step/search"};
let TO_DRIVES = false;
function oldOverview() {
  const url = new URL(location.href);
  const [path, query] = url.hash.split("?");
  const q = new URLSearchParams(query || ""), mode = q.get("mode");
  if (path !== OLD_OVERVIEW && !SHORT[path] && !q.has("mode")) return;
  if (["auto", "light", "dark"].includes(mode)) {
    url.searchParams.set("mode", mode);
    document.documentElement.dataset.mode = mode;
    if (!$("look").hidden) paintLook();
  }
  q.delete("mode");
  const to = path === OLD_OVERVIEW ? "#/" : SHORT[path] || path;
  url.hash = `${to}${q.size ? `?${q}` : ""}`;
  history.replaceState(history.state, "", url);
  if (path === OLD_OVERVIEW) TO_DRIVES = true;
}

// --- Routing (#/…) ---------------------------------------------------------------------------------------------------
const hashParts = () => location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
// The line's "you are here" stage
function currentStage() {
  const [v, a, b] = hashParts();
  if (v === "step") return a;
  if ((v === "run" || v === "dir") && CONFIG) { const s = stepOfDir(a, b); return s ? s.id : null; }
  if (v === "drive" || v === "clip") return "ingest";   // a clip page is under its drive
  if (v === "job" || v === "exec") return HERE;
  return null;
}
// Move "you are here" without a reload of the strip
function markStation(id) {
  HERE = id || null;
  paintStations();
}
// SSM contract key → stage. The improve loop maps to the stage with loops. pai-auto-loop starts with NuRec.
function stageOfMachine(m) {
  if (!CONFIG || !m) return null;
  if (m === "improve-loop-state-machine-arn") return (CONFIG.steps.find((s) => s.loops) || {}).id || null;
  const name = m.replace(/-stage-state-machine-arn$|-state-machine-arn$/, "");
  const st = CONFIG.launch && CONFIG.launch.stages[name];
  const s = stepOfDir("gpu", st ? st.runs_dir : name === "loop" ? "nurec" : name);
  return s ? s.id : null;
}
const ERR_TITLE = {"": "Could not load the Overview.", run: "Could not load this run.", step: "Could not load this stage.",
  job: "Could not load this job.", exec: "Could not load this execution.", browse: "Could not load this folder.", dir: "Could not load this folder.",
  drive: "Could not load this drive.", desktop: "Could not load the workbenches.", launch: "Could not load the launches.",
  checks: "Could not load the checks.", cache: "Could not load the cache.", pins: "Could not load the pins.",
  flywheel: "Could not load the flywheel.", bench: "Could not load the benchmarks.", data: "Could not load the datasets.",
  coverage: "Could not load the ODD coverage.",
  agent: "Could not load the agent guard.", clip: "Could not load this clip.", scenarios: "Could not load the scenarios."};

// Execution ARN → SSM contract key, from the machine names of orchestration_stack.py (pai-auto-stage-nurec →
// nurec-stage-state-machine-arn).
function machineOfArn(arn) {
  const m = /^pai-auto-(stage-)?([\w-]+)$/.exec(String(arn || "").split(":")[6] || "");
  return m ? `${m[2]}-${m[1] ? "stage-" : ""}state-machine-arn` : null;
}
// A gone execution (404: Step Functions keeps its history for 90 days) links to its stage to pick a newer one. A
// missing page under another (UP_PAGE) links back to its parent.
const UP_PAGE = {bench: () => ["Benchmarks", "#/bench"], flywheel: () => ["the Flywheel", "#/flywheel"],
  job: () => ((s) => (s ? [s.title, `#/step/${s.id}`] : null))(CONFIG.steps.find((x) => (x.queues || []).length))};
function failBox(view, rest, e) {
  const st = view === "exec" && e.status === 404 ? stageOfMachine(machineOfArn(rest.join("/"))) : null;
  const s = st && CONFIG.steps.find((x) => x.id === st);
  if (!s) return [errorBox(e, ERR_TITLE[view || ""], UP_PAGE[view] && rest.length ? UP_PAGE[view]() : null)];
  return [errorBlock(ERR_TITLE.exec, sentence(e.message || String(e)), "Open the stage to pick a newer execution."),
    h("div", {class: "actions"}, link(`#/step/${s.id}`, `Open ${s.title}`, "btn"))];
}

// An execution view that failed to load has no HERE: its ARN names the state machine.
function stageOfView(view, rest) {
  const st = currentStage() || (view === "exec" ? stageOfMachine(machineOfArn(rest.join("/"))) : null);
  return (st && CONFIG.steps.find((x) => x.id === st)) || null;
}
// A failed view keeps its breadcrumb and heading: the user can go back to the stage and copy the ID.
const PAGE_NAME = {launch: "Launch a run", desktop: "GPU workbench", checks: "Checks", cache: "Cache", pins: "Pins",
  flywheel: "Flywheel", bench: "Benchmarks", data: "Datasets", coverage: "ODD coverage", agent: "Agent guard", scenarios: "Scenarios"};
function failHead(view, rest) {
  if (!view) return [];
  const arn = rest.join("/");
  const s = stageOfView(view, rest);
  const label = view === "step" ? (s ? s.title : rest[0]) : view === "run" ? rest[2] : view === "exec" ? arn.split(":")[7] || arn
    : view === "job" ? rest[0] : view === "drive" ? (rest[0] ? `Drive ${rest[0]}` : null) : view === "browse" ? rest[1]
      : view === "dir" ? (rest[1] ? runsDir(rest[1]) : null) : view === "clip" ? rest[0] || null : PAGE_NAME[view] || null;
  const trail = [["Overview", "#/"], s && view !== "step" ? stepCrumb(s) : null,
    view === "run" && rest[1] ? [runsDir(rest[1]), `#/dir/${enc(rest[0])}/${enc(rest[1])}`] : null,
    view === "browse" ? [bucketWord(rest[0]), null, "label"] : null, label ? [label] : null];
  return [crumbs(...trail.filter(Boolean)),
    label ? pageHeader(label, {mono: ["run", "exec", "job", "browse", "dir", "clip"].includes(view)}) : null];
}

// Tab title: status word · ID or name · section, so a row of tabs shows which run did what. Only run, job and execution
// views get a status word: a stage's lamp is its newest item's.
const APP = "Physical AI Toolchain for Autonomous Vehicles";
// A pipeline execution's name: <pipeline>-<pipeline ID> (a ULID: RUN_ID_RE of stacks/layout.py)
const PIPELINE_NAME = /^([a-z][a-z-]*-)([0-7][0-9a-hjkmnp-tv-z]{25})$/;
// Cut a long name: words keep their start, an ID loses its middle. A ULID (26 characters) stays whole.
function titleName(t) {
  // words: cut at the last " · " that fits, so no value is cut in half (Start 3… would read as 3 s)
  if (/\s/.test(t)) {
    if (t.length <= 40) return t;
    const c = t.slice(0, 40), m = [...c.matchAll(/\s·\s/g)].pop();
    return `${(m ? c.slice(0, m.index) : c.slice(0, 39)).trimEnd()}…`;
  }
  const p = PIPELINE_NAME.exec(t);
  if (p) return `${p[1]}…${p[2].slice(-6)}`;
  return t.length > 28 ? `${t.slice(0, 13)}…${t.slice(-14)}` : t;
}
function setTitle(view, rest, loadFailed, missing) {
  const main = $("view");
  const h1 = view ? main.querySelector(".page-head h1") : null;
  const s = stageOfView(view, rest);
  const name = !view ? "Overview" : h1 ? h1.textContent.trim() : null;
  const lamp = ["run", "job", "exec"].includes(view) && main.querySelector(".page-head .status-line .status .word");
  const word = loadFailed ? "Could not load" : missing ? "No page" : lamp ? lamp.textContent : null;
  // A view of no stage takes its section from its breadcrumb
  const crumb = view && !s ? main.querySelector("nav.crumbs > :not(.sep):nth-child(3):not([aria-current])") : null;
  const part = s ? s.title : crumb ? crumb.textContent.trim() : null;
  document.title = [word, name ? titleName(name) : null, part && part !== name ? part : null, APP].filter(Boolean)
    .join(" · ");
}

// An unknown address does not show home silently: the address would stay wrong.
function viewMissing() {
  render(crumbs(["Overview", "#/"]), errorBlock(`No page at ${location.hash}.`, null, "Open the Overview, or pick a page in the menu at the top right."),
    h("div", {class: "actions"}, link("#/", "Open the Overview", "btn")));
  renderDetail();
}

// A reload of the same view keeps focus, open details, filters and log scroll (snapshot, restore). A details' key is
// data-key (stable when a heading count changes), else its summary.
const summaryOf = (d) => { const s = d.querySelector(":scope > summary"); return d.dataset.key || (s ? s.textContent : ""); };
// Focus in a popover goes back to its opener: the redraw closes the popover.
function focusTarget(a, main) {
  const pop = a && a.closest ? a.closest(".popover") : null;
  const opener = pop && pop.id ? main.querySelector(`[aria-controls="${CSS.escape(pop.id)}"]`) : null;
  return opener || a;
}
function snapshot(main) {
  const a = focusTarget(document.activeElement, main);
  let focus = null;
  if (a && a !== main && main.contains(a)) {
    const k = focusKey(a);
    focus = [k, [...main.querySelectorAll(FOCUSABLE)].filter((x) => focusKey(x) === k).indexOf(a), a.id || null];
  }
  const open = new Map();
  for (const d of main.querySelectorAll("details")) {
    if (d.closest(".launch-item")) continue;   // OPEN_OUT remembers the launch output
    const k = summaryOf(d);
    open.set(k, [...(open.get(k) || []), d.open]);
  }
  // A media block (data-keep) survives a redraw whole: its video keeps its time and does not load again (/api/object
  // is no-store)
  return {focus, open, keep: new Map([...main.querySelectorAll("[data-keep]")].map((e) => [e.dataset.keep, e])),
    filters: [...main.querySelectorAll("input.filter")].map((x) => [x.placeholder, x.value]),
    pres: [...main.querySelectorAll("pre")].map((p) => [p.scrollTop, p.scrollHeight - p.clientHeight - p.scrollTop < 8])};
}
// A new block gives its place to the kept block of its key. A block inside one that went back is out of the page:
// skip it.
function keepMedia(root, snap) {
  for (const n of [...root.querySelectorAll("[data-keep]")]) {
    if (!n.isConnected) continue;
    const old = snap.keep.get(n.dataset.keep);
    // An old block goes back once (two blocks of one key: the second stays new)
    if (old && old !== n && !old.isConnected) n.replaceWith(old);
  }
}
function restore(main, snap) {
  const seen = new Map();
  for (const d of main.querySelectorAll("details")) {
    if (d.closest(".launch-item")) continue;
    const k = summaryOf(d), i = seen.get(k) || 0;
    seen.set(k, i + 1);
    const was = (snap.open.get(k) || [])[i];
    if (was !== undefined) d.open = was;
  }
  for (const [ph, value] of snap.filters) {
    const input = [...main.querySelectorAll("input.filter")].find((x) => x.placeholder === ph);
    if (input && value) { input.value = value; input.dispatchEvent(new Event("input")); }
  }
  const pres = [...main.querySelectorAll("pre")];
  if (pres.length === snap.pres.length) pres.forEach((p, i) => { p.scrollTop = snap.pres[i][1] ? p.scrollHeight : snap.pres[i][0]; });
  if (!snap.focus) return;
  const [k, i, id] = snap.focus;
  const same = [...main.querySelectorAll(FOCUSABLE)].filter((x) => focusKey(x) === k);
  // An element whose text changed: find it by id
  const el = same[i] || same[0] || (id && main.querySelector(`#${CSS.escape(id)}`));
  if (el && !el.disabled) el.focus({preventScroll: true}); else focusHead(false);
}
// On a new view, focus the heading: a screen reader announces the view. After a failed load, the error block.
function focusHead(scroll, loadFailed) {
  const main = $("view");
  const t = (loadFailed && main.querySelector(".error")) || main.querySelector("h1") || main.querySelector(".error") || main;
  t.tabIndex = -1;
  t.focus({preventScroll: !scroll});
  if (scroll) t.scrollIntoView({block: "start"});
}

// Views that a second visit draws at once from the kept answers (api.js KEPT), then reads again. Not pages that start
// work or follow live state.
const KEPT_VIEWS = new Set(["home", "step", "run", "exec", "drive", "job", "browse", "dir", "clip"]);
const KEPT_DRAW = "kept";   // route(KEPT_DRAW): redraw from the answers just read again
// A redraw would close a field in use or an open popover and drop the focus, so it waits. A table's filter does not
// hold it (snapshot keeps its text).
const formInUse = () => {
  const a = document.activeElement, pop = openPopover();
  if (pop && ($("view").contains(pop) || $("detail").contains(pop))) return true;
  return !!a && /^(INPUT|SELECT|TEXTAREA)$/.test(a.tagName) && !a.classList.contains("filter") && $("view").contains(a);
};
// The server answered kept values past their short TTL and reads them again behind the answer (api.js whenBehind).
// Read the view again after each CATCH_MS wait while the answers say so. Pages with start forms redraw only the line.
const CATCH = "catch";   // route(CATCH): a reload in place whose reads go to the server
const CATCH_MS = [2000, 4000, 8000];
const CATCH_VIEWS = new Set([...KEPT_VIEWS, "desktop"]);
let CATCH_TIMER = 0, CATCH_N = 0;
// Set when a catch-up stops or skips while a form is in use, so older answers stay: the close of the last popover
// starts one more.
let CATCH_HELD = false;
function catchUp() {
  if (CATCH_TIMER) return;
  // While AWS throttles (X-Pai-Throttled) the server reads nothing behind its answers
  if (throttled()) { setUpdating(false); return; }
  if (CATCH_N >= CATCH_MS.length) { if (formInUse()) CATCH_HELD = true; setUpdating(false); return; }
  setUpdating(true);
  CATCH_TIMER = setTimeout(caughtUp, CATCH_MS[CATCH_N]);
}
async function caughtUp() {
  CATCH_TIMER = 0;
  CATCH_N += 1;
  // A hidden tab reads nothing: the redraw on its return catches up
  if (document.visibilityState !== "visible" || throttled()) { CATCH_N = 0; setUpdating(false); return; }
  if (formInUse() || mediaInUse()) { catchUp(); return; }
  CATCH_HELD = false;
  stripAgain();
  await (CATCH_VIEWS.has(hashParts()[0] || "home") ? route(CATCH) : renderStrip());
  if (!CATCH_TIMER) { CATCH_N = 0; setUpdating(false); }   // no answer of this read said "read again"
}
function stopCatchUp() { clearTimeout(CATCH_TIMER); CATCH_TIMER = 0; CATCH_N = 0; CATCH_HELD = false; setUpdating(false); }
// The last popover closed (parts.js onPopoverClosed): a held catch-up runs once more. One that still waits draws on
// its own.
function popoverClosed() {
  if (!CATCH_HELD || CATCH_TIMER || openPopover()) return;
  CATCH_HELD = false;
  CATCH_N = 0;
  catchUp();
}
// --- Light and dark: the server writes <html data-mode> from pai ui --mode or ?mode=. The button keeps the choice in
// ?mode=: the page keeps nothing in browser storage. A theme with one mode (--mode-switch: off) has no button.
const DARK_SYSTEM = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
const lookMode = () => {
  const m = document.documentElement.dataset.mode;
  return m === "light" || m === "dark" ? m : (DARK_SYSTEM && DARK_SYSTEM.matches ? "dark" : "light");
};
function paintLook() {
  const dark = lookMode() === "dark";
  $("look").textContent = dark ? "Light mode" : "Dark mode";
  $("look").title = dark ? "Show the page in light mode" : "Show the page in dark mode";
}
// Charts take the theme's colours when drawn: draw the view again
const lookRedraw = () => { if (!formInUse() && !mediaInUse()) route(); };
function setupLook() {
  const btn = $("look");
  btn.hidden = getComputedStyle(document.documentElement).getPropertyValue("--mode-switch").trim() !== "on";
  if (btn.hidden) return;
  paintLook();
  btn.addEventListener("click", () => {
    const mode = lookMode() === "dark" ? "light" : "dark";
    document.documentElement.dataset.mode = mode;
    const url = new URL(location.href);
    url.searchParams.set("mode", mode);
    history.replaceState(history.state, "", url);
    paintLook();
    lookRedraw();
  });
  // auto follows a change of the system setting while the page is open
  if (DARK_SYSTEM) DARK_SYSTEM.addEventListener("change", () => {
    if (document.documentElement.dataset.mode === "auto") { paintLook(); lookRedraw(); }
  });
}
async function route(refresh) {
  clearTimeout(TIMER);
  clearTimeout(LAUNCH_TIMER);
  if (refresh !== CATCH && refresh !== KEPT_DRAW) stopCatchUp();   // another view or a reload: its answers say again
  oldOverview();
  const gen = ++GEN;
  // The view asks for its poll again as it draws. Until then POLL stays for a newer route of the same address.
  if (POLL && POLL.hash !== location.hash) POLL = null;
  const asked = AGAIN_N;
  const [view, ...rest] = hashParts();
  document.body.dataset.view = view || "home";   // a run page marks its stage on the line
  markMenu(view, rest);
  const main = $("view");
  const fresh = main.dataset.hash !== location.hash;
  if (fresh) HERE = null;
  if (refresh === true) clearKept();
  const hash = location.hash;
  const quick = refresh === KEPT_DRAW || (fresh && KEPT_VIEWS.has(view || "home") && keptView(hash));
  fromKept(quick);
  const strip = renderStrip(refresh === true);
  const snap = fresh ? null : snapshot(main);
  const snapD = fresh ? null : snapshot($("detail"));   // a reload restores focus in the detail panel too
  if (fresh) {
    main.dataset.hash = location.hash;
    closePopovers();
    // The page's shape while it reads, with no facts of the previous view
    render(pageSkeleton({since: FIRST_DRAW ? 0 : performance.now()}));
    // Home has no panel, so its shape has none: the view keeps its width
    renderDetail(view ? pageSkeleton({detail: true}) : null);
    FIRST_DRAW = false;
    window.scrollTo(0, 0);
    SHOWN = shownNow(location.hash);
  }
  let loadFailed = false, missing = false;
  try {
    // Chart data is kept only for the 15 s redraw of an open run
    if (fresh || refresh === true) CHART_DATA.clear();
    if (refresh === true) {   // Refresh: re-read definitions, executions and 14-day counts (stale chart first)
      SM_P.clear(); SM_VAL.clear(); EXEC_VAL.clear();
      if (ACTIVITY) ACTIVITY.at = 0;
    }
    if (view === "step") await viewStep(rest[0], rest[1]);
    else if (view === "run") await viewRun(rest[0], rest[1], rest[2], rest.slice(3));
    else if (view === "exec") await viewExec(rest.join("/"));
    else if (view === "drive") await viewDrive(rest[0]);
    else if (view === "job") await viewJob(rest[0]);
    else if (view === "browse") await viewBrowse(rest[0], rest[1]);
    else if (view === "clip") await viewClip(rest);
    else if (view === "dir") await viewDir(rest[0], rest[1]);
    else if (view === "launch") await viewLaunch(rest[0], rest[1], rest.slice(2, 5));
    else if (view === "desktop") await viewDesktop(rest[0]);
    else if (view === "checks") await viewChecks(rest[0]);
    else if (view === "cache") await viewCache(rest.join("/"));
    else if (view === "pins") await viewPins(refresh);
    // A cycle record is its run page
    else if (view === "flywheel" && rest[0] === "cycle") await viewRun("gpu", "flywheel-cycle", rest[1]);
    else if (view === "flywheel") await viewFlywheel(rest[0], rest[1], refresh, rest.slice(2));
    else if (view === "bench") await viewBench(rest);
    else if (view === "data") await viewData(rest);
    else if (view === "coverage") await viewCoverage(rest);
    else if (view === "scenarios") await viewScenarios(rest);
    else if (view === "agent") await viewAgent();
    else if (!view) await viewHome();
    else { missing = true; viewMissing(); }
  } catch (e) {
    // Every failed view shows the connection facts: the cause is often credentials or the connection, and a removed
    // panel makes the page jump.
    loadFailed = true;
    if (gen === GEN) {
      render(...failHead(view, rest), ...failBox(view, rest, e));
      renderDetail(dgroup("Connection", {}, connFacts(true)));
    }
  } finally {
    fromKept(false);
  }
  // A newer route owns the page: put back what it shows if this view drew over it
  if (gen !== GEN) { if (hash !== location.hash || DRAWN > gen) putBack(); return; }
  // A live view that failed before it asked again goes on polling, at 10 s or more to get the back-off
  if (AGAIN_N === asked) {
    if (!loadFailed) POLL = null;
    else if (POLL && POLL.hash === hash) again(Math.max(POLL.ms, 10000), POLL.hold, true);
  }
  // Drawn from kept answers: read them again and redraw in place if one changed
  if (quick && refresh !== KEPT_DRAW) {
    reread(hash).then((changed) => {
      if (!changed || location.hash !== hash) return;
      if (!formInUse() && !mediaInUse()) route(KEPT_DRAW);
      // an open popover holds it: its close catches up
      else if (formInUse()) CATCH_HELD = true;
    });
  }
  dockCommands();
  // Put the kept media blocks back (same key: same content)
  if (snap) keepMedia(main, snap);
  if (snapD) keepMedia($("detail"), snapD);
  SHOWN = shownNow(hash);
  DRAWN = gen;
  setTitle(view, rest, loadFailed, missing);
  forgetPopover();
  markScrollers();
  if (snap) restore(main, snap);
  // A clip page's Next or camera keeps the focus. Back focuses the link that opened it (clipFocus)
  else if (ROUTED && !takeFocus() && !clipFocus(loadFailed)) focusHead(false, loadFailed);
  if (snapD) restore($("detail"), snapD);
  ROUTED = true;
  await strip;
  // After the strip's read: a Refresh clears the server's copy first
  await renderBand(refresh === true);
  // On a direct open the strip grows later and pushes the selected row down: scroll it into view again
  const sel = fresh && main.querySelector(".drow.selected, .section.selected");
  if (sel) sel.scrollIntoView({block: "nearest"});
  if (TO_DRIVES) { TO_DRIVES = false; if (!view && $("ov-drives")) jumpTo("ov-drives"); }
  markScrollers();
  return loadFailed;
}

// aria-disabled, not disabled, while it runs: disabled drops focus to body. The label stays Refresh: a longer one would
// move the masthead. all (Shift-click, Refresh everything) also reads what no longer changes. One asked during a plain
// Refresh runs after it.
let REFRESH_RUN_ALL = false, REFRESH_NEXT_ALL = false;
async function refreshAll(e, all = !!(e && e.shiftKey)) {
  const btn = $("refresh");
  if (btn.getAttribute("aria-disabled") === "true") { if (all && !REFRESH_RUN_ALL) REFRESH_NEXT_ALL = true; return; }
  btn.setAttribute("aria-disabled", "true");
  REFRESH_RUN_ALL = all;
  setRefreshing(true, "", all);
  try { await Promise.all([route(true), checkHealth()]); } finally {
    btn.removeAttribute("aria-disabled");
    // The live text says Updated, or the page's failure (already masked)
    const err = document.querySelector("#strip .error-title, #view .error-title");
    setRefreshing(false, err ? err.textContent : "");
  }
  if (REFRESH_NEXT_ALL) { REFRESH_NEXT_ALL = false; refreshAll(null, true); }
}

// --- Masthead lamps: connection and --operate ------------------------------------------------------------------------
const LAMPS = {};
function lamp(slot, label) {
  const pop = popover(label);
  const btn = h("button", {type: "button", class: "lamp"});
  wirePopover(btn, pop);
  $(slot).replaceChildren(btn, pop);
  return {btn, pop};
}
function paintHealth() {
  const x = HEALTH || {};
  const ok = !!x.connected;
  const c = LAMPS.conn;
  c.btn.replaceChildren(status(ok ? "ok" : "failed", ok ? "Connected" : "Not connected"));
  c.btn.setAttribute("aria-label", `${ok ? "Connected" : "Not connected"}: connection details`);
  c.pop.replaceChildren(...keep([h("p", {class: "pop-title", text: ok ? "Connected to AWS" : "Not connected to AWS"}),
    ok ? null : h("p", {}, prose(connNext(x))), connFacts()]));
  const home = $("detail").querySelector(".conn-facts");
  if (home) home.replaceWith(connFacts(true));
  paintAccount(x.account_masked || CONFIG.account_masked);
}
// The account's last 4 digits only, also from a whole ID
function paintAccount(masked) {
  const slot = $("account"), last = (/(\d{4})$/.exec(String(masked || "")) || [])[1];
  if (!slot || slot.dataset.last === (last || "")) return;
  slot.dataset.last = last || "";
  slot.title = last ? `AWS account ••••••••${last}` : "";
  slot.replaceChildren(...(last ? [h("span", {class: "sr-only", text: "AWS account ending "}),
    h("span", {"aria-hidden": "true", text: "••"}), last] : []));
}
// fresh: skip the server's 60 s cache and ask STS again
async function checkHealth(fresh) {
  try { HEALTH = {...(await api("/api/health", fresh ? {fresh: "1"} : {})), at: Date.now()}; } catch (e) {
    // No response means the UI stopped (a credential failure comes back as 200 with connected: false)
    HEALTH = {connected: false, error: e.status ? `HTTP ${e.status}` : "UI", message: e.status ? e.message : "No response", at: Date.now()};
  }
  paintHealth();
}
// Expired-credential failures arrive together: ask again one at a time, at most once in 10 s
let HEALTH_P = null, HEALTH_FRESH = 0;
function recheckHealth() {
  if (HEALTH_P || !LAMPS.conn || Date.now() - HEALTH_FRESH < 10000) return;
  HEALTH_FRESH = Date.now();
  HEALTH_P = checkHealth(true).finally(() => { HEALTH_P = null; });
}
function paintMode() {
  const m = LAMPS.mode;
  m.btn.replaceChildren(...(CONFIG.operate ? [h("span", {class: "billed-lamp", "aria-hidden": "true"}), "Operate"]
    : [status("idle", "Read-only")]));
  m.btn.setAttribute("aria-label", `${CONFIG.operate ? "Operate, can start billed work" : "Read-only"}: what this means`);
  // The title shows the meaning on hover. A screen reader reads it as the description (the name is aria-label).
  m.btn.title = CONFIG.operate ? "--operate: Start buttons here launch billed AWS work, each after a confirmation."
    : "Started without --operate: this page only reads and starts nothing.";
  m.pop.replaceChildren(...(CONFIG.operate
    ? [h("p", {class: "pop-title", text: "Operate: can start billed work"}),
      h("p", {}, "Started with ", code(CONFIG.operate_cmd), ". Launch a run, the GPU workbench's Start, Connect and Stop and its " +
        "apps work here, each after a confirmation. A billed run also needs a passing dry run of the same input."),
      h("p", {}, "Without ", code("--operate"), " the page only reads.")]
    : [h("p", {class: "pop-title", text: "Read-only"}), ...readOnlyBody()]));
}
async function start() {
  // "Skip to content" must not change the route. A pager above the heading (data-skip) takes the focus, so Tab reaches
  // Previous or Next.
  $("skip").addEventListener("click", (e) => {
    e.preventDefault();
    const nav = $("view").querySelector("[data-skip]");
    if (!nav) { focusHead(true); return; }
    nav.tabIndex = -1;
    nav.focus({preventScroll: true});
    nav.scrollIntoView({block: "start"});
  });
  oldOverview();
  document.body.dataset.view = hashParts()[0] || "home";   // the view before its first route
  wireStripToggle();
  $("strip").replaceChildren(stripSkeleton());
  render(pageSkeleton({say: "Connecting to AWS", since: 0}));
  try {
    await loadConfig();
    pendingLine();
  } catch (e) {
    $("strip").replaceChildren();
    render(errorBlock("Cannot read AWS.", e.message || String(e), "Check AWS_PROFILE and your credentials " +
      "(aws sts get-caller-identity), then start the UI again."));
    return;
  }
  const regions = CONFIG.region === CONFIG.src_region ? CONFIG.region : `GPU ${CONFIG.region}, data lake ${CONFIG.src_region}`;
  $("regions").textContent = regions;
  $("regions").title = `AWS regions: ${regions}`;
  LAMPS.conn = lamp("conn-slot", "Connection");
  LAMPS.mode = lamp("mode-slot", "What this page can do");
  HEALTH = {connected: CONFIG.connected, account_masked: CONFIG.account_masked, role: CONFIG.role,
    identity_masked: CONFIG.identity_masked, error: CONFIG.error, message: CONFIG.message, at: Date.now()};
  paintHealth();
  paintMode();
  $("line-info").replaceChildren(lineInfo());
  setupMenu();
  setupLook();
  $("refresh").addEventListener("click", refreshAll);
  // Shift+Enter and Shift+Space act as Shift-click: a browser does not always set shiftKey on a key's click. The click
  // that follows finds the button aria-disabled.
  $("refresh").addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && e.shiftKey) { e.preventDefault(); refreshAll(e); }
  });
  $("viewer-close").addEventListener("click", closeViewer);
  // Clip details opens the clip page: the viewer closes as the address changes
  $("viewer-clip").addEventListener("click", closeViewer);
  $("viewer").addEventListener("cancel", () => $("viewer-body").replaceChildren());
  $("viewer").addEventListener("close", returnFocus);
  window.addEventListener("hashchange", () => route());
  // Fit the detail panel when its top edge moves: on scroll, resize and a change of the line's height
  let fitRaf = 0;
  const fitLater = () => { cancelAnimationFrame(fitRaf); fitRaf = requestAnimationFrame(fitDetail); };
  window.addEventListener("scroll", fitDetail, {passive: true});
  window.addEventListener("resize", fitLater);
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(fitLater).observe(document.querySelector(".face"));
  // The panel's content changes later (graphs): fit it again
  new MutationObserver(fitLater).observe($("detail"), {childList: true, subtree: true});
  $("detail").addEventListener("scroll", () => moreBelow($("detail")), {passive: true});
  // Redraw the strip, and the whole view on home and the Flywheel page (they read the same copy). A wake arms a new
  // tick, so a tick that was mid-redraw arms none: one chain of ticks.
  let tickN = 0;
  const arm = (ms) => { clearTimeout(TICK); const n = ++tickN; TICK = setTimeout(() => tick(n), ms); };
  const tick = async (n) => {
    if (document.visibilityState === "visible") {
      if (!CATCH_TIMER) CATCH_N = 0;   // a new round of catch-up reads
      const [v, sub] = hashParts();
      const began = redrawStart();
      try {
        await ((!v || (v === "flywheel" && !sub)) && !mediaInUse() ? route() : Promise.all([renderStrip(), renderBand()]));
      } catch (e) {
        console.error(e);   // a failed redraw must not end the ticks
      } finally { redrawEnd(began); }
    }
    if (n === tickN) arm(slower(pageIdle() ? IDLE_REDRAW_MS : REDRAW_MS));
  };
  arm(REDRAW_MS);
  setInterval(updated, 10000);
  setInterval(() => { if (document.visibilityState === "visible") checkHealth(); }, 60000);
  // Back to the page (shown after 30 s hidden, or input after idle): draw the view again at once
  const wake = () => {
    checkHealth();
    arm(REDRAW_MS);
    if (formInUse()) { CATCH_HELD = true; return; }   // the close of the last popover draws it (popoverClosed)
    if (mediaInUse()) return;
    stripAgain();
    if (CATCH_VIEWS.has(hashParts()[0] || "home")) { route(CATCH); return; }
    renderStrip();
    if (POLL && POLL.hash === location.hash) { clearTimeout(TIMER); again(POLL.ms, POLL.hold); }
  };
  let hiddenAt = 0;
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState !== "visible") { hiddenAt = Date.now(); return; }
    const idle = noteInput();   // the tab shown again is an input too
    if (!idle && (!hiddenAt || Date.now() - hiddenAt < 30000)) return;
    hiddenAt = 0;
    wake();
  });
  for (const ev of ["pointerdown", "pointermove", "keydown", "wheel", "touchstart"]) {
    document.addEventListener(ev, () => { if (noteInput() && document.visibilityState === "visible") wake(); },
      {capture: true, passive: true});
  }
  whenBehind(catchUp);
  onPopoverClosed(popoverClosed);
  route();
}

// Connect to workbench… shows in the menu only while a workbench runs
function deskInMenu(up) {
  const a = document.querySelector('#menu a[href="#/desktop/connect"]');
  if (a) a.hidden = !up;
}

export {LAUNCH_TIMER, again, pollAgain, HEALTH, currentStage, markStation, stageOfMachine, viewMissing, route,
  refreshAll, recheckHealth, start, snapshot, restore, deskInMenu};

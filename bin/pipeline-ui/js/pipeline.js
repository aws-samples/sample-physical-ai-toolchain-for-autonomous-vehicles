// The line (the stage strip), home and the stage view

import {$, h, svg, enc, mask, maskErr, link, code, prose, runHref, runsDir, plural, countWord, cap, sentence, listJoin, ago, forTime, when,
  whenLocal, dash, none, timeEl, whenEl, utcCell, dur, between, soFar, size, kindOf, mark, status, statusPill, stateOf, isLive,
  stepLabel, stepKind, lookKind, stepPill, countsText, unrecordedText, drivesText, reasonText, gateOf, stackOf, bucketWord, settingCode, okTime,
  extMark} from "./dom.js";
import {CONFIG, credErr, api, post, launchOf, launchEnd, cli, isCmd, withFlags} from "./api.js";
import {whenCell, shortUtc, plate, render, section, infoButton, dgroup, renderDetail, facts, factsPanel, sfnSlot, note, CRED_NEXT, nextFor,
  errorBlock, confirmDialog, copyCmd, nextCmd, commandsGroup, hintLines, empty, crumbs, pageHeader, lampGroup, jumpTo, kv, idLink, monoLink, openViewer, runStart,
  popover, wirePopover, openPopover,
  limitAbout, overdueLamp, idCell, capRows, resultLine, runTable, runCol, runsTable, jobsTable, launchStageOf, trackingGroup, aboutButton,
  fitIds, ROLAUNCH, loading, filterable, table, runLamp, besideLamp, leadOff, timesLine, plainWhy, confTag, fitName, copyButton,
  watchFit,
  stageWord, bucketFact, consoleOf, stepToggle, jobDrive, skel, skelFade, whyOn} from "./parts.js";
import {activitySection, mountActivity, sfnAbout, machineLabel, sfnPick} from "./graphs.js";
import {hitGrid, playable, clipPreview, clipHref} from "./hits.js";
import {outputPreview, ioBlock, ioValue, ioGone, newestChain, lineageLookup, runAtLink, lineageGraph} from "./run.js";
import {camPlayer} from "./cams.js";
import {CHECKS, outcomeOf, CHECK_BAD, checkCounts, uploadSection, pavBlock, searchSection, searchAnswered, searchHitCams,
  searchCamWords, noHitsParts, lineageSection, showOutput, searchMine, searchExample, searchOurs, searchWords, exampleWords} from "./ops.js";
import {HEALTH, again, currentStage, recheckHealth, deskInMenu} from "./router.js";
import {componentRows, ARTEFACT_SAY, loadFlywheel, waitRow} from "./flywheel.js";
import {stepSquares, stepMarkOf, rigPart, needFirst, stateMark, whyLine, qcSection, reasonWords, drivesSections, showDrives,
  KIND_WORD, boardMarks} from "./overview.js";
import {coverageHome} from "./data.js";

// --- The line (stage strip) ------------------------------------------------------------------------------------------
// The line is never folded: a narrow strip takes rows of whole parts. The toggle's choice holds on every page until a
// reload.
function wireStripToggle() {
  const btn = $("strip-toggle"), strip = $("strip");
  if (!btn || !strip || btn.dataset.wired) return;
  btn.dataset.wired = "1";
  btn.addEventListener("click", () => {
    const show = strip.hidden;
    strip.hidden = !show;
    btn.setAttribute("aria-expanded", String(show));
    btn.title = show ? "Hide stages" : "Show stages";
  });
}
const pastLimit = (n) => `${n} past ${n === 1 ? "its" : "their"} time limit`;
// The result kinds of a succeeded run that found something
const FOUND = ["failed", "negative", "caution"];
let STRIP = null;      // /api/pipeline result (read again every 60 s)
let PREV = null;       // stage states of the last draw: only changed stations animate
let POWERED = false;   // engrave the line only on the first draw after load
let STRIP_P = null;    // the read in flight, shared by the strip, home and other reads
let STRIP_AGAIN = false;   // the next read goes to the server (the router's catch-up)
let UPDATING = false;      // the router's catch-up runs
let REFRESHING = false;
let REFRESH_ALL = false;   // Shift-Refresh: also what no longer changes
function stripAgain() { STRIP_AGAIN = true; }
function setUpdating(on) { UPDATING = on; updated(); }
// Only the operator's Refresh speaks (#updated): the catch-up and the ticks must not interrupt a screen reader. all:
// Shift-Refresh, which also reads the server's kept values and disk cache.
function setRefreshing(on, said, all = false) {
  REFRESHING = on;
  REFRESH_ALL = on && all;
  updated();
  const live = $("updated");
  if (live) live.textContent = on ? "Updating…" : said || "Updated";
}
function loadStrip(refresh) {
  if (!refresh && STRIP_P) return STRIP_P;
  // Reuse a result for 25 s, so a view that reloads every 15 s shares it
  if (!refresh && !STRIP_AGAIN && STRIP && Date.now() - STRIP.at < 25000) return Promise.resolve(STRIP.data);
  STRIP_AGAIN = false;
  STRIP_P = api("/api/pipeline", refresh ? {refresh: REFRESH_ALL ? "1" : "light"} : {})
    .then((data) => {
      STRIP = {data, at: Date.now()};
      updated();
      // Expired credentials come as 200 with state error: check the connection again
      if (data.steps.some((s) => s.state === "error" && credErr(s.summary))) recheckHealth();
      return data;
    })
    .finally(() => { STRIP_P = null; });
  return STRIP_P;
}

// Refresh's mark and title. Called every 10 s, it writes only what changed and never the live text (setRefreshing).
const REFRESH_TITLE = "Read what can change from AWS again. Shift-click: read everything again, also what no " +
  "longer changes.";
function updated() {
  const btn = $("refresh");
  if (!btn) return;
  const busy = UPDATING || REFRESHING;
  const when = busy ? "Updating…" : STRIP ? `Updated ${ago(new Date(STRIP.at).toISOString())}.` : "";
  const title = [when, REFRESH_TITLE].filter(Boolean).join(" ");
  if (btn.title !== title) btn.title = title;
  btn.classList.toggle("is-busy", busy);
}

// Stations have names, never numbers (docs/design/pipeline-ui.md). Lineage and Export have a drawn mark in the home
// rows too, and the line draws it as the station's icon (lineIcon). Its stroke is currentColor, so it takes the state
// colour. Lineage: two inputs that join into one output. Export: an arrow down onto a car.
const GLYPH = {
  lineage: () => [svg("circle", {cx: 5, cy: 6, r: 2.25}), svg("circle", {cx: 5, cy: 18, r: 2.25}), svg("circle", {cx: 19, cy: 12, r: 2.25}),
    svg("path", {d: "M7.25 6C12.5 6 11.5 12 16.75 12M7.25 18C12.5 18 11.5 12 16.75 12"})],
  export: () => [svg("path", {d: "M9.5 1.75V8M7 5.5L9.5 8L12 5.5"}),
    svg("path", {d: "M5 17.5H3v-4l2.5-2.5h8.25l3 3h2.75a1.5 1.5 0 0 1 1.5 1.5v2h-2M9 17.5h6"}),
    svg("circle", {cx: 7, cy: 17.5, r: 2}), svg("circle", {cx: 17, cy: 17.5, r: 2})],
};
const glyphOf = (s) => (GLYPH[s.id] ? svg("svg", {viewBox: "0 0 24 24", width: 24, height: 24, class: `glyph glyph-${s.id}`,
  "aria-hidden": "true", focusable: "false"}, GLYPH[s.id]()) : null);
// A station's icon (app.css .st-icon) says what the stage does, never how it went: no state colour. Drawn on GLYPH's
// 24 grid. A .dot is filled. Decoration only: the name says the stage.
const iconDot = (cx, cy, r = 1) => svg("circle", {cx, cy, r, class: "dot"});
const LINE_ICON = {
  // An arrow down into the data lake's drum
  ingest: () => [svg("path", {d: "M12 2.25v5M9.5 4.75L12 7.25l2.5-2.5"}), svg("ellipse", {cx: 12, cy: 12.25, rx: 7.25, ry: 2.5}),
    svg("path", {d: "M4.75 12.25v6.25a7.25 2.5 0 0 0 14.5 0v-6.25"})],
  // A camera frame with a person, a band across the eyes (the face blurred)
  qc: () => [svg("rect", {x: 2.75, y: 4.5, width: 18.5, height: 15, rx: 2}), svg("circle", {cx: 12, cy: 10.25, r: 3}),
    svg("path", {d: "M6.75 19.5a5.25 4.25 0 0 1 10.5 0"}), svg("rect", {x: 7.75, y: 8.75, width: 8.5, height: 2.5, rx: .75, class: "dot"})],
  // Scissors: a drive cut into clips
  curation: () => [svg("circle", {cx: 6.5, cy: 6.75, r: 2.75}), svg("circle", {cx: 6.5, cy: 17.25, r: 2.75}),
    svg("path", {d: "M8.6 8.55L20.5 19M8.6 15.45L20.5 5"})],
  // A lens
  search: () => [svg("circle", {cx: 10.25, cy: 10.25, r: 6.5}), svg("path", {d: "M15 15l5.75 5.75"})],
  // A 3D box over a scan line of lidar points
  labelling: () => [svg("path", {d: "M4.5 8.75h9.5v9H4.5ZM4.5 8.75l4.5-4.5h9.5L14 8.75M18.5 4.25v9L14 17.75"}),
    iconDot(3.75, 20.25), iconDot(8.25, 20.75), iconDot(12.75, 20.75), iconDot(17.25, 20.5), iconDot(21, 19.75)],
  // Two lanes and a cut-in path
  scenarios: () => [svg("path", {d: "M3.75 2.75v18.5M20.25 2.75v18.5M12 2.75v2.5M12 18.75v2.5M8 20c0-6.5 8-6 8-12.5"}),
    svg("path", {d: "M13.5 9.75L16 7.25l2.5 2.5"}), iconDot(8, 20.25, 1.25)],
  // A clip with a generated copy behind it
  augmentation: () => [svg("rect", {x: 2.75, y: 8.25, width: 13.5, height: 12, rx: 2}),
    svg("path", {d: "M7.75 8.25v-2.5a2 2 0 0 1 2-2h9.5a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-3"}),
    svg("path", {d: "M9.5 10.75c.45 2.3 1.2 3.05 3.5 3.5c-2.3.45-3.05 1.2-3.5 3.5c-.45-2.3-1.2-3.05-3.5-3.5c2.3-.45 3.05-1.2 3.5-3.5Z"})],
  // A cube on a ring that turns the view around it
  reconstruction: () => [svg("path", {d: "M12 4.75l5 2.9v5.8L12 16.35l-5-2.9v-5.8ZM7 7.65l5 2.9 5-2.9M12 10.55v5.8"}),
    svg("path", {d: "M4.25 13.5C1.5 15.5 3.5 18.5 12 18.5S22.5 15.5 19.75 13.5M17.5 17.25l2.25 1-1 2.25"})],
  // A dumbbell (AlpaGym)
  training: () => [svg("path", {d: "M2.75 12h2M7.5 12h9M19.25 12h2"}), svg("rect", {x: 4.75, y: 6.25, width: 2.75, height: 11.5, rx: 1.25}),
    svg("rect", {x: 16.5, y: 6.25, width: 2.75, height: 11.5, rx: 1.25})],
  // A chequered flag (no lines that meet in a point: never a warning sign)
  validation: () => [svg("path", {d: "M6 21.25V3M6 3.75h13v8.5H6"}),
    ...[[6, 3.75], [12.5, 3.75], [9.25, 8], [15.75, 8]].map(([x, y]) => svg("rect", {x, y, width: 3.25, height: 4.25, class: "dot"}))],
  // Scales: a candidate against the approved version
  decide: () => [svg("path", {d: "M12 3.75v16.5M8 20.25h8M4.5 7.25h15"}),
    svg("path", {d: "M4.5 7.25l-2.25 6M4.5 7.25l2.25 6M2.25 13.25h4.5a2.25 2.25 0 0 1-4.5 0"}),
    svg("path", {d: "M19.5 7.25l-2.25 6M19.5 7.25l2.25 6M17.25 13.25h4.5a2.25 2.25 0 0 1-4.5 0"})],
};
const lineIcon = (s) => {
  const draw = LINE_ICON[s.id] || GLYPH[s.id];
  return draw ? svg("svg", {viewBox: "0 0 24 24", width: 24, height: 24, class: `st-icon st-icon-${s.id}`,
    "aria-hidden": "true", focusable: "false"}, draw()) : null;
};
const partLabel = (s) => ((CONFIG.parts || {})[s.part] || "");
// With two regions a tick marks the station where the data moves
const regionOf = (s) => (s.group === "lake" ? CONFIG.src_region : CONFIG.region);
const partRegions = (steps) => steps.map(regionOf).filter((r, i, all) => r && all.indexOf(r) === i);
const movesHere = (steps, i) => i > 0 && regionOf(steps[i]) !== regionOf(steps[i - 1]);
// Result lines (Validation's closed and open loop): each its own mark and word, never merged
const linesOf = (s) => (Array.isArray(s.lines) ? s.lines : []);
const lineWord = (x) => x.word || (x.status ? statusPill(x.status).textContent : "No runs yet");

// A Batch job's start, not its creation, matches "so far" in the stage head
const liveStart = (s) => (s.latest && s.latest.started) || s.latest_time;
// A station's time, or the reason it cannot be read. An off or not deployed station has none: its word says it.
function stationTime(s) {
  if (s.state === "running") return forTime(liveStart(s));
  if (isLive(s)) return ago(s.latest_time);
  // Compare and decide when nothing waits: the newest gate's time
  if (s.state === "idle") return s.latest_time ? ago(s.latest_time) : "";
  return s.state === "off" || s.state === "unavailable" ? "" : reasonText(s);
}

// The title and aria-label give the full name
const lineName = (s) => s.short || s.title;

// A result line names its running and newer failed runs too: an older verdict must not hide a newer failure.
const lineBehind = (x) => (x.state !== "running" && x.running > 0 ? x.running : 0);
const lineFailed = (x) => (x.failed > 0 ? x.failed : 0);
const failedSaid = (x) => `${plural(lineFailed(x), "newer run")} failed`;
const lineSaid = (x) => [`${x.title}: ${lineWord(x)}`, x.time ? ago(x.time) : "", x.running ? `${x.running} running` : "",
  lineFailed(x) ? failedSaid(x) : ""].filter(Boolean).join(", ");
// Performance benches never set Training's mark or word. The title and aria-label name them (benchMarks).
const benchWord = (n) => (n === 1 ? "bench" : "benches");
// The runs of an aside part (the benches) count apart from the runs
const asideRuns = (s) => (s.groups || []).filter((g) => g.aside).reduce((n, g) => n + ((s.group_counts || {})[g.id] || 0), 0);
function benchCount(s, n) {
  const failed = ((s.benches && s.benches.failed) || []).length;
  return n ? `${n} performance ${benchWord(n)}${failed ? `, ${failed} failed` : ""}` : null;
}
// The [label, value] count rows of Stage facts, each count once. wordFact: the label of the station's counting word, or
// null. onlyLatest: no Running now to jump to. No lamps: the line and the Latest box give the states.
function stageCountRows(s, wordFact, running, {onlyLatest, jobsClosed}) {
  const c = s.counts || {};
  const asideN = asideRuns(s);
  const runsN = (c.runs || 0) + (s.folderless || []).length - asideN, jobsN = (c.jobs || 0) + (c.job_runs || 0);
  const jump = (id, text) => h("button", {type: "button", class: "quiet fact-jump", onclick: () => jumpTo(id)}, text);
  const join = (xs) => { const ys = xs.filter(Boolean); return ys.length ? ys.flatMap((x, i) => (i ? [" · ", x] : [x])) : null; };
  // The drive count jumps to the drive list, also inside a word that starts with it. Drives without a record count
  // apart unless the word says them.
  const word = wordFact ? stepLabel(s) : "";
  const dt = c.drives ? drivesText(c) : "", listed = (s.drives || []).length > 0;
  const counted = !!dt && s.output && word.startsWith(dt);
  const said = counted && listed ? [jump("stage-drives", dt), word.slice(dt.length)] : word || null;
  const drives = !dt || counted ? null : listed ? jump("stage-drives", dt) : dt;
  const unrecorded = c.unrecorded && !/without a record/.test(word) ? unrecordedText(c.unrecorded) : null;
  // the failed jobs in the same words: a line of their own is noise
  const jobsFailed = (s.jobs || []).filter((j) => stateOf(j.status) === "failed").length;
  const jobsSay = `${plural(jobsN, "job")}${jobsFailed ? `, ${jobsFailed} failed` : ""}`;
  const jobs = !jobsN ? null : jobsClosed || jobsFailed ? jump("stage-jobs", jobsSay) : jobsSay;
  // Running jobs count with the jobs, the rest with the runs
  const jobsUp = running.filter((x) => String(x.href || "").startsWith("#/job/")).length, runsUp = running.length - jobsUp;
  const toRunning = (text) => (onlyLatest ? text : jump("stage-running", text));
  // Scenarios counts what needs a look in scenarios, never in runs: a newer preview of a scenario clears its older ones
  return [
    [wordFact, wordFact ? join([said, drives, unrecorded]) : null],
    ["Scenarios", c.scenarios ? c.scenarios_look ? `${c.scenarios_look} of ${c.scenarios} need a look`
      : plural(c.scenarios, "scenario") : null],
    ["Runs", join([c.runs !== undefined && (runsN || !jobsN) ? plural(runsN, "run") : null,
      c.not_passed ? `${c.not_passed} did not pass` : null,
      c.look ? `${c.look} ${c.look === 1 ? "needs" : "need"} a look` : null,
      runsUp ? toRunning(`${runsUp} running`) : null, c.overdue ? toRunning(pastLimit(c.overdue)) : null])],
    ["Benches", benchCount(s, asideN)],
    ["Batch jobs", join([jobs, jobsUp ? toRunning(`${jobsUp} running`) : null])]];
}
// Ingest's drives whose newest recording check failed or did not pass, with the verb
const checkDrives = (s) => {
  const xs = s.state === "failed" ? s.drives_failed : s.state === "negative" ? s.drives_not_passed : null;
  return {xs: Array.isArray(xs) ? xs : [], verb: s.state === "failed" ? "failed" : "did not pass"};
};
const checkSaid = (s) => {
  const {xs, verb} = checkDrives(s);
  return !xs.length ? "" : xs.length === 1 ? `The recording check of ${xs[0]} ${verb}`
    : `The recording check of ${xs.length} drives ${verb}: ${xs.join(", ")}`;
};
const benchMarks = (s) => {
  const b = s.benches, failed = (b && b.failed) || [], n = (b && b.running_count) || 0;
  return !b ? [] : [failed.length ? ["failed", `${listJoin(failed.map((e) => e.step))} failed`] : null,
    b.running ? ["running", n > 1 ? `${n} performance benches running, the newest: ${b.running.step}`
      : `${b.running.step} running`] : null].filter(Boolean);
};
// Runs past their time limit: billed work that may be stuck
const lateOf = (s) => ((s.counts || {}).overdue || 0);

// A station's word, time and result lines are in its title and aria-label. On a run, execution or job view it says
// "Latest …": the word is the stage's newest item, not this view's. updateStation changes the station in place, so the
// enso animation keeps running.
const DETAIL_VIEWS = ["run", "exec", "job"];
function updateStation(a, s, selected, prev, detail) {
  const kind = kindOf(stepKind(s));
  const word = stepLabel(s);
  const live = isLive(s);
  const lines = linesOf(s);
  // s.word is what the station found, not the newest item's: never "Latest …"
  const latest = !s.word && detail && s.id === selected && live && !!s.latest_status;
  // Billed runs behind the newest item's word (a newer failure) say "2 running". Result lines say each line's count.
  const behind = !lines.length && live && s.state !== "running" && (s.counts || {}).running > 0 ? s.counts.running : 0;
  const time = lines.length ? "" : behind ? `${behind} running` : stationTime(s);
  const gate = s.state === "off" && gateOf(s);
  // region-change (buildLine's data-moves) stays on every paint for its tick
  a.className = `station is-${kind}${a.dataset.moves ? " region-change" : ""}${prev && prev !== s.state ? " changed" : ""}`;
  if (s.id === selected) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  const since = s.state === "running" && s.latest_time ? `Started ${whenLocal(liveStart(s))}` : "";
  const benched = benchMarks(s);
  const late = lateOf(s);
  const checks = checkSaid(s);
  // A station that is not live says its reason instead (the counts' line)
  const when = live || s.state === "idle" ? stationTime(s) : "";
  const said = lines.length ? lines.map((x) => `${lineSaid(x)}.`)
    : [latest ? `Latest: ${word}, the stage's newest run or job.` : `${word}.`,
      behind ? `${behind} running. The newest: ${stationTime(s)}.` : when ? `${cap(when)}.` : "", since];
  // The same counts as the station page (1 run, 2 performance benches)
  const counts = countsText(s, [asideRuns(s), benchCount(s, asideRuns(s))]);
  a.title = [lineName(s) !== s.title ? `${s.title}.` : "", sentence(s.tip || s.about), ...said, checks ? `${checks}.` : "",
    late ? `${cap(pastLimit(late))}.` : "",
    ...benched.map(([, t]) => `${t}.`), gate ? `Off: set ${gate} in pai.toml, then deploy.` : "",
    // an idle station's summary is its counts: once
    live || s.state === "idle" ? counts : [gate ? "" : reasonText(s), counts].filter(Boolean).join(", "),
    a.dataset.moves || ""]
    .filter(Boolean).join("\n");
  a.setAttribute("aria-label", [s.title, ...(lines.length ? lines.map(lineSaid)
    : [latest ? `latest ${word.toLowerCase()}` : word, gate ? `needs ${gate}` : time]), checks,
  late ? pastLimit(late) : "", ...benched.map(([, t]) => t), a.dataset.moves ? a.dataset.moves.replace(/\.$/, "") : ""]
    .filter(Boolean).join(", "));
  // A second mark for something worse that the station's mark does not carry (runs past their limit, a line's newer
  // failures, a failed bench). No words, so the line keeps its height: the title and aria-label say them.
  const slot = a.querySelector(".mk-slot");
  const rank = (k) => ["failed", "negative", "caution", "info"].indexOf(k) + 1 || 5;
  const also = [late ? "caution" : "", lines.some(lineFailed) ? "failed" : "", ...benched.map(([k]) => k)]
    .filter((k) => rank(k) < rank(kind)).sort((x, y) => rank(x) - rank(y))[0];
  const first = slot.firstChild;
  const own = first && first.classList.contains(`mk-${kind}`) && !first.classList.contains("mk-also") ? first : mark(kind);
  const was = slot.querySelector(".mk-also");
  const extra = !also ? null : was && was.classList.contains(`mk-${also}`) ? was : mark(also);
  if (extra) extra.classList.add("mk-also");
  if (first !== own || was !== extra) slot.replaceChildren(...[own, extra].filter(Boolean));
}

// A narrow line's rows (app.css .line-break): whole parts, as even as they go, the first rows the fuller, so Lineage is
// never alone and the height reserved before the first read holds. Returns the row of each group.
function lineRows(sizes, rows) {
  const sum = (xs) => xs.reduce((x, y) => x + y, 0);
  const key = (rs) => [Math.max(...rs.map(sum)), ...rs.map((r) => -sum(r))];
  const less = (x, y) => { const k = x.findIndex((v, n) => v !== y[n]); return k >= 0 && x[k] < y[k]; };
  let best = null;
  const cut = (from, left, done) => {
    if (left === 1) {
      const rs = [...done, sizes.slice(from)];
      if (!best || less(key(rs), key(best))) best = rs;
      return;
    }
    for (let to = from + 1; to <= sizes.length - left + 1; to++) cut(to, left - 1, [...done, sizes.slice(from, to)]);
  };
  cut(0, Math.max(1, Math.min(rows, sizes.length)), []);
  return best.flatMap((r, n) => r.map(() => n));
}

// Lineage's empty label keeps every mark at one height. --n (the group's width share) and --i (the engraving's
// stagger) go through CSSOM, as the CSP allows.
function buildLine(steps) {
  const groups = [];
  for (const s of steps) {
    const id = s.part || "across";
    const g = groups.length && groups[groups.length - 1].id === id ? groups[groups.length - 1] : null;
    if (g) g.steps.push(s); else groups.push({id, steps: [s]});
  }
  let i = 0;
  const label = (g) => partLabel(g.steps[0]), where = (g) => partRegions(g.steps).join(" → ");
  const sizes = groups.map((g) => g.steps.length), two = lineRows(sizes, 2), three = lineRows(sizes, 3);
  // A break before a part that starts a row of two or three: app.css shows the one of the strip's width
  const brk = (k) => {
    const at = [["in-2", two], ["in-3", three]].filter(([, r]) => k && r[k] !== r[k - 1]).map(([c]) => c);
    return at.length ? h("span", {class: `line-break ${at.join(" ")}`, "aria-hidden": "true"}) : null;
  };
  const part = (g) => {
    const box = h("div", {class: `group ${g.id === "across" ? "across" : "part"}`, "data-part": g.id,
      ...(label(g) ? {role: "group", "aria-label": `${label(g)}, in ${partRegions(g.steps).join(" then ")}`} : {})},
    // a region only when there are two (the top bar names one)
    h("span", {class: "part-label", "aria-hidden": "true"}, label(g),
      label(g) && CONFIG.region !== CONFIG.src_region ? h("span", {class: "part-region", text: ` · ${where(g)}`}) : null),
    h("div", {class: "stations"}, g.steps.map((s, n) => {
      const moves = movesHere(g.steps, n);
      const a = h("a", {class: `station${moves ? " region-change" : ""}`, href: `#/step/${s.id}`, "data-id": s.id,
        ...(moves ? {"data-moves": `The data moves from ${regionOf(g.steps[n - 1])} to ${regionOf(s)} here.`} : {})},
        lineIcon(s), h("span", {class: "mk-slot"}),
        h("span", {class: "name"}, h("span", {class: "name-text", text: lineName(s)})));
      a.style.setProperty("--i", String(i++));
      a.addEventListener("animationend", (e) => { if (e.animationName === "settle") a.classList.remove("changed"); });
      return a;
    })));
    box.style.setProperty("--n", String(g.steps.length));
    return box;
  };
  return h("div", {class: "line"}, groups.flatMap((g, k) => [brk(k), part(g)]));
}

// Read and Tab order is the line's: the parts left to right, then Lineage
const STATIONS = "#strip .station[data-id]";   // the stages' stations

// Before the config's read: 13 bars (the line's stations), no names
function stripSkeleton() {
  const stations = Array.from({length: 13}, (_, i) => {
    const a = h("span", {class: "station"}, h("span", {class: "mk-slot"}, skel("skel-dot")),
      h("span", {class: "name"}, skel("skel-name")));
    a.style.setProperty("--i", String(i));
    return a;
  });
  return h("div", {class: "line-loading", role: "status", "data-t0": String(performance.now())},
    h("span", {class: "sr-only", text: "Loading the pipeline…"}),
    h("div", {class: "line line-skel", "aria-hidden": "true"}, h("div", {class: "group part"},
      h("div", {class: "stations"}, stations))));
}
// After the config's read: names and a bar for each mark, filled in place by renderStrip, so the line shows at once on
// a slow start.
function pendingLine() {
  const strip = $("strip");
  if (STRIP || !(CONFIG.steps || []).length) return;
  const line = buildLine(CONFIG.steps);
  line.classList.add("pending");
  // Its bars go on with the loading strip's fade (--fade-delay)
  skelFade(line, strip.querySelector(".line-loading"), (ms) => line.style.setProperty("--fade-delay", ms));
  for (const a of line.querySelectorAll(".station[data-id]")) {
    a.querySelector(".mk-slot").append(skel("skel-dot"));
  }
  strip.setAttribute("aria-busy", "true");
  strip.replaceChildren(line);
}

// A job or execution view calls it after it loads
function paintStations(prev) {
  if (!STRIP) return;
  const byId = new Map([...document.querySelectorAll(STATIONS)].map((a) => [a.dataset.id, a]));
  const selected = currentStage();
  const detail = DETAIL_VIEWS.includes(document.body.dataset.view);
  for (const s of STRIP.data.steps) if (byId.has(s.id)) updateStation(byId.get(s.id), s, selected, prev && prev[s.id], detail);
}

// Mark "you are here" after the read, and keep the mark that a job view set if it loaded first
async function renderStrip(refresh) {
  const strip = $("strip");
  let data;
  try {
    data = await loadStrip(refresh);
  } catch (e) {
    strip.removeAttribute("aria-busy");
    strip.replaceChildren(errorBlock("Could not read the pipeline.", e.message || String(e), null, true));
    return;
  }
  strip.removeAttribute("aria-busy");
  // The pending line has the same stations: fill it in place
  let line = strip.querySelector(".line:not(.line-skel)");
  const ids = data.steps.map((s) => s.id).join(" ");
  if (!line || [...document.querySelectorAll(STATIONS)].map((a) => a.dataset.id).join(" ") !== ids) {
    line = buildLine(data.steps);
    strip.replaceChildren(line);
  }
  line.classList.remove("pending");
  paintStations(PREV);
  PREV = Object.fromEntries(data.steps.map((s) => [s.id, s.state]));
  if (!POWERED) {
    POWERED = true;
    line.classList.add("power-on");
    setTimeout(() => line.classList.remove("power-on"), 1200);
  }
}

// --- Views -----------------------------------------------------------------------------------------------------------
// Plain text when the row's action opens it: one link per row
function latestLink(e, plain) {
  if (!e) return dash();
  const say = e.kind === "run" ? `${e.dir}/${e.id}` : e.name || e.id;
  return plain ? fitName(say) : idLink(latestHref(e), say);
}
const latestHref = (e) => (!e ? null : e.kind === "run" ? runHref(e.bucket, e.dir, e.id) : e.kind === "job" ? `#/job/${enc(e.id)}`
  : `#/exec/${enc(e.id)}`);
const OPEN_LABEL = {run: "Open run", job: "Open job", execution: "Open execution"};
// /api/job reads the last 1000 CloudWatch events, masked
async function openJobLog(id, name) {
  const title = `${name || id} log`;
  try {
    const j = await api("/api/job", {id});
    const t = j.log || (j.log_error ? `Could not read the log: ${j.log_error}` : "No log stream yet.");
    showOutput(title, t, t.split("\n").length, stateOf(j.status) === "running");
  } catch (e) { showOutput(title, `Could not read the log: ${e.message || String(e)}`, 1, false); }
}
// Why there is no log: what is missing and where to look
function noLogWhy(x) {
  const live = stateOf(x.status) === "running";
  if (x.kind === "job") return live ? "No log yet: Batch writes it once the job's container starts" : "Batch has no log for this job";
  if (x.kind === "execution") {
    return x.loop ? "An improve loop has no log of its own: each child run has one"
      : live ? "No log yet: the runner writes its run folder and log when its instance boots"
        : "The execution stopped before its runner wrote a run folder, so there is no log";
  }
  if (x.dir === "alpasim-batch") return `${cli("launch alpasim-batch")} runs in your terminal; its output is there`;
  if (x.dir === "dataset-import") return "An import writes no log file: its Batch job's log is in CloudWatch";
  const name = x.log_name || `${x.dir}.log`;
  return live && x.log_by_phase ? `No ${name} yet: the runner uploads it at each phase and when the run ends`
    : `No ${name} under ${x.prefix}${live ? " yet" : ""}`;
}
const canLog = (x) => (x.kind === "run" && !!x.log_key) || (x.kind === "job" && !!x.has_log);
const openLog = (x) => (x.kind === "run" && x.log_key
  ? openViewer(x.bucket, x.log_key, "text", true, undefined, {live: stateOf(x.status) === "running"}) : openJobLog(x.id, x.text));
// Without a log: quiet text with the reason in its title, as a column of disabled buttons is noise
function logSlot(x, o) {
  o = o || {};
  const aria = o.small ? `Open log of ${x.text}` : null;
  if (canLog(x)) {
    return h("button", {type: "button", class: o.small ? "small" : o.primary ? "primary" : null, "aria-label": aria,
      onclick: () => openLog(x)}, "Open log");
  }
  const why = noLogWhy(x);
  return h("span", {class: "missing nowrap", title: why}, x.dir === "dataset-import" ? "No log file" : "No log yet", h("span", {class: "sr-only", text: `: ${why}`}));
}
// The Latest item in logSlot's form, with its job or execution row's facts
function latestOf(s, e) {
  const j = e.kind === "job" ? (s.jobs || []).find((x) => x.id === e.id) : null;
  const x = e.kind === "execution" ? (s.folderless || []).find((y) => y.arn === e.id) : null;
  return {...e, text: e.name || e.id, has_log: !!(j && j.has_log), starting: !!(x && x.starting),
    loop: e.kind === "execution" && (s.loops || []).some((y) => y.arn === e.id)};
}
// The accessible name adds the item: home has an Open run on each row
const openLatest = (s) => {
  if (!s.latest) return link(`#/step/${s.id}`, "Open stage", "btn small");
  const e = s.latest, word = OPEN_LABEL[e.kind] || "Open run";
  return h("a", {href: latestHref(e), class: "btn small", "aria-label": `${word} ${e.kind === "run" ? `${e.dir}/${e.id}` : e.name || e.id}`},
    word);
};
// the same number as the Latest row
const execTook = (x) => between(x.started, x.stopped) || (stateOf(x.status) === "running" ? soFar(x.started) : "");
// From the item's table row, else the stage's newest time
function latestTimes(s) {
  const e = s.latest;
  const r = e.kind === "run" && (s.runs || []).find((x) => x.run_id === e.id && x.dir === e.dir);
  if (r) {
    const live = stateOf(r.status) === "running";
    // A running run's duration_s is an earlier attempt's. Take the first start that parses: a cut run.json start must
    // not hide the execution's.
    const given = r.started || r.execution_started || r.instance_launched;
    return [[r.started, r.execution_started, r.instance_launched].find(okTime) || (given || r.record_written ? null : r.time),
      live ? null : r.finished || null, live ? soFar(runStart(r)) : dur(r.duration_s)];
  }
  const j = e.kind === "job" && (s.jobs || []).find((x) => x.id === e.id);
  if (j) {
    const live = stateOf(j.status) === "running";
    return [j.started || j.created, live ? null : j.stopped, between(j.started, j.stopped) || (live ? soFar(j.started || j.created) : "")];
  }
  // An improve loop, or an execution that stopped before it wrote a run folder
  const x = e.kind === "execution" && [...(s.loops || []), ...(s.folderless || [])].find((l) => l.arn === e.id);
  if (x) {
    const live = stateOf(x.status) === "running";
    return [x.started, live ? null : x.stopped, between(x.started, x.stopped) || (live ? soFar(x.started) : "")];
  }
  return stateOf(s.latest_status) === "running" ? [s.latest_time, null, soFar(s.latest_time)] : [null, null, ""];
}
// The Latest item's label (step, folder or state machine) and ID text
function latestItem(s) {
  const e = s.latest;
  if (e.kind === "run") {
    const r = (s.runs || []).find((x) => x.run_id === e.id && x.dir === e.dir);
    const sub = r && (s.substeps || []).find((x) => x.id === r.substep);
    // two or more folders: the folder's step in words, not its prefix
    return {label: r && r.step_label ? r.step_label : sub ? sub.step : s.dirs.length > 1 ? stageWord(e.dir) : null, text: e.id};
  }
  // what a job read, so a failed QC says on which drive
  if (e.kind === "job") {
    const j = (s.jobs || []).find((x) => x.id === e.id);
    return {label: j && j.input ? `Batch job on ${mask(j.input)}` : "Batch job", text: e.name || e.id};
  }
  const x = [...(s.loops || []), ...(s.folderless || [])].find((l) => l.arn === e.id);
  return {label: x && x.machine ? machineLabel(x.machine) : null, text: e.name || e.id};
}

// The home heading: counts of the rows below, worst first. Running counts billed runs, also those behind a newer state
// (busy) and a GPU desktop. When every running run is past its limit (od) the two counts merge, so no run counts twice.
// c: unreadable stages. dv: failed, not passed or stopped drives. Failed counts only what did not complete: a completed
// item that found a failure is one to look at.
function homeSentence(rows, busy, c, desk, bare, od, dv) {
  if (bare && !c.length && !desk) return "Nothing is deployed yet. Start with Setup.";
  const found = (s) => s.state === "failed" && stateOf(s.latest_status) === "ok";
  const n = (st) => rows.filter((s) => (st === "failed" ? s.state === st && !found(s)
    : s.state === st || (st === "caution" && found(s)))).length;
  const dn = (kind) => (dv || []).filter((x) => x.state.kind === kind).length;
  const drives = (kind, word) => (dn(kind) ? `${dn(kind)} drive${dn(kind) === 1 ? "" : "s"} ${word}` : "");
  const runs = (s) => Math.max(1, (s.counts || {}).running || 0);
  const up = rows.filter((s) => s.state === "running").reduce((k, s) => k + runs(s), 0)
    + busy.reduce((k, s) => k + runs(s), 0) + (desk ? 1 : 0);
  const same = !!od && od === up;
  const said = [n("failed") ? `${n("failed")} failed` : "", same ? `${up} running, ${od} past limit` : od ? pastLimit(od) : "",
    n("negative") ? `${n("negative")} did not pass` : "", n("caution") ? `${n("caution")} to look at` : "",
    drives("failed", "failed"), drives("negative", "did not pass"), drives("caution", "stopped"),
    c.length ? `${c.length} could not be read` : "", up && !same ? `${up} running` : ""].filter(Boolean);
  if (!said.length) return "Nothing failed and nothing is running.";
  const calm = !n("failed") && !n("negative") && !n("caution") && !c.length && !dn("failed") && !dn("negative")
    && !dn("caution");
  return [...(calm ? ["Nothing failed"] : []), ...said].join(" · ");
}

const LEGEND = [
  ["ok", "Succeeded", "The newest run or job succeeded."],
  ["ok", "Ready", "The data is there and nothing has run yet."],
  ["running", "Running", "A run, job or execution is in progress. On the line the arc draws itself."],
  ["failed", "Failed", "The newest run or job did not complete: it failed or timed out."],
  ["negative", "Did not pass, NO-GO", "The newest run or check completed and its verdict is no: a gate's NO-GO, a " +
    "recording check or QC that did not pass, a training that did not improve, a rollout off its path. Nothing broke."],
  ["caution", "With errors, 1 warning", "The newest run completed and part of it failed, or its result carries a " +
    "warning (a GO with a warning). Also a run past its time limit, a run without its run record, a search without its " +
    "result file, or AWS that could not be read."],
  ["info", "Needs a look, 2 to decide", "A result, or a count of runs or scenarios, that needs a look (an advisory " +
    "gate did not pass, a variant was rejected), or a decision that waits for you. Nothing broke."],
  ["stopped", "Aborted, Cancelled", "The newest run or execution was stopped on purpose (a cancel, or a stop in the " +
    "console). Nothing to do."],
  ["idle", "No runs yet", "Deployed, and nothing has run."],
  ["unknown", "Unknown", "No status could be read yet."],
  ["inactive", "Off, Not deployed", "The gate is off, or the stage's stack is not deployed."],
];

function lineInfo() {
  const two = CONFIG.region !== CONFIG.src_region;
  const b = infoButton("About the pipeline line", h("p", {class: "pop-title", text: "What the marks mean"}),
    h("div", {class: "legend-rows"}, LEGEND.flatMap(([k, word, text]) => [status(k, word), h("span", {text})])),
    h("p", {}, "The line reads as the data engine loop, left to right: Data, Generate, Train and evaluate, Release. " +
      "The stations have names, not numbers: an input can start at any of them. Validation has a result line for the " +
      "closed loop and one for the open loop. Lineage traces each output back to its inputs across every station."),
    h("p", {}, two ? "Each part's label names its region. The tick before Labelling is where the data moves from " +
      `${CONFIG.src_region} to ${CONFIG.region}. ` +
      `The data lake's jobs (Ingest, QC, the clip split, the captions and Search) run in ${CONFIG.src_region}. ` +
      `The GPU steps (Cosmos Curator, Labelling, Generate, Train and evaluate, Compare and decide, and Export) run in ` +
      `${CONFIG.region} and write to the artifacts bucket. Lineage runs in ${CONFIG.src_region}.` : `Every station runs in ${CONFIG.region}.`),
    h("p", {}, "Read from the run records, Step Functions, Batch and EC2. Files stream from S3 and are not kept on this computer."));
  b.querySelector(".popover").classList.add("wide");
  return b;
}

// home's one row when nothing needs a look
const newestOf = (xs) => xs.filter((s) => s.latest_time)
  .sort((a, b) => String(b.latest_time).localeCompare(String(a.latest_time)))[0] || null;
// Nothing was recorded (not a read failure), and what to open next. Tables and home rows say the short "No reason
// recorded".
const NO_REASON = {job: "No reason recorded. Open the job's log.", run: "No reason recorded. Open the run.",
  execution: "No reason recorded. Open the execution."};
// An item with a log points to Open log, beside it. A job says its Batch jobs row's words.
const noReason = (e) => (e.kind === "job" ? (canLog(e) ? NO_REASON.job : "No reason recorded. Open the job.")
  : canLog(e) ? "No reason recorded. Open the log." : NO_REASON[e.kind] || "No reason recorded.");
// Break a masked ARN after ":" and "/", not at the "-" of assumed-role. A piece wraps inside only when it does not fit.
const arnParts = (arn) => h("code", {class: "arn"}, String(arn).split(/(?<=[:/])/).map((p) => h("span", {class: "seg", text: p})));
const connNext = (x) => (x.error === "UI" ? "This page cannot reach the UI. Start it again in its terminal." : CRED_NEXT);
// The account shows masked only. withNext: what to do goes below the facts (the lamp's popover says it above).
function connFacts(withNext) {
  const x = HEALTH || {};
  const regions = CONFIG.region === CONFIG.src_region ? CONFIG.region : `GPU ${CONFIG.region}, data lake ${CONFIG.src_region}`;
  return h("div", {class: "conn-facts"}, facts([
    ["Status", x.connected ? status("ok", "Connected") : status("failed", "Not connected")],
    ["Account", x.account_masked || CONFIG.account_masked || dash()],
    ["Role", x.role || CONFIG.role || dash()],
    ["Identity", x.identity_masked || CONFIG.identity_masked ? arnParts(mask(x.identity_masked || CONFIG.identity_masked)) : null],
    ["Regions", regions],
    ["Checked", x.at ? h("span", {title: `${when(new Date(x.at).toISOString())}`, text: ago(new Date(x.at).toISOString())}) : null],
    ["Reason", x.connected ? null : maskErr([x.error, x.message].filter(Boolean).join(": ")) || null]]),
  withNext && !x.connected ? h("p", {class: "conn-next"}, prose(connNext(x))) : null);
}

// Home has no panel, so the board and charts get the width. Only a lost connection shows one.
function homeDetail() {
  renderDetail(...((HEALTH || {}).connected ? [] : [dgroup("Connection", {}, connFacts(true))]));
}

// --- What needs you on home -------------------------------------------------------------------------------------------
// The items that need you. one: the errors merge into one, so they get no rows. Decisions that wait are on the Flywheel
// band, not here. Each bench and each failed result line is a row of its own, so a later one never hides a failure.
// Runs past their time limit lead.
function homeNeeds(steps, one) {
  // Ingest's failed check and stopped drives are the Drives row's
  const by = (...sts) => steps.filter((s) => sts.includes(s.state) && !(s.drive && ["failed", "negative"].includes(s.state))
    && !(s.drives_stopped && s.state === "caution"));
  // name: so two benches in the heading are not "Performance bench" twice
  const benchRow = (s, state, e, counts) => ({id: s.id, title: "Performance bench", state, latest: e, latest_time: e.time || null,
    latest_status: e.status, counts: counts || {}, say: state === "failed" ? `${e.step} failed` : e.step,
    name: `the ${/ bench$/.test(e.step) ? e.step : `${e.step} bench`}`,
    overdue_run: counts && counts.overdue ? s.benches.overdue_run : null});
  const benched = steps.filter((s) => s.benches);
  const benchFailed = benched.flatMap((s) => (s.benches.failed || []).map((e) => benchRow(s, "failed", e)));
  const benchRunning = benched.filter((s) => s.benches.running).map((s) => benchRow(s, "running", s.benches.running,
    {running: s.benches.running_count, overdue: s.benches.overdue}));
  const lineOf = (s, e) => linesOf(s).find((x) => e && x.id === e.group);
  const named = (s) => (lineOf(s, s.latest) ? {...s, title: `${s.title} · ${lineOf(s, s.latest).title}`} : s);
  // A line's own failure or negative verdict, else its newest newer run that failed
  const lineRows = (s) => (s.state === "error" ? [] : linesOf(s)
    .map((x) => [x, x.state === "failed" ? x.latest : lineFailed(x) ? x.failed_latest : x.state === "negative" ? x.latest : null])
    .filter(([, e]) => e && !(s.latest && e.id === s.latest.id))
    .map(([x, e]) => ({...s, title: `${s.title} · ${x.title}`, line: x.title, state: e === x.latest ? x.state : "failed",
      latest: e, latest_time: e.time || null, latest_status: e.status, word: e === x.latest ? x.word : undefined, look: false,
      counts: {}})));
  // A negative verdict is a row as a look is: done, the result is no
  const look = by("negative", "caution").filter((s) => !s.waiting);
  const lowFirst = (t) => t.charAt(0).toLowerCase() + t.slice(1);
  // A running station takes its newest item's line name, unless another line runs: the station's name then covers
  // those billed runs too
  const runName = (s) => {
    const x = lineOf(s, s.latest);
    return x && !linesOf(s).some((o) => o !== x && o.running) ? {...named(s), name: `${s.title}'s ${lowFirst(x.title)}`} : s;
  };
  const running = [...by("running").map(runName), ...benchRunning];
  const rowed = new Set([...by("failed", "running", "error"), ...look].map((s) => s.id));
  // A line's failure on a station in another state is a row of its own, named by its lines so it does not read as the
  // station. Lines that end in the same word share it (closed and open loops).
  const liveLines = steps.filter((s) => s.state !== "failed").flatMap(lineRows);
  const listed = [...by("failed").flatMap((s) => [named(s), ...lineRows(s)]),
    ...liveLines, ...benchFailed, ...look, ...running,
    ...steps.filter((s) => lateOf(s) && s.state !== "error" && !rowed.has(s.id)), ...(one ? [] : by("error"))];
  const linesName = (id) => {
    const ts = liveLines.filter((x) => x.id === id).map((x) => lowFirst(x.line)), last = ts[0].split(" ").pop();
    const same = ts.length > 1 && ts.every((t) => t.endsWith(` ${last}`));
    return `${steps.find((s) => s.id === id).title}'s ${same
      ? `${listJoin(ts.map((t) => t.slice(0, -last.length - 1)))} ${last}s` : listJoin(ts)}`;
  };
  const lineNamed = liveLines.map((x) => ({...x, name: linesName(x.id)}));
  return {failed: [...by("failed"), ...lineNamed, ...benchFailed], look, running,
    overdue: [...steps, ...benchRunning].reduce((n, s) => n + lateOf(s), 0),
    attention: [...listed.filter(lateOf), ...listed.filter((s) => !lateOf(s))]};
}
// Home's rows, most urgent first. x: the other rows, null when there is none
function homeRows(attention, row, x) {
  const rest = attention.filter((s) => !lateOf(s));
  const of = (...sts) => rest.filter((s) => sts.includes(s.state)).map(row);
  return [...attention.filter(lateOf).map(row), ...of("failed", "negative", "caution"), x.drives, x.setupBad ? x.setup : null,
    ...of("running"), ...x.desks, ...of("error"), x.deskErr, x.setupBad ? null : x.setup].filter(Boolean);
}

// Jobs that are off or not deployed stop every drive: home says it once, in the plural. It parses the text of
// recording.py drive_state ("Its recording check jobs are off: …"). Null for another reason.
const OFF_JOBS = /^Its (.+?) jobs are (?=off\b|not deployed\b)/;
const offJobsWhy = (raw) => {
  const m = OFF_JOBS.exec(raw || "");
  return m ? sentence(`${cap(m[1])}${/check$/.test(m[1]) ? "s" : " jobs"} are ${raw.slice(m[0].length)}`) : null;
};

// Home is the Overview (#/)
async function viewHome() {
  // Home shows even when a side read fails (no stack, no permission): each part reports its own failure
  const [data, other, desks, checks, ov] = await Promise.all([loadStrip(false), api("/api/other").catch((e) => ({error: e})),
    api("/api/desktops").catch((e) => (e.status === 404 ? null : {error: e})), api("/api/checks").catch(() => null),
    api("/api/overview").catch((e) => ({error: e}))]);
  const drv = needFirst(((ov && ov.drive_rows && ov.drive_rows.drives) || [])
    .filter((x) => x.state && ["failed", "negative", "caution"].includes(x.state.kind)));
  const upDesks = ((desks && desks.desktops) || []).filter((x) => x.state === "running");
  if (desks && !desks.error) deskInMenu(upDesks.length > 0);
  const deskErr = desks && desks.error;
  const by = (...sts) => data.steps.filter((s) => sts.includes(s.state));
  const errors = by("error");
  // Runs behind a newer state: the heading counts them as running too
  const busy = data.steps.filter((s) => s.state !== "running" && s.state !== "error" && (s.counts || {}).running > 0);
  // Unreadable stages merge into one error when disconnected, on expired credentials or with one shared error
  const hx = HEALTH || {};
  const lost = errors.length > 0 && (!hx.connected || errors.some((s) => credErr(s.summary)));
  const one = lost || (errors.length > 1 && errors.every((s) => s.summary === errors[0].summary));
  const {failed, look, running, overdue, attention} = homeNeeds(data.steps, one);
  const stageLink = (s) => h("a", {class: "attn-stage plain", href: `#/step/${s.id}`},
    GLYPH[s.id] ? h("span", {class: "n"}, glyphOf(s)) : null, s.title);
  const rowTime = (s) => (!s.latest_time ? "" : s.state === "running"
    ? h("span", {title: `Started ${whenLocal(liveStart(s))}`, text: soFar(liveStart(s))}) : timeEl(s.latest_time));
  // The reason and counts in up to 2 lines, the title holds all. The past-limit count is never the cut end. raw: the
  // masked recorded reason, which the title adds when the row lacks it.
  const why2 = (parts, past, raw) => {
    // No "stopped.;": drop each final full stop. A clause can be a link.
    const xs = parts.filter(Boolean).map((x, i, all) => (typeof x === "string" && (all.length > 1 || past) ? x.replace(/\.\s*$/, "") : x));
    if (!xs.length && !past) return null;
    const el = h("span", {class: "attn-why"}, xs.flatMap((x, i) => [i ? "; " : null, x]), xs.length && past ? "; " : null, past);
    const said = (t) => String(t).trim().replace(/\.\s*$/, "").toLowerCase();
    el.title = raw && !said(el.textContent).includes(said(raw)) ? `${el.textContent} (${raw})` : el.textContent;
    return el;
  };
  // Plain words (plainWhy), else the recorded text, never a pointer:
  // a reason that is code often says what to do (accept a licence, set a token). The 2-line clamp limits its length
  const recorded = (raw) => cap(plainWhy(raw).say) || sentence(raw);
  const row = (s) => {
    // A result that fell says its word and numbers, without the lead that its lamp says
    const raw = s.state !== "error" && s.latest && s.latest.reason ? maskErr(s.latest.reason) : "";
    const res = FOUND.includes(s.state) && s.latest && s.latest.result;
    // The result's word once (⊘ Reward did not rise · 0.61 → 0.48 …)
    const own = res ? leadOff(besideLamp(s.latest.status, res).word, stepLabel(s)) : "";
    const ranFailed = !!res && stateOf(s.latest.status) === "failed";
    const found = !res ? "" : ranFailed && res.kind === "failed" ? mask(res.word)
      : res.kind === "failed" && s.state === "failed" ? mask(res.text || res.word)
      : FOUND.includes(res.kind) ? [own.toLowerCase() === String(stepLabel(s)).toLowerCase() ? "" : own, res.text]
        .filter(Boolean).map(mask).join(" · ") : "";
    const why = s.state === "error" ? `${maskErr(sentence(s.summary))} ${nextFor(s.summary, 502)}`
      : raw ? recorded(raw) : found || (s.state === "failed" && s.latest ? "No reason recorded" : "");
    // A newer failure must not hide running billed runs. Each link in a row opens a different page.
    const cs = s.counts || {};
    const more = s.state === "running" && cs.running > 1 ? cs.running - 1 : 0;
    const behind = s.state !== "running" && s.state !== "error" && cs.running > 0 ? cs.running : 0;
    // Also for the only running run: a billed run that may be stuck must not go unseen
    const past = cs.overdue ? status("caution", pastLimit(cs.overdue)) : null;
    // The word links to that run, unless the row's button opens it
    const od = s.overdue_run;
    if (past && od && !(s.latest && s.latest.id === od.id)) {
      const w = past.querySelector(".word");
      w.replaceChildren(h("a", {href: runHref(od.bucket, od.dir, od.id), title: `Open ${od.id}`}, w.textContent));
    }
    // A billed run is one click from home
    const toRun = (text) => h("a", {href: `#/step/${s.id}/running`, title: `Show the running runs of ${s.title}`}, text);
    // say: what the row is when its stage cell does not say it (a bench)
    const said = s.say && why ? [s.say, why.replace(/^No reason/, "no reason")] : [s.say, why];
    const latest = h("span", {class: "attn-latest"}, s.state === "error" ? why2([why], null)
      : [latestLink(s.latest, true), why2([...said, more ? toRun(`and ${more} more running`) : behind ? toRun(`${behind} running`) : ""], past, raw)]);
    return h("div", {class: `attn-row${s.state === "error" ? " is-error" : ""}`},
      h("span", {class: "attn-status"}, stepPill(s)),
      stageLink(s),
      latest,
      h("span", {class: "attn-time"}, rowTime(s)),
      h("span", {class: "attn-act"}, s.state === "failed" && s.latest && s.latest.log_key && !(more || behind)
        ? h("button", {type: "button", class: "small", "aria-label": `Open the log of ${s.latest.id}`,
          onclick: () => openViewer(s.latest.bucket, s.latest.log_key, "text", true)}, "Log") : null,
      openLatest(s)));
  };
  // The bad drives in one row: the first two of the worst state and the first one's reason. Jobs that are off say the
  // plural sentence alone (offJobsWhy), and the board's rows then give only their state.
  const driveRaw = (x) => (x.state.reason ? maskErr(x.state.reason) : "");
  const driveWhy = (x) => {
    const raw = driveRaw(x);
    const off = offJobsWhy(raw);
    if (off) return off;
    return raw ? `${x.state.word}. ${reasonWords(raw) || recorded(raw)}` : x.state.word;
  };
  const drivesRow = () => {
    if (!drv.length) return null;
    const x = drv[0];
    // One drive: its action is its one link, so its name is text
    const same = drv.filter((d) => d.state.kind === x.state.kind);
    const names = same.slice(0, 2).flatMap((d, i) => [i ? ", " : null, same.length === 1
      ? h("span", {class: "mono", text: d.name}) : monoLink(`#/drive/${enc(d.name)}`, d.name)]);
    const show = () => showDrives(x.state.kind);
    return h("div", {class: "attn-row is-drives"}, h("span", {class: "attn-status"}, x.state.kind === "failed"
      ? status("failed", "Failed") : x.state.kind === "negative" ? status("negative", "Did not pass") : status("caution", "Stopped")),
    h("button", {type: "button", class: "attn-stage attn-jump", "aria-controls": "ov-drives", onclick: show,
      title: "Show them on the Drives board below"}, "Drives"),
    h("span", {class: "attn-latest"}, h("span", {class: "attn-names"}, names, same.length > 2 ? ` and ${same.length - 2} more` : null),
      why2([driveWhy(x)], null, driveRaw(x))),
    h("span", {class: "attn-time"}, x.state.at || x.ingested ? timeEl(x.state.at || x.ingested) : ""),
    h("span", {class: "attn-act"}, same.length === 1 ? link(`#/drive/${enc(x.name)}`, reasonWords(driveRaw(x)) ? "How to fix" : "Open drive", "btn small")
      : h("button", {type: "button", class: "small", "aria-controls": "ov-drives", onclick: show}, "Show drives")));
  };
  // Nothing needs you: the newest item's row. Its lamp is the item's status, not an output word.
  const newestRow = () => {
    const s = newestOf(data.steps.filter((x) => x.latest));
    if (!s) return null;
    return h("div", {class: "attn-row"}, h("span", {class: "attn-status"}, s.output ? statusPill(s.latest.status) : stepPill(s)), stageLink(s),
      h("span", {class: "attn-latest"}, latestLink(s.latest, true), h("span", {class: "attn-why", text: "The newest run or job"})),
      h("span", {class: "attn-time"}, rowTime(s)),
      h("span", {class: "attn-act"}, openLatest(s)));
  };
  // A running GPU desktop gets a row: it is billed by the hour
  const deskRow = (x) => h("div", {class: "attn-row"}, h("span", {class: "attn-status"}, status("running", "Running, billed")),
    h("a", {class: "attn-stage plain", href: "#/desktop"}, "GPU workbench"),
    h("span", {class: "attn-latest"}, h("span", {class: "id", title: x.id, text: x.id}), why2([x.type], null)),
    h("span", {class: "attn-time"}, x.launched
      ? h("span", {title: `Launched ${whenLocal(x.launched)}`, text: soFar(x.launched)}) : ""),
    h("span", {class: "attn-act"}, link("#/desktop", "Open workbench", "btn small")));
  // Billed work that may run must not vanish silently
  const deskErrRow = (e) => {
    const t = `Could not read the workbenches: ${maskErr(sentence(e.message || String(e)))} ${nextFor(e.message, e.status)}`;
    return h("div", {class: "attn-row is-error"}, h("span", {class: "attn-status"}, status("caution", "Error")),
      h("a", {class: "attn-stage plain", href: "#/desktop"}, "GPU workbench"),
      h("span", {class: "attn-latest"}, why2([t], null)),
      h("span", {class: "attn-time"}, ""),
      h("span", {class: "attn-act"}, link("#/desktop", "Open workbench", "btn small")));
  };
  // Stages without a stack and failed checks. Returns [the row, whether a check failed].
  const setupRow = () => {
    const stacks = [...new Set(by("unavailable").map(reasonText))];
    const bad = CHECKS.map((c) => [c, checks && checks.checks[c.id]]).filter(([, x]) => x && CHECK_BAD.includes(x.outcome));
    if (!stacks.length && !bad.length) return [null, false];
    const to = bad.length ? `#/checks/${bad[0][0].id}` : "#/checks/setup";
    // The first failure's text, the counts in brackets. The title holds all.
    const firstFail = (x) => ((x.errors || [])[0] || (x.sections || []).flatMap((sec) => sec.checks)
      .find((c) => c.level === "FAIL") || {}).message;
    // in the Checks page's words (1 did not pass, 2 warnings)
    const short = (c) => checkCounts(c, ["FAIL", "WARN"]);
    const said = bad.map(([c, x]) => {
      const f = firstFail(x), n = short(x.counts);
      return `${cli(c.id)}: ${f ? `${maskErr(f)}${n ? ` (${n})` : ""}` : checkCounts(x.counts) || outcomeOf(x)[1].toLowerCase()}`;
    });
    const notUp = stacks.length ? `${listJoin(stacks)} ${stacks.length === 1 ? "is" : "are"} not deployed` : null;
    const lead = `${[notUp, ...said].filter(Boolean).join("; ")}.`;
    const t = `${[notUp,
      ...bad.map(([c, x]) => `${cli(c.id)}: ${checkCounts(x.counts) || outcomeOf(x)[1].toLowerCase()}`)].filter(Boolean).join("; ")}. ` +
      "The checks say what is missing and how to set it up.";
    const last = bad.map(([, x]) => x.finished).filter(Boolean).sort().pop();
    const w = why2([lead], null);
    w.title = `${lead} ${t}`;
    // checks that ran and said no did not pass (⊘). A check that could not run failed (×)
    const no = bad.every(([, x]) => x.outcome === "failed");
    return [h("div", {class: "attn-row"}, h("span", {class: "attn-status"}, bad.length
      ? status(no ? "negative" : "failed", no ? "Did not pass" : "Failed") : status("inactive", "Not set up")),
    h("a", {class: "attn-stage plain", href: to}, "Setup"),
    h("span", {class: "attn-latest"}, w),
    h("span", {class: "attn-time"}, last ? timeEl(last) : ""),
    h("span", {class: "attn-act"}, link(to, "Open checks", "btn small"))), bad.length > 0];
  };
  const [setup, setupBad] = setupRow();
  const rows = homeRows(attention, row, {drives: drivesRow(), setup, setupBad, desks: upDesks.map(deskRow),
    deskErr: deskErr && !lost ? deskErrRow(deskErr) : null});
  const quiet = !rows.length && !one ? newestRow() : null;
  // The merged error: the connection lamp's reason and what to do
  const msg = lost && !hx.connected ? [hx.error, hx.message].filter(Boolean).join(": ") || sentence(errors[0].summary)
    : sentence(errors[0] && errors[0].summary);
  const oneErr = one ? errorBlock(lost ? "Not connected to AWS." : `${cap(countWord(errors.length))} stages gave the same error.`,
    sentence(msg), lost ? connNext(hx) : nextFor(msg, 502), true) : null;
  const dirLinks = (b) => ((other[b] || []).length
    ? h("div", {class: "links"}, other[b].map((d) => monoLink(`#/dir/${b}/${enc(d)}`, runsDir(d)))) : none("None"));
  // Unreadable folders are one quiet line: the rest of home still shows
  const oe = other.error;
  const fx = [["gpu", `Artifacts bucket, ${CONFIG.region}`], ["lake", `Data lake, ${CONFIG.src_region}`]]
    .filter(([b]) => (other[b] || []).length).map(([b, t]) => [t, dirLinks(b)]);
  const folders = oe ? h("p", {class: "empty-text"}, `Could not read the folders: ${maskErr(sentence(oe.message || String(oe)))}`,
    credErr(oe.message) ? null : [" ", prose(nextFor(oe.message, oe.status))])
    : fx.length ? kv(fx) : null;
  // Run folders of no stage: rarely used, so closed and last
  const nFolders = fx.reduce((n, [, el]) => n + el.querySelectorAll("a").length, 0);
  const foldersPart = folders ? h("details", {class: "disclosure home-folders", id: "home-folders", "data-key": "home-folders"},
    h("summary", {}, h("span", {class: "record-title", text: "Other run folders"}),
      nFolders ? h("span", {class: "count", text: String(nFolders)}) : null),
    h("div", {class: "disclosure-bar"}, infoButton("About other run folders", "Run folders that no stage shows.")), folders) : null;
  // No stage is deployed (a new account)
  const bare = !by("ok", "idle", "running", "failed", "negative", "caution", "stopped").length && by("unavailable").length > 0;
  // The situation is a plain subtitle: no lamp, no colour
  render(plate("readout", h("div", {class: "page-head home-title"}, h("div", {class: "head-main"}, h("div", {class: "head-title"},
    h("div", {class: "title-row"}, h("h1", {text: "Overview"})),
    // The line breaks only at a ·. A long part wraps as words, so a phone never scrolls sideways.
    h("div", {class: "head-sub"}, h("p", {class: "head-counts"}, ((ps) => ps.flatMap((t, i) => [i ? " · " : null,
      ps.length > 1 && t.length <= 32 ? h("span", {class: "nowrap", text: t}) : t]))(homeSentence(attention, busy, errors,
      upDesks.length > 0, bare, overdue, drv).split(" · ")))))),
  h("div", {class: "head-actions"}, aboutButton("home"))),
    oneErr,
    !rows.length && !one && CONFIG.operate ? h("div", {class: "actions"}, link("#/launch", "Launch a run", "btn")) : null,
    rows.length || quiet ? h("div", {class: "attn"}, rows.length ? rows : quiet) : null,
    drivesSections(ov, {said: drv.length && offJobsWhy(driveRaw(drv[0])) ? drv[0].state.reason : null}),
    coverageHome(),
    activitySection(),
    foldersPart));
  mountActivity($("activity"));
  homeDetail();
}

// --- The Input and output block of a stage page (#stage-io) ----------------------------------------------------------
// Its subject is the server's (App.step_io). Before any run, the station's reads and writes say what it takes and
// makes. It keeps its place in every state.
let IO_STEP = null;   // the stage of the block on the page: a search answered here draws the block again
const IO_LIST = {ingest: "stage-drives", qc: "stage-qc-drives"};
function stageIo(s, io, d, o) {
  io = {...(io || s.io || {state: "idle", input: [], output: []})};
  io.reads = io.reads || s.reads;
  io.writes = io.writes || s.writes;
  // Search: the query and mode share one row, and a None filter goes
  const rawIn = (io.input || []).filter((x) => !(s.search && x.k === "Filter" && x.v === "None"));
  io.input = rawIn;
  const q = rawIn.find((x) => x.k === "Query"), m = rawIn.find((x) => x.k === "Mode");
  if (s.search && q && m && q.v && m.v) io.input = rawIn.filter((x) => x !== m).map((x) => (x === q ? {...q, v: `${q.v} · ${m.v}`} : x));
  const sub = io.subject;
  const tools = h("span", {class: "io-tools"}, io.confidential ? confTag() : null);
  const drive = io.kind === "drive" && sub ? sub.drive : null;
  const href = sub && sub.id ? runHref(sub.b, sub.dir, sub.id) : drive ? `#/drive/${enc(drive)}` : null;
  // The line wraps before a dot, never after it (.io-part)
  const after = (x) => (x ? [" ", h("span", {class: "io-part"}, h("span", {class: "io-dot", "aria-hidden": "true", text: "·\u00a0"}), x)]
    : null);
  // A run that the head's Latest names already (same) gets one short line. Search says whose search it is also then:
  // the form is between them.
  const mine = !!s.search && !!sub && searchMine().has(sub.id);
  const same = io.same && !!s.latest && (isLive(s) || !!s.output) && !s.search;
  const step = () => (drive ? "Drive" : s.search ? (mine ? "Your search" : "Latest search") : mask(sub.step || ""));
  const line = () => h("span", {class: "io-subject"}, h("span", {class: mine ? "io-step io-mine" : "io-step", text: step()}),
    after(drive ? monoLink(href, drive) : idLink(href, sub.id)),
    after(drive ? (sub.state ? status(sub.state.kind, mask(sub.state.word)) : null) : runLamp(sub.status, sub.result, true)),
    after(sub.time ? h("span", {title: when(sub.time), text: ago(sub.time)}) : null));
  const head = sub && !same ? line()
    : sub && same ? h("span", {class: "io-subject", text: drive ? "The Latest drive above" : "The Latest run above"}) : null;
  // Lineage: the newest AlpaSim run's chain, also before the graph is built
  const preview = sub ? stagePreview(s, io, d, tools) : io.kind === "lineage" ? newestChain() : null;
  const files = sub && sub.id ? (n, more) => runAtLink(href, "run-files", `${n}${more ? "+" : ""} ${n === 1 ? "file" : "files"} in Files`) : null;
  const row = sub && sub.id ? (s.runs || []).find((r) => r.run_id === sub.id && r.dir === sub.dir) : null;
  // The Latest box (o.split) takes the preview and the subject line. The block goes in its fold, with the subject's
  // line when it is not the head's Latest (o.e).
  if (o && o.split) {
    // A drive's Source row goes to the box's top line as its Dataset
    const drow = drive ? ((s.drive_rows || {}).drives || []).find((x) => x.name === drive) : null;
    const src = drow ? rawIn.find((x) => x.k === "Source" && x.v) : null;
    const ins = drow ? driveFacts(drow, (io.input || []).filter((x) => x !== src)) : io.input;
    // The box's head says the Outcome: its Outcome row keeps only the result files
    const outcome = same && o.e && o.e.kind === "run" && !!o.e.result;
    // tools (the confidential tag) goes to the box's head: the folded block's head is hidden
    return {line: sub ? line() : null, preview, sub, tools, source: src ? src.v : null,
      block: ioBlock({...io, input: ins}, {page: "step", id: "stage-io", key: `stage|${s.id}`, own: sub && sub.id, dir: sub && sub.dir,
        params: row && row.params, note: o.e && sub && !same ? line() : null, preview: null, files, outcome, cont: sub && sub.id
          ? () => runAtLink(href, "run-fail", "Continue this run") : null})};
  }
  const fold = searchFold(s, sub, mine);
  // Search: a box of its own, as a Latest run. As the head's Latest (o.seHead), its reason and Open log go under its
  // title.
  if (s.search && sub && sub.id && !fold) {
    const sh = (o && o.seHead) || {};
    const shLines = (sh.lines || []).filter(Boolean);
    // No hits: the preview says the Hits row's word, so the row keeps only its result file
    const said = !!preview && !!sub.result && sub.result.kind === "idle";
    const cont = () => runAtLink(href, "run-fail", "Continue this run");
    // Hits without its label, which would repeat the word. A running search has no say line: its lamp says it.
    const parts = (io.output || []).map((x) => (x.k === "Hits" && said ? {k: x.k, files: x.files} : x)).map((x) => {
      const v = ioValue(x, sub.id, {cont});
      return v.length ? h("span", {class: "se-got-part"}, x.k === "Hits" ? null : h("span", {class: "label", text: mask(x.k)}), v) : null;
    }).filter(Boolean);
    const say = io.say && io.state !== "running" ? status("caution", io.say) : null;
    const more = io.files ? files(io.files, io.files_more) : null;
    const back = say || parts.length || more ? h("p", {class: "se-got"}, say, parts, more) : null;
    // the head's Latest reason (also that none was recorded) is this lamp's tooltip, as the head's lamp has it
    const seLamp = runLamp(sub.status, sub.result, true);
    if (sh.why) whyOn(seLamp, sh.why);
    return h("section", {class: "section latest-box search-latest", id: "stage-io", "aria-labelledby": "stage-io-h"},
      h("div", {class: "lb-head"}, h("h2", {class: "lb-title", id: "stage-io-h", text: step()}),
        h("div", {class: "lb-facts"}, seLamp, idLink(href, sub.id),
          sub.time ? h("span", {class: "lb-age", title: when(sub.time), text: ago(sub.time)}) : null, tools),
        sh.log ? h("div", {class: "lb-acts", role: "group", "aria-label": `${step()} actions`}, sh.log) : null),
      shLines.length ? h("div", {class: "lb-lines"}, ...shLines) : null,
      h("div", {class: "lb-body"}, searchAsked(rawIn, sub), preview, back));
  }
  return ioBlock(io, {page: "step", id: "stage-io", key: `stage|${s.id}`, own: sub && sub.id, dir: sub && sub.dir,
    params: row && row.params, note: head, preview, files, fold,
    // no hits: as above
    outSaid: !!s.search && !!preview && !!sub && !!sub.result && sub.result.kind === "idle",
    drawn: io.kind === "lineage" && !sub,
    // Search's controls and a station's first lines say it before any run
    bare: !s.search && !(s.first || []).length,
    // the clips after the rows, but a failed drive's reason line stays first
    rowsFirst: s.id === "curation" || (s.id === "ingest" && !!io.clips_prefix
      && !["failed", "negative"].includes(((sub || {}).state || {}).kind)),
    cont: sub && sub.id ? () => runAtLink(href, "run-fail", "Continue this run") : null,
    // no second link: the subject line and Open run link it
    tools: [tools]});
}
// Find similar: a search of another clip or query is not this clip's answer, so its block draws closed with these
// words. A search without its result stays open: it cannot say what it asked.
function searchFold(s, sub, mine) {
  const ex = s.search && sub && sub.id ? searchExample() : "";
  const got = sub && sub.result && ["ok", "idle"].includes(sub.result.kind) ? sub.result : null;
  if (!ex || !got || got.example === ex) return null;
  const asked = [got.text ? mask(got.text) : "", ...searchWords(got, false)].filter(Boolean).join(" · ");
  return `${mine ? "Your search" : "Latest search"}, not this clip${asked ? `: ${asked}` : ""}`;
}
// The same search, not folded, and no newer search answered on this page
function searchShowsLatest(s, e) {
  const sub = (s.io || {}).subject;
  if (!s.search || !e || e.kind !== "run" || !sub || !sub.id || latestHref(e) !== runHref(sub.b, sub.dir, sub.id)) return false;
  const answered = searchAnswered();
  return !(answered && answered > sub.id) && !searchFold(s, sub, searchMine().has(sub.id));
}
// The query or example clip, then the other Input rows. The mode keeps only the Search controls' word.
function searchAsked(rows, sub) {
  const res = sub.result || {};
  const q = rows.find((x) => x.k === "Query" && x.v);
  const lead = q ? h("p", {class: "se-asked-q", text: mask(String(q.v))})
    : res.example ? h("p", {class: "se-asked-q"}, "Like ", h("a", {href: clipHref(res.example), title: mask(res.example)},
      mask(exampleWords(res.example))))
      : res.text ? h("p", {class: "se-asked-q", text: cap(mask(res.text))}) : null;
  const word = (x) => (x.k === "Mode" ? String(x.v).split(/: | \(/)[0] : String(x.v));
  const pairs = rows.filter((x) => x !== q && x.v)
    .map((x) => h("span", {class: "head-time"}, h("span", {class: "label", text: mask(x.k)}), h("span", {text: mask(word(x))})));
  return lead || pairs.length ? h("div", {class: "se-asked"}, lead, pairs.length ? h("p", {class: "head-times se-asked-of"}, pairs) : null)
    : null;
}
// A drive's Input rows plus the Drives row facts that they lack
function driveFacts(row, input) {
  const said = new Set(input.map((x) => String(x.k).toLowerCase()));
  const rigFile = row.flow && row.flow.rig_file;
  const open = rigFile && row.rig ? h("button", {type: "button", class: "quiet", "aria-label": `Open the rig.yaml of ${mask(row.rig)}`,
    onclick: () => openViewer("restricted", rigFile, "text")}, "Open") : null;
  const rows = input.map((x) => (x.k === "Rig" && open ? {...x, el: open}
    : x.k === "Vehicle" && row.platform && x.v === row.vehicle ? {...x, v: `${x.v} (${row.platform})`} : x));
  const add = [["Vehicle", row.vehicle ? (row.platform ? `${row.vehicle} (${row.platform})` : row.vehicle) : null],
    ["Rig", row.rig || null], ["Size", row.bytes ? size(row.bytes) : null], ["Campaign", row.campaign || null]]
    .filter(([k, v]) => v && !said.has(k.toLowerCase())).map(([k, v]) => ({k, v, ...(k === "Rig" && open ? {el: open} : {})}));
  return [...rows, ...add];
}
// tools: where the confidential tag of a run on PhysicalAI-AV data goes. d: a search's /api/run answer when read
// already.
function stagePreview(s, io, d, tools) {
  const sub = io.subject;
  if (io.kind === "drive") {
    if (s.id === "curation") return io.clips_prefix ? clipPreview(io.clips_prefix, null, {id: "stage-clips"}) : null;
    if (s.id === "qc") return blurPreview(sub.drive);
    // Ingest: a failed drive shows its reason with How to fix, else its first clips
    const st = sub.state || {};
    const row = ((s.drive_rows || {}).drives || []).find((x) => x.name === sub.drive);
    return ["failed", "negative"].includes(st.kind) ? h("div", {class: "io-preview io-verdict"},
      (row && whyLine(row)) || link(`#/drive/${enc(sub.drive)}`, "How to fix", "quiet"))
      : io.clips_prefix ? clipPreview(io.clips_prefix, null, {id: "stage-clips", small: true, row: true}) : null;
  }
  // d: showHits checked the result already, so the hits show before the status reads Succeeded
  if (s.search) return (sub.status === "SUCCEEDED" || d) && sub.result && ["ok", "idle"].includes(sub.result.kind)
    ? hitsPreview({bucket: sub.b, dir: sub.dir, run_id: sub.id, result: sub.result}, d, tools) : null;
  if (s.kind === "decide") return null;   // the gate's verdict is its Output row
  // Labelling: the newest label review video, when the subject is another step's
  const ref = io.review || (sub.status === "SUCCEEDED" ? sub : io.last);
  // An older run's video names its run, so it never reads as the newest output. The tiles do not repeat the Outcome.
  return ref ? outputPreview(ref, tools, ref === io.last && !io.review ? "Last run that succeeded" : "", ref === sub && !!sub.result) : null;
}
// QC's preview: the blurred copy of the drive's first camera that has one
function blurPreview(name) {
  const box = h("div", {class: "io-preview"}, loading("Reading the drive's blurred video…"));
  box.dataset.keep = `io-blur|${name}`;
  api("/api/drive", {name}).then((dr) => {
    const f = (dr.files || []).find((x) => x.anonymised_key);
    if (!f) { ioGone(box); return; }
    const leaf = f.anonymised_key.split("/").pop();
    // A failed video leaves its column: the note takes the whole width
    const p = camPlayer({aria: () => `Blurred video ${leaf}`,
      failed: () => box.replaceWith(note("warn", "Its blurred video did not load. Open the drive for its files."))});
    p.show({b: "lake", key: f.anonymised_key}, null);
    box.replaceChildren(p.fig);
  }).catch(() => ioGone(box));
  return box;
}
// A search answered on this page: its hits go under the controls, else the block stays (orElse). It resolves with the
// result only when the block shows id's hits. A succeeded search never changes, so HITS_KEPT lets a redraw draw it at
// once, never the older block first.
let HITS_KEPT = null;   // {id, d}: the newest succeeded search answered here
function searchBlock(id, d) {
  const i = d.info || {};
  // The page may have left Search during the read: never replace another stage's block
  if (!i.result || !["ok", "idle"].includes(i.result.kind) || !IO_STEP || !IO_STEP.search || !d.io) return null;
  const was = IO_STEP.io || {};
  const sub = {b: "lake", dir: "search-query", id, step: (was.subject || {}).step || "Search query", status: i.status,
    time: i.time || i.started, result: i.result};
  const same = (was.subject || {}).id === id;
  const io = {...d.io, reads: was.reads, writes: was.writes, subject: sub,
    others: (was.others || 0) + (was.subject && !same ? 1 : 0)};
  return {blk: stageIo(IO_STEP, io, d), io};
}
function showHits(id, orElse) {
  const no = () => { if (orElse) orElse(); return false; };
  return api("/api/run", {b: "lake", dir: "search-query", id}).then((d) => {
    const got = searchBlock(id, d);
    if (!got) return no();
    const old = $("stage-io"), form = $("stage-form");
    if (old) old.replaceWith(got.blk); else if (form) form.after(got.blk); else return no();
    // A later search on this page counts this one among Other runs
    IO_STEP.io = got.io;
    if (d.info.status === "SUCCEEDED") HITS_KEPT = {id, d};
    return d.info.result;
  }).catch(no);
}
// The hits of one search, the preview of Search's block. d: as in stagePreview.
function hitsPreview(r, d, tools) {
  const box = h("div", {class: "io-preview io-hits newest-hits-body", id: "stage-newest"}, loading("Reading its hits…"));
  box.dataset.keep = `hits|${r.run_id}`;
  const fill = (dd) => {
    const res = dd.results;
    // The Camera chips also offer the shown hits' own cameras
    searchHitCams(res && res.items);
    if (res && res.confidential && tools && !tools.querySelector(".tag-conf")) tools.prepend(confTag());
    // Hits that no card can play (not data lake clips) get the server's warning, not empty cards
    const warn = res && (res.warnings || [])[0] ? note("warn", maskErr(sentence(res.warnings[0]))) : null;
    // No note names the conditions: the asked line says them
    const nohit = r.result.kind === "idle" ? noHitsParts(res) : null;
    const nohitBox = () => {
      const why = [nohit.text, ...((res && res.notes) || []).map((n) => mask(sentence(n)))].filter(Boolean).join(" ");
      return h("div", {class: "empty se-none"}, h("p", {class: "se-none-h"}, status("idle", "No hits", {lg: true})),
        why ? h("p", {class: "empty-text"}, prose(why)) : null, ...nohit.kids);
    };
    // Only nodes: replaceChildren writes a null as the text "null"
    box.replaceChildren(...(nohit
      ? [warn, nohitBox()]
      : res && res.grid === "hits" && playable(res).length
        ? [warn, hitGrid(res, {b: r.bucket, run: {dir: r.dir, id: r.run_id}, query: r.result.text})]
        : [warn || empty("Its result has no hits to show. Open its run for the details.")]).filter(Boolean));
  };
  if (d) fill(d);
  else {
    api("/api/run", {b: r.bucket, dir: r.dir, id: r.run_id}).then(fill)
      .catch((e) => box.replaceChildren(errorBlock("Could not read its hits.", e.message || String(e), nextFor(e.message, e.status))));
  }
  return box;
}

// Only what is missing and how to start: not the status row (Off, No runs yet)
function stageEmpty(s) {
  const lines = String(s.hint || "").split("\n").filter(Boolean);
  const cmds = lines.filter(isCmd);
  if (s.state === "off") {
    // Not "Off" next to "Not deployed": one sentence and the deploy
    const stack = stackOf(s);
    // the head says how to turn a gate on: here only the deploy
    return empty(stack ? `The ${stack} stack is not deployed. Deploy it with:` : gateOf(s) ? "Deploy it with:"
      : `${cap(String(s.summary || ""))}:`,
      hintLines(s.hint));
  }
  // The deploy first: the stage's own commands fail until the stack is there
  if (s.state === "unavailable") {
    return empty(s.deploy ? `${sentence(s.summary)} Deploy it first:` : sentence(s.summary),
      s.deploy ? copyCmd(s.deploy) : null,
      s.deploy && lines.length ? h("p", {class: "empty-text", text: "After the deploy:"}) : null,
      hintLines(s.hint), h("div", {class: "actions"}, link("#/checks", "Open checks", "btn")));
  }
  // Commands are in the panel: here only the hint's other lines
  if (cmds.length) {
    const say = lines.filter((l) => !isCmd(l));
    return say.length ? h("div", {class: "empty"}, say.map((l) => h("p", {class: "empty-text"}, prose(sentence(l))))) : null;
  }
  return empty(s.state === "idle" ? "Nothing has run here." : "Nothing here yet.", hintLines(s.hint));
}

// Also this session's launches that have no list row yet. The newest item must not hide how many billed GPUs run and
// which are past their limit.
function runningRows(s, launches) {
  const subOf = new Map((s.substeps || []).map((x) => [x.id, x.step]));
  const live = (x) => stateOf(x.status) === "running";
  const rows = [];
  // Recorded starts that do not parse (a cut run.json): its When says so
  const unread = (r) => [r.started, r.execution_started, r.instance_launched].some(Boolean)
    && ![r.started, r.execution_started, r.instance_launched].some(okTime);
  for (const r of (s.runs || []).filter(live)) {
    rows.push({status: r.status, overdue: r.overdue, limit_min: r.limit_min, href: runHref(r.bucket, r.dir, r.run_id), text: r.run_id,
      sub: r.step_label || subOf.get(r.substep) || (s.dirs.length > 1 ? stageWord(r.dir) : null), started: runStart(r),
      unread: unread(r),
      act: [logSlot({kind: "run", bucket: r.bucket, dir: r.dir, id: r.run_id, prefix: r.prefix, status: r.status, log_key: r.log_key,
        log_name: r.log_name, log_by_phase: r.log_by_phase, text: r.run_id}, {small: true}),
      // past its limit: the plan that stops it
      r.overdue && r.cancel_cmd ? smallCopy(copyButton(r.cancel_cmd, "Copy stop", `Copy the command that stops ${r.run_id} (runs cancel)`))
        : null]});
  }
  for (const j of (s.jobs || []).filter((x) => live(x) && !x.run)) {
    rows.push({status: j.status, href: `#/job/${enc(j.id)}`, text: j.name || j.id, sub: "Batch job", started: j.started || j.created,
      act: logSlot({kind: "job", id: j.id, status: j.status, has_log: j.has_log, text: j.name || j.id}, {small: true})});
  }
  for (const x of [...(s.loops || []), ...(s.folderless || [])].filter(live)) {
    rows.push({status: x.starting ? "STARTING" : x.status, href: `#/exec/${enc(x.arn)}`, text: x.name, sub: machineLabel(x.machine),
      started: x.started, act: h("a", {href: `#/exec/${enc(x.arn)}`, class: "btn small", "aria-label": `Open execution ${x.name}`},
        "Open execution")});
  }
  const known = new Set([...(s.runs || []).map((r) => r.run_id), ...(s.folderless || []).map((x) => x.name)]);
  const arns = new Set((s.folderless || []).map((x) => x.arn));
  const dirs = new Set(s.dirs.filter(([b]) => b === "gpu").map(([, d]) => d));
  const st = (CONFIG.launch && CONFIG.launch.stages) || {};
  for (const y of launches || []) {
    const dir = st[y.stage] && st[y.stage].runs_dir;
    if (y.dry_run || y.desktop || !dir || !dirs.has(dir) || (y.exit_code !== null && y.exit_code !== 0)) continue;
    if ((y.run_id && known.has(y.run_id)) || (y.execution_arn && arns.has(y.execution_arn))) continue;
    rows.push({status: "STARTING", href: y.run_id ? runHref("gpu", dir, y.run_id) : null, text: y.run_id || y.label,
      sub: subOf.get(y.stage) || y.label, started: y.started,
      act: h("button", {type: "button", class: "small", "aria-label": `Launch output of ${y.label}`,
        onclick: () => showOutput(y.label, y.lines.join("\n"), y.lines.length, y.exit_code === null)}, "Launch output")});
  }
  return rows.sort((a, b) => String(b.started || "").localeCompare(String(a.started || "")));
}
// The row's small shape, as Open log beside it
const smallCopy = (el) => { const b = el.querySelector("button") || el; b.classList.add("small"); return el; };
function runningSection(s, rows, selected) {
  if (!rows.length) return null;
  const [, t] = runTable(rows, [{t: "Status", shrink: true, cell: (x) => [statusPill(x.status), overdueLamp(x)]},
    {t: "Run", grow: true, cell: (x) => idCell(x.href, x.text, x.sub)},
    // An unread start is estimated, as in the Runs table
    runCol.when((x) => whenCell(x.started, null, soFar(x.started), x.unread ? "estimated from its log or run ID" : null,
      x.unread ? "running; start not readable" : null)),
    {t: "", act: true, cell: (x) => x.act}], null, {stack: true});
  return section("Running now", {id: "stage-running", count: rows.length, selected,
    ...(rows.some((x) => x.overdue) ? {info: limitAbout, infoLabel: "About Past its time limit"} : {})},
  t, capRows(t, rows.length, `stage|${s.id}|running`, "running", 10));
}

// Two or more Data places get a popover that adds the run folders. stageFolders falls back to runs/<dir>/ when the page
// could not be read.
const stageFolders = (s) => s.folders || s.dirs.map(([b, d]) => [b, d, runsDir(d)]);
function filesLink(s) {
  const data = s.data || [];
  if (!data.length) return null;
  const href = ([b, p]) => `#/browse/${enc(b)}/${enc(p)}`;
  if (data.length === 1) return h("a", {href: href(data[0]), class: "quiet-link", "aria-label": `Files in ${data[0][1]}`}, "Files");
  const xs = [...data, ...stageFolders(s).map(([b, , p]) => [b, p])];
  const btn = h("button", {type: "button", class: "quiet quiet-link", "aria-label": "Files: where this stage's data is"}, "Files");
  const pop = popover("Files", h("p", {class: "pop-title", text: "Where this stage's data is"}),
    h("ul", {class: "pop-links"}, xs.map((x) => h("li", {}, h("span", {class: "pop-where", text: bucketWord(x[0])}),
      monoLink(href(x), x[1])))));
  wirePopover(btn, pop);
  return [btn, pop];
}

// --- The Ingest station's drives (lib/recording.py ingest_rows) -----------------------------------------------------
// One row per drive, uploads and imports alike. The step columns follow the Overview's board.
function drivesSection(s) {
  const r = s.drive_rows || {drives: [], total: 0, older: []};
  const xs = needFirst(r.drives);
  if (!xs.length && !(r.older || []).length) {
    // Read-only: the upload command to copy. With --operate: the form below.
    const up = s.upload || {};
    return section("Drives", {id: "stage-drives", count: 0}, CONFIG.operate || !(up.video || []).length
      ? empty("No drives yet. Upload one from this computer (below), or import a public dataset on the Datasets page.")
      : empty("No drives yet. Upload a camera video from your terminal:", nextCmd(null, up.video[0]),
        h("p", {class: "empty-text"}, ["Or import a public dataset on the ", link("#/data", "Datasets"), " page."])));
  }
  const vehicleCell = (x) => (x.vehicle ? h("span", {title: x.platform ? `${x.vehicle} (${x.platform})` : x.vehicle, text: x.vehicle}) : dash());
  const rigCell = (x) => {
    const file = x.flow && x.flow.rig_file;
    return file ? h("button", {type: "button", class: "quiet", title: x.rig ? `Rig ${x.rig}` : null, "aria-label": `Open the rig.yaml of ${x.rig || x.name}`,
      onclick: () => openViewer("restricted", file, "text")}, "Open") : x.rig ? h("span", {text: x.rig}) : dash();
  };
  // The size goes under: the column stays narrow
  const facts_ = (x) => {
    const top = [x.cameras && x.cameras.length ? plural(x.cameras.length, "camera") : null, x.duration_s ? dur(x.duration_s) : null]
      .filter(Boolean).join(" · ");
    return top || x.bytes ? h("div", {class: "ds-name"}, h("span", {class: "nowrap", text: top || size(x.bytes)}),
      top && x.bytes ? h("span", {class: "cell-sub", text: size(x.bytes)}) : null) : null;
  };
  const when_ = (x) => (x.ingested ? h("span", {class: "nowrap", title: [when(x.ingested), x.recorded ? `recorded ${String(x.recorded).slice(0, 10)}` : null]
    .filter(Boolean).join(", "), text: shortUtc(x.ingested)}) : dash());
  // The reason on one line: the step columns say which step, and the title holds all
  const STATE_WORD = {caution: "Stopped", failed: "Failed", negative: "Did not pass"};
  const stateCell = (x) => {
    const r = x.state.reason ? maskErr(x.state.reason) : null;
    const pill = status(x.state.kind, STATE_WORD[x.state.kind] || String(x.state.word).split(":")[0]);
    pill.title = x.state.word;
    const at = ["failed", "negative"].includes(x.state.kind) ? x.state.at : null;
    return h("div", {class: "ds-name"}, h("span", {class: "ov-state-line"}, pill,
      at ? h("span", {class: "ov-ago", title: `${x.state.kind === "failed" ? "Failed" : "Checked"} ${when(at)}`, text: ago(at)}) : null),
    r ? h("span", {class: "ov-why ov-why-1", title: r, text: reasonWords(r) || r}) : x.state.by ? whyLine(x, false) : null);
  };
  // A column that is always empty goes
  const camp = xs.some((x) => x.campaign);
  const hasVeh = xs.some((x) => x.vehicle), hasRig = xs.some((x) => x.rig || (x.flow && x.flow.rig_file));
  const hasContent = xs.some((x) => (x.cameras || []).length || x.duration_s || x.bytes);
  // An import's scene, linked to the clips that its job wrote
  const how = (x) => (x.origin === "import" && x.scene ? h("a", {class: "cell-sub", title: "The scene's clips in the data lake",
    href: `#/browse/lake/${enc(`clips/source=${x.source}/drive_id=${x.name}/`)}`}, `scene ${x.scene}`) : null);
  // own: your uploads
  const src = (x) => x.source || "own";
  // The same step columns for every drive: a dash where its way in has no such step
  const COLS = [["Upload", (b) => b.id === "raw" || b.id === "imported"], ["Check", (b) => b.id === "extracted"],
    ["QC", (b) => b.id === "qc"], ["Blur", (b) => b.id === "blurred"], ["Clips", (b) => b.id === "clips"], ["Index", (b) => b.id === "index"]];
  const cols = COLS.filter(([, m]) => xs.some((x) => (x.steps || []).some(m)));
  const stepCells = (x) => cols.map(([, m]) => {
    const b = (x.steps || []).find(m);
    return h("td", {class: "ov-step narrow-hide"}, b ? stepMarkOf(x, b) : h("span", {class: "missing", title: "Not used for this drive", text: "—"}));
  });
  const dsCell = (x) => (src(x) === "own" ? h("span", {text: "own"}) : link(`#/data/${enc(src(x))}`, src(x)));
  const out = filterable(table([{t: "Drive"}, {t: "Dataset", shrink: true}, {t: "State", grow: true, cls: "wrap"},
    ...cols.map(([w]) => ({t: w, cls: "ov-step narrow-hide"})),
    {t: "Ingested", shrink: true}, hasVeh ? {t: "Vehicle", shrink: true, cls: "narrow-hide"} : null,
    hasRig ? {t: "Rig", shrink: true, cls: "narrow-hide"} : null,
    camp ? {t: "Campaign", cls: "narrow-hide"} : null, hasContent ? {t: "Content", shrink: true, cls: "narrow-hide"} : null].filter(Boolean),
  xs.map((x) => [h("div", {class: "ds-name"}, monoLink(`#/drive/${enc(x.name)}`, x.name),
    how(x)), dsCell(x),
  x.state ? stateCell(x) : dash(), ...stepCells(x),
  when_(x), ...(hasVeh ? [vehicleCell(x)] : []), ...(hasRig ? [rigCell(x)] : []),
  ...(camp ? [x.campaign || dash()] : []), ...(hasContent ? [facts_(x) || dash()] : [])])), xs.length, "Filter drives");
  const [f, t] = out;
  const pick = stepToggle(out, xs.map((x) => src(x)), "stage|ingest|dataset", "Show the drives of the dataset");
  // The head does not count drives by state: Output and each row say them
  const capped = r.total > xs.length;
  const rest = capped ? [`It holds the newest ${xs.length} of the ${r.total} drives; pai data status lists them all.`] : [];
  return section("Drives", {id: "stage-drives", count: capped ? `${xs.length} of ${r.total}` : r.total, tools: f,
    info: ["Every drive of the data lake's catalogue, failed and stopped first, then newest ingest first: your uploads and the scenes of public " +
      "datasets (pai data import). Dataset is the drive's source (own: your uploads). Ready: every step is done, from " +
      "its upload or import to the clip index. The step columns are the same for every drive: a dash is a step that the " +
      "drive's way in does not have (an import has its import and the clip index only, a camera video no recording " +
      "check, a drive that is not blurred no Blur). The jobs of the ingest queues say which step is on its way; a step " +
      "with no job on its way for 8 hours says Stopped. Select a stopped or failed step for why and how to go on. The " +
      "Overview shows each step with a lane per camera.", ...rest, ...(cols.length ? boardMarks() : [])]},
  // the dataset toggle above the table, as a Runs part's step toggle
  pick, t,
  (r.older || []).length ? note("", ["Without a drive record (copied into the data lake outside pai data upload): ",
    h("span", {class: "links"}, r.older.map((d) => monoLink(`#/drive/${enc(d)}`, d)))]) : null);
}

// The head's Outcome: the word, its numbers lighter inside. Words wrap only between parts (oc-part).
function outcomeWord(res) {
  const st = status(lookKind(res.kind), "", {lg: true});
  const word = String(mask(res.word)).split(" · "), more = res.text ? String(mask(res.text)).split(" · ") : [];
  const part = (t, i, cls) => [i ? " " : "", h("span", {class: cls, text: i ? `· ${t}` : t})];
  st.querySelector(".word").append(...[...word.map((t, i) => part(t, i, "oc-part")),
    ...more.map((t, i) => part(t, word.length + i, "oc-part head-outcome-text"))].flat());
  return st;
}

// --- The Latest box of a stage page (#stage-latest) ------------------------------------------------------------------
// The station's newest run, job or drive. Its title toggles the fold, which holds for the page's life (the page stores
// nothing).
let LB_OPEN = true;
function latestBox(s, e, lb, x) {
  const sub = x.sub || {};
  const word = e ? ({drive: "Latest drive", job: "Latest job"}[e.kind] || "Latest run") : sub.drive ? "Latest drive" : "Latest run";
  const body = h("div", {class: "lb-body", id: "stage-latest-body"});
  body.hidden = !LB_OPEN;
  const btn = h("button", {type: "button", class: "lb-toggle", "aria-expanded": String(LB_OPEN), "aria-controls": body.id},
    h("span", {class: "lb-chev", "aria-hidden": "true"}), h("span", {text: word}));
  btn.addEventListener("click", () => {
    LB_OPEN = !LB_OPEN;
    body.hidden = !LB_OPEN;
    btn.setAttribute("aria-expanded", String(LB_OPEN));
    if (LB_OPEN) fitIds(body);
  });
  // What the run was on, before its times
  const drv = !sub.drive && ((s.io || {}).input || []).find((r) => typeof r.drive === "string");
  // A job (QC): the drive of the object it read
  const job = !drv && e && e.kind === "job" ? (s.jobs || []).find((j) => j.id === e.id && j.input) : null;
  const jd = job && jobDrive(job);
  // A drive (Ingest): what tells it apart goes at the top, the rest into Details (driveFacts)
  const row = sub.drive ? ((s.drive_rows || {}).drives || []).find((d) => d.name === sub.drive) : null;
  const fact = (label, v) => (v ? h("span", {class: "head-time"}, h("span", {class: "label", text: label}), v) : null);
  const top = row ? [fact("Dataset", x.source ? mask(x.source) : row.source || "own"), row.ingested ? fact("Ingested", utcCell(row.ingested)) : null,
    row.recorded ? fact("Recorded", String(row.recorded).replace("T", " ").replace(/:\d\dZ$|Z$/, "")) : null,
    row.duration_s ? fact("Length", dur(row.duration_s)) : null,
    (row.cameras || []).length ? fact("Cameras", String(row.cameras.length)) : null].filter(Boolean) : [];
  // lb.lines: the times line first (null without times), then the reason lines
  const [times, ...why] = lb.lines;
  const meta = [drv ? h("span", {class: "head-time lb-drive"}, h("span", {class: "label", text: "Drive"}),
    monoLink(`#/drive/${enc(drv.drive)}`, drv.drive)) : null,
    jd ? h("span", {class: "head-time lb-drive"}, h("span", {class: "label", text: "Drive"}),
      monoLink(`#/drive/${enc(jd)}`, jd)) : null,
    times || null, top.length ? h("div", {class: "head-line head-times"}, ...top) : null]
    .filter(Boolean);
  // The lineage graph is read when Details opens. A drive (Curation) takes its newest caption run's graph.
  const capRun = sub.id ? null : ((((s.io || {}).output || []).find((r) => r.k === "Captions" && r.run)) || {}).run;
  const gsub = sub.id && sub.dir && sub.b ? sub : capRun && capRun.id && capRun.dir && capRun.b ? capRun : null;
  const graph = gsub ? h("div", {class: "lb-graph"}) : null;
  let read = false;
  // Details goes when it has nothing to say, also when the lineage reads as none
  const io = graph || x.block || lb.why ? h("details", {class: "disclosure lb-io", "data-key": `lb-io|${s.id}`, ontoggle: (ev) => {
    if (!ev.target.open) return;
    fitIds(ev.target);
    if (!graph || read) return;
    read = true;
    graph.replaceChildren(loading("Reading its lineage…"));
    // focus goes to the box's title, never to the page's body
    const gone = () => {
      graph.replaceChildren();
      if (x.block || lb.why) return;
      if (io.contains(document.activeElement)) btn.focus();
      io.hidden = true;
    };
    api("/api/lineage", {b: gsub.b, dir: gsub.dir, id: gsub.id}).then((l) => {
      if (!l || !((l.up || []).length || (l.down || []).length || (l.sources || []).length)) { gone(); return; }
      graph.replaceChildren(watchFit(h("div", {class: "lineage-flow"}, lineageGraph(l, `lb|${gsub.id}`,
        {self: gsub === sub ? word : "Newest caption run"}))));
      fitIds(graph);
    }).catch(gone);
  }}, h("summary", {}, h("span", {class: "record-title", text: "Details"})),
  // the recorded reason in full
  lb.why ? kv([["Reason", h("span", {class: "lb-why", text: lb.why})]], "lb-kv") : null,
  graph, x.block) : null;
  body.append(...[x.preview, io].filter(Boolean));
  const facts = lb.facts && lb.facts.length ? lb.facts : [x.line];
  const acts = lb.actions.length ? h("div", {class: "lb-acts", role: "group", "aria-label": `${word} actions`}, ...lb.actions) : null;
  // A line of its own: beside the title its words wrap in a narrow column
  const outcome = lb.outcome ? h("div", {class: "lb-outcome"}, lb.outcome) : null;
  // With no drive or times line, the actions end the head's row
  return h("section", {class: "section latest-box", id: "stage-latest", "aria-labelledby": "stage-latest-h"},
    h("div", {class: "lb-head"}, h("h2", {class: "lb-title", id: "stage-latest-h"}, btn),
      h("div", {class: "lb-facts"}, ...facts.filter(Boolean), x.tools || null), meta.length ? null : acts),
    outcome,
    meta.length ? h("div", {class: "lb-sub"}, h("div", {class: "lb-meta"}, ...meta), acts) : null,
    why.some(Boolean) ? h("div", {class: "lb-lines"}, ...why.filter(Boolean)) : null, body);
}

// [the lamp that leads or null, the Latest lamp]. A waiting, output or counting word gets its own lamp, and Latest is
// the item's status. A succeeded run whose result failed or needs a look reads so, as in Runs: a ✓ beside a gate's
// warning hides it.
function headLamps(s, e, res) {
  const pill = stepPill(s, true);
  const lead = s.kind === "decide" && s.word ? pill : null;
  const output = s.output ? lampGroup("Output", pill) : s.word_of && s.word ? lampGroup(s.word_of, pill) : null;
  const bad = res && FOUND.includes(res.kind) && stateOf(e.status) === "ok";
  return [lead || output, bad ? runLamp(e.status, res, true, true) : lead || output ? statusPill(e.status, true) : pill];
}
async function viewStep(id, pre) {
  // #/step/<id>/running selects Running now. Any other pre is the search's example clip.
  const showRunning = pre === "running";
  if (showRunning) pre = undefined;
  const [s, ls] = await Promise.all([api("/api/step", {id}), api("/api/launches").catch(() => null)]);
  // Mark this UI's searches first, so nothing moves when the form's read lands
  if (s.search && ls) for (const y of (ls.launches || []).filter(searchOurs)) searchMine().add(y.run_id);
  if (s.state === "error" && credErr(s.summary)) recheckHealth();
  const c = s.counts || {};
  const kind = kindOf(s.state);
  const live = isLive(s);
  const decide = s.kind === "decide";
  // The Flywheel's gates and approvals (a mining review stays on the Flywheel page)
  const waits = decide && s.waiting ? await loadFlywheel().then((d) => (d.waiting || []).filter((w) => w.kind !== "review"), () => []) : [];
  const context = live ? null : s.state === "off" && gateOf(s) ? ["To turn it on, set ", settingCode(gateOf(s)), " in pai.toml, then deploy."]
    : kind === "inactive" || (decide && s.state === "unknown") ? reasonText(s) : "";
  const lake = lakeSide(s);
  const region = lake ? CONFIG.src_region : CONFIG.region;
  // Gate and plan notes go to the panel. Only what could not be read and errors stay here.
  const notes = [...(s.missing || []).map((m) => note("warn", prose(sentence(m)))),
    s.state === "error" ? errorBlock("Could not read this stage.", sentence(s.summary), nextFor(s.summary, 502), true) : null];
  const nothing = !c.runs && !(s.jobs || []).length && !c.jobs && !c.drives && !(s.loops || []).length && !s.brief && !(s.folderless || []).length
    && !(s.batches || []).length;
  // The head names the Latest only on a live stage or one with an output word. Never on Ingest: its box shows a drive,
  // which the newest job or import run may not have made. The jobs and the import runs have their own tables.
  const e = (live || s.output) && s.id !== "ingest" ? s.latest : null;
  const lines = [];
  const actions = [];
  // the Latest box drops the times line and Open log when Running now has them
  let latestTimesLine = null, latestLog = null, latestLogFirst = false, latestWhy = "";
  let latestOutcome = null;
  let headStatus = stepPill(s, true);
  // The graph's age, not a bare Ready over an old graph
  if (s.id === "lineage" && s.state === "ok" && s.brief && s.brief.ts) {
    headStatus = status("ok", `Built ${ago(s.brief.ts)}`, {lg: true});
  }
  if (e) {
    const it = latestItem(s);
    const res = e.kind === "run" && e.result;
    const lead = decide && !!s.word;
    // the lamp that leads is a Stage fact
    const [, latestLamp] = headLamps(s, e, res);
    // One link to it in the head (Open run): here the ID is text with Copy
    headStatus = [lampGroup("Latest", latestLamp), h("span", {class: "head-item"}, it.label ? h("span", {class: "lamp-label", text: it.label}) : null,
      h("span", {class: "latest-copy"}, h("span", {class: "id latest-id", text: it.text}), copyButton(it.text, "Copy", `Copy ${it.text}`))),
    // A search's text goes: its Latest search names its query
    latestOutcome = res ? lampGroup("Outcome", outcomeWord(besideLamp(e.status, s.search ? {...res, text: ""} : res)))
      : null];
    const [start, end, took] = latestTimes(s);
    lines.push(latestTimesLine = timesLine(start, end, took));
    // The reason goes to the lamp's tooltip and the box's Details. A stop needs no action: only a recorded reason.
    const bad = ["failed", "caution"].includes(stateOf(e.status));
    const resBad = !lead && !!res && FOUND.includes(res.kind);
    const lx = latestOf(s, e);
    if (bad || (e.reason && stateOf(e.status) === "stopped")) {
      // Details says it too: a phone has no hover
      latestWhy = e.reason ? maskErr(e.reason) : noReason(lx);
      whyOn(latestLamp, latestWhy);
    }
    // One primary action: the log when the item failed (it says why), else the item. None on Search (its form leads)
    // or on Compare and decide while rows wait.
    const logFirst = canLog(lx) && (bad || resBad);
    latestLogFirst = logFirst;
    // The one waiting gate is the Latest run: the link says Open gate
    const w0 = waits.length === 1 && waits[0].kind === "decide" && waits[0].gate ? waits[0] : null;
    const oneGate = !!w0 && runHref("gpu", "flywheel-gate", String(w0.gate).split("/")[1]) === latestHref(e);
    const strong = !s.search && (!waits.length || oneGate);
    if (canLog(lx)) actions.push(latestLog = logSlot(lx, {primary: strong && logFirst}));
    const open = link(latestHref(e), oneGate ? "Open gate" : OPEN_LABEL[e.kind] || "Open run",
      logFirst || !strong ? "btn" : "btn primary");
    // its name in the title: the Latest box shows a run's ID only there
    open.title = it.label ? `${it.label} ${it.text}` : it.text;
    actions.push(open);
  }
  // No Running now when its only row is the Latest: it would show twice
  const running = runningRows(s, ls && ls.launches);
  const onlyLatest = running.length === 1 && !!e && running[0].href === latestHref(e);
  const inRunning = !onlyLatest && !!e && running.some((x) => x.href === latestHref(e));
  // The Latest box takes the head's lamps, times, reason and actions
  const boxed = !s.search && s.id !== "lineage" && (!!e || !!(s.io && s.io.subject));
  const lb = {facts: null, lines: [], actions: [], why: latestWhy};
  if (boxed && e) {
    // A run's ID goes (Open run's title names it). A drive keeps its name.
    const step = latestItem(s).label;
    lb.facts = [headStatus].flat().filter((x) => x !== latestOutcome).map((x) => (e.kind === "drive"
      || !(x && x.classList && x.classList.contains("head-item")) ? x : step ? h("span", {class: "lb-step", text: step}) : null))
      .filter(Boolean);
    lb.outcome = latestOutcome;
    // the box's title says Latest: its lamp needs no label
    const lab = lb.facts[0] && lb.facts[0].querySelector && lb.facts[0].querySelector(":scope > .lamp-label");
    if (lab) lab.remove();
    // so a run past its limit does not read as a calm Running
    const late = (s.runs || []).find((r) => r.overdue && runHref(r.bucket, r.dir, r.run_id) === latestHref(e));
    if (late) lb.facts.splice(1, 0, overdueLamp(late));
    lb.lines = lines.splice(0, lines.length);
    lb.actions = actions.splice(0, actions.length);
    if (inRunning) {
      // keep its place: latestBox takes the first line as the times line
      lb.lines = lb.lines.map((x) => (x === latestTimesLine ? null : x));
      lb.actions = lb.actions.filter((a) => a !== latestLog);
    }
  }
  // Search: the block names the same search, so the head has no lamp. Its reason and Open log go to the block.
  let seHead = null;
  if (searchShowsLatest(s, e)) {
    seHead = {lines: lines.filter((x) => x !== latestTimesLine), log: latestLogFirst ? latestLog : null, why: latestWhy};
    headStatus = null;
    lines.splice(0, lines.length);
    actions.splice(0, actions.length);
  }
  // The station's word is a Stage fact and the box has its own lamp: no head lamp
  const wordFact = s.output ? "Output" : decide && s.word ? "Decisions" : null;
  if (boxed || (!e && (wordFact || s.word_of))) headStatus = null;
  // The drives of a failed check, unless the Latest drive box names the one drive already
  const {xs: checked, verb} = checkDrives(s);
  const driveLink = (d) => monoLink(`#/drive/${enc(d)}`, d);
  const boxDrive = boxed && ((s.io || {}).subject || {}).drive;
  if (checked.length && !(checked.length === 1 && boxDrive === checked[0])) {
    lines.push(h("p", {class: "head-line"}, checked.length === 1
      ? ["The recording check of ", driveLink(checked[0]), ` ${verb}.`]
      : [`The recording check of ${checked.length} drives ${verb}: `,
        ...checked.flatMap((d, i) => [i ? ", " : null, driveLink(d)]), "."]));
  }
  // With Runs on the page, a job is a step under a run, so Batch jobs is closed near the end
  const runsShown = s.dirs.length > 0 && !!(c.runs || (s.folderless || []).length || (s.limits || []).length);
  // ...but open when it holds the failed Latest: the answer is not left at the end
  const latestJobFailed = !!s.latest && s.latest.kind === "job" && stateOf(s.latest_status) === "failed";
  const jobsClosed = runsShown && s.queues.length > 0 && (s.jobs || []).length > 0 && !latestJobFailed;
  // Nothing live and no word: no counts (the lamp says Off, No runs yet)
  const stageCounts = live || wordFact || running.length ? stageCountRows(s, wordFact, running, {onlyLatest, jobsClosed}) : [];
  // Read-only, the form holds commands to copy. pre: Find similar's example clip.
  const form = s.upload ? uploadSection(s.upload) : s.search ? searchSection(s.search, pre, showHits) : s.lineage ? lineageSection(s.lineage) : null;
  if (form) form.id = "stage-form";
  const launch = launchStageOf(s);
  // Read-only, the form is right under the head: no button repeats its name
  const ro = !CONFIG.operate;
  const runningSec = onlyLatest ? null : runningSection(s, running, showRunning);
  // (Search has no head button: its controls lead the page)
  const formLabel = ro ? null : s.upload ? "Upload a drive" : s.lineage ? "Build the graph" : null;
  const toForm = () => {
    const box = $("stage-form");
    if (box && box.tagName === "DETAILS") box.open = true;   // the closed upload form (Ingest)
    jumpTo("stage-form");
    const f = $("stage-form") && $("stage-form").querySelector("input:not(:disabled), select:not(:disabled), textarea:not(:disabled)");
    if (f) f.focus({preventScroll: true});
  };
  // With 2 or more launchable steps the button opens Steps: the head must not pick the first silently
  const launchers = (s.substeps || []).filter((x) => CONFIG.launch && CONFIG.launch.stages[x.id]);
  const one = launchers.length === 1 ? launchers[0] : null;
  // The pages that a station works with, before the launch
  for (const [text, href] of s.links || []) actions.push(link(href, text, "btn"));
  actions.push(launch && launchers.length > 1 ? h("button", {type: "button", "aria-controls": "stage-steps",
    onclick: () => jumpTo("stage-steps")}, ro ? "Build command" : "Launch a step")
    : launch ? h("a", {href: `#/launch/${enc(one ? one.id : launch)}`, class: "btn", title: ro ? ROLAUNCH : null},
    // named when the page has a second one (Improve loops)
    ro ? (Array.isArray(s.loops) ? `Build command: ${one ? one.step : s.title}` : "Build command") : one ? `Launch ${one.step}` : "Launch a run")
    : formLabel ? h("button", {type: "button", onclick: toForm}, formLabel) : null);
  // How to turn a stopped stage on. This view does not deploy.
  const setup = kind === "inactive" && nothing && s.state !== "error" && !s.upload && !s.search
    ? section("Set up this stage", {id: "stage-setup"}, stageEmpty(s)) : null;
  // Nothing ran yet: what the station is for (s.first). Its one action is the head's.
  const ranAny = ((s.counts || {}).runs || 0) + (s.folderless || []).length > 0;
  const first = !setup && !ranAny && (s.first || []).length
    ? h("div", {class: "stage-first"}, s.first.map((t) => h("p", {}, prose(t)))) : null;
  // The counts, About this stage and the commands are in the panel
  const parts = [crumbs(["Overview", "#/"], [s.title]),
    pageHeader(s.title, {explain: `stage:${s.id}`, status: headStatus, context, lines, label: "Stage actions", actions}), ...notes,
    first, waits.length ? section("Waiting for you", {id: "stage-waiting", count: waits.length},
      h("div", {class: "attn fw-attn"}, waits.map(waitRow))) : null, setup, runningSec];
  // The Input and output block follows the head so its place never moves. On Search it follows the form, its input.
  IO_STEP = s;
  // A search answered on this page is newer than the listing's (ULIDs sort by time)
  const mine = s.search ? searchAnswered() : null;
  const newer = !!mine && mine > ((s.io && s.io.subject && s.io.subject.id) || "");
  const kept = newer && HITS_KEPT && HITS_KEPT.id === mine ? searchBlock(mine, HITS_KEPT.d) : null;
  if (kept) IO_STEP.io = kept.io;
  const io = kept ? kept.blk : boxed ? latestBox(s, e, lb, stageIo(s, null, null, {split: true, e}))
    : stageIo(s, null, null, seHead ? {seHead} : undefined);
  if (s.search) parts.push(form, io);
  else parts.push(io);
  if (s.id === "qc") parts.push(qcSection());
  if (s.id === "lineage") parts.push(lineageLookup());
  if (s.upload) parts.push(drivesSection(s), form);
  else if (!s.search) parts.push(form);
  if (newer && !kept) showHits(mine);
  // Nothing ran yet: how to start, in the place of its output. Not under what waits for you: those commands decide
  // nothing.
  if (nothing && s.state !== "error" && !s.upload && !s.search && !setup && !waits.length) parts.push(stageEmpty(s));
  // The server's cap on folders: a note above the table
  const limits = (s.limits || []).map((m) => note("warn", prose(sentence(m))));
  // Runs and executions without a folder in one table, so the head's Latest is always in it
  const execs = s.folderless || [];
  if (runsShown) {
    // One Runs part, or one per server group
    const groups = (s.groups || []).map((g) => ({id: `stage-runs-${g.id}`, title: g.title, empty: g.empty, key: `runs|${g.id}`,
      runs: s.runs.filter((r) => r.group === g.id), execs: execs.filter((x) => x.group === g.id), n: (s.group_counts || {})[g.id] || 0,
      onPage: !!g.result_on_page, lead: g.lead}));
    // A result that is not on the home line (SFT: metres, not a verdict) goes in words under the heading
    const resultFirst = (g) => {
      const r = g.onPage ? g.runs.find((x) => x.result && x.result.said) : null;
      if (!r) return null;
      const at = [r.started, r.execution_started, r.time].find(okTime);
      return h("p", {class: "group-result"}, h("strong", {text: r === g.runs[0] ? "Latest run" : "Latest run with a result"}), " (",
        h("a", {href: runHref(r.bucket, r.dir, r.run_id), title: r.run_id}, at ? `${shortUtc(at)} UTC` : r.run_id), "): ",
        mask(r.result.said));
    };
    const one = {id: "stage-runs", title: "Runs", key: "runs", runs: s.runs, execs, n: (c.runs || 0) + execs.length};
    (groups.length ? groups : [one]).forEach((g, i) => {
      // Search: the conditions in words, and Your search under this UI's run IDs
      const [f, t, steps] = runsTable(g.runs, s.substeps, {execs: g.execs, jobs: s.jobs, stepKey: `stage|${s.id}|${g.key}`,
        ...(s.search ? {mine: searchMine(), conds: (r) => searchWords(r.result, true)} : {})});
      const shown = g.runs.length + g.execs.length;
      // A part's lead line (the benches: why they show no driving)
      const lead = g.lead ? h("p", {class: "group-result", text: g.lead}) : null;
      parts.push(section(g.title, {id: g.id, count: g.n, tools: g.n ? f : null}, i ? null : limits, lead,
      g.n ? [resultFirst(g), steps, t, capRows(t, shown, `stage|${s.id}|${g.key}`, "runs", 10, null, g.n)]
        // an empty part says where its commands are
        : groups.length ? h("p", {class: "empty-text"}, toCommands(/Steps and commands/.test(g.empty || "") ? g.empty
          : `${g.empty || "No run here yet."} Its commands are under Steps and commands.`))
          : null));
    });
  }
  if (CONFIG.operate && s.id === "reconstruction") parts.push(desktopOpenSection(s));
  // Shown before the first loop too. N+ when the page has only the newest loops.
  if (Array.isArray(s.loops)) {
    parts.push(section("Improve loops", {id: "stage-loops", count: `${s.loops.length}${s.loops_more ? "+" : ""}`,
      tools: CONFIG.launch ? h("a", {href: "#/launch/improve", class: "btn small", title: CONFIG.operate ? null : ROLAUNCH},
        CONFIG.operate ? "Launch an improve loop" : "Build command: improve loop") : null},
    // On a phone each loop is a block of lines (stack), so its child runs stay in sight
    s.loops.length ? runTable(s.loops, [runCol.status(),
      {t: "Execution", cell: (x) => [idLink(`#/exec/${enc(x.arn)}`, x.name),
        x.verdict ? h("span", {class: "cell-sub narrow-only"}, loopVerdict(x.verdict)) : null]},
      runCol.when((x) => whenCell(x.started, x.stopped, execTook(x))),
      {t: "Verdict", shrink: true, cls: "narrow-hide", cell: (x) => loopVerdict(x.verdict)},
      // each child by its step, linked to its run ID
      {t: "Child runs", grow: true, cls: "wrap", cell: (x) => h("div", {class: "links"}, x.children.map((ch) =>
        monoLink(runHref("gpu", ch.dir, ch.run_id), ch.step || ch.dir)))}], null, {stack: true})[1]
      : h("p", {class: "empty-text", text: "No improve loop has run yet."})));
  }
  if (s.batches && s.batches.length) {
    // The summary command is in the panel, not the row: a narrow cell must not wrap the execution name.
    // bin/pipeline-run.sh summary refuses while the execution runs.
    const summary = (x) => (x.pending ? status("idle", stateOf(x.status) === "running" ? "Summary after it ends" : "No summary yet")
      : x.result ? h("td", {class: "result-cell"}, resultLine(x.result)) : dash());
    const pendingCmds = s.batches.filter((x) => x.pending && x.command);
    parts.push(section("Transfer batches", {id: "stage-batches", count: s.batches.length, info: `Transfer batches of ${cli("pipeline run")} (the ` +
      `pai-auto-transfer Map). ${cli("pipeline summary")} writes the summary of the execution's pipeline record after the ` +
      "batch ends: its Result counts the samples by the quality gate's verdict. A batch's status is its execution's, and its " +
      "clips are the child runs of its input in the Runs table."},
    runTable(s.batches, [runCol.status(), runCol.id("Batch", (x) => (x.pending ? `#/exec/${enc(x.execution_arn)}`
      : runHref("gpu", x.dir, x.run_id)), (x) => x.run_id), runCol.when((x) => whenCell(x.time)),
    {t: "Result", cls: "result-col", cell: summary}])[1],
    pendingCmds.length ? h("p", {class: "note after-table", text: `The ${pendingCmds.length === 1 ? "command that writes its summary is"
      : "commands that write their summaries are"} in Commands, in the panel.`}) : null));
  }
  if (s.evaluations && s.evaluations.length) {
    // The Input of Runs links the same parents: keep this closed
    parts.push(h("details", {class: "disclosure", id: "stage-evals", "data-key": "stage-evals"},
      h("summary", {}, h("span", {class: "record-title", text: "Trained-weight evaluations"}),
        h("span", {class: "count", text: String(s.evaluations.length)})),
      h("p", {class: "note", text: "AlpaSim runs that drove with an AlpaGym run's weights."}),
      runTable(s.evaluations, [runCol.status(), runCol.id("AlpaGym run (weights)", (e) => runHref("gpu", "alpagym", e.alpagym),
        (e) => e.alpagym), runCol.id("AlpaSim run", (e) => runHref("gpu", "alpasim", e.alpasim), (e) => e.alpasim),
      runCol.when((e) => whenCell(e.time)), {t: "Loop verdict", shrink: true, cell: (e) => loopVerdict(e.verdict)}], null,
    {stack: true})[1]));
  }
  // The Batch jobs fact counts the failed jobs, not the part's head
  if (s.queues.length && (s.jobs || []).length) {
    // one drive's jobs together
    const byDrive = s.jobs.some(jobDrive);
    const [f, t] = jobsTable(s.jobs, NO_REASON.job, {byDrive});
    const n = (c.jobs || 0) + (c.job_runs || 0);
    // what the list holds goes in the ⓘ (a line over the table is noise)
    const say = `The jobs of the stage's queues of the last 7 days, ${byDrive ? "by drive, newest drive first, each drive's jobs " +
      "in the order they ran" : "newest first"}.${c.job_runs ? ` ${c.job_runs} of them wrote a run, listed in Runs.` : ""}`;
    const cap = capRows(t, s.jobs.length, `stage|${s.id}|jobs`, "jobs", 10);
    // IDs were measured at width 0 while closed: measure again when it opens
    parts.push(jobsClosed ? h("details", {class: "disclosure", id: "stage-jobs", "data-key": "stage-jobs",
      ontoggle: (ev) => { if (ev.target.open) fitIds(ev.target); }},
    h("summary", {}, h("span", {class: "record-title", text: "Batch jobs"}), h("span", {class: "count", text: String(n)})),
    h("div", {class: "disclosure-bar"}, infoButton("About batch jobs", say), f), t, cap)
      : section("Batch jobs", {id: "stage-jobs", count: n, tools: f, info: say}, t, cap));
  }
  // The panel's Commands skip the lines that Set up this stage shows
  parts.push(stepsSection(s));
  render(...parts.filter(Boolean));
  stageDetail(s, setup ? [...(s.state === "unavailable" && s.deploy ? [s.deploy] : []),
    ...String(s.hint || "").split("\n").filter(isCmd)] : [], stageCounts);
  // Wait while the user types in the stage form or has its Browse list open: a redraw keeps the text but loses the
  // cursor and closes the list
  const typing = () => {
    const a = document.activeElement, pop = openPopover(), form = $("stage-form");
    return (!!pop && !!form && form.contains(pop)) || (!!a && /^(INPUT|SELECT|TEXTAREA)$/.test(a.tagName) && !!a.closest("#stage-form"));
  };
  if (s.state === "running" || running.length || (s.batches || []).some((x) => stateOf(x.status) === "running")) again(30000, typing);
}

// --- Open on the desktop (Reconstruction station, --operate) ---------------------------------------------------------
// Open a desktop app on a NuRec run's scene, the same core as desktop open. Only while the desktop's SSM agent is
// connected. A click runs the plan, then a confirmation, then the app. The launch output stays masked in the server's
// memory. Stop following leaves the app running.
const OPEN_APPS = [["alpasim-drive", "Drive in AlpaSim"], ["nurec-view", "Open in NuRec viewer"]];
// scene: run ID → its picked scene (desktop open --experiment)
const OPEN = {launch: null, plan: null, label: "", scene: {}};   // kept across redraws: the followed launch and the plan
function desktopOpenSection(s) {
  const runs = (s.runs || []).filter((r) => r.bucket === "gpu" && r.dir === "nurec" && stateOf(r.status) === "ok").slice(0, 10);
  const state = h("div", {class: "cmds"}, loading("Checking the workbench…"));
  const msg = h("div", {class: "msg", "aria-live": "polite", tabindex: -1});
  const plan = h("div", {class: "cmds"});
  const logBox = h("div", {});
  const rows = h("div", {});
  const btns = [];
  // The next click on the run opens the scene picked here
  const scenePick = (p) => {
    if (!p.scenes || p.scenes.length < 2) return [];
    const sel = h("select", {id: "open-scene"}, h("option", {value: "", text: "the run's default scene (last.usdz)"}),
      p.scenes.map((n) => h("option", {value: n, text: n})));
    sel.value = OPEN.scene[p.run] || "";
    sel.onchange = () => { OPEN.scene[p.run] = sel.value; };
    return [h("label", {class: "field", for: "open-scene"}, `Scene of ${p.run} (click its button again to plan with it)`, sel)];
  };
  const showPlan = () => {
    const p = OPEN.plan;
    plan.replaceChildren(...(p ? [...scenePick(p), h("p", {class: "cmd-say", text: `The same from a terminal (${p.run}; its plan, you start it):`}),
      copyCmd(p.command), h("p", {class: "cmd-say", text: "Or in a terminal on the workbench (the DCV session):"}), copyCmd(p.gui),
      h("ul", {class: "plain"}, p.notes.map((n) => h("li", {text: mask(n)})))] : []));
  };
  const showLog = () => {
    if (!OPEN.launch) return;
    const pre = h("pre", {class: "log", text: "(no output yet)"});
    const head = h("p", {class: "cmd-say"});
    const stop = h("button", {type: "button", class: "quiet"}, "Stop following");
    stop.onclick = async () => { stop.disabled = true; await post("/api/launch/stop", {id: OPEN.launch}).catch(() => null); };
    logBox.replaceChildren(h("h3", {text: `Log: ${OPEN.label}`}), head, h("div", {class: "actions"}, stop), pre);
    const tick = async () => {
      if (!document.body.contains(pre)) return;   // the view changed or redrew (the new box takes over)
      const x = await launchOf(OPEN.launch).catch(() => null);
      if (!x) { head.replaceChildren(note("warn", "This launch's output is gone (the UI keeps the last 50).")); stop.remove(); return; }
      pre.textContent = mask(x.lines.join("\n")) || "(no output yet)";
      const ended = x.exit_code !== null;
      head.replaceChildren(ended ? status(x.exit_code === 0 ? "ok" : x.exit_code === 130 ? "idle" : "failed",
        x.exit_code === 130 ? "Stopped following: the app keeps running on the workbench" : `Ended, exit ${x.exit_code}`)
        : status("running", "Following the app's log (masked; it stays in this UI's memory)"));
      if (ended) { stop.remove(); return; }
      setTimeout(tick, 2000);
    };
    tick();
  };
  async function openNow(app, run, label) {
    msg.replaceChildren();
    for (const b of btns) b.disabled = true;
    // the server refuses a scene that the run does not have
    const pick = OPEN.scene[run] ? {experiment: OPEN.scene[run]} : {};
    try {
      const d = await post("/api/desktop/open", {app, run, dry_run: true, ...pick});
      OPEN.plan = d.plan;
      showPlan();
      msg.replaceChildren(status("running", "Checking on the workbench: pai-gui check over SSH (the DCV session's display, the app, the scene)"));
      const x = await launchEnd(d.launch.id);
      if (!x || x.exit_code !== 0) {
        const lines = (x && x.lines) || [];
        const why = lines.filter((l) => /^(display: none|tools: |pai-gui: |ERROR: |FAIL)/.test(l)).slice(-3).join(" ");
        const fix = lines.some((l) => l.startsWith("display: none")) ? d.plan.fix_session
          : lines.some((l) => /^tools: \d+ file|differs? from this checkout/.test(l)) ? d.plan.fix_refresh : null;
        msg.replaceChildren(errorBlock("The plan did not pass. Nothing was started.", why || `Exit ${x ? x.exit_code : "unknown"}`),
          ...(fix ? [h("p", {class: "cmd-say", text: "Fix it in your own terminal, then click again:"}), ...fix.map(copyCmd)] : []));
        return;
      }
      msg.replaceChildren(status("ok", "Plan passed."));
      const p = d.plan;
      if (!(await confirmDialog(`${label}: ${run}?`, [["Runs", code(p.command)], ["On the workbench", code(p.gui)],
        ...p.notes.map((n) => ["Resolved", mask(n)]), ["Idle stop", p.idle],
        ["Then", "Open the DCV tab and click the app's window for keyboard focus."]], "Open on workbench", "primary"))) {
        msg.replaceChildren();
        return;
      }
      const st = await post("/api/desktop/open", {app, run, dry_run: false, ...pick});
      Object.assign(OPEN, {launch: st.launch.id, label: `${label}, ${run}`});
      msg.replaceChildren(note("", ["Started. Open the DCV tab (", code(p.connect), " in your own terminal) and click the window for keyboard focus."]),
        copyCmd(p.connect), h("p", {class: "cmd-say", text: "Follow it again later:"}), copyCmd(p.logs));
      showLog();
    } catch (e) {
      msg.replaceChildren(errorBlock("Could not open it on the workbench.", e.message || String(e)));
    } finally { for (const b of btns) b.disabled = false; }
  }
  (async () => {
    let v;
    try { v = await api("/api/desktop/online"); } catch (e) {
      state.replaceChildren(errorBlock("Could not check the workbench.", e.message || String(e)));
      return;
    }
    if (!v.online) {
      // No table: rows with no button repeat the Runs IDs
      state.replaceChildren(note("warn", [mask(v.reason), ". Fix it in your own terminal:"]), ...v.fix.map(copyCmd));
      rows.replaceChildren(...(runs.length ? [h("p", {class: "empty-text", text: `${plural(runs.length, "succeeded NuRec run")} ` +
        `${runs.length === 1 ? "has" : "have"} a scene to open once the workbench is online.`})] : []));
      return;
    }
    state.replaceChildren(note("", [status("ok", "Workbench online"), " ", code(v.instance), ". ", mask(v.session), "."]));
    rows.replaceChildren(runs.length ? runTable(runs, [runCol.status(), runCol.id("NuRec run", (x) => runHref("gpu", "nurec", x.run_id), (x) => x.run_id),
      {t: "Open on the workbench", grow: true, cell: (x) => h("div", {class: "actions"}, OPEN_APPS.map(([app, label]) => {
        const b = h("button", {type: "button", class: "small"}, label);
        b.onclick = () => openNow(app, x.run_id, label);
        btns.push(b);
        return b;
      }))}])[1] : h("p", {class: "empty-text", text: "No succeeded NuRec run has a scene to open yet."}));
  })();
  showPlan();
  showLog();
  return section("Open on the workbench", {id: "stage-desktop-open", info: "AlpaSim driving and the NuRec viewer on the GPU workbench's " +
    `screen, as ${cli("desktop open")} does: the scene (the run's last.usdz, or the one picked after its first plan), the map, the start and the ` +
    "ego box are resolved first, then a plan runs pai-gui check over SSH, and Open starts the app detached and follows its log here. " +
    "Watch and drive it in the DCV tab."}, state, rows, msg, plan, logBox);
}

// Lineage's brief is in the data lake
const lakeSide = (s) => s.group === "lake" || s.kind === "lineage" || (s.dirs.length > 0 && s.dirs.every(([b]) => b === "lake"));
// Only the prefix is a monospace link: "lake" must not look like part of the path
const dirLink = ([b, d], mixed) => h("span", {}, b === "lake" ? "Data lake " : mixed ? "Artifacts bucket " : "",
  monoLink(`#/dir/${b}/${enc(d)}`, runsDir(d)));

// The server's "Steps and commands" reads Commands and opens that panel group
const toCommands = (text) => String(text).split(/(Steps and commands)/).map((x, i) => (i % 2
  ? h("button", {type: "button", class: "quiet inline-link", onclick: () => jumpTo("stage-cmds")}, "Commands") : x));
// One row per substep (stages.py). Their command lines are in the panel (stageCmdItems).
function stepsSection(s) {
  const subs = s.substeps || [];
  if (!subs.length) return null;
  const mixed = new Set(subs.map((x) => x.dir[0])).size > 1;
  const all = (s.runs || []).length === (s.counts || {}).runs;   // a table cut at the row cap counts "N+"
  const runsOf = (x) => (s.runs || []).filter((r) => r.substep === x.id);
  // Executions without a run folder count, as in the head and Runs
  const execsOf = (x) => (x.machine ? (s.folderless || []).filter((e) => e.machine === x.machine).length : 0);
  const n = (x) => `${runsOf(x).length + execsOf(x)}${all ? "" : "+"}`;
  const runsText = (x) => `${n(x)} ${n(x) === "1" ? "run" : "runs"}${execsOf(x) ? ` (${execsOf(x)} without a run folder)` : ""}`;
  const launchable = (x) => CONFIG.launch && CONFIG.launch.stages[x.id];
  const sfnOf = (x) => {
    if (!x.machine) return null;
    const box = h("span", {class: "step-sfn"}, " · ");
    box.append(sfnPick(s, x.machine, "Show graph", () => box.remove()));
    return box;
  };
  // One step and no run: the head's button is its action
  const ranAll = ((s.counts || {}).runs || 0) + (s.folderless || []).length > 0;
  const headHas = subs.length === 1 && !ranAll;
  const stepRow = (x) => {
    const r = runsOf(x)[0];
    return h("li", {class: "sc-row"},
      h("div", {class: "sc-step"}, h("span", {class: "step-name"}, x.step, x.about ? infoButton(`About ${x.step}`, x.about) : null),
        h("span", {class: "cell-sub"}, `${runsText(x)} · `, dirLink(x.dir, mixed), sfnOf(x))),
      // A step without a run has no cell: its "0 runs" says it
      r ? h("div", {class: "sc-newest"}, h("span", {class: "sc-label", text: "Newest run"}),
        h("span", {class: "step-newest"}, runLamp(r.status, r.result), idLink(runHref(r.bucket, r.dir, r.run_id), r.run_id))) : null,
      h("div", {class: "sc-act"}, launchable(x) && !headHas ? h("a", {href: `#/launch/${enc(x.id)}`, class: "btn small",
        title: CONFIG.operate ? null : ROLAUNCH, "aria-label": CONFIG.operate ? `Launch ${x.step}` : `Build command: ${x.step}`},
      CONFIG.operate ? "Launch" : "Build command") : null));
  };
  // Wide plates only: each cell names itself on a narrow one
  const head = h("div", {class: "sc-row sc-head", "aria-hidden": "true"},
    ["Step", subs.some((x) => runsOf(x).length) ? "Newest run" : "", ""].map((t) => h("span", {text: t})));
  const info = "Each step writes this stage's runs, or another folder that it lists; each run's step is under its ID in Runs. " +
    "Show graph shows its state machine in the panel. Each step's command lines are in Commands, in the panel.";
  const body = [head, h("ul", {class: "sc-list", "aria-label": "Steps"}, subs.map(stepRow))];
  // Closed once the station ran (Runs say what ran). Open before, as how to start.
  const ran = ((s.counts || {}).runs || 0) + (s.folderless || []).length > 0;
  if (!ran) return section("Steps", {id: "stage-steps", cls: "stage-cmds no-cmd", info, infoLabel: "About steps"}, ...body);
  return h("details", {class: "disclosure stage-cmds no-cmd", id: "stage-steps", "data-key": "stage-steps",
    ontoggle: (ev) => { if (ev.target.open) fitIds(ev.target); }},
  h("summary", {title: "Each step with its newest run and Launch"}, h("span", {class: "record-title", text: "Steps"}),
    h("span", {class: "count", text: String(subs.length)})),
  h("div", {class: "disclosure-bar"}, infoButton("About steps", info)), ...body);
}
// Each step's lines under its name, then Ingest's reads
function stageCmdItems(s) {
  const {first, steps, other} = stageCommands(s);
  const own = (s.substeps || []).flatMap((x) => (steps.get(x.id) || []).map((l, i) => [i ? null : x.step, l]));
  return [...first, ...own, ...other, ...((s.upload && s.upload.reads) || [])];
}

// The count says "passed", so "Did not pass: 2 of 3 criteria passed" is not read as 2 that fell short
const LOOP_VERDICT = {PASS: ["ok", "Pass"], FAIL: ["negative", "Did not pass"], PENDING: ["idle", "Pending"]};
function loopVerdict(v) {
  if (!v) return dash();
  const [k, w] = LOOP_VERDICT[v.overall] || ["idle", "Not yet"];
  const [d, id] = String(v.run || "").split("/");
  const of = v.criteria === 1 ? "criterion" : "criteria";
  const pill = status(k, v.criteria ? `${w}: ${v.passed} of ${v.criteria} ${of} passed` : w);
  return d && id ? h("a", {href: runHref("gpu", d, id), class: "plain", title: "Open the verdict run"}, pill) : pill;
}
// counts (stageCounts) lead the facts. The Batch jobs count heads its row, over the queues.
function stageDetail(s, shown, counts) {
  const said = (counts || []).filter(([k, v]) => k && v).map(([k, v]) => [k, h("span", {class: "stage-counts"}, v)]);
  const jobsSaid = (said.find(([k]) => k === "Batch jobs") || [])[1] || null;
  // The queues are in the data lake's region
  const qs = [...new Set((s.queues || []).map(([q]) => q))];
  const qWord = (q) => `${cap(listJoin((s.queues || []).filter(([x]) => x === q).map(([, k]) => KIND_WORD[k || q] || k || q)))} jobs ` +
    `on the ${q} queue`;
  const qrg = encodeURIComponent(CONFIG.src_region || "");
  const queues = qs.length || jobsSaid ? h("div", {class: "links"}, jobsSaid, qs.map((q) => h("span", {text: qWord(q)})),
    qs.length ? h("a", {href: consoleOf(qrg, `batch/home?region=${qrg}#queues`), target: "_blank", rel: "noopener noreferrer",
      title: "Open the job queues in the AWS Batch console"}, "Job queues", extMark()) : null) : null;
  const gates = (s.notes || []).map((n) => h("div", {}, prose(sentence(n))));
  // The server's PIN_WAITS: one line per set of stages
  const byText = new Map(), byStages = new Map();
  for (const w of s.waits || []) byText.set(w.text, [...(byText.get(w.text) || []), w.stage]);
  for (const [t, sts] of byText) { const k = sts.join(" "); byStages.set(k, [...(byStages.get(k) || []), t]); }
  const waits = [...byStages].map(([k, ts]) => { const sts = k.split(" ");
    return h("div", {}, sts.flatMap((st, i) => [i ? (i === sts.length - 1 ? " and " : ", ") : null, code(cli(`launch ${st}`))]), ": ",
      ts.flatMap((t, i) => [i ? " " : null, prose(maskErr(sentence(t)))])); });
  const machines = s.machines || [];
  // A row names its bucket only when the folders span both. With one, the Where row says it.
  const where = [...new Set([...s.dirs, ...(s.data || [])].map(([b]) => b))];
  const mixed = where.length > 1;
  const place = (b) => `${bucketWord(b)} `;
  const browse = (b, p) => h("span", {}, mixed ? place(b) : "", monoLink(`#/browse/${b}/${enc(p)}`, p));
  const sfn = machines.length ? dgroup("Step Functions", {cls: "stage-sfn", info: [sfnAbout, "The stage's latest execution lights it, " +
    "else the newest of the chosen state machine. Without PhysicalAiAutoOrchestration ([stages.orchestration] enabled = true) the stage's runs start " +
    "on EC2 directly."]}, sfnSlot(machines, null, `Step Functions graph for ${s.title}`, s)) : null;
  const files = filesLink(s);
  const dataSay = (s.data || []).length ? h("div", {class: "links"}, s.data.map(([b, p]) => browse(b, p))) : null;
  // No fact, no Stage facts group (About this stage docks over the next)
  renderDetail(
    factsPanel("Stage facts", [...said.filter(([k]) => k !== "Batch jobs"), ["Batch jobs", queues],
      // A stage without folders (Lineage) is in its side's region
      ["Where", ((b) => (b ? bucketFact(b) || `${bucketWord(b)}, ${b === "gpu" ? CONFIG.region : CONFIG.src_region}` : null))(
        where.length === 1 ? where[0] : !where.length ? (lakeSide(s) ? "lake" : "gpu") : null)],
      [h("span", {class: "dt-files"}, "Data", files ? [" ", files] : null), dataSay],
      // The row can wrap after the place word, but a folder and its Files stay together
      ["Folders", s.dirs.length ? h("div", {class: "links"}, stageFolders(s).map(([b, d, p]) => h("span", {class: "folder-links"},
        mixed ? place(b) : "", h("span", {class: "nowrap"}, monoLink(`#/dir/${b}/${enc(d)}`, p),
          " ", h("a", {href: `#/browse/${b}/${enc(p)}`, class: "quiet-link", "aria-label": `Files in ${p}`}, "Files")))))
        : null],
      ["Notes", gates.length ? gates : null],
      ["Waits on", waits.length ? waits : null]]),
    s.brief ? dgroup("Lineage brief", {tools: s.brief_key ? h("button", {type: "button", class: "small",
      onclick: () => openViewer("lake", s.brief_key, "text")}, "Read brief") : null},
    facts([["Nodes", String(s.brief.nodes ?? "?")], ["Edges", String(s.brief.edges ?? "?")], ["Runs", String(s.brief.runs ?? "?")],
      ["Built", s.brief.ts ? [whenEl(s.brief.ts), " ", h("span", {class: "missing", text: ago(s.brief.ts)})] : null]])) : null,
    s.flywheel && s.flywheel.length ? dgroup("Flywheel", {info: ["The components of your Flywheel Spec that this stage " +
      "uses, each with the registry state of its deployed version. A version that is not approved waits on the Flywheel page.",
    s.flywheel.some((c) => c.artefact) ? ARTEFACT_SAY : null]},
    facts(componentRows(s.flywheel))) : null,
    sfn,
    // track log without RUN logs every run
    s.tracking ? trackingGroup(s.tracking, s.tracking, null) : null,
    // Not the lines that the page shows already (shown)
    commandsGroup(stageCmdItems(s), {id: "stage-cmds", skip: shown}));
}

// The stage's commands in task order: [say, cmd] each, a null say continues the line before. first: a deploy that the
// stage's commands need. A stage with a form takes its lines from the form: the hint repeats them.
function stageCommands(s) {
  const subs = (s.substeps || []).filter((x) => x.cmd);
  const hint = s.upload || s.search || s.lineage ? [] : String(s.hint || "").split("\n").filter(isCmd);
  // A hint line replaces a step's command only when it carries every option: a bare hint would drop a required one
  const base = (l) => l.split(" --")[0];
  const stepOf = (l) => subs.find((x) => base(l) === base(x.cmd));
  const opts = (c) => c.match(/ --[a-z0-9-]+/g) || [];
  const first = s.state === "unavailable" && s.deploy ? [["Deploy the stack first: the stage's commands need it", s.deploy]] : [];
  const steps = new Map(subs.map((x) => {
    const ls = hint.filter((l) => stepOf(l) === x && opts(x.cmd).every((o) => `${l} `.includes(`${o} `)));
    return [x.id, ls.length ? ls : x.cmd.split("\n")];   // a step's own lines: one per version (Alpamayo 2 Super)
  }));
  const OTHER_SAY = {"pipeline run": "Transfer over many clips, such as a search's top hits", "pipeline improve": "An improve loop"};
  const out = hint.filter((l) => !stepOf(l)).map((l) => [OTHER_SAY[l.split(" ").slice(1, 3).join(" ")] || null, l]);
  const u = s.upload, q = s.search;
  if (u) {
    out.push(...(u.video || []).map((c, i) => [i ? null : "Upload a camera video (.mp4, .mov or .m4v)", c]),
      ...(u.recording || []).map((c, i) => [i ? null : "Upload an MCAP or ROS bag recording with its rig file, or on a vehicle " +
        "with a mount in the catalogue", c]),
      ...(u.catalog || []).map((c, i) => [i ? null : "Import the catalogue's records: sources, vehicles, rigs, calibrations and mounts", c]),
      ...(u.find || []).map((c, i) => [i ? null : "Erase a drive's data, or restore it", c]));
  }
  if (q) {
    out.push(["A text query", q.text], ["Clips like an indexed clip", q.example], ["Build the clip index", q.embed_cmd],
      ["Tag the clips (the filters match tags)", q.tags_cmd],
      ...(q.runtime ? [] : (q.runtime_steps || []).map((c, i) => [i ? null : "Deploy the search runtime: fill the model cache, then deploy it", c])));
  }
  if (s.lineage) out.push(["Build the lineage graph (a billed runner, at most 2 h)", cli("lineage build")]);
  out.push(...(s.batches || []).filter((x) => x.pending && x.command).map((x) => [`Write the summary of batch ${x.run_id}` +
    `${stateOf(x.status) === "running" ? " (after it ends)" : ""}`, x.command]));
  if (s.tracking) out.push(["Log the runs to the MLflow App", s.tracking.track], ["Open the MLflow UI (prints a sign-in URL)", s.tracking.ui]);
  return {first, steps, other: out.filter(([, c]) => c)};
}

export {loadStrip, stripSkeleton, wireStripToggle, pendingLine, updated, stripAgain, setUpdating, setRefreshing, STATIONS, paintStations,
  renderStrip, lineInfo, connNext, connFacts, viewHome, viewStep};

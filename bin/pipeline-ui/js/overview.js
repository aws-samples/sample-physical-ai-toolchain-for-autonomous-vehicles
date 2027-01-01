// The Overview's Drives board and ingest queues (js/pipeline.js viewHome), from /api/overview (lib/recording.py
// ingest_rows and queue_counts). A state is a mark and a word, never colour alone.
import {h, enc, plural, status, mark, dur, size, when, local, ago, cap, maskErr, settingCode, link} from "./dom.js";
import {api} from "./api.js";
import {indexCamName} from "./cams.js";
import {section, note, empty, table, monoLink, idLink, fitIds, openViewer, loading, capRows, errorBlock, nextFor, copyCmd,
  jumpTo, watchFit, clampBox, fixSection, popover, wirePopover} from "./parts.js";

// failed: a job that did not complete. negative: a check that ran and said no (a FAIL verdict, a QC quarantine)
const OV_MARK = {done: "ok", failed: "failed", negative: "negative", running: "running", waiting: "running", open: "inactive"};
const OV_SAY = {done: "done", failed: "failed", negative: "did not pass", running: "running", waiting: "waiting for capacity",
  open: "not reached yet"};
const OV_STATES = [["running", "Ingesting"], ["caution", "Stopped"], ["failed", "Failed"], ["negative", "Did not pass"],
  ["ok", "Ready"]];
// The states of a step or a drive that stop it with a reason and a fix
const STOPS = ["failed", "negative"];
const stops = (k) => STOPS.includes(k);
const QUEUE_WORD = {ingest: "Ingest", anonymise: "Anonymise", caption: "Captions", recording: "Recordings",
  "dataset-import": "Dataset import"};
const KIND_WORD = {probe: "probe", qc: "QC", split: "split", recording: "recording check", ncore: "NCore",
  "ncore-export": "NCore export", anonymise: "EgoBlur", caption: "captions", "dataset-import": "import"};

// A replaced drive's squares are grey (is-past): its failure is history
function stepSquares(x) {
  return h("span", {class: `ov-squares${x.state && x.state.by ? " is-past" : ""}`}, (x.steps || []).map((st) => {
    const n = st.of ? ` (${st.done} of ${st.of} cameras)` : "";
    const say = `${st.word}: ${OV_SAY[st.state] || st.state}${n}`;
    return h("span", {class: `ov-sq is-${st.state}`, title: say}, mark(OV_MARK[st.state] || "unknown"),
      h("span", {class: "sr-only", text: `${say}.`}));
  }));
}

// A failed or not passed drive says how long ago its step ended, so an old failure does not read as new. done: add how
// many of its steps are done
const stateMark = (x, done) => {
  if (!x.state) return null;
  const at = stops(x.state.kind) ? x.state.at : null;
  const st = x.steps || [], n = st.filter((b) => b.state === "done").length;
  const say = done && st.length ? (n === st.length ? `all ${st.length} steps done` : `${n} of ${st.length} steps done`) : null;
  return h("span", {class: "ov-state-line"}, status(x.state.kind, x.state.word),
    say ? h("span", {class: "ov-ago", text: say}) : null,
    at ? h("span", {class: "ov-ago", title: `${x.state.kind === "failed" ? "Failed" : "Checked"} ${when(at)}, ${local(at)}`,
      text: ago(at)}) : null);
};
// The mark is the step's own state, and the drive's state carries the caution. A replaced drive's marks open nothing
const STOP_SAY = "No job for this step started within 8 hours of the ingest.";
const AGAIN_SAY = "To run its steps again, upload the drive again under a new drive ID: the same ID with the same files " +
  "writes nothing, and a new upload runs every step again.";
function stepMarkOf(x, b) {
  const k = x.state && x.state.kind, past = !!(x.state && x.state.by);
  const st = x.steps || [];
  const key = past ? null : st.find((y) => y.state === "failed") || st.find((y) => y.state === "negative")
    || (k === "caution" ? st.find((y) => y.state !== "done") : null);
  const n = b.of ? ` (${b.done} of ${b.of} cameras)` : "";
  const say = `${b.word}: ${OV_SAY[b.state] || b.state}${n}`;
  const m = mark(OV_MARK[b.state] || "unknown");
  if (b !== key) return h("span", {class: `ov-hit${past ? " is-past" : ""}`, title: say}, m, h("span", {class: "sr-only", text: say}));
  {
    const btn = h("button", {type: "button", class: "quiet ov-hit ov-step-btn", title: `${say}. Select for why and how to go on`,
      "aria-label": `${say}. Why and how to go on`}, m);
    const why = x.state.reason ? maskErr(x.state.reason) : k === "caution" ? STOP_SAY : null;
    const steps = fixSteps(x).map((f) => f.say).filter(Boolean);
    const pop = popover(`${b.word}: why and how to go on`, h("p", {class: "pop-title", text: say}),
      why ? h("p", {text: reasonWords(why) || why}) : null,
      steps.length ? h("ol", {class: "pop-steps"}, steps.map((t) => h("li", {}, t))) : h("p", {text: AGAIN_SAY}),
      x.name ? h("p", {}, h("a", {href: `#/drive/${enc(x.name)}`, text: "Open the drive: its commands to copy"})) : null);
    wirePopover(btn, pop);
    return [btn, pop];
  }
}

const howWord = (x) => [x.source, x.origin === "import" ? "imported" : x.origin === "upload" ? "uploaded" : null,
  x.scene ? `scene ${x.scene}` : null].filter(Boolean).join(" · ");
const recordedWord = (x) => (x.recorded ? String(x.recorded).replace("T", " ").replace(/:\d\dZ$|Z$/, "") : null);

// The restricted bucket's raw/…/rig.yaml is readable: it holds no payload
function rigPart(x) {
  if (!x.rig) return null;
  const file = x.flow && x.flow.rig_file;
  return file ? h("button", {type: "button", class: "quiet ov-rig", title: "Open the drive's rig.yaml",
    onclick: () => openViewer("restricted", file, "text")}, x.rig) : x.rig;
}

// label: the column word that a stacked board shows before the mark (app.css). join: a step of the whole drive after
// its cameras (Index, NCore)
function stepCell(b, cam, drive, rows, label, join = false) {
  const td = h("td", {class: join ? "ov-step ov-join" : "ov-step", "data-label": label});
  if (rows > 1) td.rowSpan = rows;
  if (!b) { td.append(h("span", {class: "missing", text: "—"})); return td; }
  const say = `${b.word}${cam ? ` of ${indexCamName(cam)}` : ""}: ${OV_SAY[b.state] || b.state}`;
  const kids = [mark(OV_MARK[b.state] || "unknown"), h("span", {class: "sr-only", text: say})];
  const href = b.job ? `#/job/${enc(b.job.id)}` : stops(b.state) && drive ? `#/drive/${enc(drive)}` : null;
  td.append(href ? h("a", {class: "ov-hit plain", href, title: `${say}. Open ${b.job ? "its job" : "the drive"}.`}, kids)
    : h("span", {class: "ov-hit", title: say}, kids));
  return td;
}
const boardLegend = () => h("p", {class: "ov-legend"}, [["done", "Done"], ["running", "Running or waiting"],
  ["failed", "Failed"], ["negative", "Did not pass"], ["open", "Not reached yet"]].map(([k, w]) => status(OV_MARK[k], w)),
  h("span", {class: "status"}, h("span", {class: "missing", "aria-hidden": "true", text: "—"}),
    h("span", {class: "word", text: "Not used for this drive"})));
const MARK_SAY = [["done", "Done", "The step finished."], ["running", "Running or waiting", "Its job runs, or waits for capacity."],
  ["failed", "Failed", "Its job did not complete. Select the mark for why and how to go on."],
  ["negative", "Did not pass", "Its check ran and said no (the recording check, QC, an NCore check). Select the mark for " +
    "why and how to go on."],
  ["open", "Not reached yet", "An earlier step has not finished."]];
const boardMarks = () => [h("p", {class: "pop-title", text: "What the marks mean"}),
  h("div", {class: "legend-rows"}, MARK_SAY.flatMap(([k, w, t]) => [status(OV_MARK[k], w), h("span", {text: t})]),
    h("span", {class: "status"}, h("span", {class: "missing", "aria-hidden": "true", text: "—"}), h("span", {class: "word", text: "Not used"})),
    h("span", {text: "The drive's way in has no such step (an import, a camera video without a recording check), or " +
      "NCore that was not asked for: pai data ncore converts a passed recording, pai data import --ncore an imported scene."}))];
// fitIds cuts a drive ID's middle only when it does not fit: its tail tells drives of one day apart. state: false for a
// replaced drive's board (no State column, and content width so the marks stay packed). here: the drive page's own
// board. said: the reason that Home's drives row already gives, so a drive stopped for it shows only its state
function boardTable(xs, {state = true, here = false, said = null} = {}) {
  const flows = xs.map((x) => x.flow || {head: [], lanes: [], join: null, branch: []});
  const blur = flows.some((f) => (f.lanes || []).some((ln) => ln.steps.some((b) => b.id === "blurred")));
  const check = flows.some((f) => (f.head || []).some((b) => b.id === "extracted"));
  const cols = ["Drive", ...(state ? ["State"] : []), "Upload", ...(check ? ["Check"] : []), "Camera", "QC", ...(blur ? ["Blur"] : []),
    "Clips", "Index", "NCore"];
  const head = h("thead", {}, h("tr", {}, cols.map((c) => h("th", {scope: "col",
    class: c === "State" ? "grow" : c !== "Drive" && c !== "Camera" ? "ov-step" : null, text: c,
    title: c === "NCore" ? "On request: pai data ncore converts a passed recording, pai data import --ncore an imported scene" : null}))));
  const bodies = xs.map((x, i) => {
    const f = flows[i], lanes = (f.lanes || []).length ? f.lanes : [{camera: null, steps: []}];
    const d = state && !here ? x.name : null;
    const n = lanes.length, step = (ln, id) => ln.steps.find((b) => b.id === id);
    const meta = [howWord(x), x.duration_s ? dur(x.duration_s) : null].filter(Boolean).join(" · ");
    const title = [x.rig ? `Rig: ${x.rig}` : null, recordedWord(x) ? `Recorded ${recordedWord(x)}` : null,
      x.ingested ? `Ingested ${when(x.ingested)}` : null, x.bytes ? size(x.bytes) : null].filter(Boolean).join(" · ");
    const span = (el) => { if (n > 1) el.rowSpan = n; return el; };
    const nc = (f.branch || [])[0];
    const rows = lanes.map((ln, j) => h("tr", {}, j === 0 ? [
      span(h("td", {class: "ov-drive-cell", title}, d ? idLink(`#/drive/${enc(d)}`, d) : h("span", {class: "id", text: x.name}),
        h("span", {class: "cell-sub", text: meta}))),
      state ? span(h("td", {class: "grow wrap ov-state"}, stateMark(x), said && x.state && x.state.reason === said ? null
        : whyLine(x, !here))) : null,
      stepCell((f.head || [])[0], null, d, n, "Upload"),
      ...(check ? [stepCell((f.head || []).find((b) => b.id === "extracted"), null, d, n, "Check")] : [])] : null,
    // as the clip cards name it, with its NCore ID in the title
    h("td", {class: "ov-cam", title: ln.camera || ""}, ln.camera ? indexCamName(ln.camera) : f.more ? `and ${f.more} more` : "—"),
    stepCell(step(ln, "qc"), ln.camera, d, 1, "QC"), ...(blur ? [stepCell(step(ln, "blurred"), ln.camera, d, 1, "Blur")] : []),
    stepCell(step(ln, "clips"), ln.camera, d, 1, "Clips"),
    j === 0 ? [stepCell(f.join, null, d, n, "Index", true), stepCell(nc, null, d, n, "NCore", true)] : null));
    return h("tbody", {"data-kind": (x.state && x.state.kind) || "unknown"}, rows);
  });
  // the board stacks only when its columns do not fit
  return watchFit(h("div", {class: "table-wrap ov-wrap", "data-stack": "over"},
    h("table", {class: state ? "fill ov-table" : "ov-table"}, head, bodies)));
}

// A state with no drive has no chip unless it is pressed, so that it can be released. The choice stays across the 30 s
// redraws
let OV_FILTER = "all";
function stateFilter(xs, board) {
  const count = (k) => (k === "all" ? xs.length : xs.filter((x) => x.state && x.state.kind === k).length);
  const nothing = note("", "");
  nothing.hidden = true;
  const btn = (k, word) => h("button", {type: "button", class: "quiet", "data-kind": k, "aria-pressed": String(OV_FILTER === k),
    onclick: () => pick(k)}, k === "all" ? null : mark(k), h("span", {text: word}), h("span", {class: "ov-n", text: String(count(k))}));
  const group = h("span", {class: "view-toggle ov-filter", role: "group", "aria-label": "Show the drives that are"},
    btn("all", "All"), OV_STATES.map(([k, word]) => btn(k, word)));
  function pick(k) {
    OV_FILTER = k;
    for (const b of group.querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(b.dataset.kind === k));
      b.hidden = b.dataset.kind !== "all" && b.dataset.kind !== k && !count(b.dataset.kind);
    }
    for (const g of board.querySelectorAll("tbody")) g.hidden = k !== "all" && g.dataset.kind !== k;
    fitIds(board);   // names in drives that were hidden were measured at width 0
    const word = (OV_STATES.find(([kk]) => kk === k) || [])[1];
    nothing.hidden = k === "all" || count(k) > 0;
    nothing.replaceChildren(word ? `No drive is ${word.toLowerCase()}.` : "");
  }
  pick(OV_FILTER);
  return [group, nothing];
}

// The ingest queues in one line (the last 7 days' jobs by state)
function queueSection(qs) {
  const on = qs.filter((q) => !q.off), off = qs.filter((q) => q.off);
  const sum = (k) => on.reduce((t, q) => t + (q[k] || 0), 0);
  const failedBy = on.filter((q) => q.failed).map((q) => `${QUEUE_WORD[q.queue] || q.queue} ${q.failed}`);
  const busy = sum("waiting") + sum("running");
  // no job in the window: one sentence, not a row of zeros
  const line = !busy && !sum("succeeded") && !sum("failed") ? "No ingest job in the last 7 days."
    : [`${sum("succeeded")} succeeded`, sum("failed") ? `${sum("failed")} failed (${failedBy.join(", ")})` : null,
      busy ? `${sum("waiting")} waiting, ${sum("running")} running` : "none waiting or running"].filter(Boolean).join(" · ");
  const n = (v, k) => (v ? status(k, String(v)) : h("span", {class: "ov-zero", text: "0"}));
  const used = on.filter((q) => q.waiting || q.running || q.succeeded || q.failed);
  // How to turn an off queue on goes into the ⓘ (an explanation on its own line is noise)
  const turnOn = off.length ? h("p", {}, `To turn ${off.length > 1 ? "one" : "it"} on, set it in pai.toml, then deploy: `,
    off.flatMap((q, i) => [i ? ", " : null, h("span", {class: "nowrap"}, settingCode(q.off))]), ".") : null;
  return section("Ingest queues", {id: "ov-queues", info: [h("p", {}, "The Batch jobs of the ingest queues created in the " +
    "last 7 days, by state. Waiting: submitted, pending or waiting for capacity. A queue whose stack or gate is off says so."), turnOn]},
  h("p", {class: "ov-queues-line", text: on.length ? line : "No ingest queue is on."}),
  used.length ? h("details", {class: "disclosure", "data-key": "ov-queues"}, h("summary", {text: "By queue"}),
    table([{t: "Queue"}, {t: "Jobs", grow: true, cls: "wrap"}, {t: "Waiting", num: true}, {t: "Running", num: true},
      {t: "Succeeded", num: true}, {t: "Failed", num: true}],
    used.map((q) => [QUEUE_WORD[q.queue] || q.queue, q.kinds.map((k) => KIND_WORD[k] || k).join(", "),
      n(q.waiting, "running"), n(q.running, "running"), n(q.succeeded, "ok"), n(q.failed, "failed")]), {stack: "over"})) : null,
  // One sentence however many are off, so the line stays short on a phone
  off.length ? h("p", {class: "empty-text"}, `Off: ${off.map((q) => QUEUE_WORD[q.queue] || q.queue).join(", ")}.`) : null);
}

// What needs a look comes first, then ready, newest ingest first in each
const OV_ORDER = ["failed", "negative", "caution", "running"];
const ovRank = (x) => { const i = OV_ORDER.indexOf(x.state && x.state.kind); return i < 0 ? OV_ORDER.length : i; };
const needFirst = (xs) => [...(xs || [])].sort((a, b) => ovRank(a) - ovRank(b));
// [pattern, what went wrong, the kind of its fix (fixSteps)]
const REASON_WORDS = [
  [/AccessDenied/i, "Could not read the upload: the job's role has no read access to raw/.", "access"],
  [/Essential container in task exited|exit code [1-9]/i, "The job's container exited with an error.", "log"],
  [/Host EC2.*terminated|Spot|capacity/i, "The job's instance was reclaimed or had no capacity.", "upload"]];
const reasonOf = (r) => REASON_WORDS.find(([re]) => re.test(r)) || null;
const reasonWords = (r) => (reasonOf(r) || [])[1] || null;
// An unknown reason shows its masked text in 3 lines, never a pointer in its place: the reason often says what to do.
// fix: false on the drive page itself (no link)
const whyLine = (x, fix = true) => {
  const by = x.state && x.state.by;
  if (by) {
    const was = x.state.was || {};
    const title = [was.word, was.at ? when(was.at) : null, was.reason ? maskErr(was.reason) : null].filter(Boolean).join(" · ");
    return h("span", {class: "ov-why", title}, `${was.word || "Failed"}${was.at ? ` ${ago(was.at)}` : ""}; the same files are Ready in `,
      monoLink(`#/drive/${enc(by.name)}`, by.name), ".");
  }
  const r = x.state && x.state.reason;
  // a stopped drive without a recorded reason: no job for its next step started
  if (!r) return x.state && x.state.kind === "caution" ? [h("span", {class: "ov-why", text: STOP_SAY}),
    fix && x.name ? h("a", {class: "ov-fix", href: `#/drive/${enc(x.name)}`, text: "How to go on"}) : null] : null;
  const raw = maskErr(r), say = reasonWords(raw);
  let why = say ? h("span", {class: "ov-why", title: `${say} (${raw})`, text: say}) : null;
  if (!why) {
    why = clampBox(raw, {name: "the reason"});
    why.classList.add("ov-why-box");
    Object.assign(why.firstElementChild, {title: raw});
    why.firstElementChild.classList.add("ov-why");
  }
  // How to fix only with fix words: the drive's name is already its link
  return [why, fix && x.name && say ? h("a", {class: "ov-fix", href: `#/drive/${enc(x.name)}`, text: "How to fix"}) : null];
};

// Failed before did not pass, in the order of the drive's state (recording.py _drive_state). In a lane, the one with a
// reason wins
function failedStep(f) {
  const lanes = f.lanes || [];
  const find = (kind) => {
    const bad = (b) => !!b && b.state === kind;
    const head = (f.head || []).find(bad);
    if (head) return {box: head, cam: null};
    for (const {id} of (lanes[0] || {steps: []}).steps) {
      const hit = lanes.map((ln) => ({box: ln.steps.find((b) => b.id === id), cam: ln.camera})).filter((x) => bad(x.box));
      if (hit.length) return hit.find((x) => x.box.reason) || hit[0];
    }
    return bad(f.join) ? {box: f.join, cam: null} : null;
  };
  return find("failed") || find("negative");
}
// Null unless the drive failed, did not pass or was replaced
function driveFix(x) {
  const st = x && x.state && (stops(x.state.kind) || x.state.by) && x.flow ? failedStep(x.flow) : null;
  if (!st) return null;
  const raw = st.box.reason ? maskErr(st.box.reason) : null;
  return {st, raw, known: raw ? reasonOf(raw) : null};
}
// Fix commands are plans and reads only. o.cmds: the server's lines, in the data lake's region (/api/drive fix_cmds).
// o.run: a link to the failed check's run folder
const REUPLOAD = "upload the drive again under a new drive ID. The same ID with the same files writes nothing; a new " +
  "upload runs every step again. When a new drive of the same files is Ready, this drive shows as Replaced.";
function againSteps(x, fc) {
  const up = (fc.upload || {})[x.kind === "recording" ? "recording" : "video"];
  return [{say: cap(REUPLOAD), cmds: up ? [["Upload the drive again under a new ID", up]] : []},
    {say: "Follow the new drive until it is Ready.", cmds: fc.follow ? [["Follow the new drive", fc.follow]] : []}];
}
// An imported scene runs again with its import (pai data import), so it has no steps here
function stopSteps(x, fc) {
  if (x.origin === "import") return [];
  const r = x.state.reason ? maskErr(x.state.reason) : "";
  // the setting that the reason names (recording.py: "set [stages.recordings] enabled = true in pai.toml")
  const setting = (r.match(/\bset (.+?) in pai\.toml/) || [])[1];
  const then = " in pai.toml, check the change with the deploy plan, then deploy the data lake and ingest stacks.";
  const gate = /pai\.toml/.test(r) ? {say: setting ? ["Set ", settingCode(setting), then] : `Set the setting that the reason names${then}`, cmds: [fc.diff ? ["Review the data lake and ingest stacks' change", fc.diff] : null,
    fc.deploy ? ["Deploy the data lake and ingest stacks", fc.deploy] : null].filter(Boolean)} : null;
  return [gate, ...againSteps(x, fc)].filter(Boolean);
}
function fixSteps(x, o) {
  if (x && x.state && x.state.kind === "caution" && !x.state.by) return stopSteps(x, (o && o.cmds) || {});
  const f = x && x.state && x.state.by ? null : driveFix(x);
  if (!f) return [];
  const {st, known} = f, job = st.box.job, fc = (o && o.cmds) || {};
  const reupload = REUPLOAD;
  const [upload, follow] = againSteps(x, fc);
  const kind = known ? known[2] : null;
  if (kind === "access") {
    // Both stacks: the restricted bucket's read deny exempts only the ingest roles whose gate was on at the data lake's
    // deploy. The lines name the data lake's region: in the GPU region of a split layout, a deploy makes a second one
    return [{say: "Deploy the data lake and ingest stacks from this checkout, so that the job's role can read raw/ again: " +
      "the restricted bucket's policy and the role's grant must both let it read. Review the change first, then deploy.",
    cmds: [fc.diff ? ["Review the data lake and ingest stacks' change", fc.diff] : null,
      fc.deploy ? ["Deploy the data lake and ingest stacks", fc.deploy] : null].filter(Boolean)}, upload, follow];
  }
  if (kind === "upload") return [upload, follow];
  const look = job ? {say: "Open its job: its log says what went wrong.", el: monoLink(`#/job/${enc(job.id)}`, job.id)}
    : st.box.id === "extracted" && o && o.run ? {say: "Open the check's run: its verdict.json lists the reasons.", el: o.run} : null;
  const what = job ? "the log names" : look ? "verdict.json names" : "the reason names";
  return [look, {...upload, say: `Fix what ${what}, then ${reupload}`}, follow].filter(Boolean);
}
const fixCmds = (x, o) => fixSteps(x, o).flatMap((s) => s.cmds || []);
function howToFix(x, o) {
  const stopped = !!(x && x.state && x.state.kind === "caution");
  return fixSection({title: stopped ? "How to go on" : "How to fix", id: "drive-fix", cls: "drive-fix"}, null, fixSteps(x, o),
    o && o.recorded);
}

// The drives without a drive record are listed under it, so then it says No drive record yet
const noDrivesText = (r) => [`${(r.older || []).length ? "No drive record yet" : "No drives yet"}. Upload a drive on `,
  link("#/step/ingest", "Ingest"), ", or import a public dataset on ", link("#/data", "Datasets"), "."];
// One /api/overview read (d: its answer, or {error}). said: the reason that home's drives row already gives
function drivesSections(d, {said = null} = {}) {
  if (!d || d.error) {
    const e = (d && d.error) || {};
    return section("Drives", {id: "ov-drives"}, errorBlock("Could not read the drives.", e.message || String(e), nextFor(e.message, e.status)));
  }
  const r = d.drive_rows || {drives: [], total: 0, older: []};
  const xs = needFirst(r.drives);
  const board = boardTable(xs, {said});
  const [filter, nothing] = xs.length ? stateFilter(xs, board) : [null, null];
  // the count says how many of all, the ⓘ where the rest are: no line under the table
  const capped = r.total > xs.length;
  const rest = capped ? [`It holds the newest ${xs.length} of the ${r.total} drives; pai data status lists them all.`] : [];
  const drives = section("Drives", {id: "ov-drives", count: capped ? `${xs.length} of ${r.total}` : r.total, tools: filter,
    info: ["Each drive of the data lake's catalogue, failed, not passed and stopped first, then newest ingest first, " +
      "with a mark per step: its upload or import, the recording check of a recording, then a row per camera (QC, " +
      "blurring and clip cutting run for each camera at the same time), the clip index that makes the drive ready, and " +
      "NCore on request (pai data ncore). A step with a job opens that job; one that failed or did not pass without a " +
      "job opens the drive. A step with no job on its way for 8 hours says Stopped.", ...rest, ...((r.older || []).length ? ["Without a drive record: copied into the data lake " +
        "outside pai data upload."] : []), ...boardMarks()]},
  xs.length ? [board, nothing] : empty(noDrivesText(r)),
  (r.older || []).length ? note("", ["Without a drive record: ",
    h("span", {class: "links"}, r.older.map((n) => monoLink(`#/drive/${enc(n)}`, n)))]) : null);
  return [drives, queueSection(d.queues || [])];
}
function showDrives(kind) {
  const b = document.querySelector(`#ov-drives .ov-filter button[data-kind="${kind}"]`);
  if (b && b.getAttribute("aria-pressed") !== "true") b.click();
  jumpTo("ov-drives");
}

// A replaced drive's cameras are history, as on the board: last, grey, Replaced, and not counted as failed
const LANE_WORD = {done: "Done", failed: "Failed", negative: "Did not pass", running: "Running", waiting: "Waiting",
  open: "Not yet"};
const LANE_ORDER = ["failed", "negative", "running", "waiting", "open"];
const laneRank = (ln) => { const i = LANE_ORDER.findIndex((k) => ln.steps.some((b) => b.state === k)); return i < 0 ? LANE_ORDER.length : i; };
const replaced = (x) => !!(x.state && x.state.by);
function laneCell(b, past) {
  if (!b) return h("span", {class: "missing", text: "—"});
  const st = past && stops(b.state) ? status("idle", "Replaced") : status(OV_MARK[b.state] || "unknown", LANE_WORD[b.state] || b.state);
  return b.job ? h("a", {class: "plain", href: `#/job/${enc(b.job.id)}`, title: "Open its job"}, st) : st;
}
function laneWhy(x, why) {
  if (replaced(x)) return h("td", {class: "wrap"}, whyLine(x));
  if (!why) return h("span", {class: "missing", text: "—"});
  const raw = maskErr(why), say = reasonWords(raw);
  return h("td", {class: "wrap"}, h("span", {class: "ov-why", title: raw, text: say || raw}),
    say ? h("a", {class: "ov-fix", href: `#/drive/${enc(x.name)}`, text: "How to fix"}) : null);
}
// A redraw (every 30 s) shows what it showed last until the new read answers: a loading line would move a reader at
// the bottom of the page
let QC_SHOWN = null;
function qcSection() {
  const box = h("div", {}, ...(QC_SHOWN || [loading("Reading the drives' cameras…")]));
  const show = (...kids) => { const xs = kids.filter(Boolean); box.replaceChildren(...xs); QC_SHOWN = xs; };
  api("/api/overview").then((d) => {
    const rank = (x, ln) => (replaced(x) ? LANE_ORDER.length + 1 : laneRank(ln));
    const lanes = ((d.drive_rows && d.drive_rows.drives) || []).flatMap((x) => ((x.flow && x.flow.lanes) || [])
      .filter((ln) => ln.camera).map((ln) => ({x, ln}))).sort((a, b) => rank(a.x, a.ln) - rank(b.x, b.ln));
    if (!lanes.length) { show(empty("No drive has cameras yet. Upload one on Ingest.")); return; }
    const step = (ln, id) => ln.steps.find((b) => b.id === id);
    const blur = lanes.some(({ln}) => step(ln, "blurred"));
    const t = table([{t: "Drive"}, {t: "Camera", cls: "ov-cam-col"}, {t: "QC", shrink: true}, ...(blur ? [{t: "Blurred", shrink: true}] : []),
      {t: "Clips", shrink: true}, {t: "Reason", rest: true}],
    lanes.map(({x, ln}) => {
      const why = (ln.steps.find((b) => b.reason) || {}).reason, past = replaced(x);
      // The drive is an ID link (fitIds) and the camera wraps after an underscore, so the table fits a narrow plate
      return [idLink(`#/drive/${enc(x.name)}`, x.name), h("span", {title: ln.camera}, indexCamName(ln.camera)), laneCell(step(ln, "qc"), past),
        ...(blur ? [laneCell(step(ln, "blurred"), past)] : []), laneCell(step(ln, "clips"), past), laneWhy(x, why)];
    }));
    [...t.querySelectorAll("tbody tr")].forEach((tr, i) => { if (replaced(lanes[i].x)) tr.classList.add("is-past"); });
    // only QC's step of a lane has a check that can say no (a quarantine)
    const bad = (k) => lanes.filter(({x, ln}) => !replaced(x) && ln.steps.some((b) => b.state === k)).length;
    const said = [bad("failed") ? `${plural(bad("failed"), "camera")} failed a step` : null,
      bad("negative") ? `${plural(bad("negative"), "camera")} did not pass QC` : null].filter(Boolean);
    show(said.length ? note("", `${said.join(" · ")}. They come first.`) : null, t,
      capRows(t, lanes.length, "qc-lanes", "cameras", 12));
  }).catch((e) => show(errorBlock("Could not read the drives.", e.message || String(e), nextFor(e.message, e.status))));
  return section("QC by drive", {id: "stage-qc-drives", info: "Each camera of each drive: its QC verdict (validated or " +
    "quarantined: did not pass), its blurred video and its clips, from the same reads as the Overview. Failed cameras " +
    "first, then those that did not pass; a step " +
    "with a job opens that job. A drive whose files passed again in a newer drive is Replaced: grey, last, and not " +
    "counted as failed."}, box);
}

export {drivesSections, showDrives, stepSquares, stepMarkOf, boardMarks, rigPart, needFirst, stateMark, whyLine, driveFix, howToFix, fixCmds, qcSection, KIND_WORD,
  boardTable, boardLegend, reasonWords};

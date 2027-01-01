// Benchmarks (/api/bench…, lib/bench.py): the suites, a board and a head-to-head. A run that is not comparable with
// the reference is never ranked, and a pair that is not comparable shows no deltas. A PhysicalAI-AV suite has the
// confidential tag and no CSV download. Colour marks a state, or a value as better than its reference, always with a
// word.
import {$, h, enc, mask, link, code, prose, runHref, plural, cap, listJoin, dash, none, status, statusPill, utcCell, dur} from "./dom.js";
import {CONFIG, api} from "./api.js";
import {render, section, dgroup, renderDetail, facts, note, empty, crumbs, pageHeader, table, jumpRow, announce,
  lampGroup, confTag, gradedTag, storySteps, commandsGroup, idLink, fitName, jumpTo, videoBox, stageWord, driverSay, driverName,
  nvidiaModel} from "./parts.js";
import {fmtVal, signed, dotRows, spanRows, historyChart} from "./graphs.js";
import {refLink, refShort, refText, flagged, loadFlywheel, tailWhole} from "./flywheel.js";
import {snapshot, restore} from "./router.js";
import {camPlayer, camName} from "./cams.js";

// The kinds whose subject is a driver (lib/bench.py KINDS)
const DRIVER_KINDS = new Set(["library", "open-loop"]);
// A driver trained by a run of this pipeline: <driver>@<stage>:<run-id> (parts.js driverSay)
const DRIVER_RUN = /^([^@]+)@([a-z][\w-]*):([0-7][0-9a-hjkmnp-tv-z]{25})$/;
const KIND_LABEL = {library: "Closed loop", "open-loop": "Open loop", transfer: "Synthetic data", autolabel: "Perception",
  export: "Export", reconstruction: "Reconstruction", retrieval: "Retrieval"};
// One line per kind, from lib/bench.py KINDS and METRIC_WORDS
const KIND_SAY = {
  library: "A driver in AlpaSim on a fixed scenario library: collisions, off road, wrong lane, progress and plan deviation.",
  "open-loop": "Alpamayo (2 Edge) on fixed events or samples: its trajectory error (minADE, minFDE) and the judge's scores.",
  transfer: "Cosmos (Transfer 2.5) on a fixed clip set: the share of generated clips that the quality gate rejects.",
  autolabel: "Auto-label training on a fixed eval set: the mAP of its labels against the ground truth.",
  export: "An exported Alpamayo model on a fixed eval set: its trajectory error, latency and reasoning text against the " +
    "reference model.",
  reconstruction: "NuRec on a fixed input and settings: how close its renders are to the logged camera frames (PSNR, SSIM, " +
    "LPIPS).",
  retrieval: "The clip search on a judged eval set: how high it ranks the relevant clips (Recall@1, Recall@K, MRR, NDCG)."};
// A library batch's gates.json status, else its run.json status
const RUN_STATE = {PASS: ["ok", "Gates passed"], FAIL: ["negative", "Gates did not pass"], NO_EVIDENCE: ["caution", "No gate evidence"],
  SUCCEEDED: ["ok", "Succeeded"], succeeded: ["ok", "Succeeded"], FAILED: ["failed", "Failed"]};
const runState = (s) => status(...(RUN_STATE[s] || ["unknown", s && s !== "-" ? cap(String(s)) : "No state"]));
// A batch's verdict against its baseline (gates.json)
const VS = {GO: ["ok", "GO"], "NO-GO": ["negative", "NO-GO"], INCONCLUSIVE: ["caution", "Inconclusive"]};
// B against A (lib/bench.py STATES), and the library's gate_policy state when B was gated against A
const CMP = {BETTER: ["ok", "B better"], WORSE: ["negative", "B worse"], UNCLEAR: ["idle", "No clear difference"],
  INSUFFICIENT_EVIDENCE: ["caution", "Too few to tell"], NO_INTERVAL: ["idle", "One value per run"], MISSING: ["unknown", "Missing"]};
const POLICY = {PASS: ["ok", "Pass"], FAIL: ["negative", "Breach"], INSUFFICIENT_EVIDENCE: ["caution", "Too few to tell"],
  ERROR: ["caution", "Error"], MISSING: ["caution", "Missing"], NO_MAP: ["caution", "No map"],
  NO_ACTORS: ["caution", "No road users"]};
// A row's or side's role in the registry (app_flywheel.py bench_roles)
const ROLE = {current: "Approved · current", candidate: "Candidate · next", approved: "Approved earlier", rejected: "Rejected"};
// A candidate's upgrade, else the live version that a gate's baseline ran
const roleVersion = (r) => [r.upgrade, r.version].find((v) => v && v.text) || null;
// The role line under a subject. approved: the components that the reference's approval names (the title of current)
const roleLine = (r, approved) => {
  const v = roleVersion(r);
  return ROLE[r.role] ? [h("span", {class: `cell-sub bn-role is-${r.role}`, text: ROLE[r.role],
    title: r.role === "current" && approved && approved.length ? `Approved: ${approved.join(", ")}` : null}),
  v ? h("span", {class: "cell-sub"}, h("a", {href: v.href, title: v.title ? mask(v.title) : null}, mask(v.text))) : null] : null;
};
// A one-subject board's row in the glance's caption
const ROLE_SAID = {current: "the current version", candidate: "the candidate", approved: "an earlier approved version",
  rejected: "a rejected version"};
const roleSaid = (r) => (ROLE_SAID[r.role] ? `${ROLE_SAID[r.role]} (${roleVersion(r) ? mask(roleVersion(r).text) : refShort(r.run)})`
  : refShort(r.run));
const MIN_PAIRS = 10;   // scripts/flywheel/pairs.py MIN_PAIRS: fewer pairs draw no interval
const SINCE = [["", "All runs"], ["90", "Last 90 days"], ["30", "Last 30 days"], ["7", "Last 7 days"]];
const arrow = (m) => (m.direction === "higher" ? "↑" : m.direction === "lower" ? "↓" : "");
const better = (m) => (m.direction ? `${m.direction} is better` : "direction not known");
// lib/bench.py metric_words: a label and what it means
const mname = (m) => m.label || m.metric;
const BEST_TIP = "Best: the best value, when its 95\u00a0% interval clears the interval of every other row.";
const mtip = (m) => [m.hint, m.kind === "event"
  ? "The cell: the share of items with the event (k of n under it) and its Wilson 95\u00a0% interval."
  : "The cell: the mean over the items and, under it, its 95\u00a0% interval when N allows.", BEST_TIP].filter(Boolean).join(" ");
const mcell = (m) => h("span", {class: "bn-mname", title: m.hint || null, text: mname(m)});
// Indicative (lib/bench.py): a tag in words, never a colour alone
const IND_TIP = "Indicative: too few items for a share, or too few scenarios (the rollouts of one scene are not " +
  "independent). Read it as a first look, not a result.";
const indTag = () => h("span", {class: "bn-ind", title: IND_TIP, text: "Indicative"});
// One decimal count per column, enough for 4 figures on its largest value. The raw values stay in the cell's title and
// the CSV
const PCT_MEASURES = new Set(["progress"]);
function numFormat(m, rows) {
  const pct = m.kind === "event" || PCT_MEASURES.has(m.metric);
  const xs = rows.flatMap((r) => { const v = (r.values || {})[m.metric] || {}; return [v.mean, v.lower95, v.upper95]; })
    .filter(Number.isFinite).map(Math.abs);
  const top = xs.length ? Math.max(...xs) : 0;
  const dp = pct ? 1 : top > 0 ? Math.max(0, Math.min(4, 3 - Math.floor(Math.log10(top)))) : 0;
  const fixed = (v) => (pct ? v * 100 : v).toFixed(dp);
  const unit = pct ? "\u00a0%" : "";
  return {one: (v) => (Number.isFinite(v) ? `${fixed(v)}${unit}` : "—"),
    span: (lo, hi) => `${fixed(lo)}–${fixed(hi)}${unit}`};
}
const RAW = {one: fmtVal, span: (lo, hi) => `${fmtVal(lo)}–${fmtVal(hi)}`};
// A row's Indicative goes on its N, so a cell is tagged only when its row is not. f: the column's form (numFormat)
const valCell = (v, rowInd, f = RAW, best = false) => (v && v.state ? status(...(POLICY[v.state] || ["unknown", String(v.state)]))
  : v && Number.isFinite(v.mean) ? h("span", {class: `bn-cell${best ? " is-best" : ""}`,
    title: `${fmtVal(v.mean)}${Number.isFinite(v.lower95) ? `, 95 % interval ${RAW.span(v.lower95, v.upper95)}` : ""}`},
  h("span", {class: "bn-mean"}, best ? h("span", {class: "bn-best", text: "Best", title: BEST_TIP}) : null, f.one(v.mean)),
  Number.isFinite(v.lower95) ? h("span", {class: "bn-ci", text: f.span(v.lower95, v.upper95)}) : null,
  v.interval === "wilson" && Number.isFinite(v.k) ? h("span", {class: "bn-ci", text: `${v.k} of ${v.n}`}) : null,
  v.indicative && !rowInd ? indTag() : null) : dash());
const tags = (xs) => (xs && xs.length ? h("ul", {class: "bn-tags", "aria-label": "Licence and provenance"},
  xs.map((t) => h("li", {text: t}))) : null);
// The title and the CLI's --json keep the whole hash
const hex12 = (s) => String(s ?? "-").replace(/\b([0-9a-f]{12})[0-9a-f]{28,52}\b/g, "$1");
// A JSON object reads as "name value, name value", so it wraps and does not widen the table
const partVal = (v) => {
  const s = String(v ?? "-");
  if (!/^\{.*\}$/s.test(s)) return hex12(s);
  try { return Object.entries(JSON.parse(s)).map(([k, x]) => `${k} ${x ?? "none"}`).join(", "); } catch { return hex12(s); }
};
// Fixed by. A quality threshold of null only warns (scripts/quality_gate.py). The values are run.json text, so they
// are masked
const WARN_ONLY = "No threshold: the check only warns, and it drops no video.";
const chips = (xs) => h("ul", {class: "bn-chips"}, xs.map(([k, v, tip]) => h("li", {title: tip || null},
  h("span", {class: "bn-chip-k", text: k}), v === undefined ? null : h("span", {class: "bn-chip-v", text: v}))));
// say: the server's thresholds_say ("hallucination score ≥ {}")
const partValue = (p, v, say = {}) => {
  if (v === null || v === undefined || v === "") return dash();
  const s = mask(v);
  if (/^\{.*\}$/s.test(s)) {
    try {
      const warn = p === "quality thresholds";
      return chips(Object.entries(JSON.parse(s)).map(([k, x]) => (x === null && warn ? [k.replace(/_/g, " "), "warn only", WARN_ONLY]
        : warn && say[k] ? [say[k].replace("{}", String(x)), undefined, k] : [k, x === null ? "none" : String(x)])));
    } catch { /* not JSON: the text below */ }
  }
  // a check key in words and an NCore camera by its name, as on the clip and Search pages
  if (p === "quality checks" || /^[\w.:-]+(,[\w.:-]+)+$/.test(s)) {
    const xs = s.split(",");
    return chips(xs.map((x) => [p === "quality checks" ? x.replace(/_/g, " ") : /^camera_/.test(x) ? camName(x, xs) : x, undefined, x]));
  }
  if (p === "metric contract" && /^\d+$/.test(s)) return h("span", {class: "bn-part-v", text: `v${s}`});
  if (/^[0-9a-f]{40,64}$/.test(s)) return fitName(s);
  // The NCore run ID is not a link: for an imported scene it is the import's run, not a run of runs/stage=ncore/
  const ncore = /drive_id=([\w.-]+)\/run_id=([0-9a-z]{26})\//.exec(s);
  if (p === "input" && ncore) {
    return h("span", {class: "bn-part-v", title: s}, "Drive ", link(`#/drive/${enc(ncore[1])}`, ncore[1]), " · NCore run ",
      fitName(ncore[2]));
  }
  // a name with its hash (a split: gold <sha256>)
  const named = /^(\S+) ([0-9a-f]{40,64})$/.exec(s);
  if (named) return h("span", {class: "bn-part-v"}, `${named[1]} `, fitName(named[2]));
  return h("span", {class: "bn-part-v", text: s});
};
// Set when the suites page loads
let THRESHOLDS_SAY = {};
// Only the parts that the suite sets: a part at its default is the same for every suite of the kind
const partUnset = (v) => v === null || v === undefined || v === "";
const partsList = (parts) => {
  const set = parts.filter(([, v]) => !partUnset(v)), left = parts.filter(([, v]) => partUnset(v)).map(([p]) => p);
  // the title names the parts at their default: at its default and not shown are not the same
  return h("div", {class: "bn-fixed", title: left.length ? `At its default: ${listJoin(left.map(cap))}` : null},
    h("dl", {class: "bn-parts"},
      set.flatMap(([p, v]) => [h("dt", {text: cap(p)}), h("dd", {}, partValue(p, v, THRESHOLDS_SAY))])));
};
const sayText = (t, name) => String(t || "").replace(new RegExp(`^${String(name || "").replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?:: | · |$)`), "");
const said0 = (res) => !!res.word && String(res.text || "").toLowerCase().includes(String(res.word).toLowerCase());
const newestCell = (ref, where, date, st, res, name) => {
  const [dir, id] = String(ref || "").split("/");
  if (!dir || !id) return dash();
  const said = res && res.word ? status(res.kind, mask(res.word)) : st ? statusPill(st) : null;
  // The ID box is the cell's own child (not a grid item), so its whole text is the column's minimum width
  return [said ? h("div", {class: "bn-newest-lamp"}, said) : null,
    // without the suite's name: the row names it
    res && sayText(res.text, name) && !said0(res) ? h("span", {class: "cell-sub bn-newest-text", text: mask(sayText(res.text, name))}) : null,
    // the run ID alone, so a cut keeps its tail on a narrow plate
    idLink(runHref(where === "lake" ? "lake" : "gpu", dir, id), id),
    h("span", {class: "cell-sub", text: [stageWord(dir), date].filter(Boolean).join(" · ")})];
};
// The rule of lib/bench.py _fold (the board) and compare (the head-to-head)
const COMPARE_RULE = "On a board, a run is listed apart from the reference when runs diff says it is not comparable " +
  "(stage, evaluation set, metric contract; for retrieval, the metric code), when the instance type differs, or when " +
  "the harness differs. In open loop and reconstruction the harness comes with the subject, and one subject keeps one " +
  "harness. A head-to-head of one subject on two runs may differ in the harness; of two subjects it may not. It names " +
  "each other change, and says confounded when more than one thing changed.";

const suitesTable = (headers, rows) => { const w = table(headers, rows, {stack: true}); w.firstElementChild.classList.add("bn-suites"); return w; };

// --- #/bench --------------------------------------------------------------------------------------------------------
// The kinds without a suite fold into one part at the end, open when no kind has a suite
function suitesPage(d) {
  const by = (k) => d.suites.filter((s) => s.kind === k);
  const label = (k) => KIND_LABEL[k.kind] || cap(k.kind);
  const full = d.kinds.filter((k) => k.count), bare = d.kinds.filter((k) => !k.count);
  // Fixed by takes the free width, so its parts stay whole
  const secs = full.map((k) => {
    const xs = by(k.kind), names = xs.map((s) => s.name);
    const twin = (s) => names.filter((x) => x === s.name).length > 1;
    const approved = xs.some((s) => s.approved.length);
    return section(label(k), {id: `bench-${k.kind}`, count: k.count,
      info: [KIND_SAY[k.kind] || `${cap(k.words)}.`, `${cap(k.words)}: the runs of runs/stage=${k.stage}/` +
        `${k.where === "lake" ? " in the data lake" : ""} that name one fixed evaluation set. ${COMPARE_RULE}`]},
    // The data class goes under the name: a column of one tag widens the table. bn-suites: a row is several lines
    // tall, so each cell starts at the row's top
    suitesTable(["Suite", {t: "Newest run", shrink: true, cls: "bn-newest"},
      ...(approved ? [{t: "Approved", shrink: true}] : []), {t: "Fixed by", rest: true}], xs.map((s) => [h("div", {class: "bn-suite"},
      h("span", {class: "bn-suite-name", text: mask(s.name)}),
      twin(s) ? h("span", {class: "cell-sub", title: s.id, text: `suite ${s.id}`}) : null,
      h("a", {href: `#/bench/${enc(s.id)}`, class: "bn-board-link", "aria-label": `Board of ${mask(s.name)}, ${plural(s.runs, "run")}`},
        `Board · ${plural(s.runs, "run")}`),
      s.confidential ? confTag() : none("Operator data")),
    newestCell(s.newest, k.where, s.date, s.newest_status, s.newest_result, s.name),
    ...(approved ? [s.approved.length ? status("ok", `Approved: ${mask(s.approved.join(", "))}`) : none("None")] : []),
    partsList(s.parts)])));
  });
  const unsetWords = `${plural(bare.length, "kind")}, no suite yet`;
  const unset = bare.length ? h("details", {class: "disclosure", id: "bench-none", "data-key": "bench-none", open: full.length ? null : true},
    h("summary", {}, h("span", {class: "record-title", text: unsetWords}),
      h("span", {class: "record-hint", text: bare.map(label).join(" · ")})),
    h("div", {class: "cmds"}, bare.map((k) => [h("p", {class: "cmd-say", id: `bench-${k.kind}`},
      h("strong", {text: `${label(k)}.`}), ` ${KIND_SAY[k.kind] || `${cap(k.words)}.`} The first one:`), flagged(k.first)]))) : null;
  const n = d.suites.length;
  // A count is plain text, never a lamp: a second run does not promise that two runs compare. One run with two or more
  // subjects compares too
  const second = d.suites.filter((s) => s.runs > 1).length;
  const twoSubjects = d.suites.filter((s) => s.subjects > 1).length;
  const count = (text) => h("span", {class: "bn-count", text});
  const approvedN = d.suites.filter((s) => s.approved.length).length;
  // The head's lamp says No suite, so the step says only None yet
  const toSuites = secs.length ? h("button", {type: "button", class: "quiet", onclick: () => jumpTo(secs[0].id)},
    count(plural(n, "suite"))) : status("idle", "None yet");
  const toFlywheel = (text) => link("#/flywheel", text);
  // The masthead caches loadFlywheel. A read that fails keeps the suites' own count
  const approvalOf = (fw) => (fw && fw.error ? [status("caution", "Flywheel Spec breaks a rule"), toFlywheel("Open the Flywheel")]
    : fw && !fw.setup ? [status("idle", "Flywheel not set up"), toFlywheel("Set it up")]
    : [approvedN ? count(`${plural(approvedN, "suite")} with an approved run`) : status("idle", "None approved"),
      toFlywheel("Open the Flywheel")]);
  const approval = h("span", {class: "bn-state"}, approvedN ? approvalOf({setup: true}) : h("span", {class: "fw-sub", text: "Reading the Flywheel"}));
  if (!approvedN) loadFlywheel().then((fw) => approval.replaceChildren(...approvalOf(fw)), () => approval.replaceChildren(...approvalOf(null)));
  const how = h("div", {class: "bn-how", id: "bench-how"}, storySteps([
    {name: "Suite", say: "The same items and checks in every run.", state: toSuites},
    {name: "Board", say: "A row's Board link: each run's scores, with their 95 % intervals.",
      state: !n ? status("idle", "No run yet") : count(plural(n, "board"))},
    {name: "Head-to-head", say: "On a board, Compare with the reference or pick two rows: item by item, is B better or worse?",
      state: !n ? status("idle", "No run yet") : second ? count(`${plural(second, "suite")} with a second run`)
        : twoSubjects ? count(`${plural(twoSubjects, "suite")} with two subjects in a run`) : status("caution", "Needs a second run")},
    {name: "Approval", say: "Approve a passing version in the Flywheel: it becomes its board's reference; without one, the newest run is the reference.",
      state: approval}],
  {label: "How a benchmark works"}));
  render(crumbs(["Overview", "#/"], ["Benchmarks"]),
    // The head marks only the empty state
    pageHeader("Benchmarks", {status: n ? null : status("idle", "No suite yet"),
      // the count is in the suites link and the panel
      context: n ? null : "A suite appears with its first run."}),
    how,
    // no On this page row: the section heads and their counts follow at once
    ...secs, unset,
    d.notes.length ? section("Notes", {count: d.notes.length}, d.notes.map((t) => note("", mask(t)))) : null);
  renderDetail(dgroup("Benchmark facts", {}, facts([["Suites", String(n)],
    ["Confidential", plural(d.suites.filter((s) => s.confidential).length, "suite")],
    ["Source", "The runs' records and result files in S3"]])),
  // The first run of a kind without a suite is under its part, not here too
  commandsGroup(d.commands));
}

const refWords = (ref, approved) => {
  const [dir, id] = String(ref || "").split("/");
  if (!dir || !id) return dash();
  return h("a", {href: runHref(dir.startsWith("search") ? "lake" : "gpu", dir, id),
    title: approved.length ? `${ref}, approved: ${approved.join(", ")}` : ref}, approved.length ? "Approved run" : "Newest run");
};
// --- #/bench/<suite> ------------------------------------------------------------------------------------------------
// The filters and picked rows per suite, in memory only: a redraw keeps them
const BOARD_UI = new Map();
const rowKey = (r) => `${r.run}|${r.subject}`;
const sinceDate = (days) => (days ? new Date(Date.now() - Number(days) * 86400000).toISOString().slice(0, 10) : "");
// A is the reference row, else the older run. With two subjects on two runs, a harness change is not comparable
function compareHref(suite, x, y) {
  const [A, B] = x.reference || (!y.reference && x.run < y.run) ? [x, y] : [y, x];
  const subj = A.run === B.run || A.subject !== B.subject ? [A.subject, B.subject] : [A.subject];
  return `#/bench/${enc(suite)}/${enc(A.run)}/${enc(B.run)}${subj.map((s) => `/${enc(s)}`).join("")}`;
}
function downloadCsv(d, cols) {
  const q = (v) => (/[",\n]/.test(String(v ?? "")) ? `"${String(v).replace(/"/g, '""')}"` : String(v ?? ""));
  const head = ["run", "date", "subject", "n", "scenarios", "state", ...cols.flatMap((m) => [`${m.metric}_mean`,
    `${m.metric}_lower95`, `${m.metric}_upper95`, `${m.metric}_k`, `${m.metric}_indicative`])];
  const lines = [head, ...d.rows.map((r) => [r.run, r.date, r.subject, r.n, r.scenarios, r.state, ...cols.flatMap((m) => {
    const v = r.values[m.metric] || {};
    return [v.mean, v.lower95, v.upper95, v.k, v.indicative ? "yes" : ""];
  })])].map((xs) => xs.map(q).join(","));
  const url = URL.createObjectURL(new Blob([`${lines.join("\n")}\n`], {type: "text/csv"}));
  const a = document.createElement("a");
  a.href = url;
  a.download = `bench-${d.suite.id}.csv`;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  announce(`Downloaded the board of ${d.suite.name} as CSV.`);
}
// A redraw by the board's own controls (Pick, Measures, Show not comparable, Since) keeps the focus on the control
// and the open disclosures (History, Numbers, Notes), as a reload of the view does
function redraw(d, ref) {
  const main = $("view");
  const snap = snapshot(main);
  boardPage(d, ref);
  restore(main, snap);
}
// A row's value against its reference row's, in the measure's direction: better or worse only when both have a 95 %
// interval and the two do not overlap; the same when the means are equal. Without an interval on a side: with one
// value per run (a kind whose run has one value, N none, or one item), the way that value leans, as the head-to-head
// says it (B better, One value per run: no interval), in the ink of no difference; else too few to tell. Else no
// clear difference. null for a missing value or a measure without a direction. Lines that overlap can still differ,
// because runs on the same scenarios pair up: only a head-to-head (Compare with the reference) says it pair by pair
const VS_REF = {better: ["vs-better", "Better", "better than the reference"], worse: ["vs-worse", "Worse", "worse than the reference"],
  same: ["vs-even", "Same", "the same as the reference"], even: ["vs-even", "No clear difference", "no clear difference from the reference"],
  oneBetter: ["vs-even", "Better, one value", "better than the reference by its one value per run, with no interval"],
  oneWorse: ["vs-even", "Worse, one value", "worse than the reference by its one value per run, with no interval"],
  few: ["vs-even", "Too few to tell", "too few items to tell it from the reference"]};
function vsRef(m, v, rv) {
  if (!m.direction || !v || !rv || !Number.isFinite(v.mean) || !Number.isFinite(rv.mean)) return null;
  if (Math.abs(v.mean - rv.mean) <= 1e-12) return "same";
  const ci = (x) => Number.isFinite(x.lower95) && Number.isFinite(x.upper95);
  if (!ci(v) || !ci(rv)) {
    if (!(v.n > 1) || !(rv.n > 1)) return (v.mean > rv.mean) === (m.direction === "higher") ? "oneBetter" : "oneWorse";
    return "few";
  }
  const sign = v.lower95 > rv.upper95 ? 1 : v.upper95 < rv.lower95 ? -1 : 0;
  return !sign ? "even" : (sign > 0) === (m.direction === "higher") ? "better" : "worse";
}
// What one row's measures say against its reference, in words: better on 1 and worse on 2 of 4 measures; with one
// value per run, the way the values lean (better on 2 and worse on 1 of 3 measures, one value per run with no
// interval); the same on all 4 measures, too few to tell on any of 4 measures, no clear difference on any of 4 measures
function tallySay(states) {
  const n = states.length, k = (s) => states.filter((x) => x === s).length;
  const whichWay = (b, w) => [k(b) ? `better on ${k(b)}` : null, k(w) ? `worse on ${k(w)}` : null].filter(Boolean);
  const parts = whichWay("better", "worse"), lean = whichWay("oneBetter", "oneWorse");
  if (parts.length) return `${parts.join(" and ")} of ${plural(n, "measure")}`;
  if (lean.length) return `${lean.join(" and ")} of ${plural(n, "measure")}, one value per run with no interval`;
  const all = (say) => (n === 1 ? say : `${say} on ${say === "the same" ? "all" : "any of"} ${n} measures`);
  return k("same") === n ? all("the same") : k("few") === n ? all("too few to tell") : all("no clear difference");
}
// One run with several subjects (an auto-label training's baseline and finetuned weights) and no other run: the server
// marks each of its rows the reference of its own subject, so no row would compare. Its first row (the first subject
// by name: baseline) is then the one reference, and the others compare with it, as one subject's runs compare with
// its reference run
const oneRunRef = (d) => (d.rows.length > 1 && d.rows.every((r) => r.reference)
  ? {...d, rows: d.rows.map((r, i) => ({...r, reference: i === 0}))} : d);
// The board at a glance, for two or more rows: one chart per shown measure, each row a run's mean and its 95 % interval
// on the measure's own scale (spanRows), the reference hollow. Each other row's mark and interval are in the ok ink
// when it is better than its reference, in the caution ink when worse, never the fault ink: nothing failed (vsRef);
// its word beside them. The caption says what each of the first rows is against the
// reference. The table above is its twin: a row names its subject in words as the table's Subject cell does (a
// trained driver with its run's tail), over its role and version (else its run); one subject whose rows the
// registry does not tell apart names each row's run as the table's Run cell does (refText) over its date. fmts: each
// measure's form (numFormat), as the table's; refOf(r): a row's reference row; named(r): a row in words; said(r): a
// row in the caption's words (named); told(r): a row whose result the page's result line says already (resultPair),
// which the caption leaves out
const GLANCE_SAID = 3;   // the rows that the caption names
// The rows are told apart by what each is to the registry with its version (ROLE, roleVersion): every row has a
// role, and no two rows have the same role and version
const rolesApart = (rows) => rows.every((r) => ROLE[r.role])
  && new Set(rows.map((r) => `${r.role}|${(roleVersion(r) || {}).text || ""}`)).size === rows.length;
// A row's role and version in words (Candidate · next, AlpaSim v2026.12 → 9b9b9b9b9b9b), as the table's role line
const roleWords = (r) => [ROLE[r.role], roleVersion(r) ? mask(roleVersion(r).text) : null].filter(Boolean).join(", ");
// The same under a glance row's name: a component's name stays with its version (AlpaSim v2026.12) when it wraps
const roleSub = (r) => [ROLE[r.role], roleVersion(r) ? `, ${mask(roleVersion(r).text).replace(/ (v\d)/g, "\u00a0$1")}` : null].join("");
// byRun: one subject whose rows the registry does not tell apart: each row is named by its run, as the table's Run
// cell; else by its subject in words, as the table's Subject cell, with its role and version under it and its run
// in the title
function glanceOf(d, cols, byRun, fmts, refOf, named, said = named, told = () => false) {
  if (d.rows.length < 2 || !cols.length) return null;
  const label = (r) => [named(r), roleWords(r)].filter(Boolean).join(", ");
  const vsOf = (r, m) => (r.reference || !refOf(r) ? null : vsRef(m, r.values[m.metric], refOf(r).values[m.metric]));
  const charts = cols.map((m) => {
    const f = fmts.get(m.metric) || RAW;
    return spanRows(d.rows.map((r) => {
      const v = r.values[m.metric] || {};
      const ci = Number.isFinite(v.lower95) ? ` [${f.span(v.lower95, v.upper95)}]` : "";
      const vs = VS_REF[vsOf(r, m)];
      return {label: byRun ? refText(r.run) : h("span", {class: "dot-name", title: `${r.subject}, ${r.run}`}, tailWhole(named(r))),
      sub: byRun ? [ROLE[r.role] ? `${ROLE[r.role]}, ` : null, r.date] : ROLE[r.role] ? roleSub(r) : refText(r.run), mean: v.mean, lo: v.lower95,
        hi: v.upper95, ref: !!r.reference, cls: vs ? vs[0] : null,
        state: r.reference ? h("span", {class: "fw-sub", text: "Reference"}) : vs ? h("span", {class: `vs-word ${vs[0]}`, text: vs[1]}) : "",
        say: `${label(r)}: ${mname(m)} ${f.one(v.mean)}${ci}${r.reference ? ", the reference" : vs ? `, ${vs[2]}` : ""}`,
        tip: [`${f.one(v.mean)}${ci}`, [[null, `${r.subject}, ${refShort(r.run)}`], [null, r.date || ""]], `${mname(m)}, ${better(m)}`]};
    }), {label: `${mname(m)} of each run, ${better(m)}`, dir: m.direction, bounds: m.bounds, fmt: f.one});
  });
  if (!charts.some(Boolean)) return null;
  // The caption: each of the first rows against its reference over the shown measures with a direction
  const others = d.rows.filter((r) => !r.reference && refOf(r) && !told(r));
  const tallies = others.slice(0, GLANCE_SAID).map((r) => {
    const states = cols.map((m) => vsOf(r, m)).filter(Boolean);
    return states.length ? [tailWhole(said(r)), `: ${tallySay(states)}`] : null;
  }).filter(Boolean);
  const note = tallies.length ? ["Against the reference, ", tallies.map((t, i) => [i ? "; " : "", t]),
    others.length > GLANCE_SAID ? `; ${plural(others.length - GLANCE_SAID, "more row")} in the charts` : "", "."] : null;
  const colored = d.rows.some((r) => cols.some((m) => ["better", "worse"].includes(vsOf(r, m))));
  // the legend names the interval only when a chart draws one
  const withCi = d.rows.some((r) => cols.some((m) => {
    const v = r.values[m.metric] || {};
    return Number.isFinite(v.lower95) && Number.isFinite(v.upper95);
  }));
  return h("figure", {class: "chart bn-glance"}, h("figcaption", {class: "chart-head"},
    h("h3", {class: "chart-title", text: "At a glance"}), note ? h("span", {class: "chart-note"}, note) : null),
  // each chart's head: the measure, then its direction after a separator in the quiet weight
  cols.map((m, i) => (charts[i] ? h("div", {class: "bn-span"}, h("h4", {class: "fw-sub-head"}, mcell(m),
    h("span", {class: "bn-dir", text: ` · ${better(m)}`})), charts[i]) : null)),
  h("p", {class: "chart-legend"}, h("span", {class: "key"}, h("span", {class: "key-dot"}), "the run's mean"),
    withCi ? h("span", {class: "key"}, h("span", {class: "key-ci"}), "its 95 % interval") : null,
    h("span", {class: "key"}, h("span", {class: "key-ref"}), "the reference"),
    colored ? [h("span", {class: "key"}, h("span", {class: "key-dot vs-better"}), "better than the reference (the lines do not overlap)"),
      h("span", {class: "key"}, h("span", {class: "key-dot vs-worse"}), "worse")] : null));
}
// The board's result under its title, in one or two plain sentences from the board's own data. It is about one row:
// the newest candidate that waits for its decision, else a row of the newest run (a trained driver first), against
// its reference; when that row is the reference, against the newest other row (of its subject first). The first
// sentence names the model in NVIDIA's words and what each side is: a harness version under test (the AlpaSim
// candidate with its upgrade, the current AlpaSim with its tag), else what it is to the registry with its version and
// how it was trained (the AlpaGym run of its weights and the run that it started from: app_flywheel.py trained_from).
// Then each shown measure by what it says (vsRef): better and worse with the glance's mark in front of the strong
// word, the rest in the head-to-head's words; with no interval on any measure, what the values point to, as the
// head-to-head's lean says it. A lone row of a library says its gates. The second sentence says what a library holds:
// its scenarios, its set and the ODD tags that more than one of them share (holds: app_flywheel.py bench_holds). A
// part that the data does not have is left out; a board with neither sentence has no line
const SUMMARY_ROLE = {current: "the current approved version", candidate: "the candidate version",
  approved: "an earlier approved version", rejected: "a rejected version"};
// A harness version under test (a row whose version or upgrade names its tool): the AlpaSim candidate, the current
// AlpaSim
const HARNESS_SAID = {candidate: (t) => `the ${t} candidate`, current: (t) => `the current ${t}`,
  approved: (t) => `an earlier approved ${t}`, rejected: (t) => `a rejected ${t}`};
const GATES_SAID = {PASS: "passed the library's gates", FAIL: "did not pass the library's gates", NO_EVIDENCE: "has no gate evidence"};
// An open-loop subject: an NVIDIA model at its revision (lib/bench.py _open_loop)
const MODEL_REV = /^(nvidia\/[\w.-]+)@([\w?]+)$/;
// The newest row of xs; among the rows of one run, the first in the server's order
const newestOf = (xs) => xs.reduce((a, r) => (!a || r.run > a.run ? r : a), null);
// Clauses that can hold "and" themselves: a, b, and c; alsoSaid: ", and a", the clauses after a first one
const clauses = (xs) => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")}, and ${xs[xs.length - 1]}`);
const alsoSaid = (xs) => (!xs.length ? null : xs.length === 1 ? `, and ${xs[0]}` : `, ${clauses(xs)}`);
// What one row's measures say against other's, each measure named as the head-to-head names it: ms, the shown
// measures with a state ({name, state, lean}: lean, the sign of the difference in the measure's direction). "is better
// on Progress and worse on Collision at fault than other, and is the same on Off road"; "is the same on all 4 measures
// as other"; "has one value per run, so no interval tells it from other: on these runs it scores better on mAP@0.5"
const SAY_STATE = [["even", "shows no clear difference on"], ["same", "is the same on"], ["few", "has too few items to tell on"],
  ["single", "has one value per run on"]];
function resultSay(ms, other) {
  const of = (...ss) => ms.filter((x) => ss.includes(x.state)).map((x) => x.name);
  const word = (s) => h("span", {class: `vs-say ${VS_REF[s][0]}`}, h("span", {class: `key-dot ${VS_REF[s][0]}`, "aria-hidden": "true"}), s);
  const up = of("better"), down = of("worse"), n = ms.length;
  const rest = SAY_STATE.filter(([s]) => of(s).length).map(([s, say]) => [s, `${say} ${listJoin(of(s))}`]);
  if (up.length || down.length) {
    return ["is ", up.length ? [word("better"), ` on ${listJoin(up)}`] : null, up.length && down.length ? " and " : null,
      down.length ? [word("worse"), ` on ${listJoin(down)}`] : null, " than ", other, alsoSaid(rest.map(([, x]) => x))];
  }
  const on = n === 1 ? `on ${ms[0].name}` : null;
  if (of("same").length === n) return [`is the same ${on || `on all ${n} measures`} as `, other];
  if (of("even").length === n) return [`shows no clear difference ${on || `on any of the ${n} measures`} from `, other];
  if (of("few", "single").length === n) {
    const by = (s) => ms.filter((x) => x.lean === s).map((x) => x.name);
    const lean = [[by(1), "better on"], [by(-1), "worse on"]].filter(([xs]) => xs.length).map(([xs, say]) => `${say} ${listJoin(xs)}`);
    return [of("single").length === n ? "has one value per run, so no interval tells it from " : "has too few items to tell it from ",
      other, lean.length ? `: on these runs it scores ${clauses(lean)}` : null];
  }
  // nothing better or worse, and more than one kind of result: no clear difference (else the same) first, with other
  const [[s, lead], ...more] = rest;
  return [`${lead} ${s === "same" ? "as" : "from"} `, other, alsoSaid(more.map(([, x]) => x))];
}
// The two rows of the result line, {top, vs} (vs null for a lone row); null for an empty board
function resultPair(d, refOf) {
  if (!d.rows.length) return null;
  const trained = (r) => DRIVER_KINDS.has(d.suite.kind) && DRIVER_RUN.test(String(r.subject));
  // the newest run's trained driver, else its last subject (a base driver and a baseline sort before the others)
  const newestRun = newestOf(d.rows).run, mine = d.rows.filter((r) => r.run === newestRun);
  const top = newestOf(d.rows.filter((r) => r.role === "candidate")) || mine.find(trained) || mine[mine.length - 1];
  const others = d.rows.filter((r) => r !== top && !r.reference);
  return {top, vs: !top.reference ? refOf(top) || null
    : newestOf(others.filter((r) => r.subject === top.subject)) || newestOf(others) || d.rows.find((r) => r !== top) || null};
}
function resultLine(d, cols, pair) {
  if (!pair) return null;
  const {top, vs} = pair, drives = DRIVER_KINDS.has(d.suite.kind);
  const trained = (r) => (drives ? DRIVER_RUN.exec(String(r.subject)) : null);
  // a measure with one value per run (At a glance's Better, one value and Worse, one value) is one state here: the
  // sentence says that no interval tells the two apart, then the way that the values lean (lean)
  const ms = vs ? cols.map((m) => {
    const a = top.values[m.metric], b = vs.values[m.metric], s = vsRef(m, a, b);
    const state = s === "oneBetter" || s === "oneWorse" ? "single" : s;
    return state ? {name: mname(m), state, lean: Math.sign((a.mean - b.mean) * (m.direction === "higher" ? 1 : -1))} : null;
  }).filter(Boolean) : [];
  // two subjects of one run: neither is named by its run
  const oneRun = !!vs && vs.run === top.run;
  // the model in words (a driver: Alpamayo (1.5); an open-loop subject: Alpamayo (2 Edge)); another kind's subject
  const model = (r) => {
    const x = trained(r) ? trained(r)[1] : String(r.subject), rev = MODEL_REV.exec(x);
    return rev ? nvidiaModel(rev[1]) || rev[1] : drives ? driverName(x) : null;
  };
  const named = (r) => model(r) || code(r.subject);
  // a run as the board names a trained driver's (AlpaGym …hwr1a), linked to its page
  const run = (ref) => {
    const [st, id] = ref.split("/");
    return h("a", {href: runHref("gpu", st, id), title: ref}, h("span", {class: "nowrap", text: `${stageWord(st)} …${id.slice(-6)}`}));
  };
  // a row's harness version under test (the version or upgrade of a gate's batches names its tool), else null
  const tool = (r) => { const v = roleVersion(r); return v && v.tool && HARNESS_SAID[r.role] ? v : null; };
  // what a row is: a harness version under test, what it is to the registry, else the reference or the run (on two
  // runs); null for a subject that only its name tells apart (one run, no role)
  const label = (r) => (tool(r) ? HARNESS_SAID[r.role](mask(tool(r).tool)) : SUMMARY_ROLE[r.role])
    || (oneRun ? null : r.reference ? "the reference" : "the run");
  // then its version (a harness version: its tag or upgrade, in brackets) and, in brackets, its revision and how it
  // was trained (its run when it has none of them)
  const said = (r) => {
    const v = roleVersion(r), t = trained(r), rev = MODEL_REV.exec(t ? t[1] : String(r.subject));
    const ver = (text) => h("a", {href: v.href, title: v.title ? mask(v.title) : null}, h("span", {class: "nowrap", text: mask(text)}));
    if (tool(r)) return [label(r), " (", ver(v.to ? [v.from, v.to].filter(Boolean).join(" → ") : v.at || v.text), ")"];
    const parts = [rev ? ["revision ", code(rev[2])] : null,
      t && t[2] === "alpagym" ? ["trained with RL in ", run(`alpagym/${t[3]}`), r.trained_from ? [", starting from ", run(r.trained_from)] : null]
        : t ? ["the plugin of ", run(`${t[2] === "candidate" ? "flywheel-candidate" : t[2]}/${t[3]}`)] : null].filter(Boolean);
    const inner = (parts.length || v ? parts : label(r) && !oneRun ? [refLink(r.run, true)] : []).map((p, i) => [i ? ", " : "", p]);
    return label(r) ? [label(r), v ? [" ", ver(v.text)] : null, inner.length ? [" (", inner, ")"] : null] : inner.length ? inner : null;
  };
  // a side: its model, then what it is (an apposition between commas; the last side ends the sentence)
  const side = (r, last) => (said(r) ? [named(r), label(r) ? [", ", said(r), last ? "" : ","] : [" ", said(r)]] : named(r));
  // the same model on both sides, each a version of it: the model once, in front (on a harness version under test)
  const same = !!vs && !!label(top) && !!label(vs) && (top.subject === vs.subject || (!!model(top) && model(top) === model(vs)));
  const first = vs && ms.length ? (same ? [named(top), tool(top) || tool(vs) ? " on " : ": ", said(top), " ", resultSay(ms, said(vs))]
    : [side(top, false), " ", resultSay(ms, side(vs, true))])
    : GATES_SAID[top.state] ? [side(top, false), " ", GATES_SAID[top.state]] : null;
  // what a library holds: its scenarios (of its set) and the ODD tags that more than one of them has (each of a lone
  // scenario's), in the tag schema's words, with their count unless every scenario has them
  const hold = d.holds, n = hold ? hold.scenarios : 0;
  const tags = hold ? hold.odd.filter((t) => n === 1 || t.n > 1) : [];
  const every = tags.length && tags.every((t) => t.n === n);
  const second = hold ? ["The library holds ", plural(n, "scenario"), hold.set ? ` of the ${hold.set} set` : "",
    tags.length ? `, ${n === 1 ? "tagged" : every ? `${n === 2 ? "both" : "all"} tagged` : "most often tagged"} ` +
      listJoin(tags.map((t) => `${mask(t.say)}${every || n === 1 ? "" : ` (${t.n})`}`)) : ""] : null;
  if (!first && !second) return null;
  return h("p", {class: "bn-result"}, first ? [first, "."] : null, first && second ? " " : null, second ? [second, "."] : null);
}
function boardPage(d0, ref) {
  const d = oneRunRef(d0);
  const id = d.suite.id;
  if (!BOARD_UI.has(id)) BOARD_UI.set(id, {off: new Set(), since: "", showOff: false, picked: []});
  const ui = BOARD_UI.get(id);
  const cols = d.metrics.filter((m) => !ui.off.has(m.metric));
  // each measure's form, over every row that the board can show (the runs that are not comparable too)
  const fmts = new Map(d.metrics.map((m) => [m.metric, numFormat(m, [...d.rows, ...d.not_comparable])]));
  const refRow = d.rows.find((r) => r.reference);
  // A row compares with the reference row of its own subject (one subject on two runs), else with the first one
  const refOf = (r) => d.rows.find((x) => x.reference && x.subject === r.subject) || refRow;
  // The result line's two rows: At a glance's caption does not say their result again
  const pair = resultPair(d, refOf);
  const told = (r) => !!pair && ((r === pair.top && refOf(r) === pair.vs) || (r === pair.vs && refOf(r) === pair.top));
  // Best (lib/bench.py _mark_best: the top value among the comparable rows) only when that row's 95 % interval clears
  // the interval of every other row with a value. Lines that overlap are no clear difference (vsRef, At a glance), so
  // a Best tag beside them would claim more than the board knows
  const clearBest = (m, r) => {
    const v = r.values[m.metric] || {}, ci = (x) => Number.isFinite(x.lower95) && Number.isFinite(x.upper95);
    if (!v.best || !ci(v)) return false;
    const others = d.rows.filter((x) => x !== r).map((x) => x.values[m.metric] || {}).filter((x) => Number.isFinite(x.mean));
    return others.length > 0 && others.every((x) => ci(x) && (m.direction === "higher" ? v.lower95 > x.upper95 : v.upper95 < x.lower95));
  };
  // A window with no run of the suite reads as an empty board; a read that fails keeps the window of the board shown
  const reload = async (was) => {
    const box = document.querySelector(".bn-board");
    if (box) box.classList.add("is-refetch");   // the previous render stays, dimmed, while it reads
    try { redraw(await api("/api/bench/board", {suite: ref, since: sinceDate(ui.since)}), ref); } catch (e) {
      if (box) box.classList.remove("is-refetch");
      ui.since = was;
      since.value = was;
      announce(`Could not read the board: ${mask(e.message || String(e))}`);
    }
  };
  // Filters: one row above everything they scope (the board and History)
  const measures = h("fieldset", {class: "bn-measures"}, h("legend", {text: "Measures"}),
    d.metrics.map((m) => {
      const box = h("input", {type: "checkbox", checked: !ui.off.has(m.metric)});
      box.addEventListener("change", () => { if (box.checked) ui.off.delete(m.metric); else ui.off.add(m.metric); redraw(d, ref); });
      return h("label", {class: "bn-check", title: mtip(m)}, box, h("span", {text: `${mname(m)} ${arrow(m)}`}));
    }));
  const since = h("select", {id: "bn-since", "aria-label": "Runs since"}, SINCE.map(([v, t]) => h("option", {value: v, text: t})));
  since.value = ui.since;
  since.addEventListener("change", () => { const was = ui.since; ui.since = since.value; reload(was); });
  const off = h("input", {type: "checkbox", id: "bn-off", checked: ui.showOff});
  off.addEventListener("change", () => {
    ui.showOff = off.checked;
    redraw(d, ref);
    const fold = document.querySelector(".bn-fold");   // this switch opens or closes the list; restore keeps the rest
    if (fold) fold.open = ui.showOff;
  });
  // Show not comparable only when there is a run to show (no switch that does nothing)
  const filters = h("div", {class: "bn-filters", role: "group", "aria-label": "Filters"}, measures,
    h("label", {class: "bn-inline", for: "bn-since"}, "Since", since),
    d.not_comparable.length ? h("label", {class: "bn-check"}, off, `Show not comparable (${d.not_comparable.length})`) : null);
  // The board: the reference rows first (the server's order), each measure's mean and 95 % interval. Each other row
  // (and each run that is not comparable) links its head-to-head with the reference; with more than two rows, Pick
  // and Compare also take any two
  const picking = d.rows.length > 2;
  const pickBtn = picking ? h("button", {type: "button", class: "small"}, "Compare 2 selected") : null;
  if (pickBtn) pickBtn.addEventListener("click", () => {
    const [x, y] = ui.picked.map((k) => d.rows.find((r) => rowKey(r) === k));
    if (x && y) location.hash = compareHref(id, x, y);
    else announce(`Pick two rows to compare (${ui.picked.length} picked).`);
  });
  const withRef = (r) => (refRow && !r.reference ? h("span", {class: "cell-sub"},
    link(compareHref(id, refOf(r), r), "Compare with the reference")) : null);
  const pick = (r) => {
    const box = h("input", {type: "checkbox", checked: ui.picked.includes(rowKey(r)), "aria-label": `Pick ${r.subject} of ${r.run} to compare`});
    box.addEventListener("change", () => {
      ui.picked = box.checked ? [...ui.picked.filter((k) => k !== rowKey(r)), rowKey(r)].slice(-2) : ui.picked.filter((k) => k !== rowKey(r));
      redraw(d, ref);
    });
    return box;
  };
  // The run's own state, and under it its verdict against its baseline (vs approved when that baseline is a run of an
  // approved version). The reference row says so under its run, not here
  const vs = (r) => {
    if (r.reference) return null;
    const a = r.against;
    if (!a) return null;
    return h("span", {class: "bn-vs"}, status(...(VS[a.verdict] || ["unknown", a.verdict])),
      h("span", {class: "cell-sub", text: a.approved && a.approved.length ? "vs approved" : `vs ${refShort(a.run)}`}));
  };
  // One subject on every row (one index on its eval set, one driver over time): the table names the subject on every
  // row, with what it is to the registry (ROLE) and its version; the glance names each row the same way when those
  // tell the rows apart (rolesApart), else by its run (the table's Run cell)
  const oneSubject = new Set([...d.rows, ...d.not_comparable].map((r) => r.subject)).size === 1;
  const byRun = oneSubject && !rolesApart(d.rows);
  // A closed- or open-loop suite's subject is a driver: its words (Alpamayo (1.5) from AlpaGym), its key in the title,
  // and the run whose weights it drove with, which tells two trained drivers apart: its ID's tail (…mhwr1a, as the
  // glance, the Registry and a component's Versions name it), a link to the run with the whole ID in its title. A key
  // with a whole run ID has no break point, so on a phone it would widen the page
  const drives = DRIVER_KINDS.has(d.suite.kind);
  const trained = (x) => (drives ? DRIVER_RUN.exec(String(x)) : null);
  const tailOf = (x) => `…${trained(x)[3].slice(-6)}`;
  const subjectText = (x) => (!drives ? x : `${driverSay(x)}${trained(x) ? ` ${tailOf(x)}` : ""}`);
  const subjectName = (x) => (!drives ? h("code", {class: "bn-name", text: x})
    : h("span", {class: "bn-name", title: x}, driverSay(x),
      trained(x) ? [" ", h("a", {href: runHref("gpu", trained(x)[2], trained(x)[3]), class: "bn-tail",
        title: `${trained(x)[2]}/${trained(x)[3]}`}, tailOf(x))] : null));
  const subjectCell = (r) => h("div", {class: "bn-subject"}, subjectName(r.subject), roleLine(r, d.approved), tags(r.tags));
  // the reference is an approved version's run (its approval, or the live version that a gate's baseline ran)
  const refWord = d.approved.length || d.rows.some((r) => r.reference && r.role === "current") ? "Reference" : "Reference: the newest run";
  // A library row whose driver ran as a plugin in its batch (gates.json graded_by): the tag under its run, no state.
  // Next to it, the renderers of the row's launches when they are not NuRec only (lib/bench.py board renderer): a
  // world-model run is no Policy evidence, as library scenarios render with NuRec
  const runCell = (r) => h("span", {class: "bn-run"}, refLink(r.run, true), h("span", {class: "cell-sub", text: r.date}),
    r.reference ? h("span", {class: "cell-sub bn-ref-word", text: refWord}) : null,
    r.graded_by === "plugin" ? h("span", {class: "cell-sub"}, gradedTag()) : null,
    r.renderer && r.renderer !== "nurec" ? h("span", {class: "cell-sub", text: `renderer ${mask(r.renderer)}`,
      title: "The renderers of this row's launches. A world-model run is no Policy evidence: library scenarios render with NuRec."}) : null);
  const smallRow = (r) => cols.some((m) => (r.values[m.metric] || {}).small_n);
  // N, then a library row's scenarios (Indicative under 10 of them: lib/bench.py) and N small
  const nCell = (r) => (r.n === null || r.n === undefined ? dash() : h("span", {class: "bn-n"}, String(r.n),
    Number.isFinite(r.scenarios) ? h("span", {class: "cell-sub", text: plural(r.scenarios, "scenario")}) : null,
    r.indicative ? indTag() : null,
    smallRow(r) ? h("span", {class: "cell-sub", title: `Fewer than ${MIN_PAIRS} items: read each interval of this row as a rough range only.`,
      text: "N small"}) : null));
  const cw = d.columns || {};
  const headers = [...(picking ? [{t: "Pick", shrink: true}] : []), "Subject", {t: "Run", shrink: true},
    {t: "N", num: true, title: [cw.n, cw.interval].filter(Boolean).join(" ") || null},
    ...cols.map((m) => ({t: `${mname(m)} ${arrow(m)}`, num: true, title: mtip(m)})),
    {t: "State", rest: true, title: [cw.state, cw.reference].filter(Boolean).join(" ") || null}];
  const rowOf = (r, offRow) => [...(picking ? [offRow ? dash() : pick(r)] : []), subjectCell(r),
    runCell(r), nCell(r), ...cols.map((m) => valCell(r.values[m.metric], r.indicative, fmts.get(m.metric), !offRow && clearBest(m, r))),
    h("div", {class: "bn-vs"}, runState(r.state),
      offRow ? h("span", {class: "cell-sub", text: `Not comparable: ${mask(r.why)}`}) : vs(r), withRef(r))];
  const board = d.rows.length ? table(headers, d.rows.map((r) => rowOf(r, false)), {stack: "over"}) : empty(d.reference ? "No comparable run in this window." : "No run of this suite in this window. Pick a longer window in Since.");
  if (d.rows.length) {
    const trs = board.querySelectorAll("tbody tr");
    d.rows.forEach((r, i) => { if (r.reference) trs[i].classList.add("bn-ref"); });
  }
  const offList = d.not_comparable.length ? h("details", {class: "disclosure bn-fold", "data-key": "bench-off", open: ui.showOff},
    h("summary", {text: `Not comparable (${d.not_comparable.length})`}),
    h("p", {class: "note", text: "These runs differ from the reference in a part that is not the subject, so they are " +
      "never ranked with it. Compare with the reference shows which part differs."}),
    ui.showOff ? h("div", {class: "bn-off"}, table(headers, d.not_comparable.map((r) => rowOf(r, true))))
      : h("ul", {class: "bn-why"}, d.not_comparable.map((r) => h("li", {}, refLink(r.run, true), ` ${r.subject}: `, mask(r.why),
        refRow ? [" ", link(compareHref(id, refOf(r), r), "Compare with the reference")] : null))))
    : null;
  const one = d.rows.length > 0 && new Set(d.rows.map((r) => r.subject)).size < 2 && new Set(d.rows.map((r) => r.run)).size < 2;
  const tools = [pickBtn, d.confidential ? null : h("button", {type: "button", class: "small quiet", onclick: () => downloadCsv(d, cols)}, "Download CSV")];
  // The board says what each row is; how to read it is in About this page (the column heads' titles hold the rest)
  const boardSec = section("Board", {id: "bench-board", count: d.rows.length, tools,
    info: d.confidential ? "PhysicalAI-AV data: the values show here and on the workbench only. There is no CSV download." : null},
  board, one ? note("", d.not_comparable.length ? `${plural(d.not_comparable.length, "other run")} ` +
    `${d.not_comparable.length === 1 ? "differs" : "differ"} from the reference in a part that is not the subject ` +
    "(Not comparable, below): run the suite again with the same parts to compare."
    : "Run this suite again, or another subject on it, to compare.") : null,
  glanceOf(d, cols, byRun, fmts, refOf, (r) => (byRun ? refShort(r.run) : subjectText(r.subject)),
    (r) => (oneSubject ? roleSaid(r) : subjectText(r.subject)), told), offList);
  // History: one small chart per measure over the suite's runs, oldest first; the table twin under each
  const runs = [...new Set(d.rows.map((r) => r.run))].sort();
  const hist = cols.length && runs.length > 1 ? h("details", {class: "disclosure bn-history", "data-key": "bench-history"},
    h("summary", {text: "History"}),
    h("p", {class: "note", text: `Each measure over the comparable runs, oldest first. The solid line is ${refRow ? subjectText(refRow.subject) : "the reference subject"}` +
      " with its 95\u00a0% interval as a band; the other subjects are hollow marks."}),
    h("div", {class: "hist-grid"}, cols.map((m) => {
      const f = fmts.get(m.metric) || RAW;
      const pts = d.rows.map((r) => {
        const v = r.values[m.metric] || {};
        return {x: runs.indexOf(r.run), mean: v.mean, lo: v.lower95, hi: v.upper95, main: !!refRow && r.subject === refRow.subject,
          title: `${f.one(v.mean)}${Number.isFinite(v.lower95) ? ` [${f.span(v.lower95, v.upper95)}]` : ""}`,
          foot: `${subjectText(r.subject)}, ${refShort(r.run)} (${r.date})`};
      });
      const chart = historyChart(pts, {label: `${mname(m)} over ${plural(runs.length, "run")}, ${better(m)}`, n: runs.length, fmt: f.one,
        first: (d.rows.find((r) => r.run === runs[0]) || {}).date, last: (d.rows.find((r) => r.run === runs[runs.length - 1]) || {}).date});
      return h("figure", {class: "chart bn-hist"}, h("figcaption", {class: "chart-head"},
        h("h3", {class: "chart-title"}, mcell(m)), h("span", {class: "chart-note", text: better(m)})),
      chart || h("p", {class: "empty-text", text: "No value."}),
      h("details", {class: "chart-table"}, h("summary", {text: "Numbers"}), table([{t: "Run", grow: true}, "Subject", {t: "Mean", num: true},
        {t: "95\u00a0% interval", num: true}, {t: "N", num: true}], [...d.rows].sort((a, b) => a.run.localeCompare(b.run)).map((r) => {
        const v = r.values[m.metric] || {};
        return [h("span", {}, refLink(r.run, true), h("span", {class: "cell-sub", text: r.date})), subjectName(r.subject), f.one(v.mean),
          Number.isFinite(v.lower95) ? `${f.one(v.lower95)} to ${f.one(v.upper95)}` : dash(), v.n === null || v.n === undefined ? dash() : String(v.n)];
      }), {stack: "over"})));
    }))) : null;
  render(crumbs(["Overview", "#/"], ["Benchmarks", "#/bench"], [d.suite.name]),
    pageHeader(d.suite.name, {mono: true, status: [lampGroup("Kind", h("span", {text: cap(d.words)})), d.confidential ? confTag() : null]}),
    resultLine(d, cols, pair),
    h("div", {class: "bn-board"}, filters, boardSec, hist),
    d.truncated ? note("", `Only the newest runs of this suite are on the board: pick a shorter window in Since.`) : null,
    d.notes.length ? h("details", {class: "disclosure", "data-key": "bench-notes"}, h("summary", {text: `Notes (${d.notes.length})`}),
      d.notes.map((t) => note("", mask(t)))) : null);
  renderDetail(dgroup("Suite facts", {}, facts([["Kind", cap(d.words)], ["Suite id", code(d.suite.id)],
    ...d.suite.parts.map(([p, v]) => [cap(p), v ? h("code", {title: v, text: partVal(v)}) : dash()]),
    // the reference in words, the run in the link's title (no whole reference as link text)
    ["Reference", d.reference ? refWords(d.reference, d.approved) : none("No run in this window")],
    ["Data", d.confidential ? confTag() : "Operator data"]])),
  commandsGroup(d.commands));
}

// --- #/bench/<suite>/<ref-a>/<ref-b>[/<subject-a>[/<subject-b>]] -----------------------------------------------------
// A measure's paired result, B against A (the words of the head-to-head's sentence), and the library gate's state when
// B was gated against A
const stateOfMetric = (m) => status(...(CMP[m.state] || ["unknown", cap(String(m.state || "?").toLowerCase())]));
const gateState = (m) => status(...(POLICY[m.policy.state] || ["unknown", cap(String(m.policy.state || "?").toLowerCase())]));
// What the delta points to when there are too few pairs for a state (signed so that better is positive), and B − A as
// the values read (the table's difference column: the measure's own sign)
const leanOf = (m) => {
  const v = (m.delta || {}).mean;
  if (!["INSUFFICIENT_EVIDENCE", "NO_INTERVAL"].includes(m.state) || !Number.isFinite(v)) return null;
  return Math.abs(v) <= 1e-12 ? "Same" : v > 0 ? "B better" : "B worse";
};
const rawDiff = (m) => (Number.isFinite(m.mean_a) && Number.isFinite(m.mean_b) ? m.mean_b - m.mean_a : null);
// The mark of the head-to-head's answer (the sentence is lib/bench.py summary.line)
function verdictKind(s) {
  if (s.worse.length) return "negative";
  if (s.better.length) return "ok";
  return s.too_few.length ? "caution" : "idle";
}
const bandOf = (m) => (m.policy && ["mean_delta", "rate_delta"].includes(m.policy.stat) && Number.isFinite(m.policy.max_drop)
  ? m.policy.max_drop : null);
// The pair of rollout videos of one flip, side by side under the flips table (a page change stops them)
async function playPair(f, slot, btn) {
  btn.disabled = true;
  try {
    const keys = await Promise.all(["a", "b"].map((s) => (f[`videos_${s}`] ? api("/api/flywheel/video", {prefix: f[`videos_${s}`]})
      .then((v) => v.key) : Promise.resolve(null))));
    // Each side's name says its outcome, so the eye goes to the side with the event (pass_to_fail: the event is B's)
    const outcome = (s) => ((f.w === "pass_to_fail") === (s === "b") ? mname(f.m) : "no event");
    const side = (s) => `${s.toUpperCase()} · ${outcome(s)} · ${f[`launch_${s}`] ? `alpasim/${f[`launch_${s}`].slice(0, 10)}…` : "no launch"}`;
    // Both videos: in step under one transport (cams.js: the longer one leads, and the shorter one holds its last
    // frame, where its side stopped), so the moment where B leaves A shows on both at once. One video: it alone
    let player = null, fig;
    if (keys[0] && keys[1]) {
      const set = ["a", "b"].map((s, i) => ({b: "gpu", key: keys[i], cam: s.toUpperCase()}));
      player = camPlayer({word: "rollout", all: true, many: "A and B", name: (c) => side(c.toLowerCase())});
      player.show(set[0], set);
      fig = player.fig;
      fig.setAttribute("aria-label", `Rollouts of ${f.scenario} on both sides, in step`);
    } else {
      fig = h("figure", {class: "bn-pair", "aria-label": `Rollouts of ${f.scenario} on both sides`},
        ["a", "b"].map((s, i) => h("div", {class: "bn-pair-side"}, h("p", {class: "bn-pair-label", text: side(s)}),
          keys[i] ? videoBox(h("video", {src: `/api/object?b=gpu&key=${enc(keys[i])}`, preload: "metadata"}),
            {what: `the rollout of ${s.toUpperCase()}`})
            : h("p", {class: "empty-text", text: "No rollout video."}))));
    }
    slot.replaceChildren(fig, h("div", {class: "actions"}, h("button", {type: "button", class: "small quiet",
      onclick: () => { if (player) player.release(); slot.replaceChildren(); }}, "Close videos")));
    announce(`Showing the rollouts of ${f.scenario} side by side.`);
  } catch (e) { announce(`Could not list the videos: ${mask(e.message || String(e))}`); } finally { btn.disabled = false; }
}
function comparePage(d, sa, sb) {
  const s = d.summary || null;
  // The title names the comparison; the status line says what is compared on each side
  const title = `${d.suite.name}: B against A`;
  // A subject in the board's words (a driver: Alpamayo (1.5); a trained one with its run's tail, …hwr1a, as the
  // board's At a glance names it), its key in the title
  const subjectOf = (x) => {
    if (!DRIVER_KINDS.has(d.kind)) return code(x);
    const run = DRIVER_RUN.exec(String(x));
    return h("span", {class: "bn-name", title: x}, tailWhole(`${driverSay(x)}${run ? ` …${run[3].slice(-6)}` : ""}`));
  };
  const what = sa && sb && sa !== sb ? ["A ", subjectOf(sa), ", B ", subjectOf(sb)]
    : sa ? ["The same subject on both sides: ", subjectOf(sa)] : "Every subject that ran in both";
  const strip = h("ul", {class: "bn-strip", "aria-label": "Is the comparison fair?"}, d.strip.map((x) => h("li", {},
    status(x.kind, x.part), h("span", {class: "bn-strip-word", text: mask(x.word)}))));
  // The answer first: the sentence of the states with its mark, then what too few pairs point to
  const answer = h("div", {class: "bn-verdict"},
    status(!d.comparable ? "negative" : s ? verdictKind(s) : "idle",
      !d.comparable ? `Not a fair comparison: ${mask(d.line).replace(/^not comparable: /, "")}.` : s ? s.line : "No result."),
    d.comparable && s && s.lean ? h("p", {class: "bn-verdict-lean", text: s.lean}) : null);
  // Who is A and who is B, side by side: newer or older, when, what ran and how it ended. The subject with what it is
  // to the registry, as its board row says it (the server's role: Approved · current with its version, Candidate ·
  // next with its upgrade)
  const role = (w) => (d.newer ? (d.newer === w ? "The newer run" : "The older run") : "One run, two subjects");
  const sideBlock = (w) => h("div", {class: "bn-side"}, h("h3", {class: "bn-side-head"},
    h("span", {class: "bn-side-tag", text: w.toUpperCase()}), h("span", {text: role(w)})),
  h("dl", {class: "bn-side-kv"}, [["Run", refLink(d[w].ref, true)], ["Started", d[w].started || dash()],
    ["Subject", h("div", {class: "bn-subject"}, d[w].subject ? subjectOf(d[w].subject) : "Each common subject", roleLine(d[w], null))],
    ["N", d[w].n === null || d[w].n === undefined ? dash() : `${d[w].n} ${s ? s.items : ""}`.trim()],
    ["State", d[w].state ? runState(d[w].state) : dash()]].flatMap(([k, v]) => [h("dt", {text: k}), h("dd", {}, v)])));
  const sides = h("div", {class: "bn-sides", role: "group", "aria-label": "The two sides"}, sideBlock("a"), sideBlock("b"));
  const head = [crumbs(["Overview", "#/"], ["Benchmarks", "#/bench"], [d.suite.name, `#/bench/${enc(d.suite.id)}`], ["Head-to-head"]),
    pageHeader(title, {status: [status(d.comparable ? "ok" : "negative", d.comparable ? "Comparable" : "Not comparable"),
      d.confidential ? confTag() : null], context: h("span", {}, what)}),
    answer, sides,
    section("Is the comparison fair?", {id: "bench-strip", info: "Comparable runs are of one suite and, from runs diff, of one " +
      "evaluation set, metric contract and instance type. The harness may differ only when the subject is the same on both " +
      "sides: then it is the change that is compared."}, strip)];
  // The panel: the suite and the data (A and B are in the view), and the same reads for a terminal
  const cmds = commandsGroup(d.commands);
  const detail = () => renderDetail(dgroup("Head-to-head facts", {}, facts([
    ["Suite", link(`#/bench/${enc(d.suite.id)}`, d.suite.name)], ["Kind", cap(KIND_LABEL[d.kind] || d.kind || "-")],
    ["Data", d.confidential ? confTag() : "Operator data"]])), cmds);
  const notes = d.notes.length ? h("details", {class: "disclosure", "data-key": "bench-notes"}, h("summary", {text: `Notes (${d.notes.length})`}),
    d.notes.map((t) => note("", mask(t)))) : null;
  if (!d.comparable) {
    render(...head, notes);
    detail();
    return;
  }
  // Measures: one row per measure with both values, B − A and the result in words; the chart under it is the same
  // gains at a glance (its own scale per row, better to the right; the tolerance, the library's max_drop, shaded)
  const items = d.metrics.filter((m) => m.pairs !== null && m.pairs !== undefined);
  const dl = (m) => m.delta || {};
  const interval = (m) => (m.pairs >= MIN_PAIRS && Number.isFinite(dl(m).lower95)
    ? `95 % interval of the gain: ${signed(dl(m).lower95)} to ${signed(dl(m).upper95)}` : null);
  // A result with a state says it (B better, B worse, no clear difference) with its interval; too few pairs (or one
  // value per run) lead with which way the values point, and the state word goes under it
  const items0 = s ? s.items : "items";
  const resultCell = (m) => {
    const lean = leanOf(m);
    const st = stateOfMetric(m);
    const k = st.className.match(/is-(\w+)/)[1];
    return h("div", {class: "bn-vs"}, lean ? status(k, lean) : st,
      m.policy ? h("span", {class: "cell-sub bn-gate"}, `${cap(m.policy.tier)} gate:`, gateState(m)) : null,
      Number.isFinite(m.scenarios) && m.pairs ? h("span", {class: "cell-sub", text: `${plural(m.pairs, "pair")} over ${plural(m.scenarios, "scenario")}`}) : null,
      m.indicative && !lean ? indTag() : null,
      lean ? h("span", {class: "cell-sub", text: m.state === "NO_INTERVAL" ? "One value per run: no interval"
        : `Too few ${items0} to be sure (${m.pairs} of ${MIN_PAIRS})`}) : null,
      interval(m) ? h("span", {class: "cell-sub", text: interval(m)}) : null);
  };
  // An event rate's side (lib/bench.py rate of pairs.evaluate): its value, then k of n pairs and its Wilson 95 %
  // interval under it; any other measure: its value
  const sideCell = (m, w, v) => {
    const r = m.rate || {};
    const k = (r.k || {})[w];
    const ci = (r.wilson || {})[w] || [];
    return Number.isFinite(k) && Number.isFinite(ci[0]) ? h("span", {class: "bn-cell"}, h("span", {class: "bn-mean"}, fmtVal(v)),
      h("span", {class: "bn-ci", text: `${k} of ${r.n}`}), h("span", {class: "bn-ci", text: `${fmtVal(ci[0])}–${fmtVal(ci[1])}`}))
      : fmtVal(v);
  };
  const measureCell = (m) => h("div", {class: "bn-subject"}, mcell(m),
    h("span", {class: "cell-sub bn-dir", text: `${cap(better(m))}${m.subject ? ` · ${m.subject}` : ""}`}));
  const measures = table([{t: "Measure", title: "Hover over a measure for what it means."}, {t: "A", num: true}, {t: "B", num: true},
    {t: "B − A", num: true, title: "B's value minus A's, in the measure's own unit."},
    {t: "Result", rest: true, title: `B against A over the same items. A result needs at least ${MIN_PAIRS} pairs; with fewer, the row says which way the values point.`}],
  d.metrics.map((m) => [measureCell(m), sideCell(m, "baseline", m.mean_a), sideCell(m, "candidate", m.mean_b),
    signed(rawDiff(m)), resultCell(m)]));
  const width = (m) => (m.bounds && Number.isFinite(m.bounds[0]) && Number.isFinite(m.bounds[1]) ? m.bounds[1] - m.bounds[0] : null);
  // A gain that is a result (B better, B worse) has its mark and interval in the ok or the text ink, as the board's
  // glance colours a row against its reference; beside it the word of its Result cell (the lean with too few pairs)
  const gainVs = (m) => ({BETTER: VS_REF.better, WORSE: VS_REF.worse})[m.state] || null;
  const deltaRows = dotRows(items.map((m) => ({label: mname(m), sub: m.policy ? m.policy.tier : null, mean: dl(m).mean,
    lo: m.pairs >= MIN_PAIRS ? dl(m).lower95 : null, hi: m.pairs >= MIN_PAIRS ? dl(m).upper95 : null, band: bandOf(m),
    width: width(m), undrawn: m.state === "NO_INTERVAL" ? "One value per run: not drawn" : "Too few pairs to draw",
    cls: gainVs(m) ? gainVs(m)[0] : null,
    state: h("span", {class: `vs-word ${gainVs(m) ? gainVs(m)[0] : "vs-even"}`, text: leanOf(m) || (CMP[m.state] || [null, ""])[1]}),
    say: `${mname(m)}: gain ${signed(dl(m).mean)}${interval(m) ? `, ${interval(m)}` : ""}, ${plural(m.pairs, "pair")}, ` +
      `${stateOfMetric(m).textContent}`,
    tip: [`Gain ${signed(dl(m).mean)}`, [[null, `A ${fmtVal(m.mean_a)}, B ${fmtVal(m.mean_b)}`], [null, plural(m.pairs, "pair")]],
      `${mname(m)}, ${better(m)}${bandOf(m) !== null ? `, tolerance ${fmtVal(bandOf(m))}` : ""}`]})),
  {label: "The gain of B over A per measure, better to the right"});
  const pairsWord = s && s.pairs ? `${s.pairs} ${s.items} on both sides` : null;
  const deltas = section("Measures", {id: "bench-deltas", count: d.metrics.length, note: pairsWord,
    info: ["A and B are each run's mean over the same items. B − A is the plain difference; the result reads it with the " +
      "measure's direction, so a lower value is better where lower is better.", "A result (B better, B worse, no clear " +
      `difference) comes from the 95 % interval of the paired gain and needs at least ${MIN_PAIRS} pairs. The chart ` +
      "shows each gain on its own scale, better to the right: its interval, or with too few pairs the measure's whole " +
      "range (a gain without a known range is not drawn). The shaded part left of 0 is the library's tolerance " +
      "(max_drop) when B was gated against A."]},
  measures, deltaRows ? h("figure", {class: "chart bn-glance"}, h("figcaption", {class: "chart-head"},
    h("h3", {class: "chart-title", text: "At a glance"})),
  deltaRows, h("p", {class: "chart-legend"}, h("span", {class: "key"}, h("span", {class: "key-dot"}), "the gain of B over A"),
    items.some(gainVs) ? [h("span", {class: "key"}, h("span", {class: "key-dot vs-better"}), "B better"),
      h("span", {class: "key"}, h("span", {class: "key-dot vs-worse"}), "B worse")] : null,
    // the interval only when a row draws one (enough pairs)
    items.some(interval) ? h("span", {class: "key"}, h("span", {class: "key-ci"}), "its 95 % interval") : null,
    items.some((m) => Number.isFinite(bandOf(m)) && bandOf(m) > 0)
      ? h("span", {class: "key"}, h("span", {class: "key-band"}), "the drop that the gate allows") : null)) : null);
  // By condition: the same rows per ODD tag (risk transfer: worse in one condition while the mean stays flat)
  const odd = items.filter((m) => (m.by_condition || []).length);
  const cond = odd.length ? section("By condition (ODD)", {id: "bench-odd", count: odd.length, info: "Each measure's paired " +
    "delta in each ODD tag of the library's scenarios, with its pairs and the flips in that tag, on one scale per " +
    "measure so that the tags compare. Fewer than 10 pairs draw no interval."},
  odd.map((m) => h("div", {class: "bn-odd"}, h("h3", {class: "fw-sub-head"}, mcell(m), ` ${better(m)}`),
    dotRows(m.by_condition.map((c) => ({label: c.odd, sub: c.pairs < MIN_PAIRS ? "n < 10" : `n ${c.pairs}`, mean: (c.delta || {}).mean,
      lo: c.pairs >= MIN_PAIRS ? (c.delta || {}).lower95 : null, hi: c.pairs >= MIN_PAIRS ? (c.delta || {}).upper95 : null,
      width: width(m), undrawn: "Too few pairs to draw", state: c.flips ? h("span", {class: "cell-sub", text: plural(c.flips, "flip")}) : null,
      say: `${c.odd}: delta ${signed((c.delta || {}).mean)}, ${plural(c.pairs, "pair")}, ${plural(c.flips, "flip")}`,
      tip: [`Δ ${signed((c.delta || {}).mean)}`, [[null, plural(c.pairs, "pair")], [null, plural(c.flips, "flip")]], `${mname(m)}, ${c.odd}`]})),
    {label: `${mname(m)} by ODD tag`, shared: true}),
    h("details", {class: "chart-table"}, h("summary", {text: "Numbers"}), table([{t: "ODD tag", grow: true}, {t: "Pairs", num: true}, {t: "Δ", num: true},
      {t: "95\u00a0% interval", num: true}, {t: "Flips", num: true}], m.by_condition.map((c) => [code(c.odd), String(c.pairs),
      signed((c.delta || {}).mean), c.pairs >= MIN_PAIRS && Number.isFinite((c.delta || {}).lower95)
        ? `${signed(c.delta.lower95)} to ${signed(c.delta.upper95)}` : dash(), String(c.flips)])))))) : null;
  // Flips: each item whose event changed, with both rollouts side by side on demand
  const flips = items.flatMap((m) => ["pass_to_fail", "fail_to_pass"].flatMap((w) => ((m.flips || {})[w] || []).map((f) => ({...f, metric: m.metric, m, w}))));
  const slot = h("div", {class: "bn-pair-slot"});
  const flipSec = items.some((m) => m.flips) ? section("Flips", {id: "bench-flips", count: flips.length, info: "An event " +
    "metric's items with no event on one side and an event on the other (A: the first run). Play shows both rollouts side by side."},
  flips.length ? table([{t: "Scenario", grow: true}, "ODD", "A", "B", "Metric", "Subject", {t: "Rollouts", act: true}], flips.map((f) => {
    const btn = h("button", {type: "button", class: "small quiet", disabled: !f.videos_a && !f.videos_b,
      "aria-label": `Play the rollouts of ${f.scenario} on both sides`}, "Play A and B");
    btn.addEventListener("click", () => playPair(f, slot, btn));
    const [a, b] = f.w === "pass_to_fail" ? [status("ok", "No event"), status("negative", "Event")] : [status("negative", "Event"), status("ok", "No event")];
    return [h("span", {}, code(f.scenario), h("span", {class: "cell-sub bn-flip-at", text: `repeat ${f.repeat}, rollout ${f.rollout}`})),
      f.odd.length ? h("span", {class: "mono", text: f.odd.join(", ")}) : dash(), a, b, mcell(f.m), code(f.driver), btn];
  })) : empty("No flips: every item has the same outcome on both sides."), slot) : null;
  // Time and compute: A and B as two figures each (a pair of stats, not a chart); only when a record holds one of them
  const recorded = ["duration_s", "instance_type", "gpus"].some((k) => d.a[k] || d.b[k]);
  const time = recorded ? section("Time and compute", {id: "bench-time"}, table([{t: "", grow: true}, "A", "B"],
    [["Wall time", dur(d.a.duration_s) || dash(), dur(d.b.duration_s) || dash()],
      ["Instance type", d.a.instance_type ? code(d.a.instance_type) : dash(), d.b.instance_type ? code(d.b.instance_type) : dash()],
      ["GPUs", d.a.gpus ? String(d.a.gpus) : dash(), d.b.gpus ? String(d.b.gpus) : dash()]])) : null;
  // On this page only when there is more than the measures to jump to
  const jumps = [["Measures", deltas], ["By condition", cond], ["Flips", flipSec, flips.length], ["Time", time]];
  render(...head, jumps.filter(([, el]) => el).length > 1 ? jumpRow(jumps) : null, deltas, cond, flipSec, time, notes);
  detail();
}

// The routes: #/bench, #/bench/<suite>, #/bench/<suite>/<ref-a>/<ref-b>[/<subject-a>[/<subject-b>]]
async function viewBench(rest) {
  const [suite, a, b, sa, sb] = rest;
  if (!suite) {
    const d = await api("/api/bench");
    THRESHOLDS_SAY = d.thresholds_say || {};
    suitesPage(d);
  } else if (!a) {
    const ui = BOARD_UI.get(suite);
    boardPage(await api("/api/bench/board", {suite, since: sinceDate(ui ? ui.since : "")}), suite);
  } else comparePage(await api("/api/bench/compare", {run_a: a, run_b: b || "", subject_a: sa || "", subject_b: sb || sa || ""}), sa, sb || sa);
}

export {viewBench};

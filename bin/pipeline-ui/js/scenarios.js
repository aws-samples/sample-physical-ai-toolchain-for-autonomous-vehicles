// Scenarios (#/scenarios): the runs of `pai scenario preview` (pipeline_cli/ui/app_scenarios.py). Values go in as
// text, and through mask when they can hold a bucket name or account ID; Copy keeps the spec as written. The page
// starts nothing, also with --operate.
import {h, enc, mask, link, code, plural, none, status, statusPill, runHref, listJoin} from "./dom.js";
import {api, CONFIG, stepOfDir} from "./api.js";
import {render, section, dgroup, renderDetail, facts, factsPanel, note, empty, crumbs, pageHeader, table, idLink, fitName,
  commandsGroup, nextCmd, confTag, lampGroup, jumpRow, whenCell, stageWord, copyButton} from "./parts.js";
import {camPlayer} from "./cams.js";
import {again} from "./router.js";

const LIST = "#/scenarios";
const sceneHref = (id) => `${LIST}/${enc(id)}`;
const objUrl = (key) => `/api/object?b=gpu&key=${enc(key)}`;
const VIEWS = [["front", "Front camera"], ["depth", "Front depth"], ["seg", "Front segmentation"], ["bev", "Bird's-eye view"]];
const VIEW_NAME = Object.fromEntries(VIEWS);
const VIA = {parent: "Reads this preview", openscenario: "Runs its scenario.xosc"};
const metres = (x) => (x === null || x === undefined ? null : `${x.toFixed(2)} m`);
const scSecs = (x) => (x === null || x === undefined ? null : `${x.toFixed(2)} s`);
// The words of `pai scenario show`. The videos' Ego brakes; the verdict's Ego keeps its path and speed. A
// PhysicalAI-AV preview has the flags only
const SC_REFUSED = "Transfer and route b refuse this preview: change the spec and preview it again";
function videosWords(x) {
  if (!x) return null;
  if (!x.shown) return `Made before the videos' Ego brakes. ${SC_REFUSED}.`;
  if (!("t_brake_s" in x)) return x.clean ? "No crash" : `A crash. ${SC_REFUSED}.`;
  const brakes = x.t_brake_s === null ? "The Ego does not brake" : `The Ego brakes at ${scSecs(x.t_brake_s)}`;
  if (!x.clean) {
    return `${brakes} and still meets ${x.collision ? mask(x.collision) : "an actor"}` +
      `${x.t_collision_s === null ? "" : ` at ${scSecs(x.t_collision_s)}`}. ${SC_REFUSED}.`;
  }
  return `${brakes}${x.min_gap_m === null ? "" : `; min gap ${metres(x.min_gap_m)}`}; no crash`;
}
// d.next: lib.scenario.next_steps
const takes = (d) => (d.next.length ? `Yes: ${listJoin(d.next.map((x) => x.run))} can take it` : "Yes");

// An ended preview with no verdict made nothing to keep: a caution, as on its run page (read_scenario)
const noVerdict = (st) => (String(st || "").toUpperCase() === "SUCCEEDED" ? status("caution", "No verdict") : null);
// As the run page's outcome lamp; before a verdict, the run's state
function verdictCell(r) {
  if (r.verdict) return h("span", {class: "sc-verdict"}, status(r.verdict.kind, r.verdict.word));
  return noVerdict(r.status) || statusPill(r.status);
}

function listPage(d) {
  const rs = d.runs;
  const kept = rs.filter((r) => r.keep).length;
  const rows = rs.map((r) => [
    h("div", {class: "sc-name"}, r.name ? link(sceneHref(r.run_id), mask(r.name)) : idLink(sceneHref(r.run_id), r.run_id),
      r.description ? h("span", {class: "cell-sub", text: mask(r.description)}) : null, r.confidential ? confTag() : null),
    verdictCell(r), r.kind_word || none("—"), r.route_word || none("—"), whenCell(r.time)]);
  const list = section("Preview runs", {id: "sc-runs", count: rs.length,
    info: "Each run of pai scenario preview: a schematic render of a compiled scenario on CPU, and its verdict. A run " +
      "is kept when the expected situation happened (met, close call or collision); a missed one is not."},
  table([{t: "Scenario", rest: true}, "Verdict", "Expect", {t: "Route", cls: "narrow-hide"}, {t: "When", shrink: true, title: "In UTC"}],
    rows, {stack: "over"}),
  d.more ? note("", [`${plural(d.more, "older run")} not listed: `, link("#/dir/gpu/scenario", "all preview runs"), "."]) : null);
  render(crumbs(["Overview", "#/"], ["Scenarios"]),
    // the counts are in the Scenario facts
    pageHeader("Scenarios", {status: rs.length ? null : status("idle", "No preview yet")}),
    rs.length ? list : empty("No scenario preview runs yet. Write a spec with the pai-scenario skill, compile it, then " +
      "preview it: the commands are in the panel.", nextCmd(null, d.commands.map((c) => c[1]))));
  renderDetail(factsPanel("Scenario facts", [["Preview runs", String(rs.length + (d.more || 0))], ["Kept", String(kept)],
    ["Folder", code("runs/stage=scenario/")], ["Guide", code("docs/scenario-builder.md")]]),
  commandsGroup(d.commands));
}

// The poster goes beside the verdict
function mediaSection(d) {
  const m = d.media;
  const set = VIEWS.filter(([k]) => m[k]).map(([k]) => ({b: "gpu", key: m[k], cam: k}));
  if (!set.length) {
    return section("Preview", {id: "sc-media"}, empty(d.verdict || d.ended ? "This preview has no video." : "No video yet: the preview " +
      "writes its videos with its verdict."));
  }
  const player = camPlayer({word: "preview", unit: "Views", many: "the chosen views", start: ["front", "bev"],
    name: (c) => VIEW_NAME[c] || c, aria: () => `Preview video of ${d.scenario ? d.scenario.name : d.run_id}`});
  player.show(set[0], set.length > 1 ? set : null);
  // The look goes to Cosmos only: say so under the render that lacks it
  const look = d.effects.find((x) => x.key === "look");
  return section("Preview", {id: "sc-media", info: "A schematic render: boxes on the lanes of the compiled map, seen from " +
    "the Ego's front camera and from above. It shows where the actors drive, not how the scene looks. The Ego brakes " +
    "for an actor ahead (Videos under Verdict says when, and what it still meets). The " +
    "depth and segmentation videos are the same camera, as the control inputs of Cosmos (Transfer 2.5)."}, player.fig,
  look ? note("", `The look (${mask(look.value)}) is not in this render: it goes into the Cosmos prompt of a Transfer.`) : null);
}

function verdictSection(d) {
  const v = d.verdict;
  if (!v) {
    return section("Verdict", {id: "sc-verdict"}, empty(String(d.status || "").toUpperCase() === "SUCCEEDED"
      ? "preview/verdict.json does not read. pai scenario show checks the run's files." : "No verdict yet."));
  }
  const starts = v.event_starts.length || v.missed_events.length ? table(["Event", {t: "Starts at", num: true}],
    [...v.event_starts.map(([n, t]) => [mask(n), scSecs(t)]), ...v.missed_events.map((n) => [mask(n), status("negative", "Never started")])])
    : null;
  const poster = d.media.poster ? h("figure", {class: "sc-poster"}, h("img", {src: objUrl(d.media.poster), loading: "lazy",
    alt: `A still of the preview of ${d.scenario ? d.scenario.name : d.run_id}`}), h("figcaption", {text: "Poster"})) : null;
  return section("Verdict", {id: "sc-verdict", status: status(d.outcome.kind, d.outcome.word),
    info: "What the preview measured from the Ego's front bumper to the actors in its lane: met when the expected " +
      "situation happened, close call below the spec's TTC or gap, collision when the boxes overlap, missed when an " +
      "event never started or the situation did not happen. The label and the numbers measure an Ego that keeps its " +
      "path and speed whatever the actors do, so they show how close the situation comes; the videos and the poster " +
      "show an Ego that brakes, and Videos says what it met."},
  h("div", {class: "sc-verdict-body"},
    h("div", {class: "sc-verdict-facts"}, v.reason ? h("p", {class: "sc-reason", text: mask(v.reason)}) : null,
      // not kept: its Commands lines run it as it is, so say what to do first
      facts([["Kept", v.keep ? takes(d) : "No: the expected situation did not happen. Change the spec and preview it again."],
        ["Expect", v.kind_word], ["Min gap", metres(v.min_gap_m)],
        ["Min TTC", v.min_ttc_s === null ? null : `${scSecs(v.min_ttc_s)}${v.t_min_ttc_s === null ? "" : ` at ${scSecs(v.t_min_ttc_s)}`}`],
        ["Window", v.window_s ? `${scSecs(v.window_s[0])} to ${scSecs(v.window_s[1])}${v.fps ? `, ${v.fps} frames per second` : ""}` : null],
        ["Videos", videosWords(d.videos)]]),
      starts),
    poster));
}

function effectsSection(d) {
  const xs = d.effects;
  if (!xs.length) return null;
  return section("What each part does", {id: "sc-effects",
    info: "The effect of each part of the spec, from the field table of pai scenario templates --json: esmini acts " +
      "on it, only the preview uses it, it goes into the Cosmos prompt, the verdict measures it, or the record keeps it."},
  table(["Part", {t: "Holds", rest: true}, "Effect", {t: "What it means", rest: true}],
    xs.map((x) => [x.part, mask(x.value), x.effect, x.words]), {stack: "over"}));
}

function specSection(d) {
  const s = d.spec;
  if (!s) return null;
  return section("Spec", {id: "sc-spec", tools: copyButton(s.text, "Copy", "Copy the spec"),
    info: "The scenario.yaml that the preview compiled, as given (input/ of the run folder)."},
  h("pre", {class: "sc-spec", tabindex: "0", "aria-label": "scenario.yaml", text: mask(s.text)}),
  s.truncated ? note("", ["The spec is longer than the page shows: ", link(`#/browse/gpu/${enc(`${d.prefix}input/`)}`, "read it in Files"), "."])
    : null);
}

// The stations of the runs, in station order
function childrenTitle(cs) {
  const steps = cs.map((c) => stepOfDir("gpu", c.dir));
  if (!steps.every(Boolean)) return "Runs made from it";
  const names = CONFIG.steps.filter((s) => steps.includes(s)).map((s, i) => (i ? s.title.toLowerCase() : s.title));
  return `${listJoin(names)} runs`;
}

// No section without runs: Kept and Commands say which runs can take it
function childrenSection(d) {
  const cs = d.children;
  if (!cs.length) return null;
  return section(childrenTitle(cs), {id: "sc-children", count: cs.length,
    info: "The runs whose record names this preview (a Transfer of its front video, a Cosmos 3 run of route b), and the " +
      "AlpaSim runs of its compiled scenario.xosc."},
  table(["Step", {t: "Run", grow: true}, "Status", {t: "How", cls: "narrow-hide"}, {t: "When", shrink: true, title: "In UTC"}],
    cs.map((c) => [stageWord(c.dir), idLink(runHref("gpu", c.dir, c.run_id), c.run_id), statusPill(c.status), VIA[c.via] || "",
      whenCell(c.time)]), {stack: "over"}));
}

// As pai scenario show's WARN: a next line of a preview not kept runs it as it is
const nextSay = (d, x) => (d.verdict && !d.verdict.keep ? `Not kept: this line runs the preview as it is. ${x.say}` : x.say);

function mapFact(m) {
  if (!m) return null;
  if (m.kind === "scene") return ["NuRec scene ", idLink(runHref("gpu", "nurec", m.run_id), m.run_id)];
  return m.kind === "template" ? ["Template ", code(m.say)] : m.kind === "xodr" ? fitName(mask(m.say)) : mask(m.say);
}

function runPage(d) {
  const r = d.scenario, v = d.verdict, name = r ? r.name : d.run_id;
  // The next lines lead Commands (the panel), with no section of their own
  const parts = [mediaSection(d), verdictSection(d), childrenSection(d), effectsSection(d), specSection(d)];
  const ids = [["Preview", "sc-media"], ["Verdict", "sc-verdict"],
    [d.children.length ? childrenTitle(d.children) : null, "sc-children"], ["What each part does", "sc-effects"], ["Spec", "sc-spec"]];
  const shown = parts.filter(Boolean);
  render(crumbs(["Overview", "#/"], ["Scenarios", LIST], [name]),
    pageHeader(mask(name), {label: "Preview actions", sub: r ? fitName(d.run_id) : null,
      status: [lampGroup("Verdict", v ? status(d.outcome.kind, d.outcome.word) : noVerdict(d.status) || status("unknown", "No verdict")),
        lampGroup("Run", statusPill(d.status)), d.confidential ? confTag() : null],
      context: r && r.description ? mask(r.description) : null,
      links: [link(runHref("gpu", "scenario", d.run_id), "Run page", "btn small")]}),
    jumpRow(ids.map(([label, id]) => [label, shown.find((x) => x.id === id)])), ...shown);
  const src = r && r.source && (r.source.author || r.source.model) ? listJoin([r.source.author, r.source.model].filter(Boolean)) : null;
  // no status: the header's Run lamp has it
  renderDetail(factsPanel("Preview facts", [["Run", idLink(runHref("gpu", "scenario", d.run_id), d.run_id)],
    ["Route", r ? r.route_word : null], ["Map", r ? mapFact(r.map) : null],
    ["Actors", r && r.actors.length ? listJoin(r.actors.map((a) => mask(a.name))) : null],
    ["Written by", src ? mask(src) : null], ["Folder", fitName(d.prefix, mask(`${d.bucket_uri}${d.prefix}`))]]),
  dgroup("Files", {}, h("div", {class: "links"}, link(`#/browse/gpu/${enc(d.prefix)}`, "The run folder"),
    link(`#/browse/gpu/${enc(`${d.prefix}preview/`)}`, "The preview files"))),
  commandsGroup([...d.next.map((x) => [nextSay(d, x), x.cmd]), ...d.commands]));
}

// A preview reads again until it ends. A playing video holds the redraw (router.js mediaInUse)
async function viewScenarios(rest) {
  if (rest[0]) {
    const d = await api("/api/scenario", {id: rest[0]});
    runPage(d);
    if (!d.ended) again(15000);
  } else {
    const d = await api("/api/scenarios");
    listPage(d);
    if (d.runs.some((r) => !r.ended)) again(15000);
  }
}

export {viewScenarios};

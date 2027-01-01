// An AlpaSim run's rollout steps (launch alpasim --keep-steps, scripts/flywheel/rollout_steps.py). A scene from
// NVIDIA or PhysicalAI-AV shows the counts only: the server refuses the rest.
import {h, svg, enc, mask, maskErr, code, plural, none, dash, status, sentence} from "./dom.js";
import {api} from "./api.js";
import {section, table, kv, note, errorBox, loading, fitName, fitIds} from "./parts.js";

// Run ID → the open rollout [clipgt_id, rollout_id]: a redraw opens it again
const STEPS_OPEN = new Map();
// The address last scrolled to: the page scrolls once per address, not at each redraw
let LANDED = "";
window.addEventListener("hashchange", () => { LANDED = ""; });
// Kept reads of an ended run's steps/ (they do not change): a redraw draws from them at once, because a loading line
// would shrink and move the page. STEP_AT keeps the shown step
const KEEP_READS = 4;
const STEPS_READ = new Map(), ROLLOUT_READ = new Map(), STEP_AT = new Map();
const rolloutKey = (id, r) => `${id}|${r.clipgt_id}|${r.rollout_id}`;
// fn() once el is in the page, for 2 s at most. A timer: a hidden tab runs no animation frame
const whenIn = (el, fn, n = 0) => (el.isConnected ? fn() : n < 120 ? setTimeout(() => whenIn(el, fn, n + 1), 16) : null);
const remember = (m, k, v) => { m.delete(k); m.set(k, v); while (m.size > KEEP_READS) m.delete(m.keys().next().value); };
const keptSteps = (rj) => Array.isArray(rj && rj.outputs) && rj.outputs.some((o) => o && o.name === "rollout_steps");
const askedSteps = (rj) => !!(rj && rj.request && rj.request.params && rj.request.params.KEEP_STEPS === "1");
const stepNum = (v) => (typeof v === "number" ? String(v) : dash());
const framesCell = (r) => {
  const more = [r.frames_skipped ? `${r.frames_skipped} skipped` : null, r.frames_duplicate ? `${r.frames_duplicate} repeated` : null]
    .filter(Boolean);
  return more.length ? [stepNum(r.frames), h("span", {class: "cell-sub", text: more.join(", ")})] : stepNum(r.frames);
};
const posesCell = (r) => {
  const xs = [[r.ego_poses, "ego"], [r.logged_poses, "recorded"]].filter(([n]) => typeof n === "number");
  return xs.length ? xs.map(([n, w]) => `${n} ${w}`).join(", ") : dash();
};
const rolloutName = (r) => `${r.clipgt_id}/${r.rollout_id}`;
// No is the usual case, not a pass, so it gets no mark. long: the rollout's facts spell it out
const modelWord = (v, long) => (v === true ? status("caution", "Yes: the export refuses it")
  : v === false ? h("span", {text: long ? "No (estimated frame = true frame)" : "No"}) : status("unknown", "Not known"));
const warmWord = (v) => (v === true ? status("caution", "Warm-up: the runtime drops this plan")
  : v === false ? status("ok", "The plan drives") : status("unknown", "Warm-up not known"));
const stPoints = (ps) => (ps || []).map(([x, y]) => `${x},${-y}`).join(" ");

// North up: the local frame's y goes upwards. Strokes keep their width at any zoom (CSS non-scaling-stroke)
// A scale bar's length in metres: 1, 2 or 5 times a power of ten
const niceLen = (v) => {
  const p = 10 ** Math.floor(Math.log10(v)), m = v / p;
  return Number(((m >= 5 ? 5 : m >= 2 ? 2 : 1) * p).toPrecision(1));
};
function stPlot(x) {
  const all = [...x.logged, ...x.ego];
  if (!all.length) return {el: note("", "This rollout has no recorded path and no ego pose to draw."), draw: () => {}, scale: null};
  // The box holds every step's route and plan too (a route out of it hides where it leads), at the plot's 4:3 so the
  // scale bar sits in its corner
  const pts = [...all, ...x.steps.flatMap((s) => [...(s.route || []), ...(s.plan || [])])];
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const pad = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 10) * 0.08;
  let [x0, x1, y0, y1] = [Math.min(...xs) - pad, Math.max(...xs) + pad, Math.min(...ys) - pad, Math.max(...ys) + pad];
  const grow = Math.max(x1 - x0, (y1 - y0) * 4 / 3);
  [x0, x1] = [(x0 + x1 - grow) / 2, (x0 + x1 + grow) / 2];
  [y0, y1] = [(y0 + y1 - grow * 3 / 4) / 2, (y0 + y1 + grow * 3 / 4) / 2];
  const w = x1 - x0, hgt = y1 - y0;
  const line = (ps, cls) => svg("polyline", {class: cls, points: stPoints(ps)});
  const routeLine = line([], "st-route"), planLine = line([], "st-plan");
  const dot = svg("circle", {class: "st-at", r: w / 120, cx: 0, cy: 0, visibility: "hidden"});
  // The scale bar, bottom left
  const len = niceLen(w / 5), bx = x0 + w * 0.04, by = -y0 - hgt * 0.06, tick = hgt * 0.03;
  const bar = svg("polyline", {class: "st-scale", points: `${bx},${by - tick} ${bx},${by} ${bx + len},${by} ${bx + len},${by - tick}`});
  const el = svg("svg", {class: "st-plot", viewBox: `${x0} ${-y1} ${w} ${hgt}`, role: "img",
    "aria-label": `The recorded path, the ego path, and the route and plan of the shown step; the bar is ${len} m`},
  line(x.logged, "st-logged"), line(x.ego, "st-ego"), routeLine, planLine, dot, bar);
  const draw = (s) => {
    routeLine.setAttribute("points", stPoints(s.route));
    planLine.setAttribute("points", stPoints(s.plan));
    if (s.at) { dot.setAttribute("cx", s.at[0]); dot.setAttribute("cy", -s.at[1]); dot.setAttribute("visibility", "visible"); }
    else dot.setAttribute("visibility", "hidden");
  };
  return {el, draw, scale: len};
}
const STEP_KEYS = [["st-logged", "Recorded path (where the ego drove in the recording)"], ["st-ego", "Ego path (the poses the driver got)"],
  ["st-route", "Route of this step"], ["st-plan", "Plan of this step"], ["st-at", "Ego at this step"]];
const stepsLegend = (scale) => h("ul", {class: "st-legend"}, [...STEP_KEYS, ...(scale ? [["st-scale", `Scale bar: ${scale} m`]] : [])]
  .map(([cls, text]) => h("li", {}, h("span", {class: `st-key ${cls}`, "aria-hidden": "true"}), text)));

function rolloutBlock(x, key) {
  const steps = x.steps, c = x.counts || {}, ses = x.session || {};
  if (!steps.length) return [note("warn", "steps.jsonl of this rollout holds no step that reads.")];
  const t0 = steps[0].time_query_us;
  const {el, draw, scale} = stPlot(x);
  const range = h("input", {type: "range", min: 0, max: steps.length - 1, value: 0, "aria-label": "Step"});
  const label = h("span", {class: "st-step", "aria-live": "polite"}), warmEl = h("span", {}), frames = h("div", {class: "st-frames"});
  let i = 0;
  const show = (k) => {
    i = Math.min(Math.max(0, k), steps.length - 1);
    STEP_AT.set(key, i);
    const s = steps[i];
    range.value = String(i);
    draw(s);
    const at = typeof s.time_query_us === "number" && typeof t0 === "number" ? ` · ${((s.time_query_us - t0) / 1e6).toFixed(2)} s` : "";
    label.textContent = `Step ${s.step === null ? i : s.step} (${i + 1} of ${steps.length})${at}`;
    warmEl.replaceChildren(warmWord(s.warmup));
    frames.replaceChildren(...(s.frames.length ? s.frames.map((f) => h("figure", {class: "st-frame"},
      h("img", {src: `/api/object?b=gpu&key=${enc(f.key)}`, alt: `${f.camera} at ${f.frame_start_us} µs`, loading: "lazy"}),
      h("figcaption", {text: f.camera})))
      : [h("p", {class: "empty-text", text: "No frame in this step: the driver got none since the step before."})]));
  };
  range.addEventListener("input", () => show(Number(range.value)));
  const btn = (text, d) => h("button", {type: "button", class: "small", onclick: () => show(i + d)}, text);
  const cams = (x.cameras || []).map((cm) => [cm.camera, cm.model, cm.resolution, cm.shutter].filter(Boolean).join(" · "));
  // A world-model run on a scene from your drives (calibration.json's scene of a camera)
  const own = (x.cameras || []).filter((cm) => cm.scene).map((cm) => {
    const s = cm.scene, fit = s.fitted ? `fitted to it${typeof s.fit_max_px === "number" ? ` (up to ${s.fit_max_px} px)` : ""}`
      : s.fitted === false ? "scaled from it" : "taken from it";
    return `${cm.camera}: the driver's frames are in ${s.camera || "the scene camera"}'s own ` +
      `${[s.model, s.resolution].filter(Boolean).join(" ") || "model and size"}; the CameraSpec that AlpaSim announces ` +
      `is the FTheta model ${fit}`;
  });
  // The facts say only what the heading and the table row do not. A camera name breaks after a "_"
  const more = [c.frames_skipped ? `${c.frames_skipped} skipped (not JPEG or PNG, or too large)` : null,
    c.frames_duplicate ? `${c.frames_duplicate} repeated` : null].filter(Boolean);
  const underscores = (t) => String(t).split(/(?<=_)/).flatMap((p, j) => (j ? [h("wbr"), p] : [p]));
  const info = kv([["Steps", x.cut ? `The first ${steps.length} of ${stepNum(c.steps)}: the page draws no more` : null],
    ["Warm-up", x.warmup ? `${plural(x.warmup, "step")} on the logged path: the runtime drops their plan`
      : "No step marked as warm-up (or the log does not say)"],
    ["Frames", [`${stepNum(c.frames)} kept`, ...more].join(", ")],
    ["Cameras", cams.length ? underscores(cams.map(mask).join("; ")) : none("Not in calibration.json")],
    ["Scene camera", own.length ? underscores(own.map(mask).join("; ")) : null],
    ["Ego error model", modelWord(ses.egomotion_error_model, true)]], "fit");
  // The note on the two frames shows unless the rollout has no error model (Not known keeps it)
  const out = [h("h3", {text: `Rollout ${rolloutName(x)}`, tabindex: "-1"}), info,
    h("div", {class: "st-view"}, h("div", {class: "st-map"}, el, stepsLegend(scale)),
      h("div", {class: "st-side"}, h("div", {class: "st-controls"}, btn("Previous", -1), range, btn("Next", 1)), label, warmEl, frames)),
    ses.egomotion_error_model !== false ? h("p", {class: "note", text: "The ego poses and the plan are in the estimated " +
      "local frame, the recorded path in the true local frame; the route is moved from the estimated rig frame of its " +
      "time by the ego pose of that time."}) : null].filter(Boolean);
  show(STEP_AT.get(key) || 0);
  return out;
}

// focus: true (Open) moves the focus to the rollout's heading; a hash does it once for that address
function openRollout(id, r, slot, focus) {
  STEPS_OPEN.set(id, [r.clipgt_id, r.rollout_id]);
  const key = rolloutKey(id, r);
  const draw = (x) => {
    slot.replaceChildren(...rolloutBlock(x, key));
    // A kept read can draw before the view is in the page, where scroll and focus do nothing: whenIn waits. The
    // address is landed only then, so a draw that never shows does not use it up
    if (focus) {
      whenIn(slot, () => {
        if (typeof focus === "string") {
          if (LANDED === focus || location.hash !== focus) return;
          LANDED = focus;
        }
        const head = slot.querySelector("h3");
        if (head) { head.scrollIntoView({block: "start"}); head.focus({preventScroll: true}); }
      });
    }
  };
  if (ROLLOUT_READ.has(key)) { draw(ROLLOUT_READ.get(key)); return; }
  slot.replaceChildren(loading(`Reading the rollout ${rolloutName(r)}…`));
  api("/api/alpasim/rollout", {id, clip: r.clipgt_id, rollout: r.rollout_id})
    .then((x) => { remember(ROLLOUT_READ, key, x); draw(x); })
    .catch((e) => slot.replaceChildren(errorBox(e, "Could not read the rollout.")));
}

function fillSteps(id, body, at) {
  if (STEPS_READ.has(id)) { drawSteps(id, body, at, STEPS_READ.get(id)); return; }
  body.replaceChildren(loading("Reading steps/index.json…"));
  api("/api/alpasim/steps", {id}).then((d) => {
    if (d.state === "ok") remember(STEPS_READ, id, d);
    drawSteps(id, body, at, d);
  }).catch((e) => body.replaceChildren(errorBox(e, "Could not read the steps.")));
}
function drawSteps(id, body, at, d) {
  if (d.state !== "ok") { body.replaceChildren(note("warn", maskErr(sentence(d.why || "No steps.")))); return; }
  const t = d.totals, slot = h("div", {class: "st-rollout"});
  const numHead = (k) => ({t: k, num: true});
  // flat and filter: unlike h(), replaceChildren writes null as the text "null" and an array as its words
  body.replaceChildren(...[
    // one rollout's row says the totals
    t.rollouts > 1 || t.refused ? h("p", {class: "note", text: `${plural(t.rollouts, "rollout")} with ${plural(t.steps, "step")} and ` +
      `${plural(t.frames, "frame")}${t.refused ? `; ${t.refused} refused` : ""}.`}) : null,
    d.confidential ? note("warn", sentence(d.conf_why)) : null,
    // One column each for frames and poses: the table fits beside the side panel and the rollout keeps its whole name
    d.rollouts.length ? table([{t: "Rollout", grow: true}, numHead("Steps"), numHead("Frames"), "Poses", numHead("Cameras"),
      {t: "Ego error model", title: "Egomotion error model: with one, the estimated and the true local frame differ, and " +
        "the policy export refuses the rollout"}, {t: "", act: true}],
    // fitName cuts a long name in its middle and keeps its rollout part (r1)
    d.rollouts.map((r) => [fitName(rolloutName(r)), stepNum(r.steps), framesCell(r),
      posesCell(r), stepNum(r.cameras), modelWord(r.egomotion_error_model),
      d.confidential ? none("Counts only") : h("button", {type: "button", class: "small", onclick: () => openRollout(id, r, slot, true)}, "Open")]),
    {stack: true})
      : null,
    d.refused.length ? [h("h3", {text: "Refused rollouts"}), table([{t: "Rollout", shrink: true}, {t: "Why", rest: true}],
      d.refused.map((r) => [code(rolloutName(r)), mask(r.why)]))] : null,
    d.more ? note("", `${d.more} more entries in steps/index.json than the page lists.`) : null,
    slot].flat(Infinity).filter(Boolean));
  // The address's rollout opens once per address (LANDED); then the rollout that the reader opened wins
  const land = !!at && LANDED !== location.hash;
  const want = land ? at : STEPS_OPEN.get(id) || at;
  const r = want && !d.confidential ? d.rollouts.find((x) => x.clipgt_id === want[0] && x.rollout_id === want[1]) : null;
  if (body.isConnected) fitIds(body);
  if (r) openRollout(id, r, slot, land ? location.hash : false);
}

// Steps, read when it opens. at: [clipgt_id, rollout_id] from the address opens that rollout
function stepsSection(id, rj, at) {
  if (!keptSteps(rj)) {
    return askedSteps(rj) ? section("Steps", {id: "run-steps"}, note("warn", "The launch asked for its steps " +
      "(--keep-steps), but run.json records no steps/: the WARNING line of its log says why.")) : null;
  }
  const body = h("div", {class: "st-body"});
  const box = h("details", {class: "disclosure record run-steps", id: "run-steps", "data-key": "run-steps", open: at ? true : null},
    h("summary", {title: "What the driver got and planned at each step, from steps/ (read when you open it)"},
      h("span", {class: "record-title", text: "Steps"})), body);
  let read = false;
  const load = () => { if (!read) { read = true; fillSteps(id, body, at); } };
  box.addEventListener("toggle", () => { if (box.open) load(); });
  // a kept read fills it before the redraw reopens it, so the page does not shrink
  if (at || STEPS_READ.has(id)) load();
  return box;
}

export {stepsSection};

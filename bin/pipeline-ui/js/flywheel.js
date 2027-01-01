// The Flywheel band, pages and a gate's Decision panel, from /api/flywheel… (lib/flywheel.py): never a metric value.
// Approve, Reject and Save review are the owner's human gates: with --operate each runs bin/flywheel.py after a
// passing check of the same input. Agents never press them (the guard denies a POST to /api/).
import {$, h, enc, mask, maskErr, link, code, prose, runHref, plural, cap, sentence, timeEl, utcCell, dash, none,
  mark, status, statusPill, settingCode, when, ago} from "./dom.js";
import {CONFIG, api} from "./api.js";
import {render, section, dgroup, renderDetail, facts, note, errorBlock, errorBox, copyCmd, copyButton, empty, crumbs,
  pageHeader, table, kv, infoButton, openViewer, announce, operateNote, confirmDialog, storySteps, commandsGroup, swapCommands,
  idLink, gradedTag, jumpTo, fitName, stageWord, watchFit, bucketFact, nameDetail, confTag, driverSay, lampGroup} from "./parts.js";
import {resultBlock} from "./run.js";
import {dryRunForm, driverWord, formField} from "./ops.js";
import {clipTimeline, followTime} from "./hits.js";

// A candidate waits for you ((i)). Rejected is a no, not a failure
const REC_STATE = {approved: ["ok", "Approved"], candidate: ["info", "Candidate"], confounded: ["caution", "Confounded"],
  rejected: ["negative", "Rejected"], retired: ["idle", "Retired"]};
const recPill = (s) => status(...(REC_STATE[s] || ["unknown", s ? cap(s) : "Not in the registry"]));
// NO-GO: the gate completed and said no. FAILED: the gate run did not complete
const VERDICT = {GO: ["ok", "GO"], "NO-GO": ["negative", "NO-GO"], INCONCLUSIVE: ["caution", "Inconclusive"],
  FAILED: ["failed", "Failed"]};
const verdictPill = (v) => status(...(VERDICT[v] || ["idle", "No verdict"]));
const key12 = (k) => String(k || "").slice(0, 12);
const keyCode = (k) => (k ? h("code", {title: k, text: key12(k)}) : dash());
const compWords = (id) => cap(String(id || "").replace(/[_-]+/g, " "));
// Labelled: 12 bare characters of a pins hash would read as a version number
const regKey = (k) => (k ? h("span", {class: "fw-regkey"}, "registry key ", h("code", {title: k, text: key12(k)})) : dash());
// 10 ULID characters are the start time in ms: they tell starts apart, not the runs of one execution, so a list of
// one execution's runs keeps the whole ID. A narrow plate can drop the stage word, never the ID
const shortId = (id) => (String(id).length > 12 ? `${String(id).slice(0, 10)}…` : String(id));
const refShort = (ref) => { const [dir, id] = String(ref || "").split("/"); return dir && id ? `${stageWord(dir)} ${shortId(id)}` : String(ref || ""); };
// No link: a chart row takes the focus itself
const refText = (ref) => {
  const [dir, id] = String(ref || "").split("/");
  return dir && id ? h("span", {class: "ref", title: ref}, h("span", {class: "ref-stage", text: `${stageWord(dir)} `}), h("code", {text: shortId(id)}))
    : h("code", {text: String(ref || "")});
};
// A whole ID as link text is noise: the title has it. b: the bucket, by default lake for a search, else gpu. cut:
// unused, kept for the callers
function refLink(ref, cut, b) {
  void cut;
  const [dir, id] = String(ref || "").split("/");
  if (!dir || !id) return dash();
  const href = runHref(b || (dir.startsWith("search") ? "lake" : "gpu"), dir, id);
  // The link's name says the word, so a screen reader reads it once
  return h("span", {class: "ref"}, h("span", {class: "ref-stage", "aria-hidden": "true", text: `${stageWord(dir)} `}),
    h("a", {href, class: "mono", title: ref, "aria-label": `${stageWord(dir)} ${id}`}, shortId(id)));
}
// A command of the server to copy (copyCmd adds --region and --profile). keys: the titles of its hashes
const flagged = (cmd, keys) => copyCmd(cmd, keys ? {keys} : undefined);
// So the registry key in a decision's lines is not taken for a pin
const decideKeys = (x) => (x && x.version ? {[x.version]: `Registry key of ${x.upgrade && x.upgrade.text ? mask(x.upgrade.text)
  : `the ${x.component || "candidate"} version`}`} : null);
// An artefact has no live version: its state is its newest approved run's (ARTEFACT_SAY)
const componentState = (c) => (c.live ? recPill(c.state) : c.current ? recPill("approved")
  : none(c.artefact ? "No approved version" : "Not deployed"));
const componentRows = (cs) => (cs || []).map((c) => {
  const to = (text) => link(`#/flywheel/component/${enc(c.component)}`, text);
  return c.component === c.role ? [to(cap(c.role)), h("span", {class: "fw-badge"}, componentState(c))]
    : [cap(c.role), h("span", {class: "fw-badge"}, to(c.component), " ", componentState(c))];
});
const ARTEFACT_SAY = "An artefact, such as a trained policy, has no deployed version: its version is a run, and its " +
  "state is that of its newest approved run.";
// A driver plugin's version is graded by its own code (byo-models D9)
const GRADED_NOTE = "Graded by plugin: the plugin's own code ran in each launch of the evidence, so it can change the " +
  "metrics of its own run. The record keeps graded_by: plugin.";
const candidateRows = (cs) => (cs || []).map((c) => ["Policy candidate", h("span", {class: "fw-badge"},
  c.label ? [idLink(runHref("gpu", "flywheel-candidate", c.run_id), c.label), " "] : null,
  c.component ? [link(`#/flywheel/component/${enc(c.component)}`, c.component), " ", recPill(c.state)]
    : none("Its candidate.json does not read"))]);

// --- /api/flywheel: read with the strip (the server keeps it 20 s) ------------------------------------------------
let FW = null;      // {data, at}
let FW_P = null;
// refresh: a new read unless the same Refresh just read it, so the page and the band show one copy
function loadFlywheel(refresh) {
  if (!refresh && FW_P) return FW_P;
  if (FW && Date.now() - FW.at < (refresh ? 2000 : 25000)) return Promise.resolve(FW.data);
  FW_P = api("/api/flywheel").then((data) => { FW = {data, at: Date.now()}; return data; }).finally(() => { FW_P = null; });
  return FW_P;
}

// The loops of the band in plain words: [key, short name, title]
const LOOPS = [["inner", "Inner", "Improve the driver"], ["outer", "Outer", "Scheduled reruns"], ["meta", "Meta", "Upgrade a tool"]];
// A word that is not a verdict starts lower case
const lastCycle = (word) => `Last cycle: ${/^[A-Z][a-z]/.test(word) ? word[0].toLowerCase() + word.slice(1) : word}`;
// [kind, words], in decideWay's order
const bandGate = (w) => {
  const c = `${cap(w.component)} gate: `;
  if (w.state === "confounded") return ["caution", `${c}confounded`];
  if (w.stale) return ["caution", `${c}evidence out of date`];
  const look = ((w.warnings || []).length || (w.checks || []).length) && w.verdict === "GO";
  return [look ? "caution" : (VERDICT[w.verdict] || ["idle"])[0], `${c}${gateWord(w)}`];
};
// One thing to do per loop: Inner the failure sets to review, Meta the decisions, else its ungated candidates. Two or
// more link the Flywheel page
function bandLoops(d) {
  const waits = (...ks) => (d.waiting || []).filter((w) => ks.includes(w.kind));
  const reviews = waits("review"), decisions = waits("decide", "drift");
  return LOOPS.map(([k, short, title]) => {
    const x = (d.loops || {})[k] || {};
    // The newest cycle's verdict, unless the loop runs or a decision waits (lib.flywheel _loop)
    const verdict = Boolean(x.cycle) && x.state !== "running" && !x.decide;
    let lit = [x.state, verdict ? lastCycle(x.word) : x.word];
    let cycle = verdict ? `#/flywheel/cycle/${enc(x.cycle)}` : null;
    let act = null;
    if (k === "inner" && reviews.length) {
      act = [reviews.length === 1 ? waitAt(reviews[0])[0] : "#/flywheel", `Review ${plural(reviews.length, "failure set")}`, null];
    }
    if (k === "meta" && decisions.length) {
      const w = decisions[0];
      cycle = null;
      if (decisions.length > 1) {
        lit = ["info", "Waits for you"];
        act = ["#/flywheel", `Decide on ${plural(decisions.length, "version")}`, null];
      } else if (w.kind === "decide" && !w.batch) {
        lit = bandGate(w);
        act = [waitAt(w)[0], decideWay(w)[1], null];
      } else {
        lit = ["info", "Waits for you"];
        act = [waitAt(w)[0], w.kind === "drift" ? `Open ${w.component}` : `Decide on ${w.component}`, null];
      }
    } else if (k === "meta" && x.ungated) act = ["#/flywheel", `Gate ${plural(x.ungated, "candidate")}`, null];
    return {k, short, title, lit, cycle, at: x.at || null, act, gate: x.gate || null};
  });
}
// The band itself shows states only
const BAND_SAY = "Improve the driver (Inner) trains the driver on the failures that you kept. Scheduled reruns (Outer) " +
  "drive the approved driver on its library on a schedule, and their failures start a new turn. Upgrade a tool (Meta) " +
  "tests a new version of a part of your Spec before you deploy it.";
// No count. It is the toggle's description, so a screen reader hears it there
const bandMark = (d) => (d.error ? status("caution", "Spec breaks a rule")
  : d.setup && (d.waiting || []).length ? status("info", "Waits for you") : null);
// here: the page is #/flywheel, so the error gets no link to it
function bandBody(d, here) {
  if (d.error) {
    const toPage = here ? null : [" ", link("#/flywheel", "Open flywheel")];
    return [note("warn", [`The Spec breaks a rule: ${maskErr(sentence(d.error))}`, toPage])];
  }
  if (!d.setup) return [h("p", {class: "fw-unset"}, "Not set up. ", link("#/flywheel", "Set it up"))];
  const litOf = (x) => (x.cycle ? h("a", {class: "plain", href: x.cycle,
    title: `Open the last cycle${x.at ? `, ${ago(x.at)}` : ""}`}, status(...x.lit)) : status(...x.lit));
  const cell = (x) => h("div", {class: "fw-bl", role: "group", "aria-label": `${x.title}, ${x.short} loop`},
    h("p", {class: "fw-bl-name"}, x.title, h("span", {class: "fw-bl-short", text: x.short})),
    h("p", {class: "fw-bl-state"}, litOf(x), x.gate ? infoButton(`${x.title}: how to turn it on`,
      h("p", {}, "Set ", settingCode(x.gate), " in pai.toml, then deploy."), "Each scheduled run bills its GPU launches.") : null),
    x.act ? h("p", {class: "fw-bl-act"}, h("a", {href: x.act[0], title: x.act[2] || null}, x.act[1])) : null);
  return [h("div", {class: "fw-loops"}, bandLoops(d).map(cell))];
}
// A new address closes the band, and a redraw keeps the reader's choice. Its body redraws only when its words change,
// so the focus in it stays
let FW_OPEN = false, FW_SAID = null;
function showBand() {
  const toggle = $("fw-toggle"), body = $("fw-body");
  if (!toggle || !body) return;
  toggle.setAttribute("aria-expanded", String(FW_OPEN));
  body.hidden = !FW_OPEN;
}
if (typeof window !== "undefined") window.addEventListener("hashchange", () => { FW_OPEN = false; showBand(); });
// Called with the strip on every route and redraw (js/router.js)
async function renderBand(refresh) {
  const toggle = $("fw-toggle"), body = $("fw-body"), info = $("fw-info"), slot = $("fw-mark");
  if (!toggle || !body) return;
  if (!toggle.dataset.wired) {
    toggle.dataset.wired = "1";
    toggle.addEventListener("click", () => { FW_OPEN = !FW_OPEN; showBand(); });
  }
  if (info && !info.firstChild) info.replaceChildren(infoButton("About the flywheel", BAND_SAY));
  showBand();
  const here = /^#\/flywheel\/?$/.test(location.hash);
  let d;
  try { d = await loadFlywheel(refresh); } catch (e) {
    FW_SAID = null;
    if (slot) slot.replaceChildren();
    body.replaceChildren(h("p", {class: "empty-text"}, `Could not read the flywheel: ${maskErr(sentence(e.message || String(e)))}`));
    return;
  }
  const said = JSON.stringify([d.setup, d.error, d.loops, d.waiting, here]);
  if (said === FW_SAID && body.firstChild) return;
  FW_SAID = said;
  if (slot) slot.replaceChildren(...[bandMark(d)].filter(Boolean));
  body.replaceChildren(...bandBody(d, here).filter(Boolean));
}

// --- #/flywheel ---------------------------------------------------------------------------------------------------
// gate.json graded_by.candidate. No brackets: the words often stand inside a pair of them
const gradedWords = (g) => (g.graded ? `, graded by the plugin ${mask(g.graded)}` : "");
// The metric rows come after the warnings, so they never read as one more (lib.flywheel gate_runs)
const gateSays = (g) => {
  const ws = g.warnings || [], cs = g.checks || [];
  return `${g.verdict || "no verdict"}${ws.length ? `, ${plural(ws.length, "warning")}: ${mask(ws.join("; "))}` : ""}` +
    `${cs.length ? `; ${mask(cs.join(", "))}` : ""}${gradedWords(g)}`;
};
// The whole sentence shows once, in Waiting for you. The counts keep a caveat from hiding behind a bare GO.
// checks_word: too few pairs is no failure
const warnWord = (g) => ((g.warnings || []).length ? `, ${plural(g.warnings.length, "warning")}` : "");
const gateWord = (g) => `${g.verdict || "no verdict"}${warnWord(g)}` +
  `${(g.checks || []).length ? `, ${mask(g.checks_word || plural(g.checks.length, "metric") + " to look at")}` : ""}` +
  `${gradedWords(g)}`;
// A gate's verdict lamp: a GO with warnings or metrics to look at is a △, never a ○
const gatePill = (g) => (((g.warnings || []).length || (g.checks || []).length) && g.verdict === "GO"
  ? status("caution", gateWord(g)) : verdictPill(g.verdict));
// One next step: the page head gives the verdict, and the confirmation names every caveat again
const gateHead = (d) => [`${decideWay(d)[0]}.`];
const termOf = (say, key) => (say && typeof say === "object" && say.text ? h("span", {class: "nowrap"}, mask(say.text),
  " ", infoButton(`What ${mask(say.text)} means`, maskErr(say.title))) : code(key));
// [href, link word, what the link does]. A driver plugin's version is decided on its library batch's run page
const waitAt = (w) => (w.kind === "decide" && w.batch
  ? [runHref("gpu", "alpasim-batch", w.batch.split("/")[1]), "Open batch", "open the batch"]
  : w.kind === "decide" ? [runHref("gpu", "flywheel-gate", w.gate.split("/")[1]), "Open gate", "open the gate"]
    : w.kind === "review" ? [`#/flywheel/review/${enc(w.mine_run.split("/")[1])}`, "Review", "open the review"]
      : [`#/flywheel/component/${enc(w.component)}`, "Open component", "open the component"]);
// A held-out scene's line: the card names the scene, so the line keeps the set
const heldLine = (t) => {
  const m = /^(?:\S+ )?is (.+?)(?: \(drive ([^)\s]+)\))?$/.exec(String(t || ""));
  if (!t) return "Held out: in the validation or gold set. Never kept.";
  if (!m) return `Held out: the scene ${t}. Never kept.`;
  return ["Held out: ", m[1], m[2] ? [" (drive ", link(`#/drive/${enc(m[2])}`, m[2]), ")"] : null, ". Never kept."];
};
// A gated version's way on from its verdict: [what to do, link words, plan line or null]. Stale evidence is gated
// again first. The verb comes first, so the 2-line clamp keeps the warnings in view
const decideWay = (w) => {
  const c = w.commands || {};
  if (w.state === "confounded") return ["Reject it: confounded (another component changed too)", "Open gate to reject", c.reject];
  if (w.stale) return ["Run the gate again first: the approved live version changed since it ran", "Open gate", c.gate || null];
  if (w.verdict === "GO") return ["Approve it", "Open gate to approve", c.approve];
  if (w.verdict === "NO-GO") return ["Reject it", "Open gate to reject", c.reject];
  return ["Decide on its evidence", "Open gate", null];
};
// The server's gate_upgrade. null without its words
const upgradeTitle = (up, key) => [key ? `Version ${key}` : null, up.title ? mask(up.title) : null].filter(Boolean).join("; ") || null;
const upgradeOf = (x) => (x && x.upgrade && x.upgrade.text ? h("a", {href: x.upgrade.href, class: "fw-upgrade",
  title: upgradeTitle(x.upgrade, x.version || x.upgrade.version)}, mask(x.upgrade.text)) : null);
// A line may break after an ellipsis, so the run's tail stays on one line. key: the title when named has none
const tailWhole = (s) => {
  const m = /^([^]*\s)(…\S+)$/.exec(s);
  return m ? [m[1], h("span", {class: "nowrap", text: m[2]})] : [s];
};
const namedWords = (n, key) => {
  const run = n.href && n.href.startsWith("#/run/") ? n.href : null;
  return h(run ? "a" : "span", {href: run, class: "fw-named", title: mask(n.title || key || "")}, tailWhole(mask(n.text)));
};
// Waiting for you: the home attention grid, in the server's order. A live version that is not approved is a △
function waitRow(w) {
  const row = (pill, kind, subject, why, at, act, cmd) => h("div", {class: "attn-row"}, h("span", {class: "attn-status"}, pill),
    h("span", {class: "attn-stage", text: kind}),
    h("span", {class: "attn-latest"}, subject, why ? h("span", {class: "attn-why", title: typeof why === "string" ? why : null}, why) : null,
      cmd ? h("span", {class: "attn-cmd"}, flagged(cmd, decideKeys(w))) : null),
    h("span", {class: "attn-time"}, at ? timeEl(at) : ""), h("span", {class: "attn-act"}, act));
  // A driver plugin's version has no gate: its library batch's run page has the Decision panel
  if (w.kind === "decide" && w.batch) {
    return row(status("info", "Decide"), w.component, regKey(w.version),
      `${w.state === "confounded" ? "Confounded: reject it" : "Policy candidate"}; its library batch says ` +
      `${w.verdict || "no verdict"}, graded by plugin`, w.at, link(...waitAt(w).slice(0, 2), "btn small"));
  }
  if (w.kind === "decide") {
    const [say, act, cmd] = decideWay(w);
    return row(status("info", "Decide"), w.component, upgradeOf(w) || regKey(w.version),
      `${say}. Its gate says ${gateSays(w)}`, w.at, link(waitAt(w)[0], act, "btn small"), cmd);
  }
  if (w.kind === "review") {
    return row(status("info", "Review"), "Failures", refLink(w.mine_run),
      [`${plural(w.undecided, "undecided scene")} of ${plural(w.scenes, "scene")}`, w.source ? [" from ", refLink(w.source)] : null,
        w.reviewed ? " (an earlier review is not complete)" : ""], w.at, link(...waitAt(w).slice(0, 2), "btn small"));
  }
  // The state, then what to do (the server's drift_next)
  const next = w.next || {};
  return row(status("caution", "Not approved"), w.component, w.live ? regKey(w.live) : dash(),
    `${cap(w.why || "The live version is not approved")}${next.say ? `. ${next.say}` : ""}`, null,
    link(...waitAt(w).slice(0, 2), "btn small"), next.cmd || null);
}
// --- The step navigator: the rail of #/flywheel, and the pager under the crumbs of each record page ----------------
// lib.flywheel turn_steps. Each state has a mark and a word, never colour alone. Only a step that waits for you has
// emphasis. The rail has no live region: the 60 s redraw is silent
const STEP_MARK = {done: "ok", waits: "info", caution: "caution", running: "running", failed: "failed",
  negative: "negative", todo: "idle", optional: "inactive"};
const LOOP_NAME = {inner: "Inner", meta: "Meta"};
const FW_TURN = {inner: null, meta: null};   // the picked turnId, null: the current
// The step that a step link opened, so its page shows that step. Another address drops it
let FW_HERE = null;
const stepWaits = (steps) => (steps || []).filter((s) => s.state === "waits").length;
const fwTurns = (d, loop) => [(d.steps || {})[loop], ...((d.turns || {})[loop] || [])].filter((t) => t && t.length);
const turnId = (steps) => (steps[0] && (steps[0].ref || steps[0].href)) || "";
// The first turn (the opening link's, the current, the others) with a step for the page. null: no listed turn names it
function fwStepOf(d, page, here) {
  const keys = here ? [here.key, ...page.keys.filter((k) => k !== here.key)] : page.keys;
  const mine = (s) => (page.ref && s.ref === page.ref) || (page.href && s.href === page.href) || (here && s.href === here.hash);
  for (const key of keys) {
    for (const loop of ["inner", "meta"]) {
      const ts = fwTurns(d, loop);
      for (const steps of here ? [...ts.filter((t) => turnId(t) === here.turn), ...ts] : ts) {
        const step = steps.find((s) => s.key === key && mine(s));
        if (step) return {loop, steps, step, current: steps === ts[0]};
      }
    }
  }
  return null;
}
// plans: the page's Commands lists these steps' plans, so a step with a plan says where it is
const stepState = (s, plans) => [status(STEP_MARK[s.state] || "unknown", s.word),
  s.sub || (plans && s.plan) ? [h("span", {class: "sr-only", text: ", "}),
    h("span", {class: "fw-st-sub", text: s.sub || "Its plan is in Commands"})] : null];
// A step on this page moves to its section and becomes the pager's step. On another page, it is that page's step
const stepGo = (s, steps, moved) => (e) => {
  if (e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;   // a new tab or window: the browser's own
  FW_HERE = {hash: s.href, key: s.key, turn: turnId(steps), jump: s.jump, jumped: s.href === location.hash};
  if (s.href !== location.hash) return;
  e.preventDefault();
  const top = $("view").querySelector("h1");
  if (s.jump) jumpTo(s.jump);
  else if (top) { window.scrollTo(0, 0); top.tabIndex = -1; top.focus({preventScroll: true}); }
  if (moved) moved(s);
};
// compact: the pager's one line (app.css hides most words for the eye only)
const railSteps = (steps, current, compact, moved, plans) => storySteps(steps.map((s) => ({n: s.n, name: s.name, href: s.href,
  current: s.key === current, onclick: stepGo(s, steps, moved), optional: s.optional,
  cls: `fw-st is-${s.state}${s.optional ? " is-optional" : ""}`, state: stepState(s, plans)})),
{of: steps.length, cls: `fw-steps${compact ? " fw-steps-compact" : ""}`});
// o.steps, else the current turn of o.loop
function stepRail(d, o) {
  const steps = o.steps || (d.steps || {})[o.loop] || [];
  return h("nav", {class: "fw-rail", "aria-label": `Flywheel steps, ${LOOP_NAME[o.loop]} loop`},
    railSteps(steps, o.current, false, null, o.plans));
}
// The pager of a record page. page: {ref, href, keys: the steps that it can be}. A page no listed turn names gets none
function stepPager(page) {
  const slot = h("div", {class: "fw-pager-slot"});
  if (FW_HERE && FW_HERE.hash !== location.hash) FW_HERE = null;
  const here = FW_HERE;
  loadFlywheel().then((d) => {
    const at = d && d.setup ? fwStepOf(d, page, here) : null;
    if (!at || !slot.isConnected) return;
    const draw = (step) => slot.replaceChildren(pagerRow({...at, step}, draw));
    draw(at.step);
    // Jump once: a redraw keeps the step only
    if (here && !here.jumped && here.jump && at.step.key === here.key) {
      here.jumped = true;
      requestAnimationFrame(() => jumpTo(here.jump));
    }
  }).catch(() => null);
  return slot;
}
// A later visit by another link opens the page at its own step
window.addEventListener("hashchange", () => { if (FW_HERE && FW_HERE.hash !== location.hash) FW_HERE = null; });
// Previous and Next go to a step at another place, so a move never stays put or ends on a step without a link
function pagerRow({loop, steps, step, current}, draw) {
  const of = steps.length, i = steps.indexOf(step);
  // The steps' states are the turn's, not this page's record. The line says only this or an earlier turn, so it stays
  // one line. A screen reader gets the nav's name
  const turn = current ? "this turn" : turnName(loop, steps);
  const away = (s) => s.href && (s.href !== step.href || (s.jump || "") !== (step.jump || ""));
  const prev = steps.slice(0, i).reverse().find(away), next = steps.slice(i + 1).find(away);
  const moved = (s) => draw(s);
  const move = (s, rel) => {
    if (!s) return h("span", {class: `fw-pg-${rel}`});
    const words = h("span", {class: "fw-pg-full", text: `${rel === "prev" ? "Previous" : "Next"}: ${s.n} ${s.name}`});
    const chev = h("span", {"aria-hidden": "true", class: "fw-pg-arrow", text: rel === "prev" ? "‹" : "›"});
    return h("a", {class: `fw-pg-${rel}`, href: s.href, rel, onclick: stepGo(s, steps, moved)},
      rel === "prev" ? [chev, words] : [words, chev]);
  };
  // One line at every width: the compact rail from 600 px, else Step 2 of 5 and a disclosure (app.css). data-skip:
  // Skip to content lands here (router.js)
  return h("nav", {class: "fw-rail fw-pager", "aria-label": `Flywheel steps, ${LOOP_NAME[loop]} loop, ${turn.replace(/ · /g, ", ")}`,
    "data-skip": true},
    h("div", {class: "fw-pg-line"}, move(prev, "prev"),
      h("span", {class: "fw-pg-loop", "aria-hidden": "true", title: current ? null : turn,
        text: `Flywheel · ${LOOP_NAME[loop]} · ${current ? "this turn" : "earlier turn"}`}),
      railSteps(steps, step.key, true, moved),
      h("details", {class: "fw-pg-all"}, h("summary", {class: "fw-pg-at", text: `Step ${step.n} of ${of} · ${step.name}`}),
        railSteps(steps, step.key, false, moved)),
      move(next, "next")));
}
function turnName(loop, steps) {
  const at = (key) => steps.find((s) => s.key === key) || {};
  return loop === "inner" ? `${when(at("mine").at) || "Mining now"} · Cycle ${at("cycle").word}` : `${at("candidate").sub} · Upgrade gate ${at("gate").word}`;
}
const turnSay = (loop, steps, current) => `${current ? "This turn" : turnName(loop, steps)}${stepWaits(steps) ? " · waits for you" : ""}`;
// The band, the pager and the docs keep the short names Inner and Meta
const LOOP_TITLE = {inner: "Improve the driver", meta: "Upgrade a tool"};
// after: a line under the rail
function loopBlock(d, loop, after) {
  const box = h("div", {class: "fw-rail-box"});
  const ts = fwTurns(d, loop);
  const picked = () => ts.find((t) => turnId(t) === FW_TURN[loop]) || ts[0];
  // A Meta turn's upgrade goes in the loop's head, not in its Candidate step
  const upSlot = h("span", {class: "fw-loop-up"});
  const rail = () => {
    const steps = picked();
    const cand = steps && loop === "meta" ? steps.find((s) => s.key === "candidate" && s.upgrade) : null;
    upSlot.replaceChildren(cand ? upgradeOf(cand) : "");
    // Commands has the plans of the current turn only (stepPlans)
    box.replaceChildren(steps ? stepRail(d, {loop, steps: cand ? steps.map((s) => (s === cand ? {...s, sub: null} : s)) : steps,
      plans: steps === ts[0]})
      : empty(loop === "meta" ? "No candidate yet. A tool upgrade starts as one (the line prints its plan):"
        : "No failure set yet. A turn starts with a mine of a library batch (the line prints its plan):",
      flagged(loop === "meta" ? `${CONFIG.cli} flywheel candidate create <component>` : `${CONFIG.cli} flywheel mine <batch>`)));
  };
  // Picking the first again follows the current turn when a newer one starts
  const picker = ts.length > 1 ? h("select", {class: "fw-turn", "aria-label": `Turn of the ${LOOP_NAME[loop]} loop`,
    onchange: (e) => { FW_TURN[loop] = e.target.selectedIndex ? e.target.value : null; rail(); }},
  ts.map((t, i) => h("option", {value: turnId(t), selected: t === picked(), text: turnSay(loop, t, i === 0)}))) : null;
  rail();
  return h("div", {class: "fw-loop"}, h("div", {class: "fw-loop-head"}, h("h3", {text: LOOP_TITLE[loop]}),
    h("span", {class: "fw-loop-name", text: `${LOOP_NAME[loop]} loop`}), upSlot, picker), box, after);
}
// The Steps section of #/flywheel. The Outer loop mines a new turn's step 1
function fwStepsSection(d) {
  const o = d.steps.outer;
  const outer = h("p", {class: "fw-outer-line"}, "Scheduled reruns (Outer loop): ",
    o.href ? h("a", {href: o.href, class: "plain"}, status(o.state, o.word)) : status(o.state, o.word));
  // Work that runs now and that no record links to a turn yet
  const busy = (d.steps.running || []).map((x) => h("span", {class: "fw-outer"}, `${x.name}: `,
    h("a", {href: x.href, class: "plain"}, status("running", "Running"))));
  return section("Steps", {id: "fw-steps", tools: busy.length ? busy : null, info: ["Where each loop stands, step by " +
    "step, each step from its record: a step opens its record, and the list beside a loop's name shows an earlier turn. " +
    "(i) in bold waits for you. Not started: no record yet. Not recorded: a later step has a record, but the page found " +
    "none of this step among the newest runs that it reads. When a step has a plan, it is in Commands.", "Improve the " +
    "driver (Inner) trains the driver on the failures that you kept. Upgrade a tool (Meta) tests a new version of a " +
    "part of your Spec before you deploy it. Scheduled reruns (Outer) drive the approved driver on its library on a " +
    "schedule ([tools.flywheel] schedule = true) and mine the failures of a new turn. About this page says what each " +
    "step does."]},
  loopBlock(d, "inner", outer), loopBlock(d, "meta"));
}
const stepPlans = (d) => ["inner", "meta"].flatMap((loop) => d.steps[loop].filter((s) => s.plan)
  .map((s) => [`${LOOP_NAME[loop]} step ${s.n}, ${s.name}: ${STEP_PLAN[s.key] || "its plan"}`, s.plan]));
const STEP_PLAN = {variants: "Transfer variants of the kept failures (the plan)",
  export: "a policy export: the kept failures of the complete review, each with the steps of its rollout (a launch " +
    "with --keep-steps), for a trainer of your own (the plan)",
  train: "the improve loop on the kept failures (the plan)", decide: "approve the trained driver (the plan)",
  registry: "deploy the approved version (the plan; the page never deploys)",
  deploy: "deploy the approved version (the plan; the page never deploys)", gate: "gate the candidate (the plan)",
  cycle: "close the cycle (the plan)"};
// States, counts and IDs only
function fwRunsSection(d) {
  const mineState = (m) => (m.review && m.review.complete ? status("ok", "Reviewed")
    : !m.candidates ? status("idle", "Nothing to review") : status("info", m.review ? "Review not complete" : "To review"));
  const reviewSay = (rv) => (rv ? `; review: ${rv.kept} kept, ${rv.dropped} dropped` +
    `${rv.undecided ? `, ${rv.undecided} undecided` : ""}` : "");
  // The Step column names the stage, the title has the whole ID
  const short = (ref) => {
    const [dir, id] = String(ref || "").split("/");
    if (!dir || !id) return dash();
    const a = link(runHref(dir.startsWith("search") ? "lake" : "gpu", dir, id), `${id.slice(0, 10)}…`, "mono");
    a.title = ref;
    return a;
  };
  const from = (ref) => (ref ? h("span", {class: "cell-sub"}, `From ${stageWord(ref.split("/")[0])} `, short(ref)) : null);
  const held = (m) => (m.scenes > m.candidates ? `, ${m.scenes - m.candidates} held out` : "");
  // As gatePill
  const gateLamp = (g) => (g.verdict === "GO" && ((g.warnings || []).length || (g.checks || []).length)
    ? status("caution", `GO${warnWord(g)}`) : verdictPill(g.verdict));
  const rows = [
    ...d.mine_runs.map((m) => [m.at, mineState(m), "Mine", short(m.run),
      h("span", {}, `${plural(m.scenes, "scene")} did not pass${held(m)}${reviewSay(m.review)}`, from(m.source))]),
    // A Variants run's state is its Transfer runs' (the server's). Started is neutral while none has a record
    ...(d.generate_runs || []).map((g) => [g.at, g.state ? status(g.state.kind, g.state.word) : status("idle", "Started"),
      "Variants", short(g.run),
      h("span", {}, `${plural(g.jobs, "Transfer job")} of the kept failures`, from(g.mine_run))]),
    ...d.gates.map((g) => [g.at, gateLamp(g), "Upgrade gate", short(g.run),
      h("span", {}, upgradeOf(g) || h("span", {}, `${g.component}, `, regKey(g.version)), g.decided ? `, ${g.decided}` : ", not decided",
        (g.checks || []).length ? h("span", {class: "cell-sub",
          text: cap(mask(g.checks_word || `${plural(g.checks.length, "metric")} to look at`))}) : null)]),
  ].sort((x, y) => String(y[0] || "").localeCompare(String(x[0] || "")));
  return section("Runs", {id: "fw-runs", count: rows.length},
  rows.length ? table([{t: "State", shrink: true}, "Step", {t: "Run", shrink: true}, {t: "What", rest: true},
    {t: "When", shrink: true, title: "In UTC"}],
    rows.map(([at, ...r]) => [...r, utcCell(at)]), {stack: true})
    : empty("No flywheel runs yet."));
}
const ATTR = (c) => (c.attributable === true ? "Yes" : c.attributable === false ? "No, confounded" : "Not compared");
// States, counts and references only. A read of its own (/api/flywheel/exports), so the band's read stays small
const EXPORT_STATE = {complete: ["ok", "Complete"], open: ["caution", "Not ended"], revoked: ["idle", "Revoked"],
  refused: ["failed", "Does not open"]};
const sceneCell = (k) => {
  const m = /^([a-z][\w-]*):([0-9a-z]{26})$/.exec(String(k || ""));
  return m ? h("span", {title: mask(k)}, h("span", {class: "cell-sub", text: stageWord(m[1])}), fitName(m[2]))
    : h("span", {class: "mono", title: k, text: mask(k)});
};
const driverCell = (d, plugin) => {
  const m = /^([^@]+)@([a-z][\w-]*):([0-9a-z]{26})$/.exec(String(d));
  return h("span", {title: mask(d)}, mask(driverSay(d)), m ? h("span", {class: "cell-sub"}, fitName(m[3])) : null,
    plugin ? h("span", {class: "cell-sub", text: `plugin ${plugin}`}) : null);
};
// One line that scrolls (Copy holds all of it): a named region the keyboard can scroll, faded while more is hidden
const trayCmd = (text) => {
  const el = copyCmd(text), c = el.querySelector("code");
  if (c) {
    Object.assign(c, {tabIndex: 0});
    c.setAttribute("role", "region");
    c.setAttribute("aria-label", "The save command");
    const end = () => c.classList.toggle("at-end", c.scrollLeft + c.clientWidth >= c.scrollWidth - 2);
    c.addEventListener("scroll", end, {passive: true});
    if (typeof ResizeObserver === "function") new ResizeObserver(end).observe(c); else requestAnimationFrame(end);
  }
  return el;
};
// Unredacted: faces or plates not blurred, so the trainer gets the raw frames
const PII_WORD = {unredacted: "Unredacted", redacted: "Redacted", none: "None"};
const piiCell = (p) => (p === "unredacted" ? status("caution", PII_WORD.unredacted) : PII_WORD[p] || cap(String(p)));
const exportPill = (s) => status(...(EXPORT_STATE[s] || ["unknown", cap(String(s || "unknown"))]));
const fwCount = (v) => (typeof v === "number" ? String(v) : dash());
const refBox = (ref) => h("span", {class: "fact-copy"}, h("code", {class: "fw-ref", title: ref, text: ref}),
  copyButton(ref, "Copy", "Copy the training set reference"));
// With no export the section hides: the rail's Export step holds the plan
function datasetsSection() {
  const box = h("div", {}, h("p", {class: "empty-text", text: "Reading the exports…"}));
  const sec = section("Training sets", {id: "fw-datasets", info: "The training sets that pai flywheel export writes, newest " +
    "first. A trainer reads only a complete version (COMPLETE, no REVOKED), by its training set reference: the kind, name and " +
    "version with the sha256 of its manifest."}, box);
  (async () => {
    let d;
    try { d = await api("/api/flywheel/exports"); } catch (e) { box.replaceChildren(errorBox(e, "Could not read the exports.")); return; }
    const vs = d.versions || [];
    if (!vs.length) { sec.hidden = true; return; }
    box.replaceChildren(table([{t: "State", shrink: true}, {t: "Version", grow: true}, "Role", {t: "Rows", num: true},
      {t: "Refused", num: true}, "PII", {t: "When", shrink: true, title: "In UTC"}, {t: "Training set reference", rest: true}],
    vs.map((v) => [exportPill(v.state), v.page ? link(`#/flywheel/export/${enc(`${v.dataset}@${v.version}`)}`, `${v.dataset}@${v.version}`, "mono")
      : code(`${v.kind}/${v.dataset}@${v.version}`), cap(v.role), fwCount(v.rows), fwCount(v.refused),
      v.pii.length ? v.pii.flatMap((x, i) => [i ? ", " : null, piiCell(x)]) : dash(),
    utcCell(v.created_at), v.ref ? fitName(v.ref) : dash()]), {stack: true}));
  })();
  return sec;
}
// The reference first: the one task is to give it to your trainer. The rows name the triggered metrics, never a value
function exportPage(x) {
  const f = x.facts, name = `${x.dataset}@${x.version}`;
  const sha = (k, what) => (f[k] ? h("span", {class: "fact-copy"}, keyCode(f[k]), copyButton(f[k], "Copy", `Copy the ${what}`)) : null);
  const say = x.state === "complete" ? "The kept failures, each with the steps of its rollout, for a trainer of your own." : null;
  let last = null;
  const rows = x.rows.map((r) => {
    const first = r.scene !== last;
    last = r.scene;
    // An ID never breaks inside: only after the scene's "/"
    const steps = r.launch ? h("a", {href: `${runHref("gpu", "alpasim", r.launch)}/steps/${enc(r.clipgt_id)}/${enc(r.rollout_id)}`,
      class: "mono", title: `${r.clipgt_id}/${r.rollout_id}`}, h("span", {class: "nowrap", text: `${r.clipgt_id}/`}), h("wbr"),
      h("span", {class: "nowrap", text: r.rollout_id}))
      : none("Not an AlpaSim rollout");
    // The driver goes under the rollout, so the row fits with PII in view from 1100 px
    return [first ? sceneCell(r.scene) : "", h("span", {}, steps, r.driver ? h("span", {class: "cell-sub"},
      driverCell(r.driver, r.plugin)) : null),
      // The keys, as the trainer's file has them, in the title. The time goes under, for the same reason
      r.metrics.length || typeof r.at_s === "number" ? h("span", {}, r.metrics.length ? h("span", {title: r.metrics.join(", "),
        text: (r.metric_say || r.metrics).join(", ")}) : dash(),
      typeof r.at_s === "number" ? h("span", {class: "cell-sub", text: `at ${r.at_s.toFixed(1)} s`}) : null) : dash(),
      // One cell, so the row fits the plate
      `${typeof r.steps === "number" ? r.steps : "—"} · ${typeof r.frames === "number" ? r.frames : "—"}`, r.split || dash(),
      r.pii ? piiCell(r.pii) : dash()];
  });
  const c = x.criteria, lib = c && c.library;
  // In the head too: the PII column can sit past the plate's edge on a narrow window
  const raw = (f.pii || []).includes("unredacted") || x.rows.some((r) => r.pii === "unredacted");
  render(crumbs(["Overview", "#/"], ["Flywheel", "#/flywheel"], [name]), stepPager({href: `#/flywheel/export/${name}`, keys: ["export"]}),
    pageHeader(name, {explain: "page:flywheel-export", mono: true, context: say,
      status: [exportPill(x.state), raw ? status("caution", "PII not redacted") : null]}),
    x.why ? note("warn", maskErr(sentence(x.why))) : null,
    section("Reference", {info: "A trainer opens the version by this reference with scripts/flywheel/policy_failures.py " +
      "(open_version), which checks COMPLETE, REVOKED, the manifest, the criteria and every row (docs/flywheel-ops.md, A " +
      "trainer of your own)."},
    x.ref ? h("p", {}, refBox(x.ref)) : empty("No reference: only a complete version that is not revoked has one.")),
    x.rows.length ? section("Rows by scene", {count: x.rows.length, info: "One row per kept failure: the rollout opens its " +
      "steps on the launch's run page. Triggered names the metrics, not their values."},
    // Long keys and labels wrap, so Steps, Split and PII stay in the plate
    table([{t: "Scene", cls: "wrap"}, {t: "Rollout · driver", grow: true, cls: "wrap"}, {t: "Triggered", cls: "wrap"},
      {t: "Steps · frames", num: true, cls: "th-wrap"}, "Split", "PII"], rows, {stack: true})) : null,
    c ? section("Criteria", {count: c.criteria.length, info: "The criteria and the held-out library that the export " +
      "sealed, declared before training: the verdict of the trained driver uses them."},
    kv([["File", c.file ? h("span", {}, code(c.file), " ", keyCode(c.sha256)) : null], ["Metric contract", c.contract ? `v${c.contract}` : null],
      ["Held-out library", lib ? h("span", {}, `${mask(lib.name || "?")} v${mask(lib.version || "?")}, ${mask(lib.set || "?")} set `,
        keyCode(lib.sha256)) : null]], "fit"),
    table([{t: "Criterion", grow: true}, "Metric", "Scope", {t: "Target", rest: true}],
      c.criteria.map((k) => [code(k.name), termOf(k.metric_say, k.metric), k.scope, k.target || dash()]), {stack: true})) : null);
  renderDetail(dgroup("Export facts", {}, facts([
    ["S3 URI", h("span", {class: "fact-copy"}, h("code", {text: mask(x.uri)}), copyButton(x.uri, "Copy", "Copy the S3 URI"))],
    ["Kind", f.kind], ["Schema", f.schema], ["Role", f.role], ["Review", f.review_run ? refLink(f.review_run) : null],
    ["Mine run", f.mine_run ? refLink(f.mine_run) : null], ["Review note", x.note ? mask(x.note) : null],
    ["Rows", fwCount(f.rows)], ["Scenes", typeof x.scenes === "number" ? String(x.scenes) : null], ["Refused", fwCount(f.refused)],
    ["PII", f.pii.length ? f.pii.flatMap((p, i) => [i ? ", " : null, piiCell(p)]) : null],
    ["Created", f.created_at ? utcCell(f.created_at) : null], ["Manifest sha256", sha("manifest_sha256", "manifest sha256")],
    ["Criteria sha256", sha("criteria_sha256", "criteria sha256")], ["Review sha256", sha("review_sha256", "review sha256")],
    ["Failures sha256", sha("failures_sha256", "failures sha256")]])));
}
function flywheelPage(d) {
  if (d.error) {
    render(crumbs(["Overview", "#/"], ["Flywheel"]), pageHeader("Flywheel"),
      errorBlock("The Spec breaks a rule.", d.error, "Fix the Spec file that [tools.flywheel] spec names, then Refresh.", true));
    renderDetail();
    return;
  }
  if (!d.setup) {
    const steps = [["Copy ", code("scripts/flywheel/flywheel.example.yaml"), " and keep the parts to track (pin names only, " +
      "never their values)."], ["Set ", code("spec"), " in the ", code("[tools.flywheel]"), " table of ", code("pai.toml"),
      " to that file."], ["Check it with ", code(`${CONFIG.cli} flywheel registry check`), "."], ["Record the deployed versions:"]];
    render(crumbs(["Overview", "#/"], ["Flywheel"]), pageHeader("Flywheel", {status: status("idle", "Not set up")}),
      section("Set it up", {id: "fw-setup", info: "The Spec names the parts to track (AlpaSim, NuRec, the models, a trained driver)."},
      h("ol", {class: "steps-list"}, steps.map((t, i) => h("li", {}, ...t, i === steps.length - 1 ? flagged(d.next) : null)))),
      section("Steps", {id: "fw-steps"}, kv([
        ["Improve the driver", "Inner loop", "Mine, Review, Variants, Export, Train, Test, Decide, Registry, Cycle: the driver improves from its failures."],
        ["Upgrade a tool", "Meta loop", "Candidate, Gate, Decide, Deploy, Cycle: a tool upgrade is tested before its deploy."],
        ["Scheduled reruns", "Outer loop", "The approved driver drives its library again on a schedule, and its failures start a new turn."]]
        .map(([k, name, v]) => [h("span", {}, k, h("span", {class: "cell-sub", text: name})), v]))), datasetsSection());
    renderDetail(commandsGroup([["Check the Spec", `${CONFIG.cli} flywheel registry check`], ["Record the deployed versions", d.next]]));
    return;
  }
  const total = d.cycles.length;
  const roles = [...d.components].sort((a, b) => String(a.role).localeCompare(String(b.role)));
  const versions = (c) => Object.entries(c.versions || {}).map(([s, n]) => `${n} ${s}`).join(", ") || none("No records");
  const registry = section("Registry", {count: d.components.length, info: "The version of each part that you approved. A " +
    "deploy that runs another version, or a candidate that waits for its test, shows here."},
    table(["Role", "Component", {t: "Live version", shrink: true}, "State", {t: "Versions", rest: true}],
      roles.map((c) => [cap(c.role), link(`#/flywheel/component/${enc(c.component)}`, c.component),
        // An artefact never has a deployed version: its newest approved run is in use (registry live_rows)
        c.live || c.current ? h("span", {}, c.named ? namedWords(c.named, c.live || c.current) : null,
          c.named ? h("span", {class: "cell-sub"}, regKey(c.live || c.current)) : regKey(c.live || c.current),
          c.live ? null : h("span", {class: "cell-sub", text: "latest approved"}))
          : none(c.artefact ? "None approved yet (approve a run of it)" : "Not deployed"),
        c.live ? recPill(c.state) : c.current ? recPill("approved") : c.artefact ? none("No approved version")
          : status("caution", "Unknown"), versions(c)]), {stack: true}),
    d.invalid.length ? note("warn", `${plural(d.invalid.length, "record")} in registry/ is not the record of its key.`) : null);
  const cycles = section("Cycles", {count: total, info: "Each turn of a loop: its verdict, what changed, and whether that " +
    "one change explains the result (attributable)."},
    total ? table(["Verdict", "Cycle", "Loop", {t: "Changed", grow: true}, "Attributable", {t: "When", shrink: true, title: "In UTC"}],
      d.cycles.map((c) => [verdictPill(c.verdict), link(`#/flywheel/cycle/${enc(c.cycle)}`, `${c.cycle.slice(0, 10)}…`, "mono"),
        cap(c.loop), c.changes.length ? h("span", {class: "mono", text: c.changes.join(", ")}) : c.changed ? String(c.changed) : dash(),
        ATTR(c), utcCell(c.at)]), {stack: true})
      : empty(`No cycle records yet. Close a loop iteration with ${CONFIG.cli} flywheel cycle close (the plan) after an ` +
        "improve loop or a gated batch."));
  // No lead: each row says what to do
  const waiting = section("Waiting for you", {count: d.waiting.length},
    d.waiting.length ? h("div", {class: "attn fw-attn"}, d.waiting.map(waitRow))
      : empty("Nothing waits for you: no gated candidate, no failure set to review, and every live version is approved."));
  // Only Waiting for you and the steps say a decision: the head has no lamp or line
  render(crumbs(["Overview", "#/"], ["Flywheel"]), pageHeader("Flywheel"),
  waiting, fwStepsSection(d), fwRunsSection(d), cycles, datasetsSection(), registry);
  renderDetail(dgroup("Flywheel facts", {}, facts([
    ["Spec", h("span", {class: "fact-copy"}, h("code", {title: d.spec.path, text: d.spec.path.split("/").pop()}),
      copyButton(d.spec.path, "Copy", "Copy the Spec's path"))],
    ["Spec name", `${d.spec.name} v${d.spec.version}`],
    ["Spec sha256", h("span", {class: "fact-copy"}, keyCode(d.spec.sha256), copyButton(d.spec.sha256, "Copy", "Copy the Spec's sha256"))],
    ["Registry", h("span", {}, code("registry/"), " in ", bucketFact("gpu", "registry/") || "the artifacts bucket")],
    ["Metric contract", `v${d.contract}`],
    ["Mode", CONFIG.operate ? "Approve, Reject and Save review start here (--operate)" : "Read-only: the plans to copy"]])),
  commandsGroup([...stepPlans(d), ...d.commands]));
}

// --- #/flywheel/component/<name> ----------------------------------------------------------------------------------
// A candidate's run has no verdict: its gate gives it. A link wraps only after its slash
function evidenceCell(v) {
  const ev = v.evidence || [];
  const evLink = (ref) => {
    const a = refLink(ref, true);
    if (a.tagName === "A") a.replaceChildren(...a.textContent.split(/(?<=\/)/).map((p) => h("span", {class: "seg", text: p})));
    return a;
  };
  return ev.length ? h("span", {class: "fw-ev"}, ev.flatMap((e, i) => [i ? ", " : null, evLink(e.run),
    e.verdict ? ` ${e.verdict}` : null])) : dash();
}
function componentPage(c) {
  const texts = (v) => [v.graded_by === "plugin" ? "Graded by plugin" : null, v.note || null,
    v.override ? `Override: ${v.override}` : null, v.retry ? `Retry: ${v.retry}` : null].filter(Boolean)
    .map((t) => h("div", {text: mask(t)}));
  // A driver plugin's version is its Policy candidate run: candidate.json has its values
  const candRun = (v) => {
    const ref = v.values_ref && v.values_ref.from === "candidate" ? String(v.values_ref.run || "") : "";
    const [dir, id] = ref.split("/");
    return dir === "flywheel-candidate" && id ? h("span", {class: "cell-sub"}, link(runHref("gpu", dir, id), "Policy candidate")) : null;
  };
  const plugin = c.artefact === "driver_plugin";
  const liveRow = c.versions.find((v) => v.live);
  const lib = c.library;
  const named = (v) => (v.named && v.named.text ? v.named : null);
  const versionWords = (v) => (named(v) ? namedWords(named(v), v.version) : regKey(v.version));
  const shown = liveRow || c.versions.find((v) => v.current) || null;
  const upgraded = c.gates.some((g) => g.upgrade && g.upgrade.text);
  const toolHead = shown && named(shown) || c.tool ? lampGroup(c.tool && c.tool.kind === "model" ? "Model" : "Tool",
    shown && named(shown) ? namedWords(named(shown), shown.version) : h("span", {text: mask(c.tool.name)})) : null;
  // A gated candidate waits for the owner: a note links its gate (the Decision panel), a plugin's its library batch
  const decide = c.versions.filter((v) => ["candidate", "confounded"].includes(v.state))
    .map((v) => [v, c.gates.find((g) => g.version === v.version)]).filter(([, g]) => g)
    .map(([v, g]) => note(v.state === "confounded" ? "warn" : "wait", v.state === "confounded" ? "Confounded " : "Candidate ",
      upgradeOf({...g, version: v.version}) || versionWords(v),
      `${v.state === "confounded" ? " (another component changed too): reject it" : ""}; its gate says ` +
      `${gateSays(g)}. `, link(runHref("gpu", "flywheel-gate", g.run_id), "Open gate")));
  const decideBatch = (c.plugin_waits || []).map((w) => note("wait", "Policy candidate with ",
    regKey(w.version), `; its library batch says ${w.verdict || "no verdict"}, ` +
    "graded by plugin. ", link(runHref("gpu", "alpasim-batch", w.batch.split("/")[1]), "Open batch")));
  const title = compWords(c.component);
  const about = kv([["Spec name", compWords(c.component).toLowerCase() === c.component ? null : code(c.component)],
    ["Role", cap(c.role) === title ? null : cap(c.role)], ["Pins", c.pins ? h("span", {class: "mono", text: c.pins.join(", ")}) : null],
    ["Stage", c.stage ? code(c.stage) : null],
    ["Next round", c.continue ? code(c.continue.join(" ")) : null], ["Checkpoint", c.checkpoint ? code(c.checkpoint) : null],
    ["Library", lib ? `${lib.name} v${lib.version}, ${lib.set} set (${c.library_file})` : null]], "fit");
  render(crumbs(["Overview", "#/"], ["Flywheel", "#/flywheel"], [title]),
    stepPager({href: `#/flywheel/component/${c.component}`, keys: ["registry", "deploy"]}),
    pageHeader(title, {explain: "page:flywheel", subject: toolHead,
      status: c.live ? recPill(liveRow ? liveRow.state : null) : null,
      // A sentence only for what the status does not say
      context: c.live ? (liveRow ? null : `The live version, registry key ${key12(c.live)}, is not in the registry.`)
        : plugin ? "A trained driver plugin: its version is a Policy candidate, decided on a library batch that ran it."
          : c.artefact === "external_run" ? `A Policy that the external stage ${c.stage} trains: its version is a run and the models that its run.json records.`
          : c.artefact === "alpagym_run" ? "A driver that AlpaGym trains: its version is an AlpaGym run, approved on the evidence that tested it."
          : c.artefact ? "A trained artefact: its version is the run that the evidence tested." : null}),
    ...decide, ...decideBatch,
    plugin && c.versions.some((v) => v.graded_by === "plugin") ? note("", GRADED_NOTE) : null,
    about.childElementCount ? about : null,
    section("Versions", {id: "fw-versions", count: c.versions.length, info: "Newest first. A rejected version stays with its reason, so the " +
      "same attempt is not repeated. The registry holds no pin value: the values are in pins/."},
    // Note wraps, so a rejected version's reason never scrolls out of sight
    c.versions.length ? table(["State", {t: "Version", shrink: true}, {t: "When", shrink: true, title: "In UTC"},
      {t: "Evidence", cls: "fw-ev-col"}, {t: "Note", rest: true, cls: "wrap fw-note"}],
    c.versions.map((v) => [recPill(v.state), h("span", {}, named(v) ? [versionWords(v), h("span", {class: "cell-sub"}, regKey(v.version))]
      : regKey(v.version), v.live ? h("span", {class: "cell-sub", text: "live"})
      : v.current ? h("span", {class: "cell-sub", text: "in use: latest approved"}) : null,
      candRun(v)), utcCell(v.at), evidenceCell(v), texts(v).length ? h("div", {class: "fw-texts"}, texts(v)) : dash()]), {stack: true})
      // registry init records only the components with pins
      : empty(plugin ? "No version yet. A trained driver plugin becomes a version as a Policy candidate " +
        `(\`${CONFIG.cli} flywheel candidate create ${c.component} --driver-plugin … --trained-on <DATASET_REF>\`, the plan).`
        : c.artefact === "external_run" ? "No version yet. Approve a run of its stage with " +
        `\`${CONFIG.cli} flywheel registry approve ${c.component} ${c.stage}/<run-id> --evidence ${c.stage}/<run-id> --override …\`` +
        " (the plan): the run has no verdict of this repository, so the override is your reason."
        : c.artefact ? "No version yet. An artefact has no deployed version: approve an AlpaGym run of it with " +
        `its evidence (\`${CONFIG.cli} flywheel registry approve\`, the plan).`
        : `No records yet. Record the deployed versions with \`${CONFIG.cli} flywheel registry init\` (the plan).`)),
    // "drop" reads wrong where lower is better: the column says how much worse still passes
    c.policy.length ? section("Gate policy", {info: "The library's gate_policy: each metric's tier, the statistic of the " +
      "paired comparison and how much worse it may get and still pass, in its own direction. It decides GO, NO-GO or " +
      "INCONCLUSIVE."},
    table(["Metric", "Tier", "Stat", {t: "Passes if worse by at most", num: true}, {t: "Better", rest: true}],
      c.policy.map((p) => [termOf(p.metric_say, p.metric), p.tier, termOf(p.stat_say, p.stat), String(p.max_drop),
        p.direction]), {stack: "over"})) : null,
    c.external ? section(`Runs of ${c.external.stage}`, {id: "fw-ext-runs", count: c.external.runs.length},
    c.external.error ? note("warn", mask(sentence(c.external.error)))
      : c.external.runs.length ? table([{t: "Run", grow: true}, "Status", {t: "Started, UTC", shrink: true}, {t: "", act: true}],
        c.external.runs.map((r) => [refLink(`${c.external.stage}/${r.run_id}`, true), r.status ? statusPill(r.status) : dash(), utcCell(r.started),
          r.compare ? link(r.compare, "Compare with the run before") : dash()]))
        : empty(`No run of ${c.external.stage} yet.`)) : null,
    section("Gates", {count: c.gates.length},
      c.gates.length ? table(["Verdict", {t: "Gate", grow: true}, {t: upgraded ? "Upgrade" : "Version", shrink: !upgraded},
        {t: "When", shrink: true, title: "In UTC"}],
        c.gates.map((g) => [gatePill(g), h("span", {}, refLink(g.run, true), g.graded
          ? h("span", {class: "cell-sub"}, gradedTag(), ` ${mask(g.graded)}`) : null),
        g.upgrade && g.upgrade.text ? h("span", {class: "fw-named", title: upgradeTitle(g.upgrade, g.version), text: mask(g.upgrade.text)})
          : regKey(g.version), utcCell(g.at)]), {stack: "over"})
        : empty(c.pins ? `No gate of ${c.component} yet. A candidate first (the line prints its plan):` : "No gate yet.",
          c.pins ? flagged(`${CONFIG.cli} flywheel candidate create ${c.component}`) : null)));
  renderDetail(commandsGroup(c.commands));
}

// --- #/flywheel/review/<mine-run> ---------------------------------------------------------------------------------
// The page's decisions (memory only): mine run -> {key: null (undecided) | "keep" | <reason>}, and the note
const REVIEW = new Map();
const REVIEW_ST = new Map();   // dryRunForm state per mine run
const REVIEW_ITEMS = new Map();
// The viewer's decision bar and label: repainted with the cards
let VIEW_PICKS = null;
let VIEW_LABEL = null;
// Seconds before the event, so the lead-in shows
const LEAD_S = 2;
// bin/flywheel.py review --labels, scripts/flywheel/mining.py LABEL_FIELDS. One save takes at most LABELS_MAX labels
// (app_flywheel.py REVIEW_LABELS_MAX) in a body of at most BODY_MAX bytes (server.py)
const LABEL_FIELDS = ["outcome", "mode", "fault", "video_s", "note", "trigger"];
const LABELS_MAX = 200, BODY_MAX = 65536;
const labelKey = (launch, rollout) => `${launch}|${rollout}`;
const hasLabel = (x) => !!x && LABEL_FIELDS.some((k) => x[k] !== null && x[k] !== undefined && x[k] !== "");
// Only the fields with a value
const labelRow = (x) => Object.fromEntries([["launch", x.launch], ["rollout", x.rollout],
  ...LABEL_FIELDS.map((k) => [k, k === "note" ? String(x.note || "").trim() : x[k]])]
  .filter(([, v]) => v !== null && v !== undefined && v !== "" && !Number.isNaN(v)));
const OUTCOME_SAY = {fail: "Fail", pass: "Pass", "cannot-tell": "Cannot tell"};
const modeWord = (m) => (m === "off-road" ? "Off-road" : cap(String(m).replace(/-/g, " ")));
const FAULT_SAY = {ego: "The ego", unclear: "Unclear"};
const labelWords = (x, say) => [OUTCOME_SAY[x.outcome] || "No outcome", x.mode ? modeWord(x.mode) : null,
  x.fault === "ego" ? "ego at fault" : x.fault === "unclear" ? "fault unclear" : null,
  Number.isFinite(x.video_s) ? `at ${x.video_s.toFixed(1)} s` : null,
  x.trigger ? `${say || x.trigger} fired wrongly` : null].filter(Boolean).join(" · ");
// <driver>@alpagym:<run> is that driver, trained in AlpaGym
const policyWord = (p) => { const m = /^([^@]+)@alpagym:/.exec(String(p)); return m ? `${driverWord(m[1])} from AlpaGym` : driverWord(p); };
// nurec:<run-id>. Another scene (a clip's ground truth) has none
const nurecOf = (k) => (/^nurec:([0-9a-z]{26})$/.exec(String(k)) || [])[1] || null;
const sceneText = (s) => (nurecOf(s.key) ? `NuRec scene ${nurecOf(s.key)}` : s.key);
// AlpaSim writes videos/<scene>/<rollout>/<name>.mp4: the server lists the subfolders too
async function playRollout(videos, btn) {
  // aria-disabled, not disabled: a disabled button drops focus, and Escape would then return it to no button
  if (btn.getAttribute("aria-disabled") === "true") return;
  btn.setAttribute("aria-disabled", "true");
  try {
    const v = await api("/api/flywheel/video", {prefix: videos});
    if (v.key) openViewer("gpu", v.key, "video"); else announce("This launch has no rollout video.");
    if (!v.key) btn.replaceWith(h("span", {class: "fw-sub", text: "No video"}));
  } catch (e) { announce(`Could not list the videos: ${maskErr(e.message || String(e))}`); } finally { btn.removeAttribute("aria-disabled"); }
}
// The counts and the split are the Failure set's facts
function reviewHead(r, pill, prev) {
  return [crumbs(["Overview", "#/"], ["Flywheel", "#/flywheel"], ["Review"]),
    stepPager({href: `#/flywheel/review/${r.run_id}`, keys: ["review"]}),
    pageHeader("Review mined failures", {explain: "page:flywheel-review", status: pill,
      links: [link(runHref("gpu", "flywheel-mine", r.run_id), "Open the failure set", "quiet"),
        prev && String(prev.run || "").includes("/") ? link(runHref("gpu", ...String(prev.run).split("/")), "Newest review", "quiet") : null]})];
}
// side: the save's group at 960 px and wider, first: it is the page's task
function reviewDetail(r, side) {
  const c = r.counts || {};
  // A rollout that broke a rule did not pass. Failed is one that did not complete
  renderDetail(side || null, dgroup("Failure set", {}, facts([["Mine run", refLink(r.mine_run)],
    ["Source", r.source ? refLink(r.source) : null], ["Rules", r.rules || null],
    ["Scenes", `${r.scenes.length} with a failure`],
    ["Rollouts", c.failures !== undefined ? `${c.failures} of ${c.rollouts} did not pass` : null],
    ["Launches read", c.read !== undefined ? `${c.read} of ${c.launches}` : null],
    ["Split", r.split.checked ? r.split.file : "None: the training scenes were not checked"]])));
}
// From this width the detail panel is a column and holds the save (app.css .shell)
const WIDE_MQ = typeof matchMedia !== "undefined" ? matchMedia("(min-width: 960px)") : null;
function reviewPage(r) {
  const id = r.run_id;
  // No scene failed, or every scene is held out: no card and no tray
  if (!r.scenes.some((s) => s.training !== false)) {
    render(...reviewHead(r, status("idle", "Nothing to review")),
      empty(r.scenes.length ? "Every scene of this failure set is in the validation or gold set, so none can go to " +
        "training: there is nothing to keep. Mine a batch of training scenes for the next review."
        : "No rollout of the source batch broke a rule, so there is nothing to review. Mine a later batch when it has " +
        "failures."));
    reviewDetail(r);
    return;
  }
  if (!REVIEW.has(id)) {
    const prev = r.review || {};
    const kept = new Set(prev.keep || []), dropped = new Map((prev.drop || []).map((x) => [x.key, x.reason]));
    REVIEW.set(id, {d: Object.fromEntries(r.scenes.map((s) => [s.key, kept.has(s.key) && s.training !== false ? "keep" : dropped.get(s.key) || null])),
      note: prev.note || "",
      // The server refuses a save when a newer review came since (another tab or a terminal): it would undo that
      base: prev.run || null,
      // A save keeps the labels of rollouts that the page does not list: only the newest review counts, so a save
      // without them drops them
      labels: new Map((prev.labels || []).map((x) => [labelKey(x.launch, x.rollout), Object.fromEntries([["launch", x.launch],
        ["rollout", x.rollout], ...LABEL_FIELDS.map((k) => [k, x[k] === undefined ? null : x[k]])])]))});
  }
  const rv = REVIEW.get(id);
  const reasonWord = (x) => (r.reason_say || {})[x] || x;
  // A rollout takes a label when it has an index in the failure set
  const ROLLS = new Map();
  for (const s of r.scenes) for (const f of s.rollouts || []) if (Number.isInteger(f.rollout)) ROLLS.set(labelKey(f.run, f.rollout), {s, f});
  const lists = r.label_lists || {outcomes: [], modes: [], faults: []};
  const labelsOut = () => [...rv.labels.values()].filter(hasLabel).map(labelRow);
  const unlisted = () => [...rv.labels.entries()].filter(([k, x]) => !ROLLS.has(k) && hasLabel(x)).length;
  // Why a label cannot be saved, else "" (bin/flywheel.py review refuses it too)
  const labelWhy = (x) => {
    const at = hasLabel(x) && ROLLS.get(labelKey(x.launch, x.rollout));
    if (!at) return "";
    const end = at.f.video_len_s, d = rv.d[at.s.key];
    if (!x.outcome) return "choose the outcome of the label, or clear the label";
    if (x.outcome === "fail" && !x.mode) return "a fail needs its mode";
    if (x.video_s !== null && !(Number.isFinite(x.video_s) && x.video_s >= 0)) return "the second in the video is a number, 0 or more";
    if (x.video_s !== null && Number.isFinite(end) && x.video_s > end) return `${x.video_s} s is after the end of the video (${end.toFixed(1)} s)`;
    if (x.trigger && x.outcome !== "pass" && !(d && d !== "keep")) {
      return "a rule fired wrongly only on a pass or in a dropped scene: label it Pass, drop the scene, or choose no rule";
    }
    return "";
  };
  const labelBlank = (x) => {
    const w = labelWhy(x);
    return w ? `Rollout ${x.rollout} of ${sceneText(ROLLS.get(labelKey(x.launch, x.rollout)).s)}: ${w}.` : "";
  };
  const counts = () => {
    const vs = r.scenes.map((s) => [s, rv.d[s.key]]);
    return {kept: vs.filter(([, x]) => x === "keep").length, dropped: vs.filter(([, x]) => x && x !== "keep").length,
      undecided: vs.filter(([s, x]) => !x && s.training !== false).length, labelled: labelsOut().length};
  };
  const countText = () => {
    const c = counts();
    return `Kept ${c.kept} · Dropped ${c.dropped} · Undecided ${c.undecided} · Labelled ${c.labelled}`;
  };
  const head = h("span", {class: "fw-tray-count", "aria-live": "polite"});
  // Labels of unlisted rollouts (a scene's sixth failure on)
  const aside = h("p", {class: "fw-sub fw-tray-aside", hidden: true});
  let flow = null, ro = null;
  const sync = () => {
    head.textContent = countText();
    const n = unlisted();
    aside.hidden = !n;
    aside.textContent = n ? `${plural(n, "label")} on rollouts that this page does not list ${n === 1 ? "is" : "are"} ` +
      `kept as ${n === 1 ? "it is" : "they are"}.` : "";
    for (const card of document.querySelectorAll("#fw-cards .hit-card")) paintCard(card);
    if (VIEW_PICKS && VIEW_PICKS.isConnected) paintCard(VIEW_PICKS);
    if (VIEW_LABEL && VIEW_LABEL.isConnected && VIEW_LABEL.paint) VIEW_LABEL.paint();
    if (flow) flow.sync();
    if (ro) ro.sync();
    // Read-only, the tray holds the save line, so it shows once
    swapCommands(ro || blank(false) ? [] : [["Save the review (the plan)", cmd()]]);
  };
  // A card, or the viewer's bar with the same data-key and data-held
  function paintCard(card) {
    const k = card.dataset.key, x = rv.d[k];
    card.classList.toggle("fw-kept", x === "keep");
    card.classList.toggle("fw-dropped", !!x && x !== "keep");
    for (const b of card.querySelectorAll("button[data-pick]")) b.setAttribute("aria-pressed", String(b.dataset.pick === "keep" ? x === "keep" : !!x && x !== "keep"));
    const sel = card.querySelector("select.fw-reason");
    if (sel) { sel.hidden = !x || x === "keep"; if (x && x !== "keep") sel.value = x; }
    const word = card.querySelector(".fw-decided");
    if (word) word.replaceChildren(x === "keep" ? status("ok", "Keep") : x ? status("idle", `Drop: ${reasonWord(x)}`)
      : card.dataset.held === "1" ? status("idle", "Held out") : status("info", "Undecided"));
    // A quiet line: a label decides nothing
    const line = card.querySelector(".fw-labelled");
    if (line) {
      const rs = (r.scenes.find((s) => s.key === k) || {}).rollouts || [];
      const n = rs.filter((f) => hasLabel(rv.labels.get(labelKey(f.run, f.rollout)))).length;
      line.hidden = !n;
      line.textContent = n ? `Labelled ${n} of ${plural(rs.length, "rollout")}` : "";
    }
  }
  const decide = (k, v) => { rv.d[k] = v; sync(); };
  // The accessible names add the scene key
  const picks = (s, keys) => {
    const held = s.training === false;
    const keepBtn = held ? null : h("button", {type: "button", class: "small", "data-pick": "keep", "aria-keyshortcuts": keys ? "K" : null,
      "aria-label": `Keep ${s.key}`, onclick: () => decide(s.key, rv.d[s.key] === "keep" ? null : "keep")}, "Keep");
    const reason = h("select", {class: "fw-reason", "aria-label": `Why ${s.key} is dropped`, hidden: true},
      r.reasons.map((x) => h("option", {value: x, text: reasonWord(x)})));
    reason.addEventListener("change", () => decide(s.key, reason.value));
    const dropBtn = h("button", {type: "button", class: "small", "data-pick": "drop", "aria-keyshortcuts": keys ? "D" : null,
      "aria-label": `Drop ${s.key}`, onclick: () => { const x = rv.d[s.key]; decide(s.key, x && x !== "keep" ? null : reason.value || r.reasons[0]); if (!reason.hidden) reason.focus(); }}, "Drop");
    return h("div", {class: "fw-picks", role: "group", "aria-label": `Decision on ${s.key}`}, keepBtn, dropBtn, reason);
  };
  // A change goes into the page's labels at once. An empty label is none. sw: the switch between the scene's rollouts
  function labelForm(s, f, sw) {
    const k = labelKey(f.run, f.rollout), roll = `rollout ${f.rollout}`;
    const say = new Map((f.fired || []).map((m, i) => [m, (f.fired_say || [])[i] || m]));
    const get = () => rv.labels.get(k) || {launch: f.run, rollout: f.rollout, ...Object.fromEntries(LABEL_FIELDS.map((x) => [x, null]))};
    const bar = h("div", {class: "fw-label-bar"}, h("h3", {class: "fw-label-head", id: "fw-lab-head",
      text: Number.isInteger(f.rollout) ? `Label rollout ${f.rollout}` : "Label"}), sw);
    const box = h("section", {class: "fw-label", "aria-labelledby": "fw-lab-head"}, bar);
    if (!Number.isInteger(f.rollout)) {
      box.append(h("p", {class: "fw-sub", text: "The failure set names no index of this rollout, so it takes no label here."}));
      return box;
    }
    if (!CONFIG.operate) {
      const x = rv.labels.get(k);
      box.append(h("p", {class: "fw-label-words", text: hasLabel(x) ? labelWords(x, say.get(x.trigger)) : "Not labelled"}),
        hasLabel(x) && x.note ? h("p", {class: "fw-sub", text: `Note: ${x.note}`}) : null, operateNote("label rollouts"));
      return box;
    }
    const put = (patch) => {
      const x = {...get(), ...patch};
      if (hasLabel(x)) rv.labels.set(k, x); else rv.labels.delete(k);
      sync();
    };
    // A press on the pressed button takes it back. Only a fail keeps a mode and a fault (judge_check.check_answer).
    // Fail first: a rule found these failures
    const first = (o) => ["fail", "pass", "cannot-tell"].indexOf(o) >>> 0;
    const outcome = h("div", {class: "fw-picks fw-outcome", role: "group", "aria-labelledby": "fw-lab-out"},
      [...lists.outcomes].sort((a, b) => first(a) - first(b)).map((o) => h("button", {type: "button", class: "small", "data-outcome": o, onclick: () => {
        const was = get().outcome;
        put(was === o ? {outcome: null, mode: null, fault: null} : o === "fail" ? {outcome: o} : {outcome: o, mode: null, fault: null});
      }}, OUTCOME_SAY[o] || cap(o))));
    const mode = h("select", {id: "fw-lab-mode"}, h("option", {value: "", text: "Choose the mode"}),
      lists.modes.map((m) => h("option", {value: m, text: modeWord(m)})));
    mode.addEventListener("change", () => put({mode: mode.value || null}));
    const fault = h("select", {id: "fw-lab-fault"}, h("option", {value: "", text: "Not given"}),
      lists.faults.map((x) => h("option", {value: x, text: FAULT_SAY[x] || cap(x)})));
    fault.addEventListener("change", () => put({fault: fault.value || null}));
    const end = f.video_len_s;
    // Text, not number: a point in every locale, as on the time line. A comma reads as the point
    const at = h("input", {id: "fw-lab-at", type: "text", inputmode: "decimal", autocomplete: "off", spellcheck: "false",
      "aria-describedby": "fw-lab-at-hint"});
    at.addEventListener("input", () => {
      const t = at.value.trim().replace(",", ".");
      // video_text keeps what was typed (never sent), so a repaint shows the text that the reason names
      put({video_s: t === "" ? null : /^\d+(\.\d*)?$|^\.\d+$/.test(t) ? Number(t) : NaN, video_text: at.value});
    });
    const now = h("button", {type: "button", class: "small", onclick: () => {
      const v = $("viewer-body").querySelector("video");
      if (v && Number.isFinite(v.currentTime)) put({video_s: Math.round(v.currentTime * 10) / 10});
    }}, "Use the video's time");
    const rule = h("select", {id: "fw-lab-rule", "aria-describedby": "fw-lab-rule-hint"}, h("option", {value: "", text: "None"}),
      [...say].map(([m, w]) => h("option", {value: m, text: w})));
    rule.addEventListener("change", () => put({trigger: rule.value || null}));
    const noteIn = h("input", {id: "fw-lab-note", type: "text", maxlength: 300, autocomplete: "off", "aria-describedby": "fw-lab-note-hint"});
    noteIn.addEventListener("input", () => put({note: noteIn.value}));
    const clear = h("button", {type: "button", class: "quiet small fw-label-clear", onclick: () => {
      rv.labels.delete(k);
      sync();
      outcome.querySelector("button").focus();
    }}, "Clear the label");
    const why = h("p", {class: "field-error fw-label-why", role: "status"});
    const wrap = (el) => el.closest(".field-wrap");
    const fields = h("div", {class: "fw-label-fields"},
      h("div", {class: "field readout fw-label-out"}, h("span", {id: "fw-lab-out", text: "Outcome"}), outcome),
      formField("Mode", "fw-lab-mode", mode), formField("Fault", "fw-lab-fault", fault),
      // A label holds one control: the button stays outside it
      h("div", {class: "field-wrap fw-label-at"}, h("label", {class: "field", for: "fw-lab-at"}, "Second in the video"),
        h("div", {class: "fw-label-at-row"}, at, now),
      h("p", {class: "field-hint", id: "fw-lab-at-hint", text: Number.isFinite(end) ? `When it happens: 0 to ${end.toFixed(1)} s`
        : "When it happens: 0 s or later"})),
      say.size ? formField("Rule that fired wrongly", "fw-lab-rule", rule, "For a pass or a dropped scene: a rule that fired " +
        "on this rollout but should not have") : null,
      formField("Note", "fw-lab-note", noteIn, "Kept with the label. Do not write a result value of a PhysicalAI-AV suite " +
        "here: it is confidential."));
    wrap(noteIn).classList.add("fw-label-note");
    box.append(fields, h("div", {class: "fw-label-foot"}, why, clear));
    // A drop shows the rule
    box.paint = () => {
      const x = get(), d = rv.d[s.key], fail = x.outcome === "fail";
      for (const b of outcome.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.outcome === x.outcome));
      wrap(mode).hidden = !fail;
      wrap(fault).hidden = !fail;
      mode.value = x.mode || "";
      fault.value = x.fault || "";
      if (document.activeElement !== at) at.value = Number.isNaN(x.video_s) ? x.video_text || ""
        : Number.isFinite(x.video_s) ? String(x.video_s) : "";
      if (say.size) {
        wrap(rule).hidden = !(x.outcome === "pass" || (d && d !== "keep") || x.trigger);
        rule.value = x.trigger || "";
      }
      if (document.activeElement !== noteIn) noteIn.value = x.note || "";
      clear.hidden = !hasLabel(x);
      const w = labelWhy(x);
      why.hidden = !w;
      why.replaceChildren(...(w ? [mark("caution"), h("span", {text: sentence(w)})] : []));
    };
    box.classList.add("is-form");   // beside the video in a wide viewer (app.css)
    box.paint();
    return box;
  }
  // The title starts with the event, so a middle cut keeps it. btn: null from Previous and Next, whose focus moves to
  // the same button in the swapped viewer
  async function playFailure(s, f, btn, dir) {
    if (btn && btn.getAttribute("aria-disabled") === "true") return;
    if (btn) btn.setAttribute("aria-disabled", "true");
    try {
      const v = await api("/api/flywheel/video", {prefix: f.video});
      if (!v.key) {
        announce(`Rollout ${f.rollout} has no video.`);
        if (btn) btn.replaceWith(h("span", {class: "fw-sub", text: "No video"}));
        return;
      }
      const timed = Number.isFinite(f.video_s);
      const seek = (t) => {
        const el = $("viewer-body").querySelector("video");
        if (el) { el.currentTime = Math.min(t, Number.isFinite(el.duration) ? el.duration : t); el.play().catch(() => null); }
      };
      const roll = Number.isInteger(f.rollout) ? `rollout ${f.rollout}` : null;
      const name = [sceneText(s), roll].filter(Boolean).join(" · ");
      const tl = (f.marks || []).length ? clipTimeline({timeline: f.marks.map((m) => ({relation: m.kind, kind: m.say, start: m.at,
        end: null, point: true}))}, null, 0, {head: "Handover and failure", label: `Handover and failure of ${name}`, seek,
        cls: "is-rollout"}) : null;
      const rs = s.rollouts || [], i = rs.indexOf(f);
      const step = (j, d) => h("button", {type: "button", class: "small", "data-roll": d, disabled: j < 0 || j >= rs.length,
        "aria-label": `${d === "prev" ? "Previous" : "Next"} rollout of ${sceneText(s)}`,
        onclick: () => playFailure(s, rs[j], null, d)}, d === "prev" ? "Previous" : "Next");
      const sw = rs.length > 1 ? h("div", {class: "fw-roll", role: "group", "aria-label": `Rollouts of ${sceneText(s)}`},
        h("span", {class: "fw-roll-at", text: `${i + 1} of ${plural(rs.length, "rollout")}`}), step(i - 1, "prev"), step(i + 1, "next")) : null;
      VIEW_PICKS = h("div", {class: "fw-view-picks", "data-key": s.key, "data-held": s.training === false ? "1" : "0"},
        tl, h("div", {class: "fw-view-decide"}, h("span", {class: "fw-decided"}), picks(s, false)));
      VIEW_LABEL = labelForm(s, f, sw);
      paintCard(VIEW_PICKS);
      const after = document.createDocumentFragment();
      after.append(VIEW_PICKS, VIEW_LABEL);
      openViewer("gpu", v.key, "video", undefined, undefined, {at: timed ? Math.max(0, f.video_s - LEAD_S) : undefined,
        title: [f.metric_say, roll, sceneText(s)].filter(Boolean).join(" · "), after});
      // The viewer draws the video's box at once, so the time line can follow it now
      if (tl) followTime(tl, $("viewer-body").querySelector(".vt-box"));
      // The focus stays on Previous or Next in the swapped viewer, on the other one at the end of the list
      if (dir) {
        const b = VIEW_LABEL.querySelector(`button[data-roll="${dir}"]`);
        (b && !b.disabled ? b : VIEW_LABEL.querySelector(`button[data-roll="${dir === "prev" ? "next" : "prev"}"]`) || b).focus();
      }
    } catch (e) { announce(`Could not list the videos: ${maskErr(e.message || String(e))}`); } finally { if (btn) btn.removeAttribute("aria-disabled"); }
  }
  const card = (s) => {
    const held = s.training === false;
    const launch = s.launches[0];
    const fail = (s.rollouts || [])[0];
    const play = fail ? h("button", {type: "button", class: "quiet", "aria-label": `Play the failure of ${s.key}`,
      onclick: (e) => playFailure(s, fail, e.currentTarget)}, "Play the failure")
      : launch && launch.videos ? h("button", {type: "button", class: "quiet", "aria-label": `Play rollout of ${s.key}`,
        onclick: (e) => playRollout(launch.videos, e.currentTarget)}, "Play rollout") : null;
    const nr = nurecOf(s.key);
    const drivers = s.drivers.length ? h("span", {title: s.drivers.join(", "), text: s.drivers.map(policyWord).join(", ")}) : null;
    const el = h("li", {class: "hit-card fw-card", "data-key": s.key, "data-held": held ? "1" : "0", tabindex: 0,
      "aria-label": `${sceneText(s)}: ${plural(s.failures, "failure")}${held ? ", held out" : ""}`},
    h("div", {class: "hit-body"},
      nr ? h("p", {class: "hit-title fw-scene", title: s.scene}, "NuRec scene") : h("p", {class: "hit-title fw-key"}, fitName(s.key, s.scene)),
      nr ? h("p", {class: "hit-sub fw-scene-run"}, "of run ", idLink(runHref("gpu", "nurec", nr), nr)) : null,
      h("p", {class: "hit-sub"}, plural(s.failures, "failure"), drivers ? " · " : null, drivers),
      s.metrics.length ? h("ul", {class: "hit-tags", "aria-label": "Metrics that triggered"}, s.metrics.map((m, i) =>
        h("li", {class: "fw-metric", title: m, text: (s.metric_say || [])[i] || m}))) : null,
      fail && fail.metric_say && Number.isFinite(fail.at_s) ? h("p", {class: "hit-cap", text: `First: ${fail.metric_say}, ` +
        `${fail.at_s.toFixed(1)} s after the handover${Number.isInteger(fail.rollout) ? ` (rollout ${fail.rollout})` : ""}`}) : null,
      // mining.py _groups: every limit of the group broke
      s.groups && s.groups.length ? h("p", {class: "hit-cap", text: `All of: ${s.groups.join(", ")}`}) : null,
      s.odd.length ? h("ul", {class: "hit-tags", "aria-label": "ODD tags"}, s.odd.map((t, i) =>
        h("li", {title: mask(t), text: mask((s.odd_say || [])[i] || t)}))) : null,
      // mining.py rear_contact_only: a contact rule, no trigger of the ego's own
      s.rear_only ? h("p", {class: "hit-cap", text: "Rear contact only, not at fault" +
        (s.rear_only < s.failures ? `: ${s.rear_only} of ${plural(s.failures, "failure")}` : "")}) : null,
      held ? h("p", {class: "hit-cap"}, heldLine(s.held_out[0])) : null,
      h("p", {class: "fw-decided"}), h("p", {class: "fw-sub fw-labelled", hidden: true})),
    h("div", {class: "hit-acts"}, play, launch ? link(runHref("gpu", "alpasim", launch.run.split("/")[1]), "Open launch", "quiet") : null,
      picks(s, true)));
    return el;
  };
  // A scene key cuts in the middle when a card is narrower than it
  const grid = watchFit(h("ul", {class: "hit-grid", id: "fw-cards", "aria-label": `${plural(r.scenes.length, "scene")} of the failure set`},
    r.scenes.map(card)));
  // K and D act on the card of the focused control
  grid.addEventListener("keydown", (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.target.matches("select, input")) return;
    const c = e.target.closest(".fw-card");
    const b = c && ({k: "keep", d: "drop"})[e.key.toLowerCase()] && c.querySelector(`button[data-pick="${({k: "keep", d: "drop"})[e.key.toLowerCase()]}"]`);
    if (b) { e.preventDefault(); b.click(); }
  });
  const decisions = () => {
    const keeps = [], drops = [];
    for (const s of r.scenes) {
      const x = rv.d[s.key];
      if (x === "keep") keeps.push(s.key); else if (x) drops.push(`${s.key}:${x}`);
    }
    return {keep: keeps, drop: drops};
  };
  const noteIn = h("input", {id: "fw-note", type: "text", maxlength: 300, autocomplete: "off", value: rv.note,
    placeholder: "Needed when a reason is Other", "aria-describedby": "fw-note-hint"});
  noteIn.addEventListener("input", () => { rv.note = noteIn.value; sync(); });
  const noteField = h("div", {class: "field-wrap"}, h("label", {class: "field", for: "fw-note"}, "Note", noteIn),
    h("p", {class: "field-hint", id: "fw-note-hint", text: "Kept with the review. Do not write a result value of a " +
      "PhysicalAI-AV suite here: it is confidential."}));
  const request = (dryRun) => {
    const ls = labelsOut();
    return {mine_run: r.mine_run, ...decisions(), ...(rv.note.trim() ? {note: rv.note.trim()} : {}),
      ...(ls.length ? {labels: ls} : {}), ...(rv.base ? {base: rv.base} : {}), dry_run: dryRun};
  };
  // page: the page sends one request. The command to copy has no limit
  const blank = (page = true) => {
    const x = decisions(), ls = labelsOut();
    if (!x.keep.length && !x.drop.length && !ls.length) return "Keep or drop a scene, or label a rollout, to save a review.";
    if (x.drop.some((w) => w.endsWith(":other")) && !rv.note.trim()) return "A drop for Other needs a note.";
    for (const lab of rv.labels.values()) { const w = labelBlank(lab); if (w) return w; }
    if (page && (ls.length > LABELS_MAX || new Blob([JSON.stringify(request(false))]).size > BODY_MAX)) {
      return `This page saves up to ${LABELS_MAX} labels with short notes in one review: save this review in a ` +
        "terminal with a labels file (--labels FILE).";
    }
    return "";
  };
  // Each value quoted for a shell, as hints.cmd quotes. The labels go in a --labels file: their values never go on a
  // command line
  const cmd = () => {
    const x = decisions();
    const opt = (name, w) => `-${"-"}${name} ${/^[\w./:@=-]+$/.test(w) ? w : `'${w.replace(/'/g, "'\\''")}'`}`;
    return `${r.command} ${[...x.keep.map((k) => opt("keep", k)), ...x.drop.map((k) => opt("drop", k)),
      ...(rv.note.trim() ? [opt("note", rv.note.trim())] : []), ...(labelsOut().length ? ["--labels FILE"] : [])].join(" ")}` +
      `${CONFIG.aws_flags || ""}`;
  };
  let save, attempts = null;
  // Read-only: the tray gives the command to copy, so a dead Check and Save review never stand where the way forward
  // is
  if (!CONFIG.operate) {
    const box = h("div", {class: "cmds fw-tray-cmd"});
    ro = {sync: () => box.replaceChildren(...(blank(false) ? [h("p", {class: "empty-text", text: blank(false)})]
      : [trayCmd(cmd())]))};
    save = [box];
    // How to save from the page is extra information: below the tray, so the sticky tray stays low over the cards
    attempts = operateNote("save the review");
  } else {
    if (!REVIEW_ST.has(id)) REVIEW_ST.set(id, {dry: null, started: null, run: null});
    flow = dryRunForm({st: REVIEW_ST.get(id), items: REVIEW_ITEMS, route: "/api/flywheel/review/save", start: "Save review",
      unbilled: true, dry: "Check", again: "save the review", what: "the review", many: "reviews", here: "#/flywheel/review/",
      mine: (y) => y.flywheel_review === r.mine_run, fields: {note: [noteIn, "Note"]},
      req: request,
      blank,
      says: () => "Save review writes review.json of a flywheel-review run with your credentials. Nothing is billed.",
      confirm: (r0) => confirmDialog("Save the review?", [["Runs", code(`${CONFIG.cli} flywheel review`)],
        ["Failure set", code(r.mine_run)], ["Kept", String(r0.keep.length)], ["Dropped", String(r0.drop.length)],
        ["Undecided", `${counts().undecided}${counts().undecided ? ": they block training" : ""}`],
        ["Labelled", `${plural((r0.labels || []).length, "rollout")}${unlisted() ? `, ${unlisted()} of them not on this page` : ""}`],
        ["Writes", "catalog/runs/, catalog/status/ and runs/stage=flywheel-review/…/review.json, with your credentials"]],
      "Save review", "primary"),
      // The message is the form's live region: it says the next step too (the rail redraws with the next read)
      follow: (run, msg) => {
        if (run.exit_code !== 0 || !run.run_id) return;
        rv.base = `flywheel-review/${run.run_id}`;  // this save is the newest review now
        const next = counts().undecided ? "Next step: decide the undecided scenes, then save the review again."
          : "Next step: 3 Variants or 4 Export (both optional), or 5 Train.";
        msg.replaceChildren(note("info", ["Saved as ", link(runHref("gpu", "flywheel-review", run.run_id), `RUN_ID=${run.run_id}`, "mono"),
          `. ${next}`]));
        loadFlywheel(true).catch(() => null);
      }});
    save = [flow.actions, flow.msg];
    attempts = flow.list;   // below the tray: the tray stays low over the cards
  }
  const prev = r.review;
  // Below 600 px the tray is one line, so it covers no card's Keep and Drop (app.css)
  const body = h("div", {class: "fw-tray-body", id: "fw-tray-body"}, noteField, h("div", {class: "fw-tray-save"}, save));
  const fold = h("button", {type: "button", class: "quiet fw-tray-fold", "aria-expanded": "false", "aria-controls": "fw-tray-body",
    onclick: () => {
      const open = trayBox.classList.toggle("is-open");
      fold.setAttribute("aria-expanded", String(open));
      fold.textContent = open ? "Close" : "Note and save";
    }}, "Note and save");
  const trayBox = h("div", {class: "fw-tray", role: "region", "aria-label": "Save the review"},
    h("div", {class: "fw-tray-bar"}, h("strong", {class: "tray-title", text: "Review"}), head,
      h("span", {class: "fw-tray-keys"}, h("kbd", {text: "K"}), " keeps · ", h("kbd", {text: "D"}), " drops the focused card"),
      fold, aside),
    body);
  // 960 px and wider: the panel's first group, beside the cards. Narrower: the tray inside the cards' block, so it
  // sticks only while the cards show
  const cards = h("div", {class: "fw-review-cards"}, grid, trayBox);
  const side = dgroup("Save the review", {cls: "fw-side"});
  const inSide = () => trayBox.classList.contains("in-side");
  const place = () => {
    if (!cards.isConnected) return;   // another page
    const wide = !!WIDE_MQ && WIDE_MQ.matches;
    // A move blurs the field in use: it gets its focus back
    const had = trayBox.contains(document.activeElement) ? document.activeElement : null;
    if (wide !== inSide() || !trayBox.parentElement) (wide ? side : cards).append(trayBox);
    trayBox.classList.toggle("in-side", wide);
    // One landmark named Save the review
    if (wide) for (const a of ["role", "aria-label"]) trayBox.removeAttribute(a);
    else { trayBox.setAttribute("role", "region"); trayBox.setAttribute("aria-label", "Save the review"); }
    side.hidden = !wide;
    if (had && document.activeElement !== had) had.focus({preventScroll: true});   // (once its group shows)
    // the panel's name follows the groups that show
    if (side.parentElement) nameDetail(side.parentElement);
    document.documentElement.style.setProperty("--fw-tray-h", wide ? "0px" : `${trayBox.offsetHeight}px`);
  };
  if (WIDE_MQ) WIDE_MQ.onchange = place;
  // The tray's height is the page's bottom scroll padding, so no focused card hides under it (app.css --fw-tray-h)
  if (typeof ResizeObserver === "function") {
    new ResizeObserver(() => {
      if (trayBox.isConnected && !inSide()) document.documentElement.style.setProperty("--fw-tray-h", `${trayBox.offsetHeight}px`);
    }).observe(trayBox);
  }
  // A review that is not complete waits for you: (i), nothing is broken
  render(...reviewHead(r, status(prev && prev.complete ? "ok" : "info",
    prev ? (prev.complete ? "Reviewed, complete" : "Reviewed, not complete") : "Not reviewed"), prev), cards, attempts);
  reviewDetail(r, side);
  place();
  sync();
}

// --- The Decision panel of a gate's or a library batch's run page ----------------------------------------------------
const DECIDE_ST = new Map();   // dryRunForm state per gate and decision (a redraw keeps a passed check)
const DECIDE_ITEMS = new Map();
const DECIDE_IN = new Map();   // the typed note and override per gate
// An approval needs the live version unchanged since the gate ran and a comparable pair
const approvable = (d) => d.approve && !d.stale && d.comparable;
// The last step of a human gate keeps every caveat in sight
const decideTitle = (verb, d) => `${verb === "approve" ? "Approve" : "Reject"} ${d.upgrade && d.upgrade.text
  ? mask(d.upgrade.text) : `${d.component} ${key12(d.version)}`} (${gateSays(d)})?`;
// The decision's plans for the run page's Commands group, in both modes
const decideCmds = (d) => [approvable(d) ? {say: "Approve the candidate (the plan)", cmd: d.commands.approve, keys: decideKeys(d)} : null,
  {say: "Reject it, with a note (the plan)", cmd: d.commands.reject, keys: decideKeys(d)}];
// Read-only: the next step's plan first, the others closed under it. With no next step, each plan shows
function gatePlans(d, canApprove) {
  const next = decideWay(d)[2];
  const say = (text, cmd) => [h("p", {class: "cmd-say", text}), flagged(cmd, decideKeys(d))];
  if (!next) {
    return [canApprove ? say("Approve:", d.commands.approve) : null, say("Reject, with a note (the plan):", d.commands.reject)];
  }
  const others = [canApprove ? ["Or approve it (the plan)", d.commands.approve] : null,
    ["Or reject it, with a note (the plan)", d.commands.reject]].filter((p) => p && p[1] !== next);
  return [flagged(next, decideKeys(d)), ...others.map(([t, cmd]) => h("details", {class: "disclosure fw-other"}, h("summary", {text: t}),
    flagged(cmd, decideKeys(d))))];
}
function decisionBody(id, d, plugin) {
  const what = `${d.component} ${key12(d.version)}`;
  const from = plugin ? "batch" : "gate";
  const words = d.upgrade && d.upgrade.text ? `The upgrade ${mask(d.upgrade.text)}` : plugin && d.driver
    ? `The driver ${driverWord(d.driver)}` : `${cap(d.component)} ${key12(d.version)}`;
  // A plugin's batch is the evidence, its Policy candidate run the version. A training batch has no verdict
  const head = plugin ? note("", [d.train ? "Training batch for " : `Library batch ${d.verdict || "without a verdict"} for `,
    d.driver ? `the driver ${driverWord(d.driver)}` : code(what), ", the Policy candidate ", refLink(d.candidate),
    `. Registry state: ${d.state || "no record"}.`])
    : h("p", {class: "fw-lead"}, gateHead(d));
  if (!d.approve && !d.reject) {
    return [note("", [`${words} is ${d.state || "not in the registry"}: nothing to decide here. `,
      link(`#/flywheel/component/${enc(d.component)}`, "Open the component")])];
  }
  const canApprove = approvable(d);
  // Before Approve. A training batch never approves: the launcher refuses, also with an override
  const warn = [d.train ? note("warn", "A training batch ran on scenes that a driver may train on: it is never the " +
    "evidence of an approval. Approve from a batch of a validation or gold library that runs this candidate.") : null,
  // A gate's first line already says to gate stale evidence again, unless it is confounded: then it says reject
  d.graded_by === "plugin" ? note("warn", GRADED_NOTE) : null,
  d.stale && (plugin || d.state === "confounded") ? note("warn", "The approved live version changed since this gate ran: the evidence is stale. Run the gate again before an approval.") : null,
    !d.comparable ? note("warn", `The gate's pair is not comparable (${d.diff}): no approval from it.`) : null].filter(Boolean);
  if (!CONFIG.operate) {
    return [head, ...warn, h("div", {class: "cmds"}, plugin ? [
      canApprove ? [h("p", {class: "cmd-say", text: "Approve:"}), flagged(d.commands.approve, decideKeys(d))] : null,
      h("p", {class: "cmd-say", text: "Reject, with a note (the plan):"}), flagged(d.commands.reject, decideKeys(d))] : gatePlans(d, canApprove)),
    operateNote("decide")];
  }
  const typed = DECIDE_IN.get(id) || {decision: canApprove && !d.override ? "approve" : "reject", note: "", override: ""};
  DECIDE_IN.set(id, typed);
  const sel = h("select", {id: "fw-decision", "aria-describedby": "fw-decision-hint"},
    [canApprove ? h("option", {value: "approve", text: "Approve"}) : null, h("option", {value: "reject", text: "Reject"})].filter(Boolean));
  sel.value = typed.decision;
  const noteIn = h("input", {id: "fw-dnote", type: "text", maxlength: 300, autocomplete: "off", value: typed.note,
    placeholder: "Why", "aria-describedby": "fw-dnote-hint"});
  const overIn = h("input", {id: "fw-override", type: "text", maxlength: 300, autocomplete: "off", value: typed.override,
    placeholder: "Why this result is approved anyway", "aria-describedby": "fw-override-hint"});
  const overField = h("div", {class: "field-wrap fw-override"}, h("label", {class: "field", for: "fw-override"}, "Override", overIn),
    h("p", {class: "field-hint", id: "fw-override-hint"}, mark("caution"),
      ` The verdict is ${d.verdict || "missing"}, not ${plugin ? "PASS or GO" : "GO"}: an approval needs the reason, which the record keeps.`));
  const formSlot = h("div", {class: "fw-decide-form"});
  let shown = null;   // the launch whose end the panel has said
  const build = () => {
    const verb = typed.decision;
    overField.hidden = !(verb === "approve" && d.override);
    const key = `${id}|${verb}`;
    if (!DECIDE_ST.has(key)) DECIDE_ST.set(key, {dry: null, started: null, run: null});
    const flow = dryRunForm({st: DECIDE_ST.get(key), items: DECIDE_ITEMS, route: "/api/flywheel/decide",
      start: verb === "approve" ? "Approve" : "Reject", unbilled: true, dry: "Check", again: `${verb} it`, what: "the decision",
      many: "decisions", here: location.hash, mine: (y) => y.flywheel_decision === `${d.component} ${d.version}`,
      fields: {note: [noteIn, "Note"], override: [overIn, "Override"]},
      req: (dryRun) => ({...(plugin || {gate: id}), decision: verb, ...(typed.note.trim() ? {note: typed.note.trim()} : {}),
        ...(verb === "approve" && d.override && typed.override.trim() ? {override: typed.override.trim()} : {}), dry_run: dryRun}),
      blank: () => (verb === "reject" && !typed.note.trim() ? "A reject needs a note."
        : verb === "approve" && d.override && !typed.override.trim() ? `An approval of a verdict that is not ${plugin ? "PASS or GO" : "GO"} needs an override reason.` : ""),
      says: () => `${verb === "approve" ? "Approve" : "Reject"} writes the registry record with your credentials. Nothing is billed and nothing is deployed.`,
      // The owner's human gate: after a passing check, a confirmation names what it records (Cancel has the focus)
      confirm: (r0) => confirmDialog(decideTitle(verb, d), [["Command", code(`${CONFIG.cli} flywheel registry ${verb}`)],
        ["Version", [code(what), d.state ? ` (${d.state})` : ""]], ["Evidence", code(plugin ? d.batch : d.gate)],
        ["Verdict", d.verdict || "missing"], (d.warnings || []).length ? ["Warnings", h("ul", {class: "plain"},
          d.warnings.map((w) => h("li", {text: mask(w)})))] : null,
        (d.checks || []).length ? ["Metrics to look at", h("ul", {class: "plain"},
          d.checks.map((c) => h("li", {text: mask(c)})))] : null,
        r0.note ? ["Note", r0.note] : null, r0.override ? ["Override", r0.override] : null,
        ["Writes", "The registry record (registry/ of the artifacts bucket), with your credentials. Nothing is billed and nothing is deployed."]]
        .filter(Boolean), verb === "approve" ? "Approve" : "Reject", "primary"),
      follow: (run, msg) => {
        if (run.exit_code !== 0 || shown === run.id) return;
        shown = run.id;
        const next = (run.lines || []).filter((l) => l.startsWith("next: ")).pop();
        // The live region says the loop's next step too
        const step = plugin ? (verb === "reject" ? "9 Cycle" : "8 Registry") : verb === "reject" ? "5 Cycle" : "4 Deploy";
        msg.replaceChildren(note("info", [`${verb === "approve" ? "Approved" : "Rejected"}: `, code(what), ". ",
          next ? prose(sentence(next.slice(6))) : "", ` Next step: ${step}.`]),
        ...(verb === "approve" && next && next.includes("infra deploy") ? [h("p", {class: "cmd-say",
          text: "Then deploy it. This page never deploys:"}), flagged(d.deploy)] : []));
        loadFlywheel(true).catch(() => null);
      }});
    noteIn.oninput = () => { typed.note = noteIn.value; flow.sync(); };
    overIn.oninput = () => { typed.override = overIn.value; flow.sync(); };
    formSlot.replaceChildren(flow.actions, flow.msg, flow.list);
  };
  sel.addEventListener("change", () => { typed.decision = sel.value; build(); });
  build();
  // Stale: the plan to gate it again follows the first line. A reject stays possible
  const regate = !plugin && d.stale && d.commands.gate ? h("div", {class: "cmds"}, flagged(d.commands.gate)) : null;
  return [head, regate, ...warn,
    h("div", {class: "fields fw-decide-fields"},
      h("div", {class: "field-wrap"}, h("label", {class: "field", for: "fw-decision"}, "Decision", sel),
        h("p", {class: "field-hint", id: "fw-decision-hint", text: canApprove ? "Approve the candidate, or reject it." : `Only a reject is possible from this ${from}.`})),
      h("div", {class: "field-wrap"}, h("label", {class: "field", for: "fw-dnote"}, "Note", noteIn),
        h("p", {class: "field-hint", id: "fw-dnote-hint", text: "Needed for a reject. Kept in the record. Do not write a " +
          "result value of a PhysicalAI-AV suite here."})),
      overField),
    formSlot];
}
// Only on an ended gate's page: the gate writes gate.json before its run ends, so a 404 is a gate that stopped before
// its verdict, or no Spec. plugin: {batch, candidate} run IDs. onReady(cmds) gets the plans when a decision waits.
// tools: the right side of the panel's head
function decisionBlock(id, onReady, plugin, tools) {
  const box = h("div", {class: "fw-decision"}, h("p", {class: "empty-text", text: `Reading the ${plugin ? "batch" : "gate"} and its record…`}));
  const key = plugin ? `${plugin.batch}|${plugin.candidate}` : id;
  (async () => {
    let d;
    try { d = await api("/api/flywheel/decision", plugin || {gate: id}); } catch (e) {
      box.replaceChildren(e.status === 404 ? note("", e.message) : errorBox(e, "Could not read the decision."));
      return;
    }
    box.replaceChildren(...decisionBody(key, d, plugin).filter(Boolean));
    if ((d.approve || d.reject) && onReady) onReady(decideCmds(d));
  })();
  return section("Decision", {id: "run-decision", cls: "fw-decide", tools, info: "The owner decides on the evidence of this page. " +
    "Check runs the plan of the decision; Approve or Reject unlocks when that check passes for the same input, then asks " +
    "for a confirmation that names the version, its verdict and the gate's warnings. An " +
    "approval of a verdict that is not GO needs an override reason, a reject a note: the record keeps both. The page " +
    "never deploys."}, box);
}

// --- #/flywheel/compare/<stage>/<a>/<b>: two runs of one external stage -------------------------------------------
// The external tool marks a result.json block to compare ("compare": true). Next round starts only after a passing
// plan
const CONTINUE_ST = new Map();   // dryRunForm state per run and options (a redraw keeps a passed plan)
const CONTINUE_ITEMS = new Map();
const CONTINUE_IN = new Map();   // the options ticked per run
function nextRound(x) {
  if (x.why) return [note("", mask(sentence(x.why)))];
  // A trial stays RUNNING between rounds: the external plan says when a step still works
  const state = h("p", {class: "cmd-say"}, "Run ", code(x.ref), ": ", statusPill(x.status));
  if (!CONFIG.operate) {
    return [state, h("div", {class: "cmds"}, h("p", {class: "cmd-say", text: "The plan of the next round (you add --yes in your terminal):"}),
      flagged(x.command)), operateNote("start the next round")];
  }
  const picked = CONTINUE_IN.get(x.ref) || new Set();
  CONTINUE_IN.set(x.ref, picked);
  const boxes = x.options.map((o, i) => {
    const box = h("input", {type: "checkbox", id: `fw-opt-${i}`, checked: picked.has(o)});
    box.addEventListener("change", () => { if (box.checked) picked.add(o); else picked.delete(o); build(); });
    return h("label", {class: "check", for: `fw-opt-${i}`}, box, h("code", {text: o}));
  });
  const slot = h("div", {class: "fw-decide-form"});
  const build = () => {
    const opts = x.options.filter((o) => picked.has(o));
    const key = `${x.ref}|${opts.join(" ")}`;
    if (!CONTINUE_ST.has(key)) CONTINUE_ST.set(key, {dry: null, started: null, run: null});
    const st = CONTINUE_ST.get(key);
    // start_words: from the plan's own start line. None: the plan starts nothing now
    const idle = () => { const d = st.dry; return d && d.done && d.ok && !d.start_words
      ? (d.start_why ? mask(sentence(d.start_why)) : "The plan starts nothing now (a step still works, or the run is done): Plan again later.")
      : null; };
    const flow = dryRunForm({st, items: CONTINUE_ITEMS, route: "/api/flywheel/continue",
      start: "Start round", dry: "Plan", again: "start the round", what: "the round", many: "rounds", here: location.hash,
      mine: (y) => y.flywheel_continue === x.ref, blank: () => "", hold: idle,
      req: (dryRun) => ({run: x.ref, options: opts, dry_run: dryRun}),
      // Only a plan that found a start says what Start bills
      says: (d) => (d && d.start_words ? "Start round runs the external tool's command with --yes and your credentials: " +
        "it bills as its plan says." : null),
      // Command: the exact words that run. r.plan names the plan: the server refuses when another plan is newer
      confirm: (r, dry) => { r.plan = dry.id; return confirmDialog("Start the next round?", [["Command", code(dry.start_words.join(" "))],
        ["Run", code(x.ref)], ["Status", statusPill(x.status)], ["Component", code(x.component)],
        // The plan's output is the only cost basis of an external tool
        ["Plan output", h("pre", {text: mask((dry.lines || []).slice(-8).join("\n")) || "(no output)"})],
        ["Bills", "The instances and drives of the plan output above, with your credentials"]], "Start round", "billed"); }});
    slot.replaceChildren(flow.actions, flow.msg, flow.list);
  };
  build();
  return [state, note("", ["The external tool's command of the Spec's component ", code(x.component), ": ",
    // The resolved path is in the start's confirm
    code([x.argv[0].split("/").pop(), ...x.argv.slice(1)].join(" ")), ". Plan prints what it writes, the instances, the drives and its cost estimate; nothing starts."]),
  boxes.length ? h("fieldset", {class: "fields"}, h("legend", {text: "Options (from the Spec)"}), boxes) : null, slot];
}
function extComparePage(d) {
  const strip = h("ul", {class: "bn-strip", "aria-label": "Is the comparison fair?"}, d.strip.map((x) => h("li", {},
    status(x.kind, x.part), h("span", {class: "bn-strip-word", text: mask(x.word)}))));
  // 12 hex digits of a digest, so the field name keeps its width
  const val = (v) => {
    if (!v) return dash();
    const m = mask(v), dg = /^(sha256:)?[0-9a-f]{40,}$/.test(m);
    return h("span", {class: "mono wrap", text: dg ? m.replace(/^((?:sha256:)?[0-9a-f]{12})[0-9a-f]+$/, "$1…") : m, title: dg ? m : null});
  };
  const rows = d.rows.length ? table(["Role", {t: "Field", cls: "wrap"}, {t: "A", cls: "wrap"}, {t: "B", rest: true, cls: "wrap"}],
    d.rows.map((r) => [r.role, code([r.part, r.name].filter(Boolean).join(".")), val(r.a), val(r.b)]))
    : empty("No recorded field differs.");
  const side = (s, t, i) => {
    const x = d[s].blocks.find((b) => b.title === t);
    return h("div", {class: "fw-compare-side"}, h("h3", {class: "fw-sub-head"}, h("span", {class: "bn-side-tag", text: s.toUpperCase()}),
      " ", refLink(d[s].ref, true)), x ? resultBlock("gpu", {...x, open: true}, `fw-cmp-${s}-${i}`) : empty("Not in this run's result.json."));
  };
  const blocks = d.titles.length ? d.titles.map((t, i) => section(t, {id: `fw-cmp-${i}`},
    h("div", {class: "fw-compare", role: "group", "aria-label": `${t}: A and B`}, side("a", t, i), side("b", t, i))))
    : [section("Results", {}, empty("Neither run's result.json marks a block to compare (\"compare\": true)."))];
  const notes = d.notes.length ? h("details", {class: "disclosure", "data-key": "fw-cmp-notes"}, h("summary", {text: `Notes (${d.notes.length})`}),
    d.notes.map((t) => note("", mask(t)))) : null;
  render(crumbs(["Overview", "#/"], ["Flywheel", "#/flywheel"], [`${d.stage}: compare`]),
    pageHeader(`${d.stage}: B against A`, {status: [status(d.strip[1].kind, cap(d.verdict)), d.confidential ? confTag() : null],
      context: h("span", {}, "A ", refLink(d.a.ref, true), ", B ", refLink(d.b.ref, true))}),
    section("Is the comparison fair?", {id: "fw-cmp-strip", info: "From runs diff of the two run.json files: one change is " +
      "attributable, more are confounded. A row's role says whether it is a change or follows one."}, strip, rows),
    ...blocks, section("Next round of B", {id: "fw-cmp-next"}, nextRound(d.next)), notes);
  renderDetail(commandsGroup([d.command, d.next.command].filter(Boolean)));
}

// A cycle (#/flywheel/cycle/<run-id>) is its run page (router.js)
async function viewFlywheel(sub, arg, refresh, more) {
  if (sub === "compare") extComparePage(await api("/api/flywheel/compare", {run_a: `${arg}/${(more || [])[0] || ""}`,
    run_b: `${arg}/${(more || [])[1] || ""}`}));
  else if (sub === "component") componentPage(await api("/api/flywheel/component", {name: arg || ""}));
  else if (sub === "review") reviewPage(await api("/api/flywheel/review", {run: arg || ""}));
  else if (sub === "export") exportPage(await api("/api/flywheel/export", {ref: arg || ""}));
  else flywheelPage(await loadFlywheel(refresh === true));
}

export {loadFlywheel, renderBand, decisionBlock, viewFlywheel, refLink, refShort, refText, flagged, componentRows, ARTEFACT_SAY,
  candidateRows, waitRow, stepPager, playRollout, policyWord, tailWhole};

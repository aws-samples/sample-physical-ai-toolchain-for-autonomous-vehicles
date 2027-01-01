// The run, execution, drive, job and folder pages.

import {$, h, svg, enc, keep, mask, maskErr, link, code, pathCode, prose, flagWords, ext, extMark, runHref, runsDir, plural, countWord, cap, sentence, listJoin, ago, when,
  dash, none, timeEl, whenEl, utcCell, dur, between, soFar, size, mark, status, statusPill, stateOf, lookKind, limitText,
  bucketWord} from "./dom.js";
import {CONFIG, api, post, launchEnd, stepOfDir, stepCrumb, cli, isCmd} from "./api.js";
import {whenCell, render, section, readout, infoButton, popover, wirePopover, closePopovers, dgroup, renderDetail, facts, factsPanel,
  sfnSlot, note, errorBlock, confirmDialog, copyButton, copyCmd, commandsGroup, swapCommands, nextCmd, clampBox, empty, crumbs, breakable, pageHeader, lampGroup, whyOn, runLamp, jumpTo, jumpRow, table, filterable,
  kv, idLink, fitName, fitIds, nameEl, nameCol, monoLink, VIEW_LABEL, viewButton, pretty, openViewer, via, runStart, limitAbout, allocatedAbout,
  runTable, runCol, runsTable, capRows, keyName, filesTable, resultsGrid, figureGrid, launchStageOf, trackingGroup, overdueLamp,
  readOnlyBody, RO_TITLE, ROLAUNCH, loading, errorBox, IDENTITY, identityKeys, SENSOR_KEYS, nameTables, idBox, markScrollers, FLYWHEEL_RUNS, confTag, gradedTag, harvestTag, watchFit,
  timesLine, plainWhy, failedChecks, fixSection, commandsSection, announce, stageWord, jobsTable,
  bucketFact,
  markScroll, nameOfRun, driveOfUri, nvidiaModel, ULID, valWord, driverSay, startKey, startWord, besideLamp,
  resultLine} from "./parts.js";
import {CHART_OPEN, chartId, csvChart, closeChart, sfnAbout, smWords, LIT_WORD, LIT_KIND, litStates, machineDef,
  machineLabel, waterfall, lineFigures} from "./graphs.js";
import {hitGrid, hitRows, hitViews, addAll, playable, clipWindowSection, clipPreview, reducedMotion, CAPTION_WITHHELD,
  HELD_BLOCKED, heldWhy, heldBlocked, heldPlans, clipHref, viewClip, hitChips, plusTags, followTime, rolloutEvents,
  wantPoster} from "./hits.js";
import {camSet, camsOf, camAt, camName, camPlayer, playCams, indexCamName, isBev} from "./cams.js";
import {boardTable, boardMarks, whyLine, driveFix, howToFix, fixCmds, rigPart, reasonWords, KIND_WORD} from "./overview.js";
import {ncorePath, openInNcore, deskButton, INSTANCE_STATE, showOutput, searchWith, stationOf, searchWords, noHitsParts,
  condsSaid, uriText, keyLabel, searchMine} from "./ops.js";
import {again, markStation, stageOfMachine} from "./router.js";
import {decisionBlock, componentRows, ARTEFACT_SAY, candidateRows, stepPager, playRollout, policyWord, refLink} from "./flywheel.js";
import {stepsSection} from "./steps.js";

// The steps of each Flywheel record page (lib.flywheel turn_steps), for its turn's pager under the crumbs
const FW_STEP_OF = {"flywheel-mine": ["mine"], "flywheel-review": ["review"], "flywheel-generate": ["variants"],
  "flywheel-candidate": ["candidate"], "flywheel-gate": ["gate"], "flywheel-cycle": ["cycle"], alpagym: ["train"],
  "alpasim-batch": ["test"], improve: ["test"]};

// launchLike: relaunch with the recorded params and inputs (/api/run relaunch). The
// server keeps only the keys that match the allowlist and format of the stage in stages.py. A free value without a
// format or a weight without a sha256 pin goes on # lines, which Launch does not send.
// src: [b, dir, id] of the source run (Launch's Parameters from).
const launchHref = (stage, lines, src) => `#/launch/${enc(stage)}/${enc(lines.join("\n"))}${src ? `/${src.map(enc).join("/")}` : ""}`;
// A key that Launch does not fill: what to do, then # KEY=VALUE, so that deleting "# " gives the value. A free-form
// value is the server's shown form (a placeholder unless it is one printable line)
const namedLines = (n) => [n.refused ? `# ${n.key} from the source run: ${n.note || n.why}`
  : n.folder ? `# ${n.key} from the source run (${n.note || n.why}): set it to the inputs to use under this folder`
    : `# ${n.key} from the source run (${n.note || n.why}): check it, then remove the # to use it`,
`# ${n.key}=${n.shown !== undefined ? n.shown : n.value}`];
// Drops each key's line and both of its namedLines
const withoutKeys = (lines, keys) => lines.filter((l) => !keys.some((k) => [`${k}=`, `# ${k}=`, `# ${k} from the source run`]
  .some((p) => l.startsWith(p))));
function launchLike(rl, src) {
  if (!CONFIG.launch || !rl || !CONFIG.launch.stages[rl.stage]) return null;
  const lines = [...Object.entries(rl.params || {}).map(([k, v]) => `${k}=${v}`),
    ...(rl.named || []).flatMap(namedLines)];
  const to = (xs) => launchHref(rl.stage, xs, src);
  // Read-only: the same Launch page builds the command line
  const ro = !CONFIG.operate;
  if (!lines.length) {
    return [h("a", {href: to([]), class: "btn", title: ro ? ROLAUNCH : "This run recorded no parameters; Launch opens with the stage defaults"},
      ro ? "Build command" : `Launch ${STAGE_NAME[rl.stage] || rl.stage}`)];
  }
  // Continue: a run that used up its attempts resumes from resume/state.json, which the server and bin/run-gpu.sh
  // check. A # line names each identity key that run.json does not record (rl.resume_unrecorded): a wrong value
  // passes the dry run but stops the billed instance
  const more = rl.resume ? Object.entries(rl.resume) : [];
  const unrec = rl.resume_unrecorded || [];
  const resume = [...withoutKeys(lines, more.map(([k]) => k)), ...more.map(([k, v]) => `${k}=${v}`),
    ...(unrec.length ? [`# ${unrec.join(", ")}: not recorded by the source run; set ${unrec.length === 1 ? "it" : "them"} ` +
      "as in the original run, or the instance stops at its identity check"] : [])];
  const contLabel = ro ? "Build command: continue" : "Continue this run";
  // resume_off: a value it sends is a location that a launch refuses. The button stays, disabled, with the reason
  const cont = !more.length ? null : rl.resume_off ? continueOff(rl.resume_off, contLabel)
    : h("a", {href: to(resume), class: "btn", title: (ro ? "Read-only: shows the command with " : "Opens Launch with the same lines plus ") +
      `${more.map(([k, v]) => `${k}=${v}`).join(" ")}: the run continues from this run's saved state instead of starting ` +
      "again. Keys that the run did not record must be set as in the original run, or the instance stops at its " +
      `identity check.${ro ? "" : " The dry run and the confirmation stay."}`}, contLabel);
  return [h("a", {href: to(lines), class: "btn",
    title: ro ? "Read-only: opens Launch with this run's parameters and shows the command to run in your terminal"
      : "Opens Launch with this run's stage, parameters and recorded inputs. The dry run and the confirmation stay."},
  ro ? "Build command" : "Launch with these parameters"), cont];
}
// The reason is the button's accessible description; an S3 URI wraps only after a "/" (uriText)
let OFF_N = 0;
function continueOff(why, label) {
  const id = `continue-off-${++OFF_N}`;
  return [h("button", {type: "button", class: "small", disabled: true, "aria-describedby": id}, label), " ",
    h("span", {class: "why", id}, uriText(maskErr(why)))];
}
// Copy CLI command: the server's plan line that runs an ended run again (never --yes). A line that leaves out recorded
// values says so in sight: it is not the same run
let LEFT_N = 0;
// refused_say in words, never a Python list. It parses the messages of stages.validate_params and app.py
const quoted = (s) => [...s.matchAll(/'([^']*)'/g)].map((x) => x[1]);
const orList = (s) => s.replace(/, (?=[^,]*$)/, " or ");
function refusedWords(t) {
  const s = String(t).replace(/^[a-z0-9-]+: (?=\[|set |its |[A-Z-])/, "");
  let m = /^\[(.*?)\] required$/.exec(s) || /^its record has no (.+)$/.exec(s);
  if (m) return `the run did not record ${m[1].includes("'") ? listJoin(quoted(m[1])) : m[1]}`;
  m = /^set exactly one of (.+) \(got (.+)\)$/.exec(s);
  if (m) return m[2] === "none" ? `the run did not record its input, one of ${orList(m[1])}`
    : `the run recorded more than one input: ${listJoin(quoted(m[2]))}`;
  m = /^set only one of (.+)$/.exec(s);
  if (m) return `the run recorded more than one of ${orList(m[1])}`;
  return s;
}
function relaunchCopy(rl, notesAt) {
  if (rl && rl.cmd_refused) {
    // the reason in sight next to it (a refused action says why where it is); the next step in the title
    const why = "Its recorded values do not pass the launch checks, so there is no CLI command. Launch with these " +
      "parameters (read-only: Build command) shows why";
    // the check that the recorded values fail, when the server names it
    // the check's own text (its keys) in the title, beside the next step
    return h("span", {class: "log-why", title: rl.refused_why ? `${why}. The check: ${maskErr(rl.refused_why)}` : why},
      rl.refused_why ? ["No CLI command: ", ...flagWords(maskErr(refusedWords(rl.refused_say || rl.refused_why)))]
      : "No CLI command: its recorded values fail the launch checks");
  }
  if (!rl || !rl.cmd) return null;
  // one look on every run head, with or without its caption (.relaunch-copy)
  const c = copyButton(rl.cmd, "Copy CLI command", "Copy the CLI command that runs this run again");
  c.classList.add("relaunch-copy");
  const btn = c.firstChild;
  btn.title = "Copies the plan line that runs this run again with its recorded parameters, with this page's region " +
    "and profile. Add --yes in your terminal to start it. The text under it on this page names what it leaves out.";
  // One pattern: the flag that the copied command takes (the CLI's name for it), then in words what it is or why it
  // is left out (--wiz-extra: the extra AlpaSim settings; --checkpoint-s3: no sha256 pin)
  const LEFT_WORDS = {WIZ_EXTRA: "the extra AlpaSim settings"};
  const leftWhy = (n) => LEFT_WORDS[n.key] || (/sha256 pin/.test(n.why || "") ? "no sha256 pin" : null);
  const flag = (k) => ((CONFIG.launch || {}).flags || {})[k] || `--${String(k).toLowerCase().replace(/_/g, "-")}`;
  const keys = (rl.named || []).map((n) => mask(leftWhy(n) ? `${flag(n.key)}: ${leftWhy(n)}` : flag(n.key)));
  if (!keys.length) return c;
  const id = `relaunch-left-${++LEFT_N}`;
  btn.setAttribute("aria-describedby", id);
  return h("span", {class: "with-caption"}, c, h("span", {id, class: "left-out"}, "Leaves out ",
    h("button", {type: "button", class: "quiet left-out-keys", title: "Go to how to add them",
      onclick: () => jumpTo(notesAt)}, keys.join("; "))));
}
// Page text, never part of the copied line: cmd_notes and, with resume, the unrecorded identity keys
const andJoin = (xs) => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);
function relaunchNotes(rl, resume) {
  const unrec = resume ? rl.resume_unrecorded || [] : [];
  return [...(rl.cmd_notes || []),
    ...(unrec.length ? [{say: `The run did not record ${andJoin(unrec)}: set ${unrec.length === 1 ? "it" : "them"} as in ` +
      "the original run, or the instance stops at its identity check."}] : [])];
}
// Always true, so in the ⓘ and not on the page
const relaunchAbout = () => infoButton("About running it again",
  "The backend, the path, the instance types and the capacity reservation are the launch defaults.",
  "Images and models are the deployment's pins when you launch, which can differ from this run's: Input and output " +
    "lists its models, Lineage its images.");
const againSay = (rl) => {
  const named = rl.named || [];
  return named.some((n) => !n.refused) ? "run it again (add the keys below for the same start)"
    : named.length ? "run it again (a launch refuses the key below, so it won't start the same way)"
    : "run it again with the same parameters";
};

// Use in: a succeeded run feeds a later stage. The server picks the keys (its NEXT table and the target's checks); a
// # line names each key that it does not fill
const STAGE_NAME = {alpasim: "AlpaSim", alpagym: "AlpaGym", annotation: "Annotation", autolabel: "Auto-label", nurec: "NuRec",
  "cosmos3-auto": "Cosmos 3 (Nano Transfer-Auto)", "transfer-mv": "Cosmos (Transfer 2.5) multiview", transfer: "Transfer",
  "nurec-render": "NuRec render", "nurec-serve": "NuRec render service", "alpasim-env": "AlpaSim environment API",
  curate: "Curate", "autolabel-train": "Auto-label training", cosmos3: "Cosmos 3",
  "cosmos3-wsm": "World Scenario Map controls", "alpamayo-export": "Alpamayo export"};
// An entry with a check first (before), a place to look (see) or keys to write (named) gets its own row, so the
// operator sees it before the click
function useIn(next, src, seeId) {
  const xs = (next || []).filter((n) => CONFIG.launch && CONFIG.launch.stages[n.stage]);
  if (!xs.length) return null;
  const lines = (n) => [...Object.entries(n.params || {}).map(([k, v]) => `${k}=${v}`),
    ...(n.named || []).map((x) => `# ${x.key}: ${x.why}`)];
  const ro = !CONFIG.operate, useLabel = ro ? "Build command for" : "Use in";
  // a long label wraps on a phone: the row is never wider than its card
  const btn = (n) => h("a", {href: launchHref(n.stage, lines(n), src), class: "btn wraps",
    title: mask(`${ro ? "Read-only: shows the command for" : "Opens Launch for"} ${STAGE_NAME[n.stage] || n.stage} with ${Object.entries(n.params || {})
      .map(([k, v]) => `${k}=${v.length > 40 ? `${v.slice(0, 40)}…` : v}`).join(" ")}.${ro ? "" : " The dry run and the confirmation stay."}`)},
  n.label);
  if (!xs.some((n) => n.before || n.see || (n.named || []).length)) {
    return h("div", {class: "actions use-in"}, h("span", {class: "use-label", text: useLabel}), xs.map(btn));
  }
  const show = (n) => (n.see && seeId ? h("button", {type: "button", class: "quiet", onclick: () => jumpTo(seeId(n.see))},
    `Show ${mask(n.see)}`) : null);
  // Adjacent entries with the same check share it
  const groups = [];
  for (const n of xs) {
    const k = `${n.before || ""}|${n.see || ""}`;
    if (groups.length && groups[groups.length - 1].k === k) groups[groups.length - 1].xs.push(n); else groups.push({k, xs: [n]});
  }
  // A long Needs text shows 2 lines and Show all
  const needs = (n) => {
    const kids = (n.named || []).flatMap((x, i) => [i ? "; " : "Needs ", code(x.key), `: ${maskErr(x.why)}`]);
    const text = kids.map((k) => (typeof k === "string" ? k : k.textContent)).join("");
    return text.length > 140 ? h("div", {class: "use-needs"}, clampBox(text, {kids, name: "what it needs"})) : h("p", {class: "use-needs"}, kids);
  };
  const row = (n) => h("div", {class: "actions"}, btn(n), (n.named || []).length ? needs(n) : null);
  return h("div", {class: "use-in use-rows"}, h("span", {class: "use-label", text: useLabel}), groups.map(({xs: g}) => h("div",
    {class: "use-row"}, g[0].before || show(g[0]) ? h("p", {class: "use-before"}, g[0].before ? h("span", {text: mask(g[0].before)})
      : null, show(g[0])) : null, g.map(row))));
}

// The server picks the desktop commands from the run ID format and the listed files
function desktopItems(x) {
  return (x.cmds || []).map(([say, cmd]) => ({say: mask(say), cmd, where: "workbench"}));
}
// Under "On the workbench" in Commands (the target of Next's button): one line, the rest in its ⓘ
function desktopNote(x) {
  const about = infoButton("About the workbench lines", h("p", {}, prose(`In a terminal on the GPU workbench (` +
    `${cli("desktop launch")}, then ${cli("desktop connect")}), which mounts the artifacts bucket's runs/ at /mnt/runs. The ` +
    "datasets they build stay on the workbench: outputs derived from PhysicalAI-AV are confidential.")),
  x.note ? h("p", {}, prose(mask(x.note))) : null);
  return [h("p", {class: "cmd-say", id: "run-desktop", tabindex: "-1"}, "Run these in a terminal on the GPU workbench ", about),
    x.review ? h("div", {class: "actions"}, link("#/desktop/fiftyone-review", "FiftyOne review on the workbench page", "btn small wraps")) : null];
}

// Whether the PASS NCore conversion is in the artifacts bucket. If not, the page gives the command for a terminal: it
// does not copy
function ncoreSync(x) {
  if (!x) return null;
  const at = code(x.dataset);
  // copied: Output's Artifacts copy row says it
  if (x.state === "copied") return null;
  const say = x.state === "unknown" ? note("warn", [`Could not check the artifacts bucket's `, at, `: ${maskErr(x.why || "not readable")}.`])
    : x.state === "partly" ? note("warn", [`${x.copied} of ${plural(x.files, "file")} are in the artifacts bucket's `, at,
      ". Copy the sequence again in your terminal:"])
    : note("", ["Not in the artifacts bucket yet. NuRec and auto-label read the sequence from ", at,
      ": copy it there from a terminal (the UI does not copy it):"]);
  return nextCmd(say, x.command);
}

// Promote the export build (data promote-export, --operate only). The server decides with the checks of
// bin/promote-export.sh; a dry run runs before the confirmation. The promoted state comes from S3
function promoteBlock(id) {
  const box = h("div", {class: "cmds"}, loading("Checking whether this build can be promoted…"));
  const msg = h("div", {class: "msg", "aria-live": "polite", tabindex: -1});
  const endError = (x, title) => {
    const err = ((x && x.lines) || []).filter((l) => l.startsWith("ERROR: ")).pop();
    msg.replaceChildren(errorBlock(title, err ? err.slice("ERROR: ".length) : `Exit ${x ? x.exit_code : "unknown"}`));
  };
  async function promoteNow(btn) {
    msg.replaceChildren();
    btn.disabled = true;
    try {
      const d = await post("/api/export/promote", {run: id, dry_run: true});
      msg.replaceChildren(status("running", "Dry run running"));
      const x = await launchEnd(d.launch.id);
      if (!x || x.exit_code !== 0) { endError(x, "The dry run failed. Nothing was copied."); return; }
      msg.replaceChildren(status("ok", "Dry run passed."));
      const p = d.promotion;
      if (!(await confirmDialog("Promote this build to AlpaSim?", [["Runs", code(p.command)],
        ["From", code(`${p.source}/`)], ["To", code(`${p.dest}/`)], ["Wheel", code(p.wheel)],
        ["Wheel sha256", code(p.sha256)],
        ["Review first", [code(p.accuracy), " (accuracy, confidential: Read it below; it stays in the artifacts bucket)"]],
        ["Credentials", p.writes]], "Promote", "primary"))) { msg.replaceChildren(); return; }
      const s = await post("/api/export/promote", {run: id, dry_run: false});
      msg.replaceChildren(status("running", "Promoting: copying the wheel, engines/sm120/ and runtime/, then checking them"));
      const y = await launchEnd(s.launch.id);
      if (!y || y.exit_code !== 0) endError(y, "The promotion stopped. Its reason is below.");
      else msg.replaceChildren();
      await showPromote();
    } catch (e) {
      msg.replaceChildren(errorBlock("Could not promote this build.", e.message || String(e)));
    } finally { btn.disabled = false; }
  }
  async function showPromote() {
    let v;
    try { v = await api("/api/export/promote", {id}); } catch (e) {
      box.replaceChildren(errorBox(e, "Could not check whether this build can be promoted."));
      return;
    }
    if (v.promoted) {
      box.replaceChildren(note("", [status("ok", "Promoted"), " to ", code(`${v.dest}/`), "."]),
        ...(v.launch ? [h("p", {class: "cmd-say", text: "Run the plugin in AlpaSim:"}), copyCmd(v.launch),
          h("p", {class: "cmd-say", text: mask(sentence(v.scenes || ""))})] : []));
      return;
    }
    const btn = h("button", {type: "button", class: "primary", disabled: !v.ok}, "Promote");
    btn.onclick = () => promoteNow(btn);
    box.replaceChildren(...keep([h("p", {}, "Copies the plugin wheel, engines/sm120/ and runtime/ to ",
      code(`models/alpasim/alpamayo-edge/${id}/`), " with your credentials, after a dry run of the same run."),
    v.ok ? null : note("warn", ["Promote is off: ", maskErr(sentence(v.reasons.join("; ")))]),
    h("div", {class: "actions"}, btn, v.accuracy ? viewButton("gpu", v.accuracy, "text",
      {label: "Read accuracy/summary.json", cls: "small quiet"}) : null),
    h("p", {class: "cmd-say", text: "The same from a terminal:"}), copyCmd(v.command)]));
  }
  showPromote();
  return h("div", {class: "promote-export"}, h("h3", {text: "Promote to AlpaSim"}), box, msg);
}

// Results: the one shape that the server's RESULTS readers build. The text is file content, so it goes through mask()
// or maskErr() into textContent. Item files are keys that the server checked against the listing and the run prefix.
// fold: the title of a closed disclosure for the table. o.noJump: the block that the head's line points to. o.omit:
// block lines shown elsewhere. o.pairs: outputs that Output plays beside their input (`${b}|${key}`)
const leadNotes = (x) => (x.lead || []).map((t) => note("lead", prose(maskErr(sentence(t)))));
function resultsSection(b, res, skip, skipFacts, fold, o) {
  if (!res) return null;
  o = o || {};
  // Parameters shows these facts (a search's Mode, Top k and Filter)
  if (skipFacts) res = {...res, facts: (res.facts || []).filter(([k]) => !skipFacts.has(k))};
  const [tools, t] = resultTable(b, res, "Filter results", o.pairs);
  // Blocks with the same columns (a table per preset)
  const colsN = new Map();
  for (const x of res.blocks || []) if ((x.columns || []).length) colsN.set(JSON.stringify(x.columns), (colsN.get(JSON.stringify(x.columns)) || 0) + 1);
  const sameCols = new Set([...colsN].filter(([, n]) => n > 1).map(([k]) => k));
  // Same-named result files show their path after run_id=<id>/ (the head has the run ID)
  const base = (k) => k.split("/").pop();
  const rel = (k) => (/run_id=[^/]+\//.test(k) ? k.replace(/^.*?run_id=[^/]+\//, "") : k.split("/").slice(3).join("/"));
  const name = (k) => ((res.sources || []).some((x) => x !== k && base(x) === base(k)) ? rel(k) : base(k));
  // A known file by what it holds, its name in the title
  const reads = (res.sources || []).map((k) => {
    const n = name(k), w = FILE_WORD[n];
    return viewButton(b, k, "text", {label: `Read ${w || n}`, title: w ? n : null, aria: `Read ${w ? `${w}, ${n}` : n}, the result file`,
      cls: "small quiet"});
  });
  // Files outside the results (a search's example clip, checked by the server) get a button in the heading
  const own = (res.files || []).map((f) => viewButton(f.b || b, f.key, f.kind,
    // never a bare Read
    {label: f.button || (f.label ? mask(`${VIEW_LABEL[f.kind] || "Open"} ${FILE_WORD[f.label] || f.label}`) : undefined),
      aria: mask(`${f.button || VIEW_LABEL[f.kind] || "Open"} ${f.label}`), cls: "small quiet"}));
  // about, the same for every run, goes in the heading's ⓘ
  const facts = resultFacts(res);
  const figs = figureGrid(b, res.figures);
  // A long numbers-only table is cut to RESULT_ROWS rows (× and △ rows stay). A folded table is closed, so no cut
  const cap = t && t.dataset.cap && !fold ? capRows(t, (res.items || []).length, `results|${(res.sources || [])[0] || ""}`, t.dataset.cap, RESULT_ROWS,
    (tr) => !!tr.querySelector(".status.is-failed, .status.is-negative, .status.is-caution")) : null;
  const side = facts || figs ? h("div", {class: "results-side"}, facts, figs) : null;
  // A table that needs the full width comes first: side by side, its row actions get cut at the right edge
  const items = res.items || [];
  const wide = items.some((it) => (it.files || []).length || it.example || (it.runs || []).length || (it.figures || []).length)
    || (res.columns || []).length + (items.some((it) => it.status) ? 1 : 0) > 4;
  const block = tableBlock(tools, t, cap);
  const body = fold && t ? h("details", {class: "disclosure results-fold", "data-key": `results-fold|${(res.sources || [])[0] || ""}`},
    h("summary", {text: `${fold} (${items.length})`}), block) : block;
  // No lamp (the Outcome is it) and no Read buttons (Output and Files open the files)
  void reads;
  return section("Results", {id: "run-results", tools: own, cls: "results",
    ...((res.about || []).length ? {info: res.about.map((n) => h("p", {}, prose(maskErr(sentence(n))))),
      infoLabel: "About these results"} : {})},
  leadNotes(res), resultWarnings(res), attentionJumps(res, skip, o.noJump), o.lead || null,
  // A narrow table has the facts above it at full width: in a column beside it, a long fact wraps to a word a line
  !wide && t && !fold ? [facts, resultsGrid(figs, body)] : wide && t && !fold ? resultsGrid(body, side, {stack: true})
    : resultsGrid(side, body, {stack: true}),
  resultNotes(res), o.cards || null, (res.blocks || []).map((x, n) => (skip && skip.has(n) ? null : resultBlock(b, x, `run-block-${n}`, false,
    sameCols.has(JSON.stringify(x.columns || [])), o.omit, o.pairs))));
}
// A library batch's scenarios, worst first. n: the library's count (the server sends at most 60 cards)
const SCENARIO_SHOWN = 6;
function scenarioCards(xs, key, n) {
  const card = (s) => {
    const src = s.source || {}, clip = src.key ? clipHref(src.key) : null;
    const cut = (v) => (Number.isFinite(v) ? `${Number.isInteger(v) ? v : v.toFixed(1)} s` : "");
    const span = src.key ? `${cut(src.clip * src.window)}`.replace(/ s$/, "") + `–${cut((src.clip + 1) * src.window)}` : "";
    const six = (v) => String(v).padStart(6, "0"), clipName = src.key ? `clip ${six(src.clip)}` : "";
    // The clip at the scenario's start stays the card's media and link. A range never breaks at its dash
    const whole = (t) => h("span", {class: "nowrap", text: mask(t)});
    const sc = src.scene, scene = sc ? [whole(`${cut(sc.start_s).replace(/ s$/, "")}–${cut(sc.end_s)}`), " of the drive, ",
      whole(sc.first === sc.last ? `clip ${six(sc.first)}` : `clips ${six(sc.first)}–${six(sc.last)}`)] : [];
    // The media plays the source clip from the scenario's start
    const into = src.key && Number.isFinite(src.at_s) ? Math.max(0, src.at_s - src.clip * src.window) : undefined;
    const img = h("img", {class: "hit-poster", alt: "", decoding: "async"});
    const media = src.key ? h("button", {type: "button", class: "hit-media",
      "aria-label": mask(`Play the source clip of ${s.id}: ${src.drive}, ${clipName}`),
      onclick: () => openViewer("lake", src.key, "video", undefined, undefined, {clip, at: into})}, img,
    Number.isFinite(src.at_s) ? h("span", {class: "hit-rank", title: "The scenario's start on the drive",
      text: `Starts ${src.at_s.toFixed(1)} s`}) : null)
      : h("div", {class: "hit-media is-off"}, h("span", {class: "hit-off", text: "No source clip"}));
    const first = s.launches.find((x) => x.videos);
    const play = first ? h("button", {type: "button", class: "quiet", "aria-label": `Play a rollout of ${s.id}`,
      onclick: (e) => playRollout(first.videos, e.currentTarget)}, "Play rollout")
      : s.launches.length ? h("span", {class: "missing", title: "Its launch failed: it wrote no rollout video", text: "No video"}) : null;
    // A launch each (a driver, a repeat)
    const opens = s.launches.map((x, i) => h("a", {class: "btn quiet", href: runHref("gpu", "alpasim", x.run_id),
      title: x.driver ? mask(x.driver) : null, "aria-label": mask(`Open the launch${s.launches.length > 1 ? ` ${i + 1}` : ""} of ${s.id}` +
        (x.driver ? `, ${policyWord(x.driver)}` : ""))}, s.launches.length > 1 ? `Launch ${i + 1}` : "Open launch"));
    const el = h("li", {class: "hit-card sc-card", "data-key": s.key},
      media,
      h("div", {class: "hit-body"},
        h("p", {class: "hit-title", title: mask(s.key), text: mask(s.id)}),
        s.scene.run ? h("p", {class: "hit-sub fw-scene-run"}, "NuRec run", idLink(runHref("gpu", "nurec", s.scene.run), s.scene.run))
          : s.scene.key ? h("p", {class: "hit-sub fw-scene-run sc-key"}, "Scene", fitName(mask(s.scene.key))) : null,
        s.verdict ? h("div", {class: "hit-state"}, status(s.verdict.kind, mask(s.verdict.word))) : null,
        // an advisory check says so: it does not gate
        s.checks.length ? h("ul", {class: "sc-checks", "aria-label": `Checks of ${s.id} that did not pass`}, s.checks.map((c) =>
          h("li", {title: mask(c.key + (c.driver ? ` · ${c.driver}` : ""))}, mark(c.status.kind),
            h("span", {text: mask(`${c.metric}: ${c.status.word}${c.count ? `, ${c.count}` : ""}${c.advisory ? ", advisory" : ""}`)}))))
          : null,
        s.odd.length ? h("ul", {class: "hit-tags", "aria-label": "ODD tags"}, s.odd.map((t, i) =>
          h("li", {title: mask(t), text: mask(s.odd_say[i] || t)}))) : null,
        s.requirements.length ? h("p", {class: "hit-cap", text: mask(`Requirements: ${s.requirements.join(", ")}`)}) : null,
        src.drive ? h("div", {class: "sc-src"},
          h("p", {class: "fw-sub-head"}, sc ? "Source scene" : "Source clip"),
          sc ? h("p", {class: "hit-sub"}, h("a", {href: `#/drive/${enc(src.drive)}`, "aria-label": mask(`Drive ${src.drive}`)},
            mask(src.drive)), " · ", ...scene) : null,
          src.key ? h("p", {class: "hit-sub"}, sc ? "Starts in " : null, h("a", {href: clip,
            "aria-label": mask(`Details of ${clipName} of ${src.drive}`)}, mask(sc ? clipName : `${src.drive} · ${clipName}`)),
          ", ", whole(span))
            : h("p", {class: "hit-cap"}, `No clip of drive `, h("a", {href: `#/drive/${enc(src.drive)}`}, mask(src.drive)),
              Number.isFinite(src.at_s) ? ` holds ${cut(src.at_s)}` : " holds the scenario's start"),
          src.caption ? h("div", {class: "hit-cap-all"}, clampBox(mask(src.caption), {lines: 3, name: "the caption"}))
            // a withheld caption, as on a clip window's card
            : src.held ? h("div", {class: "hit-state"}, status("caution", CAPTION_WITHHELD), heldWhy({verdict: src.held}, "fw-sub"))
              : null,
          (src.tags || []).length ? h("div", {class: "sc-tags"}, h("span", {class: "sc-label", text: "Tags"}),
            hitChips(src.tags, src.more, clip, `${plural(src.more || 0, "more tag")} of ${clipName}: details`)) : null)
          : null,
        s.evidence ? h("p", {class: "fw-sub sc-ev", text: mask(`Evidence: ${s.evidence}`)}) : null),
      h("div", {class: "hit-acts"}, play, ...opens));
    if (src.key) wantPoster(img, "lake", src.key);
    return el;
  };
  const rank = (s) => ({failed: 0, caution: 1}[s.verdict && s.verdict.kind] ?? (s.checks.length ? 2 : 3));
  const cards = xs.map((s, i) => [s, i]).sort((a, b) => rank(a[0]) - rank(b[0]) || a[1] - b[1]).map(([s]) => card(s));
  const all = Number.isInteger(n) && n > xs.length ? n : xs.length;
  const count = all > xs.length ? `${xs.length} of ${all}` : String(xs.length);
  return h("details", {class: "disclosure record-block result-block", id: "run-scenarios", "data-key": "block|Scenarios", open: true,
    ontoggle: (e) => { if (e.target.open) refit(); }},
  h("summary", {}, h("h3", {}, "Scenarios", h("span", {class: "count", text: count}))),
  watchFit(h("ul", {class: "hit-grid sc-grid", "aria-label": `${plural(all, "scenario")} of the library` +
    (all > xs.length ? `, ${xs.length} shown` : "")}, cards)),
  capItems(cards, `scenarios|${key}`, "scenarios", SCENARIO_SHOWN));
}
// A jump to each block that needs a look, except a skipped block and noJump. A failed run's failed block keeps its jump:
// What went wrong does not point to it
function attentionJumps(res, skip, noJump) {
  const bad = (res.blocks || []).map((x, n) => [x, n])
    .filter(([x, n]) => x.status && BAD.includes(x.status.kind) && !(skip && skip.has(n)) && n !== noJump);
  if (!bad.length) return null;
  const all = (k) => bad.every(([x]) => x.status.kind === k);
  const label = all("failed") ? "Failed" : all("negative") ? "Did not pass" : "Needs a look";
  // One box, so that a wrapped line does not start under the label
  return h("p", {class: "attn-jumps"}, h("span", {class: "jump-label", text: label}),
    h("span", {class: "attn-list"}, bad.map(([x, n]) => h("button", {type: "button", class: "quiet",
      title: mask(`${x.title}: ${x.status.word}`), "aria-label": mask(`${x.title}: ${x.status.word}`),
      onclick: () => jumpTo(`run-block-${n}`)}, status(lookKind(x.status.kind), mask(x.title))))));
}
// The filter goes right above the table, not in the heading. more: Show all (capRows)
const tableBlock = (tools, t, more) => (t && (tools || more) ? h("div", {class: "table-block"},
  tools ? h("div", {class: "table-tools"}, tools) : null, t, more) : t);
// l: a fact's optional link. A run in it is checked by the server
const factLink = (l, v, k) => (l.title ? h("span", {title: mask(l.title), text: mask(v)})
  : l.jump ? h("button", {type: "button", class: "quiet fact-jump",
  "aria-label": `${k} ${v}: show them in ${l.jump === "run-output" ? "Output" : "this page"}`, onclick: () => jumpTo(l.jump)}, mask(v))
  : l.copy ? h("span", {class: "fact-copy"},
  l.mono ? code(mask(v)) : h("span", {title: mask(l.copy), text: mask(v)}),
  copyButton(l.copy, "Copy", `Copy the ${l.mono ? "" : "full "}${String(k).toLowerCase()}`))
  : l.drive ? monoLink(`#/drive/${enc(l.drive)}`, mask(v)) : l.export ? monoLink(`#/flywheel/export/${enc(l.export)}`, mask(v))
    : runFact(l, v));
// The run's short form (refLink), with the words around the reference kept
function runFact(l, v) {
  const ref = `${l.dir}/${l.run_id}`, t = String(v), at = t.indexOf(ref);
  if (at < 0 && t !== l.run_id) return idLink(runHref(l.b, l.dir, l.run_id), mask(v));
  const before = at > 0 ? t.slice(0, at) : "", rest = at >= 0 ? t.slice(at + ref.length) : "";
  return before || rest ? h("span", {}, before ? mask(before) : null, refLink(ref, true, l.b), rest ? mask(rest) : null)
    : refLink(ref, true, l.b);
}
const resultFacts = (x) => ((x.facts || []).length ? kv(x.facts.map(([k, v, l]) => [k, l ? factLink(l, v, k) : mask(v)]), "fit")
  : null);
// A lamp cell (the Transfer verdict, the guardrails)
const isLamp = (c) => c !== null && typeof c === "object" && typeof c.kind === "string";
// A term cell: a word with its key and meaning in its ⓘ
const isTerm = (c) => c !== null && typeof c === "object" && typeof c.text === "string";
// RESULT_ROWS: the rows before Show all. A column of numbers, with or without a unit, aligns right
const RESULT_ROWS = 8;
const NUM_CELL_RE = /^[-+−]?(\d[\d,]*(\.\d+)?|\.\d+)(e[-+]?\d+)?( ?(%|s|m|ms|min|h|B|KiB|MiB|GiB|TiB|files?))?$/i;
// scenario IDs, ODD values
const LIST_CELL = /^[^\s,]+(, [^\s,]+)+$/;
function resultTable(b, x, placeholder, pairs) {
  const items = x.items || [];
  if (!items.length) return [null, null];
  const cols = x.columns || [];
  const withStatus = items.some((it) => it.status);
  const withFiles = items.some((it) => (it.files || []).length || it.example);
  const cellsOf = (i) => items.map((it) => (it.cells || [])[i]).filter(Boolean);
  const isNum = cols.slice(1).map((_, i) => cellsOf(i).every((c) => typeof c === "string" && NUM_CELL_RE.test(c)));
  // x.lists: columns of word lists that break only between their items
  const listCol = cols.slice(1).map((t) => (x.lists || []).includes(t));
  const isList = (c, i) => typeof c === "string" && (LIST_CELL.test(c) || (listCol[i] && c.includes(", ")));
  const isLong = cols.slice(1).map((_, i) => cellsOf(i).some((c) => typeof c === "string" && (c.length > 40 || isList(c, i))));
  // A hit's +N tags links its clip page (it.href)
  const plusOf = (it, x) => (it.href && it.more && x === plusTags(it.more) ? h("a", {href: it.href, class: "tok",
    "aria-label": mask(`${plural(it.more, "more tag")} of ${it.say || it.label || it.name}: details`)}, x) : null);
  // One span: a stacked row takes it as one value. It breaks only after a comma, never at a hyphen in an ID
  const listCell = (t, it) => { const xs = t.split(", ");
    return h("td", {class: "wrap"}, h("span", {}, xs.flatMap((x, i) => [i ? " " : null,
      plusOf(it, x) || h("span", {class: "tok", text: i < xs.length - 1 ? `${x},` : x})]))); };
  // A lamps-only column gets a fixed width (.lamp-col), so that stacked tables line up
  const isLampCol = cols.slice(1).map((_, i) => cellsOf(i).every(isLamp));
  // f.b: the bucket of a file outside the run. A video that Output plays (pairs) plays there (playInOutput)
  const here = (f) => pairs && pairs.get(`${f.b || b}|${f.key}`);
  const fileButton = (it, f) => (here(f)
    ? h("button", {type: "button", class: "small", title: here(f) === "pair" ? "Plays in Output, beside its input, in step"
      : "Plays in Output, with its handover and events",
      "aria-label": mask(`${f.button || "Play"} ${f.label} of ${it.name}${here(f) === "pair" ? ", beside its input" : ""} in Output`),
      onclick: () => { if (!playInOutput(f.b || b, f.key)) openViewer(f.b || b, f.key, f.kind); }}, f.button || "Play")
    : viewButton(f.b || b, f.key, f.kind, {label: f.button, aria: mask(`${VIEW_LABEL[f.kind] || "Open"} ${f.label} of ${it.name}`)}));
  const files = (it) => (!(it.files || []).length && !it.example && it.no_files
    ? h("span", {class: "row-acts row-none"}, none(mask(it.no_files)))
    : h("span", {class: "row-acts"}, (it.files || []).map((f) => fileButton(it, f)),
  it.example ? h("a", {href: `#/step/search/${enc(it.example)}`, class: "btn small",
    "aria-label": `Find clips similar to ${it.example}`}, "Find similar") : null));
  // A gate check's runs go under the reason: a run ID does not fit at the table's right edge
  const runs = (it) => ((it.runs || []).length ? h("span", {class: "item-acts"},
    it.runs.map((x) => { const a = link(runHref(x.b, x.dir, x.run_id), mask(x.label || `Videos of ${x.run_id}`), "btn small");
      // a label in words keeps the run in its title and names its row for a screen reader
      if (x.label) a.title = x.run_id;
      if (x.label && !/\bof\b/.test(x.label) && !x.label.includes(it.name)) a.setAttribute("aria-label", mask(`${x.label} of ${it.name}`));
      return a; })) : null);
  // Cosmos 3 WSM's check images, checked by the server against the listing and the prefix
  const withThumbs = items.some((it) => (it.figures || []).length);
  const thumbs = (it) => h("span", {class: "thumbs"}, (it.figures || []).map((f) => h("button", {type: "button", class: "thumb",
    title: mask(f.label), "aria-label": mask(`View ${f.label} of ${it.name} larger`), onclick: () => openViewer(b, f.key, "image")},
  h("img", {src: `/api/object?b=${enc(b)}&key=${enc(f.key)}`, alt: "", loading: "lazy"}))));
  // With images, the row actions go under the name: images and actions in one row overflow at any width
  const actsInName = withThumbs && withFiles;
  // Key and path columns stay on one line (fitIds cuts them). The column decides, so it does not mix monospace and text
  const nameWrap = actsInName || items.some((it) => it.note || (it.runs || []).length
    || (/\s/.test(String(it.name)) && String(it.name).length > 40));
  // The server's short form, if any; its title and Copy keep the whole name
  const nameOf = nameCol(items.map((it) => mask(it.short || it.name)));
  // The stage in words and the whole ID: the runs of one execution share the time part of their IDs. A narrow plate
  // drops the shown word (app.css); the link's name keeps it (data-say)
  const refName = (l) => {
    const f = idLink(runHref(l.b, l.dir, l.run_id), l.run_id);
    f.dataset.say = `${stageWord(l.dir)} ${l.run_id}`;
    f.firstElementChild.setAttribute("aria-label", f.dataset.say);
    return h("span", {class: "ref", title: `${l.dir}/${l.run_id}`}, h("span", {class: "ref-stage", "aria-hidden": "true",
      text: `${stageWord(l.dir)} `}), f);
  };
  const named = (it) => { const x = it.link && it.name === `${it.link.dir}/${it.link.run_id}` ? refName(it.link)
    : it.link ? idLink(runHref(it.link.b, it.link.dir, it.link.run_id), mask(it.name))
    : it.href && it.label ? h("span", {class: "row-name"}, h("a", {href: it.href, title: mask(it.name),
      "aria-label": it.say ? mask(`Details of ${it.say}`) : null}, mask(it.label)),
      // Copy gives the key as it is; the view masks it
      copyButton(it.name, "Copy", mask(`Copy the key of ${it.say || it.label}`)))
      : it.href ? idLink(it.href, mask(it.name)) : it.short ? nameOf(mask(it.short), mask(it.name))
        : it.name_title ? h("span", {title: mask(it.name_title), text: mask(it.name)}) : nameOf(mask(it.name));
    return it.hint ? h("span", {class: "nowrap"}, x, " ", infoButton(`What ${mask(it.name)} means`, maskErr(it.hint))) : x; };
  const under = (it) => it.note || actsInName || (it.runs || []).length;
  const nameCell = (it) => h("td", {class: nameWrap ? "wrap" : null}, under(it) ? [h("span", {class: "item-name"}, named(it)),
    it.note ? h("span", {class: "item-note", text: maskErr(it.note)}) : null, runs(it), actsInName ? files(it) : null] : named(it));
  const row = (it) => [nameCell(it),
    ...(withStatus ? [it.status ? status(it.status.kind, mask(it.status.word)) : dash()] : []),
    ...cols.slice(1).map((_, i) => ((it.cells || [])[i] ? (isLamp(it.cells[i]) ? status(it.cells[i].kind, mask(it.cells[i].word))
      : isTerm(it.cells[i]) ? h("span", {class: "nowrap"}, mask(it.cells[i].text), " ",
        infoButton(`What ${mask(it.cells[i].text)} means`, maskErr(it.cells[i].title)))
      : isLong[i] ? (isList(it.cells[i], i) ? listCell(mask(it.cells[i]), it) : h("td", {class: "wrap", text: mask(it.cells[i])}))
        : mask(it.cells[i])) : dash())),
    ...(withThumbs ? [(it.figures || []).length ? thumbs(it) : dash()] : []),
    ...(withFiles && !actsInName ? [files(it)] : [])];
  // A numbers table grows its name, so the numbers stay together at the right edge. A tight table grows none, so its
  // columns show on a phone
  const longAt = isLong.indexOf(true);
  const growName = !x.tight && (nameWrap || longAt < 0);
  const capOK = items.length > RESULT_ROWS && cols.length > 1 && isNum.every((v, i) => v || isLampCol[i]) && !withFiles && !withThumbs
    && !items.some((it) => it.link || it.note || (it.runs || []).length);
  const el = table([{t: cols[0] || "Item", grow: growName},
    ...(withStatus ? [{t: x.status_title || "Status", shrink: true, cls: "lamp-col"}] : []),
    // x.nowrap: one-line name columns (a hit's Camera and Rig)
    ...cols.slice(1).map((t, i) => ({t, num: isNum[i] && !isLampCol[i], grow: i === longAt && !growName,
      cls: isLampCol[i] ? "lamp-col" : (x.nowrap || []).includes(t) ? "nowrap" : listCol[i] ? "wrap" : null})),
    ...(withThumbs ? [{t: x.thumbs || "Images"}] : []),
    ...(withFiles && !actsInName ? [{t: "", shrink: true, act: true}] : [])], items.map(row),
  // On a narrow screen rows stack, so no column or action hides off the edge. A smaller numbers table keeps its
  // columns to compare, and scrolls
  {stack: x.tight || (withFiles && !actsInName && cols.length >= 2) ? true
    : cols.length + (withStatus ? 1 : 0) >= 4 ? "over" : false});
  if (capOK) { const w = String(cols[0] || "row").toLowerCase(); el.dataset.cap = w.endsWith("s") ? w : `${w}s`; }
  // A tight table is as wide as its numbers on a wide screen (app.css), so a value stays near its label
  if (x.tight) el.querySelector("table").classList.add("tight");
  // A tight table is numbers by step: a text filter finds nothing that the eye does not
  return x.tight ? [null, el] : filterable(el, items.length, placeholder);
}
// Warnings go under the heading, notes after the table
const resultWarnings = (x) => (x.warnings || []).map((n) => note("warn", flagWords(maskErr(sentence(n)))));
const resultNotes = (x) => (x.notes || []).map((n) => note("", maskErr(sentence(n))));
// A block of the run's output videos stays open
const holdsOutputs = (x) => (x.items || []).some((it) => (it.files || []).some((f) => f.kind === "video" && !f.b
  && !/input|context/i.test(f.button || "")));
// Each open block sends a toggle when drawn: one animation frame measures them all
let FIT_RAF = 0;
const refit = () => { cancelAnimationFrame(FIT_RAF); FIT_RAF = requestAnimationFrame(markScrollers); };
// resultBlock: its summary holds nothing to press (the ⓘ and Read go on the row below). Only blocks that need a look,
// with warnings or of output videos start open, so the others do not push Files and Record down. A block in Next
// (inNext) is always open. Commands come only from values that the server checked
// blockChart: the charts, then the table closed under them; without the chart library or two points, the table alone
function blockChart(x, tools, t) {
  const c = x.chart, cols = x.columns || [];
  const at = (name) => cols.indexOf(name);
  const n = (v) => (typeof v === "string" && v.trim() !== "" && Number.isFinite(Number(v)) ? Number(v) : null);
  const val = (it, i) => n(i === 0 ? it.name : (it.cells || [])[i - 1]);
  const figs = c && t ? lineFigures((c.lines || []).filter((name) => at(name) > 0).map((name) => ({title: name,
    points: (x.items || []).map((it) => ({x: val(it, at(c.x)), y: val(it, at(name))})).filter((p) => p.x !== null && p.y !== null)})),
  c.x) : null;
  if (!figs) return [tableBlock(tools, t)];
  setTimeout(figs.mount, 0);   // a timer: a hidden tab runs no animation frame
  return [figs.el, h("details", {class: "chart-table", "data-key": `numbers|${x.title || ""}`},
    h("summary", {text: `Numbers, ${plural((x.items || []).length, String(c.x).toLowerCase())}`}), tableBlock(tools, t))];
}
// Check videos of one moment, in step in one player. Kept across redraws, so that a playing pair goes on
function blockVideos(b, vs) {
  const set = (vs || []).filter((v) => v.kind === "video").map((v) => ({b, key: v.key, cam: v.label}));
  if (set.length < 2) return null;
  const bev = set.some((y) => isBev(y.cam));
  const p = camPlayer({all: true, word: "check video", aria: (y) => `Check video of ${mask(y.cam)}`,
    many: bev ? "the camera and the lidar" : undefined});
  p.show(set[0], set);
  p.fig.dataset.keep = `videos|${b}|${set.map((y) => y.key).join(",")}`;
  p.fig.classList.add("result-videos");
  // The camera beside the square lidar at its height: its aspect once known (16:9 before)
  const cam = bev ? p.fig.querySelector(".cam-tile video") : null;
  if (cam) {
    cam.addEventListener("loadedmetadata", () => {
      if (cam.videoWidth && cam.videoHeight) p.fig.style.setProperty("--cam-ar", String(cam.videoWidth / cam.videoHeight));
    }, {once: true});
  }
  return p.fig;
}
function resultBlock(b, x, id, inNext, same, omit, pairs) {
  const [tools, t] = resultTable(b, x, `Filter ${String(x.title || "rows").toLowerCase()}`, pairs);
  if (t) t.querySelector("table").setAttribute("aria-label", mask(x.title || "Results"));
  // Same-column tables keep the lamp columns at one width, so a row reads across them
  if (t && same) t.querySelector("table").classList.add("same-cols");
  const n = (x.items || []).length;
  const reads = (x.files || []).map((f) => viewButton(b, f.key, f.kind,
    {label: `${VIEW_LABEL[f.kind] || "Open"} ${f.label}`, aria: `${VIEW_LABEL[f.kind] || "Open"} ${f.label}`, cls: "small quiet"}));
  // The ⓘ goes outside the summary, with the word About so that the row does not start with a lone mark
  const about = (x.about || []).length ? infoButton(`About ${String(x.title || "this block").toLowerCase()}`,
    x.about.map((a) => h("p", {}, prose(maskErr(sentence(a)))))) : null;
  if (about) { about.classList.add("labelled"); about.firstElementChild.append(h("span", {class: "info-label", text: "About"})); }
  // x.open: the evidence block that the reason at the top names
  const open = !!inNext || (x.status && BAD.includes(x.status.kind)) || (x.warnings || []).length > 0 || holdsOutputs(x)
    || (x.items || []).some((it) => it.status && ["failed", "negative"].includes(it.status.kind)) || !!x.open
    || (x.videos || []).length > 1;
  return h("details", {class: "disclosure record-block result-block", id, "data-key": `block|${x.title || ""}`, open,
    ontoggle: (e) => { if (e.target.open) refit(); }},
  // a title in words has its key in its hover text (an NCore camera's ID)
  h("summary", {}, h("h3", {title: x.title_key ? mask(x.title_key) : null}, mask(x.title),
    n ? h("span", {class: "count", text: String(n)}) : null),
    x.status ? status(lookKind(x.status.kind), mask(x.status.word)) : null),
  // x.lead: what its status means, read first
  ...leadNotes(x),
  about || reads.length ? h("div", {class: "block-tools"}, about, reads) : null,
  resultWarnings(x), resultFacts(x), figureGrid(b, x.figures), blockVideos(b, x.videos),
  ...blockChart(x, tools, t), resultNotes(x), ((cs) => (cs.length ? h("div", {class: "cmds"}, cs.map((c) => copyCmd(c))) : null))(
    (x.commands || []).filter((c) => !(omit && omit.has(c)))));
}

// Record: run.json's measurements and provenance (scripts/lineage/run_manifest.py), for any tool that writes it: the
// phases, the machine, the GPU memory (a sampled lower bound), the versions of
// models, code and images, and the attribution, guardrails, data licence and HF account. Every value goes through
// mask() as text.
const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const num = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
const objs = (v) => (Array.isArray(v) ? v.filter(isObj) : []);
// A digest or commit shows 12 characters, the full value in the title (revCode). A long other value is a name: fitIds
// cuts it only when its table does not fit
function shortRev(v) {
  const s = String(v ?? "");
  const m = /^(sha256:)?([0-9a-f]{40,64})$/.exec(s);
  return m ? `${m[1] || ""}${m[2].slice(0, 12)}…` : s;
}
const revCode = (v) => (v === null || v === undefined || v === "" ? dash() : shortRev(v) === String(v) && String(v).length > 32
  ? fitName(mask(v)) : h("code", {title: mask(v), text: mask(shortRev(v))}));
const recBlock = (title, count, ...kids) => h("div", {class: "record-block"},
  h("h3", {}, title, count ? h("span", {class: "count", text: String(count)}) : null), ...kids);
function phaseRows(tm, total, longest) {
  if (!tm.some((t) => num(t.t_s) !== null)) return null;
  const rows = tm.map((t) => ({name: mask(t.phase), at: num(t.t_s) || 0, took: num(t.duration_s) || 0, strong: t === longest}));
  return waterfall(rows, {end: Math.max(total || 0, ...rows.map((r) => r.at + r.took)), label: "Phases"});
}
const MARKET = {spot: "Spot", "on-demand": "On-Demand"};
const SOURCE = {hf: "Hugging Face", s3: "S3", ngc: "NGC"};
// hf@<rev>: a model file at a commit (the OmniDreams renderer's files, its sha256 as the version)
const sourceOf = (s) => { const m = /^hf@([0-9a-f]{7,64})$/.exec(String(s || "")); return m ? `Hugging Face at ${m[1].slice(0, 12)}` : SOURCE[s] || s; };
function recordSection(doc) {
  if (!isObj(doc) || doc._unreadable) return null;
  const blocks = [], names = [];
  const tm = objs(doc.timings).filter((t) => t.phase);
  if (tm.length) {
    const longest = tm.reduce((a, t) => ((num(t.duration_s) || 0) > (num(a.duration_s) || 0) ? t : a), tm[0]);
    const total = num(doc.duration_s);
    names.push("phases");
    // The table stays, for screen readers and copying
    const el = table([{t: "Phase", grow: true, cls: "wrap"}, {t: "From start", num: true}, {t: "Duration", num: true}],
      tm.map((t) => [mask(t.phase), num(t.t_s) !== null ? `+${dur(t.t_s)}` : dash(), dur(t.duration_s) || dash()]));
    blocks.push(recBlock("Phases", tm.length,
      num(longest.duration_s) ? h("p", {class: "record-lead"}, "Longest: ", h("span", {class: "phase", text: mask(longest.phase)}),
        `, ${dur(longest.duration_s)}${total ? `, ${Math.round((100 * longest.duration_s) / total)} % of the run` : ""}.`) : null,
      ...((chart) => (chart ? [chart, h("details", {class: "chart-table", "data-key": "phases-table"},
        h("summary", {text: "Show as table"}), el)] : [el]))(phaseRows(tm, total, longest))));
  }
  const c = isObj(doc.compute) ? doc.compute : {};
  const gpus = objs(c.gpus);
  const samp = isObj(c.gpu_sampling) ? c.gpu_sampling : {};
  const mib = (v) => (num(v) !== null ? size(v * 1048576) : null);
  const machine = [["Instance type", c.instance_type], ["Market", MARKET[c.market] || c.market], ["Zone", c.availability_zone],
    ["Attempt", num(c.attempt) !== null ? String(c.attempt) : null],
    ["Batch job", c.batch_job_id ? `${c.batch_job_id}${c.batch_job_attempt ? `, attempt ${c.batch_job_attempt}` : ""}` : null],
    ["Job queue", c.batch_job_queue], ["Compute environment", c.batch_compute_environment]]
    .filter(([, v]) => v !== null && v !== undefined && v !== "").map(([k, v]) => [k, mask(v)]);
  if (machine.length || gpus.length || samp.reason) {
    names.push("machine");
    blocks.push(recBlock("Machine", 0, machine.length ? kv(machine, "fit") : null,
      gpus.length ? table([{t: "GPU", shrink: true}, {t: "Name", grow: true}, {t: "Peak memory", num: true}, {t: "Total", num: true}],
        gpus.map((g) => [String(num(g.index) ?? "—"), mask(g.name || "—"), mib(g.peak_memory_used_mib) || dash(),
          mib(g.memory_total_mib) || dash()])) : null,
      gpus.length ? h("p", {class: "record-note", text: `Peak memory is the highest nvidia-smi sample${num(samp.interval_s)
        ? ` (every ${samp.interval_s} s)` : ""}: a sampled lower bound, not the true peak.`})
        : samp.reason ? h("p", {class: "record-note", text: `No GPU samples: ${mask(samp.reason)}.`}) : null));
  }
  const vers = [];
  for (const m of objs(doc.models)) vers.push(["Model", m.name, m.revision, sourceOf(m.source)]);
  const src = isObj(doc.code) ? doc.code : {};
  if (src.git_sha) vers.push(["Code", src.repo || "this repository", src.git_sha, src.git_dirty ? "uncommitted changes" : ""]);
  for (const x of objs(src.components)) vers.push(["Code", [x.name, x.ref].filter(Boolean).join(" "), x.git_sha, ""]);
  for (const x of objs(doc.containers)) {
    const dig = (Array.isArray(x.repo_digests) ? x.repo_digests : []).map(String).find((d) => d.includes("@"));
    vers.push(["Image", x.ref, dig ? dig.split("@").pop() : x.image_id, ""]);
  }
  if (vers.length) {
    names.push("models and code");
    blocks.push(recBlock("Models and code", vers.length, table([{t: "Kind", shrink: true}, {t: "Name", grow: true}, "Version", {t: "Note", cls: "soft"}],
      vers.map(([k, n, v, extra]) => [k, h("td", {class: "wrap"}, h("code", {}, breakable(mask(n || "—")))), revCode(v),
        extra ? mask(extra) : dash()]))));
  }
  const p = isObj(doc.params) ? doc.params : {};
  const res = isObj(doc.resume) ? doc.resume : null;
  const prov = [["Attribution", doc.attribution], ["Guardrails", p.guardrails], ["Guardrail coverage", p.guardrail_coverage],
    ["Video guardrail by", p.video_guardrail_by], ["Data licence", p.data_licence],
    ["HF account", "hf_account" in doc ? doc.hf_account || "Looked up, not known" : null],
    ["Resumed from", res && res.source], ["Saved state", res && num(res.saves) ? plural(res.saves, "save") : null]]
    .filter(([, v]) => v !== null && v !== undefined && v !== "").map(([k, v]) => [k, mask(v)]);
  if (prov.length) {
    names.push("provenance");
    blocks.push(recBlock("Provenance", 0, kv(prov, "fit")));
  }
  if (!blocks.length) return null;
  return h("details", {class: "disclosure record", id: "run-record", "data-key": "record"},
    h("summary", {title: `The run's record: ${names.join(", ")}`}, h("span", {class: "record-title", text: "Record"})), ...blocks);
}

// Output videos, each once: run.json outputs, result rows (not an input or context video), caption clips, main_video.
// verdict: the row has a verdict lamp (Results lists it)
const rowNote = (it) => (it.status ? it.status.word
  : (it.cells || []).filter((c) => typeof c === "string" && c && c.length <= 24).join(" · "));
// inRow: Results lists the video in a row with images, or in a block of a video per row (listsVideos)
function outputVideos(b, r, dir) {
  const listsVideos = {"Asset harvest": "one per asset"};
  const keys = new Set(r.files.filter((o) => o.kind === "video").map((o) => o.key));
  const out = new Map();
  const add = (bb, key, note, o) => {
    const x = out.get(`${bb}|${key}`) || {b: bb, key, note: "", verdict: false, caption: false, inRow: false, hit: false};
    if (!x.note && note) x.note = note;
    Object.assign(x, ...Object.entries(o || {}).filter(([, v]) => v).map(([k, v]) => ({[k]: v})));
    out.set(`${bb}|${key}`, x);
  };
  for (const e of objs(r.run_json && r.run_json.outputs)) {
    const m = /^s3:\/\/[^/]+\/(.+)$/.exec(String(e.uri || ""));
    if (m && keys.has(m[1])) add(b, m[1], "");
  }
  const res = r.results || {};
  for (const [it, per] of [...(res.items || []).map((it) => [it, ""]),
    ...(res.blocks || []).flatMap((x) => (x.items || []).map((it) => [it, listsVideos[x.title] || ""]))]) {
    // The input beside the output: f.input (a Transfer-Auto view's WSM control), else the row's Play input or context,
    // else the output's scene clips in turn (cams.js)
    const inp = (it.files || []).find((f) => f.kind === "video" && /input|context/i.test(f.button || ""));
    const inputOf = (f) => (f.input ? {b: f.input.b, key: f.input.key, label: f.input.label || "Input"}
      : inp ? {b: inp.b || b, key: inp.key, label: /context/i.test(inp.button) ? "Context" : "Input"}
        : (f.scene || []).length ? {b: f.scene[0].b, key: f.scene[0].key, label: "Input", parts: f.scene} : null);
    for (const f of it.files || []) {
      if (f.kind === "video" && !f.b && !/input|context/i.test(f.button || "") && keys.has(f.key)) {
        add(b, f.key, rowNote(it), {verdict: !!it.status || (it.cells || []).some(isLamp),
          inRow: (it.figures || []).length > 0 || !!per, per, input: inputOf(f)});
      }
    }
  }
  // A search's output is its hit clips (keys that the server checked)
  if (b === "lake" && dir === "search-query") {
    for (const it of res.items || []) {
      for (const f of it.files || []) {
        if (f.b === "lake" && f.kind === "video") add(f.b, f.key, `Rank ${(it.cells || [])[0]} · ${(it.cells || [])[1]}`, {hit: true});
      }
    }
  }
  for (const x of (r.captions && r.captions.clips) || []) if (x.key) add(b, x.key, "", {caption: true});
  if (r.main_video) add(r.main_video.b, r.main_video.key, "");
  // NuRec's quality/val/ renders come first: the fallback would stop at the input_* videos and hide pred_rgb
  if (dir === "nurec") {
    for (const o of r.files.filter((x) => x.kind === "video" && /quality\/val\/pred_(rgb|distance|opacity)-[^/]+\.mp4$/.test(x.key))) {
      const rec = o.key.replace(/\/pred_(?:rgb|distance|opacity)-([^/]+)$/, "/input_rgb-$1");
      add(b, o.key, /pred_rgb-/.test(o.key) ? "NuRec rendered RGB" : /pred_distance-/.test(o.key) ? "NuRec depth" : "NuRec opacity",
        {input: keys.has(rec) ? {b, key: rec, label: "Input"} : null});
    }
  }
  // No named output video (a NuRec render, AlpaGym's rollouts): its folder's videos, but not what it read
  if (!out.size) {
    for (const o of r.files.filter((x) => x.kind === "video" && !/(^|\/)(inputs?|context)\//.test(x.key)).slice(0, 12)) add(b, o.key, "");
  }
  // Front cameras and pred_rgb first, rejected/ last
  const rank = (x) => (/(^|\/)rejected\//.test(x.key) ? 3 : /pred_(distance|opacity)/.test(x.key) ? 2
    : /camera_front_wide|pred_rgb/.test(x.key) || (dir === "scenario" && /(^|\/)preview\/front\.mp4$/.test(x.key)) ? 0 : 1);
  return [...out.values()].map((x, i) => [x, i]).sort((p, q) => rank(p[0]) - rank(q[0]) || p[1] - q[1]).map(([x]) => x);
}
// If the items of a result block are only videos of Output (AlpaSim Rollout videos), Results drops the block, and its
// Pass column is the list's note
const onlyListed = (x, listed) => (x.items || []).length && !x.status && !(x.facts || []).length && !(x.commands || []).length
  && !(x.figures || []).length && !(x.warnings || []).length && (x.items || []).every((it) => (it.files || []).length
    && !(it.figures || []).length && !it.status && !it.link && !(it.cells || []).some(isLamp)
    && it.files.every((f) => f.kind === "video" && !f.b && listed.has(f.key)));
// A block of only Output's videos goes when Output lists two or more. The Driving result (stats) has no list, so
// Results keeps such a block
function resultSkip(blocks, vids, stats) {
  const listed = new Set(vids.map((x) => x.key));
  return new Set(blocks.map((x, n) => (x.place === "next" || x.place === "commands"
    || (!stats && vids.length > 1 && onlyListed(x, listed)) ? n : -1))
    .filter((n) => n >= 0));
}
// Output: the video and, for two or more, a list whose Play replaces it. Videos of rows with a verdict lamp are not
// listed: a line jumps to Results. caps: the caption table is the list. Returns [section, list]
const OUT_ROWS = 6;
// A search's Output is its hit cards (hits.js); Results keeps the facts. hitCtx: the run and query, for the set (null:
// none). from: the run whose hits the clip page walks
function hitsOutput(b, res, hitCtx, from) {
  const [tools, t] = resultTable(b, hitRows(res, from), "Filter hits");
  const [toggle, box] = hitViews(hitGrid(res, {b, ...(hitCtx || {}), from}), tableBlock(tools, t, null), !!hitCtx);
  // An embed run's hits are its sample query's, not the clips it embedded
  const sampleQ = (res.facts || []).find(([k, v]) => k === "Sample query" && v);
  return section("Output", {id: "run-output", count: (res.items || []).length,
    note: sampleQ ? mask(`Hits of the sample query ${sampleQ[1]}`) : null,
    tools: [hitCtx ? addAll(res, {b, ...hitCtx}) : null, toggle]}, resultWarnings(res), box);
}
// Where the Output player finds a video's other cameras (cams.js)
const videoPool = (b, files) => (files || []).filter((o) => o.kind === "video").map((o) => ({b, key: o.key}));
// An AlpaSim run's Driving result: a tile per key number, its rule with a mark (never colour alone). A mark gets its
// word for a screen reader
const TILE_MARK = {caution: "Needs a look", failed: "Failed", negative: "Did not pass", ok: "Passed"};
const tileRule = (t) => {
  const el = status(lookKind(t.mark), t.rule);
  if (TILE_MARK[t.mark]) el.prepend(h("span", {class: "sr-only", text: `${TILE_MARK[t.mark]}: `}));
  return el;
};
const statTile = (t) => h("div", {class: "stat", title: t.title || null}, h("span", {class: "stat-label", text: t.label}),
  h("span", {class: "stat-value"}, t.mark && !t.rule ? [mark(lookKind(t.mark)), h("span", {class: "sr-only", text: `${TILE_MARK[t.mark] || t.mark}: `})] : null,
    t.value, t.unit ? h("span", {class: "stat-unit", text: ` ${t.unit}`}) : null),
  t.mark && t.rule ? tileRule(t) : t.rule ? h("span", {class: "stat-rule", text: t.rule}) : null);
// The next rollout video plays when one ends (autoNext). prefix: the run's folder
function driveResult(b, st, vids, figures, prefix, pool) {
  const tile = statTile;
  const rel = (x) => (x.key.startsWith(prefix) ? x.key.slice(prefix.length) : x.key);
  // Start on the worst rollout (st.first), so that its events are under it at once
  const v = (st.first && vids.find((x) => rel(x) === st.first)) || vids[0];
  // clipgt-own-dr-a · r1, as the review names it
  const nameOf = (x) => { const m = /(?:^|\/)videos\/([^/]+)\/([^/]+)\/[^/]+$/.exec(rel(x)); return m ? `${m[1]} · ${m[2]}` : rel(x); };
  const setOf = (x) => camSet(x, vids, pool);
  const first = v ? setOf(v) : null;
  const inChips = !!first && vids.every((x) => first.some((m) => m.b === x.b && m.key === x.key));
  // The shown rollout's Events go on the seek bar's time scale (rolloutEvents)
  const cap = h("figcaption", {}), capLine = h("div", {class: "cap-line"}), tlSlot = h("div", {class: "roll-tl"});
  cap.append(tlSlot, capLine);
  const caption = outCaption(capLine, vids, nameOf, inChips);
  // A row seeks and keeps the play state: paused, the event's frame is in view
  const seek = (t) => {
    const vid = player && player.fig.querySelector("video");
    if (!vid) return;
    const go = () => { vid.currentTime = Math.min(t, Number.isFinite(vid.duration) ? vid.duration : t); };
    if (vid.readyState >= 1) go(); else vid.addEventListener("loadedmetadata", go, {once: true});
  };
  const marksOf = (y, k) => {
    const c = k < 2 ? (st.cues || {})[rel(y)] : null;
    return c ? rolloutEvents(c, {label: `Events of ${nameOf(y)}`, seek, about: st.cues_about}) : null;
  };
  let auto = null;
  const player = v ? camPlayer({cap, aria: (x) => `Rollout video ${x.key.split("/").pop()}`,
    shown: (y, k) => { caption(y, k); tlSlot.replaceChildren(...[marksOf(y, k)].filter(Boolean)); },
    ended: () => { if (auto) auto.next(); }}) : null;
  if (player) followTime(tlSlot, player.fig);
  if (player) player.show(v, setOf(v));
  auto = vids.length > 1 && !inChips ? autoNext(player, vids, nameOf, setOf) : null;
  if (auto) auto.at(vids.indexOf(v));
  const media = h("div", {class: "drive-pair"}, player ? player.fig : null, figureGrid(b, (figures || []).slice(0, 1)));
  // Its own section at the top: the page is opened for how the driver drove
  const sec = section("Driving result", {id: "run-output",
    // a rollout that left the logged path is scored only up to there
    note: st.scored ? `${plural(st.n, "rollout")} · AlpaSim scene score${st.part
      ? ` · ${st.part} of ${st.n} scored only in part (left the logged path)` : ""}` : plural(st.n, "rollout"),
    tools: auto ? auto.box : null},
    h("div", {class: "drive-stats"}, st.tiles.map(tile)), media);
  sec.dataset.keep = `drive|${v ? v.key : ""}`;
  // A Results row's Play shows its rollout here; Play larger keeps the viewer
  if (player) {
    OUT_PICK.set(sec, (bb, key) => {
      const x = vids.find((y) => y.b === bb && y.key === key);
      if (!x) return false;
      if (auto) auto.at(vids.indexOf(x));
      player.show(x, setOf(x));
      player.fig.scrollIntoView({block: "nearest"});
      player.play(true);
      announce(`Playing ${nameOf(x)} in the Driving result`);
      return true;
    });
  }
  return sec;
}
// What made a variant: the shown video's preset, then its prompts. A setting left to the model's code has no fact
// (never a default filled in)
const presetOfKey = (key) => (/(?:^|\/)(?:outputs|rejected)\/([^/]+)\//.exec(key || "") || [])[1];
function variantFacts(v, key) {
  if (!v || !(v.presets || []).length) return null;
  const name = presetOfKey(key);
  const p = v.presets.find((x) => x.name === name) || v.presets[0];
  const has = (x) => x !== null && x !== undefined && x !== "";
  const fact = (k, val) => h("div", {}, h("dt", {text: k}), h("dd", {}, val));
  const row = h("dl", {class: "gen-facts"}, keep([has(v.model) ? fact("Model", mask(v.model)) : null,
    fact("Preset", code(mask(p.name))), has(p.controls) ? fact("Controls", mask(p.controls)) : null,
    has(p.guidance) ? fact("Guidance", String(p.guidance)) : null, has(p.seed) ? fact("Seed", String(p.seed)) : null,
    has(p.steps) ? fact("Steps", String(p.steps)) : null]));
  const text = (label, t, what) => h("div", {class: "gen-text"}, h("span", {class: "gen-label", text: label}),
    clampBox(mask(t), {lines: 4, name: what}));
  const prompts = keep([has(p.prompt) ? text("Prompt", p.prompt, "the prompt") : null,
    has(p.negative) ? text("Negative prompt", p.negative, "the negative prompt") : null]);
  const missing = [[v.model, "model"], [p.controls, "controls"], [p.prompt, "prompt"]].filter(([x]) => !has(x)).map(([, w]) => w);
  return h("div", {class: "variant-facts"}, row, prompts.length ? h("div", {class: "gen-prompts"}, prompts) : null,
    missing.length ? h("p", {class: "gen-unset", text: `Not recorded: ${listJoin(missing)}.`}) : null);
}
// One output video, beside its input; set: its other cameras (camSet). onFail(): no video of it loads
function pairFigure(x, label, set, onFail) {
  const p = camPlayer({aria: () => `Output video ${label}`, failed: onFail});
  p.show(x, set);
  return p.fig;
}
// A preview that finds nothing to show leaves, and tells its block first (ioBlock's io-gone)
function ioGone(box) {
  box.dispatchEvent(new Event("io-gone", {bubbles: true}));
  box.remove();
}
// A stage page's preview of a run's first output video. tools: where a confidential run's tag goes. said: the box's
// Outcome line has the verdict already
function outputPreview(ref, tools, say = "", said = false) {
  const box = h("div", {class: "io-preview"}, loading("Reading its output…"));
  box.dataset.keep = `io-preview|${ref.dir}|${ref.id}`;
  api("/api/run", {b: ref.b, dir: ref.dir, id: ref.id}).then((d) => {
    const vids = outputVideos(ref.b, d, ref.dir);
    const x = vids.find((v) => !/(^|\/)rejected\//.test(v.key));
    if (!x) { ioGone(box); return; }
    if (d.confidential && tools && !tools.querySelector(".tag-conf")) tools.prepend(confTag());
    // A video that does not load folds to a note: the large player would hold only an error
    const st = (d.results || {}).stats;
    const offNote = () => note("warn", "Its output video did not load. Open its run for its files.");
    const off = () => (box.childElementCount === 1 && box.firstElementChild === fig ? box.replaceWith(offNote()) : fig.replaceWith(offNote()));
    const fig = pairFigure(x, x.key.split("/").pop(), camSet(x, vids, videoPool(ref.b, d.files)), off);
    const stats = st ? h("div", {class: "drive-sum"}, said ? null : status(st.verdict.kind, st.verdict.word), h("div", {class: "drive-stats"},
      st.tiles.map(statTile))) : null;
    // say: the run's words above its video (stagePreview)
    box.replaceChildren(...[say ? h("p", {class: "io-preview-cap"}, `${say}: `, idLink(runHref(ref.b, ref.dir, ref.id), ref.id)) : null,
      stats && !x.input ? h("div", {class: "drive-pair"}, fig, stats) : fig,
      variantFacts((d.results || {}).variant, x.key), stats && x.input ? stats : null].filter(Boolean));
    box.classList.toggle("io-wide", !!x.input || !!stats);
    refit();   // Show all of a prompt that fits uncut hides
  }).catch(() => ioGone(box));
  return box;
}

// --- The Input and output block (a stage page's #stage-io, a run page's #run-io) -----------------------------------
// What a run read and wrote, from the server's io (App.run_io). What the run did not record is left out: the block has
// no Not recorded lines
const IO_SHOW = 4;
const IO_OPEN = new Set();   // the sides that Show all opened (page memory)
// The path inside a run that the row names already
const ioRest = (x) => {
  const k = String((x.item && (x.item.key || x.item.uri)) || "");
  const at = x.run ? k.indexOf(`run_id=${x.run.id}/`) : -1;
  return at >= 0 ? k.slice(at + `run_id=${x.run.id}/`.length) : null;
};
// dr-a · clip 000000 · Front wide, as the caption table and the cards name a clip
const IO_CLIP = /drive_id=([^/]+)\/window=[^/]+\/clip=(\d+)\/([^/]+)\.mp4$/;
// Also the Output player's caption of a caption run's clip
const clipWords = (e) => {
  const m = e.b === "lake" ? IO_CLIP.exec(String(e.key || "")) : null;
  return m ? mask(`${m[1]} · clip ${m[2]} · ${indexCamName(m[3], [...new Set([...((CONFIG && CONFIG.cameras) || []), m[3]])])}`) : null;
};
function ioClipName(e) {
  const said = clipWords(e);
  if (!said) return null;
  return h("span", {class: "io-clipkey"}, h("a", {href: clipHref(e.key), title: mask(e.key)}, said),
    copyButton(e.key, "Copy", `Copy the key of ${said}`));
}
// A drive's upload folder (an NCore conversion's input)
const IO_DRIVE = /^raw\/source=[^/]+\/drive_id=([^/]+)\/$/;
function ioDriveName(e) {
  const m = IO_DRIVE.exec(String(e.key || ""));
  if (!m) return null;
  return h("span", {class: "io-clipkey"}, h("a", {href: `#/drive/${enc(m[1])}`, class: "mono", title: mask(e.key)}, mask(m[1])),
    copyButton(e.key, "Copy", `Copy the key of drive ${mask(m[1])}`));
}
// An NCore sequence as Benchmarks names it: a cut key would hide the drive, which tells two sequences apart
const IO_SEQ = /^ncore\/source=[^/]+\/drive_id=([^/]+)\/run_id=([0-9a-z]{26})\/sequence\/$/;
function ioSeqName(e) {
  const m = e.b === "gpu" ? IO_SEQ.exec(String(e.key || "")) : null;
  if (!m) return null;
  const said = mask(`${m[1]} · NCore run ${m[2]}`);
  return h("span", {class: "io-clipkey"}, h("a", {href: `#/browse/gpu/${enc(e.key)}`, title: mask(e.key)}, said),
    copyButton(e.key, "Copy", `Copy the key of ${said}`));
}
// The path of a file in the block's run (own: its ID)
const ioPath = (e, own) => {
  const k = String(e.key || ""), at = own ? k.indexOf(`run_id=${own}/`) : -1;
  // A clip's caption or tags file, named as Input names its video
  const cf = /\/drive_id=([^/]+)\/(?:[^/]+\/)*clip=([^/]+)\/camera_([a-z_]+?)(?:_\d+fov)?\.(?:captions|tags)\.json$/.exec(k);
  if (cf) return `${cf[1]} · clip ${cf[2]} · ${cap(cf[3].replace(/_/g, " "))}`;
  return at >= 0 ? k.slice(at + `run_id=${own}/`.length) || null : null;
};
// own: the block's run ID. o.cont: Continue from a saved state row
function ioValue(x, own, o) {
  const kids = [];
  const said = x.v !== undefined && x.v !== null && x.v !== "" ? mask(String(x.v)) : null;
  // A folder without words names its last part (dr-a, not raw/source=own/drive_id=dr-a/)
  const lastPart = (k) => { const p = String(k).split("/").filter(Boolean).pop() || String(k); const m = /^[a-z_]+=(.+)$/.exec(p);
    return m ? m[1] : `${p}${String(k).endsWith("/") ? "/" : ""}`; };
  if (x.browse) kids.push(h("a", {href: `#/browse/${enc(x.browse.b)}/${enc(x.browse.key)}`, class: said ? null : "mono",
    title: x.browse.key}, said || lastPart(x.browse.key)));
  else if (x.drive) kids.push(monoLink(`#/drive/${enc(x.drive)}`, x.drive));
  else if (said) kids.push(x.lamp ? status(x.lamp, said) : x.key ? h("code", {class: "tok"}, breakable(said))
    : h("span", {text: said, title: x.title ? mask(x.title) : null}));
  if (x.run) {
    kids.push(h("span", {class: "io-run"}, h("span", {class: "io-step", text: `${mask(x.run.step)} · `}),
      idLink(runHref(x.run.b, x.run.dir, x.run.id), x.run.id)));
    // a run that did not end OK (a library batch's failed launch)
    if (x.state) kids.push(status(x.state.kind, mask(x.state.word)));
    if (x.via) kids.push(h("span", {class: "io-sub", text: mask(x.via)}));
    const rest = ioRest(x);
    if (rest) kids.push(h("span", {class: "io-sub"}, fitName(mask(rest), mask(x.item.key || x.item.uri))));
    // the server keeps one row per run
    for (const it of x.more || []) {
      const more = ioRest({item: it, run: x.run});
      if (more) kids.push(h("span", {class: "io-sub"}, fitName(mask(more), mask(it.key || it.uri))));
    }
  } else if (x.item) {
    kids.push(ioClipName(x.item) || ioSeqName(x.item) || ioDriveName(x.item) || lfLink(x.item, ioPath(x.item, own)));
    // a value that Copy CLI command leaves out (no sha256 pin): its URI to copy
    if (o && o.left && x.item.uri && o.left.has(x.item.uri)) {
      kids.push(copyButton(x.item.uri, "Copy S3 URI", `Copy ${mask(x.item.uri)}`));
    }
  }
  // Result files by what each holds, underlined as a file name (io-read) so that they read as a link, not a label
  for (const f of x.files || []) {
    const n = String(f.key || "").split("/").pop(), w = FILE_WORD[n];
    kids.push(w && f.b ? viewButton(f.b, f.key, "text", {label: `Read ${w}`, title: mask(ioPath(f, own) || f.key),
      aria: `Read ${w}, ${mask(n)}`, cls: "quiet io-read"}) : lfLink(f, ioPath(f, own)));
  }
  if (x.resume && o && o.cont) kids.push(o.cont());
  if (x.clip) kids.push(h("span", {class: "io-clip"}, `${x.clip.source} `, idLink(`#/data/${enc(x.clip.source)}`, x.clip.clip)));
  if (x.video) {
    // An input that the row names already (a clip of run.json) gets only its Play
    const name = x.video.key.split("/").pop();
    kids.push(x.item ? null : fitName(name, x.video.key), viewButton(x.video.b, x.video.key, "video",
      {label: "Play", aria: `Play the ${mask(String(x.k || "video")).toLowerCase().replace(/_/g, " ")} ${name} in the viewer`, cls: "small quiet"}));
  }
  if (x.bytes !== undefined && x.bytes !== null) kids.push(h("span", {text: size(x.bytes)}));
  if (x.time) kids.push(h("span", {title: when(x.time), text: ago(x.time)}));
  if (x.sub) kids.push(h("span", {class: "io-sub", text: mask(x.sub)}));
  if (x.el) kids.push(x.el);
  return kids;
}
// One side's rows, with Show all past IO_SHOW
function ioRows(rows, key, noun, own, o) {
  const items = rows.map((x) => [x, ioValue(x, own, o)]).filter(([, v]) => v.length)
    .map(([x, v]) => h("div", {class: "io-row"}, h("dt", {text: mask(x.k)}), h("dd", {}, v)));
  if (!items.length) return [];
  const dl = h("dl", {class: "io-rows"}, items);
  if (items.length <= IO_SHOW) return [dl];
  const btn = h("button", {type: "button", class: "quiet io-more", "aria-expanded": "false"});
  const set = (open) => {
    items.forEach((el, i) => { el.hidden = !open && i >= IO_SHOW; });
    btn.textContent = open ? `Show fewer ${noun}` : `Show all ${items.length} ${noun}`;
    btn.setAttribute("aria-expanded", String(open));
    if (open) IO_OPEN.add(key); else IO_OPEN.delete(key);
  };
  btn.addEventListener("click", () => { set(btn.getAttribute("aria-expanded") !== "true"); fitIds(dl); });
  set(IO_OPEN.has(key));
  return [dl, btn];
}
// identityRows: the params that tell a stage's runs apart (identityKeys). Input repeats neither titled (the head shows
// them whole) nor said (the Results facts, lower case)
const IO_KEY_WORD = {start_s: "Start", duration_s: "Duration", edge_llm_version: "Edge-LLM version",
  driver_plugin_dist: "Driver plugin", driver_plugin_sha256: "Plugin sha256", scene_id: "Scene", clip_id: "Clip",
  clips_prefix: "Clips", instant_nurec: "InstantNuRec"};
function identityRows(dir, params, have, titled, said) {
  const p = isObj(params) ? params : {};
  const kinds = new Set(have.map((x) => String(x.k).toLowerCase()));
  const word = (k) => IO_KEY_WORD[k] || cap(k.replace(/_/g, " "));
  return identityKeys(dir, p).filter((k) => typeof p[k] === "string" && p[k] && p[k] !== "default"
    && !kinds.has(word(k).toLowerCase()) && !(titled && titled.has(k)) && !(said && said.has(word(k).toLowerCase())))
    // A list wraps between its items. A value said in words keeps the typed value in its title
    .slice(0, 4).map((k) => {
      const xs = p[k].split(",").map((x) => x.trim()).filter(Boolean), raw = xs.join(", ");
      if (SENSOR_KEYS.has(k)) return {k: word(k), v: xs.map((c) => camName(c, xs)).join(", "), title: raw};
      if (/_s$/.test(k)) return {k: word(k), v: `${p[k]} s`};
      const w = k === "driver" ? driverSay(raw) : valWord(k, raw);
      return w !== raw ? {k: word(k), v: w, title: raw} : {k: word(k), v: raw, key: true};
    });
}
const ioData = (x) => !!(x.run || x.item || x.clip || x.drive);
// io: the server's io (or {reads, writes} of a stage without one). o.page "run" leaves out the rows that its head
// says but keeps their result files; outSaid and outcome do so for Output. o.preview: a stage page's Output media (it
// sends io-gone). o.drawn: a preview from other records, alone. o.fold: the words of a closed fold. Nothing to say: null
function ioBlock(io, o) {
  io = io || {};
  const run = o.page === "run";
  const shown = (x, said = run) => !(said && x.head && !(x.files || []).length);
  const own = (x, said = run) => (said && x.head ? {k: x.k, files: x.files} : x);
  const ins = (io.input || []).filter((x) => shown(x)).map((x) => own(x));
  const at = ins.reduce((n, x, i) => (ioData(x) ? i + 1 : n), 0);
  ins.splice(at, 0, ...identityRows(o.dir, o.params, ins, o.titled, o.said));
  const outSaid = run || !!o.outSaid;
  // the Outcome row in any words: its numbers can differ in form from the head's
  const headSaid = (x) => !!o.outcome && !!x.head && !!x.lamp;
  const outs = (io.output || []).filter((x) => shown(x, outSaid || headSaid(x)))
    .map((x) => own(x, outSaid || headSaid(x)));
  // Named so that it does not read as this run's output
  if (io.last) outs.unshift({k: "Last run that succeeded", run: io.last, time: io.last.time});
  const subject = !!io.subject || run;
  // io.none: the server cannot tell the newest drive
  const before = !subject && !io.none;
  const quiet = (words, say) => h("p", {class: "io-none"}, words ? h("span", {text: `${words} · `}) : null, none(say));
  // A running run has no inputs yet: its launch values; run.json says what it read when it ends
  const set = run && io.state === "running" && !ins.length && isObj(o.launched)
    ? Object.entries(o.launched).filter(([, v]) => v !== "" && v !== null && v !== undefined)
      .map(([k, v]) => ({k: keyLabel(k), v: String(v), key: true})) : [];
  const drawn = !!o.drawn && !subject && !!o.preview;
  const plain = (words) => h("p", {class: "io-none"}, h("span", {text: words}));
  const sideH = o.level === 3 ? "h4" : "h3";
  const inRows = ioRows(ins, `${o.key}|in`, "inputs", o.own, o);
  const setRows = inRows.length ? [] : ioRows(set, `${o.key}|in`, "values", o.own, o);
  const inKids = inRows.length ? inRows : setRows.length ? [h("p", {class: "io-none"}, none("Set at launch")), ...setRows]
    : before && io.reads && !drawn ? [quiet(io.reads, "Nothing yet")] : [];
  // No line for a running run: its lamp says that it runs
  const say = io.say && io.state !== "running" ? h("p", {class: "io-say"}, status("caution", io.say)) : null;
  const rows = ioRows(outs, `${o.key}|out`, "outputs", o.own, o);
  const later = o.later || null;
  // a run page's head has its own Files jump
  const files = io.files && o.files ? h("p", {class: "io-files"}, o.files(io.files, io.files_more)) : null;
  const empty_ = !rows.length && !say && !o.media && before && io.writes && !drawn ? quiet(io.writes, "Nothing yet") : null;
  const outKids = [say, ...rows, later, empty_, files].filter(Boolean);
  // IDs fit again when a preview changes the rows' width
  const rowsEl = outKids.length ? watchFit(h("div", {class: "io-out-rows"}, ...outKids)) : null;
  const lone = drawn && !inKids.length && !rowsEl;
  const body = !lone && (rowsEl || o.preview)
    ? h("div", {class: "io-out-body"}, ...(o.rowsFirst ? [rowsEl, o.preview] : [o.preview, rowsEl])) : null;
  const inSide = inKids.length ? watchFit(h("div", {class: "io-side io-in"}, h(sideH, {class: "io-h", text: "Input"}), ...inKids)) : null;
  const outSide = body ? h("div", {class: "io-side io-out"}, h(sideH, {class: "io-h", text: "Output"}), body) : null;
  // One line, not two sides that each say Nothing yet
  const bare = before && !ins.length && !outs.length && !say && !o.media && !o.drawn && !o.preview && !o.later
    && !io.error && !!io.reads && !!io.writes;
  if (bare && o.bare === false) return null;
  if (!bare && !lone && !inSide && !outSide && !io.error) return null;
  const line = bare ? plain(`${io.reads}; ${String(io.writes).replace(/^Writes\b/, "writes")}${/[.!?]$/.test(io.writes) ? "" : "."}`)
    : null;
  const sides = inSide || outSide ? h("div", {class: "io-sides"}, inSide, outSide) : null;
  const sec = section("Input and output", {id: o.fold ? null : o.id, level: o.level, cls: `io-block io-on-${o.page}`,
    note: o.note || null, tools: o.tools || null},
  io.error ? note("warn", `Its input and output could not be read: ${maskErr(io.error)}.`) : null,
  ...(lone ? [o.preview] : bare ? [line, files] : [sides]));
  // io-gone takes an empty side with it, and the block when no other side is left
  if (outSide && !rowsEl) {
    body.addEventListener("io-gone", () => {
      outSide.hidden = true;
      if (!inSide && !io.error) sec.hidden = true;
    });
  }
  const h2 = sec.querySelector(".section-head :is(h2, h3)");
  if (h2) { h2.id = `${o.id}-h`; sec.setAttribute("aria-labelledby", h2.id); }
  if (!o.fold) return sec;
  // o.fold: not the page's subject, so it draws closed
  return h("details", {class: "disclosure io-fold", id: o.id, "data-key": `${o.key}|fold`,
    ontoggle: (ev) => { if (ev.target.open) fitIds(ev.target); }},
  h("summary", {}, h("span", {class: "record-title", text: "Input and output"}), h("span", {class: "io-fold-note", text: o.fold})), sec);
}
// The Lineage station's answer: a run's folder and ID, or its page address, opens that run at its Lineage
const RUN_REF = /^([a-z0-9][a-z0-9-]{0,40})\/([0-9A-Za-z][0-9A-Za-z-]{5,63})\/?$/;
function lineageLookup() {
  const input = h("input", {type: "text", id: "lineage-run", class: "lookup-in", spellcheck: "false", autocomplete: "off",
    placeholder: "alpasim/<run-id>, or a run page's address"});
  const msg = h("p", {class: "field-error", id: "lineage-run-error", hidden: true});
  const go = (e) => {
    e.preventDefault();
    const v = input.value.trim().replace(/^.*#\/run\/gpu\//, "");
    const m = RUN_REF.exec(v);
    msg.hidden = !!m;
    input.setAttribute("aria-invalid", String(!m));
    if (!m) {
      msg.replaceChildren(mark("caution"), h("span", {text: "Give the run's folder and ID, such as alpasim/<run-id>."}));
      input.setAttribute("aria-describedby", msg.id);
      return;
    }
    RUN_JUMP = {hash: runHref("gpu", m[1], m[2]), to: "run-lineage"};
    location.hash = RUN_JUMP.hash;
  };
  const form = h("form", {class: "run-lookup", onsubmit: go}, h("label", {class: "field", for: "lineage-run"}, "Run", input),
    h("button", {type: "submit", class: "primary"}, "Show its lineage"), msg);
  return section("Find a run's lineage", {id: "stage-lookup"}, form);
}
// The lineage of the newest AlpaSim run that succeeded, read after the page draws
function newestChain() {
  const box = h("div", {class: "io-preview io-chain"}, loading("Reading the newest AlpaSim run…"));
  box.dataset.keep = "io-chain";
  api("/api/runs", {b: "gpu", dir: "alpasim"}).then(async (d) => {
    const r = (d.runs || []).find((x) => x.status === "SUCCEEDED");
    if (!r) { box.replaceChildren(h("p", {class: "io-none"}, none("No AlpaSim run has succeeded yet: the chain of the newest one shows here."))); return; }
    const l = await api("/api/lineage", {b: "gpu", dir: "alpasim", id: r.run_id});
    box.replaceChildren(h("p", {class: "io-chain-head"}, "From the run records: the lineage of the newest AlpaSim run, ",
      runAtLink(runHref("gpu", "alpasim", r.run_id), "run-lineage", r.run_id)),
    watchFit(h("div", {class: "lineage-flow"}, lineageGraph(l, `chain|${r.run_id}`, {self: "Newest AlpaSim run"}))));
    if (box.isConnected) fitIds(box);
  }).catch((e) => box.replaceChildren(errorBox(e, "Could not read the newest AlpaSim run.")));
  return box;
}
// --- Auto-play output clips ----------------------------------------------------------------------------------------
// The operator's choice holds until a reload (the page stores nothing). Before a choice, reduced motion turns it off
let AUTO_NEXT = null;
const autoNextOn = () => (AUTO_NEXT === null ? !reducedMotion() : AUTO_NEXT);
// next(showing) skips the videos that played since the last at(i), so that cameras shown in step do not play their
// moment again (outputVideos puts front wide videos first). -1 after the last: the list plays once
function outputOrder(vids) {
  let at = 0;
  const played = new Set(), id = (y) => `${y.b}|${y.key}`;
  return {
    at: (i) => { if (i >= 0) { at = i; played.clear(); } },
    next: (showing) => {
      for (const y of showing || []) played.add(id(y));
      for (let j = at + 1; j < vids.length; j += 1) if (!played.has(id(vids[j]))) { at = j; return j; }
      return -1;
    },
  };
}
// The box in a section head and the step that plays the next output. Returns {box, at(i), next()}: at(i) is the
// operator's choice, next is the player's o.ended. The focus stays in the player if it was there; no scroll
function autoNext(player, vids, rel, set, shown) {
  const order = outputOrder(vids);
  const box = h("input", {type: "checkbox", id: "out-auto", checked: autoNextOn(),
    onchange: () => { AUTO_NEXT = box.checked; }});
  const next = () => {
    const j = box.checked ? order.next(player.showing()) : -1;
    if (j < 0) return;
    const x = vids[j], inFig = player.fig.contains(document.activeElement);
    player.show(x, set(x));
    if (shown) shown(x);
    if (inFig && !player.fig.contains(document.activeElement)) {
      const f = player.fig.querySelector(".cam-play");
      if (f) f.focus({preventScroll: true});
    }
    player.play(true);
    announce(`Playing ${rel(x)}, ${j + 1} of ${vids.length}`);
  };
  return {box: h("label", {class: "check out-auto", for: "out-auto"}, box,
    h("span", {class: "check-label", text: "Auto-play output clips"})), at: order.at, next};
}
// camPlayer o.shown. A file named by its camera alone (camera_front_wide_120fov.mp4) is that camera in words
const camFile = (key) => { const c = camAt(key); return c && String(key).split("/").pop() === `${c.cam}.mp4` ? c.cam : null; };
const outCaption = (cap, vids, rel, inChips) => (y, k, cs) => {
  // A camera with two or more videos keeps their paths, which tell them apart
  const i = vids.findIndex((v) => v.b === y.b && v.key === y.key), n = vids.length;
  const named = vids.map((v) => camFile(v.key)), c = String(rel(y)).endsWith(".mp4") ? camFile(y.key) : null;
  cap.replaceChildren(...keep([k > 1 ? h("span", {text: plural(k, (cs || []).some(isBev) ? "view" : "camera")})
    : c && named.filter((x) => x === c).length === 1 ? h("span", {title: mask(rel(y)), text: camName(c, named.filter(Boolean))})
      : fitName(rel(y), y.key),
    k < 2 && i >= 0 && n > 1 && !inChips ? h("span", {class: "of", text: `${i + 1} of ${n}`}) : null,
    viewButton(y.b, y.key, "video", {label: "Play larger", aria: `Play ${rel(y)} in the viewer`, cls: "small quiet fs-hide"})]));
  if (cap.isConnected) fitIds(cap);
};
function outputSection(b, dir, prefix, vids, live, moreNotes, caps, rec, variant, pool) {
  // A live run has no Output media yet (the page redraws every 15 s)
  if (live) return [null, null];
  if (!vids.length && !caps) return [null, null];
  const path = (x) => (x.key.startsWith(prefix) ? x.key.slice(prefix.length) : x.key);
  // An AlpaGym run's rollout videos by training step, the last first: it shows how the trained policy drives
  const gym = (x) => (dir === "alpagym" ? /(?:^|\/)step_0*(\d+)\/rollout_(\d+)\.mp4$/.exec(x.key) : null);
  if (vids.some(gym)) vids = [...vids].sort((a, c) => Number((gym(c) || [])[1] || -1) - Number((gym(a) || [])[1] || -1));
  // A lake clip outside the run (a caption run's) by its row's words
  const rel = (x) => { const m = gym(x); return m ? `Step ${m[1]} · rollout ${m[2]}`
    : (!x.key.startsWith(prefix) && clipWords(x)) || path(x); };
  const n = vids.length;
  const cap = h("figcaption", {});
  // A variant's input plays muted beside it and follows it, so that the two compare frame by frame
  let auto = null;
  const cams = n ? camPlayer({cap, aria: (x) => `Output video ${rel(x)}`, shown: (y, k, cs) => caption(y, k, cs),
    ended: () => { if (auto) auto.next(); }}) : null;
  const setOf = (x) => camSet(x, vids, pool);
  // When the first video's cameras are all the outputs, the chips are the list
  const first = n ? setOf(vids[0]) : null;
  const inChips = !!first && n > 1 && vids.every((x) => first.some((m) => m.b === x.b && m.key === x.key));
  // The facts follow the shown video's preset
  const facts = n && variant && (variant.presets || []).length ? h("div", {class: "variant-slot"}) : null;
  const rows = [];   // [video, row]; a video can have two or more caption window rows
  const caption = outCaption(cap, vids, rel, inChips);
  const show = (x) => {
    if (facts) facts.replaceChildren(variantFacts(variant, x.key));
    for (const [y, tr] of rows) if (y === x) tr.setAttribute("aria-current", "true"); else tr.removeAttribute("aria-current");
  };
  const pick = (x) => {
    if (auto) auto.at(vids.indexOf(x));
    cams.show(x, setOf(x));
    show(x);
    cams.fig.scrollIntoView({block: "nearest"});
    cams.play();
  };
  // Not when the outputs are the cameras of one moment: they play together, in step
  auto = n > 1 && !inChips ? autoNext(cams, vids, rel, setOf, show) : null;
  const fig = cams ? cams.fig : null;
  // An output with its own input plays beside it; else the run's input videos
  const paired = vids.some((x) => x.input);
  // If Results lists the videos, one line jumps there instead of a list
  const verdicts = vids.every((x) => x.verdict), rowsIn = vids.every((x) => x.verdict || x.inRow);
  let list = null;
  if (caps) {
    const byKey = new Map(vids.map((x) => [x.key, x]));
    // A withheld row's caption run is this run's own: not linked
    const own = (/run_id=([^/]+)\/$/.exec(prefix) || [])[1];
    const [tools, t, more] = captionsTable(b, caps, `${b}|${prefix}|captions`, OUT_ROWS,
      (c) => { if (byKey.has(c.key)) pick(byKey.get(c.key)); }, own);
    for (const tr of t.querySelectorAll("tbody tr[data-key]")) {
      const v = byKey.get(tr.dataset.key);
      if (v) rows.push([v, tr]);
    }
    const cut = caps.truncated ? note("", `Showing the first ${caps.shown.toLocaleString("en")} of `
      + `${caps.total.toLocaleString("en")} captions of run.json.`) : null;
    list = h("div", {class: "out-captions"}, captionsAbout(caps), cut, heldPlans(caps.clips),
      tools ? h("div", {class: "table-tools"}, tools) : null, t, more);
  } else if (n > 1 && rowsIn) {
    const wsm = paired && vids.every((x) => !x.input || x.input.label === "WSM control");
    list = h("p", {class: "out-jump"}, h("button", {type: "button", class: "quiet", onclick: () => jumpTo("run-results")},
      verdicts ? `${plural(n, "output")}, with their verdicts, in Results`
        : `${plural(n, "video")}, ${vids[0].per || "per camera"}, in Results`),
    paired ? h("span", {text: wsm ? ". Each view's button there plays it here, beside its WSM control."
      : ". Play output there plays it here, beside its input."}) : null);
  } else if (n > 1 && !inChips) {
    const noted = vids.some((x) => x.note);
    const t = table([{t: "Video", grow: true}, ...(noted ? [{t: "Note", cls: "soft"}] : []), {t: "", shrink: true, act: true}],
      vids.map((x) => [fitName(rel(x), x.key), ...(noted ? [x.note ? mask(x.note) : dash()] : []),
        h("button", {type: "button", class: "small", "aria-label": `Play ${rel(x)} here`, onclick: () => pick(x)}, "Play")]));
    [...t.querySelectorAll("tbody tr")].forEach((tr, i) => rows.push([vids[i], tr]));
    list = [t, capRows(t, n, `${b}|${prefix}|videos`, "videos", OUT_ROWS)];
  }
  if (n) { cams.show(vids[0], first); show(vids[0]); }
  // Both counts: a caption run can have more windows than videos. A withheld row is not a caption
  const held = caps ? heldCount(caps) : 0, nc = caps ? caps.clips.length - held : 0;
  const count = caps && (nc !== n || held) ? `${plural(n, "video")} · ${plural(nc, "caption")}` : n > 1 ? n : null;
  const notes = (moreNotes || []).map((x) => note("", maskErr(sentence(x))));
  const long = !!fig && (!!caps || (n > 1 && !rowsIn && !inChips));
  const sec = section("Output", {id: "run-output", count, tools: auto ? auto.box : null}, fig, facts, long ? null : [list, notes]);
  const more = long ? h("div", {class: "out-more", role: "group", "aria-label": caps ? "Output captions" : "Output videos"}, list, notes)
    : null;
  // Kept across redraws, keyed by the videos, so that player and list go back together (router.js keepMedia)
  const k = `out|${b}|${vids.map((x) => x.key).join(",")}|${nc}`;
  sec.dataset.keep = k;
  if (more) more.dataset.keep = `${k}|more`;
  if (paired) {
    OUT_PICK.set(sec, (bb, key) => {
      const x = vids.find((v) => v.b === bb && v.key === key);
      if (!x) return false;
      pick(x);
      // lower case, but an acronym (WSM) stays
      const side = x.input ? String(x.input.label || "Input").replace(/^[A-Z](?=[a-z])/, (c) => c.toLowerCase()) : "";
      announce(`Playing ${rel(x)}${side ? ` beside its ${side}` : ""}, in Output`);
      return true;
    });
  }
  return [sec, more];
}
// Keyed by the Output section, so that a block that a redraw keeps (router.js keepMedia) keeps its own player
const OUT_PICK = new WeakMap();
const playInOutput = (b, key) => {
  const sec = $("run-output");
  const play = sec && OUT_PICK.get(sec);
  return !!play && play(b, key);
};
// more (a long output list) goes under both; in the DOM it follows the output, so that screen readers get output,
// list, parameters
function runDuo(out, params, more) {
  if (more && !params) out.append(more);
  return out && params ? h("div", {class: "duo two run-duo"}, out, more, params) : out || params;
}
const ioVersion = (e) => {
  const cut = (v) => (String(v).length > 14 ? `${String(v).slice(0, 12)}…` : String(v));
  return e.version_id ? [`version ${cut(e.version_id)}`, e.version_id] : e.sha256 ? [`sha256:${cut(e.sha256)}`, e.sha256]
    : e.revision ? [shortRev(e.revision), e.revision] : num(e.object_count) !== null
      ? [`${plural(e.object_count, "object")}${e.truncated ? " or more" : ""}`, ""] : e.etag ? [`ETag ${cut(e.etag)}`, e.etag] : null;
};

// A long value shows 2 lines, so that a narrow column does not push Next down. It breaks after a comma or a slash,
// not inside a name
const HEX_VALUE = /^(sha256:)?[0-9a-f]{40,64}$/;
const commaBreaks = (t) => t.split(/(?<=[,/])/).flatMap((p, i) => (i ? [h("wbr"), p] : [p]));
function paramValue(k, v) {
  const t = mask(typeof v === "string" ? v : JSON.stringify(v));
  if (HEX_VALUE.test(t)) return h("span", {class: "fact-copy"}, h("code", {title: t, text: shortRev(t)}), copyButton(t, "Copy", `Copy ${k}`));
  if (t.length <= 60 && !t.includes("\n")) {
    const c = h("code", {class: "pval"}, commaBreaks(t));
    return t.length > 40 && !/\s/.test(t) ? h("span", {class: "fact-copy"}, c, copyButton(t, "Copy", `Copy ${k}`)) : c;
  }
  return clampBox(t, {mono: true, copy: true, name: k, kids: commaBreaks(t)});
}
// All rows share one key column (app.css subgrid), so that the values line up
const pv = (k, v, plain) => h("div", {class: "pv"}, h("dt", {}, plain ? k : code(k)), h("dd", {}, paramValue(k, v)));
const pvGrid = (rows) => (rows.length ? h("dl", {class: "params-grid"}, rows) : null);
// A filter from 10 rows. After a redraw, the placeholder (the focus key) brings the focus back
function recordedList(xs) {
  const rows = xs.map(([k, v]) => pv(k, v));
  if (rows.length < 10) return [null, pvGrid(rows)];
  const count = h("span", {class: "filter-count", "aria-live": "polite"});
  const input = h("input", {type: "search", class: "filter", placeholder: "Filter parameters", "aria-label": "Filter parameters",
    spellcheck: "false"});
  const miss = h("p", {class: "empty-text", hidden: true, text: "Nothing matches. Clear the filter to see every parameter."});
  input.addEventListener("input", () => {
    const q = input.value.trim().toLowerCase();
    let n = 0;
    for (const r of rows) { const hit = !q || r.textContent.toLowerCase().includes(q); r.hidden = !hit; n += hit ? 1 : 0; }
    miss.hidden = !q || n > 0;
    const text = q ? `${n} of ${rows.length} shown` : "";
    if (count.textContent !== text) count.textContent = text;
  });
  return [h("div", {class: "params-tools"}, h("span", {class: "filter-tools"}, count, input)), pvGrid(rows), miss];
}
// The open state is kept per run, so that the 15-second redraw does not close it
const PARAMS_OPEN = new Set();
function capItems(items, key, noun, n) {
  if (items.length <= n) return null;
  const btn = h("button", {type: "button", class: "quiet", "aria-expanded": "false"});
  const set = (open) => {
    if (open) PARAMS_OPEN.add(key); else PARAMS_OPEN.delete(key);
    items.slice(n).forEach((x) => { x.hidden = !open; });
    btn.textContent = open ? `Show fewer ${noun}` : `Show all ${items.length} ${noun}`;
    btn.setAttribute("aria-expanded", String(open));
  };
  btn.addEventListener("click", () => set(!PARAMS_OPEN.has(key)));
  set(PARAMS_OPEN.has(key));
  return h("div", {class: "cap-tools"}, btn);
}
// Parameters: Launch's KEY=VALUE and # lines, then the run.json values that no launch key holds. Without launch lines,
// the run.json params, identity keys first. A search shows its result facts (lib/search.py SETUP_LABELS)
const PARAM_ROWS = 8;
const SEARCH_FACTS = ["Query", "Example", "Mode", "Results", "Filter", "Camera", "Window cameras", "Source", "Vehicle", "Rig",
  "Tags"];
function paramsBlock(b, dir, id, r, running) {
  const raw = isObj(r.info.params) ? r.info.params : {};
  const recorded = Object.entries(raw);
  const rl = r.relaunch;
  const launch = rl && Object.keys(rl.params || {}).length ? Object.entries(rl.params) : null;
  const notes = ((rl && rl.named) || []).map((n) => h("p", {class: "param-named"},
    code(n.value ? mask(`${n.key}=${n.value}`) : n.key), h("span", {class: "param-why", text: sentence(maskErr(n.why))})));
  const first = IDENTITY[dir] || [];
  const at = (k) => (first.includes(k) ? first.indexOf(k) : first.length);
  // How it started has its own group, so its params leave the grid
  const began = recorded.length ? r.start || [] : [];
  const told = new Set(began.flatMap((f) => (f.reused_from ? ["aux_reused_from"] : [f.key])));
  const nFacts = began.filter((f) => f.value || f.reused_from).length;
  let rows, text, label;
  if (launch) {
    rows = launch.map(([k, v]) => pv(k, v));
    text = [...launch.map(([k, v]) => `${k}=${v}`), ...rl.named.flatMap(namedLines)].join("\n");
    label = [launch.length === 1 ? "Copy launch key" : "Copy launch keys",
      "Copy the launch keys as KEY=VALUE lines, as Launch with these parameters takes them"];
  } else if (dir === "search-query" && r.results) {
    const fx = (r.results.facts || []).filter(([k]) => SEARCH_FACTS.includes(k));
    rows = fx.map(([k, v]) => pv(k, v, true));
    text = fx.map(([k, v]) => `${k}: ${v}`).join("\n");
    label = ["Copy as shown", "Copy the search's query, mode, k and filter as shown"];
  } else {
    const xs = [...recorded].sort(([a], [c]) => at(a) - at(c));
    rows = xs.filter(([k]) => !told.has(k)).map(([k, v]) => pv(k, v));
    text = xs.map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`).join("\n");
    label = ["Copy as recorded", "Copy the parameters as the run recorded them (name=value lines)"];
  }
  if (!rows.length && !notes.length && !began.length) return null;
  // The same name in lower case or singular counts as filled
  const named = new Set((launch || []).map(([k]) => k.toLowerCase()));
  const from = new Set((rl && rl.filled_from) || []);
  const extra = launch ? recorded.filter(([k]) => !told.has(k) && !from.has(k) && !named.has(k.toLowerCase())
    && !named.has(k.toLowerCase().replace(/s$/, ""))).sort(([a], [c]) => at(a) - at(c)) : [];
  // Two columns read top to bottom: two pairs per row would leave a gap beside a tall value
  const half = Math.ceil(rows.length / 2);
  const grid = rows.length > 1 ? h("div", {class: "params-cols"}, h("dl", {class: "params-grid params-half"}, rows.slice(0, half)),
    h("dl", {class: "params-grid params-half"}, rows.slice(half))) : pvGrid(rows);
  // One unit for all the parts below
  const all = rows.length + nFacts + extra.length;
  const n = all ? plural(all, "setting") : "";
  return h("details", {class: "disclosure record run-params", id: "run-params", "data-key": "run-params"},
    h("summary", {}, h("span", {class: "record-title", text: "Parameters"}), n ? h("span", {class: "record-hint", text: n}) : null),
    rows.length ? h("div", {class: "params-tools"}, copyButton(text, label[0], label[1])) : null,
    grid, capItems(rows, `${b}|${dir}|${id}`, "parameters", PARAM_ROWS), notes, startGroup(began),
    extra.length ? [h("h3", {class: "params-sub", text: `Recorded by the run only (${extra.length})`}), ...recordedList(extra)] : null);
}
// A NuRec run's start facts and reused aux data. Copy launch keys leaves them out: the runner derives them from the
// launch keys
function startGroup(xs) {
  if (!xs.length) return null;
  const reused = (id) => ["reused from ", idLink(runHref("gpu", "nurec", id), `nurec/${id}`), " by its aux identity"];
  const value = (f) => (f.reused_from ? reused(f.reused_from) : !f.value ? none("not recorded")
    : [code(mask(f.value)), f.from ? [": ", code(f.from), f.uri ? [" ", h("code", {}, breakable(mask(f.uri)))] : null] : null]
      .concat(f.default ? [": the recipe's default, not given at the launch"] : f.note ? [`: ${f.note}`] : []));
  return [h("h3", {class: "params-sub"}, "How it started ",
    h("span", {class: "params-sub-note", text: "(the runner derives these from the launch keys; no key of their own)"})),
  h("dl", {class: "params-grid start-facts"}, xs.map((f) => h("div", {class: "pv"},
    h("dt", {text: f.reused_from ? "aux data" : f.key}), h("dd", {}, value(f)))))];
}
// Lineage: LF_SHOW items per group; the rest open in place and stay open on reload
const LF_SHOW = 3;
const LINEAGE_OPEN = new Set();
// A running run redraws every 15 seconds: the last lineage draws at once, so that the page does not jump
const LINEAGE_LAST = new Map();
// The section that the next page opens at (once, and only on the page that it names)
let RUN_JUMP = null;
// A plain click opens the run at section to; a new tab opens it at its top
function runAtLink(href, to, text) {
  return h("a", {href, class: "quiet", onclick: (ev) => {
    if (ev.button === 0 && !ev.metaKey && !ev.ctrlKey && !ev.shiftKey && !ev.altKey) RUN_JUMP = {hash: href, to};
  }}, text);
}
const KIND_NAME = /^([\w.-]{1,24}):(.+)$/;
// kind:path: only the kind when the location shows the path
function ioName(e) {
  const m = KIND_NAME.exec(String(e.name || ""));
  return m && String(e.key || e.uri || "").replace(/\/$/, "").endsWith(m[2].replace(/\/$/, "")) ? m[1] : e.name;
}
const lfKind = (e) => (KIND_NAME.exec(String(e.name || "")) || [])[1] || null;
// An unknown bucket (hf:// and others) gets text and Copy only. Copy sits beside the link, so that it does not open it.
// shown: the text in place of the location
function lfLink(e, shown) {
  const label = mask(shown || e.key || e.uri);
  if (e.b && e.key) {
    if (e.run) return idLink(runHref(e.b, e.run.dir, e.run.id), label);
    const drive = e.b === "lake" ? /^raw\/([A-Za-z0-9._-]+)\/$/.exec(e.key) : null;
    if (drive) return idLink(`#/drive/${enc(drive[1])}`, label);
    if (VIEW_LABEL[e.kind]) {
      const what = `${VIEW_LABEL[e.kind]} ${label}`;
      const words = !!shown && /\s/.test(label);
      const read = (cls, title) => h("button", {type: "button", class: `id-link lf-view${cls}`, title, "aria-label": what,
        onclick: () => openViewer(e.b, e.key, e.kind)}, h("span", {class: words ? "id is-words" : "id", text: label}));
      // Words in place of the key wrap, never a middle cut that drops the clip (as ioClipName)
      if (words) return h("span", {class: "io-clipkey"}, read("", mask(e.key)), copyButton(e.key, "Copy", `Copy the key of ${label}`));
      return idBox(read(" idbox-text", what), label);
    }
    const folder = e.key.endsWith("/") ? e.key : e.key.slice(0, e.key.lastIndexOf("/") + 1);
    if (folder) return idLink(`#/browse/${e.b}/${enc(folder)}`, label);
  }
  return fitName(label, mask(e.key || e.uri));
}
// The first 3 items and one line for the kinds that repeat (train 8 · eval 3)
function lfCapped(key, items, render) {
  const lis = items.map(render);
  const list = h("ul", {class: "lf-list"}, lis);
  if (items.length <= LF_SHOW) return [list];
  const kinds = new Map();
  for (const e of items) if (lfKind(e)) kinds.set(lfKind(e), (kinds.get(lfKind(e)) || 0) + 1);
  let folded = [...kinds].filter(([, n]) => n > 1);
  let shown = items.map((e, i) => i).filter((i) => !folded.some(([k]) => k === lfKind(items[i]))).slice(0, LF_SHOW);
  // All of repeating kinds (search hits): the first 3, and the summary line only for 2 or more kinds
  if (!shown.length) [shown, folded] = [[0, 1, 2], folded.length > 1 ? folded : []];
  const fold = folded.length ? h("li", {class: "lf-fold", text: folded.map(([k, n]) => `${mask(k)} ${n}`).join(" · ")}) : null;
  if (fold) list.append(fold);
  const btn = h("button", {type: "button", class: "quiet lf-more", "aria-expanded": "false"});
  const set = (open) => {
    lis.forEach((li, i) => { li.hidden = !open && !shown.includes(i); });
    if (fold) fold.hidden = open;
    btn.textContent = open ? "Show fewer" : `Show all ${items.length}`;
    btn.setAttribute("aria-expanded", String(open));
    if (open) LINEAGE_OPEN.add(key); else LINEAGE_OPEN.delete(key);
  };
  btn.addEventListener("click", () => { set(btn.getAttribute("aria-expanded") !== "true"); fitIds(list); });
  set(LINEAGE_OPEN.has(key));
  return [list, h("div", {class: "lf-tools"}, btn)];
}
const lfGroup = (title, key, items, render) => (items.length
  ? h("div", {class: "lf-group"}, h("h4", {text: title}), ...lfCapped(key, items, render)) : null);

// --- The lineage graph -----------------------------------------------------------------------------------------------
// Left to right: what this run read, this run, then the runs that read it and All N files. A line is named by what the
// later run read; a line to a hidden node ends at its column's +N more
const leafOf = (s) => String(s || "").replace(/\/+$/, "").split("/").pop();
// centerpoint_pai_v3.pth: centerpoint_pai_v3
const modelWord = (m) => {
  const k = KIND_NAME.exec(String(m));
  return leafOf(k ? k[2] : m).replace(/\.(pth|pt|ckpt|safetensors|onnx|bin)$/i, "");
};
const tenthsOf = (x) => String(Math.round(Number(x) * 10) / 10);
// lib/runs.py run_brief in lines. noDrive: the node names the drive already
function briefLines(b, noDrive) {
  if (!b) return [];
  const where = Number.isInteger(b.clip) ? `clip ${b.clip}`
    : b.start_s !== undefined && b.end_s !== undefined ? `${tenthsOf(b.start_s)}–${tenthsOf(b.end_s)} s` : null;
  const drive = b.drive && !noDrive ? `Drive ${mask(b.drive)}${where ? ` · ${where}` : ""}` : where ? cap(where) : null;
  const model = b.model ? mask(b.model) + (b.revision ? ` @ ${mask(b.revision)}` : "") : null;
  return keep([
    drive ? h("span", {class: "lg-line", title: drive, text: drive}) : null,
    model ? h("span", {class: "lg-line lg-model", title: model}, h("span", {class: "lg-mname", text: modelWord(mask(b.model))}),
      b.revision ? h("span", {class: "lg-rev", text: `@ ${mask(b.revision).slice(0, 8)}`}) : null) : null,
    b.driver ? h("span", {class: "lg-line", title: mask(b.driver), text: `Driver ${policyWord(mask(b.driver))}`}) : null,
  ]);
}
// rel: the link's description, hidden as text so that a screen reader says it once
let LG_N = 0;
function lgRun(x, rel) {
  const word = stageWord(x.dir);
  const facts = keep([x.time ? h("span", {title: when(x.time), text: ago(x.time)}) : null,
    x.via ? h("span", {class: "lg-via", text: x.via}) : null]);
  const rid = rel ? `lg-rel-${++LG_N}` : null;
  return h("li", {class: "lg-node"},
    h("div", {class: "lg-head"}, h("a", {class: "lg-name", href: runHref(x.b, x.dir, x.run_id), title: mask(x.run_id),
      "aria-label": `${word} run ${mask(x.run_id)}`, "aria-describedby": rid, text: word}), runLamp(x.status, x.result, true)),
    briefLines(x.brief), rel ? h("span", {class: "sr-only", id: rid, "aria-hidden": "true", text: rel}) : null,
    h("span", {class: "lg-facts"}, h("span", {class: "lg-id"}, fitName(mask(x.run_id))),
      facts.flatMap((f, i) => (i ? [" · ", f] : [f]))));
}
// Wrap at separators with a <wbr>, which a copy of the text does not hold
function wrapAtParts(el) {
  const id = el.querySelector(".id");
  if (id) id.replaceChildren(...id.textContent.split(/(?<=[_./-])/).flatMap((p, i) => (i ? [h("wbr"), p] : [p])));
  return el;
}
// An input that no run wrote
function lgSource(s) {
  const leaf = leafOf(mask(s.key || s.uri)).replace(/^[a-z_]+=/, "");   // drive_id=dr-a: dr-a
  return h("li", {class: "lg-node is-source"}, h("div", {class: "lg-head"}, h("span", {class: "lg-kind", text: mask(s.say || "Input")})),
    h("span", {class: "lg-line lg-src"}, wrapAtParts(lfLink(s, leaf))), briefLines(s.brief, s.brief && s.brief.drive === leaf),
    h("span", {class: "sr-only", text: ", read by this run"}));
}
// items: {id, el, near, bary}: near joins a shown node nearer this run, bary is those nodes' mean height. Joined items
// come first in their nodes' order, so that few lines cross. cut: the runs that the server left out
function lgColumn(key, items, cut, extra) {
  const order = [...items.filter((x) => x.near).sort((a, b) => a.bary - b.bary), ...items.filter((x) => !x.near)];
  const lis = order.map((x) => x.el);
  const list = h("ul", {class: "lg-list"}, lis);
  const total = order.length + cut.n;
  if (total <= LF_SHOW) return {el: h("div", {class: "lg-col"}, list, extra), shown: order.map((x) => x.id)};
  const note = cut.n ? h("p", {class: "lf-cut"}, `Showing ${order.length} of ${total}. `,
    cut.step ? link(`#/step/${cut.step.id}`, `Open ${cut.step.title}`) : null) : null;
  const btn = h("button", {type: "button", class: "quiet lf-more lg-more", "aria-expanded": "false"});
  const set = (open) => {
    lis.forEach((li, i) => { li.hidden = !open && i >= LF_SHOW; });
    if (note) note.hidden = !open;
    btn.textContent = open ? "Show fewer" : `+${total - LF_SHOW} more`;
    btn.setAttribute("aria-expanded", String(open));
    if (open) LINEAGE_OPEN.add(key); else LINEAGE_OPEN.delete(key);
  };
  btn.addEventListener("click", () => { set(btn.getAttribute("aria-expanded") !== "true"); fitIds(list); lgDraw(btn.closest(".lg-graph")); });
  set(LINEAGE_OPEN.has(key));
  const shown = order.filter((x, i) => LINEAGE_OPEN.has(key) || i < LF_SHOW).map((x) => x.id);
  return {el: h("div", {class: "lg-col"}, list, h("div", {class: "lf-tools"}, btn), note, extra), shown};
}
// Lines draw after layout, and again on a resize or an open. A graph that leaves the page stops being watched
const LG_RO = typeof ResizeObserver === "undefined" ? null
  : new ResizeObserver((es) => { for (const e of es) lgDraw(e.target.closest(".lg-graph")); });
// A curve q = [x1, y1, x2, y2] crosses each gap; lgAt gives its point at t. A line that skips a column goes LG_PASS px
// over or under it
const LG_PASS = 12;
const lgCurve = ([x1, y1, x2, y2]) => { const dx = Math.max(16, (x2 - x1) / 2); return `C${x1 + dx} ${y1} ${x2 - dx} ${y2} ${x2} ${y2}`; };
const lgAt = ([x1, y1, x2, y2], t) => {
  const dx = Math.max(16, (x2 - x1) / 2), m = 1 - t;
  const b = (p0, p1, p2, p3) => m * m * m * p0 + 3 * m * m * t * p1 + 3 * m * t * t * p2 + t * t * t * p3;
  return [b(x1, x1 + dx, x2 - dx, x2), b(y1, y1, y2, y2)];
};
function lgDraw(g) {
  const grid = g && g.querySelector(".lg-cols");
  if (!grid) return;
  if (!g.isConnected) { if (LG_RO && g.dataset.seen) LG_RO.unobserve(grid); return; }
  g.dataset.seen = "1";
  const box = grid.getBoundingClientRect();
  if (!box.width) return;
  const cols = [...grid.querySelectorAll(":scope > .lg-col")];
  const colBox = cols.map((c) => { const r = c.getBoundingClientRect(); return {l: r.left - box.left, r: r.right - box.left, t: r.top - box.top, b: r.bottom - box.top}; });
  const end = (id) => {
    const li = g.lgNodes.get(id);
    if (!li) return null;
    const col = cols.indexOf(li.closest(".lg-col"));
    if (!li.hidden) return {el: li, node: true, col};
    const more = li.closest(".lg-col").querySelector(".lg-more");
    return more ? {el: more, node: false, col} : null;
  };
  const paths = [], said = [], seen = new Set(), drawn = [];
  for (const e of g.lgEdges) {
    const a = end(e.from), b = end(e.to);
    // A line of a run that does not show ends at its column's +N more, only from or to the next column
    if (!a || !b || (!a.node || !b.node) && (!a.node && !b.node || b.col - a.col > 1)) continue;
    const ra = a.el.getBoundingClientRect(), rb = b.el.getBoundingClientRect();
    const x1 = ra.right - box.left, y1 = ra.top + ra.height / 2 - box.top;
    const x2 = rb.left - box.left, y2 = rb.top + rb.height / 2 - box.top;
    const k = `${Math.round(x1)},${Math.round(y1)},${Math.round(x2)},${Math.round(y2)}`;
    if (seen.has(k)) continue;
    seen.add(k);
    // Round a skipped column on the nearer side, never behind a node. A narrow end (+N more) reaches the column's edge
    // straight
    const pts = [[Math.max(x1, colBox[a.col].r), y1]];
    for (let c = a.col + 1; c < b.col; c++) {
      const r = colBox[c], mid = y1 + ((y2 - y1) * ((r.l + r.r) / 2 - x1)) / (x2 - x1);
      const y = mid - r.t < r.b - mid ? r.t - LG_PASS : r.b + LG_PASS;
      pts.push([r.l, y], [r.r, y]);
    }
    pts.push([Math.min(x2, colBox[b.col].l), y2]);
    const qs = [];
    for (let i = 0; i + 1 < pts.length; i += 2) qs.push([...pts[i], ...pts[i + 1]]);
    const dash = e.dash || !a.node || !b.node;
    const d = [`M${x1} ${y1}`, ...qs.map((q) => `L${q[0]} ${q[1]} ${lgCurve(q)}`), `L${x2} ${y2}`].join(" ");
    paths.push(svg("path", {d, class: dash ? "is-dash" : "is-line"}));
    for (const q of qs) drawn.push({from: e.from, to: e.to, say: e.say, q});
    // the words go on the gap next to the run that read them
    if (e.say && a.node && b.node) said.push({...e, q: qs[qs.length - 1], dy: Math.abs(y2 - y1), gap: b.col});
  }
  // The lines of one node that carry the same words into one gap say them once, on the flattest line of the fan
  const flattest = new Map();
  const fan = (e) => [`out|${e.from}|${e.say}|${e.gap}`, `in|${e.to}|${e.say}`];
  for (const e of said) for (const k of fan(e)) {
    if (!flattest.has(k) || e.dy < flattest.get(k).dy) flattest.set(k, e);
  }
  const words = said.filter((e) => fan(e).every((k) => flattest.get(k) === e))
    .map((e) => ({e, el: h("span", {class: "lg-tag", text: e.say})}));
  const s = g.querySelector(".lg-edges");
  s.setAttribute("width", String(grid.scrollWidth));
  s.setAttribute("height", String(grid.scrollHeight));
  s.replaceChildren(...paths);
  g.querySelector(".lg-tags").replaceChildren(...words.map((x) => x.el));
  // A word goes where it covers no other word or another fan's line, from its line's middle outwards
  const placed = [];
  const hits = (a, b) => a.l < b.r && b.l < a.r && a.t < b.b && b.t < a.b;
  const under = (e, r) => drawn.some((d) => !(d.say === e.say && (d.from === e.from || d.to === e.to))
    && Array.from({length: 25}, (_, i) => lgAt(d.q, i / 24)).some(([x, y]) => x > r.l && x < r.r && y > r.t && y < r.b));
  for (const {e, el} of words) {
    const w = el.offsetWidth, ht = el.offsetHeight;
    const boxAt = (t) => { const [x, y] = lgAt(e.q, t); return {x, y, l: x - w / 2, r: x + w / 2, t: y - ht / 2, b: y + ht / 2}; };
    const fits = [0.5, 0.42, 0.58, 0.34, 0.66].map(boxAt).filter((r) => r.l >= e.q[0] - 4 && r.r <= e.q[2] + 4);
    const pick = fits.find((r) => !placed.some((p) => hits(p, r)) && !under(e, r))
      || fits.find((r) => !placed.some((p) => hits(p, r))) || boxAt(0.5);
    placed.push(pick);
    el.style.left = `${pick.x}px`;
    el.style.top = `${pick.y}px`;
  }
  const sc = g.querySelector(".lg-scroll");
  markScroll(sc, "Lineage graph", 2);
  // Once it shows, a graph wider than its box starts with this run in view
  if (!g.dataset.placed && (!sc.checkVisibility || sc.checkVisibility())) {
    g.dataset.placed = "1";
    const me = g.querySelector(".lg-node.is-self").getBoundingClientRect();
    const left = me.left - box.left;
    if (left + me.width > sc.clientWidth) sc.scrollLeft = Math.max(0, left - 16);
  }
}
// Scrolled from its start, it fades on the left too
function lgScroll(grid) {
  const sc = h("div", {class: "lg-scroll ov-scroll", "data-label": "Lineage graph"}, grid);
  sc.addEventListener("scroll", () => sc.classList.toggle("past-start", sc.scrollLeft > 2), {passive: true});
  return sc;
}
// o.running: no later run yet. o.files: the count for All N files. o.self: the words over this run
function lineageGraph(l, key, o) {
  const self = l.self || {};
  const nodes = new Map(), edges = [];
  const words = new Map([[self.id, "this run"]]);
  for (const lv of [...l.up, ...l.down]) for (const x of lv.runs || []) words.set(x.id, stageWord(x.dir));
  const add = (id, el) => { nodes.set(id, el); return {id, el}; };
  const cutOf = (lv) => {
    const runs = lv.runs || [];
    return {n: Math.max(0, (lv.total || 0) - runs.length), step: runs[0] ? stepOfDir(runs[0].b, runs[0].dir) : null};
  };
  const sources = l.sources || [];
  const ups = l.up.length ? l.up : sources.length ? [{runs: [], total: 0}] : [];
  // at: a shown node's height from its column's middle (the columns are centred). col: its column
  const at = new Map([[self.id, 0]]), col = new Map([[self.id, ups.length]]);
  const place = (ids) => ids.forEach((id, i) => at.set(id, i - (ids.length - 1) / 2));
  const join = (x) => {
    const ys = (x.to || []).filter((t) => at.has(t.id)).map((t) => at.get(t.id));
    return {near: ys.length > 0, bary: ys.length ? ys.reduce((a, b) => a + b, 0) / ys.length : 0};
  };
  const upCols = ups.map((lv, k) => {
    const items = (lv.runs || []).map((x) => {
      for (const t of x.to || []) edges.push({from: x.id, to: t.id, say: t.say});
      const rel = (x.to || []).map((t) => `its ${t.say || "output"} for ${words.get(t.id) || "a later run"}`).join("; ");
      col.set(x.id, ups.length - 1 - k);
      return {...add(x.id, lgRun(x, rel)), ...join(x)};
    });
    if (k === 0) {
      sources.forEach((s, i) => {
        edges.push({from: `source:${i}`, to: self.id});
        col.set(`source:${i}`, ups.length - 1);
        items.push({...add(`source:${i}`, lgSource(s)), near: true, bary: 0});
      });
    }
    const c = lgColumn(`${key}|up${k}`, items, cutOf(lv), null);
    place(c.shown);
    return c.el;
  }).reverse();
  const me = h("li", {class: "lg-node is-self", "aria-current": o.self ? null : "page"},
    h("div", {class: "lg-head"}, h("span", {class: "lg-this", text: o.self || "This run"}), h("strong", {class: "lg-step", text: stageWord(self.dir)})),
    briefLines(self.brief));
  nodes.set(self.id, me);
  const selfCol = h("div", {class: "lg-col is-self"}, h("ul", {class: "lg-list"}, me));
  // No later run: a running run says so, an ended run that none read it
  const files = o.files ? h("li", {class: "lg-node is-files"}, h("button", {type: "button", class: "quiet lg-files",
    onclick: () => jumpTo("run-files")}, h("span", {class: "lg-dots", "aria-hidden": "true", text: "…"}),
    o.filesMore ? ` ${o.files}+ files` : o.files === 1 ? " Its file" : ` All ${o.files} files`)) : null;
  if (files) { nodes.set("files", files); col.set("files", ups.length + 1); edges.push({from: self.id, to: "files", dash: true}); }
  const later = l.down.length ? null : h("p", {class: "lg-none", text: o.running ? "No later run yet" : "No run has read it yet"});
  const downCols = l.down.map((lv, k) => {
    const items = (lv.runs || []).map((x) => {
      for (const t of x.to || []) edges.push({from: t.id, to: x.id, say: t.say});
      const rel = (x.to || []).map((t) => `reads ${t.say ? `the ${t.say}` : "the output"} of ${words.get(t.id) || "an earlier run"}`).join("; ");
      col.set(x.id, ups.length + 1 + k);
      return {...add(x.id, lgRun(x, rel)), ...join(x)};
    });
    const c = lgColumn(`${key}|down${k}`, items, cutOf(lv), k === 0 && files ? h("ul", {class: "lg-list"}, files) : null);
    place(c.shown);
    return c.el;
  });
  if (!l.down.length && (files || later)) downCols.push(h("div", {class: "lg-col"}, files ? h("ul", {class: "lg-list"}, files) : null, later));
  // room over and under the columns for a line that skips one
  const skips = edges.some((e) => col.get(e.to) - col.get(e.from) > 1);
  const grid = h("div", {class: skips ? "lg-cols has-skips" : "lg-cols"}, svg("svg", {class: "lg-edges", "aria-hidden": "true", focusable: "false"}),
    h("div", {class: "lg-tags", "aria-hidden": "true"}), upCols, selfCol, downCols);
  // The page keeps the choice until a reload
  const g = h("div", {class: "lg-graph", role: "group", "aria-label": "Lineage graph: the runs before and after this run"});
  const det = h("button", {type: "button", class: "quiet lg-details"});
  const setDet = (on) => {
    g.classList.toggle("has-details", on);
    det.textContent = on ? "Hide IDs and times" : "Show IDs and times";
    if (on) LINEAGE_OPEN.add(`${key}|details`); else LINEAGE_OPEN.delete(`${key}|details`);
  };
  det.addEventListener("click", () => { setDet(!g.classList.contains("has-details")); fitIds(g); lgDraw(g); });
  setDet(LINEAGE_OPEN.has(`${key}|details`));
  // append() writes a null as the text "null"
  if (l.up.length || l.down.length) g.append(h("div", {class: "lg-tools"}, det));
  g.append(lgScroll(grid));
  g.lgNodes = nodes;
  g.lgEdges = edges;
  if (LG_RO) LG_RO.observe(grid);
  return g;
}

// The graph of a run's Lineage and the container images that it ran
function lineageParts(l, key, o) {
  const images = lfGroup("Images", `${key}|images`, l.images || [], (c) => h("li", {class: "lf-item"}, fitName(mask(c.ref))));
  if (!l.up.length && !l.down.length && !(l.sources || []).length && !images) return [];
  return keep([lineageGraph(l, key, o), images]);
}
// On a narrow panel the version moves into the location's title
function ioTable(doc) {
  const d = isObj(doc) && !doc._unreadable ? doc : {};
  const io = [...objs(d.inputs).map((e) => ["Input", e]), ...objs(d.outputs).map((e) => ["Output", e])].filter(([, e]) => e.uri);
  // No table of the run folder alone: the detail panel has its S3 URI
  if (!io.length || io.every(([, e]) => e.name === "run_prefix")) return null;
  const el = table([{t: "Side", shrink: true}, {t: "Name", cls: "io-name"}, {t: "Location", grow: true},
    {t: "Version", shrink: true, cls: "narrow-hide"}], io.map(([side, e]) => {
    const v = ioVersion(e);
    const loc = fitName(mask(e.uri));
    if (v) loc.firstElementChild.title = mask(`${e.uri}, ${v[1] || v[0]}`);
    return [side, e.name === "run_prefix" ? "run folder" : e.name ? nameEl(mask(ioName(e))) : dash(), loc,
      !v ? dash() : String(v[0]).length > 32 ? fitName(mask(v[0])) : h("span", {title: v[1] ? mask(v[1]) : null, text: mask(v[0])})];
  }));
  const [tools, t] = filterable(el, io.length, "Filter inputs and outputs");
  const box = h("details", {class: "disclosure lf-io", "data-key": "io"},
    h("summary", {}, h("span", {class: "record-title", text: "Locations and versions"}), h("span", {class: "count", text: String(io.length)})),
    tools ? h("div", {class: "params-tools"}, tools) : null, t);
  box.addEventListener("toggle", () => { if (box.open) fitIds(box); });   // measured while closed: width 0
  return box;
}
// onLineage(l): called with the read's answer (the block's Used by)
function lineageSection(b, dir, id, r, onLineage) {
  const key = `${b}|${dir}|${id}`;
  const running = stateOf(r.info.status) === "running";
  // No run.json (a search), no lineage
  if (r.info.record && !r.info.has_run_json && !r.run_json) return null;
  // watchFit fits a chain drawn off the page when it shows, and again when its width changes
  const box = watchFit(h("div", {class: "lineage-flow"}));
  let shown = null;
  // An empty lineage without Locations and versions hides the part
  const draw = (l) => {
    const text = JSON.stringify(l);
    if (text === shown) return;
    shown = text;
    const kids = lineageParts(l, key, {running, files: (r.files || []).length, filesMore: !!r.files_truncated});
    // a graph that never drew gets no resize note when it leaves: stop watching it here
    if (LG_RO) for (const grid of box.querySelectorAll(".lg-cols")) LG_RO.unobserve(grid);
    box.replaceChildren(...kids);
    if (sec) sec.hidden = !kids.length && !sec.querySelector(".lf-io");
    if (box.isConnected) { fitIds(box); nameTables(box); }   // else markScrollers in route() measures it
    if (onLineage) onLineage(l);
  };
  let sec = null;
  const last = LINEAGE_LAST.get(key);
  if (last) draw(last); else box.append(loading("Reading the lineage…"));
  api("/api/lineage", {b, dir, id}).then((l) => {
    LINEAGE_LAST.delete(key);
    LINEAGE_LAST.set(key, l);
    if (LINEAGE_LAST.size > 20) LINEAGE_LAST.delete(LINEAGE_LAST.keys().next().value);
    draw(l);
  }).catch((e) => { if (!shown) box.replaceChildren(errorBox(e, "Could not read the lineage.")); });
  sec = h("details", {class: "disclosure record run-lineage", id: "run-lineage", "data-key": "run-lineage",
    ontoggle: (ev) => {
      if (!ev.target.open) return;
      fitIds(box);
      nameTables(box);
      for (const g of box.querySelectorAll(".lg-graph")) lgDraw(g);
    }},
  h("summary", {title: "The runs before and after it, and the versions of what it read and wrote"},
    h("span", {class: "record-title", text: "Lineage"})),
  h("p", {class: "note", text: `From the run records and the copy steps between runs (${cli("data ncore-export")}, the export's plugin ` +
    "copy): up to three steps each way and 12 runs per step, newest first. A line joins a run to the run that read from " +
    "it, named by what that run read. Every run opens its page. Locations and versions lists every input and output of " +
    "the run record with the version it was pinned to."}), box, ioTable(r.run_json));
  if (shown !== null) sec.hidden = !box.children.length && !sec.querySelector(".lf-io");
  return sec;
}
// The station's step of the folder, else the folder in words
function usedStep(b, dir) {
  const s = stepOfDir(b, dir);
  const subs = (s && s.substeps) || [];
  const sub = subs.find((x) => x.id === dir) || subs.find((x) => x.dir && x.dir[1] === dir);
  return (sub && sub.step) || stageWord(dir);
}
// An AlpaGym run's Used by: the first level after it in Lineage
function usedBy(slot, l) {
  const lv = (l.down || [])[0];
  const runs = (lv && lv.runs) || [];
  if (!slot) return;
  const total = Math.max((lv && lv.total) || 0, runs.length);
  slot.replaceChildren(...(runs.length ? [h("div", {class: "io-row"}, h("dt", {text: "Used by"}), h("dd", {},
    runs.slice(0, 3).map((x) => h("span", {class: "io-run"}, h("span", {class: "io-step", text: `${mask(usedStep(x.b || "gpu", x.dir))} · `}),
      idLink(runHref(x.b || "gpu", x.dir, x.run_id), x.run_id))),
    total > 3 ? h("span", {class: "io-sub", text: `and ${plural(total - 3, "more run")} in Lineage`}) : null))]
    : [h("div", {class: "io-row"}, h("dt", {text: "Used by"}), h("dd", {}, none("No run has read it yet")))]));
  slot.hidden = false;
}

// Cancel an allocated run (--operate): the plan runs first. The server refuses a run that is not allocated
function cancelAction(dir, id, cmd, unstarted) {
  const msg = h("div", {class: "msg", "aria-live": "polite", tabindex: -1});
  const endError = (x, title) => {
    const err = ((x && x.lines) || []).filter((l) => l.startsWith("ERROR: ")).pop();
    msg.replaceChildren(errorBlock(title, err ? err.slice("ERROR: ".length) : `Exit ${x ? x.exit_code : "unknown"}`));
  };
  async function cancelNow(btn) {
    msg.replaceChildren();
    btn.disabled = true;
    try {
      const d = await post("/api/runs/cancel", {dir, id, dry_run: true});
      msg.replaceChildren(status("running", "Plan running"));
      const x = await launchEnd(d.launch.id);
      if (!x || x.exit_code !== 0) { endError(x, "The plan failed. Nothing was changed."); return; }
      msg.replaceChildren(status("ok", "Plan passed."));
      if (!(await confirmDialog("Cancel this allocated run?", [["Runs", code(cmd)],
        ["Plan", x.lines.filter((l) => l.trim()).map((l) => h("div", {class: "mono", text: mask(l)}))],
        ["Writes", "Its status record, allocated to cancelled, with your credentials. If the plan names a stage " +
          "execution, it stops that execution first (its instance has not claimed the run yet)."],
        unstarted ? null : ["Note", "Its pipeline or launch may still start it: that start then stops at its claim."]].filter(Boolean),
      "Cancel run", "danger"))) { msg.replaceChildren(); return; }
      const s = await post("/api/runs/cancel", {dir, id, dry_run: false});
      msg.replaceChildren(status("running", "Cancelling"));
      const y = await launchEnd(s.launch.id);
      if (!y || y.exit_code !== 0) { endError(y, "The cancel stopped. Its reason is below."); return; }
      msg.replaceChildren(status("ok", "Cancelled."));
      again(500);
    } catch (e) {
      msg.replaceChildren(errorBlock("Could not cancel this run.", e.message || String(e)));
    } finally { btn.disabled = false; }
  }
  const btn = h("button", {type: "button", class: unstarted ? "danger" : "", "aria-label": `Cancel run ${id}`}, "Cancel run");
  btn.onclick = () => cancelNow(btn);
  return [h("div", {class: "actions"}, btn), msg, cmd ? [h("p", {class: "cmd-say", text: "The same from a terminal:"}),
    copyCmd(cmd)] : null];
}

function runNotes(r, dir) {
  const i = r.info, out = [];
  if (i.status === "ALLOCATED") {
    const cancel = (r.stop_cmds || {}).cancel;
    out.push(h("div", {class: "cmds", id: "run-allocated"},
      note(i.unstarted ? "warn" : "info", `Allocated: no compute has started this run, so it is not running and bills nothing. ${
        sentence(maskErr(i.waiting || "Waiting to start"))} `, infoButton("About Allocated", allocatedAbout)),
      CONFIG.operate ? cancelAction(dir, i.run_id, cancel, i.unstarted)
        : i.unstarted && cancel ? nextCmd("It will not start. Close its record as cancelled.", cancel) : null));
  }
  if (r.execution_error) out.push(note("warn", `Step Functions: ${mask(r.execution_error)}`));
  return out;
}

// runWhy: why a run failed. phase: a phase name that is not a reason (the run stopped at it). log: the log that the
// reason names
const FAIL_STATES = ["failed", "caution"];
// no_fault: the result is a caution of the job at work, not a failure
const failRun = (r) => FAIL_STATES.includes(stateOf(r.info.status)) && !(r.results && r.results.no_fault);
const PHASE_NAME = /^[^:=()]{1,48}$/;
function runWhy(r) {
  const i = r.info, res = r.results;
  const ex = r.execution && r.execution.error ? `${r.execution.error}: ${r.execution.cause || ""}`.replace(/:\s*$/, "") : "";
  const raw = maskErr(i.failure_phase || ex || "");
  const phase = i.failure_phase && !i.failure_reason && PHASE_NAME.test(i.failure_phase) && i.failure_phase.split(/\s+/).length <= 6
    ? maskErr(i.failure_phase) : "";
  // At a phase name, the words come from the execution's error
  const p = plainWhy(phase ? maskErr(ex) : raw);
  const fromRes = res && BAD.includes(res.status.kind) ? failedChecks(res) || (res.headline ? maskErr(res.headline) : "") : "";
  // The named log's last error line (reason_log), in place of an exit code
  const fromLog = i.reason_log && i.reason_log.line ? maskErr(i.reason_log.line) : "";
  return {raw, phase, log: p.log || (i.reason_log && i.reason_log.log) || "", say: fromRes || fromLog || p.say};
}
// Its name and note, without a leading code (timeline:<camera>)
function firstFailedRow(res) {
  for (const x of (res && res.blocks) || []) {
    if (x.place === "next" || !x.status || !["failed", "negative"].includes(x.status.kind)) continue;
    const it = (x.items || []).find((y) => y.status && ["failed", "negative"].includes(y.status.kind) && y.note);
    if (it) return `${mask(it.name)}: ${maskErr(String(it.note).replace(/^[a-z_]+:\S+\s+/, ""))}`;
  }
  return "";
}
const failVerb = (i) => ({FAILED: "failed", TIMED_OUT: "timed out", NO_RUN_JSON: "ended without its run record", LOST: "is lost",
  NO_RESULT: `ended without ${i.record || "its result file"}`})[i.status] || statusPill(i.status).textContent.toLowerCase();
// Where the why is. Results are under the failure block, so no step points at them
function failEvidence(b, r, why, logObj) {
  const blocks = (r.results && r.results.blocks) || [];
  const at = (kind) => blocks.findIndex((x) => x.place !== "next" && x.status && x.status.kind === kind);
  const n = [at("failed"), at("negative"), at("caution")].find((k) => k >= 0) ?? -1;
  if (n >= 0) return {results: blocks[n].status.kind === "failed"};
  // A failed result that lists its errors holds the why: the runner's log may hold only its start line
  const res = r.results;
  if (res && res.status && res.status.kind === "failed" && (res.items || []).length && (res.columns || []).length === 1) {
    return {results: true};
  }
  const named = why.log ? r.files.find((o) => o.key.endsWith(`/${why.log}`)) : null;
  const lg = named || logObj;
  if (lg) {
    const name = lg.key.split("/").pop();
    return {say: named ? "Read why in the log that the reason names:" : "Read why in its log:",
      el: viewButton(b, lg.key, "text", {label: name, cls: "quiet ov-rig", aria: `Read ${name}`})};
  }
  const st = r.execution ? [...r.execution.states].reverse().find((x) => x.error && x.error.job_id) : null;
  return st ? {say: "Read why in the log of its Batch job:", el: monoLink(`#/job/${enc(st.error.job_id)}`, st.error.job_id)} : null;
}
// What went wrong leads a run that failed, timed out, was lost or ended without its record; a run whose result alone
// failed has none. Its lines are plans and reads (no --yes). Returns [section, lines], which Commands leaves out
const FAIL_BLOCK = {title: "What went wrong", id: "run-fail", cls: "run-fail"};
function runFailure(b, dir, id, r, logObj, finished, took, s) {
  const i = r.info;
  if (!failRun(r)) return [null, []];
  const why = runWhy(r), rl = r.relaunch || {}, cancel = (r.stop_cmds || {}).cancel;
  const shown = [];
  const cmds = (...xs) => { const ls = xs.filter(Boolean); shown.push(...ls); return ls; };
  const follow = {say: "Follow the new run: the launch prints its run ID.", cmds: cmds(cli(`runs show ${dir}/<run-id>`))};
  if (i.status === "LOST") {
    const was = i.record_was ? `its record still says ${maskErr(i.record_was)}, ` : "its record is not final, ";
    const dl = i.deadline ? h("span", {title: when(i.deadline), text: `passed ${ago(i.deadline)}`}) : "passed";
    const lead = h("p", {class: "fix-lead"}, `Lost: ${was}its deadline `, dl, " and it wrote no run.json, so its compute is gone.");
    // No run.json, so no line runs it again with its parameters
    const steps = [cancel ? {say: "Close its record as cancelled.", cmds: cmds(cancel)} : null];
    return [fixSection(FAIL_BLOCK, lead, steps, null), shown];
  }
  const at = [why.phase ? `at ${why.phase}` : null, i.attempt > 1 ? `attempt ${i.attempt}` : null].filter(Boolean).join(", ");
  // Only with a phase or an attempt: the head's lamp, Finished and Duration say the rest
  const lead = at ? h("p", {class: "fix-lead"}, `${cap(failVerb(i))} `, finished ? [whenEl(finished), ` (${ago(finished)})`] : null,
    took ? ` after ${took}` : "", `, ${at}.`) : null;
  const row = firstFailedRow(r.results);
  const said = why.say ? `${cap(why.say)}.` : i.status === "NO_RUN_JSON" ? "The instance ended before the runner wrote its run record (run.json): the " +
    "run failed before its first record, or it was stopped." : i.status === "NO_RESULT" ? `The runner ended without writing ${
    i.record || "its result file"}: a step failed, the billing guard stopped it, or it was stopped.` : "";
  const ev = failEvidence(b, r, why, logObj);
  // A Results block says the reason: no repeat here
  const inResults = !!ev && !!ev.results;
  const silent = !said && !row && !ev && (r.files || []).some((o) => o.key.endsWith("/run.json"))
    ? "It recorded no reason and wrote no log: its record is under Files." : "";
  const words = !inResults && (said || row || silent)
    ? h("p", {class: "fix-why"}, said || silent, said && row ? " " : "", row ? `${row}.` : "") : null;
  // "Fix what it names" only when the block names something; "Fix the cause" when Results name it
  const fix = (t) => (inResults ? t.replace(/^Fix what it names, then /, "Fix the cause, then ")
    : said || row || (ev && ev.say) ? t : cap(t.replace(/^Fix what it names, then /, "")));
  // The flags that the reason or a failed block's warning names: the same values would fail again
  const warned = ((r.results && r.results.blocks) || []).filter((x) => x.status && ["failed", "negative"].includes(x.status.kind))
    .flatMap((x) => x.warnings || []).join(" ");
  const named = [...new Set([...`${said} ${warned}`.matchAll(/(?<![\w-])--[a-z][a-z0-9-]+/g)].map((m) => m[0]))];
  // A value that Launch does not fill is named under the line (relaunchNotes), never left out silently
  const bare = !Object.keys(rl.params || {}).length && !(rl.named || []).length;
  // Recorded values that fill no launch key: Launch cannot take them over
  const keptN = i.params && typeof i.params === "object" && !Array.isArray(i.params) ? Object.keys(i.params).length : 0;
  const edit = launchLike(r.relaunch, [b, dir, id]);
  const quiet = (a) => (a.classList.remove("btn"), a.classList.add("quiet-link"), a);
  const editEl = edit && edit[0] ? quiet(edit[0]) : null;
  const cont = edit && edit[1] ? (Array.isArray(edit[1]) ? edit[1] : quiet(edit[1])) : null;
  const launchEls = editEl && cont ? [editEl, " · ", cont] : editEl;
  // A run that Launch cannot fill (an Alpamayo bench) still has its step's lines. A folder of several steps needs the
  // run's stage
  const subs = (s && s.substeps) || [];
  const atDir = subs.filter((x) => x.dir && x.dir[0] === b && x.dir[1] === dir);
  const sub = subs.find((x) => x.id === r.run_stage) || (atDir.length === 1 ? atDir[0] : null);
  // The record fills the step's placeholders: alpasim-batch's batch_file
  const bf = i.params && typeof i.params.batch_file === "string" ? i.params.batch_file : "";
  // and an Alpamayo bench's <tag> (the launcher checks the same words)
  const p_ = isObj(i.params) ? i.params : {};
  const aa = [p_.ALPAMAYO_ARGS, p_.alpamayo_args, p_.bench_args].find((v) => typeof v === "string" && /^[A-Za-z0-9_.-]+( [A-Za-z0-9_.-]+){0,3}$/.test(v));
  const own = sub && sub.cmd ? String(sub.cmd).split("\n").map((x) => (bf ? x.replace("<library>.yaml", bf) : x))
    .map((x) => (aa ? x.replace("'<tag>'", `'${aa}'`) : x)) : [];
  const tagOpen = own.some((x) => x.includes("'<tag>'"));
  // results.rerun names the change that runs it again: that plan, not the same launch
  const rr = r.results && r.results.rerun;
  const again = r.no_relaunch ? {say: sentence(r.no_relaunch)}
    : r.rerun ? {say: fix("Fix what it names, then convert the same window again."), cmds: cmds(r.rerun.cmd)}
    : rr ? {say: sentence(rr.say), cmds: cmds(rr.cmd)}
    : rl.resume_cmd ? {say: [fix("Fix what it names, then continue from its saved state (the finished work stays), or run it again from the start."),
      " ", relaunchAbout()], cmds: cmds(rl.resume_cmd, rl.cmd), el: launchEls, notes: relaunchNotes(rl, true)}
      : rl.cmd ? {say: [named.length ? `Change ${orList(named.join(", "))} as it says, then run it again: the line below has ` +
        "this run's values, so edit them first." : fix(`Fix what it names, then ${againSay(rl)}.`), " ", relaunchAbout()],
        cmds: cmds(rl.cmd), el: launchEls, notes: relaunchNotes(rl)}
        : editEl ? {say: fix(bare ? (keptN ? "Fix what it names, then launch it again. Its launch keys were not recorded, so " +
          `Launch opens with the stage defaults: set its values from Parameters (${plural(keptN, "recorded value")}) first:`
          : "Fix what it names, then launch it again. It recorded no parameters, so Launch opens with the " +
          "stage defaults: set its scene, input and other values as in the original run first:")
          : rl.cmd_refused ? "Fix what it names, then launch it again. Its recorded values do not pass the launch checks, so " +
            "there is no CLI command; Launch shows why:" : "Fix what it names, then launch it again:"), el: launchEls}
          : own.length ? {say: fix((own.length > 1 ? "Fix what it names, then launch it again with the line of its version"
            : "Fix what it names, then launch it again") + (tagOpen ? ". The run did not record its --alpamayo-args: put its tag " +
              "and options in place of <tag>:" : ":")), cmds: cmds(...own)}
            : s ? {say: fix("Fix what it names, then launch it again from its stage:"), el: link(`#/step/${s.id}`, s.title)} : null;
  const steps = [ev && ev.say ? {say: ev.say, el: ev.el} : null, again, again && (again.cmds || []).length ? follow : null];
  // The recorded reason, only when it adds to the words above and the Results' errors
  const flat = (t) => String(t || "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
  const listed = ((r.results && r.results.items) || []).map((x) => flat(x.name));
  const rec = why.raw && !flat(said).includes(flat(why.raw)) && !listed.includes(flat(why.raw))
    ? ["Recorded reason: ", code(why.raw), "."] : null;
  return [fixSection(FAIL_BLOCK, [lead, words], steps, rec), shown];
}

// What each retrying state waits for: the launch errors that the state machine tries again (WAIT_ERRORS of
// pipeline_cli/lib/follow.py)
const WAIT_SAY = {TooManyRunners: "Waiting for a GPU runner slot", GpuCapacityExhausted: "Waiting for GPU capacity"};
function retryWaits(x, lit) {
  return [...(lit || [])].filter(([, v]) => v === "retrying").map(([k]) => {
    const e = (((x && x.states) || []).findLast((s) => s.state === k) || {}).error;
    if (!e) return "";
    // The page names the stage already (cosmos3: no capacity for …)
    const why = maskErr(e.cause || "").replace(/^[\w-]+: (?=no capacity)/, "");
    const say = WAIT_SAY[e.error] || `The last ${k} attempt failed with ${maskErr(e.error || "an error")}`;
    return `${say}${why ? `: ${why}` : ""}. The state machine tries again by itself.`;
  }).filter(Boolean);
}

// A run past its deadline whose compute still runs (past_deadline) is not Lost. Returns [section, its lines]
function runProgress(dir, r, lit, def, logObj, started) {
  const i = r.info;
  const ls = [];
  const line = (...kids) => ls.push(h("p", {class: "prog-line"}, ...kids));
  const ran = started ? dur((Date.now() - Date.parse(started)) / 1000) : "";
  const limit = i.limit_min ? limitText(i.limit_min) : "";
  if (i.past_deadline) {
    const dl = i.deadline ? h("span", {title: when(i.deadline), text: `passed ${ago(i.deadline)}`}) : "passed";
    line(status("caution", "Past its deadline"), `${ran ? ` after ${ran}` : ""}: its record's deadline `, dl, `, and its ${
      r.execution ? "execution" : "instance"} still runs. Check it in the console: it may be stuck, and it bills until it `,
    h("span", {class: "nowrap"}, "stops. ", infoButton("About the time limit", limitAbout)));
  } else if (i.overdue) {
    line(status("caution", `Past its ${limit} limit`), ` after ${ran}: it may be stuck, and it bills until it `,
      h("span", {class: "nowrap"}, "stops. ", infoButton("About the time limit", limitAbout)));
  } else if (ran) line(`Running for ${ran}${limit ? ` of its ${limit} limit` : ""}.`);
  const now = [...(lit || new Map())].filter(([, v]) => v === "running" || v === "retrying")
    .map(([k, v]) => (v === "retrying" ? `${k}, retrying` : k));
  const all = def && def.States ? countStates(def) : 0;
  const k = r.execution ? new Set(r.execution.states.map((x) => x.state)).size : 0;
  if (now.length) line("Now: ", code(now.join("; ")), all ? ` (${k} of ${all} states)` : "", ".");
  const waits = retryWaits(r.execution, lit);
  for (const w of waits) line(h("span", {class: "clamp-2", title: w, text: w}));
  // A state that failed while the execution still runs
  const bad = r.execution && !waits.length ? r.execution.states.findLast((x) => x.error && (lit || new Map()).get(x.state) !== "retrying") : null;
  if (bad) {
    const raw = [bad.error.error, bad.error.cause].filter(Boolean).join(": ");
    const p = plainWhy(raw).say;
    const why = p && p !== bad.error.error ? p : maskErr(raw || "an error");
    // words that already say to stop it need no second stop line
    line(status("caution", `${bad.state} failed`), ": ", h("span", {class: "clamp-2", title: why, text: `${why}.`}),
      /\bstop\b/i.test(why) ? null : " The execution still runs: if it does not end, stop it below.");
  }
  const phase = r.phase_now ? mask(r.phase_now) : "";
  const logAge = logObj ? `its log was uploaded ${ago(logObj.modified)}${r.log_by_phase ? ", at its last phase" : ""}`
    : r.log_by_phase ? `no ${r.log_key.split("/").pop()} yet: the runner uploads it at each phase and when the run ends`
      : i.dir === "dataset-import" ? "its Batch job's log is in CloudWatch" : "no log yet";
  line(phase ? ["Phase: ", h("span", {class: "clamp-2", title: phase, text: phase}), `; ${logAge}.`] : `${cap(logAge)}.`);
  // a wait line says it already
  if (i.starting && !waits.length) line(`Waiting for its instance: the runner writes ${r.prefix} when it boots.`);
  if (i.relaunched_as) {
    line(`Attempt ${i.attempt || 2} on `, code(i.relaunched_as), `, after the first instance was lost (${maskErr(i.relaunch_reason || "lost")}). ` +
      "run.json is still the previous attempt's until this one exits.");
  }
  const cancel = (r.stop_cmds || {}).cancel;
  const sfn = r.execution && r.execution.console, ec2 = r.console.ec2_relaunch || r.console.ec2;
  const href = sfn || ec2;
  const stop = cancel ? nextCmd(`Stop it: runs cancel stops its ${sfn ? "execution" : "compute"} and closes its record.`, cancel)
    : href ? h("p", {class: "cmd-say"}, "Stop it in ", h("a", {href, target: "_blank", rel: "noopener noreferrer"},
      sfn ? "the Step Functions console" : "the EC2 console", extMark()), ".") : null;
  return [section("Progress", {id: "run-progress", cls: "run-progress"}, ls, stop), cancel ? [cancel] : []];
}

// A search embed's progress.json (containers/search/embed_progress.py, Reader.embed_progress): a bar of the new
// clips done, and the server's words (the rate and estimated end while it runs, the clips left after a stop)
function embedProgress(p) {
  if (!isObj(p) || !p.total) return null;
  const pct = Math.floor((100 * p.done) / p.total);
  return section("Embed progress", {id: "run-embed", cls: "run-embed"},
    h("p", {class: "prog-line"}, h("progress", {class: "embed-bar", max: p.total, value: p.done,
      "aria-label": `${p.done} of ${p.total} new clips`}), ` ${pct}%`),
    h("p", {class: "prog-line", text: `${cap(mask(p.say))}.`}));
}

// A launch's output (/api/launches) in the read-only viewer
async function launchOutput(l) {
  try {
    const x = (await api("/api/launches")).launches.find((y) => y.id === l.id);
    if (x) showOutput(x.label, x.lines.join("\n"), x.lines.length, x.exit_code === null);
  } catch (e) { /* the launch list cannot be read: open nothing (Refresh reloads it) */ }
}
// nohit: a search without hits; its note's fix is the primary when it has one
function searchAgain(res, nohit) {
  const ex = ((res && res.files) || []).find((f) => f.b === "lake" && f.kind === "video");
  const s = res && res.search, st = CONFIG.operate && s && (s.conditions || []).length ? stationOf(s, {fresh: true}) : null;
  const lead = !!nohit && !nohit.fix;
  return [ex ? link(`#/step/search/${enc(ex.key)}`, "Search again", lead && !st ? "btn primary" : "btn")
    : link("#/step/search", "New search", lead && !st ? "btn primary" : "btn"),
  st ? h("button", {type: "button", class: lead ? "primary" : null, onclick: () => searchWith(st, condsSaid(s))},
    "Search with these conditions") : null];
}
// The AWS console links of a page head: two or more are one button with a popover, so that the head does not fill up
function consoleLinks(xs) {
  xs = xs.filter(Boolean);
  if (xs.length < 2) return xs[0] || null;
  const btn = h("button", {type: "button", class: "quiet", "aria-haspopup": "true"}, "Console", extMark()[0]);
  const pop = popover("Consoles", h("p", {class: "pop-title", text: "Each opens in the AWS console, in a new tab"}),
    h("ul", {class: "pop-links"}, xs.map((a) => h("li", {}, a))));
  wirePopover(btn, pop);
  return [btn, pop];
}
// The same slots in the same order on every run page; a missing slot closes up. The primary is the next step: a
// failed run's log, else Open report. nohit: a search without hits: its log is quiet, a search is the primary (searchAgain)
function runActions(b, dir, id, r, video, nohit) {
  const i = r.info;
  const st = stateOf(i.status);
  const running = st === "running";
  const logObj = r.files.find((o) => o.key === r.log_key);
  const logName = r.log_key.split("/").pop();
  const failedRun = failRun(r);
  const off = !logObj;
  let log;
  if (!logObj && r.launch) {
    log = h("button", {type: "button", title: "The output of this session's launch, until the runner's log " +
      "reaches the run's folder", onclick: () => launchOutput(r.launch)}, "Launch output");
  } else if (logObj) {
    // A running run's log reloads in the viewer: the runner uploads it again
    log = h("button", {type: "button", class: failedRun && !nohit ? "primary" : running ? null : "quiet",
      onclick: () => openViewer(b, logObj.key, "text", true, undefined, {live: running, byPhase: !!r.log_by_phase})}, "Open log");
  } else {
    // No log: a quiet line says why, not a button that cannot be pressed
    const noFile = dir === "alpasim-batch" || dir.startsWith("flywheel-");
    const verdictRun = dir === "improve", imported = dir === "dataset-import";
    const alt = r.files.filter((o) => o.kind === "text" && /\.log$/i.test(o.key) && o.key !== r.log_key);
    const why = verdictRun ? "It writes no log file: the Verdict step of the improve loop's execution compared the two " +
      "AlpaSim runs and wrote verdict.json and run.json"
      : imported ? "It writes no log file: its Batch job's log is in CloudWatch"
      : noFile ? (r.execution ? "It writes no log file: its execution's steps have its output"
        : "It writes no log file: the command printed its output in your terminal")
        : r.log_by_phase && running ? `No ${logName} yet: the runner uploads it at each phase and when the run ends`
          : `No ${logName} under ${r.prefix}${running || st === "unknown" ? " yet" : ""}`;
    // short in sight; the file and the folder in the title
    const say = verdictRun ? "No log file: the loop's Verdict step writes none"
      : imported ? "No log file: its Batch job's log is in CloudWatch"
      : noFile ? (r.execution ? "No log file: its execution has the output" : "Its output stayed in your terminal")
      : r.log_by_phase && running ? "No log yet: the runner uploads it at each phase"
        : running || st === "unknown" ? "No log yet: it is not in the run's folder"
          : alt.length ? `No ${logName}; ${alt.length > 1 ? plural(alt.length, "other log") + " are" : leafOf(alt[0].key) + " is"} under Other logs`
            : "No log: the runner did not upload one";
    // A record that a terminal command wrote never has a log: no line for it
    log = noFile && !r.execution ? null : h("span", {class: "log-why", title: why}, say);
  }
  const rel = video && video.key.startsWith(r.prefix) ? video.key.slice(r.prefix.length) : video ? video.key : "";
  // The Output section's player when the page has one, else the viewer
  const playBtn = video ? h("button", {type: "button", class: "quiet", "aria-label": `Play output ${rel}`,
    onclick: () => {
      // not a hit card's preview
      const fig = document.querySelector("#run-output figure.main-video");
      const play = fig && fig.querySelector(".cam-play");
      if (!play || !playCams(fig)) { openViewer(video.b, video.key, "video"); return; }
      fig.scrollIntoView({block: "center"});
      play.focus({preventScroll: true});
    }}, "Play output") : null;
  // report.html opens as View page in Files does: no scripts, no-store
  const report = r.report ? h("button", {type: "button", class: off && failedRun ? "primary" : "quiet",
    title: "Opens report.html in a sandboxed frame without scripts", onclick: () => openViewer(b, r.report, "html")}, "Open report") : null;
  // A running billed run gets no relaunch, only its console, where the operator can stop it
  const ec2 = r.console.ec2_relaunch || r.console.ec2;
  const consoleBtn = (href, text) => h("a", {href, class: "btn", target: "_blank", rel: "noopener noreferrer",
    title: "Opens the AWS console in a new tab"}, text, extMark());
  // Copy CLI command is here on every ended run; a failed run's relaunch is in What went wrong
  const slot = running ? (r.execution && r.execution.console ? consoleBtn(r.execution.console, "Open in Step Functions console")
    : ec2 ? consoleBtn(ec2, "Open in EC2 console") : null)
    : r.relaunch ? [failedRun ? null : launchLike(r.relaunch, [b, dir, id]),
      // What went wrong has the # lines only where it shows the line (not a lost run)
      relaunchCopy(r.relaunch, failedRun && r.info.status !== "LOST" && !r.no_relaunch && !r.rerun ? FAIL_BLOCK.id : "page-cmds")]
      : r.no_relaunch_say && !failedRun ? h("span", {class: "log-why", title: sentence(r.no_relaunch)}, r.no_relaunch_say)
        : b === "lake" && dir === "search-query" ? searchAgain(r.results, nohit) : null;
  const slotEc2 = running && !(r.execution && r.execution.console) && ec2 ? ec2 : null;
  const others = r.files.filter((o) => o.kind === "text" && /\.log$/i.test(o.key) && o.key !== r.log_key);
  // Built on each call: the run facts show in 2 places
  const otherLogs = () => {
    if (!others.length) return null;
    const prefix = r.prefix;
    const btn = h("button", {type: "button", class: "quiet", "aria-haspopup": "true"}, `Other logs (${others.length})`);
    const pop = popover("Other logs", h("p", {class: "pop-title", text: "Other logs in this run's folder"}),
      h("ul", {class: "pop-logs"}, others.map((o) => {
        const name = o.key.startsWith(prefix) ? o.key.slice(prefix.length) : o.key;
        // Focus the button first, so that the focus does not return into a hidden popover
        return h("li", {}, h("code", {text: name}), h("button", {type: "button", class: "small quiet", "aria-label": `Read ${name}`,
          onclick: () => { closePopovers(); btn.focus({preventScroll: true}); openViewer(b, o.key, "text", undefined, o.size); }}, "Read"));
      })));
    wirePopover(btn, pop);
    return [btn, pop];
  };
  // The server builds the tracker link only from --tracker-url and the run folder's name
  const consoles = () => consoleLinks([
    r.console.ec2 && slotEc2 !== r.console.ec2 ? ext(r.console.ec2, "EC2 console") : null,
    r.console.ec2_relaunch && slotEc2 !== r.console.ec2_relaunch ? ext(r.console.ec2_relaunch, "EC2 console, relaunch",
      "Opens the relaunched instance in the AWS console in a new tab") : null]);
  const links = [otherLogs(), consoles(),
    r.tracker ? ext(r.tracker, "Open in tracker", "Opens this run in the tracker set by --tracker-url, in a new tab") : null];
  // A no-log line goes after the buttons
  return {actions: logObj || r.launch ? [log, playBtn, report, slot] : [playBtn, report, slot, log], links, logObj, consoles, otherLogs};
}

// Outcome: an OK result whose blocks need a look is (i) with their count: nothing broke. A caution kind needs a
// look too, (i) (lookKind). An OK result with warnings (such as the licence of the CATK weights) is a caution (△), with
// its headline or warning count: a caveat never hides behind a bare GO. A verdict whose headline starts with that
// verdict shows the headline in its own lamp
function outcomeLamp(res) {
  const n = (res.attention || []).length, w = (res.warnings || []).length;
  const own = res.status.kind === "ok" && !!res.headline && !w;
  const verdict = !!res.verdict && !!res.headline && String(res.headline).startsWith(String(res.status.word));
  return res.status.kind === "ok" && n && !own ? status("info", `${n} ${n === 1 ? "check needs" : "checks need"} a look`, {lg: true})
    : res.status.kind === "ok" && (w || res.headline) ? status("caution", res.headline ? maskErr(res.headline)
      : `${mask(res.status.word)}, ${plural(w, "warning")}`, {lg: true})
      : status(lookKind(res.status.kind), verdict ? maskErr(res.headline) : mask(res.status.word), {lg: true});
}
// The context line of the head (runContext): what the result says that its lamp does not. seen.block: the block
// that the line jumps to, so that Results gives it no second jump
const BAD = ["failed", "negative", "caution"];
// gates.json baseline.verdict: a NO-GO completed and said no (⊘)
const VS_LAMP = {GO: ["ok", "GO"], "NO-GO": ["negative", "NO-GO"], INCONCLUSIVE: ["caution", "Inconclusive"]};
// The title of a failed run's Run lamp
function failTitle(r) {
  const i = r.info, w = runWhy(r);
  if (i.status === "LOST") return "The run is lost: its compute is gone, and its record is not closed.";
  return w.say ? sentence(cap(w.say)) : w.phase ? `${cap(failVerb(i))} at ${w.phase}.` : w.log ? `Its ${w.log} says why.` : w.raw || "";
}
function runContext(r, finished, seen) {
  const i = r.info, res = r.results, st = stateOf(i.status);
  const jump = (text, to, title) => h("button", {type: "button", class: "quiet context-jump", title: title || text, onclick: () => jumpTo(to)},
    h("span", {class: "clamp-2", text}));
  if (st === "running" || i.starting) return null;
  // What went wrong and failTitle say it
  if (failRun(r)) return null;
  if (st === "stopped") {
    const ex = r.execution && r.execution.error ? `${r.execution.error}` : "";
    const why = maskErr(i.failure_phase || ex);
    const how = !why ? "" : isCmd(why) ? ` with ${why}` : `: ${plainWhy(why).say || why}`;
    return `${statusPill(i.status).textContent}${how}${finished ? `, ${ago(finished)}` : ""}.`;
  }
  if (!res) return null;
  const blocks = res.blocks || [];
  const at = (kind) => blocks.findIndex((x) => x.status && x.status.kind === kind);
  const bad = [at("failed"), at("negative"), at("caution")].find((k) => k >= 0) ?? -1;
  const block = bad >= 0 ? `run-block-${bad}` : null;
  const attn = res.attention || [];
  const first = attn.find((a) => a.kind === "failed") || attn.find((a) => a.kind === "negative") || attn[0];
  // None when the Outcome lamp says it already
  const lampSays = !!res.headline && ((res.status.kind === "ok" && !attn.length) || res.headline === res.status.word
    || (!!res.verdict && String(res.headline).startsWith(String(res.status.word))));
  if ((res.warnings || []).length) {
    return lampSays ? null : jump(res.headline ? maskErr(res.headline) : maskErr(sentence(res.warnings[0])), "run-results");
  }
  // A bad result's headline says more than its row names, which can repeat
  if (res.headline && BAD.includes(res.status.kind)) return lampSays ? null : jump(maskErr(res.headline), "run-results");
  if (attn.length > 1) return jump(mask([first, ...attn.filter((a) => a !== first)].map((a) => a.title).join(" · ")), "run-results");
  // One row that the Outcome word names already ("lower at 0.7" and its IoU 0.7 row): no second line
  const num = first ? /\d+(?:\.\d+)?$/.exec(first.title) : null;
  const said = !!num && first.kind === res.status.kind && new RegExp(`(^|[^\\d.])${num[0].replace(".", "\\.")}($|[^\\d])`).test(res.status.word);
  if (!first || said) return null;
  if (block && seen) seen.block = bad;
  return jump(mask(`${first.title}: ${first.word}`), block || "run-results");
}
// The line under a run's title. A value is cut as its Runs row cuts it, the whole value in its title
const subjectSay = (x) => x.text.slice(x.full.length - x.value.length);
const SUBJECT_LABEL = {scene: "Scene", drive: "Drive", library: "Library", scenario: "Scenario", model: "Model",
  renderer: "Renderer"};
function runSubject(parts, io) {
  const scenes = ((io && io.input) || []).filter((x) => x.k === "Scene");
  return parts.map((x) => {
    const label = SUBJECT_LABEL[x.role] || x.label;
    const n = x.many ? /^(\d+)\s(.+)$/.exec(x.text) : null;
    if (n) return lampGroup(cap(n[2]), h("span", {class: "subject-part", text: n[1]}));
    if (!label || x.many) return h("span", {class: "subject-part", text: x.text});
    const built = x.role === "scene" && ULID.test(x.value) ? scenes.find((s) => s.run && s.run.id === x.value) : null;
    const say = built ? `${built.run.step} · ${x.value.slice(0, 8)}…` : subjectSay(x);
    const title = x.title || (say === x.value ? null : x.value);
    return lampGroup(label, x.role === "scene" ? sceneLink(say, title, scenes.length === 1 ? scenes[0] : null)
      : x.role === "drive" && x.drive ? h("a", {class: "subject-drive", href: `#/drive/${enc(x.drive)}`, title, text: say})
        : h("span", {class: `subject-${x.role || "part"}`, title, text: say}));
  });
}
// One scene of a run: the head names it by its run's ID
const ioScene = (io) => {
  const xs = ((io && io.input) || []).filter((x) => x.k === "Scene");
  return xs.length === 1 && xs[0].run && xs[0].run.id
    ? {text: xs[0].run.id, full: xs[0].run.id, value: xs[0].run.id, role: "scene"} : null;
};
// The run that built the scene, else its Hugging Face file at the revision that the run read
const HF_FILE = /^hf:\/\/datasets\/([^/]+\/[^/]+)\/(.+)$/;
function sceneLink(text, title, x) {
  if (x && x.run) return h("a", {class: "subject-scene", href: runHref(x.run.b, x.run.dir, x.run.id), title, text});
  const it = (x && x.item) || {}, m = HF_FILE.exec(String(it.uri || ""));
  if (!m) return h("span", {class: "subject-scene", title, text});
  const rev = (/^rev:([0-9a-f]{40})$/.exec(String(it.version || "")) || [])[1] || "main";
  const path = m[2].replace(/\/$/, "");
  // the mark stays beside the name's end
  return h("a", {class: "subject-scene", target: "_blank", rel: "noopener noreferrer",
    title: `${title ? `${title}: ` : ""}opens this scene on Hugging Face`,
    href: `https://huggingface.co/datasets/${m[1]}/${m[2].endsWith("/") ? "tree" : "blob"}/${rev}/${path}`},
  h("span", {class: "nowrap"}, text, extMark()));
}

async function viewRun(b, dir, id, more) {
  const jumpAt = RUN_JUMP && RUN_JUMP.hash === location.hash ? RUN_JUMP.to : null;
  RUN_JUMP = null;
  const r = await api("/api/run", {b, dir, id});
  // litStates reads Retry from the definition, which machineDef keeps until a reload
  const def = r.execution ? await machineDef(r.execution.machine) : null;
  const lit = r.execution ? litStates(r.execution, def) : null;
  const i = r.info;
  const s = stepOfDir(b, dir);
  const running = stateOf(i.status) === "running";
  // Output videos only for an ended run: a running run redraws every 15 seconds
  const live = running || i.status === "UNKNOWN";
  // An ended run writes nothing more: a missing run.json or an empty folder says so, not "Not yet"
  const ended = ["ok", "failed", "caution", "stopped"].includes(stateOf(i.status));
  const vids = live ? [] : outputVideos(b, r, dir);
  // A search without hits: a search again is the head's fix, not its log
  const nohit = b === "lake" && dir === "search-query" && r.results && r.results.nohits ? noHitsParts(r.results, {here: true}) : null;
  const acts = runActions(b, dir, id, r, vids[0] || null, nohit);
  const headSeen = {};
  const logObj = acts.logObj;
  const started = runStart(i);
  const how = r.execution ? "Step Functions" : via(i) === "Direct EC2" ? "EC2 directly" : via(i);
  const noStart = i.record_written && !i.started && !i.execution_started && !i.instance_launched;
  // A ULID run's register record (scripts/run_catalog.py allocate). The server refuses one that names another run or
  // stage
  const reg = r.register, rec = reg && reg.record;
  const registerFacts = () => (reg ? [
    ["Started by", rec ? h("span", {}, code(cli(mask(rec.allocator.command))), `, ${mask(rec.allocator.launcher)}`) : null],
    ["Label", rec && rec.label ? code(mask(rec.label)) : null],
    ["Register", reg.uri ? h("span", {class: "fact-copy"}, h("code", {}, breakable(mask(reg.uri))),
      copyButton(reg.uri, "Copy", "Copy register URI")) : code(reg.key)],
    ["Register record", reg.error ? maskErr(`Not used: ${reg.error}`) : null]] : []);
  // status.tagged: the run's end tagged its objects with their PII class (pai-pii)
  const taggedFact = () => (r.tagged === undefined ? [] : [["Objects tagged",
    r.tagged === true ? "Yes" : r.tagged === false
      ? h("span", {title: "The run ended without tagging all its objects (a denied or failed call). They carry no class tag until a repair."}, "No")
      : h("span", {title: "The status record of this run has no tagged field."}, "Not recorded")]]);
  // Commands leaves out a line that the page shows already (shownCmds). The page starts none of them
  const STOP_WORDS = {cancel: "Cancel the run: it stops what runs and closes its record", repair: "Repair: tag the objects that its end did not tag"};
  const runCommands = () => [...Object.entries(r.stop_cmds || {}).map(([k, cmd]) => [STOP_WORDS[k] || k, cmd]),
    r.relaunch && r.relaunch.cmd ? {say: h("span", {}, prose(cap(againSay(r.relaunch))), " ", relaunchAbout()), cmd: r.relaunch.cmd,
      notes: relaunchNotes(r.relaunch)} : null,
    r.rerun ? ["Convert the same window again", r.rerun.cmd] : null,
    r.results && r.results.rerun ? [r.results.rerun.say, r.results.rerun.cmd] : null,
    r.tracking ? [["Log this run to the MLflow App", r.tracking.track], ["Open the MLflow UI (prints a sign-in URL)", r.tracking.ui]] : null,
    r.desktop ? desktopItems(r.desktop) : null,
    ...((r.results && r.results.blocks) || []).filter((x) => x.place === "commands")
      .flatMap((x) => (x.commands || []).map((c, n) => [(x.notes || [])[n] || x.title, c]))];
  const cmdOpts = () => (r.desktop ? {desk: desktopNote(r.desktop)} : null);
  // A Flywheel record (a gate too) leads back to the Flywheel
  const trail = [["Overview", "#/"], (!s && FLYWHEEL_RUNS.has(dir)) || (b === "gpu" && dir.startsWith("flywheel-"))
    ? ["Flywheel", "#/flywheel"] : stepCrumb(s), [`${stageWord(dir)} runs`, `#/dir/${b}/${enc(dir)}`], [id]];
  const pager = b === "gpu" && FW_STEP_OF[dir] ? stepPager({ref: `${dir}/${id}`, keys: FW_STEP_OF[dir]}) : null;
  // The facts go in two places, so each call builds new elements: an element can be in one place only
  const s3 = () => (r.console && r.console.s3 ? h("a", {href: r.console.s3, class: "quiet-link", target: "_blank",
    rel: "noopener noreferrer", title: "Opens the run's folder in the S3 console in a new tab"}, "S3 console", extMark()) : null);
  // Copy S3 URI copies the unmasked URI
  const where = () => [["Where", h("span", {class: "fact-copy"}, bucketFact(b, r.prefix) || [bucketWord(b), " ", s3()],
    i.uri ? copyButton(i.uri, "Copy S3 URI", `Copy ${mask(i.uri)}`) : null)], i.uri ? null : ["Prefix", code(r.prefix)]].filter(Boolean);
  // Do not show a mistyped ID as a real run
  if (!i.has_run_json && !i.status && !r.files.length && !r.execution && !r.launch && !i.instance_state) {
    render(crumbs(...trail), pageHeader(id, {mono: true}),
      empty(`Nothing found under ${r.prefix}. Check the run ID, or ${s ? `open ${s.title}` : "open the folder"} to pick a run.`,
        link(s ? `#/step/${s.id}` : `#/dir/${b}/${enc(dir)}`, s ? "Open stage" : "Open folder", "btn")));
    renderDetail(factsPanel("Run facts", [...where(), ...registerFacts()]));
    return;
  }
  // Only when known: the page reads only the newest executions, so it cannot rule one out
  const startedVia = () => how || (r.launch ? "Launch in this session" : null);   // starting: an execution shows once Step Functions lists it
  // Several presets: each variant's prompt is under its video in Output
  const promptFact = () => {
    const ps = (((r.results || {}).variant || {}).presets || []);
    const [t, from] = r.prompt ? [r.prompt, "Set at launch (PROMPT_TEXT) for every preset"]
      : ps.length === 1 && ps[0].prompt ? [ps[0].prompt, `From the preset ${ps[0].name}`] : [null, null];
    return t ? h("div", {class: "fact-prompt"}, clampBox(mask(t), {lines: 3, name: "the prompt"}),
      h("span", {class: "fact-sub", text: mask(from)})) : null;
  };
  const instanceFact = () => {
    const c = isObj(r.run_json) && isObj(r.run_json.compute) ? r.run_json.compute : {};
    const m = i.instance_market || c.market;
    const what = [i.instance_type || c.instance_type, MARKET[m] || m, i.instance_zone || c.availability_zone]
      .filter(Boolean).map((x) => mask(String(x))).join(" · ");
    const st = i.instance_state ? status(...(INSTANCE_STATE[i.instance_state] || ["unknown", cap(i.instance_state)])) : null;
    return what || st ? h("span", {class: "fact-instance"}, what || null, what && st ? h("br") : null, st) : null;
  };
  // A run without parameters or files says so here, not in an empty section
  const runFacts = () => facts([...where(),
    ["Started via", startedVia()],
    ...registerFacts(),
    ...taggedFact(),
    // Only Not yet or Not written: Files lists a file that exists
    i.record && !i.has_run_json ? [i.record, i.record_written ? null : ended ? "Not written"
      : h("span", {title: "The runner writes it at the end. It writes no run.json."}, "Not yet")]
      : ["run.json", i.has_run_json ? null : ended ? "Not written"
        : h("span", {title: "The runner writes it when it exits."}, "Not yet")],
    ["Prompt", promptFact()],
    ["Instance", instanceFact()],
    // A running relaunch's run.json is the previous attempt's
    ...(i.failure_phase && running ? [[`Attempt ${i.attempt || 1} stopped at`, maskErr(i.failure_phase)]] : []),
    ["Attempt", i.attempt > 1 && !running && !FAIL_STATES.includes(stateOf(i.status)) ? `${i.attempt} (relaunched after its instance was lost)` : null],
    // A gate and a cycle take no parameters
    ["Parameters", ended && !params && !["flywheel-gate", "flywheel-cycle"].includes(dir) ? "None recorded" : null],
    ["Files", ended && !r.files.length ? "None: the run ended before its runner wrote any" : null]]);
  // Harness: the run.json identity as `runs show` prints it (docs/orchestration.md)
  // The keys of run_diff.py identity_of in words
  const IDENTITY_PART = {request: "the launch request", scripts_sha256: "the script hashes"};
  const harnessGroup = () => {
    const x = r.harness || {}, idn = i.identity;
    // Incomplete says how far a runs diff can prove a change, not a fault (most runs have one): a quiet mark
    const rows = [["Identity", idn ? h("span", {class: "fact-copy"}, status(idn.complete ? "ok" : "idle", idn.complete ? "Complete" : "Incomplete"),
      " ", h("code", {title: mask(idn.sha256), text: mask(idn.sha256.slice(0, 12))})) : i.has_run_json ? none("Not recorded") : null],
    // without these parts, an equal hash proves less
    ["Not in the identity", idn && !idn.complete ? mask((idn.unresolved || []).map((p) => IDENTITY_PART[p] || String(p).replace(/_/g, " "))
      .join(", ") || "?") : null],
    ["Candidate", x.candidate ? h("span", {class: "fw-badge"}, status("caution", "Candidate harness"), " ",
      link(runHref("gpu", "flywheel-candidate", x.candidate), `${x.candidate.slice(0, 10)}…`, "mono")) : null],
    ...componentRows(x.components), ...candidateRows(r.candidates)];
    const look = !!x.candidate || !!(r.candidates || []).length;
    return rows.some(([, v]) => v) ? dgroup("Harness", {closed: !look, summary: idn ? (idn.complete ? "Identity complete" : "Identity incomplete") : null,
      info: ["Identity: the hash of the run's request and versions; " +
      "incomplete names the parts without a pinned version, where an equal value can hide a change.", "The components: " +
      "the Flywheel Spec's components of this stage, with the registry state of the live version (not always the one " +
      "this run used: runs diff compares two runs).", (x.components || []).some((c) => c.artefact) ? ARTEFACT_SAY : null]
      .filter(Boolean)}, facts(rows)) : null;
  };
  // A running run's finished or duration_s in run.json is an earlier attempt's
  const ex0 = r.execution;
  const finished = running ? null : i.finished || (ex0 && ex0.stopped) || null;
  const took = running ? soFar(started)
    : dur(i.duration_s) || (ex0 && ex0.stopped && !i.has_run_json ? between(ex0.started || started, ex0.stopped) : "");
  const params = paramsBlock(b, dir, id, r, live);
  // The step by its id first: runs/cosmos3/ and runs/transfer/ hold more than one. The inputs: run.json's params, else
  // a failed run's request
  const subs = (s && s.substeps) || [];
  const sub0 = subs.find((x) => x.id === r.run_stage) || subs.find((x) => x.dir && x.dir[1] === dir);
  const rj = isObj(r.run_json) ? r.run_json : {};
  const p0 = [rj.params, isObj(rj.request) ? rj.request.params : null, r.info.params].find((x) => isObj(x) && Object.keys(x).length) || {};
  const drive = ((r.io && r.io.input) || []).filter((x) => x.item && x.item.name === "dataset")
    .map((x) => driveOfUri(x.item.uri || x.item.key)).find(Boolean);
  // An AlpaSim run on an AlpaGym run's weights (run_alpasim.sh ALPAGYM_RUN)
  const gym = dir === "alpasim" && (objs(rj.inputs).some((e) => e.name === "alpagym_driver")
    || objs(rj.parents).some((x) => x.stage === "alpagym"));
  const name = nameOfRun({dir, params: p0, result: i.result, drive, gym, ...(dir === "alpagym"
    ? {model: (objs(rj.models)[0] || {}).name, trained: !!p0.init_alpagym_run} : {})});
  const scene = name.head.some((x) => x.role === "scene") ? null : ioScene(r.io);
  const subject = scene ? [scene, ...name.head] : name.head;
  // The head shows these whole, so Input and output does not repeat them. A count (2 scenes) shows none
  const titled = new Set(subject.filter((x) => x.k && !x.many && x.text === x.full
    && (!isObj(rj.params) || rj.params[x.k] === p0[x.k])).map((x) => x.k));
  // As its Runs row says it (app_common.py DIR_TITLE)
  const runTitle = r.step_label || (sub0 && sub0.step) || (dir === "search" ? stageWord(dir)
    : {"flywheel-generate": "Flywheel variants"}[dir] || cap(String(dir).replace(/-/g, " ")));
  // A NuRec run's start beside its tags, so that the head tells runs with the same title apart
  const startFacts = (r.start || []).filter((f) => !f.reused_from);
  const startSay = (f) => (f.value ? `${cap(startKey(f.key))} ${mask(startWord(f.key, f.value))}${f.default ? " (the recipe's default)" : ""}`
    : `${cap(startKey(f.key))} not recorded`);
  const startRaw = (f) => `${f.key} ${f.value ? mask(f.value) : "not recorded"}${f.from ? ` (${f.from})` : ""}`;
  const startTag = startFacts.length ? lampGroup("Start", h("span", {class: "head-start",
    title: startFacts.some((f) => f.value) ? startFacts.map(startRaw).join(" · ") : null,
    text: startFacts.some((f) => f.value) ? startFacts.map((f) => startSay(f)).join(" · ") : "Not recorded"})) : null;
  // The stage that wrote the run, else the folder's
  const aboutKey = r.run_stage ? `run:${r.run_stage}` : s || FLYWHEEL_RUNS.has(dir) ? `run:${dir}` : "page:dir";
  const nOut = b === "lake" && dir === "search-query" ? ((r.results && r.results.items) || []).length : vids.length;
  const searchConds = b === "lake" && dir === "search-query" && r.results && r.results.search
    ? searchWords(r.results.search, true) : [];
  const nFiles = `${r.files.length}${r.files_truncated ? "+" : ""}`;
  const counts = nOut || r.files.length ? h("span", {class: "head-counts"}, nOut ? plural(nOut, b === "lake" && dir === "search-query" ? "hit" : "video") : null, nOut && r.files.length ? " · " : null,
    r.files.length ? h("button", {type: "button", class: "quiet", onclick: () => jumpTo("run-files")},
      `${nFiles} ${nFiles === "1" ? "file" : "files"}`) : null) : null;
  // A pin upgrade's gate or candidate names the upgrade; Results does not repeat it
  const up = isObj(r.upgrade) && r.upgrade.text ? r.upgrade : null;
  const upTitle = up ? [up.version ? `Version ${up.version}` : null, up.title ? mask(up.title) : null].filter(Boolean).join("; ") : null;
  const subjectRow = up ? [lampGroup("Upgrade", h("a", {href: up.href, class: "subject-upgrade", title: upTitle || null},
    mask(up.text)))] : runSubject(subject, r.io);
  // It writes its verdict only once complete: Outcome is its one lamp
  const runLampShown = !(["flywheel-gate", "flywheel-candidate"].includes(dir) && stateOf(i.status) === "ok" && r.results);
  // A failed run says it once: the Run lamp holds the reason, and an Outcome with the same word is left out
  const runEl = runLampShown ? runLamp(i.starting ? "STARTING" : i.status, null, true, true) : null;
  if (runEl && failRun(r)) whyOn(runEl, failTitle(r), "run-head-why");
  const outEl = r.io && r.io.empty && (!r.results || r.results.status.kind === "unknown") ? status("caution", "No output", {lg: true})
    : r.results ? outcomeLamp(r.results) : null;
  const outShown = outEl && !(runEl && failRun(r) && outEl.querySelector(".word").textContent === runEl.querySelector(".word").textContent);
  const head = [crumbs(...trail), pager,
    // Outcome alone carries the verdict, so a run that succeeded with a failed result does not send the reader to the
    // logs. The ID and its Copy wrap as one unit
    pageHeader(runTitle, {subject: subjectRow.length ? subjectRow : null, sub: [h("span", {class: "head-id-copy"}, h("code", {class: "head-id", text: id}),
      copyButton(id, "Copy", "Copy the run ID")), counts], status: [runEl ? lampGroup("Run", runEl) : null, overdueLamp(i),
      // a run that made nothing never reads as unscored
      outShown ? lampGroup("Outcome", outEl) : null,
      // vs approved: the baseline is a run of an approved version
      r.vs ? lampGroup(r.vs.approved.length ? "vs approved" : "vs baseline", status(...(VS_LAMP[r.vs.verdict] || ["unknown", r.vs.verdict]))) : null,
      // PhysicalAI-AV data, or a search with a PhysicalAI-AV hit
      r.confidential || (r.results && r.results.confidential) ? confTag() : null, startTag,
      b === "gpu" && dir === "alpasim" && isObj(rj.params) && rj.params.graded_by === "plugin" ? gradedTag() : null,
      b === "gpu" && isObj(rj.params) ? harvestTag(dir, rj.params) : null,
      dir === "search-query" && i.result && i.result.text ? lampGroup("Query", h("span", {class: "head-query", text: i.result.text}))
        : null,
      searchConds.length ? lampGroup("Conditions", h("span", {class: "head-query", text: mask(searchConds.join(" · "))})) : null],
    context: runContext(r, finished, headSeen), lines: [timesLine(noStart ? null : started, finished, took)], label: "Run actions",
    actions: acts.actions, links: [acts.links, r.head_to_head ? link(`#/bench/${enc(r.head_to_head.suite)}/${enc(r.head_to_head.a)}/${enc(r.head_to_head.b)}`,
      "Open head-to-head", "btn quiet") : null,
      b === "gpu" && dir === "scenario" ? link(`#/scenarios/${enc(id)}`, "Open in Scenarios", "btn quiet") : null],
    // About this step heads the panel (dockAbout); below 960 px it stays in the head
    explain: aboutKey}),
    // Below 960 px the same facts sit closed under the head (CSS picks one by width)
    h("details", {class: "disclosure facts-inline", "data-key": "run-facts"}, h("summary", {text: "Run facts"}), runFacts())];
  // Result blocks with place next go in Next, not Results, and keep their id for the head line's jump
  const sync = ncoreSync(r.ncore_sync);
  const blocks = (r.results && r.results.blocks) || [];
  const seeId = (see) => {
    const n = blocks.findIndex((x) => String(x.title || "").toLowerCase() === String(see).toLowerCase());
    return n >= 0 ? `run-block-${n}` : "run-results";
  };
  const [fail, failCmds] = runFailure(b, dir, id, r, logObj, finished, took, s);
  const [progress, progCmds] = running ? runProgress(dir, r, lit, def, logObj, started) : [null, []];
  const embed = embedProgress(r.embed_progress);
  const use = useIn(r.next, [b, dir, id], seeId);
  // The PASS NCore copy (data sync-ncore) is the next step: Next shows it, and its block does not
  const copyNcore = stateOf(i.status) === "ok" ? blocks.flatMap((x) => (x.commands || []).filter((c) => String(c).startsWith(cli("data sync-ncore "))))
    : [];
  const ncoreCopy = copyNcore.length ? nextCmd(`Copy the sequence that passed to the artifacts bucket, where NuRec reads it.`, copyNcore)
    : null;
  const later = blocks.map((x, n) => (x.place === "next" ? resultBlock(b, x, `run-block-${n}`, true) : null));
  const ncmd = r.desktop ? r.desktop.cmds.length : 0;
  const desk = ncmd ? h("p", {class: "next-desk"}, h("button", {type: "button", class: "quiet", onclick: () => jumpTo("run-desktop")},
    `On the workbench: ${plural(ncmd, "command")}`)) : null;
  const promo = CONFIG.operate && b === "gpu" && dir === "alpamayo-export" && !live ? promoteBlock(id) : null;
  // The Flywheel's human gates: a failure set's review (Next) and a gate's Decision panel
  const fly = b === "gpu" && !live && dir === "flywheel-mine" && r.results && r.results.review
    ? h("div", {class: "actions"}, link(`#/flywheel/review/${enc(id)}`, "Review these failures", "btn")) : null;
  // A driver plugin's version has no gate: a library batch with an open Policy candidate has the Decision panel
  const policy = b === "gpu" && !live && dir === "alpasim-batch"
    ? (r.candidates || []).find((c) => c.component && ["candidate", "confounded"].includes(c.state)) : null;
  const gate = (b === "gpu" && !live && dir === "flywheel-gate") || !!policy;
  // A gate page holds no metric value: link the candidate batch's run page
  const candBatch = gate && !policy ? ((r.results || {}).facts || []).find(([k, , l]) => k === "Candidate batch" && l && l.run_id) : null;
  const metrics = candBatch ? link(runHref(candBatch[2].b, candBatch[2].dir, candBatch[2].run_id), "Open the candidate batch's metrics", "btn quiet")
    : null;
  // Commands leaves out the lines shown already. The decision's plans join it only with --operate (read-only, the
  // Decision panel shows them)
  const shownCmds = [...failCmds, ...progCmds, ...copyNcore, ...(r.ncore_sync && r.ncore_sync.command ? [r.ncore_sync.command] : []),
    ...(i.status === "ALLOCATED" && i.unstarted && (r.stop_cmds || {}).cancel ? [r.stop_cmds.cancel] : [])];
  const cmdSlot = h("div", {class: "cmds-slot"});
  const decision = gate ? decisionBlock(id, (cmds) => {
    if (decision.isConnected && CONFIG.operate) swapCommands([runCommands(), cmds], {...cmdOpts(), slot: cmdSlot, skip: shownCmds});
  }, policy ? {batch: id, candidate: policy.run_id} : undefined, metrics) : null;
  const next = sync || use || ncoreCopy || promo || fly || later.some(Boolean) || desk ? section("Next", {id: "run-next"},
    use, sync, ncoreCopy, promo, fly, later, desk) : null;
  // pai_*.json opens in ncore_vis on the desktop only with --operate
  const off = !CONFIG.operate;
  const filesMsg = h("div", {class: "msg", "aria-live": "polite"});
  const openNcore = (o) => {
    const file = ncorePath(b, o.key);
    return file ? h("button", {type: "button", class: "small", disabled: off,
      title: off ? RO_TITLE : `Opens ${file} in ncore_vis on the desktop`,
      "aria-label": `Open ${o.key.split("/").pop()} in ncore_vis`, onclick: () => openInNcore(file, filesMsg)}, "Open in ncore_vis") : null;
  };
  const ncoreFiles = r.files.some((o) => ncorePath(b, o.key));
  // Chart shows only where the server checked the CSV header; an open chart stays open on redraw
  const chartSlot = h("div", {class: "csv-slot"});
  const chartBtns = new Map();
  const runPrefix = r.prefix;
  const rel = (o) => (o.key.startsWith(runPrefix) ? o.key.slice(runPrefix.length) : o.key);   // as in Files
  const syncCharts = () => {
    for (const sec of chartSlot.children) if (sec.drop) sec.drop();
    const secs = r.files.filter((o) => o.chart && CHART_OPEN.has(`${b}|${o.key}`))
      .map((o) => csvChart(b, o, running, () => { closeChart(`${b}|${o.key}`); syncCharts(); const x = chartBtns.get(o.key); if (x) x.focus(); },
        rel(o)));
    chartSlot.replaceChildren(...secs);
    for (const [key, btn] of chartBtns) btn.setAttribute("aria-expanded", String(CHART_OPEN.has(`${b}|${key}`)));
    for (const sec of secs) sec.mount();
  };
  const chartButton = (o) => {
    if (!o.chart) return null;
    const btn = h("button", {type: "button", class: "small", "aria-expanded": String(CHART_OPEN.has(`${b}|${o.key}`)),
      "aria-controls": chartId(o.key), "aria-label": `Chart ${rel(o)}`, title: "A line chart of its numeric columns",
      onclick: () => {
        const k = `${b}|${o.key}`;
        const opening = !CHART_OPEN.has(k);
        if (opening) CHART_OPEN.add(k); else closeChart(k);
        syncCharts();
        // The focus goes to the chart heading, so the next Tab does not go back into a long Files table
        const head = opening && $(chartId(o.key)) && $(chartId(o.key)).querySelector("h2");
        if (head) { head.tabIndex = -1; head.focus(); }
      }}, "Chart");
    chartBtns.set(o.key, btn);
    return btn;
  };
  const rowMore = (o) => [openNcore(o), chartButton(o), deskButton(b, o, rel(o))];
  const [f, t] = filesTable(b, r.files, runPrefix, rowMore);
  const files = r.files.length ? section("Files", {id: "run-files", count: r.files_truncated ? null : r.files.length,
    note: r.files_truncated ? "Not every file" : null, tools: f,
    ...(off && ncoreFiles ? {info: readOnlyBody(), infoLabel: "Why Open in ncore_vis is off"} : {})},
  t, capRows(t, r.files.length, `${b}|${runPrefix}`, "files"), filesMsg) : null;
  // Curate: the captions are the Output list; an unreadable captions.json gets a section that says so
  const readable = r.captions && !r.captions.unreadable ? r.captions : null;
  const caps = r.captions && r.captions.unreadable ? captionsSection(b, r.captions) : null;
  if (caps) caps.id = "run-captions";
  const rb = (r.results && r.results.b) || b;
  const hitCtx = b === "lake" && dir === "search-query" ? {run: {dir, id}, query: r.info.result && r.info.result.text} : null;
  const hitsOut = !live && r.results && r.results.grid === "hits" && playable(r.results).length
    ? hitsOutput(rb, r.results, hitCtx, {dir, id}) : null;
  const stats = !live && !hitsOut && r.results && r.results.stats ? r.results.stats : null;
  const skip = resultSkip(blocks, vids, stats);
  const driveOut = stats ? driveResult(b, stats, vids, r.results.figures, r.prefix, videoPool(b, r.files)) : null;
  const [output, outMore] = hitsOut ? [hitsOut, null] : driveOut ? [driveOut, null] : outputSection(b, dir, r.prefix, vids, live,
    [...skip].filter((n) => blocks[n].place !== "next" && blocks[n].place !== "commands").flatMap((n) => blocks[n].notes || []), readable,
    r.info.record && !r.info.has_run_json ? r.info.record : null, (r.results || {}).variant, videoPool(b, r.files));
  // An AlpaGym run's Used by (the runs that read its weights) fills once its Lineage is read
  const usedSlot = b === "gpu" && dir === "alpagym" && !live ? h("dl", {class: "io-rows io-later", hidden: true}) : null;
  // A live run has no run.json yet
  const lineage = live ? null : lineageSection(b, dir, id, r, usedSlot ? (l) => usedBy(usedSlot, l) : null);
  const pairs = driveOut ? new Map(vids.map((x) => [`${x.b}|${x.key}`, "here"]))
    : output && !hitsOut ? new Map(vids.filter((x) => x.input).map((x) => [`${x.b}|${x.key}`, "pair"])) : null;
  // Results leaves out a fact that an Input row states, except a run link that its Input row does not have
  const linked = new Set(((r.results && r.results.facts) || []).filter((f) => isObj(f[2]) && f[2].run_id).map((f) => f[0]));
  const inKinds = new Set([...((r.io && r.io.input) || []).filter((x) => x.run || !linked.has(x.k)).map((x) => x.k),
    ...(b === "lake" && dir === "search-query" ? SEARCH_FACTS : [])]);
  const results = resultsSection(rb, hitsOut ? {...r.results, items: [], warnings: []} : stats ? {...r.results, figures: []} : r.results, skip,
    inKinds.size ? inKinds : null, stats ? "All metrics" : null,
    {noJump: headSeen.block, omit: new Set(copyNcore), pairs,
      cards: r.results && (r.results.scenarios || []).length ? scenarioCards(r.results.scenarios, id, r.results.scenarios_n) : null,
      // the head names the conditions: the lead holds only what widens the search
      lead: nohit && (nohit.text || nohit.kids.length)
        ? h("div", {class: "se-nohits"}, nohit.text ? h("p", {class: "note", text: nohit.text}) : null, ...nohit.kids) : null});
  const record = recordSection(r.run_json);
  // #/run/gpu/alpasim/<id>/steps/<clipgt_id>/<rollout_id> opens Steps at that rollout
  const kept = b === "gpu" && dir === "alpasim" && !live
    ? stepsSection(id, r.run_json, more && more[0] === "steps" && more[1] && more[2] ? [more[1], more[2]] : null) : null;
  // Open while the run runs or after it failed (the failed row is the evidence)
  const statesOpen = running || FAIL_STATES.includes(stateOf(i.status));
  const states = !r.execution ? null : statesOpen ? section("Step Functions states", {id: "run-states"}, statesTable(r.execution, lit))
    : h("details", {class: "disclosure record run-states", id: "run-states", "data-key": "run-states"},
      h("summary", {}, h("span", {class: "record-title", text: "Step Functions states"}),
        h("span", {class: "record-hint", text: `${r.execution.states.length} ${r.execution.states.length === 1 ? "entry" : "entries"}`})),
      statesTable(r.execution, lit));
  cmdSlot.replaceChildren(...keep([commandsSection(runCommands(), {...cmdOpts(), skip: shownCmds})]));
  const media = driveOut || (output ? runDuo(output, null, outMore) : null);
  // A saved state row jumps to What went wrong, where Continue this run is
  const said = new Set(((r.results && r.results.facts) || []).filter((f) => Array.isArray(f) && f[1])
    .map((f) => String(f[0]).toLowerCase()));
  const io = ioBlock(r.io, {page: "run", id: "run-io", key: `${b}|${dir}|${id}`, own: id, dir, params: rj.params, titled, said,
    launched: isObj(r.info.params) ? r.info.params : null,
    // the values that the relaunch line leaves out (the inputs that read them get a Copy)
    left: new Set(((r.relaunch || {}).named || []).map((n) => n.value).filter((v) => typeof v === "string")),
    media: !!media, later: usedSlot,
    cont: fail ? () => h("button", {type: "button", class: "quiet", onclick: () => jumpTo("run-fail")}, "Continue this run") : null});
  // The order follows what the page is opened for: what a run made, why it failed, its Progress. A running service's
  // port forward (in Results) is used while it runs, so it comes next; a gate leads with its decision
  const serving = running && ((r.results || {}).facts || []).some(([k, v]) => k === "Port forward" && v);
  const front = [media, embed, results, kept, io];
  const body = fail ? [fail, ...front, decision, caps, next, files, chartSlot, states, lineage, params, record]
    : running ? (serving ? [progress, embed, results, io, states, files, chartSlot, params]
      : [progress, embed, io, states, results, files, chartSlot, params])
      : dir === "flywheel-gate" ? [decision, ...front, caps, next, lineage, files, chartSlot, params, record, states]
        : [...front, decision, caps, next, lineage, files, chartSlot, params, record, states];
  render(...head, ...runNotes(r, dir), ...body, cmdSlot);
  syncCharts();   // drawn once the page is in the DOM
  // A run without an execution (direct EC2) gets no graph: an unlit graph would look like a path not taken
  const ex = r.execution;
  renderDetail(
    dgroup("Run facts", {cls: "run-facts"}, runFacts()),
    // what a record was compared against (a gate's library, baseline and live version)
    ((pn) => (pn && (pn.facts || []).length ? dgroup(mask(pn.title), {}, resultFacts(pn)) : null))((r.results || {}).panel),
    harnessGroup(),
    ex ? dgroup("Execution", {info: sfnAbout},
      facts([["Name", idLink(`#/exec/${enc(ex.arn)}`, ex.name || ex.arn.split(":").pop())], ["State machine", smWords(ex.machine)]]),
      // a running run has its console button at the top
      sfnSlot([ex.machine], ex, `Step Functions graph for ${id}`, null, running && !!ex.console)) : null,
    r.tracking ? trackingGroup(r.tracking, r.tracking_results, dir) : null);
  if (jumpAt && $(jumpAt)) jumpTo(jumpAt);
  if (live) again(15000);
}

// With the states inside Map (ItemProcessor, Iterator) and Parallel (Branches) states
function countStates(def) {
  const st = (def && def.States) || {};
  return Object.values(st).reduce((n, v) => n + 1 + (v && typeof v === "object"
    ? [v.ItemProcessor, v.Iterator, ...(Array.isArray(v.Branches) ? v.Branches : [])].filter(Boolean).reduce((m, d) => m + countStates(d), 0)
    : 0), 0);
}
// Show all stays on through a reload of a running run
const STATES_ALL = new Set();
function statesTable(x, lit) {
  if (!x.states.length) return h("p", {class: "empty-text", text: "No states yet."});
  const all = STATES_ALL.has(x.arn);
  lit = lit || litStates(x);
  // Only the last entry of a state name takes the graph's lamp; an earlier one ended (Passed, or Attempt failed)
  const last = new Map(x.states.map((s, i) => [s.state, i]));
  const rows = x.states.map((s, i) => ({s, l: last.get(s.state) === i ? lit.get(s.state) : s.error ? "attempt" : "passed"}));
  const shown = all ? rows : foldLoops(rows);
  const folded = shown.length < rows.length;
  // The short UTC form lets the Error column fit the panel
  const t = table([{t: "Status", shrink: true}, "State", {t: "Entered", shrink: true, title: "In UTC"}, {t: "Duration", num: true}, {t: "Error", grow: true}],
    shown.map((r) => {
    if (r.loop) {
      const a = r.loop[0].s, z = r.loop[r.loop.length - 1].s;
      return [status("ok", "Passed"), h("span", {class: "state-loop"}, code(r.names.join(" → ")),
        h("span", {class: "state-loop-n", text: ` · ${r.times} earlier rounds`})), utcCell(a.entered), between(a.entered, z.exited) || dash(), dash()];
    }
    const {s, l} = r;
    const live = l === "running" || l === "retrying";
    const again = l === "retrying" || l === "attempt";
    const msg = s.error ? mask([s.error.error, s.error.cause].filter(Boolean).join(": ")) : "";
    return [l === "attempt" ? status("caution", "Attempt failed") : status(LIT_KIND[l] || "idle", LIT_WORD[l] || "Not reached"),
      code(s.state), utcCell(s.entered),
      between(s.entered, s.exited) || (live ? soFar(s.entered) : "") || dash(),
      s.error ? h("td", {class: "wrap"}, h("span", {class: "err-cell"}, mark(again ? "caution" : "failed"),
        h("span", {text: again ? `Attempt failed: ${msg}` : msg}),
        s.error.job_id ? [" ", link(`#/job/${enc(s.error.job_id)}`, "Open job", "quiet")] : null,
        s.error.execution_arn ? [" ", link(`#/exec/${enc(s.error.execution_arn)}`, "Open execution", "quiet")] : null)) : dash()];
  }), {stack: true});
  if (!folded) return t;
  const box = h("div", {}, t, h("div", {class: "actions"}, h("button", {type: "button", class: "small",
    onclick: () => { STATES_ALL.add(x.arn); box.replaceWith(statesTable(x, lit)); }}, `Show all ${rows.length} states`)));
  return box;
}

// A poll loop (the same 1 to 4 states again without an error) is one row; the last round stays, as it holds the
// live state
const LOOP_MAX = 4, LOOP_MIN = 3;
function foldLoops(rows) {
  const same = (a, b) => rows[a] && rows[b] && rows[a].s.state === rows[b].s.state && !rows[a].s.error && !rows[b].s.error
    && rows[a].l === "passed" && rows[b].l === "passed";
  const out = [];
  let i = 0;
  while (i < rows.length) {
    let fold = null;
    for (let k = 1; k <= LOOP_MAX && !fold; k++) {
      let n = 1;
      while (Array.from({length: k}, (_, j) => j).every((j) => same(i + j, i + n * k + j))) n++;
      if (n >= LOOP_MIN) fold = {k, n};
    }
    if (!fold) { out.push(rows[i++]); continue; }
    const loop = rows.slice(i, i + (fold.n - 1) * fold.k);
    out.push({loop, times: fold.n - 1, names: loop.slice(0, fold.k).map((r) => r.s.state)});
    i += loop.length;
  }
  return out;
}

// The improve loop's verdict, read with its verdict run page's reader (v.says), so both pages say the same
function verdictSection(v) {
  const says = isObj(v.says) ? v.says : null;
  const t = says ? resultTable("gpu", says)[1] : null;
  const body = says ? [...leadNotes(says), t, ...resultNotes(says)] : [];
  return section("Verdict", {id: "exec-verdict", note: mask(v.run), tools: [v.confidential ? confTag() : null]},
    body.some(Boolean) ? body : h("p", {class: "empty-text", text: "Not yet: the loop writes verdict.json after the trained AlpaSim run."}));
}
// The improve loop's steps in words (scripts/run_catalog.py pipeline_children)
const STEP_SAY = {nurec: "NuRec rebuilds the scene", "alpasim-base": "The baseline driver drives the scenes",
  alpagym: "AlpaGym trains the driver", "alpasim-trained": "The trained driver drives the same scenes",
  verdict: "The verdict compares the two drives"};

const execErr = (x) => (x.error ? maskErr(`${x.error}: ${x.cause || ""}`).replace(/:\s*$/, "") : "");

async function viewExec(arn) {
  const x = await api("/api/execution", {arn});
  const def = await machineDef(x.machine);
  const lit = litStates(x, def);   // the same lamps as the graph
  const machine = x.machine.replace(/-state-machine-arn$/, "");
  const running = stateOf(x.status) === "running", isFailed = stateOf(x.status) === "failed";
  const st = stageOfMachine(x.machine);
  const stage = st && CONFIG.steps.find((s) => s.id === st);
  markStation(st);
  // The run folder: from the server's run, else the stage's runs_dir in the launch table
  const sm = /^(.+)-stage-state-machine-arn$/.exec(x.machine);
  const ls = sm && CONFIG.launch && CONFIG.launch.stages[sm[1]];
  const dir = x.run ? x.run.dir : ls ? ls.runs_dir : null;
  const err = execErr(x);
  // Where the failure is: the run, else a failed child run (its log stays in S3; Batch drops a job after about 7
  // days), else the failed child execution, else the Batch job
  const badState = x.states.findLast((s) => s.error) || null;
  const kid = (x.children || []).find((c) => c.status && stateOf(c.status) === "failed");
  const child = x.child_arn || ((x.states.findLast((s) => s.error && s.error.execution_arn) || {}).error || {}).execution_arn;
  const jid = x.job_id || ((x.states.findLast((s) => s.error && s.error.job_id) || {}).error || {}).job_id;
  // Why: the server's fix for a known error, else the error without its codes, else the failed state's error
  const fix = x.fix || null;
  const p = plainWhy(err || (badState ? [badState.error.error, badState.error.cause].filter(Boolean).join(": ") : ""));
  const who = badState ? badState.state : "The execution";
  const said = fix && fix.why ? `${who} ${fix.why}.` : p.say ? `The execution failed${badState ? ` at ${badState.state}` : ""}: ${p.say}.`
    : err ? `${err.split(/(?<=[.!?])\s/)[0].replace(/:\s*$/, "")}.` : badState ? `The execution failed at ${badState.state}.` : "";
  const od = x.run && x.run.overdue ? x.run : null;
  // Only the last word and the ⓘ stay together, so a phone keeps the ⓘ on the page
  const stop = od && od.dir && (od.run_id || od.id) ? cli(`runs cancel ${od.dir}/${od.run_id || od.id}`) : null;
  const odNote = od ? note("warn", `Past the ${limitText(od.limit_min)} limit for ${/^[AEIOU]/.test(stageWord(od.dir)) ? "an" : "a"} ${stageWord(od.dir)} run, so it may be `,
    h("span", {class: "nowrap"}, "stuck. ", infoButton("About the time limit", limitAbout)),
    stop ? (x.console ? " Stop it in the Step Functions console (link above), or with this command:" : " Stop it with this command:")
      : x.console ? " Stop it in the Step Functions console (link above)."
      : " Check it in the Step Functions console.",
    stop ? h("div", {class: "cmds"}, copyCmd(stop)) : null) : null;
  if (odNote) odNote.id = "exec-overdue";
  // The head says that a state failed, so that Running does not read as all well
  const stepFailed = running && badState ? `${badState.state} failed, but the execution still runs.` : "";
  const noRun = !x.run && dir && !running ? note("", [`No run folder: this execution stopped before its runner wrote the run folder of `,
    code(x.name), `, so there is no run page, log or lineage.`]) : null;
  const unstarted = (x.children || []).filter((c) => c.unstarted && c.cancel_cmd);
  const where = x.run ? link(runHref(x.run.b, x.run.dir, x.run.id), "its run", "quiet-link")
    : kid ? link(runHref("gpu", kid.dir, kid.run_id), `the failed ${kid.step || "run"} ${kid.run_id}`, "quiet-link")
      : child ? link(`#/exec/${enc(child)}`, "the failed execution", "quiet-link") : jid ? link(`#/job/${enc(jid)}`, "its Batch job", "quiet-link") : null;
  const fixEls = fix ? [...(fix.links || []).map(([t, href]) => h("a", {href, class: "quiet-link", target: "_blank", rel: "noopener noreferrer"}, t, extMark())),
    ...(fix.docs || []).map((d) => code(d))].flatMap((e, i) => [i ? " · " : "", e]) : [];
  const steps = isFailed ? [where ? {say: "Open where it failed:", el: where} : null,
    fix ? {say: fix.text || "Fix it:", cmds: fix.commands || [], el: fixEls.length ? h("span", {}, fixEls) : null} : null,
    ...unstarted.map((c) => ({say: `Close the record of ${c.step || c.dir} ${c.run_id}, which will not start, as cancelled.`,
      cmds: [c.cancel_cmd]})),
    x.again ? {say: "Then run the loop again with the same input.", cmds: [x.again]}
      : x.again_note ? {say: maskErr(x.again_note)} : null] : [];
  const took = between(x.started, x.stopped) || (running ? soFar(x.started) : "");
  const lead = isFailed ? h("p", {class: "fix-lead"}, `${statusPill(x.status).textContent} `, x.stopped ? [whenEl(x.stopped), ` (${ago(x.stopped)})`] : null,
    badState ? ` at ${badState.state}` : "", took ? `, after ${took}` : "", ".") : null;
  const fail = isFailed ? fixSection({...FAIL_BLOCK, id: "exec-fail"},
    [lead, said ? h("p", {class: "fix-why", text: said}) : null], steps, null) : null;
  // Copy copies the text as the server masked it
  const input = pretty(".json", x.input || "");
  const params = input ? h("details", {class: "disclosure record", id: "exec-params", "data-key": "exec-params"},
    h("summary", {}, h("span", {class: "record-title", text: "Parameters"}), h("span", {class: "record-hint", text: "Execution input"})),
    h("div", {class: "params-tools"}, copyButton(input, "Copy", "Copy the execution input")),
    h("pre", {class: "exec-input", text: mask(input)})) : null;
  // The child runs: the run IDs of its input, or the ones that the runner Lambda derived. An allocated child whose
  // pipeline ended will not start
  const noFolder = running ? "No folder yet" : "No folder";
  const says = x.verdict && isObj(x.verdict.says) && x.verdict.says.verdict ? x.verdict.says : null;
  const gave = (c) => (c.dir === "improve" && says ? {kind: says.status.kind, word: says.headline || says.status.word}
    : isObj(c.result) ? c.result : null);
  const stepSaid = (c) => (STEP_SAY[c.step] ? [h("span", {text: STEP_SAY[c.step]}), h("span", {class: "cell-sub", text: c.step})]
    : c.step || "");
  const kids = (x.children || []).length ? section("Child runs", {id: "exec-children", count: x.children.length,
    note: x.pipeline_id ? `Pipeline ${x.pipeline_id}` : null},
  runTable(x.children, [{t: "Status", shrink: true, cell: (c) => (c.unstarted ? status("stopped", "Will not start")
    : c.status ? runLamp(c.status, gave(c), true) : status("idle", noFolder))},
    {t: "Step", cell: stepSaid},
    (x.children || []).some(gave) ? {t: "Result", grow: true, cls: "result-col wrap", cell: (c) => (gave(c)
      ? h("td", {class: "result-cell"}, resultLine(besideLamp(c.status, gave(c)))) : dash())} : null,
    {...runCol.id("Run", (c) => runHref("gpu", c.dir, c.run_id), (c) => c.run_id), shrink: true}].filter(Boolean),
  null, {stack: "over"})[1]) : null;
  const verdict = x.verdict ? verdictSection(x.verdict) : null;
  const nStates = new Set(x.states.map((s) => s.state)).size, all = def && def.States ? countStates(def) : null;
  const states = running || isFailed ? section("Step Functions states", {id: "exec-states"}, statesTable(x, lit))
    : h("details", {class: "disclosure record", id: "exec-states", "data-key": "exec-states"},
      h("summary", {}, h("span", {class: "record-title", text: "Step Functions states"}),
        h("span", {class: "record-hint", text: `${all ? `${nStates} of ${all}` : nStates} entered`})), statesTable(x, lit));
  const now = running ? [...lit].filter(([, v]) => v === "running" || v === "retrying") : [];
  const entered = (k) => (x.states.findLast((s) => s.state === k) || {}).entered;
  const progress = now.length ? h("p", {class: "head-line"}, "Now: ", now.flatMap(([k, v], i) => [i ? "; " : "", code(k),
    v === "retrying" ? ", retrying" : "", entered(k) ? ` for ${soFar(entered(k)).replace(/ so far$/, "")}` : ""]),
  all ? ` · ${nStates} of ${all} states` : "") : null;
  const waits = running ? retryWaits(x, lit).map((w) => h("p", {class: "head-line"}, h("span", {class: "clamp-2", title: w, text: w}))) : [];
  const execLamp = statusPill(x.status, true);
  if (said && isFailed) whyOn(execLamp, said, "exec-head-why");
  // An improve loop has two lamps (it ran all its steps; its verdict): the line says which is which, so that Succeeded
  // beside Did not pass reads as meant
  const loopSays = says && stateOf(x.status) === "ok" ? says : null;
  const loopLine = loopSays ? `${statusPill(x.status).textContent}: the loop ran all ${x.children.length} steps. Its ` +
    `answer is the verdict: ${String(loopSays.status.word).toLowerCase()}.` : null;
  render(crumbs(...[["Overview", "#/"], stage ? stepCrumb(stage) : [machine],
    dir ? [`${stageWord(dir)} runs`, `#/dir/gpu/${enc(dir)}`] : null, ["Execution"]].filter(Boolean)),
  pageHeader(`${dir ? stageWord(dir) : machineLabel(x.machine)} execution`, {explain: "page:exec",
    sub: [h("span", {class: "head-id-copy"}, h("code", {class: "head-id", text: x.name}), copyButton(x.name, "Copy", "Copy the execution name"))],
    status: [lampGroup("Execution", execLamp), loopSays ? lampGroup("Verdict", status(lookKind(loopSays.status.kind),
      mask(loopSays.status.word), {lg: true})) : null, overdueLamp(od || {})], label: "Execution actions",
    // a failed one has no line: What went wrong is right under the head
    context: stepFailed ? h("button", {type: "button", class: "quiet context-jump",
      title: stepFailed, onclick: () => jumpTo("exec-states")}, h("span", {class: "clamp-2", text: stepFailed})) : loopLine,
    lines: [timesLine(x.started, x.stopped, took), progress, ...waits],
    actions: [x.run ? link(runHref(x.run.b, x.run.dir, x.run.id), "Open run", "btn primary")
      : kid ? link(runHref("gpu", kid.dir, kid.run_id), `Open the failed ${kid.step || "run"}`, "btn primary") : null,
    child ? link(`#/exec/${enc(child)}`, "Open the failed execution", x.run || kid ? "btn" : "btn primary") : null,
    jid ? link(`#/job/${enc(jid)}`, "Open job", x.run || kid || child ? "btn" : "btn primary") : null,
    // the plan line, without --yes
    x.again ? copyButton(x.again, "Copy CLI command", "Copy the CLI command that runs this loop again with the same input")
      : null],
    links: [x.console ? ext(x.console, "Step Functions console") : null]}),
  noRun, odNote, ...(isFailed ? [fail, kids, states, params, verdict] : [verdict, kids, states, params]));
  renderDetail(
    factsPanel("Execution facts", [["State machine", smWords(x.machine)],
      // a loop enters a state again, so the entries are a count apart
      ["States entered", `${all ? `${nStates} of ${all}` : String(nStates)}${x.states.length > nStates ? ` · ${x.states.length} entries` : ""}`],
      ["Child runs", (x.children || []).length ? String(x.children.length) : null]]),
    // the console link at the top opens the same execution
    dgroup("Execution", {info: sfnAbout}, sfnSlot([x.machine], x, `Step Functions graph for ${x.name}`, null, !!x.console)));
  if (running) again(15000);
}

// withFlags adds only the GPU region
const lakeRegion = () => (CONFIG.src_region && CONFIG.src_region !== CONFIG.region ? ` --src-region ${CONFIG.src_region}` : "");

async function viewDrive(name) {
  // The board and state come from the Overview's read, the files and verdicts from /api/drive
  const [d, ov] = await Promise.all([api("/api/drive", {name}), api("/api/overview").catch(() => null)]);
  const row = ((ov && ov.drive_rows && ov.drive_rows.drives) || []).find((x) => x.name === name) || null;
  const s1 = CONFIG.steps[0];
  const file = (f) => String(f.name || "").split("/").pop();
  // A drive with a catalogue record has raw/ to extracted/ in the restricted bucket (only the ingest jobs read its
  // payloads); a drive copied into the data lake outside pai data upload has them there
  const pl = d.places;
  const restricted = pl.raw[0] === "restricted";
  const place = (t) => monoLink(`#/browse/${pl[t][0]}/${enc(pl[t][1])}`, pl[t][1]);
  // No original gets a Play: in the restricted bucket it is a payload, and a drive copied in outside pai data upload
  // has no read deny (pai preflight fails until it is deleted)
  const rows = d.files.map((f) => [fitName(f.name, f.raw ? f.raw.key : f.qc_key || f.name), f.raw ? size(f.raw.size)
    : h("span", {class: "missing", title: "A camera that the recording job passed: its video is in extracted/, not raw/", text: "—"}),
  f.qc ? statusPill(f.qc) : status("idle", "Pending"),
  h("span", {class: "cell-row"}, keep([
    f.qc ? viewButton(pl.validated[0], f.qc_key, "text", {label: "Report", aria: `QC report for ${file(f)}`}) : null,
    f.anonymised_key ? viewButton(pl.anonymised[0], f.anonymised_key, "video", {label: "Play blurred", aria: `Play blurred ${file(f)}`}) : null,
    f.clips_prefix ? h("a", {href: `#/browse/${pl.clips[0]}/${enc(f.clips_prefix)}`, class: "btn small",
      "aria-label": `Browse clips of ${file(f)}`}, "Browse clips") : null]))]);
  const v = d.recording_verdict;
  const decoding = v && stateOf(v.verdict) === "running";
  const extracted = () => place("extracted");
  // A restricted drive's extraction run is a ULID with its own folder; a copied drive's run is its Batch job ID
  const runOf = (id) => (restricted && /^[0-7][0-9a-hjkmnp-tv-z]{25}$/.test(id)
    ? monoLink(`#/browse/restricted/${enc(`${pl.extracted[1]}run_id=${id}/`)}`, id)
    : /^[A-Za-z0-9-]{1,64}$/.test(id) ? monoLink(`#/job/${enc(id)}`, id) : code(id));
  // The mask, as the text can hold AWS errors
  const lines = (xs) => ((xs || []).length ? h("ul", {class: "plain-list"}, xs.map((x) => h("li", {text: maskErr(x)}))) : null);
  const ncore = !v || decoding ? null : v.ncore_ready
    ? nextCmd(`Ready. Convert a window to NCore (a billed job, [stages.recordings] enabled = true).`, cli(`data ncore --drive ${name}`))
    : (v.ncore_blockers || []).length ? lines(v.ncore_blockers) : null;
  const cameras = d.files.filter((f) => !f.raw).length;
  // Its runs in the restricted bucket and the ncore-<drive> jobs without output yet
  const conv = d.ncore_runs || [];
  const span = (x) => (x.start_s !== null && x.start_s !== undefined && x.duration_s
    ? `${x.start_s}–${Number(x.start_s) + Number(x.duration_s)} s` : null);
  const earlier = (x) => v && v.run && x.recording_run && x.recording_run !== v.run;
  const convCols = [runCol.status(), runCol.id("Run", (x) => (x.run_id ? runHref(x.b || "lake", "ncore", x.run_id) : `#/job/${enc(x.job_id)}`),
    (x) => x.run_id || x.job_id),
  // On a narrow panel the sequence goes under the window, so the start time is not cut
  {t: "Window", cls: "soft", grow: true, cell: (x) => [span(x) ? h("span", {}, span(x), earlier(x) ? h("span", {class: "reason", text: " from an earlier extraction"}) : null,
    x.exported ? h("span", {class: "reason"}, " · in the ", bucketFact("gpu") || "artifacts bucket") : null)
    : x.run_id ? dash() : none("No record yet"), x.sequence_id ? h("span", {class: "cell-sub narrow-only"}, code(mask(x.sequence_id))) : null]},
  {t: "Sequence", cls: "narrow-hide", cell: (x) => (x.sequence_id ? code(mask(x.sequence_id)) : dash())}, runCol.when((x) => whenCell(x.time))];
  const convTable = conv.length ? runTable(conv, convCols, null, {stack: "over"})[1] : null;
  const convSection = conv.length || d.ncore_error ? section("NCore conversions", {count: conv.length,
    info: `Each ${cli("data ncore")} run of this drive: its window (--start-s and --duration-s, seconds after the drive's time base; ` +
      `after the first pose for a drive copied into the data lake outside ${cli("data upload")}), its status (Succeeded means ` +
      "its checks passed), whether data " +
      "ncore-export copied it to the artifacts bucket, and its run page with the checks, the projection images of the " +
      "copy and the export command. A job that has not written its checks yet links to its Batch job."},
  convTable, convTable ? capRows(convTable, conv.length, `drive|${name}|ncore`, "conversions", CONV_ROWS) : null,
  d.ncore_error ? note("warn", maskErr(sentence(`Could not read the NCore conversions: ${d.ncore_error}`))) : null) : null;
  // An unknown name: not an empty drive with folders made from the name
  if (!row && !d.files.length && !d.recordings.length && !conv.length && !v) {
    render(crumbs(["Overview", "#/"], stepCrumb(s1), [`Drive ${name}`]), pageHeader(`Drive ${name}`, {status: status("unknown", "Not found")}),
      empty(`No drive ${name} in the data lake.`, h("div", {class: "actions"}, link(`#/step/${s1.id}`, "Open the drives", "btn"))));
    renderDetail();
    return;
  }
  // The drive's clip index, else a cut camera's window folder (a copied drive has none: Browse clips in its row)
  const clipsAt = [d.clips_prefix, ...d.files.map((f) => f.clips_prefix)].find((p) => p && CLIP_WINDOW.test(p)) || null;
  // The blurred copies, as an original never plays
  const anon = d.files.filter((f) => f.anonymised_key).map((f) => ({b: pl.anonymised[0], key: f.anonymised_key,
    cam: (camAt(f.anonymised_key) || {}).cam}));
  const blurred = camsOf(anon) || (anon.length ? [anon[0]] : null);
  // A replaced drive (state.by: a newer drive with the same files is Ready) shows the failure it had (state.was),
  // without How to fix
  const fix = driveFix(row);
  const st = row && row.state ? row.state : {};
  const by = st.by || null, failure = by ? st.was || {} : st;
  const checkFailed = !!fix && fix.st.box.id === "extracted";
  // a step whose check ran and said no (a FAIL verdict, a quarantine) did not pass; a job that did not complete failed
  const ended = fix && fix.st.box.state === "negative" ? `${checkFailed ? "Check" : fix.st.box.word} did not pass`
    : checkFailed ? "Check failed" : "Failed";
  const job = fix ? fix.st.box.job : null;
  const runLink = fix && failure.run ? runOf(failure.run) : null;
  const verdictKey = checkFailed && failure.run && restricted ? `${pl.extracted[1]}run_id=${failure.run}/verdict.json` : null;
  const byLink = by ? monoLink(`#/drive/${enc(by.name)}`, by.name) : null;
  const lead = fix ? h("div", {class: "readouts drive-when"},
    readout("Uploaded", row.ingested ? whenEl(row.ingested) : dash(), ago(row.ingested)),
    readout(ended, failure.at ? whenEl(failure.at) : dash(), ago(failure.at)),
    by ? readout("Uploaded again as", byLink, by.at ? `${by.check ? "passed" : "came in"} ${ago(by.at)}` : null) : null,
    runLink ? readout(checkFailed ? "Check run" : "Run", runLink) : null,
    job ? readout("Job", monoLink(`#/job/${enc(job.id)}`, job.id), fix.st.cam ? `${fix.st.box.word} of ${fix.st.cam}` : fix.st.box.word)
      : null) : null;
  const recorded = fix && fix.raw ? [by && reasonWords(fix.raw) ? `${reasonWords(fix.raw)} ` : null,
    "Recorded reason: ", code(fix.raw), verdictKey ? [", in the check run's ", viewButton(pl.extracted[0],
      verdictKey, "text", {label: "verdict", cls: "quiet ov-rig", aria: `The verdict of check run ${failure.run}`})]
      : null, "."] : null;
  const fixOpts = {run: runLink && checkFailed ? runOf(failure.run) : null, recorded, cmds: d.fix_cmds};
  const context = !row ? null : by ? h("span", {class: "ov-why"}, "Uploaded again as ", monoLink(`#/drive/${enc(by.name)}`, by.name),
    by.check ? `, which passed its recording check${by.at ? ` ${ago(by.at)}` : ""}` : "", " and is Ready. Nothing to fix here.")
    : whyLine(row, false);
  // A drive without a record says what that blocks at the head, not only in an ⓘ
  const noRecord = !row && !restricted;
  const noRecordSay = noRecord ? `It was copied into the data lake outside ${cli("data upload")}, so ` +
    `${cli("preflight")} fails until you upload it again with ${cli("data upload")}.` : null;
  // A recording drive has camera videos only after a PASS
  const recDrive = row ? row.kind === "recording" : d.recordings.length > 0;
  // After a failed check the lead has its verdict, run and reasons
  const sensorFacts = [checkFailed ? null : v ? [decoding ? "Decode" : "Verdict", decoding ? status("running", "Decoding")
    : v.verdict === "FAIL" ? status("negative", "Did not pass") : statusPill(v.verdict)]
    : ["Decode", none("Not decoded yet")],
  ["Run", !checkFailed && v && v.run ? runOf(v.run) : null],
  // the newest PASS extraction, which data ncore takes
  ["Current", v && v.current && v.current !== v.run ? runOf(v.current) : null],
  ["Reasons", v && !checkFailed ? lines(v.reasons) : null], ["Warnings", v ? lines(v.warnings) : null],
  ["NCore", ncore]].filter((p) => p && p[1] !== null && p[1] !== undefined && p[1] !== "");
  // A replaced drive's board is history, in What this upload holds
  const board = (o) => h("div", {class: "drive-flow"}, boardTable([row], o),
    h("div", {class: "drive-flow-info"}, infoButton("What the marks mean", ...boardMarks())));
  const here = row && row.flow && !by ? board({state: true, here: true}) : null;
  const holds = [row && row.flow && by ? board({state: false}) : null,
    blurred ? driveCams(name, blurred) : null,
    clipsAt ? clipPreview(clipsAt, "Clips", {id: "drive-clips"}) : null,
    driveJobs(name),
    (recDrive || d.imported) && !d.files.length ? null : section(recDrive ? "Camera videos" : "Recordings", {count: d.files.length, info: (restricted
      ? "The uploads are in the restricted bucket, whose policy lets only the ingest jobs read them, so the original does not play. "
      : `This drive was copied into the data lake outside ${cli("data upload")}. The data lake does not deny reads of its ` +
        `raw/, so ${cli("preflight")} ` +
        `fails until it is deleted: upload it again with ${cli("data upload")}. `) +
      "The QC report, the blurred copy and the clips are readable. A row marked camera is a camera that the recording job " +
      "passed: its video is in extracted/, not in raw/."},
    d.files.length ? table(["Recording", {t: "Size", num: true}, "QC", {t: "", rest: true}], rows)
      : h("p", {class: "empty-text", text: "No .mp4 files in this drive."})),
    d.recordings.length || v ? section("Sensor recordings", {count: d.recordings.length},
      sensorFacts.length ? kv(sensorFacts) : null,
      // the probe reads the file's topics, not the recording check's result
      d.recordings.length ? h("div", {class: sensorFacts.length ? "after-kv" : null}, table(["Recording", {t: "Size", num: true}, "Probe",
        {t: "Uploaded", title: "In UTC"}, {t: "", rest: true}],
        d.recordings.map((o) => [keyName(o.key, pl.raw[1]), size(o.size),
          !o.manifest_key ? status("idle", "Pending") : o.manifest_key.startsWith(pl.quarantine[1]) ? statusPill("FAIL")
            : o.manifest_key.startsWith(pl.validated[1]) ? statusPill("PASS") : status("ok", "Probed"), utcCell(o.modified),
          o.manifest_key ? viewButton(pl.validated[0], o.manifest_key, "text", {label: "Manifest", aria: `Manifest of ${o.key.split("/").pop()}`})
            : ""]), {stack: "over"}))
        : null) : "", convSection];
  render(crumbs(["Overview", "#/"], stepCrumb(s1), [`Drive ${name}`]),
    pageHeader(`Drive ${name}`, {explain: "page:drive", status: here ? null : st.kind ? status(st.kind, st.word) : noRecord ? status("caution", "No drive record") : null,
      context: here ? null : context || noRecordSay,
      actions: by ? link(`#/drive/${enc(by.name)}`, "Open the new drive", "btn primary") : null}),
    here, lead, by && recorded ? h("p", {class: "fix-recorded drive-was"}, recorded) : howToFix(row, fixOpts),
    by ? h("details", {class: "disclosure drive-held", "data-key": "drive-held"}, h("summary", {text: "What this upload holds"}), ...keep(holds))
      : holds,
    // without the lines of How to fix
    commandsSection([["Everything that came from this drive (read only)", cli(`data find ${name}${lakeRegion()}`)],
      splitJobs(d),
      // a replaced drive's copy is not needed; the erase is a plan line
      by ? ["Erase this replaced drive (an erase cannot be undone)", cli(`data erase ${name}${lakeRegion()}`)] : null],
    {skip: fixCmds(row, fixOpts).map(([, c]) => c)}));
  const passed = d.files.filter((f) => stateOf(f.qc) === "ok").length, held = d.files.filter((f) => f.qc === "FAIL").length;
  // QC's folders only for a drive with videos (an imported scene has none)
  const folder = (t, text) => h("a", {href: `#/browse/${pl[t][0]}/${enc(pl[t][1])}`, title: pl[t][1]}, text);
  const held1 = (t, n, none) => (n ? folder(t, plural(n, "video")) : d.files.length ? none : null);
  renderDetail(factsPanel("Drive facts", [
    ["Where", bucketName(pl.raw[0])],
    ["Source", d.source ? code(mask(d.source)) : null],
    // the folder that the import job wrote
    ["Scene", d.imported && d.imported.scene ? (pl.clips ? monoLink(`#/browse/${pl.clips[0]}/${enc(pl.clips[1])}`, mask(d.imported.scene))
      : code(mask(d.imported.scene))) : null],
    ["Uploaded", row && row.ingested ? whenEl(row.ingested) : null],
    ["Same files as", by ? monoLink(`#/drive/${enc(by.name)}`, by.name) : null],
    ["Rig", row ? rigPart(row) : null],
    ["Recordings", d.imported && !d.files.length ? null : h("span", {class: "fact-copy"}, place("raw"),
      d.uri ? copyButton(d.uri, "Copy S3 URI", `Copy the S3 URI of ${pl.raw[1]}`) : null)],
    ["Videos", d.files.length ? `${plural(d.files.length, "video")}, ${passed} passed QC and ${held} quarantined`
      : recDrive || d.imported ? null : "None"],
    ["Cameras", cameras ? `${cameras} from the recording job` : null],
    // clips.json once split cut every camera; until then the passed cameras without a done record
    ["Clips", d.clips_index ? viewButton(pl.clips[0], d.clips_index, "text", {label: "clips.json", aria: `Clip index of drive ${name}`})
      : (d.split_incomplete || []).length ? h("span", {}, `Split incomplete: ${d.split_incomplete.map(mask).join(", ")}. `,
        "It waits for an earlier job, still runs, or failed: ", h("button", {type: "button", class: "quiet inline-link", onclick: () => jumpTo("page-cmds")}, "Commands"),
        " has the line that lists the jobs.") : null],
    ["Decoded", v ? extracted() : null]]),
  // after a failed recording check the later steps write nothing
  checkFailed ? null : factsPanel("Where things go", [["Passed QC", held1("validated", passed, "None")],
    ["Quarantined", held1("quarantine", held, "None")], ["Blurred copy", held1("anonymised", anon.length, "None yet")],
    ["Clips", folder("clips", "Open")],
    ["NCore", pl.ncore ? folder("ncore", "Open") : h("a", {href: "#/dir/lake/ncore", title: "runs/stage=ncore/"}, "Open")]]));
}
// The newest 5, so running and failed ones stay in sight under the head
const CONV_ROWS = 5;
// Kept across a redraw (router.js keepMedia), so a playing video goes on
function driveCams(name, set) {
  const many = set.length > 1, one = (y) => (y.cam ? camName(y.cam) : "this drive's video");
  const p = camPlayer({word: "blurred video", aria: (y) => (y.cam ? `Blurred video of ${one(y)}` : "This drive's blurred video")});
  p.show(set[0], many ? set : null);
  const sec = section(many ? "Cameras" : "Camera", {id: "drive-cameras", count: many ? set.length : null,
    note: many ? "Blurred copies" : `Blurred copy of ${one(set[0])}`,
    info: many ? "The blurred copy of each camera of this drive (the original does not play). Choose cameras, or All " +
      "cameras, to play them side by side in step, with one Play, time and speed."
      : "The blurred copy of this drive's camera (the original does not play)."}, p.fig);
  sec.dataset.keep = `drive-cams|${name}|${set.map((m) => m.key).join(",")}`;
  return sec;
}

// A data lake key opens its drive, else its folder; another key gives null (plain text)
const LAKE_KEY = /^(raw|validated|quarantine|anonymised|clips|extracted)\/[^\s]+$/;
// For a result file's Read button
const FILE_WORD = {"run.json": "the run record", "gates.json": "the gate checks", "gate.json": "the gate record",
  "checks.json": "the checks", "cycle.json": "the cycle record", "render.json": "the render record",
  "rollout-facts.json": "the rollout facts", "search_result.json": "the search result", "result.json": "the result",
  "summary.json": "the summary", "manifest.json": "the manifest", "metrics.json": "the metrics",
  "preparation_stats.json": "the preparation counts", "results-summary.json": "the results summary",
  "outputs/trainer_state.json": "the training state", "trainer_state.json": "the training state",
  "outputs/comparison.json": "the checkpoint comparison", "comparison.json": "the checkpoint comparison",
  "alpagym.log": "the training log", "alpamayo-export.log": "the export log", "export.log": "the export log",
  "tags.json": "the tags", "captions.json": "the captions", "tracks.json": "the tracks", "validation.json": "the validation",
  "verdict.json": "the verdict", "scenario.json": "the compiled scenario", "failures.json": "the failures",
  "runs.json": "the launches"};
const DRIVE_KEY = /^(?:raw|validated|quarantine|extracted|ncore|anonymised|clips)\/source=[a-z0-9][a-z0-9-]{1,31}\/drive_id=([a-z0-9][a-z0-9-]{2,62})\//;
function lakeHref(key) {
  const k = String(key || "");
  if (!LAKE_KEY.test(k) || k.includes("..")) return null;
  const m = DRIVE_KEY.exec(k) || /^raw\/([A-Za-z0-9._-]{1,128})\//.exec(k);
  return m ? `#/drive/${enc(m[1])}` : `#/browse/lake/${enc(k.slice(0, k.lastIndexOf("/") + 1))}`;
}

// The Ingest station's jobs of the last 7 days whose input names the drive
function driveJobs(name) {
  const slot = h("div", {class: "drive-jobs"});
  const mine = (j) => typeof j.input === "string" && j.input.split("/").some((x) => x === name || x === `drive_id=${name}`);
  api("/api/step", {id: "ingest"}).then((s) => {
    const jobs = (s && s.jobs || []).filter(mine);
    if (!jobs.length || !slot.isConnected) return;
    const [f, t] = jobsTable([...jobs].reverse());
    const nFailed = jobs.filter((j) => stateOf(j.status) === "failed").length;
    slot.replaceChildren(h("details", {class: "disclosure", id: "drive-jobs", "data-key": "drive-jobs",
      ontoggle: (ev) => { if (ev.target.open) fitIds(ev.target); }},
    h("summary", {}, h("span", {class: "record-title", text: "Batch jobs"}), h("span", {class: "count", text: String(jobs.length)}),
      nFailed ? h("span", {class: "record-hint", text: `${nFailed} failed`}) : null),
    h("div", {class: "disclosure-bar"}, infoButton("About batch jobs", "The ingest jobs of this drive of the last 7 days, in " +
      "the order they ran."), f), t));
  }).catch(() => null);
  return slot;
}
// A Batch job page's commands: only an ID and a drive name in the forms that a shell keeps as one word
const jobCmds = (id, drive) => [
  /^[A-Za-z0-9-]{1,64}(?::[0-9]{1,5})?$/.test(id || "") ? ["The job in a terminal: its status, log and environment",
    cli(`runs job ${id}${lakeRegion()}`)] : null,
  /^[A-Za-z0-9._-]{1,128}$/.test(drive || "") ? ["The drive's state: the recording verdict and each file's stages",
    cli(`data status --drive ${drive}${lakeRegion()}`)] : null].filter(Boolean);
// A split that is not complete. Every queue: with anonymisation on, the split waits for the blurred copy
const splitJobs = (d) => ((d.split_incomplete || []).length && !d.clips_index
  ? ["The Batch jobs of the last 7 days: what the split waits for, or whether it runs or failed", cli(`runs jobs${lakeRegion()}`)] : null);

async function viewJob(id) {
  const j = await api("/api/job", {id});
  // A null kind matches every job of the queue
  const stage = CONFIG.steps.find((s) => s.queues.some(([q, k]) => q === j.queue && (k === null || k === j.kind)));
  const running = stateOf(j.status) === "running";
  const failedJob = stateOf(j.status) === "failed";
  markStation(stage && stage.id);
  const log = j.log_error ? note("warn", maskErr(sentence(j.log_error))) : j.log
    ? h("pre", {class: "log", text: mask(j.log), tabindex: 0, role: "region", "aria-label": "Log"})
    : h("p", {class: "empty-text", text: failedJob && !j.started
      ? "No log: the job never started (it waited for capacity, or failed before it began)." : "No log stream yet."});
  const hasExit = j.exit_code !== null && j.exit_code !== undefined;
  const silent = !j.reason && !j.container_reason;
  // What the job read tells apart the QC jobs, which all have the same name
  const inp = j.input;
  const inHref = inp ? (inp.key ? lakeHref(inp.key) : `#/drive/${enc(inp.drive)}`) : null;
  const read = inp ? h("span", {class: "job-input"}, "Read ", inHref ? monoLink(inHref, inp.key || `Drive ${inp.drive}`)
    : code(inp.key || inp.drive)) : null;
  const drive = inp ? inp.drive || (DRIVE_KEY.exec(String(inp.key || "")) || /^raw\/([A-Za-z0-9._-]{1,128})\//.exec(String(inp.key || "")) || [])[1] : null;
  const camera = inp && inp.key ? String(inp.key).split("/").pop().split(".")[0] || null : null;
  const kind = KIND_WORD[j.kind] || (j.kind ? String(j.kind) : "");
  const named = kind && (camera || drive);
  const title = named ? [cap(kind), camera && camera !== drive ? ` of ${camera}` : "", drive ? ` · drive ${drive}` : ""].join("") : j.name || id;
  // Only for a failed job, as a succeeded one has a reason too
  const raw = failedJob && j.reason ? maskErr(j.reason) : "";
  const say = raw ? reasonWords(raw) || (plainWhy(raw).say ? `${cap(plainWhy(raw).say)}.` : sentence(cap(raw))) : "";
  // The drive page's How to fix has the next steps
  const toDrive = drive ? h("a", {class: "ov-fix", href: `#/drive/${enc(drive)}`, text: "Open the drive"}) : null;
  const context = say ? h("span", {}, h("span", {class: "ov-why", title: raw, text: say}), toDrive)
    : failedJob && hasExit && silent ? h("span", {}, h("span", {class: "ov-why",
      text: `Exit ${j.exit_code}, and Batch gave no reason. The log is below.`}), toDrive) : null;
  // The page masks the account ID in a value, as the server removes only secrets
  const envValue = (e) => {
    const href = e.name === "NCORE_DRIVE" && inp && inp.drive === e.value ? `#/drive/${enc(e.value)}` : lakeHref(e.value);
    // links and Copy keep the value
    const shown = maskErr(e.shown ?? e.value);
    return href ? monoLink(href, shown) : code(shown);
  };
  const envText = j.environment.map((e) => `${e.name}=${e.value}`).join("\n");
  // A job that has not started counts its wait from its creation
  const took = j.started ? between(j.started, j.stopped) || (running ? soFar(j.started) : "")
    : running && j.created ? `Waiting ${dur((Date.now() - Date.parse(j.created)) / 1000)}` : "";
  render(crumbs(["Overview", "#/"], stepCrumb(stage), ["Batch job"]),
    pageHeader(title, {mono: !named, explain: "page:job", status: [statusPill(j.status, true), read], context, label: "Job actions",
      lines: [timesLine(j.started, j.stopped, took)],
      // the data lake run with this job ID as its run ID
      actions: [j.run ? link(runHref(j.run.b, j.run.dir, j.run.id), "Open run", "btn primary") : null],
      links: consoleLinks([ext(j.console.batch, "Batch console"), j.console.logs ? ext(j.console.logs, "CloudWatch log") : null])}),
    section("Log", {note: "Last 1000 events", cls: "log-section"}, log),
    j.environment.length ? h("details", {class: "disclosure record", "data-key": "job-env"},
      h("summary", {}, h("span", {class: "record-title", text: "Environment"}), h("span", {class: "record-hint",
        text: plural(j.environment.length, "variable")})),
      h("div", {class: "params-tools"}, copyButton(envText, "Copy all", "Copy all as KEY=VALUE lines")),
      kv(j.environment.map((e) => [code(e.name), envValue(e)]), "fit")) : "",
    // no rerun line for a job: the drive page's How to fix gives the next steps
    commandsSection(jobCmds(j.id || id, drive)));
  if (log.tagName === "PRE") log.scrollTop = log.scrollHeight;
  renderDetail(factsPanel("Job facts", [["Name", named && j.name ? code(j.name) : null],
    ["Batch job", h("span", {class: "fact-copy"}, code(id), copyButton(id, "Copy", "Copy the job ID"))],
    ["Created", j.created ? whenEl(j.created) : null], ["Started", !j.started && !running ? (hasExit ? "Not recorded" : "Never started") : null],
    ["Exit code", hasExit ? String(j.exit_code) : null],
    ["Container", j.container_reason ? maskErr(j.container_reason) : null],
    ["Log stream", j.log_stream ? code(j.log_stream) : null]]));
  if (running) again(15000);
}

// A bucket that the server did not name: its word and region as text
const bucketName = (b) => bucketFact(b) || `${bucketWord(b)}, ${b === "gpu" ? CONFIG.region : CONFIG.src_region}`;

// Copy copies the unmasked URI
const uriFact = (uri) => h("span", {class: "fact-copy"}, pathCode(mask(uri)), copyButton(uri, "Copy", "Copy S3 URI"));
const uriCopy = (uri) => (uri ? copyButton(uri, "Copy S3 URI", "Copy this folder's S3 URI") : null);

// The page of a clip window folder leads with its clips as cards (hits.js clipWindowSection)
const CLIP_WINDOW = /^clips\/source=[^/]+\/drive_id=[^/]+\/window=\d{1,4}s\/$/;
const CLIP_DIR = /^clips\/source=[^/]+\/drive_id=[^/]+\/window=\d{1,4}s\/clip=\d{6}\/$/;
// A folder with a drive's NCore sequence: the drive's original clips of the same seconds, per clip window
function originSection(o) {
  const lead = note("", "This folder holds the NCore sequence ", code(o.sequence), `: seconds ${o.start_s}–${o.end_s} of drive `,
    monoLink(`#/drive/${enc(o.drive)}`, o.drive), ".");
  const clipLink = (c) => link(`#/browse/lake/${enc(c.prefix)}`, `Clip ${c.clip} · ${c.start_s}–${c.end_s} s`);
  // All … first: after the clip links it would sit a phone screen down
  const rows = (o.windows || []).map((w) => [`${w.window} s clips`, h("span", {class: "links"},
    link(`#/browse/lake/${enc(w.prefix)}`, `All ${w.window} s clips of the drive`),
    ...(w.clips.length ? w.clips.map(clipLink) : [h("span", {class: "note-text", text: "None in these seconds"})]),
    w.more ? h("span", {class: "note-text", text: `${w.more} more`}) : null)]);
  // A read that failed is not a none
  return section("Original clips", {id: "browse-origin"}, lead,
    o.error ? note("warn", `Could not read the drive's clips: ${o.error}`)
    : !o.source ? note("", "The drive has no record in the data lake, so the page cannot find its clips.")
      : rows.length ? kv(rows, "fit")
        // only windows with a clips.json give links, so no cause is guessed
        : note("", "The data lake has no clips of this drive yet, so there are none to open."));
}
// A top folder: what it holds and what an empty one means. Built on each draw, as the CLI's name comes from the
// server's config (core/prefixes.py ALLOWED_PREFIXES)
const folderSays = (b, prefix) => {
  const runs = ["The folder of each run, by stage and day.", "No run wrote here yet."];
  return ({
    restricted: {
      "raw/": ["The uploaded recordings by source and drive, and the origins of staged public datasets.",
        `No drive is uploaded yet: ${cli("data upload")} puts each one here.`],
      "validated/": ["The check verdict of each uploaded file that passed: it starts its anonymise or split job.",
        "No uploaded file has passed its check yet."],
      "quarantine/": ["The check verdict of each uploaded file that failed its video or recording check: no GPU job " +
        "starts on it.", "No uploaded file failed its check."],
      "extracted/": ["Each recording's cameras, lidars and signals by extract run, with its verdict, rig and calibration.",
        "No recording is extracted yet."],
      "ncore/": ["The NCore sequences of each drive by conversion run, with their checks.",
        "No drive is converted to NCore yet."],
      "runs/": runs,
      "inventory/": ["The weekly S3 Inventory report: the storage class of each object.",
        "The first weekly report is not written yet."],
    },
    lake: {
      "anonymised/": ["The camera videos with faces and licence plates blurred, one current version for each drive.",
        "No video is blurred yet: the anonymise job writes here when [stages.anonymise] is on."],
      "clips/": ["Each drive's clips by window length, with their captions and tags.", "No drive is clipped yet."],
      "runs/": runs,
    },
    gpu: {
      "clips/": ["Copies of the data lake's clips under the same keys, for the GPU stages. They expire after a set " +
        "number of days.", `No clip is copied here yet: ${cli("data sync-clips")} copies a drive's clips.`],
      "ncore/": ["The NCore sequences that the GPU stages read: copies of each drive's conversion, and the " +
        "sequences of dataset imports.", `No sequence is here yet: ${cli("data sync-ncore")} copies a drive's.`],
      "runs/": runs,
      "datasets/": ["The versioned training and evaluation sets, and the compiled scenarios.", "No set is exported yet."],
      "registry/": ["The Flywheel registry: a record for each approved version of a component.",
        "No version is approved yet."],
    },
  }[b] || {})[prefix] || null;
};

// A drive's folder outside clips/: its title and crumbs in words (Drive d · NCore · Run 01m667ev… · Sequence)
const TOP_WORD = {raw: "Recordings", validated: "Check verdicts", quarantine: "Quarantine", extracted: "Extractions",
  ncore: "NCore", anonymised: "Blurred videos"};
const partWord = (x) => {
  const m = /^(source|drive_id|run_id)=(.+)$/.exec(x);
  if (!m) return TOP_WORD[x] || (/^[a-z]+$/.test(x) ? cap(x) : x);
  return m[1] === "source" ? `Source ${m[2]}` : m[1] === "drive_id" ? `Drive ${m[2]}`
    : `Run ${ULID.test(m[2]) ? `${m[2].slice(0, 8)}…` : m[2]}`;
};
async function viewBrowse(b, prefix) {
  const win = b === "lake" && CLIP_WINDOW.test(prefix);
  const [l, cw] = await Promise.all([api("/api/list", {b, prefix}),
    win ? api("/api/clips", {prefix}).catch((e) => ({error: e.message || String(e)})) : null]);
  const segs = prefix.split("/").filter(Boolean);
  // place: the server read the folder as a run (or a folder in it) or a stage's run list
  const pl = l.place || null;
  const runAt = pl && pl.kind === "run" ? pl.prefix.split("/").filter(Boolean).length - 1 : -1;
  const segHref = (i) => (i === 1 && pl ? `#/dir/${b}/${enc(pl.dir)}` : i === runAt ? runHref(b, pl.dir, pl.id)
    : `#/browse/${b}/${enc(segs.slice(0, i + 1).join("/") + "/")}`);
  const trail = segs.map((sgm, i) => [sgm, i < segs.length - 1 ? segHref(i) : null]);
  // The breadcrumb of a drive's clips starts at the drive, as Browse clips on the drive page leads here
  const dm = b === "lake" && segs[0] === "clips" ? DRIVE_KEY.exec(prefix) : null;
  const drive = dm ? dm[1] : null;
  const ingest = CONFIG.steps.find((x) => x.id === "ingest") || CONFIG.steps[0];
  const segWord = (x) => { const m = /^window=(\d+(?:\.\d+)?)s$/.exec(x); return m ? `${m[1]} s clips` : x; };
  const other = !drive && DRIVE_KEY.exec(prefix);
  const head = drive ? [["Overview", "#/"], stepCrumb(ingest), [`Drive ${drive}`, `#/drive/${enc(drive)}`],
    ["Clips", segs.length > 3 ? `#/browse/lake/${enc(`${segs.slice(0, 3).join("/")}/`)}` : null],
    ...trail.slice(3).map(([t, href]) => [segWord(t), href])]
    // a label: the server lists only the known top folders, not a bucket root
    : [["Overview", "#/"], [bucketWord(b), null, "label"], ...(other ? trail.map(([t, href]) => [partWord(t), href]) : trail)];
  const title = drive ? [`Drive ${drive}`, ...(segs.length > 3 ? segs.slice(3).map(segWord) : ["Clips"])].join(" · ")
    : other ? [`Drive ${other[1]}`, partWord(segs[0]), ...segs.slice(3).map(partWord)].join(" · ") : prefix;
  const open = pl && pl.kind === "run" ? link(runHref(b, pl.dir, pl.id), "Open run", "btn primary")
    : pl ? link(`#/dir/${b}/${enc(pl.dir)}`, "Open run list", "btn primary") : null;
  const folderOnly = !l.objects.length;
  const folders = l.prefixes.map((p) => [monoLink(`#/browse/${b}/${enc(p)}`, p.slice(prefix.length)), ...(folderOnly ? [] : ["", "", ""])]);
  const files = l.objects.map((o) => [keyName(o.key, prefix), size(o.size), timeEl(o.modified),
    viewButton(b, o.key, o.kind)]);
  const [f, t] = filterable(table([{t: "Name", grow: true}, ...(folderOnly ? [] : [{t: "Size", num: true}, "Modified",
    {t: "", act: true}])],
    [...folders, ...files]),
    folders.length + files.length, "Filter");
  const set = l.label_set ? labelSet(l.label_set) : null;
  const counted = l.truncated ? "First 2000" : folders.length + files.length
    ? `${plural(folders.length, "folder")} and ${plural(files.length, "file")}` : null;
  const says = folderSays(b, prefix);
  const listing = folders.length + files.length ? t : h("p", {class: "empty-text", text: says ? says[1] : "This folder is empty."});
  // With captions or clip cards, Play is there, so Contents starts closed
  const caps = (l.captions && !l.captions.unreadable) || (cw && !cw.error);
  const contents = caps ? h("details", {class: "disclosure contents", "data-key": "contents", id: "browse-contents"},
    h("summary", {}, h("span", {text: "Contents"}), h("span", {class: "note-text", text: counted})),
    f ? h("div", {class: "table-tools"}, f) : null, listing)
    : section("Contents", {id: "browse-contents", note: counted, tools: f}, listing);
  // A clip folder is the clip page (hits.js viewClip), unless that page cannot read it (no clips.json, a clip not in it)
  if (b === "lake" && CLIP_DIR.test(prefix)) {
    try {
      await viewClip([prefix], {after: [h("details", {class: "disclosure contents", "data-key": "contents", id: "browse-contents"},
        h("summary", {}, h("span", {text: "Contents"}), h("span", {class: "note-text", text: counted})),
        f ? h("div", {class: "table-tools"}, f) : null, listing)]});
      return;
    } catch (e) {
      if (e.status !== 400 && e.status !== 404) throw e;
    }
  }
  render(crumbs(...head),
    // an array context is not cut to 2 lines, so a phone shows a top folder's whole line
    pageHeader(title, {mono: !drive && !other, sub: drive || other ? pathCode(prefix) : null, context: says ? [says[0]] : null,
      label: "Folder actions", actions: [open,
        b === "gpu" && prefix === "runs/desktop/labels/" ? infoButton("About label sets", h("p", {}, prose("Label sets the GPU " +
          `workbench exported (pai-fiftyone labels-export). Open a set to copy it to datasets/labels/<set>/, which ` +
          `${cli("launch autolabel-train")} reads.`))) : null],
        links: [ext(l.console, "S3 console")]}),
    set ? set.section : null,
    l.origin ? originSection(l.origin) : null,
    cw && !cw.error ? clipWindowSection(b, prefix, cw) : cw ? note("warn", `Could not read the clips: ${cw.error}`) : null,
    l.captions ? captionsSection(b, l.captions) : null,
    contents);
  // The bucket is text unless the head has no S3 console link
  const rg = b === "gpu" ? CONFIG.region : CONFIG.src_region;
  renderDetail(factsPanel("Folder facts", [["Where", h("span", {class: "fact-copy"},
    (!l.console && bucketFact(b, prefix)) || h("span", {text: rg ? `${bucketWord(b)}, ${rg}` : bucketWord(b)}),
    l.uri ? copyButton(l.uri, "Copy S3 URI", `Copy ${mask(l.uri)}`) : null)], l.uri ? null : ["Prefix", code(prefix)]].filter(Boolean)));
}

// A caption is model output, so it goes in as text, never as HTML. play: a row's Play replaces the video in Output,
// else it opens the viewer. own: the run page's run, which it does not link
const CAPTION_ROWS = 15;
const heldCount = (c) => c.clips.filter((x) => x.withheld).length;
const captionsCount = (c) => (heldCount(c) ? `${c.clips.length - heldCount(c)} of ${c.clips.length}` : c.clips.length);
const heldAria = (x) => (x.withheld ? `, ${CAPTION_WITHHELD.toLowerCase()}` : "");
function captionsTable(b, c, key, rows, play, own) {
  const span = (x) => (x.start_s != null && x.end_s != null ? `${x.start_s}–${x.end_s} s${x.folder ? " of the clip" : ""}`
    : x.frames ? `frames ${x.frames[0]}–${x.frames[1]}` : "");
  const driveOf = (x) => (DRIVE_KEY.exec(x.folder || "") || [])[1];
  const drives = new Set(c.clips.map(driveOf).filter(Boolean));
  const clipOf = (x) => [drives.size > 1 ? driveOf(x) : null,
    ((/clip=(\d+)\/$/.exec(x.folder || "") || [])[1] || "").replace(/^(?=\d)/, "clip ")].filter(Boolean).join(" · ");
  const camOf = (x) => { const m = /^(.+)\.mp4$/.exec(x.name || ""); return m ? indexCamName(m[1], CONFIG.cameras || []) : x.name; };
  const page = (x) => (x.folder && own ? clipHref(x.key || `${x.folder}${x.name}`, {dir: "caption", id: own}) : null);
  const sub = (x) => [x.folder ? camOf(x) : "", span(x), x.source ? `from ${x.source.split("/").pop()}` : ""].filter(Boolean).join(" · ");
  const named = (x) => (page(x) ? h("a", {href: page(x), class: "caption-clip-link", "aria-label": mask(`Details of ${clipOf(x)}, ${camOf(x)}`)},
    mask(clipOf(x))) : fitName(x.name, x.key || x.name));
  const tagged = c.clips.some((x) => (x.tags || []).length || x.tags_withheld);
  const tagCell = (x) => (x.withheld ? dash()
    : x.tags_withheld ? status("caution", "Withheld by the text check")
      : (x.tags || []).length ? hitChips(x.tags, x.more, page(x), `${plural(x.more || 0, "more tag")} of ${clipOf(x)}: details`)
        : none("No tags"));
  // Withheld captions first, so Show all never hides a row that needs a look
  const order = [...c.clips].sort((p, q) => Number(!!q.withheld) - Number(!!p.withheld));
  const t = table([{t: "Clip", cls: "caption-clip"}, {t: "Caption", grow: true, cls: "wrap caption-cell"},
    ...(tagged ? [{t: "Tags", cls: "caption-tags-cell"}] : []), {t: "", shrink: true, act: true}],
  order.map((x) => [[named(x), sub(x) ? h("span", {class: "item-note"}, sub(x)) : null],
    x.caption ? (x.caption.length > 400 ? clampBox(x.caption, {lines: 4, name: `the caption of ${x.name}`}) : x.caption)
      : x.withheld ? [status("caution", CAPTION_WITHHELD), heldWhy(x, "item-note", own,
        [x.folder ? clipOf(x) : "", x.name].filter(Boolean).join(", "))] : none("No caption."),
    ...(tagged ? [tagCell(x)] : []),
    !x.key ? "" : play ? h("button", {type: "button", class: "small", "aria-label": `Play ${x.name} here${heldAria(x)}`, onclick: () => play(x)}, "Play")
      : viewButton(b, x.key, "video", {label: "Play", aria: `Play ${x.name}${heldAria(x)}`})]));
  t.classList.add("caption-table");
  // The Output player pairs a row with its video by key, not by place (the sort moves rows)
  [...t.querySelectorAll("tbody tr")].forEach((tr, i) => { if (order[i] && order[i].key) tr.dataset.key = order[i].key; });
  // One clip can have two or more caption windows, so the rows count as captions
  const [tools, el] = filterable(t, c.clips.length, "Filter captions");
  return [tools, el, capRows(el, c.clips.length, key, "captions", rows)];
}
// A model ID in words, the ID in its title; any other model ID is code, which breaks only after a "/"
const MODEL_OWNER = {nvidia: "NVIDIA"};
const modelWords = (id) => {
  const m = /^(?:[a-z]{2,4}\.)?anthropic\.claude-([a-z]+)-(\d{1,2})(?:-(\d{1,2}))?(?:-\d{8})?(?:-v\d+(?::\d+)?)?$/.exec(String(id || ""));
  if (m) return h("span", {title: id, text: `Claude ${cap(m[1])} ${m[2]}${m[3] ? `.${m[3]}` : ""} on Amazon Bedrock`});
  const hf = /^([\w.-]+)\/([\w.-]+)$/.exec(String(id || ""));
  return hf ? h("span", {title: id, text: (hf[1].toLowerCase() === "nvidia" && nvidiaModel(id))
    || `${MODEL_OWNER[hf[1].toLowerCase()] || hf[1]} ${hf[2]}`}) : pathCode(id);
};
const captionsAbout = (c) => (c.model ? h("p", {class: "note caption-about"}, "Captions by ", modelWords(c.model),
  // word joiners keep the ; and the , on the model's line (a line never starts with them)
  c.tag_model ? ["\u2060; tags by ", modelWords(c.tag_model), c.tag_schema ? `\u2060, schema\u00a0${c.tag_schema}` : ""]
    : [", from ", code(c.key.split("/").pop())],
  ".") : null);
function captionsSection(b, c) {
  if (c.unreadable) {
    return section("Captions", {}, note("warn", ["Could not read ", code(c.key), " (not JSON, too large, or not in the captions format)."]));
  }
  const [tools, t, more] = captionsTable(b, c, `captions|${b}|${c.key}`, CAPTION_ROWS);
  const held = heldCount(c);
  return section("Captions", {count: captionsCount(c), note: held ? `${held} withheld by the Cosmos text check` : null, tools},
    captionsAbout(c), heldBlocked(c.clips) ? note("", HELD_BLOCKED) : null, heldPlans(c.clips), t, more);
}

// The server compares a label set with its copy in datasets/labels/<set>/ by names and sizes. The training role reads
// only datasets/, and the operator copies the set from a terminal: this page does not copy
const LABEL_SET_STATE = {copied: ["ok", "Copied"], partly: ["caution", "Partly copied"], not_copied: ["idle", "Not copied"],
  incomplete: ["caution", "Not complete"], unknown: ["unknown", "Not readable"]};
function labelSet(x) {
  const [kind, word] = LABEL_SET_STATE[x.state] || ["unknown", "Unknown"];
  const at = code(x.dataset);
  const body = x.state === "copied"
    ? [note("", ["Copied to ", link(`#/browse/gpu/${enc(x.dataset)}`, x.dataset, "mono"),
      ` (${plural(x.files, "file")}, the same sizes): ${cli("launch autolabel-train")} reads it as `, code("--labels-s3"), "."]), useIn(x.next)]
    : x.state === "incomplete" ? [note("warn", ["No labels.json: pai-fiftyone labels-export uploads it last, so this " +
      "export did not finish. Run it again with this set name (it refuses a name only once labels.json is there)."])]
      : x.state === "unknown" ? [note("warn", ["Could not check ", at, `: ${maskErr(x.why || "not readable")}.`])]
        : [nextCmd(x.state === "partly" ? note("warn", [`${x.copied} of ${plural(x.files, "file")} are in `,
          at, " with the same size. Copy the set again in your terminal:"])
          : note("", ["The training role reads ", at, ", not runs/desktop/. Check the set, then copy it there in your " +
            "terminal with your credentials (the UI does not copy it):"]), x.command)];
  return {lamp: status(kind, word), section: section("Copy for training", {status: status(kind, word)}, body)};
}

// The past-limit mark is each row's: a state in the head would repeat the rows
function runningWords(runs) {
  const live = runs.filter((x) => stateOf(x.status) === "running");
  return live.length ? `${live.length} running` : "";
}

async function viewDir(b, dir) {
  // drives: for the Runs table's drive groups
  const r = await api("/api/runs", {b, dir, drives: "1"});
  // pickKey: the filter pick stays across a redraw
  const [f, t, picks] = runsTable(r.runs, null, {pickKey: `dir|${b}|${dir}`, ...(b === "lake" && dir === "search-query"
    ? {mine: searchMine(), conds: (x) => searchWords(x.result, true)} : {})});
  const s = stepOfDir(b, dir);
  const prefix = `runs/stage=${dir}/`;
  const fs = r.folders || [], top = fs[0] || {prefix};
  // A data lake or restricted folder is read with --lake, in the data lake's region
  const lake = b === "gpu" ? "" : ` --lake${lakeRegion()}`;
  // The run page's rule, so the crumbs of a run and its folder agree
  const fw = (!s && FLYWHEEL_RUNS.has(dir)) || (b === "gpu" && dir.startsWith("flywheel-"));
  render(crumbs(["Overview", "#/"], fw ? ["Flywheel", "#/flywheel"] : stepCrumb(s), [`${stageWord(dir)} runs`]),
    pageHeader(`${stageWord(dir)} runs`, {label: "Folder actions", sub: h("span", {class: "head-counts"},
      pathCode(prefix)),
    links: [link(`#/browse/${b}/${enc(top.prefix)}`, "Browse files", "btn quiet"),
      top.console ? ext(top.console, "S3 console") : null, uriCopy(top.uri)]}),
    // a cut list shows First N, so it does not look like an exact count
    section("Runs", {id: "dir-runs", count: r.truncated || !r.runs.length ? null : r.runs.length, note: r.truncated ? `First ${r.runs.length.toLocaleString("en")}` : null,
      tools: f},
    (r.notes || []).map((m) => note("warn", prose(sentence(m)))),
    r.runs.length ? [picks, t] : h("p", {class: "empty-text", text: "No runs in this folder."})),
    commandsSection([["The runs of this folder, newest first, with each running run's time against its limit (read only)",
      cli(`runs list ${dir}${lake}`)]]));
  renderDetail(factsPanel("Folder facts", [["Runs", runningWords(r.runs) || null], ["Where", bucketName(b)],
    ["Stage", s || fw ? null : "None (not one of the stages)"], ["Part of", fw ? link("#/flywheel", "The Flywheel") : null]]));
}

export {resultBlock, resultsSection, viewRun, viewExec, viewDrive, viewJob, viewBrowse, viewDir, outputPreview, ioBlock, ioValue, ioGone, newestChain,
  lineageLookup, runAtLink, lineageGraph, useIn};

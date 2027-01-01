// Datasets (☰ Datasets): the sources (#/data) and one source (#/data/<source>), read from /api/data/sources,
// the CLI's own `pai data sources --json` (lib/sources.py): each source's licence, profile, what its drives hold, their
// counts and checks. What a source holds is a mark and a word, never colour alone. "unknown" never counts as no.
import {h, enc, mask, maskErr, link, ext, extMark, prose, plural, cap, none, status, utcCell, dur, bucketWord, listJoin, sentence,
  ago, whenLocal, okTime, runHref} from "./dom.js";
import {api, CONFIG, cli} from "./api.js";
import {render, section, dgroup, renderDetail, facts, note, empty, crumbs, pageHeader, table, jumpRow, capRows, commandsGroup,
  watchFit, idLink, confTag, loading, ULID, monoLink, errorBlock, nextFor, infoButton} from "./parts.js";
import {flagged} from "./flywheel.js";
import {route} from "./router.js";
import {searchWith, condsSaid} from "./ops.js";
import {resultsSection, useIn} from "./run.js";
import {camName} from "./cams.js";

// stacks/modalities.py MATRIX (additive only). A column this page does not know goes under Other
const GROUPS = [["Sensors", [["cameras", "Cameras"], ["lidar", "Lidar"], ["radar", "Radar"], ["imu", "IMU"], ["gnss", "GNSS"]]],
  ["Ego", [["ego_pose", "Ego pose"], ["ego_box", "Ego box"], ["signals", "Vehicle signals"]]],
  ["Labels", [["boxes_2d", "2D boxes"], ["cuboids_3d", "3D cuboids"], ["tracks", "Tracks"], ["segmentation", "Segmentation"]]],
  ["Map", [["map", "Map"]]]];
const KNOWN = new Set(GROUPS.flatMap(([, cols]) => cols.map(([k]) => k)));
// profile.derives: what the pipeline makes of the drives
const DERIVES = [["camera_clips", "Camera clips"], ["ncore_v4", "NCore"]];
const CHECK = {ncore: "NCore", map: "map.xodr"};
// FAIL is a verdict, not a failed job
const VERDICT = {PASS: ["ok", "passed"], WARN: ["caution", "with a warning"], FAIL: ["negative", "did not pass"]};
const PII = {redacted: "Faces and plates blurred", unredacted: "Not blurred"};
// lib/sources.py ORIGIN_KINDS. The Origin label stands before it, so unknown is just Unknown
const ORIGIN = {hf: "Hugging Face Hub, at its pins", s3_public: "A public S3 bucket",
  https_public: "A public HTTPS store, at its pins", staged: "Staged by you", upload: "Uploaded (your drives)",
  unknown: "Unknown"};
// For the import table's narrow Origin column
const ORIGIN_SHORT = {hf: "Hugging Face, pinned", s3_public: "Public S3 bucket", https_public: "Public HTTPS, pinned",
  staged: "Staged by you", upload: "Your uploads", unknown: "Unknown"};
const VERDICT_WORD = {PASS: ["ok", "Passed"], WARN: ["caution", "Warning"], FAIL: ["negative", "Did not pass"]};
const isKnown = (v) => v !== "unknown" && v !== null && v !== undefined;
const holdMark = (v) => (v === true ? status("ok", "Yes") : v === false ? status("idle", "No") : status("unknown", "Unknown"));
// A lidar count that the adapter does not state is left out
const sensors = (x) => h("span", {class: "ds-sensors"}, [plural(x.cameras, "camera"),
  typeof x.lidars === "number" ? plural(x.lidars, "lidar") : null].filter(Boolean).map((t) => h("span", {text: t})));
// An import row's licence: its ID, a link to its terms in a new tab when the records name them
const licence = (x) => (!x.licence ? none("Not recorded") : x.licence.url
  ? h("a", {href: x.licence.url, target: "_blank", rel: "noopener noreferrer", title: `The terms of ${mask(x.licence.id)}`},
    mask(x.licence.id), extMark())
  : mask(x.licence.id));
const num = (v, fmt) => (isKnown(v) ? (fmt ? fmt(v) : String(v)) : none("Unknown"));
const metres = (m) => (m >= 1000 ? `${(m / 1000).toFixed(1)} km` : `${Math.round(m)} m`);
const srcHref = (s) => `#/data/${enc(s)}`;
const tagWord = (k) => String(k).replace(/^(tag|x)_/, "").replace(/_/g, " ");
// The server's confidential_sources: PhysicalAI-AV data
const secretOf = (d, name) => (d.confidential_sources || []).includes(name);
const CONF_LINE = "Its outputs stay confidential under the dataset licence.";
// x.waits: bin/data_import.py refuses the import
const WAITS_SAY = "Its import waits for the lineage checks that keep its copies confidential.";
const NO_PROFILE = "No import run, adapter or rig says what it holds.";
// The ⓘ's name is what its title and a screen reader say before it opens (app.css .th-info)
const headInfo = (s, why, say) => h("span", {class: "th-info"}, link(srcHref(s), s), infoButton(`Why ${s} ${why}`, say));

function checkLines(checks) {
  const out = [];
  for (const [name, vs] of Object.entries(checks || {})) {
    const parts = Object.entries(vs).sort(([a], [b]) => ["FAIL", "WARN", "PASS"].indexOf(a) - ["FAIL", "WARN", "PASS"].indexOf(b));
    const worst = (VERDICT[parts[0] && parts[0][0]] || ["unknown"])[0];
    out.push(h("div", {class: "ds-check"}, status(worst, CHECK[name] || name),
      h("span", {class: "ds-check-n", text: parts.map(([v, n]) => `${n} ${(VERDICT[v] || [null, v.toLowerCase()])[1]}`).join(" · ")})));
  }
  return out;
}
function checksCell(s) {
  const xs = checkLines(s.counts.checks);
  if (!(s.counts.checks || {}).map && s.presence.map === true) xs.push(h("span", {class: "ds-sub", text: "Native map only: no map.xodr"}));
  return xs.length ? xs : none("None");
}
const worstCheck = (checks) => {
  const all = Object.values(checks || {}).flatMap((vs) => Object.keys(vs));
  return all.includes("FAIL") ? "negative" : all.includes("WARN") ? "caution" : all.length ? "ok" : "idle";
};
// With a map.xodr check, the check's line gives the map (alpasim --scene-map takes a checked map.xodr)
function mapsCell(s) {
  if ((s.counts.checks || {}).map) return null;
  return s.presence.map === true ? none("Native map only") : s.presence.map === false ? none("No map") : none("Unknown");
}
const mapReady = (x) => x.ncore && x.ncore.verdict === "PASS" && x.map && x.map.verdict === "PASS" && frameOk(x.frame);
function nurecWords(s) {
  const n = s.counts.nurec_ready || 0;
  if (!(s.counts.checks || {}).map || !n) return plural(n, "drive");
  const m = (s.drives || []).filter(mapReady).length;
  return `${plural(n, "drive")}, ${m} also with ${m === 1 ? "its" : "their"} map`;
}
const licenceWord = (lic) => (!lic ? h("span", {class: "ds-sub", text: "No licence record"})
  : lic.ended ? status("failed", `${lic.licence_id || lic.licence_record}: term ended`)
    : h("span", {class: "ds-sub", text: lic.licence_id || lic.licence_record}));

// --- #/data ---------------------------------------------------------------------------------------------------------
function sourcesPage(d) {
  const ss = d.sources;
  const drives = ss.reduce((n, s) => n + (s.counts.drives || 0), 0);
  const list = section("Sources", {id: "ds-sources", count: ss.length,
    info: "Each source of the data lake's catalog/ (its source record), or of its drive records. The numbers are of " +
      "its active drives: an erased drive is not counted."},
  table(["Source", {t: "Drives", num: true}, {t: "Windows", num: true, cls: "narrow-hide"}, {t: "Duration", num: true}, {t: "Distance", num: true},
    {t: "Checks", rest: true, cls: "ds-checks-col"}],
  ss.map((s) => [h("div", {class: "ds-name"}, link(srcHref(s.source), s.source), secretOf(d, s.source) ? confTag() : null,
    licenceWord(s.licence),
    h("span", {class: "ds-sub", text: s.record ? PII[s.pii] || "Blurring unknown" : "No source record"}),
    s.origin && s.origin !== "unknown" ? h("span", {class: "ds-sub", text: ORIGIN[s.origin] || s.origin}) : null),
  // Windows: the drive records' count, else the clips/ listing's
  String(s.counts.drives), num(isKnown(s.counts.windows) ? s.counts.windows : s.captions && isKnown(s.captions.windows)
    ? s.captions.windows : s.counts.windows), num(s.counts.duration_s, dur), num(s.counts.distance_m, metres),
  checksCell(s)]), {stack: "over"}));
  const holds = section("Source overview", {id: "ds-holds",
    info: "From each source's profile: the newest import run's, else its adapter's, else that of the catalogue rigs " +
      "that its drives name. Unknown means the profile does not say; it is never counted as no."}, matrix(ss));
  const imp = importSection(d, drives === 0);
  render(crumbs(["Overview", "#/"], ["Datasets"]),
    // The counts are in the Dataset facts
    pageHeader("Datasets", {status: ss.length ? null : status("idle", "No source yet"),
      links: ss.length ? link("#/coverage", "ODD coverage", "btn") : null}),
    // Empty: the head says No source yet, so the line only gives the way on
    ss.length ? [list, holds, imp]
      : [empty("Import a public dataset below, or upload your own drives with pai data upload."), imp],
    notesSection(d));
  renderDetail(dgroup("Dataset facts", {}, facts([["Sources", ss.length ? String(ss.length) : null],
    ["Drives", drives ? String(drives) : null],
    ["Tag schema", `${d.tag_schema.schema_version} (sha256 ${String(d.tag_schema.schema_sha256).slice(0, 12)})`],
    ["Source", "The data lake's catalog/ records, the import runs and each source's clips/"]])),
  // The How to import blocks repeat these steps on purpose
  commandsGroup([d.commands, imp ? (d.importable || []).filter((x) => !x.waits).map((x) => x.steps.flatMap((s) => s.cmds || [])
    .map((c, i) => [i ? null : `Import ${x.source}`, c])) : null]));
}

function matrix(ss) {
  const all = [...GROUPS, ...(ss.some((s) => Object.keys(s.presence).some((k) => !KNOWN.has(k)))
    ? [["Other", [...new Set(ss.flatMap((s) => Object.keys(s.presence)).filter((k) => !KNOWN.has(k)))].map((k) => [k, k])]] : [])];
  const blank = (k) => ss.every((s) => !isKnown(s.presence[k]));
  const cols = all.map(([name, xs]) => [name, xs.filter(([k]) => !blank(k))]).filter(([, xs]) => xs.length);
  const group = (name) => h("tr", {class: "ds-group"}, h("th", {scope: "rowgroup", colspan: ss.length + 1, text: name}));
  const row = (label, cells) => h("tr", {}, h("th", {scope: "row", text: label}), cells.map((c) => h("td", {}, c)));
  // A source with no known row: a quiet Unknown per cell, not a column of lamps
  const derives = (s, k) => (s.profile ? s.profile.derives[k] : "unknown");
  const silent = new Set(ss.filter((s) => cols.every(([, xs]) => xs.every(([k]) => !isKnown(s.presence[k])))
    && DERIVES.every(([k]) => !isKnown(derives(s, k)))).map((s) => s.source));
  const cellMark = (s, v) => (silent.has(s.source) ? none("Unknown") : holdMark(v));
  const body = [...cols.flatMap(([name, xs]) => [group(name), ...xs.map(([k, label]) => row(label, ss.map((s) => cellMark(s, s.presence[k]))))]),
    // A capability, not a count
    group("The pipeline can derive"),
    ...DERIVES.map(([k, label]) => row(label, ss.map((s) => cellMark(s, derives(s, k))))),
    group("In the data lake now"),
    row("Drives ready for NuRec", ss.map((s) => String(s.counts.nurec_ready || 0))),
    // From the clips/ listing, not the drive records' Windows
    row("Clipped windows captioned", ss.map((s) => `${s.captions.captioned} of ${s.captions.windows}`))];
  // Modality takes the free width, so each source's marks sit together
  const head = h("thead", {}, h("tr", {}, h("th", {scope: "col", class: "grow", text: "Modality"}),
    ss.map((s) => h("th", {scope: "col"}, silent.has(s.source) ? headInfo(s.source, "has no profile", NO_PROFILE)
      : link(srcHref(s.source), s.source)))));
  const wrap = watchFit(h("div", {class: "table-wrap ds-matrix-wide"}, h("table", {class: "fill ds-matrix"}, head, h("tbody", {}, body))));
  // At 600 px or less, a block per source, so no source is off the edge (app.css .ds-holds)
  const rows = cols.flatMap(([, xs]) => xs);
  const said = (xs, get, want) => xs.filter(([k]) => (want === null ? !isKnown(get(k)) : get(k) === want)).map(([, label]) => label);
  const lines = (s) => [[status("ok", "Yes"), said(rows, (k) => s.presence[k], true)],
    [status("idle", "No"), said(rows, (k) => s.presence[k], false)],
    [status("unknown", "Unknown"), said(rows, (k) => s.presence[k], null)],
    ["Derives", said(DERIVES, (k) => derives(s, k), true)], ["Cannot derive", said(DERIVES, (k) => derives(s, k), false)],
    ["Derives, unknown", said(DERIVES, (k) => derives(s, k), null)]].filter(([, xs]) => xs.length);
  const holds = h("div", {class: "ds-holds"}, ss.map((s) => h("div", {class: "ds-holds-src"},
    h("p", {class: "ds-holds-name"}, link(srcHref(s.source), s.source)),
    silent.has(s.source) ? h("p", {class: "ds-sub", text: NO_PROFILE})
      : h("dl", {class: "ds-holds-dl"}, lines(s).flatMap(([dt, xs]) => [h("dt", {}, dt), h("dd", {text: listJoin(xs)})])),
    h("p", {class: "ds-sub", text: `${plural(s.counts.nurec_ready || 0, "drive")} ready for NuRec · ` +
      `${s.captions.captioned} of ${plural(s.captions.windows, "clipped window")} captioned`}))));
  return h("div", {}, wrap, holds);
}

const notesSection = (d) => (d.notes.length ? section("Notes", {count: d.notes.length}, d.notes.map((t) => note("", mask(t)))) : null);

// A step of the server's import_flow: a plan line to run as it is
const stepItem = (s) => h("li", {class: s.done ? "is-done" : null},
  h("p", {class: "cmd-say"}, s.done ? [status("ok", "Done"), " "] : null, s.say),
  s.toml ? h("pre", {class: "ds-toml", text: s.toml}) : null, (s.cmds || []).map((c) => flagged(c)));
// first: no source has a drive yet, so the first import's steps start open
function importSection(d, first) {
  const xs = d.importable || [];
  if (!xs.length) return null;
  const here = (x) => (x.waits ? h("span", {class: "ds-waits"}, status("caution", "Not open yet"),
    infoButton(`Why ${x.source} is not open yet`, WAITS_SAY))
    : x.drives ? link(srcHref(x.source), `${plural(x.drives, "drive")} here`)
      : x.recorded ? status("idle", "Recorded, no drive yet") : none("Not imported"));
  const ready = xs.filter((x) => !x.waits);
  const flows = ready.map((x, i) => h("details", {class: "disclosure ds-howto", id: `ds-import-${x.source}`,
    "data-key": `ds-import-${x.source}`, open: first && i === 0 ? true : null},
  h("summary", {}, h("span", {class: "record-title", text: `Import ${x.source}`}),
    h("span", {class: "record-hint", text: plural(x.steps.length, "step")})),
  h("ol", {class: "ds-steps"}, x.steps.map(stepItem))));
  const show = (src) => () => {
    const el = document.getElementById(`ds-import-${src}`);
    if (!el) return;
    el.open = true;
    el.scrollIntoView({block: "start"});
    el.querySelector("summary").focus({preventScroll: true});
  };
  // The columns say whether a source suits NuRec and auto-labels (from the adapter's declared
  // profile) and its licence (the checkout's example records: the operator reads it and accepts it for their use)
  // The source's state in this data lake and its steps go under its name, so the licence has the room of the last
  // column and no row needs an action column
  const body = [table(["Source", "Origin", "Sensors", "3D labels", "NCore", "Maps", {t: "Licence", grow: true, cls: "wrap"}],
    xs.map((x) => [[h("code", {text: x.source}), h("span", {class: "cell-sub"}, here(x)),
      secretOf(d, x.source) ? h("span", {class: "cell-sub", text: CONF_LINE}) : null, x.waits ? null
      : h("span", {class: "cell-sub nowrap ds-howto-line"}, h("button", {type: "button", class: "quiet small", onclick: show(x.source),
        "aria-label": `${x.drives ? "Import more of" : "How to import"} ${x.source}`}, x.drives ? "Import more" : "How to import"))],
    ORIGIN_SHORT[x.origin] || x.origin, sensors(x), holdMark(x.labels_3d), holdMark(x.ncore), holdMark(x.maps), licence(x)]),
    {stack: true}),
  flows];
  return section("Import a public dataset", {id: "ds-import", count: xs.length,
    info: "The public datasets that this checkout's import has an adapter for. An import is a billed Batch job on " +
      "Fargate in the data lake's Region; its drives then show above with their checks."},
  // Once a drive is here, the import folds
  first ? body : h("details", {class: "disclosure ds-import-fold", "data-key": "ds-import-fold"},
    h("summary", {text: `The ${plural(xs.length, "dataset")} that the import can bring in, and the steps of each`}), body));
}

// --- #/data/<source> ------------------------------------------------------------------------------------------------
// Short words per modality from the stacks/modalities.py profile
function details(p, c) {
  const out = declared(p), lid = c.lidar || {}, act = c.actors || {};
  const add = (k, x) => { if (x) out[k] = [out[k], x].filter(Boolean).join("; "); };
  const sweeps = isKnown(lid.frames) && lid.frames ? plural(lid.frames, "frame") : isKnown(lid.scans) && lid.scans ? plural(lid.scans, "scan") : "";
  add("lidar", sweeps ? `${sweeps} measured in ${plural(lid.drives, "drive")}` : "");
  add("tracks", isKnown(act.tracks) && act.tracks ? `${plural(act.tracks, "track")} measured` + (act.counts && typeof act.counts === "object"
    ? `: ${Object.entries(act.counts).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${k.replace(/_/g, " ")} ${n}`).join(", ")}` : "") : "");
  add("cuboids_3d", isKnown(act.cuboids) && act.cuboids ? `${plural(act.cuboids, "drive")} with cuboids` : "");
  return out;
}
function declared(p) {
  if (!p) return {};
  const v = (x) => (isKnown(x) ? String(x).replace(/_/g, " ") : "unknown");
  const some = (...xs) => xs.filter(Boolean).join(", ");
  const cams = Array.isArray(p.cameras) ? p.cameras : [];
  const lid = p.lidar && typeof p.lidar === "object" ? p.lidar : null;
  const map = p.map && typeof p.map === "object" ? p.map : null;
  const labels = p.labels && typeof p.labels === "object" ? p.labels : null;
  return {
    cameras: cams.length ? some(plural(cams.length, "camera"), isKnown(p.camera_coverage) ? `${v(p.camera_coverage)} coverage` : "") : "",
    // beams and elements are lists or "unknown" (stacks/modalities.py _known)
    lidar: lid && lid.count ? some(`${plural(lid.count, "lidar")}`, Array.isArray(lid.beams) && lid.beams.length
      ? `${listJoin([...new Set(lid.beams)].map(String))} beams` : "", isKnown(lid.rate_hz) ? `${lid.rate_hz} Hz` : "") : "",
    radar: p.radar && p.radar.count ? plural(p.radar.count, "radar") : "",
    imu: p.imu && p.imu.present && isKnown(p.imu.rate_hz) ? `${p.imu.rate_hz} Hz` : "",
    ego_pose: p.ego_pose && typeof p.ego_pose === "object" ? some(isKnown(p.ego_pose.source) ? v(p.ego_pose.source) : "",
      isKnown(p.ego_pose.rate_hz) ? `${p.ego_pose.rate_hz} Hz` : "", isKnown(p.ego_pose.frame) ? `${v(p.ego_pose.frame)} frame` : "") : "",
    tracks: p.actors && Array.isArray(p.actors.classes) ? listJoin(p.actors.classes) : "",
    segmentation: labels ? listJoin(["semantic", "panoptic"].filter((k) => labels[`${k}_segmentation`] === true)) : "",
    map: map && map.native ? `${v(map.format)}: ${Array.isArray(map.elements)
      ? listJoin(map.elements.map((e) => String(e).replace(/_/g, " "))) : "elements unknown"}` : "",
  };
}
function camerasTable(p) {
  const cams = p && Array.isArray(p.cameras) ? p.cameras : [];
  if (!cams.length) return null;
  const v = (x) => (isKnown(x) ? String(x).replace(/_/g, " ") : null);
  // f-theta stays on one line
  const lens = (c) => (isKnown(c.lens) ? h("span", {class: "nowrap", text: v(c.lens)}) : null);
  const camSize = (c) => (isKnown(c.width) && isKnown(c.height) ? `${c.width} × ${c.height}` : null);
  const fps = (c) => (isKnown(c.fps) ? String(c.fps) : null);
  const known = [["Lens", {t: "Lens"}, lens], ["Size", {t: "Size", num: true}, camSize], ["FPS", {t: "FPS", num: true}, fps],
    ["Shutter", {t: "Shutter"}, (c) => v(c.shutter)]].filter(([, , get]) => cams.some((c) => get(c) !== null));
  const heads = [{t: "Camera"}, ...known.map(([, col]) => col)];
  // The last word column takes the free width: rest does nothing on a number column
  const at = heads.map((x) => !x.num).lastIndexOf(true);
  heads[at] = {...heads[at], rest: true};
  // Names as the run tiles give them. On a phone the rows stack, so every column stays on the screen
  const ids = cams.map((c) => String(c.id));
  return h("div", {class: "after-table"}, table(heads, cams.map((c) => [h("span", {title: mask(String(c.id)),
    text: camName(c.id, ids)}), ...known.map(([, , get]) => get(c) ?? none("Unknown"))]), {stack: "over"}));
}

// It fills after the draw (the server keeps the index listing 10 minutes). A redraw starts with what it showed last,
// so the page keeps its height
const TAGS_SHOWN = new Map();
function tagCoverage(src) {
  const box = h("div", {class: "ds-tag-cov"}, ...(TAGS_SHOWN.get(src) || [loading("Reading the clip tags of the search index…")]));
  const fill = (...kids) => {
    const xs = kids.flat().filter(Boolean);
    // An open fold stays open: the content comes after the router restored the folds
    const open = new Set([...box.querySelectorAll("details[open][data-key]")].map((x) => x.dataset.key));
    for (const x of xs) for (const el of x.querySelectorAll ? x.querySelectorAll("details[data-key]") : []) el.open = open.has(el.dataset.key);
    TAGS_SHOWN.set(src, xs);
    box.replaceChildren(...xs);
  };
  covRead().then((d) => {
    const row = d.sources.find((x) => x.source === src);
    if (!row) {
      fill(h("p", {class: "ds-sub", text: `No clip of ${src} in the search index yet: its tag values show once Search embeds its captioned clips.`}));
      return;
    }
    // The head carries the confidential tag, so the line does not repeat it
    fill(h("p", {class: "ds-sub cov-src"}, `In the search index: ${hoursText(row.hours)} in ${plural(row.windows, "indexed window")} · ` +
      `${pctText(row.windows ? row.tagged_windows / row.windows : null)} tagged. `, link(covHref([src]), "Open in ODD coverage")),
    // No tagged window: one line, not every field as unknown
    row.tagged_windows ? tagBars(d, src, row)
      : h("p", {class: "ds-sub", text: "None of its clips in the search index has tags yet, so no tag value shows."}));
  }).catch((e) => {
    fill(h("p", {class: "ds-sub", text: e.status === 404 ? "Its tag values come from the clip index of the Search stack, " +
      "which this deployment does not have." : `Could not read the clip tags of the search index: ${maskErr(sentence(e.message || String(e)))}`}));
  });
  return box;
}
// A bar's width is its share of the tagged windows, its number the hours
function tagBars(d, src, row) {
  const groups = d.tag_schema.groups;
  const order = [...groups, ...new Set(d.fields.map((f) => f.group).filter((g) => !groups.includes(g)))];
  const n = row.tagged_windows || 0;
  return order.map((g) => [g, d.fields.filter((f) => f.group === g)]).filter(([, fs]) => fs.length).map(([g, fs]) =>
    h("div", {class: "ds-tag-group"}, h("h3", {text: cap(g.replace(/_/g, " "))}), h("div", {class: "ds-tag-fields"}, fs.map((f) => {
      const cell = (v) => (v.sources || {})[src] || {windows: 0, hours: 0};
      const held = f.values.filter((v) => cell(v).windows), gaps = f.values.filter((v) => !cell(v).windows);
      const u = (f.unknown.sources || {})[src];
      return h("div", {class: "ds-tag-field"},
        h("div", {class: "ds-tag-head"}, h("span", {class: "ds-tag-name", title: f.field, text: cap(tagWord(f.field))}),
          h("span", {class: "ds-sub", text: `${pctText(u ? u.share : null)} unknown`})),
        held.length ? h("ul", {class: "ds-bars", "aria-label": cap(tagWord(f.field))}, held.map((v) => {
          const c = cell(v), bar = h("span", {class: "ds-bar-fill"});
          bar.style.width = `${Math.max(2, Math.round((100 * c.windows) / Math.max(1, n)))}%`;
          return h("li", {class: "ds-bar"}, h("span", {class: "ds-bar-label", title: valueWord(v.value)}, valueName(f, v.value, [src])),
            h("span", {class: "ds-bar-track"}, bar), h("span", {class: "ds-bar-n", title: plural(c.windows, "window"), text: hoursText(c.hours)}));
        })) : null,
        gaps.length ? h("details", {class: "disclosure ds-gaps-fold", "data-key": `cov-gaps|${f.field}`},
          h("summary", {text: `Not seen: ${plural(gaps.length, "value")}`}),
          h("p", {class: "ds-gaps", text: listJoin(gaps.map((v) => valueWord(v.value)))})) : null);
    }))));
}
// Tags files of another schema sha256 than this deployment's are due for a re-tag (it bills per model call)
function retag(d, s) {
  const t = s.tags, now = (t.schema_sha256 || {})[d.tag_schema.schema_sha256] || 0;
  const due = t.files - now;
  if (!t.files || due <= 0) return null;
  const old = Object.entries(t.schema_versions || {}).filter(([v]) => v !== d.tag_schema.schema_version).map(([v, n]) => `${v} ${n}`);
  return h("div", {class: "cmds"}, note("warn", `${due} of ${plural(t.files, "tags file")} read use another tag schema` +
    `${old.length ? ` (${old.join(", ")})` : ""}. This command tags a drive's clips again with the ` +
    `${d.tag_schema.schema_version} schema; it bills per model call:`), flagged(d.retag));
}

// An importable dataset not in this data lake (a NuRec run's default PhysicalAI-AV clip links here)
function importablePage(d, x) {
  const name = x.source, steps = x.steps || [];
  // The search index can hold its clips without the data lake's records
  const inIndex = h("div", {});
  covRead().then((cv) => {
    if (!(cv.sources || []).some((r) => r.source === name)) return;
    inIndex.replaceChildren(section("Tags in the search index", {id: "ds-tags", info: "The tags of its clips in the search " +
      "index, as ODD coverage gives them."}, note("", `Its clips are in the search index, but the data lake has no source ` +
      `or drive record of ${name}.`), tagCoverage(name)));
  }).catch(() => {});
  render(crumbs(["Overview", "#/"], ["Datasets", "#/data"], [name]),
    pageHeader(name, {explain: "page:data", status: secretOf(d, name) ? confTag() : null,
      context: `${name} is not imported into this data lake yet.${secretOf(d, name) ? ` ${CONF_LINE}` : ""}`}),
    x.waits ? note("", WAITS_SAY)
      : section("How to import", {id: "ds-import-steps", count: steps.length, info: "An import is a billed Batch job on " +
        "Fargate in the data lake's Region; its drives then show on this page."},
      h("ol", {class: "ds-steps"}, steps.map(stepItem))), inIndex);
  renderDetail(dgroup("Source facts", {}, facts([["Origin", ORIGIN[x.origin] || x.origin], ["Sensors", sensors(x)],
    ["3D labels", holdMark(x.labels_3d)], ["NCore", holdMark(x.ncore)], ["Maps", holdMark(x.maps)], ["Licence", licence(x)]])),
  commandsGroup([d.commands, x.waits ? null : steps.flatMap((s) => s.cmds || []).map((c, i) => [i ? null : `Import ${name}`, c])]));
}

function sourcePage(d, name) {
  const s = d.sources.find((x) => x.source === name);
  const imp = s ? null : (d.importable || []).find((x) => x.source === name);
  if (imp) {
    importablePage(d, imp);
    return;
  }
  if (!s) {
    render(crumbs(["Overview", "#/"], ["Datasets", "#/data"], [name]), pageHeader(name, {explain: "page:data"}),
      empty(`No source named ${name} in this data lake.`, link("#/data", "Open Datasets", "btn")));
    renderDetail();
    return;
  }
  const c = s.counts, p = s.profile && s.profile.declared, det = details(p, c);
  const worst = worstCheck(c.checks);
  const word = {negative: "A check did not pass", caution: "A check warns", ok: "Checks passed", idle: "No checks yet"}[worst];
  const holds = section("What it holds", {id: "ds-holds", info: `The profile of ${s.of || "no import run, adapter or rig"}. ` +
    "Unknown means that the profile does not say."},
  table(["Modality", "Holds", {t: "Details", rest: true}], GROUPS.flatMap(([, xs]) => xs).map(([k, label]) =>
    [label, holdMark(s.presence[k]), det[k] ? h("span", {text: det[k]}) : ""])),
  camerasTable(p));
  const checks = Object.keys(c.checks || {}).length ? section("Checks", {id: "ds-checks", info: "The checks of each drive's " +
    "newest import run, and the NCore check of an earlier run when it made none. NCore: the converted sequence. map.xodr: the drive's map for pai launch alpasim --scene-map."},
  h("div", {class: "ds-checks"}, checkLines(c.checks)), mapsCell(s) ? h("p", {class: "ds-sub"}, mapsCell(s)) : null) : null;
  const drives = drivesSection(s);
  const copies = s.copies.length ? section("Copies", {id: "ds-copies", count: s.copies.length,
    info: "The folders that its import runs wrote, and how many of its active drives each holds."},
  table([{t: "Copy", grow: true}, "Where", {t: "Drives", num: true}], s.copies.map((x) => [h("code", {text: x.name, title: x.name}),
    bucketWord(x.bucket), String(x.drives)]))) : null;
  const cap1 = s.captions;
  // The clips/ listing can count more windows than the drive records. The tag values are its ODD coverage row, so
  // both pages give one count
  const tagsSec = section("Captions and tags", {id: "ds-tags", info: "The captions: one listing of the source's clips/. " +
    "The tag values: the tags of its clips in the search index, as ODD coverage gives them."},
  h("p", {class: "ds-lead", text: `${cap1.captioned} of ${plural(cap1.windows, "clipped window")} captioned, ${cap1.tagged} tagged` +
    `${cap1.truncated ? " (of the first keys only)" : ""}.`}),
  retag(d, s), tagCoverage(s.source));
  render(crumbs(["Overview", "#/"], ["Datasets", "#/data"], [s.source]),
    pageHeader(s.source, {explain: "page:data", status: [status(worst, word), secretOf(d, s.source) ? confTag() : null]}),
    jumpRow([["What it holds", holds], ["Checks", checks], ["Drives", drives, (s.drives || []).length], ["Copies", copies, s.copies.length],
      ["Captions and tags", tagsSec]]),
    holds, checks, drives, copies, tagsSec, notesSection(d));
  const lic = s.licence;
  // What you may do with the data comes first: the licence, then the source's facts
  renderDetail(lic ? dgroup("Licence", {}, facts([["Record", h("code", {text: lic.licence_record})], ["Licence", lic.licence_id],
    ["Terms", lic.url ? ext(lic.url, "Open the terms", "Opens the licence terms in a new tab") : null],
    ["Term", lic.term_end ? (lic.ended ? status("failed", `Ended ${lic.term_end}`) : `Ends ${lic.term_end}`) : null],
    ["Attribution", lic.attribution], ["Notice", lic.notice],
    [Array.isArray(lic.citation) && lic.citation.length > 1 ? "Citations" : "Citation", Array.isArray(lic.citation)
      ? (lic.citation.length ? h("ol", {class: "ds-cites"}, lic.citation.map((x) => h("li", {text: x}))) : null) : lic.citation],
    ["Error", lic.error]]))
    : dgroup("Licence", {}, h("p", {class: "ds-sub"}, prose("No licence record: pai data catalog import records one."))),
  dgroup("Source facts", {}, facts([["Drives", String(c.drives)], ["Windows", isKnown(c.windows) ? String(c.windows) : null],
    ["Duration", isKnown(c.duration_s) ? dur(c.duration_s) : null], ["Distance", isKnown(c.distance_m) ? metres(c.distance_m) : null],
    ["Ready for NuRec", nurecWords(s)],
    ["Blurring", s.record ? PII[s.pii] || cap(String(s.pii || "unknown")) : "No source record"],
    ["Origin", s.origin ? ORIGIN[s.origin] || s.origin : null],
    ["Regions", s.allowed_regions.length ? s.allowed_regions.join(", ") : null], ["Profile", profileOf(s.of)],
    ["Imports", String(s.imports)], ["First drive", s.first_drive ? utcCell(s.first_drive) : null],
    ["Alpamayo cameras", Array.isArray(s.alpamayo_cameras) ? (s.alpamayo_cameras.length
      ? h("span", {}, s.alpamayo_cameras.flatMap((x, i) => [i ? ", " : null,
        h("span", {title: mask(String(x)), text: camName(x, s.alpamayo_cameras)})]))
      : "None") : "Unknown"]])),
  commandsGroup(d.commands));
}
// lib/sources.py of: an import run links to its run page
function profileOf(of) {
  const m = /^import run (\S+)$/.exec(of || "");
  return m && ULID.test(m[1]) ? h("span", {}, "Import run ", idLink(runHref("lake", "dataset-import", m[1]), m[1])) : of ? cap(of) : "None";
}

// One scene frame: every pose of the NCore checks.json frame block within the tolerance. With NCore and map.xodr
// passed too, the drive is ready for nurec --dataset-s3 and its map.xodr is alpasim's --scene-map (nurec has none)
const frameOk = (f) => f && typeof f === "object" && f.poses !== null && f.poses === f.of && f.max_translation_m !== null
  && f.tolerance_m !== null && f.max_translation_m <= f.tolerance_m;
const verdictMark = (x, nothing) => (x ? status(...(VERDICT_WORD[x.verdict] || ["unknown", cap(String(x.verdict).toLowerCase())]))
  : none(nothing));
function frameCell(f) {
  if (f === null || f === undefined) return none("No frame check");
  if (f === "unknown") return status("unknown", "Not read");
  const mm = (m) => `${+(m * 1000).toFixed(2)} mm`;
  const say = `${f.poses ?? "?"} of ${f.of ?? "?"} poses, at most ${f.max_translation_m === null ? "?" : mm(f.max_translation_m)}` +
    ` (tolerance ${f.tolerance_m === null ? "?" : mm(f.tolerance_m)})`;
  return h("span", {class: "ds-name"}, status(frameOk(f) ? "ok" : "negative", frameOk(f) ? "Same frame" : "Frames differ"),
    h("span", {class: "ds-sub", text: say}));
}
// Worst first: an unknown verdict ranks as a warning, no check last
const CHECK_RANK = {FAIL: 0, WARN: 1, PASS: 2};
const driveRank = (x) => Math.min(...[x.ncore, x.map].map((c) => (c ? CHECK_RANK[c.verdict] ?? 1 : 3)),
  x.frame && typeof x.frame === "object" && !frameOk(x.frame) ? 0 : 3);
// c.reason: the first rule that did not pass (the server's map reason)
const mapCheckCell = (c) => (c && c.reason ? h("span", {class: "ds-name"}, verdictMark(c, ""), h("span", {class: "ds-sub", text: maskErr(c.reason)}))
  : verdictMark(c, "No map.xodr"));
function drivesSection(s) {
  const ds = [...(s.drives || [])].sort((a, b) => driveRank(a) - driveRank(b) || String(a.drive_id).localeCompare(String(b.drive_id)));
  if (!ds.some((x) => x.ncore || x.map || x.frame)) return null;
  const n = ds.filter(mapReady).length;
  const mapped = !!(s.counts.checks || {}).map, ready = s.counts.nurec_ready || 0;
  const note = mapped ? `${n} of ${plural(ds.length, "drive")} ready for NuRec with ${ds.length === 1 ? "its" : "their"} map`
    : `${ready} of ${plural(ds.length, "drive")} ready for NuRec (no map.xodr check, so AlpaSim has no --scene-map)`;
  const t = table([{t: "Drive"}, "NCore", "map.xodr", "Scene frame", {t: "NuRec with its map", rest: true}], ds.map((x) => [
    x.ncore ? monoLink(`#/data/${enc(s.source)}/${enc(x.drive_id)}`, x.drive_id) : h("code", {text: x.drive_id}),
    verdictMark(x.ncore, "Not converted"), mapCheckCell(x.map), frameCell(x.frame),
    mapReady(x) ? status("ok", "Ready") : none("—")]), {stack: "over"});
  // The note says 0 too: table drops a column with nothing to show
  return section("Drives", {id: "ds-drives", count: ds.length, note,
    info: "Each drive's checks of its newest import run, and the NCore check of an earlier run when it made none. A drive whose NCore sequence and map.xodr passed, and whose " +
      "NCore check proves one scene frame for both, is ready for pai launch nurec --dataset-s3 <sequence>, then " +
      "pai launch alpasim --nurec-run <run> --scene-map <map.xodr>. The ID of a drive with an NCore check opens its " +
      "checks: the verdict, the projection images and, for a converter that writes them, the check videos."},
  t, capRows(t, ds.length, `data|${s.source}|drives`, "drives", 10));
}

async function viewData(rest) {
  if (rest[0] && rest[1]) return driveNcorePage(rest[0], rest[1]);
  const d = await api("/api/data/sources");
  if (rest[0]) sourcePage(d, rest[0]);
  else sourcesPage(d);
}

// --- #/data/<source>/<drive>: a drive's NCore checks ----------------------------------------------------------------
// app_data.py drive_ncore: the newest import run's checks.json, read as an NCore run's page reads it
async function driveNcorePage(source, drive) {
  const d = await api("/api/data/ncore", {source, drive});
  const res = d.results || null;
  const crumb = crumbs(["Overview", "#/"], ["Datasets", "#/data"], [source, `#/data/${enc(source)}`], [drive]);
  // A denied read is a refusal, not a missing check
  const refused = d.state === "unknown" && /AccessDenied|not authorized|Forbidden|403/i.test(String(d.error || ""));
  const checksLamp = res ? status(res.status.kind, mask(res.status.word))
    : d.state === "none" ? status("idle", "Not converted") : refused ? status("caution", "Read refused") : status("unknown", "Not read");
  const runLink = (id) => idLink(runHref("lake", "dataset-import", id), id);
  const ctx = d.run_id ? h("span", {}, "Import run ", runLink(d.run_id),
    d.pending ? " · the newest with its checks" : d.runs > 1 ? ` · the newest of ${d.runs} import runs` : "") : null;
  // A PhysicalAI-AV drive carries its tag: its check videos are its frames
  const lamps = [checksLamp, d.pending_run ? status("caution", d.pending > 1 ? "Newer import runs without checks" : "Newer import run without checks") : null,
    d.meta_unread ? status("caution", "Next step not known") : null, d.confidential ? confTag() : null];
  const head = pageHeader(`NCore checks of ${drive}`, {status: lamps, context: ctx, explain: null,
    info: [h("p", {}, prose(`The checks that ${cli("data import")} --ncore wrote for this drive in its ` +
      "newest import run: the verdict of the NCore sequence, its sensors and, per camera, the first lidar projected " +
      "onto a frame at standstill and in motion. A converter that writes check videos adds the front camera beside the " +
      "first lidar seen from above, frame for frame."))], infoLabel: "About these checks"});
  const panel = (folder) => renderDetail(dgroup("Checks", {}, facts([["Source", link(`#/data/${enc(source)}`, source)],
    ["Folder", folder ? monoLink(`#/browse/gpu/${enc(folder)}`, folder) : null]])));
  if (!res) {
    if (d.state === "none") {
      render(crumb, head, empty(`No import run converted ${drive} to NCore.`,
        h("p", {}, prose(`${cli("data import")} --ncore converts the drives of a dataset whose adapter converts.`))));
      renderDetail();
      return;
    }
    // The source page reads the catalog record, so the two pages can differ
    const where = d.folder ? ` on ${d.folder} in the ${bucketWord("gpu").toLowerCase()}.` : "";
    const row = await api("/api/data/sources").then((x) => (((x.sources || []).find((s) => s.source === source) || {}).drives || [])
      .find((r) => r.drive_id === drive), () => null);
    const said = row && row.ncore ? (VERDICT_WORD[row.ncore.verdict] || [null, String(row.ncore.verdict)])[1] : null;
    // A refusal is a caution, not a failure: the check may be fine
    render(crumb, head, errorBlock("Could not read the NCore checks.", maskErr(`${d.error || ""}${where}`), nextFor(d.error),
      null, refused ? "caution" : "failed"),
    said ? note("", `The drive's catalog record gives its NCore check as ${said.toLowerCase()}; this page reads the ` +
      "check itself and could not.") : row ? note("", "The drive's catalog record has no NCore check.") : null);
    panel(d.folder);
    return;
  }
  const next = (d.next || []).length || d.next_note ? section("Next", {id: "ds-ncore-next",
    note: d.pending_run && (d.next || []).length ? `On the sequence of import run ${d.run_id}` : null},
  (d.next || []).length ? useIn(d.next, null) : note(d.meta_unread ? "warn" : "", d.next_note)) : null;
  const pending = !d.pending_run ? null : d.pending > 1
    ? note("warn", `${d.pending} newer import runs have no checks yet. The newest, `, runLink(d.pending_run),
      ", is still converting or stopped before its checks.")
    : note("warn", "Import run ", runLink(d.pending_run), " has no checks yet: it is still converting or stopped before " +
      "its checks.");
  render(crumb, head, pending, resultsSection("gpu", res), next);
  panel(d.checks);
}

// --- #/coverage[/<source>,…]: ODD coverage ----------------------------------------------------------------------------
// `pai data coverage --json` (lib/coverage.py). The address picks the sources shown. The server judges the ODD on the
// clips of its own match
let ODD_PICK;   // never in browser storage. undefined: the setting, "": none, else a path
const OWN_ODD = "\u0000own";   // no path holds a NUL
const covHref = (srcs) => `#/coverage${srcs && srcs.length ? `/${srcs.map(enc).join(",")}` : ""}`;
// Without the Search stack the server answers absent, not a failed request on every visit. Readers get a 404
const covRead = (q) => api("/api/data/coverage", q).then((d) => {
  if (d.absent) throw Object.assign(new Error(d.error), {status: 404});
  return d;
});
// As lib/coverage.py _dur writes them. A no-break space holds each number to its unit
const NB = String.fromCharCode(0xa0);
function hoursText(hrs) {
  const s = (hrs || 0) * 3600;
  return s >= 3600 ? `${hrs.toFixed(1)}${NB}h` : s >= 60 ? `${Math.round(s / 60)}${NB}min` : s >= 0.5 ? `${Math.round(s)}${NB}s`
    : s ? `<1${NB}s` : "0";
}
const pctText = (x) => (x === null || x === undefined || Number.isNaN(x) ? "—" : `${Math.round(x * 100)}%`);
// None is a muted 0 (a gap)
const hoursCell = (c) => (c && c.windows ? h("span", {title: plural(c.windows, "window"), text: hoursText(c.hours)}) : none("0"));
const sumCells = (cells, srcs) => srcs.reduce((t, s) => {
  const c = cells[s] || {};
  return {windows: t.windows + (c.windows || 0), hours: t.hours + (c.hours || 0)};
}, {windows: 0, hours: 0});
const reqName = (r) => `${tagWord(r.field)} ${String(r.value).replace(/_/g, " ")}`;
const amountText = (unit, hrs, windows) => (unit === "windows" ? plural(windows, "window") : hoursText(hrs));
const shortReqs = (o) => (o ? o.requirements.filter((r) => !r.met) : []);
// Short is a gap, not a failure
const oddLamp = (o) => (o.met ? status("ok", `Meets ${o.name}`)
  : status("caution", `${o.name}: ${shortReqs(o).length} of ${plural(o.requirements.length, "requirement")} short`));
const matchText = (m) => {
  const xs = Object.entries(m || {}).filter(([, v]) => v && v.length).map(([k, v]) => `${k} ${listJoin(v)}`);
  return xs.length ? `the clips of ${xs.join(" and ")}` : "every clip";
};

// A file of your own: a .yaml under the home folder or the checkout (app_data.odd_path). A pick redraws through the
// router, so a late read draws nothing over a new view. A pick whose read failed is dropped
function oddPicker(d) {
  const set = d.odd_setting;
  const pick = ODD_PICK === undefined ? (set || "") : ODD_PICK;
  const own = !!pick && ![set, ...d.odd_files.map((x) => x.path)].includes(pick);
  const sel = h("select", {id: "cov-odd-pick"},
    set ? h("option", {value: set, title: d.odd_setting_label || set, text: `pai.toml: ${set.split("/").pop().replace(/\.ya?ml$/i, "")}`})
      : null,
    d.odd_files.filter((x) => x.path !== set).map((x) => h("option", {value: x.path, text: `Example: ${x.name}`})),
    h("option", {value: "", text: "None"}), h("option", {value: OWN_ODD, text: "A file of your own…"}));
  sel.value = own ? OWN_ODD : pick;
  const path = h("input", {type: "text", id: "cov-odd-path", "aria-label": "Path of your ODD file", spellcheck: "false",
    autocomplete: "off", placeholder: "/abs/path/odd.yaml", value: own ? pick : "", hidden: !own});
  const judge = h("button", {type: "submit", class: "small", hidden: !own}, "Judge");
  const busy = h("span", {class: "cov-busy", role: "status"});
  const go = (v) => {
    const before = ODD_PICK, here = location.hash;
    const undo = () => { if (location.hash === here) ODD_PICK = before; };
    ODD_PICK = v;
    sel.disabled = path.disabled = judge.disabled = true;
    busy.replaceChildren(loading("Reading the coverage…"));
    route().then(() => {
      if (location.hash !== here) return;
      const f = document.getElementById("cov-odd-path"), s = document.getElementById("cov-odd-pick");
      if (!s) { undo(); return; }   // the read failed: the page says why
      (f && !f.hidden ? f : s).focus();
    }).catch((e) => {
      undo();
      sel.disabled = path.disabled = judge.disabled = false;
      busy.replaceChildren(h("span", {class: "ds-sub", text: `Could not read the coverage: ${maskErr(sentence(e.message || String(e)))}`}));
    });
  };
  sel.addEventListener("change", () => {
    const mine = sel.value === OWN_ODD;
    path.hidden = judge.hidden = !mine;
    if (mine) path.focus();
    else go(sel.value);
  });
  return h("form", {class: "cov-odd", onsubmit: (e) => { e.preventDefault(); if (path.value.trim()) go(path.value.trim()); }},
    h("label", {class: "bn-inline", for: "cov-odd-pick"}, "Target ODD", sel), path, judge, busy);
}

// The address keeps the pick. The last one off shows all again
function sourceFilter(all, sel) {
  const on = new Set(sel), every = sel.length === all.length;
  const go = (xs) => { location.hash = covHref(!xs.length || xs.length === all.length ? [] : xs); };
  const btn = (s) => h("button", {type: "button", class: "quiet", "aria-pressed": String(!every && on.has(s.source)),
    onclick: () => go(every ? [s.source] : all.map((x) => x.source).filter((x) => (x === s.source ? !on.has(x) : on.has(x))))},
  h("span", {text: s.source}), h("span", {class: "ov-n", text: hoursText(s.hours)}));
  return h("span", {class: "view-toggle ov-filter", role: "group", "aria-label": "Show the clips of"},
    h("button", {type: "button", class: "quiet", "aria-pressed": String(every), onclick: () => go([])}, h("span", {text: "All"})),
    all.map(btn));
}

function oddSection(o) {
  const reqs = [...o.requirements].sort((a, b) => Number(a.met) - Number(b.met));
  return section(`Target ODD ${o.name}`, {id: "cov-odd", count: reqs.length,
    info: `Each requirement of ${o.file}, judged on ${matchText(o.match)}: the hours or windows of the tagged clips ` +
      "that hold its value. The sources above do not change it; pai data coverage --source does."},
  h("p", {class: "ds-sub cov-judged", text: `Judged on ${matchText(o.match)}: ${hoursText(o.tagged_hours)} in ` +
    `${plural(o.tagged_windows, "tagged window")} (${plural(o.windows, "window")} in all).`}),
  table(["Tag", "Value", {t: "Needs", num: true}, {t: "Holds", num: true}, {t: "Short by", num: true}, {t: "", rest: true}],
    reqs.map((r) => [cap(tagWord(r.field)), h("code", {text: r.value}), amountText(r.need.unit, r.need.amount, r.need.amount),
      h("span", {title: plural(r.holds.windows, "window")}, amountText(r.need.unit, r.holds.hours, r.holds.windows)),
      r.met ? none("—") : amountText(r.need.unit, r.short, r.short), r.met ? status("ok", "Met") : status("caution", "Short")]), {stack: "over"}));
}

const VALUES_INFO = "The hours of the tagged clips that hold each value (its title gives the windows). A window counts " +
  "once over its cameras, and a value holds for it when one camera's tags give it, so the values of a field can add up " +
  "to more than its windows. Hours are an upper bound: the first and last window of a camera can hold less video. " +
  "Unknown: the share of the tagged windows that hold no value of the field. Not seen: the values that no clip shown " +
  "holds. With pai ui --operate a value of a field that Search filters on opens Search with its tag filter.";
const valueWord = (v) => String(v).replace(/_/g, " ");
// --operate only: read-only, the Search station keeps no conditions. No button without f.filterable: tag_events is a
// relation without an index. Search names a field without tag_, as app_launch reads FILTER (an x_ field keeps its name)
function valueName(f, v, srcs) {
  if (!CONFIG.operate || !f.filterable) return valueWord(v);
  const st = {query: "", example: "", mode: "hybrid", k: "10", same: false, camera: [], camera_set: [],
    source: srcs.length === 1 ? srcs[0] : "", vehicle: "", rig: "", filters: [[f.field.replace(/^tag_/, ""), [v]]]};
  return h("button", {type: "button", class: "quiet inline-link", onclick: () => searchWith(st, condsSaid(null)),
    "aria-label": `Search the clips with ${tagWord(f.field)} ${valueWord(v)}`}, valueWord(v));
}
function valueSections(d, srcs) {
  const tot = srcs.length > 1;
  const tagged = (ss) => d.sources.filter((s) => ss.includes(s.source)).reduce((n, s) => n + s.tagged_windows, 0);
  const share = (u, ss) => { const n = tagged(ss); return n ? sumCells(u.sources, ss).windows / n : null; };
  const sets = [...srcs.map((s) => [s]), ...(tot ? [srcs] : [])];
  // Total is last on a wide plate and next to Value on a narrow one, so it stays in sight. Its cell is there twice
  // and CSS hides one (app.css .cov-tot-first)
  const cells = (cell) => [tot ? cell(srcs, "cov-tot-first") : null,
    ...sets.map((ss) => cell(ss, ss.length > 1 ? "cov-tot-last" : null))];
  const cl = (...xs) => xs.filter(Boolean).join(" ");
  // The column head, not the page head, marks a confidential source
  const secret = new Set(d.confidential_sources || []);
  const srcHead = (s) => (secret.has(s) ? headInfo(s, "is confidential", "Derived from PhysicalAI-AV data: confidential " +
    "under the dataset licence. Its values stay on this screen and the workbench.") : link(srcHref(s), s));
  const head = () => h("thead", {}, h("tr", {}, h("th", {scope: "col", class: "grow", text: "Value"}),
    cells((ss, c) => h("th", {scope: "col", class: cl("num", c)}, ss.length > 1 ? "Total" : srcHead(ss[0])))));
  const groups = d.tag_schema.groups;
  const order = [...groups, ...new Set(d.fields.map((f) => f.group).filter((g) => !groups.includes(g)))];
  return order.map((g) => [g, d.fields.filter((f) => f.group === g)]).filter(([, fs]) => fs.length).map(([g, fs], i) => {
    const body = fs.flatMap((f) => {
      // A field can list dozens of values: the unseen ones fold
      const held = f.values.filter((v) => sumCells(v.sources, srcs).windows), gaps = f.values.filter((v) => !held.includes(v));
      return [h("tr", {class: "cov-field"}, h("th", {scope: "row", title: f.field, text: cap(tagWord(f.field))}),
        cells((ss, c) => h("td", {class: cl("num", c)}, h("span", {class: "cov-unknown", text: `${pctText(share(f.unknown, ss))} unknown`})))),
      ...held.map((v) => h("tr", {class: "cov-value"}, h("th", {scope: "row"}, valueName(f, v.value, srcs)),
        cells((ss, c) => h("td", {class: cl("num", ss.length > 1 ? "cov-total" : null, c)}, hoursCell(sumCells(v.sources, ss)))))),
      gaps.length ? h("tr", {class: "cov-gaps"}, h("td", {colspan: sets.length + 1},
        h("details", {class: "disclosure", "data-key": `cov-gaps|${f.field}`},
          h("summary", {text: `Not seen: ${plural(gaps.length, "value")}`}),
          h("p", {class: "ds-gaps", text: listJoin(gaps.map((v) => valueWord(v.value)))})))) : null];
    });
    return section(cap(g.replace(/_/g, " ")), {id: `cov-g-${g}`, count: fs.length, info: i ? null : VALUES_INFO,
      infoLabel: "About the tag values"},
    watchFit(h("div", {class: "table-wrap"}, h("table", {class: "fill ds-matrix cov-matrix"}, head(), h("tbody", {}, body)))));
  });
}

function coveragePage(d, rest) {
  const all = d.sources;
  const named = rest[0] ? rest[0].split(",").filter(Boolean) : [];
  const gone = named.filter((s) => !all.some((x) => x.source === s));
  const picked = all.map((x) => x.source).filter((s) => named.includes(s));
  const srcs = picked.length ? picked : all.map((x) => x.source);
  const rows = all.filter((x) => srcs.includes(x.source));
  const t = rows.reduce((a, x) => ({windows: a.windows + x.windows, hours: a.hours + x.hours, tagged: a.tagged + x.tagged_windows}),
    {windows: 0, hours: 0, tagged: 0});
  const o = d.odd, b = d.basis, asOf = b.as_of;
  // When the counts are from: the live index's embed run
  const embedHref = asOf ? runHref("lake", "search", asOf.run_id) : null;
  const basis = !asOf ? null : h("p", {class: "cov-basis"}, "As of ", okTime(asOf.ended)
    ? h("a", {href: embedHref, title: `The embed run ${asOf.run_id}, ended ${whenLocal(asOf.ended)}`,
      "aria-label": `${ago(asOf.ended)}: the embed run ${asOf.run_id}`, text: ago(asOf.ended)})
    : ["the embed run ", idLink(embedHref, asOf.run_id)]);
  const capNote = d.caption_windows ? note("", `A caption job captions the first ${plural(d.caption_windows, "window")} ` +
    "of each drive ([stages.captions] windows), and only a captioned window has tags: the rest count as untagged.") : null;
  const notes = [capNote, ...d.notes.map((x) => note("", sentence(mask(x))))].filter(Boolean);
  const oddSec = all.length && o ? oddSection(o) : null;
  const groups = all.length && t.tagged ? valueSections(d, srcs) : [];
  render(crumbs(["Overview", "#/"], ["Datasets", "#/data"], ["ODD coverage"]),
    pageHeader("ODD coverage", {explain: "page:coverage", status: o ? oddLamp(o) : null, lines: basis}),
    h("div", {class: "cov-controls"}, all.length > 1 ? sourceFilter(all, srcs) : null, oddPicker(d)),
    d.odd_error ? note("warn", `The target ODD was not judged: ${maskErr(sentence(d.odd_error))}`) : null,
    gone.length ? note("", `No clip of ${listJoin(gone)} in the search index.`) : null,
    all.length && !t.tagged ? note("", "None of the clips shown in the search index has tags yet, so no tag value shows.")
      : null,
    all.length ? [jumpRow([["Target ODD", oddSec], ...groups.map((x) => [x.querySelector("h2").textContent, x])]), oddSec, groups]
      : empty("The search index holds no clips yet. Caption a drive's clips, then embed them on Search.",
        link("#/step/search", "Open Search", "btn")),
    notes.length ? section("Notes", {count: notes.length}, notes) : null);
  // Duration, not Hours: a short total reads in min or s
  const of = picked.length && rows.length < all.length ? ` of ${plural(t.windows, "window")} in ${plural(rows.length, "source")}` : "";
  renderDetail(dgroup("Coverage facts", {}, facts([
    ["Duration", all.length ? `${hoursText(t.hours)} in ${plural(rows.length, "source")}` : null],
    ["Tagged", all.length ? `${pctText(t.windows ? t.tagged / t.windows : null)}${of}` : null],
    ["Index", h("code", {text: b.index})],
    ["Tag schema", `${d.tag_schema.schema_version} (sha256 ${String(d.tag_schema.schema_sha256).slice(0, 12)})`],
    ["Tag models", Object.entries(b.tag_models).map(([m, n]) => `${mask(m)} (${plural(n, "clip")})`).join(", ") || null],
    ["Vectors", d.not_clips ? `${d.vectors} listed, ${d.not_clips} not clips` : String(d.vectors)],
    ["Target ODD", d.odd_label ? h("code", {text: d.odd_label}) : "None"],
    ["Source", "One listing of the search index's metadata (no vectors) and the records of the embed runs"]])),
  commandsGroup(d.commands));
}

async function viewCoverage(rest) {
  const d = await covRead(ODD_PICK === undefined ? {} : {odd: ODD_PICK});
  coveragePage(d, rest);
}

// Home's ODD coverage, hidden without the Search stack. It fills and redraws as tagCoverage does
const HOME_SHORT = 3;
let COV_SHOWN = null;   // [] while hidden
function coverageHome() {
  const head = h("div", {class: "section-head"}, h("h2", {text: "ODD coverage"}), h("span", {class: "spacer"}),
    h("div", {class: "tools"}, link("#/coverage", "Open ODD coverage", "btn small")));
  const box = h("section", {class: "section home-coverage", id: "home-coverage", hidden: !!COV_SHOWN && !COV_SHOWN.length},
    head, ...(COV_SHOWN && COV_SHOWN.length ? COV_SHOWN : [loading("Reading the clip tags of the search index…")]));
  const body = (...kids) => {
    COV_SHOWN = kids.filter(Boolean);
    box.replaceChildren(head, ...COV_SHOWN);
    box.hidden = false;
  };
  covRead().then((d) => {
    if (!d.sources.length) { body(h("p", {class: "empty-text", text: "The search index holds no clips yet."})); return; }
    const t = d.total, o = d.odd, short = shortReqs(o);
    // ODD coverage's column marks a confidential source
    body(h("p", {class: "cov-home"}, `${hoursText(t.hours)} of clips in ${plural(d.sources.length, "source")} · ` +
      `${pctText(t.windows ? t.tagged_windows / t.windows : null)} tagged`),
    o ? h("div", {class: "cov-home-odd"}, oddLamp(o), short.length ? h("ul", {class: "cov-short"},
      short.slice(0, HOME_SHORT).map((r) => h("li", {text: `${cap(reqName(r))}: short by ${amountText(r.need.unit, r.short, r.short)}`})),
      short.length > HOME_SHORT ? h("li", {class: "ds-sub", text: `and ${short.length - HOME_SHORT} more`}) : null) : null) : null,
    d.odd_error ? note("warn", `pai.toml [ui] odd_file was not judged: ${maskErr(sentence(d.odd_error))}`) : null);
  }).catch((e) => {
    if (e.status === 404) { COV_SHOWN = []; box.hidden = true; return; }   // no Search stack: Setup on home says so
    body(h("p", {class: "empty-text", text: `Could not read the ODD coverage: ${maskErr(sentence(e.message || String(e)))}`}));
  });
  return box;
}

export {viewData, viewCoverage, coverageHome};

// Charts (Chart.js) and Step Functions diagrams (Cytoscape.js + dagre). index.html's deferred scripts load the
// bundled libraries first, so this module uses their globals.

import {$, h, svg, enc, keep, mask, maskErr, link, code, prose, ext, plural, cap, sentence, listJoin, none, timeEl, dur,
  size, mark, statusPill, stateOf, limitText, settingCode, ago} from "./dom.js";
import {CONFIG, credErr, api, cli} from "./api.js";
import {recheckHealth} from "./router.js";
import {section, infoButton, stuckHeight, fitDetail, moreBelow, note, nextFor, errorBlock, loading, copyButton, copyCmd,
  empty, table, idLink} from "./parts.js";

// --- Charts of the CSV files of a run -----------------------------------------------------------------------------
// Only CSV files whose header the server checked, never a log. A chart per column, so scales never share an axis.
// One neutral colour: the lamp colours are for states. The numbers come from the last 1 MiB (/api/text).
const CHART_OPEN = new Set();    // "b|key", kept open through the 15 s redraw
// Only for a redraw: Hide, a page change and Refresh clear it, so the tab keeps no confidential numbers.
const CHART_DATA = new Map();
// A live chart read this recently redraws from CHART_DATA: the catch-up redraws (router.js CATCH_MS) come seconds
// apart. The 15 s redraw reads again
const CHART_LIVE_MS = 10000;
const CHART_NUMBERS = new Set(); // open Numbers tables, kept through a reload's redraw
const CHART_MAX = 12;            // the most columns drawn for one file
const CHART_POINTS = 1500;       // per line: more are thinned at a fixed step
const CHART_ROWS = 50;           // last rows in the table
const CHART_GROUPS = 16;         // the most values of a GPU index column, as on the server
const CHART_LINE_MAX = 4096;     // a longer line is not read
const CHART_CELL_MAX = 64;       // a longer cell never goes to a regex
// Separate integer and fraction groups, so a long run of digits cannot backtrack (as _NUM_CELL on the server)
const NUM_CELL = /^-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?: ?(?:%|[KMGT]iB|W|MHz))?$/;
const TS_CELL = /^(\d{4})[/-](\d\d)[/-](\d\d)[ T](\d\d):(\d\d):(\d\d(?:\.\d+)?)Z?$/;
const numOf = (v) => (v.length <= CHART_CELL_MAX && NUM_CELL.test(v) ? parseFloat(v) : null);
// nvidia-smi's YYYY/MM/DD hh:mm:ss.sss (the instance clock is UTC), ISO time in UTC, or seconds
function secondsOf(v) {
  if (v.length > CHART_CELL_MAX) return null;
  if (NUM_CELL.test(v)) return parseFloat(v);
  const m = TS_CELL.exec(v);
  return m ? Date.UTC(+m[1], m[2] - 1, +m[3], +m[4], +m[5]) / 1000 + parseFloat(m[6]) : null;
}
const unitOf = (head) => (/\[([^\]]+)\]\s*$/.exec(head) || [])[1] || "";
const fmtNum = (y) => y.toLocaleString("en", {maximumFractionDigits: 6});
const utcSecond = (t) => `${new Date(t * 1000).toISOString().replace("T", " ").slice(0, 19)} UTC`;

// c: the server's files[].chart. tail: the first line starts part way
function parseCsv(text, c, tail) {
  const lines = String(text || "").split("\n");
  if (tail) lines.shift();
  const cell = (s) => s.trim().replace(/^"|"$/g, "").trim();
  const rows = [];
  for (const ln of lines) {
    if (ln.length > CHART_LINE_MAX) continue;
    const cs = ln.replace(/\r$/, "").split(c.sep).map(cell);
    // Skip headers and rows of another width (a row in progress, an empty row)
    if (cs.length !== c.header.length || cs.every((v, i) => v === c.header[i])) continue;
    rows.push(cs);
  }
  const xs = rows.map((r) => (c.time ? secondsOf(r[c.x]) : numOf(r[c.x])));
  // No spread into Math.min: the number of arguments has a limit
  const lo = (a) => a.reduce((m, v) => (v !== null && v < m ? v : m), Infinity);
  const hi = (a) => a.reduce((m, v) => (v !== null && v > m ? v : m), -Infinity);
  const t0 = c.time ? lo(xs) : 0;
  const per = c.time && hi(xs) - t0 > 7200 ? 3600 : 60;   // a time axis in minutes, or in hours above 2 h
  const xOf = (n) => (xs[n] === null ? null : c.time ? (xs[n] - t0) / per : xs[n]);
  // More than CHART_GROUPS values: a row number, not a GPU index
  let group = c.group === null || c.group === undefined ? null : c.group;
  if (group !== null && new Set(rows.map((r) => r[group])).size > CHART_GROUPS) group = null;
  const groupOf = (r) => (group === null ? "" : r[group]);
  const groups = [...new Set(rows.map(groupOf))].sort((a, b) => (Number(a) - Number(b)) || String(a).localeCompare(String(b)));
  const cols = [], constants = [];
  let drawable = 0;
  for (const i of c.series) {
    const ys = rows.map((r) => numOf(r[i]));
    const have = ys.filter((y) => y !== null);
    if (!have.length) continue;
    if (have.every((y) => y === have[0])) { constants.push(`${c.header[i]} stays at ${fmtNum(have[0])}`); continue; }
    drawable += 1;
    if (cols.length >= CHART_MAX) continue;   // no points for a column that is not drawn
    // An empty cell gives no point (train_loss on a validation row of the Lightning CSVLogger)
    const by = new Map(groups.map((g) => [g, []]));
    rows.forEach((r, n) => {
      const x = xOf(n);
      if (x !== null && ys[n] !== null) by.get(groupOf(r)).push({x, y: ys[n], t: xs[n]});
    });
    const lines2 = groups.map((g) => {
      const pts = by.get(g).sort((a, b) => a.x - b.x);
      const step = Math.ceil(pts.length / CHART_POINTS);
      return {name: g, points: step > 1 ? pts.filter((_, n) => n % step === 0 || n === pts.length - 1) : pts};
    }).filter((l) => l.points.length);
    if (lines2.length) cols.push({i, title: c.header[i], unit: unitOf(c.header[i]), lines: lines2});
  }
  // The x axis covers only the lines' range
  const all = cols.flatMap((col) => col.lines.flatMap((l) => l.points.map((q) => q.x)));
  return {cols, drawable, constants, rows: rows.slice(-CHART_ROWS), n: rows.length, time: c.time, t0, group,
    xMin: all.length ? lo(all) : undefined, xMax: all.length ? hi(all) : undefined,
    xTitle: c.time ? `${per === 3600 ? "hours" : "minutes"} from the first row (${c.header[c.x]})` : c.header[c.x]};
}

function dropCsvCharts(body) {
  const mine = body.charts || [];
  for (const ch of mine) ch.destroy();
  CHARTS = CHARTS.filter((ch) => !mine.includes(ch));
  body.charts = [];
}

function drawCsv(body, d, c, name, id) {
  dropCsvCharts(body);
  const p = d.parsed;
  const said = [d.note, p.n ? `${p.n.toLocaleString("en")} row${p.n === 1 ? "" : "s"}` : "", ...p.constants]
    .filter(Boolean).join(". ");
  if (!p.cols.length) {
    body.replaceChildren(empty(`${name} has no numbers to chart yet${said ? ` (${said})` : ""}.`));
    return;
  }
  const t = {engraving: tok("engraving"), faint: tok("faint"), scale: tok("scale"), line: tok("chart-line"),
    legend2: tok("legend2"), plate: tok("plate"), raised: tok("raised"), legend: tok("legend")};
  const gpu = (g) => (g === "" ? "" : `GPU ${g}`);
  const withUnit = (col, y) => `${fmtNum(y)}${col.unit ? ` ${col.unit}` : ""}`;
  // Name each GPU's line without a lamp colour
  const lastOf = (col) => col.lines.map((l) => {
    const v = withUnit(col, l.points[l.points.length - 1].y);
    return gpu(l.name) ? `${gpu(l.name)} ${v}` : v;
  }).join(", ");
  const figs = p.cols.map((col) => {
    const last = lastOf(col);
    const canvas = h("canvas", {role: "img", "aria-label": `${col.title}${col.lines.length > 1 ? `, one line per GPU (${col.lines.length})` : ""}: ` +
      `last ${last}. The table below has the numbers.`});
    const box = h("div", {class: "chart-box"}, canvas);
    box.style.height = "160px";   // room to compare the lines of 4 GPUs
    return {col, canvas, el: h("figure", {class: "chart"}, h("figcaption", {class: "chart-head"},
      h("h3", {class: "chart-title", text: col.title}), h("span", {class: "chart-note chart-last", text: `Last: ${last}`})), box)};
  });
  // Units are in the headings
  const xCell = (v) => {
    const x = p.time ? secondsOf(v) : numOf(v);
    return x === null ? v : !p.time ? fmtNum(x) : x > 1e9 ? utcSecond(x) : dur(x) || v;
  };
  const yCell = (v) => { const y = numOf(v); return y === null ? v : fmtNum(y); };
  const heads = [c.header[c.x], ...(p.group === null ? [] : [c.header[p.group]]), ...p.cols.map((col) => col.title)];
  const cells = (r) => [xCell(r[c.x]), ...(p.group === null ? [] : [r[p.group]]), ...p.cols.map((col) => yCell(r[col.i]))];
  const numbers = h("details", {class: "chart-table"}, h("summary", {text: `Numbers, last ${plural(p.rows.length, "row")}`}),
    table(heads.map((x, n) => (n ? {t: x, num: true} : {t: x, grow: true})), p.rows.map(cells)));
  numbers.querySelector("table").setAttribute("aria-label", numbers.firstElementChild.textContent);   // as its summary
  numbers.open = CHART_NUMBERS.has(id);
  numbers.addEventListener("toggle", () => { if (numbers.open) CHART_NUMBERS.add(id); else CHART_NUMBERS.delete(id); });
  body.replaceChildren(...keep([said ? h("p", {class: "chart-note csv-said", text: `${said}.`}) : null,
    p.drawable > p.cols.length ? h("p", {class: "chart-note", text: `The first ${p.cols.length} of ${p.drawable} columns.`}) : null,
    h("div", {class: "csv-charts"}, figs.map((f) => f.el)), numbers]));
  if (typeof window.Chart === "undefined") {
    numbers.open = true;
    for (const b of body.querySelectorAll(".chart-box")) b.replaceWith(note("warn", "The chart library did not load. The numbers are below."));
    return;
  }
  chartBase(t);
  // To the second: one sample every 30 s
  const xLabel = (q) => (!p.time ? `${c.header[c.x]} ${fmtNum(q.x)}` : q.t > 1e9 ? utcSecond(q.t) : dur(q.t));
  for (const f of figs) {
    const ch = new window.Chart(f.canvas, {type: "line",
      data: {datasets: f.col.lines.map((l) => ({label: gpu(l.name) || f.col.title, data: l.points, borderColor: t.line,
        backgroundColor: t.line, borderWidth: 1.5, pointRadius: 0, pointHoverRadius: 3, pointHoverBorderColor: t.plate,
        pointHitRadius: 6, spanGaps: true}))},
      // A fixed y axis width aligns charts side by side. Only round x ticks get a label, not the ends.
      options: {parsing: false, normalized: true, interaction: {mode: "index", intersect: false},
        scales: {x: {type: "linear", min: p.xMin, max: p.xMax, grid: {display: false}, border: {color: t.engraving},
          ticks: {maxTicksLimit: 6, maxRotation: 0, padding: 4, includeBounds: false}, title: {display: true, text: p.xTitle, color: t.scale}},
        y: {afterFit: (s) => { s.width = 64; }, grid: {color: t.faint, drawTicks: false}, border: {display: false},
          ticks: {maxTicksLimit: 4, padding: 8}}},
        plugins: {tooltip: {enabled: false, external: tipExternal((pts) => {
          const q = pts[0].raw;
          return tipContent(xLabel(q), pts.map((x) => [null, `${gpu(f.col.lines[x.datasetIndex].name) ? `${gpu(f.col.lines[x.datasetIndex].name)}: ` : ""}` +
            withUnit(f.col, x.raw.y)]));
        }, tipAbove)}}}});
    CHARTS.push(ch);
    body.charts.push(ch);
  }
}

// series: [{title, points: [{x, y}]}]. Fewer than 2 points draw no chart. mount() once in the page: Chart.js takes
// its size from the box. null without the library: the table shows the numbers.
function lineFigures(series, xName) {
  const xs = series.filter((s) => s.points.length >= 2);
  if (!xs.length || typeof window.Chart === "undefined") return null;
  const t = {engraving: tok("engraving"), faint: tok("faint"), scale: tok("scale"), line: tok("chart-line"), plate: tok("plate")};
  const xw = xName.toLowerCase();
  // One x range, so a step sits at one place in each chart
  const all = xs.flatMap((s) => s.points.map((p) => p.x));
  const [x0, x1] = [Math.min(...all), Math.max(...all)];
  const figs = xs.map((s) => {
    const p = s.points[s.points.length - 1];
    const last = `${fmtNum(p.y)} at ${xw} ${fmtNum(p.x)}`;
    const canvas = h("canvas", {role: "img", "aria-label": `${s.title} by ${xw}: last ${last}. The table below has the numbers.`});
    const box = h("div", {class: "chart-box"}, canvas);
    box.style.height = "160px";   // as a CSV chart
    return {s, canvas, el: h("figure", {class: "chart"}, h("figcaption", {class: "chart-head"},
      h("h4", {class: "chart-title", text: s.title}), h("span", {class: "chart-note chart-last", text: `Last: ${last}`})), box)};
  });
  const mount = () => {
    chartBase(t);
    for (const f of figs) {
      if (!f.canvas.isConnected) continue;
      // Few points (an eval loss per epoch) show as 8 px markers
      const few = f.s.points.length <= 12;
      CHARTS.push(new window.Chart(f.canvas, {type: "line",
        data: {datasets: [{label: f.s.title, data: f.s.points, borderColor: t.line, backgroundColor: t.line, borderWidth: 2,
          pointRadius: few ? 4 : 0, pointBorderColor: t.plate, pointBorderWidth: few ? 2 : 0, pointHoverRadius: 5,
          // clip: false, so an end marker draws whole
          pointHoverBorderColor: t.plate, pointHitRadius: 8, clip: false}]},
        // The right padding keeps the last point whole. The ends get no tick, so they do not crowd a round one
        options: {parsing: false, normalized: true, interaction: {mode: "index", intersect: false}, layout: {padding: {right: 8}},
          scales: {x: {type: "linear", min: x0, max: x1, grid: {display: false}, border: {color: t.engraving},
            ticks: {maxTicksLimit: 6, maxRotation: 0, padding: 4, includeBounds: false},
            title: {display: true, text: xName, color: t.scale}},
          y: {afterFit: (sc) => { sc.width = 64; }, grid: {color: t.faint, drawTicks: false}, border: {display: false},
            ticks: {maxTicksLimit: 4, padding: 8}}},
          plugins: {tooltip: {enabled: false, external: tipExternal((pts) => tipContent(`${xName} ${fmtNum(pts[0].raw.x)}`,
            [[null, `${f.s.title}: ${fmtNum(pts[0].raw.y)}`]]), tipAbove)}}}}));
    }
  };
  return {el: h("div", {class: "csv-charts result-charts"}, figs.map((f) => f.el)), mount};
}

const chartId = (key) => `chart-${key.replace(/[^A-Za-z0-9_-]/g, "_")}`;
// name: the key relative to the run. Call mount() once the section is in the page
function csvChart(b, o, live, hide, name) {
  const id = `${b}|${o.key}`;
  // The server sends the first CSV line unchanged: mask it
  const c = {...o.chart, header: o.chart.header.map((x) => mask(x))};
  const body = h("div", {class: "csv-body"});
  const sec = section(`Chart: ${name}`, {cls: "csv-chart", id: chartId(o.key),
    note: live ? "Refreshes every 15 s while the run is running" : null,
    tools: h("button", {type: "button", class: "quiet", "aria-label": `Hide the chart of ${name}`, onclick: hide}, "Hide")}, body);
  sec.mount = async () => {
    const cached = CHART_DATA.get(id);
    await fontsReady();
    if (cached) drawCsv(body, cached, c, name, id); else body.replaceChildren(loading(`Reading ${name}…`));
    // The runner uploads the last gpu.csv after run.json: read an ended run's data once more
    if (cached && !live && !cached.live) return;
    if (cached && live && Date.now() - cached.at < CHART_LIVE_MS) return;
    try {
      // The age counts from the read's start, so a slow read does not skip the 15 s redraw's read
      const at = Date.now();
      const t = await api("/api/text", {b, key: o.key, tail: "1"});
      // Mask before the parse, as the Read view does
      const d = {parsed: parseCsv(mask(t.text), c, t.truncated), note: t.truncated ? `The last ${size(t.text.length)} of ${size(t.size)}` : "",
        live, at};
      if (!CHART_OPEN.has(id)) return;   // Hide during the read
      CHART_DATA.set(id, d);
      if (body.isConnected) drawCsv(body, d, c, name, id);
    } catch (e) {
      if (body.isConnected && !cached) body.replaceChildren(errorBlock(`Could not read ${name}.`, e.message || String(e), nextFor(e.message, e.status)));
    }
  };
  sec.drop = () => dropCsvCharts(body);
  return sec;
}
function closeChart(id) {
  CHART_OPEN.delete(id);
  CHART_DATA.delete(id);
  CHART_NUMBERS.delete(id);
}

// --- The last 14 days on home: quiet instruments, the pipeline strip comes first -----------------------------------
const ACT_DAYS = 14;
let ACTIVITY = null;     // kept 5 min, so the 30 s home redraw does not fetch it
let ACTIVITY_P = null;
let CHARTS = [];
let FONTS_OK = false;    // canvas text waits for the theme's font: it does not change later
// Succeeded and Stopped are greys: colour goes only to what needs attention. The dataviz validator checked every
// pair of the 4 lamp colours on the panel colour.
const SERIES = [
  {id: "ok", label: "Succeeded", color: "chart-ok"},
  {id: "stopped", label: "Stopped", color: "chart-stopped"},
  {id: "running", label: "Running", color: "chart-running"},
  {id: "look", label: "Needs a look", color: "chart-look"},
  {id: "failed", label: "Failed", color: "chart-failed"},
];
// An end without run.json and an item with no state yet go to Needs a look
const seriesOf = (st) => { const k = stateOf(st); return ["ok", "stopped", "running", "failed"].includes(k) ? k : "look"; };
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const dayLabel = (k) => `${Number(k.slice(8, 10))} ${MONTHS[Number(k.slice(5, 7)) - 1]}`;
const median = (xs) => { const s = [...xs].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

// A rule line sets it apart: it is not a second panel
function activitySection() {
  return h("section", {class: "plate-block activity", "aria-labelledby": "activity-legend"},
    h("div", {class: "plate-head"}, h("h2", {class: "legend", id: "activity-legend", text: "Last 14 days"}),
    infoButton("About the last 14 days", "Runs and Batch jobs that started in the last 14 days, by day in UTC. Read from the run records, " +
      "Step Functions and Batch, like the line.", "Success share counts what finished: running items are left out. Typical " +
      "duration is the median time of the runs and jobs that finished.", "Each chart has a table with its numbers."),
    h("span", {class: "spacer"}), h("span", {class: "meta", id: "activity-count"})),
  h("div", {class: "activity-charts", id: "activity", role: "group", "aria-labelledby": "activity-legend"}));
}

function dropCharts() {
  for (const c of CHARTS) c.destroy();
  CHARTS = [];
  hideTip();
}

// HTML: in the canvas, the tooltip would cover the bar under the pointer and its value
let TIP = null;
let TIP_KEEP = null;   // a row picked with the keyboard: a scroll moves its tooltip
function hideTip() { if (TIP) TIP.hidden = true; }
if (typeof window !== "undefined") window.addEventListener("scroll", () => {
  if (TIP_KEEP && document.activeElement === TIP_KEEP.row) TIP_KEEP.show(); else hideTip();
}, {capture: true, passive: true});
// rows: [[series id or null, text]]. A series id adds a mark in its colour.
function tipContent(title, rows, foot) {
  return keep([h("div", {class: "tip-title", text: title}),
    rows.map(([id, text]) => h("div", {class: "tip-row"}, id ? keyMark(id) : null, h("span", {text}))),
    foot ? h("div", {class: "tip-foot", text: foot}) : null]);
}
// build(dataPoints): the content. where(chart, points, w, ht, r, right edge, vh): the top left corner. The right edge
// is inside the readouts panel, so the tooltip does not cover the margin or the detail panel.
function tipExternal(build, where) {
  return ({chart, tooltip}) => {
    const pts = tooltip.dataPoints || [];
    const content = tooltip.opacity && pts.length ? build(pts) : null;
    if (!content) { hideTip(); return; }
    if (!TIP) { TIP = h("div", {class: "chart-tip", "aria-hidden": "true", hidden: true}); document.body.append(TIP); }
    TIP.replaceChildren(...content);
    TIP.hidden = false;
    const r = chart.canvas.getBoundingClientRect();
    const plateEl = chart.canvas.closest(".plate");
    const vw = Math.min(document.documentElement.clientWidth, plateEl ? plateEl.getBoundingClientRect().right : Infinity);
    const vh = window.innerHeight;
    const w = TIP.offsetWidth, ht = TIP.offsetHeight;
    const at = where(chart, pts, w, ht, r, vw, vh);
    const top = parseFloat(tok("head")) + 8;
    TIP.style.left = `${Math.round(Math.max(8, Math.min(at.x, vw - w - 8)))}px`;
    TIP.style.top = `${Math.round(Math.max(top, Math.min(at.y, vh - ht - 8)))}px`;
  };
}
// Above the bar, else beside it on the side with room
const tipAbove = (chart, pts, w, ht, r, vw) => {
  const els = pts.map((p) => p.element);
  const x = r.left + els[0].x, half = (els[0].width || 0) / 2;
  const y = r.top + Math.min(...els.map((e) => e.y));
  if (y - 8 - ht >= parseFloat(tok("head")) + 8) return {x: x - w / 2, y: y - 8 - ht};
  const right = x + half + 12;
  return {x: right + w <= vw - 8 ? right : x - half - 12 - w, y: r.top + chart.chartArea.top};
};
// end(chart, point): the right end of the value text. The edge is the chart's frame, so the left chart's tooltip
// does not cover the next chart's stage names.
const tipAfter = (end) => (chart, pts, w, ht, r, vw, vh) => {
  const y = r.top + pts[0].element.y, x = r.left + end(chart, pts[0]);
  const fig = chart.canvas.closest("figure");
  const edge = Math.min(vw, fig ? fig.getBoundingClientRect().right : vw);
  if (x + 12 + w <= edge - 8) return {x: x + 12, y: y - ht / 2};
  const row = 14;
  return {x: r.left + chart.chartArea.left, y: y + row + ht <= vh - 8 ? y + row : y - row - ht};
};

async function mountActivity(box) {
  if (!box) return;
  const fresh = ACTIVITY && Date.now() - ACTIVITY.at < 300000;
  if (ACTIVITY && FONTS_OK) drawActivity(box, ACTIVITY.data);   // draw cached data first: a reload keeps the box full
  else box.replaceChildren(loading("Reading the last 14 days…"));
  if (fresh && FONTS_OK) return;
  try {
    const [data] = await Promise.all([ACTIVITY && fresh ? ACTIVITY.data : (ACTIVITY_P = ACTIVITY_P
      || api("/api/activity", {days: ACT_DAYS}).finally(() => { ACTIVITY_P = null; })), fontsReady()]);
    if (data.connected === false) {
      // The connection lamp gives the next step. A 200 does not recheck it (api.js does for a failed read)
      recheckHealth();
      if (box.isConnected && !ACTIVITY) {
        box.replaceChildren(h("p", {class: "empty-text"}, `Could not read the last ${ACT_DAYS} days: ${maskErr(sentence(data.message || data.error || "no credentials"))}`));
      }
      return;
    }
    if (!ACTIVITY || ACTIVITY.data !== data) ACTIVITY = {data, at: Date.now()};
    if (box.isConnected) drawActivity(box, data);
  } catch (e) {
    if (box.isConnected && !ACTIVITY) {
      // Expired credentials: home's top error and the lamp give the next step
      const m = sentence(e.message || String(e));
      box.replaceChildren(credErr(m) ? h("p", {class: "empty-text"}, `Could not read the last 14 days: ${maskErr(m)}`)
        : errorBlock("Could not read the last 14 days.", m, nextFor(m, e.status), true));
    }
  }
}
function fontsReady() {
  if (FONTS_OK || !document.fonts) return Promise.resolve();
  const faces = ["400 12px", `${tok("weight-strong")} 12px`];
  return Promise.all(faces.map((f) => document.fonts.load(`${f} ${tok("sans")}`))).catch(() => null)
    .then(() => { FONTS_OK = true; });
}

// The span of the last updates, so a run that has gone quiet is not hidden by one that still writes
function runningNote(items) {
  const xs = items.filter((x) => seriesOf(x.status) === "running");
  if (!xs.length) return "";
  // By time, not by text: an offset (+00:00, -05:00) or fractional seconds sort wrong as strings
  const ups = xs.map((x) => x.updated).filter((u) => u && !Number.isNaN(Date.parse(u)))
    .sort((a, b) => Date.parse(b) - Date.parse(a));
  if (!ups.length) return `, ${xs.length} running`;
  const newest = ago(ups[0]), oldest = ago(ups[ups.length - 1]);
  return `, ${xs.length} running, ${newest === oldest ? `last update ${newest}`
    : `last updates ${newest.replace(/ ago$/, "")} to ${oldest}`}`;
}
// Days are UTC dates, oldest first
function tally(data) {
  const now = new Date();
  const end = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate());
  const days = Array.from({length: ACT_DAYS}, (_, i) => new Date(end - (ACT_DAYS - 1 - i) * 86400000).toISOString().slice(0, 10));
  const items = (data.items || []).filter((x) => x.time && x.time.slice(0, 10) >= days[0]);
  const perDay = Object.fromEntries(SERIES.map((s) => [s.id, days.map(() => 0)]));
  const stages = new Map();
  for (const x of items) {
    const sr = seriesOf(x.status);
    const i = days.indexOf(x.time.slice(0, 10));
    if (i >= 0) perDay[sr][i] += 1;
    if (!stages.has(x.stage)) stages.set(x.stage, {ok: 0, stopped: 0, failed: 0, look: 0, running: 0, durations: []});
    const st = stages.get(x.stage);
    st[sr] += 1;
    // A stopped item is no outcome: it stays out of the duration and the success share
    if (!["running", "stopped"].includes(sr) && typeof x.duration_s === "number" && x.duration_s > 0) st.durations.push(x.duration_s);
  }
  // The pipeline strip's order: the stages have a real order
  const order = CONFIG.steps.map((s) => s.id);
  const rows = [...stages].sort((a, b) => order.indexOf(a[0]) - order.indexOf(b[0])).map(([id, st]) => {
    const s = CONFIG.steps.find((x) => x.id === id);
    return {id, title: s ? s.title : id, ...st, finished: st.ok + st.failed + st.look};
  });
  return {days, items, perDay, rows, present: SERIES.filter((s) => perDay[s.id].some((n) => n))};
}

function chartBase(t) {
  const C = window.Chart;
  C.defaults.font.family = tok("sans");
  C.defaults.font.size = 12;
  C.defaults.font.lineHeight = 16 / 12;
  C.defaults.color = t.scale;
  C.defaults.animation = false;   // only the pipeline strip moves, once (the charts just appear)
  C.defaults.maintainAspectRatio = false;
  C.defaults.plugins.legend.display = false;   // the legend is HTML: its text colour and order match the page
}
// One value per bar, not per point
const tipLabels = (t, text, at) => ({id: "tips", afterDatasetsDraw(chart) {
  const {ctx} = chart;
  ctx.save();
  ctx.font = `400 12px ${tok("sans")}`;
  ctx.fillStyle = t.legend2;
  ctx.textBaseline = "middle";
  const meta = chart.getDatasetMeta(chart.data.datasets.length - 1);
  meta.data.forEach((bar, i) => { const s = text(i); if (s) ctx.fillText(s, at(chart, bar) + 8, bar.y); });
  ctx.restore();
}});

function chartFigure(id, title, note, keys, height, aria, tableTitle, tableEl) {
  const canvas = h("canvas", {id, role: "img", "aria-label": aria});
  const box = h("div", {class: "chart-box"}, canvas);
  box.style.height = `${height}px`;
  // The home charts draw after nameTables (parts.js) ran, so the table gets its name here
  tableEl.querySelector("table").setAttribute("aria-label", tableTitle);
  return {canvas, el: h("figure", {class: "chart"},
    h("figcaption", {class: "chart-head"}, h("h3", {class: "chart-title", text: title}), note ? h("span", {class: "chart-note", text: note}) : null,
      keys || null),
    box, h("details", {class: "chart-table"}, h("summary", {text: tableTitle}), tableEl))};
}
// Needs a look has its (i), as everywhere else
const SERIES_MARK = {ok: "ok", stopped: "stopped", running: "running", look: "info", failed: "failed"};
const keyMark = (id) => h("span", {class: `key-mark sw-${id}`}, mark(SERIES_MARK[id]));
// below: a half-width column has no room on the title row
const chartKeys = (present, below) => h("div", {class: `chart-keys${below ? " below" : ""}`, "aria-hidden": "true"},
  present.map((s) => h("span", {class: "chart-key"}, keyMark(s.id), s.label)));

function drawActivity(box, data) {
  dropCharts();
  const T = tally(data);
  const count = $("activity-count");
  const failedN = T.items.filter((x) => seriesOf(x.status) === "failed").length;
  const n = T.items.length;
  if (count) count.textContent = n ? `${n} ${n === 1 ? "run or job" : "runs and jobs"}${failedN ? `, ${failedN} failed` : ""}${runningNote(T.items)}` : "";
  if (!T.items.length) {
    // An older run can still run, so not "nothing ran"
    box.replaceChildren(empty("No run or job started in the last 14 days.",
      CONFIG.operate ? link("#/launch", "Launch a run", "btn") : null));
    return;
  }
  const t = {plate: tok("plate"), raised: tok("raised"), engraving: tok("engraving"), faint: tok("faint"), legend: tok("legend"),
    legend2: tok("legend2"), scale: tok("scale"), ...Object.fromEntries(SERIES.map((s) => [s.id, tok(s.color)])), size: tok("chart-size")};
  const numCell = (n) => (n ? String(n) : none("0"));
  // Failed on top: what needs attention is at the tip of the bar
  const dayTable = table([{t: "Day", grow: true}, ...T.present.map((s) => ({t: s.label, num: true})), {t: "Total", num: true}],
    T.days.map((d, i) => [h("span", {title: d, text: dayLabel(d)}), ...T.present.map((s) => numCell(T.perDay[s.id][i])),
      String(T.present.reduce((n, s) => n + T.perDay[s.id][i], 0))]));
  const busiest = Math.max(...T.days.map((_, i) => T.present.reduce((n, s) => n + T.perDay[s.id][i], 0)));
  const day = chartFigure("chart-days", "Runs and jobs per day", null, chartKeys(T.present), 176,
    `Runs and jobs per day for the last 14 days: ${T.items.length} in all, ${failedN} failed, at most ${busiest} on one day. ` +
    "The table below has the numbers.", "Numbers by day", dayTable);
  // 100 % is what finished
  const done = T.rows.filter((r) => r.finished);
  const shareOf = (r) => Math.round((100 * r.ok) / r.finished);
  const shareSeries = SERIES.filter((s) => !["running", "stopped"].includes(s.id) && done.some((r) => r[s.id]));
  const rowH = (n) => n * 28 + 8;
  // No Finished column (the sum of the others), so the table fits in half the width
  const share = done.length ? chartFigure("chart-share", "Success share by stage", "of what finished", chartKeys(shareSeries, true),
    rowH(done.length), `Success share by stage: ${done.map((r) => `${r.title} ${shareOf(r)}%`).join(", ")}.`, "Shares by stage",
    table([{t: "Stage", grow: true}, ...shareSeries.map((s) => ({t: s.label, num: true})), {t: "Share", num: true}],
      done.map((r) => [r.title, ...shareSeries.map((s) => numCell(r[s.id])), `${shareOf(r)}%`])))
    : null;
  const timed = T.rows.filter((r) => r.durations.length).map((r) => ({...r, med: median(r.durations),
    lo: Math.min(...r.durations), hi: Math.max(...r.durations)}));
  const took = timed.length ? chartFigure("chart-took", "Typical duration by stage", "median", null, rowH(timed.length),
    `Typical duration by stage: ${timed.map((r) => `${r.title} ${dur(r.med)}`).join(", ")}.`, "Durations by stage",
    table([{t: "Stage", grow: true}, {t: "Median", num: true}, {t: "Shortest", num: true}, {t: "Longest", num: true}, {t: "Timed", num: true}],
      timed.map((r) => [r.title, dur(r.med), dur(r.lo), dur(r.hi), String(r.durations.length)]))) : null;
  const pair = h("div", {class: "chart-pair"},
    share ? share.el : h("figure", {class: "chart"}, h("figcaption", {class: "chart-head"}, h("h3", {class: "chart-title",
      text: "Success share by stage"})), h("p", {class: "empty-text", text: "Nothing finished in the last 14 days."})),
    took ? took.el : h("figure", {class: "chart"}, h("figcaption", {class: "chart-head"}, h("h3", {class: "chart-title",
      text: "Typical duration by stage"})), h("p", {class: "empty-text", text: "No run or job finished with a duration yet."})));
  box.replaceChildren(day.el, pair);
  if (typeof window.Chart === "undefined") {
    for (const d of box.querySelectorAll("details.chart-table")) d.open = true;
    for (const c of box.querySelectorAll(".chart-box")) c.replaceWith(note("warn", "The chart library did not load. The numbers are below."));
    return;
  }
  chartBase(t);
  // A hover keeps the bar colour: a darker Failed nears the orange main colour and does not match the legend
  const yGrid = {color: t.faint, drawTicks: false};
  CHARTS.push(new window.Chart(day.canvas, {type: "bar",
    data: {labels: T.days.map(dayLabel), datasets: T.present.map((s) => ({label: s.label, data: T.perDay[s.id], backgroundColor: t[s.id],
      hoverBackgroundColor: t[s.id], borderColor: t.plate, hoverBorderColor: t.plate, borderWidth: {top: 2}, borderSkipped: "start",
      borderRadius: 4, maxBarThickness: 16,
      categoryPercentage: .7, barPercentage: 1}))},
    options: {interaction: {mode: "index", intersect: false},
      scales: {x: {stacked: true, grid: {display: false}, border: {color: t.engraving}, ticks: {maxRotation: 0, autoSkipPadding: 16}},
        y: {stacked: true, beginAtZero: true, grid: yGrid, border: {display: false}, ticks: {precision: 0, maxTicksLimit: 4, padding: 8}}},
      // Failed first: the order from the tip of the bar. A series with 0 is left out
      plugins: {tooltip: {enabled: false, external: tipExternal((pts) => {
        const i = pts[0].dataIndex;
        const xs = pts.filter((p) => p.parsed.y > 0).sort((a, b) => b.datasetIndex - a.datasetIndex);
        const n = xs.reduce((m, p) => m + p.parsed.y, 0);
        return tipContent(dayLabel(T.days[i]), xs.map((p) => [T.present[p.datasetIndex].id,
          `${p.parsed.y} ${T.present[p.datasetIndex].label.toLowerCase()}`]), n ? `${n} in all` : "Nothing ran");
      }, tipAbove)}}}}));
  const font = `400 12px ${tok("sans")}`;
  const hbar = (extra) => ({indexAxis: "y", interaction: {mode: "nearest", axis: "y", intersect: false},
    scales: {x: {display: false, beginAtZero: true, ...extra.x}, y: {stacked: !!extra.stacked, grid: {display: false},
      border: {display: false}, ticks: {color: t.legend2, padding: 8, autoSkip: false}}},
    layout: {padding: {right: extra.right}}, plugins: {tooltip: {enabled: false, external: extra.tip}}});
  if (share) {
    CHARTS.push(new window.Chart(share.canvas, {type: "bar",
      data: {labels: done.map((r) => r.title), datasets: shareSeries.map((s) => ({label: s.label, data: done.map((r) => (100 * r[s.id]) / r.finished),
        backgroundColor: t[s.id], hoverBackgroundColor: t[s.id], borderColor: t.plate, hoverBorderColor: t.plate,
        borderWidth: {right: 2}, borderSkipped: "start", borderRadius: 4,
        maxBarThickness: 12, categoryPercentage: .7, barPercentage: 1}))},
      options: hbar({stacked: true, x: {stacked: true, max: 100}, right: 48, tip: tipExternal((pts) => {
        const r = done[pts[0].dataIndex];
        return tipContent(r.title, shareSeries.filter((s) => r[s.id]).map((s) => [s.id, `${r[s.id]} ${s.label.toLowerCase()}`]),
          `${shareOf(r)}% of ${r.finished} finished`);
      }, tipAfter((chart, p) => chart.scales.x.getPixelForValue(100) + 8 + textWidth(`${shareOf(done[p.dataIndex])}%`, font)))}),
      plugins: [tipLabels(t, (i) => `${shareOf(done[i])}%`, (chart) => chart.scales.x.getPixelForValue(100))]}));
  }
  if (took) {
    CHARTS.push(new window.Chart(took.canvas, {type: "bar",
      data: {labels: timed.map((r) => r.title), datasets: [{label: "Median", data: timed.map((r) => r.med / 60), backgroundColor: t.size,
        hoverBackgroundColor: t.size, borderSkipped: "start", borderRadius: 4, maxBarThickness: 12, categoryPercentage: .7, barPercentage: 1}]},
      options: hbar({right: 80, tip: tipExternal((pts) => {
        const r = timed[pts[0].dataIndex];
        return tipContent(r.title, [[null, `${dur(r.med)} median`]],
          `${plural(r.durations.length, "finished item")}, ${dur(r.lo)} to ${dur(r.hi)}`);
      }, tipAfter((chart, p) => p.element.x + 8 + textWidth(dur(timed[p.dataIndex].med), font)))}),
      plugins: [tipLabels(t, (i) => dur(timed[i].med), (chart, bar) => bar.x)]}));
  }
}

// --- Step Functions diagrams (Cytoscape.js + dagre): ASL states as nodes, execution history lights them up ---------
// In the colours of app.css :root
const sfnAbout = "Laid out from the state machine's definition. States that ran are lit and say Passed, Failed or Running; " +
  "dim states were not reached. Dashed lines are error paths (Catch). Drag to pan, pinch or Ctrl and scroll to zoom.";
const SM_P = new Map();      // one fetch until Refresh clears it
const SM_VAL = new Map();    // a read or a 404 draws at once
const EXEC_VAL = new Map();  // kept 10 s
const SFN_PICK = new Map();  // stage id → contract key
const SFN_OPEN = new Set();  // the panel redraws on each reload
const SFN_VIEW = new Map();  // the user's {zoom, pan}, restored on the 15 s redraw
let CYS = [];                // the drawn diagrams {cy, box, fit, moved}
const machineShort = (key) => String(key).replace(/-state-machine-arn$/, "");
// A state machine that is not deployed has no name to read. The server's MACHINE_LABELS is the only table
const machineLabel = (key) => ((CONFIG && CONFIG.machine_labels) || {})[key] || machineShort(key);
const tok = (name) => getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
// Cytoscape's font-family rejects single quotes: the theme's stack with double quotes, so the fallbacks stay
const fontStack = (stack) => String(stack).replace(/'/g, '"');

function loadMachine(key) {
  if (!SM_P.has(key)) {
    // For a state machine that is not deployed, the server answers 200 with deployed: false. It counts as a 404.
    // gateOff: PhysicalAiAutoOrchestration is there, but the pai.toml gate of the stack of the stage is off (it has no
    // state machine and no launch template)
    SM_P.set(key, api("/api/statemachine", {key}).then((sm) => (sm.deployed === false
      ? {ok: false, status: 404, message: sm.message || "Not deployed.", gateOff: !!sm.gate_off, gate: sm.gate || null,
        command: sm.command || null} : {ok: true, sm}),
      (e) => ({ok: false, status: e.status || 0, message: e.message || String(e)})).then((v) => {
      // Keep a 404 (not deployed). Any other failure shows its reason and reads again on the next redraw.
      SM_VAL.set(key, v);
      if (!v.ok && v.status !== 404) SM_P.delete(key);
      return v;
    }));
  }
  return SM_P.get(key);
}
// The name of the state machine (not the ARN). Until the read ends, the short form of the contract key.
function smName(key) {
  const el = code(machineShort(key));
  const v = SM_VAL.get(key);
  if (v && v.ok) el.textContent = v.sm.name; else loadMachine(key).then((r) => { if (r.ok) el.textContent = r.sm.name; });
  return el;
}
// The state machine in words (NuRec state machine), its name in the title once read (a raw resource name
// says nothing)
function smWords(key) {
  const el = h("span", {text: `${machineLabel(key)} state machine`});
  const put = (r) => { if (r && r.ok) el.title = r.sm.name; };
  const v = SM_VAL.get(key);
  if (v && v.ok) put(v); else loadMachine(key).then(put, () => {});
  return el;
}
// The state machine of a step of a stage: its name button shows that state machine in the stage diagram (in the
// detail panel), as the choice buttons of the diagram do. A state machine that is not deployed or has its gate off
// gives no button, and the page says so.
// label: the button text (Show graph in the Steps table of the stage page; the name goes to the title and aria-label)
// gone: called if the state machine is not deployed (the Steps table removes the second line of the row with the
// button). Without gone, a dash shows.
function sfnPick(step, key, label, gone) {
  const name = smName(key);
  const said = h("span", {class: "missing"});
  const b = h("button", {type: "button", class: "quiet small sub-sfn", title: `Show the graph of ${machineLabel(key)} in the panel`,
    "aria-label": label ? `Show the graph of ${machineLabel(key)} in the panel` : null}, label || name);
  b.addEventListener("click", () => {
    SFN_PICK.set(step.id, key);
    const slot = [...document.querySelectorAll(".sfn-graph")].find((x) => x.sfn && x.sfn.step && x.sfn.step.id === step.id);
    if (!slot) return;
    const pick = slot.querySelector(`.sfn-pick button[data-key="${CSS.escape(key)}"]`);
    if (pick) pick.click();
    slot.scrollIntoView({block: "nearest"});
  });
  const wrap = h("span", {class: "sub-sfn-wrap"}, b, said);
  // Not deployed or gate off: no button, only a dash (Step Functions in the detail panel says why, once)
  loadMachine(key).then((v) => {
    if (v.ok) return;
    if (v.status === 404) {
      if (gone) return void gone();
      wrap.replaceChildren(h("span", {class: "missing", title: v.gateOff ? `Gate off${v.gate ? ` (${v.gate})` : ""}` : "Not deployed",
        text: "—"}));
      return;
    }
    b.disabled = true;
    said.textContent = "not read";
  });
  return wrap;
}

// ASL → nodes and arrows: StartAt, Next, Default, Choices[].Next, Catch[].Next. Succeed, Fail and End: true end the
// flow (no arrow goes out). Map and Parallel stay closed: one node with the name and the count of its content.
const SFN_START = "\u0000start";
function aslElements(def) {
  const states = (def && def.States) || {};
  const has = (k) => typeof k === "string" && Object.prototype.hasOwnProperty.call(states, k);
  const nodes = [{group: "nodes", data: {id: SFN_START, name: ""}, classes: "start"}];
  const edges = [];
  const seen = new Set();
  const edge = (from, to, kind) => {
    if (!has(to) || seen.has(`${from}\u0000${to}`)) return;   // one arrow per target (such as 2 Choice rules)
    seen.add(`${from}\u0000${to}`);
    edges.push({group: "edges", data: {id: `e${edges.length}`, source: from, target: to, kind}, classes: kind});
  };
  if (def) edge(SFN_START, def.StartAt, "next");
  for (const [name, st] of Object.entries(states)) {
    const type = (st && st.Type) || "Task";
    const inner = type === "Map" ? Object.keys(((st.ItemProcessor || st.Iterator) || {}).States || {}).length : 0;
    const branches = type === "Parallel" ? (st.Branches || []).length : 0;
    const sub = type === "Map" ? `Map, ${plural(inner, "state")}`
      : type === "Parallel" ? `Parallel, ${branches} ${branches === 1 ? "branch" : "branches"}` : "";
    nodes.push({group: "nodes", data: {id: name, name, type, sub},
      classes: keep([type === "Choice" && "choice", (type === "Succeed" || type === "Fail") && "terminal", sub && "group"]).join(" ")});
    edge(name, st.Next, "next");
    edge(name, st.Default, "next");
    for (const c of st.Choices || []) edge(name, c && c.Next, "next");
    for (const c of st.Catch || []) edge(name, c && c.Next, "catch");
  }
  return {nodes, edges};
}

// Execution history → one lamp per state (for a state entered more than once, the last entry). Failed: the state
// exited with an error, or the execution failed and stopped there, or the state stopped with an error. Retrying: only
// if the definition has a Retry on that state and a running execution is still in it. An error on a state without a
// Retry is never shown as a retry. The diagram and the state table use this one lamp.
const LIT_WORD = {passed: "Passed", failed: "Failed", running: "Running", retrying: "Retrying"};
const LIT_KIND = {passed: "ok", failed: "failed", running: "running", retrying: "running"};
function litStates(x, def) {
  const lit = new Map();
  if (!x) return lit;
  const st = stateOf(x.status);
  const states = x.states || [];
  const defs = (def && def.States) || {};
  const retries = (name) => ((defs[name] && defs[name].Retry) || []).length > 0;
  const after = (s) => states.some((o) => o.entered && s.entered && o.entered > s.entered);   // a later state began
  for (const s of states) {
    lit.set(s.state, s.exited ? (s.error ? "failed" : "passed")
      : st === "running" && !after(s) ? (!s.error ? "running" : retries(s.state) ? "retrying" : "failed")
        : st === "failed" && !after(s) ? "failed" : s.error ? "failed" : "passed");
  }
  return lit;
}
// The definition of the state machine of an execution (for its Retry fields). null if the read fails: then a state
// with an error is Failed.
const machineDef = (key) => (key ? loadMachine(key).then((v) => (v.ok ? v.sm.definition : null)) : Promise.resolve(null));

let MEASURE = null;
function textWidth(s, font) {
  MEASURE = MEASURE || document.createElement("canvas").getContext("2d");
  MEASURE.font = font;
  return MEASURE.measureText(s).width;
}

// The Keiki colours as Cytoscape style JSON. A diagram without lamps (no execution yet) is all calm grey. A diagram
// with lamps dims the text of the states that the execution did not reach. Arrows and node borders have a contrast of
// 3:1 or more on the well (Control edge 3.9:1). An arrow that the execution took is Legend grey and a little thicker.
function sfnStyle(lit) {
  const t = {well: tok("well"), line: tok("line"), edge: tok("edge"), legend: tok("legend"), legend2: tok("legend2"),
    scale: tok("scale"), run: tok("run"), fault: tok("fault")};
  return [
    {selector: "core", style: {"active-bg-opacity": 0, "selection-box-opacity": 0}},
    {selector: "node", style: {shape: "round-rectangle", "corner-radius": 3, width: "data(w)", height: "data(h)",
      "background-color": t.well, "border-width": 1, "border-color": t.edge, label: "data(label)",
      color: lit ? t.scale : t.legend2, "font-family": fontStack(tok("sans")), "font-size": 12, "font-weight": 400, "line-height": 1.34,
      "text-wrap": "wrap", "text-max-width": 1000, "text-valign": "center", "text-halign": "center", "overlay-opacity": 0}},
    {selector: "node.choice", style: {shape: "cut-rectangle"}},
    {selector: "node.terminal", style: {"corner-radius": "data(r)"}},
    {selector: "node.group", style: {"border-style": "double", "border-width": 3}},
    {selector: "node.start", style: {shape: "ellipse", width: 8, height: 8, "border-width": 0, label: "",
      "background-color": lit ? t.legend2 : t.scale}},
    {selector: "node.passed", style: {"border-color": t.legend2, color: t.legend}},
    {selector: "node.running", style: {"border-color": t.run, "border-width": 1.5, color: t.legend}},
    {selector: "node.failed", style: {"border-color": t.fault, "border-width": 1.5, color: t.legend}},
    {selector: "edge", style: {width: 1, "line-color": t.edge, "target-arrow-color": t.edge, "target-arrow-shape": "triangle",
      "arrow-scale": .7, "curve-style": "bezier", "overlay-opacity": 0}},
    {selector: "edge.catch", style: {"line-style": "dashed", "line-dash-pattern": [4, 3]}},
    {selector: "edge.taken", style: {width: 1.5, "line-color": t.legend2, "target-arrow-color": t.legend2}},
  ];
}

// With within, only the diagrams in it (when the user picks another state machine on the stage page)
function dropGraphs(within) {
  const gone = CYS.filter((g) => !within || within.contains(g.box));
  for (const g of gone) g.cy.destroy();
  CYS = CYS.filter((g) => !gone.includes(g));
}
if (typeof window !== "undefined") {
  let raf = 0, still = 0;
  window.addEventListener("resize", () => {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(() => { for (const g of CYS) { g.cy.resize(); if (!g.moved) g.fit(); } });
  });
  // A diagram that load fitted to its visible part fits again to the visible part when a scroll stops. If the panel
  // sticks and the whole diagram is visible, it goes back to the whole view. Nothing moves during a scroll, and a
  // diagram that the user moved stays where it is.
  window.addEventListener("scroll", () => {
    clearTimeout(still);
    still = setTimeout(() => { for (const g of CYS) if (!g.moved && (g.whole ? g.cut : g.partial)) g.fit(); }, 200);
  }, {capture: true, passive: true});   // capture: scrolls in the detail panel too
}

// Draw one diagram. box is the Cytoscape container (.sfn-canvas). The height comes from the shape of the diagram, not
// from the panel: a diagram shrunk to the panel turns 12 px text into 6 to 8 px, and then Passed, Failed and Running
// in the nodes are unreadable.
const SFN_READABLE = .9;   // the smallest zoom on load (12 px text at just under 11 px); Fit shows the whole diagram
function drawGraph(box, sm, x, viewKey) {
  const {nodes, edges} = aslElements(sm.definition);
  const lit = litStates(x, sm.definition);
  const any = lit.size > 0;
  const font = `400 12px ${tok("sans")}`;
  for (const n of nodes) {
    if (n.classes === "start") continue;
    const state = lit.get(n.data.id);
    const lines = keep([n.data.name, n.data.sub, state && LIT_WORD[state]]);
    const w = Math.max(...lines.map((l) => textWidth(l, font)));
    const terminal = /terminal/.test(n.classes), choice = /choice/.test(n.classes);
    n.data.label = lines.join("\n");
    n.data.h = lines.length * 16 + 8;
    n.data.w = Math.max(56, Math.ceil(w) + 24 + (choice ? 16 : 0) + (terminal ? 8 : 0));
    n.data.r = n.data.h / 2;
    if (state) n.classes = `${n.classes} ${state === "retrying" ? "running" : state}`.trim();
  }
  for (const e of edges) {
    const a = e.data.source === SFN_START ? "passed" : lit.get(e.data.source), b = lit.get(e.data.target);
    if (a && b && (e.data.kind === "catch" ? a === "failed" : a !== "failed" || e.data.source === SFN_START)) e.classes += " taken";
  }
  const cy = cytoscape({container: box, elements: [...nodes, ...edges], style: sfnStyle(any), layout: {name: "preset"},
    minZoom: .3, maxZoom: 2, boxSelectionEnabled: false, autoungrabify: true, autounselectify: true});
  // 20 px between ranks keeps a tall state machine short. At 14 px, the dagre bend points fall inside the node boxes,
  // and arrows such as a Choice Default lose their endpoints and are not drawn.
  cy.layout({name: "dagre", rankDir: "TB", nodeSep: 20, rankSep: 20, edgeSep: 10, fit: false, animate: false,
    useDagreEdgeControlPoints: true, automaticDagreEdgeStyle: true}).run();
  // An arrow that still has no endpoints drops the dagre bend points and becomes a plain curve (no arrow is lost)
  cy.edges().filter((e) => ![e.sourceEndpoint(), e.targetEndpoint()].every((p) => Number.isFinite(p.x) && Number.isFinite(p.y)))
    .removeClass("useDagreEdgeControlPoints");
  const pad = 16;
  const FADE = 40;   // the shadow at the bottom edge of the panel (32 px) and a small margin
  const bb = cy.elements().boundingBox();
  const width = box.clientWidth || 360;
  // The height for the diagram: the whole diagram at the zoom that fits the width (at most 1, not below the readable
  // zoom), up to 560 px. A sticky detail panel limits it to the height of the stuck panel (a scroll of the panel shows
  // the bottom of the diagram). A diagram that does not fit stays at the readable zoom and pans inside its box.
  const zf = Math.max(SFN_READABLE, Math.min(1, (width - 2 * pad) / Math.max(1, bb.w)));
  const panel = box.closest("#detail");
  const pcs = panel && getComputedStyle(panel);
  const sticky = !!pcs && pcs.position === "sticky";
  let most = box.closest(".stage-sfn") ? 240 : 560;   // lower on the stage page: beside the facts in the panel
  if (sticky) {
    const pr = panel.getBoundingClientRect(), br = box.getBoundingClientRect(), padB = parseFloat(pcs.paddingBottom) || 0;
    const above = br.top - pr.top + panel.scrollTop;
    most = Math.min(most, Math.max(280, stuckHeight(panel, pcs) - above - padB - 2));   // 2: the panel borders
  }
  box.style.height = `${Math.round(Math.max(200, Math.min(most, bb.h * zf + 2 * pad)))}px`;
  cy.resize();
  const g = {cy, box, moved: false, whole: false, partial: false, cut: false};
  // The visible height of the container (in a panel that is not stuck yet, down to the visible bottom of the panel)
  const seenOf = () => {
    const bh = box.clientHeight;
    if (!sticky) return bh;
    const pr = panel.getBoundingClientRect(), br = box.getBoundingClientRect();
    const v = Math.min(br.bottom, pr.bottom - (parseFloat(pcs.paddingBottom) || 0), window.innerHeight) - Math.max(br.top, pr.top);
    return Math.max(48, Math.min(bh, v));
  };
  // Fit to the full container (the base of the placement on load). A small diagram keeps 12 px text and is centred.
  const fitBox = () => { cy.fit(undefined, pad); if (cy.zoom() > 1) { cy.zoom(1); cy.center(); } };
  // Fit and 0: the whole diagram in the visible part of the container (in a panel that is not stuck yet, above the
  // bottom shadow). If the visible part is very low, fit to the full container, so that the text stays readable.
  // g.cut: fitted to the visible part (fit again when a scroll stops).
  const fitAll = () => {
    fitBox();
    const bh = box.clientHeight, seen = seenOf();
    g.cut = seen < bh;
    if (!g.cut || seen < 160) return;
    const b = cy.elements().boundingBox();
    const z = Math.max(.3, Math.min(cy.zoom(), (seen - FADE - pad) / Math.max(1, b.h), (box.clientWidth - 2 * pad) / Math.max(1, b.w)));
    cy.viewport({zoom: z, pan: {x: (box.clientWidth - b.w * z) / 2 - b.x1 * z, y: pad - b.y1 * z}});
  };
  // On load: if the whole diagram fits at a readable zoom, use that zoom, else the readable zoom. The lit state
  // (failed, or else running) must be in the visible part of the container (in a panel that is not stuck yet, above
  // the bottom shadow). If it is not visible, the diagram moves it to the middle of that part. The empty space that
  // the move makes under the diagram is only below the visible part. Without a lit state, the diagram starts at its
  // top.
  const place = () => {
    fitBox();
    g.partial = false;
    const whole = cy.zoom() >= SFN_READABLE - .001;
    const z = whole ? cy.zoom() : SFN_READABLE, bw = box.clientWidth, bh = box.clientHeight;
    const b = cy.elements().boundingBox();
    const seen = seenOf();
    const lit1 = cy.nodes(".failed")[0] || cy.nodes(".running")[0];
    const clamp = (v, lo, hi) => (lo > hi ? (lo + hi) / 2 : Math.max(lo, Math.min(hi, v)));
    // The vertical position: if all of the container is visible, put the lit state in the middle. If only part is
    // visible, move only until the lit state is 16 px above the shadow, to keep the states before it in view. The top
    // of the diagram stays at or above the top padding, and its bottom at or below the shadow of the visible part.
    const panY = (n) => {
      const at = seen < bh ? Math.max(seen / 2, seen - FADE - 16 - (n.height() * z) / 2) : seen / 2;
      return clamp(Math.max(48, at) - n.position("y") * z, (seen < bh ? seen - FADE : bh - pad) - b.y2 * z, pad - b.y1 * z);
    };
    // partial: moved for the visible part (when a scroll stops and all is visible, place again to show the whole)
    g.partial = seen < bh && !!lit1;
    const limit = seen < bh ? seen - FADE : bh - pad;   // the bottom of the lit state stays above this
    if (whole) {
      if (!lit1 || seen >= bh) return;
      if (lit1.renderedPosition("y") + lit1.renderedHeight() / 2 <= seen - FADE) { g.partial = false; return; }
      cy.pan({x: cy.pan().x, y: panY(lit1)});
      snapTop(lit1, limit);
      return;
    }
    const fx = lit1 ? lit1.position("x") : b.x1 + b.w / 2;
    const px = clamp(bw / 2 - fx * z, bw - pad - b.x2 * z, pad - b.x1 * z);
    cy.viewport({zoom: z, pan: {x: px, y: lit1 ? panY(lit1) : pad - b.y1 * z}});
    if (lit1) snapTop(lit1, limit);
  };
  // Do not cut a node in half at the top edge of the container: half a line of text looks like a drawing error. If a
  // node overlaps the top padding (pad), move the diagram down to show the node below the padding, if the lit state
  // stays above limit. Else move it up to hide the node. If both moves hide the lit state, do not move.
  const box0 = (n) => n.renderedBoundingBox({includeLabels: false, includeOverlays: false});
  const snapTop = (lit1, limit) => {
    const cut = cy.nodes().map(box0).filter((r) => r.y1 < pad - .5 && r.y2 > 0);
    if (!cut.length) return;
    const down = pad - Math.min(...cut.map((r) => r.y1)), up = Math.max(...cut.map((r) => r.y2));
    const l = box0(lit1), p = cy.pan();
    if (l.y2 + down <= limit) cy.pan({x: p.x, y: p.y + down});
    else if (l.y1 - up >= 0) cy.pan({x: p.x, y: p.y - up});
  };
  // If the diagram goes on above the top edge of the container, fade that edge (the panel shadow marks the bottom)
  const frame = box.parentElement;
  const cutTop = () => { if (frame) frame.classList.toggle("cut-top", cy.elements().renderedBoundingBox().y1 < -1); };
  cy.on("viewport", cutTop);
  g.fit = () => (g.whole ? fitAll() : place());
  const saved = SFN_VIEW.get(viewKey);
  if (saved && saved.whole) { g.whole = true; g.fit(); } else if (saved) { cy.viewport(saved); g.moved = true; } else g.fit();
  const moved = () => { g.moved = true; g.whole = false; SFN_VIEW.set(viewKey, {zoom: cy.zoom(), pan: {...cy.pan()}}); };
  cy.on("dragpan scrollzoom pinchzoom", moved);
  g.zoom = (f) => {
    cy.zoom({level: Math.max(.3, Math.min(2, cy.zoom() * f)), renderedPosition: {x: box.clientWidth / 2, y: box.clientHeight / 2}});
    moved();
  };
  g.pan = (dx, dy) => { cy.panBy({x: dx, y: dy}); moved(); };
  // Fit shows all of the diagram (the text can get small), and it stays so through the 15 s redraw. If the bottom of
  // the container is not visible in a sticky detail panel, scroll the page first, then the panel, until all of the
  // container shows (the container fits in the panel). If that is not enough, fit to the visible part.
  g.reset = () => {
    g.moved = false; g.whole = true; SFN_VIEW.set(viewKey, {whole: true});
    if (sticky) {
      let short = box.clientHeight - seenOf();
      if (short > 1) { window.scrollBy({top: Math.ceil(short), behavior: "instant"}); fitDetail(); short = box.clientHeight - seenOf(); }
      if (short > 1 && panel.scrollHeight > panel.clientHeight) { panel.scrollTop += Math.ceil(short); moreBelow(panel); }
    }
    g.fit();
  };
  CYS.push(g);
  return {g, lit};
}

// The diagram container (keyboard: the arrow keys pan, + and - zoom, 0 fits) and its hint for screen readers
let SFN_N = 0;
function graphFrame(label) {
  const hint = h("span", {class: "sr-only", id: `sfn-keys-${++SFN_N}`, text: "Arrow keys pan, plus and minus zoom, 0 fits the graph."});
  const box = h("div", {class: "sfn-canvas", role: "img", tabindex: 0, "aria-label": label, "aria-describedby": hint.id,
    title: "Ctrl + scroll or pinch to zoom, drag to pan"});
  // A plain wheel scrolls the panel (Cytoscape does not get it). Only a pinch or Ctrl + wheel zooms the diagram.
  const wrap = h("div", {class: "sfn-frame"}, box, hint);
  wrap.addEventListener("wheel", (e) => { if (!e.ctrlKey && !e.metaKey) e.stopPropagation(); }, {capture: true});
  return {wrap, box};
}
// The row above the diagram: the console link and Copy ARN (one row on every page; Fit, − and + sit on the diagram)
function graphTools(consoleHref, arn) {
  return h("div", {class: "sfn-tools"}, consoleHref ? ext(consoleHref, "Open in Step Functions console") : null,
    arn ? copyButton(arn, "Copy ARN", "Copy the execution ARN") : null);
}
// Fit, − and + at the top right of the diagram (only if the diagram is drawn). In the DOM they come before the diagram,
// so that Tab stops on them first, as in the visual order.
function zoomTools(g) {
  const btn = (text, aria, fn) => h("button", {type: "button", class: "quiet small", "aria-label": aria, title: aria, onclick: fn}, text);
  return h("span", {class: "sfn-zoom", role: "group", "aria-label": "Zoom"}, btn("Fit", "Fit the graph", () => g.reset()),
    btn("−", "Zoom out", () => g.zoom(1 / 1.25)), btn("+", "Zoom in", () => g.zoom(1.25)));
}
function wireKeys(box, g) {
  box.addEventListener("keydown", (e) => {
    const step = 48;
    const act = {ArrowLeft: () => g.pan(step, 0), ArrowRight: () => g.pan(-step, 0), ArrowUp: () => g.pan(0, step),
      ArrowDown: () => g.pan(0, -step), "+": () => g.zoom(1.25), "=": () => g.zoom(1.25), "-": () => g.zoom(1 / 1.25),
      0: () => g.reset()}[e.key];
    if (act && !e.altKey && !e.ctrlKey && !e.metaKey) { e.preventDefault(); act(); }
  });
}
// The accessible name: which diagram, and the result of each state (not only colour and border)
function graphLabel(sm, lit) {
  const n = Object.keys((sm.definition && sm.definition.States) || {}).length;
  const said = [...lit].map(([k, v]) => `${k} ${LIT_WORD[v].toLowerCase()}`);
  return `Step Functions graph of ${sm.name}, ${plural(n, "state")}.${said.length ? ` ${cap(listJoin(said))}.` : ""}`;
}

// Stage page: the latest execution of that state machine (execution_arn of runs, improve loops, executions that wrote
// no run folder). Field 7 of the ARN is the name of the state machine.
function latestExecution(step, name) {
  const xs = [...(step.runs || []).filter((r) => r.execution_arn).map((r) => ({arn: r.execution_arn, time: r.execution_started || r.time})),
    ...(step.loops || []).map((x) => ({arn: x.arn, time: x.started})),
    ...(step.folderless || []).map((x) => ({arn: x.arn, time: x.started}))];
  return xs.filter((x) => String(x.arn).split(":")[6] === name)
    .sort((a, b) => String(b.time || "").localeCompare(String(a.time || "")))[0] || null;
}
// The execution of Latest at the top of the stage page (the execution itself, or a run with an execution). The diagram
// in the detail panel lights this one first, so that it shows the same item as the top.
function stageLatestArn(step) {
  const e = step.latest;
  if (!e) return null;
  if (e.kind === "execution") return e.id;
  const r = e.kind === "run" && (step.runs || []).find((x) => x.run_id === e.id && x.dir === e.dir);
  return (r && r.execution_arn) || null;
}

const sfnNotDeployed = () => cli("infra deploy PhysicalAiAutoOrchestration");
function mountSfn(slot) {
  const {keys, execution} = slot.sfn;
  if (typeof cytoscape === "undefined") {
    slot.replaceChildren(...keep([note("warn", "The graph library did not load. Refresh, or open the state machine in the Step " +
      "Functions console."), execution ? graphTools(slot.sfn.headLinked ? null : execution.console, execution.arn) : null]));
    return;
  }
  if (!cytoscape("layout", "dagre") && typeof cytoscapeDagre !== "undefined") cytoscape.use(cytoscapeDagre);
  const known = (k) => { const v = SM_VAL.get(k); return v && (v.ok || v.status === 404); };
  // The node widths use the theme's font: wait for it to load, so that a later font swap does not cut the names
  if (keys.every(known) && FONTS_OK) { sfnBlock(slot); return; }
  slot.replaceChildren(loading("Reading the state machine…"));
  Promise.all([...keys.map(loadMachine), fontsReady()]).then(() => { if (slot.isConnected) sfnBlock(slot); });
}

function sfnBlock(slot) {
  const {keys, execution, step, headLinked} = slot.sfn;
  // A page whose top links to the console of the same execution (a running run, the execution page) gets Copy ARN only
  const exTools = () => graphTools(headLinked ? null : execution.console, execution.arn);
  const val = (k) => SM_VAL.get(k) || {ok: false, status: 0, message: "Could not read the state machine."};
  const readErr = (v) => errorBlock("Could not read the state machine.", sentence(v.message), nextFor(v.message, v.status || undefined), true);
  // The execution page, or a run page with an execution: the state machine of that execution, lit from its history
  if (execution) {
    const v = val(execution.machine);
    if (!v.ok) {
      slot.replaceChildren(v.status === 404 ? h("p", {class: "empty-text", text: "This execution's state machine is no longer " +
        "deployed, so its graph cannot be drawn. The states are listed on the page."}) : readErr(v),
      exTools());
      return;
    }
    // The control row is above the diagram: with a tall diagram, the console link stays near the top of the panel
    const {wrap, box} = graphFrame("");
    slot.replaceChildren(exTools(), wrap);
    const {g, lit} = drawGraph(box, v.sm, execution, `${location.hash}|${execution.arn}`);
    box.setAttribute("aria-label", graphLabel(v.sm, lit));
    wireKeys(box, g);
    wrap.prepend(zoomTools(g));
    return;
  }
  // Stage page: one diagram. With 2 or more state machines, the user picks one. The state machines that are not
  // deployed go to a quiet note under the diagram.
  const vals = keys.map((k) => [k, val(k)]);
  const up = vals.filter(([, v]) => v.ok);
  if (!up.length) {
    const err = vals.find(([, v]) => v.status !== 404);
    const gated = vals.length && vals.every(([, v]) => v.gateOff);
    // Deployed without the gate: the gate to deploy with (the infra deploy line from the server, one line per gate)
    const cmds = [...new Set(vals.map(([, v]) => v.command).filter(Boolean))];
    // Not deployed: one quiet line and a closed Deploy it (the rows of the other steps do not repeat it)
    const deploy = (say, cs) => [h("p", {class: "sfn-off"}, say), h("details", {class: "disclosure", "data-key": `sfn-deploy|${step.id}`},
      h("summary", {text: "Deploy it"}), h("div", {class: "cmds"}, cs.map((c) => copyCmd(c))))];
    slot.replaceChildren(...(err ? [readErr(err[1])] : gated ? deploy(sentence(vals[0][1].message), cmds)
      : deploy("Not deployed: runs start on their own instance.", [sfnNotDeployed()])));
    return;
  }
  const newest = (k) => { const v = val(k); return v.ok ? latestExecution(step, v.sm.name) : null; };
  // Before a pick: the state machine of Latest at the top of the stage page, or else the one with the newest execution
  const headArn = stageLatestArn(step);
  const headKey = headArn && (up.find(([, v]) => v.sm.name === String(headArn).split(":")[6]) || [])[0];
  let pick = SFN_PICK.get(step.id);
  if (!keys.includes(pick)) {
    pick = headKey || up.map(([k]) => [k, newest(k)]).filter(([, x]) => x).sort((a, b) => String(b[1].time).localeCompare(String(a[1].time)))
      .map(([k]) => k)[0] || up[0][0];
  }
  const body = h("div", {class: "sfn-body"});
  // Choice buttons only for the deployed state machines (and the ones the read failed for: they show the reason). The
  // name goes to the title, and after a pick to the monospace line below. The state machines that are not deployed
  // (a deploy without their gate) go to one quiet note, with their names grouped by gate.
  const shown = keys.filter((k) => val(k).status !== 404);
  const off = keys.filter((k) => !shown.includes(k));
  if (!shown.includes(pick)) pick = shown[0];
  const buttons = shown.map((k) => {
    const b = h("button", {type: "button", "data-key": k, title: val(k).ok ? val(k).sm.name : null}, machineLabel(k));
    b.addEventListener("click", () => { SFN_PICK.set(step.id, k); show(k); });
    return b;
  });
  const picker = shown.length > 1 ? h("div", {class: "sfn-pick", role: "group", "aria-label": "State machine"}, buttons) : null;
  const byGate = new Map();
  for (const k of off) { const g = val(k).gate || ""; byGate.set(g, [...(byGate.get(g) || []), machineLabel(k)]); }
  // The words Not deployed alone suggest that a working stage cannot run: say how those steps run. The note names only
  // these machines, so under a deployed one it must not read as if the stage had none
  const offNote = off.length ? h("p", {class: "sfn-off"}, off.every((k) => val(k).gateOff)
    ? "State machines off: " : "These steps have no state machine and start on their own instance: ",
    [...byGate].flatMap(([g, names], i) => [i ? "; " : null, listJoin(names), g ? [" (", settingCode(g), ")"] : null]), ".") : null;
  const offCmds = [...new Set(off.map((k) => val(k).command).filter(Boolean))];
  // A machine that is off needs its gate in pai.toml before the deploy: the deploy alone adds no machine
  const gates = [...byGate.keys()].filter(Boolean);
  const offFix = offCmds.length ? h("details", {class: "disclosure", "data-key": `sfn-off|${step.id}`},
    h("summary", {text: "Deploy them"}),
    gates.length ? h("p", {class: "note"}, "First set ", gates.flatMap((g, i) => [i ? " and " : null, settingCode(g)]),
      " in pai.toml, then deploy:") : null,
    h("div", {class: "cmds"}, offCmds.map((c) => copyCmd(c)))) : null;
  slot.replaceChildren(...keep([picker, body, offNote, offFix]));
  function show(k) {
    dropGraphs(body);
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.key === k));
    const v = val(k);
    if (!v.ok) {
      body.replaceChildren(v.status === 404 ? empty(v.gateOff ? sentence(v.message)
        : "This state machine is not deployed. Its runs start on EC2 directly.") : readErr(v));
      return;
    }
    const sm = v.sm;
    const latest = k === headKey ? {arn: headArn} : latestExecution(step, sm.name);
    // The stage's Latest is a run whose execution is not recorded (a catalogue row without its ARN): an older
    // execution of this machine is not its Latest, so the line says it is an earlier one
    const unrec = !headArn && !!step.latest && step.latest.kind === "run";
    const older = unrec && !!latest && String(latest.time || "") < String(step.latest_time || "");
    const head = h("p", {class: "sfn-name", title: sm.name, text: `${machineLabel(k)} state machine`});
    const {wrap, box} = graphFrame(`Step Functions graph of ${sm.name}`);
    // As on the run page
    const newest = h("div", {class: "sfn-newest"});
    const det = h("details", {class: "disclosure sfn-later"}, h("summary", {text: "Show graph"}));
    body.replaceChildren(head, newest, graphTools(sm.console), det);
    let read = null;   // [execution, error] once read
    const draw = () => {
      if (!det.open || !read || !det.isConnected || det.contains(wrap)) return;
      det.append(wrap);
      const {g, lit} = drawGraph(box, sm, read[0], `${location.hash}|${k}`);
      box.setAttribute("aria-label", graphLabel(sm, lit));
      wireKeys(box, g);
      wrap.prepend(zoomTools(g));
    };
    const got = (x, err) => {
      read = [x, err];
      newest.replaceChildren(...keep([
        err ? note("warn", [`Could not read the newest execution: ${maskErr(sentence(err))} `, prose(nextFor(err, 502)),
          " The graph is drawn without its states."]) : null,
        older && x ? h("p", {class: "empty-text", text: "The latest run's execution is not recorded. The newest recorded one:"}) : null,
        x ? h("p", {class: "newest-line"}, h("span", {class: "newest-label", text: older ? "Earlier execution" : "Latest execution"}),
          idLink(`#/exec/${enc(x.arn)}`, x.name),
          h("span", {class: "newest-state"}, statusPill(x.status), x.started ? h("span", {class: "newest-when"}, ", started ",
            timeEl(x.started)) : null))
          // The console has none either: the latest run may have started on its own instance
          : err ? null : h("p", {class: "empty-text", text: `No ${machineLabel(k)} execution yet.`})]));
      draw();
    };
    det.addEventListener("toggle", () => { if (det.open) SFN_OPEN.add(step.id); else SFN_OPEN.delete(step.id); draw(); });
    if (SFN_OPEN.has(step.id)) det.open = true;
    if (!latest) { got(null); return; }
    const hit = EXEC_VAL.get(latest.arn);
    if (hit && Date.now() - hit.at < 10000) { got(hit.x); return; }
    newest.replaceChildren(loading("Reading the newest execution…"));
    api("/api/execution", {arn: latest.arn}).then((x) => { EXEC_VAL.set(latest.arn, {at: Date.now(), x}); got(x); },
      (e) => got(null, e.message || String(e)));
  }
  show(pick);
}

// items [{name, at, took, strong}] in seconds. o: {end, label}. A bar is not a state: one neutral colour, the longest a
// little brighter. The caller adds the table. null if nothing can be drawn.
const PHASE_LABEL = 28;
const shortPhase = (s) => { const t = String(s); if (t.length <= PHASE_LABEL) return t;
  const cut = t.slice(0, PHASE_LABEL).replace(/[\s,:;(/-]+\S*$/, ""); return `${cut || t.slice(0, PHASE_LABEL)}…`; };
function phaseTicks(end) {
  const steps = [10, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600];
  const step = steps.find((x) => end / x <= 6) || Math.ceil(end / 6 / 3600) * 3600;
  const out = [];
  for (let t = 0; t <= end + 1e-6; t += step) out.push(t);
  return out;
}
function waterfall(items, o) {
  const end = o.end;
  if (!(end > 0) || !items.length) return null;
  const pct = (v) => `${Math.max(0, Math.min(100, (100 * v) / end))}%`;
  const ticks = phaseTicks(end);
  const axis = h("div", {class: "phase-axis", "aria-hidden": "true"}, h("span", {class: "phase-axis-pad"}),
    h("span", {class: "phase-scale"}, ticks.map((t) => { const x = h("span", {class: "phase-tick", text: t ? limitText(t / 60) : "0"});
      x.style.left = pct(t); return x; })), h("span", {class: "phase-axis-pad"}));
  const rows = items.map((t, n) => {
    const at = t.at, d = t.took, full = t.name;
    const bar = h("span", {class: `phase-bar${t.strong ? " is-longest" : ""}`});
    bar.style.left = pct(at);
    bar.style.width = `max(2px, ${pct(d)})`;
    const say = `${full}: starts +${dur(at)}, takes ${dur(d) || "0 s"}${t.strong ? ", the longest" : ""}`;
    const row = h("li", {class: "phase-row", tabindex: n ? "-1" : "0", "aria-label": say},
      h("span", {class: "phase-label", text: shortPhase(full)}),
      h("span", {class: "phase-track"}, ticks.map((x) => { const g = h("span", {class: "phase-grid"}); g.style.left = pct(x); return g; }), bar),
      h("span", {class: "phase-dur", text: dur(d) || "—"}));
    const show = () => showPhaseTip(row, bar, full, at, d, t.strong);
    row.addEventListener("pointerenter", show);
    row.addEventListener("focus", () => { TIP_KEEP = {row, show}; show(); });
    row.addEventListener("pointerleave", () => { if (document.activeElement !== row) hideTip(); });
    row.addEventListener("blur", () => { TIP_KEEP = null; hideTip(); });
    return row;
  });
  const list = h("ol", {class: "phase-chart", "aria-label": `${o.label} on one time axis, ${dur(end)} in all. Use the arrow keys to ` +
    `move between ${o.label.toLowerCase()}.`}, rows);
  list.addEventListener("keydown", (e) => {
    const i = rows.indexOf(document.activeElement);
    if (i < 0) return;
    const j = e.key === "ArrowDown" ? i + 1 : e.key === "ArrowUp" ? i - 1 : e.key === "Home" ? 0 : e.key === "End" ? rows.length - 1 : -2;
    if (j === -2) return;
    e.preventDefault();
    const k = Math.max(0, Math.min(rows.length - 1, j));
    rows[i].tabIndex = -1; rows[k].tabIndex = 0; rows[k].focus();
  });
  return h("div", {class: "phase-wrap"}, list, axis);
}
// The value first, the name last
function showPhaseTip(row, bar, full, at, d, isLongest) {
  showTipAt(row, bar, `${dur(d) || "0 s"}${isLongest ? ", the longest" : ""}`, [[null, `Starts +${dur(at) || "0 s"}`]], full);
}
// Above the anchor, else below it, inside the panel of el
function showTipAt(el, anchor, title, rows, foot) {
  if (!TIP) { TIP = h("div", {class: "chart-tip", "aria-hidden": "true", hidden: true}); document.body.append(TIP); }
  TIP.replaceChildren(...tipContent(title, rows, foot));
  TIP.hidden = false;
  const r = anchor.getBoundingClientRect(), plateEl = el.closest(".plate");
  const vw = Math.min(document.documentElement.clientWidth, plateEl ? plateEl.getBoundingClientRect().right : Infinity);
  const w = TIP.offsetWidth, ht = TIP.offsetHeight, top = parseFloat(tok("head")) + 8;
  const y = r.top - 8 - ht >= top ? r.top - 8 - ht : r.bottom + 8;
  TIP.style.left = `${Math.round(Math.max(8, Math.min(r.left, vw - w - 8)))}px`;
  TIP.style.top = `${Math.round(Math.max(top, y))}px`;
}
// One Tab stop. The keys move the focus, which shows the tooltip as a hover does
function rovingMarks(list, items, show) {
  items.forEach((el, i) => {
    el.tabIndex = i ? -1 : 0;
    el.addEventListener("pointerenter", () => show(i));
    el.addEventListener("focus", () => { TIP_KEEP = {row: el, show: () => show(i)}; show(i); });
    el.addEventListener("pointerleave", () => { if (document.activeElement !== el) hideTip(); });
    el.addEventListener("blur", () => { TIP_KEEP = null; hideTip(); });
  });
  list.addEventListener("keydown", (e) => {
    const i = items.indexOf(document.activeElement);
    if (i < 0) return;
    const j = ["ArrowDown", "ArrowRight"].includes(e.key) ? i + 1 : ["ArrowUp", "ArrowLeft"].includes(e.key) ? i - 1
      : e.key === "Home" ? 0 : e.key === "End" ? items.length - 1 : -2;
    if (j === -2) return;
    e.preventDefault();
    const k = Math.max(0, Math.min(items.length - 1, j));
    items[i].tabIndex = -1; items[k].tabIndex = 0; items[k].focus();
  });
}

// --- Benchmarks (js/bench.js) -------------------------------------------------------------------------------------
// Marks are neutral ink: a value is not a state. The caller adds each chart's table twin.
const fmtVal = (v) => (typeof v === "number" && Number.isFinite(v) ? String(Number(v.toPrecision(4))) : "—");
const signed = (v) => (typeof v === "number" && Number.isFinite(v) ? `${v > 0 ? "+" : ""}${fmtVal(v)}` : "—");
// rows: [{label, sub, mean, lo, hi, band, width, undrawn, state, tip: [title, rows, foot], say, cls}], better to the
// right. band: the policy's max_drop. o.shared: one scale for rows of one measure; else each row's own, as units
// differ. width: the largest possible gain, the scale of a row without an interval or band (few pairs). null if no
// row has a value.
function dotRows(rows, o) {
  const xs = rows.filter((r) => Number.isFinite(r.mean));
  if (!xs.length) return null;
  const reach = (r) => Math.max(...[r.mean, r.lo, r.hi, r.band].filter(Number.isFinite).map(Math.abs), 0);
  const own = (r) => [r.lo, r.hi, r.band].some(Number.isFinite);
  const span = (r) => (Number.isFinite(r.width) && r.width > 0 ? r.width : null);
  const shared = o.shared && (xs.length > 1 || rows.some(own)) ? (Math.max(...rows.map(reach)) * 1.15) || 1 : null;
  const pct = (v, dom) => `${50 + (50 * Math.max(-dom, Math.min(dom, v))) / dom}%`;
  const items = rows.map((r) => {
    const dom = shared || (own(r) ? (reach(r) * 1.15) || 1 : span(r));
    const track = h("span", {class: "dot-track"});
    if (!dom) {
      track.append(h("span", {class: "dot-zero"}), h("span", {class: "dot-none", text: r.undrawn || "Not drawn"}));
      return h("li", {class: "dot-row", "aria-label": r.say},
        h("span", {class: "dot-label"}, h("code", {text: r.label}), r.sub ? h("span", {class: "dot-sub", text: r.sub}) : null),
        track, h("span", {class: "dot-state"}, r.state || ""));
    }
    if (Number.isFinite(r.band) && r.band > 0) {
      const b = h("span", {class: "dot-band"});
      b.style.left = pct(-r.band, dom);
      b.style.width = `calc(50% - ${pct(-r.band, dom)})`;
      track.append(b);
    }
    track.append(h("span", {class: "dot-zero"}));
    let dot = null;
    if (Number.isFinite(r.mean)) {
      if (Number.isFinite(r.lo) && Number.isFinite(r.hi)) {
        const ci = h("span", {class: "dot-ci"});
        ci.style.left = pct(r.lo, dom);
        ci.style.width = `calc(${pct(r.hi, dom)} - ${pct(r.lo, dom)})`;
        track.append(ci);
      }
      dot = h("span", {class: "dot-mark"});
      dot.style.left = pct(r.mean, dom);
      track.append(dot);
    }
    return h("li", {class: `dot-row${r.cls ? ` ${r.cls}` : ""}`, "aria-label": r.say},
      h("span", {class: "dot-label"}, h("code", {text: r.label}), r.sub ? h("span", {class: "dot-sub", text: r.sub}) : null),
      track, h("span", {class: "dot-state"}, r.state || ""));
  });
  const list = h("ol", {class: "dot-chart", "aria-label": `${o.label}. Use the arrow keys to move between the rows.`}, items);
  rovingMarks(list, items, (i) => {
    const t = rows[i].tip;
    showTipAt(items[i], items[i].querySelector(".dot-mark") || items[i], ...t);
  });
  return h("div", {class: "dot-wrap"}, h("div", {class: "dot-axis", "aria-hidden": "true"}, h("span"),
    h("span", {class: "dot-scale"}, h("span", {text: "worse"}), h("span", {text: "0"}), h("span", {text: "better"})), h("span")),
  list);
}
// Each run's mean and its 95 % interval. Overlapping paired runs can still differ: the head-to-head tests that.
// rows: [{label (text or a node), sub, mean, lo, hi, ref, state, tip, say, cls}]. o: {label, dir, bounds ([lower,
// upper], null: open), fmt}. null if no row has a value.
function spanRows(rows, o) {
  const fmt = o.fmt || fmtVal;
  const vals = rows.flatMap((r) => [r.mean, r.lo, r.hi]).filter(Number.isFinite);
  if (!vals.length) return null;
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const [bl, bh] = o.bounds || [];
  // A rate or a count never reads below 0, and a measure never past its bounds
  const floor = Number.isFinite(bl) ? bl : lo >= 0 ? 0 : -Infinity, ceil = Number.isFinite(bh) ? bh : Infinity;
  if (hi === lo) { lo -= Math.abs(lo) * .1 || 1; hi += Math.abs(hi) * .1 || 1; }
  const pad = (hi - lo) * .06;
  lo = Math.max(floor, lo - pad); hi = Math.min(ceil, hi + pad);
  if (hi <= lo) { lo = Number.isFinite(bl) ? bl : lo - 1; hi = Number.isFinite(bh) ? bh : hi + 1; }
  const pct = (v) => `${(100 * (v - lo)) / (hi - lo)}%`;
  const items = rows.map((r) => {
    const track = h("span", {class: "dot-track"});
    if (Number.isFinite(r.lo) && Number.isFinite(r.hi)) {
      const ci = h("span", {class: "dot-ci"});
      ci.style.left = pct(r.lo);
      ci.style.width = `calc(${pct(r.hi)} - ${pct(r.lo)})`;
      track.append(ci);
    }
    if (Number.isFinite(r.mean)) {
      const dot = h("span", {class: "dot-mark"});
      dot.style.left = pct(r.mean);
      track.append(dot);
    }
    return h("li", {class: `dot-row${r.ref ? " is-ref" : ""}${r.cls ? ` ${r.cls}` : ""}`, "aria-label": r.say},
      h("span", {class: "dot-label"}, typeof r.label === "string" ? h("code", {text: r.label}) : r.label,
        r.sub ? h("span", {class: "dot-sub"}, r.sub) : null),
      track, h("span", {class: "dot-state"}, r.state || ""));
  });
  const list = h("ol", {class: "dot-chart", "aria-label": `${o.label}. Use the arrow keys to move between the rows.`}, items);
  rovingMarks(list, items, (i) => showTipAt(items[i], items[i].querySelector(".dot-mark") || items[i], ...rows[i].tip));
  const cue = o.dir === "higher" ? "better →" : o.dir === "lower" ? "← better" : "";
  return h("div", {class: "dot-wrap"}, h("div", {class: "dot-axis", "aria-hidden": "true"}, h("span"),
    h("span", {class: "dot-scale"}, h("span", {text: fmt(lo)}), h("span", {class: "dot-cue", text: cue}),
      h("span", {text: fmt(hi)})), h("span")),
  list);
}
// Oldest first. The reference subject (main) is a line with its 95 % interval as a band. points: [{x, mean, lo, hi,
// main, title, foot}]. o: {label, n (runs on the x axis), first, last (date labels), fmt}. null without a value
function historyChart(points, o) {
  const fmt = o.fmt || fmtVal;
  const xs = points.filter((p) => Number.isFinite(p.mean));
  if (!xs.length) return null;
  const vals = xs.flatMap((p) => [p.mean, p.lo, p.hi]).filter(Number.isFinite);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (hi === lo) { lo -= Math.abs(lo) * .1 || 1; hi += Math.abs(hi) * .1 || 1; }
  const pad = (hi - lo) * .08;
  lo -= pad; hi += pad;
  const X = (x) => (o.n > 1 ? (100 * x) / (o.n - 1) : 50), Y = (v) => 100 - (100 * (v - lo)) / (hi - lo);
  const main = xs.filter((p) => p.main).sort((a, b) => a.x - b.x);
  const band = main.filter((p) => Number.isFinite(p.lo) && Number.isFinite(p.hi));
  const lines = svg("svg", {class: "hist-lines", viewBox: "0 0 100 100", preserveAspectRatio: "none", "aria-hidden": "true",
    focusable: "false"},
  keep([band.length > 1 ? svg("polygon", {class: "hist-band", points: [...band.map((p) => `${X(p.x)},${Y(p.hi)}`),
    ...[...band].reverse().map((p) => `${X(p.x)},${Y(p.lo)}`)].join(" ")}) : null,
  main.length > 1 ? svg("polyline", {class: "hist-line", "vector-effect": "non-scaling-stroke",
    points: main.map((p) => `${X(p.x)},${Y(p.mean)}`).join(" ")}) : null]));
  const marks = xs.map((p) => {
    const el = h("span", {class: `hist-pt${p.main ? " is-main" : ""}`, role: "img", "aria-label": `${p.title}: ${p.foot}`});
    el.style.left = `${X(p.x)}%`;
    el.style.top = `${Y(p.mean)}%`;
    return el;
  });
  const plot = h("div", {class: "hist-plot", role: "group", "aria-label": `${o.label}. Use the arrow keys to move between the points.`},
    lines, marks);
  rovingMarks(plot, marks, (i) => showTipAt(marks[i], marks[i], xs[i].title, [], xs[i].foot));
  return h("div", {class: "hist-chart"},
    h("div", {class: "hist-y", "aria-hidden": "true"}, h("span", {text: fmt(hi)}), h("span", {text: fmt(lo)})),
    plot, h("div", {class: "hist-x", "aria-hidden": "true"}, h("span", {text: o.first || ""}), h("span", {text: o.last || ""})));
}

export {CHART_OPEN, CHART_DATA, chartId, csvChart, closeChart, ACTIVITY, activitySection, dropCharts, mountActivity,
  sfnAbout, SM_P, SM_VAL, EXEC_VAL, machineLabel, smName, smWords, sfnPick, LIT_WORD, LIT_KIND, litStates, machineDef, dropGraphs,
  mountSfn, waterfall, fmtVal, signed, dotRows, spanRows, historyChart, lineFigures};

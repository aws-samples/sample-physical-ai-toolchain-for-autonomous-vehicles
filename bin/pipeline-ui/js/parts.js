// The parts that every view uses: plates, sections, ⓘ, the detail panel, the page head, tables, run lists, the viewer

import {$, h, svg, enc, keep, mask, maskErr, link, code, prose, settingCode, runHref, runsDir, plural, cap, sentence, listJoin, ago, when, dash, none, timeEl, whenEl,
  utcCell, dur, between, soFar, size, mark, status, statusPill, stateOf, lookKind, ext, local, extMark, okTime, bucketWord, flagWords} from "./dom.js";
import {CONFIG, credErr, api, stepOfDir, cli, isCmd, withFlags, slower, redrawStart, redrawEnd} from "./api.js";
import {dropCharts, machineLabel, dropGraphs, mountSfn} from "./graphs.js";
import {refreshAll} from "./router.js";
import {camName} from "./cams.js";

// On the readout plate, the breadcrumb is the legend
const plate = (cls, ...kids) => h("section", {class: `plate ${cls}`}, keep(kids));
// keep: replaceChildren would turn null, false and "" into text. A part that is not a plate goes in the readout plate
function render(...nodes) {
  const xs = keep(nodes);
  dropCharts();
  $("view").replaceChildren(...(xs.length && xs.every((x) => x.classList && x.classList.contains("plate")) ? xs
    : [plate("readout", xs)]));
}
// --- Layout parts ----------------------------------------------------------------------------------------------------
// The count completes the heading ("Runs 11"). infoLabel replaces the ⓘ name "About …"
function section(title, opts, ...kids) {
  opts = opts || {};
  const head = title ? h("div", {class: "section-head"}, h(opts.level === 3 ? "h3" : "h2", {text: title}),
    opts.count !== undefined && opts.count !== null ? h("span", {class: "count", text: String(opts.count)}) : null,
    opts.info ? infoButton(opts.infoLabel || `About ${title.toLowerCase()}`, opts.info) : null,
    opts.status ? h("span", {class: "head-status"}, opts.status) : null,
    opts.note ? h("span", {class: "note-text"}, opts.note) : null,
    h("span", {class: "spacer"}), opts.tools ? h("div", {class: "tools"}, opts.tools) : null) : null;
  return h("section", {class: `section${opts.cls ? ` ${opts.cls}` : ""}${opts.selected ? " selected" : ""}`, id: opts.id}, head, ...kids);
}
const readout = (label, value, hint) => h("div", {class: "readout-cell"}, h("div", {class: "label", text: label}),
  h("div", {class: "value"}, value), hint ? h("div", {class: "hint"}, hint) : null);

// --- ⓘ and popovers: the text that explains a heading (the view shows only headings, data and actions) ---------------
// The popover attribute gives light dismiss, and the top layer keeps the panel's scroll from clipping it
let POP_N = 0;
let OPEN_POP = null;   // [button, popover]
// Runs when the open popover closes and leaves none open (router.js: the redraw that it held)
let POP_CLOSED = null;
const onPopoverClosed = (fn) => { POP_CLOSED = fn; };
function popClosed(pop) {
  if (!OPEN_POP || OPEN_POP[1] !== pop) return;
  OPEN_POP = null;
  if (POP_CLOSED) POP_CLOSED();
}
const HAS_POPOVER = typeof HTMLElement !== "undefined" && "showPopover" in HTMLElement.prototype;
function infoIcon() {
  return svg("svg", {viewBox: "0 0 16 16", width: 16, height: 16, "aria-hidden": "true", focusable: "false"},
    svg("circle", {cx: 8, cy: 8, r: 6.5}), svg("circle", {cx: 8, cy: 5, r: .9, class: "dot"}), svg("path", {d: "M8 7.25V11.5"}));
}
function placePopover(btn, pop) {
  const r = btn.getBoundingClientRect();
  const vw = document.documentElement.clientWidth, vh = window.innerHeight;
  // scrollHeight counts what a max height cuts off. No reset: it would lose the inner scroll, and an inner scroll
  // places it again
  const w = pop.offsetWidth, ph = pop.scrollHeight + pop.offsetHeight - pop.clientHeight;
  // A button in the right half (a masthead lamp) aligns right edges
  let left = r.left + r.width / 2 > vw / 2 ? r.right - w : r.left;
  left = Math.max(8, Math.min(left, vw - w - 8));
  // The room is its max height: a tall one scrolls inside, so Tab never moves into fields off screen
  const below = vh - r.bottom - 16, above = r.top - 16;
  const up = ph > below && (ph <= above || above > below);
  const room = Math.max(0, up ? above : below);
  pop.style.maxHeight = `${Math.round(room)}px`;
  const top = up ? r.top - 8 - Math.min(ph, room) : r.bottom + 8;
  pop.style.left = `${Math.round(left)}px`;
  pop.style.top = `${Math.round(Math.max(8, top))}px`;
}
function closePopovers() {
  if (!OPEN_POP) return;
  const [, pop] = OPEN_POP;
  if (HAS_POPOVER) { if (pop.matches(":popover-open")) pop.hidePopover(); } else popToggle(OPEN_POP[0], pop, false);
}
function popToggle(btn, pop, open) {
  // No popover attribute: hidden opens and closes it
  pop.hidden = !open;
  btn.setAttribute("aria-expanded", String(open));
  if (open) { OPEN_POP = [btn, pop]; placePopover(btn, pop); } else popClosed(pop);
}
// pop must come right after btn, so Tab moves into it
function wirePopover(btn, pop) {
  btn.setAttribute("aria-expanded", "false");
  btn.setAttribute("aria-controls", pop.id);
  // Focus must not hide under an open popover: close it when focus leaves both
  const leave = (e) => {
    const to = e.relatedTarget;
    if (!to || btn.contains(to) || pop.contains(to)) return;
    if (HAS_POPOVER) { if (pop.matches(":popover-open")) pop.hidePopover(); } else if (!pop.hidden) popToggle(btn, pop, false);
  };
  btn.addEventListener("focusout", leave);
  pop.addEventListener("focusout", leave);
  // A keyboard open focuses the popover: a screen reader reads it, the arrow keys scroll it, the next Tab keeps it open
  let byKey = false, escaped = false;
  btn.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") byKey = true; });
  btn.addEventListener("pointerdown", () => { byKey = false; });
  pop.addEventListener("keydown", (e) => { if (e.key === "Escape") escaped = true; });
  const focusIn = () => { if (byKey) pop.focus({preventScroll: true}); byKey = false; };
  if (!HAS_POPOVER) {
    pop.hidden = true;
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (OPEN_POP && OPEN_POP[1] !== pop) closePopovers();
      popToggle(btn, pop, pop.hidden);
      if (!pop.hidden) focusIn();
    });
    return;
  }
  pop.setAttribute("popover", "auto");
  let wasOpen = false;   // light dismiss closes it before the click: do not reopen it
  btn.addEventListener("pointerdown", () => { wasOpen = pop.matches(":popover-open"); });
  btn.addEventListener("click", () => {
    const open = pop.matches(":popover-open");
    if (wasOpen || open) { wasOpen = false; if (open) pop.hidePopover(); return; }
    pop.showPopover();
    placePopover(btn, pop);   // before it paints: no flicker
    focusIn();
  });
  pop.addEventListener("toggle", (e) => {
    const open = e.newState === "open";
    btn.setAttribute("aria-expanded", String(open));
    if (open) OPEN_POP = [btn, pop]; else popClosed(pop);
    if (!open && escaped && btn.isConnected) btn.focus({preventScroll: true});
    escaped = false;
  });
}
// The router calls it after each draw
function forgetPopover() { if (OPEN_POP && !OPEN_POP[1].isConnected) OPEN_POP = null; }
// A redraw would close it (router.js formInUse)
const openPopover = () => {
  const pop = OPEN_POP && OPEN_POP[1];
  return pop && pop.isConnected && (HAS_POPOVER ? pop.matches(":popover-open") : !pop.hidden) ? pop : null;
};
// ctx-default: a popover opened from the masthead (a lamp) takes the page's theme values, not the masthead's
function popover(label, ...content) {
  return h("div", {class: "popover ctx-default", id: `pop-${++POP_N}`, role: "dialog", "aria-label": label, tabindex: -1}, keep(content));
}
// Put it right next to the heading it explains
function infoButton(label, ...content) {
  // A string is a paragraph. Code inside a sentence needs an h("p", …)
  const pop = popover(label, keep(content).map((c) => (typeof c === "string" ? h("p", {}, prose(c)) : c)));
  const btn = h("button", {type: "button", class: "info-btn", "aria-label": label, title: label}, infoIcon());
  wirePopover(btn, pop);
  return h("span", {class: "info-wrap"}, btn, pop);
}
if (typeof window !== "undefined") {
  const follow = () => { if (OPEN_POP) placePopover(...OPEN_POP); };
  window.addEventListener("scroll", follow, {capture: true, passive: true});
  window.addEventListener("resize", follow);
  if (!HAS_POPOVER) {
    document.addEventListener("click", (e) => { if (OPEN_POP && !OPEN_POP[1].contains(e.target)) closePopovers(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && OPEN_POP) { const [b] = OPEN_POP; closePopovers(); b.focus(); } });
  }
}

// --- Detail panel ----------------------------------------------------------------------------------------------------
// closed: a details, its summary beside the legend. data-key keeps it open across reloads (router.js restore).
// A summary cannot hold a button (ⓘ), so the info is the first paragraph
function dgroup(legend, opts, ...kids) {
  opts = opts || {};
  const cls = `dgroup${opts.cls ? ` ${opts.cls}` : ""}`;
  if (opts.closed) {
    return h("details", {class: `${cls} dgroup-fold`, "data-key": `panel|${legend}`},
      h("summary", {class: "plate-head"}, h("h2", {class: "legend", text: legend}),
        opts.summary ? h("span", {class: "dgroup-sum"}, opts.summary) : null),
      ...(opts.info ? (Array.isArray(opts.info) ? opts.info : [opts.info]).map((x) => (typeof x === "string"
        ? h("p", {class: "dgroup-about"}, prose(x)) : x)) : []), keep(kids));
  }
  return h("section", {class: cls, "aria-label": legend},
    h("div", {class: "plate-head"}, h("h2", {class: "legend", text: legend}), opts.info ? infoButton(`About ${legend.toLowerCase()}`,
      opts.info) : null, h("span", {class: "spacer"}), opts.tools || null), keep(kids));
}
function renderDetail(...groups) {
  const aside = $("detail");
  // Commands is always the last group (below 960 px, the page's last block)
  const last = (x) => (x instanceof Element && x.classList.contains("cmds-group") ? 1 : 0);
  const xs = keep(groups).sort((a, b) => last(a) - last(b));
  dropGraphs();   // no leftover ResizeObserver or canvas
  aside.replaceChildren(...xs);
  aside.hidden = !xs.length;
  dockCommands();
  nameDetail(aside);
  for (const slot of aside.querySelectorAll(".sfn-graph")) mountSfn(slot);
}
// commandsSection leaves a hidden marker in the main column: its group replaces the panel's, open if that one was.
// The router and renderDetail call it after each draw
function dockCommands() {
  const aside = $("detail");
  for (const m of document.querySelectorAll("#view .cmds-dock")) {
    const g = m.dockGroup;
    if (!g || g.isConnected) continue;
    const old = aside.querySelector(":scope > .cmds-group");
    if (old) { g.open = old.open; old.replaceWith(g); } else aside.append(g);
    aside.hidden = false;
  }
  dockAbout();
}
// Below 960 px the panel moves under the page (app.css): About moves again when the width crosses it
const PANEL_MQ = typeof matchMedia !== "undefined" ? matchMedia("(max-width: 959px)") : null;
if (PANEL_MQ) PANEL_MQ.addEventListener("change", () => dockAbout());
// About goes to the panel's top, or stays in the head when no panel group shows. A redraw of the panel alone makes it
// again from data-about
function dockAbout() {
  const aside = $("detail"), head = $("view").querySelector(".page-head[data-about]");
  if (!aside || !head) return;
  const kids = (el) => (el ? [...el.children] : []), isAbout = (x) => x.classList.contains("about-btn");
  const shown = (x) => !x.hidden && getComputedStyle(x).display !== "none";   // also not hidden by app.css
  const cluster = kids(head).find((x) => x.classList.contains("head-actions")) || null;
  const inHead = kids(cluster).find(isAbout), docked = kids(aside).find(isAbout);
  const panel = shown(aside) && kids(aside).some((x) => x.classList.contains("dgroup") && shown(x));
  if (!panel && !cluster) return;
  const btn = inHead || docked || aboutButton(head.dataset.about), had = document.activeElement;
  if (docked && docked !== btn) docked.remove();
  if (panel ? aside.firstElementChild !== btn : !inHead) (panel ? aside : cluster).prepend(btn);
  if (cluster) cluster.hidden = !cluster.children.length;
  // a move takes the focus off About: give it back
  if (had && (had === inHead || had === docked) && document.activeElement !== btn) btn.focus({preventScroll: true});
}
// Name the panel from its group legends, so Tab into it tells what it holds
function nameDetail(aside) {
  const legends = [...aside.querySelectorAll(":scope > .dgroup:not([hidden]) > .plate-head .legend")].map((l) => l.textContent);
  aside.setAttribute("aria-label", legends.length ? `Details: ${listJoin(legends)}` : "Details");
  fitDetail();
}
// .shell's bottom padding, so at the page's end the panel is not pushed up under the masthead
const detailGap = (d) => parseFloat(getComputedStyle(d.closest(".shell") || d).paddingBottom) || 16;
const stuckHeight = (d, cs) => window.innerHeight - (parseFloat(cs.top) || 0) - detailGap(d);
// After a load the panel starts lower than when stuck: with the CSS height its last row never scrolls into view
function fitDetail() {
  const d = $("detail");
  if (!d || d.hidden) return;
  const cs = getComputedStyle(d);
  if (cs.position !== "sticky") {   // below 960 px: no inner scroll
    if (d.style.maxHeight) d.style.maxHeight = "";
    d.classList.remove("more-below");
    scrollFocus(d, false);
    return;
  }
  const top = Math.max(d.getBoundingClientRect().top, parseFloat(cs.top) || 0);
  const mh = `${Math.max(200, Math.floor(window.innerHeight - top - detailGap(d)))}px`;
  if (d.style.maxHeight !== mh) d.style.maxHeight = mh;
  moreBelow(d);
  scrollFocus(d, d.scrollHeight > d.clientHeight + 1);
}
// A panel that scrolls takes focus: Tab cannot reach text-only facts. The tabindex stays while it has focus (focus
// would drop to body)
function scrollFocus(d, on) {
  if (on && d.getAttribute("tabindex") !== "0") d.setAttribute("tabindex", "0");
  else if (!on && d.hasAttribute("tabindex") && document.activeElement !== d) d.removeAttribute("tabindex");
}
// A fade shows that more is below: overlay scrollbars stay hidden until touched
const moreBelow = (d) => d.classList.toggle("more-below", d.scrollHeight - d.scrollTop - d.clientHeight > 1);
const hasFact = (v) => v !== null && v !== undefined && v !== "" && !(Array.isArray(v) && !keep(v).length);
const facts = (pairs) => kv(pairs.filter(([, v]) => hasFact(v)));
const factsPanel = (legend, pairs, opts) => (pairs.some(([, v]) => hasFact(v)) ? dgroup(legend, opts || {}, facts(pairs)) : null);
// mountSfn draws it. The execution's states light the graph; step (/api/step) finds the newest execution. headLinked:
// the page head links the console, so the graph shows only Copy ARN
function sfnSlot(keys, execution, label, step, headLinked) {
  const slot = h("div", {class: "sfn-graph", role: "group", "aria-label": label || "Step Functions graph",
    "data-keys": keys.join(" "), "data-execution": execution ? execution.arn : null});
  slot.sfn = {keys, execution: execution || null, step: step || null, headLinked: !!headLinked};
  return slot;
}
// warn: a real warning. wait: a decision or a look that waits for you, nothing broke
const note = (kind, ...kids) => h("p", {class: `note ${kind}`}, kind === "warn" ? mark("caution") : kind === "wait" ? mark("info") : null,
  h("span", {}, kids));
const NEXT = "Refresh, or check that the UI is still running in its terminal.";
const NEXT_ADDRESS = "Check the address, or pick a stage on the line above.";
const CRED_NEXT = "Renew your credentials (aws sso login, or check AWS_PROFILE), then Refresh.";
const ROLE_NEXT = "Your role cannot read this. Check the read permissions in docs/pipeline-ui.md, then Refresh.";
const AGAIN_NEXT = "Refresh to try again.";
// lib/sfn.py our_execution: a 403 that is no denial
const NOT_OURS_NEXT = "No state machine of this deployment in this region has it: its machine is not deployed here, " +
  "or it is another region's. Open a stage's executions from the station line at the top.";
// st: the HTTP status, none with no response. A stage summary with state error from AWS comes as 502
function nextFor(msg, st) {
  if (credErr(msg)) return CRED_NEXT;
  if (/not an execution of a pai-auto state machine/i.test(String(msg || ""))) return NOT_OURS_NEXT;
  if (st === 403 || /AccessDenied|UnauthorizedOperation|not authorized/i.test(String(msg || ""))) return ROLE_NEXT;
  return st === 502 ? AGAIN_NEXT : NEXT;
}

// kind stopped: an execution that someone stopped shows its error and cause, but it is no failure and no alert
function errorBlock(title, message, next, retry, kind = "failed") {
  return h("div", {class: "error", role: kind === "failed" ? "alert" : null}, h("div", {class: "error-title"}, mark(kind),
    h("span", {text: title})),
    message ? h("div", {class: "error-msg", text: maskErr(message)}) : null,
    next || retry ? h("div", {class: "error-next"}, next ? h("span", {}, prose(next)) : null,
      retry ? h("button", {type: "button", onclick: refreshAll}, "Refresh") : null) : null);
}
// A failure that a reload cannot fix (400, not found) gets no Refresh. up: [name, address] of the page above
function errorBox(e, title, up) {
  const msg = sentence(e.message || String(e));
  const bad = e.status === 400 || (e.status === 404 && !/deployed/i.test(msg));
  if (bad && up) {
    const box = errorBlock(title || "Could not load this page.", msg, `Check the address, or open ${up[0]}.`, false);
    box.querySelector(".error-next").append(link(up[1], `Open ${up[0]}`, "btn"));
    return box;
  }
  // Not our execution: a Refresh does not help, and its words replace the server's line
  const ours = nextFor(msg, e.status) !== NOT_OURS_NEXT;
  return errorBlock(title || "Could not load this page.", ours ? msg : null, bad ? NEXT_ADDRESS : nextFor(msg, e.status), !bad && ours);
}
const loading = (text) => h("div", {class: "loading"}, mark("running"), h("span", {text: text || "Loading…"}));
// A placeholder bar: its class gives its size and place
const skel = (cls) => h("span", {class: `skel ${cls}`, "aria-hidden": "true"});
// One fade per wait (app.css skel-in starts at 150 ms): a redrawn shape goes on with its fade, so a quick draw still
// shows nothing and a shape that shows stays
function skelFade(el, old, set = (ms) => { el.style.animationDelay = ms; }) {
  const t0 = old && old.dataset.t0 ? Number(old.dataset.t0) : performance.now();
  el.dataset.t0 = String(t0);
  set(`${Math.round(150 - (performance.now() - t0))}ms`);
  return el;
}
// From 3 s a line counts the seconds, so a long first read never looks stopped. since: performance.now() at the wait's
// start (0: the page's load). A screen reader hears Loading, not the bars
function pageSkeleton({detail = false, say = "Still reading from AWS", since = performance.now()} = {}) {
  if (detail) {
    return skelFade(h("div", {class: "skel-detail"}, skel("skel-h2"),
      [1, 2, 3, 4].map(() => h("div", {class: "skel-fact"}, skel("skel-label"), skel("skel-value")))),
    document.querySelector("#detail .skel-detail"));
  }
  const secs = h("span", {class: "skel-secs"});
  const wait = h("p", {class: "skel-wait", role: "status"}, mark("running"), h("span", {class: "sr-only", text: "Loading"}),
    h("span", {"aria-hidden": "true"}, `${say} · `, secs));
  const count = () => {
    const s = Math.floor((performance.now() - since) / 1000);
    if (s >= 3) { wait.classList.add("shown"); secs.textContent = `${s} s`; }
  };
  count();   // a redrawn shape shows its count at once
  const tick = setInterval(() => {
    if (!wait.isConnected) { clearInterval(tick); return; }
    count();
  }, 1000);
  return skelFade(h("div", {class: "skel-page"}, wait, skel("skel-crumb"), skel("skel-title"), skel("skel-sub"),
    h("div", {class: "skel-lamps"}, skel("skel-lamp"), skel("skel-lamp"), skel("skel-lamp")), skel("skel-h2"),
    h("div", {class: "skel-rows"}, [1, 2, 3, 4, 5, 6].map(() => h("div", {class: "skel-row"},
      skel(""), skel(""), skel(""), skel(""))))), document.querySelector("#view .skel-page"));
}

function confirmDialog(title, rows, ok, kind) {
  return new Promise((resolve) => {
    const dlg = $("confirm"), okBtn = $("confirm-ok"), cancel = $("confirm-cancel");
    $("confirm-title").textContent = title;
    $("confirm-body").replaceChildren(kv(rows));
    okBtn.textContent = ok;
    okBtn.className = kind === "billed" ? "billed fill" : kind === "danger" ? "danger fill" : "primary";
    let done = false;
    const finish = (v) => { if (done) return; done = true; if (dlg.open) dlg.close(); resolve(v); };
    okBtn.onclick = () => finish(true);
    cancel.onclick = () => finish(false);
    dlg.onclose = () => finish(false);
    dlg.showModal();
    cancel.focus();   // for billed work and stops, Cancel comes first
  });
}

let CMD_N = 0;
// For a value that the view shows masked (an ARN)
function copyButton(text, label, aria) {
  const said = h("span", {class: "sr-only", role: "status"});
  const btn = h("button", {type: "button", class: "quiet", "aria-label": aria || label}, label);
  btn.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(text); btn.textContent = "Copied"; } catch (e) { btn.textContent = "Could not copy"; }
    said.textContent = btn.textContent;
    setTimeout(() => { btn.textContent = label; said.textContent = ""; }, 1600);
  });
  return h("span", {}, btn, said);
}
const PROFILE_TITLE = "The AWS profile of the UI's credentials: Copy copies its name";
// A Copy's accessible name: the line's first 8 words, masked, without the region and profile flags of every line
const COPY_SKIP = /^(--region|--src-region|--profile)$/;
const copyWhat = (text) => {
  const words = [];
  for (const [i, w, all] of String(text).split(/\s+/).map((x, j, xs) => [j, x, xs])) {
    if (!w || /^(AWS_PROFILE|--profile|--region|--src-region)=/.test(w) || COPY_SKIP.test(w) || (i && COPY_SKIP.test(all[i - 1]))) continue;
    words.push(w);
  }
  return mask(`${words.slice(0, 8).join(" ")}${words.length > 8 ? " …" : ""}`);
};
function copyCmd(line, o) {
  // The accessible name makes a page of Copy buttons read as a list of commands. data-key: a redraw returns focus to
  // the same button. o.raw: a workbench line, without the UI's flags
  const text = o && o.raw ? String(line) : withFlags(line);
  const id = `cmd-${++CMD_N}`;
  const said = h("span", {class: "sr-only", role: "status"});
  const btn = h("button", {type: "button", class: "quiet", "aria-label": `Copy ${(o && o.name) || copyWhat(text)}`,
    "aria-describedby": id, "data-key": `copy|${text}`}, "Copy");
  btn.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(text); btn.textContent = "Copied"; } catch (e) { btn.textContent = "Select and copy"; }
    said.textContent = btn.textContent;
    setTimeout(() => { btn.textContent = "Copy"; said.textContent = ""; }, 1600);
  });
  return h("div", {class: "cmd"}, h("code", {id}, cmdWords(text, o && o.keys)), btn, said);
}
// Copy copies the text unchanged. The line masks account IDs, the AWS profile's name (often a person's alias, on a
// shared screen) and a full hash after its first 12. It wraps between arguments, a long one after a / or a :.
// keys: the name of each hash, for its title
function cmdWords(text, keys) {
  let after = false;
  return String(text).split(" ").flatMap((w, i) => {
    const hide = after;
    after = w === "--profile";
    const m = /^(--profile=|AWS_PROFILE=)(.+)$/.exec(w);
    const hash = !hide && !m && /^[0-9a-f]{40,}$/.test(w);
    const shown = hide ? "…" : m ? `${m[1]}…` : hash ? `${w.slice(0, 12)}…` : mask(w);
    const parts = shown.split(/(?<=[/:])(?=.)/).flatMap((x, j) => [j ? h("wbr") : null, x]);
    const named = hash && keys && typeof keys[w] === "string" ? keys[w] : "";
    return [i ? " " : null, h("span", {class: "tok", title: hide || m ? PROFILE_TITLE : named ? `${named}: ${w}. Copy copies it whole`
      : hash ? `${w}: Copy copies it` : null}, parts)];
  });
}
// Commands live in two places. The panel's group holds every command of the page in task order. A tool page whose
// main column gives each step its lines (Pins) puts only its reads and due actions there, so no line shows twice.
// items: a line, [say, cmd], a list of items, or {say, cmd, where: "workbench", notes}
const isPair = (x) => Array.isArray(x) && x.length === 2 && typeof x[1] === "string" && !isCmd(x[0]);
const cmdItems = (xs) => (xs || []).flatMap((x) => (!x ? [] : typeof x === "string" ? [{cmd: x}]
  : isPair(x) ? [{say: x[0], cmd: x[1]}] : Array.isArray(x) ? cmdItems(x) : x.cmd ? [x] : []));
// Each command once, compared as Copy copies it: a repeat's label goes to the next line that has none. skip: the
// lines that the page shows already
function cmdList(items, skip) {
  const key = (x) => (x.where === "workbench" ? x.cmd : withFlags(x.cmd));
  const shown = new Set([...(skip || [])].map((c) => withFlags(c))), seen = new Set();
  let carry = null;
  return cmdItems(items).flatMap((x) => {
    if (shown.has(key(x))) return [];
    if (seen.has(key(x))) { carry = carry || x.say || null; return []; }
    seen.add(key(x));
    const y = !x.say && carry ? {...x, say: carry} : x;
    carry = null;
    return [y];
  });
}
// notes: [{say, copy}], what a command leaves out. Never part of the command's own Copy
const cmdNotes = (xs) => ((xs || []).length ? h("div", {class: "cmd-notes"},
  xs.map((x) => [h("p", {class: "cmd-left-say"}, prose(maskErr(x.say))), x.copy ? copyCmd(x.copy, {raw: true}) : null])) : null);
function commandsGroup(items, o) {
  o = o || {};
  const xs = cmdList(items, o.skip);
  if (!xs.length) return null;
  const row = (x) => [x.say ? h("p", {class: "cmd-say"}, typeof x.say === "string" ? prose(x.say) : x.say) : null,
    copyCmd(x.cmd, {raw: x.where === "workbench", keys: x.keys}), cmdNotes(x.notes)];
  const here = xs.filter((x) => x.where !== "workbench"), desk = xs.filter((x) => x.where === "workbench");
  // Folded, so the panel's facts come first. o.title: for a page with a Commands section of its own
  const g = dgroup(o.title || "Commands", {cls: "cmds-group", closed: true, summary: plural(xs.length, "command"),
    info: o.info || null},
  here.length ? h("div", {class: "cmds"}, here.map(row)) : null,
  desk.length ? [h("h3", {class: "cmds-sub", text: "On the workbench"}), o.desk || null, h("div", {class: "cmds"}, desk.map(row))] : null);
  if (o.id) g.id = o.id;
  return g;
}
// A hidden marker holds the group until dockCommands puts it in the panel. o.desk: the On the workbench note
function commandsSection(items, o) {
  o = o || {};
  const g = commandsGroup(items, {id: o.id || "page-cmds", desk: o.desk, skip: o.skip});
  if (!g) return null;
  const m = h("div", {class: "cmds-dock", hidden: true});
  m.dockGroup = g;
  return m;
}
// For commands known only after the panel draws. o.slot: the place of a detail page's commandsSection
function swapCommands(items, o) {
  if (o && o.slot) {
    const m = commandsSection(items, o);
    o.slot.replaceChildren(...keep([m]));
    if (m) dockCommands(); else { const old = $("detail").querySelector(":scope > .cmds-group"); if (old) old.remove(); }
    return;
  }
  const aside = $("detail"), old = aside.querySelector(":scope > .cmds-group"), g = commandsGroup(items, o);
  if (old && g) old.replaceWith(g); else if (old) old.remove(); else if (g) aside.append(g);
  aside.hidden = !aside.children.length;
  nameDetail(aside);
}
// Only when the state makes a command THE next action. The Commands group has it too, on purpose
function nextCmd(say, cmds, o) {
  const xs = [cmds].flat().filter(Boolean);
  return h("div", {class: `cmds next-cmd${o && o.cls ? ` ${o.cls}` : ""}`},
    say ? (say instanceof Element ? say : h("p", {class: "cmd-say"}, prose(say))) : null, xs.map((c) => copyCmd(c)));
}
// o.lines: the lines to show (default 2). o.kids: the content to show (Copy copies text)
function clampBox(text, o) {
  o = o || {};
  const box = h("div", {class: "clamp"}, h(o.mono ? "code" : "span", {class: `clamp-text${o.lines ? ` lines-${o.lines}` : ""}`,
    text: o.kids ? null : text}, o.kids || null));
  const toggle = h("button", {type: "button", class: "quiet clamp-more", "aria-expanded": "false", "aria-label": `Show all of ${o.name || "it"}`,
    onclick: () => { const open = box.classList.toggle("open"); toggle.textContent = open ? "Show fewer" : "Show all";
      // WCAG 2.5.3: the name starts with the button's words
      toggle.setAttribute("aria-label", `Show ${open ? "fewer" : "all"} of ${o.name || "it"}`);
      toggle.setAttribute("aria-expanded", String(open)); }}, "Show all");
  box.append(h("div", {class: "clamp-tools"}, toggle, o.copy ? copyButton(text, "Copy", `Copy ${o.name || "it"}`) : null));
  return box;
}
// An empty state says what is missing and how to start
const hintLines = (hint) => String(hint || "").split("\n").filter(Boolean)
  .map((l) => (isCmd(l) ? copyCmd(l) : h("p", {class: "empty-text"}, prose(sentence(l)))));
// text: a string (prose marks its code) or an array of nodes and strings
const empty = (text, ...kids) => h("div", {class: "empty"}, h("p", {class: "empty-text"}, Array.isArray(text) ? text : prose(text)), ...kids);
// How a page's work goes, for a reader new to it. A step's href makes it one link; current: the page's own step (no
// link). o.of: the count of steps (a screen reader hears "Step 2 of 9, Review, …")
const storySteps = (steps, o) => h("div", {class: `story${o.cls ? ` ${o.cls}` : ""}`},
  h("ol", {class: "story-steps", "aria-label": o.label}, steps.map((s, i) => {
    const sr = (text) => (o.of ? h("span", {class: "sr-only", text}) : null);
    const kids = [sr("Step "), h("span", {class: "story-n", "aria-hidden": o.of ? null : "true", text: String(s.n || i + 1)}),
      sr(` of ${o.of}, `), h("span", {class: "story-name", text: s.name}), s.optional ? sr(" (optional)") : null, sr(", "),
      s.say ? h("span", {class: "story-say", text: s.say}) : null, s.state ? h("span", {class: "story-state"}, s.state) : null];
    return h("li", {class: `story-step${s.cls ? ` ${s.cls}` : ""}`}, s.current
      ? h("span", {class: "story-at", "aria-current": "step"}, kids)
      : s.href ? h("a", {class: "story-at", href: s.href, onclick: s.onclick}, kids)
        : o.of ? h("span", {class: "story-at"}, kids) : kids);
  })),
  o.back ? h("p", {class: "story-back", text: o.back}) : null);

function crumbs(...items) {
  const out = [];
  // [label, href, kind]. No href: the current page. kind "label": a plain label (a bucket name)
  items.forEach(([label, href, kind], i) => {
    if (i) out.push(h("span", {class: "sep", "aria-hidden": "true", text: "›"}));
    out.push(href ? link(href, label) : kind === "label" ? h("span", {text: label})
      : h("span", {"aria-current": "page", text: label}));
  });
  return h("nav", {class: "crumbs", "aria-label": "Breadcrumb"}, out);
}
// A - before a digit does not usually allow a break: wbr lets an ID or a path wrap after - / _ :
const breakable = (s) => String(s).split(/(?<=[-/_:])/).flatMap((p, i) => (i ? [h("wbr"), p] : [p]));
// As the Cloudscape header: the action cluster at the title's right, the primary last. o.explain: the About key
// (default explainKey(), null for none). A view without one gets the o.info ⓘ. Only About opens the large dialog
function pageHeader(title, o) {
  o = o || {};
  const key = o.explain === undefined ? explainKey() : o.explain;
  const btns = keep([o.actions]), ls = keep([o.links]);
  // Command blocks stay under the title
  const isBlock = (x) => x instanceof Element && (x.classList.contains("cmds") || x.classList.contains("head-cmds"));
  const blocks = btns.filter(isBlock), acts = btns.filter((x) => !isBlock(x));
  const isPrimary = (x) => x instanceof Element && x.classList.contains("primary");
  const about = key ? aboutButton(key) : o.info ? infoButton(o.infoLabel || `About ${o.mono ? "this page" : title}`, o.info) : null;
  const cluster = [about, ...ls, ...acts.filter((x) => !isPrimary(x)), ...acts.filter(isPrimary)].filter(Boolean);
  // A short title's cluster may take two thirds of the plate, so three buttons stay on two rows on a narrow plate
  const short = !o.mono && typeof title === "string" && title.length <= 16;
  // A bracketed variant (Cosmos 3 (Nano Transfer-Auto)) wraps as one piece (app.css .title-part)
  const cut = !o.mono && typeof title === "string" ? title.search(/ \([^()]+\)$/) : -1;
  const shown = o.mono ? breakable(title)
    : cut > 0 ? [title.slice(0, cut + 1), h("span", {class: "title-part", text: title.slice(cut + 1)})] : title;
  // data-about keeps About's key for dockAbout
  return h("div", {class: short ? "page-head head-short" : "page-head", "data-about": key || null},
    h("div", {class: "head-main"},
      // One block beside the cluster, so a cluster of two or three rows does not push the sub line from its title
      h("div", {class: "head-title"},
        h("div", {class: "title-row"}, h("h1", {class: o.mono ? "id-title" : null}, shown)),
        // o.subject: what the run is of (a driving run's scene and model)
        o.subject ? h("div", {class: "head-subject"}, o.subject) : null,
        o.sub ? h("div", {class: "head-sub"}, o.sub) : null),
      o.status || o.context ? h("div", {class: "status-line"}, o.status || null,
        o.context ? h("span", {class: `context${typeof o.context === "string" ? " clamp-2" : ""}`,
          title: typeof o.context === "string" ? o.context : null}, o.context) : null) : null,
      keep([o.lines]),
      blocks.length ? h("div", {class: "page-actions"}, h("div", {class: "actions"}, blocks)) : null),
    cluster.length ? h("div", {class: "head-actions", role: "group", "aria-label": o.label || "Page actions"}, cluster) : null);
}

// Outcome says the result, Run how the run ended (runLamp)
const lampGroup = (label, el) => h("span", {class: "lamp-group"}, h("span", {class: "lamp-label", text: label}), el);
// The lamp's word takes the focus, with the reason as its title and description
function whyOn(el, text, id = "stage-latest-why") {
  const w = el && el.querySelector(".word");
  if (!w || !text) return;
  w.classList.add("has-why");
  w.title = text;
  w.tabIndex = 0;
  w.setAttribute("aria-describedby", id);
  el.append(h("span", {id, hidden: true, text}));
}
// A succeeded run whose result failed, did not pass or needs a look shows the result's lamp, the run status in its
// title: a run whose gate did not pass never shows ✓. short: a RUN_SHORT word beside an Outcome (a run that completed
// is never Failed)
const RUN_SHORT = {failed: ["caution", "With errors"], negative: ["negative", "Did not pass"], caution: ["info", "Needs a look"]};
// A verdict is said once: beside ⊘ Did not pass, "Did not pass: off the logged path" reads "Off the logged path"
const leadOff = (word, lead) => {
  const w = String(word || ""), l = String(lead || "");
  return l && w.toLowerCase().startsWith(`${l.toLowerCase()}: `) ? cap(w.slice(l.length + 2)) : w;
};
const besideLamp = (st, result) => (result && RUN_SHORT[result.kind] && stateOf(st) === "ok"
  ? {...result, word: leadOff(result.word, RUN_SHORT[result.kind][1])} : result);
function runLamp(st, result, short, lg) {
  if (!result || !RUN_SHORT[result.kind] || stateOf(st) !== "ok") return statusPill(st, lg);
  const word = statusPill(st).textContent;
  const el = short ? status(...RUN_SHORT[result.kind], {lg}) : status(lookKind(result.kind), mask(result.word), {lg});
  el.title = `Run: ${word}`;
  el.append(h("span", {class: "sr-only", text: ` (run ${word.toLowerCase()})`}));
  return el;
}
// Not a # link: the router owns the hash. The heading takes the focus, so a screen reader moves there too
function jumpTo(id) {
  const el = $(id);
  if (!el) return;
  for (let d = el.closest("details"); d; d = d.parentElement && d.parentElement.closest("details")) d.open = true;
  el.scrollIntoView({block: "start"});
  const hd = el.matches("summary, h2, h3") ? el : el.querySelector(":scope > summary, h2, h3, .error-title") || el;
  if (!hd.matches("summary, a[href], button")) hd.tabIndex = -1;
  hd.focus({preventScroll: true});
}
// items: [label, element, count, class], in the same order on every run view
function jumpRow(items) {
  const xs = items.filter(([, el]) => el && el.id);
  if (!xs.length) return null;
  return h("nav", {class: "jump-row", "aria-label": "On this page"},
    h("span", {class: "jump-label", "aria-hidden": "true", text: "On this page"}),
    // cls hides the button at its target's widths. data-jump finds the button when a hidden target shows
    xs.map(([label, el, n, cls]) => h("button", {type: "button", class: `quiet${cls ? ` ${cls}` : ""}`, hidden: el.hidden,
      "data-jump": el.id, onclick: () => jumpTo(el.id)}, label,
      n !== undefined && n !== null ? [" ", h("span", {class: "count", text: String(n)})] : null)));
}

// A header: a string or {t, num, shrink, grow, rest, act, cls}. Give every table one grow or rest column: without one,
// every column stretches and names drift from their values. grow cuts with an ellipsis (cls "wrap": it wraps). rest is
// grow plus wrap, for prose. o.stack: on a phone each row is a block of label lines, so no column is off screen.
// "over": only when the columns do not fit (fitIds)
// An empty TD that a later read fills is not blank
const blankCell = (c) => c === null || c === undefined || c === "" || c === false
  || (Array.isArray(c) && c.every(blankCell))
  || (c instanceof Element && (c.classList.contains("dash") || (c.classList.contains("missing") && c.textContent.trim() === "—")
    || (c.tagName === "TD" && c.childNodes.length > 0 && [...c.childNodes].every((n) => (n.nodeType === 3 ? !n.textContent.trim() : blankCell(n))))));
function table(headers, rows, o) {
  // An empty column is left out. Its grow goes to the last other column that can take it
  if (rows.length && headers.length > 1) {
    const keepCol = headers.map((x, i) => !rows.every((r) => blankCell(r[i])));
    if (keepCol.some((k) => !k) && keepCol.some(Boolean)) {
      const lost = headers.some((x, i) => !keepCol[i] && typeof x === "object" && (x.grow || x.rest));
      headers = headers.filter((x, i) => keepCol[i]);
      rows = rows.map((r) => r.filter((x, i) => keepCol[i]));
      if (lost && !headers.some((x) => typeof x === "object" && (x.grow || x.rest))) {
        const at = headers.map((x) => (typeof x === "string" ? {t: x} : x)).map((x, i) => (!x.num && !x.act ? i : -1)).filter((i) => i >= 0).pop();
        if (at !== undefined) headers = headers.map((x, i) => (i === at ? {...(typeof x === "string" ? {t: x} : x), grow: true} : x));
      }
    }
  }
  const hs = headers.map((x) => (typeof x === "string" ? {t: x} : x))
    .map((x) => (x.rest ? (x.num ? {...x, rest: false} : {...x, rest: false, grow: true, cls: [x.cls, "wrap"].filter(Boolean).join(" ")}) : x));
  const cls = (x) => [x && x.num ? "num" : x && x.shrink ? "shrink" : null, x && x.grow ? "grow" : null,
    x && x.act ? "act" : null, x && x.cls].filter(Boolean).join(" ") || null;
  const stack = !!(o && o.stack);
  const label = (x) => (stack && x && typeof x.t === "string" && x.t ? x.t : null);
  // A cut cell (app.css td.grow) holds its whole text in its title
  const cuts = (x) => !!(x && x.grow) && !/(^| )(wrap|soft|input-col)( |$)/.test(x.cls || "");
  const titled = (td, x) => {
    if (cuts(x) && !td.title && td.childNodes.length === 1 && td.firstChild.nodeType === 3 && td.textContent.trim()) {
      td.title = td.textContent;
    }
    return td;
  };
  const cell = (c, x) => {
    if (!(c instanceof Node && c.tagName === "TD")) return titled(h("td", {class: cls(x), "data-label": label(x)}, c), x);
    for (const k of String(cls(x) || "").split(" ").filter(Boolean)) c.classList.add(k);
    if (label(x)) c.dataset.label = label(x);
    return titled(c, x);
  };
  const over = !!(o && o.stack === "over");
  // A head that wraps breaks between words, never at a word's hyphen: Off- over road reads as two columns
  const headWords = (t) => (typeof t === "string" && /\w-\w/.test(t)
    ? t.split(/(\S*\w-\w\S*)/).map((p, i) => (i % 2 ? h("span", {class: "nowrap", text: p}) : p)).filter((p) => p !== "") : t);
  return watchFit(h("div", {class: stack && !over ? "table-wrap stack" : "table-wrap", "data-stack": over ? "over" : null},
    h("table", {class: "fill"},
    h("thead", {}, h("tr", {}, hs.map((x) => h("th", {class: cls(x), scope: "col", title: x.title || null},
      headWords(x.t) || (x.act ? h("span", {class: "sr-only", text: "Actions"}) : ""))))),
    h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c, i) => cell(c, hs[i]))))))));
}
const FILTER_ROWS = 10;
const FILTER_FIT_MS = 200;   // after the last key: a big table's fit is slow
function filterable(el, rows, placeholder) {
  if (rows < FILTER_ROWS) return [null, el];
  const id = `filter-${++CMD_N}`;
  const count = h("span", {class: "filter-count", id, "aria-live": "polite"});
  const input = h("input", {type: "search", class: "filter", placeholder, "aria-label": placeholder, spellcheck: "false",
    "aria-describedby": id});
  const body = el.querySelector("tbody");
  const miss = h("tr", {class: "no-match", hidden: true}, h("td", {colspan: el.querySelectorAll("thead th").length},
    "Nothing matches. Clear the filter to see every row."));
  body.append(miss);
  let fitSoon = 0;
  input.addEventListener("input", () => {
    const q = input.value.trim().toLowerCase();
    body.dataset.q = q;
    const shown = showRows(body);
    miss.hidden = !q || shown > 0;
    // The IDs of hidden rows were measured at width 0: fit again when the typing stops
    clearTimeout(fitSoon);
    fitSoon = setTimeout(() => {
      const w = body.closest(".table-wrap") || body;
      if (w.isConnected && FIT_KEY.get(w) !== fitKey(w)) fitIds(w);
    }, FILTER_FIT_MS);
    // "of": the rows of the pick (stepToggle), else every row
    const step = body.dataset.step, dead = body.dataset.dead === "1";
    const of = step || dead ? [...body.querySelectorAll("tr:not(.no-match):not(.group-row)")]
      .filter((tr) => (!dead || tr.classList.contains("dead-row")) && (!step || tr.dataset.step === step)).length : rows;
    const text = q ? `${shown} of ${of} shown` : "";
    if (count.textContent !== text) count.textContent = text;
  });
  return [h("span", {class: "filter-tools"}, count, input), el];
}
// The one place that decides which table rows show. A filter or a pick (stepToggle) shows its matches, also past the
// cap (capRows) and in closed folders (filesTable). The count leaves out folder rows
function showRows(body) {
  const q = body.dataset.q || "", step = body.dataset.step || "", dead = body.dataset.dead === "1", on = !!(q || step || dead);
  const capped = body.dataset.capped === "1";
  const rows = [...body.querySelectorAll("tr:not(.no-match)")];
  const groups = new Map(rows.filter((tr) => tr.classList.contains("group-row")).map((tr) => [tr.dataset.folder, tr]));
  const capOff = (tr) => !on && capped && tr.classList.contains("more-row");
  // Each ID whole (fitIds cuts it to …<tail>), so a pasted run ID finds its row at any width
  const said = (tr) => [tr.textContent, ...[...tr.querySelectorAll(".idbox[data-full]")].map((f) => f.dataset.full)].join(" ");
  const hitIn = new Set();
  let shown = 0;
  for (const tr of rows) {
    if (tr.classList.contains("group-row")) continue;
    const hit = (!q || said(tr).toLowerCase().includes(q)) && (!step || tr.dataset.step === step)
      && (!dead || tr.classList.contains("dead-row"));
    const g = tr.classList.contains("member-row") ? groups.get(tr.dataset.folder) : null;
    // a drive group (byDriveRows) is always open: its rows take the cap one by one
    tr.hidden = on ? !hit : capOff(g && !g.classList.contains("job-drive") ? g : tr) || (!!g && g.dataset.open !== "1");
    if (on && hit) { shown += 1; if (g) hitIn.add(g); }
  }
  for (const g of groups.values()) g.hidden = on ? !hitIn.has(g) && !(q && g.cells[0].textContent.toLowerCase().includes(q)) : capOff(g);
  return shown;
}

function kv(pairs, cls) {
  return h("dl", {class: `kv${cls ? ` ${cls}` : ""}`}, pairs.filter(([, v]) => v !== null && v !== undefined && v !== "")
    .flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));
}
// When it overflows, fitIds cuts its middle (the head and tail tell similar IDs apart) and shows Copy
function idBox(el, full, what, copy) {
  const btn = copyButton(copy || full, "Copy", `Copy ${what || copy || full}`);
  btn.classList.add("idbox-copy");
  btn.hidden = true;
  return h("span", {class: "idbox", "data-full": full}, el, btn);
}
const idLink = (href, text) => {
  const t = String(text);
  return idBox(h("a", {href, class: "id-link idbox-text", title: t}, h("span", {class: "id", text: t})), t);
};
// A name that is not a link (an S3 key). A name with a space takes the sans font (.is-words)
const fitName = (text, full) => idBox(h("span", {class: /\s/.test(String(text)) ? "idbox-text id is-words" : "idbox-text id",
  title: String(full || text), text: String(text)}),
  String(text), null, full ? String(full) : null);
// Its Copy shows also while the ID is whole (data-copy)
const idCopy = (id) => {
  const t = String(id);
  const f = idBox(h("span", {class: "idbox-text id", title: t, text: t}), t, `the run ID ${t}`);
  f.dataset.copy = "1";
  f.lastElementChild.hidden = false;
  return f;
};
const nameEl = (text) => (/^\S{33,}$/.test(String(text)) ? fitName(text) : String(text));
// One key or path makes every name without spaces in the column a fitName: a column never mixes monospace and plain
const isKeyLike = (t) => /^\S+$/.test(t) && (t.includes("/") || t.length >= 33);
const nameCol = (names) => (names.some((n) => isKeyLike(String(n)))
  ? (t, full) => (/^\S+$/.test(String(t)) ? fitName(t, full) : String(t)) : (t) => String(t));
const monoLink = (href, text) => link(href, text, "mono");


// --- Viewer for outputs (video, image, text, HTML) -------------------------------------------------------------------
const VIEW_LABEL = {video: "Play", image: "View", text: "Read", html: "View page"};
// The accessible name holds the object's name, so a row of Play buttons stays distinct. o.cls "": a normal-size button
function viewButton(b, key, kind, o) {
  o = o || {};
  if (!VIEW_LABEL[kind]) return "";
  const label = o.label || VIEW_LABEL[kind];
  return h("button", {type: "button", class: o.cls ?? "small", title: o.title, "aria-label": o.aria || `${label} ${key.split("/").pop()}`,
    onclick: () => openViewer(b, key, kind, undefined, o.size)}, label);
}
// A truncated file shows as is
function pretty(key, text, truncated) {
  if (truncated || !(/\.json$/i.test(key) || /^\s*[[{]/.test(text))) return text;
  try { return JSON.stringify(JSON.parse(text), null, 2); } catch (e) { return text; }
}

// The opener's focusKey: on close, focus returns to it, also after a redraw
let VIEW_OPENER = null;
let OUT_LIVE = null;   // the check that the viewer shows (a Checks redraw adds to it)
// An imported binding is read-only: other modules set OUT_LIVE with this
const setOutLive = (id) => { OUT_LIVE = id; };
function rememberOpener() {
  const a = document.activeElement;
  if (a && a !== document.body && !$("viewer").contains(a)) VIEW_OPENER = focusKey(a);
}
function returnFocus() {
  OUT_LIVE = null;
  const k = VIEW_OPENER;
  VIEW_OPENER = null;
  // The dialog returns focus itself to an opener that still exists
  setTimeout(() => {
    // Focus left in the closed viewer or on a removed element counts as lost
    const a = document.activeElement;
    if (!k || (a && a !== document.body && a.isConnected && !$("viewer").contains(a))) return;
    const el = [...document.querySelectorAll(`#view ${FOCUSABLE.split(", ").join(", #view ")}, #detail button`)]
      .find((x) => focusKey(x) === k);
    if (el) el.focus({preventScroll: true});
  }, 0);
}

// Set by filesTable: the viewer shows a size also for a button that passes none
const SIZES = new Map();
// The viewer title is relative to the run folder, to tell the same file of two rollouts apart. A long one loses its
// middle
const RUN_REL = /^runs\/[^/]+\/[^/]+\//;
function fitTitle() {
  const t = $("viewer-title"), full = t.dataset.full || "";
  if (t.textContent !== full) t.textContent = full;
  // A title in words keeps its start (the CSS ellipsis cuts the end)
  if (t.classList.contains("is-words")) return;
  if (t.scrollWidth <= t.clientWidth + 1 || !full) return;
  t.textContent = cutText(full, Math.floor(t.clientWidth / (t.scrollWidth / full.length)));
}
const setMeta = (text, title) => {
  const m = $("viewer-meta");
  m.textContent = text;
  if (title) m.title = title; else m.removeAttribute("title");
  fitTitle();
};
// A runner that uploads only at phase ends adds no lines in a long phase: this tells that apart from a stall.
// o.byPhase: the run view's log_by_phase (undefined: not known)
const liveMeta = (o) => `The runner uploads its log ${o.byPhase === undefined ? "as it runs" : o.byPhase ? "at each phase"
  : "every minute"}; this view reads it again every 15 s while it is open.`;
// Marks the runner lines that the run page explains (log_marks of /api/config, from results.RUN_LINES)
function logPre(key, text) {
  const marks = [];
  if (/\.(log|out|err)$/i.test(key)) {
    for (const m of (CONFIG && CONFIG.launch && CONFIG.launch.log_marks) || []) {
      try { marks.push({...m, rx: new RegExp(m.re)}); } catch (e) { /* a pattern this browser cannot read marks nothing */ }
    }
  }
  if (!marks.some((m) => m.rx.test(text))) return h("pre", {text});
  const kids = [];
  let plain = [];
  for (const line of text.split("\n")) {
    const m = marks.find((x) => x.rx.test(line));
    if (!m) { plain.push(line); continue; }
    if (plain.length) kids.push(`${plain.join("\n")}\n`);
    plain = [];
    kids.push(h("mark", {class: `log-mark ${m.kind}`, title: m.say, text: line}), "\n");
  }
  if (plain.length) kids.push(plain.join("\n"));
  return h("pre", {}, kids);
}
// --- A video's transport ---------------------------------------------------------------------------------------------
// Not the browser's controls: Chrome and Safari draw them over the bottom of the picture, where a drive's video shows
// the road. A driven video has data-bar (router.js holds a redraw while one plays) and tabindex -1: a click focuses its
// box, whose keys are a native video's
const RATES = [0.25, 0.5, 1, 1.5, 2];
// Tenths, as the tag timeline reads it (4.0 s), m:ss.s from a minute
const tenths = (s) => Math.floor((Number.isFinite(s) ? Math.max(0, s) : 0) * 10);
const clock = (s, long) => {
  const t = tenths(s);
  return long ? `${Math.floor(t / 600)}:${((t % 600) / 10).toFixed(1).padStart(4, "0")}` : (t / 10).toFixed(1);
};
const timeOf = (t, d, join) => (d >= 60 ? `${clock(t, true)}${join}${clock(d, true)}` : `${clock(t)}${join}${clock(d)} s`);
// Chrome's decoded audio bytes stay 0 until sound plays, so Mute shows once it does. The pipeline writes its videos
// without sound
const hasSound = (v) => (v.audioTracks ? v.audioTracks.length > 0 : "mozHasAudio" in v ? v.mozHasAudio
  : "webkitAudioDecodedByteCount" in v ? v.webkitAudioDecodedByteCount > 0 : false);
// The masthead's idiom: 16 px round strokes, play and pause filled. A button keeps its size in both states, so nothing
// moves when it changes
const SPEAKER = "M2.75 6.1h2.4L8.5 3.25v9.5L5.15 9.9h-2.4z";
const BAR_ICONS = {
  play: () => [svg("path", {d: "M4.5 2.5v11L13.5 8z", class: "fill"})],
  pause: () => [svg("path", {d: "M4.5 3.25h2.25v9.5H4.5zM9.25 3.25h2.25v9.5H9.25z", class: "fill"})],
  sound: () => [svg("path", {d: SPEAKER}), svg("path", {d: "M10.9 5.6a3.4 3.4 0 0 1 0 4.8M12.75 3.8a6 6 0 0 1 0 8.4"})],
  muted: () => [svg("path", {d: SPEAKER}), svg("path", {d: "M10.75 6.25l3.5 3.5M14.25 6.25l-3.5 3.5"})],
  full: () => [svg("path", {d: "M2.75 6V2.75H6M10 2.75h3.25V6M13.25 10v3.25H10M6 13.25H2.75V10"})],
  exit: () => [svg("path", {d: "M6 2.75V6H2.75M10 2.75V6h3.25M13.25 10H10v3.25M2.75 10H6v3.25"})],
  save: () => [svg("path", {d: "M8 2.75v7.5M4.75 7L8 10.25 11.25 7M2.75 13.25h10.5"})],
};
// Download's name: the key's IDs that the file name lacks, then the file name, so files of several runs stay apart
const srcName = (src) => {
  let key = "";
  try { key = new URL(src, location.href).searchParams.get("key") || ""; } catch { /* the default name */ }
  const segs = key.split("/"), file = segs.pop() || "video.mp4";
  const val = (k) => (segs.find((s) => s.startsWith(`${k}=`)) || "").slice(k.length + 1);
  const ids = [val("stage"), val("run_id"), val("drive_id"), val("window"), val("clip"), segs.find((s) => /^step_\d+$/.test(s))]
    .filter((x) => x && !file.includes(x));
  return [...ids, file].join("_");
};
function barIcon(btn, k, label, tip) {
  if (btn.dataset.icon !== k) {
    btn.replaceChildren(svg("svg", {viewBox: "0 0 16 16", width: 16, height: 16, "aria-hidden": "true", focusable: "false"},
      BAR_ICONS[k]()));
    btn.dataset.icon = k;
  }
  btn.setAttribute("aria-label", label);
  btn.title = tip;
}
const BAR_EVENTS = ["timeupdate", "play", "pause", "seeking", "durationchange", "loadedmetadata", "ratechange", "ended", "volumechange"];
// A video out of frames waits once, paused, not at each part that arrives. Loaded: the browser's buffer or pai ui's
// read-ahead (media.ahead_view), whichever reaches further. The wait ends when all is loaded, when the rest will load
// before the playhead gets there (with WAIT_MARGIN and WAIT_TAIL_S to spare), or after WAIT_FLAT_MS with no growth
// while the browser loads nothing. Loading shows after WAIT_NOTE_MS, so a fast start shows nothing
const WAIT_TICK_MS = 100, WAIT_POLL_MS = 500, WAIT_NOTE_MS = 400, WAIT_MEASURE_MS = 1000, WAIT_FLAT_MS = 4000;
const WAIT_MIN_S = 0.5, WAIT_MARGIN = 1.2;
// The slowest read of one 2 MiB part on a slow link: near the end the rest loads no faster than its slowest part
const WAIT_TAIL_S = 3;
// Shorter than media.AHEAD_IDLE_S, so pai ui keeps reading a shown paused video ahead and keeps its share of the parts
const PREFETCH_POLL_MS = 2000;
// The turns (media.TURNS): first the player that a click plays, until pai ui holds all it can of it, then the other
// shown videos, PREFETCH_MORE at a time in page order. The rest wait
const PREFETCH_MORE = 1;
const PREFETCHING = new Set();   // {v, group (its camera player), on, turn, a (pai ui's last answer)}
const showsNow = (v) => v.isConnected && !document.hidden && !!v.getClientRects().length && !v.dataset.failed
  && !!v.getAttribute("src");
const pageOrder = (p, q) => (p.v.compareDocumentPosition(q.v) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1);
function heldAll(e) {
  const v = e.v, a = e.a;
  if (!showsNow(v) || v.ended || v.duration - v.currentTime <= WAIT_MIN_S) return true;
  return v.paused && !!a && (a.held === null || (a.size !== null && a.held >= a.size)
    || (a.reading === false && a.turn !== "wait"));
}
// e's turn: "first" (a click plays it), "more" (read in turn) or "wait"
function prefetchTurn(e) {
  // A gone or failed video leaves the order (its next poll adds it again)
  for (const x of PREFETCHING) if (!x.v.isConnected || !x.v.getAttribute("src") || x.v.dataset.failed) PREFETCHING.delete(x);
  const shown = [...PREFETCHING].filter((x) => showsNow(x.v)).sort(pageOrder);
  const lead = (shown.find((x) => x.on()) || shown[0] || {}).group;
  if (e.group === lead) return "first";
  if (shown.some((x) => x.group === lead && !heldAll(x))) return "wait";
  if (heldAll(e)) return "more";   // its polls keep what pai ui holds of it
  const turn = shown.filter((x) => x.group !== lead && !heldAll(x)).indexOf(e);
  return turn >= 0 && turn < PREFETCH_MORE ? "more" : "wait";
}
// The end of the loaded range that holds the video's time (its time when none does)
function loadedTo(v) {
  const b = v.buffered, t = v.currentTime;
  for (let i = 0; i < b.length; i++) if (b.start(i) <= t + 0.1 && t < b.end(i)) return b.end(i);
  return t;
}
// {size, held} in bytes that pai ui holds ahead (both null: it reads none ahead), null when not /api/object. early:
// read it ahead before its play
function aheadOf(v, early, turn) {
  let u = null;
  try { u = new URL(v.currentSrc || v.getAttribute("src") || "", location.origin); }
  catch { return Promise.resolve(null); }
  if (u.origin !== location.origin || u.pathname !== "/api/object") return Promise.resolve(null);
  const q = {b: u.searchParams.get("b"), key: u.searchParams.get("key"), start: early ? "1" : null,
    turn: turn && turn !== "first" ? turn : null};
  return api("/api/object/ahead", q).catch(() => null);
}
// o.video(): the driven video (a camera player's leader can change). o.on(): whether it plays (a leader can wait,
// paused, for the other cameras). o.box(): the element that goes full screen. While waiting() for frames, Pause ends
// the wait and the video has data-held (router.js mediaInUse)
function transport(o) {
  const vid = () => o.video();
  const what = () => (o.what ? o.what() : "the video");
  let held = null;   // the wait for frames (WAIT_*)
  const on = () => !!held || (o.on ? o.on() : (() => { const v = vid(); return !!v && !v.paused && !v.ended; })());
  const press = o.toggle || (() => {
    const v = vid();
    if (!v) return;
    if (v.paused || v.ended) v.play().catch(() => {});
    else v.pause();
  });
  const toggle = () => { if (held) endWait(false); else press(); };
  const waitNote = h("span", {class: "cam-wait", role: "status"});
  function endWait(play) {
    const w = held;
    if (!w) return;
    clearTimeout(w.timer);
    delete w.v.dataset.held;
    held = null;
    waitNote.replaceChildren();
    if (play) w.v.play().catch(() => {});
    paint();
  }
  function waitTick() {
    const w = held, v = vid();
    if (!w) return;
    // Another video leads, a play began, or the video left the page
    if (v !== w.v || !v.isConnected || !v.paused || v.ended || !(v.duration > 0)) { endWait(false); return; }
    const now = performance.now(), c = v.currentTime, d = v.duration, r = Math.max(0.1, v.playbackRate);
    if (!w.polling && now - w.polled >= WAIT_POLL_MS) {
      w.polling = true;
      w.polled = now;
      aheadOf(v).then((a) => {
        w.polling = false;
        if (held !== w || !a || !(a.size > 0) || a.held === null) return;
        if (!w.srv) w.base = true;   // the first answer: what pai ui held before is no rate
        w.srv = a;
      });
    }
    const e = Math.max(loadedTo(v), w.srv ? Math.min(d, (w.srv.held / w.srv.size) * d) : 0);
    // A seek while it waits, or the first answer of pai ui: measure again from there
    if (Math.abs(c - w.c) > 0.5 || w.base) Object.assign(w, {t0: now, e0: e, e, grew: now, base: false});
    if (e > w.e + 0.01) { w.e = e; w.grew = now; }
    w.c = c;
    const span = now - w.t0, rate = span >= WAIT_MEASURE_MS ? (e - w.e0) / (span / 1000) : 0;   // video s per s
    const rest = d - e, ahead = e - c >= WAIT_MIN_S * r, idle = v.networkState !== v.NETWORK_LOADING;
    if (rest <= 0.05 || (ahead && rate > 0 && (rest / rate) * WAIT_MARGIN + WAIT_TAIL_S <= (d - c) / r)
      || (ahead && idle && now - w.grew >= WAIT_FLAT_MS)) { endWait(true); return; }
    if (now - w.t0 >= WAIT_NOTE_MS) {
      if (!waitNote.firstChild) {
        waitNote.append(h("span", {class: "cam-wait-word", text: "Loading "}), h("span", {"aria-hidden": "true"}));
      }
      waitNote.lastChild.textContent = `${Math.floor((100 * e) / d)}%`;
    }
    w.timer = setTimeout(waitTick, WAIT_TICK_MS);
  }
  // A seek with WAIT_MIN_S loaded ahead, or a decoder stop while the browser loads nothing, fires waiting too: the
  // browser goes on by itself then. A stop while the browser loads waits even with some loaded ahead: the browser holds
  // too little to go on. A paused video loads ahead only with preload auto
  function startWait(v) {
    if (held || v !== vid() || !v.isConnected || v.paused || v.ended || !Number.isFinite(v.duration) || v.duration <= 0) return;
    const now = performance.now(), e = loadedTo(v), loading = v.networkState === v.NETWORK_LOADING;
    if ((v.seeking || !loading) && e - v.currentTime >= WAIT_MIN_S * Math.max(0.1, v.playbackRate)) return;
    held = {v, t0: now, e0: e, e, grew: now, c: v.currentTime, timer: 0, srv: null, polled: -Infinity, polling: false,
      base: false};
    v.dataset.held = "1";
    v.preload = "auto";
    v.pause();
    held.timer = setTimeout(waitTick, WAIT_TICK_MS);
    paint();
  }
  const playBtn = h("button", {type: "button", class: "vt-btn cam-play", onclick: () => toggle()});
  barIcon(playBtn, "play", "Play", "Play (K)");
  const seek = h("input", {type: "range", class: "cam-seek", min: "0", max: "0", step: "0.01", value: "0",
    oninput: () => { const v = vid(); if (v) v.currentTime = Number(seek.value); }});
  const time = h("span", {class: "cam-time", text: timeOf(0, 0, " / ")});
  const speed = h("select", {class: "cam-speed", title: "Speed",
    onchange: () => { const v = vid(); if (v) v.playbackRate = Number(speed.value); }},
    RATES.map((r) => h("option", {value: String(r), selected: r === 1}, `${r}×`)));
  const mute = h("button", {type: "button", class: "vt-btn cam-mute", onclick: () => { const v = vid(); if (v) v.muted = !v.muted; }});
  mute.hidden = true;   // until its video has sound (paint)
  barIcon(mute, "sound", "Mute", "Mute");
  // A download link with the video's URL, so the server's checks are the same
  const save = h("a", {class: "btn vt-btn cam-save"});
  save.hidden = true;   // until its video has a source (paint)
  barIcon(save, "save", "Download", "Download");
  const box = () => (o.box ? o.box() : null);
  const fullBtn = o.box && document.fullscreenEnabled ? h("button", {type: "button", class: "vt-btn cam-full", onclick: () => {
    if (document.fullscreenElement) { document.exitFullscreen().catch(() => {}); return; }
    const b = box();
    if (!b) return;
    b.addEventListener("fullscreenchange", paint);   // once: the same listener is not added twice
    b.requestFullscreen().catch(() => {});
  }}) : null;
  const bar = h("div", {class: "cam-transport", role: "group"}, seek, playBtn, time, waitNote, h("span", {class: "cam-more"},
    speed, mute, save, fullBtn));
  // A native video's keys. On a button only K and F: Space, Enter and the arrows stay the button's own (a camera group
  // moves with the arrows). The seek bar's own step is 10 ms, for dragging
  const nudge = (e) => (e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0) * (e.shiftKey ? 1 : 0.1);
  const move = (dt) => {
    const v = vid();
    if (v && Number.isFinite(v.duration)) v.currentTime = Math.max(0, Math.min(v.duration, v.currentTime + dt));
  };
  // The seek bar takes the box's keys too: the box's handler skips every input
  seek.addEventListener("keydown", (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const dt = nudge(e), k = e.key.toLowerCase();
    if (dt) move(dt);
    else if (k === " " || k === "k") toggle();
    else if (k === "f" && fullBtn) fullBtn.click();
    else return;
    e.preventDefault();
  });
  const key = (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.target.closest("select, input, a:not(.vt-btn), summary")) return;
    if (e.target.closest("button, a.vt-btn") && !["k", "f"].includes(e.key.toLowerCase())) return;
    const dt = nudge(e);
    if (dt) move(dt);
    else if (e.key === " " || e.key.toLowerCase() === "k") toggle();
    else if (e.key.toLowerCase() === "f" && fullBtn) fullBtn.click();
    else return;
    e.preventDefault();
  };
  function paint() {
    const w = what(), v = vid();
    bar.setAttribute("aria-label", o.label ? o.label() : `Play ${w}`);
    seek.setAttribute("aria-label", `Time of ${w}`);
    speed.setAttribute("aria-label", `Speed of ${w}`);
    if (fullBtn) {
      const inFull = !!box() && document.fullscreenElement === box();
      barIcon(fullBtn, inFull ? "exit" : "full", inFull ? "Exit full screen" : "Full screen",
        inFull ? "Exit full screen (F)" : "Full screen (F)");
    }
    const src = v && !v.dataset.failed ? v.currentSrc || v.getAttribute("src") || "" : "";
    save.hidden = !src || !(o.save ? o.save() : true);
    if (!save.hidden && save.getAttribute("href") !== src) { save.href = src; save.download = srcName(src); }
    barIcon(save, "save", `Download ${w}`, "Download");
    if (!v) return;
    const d = Number.isFinite(v.duration) ? v.duration : 0, go = on();
    seek.max = String(d);
    seek.value = String(v.currentTime);
    seek.setAttribute("aria-valuetext", timeOf(v.currentTime, d, " of "));
    time.textContent = timeOf(v.currentTime, d, " / ");
    barIcon(playBtn, go ? "pause" : "play", `${go ? "Pause" : "Play"} ${w}`, go ? "Pause (K)" : "Play (K)");
    if (speed.value !== String(v.playbackRate) && RATES.includes(v.playbackRate)) speed.value = String(v.playbackRate);
    mute.hidden = !(o.sound ? o.sound() : true) || (v.readyState >= 1 && !hasSound(v));
    barIcon(mute, v.muted ? "muted" : "sound", v.muted ? `Unmute ${w}` : `Mute ${w}`, v.muted ? "Unmute" : "Mute");
  }
  const watch = (v, signal) => {
    for (const ev of BAR_EVENTS) v.addEventListener(ev, paint, {signal});
    v.addEventListener("waiting", () => startWait(v), {signal});
    if (signal) signal.addEventListener("abort", () => { if (held && held.v === v) endWait(false); });
  };
  // A poll from its start that gets no held answer stops (a refusal, or a video that can still change: media.py
  // AHEAD_FIRST_S). Past its start pai ui reads ahead only once it plays, so that answer waits for the next pause
  const group = {};
  const prefetch = (v, signal) => {
    let timer = 0;
    const me = {v, group, on, turn: null, a: null};
    const stop = () => { PREFETCHING.delete(me); };
    const later = () => { timer = setTimeout(poll, PREFETCH_POLL_MS); };
    function poll() {
      if ((signal && signal.aborted) || v.dataset.failed || !v.getAttribute("src")) { stop(); return; }
      // After the browser's first read: pai ui reads on from the part that it keeps
      if (v.readyState < 1) { v.addEventListener("loadedmetadata", poll, {once: true, signal}); return; }
      // A video that does not show (a folded box) waits
      const off = !v.isConnected || document.hidden || !v.getClientRects().length || !v.paused || v.ended
        || (held && held.v === v) || v.duration - v.currentTime <= WAIT_MIN_S;
      PREFETCHING.add(me);
      const turn = off ? null : prefetchTurn(me);
      if (!turn) { later(); return; }
      const early = v.currentTime < WAIT_MIN_S;
      me.turn = turn;
      aheadOf(v, early, turn).then((a) => {
        if ((signal && signal.aborted) || !a) { stop(); return; }
        me.a = {...a, turn};   // a video that waits reads nothing: that is not all that it can hold (heldAll)
        if (a.held !== null) later();
        else if (!early) v.addEventListener("pause", later, {once: true, signal});
        else stop();
      });
    }
    PREFETCHING.add(me);
    if (signal) signal.addEventListener("abort", () => { clearTimeout(timer); stop(); });
    // It polls none while it plays: the old answer is stale. A play makes a video that waits for its turn first at once
    v.addEventListener("play", () => {
      me.a = null;
      if (!me.turn || me.turn === "first") return;
      me.turn = "first";
      aheadOf(v, false, "first");
    }, {signal});
    poll();
  };
  paint();
  return {bar, paint, watch, prefetch, toggle, key, waiting: () => !!held};
}
// One video with its bar under it
function videoBox(v, o = {}) {
  const box = h("div", {class: "vt-box"});
  const t = transport({video: () => v, what: () => o.what || "the video", box: () => box});
  v.controls = false;
  v.dataset.bar = "1";
  v.tabIndex = -1;
  v.addEventListener("click", () => t.toggle());
  box.addEventListener("keydown", t.key);
  t.watch(v);
  box.append(v, t.bar);
  return box;
}

// o.live: the run's own log while it runs: its tail is read again every 15 s
let LIVE_TIMER = 0;
async function openViewer(b, key, kind, tail, bytes, o) {
  const dlg = $("viewer"), body = $("viewer-body"), tailBtn = $("viewer-tail");
  clearTimeout(LIVE_TIMER);
  if (!dlg.open) rememberOpener();
  // o.title: a title in words. The title attribute keeps the key
  $("viewer-title").dataset.full = (o && o.title) || key.replace(RUN_REL, "") || key;
  $("viewer-title").classList.toggle("is-words", !!(o && o.title));
  $("viewer-title").title = key;
  // A media size shows too: a 10 B "video" is clearly not a video
  if (bytes === undefined || bytes === null) bytes = SIZES.get(`${b}|${key}`);
  body.replaceChildren();
  body.classList.toggle("media", kind === "video" || kind === "image");
  // Safari does not make a scroll container focusable on its own
  for (const [k, v] of [["tabindex", "0"], ["role", "region"], ["aria-label", `Contents of ${key.split("/").pop()}`]]) {
    if (kind === "text") body.setAttribute(k, v); else body.removeAttribute(k);
  }
  tailBtn.hidden = true;
  // o.clip: the clip page, for Clip details in the bar
  const toClip = $("viewer-clip");
  if (toClip) {
    toClip.hidden = !(o && o.clip);
    toClip.setAttribute("href", o && o.clip ? o.clip : "#/");
  }
  const q = `b=${enc(b)}&key=${enc(key)}`;
  if (!dlg.open) dlg.showModal();
  setMeta(bytes !== undefined && bytes !== null ? size(bytes) : "");   // a closed dialog is 0 wide
  if (kind === "video") {
    const v = h("video", {src: `/api/object?${q}`, autoplay: true, preload: "metadata"});
    v.addEventListener("error", () => {
      body.classList.remove("media");
      // The server refuses the restricted bucket's videos, so a video that does not play is incomplete or in another
      // format
      body.replaceChildren(errorBlock("This video could not be played.", "The file may be incomplete, or in a format this " +
        "browser cannot play (H.264 MP4 and WebM play here).", "Download it from the S3 console and play it locally."));
    });
    // o.at: seconds from the clip's start
    if (o && Number.isFinite(o.at)) v.addEventListener("loadedmetadata", () => { v.currentTime = Math.min(o.at, v.duration || o.at); }, {once: true});
    body.append(videoBox(v), (o && o.after) || "");
  }
  else if (kind === "image") body.append(h("img", {src: `/api/object?${q}`, alt: key}));
  else if (kind === "html") {
    body.append(h("iframe", {src: `/api/html?${q}`, sandbox: "", referrerpolicy: "no-referrer", title: key}));
  } else {
    if (tail === undefined) tail = /\.(log|out|err)$/i.test(key);
    const live = !!(o && o.live) && tail;
    body.append(loading());
    // Stop reading when the viewer closed or shows another file
    const here = () => dlg.open && $("viewer-title").title === key;
    const read = async (first) => {
      try {
        const t = await api("/api/text", {b, key, tail: tail ? "1" : "0"});
        if (!here()) return;
        const end = body.scrollTop + body.clientHeight >= body.scrollHeight - 4, top = body.scrollTop;
        setMeta([t.truncated ? `${size(t.size)}, showing the ${tail ? "last" : "first"} ${size(t.text.length)}`
          : size(t.size), live && t.modified ? `uploaded ${ago(t.modified)}` : "", live ? "re-read every 15 s" : ""]
          .filter(Boolean).join(", "), live ? liveMeta(o) : null);
        body.replaceChildren(t.text ? logPre(key, mask(pretty(key, t.text, t.truncated)))
          : h("p", {class: "empty-text", text: "This file is empty."}));
        tailBtn.hidden = !t.truncated;
        if (t.truncated) {
          tailBtn.textContent = tail ? "Show start" : "Show end";
          tailBtn.onclick = () => openViewer(b, key, kind, !tail, undefined, o);
        }
        body.scrollTop = first ? (tail ? body.scrollHeight : 0) : end ? body.scrollHeight : top;
      } catch (e) {
        if (!here()) return false;
        // A failed re-read keeps the content shown
        if (!first) return true;
        const next = nextFor(e.message, e.status);
        body.replaceChildren(errorBlock("Could not read this file.", e.message || String(e), next === NEXT ? "Close it and Refresh, or " +
          "check that the UI is still running in its terminal." : next));
        return false;
      }
      return live;
    };
    // After a failed or throttled read the next waits longer (api.js slower)
    const soon = () => {
      LIVE_TIMER = setTimeout(async () => {
        if (document.visibilityState !== "visible") { soon(); return; }
        const began = redrawStart();
        const more = await read(false);
        redrawEnd(began);
        if (more) soon();
      }, slower(15000));
    };
    if (await read(true)) soon();
  }
}

function closeViewer() {
  clearTimeout(LIVE_TIMER);
  $("viewer-body").replaceChildren();   // stops the video download
  $("viewer").close();
}

// --- About this step (/api/explain) ----------------------------------------------------------------------------------
// A run in an unknown folder gets the run folder text (page:dir)
const EXPLAIN_PAGES = new Set(["launch", "desktop", "cache", "pins", "checks", "drive", "browse", "clip", "dir", "job", "exec",
  "flywheel", "bench", "data", "coverage", "agent", "scenarios"]);
// No station holds these run folders: each has its run:<folder> text
const FLYWHEEL_RUNS = new Set(["flywheel-gate", "flywheel-mine", "flywheel-review", "flywheel-cycle", "flywheel-candidate",
  "improve", "search-eval"]);
function explainKey() {
  const [v, a, b] = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  if (!v) return "home";
  if (v === "step") return CONFIG && CONFIG.steps.some((s) => s.id === a) ? `stage:${a}` : null;
  if (v === "run") return CONFIG && (stepOfDir(a, b) || FLYWHEEL_RUNS.has(b)) ? `run:${b}` : "page:dir";
  if (v === "flywheel" && a === "review") return "page:flywheel-review";
  return EXPLAIN_PAGES.has(v) ? `page:${v}` : null;
}
const aboutLabel = (key) => (/^stage:/.test(key || "") ? "About this stage" : /^run:/.test(key || "") ? "About this step"
  : "About this page");
const aboutButton = (key) => h("button", {type: "button", class: "quiet about-btn", "aria-haspopup": "dialog",
  onclick: (e) => openExplain(key, e.currentTarget)}, aboutLabel(key));
// `…` becomes code. A pai.toml setting breaks only between its table and its key (settingCode), so it never runs out of
// a narrow box. "2 start(s)" becomes a plural
const codeSpans = (s) => String(s ?? "").replace(/\b(\d+) ([a-z]+)\(s\)/g, (m, n, w) => `${n} ${w}${n === "1" ? "" : "s"}`)
  .split("`").map((p, i) => (!(i % 2) ? p : p.startsWith("[") ? settingCode(p)
  : h("code", {class: p.length <= 32 ? "nowrap" : null, text: p})));
const explainDl = (pairs) => h("dl", {class: "kv explain-kv"}, pairs.flatMap(([k, v]) => [h("dt", {}, codeSpans(k)),
  h("dd", {}, Array.isArray(v) ? v.map((x) => h("div", {}, codeSpans(x))) : codeSpans(v))]));
const explainSection = (x) => h("section", {class: "explain-sec"}, h("h3", {text: x.title}),
  (x.items || []).map((t) => h("p", {}, codeSpans(t))), x.rows ? explainDl(x.rows) : null, x.terms ? explainDl(x.terms) : null);
// The technical facts are long for a first reader: a closed disclosure
const hereSection = (x) => h("details", {class: "disclosure explain-here", "data-key": "explain-here"},
  h("summary", {}, h("span", {class: "record-title", text: x.title}),
    h("span", {class: "record-hint", text: "commands, instance types, time limits, pinned versions"})),
  h("div", {class: "well"}, explainDl(x.rows), (x.steps || []).map((st) => [h("h4", {text: st.title}), explainDl(st.rows)])));
const EXPLAINED = new Map();   // they do not change while the UI runs
let EXPLAIN_OPENER = null;     // [opener button, its focusKey]
// Where a click does not focus a button, focus would stay in the closed dialog
const inPage = () => FOCUSABLE.split(", ").flatMap((s) => [`#view ${s}`, `#detail ${s}`]).join(", ");
function explainClosed() {
  const [el, k] = EXPLAIN_OPENER || [];
  EXPLAIN_OPENER = null;
  setTimeout(() => {
    const a = document.activeElement;
    if (a && a !== document.body && a.isConnected && !$("explain").contains(a)) return;
    const to = el && el.isConnected ? el : k && [...document.querySelectorAll(inPage())].find((x) => focusKey(x) === k);
    if (to) to.focus({preventScroll: true});
  }, 0);
}
async function openExplain(key, opener) {
  const dlg = $("explain"), body = $("explain-body"), title = $("explain-title"), sub = $("explain-sub");
  if (!dlg.dataset.wired) {
    dlg.dataset.wired = "1";
    $("explain-close").addEventListener("click", () => dlg.close());
    dlg.addEventListener("close", explainClosed);
    // Back or a link to another page changes the view under the dialog: the text no longer belongs to it
    window.addEventListener("hashchange", () => { if (dlg.open) dlg.close(); });
  }
  if (!dlg.open) {
    EXPLAIN_OPENER = opener ? [opener, focusKey(opener)] : null;
    dlg.showModal();
  }
  title.textContent = aboutLabel(key);
  sub.textContent = "";
  body.dataset.key = key;
  body.replaceChildren(loading());
  const here = () => dlg.open && body.dataset.key === key;
  try {
    const x = EXPLAINED.get(key) || await api("/api/explain", {key});
    EXPLAINED.set(key, x);
    if (!here()) return;
    title.replaceChildren(...keep(codeSpans(x.title)));
    sub.replaceChildren(...keep(codeSpans(x.subtitle)));
    const secs = x.sections.map(explainSection);
    const at = x.sections.findIndex((s) => s.title === "Words to know" || s.title === "On this page");
    if (x.here) secs.splice(at < 0 ? secs.length : at, 0, hereSection(x.here));
    body.replaceChildren(...keep([secs, (x.see || []).length ? h("section", {class: "explain-sec explain-see"},
      h("p", {text: "Read more in the repository:"}), h("ul", {class: "plain-list"}, x.see.map((p) => h("li", {}, code(p)))))
      : null]));
    body.scrollTop = 0;
  } catch (e) {
    if (here()) body.replaceChildren(errorBlock("Could not load this explanation.", e.message || String(e), nextFor(e.message, e.status)));
  }
}

function announce(text) {
  const el = $("announce");
  el.textContent = "";
  setTimeout(() => { el.textContent = text; }, 50);   // announce again even when the text is the same
}
// --- List tables -----------------------------------------------------------------------------------------------------
// A run that EC2 no longer lists has no Via
const VIA = {sfn: "Step Functions", ec2: "Direct EC2", runtime: "Search runtime", batch: "Batch", hyperpod: "HyperPod"};
function via(r) {
  return r.execution_arn ? "Step Functions" : VIA[r.backend] || (r.job_id || (r.compute || {}).batch_job_id ? "Batch" : "");
}
const consoleOf = (region, path) => `https://${region}.console.aws.amazon.com/${path}`;
// The bucket's word, never its name: a name can hold the account ID
const BUCKET_SAY = {restricted: "The drives' originals before blurring, and what is made from them. "};
function bucketFact(b, p) {
  const rg = b === "gpu" ? CONFIG.region : CONFIG.src_region;
  const name = (CONFIG.buckets || {})[b];
  if (!name) return null;
  const r = encodeURIComponent(rg || "");
  return h("a", {href: consoleOf(r, `s3/buckets/${encodeURIComponent(name)}?region=${r}${p ? `&prefix=${encodeURIComponent(p)}` : ""}`),
    target: "_blank", rel: "noopener noreferrer", title: `${BUCKET_SAY[b] || ""}Open it in the S3 console (${rg})`}, bucketWord(b), extMark());
}
function viaUrl(r) {
  // r.compute: a finished run's status record
  const c = r.compute || {};
  const arn = r.exec ? r.arn : r.execution_arn || c.sfn_execution;
  const region = (x) => encodeURIComponent(x || "");
  if (arn && /^arn:aws[a-z-]*:states:[a-z0-9-]+:[0-9]{12}:execution:[A-Za-z0-9_.:-]+$/.test(arn)) {
    const rg = region(String(arn).split(":")[3]);
    return consoleOf(rg, `states/home?region=${rg}#/v2/executions/details/${arn}`);
  }
  const iid = r.instance_id || c.instance_id, job = r.job_id || c.batch_job_id;
  if (iid && /^i-[0-9a-f]{8,17}$/.test(iid)) {
    const rg = region(CONFIG.region);
    return consoleOf(rg, `ec2/home?region=${rg}#InstanceDetails:instanceId=${iid}`);
  }
  if (job && /^[0-9a-f-]{36}$/.test(job)) {
    const rg = region(r.bucket === "gpu" ? CONFIG.region : CONFIG.src_region);
    return consoleOf(rg, `batch/home?region=${rg}#jobs/detail/${job}`);
  }
  return null;
}
// A text link: a button would widen the column
const viaSub = (r) => {
  const word = r.exec ? "Step Functions" : via(r), url = viaUrl(r);
  if (!word) return null;
  const what = word === "Direct EC2" ? "instance" : word === "Batch" ? "job" : "execution";
  // a run past its limit keeps it on a narrow plate: its billing may be stuck
  return h("span", {class: r.overdue ? "cell-sub via-sub keep" : "cell-sub via-sub narrow-hide"}, url ? h("a", {href: url, class: "quiet-link", target: "_blank",
    rel: "noopener noreferrer", title: `Open this ${what} in the AWS console`}, word, extMark(),
  h("span", {class: "sr-only", text: " (opens in a new tab)"})) : word);
};

// When a run started: the first time that parses, so a cut run.json start does not hide the execution's
const runStart = (r) => [r.started, r.execution_started, r.instance_launched, r.time].find(okTime);
// In an ⓘ, where keyboard users can read it
const limitAbout = "Past its time limit: a running run has run longer than its stage's longest billing guard and wait, " +
  "with every parameter at its maximum. A Spot relaunch or a capacity wait can add " +
  "time, so it may be stuck, not must be. Only running runs are checked: not an allocated run (no compute yet), and not " +
  "the runs of a loop or a Transfer batch (their execution is the parent's).";
const allocatedAbout = "Allocated: a launch or a pipeline reserved the run ID and wrote its records, and no compute has " +
  "started it yet. It is not running and bills nothing. The row says what it waits for: the earlier steps of its " +
  "pipeline, or its launch. A run whose pipeline ended, or whose launch did not start it, never starts: its runs cancel " +
  "command closes its record as cancelled.";
// stages.py max_wait_min. On a narrow plate the word is "Past limit": the long one wraps to 3 lines
const overdueLamp = (r) => {
  if (!r.overdue) return null;
  // the limit, so the time so far beside it says by how much
  const long = r.limit_min ? `Past its ${dur(r.limit_min * 60)} limit` : "Past its time limit";
  const el = status("caution", long);
  const w = el.querySelector(".word");
  w.replaceChildren(h("span", {class: "od-long", text: long}), h("span", {class: "od-short", "aria-hidden": "true", text: "Past limit"}));
  el.title = long;
  return h("span", {class: "overdue"}, el);
};
const idCell = (href, text, sub) => [href ? idLink(href, text) : code(text), sub ? h("span", {class: "cell-sub", text: sub}) : null];

// The UTC time today, else the day and time this year, else the date
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function shortUtc(iso) {
  const d = new Date(iso), now = new Date();
  if (Number.isNaN(d.getTime())) return when(iso).replace(/ UTC$/, "");
  const hm = `${String(d.getUTCHours()).padStart(2, "0")}:${String(d.getUTCMinutes()).padStart(2, "0")}`;
  if (d.toISOString().slice(0, 10) === now.toISOString().slice(0, 10)) return hm;
  if (d.getUTCFullYear() === now.getUTCFullYear()) return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${hm}`;
  return d.toISOString().slice(0, 10);
}
function whenCell(begin, end, took, about, sub) {
  // A time that does not parse is no time (okTime): the cell reads a dash, not an error for the whole page
  const at = okTime(begin) ? begin : okTime(end) ? end : null;
  // No time: the dash for the eye, the line for everyone
  if (!at && sub) {
    return h("span", {class: "when-cell", title: sub}, h("span", {class: "missing", "aria-hidden": "true", text: "—"}),
      h("span", {class: "cell-sub", text: sub}));
  }
  if (!at) return dash();
  // A start that does not parse leaves the end in the cell: say so, so it does not read as the start
  if (begin && at !== begin && !sub) sub = "finished; start not readable";
  const title = [okTime(begin) ? `Started ${when(begin)}` : null, okTime(end) ? `ended ${when(end)}` : null, ago(at), local(at), about]
    .filter(Boolean).join(", ");
  // The "·" stays on the time's line, so no line starts with it
  return h("span", {class: "when-cell", title}, h("span", {class: "nowrap", text: took ? `${shortUtc(at)} ·` : shortUtc(at)}),
    took ? [" ", h("span", {class: "when-took nowrap", text: took})] : null, sub ? h("span", {class: "cell-sub", text: sub}) : null);
}
// A run's When: a running run has no end, and its duration is so far: a duration_s or finish in its run.json is an
// earlier attempt's
function runWhen(r) {
  const given = r.started || r.execution_started || r.instance_launched;
  const own = [r.started, r.execution_started, r.instance_launched].find(okTime);
  const live = stateOf(r.status) === "running";
  const took = live ? soFar(runStart(r)) : dur(r.duration_s);
  const end = live ? null : r.finished;
  if (own) return whenCell(own, end, took);
  if (given && okTime(end)) return whenCell(null, end, took, null, "finished; start not readable");
  if (given && live) return whenCell(r.time, null, took, "estimated from its log or run ID", "running; start not readable");
  if (r.record_written) return whenCell(null, end || r.time, took, null, "finished; start not recorded");
  return whenCell(r.time, end, took, "estimated from its log or run ID");
}
// A path wraps after a "/", so its folder and file names stay whole where they fit
const slashBreaks = (t) => String(t).split(/(?<=\/)/).flatMap((p, i) => (i ? [h("wbr"), p] : [p]));
// x.title: what a short word counts (a gate's caveats)
const resultLine = (x) => h("span", {class: "result", title: x.title ? mask(x.title) : null}, status(lookKind(x.kind), mask(x.word)),
  x.text ? h("span", {class: "result-text clamp-3", title: mask(x.text)}, typeof x.href === "string" && x.href.startsWith("#/")
    ? h("a", {href: x.href}, mask(x.text)) : slashBreaks(mask(x.text))) : null);
// cols: table() columns, each with cell(x). filter: the filter's placeholder (none: no filter)
function runTable(items, cols, filter, o) {
  const el = table(cols, items.map((x) => cols.map((c) => c.cell(x))), o);
  el.querySelector("table").classList.add("runs");
  return filter ? filterable(el, items.length, filter) : [null, el];
}
const runCol = {
  status: (get = (x) => x.status) => ({t: "Status", shrink: true, cell: (x) => statusPill(get(x))}),
  id: (t, href, text) => ({t, cell: (x) => idLink(href(x), text(x))}),
  when: (cell) => ({t: "When", shrink: true, title: "In UTC", cell}),
};

// o.execs: executions without a run folder (failed or still starting). o.jobs: an NCore or anonymisation run's ID is
// its Batch job ID
function runsTable(runs, steps, o) {
  o = o || {};
  const mixed = new Set(runs.map((r) => r.bucket)).size > 1;
  const stepOf = new Map((steps || []).map((x) => [x.id, x.step]));
  const jobOf = new Map((o.jobs || []).map((j) => [j.id, j.name]));
  const execs = (o.execs || []).map((x) => ({exec: true, arn: x.arn, run_id: x.name, status: x.starting ? "STARTING" : x.status,
    starting: !!x.starting, started: x.started, stopped: x.stopped, time: x.started, machine: x.machine, reason: x.reason}));
  const newest = (a, b) => String(b.time || "").localeCompare(String(a.time || ""));
  // The runs of a drive stay together, the drive with the newest run first
  const byDrive = runs.some((r) => (r.drives || []).length);
  // Else the drive is the line under the Run ID
  const driveCol = byDrive && runs.filter((r) => (r.drives || []).length).length * 2 >= runs.length;
  const driveOf = (r) => ((r.drives || [])[0] || "");
  const latest = new Map();
  for (const r of runs) if (driveOf(r) && String(r.time || "") > String(latest.get(driveOf(r)) || "")) latest.set(driveOf(r), r.time);
  const groupTime = (r) => (driveOf(r) ? latest.get(driveOf(r)) : r.time);
  const sorted = [...runs, ...execs].sort(byDrive ? (a, b) => String(groupTime(b) || "").localeCompare(String(groupTime(a) || ""))
    || driveOf(a).localeCompare(driveOf(b)) || newest(a, b) : newest);
  // A row per drive over its runs, as the Ingest jobs
  const grouped = driveCol;
  // A derived run goes under the run that it read, and a scenario library takes its AlpaSim runs (AGGREGATES). In a
  // drive's group only with the same drive
  const depth = new Map(), under = new Map();
  const nest = (xs) => {
    const byId = new Map(xs.filter((r) => !r.exec).map((r) => [r.run_id, r]));
    const kids = new Map(), up = new Map();
    const tie = (pa, ch) => { if (pa === ch || up.has(ch) || (grouped && driveOf(pa) !== driveOf(ch))) return;
      up.set(ch, pa); under.set(ch, pa); kids.set(pa, [...(kids.get(pa) || []), ch]); };
    for (const r of xs) if (!r.exec && AGGREGATES.has(r.dir)) for (const p of r.parents || []) if (p.stage !== r.dir && byId.has(p.run_id)) tie(r, byId.get(p.run_id));
    for (const r of xs) {
      if (r.exec || AGGREGATES.has(r.dir) || up.has(r)) continue;
      const p = (r.parents || []).find((x) => byId.has(x.run_id) && !up.has(byId.get(x.run_id)));
      if (p) tie(byId.get(p.run_id), r);
    }
    const out = [], seen = new Set();
    const put = (r, d) => { if (seen.has(r)) return; seen.add(r); out.push(r); if (d) depth.set(r, 1);
      for (const c of xs.filter((x) => (kids.get(r) || []).includes(x))) put(c, d + 1); };
    for (const r of xs) if (!up.has(r)) put(r, 0);
    for (const r of xs) put(r, 0);
    return out;
  };
  const rows = nest(grouped ? [...sorted.filter(driveOf), ...sorted.filter((r) => !driveOf(r))] : sorted);
  const stepWord = (r) => (r.exec ? machineLabel(r.machine) : r.step_label || stepOf.get(r.substep)
    || `${r.bucket === "lake" && mixed ? "Data lake " : ""}${stageWord(r.dir)}`);
  // o.mine: the run IDs of this UI's searches
  const sub = (r) => (r.exec ? "" : jobOf.get(r.run_id) || (o.mine && o.mine.has(r.run_id) ? "Your search" : ""));
  // One step: the head names it, and the column would take the IDs' width
  const stepCol = new Set(rows.map(stepWord)).size > 1;
  // Input: the runs it read and the IDENTITY parameters that tell runs apart.
  // made: `<presets> · <model>` of a Transfer or Cosmos 3 run (the presets tell runs apart), or a harvest's kind
  const made = (r) => {
    if (!r.exec && harvestSay(r.dir, r.params)) return harvestSay(r.dir, r.params);
    if (r.exec || !["transfer", "cosmos3"].includes(r.dir) || !r.model) return "";
    const ps = r.params && r.params.presets ? mask(r.params.presets).split(/\s*,\s*/).filter(Boolean).join(", ") : "";
    const say = nvidiaModel(r.model);
    const reasoner = say && r.dir === "cosmos3" && r.params && r.params.mode === "caption";
    return [ps, reasoner ? say.replace(/^Cosmos 3 \(/, "Cosmos 3 Reasoner (") : say || mask(r.model).split("/").pop()]
      .filter(Boolean).join(" · ");
  };
  // named: the row's subject (nameOfRun), without a drive that the table names already
  const sets = (r) => (r.exec ? [] : (r.datasets || []).filter((d) => d.clip || d.uri));
  const names = new Map();
  const named = (r) => {
    if (!names.has(r)) {
      // an AlpaSim run with an AlpaGym parent drove on that run's weights (run_alpasim.sh ALPAGYM_RUN)
      const nm = r.exec ? null : nameOfRun({dir: r.dir, params: r.params, result: r.result,
        drive: sets(r).map((d) => driveOfUri(d.uri)).find(Boolean),
        gym: r.dir === "alpasim" && (r.parents || []).some((p) => p.stage === "alpagym")});
      const xs = nm ? nm.subject.filter((x) => !(byDrive && x.drive && x.drive === driveOf(r))) : [];
      names.set(r, xs.length ? xs : null);
    }
    return names.get(r);
  };
  // Up to 3 identity keys, less those that the subject says. "default" tells no runs apart
  const has = (r, k) => r.params && r.params[k] !== undefined && r.params[k] !== "";
  // A renderer other than NuRec (a world model) is never cut: it tells such a run from a NuRec run of the same scene
  const ids = (r) => {
    const ks = identityKeys(r.dir, r.params).filter((k) => has(r, k) && r.params[k] !== "default" && !(k === "presets" && made(r)));
    const world = (k) => k === "renderer" && r.params[k] !== "nurec";
    // a cut scene ID or a count (2 scenes) stays in Input, in the text that the filter matches
    const said = new Set((named(r) || []).filter((x) => x.text === x.full && !x.many).map((x) => x.k).filter(Boolean));
    return [...ks.slice(0, 3), ...ks.slice(3).filter(world)].filter((k) => !said.has(k)).map((k) => [k, mask(r.params[k])]);
  };
  // A row with parameters starts its Input with its RECIPE facts, outside the clamp, so a long camera list never hides
  // them. A harvest only trains nothing, so it has no recipe facts
  const recipe = (r) => (r.exec || !r.params || !Object.keys(r.params).length || r.params.harvest_only === "1" ? []
    : RECIPE[r.dir] || []);
  const recipeLine = (r, cls) => {
    const ks = recipe(r);
    if (!ks.length) return null;
    // no line starts with "·"
    const dot = (i) => (i < ks.length - 1 ? h("span", {class: "start-dot", text: " ·"}) : null);
    // in words, the key and value as recorded in the title
    const fact = (k, i) => (has(r, k) ? h("span", {class: "start-fact", title: `${k} ${mask(r.params[k])}`},
      h("span", {class: "start-key", text: startKey(k)}), " ",
      h("span", {class: "start-value", text: startWord(k, mask(r.params[k]))}), dot(i))
      : h("span", {class: "start-fact"}, h("span", {class: "missing", text: `${startKey(k)} not recorded`}), dot(i)));
    const kids = cls || ks.some((k) => has(r, k)) ? ks.map(fact).flatMap((x, i) => (i ? [" ", x] : [x]))
      // none recorded (an older runner): one short fact fits a 390 px plate
      : [h("span", {class: "start-fact missing", title: `${listJoin(ks.map(startKey))} not recorded`,
        text: "start not recorded"})];
    return h("span", {class: `start-line${cls ? ` ${cls}` : ""}`}, kids);
  };
  // KEY=VALUE shows the whole value, and wraps after value separators. A sha256 or commit shows its first 12
  const short = (v) => String(v).replace(/^(sha256:)?([0-9a-f]{12})[0-9a-f]{28,52}$/, "$1$2…");
  // The key says Lidar already, so the lidar's word drops it
  const sensorVal = (k, v) => h("span", {class: "tok-v", title: v}, sensorWords(v).flatMap((w, i) => [i ? ", " : null,
    h("span", {class: "nowrap", text: k === "lidar" && /^Lidar ./.test(w) ? w.slice(6) : w})]));
  const tokVal = (k, v) => (SENSOR_KEYS.has(k) ? sensorVal(k, v)
    : valWord(k, v) !== v ? h("span", {class: "tok-v", title: v, text: valWord(k, v)})
    // a list of short names wraps between its names. A list with a long item (URIs) wraps inside its items
    : /,/.test(v) && String(v).split(",").every((x) => x.trim().length <= 32)
      ? h("code", {}, String(v).split(/\s*,\s*/).flatMap((x, i) => [i ? ", " : null,
      h("span", {class: "nowrap", text: x})]))
    : h("code", {}, breakable(short(v))));
  const setEl = (d) => (d.clip ? h("span", {class: "input-clip", title: `${d.source} clip ${d.clip}`}, `${d.source} `,
    idLink(`#/data/${enc(d.source)}`, d.clip)) : h("code", {class: "tok", title: d.uri}, breakable(d.uri)));
  // The ID alone does not say what it is
  const parentEl = (p, r) => h("span", {class: "input-run"}, h("span", {class: "input-step", text: `${stageWord(p.stage)} · `}),
    idLink(runHref(p.b || r.bucket, p.stage, p.run_id), p.run_id));
  // A search's input is its query, then its conditions in words (o.conds). Input shows it, not Outcome
  const asked = (r) => (!r.exec && r.dir === "search-query" && r.result && r.result.text ? mask(r.result.text) : "");
  const askedConds = (r) => (!r.exec && r.dir === "search-query" && r.result && o.conds ? mask(o.conds(r).join(" · ")) : "");
  // Not the run that it sits under or those nested under it: the ↳ says it
  const shownParents = (r) => (r.parents || []).filter((p) => p.stage && p.run_id
    && !(under.get(r) && under.get(r).run_id === p.run_id)
    && ![...under].some(([c, pa]) => pa === r && c.run_id === p.run_id));
  // A narrow plate hides Input: its first run or dataset and key go under the run ID, so the clip and the cameras stay
  // on the page
  const narrowIn = (r) => {
    if (r.exec) return null;
    const p = shownParents(r)[0], d = sets(r)[0], k = ids(r)[0];
    const q = asked(r) || askedConds(r);
    const first = p ? parentEl(p, r) : d ? setEl(d) : q ? h("span", {text: q}) : null;
    const c = asked(r) && askedConds(r);
    const key = k ? h("span", {class: "tok"}, `${keyWord(k[0])} `, tokVal(k[0], k[1])) : c ? h("span", {text: c}) : null;
    return first || key ? h("span", {class: "cell-sub narrow-only run-input"}, first, first && key ? h("br") : null, key) : null;
  };
  const input = (r) => {
    const ps = shownParents(r);
    const ds = sets(r);
    const mk = made(r) || asked(r), cw = askedConds(r);
    const keys = r.exec ? [] : ids(r);
    const line = recipeLine(r);
    // The runner writes run.json when it exits: a dash with the reason, not an empty cell
    const why = !r.exec && r.has_run_json === false && stateOf(r.status) === "running"
      ? "No record yet: the run writes it, with its input, when it ends" : "";
    if (!ps.length && !ds.length && !mk && !cw && !keys.length) {
      return line ? h("td", {class: "input-cell"}, line) : why ? h("td", {class: "input-cell"},
        h("span", {class: "missing", title: why, "aria-hidden": "true", text: "—"}), h("span", {class: "sr-only", text: why})) : "";
    }
    const text = [...(mk ? [mk] : []), ...(cw ? [cw] : []), ...keys.map(([k, v]) => `${k}=${v}`),
      ...ps.map((p) => `${stageWord(p.stage)} ${p.run_id}`), ...ds.map((d) => (d.clip ? `${d.source} clip ${d.clip}` : d.uri))].join(" · ");
    // Each run or dataset starts its own line: fitIds fits an ID to the cell width, so a "·" beside it would push it to
    // a further line. The clamp cuts the runs it read, not the settings
    const pairs = keys.length ? h("span", {}, keys.map(([k, v]) => h("span", {class: "tok"}, `${keyWord(k)} `, tokVal(k, v)))
      .flatMap((x, i) => (i ? ["\u00a0· ", x] : [x]))) : null;
    // Outside the clamp: a long query fills its 3 lines, and the conditions tell searches of the same words apart
    const conds = mk && cw ? h("div", {class: "input-conds"}, breakable(cw)) : null;
    const lines = [...(mk ? [h("span", {}, breakable(mk))] : []), ...(cw && !conds ? [h("span", {}, breakable(cw))] : []),
      ...(pairs ? [pairs] : []), ...ps.map((p) => parentEl(p, r)), ...ds.map(setEl)];
    // Show all names its row (a screen reader hears one toggle per row)
    const box = clampBox(text, {name: `the input of ${r.run_id}`, kids: lines.flatMap((x, i) => (i ? [h("br"), x] : [x]))});
    box.firstElementChild.title = text;
    return h("td", {class: "input-cell"}, line, box, conds);
  };
  const withInput = rows.some((r) => !r.exec && ((r.parents || []).some((p) => p.stage && p.run_id) || sets(r).length
    || made(r) || asked(r) || askedConds(r) || ids(r).length || recipe(r).length));
  // Outcome: the server's _run_info result line, or the reason
  const bad = (r) => ["failed", "caution"].includes(stateOf(r.status));
  // A stopped run (aborted, cancelled) shows its recorded reason too, never "No reason recorded" (it needs no look)
  const told = (r) => !!r.failure_phase && (bad(r) || stateOf(r.status) === "stopped");
  // A long failure can be read where it is
  const clamp = (text) => clampBox(text, {name: "the reason"});
  // A row that leads with its library (nameOfRun) does not say it again in Outcome
  const bare = (x, r) => {
    const s = x.subject, t = x.text;
    return typeof s === "string" && s && typeof t === "string" && t.startsWith(s) && named(r)
      ? {...x, text: t.slice(s.length).replace(/^(: | · )/, "")} : x;
  };
  const logButton = (r) => h("button", {type: "button", class: "quiet row-log", "aria-label": `Open the log of ${r.run_id}`,
    onclick: () => openViewer(r.bucket, r.log_key, "text", true)}, "Open the log");
  // "(see infer.log)" becomes a button that opens that log from the run's folder (run_autolabel.sh uploads it beside
  // run.json). A row without its folder keeps the name in its text
  const reason = (r) => {
    const raw = maskErr(r.failure_phase), m = /\s*\(see ([\w.-]+\.log)\)/i.exec(raw);
    const key = String(r.log_key || ""), dir = r.prefix ? String(r.prefix).replace(/\/?$/, "/") : key.slice(0, key.lastIndexOf("/") + 1);
    if (!m || !dir) return clamp(cap(raw));
    const btn = r.log_key && key.split("/").pop() === m[1] ? logButton(r)
      : h("button", {type: "button", class: "quiet row-log", "aria-label": `Open ${m[1]} of ${r.run_id}`,
        onclick: () => openViewer(r.bucket, dir + m[1], "text", true)}, `Open ${m[1]}`);
    return h("span", {class: "result", title: raw}, clamp(cap(raw.replace(m[0], ""))), " ", btn);
  };
  // Capitalise the reason, with no full stop in a table row. Outcome does not repeat the Status lamp's word
  const said = (r) => (r.result ? resultLine(besideLamp(r.status, asked(r) ? {...r.result, text: ""} : bare(r.result, r)))
    : r.exec ? h("span", {class: "result"}, h("span", {text: r.starting ? "No run folder yet" : "No run folder"}),
      r.reason ? clamp(cap(maskErr(r.reason))) : null)
      // A failed or caution reason gets its mark, so the worst row never reads the calmest. A stop needs no action
      : told(r) ? (bad(r) ? h("div", {class: `told is-${stateOf(r.status)}`}, mark(stateOf(r.status)), reason(r)) : reason(r))
        : bad(r) ? h("span", {class: "result"}, none("No reason recorded"), " ", r.log_key ? logButton(r)
          : h("a", {class: "row-log", href: runHref(r.bucket, r.dir, r.run_id), "aria-label": `Open the run ${r.run_id}`}, "Open the run"))
          // An allocated run: what it waits for (the server's waiting)
          : r.status === "ALLOCATED" ? h("span", {class: "result"}, clamp(r.waiting || "Waiting to start"))
            // The status record's verdict, for a run without a result line
            : r.verdict ? h("span", {class: "result-text", text: `Verdict: ${r.verdict}`}) : null);
  // A run past its time limit may bill while it is stuck: its limit, its log and the plan that stops it
  const lateSub = (r) => {
    const parts = [r.limit_min ? `${dur(r.limit_min * 60)} limit` : null,
      r.log_key ? h("button", {type: "button", class: "quiet row-log", "aria-label": `Open the log of ${r.run_id}`,
        onclick: () => openViewer(r.bucket, r.log_key, "text", true)}, "Open log") : null,
      r.cancel_cmd ? copyButton(r.cancel_cmd, "Copy stop", `Copy the command that stops ${r.run_id} (runs cancel)`) : null]
      .filter(Boolean);
    return parts.length ? h("span", {class: "cell-sub late-sub"}, parts.flatMap((x, i) => (i ? [" · ", x] : [x]))) : null;
  };
  // An ended run without a result line says so (never a dash for a run that ended)
  const ended = (r) => ["ok", "stopped"].includes(stateOf(r.status));
  const outcome = (r) => h("td", {class: "result-cell"}, said(r)
    // an import has no result line: a good one is no "Not recorded" beside a failed one
    || (ended(r) && !r.exec && r.dir !== "dataset-import" ? none("Not recorded") : dash()));
  // A reason has the same place in every stage's table
  const withOutcome = rows.some((r) => r.result || r.exec || r.verdict || r.status === "ALLOCATED" || bad(r) || told(r));
  // On a narrow plate, Outcome moves to a line under the ID
  const narrowSaid = (r) => { const x = withOutcome && said(r); return x ? h("span", {class: "cell-sub narrow-only"}, x) : null; };
  const withVia = rows.some((r) => r.exec || via(r));
  // The free width goes after the IDs and their times. What a run read tells runs apart, so Input does not give its
  // width to Run
  const grows = withOutcome ? "outcome" : withInput ? "input" : "when";
  // The drive's link on every row, so the filter finds it, muted after its first row
  const driveCell = (r, i) => {
    const d = driveOf(r);
    if (!d) return dash();
    const repeat = i > 0 && driveOf(rows[i - 1]) === d;
    return h("span", {class: `drive-cell${repeat ? " is-repeat" : ""}`}, idLink(`#/drive/${enc(d)}`, d),
      r.drives.length > 1 ? h("span", {class: "cell-sub", text: `and ${plural(r.drives.length - 1, "more drive")}`}) : null);
  };
  // The server's unstarted (its pipeline ended): stopped, not waiting (capRows)
  const dead = (r) => !r.exec && r.status === "ALLOCATED" && !!r.unstarted;
  // A row with a subject links it, its run ID under it with Copy. The name never wraps inside an ID
  const runCell = (r) => {
    const href = r.exec ? `#/exec/${enc(r.arn)}` : runHref(r.bucket, r.dir, r.run_id), xs = named(r);
    if (!xs) return idCell(href, r.run_id, sub(r));
    const parts = xs.map((x) => (x.text.includes(" ") ? x.text : h("span", {class: "run-part", text: x.text})));
    return [h("a", {href, class: "run-name", title: xs.map((x) => x.full).join(" · ")}, parts.flatMap((x, i) => (i ? ["\u00a0· ", x] : [x]))),
      h("span", {class: "cell-sub mono run-id"}, idCopy(r.run_id)), sub(r) ? h("span", {class: "cell-sub", text: sub(r)}) : null];
  };
  // Among runs with results, a ✓ beside no result reads as a clean pass: the neutral mark
  const unscored = (r) => withOutcome && !r.exec && stateOf(r.status) === "ok" && !r.result && !r.verdict
    && r.dir !== "dataset-import";
  const noResult = () => {
    const el = status("idle", "Succeeded");
    el.title = "Run: Succeeded · no result recorded";
    el.append(h("span", {class: "sr-only", text: " (no result recorded)"}));
    return el;
  };
  // The columns: Status, Step, Drive, Run, Input, When and Outcome
  const out = runTable(rows, [{...runCol.status(), cell: (r) => [dead(r) ? status("stopped", "Will not start")
    : r.exec ? statusPill(r.status) : unscored(r) ? noResult() : runLamp(r.status, r.result, withOutcome), overdueLamp(r)]},
    ...(stepCol ? [{t: "Step", cls: "step-col", cell: (r) => stepWord(r) || dash()}] : []),
    ...(driveCol && !grouped ? [{t: "Drive", cls: "drive-col", cell: (r) => driveCell(r, rows.indexOf(r))}] : []),
    {t: "Run", cls: "run-col", cell: (r) => [runCell(r),
      byDrive && !driveCol && driveOf(r) ? h("span", {class: "cell-sub run-drive"}, "drive ", idLink(`#/drive/${enc(driveOf(r))}`, driveOf(r))) : null,
      withInput ? narrowIn(r) : null, recipeLine(r, "cell-sub narrow-only"), narrowSaid(r)]},
    ...(withInput ? [{t: "Input", cls: "narrow-hide input-col", grow: grows === "input", cell: input}] : []),
    // Via is the line under When: a column of its own does not fit a plate next to the panel
    {...runCol.when((r) => [r.exec ? whenCell(r.started, r.stopped,
      between(r.started, r.stopped) || (r.starting ? soFar(r.started) : "")) : runWhen(r),
    r.overdue && !r.exec ? lateSub(r) : null, withVia ? viaSub(r) : null]), grow: grows === "when"},
    ...(withOutcome ? [{t: "Outcome", cls: "result-col narrow-hide wrap", grow: grows === "outcome", cell: outcome}] : [])],
  "Filter runs", {stack: true});
  if (depth.size) {
    const trs = [...out[1].querySelectorAll("tbody > tr")];
    rows.forEach((r, i) => { if (depth.has(r) && trs[i]) trs[i].classList.add("child-row"); });
  }
  const n = rows.filter(dead).length;
  if (n) {
    const trs = [...out[1].querySelectorAll("tbody > tr")];
    rows.forEach((r, i) => { if (dead(r) && trs[i]) trs[i].classList.add("dead-row"); });
  }
  // o.stepKey or o.pickKey: the list whose pick stays across redraws
  const bySteps = !!o.stepKey && stepCol && rows.length >= FILTER_ROWS;
  const picks = bySteps || n ? stepToggle(out, rows.map((r) => (bySteps ? stepWord(r) : "")), o.stepKey || o.pickKey, null, n) : null;
  // after the step toggle, which marks the rows by their index
  if (grouped) {
    const groups = [];
    for (const r of rows) {
      const last = groups[groups.length - 1];
      if (last && last[0] === driveOf(r)) last[1].push(r); else groups.push([driveOf(r), [r]]);
    }
    byDriveRows(out[1], groups, "run");
  }
  return [...out, picks];
}

// The steps keep the order of their names, so a redraw moves no button. key keeps the pick. steps: each row's step
// word, in the table's order. n: the rows that will not start
const STEP_PICK = new Map();
const DEAD_PICK = "\u0000dead";   // the pick of Will not start (no step word)
function stepToggle(out, steps, key, label, n) {
  const [filter, wrap] = out;
  const body = wrap.querySelector("tbody");
  const trs = [...body.querySelectorAll(":scope > tr:not(.no-match)")];
  steps.forEach((w, i) => { if (trs[i] && w) trs[i].dataset.step = w; });
  const counts = new Map();
  for (const w of steps) if (w) counts.set(w, (counts.get(w) || 0) + 1);
  const bySteps = counts.size >= 2, byDead = !!n && n < steps.length;
  if (!bySteps && !byDead) return null;
  const btn = (w, word, count, kind) => h("button", {type: "button", class: "quiet", "data-step": w === DEAD_PICK ? null : w,
    "data-dead": w === DEAD_PICK ? "1" : null, "aria-pressed": "false", onclick: () => pick(w, true)},
  kind ? mark(kind) : null, h("span", {text: word}), h("span", {class: "ov-n", text: String(count)}));
  const group = h("div", {class: "view-toggle step-filter", role: "group", "aria-label": label || "Show the runs"},
    btn("", "All", steps.length), bySteps ? [...counts].sort(([a], [b]) => a.localeCompare(b)).map(([w, c]) => btn(w, w, c)) : null,
    byDead ? btn(DEAD_PICK, "Will not start", n, "stopped") : null);
  function pick(w, user) {
    if (w === DEAD_PICK ? !byDead : !(bySteps && counts.has(w))) w = "";
    if (key) { if (w) STEP_PICK.set(key, w); else STEP_PICK.delete(key); }
    for (const b of group.querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(b.dataset.dead ? w === DEAD_PICK : b.dataset.step === w));
    }
    const dead = w === DEAD_PICK, step = dead ? "" : w;
    for (const el of [body, wrap]) { if (step) el.dataset.step = step; else delete el.dataset.step; }
    if (dead) body.dataset.dead = "1"; else delete body.dataset.dead;
    wrap.classList.toggle("show-dead", dead);
    const input = filter && filter.querySelector("input");
    // The filter's handler shows the rows and fits the IDs again
    if (user && input) input.dispatchEvent(new Event("input"));
    else { showRows(body); if (user) fitIds(wrap); }
  }
  pick((key && STEP_PICK.get(key)) || "", false);
  return group;
}

const jobDrive = (j) => {
  const parts = String(j.input || "").split("/");
  const seg = parts.find((x) => /^drive(_id)?=./.test(x));
  if (seg) return seg.slice(seg.indexOf("=") + 1);
  return parts[0] === "raw" && parts.length > 2 && parts[1] && !parts[1].includes("=") ? parts[1] : null;
};
// A run of these stages launched other runs: those go under it
const AGGREGATES = new Set(["alpasim-batch"]);
// silent: the text for a failed row without a reason (Batch gave none: it is no read failure)
function jobsTable(jobs, silent, o) {
  o = o || {};
  const groups = o.byDrive && jobs.some(jobDrive) ? (() => {
    const by = new Map();
    for (const j of jobs) { const d = jobDrive(j) || ""; by.set(d, [...(by.get(d) || []), j]); }
    const xs = [...by].map(([d, js]) => [d, [...js].reverse()]);
    return [...xs.filter(([d]) => d), ...xs.filter(([d]) => !d)];
  })() : null;
  if (groups) jobs = groups.flatMap(([, js]) => js);
  const tookText = (j) => between(j.started, j.stopped) || (stateOf(j.status) === "running" ? soFar(j.started || j.created) : "");
  // Automatic jobs all have the same name: what each read goes under it
  const name = (j) => [idLink(`#/job/${enc(j.id)}`, j.name || j.id),
    j.run ? h("a", {href: runHref(j.run.bucket, j.run.dir, j.run.id), class: "btn small", "aria-label": `Open the run of ${j.name || j.id}`},
      "Open run") : null,
    j.input ? h("span", {class: "cell-sub mono"}, fitName(j.input)) : null];
  const silentFail = (j) => stateOf(j.status) === "failed";
  const why = (j) => (j.reason ? clampBox(cap(maskErr(j.reason)), {name: "the reason"})
    : silentFail(j) && silent ? h("span", {class: "result-text clamp-3 missing", title: silent, text: silent}) : null);
  const out = runTable(jobs, [runCol.status(), {t: "Job", cls: "job-col", cell: (j) => [name(j), why(j) ? h("span", {class: "cell-sub narrow-only"}, why(j)) : null]},
    {t: "Kind", cls: "narrow-hide", cell: (j) => j.kind || j.queue},
    runCol.when((j) => (j.started ? whenCell(j.started, j.stopped, tookText(j))
      : whenCell(j.created, j.stopped, "", "created, not started"))),
    // no Via: every row is a Batch job, and the job page links its console
    {t: "Reason", cls: "narrow-hide", rest: true, cell: (j) => h("td", {class: "result-cell"}, why(j) || dash())}], "Filter jobs");
  if (groups) byDriveRows(out[1], groups);
  return out;
}
// filesTable's group rows: the filter shows a drive with a matching job
function byDriveRows(wrap, groups, noun = "job") {
  const body = wrap.querySelector("tbody");
  const n = wrap.querySelectorAll("thead th").length;
  const rows = [...body.rows];
  let i = 0;
  for (const [d, js] of groups) {
    const first = rows[i];
    const nFailed = js.filter((j) => stateOf(j.status) === "failed").length;
    const g = h("tr", {class: "group-row job-drive"}, h("td", {colspan: n}, h("span", {class: "job-drive-head"},
      d ? monoLink(`#/drive/${enc(d)}`, d) : h("span", {text: `Other ${noun}s`}),
      groups.length > 1 ? h("span", {class: "folder-count", text: [plural(js.length, noun), nFailed ? `${nFailed} failed` : null]
        .filter(Boolean).join(" · ")}) : null)));
    g.dataset.folder = d || "-";
    g.dataset.open = "1";
    body.insertBefore(g, first);
    for (const tr of rows.slice(i, i + js.length)) { tr.classList.add("member-row"); tr.dataset.folder = d || "-"; }
    i += js.length;
  }
  wrap.classList.add("jobs-by-drive");
}

// Where a list names a run that another run read (AlpaGym · <run-id>)
const STAGE_WORD = {alpasim: "AlpaSim", alpagym: "AlpaGym", nurec: "NuRec", "nurec-render": "NuRec render", ncore: "NCore",
  "ncore-export": "NCore export", autolabel: "Auto-label", annotation: "Annotation", "autolabel-train": "Auto-label training",
  transfer: "Transfer", cosmos3: "Cosmos 3", curate: "Curate", caption: "Caption", "alpasim-batch": "Scenario library",
  "alpamayo-export": "Alpamayo export", "search-query": "Search query", search: "Clip index", "flywheel-mine": "Mine",
  // the Flywheel's steps as its step navigator names them (lib/flywheel.py INNER_STEPS, META_STEPS)
  "flywheel-review": "Review",
  "flywheel-generate": "Variants", "flywheel-gate": "Upgrade gate", "flywheel-candidate": "Candidate",
  // the other run folders by the names their run pages use (run.js STAGE_NAME, the benches' steps)
  "nurec-serve": "NuRec render service", "alpasim-env": "AlpaSim environment API", "rollout-judge": "Rollout judge",
  "cosmos3-auto": "Cosmos 3 (Nano Transfer-Auto)", "transfer-mv": "Cosmos (Transfer 2.5) multiview",
  "cosmos3-wsm": "World Scenario Map controls",
  alpamayo1: "Alpamayo (1)", alpamayo15: "Alpamayo (1.5)", alpamayo2edge: "Alpamayo (2 Edge)",
  alpamayo2edgesft: "Alpamayo (2 Edge) SFT", alpamayo2super: "Alpamayo (2 Super)", "flywheel-cycle": "Cycle",
  improve: "Improve loop", "search-eval": "Search evaluation"};
const stageWord = (st) => STAGE_WORD[st] || cap(String(st || "").replace(/-/g, " "));
// An identity key's label in the Input column: a few are named apart
const KEY_WORD = {start_s: "Start", duration_s: "Length", edge_llm_version: "Edge-LLM", instant_nurec: "InstantNuRec",
  export_precision: "Precision",
  ncore_camera: "Camera", mv_views: "Views", driver_plugin_dist: "Plugin", driver_plugin_sha256: "Plugin sha256",
  clip_id: "Clip", clips_prefix: "Clips", sequence_id: "Sequence", checkpoint_source: "Checkpoint from", scene_id: "Scene",
  scene_ids: "Scene", nurec_runs: "Scene"};
const keyWord = (k) => KEY_WORD[k] || cap(String(k).replace(/_/g, " "));
// The launch's RENDERER (results_nurec.py RENDERER_WORDS says what each makes)
const RENDERER_WORD = {nurec: "NuRec", recorded: "Recorded", omnidreams: "OmniDreams",
  "sim-auto": "Cosmos 3 (Nano Sim-Auto)"};
// Short forms of the run page's words (results_nurec.py TRAFFIC_WORDS and EGO_WORDS, stages.ALPAGYM_REWARDS)
const PARAM_WORD = {
  traffic: {replay: "Log replay", catk: "Reactive (CATK)", track_idm: "Track IDM"},
  ego: {closed: "Closed loop", logged: "Logged path"},
  mode: {auto: "Cosmos 3 (Nano Transfer-Auto)", wsm: "World Scenario Map", predict: "Predict", caption: "Caption", transfer: "Transfer"},
  reward: {distance_to_gt: "Distance to the logged path", metrics: "AlpaSim metrics", progress_safety: "Progress and safety"}};
// A built-in driver in words (stages.DRIVER_TYPES), short enough for the line under a run's title
const driverName = (v) => (/^vavam(_video_model)?$/.test(String(v)) ? "VaVAM"
  : String(v) === "a2e_robotics_1cam" ? "Alpamayo (2 Edge Robotics)"
  : String(v).replace(/^alpamayo(\d)(?:_(\d))?(_edge)?(_1cam)?(_cfg_guidance)?$/,
  (m, a, b, edge, one, cfg) => `Alpamayo (${a}${b ? `.${b}` : ""}${edge ? " Edge" : ""}${one ? ", front-wide" : ""}${cfg
    ? ", CFG guidance" : ""})`));
// NVIDIA's name, then the version and variant that the ID says, so the model stays exact. Callers keep the ID in the
// title
const NVIDIA_MODEL = [
  [/^Alpamayo-R1(?:-\d+B)?$/i, () => "Alpamayo (1)"],
  [/^Alpamayo-?(\d+(?:\.\d+)?)(?:-(Edge|Super)(?:-(Robotics))?)?(?:-\d+B)?$/i,
    (m) => `Alpamayo (${m[1]}${[m[2], m[3]].filter(Boolean).map((w) => ` ${cap(w.toLowerCase())}`).join("")})`],
  [/^Cosmos-(Transfer|Predict)(\d+(?:\.\d+)?)(?:-\d+B)?$/i, (m) => `Cosmos (${cap(m[1].toLowerCase())} ${m[2]})`],
  [/^Cosmos3-Nano(?:-([\w-]+))?$/i, (m) => `Cosmos 3 (Nano${m[1] ? ` ${m[1]}` : ""})`],
  [/^Cosmos-Reason(\d+)(-\d+B)?$/i, (m) => `Cosmos Reason (Reason${m[1]}${m[2] || ""})`],
  [/^Cosmos-Embed(\d+)(?:-[\w-]+)?$/i, (m) => `Cosmos Embed (Embed${m[1]})`]];
const nvidiaModel = (id) => {
  const name = (/^(?:nvidia\/)?([\w.-]+)$/i.exec(String(id || "")) || [])[1] || "";
  for (const [re, say] of NVIDIA_MODEL) {
    const m = re.exec(name);
    if (m) return say(m);
  }
  return null;
};
// Pages say these IDs as the camera tiles do (Front wide, Lidar top), the IDs in the title
const SENSOR_KEYS = new Set(["cameras", "lidar", "ncore_camera", "mv_views", "views"]);
// camName: two that would read the same keep their field of view
const sensorWords = (v) => { const xs = String(v).split(",").map((c) => c.trim()).filter(Boolean);
  return xs.map((c) => camName(c, xs)); };
// A value with its unit (seconds), and a sensor list as the camera words
const valWord = (k, v) => (/_s$/.test(k) && /^\d+(\.\d+)?$/.test(String(v)) ? `${v} s`
  : SENSOR_KEYS.has(k) ? sensorWords(v).join(", ")
  : k === "driver" ? driverName(v)
  : k === "renderer" && RENDERER_WORD[v] ? RENDERER_WORD[v]
  : Object.hasOwn(PARAM_WORD, k) && Object.hasOwn(PARAM_WORD[k], v) ? PARAM_WORD[k][v]
  : k === "export_precision" && /^(fp|bf|int)\d+$/i.test(String(v)) ? String(v).toUpperCase()
  : k === "checkpoint_source" && v === "hf" ? "Hugging Face" : v);
// A few parameters per stage that tell runs apart: the run view's Parameters shows them first
const IDENTITY = {alpasim: ["scene_ids", "driver", "traffic", "renderer", "ego", "topology", "driver_plugin_dist", "driver_plugin_sha256"],
  alpagym: ["experiment", "renderer", "steps", "reward"], nurec: ["cameras", "lidar", "epochs", "instant_nurec"],
  transfer: ["presets", "mv_views", "ncore_camera"], cosmos3: ["mode", "presets", "views", "clip_id",
    "clips_prefix"],
  "alpamayo-export": ["export_precision", "checkpoint_source", "edge_llm_version"], curate: ["captioning_algorithm",
    "embedding_algorithm", "splitting_algorithm"], ncore: ["drive", "sequence_id", "start_s", "duration_s"]};
// A NuRec harvest only (harvest_only 1) trains nothing, so its training keys say nothing of it
const NUREC_TRAINING = new Set(["epochs", "instant_nurec"]);
const identityKeys = (dir, p) => (IDENTITY[dir] || []).filter((k) => !(dir === "nurec" && p && p.harvest_only === "1"
  && NUREC_TRAINING.has(k)));
// Two NuRec runs with the same cameras and lidar can start from another point cloud (depth) and background (init)
const RECIPE = {nurec: ["depth", "init"]};
// As app_runs.py START_KEY_WORDS and START_WORDS
const START_KEY = {depth: "camera depth", init: "background"};
const START_WORD = {depth: {none: "off", supplied: "supplied"},
  init: {default: "recipe default", lidar_rig_trajectory: "lidar along the rig path", "instant-nurec": "InstantNuRec seed"}};
const startKey = (k) => START_KEY[k] || k;
const startWord = (k, v) => (START_WORD[k] && Object.hasOwn(START_WORD[k], v) ? START_WORD[k][v] : v);
// As results_nurec.py HARVEST_KIND. harvest_only 1: it harvests an earlier NuRec run's scene and trains nothing
const harvestSay = (dir, p) => (!p || typeof p !== "object" ? "" : dir === "nurec" && p.harvest === "1"
  ? (p.harvest_only === "1" ? "Harvest assets only" : "Reconstruct and harvest assets")
  : dir === "alpasim" && p.asset_swap ? (String(p.asset_swap).includes(",") ? "With harvested assets" : "With a harvested asset")
    : "");
// The sensor lists of a run are long and say little apart: they stay out of its name
const NAME_SKIP = new Set(["cameras", "lidar", "ncore_camera", "mv_views"]);
// What a run is of, by its run.json params
const SUBJECT_KEYS = {alpasim: ["scene_ids", "driver"], ncore: ["drive", "sequence_id"]};
// alpamayo1_5@alpagym:<run-id>: Alpamayo (1.5) from AlpaGym. The model's name stays on one line
const driverSay = (v) => {
  const x = /^([^@]+)@([a-z][\w-]*):([^:]+)$/.exec(String(v)), m = x && ULID.test(x[3]) ? x : null;
  const say = (x) => String(valWord("driver", x)).replace(/ /g, "\u00a0");
  return m ? `${say(m[1])} ${m[2] === "alpagym" ? "from AlpaGym" : stageWord(m[2]).toLowerCase()}` : say(v);
};
const driveOfUri = (u) => (/(?:^|\/)drive_id=([^/]+)/.exec(String(u || "")) || [])[1] || "";
// nameOfRun is the one source of a run's name on its run page and in Runs, so the two say the same words: its subject,
// then the IDENTITY keys, 2 parts in all. A text over 32 characters keeps its first 21, which tell scenes apart. A
// drive or a library differs at its end, so its middle goes. head: the run page's line (run.js runSubject)
const PART_ROLE = {scene_ids: "scene", nurec_runs: "scene", driver: "model", renderer: "renderer", drive: "drive"};
const HEAD_KEYS = {alpagym: ["nurec_runs", "scene_ids"]};
// On one line, else as recorded
const modelSay = (v) => {
  const say = nvidiaModel(v);
  return say ? say.replace(/ /g, "\u00a0") : String(v);
};
function nameOfRun(o) {
  const p = o.params && typeof o.params === "object" && !Array.isArray(o.params) ? o.params : {};
  const set = (k) => p[k] !== undefined && p[k] !== null && p[k] !== "" && p[k] !== "default";
  // a renderer keeps its whole name, and a driver 48 characters, so that what its weights are stays
  const of = (full, more = {}, tail = false) => ({text: full.length <= (more.k === "driver" ? 48 : 32) || more.k === "renderer" ? full
    : tail ? `${full.slice(0, 16)}…${full.slice(-15)}` : `${full.slice(0, 21)}…`, full, ...more});
  const many = (k) => (k === "scene_ids" || k === "nurec_runs" ? "scenes" : keyWord(k).toLowerCase());
  // o.gym: the runner records the driver config alone, so the name says "from AlpaGym"
  const tuned = o.dir === "alpasim" && set("a2e_checkpoint") ? " fine-tuned" : "";
  const drv = (raw) => `${driverSay(raw)}${o.gym && !raw.includes("@") ? " from AlpaGym" : tuned}`;
  const part = (k) => {
    const xs = (Array.isArray(p[k]) ? p[k] : String(p[k]).split(",")).map((x) => String(x).trim()).filter(Boolean);
    const raw = xs.join(", "), t = mask(k === "driver" ? drv(raw) : valWord(k, raw));
    return of(xs.length > 1 ? `${xs.length}\u00a0${many(k)}` : k === "driver" ? t : `${keyWord(k)}\u00a0${t}`,
      {k, many: xs.length > 1, value: t, label: keyWord(k), ...(PART_ROLE[k] ? {role: PART_ROLE[k]} : {}),
        ...(k === "drive" ? {drive: String(p[k])} : {})}, k === "drive");
  };
  const res = o.result || {};
  const lib = o.dir === "alpasim-batch" && res.subject ? [of(mask(res.subject), {role: "library", value: mask(res.subject)}, true)] : [];
  const model = res.driver ? mask(driverSay(res.driver)) : "";
  const subject = o.dir === "alpasim-batch" ? [...lib, ...(model ? [of(model, {role: "model", value: model})] : [])]
    // a scenario preview: its scenario's name (line_scenario's subject)
    : o.dir === "scenario" && res.subject ? [of(mask(res.subject), {role: "scenario", value: mask(res.subject)})]
    : o.dir === "nurec" && o.drive ? [of(`Drive\u00a0${mask(o.drive)}`, {drive: o.drive, role: "drive", value: mask(o.drive)}, true)]
      : (SUBJECT_KEYS[o.dir] || []).filter(set).map(part);
  const rest = identityKeys(o.dir, p).filter((k) => k !== "mode" && !NAME_SKIP.has(k) && set(k) && !subject.some((x) => x.k === k))
    .map(part);
  const parts = [...subject, ...rest].slice(0, 2);
  const said = o.dir === "scenario" ? res.model : o.model ? `${modelSay(o.model)}${o.trained ? " from AlpaGym" : ""}` : "";
  const mdl = said && !subject.some((x) => x.role === "model")
    ? [of(mask(said), {role: "model", value: mask(said), ...(o.model && modelSay(o.model) !== o.model ? {title: mask(o.model)} : {})})] : [];
  const head = [...subject, ...(HEAD_KEYS[o.dir] || []).filter(set).map(part), ...mdl, ...rest.filter((x) => x.role === "renderer"),
    ...rest.filter((x) => !x.role).slice(0, Math.max(0, 2 - subject.length))];
  return {parts, subject: parts.filter((x) => subject.includes(x)), head};
}

// A long list: the cap counts top-level rows only. The open state is kept per key, so a running run's redraw does not
// close it
const FILE_ROWS = 15;
const FILES_OPEN = new Set();
// total: the head's count when the rows are only its newest
function capRows(el, n, key, noun, max = FILE_ROWS, keep, total) {
  const body = el.querySelector("tbody");
  // Drive groups (byDriveRows) stay open, so their rows count, not the drive rows
  const byDrive = !!body.querySelector("tr.group-row.job-drive");
  const rows = [...body.querySelectorAll(byDrive ? "tr:not(.no-match):not(.group-row)" : "tr:not(.no-match):not(.member-row)")];
  if (rows.length <= max) return null;
  // A run that will not start takes no place of the first rows
  let first = 0;
  for (const tr of rows) {
    if (first < max && !tr.classList.contains("dead-row")) first += 1;
    else if (!(keep && keep(tr))) tr.classList.add("more-row");
  }
  // a drive row whose rows are all past the cap folds with them
  if (byDrive) for (const g of body.querySelectorAll("tr.group-row.job-drive")) {
    const mine = rows.filter((tr) => tr.dataset.folder === g.dataset.folder);
    if (mine.length && mine.every((tr) => tr.classList.contains("more-row"))) g.classList.add("more-row");
  }
  // Show all does not open closed folders (filesTable)
  const all = rows.length !== n ? `Show all ${rows.length} ${noun} and folders`
    : total > n ? `Show the newest ${n} ${noun}` : `Show all ${n} ${noun}`;
  const btn = h("button", {type: "button", class: "quiet", "aria-expanded": "false"});
  const set = (open) => {
    body.dataset.capped = open ? "0" : "1";
    if (open) FILES_OPEN.add(key); else FILES_OPEN.delete(key);
    showRows(body);
    btn.textContent = open ? "Show fewer" : all;
    btn.setAttribute("aria-expanded", String(open));
  };
  btn.addEventListener("click", () => { set(body.dataset.capped === "1"); fitIds(el); });
  set(FILES_OPEN.has(key));
  return h("div", {class: "cap-tools"}, btn);
}

const keyName = (key, prefix) => fitName(prefix && key.startsWith(prefix) ? key.slice(prefix.length) : key, key);
// Above FILE_ROWS files, a folder of 2 or more files becomes one row: a cut in S3 order would hide files by name order
function filesTable(b, files, strip, more) {
  for (const o of files) SIZES.set(`${b}|${o.key}`, o.size);
  const rel = (o) => (strip && o.key.startsWith(strip) ? o.key.slice(strip.length) : o.key);
  const folderOf = (o) => { const r = rel(o), i = r.indexOf("/"); return i > 0 ? r.slice(0, i + 1) : ""; };
  const members = new Map();
  if (files.length > FILE_ROWS) for (const o of files) if (folderOf(o)) members.set(folderOf(o), [...(members.get(folderOf(o)) || []), o]);
  for (const [f, xs] of members) if (xs.length < 2) members.delete(f);
  const fileRow = (o) => [keyName(o.key, strip), size(o.size), timeEl(o.modified),
    h("span", {class: "row-acts"}, viewButton(b, o.key, o.kind, {size: o.size}), more ? more(o) : null)];
  const toggles = new Map();
  const groupRow = (f, xs) => {
    const key = `${b}|${strip}|${f}`;
    const n = xs.length;
    const newest = xs.map((o) => o.modified).filter(Boolean).sort().pop();
    const btn = h("button", {type: "button", class: "small"});
    toggles.set(f, [btn, key, n]);
    return [h("span", {class: "folder-name"}, keyName(strip + f, strip), h("span", {class: "folder-count", text: plural(n, "file")})),
      size(xs.reduce((s, o) => s + (o.size || 0), 0)), newest ? timeEl(newest) : dash(),
      h("span", {class: "row-acts"}, btn, h("a", {href: `#/browse/${enc(b)}/${enc(strip + f)}`, class: "btn small",
        "aria-label": `Browse ${f}`}, "Browse"))];
  };
  const rows = [], marks = [];
  for (const o of files) {
    const f = folderOf(o);
    if (!members.has(f)) { rows.push(fileRow(o)); marks.push(null); continue; }
    if (toggles.has(f)) continue;   // the folder row already placed its files below it
    rows.push(groupRow(f, members.get(f))); marks.push(["group-row", f]);
    for (const x of members.get(f)) { rows.push(fileRow(x)); marks.push(["member-row", f]); }
  }
  const el = table([{t: "Object", grow: true}, {t: "Size", num: true}, {t: "Modified", cls: "files-when"}, {t: "", act: true}], rows);
  el.classList.add("files-table");
  const body = el.querySelector("tbody");
  [...body.rows].forEach((tr, i) => { if (marks[i]) { tr.classList.add(marks[i][0]); tr.dataset.folder = marks[i][1]; } });
  for (const tr of body.querySelectorAll("tr.group-row")) {
    const [btn, key, n] = toggles.get(tr.dataset.folder);
    const set = (open) => {
      tr.dataset.open = open ? "1" : "0";
      btn.textContent = `${open ? "Hide" : "Show"} ${n}`;
      btn.setAttribute("aria-label", `${open ? "Hide" : "Show"} ${n} files in ${tr.dataset.folder}`);
      btn.setAttribute("aria-expanded", String(open));
    };
    set(FILES_OPEN.has(key));
    btn.addEventListener("click", () => {
      const open = tr.dataset.open !== "1";
      if (open) FILES_OPEN.add(key); else FILES_OPEN.delete(key);
      set(open);
      showRows(body);
      fitIds(el);   // hidden rows were measured at width 0
    });
  }
  showRows(body);
  return filterable(el, files.length, "Filter files");
}

// Two columns only with both sides, a plate of 840 px or more (app.css) and no o.stack
const resultsGrid = (left, right, o) => (left || right
  ? h("div", {class: `duo${left && right && !(o && o.stack) ? " two" : ""}`}, left, right) : null);
const resultFigure = (b, f) => h("figure", {class: "result-figure"},
  h("img", {src: `/api/object?b=${enc(b)}&key=${enc(f.key)}`, alt: mask(f.label), loading: "lazy"}),
  h("figcaption", {}, h("span", {text: mask(f.label)}), viewButton(b, f.key, "image", {aria: `View ${f.label} larger`, cls: "small quiet"})));
const figureGrid = (b, figures) => ((figures || []).length
  ? h("div", {class: "result-figures"}, figures.map((f) => resultFigure(b, f))) : null);
// Read-only mode shows the launch link too: the launch view builds the command to copy
function launchStageOf(s) {
  if (!CONFIG.launch) return null;
  const st = CONFIG.launch.stages;
  const dirs = s.dirs.filter(([b]) => b === "gpu").map(([, d]) => d);
  return Object.keys(st).find((k) => dirs.includes(st[k].runs_dir) && k === st[k].runs_dir)
    || Object.keys(st).find((k) => dirs.includes(st[k].runs_dir)) || null;
}

// Commands only: the MLflow UI's URL works once and the terminal prints it. This does not call MLflow
function trackingGroup(t, res, d) {
  res = res || {};
  const sw = res.switch || "unknown";
  // The word says what is logged (the switch name alone does not say what is on)
  const [kind, word] = sw === "on" ? ["ok", "Metrics tracked"] : sw === "off" ? ["idle", "Parameters only"] : ["unknown", "Switch unknown"];
  const metrics = !d ? "the metrics"
    : {alpagym: "AlpaGym's metrics", alpasim: "AlpaSim's metrics", alpamayo2edge: "the bench's means and AlpaJudge scores"}[d]
      || "the metrics";
  const adds = sw === "off" ? ["the parameters and identity only."] : [`the parameters, identity and ${metrics}.`];
  const say = sw === "unknown" ? ["Could not read the owner's switch ", h("code", {class: "nowrap", text: "[tools.tracking] results"}), " (tracking/results): ",
    h("code", {class: "nowrap", text: cli("track log")}), " then leaves the results out."]
    : ["The owner's switch ", h("code", {class: "nowrap", text: "[tools.tracking] results"}), ` is ${sw}: `, h("code", {class: "nowrap", text: cli("track log")}),
      d ? " adds " : " adds every AlpaSim, AlpaGym and Alpamayo (2 Edge) open-loop run with ", ...adds];
  return dgroup("Experiment tracking", {closed: true, summary: status(kind, word),
    info: `${cli("track log")} adds ${d ? "this run" : "every AlpaSim, AlpaGym and Alpamayo (2 Edge) open-loop run"} to the ` +
    "PhysicalAiAutoTracking MLflow App (experiment pai-auto/<stage>, run name and tag pai.run_id = the run ID). " +
    `Results go in only when the owner's switch [tools.tracking] results is on; it is off by default. ${cli("track ui")} prints ` +
    "a single-use sign-in URL in the terminal."},
  h("p", {class: "track-what"}, say),
  res.skip ? note("warn", `${cli("track log")} skips this run.json: ${maskErr(res.skip)}.`) : null);
}

const FOCUSABLE = "a[href], button, input, select, textarea, summary, [tabindex]";
const focusKey = (el) => [el.tagName, el.getAttribute("href") || "", el.id || "", el.getAttribute("aria-label") || "",
  el.dataset.key || "",
  (/^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName) ? el.placeholder || "" : el.textContent || "").trim().slice(0, 80)].join("|");
// A scroll can stop a fraction short, but a box that scrolls must not read as at its end before it moves
const atEnd = (w, slack) => w.classList.toggle("at-end", w.scrollLeft + w.clientWidth >= w.scrollWidth - Math.min(2, slack));
// Reads and writes are batched: a measure per box would lay out the page once per row
const CUT_MIN = 12;
// A path keeps as many whole trailing segments as fit: the head is usually the same on every row. A ULID run ID keeps
// its tail: its head is its time, which the runs of one day share

const ULID = /^[0-7][0-9a-hjkmnp-tv-z]{25}$/;   // RUN_ID_RE of stacks/layout.py
const PIPELINE_ID = /^([a-z][a-z-]*-)[0-7][0-9a-hjkmnp-tv-z]{25}$/;   // <pipeline>-<pipeline ID>
function cutPath(full, n) {
  // Never cut at a trailing "/"
  const slashes = [...full.matchAll(/\//g)].map((x) => x.index).filter((i) => i < full.length - 1);
  const scheme = /^[a-z][\w+.-]*:\/\/[^/]*\//i.exec(full);
  const lead = scheme ? scheme[0].length : slashes[0] + 1;
  // The short head: s3:// plus 1, a kind (video:, sequence/), else 4 characters
  const kind = /^[\w-]{1,8}[:/]/.exec(full);
  const min = Math.min(scheme ? scheme[0].indexOf("//") + 3 : kind ? kind[0].length : 4, Math.floor((n - 1) / 2));
  // The first "/" that leaves min for the head gives the longest tail. A cut inside a file name hides which file it is
  const end = slashes[slashes.length - 1];
  const fits = end !== undefined && end >= lead - 1 && n - 1 - (full.length - end) >= (scheme ? min : 1);
  const at = slashes.find((i) => i >= lead - 1 && n - 1 - (full.length - i) >= min) ?? (fits ? end : undefined);
  if (at === undefined) {
    // run_id=<id>/ keeps its key whole and the tail of its value, which tells runs apart
    const last = /\/([a-z_]+=)([^/]+\/?)$/.exec(full);
    const keep = last ? n - min - 3 - last[1].length : 0;
    if (last && keep >= 6 && keep < last[2].length) return `${full.slice(0, min)}…/${last[1]}…${last[2].slice(last[2].length - keep)}`;
    return `${full.slice(0, min)}…${full.slice(full.length - (n - 1 - min))}`;
  }
  const tail = full.slice(at), room = n - 1 - tail.length;
  // Never cut inside s3://
  const head = slashes.filter((i) => i < at && i + 1 <= room && (!scheme || i + 1 >= lead)).pop();
  const whole = head !== undefined && head + 1 >= min && room - head - 1 < room / 2;
  return `${full.slice(0, whole ? head + 1 : room)}…${tail}`;
}
function cutText(full, chars) {
  const n = Math.max(CUT_MIN, chars);
  if (n >= full.length) return full;
  if (ULID.test(full)) return `…${full.slice(full.length - (n - 1))}`;
  const p = PIPELINE_ID.exec(full);
  if (p && n - 1 - p[1].length >= 6) return `${p[1]}…${full.slice(full.length - (n - 1 - p[1].length))}`;
  if (full.includes("/")) return cutPath(full, n);
  const head = Math.ceil((n - 1) / 2);
  return `${full.slice(0, head)}…${full.slice(full.length - (n - 1 - head))}`;
}
function setFit(f, text) {
  const t = f.firstElementChild, target = t.querySelector(".id") || t;
  if (target.textContent !== text) target.textContent = text;
  const cut = text !== f.dataset.full;
  f.classList.toggle("cut", cut);
  f.lastElementChild.hidden = !f.dataset.copy && (!cut || t.tagName === "A");
  // A screen reader reads the full text as the link's name. data-say: a name in words, also while whole
  // (run.js refName)
  if (t.tagName === "A") {
    if (cut || f.dataset.say) t.setAttribute("aria-label", f.dataset.say || f.dataset.full);
    else t.removeAttribute("aria-label");
  }
}
// Monospace character width
const charW = (f) => { const t = f.firstElementChild; return t.scrollWidth / Math.max(1, (t.querySelector(".id") || t).textContent.length); };
// Column widths of a table.fill, from its natural (cols-natural) and shortest (cols-least) layouts. The flex columns
// (grow, and prose: wrap, soft, Input) take the room that the others leave. When the natural widths do not fit,
// planCols gives in this order:
// 1. The flex columns wrap, each above its floor: a quarter of the room for one prose column, 8rem for other prose
//    (12rem for a short text), or its KEEP_SEL line.
// 2. The sub lines of the other columns wrap, and a column whose few longest IDs are much longer than the rest cuts
//    them.
// 3. The names in the flex columns wrap.
// 4. Headings and short values wrap between words (cols-tight), then the run IDs under a Runs row's subject are cut,
//    then the quarter goes down to 8rem.
// 5. IDs are cut in the middle, only by what the prose floors still need.
// All reads of a layout come before the next writes
const PROSE_COL = ".wrap, .soft, .input-col";
const PROSE_FLOOR = 128;   // 8rem
const SHORT_PROSE = 192;   // 12rem: prose this short stays whole until the other columns have given
const ID_FLOOR = 160;   // an ID cut to its shortest (CUT_MIN characters) with Copy
const COPY_W = 44;   // the Copy of a cut ID, with its gap
const SEP_W = 12;   // the "·" after a part of a Runs row's subject, which stays on its line
// They wrap before the value does
const SUB_SEL = ".cell-sub, .ag-sub, .item-note";
// Names in a flex column, whole while the table can hold them
const NAME_SEL = ".item-name, td > code:only-child:not(.ag-cmd), .cmd, .idbox[data-full]";
// Kept whole up to half the room: the widest raises the column's floor, so the Run IDs give their width first
const KEEP_SEL = "td.input-cell > .start-line";
let RANGE = null;   // made on first use (a module loads before the page has a document)
const OTHER = new WeakMap();   // an ID's neighbours on its line (a status lamp, "drive "), read in the natural layout
const GROW = new WeakMap();   // a fitted table's block → the heading of its grow column
const FIT_KEY = new WeakMap();   // a fitted table's block → its fitKey at its last fit
// A filter skips its refit while this equals its last fit's
const fitKey = (w) => {
  const t = w.querySelector(":scope > table.fill");
  const rows = t ? [...t.tBodies].flatMap((b) => [...b.rows]).map((tr) => (tr.hidden ? 0 : 1)).join("") : "";
  return `${w.clientWidth}|${w.classList.contains("show-dead")}|${rows}`;
};
// A block's box is as wide as its column, so only its text, icons and buttons count
function inkW(el, skip) {
  let l = Infinity, r = -Infinity;
  const add = (b) => { if (b.width > 0) { l = Math.min(l, b.left); r = Math.max(r, b.right); } };
  const walk = (n) => {
    for (const c of n.childNodes) {
      if (c.nodeType === 3) {
        if (c.data.trim()) { RANGE ||= document.createRange(); RANGE.selectNodeContents(c); add(RANGE.getBoundingClientRect()); }
      } else if (c.nodeType === 1 && !(skip && c.matches(skip))) {
        if (c.matches("svg, img, button, .btn, input, select")) add(c.getBoundingClientRect());
        else walk(c);
      }
    }
  };
  walk(el);
  return r > l ? Math.ceil(r - l) : 0;
}
function inkLines(el, skip) {
  const ls = [];
  const add = (b) => {
    if (!(b.width > 0)) return;
    const m = (b.top + b.bottom) / 2, l = ls.find((x) => m > x.top && m < x.bottom);
    if (!l) ls.push({top: b.top, bottom: b.bottom, left: b.left, right: b.right});
    else { l.left = Math.min(l.left, b.left); l.right = Math.max(l.right, b.right); }
  };
  const walk = (n) => {
    for (const c of n.childNodes) {
      if (c.nodeType === 3) {
        if (!c.data.trim()) continue;
        RANGE ||= document.createRange();
        RANGE.selectNodeContents(c);
        for (const b of RANGE.getClientRects()) add(b);
      } else if (c.nodeType === 1 && !(skip && c.matches(skip))) {
        if (c.matches("svg, img, button, .btn, input, select")) add(c.getBoundingClientRect());
        else walk(c);
      }
    }
  };
  walk(el);
  return ls.map((x) => Math.ceil(x.right - x.left));
}
// A command to copy: its text and the box around it (Copy)
const nameW = (e) => {
  const c = e.matches(".cmd") && e.querySelector("code");
  return c ? inkW(c) + Math.ceil(e.getBoundingClientRect().width - c.getBoundingClientRect().width) : inkW(e);
};
// The natural layout's reads per column. ids: [box, width, its neighbours' width, idCopy]. lines: per row, each cell's
// line widths and whether it is clamped
function cellReads(t, n) {
  const rows = [...t.tBodies].flatMap((b) => [...b.rows]).filter((tr) => tr.cells.length === n && tr.offsetHeight > 0);
  const pad = new Array(n).fill(0), name = new Array(n).fill(0), sub = new Array(n).fill(false);
  const kept = new Array(n).fill(0), part = new Array(n).fill(0);
  const val = [...Array(n)].map(() => []), ids = [...Array(n)].map(() => []), lines = [];
  for (const [i, td] of rows.length ? [...rows[0].cells].entries() : []) {
    const cs = getComputedStyle(td);
    pad[i] = parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight);
  }
  for (const tr of rows) {
    const cells = new Array(n).fill(null);
    lines.push(cells);
    for (const [i, td] of [...tr.cells].entries()) {
      if (!td.offsetWidth) continue;
      cells[i] = {ls: inkLines(td, ".clamp-tools"), clamp: !!td.querySelector(".clamp")};
      if (!sub[i] && td.querySelector(SUB_SEL)) sub[i] = true;
      for (const e of td.querySelectorAll(NAME_SEL)) name[i] = Math.max(name[i], nameW(e));
      for (const e of td.querySelectorAll(KEEP_SEL)) kept[i] = Math.max(kept[i], inkW(e));
      for (const e of td.querySelectorAll(".run-name > .run-part")) part[i] = Math.max(part[i], inkW(e) + SEP_W);
      // An ID on a line under the value counts too, so it is cut with the IDs. A cell of — has no value
      let v = inkW(td, SUB_SEL);
      for (const f of td.querySelectorAll(".idbox[data-full]")) {
        if (!f.offsetWidth) continue;
        // In prose the text after an ID wraps, so the ID has no neighbours that it must keep
        const line = f.parentElement, w = inkW(f);
        const other = td.matches(PROSE_COL) ? 0 : Math.max(0, inkW(line, line === td ? SUB_SEL : null) - w);
        ids[i].push([f, w, other, !!f.dataset.copy]);
        v = Math.max(v, w + other);
      }
      if (!(td.children.length === 1 && td.firstElementChild.matches(".missing"))) val[i].push(v);
    }
  }
  return {pad, name: name.map((x, i) => (x ? x + pad[i] : 0)), sub, val, ids, rows: rows.length, lines,
    keep: kept.map((x, i) => (x ? x + pad[i] : 0)), part: part.map((x, i) => (x ? x + pad[i] : 0))};
}
const WRAP = 0.85;   // a wrapped line holds about this part of its width
const CLAMP_LINES = 3;   // clampBox: a text of one line more shows whole
// w and c in px
const linesIn = (w, c) => (w <= c ? 1 : Math.ceil(w / Math.max(1, c * WRAP)));
const widthFor = (w, k) => (k <= 1 ? w : Math.ceil(w / (k * WRAP)));
// A clamped text counts its 3 lines, the Show all line and one more: whole text is worth a line
function rowsHeight(rows, ws, pad) {
  let all = 0;
  for (const {cells, base} of rows) {
    let tall = base;
    for (const [i, x] of ws) {
      const c = cells[i];
      if (!c) continue;
      let n = 0;
      for (const lw of c.ls) n += linesIn(lw, x - pad[i]);
      tall = Math.max(tall, c.clamp && n > CLAMP_LINES + 1 ? CLAMP_LINES + 2 : n);
    }
    all += tall;
  }
  return all;
}
// A share by natural widths alone gives two long columns equal parts, whatever their rows hold. Each move is to a width
// where a line takes a line less, the best gain per px first
function rebalance(w, floor, nat, r) {
  const cols = [...w.keys()], flex = new Set(cols);
  const rows = r.lines.map((cells) => ({cells,
    base: Math.max(1, ...cells.map((c, i) => (c && !flex.has(i) ? c.ls.length : 1)))}));
  let height = rowsHeight(rows, w, r.pad);
  for (let step = 0; step < 32; step++) {
    let best = null;
    for (const j of cols) {
      const at = w.get(j), xs = new Set();
      for (const {cells} of rows) {
        for (const lw of cells[j] ? cells[j].ls : []) {
          const k = linesIn(lw, at - r.pad[j]);
          if (k > 1) xs.add(Math.min(nat[j], widthFor(lw, k - 1) + r.pad[j]));
        }
      }
      for (const x of [...xs].filter((v) => v > at).sort((a, b) => a - b).slice(0, 12)) {
        const d = x - at;
        for (const i of cols) {
          if (i === j || w.get(i) - d < floor[i]) continue;
          const t = new Map(w).set(j, x).set(i, w.get(i) - d), g = height - rowsHeight(rows, t, r.pad);
          if (g >= 0.5 && (!best || g / d > best.g / best.d)) best = {g, d, t};
        }
      }
    }
    if (!best) break;
    for (const [i, v] of best.t) w.set(i, v);
    height -= best.g;
  }
}
// Each column counts at most an equal part of the room: one very long command does not take it all
function shareCols(idx, nat, floor, left, r) {
  const w = new Map();
  let rest = idx.filter((i) => nat[i] > 0);
  const cap = left / Math.max(1, rest.length), wt = (i) => Math.max(1, Math.min(nat[i], cap));
  while (rest.length) {
    const sum = rest.reduce((a, i) => a + wt(i), 0), at = (i) => (wt(i) * left) / sum;
    const low = rest.filter((i) => at(i) < floor[i]);
    const fix = low.length ? low.map((i) => [i, floor[i]]) : rest.filter((i) => at(i) > nat[i]).map((i) => [i, nat[i]]);
    if (!fix.length) { for (const i of rest) w.set(i, Math.floor(at(i))); break; }
    for (const [i, v] of fix) { w.set(i, v); left -= v; }
    rest = rest.filter((i) => !w.has(i));
  }
  if (w.size > 1 && r.lines.length) rebalance(w, floor, nat, r);
  return w;
}
// The steps above, for one table
function planCols({ths, room, nat, least, r, tl}) {
  const sum = (xs) => xs.reduce((a, v) => a + v, 0);
  const all = ths.map((_, i) => i), shown = (i) => nat[i] > 0;
  // A hidden grow column (Outcome on a narrow plate) passes to the last prose column, else the last name column
  let g = ths.findIndex((th, i) => shown(i) && th.classList.contains("grow"));
  if (g < 0) g = ths.findLastIndex((th, i) => shown(i) && th.matches(PROSE_COL));
  if (g < 0) g = ths.findLastIndex((th, i) => shown(i) && !th.matches(".num, .act, .shrink"));
  if (g < 0) return null;
  const flex = (i) => shown(i) && (i === g || ths[i].matches(PROSE_COL));
  const fx = all.filter(flex), nf = all.filter((i) => shown(i) && !flex(i)), hasId = (i) => r.ids[i].length > 0;
  // q: the prose column that holds a quarter of the room. A column is rich when half its rows wrap at 8rem. A short
  // grow column (When) has no floor of its own
  const wide = (i) => r.val[i].filter((v) => v + r.pad[i] > PROSE_FLOOR).length, rich = (i) => wide(i) * 2 >= r.rows;
  const prose = (i) => ths[i].matches(PROSE_COL) && !ths[i].matches(".shrink");
  let q = prose(g) ? g : -1;
  if (q >= 0 && !rich(q)) q = fx.filter((i) => prose(i) && rich(i)).sort((a, b) => wide(b) - wide(a))[0] ?? q;
  const own = (i) => Math.max(PROSE_FLOOR, Math.min(Math.floor(room / 2), r.keep[i]));
  const base = (i) => (i === q ? Math.max(Math.floor(room / 4), own(i)) : own(i));
  const w = nat.slice();
  const plan = (floor, tight = false) => {
    const s = shareCols(fx, nat, floor, room - sum(nf.map((i) => w[i])), r);
    for (const [i, v] of s) w[i] = v;
    return {g, w, floor, flex, tight};
  };
  // Each column gives in proportion to what it can give
  const give = (cols, at, to) => sum(cols.map((i) => Math.max(0, at[i] - to[i])));
  const release = (cols, at, to, need) => {
    const can = give(cols, at, to), by = Math.max(0, Math.min(need, can));
    let rest = by;
    for (const i of cols) {
      const d = Math.min(rest, Math.ceil((Math.max(0, at[i] - to[i]) * by) / (can || 1)));
      w[i] = at[i] - d;
      rest -= d;
    }
  };
  // 1. The other columns at their natural widths
  const want = nat.map((v, i) => Math.min(v, Math.max(i === g || v > SHORT_PROSE ? base(i) : v,
    Math.min(r.name[i], Math.floor(room / 2)))));
  const need = sum(fx.map((i) => want[i])) - (room - sum(nf.map((i) => nat[i])));
  if (need <= 0) return plan(want);
  // 2. The others give
  const low = nat.map((v, i) => {
    if (!nf.includes(i)) return v;
    const vals = [...r.val[i]].sort((a, b) => b - a), k = Math.floor(vals.length / 4);
    if (hasId(i) && k > 0 && vals[0] - vals[k] > 48) return Math.min(v, Math.max(vals[k] + r.pad[i] + 4, ID_FLOOR));
    return r.sub[i] ? Math.min(v, Math.max((vals[0] || 0) + r.pad[i] + 4, hasId(i) ? 0 : least[i])) : v;
  });
  if (give(nf, nat, low) >= need) { release(nf, nat, low, need); return plan(want); }
  for (const i of nf) w[i] = low[i];
  // 3. Names wrap
  const fl = nat.map((v, i) => Math.min(v, Math.max(base(i), least[i])));
  const need3 = sum(fx.map((i) => fl[i])) - (room - sum(nf.map((i) => low[i])));
  if (need3 <= 0) return plan(fl);
  // 4. cols-tight. Its shortest widths (tl) are read only for a table that gets here
  if (!tl) return {remeasure: true};
  const left4 = room - sum(nf.map((i) => low[i]));
  const fl4 = nat.map((v, i) => Math.min(v, Math.max(base(i), tl[i])));
  const need4 = sum(fx.map((i) => fl4[i])) - left4;
  if (give(nf, low, tl) >= need4) { release(nf, low, tl, need4); return plan(fl4, true); }
  // An idCopy ID is its row's second line: it goes down to ID_FLOOR before the quarter does. An ID that is its row's
  // link stays whole until 5
  const cut4 = tl.map((v, i) => (nf.includes(i) && r.ids[i].some((x) => x[3]) ? Math.min(v, Math.max(ID_FLOOR,
    (r.part || [])[i] || 0, ...r.ids[i].filter((x) => !x[3]).map(([, x, o]) => x + o + r.pad[i]))) : v));
  const cuts = cut4.some((v, i) => v < tl[i]), most = give(nf, low, cut4);
  const under = (need) => {
    let rest = need - give(nf, low, tl);
    for (const i of nf) w[i] = tl[i];
    for (const i of nf.filter((j) => cut4[j] < tl[j]).reverse()) {
      const d = Math.max(0, Math.min(rest, tl[i] - cut4[i]));
      w[i] -= d;
      rest -= d;
    }
  };
  if (cuts && most >= need4) { under(need4); return plan(fl4, true); }
  // The quarter goes down to 8rem before an ID is cut
  const flg = fl4.map((v, i) => (i === q ? Math.min(nat[i], Math.max(own(i), tl[i])) : v));
  const needg = sum(fx.map((i) => flg[i])) - left4;
  if (cuts && most >= needg) { under(most); return plan(flg, needg > 0); }
  if (give(nf, low, tl) >= needg) { release(nf, low, tl, needg); return plan(flg, needg > 0); }
  // 5. The IDs in prose first, then the columns of IDs from the right: a table's first columns name its rows
  for (const i of nf) w[i] = Math.min(low[i], tl[i]);
  const fl5 = flg.map((v, i) => (i === q && rich(i) ? fl4[i] : v));
  let need5 = sum(fx.map((i) => fl5[i])) - (room - sum(nf.map((i) => w[i])));
  for (const i of fx.filter(hasId)) {
    const d = Math.max(0, Math.min(need5, fl5[i] - Math.min(nat[i], Math.max(ID_FLOOR, own(i)))));
    fl5[i] -= d;
    need5 -= d;
  }
  for (const i of nf.filter((j) => hasId(j) && w[j] > ID_FLOOR).reverse()) {
    if (need5 <= 0) break;
    const d = Math.min(need5, w[i] - ID_FLOOR);
    w[i] -= d;
    need5 -= d;
  }
  return plan(fl5, true);
}
// A closed disclosure's content is not at the widths it has when it opens: it is fitted then
function shut(el) {
  const d = el.parentElement && el.parentElement.closest("details:not([open])");
  if (!d) return false;
  const s = el.closest("summary");
  return !(s && s.parentElement === d) || shut(d);
}
if (typeof document !== "undefined") {
  document.addEventListener("toggle", (e) => {
    const d = e.target;
    if (d instanceof HTMLDetailsElement && d.open && d.isConnected) {
      requestAnimationFrame(() => { fitIds(d); for (const w of d.querySelectorAll(".table-wrap")) markScroll(w); });
    }
  }, true);
}
function fitCols(root) {
  const ts = [...(root.matches(".table-wrap") ? [root] : []), ...root.querySelectorAll(".table-wrap")]
    .map((w) => [w, w.querySelector(":scope > table.fill")])
    .filter(([w, t]) => t && t.tHead && t.tHead.rows.length && w.offsetWidth && !shut(w));
  const widths = (ths) => ths.map((th) => Math.ceil(th.getBoundingClientRect().width));
  for (const [, t] of ts) {
    for (const th of t.tHead.rows[0].cells) { th.style.width = ""; th.style.minWidth = ""; }
    t.classList.remove("cols-tight");
    t.classList.add("cols-natural");
  }
  const seen = ts.map(([w, t]) => {
    w.dataset.fitW = String(w.clientWidth);
    FIT_KEY.set(w, fitKey(w));
    const cs = getComputedStyle(w);
    const ths = [...t.tHead.rows[0].cells];
    return {t, ths, room: w.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight), nat: widths(ths),
      r: cellReads(t, ths.length)};
  });
  for (const {t} of seen) t.classList.replace("cols-natural", "cols-least");
  for (const x of seen) x.least = widths(x.ths);
  // A cols-tight table is measured once more at its shortest
  const remeasure = seen.filter((x) => (planCols(x) || {}).remeasure);
  for (const {t} of remeasure) t.classList.add("cols-tight");
  for (const x of remeasure) x.tl = widths(x.ths);
  for (const x of seen) {
    x.t.classList.remove("cols-least");
    const p = planCols(x);
    if (!p) continue;
    x.t.classList.toggle("cols-tight", p.tight);
    x.ths.forEach((th, i) => {
      if (!(x.nat[i] > 0)) return;
      // The grow column's share is its minimum. A short one (When) that does not fit whole has none
      if (i === p.g) {
        th.style.minWidth = th.matches(".shrink") && p.w[i] < x.nat[i] ? "" : `${p.w[i]}px`;
        GROW.set(x.t.parentElement, th);
        return;
      }
      th.style.width = `${p.w[i]}px`;
      if (p.flex(i) && p.floor[i]) th.style.minWidth = `${p.floor[i]}px`;
    });
    // Cut here, so the layout keeps the widths. fitIds evens out what the estimate missed
    x.r.ids.forEach((list, i) => {
      for (const [f, fw, other] of list) {
        OTHER.set(f, other);
        const room = p.w[i] - x.r.pad[i] - other;
        // fw holds the Copy of an ID that always shows it (idCopy)
        const text = fw - (f.dataset.copy ? COPY_W : 0);
        if (fw > room + 1) setFit(f, cutText(f.dataset.full, Math.floor(((room - COPY_W) * f.dataset.full.length) / text)));
      }
    });
  }
}
// The fit waits for the next frame: a layout change inside the observer's callback would start it again
const FIT_RO = typeof ResizeObserver === "function" ? new ResizeObserver((es) => {
  const stale = (w) => w.isConnected && w.offsetWidth > 0 && String(w.clientWidth) !== w.dataset.fitW;
  const ws = es.map((e) => e.target).filter(stale);
  if (ws.length) {
    requestAnimationFrame(() => {
      for (const w of ws) {
        if (!stale(w)) continue;
        fitIds(w);
        w.dataset.fitW = String(w.clientWidth);
        if (w.matches(".table-wrap")) markScroll(w);
      }
    });
  }
}) : null;
function watchFit(w) {
  if (FIT_RO) FIT_RO.observe(w);
  return w;
}
function fitIds(root, settled) {
  // o.stack "over" is fitted with its columns first: fitCols writes the columns' widths
  const ifOver = settled ? [] : [...(root.matches(".table-wrap") ? [root] : []), ...root.querySelectorAll(".table-wrap")]
    .filter((w) => w.dataset.stack === "over" && !shut(w));
  for (const w of ifOver) w.classList.remove("stack");
  const all = [...root.querySelectorAll(".idbox[data-full]")].filter((f) => !shut(f));
  for (const f of all) setFit(f, f.dataset.full);
  fitCols(root);
  const over = all.filter((f) => f.offsetWidth > 0 && f.firstElementChild.scrollWidth > f.firstElementChild.clientWidth + 1)
    .map((f) => [f, charW(f)]);
  for (const [f] of over) f.lastElementChild.hidden = f.firstElementChild.tagName === "A";
  const room = over.map(([f, cw]) => [f, cw, f.firstElementChild.clientWidth]);
  for (const [f, cw, w] of room) setFit(f, cutText(f.dataset.full, Math.floor(w / cw)));
  const shown = (f) => (f.firstElementChild.querySelector(".id") || f.firstElementChild).textContent;
  for (const w of [...(root.matches(".table-wrap") ? [root] : []), ...root.querySelectorAll(".table-wrap")]) {
    if (shut(w)) continue;
    // A column that a fixed or minimum width holds (Run's 18rem) keeps its text: the next column is cut instead
    const held = new Set();
    // A grow column's floor that the others cannot leave gives way first, down to 8rem
    const gth = GROW.get(w), over0 = w.scrollWidth - w.clientWidth, gmin = gth ? parseFloat(gth.style.minWidth) : 0;
    if (over0 > 1 && gmin > PROSE_FLOOR) gth.style.minWidth = `${Math.max(PROSE_FLOOR, Math.floor(gmin - over0))}px`;
    for (let i = 0; i < 4; i++) {
      const excess = w.scrollWidth - w.clientWidth;
      if (excess <= 1) break;
      const cols = new Map();
      for (const f of w.querySelectorAll("td .idbox[data-full]")) {
        if (!f.offsetWidth) continue;
        const c = f.closest("td").cellIndex;
        if (!held.has(c)) cols.set(c, [...(cols.get(c) || []), f]);
      }
      // The IDs in prose (Input) are cut before the row's own IDs, then the widest
      const side = (fs) => (fs.some((f) => f.closest("td.input-cell, td.wrap, td.soft")) ? 1 : 0);
      const widest = [...cols.entries()].map(([c, fs]) => [c, fs, Math.max(...fs.map((f) => f.firstElementChild.offsetWidth))])
        .sort((a, b) => side(b[1]) - side(a[1]) || b[2] - a[2])[0];
      if (!widest) break;
      const [col, fs, maxW] = widest;
      // A column with no cut yet also needs room for Copy (a cut shows it; idCopy shows it always)
      const target = maxW - excess - (fs.some((f) => f.classList.contains("cut"))
        || fs.every((f) => f.firstElementChild.tagName === "A" || f.dataset.copy) ? 0 : 44);
      const cuts = fs.filter((f) => f.firstElementChild.offsetWidth > target).map((f) => [f, charW(f)]);
      if (!cuts.length || cuts.every(([f]) => shown(f).length <= CUT_MIN)) break;
      const was = cuts.map(([f]) => [f, shown(f)]);
      for (const [f, cw] of cuts) setFit(f, cutText(f.dataset.full, Math.floor(target / cw)));
      if (w.scrollWidth - w.clientWidth >= excess - 1) { for (const [f, t] of was) setFit(f, t); held.add(col); }
    }
    // Undo an over-cut: a later cut, a min-width or the estimate of fitCols can leave a cell wide. All reads, then the
    // writes
    if (w.scrollWidth - w.clientWidth > 1) continue;
    const grow = [...w.querySelectorAll("td .idbox.cut[data-full]")].filter((f) => f.offsetWidth).map((f) => {
      const box = f.closest("dd, td"), cs = getComputedStyle(box);
      // a stacked row's cell is a grid of label and value: only a Copy beside the ID is a neighbour
      const gc = cs.display === "grid" ? cs.gridTemplateColumns.split(" ") : [];
      const label = gc.length > 1 ? parseFloat(gc[0]) + (parseFloat(cs.columnGap) || 0) : 0;
      const room = box.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight) - label - (OTHER.get(f) || 0)
        - Math.max(0, f.offsetWidth - f.firstElementChild.offsetWidth);
      return [f, Math.floor(room / charW(f)), shown(f)];
    }).filter(([, n, was]) => n > was.length);
    for (const [f, n] of grow) setFit(f, cutText(f.dataset.full, n));
    if (w.scrollWidth - w.clientWidth > 1) for (const [f, , was] of grow) setFit(f, was);
  }
  // The Show all line is one line tall, so a text one line longer than its clamp shows whole (fits)
  const clamps = [...root.querySelectorAll(".clamp:not(.open)")].filter((c) => c.firstElementChild);
  for (const c of clamps) c.classList.remove("fits");
  const fit = clamps.map((c) => {
    const x = c.firstElementChild, lh = parseFloat(getComputedStyle(x).lineHeight) || 20;
    return [c, x.offsetHeight > 0 && x.scrollHeight <= x.clientHeight + lh + 1];
  });
  for (const [c, f] of fit) c.classList.toggle("fits", f);
  // Then the ones that overflow stack, and are fitted again in that form
  const wide = ifOver.filter((w) => w.offsetWidth > 0 && w.scrollWidth > w.clientWidth + 1);
  for (const w of wide) w.classList.add("stack");
  for (const w of wide) fitIds(w, true);
}
// The nearest heading names each table, so a screen reader's table list says what each table is
let HEAD_N = 0;
function nameTables(root) {
  for (const t of root.querySelectorAll("table:not([aria-labelledby]):not([aria-label])")) {
    const box = t.closest("details, .result-block, .record-block, .section, .dgroup");
    const hd = box && box.querySelector(":scope > summary, h2, h3, .legend");
    if (!hd) continue;
    if (!hd.id) hd.id = `table-head-${++HEAD_N}`;
    t.setAttribute("aria-labelledby", hd.id);
  }
}
// A few pixels of overflow hide nothing, and the fade would cover the last column's text. .table-wrap has this much
// more end padding (app.css), so the last column's focus ring shows
const SCROLL_SLACK = 8;
// An Overview box (.ov-scroll) has only 2 px of padding at its end (app.css): more overflow hides part of its last box
const OV_SLACK = 2;
// app.css fades the right edge until the end shows: macOS can hide scrollbars
function fadeEdge(w, slack = SCROLL_SLACK) {
  const more = w.scrollWidth > w.clientWidth + slack;
  w.classList.toggle("scrolls", more);
  atEnd(w, slack);
  if (!w.dataset.watch) {
    w.dataset.watch = "1";
    w.addEventListener("scroll", () => atEnd(w, slack), {passive: true});
    w.addEventListener("focusin", (e) => focusInView(w, e.target));
  }
  return more;
}
// Chrome does not scroll a focus target that shows in part. Keyboard focus only: a scroll on a mouse press would move
// the control from under the pointer and lose the click. FADE: app.css
const RING = 4, FADE = 40;
function focusInView(w, el) {
  if (el === w || !el.getBoundingClientRect || !el.matches || !el.matches(":focus-visible")) return;
  const r = el.getBoundingClientRect(), W = w.getBoundingClientRect();
  if (r.right + FADE > W.right) w.scrollLeft += r.right + FADE - W.right;
  else if (r.left - RING < W.left) w.scrollLeft -= W.left - (r.left - RING);
}
// An overflowing box is a named region, so the keyboard can scroll it
function markScroll(w, label, slack = SCROLL_SLACK) {
  const head = w.closest("section") && w.closest("section").querySelector("h2");
  if (fadeEdge(w, slack)) {
    w.tabIndex = 0;
    w.setAttribute("role", "region");
    w.setAttribute("aria-label", label || (head ? head.textContent : "Table"));
  } else for (const k of ["tabindex", "role", "aria-label"]) w.removeAttribute(k);
}
function markScrollers() {
  // fitIds first: the widths decide how many lines a text takes
  fitIds($("view"));
  fitIds($("detail"));
  nameTables($("view"));
  nameTables($("detail"));
  for (const w of document.querySelectorAll("#view .table-wrap")) markScroll(w);
  for (const w of document.querySelectorAll("#view .ov-scroll")) markScroll(w, w.dataset.label || "Steps", OV_SLACK);
}
let SCROLL_RAF = 0;
window.addEventListener("resize", () => { cancelAnimationFrame(SCROLL_RAF); SCROLL_RAF = requestAnimationFrame(markScrollers); });

const ROLAUNCH = "Read-only: opens Launch, which builds the command to run in your terminal";
// In the masthead lamp's popover and the launch view's ⓘ. operate_cmd keeps this session's port, region, profile and
// tracker
const readOnlyBody = () => [h("p", {}, prose("This page only reads. To launch runs, start, connect or stop the GPU workbench " +
  "and open its apps, stop the UI and start it again with this command (it prints the line that starts it):")),
copyCmd(CONFIG.operate_cmd)];
// For screen readers only: on screen the command is in one place, the masthead's Read-only popover
const operateNote = (what) => h("p", {class: "operate-note sr-only", text: `To ${what} here, start the UI with --operate ` +
  "(the Read-only button at the top shows the command)."});
// Only the end gets "… ago": a running item's duration says so far
function timesLine(begin, end, took) {
  if (!begin && !end && !took) return null;
  const cell = (label, value) => h("span", {class: "head-time"}, h("span", {class: "label", text: label}),
    h("span", {class: "head-time-value"}, value));
  return h("div", {class: "head-line head-times"}, begin ? cell("Started", whenEl(begin)) : null,
    end ? cell("Finished", [whenEl(end), h("span", {class: "missing", text: ago(end)})]) : null,
    took ? cell("Duration", took) : null);
}

// For home's rows: what failed, without the runner's codes (Runs and the run page keep the whole text). A reason that
// is still code gives no words. dir: the first folder of a path note, for a run without Results. log: a log that a note
// names (see train.log)
const RUN_WORDS = [[/^NCORE_OUT=1: a sequence did not pass\b/, "an NCore sequence did not pass its checks"],
  // a refused Hugging Face token (hf_token_check, or a masked token in the cause): what to do, not the code
  [/\btoken hf_|Hugging Face token\b/i, () => `the runner's Hugging Face token was refused: store it again with ${cli("secrets set hf")}, ` +
    "then stop this run below"]];
const CODE_HEAD = /^(?:[A-Z][A-Z0-9_]*=\S*?:\s*)+/;
const CODE_TAIL = /\b\w+(?:Error|Exception):[\s\S]*$/;
const REL_PATH = /^[\w.@+-]+(?:\/[\w.<>@+-]*)*\/[\w.<>@+-]*<[\w.<>@+/-]*$/;
function plainWhy(text) {
  const paths = [], logs = [];
  const known = RUN_WORDS.find(([re]) => re.test(String(text || "")));
  const say = String(text || "").replace(CODE_HEAD, "").replace(CODE_TAIL, "").replace(/\s*\(([^()]*)\)/g, (m, x) => {
    if (REL_PATH.test(x.trim())) paths.push(x.trim());
    const lg = /^see\s+([\w.-]+\.log)\b/i.exec(x.trim());
    if (lg) logs.push(lg[1]);
    return "";
  }).replace(/\s+/g, " ").trim().replace(/[.;:,]+$/, "");
  const coded = /[=$`{}\\@_]|s3:\/\/|(^|\s)--?[a-z]|\S\/\S+\//.test(say);
  const top = paths.length ? paths[0].split("/") : [];
  const n = top.findIndex((p, i) => i === top.length - 1 || /[<>]/.test(p));
  const word = known ? (typeof known[1] === "function" ? known[1]() : known[1]) : "";
  return {say: known ? word : say && say.length <= 120 && !coded ? say : "", dir: n > 0 ? `${top.slice(0, n).join("/")}/` : "",
    log: logs[0] || ""};
}
// What a run's Results count as not passed, in words: a block of checked items (the NCore sequences of NCORE_OUT=1)
// that says "N of M did not pass" gives "N of M NCore sequences did not pass their checks"; else nothing (the reason
// stays)
const CHECKED_BLOCK = /^NCore sequences\b/;
function failedChecks(res) {
  for (const b of res.blocks || []) {
    const name = String(b.title || "").replace(/\s*\([^)]*\)/g, "").trim();
    const m = b.status && b.status.kind === "negative" && /^(\d+) of (\d+) did not pass$/.exec(String(b.status.word || ""));
    if (m && CHECKED_BLOCK.test(name)) return mask(`${m[1]} of ${m[2]} ${name} did not pass their checks`);
  }
  return "";
}

// A failure's fix (the drive page's How to fix; the run and execution pages' What went wrong): its lead (when and why,
// in words), the numbered steps, each a sentence (say, then an element el after it: the evidence to open) with its
// commands to copy under it (cmds: lines or [label, line]: plans and reads only; notes: what they leave out,
// cmdNotes), then what was recorded (recorded: the raw reason, quiet, at the end). o: {title, id, cls, note}; o.note:
// one line under the steps when a step has a line to copy (how to run the lines: said once for the block, not in each
// step). null with no step and no lead
function fixSection(o, lead, steps, recorded) {
  const xs = (steps || []).filter(Boolean);
  if (!xs.length && !lead) return null;
  const line = (c) => (Array.isArray(c) ? c[1] : c);
  const withCmds = xs.some((s) => (s.cmds || []).length);
  return section(o.title, {id: o.id, cls: `fix-block${o.cls ? ` ${o.cls}` : ""}`}, lead || null,
    xs.length ? h("ol", {class: "fix-steps"}, xs.map((s) => h("li", {}, h("p", {class: "fix-say"},
      [s.say].flat().flatMap((x) => (typeof x === "string" ? flagWords(x) : [x])), s.el ? [" ", s.el] : null),
      (s.cmds || []).length ? h("div", {class: "cmds"}, s.cmds.map((c) => copyCmd(line(c))), cmdNotes(s.notes)) : null))) : null,
    o.note && withCmds ? h("p", {class: "fix-note"}, o.note) : null,
    recorded ? h("p", {class: "fix-recorded"}, recorded) : null);
}

// Title of a button that read-only mode disables
const RO_TITLE = "Read-only: restart the UI with --operate to use this.";
// The quiet tag of a result, suite or gate derived from PhysicalAI-AV data (the provenance test of `runs compare`)
const confTag = () => h("span", {class: "tag-conf", title: "Derived from PhysicalAI-AV data: confidential under the dataset " +
  "licence. The values stay on this screen and the workbench; the CLI prints states, N and counts only."},
"PhysicalAI-AV · confidential");
// The quiet tag of an AlpaSim run, or a board row, whose driver ran as a plugin (run.json graded_by plugin; gates.json
// graded_by): its code ran next to the metrics and could change them. It changes no state
const gradedTag = () => h("span", {class: "tag-graded", title: "Graded by plugin: the plugin's code ran next to these " +
  "metrics and could change them."},
"Graded by plugin");
// The quiet tag of a run that harvests assets or drives with them (harvestSay), what it means in its title; null for
// any other run
const HARVEST_TITLE = {nurec: "The run makes a 3D asset of each object of the scene: Results, Asset harvest",
  alpasim: "Objects of the scene take the look of assets that a NuRec run harvested: Results, Asset swap"};
const harvestTag = (dir, p) => (harvestSay(dir, p) ? h("span", {class: "tag-kind", title: HARVEST_TITLE[dir]}, harvestSay(dir, p))
  : null);

export {driverName, driverSay, dockCommands, bucketFact, consoleOf, stepToggle, keyWord, valWord, codeSpans, whenCell, shortUtc, plate, render, section, readout, closePopovers, wirePopover, forgetPopover, openPopover, popover, infoButton, dgroup,
  renderDetail, stuckHeight, fitDetail, moreBelow, facts, factsPanel, sfnSlot, note, CRED_NEXT, nextFor, errorBlock,
  errorBox, loading, skel, skelFade, pageSkeleton, confirmDialog, copyButton, copyCmd, cmdWords, commandsGroup, commandsSection, swapCommands, nextCmd, clampBox, hintLines, empty, crumbs, breakable, pageHeader, table, filterable, kv,
  lampGroup, whyOn, runLamp, besideLamp, leadOff, jumpTo, jumpRow, idLink, fitName, fitIds, nameEl, nameCol, monoLink, VIEW_LABEL, viewButton, pretty, OUT_LIVE, setOutLive,
  rememberOpener, returnFocus, openViewer, closeViewer, transport, videoBox, aboutButton, openExplain, announce, via, runStart, limitAbout, allocatedAbout, overdueLamp, idCell, resultLine,
  runTable, runCol, runsTable, jobsTable, jobDrive, capRows, keyName, filesTable, resultsGrid, figureGrid, launchStageOf,
  trackingGroup, FOCUSABLE, focusKey, markScroll, markScrollers, readOnlyBody, operateNote, RO_TITLE, ROLAUNCH, IDENTITY, identityKeys, SENSOR_KEYS, RECIPE, startKey, startWord, nameTables, idBox, FLYWHEEL_RUNS,
  confTag, gradedTag, harvestTag, storySteps, watchFit, timesLine, plainWhy, failedChecks, fixSection, onPopoverClosed, stageWord, nameOfRun,
  driveOfUri, nameDetail, nvidiaModel, ULID};

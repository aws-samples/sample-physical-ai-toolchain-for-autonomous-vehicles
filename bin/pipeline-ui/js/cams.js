// Cameras in step: one player, under one transport (parts.js), for the videos of one moment from several cameras. The
// longest video leads and the others follow muted. A failed video does not stop the others. Each video gives back its
// source when the page changes.
import {h, enc, keep, cap, mark, mask} from "./dom.js";
import {CONFIG} from "./api.js";
import {camWords} from "./hits.js";
import {transport} from "./parts.js";

// A browser keeps at most 6 HTTP/1.1 connections to one server, and each streaming video holds one: a 7th gets no
// frames until another ends. A tile with an input beside its output holds two
const VIDEOS_MAX = 6;
const DRIFT_S = 0.15;   // a follower further than this from the leader seeks to it
const IN_STEP_S = 0.04; // a follower further off than this changes its speed
const NUDGE = 0.25;     // by at most this part of the speed
const END_S = 0.05;     // a follower never seeks past its own end: it holds its last frame
const HOLD_MS = 3000;   // the longest wait of the leader for the other videos' frames
// The grid's reading order: the views of CONFIG.camera_views (ncore_plan.VIEWS). Other cameras come after, by name
const VIEW_ORDER = ["front_wide", "front_tele", "cross_left", "cross_right", "rear_left", "rear_right", "rear"];

const objUrl = (x) => `/api/object?b=${enc(x.b)}&key=${enc(x.key)}`;
const views = () => (CONFIG && CONFIG.camera_views) || {};
// A camera's name without its field of view, unless two of names would then read the same. An ID named twice is one
// camera (results_words.sensor_word)
const shortCam = (c) => String(c || "").replace(/_\d+fov$/, "");
function camName(c, names) {
  const s = shortCam(c);
  return mask(cap(camWords(names && [...new Set(names)].filter((n) => shortCam(n) === s).length > 1 ? c : s)));
}
// A camera of the clip index that is not NCore's (CONFIG.cameras) is marked, so that front never reads like the NCore
// camera_front
function indexCamName(c, names) {
  return ((CONFIG && CONFIG.cameras) || []).includes(c) ? camName(c, names) : mask(`${c} (own camera)`);
}

// --- Which videos are one moment from several cameras --------------------------------------------------------------
// The lidar from above: an annotation run's bev.mp4 and an NCore run's check video (lidar_bev_<lidar>). It plays as
// one more tile, after the cameras
const isBev = (c) => /^(?:lidar_)?bev(?:_|$)/.test(String(c || ""));
const BEV_WORD = "Lidar from above";
// The camera of a key and where it stands in it: the first regex that matches, else the view at the end of a
// multiview output's name
const FOV_CAM = /(?:^|[/_])(camera_[a-z0-9]+(?:_[a-z0-9]+)*?_\d+fov)(?=[_./])/;
const NAMED_CAM = /(?:^|\/)(camera_[a-z0-9_]+?)(?=\.mp4$|\/)/;
const LAYOUT_CAM = /^[a-z]+\/source=[a-z0-9-]+\/drive_id=[a-z0-9-]+\/([a-z0-9][a-z0-9_-]{0,63})(?=\.mp4$)/;
const REVIEW_CAM = /^runs\/stage=annotation\/dt=[^/]+\/run_id=[^/]+\/([a-z][a-z0-9_]{1,63})(?=\.mp4$)/;
function camAt(key) {
  const k = String(key || "");
  const m = FOV_CAM.exec(k) || NAMED_CAM.exec(k) || LAYOUT_CAM.exec(k) || REVIEW_CAM.exec(k);
  if (m) return {cam: m[1], at: m.index + m[0].length - m[1].length, n: m[1].length};
  if (!/\/(?:outputs|rejected)\/[^/]+\/[^/]+\.mp4$/.test(k)) return null;
  const vs = views();
  const v = Object.keys(vs).sort((p, q) => q.length - p.length).find((x) => k.endsWith(`_${x}.mp4`));
  return v ? {cam: vs[v], at: k.length - v.length - 4, n: v.length} : null;
}
// Two keys of one moment are the same key without their camera
const stemOf = (key, c) => `${key.slice(0, c.at)}\u0000${key.slice(c.at + c.n)}`;
const rankOf = (c) => {
  if (isBev(c)) return VIEW_ORDER.length + 1;
  const vs = views(), i = VIEW_ORDER.findIndex((v) => vs[v] === c);
  return i < 0 ? VIEW_ORDER.length : i;
};
const byCam = (p, q) => rankOf(p.cam) - rankOf(q.cam) || (p.cam < q.cam ? -1 : p.cam > q.cam ? 1 : 0);
// Fewer than two cameras is no set (null). xs: [{b, key, cam, input}]
function camsOf(xs) {
  const one = new Map();
  for (const x of xs) if (x.cam && !one.has(x.cam)) one.set(x.cam, x);
  return one.size < 2 ? null : [...one.values()].sort(byCam);
}
// The videos of pool (the page's Files) whose key differs from x's only in the camera. Each camera's input: its result
// row's (vids), else the same camera beside x's input, else the run's inputs/mv/<camera>.mp4
function camSet(x, vids, pool) {
  if (!x || !pool || pool.length < 2) return null;
  const has = new Set(pool.map((p) => `${p.b}|${p.key}`));
  const siblings = (y) => {
    const c = camAt(y.key);
    if (!c) return [];
    const s = stemOf(y.key, c);
    return pool.filter((p) => p.b === y.b).map((p) => [p, camAt(p.key)])
      .filter(([p, pc]) => pc && stemOf(p.key, pc) === s).map(([p, pc]) => ({b: p.b, key: p.key, cam: pc.cam}));
  };
  const grid = /_grid\.mp4$/.test(x.key) ? x.key.slice(0, -"_grid.mp4".length) : null;
  const found = grid ? Object.entries(views()).map(([v, cam]) => ({b: x.b, key: `${grid}_${v}.mp4`, cam}))
    .filter((p) => has.has(`${p.b}|${p.key}`)) : siblings(x);
  const rows = new Map((vids || []).map((v) => [`${v.b}|${v.key}`, v]));
  const ins = new Map(x.input ? siblings(x.input).map((p) => [p.cam, p]) : []);
  const inputOf = (m) => {
    const row = rows.get(`${m.b}|${m.key}`);
    if (row && row.input) return row.input;
    const i = ins.get(m.cam);
    if (i) return {b: i.b, key: i.key};
    const root = /^(.*\/)(?:outputs|rejected)\//.exec(m.key);
    const mv = root ? `${root[1]}inputs/mv/${m.cam}.mp4` : null;
    return mv && has.has(`${m.b}|${mv}`) ? {b: m.b, key: mv} : null;
  };
  return camsOf(found.map((m) => ({...m, input: inputOf(m)})));
}

// --- The player ----------------------------------------------------------------------------------------------------
// A player whose figure never went into the page (router.js keepMedia kept the old one) gives back its sources a frame
// later
const PLAYERS = new Set();
const BY_FIG = new WeakMap();
// Added at module load, before the router's hashchange listener, which can draw a seen view at once (api.js KEPT). So
// it releases only the players of another address, never those of the page just drawn
window.addEventListener("hashchange", () => {
  for (const p of [...PLAYERS]) if (p.hash !== location.hash) { p.release(); PLAYERS.delete(p); }
});
// video → {src, el, timer}: the next clip of an input of parts, read ahead (readAhead)
const AHEAD = new WeakMap();
function dropAhead(v) {
  const a = AHEAD.get(v);
  if (!a) return;
  clearTimeout(a.timer);
  a.el.removeAttribute("src");
  a.el.load();
  AHEAD.delete(v);
}
function dropSrc(v) {
  v.pause();
  v.removeAttribute("src");
  v.load();
  dropAhead(v);
}

// o.aria(x): the single video's label. o.word: what a video is. o.cap: a figcaption, last. o.shown(y, n, cams): what
// shows changed. o.ended(): the leader played to its end. o.prefetch: false, no read ahead before play. o.failed(): no
// shown video loads. o.all: the whole set, no chips. o.name(cam): a tile's name. o.many: two or more tiles, in the
// transport's names. o.start: the cameras chosen while none is. o.unit: what a chip is, plural
function camPlayer(o = {}) {
  const word = o.word || "output";
  // With the lidar from above, a set is of views
  const withBev = () => !!set && set.some((m) => isBev(m.cam));
  const tileUnit = () => o.unit || (withBev() ? "Views" : "Cameras");
  const fig = h("figure", {class: "main-video"});
  let x = null, set = null, chosen = [], tiles = [], lead = null, bound = null, holding = false, holdN = 0, told = "";
  const tell = () => {
    const t = tiles.find((u) => u.out === lead || u.inp === lead) || tiles[0];
    const k = t ? `${t.y.b}|${t.y.key}|${tiles.length}` : "";
    if (o.shown && t && k !== told) { told = k; o.shown(t.y, tiles.length, tiles.map((u) => u.cam)); }
  };
  // Followers with no frames when a wait ended: the leader no longer waits for them, and each seeks on its own until
  // it plays in step again
  const behind = new Set();
  const all = () => tiles.flatMap((t) => [t.out, t.inp]).filter(Boolean);
  const live = () => all().filter((v) => !v.dataset.failed);
  const others = () => live().filter((v) => v !== lead);
  const inStep = () => others().filter((v) => !behind.has(v));
  const maxTiles = () => (set && set.some((m) => m.input) ? Math.floor(VIDEOS_MAX / 2) : VIDEOS_MAX);
  const now = () => (lead ? lead.currentTime : 0);
  const loaded = (v) => v.readyState >= 1 && Number.isFinite(v.duration);
  // An input of clips in turn (x.input.parts, run.js outputVideos): each {b, key, from, at, to} shows the leader's
  // span [at, to) from its own time from
  const PARTS = new WeakMap();
  const partOf = (v) => { const ps = PARTS.get(v), t = now(); return ps.find((p) => t < p.to) || ps[ps.length - 1]; };
  const partTime = (v) => { const p = PARTS.has(v) ? partOf(v) : null; return p ? p.from + Math.max(0, now() - p.at) : now(); };
  const endOf = (v) => (PARTS.has(v) ? PARTS.get(v)[PARTS.get(v).length - 1].to : v.duration);
  // true: the video loads its part's clip now (its loadedmetadata puts it in step)
  const turn = (v) => {
    if (!PARTS.has(v) || v.dataset.failed) return false;
    const src = objUrl(partOf(v));
    if (v.getAttribute("src") === src) return false;
    dropAhead(v);
    v.src = src;
    return true;
  };
  // The next part's clip is read ahead NEXT_S before its start, so pai ui holds its first part. The video takes it at
  // that start, not at the next timeupdate (about every 250 ms)
  const NEXT_S = 1.5;
  const readAhead = (v) => {
    const ps = PARTS.get(v), n = ps[ps.indexOf(partOf(v)) + 1], left = n ? n.at - now() : Infinity;
    if (!n || left > NEXT_S) return;
    const src = objUrl(n);
    if ((AHEAD.get(v) || {}).src !== src) {
      dropAhead(v);
      const el = h("video", {preload: "auto", muted: true});
      el.src = src;
      AHEAD.set(v, {src, el, timer: 0});
    }
    const a = AHEAD.get(v);
    clearTimeout(a.timer);
    a.timer = setTimeout(() => { if (lead && !lead.paused && turn(v)) hold(); },
      Math.max(0, left / (lead.playbackRate || 1)) * 1000 + 20);
  };
  // A failed clip fails its part only: a seek or play into another part loads that one
  const partFailed = (v) => {
    const src = v.getAttribute("src") || "", p = PARTS.get(v).find((q) => objUrl(q) === src) || partOf(v);
    const s = (t) => `${Math.round(t * 10) / 10}`;
    v.dataset.failedSrc = src;
    v.dataset.failedPart = `${s(p.at)}–${s(p.to)}`;
  };
  const retry = () => {
    let back = false;
    for (const t of tiles) {
      const v = t.inp;
      if (!v || !PARTS.has(v) || !v.dataset.failed || v.dataset.failedSrc === objUrl(partOf(v))) continue;
      for (const k of ["failed", "failedSrc", "failedPart"]) delete v.dataset[k];
      turn(v);
      back = true;
    }
    if (back) draw();
  };
  // (a clip of parts that ends before its span holds its last frame too)
  const runs = (v) => loaded(v) && now() < endOf(v) - END_S && (!PARTS.has(v) || partTime(v) < v.duration - END_S);
  // While playing (drift), a follower that still seeks is left to land: one more seek would start its fetch again
  const fit = (v, drift) => {
    if (turn(v) || !loaded(v) || (drift && v.seeking)) return;
    const want = Math.min(partTime(v), Math.max(0, v.duration - END_S));
    if (Math.abs(v.currentTime - want) > DRIFT_S) v.currentTime = want;
  };
  const join = (v) => { fit(v); if (runs(v)) v.play().catch(() => {}); };
  // A video that ended at the leader's time is ready too: it holds its last frame
  const ready = (v) => loaded(v) && (!runs(v) || (v.readyState >= 3 && !v.seeking));
  // The leader waits, paused, until all can play. A paused video fetches frames only with preload auto. After HOLD_MS a
  // video without frames is left behind, so it does not stop the others
  const hold = () => {
    if (holding || !lead || lead.paused || !inStep().length || [lead, ...inStep()].every(ready)) return;
    const t0 = Date.now(), n = ++holdN;
    holding = true;
    lead.pause();
    for (const v of live()) v.preload = "auto";
    const check = () => {
      if (!holding || n !== holdN) return;
      others().forEach((v) => fit(v));
      const late = Date.now() - t0 > HOLD_MS;
      if (!lead || [lead, ...inStep()].every(ready) || late) {
        holding = false;
        if (late) for (const v of inStep()) if (!ready(v)) behind.add(v);
        if (lead) lead.play().catch(() => {});
        return;
      }
      setTimeout(check, 100);
    };
    setTimeout(check, 100);
  };
  // The followers wait with the leader, else they play on and then seek back
  const wait = () => { if (lead.readyState < 3) others().forEach((v) => v.pause()); };
  const follow = {
    play: () => { retry(); others().forEach(join); hold(); },
    // (a follower's speed nudged to the leader goes back to the leader's)
    pause: () => others().forEach((v) => { v.pause(); v.playbackRate = lead.playbackRate; }),
    waiting: wait,
    stalled: wait,
    playing: () => others().forEach(join),
    seeking: () => { retry(); others().forEach((v) => fit(v)); },
    ratechange: () => others().forEach((v) => { v.playbackRate = lead.playbackRate; }),
    // A small drift is made up with the speed, so the follower does not fetch its frames again. One off by more than
    // DRIFT_S seeks, and the leader waits for it: the tiles keep the pace of the slowest
    timeupdate: () => {
      if (lead.paused) return;
      retry();
      for (const v of others()) {
        if (turn(v)) { hold(); return; }
        if (PARTS.has(v)) readAhead(v);
        if (!runs(v)) continue;
        const off = partTime(v) - v.currentTime, r = lead.playbackRate;
        // Left behind: back in step once it plays near the leader. Until then it only seeks
        if (behind.has(v)) {
          if (Math.abs(off) <= DRIFT_S && ready(v)) behind.delete(v);
          else { if (!v.seeking && v.readyState >= 3) fit(v, true); if (v.paused) v.play().catch(() => {}); continue; }
        }
        if (Math.abs(off) > DRIFT_S) { fit(v, true); hold(); return; }
        v.playbackRate = Math.abs(off) > IN_STEP_S ? r * (1 + Math.max(-NUDGE, Math.min(NUDGE, off))) : r;
        if (v.paused) v.play().catch(() => {});
      }
    },
  };

  // Mute only for one tile: two or more tiles are always muted
  const many = () => tiles.length > 1;
  const toggle = () => {
    if (!lead) return;
    if (holding) { holding = false; paint(); return; }   // Pause while the leader waits: it stays paused
    if (lead.paused || lead.ended) lead.play().catch(() => {});
    else lead.pause();
  };
  const tiled = () => o.many || `the chosen ${tileUnit().toLowerCase()}`;
  const tp = transport({video: () => lead, what: () => (many() ? tiled() : `the ${word}`),
    label: () => (many() ? `Play ${tiled()} in step` : `Play the ${word}`), toggle,
    on: () => holding || (!!lead && !lead.paused && !lead.ended), sound: () => !many(), save: () => !many(), box: () => fig});
  const bar = tp.bar, paint = tp.paint;
  fig.addEventListener("keydown", tp.key);
  // The new leader takes over the old one's time, speed and play, also a play that waits for frames
  const setLead = (v) => {
    if (v === lead) return;
    const was = lead, waited = tp.waiting();
    if (bound) bound.abort();
    lead = v;
    bound = new AbortController();
    for (const [ev, fn] of Object.entries(follow)) v.addEventListener(ev, fn, {signal: bound.signal});
    tp.watch(v, bound.signal);
    // o.ended only after a play: a seek to the end of a paused video ends it too. The browser pauses it before ended,
    // with ended already true. o.ended runs after the event, so it can show another video outside these listeners
    if (o.ended) {
      let on = !v.paused;
      v.addEventListener("play", () => { on = true; }, {signal: bound.signal});
      v.addEventListener("pause", () => { if (!v.ended) on = false; }, {signal: bound.signal});
      v.addEventListener("ended", () => {
        if (on) setTimeout(() => { if (lead === v && v.ended) o.ended(); });
        on = false;
      }, {signal: bound.signal});
    }
    if (was && was.getAttribute("src") && !was.dataset.failed) {
      const on = (!was.paused && !was.ended) || waited;
      v.playbackRate = was.playbackRate;
      v.currentTime = loaded(v) ? Math.min(was.currentTime, v.duration - END_S) : was.currentTime;
      if (on) v.play().catch(() => {});
    }
    paint();
    tell();
  };
  // An input of parts never leads: its clips are shorter than the time that it follows
  const pickLead = () => {
    const vs = live().filter((v) => !PARTS.has(v));
    if (!vs.length) return;
    if (tiles.length === 1 && !tiles[0].out.dataset.failed) { setLead(tiles[0].out); return; }
    const len = (v) => (loaded(v) ? v.duration : -1);
    setLead(vs.reduce((p, q) => (len(q) > len(p) + 0.1 ? q : p), vs.includes(lead) ? lead : vs[0]));
  };
  const video = (y, aria) => {
    const v = h("video", {preload: "metadata", playsinline: true, "aria-label": aria, "data-bar": "1", tabindex: "-1"});
    v.src = objUrl(y);
    v.addEventListener("loadedmetadata", () => {
      pickLead();
      if (v !== lead && lead) { v.playbackRate = lead.playbackRate; if (!lead.paused) join(v); else fit(v); }
    });
    v.addEventListener("error", () => {
      if (!v.getAttribute("src") || !tiles.some((t) => t.out === v || t.inp === v)) return;
      v.dataset.failed = "1";
      if (PARTS.has(v)) partFailed(v);
      if (v === lead) { if (bound) bound.abort(); lead = null; }
      draw();
      pickLead();
      if (o.failed && !live().length) o.failed();
    });
    v.addEventListener("click", () => tp.toggle());
    // A pause keeps each video read ahead in its share, until dropSrc
    if (o.prefetch !== false) tp.prefetch(v);
    return v;
  };
  const inputVideo = (i) => {
    const v = video(i, "");
    if ((i.parts || []).length) PARTS.set(v, i.parts);
    return v;
  };
  const off = (v) => (v && v.dataset.failed ? h("p", {class: "cam-off", role: "status"}, mark("caution"),
    h("span", {text: v.dataset.failedPart ? `The clip for ${v.dataset.failedPart} s of the scene did not load.`
      : "This video did not load."})) : null);
  const side = (label, v) => h("div", {class: "ab-side"}, h("span", {class: "ab-label", text: label}), v, off(v));
  // A result row's label (Context: the second of the clip that a Cosmos 3 prediction saw), else Input
  const inWord = (t) => (t.y.input && t.y.input.label) || "Input";
  const picks = h("div", {class: "cam-picks", role: "group"});
  const name = (c) => (o.name ? o.name(c) : isBev(c) ? BEV_WORD : camName(c, set ? set.map((m) => m.cam) : null));
  let camChips = new Map(), allChip = null;

  // [] is x itself: a grid, or a video without a camera
  const own = () => {
    const c = x && camAt(x.key);
    return c && set && set.some((m) => m.cam === c.cam) ? [c.cam] : [];
  };
  const full = () => !!set && chosen.length >= Math.min(set.length, maxTiles());
  // Made once per set: a press changes only their state, so the chip just pressed keeps the focus and a screen reader
  // reads its new state
  const makePicks = () => {
    camChips = new Map((set || []).map((m) => [m.cam, h("button", {type: "button", class: "cam-chip", title: mask(m.cam),
      onclick: () => choose(chosen.includes(m.cam) ? chosen.filter((c) => c !== m.cam) : [...chosen, m.cam])}, name(m.cam))]));
    allChip = set ? h("button", {type: "button", class: "cam-chip", title: set.length > maxTiles()
      ? `The first ${maxTiles()} of ${set.length}: at most ${maxTiles()} play at once` : null,
      onclick: () => choose(full() ? own() : set.slice(0, maxTiles()).map((m) => m.cam))}, `All ${tileUnit().toLowerCase()}`) : null;
    picks.setAttribute("aria-label", tileUnit());
    picks.replaceChildren(...keep([set ? h("span", {class: "cam-picks-label", text: tileUnit()}) : null, [...camChips.values()],
      allChip]));
  };
  const drawPicks = () => {
    for (const [c, b] of camChips) {
      const on = chosen.includes(c);
      b.setAttribute("aria-pressed", String(on));
      b.disabled = !on && chosen.length >= maxTiles();
      b.title = b.disabled ? `${mask(c)}: at most ${maxTiles()} ${tileUnit().toLowerCase()} play at once` : mask(c);
    }
    if (allChip) allChip.setAttribute("aria-pressed", String(full()));
  };
  // Move only the nodes that are not in place: a node taken out of the page, even for a moment, takes the keyboard
  // focus with it
  const place = (nodes) => {
    const want = keep(nodes);
    for (const n of [...fig.childNodes]) if (!want.includes(n)) n.remove();
    let at = fig.firstChild;
    for (const n of want) { if (n === at) at = at.nextSibling; else fig.insertBefore(n, at); }
  };
  function draw() {
    const one = tiles.length === 1;
    fig.className = one ? `main-video${tiles[0].inp ? " ab-pair" : ""}` : "main-video cam-multi";
    for (const t of tiles) {
      for (const v of [t.out, t.inp].filter(Boolean)) {
        const solo = one && v === t.out;
        // A follower is muted. The one video keeps its Mute through a redraw, and a former tile gets its sound back
        if (!solo) v.muted = true;
        else if (v.hasAttribute("data-cam")) v.muted = false;
        v.toggleAttribute("data-cam", !one);
        const what = v === t.inp ? `${inWord(t)} video of ${name(t.cam)}, in step` : `${cap(word)} of ${name(t.cam)}`;
        v.setAttribute("aria-label", !one ? what : solo ? (o.aria ? o.aria(t.y) : cap(word)) : `${inWord(t)} video, in step with the ${word}`);
      }
    }
    drawPicks();
    // No transport when no video loads
    const go = live().length ? bar : null;
    if (one) {
      const t = tiles[0];
      place([set ? picks : null, t.inp ? [side(inWord(t), t.inp), side("Output", t.out)] : [t.out, off(t.out)], go, o.cap || null]);
      paint();
      return;
    }
    const tile = (t) => h("div", {class: "cam-tile"}, h("span", {class: "cam-label", text: name(t.cam), title: mask(t.cam)}),
      t.inp ? h("div", {class: "cam-pair"}, side(inWord(t), t.inp), side("Output", t.out)) : [t.out, off(t.out)]);
    const grid = h("div", {class: `cam-grid${tiles.some((t) => t.inp) ? " pairs" : ""}`, "data-n": String(tiles.length)},
      tiles.map(tile));
    grid.style.setProperty("--n", String(tiles.length));   // the rows of the height cap (app.css)
    place([o.all ? null : picks, grid, go, o.cap || null]);
    paint();
  }
  // Keeps the tiles that stay and their place in time
  function choose(cams) {
    const want = set ? set.filter((m) => cams.includes(m.cam)).slice(0, maxTiles()) : [];
    chosen = want.length ? want.map((m) => m.cam) : own();
    const ys = chosen.length ? chosen.map((c) => set.find((m) => m.cam === c)) : [x];
    const st = lead && lead.getAttribute("src")
      ? {t: lead.currentTime, on: (!lead.paused && !lead.ended) || tp.waiting(), rate: lead.playbackRate} : null;
    const had = new Map(tiles.map((t) => [`${t.y.b}|${t.y.key}`, t]));
    const next = ys.map((y) => had.get(`${y.b}|${y.key}`) || {y, cam: y.cam || (camAt(y.key) || {}).cam || "",
      out: video(y, ""), inp: y.input ? inputVideo(y.input) : null});
    const was = holding;
    holding = false;
    behind.clear();
    if (st && was) st.on = true;
    for (const t of tiles) if (!next.includes(t)) [t.out, t.inp].filter(Boolean).forEach(dropSrc);
    if (bound) bound.abort();
    lead = null;
    tiles = next;
    draw();
    pickLead();
    if (st && lead) {
      for (const v of live()) v.playbackRate = st.rate;
      lead.currentTime = loaded(lead) ? Math.min(st.t, lead.duration - END_S) : st.t;
      others().forEach((v) => fit(v));
      // the others wait for a new camera's frames
      if (st.on) { lead.play().catch(() => {}); hold(); }
    }
    tell();
  }
  // The lidar from above starts beside the shown camera (else the set's first): the two are there to be matched
  const bevStart = () => {
    const b = set && set.find((m) => isBev(m.cam));
    const c = b && (own().find((x) => !isBev(x)) || (set.find((m) => !isBev(m.cam)) || {}).cam);
    return c ? [c, b.cam] : null;
  };
  // Two or more chosen cameras stay chosen where the new set has them. The time starts again
  function show(y, s) {
    const many = chosen.length > 1 ? chosen : null;
    for (const t of tiles) [t.out, t.inp].filter(Boolean).forEach(dropSrc);
    if (bound) bound.abort();
    holding = false;
    tiles = [];
    lead = null;
    x = y;
    set = s || null;
    makePicks();
    choose(o.all && set ? set.map((m) => m.cam) : many && set ? [...own(), ...many]
      : !chosen.length && set && (o.start || bevStart()) ? o.start || bevStart() : own());
  }
  // play(true): no click started it. A browser can refuse it with sound (NotAllowedError, mostly Safari): it plays
  // muted then
  const play = (auto) => {
    const v = lead;
    if (!v) return;
    v.play().catch((e) => {
      if (auto && e && e.name === "NotAllowedError" && !v.muted && v === lead) { v.muted = true; v.play().catch(() => {}); }
    });
  };
  // release: the leader's listeners go first, which also ends the transport's wait for frames
  const player = {fig, hash: location.hash, show, play, showing: () => tiles.map((t) => t.y),
    release: () => {
      holding = false;
      if (bound) bound.abort();
      for (const t of tiles) [t.out, t.inp].filter(Boolean).forEach(dropSrc);
    }};
  BY_FIG.set(fig, player);
  PLAYERS.add(player);
  requestAnimationFrame(() => { if (!fig.isConnected) { player.release(); PLAYERS.delete(player); } });
  return player;
}
// false when the figure is not a player's
function playCams(fig) {
  const p = fig && BY_FIG.get(fig);
  if (p) p.play();
  return !!p;
}

export {camAt, camsOf, camSet, camPlayer, camName, indexCamName, playCams, isBev};

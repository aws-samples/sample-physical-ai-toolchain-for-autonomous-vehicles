// Clip cards, clip windows, the set and the clip page. A card plays only the files that the server checked. At most
// MEDIA_MAX videos hold a source at once, so searches and pages do not queue behind video reads.
import {$, h, enc, mask, maskErr, plural, code, pathCode, prose, runHref, mark, cap, status, listJoin, link, none,
  bucketWord} from "./dom.js";
import {CONFIG, cli, cliCopy, api, stepCrumb} from "./api.js";
import {infoButton, openViewer, announce, confirmDialog, copyCmd, note, monoLink, markScrollers, section, clampBox, nextCmd,
  render, renderDetail, crumbs, pageHeader, factsPanel, dgroup, kv, copyButton, viewButton, idLink,
  confTag} from "./parts.js";
import {dryRunForm} from "./ops.js";
import {indexCamName, camPlayer} from "./cams.js";
import {useIn} from "./run.js";

const MEDIA_MAX = 2;            // card videos that hold a src at once (hover play)
const POSTER_WAIT_MS = 12000;   // a poster that is not drawn by then stays a placeholder
const POSTER_W = 320;           // the drawn frame's width
const POSTERS = new Map();      // clip key -> data: URL of its first frame, for a redraw
let HIT_VIEW = "grid";   // page memory only: the page stores nothing
// Read when a card would play, so a change of the setting counts at once
const reducedMotion = () => typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;

const objUrl = (b, key) => `/api/object?b=${enc(b)}&key=${enc(key)}`;
// clips/source=<s>/drive_id=<drive>/window=<w>/clip=<NNNNNN>/<camera>.mp4 (SG.HIT_KEY). Another form is no data lake
// clip: its card shows its name only
const HIT_PARTS = /drive_id=([^/]+)\/window=([^/]+)\/clip=(\d+)\/([^/]+)\.mp4$/;
const camWords = (c) => c.replace(/^camera_/, "").replace(/_/g, " ");
function hitWords(it) {
  const name = String(it.name || "");
  const m = HIT_PARTS.exec(name);
  return m ? {drive: m[1], clip: `clip ${m[3]}`, camera: camWords(m[4]), cam: m[4], window: m[2]}
    : {drive: "", clip: name, camera: "", cam: "", window: ""};
}
// The server's SEARCH_MATCH words
const MATCH_SAY = {Both: "meaning + words", Meaning: "meaning", Words: "words"};
// The hits that a card can play
const playable = (res) => (res.items || []).filter((it) => (it.files || []).some((f) => f.kind === "video"));
// from: the run whose list opened it, so the page's Previous and Next walk that list
const clipHref = (key, from) => `#/clip/${enc(key)}${from && from.dir && from.id ? `/${enc(from.dir)}/${enc(from.id)}` : ""}`;

// --- Posters: one hidden video at a time --------------------------------------------------------------------------
const posterQueue = [];
let posterBusy = false;
let posterSeen = null;
// The src goes in directly: h() lets only this UI's links through and would turn the data: URL into "#/"
function posterImg(url) {
  const img = h("img", {alt: ""});
  img.src = url;
  return img;
}
function showPoster(img, url) {
  img.src = url;
  const card = img.closest(".hit-card");
  if (card) card.classList.add("has-poster");
}
function wantPoster(img, b, key) {
  if (POSTERS.has(key)) { showPoster(img, POSTERS.get(key)); return; }
  img.dataset.b = b;
  img.dataset.key = key;
  if (typeof IntersectionObserver !== "function") { posterQueue.push(img); nextPoster(); return; }
  posterSeen = posterSeen || new IntersectionObserver((es) => {
    for (const e of es) if (e.isIntersecting) { posterSeen.unobserve(e.target); posterQueue.push(e.target); }
    nextPoster();
  }, {rootMargin: "200px"});
  posterSeen.observe(img);
}
function nextPoster() {
  if (posterBusy) return;
  const img = posterQueue.shift();
  if (!img) return;
  const key = img.dataset.key;
  if (!img.isConnected) { nextPoster(); return; }
  if (POSTERS.has(key)) { showPoster(img, POSTERS.get(key)); nextPoster(); return; }
  posterBusy = true;
  const v = document.createElement("video");
  v.muted = true;
  v.preload = "auto";
  v.playsInline = true;
  let done = false;
  const end = (url) => {
    if (done) return;
    done = true;
    clearTimeout(timer);
    v.removeAttribute("src");
    v.load();
    posterBusy = false;
    // No frame (no decode, or no answer in time): Play still tries the clip
    const card = img.closest(".hit-card");
    if (url) {
      POSTERS.set(key, url);
      showPoster(img, url);
      for (const t of document.querySelectorAll("#set-panel .set-thumb")) {
        if (t.dataset.key === key && !t.firstChild) t.append(posterImg(url));
      }
    } else if (card && !card.classList.contains("no-poster")) {
      card.classList.add("no-poster");
      img.after(h("span", {class: "hit-off", text: "No preview"}));
    }
    nextPoster();
  };
  const timer = setTimeout(() => end(null), POSTER_WAIT_MS);
  // A clip's first frame is often black
  v.addEventListener("loadeddata", () => { v.currentTime = Math.min(0.5, (v.duration || 2) / 4); }, {once: true});
  v.addEventListener("seeked", () => {
    try {
      const c = document.createElement("canvas");
      c.width = POSTER_W;
      c.height = Math.round(POSTER_W * ((v.videoHeight || 9) / (v.videoWidth || 16)));
      c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
      end(c.toDataURL("image/jpeg", 0.72));
    } catch (e) { end(null); }
  }, {once: true});
  v.addEventListener("error", () => end(null), {once: true});
  v.src = objUrl(img.dataset.b, key);
}

// --- Hover play ---------------------------------------------------------------------------------------------------
const playing = [];
function releaseVideo(v) {
  v.pause();
  v.removeAttribute("src");
  v.load();
  playing.splice(playing.indexOf(v), 1);
  const card = v.closest(".hit-card");
  if (card) card.classList.remove("is-playing");
}
// On a page change the old cards' videos give back their source, so no detached card stays alive
let releaseOnLeave = false;
function playCard(card) {
  const v = card.querySelector(".hit-video");
  if (!v || reducedMotion()) return;
  if (!releaseOnLeave) {
    releaseOnLeave = true;
    // At hashchange the old page is still drawn, so every video goes
    window.addEventListener("hashchange", () => { for (const x of [...playing]) releaseVideo(x); });
  }
  if (!v.getAttribute("src")) {
    while (playing.length >= MEDIA_MAX) releaseVideo(playing[0]);
    v.src = objUrl(v.dataset.b, v.dataset.key);
    playing.push(v);
  }
  card.classList.add("is-playing");
  v.play().catch(() => card.classList.remove("is-playing"));
}
function pauseCard(card) {
  const v = card.querySelector(".hit-video");
  if (v && v.getAttribute("src")) v.pause();
  card.classList.remove("is-playing");
}

// --- A clip's caption and tags ---------------------------------------------------------------------------------
// A withheld caption is a fact of the check, not a fault: caution
const CAPTION_WITHHELD = "Caption withheld by the text check";
// [lamp, card word, count words, filter phrases (clipMatch)]
const CLIP_STATE = {
  tags: ["ok", "Caption and tags", "with caption and tags", ["caption and tags", "tags"]],
  caption: ["ok", "Caption, no tags", "with a caption, no tags", ["caption, no tags", "no tags"]],
  withheld: ["caution", CAPTION_WITHHELD, "withheld by the Cosmos text check", [CAPTION_WITHHELD.toLowerCase(), "withheld"]],
  none: ["idle", "No caption", "without a caption", ["no caption"]],
  // No video of the window's camera: the card names the clip's cameras (absentLine)
  absent: ["idle", "No video of this camera", "with no video of this camera", ["no video"]],
};
const VERDICT_WORDS = {blocked: "blocked", error: "could not run"};
const HELD_BLOCKED = "Search finds a blocked clip by its video only; word search and tag filters skip it. Nothing to " +
  "do: the check worked as it should.";
const lower = (s) => s[0].toLowerCase() + s.slice(1);
const stateOf = (it) => (CLIP_STATE[it.state] ? it.state : "none");
// For the accessible name of a card's Play
const stateWord = (it) => lower(CLIP_STATE[stateOf(it)][1]);
// A no-break space keeps each count with its words
const clipCounts = (items) => Object.entries(CLIP_STATE)
  .map(([k, [, , say]]) => [items.filter((x) => stateOf(x) === k).length, say])
  .filter(([n]) => n).map(([n, say]) => `${n} ${say}`).join(", ");
// q: lower case. A state phrase must start with q, so "tags" finds the cards with tags, not "Caption, no tags"
const clipMatch = (it, text, q) => !q || text.includes(q) || [...CLIP_STATE[stateOf(it)][3],
  ...(stateOf(it) === "withheld" && VERDICT_WORDS[it.verdict] ? [VERDICT_WORDS[it.verdict]] : [])].some((w) => w.startsWith(q));
// more: Show more has more cards to read
const matchSay = (n, of, q, more) => (n
  ? `${n} of ${more ? `the ${of} clips shown` : plural(of, "clip")} ${n === 1 ? "matches" : "match"} “${q}”.`
  : `No clip${more ? " shown" : ""} matches “${q}”.`);
// own: the page's own run, not linked. name: the clip, for the link's accessible name. No-break spaces keep the
// middot, (above) and Caption run with their words
const heldWhy = (x, cls, own, name) => h("span", {class: cls},
  x.verdict === "blocked" ? "Blocked" : x.plan ? "Could not run: caption the drive again (above)" : "Could not run",
  x.run_id && x.run_id !== own ? [" · ", h("a", {href: runHref("lake", "caption", x.run_id), title: x.run_id,
    "aria-label": name ? `Caption run of ${name}` : null}, "Caption run")] : null);
// The view says HELD_BLOCKED once
const heldBlocked = (items) => items.some((x) => (x.state === "withheld" || x.withheld) && x.verdict === "blocked");
// Each clip named as everywhere (clip 000004)
function heldPlanSay(xs) {
  const clips = xs.every((x) => Number.isInteger(x.clip))
    ? [...new Set(xs.map((x) => x.clip))].sort((a, b) => a - b).map((n) => String(n).padStart(6, "0")) : [];
  const drives = [...new Set(xs.map((x) => x.drive).filter(Boolean))];
  const on = clips.length ? `${clips.length > 1 ? "clips" : "clip"} ${listJoin(clips)}` : plural(xs.length, "caption");
  const which = drives.length > 1 ? `These plans caption drives ${listJoin(drives)} again.`
    : drives.length ? `This plan captions drive ${drives[0]} again.` : "This plan captions the drive again.";
  return `The text check could not run on ${on}. ${which}`;
}
// One plan per drive. cacheFirst: the checkout's caption image is not the deployed one, or ECR lacks it, so a launch
// refuses the plan until the cache is ready
function heldPlans(items, cacheFirst) {
  const xs = items.filter((x) => x.plan), plans = [...new Set(xs.map((x) => x.plan))];
  return plans.length ? h("div", {class: "held-plans"},
    cacheFirst ? h("p", {class: "cmd-say held-first"}, "First make the cache ready (", h("a", {href: "#/cache"}, "Cache"), ").")
      : null,
    nextCmd(heldPlanSay(xs), plans)) : null;
}
// name: the card's title (Clip 4)
function clipState(it, name) {
  const k = stateOf(it);
  return h("div", {class: "hit-state"}, status(CLIP_STATE[k][0], CLIP_STATE[k][1]),
    k === "withheld" ? heldWhy(it, "hit-why", null, name) : null);
}

// --- Cards ---------------------------------------------------------------------------------------------------------
const plusTags = (n) => `+${n} ${n === 1 ? "tag" : "tags"}`;
// The last chip and +N tags are one item, so a wrap never leaves +N tags alone on a line. v1: a v1 entry, which pai
// search tags tags again
function hitChips(words, more, href, moreName, v1) {
  const plus = !more ? null : href ? h("a", {href, "aria-label": mask(moreName)}, plusTags(more))
    : h("span", {text: plusTags(more)});
  const last = words.length - 1;
  return h("ul", {class: "hit-tags", "aria-label": "Tags"}, words.map((t, i) => (plus && i === last
    ? h("li", {class: "hit-last"}, h("span", {class: "hit-chip", title: mask(t), text: mask(t)}), plus)
    : h("li", {title: mask(t), text: mask(t)}))),
  plus && !words.length ? h("li", {class: "hit-more"}, plus) : null,
  v1 ? h("li", {class: "hit-v1", title: "Tagged with the v1 schema: no interactions, events or edge case", text: "v1 tags"}) : null);
}
// The button shows one of the clip's cameras: o.switchCam, else that camera's clip page
function absentLine(it, o, camera) {
  const has = it.cameras || [], names = has.map((c) => indexCamName(c, o.cams));
  const folder = String(it.name || "").replace(/[^/]*$/, "");
  return h("div", {class: "hit-state"}, status("idle", `No ${camera || "video of this camera"}${camera ? " video" : ""}`),
    has.length ? h("span", {class: "hit-why", text: `This clip has ${listJoin(names)}.`}) : null,
    !has.length ? null : o.switchCam ? h("button", {type: "button", class: "small hit-switch", onclick: () => o.switchCam(has[0])},
      `Show ${names[0]}`) : h("a", {class: "btn small hit-switch", href: clipHref(`${folder}${has[0]}.mp4`)}, `Show ${names[0]}`));
}
// o: {b, run (a search query's: its hits can go in the set), from (the list's run, which the clip page walks), cams,
// window (a clip window card), switchCam(camera)}
function hitCard(it, o) {
  const [rank, score] = it.cells || [];
  const w = hitWords(it);
  const f = (it.files || []).find((x) => x.kind === "video");
  const b = f ? f.b || o.b : o.b;
  // Named as the Search station's chips name it
  const cam = o.window ? w.cam : it.camera;
  const camera = cam ? indexCamName(cam, o.cams) : "";
  const label = [w.drive, w.clip, camera].filter(Boolean).join(", ");
  // No score (a filter alone): no rank, only its place among the matches
  const what = o.window ? `${w.clip} (${rank})` : score ? `rank ${rank}` : `match ${rank}`;
  // A window card without the window camera's video opens a camera that the clip has
  const other = o.window && it.state === "absent" && (it.cameras || []).length
    ? `${String(it.name || "").replace(/[^/]*$/, "")}${it.cameras[0]}.mp4` : null;
  const page = f || (o.window && w.drive) ? clipHref(other || it.name, o.from || o.run) : null;
  const img = h("img", {class: "hit-poster", alt: "", decoding: "async"});
  const video = f ? h("video", {class: "hit-video", muted: true, loop: true, playsinline: true, preload: "none",
    "aria-hidden": "true"}) : null;
  if (video) { video.muted = true; video.dataset.b = b; video.dataset.key = f.key; }
  const badges = [o.window || score ? h("span", {class: "hit-rank", title: o.window ? "Time from the drive's start" : null,
    // A bare number: a leading # reads as a comment. The name says Rank
    text: o.window ? rank || "" : `${rank || "?"}`, ...(o.window ? {} : {"aria-label": `Rank ${rank || "not known"}`})}) : null,
    // The title gives the scale, then the raw cosine and BM25 scores
    score ? h("span", {class: "hit-score", title: `Relevance from 0 to 1: higher is closer to the query${it.raw ? `. ${mask(it.raw)}` : ""}`,
      text: `Score ${Number.isFinite(+score) ? (+score).toFixed(2) : score}${it.match ? ` · ${MATCH_SAY[it.match] || mask(it.match)}` : ""}`})
      : null];
  // The card's one button: it plays the clip larger in the viewer
  const media = f ? h("button", {type: "button", class: "hit-media",
    "aria-label": mask(`Play ${what}: ${label}${o.window ? `, ${stateWord(it)}` : ""}`),
    "aria-keyshortcuts": canSet(it, o) ? "S" : null,
    onclick: () => openViewer(b, f.key, "video", undefined, undefined, {clip: page})}, img, video, ...badges)
    : h("div", {class: "hit-media is-off"}, h("span", {class: "hit-off", text: "No video"}), ...badges);
  // One form of a clip's name everywhere: clip 000000
  const title = o.window ? cap(w.clip) : w.drive ? `${w.drive} · ${w.clip}` : w.clip || "?";
  // What the filter reads (clipMatch) lives on the card: a redraw puts back the last draw's card (router.js keepMedia)
  const state = o.window ? stateOf(it) : null, verdict = state === "withheld" && it.verdict ? String(it.verdict) : null;
  // A hit outside the data lake has no clip page
  const pageCam = other ? indexCamName(it.cameras[0], o.cams) : camera;
  const named = o.window ? `Details of ${lower(title)}${pageCam ? `, ${pageCam}` : ""}` : `Details of ${what}: ${label}`;
  const card = h("li", {class: `hit-card${f ? "" : " is-off"}`, "data-key": it.name, "data-state": state,
    "data-verdict": verdict, "data-words": o.window && it.words ? mask(it.words).toLowerCase() : null},
    media,
    h("div", {class: "hit-body"},
      page ? h("a", {class: "hit-title", href: page, title: mask(title), "aria-label": mask(named)}, mask(title))
        : h("p", {class: "hit-title", title: mask(title), text: mask(title)}),
      // The rig revision of a hit's drive: its vector names it
      h("p", {class: "hit-sub", text: mask((o.window ? [camera] : [camera, it.rig]).filter(Boolean).join(" · "))}),
      // A search hit without a video says why in its note
      o.window ? (state === "absent" ? absentLine(it, o, camera) : clipState(it, lower(title))) : null,
      o.window ? (it.caption ? h("div", {class: "hit-cap-all"}, clampBox(mask(it.caption), {lines: 8, name: "the caption"})) : null)
        : it.caption || (!f && it.note) ? h("p", {class: "hit-cap", title: mask(it.caption || it.note), text: mask(it.caption || it.note)}) : null,
      // The first chips, the rest on the clip page. A v1 entry has only the ego's lateral and longitudinal from its
      // manoeuvre
      (it.tags || []).length || it.v1 ? hitChips(it.tags || [], it.more, page,
        `${plural(it.more || 0, "more tag")} of ${o.window ? lower(title) : `rank ${rank}`}: details`, it.v1) : null,
      // An edge case is a property of the scene: only a sensor artefact (a data problem) gets the caution mark
      it.edge ? h("p", {class: `hit-edge${it.problem ? " is-problem" : ""}`}, it.problem ? mark("caution") : null,
        h("span", {text: mask(`${it.problem ? "Data problem" : "Edge case"}: ${it.edge}`)})) : null,
      it.interactions || it.events ? h("p", {class: "hit-moments",
        text: [it.interactions ? plural(it.interactions, "interaction") : "", it.events ? plural(it.events, "event") : ""]
          .filter(Boolean).join(" · ")}) : null),
    h("div", {class: "hit-acts"},
      it.example ? h("a", {href: `#/step/search/${enc(it.example)}`, class: "quiet", "aria-label": mask(`Find clips similar to rank ${rank}`)},
        "Find similar") : null,
      setButton(it, o)));
  // Only a card with a set button shows In set (an embed run's sample hit of the same clip has none)
  card.classList.toggle("in-set", canSet(it, o) && inSet(it.name));
  // Kept across redraws, so its poster and preview do not load again. Its set state and a window card's state and
  // verdict are in the key, so a change of them draws it again
  if (f) {
    card.dataset.keep = `card|${b}|${f.key}|${canSet(it, o) && inSet(it.name) ? "in" : "out"}` +
      (state ? `|${state}|${verdict || ""}` : "");
    wantPoster(img, b, f.key);
    // A mouse only: a touch or a scroll over a card would start a download
    card.addEventListener("pointerenter", (e) => { if (e.pointerType === "mouse") playCard(card); });
    card.addEventListener("pointerleave", () => pauseCard(card));
    media.addEventListener("focus", () => playCard(card));
    media.addEventListener("blur", () => pauseCard(card));
  }
  return card;
}

// Arrow keys move between the cards' media buttons. o.key: other keys on a card (the set's S)
function gridKeys(grid, o) {
  grid.addEventListener("keydown", (e) => {
    const card = e.target.closest(".hit-card");
    if (!card || e.altKey || e.ctrlKey || e.metaKey) return;
    const cards = [...grid.querySelectorAll(":scope > .hit-card")];
    const i = cards.indexOf(card);
    const perRow = Math.max(1, cards.filter((c) => c.offsetTop === cards[0].offsetTop).length);
    const to = {ArrowRight: i + 1, ArrowLeft: i - 1, ArrowDown: i + perRow, ArrowUp: i - perRow, Home: 0, End: cards.length - 1}[e.key];
    // J and K work from anywhere in a card, as on the clip page
    const jk = {j: i + 1, k: i - 1}[e.key.length === 1 && !e.shiftKey ? e.key.toLowerCase() : ""];
    if ((to !== undefined && e.target.classList.contains("hit-media")) || jk !== undefined) {
      const next = cards[Math.max(0, Math.min(cards.length - 1, jk !== undefined ? jk : to))];
      const btn = next && next.querySelector(".hit-media");
      if (btn && btn.focus) { e.preventDefault(); btn.focus(); }
      return;
    }
    if (o.key && o.key(e, card)) e.preventDefault();
  });
  // The browser scrolls only the focused media in, so the card's buttons can stay under the tray. A click must not
  // move the page
  grid.addEventListener("focusin", (e) => {
    if (e.target.classList.contains("hit-media") && e.target.matches(":focus-visible")) {
      e.target.closest(".hit-card").scrollIntoView({block: "nearest"});
    }
  });
}

// So a card names its camera as the Search station's chips do (Front 50fov, not Front)
const gridCams = (res) => [...new Set([...((CONFIG && CONFIG.cameras) || []), ...(res.items || []).map((it) => it.camera).filter(Boolean)])];
// Camera and Rig after Rank, so a narrow plate shows them before Score. from: the run that lists the hits
function hitRows(res, from) {
  const items = res.items || [], cam = items.some((it) => it.camera), rig = items.some((it) => it.rig);
  const chipped = items.some((it) => (it.tags || []).length), vid = (it) => (it.files || []).some((f) => f.kind === "video");
  if (!cam && !rig && !chipped && !items.some(vid)) return res;
  const cams = gridCams(res), cols = res.columns || [], add = [...(cam ? ["Camera"] : []), ...(rig ? ["Rig"] : [])];
  // lists: Tags breaks only between its chips (run.js resultTable)
  return {...res, columns: [...cols.slice(0, 2), ...add, ...cols.slice(2), ...(chipped ? ["Tags"] : [])], nowrap: add,
    ...(chipped ? {lists: ["Tags"]} : {}),
    items: items.map((it) => {
      const c = it.cells || [], w = vid(it) ? hitWords(it) : null, camSay = it.camera ? indexCamName(it.camera, cams) : "";
      // say: as its card's name, so two cameras of one clip do not read the same
      const say = w ? `rank ${c[0] || "?"}: ${[w.drive, w.clip, camSay || w.camera].filter(Boolean).join(", ")}` : null;
      return {...it, cells: [...c.slice(0, 1), ...(cam ? [camSay] : []),
        ...(rig ? [it.rig || ""] : []), ...c.slice(1),
        ...(chipped ? [[...(it.tags || []), ...(it.more ? [plusTags(it.more)] : [])].join(", ")] : [])],
      ...(w ? {href: clipHref(it.name, from), ...(w.drive ? {label: `${w.drive} · ${w.clip}`, say} : {})} : {})};
    })};
}
// o: {b, run: {dir, id}, query}. S on a card adds it to the set or removes it (a search query's hits only)
function hitGrid(res, o) {
  const cams = gridCams(res);
  const grid = h("ul", {class: "hit-grid", "aria-label": `${plural((res.items || []).length, "hit")}, by rank`},
    (res.items || []).map((it) => hitCard(it, {...o, cams})));
  gridKeys(grid, {...o, key: (e, card) => {
    const b = (e.key === "s" || e.key === "S") && card.querySelector(".set-btn");
    if (b) b.click();
    return !!b;
  }});
  return grid;
}

// [toggle, view]. withSet: the hits can go in the set, so the help names it
const gridInfo = (withSet) => [h("p", {}, "Each card is a hit: its first frame, its rank and score, its drive, clip and camera, ",
  "its caption and tags. ", reducedMotion() ? "The clips do not play by themselves (reduced motion is on); Enter or a click plays " +
    "one " : "The clip plays without sound while the mouse pointer or the focus is on it; Enter or a click plays it ",
  "larger. The arrow keys move between the cards, and J and K go to the next and the previous hit."),
withSet ? h("p", {}, "Add to set (or S on a card) keeps a search's hit in the set at the bottom of the page: hits of one or ",
  "more searches, which you can review, download as a manifest or save. The page keeps the set until it reloads.") : null,
h("p", {}, "Table shows the same hits as rows (filter, copy the keys).")];
function hitViews(gridEl, tableEl, withSet) {
  let view = HIT_VIEW;
  const box = h("div", {class: "hit-views"});
  const btn = (v, text) => h("button", {type: "button", class: "quiet", "data-view": v, "aria-pressed": String(view === v),
    onclick: () => set(v)}, text);
  const toggle = h("span", {class: "view-toggle", role: "group", "aria-label": "Show the hits as"}, btn("grid", "Grid"),
    btn("table", "Table"), infoButton("About the grid", gridInfo(withSet).filter(Boolean)));
  function set(v) {
    view = v;
    HIT_VIEW = v;
    for (const x of toggle.querySelectorAll("button[data-view]")) x.setAttribute("aria-pressed", String(x.dataset.view === v));
    box.replaceChildren(v === "grid" ? gridEl : tableEl);
    // A table drawn after the page fits its long keys and its scroll fade only when measured again
    if (v !== "grid") { for (const x of [...playing]) releaseVideo(x); requestAnimationFrame(markScrollers); }
  }
  set(view);
  return [toggle, box];
}

// --- The set: the hits that the operator keeps -------------------------------------------------------------------
// Page memory only: a reload clears it, after a prompt when it is not saved. An entry keeps its search run and rank:
// a save names them (pai search save --from <run>:<ranks>)
const SET_MAX = 200;   // clips in one set
let SET = {name: "", clips: []};   // clips: {key, b, run, rank, score, drive, clip, camera, query}
let TRAY = null;
let TRAY_OPEN = false;
const inSet = (key) => SET.clips.some((c) => c.key === key);
const setRuns = () => [...new Set(SET.clips.map((c) => c.run))];
const searches = (n) => `${n} ${n === 1 ? "search" : "searches"}`;
const canSet = (it, o) => !!(o.run && o.run.dir === "search-query" && (it.files || []).some((f) => f.kind === "video"));
const hitLabel = (it) => { const w = hitWords(it); return `rank ${(it.cells || [])[0]} (${w.drive}, ${w.clip})`; };

function entry(it, o) {
  const w = hitWords(it), [rank, score] = it.cells || [];
  return {key: it.name, b: o.b, run: o.run.id, rank: Number(rank), score: score || null, drive: w.drive, clip: w.clip,
    camera: w.camera, query: o.query || ""};
}
function toggleSet(it, o) {
  const w = hitWords(it), was = inSet(it.name);
  if (was) SET = {...SET, clips: SET.clips.filter((c) => c.key !== it.name)};
  else if (SET.clips.length >= SET_MAX) { announce(`The set holds at most ${SET_MAX} clips.`); return; }
  else SET = {...SET, clips: [...SET.clips, entry(it, o)]};
  syncSet();
  announce(`${was ? "Removed" : "Added"} ${w.clip} of ${w.drive}. The set has ${plural(SET.clips.length, "clip")}.`);
}
// Only a search query's data lake clips: a saved set holds only those
function setButton(it, o) {
  if (!canSet(it, o)) return null;
  const b = h("button", {type: "button", class: "small set-btn", "data-set-key": it.name, "data-set-label": hitLabel(it),
    onclick: () => toggleSet(it, o)});
  paintSetButton(b);
  return b;
}
function paintSetButton(b) {
  const on = inSet(b.dataset.setKey);
  // "Remove" is about as wide as "Add to set", so the card's buttons do not wrap
  b.textContent = on ? "Remove" : "Add to set";
  b.setAttribute("aria-label", mask(on ? `Remove ${b.dataset.setLabel} from the set` : `Add ${b.dataset.setLabel} to the set`));
}
// With all in the set it does nothing: aria-disabled, so it keeps the focus
const ALL_KEYS = new WeakMap();
function paintAll(b) {
  const keys = ALL_KEYS.get(b) || [], all = keys.length > 0 && keys.every(inSet);
  b.textContent = all ? `All ${keys.length} in the set` : `Add all ${keys.length} to set`;
  if (all) b.setAttribute("aria-disabled", "true"); else b.removeAttribute("aria-disabled");
}
function addAll(res, o) {
  const items = (res.items || []).filter((it) => canSet(it, o));
  if (!items.length) return null;
  const btn = h("button", {type: "button", class: "small set-all", onclick: () => {
    if (btn.getAttribute("aria-disabled") === "true") return;
    const room = SET_MAX - SET.clips.length;
    const add = items.filter((it) => !inSet(it.name)).slice(0, Math.max(0, room));
    SET = {...SET, clips: [...SET.clips, ...add.map((it) => entry(it, o))]};
    syncSet();
    announce(add.length ? `Added ${plural(add.length, "clip")}. The set has ${plural(SET.clips.length, "clip")}.`
      : `No clip added: ${room > 0 ? "all of them are in the set" : `the set holds at most ${SET_MAX} clips`}.`);
  }});
  ALL_KEYS.set(btn, items.map((it) => it.name));
  paintAll(btn);
  return btn;
}

// The tray is gone: the first set button of the page, else the page's heading
function focusAfterEmpty() {
  const to = document.querySelector("#view .set-btn") || document.querySelector("#view h1");
  if (to) { if (!to.matches("button")) to.tabIndex = -1; to.focus({preventScroll: true}); }
}
function tray() {
  if (TRAY) return TRAY;
  const count = h("span", {class: "tray-count"});
  const toggle = h("button", {type: "button", "aria-expanded": "false", "aria-controls": "set-panel",
    onclick: () => { TRAY_OPEN = !TRAY_OPEN; syncSet(); if (TRAY_OPEN) TRAY.panel.querySelector("input").focus({preventScroll: true}); }});
  const panel = h("div", {class: "tray-panel", id: "set-panel", hidden: true});
  const el = h("aside", {class: "set-tray", "aria-label": "The set of clips", hidden: true},
    h("div", {class: "tray-bar"}, h("strong", {class: "tray-title", text: "Set"}), count,
      h("span", {class: "tray-note", text: "kept until this page reloads"}), h("span", {class: "spacer"}), toggle), panel);
  el.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && TRAY_OPEN) { e.preventDefault(); TRAY_OPEN = false; syncSet(); toggle.focus(); }
  });
  window.addEventListener("hashchange", () => { if (TRAY_OPEN) { TRAY_OPEN = false; syncSet(); } });
  // A reload or a closed tab would drop a set that is not saved: the browser asks first
  window.addEventListener("beforeunload", (e) => { if (SET.clips.length && !savedNow()) { e.preventDefault(); e.returnValue = ""; } });
  document.body.append(el);
  // The tray's height changes with a dry run's output or a resize
  if (typeof ResizeObserver === "function") new ResizeObserver(trayHeight).observe(el);
  TRAY = {el, count, toggle, panel};
  return TRAY;
}
// The page's bottom room and scroll padding (app.css body.has-tray)
const trayHeight = () => document.documentElement.style.setProperty("--tray-h",
  `${TRAY && !TRAY.el.hidden ? TRAY.el.offsetHeight : 0}px`);
function syncSet() {
  for (const b of document.querySelectorAll(".set-btn")) paintSetButton(b);
  for (const b of document.querySelectorAll(".set-all")) paintAll(b);
  for (const c of document.querySelectorAll(".hit-card[data-key]")) {
    c.classList.toggle("in-set", !!c.querySelector(".set-btn") && inSet(c.dataset.key));
  }
  const t = tray(), n = SET.clips.length;
  if (!n) TRAY_OPEN = false;
  t.el.hidden = !n;
  document.body.classList.toggle("has-tray", n > 0);
  t.count.textContent = n ? `${plural(n, "clip")} from ${searches(setRuns().length)}` : "";
  t.toggle.textContent = TRAY_OPEN ? "Close" : "Review the set";
  t.toggle.setAttribute("aria-expanded", String(TRAY_OPEN));
  t.panel.hidden = !TRAY_OPEN;
  t.panel.replaceChildren(...(TRAY_OPEN ? setPanel() : []));
  // So the tray, open too, never covers the page's last row
  trayHeight();
}
// As SET_NAME of pipeline_cli/lib/search.py. The server and bin/search_save.py check it again
const SET_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/;
const NAME_HINT = "Letters, digits and . _ - (no spaces), at most 80 characters.";
const nameProblem = (s) => (!s || SET_NAME.test(s) ? "" : /\s/.test(s) ? "Spaces are not allowed: use - or _ instead."
  : !/^[A-Za-z0-9]/.test(s) ? "Start the name with a letter or a digit." : s.length > 80 ? "At most 80 characters."
    : "Use only letters, digits and . _ -.");
const fileName = (s) => (SET_NAME.test(s) ? s : "set");
// --from of the save: each search once, its ranks in the order the clips went in
function fromArgs() {
  const by = new Map();
  for (const c of SET.clips) by.set(c.run, [...(by.get(c.run) || []), c.rank]);
  return [...by].map(([run, ranks]) => `${run}:${ranks.join(",")}`);
}
function setPanel() {
  const name = h("input", {id: "set-name", type: "text", maxlength: 80, autocomplete: "off", spellcheck: "false",
    value: SET.name, placeholder: "for example rainy-night-pedestrians", "aria-describedby": "set-name-hint"});
  const hint = h("p", {class: "field-hint", id: "set-name-hint", text: NAME_HINT});
  const err = h("p", {class: "field-error", id: "set-name-error", hidden: true}, mark("caution"), h("span", {}));
  const save = saveBlock();
  const named = () => {
    const why = nameProblem(SET.name);
    name.setAttribute("aria-invalid", String(!!why));
    name.setAttribute("aria-describedby", why ? "set-name-hint set-name-error" : "set-name-hint");
    err.hidden = !why;
    err.lastChild.textContent = why;
    save.sync();
  };
  name.addEventListener("input", () => { SET = {...SET, name: name.value.trim()}; named(); });
  // So a clip is known by sight, not by its ID
  const row = (c, i) => h("li", {},
    h("button", {type: "button", class: "set-thumb", "data-key": c.key, "aria-label": mask(`Play ${c.clip} of ${c.drive}`),
      onclick: () => openViewer(c.b || "lake", c.key, "video")}, POSTERS.has(c.key) ? posterImg(POSTERS.get(c.key)) : null),
    h("span", {class: "set-clip"}, h("span", {class: "set-drive", text: mask(c.drive)}),
      h("span", {class: "set-sub", text: mask([c.clip, c.camera].filter(Boolean).join(" · "))})),
    h("span", {class: "set-from", text: mask(`Rank ${c.rank} of ${c.query || c.run}`)}),
    h("button", {type: "button", class: "quiet small set-remove", "aria-label": mask(`Remove ${c.clip} of ${c.drive} from the set`),
      onclick: () => {
        SET = {...SET, clips: SET.clips.filter((x) => x.key !== c.key)};
        syncSet();
        announce(`Removed ${c.clip} of ${c.drive}. The set has ${plural(SET.clips.length, "clip")}.`);
        // Focus the next row's Remove (else the one before; with no clip left, the page)
        const rest = [...document.querySelectorAll("#set-panel .set-remove")];
        const to = rest[Math.min(i, rest.length - 1)];
        if (to) to.focus(); else if (!SET.clips.length) focusAfterEmpty(); else TRAY.toggle.focus();
      }}, "Remove"));
  const list = h("ol", {class: "set-list", "aria-label": "Clips in the set"}, SET.clips.map(row));
  named();
  return [h("div", {class: "set-review"}, list),
    h("div", {class: "set-form"},
      h("div", {class: "field-wrap"}, h("label", {class: "field", for: "set-name"}, "Name", name), hint, err),
      save.el,
      h("div", {class: "set-manifest"},
        h("button", {type: "button", class: "small", onclick: downloadManifest}, "Download manifest"),
        h("p", {class: "set-manifest-note", text: "A JSONL file of the set: each clip's data lake key, drive, search run, " +
          "rank and score (no caption or tag)."})),
      h("p", {class: "set-clear"}, h("button", {type: "button", class: "quiet", onclick: clearSet}, "Clear the set")))];
}

// SAVE_ST.saved: the run ID and the input of the last save, so its link stays after the tray redraws
const SAVE_ST = {dry: null, started: null, run: null, saved: null};
// The tray stays across pages, so it must not take LAUNCH_TIMER of the page's forms
const SAVE_TIMER = {id: null};
const SAVE_ITEMS = new Map();
// The input of a save as dryRunForm signs it (its req(false)), so the saved input and the set compare
const saveSig = () => JSON.stringify({name: SET.name, from: fromArgs(), dry_run: false});
const savedNow = () => !!(SAVE_ST.saved && SAVE_ST.saved.sig === saveSig());
const saveCmd = () => {
  const src = CONFIG.src_region && CONFIG.src_region !== CONFIG.region ? ` --src-region ${CONFIG.src_region}` : "";
  return `${cliCopy(`search save ${SET.name} ${fromArgs().map((f) => `--from ${f}`).join(" ")}`)}${src}`;
};
const saveBlank = () => (!SET.name ? "Name the set to save it." : nameProblem(SET.name) ? "Fix the name to save it."
  : !SET.clips.length ? "The set is empty." : "");
const saveSays = () => "Save the set writes it with your credentials: its register and status records and its " +
  "result.json in the data lake. No compute starts and nothing is billed.";
const savedNote = () => (SAVE_ST.saved ? note("info", [savedNow() ? "Saved as " : "Saved before your last change as ",
  monoLink(runHref("lake", "search-query", SAVE_ST.saved.run_id), `RUN_ID=${SAVE_ST.saved.run_id}`),
  ": its page offers Transfer and the workbench's FiftyOne."]) : null);
function saveBlock() {
  const el = h("div", {class: "set-save"});
  const head = h("h3", {class: "set-save-head", text: "Save the set"});
  const say = h("p", {class: "cmd-say"}, prose(`Saves it as a search of its own. Its run ID then goes to Transfer ` +
    `(${cli("pipeline run")} --search-run), to ${cli("search show")} and to FiftyOne on the workbench.`));
  const saved = h("div", {class: "set-saved"});
  const showSaved = () => saved.replaceChildren(...[savedNote()].filter(Boolean));
  if (!CONFIG.operate) {
    const box = h("div", {class: "cmds"});
    const sync = () => {
      const why = saveBlank();
      // Only nodes: replaceChildren writes a null as the text "null"
      box.replaceChildren(...(why ? [h("p", {class: "empty-text", text: why})]
        : [copyCmd(saveCmd())]));
    };
    el.append(head, say, box);
    sync();
    return {el, sync};
  }
  const flow = dryRunForm({st: SAVE_ST, items: SAVE_ITEMS, route: "/api/search/save", start: "Save the set", unbilled: true,
    timer: SAVE_TIMER, again: "save", what: "the save", many: "saves", here: "#/", mine: (y) => y.search_save,
    req: (dryRun) => ({name: SET.name, from: fromArgs(), dry_run: dryRun}), blank: saveBlank, says: saveSays,
    confirm: (r0) => confirmDialog("Save the set?", [["Runs", code(cli("search save"))], ["Name", r0.name],
      ["Clips", String(SET.clips.length)], ["From", searches(r0.from.length)],
      ["Writes", "catalog/runs/, catalog/status/ and runs/stage=search-query/…/result.json in the data lake, with your " +
        "credentials"], ["Billed", "Nothing: no compute starts"]], "Save the set", "primary"),
    follow: (run) => {
      if (!run.run_id || (SAVE_ST.saved && SAVE_ST.saved.run_id === run.run_id)) return;
      SAVE_ST.saved = {run_id: run.run_id, sig: SAVE_ST.started};
      showSaved();
      announce(`The set is saved as search ${run.run_id}.`);
    }});
  el.append(head, say, saved, flow.actions, flow.msg, flow.list);
  showSaved();
  return {el, sync: () => { flow.sync(); showSaved(); }};
}

// No caption or tag: what a model said about the clip stays in the data lake
function downloadManifest() {
  const lines = SET.clips.map((c) => JSON.stringify({data_lake_key: c.key, drive: c.drive, search_run: c.run, rank: c.rank,
    score: c.score === null ? null : Number(c.score)}));
  const url = URL.createObjectURL(new Blob([`${lines.join("\n")}\n`], {type: "application/x-ndjson"}));
  const a = document.createElement("a");
  a.href = url;
  a.download = `${fileName(SET.name)}.jsonl`;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  announce(`Downloaded the manifest of ${plural(SET.clips.length, "clip")}.`);
}
async function clearSet() {
  if (!(await confirmDialog("Clear the set?", [["Clips", String(SET.clips.length)], ["From", searches(setRuns().length)],
    ["Kept", savedNow() ? `The saved search ${SAVE_ST.saved.run_id}: only this page's copy is cleared`
      : "Nothing: the page holds the set only until you save it"]], "Clear the set", "danger"))) return;
  SET = {name: "", clips: []};
  syncSet();
  announce("The set is empty.");
  focusAfterEmpty();
}

// --- A drive's clip window (clips/source=<s>/drive_id=<d>/window=<w>s/) -------------------------------------------
const CARD_WORDS = ".hit-title, .hit-sub, .hit-cap-all, .hit-tags, .hit-edge, .hit-moments";
const countLine = (told, text, cards) => told.replaceChildren(...text,
  ...(heldBlocked(cards) ? [h("span", {class: "clip-held", text: HELD_BLOCKED})] : []));
// hitCard o.cams
const windowCams = (d) => [...new Set([...((CONFIG && CONFIG.cameras) || []), ...(d.cameras || [])])];
// Page memory only. Back gives the window with its last filter
const CLIP_FILTERS = new Map();
function clipWindowSection(b, prefix, d) {
  const grid = h("ul", {class: "hit-grid", "aria-label": "Clips, in time order"});
  const more = h("button", {type: "button", class: "small"});
  const told = h("p", {class: "note-text clip-count", role: "status"});
  const plan = h("div", {});
  const filter = h("input", {type: "search", class: "filter", placeholder: "Filter by caption, tag or state",
    "aria-label": "Filter the clips by caption, tag or state"});
  const at = `${b}|${prefix}`;
  filter.value = CLIP_FILTERS.get(at) || "";
  // cacheFirst: a read said that the caption image is not ready
  let shown = 0, cam = d.camera, items = [], base = [], cacheFirst = false;
  const cams = windowCams(d);
  // data-words: the card shows only the first chips
  const words = (li) => [...[...li.querySelectorAll(CARD_WORDS)].map((x) => x.textContent), li.dataset.words || ""]
    .join(" ").toLowerCase();
  const apply = () => {
    const said = filter.value.trim(), q = said.toLowerCase(), cards = [...grid.children];
    for (const li of cards) li.hidden = !clipMatch(li.dataset, words(li), q);
    if (!q) countLine(told, base, items);
    else told.replaceChildren(matchSay(cards.filter((li) => !li.hidden).length, cards.length, said, !more.hidden));
  };
  // The choice takes the focus, as the card goes
  let pick = null;
  const setCam = (c, focus) => {
    cam = c; grid.replaceChildren(); items = []; shown = 0; cacheFirst = false; read(0);
    if (pick) { pick.value = c; if (focus) pick.focus(); }
  };
  const switchCam = (c) => { if (d.cameras.includes(c)) setCam(c, true); };
  const add = (res) => {
    for (const it of res.items) grid.append(hitCard(it, {b, window: true, cams, switchCam}));
    items = [...items, ...res.items];
    cacheFirst = cacheFirst || !!res.cache_first;
    shown += res.items.length;
    more.hidden = shown >= res.total;
    more.textContent = `Show ${Math.min(res.page, res.total - shown)} more`;
    const caps = items.filter((x) => x.caption).length, tagged = items.filter((x) => x.state === "tags").length;
    // The plan line bills per model call when run with --yes
    base = [`${shown < res.total ? `${shown} of ${plural(res.total, "clip")} shown` : plural(res.total, "clip")}: ` +
      `${clipCounts(items)}.`,
    ...(caps && !tagged ? [" ", code(`${cli("search tags")} --drive ${d.drive}`), " tags them from their captions."] : [])];
    plan.replaceChildren(...[heldPlans(items, cacheFirst)].filter(Boolean));
    apply();
  };
  const read = async (offset) => {
    more.disabled = true;
    try { add(await api("/api/clips", {prefix, ...(cam ? {camera: cam} : {}), offset: String(offset)})); }
    catch (e) { told.textContent = `Could not read more clips: ${e.message || e}`; }
    finally { more.disabled = false; }
  };
  more.addEventListener("click", () => read(shown));
  filter.addEventListener("input", () => {
    if (filter.value) CLIP_FILTERS.set(at, filter.value); else CLIP_FILTERS.delete(at);
    apply();
  });
  pick = d.cameras.length > 1 ? h("select", {"aria-label": "Camera", onchange: (e) => setCam(e.target.value)},
    d.cameras.map((c) => h("option", {value: c, selected: c === cam}, indexCamName(c, windowCams(d))))) : null;
  add(d);
  gridKeys(grid, {b});
  return section("Clips", {id: "browse-clips", count: d.total, tools: [pick, filter],
    info: "Each clip of this drive's window, in time order: its first frame (it plays without sound while the mouse " +
      "pointer or the focus is on it; Enter or a click plays it larger), its time from the drive's start, the camera, " +
      "the state of its caption and tags, its caption (the caption job) and its first tags (pai search tags), as a " +
      "search hit shows them. A caption that the Cosmos text check withheld shows why, with the caption run that wrote " +
      "it. A clip's title opens its page: its cameras, caption, tags and files."},
  told, plan, grid, h("div", {class: "actions"}, more));
}

// The first clips of a clip window. o.small (Ingest: did the drive come through?): the first clips that play
const PREVIEW_CLIPS = 12, SMALL_CLIPS = 3, ROW_CLIPS = 12;
// The cards that wrap leave the grid, so nothing unseen takes the focus
function oneRow(grid, cards) {
  let w = -1;
  const fit = () => {
    if (!grid.isConnected || grid.clientWidth === w) return;
    w = grid.clientWidth;
    grid.replaceChildren(...cards);
    const top = cards[0].offsetTop, n = cards.filter((c) => c.offsetTop === top).length;
    if (n < cards.length) grid.replaceChildren(...cards.slice(0, n));
  };
  new ResizeObserver(fit).observe(grid);
}
function clipPreview(prefix, title, o = {}) {
  const grid = h("ul", {class: `hit-grid${o.small ? " is-small" : ""}`,
    "aria-label": o.small ? "Clips, in time order" : "Clips, the captioned ones first, each in time order"});
  const acts = h("div", {class: "actions"});
  const told = h("p", {class: "note-text clip-count"}, h("span", {text: "Reading the clips…"}));
  const plan = h("div", {});
  api("/api/clips", {prefix}).then((d) => {
    const all = d.items || [];
    // A card without the window's camera would be a box with no reason
    const plays = all.filter((it) => it.state !== "absent");
    // The first clips in time order can hold few captioned ones
    const xs = o.small ? (plays.length ? plays : all).slice(0, o.row ? ROW_CLIPS : SMALL_CLIPS)
      : [...all.filter((it) => it.caption), ...all.filter((it) => !it.caption)].slice(0, PREVIEW_CLIPS);
    if (!xs.length) { told.replaceChildren("No clips in this window yet."); return; }
    const cards = xs.map((it) => hitCard(it, {b: "lake", window: true, cams: windowCams(d)}));
    grid.replaceChildren(...cards);
    if (o.row) oneRow(grid, cards);
    gridKeys(grid, {b: "lake"});
    // The count is on All N clips, the state on each card
    const more = [d.cameras && d.cameras.length > 1 ? `Camera ${indexCamName(String(d.camera), windowCams(d))}` : null].filter(Boolean);
    if (!o.small && (more.length || heldBlocked(xs))) countLine(told, more.length ? [`${more.map(cap).join(". ")}.`] : [], xs);
    else told.remove();
    if (!o.small) plan.replaceChildren(...[heldPlans(xs, d.cache_first)].filter(Boolean));
    acts.replaceChildren(h("a", {href: `#/browse/lake/${enc(prefix)}`, class: "btn primary"}, `All ${plural(d.total, "clip")}`));
  }).catch((e) => told.replaceChildren(`Could not read the clips: ${maskErr(e.message || String(e))}`));
  const sec = section(title, {id: o.id || "clip-preview", note: o.note || null, tools: o.tools || null}, told, plan, grid, acts);
  sec.dataset.keep = `clips|${prefix}`;
  return sec;
}

// --- The clip page (#/clip/<key>[/<dir>/<run-id>]) -----------------------------------------------------------------
// Previous and Next (K and J) walk the list that opened the page, else the window's clips. They replace the address,
// so one Back returns to the list (clipFocus). The rank and score come from the list's /api/run, which the page read
// before
const CLIP_FROM = {"search-query": "hits", search: "hits", caption: "captions"};
let CLIP_OPENER = null;   // {hash: the list's address, hrefs: the clip pages opened from it, the newest last}
let CLIP_FOCUS = null;    // the selector of the control that takes the focus after the clip page's next draw
let CLIP_NAV = null;      // {prev, next}: the addresses of K and J on the clip page
if (typeof document !== "undefined" && document.addEventListener) {
  document.addEventListener("click", (e) => {
    // Not a click that opens the link elsewhere (a new tab or window): this page stays, and no Back returns to it
    if (e.defaultPrevented || e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    const a = e.target && e.target.closest ? e.target.closest('a[href^="#/clip/"]') : null;
    if (a && !location.hash.startsWith("#/clip/")) CLIP_OPENER = {hash: location.hash, hrefs: [a.getAttribute("href")]};
  });
  document.addEventListener("keydown", (e) => clipKeys(e));
}
// One Back still returns to the list
function clipGo(href, focus) {
  if (CLIP_OPENER) CLIP_OPENER.hrefs.push(href);
  CLIP_FOCUS = focus || null;
  location.replace(href);
}
// J and K, not while typing, in the player (K is its pause) or the viewer. Outside a grid (gridKeys has those) they
// focus the page's first hit
function clipKeys(e) {
  if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
  const k = e.key === "j" || e.key === "J" ? "next" : e.key === "k" || e.key === "K" ? "prev" : null;
  const t = e.target;
  if (!k || (t && t.closest && t.closest("input, textarea, select, video, [contenteditable], dialog, figure.main-video"))) return;
  if (CLIP_NAV && CLIP_NAV.hash === location.hash) {
    if (!CLIP_NAV[k]) return;
    e.preventDefault();
    clipGo(CLIP_NAV[k]);
    return;
  }
  if (t && t.closest && t.closest(".hit-grid")) return;
  const view = $("view"), grid = view && view.querySelector(".hit-grid");
  const first = grid && grid.querySelector(":scope > .hit-card .hit-media");
  if (!first) return;
  e.preventDefault();
  first.focus();
}
// After a draw (router.js route). False when it placed none: the router focuses the heading. unloaded: the draw
// failed, so the ask is dropped
function clipFocus(unloaded) {
  const view = $("view");
  if (unloaded) { CLIP_FOCUS = null; return false; }
  if (CLIP_FOCUS && location.hash.startsWith("#/clip/")) {
    const el = view.querySelector(CLIP_FOCUS);
    CLIP_FOCUS = null;
    if (el && !el.disabled) { el.focus({preventScroll: true}); return true; }
    return false;
  }
  const o = CLIP_OPENER;
  if (!o || location.hash !== o.hash) return false;
  CLIP_OPENER = null;
  const links = [...view.querySelectorAll('a[href^="#/clip/"]')];
  for (const href of [...o.hrefs].reverse()) {
    const a = links.find((x) => x.getAttribute("href") === href);
    if (a) { a.focus({preventScroll: true}); a.scrollIntoView({block: "center"}); return true; }
  }
  return false;
}
// Each clip once
function clipList(r, from) {
  if (!r || !from) return [];
  if (CLIP_FROM[from.dir] === "hits") return playable(r.results || {}).map((it) => ({key: it.name, item: it}));
  const seen = new Set();
  return ((r.captions || {}).clips || []).filter((x) => x.key && !seen.has(x.key) && seen.add(x.key))
    .map((x) => ({key: x.key, row: x}));
}
const backWord = (href) => (/^#\/run\/[^/]+\/(search-query|search)\//.test(href) ? "Back to the hits"
  : /^#\/run\/[^/]+\/caption\//.test(href) ? "Back to the caption run" : href.startsWith("#/browse/") ? "Back to the clips"
    : href.startsWith("#/drive/") ? "Back to the drive" : href.startsWith("#/step/") ? "Back to the stage" : "Back");
// The parts of a line with a middot between them
const dotted = (...xs) => xs.flat().filter(Boolean).flatMap((x, i) => (i ? [" · ", x] : [x]));
// Find the video at the click: a redraw puts the kept player back (router.js keepMedia), so a video found at the
// draw can be gone
function playFrom(t) {
  const v = $("view").querySelector(".clip-video video");
  if (!v) return;
  const go = () => { v.currentTime = Math.min(t, Number.isFinite(v.duration) ? v.duration : t); v.play().catch(() => {}); };
  if (v.readyState >= 1) go();
  else { v.addEventListener("loadedmetadata", go, {once: true}); if (v.preload === "none") v.preload = "metadata"; }
  (v.closest("figure") || v).scrollIntoView({block: "nearest"});
}
// A camera without a video in this clip stays, off, with its reason
function clipCams(d, from, cams, n6) {
  const c = d.clip;
  const btns = c.cameras.map((x) => {
    const on = x.camera === c.camera, name = indexCamName(x.camera, cams), off = x.state === "absent";
    const why = `No ${name} video in clip ${n6}`;
    return h("button", {type: "button", role: "radio", class: "cam-chip clip-cam", "data-cam": x.camera,
      "aria-checked": String(on), tabindex: on ? "0" : "-1", disabled: off && !on, title: off ? why : null,
      "aria-label": mask(`${name}: ${off ? lower(why) : lower(CLIP_STATE[stateOf(x)][1])}`),
      onclick: () => { if (!on && x.key) clipGo(clipHref(x.key, from), `[data-cam="${x.camera}"]`); }}, name);
  });
  const group = h("div", {class: "clip-cams", role: "radiogroup", "aria-label": `Camera of clip ${n6}`},
    h("span", {class: "cam-picks-label", "aria-hidden": "true", text: "Cameras"}), btns);
  group.addEventListener("keydown", (e) => {
    const k = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[e.key];
    const live = btns.filter((b) => !b.disabled), i = live.indexOf(document.activeElement);
    if (!k || i < 0 || live.length < 2) return;
    e.preventDefault();
    live[(i + k + live.length) % live.length].click();
  });
  // The reason in words too, not only in a title
  const off = c.cameras.filter((x) => x.state === "absent" && x.camera !== c.camera).map((x) => indexCamName(x.camera, cams));
  return h("div", {class: "clip-cams-box"}, group,
    off.length ? h("p", {class: "clip-cams-off", text: `${listJoin(off)}: no video in this clip.`}) : null);
}
// The rows share the seek bar's width and time scale, so an event's band sits under its time. A relation that the
// model left out is named, so an empty time line never reads as "nothing happened". o: still (no video), and for a
// rollout's player head, label, seek(t) and cls. len 0: followTime takes the video's own length
const TL_KIND = {event: "Event", interaction: "Interaction", handover: "Handover"};
function clipTimeline(t, n6, len, o) {
  const xs = (t && t.timeline) || [];
  const gone = ((t && t.groups) || []).filter((g) => g.group === "interactions" || g.group === "events")
    .flatMap((g) => g.not_given || []);
  if (!xs.length && !gone.length) return null;
  const title = (o && o.head) || "Interactions and events";
  const head = h("h3", {class: "tl-head", text: title});
  const goneSay = gone.length ? notGivenLine(gone) : null;
  if (!xs.length) return h("section", {class: "clip-tl", "aria-label": title}, head, goneSay);
  const at = (s) => `${Math.max(0, Math.min(100, (s / (len || 1)) * 100))}%`;
  // Without a video a row is plain, as one without a time
  const play = !(o && o.still);
  const seek = (o && o.seek) || playFrom;
  const rows = h("ol", {class: "clip-timeline", "aria-label": (o && o.label) || `Interactions and events of clip ${n6}`},
    xs.map((e) => {
    const what = mask([e.kind, e.actor].filter(Boolean).join(", "));
    const timed = e.start !== null && e.start !== undefined, ends = e.end !== null && e.end !== undefined;
    const timeSay = !timed ? "time not stated" : !ends ? `${e.point ? "at" : "from"} ${e.start} s` : `${e.start}–${e.end} s`;
    const kind = h("span", {class: "tl-kind", text: TL_KIND[e.relation] || "Interaction"});
    const say = [kind, h("span", {class: "tl-what", text: what}), h("span", {class: "tl-when", text: timeSay})];
    if (!timed || !play) {
      return h("li", {class: `tl-row is-untimed${timed ? " is-still" : ""}`}, h("span", {class: "tl-play is-off", "aria-hidden": "true"}),
        say);
    }
    const band = h("span", {class: "tl-band", "aria-hidden": "true"});
    const track = h("span", {class: "tl-track", "aria-hidden": "true"});
    band.style.setProperty("--from", at(e.start));
    band.style.setProperty("--to", at(ends ? e.end : e.start));
    return h("li", {}, h("button", {type: "button", class: "tl-row", "aria-label": `Play from ${e.start} s: ${what}`,
      "data-from": String(e.start), "data-to": String(ends ? e.end : e.start), "data-rel": e.relation || null,
      onclick: () => seek(e.start)},
    h("span", {class: "tl-play", "aria-hidden": "true"}), say, track, band));
  }));
  return h("section", {class: `clip-tl${o && o.cls ? ` ${o.cls}` : ""}`, "aria-label": title, "data-len": String(len || 0)}, head,
    h("div", {class: "tl-rail"}, rows), goneSay);
}
// The list scrolls its own box, never the page. A point holds POINT_S, and so does a shorter span while the video
// plays. timeupdate does not bubble: the figure hears it in its capture phase
const POINT_S = 0.5;
// box: the time line, or a slot whose time line changes with the video shown, so its parts are found on each event
function followTime(box, fig) {
  if (!box || !fig) return;
  let first = null;
  const show = (e) => {
    const v = e.target;
    const sec = box.matches(".clip-tl") ? box : box.querySelector(".clip-tl");
    if (!(v instanceof HTMLVideoElement) || !sec) return;
    if (!Number(sec.dataset.len) && Number.isFinite(v.duration) && v.duration > 0) fitTimeline(sec, v.duration);
    const len = Number(sec.dataset.len) || 0, rail = sec.querySelector(".tl-rail"), list = sec.querySelector(".clip-timeline");
    const rows = [...sec.querySelectorAll("button.tl-row")];
    if (!rail || !len) return;
    const t = v.currentTime;
    rail.classList.toggle("has-now", t > 0);   // at 0 the mark would read as the lanes' edge
    rail.style.setProperty("--now", `${Math.max(0, Math.min(100, (t / len) * 100))}%`);
    // The last current row began last: a long span at the top would hold the list for the whole clip
    let last = null;
    for (const b of rows) {
      const hold = b.dataset.to === b.dataset.from || !v.paused ? POINT_S : 0;
      const from = Number(b.dataset.from), to = Math.max(Number(b.dataset.to), from + hold);
      const on = t >= from && t <= to;
      if (on) b.setAttribute("aria-current", "true"); else b.removeAttribute("aria-current");
      if (on) last = b;
    }
    // only when that row changes, so a reader's own scroll is not undone on every frame, and only as far as it needs
    if (last && last !== first && list && list.scrollHeight > list.clientHeight) {
      const li = last.closest("li") || last;
      if (li.offsetTop < list.scrollTop) list.scrollTop = li.offsetTop;
      else if (li.offsetTop + li.offsetHeight > list.scrollTop + list.clientHeight) {
        list.scrollTop = li.offsetTop + li.offsetHeight - list.clientHeight;
      }
    }
    first = last;
  };
  for (const ev of ["timeupdate", "seeked", "loadedmetadata"]) fig.addEventListener(ev, show, true);
}
// The axis (a rollout's Events): a tick each second up to two minutes, at most six labels, the unit on the last
const AXIS_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
function fitTimeline(sec, len) {
  sec.dataset.len = String(len);
  const at = (s) => `${Math.max(0, Math.min(100, (s / len) * 100))}%`;
  for (const b of sec.querySelectorAll("button.tl-row")) {
    const band = b.querySelector(".tl-band");
    if (!band) continue;
    band.style.setProperty("--from", at(Number(b.dataset.from)));
    band.style.setProperty("--to", at(Number(b.dataset.to)));
  }
  const axis = sec.querySelector(".tl-axis");
  if (!axis) return;
  const step = AXIS_STEPS.find((s) => len / s <= 5) || 600;
  const ticks = Array.from({length: Math.floor(len / step) + 1}, (_, i) => i * step);
  axis.classList.toggle("has-secs", len <= 120);
  axis.style.setProperty("--secs", String(len));
  axis.replaceChildren(...ticks.map((s, i) => {
    const pos = s / len;
    const tick = h("span", {class: `tl-tick${i === 0 ? " is-first" : pos > 0.92 ? " is-last" : ""}`,
      text: i === ticks.length - 1 ? `${s} s` : String(s)});
    tick.style.left = at(s);
    return tick;
  }));
}
// The scored window (the handover to the last scored step), then a row per event. A row keeps the video paused or
// playing (o.seek), so a reviewer sees that frame. An event of the scene score's rule (e.fail) has the failed mark's
// colour, another the caution's. e.late: after AlpaSim stopped scoring, so it says "not scored". c: {from, to, step,
// events: [{at, say, fail, late}]}. o: label, seek, about
const tenths = (s) => String(Math.round(s * 10) / 10);
function rolloutEvents(c, o) {
  const step = c.step || 0;
  const win = {say: "Scored", from: c.from, to: c.to, rel: "window",
    when: c.to === null ? `from ${tenths(c.from)} s` : `${tenths(c.from)}–${tenths(c.to)} s`,
    aria: c.to === null ? `Scored from ${tenths(c.from)} s, after the log replay: show the handover in the video`
      : `Scored from ${tenths(c.from)} s to ${tenths(c.to)} s, after the log replay: show the handover in the video`};
  const evs = c.events.map((e) => ({say: mask(e.say), from: e.at, to: e.at + step, rel: e.fail && !e.late ? "event" : "fact",
    when: e.late ? `at ${tenths(e.at)} s · not scored` : `at ${tenths(e.at)} s`,
    aria: `${mask(e.say)} at ${tenths(e.at)} s${e.late ? ", after AlpaSim stopped scoring" : ""}: show this moment in the video`}));
  const late = c.events.some((e) => e.late);
  const row = (x) => h("li", {}, h("button", {type: "button", class: "tl-row", "aria-label": x.aria, title: x.aria,
    "data-from": String(x.from), "data-to": String(x.to === null ? 1e6 : x.to), "data-rel": x.rel, onclick: () => o.seek(x.from)},
  h("span", {class: "tl-what", text: x.say}), h("span", {class: "tl-when", text: x.when}),
  h("span", {class: "tl-track", "aria-hidden": "true"}), h("span", {class: "tl-band", "aria-hidden": "true"})));
  // What the band is goes into the ⓘ (an explanation on its own line is noise)
  const say = h("p", {text: "From AlpaSim's evaluator, step by step. The Scored band is the part that AlpaSim's " +
    `scores count; the log replay runs before it${late ? ", and an event after it is not scored" : ""}.`});
  const head = h("div", {class: "tl-top"}, h("h3", {class: "tl-head", text: "Events"}),
    infoButton("How the events are found", say, o.about || null));
  return h("section", {class: "clip-tl is-rollout is-events", "aria-label": "Events", "data-len": "0"}, head,
    h("div", {class: "tl-rail"}, h("ol", {class: "clip-timeline", "aria-label": o.label}, [win, ...evs].map(row)),
      h("div", {class: "tl-axis", "aria-hidden": "true"})),
    c.events.some((e) => !e.late) ? null : h("p", {class: "tl-none", text: "No event in the scored window."}));
}
// The fields that the model left out: named apart, never as an answer
const notGivenLine = (labels) => h("p", {class: "tag-unstated", text: `Not given by the model: ${labels.join(", ").toLowerCase()}`});
// The caption of the camera shown. A withheld one never shows its text. A camera without a video in this clip gets
// no caption: the video's place says so once
function clipCaption(d, n6) {
  const x = d.caption, drive = d.clip.drive;
  if (x.state === "absent") return null;
  const read = d.files.captions ? viewButton("lake", d.files.captions, "text",
    {label: "Read the captions", title: "captions.json", aria: `Read the captions (captions.json) of clip ${n6}`}) : null;
  const runOf = (rid) => (rid ? h("a", {href: runHref("lake", "caption", rid), title: rid,
    "aria-label": `Caption run of clip ${n6}`}, "Caption run") : null);
  // The model gets this camera's video and the prompt only (containers/curation/caption.py caption_clip)
  const got = x.state === "ok" ? h("details", {class: "disclosure clip-input", "data-key": "clip-input"},
    h("summary", {}, h("span", {class: "record-title", text: "What the model got"})),
    kv([["Video", "This camera's video of the clip"],
      ["Prompt", x.prompt ? h("span", {class: "clip-prompt", text: mask(x.prompt)}) : "Not in the caption record"],
      ["Other data", "None: no speed, position, other camera or other sensor"],
      ["Tags", "From this caption's text, not from the video"]])) : null;
  const body = x.state === "ok" ? [h("p", {class: "clip-meta"}, dotted(x.verdict === "pass" ? status("ok", "Passed the text check")
    : null, x.model ? pathCode(mask(x.model)) : null, runOf(x.run_id))), h("p", {class: "clip-caption", text: mask(x.text)}), got]
    : x.state === "withheld" ? [h("p", {class: "clip-meta"}, dotted(status("caution", CAPTION_WITHHELD),
      heldWhy({...x, plan: null}, "clip-why", null, `clip ${n6}`), x.model ? pathCode(mask(x.model)) : null)),
    x.verdict === "blocked" ? note("", HELD_BLOCKED) : null,
    x.plan ? nextCmd(heldPlanSay([x]), [x.plan]) : null]
      : x.state === "none" ? [h("p", {class: "empty-text", text: "No caption yet."}),
        x.plan ? nextCmd(`This plan captions drive ${drive}.`, [x.plan]) : null]
        : x.state === "unreadable" ? [note("warn", ["Could not read ", code(mask(d.files.captions || "")),
          " (not JSON, or too large)."]), read]
          : [h("p", {class: "empty-text", text: "No caption."})];
  return section("Caption", {id: "clip-caption"}, body);
}
// The server's tag_view. moments: the interactions and events, here only when the clip has no video
function clipGroups(t, moments) {
  const gs = (t.groups || []).filter((g) => g.group !== "interactions" && g.group !== "events");
  const one = ((gs.find((g) => g.group === "summary") || {}).fields || []).find((f) => f.field === "tag_description_one_line");
  // A clip without an edge case shows its group as the others do
  const edgeGroup = gs.find((g) => g.group === "edge_case");
  const edge = edgeGroup && edgeGroup.fields.some((f) => f.field === "tag_edge_case" && f.value === "yes") ? edgeGroup : null;
  const edgeSay = edge ? edge.fields.filter((f) => f.field !== "tag_edge_case").map((f) => f.value) : [];
  const fault = edge && edge.fields.some((f) => f.field === "tag_edge_case_kind" && f.value === "sensor artefact");
  const box = (g) => {
    const fs = g.fields.filter((f) => f !== one), gone = g.not_given || [];
    return fs.length || g.unstated.length || gone.length ? h("section", {class: "tag-group", "aria-label": g.label},
      // A derived value (set from the reply's other answers) says where it came from
      h("h3", {text: g.label}), fs.length ? kv(fs.map((f) => [f.label, f.from
        ? [mask(f.value), h("span", {class: "tag-from", text: ` · derived from ${mask(f.from)}`})] : mask(f.value)])) : null,
      g.unstated.length ? h("p", {class: "tag-unstated", text: `Not stated: ${g.unstated.join(", ").toLowerCase()}`}) : null,
      gone.length ? notGivenLine(gone) : null)
      : null;
  };
  return [one ? h("p", {class: "tag-one", text: mask(`“${one.value}”`)}) : null,
    edge ? h("p", {class: `tag-edge${fault ? " is-problem" : ""}`}, fault ? mark("caution") : null,
      h("span", {text: mask(edgeSay.length ? `${fault ? "Data problem" : "Edge case"}: ${edgeSay.join(" · ")}` : "Edge case")})) : null,
    moments, h("div", {class: "tag-groups"}, gs.filter((g) => g !== edge).map(box))];
}
// The heading counts the values, as a card's +N tags does. moments: the time line, when there is no video for it
function clipTags(d, n6, moments = null) {
  const t = d.tags, drive = d.clip.drive;
  if (t.state === "absent") return null;
  const read = d.files.tags ? viewButton("lake", d.files.tags, "text",
    {label: "Read the tags", title: "tags.json", aria: `Read the tags (tags.json) of clip ${n6}`}) : null;
  const meta = (x) => h("p", {class: "clip-meta"}, dotted(x.model ? pathCode(mask(x.model)) : null,
    x.schema_version ? `schema ${mask(x.schema_version)}` : null, x.prompt_version ? `prompt ${mask(x.prompt_version)}` : null));
  const body = t.state === "ok" ? [meta(t),
    t.v1 ? nextCmd(`Tagged with the v1 schema: no interactions, events or edge case. This plan tags drive ${drive} again.`,
      [t.plan]) : null,
    ...clipGroups(t, moments), read ? h("p", {class: "clip-read"}, read) : null]
    : t.state === "held" ? [h("p", {class: "empty-text", text: "Tags not counted: the caption was withheld."})]
      : t.state === "withheld" ? [h("p", {class: "clip-meta"}, dotted(status("caution", "Tags withheld by the text check"),
        t.model ? pathCode(mask(t.model)) : null)), read ? h("p", {class: "clip-read"}, read) : null]
        : t.state === "unreadable" ? [note("warn", ["Could not read ", code(mask(d.files.tags || "")),
          " (not JSON, too large, or an entry that the tag schema does not read)."]),
          read ? h("p", {class: "clip-read"}, read) : null]
          : t.state === "error" ? [note("warn", `The tags job could not tag this clip: ${mask(t.error || "")}`),
            read ? h("p", {class: "clip-read"}, read) : null]
            : t.state === "none" ? [t.plan ? nextCmd(`No tags yet. This plan tags drive ${drive} from its captions.`,
              [t.plan]) : h("p", {class: "empty-text", text: "No tags: the clip needs a caption first."})]
              : [h("p", {class: "empty-text", text: "No tags."})];
  return section("Tags", {id: "clip-tags", count: t.state === "ok" && t.values ? t.values : null}, body);
}
// A 4 s clip alone leaves AlpaSim's driver a second or two after its warm-up, so a passed drive of your recording
// gets the plan that converts the 20 s around the clip to NCore. An imported drive's NCore sequence is the whole scene
function clipScene(d, n6) {
  const s = d.scene;
  if (!s) return null;
  const six = (n) => String(n).padStart(6, "0");
  if (s.plan) {
    const clips = s.first === s.last ? `clip ${six(s.first)}` : `clips ${six(s.first)}–${six(s.last)}`;
    return section("NuRec scene", {id: "clip-scene"}, nextCmd(`For a NuRec scene of ${s.duration_s} s around clip ${n6} ` +
      `(${s.start_s}–${s.end_s} s of the drive, ${clips}), this plan converts that window of the recording to NCore. ` +
      `When the conversion passes, its run page gives the \`${cli("data ncore-export")}\` plan that copies the ` +
      "sequence to the artifacts bucket, where NuRec reads it; after the copy, that page has NuRec's Use in.", [s.plan]));
  }
  const use = useIn(s.next, null);
  return use ? section("NuRec scene", {id: "clip-scene"}, h("p", {class: "clip-meta"},
    "The NCore sequence of this import is the whole scene: ", pathCode(mask(s.dataset))), use) : null;
}
const clipFile = (d, key, kind, label, what) => (key ? [viewButton("lake", key, kind, {label, aria: `${label} the ${what}`}),
  " ", copyButton(`${d.bucket_uri}${key}`, "Copy", `Copy the S3 URI of the ${what}`)] : none("None"));
// rest: [clip key, run folder, run ID]. o.after: a clip folder's Contents (run.js viewBrowse draws a clip folder as
// this page)
async function viewClip(rest, o = {}) {
  const [key, dir, id] = rest;
  const from = CLIP_FROM[dir] && id ? {dir, id} : null;
  const [d, r] = await Promise.all([api("/api/clip", {key}),
    from ? api("/api/run", {b: "lake", dir, id}).catch(() => null) : null]);
  const c = d.clip, n6 = String(c.n).padStart(6, "0");
  const cams = [...new Set([...((CONFIG && CONFIG.cameras) || []), ...c.cameras.map((x) => x.camera)])];
  const camera = c.camera ? indexCamName(c.camera, cams) : "";
  // By its key, else by its clip: another camera of a listed clip
  const list = clipList(r, from);
  let at = list.findIndex((x) => x.key === d.key);
  if (at < 0) at = list.findIndex((x) => x.key.startsWith(c.folder));
  const hit = at >= 0 && list[at].item ? list[at].item : null, unit = at >= 0 && hit ? "hit" : "clip";
  const step = (i) => (list[i] ? clipHref(list[i].key, from) : null);
  const prev = at >= 0 ? step(at - 1) : d.before ? clipHref(d.before) : null;
  const next = at >= 0 ? step(at + 1) : d.after ? clipHref(d.after) : null;
  CLIP_NAV = {prev, next, hash: location.hash};
  if (CLIP_OPENER && !CLIP_OPENER.hrefs.includes(location.hash)) CLIP_OPENER = null;
  const window_ = c.folder.replace(/clip=\d+\/$/, "");
  const back = CLIP_OPENER ? CLIP_OPENER.hash : at >= 0 ? runHref("lake", from.dir, from.id) : `#/browse/lake/${enc(window_)}`;
  const [rank, score] = hit ? hit.cells || [] : [];
  const scored = hit && score ? `${hit.match ? `${hit.match} ` : ""}${Number.isFinite(+score) ? (+score).toFixed(2) : score}` : null;
  const query = r && r.info && r.info.result && r.info.result.text;
  // The query text has its quotes already. The place is among the hits that play, with the rank when that differs
  const placed = `Hit ${at + 1} of ${list.length}${String(rank) !== String(at + 1) ? ` (rank ${rank})` : ""}`;
  const where = hit ? h("p", {class: "clip-where"}, dotted(placed, query ? mask(query) : null,
    scored ? h("span", {title: hit.raw ? mask(hit.raw) : null, text: scored}) : null))
    : at >= 0 ? h("p", {class: "clip-where", text: `Clip ${at + 1} of ${list.length} of this caption run`}) : null;
  const navBtn = (to, dirn) => h("button", {type: "button", class: "clip-step", "data-nav": dirn, disabled: !to,
    title: to ? `${dirn === "next" ? "Next" : "Previous"} ${unit} (${dirn === "next" ? "J" : "K"})` : `No ${unit} ${dirn === "next" ? "after" : "before"} this one`, "aria-keyshortcuts": dirn === "next" ? "J" : "K",
    "aria-label": `${dirn === "next" ? "Next" : "Previous"} ${unit}`, onclick: () => { if (to) clipGo(to, `[data-nav="${dirn}"]`); }},
  dirn === "next" ? "Next ›" : "‹ Previous");
  const nav = h("nav", {class: "clip-nav", "aria-label": `${cap(unit)}s`}, navBtn(prev, "prev"), navBtn(next, "next"),
    h("a", {href: back, class: "clip-back", onclick: (e) => {
      if (CLIP_OPENER && CLIP_OPENER.hash === back && history.length > 1) { e.preventDefault(); history.back(); }
    }}, backWord(back)));
  // The time line goes in the video's figure, so it shares its time scale and goes full screen with it
  const tl = d.tags && d.tags.state === "ok" ? clipTimeline(d.tags, n6, d.clip.window.s, {still: !d.files.video}) : null;
  const player = d.files.video ? camPlayer({word: "video", aria: () => `Video of clip ${n6}, ${camera}`, cap: tl}) : null;
  if (player) {
    player.show({b: "lake", key: d.files.video}, null);
    player.fig.dataset.keep = `clip|${d.files.video}`;
    followTime(tl, player.fig);
  }
  const has = c.cameras.filter((x) => x.key), hasNames = has.map((x) => indexCamName(x.camera, cams));
  const video = player ? h("div", {class: "clip-video"}, player.fig)
    : h("div", {class: "clip-novideo"}, h("p", {text: `No ${camera || "camera"} video in clip ${n6}.` +
      (has.length ? ` This clip has ${listJoin(hasNames)}.` : "")}),
    has.length ? h("button", {type: "button", class: "small", "data-show": has[0].camera,
      onclick: () => clipGo(clipHref(has[0].key, from), `[data-cam="${has[0].camera}"]`)}, `Show ${hasNames[0]}`) : null);
  // As on its card, in one button style
  const setO = from && from.dir === "search-query" ? {b: "lake", run: from, query: query || ""} : null;
  const copy = copyButton(`${d.bucket_uri}${d.files.video || c.folder}`, "Copy S3 URI", `Copy the S3 URI of clip ${n6}`);
  copy.querySelector("button").classList.replace("quiet", "small");
  const segs = c.folder.split("/").filter(Boolean);
  const ingest = CONFIG.steps.find((x) => x.id === "ingest") || CONFIG.steps[0];
  // A no-break space keeps each middot with the word before it. Copy S3 URI copies the key
  const head = pageHeader(`${c.drive}\u00a0· Clip ${n6}${camera ? `\u00a0· ${camera}` : ""}`, {label: "Clip actions",
    status: d.confidential ? confTag() : null,
    actions: [copy, hit && setO ? setButton(hit, setO) : null,
      d.example ? h("a", {href: `#/step/search/${enc(d.example)}`, class: "btn small",
        "aria-label": `Find clips similar to clip ${n6}`}, "Find similar") : null]});
  const acts = head.querySelector(".head-actions");
  if (acts) acts.classList.add("clip-acts");
  render(crumbs(["Overview", "#/"], stepCrumb(ingest), [`Drive ${c.drive}`, `#/drive/${enc(c.drive)}`],
    // as the folder pages title them
    ["Clips", `#/browse/lake/${enc(`${segs.slice(0, 3).join("/")}/`)}`],
    [String(segs[3]).replace(/^window=(\d+(?:\.\d+)?)s$/, "$1 s clips"), `#/browse/lake/${enc(window_)}`], [`Clip ${n6}`]),
  head, h("div", {class: "clip-head"}, where, nav), video, clipCams(d, from, cams, n6),
  clipCaption(d, n6), clipTags(d, n6, player ? null : tl), clipScene(d, n6), ...(o.after || []));
  const rid = d.caption && d.caption.run_id;
  // The panel has the raw scores (cosine, BM25), when the search gave them
  renderDetail(factsPanel("Clip facts", [
    ["Drive", link(`#/drive/${enc(c.drive)}`, c.drive)], ["Source", c.source], ["Vehicle", c.vehicle], ["Rig", c.rig],
    ["Camera", camera], ["Camera set", plural(c.cameras.length, "camera")],
    ["Window", `${c.window.s} s · ${c.window.start_s}–${c.window.end_s} s of the drive`],
    // A side's score is a number (a cosine can be negative), – where that side did not find it
    ["Scores", hit && /\s-?\d/.test(hit.raw || "") ? mask(hit.raw) : null]]),
  dgroup("Files", {}, kv([["Video", clipFile(d, d.files.video, "video", "Play larger", `video of clip ${n6}`)],
    ["Captions", clipFile(d, d.files.captions, "text", "Read", `captions of clip ${n6}`)],
    ["Tags", clipFile(d, d.files.tags, "text", "Read", `tags of clip ${n6}`)]])),
  factsPanel("Produced by", [["Caption run", rid ? idLink(runHref("lake", "caption", rid), rid) : null],
    ["Search", from && CLIP_FROM[from.dir] === "hits" ? idLink(runHref("lake", from.dir, from.id), from.id) : null]]));
}

export {hitGrid, hitRows, hitViews, hitWords, playable, addAll, POSTERS, clipWindowSection, clipPreview, camWords, reducedMotion,
  CAPTION_WITHHELD, HELD_BLOCKED, heldWhy, heldBlocked, heldPlans, clipHref, viewClip, clipFocus, hitChips, plusTags,
  clipTimeline, followTime, wantPoster, rolloutEvents};

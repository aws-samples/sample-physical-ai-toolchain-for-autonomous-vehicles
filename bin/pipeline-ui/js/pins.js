// Pins (#/pins): what to update, from one read of /api/pins (lib/pins.py status). The page only reads (the server
// keeps the reads 10 minutes) and gives plans to copy: it changes no pin and deploys nothing.
// Upstream: each pin's version step,
// its compare page, and its update steps (in the viewer: the pins/ line to edit, the licence record to read,
// what moves with it, the stacks, the Flywheel gate first and the deploy plans).
import {$, h, code, prose, plural, cap, sentence, dash, none, status, ext, extMark, mark} from "./dom.js";
import {api, cli} from "./api.js";
import {render, section, factsPanel, renderDetail, facts, note, nextFor, empty, crumbs, pageHeader, table,
  loading, commandsGroup, nextCmd, breakable, rememberOpener, errorBlock, fitIds} from "./parts.js";

// A commit or a sha256 shows its first 12 hex (a title holds all of it)
const pinShort = (v) => String(v ?? "").replace(/\b([0-9a-f]{12})[0-9a-f]{28,52}\b/g, "$1…");
// A table cell's commit: 7 hex, as git shortens it
const hex7 = (v) => String(v ?? "").replace(/\b([0-9a-f]{7})[0-9a-f]{5,57}\b/g, "$1…");
const pinSay = (...kids) => h("p", {class: "cmd-say"}, kids);
const hostOf = (href) => new URL(href).host;
const pinLink = (href, text) => (href ? ext(href, text, `Opens ${hostOf(href)} in a new tab`) : null);
// The new-tab mark stays on the line of the text's last word: alone on a line it reads as a stray icon.
// o.inMark: the kids hold the mark already
const pinA = (href, kids, title, o) => {
  let k = Array.isArray(kids) ? kids : [kids], mk = !(o && o.inMark);
  const i = mk ? k.findLastIndex((x) => typeof x === "string" && /\S$/.test(x)) : -1;
  if (i >= 0) {
    const s = k[i], j = s.lastIndexOf(" ") + 1;
    k = [...k.slice(0, i), s.slice(0, j), h("span", {class: "nowrap"}, s.slice(j), extMark()), ...k.slice(i + 1)];
    mk = false;
  }
  return h("a", {class: "pin-a", href, target: "_blank", rel: "noopener noreferrer",
    title: `${title ? `${title}: opens` : "Opens"} ${hostOf(href)} in a new tab`}, k, mk ? extMark() : null);
};
// A name that wraps after its _ on a narrow plate, the new-tab mark with its last part
const nameParts = (name, linked) => {
  const ps = String(name).split(/(?<=[-/_:])/);
  return [ps.slice(0, -1).flatMap((p) => [p, h("wbr")]), h("span", {class: "nowrap"}, ps.at(-1), linked ? extMark() : null)];
};
// Rows share link names (Compare): the hidden pin name gives each its own accessible name
const pinFor = (r) => h("span", {class: "sr-only", text: ` of ${r.name}`});
function pinNames(r) {
  const n = r.differs || [];
  if (!n.length) {
    return r.lamp === "caution" && !/^missing/.test(r.status) ? none("No PIN_ value: other pins/ content") : dash();
  }
  return h("span", {title: n.join("\n")}, n.slice(0, 6).map((x, i) => [i ? ", " : "", code(x)]),
    n.length > 6 ? ` and ${n.length - 6} more` : "");
}

// meta: a short line (the bar cuts a long one)
function showPanel(title, meta, ...kids) {
  const dlg = $("viewer"), body = $("viewer-body");
  if (!dlg.open) rememberOpener();
  $("viewer-title").dataset.full = title;
  $("viewer-title").textContent = title;
  $("viewer-title").title = title;
  $("viewer-title").classList.add("is-words");
  $("viewer-meta").textContent = meta || "";
  $("viewer-meta").title = meta || "";
  $("viewer-tail").hidden = true;
  const clip = $("viewer-clip");
  if (clip) clip.hidden = true;
  body.classList.remove("media");
  for (const [k, v] of [["tabindex", "0"], ["role", "region"], ["aria-label", title]]) body.setAttribute(k, v);
  body.replaceChildren(...kids.flat().filter(Boolean));
  if (!dlg.open) dlg.showModal();
  body.scrollTop = 0;
  return body;
}

// A deployed copy as S3 holds it: a PIN_ line that differs from the checkout's is marked, the checkout's value after it
async function viewCopy(r) {
  const title = r.key;
  const body = showPanel(title, `${r.stack}, ${r.region}`, loading("Reading the copy from S3…"));
  const here = () => $("viewer").open && $("viewer-title").title === title;
  let d;
  try {
    d = await api("/api/pins/copy", {n: String(r.copy)});
  } catch (e) {
    if (here()) body.replaceChildren(errorBlock("Could not read this copy.", e.message || String(e), nextFor(e.message, e.status)));
    return;
  }
  if (!here()) return;
  // The names that the copy lacks have no line: they count apart
  const differ = d.lines.filter((x) => "checkout" in x).length, absent = d.absent.length;
  const line = (x) => ("checkout" in x ? [h("mark", {class: "log-mark caution pin-diff"}, x.text,
    h("span", {class: "pin-was", text: x.checkout === null ? "  not in the checkout" : `  checkout: ${pinShort(x.checkout)}`,
      title: x.checkout === null ? "The checkout has no such pin" : `The checkout: ${x.checkout}`})), "\n"] : `${x.text}\n`);
  body.replaceChildren(
    pinSay(differ ? `${plural(differ, "line")} ${differ === 1 ? "differs" : "differ"} from the checkout's pins.env`
      : "Each line is the checkout's", absent ? `; the copy lacks ${plural(absent, "name")} of the checkout (under it).` : "."),
    h("pre", {class: "pin-env"}, d.lines.map(line)),
    absent ? note("", "Not in this copy (the checkout has them): ", d.absent.map((x, i) => [i ? ", " : "", code(x)])) : null);
  const m = body.querySelector("mark.pin-diff");
  if (m) body.scrollTop += m.getBoundingClientRect().top - body.getBoundingClientRect().top - 48;
}

function pinsDeployed(dep) {
  const info = ["The three pins.env copies in S3 against the checkout's: code/scripts/pins.env of PhysicalAiAutoBase " +
    "(its readers: the launches and the desktop), pipeline/ingest/pins.env and pipeline/search/pins.env of the data lake.",
  "A copy is stale only in pins that its readers use: the launches refuse it, and its deploy is due. A copy that " +
    "differs only in pins that its readers do not use needs no deploy (the launches print a note).",
  "View opens a copy and marks each line that differs from the checkout. This page never deploys."];
  if (dep.error) {
    return section("Deployed", {id: "pins-deployed", info},
      note("warn", sentence(dep.error), " ", prose(nextFor(dep.error))));
  }
  // A stale copy is a deploy to do (caution), not a failure. The due deploys are one next step above the table
  const word = (r) => (/^missing/.test(r.status) ? "No pins copy yet: deploy it" : cap(r.status));
  const readable = (r) => r.copy !== null && r.copy !== undefined && r.status !== "not deployed" && !/^missing/.test(r.status);
  const rows = dep.rows.map((r) => [code(r.stack), r.region, status(r.lamp, word(r)),
    [pinNames(r), r.lamp === "caution" && r.launches_stop === false ? h("span", {class: "item-note",
      text: "The launches do not stop: only the desktop reads these pins"}) : null],
    // a state that says to deploy needs no Next
    r.deploy ? (/^missing/.test(r.status) ? dash() : "Deploy due") : r.lamp === "idle" && r.status !== "not deployed" ? none("No deploy") : dash(),
    readable(r) ? h("button", {type: "button", class: "quiet", "aria-haspopup": "dialog",
      "aria-label": `View the pins.env copy of ${r.stack}`, onclick: () => viewCopy(r)}, "View") : null]);
  const due = dep.rows.filter((r) => r.deploy);
  return section("Deployed", {id: "pins-deployed", count: dep.rows.length, info},
    // a short label: the head and the ⓘ say the rest
    due.length ? nextCmd(due.length === 1 ? "The plan of the deploy that is due:" : "The plans of the deploys that are due:",
      due.flatMap((r) => [r.deploy, r.desktop])) : null,
    table(["Stack", "Region", {t: "State", cls: "lamp-col"}, {t: "Pins that differ", grow: true, cls: "wrap"},
      {t: "Next", cls: "wrap"}, {t: "", act: true}], rows, {stack: true}));
}

// --- Upstream --------------------------------------------------------------------------------------------------------
// [mark, word, title], in the table's order. A held pin is Held whatever its upstream says: it is not up to date
const UP_STATE = {
  release: ["caution", "Out of date", "A newer release than the pin's"],
  head: ["moved", "Moved", "Upstream moved past the pin, with no release to compare: a branch head, the Hub's main or a " +
    "rebuilt image tag"],
  "not-checked": ["unknown", "Not checked", "The upstream did not answer, or it is gated or private"],
  held: ["stopped", "Held", "Held at its value on purpose (pins.toml hold)"],
  current: ["ok", "Up to date", "At the upstream's newest"],
};
const UP_ORDER = Object.keys(UP_STATE);
const upState = (r) => (r.hold ? "held" : UP_STATE[r.state] ? r.state : "current");
// up.held: the held pins that pins/ names, when the upstream was not read
const upRows = (up) => [...(up.releases || []), ...(up.heads || []), ...(up.not_checked || []), ...(up.current_pins || []),
  ...(up.held || [])];
// lib/pins.py _step. A calendar version or a tag without numbers has no step
const STEP_WORD = {major: "Major", minor: "Minor", patch: "Patch"};
// A reason that starts with a host name keeps its case
const whyNot = (r) => {
  const t = String(r.status || "").replace(/^not checked: /, "");
  return /^[a-z0-9-]+(\.[a-z0-9-]+)+\b/.test(t) ? `${t}${/[.!?]$/.test(t) ? "" : "."}` : sentence(t);
};
const pinHome = (r) => r.repo || (r.kind === "image" ? r.url : null);
// The repository's owner/name, or an image's name without its registry and tag
const homeName = (r) => (r.repo ? new URL(r.repo).pathname.replace(/^\/|\/$/g, "")
  : r.kind === "image" ? String(r.pinned || "").split("@")[0].replace(/:[^/:]*$/, "").replace(/^[^/]+\.[^/]+\//, "") : null);
const pinVer = (text, title) => h("code", {class: "pin-ver", title: title || null}, breakable(text));
// a tool's 8.30.1 is its release v8.30.1
const sameVer = (a, b) => !!a && !!b && String(a).replace(/^v/, "") === String(b).replace(/^v/, "");

// A pins/ comment over several pins names the first of them, so the others show their upstream's name. A held pin
// shows its reason instead
function pinCell(r, n) {
  const home = pinHome(r), name = h("code", {class: "pin-name"}, nameParts(r.name, !!home));
  const short = r.hold ? `Held: ${r.hold}` : n && n.short ? n.short : homeName(r);
  const says = n ? (n.with ? `pins/, over ${n.with} and the pins under it: ${n.say}` : `pins/: ${n.say}`) : null;
  return [home ? pinA(home, name, `${r.name}'s upstream`, {inMark: true}) : name,
    h("span", {class: "cell-sub pin-desc", title: [r.hold ? `Held: ${r.hold}` : null, says].filter(Boolean).join("\n\n") || null},
      h("span", {class: "pin-kind", text: r.kind}), short ? ` · ${short}` : null)];
}

// [word, what it means, the Spec component that gates it, the short reason under it]
function pinAdvice(r, x, lead) {
  const st = upState(r);
  // a held pin's reason is its description: a second "Hold" is noise
  if (st === "held" || st === "current") return null;
  if (st === "not-checked") return ["Check by hand", whyNot(r)];
  // The name wraps whole after "Moves with". It breaks after its _ only when it is wider than the cell
  if (r.follows) {
    return [["Moves with ", h("span", {class: "pin-follows"}, nameParts(r.follows))],
      `${r.follows} decides it: its update steps move both`];
  }
  const g = r.gate || (x && x.gate) || (lead && lead.gate);
  const spec = g ? `${g.component} (Flywheel Spec)` : null;
  if (st === "head") return ["Read first", "Read its compare page: the pin is at no release", spec, "The pin is at no release"];
  if (g && g.overridable) return ["Gate first", "Plan its candidate and its gate; the owner approves before the deploy", spec];
  if (r.step === "major") return ["Read first", "A major version step: read the release notes", spec, "A major version step"];
  if (!r.step) {
    return ["Read first", "The versions say nothing about compatibility: read the release notes", spec, "Compatibility unknown"];
  }
  return ["Upgrade", g ? "Then check the registry: no run can override its pins" : "Its update steps", spec];
}
// The state, then what to do and the Spec component that gates it, then why to read first on its own line
function pinStateCell(r, x, lead) {
  const st = upState(r), adv = pinAdvice(r, x, lead);
  const lit = Object.assign(status(...UP_STATE[st].slice(0, 2)), {title: st === "held" && r.status ? sentence(r.status)
    : UP_STATE[st][2]});
  return [lit, adv ? h("span", {class: "cell-sub pin-advice", title: adv[1]}, h("span", {class: "sr-only", text: "Recommendation: "}),
    adv[0], adv[2] ? h("span", {class: "pin-gate", text: ` · ${adv[2]}`}) : null) : null,
  adv && adv[3] ? h("span", {class: "cell-sub pin-why", title: adv[1], text: adv[3]}) : null];
}
// A moved head has no version: HEAD, the Hub's main or a rebuilt tag. A pin at a commit names the newest release
function pinVerCell(r) {
  const st = upState(r), at = r.at || hex7(r.pinned);
  const cur = pinVer(at, String(r.pinned ?? ""));
  let to = null, sub = null;
  if (st === "release") {
    const v = pinVer(r.release);
    to = r.kind !== "image" && r.url ? pinA(r.url, v, `The release notes of ${r.release}`) : v;
    sub = [h("span", {class: r.step === "major" ? "pin-break" : null, title: r.step ? `A ${r.step} version step`
      : "The versions say nothing about compatibility (a calendar version, a tag without numbers)", text: STEP_WORD[r.step] || "Unknown"}),
    r.compare ? [" · ", pinA(r.compare, ["Compare", pinFor(r)], `${at} with ${r.release}`)] : null];
  } else if (st === "head") {
    to = pinVer(r.kind === "hf" ? "main" : r.kind === "image" ? "rebuilt" : "HEAD", `${sentence(r.status)} ${r.head || ""}`.trim());
    const page = r.compare ? pinA(r.compare, [r.release ? `Compare with ${r.release}` : "Compare", pinFor(r)],
      `The pin with ${r.release || "HEAD"}`) : r.kind === "hf" && r.url ? pinA(r.url, ["Commits", pinFor(r)], "The Hub's commits") : null;
    sub = [h("span", {title: "No version to compare: read what changed", text: "Unknown"}), page ? [" · ", page] : null];
  } else if (r.release && r.url && !sameVer(r.release, r.at)) {
    sub = pinA(r.url, ["Newest release ", r.release], `The newest release (the pin is at ${r.at || "a commit"})`);
  }
  const curL = st !== "release" && st !== "head" && sameVer(r.at, r.release) && r.url ? pinA(r.url, cur, `The release notes of ${r.at}`) : cur;
  return [h("span", {class: "pin-vers"}, curL, to ? [" ", h("span", {class: "pin-to"}, h("span", {"aria-hidden": "true", text: "→\u00a0"}),
    h("span", {class: "sr-only", text: " to "}), to)] : null), sub ? h("span", {class: "cell-sub"}, sub) : null];
}

// The pages of a row in the update steps
function pinPages(r) {
  const st = upState(r);
  const links = [st === "release" && r.kind !== "image" ? pinLink(r.url, "Release notes") : null,
    r.compare ? pinLink(r.compare, r.release && st === "head" ? `Compare with ${r.release}` : "Compare") : null,
    r.kind === "hf" && r.url ? pinLink(r.url, "Commits") : null,
    pinLink(pinHome(r), r.kind === "hf" ? "Hub page" : r.kind === "image" ? "Registry" : "Repository")].filter(Boolean);
  return links.length ? h("p", {class: "pin-pages"}, links) : null;
}
const pinEdit = (r, to) => pinSay("Edit ", code(r.source || "pins/"), ` (${r.name}): `, code(r.at || pinShort(r.pinned)), " → ", to, ".");
// The pins/ comment whole (the table shows its first sentence)
const pinSaid = (n) => (n ? [["Its pins/ comment", n.with ? [prose(n.say), h("span", {class: "item-note", text: `Over ${n.with} and the pins under it`})]
  : prose(n.say)]] : []);
const saidFacts = (n) => (n ? facts(pinSaid(n)) : null);

// A pin that moves with another gets the other's steps
function pinSteps(r, x, lead, n) {
  const show = cli(`pins show ${r.name}`);
  const title = `Update ${r.name}`;
  const st = upState(r), at = r.at || pinShort(r.pinned);
  if (st === "release" && (x || lead)) {
    return showPanel(title, `${at} → ${r.release}`, pinPages(r), pinEdit(r, code(r.release)),
      r.follows ? pinSay(code(r.name), " moves with ", code(r.follows), ": these are the steps of ", code(r.follows), ".") : null,
      pinRecommendedBody(x || lead, pinSaid(n)));
  }
  if (st === "head") {
    return showPanel(title, `${at} → ${r.kind === "hf" ? "main" : r.kind === "image" ? "rebuilt" : "HEAD"}`, pinPages(r),
      pinSay(r.release ? `A release exists (${r.release}): its compare page says whether it is ahead of the pin. ` : "",
        "Read what changed first."), pinEdit(r, "the commit that you choose"), saidFacts(n),
      r.gate ? nextCmd(gateSay(r.gate), r.gate.commands) : null,
      nextCmd("The upgrade steps of its kind:", r.show || show));
  }
  return showPanel(title, "Not checked", pinSay(whyNot(r), " Look it up on its page, then follow the steps of its kind."),
    pinPages(r), pinEdit(r, "the value that you choose"), saidFacts(n), nextCmd("The upgrade steps of its kind:", show));
}

// Kept across the page's reloads
let PIN_FILTER = {up: "all", sec: "all", fold: false};

function pinsUpstream(up, rec, notes, tools) {
  const info = ["The git, Hugging Face, tool and image pins against their upstream's newest: one git ls-remote of each " +
    "repository (its release tags and HEAD), the Hub's main commit and each image registry's tags.",
  "A pin's name opens its upstream; a new version opens its release notes. Under the versions: the step, read from " +
    "the version numbers (major, minor or patch; a major step may break; read the release notes of any step). A moved " +
    "branch head, Hub main or image tag, or a calendar version, names no step: read its compare page or its commits first.",
  "Update steps: the pins/ line to edit, the licence record to read, what moves with it, the stacks, the gate first " +
    "when a component of your Flywheel Spec holds the pin, and the plans to copy. This page never deploys.",
  "Held: kept at its value on purpose (pins.toml hold), not counted as up to date. Not checked: the upstream did not " +
    "answer, or it is gated or private; the reason is above its rows. The pins that are up to date are one closed " +
    "group at the end." +
    `${up.no_lookup ? ` ${plural(up.no_lookup, "pin")} more have no lookup (the vendor's page).` : ""} ` +
    "Dependabot opens the pull requests of the public images, pip and npm pins."];
  const byName = new Map((rec || []).map((x) => [x.name, x]));
  // The table's order: by state, the rows that are not checked by their reason, then as lib lists them
  const why = new Map();
  const rank = (r) => (upState(r) === "not-checked" ? why.get(whyNot(r)) ?? why.set(whyNot(r), why.size).get(whyNot(r)) : 0);
  const all = upRows(up).map((r, i) => [r, i, rank(r)])
    .sort((a, b) => UP_ORDER.indexOf(upState(a[0])) - UP_ORDER.indexOf(upState(b[0])) || a[2] - b[2] || a[1] - b[1])
    .map(([r]) => r);
  const off = up.error ? note("warn", sentence(up.error), " It reads git ls-remote (github.com), huggingface.co and the image " +
    "registries.") : null;
  if (!all.length) return section("Upstream", {id: "pins-upstream", info, tools}, off);
  const rows = all.map((r) => {
    const st = upState(r), x = byName.get(r.name), lead = r.follows ? byName.get(r.follows) : null;
    const steps = st === "release" ? !!(x || lead) : st === "head" || st === "not-checked";
    return [pinCell(r, notes[r.name]), pinStateCell(r, x, lead), pinVerCell(r),
      steps ? h("button", {type: "button", class: "quiet", "aria-haspopup": "dialog", "aria-label": `Update steps of ${r.name}`,
        onclick: () => pinSteps(r, x, lead, notes[r.name])}, "Update steps") : null];
  });
  const t = table([{t: "Pin", grow: true, cls: "wrap"}, {t: "State", cls: "lamp-col pin-st wrap"},
    {t: "Current → new", cls: "pin-v"}, {t: "", act: true}], rows, {stack: "over"});
  t.classList.add("pin-up");
  const trs = [...t.querySelectorAll("tbody > tr")];
  trs.forEach((tr, i) => { tr.dataset.state = upState(all[i]); });
  // One group row says each reason once
  let last = null;
  trs.forEach((tr, i) => {
    if (upState(all[i]) !== "not-checked" || whyNot(all[i]) === last) return;
    last = whyNot(all[i]);
    tr.before(h("tr", {class: "pin-group", "data-state": "not-checked"}, h("th", {scope: "rowgroup", colspan: 4},
      h("span", {class: "pin-group-word", text: "Not checked: "}), last)));
  });
  // Up to date rows close at the end: the table shows what needs a look first
  const cur = trs.filter((tr) => tr.dataset.state === "current");
  if (cur.length) {
    const sec = () => $("pins-upstream");
    const btn = h("button", {type: "button", class: "quiet pin-fold", "aria-expanded": String(PIN_FILTER.fold),
      onclick: () => {
        PIN_FILTER.fold = !PIN_FILTER.fold;
        btn.setAttribute("aria-expanded", String(PIN_FILTER.fold));
        for (const tr of cur) tr.hidden = !PIN_FILTER.fold;
        if (sec()) fitIds(sec());
      }}, h("span", {text: "Up to date"}), h("span", {class: "count", text: String(cur.length)}));
    for (const tr of cur) tr.dataset.fold = "1";
    cur[0].before(h("tr", {class: "pin-group pin-fold-row", "data-state": "current"},
      h("th", {scope: "rowgroup", colspan: 4}, btn)));
  }
  return section("Upstream", {id: "pins-upstream", info, tools}, off, t);
}

// Plans first when a run can override the component's pins, else the registry check
const gateSay = (g) => (g.overridable ? pinSay(status("caution", "Gate first"), ` A pin of the component ${g.component} of ` +
  "your Flywheel Spec: commit the change on a branch, then plan its candidate and its gate. The owner approves before " +
  "the deploy.") : pinSay(`After the deploy, check the registry: ${g.component} is a component of your ` +
  "Flywheel Spec, and no run can override its pins."));

function pinRecommendedBody(r, said) {
  return h("div", {class: "pin-rel-body"},
    facts([...(said || []), ["Licence", prose(sentence(r.licence))],
      ["Moves with it", (r.with || []).map((w) => h("div", {}, code(w.name), `: its value at ${r.release} (${w.source} says what ` +
        "it is)"))],
      ["Stacks", r.stacks.length ? r.stacks.join(", ") : none("None: only the CI workflows read it")]]),
    r.gate ? nextCmd(gateSay(r.gate), r.gate.commands) : null,
    r.deploy.length ? nextCmd("Then deploy. This page never deploys:",
      [...r.deploy, r.desktop, r.cache]) : pinSay("No deploy: only the CI workflows read it."),
    nextCmd("The upgrade steps of its kind:", r.show));
}

// An accepted finding (.trivyignore.yaml) is a risk taken until a date, not a healthy state: a neutral lamp. After its
// end the scan reports it again: the scan's negative verdict, not a job that failed
const SEC_STATE = {"expires soon": ["caution", "Expires soon"], expired: ["negative", "Expired"],
  "no end": ["caution", "No end date"]};
const secState = (r) => (r.state === "accepted" ? ["idle", "Accepted"]
  : SEC_STATE[r.state] || ["unknown", cap(String(r.state))]);
// The two states of the Security filter
const secKind = (r) => (r.state === "expired" ? "open" : "accepted");
const advisory = (id) => (/^CVE-\d{4}-\d+$/.test(id) ? `https://nvd.nist.gov/vuln/detail/${id}`
  : /^GHSA(-[23456789cfghjmpqrvwx]{4}){3}$/.test(id) ? `https://github.com/advisories/${id}` : null);
// lib/pins.py security pages in words, then the file
const PAGE_WORD = {"docs/pinned-dependencies.md#known-vulnerabilities": "Known vulnerabilities, in the pinned-dependencies guide"};
const pageSay = (x) => (PAGE_WORD[x] ? [PAGE_WORD[x], " (", code(x.split("#")[0]), ")"] : code(x));
function pinsSecurity(sec, tools) {
  if (!sec) return null;
  const acc = sec.accepted || [];
  const rows = acc.map((r) => [[code(r.id), " ", pinLink(advisory(r.id), ["Advisory", h("span", {class: "sr-only", text: ` of ${r.id}`})])],
    r.expired_at ? r.expired_at : none("None"),
    r.days_left === null || r.days_left === undefined ? dash() : r.days_left < 0 ? `${-r.days_left} d ago` : `${r.days_left} d`,
    status(...secState(r))]);
  const pages = sec.pages || [];
  const t = rows.length ? table([{t: "Finding", grow: true}, "Accepted until", {t: "Left", num: true}, {t: "State", cls: "lamp-col"}],
    rows, {stack: true}) : empty("No accepted finding: the scan reports every finding.");
  if (rows.length) t.querySelectorAll("tbody > tr").forEach((tr, i) => { tr.dataset.state = secKind(acc[i]); });
  // The head's filter counts the findings: the section has no count of its own
  return section("Security", {id: "pins-security", tools, info: ["Findings of the vulnerability scan that " +
    "are accepted until a date, each with its planned fix in .trivyignore.yaml. Expires soon: 60 days or fewer are " +
    "left. After the date the scan reports the finding again (Expired).",
  ...(pages.length ? [h("p", {}, "How to triage a finding: ", pages.map((x, i) => [i ? " and " : "", pageSay(x)]), ".")] : [])]},
  sec.error ? note("warn", sentence(sec.error)) : null, t);
}

// All hides the closed Up to date group's rows, not its head row. A state shows its own rows, also in the closed
// group, without the group's head row
const rowHidden = (state, inFold, foldRow, k, open) => (k !== "all" ? state !== k || foldRow : inFold && !open);
// A section head's filter: its table's rows by state. A count of none cannot be chosen and has no mark
function filterGroup(label, key, tableId, items) {
  const pick = (k) => {
    PIN_FILTER[key] = k;
    for (const b of group.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.k === k));
    const sec = $(tableId);
    if (!sec) return;
    for (const tr of sec.querySelectorAll("tbody > tr")) {
      tr.hidden = rowHidden(tr.dataset.state, !!tr.dataset.fold, tr.classList.contains("pin-fold-row"), k, PIN_FILTER.fold);
    }
    fitIds(sec);
  };
  const inner = (kind, word, n, extra) => [kind && n ? mark(kind) : null, h("span", {text: word}),
    h("span", {class: "ov-n", text: String(n)}), extra ? h("span", {class: "pin-n-extra", text: extra}) : null];
  // A state with no row is a count, not a filter. So is the only state with rows: it would show every row
  const lone = items.filter(([k, , , n]) => k !== "all" && n).length < 2;
  const btn = ([k, kind, word, n, title, extra]) => ((k !== "all" && !n) || lone ? h("span", {class: n ? "pin-n" : "pin-n-none", title: title || null},
    inner(kind, word, n, extra)) : h("button", {type: "button", class: "quiet", "data-k": k,
    "aria-pressed": String(PIN_FILTER[key] === k), title: title || null,
    onclick: (e) => {
      pick(PIN_FILTER[key] === k ? "all" : k);
      const sec = $(tableId);
      if (sec && e.isTrusted && sec.getBoundingClientRect().top > innerHeight - 80) sec.scrollIntoView({block: "start"});
    }}, inner(kind, word, n, extra)));
  const group = h("span", {class: "view-toggle ov-filter", role: "group", "aria-label": `Show the ${label.toLowerCase()} rows that are`},
    items.map(btn));
  // a choice whose rows went on a refresh shows every row
  if (!items.some(([k, , , n]) => k === PIN_FILTER[key] && (k === "all" || n))) PIN_FILTER[key] = "all";
  for (const b of group.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.k === PIN_FILTER[key]));
  return [group, () => pick(PIN_FILTER[key])];
}
function upFilter(up) {
  const all = upRows(up);
  if (!all.length) return [null, () => {}];
  const n = (k) => all.filter((r) => upState(r) === k).length;
  // Without the upstream only the held pins are rows: All would be the same rows
  const ks = up.error ? ["held"] : UP_ORDER;
  return filterGroup("Upstream", "up", "pins-upstream", [...(up.error ? [] : [["all", null, "All", all.length]]),
    ...ks.map((k) => [k, UP_STATE[k][0], UP_STATE[k][1], n(k), UP_STATE[k][2]])]);
}
function secFilter(sec) {
  const acc = (sec && sec.accepted) || [];
  if (!acc.length) return [null, () => {}];
  const open = acc.filter((r) => secKind(r) === "open"), kept = acc.filter((r) => secKind(r) === "accepted");
  const ends = kept.map((r) => r.expired_at).filter(Boolean).sort();
  return filterGroup("Security", "sec", "pins-security", [
    ["open", "negative", "Known issues", open.length, "Accepted findings past their end: the scan reports them again"],
    ["accepted", "idle", "Accepted", kept.length, "Suppressed in .trivyignore.yaml until a date",
      ends.length ? `until ${ends[0]}` : null]]);
}

function pinsDependabot(db) {
  const eco = [...new Set([...Object.keys(db.pins), ...db.blocks.map((b) => b.ecosystem)])];
  const rows = eco.map((e) => {
    const dirs = db.blocks.filter((b) => b.ecosystem === e).flatMap((b) => b.directories);
    return [code(e), db.pins[e] ? String(db.pins[e]) : dash(), dirs.length ? h("span", {title: dirs.join("\n"),
      text: dirs.slice(0, 4).join(", ") + (dirs.length > 4 ? ` and ${dirs.length - 4} more` : "")}) : none("No block")];
  });
  // Dependabot's part is its own tool's: closed under one line
  return h("details", {class: "disclosure", id: "pins-dependabot", "data-key": "pins-dependabot"},
    h("summary", {text: "Dependabot: the image, pip and npm pins"}),
    section("Dependabot", {info: "Dependabot opens a pull request for each image, pip and " +
      "npm pin that has a newer version, over the directories of .github/dependabot.yml."},
    note("", prose(sentence(db.note.replace(/`/g, "")))), db.error ? note("warn", sentence(db.error)) : null,
    table(["Ecosystem", {t: "Pins", num: true}, {t: "Directories", rest: true, cls: "soft"}], rows)));
}

// The page's state in words; the heads of Upstream and Security count and filter. A deploy to do is a caution (red is for
// something broken); copies that do not read are unknown; an expired acceptance is the scan's negative verdict. Up to
// date only when every pin was read and none moved: else the lamp names what is left
function pinsLamp(d) {
  const dep = d.deployed, up = d.upstream, all = upRows(up);
  const acc = (d.security && d.security.accepted) || [];
  const expired = acc.filter((x) => x.state === "expired").length, soon = acc.filter((x) => x.state === "expires soon").length;
  const n = (k) => all.filter((r) => upState(r) === k).length;
  if (dep.stale) return dep.error ? status("unknown", "Deployed copies not read") : status("caution", "A deploy is due");
  if (expired) return status("negative", expired === 1 ? "An accepted finding expired" : "Accepted findings expired");
  if (d.recommended.length) return status("caution", "Out of date");
  if (soon) return status("caution", soon === 1 ? "An accepted finding expires soon" : "Accepted findings expire soon");
  if (up.error) return status("idle", "Upstream not checked");
  if (n("head")) return status("moved", "Upstream moved");
  if (n("not-checked")) return status("unknown", "Not every pin checked");
  return status("ok", "Up to date");
}

async function viewPins(refresh) {
  const wait = $("view").querySelector(".loading");
  if (wait) wait.replaceWith(loading("Reading the deployed copies and every upstream. The first read can take a minute…"));
  const d = await api("/api/pins", refresh === true ? {refresh: "1"} : {});
  const dep = d.deployed, up = d.upstream;
  const [upF, applyUp] = upFilter(up), [secF, applySec] = secFilter(d.security);
  const secs = [pinsDeployed(dep), pinsUpstream(up, d.recommended, d.notes || {}, upF), pinsSecurity(d.security, secF),
    pinsDependabot(d.dependabot)];
  render(crumbs(["Overview", "#/"], ["Pins"]), pageHeader("Pins", {status: pinsLamp(d)}),
    d.spec_error ? note("warn", `The Flywheel Spec does not read (${d.spec_error}), so no gate is shown.`) : null, ...secs);
  applyUp();
  applySec();
  // The page's reads, its due deploys and the scan: each upgrade and moved head's gate keep their lines in the update
  // steps, so the panel does not list them a second time
  const say1 = (say, cmds) => cmds.filter(Boolean).map((c, i) => [i ? null : say, c]);
  renderDetail(commandsGroup([...d.commands, d.spec_error ? cli("flywheel registry check") : null,
    dep.error ? null : dep.rows.filter((r) => r.deploy).map((r) => say1(`Deploy ${r.stack}: its copy is due`, [r.deploy, r.desktop])),
    say1("Get Trivy, then scan the pins", (d.security && d.security.scan) || [])]),
  factsPanel("Pin facts", [["Values", code("pins/")], ["Deployed", "3 pins.env copies in S3"],
    ["Upstream", "git ls-remote (github.com), huggingface.co and the image registries"], ["Kept", "10 minutes: Refresh reads again"]]));
}

export {viewPins};

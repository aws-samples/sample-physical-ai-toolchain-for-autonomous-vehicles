// Agent guard (#/agent): reads /api/agent (lib/agent_profile.py), local files only. It writes nothing: the guard denies
// --yes to agents, so the profile changes only with `pai agent … --yes` in the operator's terminal.
import {h, mask, plural, cap, none, status, utcCell, code, prose, okTime} from "./dom.js";
import {api, cli} from "./api.js";
import {render, section, dgroup, renderDetail, facts, crumbs, pageHeader, table, copyCmd, copyButton, commandsGroup,
  clampBox, codeSpans} from "./parts.js";

// A Map, so a logged word such as constructor is not a key
const DECISION = new Map([["allow", ["ok", "Allowed"]], ["ask", ["caution", "Asked you"]], ["deny", ["stopped", "Denied"]]]);
// In ask mode an ask is normal (quiet). In auto mode the profile did not allow it (caution)
const decisionMark = (d, mode) => (d === "ask" && mode === "ask" ? status("idle", "Asked you")
  : status(...(DECISION.get(d) || ["unknown", cap(String(d || "unknown"))])));
// The same answers in a row (an agent that retries) fold into one row with a count and the newest time
const foldRuns = (rows) => rows.reduce((out, r) => {
  const last = out[out.length - 1];
  const same = last && ["command", "decision", "mode", "why", "session_id"].every((k) => (last.r[k] || "") === (r[k] || ""));
  if (same) last.n += 1; else out.push({r, n: 1});
  return out;
}, []);
// Wraps only between words: a break inside --clip-id reads as two flags
const cmdWords = (s) => String(s).split(" ").flatMap((w, i) => [i ? " " : "", h("span", {class: "nowrap", text: w})]);
// A logged command shows 3 lines, then Show all: a prompt can be thousands of characters. Each Show all names its
// row's time to the second, and its place among rows of that second, so a screen reader tells them apart
const cmdName = (at) => (okTime(at) ? `the command of ${new Date(at).toISOString().slice(0, 19).replace("T", " ")} UTC`
  : "the command");
const cmdNames = (rows) => {
  const names = rows.map((r) => cmdName(r.time));
  const all = new Map(), seen = new Map();
  for (const n of names) all.set(n, (all.get(n) || 0) + 1);
  return names.map((n) => {
    if (all.get(n) < 2) return n;
    seen.set(n, (seen.get(n) || 0) + 1);
    return `${n}, ${seen.get(n)} of ${all.get(n)}`;
  });
};
const auditCmd = (s, name) => {
  const box = clampBox(s, {mono: true, kids: cmdWords(s), name});
  box.firstElementChild.classList.add("ag-cmd");
  return box;
};
const hours = (x) => (Number.isFinite(x) ? `${+x.toFixed(2)} h` : "—");
// sid: the session ID to show (8 characters in the line, the whole ID in the title)
const auditLine = (r, sid) => [`${r.mode || "?"} mode`, sid ? `session ${sid}` : "no session", r.region,
  r.src_region && r.src_region !== r.region ? `source region ${r.src_region}` : null].filter(Boolean).join(" · ");

// --- The reference parts: Modes and Start an agent ---
const purpose = (text) => h("p", {class: "ag-purpose"}, prose(text));
// The values of PAI_AGENT_GUARD (docs/design/agent-autonomy.md D1-D6)
const MODES = [
  ["on", "Denies every run command with --yes, every secret command and every human gate. Reads and plans run."],
  ["ask", "Asks you in Claude Code's prompt before each run command with --yes that stands alone on its line, in " +
    "permission mode default, acceptEdits or auto. In any other permission mode it denies."],
  ["auto", "Starts a command of the profile alone, in its regions and within the session's budget, from a clean " +
    "checkout on origin/main (permission mode default or auto). When .env sets AWS_PROFILE, the agent must start with " +
    "the same AWS_PROFILE: without it, no command starts alone. Any other start gets the profile's otherwise: the " +
    "guard asks you in Claude Code, or denies. Codex denies a start that needs a prompt."],
  ["off", "Denies nothing and says what a denied call would have done. Only for a change to the guard itself: start " +
    "the agent with PAI_AGENT_GUARD=off."]];
function modesPart(d) {
  const never = d.never || [];
  return section("Modes", {id: "ag-modes"},
    purpose("The value of PAI_AGENT_GUARD in the environment that the agent starts with selects the mode; unset, or a " +
      "value that is not a mode, gives on. A variable set inside a command does nothing."),
    table(["Mode", {t: "What the guard does", rest: true}],
      MODES.map(([m, what]) => [code(m), h("span", {}, prose(what))]), {stack: true}),
    h("p", {class: "ag-text"}, "In ask and auto, only a run command with ", code("--yes"), " alone on its line can get " +
      "a prompt or start alone, and only off the developer desktop. Every other call that the guard denies stays " +
      "denied. Claude Code's permission mode ", code("bypassPermissions"), " is not a guard mode: the guard still denies."),
    // The guard's NEVER table: [command words, reason]
    never.length ? h("details", {class: "disclosure ag-never", "data-key": "ag-never"},
      h("summary", {}, h("span", {class: "record-title", text: "Run commands that stay denied in ask and auto"}),
        h("span", {class: "count", text: String(never.length)})),
      table(["Command", {t: "Why", rest: true}], never.map(([c, why]) => [code(cli(c)), h("span", {}, prose(cap(why)))]), {stack: true})) : null);
}
// In auto mode the guard fails every start unless the agent starts with the AWS_PROFILE of .env
// (tools/agent_autonomy.py dotenv_account). So each line sets that profile, else the UI's.
const startProfile = (d) => d.dotenv_profile || d.aws_profile || null;
const startLines = (p) => {
  const env = p ? `AWS_PROFILE=${p} ` : "";
  const auto = env || "AWS_PROFILE=<profile> ";   // neither known: startPart says what goes there
  return {claude: [["auto", `${auto}PAI_AGENT_GUARD=auto claude`], ["ask", `${env}PAI_AGENT_GUARD=ask claude`],
    ["on", `${env}claude`]], codex: [["auto", `${auto}PAI_AGENT_GUARD=auto codex`], ["on", `${env}codex`]],
    kiro: `${env}kiro-cli chat`};
};
// The first prompt, and the line that auto mode adds
const firstPrompt = () => `Use the pai skill and read AGENTS.md. Check the setup with ${cli("setup")} and ${cli("preflight")}, ` +
  "and tell me what is missing. Run only reads and plans. For a start, show me its plan and its start it: line, then " +
  "wait for my go.";
const autoPrompt = () => `You may start the commands of the guard profile (${cli("agent profile")}) alone; for any other ` +
  "start, show me its plan and wait.";
const promptBlock = (text, what) => h("div", {class: "ag-prompt"}, h("p", {text}), copyButton(text, "Copy", `Copy ${what}`));
// A wrap breaks only after a VAR=value: the agent's own words (kiro-cli chat) stay on one line
function startLine(x) {
  const box = copyCmd(x, {raw: true});
  const words = [...box.querySelectorAll("code > .tok")].filter((t) => !t.textContent.includes("="));
  if (words.length > 1) {
    const together = h("span", {class: "nowrap"});
    words[0].before(together);
    for (let n = words[0], last = words[words.length - 1]; n;) {
      const next = n.nextSibling;
      together.append(n);
      n = n === last ? null : next;
    }
  }
  return box;
}
function startPart(d) {
  const p = startProfile(d), s = startLines(p);
  const why = d.dotenv_profile ? "Each line sets the AWS_PROFILE of .env: auto mode starts nothing alone unless the " +
    `agent starts with that profile.${d.aws_profile && d.aws_profile !== d.dotenv_profile ? " This UI runs with another profile." : ""}`
    : p ? "Each line sets the AWS_PROFILE of this UI, so that the agent uses the same account."
      : "This UI knows no AWS profile. For auto mode, give AWS_PROFILE the value that .env sets: without it, no " +
        "command starts alone. When .env sets none, leave AWS_PROFILE out of the line.";
  const lines = (...xs) => h("div", {class: "ag-lines"}, ...xs);
  const modeLines = (items) => lines(items.map(([m, x]) =>
    h("div", {class: "ag-line"}, h("code", {class: "ag-key", text: m}), startLine(x))));
  return section("Start an agent", {id: "ag-start",
    info: "The guard is a hook in the project's settings."},
  purpose(`Run the agent's line in the repository root.${why ? ` ${why}` : ""}`),
  table(["Agent", "Start command", {t: "In ask and auto", rest: true}], [
    ["Claude Code", modeLines(s.claude),
      h("span", {}, prose("`ask` asks you before each start; `auto` starts the profile's commands alone."))],
    ["Codex", modeLines(s.codex), "Auto starts commands covered by the profile. A start that needs a prompt is denied."],
    ["Kiro CLI", lines(startLine(s.kiro)), "Blocks as in mode on."]], {stack: true}),
  h("h3", {text: "First start"}),
  h("ol", {class: "ag-steps"},
    h("li", {}, h("p", {}, "Trust the project when the agent asks: the guard runs only in a trusted project, and in " +
      "Kiro CLI only with its V3 engine. In Claude Code and Codex, ", code("/hooks"), " lists it.")),
    h("li", {}, h("p", {class: "cmd-say", text: "Give the agent this prompt:"}), promptBlock(firstPrompt(), "the prompt"),
      h("p", {class: "cmd-say", text: "In auto mode, add:"}), promptBlock(autoPrompt(), "the auto mode line"))));
}
// The worked example's steps: [say, plan line]
const exampleSteps = (s) => [
  [`Allow 4 Cosmos (Transfer 2.5) starts a session in ${s.regions.join(" and ")}, 2 job-hours each.`, s.allow[0]],
  ["Allow 10 run stops a session. A stop counts no job-hours.", s.allow[1]],
  ["Set the session budget to 12 job-hours, and ask you for any other start.", s.set],
  ["Check what the guard reads.", s.check]];
// The change lines, then the worked example (open while no profile is in use)
function changePart(d) {
  const s = d.setup;
  const says = ["Add or change a command.", "Remove a command.", "Set the session budget and the answer for any other start."];
  return [h("h3", {text: "Change the profile"}),
    h("p", {class: "ag-text"}, "Each line prints its plan and writes nothing. Run it in your own terminal with ",
      code("--yes"), " added: the guard denies ", code("--yes"), " to agents in every mode."),
    h("ul", {class: "ag-steps ag-cmds"}, d.writes.map((c, i) => h("li", {}, says[i] ? h("p", {class: "cmd-say", text: says[i]}) : null,
      copyCmd(c)))),
    h("details", {class: "disclosure ag-example", id: "ag-setup", "data-key": "ag-setup", open: d.valid ? null : true},
      h("summary", {}, h("span", {class: "record-title", text: `Example: Cosmos (Transfer 2.5) runs in ${s.regions.join(" and ")}`})),
      h("ol", {class: "ag-steps"}, exampleSteps(s).map(([say, c]) => h("li", {}, h("p", {class: "cmd-say", text: say}), copyCmd(c)))),
      h("p", {class: "ag-text"}, "With this profile, auto mode starts ", h("code", {}, cmdWords(`${s.start} --yes`)), " alone up to 4 " +
        "times a session (8 of the 12 job-hours), and stops runs. Any other start asks you."),
      h("details", {class: "chart-table"}, h("summary", {text: "The profile that these lines write"}),
        h("pre", {class: "ag-profile", text: JSON.stringify(s.profile, null, 2)})))];
}

// --- What the page masks until Show full commands ---
// The log holds what an agent typed, and the page is often on a shared screen. Show full commands lives in memory
// only, so a reload masks again
// The user name is the part to hide
const HOME_DIR = String.raw`~(?=/)|/(?:Users|home)/[^/\s'"]+`;
const TMP_DIR = String.raw`(?:/private)?/tmp|(?:/private)?/var/folders`;
// shlex.join (the audit log's command) quotes a word with a space whole, its flag too: '--profile=prod one'
const PROFILE_QUOTED_RE = /(['"])(--profile=|AWS_PROFILE=)([^'"]*)\1/g;
const PROFILE_RE = /(--profile[= ]|\bAWS_PROFILE=)('[^']*'|"[^"]*"|[^\s'"]+)/g;
const PATH_HIDE = [
  [new RegExp(String.raw`(['"])(?:${HOME_DIR})(?:/[^'"]*)?\1`, "g"), "$1~/…$1"],
  [new RegExp(String.raw`(['"])(?:${TMP_DIR})/[^'"]*\1`, "g"), "$1<tmp>/…$1"],
  [new RegExp(String.raw`(^|[\s=(])(?:${HOME_DIR})(?:/[^\s'"]*)?(?=$|[\s'"])`, "g"), "$1~/…"],
  [new RegExp(String.raw`(^|[\s=(])(?:${TMP_DIR})/[^\s'"]+`, "g"), "$1<tmp>/…"]];
const hidePaths = (s) => PATH_HIDE.reduce((t, [re, to]) => t.replace(re, to), String(s ?? ""));
const unquote = (v) => v.replace(/^(['"])(.*)\1$/, "$2");
const maskCmd = (s, full) => (full ? String(s ?? "")
  : hidePaths(String(s ?? "").replace(PROFILE_QUOTED_RE, "$1$2…$1").replace(PROFILE_RE, "$1…")));
// A reason masks a profile value only when its command names that profile: a reason can name the flag alone. In a
// sentence the value also ends at ":", ",", ";" or ")"
const PROFILE_SAY_RE = /(--profile[= ]|\bAWS_PROFILE=)('[^']*'|"[^"]*"|[^\s'":,;)]+)/g;
const maskWhy = (why, cmd, full) => {
  if (full) return String(why ?? "");
  const c = String(cmd ?? "");
  const names = new Set([...[...c.matchAll(PROFILE_QUOTED_RE)].map((m) => m[3]),
    ...[...c.matchAll(PROFILE_RE)].map((m) => unquote(m[2]))].filter(Boolean));
  return hidePaths(String(why ?? "")
    .replace(PROFILE_QUOTED_RE, (m, q, f, v) => (names.has(v) ? `${q}${f}…${q}` : m))
    .replace(PROFILE_SAY_RE, (m, f, v) => (names.has(unquote(v)) ? `${f}…` : m)));
};
let fullCmds = false;

// --- What the auto mode's newest answers say (the page's head) ---
// The newest 20 auto-mode answers of the audit log (oldest first in the log). held: the newest one, when the
// clean-checkout rule held it back in Claude Code's permission mode default or auto (the profile's otherwise: ask, or
// deny by default), with its mode and the cause that its why names; allAsk: at least 3, and every one asked because of the permission mode
// (another mode than default, or auto before the clean-checkout rule: its why names "permission mode default") or
// because of the checkout. An unlisted command, a region or a used-up budget is not the permission mode
function autoAnswers(audit, valid) {
  const autoRows = (audit || []).slice().reverse().filter((r) => r.mode === "auto").slice(0, 20);
  const why = (r) => String(r.why || "");
  const held = (r) => (r.decision === "ask" || r.decision === "deny")
    && (r.permission_mode === "default" || r.permission_mode === "auto") && /clean checkout/.test(why(r));
  const modeAsk = (r) => r.decision === "ask" && typeof r.permission_mode === "string" && r.permission_mode
    && r.permission_mode !== "default" && (r.permission_mode !== "auto" || /permission mode default/.test(why(r)));
  const allAsk = !!valid && autoRows.length >= 3 && autoRows.every((r) => modeAsk(r) || held(r));
  const top = !!valid && autoRows.length && held(autoRows[0]) ? autoRows[0] : null;
  const cause = top ? (why(top).split(/origin\/main, and /)[1] || "").replace(/\.$/, "") : "";
  return {n: autoRows.length, allAsk, held: top ? {decision: top.decision, mode: top.permission_mode, cause} : null};
}
// --- The page ---

function agentPage(d) {
  const p = d.profile, allow = (p && p.allow) || [], max = p ? p.max_job_hours : null;
  // No file at all; any other invalid case is a profile that exists but that the guard refuses (its mode, a link, a rule)
  const noFile = !d.valid && d.profile === null && /^there is no profile/.test(d.error || "");
  // What the guard just did comes first: the newest answers (autoAnswers)
  const rows = (d.audit || []).slice().reverse();
  const {n, allAsk, held} = autoAnswers(d.audit, d.valid);
  const head = held ? status("caution", "Auto mode held back: the checkout is not clean")
    : allAsk ? status("caution", `All ${n} auto-mode answers asked you`)
      : d.valid ? status("ok", "Auto mode profile in use")
        // A profile that the guard refuses is a file to fix, not a job that failed: the caution mark
        : noFile ? status("idle", "No auto mode profile") : status("caution", "Profile not used");
  // The head's line says only what to fix (a profile in use needs none: its section says what it allows). A local
  // commit is not enough: HEAD must be on origin/main, so the change has to be merged first
  const context = held ? `In permission mode ${held.mode} the checkout is not clean on origin/main` +
    `${held.cause ? ` (${mask(maskWhy(held.cause, "", fullCmds))})` : ""}, so the guard ` +
    `${held.decision === "deny" ? "denied each start" : "asked you"}. Merge the change, or start the agent in a clean ` +
    "checkout on origin/main."
    : allAsk ? "The agent ran in a permission mode in which auto mode starts nothing alone. Start Claude Code in " +
    "permission mode default or auto, from a clean checkout on origin/main."
    : d.valid ? null
    : `${cap(mask(maskWhy(d.error || "the profile cannot be read", "", fullCmds)))}, so auto mode answers as mode on: ` +
      "it denies every run command with --yes.";
  // The allow-list folds to one line: how many commands and where (the session budget is Budget's)
  const regions = [...new Set(allow.flatMap((e) => e.regions || []))];
  const allowLine = `${plural(allow.length, "command")}${regions.length ? ` · ${regions.join(", ")}` : ""}`;
  const otherwise = p && p.otherwise === "ask" ? "the guard asks you" : "the guard denies it";
  // The checks of a start that auto mode allows (tools/agent_autonomy.py _auto_check), in the order that a person
  // fixes them; a --types outside the stage's tested types asks whatever otherwise says (job-hours price only those)
  const checks = [
    "The agent runs in permission mode default or auto, from a clean checkout on origin/main: no changed tracked " +
      "file, no untracked file in the code folders, HEAD on origin/main.",
    "The command is listed here, and it stands alone on its line, as the plan's `start it:` line prints it.",
    "--region and --src-region are its first options after the command path, each once and in the entry's regions.",
    "It has no --profile, and .env sets no AWS_PROFILE other than the one that the agent started with.",
    "The session has starts and job-hours left."];
  // The fold's line counts the commands, so the heading has no count
  const cmds = section("Profile", {id: "ag-allow"},
    purpose(d.valid ? `The commands that auto mode may start alone. A start that fails a check below gets the profile's ` +
      `otherwise: ${otherwise}.` : "The commands that auto mode may start alone."),
    allow.length ? h("details", {class: "disclosure", "data-key": "ag-allow-list"}, h("summary", {text: allowLine}),
      table([{t: "Command", rest: true}, "Regions", {t: "Starts per session", num: true}, {t: "Job-hours per start", num: true}],
        allow.map((e) => [code(cli(maskCmd(e.command, fullCmds))), (e.regions || []).join(", "), String(e.max_starts), hours(e.job_hours)]),
        {stack: true}))
      : h("p", {class: "ag-text", text: d.valid ? "No command is listed: auto mode starts nothing alone."
        : noFile ? "No profile yet: the example under Change the profile writes one." : "The guard does not use the profile, so nothing is listed."}),
    h("h3", {text: "Checks"}),
    h("p", {class: "ag-text", text: "Auto mode starts a command alone when all of these hold:"}),
    h("ul", {class: "ag-checks"}, checks.map((c) => h("li", {}, prose(c)))),
    h("p", {class: "ag-text"}, "An entry's job-hours cover the stage's tested types. Other ", code("--types"),
      " require a prompt in Claude Code and are denied in Codex."),
    changePart(d));
  const ss = Object.entries(d.sessions || {}).reverse();
  // A session's starts as used of allowed (the profile's starts per session): the commands at their limit first, with
  // the caution mark (the guard allows them no more starts in this session), then by name. A command that the profile
  // does not list keeps its count alone
  const maxOf = new Map(allow.filter((e) => Number.isFinite(e.max_starts)).map((e) => [e.command, e.max_starts]));
  const startsCell = (u) => {
    const xs = Object.entries(u.starts || {}).map(([c, n]) => ({c, n, max: maxOf.get(c), full: maxOf.has(c) && n >= maxOf.get(c)}));
    if (!xs.length) return none("None");
    xs.sort((a, b) => Number(b.full) - Number(a.full) || a.c.localeCompare(b.c));
    const word = (x) => `${x.c} ${x.n}${x.max !== undefined ? ` of ${x.max}` : ""}`;
    // The comma stays in its phrase: a wrapped line never starts with one
    return h("span", {class: "ag-starts"}, xs.flatMap((x, i) => {
      const t = word(x) + (i < xs.length - 1 ? "," : "");
      return [i ? " " : "", x.full ? status("caution", t) : h("span", {class: "ag-start", text: t})];
    }));
  };
  // The heading counts the sessions that show; the (i) says which ones (the newest sessions_last of the budget state)
  const sessions = section("Budget", {id: "ag-sessions", count: ss.length || null,
    info: "A start counts when the guard allows it, not when its run ends. The list holds the most recently updated " +
      "sessions; the guard drops a session that has not changed for 30 days."},
  purpose("A session may start each command up to the starts per session of its entry, and all its starts together " +
    `may use at most ${Number.isFinite(max) ? `${+max.toFixed(2)} job-hours` : "the job-hours that the profile sets"}.`),
  ss.length ? table(["Session", {t: "Starts", grow: true, cls: "wrap"}, {t: "Job-hours", num: true}, {t: "Updated", num: true, title: "In UTC"}],
    ss.map(([id, u]) => [code(id), startsCell(u),
      max !== null && Number.isFinite(u.job_hours) && u.job_hours >= max ? status("caution", `${hours(u.job_hours)} of ${hours(max)}`)
        : `${hours(u.job_hours)}${max !== null ? ` of ${hours(max)}` : ""}`, utcCell(u.updated)]), {stack: true})
    : h("p", {class: "ag-text", text: "No session has started a command yet."}));
  const said = [["allow", "allowed"], ["ask", "asked you"], ["deny", "denied"]].map(([k, w]) => [rows.filter((r) => r.decision === k).length, w])
    .filter(([n]) => n).map(([n, w]) => `${n} ${w}`).join(" · ");
  // The toggle shows only when the log has something to mask; it keeps its place and its focus over the redraw
  const cmdOf = (r) => r.command || r.path || "";
  const masks = rows.some((r) => maskCmd(cmdOf(r), false) !== String(cmdOf(r))
    || maskWhy(r.why, r.command, false) !== String(r.why ?? "")) || allow.some((e) => maskCmd(e.command, false) !== String(e.command))
    || [d.error, ...Object.values(d.paths || {})].some((x) => x && hidePaths(x) !== String(x));
  // The facts' local paths (the profile, budgets and audit log in the home folder) mask the same way
  const localPath = (x) => h("code", {class: "path", text: fullCmds ? x : hidePaths(x)});
  const fullBtn = masks ? h("button", {type: "button", class: "quiet", id: "ag-full", "aria-pressed": String(fullCmds),
    onclick: () => { fullCmds = !fullCmds; agentPage(d); const b = document.getElementById("ag-full"); if (b) b.focus(); }},
  "Show full commands") : null;
  // The count is the rows that show; the answers they stand for go in the note when some fold. The page reads the
  // newest audit_last answers; the (i) names the command that reads more
  const folded = foldRuns(rows).length;
  const log = section("Audit", {id: "ag-audit", count: folded || null,
    info: `The log stays on this computer. ${cli("agent audit")} reads more of it.`,
    note: [folded < rows.length ? plural(rows.length, "answer") : null, said,
      masks && !fullCmds ? "profile names and local paths masked" : null].filter(Boolean).join(" · ") || null},
  purpose("The guard's answers in ask and auto mode, newest first."),
  // Decision, Command and Why share the room in proportion to their text when the table does not fit (a long command
  // counts as at most an equal part of it); the line under the decision then wraps
  rows.length ? table([{t: "Time", title: "In UTC"}, {t: "Decision", cls: "soft"}, {t: "Command", cls: "wrap"}, {t: "Why", cls: "wrap", rest: true}],
    ((fold, names) => fold.map(({r, n}, i) => [utcCell(r.time), h("div", {class: "ag-cell"}, decisionMark(r.decision, r.mode),
      n > 1 ? h("span", {class: "ag-sub", text: `${n} times in a row`}) : null,
      // The line under the mark: mode, the session's first 8 characters (its title holds the whole session ID) and
      // region (each part whole: a break after the hyphen of us-east-2 reads as two words)
      h("span", {class: "ag-sub", title: auditLine(r, r.session_id)}, auditLine(r, r.session_id && String(r.session_id).slice(0, 8))
        .split(" · ").flatMap((x, i) => [i ? " · " : "", h("span", {class: "nowrap", text: x})]))),
    auditCmd(mask(maskCmd(cmdOf(r), fullCmds)), names[i]),
    r.why ? codeSpans(mask(maskWhy(r.why, r.command, fullCmds))) : r.mode === "ask" ? none("Ask mode asks before every start") : ""]))(
      foldRuns(rows), cmdNames(foldRuns(rows).map((x) => x.r))),
    {stack: true})
    : h("p", {class: "ag-text", text: "No answer yet: the log fills when an agent runs in ask or auto mode."}));
  render(crumbs(["Overview", "#/"], ["Agent guard"]),
    pageHeader("Agent guard", {status: head, context, actions: fullBtn}),
    h("p", {class: "ag-lead"}, "The agent guard is a hook that checks each call of a coding agent before it runs. Its " +
      "mode sets what the agent may start: nothing (on), each start after your yes (ask), or the commands of your " +
      "profile within a budget (auto)."),
    modesPart(d), startPart(d), cmds, sessions, log);
  // The panel holds only the files and the reads, so a wide window does not show the main column's parts twice
  renderDetail(dgroup("Agent guard facts", {}, facts([["Profile", localPath(d.paths.profile)],
    ["Budget state", localPath(d.paths.state)], ["Audit log", localPath(d.paths.audit)]])),
  commandsGroup(d.commands));
}
async function viewAgent() {
  agentPage(await api("/api/agent"));
}

export {viewAgent};

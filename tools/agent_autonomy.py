"""agent_autonomy.py: the modes ask and auto of the agent guard (docs/design/agent-autonomy.md).

tools/agent_guard.py loads this file by path (its _autonomy()) when PAI_AGENT_GUARD in the hook's own environment is
not unset, on or off, and only for a call that the guard denies. answer() is the one entry point:
  - ask: a lone CLI run call (`pai … --yes`, D3) gets "ask" in the permission modes in which Claude Code prompts;
  - auto: it gets "allow" when the operator's profile lists its command, --region and --src-region are written out and
    in the entry's regions, no --profile or .env AWS_PROFILE selects another account, the session's budget has room,
    and the checkout is clean on origin/main (permission modes default and auto); else the profile's `otherwise` (deny
    or ask). A call that passes these checks gets "ask" when its --types names a type that is not a tested type of its
    stage (stage_types());
  - every other call, the commands of NEVER, the developer desktop and a value that is not a mode keep the guard's
    deny (some with a sentence or a system message).
Each ask, allow and failed-check deny writes one line to the audit log before the answer; if the line cannot be
written, the answer is the deny. Importing this file does nothing, and it never imports the guard.

Standard library only (python3 -I -S, Python 3.9 or later).
"""

from __future__ import annotations

import ast
import calendar
import copy
import json
import math
import os
import re
import shlex
import shutil
import stat
import subprocess
import time
from typing import Callable, NamedTuple, Optional

try:
    import fcntl
except ImportError:  # Windows: no lock, so no budget (auto gives the profile's otherwise)
    fcntl = None

OVERRIDE = "PAI_AGENT_GUARD"
MODES = ("ask", "auto")
# Claude Code's permission modes in which a hook's "ask" shows the operator a prompt (in auto the classifier does not
# answer it; it can only deny the call first); plan, dontAsk and bypassPermissions do not
ASK_PERMISSION_MODES = ("default", "acceptEdits", "auto")
# Claude Code's permission modes in which auto can allow a start, each only from a clean checkout on the reviewed code:
# no changed tracked file, no untracked file in its code, HEAD on REVIEWED_REF (checkout_state, D6). In auto the agent
# edits files without a prompt; in default a nested `claude -p` that such an agent starts runs the code that it
# changed. Any other permission mode or checkout gives the profile's otherwise
ALLOW_PERMISSION_MODES = ("default", "auto")
# The code that a CLI call runs or loads: the folders of the CLI, its launchers, the runners, the stage table, the pins
# and the guard, and the root's own modules (python3 app.py, the CDK app, imports them before the installed packages)
CODE_DIRS = ("pipeline_cli", "bin", "scripts", "stacks", "containers", "tools", "pins")
CODE_GLOBS = (":(glob)*.py",)
# The git-ignored files that Python imports or runs at start, in the code folders and the top folder
IGNORED_CODE = tuple(
    f":(glob){d}{pattern}"
    for d in ("", *(f"{c}/**/" for c in CODE_DIRS))
    for pattern in ("*.py", "*.so", "*.pyd", "*.pth")
)
REVIEWED_REF = "refs/remotes/origin/main"
# The system git first: PATH can start with the agent-writable .venv/bin (.envrc), as for the hook's /usr/bin/python3
GIT_PATHS = ("/usr/bin/git",)
# All git calls of checkout_state() together: with LOCK_WAIT_S they stay under the guard's 8 s deadline, so a slow git
# gives otherwise and its warning, not the deadline's deny
GIT_BUDGET_S = 2.0
# The checkout that holds the guard: the CLI on PATH is its editable install (pip install -e .)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOT_CHECKED = "the checkout was not checked"

# --- the profile: ${XDG_CONFIG_HOME:-~/.config}/pai/agent-guard/autonomy.json, the operator's file -------------------
PROFILE_VERSION = 1
PROFILE_KEYS = {"version", "max_job_hours", "otherwise", "allow"}
PROFILE_REQUIRED = {"version", "max_job_hours", "allow"}
ENTRY_KEYS = {"command", "regions", "max_starts", "job_hours"}
OTHERWISE = ("deny", "ask")
REGION_RE = re.compile(r"[a-z]{2}(-gov)?-[a-z]+-[0-9]")  # the CLI's (pipeline_cli/core/env.py)
COMMAND_RE = re.compile(r"[a-z0-9-]+(?: [a-z0-9-]+)*")
PROFILE_MAX_BYTES = 65536
# Run commands that the modes never ask for or allow, by the leading words of the command path
NEVER = {
    "flywheel registry approve": "a human gate: it records the owner's decision",
    "flywheel registry reject": "a human gate: it records the owner's decision",
    "flywheel review": "a human gate: it records the owner's decision",
    "flywheel judge labels": "a human gate: it records the owner's labels",
    "flywheel registry init": "it records the deployed versions as approved",
    "secrets": "it stores a secret, which comes from the operator's own terminal",
    "ui": "`ui --operate` starts work and decides the human gates from its buttons, which the guard does not see",
    "infra teardown": "it destroys the stacks and, without --keep-data, the data",
    "data erase": "it deletes a drive's data, runs and records for good",
    "desktop stop": "it terminates a desktop that is not persistent, with its disk",
    "desktop terminate": "it deletes the desktop and its disk",
    "agent": "it writes the profile of these modes, which is the operator's",
}
REGION_FLAGS = ("--region", "--src-region", "--profile")
# An AWS_PROFILE line of the .env that the CLI reads (pipeline_cli/core/env.py parse_dotenv): dotenv_account()
DOTENV_PROFILE = re.compile(r"(?:export\s+)?AWS_PROFILE=(.*)")
DOTENV_MAX_BYTES = 65536
# An explicit --types can name a GPU type that no stage tests (stacks/sfn_runner/stages.py EXPLICIT_TYPE_PATTERNS),
# and an entry's job_hours is the operator's charge for a start on its stage's tested types: another type asks
TYPES_FLAG = "--types"
STAGES_FILE = ("stacks", "sfn_runner", "stages.py")
STAGES_MAX_BYTES = 1_000_000  # stage_types() parses it as text and never runs it
# The lists that all_instance_types() of stages.py adds to DRIVER_TYPES for a stage whose types follow its driver
DRIVER_LISTS = ("PLUGIN_DRIVER_TYPES", "OMNIDREAMS_TYPES", "OMNIDREAMS_ALPAMAYO_TYPES")

# --- the budget and the audit log: ${XDG_STATE_HOME:-~/.local/state}/pai/agent-guard/, written by the hook ----------
STATE_VERSION = 1
SESSION_KEEP_S = 30 * 24 * 3600  # a session that has not changed for this long goes at the next write
LOCK_WAIT_S = 5.0  # under the guard's deadline: a lock held longer gives no budget
STATE_MAX_BYTES = 4_000_000
LOG_COMMAND_MAX = 2000
PROFILE_NAME, STATE_NAME, AUDIT_NAME = "autonomy.json", "state.json", "audit.jsonl"
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0)
NO_BLOCK = getattr(os, "O_NONBLOCK", 0)  # a FIFO opens at once; fstat then refuses it


class ProfileError(ValueError):
    """The profile is missing, not safe to read, or not valid."""


class BudgetError(OSError):
    """The budget state cannot be opened, locked or read."""


class Verdict(NamedTuple):
    """decision: ask, allow, deny (a failed check: the guard's deny with `why`) or keep (the guard's answer, no line
    in the audit log)."""

    decision: str
    why: str
    rule: Optional[str] = None
    job_hours: float = 0.0


class Entry(NamedTuple):
    command: tuple
    regions: frozenset
    max_starts: int
    job_hours: float


class Profile(NamedTuple):
    max_job_hours: float
    otherwise: str
    allow: tuple  # of Entry


# --- paths ---------------------------------------------------------------------------------------------------------
def _base(env, key: str, *default: str) -> str:
    value = str(env.get(key) or "")
    return value if os.path.isabs(value) else os.path.join(os.path.expanduser("~"), *default)


def config_dir(env) -> str:
    return os.path.join(_base(env, "XDG_CONFIG_HOME", ".config"), "pai", "agent-guard")


def state_dir(env) -> str:
    return os.path.join(_base(env, "XDG_STATE_HOME", ".local", "state"), "pai", "agent-guard")


def profile_path(env) -> str:
    return os.path.join(config_dir(env), PROFILE_NAME)


# --- the profile ---------------------------------------------------------------------------------------------------
def _strict_object(pairs: list) -> dict:
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("a key is written twice")
    return dict(pairs)


def _no_constant(name: str):
    raise ValueError(f"{name} is not a number")


def _number(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ProfileError(f"{where} must be a number of 0 or more")
    return float(value)


def _keys(item: dict, allowed: set, required: set, where: str) -> None:
    unknown = sorted(set(item) - allowed)
    if unknown:
        raise ProfileError(f"{where} has an unknown key: {', '.join(unknown)}")
    missing = sorted(required - set(item))
    if missing:
        raise ProfileError(f"{where} has no {', '.join(missing)}")


def validate(data) -> Profile:
    """The checked profile, or ProfileError: no unknown key, version 1, numbers of 0 or more, region names, unique
    commands, and no command in or under NEVER."""
    if not isinstance(data, dict):
        raise ProfileError("the profile is not a JSON object")
    _keys(data, PROFILE_KEYS, PROFILE_REQUIRED, "the profile")
    if type(data["version"]) is not int or data["version"] != PROFILE_VERSION:
        raise ProfileError(f"version must be {PROFILE_VERSION}")
    max_job_hours = _number(data["max_job_hours"], "max_job_hours")
    otherwise = data.get("otherwise", "deny")
    if not isinstance(otherwise, str) or otherwise not in OTHERWISE:
        raise ProfileError(f"otherwise must be one of {', '.join(OTHERWISE)}")
    if not isinstance(data["allow"], list):
        raise ProfileError("allow must be a list")
    entries, seen = [], set()
    for k, item in enumerate(data["allow"]):
        where = f"allow[{k}]"
        if not isinstance(item, dict):
            raise ProfileError(f"{where} is not a JSON object")
        _keys(item, ENTRY_KEYS, ENTRY_KEYS, where)
        command = item["command"]
        if not isinstance(command, str) or not COMMAND_RE.fullmatch(command):
            raise ProfileError(f"{where}.command must be the lower-case words of a CLI command path")
        words = tuple(command.split(" "))
        if words in seen:
            raise ProfileError(f"{where}.command `{command}` is in the profile twice")
        key = never(words)
        if key:
            raise ProfileError(f"{where}.command `{command}` is in or under `{key}`, which the modes never allow")
        regions = item["regions"]
        if (
            not isinstance(regions, list)
            or not regions
            or not all(isinstance(r, str) and REGION_RE.fullmatch(r) for r in regions)
        ):
            raise ProfileError(f"{where}.regions must be a list of one or more region names")
        starts = item["max_starts"]
        if type(starts) is not int or starts < 1:
            raise ProfileError(f"{where}.max_starts must be an integer of 1 or more")
        seen.add(words)
        entries.append(Entry(words, frozenset(regions), starts, _number(item["job_hours"], f"{where}.job_hours")))
    return Profile(max_job_hours, otherwise, tuple(entries))


def _why(e: OSError) -> str:
    return e.strerror or str(e)


def no_link(folder: str) -> None:
    """Refuse a symbolic link at `folder` (agent-guard) or at the folder above it (pai). A link made where they did not
    exist yet would put the profile, the budget or the log in another folder. Raises OSError."""
    for f in (folder, os.path.dirname(folder)):
        if os.path.islink(f):
            raise OSError(f"{f} is a symbolic link")


def read_profile(path: str) -> Profile:
    """The profile at `path`: a regular file (not a symbolic link, and no link at its folder or the folder above) of
    the user's own that no group or other user can write, then strict JSON and validate(). Any failure raises
    ProfileError."""
    try:
        no_link(os.path.dirname(path))
        fd = os.open(path, os.O_RDONLY | NO_FOLLOW | NO_BLOCK)
    except FileNotFoundError:
        raise ProfileError(f"there is no profile {path}") from None
    except OSError as e:  # ELOOP: a symbolic link
        raise ProfileError(f"the profile {path} cannot be opened ({_why(e)}; a symbolic link is refused)") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ProfileError(f"the profile {path} is not a regular file")
        if hasattr(os, "getuid") and info.st_uid != os.getuid():
            raise ProfileError(f"the profile {path} is not the user's own file")
        if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise ProfileError(f"the profile {path} can be written by a group or other users")
        raw = _read_all(fd, PROFILE_MAX_BYTES)
    except OSError as e:
        raise ProfileError(f"the profile {path} cannot be read ({_why(e)})") from None
    finally:
        os.close(fd)
    if raw is None:
        raise ProfileError(f"the profile {path} is larger than {PROFILE_MAX_BYTES} bytes")
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_strict_object, parse_constant=_no_constant)
    except ValueError as e:  # also UnicodeDecodeError
        raise ProfileError(f"the profile {path} is not valid JSON ({e})") from None
    try:
        return validate(data)
    except ProfileError as e:
        raise ProfileError(f"the profile {path}: {e}") from None


def _read_all(fd: int, limit: int) -> Optional[bytes]:
    """The bytes of `fd` from its offset, or None when there are more than `limit`."""
    chunks, size = [], 0
    while size <= limit:
        chunk = os.read(fd, 65536)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)
        size += len(chunk)
    return None


# --- what the modes judge ------------------------------------------------------------------------------------------
def never(path) -> Optional[str]:
    """The NEVER key whose words are the leading words of `path`, else None."""
    words = tuple(path)
    for key in NEVER:
        k = tuple(key.split())
        if words[: len(k)] == k:
            return key
    return None


def askable(facts: dict) -> Optional[str]:
    """None when the facts are a lone CLI run call that the modes judge, else why not: one plain call (words), of the
    kind run, whose only hit is the run hit of --yes, with --yes once and no --yes=…, and not in NEVER."""
    words = facts.get("words")
    if not isinstance(words, list) or not words:
        return "it is not one plain CLI call"
    if facts.get("kind") != "run":
        return "it is not a run command of the CLI"
    hits = facts.get("hits")
    if not isinstance(hits, list) or len(hits) != 1 or not isinstance(hits[0], dict) or hits[0].get("kind") != "run":
        return "the guard denies it for another reason too"
    if words.count("--yes") != 1 or any(w.startswith("--yes=") for w in words):
        return "--yes must be written once, as a flag"
    key = never(facts.get("path") or [])
    if key:
        return f"`{key}` is never asked for or allowed"
    return None


def _options(words: list) -> list:
    """The words after the command path (the rule of the guard's cli_path(): `--` skipped, the first option ends it)."""
    args = list(words[1:])
    for k, a in enumerate(args):
        if a != "--" and a.startswith("-"):
            return args[k:]
    return []


def region_words(words: list) -> dict:
    """The values of --region, --src-region and --profile as written (`--x v` or `--x=v`; None: no value), up to a
    `--` that ends the options."""
    out: dict = {flag: [] for flag in REGION_FLAGS}
    rest, i = _options(words), 0
    while i < len(rest):
        word = rest[i]
        i += 1
        if word == "--":
            break
        name, eq, value = word.partition("=")
        if name in out:
            if eq:
                out[name].append(value)
            else:
                out[name].append(rest[i] if i < len(rest) else None)
                i += 1
    return out


def _regions_first(words: list) -> bool:
    """--region and --src-region (each `--x v` or `--x=v`) are the first options after the command path, so that Click
    cannot read either as the value of an option before it."""
    rest, seen, k = _options(words), set(), 0
    while k < len(rest):
        name, eq, _ = rest[k].partition("=")
        if name not in ("--region", "--src-region"):
            break
        seen.add(name)
        k += 1 if eq else 2
    return seen == {"--region", "--src-region"}


def match(profile: Profile, path) -> Optional[Entry]:
    """The entry whose command words are the longest leading words of `path`, else None."""
    words, best = tuple(path), None
    for entry in profile.allow:
        n = len(entry.command)
        if words[:n] == entry.command and (best is None or n > len(best.command)):
            best = entry
    return best


def type_words(words: list) -> list:
    """The instance types that the call's --types words name: the value of each `--types v` and `--types=v`, split at
    its spaces as the CLI joins the values. More rather than fewer: the word after a `--types` counts also when that
    `--types` is the value of another option."""
    rest = list(words[1:])
    values = [rest[k + 1] if k + 1 < len(rest) else "" for k, w in enumerate(rest) if w == TYPES_FLAG]
    values += [w[len(TYPES_FLAG) + 1 :] for w in rest if w.startswith(TYPES_FLAG + "=")]
    return [t for v in values for t in v.split(" ") if t]


def stage_types(path, root: str = ROOT) -> frozenset:
    """The tested instance types of `launch <stage>`, as all_instance_types([<stage>]) of stacks/sfn_runner/stages.py
    gives them: STAGES[<stage>]["types"], or for a stage whose types follow its AlpaSim driver each list of
    DRIVER_TYPES and DRIVER_LISTS. The file is parsed as text (ast) and never run, so no code of the checkout runs in
    the hook. Another command, a stage that the file does not give in this form, and a file that cannot be read or
    parsed give no type: each --types then asks."""
    words = tuple(path)
    if len(words) != 2 or words[0] != "launch":
        return frozenset()
    try:
        fd = os.open(os.path.join(root, *STAGES_FILE), os.O_RDONLY | NO_FOLLOW | NO_BLOCK)
        try:
            raw = _read_all(fd, STAGES_MAX_BYTES) if stat.S_ISREG(os.fstat(fd).st_mode) else None
        finally:
            os.close(fd)
        if raw is None:  # not a regular file, or larger than STAGES_MAX_BYTES
            return frozenset()
        tree = ast.parse(raw)
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
        return frozenset()
    top: dict = {}  # the file's top-level assignments by name; the last one wins, as at an import
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            top[node.targets[0].id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            top[node.target.id] = node.value

    def item(table, key: str):
        """The value of `key` in the dict display `table` (its last one), else None; also None for a ** item or a key
        that is not a constant."""
        if not isinstance(table, ast.Dict) or not all(isinstance(k, ast.Constant) for k in table.keys):
            return None
        found = [v for k, v in zip(table.keys, table.values) if k.value == key]
        return found[-1] if found else None

    def literal(node):
        return ast.literal_eval(top.get(node.id) if isinstance(node, ast.Name) else node)

    try:
        given = item(item(top.get("STAGES"), words[1]), "types")
        if given is None:
            return frozenset()
        lists = [literal(given)]
        if not lists[0]:  # None: the types follow the AlpaSim driver, as in all_instance_types()
            lists = [*literal(top.get("DRIVER_TYPES")).values(), *(literal(top.get(name)) for name in DRIVER_LISTS)]
    except (ValueError, TypeError, AttributeError, RecursionError, MemoryError):
        return frozenset()
    if not all(isinstance(v, (list, tuple)) and all(isinstance(t, str) for t in v) for v in lists):
        return frozenset()
    return frozenset(t for v in lists for t in v)


def untested_types(facts: dict, tested: frozenset) -> Optional[str]:
    """None when the call's --types words name only types in `tested` (stage_types()), else why the start asks."""
    other = [t for t in type_words(facts["words"]) if t not in tested]
    if not other:
        return None
    path = _short(" ".join(facts.get("path") or []), 60)
    known = ", ".join(sorted(tested)) if tested else "the guard reads them only for a `launch <stage>` of stages.py"
    return (
        f"--types names {_short(', '.join(other), 120)}, which is not a tested type of `{path}` ({known}), and the "
        "profile's job-hours are a charge for a start on the tested types"
    )


def _short(value, limit: int = 200) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit] + " …"


def _prompt(permission_mode, failed: str) -> Verdict:
    if permission_mode in ASK_PERMISSION_MODES:
        return Verdict("ask", failed)
    shown = _short(permission_mode, 40) if isinstance(permission_mode, str) and permission_mode else "none"
    return Verdict(
        "deny",
        (f"{failed}; " if failed else "") + "it asks only in Claude Code's permission modes "
        f"{', '.join(ASK_PERMISSION_MODES)}, and this call has the permission mode {shown}",
    )


def _loads_code(path: str) -> bool:
    """Whether a path that the ignored-file check of checkout_state() lists can load in place of the reviewed source.
    git lists a nested repository (a working copy of its own: a Claude Code worktree under .claude/, a clone under
    tmp/) as its folder for any pattern, without looking inside. Such a folder counts in a code folder (CODE_DIRS) or
    at the top under a name that Python imports; elsewhere it holds no code that a CLI call loads. A file, or a path
    that git quotes, always counts"""
    if not path.endswith("/"):
        return True
    parts = path.rstrip("/").split("/")
    return parts[0] in CODE_DIRS or (len(parts) == 1 and parts[0].isidentifier())


def checkout_state(root: str = ROOT, git: Optional[str] = None) -> Optional[str]:
    """None when the checkout at root holds the reviewed code (ALLOW_PERMISSION_MODES): no changed tracked file,
    staged or not; no untracked file in CODE_DIRS or CODE_GLOBS; HEAD on REVIEWED_REF (its tip or an older commit). Else why
    not, in a few words. git runs without the caller's GIT_* variables, so none of them can point it at another
    repository; without optional locks, so the check never holds the index lock of a checkout that other sessions use;
    without the repository's fsmonitor, a program that the agent could set to run here and to report no change; and
    within GIT_BUDGET_S for all its calls."""
    exe = git or next((p for p in GIT_PATHS if os.access(p, os.X_OK)), None) or shutil.which("git")
    if not exe:
        return "there is no git to check the checkout"
    if git is None and os.path.realpath(exe).startswith(os.path.realpath(root) + os.sep):
        return "the git on PATH is a file of the checkout"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    deadline = time.monotonic() + GIT_BUDGET_S

    def run(*args: str) -> subprocess.CompletedProcess:
        # git with this function's own fixed arguments, no shell; exe is git on the hook's PATH (or a test's path)
        # nosemgrep: dangerous-subprocess-use-audit - checkout_state's git reads, argv fixed in this function
        return subprocess.run(
            [exe, "--no-optional-locks", "-c", "core.fsmonitor=false", "-C", root, *args],
            capture_output=True,
            text=True,
            errors="replace",  # a path that is not UTF-8 gives a reason, not an exception
            timeout=max(0.01, deadline - time.monotonic()),
            env=env,
            check=False,
        )

    try:
        changed = run("status", "--porcelain=v1", "--untracked-files=no")
        if changed.returncode != 0:
            return "git status of the checkout failed"
        if changed.stdout.strip():
            return f"the checkout has a changed file ({_short(changed.stdout.splitlines()[0][3:], 80)})"
        extra = run("ls-files", "--others", "--exclude-standard", "--", *CODE_DIRS, *CODE_GLOBS)
        if extra.returncode != 0:
            return "git ls-files of the checkout failed"
        if extra.stdout.strip():
            return f"the checkout has an untracked file in its code ({_short(extra.stdout.splitlines()[0], 80)})"
        # Files that git ignores but Python loads in place of the reviewed source: a module, an extension module or a
        # .pth file in the code folders (the bytecode caches are normal there; IGNORED_CODE)
        ignored = run("ls-files", "--others", "--ignored", "--exclude-standard", "--", *IGNORED_CODE)
        if ignored.returncode != 0:
            return "git ls-files of the checkout failed"
        loads = [p for p in ignored.stdout.splitlines() if p and _loads_code(p)]
        if loads:
            return f"the checkout has an ignored file in its code ({_short(loads[0], 80)})"
        base = run("merge-base", "--is-ancestor", "HEAD", REVIEWED_REF)
        if base.returncode == 1:
            return f"HEAD is not on {REVIEWED_REF.removeprefix('refs/remotes/')}"
        if base.returncode != 0:  # 128: no such ref, or no HEAD
            return f"git cannot compare HEAD with {REVIEWED_REF.removeprefix('refs/remotes/')}"
    except (OSError, subprocess.SubprocessError):
        return "git did not answer"
    return None


def dotenv_account(env, root: str = ROOT) -> Optional[str]:
    """None when the .env that the CLI reads (DOTENV, else the checkout's .env: pipeline_cli/core/env.py) sets no
    AWS_PROFILE other than the one in the hook's own environment, else why not. The agent can write .env (git ignores
    it, so checkout_state() does not see it), and its AWS_PROFILE selects the account when the shell has none: as
    --profile, no entry of the profile binds that account. A file that the hook cannot read, or that is not a regular
    file (a FIFO could feed the CLI another text), also gives why not."""
    path = str(env.get("DOTENV") or os.path.join(root, ".env"))
    if path == os.devnull:
        return None
    if not os.path.isabs(path):
        return f"DOTENV {_short(path, 80)} is not an absolute path, so the hook cannot read its AWS_PROFILE"
    try:
        fd = os.open(path, os.O_RDONLY | NO_BLOCK)
    except FileNotFoundError:
        return None
    except OSError as e:
        return f"the .env {path} cannot be read ({_why(e)}), so its AWS_PROFILE is not known"
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return f"the .env {path} is not a regular file, so its AWS_PROFILE is not known"
        raw = _read_all(fd, DOTENV_MAX_BYTES)
    except OSError as e:
        return f"the .env {path} cannot be read ({_why(e)}), so its AWS_PROFILE is not known"
    finally:
        os.close(fd)
    if raw is None:
        return f"the .env {path} is larger than {DOTENV_MAX_BYTES} bytes, so its AWS_PROFILE is not known"
    own = str(env.get("AWS_PROFILE") or "")
    for line in raw.decode("utf-8", "replace").splitlines():
        m = DOTENV_PROFILE.fullmatch(line.strip())
        value = m.group(1).strip() if m else ""
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if value and value != own:
            return (
                f"the .env {path} sets AWS_PROFILE={_short(value, 40)}, not the AWS_PROFILE that Claude Code started "
                "with, and it selects an AWS account that the profile does not bind"
            )
    return None


def _auto_check(
    facts: dict,
    permission_mode,
    profile: Profile,
    usage: Optional[dict],
    session_id,
    checkout: Optional[str] = NOT_CHECKED,
    account: Optional[str] = None,
) -> tuple:
    """(None, entry) when auto allows the call, else (why not, the matched entry or None). checkout: None for a
    clean checkout (checkout_state), else why it is not; account: None when no .env moves the AWS account
    (dotenv_account), else why it does."""
    words, path = facts["words"], list(facts.get("path") or [])
    entry = match(profile, path)
    rule = " ".join(entry.command) if entry else ""
    shown = _short(permission_mode, 40) if isinstance(permission_mode, str) and permission_mode else "none"
    if permission_mode not in ALLOW_PERMISSION_MODES:
        return (
            f"the mode allows a start only in Claude Code's permission modes {' and '.join(ALLOW_PERMISSION_MODES)}, "
            f"and this call has the permission mode {shown}"
        ), entry
    if checkout is not None:
        return (
            f"in Claude Code's permission mode {shown} the mode allows a start only from a clean checkout on "
            f"{REVIEWED_REF.removeprefix('refs/remotes/')}, and {checkout}"
        ), entry
    if not isinstance(session_id, str) or not session_id:
        return "the hook event has no session_id, so the call has no budget", entry
    if entry is None:
        return f"the profile lists no command for `{_short(' '.join(path))}`", None
    if "--" in words[1:]:
        return "a `--` word changes which words are options", entry
    flags = region_words(words)
    if flags["--profile"]:
        return "--profile selects an AWS account that the profile does not bind", entry
    if account is not None:
        return account, entry
    for flag in ("--region", "--src-region"):
        values = flags[flag]
        if len(values) != 1:
            return f"{flag} must be written once (else the shell, .env or the AWS profile selects it)", entry
        if values[0] not in entry.regions:
            return f"{flag} {_short(values[0] or '(no value)', 40)} is not in the regions of `{rule}`", entry
    if not _regions_first(words):
        return (
            "--region and --src-region must be the first options after the command path: after another option "
            "they can be its value, and the shell or .env then selects the region"
        ), entry
    if usage is None:
        return "the session has no budget state", entry
    used = usage.get("starts", {}).get(rule, 0)
    if used + 1 > entry.max_starts:
        return f"`{rule}` has used its {entry.max_starts} start(s) of this session", entry
    hours = usage.get("job_hours", 0.0)
    if hours + entry.job_hours > profile.max_job_hours + 1e-9:
        return (
            f"the session's job-hours ({hours:g} + {entry.job_hours:g}) would pass max_job_hours "
            f"{profile.max_job_hours:g}"
        ), entry
    return None, entry


def judge(
    mode: str,
    facts: dict,
    permission_mode,
    profile: Optional[Profile] = None,
    usage: Optional[dict] = None,
    session_id=None,
    checkout: Optional[str] = NOT_CHECKED,
    tested: frozenset = frozenset(),
    account: Optional[str] = None,
) -> Verdict:
    """The decision of `mode` on the facts, with no I/O (D5, D6). usage: the session's {"starts", "job_hours"}, or None
    when there is no budget; checkout: checkout_state() of a call in ALLOW_PERMISSION_MODES (None: clean); tested:
    stage_types() of a call with --types (none: each --types asks); account: dotenv_account() (None: no .env moves
    the account)."""
    why = askable(facts)
    if why is not None:
        return Verdict("keep", why)
    if mode == "ask":
        return _prompt(permission_mode, "")
    if mode != "auto" or profile is None:
        return Verdict("keep", "no mode or no profile")
    failed, entry = _auto_check(facts, permission_mode, profile, usage, session_id, checkout, account)
    rule = " ".join(entry.command) if entry else None
    if failed is None:
        untested = untested_types(facts, tested)
        if untested:  # the operator's yes, not the profile's budget, for a type that its job_hours do not price
            return _prompt(permission_mode, untested)._replace(rule=rule)
        return Verdict("allow", "the profile allows it", rule, entry.job_hours)
    if profile.otherwise == "ask":
        return _prompt(permission_mode, f"the profile does not allow it: {failed}")._replace(rule=rule)
    return Verdict("deny", f"the profile does not allow it: {failed}", rule)


# --- the budget ----------------------------------------------------------------------------------------------------
def _utc(now: float) -> str:
    return time.strftime(TIME_FORMAT, time.gmtime(now))


def _stamp(text) -> float:
    if not isinstance(text, str):
        raise ValueError("no time")
    return float(calendar.timegm(time.strptime(text, TIME_FORMAT)))


def _private_dir(folder: str) -> None:
    """Make `folder` (mode 0700) and refuse a symbolic link (no_link()) or a folder of another user."""
    no_link(folder)
    os.makedirs(folder, mode=0o700, exist_ok=True)
    info = os.lstat(folder)
    if not stat.S_ISDIR(info.st_mode):
        raise OSError(f"{folder} is not a folder (a symbolic link is refused)")
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        raise OSError(f"{folder} is not the user's own folder")
    if stat.S_IMODE(info.st_mode) & 0o077:
        os.chmod(folder, 0o700)


def _private_file(fd: int, path: str) -> None:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"{path} is not a regular file")
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        raise OSError(f"{path} is not the user's own file")
    if stat.S_IMODE(info.st_mode) & 0o077:
        os.fchmod(fd, 0o600)


def _lock(fd: int, path: str) -> None:
    deadline = time.monotonic() + LOCK_WAIT_S
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise BudgetError(f"the budget state {path} stayed locked for {LOCK_WAIT_S:g} s") from None
            time.sleep(0.05)


def _read_state(fd: int, path: str) -> dict:
    """The state in `fd`; an empty file is a state with no session. Anything else that does not parse raises
    BudgetError."""
    bad = f"the budget state {path} does not parse: the operator deletes it"
    os.lseek(fd, 0, os.SEEK_SET)
    raw = _read_all(fd, STATE_MAX_BYTES)
    if raw is None:
        raise BudgetError(bad)
    if not raw.strip():
        return {"version": STATE_VERSION, "sessions": {}}
    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=_no_constant)
        if not isinstance(data, dict) or data.get("version") != STATE_VERSION or set(data) != {"version", "sessions"}:
            raise ValueError("not a state")
        if not isinstance(data["sessions"], dict):
            raise ValueError("no sessions")
        for usage in data["sessions"].values():
            starts, hours = usage.get("starts"), usage.get("job_hours")
            _stamp(usage.get("updated"))
            if (
                not isinstance(starts, dict)
                or not all(type(n) is int and n >= 0 for n in starts.values())
                or isinstance(hours, bool)
                or not isinstance(hours, (int, float))
                or hours < 0
            ):
                raise ValueError("not a session")
    except (ValueError, AttributeError):  # AttributeError: a session that is not an object
        raise BudgetError(bad) from None
    return data


def _write_state(fd: int, state: dict) -> None:
    """Write first, then cut the file: a write that stops half way leaves text that does not parse (no budget), never a
    state with fewer starts."""
    data = (json.dumps(state, indent=1, sort_keys=True) + "\n").encode()
    os.lseek(fd, 0, os.SEEK_SET)
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]
    os.ftruncate(fd, len(data))
    os.fsync(fd)


def charge(path: str, session_id: str, decide: Callable[[dict], Verdict], now: Optional[float] = None) -> tuple:
    """(verdict, usage) of decide(usage) under an exclusive lock of the state file: an allow adds one start of its rule
    and its job-hours to the session, so two calls at the same time cannot both use the last start (D7)."""
    if fcntl is None:
        raise BudgetError("this system has no file lock (fcntl)")
    now = time.time() if now is None else now
    try:
        _private_dir(os.path.dirname(path))
        fd = os.open(path, os.O_RDWR | os.O_CREAT | NO_FOLLOW | NO_BLOCK, 0o600)
    except BudgetError:
        raise
    except OSError as e:
        raise BudgetError(f"the budget state {path} cannot be opened ({_why(e)})") from None
    try:
        try:
            _private_file(fd, path)
            _lock(fd, path)
            state = _read_state(fd, path)
        except BudgetError:
            raise
        except OSError as e:
            raise BudgetError(f"the budget state {path} cannot be read ({_why(e)})") from None
        sessions = state["sessions"]
        old = [s for s, u in sessions.items() if _stamp(u["updated"]) < now - SESSION_KEEP_S]
        for s in old:
            del sessions[s]
        before = sessions.get(session_id) or {"starts": {}, "job_hours": 0.0}
        usage = {"starts": dict(before["starts"]), "job_hours": float(before["job_hours"])}
        verdict = decide({"starts": dict(usage["starts"]), "job_hours": usage["job_hours"]})
        if verdict.decision == "allow":
            usage["starts"][verdict.rule] = usage["starts"].get(verdict.rule, 0) + 1
            usage["job_hours"] = round(usage["job_hours"] + verdict.job_hours, 6)
            sessions[session_id] = {**usage, "updated": _utc(now)}
        if verdict.decision == "allow" or old:
            try:
                _write_state(fd, state)
            except OSError as e:  # an allow that is not counted does not stand
                raise BudgetError(f"the budget state {path} cannot be written ({_why(e)})") from None
        return verdict, usage
    finally:
        os.close(fd)  # also releases the lock


# --- the audit log -------------------------------------------------------------------------------------------------
def append_audit(path: str, record: dict) -> None:
    """One JSON line at the end of the log (mode 0600, no symbolic link); raises OSError."""
    _private_dir(os.path.dirname(path))
    data = (json.dumps(record, ensure_ascii=True) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | NO_FOLLOW | NO_BLOCK, 0o600)
    try:
        _private_file(fd, path)
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
    finally:
        os.close(fd)


def _text(value) -> Optional[str]:
    return value[:LOG_COMMAND_MAX] if isinstance(value, str) else None


def audit_record(
    mode: str, verdict: Verdict, event: dict, facts: dict, usage: Optional[dict], now: Optional[float] = None
) -> dict:
    words = facts.get("words") if isinstance(facts.get("words"), list) else []
    flags = region_words(words) if words else {}
    first = {f: (_text(v[0]) if v else None) for f, v in flags.items()}
    return {
        "time": _utc(time.time() if now is None else now),
        "mode": mode,
        "decision": verdict.decision,
        "why": verdict.why,
        "session_id": _text(event.get("session_id")),
        "tool_use_id": _text(event.get("tool_use_id")),
        "transcript_path": _text(event.get("transcript_path")),
        "permission_mode": _text(event.get("permission_mode")),
        "cwd": _text(event.get("cwd")),
        "command": shlex.join(words)[:LOG_COMMAND_MAX],
        "path": " ".join(facts.get("path") or [])[:LOG_COMMAND_MAX],
        "region": first.get("--region"),
        "src_region": first.get("--src-region"),
        "rule": verdict.rule,
        "starts": dict(usage["starts"]) if usage else None,
        "job_hours": usage["job_hours"] if usage else None,
    }


# --- the hook's answers --------------------------------------------------------------------------------------------
def _answer(decision: str, reason: str) -> dict:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": decision,
            "permissionDecisionReason": reason,
        }
    }


def ask_answer(reason: str) -> dict:
    return _answer("ask", reason)


def allow_answer(reason: str, message: str) -> dict:
    return {**_answer("allow", reason), "systemMessage": message}


def with_message(today: Optional[dict], text: str) -> dict:
    """The guard's answer with a system message for the operator."""
    out = copy.deepcopy(today) if today else {}
    old = out.get("systemMessage")
    out["systemMessage"] = f"{old} {text}" if old else text
    return out


def with_reason(today: Optional[dict], sentence: str) -> dict:
    """The guard's deny with one more sentence in its reason (no deny: a system message)."""
    out = copy.deepcopy(today) if today else {}
    spec = out.get("hookSpecificOutput")
    if isinstance(spec, dict) and isinstance(spec.get("permissionDecisionReason"), str):
        spec["permissionDecisionReason"] += " " + sentence
        return out
    return with_message(out, sentence)


def _shown(words: list) -> str:
    return _short(shlex.join(words), 300)


def ask_reason(mode: str, facts: dict, why: str) -> str:
    """The prompt's reason: the mode, the command, what a run command does, the region words, and its plan."""
    words = facts["words"]
    flags = region_words(words)

    def where(flag: str, selects: str) -> str:
        values = flags[flag]
        if len(values) == 1 and values[0]:
            return f"{flag} {_short(values[0], 40)}"
        return f"no single {flag} word: {selects} selects it"

    parts = [
        f"Agent guard, mode {mode} ({OVERRIDE}={mode})" + (f": {why}" if why else "") + ".",
        f"`{_shown(words)}` is a run command: --yes starts it, and it bills, deploys, uploads or writes.",
        f"GPU region: {where('--region', 'the shell, .env or the AWS profile')}; data-lake region: "
        f"{where('--src-region', 'SRC_REGION, .env or --region')}"
        + (f"; --profile {_short(flags['--profile'][0], 40)} selects the account" if flags["--profile"] else "")
        + ".",
        f"Its plan is `{_shown([w for w in words if w != '--yes'])}`; the agent runs the plan first.",
        "Answer yes only to start it now.",
    ]
    return " ".join(parts)


def answer(
    value, event: dict, today: dict, facts: dict, env, now: Optional[float] = None, *, can_prompt: bool = True
) -> dict:
    """The hook's answer for claude_hook() of the guard: `today` is the guard's own answer (a deny) of the call, and
    `facts` its words, path, kind, hits and desktop (docs/design/agent-autonomy.md "The module")."""
    mode = str(value or "").strip().lower()
    if mode not in MODES:
        return with_message(
            today,
            f"Agent guard: {OVERRIDE}={_short(mode, 40)!r} is not a mode (unset, on, off, ask "
            "or auto), so the guard is on.",
        )
    if facts.get("desktop"):
        return with_message(
            today, f"Agent guard: the mode {mode} does not apply on the developer desktop, so the guard is on."
        )
    if askable(facts) is not None:
        key = never(facts.get("path") or []) if isinstance(facts.get("words"), list) else None
        if key:
            return with_reason(today, f"The modes ask and auto never ask for or allow `{key}`: {NEVER[key]}.")
        return today
    permission_mode = event.get("permission_mode") if isinstance(event.get("permission_mode"), str) else None
    session_id = event.get("session_id") if isinstance(event.get("session_id"), str) else None
    if mode == "ask":
        verdict, usage, profile, note = judge(mode, facts, permission_mode), None, None, ""
    else:
        verdict, usage, profile, note = _auto(facts, permission_mode, session_id, env, now)
    if verdict.decision == "ask" and not can_prompt:
        verdict = verdict._replace(decision="deny", why=f"{verdict.why}. This agent cannot prompt for a start.")
    log = os.path.join(state_dir(env), AUDIT_NAME)
    try:
        append_audit(log, audit_record(mode, verdict, event, facts, usage, now))
    except OSError as e:
        out = with_reason(
            today, f"Agent guard mode {mode}: the audit log {log} cannot be written ({_why(e)}), so the call is denied."
        )
        return with_message(out, note) if note else out
    if verdict.decision == "ask":
        out = ask_answer(ask_reason(mode, facts, verdict.why))
    elif verdict.decision == "allow":
        out = allow_answer(_allow_reason(facts, verdict), _allow_message(facts, verdict, profile, usage))
    elif profile is None and mode == "auto":
        out = today  # the profile is not usable: mode on, and the note says why
    else:
        out = with_reason(today, f"Agent guard mode {mode}: {verdict.why}.")
    return with_message(out, note) if note else out


def _auto(facts: dict, permission_mode, session_id, env, now: Optional[float]) -> tuple:
    """(verdict, usage, profile, note) of mode auto: the profile, then judge() under the budget's lock."""
    try:
        profile = read_profile(profile_path(env))
    except ProfileError as e:
        return (
            Verdict("deny", f"the profile is not usable: {e}"),
            None,
            None,
            f"Agent guard mode auto: {e}. The guard is on until the operator fixes the profile.",
        )

    checkout = checkout_state() if permission_mode in ALLOW_PERMISSION_MODES else NOT_CHECKED
    # A checkout that is not clean stops every start of the profile: the operator gets a warning, not only the agent
    # the reason
    ref = REVIEWED_REF.removeprefix("refs/remotes/")
    warn = (
        f"Agent guard mode auto: in Claude Code's permission mode {permission_mode} the profile starts nothing alone, "
        f"because {checkout}. Each start gets the profile's otherwise ({profile.otherwise}) until the checkout is "
        f"clean on {ref}: merge the change, or start the agent in a clean checkout on {ref}."
        if permission_mode in ALLOW_PERMISSION_MODES and checkout is not None
        else ""
    )
    # The tested types of the call's stage: read only for a call with --types from a clean checkout (reviewed text)
    tested = stage_types(facts.get("path") or []) if checkout is None and type_words(facts["words"]) else frozenset()
    account = dotenv_account(env)

    def decide(usage: Optional[dict]) -> Verdict:
        return judge("auto", facts, permission_mode, profile, usage, session_id, checkout, tested, account)

    if fcntl is None:
        verdict, usage, note = (
            decide(None),
            None,
            "Agent guard mode auto: this system has no file lock (fcntl), so no budget.",
        )
    elif not session_id:
        verdict, usage, note = decide(None), None, ""
    else:
        try:
            (verdict, usage), note = charge(os.path.join(state_dir(env), STATE_NAME), session_id, decide, now), ""
        except BudgetError as e:
            verdict, usage, note = decide(None), None, f"Agent guard mode auto: {_why(e)}."
    return verdict, usage, profile, " ".join(n for n in (note, warn) if n)


def _allow_reason(facts: dict, verdict: Verdict) -> str:
    flags = region_words(facts["words"])
    return (
        f"Agent guard mode auto ({OVERRIDE}=auto): the profile allows `{verdict.rule}` with --region "
        f"{flags['--region'][0]} and --src-region {flags['--src-region'][0]}, within the session's budget."
    )


def _allow_message(facts: dict, verdict: Verdict, profile: Profile, usage: Optional[dict]) -> str:
    entry = next(e for e in profile.allow if " ".join(e.command) == verdict.rule)
    starts = (usage or {}).get("starts", {}).get(verdict.rule, 0)
    hours = (usage or {}).get("job_hours", 0.0)
    flags = region_words(facts["words"])
    return (
        f"Agent guard mode auto allowed `{_shown(facts['words'])}` (--region {flags['--region'][0]}, "
        f"--src-region {flags['--src-region'][0]}): start {starts} of {entry.max_starts} of `{verdict.rule}`, "
        f"{hours:g} of {profile.max_job_hours:g} job-hours in this session."
    )

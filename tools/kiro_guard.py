#!/usr/bin/env python3
"""kiro_guard.py: the agent guard (tools/agent_guard.py) as a Kiro CLI PreToolUse hook. It adds and removes no rule.

It fails closed: any exit but 2, a crash and a timeout let Kiro run the call, so every error, unjudged call and the
deadline answer 2. The hook prefers /usr/bin/python3 with -I -S: the PATH's python3 can be the agent-writable .venv/bin.
Override: PAI_AGENT_GUARD=off in Kiro's environment. Standard library only (AGENTS.md).
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import re
import shlex
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BLOCK = 2  # the one exit code with which Kiro blocks a tool call
DEADLINE_S = 8  # below the hook timeout of agent-guard.json, after which Kiro runs the call
HOOK_FILE = ".kiro/hooks/agent-guard.json"
KIRO_FILES = (HOOK_FILE, "tools/kiro_guard.py", ".kiro/settings/cli.json")  # in the repository
KIRO_HOME_FILES = (".kiro/settings/cli.json",)  # in the home directory: chat.agentEngine "v2" ignores the hooks
KIRO_DIRS = ("/.kiro/workspace-roots/",)  # the home directory's per-workspace trust and permissions

# Tool names in norm() form: fs_write, fsWrite and FS-Write are one name
SHELL = {"shell", "executebash", "executecmd", "executepwsh"}
WRITE = {"write", "fswrite", "fsappend", "strreplace", "deletefile"}
READ = {"read", "fsread", "readfile"}
# A deferred tool's schema load runs nothing. The tool's own call is a separate event
LOADS = {"toolload"}
AWS = {"useaws", "aws"}
CODE = {"code"}
# In norm() form. imagepath: the image_paths of fs_read's Image mode
PATH_KEYS = {"path", "filepath", "targetfile", "file", "imagepath"}
# The code tool's operations in kiro-cli 3.2.0 (its schema enum). Any other is blocked. initialize_workspace writes
# no file.
CODE_READS = {
    "search_symbols",
    "lookup_symbols",
    "find_references",
    "goto_definition",
    "get_document_symbols",
    "get_diagnostics",
    "get_hover",
    "get_completions",
    "get_code_actions",
    "pattern_search",
    "generate_codebase_overview",
    "search_codebase_map",
    "initialize_workspace",
}
# rename_symbol and apply_code_action can also edit files other than the one that the call names
CODE_WRITES = {"pattern_rewrite", "rename_symbol", "apply_code_action", "format"}


class Unjudged(Exception):
    """The adapter cannot judge the call; the call is blocked."""


def norm(name) -> str:
    return re.sub(r"[_\-\s]", "", str(name).lower())


class SourceOnly(importlib.machinery.SourceFileLoader):
    """Compiles the source and reads no .pyc: no rule protects tools/__pycache__/, and an unchecked-hash .pyc always
    matches."""

    def get_code(self, fullname):
        path = self.get_filename(fullname)
        return self.source_to_code(self.get_data(path), path)


def load_guard():
    """agent_guard.py from its source (python3 -I puts no path on sys.path), with harden() applied."""
    loader = SourceOnly("agent_guard", str(REPO / "tools/agent_guard.py"))
    guard = importlib.util.module_from_spec(importlib.util.spec_from_loader("agent_guard", loader))
    loader.exec_module(guard)
    harden(guard)
    return guard


def harden(guard) -> None:
    """Make the guard protect the Kiro files, without regard to case and also in inline code.
    A no-op when agent_guard.py has KIRO_FILES itself."""
    if hasattr(guard, "KIRO_FILES"):
        return
    home = Path(os.path.expanduser("~"))
    extra = [str(REPO / f) for f in KIRO_FILES] + [str(home / f) for f in KIRO_HOME_FILES]
    guard.GUARD_SUFFIXES = tuple(guard.GUARD_SUFFIXES) + tuple("/" + f for f in KIRO_FILES)
    files, protected, names_guard = guard._guard_files, guard._protected, guard._names_guard
    fold = [False]

    def guard_files():
        out = files() + extra
        return [f.lower() for f in out] if fold[0] else out

    def is_protected(word, cwd, tree=True):
        if not word:
            return False
        if any(d in ("/" + os.path.normpath(os.path.expanduser(word)) + "/").lower() for d in KIRO_DIRS):
            return True
        if protected(word, cwd, tree):
            return True
        fold[0] = True
        try:
            return protected(word.lower(), cwd.lower() if cwd else cwd, tree)
        finally:
            fold[0] = False

    def inline_code(code):
        c = code.lower()
        kiro = (
            "kiro_guard.py" in c
            or "agent-guard.json" in c
            or (".kiro" in c and any(k in c for k in ("settings", "hooks", "workspace-roots")))
        )
        return names_guard(code) or (kiro and bool(guard._CODE_CHANGES.search(code)))

    guard._guard_files, guard._protected, guard._names_guard = guard_files, is_protected, inline_code


def kebab(name: str) -> str:
    return re.sub(r"[_\s]+", "-", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", name.strip().lstrip("-"))).lower()


def aws_command(tool_input: dict) -> str:
    """The AWS CLI call that Kiro's AWS tool makes."""
    service, operation = tool_input.get("service_name"), tool_input.get("operation_name")
    if not (isinstance(service, str) and service.strip() and isinstance(operation, str) and operation.strip()):
        raise Unjudged("the AWS call has no service_name or operation_name")
    params = tool_input.get("parameters")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise Unjudged("the AWS call's parameters are not an object")
    words = ["aws", service.strip(), kebab(operation)]
    for key, value in params.items():
        flag = "--" + kebab(str(key))
        if value is True:
            words.append(flag)
        elif value is not False and value is not None:
            words += [flag, value if isinstance(value, str) else json.dumps(value)]
    return " ".join(shlex.quote(w) for w in words)


def paths_in(node) -> list[str]:
    """Every file path in a tool_input: the values and list items under the PATH_KEYS."""
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            if norm(key) in PATH_KEYS or norm(key) in {k + "s" for k in PATH_KEYS}:
                items = value if isinstance(value, list) else [value]
                found += [v for v in items if isinstance(v, str) and v.strip()]
            else:
                found += paths_in(value)
    elif isinstance(node, list):
        for item in node:
            found += paths_in(item)
    return found


def unrooted(paths: list[str], cwd: str) -> list[str]:
    """The relative paths whose first folder is not in the cwd: Kiro can resolve them in another workspace root.
    ~ and absolute paths are judged as they are."""
    out = []
    for p in paths:
        if os.path.isabs(p) or p.startswith("~"):
            continue
        first = os.path.normpath(p).split(os.sep)[0]
        if first not in (".", "..") and not os.path.lexists(os.path.join(cwd, first)):
            out.append(p)
    return out


def unrooted_reason(tool: str, paths: list[str]) -> str:
    return (
        f"{tool} names `{paths[0]}`, a relative path whose first folder is not in the event's cwd: Kiro can resolve "
        f"it in another workspace root, which the event does not name (an absolute path is judged)"
    )


def directories(event_cwd: str, tool_input: dict) -> list:
    """Where a shell call runs: the event's cwd, or the call's own working_dir / cwd joined onto it."""
    own = [tool_input.get(k) for k in ("working_dir", "cwd")]
    if any(v is not None and not isinstance(v, str) for v in own):
        raise Unjudged("the shell call's directory is not a string")
    far = unrooted([v for v in own if v], event_cwd)
    if far:
        raise Unjudged(unrooted_reason("the shell call", far))
    return [os.path.join(event_cwd, os.path.expanduser(v)) for v in own if v] or [event_cwd]


def judge(event: dict, guard) -> tuple[list, list[str], str]:
    """(the guard's hits, the adapter's own reasons to block, the command for the reason text)."""
    if event.get("hook_event_name") != "PreToolUse":
        raise Unjudged("the event is not a PreToolUse event")
    tool, tool_input = event.get("tool_name"), event.get("tool_input")
    if not isinstance(tool, str) or not tool:
        raise Unjudged("the event has no tool_name")
    if not isinstance(tool_input, dict):
        raise Unjudged(f"the {tool} call has no tool_input object")
    cwd = event.get("cwd")
    if not isinstance(cwd, str) or not os.path.isabs(cwd):  # relative paths in the call need it
        raise Unjudged(f"the {tool} event has no absolute cwd")
    kind = norm(tool)
    if kind in LOADS:
        ids = tool_input.get("tool_ids")
        if not (isinstance(ids, list) and ids and all(isinstance(i, str) and i.strip() for i in ids)):
            raise Unjudged(f"the {tool} call names no tool_ids")
        return [], [], ""
    if kind in SHELL or kind in AWS:
        command = tool_input.get("command") if kind in SHELL else aws_command(tool_input)
        if not isinstance(command, str) or not command.strip():
            raise Unjudged(f"the {tool} call has no command")
        dirs = directories(cwd, tool_input) if kind in SHELL else [cwd]
        return [h for d in dirs for h in guard.decide(command, cwd=d)], [], command
    if kind in READ:
        paths = paths_in(tool_input)
        if not paths:
            raise Unjudged(f"the {tool} call names no file")
        far = unrooted(paths, cwd)
        return guard.secret_file_reads(tool, paths, cwd, tree=True), [unrooted_reason(tool, far)] if far else [], ""
    if kind in WRITE or kind in CODE:
        operation = tool_input.get("operation") if kind in CODE else None
        if kind in CODE:
            if operation in CODE_READS:  # a read of a secret file of the desktop, or a search of its folder
                paths = paths_in(tool_input) or ([cwd] if operation == "pattern_search" else [])
                far = unrooted(paths, cwd)
                own = [unrooted_reason(f"{tool} {operation}", far)] if far else []
                return guard.secret_file_reads(f"{tool} {operation}", paths, cwd, tree=True), own, ""
            if operation not in CODE_WRITES:
                raise Unjudged(f"the code operation {operation!r} is not one the adapter knows")
        paths = paths_in(tool_input)
        if not paths:
            raise Unjudged(f"the {tool} call names no file")
        tree = kind in CODE or kind == "deletefile"  # a directory that holds a guard file is a guard file
        hits = [
            guard.Hit(f"{tool} of `{p}` changes the agent guard or its settings", guard.GUARD)
            for p in paths
            if guard._protected(p, cwd, tree=tree)
        ]
        far = unrooted(paths, cwd) if tree else []  # one file's write: the guard's rules judge its name in any root
        return hits, [unrooted_reason(tool, far)] if far else [], ""
    raise Unjudged(f"{tool} is not a tool the adapter knows")


def reason(guard, hits: list, own: list[str], command: str) -> str:
    parts = []
    if hits:
        text = guard.reason(hits, command)
        parts.append(
            text.replace("PAI_AGENT_GUARD=off claude", "PAI_AGENT_GUARD=off kiro-cli chat").replace(
                "Claude Code", "Kiro CLI"
            )
        )
    for text in own:
        parts.append(
            f"Agent guard (tools/kiro_guard.py): {text}. The adapter fails closed: it blocks a call that it "
            f"cannot judge. Stop and ask the operator."
        )
    return " ".join(parts)


def run(raw: str, env) -> tuple[int, str, str]:
    """(exit code, stdout, stderr) for Kiro's raw event."""
    guard = load_guard()
    try:
        event = json.loads(raw)
        if not isinstance(event, dict):
            raise Unjudged("the hook event is not a JSON object")
        hits, own, command = judge(event, guard)
    except Unjudged as e:
        hits, own, command = [], [str(e)], ""
    except Exception as e:  # json that does not parse, a gap in the guard's splitting
        hits, own, command = [], [f"{type(e).__name__}: {e}"], ""
    if not hits and not own:
        return 0, "", ""
    text = reason(guard, hits, own, command)
    if guard.guard_off(env):
        return 0, f"Agent guard is off ({guard.OVERRIDE}=off): {text}\n", ""
    return BLOCK, "", text + "\n"


def _deadline(signum, frame):
    raise TimeoutError(f"no answer in {DEADLINE_S} s")


def main() -> int:
    try:
        if hasattr(signal, "SIGALRM"):
            signal.signal(signal.SIGALRM, _deadline)
            signal.alarm(DEADLINE_S)
        code, out, err = run(sys.stdin.read(), os.environ)
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
        sys.stdout.write(out)
        sys.stderr.write(err)
        return code
    except BaseException as e:  # fail closed: any error, the deadline and an interrupt block the call
        try:
            print(
                f"Agent guard (tools/kiro_guard.py): {type(e).__name__}: {e}. The adapter fails closed and blocks "
                f"the call. Stop and ask the operator.",
                file=sys.stderr,
            )
        except BaseException:
            pass
        return BLOCK


if __name__ == "__main__":
    sys.exit(main())

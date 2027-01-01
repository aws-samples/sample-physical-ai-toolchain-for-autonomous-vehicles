#!/usr/bin/env python3
"""Adapt Codex PreToolUse events to the canonical Claude Code agent guard."""

from __future__ import annotations

import json
import importlib.machinery
import importlib.util
import os
import re
import shlex
import sys
import threading
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[2]
GUARD = REPO / "tools" / "agent_guard.py"
PATCH_PATH = re.compile(
    r"^\*\*\* (?:Add|Delete|Update) File: (.+)$|^\*\*\* Move to: (.+)$|"
    r"^diff --git a/(\S+) b/(\S+)$|^(?:---|\+\+\+) (?:[ab]/)?(\S+)$|"
    r"^(?:rename|copy) (?:from|to) (\S+)$",
    re.M,
)
APPLY_PATCH_WORD = re.compile(r"(?<![\w.-])apply_patch(?![\w.-])")
CODEX_GUARD_NAME = ".codex"
PYTHON_REPL = re.compile(r"(?:python|pypy|\U0001d70bthon)[0-9.]*$")
SHELL_OPERATORS = re.compile(r"(?:^|[\n;&|()])\s*")
# A process listing can feed a literal awk regex filter that prints a field or a substring of it.
# Other awk programs go through the usual interactive check.
_LISTING_ARG = r"(?:[\w./,:%-]+|'[^'\r\n]*')"
_AWK_MATCH = r"(?:\$[0-9]+\s*!?~\s*)?/[^/'\\\r\n]+/"
_AWK_FIELD = r"\$[0-9]+"
_PROCESS_FILTER = re.compile(
    rf"\s*(?:pgrep|ps)(?:[ \t]+{_LISTING_ARG})+[ \t]*\|[ \t]*awk[ \t]+'"
    rf"{_AWK_MATCH}(?:\s*(?:&&|\|\|)\s*{_AWK_MATCH})*\s*"
    rf"\{{\s*print\s+(?:{_AWK_FIELD}|substr\(\s*{_AWK_FIELD}\s*,\s*[0-9]+\s*,\s*[0-9]+\s*\))\s*\}}\s*'\s*"
)
SSH_VALUE_OPTIONS = {
    "-B",
    "-b",
    "-c",
    "-D",
    "-E",
    "-e",
    "-F",
    "-I",
    "-i",
    "-J",
    "-L",
    "-l",
    "-m",
    "-O",
    "-o",
    "-p",
    "-Q",
    "-R",
    "-S",
    "-W",
    "-w",
}
NODE_CODE_OPTIONS = {"-e", "--eval", "-p", "--print"}
NODE_VALUE_OPTIONS = {"-r", "--require", "--import", "--loader", "--conditions", "--inspect-port"}
GUARD_TIMEOUT_SECONDS = 8
# Tool arguments that preserve the native shell and its environment for the profile's start command.
AUTO_SHELL_FIELDS = {
    "cmd",
    "command",
    "justification",
    "login",
    "max_output_tokens",
    "prefix_rule",
    "sandbox_permissions",
    "tty",
    "workdir",
    "yield_time_ms",
}


class UnsupportedCall(ValueError):
    """A guard decision with an operator-safe explanation."""


def deny(reason: str) -> dict:
    """Return a Codex PreToolUse denial."""
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def codex_wording(answer: dict) -> dict:
    """Use Codex names and its real process-level override in a guard answer."""
    text = json.dumps(answer)
    text = text.replace(
        "start Claude Code as PAI_AGENT_GUARD=off claude",
        "start Codex as PAI_AGENT_GUARD=off codex",
    )
    return json.loads(text.replace("Claude Code", "Codex"))


class SourceOnly(importlib.machinery.SourceFileLoader):
    """Compile the file's own source and read no bytecode cache: the default loader runs a .pyc of tools/__pycache__/
    in place of the source when its header matches (an unchecked-hash .pyc always matches)."""

    def get_code(self, fullname):
        path = self.get_filename(fullname)
        return self.source_to_code(self.get_data(path), path)


def canonical_guard() -> ModuleType:
    """Load the canonical guard from its source in this isolated Python process."""
    loader = SourceOnly("_physical_ai_agent_guard", str(GUARD))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("_physical_ai_agent_guard", loader))
    loader.exec_module(module)
    extend_codex_guard(module)
    return module


def extend_codex_guard(module: ModuleType) -> None:
    """Use the Codex paths from the pending canonical guard patch."""
    if getattr(module, "_CODEX_GUARD_EXTENDED", False):
        return
    module._CODEX_GUARD_EXTENDED = True
    original_guard_files = module._guard_files
    original_names_guard = module._names_guard
    original_protected = module._protected

    def guard_files() -> list[str]:
        home = os.path.expanduser("~")
        return [
            *original_guard_files(),
            str(module.REPO / ".codex"),
            os.path.join(home, ".codex"),
        ]

    def same_file(left: str, right: str) -> bool:
        try:
            return os.path.samefile(left, right)
        except OSError:
            return False

    def protected(word: str, cwd: str | None, tree: bool = True) -> bool:
        if original_protected(word, cwd, tree):
            return True
        path = os.path.expanduser(word)
        if not os.path.isabs(path):
            if cwd is None:
                return False
            path = os.path.join(cwd, path)
        paths = (os.path.normpath(path), os.path.realpath(path))
        roots = (str(module.REPO / ".codex"), os.path.join(os.path.expanduser("~"), ".codex"))
        for candidate in paths:
            for root in roots:
                if candidate == root or candidate.startswith(root.rstrip("/") + os.sep):
                    return True
            candidate_path = Path(candidate)
            for parent in (candidate_path, *candidate_path.parents):
                if not parent.exists():
                    continue
                if any(same_file(str(parent), root) for root in roots):
                    return True
        return False

    def names_guard(code: str) -> bool:
        return original_names_guard(code) or (
            CODEX_GUARD_NAME in code.lower() and bool(module._CODE_CHANGES.search(code))
        )

    module._guard_files = guard_files
    module._names_guard = names_guard
    module._protected = protected


def in_guard_checkout(cwd: str | None) -> bool:
    """Automatic starts must run in the checkout that the shared policy checks."""
    if not cwd or not os.path.isabs(cwd):
        return False
    directory = Path(cwd).resolve()
    return next((p for p in (directory, *directory.parents) if (p / ".git").exists()), None) == REPO


def call_guard(events: list[dict], *, auto_start: bool = False) -> dict | None:
    """Call the canonical guard for each distinct event and return its first answer."""
    result = {}

    def invoke() -> None:
        try:
            guard = canonical_guard()
            answer = None
            for event in events:
                if auto_start:
                    answer = guard.claude_hook(event, os.environ, can_prompt=False)
                    if answer is not None:
                        decision = answer["hookSpecificOutput"]["permissionDecision"]
                        if decision == "allow":
                            # An unqualified "allow" is unsupported by Codex. Its own permissions still apply.
                            answer = {"systemMessage": answer["systemMessage"]}
                        elif decision != "deny":
                            answer = deny("Codex needs an explicit profile allow for this start.")
                else:
                    answer = guard.hook(event, os.environ)
                if answer is not None:
                    break
            result["answer"] = answer
        except Exception as error:
            result["error"] = error

    thread = threading.Thread(target=invoke, daemon=True)
    thread.start()
    thread.join(GUARD_TIMEOUT_SECONDS)
    if thread.is_alive():
        return deny(f"Agent guard did not complete within {GUARD_TIMEOUT_SECONDS} seconds. Stop and ask the operator.")
    error = result.get("error")
    if error is not None:
        return deny(f"Agent guard did not complete: {type(error).__name__}. Stop and ask the operator.")
    answer = result.get("answer")
    if answer is None:
        return None
    if not isinstance(answer, dict):
        return deny("Agent guard returned an invalid answer. Stop and ask the operator.")
    return codex_wording(answer)


def patch_command(patch: str) -> str:
    """Represent a Codex patch as one file-write command for the canonical guard."""
    if not isinstance(patch, str):
        raise ValueError("the apply_patch input has no patch text")
    paths = []
    for match in PATCH_PATH.finditer(patch):
        for path in match.groups():
            if path:
                path = os.path.normpath(path.rstrip("\r").strip())
            if path and path != "/dev/null" and path not in paths:
                paths.append(path)
    if not paths:
        raise ValueError("the apply_patch input has no file target")
    return "touch -- " + " ".join(shlex.quote(path) for path in paths)


def one_text_field(tool_input: dict, expected: str, forbidden: str) -> str:
    """Read one tool-specific text key and reject an ambiguous payload."""
    if expected in tool_input and forbidden in tool_input:
        raise ValueError(f"the tool input has conflicting {expected} and {forbidden} keys")
    value = tool_input.get(expected)
    if not isinstance(value, str):
        raise ValueError(f"the tool input has no {expected} text")
    return value


def patch_text(tool_input: dict, required: bool = False) -> str | None:
    """Read one patch field and reject conflicting representations."""
    if "command" in tool_input and "patch" in tool_input:
        raise ValueError("the patch input has conflicting command and patch keys")
    value = tool_input.get("patch", tool_input.get("command"))
    if value is None and not required:
        return None
    if not isinstance(value, str):
        raise ValueError("the patch input has no patch text")
    return value


def event_cwd(event: dict, tool_input: dict) -> str | None:
    """Return the directory where the tool command or edit runs."""
    cwd = event.get("cwd") if isinstance(event.get("cwd"), str) else None
    workdir = tool_input.get("workdir")
    if not isinstance(workdir, str) or not workdir:
        return cwd
    if os.path.isabs(workdir):
        return os.path.normpath(workdir)
    if cwd is None:
        raise ValueError("a relative workdir has no event cwd")
    return os.path.normpath(os.path.join(cwd, workdir))


def patch_write_commands(command: str) -> list[str]:
    """Return separate file-write commands for any inline patch body."""
    marker = command.find("*** Begin Patch")
    if marker >= 0:
        return [patch_command(command[marker:])]
    if APPLY_PATCH_WORD.search(command):
        raise ValueError("an apply_patch call has no inline patch body")
    return []


def command_is_interactive(command: str) -> bool:
    """Return whether a shell command can accept later, unguarded input."""
    if _PROCESS_FILTER.fullmatch(command):
        return False
    # A single-quoted search pattern is literal shell data. Keep checking any following command.
    # The canonical guard receives the original text in both cases. Blanks only, no newline: after a newline the
    # quoted word is the name of the next command.
    command = re.sub(r"^(\s*(?:rg|grep)[ \t]+(?:-[inHFw]+[ \t]+)*)'(?!-)[^']*'(?=\s|$)", r"\1PATTERN", command)
    for text in SHELL_OPERATORS.split(command):
        if not text.strip():
            continue
        try:
            words = shlex.split(text)
        except ValueError:
            continue
        # Check every command of the line: one that ends on its own does not clear the commands after it.
        if words and segment_is_interactive(os.path.basename(words[0]), words[1:]):
            return True
    return False


def segment_is_interactive(name: str, args: list[str]) -> bool:
    """Return whether one command of a shell line starts an interpreter that can read later input."""
    if name in {"bash", "sh", "zsh"}:
        if any(arg == "-i" or (arg.startswith("-") and "i" in arg[1:]) for arg in args):
            return True
        if "-s" in args or not any(not arg.startswith("-") for arg in args):
            return not any(arg == "-c" or (arg.startswith("-") and "c" in arg[1:]) for arg in args)
        return False
    if PYTHON_REPL.fullmatch(name):
        if args in (["--version"], ["-V"]):
            return False
        inspect = False  # -i starts the REPL after the script or the -c / -m code
        index = 0
        while index < len(args):
            arg = args[index]
            if arg == "-":
                return True
            if arg == "--":
                return inspect or index + 1 == len(args)
            if not arg.startswith("-"):
                return inspect
            index += 1
            if arg.startswith("--"):
                continue
            # A short-option cluster: the rest of the word after c, m, W or X is that option's value.
            for position, flag in enumerate(arg[1:], 1):
                if flag == "i":
                    inspect = True
                elif flag in "cm":
                    return inspect
                elif flag in "WX":
                    if position == len(arg) - 1:
                        index += 1
                    break
        return True
    if name in {"node", "nodejs"}:
        index = 0
        while index < len(args):
            arg = args[index]
            if arg in NODE_CODE_OPTIONS or any(arg.startswith(option + "=") for option in NODE_CODE_OPTIONS):
                return False
            if arg in NODE_VALUE_OPTIONS:
                index += 2
                continue
            if arg == "--":
                return index + 1 == len(args)
            if not arg.startswith("-"):
                return False
            index += 1
        return True
    if name == "ssh":
        host_seen = False
        index = 0
        while index < len(args):
            arg = args[index]
            if not host_seen and arg in SSH_VALUE_OPTIONS:
                index += 2
                continue
            if not host_seen and arg.startswith("-"):
                index += 1
                continue
            if not host_seen:
                host_seen = True
                index += 1
                continue
            return False
        return host_seen
    return False


def main() -> int:
    """Read one Codex hook event, call the canonical guard, and print its answer."""
    try:
        event = json.loads(sys.stdin.read())
        if not isinstance(event, dict):
            raise ValueError("the hook event is not a JSON object")
        tool = event.get("tool_name")
        tool_input = event.get("tool_input")
        if not isinstance(tool_input, dict):
            raise ValueError("the tool input is not a JSON object")
        cwd = event_cwd(event, tool_input)
        commands = []
        # These built-ins interact only with this conversation or its local timer.
        if tool in ("request_user_input_async", "send_message_to_user_async", "clocksleep"):
            return 0
        if tool == "Bash":
            command = one_text_field(tool_input, "command", "cmd")
            if command_is_interactive(command):
                raise UnsupportedCall("the adapter could not rule out an interactive interpreter in this command")
            commands = [command, *patch_write_commands(command)]
        elif str(tool).endswith("exec_command"):
            command = one_text_field(tool_input, "cmd", "command")
            if tool_input.get("tty") is True:
                raise UnsupportedCall("an interactive exec_command has no guard for later input")
            if command_is_interactive(command):
                raise UnsupportedCall("the adapter could not rule out an interactive interpreter in this command")
            commands = [command, *patch_write_commands(command)]
        elif str(tool).endswith("write_stdin"):
            chars = tool_input.get("chars", "")
            if not isinstance(chars, str):
                raise ValueError("the write_stdin input text is invalid")
            if chars:
                raise UnsupportedCall("write_stdin can send unguarded interactive input")
            return 0
        elif tool in {"Edit", "Write"}:
            patch = patch_text(tool_input)
            paths = []
            for key in ("file_path", "notebook_path"):
                if key not in tool_input:
                    continue
                path = tool_input[key]
                if not isinstance(path, str) or not path:
                    raise ValueError(f"the edit input has an invalid {key}")
                paths.append(path)
            commands = ["touch -- " + shlex.quote(path) for path in paths]
            if patch is not None:
                commands.append(patch_command(patch))
            if not commands:
                raise ValueError("the edit input has neither a file path nor patch text")
        elif str(tool).endswith("apply_patch"):
            patch = patch_text(tool_input, required=True)
            commands = [patch_command(patch)]
        else:
            raise UnsupportedCall("the hook event has an unsupported tool name")

        # Only hook metadata identifies the session and its permissions. Tool arguments cannot select a budget.
        metadata = {key: event.get(key) for key in ("session_id", "permission_mode", "tool_use_id", "transcript_path")}
        guard_events = [
            {**metadata, "tool_name": "Bash", "tool_input": {"command": command}, "cwd": cwd} for command in commands
        ]
        auto_candidate = (
            os.environ.get("PAI_AGENT_GUARD", "").strip().lower() == "auto"
            and tool in ("Bash", "exec_command")
            and len(commands) == 1
            and "--yes" in commands[0]
            and not tool_input.get("tty")
            and tool_input.keys() <= AUTO_SHELL_FIELDS
            and in_guard_checkout(cwd)
        )
        # The profile counts a start when the guard allows it, and the sandbox has no network: a start that asks for
        # less than escalated permissions never reaches the budget. A tool without the field is judged as before.
        sandboxed = tool_input.get("sandbox_permissions", "require_escalated") != "require_escalated"
        answer = call_guard(guard_events, auto_start=auto_candidate and not sandboxed)
        decision = (answer or {}).get("hookSpecificOutput", {})
        if auto_candidate and sandboxed and decision.get("permissionDecision") == "deny":
            reason = decision.get("permissionDecisionReason", "")
            answer = deny(f"{reason} In auto mode, run the start again with escalated sandbox permissions.")
        if answer:
            print(json.dumps(answer))
    except UnsupportedCall as error:
        print(json.dumps(deny(f"Codex agent guard: {error}. Stop and ask the operator.")))
    except Exception as error:
        reason = (
            f"Codex agent-guard adapter could not check the call: {type(error).__name__}. Stop and ask the operator."
        )
        print(json.dumps(deny(reason)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

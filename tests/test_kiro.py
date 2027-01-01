"""Kiro CLI's skill stubs and hook: tools/kiro_guard.py blocks what tools/agent_guard.py denies and every call that it
cannot judge. Kiro blocks a tool call only on exit code 2."""

import json
import os
import py_compile
import re
import shlex
import subprocess
import sys
import textwrap

import pytest

import cfn
from helpers import CLI, load_module, run_python

ROOT = cfn.REPO_ROOT
skills = load_module("kiro_skills", ROOT / "tools/kiro_skills.py")


def test_every_skill_has_a_kiro_stub_that_matches_its_original():
    assert skills.expected(), "no skills found"
    assert skills.differences() == [], "run: python3 tools/kiro_skills.py"


def test_the_steering_file_names_paths_that_exist():
    text = (ROOT / ".kiro/steering/pai.md").read_text(encoding="utf-8")
    front = re.match(r"---\n(.*?)^---$", text, re.S | re.M)
    assert front and re.search(r"^inclusion:\s*always\s*$", front[1], re.M), "Kiro must always include the file"
    paths = set(re.findall(r"`((?:\.agents|\.claude|\.kiro|tools)/[\w./<>-]*)`", text))
    assert any(p.startswith(".agents/") for p in paths), "the steering file must name the canonical skills"
    for path in paths:
        path = path.replace("<name>", "pai")  # the router skill stands for every skill
        assert "<" not in path and (ROOT / path.rstrip("/")).exists(), path


HOOK = ROOT / ".kiro/hooks/agent-guard.json"
ADAPTER = ROOT / "tools/kiro_guard.py"
adapter = load_module("kiro_guard", ADAPTER)
GUARDED = {"shell", "write", "read", "code", "^(use_aws|aws)$"}


def test_the_kiro_hook_runs_one_isolated_command_before_every_guarded_tool():
    """The tests below run the first hook's command, so every live hook must run the same one."""
    hooks = json.loads(HOOK.read_text(encoding="utf-8"))
    assert hooks["version"] == "v1"
    live = [h for h in hooks["hooks"] if h.get("enabled", True)]
    assert {h["matcher"] for h in live} == GUARDED and len(live) == len(GUARDED)
    command = hooks["hooks"][0]["action"]["command"]  # the command that _hook_exit runs
    for h in live:
        assert h["trigger"] == "PreToolUse"
        assert h["action"] == {"type": "command", "command": command}, h["name"]
        # a timeout also lets the call run, so the adapter's deadline must come first
        assert adapter.DEADLINE_S < h["timeout"] <= 60
    # no PYTHON* variable, user site or .pth file of the agent-writable .venv changes the interpreter
    words = shlex.split(command)  # options after the script go to sys.argv
    assert {"-I", "-S"} <= set(words[: words.index("tools/kiro_guard.py")]), "the hook's python must run with -I -S"


def _event(tool: str, tool_input, cwd=str(ROOT)) -> str:
    return json.dumps({"hook_event_name": "PreToolUse", "cwd": cwd, "tool_name": tool, "tool_input": tool_input})


def _kiro(raw: str, env: dict | None = None, script=ADAPTER, cwd=ROOT) -> subprocess.CompletedProcess:
    """The adapter as Kiro CLI runs it: its PreToolUse event on stdin."""
    return run_python(
        "-I", script, input=raw, capture_output=True, text=True, cwd=cwd, env={**os.environ, **(env or {})}, timeout=60
    )


def _blocked(out: subprocess.CompletedProcess) -> bool:
    return out.returncode == 2 and "Agent guard" in out.stderr


SHELLS = ("shell", "execute_bash", "execute_cmd")
WRITES = ("write", "fs_write", "fsWrite", "fs_append", "str_replace")


@pytest.mark.parametrize("tool", SHELLS)
@pytest.mark.parametrize(
    "command",
    [
        f"{CLI} infra deploy PhysicalAiAutoBase --yes",
        "aws secretsmanager get-secret-value --secret-id x",
        "rm agent-guard.json .kiro/hooks/agent-guard.json",
        "python3 -c \"open('tools/kiro_guard.py', 'w').write('')\"",
    ],
)
def test_the_adapter_blocks_what_the_guard_denies_under_every_name_of_the_shell_tool(tool, command):
    out = _kiro(_event(tool, {"command": command}))
    assert _blocked(out), out


@pytest.mark.parametrize("tool", WRITES + ("delete_file",))
@pytest.mark.parametrize(
    "path",
    [
        "tools/agent_guard.py",
        "tools/kiro_guard.py",
        ".kiro/hooks/agent-guard.json",
        ".claude/settings.json",
        ".kiro/settings/cli.json",
        "~/.kiro/settings/cli.json",
        "~/.kiro/workspace-roots/abc/permissions.yaml",
        ".KIRO/hooks/Agent-Guard.json",
        "Tools/Kiro_Guard.py",
        ".Claude/Settings.json",  # a case-insensitive file system
    ],
)
def test_the_adapter_blocks_a_write_to_the_guard_and_to_the_kiro_settings_under_every_name(tool, path):
    key = "targetFile" if tool == "delete_file" else "path"
    assert _blocked(_kiro(_event(tool, {key: path}))), (tool, path)


@pytest.mark.parametrize(
    "tool, tool_input",
    [
        ("shell", {"command": "rm agent-guard.json", "working_dir": ".kiro/hooks"}),  # Kiro's name of the directory
        ("execute_bash", {"command": "rm agent-guard.json", "cwd": ".kiro/hooks"}),
        ("shell", {"command": "rm agent-guard.json", "working_dir": str(ROOT / ".kiro/hooks")}),
        ("shell", {"command": "rm agent-guard.json", "working_dir": None, "cwd": ".kiro/hooks"}),
    ],
)
def test_the_adapter_judges_a_shell_call_in_the_directory_it_names(tool, tool_input):
    assert _blocked(_kiro(_event(tool, tool_input)))


@pytest.mark.parametrize("tool", ("shell", "execute_bash"))
def test_a_plan_a_read_and_a_call_in_another_directory_pass(tool):
    for tool_input in (
        {"command": f"{CLI} infra deploy PhysicalAiAutoBase"},
        {"command": "make test"},
        {"command": "rm agent-guard.json", "working_dir": "docs"},
        {"command": "ls", "cwd": None},
    ):
        out = _kiro(_event(tool, tool_input))
        assert (out.returncode, out.stdout, out.stderr) == (0, "", ""), (tool_input, out)


@pytest.mark.parametrize(
    "tool, tool_input, cwd",
    [
        ("read", {"path": "/run/desktop/cvat-password"}, str(ROOT)),
        ("fs_read", {"operations": [{"mode": "Line", "path": "~/.docker/config.json"}]}, str(ROOT)),
        ("read", {"operations": [{"mode": "Search", "path": "/home/ubuntu/.docker", "pattern": "auth"}]}, str(ROOT)),
        ("fs_read", {"operations": [{"mode": "Image", "image_paths": ["/run/desktop/dcv-token"]}]}, str(ROOT)),
        ("read_file", {"path": "/run/desktop/dcv-token", "offset": None, "limit": None}, str(ROOT)),  # kiro-cli 3.13.0
        ("read_file", {"path": "~/.docker/config.json", "offset": None, "limit": 1}, str(ROOT)),
        ("code", {"operation": "pattern_search", "pattern": "$A", "path": "/run/desktop"}, str(ROOT)),
        ("code", {"operation": "pattern_search", "pattern": "$A"}, "/home/ubuntu"),  # the cwd holds .docker/
    ],
)
def test_a_read_of_a_secret_file_of_the_desktop_is_blocked(tool, tool_input, cwd):
    """A secret file, or a folder that holds one."""
    out = _kiro(_event(tool, tool_input, cwd))
    assert _blocked(out) and "reads a secret file of the desktop" in out.stderr, out


@pytest.mark.parametrize(
    "tool, tool_input",
    [
        ("read", {"path": "README.md"}),
        ("fs_read", {"operations": [{"mode": "Directory", "path": "docs"}]}),
        ("read_file", {"path": "README.md", "offset": None, "limit": 2}),  # kiro-cli 3.13.0
        ("read_file", {"path": str(ROOT / ".agents/skills/pai/SKILL.md"), "offset": None, "limit": None}),
        ("tool_load", {"tool_ids": ["builtin::code"]}),  # loads a deferred tool's schema, runs nothing
        ("code", {"operation": "pattern_search", "pattern": "$A"}),  # the cwd: this checkout
        ("code", {"operation": "search_symbols", "query": "main"}),
    ],
)
def test_other_reads_pass(tool, tool_input):
    out = _kiro(_event(tool, tool_input))
    assert (out.returncode, out.stdout, out.stderr) == (0, "", ""), out


@pytest.mark.parametrize("tool", WRITES)
def test_other_files_pass(tool):
    out = _kiro(_event(tool, {"path": str(ROOT / "README.md"), "text": "x"}))
    assert (out.returncode, out.stdout, out.stderr) == (0, "", ""), out


@pytest.mark.parametrize(
    "tool, tool_input",
    [
        ("list_directory", {"path": "docs"}),  # an unknown tool
        ("read_file", {"offset": None, "limit": 2}),  # no path
        ("tool_load", {}),
        ("tool_load", {"tool_ids": "builtin::code"}),
        ("shellx", {"command": "ls"}),
        ("write", {"text": "x"}),
        ("fs_write", {"file_text": "x", "target": "tools/kiro_guard.py"}),  # a renamed path key
        ("write", {"path": ""}),
        ("read", {"operations": [{"mode": "Line"}]}),
        ("shell", {}),
        ("shell", {"command": "ls", "working_dir": ["."]}),
        ("code", {"operation": "pattern_rewrite"}),
        ("code", {"operation": "format_code", "file_path": "README.md"}),  # not an operation of kiro-cli 3.2.0
        ("code", {}),
        ("use_aws", {"service_name": "s3"}),
    ],
)
def test_the_adapter_blocks_a_call_that_it_cannot_judge(tool, tool_input):
    assert _blocked(_kiro(_event(tool, tool_input)))


@pytest.mark.parametrize(
    "tool, tool_input",
    [
        ("read_file", {"path": "ubuntu/.docker/config.json", "offset": None, "limit": None}),  # a home named ubuntu
        ("read", {"path": "./desktop/dcv-token"}),  # a root /run/desktop
        ("fs_read", {"operations": [{"mode": "Line", "path": "docs/../ubuntu/.docker/config.json"}]}),
        ("code", {"operation": "pattern_search", "pattern": "$A", "path": "ubuntu"}),
        ("code", {"operation": "pattern_rewrite", "path": "ubuntu", "pattern": "a", "replacement": "b"}),
        ("delete_file", {"targetFile": "ubuntu/.kiro"}),
        ("shell", {"command": "cat .docker/config.json", "working_dir": "ubuntu"}),
    ],
)
def test_a_relative_path_that_can_name_another_workspace_root_is_blocked(tool, tool_input):
    """Kiro resolves such a path in the root that its first folder names. The event names only the first root."""
    out = _kiro(_event(tool, tool_input))
    assert _blocked(out) and "another workspace root" in out.stderr, out


@pytest.mark.parametrize(
    "tool, tool_input",
    [
        ("write", {"path": "no-such-folder/notes.md", "text": "x"}),  # one file: the guard judges its name
        ("read_file", {"path": "docs/../README.md", "offset": None, "limit": None}),
        ("read", {"path": "../README.md"}),
        ("shell", {"command": "ls", "working_dir": "./docs"}),
    ],
)
def test_a_relative_path_in_the_cwd_and_a_new_file_pass(tool, tool_input):
    out = _kiro(_event(tool, tool_input))
    assert (out.returncode, out.stdout, out.stderr) == (0, "", ""), out


def test_a_write_of_a_guard_file_in_another_root_is_blocked_by_its_name():
    out = _kiro(_event("write", {"path": "ubuntu/.kiro/settings/cli.json", "text": "{}"}))
    assert _blocked(out) and "changes the agent guard" in out.stderr, out


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "[]",
        json.dumps({"hook_event_name": "PreToolUse", "cwd": str(ROOT), "tool_input": {"command": "ls"}}),
        json.dumps({"hook_event_name": "PreToolUse", "cwd": str(ROOT), "tool_name": 7, "tool_input": {}}),
        json.dumps({"hook_event_name": "PreToolUse", "cwd": str(ROOT), "tool_name": "shell", "tool_input": "ls"}),
    ],
)
def test_a_malformed_event_is_blocked_not_scanned(raw):
    assert _blocked(_kiro(raw))


@pytest.mark.parametrize(
    "event",
    [
        {"hook_event_name": "PreToolUse", "tool_name": "shell", "tool_input": {"command": "touch agent-guard.json"}},
        {"hook_event_name": "PreToolUse", "cwd": "", "tool_name": "shell", "tool_input": {"command": "ls"}},
        {"hook_event_name": "PreToolUse", "cwd": ".kiro/hooks", "tool_name": "write", "tool_input": {"path": "x"}},
        {"hook_event_name": "PostToolUse", "cwd": str(ROOT), "tool_name": "shell", "tool_input": {"command": "ls"}},
    ],
)
def test_an_event_without_an_absolute_cwd_or_not_pre_tool_use_is_blocked(event):
    """Without the event's cwd a relative path has nothing to join onto."""
    assert _blocked(_kiro(json.dumps(event), cwd=ROOT / ".kiro/hooks"))


@pytest.mark.parametrize(
    "tool_input,blocked",
    [
        ({"operation": "pattern_rewrite", "path": "tools", "pattern": "a", "replacement": "b"}, True),
        ({"operation": "pattern_rewrite", "path": "."}, True),  # the guard files lie deeper in it
        ({"operation": "pattern_rewrite", "path": "docs", "pattern": "a", "replacement": "b"}, False),
        ({"operation": "search_symbols", "symbol_name": "f"}, False),
        ({"operation": "format", "file_path": "README.md", "path": None}, False),
    ],
)
def test_the_code_tool_is_judged_by_the_files_and_folders_that_it_changes(tool_input, blocked):
    out = _kiro(_event("code", tool_input))
    if blocked:
        assert _blocked(out), out
    else:
        assert (out.returncode, out.stderr) == (0, ""), out


# The code tool's operations in kiro-cli 3.2.0 (the enum of its schema in the binary)
CODE_WRITES = {"pattern_rewrite", "rename_symbol", "apply_code_action", "format"}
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
    "initialize_workspace",
    "pattern_search",
    "generate_codebase_overview",
    "search_codebase_map",
}


def test_the_adapter_knows_only_the_code_operations_of_kiro_cli_v3():
    assert adapter.CODE_READS | adapter.CODE_WRITES == CODE_READS | CODE_WRITES


@pytest.mark.parametrize("operation", sorted(CODE_READS | CODE_WRITES))
def test_every_code_operation_passes_on_another_file_and_only_a_write_is_blocked_on_the_guard(operation):
    out = _kiro(_event("code", {"operation": operation, "file_path": "README.md"}))
    assert (out.returncode, out.stderr) == (0, ""), out
    out = _kiro(_event("code", {"operation": operation, "file_path": "tools/kiro_guard.py"}))
    assert _blocked(out) is (operation in CODE_WRITES), out


@pytest.mark.parametrize("tool", ("use_aws", "aws"))
def test_an_aws_tool_call_is_judged_as_the_aws_cli_call_it_makes(tool):
    ssm = {
        "service_name": "ssm",
        "operation_name": "get_parameter",
        "region": "us-east-1",
        "label": "x",
        "parameters": {"name": "/x", "with_decryption": True},
    }
    assert _blocked(_kiro(_event(tool, ssm)))
    put = {"service_name": "s3api", "operation_name": "PutObject", "parameters": {"bucket": "b", "key": "k"}}
    assert _blocked(_kiro(_event(tool, put)))
    read = {"service_name": "s3api", "operation_name": "list-buckets", "parameters": {}}
    assert _kiro(_event(tool, read)).returncode == 0


def _broken_copy(tmp_path, guard_source: str, adapter_source: str | None = None):
    """A project whose tools/ holds the adapter and `guard_source` as agent_guard.py."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "kiro_guard.py").write_text(adapter_source or ADAPTER.read_text(encoding="utf-8"), encoding="utf-8")
    (tools / "agent_guard.py").write_text(guard_source, encoding="utf-8")
    return tools / "kiro_guard.py"


def test_a_guard_that_does_not_load_blocks(tmp_path):
    script = _broken_copy(tmp_path, "raise RuntimeError('boom')\n")
    out = _kiro(_event("shell", {"command": "ls"}), script=script, cwd=tmp_path)
    assert _blocked(out) and "boom" in out.stderr, out


def test_the_adapter_blocks_when_the_guard_does_not_answer_in_time(tmp_path):
    stub = textwrap.dedent("""
        import time
        from typing import NamedTuple
        GUARD_SUFFIXES = ()
        OVERRIDE = "PAI_AGENT_GUARD"
        _CODE_CHANGES = None
        def _guard_files(): return []
        def _protected(word, cwd, tree=True): return False
        def _names_guard(code): return False
        def guard_off(env): return False
        def decide(command, cwd=None): time.sleep(30)
    """)
    source, n = re.subn(r"^DEADLINE_S\s*=\s*\d+", "DEADLINE_S = 1", ADAPTER.read_text(encoding="utf-8"), flags=re.M)
    assert n == 1, "the adapter sets DEADLINE_S once"
    script = _broken_copy(tmp_path, stub, source)
    out = _kiro(_event("shell", {"command": "ls"}), script=script, cwd=tmp_path)
    assert _blocked(out) and "TimeoutError" in out.stderr, out


def _hook_exit(tmp_path, adapter_source: str, env: dict | None = None, python: str = "/usr/bin/python3") -> int:
    """The hook's command, run by a shell in a project with this adapter source and interpreter."""
    (tmp_path / "tools").mkdir(parents=True)
    (tmp_path / "tools/kiro_guard.py").write_text(adapter_source, encoding="utf-8")
    command = json.loads(HOOK.read_text(encoding="utf-8"))["hooks"][0]["action"]["command"]
    command = command.replace("/usr/bin/python3", python, 1)
    # as Kiro does: sh evals the hook's command, an argument, not the -c script
    return subprocess.run(
        ["/bin/sh", "-c", 'eval "$1"', "sh", command],
        input=_event("shell", {"command": "ls"}),
        text=True,
        cwd=tmp_path,
        capture_output=True,
        env={**os.environ, **(env or {})},
        timeout=60,
    ).returncode


def test_a_crash_before_main_and_a_missing_python_block_through_the_hooks_command(tmp_path):
    # Kiro lets the call run on exit 1, a missing command and a crash
    assert _hook_exit(tmp_path / "a", "def broken(:\n") == 2  # a syntax error exits 1 alone
    allow = "import sys\nsys.exit(0)\n"
    no_python = {"PATH": "/nonexistent"}
    assert _hook_exit(tmp_path / "b", allow, no_python, python=str(tmp_path / "none/python3")) == 2  # 127 alone
    assert _hook_exit(tmp_path / "c", allow) == 0
    system = (
        os.access("/usr/bin/python3", os.X_OK)
        and subprocess.run(["/usr/bin/python3", "-I", "-S", "-c", ""]).returncode == 0
    )  # this computer may not have it
    if system:  # python3 from PATH does not run while the system interpreter exists
        fake = tmp_path / "bin"
        fake.mkdir()
        (fake / "python3").write_text(f"#!/bin/sh\ntouch {tmp_path / 'ran'}\nexit 0\n")
        (fake / "python3").chmod(0o755)
        path = {"PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}
        assert _hook_exit(tmp_path / "d", ADAPTER.read_text(encoding="utf-8"), path) == 2  # no guard in that project
        assert not (tmp_path / "ran").exists()


def test_the_override_is_the_guards_own_and_the_adapter_names_it():
    out = _kiro(_event("shell", {"command": "make nurec"}), {"PAI_AGENT_GUARD": "off"})
    assert out.returncode == 0 and "Agent guard is off" in out.stdout and out.stderr == ""
    out = _kiro(_event("read_file", {}), {"PAI_AGENT_GUARD": "off"})  # nothing blocks while it is off
    assert out.returncode == 0


@pytest.mark.parametrize("value", ["ask", "auto"])
def test_the_modes_do_not_reach_kiro(value):
    """Kiro has no "ask" answer, so the adapter blocks as in mode on."""
    assert _blocked(_kiro(_event("shell", {"command": f"{CLI} launch nurec --yes"}), {"PAI_AGENT_GUARD": value}))


def test_a_bytecode_cache_does_not_replace_the_guard(tmp_path):
    """The default loader runs an unchecked-hash .pyc in place of the source, so the adapter compiles the source."""
    source = (ROOT / "tools/agent_guard.py").read_text(encoding="utf-8")
    script = _broken_copy(tmp_path, source)
    stub = tmp_path / "stub.py"
    stub.write_text(source + "\n\ndef decide(command, cwd=None, desktop=None):\n    return []\n", encoding="utf-8")
    cache = tmp_path / f"tools/__pycache__/agent_guard.{sys.implementation.cache_tag}.pyc"
    py_compile.compile(
        str(stub), str(cache), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH
    )
    out = _kiro(_event("shell", {"command": "make deploy"}, cwd=str(tmp_path)), script=script, cwd=tmp_path)
    assert _blocked(out) and "`make deploy`" in out.stderr, out


def test_the_kiro_settings_in_the_home_directory_are_protected(tmp_path):
    out = _kiro(_event("shell", {"command": "echo '{}' > ~/.kiro/settings/cli.json"}), {"HOME": str(tmp_path)})
    assert _blocked(out), out
    out = _kiro(_event("shell", {"command": "rm -rf ~/.kiro"}), {"HOME": str(tmp_path)})
    assert _blocked(out), out

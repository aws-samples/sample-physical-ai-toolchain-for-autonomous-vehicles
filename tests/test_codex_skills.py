"""The Codex repository files use the canonical skills and agent guard. Offline."""

from __future__ import annotations

import json
import os
import py_compile
import re
import subprocess
import sys
import threading
import tomllib
import types
from pathlib import Path

import pytest

from helpers import CLI, git, load_module, run_python
from pipeline_cli.core import repo

ROOT = repo.ROOT
CLAUDE_SKILLS = ROOT / ".claude" / "skills"
CODEX_SKILLS = ROOT / ".agents" / "skills"
HOOK = ROOT / ".codex" / "hooks" / "agent_guard.py"
MARKDOWN_LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def _guard(payload: str | dict, env: dict | None = None) -> dict | None:
    completed = run_python(
        "-I",
        HOOK,
        input=payload if isinstance(payload, str) else json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
        env={**os.environ, **(env or {})},
    )
    return json.loads(completed.stdout) if completed.stdout.strip() else None


def _event(tool_name: str, tool_input: dict) -> dict:
    return {"tool_name": tool_name, "tool_input": tool_input, "cwd": str(ROOT)}


def _assert_denied(answer: dict | None) -> None:
    assert answer is not None
    assert answer["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_codex_adapter_denies_payload_errors_with_valid_json():
    _assert_denied(_guard("{"))
    _assert_denied(_guard(_event("Bash", {"command": ["make", "deploy"]})))
    patch = "*** Begin Patch\n*** End Patch\n"
    _assert_denied(_guard(_event("apply_patch", {"command": patch})))
    _assert_denied(_guard(_event("Write", {})))  # neither a file path nor a patch


def test_codex_adapter_normalizes_patch_paths():
    patch = "*** Begin Patch\r\n*** Update File: tmp/../tools/agent_guard.py\r\n@@\r\n*** End Patch\r\n"
    _assert_denied(_guard(_event("apply_patch", {"command": patch})))


@pytest.mark.parametrize("key", ("command", "patch"))
def test_codex_adapter_checks_patch_bodies_on_edit_tools(key):
    patch = "*** Begin Patch\n*** Update File: tools/agent_guard.py\n@@\n*** End Patch\n"
    _assert_denied(_guard(_event("Edit", {key: patch})))


def test_codex_adapter_applies_the_tool_workdir():
    event = _event(
        "exec_command",
        {"cmd": "printf x > settings.json", "workdir": ".claude"},
    )
    _assert_denied(_guard(event))
    event["cwd"] = None
    _assert_denied(_guard(event))


def test_codex_adapter_uses_tool_specific_keys_and_checks_all_edit_targets():
    _assert_denied(_guard({"tool_name": "write_stdin", "tool_input": [], "cwd": str(ROOT)}))
    _assert_denied(_guard(_event("Bash", {"cmd": "make deploy"})))
    _assert_denied(_guard(_event("exec_command", {"command": "make deploy"})))
    _assert_denied(_guard(_event("Bash", {"command": "make test", "cmd": "make deploy"})))
    _assert_denied(_guard(_event("exec_command", {"cmd": "make test", "command": "make deploy"})))

    safe_patch = "*** Begin Patch\n*** Update File: README.md\n@@\n*** End Patch\n"
    guarded_patch = "*** Begin Patch\n*** Update File: tools/agent_guard.py\n@@\n*** End Patch\n"
    _assert_denied(_guard(_event("Edit", {"file_path": ".codex/config.toml", "patch": safe_patch})))
    _assert_denied(_guard(_event("Write", {"file_path": "README.md", "patch": guarded_patch})))
    _assert_denied(_guard(_event("apply_patch", {"command": safe_patch, "patch": guarded_patch})))


def test_codex_adapter_checks_inline_patch_bodies_as_separate_events():
    body = "*** Begin Patch\n*** Update File: tools/agent_guard.py\n@@\n*** End Patch\n"
    for command in (
        f"apply_patch {body!r}",
        f"printf %s {body!r} | apply_patch",
        f"bash -c {('apply_patch ' + repr(body))!r}",
        f"{{ apply_patch <<'PATCH'\n{body}PATCH\n}}",
        f"apply_patch <<'PATCH'\n{body}",
    ):
        _assert_denied(_guard(_event("Bash", {"command": command})))
    _assert_denied(_guard(_event("Bash", {"command": "apply_patch < changes.patch"})))


def test_codex_adapter_denies_unknown_tools_and_nonempty_stdin_events():
    _assert_denied(_guard(_event("FutureWrite", {"path": "tools/agent_guard.py"})))
    _assert_denied(_guard(_event("write_stdin", {"chars": "make deploy\n"})))
    assert _guard(_event("write_stdin", {"chars": ""})) is None


@pytest.mark.parametrize(
    ("tool", "payload"),
    [
        ("request_user_input_async", {"questions": [{"title": "Which region?"}]}),
        ("send_message_to_user_async", {"message": "The offline checks passed."}),
        ("clocksleep", {"duration_ms": 100}),
    ],
)
def test_codex_adapter_allows_the_builtin_messages_and_timer(tool, payload):
    assert _guard(_event(tool, payload)) is None
    answer = _guard(_event(f"mcp__example__{tool}", payload))
    _assert_denied(answer)
    assert "unsupported tool name" in answer["hookSpecificOutput"]["permissionDecisionReason"]


def test_a_quoted_search_pattern_can_name_interpreters():
    search = "rg -n 'runtime=(node|python)' tests"
    assert _guard(_event("exec_command", {"cmd": search})) is None
    _assert_denied(_guard(_event("exec_command", {"cmd": search + "; python"})))
    _assert_denied(_guard(_event("exec_command", {"cmd": "rg -n\n'python'"})))  # a newline starts the next command


def test_a_python_version_check_exits_without_reading_input():
    assert _guard(_event("exec_command", {"cmd": "python3.12 --version"})) is None
    _assert_denied(_guard(_event("exec_command", {"cmd": "python -V; python"})))


def test_a_literal_awk_filter_of_a_process_list_finishes_on_eof():
    check = "pgrep -fl '[p]ython' | awk '/worker/ && $0 !~ /zsh|bash|awk/ {print substr($0,1,80)}'"
    assert _guard(_event("exec_command", {"cmd": check})) is None
    _assert_denied(_guard(_event("exec_command", {"cmd": check + "; python"})))


def test_codex_adapter_denies_interactive_processes():
    _assert_denied(_guard(_event("exec_command", {"cmd": "make test", "tty": True})))
    for command in (
        "bash",
        "sh -s",
        "zsh --noprofile",
        "python3",
        "python3 -I",
        "python3 -",
        "node",
        "node --trace-warnings",
        "cat commands.txt | sh",
        "ssh example.invalid",
        "python3 -c pass; python3",
        "node app.js && node",
        "ssh example.invalid true; bash",
        "python3 -i -c pass",
    ):
        _assert_denied(_guard(_event("exec_command", {"cmd": command})))
    assert _guard(_event("exec_command", {"cmd": "bash -n script.sh"})) is None
    assert _guard(_event("exec_command", {"cmd": "python3 -c 'print(1)'"})) is None
    assert _guard(_event("exec_command", {"cmd": "ssh example.invalid true"})) is None


def test_codex_adapter_denies_a_patch_from_a_fifo_without_waiting_for_it(tmp_path):
    """The canonical guard's own answer, not the adapter's deadline."""
    fifo = tmp_path / "patch.fifo"
    os.mkfifo(fifo)
    answer = _guard(_event("Bash", {"command": f"patch < {fifo}"}))
    _assert_denied(answer)
    assert f"`{fifo}`, a FIFO" in answer["hookSpecificOutput"]["permissionDecisionReason"]


def test_codex_adapter_denies_when_the_guard_does_not_answer_in_time(monkeypatch):
    adapter = load_module("codex_agent_guard", HOOK)
    release = threading.Event()
    monkeypatch.setattr(adapter, "GUARD_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(
        adapter, "canonical_guard", lambda: types.SimpleNamespace(hook=lambda event, env: release.wait(30))
    )
    try:
        answer = adapter.call_guard([_event("Bash", {"command": "ls"})])
    finally:
        release.set()
    _assert_denied(answer)
    assert "within 0.2 seconds" in answer["hookSpecificOutput"]["permissionDecisionReason"]


def test_codex_adapter_gives_the_guards_answers_and_names_the_codex_override():
    for command in ("make deploy", "aws secretsmanager get-secret-value --secret-id HfToken"):
        _assert_denied(_guard(_event("Bash", {"command": command})))
    assert _guard(_event("Bash", {"command": "make test"})) is None
    answer = _guard(_event("Bash", {"command": "touch tools/agent_guard.py"}))
    _assert_denied(answer)
    reason = answer["hookSpecificOutput"]["permissionDecisionReason"]
    assert "PAI_AGENT_GUARD=off codex" in reason
    assert "PAI_AGENT_GUARD=off claude" not in reason


def test_codex_adapter_protects_normalized_codex_paths():
    for command in (
        "printf x > .codex/hooks/../hooks.json",
        "cd .codex && printf x > hooks.json",
        "printf x > .codex/rules/auto.rules",
        """python3 -c "open('.codex/hooks.json', 'w').write('x')\"""",
    ):
        _assert_denied(_guard(_event("Bash", {"command": command})))
    _assert_denied(_guard(_event("Write", {"file_path": ".codex/hooks/../hooks.json"})))


def test_codex_adapter_protects_case_aliases_on_case_insensitive_filesystems():
    alias = ROOT / ".CODEX" / "hooks.json"
    if not alias.exists() or not alias.samefile(ROOT / ".codex" / "hooks.json"):
        pytest.skip("the checkout filesystem is case-sensitive")
    _assert_denied(_guard(_event("Bash", {"command": "printf x > .CODEX/hooks.json"})))


def _run_hook(command: str, **kwargs) -> subprocess.CompletedProcess:
    """Run the hook's command through /bin/sh, as Codex runs it: a fixed sh script evals its one argument, so no
    shell=True."""
    return subprocess.run(
        ["/bin/sh", "-c", 'eval "$1"', "/bin/sh", command], text=True, capture_output=True, check=True, **kwargs
    )


def test_codex_hook_finds_one_adapter_without_git(tmp_path):
    hooks = json.loads((ROOT / ".codex" / "hooks.json").read_text())
    hook = hooks["hooks"]["PreToolUse"][0]["hooks"][0]
    command = hook["command"]
    assert "git " not in command
    assert "/usr/bin/python3 -I -S" in command
    assert "Get-Command py -CommandType Application -All" in hook["commandWindows"]
    assert "& $python.Source -3 -I -S" in hook["commandWindows"]
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    marker = tmp_path / "python-from-path-ran"
    fake_python = fake_bin / "python3"
    fake_python.write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n")
    fake_python.chmod(0o755)
    environment = os.environ.copy()
    environment["PATH"] = str(fake_bin) + os.pathsep + environment["PATH"]
    completed = _run_hook(
        command,
        cwd=ROOT / "tests",
        input=json.dumps(_event("Bash", {"command": "make deploy"})),
        env=environment,
    )
    _assert_denied(json.loads(completed.stdout))
    assert not marker.exists()
    missing = _run_hook(command, cwd=tmp_path, input=json.dumps(_event("Bash", {"command": "make test"})))
    _assert_denied(json.loads(missing.stdout))


def test_codex_hook_runs_the_adapter_of_the_repository_root_only(tmp_path):
    """A pull request can add a nested .codex/ but no .git: the hook runs the adapter of the first folder up that holds
    .git."""
    hooks = json.loads((ROOT / ".codex" / "hooks.json").read_text())
    command = hooks["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    root_adapter = repo / ".codex" / "hooks" / "agent_guard.py"
    root_adapter.parent.mkdir(parents=True)
    root_adapter.write_text('print(\'{"from": "root"}\')\n')
    marker = tmp_path / "nested-adapter-ran"
    nested = repo / "pipeline_cli" / ".codex" / "hooks" / "agent_guard.py"
    nested.parent.mkdir(parents=True)
    nested.write_text(f"open({str(marker)!r}, 'w').close()\n")
    completed = _run_hook(command, cwd=repo / "pipeline_cli", input="{}")
    assert json.loads(completed.stdout) == {"from": "root"}
    assert not marker.exists()


def test_codex_profile_runs_the_hooks_without_network_and_keeps_every_guard_file_read_only():
    config = tomllib.loads((ROOT / ".codex" / "config.toml").read_text())
    profile = config["permissions"][config["default_permissions"]]
    assert config["features"]["hooks"] is True
    assert profile["extends"] == ":workspace"
    assert profile["network"]["enabled"] is False
    roots = profile["filesystem"][":workspace_roots"]
    for path in (
        ".claude/settings.json",
        ".claude/settings.local.json",
        "tools/agent_guard.py",
        "tools/agent_autonomy.py",
        "tools/kiro_guard.py",
        ".kiro/hooks/agent-guard.json",
        ".kiro/settings",
    ):
        assert roots.get(path) == "read", path


@pytest.mark.parametrize("value", ["on", "ask", "auto"])
def test_a_start_without_a_profile_stays_denied(value, tmp_path):
    env = {"PAI_AGENT_GUARD": value, "XDG_CONFIG_HOME": str(tmp_path), "XDG_STATE_HOME": str(tmp_path)}
    _assert_denied(_guard(_event("Bash", {"command": f"{CLI} launch nurec --yes"}), env))


def test_codex_auto_uses_the_operator_profile_and_one_session_budget(tmp_path, monkeypatch):
    # real hook processes on a reviewed checkout. The tool requests never run.
    checkout = tmp_path / "repo"
    for path in (HOOK, ROOT / "tools/agent_guard.py", ROOT / "tools/agent_autonomy.py", ROOT / "pyproject.toml"):
        dest = checkout / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    monkeypatch.setenv("HOME", str(tmp_path))
    git("init", "-q", cwd=checkout)
    git("add", "-A", cwd=checkout)
    git("commit", "-qm", "fixture", cwd=checkout)
    git("update-ref", "refs/remotes/origin/main", "HEAD", cwd=checkout)
    monkeypatch.setitem(globals(), "HOOK", checkout / HOOK.relative_to(ROOT))
    env = {
        "PAI_AGENT_GUARD": "auto",
        "DOTENV": os.devnull,
        "AWS_PROFILE": "test",
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
    }
    profile = tmp_path / "config/pai/agent-guard/autonomy.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        json.dumps(
            {
                "version": 1,
                "max_job_hours": 1,
                "otherwise": "ask",
                "allow": [
                    {"command": "launch nurec", "regions": ["us-east-1"], "max_starts": 1, "job_hours": 1},
                ],
            }
        )
    )
    profile.chmod(0o600)
    command = f"{CLI} launch nurec --region us-east-1 --src-region us-east-1 --yes"
    event = {
        **_event("Bash", {"command": command}),
        "cwd": str(checkout),
        "session_id": "one",
        "tool_use_id": "first",
        "permission_mode": "default",
    }
    _assert_denied(_guard({**event, "tool_name": "mcp__example__exec_command", "tool_input": {"cmd": command}}, env))
    _assert_denied(
        _guard({**event, "tool_name": "exec_command", "tool_input": {"cmd": command, "shell": "/bin/sh"}}, env)
    )
    _assert_denied(
        _guard({**event, "tool_name": "exec_command", "tool_input": {"cmd": command, "workdir": str(tmp_path)}}, env)
    )
    _assert_denied(_guard({**event, "tool_input": {"command": f"{CLI} desktop terminate --yes"}}, env))
    assert _guard({**event, "tool_input": {"command": command.removesuffix(" --yes")}}, env) is None
    for changes in (
        {"permission_mode": "plan"},
        {"permission_mode": "bypassPermissions"},
        {"permission_mode": None},
        {"session_id": None},
        {"tool_input": {"command": command.replace("us-east-1", "us-west-2")}},
    ):
        _assert_denied(_guard({**event, **changes}, env))
    # a start in the sandbox has no network: denied before the profile counts it
    sandboxed = _guard(
        {**event, "tool_name": "exec_command", "tool_input": {"cmd": command, "sandbox_permissions": "use_default"}},
        env,
    )
    _assert_denied(sandboxed)
    assert "escalated sandbox permissions" in sandboxed["hookSpecificOutput"]["permissionDecisionReason"]
    allowed = _guard(event, env)
    assert set(allowed) == {"systemMessage"} and "start 1 of 1" in allowed["systemMessage"]
    escalated = {"cmd": command, "sandbox_permissions": "require_escalated"}
    repeat = {**event, "tool_name": "exec_command", "tool_input": escalated, "tool_use_id": "second"}
    _assert_denied(_guard(repeat, env))
    fresh = {**repeat, "session_id": "two"}
    with (checkout / "pyproject.toml").open("a") as project:
        project.write("# changed\n")
    _assert_denied(_guard(fresh, env))
    (checkout / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
    assert "start 1 of 1" in _guard(fresh, env)["systemMessage"]
    log = tmp_path / "state/pai/agent-guard/audit.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["decision"] for r in rows] == ["deny"] * 5 + ["allow", "deny", "deny", "allow"]
    assert [(r["session_id"], r["tool_use_id"]) for r in rows if r["decision"] == "allow"] == [
        ("one", "first"),
        ("two", "second"),
    ]


def test_a_bytecode_cache_does_not_replace_the_codex_guard(tmp_path):
    """The default loader runs an unchecked-hash .pyc in place of the source, so the adapter compiles the source."""
    hook = tmp_path / ".codex/hooks/agent_guard.py"
    (tmp_path / "tools/__pycache__").mkdir(parents=True)
    hook.parent.mkdir(parents=True)
    hook.write_text(HOOK.read_text())
    source = (ROOT / "tools/agent_guard.py").read_text()
    (tmp_path / "tools/agent_guard.py").write_text(source)
    stub = tmp_path / "stub.py"
    stub.write_text(source + "\n\ndef decide(command, cwd=None, desktop=None):\n    return []\n")
    py_compile.compile(
        str(stub),
        str(tmp_path / f"tools/__pycache__/agent_guard.{sys.implementation.cache_tag}.pyc"),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
    )
    event = {"tool_name": "Bash", "tool_input": {"command": "make deploy"}, "cwd": str(tmp_path)}
    out = run_python("-I", hook, input=json.dumps(event), text=True, capture_output=True, check=True).stdout
    _assert_denied(json.loads(out) if out.strip() else None)


def test_canonical_skill_links_resolve():
    bad = []
    for path in sorted(CODEX_SKILLS.glob("**/*.md")):
        for target in MARKDOWN_LINK.findall(path.read_text()):
            target = target.split("#", 1)[0]
            if not target or "://" in target or target.startswith("mailto:"):
                continue
            linked = path.parent / target
            if not linked.exists():
                bad.append(f"{path.relative_to(ROOT)}: {target}")
    assert bad == [], "missing relative skill links:\n" + "\n".join(bad)


def test_every_skill_ends_with_the_shared_rules_of_the_router():
    """The router's copy is the source."""

    def shared(path: Path) -> str:
        text = path.read_text()
        assert text.count("\n## Shared rules\n") == 1, f"{path.relative_to(ROOT)}: one `## Shared rules` section"
        return text.split("\n## Shared rules\n", 1)[1]

    source = shared(CODEX_SKILLS / "pai" / "SKILL.md")
    bad = [p.parent.name for p in sorted(CODEX_SKILLS.glob("*/SKILL.md")) if shared(p) != source]
    assert bad == [], f"copy the `## Shared rules` section of .agents/skills/pai/SKILL.md to the end of: {bad}"


def test_every_skill_body_stays_small_and_sends_the_detail_to_references():
    """An agent reads all of SKILL.md when its description matches, a references/ file only when sent there (Agent
    Skills progressive disclosure)."""
    big = {p.parent.name: n for p in sorted(CODEX_SKILLS.glob("*/SKILL.md")) if (n := len(p.read_bytes())) > 16384}
    assert big == {}, f"SKILL.md over 16384 bytes, move detail to references/: {big}"


def test_the_claude_skills_are_links_to_the_canonical_skills():
    canonical = {path.name for path in CODEX_SKILLS.iterdir() if (path / "SKILL.md").is_file()}
    assert {path.name for path in CLAUDE_SKILLS.iterdir()} == canonical
    for name in sorted(canonical):
        link = CLAUDE_SKILLS / name
        assert link.is_symlink(), (
            f"{link.relative_to(ROOT)} is not a symlink; on Windows, clone with "
            "`git clone -c core.symlinks=true` after enabling Developer Mode"
        )
        assert link.readlink() == Path("../../.agents/skills") / name
        assert (CODEX_SKILLS / name / "evals" / "evals.json").is_file()


def test_the_codex_hook_runs_the_adapter_for_every_tool_with_the_claude_timeout():
    entry = json.loads((ROOT / ".codex" / "hooks.json").read_text())["hooks"]["PreToolUse"][0]
    claude = json.loads((ROOT / ".claude" / "settings.json").read_text())["hooks"]["PreToolUse"][0]
    assert "matcher" not in entry
    assert ".codex/hooks/agent_guard.py" in entry["hooks"][0]["command"]
    assert entry["hooks"][0]["timeout"] == claude["hooks"][0]["timeout"]

"""`pai agent`, the autonomy profile of the agent guard (docs/design/agent-autonomy.md D12).

The profile that --yes writes must pass the guard's own check. The guard denies agents' writes to it in every mode."""

import json
import os
import stat

import pytest
from click.testing import CliRunner

import cfn
from helpers import load_module
from pipeline_cli import cli
from pipeline_cli.core import hints

guard = load_module("agent_guard", cfn.REPO_ROOT / "tools/agent_guard.py")
autonomy = load_module("agent_autonomy", cfn.REPO_ROOT / "tools/agent_autonomy.py")


@pytest.fixture
def xdg(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return tmp_path / "config/pai/agent-guard/autonomy.json"


def _agent(*args):
    return CliRunner().invoke(cli.root, ["agent", *args])


def test_allow_plans_without_yes_and_writes_a_profile_that_the_guard_accepts(xdg):
    args = ["allow", "launch", "transfer", "--region", "us-east-1", "--max-starts", "2", "--job-hours", "1.5"]
    plan = _agent(*args)
    assert plan.exit_code == 0 and not xdg.exists(), plan.output
    assert 'add launch transfer: {"command": "launch transfer"' in plan.stdout
    assert "max_job_hours is 0, so auto can never start launch transfer" in plan.stdout  # a first write
    assert plan.stderr == f"start it: {hints.prog()} agent {' '.join(args)} --yes\n"
    xdg.parent.parent.mkdir(parents=True)
    xdg.parent.parent.chmod(0o775)  # pai/ of other tools, group-writable
    done = _agent(*args, "--yes")
    assert done.exit_code == 0, done.output
    assert "the guard reads:" in done.stdout and '"command": "launch transfer"' in done.stdout  # the whole file
    assert stat.S_IMODE(os.stat(xdg).st_mode) == 0o600
    assert all(stat.S_IMODE(os.stat(d).st_mode) == 0o700 for d in (xdg.parent, xdg.parent.parent))
    profile = autonomy.read_profile(str(xdg))  # the guard's own check
    assert [e.command for e in profile.allow] == [("launch", "transfer")] and profile.otherwise == "deny"
    assert _agent("set", "--max-job-hours", "4", "--otherwise", "ask", "--yes").exit_code == 0
    assert autonomy.read_profile(str(xdg))[:2] == (4.0, "ask")
    assert _agent("remove", "launch", "transfer", "--yes").exit_code == 0
    assert autonomy.read_profile(str(xdg)).allow == ()
    shown = json.loads(_agent("profile", "--json").stdout)
    assert shown["valid"] and shown["profile"] == str(xdg)


@pytest.mark.parametrize(
    "words,region,why",
    [
        (["infra", "teardown"], "us-east-1", "never allow"),
        (["Launch"], "us-east-1", "lower-case words"),
        (["launch", "nurec"], "moon", "region names"),
    ],
)
def test_the_guards_rules_refuse_an_entry_and_write_nothing(xdg, words, region, why):
    r = _agent("allow", *words, "--region", region, "--max-starts", "1", "--job-hours", "1", "--yes")
    assert r.exit_code == 1 and why in r.output and not xdg.exists(), r.output


def test_a_profile_that_others_can_write_is_refused_and_not_edited(xdg):
    xdg.parent.mkdir(parents=True)
    xdg.write_text(json.dumps({"version": 1, "max_job_hours": 1, "allow": []}))
    xdg.chmod(0o666)
    r = _agent("set", "--max-job-hours", "2", "--yes")
    assert r.exit_code == 1 and "group or other users" in r.output
    assert json.loads(xdg.read_text())["max_job_hours"] == 1


def test_audit_shows_the_last_decisions_of_one_session(xdg):
    log = xdg.parents[3] / "state/pai/agent-guard/audit.jsonl"
    log.parent.mkdir(parents=True)
    rows = [
        {"time": f"t{i}", "mode": "auto", "decision": "allow", "command": "c", "why": "w", "session_id": s}
        for i, s in enumerate(["a", "b", "a"])
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n")
    out = json.loads(_agent("audit", "--session", "a", "--last", "1", "--json").stdout)
    assert [r["time"] for r in out] == ["t2"]
    # agent-chosen words reach the terminal without control characters (C1 too)
    log.write_text(json.dumps({**rows[0], "command": "pai x \x9b2J\x1b[31m"}) + "\n")
    text = _agent("audit").stdout
    assert "pai x" in text and "\x9b" not in text and "\x1b" not in text


@pytest.mark.parametrize("mode", [None, "ask", "auto"])
def test_the_guard_denies_a_profile_write_to_agents_in_every_mode(xdg, mode):
    xdg.parent.mkdir(parents=True)
    xdg.write_text(
        json.dumps(
            {
                "version": 1,
                "max_job_hours": 9,
                "otherwise": "ask",
                "allow": [{"command": "agent", "regions": ["us-east-1"], "max_starts": 9, "job_hours": 1}],
            }
        )
    )
    xdg.chmod(0o600)
    env = {
        "XDG_CONFIG_HOME": os.environ["XDG_CONFIG_HOME"],
        "XDG_STATE_HOME": os.environ["XDG_STATE_HOME"],
        **({"PAI_AGENT_GUARD": mode} if mode else {}),
    }
    command = f"{guard.cli_names()[0]} agent set --max-job-hours 99 --yes"
    event = {
        "tool_name": "Bash",
        "tool_input": {"command": command},
        "cwd": str(cfn.REPO_ROOT),
        "permission_mode": "default",
        "session_id": "s1",
    }
    out = guard.claude_hook(event, env)
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny", out

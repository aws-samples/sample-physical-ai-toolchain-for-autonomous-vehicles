"""The modes ask and auto of the agent guard (tools/agent_autonomy.py, docs/design/agent-autonomy.md): the profile and
its check, the decisions of the two modes, the budget per session, the audit log and the hook's answers.

Offline: the module by path, with XDG_CONFIG_HOME and XDG_STATE_HOME in tmp_path. The guard's glue (claude_hook(),
lone_cli_call()) is in tests/test_agent_guard.py.
"""

from __future__ import annotations

import ast
import json
import os
import shlex
import shutil
import stat
import sys

import click
import pytest

import cfn
from helpers import CLI, git, load_module
from stacks.sfn_runner import stages

ROOT = cfn.REPO_ROOT
MODULE = ROOT / "tools/agent_autonomy.py"
auto = load_module("agent_autonomy", MODULE)
# The real check: the autouse fixture `clean_checkout` stubs auto.checkout_state for every other test
CHECKOUT_STATE = auto.checkout_state
DIRTY = "clean checkout on origin/main, and the checkout has a changed file"
NOW = 2_000_000_000.0

# The example of the design page
EXAMPLE = {
    "version": 1,
    "max_job_hours": 12,
    "otherwise": "ask",
    "allow": [
        {"command": "launch transfer", "regions": ["us-west-2", "us-east-1"], "max_starts": 4, "job_hours": 2},
        {"command": "pipeline run", "regions": ["us-west-2", "us-east-1"], "max_starts": 1, "job_hours": 6},
        {"command": "runs cancel", "regions": ["us-west-2", "us-east-1"], "max_starts": 10, "job_hours": 0},
    ],
}
TRANSFER = f"{CLI} launch transfer --region us-west-2 --src-region us-east-1 --clip-id c1 --yes"
TODAY = {
    "hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": "Agent guard: it starts work.",
    }
}
RUN_HIT = {"what": "--yes starts it", "kind": "run"}


def facts(command: str = TRANSFER, kind: str = "run", hits=None, desktop: bool = False) -> dict:
    """The facts of claude_hook(): the path is the leading words, `--` skipped (the guard's cli_path())."""
    words = shlex.split(command)
    path = []
    for w in words[1:]:
        if w == "--":
            continue
        if w.startswith("-"):
            break
        path.append(w)
    return {"words": words, "path": path, "kind": kind, "hits": [RUN_HIT] if hits is None else hits, "desktop": desktop}


def event(permission_mode: str | None = "default", session_id: str | None = "s1") -> dict:
    out = {
        "tool_name": "Bash",
        "tool_input": {"command": TRANSFER},
        "cwd": str(ROOT),
        "tool_use_id": "t1",
        "transcript_path": "t.jsonl",
    }
    if permission_mode is not None:
        out["permission_mode"] = permission_mode
    if session_id is not None:
        out["session_id"] = session_id
    return out


@pytest.fixture(autouse=True)
def clean_checkout(monkeypatch):
    """A clean checkout for each call of the modes: the check itself runs on scratch repositories (CHECKOUT_STATE),
    never on this checkout, whose state a test cannot know."""
    monkeypatch.setattr(auto, "checkout_state", lambda: None)


@pytest.fixture
def env(tmp_path) -> dict:
    """The modes' folders in tmp_path, and no .env (this checkout's own .env can set AWS_PROFILE)."""
    return {
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "DOTENV": os.devnull,
    }


def write_profile(env: dict, data, mode: int = 0o600):
    path = auto.profile_path(env)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(data if isinstance(data, str) else json.dumps(data))
    os.chmod(path, mode)
    return path


def audit_lines(env: dict) -> list:
    path = os.path.join(auto.state_dir(env), auto.AUDIT_NAME)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def decision(out: dict) -> str:
    return out.get("hookSpecificOutput", {}).get("permissionDecision")


def reason(out: dict) -> str:
    return out["hookSpecificOutput"]["permissionDecisionReason"]


def answer(env: dict, mode: str = "auto", f: dict | None = None, ev: dict | None = None) -> dict:
    return auto.answer(mode, ev or event(), TODAY, f or facts(), env, now=NOW)


# --- T1: the profile -----------------------------------------------------------------------------------------------
def _entry(**changes) -> dict:
    return {**EXAMPLE["allow"][0], **changes}


@pytest.mark.parametrize(
    "data",
    [
        {**EXAMPLE, "regions": ["us-west-2"]},  # an unknown key
        {**EXAMPLE, "allow": [_entry(note="x")]},
        {**EXAMPLE, "version": 2},
        {**EXAMPLE, "version": True},
        {**EXAMPLE, "allow": [_entry(regions=["us-west"])]},  # not a region name
        {**EXAMPLE, "allow": [_entry(regions=[])]},
        {**EXAMPLE, "allow": [_entry(), _entry(regions=["us-east-1"])]},  # a duplicate command
        {**EXAMPLE, "allow": [_entry(command="flywheel registry approve")]},  # NEVER, and under it
        {**EXAMPLE, "allow": [_entry(command="secrets set")]},
        {**EXAMPLE, "allow": [_entry(command="Launch transfer")]},  # not the words of a path
        {**EXAMPLE, "max_job_hours": -1},
        {**EXAMPLE, "allow": [_entry(job_hours=-2)]},  # a negative number
        {**EXAMPLE, "allow": [_entry(max_starts=0)]},
        {**EXAMPLE, "otherwise": "allow"},
        {k: v for k, v in EXAMPLE.items() if k != "max_job_hours"},
        '{"version": 1, "version": 1, "max_job_hours": 1, "allow": []}',  # a key written twice
        '{"version": 1, "max_job_hours": NaN, "allow": []}',
    ],
    ids=lambda d: (d if isinstance(d, str) else json.dumps(d))[:60],
)
def test_an_invalid_profile_is_refused(env, data):
    path = write_profile(env, data)
    with pytest.raises(auto.ProfileError):
        auto.read_profile(path)


def test_a_link_or_a_file_that_others_can_write_is_refused(env, tmp_path):
    path = write_profile(env, EXAMPLE, mode=0o664)
    with pytest.raises(auto.ProfileError, match="group or other"):
        auto.read_profile(path)
    real = tmp_path / "real.json"
    real.write_text(json.dumps(EXAMPLE))
    os.remove(path)
    os.symlink(real, path)
    with pytest.raises(auto.ProfileError, match="symbolic link"):
        auto.read_profile(path)
    with pytest.raises(auto.ProfileError, match="there is no profile"):
        auto.read_profile(str(tmp_path / "none.json"))


def test_a_link_at_the_modes_folders_is_refused(env, tmp_path):
    """A link made where pai/ or pai/agent-guard/ did not exist yet: the agent's profile, budget and log."""
    other = tmp_path / "agent"
    (other / "agent-guard").mkdir(parents=True)
    (other / "agent-guard" / auto.PROFILE_NAME).write_text(json.dumps(EXAMPLE))
    (other / "agent-guard" / auto.PROFILE_NAME).chmod(0o600)
    for base in ("config", "state"):
        (tmp_path / base).mkdir()
        (tmp_path / base / "pai").symlink_to(other)
    with pytest.raises(auto.ProfileError, match="symbolic link"):
        auto.read_profile(auto.profile_path(env))
    out = answer(env, "ask")
    assert decision(out) == "deny" and "is a symbolic link" in reason(out), out
    assert sorted(os.listdir(other / "agent-guard")) == [auto.PROFILE_NAME]  # no state or log written there


def test_a_valid_profile_loads(env):
    profile = auto.read_profile(write_profile(env, EXAMPLE, mode=0o644))
    assert profile.max_job_hours == 12.0 and profile.otherwise == "ask"
    assert profile.allow[0] == auto.Entry(("launch", "transfer"), frozenset({"us-west-2", "us-east-1"}), 4, 2.0)
    assert auto.validate({**EXAMPLE, "otherwise": "deny"}).otherwise == "deny"
    assert auto.validate({k: v for k, v in EXAMPLE.items() if k != "otherwise"}).otherwise == "deny"
    assert auto.profile_path(env) == os.path.join(env["XDG_CONFIG_HOME"], "pai", "agent-guard", "autonomy.json")
    assert auto.config_dir({"XDG_CONFIG_HOME": "relative"}) == os.path.expanduser("~/.config/pai/agent-guard")


# --- T2: ask -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "permission_mode,want",
    [
        ("default", "ask"),
        ("acceptEdits", "ask"),
        ("auto", "ask"),  # auto shows a hook's ask; no classifier answers it
        ("plan", "deny"),
        ("dontAsk", "deny"),
        ("bypassPermissions", "deny"),
        (None, "deny"),
    ],
)
def test_ask_prompts_only_in_the_permission_modes_with_a_prompt(env, permission_mode, want):
    out = answer(env, "ask", ev=event(permission_mode))
    assert decision(out) == want, out
    if want == "ask":
        why = reason(out)
        plan = TRANSFER.replace(" --yes", "")
        assert "PAI_AGENT_GUARD=ask" in why and f"`{plan}`" in why and "--region us-west-2" in why, why
        assert "--src-region us-east-1" in why
    else:
        assert reason(out).startswith(reason(TODAY)) and "permission modes default, acceptEdits, auto," in reason(out)


@pytest.mark.parametrize(
    "f",
    [
        {**facts(), "words": None},  # not one plain call
        facts(kind="read"),
        facts(kind="secret"),
        facts(hits=[RUN_HIT, {"what": "prints a secret", "kind": "secret"}]),  # mixed hits
        facts(hits=[RUN_HIT, RUN_HIT]),
        facts(hits=[{"what": "writes a guard file", "kind": "guard"}]),
        facts(TRANSFER + " --yes"),
        facts(TRANSFER.replace("--yes", "--yes=1")),
    ],
)
def test_only_a_lone_run_call_whose_one_hit_is_its_yes_gets_an_answer_of_the_modes(env, f):
    write_profile(env, EXAMPLE)
    assert auto.askable(f) is not None
    for mode in auto.MODES:
        assert answer(env, mode, f) == TODAY, mode
    assert audit_lines(env) == []


# --- T3: auto ------------------------------------------------------------------------------------------------------
def test_auto_allows_a_listed_call_and_says_so(env):
    write_profile(env, EXAMPLE)
    out = answer(env)
    assert decision(out) == "allow" and "`launch transfer`" in reason(out), out
    assert "start 1 of 4 of `launch transfer`, 2 of 12 job-hours" in out["systemMessage"]
    form = facts(TRANSFER.replace("--region us-west-2", "--region=us-west-2"))
    assert decision(answer(env, f=form)) == "allow"
    nested = auto.validate({**EXAMPLE, "allow": [_entry(command="launch", job_hours=1), _entry()]})
    assert auto.match(nested, ["launch", "transfer", "x"]).command == ("launch", "transfer")  # the longest wins


@pytest.mark.parametrize(
    "command,changes,check",
    [
        (TRANSFER.replace("--region us-west-2 ", ""), {}, "--region must be written once"),
        (TRANSFER.replace("--src-region us-east-1 ", ""), {}, "--src-region must be written once"),
        (TRANSFER + " --region us-west-2", {}, "--region must be written once"),
        (TRANSFER.replace("us-west-2", "eu-west-1"), {}, "--region eu-west-1 is not in"),
        (TRANSFER + " --profile other", {}, "--profile"),
        (TRANSFER.replace("--clip-id", "-- --clip-id"), {}, "`--`"),
        (
            f"{CLI} launch nurec --region us-west-2 --src-region us-east-1 --clip-id c1 --yes",
            {},
            "lists no command for `launch nurec",
        ),
        # after another option, a region word can be that option's value (Click), and .env then selects the region
        (f"{CLI} launch transfer --clip-id --region us-west-2 --src-region us-east-1 --yes", {}, "first options"),
        (TRANSFER, {"permission_mode": "acceptEdits"}, "permission modes default and auto"),
        (TRANSFER, {"permission_mode": "auto", "checkout": "the checkout has a changed file (tools/x.py)"}, DIRTY),
        (TRANSFER, {"checkout": "the checkout has a changed file (tools/x.py)"}, DIRTY),  # default too
        (TRANSFER, {"session_id": None}, "no session_id"),
    ],
)
def test_auto_gives_otherwise_when_a_check_fails(env, command, changes, check, monkeypatch):
    changes = dict(changes)
    if "checkout" in changes:
        cause = changes.pop("checkout")
        monkeypatch.setattr(auto, "checkout_state", lambda: cause)
    for otherwise in ("deny", "ask"):
        write_profile(env, {**EXAMPLE, "otherwise": otherwise})
        ev = {k: v for k, v in {**event(), **changes}.items() if v is not None}
        out = answer(env, f=facts(command), ev=ev)
        assert decision(out) == otherwise, (otherwise, out)
        assert check in reason(out), reason(out)


def test_auto_gives_otherwise_when_the_dotenv_selects_another_aws_profile(env, tmp_path):
    """The CLI takes AWS_PROFILE from .env when the shell has none (pipeline_cli/core/env.py), and the agent can
    write the .env: as --profile, it selects an account that the profile does not bind."""
    dotenv, fifo = tmp_path / ".env", tmp_path / "fifo.env"
    os.mkfifo(fifo)  # a writer that the guard cannot see can feed it to the CLI
    for otherwise in ("deny", "ask"):
        write_profile(env, {**EXAMPLE, "otherwise": otherwise})
        for text, own, path in (
            ("AWS_PROFILE=other\n", None, dotenv),
            ("REGION=us-west-2\nexport AWS_PROFILE='other'\n", "mine", dotenv),
            (None, None, fifo),
            (None, None, "relative.env"),
        ):
            if text is not None:
                dotenv.write_text(text)
            out = answer({**env, "DOTENV": str(path), **({"AWS_PROFILE": own} if own else {})})
            assert decision(out) == otherwise and "AWS_PROFILE" in reason(out), (text, path, out)
    # the hook's own AWS_PROFILE, a .env without one, a comment or no .env: the call is allowed
    write_profile(env, EXAMPLE)
    for text, own in (
        ("AWS_PROFILE=mine\n", "mine"),
        ('AWS_PROFILE="mine"\n', "mine"),
        ("REGION=us-west-2\n# AWS_PROFILE=other\n", None),
        (None, None),
    ):
        if text is None:
            dotenv.unlink()
        else:
            dotenv.write_text(text)
        out = answer({**env, "DOTENV": str(dotenv), **({"AWS_PROFILE": own} if own else {})})
        assert decision(out) == "allow", (text, out)


def test_auto_allows_in_default_and_auto_only_from_a_clean_checkout(env, monkeypatch):
    write_profile(env, EXAMPLE)
    checks = []
    monkeypatch.setattr(auto, "checkout_state", lambda: checks.append("checked"))  # None: a clean checkout
    for permission_mode in ("auto", "default"):
        assert decision(answer(env, ev=event(permission_mode))) == "allow", permission_mode
    assert checks == ["checked", "checked"]
    # acceptEdits gets no allow, so it needs no check
    assert decision(answer(env, ev=event("acceptEdits"))) == "ask" and len(checks) == 2


def test_a_checkout_that_is_not_clean_warns_the_operator(env, monkeypatch):
    write_profile(env, EXAMPLE)
    monkeypatch.setattr(auto, "checkout_state", lambda: "HEAD is not on origin/main")
    # default too: a nested `claude -p` that an agent in Claude Code's auto starts runs in default
    for permission_mode in ("auto", "default"):
        out = answer(env, ev=event(permission_mode))
        assert decision(out) == "ask", out
        message = out["systemMessage"]
        assert f"mode {permission_mode} the profile starts nothing alone, because HEAD is not on origin/main" in message
        assert "otherwise (ask) until the checkout is clean on origin/main" in message
    # acceptEdits is not checked, so there is no warning
    assert "clean on origin/main" not in answer(env, ev=event("acceptEdits")).get("systemMessage", "")


def test_auto_asks_for_a_type_that_is_not_a_tested_type_of_the_stage(env):
    """An explicit --types can name a GPU type that no stage tests, and an entry's job_hours is a charge for a start on
    its stage's tested types: for another type, a start that the profile allows gets the prompt, whatever otherwise
    says."""
    tested = stages.all_instance_types(["transfer"])
    other = "p5.48xlarge"
    assert other not in tested
    write_profile(env, {**EXAMPLE, "otherwise": "deny"})

    def start(types: str, command: str = TRANSFER) -> dict:
        return facts(command.replace(" --yes", f" {types} --yes"))

    for types in (f"--types {tested[0]}", f"--types={tested[-1]}", f"--types '{tested[0]} {tested[1]}'"):
        assert decision(answer(env, f=start(types))) == "allow", types
    for types in (f"--types {other}", f"--types {tested[0]} --types={other}", f"--types '{tested[0]} {other}'"):
        out = answer(env, f=start(types))
        assert decision(out) == "ask", (types, out)
        assert f"--types names {other}, which is not a tested type of `launch transfer`" in reason(out), reason(out)
    # the other checks come first: a failed one gives otherwise
    out = answer(env, f=start(f"--types {other}", TRANSFER.replace("us-west-2", "eu-west-1")))
    assert decision(out) == "deny" and "--region eu-west-1 is not in" in reason(out), out
    # no tested types (another command, or a stages.py that does not parse): each --types asks
    usage = {"starts": {}, "job_hours": 0.0}
    verdict = auto.judge("auto", start(f"--types {tested[0]}"), "default", auto.validate(EXAMPLE), usage, "s1", None)
    assert verdict.decision == "ask", verdict


def test_stage_types_parses_the_tested_types_of_stages_py_and_never_runs_it(tmp_path):
    for stage in stages.STAGES:  # alpasim: the lists of DRIVER_TYPES and DRIVER_LISTS
        assert auto.stage_types(["launch", stage]) == set(stages.all_instance_types([stage])), stage
    # alpamayo-bench keeps its types in bin/launch-alpamayo.sh, and desktop launch has no stage
    assert auto.stage_types(["launch", "alpamayo-bench"]) == auto.stage_types(["desktop", "launch"]) == frozenset()
    ran = tmp_path / "ran"
    table = tmp_path / "stacks" / "sfn_runner" / "stages.py"
    table.parent.mkdir(parents=True)
    table.write_text(f"open({str(ran)!r}, 'w')\nT = ['g6.xlarge']\nSTAGES = {{'transfer': {{'types': T}}}}\n")
    assert auto.stage_types(["launch", "transfer"], root=str(tmp_path)) == {"g6.xlarge"} and not ran.exists()
    # a name that is not a top-level literal (alpasim without DRIVER_LISTS) and a file that does not parse: no type
    table.write_text("STAGES = {'alpasim': {'types': None}}\nDRIVER_TYPES = {'vavam': ['g6e.4xlarge']}\n")
    assert auto.stage_types(["launch", "alpasim"], root=str(tmp_path)) == frozenset()
    table.write_text("STAGES = {\n")
    assert auto.stage_types(["launch", "transfer"], root=str(tmp_path)) == frozenset()


def _scratch_repo(tmp_path, monkeypatch):
    """A repository with tools/guard.py committed and origin/main at HEAD, in a home of the test: checkout_state()
    drops the GIT_* variables, so only that home keeps the developer's git config out."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    repo = tmp_path / "repo"
    (repo / "tools").mkdir(parents=True)
    (repo / "tools/guard.py").write_text("x = 1\n")
    git("init", "-q", cwd=repo)
    git("add", "-A", cwd=repo)
    git("commit", "-qm", "base", cwd=repo)
    git("update-ref", "refs/remotes/origin/main", "HEAD", cwd=repo)
    return repo


def test_checkout_state_needs_a_clean_checkout_on_origin_main(tmp_path, monkeypatch):
    repo = _scratch_repo(tmp_path, monkeypatch)

    def state(**kw):
        return CHECKOUT_STATE(str(repo), **kw)

    assert state() is None
    (repo / "docs").mkdir()
    (repo / "docs/notes.md").write_text("notes\n")
    assert state() is None  # an untracked file outside the code
    (repo / "tools/guard.py").write_text("x = 2\n")
    assert "changed file (tools/guard.py)" in state()
    git("add", "tools/guard.py", cwd=repo)
    assert "changed file (tools/guard.py)" in state()  # staged
    (repo / "tools/guard.py").write_text("x = 1\n")
    git("add", "tools/guard.py", cwd=repo)
    assert state() is None
    (repo / "tools/extra.py").write_text("")
    assert "untracked file in its code (tools/extra.py)" in state()
    (repo / "tools/extra.py").unlink()
    (repo / "constructs.py").write_text("")  # python3 app.py imports the root's modules first
    assert "untracked file in its code (constructs.py)" in state()
    (repo / "constructs.py").unlink()
    # files that git ignores but Python loads in place of the reviewed source; bytecode caches are normal
    (repo / ".git/info").mkdir(exist_ok=True)
    (repo / ".git/info/exclude").write_text("*.so\n*.pth\n__pycache__/\nlocal_*.py\n")
    (repo / "tools/__pycache__").mkdir()
    (repo / "tools/__pycache__/guard.cpython-312.pyc").write_text("")
    assert state() is None
    for rel in ("tools/fast.abi3.so", "tools/local_mod.py", "local_site.pth"):
        (repo / rel).write_text("")
        assert f"ignored file in its code ({rel})" in (state() or ""), rel
        (repo / rel).unlink()
    # git lists an ignored nested repository (a Claude Code worktree, a clone under tmp/) as its folder: it counts
    # only in a code folder or at the top under a name that Python imports
    with open(repo / ".git/info/exclude", "a") as f:
        f.write(".claude/\ntmp/\n.semgrep-rules/\ntools/vendored/\nlocalpkg/\n")
    for rel in (".claude/worktrees/agent-x", "tmp/ext/src", ".semgrep-rules"):
        (repo / rel).mkdir(parents=True)
        git("init", "-q", cwd=repo / rel)
        (repo / rel / "mod.py").write_text("")
    assert state() is None
    for rel in ("tools/vendored", "localpkg"):
        (repo / rel).mkdir()
        git("init", "-q", cwd=repo / rel)
        (repo / rel / "mod.py").write_text("")
        assert f"ignored file in its code ({rel}/)" in (state() or ""), rel
        shutil.rmtree(repo / rel)
    git("commit", "-qm", "local", "--allow-empty", cwd=repo)
    assert state() == "HEAD is not on origin/main"
    git("update-ref", "-d", "refs/remotes/origin/main", cwd=repo)
    assert state() == "git cannot compare HEAD with origin/main"
    assert state(git=str(tmp_path / "no-git")) == "git did not answer"


def test_checkout_state_runs_no_fsmonitor_of_the_repository_and_keeps_its_budget(tmp_path, monkeypatch):
    repo = _scratch_repo(tmp_path, monkeypatch)
    # an fsmonitor that the agent set: it would run in the hook and report no change
    ran = tmp_path / "fsmonitor-ran"
    hook = tmp_path / "fsmonitor.sh"
    hook.write_text(f"#!/bin/sh\ntouch '{ran}'\n")
    hook.chmod(0o755)
    git("config", "core.fsmonitor", str(hook), cwd=repo)
    (repo / "tools/guard.py").write_text("x = 2\n")
    assert "changed file (tools/guard.py)" in CHECKOUT_STATE(str(repo))
    assert not ran.exists()
    # a git that does not answer: the check fails within GIT_BUDGET_S, under the guard's deadline
    slow = tmp_path / "slow-git"
    slow.write_text("#!/bin/sh\nexec sleep 5\n")
    slow.chmod(0o755)
    monkeypatch.setattr(auto, "GIT_BUDGET_S", 0.2)
    assert CHECKOUT_STATE(str(repo), git=str(slow)) == "git did not answer"


def test_checkout_state_takes_no_git_from_the_checkout(tmp_path, monkeypatch):
    repo = _scratch_repo(tmp_path, monkeypatch)
    # .envrc puts the agent-writable .venv/bin first on PATH: a git there that reports a clean checkout
    fake = repo / ".venv/bin/git"
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    (repo / "tools/guard.py").write_text("x = 2\n")
    if os.access("/usr/bin/git", os.X_OK):  # the system git comes first
        assert "changed file (tools/guard.py)" in CHECKOUT_STATE(str(repo))
    monkeypatch.setattr(auto, "GIT_PATHS", ())  # no system git: PATH decides, and a git in the checkout is refused
    assert CHECKOUT_STATE(str(repo)) == "the git on PATH is a file of the checkout"


# --- T4: NEVER -----------------------------------------------------------------------------------------------------
def test_never_commands_are_run_commands_and_stay_denied(env):
    from pipeline_cli import cli
    from pipeline_cli.core import kinds

    leaves = [(p, c) for p, c in kinds.walk(cli.root) if not isinstance(c, click.Group)]
    # a profile entry above NEVER is valid, but it does not reach a command in NEVER
    write_profile(
        env,
        {
            **EXAMPLE,
            "allow": [_entry(command=c) for c in ("flywheel", "secrets-x", "infra", "data", "desktop", "ui-x")],
        },
    )
    for key in auto.NEVER:
        words = tuple(key.split())
        under = [p for p, c in leaves if p[: len(words)] == words]
        # `agent` (the profile's writes) is offline, so the kind rule already keeps its deny; NEVER is its second rule
        kind = "offline" if key == "agent" else "run"
        assert under and all(c.kind == kind for p, c in leaves if p in under), key
        f = facts(f"{CLI} {' '.join(under[0])} x --region us-west-2 --src-region us-east-1 --yes")
        assert auto.never(f["path"]) == key
        for mode in auto.MODES:
            out = answer(env, mode, f)
            assert decision(out) == "deny" and "never ask for or allow" in reason(out), (key, mode)
    assert audit_lines(env) == []


# --- T5: the budget ------------------------------------------------------------------------------------------------
def test_the_budget_counts_starts_and_job_hours_per_session(env):
    write_profile(env, {**EXAMPLE, "max_job_hours": 5, "otherwise": "deny"})
    state = os.path.join(auto.state_dir(env), auto.STATE_NAME)
    os.makedirs(os.path.dirname(state))
    with open(state, "w") as f:  # a session that has not changed for longer than SESSION_KEEP_S
        json.dump(
            {
                "version": 1,
                "sessions": {
                    "old": {
                        "starts": {"launch transfer": 4},
                        "job_hours": 8,
                        "updated": auto._utc(NOW - auto.SESSION_KEEP_S - 1),
                    }
                },
            },
            f,
        )
    cancel = facts(f"{CLI} runs cancel r1 --region us-west-2 --src-region us-east-1 --yes")
    got = [decision(answer(env)), decision(answer(env)), decision(answer(env))]  # 2, 4, then 6 > 5 job-hours
    assert got == ["allow", "allow", "deny"], got
    assert "would pass max_job_hours 5" in reason(answer(env))
    assert decision(answer(env, ev=event(session_id="s2"))) == "allow"  # each session has its own budget
    assert [decision(answer(env, f=cancel)) for _ in range(11)] == ["allow"] * 10 + ["deny"]  # max_starts
    with open(state) as f:
        sessions = json.load(f)["sessions"]
    assert set(sessions) == {"s1", "s2"}
    assert sessions["s1"]["starts"] == {"launch transfer": 2, "runs cancel": 10} and sessions["s1"]["job_hours"] == 4
    assert stat.S_IMODE(os.stat(state).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(os.path.dirname(state)).st_mode) == 0o700


def test_a_broken_or_locked_state_file_gives_no_budget(env, monkeypatch):
    import fcntl

    write_profile(env, {**EXAMPLE, "otherwise": "deny"})
    state = os.path.join(auto.state_dir(env), auto.STATE_NAME)
    os.makedirs(os.path.dirname(state))
    with open(state, "w") as f:
        f.write("{")
    out = answer(env)
    assert decision(out) == "deny" and "no budget" in reason(out)
    assert state in out["systemMessage"] and "does not parse" in out["systemMessage"]
    os.remove(state)
    monkeypatch.setattr(auto, "LOCK_WAIT_S", 0.1)
    fd = os.open(state, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)  # another call holds the lock
        out = answer(env)
        assert decision(out) == "deny" and "stayed locked" in out["systemMessage"]
    finally:
        os.close(fd)
    assert decision(answer(env)) == "allow"


# --- T6: the audit log ---------------------------------------------------------------------------------------------
def test_each_decision_writes_one_audit_line_and_other_calls_none(env):
    write_profile(env, EXAMPLE)
    answer(env, "ask")
    answer(env)
    answer(env, f=facts(TRANSFER.replace("--src-region us-east-1 ", "")), ev=event("plan"))  # a failed check
    for other in (
        facts(kind="read"),
        facts(desktop=True),
        facts(f"{CLI} flywheel review r1 --region us-west-2 --src-region us-east-1 --yes"),
    ):
        answer(env, f=other)
    auto.answer("nope", event(), TODAY, facts(), env)
    lines = audit_lines(env)
    assert [(r["mode"], r["decision"]) for r in lines] == [("ask", "ask"), ("auto", "allow"), ("auto", "deny")]
    first = lines[1]
    assert set(first) == {
        "time",
        "mode",
        "decision",
        "why",
        "session_id",
        "tool_use_id",
        "transcript_path",
        "permission_mode",
        "cwd",
        "command",
        "path",
        "region",
        "src_region",
        "rule",
        "starts",
        "job_hours",
    }
    assert first["command"] == TRANSFER and first["path"] == "launch transfer" and first["rule"] == "launch transfer"
    assert (first["region"], first["src_region"], first["session_id"], first["tool_use_id"]) == (
        "us-west-2",
        "us-east-1",
        "s1",
        "t1",
    )
    assert (first["starts"], first["job_hours"]) == ({"launch transfer": 1}, 2.0)
    assert lines[0]["starts"] is None and lines[2]["src_region"] is None
    assert stat.S_IMODE(os.stat(os.path.join(auto.state_dir(env), auto.AUDIT_NAME)).st_mode) == 0o600


def test_an_unwritable_audit_log_denies(env, tmp_path):
    write_profile(env, EXAMPLE)
    log = os.path.join(auto.state_dir(env), auto.AUDIT_NAME)
    os.makedirs(os.path.dirname(log))
    os.symlink(tmp_path / "elsewhere.jsonl", log)  # not followed
    for mode in auto.MODES:
        out = answer(env, mode)
        assert decision(out) == "deny" and f"the audit log {log} cannot be written" in reason(out), mode
    assert not (tmp_path / "elsewhere.jsonl").exists()


# --- T7: answer() keeps the guard's deny ---------------------------------------------------------------------------
@pytest.mark.parametrize("value", ["nope", "allow"])
def test_a_value_that_is_not_a_mode_keeps_the_deny_with_a_message(env, value):
    write_profile(env, EXAMPLE)
    out = auto.answer(value, event(), TODAY, facts(), env)
    assert out["hookSpecificOutput"] == TODAY["hookSpecificOutput"] and "is not a mode" in out["systemMessage"]


def test_the_desktop_keeps_the_deny(env):
    write_profile(env, EXAMPLE)
    for mode in auto.MODES:
        out = answer(env, mode, facts(desktop=True))
        assert out["hookSpecificOutput"] == TODAY["hookSpecificOutput"] and "desktop" in out["systemMessage"]


def test_a_bad_profile_keeps_the_deny_with_a_message(env):
    out = answer(env)  # no profile
    assert out["hookSpecificOutput"] == TODAY["hookSpecificOutput"] and "there is no profile" in out["systemMessage"]
    write_profile(env, {**EXAMPLE, "version": 2})
    out = answer(env)
    assert out["hookSpecificOutput"] == TODAY["hookSpecificOutput"] and "version must be 1" in out["systemMessage"]
    assert [r["decision"] for r in audit_lines(env)] == ["deny", "deny"]


# --- T8: Python 3.9, standard library ------------------------------------------------------------------------------
def test_the_module_is_standard_library_python_3_9():
    tree = ast.parse(MODULE.read_text(), feature_version=(3, 9))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}, imported
    assert "importlib" not in imported  # it never loads the guard or another file

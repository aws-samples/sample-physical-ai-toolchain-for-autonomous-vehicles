"""Offline checks of scripts/desktop/, `desktop image` and the opt-in trigger policy, with stub executables on PATH."""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import types
import zipfile
from pathlib import Path

import pytest

import cfn
from helpers import (
    CLI,
    RUN_GPU,
    UNSPECIFIED,
    bash_script,
    checkout_files,
    code_only,
    heredoc,
    link_jq,
    load_module,
    needs_jq,
    pins_env,
    run_bash,
    run_gpu_types,
    run_python,
    update_json,
    write_exe,
    write_pins_env,
)
from test_desktop_session import operator  # noqa: F401 (fixture)
from stacks import layout
from stacks import pins as stack_pins
from stacks.desktop_stack import RUNNER_INSTANCE_TYPES, TRIGGER_INSTANCE_TYPES
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
DESKTOP = ROOT / "scripts/desktop"
BIN = DESKTOP / "bin"
DESKTOP_SH = ROOT / "bin/desktop.sh"
NS = "/pai-auto"
# stand-ins for /opt/desktop/lib.sh and /opt/pins.env
TOOL_PINS = {
    "PAI_DESKTOP_LIB": str(DESKTOP / "lib.sh"),
    "PAI_PINS_ENV": str(write_pins_env(Path(tempfile.mkdtemp(prefix="pai-pins-env-")) / "pins.env")),
}
atexit.register(shutil.rmtree, Path(TOOL_PINS["PAI_PINS_ENV"]).parent, True)

# A baked AMI installs the tools again only when TOOLS_REV changes, so each change to tools.sh increases
# TOOLS_REV of scripts/desktop_setup.sh and updates both values here.
TOOLS_REV = "7"
TOOLS_SH_SHA256 = "9cc60d2b4f04892580cd5861564760ddb7059e8fe54d5a15fe7d203af0d76904"  # pragma: allowlist secret  sha256 of tools.sh, no secret


def _bash_major() -> int:
    out = subprocess.run(["bash", "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True).stdout
    return int(out.strip() or 0)


def _bash_scripts() -> list[Path]:
    return [p for p in checkout_files(BIN, recursive=False) if p.read_text().startswith("#!/bin/bash")]


# --- syntax and conventions -------------------------------------------------------------------------------
@pytest.mark.parametrize("path", _bash_scripts(), ids=lambda p: p.name)
def test_desktop_bin_shell_syntax(path):
    """No .sh suffix, so tests/test_scripts.py does not see them."""
    r = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert os.access(path, os.X_OK), f"{path.name} is not executable (desktop_setup.sh installs bin/* as-is)"


def test_tools_rev_is_bumped_with_tools_sh():
    rev = re.search(r"^TOOLS_REV=(\S+)", (ROOT / "scripts/desktop_setup.sh").read_text(), re.M).group(1)
    sha = hashlib.sha256((DESKTOP / "tools.sh").read_bytes()).hexdigest()
    assert (rev, sha) == (TOOLS_REV, TOOLS_SH_SHA256), (
        f"scripts/desktop/tools.sh (sha256 {sha}) or TOOLS_REV={rev} changed: increase TOOLS_REV in "
        "scripts/desktop_setup.sh with every change to tools.sh, and put both here"
    )


def test_aws_cli_zip_needs_a_signature_by_the_pinned_key():
    """A signature by another key of the same keyring, or of other bytes, is refused."""
    text = (DESKTOP / "tools.sh").read_text()
    assert re.search(r'^AWSCLI_KEY_FPR="\$PIN_AWSCLI_KEY_FPR"', text, re.M)
    assert re.fullmatch(r"[0-9A-F]{40}", pins_env()["PIN_AWSCLI_KEY_FPR"])
    assert 'signed_by "$T/awscli.zip" "$T/awscli.zip.sig" "$T/awscli.gpg" "$AWSCLI_KEY_FPR"; then' in text
    if not (shutil.which("gpg") and shutil.which("gpgv")):
        pytest.skip("gpg / gpgv not installed")
    func = re.search(r"^signed_by\(\) \{.*?^\}\n", text, re.M | re.S).group(0)
    home = Path(tempfile.mkdtemp(dir="/tmp"))  # nosec B108  # mkdtemp: a short private GNUPGHOME: gpg-agent's socket path has a length limit
    env = {**os.environ, "GNUPGHOME": str(home)}

    def run_gpg(*args: str) -> str:
        return subprocess.run(
            ["gpg", "--batch", "--pinentry-mode", "loopback", "--passphrase", "", *args],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout

    script = bash_script(func + 'signed_by "$@"')

    def signed_by(file: Path, sig: Path, fpr: str) -> int:
        return subprocess.run(
            ["bash", script, str(file), str(sig), str(home / "keyring"), fpr], env=env, timeout=60
        ).returncode

    try:
        fpr = {}
        for uid in ("aws-cli", "other"):
            run_gpg("--quick-gen-key", f"{uid} <{uid}@example.com>", "ed25519", "sign", "never")
            out = run_gpg("--with-colons", "--list-keys", f"{uid}@example.com")
            fpr[uid] = re.search(r"^fpr:+([0-9A-F]{40}):", out, re.M).group(1)
        (home / "keyring").write_bytes(
            subprocess.run(["gpg", "--export"], env=env, capture_output=True, check=True).stdout
        )
        zip_, sig, other = home / "awscli.zip", home / "awscli.zip.sig", home / "other.sig"
        zip_.write_bytes(b"PK\x03\x04 the AWS CLI")
        run_gpg("--local-user", fpr["aws-cli"], "--detach-sign", "-o", str(sig), str(zip_))
        run_gpg("--local-user", fpr["other"], "--detach-sign", "-o", str(other), str(zip_))
        assert signed_by(zip_, sig, fpr["aws-cli"]) == 0
        assert signed_by(zip_, other, fpr["aws-cli"]) == 1
        zip_.write_bytes(b"PK\x03\x04 something else")
        assert signed_by(zip_, sig, fpr["aws-cli"]) == 1
    finally:
        subprocess.run(["gpgconf", "--kill", "gpg-agent"], env=env, capture_output=True)
        shutil.rmtree(home, ignore_errors=True)


_AWS_CALL = re.compile(r"\baws\s+(?:\$\{?[A-Za-z_]+\}?\s+|--[a-z-]+\s+\S+\s+)*([a-z][a-z0-9-]*)\s+([a-z][a-z0-9-]*)")


@pytest.mark.parametrize("name", ["pai-status", "pai-sfn"])
def test_status_tools_are_read_only(name):
    code = code_only((BIN / name).read_text())
    calls = _AWS_CALL.findall(code)
    assert calls, "no aws calls found (parser broken?)"
    for svc, op in calls:
        assert re.match(r"(describe-|list-|get-|ls$)", op), f"{name}: aws {svc} {op} is not read-only"
        assert op not in {"get-secret-value", "get-object"}, f"{name}: aws {svc} {op}"
    assert "--with-decryption" not in code and "start-execution" not in code and "stop-execution" not in code


def _run_commands() -> dict[str, dict]:
    """The CLI's run commands as `commands --json` lists them (path -> row)."""
    import click
    from pipeline_cli.cli import root
    from pipeline_cli.core import kinds

    return {
        " ".join(p): kinds.describe(p, c)
        for p, c in kinds.walk(root)
        if not isinstance(c, click.Group) and getattr(c, "kind", None) == kinds.RUN
    }


def _pai_run_tables() -> dict[str, set[str]]:
    """pai-run's "|a b|c|" lists (NEEDS_TRIGGER starts with ${SFN_STAGE}) and its GUARD keys."""
    text = (BIN / "pai-run").read_text()
    raw = dict(re.findall(r'^([A-Z_]+)="(\|[^"]*)"$', text, re.M))
    raw["NEEDS_TRIGGER"] = re.search(r'^NEEDS_TRIGGER="\$\{SFN_STAGE\}([^"]*)"$', text, re.M).group(1)
    out = {k: {p for p in v.split("|") if p} for k, v in raw.items()}
    out["NEEDS_TRIGGER"] |= out["SFN_STAGE"]
    out["GUARD"] = set(_pai_run_guards())
    return out


def _pai_run_guards() -> dict[str, str]:
    body = re.search(r"^declare -A GUARD=\((.*?)\)$", (BIN / "pai-run").read_text(), re.M | re.S).group(1)
    return dict(re.findall(r'\["([a-z0-9 -]+)"\]="([^"]+)"', body))


def test_pai_run_tables_name_only_run_commands_and_every_step_functions_stage():
    """pai-sfn also lists the same state machines as bin/pipeline-run.sh status."""
    runs, tables = set(_run_commands()), _pai_run_tables()
    assert set(tables) == {"SFN_START", "SFN_STAGE", "NEEDS_TRIGGER", "OPERATOR_ONLY", "GUARD"}
    for name, paths in tables.items():
        assert paths <= runs, f"pai-run {name}: {sorted(paths - runs)} are not run commands of the CLI"
    stage = tables["SFN_STAGE"]
    assert stage == {f"launch {s}" for s in S.STAGES}
    assert stage <= tables["NEEDS_TRIGGER"] and stage <= tables["GUARD"]
    assert not tables["OPERATOR_ONLY"] & tables["NEEDS_TRIGGER"]
    keys = re.search(r'^KEYS="([^"]*)"', (BIN / "pai-sfn").read_text(), re.M).group(1).split()
    status = re.search(r"for k in (.*?); do", (ROOT / "bin/pipeline-run.sh").read_text(), re.S).group(1)
    assert [f"{k}-state-machine-arn" for k in keys] == status.replace("\\", " ").split()
    assert {f"{s}-stage" for s in S.STAGES} <= set(keys)


def test_pai_run_points_at_the_plans_guard_of_each_stage():
    """pai.toml sets each stage's guard, so pai-run holds no copy (lib/launch.py guard_note)."""
    guards = _pai_run_guards()
    assert {guards[f"launch {s}"] for s in S.STAGES} == {"$PLAN_GUARD"}
    assert "billing guard:" in re.search(r"^PLAN_GUARD='([^']+)'", (BIN / "pai-run").read_text(), re.M).group(1)


def test_base_trigger_types_cover_the_run_gpu_defaults():
    run_gpu = RUN_GPU.read_text()
    head = run_gpu.split('elif [ "$JOB" = curate ]')[0]
    # A list may name a variable of the same head (RENDERER=sim-auto's SIM_FLASH4_TYPES)
    names = dict(re.findall(r'^\s*([A-Z0-9_]+)="([^"$]*)"$', head, re.M))
    lists = [
        re.sub(r"\$([A-Z0-9_]+)", lambda v: names[v.group(1)], m)
        for m in re.findall(r'TYPES="\$\{TYPES:-([^}]+)\}"', head)
    ]
    defaults = {t for m in lists for t in m.split()}
    defaults -= set(RUNNER_INSTANCE_TYPES["autolabel"])  # defaults of caption / embed (data lake, operator only)
    # The desktop does not start transfer-mv (an 8-GPU instance) directly (only through the Step Functions
    # pai-auto-stage-transfer-mv), nor Sim-Auto's FlashAttention-4 types (8-GPU Hopper and B200 instances): its own
    # default is a g7e
    defaults -= set(run_gpu_types("transfer-mv")) | set(names["SIM_FLASH4_TYPES"].split())
    assert defaults <= set(TRIGGER_INSTANCE_TYPES), sorted(defaults - set(TRIGGER_INSTANCE_TYPES))


def test_launchers_read_the_cli_commands_as_the_desktop_user():
    """launchers.sh runs as root over the user's checkout, so it never runs that Python. A command name goes into a
    file name or an Exec= line only in the CLI's path form."""
    text = code_only((DESKTOP / "launchers.sh").read_text())
    assert 'sudo -u "$U" -H env PAI_REPO="$REPO" /usr/local/bin/pai-run --list' in text
    assert "python" not in text and "pipeline_cli" not in text and "Makefile" not in text
    assert '[[ "$path" =~ ^[a-z][a-z0-9-]*( [a-z][a-z0-9-]*)*$ ]] || continue' in text
    used = set(re.findall(r'"pai-ui ([a-z-]+)"', text))
    actions = set(re.findall(r"^  ([a-z-]+)\)", (BIN / "pai-ui").read_text(), re.M))
    assert used and used <= actions, f"pai-ui has no action {sorted(used - actions)}"


def test_pai_install_versions_are_pinned():
    text, env = (BIN / "pai-install").read_text(), pins_env()
    for var in (
        "ISAACSIM",
        "FIFTYONE",
        "FIFTYONE_BRAIN",
        "FIFTYONE_DB",
        "RERUN",
        "MCAP",
        "FOXGLOVE_SCHEMAS_PROTOBUF",
        "PROTOBUF",
        "LICHTBLICK",
        "NCORE",
        "USD",
    ):
        assert re.search(rf'^{var}_VERSION="\$\{{{var}_VERSION:-\$PIN_{var}_VERSION\}}"', text, re.M), var
        assert re.fullmatch(r"[0-9][0-9.]*", env[f"PIN_{var}_VERSION"]), var
    assert re.search(r'^NCORE_COMMIT="\$\{NCORE_COMMIT:-\$PIN_NCORE_COMMIT\}"', text, re.M)
    assert re.fullmatch(r"[0-9a-f]{40}", env["PIN_NCORE_COMMIT"])


# --- stubs: run the scripts offline ---------------------------------------------------------------------
@pytest.fixture
def fake_aws(tmp_path):
    """aws stub: answers the orchestration contract (loop machine only) and logs every call."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    log = tmp_path / "aws.log"
    sm = "arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-loop"
    write_exe(
        stubs,
        "aws",
        f"""\
        echo "$*" >> {log}
        case "$1 $2" in
          "ssm get-parameter")
            case "$*" in
              *{NS}/orchestration/loop-state-machine-arn*) echo {sm} ;;
              *{NS}/ops/dashboard-name*) echo PhysicalAiAutoOps-Dashboard ;;
              *) echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
            esac ;;
          "stepfunctions list-executions") printf 'pai-20261016T000000Z-abc\\tSUCCEEDED\\t2026-10-16\\t2026-10-16\\n' ;;
          "stepfunctions describe-execution")
            case "$*" in *execution:pai-auto-loop:pai-20261016T000000Z-abc*) echo ok ;; *) exit 254 ;; esac ;;
          *) echo "An error occurred (AccessDenied)" >&2; exit 254 ;;
        esac
        """,
    )
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "REGION": "us-east-2", "HOME": str(tmp_path)}
    return env, log, stubs


def test_pai_sfn_lists_deployed_machines_and_skips_missing_keys(fake_aws):
    env, log, _ = fake_aws
    r = subprocess.run(["bash", str(BIN / "pai-sfn"), "ls", "3"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "== pai-auto-loop" in r.stdout and "pai-20261016T000000Z-abc" in r.stdout
    assert "pai-auto-transfer" not in r.stdout  # key not published -> skipped silently
    calls = log.read_text().splitlines()
    assert any("--max-items 3" in c for c in calls)
    assert all(re.match(r"(ssm get-parameter|stepfunctions (list|describe|get)-)", c) for c in calls), calls


def test_pai_sfn_surfaces_ssm_errors_instead_of_no_machines(tmp_path):
    """Only ParameterNotFound means 'not deployed'. Expired credentials must not look like an empty deployment."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    write_exe(
        stubs,
        "aws",
        """\
        echo "An error occurred (ExpiredTokenException) when calling the GetParameter operation" >&2; exit 254
        """,
    )
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "REGION": "us-east-2", "HOME": str(tmp_path)}
    for args in (["ls"], ["show", "pai-x"]):
        r = subprocess.run(["bash", str(BIN / "pai-sfn"), *args], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode != 0 and "ExpiredTokenException" in r.stderr, (args, r.stdout, r.stderr)
        assert "no state machines" not in r.stdout and "no execution named" not in r.stderr


def test_pai_sfn_resolves_an_execution_name_to_the_console_url(fake_aws):
    env, _, _ = fake_aws
    r = subprocess.run(
        ["bash", str(BIN / "pai-sfn"), "url", "pai-20261016T000000Z-abc"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == (
        "https://us-east-2.console.aws.amazon.com/states/home?region=us-east-2#/v2/executions/"
        "details/arn:aws:states:us-east-2:123456789012:execution:pai-auto-loop:"
        "pai-20261016T000000Z-abc"
    )
    bad = subprocess.run(
        ["bash", str(BIN / "pai-sfn"), "show", "x;rm -rf /"], env=env, capture_output=True, text=True, timeout=60
    )
    assert bad.returncode != 0 and "not an execution ARN or name" in bad.stderr


def test_pai_status_dashboard_url(fake_aws):
    env, _, _ = fake_aws
    r = subprocess.run(
        ["bash", str(BIN / "pai-status"), "dashboard"], env=env, capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == (
        "https://us-east-2.console.aws.amazon.com/cloudwatch/home?region=us-east-2"
        "#dashboards/dashboard/PhysicalAiAutoOps-Dashboard"
    )


def test_pai_status_lists_the_runs_from_the_status_records(fake_aws, tmp_path):
    """Newest day first, newest ID first, 5 per stage."""
    env, log, stubs = fake_aws
    ids = [f"01JCXYZ00000000000000000{c}" for c in "ABCDEFG"]
    write_exe(
        stubs,
        "aws",
        f"""\
        echo "$*" >> {log}
        case "$*" in
          "ssm get-parameter --name /pai-auto/datalake/bucket"*) echo lake-bucket ;;
          *"s3 ls s3://lake-bucket/catalog/status/stage=nurec/dt=2026-11-02/"*)
            for i in {" ".join(ids[:3])}; do echo "2026-11-02 10:00:00 9 $i.json"; done ;;
          *"s3 ls s3://lake-bucket/catalog/status/stage=nurec/dt=2026-11-01/"*)
            for i in {" ".join(ids[3:])}; do echo "2026-11-01 10:00:00 9 $i.json"; done ;;
          *"s3 ls s3://lake-bucket/catalog/status/stage=nurec/"*) printf '   PRE dt=2026-11-01/\\n   PRE dt=2026-11-02/\\n' ;;
          *) exit 254 ;;
        esac
        """,
    )
    (tmp_path / "lib.sh").write_text("pai_stage_runs() { :; }\n")
    env = {**env, "PAI_DESKTOP_LIB": str(tmp_path / "lib.sh"), "BUCKET": "artifacts", "PATH": f"{BIN}:{env['PATH']}"}
    r = subprocess.run(["bash", str(BIN / "pai-status")], env=env, capture_output=True, text=True, timeout=60)
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("nurec"))
    assert line.split() == ["nurec", *sorted(ids[:3], reverse=True), *sorted(ids[3:], reverse=True)[:2]], r.stdout
    assert "runs/stage=nurec" not in log.read_text()  # the records answered: no run folder listing


def test_pai_status_reads_the_hard_limit_of_the_deadline_file(fake_aws, tmp_path):
    """The deadline file holds `<instance ID> <epoch> <boot ID>` (lib.sh desktop_set_deadline)."""
    env, _, _ = fake_aws
    state = tmp_path / "state"
    state.mkdir()
    (state / "deadline").write_text(f"i-0123456789abcdef0 {int(time.time()) + 2 * 3600 + 630} 0f1e2d3c4b5a\n")
    (tmp_path / "lib.sh").write_text("pai_stage_runs() { :; }\n")
    env = {**env, "DESKTOP_STATE": str(state), "PAI_DESKTOP_LIB": str(tmp_path / "lib.sh"), "BUCKET": "artifacts"}
    r = subprocess.run(["bash", str(BIN / "pai-status")], env=env, capture_output=True, text=True, timeout=60)
    assert "unbound variable" not in r.stderr, r.stderr
    assert "(2 h 10 min left" in r.stdout, r.stdout


@pytest.fixture
def desktop_cli(fake_aws, tmp_path):
    """A stand-in CLI that logs its argv and exits PLAN_RC on a plan, and stub zenity."""
    env, _, stubs = fake_aws
    repo = tmp_path / "repo"
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("")
    rows = tmp_path / "commands.json"
    rows.write_text(json.dumps(list(_run_commands().values())))
    write_exe(
        repo / ".venv/bin",
        "python",
        f"""\
        if [ "$1 $2 $3" = "-I -m pipeline_cli" ]; then
          shift 3
          [ "$*" = "commands --json" ] && exec cat {rows}
          (IFS=$'\\x1f'; printf '%s\\n' "$*") >> {tmp_path}/cli.log
          for a in "$@"; do [ "$a" = --yes ] && {{ echo "started"; exit 0; }}; done
          echo "plan for $1 $2"; exit "${{PLAN_RC:-0}}"
        fi
        exec {sys.executable} "$@"
        """,
    )
    write_exe(
        stubs,
        "zenity",
        f"""\
        (IFS=$'\\x1f'; printf '%s\\n' "$*") >> {tmp_path}/zenity.log
        case "$*" in
          *--forms*) printf '%s\\n' "$ZENITY_FORM" ;;
          *--question*) exit "${{ZENITY_Q:-1}}" ;;
        esac
        """,
    )
    write_exe(stubs, "xfce4-terminal", 'while [ "$1" != -x ]; do shift; done; shift; exec "$@"\n')
    log = tmp_path / "cli.log"

    def calls() -> list[list[str]]:
        return [line.split("\x1f") for line in log.read_text().splitlines()] if log.exists() else []

    return {**env, "PAI_REPO": str(repo)}, calls, tmp_path / "zenity.log"


@pytest.mark.skipif(_bash_major() < 4, reason="pai-run needs bash 4 (associative arrays); the desktop has bash 5")
@pytest.mark.parametrize("plan_rc, start, started", [(0, 0, True), (0, 1, False), (3, 0, False)])
def test_pai_run_plans_and_starts_with_yes_only_after_the_dialog(desktop_cli, tmp_path, plan_rc, start, started):
    """Each form value is one argv element (--flag=value), so shell syntax in a value runs nothing."""
    env, calls, zlog = desktop_cli
    mark = tmp_path / "ran"
    want = {
        "--clip-id": "0123abcd-0000-4000-8000-000000000000",
        "--epochs": "2",
        "--cameras": f"$(touch {mark})",
        "--clips": "clips/d1/a.mp4 clips/d1/b.mp4",
        "--wait": "--no-wait",
    }
    opts = {next(f for f in o["flags"] if f.startswith("--")): o for o in _run_commands()["pipeline run"]["options"]}
    names = [n for n in opts if n not in ("--region", "--src-region", "--profile", "--yes", "--json")]
    # zenity returns an untouched combo's first item: pai-run's "(default)", not ""
    untouched = {n: "(default)" if opts[n]["flag"] or opts[n]["choices"] else "" for n in names}
    assert any(v == "(default)" for n, v in untouched.items() if n not in want)
    form = "\x1f".join(want.get(n, untouched[n]) for n in names)
    r = subprocess.run(
        ["bash", str(BIN / "pai-run"), "pipeline", "run"],
        timeout=60,
        capture_output=True,
        text=True,
        env={**env, "ZENITY_FORM": form, "ZENITY_Q": str(start), "PLAN_RC": str(plan_rc)},
    )
    assert r.returncode == plan_rc, r.stdout + r.stderr
    args = [
        "--clip-id=0123abcd-0000-4000-8000-000000000000",
        "--clips=clips/d1/a.mp4",
        "--clips=clips/d1/b.mp4",
        "--epochs=2",
        f"--cameras=$(touch {mark})",
        "--no-wait",
    ]
    plan = ["pipeline", "run", *args]
    assert calls() == ([plan, ["pipeline", "run", "--yes", *args]] if started else [plan])
    assert not mark.exists()
    z = zlog.read_text()
    assert "--add-entry=--clip-id" in z and "--add-combo=--wait" in z  # the CLI's own options
    assert "--combo-values=(default)|" in z  # an untouched combo sends nothing (no silent --force, no first backend)
    if plan_rc:
        assert "--question" not in z and "nothing was started" in r.stdout
    else:
        assert "Starts a Step Functions execution" in z
        assert "not deployed with [tools.desktop] trigger = true" in z  # the stub has no /…/desktop-trigger marker
    if not started and not plan_rc:
        assert "not started" in r.stdout


def test_pai_run_offers_no_preset_file_because_the_desktop_writes_no_run_folder(tmp_path):
    """--preset-file writes into the run's folder with the caller's credentials, and the desktop's role writes no run
    folder."""
    text = (BIN / "pai-run").read_text()
    rows = tmp_path / "rows.py"  # pai-run's ROWS program
    rows.write_text(text[text.index("read -r -d '' ROWS <<'PY'\n") + 26 : text.index("\nPY\n")])
    r = run_python(
        "-I",
        rows,
        "launch transfer",
        input=json.dumps(list(_run_commands().values())),
        capture_output=True,
        text=True,
        timeout=60,
    )
    names = [line.split("\t")[1] for line in r.stdout.splitlines()[1:]]
    assert r.returncode == 0 and "--preset" in names and "--clips" in names, r.stdout + r.stderr
    assert "--preset-file" not in names and "--preset-file" in str(_run_commands()["launch transfer"])


@pytest.mark.skipif(_bash_major() < 4, reason="pai-run needs bash 4 (associative arrays); the desktop has bash 5")
def test_pai_run_lists_the_run_commands_the_desktop_can_start(desktop_cli):
    env, calls, _ = desktop_cli
    r = subprocess.run(["bash", str(BIN / "pai-run"), "--list"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    listed = {line.split("\t")[0] for line in r.stdout.splitlines()}
    assert listed == set(_run_commands()) - _pai_run_tables()["OPERATOR_ONLY"]
    assert {"launch nurec", "pipeline run"} <= listed and calls() == []


def test_pai_fiftyone_search_runs_are_ordered_by_result_time(tmp_path):
    """The newest result prints last: pai-ui and the FiftyOne plugin reverse the list."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    a, b, rid = (layout.new_run_id(ms=1_800_000_000_000, rnd=n) for n in (1, 2, 3))
    new = [
        [layout.run_prefix("search-query", a) + "result.json", "2026-10-01T00:00:00+00:00"],
        [layout.run_prefix("search-query", rid) + "result.json", "2026-10-20T00:00:00+00:00"],
        [layout.run_prefix("search-query", b) + "result.json", "2026-10-10T00:00:00+00:00"],
    ]
    write_exe(
        stubs,
        "aws",
        f"""\
        echo "$*" >> {tmp_path}/aws.log
        case "$1 $2 $*" in
          "ssm get-parameter"*) echo lake-bucket ;;
          *"--prefix runs/stage=search-query/"*) echo '{json.dumps(new)}' ;;
          "s3api list-objects-v2"*) echo '[]' ;;
          *) exit 254 ;;
        esac
        """,
    )
    env = {
        **os.environ,
        **TOOL_PINS,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "N": "2",
        "PAI_DESKTOP_DIR": str(DESKTOP),
    }
    r = subprocess.run(
        ["bash", str(BIN / "pai-fiftyone"), "search-runs"], env=env, capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == [b, rid]  # N=2: the two newest
    call = [c for c in (tmp_path / "aws.log").read_text().splitlines() if c.startswith("s3api")][0]
    assert "--output json" in call and "LastModified" in call and "--bucket lake-bucket" in call


@pytest.mark.parametrize("run, ok", [(layout.new_run_id(ms=1_800_000_000_000, rnd=3), True), ("rt-x/../y", False)])
def test_pai_fiftyone_search_loads_the_run_that_make_search_declares(tmp_path, run, ok):
    """It loads only a ULID from the RUN_ID= line of bin/search.sh, as the FiftyOne plugin's search operator does."""
    repo, stubs = tmp_path / "repo", tmp_path / "bin"
    (repo / "bin").mkdir(parents=True)
    stubs.mkdir()
    write_exe(
        repo / "bin",
        "search.sh",
        f"""\
        echo "search (runtime): query=\\"$QUERY\\" k=$K"
        echo "RUN_ID={run}"
        echo "later: {CLI} search show {run}"
        """,
    )
    write_exe(
        stubs,
        "aws",
        f"""\
        echo "$*" >> {tmp_path}/aws.log
        case "$1 $2" in
          "ssm get-parameter") echo lake-bucket ;;
          "s3 cp") echo '{{"hits": [{{"clip_s3": "s3://lake-bucket/clips/d1/cam/a.mp4"}}]}}' > "$4" ;;
        esac
        """,
    )
    write_exe(stubs, "pai-install", "exit 0\n")
    venv = tmp_path / "venvs/fiftyone/bin"
    venv.mkdir(parents=True)
    write_exe(venv, "python", f'echo "$*" >> {tmp_path}/fo.log\n')
    env = {
        **os.environ,
        **TOOL_PINS,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "PAI_REPO": str(repo),
        "PAI_DESKTOP_DIR": str(DESKTOP),
        "PAI_LIB": str(tmp_path / "lib"),
    }
    r = subprocess.run(
        ["bash", str(BIN / "pai-fiftyone"), "search", "rain at night"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    calls = (tmp_path / "aws.log").read_text() if (tmp_path / "aws.log").exists() else ""
    if ok:
        assert r.returncode == 0, r.stderr
        folder = layout.run_prefix("search-query", run)
        assert f"s3://lake-bucket/{folder}result.json" in calls
        assert f"--name pai-search-{run}" in (tmp_path / "fo.log").read_text()
    else:
        assert r.returncode == 1 and "runs/search-query" not in calls and not (tmp_path / "fo.log").exists()


def test_desktop_tools_find_runs_in_their_run_folder(tmp_path):
    """By the run ID, through run_paths.sh (layout.py)."""
    rid = layout.new_run_id(ms=1_800_000_000_000, rnd=7)
    new = tmp_path / layout.run_prefix("nurec", rid)[len("runs/") :]
    (new / "output/x/artifacts").mkdir(parents=True)
    (new / "output/x/artifacts/last.usdz").write_text("u")
    r = subprocess.run(
        ["bash", "-c", '. "$1"; pai_nurec_usdz "$2"; pai_stage_runs nurec', "_", str(DESKTOP / "lib.sh"), rid],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PAI_RUNS": str(tmp_path), "PAI_LIB": str(tmp_path / "none")},
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [f"{new}/output/x/artifacts/last.usdz", f"{rid} {new}"]


_UUID, _REV = "100ae358-f548-49b8-af4d-c0afdbcfe9ed", stack_pins.value("HF_DATASET_REV")


@pytest.mark.parametrize(
    "inp, reached",
    [
        ({"uri": "s3://gpu-bucket/datasets/seq1/"}, "aws s3 sync s3://gpu-bucket/datasets/seq1/"),
        ({"uri": "s3://gpu-bucket/runs/autolabel/x/"}, None),
        ({"uri": "s3://gpu-bucket/datasets/../runs/x/"}, None),
        (
            {"clip_id": _UUID, "resolved_commit": _REV},
            f"downloading clip {_UUID} (nvidia/PhysicalAI-Autonomous-Vehicles-NCore@{_REV}",
        ),
        (
            {"uri": "s3://gpu-bucket/ncore/source=own/drive_id=d1/run_id=r1/sequence/"},
            "s3 sync s3://gpu-bucket/ncore/source=own/drive_id=d1/run_id=r1/sequence/",
        ),
        ({"uri": "s3://gpu-bucket/ncore/source=own/../../runs/x/"}, None),
        ({"uri": "s3://gpu-bucket/ncore/other/"}, None),
        ({"clip_id": "../../x", "resolved_commit": _REV}, None),
        ({"clip_id": _UUID, "resolved_commit": "main"}, None),
        ({"clip_id": _UUID, "resolved_commit": _REV, "lidar_id": "lidar_front_1"}, "cameras all, lidar lidar_front_1)"),
        ({"clip_id": _UUID, "resolved_commit": _REV, "lidar_id": "*"}, None),
        ({"type": f"ncore {_UUID} - {_REV}"}, None),  # a space would shift the fields: the clip from another one
    ],
)
def test_frames_take_only_checked_inputs_from_an_autolabel_runs_manifest(tmp_path, inp, reached):
    """A GPU runner's role can write the manifest, so each input is checked and must be one word."""
    stubs, log = tmp_path / "bin", tmp_path / "calls.log"
    stubs.mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps({"input": {"type": "ncore", **inp}}))
    write_exe(
        stubs,
        "aws",
        f"""\
        echo "aws $*" >> {log}
        case "$1 $2" in
          "s3 cp") case "$3" in *manifest.json) cp {tmp_path}/manifest.json "$4" ;; *) echo '{{}}' > "$4" ;; esac ;;
          "s3 sync") mkdir -p "$4" ;;
        esac
        """,
    )
    script = 'die() { echo "DIE: $*" >&2; exit 1; }; . "$LIB/frames.sh"; frames_extract 01mcc5rm000000000000000001 "$HOME/frames"'
    r = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            **TOOL_PINS,
            "PATH": f"{stubs}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "WORK": str(tmp_path / "work"),
            "BUCKET": "gpu-bucket",
            "REPO": str(ROOT),
            "LIB": str(DESKTOP / "lib"),
        },
    )
    calls = log.read_text()
    assert r.returncode != 0 and "DIE: " in r.stderr  # the stubs end every case before the extraction
    if reached:
        assert reached in calls + r.stderr, calls + r.stderr
    else:
        assert "s3 sync" not in calls and "downloading clip" not in r.stderr, calls + r.stderr


@pytest.mark.parametrize("env, rev", [({}, "pinned"), ({"HF_REVISION": "0" * 40}, "0" * 40)])
def test_frames_fetch_a_clip_uuid_at_the_pinned_commit_unless_hf_revision_says_otherwise(tmp_path, env, rev):
    """The runners' pin (stacks/pins.py), not a branch that moves."""
    from stacks import pins

    rev = pins.HF_DATASETS["nvidia/PhysicalAI-Autonomous-Vehicles-NCore"] if rev == "pinned" else rev
    stubs = tmp_path / "bin"
    stubs.mkdir()
    write_exe(stubs, "uvx", "exit 1\n")  # no download: it stops right after naming the revision
    r = subprocess.run(
        [
            "bash",
            "-c",
            'die() { echo "DIE: $*" >&2; exit 1; }; . "$LIB/frames.sh"; frames_extract "$1" "$HOME/frames"',
            "_",
            _UUID,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            **TOOL_PINS,
            "PATH": f"{stubs}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "WORK": str(tmp_path / "work"),
            "BUCKET": "gpu-bucket",
            "REPO": str(ROOT),
            "LIB": str(DESKTOP / "lib"),
            **env,
        },
    )
    assert r.returncode != 0 and "DIE: " in r.stderr
    assert f"downloading clip {_UUID} (nvidia/PhysicalAI-Autonomous-Vehicles-NCore@{rev}," in r.stderr, r.stderr


@pytest.mark.parametrize(
    "ref, export_ok",
    [
        ("s3://gpu-bucket/datasets/drive1/seq1/", True),
        ("s3://gpu-bucket/datasets/drive1/seq1/", False),
        ("s3://other-bucket/datasets/seq1/", True),
    ],
)
def test_pai_mcap_exports_the_shared_frames_to_its_own_folder_only(tmp_path, ref, export_ok):
    """A failed export keeps the frames. A sequence outside the artifacts bucket's datasets/ is refused before any
    download."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    log = tmp_path / "calls.log"
    write_exe(
        stubs,
        "aws",
        f"""\
        echo "aws $*" >> {log}
        if [ "$1 $2" = "s3 sync" ]; then mkdir -p "$4" && echo '{{}}' > "$4/seq1.json"; exit 0; fi
        exit 1
        """,
    )
    write_exe(
        stubs,
        "pai-install",
        f"""\
        [ "$1" = --python ] && {{ echo {stubs}/mcap-python; exit; }}
        echo "pai-install $*" >> {log}
        """,
    )
    out_arg = 'while [ $# -gt 0 ]; do [ "$1" = --out ] && out=$2; shift; done\n'
    ncore = tmp_path / "venvs/ncore/bin"
    ncore.mkdir(parents=True)
    write_exe(ncore, "python", out_arg + 'mkdir -p "$out/lidar" && echo "{}" > "$out/frames.json"\n')  # extract_frames
    write_exe(
        stubs,
        "mcap-python",
        f'echo "export $*" >> {log}\n' + out_arg + ('echo MCAP > "$out"\n' if export_ok else "exit 1\n"),
    )
    env = {
        **os.environ,
        **TOOL_PINS,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "BUCKET": "gpu-bucket",
        "PAI_DESKTOP_DIR": str(DESKTOP),
        "PAI_LIB": str(DESKTOP / "lib"),
        "PAI_REPO": str(ROOT),
    }
    r = subprocess.run(["bash", str(BIN / "pai-mcap"), ref], env=env, capture_output=True, text=True, timeout=60)
    calls = log.read_text() if log.exists() else ""
    home, frames = tmp_path / "pai-mcap", tmp_path / "pai-mcap/frames/pai-clip-seq1"
    assert ".mcap" not in "".join(c for c in calls.splitlines() if c.startswith("aws "))  # no upload
    if "other-bucket" in ref:
        assert r.returncode != 0 and "s3 sync" not in calls and "export" not in calls
        return
    (export,) = [c for c in calls.splitlines() if c.startswith("export ")]
    assert export == (
        f"export -I {DESKTOP}/lib/mcap_export.py --frames {frames}/frames.json "
        f"--info {frames}/info.json --out {home}/pai-clip-seq1.mcap"
    )
    assert not (tmp_path / "pai-fiftyone").exists()
    if export_ok:
        assert r.returncode == 0, r.stderr
        assert (home / "pai-clip-seq1.mcap").read_text() == "MCAP\n" and not frames.exists()
        assert f"{home}/pai-clip-seq1.mcap" in r.stdout.splitlines()
    else:
        assert r.returncode != 0 and "the frames stay" in r.stderr
        assert (frames / "frames.json").exists() and not list(home.glob("*.mcap"))


@pytest.mark.parametrize(
    "members, ok",
    [
        ({"a/b": 4, "c": 4}, True),
        ({"a": 1, "b": 1, "c": 1}, False),  # MAX_MEMBERS
        ({"a": 9}, False),  # MAX_MEMBER_BYTES
        ({"a": 6, "b": 6}, False),  # MAX_TOTAL_BYTES
    ],
)
def test_pai_usdz_extract_refuses_an_archive_over_its_limits(tmp_path, monkeypatch, members, ok):
    """A runner role writes the USDZ, so a zip bomb is refused before a byte is written."""
    tool = load_module("usdz_tool", DESKTOP / "lib/usdz_tool.py")
    for name, cap in (("MAX_MEMBERS", 2), ("MAX_MEMBER_BYTES", 8), ("MAX_TOTAL_BYTES", 10)):
        monkeypatch.setattr(tool, name, cap)
    usdz, dest = tmp_path / "s.usdz", tmp_path / "out"
    with zipfile.ZipFile(usdz, "w") as z:
        for name, size in members.items():
            z.writestr(name, b"x" * size)
    if ok:
        tool.cmd_extract(str(usdz), str(dest))
        assert {p.relative_to(dest).as_posix(): p.stat().st_size for p in dest.rglob("*") if p.is_file()} == members
    else:
        with pytest.raises(SystemExit, match="refusing"):
            tool.cmd_extract(str(usdz), str(dest))
        assert not dest.exists()


# --- usage analytics off ---------------------------------------------------------------
def test_desktop_sessions_send_no_fiftyone_usage_data(tmp_path):
    """FiftyOne's CVAT backend points at the desktop CVAT, not app.cvat.ai. A launch from an image runs the setup
    again: the lines are replaced, not repeated."""
    text = (ROOT / "scripts/desktop_setup.sh").read_text()
    end_line = "echo FIFTYONE_DO_NOT_TRACK=true >> /etc/environment\n"
    start = text.index("cat > /etc/profile.d/pai.sh <<EOF\n")
    block = text[start : text.index(end_line, start) + len(end_line)]
    profile, environment = tmp_path / "pai.sh", tmp_path / "environment"
    environment.write_text('PATH="/usr/local/sbin:/usr/bin"\nFIFTYONE_DO_NOT_TRACK=false\n')
    block = block.replace("/etc/profile.d/pai.sh", str(profile)).replace("/etc/environment", str(environment))
    env = {**os.environ, "AWS_DEFAULT_REGION": "us-east-2", "BUCKET": "bkt", "REPO": "/r", "IDLE_MINUTES": "30"}
    for _ in range(2):
        r = subprocess.run(
            ["bash", bash_script("set -uo pipefail\n" + block)], env=env, capture_output=True, text=True, timeout=30
        )
        assert r.returncode == 0, r.stderr
    r = subprocess.run(
        [
            "env",
            "-i",
            "HOME=/h",
            "bash",
            "-c",
            '. "$1"; printf "%s %s" "$FIFTYONE_DO_NOT_TRACK" "$FIFTYONE_CVAT_URL"',
            "_",
            str(profile),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.stdout == "true http://localhost:8080", r.stdout + r.stderr
    assert environment.read_text().splitlines() == [
        'PATH="/usr/local/sbin:/usr/bin"',
        "FIFTYONE_CVAT_URL=http://localhost:8080",
        "FIFTYONE_DO_NOT_TRACK=true",
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["environment", "pai.sh"]


@pytest.mark.parametrize("installed", [True, False], ids=["installed", "fresh"])
def test_pai_install_rerun_turns_off_its_usage_analytics(tmp_path, installed):
    """rerun's only opt-out is per user, so pai-install sets it on every call and fails when it cannot."""
    stubs, venv, log = tmp_path / "bin", tmp_path / "venvs/rerun", tmp_path / "rerun.log"
    stubs.mkdir()
    rerun = write_exe(tmp_path, "rerun-stub", f'echo "$*" >> "{log}"\n', plain=True)  # copied
    # `-m pip install` puts the rerun CLI next to it
    python = write_exe(
        tmp_path,
        "python-stub",
        f"""\
        [ "$1 $2 $3" = "-m pip install" ] && cp "{rerun}" "$(dirname "$0")/rerun"
        exit 0
        """,
        plain=True,
    )
    write_exe(stubs, "uv", f'd="${{@: -1}}"; mkdir -p "$d/bin" && cp "{python}" "$d/bin/python"\n')
    if installed:
        (venv / "bin").mkdir(parents=True)
        shutil.copy(python, venv / "bin/python")
        shutil.copy(rerun, venv / "bin/rerun")
    env = {**os.environ, **TOOL_PINS, "PATH": f"{stubs}:{os.environ['PATH']}", "HOME": str(tmp_path)}
    r = subprocess.run(["bash", str(BIN / "pai-install"), "rerun"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert log.read_text().splitlines() == ["analytics disable"]
    write_exe(venv / "bin", "rerun", "exit 1\n")
    r = subprocess.run(["bash", str(BIN / "pai-install"), "rerun"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode != 0, r.stdout + r.stderr


def test_pai_install_makes_a_missing_venv_on_python_312_and_keeps_one_that_starts(tmp_path):
    """The repository's own environments run Python 3.12 or newer."""
    stubs, venv, log = tmp_path / "bin", tmp_path / "venvs/usd", tmp_path / "uv.log"
    stubs.mkdir()
    new = write_exe(tmp_path, "python-new", "exit 0\n", plain=True)  # copied
    write_exe(stubs, "uv", f'echo "$*" >> "{log}"; d="${{@: -1}}"; mkdir -p "$d/bin" && cp "{new}" "$d/bin/python"\n')
    env = {**os.environ, **TOOL_PINS, "PATH": f"{stubs}:{os.environ['PATH']}", "HOME": str(tmp_path)}
    r = subprocess.run(["bash", str(BIN / "pai-install"), "usd"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert log.read_text().split() == ["venv", "-q", "--clear", "--seed", "--python", "3.12", str(venv)]
    log.unlink()
    r = subprocess.run(["bash", str(BIN / "pai-install"), "usd"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and not log.exists(), r.stdout + r.stderr
    write_exe(venv / "bin", "python", "exit 1\n", plain=True)  # a Python that does not start
    r = subprocess.run(["bash", str(BIN / "pai-install"), "usd"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert log.read_text().split() == ["venv", "-q", "--clear", "--seed", "--python", "3.12", str(venv)]


def test_pai_install_ncore_installs_the_pinned_wheel_when_the_venv_holds_another_version(tmp_path):
    """pai desktop refresh can bring a new NCore pin to a desktop that keeps its venvs."""
    stubs, venv, installed, pip_log = tmp_path / "bin", tmp_path / "venvs/ncore", tmp_path / "version", tmp_path / "pip"
    for d in (stubs, venv / "bin", tmp_path / "src/ncore/.git"):
        d.mkdir(parents=True)
    write_exe(
        venv / "bin",
        "python",
        f"""
        case "$*" in
          *importlib.metadata*) cat "{installed}" ;;
          "-m pip"*) echo "$*" >> "{pip_log}" ;;
        esac
        """,
        plain=True,
    )
    write_exe(stubs, "git", "echo pinned-commit\n")  # the checkout of ncore_vis is at NCORE_COMMIT
    env = {**os.environ, **TOOL_PINS, "PATH": f"{stubs}:{os.environ['PATH']}", "HOME": str(tmp_path)}
    env |= {"NCORE_VERSION": "2.0.0", "NCORE_COMMIT": "pinned-commit"}
    installed.write_text("1.0.0\n")
    r = subprocess.run(["bash", str(BIN / "pai-install"), "ncore"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "nvidia-ncore==2.0.0" in pip_log.read_text().split()
    pip_log.unlink()
    installed.write_text("2.0.0\n")
    r = subprocess.run(["bash", str(BIN / "pai-install"), "ncore"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and not pip_log.exists(), r.stdout + r.stderr


def test_pai_install_finds_isaac_sim_in_its_venv_only(tmp_path):
    """A Python in ~/isaacsim is not used (nurec-view runs `pai-install --python isaacsim`)."""
    (tmp_path / "isaacsim/bin").mkdir(parents=True)
    write_exe(tmp_path / "isaacsim/bin", "python", "exit 0\n", plain=True)
    env = {**os.environ, **TOOL_PINS, "HOME": str(tmp_path)}
    for tool in ("isaacsim", "usd"):
        r = subprocess.run(
            ["bash", str(BIN / "pai-install"), "--python", tool], env=env, capture_output=True, text=True, timeout=60
        )
        assert (r.returncode, r.stdout.strip()) == (0, f"{tmp_path}/venvs/{tool}/bin/python"), r.stdout + r.stderr


# --- desktop CDS: compose_guard.py, compose_stack.sh, pai-cds (docs/design/desktop-search-and-labels.md D1-D5) ---
# /opt/desktop/compose_pins.json, rendered from pins/compose.json
COMPOSE_PINS = Path(tempfile.mkdtemp(prefix="pai-compose-pins-")) / "compose_pins.json"
COMPOSE_PINS.write_text(stack_pins.GENERATED["desktop/compose_pins.json"]())
atexit.register(shutil.rmtree, COMPOSE_PINS.parent, True)
GUARD = DESKTOP / "lib/compose_guard.py"
_DIGEST = "sha256:" + "ab" * 32


def _bind(src, dst, ro=False):
    return {"type": "bind", "source": str(src), "target": dst, "read_only": ro, "bind": {}}


def _cds_stack(tmp_path):
    """`docker compose config --format json` of CDS at the pin. validate-env has no networks: key upstream, so Compose
    puts it on its default network."""
    home = tmp_path / "home"
    co, data, model = home / "src/cosmos-dataset-search", home / "pai-cds/data", home / ".cache/cosmos-embed1"
    rules = tmp_path / "opt/desktop/pai-cds-rules.yml"
    for d in (
        co / "src/visual_search",
        co / "src/haystack",
        co / "models",
        co / "deploy/standalone/localstack/init",
        data,
        model,
        home / ".aws",
        home / ".docker",
        rules.parent,
    ):
        d.mkdir(parents=True, exist_ok=True)
    rules.write_text("http: {}\n")

    def vol(name, dst):
        return {"type": "volume", "source": name, "target": dst, "volume": {}}

    def port(target, published=None, **kw):
        return {
            "mode": "ingress",
            "target": target,
            "protocol": "tcp",
            **({"published": str(published)} if published else {}),
            **kw,
        }

    net, dep = {"cvds": None}, {"condition": "service_completed_successfully", "required": True}
    config = {
        "name": "pai-cds",
        "networks": {"cvds": {"name": "pai-cds_cvds", "driver": "bridge"}, "default": {"name": "pai-cds_default"}},
        "volumes": {v: {"name": f"pai-cds_{v}"} for v in ("etcd_data", "milvus_data", "ce1-oss-hf-cache")},
        "services": {
            "validate-env": {
                "image": "bash",
                "pull_policy": "always",
                "networks": {"default": None},
                "volumes": [
                    _bind(home / ".docker", "/root/.docker", True),
                    vol("ce1-oss-hf-cache", "/validation/huggingface"),
                ],
            },
            "etcd": {"image": "quay.io/coreos/etcd:v3.5.5", "networks": net, "volumes": [vol("etcd_data", "/etcd")]},
            "milvus": {
                "image": "milvusdb/milvus:v2.4.4-gpu",
                "runtime": "nvidia",
                "security_opt": ["seccomp:unconfined"],
                "networks": net,
                "ports": [port(19530, 19530), port(9091, 9091)],
                "volumes": [
                    vol("milvus_data", "/var/lib/milvus"),
                    _bind(co / "deploy/standalone/milvus_localstack.yaml", "/milvus/configs/milvus.yaml", True),
                ],
                "depends_on": {"etcd": {"condition": "service_started", "required": True}, "validate-env": dep},
            },
            "cosmos-embed-cache-init": {
                "image": "cvds-cosmos-embed-oss-pytorch:local",
                "network_mode": "none",
                "user": "root",
                "cap_drop": ["ALL"],
                "cap_add": ["DAC_READ_SEARCH", "CHOWN"],
                "security_opt": ["no-new-privileges:true"],
                "read_only": True,
                "volumes": [vol("ce1-oss-hf-cache", "/cache")],
            },
            "cosmos-embed": {
                "image": "cvds-cosmos-embed-oss-pytorch:local",
                "build": {"context": str(co)},
                "networks": net,
                "ports": [port(8000, 9000)],
                "volumes": [_bind(model, "/models", True), vol("ce1-oss-hf-cache", "/cache")],
            },
            "visual-search": {
                "image": "visual-search:local",
                "build": {"context": str(co)},
                "networks": net,
                "ports": [port(8888)],  # no host port: Docker picks one, on every interface
                "volumes": [
                    _bind(co / "src/visual_search", "/app/src/visual_search"),
                    _bind(co / "src/haystack", "/app/src/haystack"),
                    _bind(co / "models", "/app/models"),
                ],
                "depends_on": {"validate-env": dep},
            },
            "localstack": {
                "image": "localstack/localstack:4.7",
                "networks": net,
                "ports": [port(4566, 4566, host_ip=UNSPECIFIED)],
                # upstream's LocalStack keys: "test", which opens nothing outside the emulator
                "environment": dict.fromkeys(("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"), "test"),
                "volumes": [
                    _bind(data, "/data", True),
                    _bind(
                        co / "deploy/standalone/localstack/init/create-bucket.sh",
                        "/etc/localstack/init/ready.d/create-bucket.sh",
                        True,
                    ),
                ],
            },
        },
    }
    pins = json.loads(COMPOSE_PINS.read_text())
    cds = pins["cds"]
    cds["images"] = dict.fromkeys(cds["images"], _DIGEST)
    cds["ngc_base"] = dict.fromkeys(cds["ngc_base"], _DIGEST)
    inspect = [{"RepoTags": [t], "RepoDigests": [], "Config": {"Volumes": None}} for t in cds["local_images"]]
    inspect += [
        {
            "RepoTags": [t],
            "RepoDigests": [f"{t.rsplit(':', 1)[0]}@{_DIGEST}"],
            "Config": {"Volumes": {"/var/lib/localstack": {}} if "localstack" in t else None},
        }
        for t in cds["images"]
    ]
    var = {"CHECKOUT": co, "DATA_DIR": data, "CE1_MODEL_DIR": model, "RULES": rules}
    return config, inspect, pins, var, home


def _guard(tmp_path, cmd, pins, config=None, inspect=None, var=None):
    pf = tmp_path / "pins.json"
    pf.write_text(json.dumps(pins))
    args = ["-I", str(GUARD), cmd, "--stack", "cds", "--pins", str(pf)]
    if cmd == "render":
        (tmp_path / "upstream.json").write_text(json.dumps(config))
        (tmp_path / "images.json").write_text(json.dumps(inspect))
        args += ["--config", str(tmp_path / "upstream.json"), "--images", str(tmp_path / "images.json")]
        args += [a for k, v in var.items() for a in ("--var", f"{k}={v}")]
    return run_python(*args, capture_output=True, text=True, timeout=60)


def test_desktop_cds_pins_match_the_cds_pin_and_pai_cds():
    cds = json.loads(COMPOSE_PINS.read_text())["cds"]
    pin = next(r for r in stack_pins.records() if r.name == "CDS_COMMIT")
    assert (cds["commit"], cds["repo"]) == (pin.value, pin.meta["repo"])
    assert cds["probe_image"] in cds["local_images"]  # the IMDS probe pulls nothing
    port = int(re.search(r"^CDS_PORT=([0-9]+)", (BIN / "pai-cds").read_text(), re.M).group(1))
    assert port in cds["publish"]["pai-proxy"].values()


def test_desktop_compose_pins_record_every_image_digest():
    """With every digest recorded, `images` refuses nothing. The CDS proxy runs CVAT's traefik digest."""
    pins = json.loads(COMPOSE_PINS.read_text())
    for stack, ngc in (("cds", 1), ("cvat", 0)):
        r = run_python(
            "-I", GUARD, "images", "--stack", stack, "--pins", COMPOSE_PINS, capture_output=True, text=True, timeout=60
        )
        assert r.returncode == 0, r.stderr
        lines = r.stdout.splitlines()
        assert len(lines) == len(pins[stack]["images"]) + ngc and sum(x.startswith("ngc ") for x in lines) == ngc
    assert pins["cds"]["images"]["traefik:v3.6"] == pins["cvat"]["images"]["traefik:v3.6"]


def test_compose_guard_publishes_only_the_proxy_on_loopback(tmp_path):
    """D1: the network gets the bridge name that the IMDS drop matches."""
    config, inspect, pins, var, _home = _cds_stack(tmp_path)
    r = _guard(tmp_path, "render", pins, config, inspect, var)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    svcs = out["services"]
    assert {(n, p["host_ip"], p["published"], p["target"]) for n, s in svcs.items() for p in s.get("ports", [])} == {
        ("pai-proxy", "127.0.0.1", "8890", 8890),
        ("pai-proxy", "127.0.0.1", "4566", 4566),
    }
    assert "validate-env" not in svcs and "validate-env" not in json.dumps([s.get("depends_on") for s in svcs.values()])
    assert {s["restart"] for s in svcs.values()} == {"no"}
    for n in ("cosmos-embed", "visual-search", "cosmos-embed-cache-init"):
        assert "build" not in svcs[n] and svcs[n]["pull_policy"] == "never", n
    assert {n for n, s in svcs.items() if s["image"].endswith("@" + _DIGEST)} == {
        "etcd",
        "milvus",
        "localstack",
        "pai-proxy",
    }
    assert {"type": "volume", "source": "localstack_data", "target": "/var/lib/localstack"} in svcs["localstack"][
        "volumes"
    ]
    assert set(out["networks"]) == {"cvds"}
    assert out["networks"]["cvds"]["driver_opts"]["com.docker.network.bridge.name"] == "pai-cds0"
    assert set(out["volumes"]) == {"etcd_data", "milvus_data", "ce1-oss-hf-cache", "localstack_data"}
    r = _guard(tmp_path, "images", pins)
    assert r.returncode == 0 and len(r.stdout.split("\n")) == 6 and r.stdout.count("pull ") == 4, r.stdout + r.stderr
    pins["cds"]["ngc_base"] = dict.fromkeys(pins["cds"]["ngc_base"])
    r = _guard(tmp_path, "images", pins)
    assert r.returncode == 1 and not r.stdout


@pytest.mark.parametrize("value", [None, f"nvcr.io/nvidia/base/ubuntu@{_DIGEST}", _DIGEST.upper(), "sha256:ab"])
def test_compose_guard_takes_a_pin_only_as_a_bare_digest(tmp_path, value):
    """`{{index .RepoDigests 0}}` prints '<repo>@sha256:…', which is refused like a missing pin."""
    _config, _inspect, pins, _var, _home = _cds_stack(tmp_path)
    ref = next(iter(pins["cds"]["ngc_base"]))
    pins["cds"]["ngc_base"][ref] = value
    r = _guard(tmp_path, "images", pins)
    assert r.returncode == 1 and not r.stdout
    assert (
        f"{ref}: compose_pins.json has {json.dumps(value)}, not the tag's index digest as a bare sha256:<64 hex>"
        in r.stderr
        and "docker buildx imagetools inspect" in r.stderr
    ), r.stderr


FAKE_AWS_SECRET = "k" * 40  # a secret key's length; the guard refuses any value but LocalStack's "test"
_GUARD_REFUSES = {
    "host network": lambda c, i, p, h: c["services"]["visual-search"].update(network_mode="host"),
    "host pid": lambda c, i, p, h: c["services"]["localstack"].update(pid="host"),
    "privileged": lambda c, i, p, h: c["services"]["milvus"].update(privileged=True),
    "volumes_from": lambda c, i, p, h: c["services"]["visual-search"].update(volumes_from=["container:other"]),
    "unlisted cap_add": lambda c, i, p, h: c["services"]["cosmos-embed-cache-init"]["cap_add"].append("SYS_ADMIN"),
    "docker.sock": lambda c, i, p, h: c["services"]["visual-search"]["volumes"].append(
        _bind("/var/run/docker.sock", "/var/run/docker.sock")
    ),
    "/run": lambda c, i, p, h: c["services"]["milvus"]["volumes"].append(_bind("/run", "/host-run", True)),
    "~/.aws": lambda c, i, p, h: c["services"]["visual-search"]["volumes"].append(
        _bind(h / ".aws", "/root/.aws", True)
    ),
    "second network": lambda c, i, p, h: c["networks"].update(other={"name": "pai-cds_other"}),
    "a kept service on the dropped one's network": lambda c, i, p, h: c["services"]["visual-search"]["networks"].update(
        default=None
    ),
    "image VOLUME without a mount": lambda c, i, p, h: next(m for m in i if "etcd" in m["RepoTags"][0])[
        "Config"
    ].update(Volumes={"/var/lib/etcd": {}}),
    "anonymous volume": lambda c, i, p, h: c["services"]["etcd"]["volumes"].append({"type": "volume", "target": "/x"}),
    "AWS key": lambda c, i, p, h: c["services"]["visual-search"].update(
        environment={"AWS_SECRET_ACCESS_KEY": FAKE_AWS_SECRET}
    ),
    "no digest": lambda c, i, p, h: p["cds"]["images"].update({"traefik:v3.6": None}),
    "upstream build": lambda c, i, p, h: c["services"]["etcd"].update(build={"context": "."}),
    "bind through a named volume": lambda c, i, p, h: (
        c["services"]["etcd"]["volumes"].append({"type": "volume", "source": "hostroot", "target": "/x"}),
        c.setdefault("volumes", {}).update(hostroot={"driver_opts": {"type": "none", "o": "bind", "device": "/"}}),
    ),
}


@pytest.mark.parametrize("case", sorted(_GUARD_REFUSES))
def test_compose_guard_refuses_what_would_reach_the_host_or_the_role(tmp_path, case):
    """D1: nothing is written."""
    config, inspect, pins, var, home = _cds_stack(tmp_path)
    _GUARD_REFUSES[case](config, inspect, pins, home)
    r = _guard(tmp_path, "render", pins, config, inspect, var)
    assert r.returncode == 1 and r.stdout == "", r.stdout + r.stderr


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "iptables fails",
        "probe reaches IMDS",
        "probe cannot run",
        "docker publishes 0.0.0.0",
        "listener on every interface",
    ],
)
def test_compose_stack_starts_nothing_before_the_imds_drop_and_stops_on_a_wide_bind(tmp_path, case):
    """D1 / D2: the DOCKER-USER drop goes in before anything is created, the IMDS probe before anything starts."""
    stubs, log = tmp_path / "bin", tmp_path / "calls.log"
    stubs.mkdir()
    env = {
        **os.environ,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        **{
            "iptables fails": {"FAKE_IPTABLES_FAIL": "1"},
            "probe reaches IMDS": {"FAKE_PROBE_RC": "3"},
            "probe cannot run": {"FAKE_PROBE_RC": "125"},
            "docker publishes 0.0.0.0": {"FAKE_PORTS": "0.0.0.0:8890->8890/tcp"},
            "listener on every interface": {"FAKE_SS_ADDR": "*"},
        }.get(case, {}),
    }
    write_exe(stubs, "sudo", 'exec "$@"\n')
    write_exe(
        stubs,
        "iptables",
        f"""\
        echo "iptables $*" >> "{log}"
        [ "$1" = -C ] && exit 1
        [ -z "${{FAKE_IPTABLES_FAIL:-}}" ]
        """,
    )
    write_exe(
        stubs,
        "docker",
        f"""\
        echo "docker $*" >> "{log}"
        case "$1 $2" in
          "network ls") echo net1 ;;
          "run --rm") exit "${{FAKE_PROBE_RC:-0}}" ;;
          "ps --filter") echo "${{FAKE_PORTS:-127.0.0.1:8890->8890/tcp, 127.0.0.1:4566->4566/tcp}}" ;;
        esac
        exit 0
        """,
    )
    write_exe(stubs, "ss", 'p="${@: -1}"; echo "LISTEN 0 4096 ${FAKE_SS_ADDR:-127.0.0.1}:${p##*:} 0.0.0.0:*"\n')
    r = subprocess.run(
        [
            "bash",
            "-c",
            '. "$1"; compose_stack_up pai-cds /h/pai-cds/compose.json python-base:latest',
            "_",
            str(DESKTOP / "lib/compose_stack.sh"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    calls = log.read_text().splitlines()
    idx = {
        k: next((n for n, c in enumerate(calls) if k in c), None)
        for k in ("iptables -I DOCKER-USER -i pai-cds0", "up --no-start", "docker run --rm", "up -d", " down")
    }
    if case == "ok":
        assert r.returncode == 0, r.stdout + r.stderr
        assert idx["iptables -I DOCKER-USER -i pai-cds0"] < idx["up --no-start"] < idx["docker run --rm"] < idx["up -d"]
        assert idx[" down"] is None
    elif case == "iptables fails":
        assert r.returncode != 0 and not [c for c in calls if c.startswith("docker")]
    elif case.startswith("probe"):
        assert r.returncode != 0 and idx["up -d"] is None and idx[" down"] is not None
    else:
        assert r.returncode != 0 and idx["up -d"] is not None and idx[" down"] > idx["up -d"]


def test_compose_stack_keeps_the_logs_of_the_failed_services_before_the_down(tmp_path):
    """The logs are kept also when docker compose logs fails. The terminal gets only the path of the log file."""
    stubs, calls, home = tmp_path / "bin", tmp_path / "calls.log", tmp_path / "pai-cds"
    stubs.mkdir()
    (home / "logs").mkdir(parents=True)
    write_exe(
        stubs,
        "docker",
        f"""\
        echo "docker $*" >> "{calls}"
        case "$*" in
          *" ps -a --format "*) printf '%s\\n' "cosmos-embed running unhealthy" "milvus running healthy" "etcd exited" ;;
          *" logs "*) echo "the log of ${{@: -1}}"; exit 1 ;;
        esac
        exit 0
        """,
    )
    r = subprocess.run(
        [
            "bash",
            "-c",
            '. "$1"; compose_stack_fail pai-cds "$2" "docker compose up failed"',
            "_",
            str(DESKTOP / "lib/compose_stack.sh"),
            str(home / "compose.json"),
        ],
        env={**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    kept = home / "logs/up-failed.log"
    assert r.returncode == 1 and kept.exists(), r.stderr
    assert "the log of cosmos-embed" in kept.read_text() and "the log of etcd" in kept.read_text()
    assert "the log of milvus" not in kept.read_text()
    lines = calls.read_text().splitlines()
    down = lines.index(f"docker compose -p pai-cds -f {home}/compose.json down")
    assert max(n for n, c in enumerate(lines) if " logs " in c) < down
    assert "the log of" not in r.stdout + r.stderr and str(kept) in r.stderr


@pytest.mark.parametrize("cap,goes_on", [("12.0", False), ("8.9", True), ("", True)])
def test_pai_cds_up_refuses_a_gpu_newer_than_the_cds_torch_build(tmp_path, cap, goes_on):
    """When nvidia-smi gives nothing, it goes on."""
    stubs, calls = tmp_path / "bin", tmp_path / "calls.log"
    stubs.mkdir()
    for d in ("pai-cds/data", ".cache/cosmos-embed1"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / ".cache/cosmos-embed1/model.safetensors").write_text("")
    (tmp_path / "pai-cds/compose.json").write_text("{}")
    gpu = f"{cap}, NVIDIA RTX PRO 6000 Blackwell Server Edition" if cap else ""
    write_exe(stubs, "nvidia-smi", f'[ -n "{gpu}" ] && echo "{gpu}"; true\n')
    write_exe(stubs, "sudo", 'exec "$@"\n')
    write_exe(stubs, "ss", "true\n")
    for name in ("docker", "iptables"):  # iptables -C and docker compose fail: the stack stops at up --no-start
        write_exe(stubs, name, f'echo "{name} $*" >> "{calls}"; [ "$1" != -C ] && [ "$1" != compose ]\n')
    env = {
        **os.environ,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "PAI_DESKTOP_DIR": str(DESKTOP),
        "PAI_LIB": str(DESKTOP / "lib"),
        "PAI_COMPOSE_PINS": str(COMPOSE_PINS),
    }
    r = subprocess.run(["bash", str(BIN / "pai-cds"), "up"], env=env, capture_output=True, text=True, timeout=60)
    log = calls.read_text() if calls.exists() else ""
    assert r.returncode == 1 and ("up --no-start" in log) == goes_on, log + r.stderr
    assert ("--types g6e.4xlarge" in r.stderr) != goes_on, r.stderr
    if not goes_on:
        assert not log and "Blackwell Server Edition (compute capability 12.0)" in r.stderr


@pytest.mark.parametrize(
    "prefix,ok",
    [
        ("clips/drive-1/", True),
        ("clips/drive-1/cam_front/", True),
        ("clips/../.ssh/", False),
        ("clips/a/../../b/", False),
        ("clips/./a/", False),
        ("clips/drive-1", False),
        ("runs/transfer/x/", False),
        ("/clips/a/", False),
        ("clips/a b/", False),
    ],
)
def test_pai_cds_sync_takes_only_a_clips_prefix(tmp_path, prefix, ok):
    """D5: PREFIX becomes an S3 key and a path under ~/pai-cds/data, so only clips/<…>/ without . or .. goes on."""
    stubs, log = tmp_path / "bin", tmp_path / "calls.log"
    stubs.mkdir()
    for name in ("aws", "docker"):
        write_exe(stubs, name, f'echo "{name} $*" >> "{log}"\n[ "$1 $2" = "ps -q" ] && echo c1\nexit 0\n')
    write_exe(stubs, "flock", "exit 0\n")
    cli = tmp_path / "src/cosmos-dataset-search/.venv/bin"
    cli.mkdir(parents=True)
    write_exe(cli, "cds", "exit 0\n")
    (tmp_path / "pai-cds").mkdir()
    (tmp_path / "pai-cds/compose.json").write_text("{}")
    env = {
        **os.environ,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "BUCKET": "gpu-bucket",
        "PAI_DESKTOP_DIR": str(DESKTOP),
        "PAI_LIB": str(DESKTOP / "lib"),
    }
    r = subprocess.run(
        ["bash", str(BIN / "pai-cds"), "sync", f"PREFIX={prefix}", "COLLECTION=c1"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode != 0  # the stub bucket holds no .mp4
    listed = log.exists() and f"aws s3 ls --recursive s3://gpu-bucket/{prefix}" in log.read_text()
    assert listed == ok, (log.read_text() if log.exists() else "") + r.stderr
    assert ok or not log.exists()


# --- desktop CVAT: the CVAT policy of compose_guard.py, pai-cvat-rules.yml, pai-cvat (design D9, D10) ---------------
def _cvat_stack(tmp_path):
    """As _cds_stack, for CVAT's docker-compose.yml at the pin."""
    home = tmp_path / "home"
    src, secrets = home / "src/cvat", home / "pai-cvat/secrets"
    rules = tmp_path / "opt/desktop/pai-cvat-rules.yml"
    for d in (src / "components/analytics", secrets, rules.parent):
        d.mkdir(parents=True, exist_ok=True)
    shutil.copy(DESKTOP / "pai-cvat-rules.yml", rules)
    net = {"cvat": None}
    cvat = stack_pins.value("CVAT_VERSION")  # upstream's default tag of its CVAT images
    backend_env = {
        "CVAT_POSTGRES_HOST": "cvat_db",
        "CVAT_REDIS_INMEM_HOST": "cvat_redis_inmem",
        "DJANGO_LOG_SERVER_HOST": "vector",
        "DJANGO_LOG_SERVER_PORT": "80",
    }
    deps = {
        n: {"condition": "service_started", "required": True}
        for n in ("cvat_db", "cvat_redis_inmem", "cvat_opa", "cvat_clickhouse", "cvat_vector")
    }

    def svc(image, **kw):
        return {"image": image, "restart": "always", "networks": net, **kw}

    def vol(name, dst):
        return {"type": "volume", "source": name, "target": dst, "volume": {}}

    services = {
        "traefik": svc(
            "traefik:v3.6",
            ports=[{"mode": "ingress", "target": t, "published": str(t), "protocol": "tcp"} for t in (8080, 8090)],
            environment={
                "TRAEFIK_ENTRYPOINTS_web_ADDRESS": ":8080",
                "TRAEFIK_PROVIDERS_DOCKER_EXPOSEDBYDEFAULT": "false",
                "TRAEFIK_PROVIDERS_DOCKER_NETWORK": "cvat",
                "TRAEFIK_PROVIDERS_FILE_DIRECTORY": "/etc/traefik/rules",
            },
            volumes=[
                _bind("/var/run/docker.sock", "/var/run/docker.sock", True),
                _bind(src / "components/analytics/grafana_conf.yml", "/etc/traefik/rules/grafana_conf.yml", True),
            ],
        ),
        "cvat_server": svc(
            f"cvat/server:{cvat}",
            depends_on=deps,
            volumes=[vol("cvat_data", "/opt/cvat/data")],
            environment={**backend_env, "CVAT_ANALYTICS": "1"},
            labels={"traefik.enable": "true", "traefik.http.routers.cvat.entrypoints": "web"},
        ),
        "cvat_worker_import": svc(f"cvat/server:{cvat}", depends_on=deps, environment=dict(backend_env)),
        "cvat_ui": svc(f"cvat/ui:{cvat}", depends_on={"cvat_server": deps["cvat_db"]}),
        "cvat_db": svc(
            "postgres:15-alpine",
            volumes=[vol("cvat_db", "/var/lib/postgresql/data")],
            environment={"POSTGRES_USER": "root", "POSTGRES_DB": "cvat", "POSTGRES_HOST_AUTH_METHOD": "trust"},
        ),
        "cvat_redis_inmem": svc("redis:7.2.11-alpine", volumes=[vol("cvat_inmem_db", "/data")]),
        "cvat_redis_ondisk": svc("apache/kvrocks:2.15.0", volumes=[vol("cvat_cache_db", "/var/lib/kvrocks")]),
        "cvat_opa": svc("openpolicyagent/opa:1.12.2"),
        "cvat_clickhouse": svc(
            "clickhouse/clickhouse-server:23.11-alpine", volumes=[vol("cvat_events_db", "/var/lib/clickhouse")]
        ),
        "cvat_vector": svc("timberio/vector:0.26.0-alpine"),
        "cvat_grafana": svc("grafana/grafana-oss:10.1.2", environment={"GF_INSTALL_PLUGINS": "x"}),
    }
    config = {
        "name": "pai-cvat",
        "networks": {"cvat": {"name": "pai-cvat_cvat"}},
        "services": services,
        "volumes": {
            v: {"name": f"pai-cvat_{v}"}
            for v in ("cvat_data", "cvat_db", "cvat_inmem_db", "cvat_cache_db", "cvat_events_db")
        },
    }
    pins = json.loads(COMPOSE_PINS.read_text())
    pins["cvat"]["images"] = dict.fromkeys(pins["cvat"]["images"], _DIGEST)
    vols = {
        "postgres": {"/var/lib/postgresql/data": {}},
        "redis": {"/data": {}},
        "apache/kvrocks": {"/var/lib/kvrocks": {}},
    }
    inspect = [
        {
            "RepoTags": [t],
            "RepoDigests": [f"{t.rsplit(':', 1)[0]}@{_DIGEST}"],
            "Config": {"Volumes": vols.get(t.rsplit(":", 1)[0])},
        }
        for t in pins["cvat"]["images"]
    ]
    return config, inspect, pins, {"RULES": rules, "SECRETS": secrets}


def _guard_cvat(tmp_path, pins, config, inspect, var):
    pf = tmp_path / "pins.json"
    pf.write_text(json.dumps(pins))
    (tmp_path / "upstream.json").write_text(json.dumps(config))
    (tmp_path / "images.json").write_text(json.dumps(inspect))
    return run_python(
        "-I",
        GUARD,
        "render",
        "--stack",
        "cvat",
        "--pins",
        pf,
        "--config",
        tmp_path / "upstream.json",
        "--images",
        tmp_path / "images.json",
        *[a for k, v in var.items() for a in ("--var", f"{k}={v}")],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_compose_guard_keeps_cvat_on_loopback_without_analytics_or_the_docker_socket(tmp_path):
    """D9: PostgreSQL's trust gives way to a password file and an env_file, so compose.json carries no password."""
    config, inspect, pins, var = _cvat_stack(tmp_path)
    r = _guard_cvat(tmp_path, pins, config, inspect, var)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    svcs = out["services"]
    assert {(n, p["host_ip"], p["published"], p["target"]) for n, s in svcs.items() for p in s.get("ports", [])} == {
        ("traefik", "127.0.0.1", "8080", 8080)
    }
    assert not {"cvat_clickhouse", "cvat_vector", "cvat_grafana"} & set(svcs)
    assert not {"cvat_clickhouse", "cvat_vector"} & {d for s in svcs.values() for d in s.get("depends_on") or {}}
    assert set(out["volumes"]) == {"cvat_data", "cvat_db", "cvat_inmem_db", "cvat_cache_db"}
    assert all(s["image"].endswith("@" + _DIGEST) for s in svcs.values()) and {s["restart"] for s in svcs.values()} == {
        "no"
    }
    assert out["networks"]["cvat"]["driver_opts"]["com.docker.network.bridge.name"] == "pai-cvat0"
    traefik = svcs["traefik"]
    assert [(v["source"], v["target"]) for v in traefik["volumes"]] == [
        (str(var["RULES"]), "/etc/traefik/rules/pai-cvat-rules.yml")
    ]
    assert not [k for k in traefik["environment"] if k.startswith("TRAEFIK_PROVIDERS_DOCKER")]
    assert "CVAT_ANALYTICS" not in traefik["environment"]  # "*" changes what upstream sets, adds nothing
    assert svcs["cvat_server"]["environment"]["CVAT_ANALYTICS"] == "0"
    assert {svcs[n]["environment"]["DJANGO_LOG_SERVER_HOST"] for n in ("cvat_server", "cvat_worker_import")} == {""}
    db = svcs["cvat_db"]
    assert "POSTGRES_HOST_AUTH_METHOD" not in db["environment"]
    assert db["environment"]["POSTGRES_PASSWORD_FILE"] == "/run/secrets/pai_cvat_db"
    assert db["secrets"] == [{"source": "pai_cvat_db", "target": "pai_cvat_db"}]
    assert out["secrets"] == {"pai_cvat_db": {"file": f"{var['SECRETS']}/db-password"}}
    assert {n for n, s in svcs.items() if s.get("env_file")} == {"cvat_server", "cvat_worker_import"}
    assert svcs["cvat_server"]["env_file"] == [f"{var['SECRETS']}/db.env"]


_CVAT_REFUSES = {
    # a renamed analytics service is not dropped, and its image has no pin: nothing starts
    "renamed analytics service": lambda c, p: c["services"].update(cvat_logs=c["services"].pop("cvat_vector")),
    "trust kept": lambda c, p: p["cvat"]["env_remove"].pop("cvat_db"),
    "docker.sock kept": lambda c, p: p["cvat"]["mounts"]["traefik"].pop("/var/run/docker.sock"),
    "second network": lambda c, p: c["networks"].update(other={"name": "pai-cvat_other"}),
    "no digest": lambda c, p: p["cvat"]["images"].update({"postgres:15-alpine": None}),
}


@pytest.mark.parametrize("case", sorted(_CVAT_REFUSES))
def test_compose_guard_refuses_a_cvat_config_that_breaks_the_desktop_rules(tmp_path, case):
    config, inspect, pins, var = _cvat_stack(tmp_path)
    _CVAT_REFUSES[case](config, pins)
    r = _guard_cvat(tmp_path, pins, config, inspect, var)
    assert r.returncode == 1 and r.stdout == "", r.stdout + r.stderr


def test_cvat_rules_route_only_localhost_and_block_registration():
    """D9: traefik builds no middleware for an empty allow list, and the request falls through to cvat."""
    import yaml

    http = yaml.safe_load((DESKTOP / "pai-cvat-rules.yml").read_text())["http"]
    routers = http["routers"]
    assert all(r["rule"].startswith("Host(`localhost`)") and r["entryPoints"] == ["web"] for r in routers.values())
    block = routers["pai-register-block"]
    assert "PathPrefix(`/api/auth/register`)" in block["rule"]
    assert block["priority"] > routers["cvat"]["priority"] > routers["cvat-ui"]["priority"]
    allow = [http["middlewares"][m]["ipAllowList"]["sourceRange"] for m in block["middlewares"]]
    assert allow == [["255.255.255.255/32"]]
    assert {s["loadBalancer"]["servers"][0]["url"] for s in http["services"].values()} == {
        "http://cvat_server:8080",
        "http://cvat_ui:8000",
    }


@pytest.mark.parametrize("case", ["ok", "public bind"])
def test_pai_cvat_up_sets_the_password_on_stdin_and_stops_on_a_public_bind(tmp_path, case):
    """D10: the password reaches SSM and CVAT on stdin, never on a command line."""
    stubs, log, run = tmp_path / "bin", tmp_path / "calls.log", tmp_path / "run"
    stubs.mkdir()
    run.mkdir()
    (run / "iid").write_text("i-0abc\n")
    env_file = tmp_path / "default-desktop"
    env_file.write_text("DESKTOP_IID=i-0abc\n")
    (tmp_path / "pai-cvat").mkdir()
    (tmp_path / "pai-cvat/compose.json").write_text(
        json.dumps({"services": {"cvat_server": {"image": f"cvat/server@{_DIGEST}"}}})
    )
    stdin_log = tmp_path / "stdin.log"
    write_exe(stubs, "sudo", 'exec "$@"\n')
    write_exe(stubs, "timeout", 'shift; exec "$@"\n')
    write_exe(stubs, "chown", f'echo "chown $*" >> "{log}"\n')
    write_exe(stubs, "iptables", f'echo "iptables $*" >> "{log}"; [ "$1" != -C ]\n')
    write_exe(stubs, "curl", "echo 200\n")
    write_exe(
        stubs,
        "ss",
        f'p="${{@: -1}}"; [ -e "{tmp_path}/up" ] && echo "LISTEN 0 4096 127.0.0.1:${{p##*:}} 0.0.0.0:*"; true\n',
    )
    write_exe(stubs, "aws", f'echo "aws $*" >> "{log}"; echo "aws-stdin $(cat)" >> "{stdin_log}"\n')
    write_exe(
        stubs,
        "docker",
        f"""\
        echo "docker $*" >> "{log}"
        case "$*" in
          "network ls"*) echo net1 ;;
          "ps --filter"*) echo "${{FAKE_PORTS:-127.0.0.1:8080->8080/tcp}}" ;;
          *" up -d "*) : > "{tmp_path}/up" ;;
          *" exec "*) echo "exec-stdin $(cat)" >> "{stdin_log}" ;;
        esac
        exit 0
        """,
    )
    env = {
        **os.environ,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "PAI_DESKTOP_DIR": str(DESKTOP),
        "PAI_LIB": str(DESKTOP / "lib"),
        "DESKTOP_RUN": str(run),
        "DESKTOP_ENV": str(env_file),
        "PAI_RETRY_S": "0",
        **({"FAKE_PORTS": "0.0.0.0:8080->8080/tcp"} if case == "public bind" else {}),
    }
    r = subprocess.run(["bash", str(BIN / "pai-cvat"), "up"], env=env, capture_output=True, text=True, timeout=60)
    calls = log.read_text()
    if case == "public bind":
        assert r.returncode != 0 and " down" in calls, r.stdout + r.stderr
        assert not (run / "cvat-password").exists() and "put-parameter" not in calls and " exec " not in calls
        return
    assert r.returncode == 0, r.stdout + r.stderr
    pw_file = run / "cvat-password"
    pw = pw_file.read_text()
    assert len(pw) >= 24 and pw_file.stat().st_mode & 0o777 == 0o400
    assert pw not in calls + r.stdout + r.stderr  # never on a command line or in the output
    assert (
        "aws ssm put-parameter --name /pai-auto/desktop/i-0abc/cvat-password --type SecureString"
        " --overwrite --value file:///dev/stdin" in calls
    )
    assert stdin_log.read_text().splitlines() == [f"aws-stdin {pw}", f"exec-stdin {pw}"]
    assert "PAI_CVAT_FRESH=1 cvat_server" in calls  # a new password also revokes the earlier launch's tokens
    assert calls.index("up -d") < calls.index(" exec ")


# --- trigger policy -----------------------------------------------------------------
def _policy(asm: cfn.Assembly, prefix: str) -> list[dict]:
    pols = [
        r
        for lid, r in asm.resources("PhysicalAiAutoDesktop", "AWS::IAM::ManagedPolicy").items()
        if lid.startswith(prefix)
    ]
    assert len(pols) <= 1
    return pols[0]["Properties"]["PolicyDocument"]["Statement"] if pols else []


def _trigger_statements(asm: cfn.Assembly) -> list[dict]:
    """DesktopTriggerPolicy + DesktopPipelinePolicy (-c orchestration) + DesktopAnnotationTriggerPolicy."""
    sts = _policy(asm, "DesktopTriggerPolicy")
    assert sts, "no DesktopTriggerPolicy"
    return sts + _policy(asm, "DesktopPipelinePolicy") + _policy(asm, "DesktopAnnotationTriggerPolicy")


def _res(st: dict) -> list[str]:
    return [cfn.render(r) for r in cfn.as_list(st["Resource"])]


def test_trigger_without_optional_stacks_has_no_states_and_three_templates():
    sts = {s["Sid"]: s for s in _trigger_statements(cfn.synth({"desktopTrigger": "true"}))}
    assert not [s for s in sts.values() if any(a.startswith("states:") for a in cfn.as_list(s["Action"]))]
    assert len(_res(sts["RunFromRunnerTemplates"])) == 3
    assert not [k for k in sts if "Curate" in k or "Autolabel" in k]


def test_trigger_reads_only_the_job_logs_that_the_cli_reads():
    """The ingest and the Batch default log groups by exact name, not the PhysicalAiAutoGpuBatch group."""
    asm = cfn.synth({"desktopTrigger": "true"})
    ingest = [
        r["Properties"].get("LogGroupName")
        for lid, r in asm.resources("PhysicalAiAutoIngest", "AWS::Logs::LogGroup").items()
        if lid.startswith("BatchJobLogs")
    ]
    assert ingest == ["/pai-auto/batch/ingest"]
    st = {s["Sid"]: s for s in _trigger_statements(asm)}["ReadBatchLogs"]
    assert sorted(_res(st)) == sorted(
        f"arn:aws:logs:*:{cfn.TEST_ACCOUNT}:log-group:{g}:*" for g in ("/aws/batch/job", *ingest)
    )


@pytest.mark.parametrize(
    "ctx, records",
    [
        ({}, None),
        ({"desktopTrigger": "true"}, ("runs", "status")),
        ({"desktopTrigger": "true", "orchestration": "true"}, ("pipelines", "runs", "status")),
    ],
)
def test_trigger_writes_only_the_run_records_of_its_starts(ctx, records):
    """pai-run allocates its run IDs, so the desktop writes their records. It uses the data lake key only by its
    alias, through S3 of the home Region."""
    pols = _policy(cfn.synth(ctx), "DesktopCatalogPolicy")
    if records is None:
        assert pols == []
        return
    sts = {s["Sid"]: s for s in pols}
    assert set(sts) == {"CatalogRecords", "CatalogStatusList", "CatalogKey"}
    assert cfn.as_list(sts["CatalogStatusList"]["Action"]) == ["s3:ListBucket"]  # only the status names
    assert sts["CatalogStatusList"]["Condition"] == {"StringLike": {"s3:prefix": ["catalog/status/*"]}}
    lake = layout.bucket_name("datalake", cfn.TEST_ACCOUNT, cfn.TEST_REGION)
    assert sorted(_res(sts["CatalogRecords"])) == [f"arn:aws:s3:::{lake}/catalog/{r}/*" for r in records]
    assert cfn.as_list(sts["CatalogRecords"]["Action"]) == ["s3:GetObject", "s3:PutObject", "s3:PutObjectTagging"]
    assert sts["CatalogKey"]["Condition"] == {
        "StringEquals": {"kms:ViaService": f"s3.{cfn.TEST_REGION}.amazonaws.com"},
        "ForAnyValue:StringEquals": {"kms:ResourceAliases": "alias/pai-auto-datalake"},
    }


FULL_TRIGGER = {**cfn.ALL_FLAGS, "desktopTrigger": "true"}


def test_trigger_covers_curate_and_autolabel_templates_only_with_their_types():
    asm = cfn.synth(FULL_TRIGGER)
    sts = {s["Sid"]: s for s in _trigger_statements(asm)}
    lts = _res(sts["RunFromRunnerTemplates"])
    assert len(lts) == 7, lts  # transfer / nurec / alpasim + curate / autolabel / annotation / autolabel-train
    shared = sorted(cfn.render(c) for c in sts["RunTemplateResources"]["Condition"]["ArnEquals"]["ec2:LaunchTemplate"])
    assert shared == sorted(lts), "volumes / ENIs: the same launch templates"
    for comp, sid in (("curate", "Curate"), ("autolabel", "Autolabel"), ("annotation", "Annotation")):
        lt = [a for a in lts if f"paiauto{comp}launchtemplateid" in a.lower()]
        assert len(lt) == 1, (comp, lts)
        types = sts[f"Run{sid}InstanceTypes"]
        # the stage table (tests/test_orchestration_backends.py checks it against bin/run-gpu.sh)
        assert types["Condition"]["StringEquals"]["ec2:InstanceType"] == S.STAGES[comp]["types"]
        assert [cfn.render(c) for c in types["Condition"]["ArnEquals"]["ec2:LaunchTemplate"]] == lt
        assert _res(types) == [f"arn:aws:ec2:{cfn.TEST_REGION}:{cfn.TEST_ACCOUNT}:instance/*"]
    # the base allowlist does not apply to the Curate / Autolabel templates (no g6 / g5 via the Transfer template)
    base = [cfn.render(c) for c in sts["RunAllowedInstanceTypes"]["Condition"]["ArnEquals"]["ec2:LaunchTemplate"]]
    assert len(base) == 3 and not [
        a for a in base if any(c in a.lower() for c in ("curate", "autolabel", "annotation"))
    ]
    assert "RunAutolabelTrainInstanceTypes" not in sts, "the training runner's types are in its own policy"
    # Curate / Autolabel run as GpuInstanceRole (two runner roles)
    assert len(_res(sts["PassRunnerRoles"])) == 2
    # AnnotationInstanceRole writes runs/annotation/ only: one more PassRole, to EC2 only
    p = sts["PassAnnotationRole"]
    assert cfn.as_list(p["Action"]) == ["iam:PassRole"]
    assert [r.lower() for r in _res(p)] == [
        "${ssmparametervaluepaiautoannotationinstancerolearn"
        + _res(p)[0].lower().split("annotationinstancerolearn", 1)[1]
    ]
    assert p["Condition"] == {"StringEquals": {"iam:PassedToService": "ec2.amazonaws.com"}}
    deps = set(asm.manifest["artifacts"]["PhysicalAiAutoDesktop"]["dependencies"])
    assert {"PhysicalAiAutoCurate", "PhysicalAiAutoAutolabel", "PhysicalAiAutoAnnotation"} <= deps


def test_trigger_states_actions_are_scoped_to_the_orchestration_machines():
    asm = cfn.synth(FULL_TRIGGER)
    names = sorted(
        r["Properties"]["StateMachineName"]
        for r in asm.resources("PhysicalAiAutoOrchestration", "AWS::StepFunctions::StateMachine").values()
    )
    assert names, "no state machines synthesized"
    states = [s for s in _trigger_statements(asm) if any(a.startswith("states:") for a in cfn.as_list(s["Action"]))]
    actions = {a for s in states for a in cfn.as_list(s["Action"])}
    assert actions == {
        "states:StartExecution",
        "states:DescribeStateMachine",
        "states:ListExecutions",
        "states:DescribeExecution",
        "states:GetExecutionHistory",
    }, actions
    for s in states:
        res = _res(s)
        kind = "stateMachine" if "states:StartExecution" in cfn.as_list(s["Action"]) else "execution"
        want = sorted(
            f"arn:aws:states:{cfn.TEST_REGION}:{cfn.TEST_ACCOUNT}:{kind}:{n}" + (":*" if kind == "execution" else "")
            for n in names
        )
        assert sorted(res) == want, (s["Sid"], res)
        assert "Condition" not in s
    # the execution runs as the state machine's own role
    pass_roles = [s for s in _trigger_statements(asm) if "iam:PassRole" in cfn.as_list(s["Action"])]
    assert all("states.amazonaws.com" not in json.dumps(s) for s in pass_roles)


def test_trigger_reads_only_the_base_stack_that_the_network_check_reads():
    assert "PhysicalAiAutoBase PreflightCheckFunctionName" in (cfn.REPO_ROOT / "bin/lib/net_check.sh").read_text()
    asm = cfn.synth(FULL_TRIGGER)
    read = [s for s in _trigger_statements(asm) if s.get("Sid") == "ReadStacks"]
    assert len(read) == 1
    assert cfn.as_list(read[0]["Action"]) == ["cloudformation:DescribeStacks"]
    assert all(":stack/PhysicalAiAutoBase/*" in json.dumps(r) for r in _res(read[0])), _res(read[0])


def _resolve(v):
    """CloudFormation intrinsics -> values as long as the deployed ones (IDs, role ARNs with CDK suffixes)."""
    if isinstance(v, list):
        return [_resolve(x) for x in v]
    if isinstance(v, dict):
        if set(v) == {"Ref"}:
            ref = v["Ref"]
            fixed = {"AWS::Partition": "aws", "AWS::Region": cfn.TEST_REGION, "AWS::AccountId": cfn.TEST_ACCOUNT}
            if ref in fixed:
                return fixed[ref]
            if "rolearn" in ref.lower():
                return (
                    f"arn:aws:iam::{cfn.TEST_ACCOUNT}:role/PhysicalAiAutoBase-AlpaSimInstanceRole0123ABCD-0123456789AB"
                )
            return "lt-0123456789abcdef0"
        if set(v) == {"Fn::ImportValue"}:
            return "sg-0123456789abcdef0"
        if set(v) == {"Fn::Join"}:
            sep, parts = v["Fn::Join"]
            return sep.join(str(_resolve(p)) for p in parts)
        return {k: _resolve(x) for k, x in v.items()}
    return v


def test_trigger_policy_fits_a_managed_policy():
    """At most 6,144 characters without whitespace. The margin leaves room for a runner (~450) or a few state
    machines (~150 each)."""
    asm = cfn.synth(FULL_TRIGGER)
    for prefix in (
        "DesktopTriggerPolicy",
        "DesktopPipelinePolicy",
        "DesktopAnnotationTriggerPolicy",
        "DesktopSearchReadPolicy",
    ):
        doc = {"Version": "2012-10-17", "Statement": _resolve(_policy(asm, prefix))}
        size = len(json.dumps(doc, separators=(",", ":")))
        assert size < 6144 - 1000, (prefix, size)


# --- `desktop image`: the image check and the cleanup (bin/desktop.sh, run with stubs) -------------------
@pytest.fixture
def image_check(tmp_path):
    """bin/desktop.sh IMAGE_CHECK against stub tools and a fake root (PAI_IMAGE_ROOT)."""
    stubs, root = tmp_path / "bin", tmp_path / "root"
    stubs.mkdir()
    for k in ("6.8.0-1030-aws", "6.8.0-1031-aws"):
        (root / "lib/modules" / k).mkdir(parents=True)
    (root / "boot").mkdir()
    (root / "boot/vmlinuz-6.8.0-1030-aws").write_text("")
    write_exe(
        stubs,
        "dpkg-query",
        'case " ${FAKE_MISSING:-} " in *" ${@: -1} "*) exit 1 ;; esac; printf "install ok installed"\n',
    )
    for b in ("dcv", "Xdcv", "code", "firefox"):
        write_exe(stubs, b, "exit 0\n")
    write_exe(stubs, "docker", "exit 0\n")
    write_exe(stubs, "nvidia-smi", "echo 580.95.05\n")
    write_exe(stubs, "uname", "echo 6.8.0-1030-aws\n")
    write_exe(stubs, "modinfo", 'for k in ${FAKE_MODS:-6.8.0-1030-aws}; do [ "$2" = "$k" ] && exit 0; done; exit 1\n')
    for b in ("bash", "grep", "head", "basename"):  # no other tool of this host: it can have a real Xdcv
        (stubs / b).symlink_to(shutil.which(b))
    env = {"PATH": str(stubs), "PAI_IMAGE_ROOT": str(root), "HOME": str(tmp_path)}
    script = bash_script(heredoc(DESKTOP_SH.read_text(), "IMAGE_CHECK", "CHECK"))

    def run(**extra):
        return subprocess.run(["bash", script], env={**env, **extra}, capture_output=True, text=True, timeout=30)

    return run, root, stubs


def test_image_check_passes_on_a_complete_desktop(image_check):
    run, _root, _stubs = image_check
    r = run()
    assert r.returncode == 0 and "image check passed (kernel 6.8.0-1030-aws, driver 580.95.05)" in r.stdout, r.stdout


def test_image_check_catches_a_pending_kernel_without_the_driver(image_check):
    run, root, _stubs = image_check
    (root / "boot/vmlinuz-6.8.0-1031-aws").write_text("")  # unattended-upgrades installed a newer kernel
    r = run()
    assert r.returncode == 1 and "FAIL: installed kernel 6.8.0-1031-aws has no nvidia module" in r.stdout, r.stdout
    assert run(FAKE_MODS="6.8.0-1030-aws 6.8.0-1031-aws").returncode == 0


@pytest.mark.parametrize(
    "missing,msg",
    [
        ("Xdcv", "Xdcv not found"),
        ("code", "code not found"),
        ("nvidia-smi", "nvidia-smi failed"),
        # without the browser client a desktop from the image cannot be reached
        ("nice-dcv-web-viewer", "package nice-dcv-web-viewer is not installed"),
        # DCV_AUTH=token needs the authenticator
        ("nice-dcv-simple-external-authenticator", "package nice-dcv-simple-external-authenticator is not installed"),
    ],
)
def test_image_check_fails_on_a_missing_tool_or_package(image_check, missing, msg):
    run, _root, stubs = image_check
    (stubs / missing).unlink(missing_ok=True)
    r = run(FAKE_MISSING=missing)  # a package: dpkg-query does not find it
    assert r.returncode == 1 and msg in r.stdout, r.stdout


# A fake docker store. The script runs under PAI_IMAGE_ROOT=<tmp>, so it removes files there only.
_FAKE_DOCKER = r"""
import fnmatch, json, os, re, sys
path = os.environ["FAKE_DOCKER_STATE"]
st = json.load(open(path))
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write("docker " + " ".join(a) + "\n")
def save(): json.dump(st, open(path, "w"))
def fmt():
    return a[a.index("--format") + 1] if "--format" in a else None
ims = st["images"]
if a[:1] == ["info"]:
    sys.exit(1 if os.environ.get("FAKE_DOCKER_DOWN") else 0)
if a[:1] == ["images"]:
    f, flt = fmt(), [x.split("=", 1)[1] for x in a if x.startswith("reference=")]
    for im in ims:
        names = [t.rsplit(":", 1)[0] for t in im["tags"]] or ["<none>"]
        if flt:
            rx = re.compile("^" + re.escape(flt[0]).replace(r"\*", "[^/]*") + "$")
            for n in [n for n in names if rx.match(n)][:1 if f is None else None]:
                print(im["id"] if f is None else f"{n} {im['id']}")
        elif "-q" in "".join(x for x in a if x.startswith("-") and not x.startswith("--")) or "-aq" in a:
            print(im["id"])
        elif f == "{{.Repository}} {{.ID}}":
            for n in names: print(n, im["id"])
        elif f == "{{.Repository}}:{{.Tag}}":
            for t in im["tags"] or ["<none>:<none>"]: print(t)
    sys.exit(0)
if a[:2] == ["image", "inspect"]:   # by ID or tag
    f = fmt() or ""
    ids = [x for x in a[2:] if x not in ("--format", f)]
    missing = False
    for i in ids:
        im = next((m for m in ims if m["id"] == i or i in m["tags"]), None)
        if im is None:
            missing = True   # like docker: "No such image", non-zero exit
            continue
        if f.startswith("{{.Id}} {{range .RootFS.Layers}}"):
            print(im["id"], "".join(l + "," for l in im["layers"]))
        elif f == "{{.Id}}":
            print(im["id"])
        elif f:
            for t in im["tags"] + im["digests"]: print(t, im["id"])
        else:
            print(json.dumps([im]))
    sys.exit(1 if missing else 0)
if a[:1] == ["ps"]:   # running containers only without -a; filters ancestor=, name=, label=<k>=<v>
    anc = [x.split("=", 1)[1] for x in a if x.startswith("ancestor=")]
    name = [x.split("=", 1)[1] for x in a if x.startswith("name=")]
    lab = [x.split("=", 1)[1].split("=", 1) for x in a if x.startswith("label=")]
    every = any(x.startswith("-") and not x.startswith("--") and "a" in x for x in a)
    for c in st["containers"]:
        if not every and not c.get("running"): continue
        if ((anc and c["image"].endswith(anc[0])) or (name and c.get("name", "").startswith(name[0]))
                or (lab and all(c.get("labels", {}).get(k) == v for k, v in lab))): print(c["id"])
    sys.exit(0)
if a[:1] == ["run"]:
    sys.exit(97)   # the cleanup must never run an image (has_dcgm uses create + cp)
if a[:1] == ["create"]:   # has_dcgm(): docker create --entrypoint /pai-no-exec <image> (nothing is started)
    img = a[-1]
    im = next((m for m in ims if m["id"] == img or img in m["tags"]), None)
    if im is None or im.get("create_fails"): sys.exit(1)
    print("tmp-" + im["id"]); sys.exit(0)
if a[:1] == ["cp"]:   # docker cp tmp-<id>:/usr/bin/dcgm-exporter -
    cid, path = a[1].split(":/", 1)
    im = next((m for m in ims if "tmp-" + m["id"] == cid), None)
    sys.exit(0 if im is not None and im.get("dcgm") and "dcgm-exporter" in path else 1)
if a[:2] == ["buildx", "ls"]:
    for b in st.get("builders", []): print(b)
    sys.exit(0)
if a[:2] == ["buildx", "rm"]:
    b = a[-1]
    st["builders"] = [x for x in st.get("builders", []) if x != b]
    st["volumes"] = [v for v in st.get("volumes", []) if not v.startswith(f"buildx_buildkit_{b}0")]
    save(); sys.exit(0)
if a[:2] == ["volume", "ls"]:
    flt = [x.split("=", 1)[1] for x in a if x.startswith("name=")]
    lab = [x.split("=", 1)[1].split("=", 1) for x in a if x.startswith("label=")]
    for v in st.get("volumes", []):
        labels = st.get("volume_labels", {}).get(v, {})
        if (not flt or v.startswith(flt[0])) and all(labels.get(k) == val for k, val in lab): print(v)
    sys.exit(0)
if a[:2] == ["volume", "rm"]:
    st["volumes"] = [v for v in st.get("volumes", []) if v not in a[2:] or v in st.get("undeletable", [])]
    save(); sys.exit(0)
if a[:1] == ["rm"]:
    st["containers"] = [c for c in st["containers"] if c["id"] not in a]; save(); sys.exit(0)
if a[:1] == ["rmi"]:
    for x in a[1:]:
        if x == "-f": continue
        if x in st.get("undeletable", []): sys.exit(1)
        if x.startswith("sha256:"):
            if any(c["image"] == x for c in st["containers"]): sys.exit(1)
            st["images"] = [m for m in ims if m["id"] != x]
        else:
            for m in ims:
                if x in m["tags"]: m["tags"].remove(x)
    save(); sys.exit(0)
if a[:2] == ["builder", "prune"] and st.get("builder_prune_fails"):
    sys.exit(1)
sys.exit(0)   # image prune / builder prune: logged only
"""


# the previous user's logins, credentials and labels (FiftyOne) must leave the image
PERSONAL_STATE = [
    "home/ubuntu/.mozilla/firefox/abc.default-release/logins.json",
    "home/ubuntu/.mozilla/firefox/abc.default-release/cookies.sqlite",
    # Firefox 147+ profiles go to ~/.config/mozilla when ~/.mozilla is missing (Firefox is unpinned)
    "home/ubuntu/.config/mozilla/firefox/xyz.default-release/key4.db",
    "home/ubuntu/.config/mozilla/firefox/xyz.default-release/cookies.sqlite",
    "root/.config/mozilla/firefox/r.default-release/logins.json",
    # the creator's identity and credential helpers, deleted files, REPL and editor history
    "home/ubuntu/.gitconfig",
    "root/.gitconfig",
    "root/.ssh/id_rsa",
    "home/ubuntu/.local/share/Trash/files/clip.mp4",
    "home/ubuntu/.local/share/Trash/info/clip.mp4.trashinfo",
    "root/.local/share/Trash/files/secret.env",
    "home/ubuntu/.ipython/profile_default/history.sqlite",
    "home/ubuntu/.jupyter/lab/workspaces/default.jupyterlab-workspace",
    "home/ubuntu/.viminfo",
    "root/.viminfo",
    "home/ubuntu/.lesshst",
    "root/.lesshst",
    "home/ubuntu/.cache/mozilla/firefox/abc.default-release/cache2/entries/x",
    "home/ubuntu/.cache/thumbnails/large/x.png",
    "home/ubuntu/.fiftyone/var/lib/mongo/collection-1.wt",
    "home/ubuntu/.cache/huggingface/stored_tokens",
    "root/.cache/huggingface/stored_tokens",
    "home/ubuntu/.aws/credentials",
    "home/ubuntu/.aws/config",
    "home/ubuntu/.aws/sso/cache/token.json",
    "home/ubuntu/.aws/cli/cache/role.json",
    "root/.aws/credentials",
    "home/ubuntu/.ssh/id_ed25519",
    "home/ubuntu/.git-credentials",
    "home/ubuntu/.config/gh/hosts.yml",
    "home/ubuntu/.netrc",
    "home/ubuntu/.gnupg/private-keys-v1.d/k.key",
    "home/ubuntu/.local/share/keyrings/login.keyring",
    # root's copies (sudo git push, sudo gh auth login)
    "root/.git-credentials",
    "root/.config/gh/hosts.yml",
    "root/.netrc",
    "home/ubuntu/.config/Code/User/globalStorage/state.vscdb",
    "home/ubuntu/.vscode-server/data/User/x.json",
    "home/ubuntu/.claude.json",
    "home/ubuntu/.claude/projects/p/transcript.jsonl",
    "home/ubuntu/.claude/history.jsonl",
    "home/ubuntu/.local/share/kiro-cli/data.sqlite3",
    "home/ubuntu/.kiro/settings/cli.json",
    "home/ubuntu/.local/share/recently-used.xbel",
    "home/ubuntu/.python_history",
    "home/ubuntu/Transfers/uploaded-from-laptop.mp4",
    "home/ubuntu/sample-physical-ai-autonomous-vehicle-toolchain/.env",
    "home/ubuntu/sample-physical-ai-autonomous-vehicle-toolchain/.env.local",
    "home/ubuntu/sample-physical-ai-autonomous-vehicle-toolchain/cdk.context.json",
    # a crash dump holds the app's memory (tokens, labels, frames)
    "var/crash/_usr_bin_python3.1000.crash",
]
# the running dcvserver's self-signed pair
DCV_TLS_PAIR = ["var/lib/dcv/.config/NICE/dcv/dcv.pem", "var/lib/dcv/.config/NICE/dcv/dcv.key"]
# The desktop CDS (pai-install cds): clip copies, the checkout, the CE1 weights and the licence acknowledgement
CDS_FILES = [
    "home/ubuntu/pai-cds/data/clips/drive-1/clip.mp4",
    "home/ubuntu/src/cosmos-dataset-search/.git/HEAD",
    "home/ubuntu/.cache/cosmos-embed1/model.safetensors",
    "home/ubuntu/.config/pai/cds-licence-accepted",
]
# pai-install cvat: the database password and this launch's admin password
CVAT_FILES = [
    "home/ubuntu/pai-cvat/secrets/db-password",
    "home/ubuntu/pai-cvat/compose.json",
    "run/desktop/cvat-password",
]
PERSONAL_KEEP = [
    "home/ubuntu/.claude/settings.json",
    "home/ubuntu/.local/bin/kiro-cli",
    "home/ubuntu/sample-physical-ai-autonomous-vehicle-toolchain/Makefile",
    "home/ubuntu/sample-physical-ai-autonomous-vehicle-toolchain/.venv/bin/python",
    # siblings of removed folders under ~/.config and ~/.local/share
    "home/ubuntu/.config/xfce4/xfconf/xfce-perchannel-xml/xfce4-panel.xml",
    "home/ubuntu/.local/share/fonts/x.ttf",
]


@pytest.fixture
def image_clean(tmp_path):
    root, stubs, log = tmp_path / "root", tmp_path / "bin", tmp_path / "calls.log"
    stubs.mkdir()
    (stubs / "fake_docker.py").write_text(_FAKE_DOCKER)
    write_exe(stubs, "docker", f'exec python3 -I {stubs}/fake_docker.py "$@"\n')
    write_exe(stubs, "sudo", '[ "$1" = -u ] && shift 2; exec "$@"\n')
    # as git-lfs: the pointer with GIT_LFS_SKIP_SMUDGE=1, else (or with FAKE_LFS_SMUDGE) the object
    write_exe(
        stubs,
        "git",
        f"""\
        echo "git $*" >> {log}
        case "$*" in *rev-parse*) echo 0123456789abcdef0123456789abcdef01234567 ;;
                     *" clean -ndx "*) printf '%s' "${{FAKE_GIT_LEFT:-}}" ;;
                     *" checkout -q -- data/trafficsim-models")
                       f="$2/data/trafficsim-models/catk_v120/latest.ckpt"; mkdir -p "${{f%/*}}"
                       if [ "${{GIT_LFS_SKIP_SMUDGE:-}}" = 1 ] && [ -z "${{FAKE_LFS_SMUDGE:-}}" ]; then
                         printf 'version https://git-lfs.github.com/spec/v1\\n' > "$f"
                       else head -c 4096 /dev/zero > "$f"; fi ;; esac
        """,
    )
    write_exe(stubs, "mountpoint", 'for d in ${FAKE_MOUNTED:-}; do [ "${@: -1}" = "$d" ] && exit 0; done; exit 1\n')
    # FAKE_RUNNING: "<pid> <name>" lines for `pgrep -l -x`. FAKE_CMDLINES: what `pgrep -f <ERE>` matches, unanchored
    write_exe(
        stubs,
        "pgrep",
        f"""\
        echo "pgrep $*" >> {log}
        case "$*" in *" -f "*) [ -n "${{FAKE_CMDLINES:-}}" ] || exit 1
                               printf '%b\\n' "$FAKE_CMDLINES" | grep -E -- "${{@: -1}}"; exit ;; esac
        [ -n "${{FAKE_RUNNING:-}}" ] || exit 1
        printf '%b\\n' "$FAKE_RUNNING"
        """,
    )
    for name in ("umount", "passwd", "usermod", "curl", "fuser"):
        write_exe(stubs, name, f'echo "{name} $*" >> {log}\n')
    write_exe(
        stubs, "dpkg-query", '[ "${@: -1}" = nice-dcv-server ] && printf "%s" "${FAKE_DCV_VERSION:-2026.0.24952-1}"\n'
    )
    # the boot target and gdm3's state: FAKE_DEFAULT_TARGET / FAKE_GDM3
    write_exe(
        stubs,
        "systemctl",
        f"""\
        echo "systemctl $*" >> {log}
        case "$1 ${{2:-}}" in "get-default ") echo "${{FAKE_DEFAULT_TARGET:-graphical.target}}" ;;
                               "is-enabled gdm3") echo "${{FAKE_GDM3:-enabled}}" ;; esac
        exit 0
        """,
    )
    files = [
        "home/ubuntu/.cache/huggingface/hub/models--nvidia--Alpamayo-1.5-10B/blobs/x",
        "home/ubuntu/.cache/huggingface/xet/chunk",
        "home/ubuntu/.cache/huggingface/token",
        "root/.cache/huggingface/hub/models--nvidia--Cosmos-Reason2-8B/x",
        "home/ubuntu/own-usdz/scene.usdz",
        "home/ubuntu/.cache/pai-usdz/a.usdz",
        "home/ubuntu/pai-mcap/a.mcap",
        "home/ubuntu/.docker/config.json",
        "root/.docker/config.json",
        "home/ubuntu/.config/pai/isaacsim-eula-accepted",
        "home/ubuntu/drives/run1/driver.log",
        "var/lib/pai-cache/upper/hf/model.bin",
        "mnt/cache/stray.bin",
        "mnt/cache-shared/stray.bin",
        "var/lib/cloud/data/instance-id",
        "etc/shadow-",
        "home/ubuntu/alpasim/.git/HEAD",
        "home/ubuntu/alpasim/data/README.md",
        "home/ubuntu/alpasim/data/trafficsim-models/catk_v120/latest.ckpt",
        "home/ubuntu/alpasim/.git/lfs/objects/ab/cd/x",
        "home/ubuntu/alpasim-scene-edit/data/nre-artifacts/all-usdzs/scene.usdz",
        "home/ubuntu/.cache/pai-scene-edit/alpasim-0fceec9e-scene-edit.patch",
        "run/desktop/password",  # pai-password's copy of the per-launch password
        *CDS_FILES,
        *CVAT_FILES,
        *DCV_TLS_PAIR,
        *PERSONAL_STATE,
        *PERSONAL_KEEP,
    ]
    for f in files:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("x")
    (root / "opt/desktop").mkdir(parents=True)
    shutil.copy(COMPOSE_PINS, root / "opt/desktop/compose_pins.json")
    state = tmp_path / "docker.json"
    ngc = "nvcr.io/nvidia/pytorch"
    ecr = "123456789012.dkr.ecr.us-east-2.amazonaws.com"
    cds, cvat = {"com.docker.compose.project": "pai-cds"}, {"com.docker.compose.project": "pai-cvat"}
    state.write_text(
        json.dumps(
            {
                "builders": ["default", "alpasim-builder"],
                "volumes": [
                    "buildx_buildkit_alpasim-builder0_state",
                    "pgdata",
                    "pai-cds_milvus_data",
                    "pai-cvat_cvat_db",
                ],
                "volume_labels": {"pai-cds_milvus_data": cds, "pai-cvat_cvat_db": cvat},
                "containers": [
                    {"id": "c-derived", "image": "sha256:dd"},
                    {"id": "c-old-wizard", "image": "sha256:ff"},
                    {"id": "c-bk", "image": "sha256:bk", "name": "buildx_buildkit_alpasim-builder0"},
                    {"id": "c-cds", "image": "sha256:cds", "labels": cds},
                    {"id": "c-cvat", "image": "sha256:cvat", "labels": cvat},
                ],
                "images": [
                    # on an NGC base that is no longer in the store: only its tag identifies it
                    {"id": "sha256:cds", "tags": ["visual-search:local"], "digests": [], "layers": ["l20", "l21"]},
                    {
                        "id": "sha256:aa",
                        "tags": [f"{ngc}:25.10-py3"],
                        "digests": [f"{ngc}@sha256:97f4"],
                        "layers": ["l1", "l2"],
                    },
                    {
                        "id": "sha256:bb",
                        "tags": [],
                        "digests": ["nvcr.io/nvidia/k8s/dcgm-exporter@sha256:b7a4"],
                        "layers": ["l9"],
                    },
                    {
                        "id": "sha256:cc",
                        "tags": ["renderer:local"],
                        "digests": ["nvcr.io/nvidia/base/ubuntu@sha256:d9c1"],
                        "layers": ["l5", "l6"],
                    },
                    {"id": "sha256:dd", "tags": ["my-renderer:1"], "digests": [], "layers": ["l1", "l2", "l3"]},
                    {
                        "id": "sha256:ff",
                        "tags": ["alpasim-base:old-with-dcgm"],
                        "digests": [],
                        "layers": ["l8"],
                        "dcgm": True,
                    },
                    {
                        "id": "sha256:ee",
                        "tags": [
                            "alpasim-base:affc2eab209f",
                            "123456789012.dkr.ecr.us-east-2.amazonaws.com/pai-auto/cache/alpasim-base:affc2eab209f",
                        ],
                        "digests": [],
                        "layers": ["l1x", "l7"],
                    },
                    # the NuRec images of `pai cache fill --fill nurec`: never in an AMI, by ECR tag or by RepoDigest
                    {
                        "id": "sha256:nr",
                        "tags": [f"{ecr}/pai-auto/cache/nurec-run:ffce36678416"],
                        "digests": [f"{ecr}/pai-auto/cache/nurec-run@sha256:4e7c"],
                        "layers": ["l40"],
                    },
                    {
                        "id": "sha256:nt",
                        "tags": [],
                        "digests": [f"{ecr}/pai-auto/cache/nurec-tools@sha256:7a1d"],
                        "layers": ["l41"],
                    },
                    # nvidia/cuda and an image built on it: IMAGE_CLEAN keeps them
                    {
                        "id": "sha256:cu",
                        "tags": ["nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu22.04"],
                        "digests": ["nvcr.io/nvidia/cuda@sha256:c0de"],
                        "layers": ["l30"],
                    },
                    {"id": "sha256:cd", "tags": ["my-cuda-app:1"], "digests": [], "layers": ["l30", "l31"]},
                ],
            }
        )
    )
    env = {
        **os.environ,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "PAI_IMAGE_ROOT": str(root),
        "FAKE_DOCKER_STATE": str(state),
        "FAKE_LOG": str(log),
        "HOME": str(tmp_path),
    }
    script = bash_script(heredoc(DESKTOP_SH.read_text(), "IMAGE_CLEAN", "CLEAN"))

    def run(**extra):
        assert str(root).startswith(str(tmp_path)) and len(str(root)) > 5
        return subprocess.run(["bash", script], env={**env, **extra}, capture_output=True, text=True, timeout=60)

    def restore(**extra):
        """RESTORE of `desktop image` on the same root."""
        image = DESKTOP_SH.read_text()
        body = image[image.index("\nimage)\n") :].split("RESTORE='", 1)[1].split("'", 1)[0]
        return subprocess.run(
            ["bash", bash_script(body)], env={**env, **extra}, capture_output=True, text=True, timeout=60
        )

    run.restore = restore
    return run, root, state, log


def test_desktop_image_removes_ngc_images_weights_and_scenes(image_clean):
    run, root, state, log = image_clean
    # a filled model of the read-only cache: a read-only bind mount (scripts/cache.sh cache_link_filled)
    model = root / "var/lib/pai-cache/hf/hub/models--nvidia--Alpamayo-1.5-10B"
    (model / "snapshots").mkdir(parents=True)
    r = run(FAKE_MOUNTED=str(model))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cleaned:" in r.stdout
    left = json.loads(state.read_text())
    # NGC images go, whatever their name, and so do an image with a copied dcgm-exporter and the NuRec images built
    # from source. The AlpaSim image stays, without
    # its ECR registry tag, and so do nvidia/cuda and the image built on it (Deep Learning Container License)
    assert [(m["id"], m["tags"]) for m in left["images"]] == [
        ("sha256:ee", ["alpasim-base:affc2eab209f"]),
        ("sha256:cu", ["nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu22.04"]),
        ("sha256:cd", ["my-cuda-app:1"]),
    ]
    assert left["containers"] == []
    calls = log.read_text()
    assert "docker builder prune -af" in calls and "docker image prune -f" in calls
    # the bind mount goes first, so that rm -rf does not go into the shared cache
    assert calls.index(f"umount {model}") < calls.index("umount /mnt/runs /mnt/cache"), calls
    # a buildx builder's cache is in its own container and volume. An unrelated named volume stays
    assert left["builders"] == ["default"] and left["volumes"] == ["pgdata"]
    assert "docker volume prune -f" in calls
    assert "docker buildx rm -f alpasim-builder" in calls and "docker buildx rm -f default" not in calls
    # the derived image is removed before the NGC image it is built on
    rmis = [l.split()[-1] for l in calls.splitlines() if l.startswith("docker rmi -f")]
    assert rmis.index("sha256:dd") < rmis.index("sha256:aa")
    for gone in [
        "home/ubuntu/.cache/huggingface/hub",
        "home/ubuntu/.cache/huggingface/xet",
        "home/ubuntu/.cache/huggingface/token",
        "root/.cache/huggingface/hub",
        "home/ubuntu/own-usdz",
        "home/ubuntu/pai-mcap",
        "home/ubuntu/.cache/pai-usdz",
        "home/ubuntu/.docker/config.json",
        "root/.docker/config.json",
        "home/ubuntu/.config/pai/isaacsim-eula-accepted",
        "var/lib/pai-cache",
        "mnt/cache/stray.bin",
        "mnt/cache-shared/stray.bin",
        "home/ubuntu/alpasim-scene-edit",
        "home/ubuntu/.cache/pai-scene-edit",
        "home/ubuntu/pai-cds",
        "home/ubuntu/src/cosmos-dataset-search",
        *CDS_FILES,
        "home/ubuntu/pai-cvat",
        *CVAT_FILES,
    ]:
        assert not (root / gone).exists(), gone
    assert re.search(r"git -C \S+/home/ubuntu/alpasim worktree prune", calls)
    # AlpaSim's own files stay; only untracked / ignored downloads under data/ are cleaned
    assert (root / "home/ubuntu/alpasim/data/README.md").exists() and (root / "home/ubuntu/drives").exists()
    assert re.search(
        r"git -C \S+/home/ubuntu/alpasim clean -fdxq -- data/drivers data/nre-artifacts data/huggingface", calls
    )
    # the CATK weights are Git LFS files: back to their pointers
    ckpt = root / "home/ubuntu/alpasim/data/trafficsim-models/catk_v120/latest.ckpt"
    assert ckpt.read_text().startswith("version https://git-lfs.github.com/spec/v1")
    assert not (root / "home/ubuntu/alpasim/.git/lfs").exists()
    # usermod -p '*', not passwd -l, which keeps "!<hash>"
    assert "usermod -p * ubuntu" in calls and "passwd -l" not in calls and "systemctl disable" in calls
    assert not (root / "run/desktop/password").exists() and not (root / "etc/shadow-").exists()
    assert "docker run" not in calls  # image contents are inspected with create + cp, never executed
    marker = (root / "opt/desktop-image").read_text()
    assert "alpasim_ref=0123456789abcdef0123456789abcdef01234567" in marker
    assert "\ndcv_version=2026.0.24952-1\n" in marker  # desktop_setup.sh checks it


def test_desktop_image_removes_the_previous_users_personal_state(image_clean):
    """The AMI goes to whoever launches the next desktop."""
    run, root, _state, log = image_clean
    # pgrep must match neither unrelated processes nor its own argument
    r = run(
        FAKE_CMDLINES="vim /home/ubuntu/notes/claude.md\\n/usr/bin/python3 /home/ubuntu/.local/bin/claudette\\n"
        "bash -c pgrep -f '@anthropic-ai/claude-cod[e]/|/[.]local/bin/claude( |$)' '/[.]vscode-server/'"
    )
    assert r.returncode == 0, r.stdout + r.stderr
    for f in PERSONAL_STATE:
        assert not (root / f).exists(), f
    for f in (
        "home/ubuntu/.mozilla",
        "home/ubuntu/.config/mozilla",
        "root/.config/mozilla",
        "home/ubuntu/.fiftyone",
        "home/ubuntu/.aws",
        "root/.aws",
        "home/ubuntu/.ssh",
        "root/.ssh",
        "home/ubuntu/.config/Code",
        "home/ubuntu/.vscode-server",
        "home/ubuntu/.local/share/kiro-cli",
        "home/ubuntu/.local/share/Trash",
        "root/.local/share/Trash",
        "home/ubuntu/.ipython",
        "home/ubuntu/.jupyter",
    ):
        assert not (root / f).exists(), f
    for f in PERSONAL_KEEP:
        assert (root / f).exists(), f
    assert sorted(p.name for p in (root / "home/ubuntu/.claude").iterdir()) == ["settings.json"]
    assert (root / "home/ubuntu/Transfers").is_dir() and not list((root / "home/ubuntu/Transfers").iterdir())


@pytest.mark.parametrize(
    "extra,what",
    [
        ({"FAKE_RUNNING": "1201 firefox"}, "firefox"),
        ({"FAKE_RUNNING": "1301 mongod\\n1302 code"}, "code mongod"),
        (
            {
                "FAKE_CMDLINES": "/home/ubuntu/.vscode-server/cli/servers/Stable-x/server/node /home/ubuntu/.vscode-server/x.js"
            },
            "vscode-server",
        ),
        # claude-code is an npm package: the process can be named node
        ({"FAKE_CMDLINES": "node /home/ubuntu/.local/bin/claude"}, "claude"),
        (
            {"FAKE_CMDLINES": "node /home/ubuntu/.local/lib/node_modules/@anthropic-ai/claude-code/cli.js --resume"},
            "claude",
        ),
        ({"FAKE_CMDLINES": "/home/ubuntu/.local/bin/claude --continue"}, "claude"),
    ],
)
def test_desktop_image_changes_nothing_while_apps_that_write_personal_state_run(image_clean, extra, what):
    """A running app would write its state back after the cleanup. Nothing is killed (unsaved work)."""
    run, root, state, log = image_clean
    r = run(**extra)
    assert r.returncode != 0 and "FAIL: close these on the desktop first" in r.stdout and what in r.stdout, r.stdout
    calls = log.read_text()
    assert "docker rmi" not in calls and "usermod -p" not in calls and "kill" not in calls
    assert (root / "home/ubuntu/.mozilla/firefox/abc.default-release/logins.json").exists()
    assert (root / "home/ubuntu/.cache/huggingface/hub").exists()


@pytest.mark.parametrize(
    "extra,msg",
    [
        # a busy /mnt/cache would bake its local overlay layer (models / scenes) into the AMI
        ({"FAKE_MOUNTED": "/mnt/cache"}, "/mnt/cache is busy"),
        ({"FAKE_DOCKER_DOWN": "1"}, "docker is not running"),
        (
            {"FAKE_GIT_LEFT": "Would remove data/drivers/vavam/VAM_width_1024_pretrained_139k.pt\n"},
            "~/alpasim/data still has downloaded files",
        ),
        ({"FAKE_LFS_SMUDGE": "1"}, "~/alpasim/data/trafficsim-models still holds the CATK weights"),
    ],
)
def test_desktop_image_fails_closed(image_clean, extra, msg):
    """The step stops before it locks the password or deletes the cache's local layer."""
    run, root, _state, log = image_clean
    r = run(**extra)
    assert r.returncode != 0 and f"FAIL: {msg}" in r.stdout, r.stdout + r.stderr
    assert "usermod -p" not in log.read_text() and (root / "var/lib/pai-cache/upper/hf/model.bin").exists()


@pytest.mark.parametrize(
    "stack,case",
    [
        ("CDS", "running"),
        ("CDS", "image survives"),
        ("CDS", "volume survives"),
        ("CVAT", "running"),
        ("CVAT", "volume survives"),
    ],
)
def test_desktop_image_fails_closed_on_the_desktop_stacks(image_clean, stack, case):
    """D14: a running stack stops the cleanup before it deletes anything, a surviving image or volume before the
    image is made."""
    run, root, state, log = image_clean
    st = json.loads(state.read_text())
    if case == "running":
        next(c for c in st["containers"] if c["id"] == f"c-{stack.lower()}")["running"] = True
    else:
        st["undeletable"] = {
            "image survives": ["sha256:cds"],
            "volume survives": ["pai-cds_milvus_data" if stack == "CDS" else "pai-cvat_cvat_db"],
        }[case]
    update_json(state, **st)
    r = run()
    assert r.returncode != 0 and "FAIL:" in r.stdout and stack in r.stdout, r.stdout + r.stderr
    calls = log.read_text()
    assert "usermod -p" not in calls
    if case == "running":
        assert "docker rmi" not in calls and (root / "home/ubuntu/.cache/huggingface/hub").exists()


_DOCKER_LEFT = {
    # builder metadata gone, its state volume left behind
    "BuildKit builder state still present": lambda st: st.update(
        builders=["default"], undeletable=["buildx_buildkit_old0_state"], volumes=["buildx_buildkit_old0_state"]
    ),
    "docker builder prune failed": lambda st: st.update(builder_prune_fails=True),
    "cannot inspect image sha256:ee for dcgm-exporter": lambda st: next(
        m for m in st["images"] if m["id"] == "sha256:ee"
    ).update(create_fails=True),
    # the NGC root is removed but its derivative is not: the root's layers can no longer identify it
    "NGC or NuRec images still present: sha256:dd": lambda st: st.update(
        undeletable=["sha256:dd"], containers=[c for c in st["containers"] if c["image"] != "sha256:dd"]
    ),
    "NGC or NuRec images still present: sha256:bb": lambda st: st.update(undeletable=["sha256:bb"]),
}


@pytest.mark.parametrize("msg", sorted(_DOCKER_LEFT))
def test_desktop_image_fails_when_ngc_content_may_survive(image_clean, msg):
    run, _root, state, log = image_clean
    st = json.loads(state.read_text())
    _DOCKER_LEFT[msg](st)
    state.write_text(json.dumps(st))
    r = run()
    assert r.returncode != 0 and f"FAIL: {msg}" in r.stdout, r.stdout + r.stderr
    assert "usermod -p" not in log.read_text()


def test_desktop_image_cleanup_runs_before_create_image_and_restores_on_failure():
    text = DESKTOP_SH.read_text()
    image = text[text.index("\nimage)\n") : text.index("\nstatus)\n")]
    # the validation runs first: a failed check changes nothing on the desktop
    clean = image.index('ssm_run "$IID" "$IMAGE_CLEAN" || die')
    assert image.index('ssm_run "$IID" "$IMAGE_CHECK" || die') < image.index("trap 'restore' EXIT") < clean
    # the AMI keeps the locked password, and its parameter goes before the snapshot. The restore issues a new one
    # (not passwd -u) and prints no secret
    delete = image.index('aws ssm delete-parameter --name "$(secret_param "$IID" password)"')
    assert clean < delete < image.index("aws ec2 create-image")
    assert "passwd -u" not in image
    restore = image.split("RESTORE='", 1)[1].split("'", 1)[0]
    assert "desktop_issue_password >/dev/null 2>&1" in restore


def test_desktop_image_bakes_no_boot_time_autologin_and_the_restore_puts_it_back(image_clean):
    """GDM's autologin before desktop_setup.sh writes the settings would keep the baked ones. The record of the boot
    target and gdm3's state goes under /run, which is not in the snapshot."""
    run, root, _state, log = image_clean
    r = run()
    assert r.returncode == 0, r.stdout + r.stderr
    rec = root / "run/desktop/image-display"
    assert rec.read_text() == "default_target=graphical.target\ngdm3=enabled\n"
    calls = log.read_text()
    i_off = calls.index("systemctl disable gdm3\n")
    assert calls.index("systemctl get-default") < i_off and calls.index("systemctl is-enabled gdm3") < i_off
    assert "systemctl set-default multi-user.target" in calls
    assert "--now" not in calls and "stop gdm3" not in calls  # the desktop being imaged keeps its session
    log.write_text("")
    r = run.restore()
    assert r.returncode == 0 and "boot: graphical.target, gdm3 enabled" in r.stdout, r.stdout + r.stderr
    calls = log.read_text()
    assert "systemctl set-default graphical.target" in calls and "systemctl enable gdm3" in calls
    assert not rec.exists()


def test_desktop_image_restore_keeps_a_virtual_desktops_boot_and_needs_the_record(image_clean):
    run, root, _state, log = image_clean
    assert run(FAKE_DEFAULT_TARGET="multi-user.target", FAKE_GDM3="masked").returncode == 0
    log.write_text("")
    r = run.restore()
    calls = log.read_text()
    assert "systemctl set-default multi-user.target" in calls and "enable gdm3" not in calls, r.stdout
    log.write_text("")
    r = run.restore()  # no record (the cleanup stopped earlier): the boot target stays
    assert r.returncode == 0 and "boot: unchanged" in r.stdout and "set-default" not in log.read_text()


def test_desktop_image_keeps_the_record_of_a_restore_that_did_not_run(image_clean):
    """A second `desktop image` after a failed restore sees the image's boot target: the first record stays."""
    run, root, _state, _log = image_clean
    rec = root / "run/desktop/image-display"
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text("default_target=graphical.target\ngdm3=enabled\n")
    assert run(FAKE_DEFAULT_TARGET="multi-user.target", FAKE_GDM3="disabled").returncode == 0
    assert rec.read_text() == "default_target=graphical.target\ngdm3=enabled\n"


@pytest.mark.parametrize("where", ["", "etc/dcv", "var/lib/dcv/.local/share/NICE/dcv"])
def test_desktop_image_removes_dcvs_tls_key_and_the_restore_makes_a_new_one(image_clean, where):
    """Desktops launched from one AMI must not share DCV's self-signed certificate and key."""
    run, root, _state, log = image_clean
    pairs = [root / f for f in DCV_TLS_PAIR]
    if where:
        d = root / where
        d.mkdir(parents=True, exist_ok=True)
        for n in ("dcv.pem", "dcv.key"):
            (d / n).write_text("generated by dcvserver\n")
            pairs.append(d / n)
    (root / "etc/dcv").mkdir(parents=True, exist_ok=True)
    (root / "etc/dcv/dcv.conf").write_text("[security]\n")
    r = run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert not any(f.exists() for f in pairs), [str(f) for f in pairs if f.exists()]
    assert (root / "etc/dcv/dcv.conf").exists()
    record = (root / "run/desktop/image-dcv-cert").read_text().split()
    assert sorted(record) == sorted("/" + str(f.relative_to(root)) for f in pairs)
    log.write_text("")
    r = run.restore()
    assert r.returncode == 0 and "DCV certificate: new" in r.stdout, r.stdout + r.stderr
    assert "systemctl restart dcvserver" in log.read_text()
    assert not (root / "run/desktop/image-dcv-cert").exists()


def test_desktop_image_stops_before_deleting_anything_when_it_finds_no_dcv_tls_key(image_clean):
    """dcvserver runs while the desktop is imaged, so no key means the assumed location is wrong."""
    run, root, _state, log = image_clean
    for f in DCV_TLS_PAIR:
        (root / f).unlink()
    (root / "var/lib/dcv/.config/NICE/dcv/dcv.pem").write_text("a certificate without its key\n")
    r = run()
    assert r.returncode == 1, r.stdout + r.stderr
    assert "FAIL: no DCV TLS key (dcv.key) under /etc/dcv or /var/lib/dcv although dcvserver runs" in r.stdout
    assert (root / "home/ubuntu/.cache/huggingface/token").exists() and (
        root / "var/lib/dcv/.config/NICE/dcv/dcv.pem"
    ).exists()
    assert "docker" not in log.read_text() and "usermod" not in log.read_text()
    log.write_text("")
    r = run.restore()
    assert "DCV certificate: unchanged" in r.stdout and "dcvserver" not in log.read_text(), r.stdout


def test_a_launch_from_an_image_drops_its_baked_secrets_and_checks_its_dcv():
    """Only this boot's password is valid. dcvserver can write a new TLS pair between the cleanup and the snapshot."""
    setup = code_only((ROOT / "scripts/desktop_setup.sh").read_text())
    assert "usermod -p '*' $U" in setup, "a baked password hash stays valid"
    drop = '[ "$BAKED" = 1 ] && find /etc/dcv /var/lib/dcv -type f \\( -name dcv.pem -o -name dcv.key \\) -delete'
    assert drop in setup and setup.index(drop) < setup.index("systemctl restart dcvserver"), "a baked TLS key stays"
    check = '[ "$BAKED" = 1 ] && dcv_image_version_check "$IMAGE_MARKER"'
    assert check in setup and setup.index("BAKED=1; BAKED_REF=") < setup.index(check)


def _dcv_image_version_check() -> str:
    text = (ROOT / "scripts/desktop_setup.sh").read_text()
    start = text.index("dcv_image_version_check() {")
    return text[start : text.index("\n}\n", start) + 3]


@pytest.mark.parametrize(
    "marker,installed,warn",
    [
        ("dcv_version=2026.0.24952-1\n", "", None),  # baked = pinned
        ("dcv_version=2025.0.20103-1\n", "", "2025.0.20103-1"),  # an AMI baked before the pin was bumped
        ("alpasim_ref=x\n", "2026.0.24952-1", None),  # a marker without dcv_version: the installed package
        ("alpasim_ref=x\n", "2025.0.20103-1", "2025.0.20103-1"),
        ("alpasim_ref=x\n", "", "unknown"),
    ],
)
def test_a_launch_from_an_image_warns_when_its_dcv_differs_from_dcv_version(tmp_path, marker, installed, warn):
    """The setup does not upgrade a baked DCV in place, so the WARNING says how to bake the pinned one."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    write_exe(stubs, "dpkg-query", f'[ -n "{installed}" ] && printf "%s" "{installed}"; exit 0\n')
    (tmp_path / "marker").write_text("created=2026-10-19T00:00:00Z\n" + marker)
    script = bash_script(
        'set -uo pipefail\nphase() { echo "[PHASE] $1"; }\nDCV_VERSION=2026.0-24952\n'
        + _dcv_image_version_check()
        + '\ndcv_image_version_check "$1"; echo "rc=$?"'
    )
    r = subprocess.run(
        ["bash", script, str(tmp_path / "marker")],
        env={**os.environ, "PATH": f"{stubs}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    if warn is None:
        assert r.stdout == "rc=0\n", r.stdout + r.stderr
    else:
        assert (
            f"[PHASE] WARNING: the image's DCV server is {warn}, DCV_VERSION is 2026.0-24952 (package 2026.0.24952)"
            in r.stdout
            and "`desktop launch --no-use-ami`, then `desktop image`" in r.stdout
        ), r.stdout + r.stderr


# --- desktop refresh (its plan reads only; --yes: bin/desktop.sh REFRESH over SSM Run Command; lib.sh desktop_tools_*)
TOOL_FILES = (
    "hf_token.sh",
    "cache.sh",
    "own_scene.sh",
    "map_check.py",
    "scene_edit_usdz.py",
    "usdz_add_flat_ground.py",
    "driver_plugin.py",
    "fetch_verified.sh",
    "alpasim_patches.sh",
    "pins.env",
    "layout.py",
    "run_paths.sh",
)


def test_the_desktop_has_each_helper_that_own_scene_runs():
    """map_from_path.py is for RENDERER=sim-auto only, which alpasim-drive does not have."""
    helpers = set(re.findall(r'"\$here/(\w+\.py)"', (ROOT / "scripts/own_scene.sh").read_text()))
    assert "usdz_add_flat_ground.py" in helpers and helpers - {"map_from_path.py"} <= set(TOOL_FILES), helpers
    [tools] = re.findall(r'^DESKTOP_TOOL_FILES="(.+)"$', (DESKTOP / "lib.sh").read_text(), re.M)
    assert tuple(tools.split()) == TOOL_FILES


@pytest.mark.parametrize("have, ok", [("a" * 40, True), ("b" * 40, False), ("", True)])
def test_a_drive_needs_the_alpasim_that_the_tools_are_for(tmp_path, have, ok):
    """desktop refresh does not update ~/alpasim: pai-gui says so before the drive, not AlpaSim's wizard in it."""
    text = (DESKTOP / "bin/pai-gui").read_text()
    code = text[text.index("alpasim_is_pinned() {") : text.index("\n}\n", text.index("alpasim_is_pinned() {")) + 3]
    (tmp_path / "opt").mkdir()
    (tmp_path / "opt/pins.env").write_text(f"PIN_ALPASIM_REF='{'a' * 40}'\nPIN__END=1\n")
    write_exe(tmp_path, "git", f"echo {have}\n")
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": str(tmp_path), "PAI_TOOLS_ROOT": str(tmp_path)}
    r = run_bash(code + "alpasim_is_pinned\n", capture_output=True, text=True, env=env)
    assert (r.returncode == 0) == ok and ("does not update AlpaSim" in r.stdout) != ok, r.stdout + r.stderr


def _deployed(rel: str) -> bytes:
    """scripts/<rel> as PhysicalAiAutoBase deploys it (some are rendered by stacks/pins.py)."""
    if rel == "layout.py":
        return (ROOT / "stacks/layout.py").read_bytes()
    return (
        stack_pins.GENERATED[rel]().encode() if rel in stack_pins.GENERATED else (ROOT / "scripts" / rel).read_bytes()
    )


# pai-install alpasim-scene-edit applies /opt/alpasim-patches/<name>
PATCHES = re.search(r"^ALPASIM_PATCHES=\((.+)\)$", (ROOT / "scripts/alpasim_patches.sh").read_text(), re.M)[1].split()


def _deployed_scripts(s3: Path, lib_sh: str | None = None) -> None:
    """What PhysicalAiAutoBase uploads to s3/code/scripts/, with lib.sh optionally replaced."""
    shutil.copytree(DESKTOP, s3 / "code/scripts/desktop", ignore=shutil.ignore_patterns("__pycache__"))
    (s3 / "code/scripts/desktop/compose_pins.json").write_bytes(_deployed("desktop/compose_pins.json"))
    for f in TOOL_FILES:
        (s3 / "code/scripts" / f).write_bytes(_deployed(f))
    shutil.copytree(ROOT / "scripts/patches", s3 / "code/scripts/patches")
    if lib_sh is not None:
        (s3 / "code/scripts/desktop/lib.sh").write_text(lib_sh)


def _refresh(tmp_path: Path) -> subprocess.CompletedProcess:
    """REFRESH as `desktop refresh --yes` runs it, with S3 at tmp_path/s3 and the desktop's / at tmp_path/root."""
    stubs = tmp_path / "desk-bin"
    stubs.mkdir(exist_ok=True)
    write_exe(
        stubs,
        "aws",
        f'''\
        a=(); for x in "$@"; do [ "$x" = --quiet ] || a+=("$x"); done; set -- "${{a[@]}}"
        [ "$1 $2" = "s3 cp" ] || exit 1
        if [ "$3" = --recursive ]; then
          src="{tmp_path}/s3/${{4#s3://bkt/}}"; [ -d "$src" ] && mkdir -p "$5" && cp -R "$src". "$5"; exit
        fi
        src="{tmp_path}/s3/${{3#s3://bkt/}}"; [ -f "$src" ] && mkdir -p "$(dirname "$4")" && cp "$src" "$4"
        ''',
    )
    write_exe(stubs, "systemctl", f'echo "systemctl $*" >> {tmp_path}/systemctl.log\n')
    script = bash_script("BUCKET=bkt\nCLI=pai\n%s" % heredoc(DESKTOP_SH.read_text(), "REFRESH", "TOOLS"))
    return subprocess.run(
        ["bash", script],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PATH": f"{stubs}:/usr/bin:/bin", "PAI_TOOLS_ROOT": str(tmp_path / "root")},
    )


def test_refresh_lists_what_differs_and_installs_it_only_with_yes(tmp_path, operator):
    """A stopped-and-started desktop keeps its first launch's tools. The plan reads as ubuntu over SSH, sends no Run
    Command and changes nothing."""
    _deployed_scripts(tmp_path / "s3")
    root = tmp_path / "root"
    shutil.copytree(DESKTOP, root / "opt/desktop", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "opt/desktop/compose_pins.json").write_bytes(_deployed("desktop/compose_pins.json"))
    (root / "opt/desktop/bin/alpasim-drive").write_text("#!/bin/bash\necho old\n")
    (root / "opt/desktop/retired.sh").write_text("old\n")
    (root / "usr/local/bin").mkdir(parents=True)
    for p in BIN.iterdir():
        if p.name != "pai-status":
            shutil.copy(p, root / "usr/local/bin" / p.name)
    shutil.copytree(DESKTOP / "lib", root / "usr/local/lib/pai", ignore=shutil.ignore_patterns("__pycache__", "*.sh"))
    for f in TOOL_FILES:
        dest = root / ("usr/local/lib/pai" if f in ("driver_plugin.py", "layout.py", "run_paths.sh") else "opt") / f
        dest.write_bytes(_deployed(f))
    (root / "opt/alpasim-patches").mkdir()
    for p in PATCHES:
        shutil.copy(ROOT / "scripts/patches" / p, root / "opt/alpasim-patches" / p)
    shutil.copytree(DESKTOP / "units", root / "etc/systemd/system")
    (root / "opt/own_scene.sh").write_text("# an older own_scene.sh\n")
    (root / "opt/map_check.py").unlink()
    (root / "opt/alpasim-patches" / PATCHES[0]).write_text("an older patch\n")
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    differ = [
        "refresh: 6 file(s) differ from s3://bkt/code/scripts/:",
        "  differs: /opt/desktop/bin/alpasim-drive",
        "  missing: /usr/local/bin/pai-status",
        "  differs: /opt/own_scene.sh",
        "  missing: /opt/map_check.py",
        f"  differs: /opt/alpasim-patches/{PATCHES[0]}",
        "  extra: /opt/desktop/retired.sh",
    ]

    setup, run, state, log = operator
    setup({"i-0r": {"state": "running"}}, s3_dir=str(tmp_path / "s3"))
    write_exe(tmp_path / "bin", "session-manager-plugin", "exit 0\n")
    # ssh pai-desktop CMD runs CMD here, the desktop's / being PAI_TOOLS_ROOT
    write_exe(tmp_path / "bin", "ssh", 'echo "ssh $*" >> "$FAKE_AWS_LOG"; exec bash -c "${@: -1}"\n')
    (tmp_path / "key").write_text("")
    tmpd = tmp_path / "tmpd"
    tmpd.mkdir()
    plan = run("refresh", DRY_RUN="1", PAI_TOOLS_ROOT=str(root), SSH_KEY=str(tmp_path / "key"), TMPDIR=str(tmpd))
    assert plan.returncode == 0, plan.stdout + plan.stderr
    # the plan's EXIT trap removes its download folder
    assert "unbound variable" not in plan.stderr and not list(tmpd.iterdir()), plan.stderr
    assert plan.stdout.splitlines()[1:] == [*differ, "DRY_RUN: nothing was copied"], plan.stdout
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    assert "ssm send-command" not in log.read_text() and "ssh -F" in log.read_text()
    assert run("refresh").returncode == 0  # the start sends REFRESH as root
    assert json.loads(state.read_text())["ssm"][-1].startswith("BUCKET=bkt\nCLI=pai\nset -u\n")

    done = _refresh(tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines() == [
        *differ,
        "refresh: units installed (daemon-reload); restarted desktop-session-watcher.service and desktop-guard.timer",
        "refresh: installed; apps that run keep their old copy until they start again",
    ]
    again = _refresh(tmp_path)
    assert again.stdout == "refresh: the desktop's tools are the same as s3://bkt/code/scripts/\n", again.stdout
    assert not (root / "opt/desktop/retired.sh").exists() and not list((root / "opt").glob(".desktop-tools.*"))
    for path, mode in (
        ("usr/local/bin/pai-status", 0o755),
        ("opt/desktop/bin/pai-status", 0o755),
        ("opt/own_scene.sh", 0o644),
        ("usr/local/lib/pai/driver_plugin.py", 0o644),
        (f"opt/alpasim-patches/{PATCHES[0]}", 0o644),
    ):
        assert (root / path).stat().st_mode & 0o777 == mode, path


def test_refresh_needs_a_deployed_lib_sh_that_has_the_copy_step(tmp_path):
    """The copy step comes from the deployed lib.sh, never from the desktop's own older copy."""
    _deployed_scripts(tmp_path / "s3", lib_sh="# lib.sh of an older deploy\n")
    (tmp_path / "root/opt").mkdir(parents=True)
    r = _refresh(tmp_path)
    assert r.returncode == 1 and r.stdout.strip() == (
        "FAIL: s3://bkt/code/scripts/desktop/lib.sh differs from this checkout: deploy PhysicalAiAutoBase "
        "(pai infra deploy PhysicalAiAutoBase)"
    ), r.stdout + r.stderr


def test_refresh_installs_the_units_and_restarts_the_watcher_and_guard_but_not_the_session(tmp_path):
    """desktop-session.service is the operator's DCV session."""
    _deployed_scripts(tmp_path / "s3")
    for f in (tmp_path / "s3/code/scripts/desktop").rglob("*"):
        if f.is_file():
            f.chmod(0o644)  # S3 keeps no modes
    root = tmp_path / "root"
    shutil.copytree(DESKTOP, root / "opt/desktop", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "opt/desktop/session-ensure.sh").write_text("#!/bin/bash\nold\n")
    (root / "usr/local/bin").mkdir(parents=True)
    shutil.copytree(DESKTOP / "units", root / "etc/systemd/system")
    (root / "etc/systemd/system/desktop-session-watcher.service").write_text("[Service]\nExecStart=/opt/desktop/x.sh\n")
    done = _refresh(tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "differs: /etc/systemd/system/desktop-session-watcher.service" in done.stdout
    assert "differs: /opt/desktop/session-ensure.sh" in done.stdout
    assert "the session unit changed: it applies at the next desktop start" in done.stdout
    for unit in (DESKTOP / "units").iterdir():
        got = root / "etc/systemd/system" / unit.name
        assert got.read_bytes() == unit.read_bytes() and got.stat().st_mode & 0o777 == 0o644, unit.name
    for f in [*(root / "opt/desktop").glob("*.sh"), *(root / "opt/desktop/bin").iterdir()]:
        assert f.stat().st_mode & 0o777 == 0o755, f
    calls = (tmp_path / "systemctl.log").read_text().splitlines()
    assert "systemctl daemon-reload" in calls and "systemctl restart desktop-guard.timer" in calls
    assert "systemctl restart desktop-session-watcher.service" in calls
    assert calls.index("systemctl daemon-reload") < calls.index("systemctl restart desktop-session-watcher.service")
    assert not any("desktop-session.service" in c and ("restart" in c or " start" in c) for c in calls), calls


def test_units_run_their_scripts_through_bash():
    """A lost exec bit (an S3 round trip, a manual copy) never stops a unit."""
    for unit in checkout_files(DESKTOP / "units", recursive=False):
        for line in unit.read_text().splitlines():
            m = re.match(r"\s*Exec[A-Za-z]*=[-@:+!]*(\S+)", line)
            if m:
                first = m.group(1)
                assert not first.startswith("/opt/") and not first.endswith(".sh"), (unit.name, line)
                assert first in ("/bin/bash", "/bin/true"), (unit.name, line)


# --- pai-gui: the session's display from SSH, and its fixed app list ----------------------------------------------
@pytest.fixture
def gui(tmp_path):
    """pai-gui with stubs and a short /tmp folder (AF_UNIX paths have a length limit)."""
    stubs, calls = tmp_path / "bin", tmp_path / "calls.log"
    stubs.mkdir()
    short = Path(tempfile.mkdtemp(prefix="gui", dir="/tmp"))  # nosec B108  # mkdtemp: a private 0700 folder; /tmp keeps the socket paths in the AF_UNIX limit
    x11, rt = short / "x11", short / "run"
    x11.mkdir()
    rt.mkdir()
    socks = []

    def sock(path: Path):
        s = socket.socket(socket.AF_UNIX)
        s.bind(str(path))
        socks.append(s)

    sock(rt / "bus")
    (tmp_path / "default-desktop").write_text("DCV_SESSION=console\nSESSION=desktop\nBUCKET=bkt\n")
    write_exe(stubs, "dcv", '[ "$1 $3" = "describe-session --json" ] && printf "%s" "${FAKE_DCV_JSON:-}"; exit 0\n')
    write_exe(
        stubs, "ps", 'case "$*" in *Xorg*) [ -n "${FAKE_XORG:-}" ] && printf "%b\\n" "$FAKE_XORG" ;; esac; exit 0\n'
    )
    write_exe(stubs, "loginctl", "exit 0\n")
    write_exe(stubs, "xauth", '[ "$1 $3" = "-f list" ] && printf "%b" "${FAKE_XAUTH:-}"; exit 0\n')
    write_exe(stubs, "setsid", f'echo "setsid $* DISPLAY=$DISPLAY" >> {calls}\n')
    write_exe(stubs, "firefox", f'echo "firefox $* DISPLAY=$DISPLAY" >> {calls}\n')
    link_jq(stubs)
    env = {
        "PATH": f"{stubs}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "PAI_DESKTOP_LIB": str(DESKTOP / "lib.sh"),
        "DESKTOP_ENV": str(tmp_path / "default-desktop"),
        "DESKTOP_RUN": str(tmp_path / "run"),
        "PAI_X11_DIR": str(x11),
        "XDG_RUNTIME_DIR": str(rt),
    }

    def run(*args: str, xorg: str = "", dcv: str = "", xauth: str = "", display: str = ""):
        return subprocess.run(
            ["bash", str(BIN / "pai-gui"), *args],
            capture_output=True,
            text=True,
            timeout=60,
            env={
                **env,
                "FAKE_XORG": xorg,
                "FAKE_DCV_JSON": dcv,
                "FAKE_XAUTH": xauth,
                **({"DISPLAY": display} if display else {}),
            },
        )

    try:
        yield types.SimpleNamespace(
            run=run, sock=sock, x11=x11, rt=rt, tmp=tmp_path, calls=lambda: calls.read_text() if calls.exists() else ""
        )
    finally:
        for s in socks:
            s.close()
        shutil.rmtree(short, ignore_errors=True)


@pytest.mark.parametrize("case", ["console", pytest.param("virtual", marks=needs_jq), "xauthority", "socket"])
def test_pai_gui_finds_the_session_display_from_ssh(gui, case):
    """GDM starts the console Xorg with -displayfd, so its arguments have no :N. The fallbacks are the Xauthority's
    unix:N entry, then this user's X socket."""
    xa = gui.tmp / "Xauthority"
    xa.write_text("cookie")
    want = {
        "console": (":0", xa),
        "virtual": (":1", xa),
        "xauthority": (":2", gui.rt / "gdm/Xauthority"),
        "socket": (":3", None),
    }[case]
    kw = {
        "console": {
            "xorg": f"ubuntu /usr/lib/xorg/Xorg vt1 -displayfd 3 -auth {xa} -nolisten tcp :0",
            "dcv": '{"id": "desktop", "type": "console"}',
        },
        "virtual": {
            "dcv": json.dumps({"id": "desktop", "type": "virtual", "x11-display": ":1", "x11-authority": str(xa)})
        },
        "xauthority": {"xauth": "ip-10-0-0-5/unix:2  MIT-MAGIC-COOKIE-1  0123456789abcdef\\n"},
        "socket": {},
    }[case]
    if case == "xauthority":
        (gui.rt / "gdm").mkdir()
        (gui.rt / "gdm/Xauthority").write_text("cookie")
    gui.sock(gui.x11 / f"X{want[0][1:]}")
    r = gui.run("env", **kw)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = [
        f"export DISPLAY={want[0]} XDG_RUNTIME_DIR={gui.rt}",
        *([f"export XAUTHORITY={want[1]}"] if want[1] else []),
        f"export DBUS_SESSION_BUS_ADDRESS=unix:path={gui.rt}/bus",
    ]
    assert r.stdout.splitlines() == lines
    assert "click the window for keyboard focus" in r.stderr and "0123456789abcdef" not in r.stdout + r.stderr


def test_pai_gui_starts_only_its_apps_detached_with_argv(gui):
    """A browser page is on loopback only. An app starts detached as pai-gui's own __run."""
    gui.sock(gui.x11 / "X0")
    session = {"xorg": f"ubuntu /usr/lib/xorg/Xorg -auth {gui.tmp}/none :0", "dcv": '{"type": "console"}'}
    for args in (
        ["xterm"],
        ["browser", "http://example.com/"],
        ["browser", "http://localhost:5151/", "x"],
        ["browser", "file:///etc/passwd"],
        ["fiftyone", "a;b"],
        ["rerun", "x.rrd"],
        ["__run", "xterm"],
        ["alpasim-drive", "--usdz", "s3://other/runs/x/last.usdz"],
    ):
        r = gui.run(*args, **session)
        assert r.returncode == 1 and r.stderr.startswith("pai-gui: "), (args, r.stdout + r.stderr)
    assert gui.calls() == ""
    r = gui.run("browser", "http://localhost:5151/?a=1&b=2", **session)
    assert r.returncode == 0, r.stdout + r.stderr
    for _ in range(300):  # the stub runs in the background: up to 30 s on a busy CI runner
        if gui.calls():
            break
        time.sleep(0.1)
    assert gui.calls() == f"setsid {BIN / 'pai-gui'} __run browser http://localhost:5151/?a=1&b=2 DISPLAY=:0\n"
    assert (
        re.search(
            r"browser started on :0 \(console session\): pid \d+, log .*/\.cache/pai-gui/browser-\d{8}T\d{6}Z\.log",
            r.stdout,
        )
        and "click the window for keyboard focus" in r.stdout
    )
    assert gui.run("__run", "browser", "http://localhost:5151/", display=":0").returncode == 0
    assert gui.calls().splitlines()[-1] == "firefox http://localhost:5151/ DISPLAY=:0"


# --- desktop open / logs over SSH: the script on stdin, the app detached, its log followed ---------------------------
@pytest.fixture
def remote(operator, tmp_path):
    """bin/desktop.sh open|logs; the ssh stub runs its stdin with bash -s and a real pai-gui."""
    setup, run, _state, log = operator
    setup({"i-0r": {"state": "running"}})
    desk = Path(tempfile.mkdtemp(prefix="desk", dir="/tmp"))  # nosec B108  # mkdtemp: a private 0700 folder; AF_UNIX path limit for the X socket
    (desk / "bin").mkdir()
    (desk / "home").mkdir()
    (desk / "x11").mkdir()
    sock = socket.socket(socket.AF_UNIX)
    sock.bind(str(desk / "x11/X0"))
    (desk / "default-desktop").write_text("DCV_SESSION=console\nSESSION=desktop\nBUCKET=bkt\n")
    (desk / "bin/pai-gui").symlink_to(BIN / "pai-gui")
    write_exe(
        desk / "bin",
        "setsid",
        'exec python3 -c "import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])" "$@"\n',
    )
    write_exe(desk / "bin", "dcv", 'printf "{\\"type\\": \\"console\\"}"\n')
    for name in ("ps", "xauth", "loginctl"):
        write_exe(desk / "bin", name, "exit 0\n")
    token = "hf_" + "b" * 34
    write_exe(
        desk / "bin",
        "alpasim-drive",
        f"""\
        d="$HOME/drives/20261109T101500"; mkdir -p "$d"; echo "driver says hi" > "$d/driver.log"
        echo "driver log: $d/driver.log"; echo "args: $*"; echo "HF_TOKEN={token}"
        sleep "${{FAKE_DRIVE_S:-0}}"; exit "${{FAKE_DRIVE_RC:-0}}"
        """,
    )
    write_exe(tmp_path / "bin", "session-manager-plugin", "exit 0\n")
    write_exe(
        tmp_path / "bin",
        "ssh",
        f"""\
        echo "ssh $*" >> "$FAKE_AWS_LOG"
        tee {desk}/stdin.txt | env -i PATH={desk}/bin:/usr/bin:/bin HOME={desk}/home \\
          PAI_DESKTOP_LIB={DESKTOP}/lib.sh DESKTOP_ENV={desk}/default-desktop DESKTOP_RUN={desk}/run \\
          PAI_X11_DIR={desk}/x11 XDG_RUNTIME_DIR={desk} FAKE_DRIVE_S="${{FAKE_DRIVE_S:-0}}" \\
          FAKE_DRIVE_RC="${{FAKE_DRIVE_RC:-0}}" bash -s
        """,
    )
    (tmp_path / "key").write_text("")

    def start(**env):
        return subprocess.Popen(
            ["bash", str(DESKTOP_SH), env.pop("CMD", "open")],
            cwd=tmp_path,
            text=True,
            env={**run.env, "SSH_KEY": str(tmp_path / "key"), **env},
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

    apps = []

    def app_pid() -> int:
        for _ in range(100):  # the detached side writes its pid first
            logs = sorted((desk / "home/.cache/pai-gui").glob("alpasim-drive-*.log"))
            m = re.fullmatch(r"pai-gui: pid (\d+)\n", logs[-1].open().readline()) if logs else None
            if m:
                apps.append(int(m[1]))
                return int(m[1])
            time.sleep(0.1)
        raise AssertionError("no pid line in the launch log")

    try:
        yield types.SimpleNamespace(start=start, desk=desk, log=log, app_pid=app_pid, token=token)
    finally:
        for pid in apps:
            try:
                os.killpg(pid, 9)
            except (ProcessLookupError, PermissionError):
                pass
        sock.close()
        shutil.rmtree(desk, ignore_errors=True)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()[
        :1
    ] not in ("Z", "")


def test_desktop_open_sends_the_app_as_a_script_on_stdin_and_returns_once_it_is_detached(remote):
    """The words travel in base64 on stdin, never as shell text."""
    from pipeline_cli.lib import desktop

    words = [
        "--usdz",
        "s3://bkt/runs/nurec/r1/output/a/artifacts/last.usdz",
        "++runtime.simulation_config.vehicle={aabb_x_m:4.5,aabb_y_m:1.8,aabb_z_m:1.4,aabb_x_offset_m:-1}",
        f"x=$(touch {remote.desk}/pwned);'",
    ]
    env = desktop.open_env("alpasim-drive", words, follow=False)
    t0 = time.time()
    p = remote.start(**env, FAKE_DRIVE_S="60")
    out, _ = p.communicate(timeout=30)
    assert p.returncode == 0 and time.time() - t0 < 20, out
    ssh = [line for line in remote.log.read_text().splitlines() if line.startswith("ssh ")]
    assert ssh and re.fullmatch(r"ssh -F \S+/\.ssh/pai-desktop\.conf pai-desktop -- bash -s", ssh[-1]), ssh
    script = (remote.desk / "stdin.txt").read_text()
    assert f"GUI_ARGS={env['GUI_ARGS']}\n" in script and "aabb_x_m" not in script and "pwned" not in script
    assert _alive(remote.app_pid())  # still running after the command returned
    assert re.search(r"alpasim-drive started on :0 \(console session\): pid \d+, log (/\S+\.log)", out), out
    log = re.search(r"^log: (/\S+\.log) \(on the desktop, as ubuntu\); follow it: (.+)$", out, re.M)
    assert log and log[2] == f"{CLI} desktop logs --app alpasim-drive --follow", out  # the follow that withholds
    for _ in range(300):  # the detached app writes its argv: up to 30 s on a busy CI runner
        if "args: " in Path(log[1]).read_text():
            break
        time.sleep(0.1)
    assert f"args: {' '.join(words)}" in Path(log[1]).read_text()  # the words reach the app as its argv
    assert not (remote.desk / "pwned").exists()


def test_following_ends_with_the_app_s_exit_status_and_shows_the_driver_log(remote):
    from pipeline_cli.lib import desktop

    env = desktop.open_env("alpasim-drive", ["--usdz", "s3://bkt/runs/nurec/r1/x/last.usdz"], follow=True)
    p = remote.start(**env, FAKE_DRIVE_S="1", FAKE_DRIVE_RC="3")
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 3, out
    assert "[driver] driver says hi" in out and "pai-gui: alpasim-drive exited with status 3" in out
    assert re.search(r"the app exited with status 3$", out.rstrip(), re.M), out
    r = remote.start(CMD="logs", GUI_APP="alpasim-drive")  # desktop logs: the same text again, starting nothing
    again, _ = r.communicate(timeout=30)
    assert r.returncode == 3 and "[driver] driver says hi" in again and "args: --usdz" in again, again


def test_ctrl_c_stops_following_and_leaves_the_app_running(remote):
    from pipeline_cli.lib import desktop

    env = desktop.open_env("alpasim-drive", ["--usdz", "s3://bkt/runs/nurec/r1/x/last.usdz"], follow=True)
    p = remote.start(**env, FAKE_DRIVE_S="60")
    seen = ""
    while "[driver] driver says hi" not in seen:
        line = p.stdout.readline()
        assert line, seen
        seen += line
    os.killpg(p.pid, signal.SIGINT)  # Ctrl-C reaches the whole foreground group
    p.wait(timeout=20)
    assert _alive(remote.app_pid())

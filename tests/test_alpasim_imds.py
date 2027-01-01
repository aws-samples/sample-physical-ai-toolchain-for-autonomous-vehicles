"""scripts/run_alpasim.sh drops container traffic to IMDS before any container or image build, and a probe checks
it, fail closed. A Batch job cannot change its host's firewall: it only records that IMDS is open."""

from __future__ import annotations

import re

import pytest

import cfn
from helpers import code_only, run_bash

RUNNER = cfn.REPO_ROOT / "scripts/run_alpasim.sh"


def _imds_part() -> str:
    text = RUNNER.read_text()
    rule = re.search(r"^ALPASIM_IMDS_RULE=.*$", text, re.M)
    fn = re.search(r"^alpasim_block_imds\(\) \{.*?^\}\n", text, re.S | re.M)
    assert rule and fn
    return rule.group(0) + "\n" + fn.group(0)


@pytest.mark.parametrize(
    "ipt_rc,probe_rc,batch,ok",
    [(0, 0, "", True), (0, 3, "", False), (0, 125, "", False), (1, 0, "", False), (1, 3, "job-1", True)],
)
def test_every_alpasim_run_closes_imds_to_its_containers(tmp_path, ipt_rc, probe_rc, batch, ok):
    """A probe that reaches IMDS, or cannot tell, stops the run."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    log = tmp_path / "calls.log"
    stubs = {
        "sudo": 'exec "$@"',
        "timeout": 'shift; exec "$@"',
        "iptables": f'echo "iptables $*" >> {log}; [ "$1" = -C ] && exit 1; exit {ipt_rc}',
        "docker": f'echo "docker $1" >> {log}; [ "$1" = run ] && exit {probe_rc}; exit 0',
    }
    for name, body in stubs.items():
        (bin_ / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_ / name).chmod(0o755)
    body = (
        'phase() { echo "[PHASE] $*"; }; run_record() { echo "$*" >> "$RECORDS"; }\n'
        + _imds_part()
        + "alpasim_block_imds"
    )
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "RECORDS": str(tmp_path / "records"), "PIN_PYTHON_312_SLIM": "py@sha256:x"}
    if batch:
        env["AWS_BATCH_JOB_ID"] = batch
    r = run_bash(body, capture_output=True, text=True, env=env)
    calls = log.read_text().splitlines() if log.exists() else []
    records = (tmp_path / "records").read_text().splitlines() if (tmp_path / "records").exists() else []
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    if batch:
        assert calls == [] and records == ["param container_imds open-on-batch"]
        return
    if not ok:
        assert "FAIL:" in r.stdout and "param container_imds blocked" not in records
    if ipt_rc == 0:
        insert = calls.index(next(c for c in calls if c.startswith("iptables -I DOCKER-USER -d 169.254.169.254/32")))
        assert insert < calls.index("docker run")
    else:
        assert "docker run" not in calls


@pytest.mark.parametrize("fails,ok", [(3, True), (24, False)])
def test_the_imds_drop_waits_for_the_docker_daemon(tmp_path, fails, ok):
    """dockerd makes the DOCKER-USER chain when it starts. A daemon that never answers stops the run before any rule."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    log, n = tmp_path / "calls.log", tmp_path / "info.n"
    stubs = {
        "sudo": 'exec "$@"',
        "timeout": 'shift; exec "$@"',
        "sleep": "exit 0",
        "iptables": f'echo "iptables $*" >> {log}; [ "$1" = -C ] && exit 1; exit 0',
        "docker": f'echo "docker $1" >> {log}; [ "$1" = info ] || exit 0; echo x >> {n}; [ "$(wc -l < {n})" -gt {fails} ]',
    }
    for name, body in stubs.items():
        (bin_ / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_ / name).chmod(0o755)
    body = 'phase() { echo "[PHASE] $*"; }; run_record() { :; }\n' + _imds_part() + "alpasim_block_imds"
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "PIN_PYTHON_312_SLIM": "py@sha256:x"}
    r = run_bash(body, capture_output=True, text=True, env=env)
    calls = log.read_text().splitlines()
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    assert calls.count("docker info") == min(fails + 1, 24), calls
    if not ok:
        assert "FAIL: the Docker daemon does not answer" in r.stdout and calls == ["docker info"] * 24, calls


def test_the_imds_drop_comes_before_any_container_of_the_run():
    code = code_only(RUNNER.read_text())
    call = re.search(r"^alpasim_block_imds \|\| exit 1$", code, re.M)
    assert call
    before = code[: call.start()].replace(code_only(_imds_part()), "")
    starts = r"\bdocker (build|buildx|run|compose)\b|\b(prepare_own_scene|openscenario_prepare|setup_local_env|run_wizard|scene_prep|renderer_prepare|driver_plugin_image)\b"
    assert not re.search(starts, before), re.search(starts, before)
    assert re.search(starts, code[call.end() :])

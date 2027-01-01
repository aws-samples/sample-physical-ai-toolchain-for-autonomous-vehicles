"""Scenes are identified by the sha256 of their bytes, never an S3 ETag. The runners' functions run in bash on made-up
files."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

from helpers import ROOT, load_module, run_bash

RM = load_module("run_manifest_identity", ROOT / "scripts/lineage/run_manifest.py")
PY_PATH = f"{Path(sys.executable).parent}:/usr/bin:/bin"  # a python3 for the runner's helper (python3 -I -)


def _func(path: str, name: str) -> str:
    """One function of a runner, as its text."""
    return re.search(rf"^{name}\(\) \{{.*?^\}}", (ROOT / path).read_text(), re.S | re.M).group(0)


def _run(script: str, *args, env: dict | None = None):
    stubs = 'phase() { echo "phase $*"; }; run_record() { echo "record $*"; }\n'
    return run_bash(
        stubs + script,
        *args,
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{PY_PATH}:/sbin", **(env or {})},
    )  # /sbin: sha256sum on macOS


def test_a_scene_on_other_bytes_than_its_pin_stops_the_run(tmp_path):
    """An NVIDIA scene never hashed is a FAIL after a passed wizard only: after a failed one the run ends INCOMPLETE
    with its logs."""
    scene = tmp_path / "scene.usdz"
    scene.write_bytes(b"made-up scene bytes")
    got = hashlib.sha256(scene.read_bytes()).hexdigest()
    check = (
        _func("scripts/own_scene.sh", "scene_sha256_check")
        + '\nscene_sha256_check "$1"; echo "rc=$? got=$SCENE_SHA256_GOT"\n'
    )
    for pin, rc in (("", 0), (got, 0), ("0" * 64, 1)):
        r = _run(check, scene, env={"SCENE_SHA256": pin})
        assert f"rc={rc} got={got}" in r.stdout, r.stdout + r.stderr
        assert (f"phase FAIL: scene sha256 {got} is not {pin}" in r.stdout) == bool(rc), r.stdout
    tsv = tmp_path / "scenes.tsv"
    tsv.write_text(f"ok\tu1\tclipgt-a\thf://datasets/x/u1.usdz\t{got}\t\t{{}}\n")
    check = (
        _func("scripts/run_alpasim.sh", "nvidia_scene_sha256_check")
        + '\nnvidia_scene_sha256_check "$1" "${2:-0}"; echo "rc=$?"\n'
    )
    assert "rc=0" in _run(check, tsv, env={"SCENE_SHA256": got}).stdout
    r = _run(check, tsv, "1", env={"SCENE_SHA256": "0" * 64})  # other bytes stop the run after a failed wizard too
    assert "rc=1" in r.stdout and f"phase FAIL: scene sha256 {got} is not {'0' * 64}" in r.stdout, r.stdout
    # No scene hashed (fail closed)
    tsv.write_text("")
    assert "phase FAIL: scene sha256 none is not" in _run(check, tsv, "0", env={"SCENE_SHA256": got}).stdout
    r = _run(check, tsv, "1", env={"SCENE_SHA256": got})
    assert "rc=0" in r.stdout and "FAIL" not in r.stdout, r.stdout


def test_a_nurec_run_records_its_scene_and_checks_its_sequence_by_sha256(tmp_path):
    """A matching sequence gives the sha256 of its sequence.sha256 list."""
    usdz = tmp_path / "last.usdz"
    usdz.write_bytes(b"made-up usdz")
    rec = _func("scripts/run_nurec.sh", "nurec_usdz_record") + '\nnurec_usdz_record "$1" s3://b/runs/x/last.usdz usdz\n'
    want = hashlib.sha256(usdz.read_bytes()).hexdigest()
    assert f"record output s3://b/runs/x/last.usdz usdz sha256:{want}" in _run(rec, usdz).stdout
    seq = tmp_path / "sequence"
    seq.mkdir()
    for name, body in (("d1_t0_d20.json", b"{}"), ("d1_t0_d20.ncore4.zarr.itar", b"store")):
        (seq / name).write_bytes(body)
    lines = "".join(f"{p.name}\t{hashlib.sha256(p.read_bytes()).hexdigest()}\n" for p in sorted(seq.iterdir()))
    (seq / "sequence.sha256").write_text(lines)
    check = _func("scripts/run_nurec.sh", "nurec_sequence_sha256") + '\nnurec_sequence_sha256 "$1"; echo "rc=$?"\n'
    r = _run(check, seq, env={"PATH": PY_PATH})
    assert r.stdout.split() == [hashlib.sha256(lines.encode()).hexdigest(), "rc=0"], r.stdout + r.stderr
    (seq / "d1_t0_d20.json").write_bytes(b"{ }")
    r = _run(check, seq, env={"PATH": PY_PATH})
    assert "is not that of sequence.sha256" in r.stdout and "rc=1" in r.stdout, r.stdout + r.stderr
    (seq / "d1_t0_d20.json").write_bytes(b"{}")
    (seq / "extra.bin").write_bytes(b"x")
    r = _run(check, seq, env={"PATH": PY_PATH})
    assert "the files differ from sequence.sha256" in r.stdout and "rc=1" in r.stdout, r.stdout + r.stderr


def test_a_later_record_with_the_sha256_pins_the_input():
    """A scene recorded before its download and again after: one entry, pinned by the first sha256."""
    sha = "c3" * 32
    uri = "s3://b/runs/stage=nurec/dt=2027-01-15/run_id=r1/output/a/artifacts/last.usdz"
    m = RM.build(
        [
            ["input", uri, "scene_usdz"],
            ["input", uri, "scene_usdz", f"sha256:{sha}"],
            ["input", uri, "scene_usdz", "sha256:" + "d4" * 32],
        ],
        stage="alpasim",
        run_id="r2",
        run_uri="s3://b/runs/x/",
        started=None,
        exit_code=0,
        status=None,
        build_info=None,
        resolve=False,
    )
    assert [(e["uri"], e.get("sha256")) for e in m["inputs"]] == [(uri, sha)]
    assert RM.input_version(m["inputs"][0]) == (f"sha256:{sha}", True)

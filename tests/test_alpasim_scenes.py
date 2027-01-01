"""NVIDIA scenes pinned by artifact UUID and sha256 (scripts/alpasim_scenes.py, run_alpasim.sh).

UUIDs and bytes are made up."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import cfn
from helpers import load_module, run_bash, run_python, write_exe

ROOT = cfn.REPO_ROOT
RUNNER = ROOT / "scripts/run_alpasim.sh"
HELPER = ROOT / "scripts/alpasim_scenes.py"
RM = load_module("run_manifest_scenes", ROOT / "scripts/lineage/run_manifest.py")
U1, U2 = "0a1b2c3d-0000-4000-8000-000000000001", "0a1b2c3d-0000-4000-8000-000000000002"
CATALOGUE = (
    "uuid,clip_id,nre_version_string,path,last_modified,artifact_repository,hf_revision\n"
    f"{U1},clipgt-a,26.1.0-made,sample_set/rel/a/a.usdz,2026-01-01 00:00:00,huggingface,26.01\n"
    f"{U2},clipgt-b,26.1.0-made,sample_set/rel/b/b.usdz,2026-01-01 00:00:00,huggingface,26.01\n"
)


def _cache(tmp: Path) -> Path:
    """A scene cache in the wizard's layout and the run's wizard-config.yaml."""
    cache, work = tmp / "cache", tmp / "work"
    (cache / "all-usdzs").mkdir(parents=True)
    (cache / "scenesets/abc").mkdir(parents=True)
    for u in (U1, U2):
        (cache / "scenesets/abc" / f"{u}.usdz").symlink_to(f"../../all-usdzs/{u}.usdz")
    (tmp / "clip_catalog.csv").write_text(CATALOGUE)
    (work / "tutorial-scene-prep").mkdir(parents=True)
    (work / "tutorial-scene-prep/wizard-config.yaml").write_text(
        "defines:\n  filesystem: /x\nscenes:\n  clip_ids: null\n  suite_ids: null\n"
        f"  scene_cache: {cache}\n  clip_catalog_csvs:\n  - {tmp / 'clip_catalog.csv'}\n"
        "  sceneset_path: scenesets/abc\nservices:\n  renderer:\n    image: x\n"
    )
    return cache


def _prepare(
    tmp: Path, upstream: dict[str, bytes], prep_rc: int = 0
) -> tuple[subprocess.CompletedProcess, list[list[str]]]:
    """Run scene_cache_prepare and record_nvidia_scenes with a stand-in wizard that exits prep_rc (124: timeout)."""
    up = tmp / "upstream"
    up.mkdir(exist_ok=True)
    for u, data in upstream.items():
        (up / f"{u}.usdz").write_bytes(data)
    stub = tmp / "stub"
    stub.mkdir(exist_ok=True)
    write_exe(stub, "python3", f'exec {sys.executable} "$@"\n')
    records = tmp / "records.tsv"
    records.write_text("")
    text = RUNNER.read_text()
    functions = "".join(
        re.search(rf"^{name}\(\) \{{.*?^\}}\n", text, re.S | re.M).group(0)
        for name in ("scene_cache_log", "scene_cache_prepare", "record_nvidia_scenes")
    )
    script = (
        f'set -uo pipefail\nphase() {{ echo "[PHASE] $*"; }}\nsudo() {{ "$@"; }}\n'
        "run_record() { local IFS=$'\\t'; printf '%s\\n' \"$*\" >> \"$RECORDS\"; }\n"
        f"SCENES_PY={HELPER}; SCENES_TSV={tmp / 'scenes.tsv'}; SCENE_DIR={tmp / 'cache'}; WIZ_ARGS=()\n"
        + functions
        # as AlpaSim's dry run, it downloads only the missing files
        + f'scene_prep() {{ for f in {up}/*.usdz; do [ -e "$SCENE_DIR/all-usdzs/${{f##*/}}" ] || '
        f'cp "$f" "$SCENE_DIR/all-usdzs/"; done; return {prep_rc}; }}\n'
        + 'scene_cache_prepare; echo "rc=$?"; record_nvidia_scenes "$SCENES_TSV"\n'
    )
    r = run_bash(
        script,
        cwd=tmp / "work",
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{stub}:/usr/bin:/bin", "RECORDS": str(records)},
    )
    return r, [line.split("\t") for line in records.read_text().splitlines()]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_pair_finds_only_an_artifact_of_the_catalogue(tmp_path):
    (tmp_path / "clip_catalog.csv").write_text(CATALOGUE)
    run = lambda *a: run_python(
        "-I", HELPER, "pair", tmp_path / "clip_catalog.csv", *a, capture_output=True, text=True, timeout=30
    )
    r = run("clipgt-a", U1)
    assert r.returncode == 0 and r.stdout.split() == ["26.1.0-made", "26.01"], r.stderr
    for scene, uuid in (("clipgt-b", U1), ("clipgt-a", "0a1b2c3d-0000-4000-8000-00000000000f")):
        r = run(scene, uuid)
        assert r.returncode == 1 and "data/scenes/clip_catalog.csv" in r.stderr


def test_the_shared_cache_downloads_a_changed_or_unverified_scene_again_and_records_each_scene(tmp_path):
    cache = _cache(tmp_path)
    (cache / "all-usdzs" / f"{U1}.usdz").write_bytes(b"old bytes")  # from before the manifest
    r, records = _prepare(tmp_path, {U1: b"scene a", U2: b"scene b"})
    assert "rc=0" in r.stdout, r.stdout + r.stderr
    assert f"clipgt-a ({U1}) was cached before the manifest: downloading it again" in r.stdout
    assert "clipgt-b" not in r.stdout.split("[PHASE] scenes:")[0]  # downloaded by this preparation: trusted
    assert (cache / "all-usdzs" / f"{U1}.usdz").read_bytes() == b"scene a"
    manifest = json.loads((cache / "manifest.json").read_text())["scenes"]
    assert {u: e["sha256"] for u, e in manifest.items()} == {U1: _sha(b"scene a"), U2: _sha(b"scene b")}
    assert "[PHASE] scenes: 2 NVIDIA scene(s) in run.json with their sha256" in r.stdout
    m = RM.build(
        records,
        stage="alpasim",
        run_id="r1",
        run_uri="s3://b/runs/stage=alpasim/dt=d/run_id=r1/",
        started=None,
        exit_code=0,
        status=None,
        build_info=None,
        resolve=False,
    )
    by = {e["uuid"]: e for e in m["inputs"]}
    a = by[U1]
    assert (a["uri"], a["name"], a["sha256"]) == (
        "hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec/sample_set/rel/a/a.usdz",
        "scene:clipgt-a",
        _sha(b"scene a"),
    )
    assert (a["nre_version_string"], a["hf_revision"]) == ("26.1.0-made", "26.01")
    assert "inputs" not in m["identity"]["unresolved"]
    # the next run: a changed cache file is downloaded again, and the new bytes replace its entry
    (cache / "all-usdzs" / f"{U2}.usdz").write_bytes(b"partial")
    (tmp_path / "upstream" / f"{U2}.usdz").write_bytes(b"scene b, replaced in place")
    r, records = _prepare(tmp_path, {})
    assert "rc=0" in r.stdout, r.stdout + r.stderr
    assert (
        f"clipgt-b ({U2}) has sha256 {_sha(b'partial')[:12]}, not the manifest's {_sha(b'scene b')[:12]}: "
        "downloading it again"
    ) in r.stdout
    assert (
        f"clipgt-b ({U2}) replaced: sha256 {_sha(b'scene b')[:12]} -> {_sha(b'scene b, replaced in place')[:12]}"
        in r.stdout
    )
    assert "clipgt-a" not in r.stdout  # its bytes are the manifest's
    assert {rec[3] for rec in records} == {
        f"sha256:{_sha(b'scene a')}",
        f"sha256:{_sha(b'scene b, replaced in place')}",
    }


def test_a_preparation_that_times_out_keeps_its_downloads(tmp_path):
    """A large scene set then fills the cache over several runs."""
    cache = _cache(tmp_path)
    (cache / "all-usdzs" / f"{U1}.usdz").write_bytes(b"old bytes")  # from before the manifest
    r, _ = _prepare(tmp_path, {U2: b"scene b"}, prep_rc=124)
    assert "rc=1" in r.stdout and (cache / "all-usdzs" / f"{U2}.usdz").exists(), r.stdout + r.stderr
    r, records = _prepare(tmp_path, {U1: b"scene a"})
    assert "rc=0" in r.stdout, r.stdout + r.stderr
    assert f"clipgt-a ({U1}) was cached before the manifest: downloading it again" in r.stdout
    assert "clipgt-b" not in r.stdout.split("[PHASE] scenes:")[0]
    assert {rec[3] for rec in records} == {f"sha256:{_sha(b'scene a')}", f"sha256:{_sha(b'scene b')}"}


def test_a_pinned_artifact_reaches_the_wizard_as_a_one_row_suite(tmp_path):
    """A scene ID alone keeps scenes.clip_ids and warns."""
    text = RUNNER.read_text()
    block = text[text.index('elif [ -n "$SCENE_UUID" ]; then') : text.index('elif [ -n "$SUITE" ]; then')]
    script = (
        f'set -uo pipefail\nphase() {{ echo "[PHASE] $*"; }}\nWIZ_ARGS=()\n'
        f'if false; then :\n{block}fi\nprintf "%s\\n" "${{WIZ_ARGS[@]}}"\n'
    )
    run = lambda env: run_bash(
        script, capture_output=True, text=True, timeout=30, env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), **env}
    )
    r = run({"SCENE_IDS": "clipgt-a", "SCENE_UUID": U1})
    assert r.returncode == 0 and r.stdout.splitlines() == [
        f"scenes.suite_configs=[{{csv_path:'{tmp_path}/pai-scene-suite.csv',t0_offset_us:0}}]",
    ], r.stdout + r.stderr
    assert "clip_ids" not in r.stdout
    assert (tmp_path / "pai-scene-suite.csv").read_text() == f"clip_id,uuid,event_t0_us\nclipgt-a,{U1},AUTO\n"
    r = run({"SCENE_IDS": "clipgt-a,clipgt-b", "SCENE_UUID": ""})
    assert r.stdout.splitlines()[-1] == "scenes.clip_ids=['clipgt-a','clipgt-b']"
    assert "WARNING: SCENE_IDS takes the newest artifact of each scene ID (not reproducible)" in r.stdout


@pytest.mark.parametrize(
    "cpu_decode,wiz_extra,key,warns",
    [
        ("1", "", True, False),  # CPU decode, recorded
        ("0", "", False, True),  # GPU decode stays, with a warning for several scenes
        ("1", "driver.model.image_decode_device=cuda", False, False),  # the operator's own key wins
    ],
)
def test_cpu_decode_is_an_opt_in_flag(tmp_path, cpu_decode, wiz_extra, key, warns):
    records = tmp_path / "records.tsv"
    records.write_text("")
    fn = re.search(r"^driver_decode_args\(\) \{.*?^\}\n", RUNNER.read_text(), re.S | re.M).group(0)
    script = (
        'set -uo pipefail\nphase() { echo "[PHASE] $*"; }\n'
        "run_record() { local IFS=$'\\t'; printf '%s\\n' \"$*\" >> \"$RECORDS\"; }\n"
        + fn
        + "DRIVER=alpamayo1_5 SCENE_IDS=clipgt-a,clipgt-b SUITE= PLUGIN=0 CPU_DECODE=$1 WIZ_EXTRA=$2\n"
        + 'driver_decode_args; printf "args=%s\\n" "${DECODE_ARGS[*]+${DECODE_ARGS[*]}}"\n'
    )
    r = run_bash(
        script,
        cpu_decode,
        wiz_extra,
        capture_output=True,
        text=True,
        timeout=30,
        env={"PATH": "/usr/bin:/bin", "RECORDS": str(records)},
    )
    assert r.returncode == 0, r.stderr
    assert f"args={'driver.model.image_decode_device=cpu' if key else ''}\n" in r.stdout
    assert ("param\timage_decode_device\tcpu" in records.read_text()) == key
    assert ("WARNING" in r.stdout and "--cpu-decode" in r.stdout) == warns


def test_the_runner_echo_leaves_out_the_drivers_reasoning_text():
    """R-CONF: alpasim.log (pai runs logs) drops a driver's reasoning line and its wrapped lines. wizard-output.log
    keeps them."""
    prog = re.search(r"^NO_REASONING_AWK='(.*?)'$", RUNNER.read_text(), re.S | re.M).group(1)
    lines = [
        "driver-0-1  | [2026-01-01 12:00:00,123][d][INFO] - Alpamayo15Model Chain-of-Causation: slow",
        "driver-0-1  | down: a pedestrian crosses",
        "driver-0-1  | [2026-01-01 12:00:00,200][d][INFO] - Closing session",
        "runtime-0-1 | 08:00:01.000 INFO: done",
    ]
    r = subprocess.run(["awk", prog], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and r.stdout.splitlines() == lines[2:], r.stdout + r.stderr

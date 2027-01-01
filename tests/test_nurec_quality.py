"""The NuRec step check and quality phase (scripts/nurec_quality.py, scripts/run_nurec.sh). A run without a step
source is unknown, never a false short. The helper reads YAML without PyYAML: the NuRec run image has none."""

from __future__ import annotations

import json
import re
import shutil
import sys

import pytest

import cfn
from helpers import RUN_GPU, code_only, fake_aws_cli, load_module, run_bash, write_exe
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
nq = load_module("nurec_quality", ROOT / "scripts/nurec_quality.py")
# config/parsed.yaml with traps: only the scalars directly under a section count.
SETTINGS = """\
mode: train
trainer:
  devices:
  - 0
  max_epochs: 1
  world_size: 1
  callbacks:
    max_epochs: 99
dataset:
  note: "a long value that the dump folds
    n_samples_per_epoch: 5"
  n_samples_per_epoch: 30000
checkpoint:
  every_n_train_steps: 10000
logger:
  trainer:
    max_epochs: 50
"""


def _run(tmp_path, files, settings=SETTINGS):
    """An NRE run folder with config/parsed.yaml and these empty files."""
    run = tmp_path / "out/nre-run"
    for rel in files:
        (run / rel).parent.mkdir(parents=True, exist_ok=True)
        (run / rel).write_bytes(b"")
    if settings is not None:
        (run / "config").mkdir(parents=True, exist_ok=True)
        (run / "config/parsed.yaml").write_text(settings)
    return run


@pytest.mark.parametrize(
    "files,settings,want",
    [
        (
            ["artifacts/last.usdz", "artifacts/010000.usdz", "artifacts/020000.usdz", "artifacts/030000.usdz"],
            SETTINGS,
            ("complete", 30000, "artifacts", ["artifacts/010000.usdz", "artifacts/020000.usdz"]),
        ),
        (
            ["artifacts/last.usdz", "artifacts/010000.usdz", "artifacts/015000.usdz"],
            SETTINGS,
            ("short", 15000, "artifacts", ["artifacts/010000.usdz"]),
        ),
        (["artifacts/last.usdz", "checkpoints/last.ckpt"], SETTINGS, ("unknown", None, "none", [])),
        # the kept checkpoint can be the best one, not the last: below the length it proves nothing
        (
            ["artifacts/last.usdz", "checkpoints/epoch=0-step=20000.ckpt"],
            SETTINGS,
            ("unknown", 20000, "checkpoints", []),
        ),
        (["artifacts/last.usdz", "artifacts/015000.usdz"], None, ("unknown", 15000, "artifacts", [])),
    ],
)
def test_steps_compares_the_length_of_the_settings_with_the_step_reached(tmp_path, monkeypatch, files, settings, want):
    monkeypatch.setitem(sys.modules, "yaml", None)  # as in the NuRec run image
    facts = nq.steps(str(_run(tmp_path, files, settings)))
    assert (facts["state"], facts["reached"], facts["source"], facts["drop"]) == want, facts
    assert facts["expected"] == (30000 if settings else None)
    assert facts["interval"] == (10000 if settings else None)
    assert bool(facts["why"]) == (facts["state"] == "unknown"), facts


def _sandbox(tmp_path):
    """The fake aws CLI, and sudo and timeout stubs first on PATH."""
    env, s3, _ = fake_aws_cli(tmp_path)
    (s3 / "gpu-bucket/code/scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/nurec_quality.py", s3 / "gpu-bucket/code/scripts/nurec_quality.py")
    stub = tmp_path / "stub"
    stub.mkdir()
    write_exe(stub, "sudo", 'exec "$@"\n')
    write_exe(stub, "timeout", 'shift; exec "$@"\n')
    return {**env, "PATH": f"{stub}:{env['PATH']}"}, s3, stub


def _function(name: str) -> str:
    """The shell function `name` of scripts/run_nurec.sh."""
    return re.search(rf"^{name}\(\) \{{.*?^\}}", (ROOT / "scripts/run_nurec.sh").read_text(), re.S | re.M).group(0)


def _glue(tmp_path, files, resumed=""):
    """nurec_steps of run_nurec.sh on a run folder of these files."""
    env, _, stub = _sandbox(tmp_path)
    run = _run(tmp_path, files)
    calls, records = tmp_path / "docker.log", tmp_path / "records.log"
    func = _function("nurec_steps")
    write_exe(
        stub,
        "docker",
        'echo "$*" >> "$CALLS"\nwhile [ $# -gt 0 ]; do\n'
        '  case "$1" in -v) case "$2" in *:/opt/pai:ro) c=${2%%:*} ;; *:/workdir/run:ro) r=${2%%:*} ;; esac; shift ;; esac\n'
        '  shift\ndone\nexec "$PY" -I "$c/nurec_quality.py" steps --run "$r"\n',
    )
    script = (
        'run_record() { echo "record $*" >> "$RECORDS"; }; phase() { echo "phase $*"; }; NUREC_RUN_IMAGE=nurec-run@x\n'
        f'{func}\nWORK=$1 BUCKET=gpu-bucket STEPS_STATE=unknown STEPS_EXPECTED="" STEPS_REACHED=""\n'
        "TRAIN_RESUMED_FROM=$3\n"
        'nurec_steps "$2"; echo "state=$STEPS_STATE reached=$STEPS_REACHED expected=$STEPS_EXPECTED"\n'
    )
    r = run_bash(
        script,
        tmp_path / "work",
        run,
        resumed,
        capture_output=True,
        text=True,
        timeout=60,
        env={**env, "CALLS": str(calls), "PY": sys.executable, "RECORDS": str(records)},
    )
    return run, r.stdout + r.stderr, calls.read_text().splitlines(), records.read_text().splitlines()


def test_a_failed_resumed_training_starts_again_from_the_start(tmp_path):
    env, s3, stub = _sandbox(tmp_path)
    calls, out, work = tmp_path / "docker.log", tmp_path / "out", tmp_path / "work"
    (out / "run1/checkpoints").mkdir(parents=True)
    (out / "run1/checkpoints/last.ckpt").write_bytes(b"old")
    work.mkdir()
    (work / "train.log").write_text("the failed training")
    docker = 'echo "$* files=$(ls "$OUT" | wc -l | tr -d " ")" >> "$CALLS"; echo trained; exit "$DRC"\n'
    write_exe(stub, "docker", docker)
    script = (
        'phase() { echo "phase $*"; }; run_record() { echo "record $*"; }\n'
        'resume_saver_start() { echo "saver $1"; }; resume_saver_stop() { echo "saver stop"; }\n'
        f"{_function('nurec_train')}\n{_function('nurec_train_again')}\n"
        "DS=ds NUREC_RUN_IMAGE=img NRE_CONFIG=c MANIFEST=m CAMERAS=a LIDAR=l EPOCHS=3 S3=s3://gpu-bucket/run1\n"
        "RUN_ID=run1 TRAIN_RESUMED_FROM=checkpoints/last.ckpt CKPT_ARGS=(logger.run_id=run1 resume=auto)\n"
        'nurec_train_again; echo "rc=$? from=[$TRAIN_RESUMED_FROM]"\n'
    )
    for rc in ("0", "3"):
        r = run_bash(
            script,
            capture_output=True,
            text=True,
            timeout=60,
            env={**env, "CALLS": str(calls), "OUT": str(out), "WORK": str(work), "DRC": rc},
        )
        assert f"rc={rc} from=[]" in r.stdout and f"saver {out}/run1" in r.stdout, r.stdout + r.stderr
    first = calls.read_text().splitlines()[0]
    assert "logger.run_id=run1" in first and "resume=auto" not in first and first.endswith("files=0"), first
    assert list(s3.rglob("train-resumed.log")), "the failed log is kept"


def test_the_runner_glue_records_the_steps_and_uploads_only_the_newest_numbered_usdz(tmp_path):
    """STEPS_STATE=short ends the run INCOMPLETE."""
    run, out, calls, records = _glue(
        tmp_path, ["artifacts/last.usdz", "artifacts/005000.usdz", "artifacts/010000.usdz"]
    )
    assert "state=short reached=10000 expected=30000" in out, out
    (docker,) = calls
    assert docker.startswith("run --rm --network none --entrypoint python3 ") and docker.count(":ro ") == 2, docker
    assert sorted(p.name for p in (run / "artifacts").iterdir()) == ["010000.usdz", "last.usdz"]
    assert records == [
        "record param ckpt_interval_steps 10000",
        "record param train_steps_state short",
        "record param train_steps_expected 30000",
        "record param train_steps_reached 10000",
        "record param artifacts_numbered 2",
    ]


def test_an_unknown_after_a_resume_warns_with_its_cause_and_the_restored_checkpoint(tmp_path):
    """A resume that stops before its next checkpoint has only the restored one, below the length."""
    ckpt = "checkpoints/epoch=0-step=20000.ckpt"
    _, out, _, records = _glue(tmp_path, ["artifacts/last.usdz", ckpt], resumed=ckpt)
    assert "state=unknown reached=20000 expected=30000" in out, out
    (warning,) = [line for line in out.splitlines() if line.startswith("phase WARNING")]
    assert "only a checkpoint below the length" in warning and f"resumed from {ckpt}" in warning, warning
    assert "record param train_steps_state unknown" in records


# --- The reconstruction quality: metrics.yaml to quality.json ---------------------------------------------------
# Made-up files in the documented shapes. The shape at the pinned NuRec commit is checked only after deployment.
METRICS_5 = """\
schema_version: 5
program_version: 26.04.0
run_info:
  mode: val
aggregated_metrics:
  test/psnr:
    value: 27.25
    aggregation_method: mean
  test/psnr_min:
    value: 25.5
  test/psnr_max:
    value: 29.0
  test/psnr_std:
    value: 1.75
  test/ssim:
    value: .nan
    aggregation_method: mean
  test/cpsnr:
    value: 30.0
metrics:
  per_sequence:
    seq-1:
      per_camera:
        camera_front_wide_120fov:
          timestamps_us:
          - 1000
          - 2000
          test/psnr:
          - 25.5
          - 29.0
          test/ssim:
          - 0.8125
          - .nan
"""
METRICS_2 = """\
schema_version: 2
aggregated_metrics:
  test/psnr: 26.0
metrics:
  per_sequence:
    seq-1:
      per_camera:
        camera_front_wide_120fov:
        - frame:
            timestamp_us: 1000
          test/psnr: 26.5
          test/lpips: 0.25
        - frame:
            timestamp_us: 2000
          test/psnr: .inf
          test/lpips: 0.375
        camera_cross_left_120fov:
        - test/psnr: 25.5
"""


def test_quality_reads_schema_2_and_5_and_leaves_out_non_finite_values(tmp_path, monkeypatch, capsys):
    """NVIDIA's aggregate counts only when it is a mean, else the frame statistics do. Printed lines hold no value."""
    monkeypatch.setitem(sys.modules, "yaml", None)
    m5, m2 = tmp_path / "m5.yaml", tmp_path / "m2.yaml"
    m5.write_text(METRICS_5)
    m2.write_text(METRICS_2)
    got = nq.quality(str(m5), ["camera_front_wide_120fov"], "ab" * 20, "output/nre-run/val/metrics.yaml")
    assert got["state"] == "measured", got
    d = got["doc"]
    assert d["aggregated"] == {
        "psnr_db": {"mean": 27.25, "min": 25.5, "max": 29.0, "std": 1.75},
        "ssim": {"mean": 0.8125, "min": 0.8125, "max": 0.8125, "std": 0.0},
    }
    assert d["per_frame"] == [
        {"camera": "camera_front_wide_120fov", "t_us": 1000, "psnr_db": 25.5, "ssim": 0.8125},
        {"camera": "camera_front_wide_120fov", "t_us": 2000, "psnr_db": 29.0},
    ]
    assert (d["schema_version"], d["frames"], d["nurec_ref"][:12], d["program_version"]) == (
        5,
        2,
        "abababababab",
        "26.04.0",
    )
    d = nq.quality(str(m2), [])["doc"]
    assert d["aggregated"] == {
        "psnr_db": {"mean": 26.0},
        "lpips": {"mean": 0.3125, "min": 0.25, "max": 0.375, "std": 0.0625},
    }
    assert [(f["camera"], f["t_us"], "psnr_db" in f) for f in d["per_frame"]] == [
        ("camera_front_wide_120fov", 1000, True),
        ("camera_front_wide_120fov", 2000, False),
        ("camera_cross_left_120fov", None, True),
    ]
    assert d["cameras"] == ["camera_cross_left_120fov", "camera_front_wide_120fov"]
    assert nq.quality(str(tmp_path / "none.yaml"), [])["state"] == "absent"
    m5.write_text(METRICS_5.replace("schema_version: 5", "schema_version: 3"))
    assert nq.quality(str(m5), [])["state"] == "failed"
    out = tmp_path / "quality.json"
    assert nq.main(["quality", "--metrics", str(m2), "--out", str(out)]) == 0
    lines = capsys.readouterr().out
    assert lines.splitlines()[:3] == ["state=measured", "frames=3", "measures=psnr_db,lpips"], lines
    assert not re.search(r"\d\.\d", lines) and json.loads(out.read_text())["frames"] == 3


# The per-measure shape. The class list (test/cpsnr/<class>) comes first in key order.
METRICS_NRE = """\
schema_version: 2
aggregated_metrics:
  test/psnr: 28.0
metrics:
  per_sequence:
    seq-1:
      per_camera:
        camera_front:
          test/cpsnr/traffic light:
          - name: test/cpsnr/traffic light
            timestamp_us_begin: 1000
            timestamp_us_end: 1000
            unique_frame_idx: 0
            value: 31.0
          test/lpips:
          - name: test/lpips
            timestamp_us_begin: 1000
            timestamp_us_end: 1000
            unique_frame_idx: 0
            value: 0.25
          - name: test/lpips
            timestamp_us_begin: 4000
            timestamp_us_end: 4000
            unique_frame_idx: 3
            value: 0.375
          test/psnr:
          - name: test/psnr
            timestamp_us_begin: 1000
            timestamp_us_end: 1000
            unique_frame_idx: 0
            value: 27.5
          - name: test/psnr
            timestamp_us_begin: 4000
            timestamp_us_end: 4000
            unique_frame_idx: 3
            value: 28.5
"""


def test_quality_reads_the_per_measure_lists(tmp_path, monkeypatch):
    """Items merge into frames by frame index, at their exposure end. The class lists are not frames."""
    monkeypatch.setitem(sys.modules, "yaml", None)
    m = tmp_path / "m.yaml"
    m.write_text(METRICS_NRE)
    d = nq.quality(str(m), ["camera_front"])["doc"]
    assert d["frames"] == 2 and d["per_frame"] == [
        {"camera": "camera_front", "t_us": 1000, "psnr_db": 27.5, "lpips": 0.25},
        {"camera": "camera_front", "t_us": 4000, "psnr_db": 28.5, "lpips": 0.375},
    ]
    assert d["aggregated"]["psnr_db"] == {"mean": 28.0} and d["aggregated"]["lpips"]["mean"] == 0.3125


def _quality_glue(tmp_path, trained="1", val_rc="0", metrics=METRICS_5, val_cameras=True):
    """nurec_quality of run_nurec.sh. The stub's validation writes `metrics` and prints a value."""
    env, s3, stub = _sandbox(tmp_path)
    settings = (
        SETTINGS.replace("dataset:\n", "dataset:\n  val_camera_ids: null\n" if val_cameras else "dataset:\n")
        + "system:\n  test:\n    metrics:\n      ssim:\n        enabled: false\n"
    )
    run = _run(tmp_path, ["artifacts/last.usdz", "checkpoints/last.ckpt"], settings)
    calls, records = tmp_path / "docker.log", tmp_path / "records.log"
    write_exe(
        stub,
        "docker",
        """\
        import os, sys
        argv = sys.argv[1:]
        with open(os.environ["CALLS"], "a") as f:
            f.write(" ".join(argv) + "\\n")
        mounts, i = [], 0
        while i < len(argv) and argv[i] != "nurec-run@x":
            if argv[i] == "-v":
                host, ctr = argv[i + 1].split(":")[:2]
                mounts.append((ctr, host))
                i += 1
            i += 1
        def host(a):
            for ctr, h in mounts:
                a = a.replace(ctr, h)
            return a
        args = [host(a) for a in argv[i + 1:]]
        if "--entrypoint" in argv:   # the helper, with the image's python3
            os.execv(sys.executable, [sys.executable, *args])
        run = next(a for a in args if a.startswith("--config-name=")).split("=", 1)[1].rsplit("/config/", 1)[0]
        os.makedirs(run + "/val", exist_ok=True)
        with open(run + "/val/metrics.yaml", "w") as f:
            f.write(os.environ["METRICS"])
        print("Validation: test/psnr=27.25")
        sys.exit(int(os.environ["VAL_RC"]))
        """,
        shebang=f"#!{sys.executable}\n",
    )
    func = _function("nurec_quality")
    script = (
        'run_record() { echo "record $*" >> "$RECORDS"; }; phase() { echo "phase $*"; }\n'
        f"NUREC_RUN_IMAGE=nurec-run@x NUREC_SRC_REF={'ab' * 20}\n"
        f"{func}\nWORK=$1 OUT=$2 DS=$1/dataset BUCKET=gpu-bucket S3=s3://gpu-bucket/runs/stage=nurec/r1\n"
        "CAMERAS=camera_front_wide_120fov,camera_cross_left_120fov QUALITY_MIN=30 TRAINED_HERE=$4\n"
        'nurec_quality "$3"\n'
    )
    r = run_bash(
        script,
        tmp_path / "work",
        run.parent,
        run,
        trained,
        capture_output=True,
        text=True,
        timeout=60,
        env={**env, "CALLS": str(calls), "RECORDS": str(records), "METRICS": metrics, "VAL_RC": val_rc},
    )
    return (
        r.stdout + r.stderr,
        calls.read_text().splitlines() if calls.exists() else [],
        records.read_text().splitlines() if records.exists() else [],
        s3 / "gpu-bucket/runs/stage=nurec/r1",
    )


def test_the_quality_phase_keeps_its_values_out_of_the_log_and_run_json(tmp_path):
    """The validation gets only the overrides that the settings have. Its own output goes to quality.log."""
    out, calls, records, s3 = _quality_glue(tmp_path)
    has, val, helper = calls
    assert has.startswith("run --rm --network none --entrypoint python3 ") and has.count(":ro ") == 2, has
    assert "mode=val" in val and "out_dir=/workdir/output" in val, val
    # parsed.yaml has no defaults list, so a group override such as logger=… fails: the environment quiets the logger
    assert "logger=" not in val and "-e WANDB_MODE=disabled " in val, val
    assert "dataset.val_camera_ids=[camera_front_wide_120fov,camera_cross_left_120fov]" in val, val
    assert "system.test.metrics.ssim.enabled=true" in val and "lpips" not in val, val
    assert helper.startswith("run --rm --network none --entrypoint python3 ") and helper.count(":ro ") == 2, helper
    assert records == [
        "record param recon_quality measured",
        "record output s3://gpu-bucket/runs/stage=nurec/r1/quality.json quality",
        "record param recon_quality_frames 2",
        "record param recon_quality_measures psnr_db,ssim",
    ]
    assert json.loads((s3 / "quality.json").read_text())["aggregated"]["psnr_db"]["mean"] == 27.25
    assert "27.25" in (s3 / "quality.log").read_text()
    assert not re.search(r"\d\.\d", out.replace("26.04", "")), out
    assert "phase quality: measured (2 frame(s); psnr_db,ssim;" in out, out


@pytest.mark.parametrize(
    "trained,val_rc,want,docker_calls", [("0", "0", "skipped_restored", 0), ("1", "1", "failed", 2)]
)
def test_a_restored_attempt_skips_the_quality_phase_and_a_failed_one_only_warns(
    tmp_path, trained, val_rc, want, docker_calls
):
    """A restored attempt does not validate: it would load a checkpoint that it did not write. A failed validation
    leaves the reconstruction standing."""
    out, calls, records, s3 = _quality_glue(tmp_path, trained, val_rc)
    assert records == [f"record param recon_quality {want}"] and len(calls) == docker_calls, (records, calls)
    assert not (s3 / "quality.json").exists()
    assert ("phase WARNING: quality: failed: the validation exited 1 (quality.log)" in out) == (want == "failed"), out


def test_a_rejected_metrics_yaml_is_kept_and_cameras_that_were_not_validated_are_not_named(tmp_path):
    """The kept file's key names show what to change in the helper. Without dataset.val_camera_ids the settings
    choose the cameras."""
    out, calls, records, _ = _quality_glue(
        tmp_path, metrics=METRICS_5.replace("schema_version: 5", "schema_version: 4"), val_cameras=False
    )
    _, val, helper = calls
    assert "val_camera_ids" not in val and "--cameras" not in helper, (val, helper)
    assert records == ["record param recon_quality failed"], records
    assert "phase WARNING: quality: failed: metrics.yaml has no schema_version 2 or 5" in out, out
    syncs = [c for c in (tmp_path / "aws.log").read_text().splitlines() if c.startswith("s3 sync ")]
    assert syncs == [
        f"s3 sync {tmp_path}/out/nre-run/val/ s3://gpu-bucket/runs/stage=nurec/r1/quality/val/ "
        "--only-show-errors --no-follow-symlinks"
    ], syncs


def test_the_quality_minutes_are_in_the_billing_guard_and_the_waits():
    """The quality phase runs on every NuRec run, so each time limit adds its minutes."""
    q, ud = S.NUREC_QUALITY_MIN, S.STAGES["nurec"]["ud_guard_min"]
    runner = code_only((ROOT / "scripts/run_nurec.sh").read_text())
    assert re.findall(r"^QUALITY_MIN=(\d+)$", runner, re.M) == [str(q)], "the runner's quality timeout"
    guard = r"\bGUARD_MIN=\$\(\([^)]*\+ HARVEST \* \$\{HARVEST_TIMEOUT%m\} [^)]*\+ QUALITY_MIN \)\)"
    assert re.search(guard, runner), "the runner's billing guard adds the harvest and quality minutes"
    arm = code_only(RUN_GPU.read_text()).split('[ "$JOB" = nurec ]; then', 1)[1].split("\nelif ", 1)[0]
    wait = r"\bWAIT_EXTRA_MIN=\$\(\([^)]*\$\{HARVEST:-0\} \* \$\{HT%m\} \+ (\d+) \)\)"
    assert re.findall(wait, arm) == [str(q)], "the follow's wait of bin/run-gpu.sh adds the harvest and quality minutes"
    assert S.guard_minutes("nurec", {}) == (ud, ud + S.WAIT_MARGIN_MIN + q)
    assert S.max_wait_min("nurec") == ud + S.WAIT_MARGIN_MIN + 30 + S.MAX_HARVEST_MIN + q

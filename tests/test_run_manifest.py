"""Per-run lineage records (scripts/lineage/run_manifest.*), the Lineage builder, and the CDK wiring of Stage 3a -> 3b
and of the clips to the GPU side. Offline: a fake `aws` CLI for the shell helper, an in-memory S3 for the builder.
"""

from __future__ import annotations

import csv
import datetime as dt
import graphlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

import cfn
from helpers import CLI_FILES, build_wheel, code_only, fake_aws_cli, load_module, pins_env, write_exe, write_pins_env
from runners import HELPERS, RUNNERS
from stacks import layout
from stacks.sfn_runner.stages import STAGES

ROOT = cfn.REPO_ROOT

rm = load_module("run_manifest", ROOT / "scripts/lineage/run_manifest.py")
bl = load_module("build_lineage", ROOT / "containers/lineage/build_lineage.py")
AB = load_module("alpasim_batch_lineage", ROOT / "scripts/alpasim_batch.py")
TR = load_module("track", ROOT / "scripts/track.py")


@pytest.fixture()
def fake_env(tmp_path):
    aws_env, s3, log = fake_aws_cli(tmp_path)
    lib = s3 / "gpu-bucket" / "code/scripts" / "lineage"
    lib.mkdir(parents=True)
    shutil.copy(ROOT / "scripts/lineage/run_manifest.py", lib)
    shutil.copy(ROOT / "scripts/lineage/run_manifest.sh", lib)
    (lib / "_build.json").write_text(json.dumps({"git_sha": "abc123", "git_dirty": False}))
    clips = s3 / "gpu-bucket" / "clips" / "drive001" / "cam"
    clips.mkdir(parents=True)
    (clips / "clip_0000.mp4").write_bytes(b"video")
    nurec = (
        s3 / "gpu-bucket" / "runs" / "stage=nurec" / "dt=2027-01-15" / "run_id=01mcc5rm000000000000000008" / "output"
    )
    nurec.mkdir(parents=True)
    (nurec / "last.usdz").write_bytes(b"usdz")
    env = {
        **aws_env,
        "HOME": str(tmp_path),
        "AWS_EC2_METADATA_DISABLED": "true",
        "RUN_MANIFEST_DIR": str(tmp_path / "rm"),
    }
    return env, s3, log


def _bash(script: str, env: dict, *args) -> subprocess.CompletedProcess:
    """Run the snippet as a script file, as a runner does. Values go as arguments, never into the snippet."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "snippet.sh"
        path.write_text(script)
        return subprocess.run(
            ["bash", str(path), *map(str, args)], env=env, capture_output=True, text=True, timeout=120
        )


RUNNER_SNIPPET = r"""
set -uo pipefail
BUCKET=gpu-bucket RUN_ID=i-0123 S3=s3://gpu-bucket/runs/alpasim/i-0123
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/rm-test-$$.sh --quiet 2>/dev/null && . /tmp/rm-test-$$.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin alpasim "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
trap 'RC_EXIT=$?; run_manifest_finish "$RC_EXIT"; rm -f /tmp/rm-test-$$.sh' EXIT
run_record input s3://gpu-bucket/clips/drive001/cam/clip_0000.mp4 clip
run_record input s3://gpu-bucket/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm000000000000000008/output/last.usdz scene_usdz
run_record input "hf://datasets/nvidia/X/clips/c1/" clip:c1 deadbeef
run_record model nvidia/Alpamayo-1.5-10B "" hf
run_record input s3://gpu-bucket/clips/listed.mp4 pre "" "" '{"resolved":true,"etag":"pre-etag","size":7}'
run_record code alpasim https://github.com/NVlabs/alpasim f00d
run_record param driver $'alpamayo1_5\twith tab'
run_record mark "setup"
mkdir -p "$FAKE_S3/gpu-bucket/runs/alpasim/i-0123/aggregate"; echo x > "$FAKE_S3/gpu-bucket/runs/alpasim/i-0123/aggregate/m.json"
mkdir -p "$FAKE_S3/gpu-bucket/runs/alpasim/i-0123/resume"; echo x > "$FAKE_S3/gpu-bucket/runs/alpasim/i-0123/resume/state.json"
run_record output "$S3/aggregate/" aggregate
exit 3
"""


def test_runner_snippet_writes_run_json(fake_env):
    env, s3, log = fake_env
    r = _bash(RUNNER_SNIPPET, env)
    assert r.returncode == 3, r.stderr + r.stdout
    out = s3 / "gpu-bucket/runs/alpasim/i-0123/run.json"
    assert out.is_file(), r.stdout + r.stderr
    m = json.loads(out.read_text())
    assert rm.validate(m) == []
    assert (m["stage"], m["run_id"], m["status"], m["exit_code"]) == ("alpasim", "i-0123", "FAILED", 3)
    assert m["code"]["git_sha"] == "abc123" and m["code"]["components"][0]["git_sha"] == "f00d"
    clip = next(e for e in m["inputs"] if e["name"] == "clip")
    assert clip["resolved"] and clip["etag"] and clip["version_id"] == "v-clip_0000.mp4" and clip["size"] == 5
    assert clip["resolved_at"] == "record"  # the version read at record time, not at exit
    pre = next(e for e in m["inputs"] if e["name"] == "pre")  # listed by the runner: no second lookup
    assert (pre["etag"], pre["size"], pre["resolved_at"]) == ("pre-etag", 7, "record")
    assert not [l for l in log.read_text().splitlines() if "listed.mp4" in l]
    hf = next(e for e in m["inputs"] if e["uri"].startswith("hf://"))
    assert hf["revision"] == "deadbeef" and "etag" not in hf
    # the NuRec USDZ input makes that run the parent (NUREC_RUN -> AlpaSim)
    assert m["parents"] == [
        {
            "stage": "nurec",
            "run_id": "01mcc5rm000000000000000008",
            "run_uri": "s3://gpu-bucket/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm000000000000000008/",
        }
    ]
    assert m["params"]["driver"] == "alpamayo1_5 with tab"
    assert [t["phase"] for t in m["timings"]] == ["setup"]
    agg = next(e for e in m["outputs"] if e["name"] == "aggregate")
    assert [o["key"] for o in agg["objects"]] == ["runs/alpasim/i-0123/aggregate/m.json"]
    own = next(e for e in m["outputs"] if e["name"] == "run_prefix")
    assert own["object_count"] == 0, own  # aggregate/ is already listed; run.json and resume/ are never listed
    assert m["models"] == [
        {"name": "nvidia/Alpamayo-1.5-10B", "revision": None, "source": "hf", "revision_source": None}
    ]


def test_run_json_records_the_gpus_and_phase_durations(fake_env):
    """[N/A] and a cut-off line are no valid samples. The sampler is not a runner job, so a bare `wait` returns while
    it runs. A phase lasts until the next one starts."""
    env, s3, _ = fake_env
    write_exe(
        Path(env["PATH"].split(":")[0]),
        "nvidia-smi",
        f"""\
        [ "$1" = "--query-gpu={rm.GPU_QUERY}" ] || exit 1
        printf '%s\\n' '0, GPU-aaa, NVIDIA L40S, 46068, 1000' '1, GPU-bbb, NVIDIA L40S, 46068, 200' \\
          '0, GPU-aaa, NVIDIA L40S, 46068, 4000' '1, GPU-bbb, NVIDIA L40S, 46068, [N/A]' '0, GPU-aaa, NVIDIA L4'
        sleep 60
        """,
    )
    script = RUNNER_SNIPPET.replace(
        "exit 3",
        r"""run_record mark "train"
for _ in $(seq 100); do [ "$(wc -l < "$RUN_MANIFEST_DIR/gpu-samples.csv")" -ge 5 ] 2>/dev/null && break; sleep 0.1; done
wait
exit 3""",
    )
    t0 = time.monotonic()
    r = _bash(script, env)
    assert r.returncode == 3 and time.monotonic() - t0 < 30, r.stderr + r.stdout
    m = json.loads((s3 / "gpu-bucket/runs/alpasim/i-0123/run.json").read_text())
    assert m["compute"]["gpus"] == [
        {
            "index": 0,
            "uuid": "GPU-aaa",
            "name": "NVIDIA L40S",
            "memory_total_mib": 46068,
            "peak_memory_used_mib": 4000,
            "samples": 2,
        },
        {
            "index": 1,
            "uuid": "GPU-bbb",
            "name": "NVIDIA L40S",
            "memory_total_mib": 46068,
            "peak_memory_used_mib": 200,
            "samples": 1,
        },
    ]
    assert m["compute"]["gpu_sampling"] == {"source": "nvidia-smi", "interval_s": 1, "peak": "sampled lower bound"}
    assert [t["phase"] for t in m["timings"]] == ["setup", "train"]
    for t, end in zip(m["timings"], [t["at"] for t in m["timings"][1:]] + [m["finished"]]):
        assert t["duration_s"] == (rm._parse_time(end) - rm._parse_time(t["at"])).total_seconds()
    assert rm.gpu_summary(None, None) == {
        "gpus": [],
        "gpu_sampling": {"source": None, "reason": "nvidia-smi not found"},
    }
    assert rm.gpu_summary("No devices were found\n", 1)["gpus"] == []


def test_the_helper_runs_its_code_only_from_a_private_folder(tmp_path):
    """Another user of a shared HyperPod node could make a guessable /tmp path first. A linked folder is replaced."""
    lib = ROOT / "scripts/lineage/run_manifest.sh"
    env = {"PATH": os.environ["PATH"], "TMPDIR": str(tmp_path)}
    r = _bash('. "$1"; echo "$RUN_MANIFEST_DIR"', env, lib)
    d = Path(r.stdout.strip())
    assert d.parent == tmp_path and d.name.startswith("run-manifest.") and (d.stat().st_mode & 0o777) == 0o700
    (tmp_path / "planted").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "planted")
    r = _bash(
        '. "$1"; RUN_MANIFEST_DIR="$2/link"; run_manifest_begin x r s3://b/x ""; echo "$RUN_MANIFEST_DIR"',
        env,
        lib,
        tmp_path,
    )
    assert "not a folder of this user" in r.stdout and Path(r.stdout.splitlines()[-1]).parent == tmp_path
    assert not (tmp_path / "planted/records.tsv").exists()
    # no private folder: the start stops before its work
    env = {**env, "TMPDIR": str(tmp_path / "missing"), "PAI_NO_SHUTDOWN": "1"}
    r = _bash('. "$1"; run_manifest_begin x r s3://b/x s3://b/code/scripts/lineage; echo WORK', env, lib)
    assert r.returncode == 1 and "cannot make a private folder" in r.stdout and "WORK" not in r.stdout


def test_runner_continues_when_the_helper_is_missing(fake_env):
    env, s3, _ = fake_env
    shutil.rmtree(s3 / "gpu-bucket/code/scripts")
    r = _bash(RUNNER_SNIPPET, env)
    assert r.returncode == 3, r.stderr
    assert not (s3 / "gpu-bucket/runs/alpasim/i-0123/run.json").exists()


def test_finish_runs_once_and_status_override(fake_env):
    env, s3, log = fake_env
    script = RUNNER_SNIPPET.replace(
        "exit 3", "RUN_STATUS=INCOMPLETE run_manifest_finish 0; run_manifest_finish 5; exit 0"
    )
    r = _bash(script, env)
    assert r.returncode == 0, r.stderr
    m = json.loads((s3 / "gpu-bucket/runs/alpasim/i-0123/run.json").read_text())
    assert (m["status"], m["exit_code"]) == ("INCOMPLETE", 0)
    uploads = [l for l in log.read_text().splitlines() if l.startswith("s3 cp") and l.split()[3].endswith("/run.json")]
    assert len(uploads) == 1, uploads


RC = load_module("run_catalog_manifest", ROOT / "scripts/run_catalog.py")
STATUS_SNIPPET = r"""
set -uo pipefail
BUCKET=gpu-bucket S3=s3://gpu-bucket/${RUN_PREFIX%/}
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" "$HOME/rm.sh" --quiet && . "$HOME/rm.sh" || exit 9
run_manifest_begin alpasim "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
trap 'RC_EXIT=$?; run_manifest_finish "$RC_EXIT"' EXIT
exit "$RC"
"""


def test_an_attempt_claims_the_status_record_and_finishes_with_run_json_once(fake_env):
    """A Batch stop (SIGTERM) records "interrupted" and no run.json, and Batch's retry claims the run again."""
    env, s3, log = fake_env
    for f in ("scripts/run_catalog.py", "stacks/layout.py"):
        shutil.copy(ROOT / f, s3 / "gpu-bucket/code/scripts" / Path(f).name)
    (s3 / "gpu-bucket/code/scripts/catalog.env").write_text(
        "PAI_CATALOG_BUCKET='lake'\nPAI_CATALOG_REGION='us-east-2'\n"
    )
    rid = layout.new_run_id()
    reg = RC.register_record(
        rid,
        stage="alpasim",
        job="alpasim",
        region="us-west-2",
        launcher="bin/pipeline-run.sh",
        command="launch alpasim",
        backend="sfn-batch",
        wait_min=60,
    )
    key = s3 / "lake" / layout.status_key("alpasim", rid)
    key.parent.mkdir(parents=True)
    key.write_text(json.dumps(RC.status_new(reg)))
    env = {
        **env,
        "RUN_ID": rid,
        "RUN_PREFIX": layout.run_prefix("alpasim", rid),
        "PAI_AWS_V2": env["PATH"].split(":")[0] + "/aws",
        "AWS_DEFAULT_REGION": "us-west-2",
        "AWS_BATCH_JOB_ID": "job-1",
        "AWS_BATCH_JOB_ATTEMPT": "1",
    }
    run_json = s3 / "gpu-bucket" / (layout.run_prefix("alpasim", rid) + "run.json")
    r = _bash(STATUS_SNIPPET, {**env, "RC": "143"})
    assert r.returncode == 143 and "interrupted (Batch stopped the job (SIGTERM))" in r.stdout, r.stdout + r.stderr
    rec = json.loads(key.read_text())
    assert (rec["status"], [(a["attempt"], a["outcome"], a["batch_job_id"]) for a in rec["attempts"]]) == (
        "interrupted",
        [(1, "interrupted", "job-1")],
    ) and not run_json.exists()
    r = _bash(STATUS_SNIPPET, {**env, "RC": "0", "AWS_BATCH_JOB_ATTEMPT": "2"})
    assert r.returncode == 0 and "attempt 2 of alpasim/" in r.stdout, r.stdout + r.stderr
    rec, first = json.loads(key.read_text()), run_json.read_bytes()
    assert (rec["status"], rec["attempt"], rec["batch_attempt"], json.loads(first)["status"]) == (
        "succeeded",
        2,
        2,
        "SUCCEEDED",
    )
    put = [
        ln
        for ln in log.read_text().splitlines()
        if "put-object" in ln and f"{layout.run_prefix('alpasim', rid)}run.json" in ln
    ]
    assert len(put) == 1 and "--if-none-match *" in put[0] and "--tagging" not in put[0], put
    # a later attempt stops with the billing guard's short shutdown. Its FAIL line also goes to the serial console,
    # which EC2 keeps after the end.
    sudo = write_exe(Path(env["PATH"].split(":")[0]), "sudo", 'echo "sudo $*" >> "$HOME/sudo.log"\n')
    console = Path(env["HOME"]) / "console"
    console.write_text("")
    env["RUN_MANIFEST_CONSOLE"] = str(console)
    r = _bash(STATUS_SNIPPET, {**env, "RC": "0", "AWS_BATCH_JOB_ATTEMPT": "3"})
    assert r.returncode == 1 and "FAIL: this attempt holds no claim of the status record" in r.stdout, (
        r.stdout + r.stderr
    )
    assert run_json.read_bytes() == first and json.loads(key.read_text())["status"] == "succeeded"
    assert (Path(env["HOME"]) / "sudo.log").read_text() == "sudo shutdown -h +2\n" and sudo.exists()
    said = console.read_text()
    assert "FAIL: this attempt holds no claim" in said and "is succeeded: no attempt can claim it" in said, said
    # without run_catalog.py the runner stops too. A shared HyperPod node does not shut down or write to the console.
    (s3 / "gpu-bucket/code/scripts/run_catalog.py").unlink()
    console.write_text("")
    r = _bash(
        STATUS_SNIPPET,
        {**env, "RC": "0", "PAI_NO_SHUTDOWN": "1", "RUN_ID": layout.new_run_id(), "RUN_PREFIX": "runs/x"},
    )
    assert r.returncode == 1 and "FAIL: no run_catalog.py and layout.py" in r.stdout, r.stdout + r.stderr
    assert (Path(env["HOME"]) / "sudo.log").read_text() == "sudo shutdown -h +2\n" and console.read_text() == ""


def test_a_runner_without_run_json_claims_and_ends_its_status_record_from_its_result_file(fake_env):
    """RUN_MANIFEST_EVIDENCE: the result file and the exit code make the status final. Each evidence runner of
    tests/runners.py sets it before its claim."""
    env, s3, _log = fake_env
    for f in ("scripts/run_catalog.py", "stacks/layout.py"):
        shutil.copy(ROOT / f, s3 / "gpu-bucket/code/scripts" / Path(f).name)
    (s3 / "gpu-bucket/code/scripts/catalog.env").write_text(
        "PAI_CATALOG_BUCKET='lake'\nPAI_CATALOG_REGION='us-east-2'\n"
    )
    env = {**env, "PAI_AWS_V2": env["PATH"].split(":")[0] + "/aws", "AWS_DEFAULT_REGION": "us-west-2"}
    snippet = STATUS_SNIPPET.replace(
        "run_manifest_begin ", "RUN_MANIFEST_EVIDENCE=result.json\nrun_manifest_begin "
    ).replace('exit "$RC"', 'echo "{}" | aws s3 cp - "$S3/result.json"\nexit "$RC"')
    for rc, want in ((0, "succeeded"), (1, "failed")):
        rid = layout.new_run_id()
        key = s3 / "lake" / layout.status_key("alpasim", rid)
        key.parent.mkdir(parents=True, exist_ok=True)
        key.write_text(
            json.dumps(
                RC.status_new(
                    RC.register_record(
                        rid,
                        stage="alpasim",
                        job="alpasim",
                        region="us-west-2",
                        launcher="bin/run-gpu.sh",
                        command="launch alpasim",
                        backend="ec2",
                        wait_min=60,
                    )
                )
            )
        )
        r = _bash(snippet, {**env, "RC": str(rc), "RUN_ID": rid, "RUN_PREFIX": layout.run_prefix("alpasim", rid)})
        assert r.returncode == rc and "attempt 1 of alpasim/" in r.stdout, r.stdout + r.stderr
        assert json.loads(key.read_text())["status"] == want
        assert not (s3 / "gpu-bucket" / (layout.run_prefix("alpasim", rid) + "run.json")).exists()
    for path in (p for p, row in RUNNERS.items() if row["record"] == "evidence"):
        code = code_only((ROOT / path).read_text())
        stage, evidence = RUNNERS[path]["family"], RUNNERS[path]["evidence"]
        begin = code.index(f'run_manifest_begin {stage} "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"\n')
        assert f"\nRUN_MANIFEST_EVIDENCE={evidence}\n" in code[:begin] and begin < code.index(
            "code/scripts/pins.env"
        ), path
        assert re.search(
            r"""^trap 'RC_EXIT=\$\?;[^']*run_manifest_finish "\$RC_EXIT"[^']*' EXIT$""", code[begin:], re.M
        ), path


def _build(records=(), **kw) -> dict:
    """run.json of run s/r that exited 0, with no S3 lookup. kw replaces a value."""
    args = dict(
        stage="s",
        run_id="r",
        run_uri="s3://b/runs/s/r/",
        started=None,
        exit_code=0,
        status=None,
        build_info=None,
        resolve=False,
    )
    return rm.build(list(records), **{**args, **kw})


def test_hf_account_records_the_name_it_is_given(fake_env):
    """The access check's account (scripts/hf_token.sh HF_ACCOUNT). An empty name (no Hub answer) is null."""
    env, s3, _ = fake_env
    out = s3 / "gpu-bucket/runs/alpasim/i-0123/run.json"
    for name, want in (("pai-pipeline", "pai-pipeline"), ("", None)):
        r = _bash(RUNNER_SNIPPET.replace("exit 3", 'run_record hf_account "$1"; exit 0'), env, name)
        assert r.returncode == 0, r.stderr + r.stdout
        m = json.loads(out.read_text())
        assert ("hf_account" in m, m["hf_account"], rm.validate(m)) == (True, want, [])
    assert "hf_account" not in _build()


def test_build_offline_dedupes_and_derives_parents():
    rec = [
        ["input", "s3://b/clips/a.mp4", "clip"],
        ["input", "s3://b/clips/a.mp4", "again"],
        ["parent", "nurec", "r1", "s3://b/runs/nurec/r1/"],
        ["input", "s3://b/runs/nurec/r1/out.usdz"],
        ["input", "s3://b/runs/alpasim/self/x"],
        ["image", "img:1"],
        ["image", "img:1"],
        ["param", "k", ""],
        ["bogus", "x"],
        ["mark", "2026-10-16T00:00:10Z", "phase one"],
    ]
    m = _build(
        rec,
        stage="alpasim",
        run_id="self",
        run_uri="s3://b/runs/alpasim/self",
        started="2026-10-16T00:00:00Z",
        finished="2026-10-16T00:01:00Z",
    )
    assert m["status"] == "SUCCEEDED" and m["duration_s"] == 60
    assert [e["uri"] for e in m["inputs"]] == [
        "s3://b/clips/a.mp4",
        "s3://b/runs/nurec/r1/out.usdz",
        "s3://b/runs/alpasim/self/x",
    ]
    assert m["parents"] == [{"stage": "nurec", "run_id": "r1", "run_uri": "s3://b/runs/nurec/r1/"}]  # not itself
    assert m["containers"] == [{"ref": "img:1"}] and m["params"] == {"k": None}
    assert m["timings"] == [{"t_s": 10, "at": "2026-10-16T00:00:10Z", "phase": "phase one", "duration_s": 50}]
    assert m["run_uri"] == "s3://b/runs/alpasim/self/" and m["manifest_uri"].endswith("/self/run.json")


def test_an_input_in_a_run_folder_names_its_parent():
    rid = layout.new_run_id(ms=1_700_000_000_000)
    new = f"s3://b/{layout.run_prefix('nurec', rid)}"
    assert rm.parent_of(new + "output/x/artifacts/last.usdz") == ("nurec", rid, new)
    for bad in (
        "s3://b/runs/nurec/r1/output/last.usdz",
        "s3://b/runs/stage=nurec/dt=2023/run_id=x/a",
        "s3://b/runs/stage=nurec/x",
        "s3://b/clips/a.mp4",
    ):
        assert rm.parent_of(bad) is None, bad


def test_a_failed_run_names_the_phase_it_failed_in():
    """failure.phase is the Step Functions cause. An INCOMPLETE: after a FAIL: only sums up. The EXIT trap's phase
    never counts."""

    def failure(*phases, **kw):
        marks = [["mark", f"2026-10-16T00:0{i}:00Z", p] for i, p in enumerate(phases)]
        return _build(marks, started="2026-10-16T00:00:00Z", finished="2026-10-16T00:10:00Z", **kw).get("failure")

    assert failure("setup", "FAIL: no GPU", "EXIT trap: syncing logs", exit_code=1) == {"phase": "FAIL: no GPU"}
    assert failure("setup", "train", "EXIT trap: syncing logs", exit_code=137) == {"phase": "train"}
    m = failure("INCOMPLETE: rc=1 clips=0", "EXIT trap: status=FAILED", status="INCOMPLETE")
    assert m == {"phase": "INCOMPLETE: rc=1 clips=0"}
    m = failure("FAIL: NCORE_OUT=1: a sequence did not pass", "INCOMPLETE: rc=0 videos=1/1", "EXIT trap", exit_code=1)
    assert m == {"phase": "FAIL: NCORE_OUT=1: a sequence did not pass"}
    assert failure("setup", "SUCCESS: done", "EXIT trap") is None


def test_run_json_phase_labels_leave_the_clip_and_dataset_names_to_the_log():
    """The log line keeps the PhysicalAI-AV clip and dataset that a phase label names (scripts/ncore_clip.sh)."""
    clip, ds = "01d3588e-bca7-4a18-8e74-c6cfe9e996db", "nvidia/PhysicalAI-Autonomous-Vehicles-NCore"
    rev = pins_env()["PIN_HF_DATASET_REV"]
    marks = [
        ["mark", "2026-10-16T00:00:00Z", f"ncore: download clip {clip} ({ds}@{rev[:12]})"],
        ["mark", "2026-10-16T00:01:00Z", f"FAIL: clip {clip} not in {ds}@{rev} (see huggingface.co/datasets/{ds})"],
    ]
    m = _build(marks, started="2026-10-16T00:00:00Z", finished="2026-10-16T00:02:00Z", exit_code=1)
    fail = "FAIL: clip <id> not in <dataset> (see <dataset>)"
    assert [t["phase"] for t in m["timings"]] == ["ncore: download clip <id> (<dataset>)", fail]
    assert m["failure"] == {"phase": fail}
    assert clip not in json.dumps(m) and "physicalai" not in json.dumps(m).lower()
    # run_annotation.sh / run_autolabel*.sh: snapshot_download's path of a revision without the clip
    snap = f"/root/.cache/huggingface/hub/datasets--{ds.replace('/', '--')}/snapshots/{rev}"
    fail = f"FAIL: clip download, snapshot='{snap}' (see huggingface.co/datasets/{ds})"
    m = _build([["mark", "2026-10-16T00:00:00Z", fail]], started="2026-10-16T00:00:00Z", exit_code=1)
    cut = "FAIL: clip download, snapshot='/root/.cache/huggingface/hub/<dataset>' (see <dataset>)"
    assert m["failure"] == {"phase": cut}
    assert "physicalai" not in json.dumps(m).lower() and rev not in json.dumps(m)


def test_run_json_records_the_resume_block(monkeypatch):
    """From scripts/resume.sh's rows. compute.attempt counts a Step Functions relaunch and a Batch retry."""
    rows = [
        ["resume", "source", "own"],
        ["resume", "fresh_reason", "set: restore failed"],
        ["resume", "identity", "a" * 64, "1"],
        ["resume", "restored", "aux"],
        ["resume", "save", "a2-20261031T000000Z", "1000", "4.5", "interval"],
        ["resume", "save_skipped", "x"],
        ["resume", "save", "a2-20261031T003000Z", "2000", "9", "notice"],
        ["resume", "notice", "terminate", "2026-10-31T00:32:00Z", "2026-10-31T00:30:05Z"],
        ["resume", "items_saved", "2"],
        ["resume", "items_saved", "1"],
        ["resume", "items_restored", "4"],
    ]
    m = _build(rows, stage="nurec", run_uri="s3://b/runs/nurec/r/")
    assert m["resume"] == {
        "source": "own",
        "fresh_reason": "set: restore failed",
        "identity_sha256": "a" * 64,
        "identity_complete": True,
        "restored": ["aux"],
        "saves": 2,
        "saves_skipped": 1,
        "last_save": {"tag": "a2-20261031T003000Z", "bytes": 2000, "seconds": 9.0, "trigger": "notice"},
        "notice": {"action": "terminate", "time": "2026-10-31T00:32:00Z", "seen_at": "2026-10-31T00:30:05Z"},
        "items_saved": 3,
        "items_restored": 4,
    }
    assert rm.validate(m) == [] and "resume" not in _build()
    monkeypatch.setattr(rm, "imds", lambda path: None)
    assert rm.compute_info({"AWS_BATCH_JOB_ID": "j", "AWS_BATCH_JOB_ATTEMPT": "2"})["attempt"] == 2
    assert rm.compute_info({"RUN_ATTEMPT": "1"})["attempt"] == 1 and rm.compute_info({})["attempt"] is None


def test_attribution_for_cosmos_models():
    """NVIDIA Open Model License 3.2: for a run that records the attribution or a Cosmos / Alpamayo model."""
    assert "attribution" not in _build([["model", "vavam-b", "", "x"], ["model", "centerpoint:a.pth", "", "s3"]])
    for name in ("nvidia/Cosmos-Reason1-7B", "nvidia/Alpamayo-1.5-10B", "cosmos_embed1_448p", "nvidia/Harmonizer"):
        assert _build([["model", name, "", "hf"]])["attribution"] == rm.COSMOS_ATTRIBUTION == "Built on NVIDIA Cosmos"
    m = _build(
        [
            ["attribution", "Built on NVIDIA Cosmos"],
            ["attribution", "Built on NVIDIA Cosmos"],
            ["model", "nvidia/Cosmos-Transfer2.5-2B", "", "hf"],
        ]
    )
    assert m["attribution"] == "Built on NVIDIA Cosmos" and rm.validate(m) == []


@pytest.mark.parametrize(
    "path,line",
    [
        ("scripts/run_transfer.sh", 'run_record attribution "Built on NVIDIA Cosmos"'),
        ("scripts/run_curate.sh", 'run_record attribution "Built on NVIDIA Cosmos"'),
        ("scripts/run_alpagym.sh", 'run_record attribution "Built on NVIDIA Cosmos"'),
        # MODEL_ID can name another model: the notice is only for a Cosmos model
        (
            "containers/curation/run_caption.sh",
            'case "$MODEL_ID" in nvidia/Cosmos-*) run_record attribution "Built on NVIDIA Cosmos" ;; esac',
        ),
    ],
)
def test_cosmos_runners_record_the_attribution(path, line):
    assert line in (ROOT / path).read_text(), path


@pytest.mark.parametrize(
    "path,line,model",
    [
        ("scripts/run_alpagym.sh", 'run_record param licence_note "$LICENCE_NOTE"', "Alpamayo-1.5-10B"),  # run.json
        # result.json: a bench has no run.json
        ("scripts/alpamayo1_bench.sh", "'licence_note': e['LICENCE_NOTE']", "Alpamayo-R1-10B"),
        ("scripts/alpamayo15_bench.sh", "'licence_note': e['LICENCE_NOTE']", "Alpamayo-1.5-10B"),
        ("scripts/run_alpamayo_export.sh", 'run_record param licence_note "$LICENCE_NOTE"', "Alpamayo-R1-10B"),
    ],
)
def test_the_runners_of_alpamayo_1_or_1_5_record_the_licence_of_the_weights(path, line, model):
    """With no non-commercial claim of its own (THIRD_PARTY_LICENSES.md)."""
    text = (ROOT / path).read_text()
    note = re.search(r'^LICENCE_NOTE="([^"]+)"', text, re.M)
    assert line in text and note, path
    assert note.group(1).startswith(
        f"{model}: weights OpenMDW-1.1, code Apache-2.0 (licence notes: THIRD_PARTY_LICENSES.md)"
    ), note.group(1)
    assert "non-commercial" not in text, path


def test_transfer_records_the_revisions_its_pinned_code_loads():
    """Recording "" would fall back to the host cache's refs/main and corrupt the lineage."""
    text = (ROOT / "scripts/run_transfer.sh").read_text()
    env = pins_env()  # each revision's pin in pins.env must hold that revision
    for rev in (
        "nvidia/Cosmos-Transfer2.5-2B=b67b64abda3801a9aceddbff2bdb86126c06db74",
        "nvidia/Cosmos-Guardrail1=d6d4bfa899a71454a700907664f3e88f503950cf",  # pragma: allowlist secret  a public Hugging Face revision
        "nvidia/Cosmos-Reason1-7B=3210bec0495fdc7a8d3dbb8d58da5711eab4b423",  # pragma: allowlist secret  a public Hugging Face revision
        "nvidia/Cosmos-Predict2.5-2B=f176dc95b4a70f53ce01c4b302851595e7322b00",
        # control checkpoints (checkpoints_transfer2.py) for depth, seg or more than one control
        "nvidia/Cosmos-Transfer2.5-2B/general/depth=dea7737ca29dd8d9086413c6dc5724b8250a0bb4",
        "nvidia/Cosmos-Transfer2.5-2B/general/seg=23057a4167b89de89a4a397fdbf3887994d115eb",
        "nvidia/Cosmos-Transfer2.5-2B/general/blur=eb5325b77d358944da58a690157dd2b8071bbf85",
    ):
        repo, value = rev.split("=")
        m = re.search(rf'"{re.escape(repo)}=\$(PIN_[A-Z0-9_]+)"', text)
        assert m and env[m.group(1)] == value, rev
    assert 'if [ "$TRANSFER_REF" = "$PIN_TRANSFER_REF" ]' in text
    assert (
        env["PIN_TRANSFER_REF"]
        == "2ff49d0717af02057ae79bc75c00fbff9da1b4e7"  # pragma: allowlist secret  a public git commit
    )
    assert 'run_record model "$m" "" hf\n' not in text


def test_search_results_carry_the_attribution(monkeypatch):
    """Stage 4 writes no run.json. An overridden embedding model must not hide Cosmos-Reason captions."""
    for d in ("containers/search_tags", "containers/search"):  # clip_index imports tag_schema
        monkeypatch.syspath_prepend(str(ROOT / d))
    osi = load_module("clip_index", ROOT / "containers/search/clip_index.py")
    f = osi.needs_cosmos_attribution
    cap = {"caption": "a car", "caption_model": "nvidia/Cosmos-Reason1-7B"}
    assert f("nvidia/Cosmos-Embed1-448p", True, []) and not f("nvidia/Cosmos-Embed1-448p", False, [])
    assert f("other/embedder", True, [cap]) and f("other/embedder", False, [cap])
    assert f(None, False, [{"caption": "a car"}])  # caption of unknown origin: careful side
    assert not f("other/embedder", True, [{"caption": "x", "caption_model": "other/vlm"}, {"caption": ""}])
    assert "caption_model" in osi.HIT_FIELDS
    # query.py, server.py and cosmos_embed.py have one default (the notice: test_search_vectors.py)
    default = 'os.environ.get("EMBED_MODEL_ID", "nvidia/Cosmos-Embed1-448p")'
    assert f"model_id = {default}" in (ROOT / "containers/search/query.py").read_text()
    assert f"MODEL_ID = {default}" in (ROOT / "containers/search/cosmos_embed.py").read_text()
    server = (ROOT / "containers/search_runtime/server.py").read_text()
    assert 'env.get("EMBED_MODEL_ID", cosmos_embed.MODEL_ID)' in server
    # the same caption rule in run_embed.sh's result
    assert '"caption_model": h.get("caption_model")' in (ROOT / "containers/search/run_embed.sh").read_text()


def test_inputs_pinned_by_sha256_carry_the_digest():
    """The optional key leaves the schema version alone."""
    hexsum = "0123456789abcdef" * 4
    rec = [
        ["input", "s3://b/models/alpasim/p/w.whl", "driver_plugin", f"sha256:{hexsum}"],
        ["input", "hf://datasets/nvidia/X", "ds", "deadbeef"],
        ["input", "s3://b/models/alpasim/p/x", "bad", "sha256:XYZ"],
    ]
    m = _build(rec, stage="alpasim", run_uri="s3://b/runs/alpasim/r/")
    by = {e["name"]: e for e in m["inputs"]}
    assert by["driver_plugin"]["sha256"] == hexsum and by["driver_plugin"]["revision"] == f"sha256:{hexsum}"
    assert "sha256" not in by["ds"] and "sha256" not in by["bad"]
    assert m["schema_version"] == rm.SCHEMA_VERSION == 2 and rm.validate(m) == []


# ---------------------------------------------------------------------------------------------------------
# Run identity and the harness block (docs/orchestration.md)
# ---------------------------------------------------------------------------------------------------------
PINNED = [
    ["input", "s3://b/clips/a.mp4", "clip", "", "", '{"resolved":true,"etag":"e1","version_id":"v1"}'],
    [
        "input",
        "s3://b/datasets/s/",
        "ncore",
        "",
        "",
        '{"resolved":true,"truncated":false,"objects":[{"key":"datasets/s/a","etag":"e2"}]}',
    ],
    ["input", "hf://datasets/nvidia/X/clips/c1/", "clip:c1", "a" * 40],
    ["model", "nvidia/M", "b" * 40, "hf"],
    ["code", "alpasim", "https://github.com/NVlabs/alpasim", "c" * 40],
    ["image", "repo/img@sha256:" + "d" * 64],
    ["param", "alpasim_patches", "x.patch"],
]


def _identity_run(
    records=PINNED,
    request='{"stage":"alpasim","params":{"DRIVER":"vavam","SCENE_IDS":"s1"}}',
    scripts="e" * 64,
    run_id="r1",
    started="2026-10-16T00:00:00Z",
    exit_code=0,
):
    return rm.build(
        records,
        stage="alpasim",
        run_id=run_id,
        run_uri=f"s3://b/runs/alpasim/{run_id}/",
        started=started,
        exit_code=exit_code,
        status=None,
        resolve=False,
        request=request,
        build_info={"git_sha": run_id, "scripts_sha256": scripts, "pins_sha256": "f" * 64},
    )


def test_the_same_request_and_versions_give_the_same_identity():
    """The run ID, time, exit code, git sha and the order of records or keys do not change the hash. The harness gate
    keys stay null."""
    a = _identity_run()
    b = _identity_run(
        list(reversed(PINNED)),
        '{"params":{"SCENE_IDS":"s1","DRIVER":"vavam"},"stage":"alpasim"}',
        run_id="r2",
        started="2026-10-17T00:00:00Z",
        exit_code=1,
    )
    assert a["identity"] == b["identity"] and a["identity"]["complete"] and a["identity"]["unresolved"] == []
    assert a["identity"]["v"] == rm.IDENTITY_VERSION and re.fullmatch("[0-9a-f]{64}", a["identity"]["sha256"])
    assert a["request"] == {"stage": "alpasim", "params": {"DRIVER": "vavam", "SCENE_IDS": "s1"}}
    assert a["harness"] == {
        "pins_sha256": "f" * 64,
        "scripts_sha256": "e" * 64,
        "alpasim_patches": ["x.patch"],
        "metric_contract": None,
        "candidate": None,
    }
    assert rm.identity(a) == a["identity"], "a reader gets the stored hash from the record again"
    for other in (
        _identity_run(request='{"stage":"alpasim","params":{"DRIVER":"vavam","SCENE_IDS":"s2"}}'),
        _identity_run(scripts="0" * 64),
        _identity_run([*PINNED[:3], ["model", "nvidia/M", "9" * 40, "hf"], *PINNED[4:]]),
    ):
        assert other["identity"]["sha256"] != a["identity"]["sha256"]


def test_an_input_pinned_by_sha256_keeps_its_identity_across_a_redeploy():
    """Each PhysicalAiAutoBase deploy gives the same patch a new VersionId."""

    def run(vid, digest):
        patch = [
            "input",
            "s3://b/code/scripts/patches/x.patch",
            "alpasim_patch",
            f"sha256:{digest}",
            "",
            json.dumps({"resolved": True, "etag": vid, "version_id": vid}),
        ]
        return _identity_run([*PINNED, patch])["identity"]

    a = run("v1", "1" * 64)
    assert a == run("v2", "1" * 64) and a["complete"] and a["sha256"] != run("v1", "2" * 64)["sha256"]


def test_a_pins_env_change_changes_the_scripts_digest_and_the_identity(tmp_path):
    """scripts_sha256 covers the scripts/ tree and the files made at synth time. __pycache__ is not shipped."""
    from stacks import base_stack, build_info, pins

    (tmp_path / "run_x.sh").write_text("echo x\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"1")
    gen = base_stack.generated_scripts()
    assert set(gen) == {*pins.GENERATED, "hf_gated.json", "layout.py", "stages.py"}
    before = build_info.scripts_sha256(tmp_path, gen)
    after = build_info.scripts_sha256(tmp_path, {**gen, "pins.env": gen["pins.env"] + "PIN_X='1'\n"})
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"2")
    assert build_info.scripts_sha256(tmp_path, gen) == before != after
    assert _identity_run(scripts=before)["identity"]["sha256"] != _identity_run(scripts=after)["identity"]["sha256"]


def test_a_dot_file_in_scripts_is_not_deployed_and_not_in_the_digest(tmp_path):
    """The Scripts asset and scripts_sha256 leave out the same files, which git ignores."""
    import aws_cdk as cdk

    from stacks import build_info

    tree, out = tmp_path / "scripts", tmp_path / "asset"
    (tree / "lineage").mkdir(parents=True)
    (tree / "run_x.sh").write_text("echo x\n")
    (tree / "lineage" / "m.py").write_text("x = 1\n")
    before = build_info.scripts_sha256(tree, {})
    (tree / ".DS_Store").write_bytes(b"\0")
    (tree / "lineage" / ".m.py.swp").write_bytes(b"\0")
    (tree / ".pytest_cache" / "v").mkdir(parents=True)
    (tree / ".pytest_cache" / "v" / "cache").write_text("{}")
    cdk.FileSystem.copy_directory(str(tree), str(out), cdk.CopyOptions(exclude=list(build_info.SCRIPTS_EXCLUDE)))
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == ["lineage/m.py", "run_x.sh"]
    assert build_info.scripts_sha256(tree, {}) == before == build_info.scripts_sha256(out, {})


@pytest.mark.parametrize(
    "change,part",
    [
        (
            {
                "models": [
                    {
                        "name": "nvidia/M",
                        "revision": "b" * 40,
                        "source": "hf",
                        "revision_source": "host-hf-cache-refs-main",
                    }
                ]
            },
            "models",
        ),
        ({"models": [{"name": "vavam-b", "revision": None, "source": "hf"}]}, "models"),
        ({"request": None}, "request"),
        ({"harness": {"scripts_sha256": None}}, "scripts_sha256"),
        ({"inputs": [{"uri": "s3://b/d/", "resolved": True, "truncated": True, "objects": []}]}, "inputs"),
        ({"inputs": [{"uri": "hf://datasets/nvidia/X", "revision": "main"}]}, "inputs"),
        (
            {"code": {"components": [{"name": "alpasim", "ref": "https://github.com/x/y", "git_sha": "v1.0"}]}},
            "components",
        ),
        ({"containers": [{"ref": "img:latest", "image_id": None, "repo_digests": []}]}, "images"),
    ],
)
def test_an_unpinned_part_makes_the_identity_incomplete(change, part):
    i = rm.identity({**_identity_run(), **change})
    assert (i["complete"], i["unresolved"]) == (False, [part])


def test_the_runner_hands_its_request_to_run_json(fake_env):
    """A RUN_REQUEST that is not a JSON object leaves the request null and the identity incomplete."""
    env, s3, _log = fake_env
    out = s3 / "gpu-bucket/runs/alpasim/i-0123/run.json"
    for raw, want in (
        ('{"stage":"alpasim","params":{"DRIVER":"vavam"}}', {"stage": "alpasim", "params": {"DRIVER": "vavam"}}),
        ("[1]", None),
    ):
        out.unlink(missing_ok=True)
        r = _bash(RUNNER_SNIPPET, {**env, "RUN_REQUEST": raw})
        m = json.loads(out.read_text())
        assert r.returncode == 3 and m["request"] == want, r.stdout + r.stderr
        assert ("request" in m["identity"]["unresolved"]) == (want is None)


PLUGIN_RUNNER_SNIPPET = r"""
set -uo pipefail
BUCKET=gpu-bucket RUN_ID=i-0123 S3=s3://gpu-bucket/runs/alpasim/i-0123
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/rm-plugin-$$.sh --quiet && . /tmp/rm-plugin-$$.sh || exit 5
run_manifest_begin alpasim "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
trap 'RC_EXIT=$?; run_manifest_finish "$RC_EXIT"; rm -f /tmp/rm-plugin-$$.sh' EXIT
phase() { echo "[PHASE] $*"; }
. "$HELPER"
driver_plugin_validate "$PY" || exit 7
driver_plugin_weights "$ALP" || exit 8
"""


def test_alpasim_plugin_inputs_reach_run_json(fake_env, tmp_path):
    """A pinned input has its sha256 and the S3 version read at record time."""
    env, s3, _log = fake_env
    plugin = s3 / "gpu-bucket/models/alpasim/my-driver"
    plugin.mkdir(parents=True)
    whl = build_wheel(plugin)
    req = plugin / whl.name.replace(".whl", ".requirements.txt")
    req.write_text("timm==1.0.9 --hash=sha256:" + "a" * 64 + "\n")
    (plugin / "weights").mkdir()
    (plugin / "weights/model.safetensors").write_bytes(b"weights")
    sha = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (whl, req, plugin / "weights/model.safetensors")}
    uri = f"s3://gpu-bucket/models/alpasim/my-driver/{whl.name}"
    alp = tmp_path / "alpasim"
    alp.mkdir()
    write_exe(Path(env["PATH"].split(":")[0]), "timeout", 'shift; exec "$@"\n')  # macOS has no coreutils timeout
    r = _bash(
        PLUGIN_RUNNER_SNIPPET,
        {
            **env,
            "PATH": env["PATH"] + ":/sbin",
            "HELPER": str(ROOT / "scripts/driver_plugin.sh"),
            "PY": str(ROOT / "scripts/driver_plugin.py"),
            "ALP": str(alp),
            "DRIVER_PLUGIN_ROOT": str(tmp_path / "opt"),
            "DRIVER": "my_driver",
            "DRIVER_PLUGIN": uri,
            "DRIVER_PLUGIN_SHA256": sha[whl],
            "DRIVER_PLUGIN_REQUIREMENTS_SHA256": sha[req],
            "DRIVER_WEIGHTS": "s3://gpu-bucket/models/alpasim/my-driver/weights/model.safetensors",
            "DRIVER_WEIGHTS_SHA256": sha[plugin / "weights/model.safetensors"],
        },
    )
    assert r.returncode == 0, r.stdout + r.stderr
    m = json.loads((s3 / "gpu-bucket/runs/alpasim/i-0123/run.json").read_text())
    assert rm.validate(m) == []
    by = {e["name"]: e for e in m["inputs"]}
    for name, path in (
        ("driver_plugin", whl),
        ("driver_plugin_requirements", req),
        ("driver_weights", plugin / "weights/model.safetensors"),
    ):
        e = by[name]
        assert e["sha256"] == sha[path] and e["revision"] == f"sha256:{sha[path]}", e
        assert e["resolved_at"] == "record" and e["version_id"] == f"v-{path.name}" and e["size"] == path.stat().st_size
        assert e["etag"]
    assert by["driver_plugin"]["uri"] == uri
    assert {"name": "my-driver==1.0.0:my_driver", "revision": f"sha256:{sha[whl]}", "source": "alpasim-plugin"} in m[
        "models"
    ]
    p = m["params"]
    assert (p["driver_source"], p["driver_plugin_dist"], p["driver_plugin_license"]) == (
        "plugin",
        "my-driver==1.0.0",
        "Apache-2.0",
    )
    assert p["driver_plugin_sha256"] == sha[whl] and p["driver_plugin_requirements_sha256"] == sha[req]
    assert p["driver_weights_sha256"] == sha[plugin / "weights/model.safetensors"]
    assert p["driver_weights_path"] == "/mnt/drivers/pai-weights/model.safetensors"


def test_hf_cached_revision(tmp_path):
    ref = tmp_path / "hub" / "models--nvidia--Cosmos-Reason1-7B" / "refs"
    ref.mkdir(parents=True)
    (ref / "main").write_text("0123abcd\n")
    assert rm.hf_cached_revision("nvidia/Cosmos-Reason1-7B", env={"HF_HOME": str(tmp_path)}) == "0123abcd"
    assert rm.hf_cached_revision("nvidia/other", env={"HF_HOME": str(tmp_path)}) is None


# ---------------------------------------------------------------------------------------------------------
# Each runner writes run.json from its EXIT path and runs on without the helper (tests/runners.py)
# ---------------------------------------------------------------------------------------------------------
RUN_JSON_RUNNERS = sorted(p for p, row in RUNNERS.items() if row["record"] == "run.json")


def test_every_script_is_a_runner_or_a_helper():
    """Never both, so a new script gets the runner checks or a reason why it has none."""
    found = {p.relative_to(ROOT).as_posix() for d in ("scripts", "containers") for p in (ROOT / d).rglob("*.sh")}
    assert not set(RUNNERS) & set(HELPERS), sorted(set(RUNNERS) & set(HELPERS))
    assert found == set(RUNNERS) | set(HELPERS), (
        f"classify in tests/runners.py: {sorted(found - set(RUNNERS) - set(HELPERS))}; "
        f"no such script: {sorted((set(RUNNERS) | set(HELPERS)) - found)}"
    )
    assert {f"scripts/{s['runner']}" for s in STAGES.values()} <= set(RUNNERS)


@pytest.mark.parametrize("path", RUN_JSON_RUNNERS)
def test_runner_writes_run_json(path):
    text = (ROOT / path).read_text()
    stage = RUNNERS[path]["family"]
    # a no-op fallback when run_manifest.sh cannot be fetched, or (fail_closed) a stop before the work
    fallback = (
        r'\. /tmp/run_manifest\.sh (?:\\\n +)?\|\| \{ echo "FAIL: [^"\n]*"; exit 1; \}'
        if RUNNERS[path]["fail_closed"]
        else r"run_manifest_begin\(\) \{ :; \}; run_record\(\) \{ :; \}; run_manifest_finish\(\) \{ :; \}"
    )
    assert re.search(fallback, text), f"{path}: no fallback when run_manifest.sh cannot be fetched"
    assert re.search(rf'run_manifest_begin {stage} "\$RUN_ID" "\$(S3|S3OUT)"', text), (
        f"{path}: run_manifest_begin {stage}"
    )
    # the EXIT trap, inline or in a cleanup function at a line start, calls finish with the exit status
    trap = re.search(r"trap '([^']*)' EXIT|trap (\w+) EXIT", text)
    assert trap, f"{path}: no EXIT trap"
    body = trap.group(1) or re.search(rf"^{trap.group(2)}\(\) \{{(.*?)\n\}}", text, re.S | re.M).group(1)
    assert "run_manifest_finish" in body, f"{path}: EXIT trap does not call run_manifest_finish"
    assert re.search(r"(RC_EXIT=\$\?|local rc=\$\?)", body), f"{path}: the trap must capture $? first"
    assert "run_record input" in text, f"{path}: records no input"


@pytest.mark.parametrize("path", sorted(RUNNERS))
def test_runners_that_read_the_hf_token_record_the_account(path):
    """After scripts/hf_token.sh: the licence check, then the account in run.json. Without run.json, the check only."""
    lines = code_only((ROOT / path).read_text()).splitlines()
    reads = [i for i, line in enumerate(lines) if "hf_token_export" in line]
    if not RUNNERS[path]["hf"]:
        # `env -u HF_TOKEN` takes the token out of a child's environment: no read
        text = re.sub(r"-u (HF_TOKEN|HUGGING_FACE_HUB_TOKEN)\b", "", "\n".join(lines))
        assert not reads and "HF_TOKEN" not in text, f"{path} reads the HF token: set hf in tests/runners.py"
        return
    assert reads, f"{path}: reads no HF token"
    for i in reads:
        assert "hf_token_check" in lines[i] + lines[i + 1], f"{path}: no licence check after code line {i + 1}"
        if RUNNERS[path]["record"] == "run.json":
            assert any(
                line.strip().startswith('run_record hf_account "$HF_ACCOUNT"') for line in lines[i + 1 : i + 4]
            ), f"{path}: no run_record hf_account after the token read at code line {i + 1}"


@pytest.mark.parametrize("path", sorted(RUNNERS))
def test_the_log_and_hyperpod_facts_hold(path):
    """`log` is the one name of the $LOG upload. A `hyperpod` runner reads PAI_NO_SHUTDOWN (a shared node)."""
    code = code_only((ROOT / path).read_text())
    logs = set(re.findall(r'"?\$\{?LOG\}?"? "\$\{?S3(?:OUT)?\}?/([^"]+)"', code))
    assert logs == ({RUNNERS[path]["log"]} if RUNNERS[path]["log"] else set()), (path, logs)
    assert ("PAI_NO_SHUTDOWN" in code) == RUNNERS[path]["hyperpod"], path


# what a runner reads from code/scripts/ (PhysicalAiAutoBase) before its pins.env, by key
RECORD_CODE = {
    "run_paths.sh": "scripts/run_paths.sh",
    "layout.py": "stacks/layout.py",
    "run_catalog.py": "scripts/run_catalog.py",
    "lineage/run_manifest.sh": "scripts/lineage/run_manifest.sh",
    "lineage/run_manifest.py": "scripts/lineage/run_manifest.py",
}
# EC2 runners of the artifacts bucket that load code/scripts/pins.env themselves
EC2_RUNNERS = sorted(
    p for p, row in RUNNERS.items() if row["bucket"] == "gpu" and row["run_id"] == "starter" and row["pins_env"]
)


def _launched(tmp_path: Path, path: str, pins: bool, files: dict | None = None, **env) -> tuple:
    """Run `path` offline after a launch. /home/ubuntu and /tmp/run_manifest.sh move into tmp_path: a test host cannot
    write the first, and the second is shared. Returns (result, status record, shutdowns, run folder, aws calls)."""
    tmp_path.mkdir(exist_ok=True)
    aws_env, s3, aws_log = fake_aws_cli(tmp_path)
    code = s3 / "gpu-bucket/code/scripts"
    for key, src in RECORD_CODE.items():
        (code / key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / src, code / key)
    for key, text in (files or {}).items():
        (s3 / key).parent.mkdir(parents=True, exist_ok=True)
        (s3 / key).write_text(text)
    (code / "catalog.env").write_text("PAI_CATALOG_BUCKET='lake'\nPAI_CATALOG_REGION='us-east-2'\n")
    if pins:
        write_pins_env(code / "pins.env")
    stage, rid = RUNNERS[path]["family"], layout.new_run_id()
    status = s3 / "lake" / layout.status_key(stage, rid)
    status.parent.mkdir(parents=True)
    reg = RC.register_record(
        rid,
        stage=stage,
        job=stage,
        region="us-west-2",
        launcher="bin/run-gpu.sh",
        command=f"launch {stage}",
        backend="ec2",
        wait_min=60,
    )
    status.write_text(json.dumps(RC.status_new(reg)))
    stubs, calls = Path(aws_env["PATH"].split(":")[0]), tmp_path / "shutdown.calls"
    write_exe(stubs, "sudo", f'echo "$*" >> "{calls}"\n')
    write_exe(stubs, "shutdown", f'echo "shutdown $*" >> "{calls}"\n')
    for exe in ("pkill", "docker", "curl", "sleep"):
        write_exe(stubs, exe, "exit 1\n")
    write_exe(stubs, "nvidia-smi", '[ "$1" = -L ] && echo "GPU 0: NVIDIA L40S"\n')
    write_exe(stubs, "timeout", '[ "$1" = -k ] && shift 2\nshift\nexec "$@"\n')
    box = tmp_path / "box"
    (box / "home").mkdir(parents=True)
    runner = tmp_path / Path(path).name
    runner.write_text(
        (ROOT / path)
        .read_text()
        .replace("/home/ubuntu", f"{box}/home")
        .replace("/tmp/run_manifest.sh", f"{box}/run_manifest.sh")  # nosec B108  # the pattern that moves the runner's /tmp path into tmp_path
    )
    r = subprocess.run(
        ["bash", str(runner)],
        capture_output=True,
        text=True,
        timeout=120,
        env={
            **aws_env,
            "HOME": str(box / "home"),
            "BUCKET": "gpu-bucket",
            "RUN_ID": rid,
            "UD_GUARD_MIN": "150",
            "GPUS": "1",
            "PAI_SCRATCH": str(box / "scratch"),
            "SECRET_ARN": f"arn:aws:secretsmanager:us-west-2:{cfn.TEST_ACCOUNT}:secret:NgcApiKey-AbCdEf",
            "PAI_AWS_V2": str(stubs / "aws"),
            "AWS_DEFAULT_REGION": "us-west-2",
            "AWS_EC2_METADATA_DISABLED": "true",
            **env,
        },
    )
    shutdowns = calls.read_text().splitlines() if calls.exists() else []
    return r, json.loads(status.read_text()), shutdowns, s3 / "gpu-bucket" / layout.run_prefix(stage, rid), aws_log


def _ended(launched: tuple, path: str, said: str, no_shutdown: bool = False) -> None:
    """The run stopped with `said` before any download, and shut down in 2 minutes unless on a shared node."""
    r, status, shutdowns, folder, aws_log = launched
    assert r.returncode == 1 and said in r.stdout + r.stderr, (r.stdout + r.stderr)[-3000:]
    assert not re.search(r"code/scripts/(hf_token|fetch_verified)\.sh", aws_log.read_text()), "a download"
    assert status["status"] == "failed", status
    log = folder / RUNNERS[path]["log"] if RUNNERS[path]["log"] else None
    assert not log or (log.is_file() and said in log.read_text()), sorted(p.name for p in folder.glob("*"))
    if no_shutdown:
        assert shutdowns == [], shutdowns
    else:
        assert shutdowns[-1:] == ["shutdown -h +2"], shutdowns


@pytest.mark.parametrize("path", EC2_RUNNERS)
def test_a_runner_without_pins_env_ends_its_run_and_shuts_down(tmp_path, path):
    """The EXIT trap comes right after the claim, before pins.env loads, so a stale deployment shuts down in 2 minutes,
    not at the billing guard (docs/design/pins.md D3)."""
    said = "FAIL: no complete code/scripts/pins.env in s3://gpu-bucket"
    _ended(_launched(tmp_path / "ec2", path, pins=False), path, said)
    if RUNNERS[path]["hyperpod"]:
        _ended(_launched(tmp_path / "hyperpod", path, pins=False, PAI_NO_SHUTDOWN="1"), path, said, no_shutdown=True)


# Values that a runner refuses after its claim and before its first download
REFUSED_AFTER_CLAIM = [
    ("scripts/alpamayo1_bench.sh", {"A1_REV": "main"}, "FAIL: A1_REV must be a 40-hex commit"),
    ("scripts/alpamayo15_bench.sh", {"A15_REV": "main"}, "FAIL: A15_REV must be a 40-hex commit"),
    ("scripts/alpamayo2super_bench.sh", {"A2S_REV": "main"}, "FAIL: A2S_REV must be a 40-hex commit"),
    ("scripts/alpamayo2super_bench.sh", {"HF_DATASET_REV": "main"}, "FAIL: HF_DATASET_REV must be a 40-hex commit"),
    ("scripts/alpamayo2super_sft.sh", {"RECIPES_REF": "main"}, "FAIL: RECIPES_REF must be a 40-hex commit"),
    ("scripts/alpamayo2super_sft.sh", {"A2S_REV": "main"}, "FAIL: A2S_REV must be a 40-hex commit"),
    (
        "scripts/run_alpagym.sh",
        {"NUREC_RUN": "01mcc5rm000000000000000008", "LOCAL_USDZ_DIR": "/opt/usdz"},
        "FAIL: set only one of NUREC_RUN, LOCAL_USDZ_DIR",
    ),
    (
        "scripts/run_alpagym.sh",
        {"NUREC_RUNS": "01mcc5rm000000000000000008", "SCENE_IDS": "clipgt-a"},
        "FAIL: NUREC_RUNS names every scene",
    ),
    (
        "scripts/run_alpagym.sh",
        {"REWARD": "progress_safety", "REWARD_FILE": "s3://gpu-bucket/datasets/reward.yaml"},
        "FAIL: set only one of REWARD, REWARD_FILE",
    ),
    ("scripts/run_alpasim_env.sh", {}, "FAIL: NUREC_RUNS names 1 to 16 NuRec scenes from your drives"),
    (
        "scripts/run_alpasim_env.sh",
        {"NUREC_RUNS": "01mcc5rm000000000000000008", "REWARD_FILE": "s3://gpu-bucket/datasets/reward.yaml"},
        "FAIL: REWARD_FILE must be in s3://gpu-bucket/datasets/, with REWARD_FILE_SHA256",
    ),
]


@pytest.mark.parametrize(
    "path, env, said", REFUSED_AFTER_CLAIM, ids=[f"{Path(p).name}-{'+'.join(e)}" for p, e, _ in REFUSED_AFTER_CLAIM]
)
def test_a_runner_that_refuses_a_value_after_its_claim_ends_its_run_and_shuts_down(tmp_path, path, env, said):
    """Its EXIT trap makes the status final and uploads the log."""
    _ended(_launched(tmp_path, path, pins=True, **env), path, said)


def test_a_nurec_seed_on_a_sequence_without_a_lidar_ends_its_run_and_shuts_down(tmp_path):
    """Without a lidar, the camera-only recipe would replace the seed."""
    seq = {"gpu-bucket/datasets/seq/seq.json": json.dumps({"component_stores": [{"components": {"cameras": {}}}]})}
    path = "scripts/run_nurec.sh"
    launched = _launched(
        tmp_path, path, pins=True, files=seq, DATASET_S3="s3://gpu-bucket/datasets/seq/", INSTANT_NUREC="1"
    )
    _ended(launched, path, "FAIL: INSTANT_NUREC=1 needs a lidar")


def test_bucket_deployments_ship_the_helper(default_asm):
    """A source added or dropped changes the count. The Ingest bundle holds the 6 data-lake fill files only with a
    caption path."""
    no_fill = cfn.synth({"autoCaption": "false"})
    for stack, cid, asm, count in (
        ("PhysicalAiAutoBase", "Scripts", default_asm, 9),
        ("PhysicalAiAutoIngest", "PipelineCode", default_asm, 19),
        ("PhysicalAiAutoIngest", "PipelineCode", no_fill, 13),
    ):
        res = [r for lid, r in asm.resources(stack, "Custom::CDKBucketDeployment").items() if lid.startswith(cid)]
        assert res, (stack, cid)
        keys = res[0]["Properties"]["SourceObjectKeys"]
        assert len(keys) == count, keys


def test_the_deployed_build_info_carries_the_digest_of_the_shipped_scripts(default_asm):
    """_build.json holds scripts_sha256 and pins_sha256. A later source replaces a key, and catalog.env is not in
    scripts_sha256. Without them, every run.json has an incomplete identity."""
    from stacks import pins

    (dep,) = [
        r
        for lid, r in default_asm.resources("PhysicalAiAutoBase", "Custom::CDKBucketDeployment").items()
        if lid.startswith("Scripts")
    ]
    files, info = {}, None
    for k in dep["Properties"]["SourceObjectKeys"]:
        d = default_asm.outdir / f"asset.{k.removesuffix('.zip')}"
        for p in (p for p in d.rglob("*") if p.is_file()):
            rel = p.relative_to(d).as_posix()
            if rel == "lineage/_build.json":
                info = json.loads(p.read_text())
            elif rel != "catalog.env":
                files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    want = hashlib.sha256("".join(f"{k}\t{v}\n" for k, v in sorted(files.items())).encode("utf-8")).hexdigest()
    assert info and {"stages.py", "pins.env", "lineage/run_manifest.py"} <= set(files)
    assert (info["scripts_sha256"], info["pins_sha256"]) == (want, pins.source_sha256())


# ---------------------------------------------------------------------------------------------------------
# Lineage builder: real edges from qc.json / manifest.json / run.json (no dead prefixes)
# ---------------------------------------------------------------------------------------------------------
class FakeS3:
    def __init__(self, objects: dict[str, dict[str, bytes]]):
        self.objects = objects

    def get_paginator(self, _name):
        return self

    def paginate(self, Bucket, Prefix="", Delimiter=None):
        keys = sorted(k for k in self.objects.get(Bucket, {}) if k.startswith(Prefix))
        if Delimiter:
            subs = sorted(
                {
                    Prefix + k[len(Prefix) :].split(Delimiter, 1)[0] + Delimiter
                    for k in keys
                    if Delimiter in k[len(Prefix) :]
                }
            )
            yield {"CommonPrefixes": [{"Prefix": p} for p in subs]}
            return
        yield {
            "Contents": [
                {
                    "Key": k,
                    "Size": len(self.objects[Bucket][k]),
                    "LastModified": dt.datetime(2026, 10, 16, tzinfo=dt.timezone.utc),
                }
                for k in keys
            ]
        }

    def get_object(self, Bucket, Key):
        try:
            body = self.objects[Bucket][Key]
        except KeyError:
            err = Exception("NoSuchKey")
            err.response = {"Error": {"Code": "NoSuchKey"}}
            raise err

        class B:
            def read(self_inner):
                return body

        return {"Body": B()}


def _ids(n):
    return [layout.new_run_id(ms=1_700_000_000_000, rnd=i) for i in range(1, n + 1)]


def _run_json(stage, run_id, bucket, inputs=(), outputs=(), parents=()):
    return json.dumps(
        {
            "schema": rm.SCHEMA,
            "schema_version": 1,
            "stage": stage,
            "run_id": run_id,
            "status": "SUCCEEDED",
            "exit_code": 0,
            "run_uri": f"s3://{bucket}/{layout.run_prefix(stage, run_id)}",
            "inputs": list(inputs),
            "outputs": list(outputs),
            "parents": list(parents),
            "code": {"git_sha": "abc"},
            "compute": {"instance_type": "g6e.4xlarge"},
        }
    ).encode()


def _status_rec(stage, rid, region="us-east-2"):
    return layout.status_key(stage, rid), json.dumps(
        {"stage": stage, "run_id": rid, "region": region, "bucket": layout.stage_bucket(stage)}
    ).encode()


def _put(lake, gpu, stage, rid, raw=None, **kw):
    """A run's run.json and status record, as the builder reads them."""
    store, name = (lake, "lake") if layout.stage_bucket(stage) == "datalake" else (gpu, "gpu")
    prefix = layout.run_prefix(stage, rid)
    store[prefix + "run.json"] = raw if raw is not None else _run_json(stage, rid, name, **kw)
    lake.__setitem__(*_status_rec(stage, rid))
    return prefix


def _usdz(rid):
    return f"s3://gpu/{layout.run_prefix('nurec', rid)}output/last.usdz"


def test_build_lineage_graph():
    c1, t1, t3, a2, n0, *bad = _ids(11)
    clip = "clips/source=own/drive_id=drv1/window=4s/clip=000000/cam.captions.json"
    lake = {
        "raw/drive001/cam.mp4": b"v",
        "validated/drive001/cam.mp4.qc.json": json.dumps(
            {"verdict": "PASS", "s3_source": "s3://lake/raw/drive001/cam.mp4"}
        ).encode(),
        "clips/drive001/cam/clip_0000.mp4": b"c",
        "clips/drive001/cam/manifest.json": json.dumps({"source": "s3://lake/raw/drive001/cam.mp4"}).encode(),
        clip: b"{}",
    }
    gpu = {}
    _put(
        lake,
        gpu,
        "caption",
        c1,
        inputs=[{"uri": "s3://lake/clips/drive001/cam/manifest.json", "name": "m"}],
        outputs=[{"uri": f"s3://lake/{clip}", "name": "captions"}],
    )
    t1p = layout.run_prefix("transfer", t1)
    _put(
        lake,
        gpu,
        "transfer",
        t1,
        inputs=[
            {"uri": "s3://gpu/clips/drive001/cam/clip_0000.mp4", "name": "clip"},
            {"uri": "s3://gpu/clips/own/x.mp4", "name": "gpu-only clip"},
        ],
        outputs=[
            {
                "uri": f"s3://gpu/{t1p}outputs/",
                "name": "outputs",
                "objects": [{"key": f"{t1p}outputs/a.mp4", "etag": "e"}],
            }
        ],
    )
    # a failed run's empty output prefix gives no node
    t3p = layout.run_prefix("transfer", t3)
    _put(
        lake,
        gpu,
        "transfer",
        t3,
        outputs=[
            {"uri": f"s3://gpu/{t3p}outputs/", "name": "outputs", "resolved": True, "object_count": 0, "objects": []}
        ],
    )
    _put(
        lake,
        gpu,
        "alpasim",
        a2,
        inputs=[{"uri": _usdz(n0), "name": "usdz"}],
        parents=[{"stage": "nurec", "run_id": n0, "run_uri": f"s3://gpu/{layout.run_prefix('nurec', n0)}"}],
    )
    # malformed records (runtimes can write runs/*) are skipped, not fatal
    for rid, body in zip(
        bad,
        (
            b"[1, 2]",
            json.dumps({"schema": rm.SCHEMA, "run_id": "x"}).encode(),
            json.dumps({"schema": rm.SCHEMA, "stage": "transfer", "run_id": "b3", "inputs": ["not-a-dict"]}).encode(),
            json.dumps({"schema": rm.SCHEMA, "stage": "transfer", "run_id": "b4", "inputs": [{}]}).encode(),
        ),
    ):  # empty :ID would fail the load
        _put(lake, gpu, "transfer", rid, raw=body)
    g, runs, io, n = bl.build_graph(FakeS3({"lake": lake}), "lake", FakeS3({"gpu": gpu}), "gpu")
    assert n == 4 and {r["run_key"] for r in runs} == {
        f"run:caption/{c1}",
        f"run:transfer/{t1}",
        f"run:transfer/{t3}",
        f"run:alpasim/{a2}",
    }
    assert f"s3://gpu/{t3p}outputs/" not in g.nodes
    edges = {(e[":START_ID"], e[":TYPE"], e[":END_ID"]) for e in g.edges.values()}
    raw = "s3://lake/raw/drive001/cam.mp4"
    assert ("s3://lake/validated/drive001/cam.mp4.qc.json", "DERIVED_FROM", raw) in edges
    assert ("s3://lake/clips/drive001/cam/manifest.json", "DERIVED_FROM", raw) in edges
    assert (
        "s3://lake/clips/drive001/cam/clip_0000.mp4",
        "DERIVED_FROM",
        "s3://lake/clips/drive001/cam/manifest.json",
    ) in edges
    assert (f"run:caption/{c1}", "USED", "s3://lake/clips/drive001/cam/manifest.json") in edges
    assert (f"s3://lake/{clip}", "GENERATED_BY", f"run:caption/{c1}") in edges
    assert (
        "s3://gpu/clips/drive001/cam/clip_0000.mp4",
        "COPY_OF",
        "s3://lake/clips/drive001/cam/clip_0000.mp4",
    ) in edges
    assert "s3://lake/clips/own/x.mp4" not in g.nodes  # no COPY_OF to a data-lake key that does not exist
    assert (f"s3://gpu/{t1p}outputs/a.mp4", "GENERATED_BY", f"run:transfer/{t1}") in edges
    assert (f"run:alpasim/{a2}", "CHILD_OF", f"run:nurec/{n0}") in edges
    assert (f"run:transfer/{t1}", "RAN_IN", "stage:5") in edges
    # no dead-prefix stages: every asset comes from a real prefix or a run.json
    assert not [n for n in g.nodes if n.startswith("asset:")]
    assert {r["direction"] for r in io} == {"in", "out"}
    # Neptune openCypher CSV headers
    nodes_csv = bl.to_csv(list(g.nodes.values()), bl.NODE_FIELDS).splitlines()[0]
    assert nodes_csv.startswith(":ID,:LABEL,") and bl.EDGE_FIELDS[:4] == [":ID", ":START_ID", ":END_ID", ":TYPE"]
    assert "load_gen:String" in bl.NODE_FIELDS and "load_gen:String" in bl.EDGE_FIELDS


def test_lineage_takes_the_run_identity_from_the_status_key():
    """run.json content is untrusted. A parent entry adds only a CHILD_OF edge, and URIs cannot name run: / stage:
    nodes."""
    a2, t9, t8, evil, c1 = _ids(5)
    real = _run_json("alpasim", a2, "gpu", [{"uri": _usdz(c1), "name": "usdz"}])
    spoof = json.loads(
        _run_json(
            "alpasim",
            a2,
            "gpu",
            [{"uri": "s3://gpu/clips/other.mp4", "name": "clip"}],
            parents=[{"stage": "annotation", "run_id": "a-1"}],
        )
    )
    spoof.update(status="FAKE", run_uri="s3://gpu/fake/", code={"git_sha": "evil"})
    lake, gpu = {}, {}
    _put(lake, gpu, "alpasim", a2, raw=real)
    _put(lake, gpu, "transfer", evil, raw=json.dumps(spoof).encode())  # written under another run's key
    _put(lake, gpu, "transfer", t8, inputs=[{"uri": f"run:alpasim/{a2}", "name": "x"}])
    _put(
        lake,
        gpu,
        "transfer",
        t9,
        inputs=[{"uri": "s3://gpu/clips/x.mp4", "name": "clip"}],
        parents=[{"stage": "alpasim", "run_id": a2, "run_uri": "s3://gpu/fake/"}],
    )
    g, runs, io, n = bl.build_graph(FakeS3({"lake": lake}), "lake", FakeS3({"gpu": gpu}), "gpu")
    assert n == 2 and sorted(r["run_key"] for r in runs) == sorted([f"run:alpasim/{a2}", f"run:transfer/{t9}"])
    node = g.nodes[f"run:alpasim/{a2}"]
    assert node["uri:String"] == f"s3://gpu/{layout.run_prefix('alpasim', a2)}" and node["status:String"] == "SUCCEEDED"
    assert node["git_sha:String"] == "abc"
    edges = {(e[":START_ID"], e[":TYPE"], e[":END_ID"]) for e in g.edges.values()}
    assert (f"run:alpasim/{a2}", "USED", "s3://gpu/clips/other.mp4") not in edges
    assert (f"run:alpasim/{a2}", "CHILD_OF", "run:annotation/a-1") not in edges
    assert (f"run:transfer/{t9}", "CHILD_OF", f"run:alpasim/{a2}") in edges  # its own claim, as an edge only
    assert not [r for r in io if r["run_key"] == f"run:alpasim/{a2}" and "other" in r["uri"]]
    # a parent read after its child still gets its own values
    lake2, gpu2 = {}, {}
    _put(lake2, gpu2, "alpagym", c1, parents=[{"stage": "alpasim", "run_id": a2, "run_uri": "s3://gpu/fake/"}])
    _put(lake2, gpu2, "alpasim", a2, raw=real)
    g2, *_ = bl.build_graph(FakeS3({"lake": lake2}), "lake", FakeS3({"gpu": gpu2}), "gpu")
    assert g2.nodes[f"run:alpasim/{a2}"]["uri:String"] == f"s3://gpu/{layout.run_prefix('alpasim', a2)}"


def test_lineage_reads_the_run_folder_and_skips_a_record_of_another_run(capsys):
    """The status key sets the run identity and its own outputs."""
    rid, other, a3 = _ids(3)
    nr = layout.run_prefix("nurec", rid)
    usdz = _usdz(rid)

    def record(stage, run_id, folder, inputs=(), outputs=()):
        m = json.loads(_run_json(stage, run_id, "gpu", list(inputs), list(outputs)))
        return json.dumps({**m, "run_uri": f"s3://gpu/{folder}"}).encode()

    lake, gpu = {}, {}
    _put(
        lake,
        gpu,
        "nurec",
        rid,
        raw=record(
            "nurec", rid, nr, outputs=[{"uri": usdz, "name": "usdz"}, {"uri": "s3://gpu/runs/nurec/x/a", "name": "x"}]
        ),
    )
    _put(lake, gpu, "alpasim", other, raw=record("alpasim", rid, nr))  # claims another run
    _put(lake, gpu, "alpasim", a3, inputs=[{"uri": usdz, "name": "usdz"}])
    g, runs, _io, n = bl.build_graph(FakeS3({"lake": lake}), "lake", FakeS3({"gpu": gpu}), "gpu")
    assert n == 2 and {r["run_key"] for r in runs} == {f"run:nurec/{rid}", f"run:alpasim/{a3}"}
    edges = {(e[":START_ID"], e[":TYPE"], e[":END_ID"]) for e in g.edges.values()}
    assert (usdz, "GENERATED_BY", f"run:nurec/{rid}") in edges and (f"run:alpasim/{a3}", "USED", usdz) in edges
    log = capsys.readouterr().out
    assert f"[warn] run:nurec/{rid}: 1 output(s) outside s3://gpu/{nr} skipped" in log
    assert f"claims run alpasim/{rid}, not its prefix alpasim/{other}" in log


def test_lineage_finds_the_runs_through_the_status_records(capsys, monkeypatch):
    """The key sets the run, the record the Region. No run is read twice."""
    a, b, c, d, e = _ids(5)
    lake = dict(
        [
            _status_rec("nurec", a),
            _status_rec("alpasim", b),
            _status_rec("alpasim", c, "eu-west-1"),
            _status_rec("qc", d),
            _status_rec("caption", e),
        ]
    )
    gpu = {}
    _put(lake, gpu, "nurec", a)
    gpu[f"{layout.run_prefix('alpasim', c)}run.json"] = _run_json("alpasim", c, "gpu")  # its record: another Region
    _put(lake, gpu, "caption", e)
    listed, paginate = [], FakeS3.paginate

    def spy(self, Bucket, Prefix="", Delimiter=None):
        listed.append(Prefix)
        return paginate(self, Bucket, Prefix, Delimiter)

    monkeypatch.setattr(FakeS3, "paginate", spy)
    _g, runs, _io, n = bl.build_graph(
        FakeS3({"lake": lake}), "lake", FakeS3({"gpu": gpu}), "gpu", "us-east-2", "us-east-2"
    )
    assert n == 2 and {r["run_key"] for r in runs} == {f"run:nurec/{a}", f"run:caption/{e}"}
    log = capsys.readouterr().out
    assert "run in 'eu-west-1', this build reads us-east-2; skipped" in log
    assert "catalog/status -> 1 run.json (2 records for s3://gpu)" in log  # b has no run.json
    assert not [p for p in listed if p.startswith("runs/")]  # no run folder is listed


def test_lineage_keeps_the_newest_runs_of_a_stage_past_the_cap(monkeypatch):
    ids = [layout.new_run_id(ms=1_700_000_000_000 + n * 1000, rnd=1) for n in range(3)]
    lake = dict(_status_rec("transfer", r) for r in ids)
    monkeypatch.setattr(bl, "MAX_RUNS_PER_STAGE", 2)
    assert bl.status_entries(FakeS3({"lake": lake}), "lake") == {
        "artifacts": [("transfer", ids[1]), ("transfer", ids[2])]
    }


def test_lineage_outputs_stay_in_the_runs_own_prefix(capsys):
    """Auto-captioning may also claim the lake's clips/*.captions.json and *.tags.json (CaptionJobRole's write scope).
    Inputs (USED) are the run's own claim and may name anything."""
    n0, t5, t6, t50, j1 = _ids(5)
    usdz = _usdz(n0)
    t5p = layout.run_prefix("transfer", t5)
    cap = "clips/source=own/drive_id=drv1/window=4s/clip=000000/cam.captions.json"
    lake, gpu = {}, {}
    _put(lake, gpu, "nurec", n0, outputs=[{"uri": usdz, "name": "usdz"}])
    _put(
        lake,
        gpu,
        "transfer",
        t5,
        inputs=[{"uri": usdz, "name": "usdz"}],
        outputs=[
            {
                "uri": f"s3://gpu/{t5p}outputs/",
                "name": "outputs",
                "objects": [
                    {"key": f"{t5p}outputs/a.mp4"},
                    {"key": f"{layout.run_prefix('nurec', n0)}output/last.usdz"},
                ],
            },
            {"uri": usdz, "name": "usdz"},
            {"uri": f"s3://gpu/{layout.run_prefix('transfer', t50)}outputs/b.mp4", "name": "sibling run"},
            {"uri": f"s3://lake/{cap}", "name": "captions"},
            {"uri": "hf://datasets/nvidia/PhysicalAI-AV", "name": "dataset"},
        ],
    )
    # the caption exception is for the data lake only
    _put(lake, gpu, "transfer", t6, outputs=[{"uri": f"s3://gpu/{cap}", "name": "c"}])
    tags = cap.replace(".captions.json", ".tags.json")
    _put(
        lake,
        gpu,
        "caption",
        j1,
        outputs=[
            {"uri": f"s3://lake/{cap}", "name": "c"},
            {"uri": f"s3://lake/{tags}", "name": "tags"},
            {"uri": "s3://lake/clips/drive001/cam/clip_0000.mp4", "name": "x"},
        ],
    )
    g, runs, io, n = bl.build_graph(FakeS3({"lake": lake}), "lake", FakeS3({"gpu": gpu}), "gpu")
    assert n == 4
    made = {(e[":START_ID"], e[":END_ID"]) for e in g.edges.values() if e[":TYPE"] == "GENERATED_BY"}
    assert made == {
        (usdz, f"run:nurec/{n0}"),
        (f"s3://gpu/{t5p}outputs/a.mp4", f"run:transfer/{t5}"),
        (f"s3://lake/{cap}", f"run:caption/{j1}"),
        (f"s3://lake/{tags}", f"run:caption/{j1}"),
    }
    assert (f"run:transfer/{t5}", "USED", usdz) in {
        (e[":START_ID"], e[":TYPE"], e[":END_ID"]) for e in g.edges.values()
    }
    outs = {(r["run_key"], r["uri"]) for r in io if r["direction"] == "out"}
    assert outs == {(rk, u) for u, rk in made}
    log = capsys.readouterr().out
    assert f"[warn] run:transfer/{t5}: 5 output(s) outside s3://gpu/{t5p} skipped" in log
    assert f"[warn] run:transfer/{t6}: 1 output(s)" in log and f"[warn] run:caption/{j1}: 1 output(s)" in log
    assert f"run:nurec/{n0}: " not in log


def test_lineage_traces_requirements_to_results(tmp_path, capsys):
    """Only an alpasim-batch run.json gives Scenario and Result nodes, and none is an asset (safety-evidence.md D6)."""
    lib = tmp_path / "lib.yaml"
    lib.write_text(
        "library:\n  name: core\n  version: 1\ndefaults:\n  drivers: [vavam]\n  rollouts: 1\nruns:\n"
        "  - id: left-turn\n    scenes: [nurec:r1]\n    start_us: 3000000\n"
        "    odd: [weather=rain, critical_objects=pedestrian]\n    requirements: [REQ-1, SYS:2.3]\n"
    )
    items = AB.load_batch(lib)
    runs = AB.expand(items)
    library = AB.load_library(lib, items, runs)
    i7, i8 = _ids(2)
    results = [{**runs[0], "status": "OK", "run_id": i7, "instance": i7, "bucket": "gpu"}]
    ts = layout.new_run_id(ms=1_800_000_000_000, rnd=9)  # the batch's ULID: its folder is of the layout form
    folder = layout.run_prefix("alpasim-batch", ts, "artifacts")
    batch = AB.batch_record(
        results,
        runs,
        library,
        bucket="gpu",
        run_id=ts,
        started=None,
        batch_file="lib.yaml",
        batch_copy="batch.yaml",
        batch_sha256="ab" * 32,
        region=None,
        resolve=False,
    )
    # a result outside the batch prefix, an unlisted scenario, a bad scenario key
    batch["results"] += [
        {**batch["results"][0], "driver": "alpamayo1_5", "uri": f"s3://gpu/{layout.run_prefix('alpasim', i7)}x"},
        {**batch["results"][0], "scenario": "core@1/other"},
    ]
    batch["scenarios"].append({"key": "Core@1/x", "requirements": ["REQ-9"]})
    launch = json.loads(_run_json("alpasim", i7, "gpu", []))
    launch["params"] = {"requirement": "REQ-1,bad id"}
    spoof = json.loads(_run_json("alpasim", i8, "gpu", []))
    spoof["scenarios"], spoof["results"] = batch["scenarios"], batch["results"]
    lake, gpu = {}, {}
    _put(lake, gpu, "alpasim-batch", ts, raw=json.dumps(batch).encode())
    _put(lake, gpu, "alpasim", i7, raw=json.dumps(launch).encode())
    _put(lake, gpu, "alpasim", i8, raw=json.dumps(spoof).encode())
    g, runs_rows, *_ = bl.build_graph(FakeS3({"lake": lake}), "lake", FakeS3({"gpu": gpu}), "gpu")
    edges = {(e[":START_ID"], e[":TYPE"], e[":END_ID"]) for e in g.edges.values()}
    result = f"result:alpasim-batch/{ts}/left-turn/vavam"
    scenario = "scenario:core@1/left-turn"
    assert {e for e in edges if e[1] in ("VERIFIES", "OF", "FROM") or e[0].startswith("result:")} == {
        (f"run:alpasim/{i7}", "VERIFIES", "req:REQ-1"),
        (scenario, "VERIFIES", "req:REQ-1"),
        (scenario, "VERIFIES", "req:SYS:2.3"),
        (result, "OF", scenario),
        (result, "FROM", f"run:alpasim/{i7}"),
        (result, "GENERATED_BY", f"run:alpasim-batch/{ts}"),
    }
    assert ("run:alpasim-batch/" + ts, "CHILD_OF", f"run:alpasim/{i7}") in edges
    assert ("run:alpasim-batch/" + ts, "RAN_IN", "stage:8") in edges
    labels = {n[":ID"]: n[":LABEL"] for n in g.nodes.values()}
    assert {k for k, v in labels.items() if v in bl.EVIDENCE_LABELS} == {"req:REQ-1", "req:SYS:2.3", scenario, result}
    assert g.nodes[result]["uri:String"] == f"s3://gpu/{folder}gates.json"
    nodes = {r[":ID"]: r for r in csv.DictReader(io.StringIO(bl.to_csv(list(g.nodes.values()), bl.NODE_FIELDS)))}
    assert (nodes[scenario]["odd:String"], nodes[scenario]["scene:String"], nodes[scenario]["start_us:Long"]) == (
        "weather=rain;critical_objects=pedestrian",
        "nurec:r1",
        "3000000",
    )
    # no verdict in the graph or lineage.runs: params stay the batch's flat strings
    assert not {k for n in g.nodes.values() for k in n if "status" in k and n[":LABEL"] in bl.EVIDENCE_LABELS}
    batch_row = next(r for r in runs_rows if r["run_key"] == f"run:alpasim-batch/{ts}")
    assert json.loads(batch_row["params"]) == batch["params"]
    log = capsys.readouterr().out
    assert "requirement 'bad id' skipped" in log and "scenario 'Core@1/x' skipped" in log
    assert log.count("result 'core@1/") == 2
    # one id rule with the library and the launch variable
    assert bl.REQ_RE.pattern == AB.L.REQ_RE.pattern and bl.DRIVER_RE.pattern == AB.L.DRIVER_RE.pattern


def test_lineage_links_raw_through_anonymise_to_clips():
    """-c anonymise=true: the clip manifest's source is the blurred video."""
    raw, video = "s3://lake/raw/d/cam.mp4", "s3://lake/anonymised/d/cam.mp4"
    lake = {
        "raw/d/cam.mp4": b"v",
        "validated/d/cam.mp4.qc.json": json.dumps({"verdict": "PASS", "s3_source": raw}).encode(),
        "anonymised/d/cam.mp4": b"a",
        "anonymised/d/cam.mp4.anon.json": json.dumps({"verdict": "PASS", "s3_source": video}).encode(),
        "clips/d/cam/clip_0000.mp4": b"c",
        "clips/d/cam/manifest.json": json.dumps({"source": video}).encode(),
    }
    g, *_ = bl.build_graph(FakeS3({"lake": lake}), "lake", FakeS3({"gpu": {}}), "gpu")
    edges = {(e[":START_ID"], e[":TYPE"], e[":END_ID"]) for e in g.edges.values()}
    assert ("s3://lake/clips/d/cam/manifest.json", "DERIVED_FROM", video) in edges
    assert g.nodes[video][":LABEL"] == "AnonymisedVideo"
    assert g.nodes["s3://lake/anonymised/d/cam.mp4.anon.json"][":LABEL"] == "AnonymiseManifest"


def test_neptune_is_pruned_in_batches_after_the_load(monkeypatch):
    """The loader only upserts. A failed load leaves the previous graph in place."""
    calls, left = [], {"edges": 12000, "nodes": 25000}

    class R:
        def __init__(self, n):
            self.n = n

        def raise_for_status(self):
            pass

        def json(self):
            return {"results": [{"deleted": self.n}]}

    def fake(method, url, service, region, payload=None, headers=None):
        q = payload["query"]
        calls.append(q)
        k = "edges" if "-[r]->" in q else "nodes"
        n = min(left[k], 10000)
        left[k] -= n
        return R(n)

    monkeypatch.setattr(bl, "sigv4_request", fake)
    assert bl.prune_neptune("ep", "2026-10-16T00:00:00Z") == 37000
    assert len(calls) == 5 and all("load_gen <> '2026-10-16T00:00:00Z'" in q for q in calls)
    assert all("DELETE" in q for q in calls)
    with pytest.raises(ValueError):
        bl.prune_neptune("ep", "x' OR 1=1")

    # main() loads before it prunes
    src = Path(bl.__file__).read_text().split("def main():", 1)[1]
    assert src.index("load_neptune(") < src.index("prune_neptune(")


# ---------------------------------------------------------------------------------------------------------
# CDK wiring
# ---------------------------------------------------------------------------------------------------------
def test_auto_caption_chain(full_asm):
    res = full_asm.templates["PhysicalAiAutoIngest"]["Resources"]
    # IngestStack._gpu_queue must keep every deployed logical ID (CaptionQueue: the machine's on-demand queue)
    assert sorted(lid for lid in res if lid.startswith("Caption")) == [
        "CaptionCeOnDemandB25E7027",
        "CaptionCeOnDemandInstanceProfileC0B6BCA6",
        "CaptionCeSpotA1342E2C",
        "CaptionCeSpotInstanceProfile69D6EFEA",
        "CaptionContainerExecutionRoleDefaultPolicy1837C47F",
        "CaptionContainerExecutionRoleE59AF24F",
        "CaptionHostRoleDefaultPolicy8CFC9E2F",
        "CaptionHostRoleE009F2BD",
        "CaptionImageCache70BFCAB6",
        "CaptionJobDefF53F5F9F",
        "CaptionJobRole79FB11DE",
        "CaptionJobRoleDefaultPolicy2A2EAA02",
        "CaptionLt351F0396",
        "CaptionQueueEE9C0988",
        "CaptionQueueSpot00A141C5",
        "CaptionSgB51F7FDC",
        "CaptionStateMachine79582E75",
        "CaptionStateMachineEventsRole99FD5DB4",
        "CaptionStateMachineEventsRoleDefaultPolicy3B090029",
        "CaptionStateMachineLogs07EDED90",
        "CaptionStateMachineRoleDefaultPolicy283FF0E2",
        "CaptionStateMachineRoleE5C4925D",
    ]
    # one caption job per drive: only split.py's clips.json starts it, never a clip or a sidecar
    rules = [r for lid, r in res.items() if r["Type"] == "AWS::Events::Rule" and lid.startswith("OnClipsIndex")]
    assert len(rules) == 1
    pat = rules[0]["Properties"]["EventPattern"]
    assert pat["detail"]["object"]["key"] == [{"wildcard": "clips/*/clips.json"}]
    ces = {
        lid: r
        for lid, r in res.items()
        if r["Type"] == "AWS::Batch::ComputeEnvironment" and lid.startswith("CaptionCe")
    }
    assert len(ces) == 2
    for lid, ce in ces.items():
        assert ce["Properties"]["ComputeResources"]["MinvCpus"] == 0, lid
        assert (
            "paiautonetworkprivatesubnetids" in json.dumps(ce["Properties"]["ComputeResources"]["Subnets"]).lower()
        ), lid
    queues = {
        cfn.base_id(lid): r
        for lid, r in res.items()
        if r["Type"] == "AWS::Batch::JobQueue" and lid.startswith("CaptionQueue")
    }
    for qid, ce in (("CaptionQueue", "CaptionCeOnDemand"), ("CaptionQueueSpot", "CaptionCeSpot")):
        (only,) = queues[qid]["Properties"]["ComputeEnvironmentOrder"]  # one market each: the machine picks
        assert ce in cfn.render(only["ComputeEnvironment"]), qid
    lt = next(r for lid, r in res.items() if r["Type"] == "AWS::EC2::LaunchTemplate" and lid.startswith("CaptionLt"))
    # explicit, not the AMI / account default: the job container must not reach the host role through IMDS
    assert lt["Properties"]["LaunchTemplateData"]["MetadataOptions"]["HttpPutResponseHopLimit"] == 1
    sg = next(r for lid, r in res.items() if r["Type"] == "AWS::EC2::SecurityGroup" and lid.startswith("CaptionSg"))
    assert not sg["Properties"].get("SecurityGroupIngress")
    assert {(e["IpProtocol"], e["FromPort"]) for e in sg["Properties"]["SecurityGroupEgress"]} == {("tcp", 443)}
    # job role: no delete, and only the writes below
    writes = set()
    for st in cfn.allow_statements_for_role(full_asm, "PhysicalAiAutoIngest", "CaptionJobRole"):
        acts = cfn.as_list(st["Action"])
        assert not [a for a in acts if "Delete" in a], acts
        if any(a.startswith("s3:Put") for a in acts):
            writes |= {cfn.render(r).split("}", 1)[-1] for r in cfn.as_list(st["Resource"])}
        assert not [a for a in acts if a.startswith(("ssm:", "secretsmanager:"))], (
            acts
        )  # no token: the model is not gated
    assert writes == {
        "/clips/*.captions.json",
        "/runs/stage=caption/*",
        "/catalog/runs/*",
        "/catalog/status/stage=caption/*",
    }, writes
    # run_caption.sh derives its run ID from the event's time and ID
    target = next(r for lid, r in res.items() if lid.startswith("OnClipsIndex"))["Properties"]["Targets"][0]
    assert "CaptionStateMachine" in json.dumps(target["Arn"])
    paths = target["InputTransformer"]["InputPathsMap"]
    assert sorted(paths.values()) == ["$.detail.object.key", "$.id", "$.time"], paths
    asl = cfn.state_machines(full_asm, "PhysicalAiAutoIngest")["pai-auto-caption"]["asl"]
    env = {
        e["Name"]: e["Value.$"]
        for e in dict(cfn.iter_states(asl))["CaptionOnDemand"]["Parameters"]["ContainerOverrides"]["Environment"]
    }
    assert env == {
        "CAPTION_INDEX_KEY": "$.args.key",
        "PAI_EVENT_TIME": "$.args.time",
        "PAI_EVENT_ID": "$.args.id",
        "RUN_ID": "$.args.run_id",
        "TAGS_ONLY": "$.args.tags_only",
        "MAX_CLIPS": "$.args.max_clips",
        "FORCE": "$.args.force",
    }
    # only `launch caption` sets these. An event job captions its CAPTION_WINDOWS and keeps what is done.
    defaults, inputs = dict(cfn.iter_states(asl))["CaptionDefaults"]["Result"], ("tags_only", "max_clips", "force")
    assert {k: defaults[k] for k in inputs} == dict.fromkeys(inputs, "")


def _caption_limits(asm) -> tuple[int, str, set, int, str]:
    """(the caption job's timeout in s, its CAPTION_TIMEOUT_MIN, the CEs' update timeouts in min, the machine's
    TimeoutSeconds, the job's CAPTION_WINDOWS)."""
    res = asm.resources("PhysicalAiAutoIngest", "AWS::Batch::JobDefinition")
    (jd,) = [r["Properties"] for lid, r in res.items() if lid.startswith("CaptionJobDef")]
    env = {e["Name"]: e["Value"] for e in jd["ContainerProperties"]["Environment"]}
    ces = asm.resources("PhysicalAiAutoIngest", "AWS::Batch::ComputeEnvironment")
    update = {
        r["Properties"]["UpdatePolicy"]["JobExecutionTimeoutMinutes"] for lid, r in ces.items() if "Caption" in lid
    }
    machine = cfn.state_machines(asm, "PhysicalAiAutoIngest")["pai-auto-caption"]["asl"]["TimeoutSeconds"]
    return jd["Timeout"]["AttemptDurationSeconds"], env["CAPTION_TIMEOUT_MIN"], update, machine, env["CAPTION_WINDOWS"]


def test_the_caption_job_limit_and_windows_are_their_settings(default_asm):
    """AWS Batch takes at most 360 minutes as a CE's update timeout. windows = 0 is every window. stacks/context.py
    checks the ranges."""
    from stacks import stage_machine as sm

    other = cfn.synth(config="[stages.captions]\ntimeout_hours = 12\nwindows = 0\n")
    for asm, hours, windows in ((default_asm, 8, "8"), (other, 12, "0")):
        wait = int(hours * 60 * sm.BATCH_ATTEMPTS + sm.capacity_budget("ondemand").to_minutes() + 30) * 60
        want = (hours * 3600, str(hours * 60), {min(hours * 60, 360)}, wait, windows)
        assert _caption_limits(asm) == want, hours


def test_auto_caption_is_on_by_default_and_off_with_false(default_asm):
    res = default_asm.templates["PhysicalAiAutoIngest"]["Resources"]
    assert [l for l in res if l.startswith("OnClipsIndex")] and [l for l in res if l.startswith("CaptionLt")]
    lake = default_asm.templates["PhysicalAiAutoDataLake"]["Resources"]
    assert not [l for l in lake if l.startswith("ClipsReplication")] and "ReplicationConfiguration" not in json.dumps(
        lake
    )
    off = cfn.synth({"autoCaption": "false"}).templates["PhysicalAiAutoIngest"]["Resources"]
    assert not [l for l in off if l.startswith(("OnClipsIndex", "CaptionCe", "CaptionLt", "CaptionQueue"))]


def test_replication_of_clips(full_asm):
    res = full_asm.templates["PhysicalAiAutoDataLake"]["Resources"]
    lake = next(r for lid, r in res.items() if r["Type"] == "AWS::S3::Bucket" and lid.startswith("DataLake"))
    rc = lake["Properties"]["ReplicationConfiguration"]
    # two rules per -c replicaSources source: only the objects tagged pai-pii=redacted or none replicate
    sources = cfn.REPLICA_CONTEXT["replicaSources"].split(",")
    assert [r["Filter"] for r in rc["Rules"]] == [
        {"And": {"Prefix": f"clips/source={src}/", "TagFilters": [{"Key": "pai-pii", "Value": pii}]}}
        for src in sources
        for pii in ("redacted", "none")
    ]
    assert sorted(r["Priority"] for r in rc["Rules"]) == list(range(2 * len(sources)))
    for rule in rc["Rules"]:
        assert rule["DeleteMarkerReplication"] == {"Status": "Disabled"}
        assert cfn.render(rule["Destination"]["Bucket"]).endswith(":s3:::pai-test-gpu-bucket")
        assert rule["Destination"]["EncryptionConfiguration"]["ReplicaKmsKeyID"] == cfn.REPLICA_CONTEXT["replicaKeyArn"]
        assert rule["SourceSelectionCriteria"]["SseKmsEncryptedObjects"]["Status"] == "Enabled"
    acts = set()
    for st in cfn.allow_statements_for_role(full_asm, "PhysicalAiAutoDataLake", "ClipsReplicationRole"):
        acts |= set(cfn.as_list(st["Action"]))
        for r in cfn.as_list(st["Resource"]):
            if "pai-test-gpu-bucket" in cfn.render(r):
                assert cfn.render(r).endswith("pai-test-gpu-bucket/clips/*")
    assert "s3:ReplicateDelete" not in acts and not [a for a in acts if "Delete" in a]


def test_replicate_clips_needs_the_destination():
    with pytest.raises(RuntimeError, match=re.escape("needs [storage.replica] bucket")):
        cfn.synth({"replicateClips": "true"})
    # without anonymisation every clip is unredacted, and the tag rules would copy nothing
    with pytest.raises(RuntimeError, match=re.escape("needs [stages.anonymise] enabled = true")):
        cfn.synth({"replicateClips": "true", **cfn.REPLICA_CONTEXT})
    with pytest.raises(RuntimeError, match=re.escape("needs [storage.replica] sources")):
        cfn.synth({"replicateClips": "true", "anonymise": "true", **cfn.REPLICA_CONTEXT, "replicaSources": ""})
    with pytest.raises(RuntimeError, match=re.escape("[storage.replica] key_arn: expected arn:aws:kms")):
        cfn.synth({"replicateClips": "true", "replicaBucket": "pai-test-gpu-bucket", "replicaKeyArn": "not-an-arn"})


def test_data_lake_read_deploys_after_the_data_lake(full_asm):
    deps = {name: set(a.get("dependencies") or []) for name, a in full_asm.manifest["artifacts"].items()}
    assert (
        "PhysicalAiAutoDataLake" in deps["PhysicalAiAutoBase"]
        and "PhysicalAiAutoDataLake" in deps["PhysicalAiAutoGpuBatch"]
    )
    assert "PhysicalAiAutoArtifacts" in deps["PhysicalAiAutoLineage"]  # reads /pai-auto/artifacts/* (same region)
    assert "PhysicalAiAutoBase" not in deps["PhysicalAiAutoDataLake"]  # replication uses explicit -c values: no cycle


def test_lineage_reads_only_run_json(full_asm):
    gets = []
    for st in cfn.allow_statements_for_role(full_asm, "PhysicalAiAutoLineage", "RunnerRole"):
        for r in cfn.as_list(st["Resource"]):
            rr = cfn.render(r)
            if "paiautoartifactsbucket" in rr:
                gets.append((tuple(cfn.as_list(st["Action"])), rr.rsplit("}", 1)[-1], st.get("Condition")))
    assert (("s3:GetObject",), "/runs/*/run.json", None) in gets
    assert (("s3:ListBucket",), "", {"StringLike": {"s3:prefix": ["runs/*"]}}) in gets
    assert len(gets) == 2, gets


def _refs(value) -> set[str]:
    out = set()
    if isinstance(value, dict):
        if "Ref" in value:
            out.add(value["Ref"])
        if "Fn::GetAtt" in value:
            ga = value["Fn::GetAtt"]
            out.add(ga[0] if isinstance(ga, list) else ga.split(".")[0])
        if "Fn::Sub" in value:
            tmpl = value["Fn::Sub"][0] if isinstance(value["Fn::Sub"], list) else value["Fn::Sub"]
            out |= {m.split(".")[0] for m in re.findall(r"\$\{([^}!]+)\}", tmpl)}
        for v in value.values():
            out |= _refs(v)
    elif isinstance(value, list):
        for v in value:
            out |= _refs(v)
    return out


@pytest.mark.parametrize("stack", sorted(cfn.ALL_STACKS))
def test_no_dependency_cycles(full_asm, stack):
    """CloudFormation rejects a circular dependency, e.g. bucket -> replication policy -> bucket."""
    res = full_asm.templates[stack]["Resources"]
    graph = {
        lid: (set(cfn.as_list(r.get("DependsOn"))) | _refs(r.get("Properties") or {})) & set(res)
        for lid, r in res.items()
    }
    try:
        graphlib.TopologicalSorter(graph).prepare()
    except graphlib.CycleError as e:
        pytest.fail(f"{stack}: dependency cycle {' -> '.join(e.args[1])}")


def test_lineage_without_runs_context_reads_only_the_data_lake():
    """No PhysicalAiAutoBase dependency, so a split-Region deploy works."""
    asm = cfn.synth({"lineage": "true"})
    deps = set(asm.manifest["artifacts"]["PhysicalAiAutoLineage"].get("dependencies") or [])
    assert "PhysicalAiAutoBase" not in deps
    text = json.dumps(asm.templates["PhysicalAiAutoLineage"])
    assert "run.json" not in text and "--runs-bucket" not in text


def test_lineage_explicit_runs_bucket():
    ctx = {"lineage": "true", "runsBucket": "pai-test-gpu-bucket", "runsKeyArn": cfn.REPLICA_CONTEXT["replicaKeyArn"]}
    asm = cfn.synth(ctx)
    deps = set(asm.manifest["artifacts"]["PhysicalAiAutoLineage"].get("dependencies") or [])
    assert "PhysicalAiAutoBase" not in deps
    text = json.dumps(asm.templates["PhysicalAiAutoLineage"])
    assert "pai-test-gpu-bucket/runs/*/run.json" in text and "s3.us-west-2.amazonaws.com" in text
    assert "--runs-region us-west-2" in text


# --- `track log`: run.json into MLflow (scripts/track.py, docs/deploy-and-run.md) -----------------------------------
APP_ARN = f"arn:aws:sagemaker:us-west-2:{cfn.TEST_ACCOUNT}:mlflow-app/app-0123abcd"
# Synthetic records and log lines (no real results)
TRK, TRK_NUREC, TRK_OTHER = (layout.new_run_id(ms=1_800_000_000_000, rnd=n) for n in (11, 12, 13))  # tracked runs
ALPAGYM_RECORDS = [
    ["param", "steps", "2"],
    ["param", "bad@name", "x"],
    ["input", f"s3://gpu-bucket/{layout.run_prefix('nurec', TRK_NUREC)}artifacts/last.usdz", "scene_usdz"],
    ["input", "hf://nvidia/Alpamayo-1.5-10B", "initial_weights", "c0ffee"],
    ["model", "nvidia/Alpamayo-1.5-10B", "", "hf"],
    ["output", f"s3://gpu-bucket/{layout.run_prefix('alpagym', TRK)}driver/", "alpasim_driver"],
]
ALPAGYM_LOG = [
    "[rank0] Step: 1/2, Reward Mean: 0.25, Average loss: 1.5, Iteration time: 12.5s.\n",
    "a line without a step\n",
    "Step: 2/2, Reward Mean: 0.5, Average loss: nan, Iteration time: 11.0s.\n",
]


def _tracked_run(stage, run_id=TRK, records=(), exit_code=0, folder=None):
    return rm.build(
        [list(r) for r in records],
        stage=stage,
        run_id=run_id,
        run_uri=f"s3://gpu-bucket/{folder or layout.run_prefix(stage, run_id)}",
        started="2026-01-01T00:00:00Z",
        finished="2026-01-01T01:00:00Z",
        exit_code=exit_code,
        status=None,
        build_info={"git_sha": "abc123", "git_dirty": False},
        resolve=False,
        compute={"instance_type": "g6e.12xlarge", "market": "spot", "region": "us-east-2"},
    )


def test_track_alpagym_curve_only_with_results():
    run = _tracked_run("alpagym", records=ALPAGYM_RECORDS)
    assert TR.check_record(run, "gpu-bucket", "alpagym", TRK) is None
    on = TR.build_record(run, {"alpagym.log": iter(ALPAGYM_LOG)}, True)
    assert sorted(on["metrics"]) == [
        ("average_loss", 1.5, 1),
        ("duration_s", 3600.0, 0),
        ("iteration_time", 11.0, 2),
        ("iteration_time", 12.5, 1),
        ("reward_mean", 0.25, 1),
        ("reward_mean", 0.5, 2),
    ]
    assert on["tags"]["pai.parent.nurec"] == TRK_NUREC
    assert on["tags"]["pai.input.initial_weights"] == "hf://nvidia/Alpamayo-1.5-10B@c0ffee"
    assert on["tags"]["pai.results"] == "logged" and on["status"] == "FINISHED"
    assert on["params"] == {"steps": "2"} and on["dropped"] == 1  # a name MLflow refuses is dropped, never sent
    elsewhere = _tracked_run(
        "alpagym",
        records=[
            *ALPAGYM_RECORDS[:-1],
            ["output", f"s3://gpu-bucket/{layout.run_prefix('alpagym', TRK_OTHER)}driver/", "alpasim_driver"],
        ],
    )
    # an output tag names only the run's own folder
    assert on["tags"]["pai.output.alpasim_driver"] == run["run_uri"] + "driver/"
    assert "pai.output.alpasim_driver" not in TR.build_record(elsewhere, {}, True)["tags"]
    # results off: only the run's facts and the result URIs go in
    assert TR.wanted_files("alpagym", False) == ()
    off = TR.build_record(run, {}, False)
    assert off["metrics"] == [("duration_s", 3600.0, 0)]
    assert off["tags"]["pai.results"] == "withheld"
    assert off["tags"]["pai.result.alpagym.log"] == f"s3://gpu-bucket/{layout.run_prefix('alpagym', TRK)}alpagym.log"


def test_track_alpasim_metrics_are_the_batch_summary():
    run = _tracked_run("alpasim", records=[["param", "driver", "vavam"]])
    doc = {
        "metrics_results": [
            {
                "collision_any": 0.5,
                "collision_any_std": 0.1,
                "progress": 0.75,
                "bad;name": 1.0,
                "nan_metric": float("nan"),
                "flag": True,
            }
        ]
    }
    rec = TR.build_record(run, {"aggregate/results-summary.json": doc}, True)
    means, _rows = AB.parse_summary(doc)
    assert (
        {k: v for k, v, step in rec["metrics"] if k != "duration_s"}
        == means
        == {"collision_any": 0.5, "progress": 0.75}
    )
    assert {step for *_, step in rec["metrics"]} == {0}


def test_track_alpamayo2edge_logs_the_bench_means_and_the_judge_block_with_its_contracts():
    """A failed judge gives no judge metrics. The score contracts are params, logged also without results."""
    rb, rf = "1" * 64, "2" * 64
    run = _tracked_run(
        "alpamayo2edge", records=[["param", "judge_rb_contract", rb], ["param", "judge_rf_contract", rf]]
    )
    judge = {
        "status": "scored",
        "rb": {"scored": 3, "mean": 0.25, "best_mean": 0.5},
        "rf": {"scored": 0, "mean": None, "best_mean": None},
        "nominal_skipped": 2,
        "contract": {},
    }
    doc = {"min_ade_m_mean": 1.25, "min_fde_m_mean": float("nan"), "judge": judge}
    rec = TR.build_record(run, {"result.json": doc}, True)
    assert {k: v for k, v, _ in rec["metrics"] if k != "duration_s"} == {
        "min_ade_m_mean": 1.25,
        "judge_rb_mean": 0.25,
        "judge_rb_best_mean": 0.5,
        "judge_rb_scored": 3.0,
        "judge_rf_scored": 0.0,
        "judge_nominal_skipped": 2.0,
    }
    failed = TR.build_record(run, {"result.json": {**doc, "judge": {**judge, "status": "failed"}}}, True)
    assert [k for k, *_ in failed["metrics"]] == ["duration_s", "min_ade_m_mean"]
    early = TR.build_record(run, {"result.json": None}, True)  # a bench that stopped before it wrote result.json
    assert [k for k, *_ in early["metrics"]] == ["duration_s"]
    off = TR.build_record(run, {}, False)
    assert off["params"] == {"judge_rb_contract": rb, "judge_rf_contract": rf}
    assert TR.wanted_files("alpamayo2edge", False) == ()


def test_track_logs_each_run_once():
    """Identity: stage + run ID + started. A deleted run never comes back. Runtime roles write run.json, so one that
    names another run or is read outside its layout folder is refused."""
    done = {"results": "withheld", "deleted": False, "finished": True}
    assert TR.action(None, False) == "new"
    assert TR.action(done, True) == "results"
    assert TR.action(done, False) == "skip"
    assert TR.action({**done, "results": "logged"}, True) == "skip"
    assert TR.action({**done, "deleted": True}, True) == "skip"
    assert TR.action({**done, "finished": False}, False) == "new"
    run = _tracked_run("alpasim")
    assert TR.identity(run) == ("alpasim", TRK, "2026-01-01T00:00:00Z")
    here = ("gpu-bucket", "alpasim", TRK)
    assert (
        TR.check_record(run, *here) is None and TR.check_record(run, *here, layout.run_prefix("alpasim", TRK)) is None
    )
    assert TR.check_record(run, *here, "runs/alpasim/x/"), "read elsewhere, it names another folder"
    for bad in (
        {**run, "stage": "alpagym"},
        {**run, "run_id": TRK_OTHER},
        {**run, "run_uri": f"s3://gpu-bucket/{layout.run_prefix('alpasim', TRK_OTHER)}"},
        {**run, "started": None},
        {**run, "schema": "other"},
        None,
    ):
        assert TR.check_record(bad, *here), bad
    assert TR.check_record(run, "other-bucket", "alpasim", TRK)
    assert (
        TR.check_record(_tracked_run("alpasim", run_id="../x", folder="runs/x/"), "gpu-bucket", "alpasim", "../x")
        == "unsafe run ID"
    )


def test_track_takes_the_runs_from_the_status_records(monkeypatch):
    """The key sets the run ID. Without --lake-bucket it refuses to list."""
    new = layout.new_run_id(ms=1_800_000_000_000, rnd=7)
    other = layout.new_run_id(ms=1_800_000_100_000, rnd=9)
    keys = [layout.status_key("alpasim", new), layout.status_key("alpasim", other), "catalog/status/stage=alpasim/x"]
    recs = {f"s3://lake/{keys[0]}": {}, f"s3://lake/{keys[1]}": {"region": "eu-west-1"}}
    monkeypatch.setattr(TR.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": json.dumps(keys)})())
    monkeypatch.setattr(TR.L, "read_json_s3", lambda uri, region: recs.get(uri))
    assert TR.status_runs("lake", "alpasim", "us-east-2", "us-east-2") == [new]
    assert TR.status_runs("lake", "alpasim", None) == [new, other]
    args = type("A", (), {"bucket": "gpu", "region": None, "lake_bucket": "lake", "lake_region": None})()
    assert TR.run_list(args, "alpasim") == [new, other]
    code = TR.main(["log", "--bucket", "gpu-bucket", "--tracking-uri", "http://127.0.0.1:5000"])
    assert code == 2


def test_track_sends_results_only_where_the_owner_allows():
    """The App takes results only when its tracking/results switch says true (missing or unreadable is off), and
    refuses --results. A self-hosted server is reached on 127.0.0.1 only (docs/deploy-and-run.md)."""
    assert TR.check_tracking_uri(APP_ARN) == "us-west-2"
    assert TR.check_tracking_uri("http://127.0.0.1:5000") is None
    for uri in (
        "http://10.0.0.5:5000",
        "https://mlflow.example.com",
        "http://localhost.example:80",
        "file:///tmp/x",
        "http://127.0.0.1:5000@example.com",
        "http://127.0.0.1.example.com:80",
    ):
        with pytest.raises(ValueError):
            TR.check_tracking_uri(uri)
    regions = []

    def switch(value):
        return lambda region: regions.append(region) or value

    assert TR.results_allowed(APP_ARN, False, switch("true")) is True and regions == ["us-west-2"]
    assert TR.results_allowed(APP_ARN, False, switch("false")) is False
    assert TR.results_allowed(APP_ARN, False, switch(None)) is False
    with pytest.raises(ValueError):
        TR.results_allowed(APP_ARN, True, switch("true"))
    assert TR.results_allowed("http://127.0.0.1:5000", True, switch("false")) is True
    assert TR.results_allowed("http://127.0.0.1:5000", False, switch("true")) is False


def test_track_log_dry_run_installs_and_sends_nothing(tmp_path):
    """DRY_RUN=1 prints the scripts/track.py call before venv()."""
    repo, bindir = tmp_path / "repo", tmp_path / "fakebin"
    for rel in ("bin/track.sh", "bin/lib/contract.sh", "bin/lib/region.sh", *CLI_FILES):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, repo / rel)
    bindir.mkdir()
    write_exe(
        bindir,
        "aws",
        'case "$*" in *artifacts/bucket*) echo gpu-bucket ;; *datalake/bucket*) echo lake-bucket ;; '
        "*) exit 1 ;; esac\n",
    )
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "REGION": "us-east-2",
        "DRY_RUN": "1",
        "TRACKING_URI": "http://127.0.0.1:5000",
        "RESULTS": "true",
    }
    r = subprocess.run(["bash", str(repo / "bin/track.sh"), "log"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and not (repo / ".venv-tracking").exists() and "--results" in r.stdout, r.stderr
    assert "--lake-bucket lake-bucket --lake-region us-east-2" in r.stdout

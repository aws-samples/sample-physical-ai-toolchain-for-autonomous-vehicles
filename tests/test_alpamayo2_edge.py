"""Alpamayo 2 Edge: the bench, its launcher, the videos, the sample sets and the SFT. Offline: fake aws and upstream
modules, no GPU (docs/design/alpamayo2-edge.md)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import types
import zlib

import numpy as np
import pytest
from PIL import Image

import cfn
from helpers import cli_command, code_only, fake_aws_cli, load_module, run_python, script_default, write_exe
from pipeline_cli.lib import launch, runs
from pipeline_cli.ui import app
from stacks import layout, pins

ROOT = cfn.REPO_ROOT
COMMIT = re.compile(r"[0-9a-f]{40}")
BENCH = "scripts/alpamayo2edge_bench.sh"
SFT = "scripts/alpamayo2edge_sft.sh"


def test_the_pins_render_with_their_licence_record_and_the_model_is_not_gated():
    """(D5, D6)"""
    recs = {r.name: r for r in pins.records()}
    rev, ref = recs["A2E_REV"], recs["A2E_REF"]
    assert rev.meta["repo"] == "nvidia/Alpamayo2-Edge" and ref.meta["repo"].endswith("/NVlabs/alpamayo2-edge.git")
    env = pins.env()
    assert COMMIT.fullmatch(env["PIN_A2E_REV"]) and env["PIN_A2E_REV"] == rev.value
    assert COMMIT.fullmatch(env["PIN_A2E_REF"]) and env["PIN_A2E_REF"] == ref.value
    licences = (ROOT / "THIRD_PARTY_LICENSES.md").read_text()
    for r in (rev, ref):
        row = next(x for x in licences.splitlines() if f"`{r.value[:12]}` (`{r.name}`)" in x)
        assert r.value in row, r.name  # the licence source is read at the pin
    assert "nvidia/Alpamayo2-Edge" not in {e["repo"] for e in pins.HF_GATED}
    assert "nvidia/Alpamayo2-Edge" not in {m["repo_id"] for m in pins.cache_manifest()["models"].values()}


def _licence_check_line(text: str, call: str) -> str:
    """The licence check line of `call`."""
    (line,) = [x for x in text.splitlines() if call in x]
    assert line.endswith("exit 1; }"), "a failed licence check stops the run"
    return line


def test_the_bench_is_dispatched_pinned_and_checks_the_dataset_licence_first():
    """A sample set checks only the HF token, not the dataset licence. Only upstream's lock installs (D3)."""
    assert script_default(BENCH, "A2E_REV") == pins.env()["PIN_A2E_REV"]
    assert script_default(BENCH, "A2E_REF") == pins.env()["PIN_A2E_REF"]
    assert script_default(BENCH, "A15_NOTEBOOK_REF") == script_default(
        "scripts/alpamayo15_bench.sh", "A15_NOTEBOOK_REF"
    )
    assert script_default(BENCH, "HF_DATASET_REV") == pins.HF_DATASETS["nvidia/PhysicalAI-Autonomous-Vehicles"]
    text = code_only((ROOT / BENCH).read_text())
    check = text.index(_licence_check_line(text, 'hf_token_check ${LICENCES[@]+"${LICENCES[@]}"}'))
    assert check < min(text.index(s) for s in ("git init", "uv sync", 'bench2edge.py" download'))
    assert text.index('LICENCES=(nvidia/PhysicalAI-Autonomous-Vehicles)\n[ -z "$SAMPLES" ] || LICENCES=()') < check
    assert "uv sync --locked --no-dev --extra dataset --no-install-project" in text
    assert "--extra flash" not in text
    # --no-config: a [tool.uv] constraint of the folder's project that is not pinned with == (the AlpaSim checkout has
    # one) would make --require-hashes refuse the installs
    assert all(
        "uv --no-config pip install" in x and "--require-hashes" in x
        for x in text.replace("\\\n", " ").splitlines()
        if "pip install" in x
    )
    # the build code of the sync never gets the HF token
    for build in [x for x in text.splitlines() if "uv sync" in x or "pip install" in x]:
        assert build.lstrip("{&& ").startswith("env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN "), build
    # only the pinned commit, by name, checked after the checkout (no full clone)
    assert (
        'fetch -q --depth 1 origin "$A2E_REF"' in text and '[ "$(git -C "$CODE" rev-parse HEAD)" = "$A2E_REF" ]' in text
    )
    assert "git clone" not in text


def test_the_one_sdist_builds_with_hash_pinned_build_tools():
    """The sdist is antlr4-python3-runtime. It builds with no build isolation, so no unpinned backend runs (D5)."""
    lock = (ROOT / "scripts/alpamayo2edge/build-requirements.txt").read_text()
    reqs = re.findall(r"^([a-z0-9-]+)==[0-9.]+ \\\n +--hash=sha256:[0-9a-f]{64}$", lock, re.M)
    assert reqs == ["setuptools", "wheel", "antlr4-python3-runtime"]
    assert any(r.name == "ALPAMAYO2EDGE_BUILD_LOCK" for r in pins.records())
    text = code_only((ROOT / BENCH).read_text()).replace("\\\n", " ")
    sync = next(x for x in text.splitlines() if "uv sync" in x)
    assert "--no-install-package antlr4-python3-runtime" in sync
    assert re.search(
        r"uv --no-config pip install .*--require-hashes --no-deps +--only-binary=:all: -r \"\$BUILD_TOOLS\"", sync
    )
    assert re.search(
        r"uv --no-config pip install .*--require-hashes --no-deps +--no-build-isolation --only-binary=:all: "
        r"--no-binary=antlr4-python3-runtime -r \"\$BUILD_REQ\"",
        sync,
    )


def test_the_bench_runs_on_one_gpu_unless_the_operator_asks(tmp_path):
    """More than one GPU, or none, stops it before any download. any-gpu runs on GPU 0, and no-video and judge are the
    only other words (D3)."""
    text = (ROOT / BENCH).read_text()
    fn = re.search(r"^gpu_check\(\) \{.*?^\}\n", text, re.M | re.S).group(0)
    words = re.search(r'^ANY_GPU="" VIDEO=1 JUDGE=0\n.*?^done\n', text, re.M | re.S).group(0)
    assert text.index(words) < text.index('gpu_check "$ANY_GPU" || exit 1') < text.index("PINS_ENV=$(mktemp)")
    script, lib = tmp_path / "words.sh", tmp_path / "gpu_check.sh"
    script.write_text(words + 'echo "$ANY_GPU $VIDEO $JUDGE"\n')
    lib.write_text(fn)
    for args, out in (("t1", " 1 0"), ("t1 any-gpu no-video", "any-gpu 0 0"), ("t1 judge", " 1 1"), ("t1 typo", None)):
        r = subprocess.run(["bash", str(script), *args.split()], capture_output=True, text=True, timeout=30)
        assert (r.stdout.strip().splitlines()[-1] == out.strip()) if out else r.returncode == 1, (args, r.stdout)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    write_exe(
        bindir, "nvidia-smi", 'for i in $(seq 1 "$FAKE_GPUS"); do echo "GPU $((i - 1)): NVIDIA L40S (UUID: x)"; done\n'
    )
    write_exe(bindir, "timeout", 'shift; exec "$@"\n')  # macOS has no coreutils timeout
    for gpus, arg, ok in ((1, "", True), (8, "", False), (8, "any-gpu", True), (0, "", False), (1, "bogus", False)):
        r = subprocess.run(
            ["bash", "-c", '. "$1"; gpu_check "$2" && echo "ok ${CUDA_VISIBLE_DEVICES:-all}"', "_", str(lib), arg],
            env={"PATH": f"{bindir}:/usr/bin:/bin", "FAKE_GPUS": str(gpus)},
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert (r.returncode == 0) == ok, (gpus, arg, r.stdout)
        if ok:
            assert r.stdout.split()[-1] == ("0" if gpus > 1 else "all"), (gpus, r.stdout)


def test_the_billing_guard_covers_every_step_timeout_and_the_uploads_on_exit():
    """The guard exceeds the timeouts plus one log upload per phase call, so a run that reaches every timeout still
    uploads its results and log before the instance stops (D3)."""
    text = code_only((ROOT / BENCH).read_text())
    guard = int(re.search(r"^sudo shutdown -h \+(\d+)", text, re.M).group(1))
    steps = sum(map(int, re.findall(r"\btimeout (\d+)m\b", text))) + sum(
        int(s) / 60 for s in re.findall(r"--max-time (\d+)", text)
    )
    phases = len(re.findall(r'\bphase "', text))
    # minutes: hf_token_check (120 s), hf_token_export's two AWS reads, the run.json helper's three S3 copies
    untimed = 2 + 4 + 6
    assert guard > steps + phases + untimed, (guard, steps, phases)
    for seg in re.split(r"&&|\|\||;|\{", text.replace("\\\n", " ")):
        if re.match(r"\s*(echo|phase|printf)\b", seg):  # a message, not a command
            continue
        if re.search(r"\baws s3 cp\b|\bgit -C \S+ fetch\b|\buv (sync|pip install)\b|\"\$PY\" |\bnvidia-smi\b", seg):
            assert re.search(r"\btimeout \d+m\b", seg), seg.strip()
        if re.search(r"\bcurl\b", seg):
            assert "--max-time" in seg, seg.strip()
    trap = re.search(r"^finish\(\) \{.*?^\}\n", text, re.M | re.S).group(0)
    assert 'aws s3 cp "$OUT/" "$S3/" --recursive' in trap and 'phase "EXIT' in trap and "shutdown -h +2" in trap
    assert text.index("trap finish EXIT") < text.index('ANY_GPU="" VIDEO=1 JUDGE=0'), "the trap is set first"
    assert '> "$OUT/bench2edge.log"' in text
    # D9: the videos draw inside the timed bench step
    bench = next(x for x in text.replace("\\\n", " ").splitlines() if '"$HOME/bench2edge.py" run' in x)
    assert re.match(r"timeout \d+m ", bench) and '${VIDEO_ARGS[@]+"${VIDEO_ARGS[@]}"} > "$OUT/bench2edge.log"' in bench
    assert 'run_record output "$S3/videos/${v##*/}" "video:${v##*/}"' in trap


def test_the_bench_writes_run_json_and_the_log_that_runs_and_the_ui_open():
    """`pai runs` and the pipeline UI open <run folder>/<folder>.log."""
    rid = layout.new_run_id()
    text = code_only((ROOT / BENCH).read_text())
    assert "alpamayo2edge" in runs.OTHER_GPU_DIRS
    assert runs.log_key_of("gpu", "alpamayo2edge", rid) == layout.run_prefix("alpamayo2edge", rid) + "alpamayo2edge.log"
    assert 'aws s3 cp "$LOG" "$S3/alpamayo2edge.log"' in text and "samples-$TAG" not in text
    assert text.index('run_manifest_begin alpamayo2edge "$RUN_ID" "$S3" ') < text.index("trap finish EXIT")
    assert 'run_manifest_finish "$rc"' in re.search(r"^finish\(\) \{.*?^\}\n", text, re.M | re.S).group(0)
    for record in (
        'run_record model nvidia/Alpamayo2-Edge "$A2E_REV" hf',
        'run_record code alpamayo2-edge "$A2E_REPO" "$A2E_REF"',
        'run_record input "$EVENTS_URL" events "$A15_NOTEBOOK_REF"',
        'run_record input hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles physicalai_av "$HF_DATASET_REV"',
    ):
        assert record in text, record


def test_the_bench_refuses_a_moving_revision_with_no_unpinned_mode(tmp_path):
    """Each revision must be a 40-hex commit, also with ALLOW_UNPINNED=1 (AGENTS.md)."""
    text = code_only((ROOT / BENCH).read_text())
    assert "ALLOW_UNPINNED" not in text
    for var in ("A2E_REV", "A2E_REF", "A15_NOTEBOOK_REF", "HF_DATASET_REV"):
        _check_revision_line(tmp_path, text, var)


def _check_revision_line(tmp_path, text: str, var: str) -> None:
    """Run the check line of `var` alone with ALLOW_UNPINNED=1."""
    check = tmp_path / f"check-{var}.sh"
    check.write_text(
        next(x for x in text.splitlines() if x.startswith(f'[[ "${var}" =~ ^[0-9a-f]{{40}}$ ]] ||')) + "\n"
    )
    for value, ok in (("0" * 40, True), ("main", False)):
        r = subprocess.run(
            [
                "bash",
                "-c",
                'printf -v "$1" %s "$2"; ALLOW_UNPINNED=1; . "$3"; echo passed',
                "_",
                var,
                value,
                str(check),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert ("passed" in r.stdout) == ok and (r.returncode == 0) == ok, (var, value, r.stdout)


def _bench():
    return load_module("bench2edge", ROOT / "scripts/bench2edge.py")


def test_the_events_skip_what_the_model_cannot_take_and_refuse_a_bad_list(tmp_path):
    """The model needs 2 s of camera history and takes at most 250 m of navigation distance (D4)."""
    b = _bench()
    clip = "1ae17e2a-bc07-4e57-a04b-e9d5a372cd1e"
    ok = {"clip_id": clip, "t0_relative": 5_784_920, "nav_text": "Turn left in 11m", "distance_m": 11.2}
    f = tmp_path / "events.json"
    f.write_text(
        json.dumps([ok, {**ok, "t0_relative": 1_500_000}, {**ok, "nav_text": "Turn left in 594m", "distance_m": 594}])
    )
    events, skipped = b.load_events(f)
    assert events == [{"clip_id": clip, "t0_us": 5_784_920, "nav_text": "Turn left in 11m"}] and len(skipped) == 2
    for bad in ({**ok, "clip_id": "../x"}, {**ok, "t0_relative": "5"}, {**ok, "nav_text": ""}):
        f.write_text(json.dumps([bad]))
        with pytest.raises(b.BadInput):
            b.load_events(f)
    assert b.main(["run", "--ckpt", "c", "--events", str(f), "--dataset-revision", "r", "--out", str(tmp_path)]) == 2


def test_the_logged_path_is_in_the_ego_frame_and_the_scores_use_5_s():
    """The logged path is 0.1–6.4 s after t0, as R0ᵀ (p − p0). min ADE / FDE use x and y of the first 50 waypoints."""
    b = _bench()
    yaw90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # ego x along world y

    class Ego:  # 10 m/s along world y from (5, 0, 2)
        time_range = (0, 20_000_000)

        def __call__(self, stamps):
            s = np.asarray(stamps, dtype=float) / 1e6
            xyz = np.stack([np.full_like(s, 5.0), 10.0 * s, np.full_like(s, 2.0)], axis=1)
            rot = types.SimpleNamespace(as_matrix=lambda: np.repeat(yaw90[None], len(s), axis=0))
            return types.SimpleNamespace(pose=types.SimpleNamespace(translation=xyz, rotation=rot))

    logged = b.logged_path(Ego(), 4_000_000)
    assert logged.shape == (64, 3) and np.allclose(logged[:, 0], np.arange(1, 65)) and np.allclose(logged[:, 1:], 0)
    with pytest.raises(ValueError):
        b.logged_path(Ego(), 19_000_000)
    far = logged.copy()
    far[50:, 1] += 100.0  # off the path only after 5 s
    pred = np.stack([far, *(logged + [0.0, 1.0, 0.0] for _ in range(5))])
    assert b.scores(pred, logged) == {"candidates": 6, "min_ade_m": 0.0, "min_fde_m": 0.0}
    s = b.scores(pred[1:] + [0.0, 1.0, 0.0], logged)
    assert s["candidates"] == 5 and s["min_ade_m"] == pytest.approx(2.0) and s["min_fde_m"] == pytest.approx(2.0)


def test_each_clip_egomotion_is_read_once_for_the_logged_path_and_the_loader():
    """The read comes before the timed span, and upstream's loader gets the same object through `avdi`."""
    b = _bench()
    calls = []

    class Avdi:
        revision = "r1"
        features = types.SimpleNamespace(
            LABELS=types.SimpleNamespace(EGOMOTION="egomotion"),
            CAMERA=types.SimpleNamespace(CAMERA_FRONT_WIDE_120FOV="camera_front"),
        )

        def get_clip_feature(self, clip_id, feature, maybe_stream=False):
            calls.append((clip_id, feature))
            return object()

    a = b.OneEgomotion(Avdi())
    ego = a.egomotion("c1")
    assert a.get_clip_feature("c1", a.features.LABELS.EGOMOTION, maybe_stream=True) is ego  # the loader's read
    front = a.get_clip_feature("c1", a.features.CAMERA.CAMERA_FRONT_WIDE_120FOV, maybe_stream=True)
    # D9: the video takes the loader's front camera reader once, for the same clip only
    assert a.take_camera("c2") is None and a.take_camera("c1") is None
    a.get_clip_feature("c1", a.features.CAMERA.CAMERA_FRONT_WIDE_120FOV, maybe_stream=True)
    assert a.take_camera("c1") is not front and a.take_camera("c1") is None
    a.egomotion("c2")
    assert calls == [("c1", "egomotion"), ("c1", "camera_front"), ("c1", "camera_front"), ("c2", "egomotion")]
    assert a.revision == "r1"


_LAUNCH_AWS = r"""
import json, os, re, sys
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(json.dumps(a) + "\n")
a = a[2:] if a[0] == "--region" else a
if a[:2] == ["ssm", "get-parameter"]:
    v = {"/pai-auto/alpamayo/launch-template-id": "lt-0123456789abcdef0",
         "/pai-auto/base/vpc-id": "vpc-0abc",
         "/pai-auto/base/private-subnet-ids": "subnet-0a,subnet-0b",
         "/pai-auto/artifacts/bucket": "gpu-bucket"}.get(a[a.index("--name") + 1])
    if v is None:
        print("An error occurred (ParameterNotFound)", file=sys.stderr); sys.exit(254)
    print(v); sys.exit(0)
if a[:2] == ["ec2", "describe-subnets"]:
    print("subnet-0a\tus-east-2a\nsubnet-0b\tus-east-2b"); sys.exit(0)
if a[:2] == ["s3api", "head-object"]:   # only the set "set1" is uploaded; a saved state has FAKE_STATE_SIZE bytes
    k = a[a.index("--key") + 1]
    if k.endswith("/resume/state.json"):
        print(os.environ.get("FAKE_STATE_SIZE", "0")); sys.exit(0)
    sys.exit(0 if "/set1/" in k else 254)
if a[:2] == ["s3api", "get-object"]:   # the recipe.json files of FAKE_RECIPES ({key: text})
    k = a[a.index("--key") + 1]
    recipes = json.loads(os.environ.get("FAKE_RECIPES", "{}"))
    if k not in recipes:
        sys.exit(254)
    open(a[-1], "w").write(recipes[k]); print("{}"); sys.exit(0)
if a[:2] == ["s3api", "list-objects-v2"]:   # the run folders of FAKE_RUNS (space-separated) hold an object
    p = a[a.index("--prefix") + 1]
    if p.endswith("/model/"):   # the keys of FAKE_CKPT_KEYS (space-separated) under it, as --output text prints them
        print("\t".join(k for k in os.environ.get("FAKE_CKPT_KEYS", "").split() if k.startswith(p)) or "None")
        sys.exit(0)
    if p == "ncore/":   # the recipe.json keys of FAKE_RECIPES that the query names, as --output text prints them
        name = re.search(r"/recipe/([^/]+)/recipe\.json", a[a.index("--query") + 1]).group(1)
        keys = [k for k in json.loads(os.environ.get("FAKE_RECIPES", "{}")) if f"/recipe/{name}/" in k]
        print("\t".join(keys) or "None"); sys.exit(0)
    print(json.dumps({"Contents": [{"Key": p + "run.json"}]} if p in os.environ.get("FAKE_RUNS", "").split() else {}))
    sys.exit(0)
if a[:2] == ["ec2", "describe-instance-types"]:   # untested types: the GPU count, maker and CPU of each; g9z is unknown
    t = a[a.index("--instance-types") + 1]
    if t.startswith("g9z."):
        print("An error occurred (InvalidInstanceType) when calling the DescribeInstanceTypes operation", file=sys.stderr)
        sys.exit(254)
    print({"g9x.2xlarge": "1\tNVIDIA\tx86_64", "g9x.12xlarge": "4\tNVIDIA\tx86_64", "g9a.xlarge": "1\tAMD\tx86_64",
           "g9g.xlarge": "1\tNVIDIA\tarm64"}.get(t, "None\tNone\tx86_64"))
    sys.exit(0)
if a[:2] == ["ec2", "run-instances"]:
    if "--dry-run" in a:
        print("An error occurred (DryRunOperation) Request would have succeeded", file=sys.stderr); sys.exit(254)
    print("i-0abc"); sys.exit(0)
sys.exit(0)
"""


def _launch(tmp_path, **env):
    """The DRY_RUN plan of bin/launch-alpamayo.sh: (the result, the aws calls)."""
    bindir, log = tmp_path / "bin", tmp_path / "aws.log"
    bindir.mkdir(exist_ok=True)
    write_exe(bindir, "aws", _LAUNCH_AWS, shebang=f"#!{sys.executable}\n")
    log.write_text("")
    r = subprocess.run(
        ["bash", str(ROOT / "bin/launch-alpamayo.sh")],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": f"{bindir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "FAKE_LOG": str(log),
            "AWS_REGION": "us-east-2",
            "DRY_RUN": "1",
            **env,
        },
    )
    return r, [json.loads(x) for x in log.read_text().splitlines()]


def test_the_alpamayo_launcher_plans_the_edge_bench_on_one_gpu_types_with_its_tags(tmp_path):
    """Only a start runs the licence check, then writes the register record. An untested type runs only with one
    NVIDIA GPU on x86_64 (one EC2 read)."""
    r, calls = _launch(tmp_path, ALPAMAYO_VERSION="2edge", ALPAMAYO_ARGS="edge01 any-gpu no-video")
    assert r.returncode == 0 and "DRY_RUN ok" in r.stdout, (r.stdout, r.stderr)
    (ri,) = [c for c in calls if "run-instances" in c]
    assert "--dry-run" in ri and ri[ri.index("--instance-type") + 1] == "g6e.2xlarge" and "subnet-0a" in ri
    assert "lt-0123456789abcdef0" in ri[ri.index("--launch-template") + 1]
    instance = next(x for x in ri if x.startswith("ResourceType=instance,"))
    assert (
        "{Key=AlpamayoVersion,Value=2edge}" in instance
        and "{Key=AlpamayoArgs,Value=edge01 any-gpu no-video}" in instance
    )
    rid = re.search(r"\{Key=RunId,Value=([^}]+)\}", instance).group(1)
    assert layout.RUN_ID_RE.fullmatch(rid) and "{Key=RunLabel,Value=edge01}" in instance, instance
    assert f"output: s3://gpu-bucket/{layout.run_prefix('alpamayo2edge', rid)}\n" in r.stdout, r.stdout
    for args in ("edge01 no-video any-gpu", "edge01", "edge01 judge no-video any-gpu"):  # the words in any order
        r, calls = _launch(tmp_path, ALPAMAYO_VERSION="2edge", ALPAMAYO_ARGS=args)
        assert r.returncode == 0 and f"{{Key=AlpamayoArgs,Value={args}}}" in json.dumps(calls), (args, r.stderr)
        assert ("judge: AlpaJudge scores" in r.stdout) == ("judge" in args.split()), (args, r.stdout)
    assert not [c for c in calls if "lambda" in c or "secretsmanager" in c]  # no licence check in the plan
    for env in (
        {"ALPAMAYO_VERSION": "2edge", "TYPES": "p5.48xlarge"},
        {"ALPAMAYO_VERSION": "3"},
        {"ALPAMAYO_VERSION": "2edge", "ALPAMAYO_ARGS": "edge01;rm"},
        {"ALPAMAYO_VERSION": "2edge", "ALPAMAYO_ARGS": "edge01 typo"},
        {"ALPAMAYO_VERSION": "2edge", "ALPAMAYO_ARGS": "edge01 no-video no-video"},
        {"ALPAMAYO_VERSION": "2edge", "ALPAMAYO_ARGS": "edge01 judge judge"},
        {"ALPAMAYO_VERSION": "2edge", "ALPAMAYO_ARGS": "edge.01"},
    ):
        r, calls = _launch(tmp_path, **env)
        assert r.returncode == 2 and not calls, (env, r.stderr)
    # an untested one-GPU type runs as a test
    r, calls = _launch(tmp_path, ALPAMAYO_VERSION="2edge", TYPES="g9x.2xlarge")
    assert r.returncode == 0 and "WARNING: g9x.2xlarge is not a tested type" in r.stderr, r.stderr
    assert "g9x.2xlarge" in json.dumps([c for c in calls if "run-instances" in c])
    # more GPUs, another maker, arm64 or no GPU stops the plan, and so does a failed read
    for t in ("g9x.12xlarge", "g9a.xlarge", "g9g.xlarge", "m7i.large"):
        r, calls = _launch(tmp_path, ALPAMAYO_VERSION="2edge", TYPES=t)
        assert (
            r.returncode == 2
            and "runs on 1 NVIDIA GPU(s)" in r.stderr
            and not [c for c in calls if "run-instances" in c]
        ), t
    r, calls = _launch(tmp_path, ALPAMAYO_VERSION="2edge", TYPES="g9z.2xlarge")
    assert (
        r.returncode == 1 and "cannot read its GPU count (ec2 describe-instance-types: InvalidInstanceType" in r.stderr
    )
    assert not [c for c in calls if "run-instances" in c], r.stderr
    script = (ROOT / "bin/launch-alpamayo.sh").read_text()
    check = script.index('[ "${DRY_RUN:-0}" = 1 ] || pai_launch_check "$CLI launch alpamayo-bench" "$CHECK" || exit 1')
    assert (
        script.index(
            'CHECK=nvidia/PhysicalAI-Autonomous-Vehicles\n{ [ -z "$SAMPLES" ] && [ -z "$RECIPE" ]; } || CHECK=hf\n'
        )
        < check
    )
    assert check < script.index("RUN=$(catalog allocate ") < script.index("aws ec2 run-instances")


@pytest.mark.parametrize(
    "version, args, ok",
    [
        ("1", "run02 z2off", True),
        ("1", "run02 zero3", False),
        ("1.5", "run02 z2off", True),
        ("1.5", "run.02 z2off", False),
        ("1.5", "run02 zero3", False),
        ("1", "run02 z2off extra", False),
    ],
)
def test_the_launcher_refuses_the_words_that_the_alpamayo_1_and_15_benches_refuse(tmp_path, version, args, ok):
    """The benches take '<tag> [mode]' and stop on other words: the plan refuses them, so no start bills an instance
    that stops at once."""
    r, calls = _launch(tmp_path, ALPAMAYO_VERSION=version, ALPAMAYO_ARGS=args)
    if ok:
        assert r.returncode == 0 and f"{{Key=AlpamayoArgs,Value={args}}}" in json.dumps(calls), r.stderr
    else:
        assert r.returncode == 2 and not calls, r.stderr


def test_the_launcher_knows_the_stage_and_billing_guard_of_each_bench():
    """The guard of BENCHES (the register record's completion wait) is the script's own first shutdown."""
    table = re.search(r'^BENCHES="(.*?)"$', (ROOT / "bin/launch-alpamayo.sh").read_text(), re.M | re.S).group(1)
    dispatch = (ROOT / "scripts/alpamayo_bench.sh").read_text()
    got = {}
    for entry in table.split():
        version, script, stage, guard = entry.split(":")
        code = code_only((ROOT / "scripts" / script).read_text())
        first = re.search(r"^(?:sudo shutdown -h \+|guard_shutdown \+)(\d+)", code, re.M).group(1)
        assert first == guard and f"pai_run_dir artifacts {stage} " in code, entry
        assert stage in layout.OTHER_ARTIFACTS_STAGES and stage == launch.ALPAMAYO_STAGES[version], entry
        assert re.search(
            rf"^  (?:\S+\|)?{re.escape(version)}(?:\|\S+)?\)\s+SCRIPT={re.escape(script)} ;;", dispatch, re.M
        )
        got[version] = stage
    assert got == launch.ALPAMAYO_STAGES


# --- D9: the event videos ---------------------------------------------------------------------------------------------
# The front wide camera 1.5 m ahead of the rear axle and 1.5 m up, looking ahead (camera z = ego x, x = -y, y = -z):
# the SDK's sensor_extrinsics form (camera to ego)
T_EGO_CAM = [[0.0, 0.0, 1.0, 1.5], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.5], [0.0, 0.0, 0.0, 1.0]]
REASONING = "REASONING-TEXT-OF-THE-MODEL"


def _renderer():
    return load_module("render_video", ROOT / "scripts/alpamayo2edge/render_video.py")


def _ftheta(th2r=(0.0, 1000.0)):
    """The SDK's FThetaCameraModel form: by default r = 1000 px/rad * theta (and its inverse)."""
    return types.SimpleNamespace(
        th2r=np.polynomial.Polynomial(th2r),
        r2th=np.polynomial.Polynomial([0.0, 1e-3]),
        principal_point=np.array([960.0, 540.0]),
        width=1920,
        height=1080,
    )


def test_a_frame_draws_the_paths_ahead_of_the_ego_in_both_views():
    """D9: the frame is 900 × 1000."""
    rv = _renderer()
    ahead = np.stack([np.arange(5.0, 65.0), np.zeros(60), np.zeros(60)], axis=1)
    (line,) = rv.camera_lines(ahead, T_EGO_CAM, _ftheta(), (1920, 1080))
    u, v = np.array(line).T
    assert len(line) == 60 and np.allclose(u, 960.0) and (v > 540.0).all() and (np.diff(v) < 0).all()
    paths = np.stack([ahead + [0.0, d, 0.0] for d in (-1.0, 0.0, 1.0)])
    behind = np.array([[-5.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    bev = np.array(rv.draw_bev(paths, ahead, behind, 1, rv.bev_scale(paths, behind), True))
    assert bev.shape == (rv.TOP, rv.BEV_W, 3)
    bev[:80, :200] = 255  # not the legend's sample of the colour
    rows, cols = np.nonzero((bev == rv.COLORS["best"]).all(axis=-1))
    assert rows.size and rows.max() < rv.BEV_EGO_Y and abs(cols.mean() - rv.BEV_W / 2) < 3
    static = rv.draw_static({"clip_id": "c", "t0_us": 1}, "t1", [1.0, 0.1, 2.0], [1.5, 0.2, 2.5], 1, ("R", "text"))
    cam = np.full((108, 192, 3), 90, np.uint8)  # a small decoded frame: the intrinsics' pixels scale to it
    lines = [("best", rv.camera_lines(ahead, T_EGO_CAM, _ftheta(), (192, 108)))]
    frame = np.asarray(
        rv.draw_frame(static, rv.draw_bev(paths, ahead, ahead[:1], 1, 5.0, True), cam, lines, "Turn left in 11m", 2, 1)
    )
    assert frame.shape == (rv.HEIGHT, rv.WIDTH, 3)
    rows, _ = np.nonzero((frame[rv.TOP : rv.CAPTION_Y] == rv.CAMERA_COLORS["best"]).all(axis=-1))
    assert rows.size and rows.min() > rv.CAM_H / 2  # below the horizon (the image's middle row)


def test_paths_fixed_at_t0_project_through_a_moved_and_turned_ego_as_computed_by_hand():
    """D9: the pose moves and turns in time (the table below)."""
    rv = _renderer()

    def yaw(deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    table = {0: ((100.0, 50.0, 0.0), yaw(90)), 1_000_000: ((100.0, 60.0, 0.0), yaw(180))}

    def egomotion(stamps):
        xyz, rot = zip(*(table[int(t)] for t in stamps))
        rotation = types.SimpleNamespace(as_matrix=lambda: np.array(rot))
        return types.SimpleNamespace(pose=types.SimpleNamespace(translation=np.array(xyz), rotation=rotation))

    (xyz0,), (rot0,) = rv.poses(egomotion, [0])
    (_, xyz1), (_, rot1) = rv.poses(egomotion, [0, 1_000_000])
    world = rv.to_world([[20.0, 0.0, 0.0], [10.0, 5.0, 0.0], [12.0, 11.5, 0.0]], xyz0, rot0)
    assert np.allclose(world, [[100.0, 70.0, 0.0], [95.0, 60.0, 0.0], [88.5, 62.0, 0.0]])
    later = rv.to_ego(world, xyz1, rot1)
    assert np.allclose(later, [[0.0, -10.0, 0.0], [5.0, 0.0, 0.0], [11.5, -2.0, 0.0]])
    # The camera 1.5 m ahead and up: the first point is behind it, the others at r = 1000 px * atan(ρ / z)
    (line,) = rv.camera_lines(later, T_EGO_CAM, _ftheta(), (1920, 1080))
    r1, r2 = 1000 * np.arctan2(1.5, 3.5), 1000 * np.arctan2(2.5, 10.0)
    assert np.allclose(line, [(960.0, 540.0 + r1), (960.0 + 0.8 * r2, 540.0 + 0.6 * r2)])
    # The bird's-eye view at 5 px/m in the t0 frame: the ego 10 m ahead, turned 90° left. Its heading line points left
    box, heading = rv.ego_outline(rv.to_ego(xyz1, xyz0, rot0), rot0.T @ rot1)
    assert np.allclose(box[0], [10.0 - 0.95, 3.8, 0.0]) and np.allclose(heading, [[10.0, 3.8, 0.0], [10.0, 6.8, 0.0]])
    assert np.allclose(
        rv.bev_px(heading, 5.0),
        [(rv.BEV_W / 2 - 19.0, rv.BEV_EGO_Y - 50.0), (rv.BEV_W / 2 - 34.0, rv.BEV_EGO_Y - 50.0)],
    )


def test_the_birds_eye_view_stays_in_the_t0_frame_so_the_history_and_the_paths_stay_in_view():
    """D9: the scale covers every ego position, so an ego that has driven 64 m stays inside the panel."""
    rv = _renderer()
    history = np.stack([np.arange(-20.0, 64.5, 1.0), np.zeros(85), np.zeros(85)], axis=1)  # 10 m/s from t0 - 2 s
    paths = np.stack([history[20:] + [0.0, d, 0.0] for d in (-1.0, 0.0, 1.0)])
    scale = rv.bev_scale(paths, history)
    pts = np.array(rv.bev_px(np.concatenate([history, paths.reshape(-1, 3)]), scale))
    assert (pts >= 0).all() and (pts[:, 0] < rv.BEV_W).all() and (pts[:, 1] < rv.TOP).all()
    bev = np.array(rv.draw_bev(paths, history[20:], history, 1, scale, True, (history[-1], np.eye(3))))
    rows, _ = np.nonzero((bev == rv.COLORS["ego"]).all(axis=-1))
    ego_y = rv.bev_px(history[-1:], scale)[0][1]
    assert rows.size and abs(rows.mean() - (ego_y - 1.4 * scale)) < 3  # the box's centre, 1.4 m ahead of its axle


def test_the_paths_show_from_the_first_frame_captured_at_or_after_t0(tmp_path, monkeypatch):
    """D9: a frame comes 20 ms before its requested time, so the t0 frame shows no paths. The trail ends at the ego's
    position at the capture time."""
    rv, t0 = _renderer(), 5_000_000

    class Camera:
        timestamps = np.arange(t0 - 2_020_000, t0 + 200_000, 100_000, dtype=np.int64)

        def decode_images_from_timestamps(self, ts):
            i = np.searchsorted(self.timestamps, ts, side="right") - 1
            return np.zeros((len(ts), 108, 192, 3), np.uint8), self.timestamps[i]

        def close(self):
            pass

    f = types.SimpleNamespace(
        CAMERA=types.SimpleNamespace(CAMERA_FRONT_WIDE_120FOV="cam"),
        CALIBRATION=types.SimpleNamespace(CAMERA_INTRINSICS="ci", SENSOR_EXTRINSICS="se"),
    )
    calibration = {
        "ci": types.SimpleNamespace(camera_models={"cam": _ftheta()}),
        "se": types.SimpleNamespace(sensor_poses={"cam": types.SimpleNamespace(as_matrix=lambda: np.array(T_EGO_CAM))}),
    }
    avdi = types.SimpleNamespace(
        features=f,
        take_camera=lambda clip: Camera(),
        egomotion=lambda clip: _Ego(),
        get_clip_feature=lambda clip, k, maybe_stream=False: calibration[k],
    )
    seen = {}
    monkeypatch.setattr(rv, "draw_bev", lambda paths, logged, trail, best, scale, show, ego: (show, trail[-1]))
    monkeypatch.setattr(
        rv, "draw_frame", lambda static, bev, img, lines, nav, frame_us, t: seen.update({frame_us - t: (*bev, lines)})
    )
    monkeypatch.setattr(rv, "encode", lambda frames, out: (sum(1 for _ in frames), out.write_bytes(b""))[0])
    ahead = np.stack([np.arange(1.0, 65.0), np.zeros(64), np.zeros(64)], axis=1)
    rv.render_event(
        avdi,
        {"clip_id": "c", "t0_us": t0},
        np.stack([ahead + [0.0, d, 0.0] for d in (-1.0, 0.0, 1.0)]),
        ahead,
        ([1.0, 0.1, 2.0], [1.0, 0.1, 2.0]),
        [],
        tmp_path,
    )
    show, last, lines = seen[-20_000]  # decoded for the request at t0
    assert not show and lines == [] and np.isclose(last[0], -0.2)
    show, last, lines = seen[80_000]  # decoded for the request at t0 + 0.1 s
    assert show and all(polylines for _, polylines in lines) and np.isclose(last[0], 0.8)


def test_the_camera_drops_points_beyond_the_angle_of_the_image_corners():
    """An f-theta polynomial that folds back past its fitted range would put a point 80° off the axis inside the
    image."""
    rv = _renderer()
    model = _ftheta((0.0, 1000.0, 0.0, -300.0))
    far = [np.sin(1.4), 0.0, np.cos(1.4)]  # in the camera frame
    assert rv.overlay.ftheta_project(np.array([far]), model.th2r.coef, model.principal_point, (1920, 1080))[1][0]
    R, t = np.array(T_EGO_CAM)[:3, :3], np.array(T_EGO_CAM)[:3, 3]
    (line,) = rv.camera_lines(
        [[11.5, -2.0, 0.0], [11.5, 0.0, 1.5], t + R @ np.multiply(far, 10.0)], T_EGO_CAM, model, (1920, 1080)
    )
    assert len(line) == 2 and np.allclose(line[1], (960.0, 540.0))


class _Ego:
    """10 m/s along world x, heading along x, over 0–20 s (the SDK's egomotion interpolator form)."""

    time_range = (0, 20_000_000)

    def __call__(self, stamps):
        s = np.asarray(stamps, dtype=float) / 1e6
        rot = types.SimpleNamespace(as_matrix=lambda: np.repeat(np.eye(3)[None], len(s), axis=0))
        return types.SimpleNamespace(
            pose=types.SimpleNamespace(
                translation=np.stack([10.0 * s, np.zeros_like(s), np.zeros_like(s)], axis=1), rotation=rot
            )
        )


class _Camera:
    """A 40 fps camera that ends 1 s after t0 (the video is cut to it), decoding small grey frames."""

    closed = 0

    def close(self):
        _Camera.closed += 1

    def __init__(self):
        self.timestamps = np.arange(0, 6_000_000 + 1, 25_000, dtype=np.int64)

    def decode_images_from_timestamps(self, ts):
        i = np.searchsorted(self.timestamps, ts, side="right") - 1
        return np.full((len(ts), 108, 192, 3), 90, np.uint8), self.timestamps[i]


def _fake_upstream(monkeypatch, failing_clip, validate=None):
    """Fake upstream imports: six candidates beside the logged path (the third on it), each with a reasoning text. The
    failing clip's camera raises with the text in its message. validate: upstream's validate_sample (D10)."""
    cam_id = "camera_front_wide_120fov"
    f = types.SimpleNamespace(
        LABELS=types.SimpleNamespace(EGOMOTION="egomotion"),
        CAMERA=types.SimpleNamespace(CAMERA_FRONT_WIDE_120FOV=cam_id),
        CALIBRATION=types.SimpleNamespace(CAMERA_INTRINSICS="camera_intrinsics", SENSOR_EXTRINSICS="sensor_extrinsics"),
    )

    class Avdi:
        features, revision = f, "r1"

        def __init__(self, revision):
            pass

        def get_clip_feature(self, clip_id, feature, maybe_stream=False):
            if feature == cam_id and clip_id == failing_clip:
                raise RuntimeError(f"no camera: {REASONING}")
            return {
                "egomotion": _Ego(),
                cam_id: _Camera(),
                "camera_intrinsics": types.SimpleNamespace(camera_models={cam_id: _ftheta()}),
                "sensor_extrinsics": types.SimpleNamespace(
                    sensor_poses={cam_id: types.SimpleNamespace(as_matrix=lambda: np.array(T_EGO_CAM))}
                ),
            }[feature]

    class Tensor:
        def __init__(self, a):
            self.a = a

        def detach(self):
            return self

        float = cpu = detach

        def numpy(self):
            return self.a

    ahead = np.stack([1.0 * np.arange(1, 65), np.zeros(64), np.zeros(64)], axis=1)  # 10 m/s for 0.1–6.4 s
    xyz = np.stack([ahead + [0.0, d, 0.0] for d in (2.0, 1.0, 0.0, -1.0, -2.0, -3.0)])[None, None]
    cuda = types.SimpleNamespace(
        synchronize=lambda: None,
        get_device_name=lambda i: "Fake GPU",
        max_memory_allocated=lambda: 0,
        max_memory_reserved=lambda: 0,
    )
    mods = {
        "physical_ai_av": {"PhysicalAIAVDatasetInterface": Avdi},
        "torch": {"cuda": cuda, "__version__": "0", "from_numpy": lambda a: a},
        "transformers": {"__version__": "0"},
        "alpamayo2_edge.sample": {
            "CAMERA_PIXEL_BOUNDS": {c: (1, 2) for c in (0, 1, 2, 3, 5, 6)},
            "validate_sample": validate or (lambda data: None),
        },
        "alpamayo2_edge": {},
        "alpamayo2_edge.checkpoint": {
            "load_model": lambda *a, **k: (types.SimpleNamespace(config=None, tokenizer=None), {})
        },
        "alpamayo2_edge.helper": {"prepare_model_inputs": lambda *a: {}, "to_device": lambda x, device: x},
        "alpamayo2_edge.inference": {
            "_json_value": lambda x: x,
            "validate_predictions": lambda *a: None,
            "predict": lambda *a: (Tensor(xyz), None, {"cot": [[[f"{REASONING} {k}" for k in range(6)]]]}),
        },
        "alpamayo2_edge.load_physical_aiavdataset": {"load_physical_aiavdataset": lambda *a, **k: {}},
    }
    for name, attrs in mods.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))


def test_the_bench_writes_one_h264_video_per_event_and_keeps_the_reasoning_out_of_the_log(
    tmp_path, monkeypatch, capsys
):
    """D9: a video runs from t0 - 2 s to the end of the clip's camera. A failed video logs its error type only, and
    the bench goes on."""
    import av

    b = _bench()
    ok, bad, t0 = "1ae17e2a-bc07-4e57-a04b-e9d5a372cd1e", "2be17e2a-bc07-4e57-a04b-e9d5a372cd1e", 5_000_000
    _fake_upstream(monkeypatch, bad)
    monkeypatch.setattr(_Camera, "closed", 0)
    events = tmp_path / "events.json"
    events.write_text(
        json.dumps([{"clip_id": c, "t0_relative": t0, "nav_text": "Turn left in 11m"} for c in (ok, bad)])
    )
    args = ["run", "--ckpt", "c", "--events", str(events), "--dataset-revision", "r1", "--record", "tag=t1"]
    out = tmp_path / "out"
    assert b.main([*args, "--out", str(out), "--video", str(ROOT / "scripts/alpamayo2edge/render_video.py")]) == 0
    log = capsys.readouterr()
    assert REASONING not in log.out + log.err and "video 2/2: failed (RuntimeError" in log.out
    index = json.loads((out / "videos/videos.json").read_text())
    good, failed = index["videos"]
    assert (index["fps"], index["size"]) == (10, [900, 1000]) and failed["error"] == "RuntimeError"
    assert REASONING not in (out / "videos/videos.json").read_text()  # the camera's message had the text
    assert good["file"] == f"videos/{ok}_{t0}.mp4" and (good["from_us"], good["to_us"], good["best"]) == (
        t0 - 2_000_000,
        t0 + 1_000_000,
        3,
    )
    with av.open(str(out / good["file"])) as c:
        s = c.streams.video[0]
        assert (s.codec_context.name, s.codec_context.pix_fmt, s.width, s.height, s.average_rate) == (
            "h264",
            "yuv420p",
            900,
            1000,
            10,
        )
        assert sum(1 for _ in c.decode(video=0)) == good["frames"] == 31
    assert _Camera.closed == 1  # the video closes the camera reader it read
    rows = [json.loads(x) for x in (out / "samples.jsonl").read_text().splitlines()]
    assert REASONING in json.dumps(rows[0]["cot"]) and json.loads((out / "result.json").read_text())["videos"] == 1
    assert b.main([*args, "--out", str(tmp_path / "plain")]) == 0
    assert not (tmp_path / "plain/videos").exists()
    assert json.loads((tmp_path / "plain/result.json").read_text())["videos"] is None


def test_a_nominal_text_is_marked_counted_and_captioned_as_routine_driving(tmp_path, monkeypatch):
    """Adaptive reasoning: a text of only <NOMINAL>. The bench and the renderer use one rule."""
    b, rv = _bench(), _renderer()
    _fake_upstream(monkeypatch, "none")
    inference = sys.modules["alpamayo2_edge.inference"]
    upstream_predict = inference.predict

    def predict(*a):
        xyz, rot, extra = upstream_predict(*a)
        extra["cot"][0][0][2] = " <NOMINAL> "
        return xyz, rot, extra

    monkeypatch.setattr(inference, "predict", predict)
    events = tmp_path / "events.json"
    event = {
        "clip_id": "1ae17e2a-bc07-4e57-a04b-e9d5a372cd1e",
        "t0_relative": 5_000_000,
        "nav_text": "Turn left in 11m",
    }
    events.write_text(json.dumps([event]))
    out = tmp_path / "out"
    assert b.main(["run", "--ckpt", "c", "--events", str(events), "--dataset-revision", "r1", "--out", str(out)]) == 0
    row = json.loads((out / "samples.jsonl").read_text().splitlines()[0])
    assert row["nominal"] == [2] and json.loads((out / "result.json").read_text())["nominal_texts"] == 1
    assert rv.reasoning(row["cot"], 2, 6) == ("Reasoning of candidate 3 (best)", rv.NOMINAL_CAPTION)
    assert rv.reasoning(row["cot"], 0, 6)[1] == f"{REASONING} 0"
    for text in ("<NOMINAL>", " <nominal>\n", "<NOMINAL> slow down", "", "Nominal"):
        assert rv.is_nominal(text) == b.is_nominal(text) == (text.strip().upper() == "<NOMINAL>")


# Video 1 hangs, video 2 raises with the model's text, and the index write fails. Each video logs result.json's
# measured count at its start
_STUCK_RENDERER = """
import json, threading
from pathlib import Path
def render_event(avdi, event, pred, logged, errors, cot, out, tag=None, deadline=None):
    with (Path(out) / "seen.jsonl").open("a") as f:
        f.write(json.dumps(json.loads((Path(out) / "result.json").read_text())["measured"]) + "\\n")
    if event["clip_id"].startswith("1"):
        threading.Event().wait(30)
    raise RuntimeError(cot[0][0][0])
def write_index(out, entries, camera):
    raise OSError("no space left on device")
"""


def test_a_hung_or_failing_video_and_a_failing_index_keep_the_numbers_and_result_json(tmp_path, monkeypatch, capsys):
    """D9: each video has its own time limit, and result.json is written before each video."""
    b = _bench()
    clips = ("1ae17e2a-bc07-4e57-a04b-e9d5a372cd1e", "2be17e2a-bc07-4e57-a04b-e9d5a372cd1e")
    _fake_upstream(monkeypatch, None)
    (tmp_path / "events.json").write_text(
        json.dumps([{"clip_id": c, "t0_relative": 5_000_000, "nav_text": "Go"} for c in clips])
    )
    (tmp_path / "stuck.py").write_text(_STUCK_RENDERER)
    out = tmp_path / "out"
    args = ["run", "--ckpt", "c", "--events", str(tmp_path / "events.json"), "--dataset-revision", "r1"]
    assert b.main([*args, "--out", str(out), "--video", str(tmp_path / "stuck.py"), "--video-timeout", "0.5"]) == 0
    log = capsys.readouterr().out
    assert (
        "video 1/2: failed (TimeoutError" in log and "video 2/2: failed (RuntimeError" in log and REASONING not in log
    )
    assert log.count("video index: failed (OSError)") == 2
    assert (out / "seen.jsonl").read_text().split() == ["1", "2"]  # result.json was there before each video
    result = json.loads((out / "result.json").read_text())
    assert (result["status"], result["measured"], result["videos"]) == ("measured", 2, 0)
    assert len((out / "samples.jsonl").read_text().splitlines()) == 2


# --- D10: operator sample sets ----------------------------------------------------------------------------------------
T0_ABS = 1_700_000_000_000_000  # an absolute time on the clock of the frames


def _samples():
    return load_module("a2e_samples", ROOT / "scripts/alpamayo2edge/samples.py")


def _make_set(root, ids=("s1",), future=True, calibration=None, uniform=(), size=(64, 32), display=False):
    """A synthetic sample set: six cameras of the 22-frame profile (each frame 20 ms early), the ego at 10 m/s
    straight ahead. The images depend only on the sample ID."""
    lib = _samples()
    for sid in ids:
        rng, cams = np.random.default_rng(zlib.crc32(sid.encode())), []
        for _, name in lib.CAMERAS:
            frames = []
            for off in lib.offsets(name):
                t = T0_ABS + off - 20_000
                rel = f"frames/{name}/{t}.{'jpg' if name == lib.FRONT_WIDE and name not in uniform else 'png'}"
                (root / sid / rel).parent.mkdir(parents=True, exist_ok=True)
                a = (
                    np.full((size[1], size[0], 3), 128, np.uint8)
                    if name in uniform
                    else rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
                )
                Image.fromarray(a).save(root / sid / rel)
                frames.append({"t_us": t, "file": rel})
            cams.append({"name": name, "frames": frames})
        doc = {
            "schema": 1,
            "sample_id": sid,
            "t0_us": T0_ABS,
            "nav_text": "Turn left in 40m",
            "cameras": cams,
            "ego_history_xyz": [[(i - 19) * 1.0, 0.0, 0.0] for i in range(20)],
            "ego_history_rot": [np.eye(3).tolist()] * 20,
        }
        if future:
            doc["logged_future_xyz"] = [[(i + 1) * 1.0, 0.0, 0.0] for i in range(64)]
        if calibration:
            doc["calibration"] = {lib.FRONT_WIDE: calibration}
        if uniform:
            doc["uniform_cameras"] = list(uniform)
        if display:  # the video's frames at 10 Hz from t0 - 1.9 s to t0 + 6.4 s, each one grey level
            doc["display_frames"] = []
            for n, step in enumerate(range(-19, 65)):
                t = T0_ABS + step * 100_000 - 20_000
                rel = f"display/{t}.png"
                (root / sid / rel).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((size[1], size[0], 3), n * 3, np.uint8)).save(root / sid / rel)
                doc["display_frames"].append({"t_us": t, "file": rel})
        (root / sid / "sample.json").write_text(json.dumps(doc))
    return root


def test_a_sample_set_is_named_by_the_sha256_of_its_canonical_manifest(tmp_path):
    """D10: the same files in another folder have the same key, and a dot file is left out."""
    lib = _samples()
    root = _make_set(tmp_path / "set", ids=("b-2", "a.1"))
    data, sha, docs = lib.check_local(root)
    doc = json.loads(data)
    assert data == (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode()
    assert (
        sha == hashlib.sha256(data).hexdigest()
        and lib.prefix("set1", sha) == f"datasets/alpamayo2edge/samples/set1/{sha}/"
    )
    assert doc["schema"] == 1 and [e["id"] for e in doc["samples"]] == ["a.1", "b-2"]
    files = doc["samples"][0]["files"]
    assert (
        len(files) == 23 and files["sample.json"] == hashlib.sha256((root / "a.1/sample.json").read_bytes()).hexdigest()
    )
    (root / "manifest.json").write_bytes(data)
    (root / ".DS_Store").write_bytes(b"x")
    assert lib.check_local(root)[1] == sha and [d["sample_id"] for d in lib.check_set(root, sha)] == ["a.1", "b-2"]
    assert lib.check_local(_make_set(tmp_path / "copy", ids=("a.1", "b-2")))[1] == sha


def test_a_tampered_file_or_a_sample_outside_upstreams_profile_is_refused(tmp_path):
    """D10: one changed bit refuses the set (exit 2), and the bench exits 2 before it imports the model."""
    lib = _samples()
    root = _make_set(tmp_path / "set")
    data, sha, _ = lib.check_local(root)
    (root / "manifest.json").write_bytes(data)
    frame = sorted((root / "s1/frames/CAMERA_REAR_LEFT_70FOV").iterdir())[0]
    good = frame.read_bytes()
    frame.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    with pytest.raises(lib.BadSet, match="sha256 is not the manifest's"):
        lib.check_set(root, sha)
    assert lib.main(["check", str(root), "--sha256", sha]) == 2  # the instance's full check (fetch runs it)
    out = tmp_path / "out"
    assert (
        _bench().main(
            ["run", "--ckpt", "c", "--samples", str(root), "--samples-ref", f"set1/{'0' * 64}", "--out", str(out)]
        )
        == 2
        and not out.exists()
    )  # the bench reads the set at its key only
    frame.write_bytes(good)
    with pytest.raises(lib.BadSet, match="not the key's"):
        lib.check_set(root, "0" * 64)
    (root / "manifest.json").unlink()
    base = json.loads((root / "s1/sample.json").read_text())
    pinhole = {
        "model": "opencv_pinhole",
        "fx": 1.0,
        "fy": 1.0,
        "cx": 0.0,
        "cy": 0.0,
        "distortion": [0.1, 0.0, 0.0],
        "resolution": [64, 32],
        "T_ego_cam": T_EGO_CAM,
    }
    for change, match in (
        (lambda d: d["cameras"].pop(), "the six of upstream's profile"),
        (lambda d: d["cameras"][1]["frames"].pop(), "must have 5 frames"),
        (lambda d: d["cameras"][0]["frames"][0].update(t_us=T0_ABS - 1_150_000), "t_us must be"),
        (lambda d: d["ego_history_xyz"].pop(), r"ego_history_xyz must be \[20\]\[3\]"),
        (
            lambda d: d.update(ego_history_xyz=[[x + 5.0, y, z] for x, y, z in d["ego_history_xyz"]]),
            "the identity rotation",
        ),
        (lambda d: d.update(calibration={lib.FRONT_WIDE: pinhole}), "distortion must be 4, 5 or 8"),
    ):
        d = json.loads(json.dumps(base))
        change(d)
        (root / "s1/sample.json").write_text(json.dumps(d))
        with pytest.raises(lib.BadSet, match=match):
            lib.check_local(root)
    (root / "s1/sample.json").write_text(json.dumps(base))
    Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(frame)
    with pytest.raises(lib.BadSet, match="needs one size"):
        lib.check_local(root)


# FAKE_BUCKET maps object keys to local files, and get-object honours --range
_FETCH_AWS = r"""
import json, os, shutil, sys
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(json.dumps(a) + "\n")
objects = json.load(open(os.environ["FAKE_BUCKET"]))
if a[:2] == ["s3api", "get-object"]:
    src, (lo, hi) = objects.get(a[a.index("--key") + 1]), a[a.index("--range") + 1][6:].split("-")
    if src is None:
        sys.exit(254)
    open(a[-1], "wb").write(open(src, "rb").read()[int(lo):int(hi) + 1]); sys.exit(0)
if a[:2] == ["s3", "cp"]:
    src = objects.get(a[2].split("/", 3)[3])
    if src is None:
        sys.exit(1)
    shutil.copyfile(src, a[3]); sys.exit(0)
sys.exit(2)
"""


def test_the_instance_fetches_only_the_manifests_keys_and_ignores_a_traversal_key_and_an_extra_object(
    tmp_path, monkeypatch
):
    """D10: samples.py fetch is the bench's one way to the set. manifest.json comes first, with a byte range."""
    lib = _samples()
    src = _make_set(tmp_path / "src")
    data, sha, _ = lib.check_local(src)
    (src / "manifest.json").write_bytes(data)
    key = f"datasets/alpamayo2edge/samples/set1/{sha}/"
    evil = tmp_path / "evil.py"
    evil.write_text("raise SystemExit('ran')\n")
    objects = {key + str(f.relative_to(src)): str(f) for f in src.rglob("*") if f.is_file()}
    objects |= {key + "../alpamayo2edge/samples.py": str(evil), key + "extra.bin": str(evil)}
    bucket, log, bindir = tmp_path / "bucket.json", tmp_path / "aws.log", tmp_path / "bin"
    bucket.write_text(json.dumps(objects))
    bindir.mkdir()
    write_exe(bindir, "aws", _FETCH_AWS, shebang=f"#!{sys.executable}\n")
    monkeypatch.setenv("PATH", f"{bindir}:/usr/bin:/bin")
    monkeypatch.setenv("FAKE_BUCKET", str(bucket))
    monkeypatch.setenv("FAKE_LOG", str(log))
    work = tmp_path / "work"
    work.mkdir()
    (work / "alpamayo2edge").mkdir()
    out = work / "samples"
    assert [d["sample_id"] for d in lib.fetch(out, f"s3://gpu-bucket/{key}", sha)] == ["s1"]
    calls = [json.loads(x) for x in log.read_text().splitlines()]
    assert (
        calls[0][:2] == ["s3api", "get-object"]
        and calls[0][calls[0].index("--range") + 1] == f"bytes=0-{lib.MAX_MANIFEST}"
    )
    asked = {c[2].split("/", 3)[3] for c in calls[1:]}
    assert asked == {k for k in objects if "/s1/" in k} and len(asked) == 23
    assert not (work / "alpamayo2edge/samples.py").exists() and not (out / "extra.bin").exists()
    assert sorted(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file()) == sorted(
        str(f.relative_to(src)) for f in src.rglob("*") if f.is_file()
    )
    # a manifest that names a path outside the set: refused before any file
    bad = lib.canonical(
        {"schema": 1, "samples": [{"id": "s1", "files": {"sample.json": "0" * 64, "../../x.py": "0" * 64}}]}
    )
    bad_sha = hashlib.sha256(bad).hexdigest()
    (tmp_path / "bad.json").write_bytes(bad)
    bucket.write_text(
        json.dumps({f"datasets/alpamayo2edge/samples/set1/{bad_sha}/manifest.json": str(tmp_path / "bad.json")})
    )
    log.write_text("")
    with pytest.raises(lib.BadSet, match="must map sample.json and frames"):
        lib.fetch(work / "bad", f"s3://gpu-bucket/datasets/alpamayo2edge/samples/set1/{bad_sha}/", bad_sha)
    assert len(log.read_text().splitlines()) == 1
    bench = (ROOT / BENCH).read_text()
    assert 'samples.py" fetch "$SAMPLES_DIR" --s3 "$SAMPLES_S3"' in bench and 'aws s3 cp "$SAMPLES_S3"' not in bench


def test_an_oversized_or_deeply_nested_manifest_is_refused_before_it_is_parsed(tmp_path):
    """Also refused when the key is its own sha256. The depth is counted before json.loads, so it does not depend on
    the recursion limit: the test raises that first."""
    lib = _samples()
    deep = lambda n: b"[" * n + b"]" * n + b"\n"  # noqa: E731
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(1_000_000)
    try:
        for n, (body, match) in enumerate(
            (
                (b" " * lib.MAX_MANIFEST + b"{}\n", "larger than"),
                (deep(lib.MAX_JSON_DEPTH + 1), "nested deeper than 32 levels"),
                (deep(100_000), "nested deeper than 32 levels"),
                (deep(lib.MAX_JSON_DEPTH), r"want \{schema"),
            )
        ):
            root = tmp_path / str(n)
            root.mkdir()
            (root / "manifest.json").write_bytes(body)
            with pytest.raises(lib.BadSet, match=match):
                lib.check_set(root, hashlib.sha256(body).hexdigest())
            assert lib.main(["check", str(root), "--sha256", hashlib.sha256(body).hexdigest()]) == 2
        # brackets inside strings do not count, and sample.json has the same limit
        assert lib.load_json(b'{"a": "' + b"[" * 100 + b'\\"' + b"{" * 100 + b'"}', "x") == {
            "a": "[" * 100 + '"' + "{" * 100
        }
        with pytest.raises(lib.BadSet, match="nested deeper"):
            lib.load_json(b'{"a": ' + deep(40).strip() + b"}", "s1: sample.json")
    finally:
        sys.setrecursionlimit(limit)


def test_frames_over_the_byte_size_or_pixel_limits_are_refused_before_a_decode(tmp_path, monkeypatch):
    """The limits read the file and its header, in the local check and on the instance. Pillow's
    DecompressionBombWarning is a bad set."""
    lib = _samples()
    root = _make_set(tmp_path / "set")
    data, sha, (doc,) = lib.check_local(root)
    (root / "manifest.json").write_bytes(data)
    for name, value, match in (
        ("MAX_FRAME_BYTES", 100, "more than 100 bytes"),
        ("MAX_SIDE", 63, "at most 63 px"),
        ("MAX_SAMPLE_PIXELS", 22 * 64 * 32 - 1, "frames at most"),
    ):
        with monkeypatch.context() as m:
            m.setattr(lib, name, value)
            for check in (lambda: lib.check_local(root), lambda: lib.check_set(root, sha)):
                with pytest.raises(lib.BadSet, match=match):
                    check()
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1500)  # a 64 x 32 frame (2048 px) warns, below the error at 3000
    with pytest.raises(lib.BadSet, match="decompression bomb"):
        lib.raw_sample(doc, root / "s1", {}, from_numpy=lambda a: a, pixel_bounds={})


def test_the_raw_sample_has_upstreams_fields_camera_major_for_validate_sample(tmp_path):
    """D10: the keys and shapes of upstream's load_physical_aiavdataset at A2E_REF, with sample_id for clip_id."""
    lib = _samples()
    root = _make_set(tmp_path / "set", uniform=("CAMERA_REAR_LEFT_70FOV",))
    _, _, (doc,) = lib.check_local(root)
    bounds = {c: (1, 2) for c in (0, 1, 2, 3, 5, 6)}
    data = lib.raw_sample(doc, root / "s1", {"set": "set1"}, from_numpy=lambda a: a, pixel_bounds=bounds)
    assert set(data) == {
        "image_frames",
        "camera_indices",
        "absolute_timestamps",
        "ego_history_xyz",
        "ego_history_rot",
        "nav_text",
        "camera_pixel_bounds",
        "min_pixels",
        "max_pixels",
        "input_profile",
        "history_num_steps",
        "sample_id",
        "t0_us",
        "provenance",
    }
    img, cams, ts = data["image_frames"], data["camera_indices"], data["absolute_timestamps"]
    assert img.shape == (22, 1, 3, 32, 64) and img.dtype == np.uint8 and img.flags.c_contiguous
    assert cams.dtype == np.int64 and cams.tolist() == [0] * 3 + [1] * 5 + [2] * 3 + [3] * 3 + [5] * 3 + [6] * 5
    assert ts.dtype == np.int64 and ts[3:8].tolist() == [T0_ABS + o - 20_000 for o in lib.FRONT_OFFSETS_US]
    first = doc["cameras"][0]["frames"][0]["file"]  # the cross left camera's oldest frame (PNG)
    assert (img[0, 0].transpose(1, 2, 0) == np.asarray(Image.open(root / "s1" / first).convert("RGB"))).all()
    assert (data["ego_history_xyz"].shape, data["ego_history_rot"].shape, data["ego_history_xyz"].dtype) == (
        (1, 20, 3),
        (1, 20, 3, 3),
        np.float32,
    )
    assert (data["nav_text"], data["camera_pixel_bounds"], data["input_profile"], data["history_num_steps"]) == (
        ["Turn left in 40m"],
        bounds,
        "camera_subsampled",
        20,
    )
    assert data["provenance"] == {"set": "set1", "sample_id": "s1", "t0_us": T0_ABS}
    doc["uniform_cameras"] = ["CAMERA_CROSS_LEFT_120FOV"]
    with pytest.raises(lib.BadSet, match="not one colour"):
        lib.raw_sample(doc, root / "s1", {}, from_numpy=lambda a: a, pixel_bounds=bounds)


PINHOLE = {
    "model": "opencv_pinhole",
    "fx": 50.0,
    "fy": 50.0,
    "cx": 32.0,
    "cy": 16.0,
    "distortion": [0.01, 0.0, 0.0, 0.0, 0.0],
    "resolution": [64, 32],
    "T_ego_cam": T_EGO_CAM,
}


def test_the_bench_runs_a_sample_set_and_scores_only_the_samples_with_a_logged_future(tmp_path, monkeypatch, capsys):
    """D10: upstream's validate_sample gets each raw sample. A video has the camera overlay only with a calibration,
    and no best candidate without a future."""
    import av

    b, lib, seen = _bench(), _samples(), []
    _fake_upstream(monkeypatch, None, validate=seen.append)
    root = _make_set(tmp_path / "set", ids=("with-future",), calibration=PINHOLE)
    _make_set(root, ids=("no-future",), future=False, uniform=(lib.FRONT_WIDE,))
    data, sha, _ = lib.check_local(root)
    (root / "manifest.json").write_bytes(data)
    out = tmp_path / "out"
    args = ["run", "--ckpt", "c", "--samples", str(root), "--samples-ref", f"set1/{sha}", "--out", str(out)]
    assert b.main([*args, "--record", "tag=t1", "--video", str(ROOT / "scripts/alpamayo2edge/render_video.py")]) == 0
    assert REASONING not in capsys.readouterr().out
    nf, wf = [json.loads(x) for x in (out / "samples.jsonl").read_text().splitlines()]
    assert (nf["sample_id"], wf["sample_id"], nf["uniform_cameras"]) == ("no-future", "with-future", [lib.FRONT_WIDE])
    assert "min_ade_m" not in nf and nf["candidates"] == 6 and len(nf["pred_xyz"]) == 6 and REASONING in json.dumps(nf)
    assert (wf["candidates"], wf["min_ade_m"], wf["min_fde_m"]) == (6, 0.0, 0.0)
    result = json.loads((out / "result.json").read_text())
    assert (result["source"], result["sample_set"], result["measured"], result["scored"], result["min_ade_m_mean"]) == (
        "samples",
        {"name": "set1", "manifest_sha256": sha},
        2,
        1,
        0.0,
    )
    assert [d["image_frames"].shape for d in seen] == [(22, 1, 3, 32, 64)] * 2
    assert seen[0]["provenance"]["manifest_sha256"] == sha and seen[0]["nav_text"] == ["Turn left in 40m"]
    index = json.loads((out / "videos/videos.json").read_text())
    assert index["camera"] == lib.FRONT_WIDE and [
        (v["file"], v["best"], v["camera_overlay"]) for v in index["videos"]
    ] == [("videos/no-future.mp4", None, False), ("videos/with-future.mp4", 3, True)]
    with av.open(str(out / "videos/with-future.mp4")) as c:
        assert sum(1 for _ in c.decode(video=0)) == index["videos"][1]["frames"] == 84


def test_display_frames_go_into_the_manifest_and_are_checked_but_never_reach_the_model(tmp_path):
    """D10: display_frames are the video's frames."""
    lib = _samples()
    root = _make_set(tmp_path / "set", display=True)
    data, sha, docs = lib.check_local(root)
    files = json.loads(data)["samples"][0]["files"]
    assert len(files) == 23 + 84 and sum(k.startswith("display/") for k in files) == 84
    (root / "manifest.json").write_bytes(data)
    assert lib.check_set(root, sha)[0]["sample_id"] == "s1"
    assert [len(c["frames"]) for c in docs[0]["cameras"]] == [3, 5, 3, 3, 3, 5]  # the model's 22 frames only
    doc = json.loads((root / "s1/sample.json").read_text())
    for bad, why in (
        ({"t_us": T0_ABS + 7_000_000, "file": f"display/{T0_ABS + 7_000_000}.png"}, "each t_us increases"),
        ({"t_us": T0_ABS + 6_400_000, "file": "frames/x.png"}, "file must be display/"),
    ):
        broken = {**doc, "display_frames": doc["display_frames"] + [bad]}
        with pytest.raises(lib.BadSet, match=why):
            lib.check_doc(broken, "s1")
    (root / "manifest.json").unlink()
    (root / "s1/display/extra.png").write_bytes(b"x")
    with pytest.raises(lib.BadSet, match="files that sample.json does not name"):
        lib.check_local(root)


def test_the_video_of_a_set_with_display_frames_moves_and_draws_the_paths_on_each_frame(tmp_path, monkeypatch):
    """D10: a new image every 0.1 s, also after t0, each with the paths in the ego pose of its time."""
    lib, rv = _samples(), _renderer()
    root = _make_set(tmp_path / "set", calibration=PINHOLE, display=True)
    doc = json.loads((root / "s1/sample.json").read_text())
    seen = []
    real = rv.draw_frame

    def spy(static, bev, camera, cam_lines, *a, **kw):
        seen.append((int(camera[0, 0, 0]), cam_lines))
        return real(static, bev, camera, cam_lines, *a, **kw)

    monkeypatch.setattr(rv, "draw_frame", spy)
    logged = np.asarray(doc["logged_future_xyz"])
    pred = np.repeat(logged[None], 6, axis=0)
    got = rv.render_sample(
        doc, root / "s1", pred, logged, (np.zeros(6), np.zeros(6)), None, tmp_path / "out", decode=lib.decode_frame
    )
    assert got["frames"] == 84 and got["camera_overlay"]
    after = [x for x in seen[19:]]  # from t0 on
    assert len({level for level, _ in after}) >= 60  # a new image every 0.1 s, not the t0 frame held
    first_y = [min(p[1] for run in dict(lines)["logged"] for p in run) for _, lines in (after[0], after[30])]
    assert all(lines for _, lines in after[:30]) and first_y[0] != first_y[1]  # drawn on each image, moving with it


def test_the_pinhole_projection_is_opencvs_and_drops_points_past_the_distortion_fold():
    """D10: the fold is the radius where k1 < 0 turns the model back into the image. A point behind the camera is
    dropped too."""
    import cv2

    rv = _renderer()
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(-3, 3, 50), rng.uniform(-2, 2, 50), rng.uniform(4, 40, 50)])
    fx, fy, cx, cy, dist = 1000.0, 990.0, 960.5, 540.25, [-0.3, 0.1, 0.001, -0.002, -0.02]
    px, _ = rv.pinhole_project(pts, fx, fy, cx, cy, dist, (1920, 1080))
    want, _ = cv2.projectPoints(
        pts, np.zeros(3), np.zeros(3), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), np.array(dist)
    )
    assert np.allclose(px, want.reshape(-1, 2), atol=1e-6)
    folded = np.array([[1.6, 0.0, 1.0], [0.0, 0.0, -5.0], [0.5, 0.0, 1.0]])  # r = 1.6 lands at u = 1331 by the model
    _, valid = rv.pinhole_project(folded, 1000.0, 1000.0, 960.0, 540.0, [-0.3, 0.0, 0.0, 0.0], (1920, 1080))
    assert valid.tolist() == [False, False, True]
    ahead = np.stack([np.arange(5.0, 65.0), np.zeros(60), np.zeros(60)], axis=1)
    for cal in (
        {**PINHOLE, "fx": 1000.0, "fy": 1000.0, "cx": 960.0, "cy": 540.0, "resolution": [1920, 1080]},
        {
            "model": "ftheta",
            "fw_poly": [0.0, 1000.0],
            "principal_point": [960.0, 540.0],
            "resolution": [1920, 1080],
            "T_ego_cam": T_EGO_CAM,
        },
    ):
        (line,) = rv.calibration_lines(ahead, cal, (192, 108))
        u, v = np.array(line).T
        assert len(line) == 60 and np.allclose(u, 96.0) and (v > 54.0).all() and (np.diff(v) < 0).all(), cal["model"]


# put-object stores its --body under FAKE_LOG.store/. FAKE_TAMPER=change:<path> or link:<path> changes the file at
# the first upload, between check and upload
_UPLOAD_AWS = r"""
import json, os, shutil, sys
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(json.dumps(a) + "\n")
if a[:2] == ["ssm", "get-parameter"]:
    if a[a.index("--name") + 1] == "/pai-auto/artifacts/bucket":
        print("gpu-bucket"); sys.exit(0)
    print("An error occurred (ParameterNotFound)", file=sys.stderr); sys.exit(254)
if a[:2] == ["s3api", "head-object"]:
    sys.exit(254)
if a[:2] == ["s3api", "put-object"]:
    store = os.environ["FAKE_LOG"] + ".store"
    os.makedirs(store, exist_ok=True)
    body = open(a[a.index("--body") + 1], "rb").read()
    open(os.path.join(store, a[a.index("--key") + 1].replace("/", "|")), "wb").write(body)
    mode, _, path = os.environ.get("FAKE_TAMPER", "").partition(":")
    try:
        os.close(os.open(store + ".tampered", os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        mode = ""
    if mode == "change":
        open(path, "ab").write(b" ")
    elif mode == "link":
        os.rename(path, path + ".real"); os.symlink(path + ".real", path)
sys.exit(0)
"""


def _upload(tmp_path, root, **env):
    """bin/upload_samples.py: (the result, the aws calls)."""
    bindir, log = tmp_path / "bin", tmp_path / "aws.log"
    bindir.mkdir(exist_ok=True)
    write_exe(bindir, "aws", _UPLOAD_AWS, shebang=f"#!{sys.executable}\n")
    log.write_text("")
    r = run_python(
        "-I",
        ROOT / "bin/upload_samples.py",
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": f"{bindir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "FAKE_LOG": str(log),
            "REGION": "us-east-2",
            "DIR": str(root),
            "NAME": "set1",
            **env,
        },
    )
    return r, [json.loads(x) for x in log.read_text().splitlines()]


def test_a_malformed_json_type_is_refused_and_the_upload_exits_2_with_nothing_uploaded(tmp_path):
    """A list in place of a name or a model, and a folder named manifest.json, are a bad set, not a traceback."""
    lib = _samples()
    root = _make_set(tmp_path / "set")
    base = json.loads((root / "s1/sample.json").read_text())
    for change in (
        lambda d: d["cameras"][0].update(name=["x"]),
        lambda d: d.update(uniform_cameras=[["x"]]),
        lambda d: d.update(calibration={lib.FRONT_WIDE: {"model": ["x"]}}),
    ):
        d = json.loads(json.dumps(base))
        change(d)
        (root / "s1/sample.json").write_text(json.dumps(d))
        with pytest.raises(lib.BadSet):
            lib.check_local(root)
        r, calls = _upload(tmp_path, root, DRY_RUN="1")
        assert r.returncode == 2 and "nothing was uploaded" in r.stderr and "Traceback" not in r.stderr and not calls
    (root / "s1/sample.json").write_text(json.dumps(base))
    (root / "manifest.json").mkdir()
    with pytest.raises(lib.BadSet, match="not a regular file"):
        lib.check_local(root)


def test_the_upload_plan_prints_the_key_and_writes_nothing_and_the_start_puts_the_manifest_last(tmp_path):
    """Each file goes as the bytes that it hashed again, tagged pai-pii=unredacted. A file that changes, or becomes a
    link, after the check stops the upload with no manifest (D10)."""
    lib = _samples()
    root = _make_set(tmp_path / "set", ids=("s1", "s2"))
    data, sha, _ = lib.check_local(root)
    store = tmp_path / "aws.log.store"
    dest = f"s3://gpu-bucket/datasets/alpamayo2edge/samples/set1/{sha}/"
    r, calls = _upload(tmp_path, root, DRY_RUN="1")
    assert r.returncode == 0 and f"destination: {dest} (not there yet)" in r.stdout and f"SAMPLES={dest}" in r.stdout
    assert "--yes" not in r.stdout and f"would upload: {dest}s1/ (23 files" in r.stdout
    cli_command(next(x for x in r.stdout.splitlines() if x.startswith("next: "))[len("next: ") :])  # a real command
    assert r.stdout.rstrip().endswith(f"--samples {dest}")
    assert [c[:2] for c in calls] == [["ssm", "get-parameter"], ["s3api", "head-object"]]
    (tmp_path / "t").mkdir()
    r, calls = _upload(tmp_path, root, TMPDIR=str(tmp_path / "t"))
    puts = [c for c in calls if c[:2] == ["s3api", "put-object"]]
    key = dest.split("/", 3)[3]
    keys = [c[c.index("--key") + 1] for c in puts]
    files = sorted(str(f.relative_to(root)) for f in root.rglob("*") if f.is_file())
    assert r.returncode == 0 and len(puts) == 47 and keys[-1] == f"{key}manifest.json"
    assert sorted(k[len(key) :] for k in keys[:-1]) == files and all("--checksum-algorithm" in c for c in puts)
    assert all(c[c.index("--tagging") + 1] == "pai-pii=unredacted" for c in puts)
    assert not list((tmp_path / "t").iterdir())  # the checked bytes went from a private folder, deleted after
    assert (store / f"{key}manifest.json".replace("/", "|")).read_bytes() == data
    assert all((store / f"{key}{f}".replace("/", "|")).read_bytes() == (root / f).read_bytes() for f in files)
    for mode, match in (("change", "changed since the check"), ("link", "symbolic link")):
        work = tmp_path / mode
        shutil.copytree(root, work / "set")
        shutil.rmtree(store)
        (tmp_path / "aws.log.store.tampered").unlink()
        r, calls = _upload(tmp_path, work / "set", FAKE_TAMPER=f"{mode}:{work / 'set/s2/sample.json'}")
        assert r.returncode == 2 and match in r.stderr and "no manifest.json" in r.stderr, (mode, r.stderr)
        assert not any(
            c[c.index("--key") + 1].endswith("manifest.json") for c in calls if c[:2] == ["s3api", "put-object"]
        )
    (root / "s1/sample.json").write_text("{}")
    r, calls = _upload(tmp_path, root, DRY_RUN="1")
    assert r.returncode == 2 and "nothing was uploaded" in r.stderr and calls == []


def test_the_launcher_passes_the_sample_set_to_the_bench_as_its_launch_tag(tmp_path):
    """D10: the plan checks that the prefix is in the artifacts bucket and holds its manifest."""
    sha = "ab" * 32
    prefix = f"s3://gpu-bucket/datasets/alpamayo2edge/samples/set1/{sha}/"
    plan = {"ALPAMAYO_VERSION": "2edge", "ALPAMAYO_ARGS": "edge01", "ALPAMAYO_SAMPLES": prefix}
    r, calls = _launch(tmp_path, **plan)
    assert r.returncode == 0 and "DRY_RUN ok" in r.stdout, (r.stdout, r.stderr)
    (head,) = [c for c in calls if c[:2] == ["s3api", "head-object"]]
    assert head[head.index("--key") + 1] == f"datasets/alpamayo2edge/samples/set1/{sha}/manifest.json"
    (ri,) = [c for c in calls if "run-instances" in c]
    assert f"{{Key=AlpamayoSamples,Value=set1/{sha}}}" in next(x for x in ri if x.startswith("ResourceType=instance,"))
    for env, code in (
        ({"ALPAMAYO_VERSION": "1.5"}, 2),
        ({"ALPAMAYO_SAMPLES": prefix.replace("gpu-bucket", "other")}, 2),
        ({"ALPAMAYO_SAMPLES": prefix.replace("/set1/", "/set 1/")}, 2),
        ({"ALPAMAYO_SAMPLES": prefix.replace("/set1/", "/set2/")}, 1),
    ):
        r, calls = _launch(tmp_path, **{**plan, **env})
        assert r.returncode == code and not [c for c in calls if "run-instances" in c], (env, r.stderr)
    dispatch = (ROOT / "scripts/alpamayo_bench.sh").read_text()
    assert (
        "TAG_SAMPLES=$(get_tag AlpamayoSamples)" in dispatch
        and 'A2E_SAMPLES="$TAG_SAMPLES" A2E_RECIPE="$TAG_RECIPE"' in dispatch
    )
    bench = (ROOT / BENCH).read_text()
    assert (
        'SAMPLES="${A2E_SAMPLES:-}"' in bench
        and 'INPUT_ARGS=(--samples "$SAMPLES_DIR" --samples-ref "$SAMPLES")' in bench
    )


def test_a_run_writes_the_folder_of_its_run_id_and_run_json_names_the_sample_set(tmp_path):
    """D10: a sample set's outputs (operator data, private) never share a folder with the confidential outputs of the
    events, whatever the tag."""
    text = (ROOT / BENCH).read_text()
    block = re.search(r'^RP=\$\(mktemp -d\).*?^S3="s3://\$BUCKET/\$\{RUN_DIR%/\}"\n', text, re.M | re.S).group(0)
    begin = text.index("run_manifest_begin alpamayo2edge")
    assert text.index(block) < begin < text.index('[ -z "$SAMPLES" ] || run_record param samples "$SAMPLES"')
    env, s3, _log = fake_aws_cli(tmp_path)
    for f in ("scripts/run_paths.sh", "stacks/layout.py"):
        (s3 / "b/code/scripts").mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, s3 / "b/code/scripts" / f.rsplit("/", 1)[1])
    write_exe(tmp_path / "fakebin", "timeout", 'shift; exec "$@"\n')
    write_exe(tmp_path / "fakebin", "sudo", "exit 0\n")
    rid = layout.new_run_id()
    part = tmp_path / "run-folder.sh"  # the bench's block, a script of its own: RUN_ID is its argument
    part.write_text("BUCKET=b RUN_ID=$1\n" + block + 'echo "$S3/"\n')
    for run_id, out in ((rid, f"s3://b/{layout.run_prefix('alpamayo2edge', rid)}"), ("t1", None)):
        r = subprocess.run(["bash", str(part), run_id], capture_output=True, text=True, timeout=60, env=env)
        assert (r.stdout.strip() == out) if out else (r.returncode == 1 and "FAIL: no run folder" in r.stdout), r.stdout
    # The launcher: a tag that starts with samples- is an ordinary tag, and each plan shows the folder of its own ID
    outs = []
    for extra in (
        {"ALPAMAYO_ARGS": "samples-x"},
        {
            "ALPAMAYO_ARGS": "own01",
            "ALPAMAYO_SAMPLES": f"s3://gpu-bucket/datasets/alpamayo2edge/samples/set1/{'ab' * 32}/",
        },
    ):
        r, _ = _launch(tmp_path, ALPAMAYO_VERSION="2edge", **extra)
        assert r.returncode == 0, r.stderr
        outs += [x for x in r.stdout.splitlines() if x.startswith("output: s3://gpu-bucket/runs/stage=alpamayo2edge/")]
    assert len(outs) == 2 and outs[0] != outs[1], outs


# --- D11: the single-node SFT recipe (AlpamayoVersion=2edgesft) -------------------------------------------------------
def test_the_sft_is_dispatched_with_its_gpu_count_pinned_and_checks_the_dataset_licence_first(tmp_path):
    """D11: only the SFT gets the GPU count of `AlpamayoGpus`. The recipe has its own commit. The single-node debug
    config sends no metric out of the account."""
    dispatch = (ROOT / "scripts/alpamayo_bench.sh").read_text()
    block = re.search(r'^GPUS="\$\{TAG_GPUS:-\$\{GPUS:-\}\}"\n.*?^fi\n', dispatch, re.M | re.S).group(0)
    part = tmp_path / "gpus.sh"  # the dispatch's block, a script of its own: SCRIPT and TAG_GPUS are its arguments
    part.write_text("SCRIPT=$1 TAG_GPUS=$2\n" + block + 'echo "[$GPUS]"\n')
    for script, tag, out in (
        ("alpamayo2edge_sft.sh", "4", "4"),
        ("alpamayo2super_sft.sh", "4", ""),
        ("alpamayo2edge_sft.sh", "", ""),
    ):
        r = subprocess.run(["bash", str(part), script, tag], capture_output=True, text=True, timeout=30)
        assert r.stdout.strip().splitlines()[-1] == f"[{out}]", (script, tag, r.stdout)
    assert (
        'RUN_ID="$RUN_ID" SAVE_STEPS="$SAVE_STEPS" RESUME_FROM="$TAG_RESUME" ${GPUS:+GPUS="$GPUS"} '
        'A2E_SAMPLES="$TAG_SAMPLES" A2E_RECIPE="$TAG_RECIPE" A2E_RECIPE_VAL="$TAG_RECIPE_VAL" '
        'A2E_CHECKPOINT="$TAG_CHECKPOINT" A2E_FULL="$TAG_FULL" "/opt/$SCRIPT" $ARGS'
    ) in re.sub(r"\s*\\\n\s*", " ", dispatch)
    env = pins.env()
    ref = env["PIN_A2E_SFT_RECIPES_REF"]
    assert COMMIT.fullmatch(ref) and script_default(SFT, "A2E_SFT_RECIPES_REF") == ref != env["PIN_RECIPES_REF"]
    assert script_default(SFT, "A2E_REV") == env["PIN_A2E_REV"]
    assert script_default(SFT, "HF_DATASET_REV") == pins.HF_DATASETS["nvidia/PhysicalAI-Autonomous-Vehicles"]
    row = next(
        x
        for x in (ROOT / "THIRD_PARTY_LICENSES.md").read_text().splitlines()
        if f"`{ref[:12]}` (`A2E_SFT_RECIPES_REF`)" in x
    )
    assert f"/blob/{ref}/" in row
    text = code_only((ROOT / SFT).read_text())
    assert "ALLOW_UNPINNED" not in text
    for var in ("A2E_SFT_RECIPES_REF", "A2E_REV", "HF_DATASET_REV"):
        _check_revision_line(tmp_path, text, var)
    # the PhysicalAI-AV licence, but in the Tartan mode (D14), which reads nothing from PhysicalAI-AV: the token only
    assert "LICENCES=(nvidia/PhysicalAI-Autonomous-Vehicles)\n" in text
    assert re.search(
        r'if \[ -n "\$A2E_RECIPE" \]; then\n(?:\s*#.*\n)*\s*CONFIG=sft_joint_tartan [^\n]*LICENCES=\(\)', text
    )
    check = text.index(_licence_check_line(text, 'hf_token_check ${LICENCES[@]+"${LICENCES[@]}"}'))
    assert check < min(text.index(s) for s in ("git init", "uv sync", "snapshot_download", "download_pai.py"))
    assert 'fetch -q --depth 1 origin "$A2E_SFT_RECIPES_REF"' in text and "git clone" not in text
    assert "trust_remote_code" not in text
    train = next(x for x in text.replace("\\\n", " ").splitlines() if " torchrun " in x)
    assert '--standalone --nproc_per_node "$GPUS" -m alpamayo2edge_sft.train_hf' in train
    assert "CONFIG=sft_joint_single_node_debug" in text and "trainer.deepspeed=configs/deepspeed/zero3.json" in text
    assert "WANDB_MODE=disabled" in text


def test_the_sft_environment_builds_only_with_hash_pinned_tools_and_no_build_isolation():
    """D11: the recipe's lock builds sdists, so the pinned build tools come first and uv fetches no build backend. No
    uv step gets the HF token."""
    lock = (ROOT / "scripts/alpamayo2edge/sft-build-requirements.txt").read_text()
    reqs = re.findall(r"^([a-z0-9-]+)==[0-9.]+ \\\n +--hash=sha256:[0-9a-f]{64}$", lock, re.M)
    assert len(reqs) == len(re.findall(r"^[a-z]", lock, re.M)) and {"setuptools", "hatchling", "editables"} <= set(reqs)
    assert any(
        r.name == "ALPAMAYO2EDGE_SFT_BUILD_LOCK" and r.value == "scripts/alpamayo2edge/sft-build-requirements.txt"
        for r in pins.records()
    )
    text = code_only((ROOT / SFT).read_text()).replace("\\\n", " ")
    assert text.count("uv sync") == text.count("uv pip install") == 1 and "pip install" not in text.replace(
        "uv pip install", ""
    )
    steps = next(x for x in text.splitlines() if "uv sync" in x).split("&&")
    tools = next(i for i, s in enumerate(steps) if "uv pip install" in s)
    sync = next(i for i, s in enumerate(steps) if "uv sync" in s)
    assert tools < sync and re.search(
        r"--require-hashes --no-deps +--only-binary=:all: -r \"\$BUILD_REQ\"", steps[tools]
    )
    assert re.search(r"uv sync --locked --no-dev --inexact --no-build-isolation\b", steps[sync])
    for s in steps:
        if re.search(r"\buv (venv|pip|sync)\b", s):
            assert s.lstrip("{ ").startswith("env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout "), s


def test_the_launcher_plans_the_sft_on_the_types_with_its_gpu_count_and_refuses_bad_words(tmp_path):
    """D11: eight GPUs by default, on the 2sft types. A resume needs the named run's folder and its saved state."""
    for gpus, types_ in (
        ("", "p5.48xlarge p4d.24xlarge"),
        ("8", "p5.48xlarge p4d.24xlarge"),
        ("4", "g6e.12xlarge g6e.24xlarge"),
        ("1", "p5.4xlarge"),
    ):
        r, calls = _launch(tmp_path, ALPAMAYO_VERSION="2edgesft", ALPAMAYO_ARGS="sft01 40", ALPAMAYO_GPUS=gpus)
        assert r.returncode == 0 and "DRY_RUN ok" in r.stdout and f"types={types_} " in r.stdout, (gpus, r.stderr)
        (ri,) = [c for c in calls if "run-instances" in c]
        assert "--dry-run" in ri and ri[ri.index("--instance-type") + 1] == types_.split()[0]
        instance = next(x for x in ri if x.startswith("ResourceType=instance,"))
        assert "{Key=AlpamayoVersion,Value=2edgesft}" in instance and "{Key=AlpamayoArgs,Value=sft01 40}" in instance
        assert f"{{Key=AlpamayoGpus,Value={gpus or 8}}}" in instance, instance
    r, calls = _launch(tmp_path, ALPAMAYO_VERSION="2edgesft", ALPAMAYO_GPUS="4", TYPES="g6e.24xlarge")
    assert r.returncode == 0 and "g6e.24xlarge" in json.dumps(calls), r.stderr
    # an untested type with the asked GPU count runs as a test. A known type with another count stops it offline
    r, calls = _launch(tmp_path, ALPAMAYO_VERSION="2edgesft", ALPAMAYO_GPUS="4", TYPES="g9x.12xlarge")
    assert r.returncode == 0 and "is not a tested type of the 2edgesft bench" in r.stderr, r.stderr
    r, calls = _launch(tmp_path, ALPAMAYO_VERSION="2edgesft", ALPAMAYO_GPUS="4", TYPES="p5.48xlarge")
    assert r.returncode == 2 and not calls, r.stderr
    # a table entry <type>:<count> is no instance type
    for t, gpus in (("g6e.12xlarge:4", "4"), ("g6e.12xlarge:4", "8")):
        r, calls = _launch(tmp_path, ALPAMAYO_VERSION="2edgesft", ALPAMAYO_GPUS=gpus, TYPES=t)
        assert r.returncode == 2 and "is not an instance type name" in r.stderr and not calls, (t, gpus, r.stderr)
    # --alpamayo-save-steps needs no tag: the run ID names the folder
    for version, args in (("2edgesft", "sft01"), ("2sft", "s.1"), ("2edgesft", "")):
        r, calls = _launch(tmp_path, ALPAMAYO_VERSION=version, ALPAMAYO_ARGS=args, ALPAMAYO_SAVE_STEPS="10")
        assert r.returncode == 0 and "{Key=AlpamayoSaveSteps,Value=10}" in json.dumps(calls), (version, r.stderr)
    r, calls = _launch(tmp_path, ALPAMAYO_VERSION="2edgesft", ALPAMAYO_ARGS="sft01")
    assert r.returncode == 0 and "AlpamayoSaveSteps" not in json.dumps(calls), r.stderr
    # --resume-from: a new run that continues the saved state of the run it names
    old = layout.new_run_id(ms=1_700_000_000_000)
    folder = layout.run_prefix("alpamayo2edgesft", old)
    for runs_, size, ok in ((folder, "4096", True), (folder, "0", False), ("", "4096", False)):  # ok, released, no run
        r, calls = _launch(
            tmp_path,
            ALPAMAYO_VERSION="2edgesft",
            ALPAMAYO_ARGS="sft02",
            ALPAMAYO_SAVE_STEPS="10",
            RESUME_FROM=old,
            FAKE_RUNS=runs_,
            FAKE_STATE_SIZE=size,
        )
        assert (r.returncode == 0) == ok and ok == any("run-instances" in c for c in calls), (runs_, size, r.stderr)
        assert not ok or f"{{Key=AlpamayoResumeFrom,Value={old}}}" in json.dumps(calls), calls
    for env in (
        {"ALPAMAYO_VERSION": "2edgesft", "ALPAMAYO_GPUS": "4", "TYPES": "p5.48xlarge"},
        {"ALPAMAYO_VERSION": "2edgesft", "TYPES": "g7e.2xlarge"},
        {"ALPAMAYO_VERSION": "2edgesft", "ALPAMAYO_GPUS": "2"},
        {"ALPAMAYO_VERSION": "2sft", "ALPAMAYO_GPUS": "4"},
        {"ALPAMAYO_GPUS": "8"},
        {"ALPAMAYO_VERSION": "2edgesft", "ALPAMAYO_ARGS": "sft01 z2off"},
        {"ALPAMAYO_VERSION": "2edgesft", "ALPAMAYO_ARGS": "sft01 0"},
        {"ALPAMAYO_VERSION": "2edgesft", "ALPAMAYO_ARGS": "sft01 1000"},
        {"ALPAMAYO_VERSION": "2edgesft", "ALPAMAYO_ARGS": "sft.01"},
        {"ALPAMAYO_VERSION": "2edge", "ALPAMAYO_ARGS": "e1", "ALPAMAYO_SAVE_STEPS": "10"},
        {"ALPAMAYO_VERSION": "2edgesft", "ALPAMAYO_ARGS": "sft01", "ALPAMAYO_SAVE_STEPS": "0"},
        {"ALPAMAYO_ARGS": "sft01", "ALPAMAYO_SAVE_STEPS": "10"},
        {"ALPAMAYO_VERSION": "2edgesft", "RESUME_FROM": "sft01"},
        {"ALPAMAYO_VERSION": "2edgesft", "ALPAMAYO_SAVE_STEPS": "10", "RESUME_FROM": "runs/x/"},
    ):
        r, calls = _launch(tmp_path, **env)
        assert r.returncode == 2 and not calls, (env, r.stderr)


def test_the_sft_billing_guard_covers_every_step_timeout_and_the_uploads_on_exit():
    """D11: the bench's guard rule, for the SFT."""
    text = code_only((ROOT / SFT).read_text())
    guard = int(re.search(r"^sudo shutdown -h \+(\d+)", text, re.M).group(1))
    # the restore of a checkpoint set runs under resume.sh's RESUME_PY_TIMEOUT (resume.py restore has no limit)
    limits = re.findall(r"\btimeout (\d+)m\b|\bRESUME_PY_TIMEOUT=(\d+)m resume_restore\b", text)
    steps = sum(int(a or b) for a, b in limits)
    assert 'RESUME_PY_TIMEOUT=30m resume_restore set "$WORK/restored"' in text
    # resume.sh puts the limit on the resume.py process of that call only
    r = subprocess.run(
        [
            "bash",
            "-c",
            '. "$1"; timeout() { echo "limit $1 $3"; }; python3() { echo "no limit $2"; }; '
            "RESUME_PY_TIMEOUT=30m resume_py restore; resume_py records",
            "_",
            str(ROOT / "scripts/resume.sh"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = r.stdout.splitlines()
    assert lines[0] == "limit 30m -I" and lines[1].startswith("no limit ") and lines[1].endswith("/resume.py"), r.stdout
    phases = len(re.findall(r'\bphase "', text))
    # the bench's untimed calls, and resume.sh's other S3 reads and writes (SAVE_STEPS only)
    untimed = 2 + 4 + 6 + 10
    assert guard > steps + phases + untimed + 15, (guard, steps, phases)  # 15 min to spare
    for seg in re.split(r"&&|\|\||;|\{", text.replace("\\\n", " ")):
        if re.match(r"\s*(echo|phase|printf|stop)\b", seg):  # a message, not a command
            continue
        if re.search(r"\baws s3 cp\b|\bgit -C \S+ fetch\b|\buv sync\b|\"\$PY\" |\bnvidia-smi\b|\btorchrun\b", seg):
            assert re.search(r"\btimeout \d+m\b", seg), seg.strip()
    # the toolkit install runs in one timed shell, before the clone. Only the pinned version installs: without it in
    # the signed index, the run stops and names the pin (AGENTS.md)
    block = re.search(r"timeout \d+m bash -c '\n *\. \"\$HOME/fetch_verified\.sh\".*?\n *RC=\$\?\n", text, re.S).group(
        0
    )
    assert (
        block.count("apt-get -o DPkg::Lock::Timeout=600 install") == 1
        and 'install -y -q "cuda-toolkit-12-8=$CUDA_TOOLKIT_APT_VER"' in block
    )
    assert 'apt-cache show "cuda-toolkit-12-8=$CUDA_TOOLKIT_APT_VER" >/dev/null 2>&1 || exit 3' in block
    assert re.search(r'\[ "\$RC" != 3 \] \|\| \{ phase "FAIL: [^"]*move the pin CUDA_TOOLKIT_APT_VER', text)
    assert text.index(block) < text.index("git init") and not re.search(r"install -y -q cuda-toolkit-12-8\b", text)
    assert 'grep -q "release 12.8,"' in text and 'run_record param cuda_toolkit "12.8 ($CUDA_FROM)"' in text
    trap = re.search(r"^finish\(\) \{.*?^\}\n", text, re.M | re.S).group(0)
    assert 'aws s3 cp "$OUT/" "$S3/" --recursive' in trap and 'phase "EXIT' in trap and "shutdown -h +2" in trap
    assert text.index("trap finish EXIT") < text.index("NGPU=$("), "the trap is set first"
    assert "resume_stop" in trap


def test_the_sft_writes_run_json_and_the_log_that_runs_and_the_ui_open():
    """`pai runs` and the UI open its log, result.json and train.log. The run that it resumes from is its parent."""
    rid = layout.new_run_id()
    text = code_only((ROOT / SFT).read_text())
    assert "alpamayo2edgesft" in runs.OTHER_GPU_DIRS and "alpamayo2edgesft" in app.STEP_DIRS["gpu"]
    assert (
        runs.log_key_of("gpu", "alpamayo2edgesft", rid)
        == layout.run_prefix("alpamayo2edgesft", rid) + "alpamayo2edgesft.log"
    )
    assert 'aws s3 cp "$LOG" "$S3/alpamayo2edgesft.log"' in text
    assert 'pai_run_dir artifacts alpamayo2edgesft "$3"' in text and 'S3="s3://$BUCKET/${RUN_DIR%/}"' in text
    assert 'run_record parent alpamayo2edgesft "$RESUME_FROM" "$RESUME_FROM_URI"' in text
    begin, trap = text.index('run_manifest_begin alpamayo2edgesft "$RUN_ID" "$S3" '), text.index("trap finish EXIT")
    assert begin < trap
    assert 'run_manifest_finish "$rc"' in re.search(r"^finish\(\) \{.*?^\}\n", text, re.M | re.S).group(0)
    for record in (
        'run_record model nvidia/Alpamayo2-Edge "$A2E_REV" hf',
        'run_record code alpamayo-recipes "$RECIPES_REPO" "$A2E_SFT_RECIPES_REF"',
        'run_record input hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles physicalai_av "$HF_DATASET_REV"',
    ):
        assert record in text, record
    assert '> "$OUT/result.json"' in text and '| tee "$OUT/train.log"' in text


def test_the_sft_checks_that_the_recipe_lock_installs_the_inference_code_at_a2e_ref(tmp_path):
    """D11: A2E_REF is the code that the licence record names. A decoy source line elsewhere does not pass."""
    text = code_only((ROOT / SFT).read_text())
    assert script_default(SFT, "A2E_REF") == pins.env()["PIN_A2E_REF"]
    check = re.search(r"^A2E_LOCK_SRC=\$\(awk .*?^run_record code alpamayo2-edge [^\n]*\n", text, re.M | re.S).group(0)
    assert text.index(check) < text.index("uv sync")
    ref, other = pins.env()["PIN_A2E_REF"], "0" * 40
    git = 'source = {{ git = "https://github.com/NVlabs/alpamayo2-edge.git?rev={0}#{0}" }}\n'
    edge = '[[package]]\nname = "alpamayo2-edge"\nversion = "0.1.0"\n'
    pypi = 'source = { registry = "https://pypi.org/simple" }\n'
    decoy = '[[package]]\nname = "decoy"\nversion = "1.0"\n' + git.format(ref)
    part = tmp_path / "lock-check.sh"  # the run's check, a script of its own: RECIPE and A2E_REF are its arguments
    part.write_text('phase() { echo "$1"; }; run_record() { echo "record $*"; }; RECIPE=$1 A2E_REF=$2\n' + check)
    for lock, ok in (
        (edge + git.format(ref), True),
        (edge + git.format(other), False),
        (edge + pypi + decoy, False),  # the right line, another package
        (edge + pypi + "\n[package.metadata]\n" + git.format(ref), False),  # the right line, a sub-table
        (edge + git.format(ref) + edge + git.format(other), False),  # two alpamayo2-edge tables
        (decoy, False),
    ):
        (tmp_path / "uv.lock").write_text("version = 1\n\n" + lock)
        r = subprocess.run(["bash", str(part), str(tmp_path), ref], capture_output=True, text=True, timeout=30)
        assert (r.returncode == 0) == ok, (lock, r.stdout)
        assert (f"record code alpamayo2-edge https://github.com/NVlabs/alpamayo2-edge.git {ref}" in r.stdout) == ok, (
            lock
        )

"""Stage 5 from NCore clips (INPUT=ncore) and multiview Transfer (MULTIVIEW=1), offline: a fake NCore SDK and ffmpeg.

ncore_plan.py's budgets, views and instance types must match their copies in stacks/sfn_runner/stages.py and
bin/run-gpu.sh.
"""

from __future__ import annotations

import datetime as dt
import importlib
import json
import os
import re
import subprocess
import sys
import types

import numpy as np
import pytest

import cfn
from helpers import (
    CLI,
    RUN_GPU,
    fake_aws_env,
    load_module,
    pins_env,
    run_bash,
    run_gpu_types,
    run_python,
    tracked_files,
    write_exe,
)
from sfn_fakes import BUCKET, CLIP, R1, RUN, FakeEc2, FakeS3, launch, poll, use, validate
from stacks import layout as L
from stacks import transfer_multiview_stack as mvs
from stacks.sfn_runner import handler as H
from stacks.sfn_runner import stages as S
from stacks.stage_machine import BATCH_ATTEMPTS


def _own(run_id: str) -> str:
    """The transfer run folder (transfer-mv writes transfer's)."""
    return L.run_prefix("transfer", run_id, "artifacts")


ROOT = cfn.REPO_ROOT
NCORE_DIR = ROOT / "scripts/transfer_ncore"
sys.path.insert(0, str(NCORE_DIR))
import ncore_plan as P  # noqa: E402


# ---------------------------------------------------------------------------------------------------------
# ncore_plan: views, timelines, budgets
# ---------------------------------------------------------------------------------------------------------
def test_views_follow_the_upstream_key_order():
    # cosmos_transfer2/multiview_config.py MULTIVIEW_CAMERA_KEYS at TRANSFER_REF (scripts/run_transfer.sh)
    assert list(P.VIEWS) == ["front_wide", "cross_right", "rear_right", "rear", "rear_left", "cross_left", "front_tele"]
    assert tuple(P.VIEWS) == S.MV_VIEWS
    assert P.VIEWS == S.MV_VIEW_CAMERAS  # Validate's copy, for the cosmos3-auto captions
    assert P.parse_views("") == list(P.VIEWS)
    assert P.parse_views("rear, front_wide,rear") == ["front_wide", "rear"]
    with pytest.raises(P.PlanError, match="unknown view"):
        P.parse_views("front")
    assert all(P.CAMERA_RE.match(c) for c in P.VIEWS.values())


@pytest.mark.parametrize("chunks,frames", [(1, 87), (2, 171), (3, 255), (4, 339)])
def test_multiview_frames_match_the_upstream_chunking(chunks, frames):
    """29 frames per chunk at 10 fps, 1 frame overlap (multiview.py max_chunks), inputs at 30 fps."""
    assert P.mv_frames(chunks) == frames
    assert P.mv_frames(chunks, 10) == frames // 3
    upstream_max_chunks = 1 + (P.mv_frames(chunks, 10) - P.MV_CHUNK) // (P.MV_CHUNK - P.MV_OVERLAP)
    assert upstream_max_chunks == chunks
    # view_integrity's request (quality_gate.py integrity --expect)
    r = run_python("-I", NCORE_DIR / "ncore_plan.py", "mv-expect", "--chunks", chunks, capture_output=True, text=True)
    assert r.stdout.strip() == f"frames={frames // 3},fps=10,size=1280x720"
    with pytest.raises(P.PlanError):
        P.mv_frames(5)


def test_timeline_selects_by_time_not_by_spreading_frames():
    """Frames spread over the whole clip would turn a 20 s clip into a sped-up 5 s video."""
    ts30 = [1_000_000 + int(i * 1e6 / 30) for i in range(600)]  # 20 s at 30 fps
    ts_off = [t + 7_000 for t in ts30]  # a second camera, 7 ms later
    plan = P.plan_timeline({"camera_a": ts30, "camera_b": ts_off}, "camera_a", 16, 2, 10)
    assert len(plan["times_us"]) == 160
    assert plan["times_us"][0] == 3_000_000 and plan["times_us"][1] - plan["times_us"][0] == 62_500
    a, b = plan["cameras"]["camera_a"], plan["cameras"]["camera_b"]
    assert a[0] == 60 and a[-1] < 360, "2 s .. 12 s of a 30 fps camera"
    assert all(abs(ts_off[j] - t) <= 1e6 / 60 + 7_000 for j, t in zip(b, plan["times_us"]))
    short = P.plan_timeline({"camera_a": ts30, "camera_b": ts30[:300]}, "camera_a", 30, 0, 20)
    assert len(short["times_us"]) == 300
    with pytest.raises(P.PlanError, match="need 400"):
        P.plan_timeline({"camera_a": ts30[:300]}, "camera_a", 30, 0, 20, min_frames=400)
    with pytest.raises(P.PlanError, match="not sorted"):
        P.plan_timeline({"camera_a": [3, 2, 1]}, "camera_a", 30, 0, 1)
    # a late camera: anchor at the common start, so the exact multiview frame count still fits
    late = [t + 40_000 for t in ts30]  # 40 ms later (> 16.7 ms at 30 fps)
    mv = P.plan_timeline({"camera_a": ts30, "camera_b": late}, "camera_a", 30, 0, 300 / 30, min_frames=300)
    assert len(mv["times_us"]) == 300 and mv["times_us"][0] == late[0]
    assert mv["cameras"]["camera_b"][0] == 0
    assert P.nearest_indices([0, 10, 20], [-5, 4, 6, 26]) == [0, 0, 1, 2]


def test_budget_matches_stages_and_the_runner_formula():
    """Single view adds the quality gate's minutes at every site, multiview does not."""
    for npre in (1, 2, 5):
        infer, guard = P.budget("sv", npre)
        g = S.transfer_guard({"INPUT": "ncore", "CLIP_ID": CLIP, "PRESET": ",".join(f"p{i}" for i in range(npre))})
        assert (infer, guard) == (g["INFER_MIN"], g["GUARD_MIN"])
        assert guard == 100 + (npre - 1) * 30 + 70 + 20 + P.QG_MIN + P.QG_MIN_PER_VIDEO * npre
    for npre in range(1, 5):
        for chunks in range(1, 5):
            infer, guard = P.budget("mv", npre, chunks=chunks)
            g = S.transfer_guard(
                {"PRESET": ",".join(f"p{i}" for i in range(npre)), "MV_CHUNKS": str(chunks)}, "transfer-mv"
            )
            assert (infer, guard) == (g["INFER_MIN"], g["GUARD_MIN"])
    # copies: the Lambda asset cannot include scripts/, and the shell sites keep their own
    assert (P.NCORE_PREP_MIN, P.MV_PREP_MIN, P.MV_LOAD_MIN, P.MV_MIN_PER_CHUNK, P.QG_MIN, P.QG_MIN_PER_VIDEO) == (
        S.NCORE_PREP_MIN,
        S.MV_PREP_MIN,
        S.MV_LOAD_MIN,
        S.MV_MIN_PER_CHUNK,
        S.QG_MIN,
        S.QG_MIN_PER_VIDEO,
    )
    for path in ("scripts/run_transfer.sh", "bin/run-gpu.sh", "bin/pipeline-run.sh"):
        text = (ROOT / path).read_text()
        for name, value in (("QG_MIN", P.QG_MIN), ("QG_MIN_PER_VIDEO", P.QG_MIN_PER_VIDEO)):
            assert set(re.findall(rf"\b{name}\s*=\s*(\d+)", text)) == {str(value)}, (path, name)
    assert (P.MV_MAX_PRESETS, P.MV_MAX_CHUNKS) == (S.MV_MAX_PRESETS, S.MV_MAX_CHUNKS)
    with pytest.raises(P.PlanError):
        P.budget("mv", 5)
    # clips input: 2 clips x 2 presets = 240 min, plus the gate for 4 videos, no NCore preparation
    g = S.transfer_guard({"CLIPS": "s3://b/clips/a.mp4 s3://b/clips/b.mp4", "PRESET": "a,b"})
    assert g["GUARD_MIN"] == 240 + P.QG_MIN + P.QG_MIN_PER_VIDEO * 4
    # NCORE_OUT=1 adds the write-back per video at every site (the runner's floor keeps its own copy)
    g = S.transfer_guard({"INPUT": "ncore", "NCORE_S3": "s3://b/datasets/x/", "NCORE_OUT": "1", "PRESET": "p0,p1"})
    assert (
        (g["INFER_MIN"], g["GUARD_MIN"])
        == P.budget("sv", 2, ncore_out=True)
        == (P.budget("sv", 2)[0], P.budget("sv", 2)[1] + 2 * P.NCORE_OUT_MIN_PER_VIDEO)
    )
    assert S.NCORE_OUT_MIN_PER_VIDEO == P.NCORE_OUT_MIN_PER_VIDEO
    assert re.findall(r"^NCORE_OUT_MIN_PER_VIDEO=(\d+)$", (ROOT / "scripts/run_transfer.sh").read_text(), re.M) == [
        str(P.NCORE_OUT_MIN_PER_VIDEO)
    ]
    assert (
        S.max_wait_min("transfer")
        == S.transfer_guard(
            {
                "INPUT": "ncore",
                "NCORE_S3": "s3://b/datasets/x/",
                "NCORE_SECONDS": str(S.NCORE_CLIP_SECONDS),
                "NCORE_OUT": "1",
                "PRESET": ",".join(f"p{i}" for i in range(S.TRANSFER_MAX_SAMPLES)),
            }
        )["wait_min"]
    )
    with pytest.raises(P.PlanError, match="single-view"):
        P.budget("mv", 1, ncore_out=True)


def test_a_multiview_run_without_mv_chunks_renders_3_chunks_and_its_guard_counts_them():
    """The stage's default guard stays one preset and one chunk (pai.toml guard_min): a launch without MV_CHUNKS adds
    the minutes of the other two."""
    assert P.MV_DEFAULT_CHUNKS == S.MV_DEFAULT_CHUNKS == 3 and P.mv_seconds(3) == 8.5
    for path in ("scripts/run_transfer.sh", "bin/run-gpu.sh"):
        assert set(re.findall(r"\$\{MV_CHUNKS:-(\d)\}", (ROOT / path).read_text())) == {"3"}, path
    one, default = (S.transfer_guard({"PRESET": "p", **x}, "transfer-mv") for x in ({"MV_CHUNKS": "1"}, {}))
    assert S.default_guard("transfer-mv") == one["ud_guard_min"] == 180
    assert (default["INFER_MIN"], default["GUARD_MIN"], default["ud_guard_min"]) == (120, 230, 240)
    assert P.budget("mv", 1) == (default["INFER_MIN"], default["GUARD_MIN"])
    r = run_python(
        "-I", NCORE_DIR / "ncore_plan.py", "budget", "--mode", "mv", "--presets", "1", capture_output=True, text=True
    )
    assert r.returncode == 0 and r.stdout.split() == ["120", "230"]
    assert P.build_mv_spec(PRESET, "n", _views(["rear"]))["num_chunks"] == 3
    # the WSM controls of a cosmos3-wsm run hold the 3 chunks
    assert round(S.mv_seconds(S.MV_DEFAULT_CHUNKS) * 30) <= S.WSM_FRAMES


def test_a_longer_single_view_input_adds_its_chunks_to_the_guard():
    """Per sample, the Transfer 2.5 chunks past the default length (shell: tests/test_orchestration_backends.py)."""
    assert (P.SV_SECONDS, P.SV_FPS, P.SV_CHUNK, P.SV_MIN_PER_CHUNK) == (
        S.TRANSFER_SECONDS,
        S.TRANSFER_FPS,
        S.TRANSFER_CHUNK,
        S.TRANSFER_MIN_PER_CHUNK,
    )
    assert [P.length_min(s) for s in (4, 10, 11, 12, 17, 18, 20)] == [0, 0, 0, 10, 10, 20, 20]
    assert P.length_min() == 0
    for s in range(1, 21):
        assert P.length_min(s) == S.transfer_length_min(s)
        g = S.transfer_guard({"INPUT": "ncore", "CLIP_ID": CLIP, "NCORE_SECONDS": str(s), "PRESET": "p0,p1"})
        assert P.budget("sv", 2, seconds=s) == (g["INFER_MIN"], g["GUARD_MIN"])
        assert g["GUARD_MIN"] == S.transfer_guard({"INPUT": "ncore", "CLIP_ID": CLIP, "PRESET": "p0,p1"})[
            "GUARD_MIN"
        ] + 2 * P.length_min(s)
    with pytest.raises(P.PlanError):
        P.length_min(21)


def test_budget_cli():
    args = ["budget", "--mode", "mv", "--presets", "2", "--chunks", "2"]
    r = run_python("-I", NCORE_DIR / "ncore_plan.py", *args, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.split() == ["150", "260"]
    for args, out in (
        (["budget", "--mode", "sv", "--presets", "1", "--seconds", "20"], ["120", "227"]),
        (["budget", "--mode", "sv", "--presets", "1", "--seconds", ""], ["100", "207"]),
        (["length-min", "--seconds", "20"], ["20"]),
        (["length-min", "--seconds", ""], ["0"]),
    ):
        r = run_python("-I", NCORE_DIR / "ncore_plan.py", *args, capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.split() == out, (args, r.stderr)


def test_clip_id():
    assert P.clip_id(CLIP) == CLIP
    assert P.clip_id(CLIP, camera="camera_front_wide_120fov") == f"{CLIP}_front_wide"
    assert P.clip_id(ncore_s3="s3://b/datasets/own/scene 1/") == "own_scene_1"
    for bad in ({}, {"clip": CLIP, "ncore_s3": "s3://b/datasets/x/"}, {"clip": "not-a-uuid"}):
        with pytest.raises(P.PlanError):
            P.clip_id(**bad)


@pytest.mark.parametrize(
    "camera,ok",
    [
        ("camera_front_wide_120fov", True),  # PhysicalAI-AV
        ("ring_front_center", True),  # Argoverse 2
        ("stereo_front_left", True),
        ("../x", False),
        ("-x", False),
        ("a b", False),
        ("ring/x", False),
        ("x;id", False),
    ],
)
def test_ncore_camera_takes_an_argoverse_2_camera_but_no_path_option_or_blank(camera, ok):
    """The launch, the runner and the output name take the same camera IDs."""
    for stage, given in (("transfer", {"INPUT": "ncore"}), ("cosmos3-transfer", {"INPUT": "ncore"}), ("cosmos3", {})):
        params = {**given, "NCORE_S3": "s3://b/datasets/x/", "NCORE_CAMERA": camera}
        if ok:
            assert S.validate_params(stage, params)["NCORE_CAMERA"] == camera
        else:
            with pytest.raises(S.InvalidInput, match="NCORE_CAMERA"):
                S.validate_params(stage, params)
    for name in ("run_transfer.sh", "run_cosmos3.sh"):
        lines = [x for x in (ROOT / "scripts" / name).read_text().splitlines() if '[[ "$NCORE_CAMERA" =~' in x]
        assert lines, name
        for line in lines:
            r = run_bash(
                'fail() { echo "FAIL: $1"; exit 1; }\nin_fail() { fail "$1"; }\n' + line + "\necho CAMERA_OK\n",
                env={"PATH": os.environ["PATH"], "NCORE_CAMERA": camera},
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert ("CAMERA_OK" in r.stdout) is ok, (name, r.stdout + r.stderr)
    if ok:  # PhysicalAI-AV's camera keeps its short name
        short = {"camera_front_wide_120fov": "front_wide"}.get(camera, camera)
        assert P.clip_id(ncore_s3="s3://b/datasets/own/", camera=camera) == f"own_{short}"
    else:
        with pytest.raises(P.PlanError):
            P.clip_id(ncore_s3="s3://b/datasets/own/", camera=camera)


# ---------------------------------------------------------------------------------------------------------
# specs: single-view lidar control, the native multiview spec
# ---------------------------------------------------------------------------------------------------------
# cosmos_transfer2/config.py + multiview_config.py at TRANSFER_REF (scripts/run_transfer.sh; pydantic extra="forbid")
MV_SPEC_FIELDS = {
    "name",
    "prompt_path",
    "prompt",
    "negative_prompt",
    "seed",
    "guidance",
    "num_conditional_frames",
    "control_weight",
    "fps",
    "num_steps",
    "enable_autoregressive",
    "num_chunks",
    "chunk_overlap",
    "save_combined_views",
    *P.VIEWS,
}
MV_VIEW_FIELDS = {"input_path", "control_path", "num_conditional_frames_per_view"}
DEPTH_FIELDS = {"control_weight", "control_path", "mask_path", "mask_prompt"}
PRESET = {
    "name": "real2real_rain",
    "description": "x",
    "prompt": "Rain.",
    "guidance": 3,
    "num_steps": 35,
    "resolution": "720",
    "edge": {"control_weight": 0.8},
}


def _views(names):
    return {v: (f"/in/{P.VIEWS[v]}.mp4", f"/ctl/{P.VIEWS[v]}.mp4") for v in names}


def test_multiview_spec_single_chunk():
    spec = P.build_mv_spec(PRESET, "clip_real2real_rain", _views(P.VIEWS), chunks=1, seed=7)
    assert set(spec) <= MV_SPEC_FIELDS, set(spec) - MV_SPEC_FIELDS
    assert spec["fps"] == 10 and spec["num_conditional_frames"] == 1 and spec["save_combined_views"] is False
    assert spec["control_weight"] == 0.8 and spec["seed"] == 7 and spec["prompt"] == "Rain."
    assert "enable_autoregressive" not in spec and "resolution" not in spec and "edge" not in spec
    assert [k for k in spec if k in P.VIEWS] == list(P.VIEWS), "upstream view order"
    for v in P.VIEWS:
        assert spec[v] == {"input_path": f"/in/{P.VIEWS[v]}.mp4", "control_path": f"/ctl/{P.VIEWS[v]}.mp4"}
    assert not [k for k in json.dumps(spec).lower().split('"') if "guardrail" in k], "guardrails are a CLI setting"


def test_multiview_spec_autoregressive_and_overrides():
    spec = P.build_mv_spec(
        PRESET,
        "n",
        _views(["front_wide", "rear"]),
        chunks=3,
        prompt_text=" Fog. ",
        guidance=5,
        num_steps=20,
        control_weight=0.5,
    )
    assert spec["enable_autoregressive"] is True and spec["num_chunks"] == 3 and spec["chunk_overlap"] == 1
    assert "num_conditional_frames" not in spec
    assert all(
        set(spec[v]) <= MV_VIEW_FIELDS and spec[v]["num_conditional_frames_per_view"] == 1
        for v in ("front_wide", "rear")
    )
    assert "cross_left" not in spec
    assert (spec["prompt"], spec["guidance"], spec["num_steps"], spec["control_weight"]) == ("Fog.", 5, 20, 0.5)
    for bad in ({"guidance": 8}, {"control_weight": 1.5}, {"chunks": 5}, {"prompt_text": " "}):
        with pytest.raises(P.PlanError):
            P.build_mv_spec(PRESET, "n", _views(["rear"]), **bad)
    with pytest.raises(P.PlanError, match="unknown view"):
        P.build_mv_spec(PRESET, "n", {"front": ("a", "b")})


def test_mv_spec_cli_finds_lidar_and_world_scenario_controls(tmp_path):
    inp, ctl, ws = tmp_path / "in", tmp_path / "ctl", tmp_path / "ws" / "uuid"
    for d in (inp, ctl, ws):
        d.mkdir(parents=True)
    for cam in P.VIEWS.values():
        (inp / f"{cam}.mp4").write_bytes(b"x")
        (ctl / f"{cam}.mp4").write_bytes(b"x")
        # upstream generate_control_videos.py names: <uuid>.<camera>.mp4, front tele as camera_front_tele_sat_30fov
        name = "camera_front_tele_sat_30fov" if cam == "camera_front_tele_30fov" else cam
        (ws / f"uuid.{name}.mp4").write_bytes(b"x")
    preset = tmp_path / "real2real_rain.json"
    preset.write_text(json.dumps(PRESET))

    def mv_spec(name, controls, views, out, *mode):
        args = ["--preset", preset, "--name", name, "--inputs", inp, "--controls", controls, "--views", views]
        return run_python(
            "-I", NCORE_DIR / "ncore_plan.py", "mv-spec", *args, "--out", out, *mode, capture_output=True, text=True
        )

    for mode, controls in (("lidar", ctl), ("s3", tmp_path / "ws")):
        out = tmp_path / f"{mode}.json"
        r = mv_spec("n_real2real_rain", controls, "", out, "--control-mode", mode)
        assert r.returncode == 0, r.stderr
        spec = json.loads(out.read_text())
        assert spec["front_tele"]["control_path"].endswith(
            "camera_front_tele_30fov.mp4" if mode == "lidar" else "uuid.camera_front_tele_sat_30fov.mp4"
        )
    (inp / "camera_rear_tele_30fov.mp4").unlink()
    r = mv_spec("n", ctl, "rear", tmp_path / "x.json")
    assert r.returncode == 1 and "rear" in r.stderr


def test_single_view_lidar_control():
    """The LiDAR depth goes through transfer_spec.py add_controls, which scenario previews share."""
    ts = load_module("transfer_spec_lidar", ROOT / "scripts/transfer_spec.py")
    spec = {"name": "n", "video_path": "v.mp4", "prompt": "p", "edge": {"control_weight": 0.7}}
    only = ts.add_controls(spec, {"depth": "/in/l.mp4"}, "only")
    assert "edge" not in only and only["depth"] == {"control_weight": 0.7, "control_path": "/in/l.mp4"}
    both = ts.add_controls({**spec, "depth": {"control_weight": 0.4}}, {"depth": "/in/l.mp4"}, "both")
    assert both["edge"] == {"control_weight": 0.7} and both["depth"]["control_weight"] == 0.4
    assert set(both["depth"]) <= DEPTH_FIELDS
    with pytest.raises(ts.PresetError):
        ts.add_controls(spec, {"depth": "/in/l.mp4"}, "preset")
    assert spec == {"name": "n", "video_path": "v.mp4", "prompt": "p", "edge": {"control_weight": 0.7}}, "not mutated"


@pytest.mark.parametrize(
    "presets, control, checkpoints, computed",
    [
        ([{"edge": {}}], [], "edge", ""),
        ([{"edge": {}}], ["--control", "depth=/in/l.mp4", "--control-mode", "only"], "depth", ""),
        ([{"edge": {}}], ["--control", "depth=/in/l.mp4"], "edge vis depth seg", ""),
        ([{"edge": {}}, {"depth": {}}], [], "edge depth", "depth"),
        ([{"edge": {}, "seg": {"control_prompt": "car, road"}}], [], "edge vis depth seg", "seg"),
        (
            [{"edge": {}, "depth": {}, "seg": {}}],
            ["--control", "depth=/in/d.mp4", "--control", "seg=/in/s.mp4", "--control-mode", "both"],
            "edge vis depth seg",
            "",
        ),
    ],
    ids=["edge", "lidar-only", "lidar-both", "two-presets", "seg-computed", "scenario-both"],
)
def test_controls_name_the_checkpoints_that_upstream_loads_and_the_controls_that_it_computes(
    tmp_path, presets, control, checkpoints, computed
):
    """Upstream inference.py loads one control's checkpoint, or all four for more than one, and computes a depth or seg
    control that has no video."""
    for i, controls in enumerate(presets):
        doc = {"prompt": "p", **{k: {"control_weight": 0.5, **v} for k, v in controls.items()}}
        (tmp_path / f"p{i}.json").write_text(json.dumps(doc))
    names = ",".join(f"p{i}" for i in range(len(presets)))
    script = ROOT / "scripts/transfer_spec.py"
    r = run_python("-I", script, "controls", "--presets", tmp_path, names, *control, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [f"checkpoints {checkpoints}", f"computed {computed}".strip()]


# Upstream's guardrail lines in <-o dir>/debug.log for one sample at TRANSFER_REF (loguru DEBUG)
GUARDRAIL_RAN = [
    "Running guardrail: BLOCKLIST",
    "Running guardrail: QWEN3GUARD",
    "Passed guardrail on prompt",
    "Running guardrail: VIDEOCONTENTSAFETYFILTER",
    "Running guardrail: RETINAFACEFILTER",
    "Passed guardrail on generated video",
]


def _upstream_log(path, name, messages):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"[10-29 12:00:00|INFO|cosmos_transfer2/inference.py:167:generate] [1/1] Processing sample {name}\n"
        + "".join(
            f"[10-29 12:00:01|DEBUG|cosmos_transfer2/_src/imaginaire/auxiliary/guardrail/common/"
            f"core.py:62:run_safety_check] {m}\n"
            for m in messages
        )
    )


def _spec_cli(*args):
    r = run_python("-I", ROOT / "scripts/transfer_spec.py", *args, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


SUMMARY = ("summary", "--run-id", "r", "--s3", "s3://b/runs/transfer/r")


def _summary(tmp_path, out, *args):
    man = tmp_path / "m.tsv"
    man.write_text(f"hf://datasets/x/clips/{CLIP}/\tcid\tp\n")
    stdout = _spec_cli(*SUMMARY, "--manifest", man, "--outputs", out, "--out", tmp_path / "s.json", *args)
    return stdout.split(), json.loads((tmp_path / "s.json").read_text())


@pytest.mark.parametrize(
    "messages,video,stdout,state",
    [
        (GUARDRAIL_RAN, True, ["1", "1", "on"], "passed"),
        (None, True, ["0", "1", "not_verified"], "not_verified"),  # no debug.log
        # a GUARDRAIL_FAILED_CHECK line (a Qwen3Guard error) fails the check
        (
            GUARDRAIL_RAN + ["Unexpected error occurred when running Qwen3Guard guardrail: boom"],
            True,
            ["0", "1", "not_verified"],
            "not_verified",
        ),
        # a GUARDRAIL_FAILED_CHECK line (an empty word list), even with every guardrail line after it
        (["Loaded 0 words/phrases from blocklist"] + GUARDRAIL_RAN, True, ["0", "1", "not_verified"], "not_verified"),
        (
            GUARDRAIL_RAN[:4] + ["GUARDRAIL BLOCKED: VIDEOCONTENTSAFETYFILTER: unsafe frames detected"],
            False,
            ["0", "1", "on"],
            "blocked",
        ),
    ],
)
def test_summary_needs_evidence_that_the_guardrail_ran(tmp_path, messages, video, stdout, state):
    """A GUARDRAIL_FAILED_CHECK line or a missing debug.log is no evidence: the run fails."""
    out = tmp_path / "outputs"
    (out / "p").mkdir(parents=True)
    if video:
        (out / "p/cid_p.mp4").write_bytes(b"x")
    if messages is not None:
        _upstream_log(out / "p/debug.log", "cid_p", messages)
    ok, doc = _summary(tmp_path, out)
    s = doc["samples"][0]
    assert ok == stdout and s["guardrail"] == state and doc["guardrails"]["effective"] == stdout[2]
    assert ("debug.log" in s.get("error", "")) == (state != "passed")
    assert doc["guardrails"]["evidence"] == (["s3://b/runs/transfer/r/outputs/p/debug.log"] if messages else [])


def test_a_blocked_sample_names_the_check_what_it_stopped_and_the_masked_prompt(tmp_path):
    """Upstream logs each matched character as a red *."""
    out = tmp_path / "outputs"
    star = "\x1b[31m*\x1b[0m"
    _upstream_log(
        out / "p/debug.log",
        "cid_p",
        GUARDRAIL_RAN[:1]
        + [
            "GUARDRAIL BLOCKED: BLOCKLIST: Prompt blocked by censorship: Censored Prompt: Photorealistic video from a "
            f"camera of a car driving on a road: {'x' * 40} the ego, {star * 4}/s slower."
        ],
    )
    ok, doc = _summary(tmp_path, out)
    s = doc["samples"][0]
    assert ok == ["0", "1", "on"] and s["guardrail"] == "blocked"
    masked = f"Photorealistic video from a camera of a car driving on a road: {'x' * 40} the ego, ****/s slower."
    assert s["guardrail_block"] == {"check": "BLOCKLIST", "on": "prompt", "masked": masked}
    # the masked words in context, whole words only
    assert s["error"] == (
        'blocked by the Cosmos guardrail: BLOCKLIST stopped the prompt; change the masked words "…the ego, ****/s '
        'slower." (the same prompt is blocked again) (see outputs/p/debug.log)'
    )
    # the run's cause, cut at 200 characters (stacks/sfn_runner/handler.py), still holds the masked words
    line = _spec_cli("blocked", "--summary", tmp_path / "s.json").strip()
    assert line.startswith("the Cosmos guardrail blocked 1 of 1 sample(s): BLOCKLIST stopped the prompt; change the")
    assert "****/s slower." in f"FAIL: {line}"[:200]
    (out / "p/cid_p.mp4").write_bytes(b"x")
    _upstream_log(out / "p/debug.log", "cid_p", GUARDRAIL_RAN)
    _summary(tmp_path, out)
    assert _spec_cli("blocked", "--summary", tmp_path / "s.json") == ""
    # the runner's last FAIL (the run's cause) is the block
    sh = (ROOT / "scripts/run_transfer.sh").read_text()
    assert sh.index('phase "FAIL: $BLOCKED_WHY"') > sh.index('phase "FAIL: the inference failed')


def test_summary_checks_every_view(tmp_path):
    """MULTIVIEW=1: a sample needs every <id>_<preset>_<view>.mp4 and the grid."""
    out = tmp_path / "outputs"
    (out / "p").mkdir(parents=True)
    names = P.mv_outputs("cid_p", ["front_wide", "rear"])
    assert names == ["cid_p_front_wide.mp4", "cid_p_rear.mp4", "cid_p_grid.mp4"]
    for n in names[:2]:
        (out / "p" / n).write_bytes(b"x")
    _upstream_log(out / "mv/debug.log", "cid_p", GUARDRAIL_RAN)  # one torchrun for every preset: -o outputs/mv
    ok, doc = _summary(tmp_path, out, "--views", "front_wide,rear")
    assert ok == ["0", "1", "on"] and "cid_p_grid.mp4" in doc["samples"][0]["error"]
    (out / "p" / names[2]).write_bytes(b"x")
    ok, doc = _summary(tmp_path, out, "--views", "front_wide,rear")
    s = doc["samples"][0]
    assert ok == ["1", "1", "on"] and s["output"] == "s3://b/runs/transfer/r/outputs/p/cid_p_grid.mp4"
    assert s["views"]["rear"] == "s3://b/runs/transfer/r/outputs/p/cid_p_rear.mp4"
    assert doc["guardrails"]["effective"] == "on" and s["guardrail"] == "passed"
    assert doc["multiview"]["views"] == ["front_wide", "rear"]


# ---------------------------------------------------------------------------------------------------------
# Spot resume: a sample is one item, judged on the log of the attempt that made it (docs/design/spot-resume.md D6)
# ---------------------------------------------------------------------------------------------------------
BLOCKED = GUARDRAIL_RAN[:4] + ["GUARDRAIL BLOCKED: VIDEOCONTENTSAFETYFILTER: unsafe frames detected"]
FAILED_CHECK = "Unexpected error occurred when running Qwen3Guard guardrail: boom"


def _log(path, *samples):
    """An upstream debug.log with one segment per (sample name, guardrail lines), in processing order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            f"[{i}/{len(samples)}] Processing sample {name}\n" + "".join(f"{m}\n" for m in lines)
            for i, (name, lines) in enumerate(samples, 1)
        )
    )


def _done(man, out, *args):
    return [json.loads(x)["item"] for x in _spec_cli("done", "--manifest", man, "--outputs", out, *args).splitlines()]


def test_a_sample_is_done_only_with_its_evidence_and_once_its_video_is_written(tmp_path):
    """Evidence: every guardrail line in the sample's own segment. Until the next sample starts or the inference exits,
    the video may still be in writing. A GUARDRAIL_FAILED_CHECK line redoes every sample."""
    out, man, fin = tmp_path / "outputs", tmp_path / "m.tsv", tmp_path / "finished.txt"
    man.write_text("".join(f"s3://b/clips/{c}.mp4\t{c}\tp\n" for c in "abcd"))
    for c in "abcd":
        (out / "p").mkdir(parents=True, exist_ok=True)
        (out / f"p/{c}_p.mp4").write_bytes(b"x")
    _log(
        out / "p/debug.log",
        ("a_p", GUARDRAIL_RAN),
        ("b_p", BLOCKED),
        ("c_p", GUARDRAIL_RAN[:3]),
        ("d_p", GUARDRAIL_RAN),
    )
    assert _done(man, out) == ["p/a_p"]  # d_p is the sample in progress
    fin.write_text("p\n")
    assert _done(man, out, "--finished", fin) == ["p/a_p", "p/d_p"]
    first = json.loads(_spec_cli("done", "--manifest", man, "--outputs", out).splitlines()[0])
    assert first == {"item": "p/a_p", "files": ["p/a_p.mp4"], "evidence": ["p/debug.log"]}
    (out / "p/debug.log").write_text((out / "p/debug.log").read_text() + FAILED_CHECK + "\n")
    assert _done(man, out, "--finished", fin) == []
    # multiview: under outputs/mv/ while the one torchrun runs
    mv = tmp_path / "mv-outputs"
    for n in P.mv_outputs("a_p", ["front_wide", "rear"])[:2]:
        (mv / "mv").mkdir(parents=True, exist_ok=True)
        (mv / "mv" / n).write_bytes(b"x")
    _log(mv / "mv/debug.log", ("a_p", GUARDRAIL_RAN))
    man.write_text("hf://datasets/x/clips/c/\ta\tp\n")
    assert _done(man, mv, "--views", "front_wide,rear", "--finished", fin) == []  # no grid yet
    (mv / "mv/a_p_grid.mp4").write_bytes(b"x")
    assert _done(man, mv, "--views", "front_wide,rear", "--finished", fin) == ["p/a_p"]


def test_restored_samples_count_only_with_the_evidence_of_their_attempt(tmp_path):
    """Evidence: its guardrails passed and no GUARDRAIL_FAILED_CHECK line. Else its video goes, to be redone. The
    summary lists that log as evidence."""
    out, man = tmp_path / "outputs", tmp_path / "m.tsv"
    man.write_text("s3://b/clips/a.mp4\ta\tp\ns3://b/clips/b.mp4\tb\tq\n")
    for rel in ("p/a_p.mp4", "q/b_q.mp4"):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(b"x")
    _log(out / "p/debug-a1.log", ("a_p", GUARDRAIL_RAN))
    _log(out / "q/debug-a1.log", ("b_q", GUARDRAIL_RAN + [FAILED_CHECK]))
    restored = tmp_path / "restored.json"
    restored.write_text(
        json.dumps(
            {
                "markers": [
                    {"item": "p/a_p", "files": [["p/a_p.mp4", 1]], "evidence": ["p/debug-a1.log"]},
                    {"item": "q/b_q", "files": [["q/b_q.mp4", 1]], "evidence": ["q/debug-a1.log"]},
                ]
            }
        )
    )
    tsv = tmp_path / "resumed.tsv"
    assert _spec_cli("resumed", "--restored", restored, "--manifest", man, "--outputs", out, "--out", tsv) == "1\n"
    assert tsv.read_text() == "p/a_p\tp/debug-a1.log\n"
    assert not (out / "q/b_q.mp4").exists() and not (out / "q/debug-a1.log").exists()
    # b_q redone: judged on this attempt's debug.log
    (out / "q/b_q.mp4").write_bytes(b"x")
    _log(out / "q/debug.log", ("b_q", GUARDRAIL_RAN))
    summary = tmp_path / "s.json"
    stdout = _spec_cli(*SUMMARY, "--manifest", man, "--outputs", out, "--out", summary, "--resumed", tsv)
    assert stdout.split() == ["2", "2", "on"]
    doc = json.loads(summary.read_text())
    assert [s.get("resumed", False) for s in doc["samples"]] == [True, False] and doc["resumed"] == 1
    assert doc["guardrails"]["evidence"] == [
        "s3://b/runs/transfer/r/outputs/p/debug-a1.log",
        "s3://b/runs/transfer/r/outputs/q/debug.log",
    ]


# ---------------------------------------------------------------------------------------------------------
# ncore_to_mp4.py / ncore_lidar_render.py with a fake NCore SDK and a fake ffmpeg
# ---------------------------------------------------------------------------------------------------------
FAKE_FFMPEG = """import sys
args = sys.argv[1:]
size = args[args.index("-s") + 1]
w, h = map(int, size.split("x"))
data = sys.stdin.buffer.read()
assert len(data) % (w * h * 3) == 0, "whole RGB24 frames"
open(args[-1], "w").write(f"{len(data) // (w * h * 3)} {size} {args[args.index('-r') + 1]}\\n")
"""


class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


def _fake_ncore(monkeypatch, n_frames=300, fps=30):
    """The NCore (V4) surface of the two scripts: an identity pose and a pinhole projection at the native 1920x1080."""

    class TP:
        START, END = "start", "end"

    class Cam:
        frames_count = n_frames
        model_parameters = types.SimpleNamespace(resolution=(1920, 1080))

        def __init__(self, delay):
            self.delay = delay

        def get_frame_timestamp_us(self, i, tp):
            return 1_000_000 + int(i * 1e6 / fps) + self.delay + (0 if tp == "end" else -1000)

        def get_frame_image_array(self, i):
            return np.full((1080, 1920, 3), i % 256, dtype=np.uint8)

        def get_frames_T_sensor_target(self, target, i, tp):
            return np.eye(4)

    class Lidar:
        frames_count = n_frames // 3

        def get_closest_frame_index(self, ts, relative_frame_time=0.5):
            return min(self.frames_count - 1, int((ts - 1_000_000) / 1e5))

        def get_frame_point_cloud(self, i, **kw):
            # a wall 10 m ahead, points spread across the view
            xs, ys = np.meshgrid(np.linspace(-8, 8, 40), np.linspace(-4, 4, 20))
            return types.SimpleNamespace(xyz_m_end=np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 10.0)], 1))

        def get_frames_T_sensor_target(self, target, i, tp):
            return np.eye(4)

    class Loader:
        camera_ids = ["camera_front_wide_120fov", "camera_rear_tele_30fov"]
        lidar_ids = ["lidar_top_360fov"]

        def __init__(self, reader):
            self.cams = {"camera_front_wide_120fov": Cam(0), "camera_rear_tele_30fov": Cam(9000)}

        def get_camera_sensor(self, c):
            return self.cams[c]

        def get_lidar_sensor(self, lid):
            return Lidar()

    class CameraModel:
        @staticmethod
        def from_parameters(p, device="cpu"):
            return CameraModel()

        def world_points_to_image_points_shutter_pose(self, pts, t0, t1, **kw):
            uv = np.stack([960 + 900 * pts[:, 0] / pts[:, 2], 540 + 900 * pts[:, 1] / pts[:, 2]], 1)
            ok = np.where((uv[:, 0] >= 0) & (uv[:, 0] < 1920) & (uv[:, 1] >= 0) & (uv[:, 1] < 1080))[0]
            return types.SimpleNamespace(
                image_points=_Arr(uv[ok]),
                valid_indices=_Arr(ok),
                T_world_sensors=_Arr(np.repeat(np.eye(4)[None], len(ok), 0)),
            )

    def transform_point_cloud(pc, T):
        T = np.asarray(T)
        if T.ndim == 3:  # per-point poses, (N, 1, 3) points
            return np.einsum("nij,nkj->nki", T[:, :3, :3], pc) + T[:, None, :3, 3]
        return pc @ T[:3, :3].T + T[:3, 3]

    mods = {
        "ncore": types.ModuleType("ncore"),
        "ncore.impl": types.ModuleType("ncore.impl"),
        "ncore.impl.data": types.SimpleNamespace(types=types.SimpleNamespace(FrameTimepoint=TP)),
        "ncore.impl.data.v4": types.ModuleType("ncore.impl.data.v4"),
        "ncore.impl.data.v4.compat": types.SimpleNamespace(SequenceLoaderV4=Loader),
        "ncore.impl.data.v4.components": types.SimpleNamespace(SequenceComponentGroupsReader=lambda files: files),
        "ncore.impl.common": types.ModuleType("ncore.impl.common"),
        "ncore.impl.common.transformations": types.SimpleNamespace(
            se3_inverse=lambda T: np.linalg.inv(T), transform_point_cloud=transform_point_cloud
        ),
        "ncore.impl.sensors": types.ModuleType("ncore.impl.sensors"),
        "ncore.impl.sensors.camera": types.SimpleNamespace(CameraModel=CameraModel),
    }
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)


@pytest.fixture
def fake_tools(tmp_path, monkeypatch):
    b = tmp_path / "fakebin"
    b.mkdir()
    write_exe(b, "ffmpeg", FAKE_FFMPEG, shebang="#!/usr/bin/env python3\n")
    monkeypatch.setenv("PATH", f"{b}{os.pathsep}{os.environ['PATH']}")
    _fake_ncore(monkeypatch)
    clip = tmp_path / "clip"
    clip.mkdir()
    (clip / "pai_x.ncore4.zarr.itar").write_bytes(b"")
    return clip


def test_ncore_to_mp4_writes_synchronised_views(fake_tools, tmp_path):
    m = importlib.import_module("ncore_to_mp4")
    out = tmp_path / "out"
    args = ["--ncore-dir", str(fake_tools), "--out-dir", str(out), "--timeline", str(out / "t.json")]
    cameras = "camera_front_wide_120fov,camera_rear_tele_30fov"
    assert m.main([*args, "--cameras", cameras, "--fps", "30", "--seconds", "2.9", "--min-frames", "87"]) == 0
    tl = json.loads((out / "t.json").read_text())
    assert len(tl["times_us"]) == 87 and tl["width"] == 1280 and tl["height"] == 720
    assert tl["cameras"]["camera_front_wide_120fov"][:3] == [0, 1, 2]
    for cam in ("camera_front_wide_120fov", "camera_rear_tele_30fov"):
        assert (out / f"{cam}.mp4").read_text().split() == ["87", "1920x1080", "30"]
    cmd = m.ffmpeg_args(1920, 1080, 16, 1280, 720, out / "x.mp4")
    assert "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2" in cmd
    with pytest.raises(ValueError, match="not in the clip"):
        m.camera_timestamps(m.load_ncore_clip(fake_tools), "camera_front_tele_30fov")


def test_lidar_render_follows_the_timeline(fake_tools, tmp_path):
    m = importlib.import_module("ncore_to_mp4")
    out = tmp_path / "out"
    args = ["--ncore-dir", str(fake_tools), "--timeline", str(out / "t.json")]
    m.main([*args, "--cameras", "camera_front_wide_120fov", "--out-dir", str(out), "--fps", "16", "--seconds", "1"])
    lr = importlib.import_module("ncore_lidar_render")
    assert (
        lr.main([*args, "--camera", "camera_front_wide_120fov", "--out", str(out / "lidar.mp4"), "--accum", "1"]) == 0
    )
    assert (out / "lidar.mp4").read_text().split() == ["16", "1280x720", "16"], "same frames, size and fps as the input"
    stats: list[int] = []
    frames = list(
        lr.render(
            fake_tools,
            json.loads((out / "t.json").read_text()),
            "camera_front_wide_120fov",
            "lidar_top_360fov",
            accum=0,
            kernel=4,
            sigma=1.0,
            max_depth=75.0,
            encoding="inverse",
            stats=stats,
        )
    )
    assert len(frames) == 16 and frames[0].shape == (720, 1280, 3) and min(stats) > 0
    # the wall projects to u 160..1120, v 120..600 at 1280x720: lit there, black (no lidar) elsewhere
    assert (
        (frames[0][120:600, 160:1120, 0] > 0).mean() > 0.02
        and frames[0][:100].max() == 0
        and frames[0][:, 1150:].max() == 0
    )


def test_lidar_render_takes_an_own_recordings_lidar_and_pads_a_4_3_camera(fake_tools, tmp_path, monkeypatch, capsys):
    """An own recording's one LiDAR is lidar_front (no lidar_top_360fov). The encode pads the 4:3 render to
    1280x720, as it pads the input video."""
    m = importlib.import_module("ncore_to_mp4")
    out = tmp_path / "out"
    args = ["--ncore-dir", str(fake_tools), "--timeline", str(out / "t.json")]
    m.main([*args, "--cameras", "camera_front_wide_120fov", "--out-dir", str(out), "--fps", "16", "--seconds", "1"])
    loader_cls = sys.modules["ncore.impl.data.v4.compat"].SequenceLoaderV4
    monkeypatch.setattr(loader_cls, "lidar_ids", ["lidar_front"])
    cam_cls = type(loader_cls(None).get_camera_sensor("camera_front_wide_120fov"))
    monkeypatch.setattr(cam_cls, "model_parameters", types.SimpleNamespace(resolution=(1440, 1080)))
    lr = importlib.import_module("ncore_lidar_render")
    assert lr.main([*args, "--camera", "camera_front_wide_120fov", "--out", str(out / "lidar.mp4")]) == 0
    assert (out / "lidar.mp4").read_text().split() == ["16", "960x720", "16"], "fitted; the ffmpeg pad makes 1280x720"
    capsys.readouterr()
    assert lr.main(["--ncore-dir", str(fake_tools), "--pick-lidar"]) == 0
    assert capsys.readouterr().out == "lidar_front\n", "stdout holds only the name: the runner records it in run.json"
    assert lr.fit_size(640, 480, 1280, 720) == (960, 720) and lr.fit_size(1920, 1080, 1280, 720) == (1280, 720)
    assert lr.main(["--ncore-dir", str(fake_tools), "--pick-lidar", "--lidar", "lidar_front"]) == 0
    assert capsys.readouterr().out == "lidar_front\n", "NCORE_LIDAR reaches the render as --lidar"
    assert lr.pick_lidar is P.pick_lidar, "the render and the plan check (bin/lib/ncore_lidars.py) take one rule"
    assert lr.pick_lidar(["lidar_front"]) == "lidar_front"
    assert lr.pick_lidar(["up_lidar", "down_lidar"], "down_lidar") == "down_lidar"
    for ids, req, msg in (
        # no fixed default: several LiDARs need NCORE_LIDAR, also when one of them is lidar_top_360fov
        (["lidar_rear", "lidar_top_360fov"], None, "name one"),
        ([], None, "no LiDAR"),
        (["lidar_front"], "lidar_top_360fov", "not in the sequence"),
    ):
        with pytest.raises(ValueError, match=msg):
            lr.pick_lidar(ids, req)


def test_splat_and_depth_encodings():
    lr = importlib.import_module("ncore_lidar_render")
    pos = np.array([[10.2, 5.7], [30.0, 20.0]])
    d = lr.gaussian_bilinear_splat(pos, np.array([5.0, 50.0]), 32, 48)
    assert (
        d.shape == (32, 48) and d[5, 10] == pytest.approx(5.0, rel=1e-3) and d[20, 30] == pytest.approx(50.0, rel=1e-3)
    )
    assert d[0, 47] == 0 and not lr.gaussian_bilinear_splat(np.zeros((0, 2)), np.zeros(0), 4, 4).any()
    # points in in_view's kernel margin outside the frame: nothing piles up on the border pixels
    for x, y in ((-3.9, 10), (-2.6, 10), (51.9, 10), (50.6, 10), (20, -3.9), (20, 35.9)):
        assert not lr.gaussian_bilinear_splat(np.array([[x, y]]), np.array([10.0]), 32, 48).any(), (x, y)
    depth = np.array([[0.0, 0.5, 2.0, 10.0, 75.0, 200.0]])
    inv = lr.depth_to_greyscale(depth, 75.0, "inverse")[..., 0][0]
    # near is bright: <= 1 m saturates, 1/d scaled between 1/75 m and 1/1 m, beyond 75 m stays at the floor (1)
    assert inv[0] == 0 and inv[1] == 255 and inv[2] == 125 and 125 > inv[3] > inv[4] >= 1 and inv[5] == inv[4]
    lin = lr.depth_to_greyscale(depth, 75.0, "linear")[..., 0][0]
    assert list(lin) == [0, 1, 6, 34, 255, 255], "linear: depth / 75 m, far is bright"
    with pytest.raises(ValueError):
        lr.depth_to_greyscale(depth, 75.0, "log")
    assert list(lr.in_view(np.array([[-5, 0], [-3, 0], [11, 11], [12, 0]]), 8, 8, 4)) == [False, True, True, False]


# ---------------------------------------------------------------------------------------------------------
# Step Functions: validate, user data, poll
# ---------------------------------------------------------------------------------------------------------
def test_transfer_params_ncore():
    p = S.validate_params(
        "transfer",
        {"INPUT": "ncore", "CLIP_ID": CLIP, "PRESET": "real2real_rain, real2real_rain", "NCORE_CONTROL": "both"},
    )
    assert p == {"INPUT": "ncore", "CLIP_ID": CLIP, "PRESET": "real2real_rain", "NCORE_CONTROL": "both"}
    for bad, msg in (
        ({"INPUT": "ncore"}, "exactly one"),
        ({"INPUT": "ncore", "CLIP_ID": CLIP, "NCORE_S3": "s3://b/datasets/x/"}, "exactly one"),
        ({"INPUT": "ncore", "CLIP_ID": CLIP, "CLIPS": "s3://b/clips/a.mp4"}, "not CLIPS"),
        ({"CLIP_ID": CLIP}, "need INPUT=ncore"),
        ({"CLIPS": "s3://b/clips/a.mp4", "NCORE_CONTROL": "lidar"}, "need INPUT=ncore"),
        ({}, "CLIPS"),
        ({"INPUT": "ncore", "CLIP_ID": CLIP, "NCORE_CONTROL": "depth"}, "expected"),
        ({"INPUT": "ncore", "CLIP_ID": CLIP, "NCORE_SECONDS": "21"}, "expected"),
        ({"INPUT": "ncore", "CLIP_ID": "x"}, "expected"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            S.validate_params("transfer", bad)
    with pytest.raises(S.InvalidInput, match="datasets/"):
        S.check_locations("transfer", {"NCORE_S3": "s3://other/datasets/x/"}, BUCKET)
    S.check_locations("transfer", {"NCORE_S3": f"s3://{BUCKET}/datasets/x/"}, BUCKET)


def test_ncore_out_needs_an_own_single_view_sequence():
    """A PhysicalAI-AV clip's outputs stay in runs/. NCORE_OUT reaches the Batch job and declares checks.json."""
    own = {"INPUT": "ncore", "NCORE_S3": "s3://b/datasets/own/"}
    assert S.validate_params("transfer", {**own, "NCORE_OUT": "1"})["NCORE_OUT"] == "1"
    assert "NCORE_OUT" not in S.validate_params("transfer", {**own, "NCORE_OUT": "0"})
    for stage, bad, msg in (
        ("transfer", {"INPUT": "ncore", "CLIP_ID": CLIP, "NCORE_OUT": "1"}, "sequence of your own data"),
        ("transfer", {"CLIPS": "s3://b/clips/a.mp4", "NCORE_OUT": "1"}, "sequence of your own data"),
        ("transfer", {**own, "NCORE_OUT": "yes"}, "expected"),
        ("transfer-mv", {"NCORE_S3": "s3://b/datasets/own/", "NCORE_OUT": "1"}, "unknown parameter"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            S.validate_params(stage, bad)
    assert "NCORE_OUT" in S.BATCH_ENV["transfer"]
    key = "ncore/real2real_snow/own_front_wide_real2real_snow/checks.json"
    assert S.output_errors("transfer", {"NCORE_OUT": "1"}, [("summary.json", 10), ("outputs/p/a.mp4", 10)], 10, 10) == [
        r"ncore/[a-z0-9_]+/[A-Za-z0-9_.-]+/checks\.json: no object"
    ]
    assert (
        S.output_errors(
            "transfer", {"NCORE_OUT": "1"}, [("summary.json", 10), ("outputs/p/a.mp4", 10), (key, 10)], 10, 10
        )
        == []
    )


def test_transfer_mv_params():
    p = S.validate_params("transfer-mv", {"CLIP_ID": CLIP, "MV_VIEWS": "rear,front_wide", "MV_CHUNKS": "2"})
    assert p["MV_VIEWS"] == "front_wide,rear" and p["PRESET"] == "real2real_snow"
    for bad, msg in (
        ({}, "exactly one"),
        ({"CLIP_ID": CLIP, "MV_VIEWS": "front"}, "unknown MV_VIEWS"),
        ({"CLIP_ID": CLIP, "MV_CONTROL": "s3"}, "go together"),
        ({"CLIP_ID": CLIP, "MV_CONTROL_S3": f"s3://{BUCKET}/datasets/ws/"}, "go together"),
        ({"CLIP_ID": CLIP, "PRESET": "a,b,c,d,e"}, "up to 4"),
        ({"CLIP_ID": CLIP, "MV_CHUNKS": "5"}, "expected"),
        ({"CLIP_ID": CLIP, "INPUT": "clips"}, "unknown parameter"),
        ({"CLIP_ID": CLIP, "MULTIVIEW": "0"}, "unknown parameter"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            S.validate_params("transfer-mv", bad)
    assert S.runs_dir("transfer-mv") == "transfer" and S.runs_dir("nurec") == "nurec"
    assert S.lt_env("transfer-mv") == "LT_TRANSFER_MV" and S.STAGES["transfer-mv"]["backends"] == ["ec2"]


def test_transfer_params_guidance_revision_and_window():
    # guidance is an integer 0-7 upstream: no decimals reach the GPU host
    for stage, base in (("transfer", {"CLIPS": "s3://b/clips/a.mp4"}), ("transfer-mv", {"CLIP_ID": CLIP})):
        assert S.validate_params(stage, {**base, "GUIDANCE": "7"})["GUIDANCE"] == "7"
        for g in ("3.5", "8", "-1"):
            with pytest.raises(S.InvalidInput, match="expected"):
                S.validate_params(stage, {**base, "GUIDANCE": g})
    # HF_DATASET_REV reaches the runner on every launch path, pinned to a commit, for CLIP_ID only
    rev = "a" * 40
    assert (
        S.validate_params("transfer", {"INPUT": "ncore", "CLIP_ID": CLIP, "HF_DATASET_REV": rev})["HF_DATASET_REV"]
        == rev
    )
    # QUALITY_GATE: 0 | 1 on single view, every backend. Multiview is not gated
    assert S.validate_params("transfer", {"CLIPS": "s3://b/clips/a.mp4", "QUALITY_GATE": "0"})["QUALITY_GATE"] == "0"
    assert "QUALITY_GATE" in S.BATCH_ENV["transfer"]
    for stage, bad, msg in (
        ("transfer", {"CLIPS": "s3://b/clips/a.mp4", "QUALITY_GATE": "2"}, "expected"),
        ("transfer-mv", {"CLIP_ID": CLIP, "QUALITY_GATE": "0"}, "unknown parameter"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            S.validate_params(stage, bad)
    assert S.validate_params("transfer-mv", {"CLIP_ID": CLIP, "HF_DATASET_REV": rev})["HF_DATASET_REV"] == rev
    assert "HF_DATASET_REV" in S.BATCH_ENV["transfer"]
    for stage, bad, msg in (
        ("transfer", {"INPUT": "ncore", "CLIP_ID": CLIP, "HF_DATASET_REV": "main"}, "expected"),
        ("transfer-mv", {"NCORE_S3": "s3://b/datasets/x/", "HF_DATASET_REV": rev}, "not NCORE_S3"),
        ("transfer", {"CLIPS": "s3://b/clips/a.mp4", "HF_DATASET_REV": rev}, "need INPUT=ncore"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            S.validate_params(stage, bad)
    # the multiview window (exact frame count) must fit in the 20 s clip: K chunks = 2.9 / 5.7 / 8.5 / 11.3 s
    assert [S.mv_seconds(k) for k in range(1, 5)] == [P.mv_seconds(k) for k in range(1, 5)]
    assert (S.MV_CHUNK, S.MV_OVERLAP, S.MV_FPS, S.NCORE_CLIP_SECONDS) == (
        P.MV_CHUNK,
        P.MV_OVERLAP,
        P.MV_FPS,
        P.MAX_SECONDS,
    )
    S.validate_params("transfer-mv", {"CLIP_ID": CLIP, "MV_CHUNKS": "4", "NCORE_START_S": "8"})
    S.validate_params("transfer-mv", {"CLIP_ID": CLIP, "MV_CHUNKS": "1", "NCORE_START_S": "17"})
    S.validate_params("transfer-mv", {"CLIP_ID": CLIP, "NCORE_START_S": "11"})  # the default: 3 chunks, 8.5 s
    for chunks, start in (("4", "9"), ("1", "18"), ("2", "15"), ("", "12")):
        with pytest.raises(S.InvalidInput, match="past the 20 s clip"):
            S.validate_params(
                "transfer-mv",
                {k: v for k, v in {"CLIP_ID": CLIP, "MV_CHUNKS": chunks, "NCORE_START_S": start}.items() if v},
            )


def test_ncore_start_s_takes_long_windows_of_own_sequences_only():
    """Up to five digits for NCORE_S3, 0-19 for a 20 s CLIP_ID, and never past the sequence's end."""
    own = {"INPUT": "ncore", "NCORE_S3": "s3://b/datasets/own/"}
    assert S.validate_params("transfer", {**own, "NCORE_START_S": "160"})["NCORE_START_S"] == "160"
    for stage, bad, msg in (
        ("transfer", {**own, "NCORE_START_S": "100000"}, "expected"),
        ("transfer", {**own, "NCORE_START_S": "016"}, "expected"),
        ("transfer", {"INPUT": "ncore", "CLIP_ID": CLIP, "NCORE_START_S": "20"}, "PhysicalAI-AV clip"),
        ("cosmos3-wsm", {"CLIP_ID": CLIP, "NCORE_START_S": "25"}, "PhysicalAI-AV clip"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            S.validate_params(stage, bad)
    ts = [i * 33_333 for i in range(30 * 30)]  # a 30 s camera at 30 fps
    with pytest.raises(P.PlanError, match="only 0 frame"):
        P.plan_timeline({"camera_a": ts}, "camera_a", 16, 160, 20, min_frames=16)


def _runner_checks(shell_env: dict) -> subprocess.CompletedProcess:
    """run_transfer.sh's input checks (before the 30-minute setup): aws fails, so resume.sh reaches no AWS."""
    text = (ROOT / "scripts/run_transfer.sh").read_text()
    block = text[text.index('INPUT="${INPUT:-clips}"') : text.index("export HOME=/home/ubuntu")]
    script = (
        'set -uo pipefail\nphase() { echo "$1"; }\naws() { return 1; }\nresume_off() { :; }\n'
        'nvidia-smi() { for i in 0 1 2 3 4 5 6 7; do echo "GPU $i: x"; done; }\n' + block + "echo CHECKS_OK\n"
    )
    return run_bash(
        script,
        env={"PATH": os.environ["PATH"], "BUCKET": "b", **pins_env(), **shell_env},
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_ncore_out_converts_the_output_named_after_the_input_clip(tmp_path):
    """run_transfer.sh's NCORE_OUT=1 step with stubs, after the inference loop has emptied CID."""
    text = (ROOT / "scripts/run_transfer.sh").read_text()
    block = text[text.index("NO_OK=1\n") : text.index('if [ "$NO_OK" = 1 ]')]
    calls = tmp_path / "calls"
    # $1 the call log, $2 the folder in place of /home/ubuntu/ncore-out
    script = (
        'set -uo pipefail\nT_CALLS=$1 T_NOD=$2\nphase() { :; }\nretry3() { "$@"; }\n'
        'aws() { echo "aws $*" >> "$T_CALLS"; }\ntimeout() { shift; "$@"; }\n'
        'conv() { echo "convert $*" >> "$T_CALLS"; mkdir -p "${@: -1}"; echo "{}" > "${@: -1}/checks.json"; }\n'
        'NCORE_OUT=1 PRESETS=real2real_overcast CID="" NCORE_CID=rec_front_wide GUARD_END=$(( $(date +%s) + 3600 ))\n'
        "UPLOAD_MARGIN=5 NPY=conv NCP=/x NC_DIR=/nc NCO=/nco NCORE_CAMERA=cam OUT_DIR=/out RUN_ID=r NCORE_S3=s3://b/d/ S3=s3://b/runs/transfer/r\n"
        + block.replace("/home/ubuntu/ncore-out", '"$T_NOD"')
        + 'echo "NO_OK=$NO_OK"\n'
    )
    r = run_bash(
        script,
        calls,
        tmp_path / "ncore-out",
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "NO_OK=1" in r.stdout, r.stdout + r.stderr
    log = calls.read_text()
    assert "--mp4 /out/real2real_overcast/rec_front_wide_real2real_overcast.mp4" in log, log
    assert "s3://b/runs/transfer/r/ncore/real2real_overcast/rec_front_wide_real2real_overcast/checks.json" in log, log


@pytest.mark.parametrize(
    "shell_env,msg",
    [
        ({"GUIDANCE": "3.5"}, "GUIDANCE must be an integer 0-7"),
        ({"INPUT": "ncore", "CLIP_ID": CLIP, "HF_DATASET_REV": "main"}, "must be a 40-hex commit"),
        ({"QUALITY_GATE": "2"}, "QUALITY_GATE must be 0 or 1"),
        ({"EVALUATOR_REF": "main"}, "40-hex"),
        ({"QUALITY_GATE": "0", "EVALUATOR_REF": "main", "ALLOW_UNPINNED": "1"}, None),
        (
            {"INPUT": "ncore", "CLIP_ID": CLIP, "MULTIVIEW": "1", "MV_CHUNKS": "4", "NCORE_START_S": "9"},
            "past the 20 s clip",
        ),
        ({"INPUT": "ncore", "CLIP_ID": CLIP, "NCORE_START_S": "20"}, "0-19 for CLIP_ID"),
        ({"INPUT": "ncore", "NCORE_S3": "s3://b/datasets/own/", "NCORE_START_S": "160"}, None),
        ({"INPUT": "ncore", "NCORE_S3": "s3://b/datasets/own/", "NCORE_START_S": "100000"}, "0-99999"),
        ({"INPUT": "ncore", "NCORE_S3": "s3://b/datasets/own/", "NCORE_OUT": "1"}, None),
        ({"INPUT": "ncore", "CLIP_ID": CLIP, "NCORE_OUT": "1"}, "NCORE_OUT=1 needs INPUT=ncore NCORE_S3"),
        (
            {"INPUT": "ncore", "NCORE_S3": "s3://b/datasets/own/", "MULTIVIEW": "1", "NCORE_OUT": "1"},
            "single-view only",
        ),
        ({"NCORE_OUT": "2"}, "NCORE_OUT must be 0 or 1"),
        # a pai scenario preview (SCENARIO_RUN) is the one input of a single-view run
        ({"SCENARIO_RUN": "01mcc5rm00000000000000001d"}, None),
        (
            {"SCENARIO_RUN": "01mcc5rm00000000000000001d", "CLIPS": "s3://b/clips/a.mp4"},
            "SCENARIO_RUN is the one input",
        ),
        ({"SCENARIO_RUN": "cut_in_left"}, "the run ID of a pai scenario preview run"),
        ({"SCENARIO_RUN": "01mcc5rm00000000000000001d", "SCENARIO_CONTROL": "edge"}, "SCENARIO_CONTROL=edge"),
        ({"SCENARIO_CONTROL": "preview"}, "SCENARIO_CONTROL needs SCENARIO_RUN"),
        # --preset-file: single view, the fetch checks each file
        ({"PRESET_FILES": f"mine={'a' * 64}"}, None),
        ({"PRESET_FILES": "mine=main"}, "PRESET_FILES must be 1 to 4 <name>=<sha256>"),
        (
            {"INPUT": "ncore", "CLIP_ID": CLIP, "MULTIVIEW": "1", "PRESET_FILES": f"mine={'a' * 64}"},
            "PRESET_FILES is single-view only",
        ),
        ({"INPUT": "ncore", "CLIP_ID": CLIP, "HF_DATASET_REV": "main", "ALLOW_UNPINNED": "1"}, None),
        (
            {
                "INPUT": "ncore",
                "CLIP_ID": CLIP,
                "MULTIVIEW": "1",
                "MV_CHUNKS": "4",
                "NCORE_START_S": "8",
                "GUIDANCE": "3",
            },
            None,
        ),
        (
            {
                "INPUT": "ncore",
                "CLIP_ID": CLIP,
                "MULTIVIEW": "1",
                "MV_CONTROL": "s3",
                "MV_CONTROL_S3": "s3://b/runs/stage=cosmos3/dt=2027-01-15/run_id=01mcc5rm0000000000000000ht/controls/wsm3/",
            },
            None,
        ),
        (
            {
                "INPUT": "ncore",
                "CLIP_ID": CLIP,
                "MULTIVIEW": "1",
                "MV_CONTROL": "s3",
                "MV_CONTROL_S3": "s3://b/runs/stage=cosmos3/dt=2027-01-15/run_id=01mcc5rm0000000000000000ht/controls/wsm4/",
            },
            "MV_CONTROL=s3 needs",
        ),
        # the controls of a cosmos3-wsm run in the layout folder form
        (
            {
                "INPUT": "ncore",
                "CLIP_ID": CLIP,
                "MULTIVIEW": "1",
                "MV_CONTROL": "s3",
                "MV_CONTROL_S3": f"s3://b/{S.LAYOUT.run_prefix('cosmos3', S.LAYOUT.new_run_id(ms=1_700_000_000_000))}controls/wsm3/",
            },
            None,
        ),
    ],
)
def test_runner_rejects_bad_inputs_before_setup(shell_env, msg):
    r = _runner_checks(shell_env)
    if msg is None:
        assert r.returncode == 0 and "CHECKS_OK" in r.stdout, r.stdout + r.stderr
    else:
        assert r.returncode == 1 and msg in r.stdout and "CHECKS_OK" not in r.stdout, r.stdout + r.stderr


def test_clip_download_hands_on_the_snapshot_revision(tmp_path):
    """NCORE_CLIP_REV goes into the Spot-resume identity: an attempt at another commit must not reuse finished
    samples."""
    rev = "c0ffee" + "0" * 34
    stub = tmp_path / "stub"
    stub.mkdir()
    snap = tmp_path / "hf" / rev
    (snap / f"clips/{CLIP}").mkdir(parents=True)
    (snap / f"clips/{CLIP}/pai_{CLIP}.json").write_text("{}")
    write_exe(stub, "uvx", f'echo "{snap}"\n')
    write_exe(stub, "timeout", 'shift; exec "$@"\n')
    r = subprocess.run(
        [
            "bash",
            "-c",
            'run_record() { echo "record $*"; }; . "$1/scripts/ncore_clip.sh"; '
            'ncore_clip_hf "$2" main "$3/clip" && echo "rev=$NCORE_CLIP_REV"',
            "_",
            str(ROOT),
            CLIP,
            str(tmp_path),
        ],
        env={"PATH": f"{stub}:/usr/bin:/bin", **pins_env()},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 0 and f"rev={rev}" in r.stdout, r.stdout + r.stderr
    assert (
        f"record input hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NCore/clips/{CLIP}/ clip:{CLIP} {rev}"
        in r.stdout
    )
    assert (tmp_path / f"clip/pai_{CLIP}.json").is_file()
    assert 'resume_identity inputs "rev:$NCORE_CLIP_REV"' in (ROOT / "scripts/run_transfer.sh").read_text()


def test_ncore_venv_ignores_the_uv_settings_of_the_directory_it_runs_in(tmp_path):
    """The cosmos-transfer2.5 checkout's pyproject.toml overrides numpy>=2.0.0: the pinned numpy would not resolve."""
    stub, work = tmp_path / "stub", tmp_path / "work"
    stub.mkdir()
    work.mkdir()
    (work / "pyproject.toml").write_text('[tool.uv]\noverride-dependencies = ["numpy>=2.0.0"]\n')
    calls = tmp_path / "uv-calls"
    write_exe(stub, "uv", f'echo "$*" >> "{calls}"\nmkdir -p "{tmp_path}/venv/bin"\n')
    write_exe(stub, "timeout", 'shift; exec "$@"\n')
    r = subprocess.run(
        [
            "bash",
            "-c",
            'phase() { :; }; run_record() { :; }; . "$1/scripts/ncore_clip.sh"; '
            'ncore_venv "$2/venv" && echo "py=$NCORE_PY"',
            "_",
            str(ROOT),
            str(tmp_path),
        ],
        cwd=work,
        env={"PATH": f"{stub}:/usr/bin:/bin", **pins_env()},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 0 and f"py={tmp_path}/venv/bin/python" in r.stdout, r.stdout + r.stderr
    lines = calls.read_text().splitlines()
    assert len(lines) == 3 and all("--no-config" in x.split() for x in lines), lines


# a finished `launch cosmos3-wsm --wsm-v3` run of CLIP (its run.json)
WSM_RUN = {
    "status": "SUCCEEDED",
    "params": {"mode": "wsm", "wsm_v3": "1", "clip_id": CLIP, "ncore_start_s": "0", "views": ",".join(S.MV_VIEWS)},
}
WSM_CONTROLS = f"s3://{BUCKET}/runs/stage=cosmos3/dt=2027-01-15/run_id=01mcc5rm0000000000000000ht/controls/wsm3/"


@pytest.mark.parametrize(
    "params,run,error",
    [
        ({}, {}, None),
        ({"MV_VIEWS": "front_wide,rear", "MV_CHUNKS": "3"}, {"params": {"views": "front_wide,rear"}}, None),
        ({"CLIP_ID": "0123abcd-0000-4000-8000-000000000000"}, {}, "the controls are of clip"),
        ({"NCORE_START_S": "2"}, {}, "start at NCORE_START_S=0"),
        ({}, {"status": "FAILED"}, "not SUCCEEDED"),
        ({}, {"params": {"wsm_v3": "0"}}, "no WSM V3 controls"),
        ({"MV_VIEWS": "front_wide,rear"}, {"params": {"views": "front_wide"}}, "no controls for MV_VIEWS ['rear']"),
        ({}, {"params": {"views": "front_wide"}}, "no controls for MV_VIEWS"),  # default: all seven views
        ({"MV_CHUNKS": "4"}, {}, "needs 339 frames"),
        ({"CLIP_ID": "", "NCORE_S3": f"s3://{BUCKET}/datasets/own/"}, {}, "not NCORE_S3"),
    ],
)
def test_wsm_controls_must_be_of_the_same_clip_start_views_and_length(params, run, error):
    """A mismatch leaves the controls not frame-aligned with this run. Validate and bin/run-gpu.sh apply the same
    rule."""
    p = {k: v for k, v in {"CLIP_ID": CLIP, **params}.items() if v}
    r = {
        **WSM_RUN,
        **{k: v for k, v in run.items() if k != "params"},
        "params": {**WSM_RUN["params"], **run.get("params", {})},
    }
    errors = S.wsm_control_errors(p, r)
    assert (not errors) if error is None else any(error in e for e in errors), errors
    assert S.wsm_control_errors(p, None) and "no readable run.json" in S.wsm_control_errors(p, None)[0]


def test_mv_control_s3_under_runs_is_only_the_wsm_v3_controls_of_a_cosmos3_run():
    S.check_locations("transfer-mv", {"MV_CONTROL_S3": WSM_CONTROLS}, BUCKET)
    S.check_locations("transfer-mv", {"MV_CONTROL_S3": f"s3://{BUCKET}/datasets/wsc/"}, BUCKET)
    for bad in (
        f"s3://{BUCKET}/runs/stage=cosmos3/dt=2027-01-15/run_id=01mcc5rm0000000000000000ht/controls/",
        f"s3://{BUCKET}/runs/stage=cosmos3/dt=2027-01-15/run_id=01mcc5rm0000000000000000ht/controls/wsm4/",
        f"s3://{BUCKET}/runs/stage=transfer/dt=2027-01-15/run_id=01mcc5rm0000000000000000ht/controls/wsm3/",
        f"s3://{BUCKET}/runs/stage=cosmos3/dt=2027-01-15/run_id=01mcc5rm0000000000000000ht/x/controls/wsm3/",
    ):
        with pytest.raises(S.InvalidInput):
            S.check_locations("transfer-mv", {"MV_CONTROL_S3": bad}, BUCKET)


def test_validate_and_the_direct_check_read_the_wsm_runs_manifest(sfn_env):
    mv = {"CLIP_ID": CLIP, "MV_CONTROL": "s3", "MV_CONTROL_S3": WSM_CONTROLS}
    with pytest.raises(H.InvalidInput, match="no readable run.json"):
        validate("transfer-mv", "ec2", mv)
    now = dt.datetime.now(dt.timezone.utc)
    use(
        FakeEc2(),
        FakeS3(
            objects={
                "runs/stage=cosmos3/dt=2027-01-15/run_id=01mcc5rm0000000000000000ht/run.json": (
                    json.dumps(WSM_RUN).encode(),
                    now,
                )
            }
        ),
    )
    assert validate("transfer-mv", "ec2", mv)["params"]["MV_CONTROL_S3"] == WSM_CONTROLS
    with pytest.raises(H.InvalidInput, match="start at NCORE_START_S=0"):
        validate("transfer-mv", "ec2", {**mv, "NCORE_START_S": "1"})
    # bin/run-gpu.sh's call: stages.py mv-control <bucket>, the run.json on stdin
    for env, body, rc in (
        ({}, json.dumps(WSM_RUN), 0),
        ({"NCORE_START_S": "1"}, json.dumps(WSM_RUN), 2),
        ({}, "", 2),
        (
            {
                "MV_CONTROL_S3": f"s3://{BUCKET}/runs/stage=cosmos3/dt=2027-01-15/run_id=01mcc5rm0000000000000000ht/controls/wsm4/"
            },
            json.dumps(WSM_RUN),
            2,
        ),
    ):
        r = run_python(
            "-I",
            ROOT / "stacks/sfn_runner/stages.py",
            "mv-control",
            BUCKET,
            input=body,
            env={**mv, **env},
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert r.returncode == rc, (env, r.stderr)


def test_runner_moves_multiview_outputs_by_exact_view_name():
    """${CID}_${P}_*.mp4 would let preset real2real take the views of real2real_snow."""
    text = (ROOT / "scripts/run_transfer.sh").read_text()
    assert '"$OUT_DIR/mv/${CID}_${P}"_*.mp4' not in text
    assert "for v in ${MV_VIEWS//,/ } grid; do" in text and 'f="$OUT_DIR/mv/${CID}_${P}_$v.mp4"' in text


# The Transfer 2.5 loader's rank-0 lines in outputs/mv/debug.log at TRANSFER_REF (model_loader.py, loguru format).
# Made-up times.
MV_LOG = """[00-00 00:00:01|INFO|cosmos_transfer2/_src/predict2/utils/model_loader.py:91:load_model_from_checkpoint] \
Overriding config checkpoint path with: s3://bucket/cosmos_transfer2_multiview/cosmos2_mv/{exp}-0/checkpoints/iter_000006500/model
[00-00 00:00:01|INFO|cosmos_transfer2/_src/predict2/utils/model_loader.py:111:load_model_from_checkpoint] \
Loading model from s3://bucket/cosmos_transfer2_multiview/cosmos2_mv/{exp}-0/checkpoints/iter_000006500/model
[00-00 00:00:02|INFO|cosmos_transfer2/_src/imaginaire/utils/checkpoint_db.py:297:download] Downloading checkpoint \
nvidia/Cosmos-Transfer2.5-2B/auto/multiview
[00-00 00:03:40|INFO|cosmos_transfer2/_src/predict2/utils/model_loader.py:227:load_model_state_dict_from_checkpoint] \
Loading model cached locally from /mnt/cache/hf/hub/models--nvidia--Cosmos-Transfer2.5-2B/snapshots/{rev}/{file}
"""


def test_multiview_runs_assert_the_pinned_checkpoint_and_config(tmp_path):
    """Every debug.log, also of restored attempts, must show the pinned experiment and the pinned file of the pinned
    revision (the runner's call: tests/test_quality_gate.py)."""
    pins = pins_env()
    rev, file, exp = (
        pins[k]
        for k in (
            "PIN_COSMOS_TRANSFER25_MV_REV",
            "PIN_COSMOS_TRANSFER25_MV_FILE",
            "PIN_COSMOS_TRANSFER25_MV_EXPERIMENT",
        )
    )
    log = MV_LOG.format(rev=rev, file=file, exp=exp)
    mv = tmp_path / "mv"
    mv.mkdir()

    def check():
        args = ["-I", ROOT / "scripts/transfer_spec.py", "mv-checkpoint", "--outputs", tmp_path]
        return run_python(*args, env={**os.environ, **pins}, capture_output=True, text=True, timeout=30)

    assert check().returncode == 1, "no log: nothing shows what was loaded"
    (mv / "debug.log").write_text(log)
    r = check()
    assert r.returncode == 0 and file in r.stdout, r.stdout
    for bad, why in (
        (log.replace(rev, "0" * 40), "mv/debug-a1.log: loaded"),
        (log.replace(f"/{exp}-0/", "/another_experiment-0/"), "mv/debug-a1.log: config"),
        ("[00-00 00:00:01|INFO|x.py:1:f] Generating 1 samples\n", "no 'Loading model cached locally from'"),
    ):
        (mv / "debug-a1.log").write_text(bad)  # a restored sample's attempt
        r = check()
        assert r.returncode == 1 and why in r.stdout, (why, r.stdout)


def test_transfer_mv_user_data_pins_the_multiview_mode():
    p = S.validate_params("transfer-mv", {"CLIP_ID": CLIP, "PRESET": "real2real_rain,real2real_snow", "MV_CHUNKS": "2"})
    ud = S.user_data("transfer-mv", bucket=BUCKET, run_id="r1", params=p)
    g = S.transfer_guard(p, "transfer-mv")  # 30 + 2 x 2 x 30 = 150, + 70 + 40 = 260
    assert (g["INFER_MIN"], g["GUARD_MIN"]) == (150, 260)
    assert f"shutdown -h +{260 + 10}" in ud and "GUARD_MIN=260" in ud and "INFER_MIN=150" in ud
    assert "INPUT=ncore" in ud and "MULTIVIEW=1" in ud and f"CLIP_ID={CLIP}" in ud
    assert f"s3://{BUCKET}/code/scripts/run_transfer.sh" in ud
    assert "guardrail" not in ud.lower()
    sv = S.user_data(
        "transfer",
        bucket=BUCKET,
        run_id="r2",
        params=S.validate_params("transfer", {"INPUT": "ncore", "CLIP_ID": CLIP}),
    )
    assert "MULTIVIEW" not in sv and f"GUARD_MIN={190 + P.QG_MIN + P.QG_MIN_PER_VIDEO}" in sv


def test_validate_and_poll_transfer_mv_use_runs_transfer(sfn_env, monkeypatch):
    s3 = FakeS3(presets=("real2real_snow",))
    use(FakeEc2(), s3)
    out = validate(
        "transfer-mv",
        "ec2",
        {
            "NCORE_S3": f"s3://{BUCKET}/datasets/own/",
            "MV_CONTROL": "s3",
            "MV_CONTROL_S3": f"s3://{BUCKET}/datasets/ws/",
        },
    )
    assert out["run_uri"] == f"s3://{BUCKET}/{_own(R1)}"
    assert "code/scripts/transfer_presets/real2real_snow.json" in s3.heads
    assert {"datasets/own/", "datasets/ws/"} <= set(s3.listed), "NCORE_S3 / MV_CONTROL_S3 must not be empty"
    with pytest.raises(S.InvalidInput, match="not available"):
        validate("transfer-mv", "batch", {"CLIP_ID": CLIP})
    use(FakeEc2(), FakeS3(missing=("datasets/own",)))
    with pytest.raises(S.InvalidInput, match="empty or not found"):
        validate("transfer-mv", "ec2", {"NCORE_S3": f"s3://{BUCKET}/datasets/own/"})
    monkeypatch.delenv("LT_TRANSFER_MV")
    use(FakeEc2(), FakeS3())
    with pytest.raises(S.InvalidInput, match="no launch template"):
        validate("transfer-mv", "ec2", {"CLIP_ID": CLIP})


def test_launch_and_poll_transfer_mv(sfn_env):
    ec2 = FakeEc2()
    use(ec2, FakeS3())
    r = launch("transfer-mv", {"CLIP_ID": CLIP})
    c = ec2.calls[0]
    assert c["LaunchTemplate"]["LaunchTemplateId"] == "lt-transfer-mv" and c["InstanceType"] == S.TRANSFER_MV_TYPES[0]
    assert r["run_uri"] == f"s3://{BUCKET}/{_own(RUN)}"
    tags = {t["Key"]: t["Value"] for t in c["TagSpecifications"][0]["Tags"]}
    assert tags["Component"] == "transfer-mv" and tags["Stage"] == "5"
    at = 1_000_000 + 600
    run_json = {
        f"{_own(RUN)}run.json": (
            json.dumps({"status": "SUCCEEDED", "stage": "transfer"}).encode(),
            dt.datetime.fromtimestamp(at, dt.timezone.utc),
        )
    }
    use(FakeEc2(state="terminated"), FakeS3(run_json))
    p = poll(stage="transfer-mv", wait_min=300)
    assert p["status"] == "SUCCEEDED" and p["run_uri"] == f"s3://{BUCKET}/{_own(RUN)}"
    log = {f"{_own(RUN)}transfer.log": (b"[PHASE +9s] SUCCESS: 1/1 augmented video(s) synced\n", None)}
    use(FakeEc2(missing=True), FakeS3(log))
    assert poll(stage="transfer-mv", wait_min=300)["status"] == "SUCCEEDED"


def test_batch_validate_passes_ncore_params(sfn_env):
    use(FakeEc2(), FakeS3())
    out = validate("transfer", "batch", {"INPUT": "ncore", "CLIP_ID": CLIP, "NCORE_CONTROL": "lidar"})
    assert out["batch"]["INPUT"] == "ncore" and out["batch"]["CLIP_ID"] == CLIP and out["batch"]["CLIPS"] == ""
    assert out["batch"]["QUALITY_GATE"] == "", "empty: the runner's default"
    assert out["timeout_s"] == (100 + 70 + 20 + P.QG_MIN + P.QG_MIN_PER_VIDEO + 15) * 60


# ---------------------------------------------------------------------------------------------------------
# bin/ wrappers: run-gpu.sh, pipeline-run.sh (fake aws, nothing launched)
# ---------------------------------------------------------------------------------------------------------
def _pipeline_run(env: dict, cmd: str = "run") -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(ROOT / "bin/pipeline-run.sh"), *cmd.split()], env=env, capture_output=True, text=True, timeout=60
    )


def _input(r) -> dict:
    """The Step Functions input that a DRY_RUN=1 plan prints."""
    return json.loads(r.stdout.split("input: ", 1)[1].splitlines()[0])


def test_run_gpu_passes_every_transfer_variable_and_multiview_for_transfer_mv_only():
    """The NCE loop holds every stage variable but the seven that it passes one by one. The CLI reads the log key."""
    text = RUN_GPU.read_text()
    assert run_gpu_types("transfer-mv") == S.TRANSFER_MV_TYPES and mvs.DEFAULT_INSTANCE_TYPE == S.TRANSFER_MV_TYPES[0]
    nce = re.search(r"printf 'NCE=\(' ; for v in ([A-Z0-9_ ]+); do", text.replace("\\\n", " "))
    one_by_one = {"CLIPS", "PRESET", "GUIDANCE", "SEED", "NUM_STEPS", "OFFLOAD_GUARDRAIL", "PROMPT_TEXT"}
    stage_env = set(S.STAGES["transfer"]["env"]) | set(S.STAGES["transfer-mv"]["env"])
    assert nce and set(nce[1].split()) == stage_env - one_by_one, nce
    assert '[ "$JOB" = transfer-mv ] && printf \'%q \' "MULTIVIEW=1"' in text
    assert 'LOG_KEY="${RUN_PREFIX}$RUNS_DIR.log"' in text


def test_pipeline_run_clip_ids_builds_ncore_jobs(tmp_path):
    body = """case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*orchestration/transfer-state-machine-arn*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-transfer ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""
    env = fake_aws_env(tmp_path, body)
    c2 = "11111111-2222-4333-8444-555555555555"
    r = _pipeline_run(
        {
            **env,
            "CLIP_IDS": f"{CLIP} {c2} {CLIP}",
            "PRESET": "real2real_rain,real2real_snow",
            "NCORE_CONTROL": "lidar",
            "DRY_RUN": "1",
        }
    )
    assert r.returncode == 0, r.stderr
    inp = _input(r)
    assert inp["ncore_control"] == "lidar" and inp["preset"] == "real2real_rain,real2real_snow"
    assert [j["clip_id"] for j in inp["jobs"]] == [CLIP, c2], "one clip per job, duplicates dropped"
    for j in inp["jobs"]:
        assert set(j) == {"clips", "input", "clip_id", "timeout_s"} and j["input"] == "ncore" and j["clips"] == ""
        assert j["timeout_s"] == (100 + 20 + 10 + 70 + 20 + P.QG_MIN + P.QG_MIN_PER_VIDEO * 2 + 15) * 60
    assert "confidential" in r.stdout
    bad = _pipeline_run({**env, "CLIP_IDS": "not-a-uuid", "DRY_RUN": "1"})
    assert bad.returncode != 0 and "not a PhysicalAI-AV clip UUID" in bad.stderr


# A stage plan of an NCORE_S3 sequence: calls go to $HOME/aws.log, seq.json comes from $HOME/seq.json
_LIDAR_SFN = r"""echo "$*" >> "$HOME/aws.log"
case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*orchestration/*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-stage-transfer ;;
  *"s3 ls s3://gpu-bucket/datasets/seq/"*) printf '2026-12-01 00:00:00 900 seq.json\n2026-12-01 00:00:00 9 seq.ncore4.zarr.itar\n' ;;
  *"s3 cp s3://gpu-bucket/datasets/seq/seq.json -"*) cat "$HOME/seq.json" ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""


def _sequence_json(*lidars: str) -> str:
    """The JSON of an NCore (V4) sequence with one camera and these LiDARs, as NCore's writer lays it out."""
    cam = {"path": "seq.ncore4-camera_front.zarr.itar", "components": {"cameras": {"camera_front": {"version": "v1"}}}}
    stores = [cam] + [
        {"path": f"seq.ncore4-{n}.zarr.itar", "components": {"lidars": {n: {"version": "v1"}}}} for n in lidars
    ]
    return json.dumps({"sequence_id": "seq", "version": "v4", "component_stores": stores})


def test_the_plan_reads_the_lidars_of_an_ncore_s3_sequence_for_its_lidar_depth_control(tmp_path):
    """A LiDAR that it cannot pick stops the plan, before any GPU starts, with the option that fixes it."""
    env = fake_aws_env(tmp_path, _LIDAR_SFN)
    home = tmp_path  # the HOME of fake_aws_env

    def plan(lidars, stage="transfer", **extra):
        (home / "seq.json").write_text(_sequence_json(*lidars))
        (home / "aws.log").unlink(missing_ok=True)
        ncore = {"INPUT": "ncore", "NCORE_CONTROL": "lidar"} if stage != "transfer-mv" else {}
        e = {**env, "DRY_RUN": "1", "NCORE_S3": "s3://gpu-bucket/datasets/seq/", **ncore, **extra}
        r = _pipeline_run({k: v for k, v in e.items() if v is not None}, f"stage {stage}")
        return r, (home / "aws.log").read_text()

    r, _ = plan(["lidar_front"])
    assert r.returncode == 0 and "renders lidar_front of s3://gpu-bucket/datasets/seq/" in r.stderr, r.stderr
    assert "NCORE_LIDAR" not in _input(r)["params"], "the runner takes the only LiDAR itself"
    r, _ = plan(["up_lidar", "down_lidar"], NCORE_LIDAR="down_lidar", NCORE_CONTROL="both")
    assert r.returncode == 0 and _input(r)["params"]["NCORE_LIDAR"] == "down_lidar", r.stderr
    for stage, lidars, extra, said in (
        ("transfer", ["up_lidar", "down_lidar"], {}, f"{CLI} launch transfer … --ncore-lidar up_lidar"),
        ("transfer-mv", ["up_lidar", "down_lidar"], {}, f"{CLI} launch transfer-mv … --ncore-lidar up_lidar"),
        ("transfer", [], {}, "has no LiDAR for the depth control of --ncore-control lidar|both: use --ncore-control"),
        ("transfer", ["lidar_front"], {"NCORE_LIDAR": "lidar_top_360fov"}, "is not a LiDAR of the NCore sequence"),
    ):
        r, _ = plan(lidars, stage, **extra)
        assert r.returncode == 1 and said in r.stderr and "input:" not in r.stdout, (stage, r.stdout + r.stderr)
    r, calls = plan([], NCORE_CONTROL="preset")
    assert r.returncode == 0 and "datasets/seq/" not in calls, "no LiDAR control: the plan reads no sequence"
    r, _ = plan([], NCORE_S3="s3://gpu-bucket/datasets/other/")
    assert r.returncode == 0 and "WARNING: cannot read the sequence JSON" in r.stderr, r.stderr


def test_pipeline_run_clips_jobs_keep_every_key(tmp_path):
    body = """case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*orchestration/transfer-state-machine-arn*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-transfer ;;
  *"s3 ls s3://gpu-bucket/clips/d1/"*) printf '2026-10-16 00:00:00 1 clips/d1/a.mp4\\n2026-10-16 00:00:00 1 clips/d1/b.mp4\\n' ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""
    env = fake_aws_env(tmp_path, body)
    r = _pipeline_run({**env, "CLIPS": "clips/d1/", "DRY_RUN": "1"})
    assert r.returncode == 0, r.stderr
    inp = _input(r)
    assert [set(j) for j in inp["jobs"]] == [{"clips", "input", "clip_id", "timeout_s"}] * 2
    assert inp["jobs"][0] == {
        "clips": "s3://gpu-bucket/clips/d1/a.mp4",
        "input": "clips",
        "clip_id": "",
        "timeout_s": (100 + 70 + P.QG_MIN + P.QG_MIN_PER_VIDEO + 15) * 60,
    }
    # NCORE_CONTROL with CLIPS: refused, not ignored
    bad = _pipeline_run({**env, "CLIPS": "clips/d1/", "NCORE_CONTROL": "lidar", "DRY_RUN": "1"})
    assert bad.returncode != 0 and "NCORE_CONTROL applies to CLIP_IDS" in bad.stderr
    # QUALITY_GATE is not a job key of the fan-out: refused, not ignored
    bad = _pipeline_run({**env, "CLIPS": "clips/d1/", "QUALITY_GATE": "0", "DRY_RUN": "1"})
    assert bad.returncode != 0 and "QUALITY_GATE is not a job key" in bad.stderr


def test_pipeline_run_clips_key_list_maps_and_checks_every_key(tmp_path):
    """CLIPS="clips/…mp4 …" (FiftyOne Generate variants): the data lake with -c dataLakeRead=true, else the artifacts
    bucket. A bad key, more than QUERY_K_MAX keys or a missing clip stops before start-execution."""
    body = """case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*base/data-lake-clips-bucket*)
    [ -n "$LAKE" ] && echo "$LAKE" || { echo "An error occurred (ParameterNotFound)" >&2; exit 254; } ;;
  *"ssm get-parameter"*orchestration/transfer-state-machine-arn*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-transfer ;;
  *"s3api head-object"*clips/d9/*) exit 254 ;;
  *"s3api head-object"*) echo "$*" >> "$HOME/heads" ;;
  *"stepfunctions start-execution"*) touch "$HOME/started"; echo arn:aws:states:us-east-2:123456789012:execution:pai-auto-transfer:x ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""
    env = fake_aws_env(tmp_path, body)

    def run(clips, lake="", dry="1"):
        return _pipeline_run({**env, "CLIPS": clips, "LAKE": lake, "DRY_RUN": dry})

    keys = "clips/d1/cam/a.mp4 clips/d2/b.mp4\nclips/d1/cam/a.mp4"
    for lake, bucket in (("lake-bucket", "lake-bucket"), ("", "gpu-bucket")):
        r = run(keys, lake)
        assert r.returncode == 0, r.stderr
        inp = _input(r)
        assert [j["clips"] for j in inp["jobs"]] == [
            f"s3://{bucket}/clips/d1/cam/a.mp4",
            f"s3://{bucket}/clips/d2/b.mp4",
        ]
        assert [set(j) for j in inp["jobs"]] == [{"clips", "input", "clip_id", "timeout_s"}] * 2
        heads = (tmp_path / "heads").read_text()
        assert (
            f"--bucket {bucket} --key clips/d1/cam/a.mp4" in heads
            and f"--bucket {bucket} --key clips/d2/b.mp4" in heads
        )
        (tmp_path / "heads").unlink()
    too_many = " ".join(f"clips/d1/{i}.mp4" for i in range(21))
    for clips, lake, why in (
        ("clips/d1/../x.mp4", "", "is not a clip key"),
        ("runs/transfer/x.mp4", "", "is not a clip key"),
        ("s3://gpu-bucket/clips/d1/a.mp4", "", "is not a clip key"),
        (too_many, "", "at most 20 clip keys"),
        ("clips/d1/a.mp4 clips/d9/gone.mp4", "lake-bucket", "not in the data lake"),
        ("clips/d1/a.mp4 clips/d9/gone.mp4", "", f"{CLI} data sync-clips --drive d9"),
    ):
        bad = run(clips, lake, dry="0")
        assert bad.returncode != 0 and why in bad.stderr, (clips, bad.stderr)
        assert "input: " not in bad.stdout and not (tmp_path / "started").exists()


# A deployed Transfer CE, maxvCpus 16 (gpu_batch_stack). The FAKE_CE_* names differ from the script's own CE_TYPES.
# Batch lists "optimal" for a CDK CE (useOptimalInstanceClasses), and EC2 refuses it
_CE_AWS = """case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*orchestration/transfer-state-machine-arn*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-transfer ;;
  *"ssm get-parameter"*gpu-batch/transfer-spot-job-queue-name*) echo pai-auto-transfer-spot ;;
  *"batch describe-job-queues"*) echo arn:aws:batch:us-east-2:123456789012:compute-environment/transfer-spot ;;
  *"batch describe-compute-environments"*maxvCpus*) echo 16 ;;
  *"batch describe-compute-environments"*instanceTypes*) echo "$FAKE_CE_TYPES" ;;
  *"ec2 describe-instance-types"*" optimal"*) echo "InvalidInstanceType: optimal" >&2; exit 254 ;;
  *"ec2 describe-instance-types"*) echo "$FAKE_CE_VCPUS" ;;
  *"s3 ls s3://gpu-bucket/clips/d1/"*) printf '2026-10-16 00:00:00 1 clips/d1/%s.mp4\\n' a b c ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""


@pytest.mark.parametrize(
    "types,vcpus,parallel",
    [("g7e.2xlarge\tp5.4xlarge", "8\t16", 1), ("g7e.2xlarge", "8", 2), ("g7e.2xlarge\toptimal", "8", 2), ("", "", 1)],
)
def test_transfer_plan_prints_the_job_hour_cap_and_the_ce_parallelism(tmp_path, types, vcpus, parallel):
    """Cap: BATCH_ATTEMPTS times the summed job timeouts. Parallelism: maxvCpus over the largest vCPU count, or one job
    when the CE cannot be read."""
    text = (ROOT / "bin/pipeline-run.sh").read_text()
    assert re.findall(r"^BATCH_ATTEMPTS = (\d+)", text, re.M) == [str(BATCH_ATTEMPTS)]
    env = {**fake_aws_env(tmp_path, _CE_AWS), "FAKE_CE_TYPES": types, "FAKE_CE_VCPUS": vcpus}
    r = _pipeline_run({**env, "CLIPS": "clips/d1/", "DRY_RUN": "1"})
    assert r.returncode == 0, r.stderr
    inp = _input(r)
    assert inp["preset"] == "real2real_snow" and len(inp["jobs"]) == 3
    cap = float(re.search(r"job-hour cap ([0-9.]+) h", r.stderr).group(1))
    assert cap == round(BATCH_ATTEMPTS * sum(j["timeout_s"] for j in inp["jobs"]) / 3600, 1)
    assert f"{parallel} job(s) at a time" in r.stderr
    assert ("at most 1 jobs at once" in r.stderr) == (parallel == 1)
    bad = _pipeline_run({**env, "CLIPS": "clips/d1/", "PRESET": "real2real_snwo", "DRY_RUN": "1"})
    assert bad.returncode != 0 and "no scripts/transfer_presets/real2real_snwo.json" in bad.stderr


def test_stage_transfer_ncore_skips_the_default_clip(tmp_path):
    """No 'first clip in clips/' lookup: the params carry the NCore input."""
    body = """case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*orchestration/transfer-stage-state-machine-arn*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-stage-transfer ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""
    env = fake_aws_env(tmp_path, body)
    r = _pipeline_run({**env, "INPUT": "ncore", "CLIP_ID": CLIP, "DRY_RUN": "1"}, "stage transfer")
    assert r.returncode == 0, r.stderr
    inp = _input(r)
    assert inp["params"] == {"PRESET": "real2real_snow", "INPUT": "ncore", "CLIP_ID": CLIP}


# ---------------------------------------------------------------------------------------------------------
# Synth: the gate, the launch template, IAM, orchestration, desktop
# ---------------------------------------------------------------------------------------------------------
def test_gate_off_by_default(default_asm):
    assert "PhysicalAiAutoTransferMultiview" not in default_asm.templates
    asm = cfn.synth({"orchestration": "true"})
    names = {
        r["Properties"]["StateMachineName"]
        for r in asm.resources("PhysicalAiAutoOrchestration", "AWS::StepFunctions::StateMachine").values()
    }
    assert "pai-auto-stage-transfer-mv" not in names and "pai-auto-stage-transfer" in names


def test_multiview_launch_template(full_asm):
    ((_lid, lt),) = full_asm.resources("PhysicalAiAutoTransferMultiview", "AWS::EC2::LaunchTemplate").items()
    d = lt["Properties"]["LaunchTemplateData"]
    assert lt["Properties"]["LaunchTemplateName"] == "pai-auto-transfer-mv"
    assert d["InstanceType"] == "g7e.48xlarge" and d["InstanceInitiatedShutdownBehavior"] == "terminate"
    assert d["MetadataOptions"]["HttpTokens"] == "required" and d["MetadataOptions"]["HttpPutResponseHopLimit"] == 1
    assert d["BlockDeviceMappings"][0]["Ebs"]["Encrypted"] is True
    ud = cfn.render(d["UserData"])
    assert "shutdown -h +10" in ud and "run_transfer.sh" not in ud, "a bare launch must not start a run"
    # no role of its own: the GpuInstanceRole's profile, which writes runs/transfer/*
    roles = full_asm.resources("PhysicalAiAutoTransferMultiview", "AWS::IAM::Role")
    assert not roles
    params = {
        r["Properties"]["Name"]: r
        for r in full_asm.resources("PhysicalAiAutoTransferMultiview", "AWS::SSM::Parameter").values()
    }
    assert "/pai-auto/transfer-mv/launch-template-id" in params


def test_multiview_stack_cost_tags(full_asm):
    tagged = [
        r
        for _l, r in full_asm.resources("PhysicalAiAutoTransferMultiview").items()
        if "Tags" in r.get("Properties", {})
    ]
    assert tagged
    for r in tagged:
        t = r["Properties"]["Tags"]
        kv = {x["Key"]: x["Value"] for x in t} if isinstance(t, list) else t
        assert kv.get("Component") == "transfer-mv" and kv.get("Project") == "pai-auto"


def test_orchestration_adds_the_multiview_stage(full_asm):
    m = cfn.state_machines(full_asm)
    asl = m["pai-auto-stage-transfer-mv"]["asl"]
    assert cfn.stage_backends(asl) == {"ec2"}
    fn = next(
        r
        for r in full_asm.resources("PhysicalAiAutoOrchestration", "AWS::Lambda::Function").values()
        if "LT_TRANSFER" in r["Properties"].get("Environment", {}).get("Variables", {})
    )
    env_vars = fn["Properties"]["Environment"]["Variables"]
    assert "LT_TRANSFER_MV" in env_vars and not [k for k in env_vars if "-" in k]
    sts = cfn.statements_for_role(full_asm, "PhysicalAiAutoOrchestration", "Ec2RunnerServiceRole")
    by_sid = {s.get("Sid"): s for s in sts}
    # each template: its stages' tested types, then the GPU patterns of an explicit --types
    pats = list(S.EXPLICIT_TYPE_PATTERNS)
    mv = by_sid["RunAllowedInstanceTypesTransferMv"]["Condition"]["StringLike"]["ec2:InstanceType"]
    assert mv == [*sorted(S.TRANSFER_MV_TYPES), *pats]
    sv = by_sid["RunAllowedInstanceTypesTransfer"]["Condition"]["StringLike"]["ec2:InstanceType"]
    assert sv[-len(pats) :] == pats
    assert not set(sv[: -len(pats)]) & set(S.TRANSFER_MV_TYPES), (
        "the 8-GPU types are tested only on the multiview template"
    )
    # the Map passes the NCore input to the Batch job as TransferRunIds checked it. An item with only clips and
    # timeout_s is a clips job (stages.validate_pipeline)
    t = dict(cfn.iter_states(m["pai-auto-transfer"]["asl"]))
    sel = t["TransferClips"]["ItemSelector"]
    assert sel["v.$"] == "$$.Map.Item.Value"
    envs = {e["Name"]: e.get("Value.$") for e in t["TransferSpot"]["Parameters"]["ContainerOverrides"]["Environment"]}
    assert (envs["INPUT"], envs["CLIP_ID"], envs["NCORE_CONTROL"]) == (
        "$.v.batch.INPUT",
        "$.v.batch.CLIP_ID",
        "$.v.batch.NCORE_CONTROL",
    )
    st = dict(cfn.iter_states(m["pai-auto-stage-transfer"]["asl"]))
    benv = {e["Name"] for e in st["TransferSpot"]["Parameters"]["ContainerOverrides"]["Environment"]}
    assert {"INPUT", "CLIP_ID", "NCORE_S3", "NCORE_CONTROL"} <= benv
    deps = set(full_asm.manifest["artifacts"]["PhysicalAiAutoOrchestration"]["dependencies"])
    assert "PhysicalAiAutoTransferMultiview" in deps


def test_desktop_trigger_cannot_launch_the_multiview_template():
    asm = cfn.synth({**cfn.ALL_FLAGS, "desktopTrigger": "true"})
    doc = json.dumps(asm.templates["PhysicalAiAutoDesktop"]).lower()
    assert "transfermvlaunchtemplateid" not in doc and "g7e.48xlarge" not in doc
    assert "pai-auto-stage-transfer-mv" in doc, "the desktop starts it through Step Functions"


# ---------------------------------------------------------------------------------------------------------
# Runners: guardrails on, no guardrail patch, inputs checked before the long setup
# ---------------------------------------------------------------------------------------------------------
def test_runner_keeps_guardrails_and_validates_early():
    text = (ROOT / "scripts/run_transfer.sh").read_text()
    assert 'torchrun --nproc_per_node="$NGPU" --master_port=12341 examples/multiview.py' in text
    mv = text.split('timeout "${LEFT}m" torchrun', 1)[1].split("\n", 2)[:2]
    assert "${GR_ARGS[@]+" in "".join(mv) and "guardrail" not in "".join(mv).replace("GR_ARGS", "").lower()
    assert text.index('in_fail "MULTIVIEW=1 needs INPUT=ncore') < text.index('phase "setup: apt deps + uv + clone"')
    assert text.index("needs at least $NV_REQ GPUs") < text.index('phase "setup: apt deps + uv + clone"')
    assert "unset COSMOS_SMOKE" in text
    # success needs the summary's evidence that the guardrail ran on every sample
    assert "read -r OK TOTAL GR < <(" in text and '[ "${OK:-0}" -eq "${TOTAL:-0}" ] && [ "${GR:-}" = on ]; then' in text
    assert 'run_record attribution "Built on NVIDIA Cosmos"' in text and "run_record param data_licence" in text
    # the NVIDIA AV dataset licence is recorded for PhysicalAI-AV clips (CLIP_ID), not for any NCORE_S3 sequence
    ncore = text.split('if [ -n "${NCORE_S3:-}" ]; then', 1)[1].split("\n  fi\n", 1)[0]  # inside prepare_ncore_input()
    own, hf = ncore.split("\n  else\n", 1)
    assert 'run_record param data_licence "NVIDIA AV dataset licence' in hf
    assert 'data_licence "source data licence of $NC_SRC' in own and 'data_licence "NVIDIA' not in own
    # and for a scenario preview, the note of its map (transfer_spec.py scenario_licence)
    scenario = text.split("\nscenario_input() {", 1)[1].split("\n}\n", 1)[0]
    assert 'run_record param data_licence "$lic"' in scenario
    assert text.count("run_record param data_licence") == 3
    # outputs of every mode stay under the run's prefix
    assert 'RUN_DIR=$(pai_run_dir artifacts transfer "$RUN_ID")' in text and 'S3="s3://$BUCKET/${RUN_DIR%/}"' in text
    assert '"$S3/inputs/"' in text


def test_no_guardrail_patch_is_shipped():
    tracked = tracked_files()
    assert not [f for f in tracked if "patch_guardrail" in f]
    for f in ("ncore_plan.py", "ncore_to_mp4.py", "ncore_lidar_render.py"):
        assert "guardrail_" + "bypass" not in (NCORE_DIR / f).read_text()  # split: the hygiene scan forbids the literal


def test_transfer_ncore_notice_names_its_upstreams():
    text = (NCORE_DIR / "NOTICE").read_text()
    assert "written by Amazon" in text and "independent implementation" in text
    assert "UNVERIFIED" not in text and "Drive-Dreams" not in text
    assert "https://github.com/NVIDIA/ncore" in text


@pytest.mark.parametrize("cached", [False, True])
def test_transfer_gives_ldconfig_the_venvs_cuda_libraries_on_a_host_without_cuda(tmp_path, cached):
    """The GPU Batch container has no CUDA toolkit, and the venv's CUDA wheels hold only versioned files
    (libcudart.so.12): a load by the unversioned name fails."""
    nv = tmp_path / "venv/lib/python3.10/site-packages/nvidia"
    files = {
        "cuda_runtime": ["libcudart.so.12"],
        "cublas": ["libcublas.so.12", "libcublasLt.so.12"],
        "cuda_nvrtc": ["libnvrtc.so.12", "libnvrtc-builtins.so.12.8"],
        "curand": ["libcurand.so.10"],
        "cudnn": ["libcudnn.so.9", "libcudnn_ops.so.9"],
        "nvjitlink": ["libnvJitLink.so.12"],
        "cuda_cupti": ["libcupti.so.12", "libnvperf_host.so"],
    }  # an unversioned file needs no link
    for pkg, names in files.items():
        (nv / pkg / "lib").mkdir(parents=True)
        for name in names:
            (nv / pkg / "lib" / name).write_text("")
    (nv / "cuda_runtime/include").mkdir()
    conf, calls, links = tmp_path / "pai-cuda-venv.conf", tmp_path / "calls", tmp_path / "venv/pai-cuda-links"
    cache = "\tlibnvrtc.so.12 (libc6,x86-64) => /usr/lib/libnvrtc.so.12\n" if cached else ""
    func = re.search(
        r"^cuda_libs_from_venv\(\) \{.*?^\}\n", (ROOT / "scripts/run_transfer.sh").read_text(), re.S | re.M
    )
    # $1 the call log, $2 the ldconfig cache, $3 the conf file, $4 the test folder
    script = (
        "set -uo pipefail\n"  # as in the runner
        "T_CALLS=$1 T_CACHE=$2 T_CONF=$3 T_DIR=$4\n"
        'ldconfig() { echo "ldconfig $*" >> "$T_CALLS"; [ "${1:-}" = -p ] && printf \'%s\' "$T_CACHE"; return 0; }\n'
        'tee() { cat > "$T_CONF"; }; sudo() { "$@"; }; phase() { echo "$*"; }; CUDA_HOME="$T_DIR/none"\n'
        + func[0]
        + 'cuda_libs_from_venv "$T_DIR/venv" && echo "LIBRARY_PATH=$LIBRARY_PATH"\n'
    )
    r = run_bash(
        script, calls, cache, conf, tmp_path, capture_output=True, text=True, env={**os.environ, "LIBRARY_PATH": ""}
    )
    assert r.returncode == 0, r.stdout + r.stderr
    if cached:
        assert not conf.exists() and not links.exists() and calls.read_text() == "ldconfig -p\n"
        return
    lines = conf.read_text().splitlines()
    assert sorted(lines[:-1]) == sorted(str(nv / p / "lib") for p in files) and lines[-1] == str(links)
    assert calls.read_text().splitlines() == ["ldconfig -p", "ldconfig "]
    made = {p.name: os.readlink(p) for p in links.iterdir()}
    assert set(made) == {
        "libcudart.so",
        "libcublas.so",
        "libcublasLt.so",
        "libnvrtc.so",
        "libnvrtc-builtins.so",
        "libcurand.so",
        "libcudnn.so",
        "libcudnn_ops.so",
        "libnvJitLink.so",
        "libcupti.so",
    }
    for name, target in made.items():
        assert os.path.isfile(target) and os.path.basename(target).startswith(name + "."), (name, target)
    assert f"LIBRARY_PATH={links}\n" in r.stdout and "10 unversioned link(s)" in r.stdout


def test_transfer_gpu_probe_runs_before_the_weight_downloads():
    """A missing CUDA library fails in the probe right after uv sync, not after tens of GB of weights in inference.py."""
    text = (ROOT / "scripts/run_transfer.sh").read_text()
    probe = text.index("timeout 15m python - <<'PY'")
    assert text.index("uv sync --locked") < text.index("cuda_libs_from_venv .venv") < probe
    assert probe < text.index("python examples/inference.py") and probe < text.index("examples/multiview.py \\")
    assert 'phase "FAIL: gpu probe' in text[probe : text.index("\nPY\n", probe)]

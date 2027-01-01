"""`launch annotation` and the FiftyOne review tools, offline: the overlay geometry and the readers of the auto-label
outputs (scripts/annotation/overlay.py), the parameter rules (params.py and its stages.py copy), the runner's input
checks, the FiftyOne conversions (scripts/desktop/lib/fo_dataset.py), the MCAP export, the plugin commands
(pai_commands.py, pai-fiftyone), and the synth of the annotation role and the desktop's search-results read.
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import cfn
from helpers import load_module, pins_env, run_python, write_exe, write_pins_env
from stacks import layout, pins
from stacks.sfn_runner import stages as S  # same module object as the handler's, not a second copy

ROOT = cfn.REPO_ROOT
sys.path.insert(0, str(ROOT / "scripts" / "annotation"))
import overlay  # noqa: E402

params = load_module("annotation_params", ROOT / "scripts/annotation/params.py")
fod = load_module("fo_dataset", ROOT / "scripts/desktop/lib/fo_dataset.py")
pc = load_module("pai_commands", ROOT / "scripts/desktop/fiftyone/plugins/pai-review/pai_commands.py")
gt_converter = load_module("ncore_gt_converter", ROOT / "scripts/autolabel/ncore_gt_converter.py")

# rig (x forward, y left, z up) -> an OpenCV-style camera looking forward (x right, y down, z forward)
T_RIG_CAM = np.array([[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
RES = (1920, 1080)
PP = (960.0, 540.0)


def _ftheta(points):
    return overlay.ftheta_project(points, [0.0, 1000.0], PP, RES)  # r = 1000 px/rad * theta


# --- geometry ------------------------------------------------------------------------------------------------------
def test_cuboid_corners_extent_and_yaw():
    c = overlay.cuboid_corners([1, 2, 3, 4, 2, 1, 0])
    assert c.shape == (8, 3)
    np.testing.assert_allclose(c.min(axis=0), [-1, 1, 2.5])
    np.testing.assert_allclose(c.max(axis=0), [3, 3, 3.5])
    r = overlay.cuboid_corners([0, 0, 0, 4, 2, 1, math.pi / 2])  # rotated: the length is along y
    np.testing.assert_allclose(r.max(axis=0), [1, 2, 0.5], atol=1e-9)


def test_ftheta_on_axis_and_off_axis():
    px, ok = _ftheta(np.array([[0.0, 0.0, 10.0], [1.0, 0.0, 1.0], [0.0, 0.0, -5.0]]))
    np.testing.assert_allclose(px[0], PP)
    np.testing.assert_allclose(px[1], [PP[0] + 1000 * math.pi / 4, PP[1]])
    assert ok.tolist() == [True, True, False]  # behind the camera


def test_box_ahead_projects_around_the_principal_point():
    p = overlay.project_box([10, 0, 0, 4, 2, 1.5, 0], T_RIG_CAM, _ftheta, RES)
    x1, y1, x2, y2 = p["bbox"]
    assert x1 < PP[0] < x2 and y1 < PP[1] < y2 and p["n_visible_corners"] == 8
    # a box to the left (rig +y) lands left of the centre
    left = overlay.project_box([10, 5, 0, 4, 2, 1.5, 0], T_RIG_CAM, _ftheta, RES)
    assert left["bbox"][2] < PP[0]


def test_box_behind_or_tiny_is_dropped():
    assert overlay.project_box([-10, 0, 0, 4, 2, 1.5, 0], T_RIG_CAM, _ftheta, RES) is None
    assert overlay.project_box([500, 0, 0, 0.01, 0.01, 0.01, 0], T_RIG_CAM, _ftheta, RES) is None  # < 5 px


def test_bbox_from_projection_rules():
    px = np.array([[-50, 10], [100, 10], [100, 200], [-50, 200], [0, 0]], dtype=float)
    assert overlay.bbox_from_projection(px, [True] * 3 + [False] * 2, RES) is None  # fewer than 4 corners
    assert overlay.bbox_from_projection(px, [True] * 5, RES) == [0.0, 0.0, 100.0, 200.0]  # clamped to the image


def test_transform_box_moves_centre_and_adds_yaw():
    c, s = math.cos(0.5), math.sin(0.5)
    T = np.array([[c, -s, 0, 1], [s, c, 0, 2], [0, 0, 1, 0], [0, 0, 0, 1]])
    b = overlay.transform_box([1, 0, 0, 4, 2, 1, 0.25], T)
    np.testing.assert_allclose(b[:3], [1 + c, 2 + s, 0])
    assert b[3:6] == [4, 2, 1] and math.isclose(b[6], 0.75)


# --- `launch autolabel` outputs -> frames -------------------------------------------------------------------------
def _run_files(tmp_path: Path) -> Path:
    obs = [
        {
            "track_id": "al-000001",
            "class_id": "automobile",
            "timestamp_us": 1000,
            "reference_frame_id": "rig",
            "reference_frame_timestamp_us": 1000,
            "bbox3": {"centroid": [10, 0, 0], "dim": [4, 2, 1.5], "rot": [0, 0, 0.1]},
            "source": "AUTOLABEL",
            "source_version": "x",
        }
    ]
    (tmp_path / "cuboids.json").write_text(json.dumps({"cuboid_track_observations": obs}))
    dets = [
        {
            "frame_index": 0,
            "timestamp_us": 1000,
            "reference_frame_id": "rig",
            "points_in_range": 5,
            "detections": [
                {"track_id": "al-000001", "model_class": "car", "score": 0.9, "box": [10, 0, 0, 4, 2, 1.5, 0.1, 1, 0]},
                {"track_id": "al-000002", "model_class": "barrier", "score": 0.2, "box": [5, 5, 0, 1, 1, 1, 0, 0, 0]},
            ],
        },
        {"frame_index": 1, "timestamp_us": 101000, "reference_frame_id": "rig", "points_in_range": 0, "detections": []},
    ]
    (tmp_path / "detections.jsonl").write_text("\n".join(json.dumps(d) for d in dets) + "\n")
    return tmp_path


def test_frames_from_run_joins_scores_and_keeps_empty_frames(tmp_path):
    d = _run_files(tmp_path)
    frames = overlay.frames_from_run(
        overlay.read_cuboids(d / "cuboids.json"), overlay.read_detections(d / "detections.jsonl")
    )
    assert [f["timestamp_us"] for f in frames] == [1000, 101000]
    al, raw = frames[0][overlay.AUTOLABEL], frames[0][overlay.AUTOLABEL_RAW]
    assert al == [
        {
            "source": "autolabel",
            "label": "automobile",
            "track_id": "al-000001",
            "score": 0.9,
            "model_class": "car",
            "box": [10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.1],
        }
    ]
    assert [b["label"] for b in raw] == ["car", "barrier"]  # raw keeps classes the class map drops
    assert frames[1][overlay.AUTOLABEL] == [] and frames[1][overlay.AUTOLABEL_RAW] == []
    high = overlay.frames_from_run(
        overlay.read_cuboids(d / "cuboids.json"), overlay.read_detections(d / "detections.jsonl"), min_score=0.5
    )
    assert [b["label"] for b in high[0][overlay.AUTOLABEL_RAW]] == ["car"]
    assert overlay.select_frames(frames, 2) == frames[:1] and overlay.select_frames(frames, 1, 1) == frames[:1]


def test_untracked_detections_are_not_joined_to_observations():
    """Detections without a track_id must not share one 'None' key (the last one would set the score of any
    untracked cuboid observation of that frame)."""
    obs = [
        {
            "timestamp_us": 1000,
            "track_id": None,
            "class_id": "automobile",
            "reference_frame_id": "rig",
            "bbox3": {"centroid": [1, 2, 0], "dim": [4, 2, 1.5], "rot": [0, 0, 0.1]},
        }
    ]
    dets = [
        {
            "frame_index": 0,
            "timestamp_us": 1000,
            "detections": [
                {"track_id": None, "model_class": "car", "score": 0.9, "box": [1, 2, 0, 4, 2, 1.5, 0.1]},
                {"track_id": None, "model_class": "barrier", "score": 0.1, "box": [5, 5, 0, 1, 1, 1, 0]},
            ],
        }
    ]
    (fr,) = overlay.frames_from_run(obs, dets, min_score=0.5)
    (al,) = fr[overlay.AUTOLABEL]
    assert al["score"] is None and al["model_class"] is None  # not dropped by the 0.1 of the last detection
    assert [b["model_class"] for b in fr[overlay.AUTOLABEL_RAW]] == ["car"]


def test_readers_reject_malformed_files(tmp_path):
    (tmp_path / "cuboids.json").write_text(json.dumps([1, 2]))
    with pytest.raises(ValueError):
        overlay.read_cuboids(tmp_path / "cuboids.json")
    (tmp_path / "detections.jsonl").write_text("{}\nnot json\n")
    with pytest.raises(ValueError, match=":2:"):
        overlay.read_detections(tmp_path / "detections.jsonl")
    assert overlay.read_cuboids(tmp_path / "missing.json") == []


def test_nearest_and_tolerance_matching():
    assert overlay.nearest_index([0, 100, 200], 149) == 1 and overlay.nearest_index([0, 100, 200], 999) == 2
    assert overlay.nearest_index([0, 100], 50) == 0  # ties go to the earlier frame
    m = overlay.match_observations([{"timestamp_us": 120}, {"timestamp_us": 400}], [100, 200], tol_us=50)
    assert [len(m[100]), len(m[200])] == [1, 0]  # 400 is too far from every frame


def test_pcd_header_and_payload():
    pts = np.arange(8, dtype=np.float32).reshape(2, 4)
    b = overlay.pcd_bytes(pts)
    head, _, body = b.partition(b"DATA binary\n")
    assert b"POINTS 2" in head and b"FIELDS x y z intensity" in head and body == pts.tobytes()


def test_labels_and_colours():
    assert overlay.display_label("automobile") == "Car" and overlay.display_label("pedestrian") == "Pedestrian"
    assert overlay.color_for("automobile") == (255, 0, 0)
    assert overlay.color_for("automobile", overlay.GROUND_TRUTH) == overlay.GROUND_TRUTH_COLOR
    assert overlay.camera_short("camera_front_wide_120fov") == "front_wide"
    assert overlay.box_caption({"label": "person", "score": 0.5}) == "Pedestrian 0.50"


def test_a_run_without_cameras_draws_the_front_camera_of_its_clip():
    """Without CAMERAS the run draws PhysicalAI-AV's front camera, else the clip's own front camera (a Boreas NCore clip
    has only camera_front), else its first camera; the PhysicalAI-AV download takes the same default camera."""
    assert overlay.default_cameras(["camera_cross_left_120fov", overlay.DEFAULT_CAMERA]) == [overlay.DEFAULT_CAMERA]
    assert overlay.default_cameras(["camera_rear", "camera_front"]) == ["camera_front"]
    assert overlay.default_cameras(["camera_rear", "camera_left"]) == ["camera_left"]
    assert overlay.default_cameras([]) == []
    runner = (ROOT / "scripts" / "run_annotation.sh").read_text(encoding="utf-8")
    assert 'CAMERAS="${CAMERAS:-default}"' in runner and f"echo {overlay.DEFAULT_CAMERA} ||" in runner


def test_draw_boxes_with_pillow():
    pil = pytest.importorskip("PIL.Image")
    img = pil.new("RGB", (64, 48), (0, 0, 0))
    overlay.draw_boxes(img, [{"bbox": [10, 20, 40, 40], "label": "automobile", "source": "autolabel", "score": 0.9}])
    assert img.getpixel((10, 30)) == (255, 0, 0)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg on this computer (the runner has the pinned wheel's)")
def test_review_videos_get_the_same_boxes_from_above(tmp_path):
    """render_overlays.py: with the frames' point clouds, bev.mp4 draws each frame's points and the same boxes from
    above, in their camera colours, at the same frames and rate as the camera videos; render.json names it with the
    camera videos that it matches. A frame without a point cloud keeps its place."""
    av = pytest.importorskip("av")
    from PIL import Image

    car = {
        "source": "autolabel",
        "label": "automobile",
        "track_id": "al-1",
        "score": 0.9,
        "box": [10, 2, 0.8, 4.5, 1.9, 1.6, 0],
    }
    fr, frames = tmp_path / "frames", []
    (fr / "cam").mkdir(parents=True)
    for n in range(4):
        Image.new("RGB", (64, 48), (40 * n, 0, 0)).save(fr / "cam" / f"{n:06d}.jpg")
        overlay.write_pcd(fr / "lidar" / f"{n:06d}.pcd", np.array([[10, 2, 0.5, 0.3], [20, -5, 0, 0.1]], np.float32))
        frames.append(
            {
                "timestamp_us": 1_000_000 + 100_000 * n,
                "lidar": f"lidar/{n:06d}.pcd" if n else None,
                "boxes": {"autolabel": [car], "autolabel_raw": [], "ground_truth": []},
                "cameras": {"cam": {"image": f"cam/{n:06d}.jpg", "boxes": [{**car, "bbox": [5, 5, 30, 30]}]}},
            }
        )
    doc = {"schema": overlay.FRAMES_SCHEMA, "reference_frame_id": "rig", "lidar_id": "lidar_top", "frames": frames}
    (fr / "frames.json").write_text(json.dumps({**doc, "cameras": {"cam": {"resolution": [64, 48]}}}))
    np.testing.assert_allclose(overlay.read_pcd(fr / "lidar/000001.pcd"), [[10, 2, 0.5, 0.3], [20, -5, 0, 0.1]], 1e-6)
    out = tmp_path / "out"
    script = ROOT / "scripts/annotation/render_overlays.py"
    args = ("--frames", fr / "frames.json", "--out", out, "--sources", "autolabel", "--fps", "5")
    r = run_python(script, *args, "--ffmpeg", shutil.which("ffmpeg"), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    bev = json.loads((out / "render.json").read_text())["bev"]
    assert {k: bev[k] for k in ("video", "frames", "fps", "cameras", "boxes", "frames_without_points")} == {
        "video": "bev.mp4",
        "frames": 4,
        "fps": 5,
        "cameras": ["cam"],
        "boxes": 4,
        "frames_without_points": 1,
    }
    for name in ("cam.mp4", "bev.mp4"):
        with av.open(str(out / name)) as c:
            vs = c.streams.video[0]
            assert (sum(1 for _ in c.decode(vs)), float(vs.average_rate)) == (4, 5.0), name
    # from above: the car's front edge 12.25 m ahead and 1-3 m to the left, in the car red of the camera videos
    img = np.asarray(overlay.bev_image(np.zeros((0, 3)), [car], 0.0))
    k = overlay.BEV_PX / (2 * overlay.BEV_RANGE_M)
    row, col = round((overlay.BEV_RANGE_M - 12.25) * k), round((overlay.BEV_RANGE_M - 2) * k)
    assert (img[row - 2 : row + 3, col - 3 : col + 4] == overlay.color_for("automobile")).all(axis=-1).any()
    assert not img[: row - 4].any(axis=-1)[:, col - 20 : col + 20].any()  # nothing in front of it


RID = "01mcc5rm00000000000000001y"  # a ULID run ID
RUNNER = ROOT / "scripts/run_annotation.sh"


# --- parameters: one rule set (params.py), copied into the Lambda asset (stages.py) -----------------------------
# HF_REVISION: tests/test_model_pins.py test_autolabel_and_annotation_take_a_dataset_branch_only_unpinned
@pytest.mark.parametrize(
    "env",
    [
        {},
        {"AUTOLABEL_RUN": "pai-autolabel-1"},
        {"AUTOLABEL_RUN": ".."},
        {"AUTOLABEL_RUN": "a/b"},
        {"AUTOLABEL_RUN": RID, "CAMERAS": "all"},
        {"AUTOLABEL_RUN": RID, "CAMERAS": "camera_a,camera_b"},
        {"AUTOLABEL_RUN": RID, "CAMERAS": "a;rm"},
        {"AUTOLABEL_RUN": RID, "SOURCE": "both"},
        {"AUTOLABEL_RUN": RID, "SOURCE": "x"},
        {"AUTOLABEL_RUN": RID, "FPS": "0"},
        {"AUTOLABEL_RUN": RID, "FPS": "30"},
        {"AUTOLABEL_RUN": RID, "MIN_SCORE": "1.5"},
        {"AUTOLABEL_RUN": RID, "MIN_SCORE": ".3"},
        {"AUTOLABEL_RUN": RID, "FRAME_STEP": "-1"},
        {"AUTOLABEL_RUN": RID, "MAX_FRAMES": "10"},
        {"AUTOLABEL_RUN": RID, "CLIP_ID": "100ae358-f548-49b8-af4d-c0afdbcfe9ed", "DATASET_S3": "s3://b/datasets/x/"},
        {"AUTOLABEL_RUN": RID, "CLIP_ID": "nope"},
        {"AUTOLABEL_RUN": RID, "DATASET_S3": "s3://b/datasets/../x"},
    ],
)
def test_params_and_stage_rules_agree(env):
    assert params.validate(env) == S.annotation_errors(env)


def test_params_cli_exit_codes():
    ok = run_python(
        "-I", ROOT / "scripts/annotation/params.py", env={"AUTOLABEL_RUN": RID}, capture_output=True, text=True
    )
    bad = run_python(
        "-I",
        ROOT / "scripts/annotation/params.py",
        env={"AUTOLABEL_RUN": RID, "SOURCE": "nope"},
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0 and bad.returncode == 1 and "SOURCE" in bad.stderr


_UUID, _REV = "100ae358-f548-49b8-af4d-c0afdbcfe9ed", pins.value("HF_DATASET_REV")


@pytest.mark.parametrize(
    "inp, line",
    [
        ({"type": "ncore-v4", "uri": "s3://b/datasets/seq1/"}, "ncore-v4\t-\ts3://b/datasets/seq1/\t-\t-\t-"),
        ({"type": "ncore-v4", "uri": "s3://b/ncore/x/sequence/"}, "ncore-v4\t-\ts3://b/ncore/x/sequence/\t-\t-\t-"),
        (
            {
                "type": "ncore-v4",
                "clip_id": _UUID,
                "resolved_commit": _REV,
                "lidar_id": "lidar_top_360fov",
                "reference_frame_id": "rig",
            },
            f"ncore-v4\t{_UUID}\t-\t{_REV}\tlidar_top_360fov\trig",
        ),
        ({"type": "points", "uri": "s3://b/runs/stage=cosmos3/x/"}, "points\t-\ts3://b/runs/stage=cosmos3/x/\t-\t-\t-"),
        ({"uri": "s3://b/runs/stage=autolabel/x/"}, None),
        ({"uri": "s3://other/datasets/x/"}, None),
        ({"uri": "s3://b/datasets/../runs/x/"}, None),
        ({"uri": "/root/.docker/"}, None),
        ({"clip_id": "../../x", "resolved_commit": _REV}, None),
        ({"clip_id": _UUID, "resolved_commit": "main"}, None),
        ({"clip_id": _UUID, "lidar_id": "*"}, None),
        ({"clip_id": _UUID, "reference_frame_id": "a\x07b"}, None),
        ({"type": f"ncore {_UUID} - {_REV}"}, None),  # a space would shift the fields
        ({"clip_id": [_UUID]}, None),
    ],
)
def test_params_manifest_takes_only_checked_inputs_from_an_autolabel_runs_manifest(tmp_path, inp, line):
    """The autolabel run's role can also write its manifest.json. params.py manifest gives its sequence only under the
    bucket's datasets/ or ncore/, its clip as a PhysicalAI-AV UUID, its commit as 40 hex and its LiDAR as a sensor ID,
    each field one word; anything else exits 1 with no fields."""
    (tmp_path / "manifest.json").write_text(json.dumps({"input": inp}))
    r = run_python(
        "-I",
        ROOT / "scripts/annotation/params.py",
        "manifest",
        tmp_path / "manifest.json",
        "b",
        capture_output=True,
        text=True,
    )
    if line:
        assert r.returncode == 0 and r.stdout == line + "\n", r.stderr
    else:
        assert r.returncode == 1 and r.stdout == "" and "manifest.json" in r.stderr


def test_stage_validation_needs_an_autolabel_run():
    with pytest.raises(S.InvalidInput, match="AUTOLABEL_RUN"):
        S.validate_for("annotation", "ec2", {})
    with pytest.raises(S.InvalidInput, match="annotation: MIN_SCORE"):
        S.validate_for("annotation", "ec2", {"AUTOLABEL_RUN": RID, "MIN_SCORE": "2"})
    with pytest.raises(S.InvalidInput, match="backend"):
        S.validate_for("annotation", "batch", {"AUTOLABEL_RUN": RID})
    out = S.validate_for("annotation", "ec2", {"AUTOLABEL_RUN": RID, "CAMERAS": "all"})
    assert out["params"] == {"AUTOLABEL_RUN": RID, "CAMERAS": "all"} and out["wait_min"] == 100
    ud = S.user_data("annotation", bucket="b", run_id="run1", params=out["params"])
    assert (
        "shutdown -h +90" in ud
        and "scripts/run_annotation.sh" in ud
        and f"AUTOLABEL_RUN={RID}" in ud
        and "HOME=/root" in ud
    )


def test_runner_checks_the_manifest_first_and_keeps_its_guard_and_pins():
    """The runner reads the manifest values through params.py manifest before it uses them and downloads; it shuts
    down at the user data's guard (UD_GUARD_MIN, stages.py) and reads the NCore SDK set (pins/pip/pcdet) and the
    huggingface_hub version from pins.env. The run folder and run.json: tests/test_iam_least_privilege.py and
    tests/test_run_manifest.py."""
    text = RUNNER.read_text()
    assert '"$CODE/params.py" manifest "$RUN/manifest.json" "$BUCKET"' in text
    assert text.index('params.py" manifest') < text.index("CLIP_ID=$M_CLIP") < text.index('aws s3 sync "${DATASET_S3')
    assert 'sudo shutdown -h +"$UD_GUARD_MIN"' in text
    assert 'read -ra NCORE_PINS <<< "$PIN_NCORE_VENV_PIP"' in text and 'HF_HUB_VERSION="$PIN_HF_HUB_VERSION"' in text
    pe = pins_env()
    assert f"nvidia-ncore=={pe['PIN_NCORE_VERSION']}" in pe["PIN_NCORE_VENV_PIP"].split()


@pytest.mark.parametrize("install_rc", [0, 1])
def test_runner_takes_the_static_ffmpeg_and_apt_only_as_the_fallback(tmp_path, install_rc):
    """The overlay videos use install_ffmpeg's static FFmpeg; apt-get runs only when that install fails."""
    stub, calls = tmp_path / "stub", tmp_path / "calls.log"
    stub.mkdir()
    calls.write_text("")
    write_exe(stub, "sudo", 'echo "sudo $*" >> "$CALLS"\n')
    m = re.search(r'^phase "env: ffmpeg.*?^\}\n', RUNNER.read_text(), re.S | re.M)
    assert m, "the ffmpeg block of run_annotation.sh not found"
    script = (
        'set -uo pipefail\nphase() { echo "[PHASE] $*"; }; fail() { echo "FAIL: $*"; exit 1; }\n'
        f"WORK={tmp_path}/work PIN_IMAGEIO_FFMPEG_VERSION=0\n"
        f'install_ffmpeg() {{ echo "install_ffmpeg $*" >> "$CALLS"; return {install_rc}; }}\n'
        f'{m.group(0)}echo "FFMPEG=$FFMPEG"\n'
    )
    # The test's lines around the runner's block, from a file as bash runs the runner (not a value on its command line)
    (tmp_path / "ffmpeg_block.sh").write_text(script)
    r = subprocess.run(
        ["/bin/bash", str(tmp_path / "ffmpeg_block.sh")],
        env={"PATH": str(stub), "CALLS": str(calls)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    log = calls.read_text()
    assert f"install_ffmpeg {tmp_path}/work/bin" in log, r.stdout + r.stderr
    if install_rc == 0:
        assert r.returncode == 0 and "sudo" not in log and f"FFMPEG={tmp_path}/work/bin/ffmpeg" in r.stdout
    else:  # no ffmpeg on PATH: apt-get installs it (here a stub, so the block then stops)
        assert (
            "WARNING: no static FFmpeg" in r.stdout and "apt-get -o DPkg::Lock::Timeout=600 install -y -q ffmpeg" in log
        )
        assert r.returncode == 1 and "FAIL: apt-get install ffmpeg" in r.stdout


# --- FiftyOne conversions (fo_dataset.py) and plugin commands (pai_commands.py) ---------------------------------
def _frames_doc() -> dict:
    box = {
        "source": "autolabel",
        "label": "automobile",
        "track_id": "al-000007",
        "score": 0.8,
        "model_class": "car",
        "box": [10, 0, 0, 4, 2, 1.5, 0.1],
    }
    return {
        "schema": "physical-ai/annotation-frames/v1",
        "sequence_id": "seq",
        "reference_frame_id": "rig",
        "cameras": {"camera_front_wide_120fov": {"resolution": [1000, 500]}},
        "frames": [
            {
                "timestamp_us": 1000,
                "frame_index": 0,
                "lidar": "lidar/000000.pcd",
                "boxes": {"autolabel": [box], "autolabel_raw": [], "ground_truth": []},
                "cameras": {
                    "camera_front_wide_120fov": {
                        "image": "camera_front_wide_120fov/000000.jpg",
                        "timestamp_us": 1100,
                        "frame": 3,
                        "boxes": [
                            {
                                "source": "autolabel",
                                "label": "automobile",
                                "track_id": "al-000007",
                                "score": 0.8,
                                "bbox": [100, 50, 300, 150],
                            },
                            {
                                "source": "ground_truth",
                                "label": "bus",
                                "track_id": "gt-1",
                                "score": None,
                                "bbox": [0, 0, 1000, 500],
                            },
                        ],
                    }
                },
            }
        ],
    }


def test_autolabel_samples_make_grouped_3d_and_2d_detections(tmp_path):
    specs = fod.autolabel_samples(_frames_doc(), tmp_path)
    lidar, cam = specs
    assert (
        lidar["slice"] == "lidar" and lidar["filepath"].endswith("lidar/000000.fo3d") and lidar["pcd"].endswith(".pcd")
    )
    d3 = lidar["labels"]["autolabel"][0]
    assert d3 == {
        "label": "automobile",
        "location": [10.0, 0.0, 0.0],
        "dimensions": [4.0, 2.0, 1.5],
        "rotation": [0.0, 0.0, 0.1],
        "track_id": "al-000007",
        "model_class": "car",
        "confidence": 0.8,
        "index": 7,
    }
    assert cam["slice"] == "camera_front_wide_120fov" and cam["group"] == lidar["group"] == 0
    assert cam["labels"]["autolabel"][0]["bounding_box"] == [0.1, 0.1, 0.2, 0.2]
    gt = cam["labels"]["ground_truth"][0]
    assert gt["bounding_box"] == [0.0, 0.0, 1.0, 1.0] and "confidence" not in gt
    assert cam["fields"]["camera_timestamp_us"] == 1100 and cam["fields"]["timestamp_us"] == 1000
    with pytest.raises(ValueError):
        fod.autolabel_samples({"schema": "other"}, tmp_path)


# --- MCAP export (scripts/desktop/lib/mcap_export.py, pai-mcap) -----------------------------------------------------
mcx = load_module("mcap_export", ROOT / "scripts/desktop/lib/mcap_export.py")
CAM = "camera_front_wide_120fov"


def _mcap_frames(tmp_path) -> dict:
    """_frames_doc() with its PCD and image on disk, plus a later lidar frame without boxes or cameras."""
    overlay.write_pcd(tmp_path / "lidar/000000.pcd", np.arange(8, dtype=np.float32).reshape(2, 4))
    (tmp_path / CAM).mkdir()
    (tmp_path / CAM / "000000.jpg").write_bytes(b"\xff\xd8 jpeg")
    doc = _frames_doc()
    doc["frames"].append(
        {
            "timestamp_us": 2000,
            "frame_index": 1,
            "lidar": None,
            "cameras": {},
            "boxes": {"autolabel": [], "autolabel_raw": [], "ground_truth": []},
        }
    )
    return doc


def test_mcap_plan_puts_the_frames_on_foxglove_topics(tmp_path):
    """Per lidar frame, in time order at timestamp_us * 1000 ns: the point cloud, the cuboids of each source that has
    boxes, and per camera its image with the projected 2D boxes at the camera's own time. Every cuboid update first
    deletes the previous boxes, so a frame without boxes clears them."""
    plan = list(mcx.mcap_plan(_mcap_frames(tmp_path), tmp_path))
    assert [(t, s, ns) for t, s, ns, _ in plan] == [
        ("/pai/lidar", "foxglove.PointCloud", 1_000_000),
        ("/pai/autolabel/cuboids", "foxglove.SceneUpdate", 1_000_000),
        (f"/pai/camera/{CAM}/image", "foxglove.CompressedImage", 1_100_000),
        (f"/pai/camera/{CAM}/boxes", "foxglove.ImageAnnotations", 1_100_000),
        ("/pai/autolabel/cuboids", "foxglove.SceneUpdate", 2_000_000),
    ]  # no ground_truth topic: it has no 3D boxes
    cloud, cubes, image, boxes, cleared = (fields for *_, fields in plan)
    assert cloud["frame_id"] == "rig" and cloud["point_stride"] == 16
    assert cloud["data"] == np.arange(8, dtype=np.float32).tobytes()
    assert [(f["name"], f["offset"], f["type"]) for f in cloud["fields"]] == [
        ("x", 0, 7),
        ("y", 4, 7),
        ("z", 8, 7),
        ("intensity", 12, 7),
    ]  # FLOAT32
    assert cubes["deletions"] == [{"timestamp": {"seconds": 0, "nanos": 1_000_000}, "type": 1, "id": ""}]  # ALL
    (entity,) = cubes["entities"]
    cube = entity["cubes"][0]
    assert entity["frame_id"] == "rig" and entity["id"] == "al-000007"
    assert cube["pose"]["position"] == {"x": 10.0, "y": 0.0, "z": 0.0}
    assert cube["size"] == {"x": 4.0, "y": 2.0, "z": 1.5}
    q = cube["pose"]["orientation"]
    assert q["z"] == pytest.approx(math.sin(0.05)) and q["w"] == pytest.approx(math.cos(0.05))
    assert image["frame_id"] == CAM and image["format"] == "jpeg" and image["data"] == b"\xff\xd8 jpeg"
    auto, gt = boxes["points"]
    assert auto["type"] == 2  # LINE_LOOP
    assert [(p["x"], p["y"]) for p in auto["points"]] == [(100, 50), (300, 50), (300, 150), (100, 150)]
    assert auto["timestamp"] == image["timestamp"] and auto["outline_color"] != gt["outline_color"]
    assert [t["text"] for t in boxes["texts"]] == ["automobile 0.80", "GT bus"]
    assert cleared["deletions"][0]["type"] == 1 and cleared["entities"] == []


def test_mcap_export_reads_only_its_frames_and_names_no_bucket_or_path(tmp_path):
    """frames.json paths cannot leave the frames directory and a PCD must hold what its header says. The metadata
    record carries the provenance and the data terms, never info.json's bucket, S3 sequence or local paths."""
    doc = _mcap_frames(tmp_path)
    for bad in ("../x.jpg", "/etc/x.jpg"):
        d = json.loads(json.dumps(doc))
        d["frames"][0]["cameras"][CAM]["image"] = bad
        with pytest.raises(ValueError):
            list(mcx.mcap_plan(d, tmp_path))
    with pytest.raises(ValueError):
        list(mcx.mcap_plan({**doc, "schema": "other"}, tmp_path))
    info = {
        "autolabel_run": "run-1",
        "clip_id": "c1",
        "revision": "main",
        "hf_commit": "a" * 40,
        "bucket": "gpu-bucket",
        "sequence_s3": "s3://gpu-bucket/datasets/seq/",
        "meta": "/home/ubuntu/pai_c1.json",
    }
    meta = mcx.mcap_metadata(doc, info)
    assert meta["schema"] == "pai-auto/mcap-export/v1" and meta["data_terms"] == fod.CONFIDENTIAL
    assert meta["autolabel_run"] == "run-1" and meta["hf_commit"] == "a" * 40 and meta["sequence_id"] == "seq"
    assert all(isinstance(v, str) and "gpu-bucket" not in v and "/home/" not in v for v in meta.values())
    (tmp_path / "lidar/000000.pcd").write_bytes(overlay.pcd_bytes(np.zeros((2, 4)))[:-4])
    with pytest.raises(ValueError):
        list(mcx.mcap_plan(doc, tmp_path))


def test_search_samples_keep_rank_score_and_tags(tmp_path):
    res = {
        "query": "rain",
        "mode": "hybrid",
        "hits": [
            {
                "clip_s3": "s3://lake-bucket/clips/source=own/drive_id=drv/window=4s/clip=000001/a.mp4",
                "score": 0.9,
                "caption": "c",
                "tag_weather": "rain",
                "tag_has_pedestrians": True,
                "tag_critical_objects": ["bus"],
                "tag_road_type": None,
            },
            {
                "clip_s3": "s3://lake-bucket/clips/source=own/drive_id=drv/window=4s/clip=000001/missing.mp4",
                "score": 0.5,
            },
            {"score": 0.1},
        ],
    }
    have = {"s3://lake-bucket/clips/source=own/drive_id=drv/window=4s/clip=000001/a.mp4": "/x/a.mp4"}
    out = fod.search_samples(res, have.get)
    assert len(out) == 1 and out[0]["filepath"] == "/x/a.mp4"
    f = out[0]["fields"]
    assert f["rank"] == 1 and f["score"] == 0.9 and f["tag_weather"] == "rain" and "tag_road_type" not in f
    assert f["clip_key"] == "clips/source=own/drive_id=drv/window=4s/clip=000001/a.mp4"  # what Generate variants reads
    assert fod.parse_s3("s3://lake-bucket/clips/a.mp4") == ("lake-bucket", "clips/a.mp4")
    for bad in ("s3://b", "http://x/y", "s3://lake-bucket/clips/../x"):
        with pytest.raises(ValueError):
            fod.parse_s3(bad)


def test_cds_hits_become_samples_with_their_clip_key():
    """A desktop CDS hit becomes a sample only when its metadata.filename is a clips/ .mp4 key (bare, as pai-cds sync
    ingests, or under the LocalStack bucket) without '..' and a host copy exists; rank, score and the embedding stay."""
    hits = [
        {
            "metadata": {"filename": "clips/source=own/drive_id=drv1/window=4s/clip=000001/a.mp4"},
            "score": 0.31,
            "embedding": [0.5, -0.25],
        },
        {
            "metadata": {
                "filename": "s3://cosmos-test-bucket/clips/source=own/drive_id=drv2/window=4s/clip=000001/b.mp4"
            },
            "score": 0.2,
        },
        {"metadata": {"filename": "clips/d1/../../x.mp4"}},
        {"metadata": {"filename": "runs/transfer/x.mp4"}},
        {"metadata": {"filename": "s3://other/clips/source=own/drive_id=drv1/window=4s/clip=000002/c.mp4"}},
        {"metadata": {"filename": "clips/source=own/drive_id=drv3/window=4s/clip=000001/gone.mp4"}},
        "x",
    ]
    have = {
        "clips/source=own/drive_id=drv1/window=4s/clip=000001/a.mp4",
        "clips/source=own/drive_id=drv2/window=4s/clip=000001/b.mp4",
        "clips/source=own/drive_id=drv1/window=4s/clip=000002/c.mp4",
        "clips/d1/../../x.mp4",
    }

    def local(key):
        return f"/copies/{key}" if key in have else None

    out = fod.cds_samples({"retrievals": hits}, local)
    assert [o["fields"] for o in out] == [
        {
            "rank": 1,
            "clip_key": "clips/source=own/drive_id=drv1/window=4s/clip=000001/a.mp4",
            "ce1_224p": [0.5, -0.25],
            "score": 0.31,
        },
        {
            "rank": 2,
            "clip_key": "clips/source=own/drive_id=drv2/window=4s/clip=000001/b.mp4",
            "ce1_224p": None,
            "score": 0.2,
        },
    ]
    assert (
        out[0]["filepath"] == "/copies/clips/source=own/drive_id=drv1/window=4s/clip=000001/a.mp4"
        and fod.cds_samples(hits, local) == out
    )
    with pytest.raises(ValueError):
        fod.cds_samples({"detail": "collection not found"}, local)
    key = "clips/source=own-rig/drive_id=drive-0001/window=4s/clip=000003/cam-front.mp4"  # the layout's clip key
    assert fod.clip_key(key) == key and pc.CLIP_KEY_RE.fullmatch(key) and not pc.CLIP_KEY_RE.fullmatch(key + "/..")
    assert pc.cds_search_command("rain at night", 7) == (["pai-fiftyone", "cds-search", "rain at night"], {"K": "7"})
    for bad in (("", 5), ("q", 101), ("a\nb", 5)):
        with pytest.raises(ValueError):
            pc.cds_search_command(*bad)


def test_cvat_review_goes_to_this_desktops_cvat_only():
    """docs/design/desktop-search-and-labels.md D11: FiftyOne's CVAT backend defaults to app.cvat.ai; the review's
    annotate() arguments name the desktop CVAT on localhost and nothing else, upload the lidar slice's PCD, keep the
    NCore classes of the auto-labels (the same list as the trainer's class map) and carry track_id. review-load reads
    back only when every job is completed."""
    kw = fod.cvat_annotate_kwargs()
    assert (kw["backend"], kw["url"], kw["label_field"], kw["media_field"]) == (
        "cvat",
        "http://localhost:8080",
        "reviewed",
        "pcd_filepath",
    )
    assert kw["classes"] == list(gt_converter.NCORE_TO_NUSCENES)
    assert kw["attributes"] == {"track_id": {"type": "text", "values": []}}  # FiftyOne refuses a text type without it
    for url in (
        "https://app.cvat.ai",
        "http://localhost.example.com:8080",
        "http://u:p@localhost:8080",
        "http://10.0.0.5:8080",
        "file:///tmp/x",
        "http://localhost:8080/../x",
    ):
        with pytest.raises(ValueError):
            fod.cvat_annotate_kwargs(url)
    lidar = fod.autolabel_samples(_frames_doc(), Path("/f"))[0]
    assert lidar["fields"]["pcd_filepath"] == "/f/lidar/000000.pcd"
    done = {"stage": "annotation", "status": "annotation", "state": "completed"}  # as CVAT gives a completed job
    status = {"reviewed": {"7": {"status": "annotation", "jobs": {"11": done, "12": {**done, "state": "in progress"}}}}}
    assert fod.cvat_open_jobs(status) == ["task 7 job 12: in progress"]
    status["reviewed"]["7"]["jobs"]["12"]["state"] = "completed"
    assert fod.cvat_open_jobs(status) == []
    with pytest.raises(ValueError):
        fod.cvat_open_jobs({"reviewed": {"7": {"status": "completed"}}})  # no job states: cannot tell
    assert pc.review_command("pai-autolabel-r1") == (["pai-fiftyone", "review", "pai-autolabel-r1"], {})
    assert pc.review_load_command("pai-autolabel-r1", "cvat_20261031_120000")[0][-1] == "cvat_20261031_120000"
    assert pc.evaluate_command("pai-autolabel-r1", "reviewed", 0.7)[1] == {"GT": "reviewed", "IOU": "0.7"}
    for bad in (
        lambda: pc.review_load_command("pai-autolabel-r1", "x; id"),
        lambda: pc.evaluate_command("d", "autolabel_raw"),
        lambda: pc.evaluate_command("d", "auto", 1.5),
        lambda: pc.brain_command("d", "nan"),
        lambda: pc.review_command("../d"),
    ):
        with pytest.raises(ValueError):
            bad()


def test_reviewed_cuboids_become_observations_of_the_training_format():
    """5d: a reviewed 3D detection goes back to the to_observation() shape (detection_3d inverted) with source
    GT_ANNOTATION; a box the reviewer added (no track_id) gets an rv- track; a dataset that does not record where its
    sequence came from cannot be exported."""
    box = {"label": "automobile", "box": [10, 1, 0.5, 4, 2, 1.5, 3.5], "track_id": "al-000007"}
    d = fod.detection_3d(box)
    obs = fod.reviewed_observations(
        [{"timestamp_us": 1000, "detections": [d, {**d, "track_id": None}]}], "rig", "cvat-v+s"
    )
    assert set(obs[0]) == {
        "track_id",
        "class_id",
        "timestamp_us",
        "reference_frame_id",
        "reference_frame_timestamp_us",
        "bbox3",
        "source",
        "source_version",
    }
    assert obs[0]["bbox3"]["centroid"] == [10.0, 1.0, 0.5] and obs[0]["bbox3"]["dim"] == [4.0, 2.0, 1.5]
    assert obs[0]["bbox3"]["rot"] == pytest.approx([0.0, 0.0, 3.5 - 2 * math.pi], abs=1e-6)  # wrapped to [-pi, pi)
    assert [o["track_id"] for o in obs] == ["al-000007", "rv-000001"]
    assert {o["source"] for o in obs} == {"GT_ANNOTATION"} and obs[0]["reference_frame_timestamp_us"] == 1000
    assert fod.sequence_source({"clip_id": "c", "hf_commit": "f" * 40}) == {
        "type": "pai",
        "clip_id": "c",
        "hf_commit": "f" * 40,
    }
    assert fod.sequence_source({"sequence_s3": "s3://b/datasets/x/"})["type"] == "s3"
    with pytest.raises(ValueError):
        fod.sequence_source({"clip_id": "c", "meta": "/local/pai_c.json"})  # a clip without its commit


def test_tag_conditions_and_filter_strings():
    assert fod.tag_conditions(
        {
            "tag_weather": "rain",
            "tag_has_pedestrians": "yes",
            "tag_scene_complexity": (3, 8),
            "tag_road_type": "(any)",
            "other": "x",
            "tag_infrastructure": ["crosswalk"],
        }
    ) == [
        ("tag_weather", "in", ["rain"]),
        ("tag_has_pedestrians", "eq", True),
        ("tag_scene_complexity", "range", (3, 8)),
        ("tag_infrastructure", "in", ["crosswalk"]),
    ]
    assert fod.filter_conditions("weather=rain|snow,tag_has_cyclists=false,tag_scene_complexity=7-") == [
        ("tag_weather", "in", ["rain", "snow"]),
        ("tag_has_cyclists", "eq", False),
        ("tag_scene_complexity", "range", (7, 10**6)),
    ]
    with pytest.raises(ValueError):
        fod.filter_conditions("tag_weather")
    assert fod.dataset_name("autolabel", "i-0abc/../x") == "pai-autolabel-i-0abc-..-x"


def test_plugin_commands_allowlist_their_inputs(tmp_path):
    argv, env = pc.search_command("rainy night pedestrian", 5, "vector", "tag_weather=rain|snow")
    assert argv[3:] == ["pai-fiftyone", "search", "rainy night pedestrian"]
    assert env == {"K": "5", "MODE": "vector", "FILTER": "tag_weather=rain|snow", "SYNC": "0"}  # read-only search
    for bad in (
        ("", 5, "hybrid", ""),
        ("q", 500, "hybrid", ""),
        ("q", 5, "sql", ""),
        ("q", 5, "hybrid", "a;b"),
        ("a\nb", 5, "hybrid", ""),
    ):
        with pytest.raises(ValueError):
            pc.search_command(*bad)
    argv, env = pc.load_command("run-1", "camera_a,camera_b", 2, "", 0.3)
    assert argv == ["pai-fiftyone", "load", "run-1"] and env == {
        "CAMERAS": "camera_a,camera_b",
        "FRAME_STEP": "2",
        "MIN_SCORE": "0.3",
    }
    argv, _ = pc.render_command(tmp_path, "run-1", "all", "both")
    assert argv[3:] == [
        str(tmp_path / ".venv/bin/python"),
        "-I",
        "-m",
        "pipeline_cli",
        "launch",
        "annotation",
        "--autolabel-run=run-1",
        "--cameras=all",
        "--source=both",
        "--yes",
    ]
    _parses(argv[7:])
    for bad in ("../x", "a b", "", "$(id)", ".."):
        with pytest.raises(ValueError):
            pc.check_run(bad)
    with pytest.raises(ValueError):
        pc.render_command(tmp_path, "run-1", "all", "nope")
    (tmp_path / "autolabel" / "r1").mkdir(parents=True)  # a folder of another form is no run
    rid = layout.new_run_id(ms=1_800_000_000_000, rnd=1)
    (tmp_path / layout.run_prefix("autolabel", rid)[len("runs/") :]).mkdir(parents=True)
    assert pc.list_runs("autolabel", tmp_path) == [rid] and pc.list_runs("missing", tmp_path) == []


def _parses(words):
    """A plugin start is a command of the CLI's tree with that command's own options."""
    import click
    from pipeline_cli.cli import root

    cmd = root
    while isinstance(cmd, click.Group):
        cmd = cmd.commands[words.pop(0)]
    cmd.make_context(cmd.name, list(words))


PAI_FIFTYONE = ROOT / "scripts/desktop/bin/pai-fiftyone"
_LOG_CLI = 'echo "$*" >> "$HOME/cli.log"\n'


def _desktop_env(tmp_path, zenity_rc: int, display: bool, cli: str = _LOG_CLI) -> dict:
    """Fake zenity (logs its arguments, exits zenity_rc) on PATH and a checkout in tmp_path/repo whose
    .venv/bin/python is `cli`; HOME in tmp_path, no AWS."""
    d = tmp_path / "fake"
    d.mkdir(exist_ok=True)
    write_exe(d, "zenity", f'printf "%s\\n" "$@" >> "$HOME/zenity.log"; exit {zenity_rc}\n')
    (tmp_path / "repo/.venv/bin").mkdir(parents=True, exist_ok=True)
    write_exe(tmp_path / "repo/.venv/bin", "python", cli)
    env = {
        "PATH": f"{d}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "PAI_FIFTYONE_HOME": str(tmp_path / "work"),
        "PAI_DESKTOP_DIR": str(ROOT / "scripts/desktop"),
        "PAI_REPO": str(tmp_path / "repo"),
        "PAI_PINS_ENV": str(write_pins_env(tmp_path / "pins.env")),
    }  # the desktop's /opt/pins.env
    return {**env, "DISPLAY": ":0"} if display else env


def test_billed_plugin_starts_wait_for_the_desktop_dialog(tmp_path):
    """The App on 127.0.0.1:5151 has no authentication, so a page in the desktop browser might call an operator: every
    operator that starts billed work goes through pai-fiftyone confirm, which runs the command only after Start in a
    zenity question on the desktop display, and starts nothing without a display, on a zenity error or timeout, or on
    Cancel. It runs pai-fiftyone, or the checkout's CLI as `python -I -m pipeline_cli` with launch annotation or
    pipeline run (the two the plugin starts), nothing else."""
    py = str(tmp_path / "repo/.venv/bin/python")
    search, _ = pc.search_command("rain", 5, "hybrid", "")
    argv, _ = pc.render_command(tmp_path / "repo", "run-1", "all", "both")
    assert search[:2] == argv[:2] == ["pai-fiftyone", "confirm"] and search[3] == "pai-fiftyone" and argv[3] == py

    def confirm(env):
        return subprocess.run(
            ["bash", str(PAI_FIFTYONE), *argv[1:]], env=env, capture_output=True, text=True, timeout=60
        )

    for rc, display in ((0, False), (1, True), (5, True)):
        r = confirm(_desktop_env(tmp_path, rc, display))
        assert r.returncode != 0 and "not started" in r.stderr and not (tmp_path / "cli.log").exists()
    assert "--no-markup" in (tmp_path / "zenity.log").read_text().split()
    r = confirm(_desktop_env(tmp_path, 0, True))
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "cli.log").read_text() == " ".join(argv[4:]) + "\n"
    for refused in (
        ["bash", "-c", "id"],
        ["make", "-C", "repo", "annotation"],
        [py, "-I", "-m", "pipeline_cli", "infra", "teardown", "--yes"],
        [py, "-m", "pipeline_cli", "launch", "annotation", "--yes"],
        [py, "-I", "-m", "pipeline_cli", "launch", "nurec", "--yes"],
        ["python3", "-I", "-m", "pipeline_cli", "launch", "annotation", "--yes"],
        [py, "-I", "-c", "1"],
    ):
        r = subprocess.run(
            ["bash", str(PAI_FIFTYONE), "confirm", "Start?", *refused],
            env=_desktop_env(tmp_path, 0, True),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 1 and "pai-fiftyone confirm runs" in r.stderr, refused
    assert (tmp_path / "cli.log").read_text() == " ".join(argv[4:]) + "\n"  # still the one start above


def test_generate_variants_checks_the_selection_and_its_values(tmp_path):
    """Generate variants hands only checked values to pai-fiftyone generate, one argv element each: clips/ .mp4 keys
    without '..' (duplicates dropped, at most MAX_VARIANT_CLIPS), real2real presets that exist, bounded parallelism;
    no guardrail or quality-gate value can be passed, and the plugin never builds the billed CLI argv itself."""
    repo = tmp_path / "repo"
    (repo / "scripts/transfer_presets").mkdir(parents=True)
    for name in ("real2real_rain", "real2real_snow", "sim2real"):
        (repo / f"scripts/transfer_presets/{name}.json").write_text("{}")
    assert pc.presets(repo) == ["real2real_rain", "real2real_snow"]
    keys = [
        "clips/source=own/drive_id=drv1/window=4s/clip=000001/a.mp4",
        "clips/source=own/drive_id=drv2/window=4s/clip=000001/b.mp4",
        "clips/source=own/drive_id=drv1/window=4s/clip=000001/a.mp4",
    ]
    argv, env = pc.generate_command(repo, "pai-cds-clips", keys, ["real2real_snow", "real2real_rain"], 2, 1)
    assert argv == [
        "pai-fiftyone",
        "generate",
        "pai-cds-clips",
        "clips/source=own/drive_id=drv1/window=4s/clip=000001/a.mp4",
        "clips/source=own/drive_id=drv2/window=4s/clip=000001/b.mp4",
    ]
    assert env == {"PRESET": "real2real_rain,real2real_snow", "MAX_PARALLEL": "2", "CLIPS_PER_JOB": "1"}
    too_many = [f"clips/source=own/drive_id=drv1/window=4s/clip={i:06d}/a.mp4" for i in range(pc.MAX_VARIANT_CLIPS + 1)]
    for bad in (
        ["runs/transfer/x/a.mp4"],
        ["clips/d1/../x.mp4"],
        ["s3://lake/clips/d1/a.mp4"],
        ["clips/d1/a b.mp4"],
        ["clips/d1/a.mov"],
        ["clips/a.mp4"],
        [None],
        [],
        too_many,
    ):
        with pytest.raises(ValueError):
            pc.generate_command(repo, "pai-cds-clips", bad, ["real2real_snow"])
    for chosen, par, per in (
        (["sim2real"], 2, 1),
        (["real2real_hail"], 2, 1),
        ([], 2, 1),
        (["real2real_snow"], 3, 1),
        (["real2real_snow"], 1, 9),
    ):
        with pytest.raises(ValueError):
            pc.generate_command(repo, "pai-cds-clips", keys, chosen, par, per)
    with pytest.raises(ValueError):
        pc.generate_command(repo, "../x", keys, ["real2real_snow"])


_PLAN_CLI = """echo "$*" >> "$HOME/cli.log"
case " $* " in
  *" --yes "*) echo "started: arn:aws:states:us-east-2:123456789012:execution:pai-auto-transfer:pai-20261031T000000Z-0a1b2c" ;;
  *) echo "plan: 2 job(s), 2 sample(s) (2 clip(s) x 1 preset(s)), 1 job(s) at a time" >&2
     echo "Stage 5 Transfer: 2 clip(s) from the key list in s3://lake/, 1 per job"
     echo 'input: {"jobs": [{"clips": "s3://lake/clips/source=own/drive_id=drv1/window=4s/clip=000001/a.mp4"}]}' ;;
esac
"""


def test_generate_starts_transfer_only_after_the_dialog(tmp_path):
    """pai-fiftyone generate plans with the CLI's pipeline run (no --yes), shows the plan lines (not the input JSON)
    in the desktop dialog, and runs the same command with --yes only after Start; without a display or on Cancel only
    the plan ran."""

    def generate(env):
        return subprocess.run(
            [
                "bash",
                str(PAI_FIFTYONE),
                "generate",
                "pai-cds-clips",
                "clips/source=own/drive_id=drv1/window=4s/clip=000001/a.mp4",
                "clips/source=own/drive_id=drv2/window=4s/clip=000001/b.mp4",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    for rc, display in ((0, False), (1, True)):
        d = tmp_path / f"no-{rc}"
        d.mkdir()
        r = generate({**_desktop_env(d, rc, display, _PLAN_CLI), "PRESET": "real2real_snow"})
        assert r.returncode != 0 and "not started" in r.stderr
        assert ["--yes" in line.split() for line in (d / "cli.log").read_text().splitlines()] == [False]
    r = generate({**_desktop_env(tmp_path, 0, True, _PLAN_CLI), "PRESET": "real2real_snow"})
    assert r.returncode == 0, r.stderr
    plan, start = (tmp_path / "cli.log").read_text().splitlines()
    assert (
        plan
        == "-I -m pipeline_cli pipeline run --clips=clips/source=own/drive_id=drv1/window=4s/clip=000001/a.mp4 --clips=clips/source=own/drive_id=drv2/window=4s/clip=000001/b.mp4 --preset=real2real_snow"
    )
    assert start == plan + " --yes"
    _parses(plan.split()[3:])
    dialog = (tmp_path / "zenity.log").read_text()
    assert (
        "plan: 2 job(s)" in dialog
        and "clips/source=own/drive_id=drv2/window=4s/clip=000001/b.mp4" in dialog
        and "input:" not in dialog
    )
    assert "execution pai-20261031T000000Z-0a1b2c" in r.stdout


def test_load_variants_keeps_the_execution_outputs_only(tmp_path):
    """Load variants: a child job's summary.json (written by the Transfer job) yields a sample only for an output in the
    Artifacts bucket under that job's outputs/ or rejected/; preset, verdict, guardrail and the source clip stay. The operator
    lists executions from their child job folders. A child of an execution is a run folder of the input's run IDs, in their order."""
    name = "pai-20261031T000000Z-0a1b2c"

    def smp(job, rel, bucket="gpu-bucket", **kw):
        return {
            "clip": "s3://lake/clips/source=own/drive_id=drv1/window=4s/clip=000001/a.mp4",
            "clip_id": "a",
            "preset": "real2real_snow",
            "guardrail": "passed",
            "ok": True,
            "output": f"s3://{bucket}/{job}{rel}",
            **kw,
        }

    ids = [layout.new_run_id(ms=1_800_000_000_000 + i, rnd=i) for i in range(3)]
    j0, j1, other = (layout.run_prefix("transfer", i) for i in ids)
    docs = {
        j1: {"samples": [smp(j1, "rejected/real2real_snow/a_real2real_snow.mp4", verdict="reject")]},
        j0: {
            "samples": [
                smp(j0, "outputs/real2real_snow/a_real2real_snow.mp4", verdict="accept"),
                smp(j0, "outputs/../../other/x.mp4"),
                smp(j0, "outputs/real2real_snow/b.mp4", bucket="lake"),
                smp(j1, "outputs/real2real_snow/c.mp4"),
                smp(j0, "debug.log"),
                {**smp(j0, "x"), "output": None},
            ]
        },
        other: {"samples": [smp(other, "outputs/a.mp4")]},
    }
    out = fod.variant_samples(docs, "gpu-bucket", name, [ids[0], ids[1]])  # ids[2] is not of this execution
    assert [o["key"] for o in out] == [
        f"{j0}outputs/real2real_snow/a_real2real_snow.mp4",
        f"{j1}rejected/real2real_snow/a_real2real_snow.mp4",
    ]
    f = out[1]["fields"]
    assert f["rejected"] and f["verdict"] == "reject" and f["preset"] == "real2real_snow" and f["ok"] is True
    assert (
        f["guardrail"] == "passed"
        and f["source_clip"] == "s3://lake/clips/source=own/drive_id=drv1/window=4s/clip=000001/a.mp4"
        and f["job"] == ids[1]
    )
    for i, d in enumerate((f"{name}-0", f"{name}-1", "pai-search-20261030T000000Z-123456-0", "i-0abc", name)):
        (tmp_path / "transfer" / d).mkdir(parents=True)
        os.utime(tmp_path / "transfer" / d, (1000 + i, 1000 + i))
    assert pc.list_executions(tmp_path) == ["pai-search-20261030T000000Z-123456", name]  # newest job first
    assert pc.variants_load_command(name) == (["pai-fiftyone", "variants", name], {})
    for bad in ("../x", "a b", "", "a.b"):
        with pytest.raises(ValueError):
            pc.variants_load_command(bad)


def test_plugin_operators_match_the_manifest():
    d = ROOT / "scripts/desktop/fiftyone/plugins/pai-review"
    yml = (d / "fiftyone.yml").read_text()
    listed = re.findall(r"^  - (\w+)$", yml, re.M)
    code = (d / "__init__.py").read_text()
    names = re.findall(r'name="(pai_\w+)"', code)
    assert names and sorted(listed) == sorted(names)
    # no shell, no CVAT client, no direct OpenSearch client
    assert "shell=True" not in code
    assert "opensearchpy" not in code and "AWS4Auth" not in code and "cvat_client" not in code


def test_pai_fiftyone_keeps_the_app_local_and_its_data_out_of_a_desktop_image():
    """The App has no authentication: it binds 127.0.0.1 only. FiftyOne's database stays under ~/.fiftyone, which
    `desktop image` removes with pai-fiftyone's work folder (frames and labels of PhysicalAI-AV clips, confidential).
    The search from the desktop does not write the index (SYNC=0)."""
    text = PAI_FIFTYONE.read_text()
    assert "--address 127.0.0.1" in text and 'address="127.0.0.1"' in text
    assert str(ipaddress.IPv4Address(0)) not in text  # nor the unspecified address (every interface)
    assert 'FIFTYONE_DATABASE_DIR="${FIFTYONE_DATABASE_DIR:-$HOME/.fiftyone/var/lib/mongo}"' in text
    assert 'SYNC="${SYNC:-0}"' in text
    desktop = (ROOT / "bin/desktop.sh").read_text()
    assert '"$U/pai-fiftyone"' in desktop and '"$U/.fiftyone"' in desktop


# --- synth: -c annotationRender=true and the desktop's search-results read ------------------------------------
# The gate, IMDSv2, terminate on shutdown, cost tags, SSM names and deploy order: tests/test_synth.py,
# test_hardening.py, test_cost_tags.py and test_ssm_contract.py
def test_annotation_launches_from_its_own_template_and_role(full_asm):
    """The Step Functions path starts annotation from the pai-auto-annotation template, as AnnotationInstanceRole.
    The autolabel template carries GpuInstanceRole, which can write the manifest.json that annotation trusts."""
    (lt,) = full_asm.resources("PhysicalAiAutoAnnotation", "AWS::EC2::LaunchTemplate").values()
    assert lt["Properties"]["LaunchTemplateName"] == "pai-auto-annotation"
    text = json.dumps(full_asm.templates["PhysicalAiAutoOrchestration"]).lower()
    assert "paiautoannotationlaunchtemplateid" in text and "paiautoannotationinstancerolearn" in text, (
        "annotation launches from its own template and role"
    )


def test_annotation_role_is_least_privilege(full_asm):
    sts = cfn.statements_for_role(full_asm, "PhysicalAiAutoAnnotation", "AnnotationInstanceRole")
    actions = cfn.allowed_actions(sts)
    # ec2:DescribeInstances only: a claim's proof that the previous attempt stopped
    assert not [
        a
        for a in actions
        if "Delete" in a or a.endswith(":*") or a.startswith(("iam:", "ec2:")) and a != "ec2:DescribeInstances"
    ], actions
    reads, writes = set(), set()
    for st in filter(cfn.is_allow, sts):  # the Denies use NotResource
        acts = cfn.as_list(st["Action"])
        for r in (cfn.render(x) for x in cfn.as_list(st["Resource"])):
            m = re.search(r"paiautoartifactsbucket[0-9A-F]+Parameter\}/(.+)$", r)
            if not m:
                continue
            (writes if any(a.startswith("s3:Put") for a in acts) else reads).add(m.group(1))
    assert writes == {"runs/stage=annotation/*"}
    assert reads == {
        "code/scripts/annotation/*",
        "code/scripts/run_annotation.sh",
        "code/scripts/lineage/*",
        "code/scripts/fetch_verified.sh",
        "code/scripts/hf_token.sh",
        "code/scripts/hf_access.py",
        "code/scripts/hf_gated.json",
        "code/scripts/pins.env",
        "code/scripts/run_paths.sh",
        "code/scripts/layout.py",
        # the run records' code that run_manifest_claim fetches (without run_catalog.py the run stops)
        "code/scripts/run_catalog.py",
        "code/scripts/catalog.env",
        # its own run folders: the end step reads run.json back (run_catalog.py finish)
        "runs/stage=autolabel/*",
        "runs/stage=annotation/*",
        "datasets/*",
        "ncore/*",
    }
    ssm = [
        cfn.render(r)
        for st in sts
        if cfn.is_allow(st) and "ssm:GetParameter" in cfn.as_list(st["Action"])
        for r in cfn.as_list(st["Resource"])
    ]
    assert len(ssm) == 1 and ssm[0].endswith(":parameter/pai-auto/base/hf-secret-arn")
    secrets = [
        cfn.render(r)
        for st in sts
        if cfn.is_allow(st) and any(a.startswith("secretsmanager:") for a in cfn.as_list(st["Action"]))
        for r in cfn.as_list(st["Resource"])
    ]
    assert len(secrets) == 1 and "HfToken" in secrets[0], secrets
    # The SSM Denies and the GpuInstanceRole's writes: tests/test_iam_least_privilege.py


def _desktop_search_policy(asm):
    return [
        r
        for lid, r in asm.resources("PhysicalAiAutoDesktop", "AWS::IAM::ManagedPolicy").items()
        if lid.startswith("DesktopSearchReadPolicy")
    ]


def test_desktop_search_read_is_read_only_and_gated(full_asm):
    """The read needs -c search=true and -c dataLakeRead=true. No gate, or dataLakeRead alone:
    tests/test_iam_least_privilege.py test_desktop_reads_data_lake_clips_with_data_lake_read_alone."""
    assert not _desktop_search_policy(cfn.synth({"search": "true"}))
    (pol,) = _desktop_search_policy(full_asm)
    sts = pol["Properties"]["PolicyDocument"]["Statement"]
    assert sorted(a for st in sts for a in cfn.as_list(st["Action"])) == [
        "kms:Decrypt",
        "s3:GetObject",
        "s3:GetObject",
        "s3:ListBucket",
    ]
    # full_asm has -c anonymise: the clips statement carries the tag condition, the result prefixes (class none) do not
    gets = {st["Sid"]: st for st in sts if st["Action"] == "s3:GetObject"}
    assert set(gets) == {"ReadSearchResults", "ReadSearchClips"}
    assert "Condition" not in gets["ReadSearchResults"] and "Condition" in gets["ReadSearchClips"]
    results = [cfn.render(r) for r in cfn.as_list(gets["ReadSearchResults"]["Resource"])]
    clips = [cfn.render(r) for r in cfn.as_list(gets["ReadSearchClips"]["Resource"])]
    assert sorted(g.rsplit("}/", 1)[1] for g in results) == ["runs/stage=search-query/*"]
    assert [g.rsplit("}/", 1)[1] for g in clips] == ["clips/*"]
    both = ["clips/*", "runs/stage=search-query/*"]
    lst = next(st for st in sts if st["Action"] == "s3:ListBucket")
    assert sorted(lst["Condition"]["StringLike"]["s3:prefix"]) == both
    kms = next(st for st in sts if st["Action"] == "kms:Decrypt")
    assert "kms:ViaService" in kms["Condition"]["StringEquals"]
    # no launch / PassRole / OpenSearch permission for the search from the desktop (operator only)
    desk = cfn.statements_for_role(full_asm, "PhysicalAiAutoDesktop", "DesktopInstanceRole")
    assert not [a for a in cfn.allowed_actions(desk) if a.startswith(("es:", "aoss:"))]
    assert "searchembedlaunchtemplateid" not in json.dumps(desk).lower()

"""scripts/route_b_scene.py: the scene of a route b scenario for AlpaSim's world-model renderers
(docs/design/generative-simulation.md D49). Offline: made-up runs (the straight_2lane map, a cut-in, 12 small frames).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

import cfn
from helpers import SETTINGS_ENV, load_module, pins_env, run_bash, write_exe
from stacks import layout as L
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
RB = load_module("route_b_scene", ROOT / "scripts/route_b_scene.py")
SC = load_module("route_b_omnidreams_scene", ROOT / "scripts/omnidreams_renderer/scene.py")
RM = load_module("route_b_run_manifest", ROOT / "scripts/lineage/run_manifest.py")
# after the stubs: this Python (python3), then the system's tools
PATH = f"{Path(sys.executable).parent}:/usr/bin:/bin:/usr/sbin:/sbin"
XODR = (ROOT / "scripts/openscenario_examples/straight_2lane.xodr").read_bytes()  # lanes -1, -2 of 3.5 m, y < 0
AUTO, WSM, SCN = "01mcc5rm000000000000000021", "01mcc5rm000000000000000022", "01mcc5rm000000000000000023"
XOSC_SHA = hashlib.sha256(b"a made-up scenario.xosc").hexdigest()
CLIP = f"scenario-cut_in-{XOSC_SHA[:12]}"
CAM = "camera_front_wide_120fov"
UID = f"{CAM}@{CLIP}"
DIMS = [4.6, 1.9, 1.5]
# front-wide intrinsic of an RDS-HQ write (hyperion8.json): cx, cy, w0, h0, backward polynomial, is_bw_poly, cde
INTRINSIC = [954.6203615, 550.5457155, 1924, 1084, 0.0, 0.001078317291103304, -7.45527195533668e-09,
             4.317427665379016e-11, -1.2399056323222736e-14, 0.0, 1, 1.0, 0, 0]  # fmt: skip
CV_TO_FLU = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # OpenCV camera axes in vehicle FLU
TIMES = [4_150_000 + round(k * 1e6 / 30) for k in range(12)]  # the WSM run's frame times (30 Hz)
# the scene starts at 3.5 s, the last track time (50 ms steps) at or before the first frame less 0.63 s (LEAD_US)
SHIFT = 3_500_000
SIM_FRAME, SIM_STEP = (832, 480), 399_996  # stages.SIM_AUTO_FRAME, SIM_AUTO_CONTROL_STEP_US


def _mount(yaw: float, x: float, y: float, z: float) -> np.ndarray:
    """A camera on the vehicle: OpenCV axes, turned by yaw about the vehicle's up axis."""
    c, s = math.cos(yaw), math.sin(yaw)
    t = np.eye(4)
    t[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ CV_TO_FLU
    t[:3, 3] = [x, y, z]
    return t


def _npy(a) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(a, dtype=np.float64))
    return buf.getvalue()


def _tar(path: Path, name: str, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as t:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))


def _runs(tmp: Path, camera_yaw: float = 0.0, times: list[int] = TIMES) -> dict[str, Path]:
    """The three runs and the decoded frames. The Ego drives 15 m/s in lane -2 from x = 50 m, a Cutter 12 m/s in lane
    -1 from x = 90 m."""
    d = {k: tmp / k for k in ("auto", "wsm", "scenario", "frames")}
    for p in d.values():
        p.mkdir(parents=True)
    (d["auto"] / "run.json").write_text(json.dumps({
        "run_id": AUTO, "status": "SUCCEEDED", "finished": "2026-01-02T03:04:05Z",
        "params": {"mode": "auto", "wsm_run": WSM, "scenario_run": SCN, "scenario_clip": CLIP,
                   "views": "front_wide,cross_left", "presets": "clear_day,rain"},
        "code": {"components": [{"name": "cosmos-framework", "git_sha": "made-up-commit"}]},
    }))  # fmt: skip
    view = {"width": 1280, "height": 720, "fps": 30.0, "frames": len(times)}
    (d["auto"] / "summary.json").write_text(json.dumps({"samples": [
        {"preset": "rain", "views": {CAM: {**view, "frames": 3}}}, {"preset": "clear_day", "views": {CAM: view}},
    ]}))  # fmt: skip
    (d["wsm"] / "run.json").write_text(json.dumps({
        "run_id": WSM, "status": "SUCCEEDED",
        "params": {"mode": "wsm", "views": "front_wide", "scenario_run": SCN, "scenario_clip": CLIP},
    }))  # fmt: skip
    (d["wsm"] / "timeline.json").write_text(json.dumps({"fps": 30, "ref_camera": CAM, "times_us": times}))
    v0 = np.eye(4)  # the WSM poses of frame 0: the vehicle in the world, and the camera on it
    v0[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    v0[:3, 3] = [3.0, 4.0, 0.0]
    rds = d["wsm"] / "rds-hq"
    _tar(rds / f"ftheta_intrinsic/{CLIP}.tar", f"{CLIP}.ftheta_intrinsic.{CAM}.npy", _npy(INTRINSIC))
    _tar(rds / f"pose/{CLIP}.tar", f"{CLIP}.000000.pose.{CAM}.npy", _npy(v0 @ _mount(camera_yaw, 1.7, 0.0, 1.4)))
    _tar(rds / f"vehicle_pose/{CLIP}.tar", f"{CLIP}.000000.vehicle_pose.npy", _npy(v0))
    (d["scenario"] / "input").mkdir()
    (d["scenario"] / "preview").mkdir()
    (d["scenario"] / "input/map.xodr").write_bytes(XODR)
    scenario = {"schema": 1, "name": "cut_in", "route": "b",
                "sha256": {"xosc": XOSC_SHA, "xodr": hashlib.sha256(XODR).hexdigest()}}  # fmt: skip
    (d["scenario"] / "input/scenario.json").write_text(json.dumps(scenario))
    t = [round(i * 0.05, 6) for i in range(282)]  # 0-14.05 s
    ego = [[50 + 15 * s, -5.25, 0.0, 0.0, 15.0] for s in t]
    tracks = {
        "schema": 1,
        "dt_s": 0.05,
        "entities": {"Ego": {"type": "car", "dims": DIMS, "role": "ego"},
                     "Cutter": {"type": "car", "dims": DIMS, "role": "actor"}},
        "t": t,
        "poses": {"Ego": ego, "Cutter": [[90 + 12 * s, -1.75, 0.0, 0.0, 12.0] for s in t]},
        "ego_path": ego,
    }  # fmt: skip
    (d["scenario"] / "preview/tracks.json").write_text(json.dumps(tracks))
    for k in range(len(times)):  # FFmpeg's names (%06d.jpg)
        buf = io.BytesIO()
        Image.new("RGB", (1280, 720), (40 + 10 * k, 90, 140)).save(buf, "JPEG")
        (d["frames"] / f"{k + 1:06d}.jpg").write_bytes(buf.getvalue())
    (tmp / "front.mp4").write_bytes(b"a made-up video")
    return d


def _args(tmp: Path, d: dict[str, Path], out: str = "scene.usdz") -> list[str]:
    return ["build", "--auto", str(d["auto"]), "--wsm", str(d["wsm"]), "--scenario", str(d["scenario"]),
            "--video", str(tmp / "front.mp4"), "--frames", str(d["frames"]), "--out", str(tmp / out),
            "--record", str(tmp / (out + ".json"))]  # fmt: skip


def _build(tmp: Path, d: dict[str, Path], out: str = "scene.usdz") -> Path:
    assert RB.main(_args(tmp, d, out)) == 0
    return tmp / out


def test_the_scene_has_the_members_and_values_that_the_own_scene_path_reads(tmp_path, capsys):
    """The own-scene steps read metadata.yaml line by line. The rig is the Ego's rear axle, 1.5 m behind the box
    centre. The same inputs give the same bytes."""
    d = _runs(tmp_path)
    usdz = _build(tmp_path, d)
    printed = capsys.readouterr().out.splitlines()
    assert {"param scene_source route_b", "param transfer_auto_preset clear_day", f"param wsm_run {WSM}"} <= set(
        printed
    )
    z = zipfile.ZipFile(usdz)
    names = z.namelist()
    frames = [f"frames/{CAM}/{t - SHIFT}.jpeg" for t in TIMES]
    assert names == ["metadata.yaml", "rig_trajectories.json", "sequence_tracks.json", *frames, "map.xodr"]
    assert all(i.compress_type == zipfile.ZIP_STORED and i.date_time == (1980, 1, 1, 0, 0, 0) for i in z.infolist())
    meta_text = z.read("metadata.yaml").decode()
    meta = yaml.safe_load(meta_text)
    assert meta["scene_id"] == f"{CLIP}-{AUTO}" and meta["time_range"] == {"start": 0, "end": 14_050_000 - SHIFT}
    assert meta["sensors"] == {"camera_ids": [CAM], "lidar_ids": []} and meta["training_date"] == "2026-01-02"
    assert {"uuid", "version_string", "dataset_hash", "is_resumable", "logger"} <= set(meta)
    lines = meta_text.splitlines()  # own_scene.sh: scene_id at column 0, then the start under time_range:
    i = lines.index("time_range:")
    assert next(x.split(":")[1].strip() for x in lines[i + 1 : i + 3] if x.strip().startswith("start:")) == "0"
    assert next(x.split(":", 1)[1].strip() for x in lines if x.startswith("scene_id:")) == f"{CLIP}-{AUTO}"
    rig = json.loads(z.read("rig_trajectories.json"))
    (traj,) = rig["rig_trajectories"]
    assert traj["sequence_id"] == CLIP and traj["T_rig_world_timestamps_us"][:2] == [0, 50_000]
    for t, m in zip(traj["T_rig_world_timestamps_us"], traj["T_rig_worlds"]):
        assert [m[0][3], m[1][3], m[2][3]] == pytest.approx([50 + 15 * (t + SHIFT) / 1e6 - 1.5, -5.25, 0.0])
    assert traj["rig_bbox"] == {"centroid": [1.5, 0.0, 0.75], "dim": DIMS, "rot": [0, 0, 0]}
    assert traj["cameras_frame_timestamps_us"] == {UID: [[t - SHIFT, t - SHIFT] for t in TIMES]}
    assert rig["T_world_base"] == np.eye(4).tolist() and rig["world_to_nre"] == {"matrix": np.eye(4).tolist()}
    cal = rig["camera_calibrations"][UID]
    assert cal["logical_sensor_name"] == CAM
    assert np.allclose(cal["T_sensor_rig"], _mount(0.0, 1.7, 0.0, 1.4))  # inv(vehicle pose) @ camera pose
    p = cal["camera_model"]["parameters"]
    assert p["resolution"] == [1280, 720] and p["reference_poly"] == "PIXELDIST_TO_ANGLE"
    # 1924x1084 resized to 1280x720: the pixel centres scale about the frame's corner, rho by 720 / 1084
    assert p["principal_point"] == pytest.approx([634.9231095218295, 365.5082243173432], abs=1e-9)
    assert p["pixeldist_to_angle_poly"] == pytest.approx(
        [0.0, 0.0016234665882721966, -1.6898846533082748e-08, 1.4733822291136863e-10, -6.370533090206692e-14, 0.0],
        rel=1e-12,
    )
    assert p["linear_cde"] == pytest.approx([1.0016170016170016, 0.0, 0.0]) and p["angle_to_pixeldist_poly"] == []
    assert p["max_angle"] == pytest.approx(1.233301335837486, rel=1e-12)
    (seq,) = json.loads(z.read("sequence_tracks.json")).values()
    tracks = seq["tracks_data"]
    assert (tracks["tracks_id"], tracks["tracks_label_class"], tracks["tracks_flags"]) == (
        ["Cutter"],
        ["car"],
        ["CONTROLLABLE"],
    )
    assert tracks["tracks_timestamps_us"] == [traj["T_rig_world_timestamps_us"]]
    assert tracks["tracks_poses"][0][0] == pytest.approx([90 + 12 * 3.5, -1.75, 0.75, 0.0, 0.0, 0.0, 1.0])
    assert seq["cuboidtracks_data"]["cuboids_dims"] == [DIMS] and z.read("map.xodr") == XODR
    record = json.loads((tmp_path / "scene.usdz.json").read_text())
    assert (record["transfer_auto_run"], record["wsm_run"], record["scenario_run"], record["preset"]) == (
        AUTO,
        WSM,
        SCN,
        "clear_day",
    )
    assert record["time_shift_us"] == SHIFT and record["frames"]["first_us"] == TIMES[0] - SHIFT
    assert record["usdz_sha256"] == hashlib.sha256(usdz.read_bytes()).hexdigest()
    again = _build(tmp_path, d, "again.usdz")
    assert again.read_bytes() == usdz.read_bytes()


def _prepared(tmp: Path, usdz: Path, renderer: str) -> tuple[Path, int]:
    """prepare_own_scene (scripts/own_scene.sh) on the built scene in a fake S3: the run's copy and rollout start."""
    stub, s3, out = tmp / "own-stub", tmp / "own-s3", tmp / "own"
    stub.mkdir()
    (s3 / "scene").mkdir(parents=True)
    shutil.copy(usdz, s3 / "scene/scene.usdz")
    write_exe(stub, "aws", '[ "$1 $2" = "s3 cp" ] || exit 2\ncp "$FAKE_S3/${3#s3://b/}" "$4"\n')
    r = run_bash(
        '. "$1"; phase() { echo "[PHASE] $*"; }\n'
        'prepare_own_scene s3://b/scene/scene.usdz "$2" || exit 1\necho "START=$START_OFFSET_US"\n',
        ROOT / "scripts/own_scene.sh",
        out,
        capture_output=True,
        text=True,
        timeout=60,
        env={**SETTINGS_ENV, "PATH": f"{stub}:{PATH}", "FAKE_S3": str(s3), "RENDERER": renderer},
    )
    assert r.returncode == 0, r.stdout + r.stderr
    return out / "scene.usdz", int(r.stdout.rsplit("START=", 1)[1].split()[0])


@pytest.mark.parametrize(
    "renderer, frame, step",
    [("omnidreams", None, None), ("sim-auto", SIM_FRAME, SIM_STEP)],
    ids=["omnidreams", "sim-auto"],
)
def test_one_scene_converts_for_both_world_model_renderers(tmp_path, renderer, frame, step):
    """The own-scene steps add the flat ground and keep map.xodr, and scene.py converts that copy."""
    usdz, start = _prepared(tmp_path, _build(tmp_path, _runs(tmp_path)), renderer)
    assert start == RB.map_check.OWN_SCENE_START_OFFSET_US and "mesh_ground.ply" in zipfile.ZipFile(usdz).namelist()
    (tmp_path / "proxy").mkdir()
    record, warnings = SC.convert(usdz, CAM, start, None, None, tmp_path / "proxy", frame, step)
    assert record["first_frame"]["frame_end_us"] == TIMES[0] - SHIFT and record["first_frame"]["source"] == "usdz"
    assert record["camera"]["fit"]["max_px"] < SC.FIT_LIMIT_PX, warnings
    assert record["map"]["source"] == "map.xodr" and record["map"]["road_boundaries"] and record["map"]["lane_lines"]
    assert not [w for w in warnings if "fit" in w or "map" in w], warnings


@pytest.mark.parametrize(
    "first_us, shift, frame",
    [(4_180_000, 3_550_000, 0), (300_000, 0, 10)],
    ids=["first-frame-at-the-start", "window-before-0.6-s"],
)
def test_the_default_start_is_the_first_frame_of_the_video(tmp_path, first_us, shift, frame):
    """The scene starts at the last track time at or before 0.6 s and one shutter ahead of the first frame, or at the
    scenario's start. An earlier video gives the first frame that opens at or after 0.6 s."""
    times = [first_us + round(k * 1e6 / 30) for k in range(12)]
    built = _build(tmp_path, _runs(tmp_path, times=times))
    assert json.loads((tmp_path / "scene.usdz.json").read_text())["time_shift_us"] == shift
    usdz, start = _prepared(tmp_path, built, "sim-auto")
    (tmp_path / "proxy").mkdir()
    record, _ = SC.convert(usdz, CAM, start, None, None, tmp_path / "proxy", SIM_FRAME, SIM_STEP)
    first = record["first_frame"]
    assert first["frame_end_us"] == times[frame] - shift
    assert (first["frame_start_us"] == record["start"]["rig_start_us"] == start) == (frame == 0), (first, start)


@pytest.mark.parametrize("h0, height", [(1208, 480), (1142, 720)])
def test_the_camera_takes_a_frame_height_that_the_float_ratio_misses_by_a_hair(h0, height):
    """For these sizes, h0 * (height / h0) is just under height in floats."""
    assert int(h0 * (height / h0)) == height - 1  # the case that a truncated height would refuse
    cam = RB.rescale([*INTRINSIC[:2], 1920, h0, *INTRINSIC[4:]], SIM_FRAME[0], height)
    assert cam["resolution"] == [SIM_FRAME[0], height]
    assert cam["rescale"]["w1"] * cam["rescale"]["s"] == pytest.approx(SIM_FRAME[0], rel=1e-12)


def _ray(cam: dict, u: float, v: float) -> tuple[float, float]:
    """F-theta pixel -> ray (angle from the optical axis, azimuth). Pixel centres are whole numbers. The linear term is
    [[c, d], [e, 1]]."""
    (cx, cy), (c, d, e) = cam["principal_point"], cam["linear_cde"]
    du, dv, det = u - cx, v - cy, c - d * e
    x, y = (du - d * dv) / det, (c * dv - e * du) / det
    return float(np.polynomial.polynomial.polyval(math.hypot(x, y), cam["pixeldist_to_angle_poly"])), math.atan2(y, x)


def _pixel(cam: dict, angle: float, azimuth: float) -> tuple[float, float]:
    """F-theta ray -> pixel. Bisection inverts the backward polynomial, which rises up to the frame's diagonal."""
    (cx, cy), (c, d, e), poly = cam["principal_point"], cam["linear_cde"], cam["pixeldist_to_angle_poly"]
    lo, hi = 0.0, math.hypot(*cam["resolution"])
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.polynomial.polynomial.polyval(mid, poly) < angle else (lo, mid)
    x, y = lo * math.cos(azimuth), lo * math.sin(azimuth)
    return cx + c * x + d * y, cy + e * x + y


@pytest.mark.parametrize(
    "size", [(1280, 720), (3848, 2168), (832, 480), (2560, 1084)], ids=["down", "up", "down-not-uniform", "wider"]
)
def test_the_rescaled_camera_sees_each_ray_at_the_same_place_of_the_frame(size):
    """The place is relative, (u + 1/2) / width. The tolerance is 1.5 pixels and 3 mrad: a resize to whole pixels
    moves the edges up to a pixel and the pixel centres half a pixel."""
    w0, h0 = INTRINSIC[2], INTRINSIC[3]
    src = {"resolution": [w0, h0], "principal_point": INTRINSIC[:2], "pixeldist_to_angle_poly": INTRINSIC[4:10],
           "linear_cde": INTRINSIC[11:14]}  # fmt: skip
    cam = RB.rescale(INTRINSIC, *size)
    assert cam["resolution"] == list(size)
    kx, ky = size[0] / w0, size[1] / h0
    for u in np.linspace(-0.5, w0 - 0.5, 9):
        for v in np.linspace(-0.5, h0 - 0.5, 5):
            ray, place = _ray(src, u, v), ((u + 0.5) * kx - 0.5, (v + 0.5) * ky - 0.5)
            assert _pixel(cam, *ray) == pytest.approx(place, abs=1.5), (u, v)
            back = _pixel(src, *_ray(cam, *place))  # the new camera's ray of that place, in the source frame
            assert ((back[0] + 0.5) * kx - 0.5, (back[1] + 0.5) * ky - 0.5) == pytest.approx(place, abs=1.5), (u, v)
    corner = max(_ray(src, x, y)[0] for x in (-0.5, w0 - 0.5) for y in (-0.5, h0 - 0.5))
    assert cam["max_angle"] == pytest.approx(corner, abs=3e-3)


def _no_scenario(d):
    doc = json.loads((d["auto"] / "run.json").read_text())
    del doc["params"]["scenario_run"]
    (d["auto"] / "run.json").write_text(json.dumps(doc))


def _other_scenario(d):
    doc = json.loads((d["wsm"] / "run.json").read_text())
    doc["params"]["scenario_run"] = "01mcc5rm000000000000000029"
    (d["wsm"] / "run.json").write_text(json.dumps(doc))


def _summary_frames(d):
    """summary.json says 11 frames: the check before the video download."""
    doc = json.loads((d["auto"] / "summary.json").read_text())
    doc["samples"][1]["views"][CAM]["frames"] = 11
    (d["auto"] / "summary.json").write_text(json.dumps(doc))


def _no_first_preset(d):
    """Only a rain sample whose video would fit, not the first preset (clear_day)."""
    doc = json.loads((d["auto"] / "summary.json").read_text())
    doc["samples"] = [{"preset": "rain", "views": doc["samples"][1]["views"]}]
    (d["auto"] / "summary.json").write_text(json.dumps(doc))


@pytest.mark.parametrize(
    "change, yaw, cause",
    [
        (_summary_frames, 0.0, f"the {CAM} video has 11 frames, its WSM run's timeline 12"),
        (_no_first_preset, 0.0, "summary.json: no sample of preset clear_day, the first preset of the run"),
        (lambda d: (d["frames"] / "000012.jpg").unlink(), 0.0, "the video gives 11 frames, its WSM run's timeline 12"),
        (
            lambda d: (d["scenario"] / "input/map.xodr").write_bytes(XODR + b"\n"),
            0.0,
            "is not the map of scenario.json",
        ),
        (_other_scenario, 0.0, f"the WSM run {WSM} renders scenario 01mcc5rm000000000000000029"),
        (_no_scenario, 0.0, "the run has no scenario (a Cosmos 3 (Nano Transfer-Auto) run of a PhysicalAI-AV clip)"),
        (lambda d: None, math.pi, "degrees away from the rig's forward axis: not a front camera"),
    ],
    ids=[
        "summary-frame-count",
        "no-first-preset",
        "decoded-frame-count",
        "map-sha256",
        "wsm-of-another-scenario",
        "physicalai-av",
        "backward-camera",
    ],
)
def test_the_converter_refuses_inputs_that_give_no_scene_with_the_cause(tmp_path, capsys, change, yaw, cause):
    d = _runs(tmp_path, yaw)
    change(d)
    assert RB.main(_args(tmp_path, d)) == 2
    assert cause in capsys.readouterr().err
    assert not (tmp_path / "scene.usdz").exists()


# fake S3: code/scripts/ is the checkout's scripts/ (fetch_verified.sh is FAKE_FETCH), the rest is FAKE_S3
_RB_AWS = r"""echo "$*" >> "$FAKE_LOG"
case "$1 $2" in
  "s3 cp")
    case "$3" in
      s3://gpu-bucket/code/scripts/fetch_verified.sh) cp "$FAKE_FETCH" "$4" ;;
      s3://gpu-bucket/code/scripts/*) cp "$FAKE_ROOT/scripts/${3#s3://gpu-bucket/code/scripts/}" "$4" ;;
      s3://gpu-bucket/*) cp "$FAKE_S3/${3#s3://gpu-bucket/}" "$4" ;;
      *) k="${4#s3://gpu-bucket/}"; mkdir -p "$(dirname "$FAKE_S3/$k")" && cp "$3" "$FAKE_S3/$k" ;;
    esac ;;
  "s3api list-objects-v2")
    p=""; while [ $# -gt 0 ]; do [ "$1" = --prefix ] && p="$2"; shift; done
    if [ -e "$FAKE_S3/$p" ]; then echo '{"Contents": [{"Key": "k"}]}'; else echo '{}'; fi ;;
  *) exit 2 ;;
esac
"""
# uv venv gives this test's Python (numpy, pillow, defusedxml). uv pip installs nothing.
_RB_UV = r"""case "$1" in
  venv) for d in "$@"; do :; done; mkdir -p "$d/bin" && printf '#!/bin/sh\nexec "%s" "$@"\n' "$FAKE_PY" > "$d/bin/python" \
    && chmod +x "$d/bin/python" ;;
  pip) ;;
  *) exit 2 ;;
esac
"""
# fetch_verified.sh with no download. Its FFmpeg logs its words and writes the decoded frames.
_RB_FETCH = 'install_uv() { :; }\ninstall_ffmpeg() { mkdir -p "$1" && cp "$FAKE_FFMPEG" "$1/ffmpeg"; }\n'
_RB_FFMPEG = 'echo "$*" >> "$FAKE_LOG.ffmpeg"\nfor a in "$@"; do out="$a"; done\ncp "$FAKE_FRAMES"/*.jpg "${out%/*}/"\n'


def test_the_runner_builds_the_scene_from_the_files_that_validate_checks(tmp_path):
    """The fake S3 holds only the files that Validate checks (stages.py transfer_auto_run_files). The three inputs let
    the lineage walk find the Transfer-Auto run as a cosmos3 parent of the AlpaSim run."""
    d = _runs(tmp_path / "in")
    s3, log, records, stub = tmp_path / "s3", tmp_path / "aws.log", tmp_path / "records", tmp_path / "stub"
    sim = L.run_prefix("alpasim", "01mcc5rm000000000000000024")
    auto = json.loads((d["auto"] / "run.json").read_text())
    local = {AUTO: d["auto"], WSM: d["wsm"], SCN: d["scenario"]}
    keys = set()
    for family, rid, name in [("cosmos3", AUTO, "run.json"), ("cosmos3", WSM, "run.json"),
                              *S.transfer_auto_run_files(AUTO, auto)]:  # fmt: skip
        key = L.run_prefix(family, rid) + name
        (s3 / key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(tmp_path / "in/front.mp4" if name.endswith(".mp4") else local[rid] / name, s3 / key)
        keys.add(key)
    stub.mkdir()
    write_exe(stub, "aws", _RB_AWS)
    write_exe(stub, "uv", _RB_UV)
    write_exe(stub, "timeout", 'shift; exec "$@"\n')  # timeout 20m <command>
    (tmp_path / "fetch_verified.sh").write_text(_RB_FETCH)
    ffmpeg = write_exe(tmp_path, "ffmpeg", _RB_FFMPEG, plain=True)  # the runner copies it into its own bin/
    pins = pins_env()
    r = run_bash(
        'phase() { echo "[PHASE] $*"; }\nrun_record() { printf "%s\\n" "$*" >> "$RECORDS"; }\n'
        '. "$1/scripts/run_paths.sh" && . "$1/scripts/alpasim_renderer.sh" || exit 9\n'
        'route_b_scene "$2" "$S3/scene/scene.usdz"\n',
        ROOT,
        AUTO,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        env={
            **SETTINGS_ENV,
            "PATH": f"{stub}:{PATH}",
            "HOME": str(tmp_path),
            "BUCKET": "gpu-bucket",
            "S3": f"s3://gpu-bucket/{sim}",
            "ROUTE_B_SCENE_DIR": str(tmp_path / "work"),
            **{k: pins[k] for k in ("PIN_NCORE_VENV_PIP", "PIN_MAP_TOOLS_PIP")},
            "FAKE_S3": str(s3),
            "FAKE_ROOT": str(ROOT),
            "FAKE_LOG": str(log),
            "FAKE_FETCH": str(tmp_path / "fetch_verified.sh"),
            "FAKE_FFMPEG": str(ffmpeg),
            "FAKE_FRAMES": str(d["frames"]),
            "FAKE_PY": sys.executable,
            "RECORDS": str(records),
        },
    )
    assert r.returncode == 0, r.stdout + r.stderr
    calls = log.read_text().splitlines()
    gets = sorted(
        c.split()[2].removeprefix("s3://gpu-bucket/") for c in calls if c.startswith("s3 cp s3://gpu-bucket/runs/")
    )
    assert gets == sorted(keys)
    code = {c.split()[2].removeprefix("s3://gpu-bucket/") for c in calls if c.startswith("s3 cp s3://gpu-bucket/code/")}
    # the converter's files are the keys that Validate checks (stages.py ROUTE_B_SCENE_FILES)
    assert code - {"code/scripts/fetch_verified.sh"} == set(S.ROUTE_B_SCENE_RUNNER_SCRIPTS)
    assert " -protocol_whitelist file -f mov,mp4,m4a,3gp,3g2,mj2 -i " in Path(f"{log}.ffmpeg").read_text()
    scene, record = s3 / sim / "scene/scene.usdz", json.loads((s3 / sim / "route-b-scene.json").read_text())
    assert record["usdz_sha256"] == hashlib.sha256(scene.read_bytes()).hexdigest()
    rows = [line.split() for line in records.read_text().splitlines()]
    assert {row[2]: RM.parent_of(row[1])[:2] for row in rows if row[0] == "input"} == {
        "transfer_auto": ("cosmos3", AUTO),
        "wsm": ("cosmos3", WSM),
        "scenario": ("scenario", SCN),
    }
    assert ["param", "scene_source", "route_b"] in rows

"""scripts/cosmos3/sequence_rds_hq.py: an NCore sequence and its map -> the RDS-HQ inputs of a WSM run. Fakes of the
NCore SDK's reads; rds_hq_write.build_clip checks the result (docs/design/cosmos3.md D6)."""

from __future__ import annotations

import json

import numpy as np
import pytest

import cfn
from helpers import load_module

ROOT = cfn.REPO_ROOT
SEQ = load_module("sequence_rds_hq", ROOT / "scripts/cosmos3/sequence_rds_hq.py")
RDS = load_module("rds_hq_write_seq", ROOT / "scripts/cosmos3/rds_hq_write.py")
XODR = (ROOT / "scripts/openscenario_examples/straight_2lane.xodr").read_bytes()  # lanes -1, -2 of 3.5 m, y < 0
CAMS = ["camera_front_wide_120fov", "camera_cross_left_120fov"]
INTRINSIC = [960.0, 540.0, 1924, 1084, 0.0, 1e-3, 0.0, 0.0, 0.0, 0.0, 1, 1.0, 0, 0]
CV_TO_FLU = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
FRAMES_US = [1_000_000 + 50_000 * i for i in range(301)]  # a 20 fps camera from 1 s to 16 s


def _mount(x, z):
    T = np.eye(4)
    T[:3, :3] = CV_TO_FLU
    T[:3, 3] = [x, 0.0, z]
    return T


def _pose(x, y, yaw=0.0, z=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    return T


def _inputs(tmp_path, y=-5.25, start=2.0, xodr=XODR, z=0.0):
    """The rig at 10 m/s along x from x = 50 m, z over the road. A car 30 m ahead in the left lane, its boxes in
    frame 0's frame as read_sequence gives them."""
    times = SEQ.grid(FRAMES_US, start)
    rig_world = np.stack([_pose(50 + 10 * (t - times[0]) / 1e6, y, z=z) for t in times])
    car = {"label": "automobile", "t": times, "boxes": [[30 + 0.0 * i, 3.5, 0.75, 4.6, 1.9, 1.5, 0.0] for i in times]}
    rig = tmp_path / "hyperion8.json"
    rig.write_text(
        json.dumps({c: {"ftheta_intrinsics": INTRINSIC, "camera_to_vehicle": _mount(1.7, 1.4).tolist()} for c in CAMS})
    )
    (tmp_path / "map.xodr").write_bytes(xodr)
    return times, rig_world, {"car-1": car}, tmp_path / "map.xodr", rig


def test_a_sequence_on_its_map_passes_build_clip_with_the_virtual_rig(tmp_path):
    """The map lies at frame 0 with no anchor offset: it is in the sequence's world frame."""
    times, rig_world, tracks, xodr, rig = _inputs(tmp_path)
    out = tmp_path / "out"
    scene = SEQ.build("drive-a 0001", times, rig_world, tracks, xodr, rig, CAMS, 2.0, out, "camera_front_wide_120fov")
    assert times[0] == 3_000_000 and len(times) == 298
    assert SEQ.CLIP_RE.fullmatch(scene["clip"]) and scene["clip"].startswith("sequence-drive-a-0001-")
    alignment = json.loads((out / "map-alignment.json").read_text())
    assert alignment["ok"] and alignment["map_fit"]["off_lane_frames"] == 0
    assert alignment["map_fit"]["max_height_gap_m"] == 0.0
    clip = RDS.build_clip(out / "scene", out / "map", alignment)
    assert clip["clip_id"] == scene["clip"] and RDS.CLIP_ID.fullmatch(clip["clip_id"])
    assert clip["frames"] == len(clip["objects"]) == 297
    assert all(set(f) == {"car-1"} for f in clip["objects"]) and clip["objects"][0]["car-1"]["object_type"] == "Car"
    v2w = clip["vehicle_to_world"]
    assert np.allclose(v2w[0], np.eye(4)) and np.allclose(v2w[-1][:3, 3], [99.0, 0.0, 0.0])
    assert np.allclose(clip["camera_poses"]["camera_front_wide_120fov"][0], _mount(1.7, 1.4))
    # the rig in lane -2 (y = -5.25): the road edges 1.75 m right, 5.25 m left
    ys = sorted(
        round(float(np.mean(np.asarray(lab["labelData"]["shape3d"]["polyline3d"]["vertices"])[:, 1])), 3)
        for lab in clip["layers"]["3d_road_boundaries"]["labels"]
    )
    assert ys == [-1.75, 5.25]
    assert clip["map_anchor"]["anchor_residual_m"]["max"] < 1e-6
    assert json.loads((out / "scene/timeline.json").read_text())["source"] == "sequence"


def test_a_map_of_another_frame_or_a_window_off_its_lanes_stops(tmp_path):
    """It stops before any GPU work and names the first frame off the lanes."""
    times, rig_world, tracks, xodr, rig = _inputs(tmp_path, y=4.0)  # left of the reference line: no lane there
    with pytest.raises(SEQ.InputError, match="on no driving lane of the map in 298 of 298 frames") as e:
        SEQ.build(
            "drive-a", times, rig_world, tracks, xodr, rig, CAMS, 2.0, tmp_path / "out", "camera_front_wide_120fov"
        )
    assert e.value.report["first_off_lane_s"] == 0.0
    short = XODR.replace(b'length="500"', b'length="70"')  # the road ends 10 m into the window (x = 70 m)
    times, rig_world, tracks, xodr, rig = _inputs(tmp_path, xodr=short)
    with pytest.raises(SEQ.InputError, match=r"in \d+ of 298 frames \(the first at \+2\.0") as e:
        SEQ.build(
            "drive-a", times, rig_world, tracks, xodr, rig, CAMS, 2.0, tmp_path / "out", "camera_front_wide_120fov"
        )
    # no elevationProfile (z = 0), the world origin 35 m below the road: the road would be drawn 35 m below the ego
    times, rig_world, tracks, xodr, rig = _inputs(tmp_path, z=35.0)
    with pytest.raises(SEQ.InputError, match="the rig is 35.00 m above the road of its lane") as e:
        SEQ.build(
            "drive-a", times, rig_world, tracks, xodr, rig, CAMS, 2.0, tmp_path / "out", "camera_front_wide_120fov"
        )
    assert e.value.report["off_lane_frames"] == 0 and e.value.report["max_height_gap_m"] == 35.0


def test_the_window_must_fit_in_the_sequence_and_main_records_why_it_stops(tmp_path, monkeypatch, capsys):
    with pytest.raises(SEQ.InputError, match="15.00 s of frames: a start of 6 s"):
        SEQ.grid(FRAMES_US, 6.0)
    assert SEQ.grid(FRAMES_US, 5.0)[-1] <= FRAMES_US[-1]

    def no_window(meta, start):
        SEQ.grid(FRAMES_US, start)

    monkeypatch.setattr(SEQ, "read_sequence", no_window)
    out = tmp_path / "out"
    argv = ["--meta", "m.json", "--map", "map.xodr", "--rig", "r.json", "--cameras", ",".join(CAMS), "--out", str(out)]
    assert SEQ.main([*argv, "--start", "9"]) == 1
    doc = json.loads((out / "map-alignment.json").read_text())
    assert doc["ok"] is False and "a start of 9 s" in doc["error"]
    assert SEQ.main([*argv, "--start", "-1"]) == 1 and "--start -1: 0 to 3600" in capsys.readouterr().err

    def no_store(meta, start):  # the NCore SDK without a component store
        raise RuntimeError("no component store")

    monkeypatch.setattr(SEQ, "read_sequence", no_store)
    assert SEQ.main([*argv, "--start", "0"]) == 1
    doc = json.loads((out / "map-alignment.json").read_text())
    assert doc["ok"] is False and "no component store" in doc["error"]

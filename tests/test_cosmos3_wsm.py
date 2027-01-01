"""The World Scenario Map control inputs and the renderer step's own parts. No ncore, GPU, Hugging Face, renderer or
AWS (docs/design/cosmos3.md D6).
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import subprocess
import sys
import tomllib
import zipfile

import numpy as np
import pytest

import cfn
from helpers import code_only, load_module, run_python, script_default, update_json
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
W = load_module("wsm_scene", ROOT / "scripts/cosmos3/wsm_scene.py")
U = load_module("usdz_map", ROOT / "scripts/cosmos3/usdz_map.py")


def _pose(x, y, yaw, z=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]])


def _drive(n=W.POSES + 120):
    """A curving ego drive at 30 Hz: times (us) and rig -> world poses."""
    times = [round(i * 1e6 / W.FPS) for i in range(n)]
    return times, np.stack([_pose(10 + 0.5 * i, 3 + 0.002 * i * i, 0.3 + 0.004 * i) for i in range(n)])


def test_frame_zero_is_the_identity_and_cameras_compose_with_it():
    _, rig = _drive()
    v2w = W.relative_to_first(rig)
    assert np.allclose(v2w[0], np.eye(4)) and np.allclose(rig[0] @ v2w, rig)
    cam_to_rig = _pose(1.5, 0.2, 0.1, 1.4)
    c2w = W.camera_to_frame0(rig[0], rig @ cam_to_rig)
    assert np.allclose(c2w, v2w @ cam_to_rig)  # vehicle_to_world @ camera_to_vehicle


def test_ftheta_packing_order_padding_and_refusal():
    got = W.pack_ftheta([960.5, 540.25], [1920, 1080], [0.0, 1000.0, 2.0], False, [1.0, 0.0, 0.0])
    assert got == [960.5, 540.25, 1920.0, 1080.0, 0.0, 1000.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert len(W.pack_ftheta([1, 2], [3, 4], [0.0] * 6, True)) == 11
    with pytest.raises(ValueError, match="7 coefficients"):
        W.pack_ftheta([1, 2], [3, 4], [0.0] * 7, False)


def test_classes_follow_rds_hq_and_unknown_ones_are_counted_not_invented():
    assert [
        W.rds_class(c) for c in ("automobile", "bus", "heavy_truck", "person", "rider", "animal", "protruding_object")
    ] == ["Car", "Truck", "Truck", "Pedestrian", "Cyclist", "Others", "Others"]
    assert W.rds_class("barrier") is None and W.rds_class("traffic_cone") is None and W.rds_class("hovercraft") is None
    s = W.class_summary(["bus", "automobile", "automobile", "traffic_cone", "hovercraft"])
    assert s == {"counts": {"Car": 2, "Truck": 1}, "dropped": {"traffic_cone": 1}, "unmapped": {"hovercraft": 1}}


def test_tracks_interpolate_onto_the_grid_only_inside_their_span():
    """10 Hz labels onto the 30 Hz grid: linear centre, shortest-arc yaw across +-pi."""
    obs_t = [1_100_000, 1_000_000, 1_200_000]  # unsorted
    boxes = [[1, 0, 0, 4, 2, 1.5, -3.1], [0, 0, 0, 4, 2, 1.5, 3.1], [2, 0, 0, 4, 2, 1.5, -2.9]]
    grid = [950_000 + round(i * 1e6 / 30) for i in range(12)]
    rec = dict(W.interpolate_track(obs_t, boxes, grid))
    inside = [i for i, g in enumerate(grid) if 1_000_000 <= g <= 1_200_000]
    assert sorted(rec) == inside
    i = inside[1]
    f = (grid[i] - 1_000_000) / 100_000
    assert rec[i][0] == pytest.approx(f)
    assert abs(abs(rec[i][6]) - math.pi) < 0.1, "yaw goes through pi, not through 0"


def test_map_anchor_places_the_map_and_stops_on_another_drive_or_time_base():
    times, full = _drive()
    ct, clip = times[31 : 31 + W.POSES], full[31 : 31 + W.POSES]  # off the 10 Hz samples below
    G = _pose(-500.0, 1200.0, 1.1, 3.0)  # the USDZ world: the same drive, rigidly moved, sampled at 10 Hz
    ut, usdz = times[::3], G @ full[::3]
    r = W.anchor(ct, clip, ut, usdz)
    assert r["anchor_residual_m"]["max"] < 0.05 and r["identity_residual_m"]["max"] > 100
    m_clip = np.array([25.0, -4.0, 0.5, 1.0])  # in the clip's world
    assert np.allclose(np.array(r["world_to_frame0"]) @ (G @ m_clip), np.linalg.inv(clip[0]) @ m_clip, atol=0.02)
    # the map's times are those of the recording: it counts from its first pose
    a = W.anchor(ct, clip, [t + 11_589_370_000 for t in ut], usdz)
    assert a["map_time_offset_us"] == 11_589_370_000 and r["map_time_offset_us"] == 0
    assert np.allclose(a["world_to_frame0"], r["world_to_frame0"])
    scaled = usdz.copy()
    scaled[:, :3, 3] *= 1.1
    for t, p, why in (
        (ut, scaled, "differ by"),
        ([t + 300_000 for t in ut], usdz, "differ by"),
        ([t + 5_000_000 for t in ut], usdz, "outside the USDZ rig trajectory"),
        ([t + 11_589_370_000 for t in ut], scaled, "differ by"),
        ([t + 11_589_370_000 for t in ut[:20]], usdz[:20], "outside the USDZ rig trajectory"),
    ):
        with pytest.raises(W.AlignError, match=why) as e:
            W.anchor(ct, clip, t, p)
        assert e.value.report["max_m"] == W.MAP_ALIGN_MAX_M


def _usdz(entries: dict[str, bytes]) -> zipfile.ZipFile:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for name, data in entries.items():
            z.writestr(name, data)
    buf.seek(0)
    return zipfile.ZipFile(buf)


def test_usdz_entries_are_allowlisted_and_bounded(tmp_path, monkeypatch):
    zf = _usdz(
        {
            "clipgt/lanes.parquet": b"L",
            "rig_trajectories.json": b"{}",
            "meshes/scene.usdc": b"M",
            "../clipgt/evil.parquet": b"x",
            "/clipgt/abs.parquet": b"x",
            "clipgt/../up.parquet": b"x",
            "clipgt/sub/deep.parquet": b"x",
            "clipgt/.hidden.parquet": b"x",
        }
    )
    picked = U.map_entries(zf.infolist())
    assert sorted(i.filename for i in picked) == ["clipgt/lanes.parquet", "rig_trajectories.json"]
    rows = U.extract(zf, picked, tmp_path / "map")
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()) == [
        "map/clipgt/lanes.parquet",
        "map/rig_trajectories.json",
    ]
    assert all(re.fullmatch(r"[0-9a-f]{64}", sha) for _n, sha in rows)
    with pytest.raises(U.NoMap, match="no clipgt"):
        U.map_entries(_usdz({"rig_trajectories.json": b"{}", "meshes/scene.usdc": b"M"}).infolist())
    with monkeypatch.context() as mp:
        mp.setattr(U, "MAX_ENTRY_BYTES", 4)
        with pytest.raises(ValueError, match="larger than"):
            U.map_entries(_usdz({"clipgt/lanes.parquet": b"12345", "rig_trajectories.json": b"{}"}).infolist())
    # the extraction counts what it reads, not the zip index
    zf = _usdz({"clipgt/lanes.parquet": b"123", "rig_trajectories.json": b"{}"})
    picked = U.map_entries(zf.infolist())
    monkeypatch.setattr(U, "MAX_ENTRY_BYTES", 2)
    with pytest.raises(ValueError, match="expands beyond"):
        U.extract(zf, picked, tmp_path / "big")


def test_the_lambda_copies_agree_with_the_scene_module():
    """stages.py (the Lambda asset holds no scripts/) and the runner copy the window rules of wsm_scene.py."""
    assert (S.WSM_FRAMES, S.WSM_MAX_START_S) == (W.WSM_FRAMES, W.MAX_START_S)
    runner = (ROOT / "scripts/run_cosmos3.sh").read_text()
    assert f'[ "$NCORE_START_S" -le {W.MAX_START_S} ]' in runner
    assert re.search(rf'MAP_ALIGN_MAX_M="\$\{{MAP_ALIGN_MAX_M:-{W.MAP_ALIGN_MAX_M}\}}"', runner)


def test_the_desktop_starts_cosmos3_only_through_step_functions():
    """The framework and the renderer are third-party code under Cosmos3InstanceRole: no direct RunInstances or
    PassRole."""
    doc = json.dumps(cfn.synth({**cfn.ALL_FLAGS, "desktopTrigger": "true"}).templates["PhysicalAiAutoDesktop"]).lower()
    assert "cosmos3launchtemplateid" not in doc and "cosmos3instancerolearn" not in doc
    assert "pai-auto-stage-cosmos3-wsm" in doc and re.search(r"pai-auto-stage-cosmos3(?!-)", doc)
    assert "pai-auto-stage-cosmos3-auto" in doc


def test_align_writes_its_report_and_exits_3_when_the_map_does_not_line_up(tmp_path):
    """The runner's contract with align: map-alignment.json always (it is uploaded), exit 3 = stop."""
    n2r = load_module("ncore_to_rds_hq", ROOT / "scripts/cosmos3/ncore_to_rds_hq.py")
    times, full = _drive()
    scene = tmp_path / "scene"
    scene.mkdir()
    np.save(scene / "rig_world.npy", full[: W.POSES])
    (scene / "scene.json").write_text(json.dumps({"times_us": times[: W.POSES]}))
    other = full.copy()
    other[:, :3, 3] *= 1.1
    for name, poses, rc in (("same", full, 0), ("other", other, 3)):
        rig = tmp_path / f"{name}.json"
        rig.write_text(
            json.dumps({"rig_trajectories": [{"T_rig_world_timestamps_us": times, "T_rig_worlds": poses.tolist()}]})
        )
        out = tmp_path / f"{name}-alignment.json"
        assert n2r.main(["align", "--scene", str(scene), "--rig-trajectories", str(rig), "--out", str(out)]) == rc
        report = json.loads(out.read_text())
        assert report["ok"] is (rc == 0) and report["max_m"] == W.MAP_ALIGN_MAX_M
        assert ("error" in report) is (rc != 0)


# --- the renderer step: built against the upstream interface read at the pin ----------------------------------------
RDS = load_module("rds_hq_write", ROOT / "scripts/cosmos3/rds_hq_write.py")
WC = load_module("wsm_controls", ROOT / "scripts/cosmos3/wsm_controls.py")
# A stand-in for NVIDIA's rds_hq_io with its signatures at the pin. write_clip raises ValueError with problems.txt's
# message beside it. JSON members must be plain JSON (no numpy).
STUB_RDS_HQ_IO = """
import json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).parent
LAYERS = {"3d_lanelines", "3d_road_boundaries", "3d_crosswalks", "3d_wait_lines", "3d_poles", "3d_traffic_signs",
          "3d_road_markings", "3d_traffic_lights"}
def write_clip(root, clip_id, camera_poses, intrinsics, objects, layers, traffic_light_states, camera_type="ftheta", *,
               require_planar_polygons=False):
    if set(layers) != LAYERS:
        raise ValueError("Supply all eight map layers, including empty layers")
    if len(objects) != len(next(iter(camera_poses.values()))):
        raise ValueError("write_clip requires one object record per pose frame")
    if (HERE / "problems.txt").exists():
        raise ValueError((HERE / "problems.txt").read_text().strip())
    root = pathlib.Path(root)
    for name, value in (("pose", {c: np.asarray(p).tolist() for c, p in camera_poses.items()}),
                        (camera_type + "_intrinsic", {c: np.asarray(i).tolist() for c, i in intrinsics.items()}),
                        ("all_object_info", objects), ("3d_traffic_lights_lightnet_status", traffic_light_states),
                        *layers.items()):
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / (clip_id + ".json")).write_text(json.dumps(value, allow_nan=False))
    return {"clip_id": clip_id, "pose_frames": len(objects), "map_labels": {k: len(v["labels"]) for k, v in layers.items()}}
def write_archive(path, clip_id, members):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({clip_id + "." + k: np.asarray(v).tolist() for k, v in members.items()}))
"""
G = _pose(-500.0, 1200.0, 1.1, 3.0)  # the map's world: the clip's world rigidly moved
RIG0 = _pose(7.0, 3.0, 0.2)  # in the clip's world


def _parquet(path, column, rows, keys=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    data = {column: rows, **({"key": keys} if keys is not None else {})}
    pq.write_table(pa.table(data), path)


def _xyz(p):
    if np.ndim(p) == 2:
        return [_xyz(q) for q in p]
    return {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}


def _in_map(*pts):
    """Points at frame 0 in the map's world."""
    return [(G @ RIG0 @ [*p, 1.0])[:3] for p in pts]


def _rds_inputs(tmp_path, ego_world=G):
    """scene/ (3 frames + 1 pose, one camera, a parked Car on frames 1-2 and a moving Pedestrian), clipgt tables and
    egomotion in the map's world G, a passing alignment and the stand-in writer."""
    scene, cg = tmp_path / "scene", tmp_path / "map/clipgt"
    (scene / "camera_to_world").mkdir(parents=True)
    cg.mkdir(parents=True)
    rig = np.stack([_pose(7.0 + 2.0 * i, 3.0, 0.2 + 0.01 * i) for i in range(4)])
    times = [1_000_000 + round(i * 1e6 / 30) for i in range(4)]
    np.save(scene / "rig_world.npy", rig)
    np.save(scene / "vehicle_to_world.npy", W.relative_to_first(rig))
    np.save(scene / "camera_to_world/camera_front_wide_120fov.npy", np.stack([_pose(i, 0, 0, 1.5) for i in range(3)]))
    car = [5.0, 1.0, 0.8, 4.5, 1.9, 1.6, math.pi / 2]
    walker = [[8.0 + i, -2.0, 0.9, 0.6, 0.6, 1.8, 0.0] for i in range(3)]
    lidar = np.eye(4)
    lidar[:3, :3] = W._rot(W._quat(np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])))  # 90 degrees of yaw
    lidar[:3, 3] = [1.2, 0.0, 1.9]
    (scene / "scene.json").write_text(
        json.dumps(
            {
                "clip": "c0ffee00-0000-4000-8000-000000000001",
                "fps": 30,
                "start_s": 0,
                "frames": 3,
                "times_us": times,
                "cameras": {"camera_front_wide_120fov": {"resolution": [1920, 1080], "ftheta_intrinsic": [1.0] * 11}},
                "objects": [
                    {"track_id": "7", "label": "automobile", "rds_class": "Car", "frames": [1, 2], "boxes": [car, car]},
                    {
                        "track_id": "9",
                        "label": "person",
                        "rds_class": "Pedestrian",
                        "frames": [0, 1, 2],
                        "boxes": walker,
                    },
                ],
                "classes": {"counts": {"Car": 1, "Pedestrian": 1}, "dropped": {}, "unmapped": {}},
                "lidar": {"id": "lidar_top_360fov", "lidar_to_vehicle": lidar.tolist()},
            }
        )
    )
    ego = ego_world @ rig
    quat = [W._quat(T[:3, :3]) for T in ego]  # (w, x, y, z)
    _parquet(
        cg / "egomotion_estimate.parquet",
        "egomotion_estimate",
        [
            {"location": _xyz(T[:3, 3]), "orientation": {"x": q[1], "y": q[2], "z": q[3], "w": q[0]}}
            for T, q in zip(ego, quat)
        ],
        [{"timestamp_micros": t} for t in times],
    )
    lane = _in_map([10.0, 5.0, 0.0], [12.0, 5.0, 0.0], [12.0, 5.0, 0.0])
    square = _in_map([20, 0, 0], [24, 0, 0], [24, 3, 0], [20, 3, 0], [20, 0, 0])
    bowtie = _in_map([0, 0, 0], [2, 2, 0], [2, 0, 0], [0, 2, 0])
    q = W._quat((G @ RIG0)[:3, :3])
    for name, rows in {
        "lane_line": [{"line_rail": _xyz(lane), "colors": ["yellow"], "styles": []}],
        "road_boundary": [{"location": _xyz(lane), "type": "wall"}, {"location": _xyz(lane)}, {"location": []}],
        "crosswalk": [{"location": _xyz(square)}, {"location": _xyz(bowtie)}],
        "wait_line": [{"location": _xyz(lane), "is_implicit": True}],
        "pole": [{"location": _xyz(_in_map([3.0, 4.0, 0.0]))}],
        "traffic_sign": [
            {
                "center": _xyz(_in_map([30.0, 2.0, 3.0])[0]),
                "orientation": {"x": q[1], "y": q[2], "z": q[3], "w": q[0]},
                "dimensions": {"x": 0.02, "y": 0.6, "z": 0.9},
                "label": "TRAFFIC_SIGN_REGULATORY_R1_STOP",
            }
        ],
        "traffic_light": [{"center": _xyz(_in_map([40.0, -3.0, 5.0])[0]), "orientation": None, "dimensions": None}],
    }.items():
        _parquet(cg / f"{name}.parquet", name, rows)
    (tmp_path / "map-alignment.json").write_text(json.dumps({"ok": True, "max_m": 0.5}))
    io_dir = tmp_path / "nvidia"
    io_dir.mkdir()
    (io_dir / "rds_hq_io.py").write_text(STUB_RDS_HQ_IO)
    return [
        "--scene",
        str(scene),
        "--map",
        str(tmp_path / "map"),
        "--alignment",
        str(tmp_path / "map-alignment.json"),
        "--rds-hq-io",
        str(io_dir),
        "--out",
        str(tmp_path / "out"),
    ]


def _layer(tmp_path, name):
    return json.loads((tmp_path / "out/rds-hq" / name / "c0ffee00-0000-4000-8000-000000000001.json").read_text())


def test_rds_hq_write_converts_nvidias_map_into_the_eight_layers_at_frame_zero(tmp_path, monkeypatch):
    """Through clipgt's own egomotion. Missing attributes take RDS-HQ's defaults and unusable shapes are left out, each
    counted."""
    monkeypatch.setattr(sys, "path", list(sys.path))  # the script puts the writer's directory first
    sys.modules.pop("rds_hq_io", None)
    assert RDS.main(_rds_inputs(tmp_path)) == 0
    lanes = _layer(tmp_path, "3d_lanelines")["labels"]
    shape = lanes[0]["labelData"]["shape3d"]
    assert np.allclose(shape["polyline3d"]["vertices"], [[10, 5, 0], [12, 5, 0]], atol=1e-6), "at frame 0, deduplicated"
    assert shape["attributes"] == [
        {"name": "colors", "enumsList": {"enumsList": ["YELLOW"]}},
        {"name": "styles", "enumsList": {"enumsList": ["OTHER"]}},
    ]
    bounds = [lab["labelData"]["shape3d"]["attributes"] for lab in _layer(tmp_path, "3d_road_boundaries")["labels"]]
    assert bounds == [[{"name": "boundary_type", "text": "wall"}], [{"name": "boundary_type", "text": "curb"}]]
    cross = _layer(tmp_path, "3d_crosswalks")["labels"]
    assert len(cross) == 1 and np.allclose(
        cross[0]["labelData"]["shape3d"]["surface"]["vertices"],
        [[20, 0, 0], [24, 0, 0], [24, 3, 0], [20, 3, 0]],
        atol=1e-6,
    )
    wait = _layer(tmp_path, "3d_wait_lines")["labels"][0]["labelData"]["shape3d"]["attributes"]
    assert wait == [{"name": "is_implicit", "flag": True}]
    pole = _layer(tmp_path, "3d_poles")["labels"][0]["labelData"]["shape3d"]["polyline3d"]["vertices"]
    assert np.allclose(pole, [[3, 4, 0], [3, 4, 3]], atol=1e-6)
    sign = _layer(tmp_path, "3d_traffic_signs")["labels"][0]["labelData"]["shape3d"]
    v = np.asarray(sign["cuboid3d"]["vertices"])
    assert sign["attributes"] == [{"name": "sign_class", "text": "TRAFFIC_SIGN_REGULATORY_R1_STOP"}]
    assert np.allclose(v.mean(axis=0), [30, 2, 3], atol=1e-6)
    assert np.allclose([v[3] - v[0], v[1] - v[0], v[4] - v[0]], np.diag([0.02, 0.6, 0.9]), atol=1e-6), (
        "local x = thickness (front normal), y = width, z = height, RDS-HQ's corner order"
    )
    light = _layer(tmp_path, "3d_traffic_lights")["labels"][0]["labelData"]["shape3d"]
    assert light["attributes"] == [{"name": "feature_id", "text": "traffic_light_0"}]
    assert len(light["cuboid3d"]["vertices"]) == 8
    assert _layer(tmp_path, "3d_road_markings") == {"labels": []}
    assert _layer(tmp_path, "3d_traffic_lights_lightnet_status") == {
        "state_to_legacy_render_state": {"unknown": "unknown"},
        "traffic_light_states": {"0": {"feature_id": "traffic_light_0", "state": ["unknown"] * 3}},
    }
    report = json.loads((tmp_path / "out/validation.json").read_text())
    assert report["ok"] and report["clip_id"] == "c0ffee00-0000-4000-8000-000000000001"
    conv = report["conversion"]
    assert conv["3d_lanelines"]["defaulted"] == {"styles": 1}
    assert conv["3d_road_boundaries"] == {"labels": 2, "omitted": 1, "defaulted": {"boundary_type": 1}, "absent": False}
    assert conv["3d_crosswalks"]["omitted"] == 1 and conv["3d_road_markings"]["absent"] is True
    assert report["map_anchor"]["anchor_residual_m"]["max"] < 1e-6


def test_a_lane_line_pair_outside_the_rds_hq_vocabulary_gets_its_default_and_is_counted():
    """The WSM renderer draws such a pair as a solid OTHER line, with no warning. So each is counted for
    validation.json."""
    line = [{"x": 0.0, "y": 0.0, "z": 0.0}, {"x": 1.0, "y": 0.0, "z": 0.0}]
    for colors, styles, want, counted in (
        (["white"], ["long_dashed_single"], ["WHITE", "LONG_DASHED_SINGLE"], {}),
        (["WHITE"], ["LONG_DASHED"], ["WHITE", "OTHER"], {"styles": 1}),
        (["YELLOW"], ["SHORT_DASHED_SINGLE"], ["YELLOW", "OTHER"], {"styles": 1}),
        (["PURPLE"], ["SOLID_SINGLE"], ["OTHER", "OTHER"], {"colors": 1, "styles": 1}),
    ):
        count = {"defaulted": {}}
        _, attrs = RDS.convert("lane_line", {"line_rail": line, "colors": colors, "styles": styles}, 0, count)
        assert [a["enumsList"]["enumsList"] for a in attrs] == [[want[0]], [want[1]]] and count["defaulted"] == counted


def test_rds_hq_write_hands_the_writer_its_records_and_the_lidar_inputs(tmp_path, monkeypatch):
    """vehicle_pose/ holds every pose, to the last sweep's end. A bad input stops before the writer."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    sys.modules.pop("rds_hq_io", None)
    argv = _rds_inputs(tmp_path)
    assert RDS.main(argv) == 0
    objs = _layer(tmp_path, "all_object_info")
    assert len(objs) == 3 and set(objs[0]) == {"9"} and set(objs[1]) == {"7", "9"}
    assert objs[1]["7"]["object_is_moving"] is False and objs[1]["9"]["object_is_moving"] is True
    T = np.asarray(objs[1]["7"]["object_to_world"])
    assert np.allclose(T[:3, 3], [5.0, 1.0, 0.8]) and np.allclose(T[:3, :3] @ [1, 0, 0], [0, 1, 0])
    cid = "c0ffee00-0000-4000-8000-000000000001"
    vp = json.loads((tmp_path / f"out/rds-hq/vehicle_pose/{cid}.tar").read_text())
    assert sorted(vp) == [f"{cid}.{i:06d}.vehicle_pose.npy" for i in range(4)]
    assert np.allclose(vp[f"{cid}.000000.vehicle_pose.npy"], np.eye(4))
    rig = json.loads((tmp_path / f"out/rds-hq/rig/{cid}.json").read_text())
    (sensor,) = rig["rig"]["sensors"]
    assert sensor["name"] == "lidar:gt:top:p128"
    assert np.allclose(sensor["nominalSensor2Rig_FLU"]["roll-pitch-yaw"], [0, 0, 90]) and np.allclose(
        sensor["nominalSensor2Rig_FLU"]["t"], [1.2, 0, 1.9]
    )
    r, p, y = np.radians([10.0, -20.0, 135.0])  # the renderer's convention: R = Rz(yaw) Ry(pitch) Rx(roll)
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    assert np.allclose(RDS.rpy_deg(Rz @ Ry @ Rx), [10, -20, 135])

    for i, (change, msg) in enumerate(
        (
            (None, "frame 2: camera has no pose"),
            ("drive", "differ by"),
            ("align", "did not pass"),
            ("column", "no 'lane_line' column"),
            ("clip", "scene.json clip is not"),
        )
    ):
        sub = tmp_path / f"stop{i}"
        sub.mkdir()
        sys.modules.pop("rds_hq_io", None)
        argv = _rds_inputs(sub, ego_world=G @ np.diag([1.2, 1.2, 1.2, 1.0]) if change == "drive" else G)
        if change == "column":
            _parquet(sub / "map/clipgt/lane_line.parquet", "line", [{"x": 1.0}])
        if change is None:
            (sub / "nvidia/problems.txt").write_text(msg)
        if change == "align":
            (sub / "map-alignment.json").write_text(json.dumps({"ok": False, "error": "another drive"}))
        if change == "clip":  # the NCore sequence_id names the files: no path outside rds-hq/
            update_json(sub / "scene/scene.json", clip="../../../escaped")
        assert RDS.main(argv) == 1
        report = json.loads((sub / "out/validation.json").read_text())
        assert not report["ok"] and msg in report["problems"][0], (change, report["problems"])
        assert not (sub / "out/rds-hq/vehicle_pose").exists()
    sys.modules.pop("rds_hq_io", None)


SS = """State  Recv-Q Send-Q Local Address:Port  Peer Address:Port Process
LISTEN 0      4096   127.0.0.53%lo:53         0.0.0.0:*
LISTEN 0      128          0.0.0.0:22         0.0.0.0:*
"""


def test_the_listener_check_stops_on_anything_beyond_loopback_that_ray_opened(tmp_path):
    """The renderer's Ray must listen on 127.0.0.1 only (D6). A missing ss stops the render too. The listeners from
    before Ray are not its concern."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ss_out = tmp_path / "ss.txt"
    (bindir / "ss").write_text(f'#!/bin/sh\n[ "$1" = -Htln ] && tail -n +2 "{ss_out}"\n')
    (bindir / "ss").chmod(0o755)
    base, env = tmp_path / "before.txt", {**os.environ, "PATH": f"{bindir}:/usr/bin:/bin"}

    def run(*args):
        listeners = ["-I", ROOT / "scripts/cosmos3/wsm_controls.py", "listeners", *args]
        return run_python(*listeners, capture_output=True, text=True, timeout=30, env=env)

    ss_out.write_text(SS)
    assert run("--save", str(base)).returncode == 0
    ss_out.write_text(
        SS + "LISTEN 0 128 127.0.0.1:6379 0.0.0.0:*\nLISTEN 0 128 [::1]:10001 [::]:*\n"
        "LISTEN 0 128 [::ffff:127.0.0.1]:8076 [::]:*\n"
    )
    assert run("--baseline", str(base)).returncode == 0
    for bad in ("0.0.0.0:52365", "[::]:8265", "10.0.3.17:6380", "*:41000"):
        ss_out.write_text(SS + f"LISTEN 0 128 127.0.0.1:6379 0.0.0.0:*\nLISTEN 0 128 {bad} 0.0.0.0:*\n")
        r = run("--baseline", str(base))
        assert r.returncode == WC.LISTENER_STOP and bad in r.stdout and "0.0.0.0:22" not in r.stdout, (bad, r.stdout)
    (bindir / "ss").unlink()
    env["PATH"] = str(bindir)  # also on a host with iproute2's /usr/bin/ss
    assert run("--baseline", str(base)).returncode == 1


RUNNER = code_only((ROOT / "scripts/run_cosmos3.sh").read_text())
RUN_WSM = RUNNER.split("\nrun_wsm() {", 1)[1].split("\n}\n", 1)[0]


def test_the_renderer_uploads_nothing_and_renders_one_chunk_at_the_scene_rate():
    """cosmos-auto-wm's Hydra defaults render at 10 fps in three 100-frame chunks. No LFS file is needed."""
    wm = next(x for x in RUN_WSM.replace("\\\n", " ").splitlines() if "/bin/cosmos-auto-wm" in x).split()
    for arg in (
        "s3_spec=no_upload",
        f"input_fps_spec.input_pose_fps={W.FPS}",
        f"output_frame_spec.target_render_fps={W.FPS}",
        f"output_frame_spec.target_chunk_frame={W.WSM_FRAMES}",
        "output_frame_spec.max_chunk=1",
    ):
        assert arg in wm, arg
    assert "git lfs" not in RUNNER and "git-lfs" not in RUNNER


def test_the_ray_token_is_a_private_file_for_the_render():
    """Ray's token mode does not create its token. It is never printed, on argv or in the environment, and bg_stop
    (the EXIT trap) removes it."""
    write = next(x for x in RUN_WSM.splitlines() if "secrets.token_hex(32)" in x)
    assert "umask 077" in write and '"$RAY_TOKEN"' in write and "print" not in write
    assert (
        RUN_WSM.index("secrets.token_hex(32)")
        < RUN_WSM.index('RAY_AUTH_TOKEN_PATH="$RAY_TOKEN"')
        < RUN_WSM.index('"$RAY_BIN" start --head')
    )
    assert "RAY_AUTH_TOKEN=" not in RUNNER
    assert 'rm -f "$RAY_TOKEN"' in RUNNER.split("\nbg_stop() {", 1)[1].split("\n}\n", 1)[0]
    assert "bg_stop;" in next(x for x in RUNNER.splitlines() if x.startswith("trap "))


WSM_LOCK = ROOT / "scripts/cosmos3/wsm-requirements.txt"
WSM_IN = ROOT / "scripts/cosmos3/wsm-requirements.in"
# The only packages the renderer's venv may build from source: PyPI has them as sdists only (open question 26).
WSM_SDISTS = {"calmsize": "0.1.3", "antlr4-python3-runtime": "4.9.3"}


def _hash_lock(path):
    """{name: (version, [sha256, ...])}. Fails on a line that is not a pin, a hash or a comment."""
    reqs, current = {}, None
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = re.fullmatch(r"([a-z0-9][a-z0-9._-]*)==([0-9][^\s\\]*) \\", line)
        h = re.fullmatch(r" {4}--hash=sha256:([0-9a-f]{64})( \\)?", line)
        assert m or (h and current is not None), line
        if m:
            current = []
            reqs[m.group(1)] = (m.group(2), current)
        else:
            current.append(h.group(1))
    return reqs


def test_the_renderer_lock_pins_the_renderers_dependencies_with_hashes():
    """Ray stays at the version whose token mode the upstream interface table was checked with (D10)."""
    reqs = _hash_lock(WSM_LOCK)
    assert reqs and all(hashes for _, hashes in reqs.values())
    text = WSM_IN.read_text()
    assert script_default("scripts/run_cosmos3.sh", "COSMOS_FRAMEWORK_REF") in text
    names = {
        re.split(r"[\[<>=!~;\s]", line, maxsplit=1)[0].lower()
        for line in text.splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert {"ray", "torch", "python-pycg", "shapely", "numpy", "setuptools", "wheel", "pyarrow"} <= names <= set(reqs)
    assert reqs["ray"][0] == "2.59.0"
    assert int(reqs["setuptools"][0].split(".")[0]) >= 77  # the renderer's [build-system] requires setuptools>=77


def test_only_calmsize_and_antlr4_may_be_built_from_source(tmp_path):
    """PyPI has these two as sdists only. No --seed, so no unpinned pip or setuptools (docs/design/cosmos3.md D10)."""
    reqs = _hash_lock(WSM_LOCK)
    for name, version in WSM_SDISTS.items():
        assert reqs[name][0] == version and len(reqs[name][1]) == 1, name
    assert dict(re.findall(r"^(calmsize|antlr4-python3-runtime)==(\S+)$", WSM_IN.read_text(), re.M)) == WSM_SDISTS
    meta = tomllib.loads((ROOT / "scripts/cosmos3/wsm-requirements.uv.toml").read_text())["pip"]["dependency-metadata"]
    assert {m["name"]: m["version"] for m in meta} == WSM_SDISTS
    header = " ".join(line.lstrip("# ").rstrip(" \\") for line in WSM_LOCK.read_text().splitlines()[:8])
    assert "--only-binary :all: --no-binary calmsize --no-binary antlr4-python3-runtime" in header

    body = RUNNER.split("\nwsm_venv() {", 1)[1].split("\n}\n", 1)[0]
    steps = [" ".join(s.split()) for s in body.replace("\\\n", " ").split("; }", 1)[0].split("&&")]
    assert "--seed" not in body and "-m pip" not in body and "pip install" not in body.replace("uv pip install", "")
    installs = [s for s in steps if "uv pip install" in s]
    assert len(installs) == 3, installs
    build, lock, renderer = installs
    assert build.endswith('--require-hashes --no-deps --only-binary=:all: -r "$build"'), build
    args = lock.split()
    binary = [a.split("=", 1)[1] for a in args if a.startswith("--no-binary")]
    only = [a for a in args if a.startswith("--only-binary")]
    assert sorted(binary) == sorted(WSM_SDISTS) and only == ["--only-binary=:all:"], lock
    assert args.index(only[0]) < min(i for i, a in enumerate(args) if a.startswith("--no-binary")), lock
    assert {"--require-hashes", "--no-build-isolation"} <= set(args) and "--no-deps" not in args, lock
    assert lock.endswith('-r "$lock"'), lock
    assert [a for a in renderer.split() if not a.startswith("-")] == ["uv", "pip", "install", '"$py"', '"$WSM_DIR"']
    assert {"--no-deps", "--no-build-isolation"} <= set(renderer.split()), renderer
    assert (
        steps.index(next(s for s in steps if s.startswith("uv venv")))
        < steps.index(build)
        < steps.index(lock)
        < steps.index(renderer)
    )
    program = re.search(r"awk '([^']+)' \"\$lock\" > \"\$build\"", body).group(1)
    out = subprocess.run(["awk", program, str(WSM_LOCK)], capture_output=True, text=True, check=True).stdout
    (tmp_path / "build.txt").write_text(out)
    assert {n: v for n, (v, _) in _hash_lock(tmp_path / "build.txt").items()} == {
        n: reqs[n][0] for n in ("setuptools", "wheel")
    }

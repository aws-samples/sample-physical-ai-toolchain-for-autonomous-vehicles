"""The AlpaSim driver a2e_robotics_1cam (research or evaluation only), offline: no GPU, no AlpaSim, no upstream code.
The scales are neutral (1.0 and 10.0)."""

from __future__ import annotations

import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

import cfn
from helpers import alpasim_clone, checkout_files, code_only, load_module, run_python

ROOT = cfn.REPO_ROOT
DRV = ROOT / "scripts/alpasim_a2er_driver"
PKG = DRV / "plugin/pai_a2e_robotics"
EDGE = ROOT / "scripts/alpasim_a2e_driver"
CAM = "camera_front_wide_120fov"
T0 = 10_000_000
DT = 100_000
NS = types.SimpleNamespace
# upstream's ready values at A2ER_REF, as worker.py reads them
READY = {
    "ready": True,
    "embodiments": ["indoor", "offroad"],
    "action_interval_s": [0.0, 0.5],
    "action_horizon": 8,
    "pose_history_horizon": 8,
    "history_frames": 8,
    "offroad_frame_spacing_m": 0.25,
    "offroad_clip_frames": 120,
    "offroad_goal_frames_ahead": 16,
}
FORWARD = [[0.25 * (k + 1), 0.0, 0.0] for k in range(8)]


def _steps():
    return load_module("a2er_steps", PKG / "steps.py")


def _pose(t, x, y=0.0, yaw=0.0):
    """AlpaSim's PoseAtTime: the rig pose in the local frame."""
    q = NS(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
    return NS(timestamp_us=int(t), pose=NS(vec=NS(x=x, y=y, z=0.0), quat=q))


def _img(v, size=(4, 6)):
    return np.full((*size, 3), v % 256, np.uint8)


def _drive(xs, ys=None, yaws=None):
    """Poses every DT from T0, each with a frame filled with its number."""
    n = len(xs)
    ys, yaws = ys or [0.0] * n, yaws or [0.0] * n
    poses = [_pose(T0 + k * DT, xs[k], ys[k], yaws[k]) for k in range(n)]
    return poses, [(p.timestamp_us, _img(k)) for k, p in enumerate(poses)]


def _session(S, poses):
    s = S.Session(1, 0, 0)
    s.track.merge(S.planar_rows(poses))
    return s


def _numbers(keep):
    return [int(img[0, 0, 0]) for _, img in keep]


def test_the_track_reads_the_heading_and_interpolates_across_the_wrap():
    """A later pose of the same time replaces the earlier one. The yaw interpolates by the wrapped difference."""
    S = _steps()
    for deg in (0.0, 90.0, -170.0):
        (row,) = S.planar_rows([_pose(T0, 1.0, 2.0, math.radians(deg))])
        assert row[:3] == (T0, 1.0, 2.0) and row[3] == pytest.approx(math.radians(deg))
    tr = S.Track()
    tr.merge(S.planar_rows([_pose(T0, 0.0), _pose(T0 + DT, 9.0), _pose(T0 + DT, 2.0, 0.0, math.radians(170))]))
    tr.merge(S.planar_rows([_pose(T0 + 2 * DT, 4.0, 0.0, math.radians(-170))]))
    assert tr.t.tolist() == [T0, T0 + DT, T0 + 2 * DT] and tr.pose(T0 + DT)[0] == 2.0
    x, y, yaw = tr.pose(T0 + DT + DT // 2)
    assert x == pytest.approx(3.0) and abs(yaw) == pytest.approx(math.pi)
    assert tr.pose(T0 - DT)[0] == 0.0 and tr.pose(T0 + 9 * DT)[0] == 4.0  # the nearest pose outside


def test_indoor_keeps_a_frame_per_step_of_the_robot():
    """A frame at each 0.25 real m or 15 degrees of motion. The test drives at scale 10."""
    S = _steps()
    poses, frames = _drive([0.5 * k for k in range(31)])
    s = _session(S, poses)
    d = S.decide(s, frames, poses[-1].timestamp_us, "indoor", 10.0, 0.25, 120)
    assert d.kind == "kept" and d.new_session and _numbers(d.keep) == list(range(0, 31, 5))
    assert [i for i, _ in d.keep] == list(range(7)) and d.current == 6 and d.t_img_us == T0 + 30 * DT
    poses, frames = _drive([0.0] * 13, yaws=[math.radians(5 * k) for k in range(13)])
    d = S.decide(_session(S, poses), frames, poses[-1].timestamp_us, "indoor", 10.0, 0.25, 120)
    assert _numbers(d.keep) == [0, 3, 6, 9, 12]


def test_offroad_keeps_a_frame_per_quarter_metre_of_path_and_restarts_the_index_after_its_clip():
    """A zigzag path keeps more frames than its chord. The frame that would get index 120 starts a new clip at 0, and
    the old clip's frames of that call are neither sent nor logged as kept."""
    S = _steps()
    poses, frames = _drive([0.05 * k for k in range(11)], ys=[0.1 * (-1) ** k for k in range(11)])
    d = S.decide(_session(S, poses), frames, poses[-1].timestamp_us, "offroad", 1.0, 0.25, 120)
    assert _numbers(d.keep) == [0, 2, 4, 6, 8, 10]
    poses, frames = _drive([0.25 * k for k in range(125)])
    s = _session(S, poses)
    d = S.decide(s, frames[:120], poses[119].timestamp_us, "offroad", 1.0, 0.25, 120)
    assert d.new_session and d.current == 119 and s.clip == 0
    d = S.decide(s, frames, poses[-1].timestamp_us, "offroad", 1.0, 0.25, 120)
    assert d.new_session and s.clip == 1 and [i for i, _ in d.keep] == [0, 1, 2, 3, 4] and _numbers(d.keep)[0] == 120
    assert s.kept_total == 125
    s = _session(S, poses)
    S.decide(s, frames[:118], poses[117].timestamp_us, "offroad", 1.0, 0.25, 120)
    d = S.decide(s, frames, poses[-1].timestamp_us, "offroad", 1.0, 0.25, 120)  # 118 and 119, then the new clip
    assert d.new_kept == [i for i, _ in d.keep] == [0, 1, 2, 3, 4] and s.kept_total == 118 + 5


def test_without_a_new_step_the_driver_holds_then_falls_back_to_the_newest_frame():
    """The held plan comes back until 2 s old or ended. Indoor: past 1 cm the newest frame is the next step, under 1 cm
    and 1 degree it replaces the last kept frame. Offroad always replaces, so its index stays at 119 or less."""
    S = _steps()
    xs = [0.0] * 5 + [0.05] * 40  # a 5 cm move at frame 5, then no motion
    poses, frames = _drive(xs)
    s = _session(S, poses)
    d = S.decide(s, frames[:1], T0, "indoor", 1.0, 0.25, 120)
    s.held = S.Held("plan", d.t_img_us, d.t_img_us + 10_000_000, False)
    assert S.decide(s, frames[:20], poses[19].timestamp_us, "indoor", 1.0, 0.25, 120).kind == "hold"
    d = S.decide(s, frames[:21], poses[20].timestamp_us, "indoor", 1.0, 0.25, 120)  # 2 s after the kept frame 0
    assert (d.kind, d.current, int(d.current_image[0, 0, 0]), d.keep) == ("transient", 1, 20, [])
    poses, frames = _drive([0.0] * 30)
    s = _session(S, poses)
    d = S.decide(s, frames[:1], T0, "indoor", 1.0, 0.25, 120)
    s.held = S.Held("plan", T0, T0 + 500_000, True)  # a stop: its plan ends after 0.5 s
    assert S.decide(s, frames[:5], poses[4].timestamp_us, "indoor", 1.0, 0.25, 120).kind == "hold"
    d = S.decide(s, frames[:6], poses[5].timestamp_us, "indoor", 1.0, 0.25, 120)
    assert (d.kind, d.current, d.t_img_us) == ("refresh", 0, poses[5].timestamp_us)
    poses, frames = _drive([0.25 * k for k in range(120)] + [0.25 * 119] * 30)
    s = _session(S, poses)
    S.decide(s, frames[:120], poses[119].timestamp_us, "offroad", 1.0, 0.25, 120)
    d = S.decide(s, frames[:121], poses[120].timestamp_us, "offroad", 1.0, 0.25, 120)
    assert (d.kind, d.current) == ("refresh", 119)
    late = _session(S, poses[:3])
    assert _numbers(S.decide(late, frames[:3], poses[1].timestamp_us, "indoor", 1.0, 0.25, 120).keep) == [0, 1]
    assert _numbers(S.decide(late, frames[:3], poses[2].timestamp_us, "indoor", 1.0, 0.25, 120).keep) == [2]
    with pytest.raises(S.InputError):  # its frames are before its first pose
        S.decide(_session(S, poses[5:6]), frames[:3], poses[5].timestamp_us, "indoor", 1.0, 0.25, 120)


def test_the_first_call_predicts_from_the_newest_frame_of_the_prefix():
    """The first call plans from the newest frame of the force-GT prefix, not the last kept frame up to 4 s before."""
    S = _steps()
    poses, frames = _drive([0.0] * 41)
    for mode in ("indoor", "offroad"):
        s = _session(S, poses)
        d = S.decide(s, frames[:40], poses[39].timestamp_us, mode, 10.0, 0.25, 120)
        assert (d.kind, d.current, d.t_img_us - T0, int(d.current_image[0, 0, 0])) == ("refresh", 0, 39 * DT, 39)
        assert [i for i, _ in d.keep] == [0] and _numbers(d.keep) == [0], mode
        s.held = S.Held("plan", d.t_img_us, d.t_img_us + 10_000_000, False)
        assert S.decide(s, frames[:41], poses[40].timestamp_us, mode, 10.0, 0.25, 120).kind == "hold", mode
    poses, frames = _drive([0.3 * k for k in range(40)])  # 0.03 real m per frame at scale 10: steps at 0, 9, ..., 36
    d = S.decide(_session(S, poses), frames, poses[-1].timestamp_us, "indoor", 10.0, 0.25, 120)
    assert (d.kind, d.current, d.t_img_us - T0, int(d.current_image[0, 0, 0])) == ("transient", 5, 39 * DT, 39)
    assert _numbers(d.keep) == [0, 9, 18, 27, 36]


def test_a_call_continues_the_session_whose_seed_it_follows():
    """The session's last seed is one less and its last t0 earlier, so two rollouts side by side stay apart."""
    S = _steps()
    sessions = S.Sessions()
    a, new = sessions.get(100, T0)
    b, _ = sessions.get(500, T0)
    assert not new and a.id != b.id
    assert sessions.get(101, T0 + DT) == (a, True) and sessions.get(501, T0 + DT) == (b, True)
    assert sessions.get(102, T0 + 2 * DT)[0] is a and sessions.get(103, T0)[0] not in (a, b)
    for k in range(10):
        sessions.get(1000 * k, T0)
    assert len(sessions) == 8 and sessions.get(103, T0 + 3 * DT)[1] is False  # a was the oldest


def test_the_offroad_odometry_is_centred_on_the_frame_in_real_metres():
    """Rows [t_s, x_m, y_m, yaw] relative to the frame, no older than 4 s, with a row at exactly the frame."""
    S = _steps()
    poses, _ = _drive([10_000.0 + 2.0 * k for k in range(80)], yaws=[0.01 * k for k in range(80)])
    s = _session(S, poses)
    t_img = T0 + 70 * DT + DT // 2
    rows = S.odometry_rows(s.track, t_img, 10.0)
    assert rows.dtype == np.float32 and rows.shape[1] == 4
    assert (np.diff(rows[:, 0]) > 0).all() and rows[0, 0] >= -4.0 and rows[-1, 0] == 0.0
    assert rows[-1, 1:3].tolist() == [0.0, 0.0] and rows[-2, 1] == pytest.approx(-0.1)  # 1 scene m back at scale 10
    assert rows[-1, 3] == pytest.approx(0.705)


def test_the_offroad_goal_is_four_metres_of_route_ahead():
    """The route comes NaN padded in the rig frame. The goal is 16 x 0.25 m of path past the nearest route point."""
    S = _steps()
    straight = np.array([[k * 1.0, 0.0, 0.0] for k in range(100)] + [[np.nan] * 3] * 5)
    for scale in (1.0, 10.0):
        goal, src = S.route_goal(straight, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), scale, 4.0)
        assert src == "route" and goal == pytest.approx([4.0, 0.0])
    # the rig faces +y at the route's time, and the frame is 2 scene m further on
    turned = np.array([[k * 1.0, 0.5, 0.0] for k in range(50)])
    goal, src = S.route_goal(turned, (3.0, 1.0, math.pi / 2), (2.5, 3.0, math.pi / 2), 1.0, 4.0)
    assert src == "route" and goal == pytest.approx([4.0, 0.0])
    goal, src = S.route_goal(np.array([[0.0, 0, 0], [10.0, 0, 0]]), (0, 0, 0), (0, 0, 0), 10.0, 4.0)
    assert src == "route_end" and goal == pytest.approx([1.0, 0.0])
    assert S.route_goal(np.full((4, 3), np.nan), (0, 0, 0), (0, 0, 0), 10.0, 4.0) == ([4.0, 0.0], "straight")
    assert S.route_goal(None, None, (0, 0, 0), 10.0, 4.0) == ([4.0, 0.0], "straight")


def test_indoor_turns_on_the_spot_become_arcs_that_the_vehicle_can_drive():
    """The radius is at least MIN_TURN_RADIUS_SCENE_M, so no plan with a heading change stays at the origin."""
    S = _steps()
    turn = [[0.0, 0.0, math.radians(15) * min(k + 1, 6)] for k in range(8)]
    for scale in (1.0, 10.0):
        p = S.plan(np.array(turn), "indoor", scale, T0, 0.0, 0.3)
        pos, r = p["positions"], p["radius_m"] * scale
        assert p["arcs"] == 6 and not p["stop"] and r >= S.MIN_TURN_RADIUS_SCENE_M
        assert pos[5, 0] == pytest.approx(r) and pos[5, 1] == pytest.approx(r)  # a quarter circle
        assert np.hypot(pos[:, 0], pos[:, 1] - r) == pytest.approx(np.full(8, r))
        assert math.atan2(p["rotations"][5, 1, 0], p["rotations"][5, 0, 0]) == pytest.approx(math.pi / 2)
    for plan in ([[0.0, 0.0, 0.1]] * 8, [[0.02 * k, 0.0, -0.2 * k] for k in range(1, 9)]):
        assert np.abs(S.plan(np.array(plan), "indoor", 1.0, T0, 0.0, 0.3)["positions"]).max() > 0.01
    out = S.turns_as_arcs(np.array(FORWARD), 1.0)
    assert out["arcs"] == 0 and out["waypoints"].tolist() == FORWARD
    stop = S.turns_as_arcs(np.array([[0.01 * k, 0.03, 0.01] for k in range(8)]), 1.0)
    assert stop["stop"] and not stop["waypoints"].any()


def test_the_plan_goes_to_alpasim_in_scene_metres_with_its_waypoint_times():
    """Rotations turn about z, left positive. An indoor step lasts length / speed, at least 0.1 s, so times increase."""
    S = _steps()
    w = np.array([[1.0 * (k + 1), 0.1 * k, 0.05 * k] for k in range(8)])
    p = S.plan(w, "offroad", 10.0, T0, 0.5, 0.0)
    assert np.allclose(p["positions"][:, :2], w[:, :2] * 10) and not p["positions"][:, 2].any()
    assert p["rotations"][3, 1, 0] > 0 and p["rotations"][3, 2, 2] == 1.0 and p["arcs"] == 0
    assert (p["stamps_us"] - T0).tolist() == [500_000 * (k + 1) for k in range(8)]
    p = S.plan(np.array(FORWARD), "indoor", 10.0, T0, 0.0, 0.5)
    assert (p["stamps_us"] - T0).tolist() == [500_000 * (k + 1) for k in range(8)]  # 0.25 m at 0.5 m/s
    p = S.plan(np.zeros((8, 3)), "indoor", 10.0, T0, 0.0, 0.5)
    assert p["stop"] and (p["stamps_us"] - T0).tolist() == [100_000 * (k + 1) for k in range(8)]
    w = np.array([[0.25, 0.0, 0.0], [0.29, 0.03, 0.0], *([0.29 + 0.25 * k, 0.03, 0.0] for k in range(1, 7))])
    p = S.plan(w, "indoor", 10.0, T0, 0.0, 0.28)
    assert S.segments(w)[1][0] == "stationary" and np.allclose(p["positions"][:, :2], w[:, :2] * 10)
    step_m = np.hypot(*np.diff(np.vstack([[0.0, 0.0], w[:, :2]]), axis=0).T)
    step_s = np.diff(np.concatenate([[T0], p["stamps_us"].astype(np.int64)])) / 1e6
    assert (step_m / step_s).max() == pytest.approx(0.28)
    track = S.Track()
    track.merge(S.planar_rows(_drive([0.1 * k for k in range(40)])[0]))  # 0.1 real m/s at scale 10
    assert S.recorded_speed(track, 10.0, 0.2) == (pytest.approx(0.1), 0.2)
    assert S.recorded_speed(track, 1.0, 0.2) == (pytest.approx(1.0), pytest.approx(1.0))


def test_the_plugin_protocol_is_the_edge_drivers_own():
    """protocol.py is a byte copy of the Edge driver's: two wheels, no symlink."""
    ours = PKG / "protocol.py"
    assert ours.read_bytes() == (EDGE / "plugin/pai_alpamayo2_edge/protocol.py").read_bytes()
    p = load_module("a2er_protocol", ours)
    buf = io.BytesIO()
    arrays = {
        "kept": np.arange(2 * 4 * 6 * 3, dtype=np.uint8).reshape(2, 4, 6, 3),
        "current": _img(7),
        "odometry": np.linspace(-4, 0, 12, dtype=np.float32).reshape(3, 4),
    }
    p.send(buf, {"op": "predict", "keep": [3, 4], "current": 5, "current_image": True}, arrays)
    buf.seek(0)
    header, got = p.recv(buf)
    assert header == {"op": "predict", "keep": [3, 4], "current": 5, "current_image": True}
    assert set(got) == set(arrays) and all((got[k] == arrays[k]).all() and got[k].dtype == arrays[k].dtype for k in got)


class _Base:
    def _validate_cameras(self, camera_images):
        if set(camera_images) != set(self.camera_ids):
            raise ValueError(f"cameras {set(camera_images)}")


class _InputValidation(ValueError):
    pass


def _model(tmp_path):
    """model.py with stand-ins for the modules of AlpaSim's driver venv."""
    stubs = {
        "alpasim_driver": {},
        "alpasim_driver.models": {},
        "alpasim_driver.models.alpamayo_base": {"build_ego_history": lambda poses, t, n, dt: (None, None, ("rig", t))},
        "alpasim_driver.models.base": {
            "BaseTrajectoryModel": _Base,
            "DriveCommand": int,
            "ModelInputValidationError": _InputValidation,
            "PredictionInput": object,
            "ModelPrediction": lambda **k: NS(**k),
        },
        "alpasim_driver.models.trajectory_selection": {"plan_in_local_frame": lambda *a: ("plan", a[3])},
    }
    names = [*stubs, "pai_a2e_robotics", "pai_a2e_robotics.protocol", "pai_a2e_robotics.steps"]
    saved = {k: sys.modules.get(k) for k in names}
    sys.modules.update({k: NS(**v) for k, v in stubs.items()})
    pkg = types.ModuleType("pai_a2e_robotics")
    pkg.__path__ = [str(PKG)]
    sys.modules["pai_a2e_robotics"] = pkg
    out_dir = os.environ.get("PAI_A2ER_OUTPUT_DIR")
    try:
        os.environ["PAI_A2ER_OUTPUT_DIR"] = str(tmp_path)  # model.py reads it once, at import
        return load_module("pai_a2e_robotics.model", PKG / "model.py")
    finally:
        if out_dir is None:  # restore it for the later tests
            os.environ.pop("PAI_A2ER_OUTPUT_DIR", None)
        else:
            os.environ["PAI_A2ER_OUTPUT_DIR"] = out_dir
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class _FakeWorker:
    """An in-process worker: the ready values and fixed waypoints."""

    def __init__(self, waypoints=FORWARD, answer=None):
        self.info, self.calls, self._w, self._answer = dict(READY), [], np.array(waypoints, np.float32), answer

    def predict(self, header, arrays):
        self.calls.append((header, {k: np.array(v) for k, v in arrays.items()}))
        if self._answer:
            return self._answer, {}
        return {"ok": True, "frame_indices": [header["current"]], "goal_text": "g", "infer_s": 0.1}, {
            "waypoints": self._w
        }

    def close(self):
        pass


def _settings(mode="indoor", scale=10.0):
    return {
        "mode": mode,
        "scale": scale,
        "scale_from": "data_info.json generic_meta_data.<source>.scale",
        "instruction": "Go ahead." if mode == "indoor" else None,
        "instruction_source": "launch" if mode == "indoor" else None,
        "speed_floor_mps": 0.2,
        "pins": {},
    }


def _call(poses, frames, k, seed, route=None):
    """AlpaSim's PredictionInput at pose k: the last 40 frames and the last 100 poses."""
    return NS(
        camera_images={CAM: frames[max(0, k - 39) : k + 1]},
        ego_pose_history=poses[max(0, k - 99) : k + 1],
        inference_seed=seed,
        speed=3.0,
        route=route,
        navigation=None,
    )


def test_predict_holds_the_plan_between_steps_and_logs_each_worker_call(tmp_path):
    """The worker predicts only at a call that keeps a frame, and gets each kept frame once."""
    m = _model(tmp_path)
    worker = _FakeWorker()
    model = m.A2eRoboticsModel(_settings(), [CAM], 40, 10, worker)
    poses, frames = _drive([0.3 * k for k in range(80)])
    out = [model.predict(_call(poses, frames, k, 100 + k)) for k in range(39, 80)]
    starts = [k for k in range(39, 80) if k == 39 or k % 9 == 0]
    assert len(worker.calls) == len(starts)
    for k, p in zip(range(39, 80), out):
        if k not in starts:
            assert p is out[k - 40]  # the held prediction, unchanged
    first, last = out[0], out[-1]
    assert first.model_t0_us == T0 + 39 * DT and first.pose_local_to_rig_t0 == ("rig", T0 + 39 * DT)
    assert first.candidate_positions.shape == (1, 8, 3) and first.selected_index == 0 and first.reasoning_text is None
    assert (first.waypoint_timestamps_us - first.model_t0_us).tolist() == pytest.approx(
        [833_333 * (k + 1) for k in range(8)], abs=8
    )  # 0.25 m at the recorded 0.3 m/s
    assert first.candidate_positions[0, 0].tolist() == [2.5, 0.0, 0.0] and last.model_t0_us == T0 + 72 * DT
    keeps = [i for h, _ in worker.calls for i in h["keep"]]
    assert keeps == list(range(len(keeps))) and worker.calls[0][0]["keep"] == [0, 1, 2, 3, 4]
    assert worker.calls[0][1]["kept"].shape == (5, 4, 6, 3) and worker.calls[0][0]["new_session"] is True
    h = worker.calls[1][0]
    assert (h["mode"], h["instruction"], h["goal_m"], h["current_image"], h["new_session"]) == (
        "indoor",
        "Go ahead.",
        None,
        False,
        False,
    )
    lines = [json.loads(x) for x in (tmp_path / "a2e_robotics/steps.jsonl").read_text().splitlines()]
    assert {x["session"] for x in lines} == {1} and [x["seed_continues"] for x in lines] == [False] + [True] * 4
    assert [x["held_calls"] for x in lines] == [0, 5, 8, 8, 8]
    assert lines[0]["speed_mps"]["recorded"] == pytest.approx(0.3)
    assert set(lines[0]) >= {"replan", "current", "frame_indices", "waypoints", "turns_as_arcs", "stop", "stall"}
    config = json.loads((tmp_path / "a2e_robotics/config.json").read_text())
    assert config["mode"] == "indoor" and config["scale"] == 10.0 and config["worker"]["action_horizon"] == 8
    assert sorted(p.name for p in (tmp_path / "a2e_robotics/frames/1").iterdir())[:2] == ["0_0.jpg", "0_1.jpg"]


def test_offroad_predict_sends_the_goal_point_and_the_odometry(tmp_path):
    """A worker error stops the rollout, and a call with no frame is refused."""
    m = _model(tmp_path)
    worker = _FakeWorker()
    model = m.A2eRoboticsModel(_settings("offroad", 1.0), [CAM], 40, 10, worker)
    poses, frames = _drive([0.1 * k for k in range(41)])
    route = NS(timestamp_us=poses[40].timestamp_us, waypoints=[NS(x=float(k), y=0.0, z=0.0) for k in range(20)])
    p = model.predict(_call(poses, frames, 40, 7, route))
    header, arrays = worker.calls[0]
    assert header["instruction"] is None and header["goal_m"] == pytest.approx([4.0, 0.0])
    assert arrays["odometry"].shape[1] == 4 and arrays["odometry"][-1, 0] == 0.0 and header["current"] == 13
    assert (p.waypoint_timestamps_us - p.model_t0_us).tolist() == [500_000 * (k + 1) for k in range(8)]
    bad = m.A2eRoboticsModel(_settings(), [CAM], 40, 10, _FakeWorker(answer={"ok": False, "error": "ValueError: x"}))
    with pytest.raises(RuntimeError, match="ValueError: x"):
        bad.predict(_call(poses, frames, 40, 7))
    with pytest.raises(_InputValidation):
        bad.predict(_call(poses, [], 40, 999))
    with pytest.raises(RuntimeError, match="no embodiment"):
        m.A2eRoboticsModel(_settings(), [CAM], 40, 10, NS(info={**READY, "embodiments": ["offroad"]}))


FAKE_WORKER = """
import importlib.util, json, os, sys, time
from pathlib import Path
spec = importlib.util.spec_from_file_location("p", Path(__file__).resolve().parent / "protocol.py")
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
import numpy as np
ready = dict(json.loads(READY_JSON), env=sorted(k for k in os.environ if "TOKEN" in k), argv=sys.argv[1:])
p.send(sys.stdout.buffer, ready)
while True:
    try:
        h, a = p.recv(sys.stdin.buffer)
    except EOFError:
        break
    time.sleep(h.get("sleep", 0))
    p.send(sys.stdout.buffer, {"ok": True, "shapes": {k: list(v.shape) for k, v in a.items()}},
           {"waypoints": np.zeros((8, 3), np.float32)})
"""


def test_the_worker_runs_in_its_own_process_without_the_hf_token(tmp_path, monkeypatch):
    """The worker's environment is allowlisted. A worker that does not answer in time is killed."""
    m = _model(tmp_path)
    shutil.copy(PKG / "protocol.py", tmp_path / "protocol.py")
    (tmp_path / "fake.py").write_text(FAKE_WORKER.replace("READY_JSON", repr(json.dumps(READY))))
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "x")
    settings = {"python": sys.executable, "worker": str(tmp_path / "fake.py"), "src": str(tmp_path)}
    w = m.Worker(settings, str(tmp_path / "ckpt"))
    assert w.info["env"] == [] and w.info["argv"] == ["--ckpt", str(tmp_path / "ckpt")]
    answer, arrays = w.predict({"op": "predict"}, {"kept": np.zeros((2, 4, 6, 3), np.uint8)})
    assert answer["shapes"] == {"kept": [2, 4, 6, 3]} and arrays["waypoints"].shape == (8, 3)
    monkeypatch.setattr(m, "STEP_TIMEOUT_S", 1)
    with pytest.raises(RuntimeError, match="timeout"):
        w.predict({"sleep": 30}, {})
    assert w._proc.wait(10) is not None
    with pytest.raises(RuntimeError, match="absolute paths"):
        m.Worker({**settings, "python": "python3"}, "ckpt")


# Stand-ins for torch, transformers and upstream. pack refuses inputs that upstream's mode does not take. sample
# answers with the first pixel of each frame (row k, column 0) and the seed (row 7, column 2).
WORKER_STUBS = """
import importlib.util, sys, types
import numpy as np

class Tensor:
    def __init__(self, a):
        self.a = a
    def __getitem__(self, i):
        return Tensor(self.a[i])
    def numpy(self):
        return self.a

def module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m

torch = module("torch", __version__="0.0-stub", bfloat16="torch.bfloat16", isfinite=lambda t: np.isfinite(t.a),
               cuda=types.SimpleNamespace(get_device_name=lambda i: "stub GPU", synchronize=lambda: None))
module("transformers", __version__="5.17.0")
module("alpamayo2_edge_robotics")
module("alpamayo2_edge_robotics.prompt", HISTORY_FRAMES=8, OFFROAD_FRAME_SPACING_M=0.25, OFFROAD_CLIP_FRAMES=120,
       OFFROAD_GOAL_FRAMES_AHEAD=16, history_frame_indices=lambda c: sorted({0, c // 2, c}),
       point_goal=lambda f, l: f"point {f:.1f} {l:.1f}")

def validate_checkpoint(path):
    assert str(path) == sys.argv[2], path

class WaypointPolicy:
    def __init__(self, checkpoint, device, dtype, attn_implementation):
        assert (str(checkpoint), device, dtype, attn_implementation) == (sys.argv[2], "cuda", torch.bfloat16, "sdpa")
        print("a library line on stdout")   # must reach stderr, not the pipe
        self.config = types.SimpleNamespace(embodiment_names=["indoor", "offroad"], action_interval_s=[0.0, 0.5],
                                            action_horizon=8, pose_history_horizon=7)
    def pack(self, goal, frames, frame_indices, embodiment, image_time_s, world_odometry):
        if embodiment == "indoor":
            assert image_time_s is None and world_odometry is None
        else:
            assert image_time_s == 0.0 and world_odometry.shape[1] == 4
        n = 0 if world_odometry is None else len(world_odometry)
        history = types.SimpleNamespace(pose_history=np.full((1, 7, 3), n, np.float32),
                                        pose_history_mask=np.ones((1, 7, 3), bool))
        return {"inputs": {"attention_mask": np.ones(100 * len(frames))}, "action_inputs": history,
                "values": [int(f[0, 0, 0]) for f in frames]}
    def sample(self, batch, seed):
        w = np.zeros((1, 8, 3), np.float32)
        w[0, : len(batch["values"]), 0] = batch["values"]
        w[0, 7, 2] = seed
        return Tensor(w)

module("alpamayo2_edge_robotics.checkpoint", validate_checkpoint=validate_checkpoint)
module("alpamayo2_edge_robotics.policy", WaypointPolicy=WaypointPolicy)
spec = importlib.util.spec_from_file_location("worker", sys.argv[1])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
sys.exit(worker.main(["--ckpt", sys.argv[2]]))
"""


def test_the_worker_maps_each_request_to_upstreams_policy(tmp_path):
    """Prompt frames follow history_frame_indices, current last. A library's print goes to stderr, not the pipe."""
    a2er = tmp_path / "a2er"
    a2er.mkdir()
    shutil.copy(DRV / "worker.py", a2er / "worker.py")
    shutil.copy(PKG / "protocol.py", a2er / "protocol.py")
    (tmp_path / "stubs.py").write_text(WORKER_STUBS)
    (tmp_path / "ckpt").mkdir()
    proto = load_module("a2er_protocol", PKG / "protocol.py")

    def req(mode, session, current, keep=(), new=False, image=None, seed=7, **extra):
        header = {"op": "predict", "mode": mode, "session": session, "new_session": new, "seed": seed}
        header.update(keep=list(keep), current=current, current_image=image is not None, **extra)
        arrays = {"kept": np.stack([_img(i) for i in keep])} if keep else {}
        if image is not None:
            arrays["current"] = _img(image)
        if mode == "offroad":
            arrays["odometry"] = np.zeros((5, 4), np.float32)
        return header, arrays

    requests = [
        req("indoor", 1, 2, keep=[0, 1, 2], new=True, instruction="Go to the door."),
        req("indoor", 1, 4, keep=[3], image=200, seed=8, instruction="Go to the door."),
        req("indoor", 1, 0, new=True, instruction="Go to the door."),
        req("offroad", 2, 0, keep=[0], new=True, goal_m=[4.0, 0.5]),
        req("offroad", 2, 120, goal_m=[4.0, 0.5]),
        req("hover", 3, 0, keep=[0]),
    ]
    stdin = io.BytesIO()
    for header, arrays in requests:
        proto.send(stdin, header, arrays)
    r = run_python(
        tmp_path / "stubs.py", a2er / "worker.py", tmp_path / "ckpt", input=stdin.getvalue(), capture_output=True
    )
    assert r.returncode == 0 and b"a library line on stdout" in r.stderr, r.stderr.decode()
    out = io.BytesIO(r.stdout)
    ready, _ = proto.recv(out)
    assert {k: ready[k] for k in READY} == {**READY, "pose_history_horizon": 7}
    assert (ready["attn"], ready["dtype"], ready["gpu"], ready["torch"]) == ("sdpa", "bfloat16", "stub GPU", "0.0-stub")
    answers = [proto.recv(out) for _ in requests]
    assert out.read() == b""
    (a, w), (b, v) = answers[0], answers[1]
    assert a["ok"] and a["frame_indices"] == [0, 1, 2] and a["pose_history"] is None
    assert a["goal_text"] == "Go to the door."
    assert w["waypoints"].shape == (8, 3) and w["waypoints"][:3, 0].tolist() == [0, 1, 2] and w["waypoints"][7, 2] == 7
    assert b["frame_indices"] == [0, 2, 4] and v["waypoints"][:3, 0].tolist() == [0, 2, 200]
    assert v["waypoints"][7, 2] == 8
    assert not answers[2][0]["ok"] and "no kept frame 0" in answers[2][0]["error"]
    c = answers[3][0]
    assert c["ok"] and c["goal_text"] == "point 4.0 0.5" and c["pose_history"][0] == [5.0] * 3, c
    assert "index 120" in answers[4][0]["error"] and "'hover'" in answers[5][0]["error"]


def _wheel(tmp_path, out, *dist):
    src = DRV / "plugin" if dist and dist[-1] == "pai_a2e_robotics" else EDGE / "plugin"
    words = ["--dist", *dist] if dist else []
    r = run_python(
        "-I", EDGE / "build_wheel.py", "--src", src, "--out", tmp_path / out, *words, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


def test_the_wheel_passes_the_plugin_contract_and_leaves_the_edge_wheel_as_it_was(tmp_path):
    """The configs give a 4 s force-GT prefix. With an AlpaSim clone, configs needs --builtin for the built-in name."""
    import yaml

    a, b = _wheel(tmp_path, "a", "pai_a2e_robotics"), _wheel(tmp_path, "b", "pai_a2e_robotics")
    assert a[1] == b[1] and Path(a[0]).name == "pai_a2e_robotics-1.0.0-py3-none-any.whl"
    assert _wheel(tmp_path, "e1")[1] == _wheel(tmp_path, "e2", "pai_alpamayo2_edge")[1]
    with zipfile.ZipFile(a[0]) as z:
        names = z.namelist()
        eps = z.read("pai_a2e_robotics-1.0.0.dist-info/entry_points.txt").decode()
    assert {n.split("/")[0] for n in names} == {"pai_a2e_robotics", "pai_a2e_robotics-1.0.0.dist-info"}
    assert "pai_a2e_robotics/steps.py" in names and "pai_a2e_robotics/configs/driver/a2e_robotics_1cam.yaml" in names
    assert "pai_a2e_robotics = pai_a2e_robotics.model:A2eRoboticsModel" in eps
    info = tmp_path / "info.json"
    run_python("-I", ROOT / "scripts/driver_plugin.py", "inspect", a[0], "--out", info, check=True)
    assert list(json.loads(info.read_text())["models"]) == ["pai_a2e_robotics"]
    cfg = yaml.safe_load((PKG / "configs/driver/a2e_robotics_1cam.yaml").read_text())
    run = yaml.safe_load((PKG / "configs/driver/a2e_robotics_1cam_configs.yaml").read_text())["runtime"]
    sim = run["simulation_config"]
    assert cfg["model"]["model_type"] == "pai_a2e_robotics" and cfg["inference"]["use_cameras"] == [CAM]
    assert sim["skip_driver_during_force_gt"] is True and sim["force_gt_duration_us"] >= 3_500_000
    assert cfg["inference"]["context_length"] * sim["cameras"][0]["frame_interval_us"] >= sim["force_gt_duration_us"]
    clone = alpasim_clone()
    if clone is None:
        pytest.skip("no local AlpaSim clone (set ALPASIM_CLONE)")
    base = ("-I", ROOT / "scripts/driver_plugin.py", "configs", a[0], "--info", info, "--pinned-configs")
    base += (Path(clone) / "src/wizard/configs", "--driver", "a2e_robotics_1cam")
    ok = run_python(*base, "--dest", tmp_path / "c1", "--builtin", capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.strip() == "pai_a2e_robotics", ok.stderr
    plain = run_python(*base, "--dest", tmp_path / "c2", capture_output=True, text=True)
    assert plain.returncode == 1 and "is a built-in driver name" in plain.stderr


def test_settings_take_the_scale_that_the_scene_states(tmp_path):
    """Without a scale in the scene: 1.0 and a WARNING."""
    usdz = tmp_path / "scene.usdz"
    with zipfile.ZipFile(usdz, "w") as z:
        z.writestr("data_info.json", json.dumps({"generic_meta_data": {"src-1": {"scale": 10.0, "units": "m"}}}))
    words = ["--python", "/v/bin/python", "--src", "/c/src", "--worker", "/w.py", "--ref", "a" * 40, "--rev", "b" * 40]
    words += ["--default-instruction", "Move on."]

    def settings(usdz, mode="indoor", instruction=""):
        out = tmp_path / f"{mode}-{instruction or 'none'}.json"
        args = ("-I", DRV / "settings.py", "--out", out, "--usdz", usdz, "--mode", mode, "--instruction", instruction)
        r = run_python(*args, *words, capture_output=True, text=True)
        return r, json.loads(out.read_text()) if r.returncode == 0 else None

    r, doc = settings(usdz, instruction="Go ahead.")
    assert r.stdout == "10\tdata_info.json generic_meta_data.src-1.scale\n" and doc["scale"] == 10.0
    assert (doc["instruction"], doc["instruction_source"], doc["pins"]["a2er_rev"]) == ("Go ahead.", "launch", "b" * 40)
    r, doc = settings(tmp_path / "missing.usdz")
    assert (doc["scale"], doc["scale_from"], doc["instruction"]) == (1.0, "none", "Move on.") and "WARNING" in r.stderr
    r, doc = settings(usdz, "offroad")
    assert doc["instruction"] is None and doc["mode"] == "offroad"
    assert settings(usdz, "offroad", "Go ahead.")[0].returncode == 1 and settings(usdz, "hover")[0].returncode == 1


def test_the_prepare_installs_from_pins_without_the_hf_token_and_runs_no_upstream_code_on_the_host():
    """The venv check and download point all cache.sh hf_cache_env names, token file too, at a private HF home."""
    sh = DRV / "a2er_driver.sh"
    assert subprocess.run(["bash", "-n", str(sh)]).returncode == 0
    text = code_only(sh.read_text()).replace("\\\n", " ")
    assert '[[ "$ref" =~ ^[0-9a-f]{40}$ && "$rev" =~ ^[0-9a-f]{40}$ ]]' in text
    calls = [" ".join(c.split()) for c in re.split(r"&&|\|\||[;{}\n]", text)]
    calls = [c for c in calls if re.search(r'\buv"? sync\b|\buvx\b|timeout \S+ "\$py"', c)]
    assert len(calls) == 3, calls
    for c in calls:
        assert c.startswith("env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN ") and "timeout " in c, c
    sync, check, download = calls
    assert "--locked --no-dev --no-install-project --no-build" in sync
    assert "--extra" not in text and "--all-extras" not in text
    cache_sh = (ROOT / "scripts/cache.sh").read_text()
    names = re.findall(r"\b([A-Z_]+)=", re.search(r"^hf_cache_env\(\) \{(.*?)^\}", cache_sh, re.S | re.M).group(1))
    assert {"HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "HF_TOKEN_PATH"} <= set(names) and 'hfh="$a2er/hf-home"' in text
    for name in names:
        assert f'{name}="$hfh' in check and f'{name}="$hfh' in download, name
    assert re.search(r'\bdownload nvidia/Alpamayo2-Edge-Robotics\s+--revision "\$rev"', download)
    assert "alpamayo2_edge_robotics" not in check.replace("src/alpamayo2_edge_robotics/policy.py", "")
    assert not re.search(r"\bimport\s+alpamayo2_edge_robotics|\bfrom\s+alpamayo2_edge_robotics\b", text)


A2ER = {"DRIVER": "a2e_robotics_1cam"}


def test_the_stage_takes_the_mode_and_the_goal_with_this_driver_on_nurec_only():
    """The billing guard and the wait add the prepare's minutes, and no Edge rule takes the driver."""
    from stacks.sfn_runner import stages as ST

    for p in (A2ER, {**A2ER, "A2ER_MODE": "offroad"}, {**A2ER, "A2ER_MODE": "indoor", "A2ER_INSTRUCTION": "Go on."}):
        got = ST.validate_params("alpasim", p)
        assert {k: got.get(k) for k in p} == p and ST.rule_errors("alpasim", got) == [], p
    for p, why in (
        ({"A2ER_MODE": "indoor"}, "A2ER_MODE needs DRIVER=a2e_robotics_1cam"),
        ({"DRIVER": "vavam", "A2ER_INSTRUCTION": "Go on."}, "A2ER_INSTRUCTION needs DRIVER=a2e_robotics_1cam"),
        ({**A2ER, "A2ER_MODE": "offroad", "A2ER_INSTRUCTION": "Go on."}, "A2ER_INSTRUCTION is the goal of A2ER_MODE"),
        ({**A2ER, "A2ER_MODE": "hover"}, "expected indoor|offroad"),
        ({**A2ER, "A2ER_INSTRUCTION": "Go $(id)"}, "A2ER_INSTRUCTION="),
        *(({**A2ER, "RENDERER": r}, "runs with RENDERER=nurec only") for r in ("omnidreams", "sim-auto", "recorded")),
    ):
        with pytest.raises(ST.InvalidInput, match=re.escape(why)):
            ST.validate_params("alpasim", p)
    assert ST.FORMATS["A2ER_INSTRUCTION"] == ST.FORMATS["NAV_TEXT"]
    assert ST.guard_minutes("alpasim", A2ER)[1] - ST.guard_minutes("alpasim", {})[1] == ST.A2E_GUARD_EXTRA_MIN
    assert "a2e_robotics_1cam" in ST.PREPARED_DRIVERS and "a2e_robotics_1cam" not in ST.A2E_DRIVERS
    assert not A2ER["DRIVER"].startswith("alpamayo2_edge") and A2ER["DRIVER"] in ST.DRIVER_TYPES


def test_the_runner_checks_the_mode_and_the_goal_as_the_stage_does(tmp_path):
    """An instance runs only what it checked itself."""
    from stacks.sfn_runner import stages as ST

    text = (ROOT / "scripts/run_alpasim.sh").read_text()
    assert f"A2ER_INSTRUCTION_RE='^{ST.FORMATS['A2ER_INSTRUCTION']}$'" in text
    block = re.search(r"^A2ER_INSTRUCTION_RE=.*?^fi\n", text, re.S | re.M).group(0)
    script = tmp_path / "check.sh"
    script.write_text(
        'phase() { echo "$*"; }\nA2ER_DRIVER="$1" RENDERER="$2" A2ER_MODE="$3" A2ER_INSTRUCTION="$4"\n'
        + block
        + 'echo "mode=$A2ER_MODE"\n'
    )
    for driver, renderer, mode, goal in (
        ("a2e_robotics_1cam", "nurec", "", ""),
        ("a2e_robotics_1cam", "nurec", "offroad", ""),
        ("a2e_robotics_1cam", "nurec", "", "Go on, then stop."),
        ("a2e_robotics_1cam", "nurec", "offroad", "Go on."),
        ("a2e_robotics_1cam", "nurec", "hover", ""),
        ("a2e_robotics_1cam", "nurec", "", "Go $(id)"),
        ("a2e_robotics_1cam", "omnidreams", "", ""),
        ("vavam", "nurec", "indoor", ""),
    ):
        r = subprocess.run(
            ["bash", str(script), str(int(driver == A2ER["DRIVER"])), renderer, mode, goal],
            capture_output=True,
            text=True,
        )
        p = {"DRIVER": driver, "RENDERER": renderer, "A2ER_MODE": mode, "A2ER_INSTRUCTION": goal}
        try:
            ST.validate_params("alpasim", {k: v for k, v in p.items() if v})
            ok = True
        except ST.InvalidInput:
            ok = False
        assert (r.returncode == 0) is ok, (p, r.stdout, r.stderr)
        assert r.stdout.splitlines()[-1] == f"mode={mode or 'indoor'}" if ok else "FAIL: " in r.stdout, (p, r.stdout)


def test_the_launch_plan_takes_the_mode_as_a_choice(cli_calls):
    """--a2er-mode and --a2er-instruction come from the stage's env rows."""
    from click.testing import CliRunner

    from pipeline_cli import cli

    args = ["launch", "alpasim", "--driver", "a2e_robotics_1cam", "--a2er-mode", "offroad", "--region", "us-east-2"]
    r = CliRunner().invoke(cli.root, args)
    assert r.exit_code == 0, r.output
    assert cli_calls[-1]["options"] == {"DRIVER": "a2e_robotics_1cam", "A2ER_MODE": "offroad", "DRY_RUN": "1"}
    seen = len(cli_calls)
    bad = CliRunner().invoke(cli.root, [*args[:5], "hover", *args[6:]])
    assert bad.exit_code == 2 and "--a2er-mode" in bad.output and len(cli_calls) == seen, bad.output
    help_text = CliRunner().invoke(cli.root, ["launch", "alpasim", "--help"]).output
    assert "--a2er-mode [indoor|offroad]" in help_text and "--a2er-instruction TEXT" in help_text
    assert "OneWay Noncommercial License" in help_text


def test_the_pins_reach_pins_env_with_their_licence_rows_and_neither_is_gated_or_cached():
    from stacks import pins

    recs = {r.name: r for r in pins.records()}
    env = pins.env()
    licences = (ROOT / "THIRD_PARTY_LICENSES.md").read_text()
    runner = (DRV / "a2er_driver.sh").read_text()
    for name, repo in (
        ("A2ER_REF", "https://github.com/NVlabs/alpamayo2-edge-robotics.git"),
        ("A2ER_REV", "nvidia/Alpamayo2-Edge-Robotics"),
    ):
        r = recs[name]
        assert r.meta["repo"] == repo and re.fullmatch(r"[0-9a-f]{40}", r.value) and env[f"PIN_{name}"] == r.value
        row = next(x for x in licences.splitlines() if f"`{r.value[:12]}` (`{name}`)" in x)
        assert r.value in row, name  # the licence source is read at the pin
        assert f"PIN_{name}" in runner, name
    assert "nvidia/Alpamayo2-Edge-Robotics" not in {e["repo"] for e in pins.HF_GATED}
    assert "nvidia/Alpamayo2-Edge-Robotics" not in {m["repo_id"] for m in pins.cache_manifest()["models"].values()}


def test_a_direct_launch_compares_every_deployed_file_that_the_driver_runs():
    """A stale deployed copy stops the launch before any GPU starts."""
    text = code_only((ROOT / "bin/run-gpu.sh").read_text()).replace("\\\n", " ")
    (line,) = re.findall(r'if \[ "\$\{DRIVER:-\}" = a2e_robotics_1cam \]; then\s+require_deployed ([^\n]+)', text)
    named = set(line.split())
    wheel = load_module("a2er_build_wheel", EDGE / "build_wheel.py").files(str(DRV / "plugin"), "pai_a2e_robotics")
    assert {"pai_a2e_robotics/__init__.py", "pai_a2e_robotics/configs/__init__.py"} <= set(wheel)
    want = {f"alpasim_a2er_driver/plugin/{f}" for f in wheel}
    want |= {f.relative_to(ROOT / "scripts").as_posix() for f in checkout_files(DRV) if f.name != "README.md"}
    want |= {"alpasim_a2e_driver/a2e_driver.sh", "alpasim_a2e_driver/build_wheel.py", "own_scene.sh"}
    want |= {"run_alpasim.sh", "driver_plugin.sh", "driver_plugin.py"}
    assert named == want, sorted(named ^ want)
    assert all((ROOT / "scripts" / f).is_file() for f in named)

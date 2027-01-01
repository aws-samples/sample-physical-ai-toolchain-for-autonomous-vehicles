"""The steps of each AlpaSim rollout as its driver saw them (scripts/flywheel/rollout_steps.py, design byo-models D2).

Offline, with made-up rollout logs."""

import hashlib
import json
import re
import shutil
import struct
import sys
import time

from helpers import ROOT, SETTINGS_ENV, code_only, load_module, run_bash, write_exe
from test_rollout_facts import _asl, _field, _pinned_alpasim, _pose, _varint

RS = load_module("rollout_steps_test", ROOT / "scripts/flywheel/rollout_steps.py")
STEP = 100_000
JPEG = b"\xff\xd8\xff\xe0" + b"j" * 60
PNG = b"\x89PNG\r\n\x1a\n" + b"p" * 60


def _doubles(num: int, values: list) -> bytes:
    """A packed repeated double, as proto3 writes it."""
    return _field(num, struct.pack(f"<{len(values)}d", *values))


def _double(num: int, v: float) -> bytes:
    return _varint(num << 3 | 1) + struct.pack("<d", v)


def _traj(poses: list) -> bytes:
    """A common.Trajectory of (t_us, x, y, yaw)."""
    return b"".join(_field(1, _field(1, _pose(x, y, a)) + _field(2, t)) for t, x, y, a in poses)


def _camera(name: bytes = b"camera_front_wide_120fov") -> bytes:
    """An AvailableCamera: an OpenCV pinhole camera of 640x480 with a rolling shutter."""
    pinhole = (
        _double(1, 320.5)
        + _double(2, 240.5)
        + _double(3, 500.0)
        + _double(4, 501.0)
        + _doubles(5, [-0.1, 0.01, 0.0])
        + _doubles(6, [0.001, -0.002])
    )
    spec = _field(3, pinhole) + _field(5, name) + _varint(7 << 3) + _varint(480) + _varint(8 << 3) + _varint(640)
    spec += _varint(9 << 3) + _varint(1)  # ROLLING_TOP_TO_BOTTOM
    return _field(1, spec) + _field(2, _pose(1.5, 0.0, 0.0)) + _field(3, name)


def _image(name: bytes, start: int, data: bytes) -> bytes:
    return _field(1, b"session") + _field(
        3, _field(2, start) + _field(3, start + 31_000) + _field(4, data) + _field(5, name)
    )


def _log(
    steps: int = 2, camera: bytes = b"camera_front_wide_120fov", warmup: tuple | None = None, extra: tuple = ()
) -> bytes:
    """One camera. Each step has a JPEG frame and a frame that is not JPEG or PNG. warmup: (render start, force-GT
    duration). extra: LogEntry (field, body) pairs. Ends with two duplicate frames and a truncated entry."""
    # scene.source.clip.clip_id of AlpaSim 0fceec9 (SessionMetadata 11, SceneInfo 4, DataSource 1, ClipDataSource 1)
    scene = _field(11, _field(4, _field(1, _field(1, b"nurec-scene"))))
    session = _field(1, b"session") + _field(5, 1_000_000) + _field(6, STEP) + scene
    md = _field(1, session + (_field(10, warmup[0]) if warmup else b"")) + (_field(3, warmup[1]) if warmup else b"")
    md += _field(6, _pose(1.5, 0.0, 0.0)) + _field(7, _traj([(i * STEP, i * 1.0, 0.0, 0.0) for i in range(steps + 5)]))
    out = [(1, md), (10, _field(1, b"session") + _field(5, _field(1, _field(3, _camera(camera)))))]
    for i in range(steps):
        t = i * STEP
        dyn = _field(2, _field(1, 1.0) + _field(2, 0.0) + _field(3, 0.0))
        out += [
            (11, _image(camera, t, JPEG + bytes([i]))),
            (11, _image(camera, t + 1, b"RAW!" * 8)),
            (12, _field(1, b"session") + _field(3, _traj([(t, i * 1.0, 0.0, 0.0)])) + _field(5, dyn)),
            (17, _field(1, b"session") + _field(3, _field(1, _field(1, 5.0) + _field(2, 0.5)) + _field(2, t))),
            (4, _field(1, b"session") + _field(3, t) + _field(4, t + STEP)),
            (5, _field(2, _traj([(t + STEP, i + 1.0, 0.0, 0.0), (t + 2 * STEP, i + 2.0, 0.1, 0.0)]))),
        ]
    out += extra
    out.append((11, _image(camera, 0, JPEG + b"\x00")))  # the frame of step 0 again
    out.append((11, _image(camera, 0, PNG)))  # and as a PNG
    return _asl(out) + struct.pack(">L", 999) + b"\x0a"


def _read(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def test_the_steps_of_a_rollout_are_what_its_driver_got(tmp_path):
    """A frame is the bytes that the driver got, JPEG or PNG only. SHA256SUMS and the index pin every file."""
    root = tmp_path / "rollouts"
    (root / "clipgt-a" / "r0").mkdir(parents=True)
    (root / "clipgt-a" / "r0" / "rollout.asl").write_bytes(_log(3))
    out = tmp_path / "steps"
    index = RS.extract(root, out)
    assert index["refused"] == []
    (entry,) = index["rollouts"]
    assert (entry["steps"], entry["frames"], entry["frames_skipped"], entry["frames_duplicate"]) == (3, 3, 3, 2)
    assert (entry["ego_poses"], entry["logged_poses"], entry["cameras"]) == (3, 8, 1)
    d = out / "clipgt-a" / "r0"
    assert sorted(p.name for p in (d / "frames/camera_front_wide_120fov").iterdir()) == [
        "0.jpg",
        "100000.jpg",
        "200000.jpg",
    ]
    assert (d / "frames/camera_front_wide_120fov/0.jpg").read_bytes() == JPEG + b"\x00"  # the first frame stays
    steps = _read(d / "steps.jsonl")
    assert [s["step"] for s in steps] == [0, 1, 2]
    s1 = steps[1]
    assert (s1["time_now_us"], s1["time_query_us"]) == (STEP, 2 * STEP)
    assert s1["frames"] == [
        {
            "camera": "camera_front_wide_120fov",
            "frame_start_us": STEP,
            "frame_end_us": STEP + 31_000,
            "file": f"frames/camera_front_wide_120fov/{STEP}.jpg",
        }
    ]
    assert (d / s1["frames"][0]["file"]).read_bytes() == JPEG + b"\x01"
    assert s1["route"]["timestamp_us"] == STEP and s1["route"]["waypoints"] == [[5.0, 0.5, 0.0]]
    assert [p["timestamp_us"] for p in s1["plan"]] == [2 * STEP, 3 * STEP]
    assert s1["plan"][1]["pose"][:3] == [3.0, 0.10000000149011612, 0.0]  # floats of AlpaSim's Vec3
    ego = _read(d / "ego.jsonl")
    assert [e["timestamp_us"] for e in ego] == [0, STEP, 2 * STEP]
    assert ego[0]["dynamic"]["linear_velocity"] == [1.0, 0.0, 0.0]
    assert [p["timestamp_us"] for p in _read(d / "logged.jsonl")] == [i * STEP for i in range(8)]
    cal = json.loads((d / "calibration.json").read_text())
    (cam,) = cal["cameras"]
    assert (cam["model"], cam["resolution_w"], cam["resolution_h"], cam["shutter"]) == (
        "opencv_pinhole",
        640,
        480,
        "ROLLING_TOP_TO_BOTTOM",
    )
    assert cam["params"]["focal_length_y"] == 501.0 and cam["params"]["radial_coeffs"] == [-0.1, 0.01, 0.0]
    assert cam["params"]["tangential_coeffs"] == [0.001, -0.002] and cam["rig_to_camera"][0] == 1.5
    assert cal["session"]["scene_id"] == "nurec-scene" and cal["frames"] == RS.FRAMES
    # no render start or force-GT duration: the warm-up is unknown, never false
    assert [s["warmup"] for s in steps] == [None, None, None]
    assert (cal["session"]["render_start_timestamp_us"], cal["session"]["force_gt_duration_us"]) == (None, None)
    assert cal["session"]["egomotion_error_model"] is False and entry["egomotion_error_model"] is False
    sums = (d / "SHA256SUMS").read_text()
    for line in sums.splitlines():
        h, name = line.split("  ", 1)
        assert hashlib.sha256((d / name).read_bytes()).hexdigest() == h
    assert {"steps.jsonl", "ego.jsonl", "logged.jsonl", "calibration.json"} <= {
        x.split("  ", 1)[1] for x in sums.splitlines()
    }
    assert entry["sha256"] == hashlib.sha256(sums.encode()).hexdigest()
    assert json.loads((out / "index.json").read_text()) == index


def test_each_step_is_marked_warm_up_until_alpasim_s_handover(tmp_path):
    """The runtime drops the plan of a warm-up step. The handover is render start + force-GT duration, included."""
    root = tmp_path / "rollouts"
    (root / "clipgt-a" / "r0").mkdir(parents=True)
    (root / "clipgt-a" / "r0" / "rollout.asl").write_bytes(_log(4, warmup=(2 * STEP, STEP)))
    RS.extract(root, tmp_path / "steps")
    d = tmp_path / "steps" / "clipgt-a" / "r0"
    steps = _read(d / "steps.jsonl")
    assert [(s["time_query_us"], s["warmup"]) for s in steps] == [
        (STEP, False),
        (2 * STEP, True),
        (3 * STEP, True),
        (4 * STEP, False),
    ]
    assert list(steps[0])[:4] == ["step", "time_now_us", "time_query_us", "warmup"]
    session = json.loads((d / "calibration.json").read_text())["session"]
    assert (session["render_start_timestamp_us"], session["force_gt_duration_us"]) == (2 * STEP, STEP)


def test_each_rollout_says_whether_alpasim_ran_an_egomotion_error_model(tmp_path):
    """True only for a pose that is not the identity. An entry that cannot be read gives null, never a refused
    rollout."""
    identity = (16, _field(1, _pose(0.0, 0.0, 0.0)) + _field(2, STEP))
    error = (16, _field(1, _pose(0.3, 0.0, 0.01)) + _field(2, 2 * STEP))
    unreadable, no_rotation = (16, _field(1, b"\x0a\x05")), (16, _field(2, STEP))
    root = tmp_path / "rollouts"
    for rid, extra in (
        ("none", ()),
        ("identity", (identity, identity)),
        ("error", (identity, error, unreadable)),
        ("unreadable", (identity, unreadable)),
        ("no-rotation", (no_rotation,)),
    ):
        (root / "clipgt-a" / rid).mkdir(parents=True)
        (root / "clipgt-a" / rid / "rollout.asl").write_bytes(_log(1, extra=extra))
    index = RS.extract(root, tmp_path / "steps")
    assert index["refused"] == []
    got = {e["rollout_id"]: e["egomotion_error_model"] for e in index["rollouts"]}
    assert got == {"none": False, "identity": False, "error": True, "unreadable": None, "no-rotation": None}
    for rid, want in got.items():
        cal = json.loads((tmp_path / "steps/clipgt-a" / rid / "calibration.json").read_text())
        assert cal["session"]["egomotion_error_model"] is want and cal["session"]["scene_id"] == "nurec-scene"


def test_a_log_that_breaks_a_rule_refuses_its_rollout_never_the_run(tmp_path):
    """A refused rollout loses its folder and gets a one-line reason. A linked rollout folder is skipped."""
    root = tmp_path / "rollouts"
    for rid, body in (
        ("good", _log(1)),
        ("bad-camera", _log(1, camera=b"../../etc")),
        ("malformed", struct.pack(">L", 6) + _varint(4 << 3 | 2) + _varint(200) + b"xyz"),
        ("no-steps", _asl([(1, b"")])),
    ):
        (root / "clipgt-a" / rid).mkdir(parents=True)
        (root / "clipgt-a" / rid / "rollout.asl").write_bytes(body)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "rollout.asl").write_bytes(_log(1))
    (root / "clipgt-a" / "linked").symlink_to(tmp_path / "elsewhere")
    out = tmp_path / "steps"
    index = RS.extract(root, out)
    assert [r["rollout_id"] for r in index["rollouts"]] == ["good"]
    why = {r["rollout_id"]: r["why"] for r in index["refused"]}
    assert set(why) == {"bad-camera", "malformed", "no-steps"}
    assert "folder name" in why["bad-camera"] and "driver step" in why["no-steps"]
    assert all("\n" not in w and len(w) <= 160 for w in why.values())
    assert sorted(p.name for p in (out / "clipgt-a").iterdir()) == ["good"]
    assert not list(out.rglob("etc"))


def test_a_dynamic_state_that_is_not_finite_is_null_and_counted(tmp_path):
    """AlpaSim can leave a dynamic state that it did not compute as NaN. A route waypoint that is not finite still
    refuses its rollout."""
    nan, t = float("nan"), 50_000
    dyn = _field(3, _field(1, nan) + _field(2, 0.0) + _field(3, 0.0))  # linear_acceleration.x is NaN
    ego = (12, _field(1, b"session") + _field(3, _traj([(t, 0.5, 0.0, 0.0)])) + _field(5, dyn))
    route = (17, _field(1, b"session") + _field(3, _field(1, _field(1, nan) + _field(2, 0.5)) + _field(2, t)))
    root = tmp_path / "rollouts"
    for rid, extra in (("nan-dynamic", (ego,)), ("nan-route", (route,))):
        (root / "clipgt-a" / rid).mkdir(parents=True)
        (root / "clipgt-a" / rid / "rollout.asl").write_bytes(_log(2, extra=extra))
    index = RS.extract(root, tmp_path / "steps")
    (entry,) = index["rollouts"]
    assert (entry["rollout_id"], entry["nonfinite_dynamic"], entry["ego_poses"]) == ("nan-dynamic", 1, 3)
    rows = {e["timestamp_us"]: e for e in _read(tmp_path / "steps/clipgt-a/nan-dynamic/ego.jsonl")}
    assert rows[t]["dynamic"] is None and rows[t]["pose"][0] == 0.5
    assert rows[0]["dynamic"]["linear_velocity"] == [1.0, 0.0, 0.0]
    (refused,) = index["refused"]
    assert refused["rollout_id"] == "nan-route" and refused["why"] == "Route.waypoints is not finite"


def test_the_nan_waypoints_that_pad_a_short_route_are_null(tmp_path):
    """AlpaSim pads a short route with NaN waypoints (RouteGenerator.prepare_for_policy). A padding waypoint before a
    real one still refuses its rollout."""
    nan, t = float("nan"), 2 * STEP
    pad, real = _field(1, nan) + _field(2, nan) + _field(3, nan), _field(1, 5.0) + _field(2, 0.5)

    def step(*points):
        route = _field(1, b"session") + _field(3, b"".join(_field(1, p) for p in points) + _field(2, t))
        request = _field(1, b"session") + _field(3, t) + _field(4, t + STEP)
        return (17, route), (4, request), (5, _field(2, _traj([(t + STEP, 3.0, 0.0, 0.0)])))

    root = tmp_path / "rollouts"
    for rid, points in (("padded", (real, pad, pad)), ("gap", (real, pad, real))):
        (root / "clipgt-a" / rid).mkdir(parents=True)
        (root / "clipgt-a" / rid / "rollout.asl").write_bytes(_log(2, extra=step(*points)))
    index = RS.extract(root, tmp_path / "steps")
    (entry,) = index["rollouts"]
    assert entry["rollout_id"] == "padded" and entry["steps"] == 3
    last = _read(tmp_path / "steps/clipgt-a/padded/steps.jsonl")[-1]
    assert last["route"] == {"timestamp_us": t, "waypoints": [[5.0, 0.5, 0.0], None, None]}
    (refused,) = index["refused"]
    assert refused["rollout_id"] == "gap" and refused["why"] == "Route.waypoints is not finite"


def test_the_frames_of_a_run_have_a_limit(tmp_path, monkeypatch):
    """The rollouts before the one that passes the limit keep their frames."""
    root = tmp_path / "rollouts"
    for rid in ("r0", "r1"):
        (root / "clipgt-a" / rid).mkdir(parents=True)
        (root / "clipgt-a" / rid / "rollout.asl").write_bytes(_log(2))
    monkeypatch.setattr(RS, "MAX_TOTAL_BYTES", 2 * len(JPEG) + 10)
    index = RS.extract(root, tmp_path / "steps")
    assert [r["rollout_id"] for r in index["rollouts"]] == ["r0"]
    assert "would pass" in index["refused"][0]["why"]


def test_a_refused_rollout_gives_its_frames_back_to_the_runs_limit(tmp_path, monkeypatch):
    """The limit is on the frames that the run keeps, so a later rollout that fits keeps its steps."""
    root = tmp_path / "rollouts"
    for rid, steps in (("r0", 1), ("r1", 2), ("r2", 1)):
        (root / "clipgt-a" / rid).mkdir(parents=True)
        (root / "clipgt-a" / rid / "rollout.asl").write_bytes(_log(steps))
    monkeypatch.setattr(RS, "MAX_TOTAL_BYTES", 2 * len(JPEG) + 10)
    index = RS.extract(root, tmp_path / "steps")
    assert [r["rollout_id"] for r in index["rollouts"]] == ["r0", "r2"]
    assert [r["rollout_id"] for r in index["refused"]] == ["r1"] and "would pass" in index["refused"][0]["why"]


def test_the_camera_model_is_the_member_of_the_oneof_that_comes_last():
    """CameraSpec's camera_param is a oneof: as protobuf reads it, the last member in the message wins, whatever the
    decoder's order of the models."""
    pinhole, fisheye = _double(3, 500.0) + _double(4, 501.0), _double(3, 300.0) + _double(4, 301.0)
    for spec, want in (
        (_field(4, fisheye) + _field(3, pinhole), ("opencv_pinhole", 501.0)),
        (_field(3, pinhole) + _field(4, fisheye), ("opencv_fisheye", 301.0)),
    ):
        got = RS._camera_model(RS.RF.fields(spec))
        assert (got["model"], got["params"]["focal_length_y"]) == want


def test_main_prints_counts_only(tmp_path, capsys):
    root = tmp_path / "rollouts"
    (root / "clipgt-a" / "r0").mkdir(parents=True)
    (root / "clipgt-a" / "r0" / "rollout.asl").write_bytes(_log(2))
    assert RS.main([str(root), str(tmp_path / "steps")]) == 0
    assert capsys.readouterr().out == "rollout steps: 1 rollout(s), 2 step(s), 2 frame(s); 0 refused\n"
    assert RS.main([str(root)]) == 2


def test_the_step_fields_are_those_of_the_pinned_alpasim():
    """Field numbers, the camera models' doubles and the enum words in their order."""
    show = _pinned_alpasim()
    names = ("logging", "egodriver", "sensorsim", "common", "runtime")
    protos = {n: show(f"src/grpc/alpasim_grpc/v0/{n}.proto") for n in names}

    def block(name: str) -> str:
        text = next(t for t in protos.values() if re.search(rf"\b(message|enum) {name} {{", t))
        m = re.search(rf"\b(message|enum) {name} {{", text)
        i, depth = m.end() - 1, 0
        for j in range(i, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                return text[i:j]
        raise AssertionError(name)

    for name, fields_ in {**RS.FIELDS, "LogEntry": RS.ENTRIES}.items():
        for field, num in fields_.items():
            assert re.search(rf"\b{field}\s*=\s*{num}\s*[;\[]", block(name)), (name, field, num)
    for name in ("FthetaCameraParam", "OpenCVPinholeCameraParam", "OpenCVFisheyeCameraParam", "LinearCde"):
        for field in RS.FIELDS[name]:
            if field not in ("reference_poly", "linear_cde"):
                assert re.search(rf"\bdouble {field} = ", block(name)), (name, field)
    for enum, words in (("ShutterType", RS.SHUTTERS), ("PolynomialType", RS.POLYS)):
        assert re.findall(r"\b([A-Z][A-Z0-9_]+) = (\d+);", block(enum)) == [(w, str(i)) for i, w in enumerate(words)]
    assert re.findall(r"\b([A-Z]+) = (\d+);", block("ReferencePolynomial")) == [
        (w, str(i)) for i, w in enumerate(RS.WINDSHIELD_POLYS)
    ]
    assert "fixed64 frame_start_us = 2;" in block("CameraImage") and "bytes image_bytes = 4;" in block("CameraImage")
    assert "fixed64 force_gt_duration = 3;" in block("RolloutMetadata")
    assert "fixed64 render_start_timestamp_us = 10;" in block("SessionMetadata")
    assert "common.PoseAtTime egomotion_estimate_error = 16;" in block("LogEntry")


def test_the_warm_up_rule_is_that_of_the_pinned_runtime():
    """The target time is the request's time_query_us. The runtime logs both values in the metadata that warmup()
    reads."""
    show = _pinned_alpasim()
    rt = "src/runtime/alpasim_runtime/"
    flat = {p: " ".join(show(rt + p).split()) for p in ("unbound_rollout.py", "events/policy.py", "event_loop.py")}
    unbound, policy, loop = flat.values()
    assert "closed_loop_start_us = render_start_us + simulation_config.force_gt_duration_us" in unbound
    assert "force_gt_period = range( timing.render_start_timestamp_us, timing.closed_loop_start_us + 1, )" in unbound
    assert "render_start_timestamp_us=self.render_start_timestamp_us," in unbound  # get_log_metadata
    assert "target_time_us = step_start_us + self.interval_us" in policy
    assert "state.step_context.force_gt = target_time_us in state.unbound.force_gt_period" in policy
    assert "time_query_us=target_time_us," in policy
    assert "force_gt_duration=self.unbound.force_gt_duration_us," in loop


def test_the_runner_uploads_the_steps_to_the_run_folder(tmp_path):
    """KEEP_STEPS=1, also on a plugin run: the host's python3 -I reads the logs, never the AlpaSim venv. A failure only
    warns, because run.json must still be written before the billing guard."""
    text = (ROOT / "scripts/run_alpasim.sh").read_text()
    calls = [ln for ln in code_only(text).splitlines() if "record_rollout_steps tutorial" in ln]
    assert calls and all('"$KEEP_STEPS" = 1' in ln and "PLUGIN" not in ln for ln in calls)
    # no container that plugin code can reach runs while the host decodes the logs
    assert text.index("driver_plugin_stop || exit 1") < text.index(calls[0])
    fn = re.search(r"^record_rollout_steps\(\) \{.*?^\}\n", text, re.S | re.M).group(0)
    assert "uv run" not in fn and "python3 -I" in fn
    stub = tmp_path / "stub"
    stub.mkdir()
    code = f'cp "{ROOT}/scripts/${{3#s3://b/code/scripts/}}" "$4"'
    write_exe(
        stub,
        "aws",
        f'case "$2" in cp) {code};;\n  sync) echo "SYNC $*"; [ -z "${{FAIL_SYNC:-}}" ] || exit 1\n'
        f'    cp -R "$3" "{tmp_path}/uploaded";; esac\n',
    )
    write_exe(stub, "timeout", 'shift; exec "$@"\n')
    write_exe(stub, "python3", f'exec "{sys.executable}" "$@"\n')
    (tmp_path / "tutorial/rollouts/clipgt-a/r0").mkdir(parents=True)
    (tmp_path / "tutorial/rollouts/clipgt-a/r0/rollout.asl").write_bytes(_log(2))
    script = (
        f'phase() {{ echo "PHASE $*"; }}; run_record() {{ echo "RECORD $1 $2 $3 $4"; }}; BUCKET=b S3=s3://b/runs/x\n'
        f"{fn}record_rollout_steps tutorial"
    )

    def run(guard_s: int = 3600, **more: str) -> str:
        env = {
            **SETTINGS_ENV,
            "PATH": f"{stub}:/usr/bin:/bin:/sbin",
            "HOME": str(tmp_path),
            "GUARD_END": str(int(time.time()) + guard_s),
            **more,
        }
        r = run_bash(script, cwd=tmp_path, capture_output=True, text=True, timeout=60, env=env)
        assert r.returncode == 0, r.stderr
        assert not list(tmp_path.glob(".pai-steps.*"))  # the work folder, next to the rollouts, is gone
        return r.stdout

    assert "PHASE WARNING: no time left before the billing guard: no steps/" in run(guard_s=600 + 30)
    assert not (tmp_path / "uploaded").exists()
    # a failed upload records nothing. The export's reason points at the WARNING line.
    out = run(FAIL_SYNC="1")
    assert "PHASE WARNING: no steps/: the upload of steps/ failed or ran out of time" in out and "RECORD" not in out
    out = run()
    index = (tmp_path / "uploaded/index.json").read_bytes()
    assert "SYNC s3 sync" in out and "s3://b/runs/x/steps/ --quiet --no-follow-symlinks" in out
    assert f"RECORD output s3://b/runs/x/steps/ rollout_steps sha256:{hashlib.sha256(index).hexdigest()}" in out
    assert "PHASE rollout steps: 1 rollout(s), 2 step(s), 2 frame(s); 0 refused" in out
    assert (tmp_path / "uploaded/clipgt-a/r0/steps.jsonl").is_file()
    shutil.rmtree(tmp_path / "uploaded")
    shutil.move(tmp_path / "tutorial/rollouts", tmp_path / "real")
    (tmp_path / "tutorial/rollouts").symlink_to(tmp_path / "real")
    out = run()
    assert "PHASE WARNING: no tutorial/rollouts/: no steps/" in out and "SYNC" not in out


def test_the_scene_id_is_the_clip_of_the_scene():
    """A log without SessionMetadata.scene has no scene ID."""
    new = _field(1, b"s") + _field(11, _field(4, _field(1, _field(1, b"clipgt-a"))))
    assert RS._scene_id(RS.RF.fields(new)) == "clipgt-a"
    assert RS._scene_id(RS.RF.fields(_field(1, b"s"))) == ""

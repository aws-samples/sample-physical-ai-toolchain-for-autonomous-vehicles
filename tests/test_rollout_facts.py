"""The facts of each AlpaSim rollout (scripts/flywheel/rollout_facts.py), offline with made-up rows and logs.

The batch and mining read only the checked forms."""

import json
import math
import re
import struct
import subprocess
import sys

import pytest

from helpers import ALPASIM_PIN, ROOT, alpasim_clone, code_only, load_module, run_bash, run_python, write_exe

RF = load_module("rollout_facts_test", ROOT / "scripts/flywheel/rollout_facts.py")
AL = load_module("rollout_facts_test_library", ROOT / "scripts/alpasim_library.py")
STEP = 100_000


def _rows(rid: str, **series) -> list:
    """Long-form rows of one rollout of clipgt-a: one per metric and step (step i at i x STEP us)."""
    return [
        {"name": name, "timestamps_us": i * STEP, "values": v, "clipgt_id": "clipgt-a", "rollout_id": rid}
        for name, values in series.items()
        for i, v in enumerate(values)
    ]


def _varint(n: int) -> bytes:
    out = b""
    while True:
        out, n = out + bytes([(n & 0x7F) | (0x80 if n > 0x7F else 0)]), n >> 7
        if not n:
            return out


def _field(num: int, v) -> bytes:
    """One protobuf field: bytes (a message or string), a float (fixed32) or a timestamp (fixed64)."""
    if isinstance(v, bytes):
        return _varint(num << 3 | 2) + _varint(len(v)) + v
    if isinstance(v, float):
        return _varint(num << 3 | 5) + struct.pack("<f", v)
    return _varint(num << 3 | 1) + struct.pack("<Q", v)


def _pose(x: float, y: float, yaw: float, z: float = 0.0) -> bytes:
    vec = b"".join(_field(k, float(v)) for k, v in ((1, x), (2, y), (3, z)))
    return _field(1, vec) + _field(2, _field(1, math.cos(yaw / 2)) + _field(4, math.sin(yaw / 2)))


def _asl(entries: list[tuple[int, bytes]]) -> bytes:
    """rollout.asl: each LogEntry (its one oneof field) after its 4-byte big-endian size."""
    return b"".join(struct.pack(">L", len(e)) + e for e in (_field(num, body) for num, body in entries))


def _pinned_alpasim():
    """show(path) of AlpaSim at the pin, from a local clone. Skips without one: nothing is fetched."""
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")

    def show(p: str) -> str:
        return subprocess.run(
            ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{p}"], capture_output=True, text=True, check=True
        ).stdout

    return show


def _circle_log(steps: int) -> bytes:
    """The driver follows the log on a 20 m circle at 10 m/s, the EGO box 1.5 m ahead of the rig. Also another actor,
    controller states, an unread image and a truncated entry."""
    r, v, ahead = 20.0, 10.0, 1.5

    def rig(t: float) -> tuple:
        a = v * t / r
        return r * math.sin(a), r * (1 - math.cos(a)), a

    md = _field(6, _pose(ahead, 0.0, 0.0, 0.8)) + _field(
        7, b"".join(_field(1, _field(1, _pose(*rig(i / 10))) + _field(2, i * STEP)) for i in range(steps))
    )
    out = [(1, md), (11, b"\xff" * 4096)]
    for i in range(steps):
        x, y, a = rig(i / 10)
        box = _field(1, b"EGO") + _field(2, _pose(x + ahead * math.cos(a), y + ahead * math.sin(a), a))
        out += [
            (2, _field(1, i * STEP) + _field(2, _field(1, b"car-1") + _field(2, _pose(0, 0, 0))) + _field(2, box)),
            (15, _field(6, _field(1, i * STEP) + _field(4, _field(3, _field(1, -0.4) + _field(2, 5.0))))),
        ]
    return _asl(out) + struct.pack(">L", 999) + b"\x0a"


def test_the_kinematics_of_a_rollout_measure_the_driver_and_the_log_alike_from_its_log(tmp_path):
    """Both sides measure alike only once the log moves into the box frame: in the rig frame the box's offset would
    give 0, not ω² x 1.5 m lengthwise. Untrusted: a link, a malformed entry or no log gives no kinematics, never a
    failed file."""
    root = tmp_path / "rollouts"
    (root / "clipgt-a/r0").mkdir(parents=True)
    (root / "clipgt-a/r0" / RF.ASL).write_bytes(_circle_log(101))
    rows = _rows("r0", eval_relevant=[0] * 10 + [1] * 91) + _rows("r1", eval_relevant=[1] * 5)
    doc = json.loads(json.dumps(RF.facts(rows, root)))
    k = RF.own_measures(doc)[("clipgt-a", "r0")]
    assert (k["estimator"], k["rms"], k["step_ms"], k["window_us"]) == (
        "poses",
        "unweighted",
        100.0,
        [10 * STEP, 100 * STEP],
    )
    for side in ("driver", "log"):  # the box: v²/r = 5 m/s² across, ω² x 1.5 m = 0.375 m/s² back
        assert k[side]["acc_lat_rms_mps2"] == pytest.approx(5.0, rel=0.01), side
        assert k[side]["acc_lon_rms_mps2"] == pytest.approx(0.375, rel=0.05), side
        assert k[side]["decel_peak_mps2"] == pytest.approx(0.375, rel=0.05), side
    assert k["controller"]["acc_lon_rms_mps2"] == pytest.approx(0.4) and "yaw_reversals_per_min" not in k["controller"]
    assert ("clipgt-a", "r1") not in RF.own_measures(doc)  # no log
    assert "kinematics" not in RF.check(doc)[("clipgt-a", "r0")]  # mining's facts stay unchanged
    asl = RF.read_asl(root / "clipgt-a/r0" / RF.ASL)
    assert len(asl["ego"]) == len(asl["logged"]) == len(asl["accel"]) == 101
    # untrusted: a malformed entry, a link, a block of another form
    (root / "clipgt-a/r0" / RF.ASL).write_bytes(_asl([(2, b"\xff\xff")]))
    assert RF.facts(rows, root)["rollouts"][0]["kinematics"] is None
    (root / "clipgt-a/r0" / RF.ASL).unlink()
    (root / "clipgt-a/r0" / RF.ASL).symlink_to(tmp_path / "elsewhere.asl")
    assert RF.asl_path(root, "clipgt-a", "r0") is None
    assert RF.kinematics_entry({**k, "estimator": "controller"}) is None
    assert RF.kinematics_entry({**k, "driver": {**k["driver"], "acc_lon_rms_mps2": math.inf}}) is None


def test_the_rollout_log_fields_are_those_of_the_pinned_alpasim():
    """Also the log's framing and path, the EGO ID and the eval's move into the box frame."""
    show = _pinned_alpasim()
    protos = {n: show(f"src/grpc/alpasim_grpc/v0/{n}.proto") for n in ("logging", "common", "controller")}

    def block(name: str) -> str:  # the body of `message <name> {`, with its nested messages
        text = next(t for t in protos.values() if f"message {name} {{" in t)
        i, depth = text.index(f"message {name} {{") + len(f"message {name} "), 0
        for j in range(i, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                return text[i:j]
        raise AssertionError(name)

    for name, fields_ in {**RF.ASL_FIELDS, "LogEntry": RF.ASL_ENTRIES}.items():
        for field, num in fields_.items():
            assert re.search(rf"\b{field}\s*=\s*{num}\s*[;\[]", block(name)), (name, field, num)
    for name in ("Vec3", "Quat"):  # floats are fixed32, timestamps fixed64
        assert all(re.search(rf"\bfloat {f} = {n};", block(name)) for f, n in RF.ASL_FIELDS[name].items())
    for name in ("ActorPoses", "PoseAtTime", "PropagatedState"):
        assert re.search(r"\bfixed64 timestamp_us = \d+;", block(name)), name
    assert 'struct.pack(">L", len(message_binary))' in show("src/utils/alpasim_utils/logs.py")
    loop = show("src/runtime/alpasim_runtime/event_loop.py")
    assert f'os.path.join(self._rollout_dir(), "{RF.ASL}")' in loop and "self.unbound.rollout_uuid" in loop
    acc = show("src/eval/src/eval/accumulator.py")
    assert ".transform(self._ego_coords_rig_to_aabb_center, is_relative=True)" in acc and '"EGO"' in acc


def test_event_times_follow_alpasim_s_cuts_in_its_order():
    """The window ends at the first contact, so a rear contact first gives no at-fault time. The video second is the
    step's index x the median step. no_motion needs a logged ego that moved."""
    on = [0, 0, 1, 1, 1, 1, 1, 1]
    rows = (
        _rows(
            "rear-first",
            eval_relevant=on,
            collision_front=[0, 1, 0, 0, 0, 0, 1, 0],  # a warm-up contact
            collision_any=[0, 1, 0, 0, 1, 0, 1, 0],
            collision_rear=[0, 0, 0, 0, 1, 0, 0, 0],
        )
        + _rows(
            "off-log",
            eval_relevant=on,
            dist_to_gt_trajectory=[0, 0, 0, 4.0, 5, 5, 5, 5],
            wrong_lane=[0, 0, 0, 1, 0, 0, 0, 0],
            offroad=[0, 0, 0, 0, 1, 1, 1, 1],
            dist_traveled_m=[0, 0, 2, 6, 9, 12, 15, 18],
            dist_to_gt_location=[0, 0, 0, 0.5, 1, 1, 1, 1],
        )
        + _rows(
            "stuck",
            eval_relevant=on,
            dist_traveled_m=[0, 0, 3, 3.1, 3.2, 3.2, 3.2, 3.2],
            dist_to_gt_location=[0, 0, 0.5, 1, 2, 4, 6, 7.5],
        )
        + _rows("black", eval_relevant=on, img_is_black=[0, 0, 0, 0, 0, 1, 0, 0], collision_front=[0] * 7 + [1])
    )
    got = RF.check(RF.facts(rows))
    rear = got[("clipgt-a", "rear-first")]
    assert set(rear["events"]["metrics"]) == {"collision_any", "collision_rear"}  # no front, no at-fault time
    assert (rear["events"]["handover_us"], rear["events"]["last_us"], rear["events"]["step_us"]) == (
        2 * STEP,
        4 * STEP,
        STEP,
    )
    assert (
        RF.cue(rear, "collision_rear") == {"at_s": 0.2, "video_s": 0.4} and RF.cue(rear, "collision_at_fault") is None
    )
    off = got[("clipgt-a", "off-log")]
    assert set(off["events"]["metrics"]) == {"wrong_lane"} and off["events"]["last_us"] == 3 * STEP  # the 4 m cut
    assert off["motion"] == {"v": 1, "driven_m": 4.0, "logged_min_m": 0.0, "no_motion": False}
    # mining checks the form again in runs.json
    assert RF.entry(off) == off
    stuck = got[("clipgt-a", "stuck")]
    assert stuck["events"]["metrics"] == {} and stuck["motion"]["no_motion"] is True
    assert stuck["motion"]["logged_min_m"] >= RF.MIN_GT_DISTANCE_M > stuck["motion"]["driven_m"]
    # a black frame does not drop the rollout
    black = got[("clipgt-a", "black")]["events"]
    assert set(black["metrics"]) == {"collision_front", "collision_at_fault"}
    # the same values and events as scripts/alpasim_library.py
    assert (RF.MAX_DIST_TO_GT_M, RF.MIN_GT_DISTANCE_M) == (AL.MAX_DIST_TO_GT_M, AL.MIN_GT_DISTANCE_M)
    assert set(RF.EVENTS) == {k for k, e in AL.CONTRACT["metrics"].items() if e["kind"] == "event"}
    # untrusted: a row of another form refuses the file
    for bad in ({"clipgt_id": "../x"}, {"name": "a b"}, {"timestamps_us": -1}, {"values": "1"}):
        with pytest.raises(ValueError, match="unexpected row"):
            RF.series([{**rows[0], **bad}])
    with pytest.raises(ValueError, match="eval_relevant"):
        RF.facts(_rows("x", collision_any=[0, 1]))
    entry = {"clipgt_id": "clipgt-a", "rollout_id": "r", "events": {"v": 2}, "motion": {"v": 1, "no_motion": "yes"}}
    assert RF.entry(entry) == {"clipgt_id": "clipgt-a", "rollout_id": "r", "events": None, "motion": None}
    assert RF.check(None) == {} and RF.check({"v": 2, "rollouts": [entry]}) == {}


def test_each_event_has_its_spans_over_the_video_and_only_the_scored_ones_count():
    """A span is a run of frames where an event's flag holds, split at the scored window. Readers check the spans."""
    rows = _rows(
        "x",
        eval_relevant=[0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        wrong_lane=[1, 0, 0, 1, 1, 1, 1, 1, 0, 1],
        dist_to_gt_trajectory=[0, 0, 0, 1, 2, 3, RF.MAX_DIST_TO_GT_M + 0.5, 5, 5, 5],
    )
    doc = json.loads(json.dumps(RF.facts(rows)))
    ev = RF.check(doc)[("clipgt-a", "x")]["events"]
    assert (ev["v"], ev["n_frames"], ev["last_us"]) == (2, 10, 6 * STEP)
    assert ev["spans"] == {"wrong_lane": [[0, 0, False], [3, 6, True], [7, 7, False], [9, 9, False]]}
    assert ev["metrics"]["wrong_lane"] == {"t_us": 3 * STEP, "index": 3}  # mining's first time stays unchanged
    assert RF.checked(doc)["rollouts"][0]["events"] == ev
    assert RF.entry({**doc["rollouts"][0], "events": ev})["events"] == ev
    # a flag at every other frame: at most SPANS_MAX spans
    many = RF.facts(_rows("y", eval_relevant=[1] * 200, wrong_lane=[1, 0] * 100))["rollouts"][0]["events"]
    assert len(many["spans"]["wrong_lane"]) == RF.SPANS_MAX
    # untrusted: a bad span refuses the events block
    one = doc["rollouts"][0]
    for bad in (
        [[3, 6, True], [0, 0, False]],
        [[3, 10, True]],
        [[3, 6, 1]],
        [[3, True, True]],
        [],
        [[i, i, True] for i in range(0, 2 * RF.SPANS_MAX + 2, 2)],
    ):
        assert RF.entry({**one, "events": {**one["events"], "spans": {"wrong_lane": bad}}})["events"] is None, bad
    assert RF.entry({**one, "events": {**one["events"], "n_frames": 3}})["events"] is None  # an index past the frames
    # an event after the video's last frame (index n_frames) keeps the block
    late = {**one["events"], "metrics": {"wrong_lane": {"t_us": 10 * STEP, "index": 10}}}
    assert RF.entry({**one, "events": late})["events"]["metrics"] == late["metrics"]
    # events only in the unscored part: the first span after the last scored step
    late = _rows(
        "late",
        eval_relevant=[0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        dist_to_gt_trajectory=[0, 0, 0, 1, 2, 3, RF.MAX_DIST_TO_GT_M + 0.5, 5, 5, 5],
        collision_front=[1, 0, 0, 0, 0, 0, 0, 0, 1, 1],  # a warm-up contact, then one after the cut
        wrong_lane=[0, 0, 0, 1, 1, 1, 1, 1, 0, 0],  # scored, and on after the cut
    )
    got = RF.check(json.loads(json.dumps(RF.facts(late))))[("clipgt-a", "late")]
    assert RF.after_cut(got) == {
        "collision_front": {"at_s": 0.6, "video_s": 0.8},
        "collision_at_fault": {"at_s": 0.6, "video_s": 0.8},
    }
    assert RF.after_cut({"events": {**got["events"], "spans": {}}}) == {} and RF.after_cut({}) == {}


def test_the_cuts_and_the_video_frames_are_those_of_the_pinned_alpasim():
    """At the pin: the warm-up drop, the contact or off-road cut, then the 4 m cut. One video frame per step."""
    show = _pinned_alpasim()
    proc = show("src/eval/src/eval/aggregation/processing.py")
    order = [
        proc.index(x)
        for x in (
            'RemoveTimestepsBeforeEvent(pl.col("eval_relevant") > 0.0)',
            'RemoveTimestepsAfterEvent(pl.col("offroad_or_collision") > 0.0)',
        )
    ]
    assert "img_is_black" not in proc.split("DEFAULT_MODIFIERS = [")[1].split("\n]\n")[0]
    assert order == sorted(order) and "additional_modifiers = DEFAULT_MODIFIERS + (additional_modifiers or [])" in proc
    assert re.search(
        r'RemoveTimestepsAfterEvent\(\s+pl\.col\("dist_to_gt_trajectory"\)\s+>= cfg\.aggregation_modifiers'
        r"\.max_dist_to_gt_trajectory",
        show("src/eval/src/eval/aggregation/main.py"),
    )
    base = show("src/wizard/configs/base_config.yaml")
    assert f"max_dist_to_gt_trajectory: {RF.MAX_DIST_TO_GT_M}" in base and "render_every_nth_frame: 1" in base
    assert 'filter_event = pl.col("timestamps_us") <= pl.col("first_event_timestamp")' in show(
        "src/eval/src/eval/aggregation/modifiers.py"
    )  # the event's own step stays in the window


def test_the_runner_uploads_the_rollout_facts_to_the_run_folder(tmp_path):
    """Not on a plugin run (test_alpasim_plugins.py), not through a link. A failure only warns, and the log line holds
    no event."""
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    agg = tmp_path / "tutorial/aggregate"
    agg.mkdir(parents=True)
    rows = _rows("r0", eval_relevant=[0, 1, 1], collision_front=[0, 0, 1])
    table = {RF.SCENE_COLUMN if c == "clipgt_id" else c: [r[c] for r in rows] for c in RF.COLUMNS}
    pq.write_table(pa.table(table), agg / "metrics_unprocessed.parquet")
    text = (ROOT / "scripts/run_alpasim.sh").read_text()
    # a plugin's containers can write tutorial/ and the AlpaSim checkout: the host parses neither, nor runs its venv
    calls = [ln for ln in code_only(text).splitlines() if "record_rollout_facts tutorial" in ln]
    assert calls and all('"$PLUGIN" != 1' in ln for ln in calls), "no AlpaSim venv on the host of a plugin run"
    fn = re.search(r"^record_rollout_facts\(\) \{.*?^\}\n", text, re.S | re.M).group(0)
    stub = tmp_path / "stub"
    stub.mkdir()
    # aws s3 cp: code files from this checkout, and the batch's key kept as uploaded.json
    code = f'cp "{ROOT}/scripts/${{3#s3://b/code/scripts/}}" "$4"'
    write_exe(
        stub,
        "aws",
        f'case "$3" in s3://b/code/scripts/*) {code};;\n'
        f'  *) [ "$4" = s3://b/runs/x/{RF.FILE} ] && cp "$3" "{tmp_path}/uploaded.json";; esac\n',
    )
    (tmp_path / "tutorial/rollouts/clipgt-a/r0").mkdir(parents=True)
    (tmp_path / "tutorial/rollouts/clipgt-a/r0" / RF.ASL).write_bytes(_circle_log(3))
    write_exe(stub, "timeout", 'shift; exec "$@"\n')
    (tmp_path / ".local/bin").mkdir(parents=True)
    write_exe(tmp_path / ".local/bin", "uv", f'shift 4; exec "{sys.executable}" -I "$@"\n')  # run --no-sync python -I
    script = (
        f'phase() {{ echo "PHASE $*"; }}; run_record() {{ echo "RECORD $1 $2 $3"; }}; BUCKET=b S3=s3://b/runs/x\n'
        f"{fn}record_rollout_facts tutorial"
    )

    def run() -> str:
        r = run_bash(
            script,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
            env={"PATH": f"{stub}:/usr/bin:/bin:/sbin", "HOME": str(tmp_path)},
        )
        assert r.returncode == 0, r.stderr
        return r.stdout

    out = run().splitlines()
    assert out == [
        f"RECORD output s3://b/runs/x/{RF.FILE} rollout_facts",
        "PHASE rollout-facts.json: 1 rollout(s), 1 with kinematics",
    ]
    doc = json.loads((tmp_path / "uploaded.json").read_text())
    assert RF.cue(RF.check(doc)[("clipgt-a", "r0")], "collision_at_fault") == {"at_s": 0.1, "video_s": 0.2}
    # a renamed column or a link: a WARNING and no output, never a failed run
    pq.write_table(pa.table({"name": ["eval_relevant"], "time": [0]}), agg / "metrics_unprocessed.parquet")
    assert run().splitlines()[-1].startswith("PHASE WARNING: no rollout-facts.json: ERROR:")
    (agg / "metrics_unprocessed.parquet").rename(agg / "real.parquet")
    (agg / "metrics_unprocessed.parquet").symlink_to(agg / "real.parquet")
    assert run().splitlines() == [
        "PHASE WARNING: no tutorial/aggregate/metrics_unprocessed.parquet: no rollout-facts.json"
    ]


def test_the_host_keeps_only_the_checked_form_of_a_sandbox_s_rollout_facts(tmp_path):
    """On a plugin run the measure sandbox writes the file. A document of another form gives no output."""
    root = tmp_path / "rollouts"
    (root / "clipgt-a/r0").mkdir(parents=True)
    (root / "clipgt-a/r0" / RF.ASL).write_bytes(_circle_log(21))
    rows = _rows("r0", eval_relevant=[0] + [1] * 20, collision_front=[0] * 20 + [1]) + _rows(
        "r1", eval_relevant=[1] * 5
    )
    doc = json.loads(json.dumps(RF.facts(rows, root)))
    assert RF.check(RF.checked(doc)) == RF.check(doc) and RF.own_measures(RF.checked(doc)) == RF.own_measures(doc)
    assert RF.own_measures(doc) and RF.checked(RF.checked(doc)) == RF.checked(doc)
    first = doc["rollouts"][0]
    forged = {
        **doc,
        "extra": "x" * 64,
        "rollouts": [
            {**first, "note": "plugin text"},
            {**first, "events": {**first["events"], "handover_us": 0}},  # a second entry of r0
            {**doc["rollouts"][1], "clipgt_id": "../etc"},
            {**doc["rollouts"][1], "kinematics": {"v": 1, "estimator": "controller"}},
        ],
    }
    got = RF.checked(forged)
    assert "extra" not in got and [(e["clipgt_id"], e["rollout_id"]) for e in got["rollouts"]] == [
        ("clipgt-a", "r0"),
        ("clipgt-a", "r1"),
    ]
    assert "note" not in got["rollouts"][0] and got["rollouts"][0]["events"] == first["events"]
    assert got["rollouts"][1]["kinematics"] is None
    for bad in ({**doc, "v": 2}, {**doc, "kind": "other"}, {**doc, "rollouts": {}}):
        with pytest.raises(ValueError, match="not a rollout-facts document"):
            RF.checked(bad)
    # the host's command: the checked file and a count line, or exit 1 and no file
    src, out = tmp_path / "sandbox.json", tmp_path / RF.FILE
    src.write_text(json.dumps(forged))
    r = run_python(ROOT / "scripts/flywheel/rollout_facts.py", "check", src, out, capture_output=True, text=True)
    assert (r.returncode, r.stdout) == (0, f"{RF.FILE}: 2 rollout(s), 1 with kinematics\n"), r.stderr
    assert json.loads(out.read_text()) == got
    out.unlink()
    for text in ("[]", "{", json.dumps({**doc, "v": 2})):
        src.write_text(text)
        r = run_python(ROOT / "scripts/flywheel/rollout_facts.py", "check", src, out, capture_output=True, text=True)
        assert r.returncode == 1 and r.stderr.startswith("ERROR: ") and not out.exists(), (text, r.stderr)


def test_the_readers_open_alpasim_s_parquet_with_polars_first(tmp_path, monkeypatch):
    """pyarrow cannot open the Int128 timestamps_us that AlpaSim's polars writes. Both readers take pyarrow only
    without polars."""
    import types

    mc = load_module("rollout_facts_mc_test", ROOT / "scripts/flywheel/metric_contract.py")
    rows = _rows("r0", eval_relevant=[0, 1, 1], collision_front=[0, 0, 1])
    calls = []

    class Frame:
        height = len(rows)

        def __getitem__(self, c):
            return types.SimpleNamespace(to_list=lambda: [r[c] for r in rows])

        def unique(self):
            return self

        def iter_rows(self):
            return iter({(r["name"], "max") for r in rows})

    def read_parquet(path, columns, n_rows=None):
        calls.append((tuple(columns), n_rows))
        return Frame()

    polars = types.ModuleType("polars")
    polars.read_parquet = read_parquet
    monkeypatch.setitem(sys.modules, "polars", polars)
    unreadable = tmp_path / "int128.parquet"
    unreadable.write_bytes(b"PAR1 a file that pyarrow cannot open PAR1")
    # the file names the scene scene_key. The rows keep the repository's name, clipgt_id.
    rows_in_file = rows
    rows = [{**r, "scene_key": r["clipgt_id"]} for r in rows_in_file]
    assert list(RF.read_rows(unreadable)) == [{c: r[c] for c in RF.COLUMNS} for r in rows_in_file]
    assert mc.aggregations(unreadable) == {"collision_front": "max", "eval_relevant": "max"}
    cols = tuple("scene_key" if c == "clipgt_id" else c for c in RF.COLUMNS)
    assert calls == [(cols, RF.MAX_ROWS + 1), (("name", "time_aggregation"), None)]
    monkeypatch.setattr(RF, "MAX_ROWS", len(rows) - 1)
    with pytest.raises(ValueError, match="more than"):
        list(RF.read_rows(unreadable))
    # without polars: pyarrow reads a file that it can open
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    monkeypatch.setitem(sys.modules, "polars", None)
    monkeypatch.setattr(RF, "MAX_ROWS", 5_000_000)
    plain = tmp_path / "plain.parquet"
    table = {c: [r[c] for r in rows] for c in cols}
    pq.write_table(pa.table({**table, "time_aggregation": ["max"] * len(rows)}), plain)
    assert list(RF.read_rows(plain)) == [{c: r[c] for c in RF.COLUMNS} for r in rows_in_file]
    assert mc.aggregations(plain) == {"collision_front": "max", "eval_relevant": "max"}

"""The auto-label tracker, its outputs, the POINTS_S3 reader and params.py, without a GPU or OpenPCDet.

The NCore round trip needs nvidia-ncore (skipped otherwise).
"""

import json
import math
import sys

import numpy as np
import pytest

import cfn
from helpers import load_module

ROOT = cfn.REPO_ROOT
sys.path.insert(0, str(ROOT / "scripts" / "autolabel"))
import cuboid_tracks as ct  # noqa: E402

params = load_module("autolabel_params", ROOT / "scripts/autolabel/params.py")


def det(x, y, label="car", vx=0.0, vy=0.0, score=0.9, T=None, yaw=0.1):
    box = np.array([x, y, -0.5, 4.5, 1.9, 1.6, yaw])
    tc, tv = ct.to_tracking_frame(box, np.array([vx, vy]), T)
    return ct.Detection(
        box=box, velocity=np.array([vx, vy]), score=score, label=label, track_center=tc, track_velocity=tv
    )


def run(frames_dets, tracker=None, dt_us=100_000):
    tr = tracker or ct.GreedyTracker()
    out = []
    for k, dets in enumerate(frames_dets):
        ts = 1_000_000 + k * dt_us
        tr.step(ts, dets)
        out.append((ts, "rig", dets))
    return out


def test_constant_velocity_object_keeps_one_track():
    frames = [[det(10 + 1.0 * k, 0, vx=10.0)] for k in range(10)]  # 10 m/s, 10 Hz
    run(frames)
    assert len({f[0].track_id for f in frames}) == 1


def test_two_objects_and_class_gate():
    frames = [[det(0 + k, 0, vx=10.0), det(0 + k, 0.3, label="pedestrian")] for k in range(5)]
    run(frames)
    car_ids = {f[0].track_id for f in frames}
    ped_ids = {f[1].track_id for f in frames}
    assert len(car_ids) == 1 and len(ped_ids) == 1 and car_ids != ped_ids


def test_far_jump_starts_new_track_and_misses_expire():
    frames = [[det(0, 0)], [det(0, 0)], [det(50, 0)]]
    run(frames)
    assert frames[0][0].track_id == frames[1][0].track_id != frames[2][0].track_id
    tr = ct.GreedyTracker(max_misses=1)
    f2 = [[det(0, 0, label="pedestrian")], [], [], [det(0, 0, label="pedestrian")]]
    run(f2, tr)
    assert f2[0][0].track_id != f2[3][0].track_id  # expired after > 1 missed frame


def test_world_frame_removes_ego_motion():
    # a static object comes 2 m closer each frame in rig coordinates, but stays put in world coordinates
    frames = []
    for k in range(5):
        T = np.eye(4)
        T[0, 3] = 2.0 * k  # the ego moves 2 m/frame in x
        frames.append([det(20.0 - 2.0 * k, 0, label="pedestrian", T=T)])
    run(frames)
    assert len({f[0].track_id for f in frames}) == 1


def test_timestamps_must_increase():
    tr = ct.GreedyTracker()
    tr.step(10, [])
    with pytest.raises(ValueError):
        tr.step(10, [])


def test_outputs_mapping_and_min_track_len():
    frames = run([[det(0, 0), det(30, 30, label="traffic_cone")], [det(0.1, 0), det(-30, -30, label="bus")]])
    obs, tracks = ct.build_outputs(frames, ct.merge_class_map(None), "test", min_track_len=2)
    assert {o["class_id"] for o in obs} == {"automobile"}  # cone dropped (None), bus has 1 obs < 2
    o = obs[0]
    assert set(o) == {
        "track_id",
        "class_id",
        "timestamp_us",
        "reference_frame_id",
        "reference_frame_timestamp_us",
        "bbox3",
        "source",
        "source_version",
    }
    assert o["source"] == "AUTOLABEL" and o["reference_frame_id"] == "rig"
    assert o["bbox3"]["dim"] == [4.5, 1.9, 1.6] and o["bbox3"]["rot"][:2] == [0.0, 0.0]
    assert tracks[0]["n_observations"] == 2 and tracks[0]["model_class"] == "car"
    obs1, _ = ct.build_outputs(frames, ct.merge_class_map({"traffic_cone": "traffic_cone"}), "test")
    assert {o["class_id"] for o in obs1} == {"automobile", "traffic_cone", "bus"}


def test_class_map_validation_and_yaw_wrap():
    for bad in ({"spaceship": "x"}, {"car": 3}, ["barrier"]):
        with pytest.raises(ValueError):
            ct.merge_class_map(bad)
    assert math.isclose(ct.wrap_angle(3 * math.pi / 2), -math.pi / 2)


def test_observations_round_trip_through_ncore_cuboids_component(tmp_path):
    pytest.importorskip("ncore")
    from ncore.data import CuboidTrackObservation, LabelSource
    from ncore.data.v4 import CuboidsComponent, SequenceComponentGroupsReader, SequenceComponentGroupsWriter
    from ncore.impl.common.transformations import HalfClosedInterval
    from upath import UPath

    frames = run([[det(0, 0, yaw=4.0)], [det(1, 0, yaw=4.0)]])
    obs, _ = ct.build_outputs(frames, ct.merge_class_map(None), "centerpoint-test")
    obs = json.loads(json.dumps({"cuboid_track_observations": obs}))["cuboid_track_observations"]  # through JSON
    parsed = [CuboidTrackObservation.from_dict(o) for o in obs]
    assert parsed[0].source == LabelSource.AUTOLABEL
    assert parsed[0].bbox3.rot[2] == pytest.approx(ct.wrap_angle(4.0), abs=1e-5)

    w = SequenceComponentGroupsWriter(
        UPath(tmp_path), "seq.autolabel", "seq-1", HalfClosedInterval(0, 10_000_000), {}, store_type="directory"
    )
    w.register_component_writer(CuboidsComponent.Writer, "autolabel", group_name="autolabel").store_observations(parsed)
    paths = w.finalize()
    r = SequenceComponentGroupsReader(paths)
    back = list(r.open_component_readers(CuboidsComponent.Reader)["autolabel"].get_observations())
    assert [o.track_id for o in back] == [o.track_id for o in parsed]
    assert back[0].to_dict() == parsed[0].to_dict()


def test_points_input_formats(tmp_path):
    """The POINTS_S3 format: *.npy / *.bin (POINT_DIMS columns), file name = time in µs, poses.json (optional)."""
    import autolabel_infer as ai

    a = np.array([[1, 2, 0, 128], [np.nan, 0, 0, 1], [3, 4, 0, 300]], dtype=np.float32)
    np.save(tmp_path / "0000001000.npy", a)
    np.hstack([a, np.zeros((3, 1), np.float32)]).tofile(tmp_path / "0000101000.bin")
    (tmp_path / "poses.json").write_text(
        json.dumps({"0000001000.npy": np.eye(4).tolist(), "0000101000.bin": np.eye(4).flatten().tolist()})
    )
    inp = ai.PointsInput(tmp_path, point_dims=5, frame_id="lidar", intensity_scale=1 / 255, period_us=100_000)
    frames = list(inp.frames(1, None))
    assert [f[1] for f in frames] == [1000, 101000] and inp.ts_source == "filename (us)"
    pts = frames[1][3]
    assert pts.shape == (2, 4) and pts[:, 3].max() <= 1.0 and frames[1][4].shape == (4, 4)
    assert inp.describe()["tracking_frame"] == "world"
    with pytest.raises(RuntimeError):  # 15 floats is not a multiple of POINT_DIMS=4
        list(ai.PointsInput(tmp_path, point_dims=4, frame_id="lidar", intensity_scale=1.0, period_us=1).frames(1, None))


@pytest.mark.parametrize(
    "names,expected",
    [
        (["0", "1", "2", "10"], [0, 100_000, 200_000, 1_000_000]),  # frame indices, sorted as numbers
        (["999000", "1000000", "1100000"], [999_000, 1_000_000, 1_100_000]),  # µs timestamps, mixed widths
    ],
)
def test_points_input_numeric_names(tmp_path, names, expected):
    import autolabel_infer as ai

    for n in names:
        np.zeros((1, 4), np.float32).tofile(tmp_path / f"{n}.bin")
    inp = ai.PointsInput(tmp_path, point_dims=4, frame_id="lidar", intensity_scale=1.0, period_us=100_000)
    assert inp.ts == expected


def test_intensity_scale_and_z_offset_put_points_in_the_frame_of_the_checkpoint():
    """A scale above 1 is for a checkpoint trained on raw nuScenes intensity. shift_z and unshift_boxes keep their
    input."""
    import autolabel_infer as ai

    raw = np.array([0.0, 0.5, 1.0, 1.5, np.nan], np.float32)
    assert ai.scale_intensity(raw, 1.0).tolist() == [0.0, 0.5, 1.0, 1.0, 0.0]  # the default: clipped to [0, 1]
    assert ai.scale_intensity(raw * 200, 1 / 255).max() == pytest.approx(1.0)
    assert ai.scale_intensity(raw, 255.0).tolist() == [0.0, 127.5, 255.0, 255.0, 0.0]
    pts = np.array([[10.0, 0.0, 0.8, 0.5]], np.float32)  # a car's centre 0.8 m above a rig origin on the ground
    model_pts = ai.shift_z(pts, -1.84)
    assert model_pts[0, 2] == pytest.approx(-1.04) and pts[0, 2] == pytest.approx(0.8)
    boxes = np.array([[10.0, 0.0, -1.04, 4.5, 1.9, 1.6, 0.0, 0.0, 0.0]], np.float32)  # the model's box at those points
    back = ai.unshift_boxes(boxes, -1.84)
    assert back[0, 2] == pytest.approx(0.8) and boxes[0, 2] == pytest.approx(-1.04)
    assert (ai.unshift_boxes(boxes, 0.0) == boxes).all()


def test_top_down_views_draw_the_kept_tracks_in_world_and_each_frame(tmp_path):
    """The world paths hold only the tracks of tracks.json, not those that --min-track-len dropped."""
    pytest.importorskip("matplotlib")
    from PIL import Image

    import topdown_views as tv

    def pose(f):  # the ego drives 10 m along world x per frame
        T = np.eye(4)
        T[0, 3] = 10.0 * f["frame_index"]
        return T

    def box(x):
        return [x, 2.0, 0.8, 4.5, 1.9, 1.6, 0.0]

    frames = [
        {"frame_index": i, "timestamp_us": i * 2_000_000, "reference_frame_id": "rig", "detections": [
            {"track_id": "t-kept", "model_class": "car", "score": 0.9, "box": box(5.0)},
            {"track_id": "t-short", "model_class": "pedestrian", "score": 0.6, "box": box(-5.0)},
        ]}
        for i in range(3)
    ]  # fmt: skip
    (tmp_path / "detections.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames))
    tracks = [{"track_id": "t-kept", "class_id": "car", "first_timestamp_us": 0, "last_timestamp_us": 4_000_000}]
    (tmp_path / "tracks.json").write_text(json.dumps({"tracks": tracks}))
    paths = tv.track_paths(frames, {"t-kept"}, pose)
    assert list(paths) == ["t-kept"] and [p[1] for p in paths["t-kept"]] == [5.0, 15.0, 25.0]
    rng = np.random.default_rng(0)
    index = {f["timestamp_us"]: f["frame_index"] for f in frames[:2]}  # the sequence lacks the last frame
    out = tv.render(tmp_path, "made-up", lambda f, step: rng.uniform(-40, 40, (500, 3)), pose, index)
    assert [p.name for p in out] == ["topdown.png", "topdown.gif"]
    assert Image.open(out[0]).format == "PNG"
    gif = Image.open(out[1])
    assert gif.format == "GIF" and gif.n_frames == 2
    with pytest.raises(RuntimeError, match="no frame"):
        tv.render(tmp_path, "made-up", lambda f, step: np.zeros((0, 3)), pose, {})


def test_params_validation():
    """What test_validate_autolabel_values_before_launch leaves: number forms, class case, the clip and its source."""
    assert (
        params.validate(
            {
                "SCORE_THRESH": "0.3",
                "FRAME_STEP": "2",
                "MAX_FRAMES": "",
                "INTENSITY_SCALE": "0.00392157",
                "INPUT_Z_OFFSET": "-1.84",
                "CLASS_MAP": '{"barrier": "barrier", "car": null}',
                "CHECKPOINT_SHA256": "A" * 64,
                "LIDAR_ID": "lidar_top_360fov",
                "CLIP_ID": "100ae358-f548",
            }
        )
        == []
    )
    bad = params.validate(
        {
            "SCORE_THRESH": "1.",
            "INPUT_Z_OFFSET": "11",
            "FRAME_STEP": "1_0",
            "MAX_FRAMES": "0",
            "CLASS_MAP": '{"Car": "automobile"}',
            "CLIP_ID": "x",
            "DATASET_S3": "s3://b/datasets/x/",
        }
    )
    assert len(bad) == 7, bad

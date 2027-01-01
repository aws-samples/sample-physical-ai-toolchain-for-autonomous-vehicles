"""Offline tests of `launch autolabel-train`: no GPU, OpenPCDet, torch or nvidia-ncore."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

import cfn
from helpers import code_only, fake_aws_cli, load_module, pins_env, run_bash, run_python, write_exe
from stacks.desktop_stack import RUNNER_INSTANCE_TYPES
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
sys.path.insert(0, str(ROOT / "scripts" / "autolabel"))
import create_infos as ci  # noqa: E402
import ncore_gt_converter as gtc  # noqa: E402
import ncore_to_openpcdet as n2o  # noqa: E402
import pcdet_compat  # noqa: E402
import prepare_training_data as prep  # noqa: E402
import run_eval as ev  # noqa: E402
import train_finetune as tf  # noqa: E402

params = load_module("autolabel_params", ROOT / "scripts/autolabel/params.py")
rl = load_module("reviewed_labels", ROOT / "scripts/autolabel/reviewed_labels.py")


# ---------------------------------------------------------------------------------------------------------
# Synthetic NCore-like fixtures
# ---------------------------------------------------------------------------------------------------------
@dataclass
class BBox3:
    centroid: tuple
    dim: tuple
    rot: tuple


@dataclass
class Obs:
    """The CuboidTrackObservation fields that the converter reads (NCORE_VERSION of pcdet_env.sh)."""

    track_id: str
    class_id: str
    timestamp_us: int
    bbox3: BBox3
    reference_frame_id: str = "rig"
    reference_frame_timestamp_us: int = 0

    def __post_init__(self):
        if not self.reference_frame_timestamp_us:
            self.reference_frame_timestamp_us = self.timestamp_us


def obs(tid, cls, ts, x=10.0, y=0.0, z=0.0, yaw=0.1, ref="rig", ref_ts=None, rx=0.0, ry=0.0):
    return Obs(tid, cls, ts, BBox3((x, y, z), (4.5, 1.9, 1.6), (rx, ry, yaw)), ref, ref_ts or ts)


class FakeSensor:
    """The NCore (V4) lidar sensor surface."""

    def __init__(self, n=3, t0=1_000_000, period=100_000):
        self.frames_count = n
        self.frames_timestamps_us = np.array(
            [[t0 + i * period, t0 + i * period + 99_000] for i in range(n)], dtype=np.uint64
        )

    def get_frame_ray_bundle_direction(self, i):
        return np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float32)

    def get_frame_ray_bundle_return_distance_m(self, i):
        return np.array([10.0, 5.0, np.nan, 0.01], dtype=np.float32)

    def get_frame_ray_bundle_return_intensity(self, i):
        return np.array([0.5, 2.0, 0.1, 0.2], dtype=np.float32)


class FakeSource:
    """autolabel_infer.NCoreInput's surface: frames(step, max) -> (i, ts_end, ref, points [N, 4], T_world)."""

    def __init__(self, frames_points, sensor=None, ref="rig"):
        self.sensor = sensor or FakeSensor(len(frames_points))
        self.pts = frames_points
        self.lidar_id, self.sequence_id, self.ref_frame = "lidar_top_360fov", "seq-1", ref

    def frames(self, step, max_frames):
        idx = list(range(0, len(self.pts), step))
        for i in idx[:max_frames] if max_frames else idx:
            yield i, int(self.sensor.frames_timestamps_us[i, 1]), self.ref_frame, self.pts[i], np.eye(4)


# ---------------------------------------------------------------------------------------------------------
# ncore_to_openpcdet.py
# ---------------------------------------------------------------------------------------------------------
def test_rays_to_points_filters_and_transforms():
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]  # +90° yaw
    T[:3, 3] = [1.0, 2.0, 3.0]
    pts = n2o.rays_to_points(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]],
        [10.0, 5.0, np.nan, 0.01],
        [0.5, 2.0, 0.1, np.nan],
        T,
        min_distance_m=0.1,
        max_distance_m=200.0,
    )
    assert pts.dtype == np.float32 and pts.shape == (2, 4)  # NaN distance and 0.01 m dropped
    np.testing.assert_allclose(pts[0], [1.0, 12.0, 3.0, 0.5], atol=1e-5)  # (10,0,0) rotated to (0,10,0) + t
    np.testing.assert_allclose(pts[1], [-4.0, 2.0, 3.0, 1.0], atol=1e-5)  # intensity clipped to 1
    assert n2o.rays_to_points([[1, 0, 0]], [np.nan], [0.0]).shape == (0, 4)
    with pytest.raises(ValueError, match="length mismatch"):
        n2o.rays_to_points([[1, 0, 0]], [1.0, 2.0], [0.0])


def test_training_points_have_a_zero_time_lag_column():
    p = n2o.to_training_points(np.array([[1, 2, 3, np.nan], [np.inf, 0, 0, 0.5], [4, 5, 6, 7]], dtype=np.float32))
    assert p.shape == (2, 5) and p.dtype == np.float32
    np.testing.assert_array_equal(p[:, 4], 0)
    np.testing.assert_allclose(p[:, 3], [0.0, 1.0])
    with pytest.raises(ValueError):
        n2o.filter_points(np.zeros((3, 3)))


def test_converter_uses_the_inference_frames_and_the_frame_interval(tmp_path):
    frames = [
        np.array([[1, 0, 0, 0.2]], np.float32),
        np.array([[2, 0, 0, 0.3], [3, 0, 0, 0.4]], np.float32),
        np.zeros((0, 4), np.float32),
    ]
    conv = n2o.NCoreLiDARConverter(source=FakeSource(frames))
    out = list(conv.iter_frames(frame_step=1))
    assert [(i, len(p), t0, t1, ref) for i, p, t0, t1, ref in out] == [
        (0, 1, 1_000_000, 1_099_000, "rig"),
        (1, 2, 1_100_000, 1_199_000, "rig"),
        (2, 0, 1_200_000, 1_299_000, "rig"),
    ]
    assert [i for i, *_ in conv.iter_frames(frame_step=2)] == [0, 2]
    assert [i for i, *_ in conv.iter_frames(max_frames=1)] == [0]
    paths = conv.dump_frames(tmp_path, frame_step=1)
    assert [p.name for p in paths] == ["000000.bin", "000001.bin", "000002.bin"]
    np.testing.assert_allclose(np.fromfile(paths[1], dtype=np.float32).reshape(-1, 4), frames[1])


def test_converter_rays_mode_is_the_ray_bundle_conversion():
    conv = n2o.NCoreLiDARConverter(
        source=FakeSource([None, None], sensor=FakeSensor(2), ref="lidar_top_360fov"), mode="rays"
    )
    out = list(conv.iter_frames())
    assert len(out) == 2 and out[0][1].shape == (2, 4)  # NaN and too-close rays dropped, no pose (lidar frame)
    np.testing.assert_allclose(out[0][1][:, :3], [[10, 0, 0], [0, 5, 0]])
    with pytest.raises(ValueError):
        n2o.NCoreLiDARConverter(source=FakeSource([]), mode="other")


# ---------------------------------------------------------------------------------------------------------
# ncore_gt_converter.py
# ---------------------------------------------------------------------------------------------------------
CM = gtc.merge_class_map(None, model_classes=params.CENTERPOINT_CLASSES)


def test_frame_gt_window_classes_and_heading():
    o = [
        obs("a", "automobile", 1_000_000, yaw=3.5),
        obs("b", "person", 1_099_000, x=5),
        obs("c", "animal", 1_050_000),
        obs("d", "automobile", 1_099_001),
        obs("e", "rider", 999_999),
    ]
    gt = gtc.frame_gt(o, 1_000_000, 1_099_000, class_map=CM)
    assert list(gt["names"]) == ["car", "pedestrian"] and list(gt["track_ids"]) == ["a", "b"]
    assert gt["boxes"].shape == (2, 7) and gt["boxes"].dtype == np.float32
    assert gt["boxes"][0, 6] == pytest.approx(3.5 - 2 * math.pi, abs=1e-5)  # wrapped to [-pi, pi)
    np.testing.assert_allclose(gt["boxes"][1, :6], [5, 0, 0, 4.5, 1.9, 1.6])
    assert gt["skipped"] == {"animal": 1} and gt["n_total_obs"] == 3
    empty = gtc.frame_gt([], 0, 1, class_map=CM)
    assert empty["boxes"].shape == (0, 7) and len(empty["names"]) == 0


def test_frame_gt_keeps_one_observation_per_track():
    o = [obs("a", "bus", 1_010_000, x=1), obs("a", "bus", 1_090_000, x=2), obs("a", "bus", 1_050_000, x=3)]
    gt = gtc.frame_gt(o, 1_000_000, 1_099_000, class_map=CM)
    assert list(gt["names"]) == ["bus"] and gt["boxes"][0, 0] == 2.0  # closest to the frame end


def test_frame_gt_moves_boxes_into_the_point_frame():
    calls = []

    def transform(o, target, ts):
        calls.append((o.track_id, target, ts))
        if o.track_id == "bad":
            raise ValueError("outside the pose range")
        return obs(o.track_id, o.class_id, o.timestamp_us, x=o.bbox3.centroid[0] + 100, ref=target, ref_ts=ts)

    o = [
        obs("a", "automobile", 1_050_000, ref="world"),
        obs("same", "automobile", 1_099_000),
        obs("bad", "automobile", 1_060_000, ref="world"),
        obs("tilt", "automobile", 1_099_000, rx=0.3),
    ]
    gt = gtc.frame_gt(o, 1_000_000, 1_099_000, class_map=CM, target_frame_id="rig", transform=transform)
    assert ("same", "rig", 1_099_000) not in calls, "already in the point frame at the frame end"
    assert [c[0] for c in calls] == ["a", "bad"]
    assert list(gt["track_ids"]) == ["a", "same", "tilt"] and gt["boxes"][0, 0] == 110.0
    assert gt["frame_mismatch"] == 1 and gt["tilted"] == 1
    # no pose graph: a box in another frame is kept and counted
    kept = gtc.frame_gt(
        [obs("w", "automobile", 1_050_000, ref="world")], 1_000_000, 1_099_000, class_map=CM, target_frame_id="rig"
    )
    assert len(kept["names"]) == 1 and kept["frame_mismatch"] == 1


def test_class_maps():
    assert set(v for v in CM.values() if v) <= set(params.CENTERPOINT_CLASSES)
    m = gtc.merge_class_map({"animal": "pedestrian", "bus": None}, model_classes=params.CENTERPOINT_CLASSES)
    assert m["animal"] == "pedestrian" and m["bus"] is None
    with pytest.raises(ValueError):
        gtc.merge_class_map({"bus": "Bus"}, model_classes=params.CENTERPOINT_CLASSES)
    with pytest.raises(ValueError):
        gtc.merge_class_map(["bus"], model_classes=params.CENTERPOINT_CLASSES)
    assert set(gtc.NUSCENES_TO_BENCH) == set(params.CENTERPOINT_CLASSES)  # the evaluation vocabulary (run_eval.py)


def test_cuboid_converter_from_given_observations():
    c = gtc.NCoreCuboidConverter(observations=[obs("a", "bus", 5), obs("b", "person", 6, ref="lidar")])
    assert c.class_distribution() == {"bus": 1, "person": 1} and c.reference_frames == ["lidar", "rig"]
    gt = c.get_frame_gt(0, 10, class_map=CM, target_frame_id="rig")
    assert list(gt["names"]) == ["bus", "pedestrian"] and gt["frame_mismatch"] == 1


# ---------------------------------------------------------------------------------------------------------
# prepare_training_data.py (NCore -> OpenPCDet CustomDataset layout)
# ---------------------------------------------------------------------------------------------------------
def _seq(root: Path, split: str, name: str):
    d = root / split / name
    d.mkdir(parents=True)
    (d / f"{name}.json").write_text("{}")
    (d / f"{name}.ncore4.zarr.itar").write_bytes(b"")
    return d


def _fixture(tmp_path):
    inp = tmp_path / "in"
    _seq(inp, "train", "pai_000da9de-0ee5-465a-9a2d-e7e91d3016bb")
    _seq(inp, "eval", "pai_c09d422d-19c3-43dc-9c84-107722901493")
    (inp / "train" / "_hf_cache").mkdir()  # ignored (a download cache)
    pts = [np.array([[1, 2, 0, 0.5]], np.float32)] * 3
    gts = {
        "000da9de": [
            obs("a", "automobile", 1_099_000),
            obs("p", "person", 1_150_000, x=60.0),  # p: out of range
            obs("z", "animal", 1_250_000),
        ],
        "c09d422d": [obs("e", "bus", 1_000_500)],
    }

    def make_lidar(meta):
        return n2o.NCoreLiDARConverter(source=FakeSource(pts))

    def make_cuboids(meta, lidar):
        return gtc.NCoreCuboidConverter(observations=gts[meta.parent.name[4:12]])

    return inp, make_lidar, make_cuboids


def test_prepare_writes_the_custom_dataset_layout(tmp_path):
    inp, make_lidar, make_cuboids = _fixture(tmp_path)
    out = tmp_path / "data"
    st = prep.prepare(inp, out, make_lidar=make_lidar, make_cuboids=make_cuboids, class_map=CM)
    tid, eid = "000da9de-0ee5-465a-9a2d-e7e91d3016bb", "c09d422d-19c3-43dc-9c84-107722901493"
    # frame 1 has only a pedestrian outside ±51.2 m, frame 2 only an animal
    assert (out / "ImageSets/train.txt").read_text().split() == [f"{tid}_000000"]
    assert (out / "ImageSets/val.txt").read_text().split() == [f"{eid}_000000"]
    assert (out / "eval_frames.txt").read_text().split() == [f"{eid}_{i:06d}" for i in range(3)]
    p = np.load(out / "points" / f"{tid}_000001.npy")
    assert p.shape == (1, 5) and p.dtype == np.float32 and p[0, 4] == 0
    assert (
        out / "labels" / f"{tid}_000000.txt"
    ).read_text() == "10.0000 0.0000 0.0000 4.5000 1.9000 1.6000 0.1000 car\n"
    assert (out / "labels" / f"{tid}_000001.txt").read_text().endswith(" pedestrian\n"), "kept in the file, not counted"
    assert (out / "labels" / f"{tid}_000002.txt").read_text() == ""
    assert st["train_frames"] == 1 and st["eval_frames"] == 3 and st["class_distribution"] == {"car": 1, "bus": 1}
    seq = st["per_sequence"][f"pai_{tid}"]
    assert seq["skipped_classes"] == {"animal": 1} and seq["n_frames"] == 3 and seq["n_frames_with_gt"] == 1
    assert json.loads((out / "preparation_stats.json").read_text())["train_frames"] == 1


def test_prepare_needs_both_splits_and_some_ground_truth(tmp_path):
    inp, make_lidar, make_cuboids = _fixture(tmp_path)
    with pytest.raises(RuntimeError, match="no training frame"):
        prep.prepare(
            inp, tmp_path / "d1", make_lidar=make_lidar, make_cuboids=make_cuboids, class_map={k: None for k in CM}
        )
    shutil.rmtree(inp / "eval")
    with pytest.raises(RuntimeError, match="no evaluation sequences"):
        prep.prepare(inp, tmp_path / "d2", make_lidar=make_lidar, make_cuboids=make_cuboids, class_map=CM)


def _label_set(root: Path, bucket="gpu-bucket", **seq_over) -> dict:
    """A label set as pai-fiftyone labels-export writes it: a PhysicalAI-AV train sequence (two reviewed frames, one
    box) and an S3 eval sequence (one reviewed frame, no box)."""

    def write(sid, split, source, frames, obs_list):
        (root / sid).mkdir(parents=True, exist_ok=True)
        raw = json.dumps({"cuboid_track_observations": obs_list}).encode()
        (root / sid / "cuboids.json").write_bytes(raw)
        return {
            "sequence_id": sid,
            "split": split,
            "source": source,
            "autolabel_run": "r1",
            "lidar_id": "lidar_top_360fov",
            "reference_frame_id": "rig",
            "frames_reviewed": frames,
            "cuboids": f"{sid}/cuboids.json",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "review": {"tool": "cvat"},
        }

    o = {
        "track_id": "al-000001",
        "class_id": "automobile",
        "timestamp_us": 1_099_000,
        "reference_frame_id": "rig",
        "reference_frame_timestamp_us": 1_099_000,
        "source": "GT_ANNOTATION",
        "source_version": "cvat-v2.81.0+s",
        "bbox3": {"centroid": [10.0, 0.0, 0.0], "dim": [4.5, 1.9, 1.6], "rot": [0.0, 0.0, 0.1]},
    }
    seqs = [
        write(
            "pai-000da9de",
            "train",
            {"type": "pai", "clip_id": UUID_A, "hf_commit": "a" * 40},
            [1_099_000, 1_299_000],
            [o],
        ),
        write("own-1", "eval", {"type": "s3", "uri": f"s3://{bucket}/datasets/own/eval/own-1/"}, [1_000_000], []),
    ]
    seqs[0].update(seq_over)
    doc = {
        "schema": rl.SCHEMA,
        "label_set": "s",
        "desktop": "i-0abc",
        "sequences": seqs,
        "data_terms": rl.DATA_TERMS_PAI,
    }
    (root / "labels.json").write_text(json.dumps(doc))
    return doc


def test_prepare_trains_only_on_reviewed_frames(tmp_path):
    """An unreviewed frame is neither a positive nor an empty negative."""
    inp = tmp_path / "in"
    _seq(inp, "train", "pai-000da9de")
    _seq(inp, "eval", "own-1")
    _label_set(tmp_path / "set")
    doc, reviewed, err = rl.load(tmp_path / "set", "gpu-bucket", "lidar_top_360fov")
    assert not err and set(reviewed) == {"pai-000da9de", "own-1"}
    pts = [np.array([[1, 2, 0, 0.5]], np.float32)] * 3

    def make_lidar(meta):
        return n2o.NCoreLiDARConverter(source=FakeSource(pts))

    def make_cuboids(meta, lidar):  # what main() builds with CuboidTrackObservation.from_dict
        return gtc.NCoreCuboidConverter(
            observations=[
                obs(o["track_id"], o["class_id"], o["timestamp_us"]) for o in reviewed[meta.parent.name]["observations"]
            ]
        )

    out = tmp_path / "data"
    st = prep.prepare(inp, out, make_lidar=make_lidar, make_cuboids=make_cuboids, class_map=CM, reviewed=reviewed)
    assert (out / "ImageSets/train.txt").read_text().split() == ["pai-000da9de_000000"]
    assert (out / "eval_frames.txt").read_text().split() == ["own-1_000000"]  # reviewed, nothing there: a negative
    assert sorted(p.name for p in (out / "labels").iterdir()) == [
        "own-1_000000.txt",
        "pai-000da9de_000000.txt",
        "pai-000da9de_000002.txt",
    ]  # frame 1 was not reviewed
    assert (out / "labels/pai-000da9de_000000.txt").read_text().endswith(" car\n")
    assert st["per_sequence"]["pai-000da9de"]["frames_not_reviewed"] == 1
    with pytest.raises(RuntimeError, match="not in the label set's eval split"):
        _seq(inp, "eval", "other")
        prep.prepare(
            inp, tmp_path / "d2", make_lidar=make_lidar, make_cuboids=make_cuboids, class_map=CM, reviewed=reviewed
        )
    shutil.rmtree(inp / "eval" / "other")
    reviewed["own-1"]["frames"] = {5}
    with pytest.raises(RuntimeError, match="no lidar frame matches its reviewed frames"):
        prep.prepare(
            inp, tmp_path / "d3", make_lidar=make_lidar, make_cuboids=make_cuboids, class_map=CM, reviewed=reviewed
        )


_BAD_SETS = {
    "source outside datasets/": lambda d, r: d["sequences"][1]["source"].update(uri="s3://gpu-bucket/runs/x/own-1/"),
    "source in another bucket": lambda d, r: d["sequences"][1]["source"].update(uri="s3://other/datasets/own/"),
    "revision not a commit": lambda d, r: d["sequences"][0]["source"].update(hf_commit="main"),
    "same clip in train and eval": lambda d, r: d["sequences"][1].update(
        source={"type": "pai", "clip_id": UUID_A, "hf_commit": "a" * 40}
    ),
    "no eval sequence": lambda d, r: d["sequences"].pop(),
    "other lidar": lambda d, r: d["sequences"][0].update(lidar_id="lidar_front"),
    "cuboids path": lambda d, r: d["sequences"][0].update(cuboids="../x/cuboids.json"),
    "sha256 differs": lambda d, r: (r / "pai-000da9de/cuboids.json").write_text('{"cuboid_track_observations": []}'),
}


def test_reviewed_labels_check_prints_the_sequences_to_fetch(tmp_path):
    """The runner's `|| fail` needs exit 1 on a refused set."""
    _label_set(tmp_path / "set")

    def check(bucket):
        return run_python(
            "-I",
            ROOT / "scripts/autolabel/reviewed_labels.py",
            "check",
            "--dir",
            tmp_path / "set",
            "--bucket",
            bucket,
            "--lidar-id",
            "lidar_top_360fov",
            capture_output=True,
            text=True,
            timeout=60,
        )

    r = check("gpu-bucket")
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [
        f"train\tpai-000da9de\tpai\t{UUID_A}\t{'a' * 40}",
        "eval\town-1\ts3\ts3://gpu-bucket/datasets/own/eval/own-1/",
    ]
    bad = check("other-bucket")  # the eval source is not under this bucket's datasets/
    assert bad.returncode == 1 and bad.stdout == "", "the runner's || fail needs exit 1"


@pytest.mark.parametrize("case", sorted(_BAD_SETS) + ["box at an unreviewed frame", "zero width", "NaN"])
def test_reviewed_labels_check_refuses_unsafe_or_inconsistent_sets(tmp_path, capsys, case):
    """A source must be under the artifacts bucket's datasets/ or a pinned PhysicalAI-AV commit."""
    root = tmp_path / "set"
    doc = _label_set(root)
    if case in _BAD_SETS:
        _BAD_SETS[case](doc, root)
    else:
        cub = json.loads((root / "pai-000da9de/cuboids.json").read_text())
        o = cub["cuboid_track_observations"][0]
        if case == "box at an unreviewed frame":
            o["timestamp_us"] = o["reference_frame_timestamp_us"] = 1_199_000
        else:
            o["bbox3"]["dim" if case == "zero width" else "centroid"][1] = 0.0 if case == "zero width" else float("nan")
        raw = json.dumps(cub).encode()
        (root / "pai-000da9de/cuboids.json").write_bytes(raw)
        doc["sequences"][0]["sha256"] = hashlib.sha256(raw).hexdigest()
    (root / "labels.json").write_text(json.dumps(doc))
    assert rl.main(["check", "--dir", str(root), "--bucket", "gpu-bucket", "--lidar-id", "lidar_top_360fov"]) == 1
    assert capsys.readouterr().out == "", "a refused set names no sequence to fetch"


def test_frame_names_and_range():
    assert prep.frame_prefix("pai_000da9de-0ee5") == "000da9de-0ee5"
    assert prep.frame_prefix("my seq/1") == "my-seq-1"
    with pytest.raises(ValueError):
        prep.frame_prefix("pai_")
    b = np.array([[0, 0, 0, 1, 1, 1, 0], [51.3, 0, 0, 1, 1, 1, 0], [0, 0, -5.1, 1, 1, 1, 0]], np.float32)
    assert prep.in_range(b, prep.DEFAULT_RANGE).tolist() == [True, False, False]


# ---------------------------------------------------------------------------------------------------------
# create_infos.py / train_finetune.py helpers (no OpenPCDet)
# ---------------------------------------------------------------------------------------------------------
def test_dbinfos_are_padded_and_counted():
    db = {"car": [{"num_points_in_gt": 10}, {"num_points_in_gt": 2}], "pedestrian": [{"num_points_in_gt": 7}]}
    padded = ci.pad_dbinfos(db, params.CENTERPOINT_CLASSES)
    assert set(padded) == set(params.CENTERPOINT_CLASSES) and padded["barrier"] == [] and len(padded["car"]) == 2
    mins = ci.min_points_of({"filter_by_min_points": ["car:5", "pedestrian:5", "bus"]})
    assert mins == {"car": 5, "pedestrian": 5, "bus": 0}
    counts = ci.db_counts(padded, mins)
    assert counts["car"] == 1 and counts["pedestrian"] == 1 and counts["truck"] == 0


def _base_cfg():
    return {
        "CLASS_NAMES": list(params.CENTERPOINT_CLASSES),
        "DATA_CONFIG": {
            "DATA_PATH": "/data/finetune_v3",
            "DATA_AUGMENTOR": {
                "AUG_CONFIG_LIST": [
                    {
                        "NAME": "gt_sampling",
                        "PREPARE": {"filter_by_min_points": ["car:5", "truck:5", "pedestrian:5"]},
                        "SAMPLE_GROUPS": ["car:2", "truck:4", "pedestrian:2"],
                    },
                    {"NAME": "random_world_flip"},
                ]
            },
        },
        "MODEL": {
            "DENSE_HEAD": {
                "SEPARATE_HEAD_CFG": {
                    "HEAD_ORDER": ["center", "center_z", "dim", "rot", "vel"],
                    "HEAD_DICT": {
                        "center": {"out_channels": 2},
                        "center_z": {"out_channels": 1},
                        "dim": {"out_channels": 3},
                        "rot": {"out_channels": 2},
                        "vel": {"out_channels": 2},
                    },
                },
                "LOSS_CONFIG": {"LOSS_WEIGHTS": {"code_weights": [1.0] * 6 + [0.2, 0.2, 1.0, 1.0]}},
            }
        },
        "OPTIMIZATION": {"NUM_EPOCHS": 20, "BATCH_SIZE_PER_GPU": 4, "LR": 0.0003},
    }


def test_training_config():
    base = _base_cfg()
    snapshot = json.dumps(base, sort_keys=True)
    cfg, notes = tf.write_train_config(
        base,
        data_path="/opt/autolabel-train/data",
        db_counts={"car": 10, "truck": 0, "pedestrian": 3},
        epochs=5,
        batch_size=2,
        lr=1e-4,
    )
    assert json.dumps(base, sort_keys=True) == snapshot, "the base config is not modified"
    assert cfg["DATA_CONFIG"]["DATA_PATH"] == "/opt/autolabel-train/data"
    assert cfg["OPTIMIZATION"] == {"NUM_EPOCHS": 5, "BATCH_SIZE_PER_GPU": 2, "LR": 1e-4}
    gs = cfg["DATA_CONFIG"]["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"][0]
    assert gs["SAMPLE_GROUPS"] == ["car:2", "pedestrian:2"]
    assert gs["PREPARE"]["filter_by_min_points"] == ["car:5", "pedestrian:5"]
    assert cfg["MODEL"]["DENSE_HEAD"]["LOSS_CONFIG"]["LOSS_WEIGHTS"]["code_weights"][8:] == [0.0, 0.0]
    assert any("velocity" in n for n in notes) and any("truck:4" in n for n in notes)
    json.loads(json.dumps(cfg))  # written as JSON (valid YAML for cfg_from_yaml_file)
    # an empty GT database: only gt_sampling goes
    cfg2, _ = tf.write_train_config(base, data_path="/d", db_counts={"car": 0})
    assert [a["NAME"] for a in cfg2["DATA_CONFIG"]["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"]] == ["random_world_flip"]
    assert cfg2["OPTIMIZATION"] == base["OPTIMIZATION"]
    cfg3, _ = tf.write_train_config(base, data_path="/d", zero_velocity_loss=False)
    assert cfg3["MODEL"]["DENSE_HEAD"]["LOSS_CONFIG"]["LOSS_WEIGHTS"]["code_weights"][8:] == [1.0, 1.0]


def test_training_config_from_the_bundled_v3_config():
    yaml = pytest.importorskip("yaml")
    base = yaml.safe_load((ROOT / "scripts/autolabel/centerpoint_pai_finetune_v3.yaml").read_text())
    cfg, _ = tf.write_train_config(base, data_path="/d", db_counts={c: 1 for c in params.CENTERPOINT_CLASSES})
    assert cfg["CLASS_NAMES"] == params.CENTERPOINT_CLASSES
    assert cfg["MODEL"]["DENSE_HEAD"]["LOSS_CONFIG"]["LOSS_WEIGHTS"]["code_weights"][8:] == [0.0, 0.0]


def test_checkpoint_state_export_helpers(tmp_path):
    assert tf.extract_state({"model_state": {"w": 1}, "optimizer_state": {}}) == {"w": 1}
    assert tf.extract_state({"backbone.w": 1}) == {"backbone.w": 1}
    for bad in ([1], {}, {"model_state": {}}, {"model_state": "x"}):
        with pytest.raises(ValueError):
            tf.extract_state(bad)
    ck = tmp_path / "checkpoint.pth"
    ck.write_bytes(b"weights")
    digest = tf.write_sidecar(ck)
    assert digest == hashlib.sha256(b"weights").hexdigest()
    # sha256sum format: the first word is what run_autolabel.sh (pcdet_checkpoint) pins against
    assert (tmp_path / "checkpoint.pth.sha256").read_text() == f"{digest}  checkpoint.pth\n"
    d = tmp_path / "ckpt"
    d.mkdir()
    for e in (2, 10, 9):
        (d / f"checkpoint_epoch_{e}.pth").write_bytes(b"")
    (d / "latest_model.pth").write_bytes(b"")
    assert tf.last_checkpoint(d).name == "checkpoint_epoch_10.pth", "numeric, not lexical"
    with pytest.raises(FileNotFoundError):
        tf.last_checkpoint(tmp_path / "empty")


def test_a_restored_checkpoint_is_used_only_if_it_loads_without_pickle(tmp_path, monkeypatch, capsys):
    """After a Spot resume the file comes back from S3: weights_only=True only, never the pickle fallback."""
    good = {"model_state": {"w": 1}, "optimizer_state": {"state": {}}, "epoch": 3, "it": 120}
    files = {"good.pth": good, "model_only.pth": {"model_state": {"w": 1}}, "pickled.pth": None}
    calls = []

    def load(path, map_location=None, weights_only=None):
        calls.append(weights_only)
        body = files[Path(path).name]
        if body is None and weights_only:
            raise RuntimeError("Weights only load failed")
        return body

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(load=load))
    assert tf.main(["check", "--checkpoint", str(tmp_path / "good.pth")]) == 0
    assert json.loads(capsys.readouterr().out)["epoch"] == 3
    for name in ("model_only.pth", "pickled.pth"):
        assert tf.main(["check", "--checkpoint", str(tmp_path / name)]) == 1, name
    assert calls == [True, True, True], "never weights_only=False"


# ---------------------------------------------------------------------------------------------------------
# run_eval.py (the evaluation metrics)
# ---------------------------------------------------------------------------------------------------------
def test_axis_aligned_iou():
    a = np.array([[0, 0, 0, 2, 2, 2, 0]], np.float32)
    assert ev.iou_3d_axis_aligned(a, a)[0, 0] == pytest.approx(1.0)
    assert ev.iou_3d_axis_aligned(a, a + [[10, 0, 0, 0, 0, 0, 0]])[0, 0] == 0.0
    half = ev.iou_3d_axis_aligned(a, a + [[1, 0, 0, 0, 0, 0, 0]])[0, 0]
    assert half == pytest.approx(4 / 12)  # intersection 1x2x2, union 8+8-4
    assert ev.iou_3d_axis_aligned(np.zeros((0, 7)), a).shape == (0, 1)


def test_average_precision():
    box = np.array([[0, 0, 0, 2, 2, 2, 0]], np.float32)
    assert ev.compute_ap([box], [np.array([0.9])], [box], 0.5) == pytest.approx(1.0)
    assert ev.compute_ap([np.zeros((0, 7))], [np.zeros(0)], [box], 0.5) == 0.0
    assert ev.compute_ap([box], [np.array([0.9])], [np.zeros((0, 7))], 0.5) is None  # no GT: undefined
    # a false positive above the true positive: precision at full recall is 1/2
    fp = box + [[20, 0, 0, 0, 0, 0, 0]]
    ap = ev.compute_ap([np.vstack([fp, box])], [np.array([0.9, 0.5])], [box], 0.5)
    assert ap == pytest.approx(0.5)


def test_evaluate_skips_classes_without_ground_truth():
    box = np.array([[0, 0, 0, 4, 2, 1.5, 0]], np.float32)
    preds = [{"boxes": box, "scores": np.array([0.8]), "labels": np.array([0])}]
    gts = [{"boxes": box, "labels": np.array([0])}]
    r = ev.evaluate(preds, gts)
    assert r["per_iou"]["0.5"]["per_class"] == {"Vehicle": 1.0, "Pedestrian": None, "Cyclist": None}
    assert r["per_iou"]["0.5"]["mAP"] == 1.0 and r["gt_counts"]["Vehicle"] == 1
    base = {"per_iou": {"0.5": {"mAP": 0.25}, "0.7": {"mAP": None}}}
    assert ev.delta(base, {"per_iou": {"0.5": {"mAP": 0.5}, "0.7": {"mAP": 0.1}}}) == {"0.5": 0.25, "0.7": None}


def test_eval_frames_map_model_and_label_classes(tmp_path):
    lab = tmp_path / "f.txt"
    lab.write_text("1 0 0 4 2 1.5 0 car\n2 0 0 1 1 2 0 barrier\n60 0 0 4 2 1.5 0 truck\n3 0 0 1 1 2 0 bicycle\n")
    g = ev.gt_frame(lab, prep.DEFAULT_RANGE)
    assert g["labels"].tolist() == [0, 2] and g["boxes"].shape == (2, 7)
    boxes = np.array([[1, 0, 0, 4, 2, 1.5, 0, 0.1, 0.2], [0, 0, 0, 1, 1, 1, 0, 0, 0], [70, 0, 0, 4, 2, 1, 0, 0, 0]])
    p = ev.pred_frame(
        boxes, np.array([0.9, 0.8, 0.7]), np.array([0, 9, 1]), params.CENTERPOINT_CLASSES, prep.DEFAULT_RANGE
    )
    assert p["labels"].tolist() == [0] and p["boxes"].shape == (1, 7) and p["scores"].tolist() == [pytest.approx(0.9)]


# ---------------------------------------------------------------------------------------------------------
# pcdet_compat.py: run-time shims (OpenPCDet stays unpatched)
# ---------------------------------------------------------------------------------------------------------
def test_numpy_aliases_on_a_module_without_them():
    fake = types.SimpleNamespace(float64=float)
    assert sorted(pcdet_compat.install_numpy_aliases(fake)) == ["bool", "float", "int"]
    assert fake.int is int and fake.float is float and fake.bool is bool
    assert pcdet_compat.install_numpy_aliases(fake) == []


def test_custom_dataset_empty_label_patch(tmp_path):
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "empty.txt").write_text("\n")
    (tmp_path / "labels" / "one.txt").write_text("1 2 3 4 5 6 0 car\n")

    class FakeDataset:
        root_path = tmp_path

        def get_label(self, idx):
            return ("original", idx)

    assert pcdet_compat.patch_custom_dataset(FakeDataset)
    assert not pcdet_compat.patch_custom_dataset(FakeDataset), "idempotent"
    boxes, names = FakeDataset().get_label("empty")
    assert boxes.shape == (0, 7) and len(names) == 0
    assert FakeDataset().get_label("one") == ("original", "one")


def test_custom_dataset_gets_the_path_that_its_gt_database_uses(tmp_path):
    """The pinned custom_dataset.py imports Path only in its __main__ block, but create_groundtruth_database uses it."""
    src = tmp_path / "custom_dataset.py"
    src.write_text("def create_groundtruth_database(root):\n    return Path(root) / 'gt_database'\n")
    fake = load_module("custom_dataset", src)
    with pytest.raises(NameError):
        fake.create_groundtruth_database(tmp_path)
    assert pcdet_compat.install_custom_dataset_path(fake)
    assert fake.create_groundtruth_database(tmp_path) == tmp_path / "gt_database"
    assert not pcdet_compat.install_custom_dataset_path(fake), "idempotent"


def test_center_head_targets_padded_to_the_velocity_head():
    """With 7-column GT and a 'vel' head, the targets are 8 wide and the predictions 10. The vel code_weights are 0."""

    class T(np.ndarray):  # the torch surface the patch uses: new_zeros, shape, slicing
        def new_zeros(self, shape):
            return np.zeros(shape, dtype=self.dtype).view(T)

    head_dict = {
        "center": {"out_channels": 2},
        "center_z": {"out_channels": 1},
        "dim": {"out_channels": 3},
        "rot": {"out_channels": 2},
        "vel": {"out_channels": 2},
    }

    class FakeHead:
        def __init__(self, order):
            self.separate_head_cfg = types.SimpleNamespace(HEAD_ORDER=order, HEAD_DICT=head_dict)

        def assign_target_of_single_head(self, num_classes, gt_boxes, feature_map_size=None, **kw):
            ret = np.ones((4, gt_boxes.shape[-1]), dtype=np.float32).view(T)  # pinned: width = GT columns
            return "hm", ret, "inds", "mask", "src"

    assert pcdet_compat.patch_center_head_targets(FakeHead)
    assert not pcdet_compat.patch_center_head_targets(FakeHead), "idempotent"
    order = ["center", "center_z", "dim", "rot", "vel"]
    hm, ret, *rest = FakeHead(order).assign_target_of_single_head(6, np.zeros((3, 8)))
    assert ret.shape == (4, 10) and (ret[:, :8] == 1).all() and (ret[:, 8:] == 0).all()
    assert (hm, rest) == ("hm", ["inds", "mask", "src"])
    # 9-column GT (with velocity): unchanged
    assert FakeHead(order).assign_target_of_single_head(6, np.zeros((3, 10)))[1].shape == (4, 10)
    with pytest.raises(ValueError, match="trailing 'vel'"):
        FakeHead(["center", "center_z", "dim", "vel", "rot"]).assign_target_of_single_head(6, np.zeros((3, 8)))


def test_argo2_stub_and_no_weights_only_false(monkeypatch):
    monkeypatch.delitem(sys.modules, pcdet_compat.ARGO2_MODULE, raising=False)
    if pcdet_compat.install_argo2_stub():
        with pytest.raises(RuntimeError):
            sys.modules[pcdet_compat.ARGO2_MODULE].Argo2Dataset()
    for f in ("pcdet_compat.py", "train_finetune.py", "create_infos.py", "run_eval.py", "autolabel_infer.py"):
        tree = ast.parse((ROOT / "scripts/autolabel" / f).read_text())
        unsafe = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and any(
                k.arg == "weights_only" and isinstance(k.value, ast.Constant) and k.value.value is False
                for k in n.keywords
            )
        ]
        # pickle only behind an opt-in: ALLOW_PICKLE=1, or the checkpoint this job just wrote (train_finetune.py)
        assert len(unsafe) <= (1 if f in ("train_finetune.py", "autolabel_infer.py") else 0), (f, unsafe)


def test_openpcdet_is_pinned_once_and_never_patched():
    pcdet_env = ROOT / "scripts/autolabel/pcdet_env.sh"
    r = run_bash(
        'fail() { echo "FAIL: $*"; exit 1; }; phase() { :; }; . "$1"; echo "$OPENPCDET_COMMIT"',
        pcdet_env,
        capture_output=True,
        text=True,
        timeout=30,
        env={"PATH": os.environ["PATH"], **pins_env()},
    )
    pin = pins_env()["PIN_OPENPCDET_COMMIT"]
    assert re.fullmatch(r"[0-9a-f]{40}", pin) and r.stdout.strip() == pin, r.stdout + r.stderr
    assert re.search(r"rev-parse HEAD\b[^\n]*\bOPENPCDET_COMMIT\b", code_only(pcdet_env.read_text())), (
        "the checkout is checked against the pin"
    )
    for f in ("scripts/run_autolabel.sh", "scripts/run_autolabel_train.sh", "scripts/autolabel/pcdet_env.sh"):
        text = (ROOT / f).read_text()
        assert "git apply" not in text and "patch -p" not in text, f
        assert not re.search(r"^OPENPCDET_COMMIT=", text, re.M) or f.endswith("pcdet_env.sh"), (
            f"{f}: pin lives in pcdet_env.sh only"
        )
    for patch in (ROOT / "scripts").rglob("*.patch"):
        assert "pcdet" not in patch.read_text().lower(), f"{patch.name}: a patch of OpenPCDet"


# ---------------------------------------------------------------------------------------------------------
# Parameters: params.py validate_train == stages.autolabel_train_errors (Lambda copy)
# ---------------------------------------------------------------------------------------------------------
UUID_A, UUID_B = "000da9de-0ee5-465a-9a2d-e7e91d3016bb", "c09d422d-19c3-43dc-9c84-107722901493"


@pytest.mark.parametrize(
    "env,n_errors",
    [
        ({}, 0),
        ({"TRAIN_CLIPS": UUID_A, "EVAL_CLIPS": UUID_B, "EPOCHS": "5", "LR": "0.0001", "BATCH_SIZE": "2"}, 0),
        ({"TRAIN_CLIPS": f"{UUID_A},{UUID_A}", "EVAL_CLIPS": UUID_B}, 0),  # duplicates collapse
        ({"DATASET_S3": "s3://b/datasets/x/", "TRAIN_CLASS_MAP": '{"animal": "pedestrian", "bus": null}'}, 0),
        ({"TRAIN_CLIPS": UUID_A}, 1),  # EVAL_CLIPS missing
        ({"TRAIN_CLIPS": UUID_A, "EVAL_CLIPS": UUID_A}, 1),  # overlap
        ({"TRAIN_CLIPS": "x", "EVAL_CLIPS": UUID_B}, 1),
        ({"DATASET_S3": "s3://b/datasets/x/", "TRAIN_CLIPS": UUID_A, "EVAL_CLIPS": UUID_B}, 1),
        ({"EPOCHS": "0", "LR": "2", "BATCH_SIZE": "x", "WORKERS": "65"}, 4),
        ({"POINTS_MODE": "raw", "ALLOW_PICKLE": "yes", "CHECKPOINT_SHA256": "abc", "LIDAR_ID": "a b"}, 4),
        ({"TRAIN_CLASS_MAP": '{"bus": "Bus"}'}, 1),
        ({"TRAIN_CLASS_MAP": "[1]"}, 1),
        (
            {"TRAIN_CLIPS": " ".join(f"{i:08x}-0000-0000-0000-000000000000" for i in range(201)), "EVAL_CLIPS": UUID_B},
            1,
        ),
        ({"LABELS_S3": "s3://b/datasets/labels/set-1/"}, 0),
        ({"LABELS_S3": "s3://b/datasets/labels/set-1/", "DATASET_S3": "s3://b/datasets/x/"}, 1),
        ({"LABELS_S3": "s3://b/datasets/labels/set-1/", "TRAIN_CLIPS": UUID_A, "EVAL_CLIPS": UUID_B}, 1),
        ({"LABELS_S3": "s3://b/runs/desktop/labels/set-1/"}, 1),  # the training role reads datasets/ only
        ({"LABELS_S3": "s3://b/datasets/labels/../"}, 1),
        ({"LABELS_S3": "s3://b/datasets/labels/a/b/"}, 1),
    ],
)  # HF_REVISION: tests/test_model_pins.py test_autolabel_and_annotation_take_a_dataset_branch_only_unpinned
def test_train_parameters_match_the_lambda_copy(env, n_errors):
    assert len(params.validate_train(env)) == n_errors, params.validate_train(env)
    assert S.autolabel_train_errors(env) == params.validate_train(env)


def test_lambda_copy_constants_match():
    assert (S.AUTOLABEL_MAX_TRAIN_CLIPS, S.AUTOLABEL_MAX_EVAL_CLIPS) == (params.MAX_TRAIN_CLIPS, params.MAX_EVAL_CLIPS)
    assert S.AUTOLABEL_POINTS_MODES == params.POINTS_MODES == n2o.POINTS_MODES
    assert params.clip_list(f" {UUID_A},\n{UUID_B} {UUID_A}") == [UUID_A, UUID_B]


def test_params_cli_train_mode():
    ok = run_python(
        "-I",
        ROOT / "scripts/autolabel/params.py",
        "train",
        env={"PATH": os.environ["PATH"], "TRAIN_CLIPS": UUID_A, "EVAL_CLIPS": UUID_B},
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0, ok.stderr
    bad = run_python(
        "-I",
        ROOT / "scripts/autolabel/params.py",
        "train",
        env={"PATH": os.environ["PATH"], "EPOCHS": "0"},
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 1 and "invalid autolabel-train parameters" in bad.stderr


# ---------------------------------------------------------------------------------------------------------
# pcdet_checkpoint: the sha256 pin, with a fake aws
# ---------------------------------------------------------------------------------------------------------
_FAKE_AWS = r"""# aws s3 cp s3://b/<key> <dest>|-   -> copies $FAKE_S3/<key>
[ "$1 $2" = "s3 cp" ] || exit 2
src="$FAKE_S3/${3#s3://b/}"
[ -f "$src" ] || exit 1
if [ "$4" = - ]; then cat "$src"; else cp "$src" "$4"; fi
"""
_FAKE_SHA = r"""import hashlib, sys
print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest() + "  " + sys.argv[1])
"""


def _pin(tmp_path, *, sidecar=None, env=None):
    s3 = tmp_path / "s3"
    (s3 / "datasets/m").mkdir(parents=True, exist_ok=True)
    (s3 / "datasets/m/c.pth").write_bytes(b"weights")
    if sidecar is not None:
        (s3 / "datasets/m/c.pth.sha256").write_text(sidecar)
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    write_exe(b, "aws", _FAKE_AWS)
    write_exe(b, "sha256sum", _FAKE_SHA, shebang="#!/usr/bin/env python3\n")
    (tmp_path / "model").mkdir(exist_ok=True)
    script = (
        'fail() { echo "FAIL: $*"; exit 1; }; phase() { :; }; . "$1"; '
        'pcdet_checkpoint s3://b/datasets/m/c.pth "$2"; echo "pin=$CKPT_PIN_SRC sha=$CHECKPOINT_SHA256"'
    )
    return run_bash(
        script,
        ROOT / "scripts/autolabel/pcdet_env.sh",
        tmp_path / "model",
        capture_output=True,
        text=True,
        timeout=30,
        env={"PATH": f"{b}:{os.environ['PATH']}", "FAKE_S3": str(s3), **pins_env(), **(env or {})},
    )


SHA = hashlib.sha256(b"weights").hexdigest()


@pytest.mark.parametrize(
    "sidecar,env,want",
    [
        (f"{SHA.upper()}  c.pth\r\n", {}, f"pin=sidecar sha={SHA}"),  # sha256sum format, CRLF and upper case
        ("0" * 64, {"CHECKPOINT_SHA256": f" {SHA.upper()} "}, f"pin=env sha={SHA}"),  # the environment wins
        ("0" * 64 + "  c.pth\n", {}, "!= pinned"),
        (None, {}, "is not pinned"),
        (None, {"ALLOW_UNPINNED": "1"}, "pin=unpinned"),
    ],
)
def test_checkpoint_pin(tmp_path, sidecar, env, want):
    r = _pin(tmp_path, sidecar=sidecar, env=env)
    assert want in r.stdout, r.stdout + r.stderr
    assert (r.returncode == 0) == want.startswith("pin=")


# ---------------------------------------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------------------------------------
TRAIN_RUNNER = ROOT / "scripts/run_autolabel_train.sh"


def test_training_runner_contract():
    """The Step Functions handler reads the SUCCESS line when run.json is missing."""
    code = code_only(TRAIN_RUNNER.read_text())
    assert re.search(r'^\s*pcdet_checkpoint "?\$\{?CHECKPOINT_S3\b', code, re.M), "the initial weights are pinned"
    for v in S.STAGES["autolabel-train"]["env"]:
        assert re.search(rf"\$\{{{v}:-", code), f"{v} does not reach the runner"
    assert re.search(r'^\s*phase "SUCCESS: ', code, re.M), "no SUCCESS line"
    trap = re.search(r"^trap '([^']*)' EXIT", code, re.M)
    assert trap and re.search(r'\brun_manifest_finish "?\$\{?RC_EXIT\b', trap.group(1)), "run.json gets the exit status"


def test_the_training_runner_guard_ends_ten_minutes_before_the_user_data_guard(tmp_path):
    """A start without RUN_ID stops the instance at once, before any S3 request."""
    env, _s3, log = fake_aws_cli(tmp_path)
    calls = tmp_path / "shutdown.calls"
    write_exe(tmp_path / "fakebin", "sudo", f'echo "$*" >> "{calls}"\n')
    ud = S.STAGES["autolabel-train"]["ud_guard_min"]
    r = subprocess.run(
        ["bash", str(TRAIN_RUNNER)],
        capture_output=True,
        text=True,
        timeout=60,
        env={**env, "BUCKET": "b", "PAI_SCRATCH": str(tmp_path / "scratch"), "UD_GUARD_MIN": str(ud)},
    )
    assert r.returncode == 1 and "FAIL: no RUN_ID" in r.stdout, r.stdout + r.stderr
    assert calls.read_text().splitlines() == [f"shutdown -h +{ud - 10}", "shutdown -h +2"] and log.read_text() == ""


@pytest.mark.parametrize(
    "env,confidential",
    [
        ({}, True),  # the default PhysicalAI-AV clips
        ({"DATASET_S3": "s3://b/datasets/own/"}, False),
        ({"LABELS_S3": "s3://b/datasets/labels/set-1/", "PAI_SEQS": "1"}, True),
        ({"LABELS_S3": "s3://b/datasets/labels/set-1/", "PAI_SEQS": "0"}, False),
    ],
)
def test_outputs_made_from_physicalai_av_are_marked_confidential(env, confidential):
    """The provenance names the gated terms (confidential, do not publish) when any training frame is PhysicalAI-AV."""
    body = re.search(r"provenance\.json\" <<'EOF'[^\n]*\n(.*?)\nEOF$", TRAIN_RUNNER.read_text(), re.S | re.M).group(1)
    base = {"S3": "s3://b/runs/r1", "TRAIN_CLIPS": UUID_A, "EVAL_CLIPS": UUID_B}
    r = run_python("-I", "-", input=body, capture_output=True, text=True, timeout=30, env={**base, **env})
    assert r.returncode == 0, r.stderr
    terms = json.loads(r.stdout)["data_terms"]
    assert ("confidential" in terms and "do not publish" in terms) == confidential, terms


def test_inference_accepts_training_checkpoints_only_from_its_prefix():
    for f in ("scripts/run_autolabel.sh", "scripts/run_autolabel_train.sh", "bin/run-gpu.sh"):
        text = (ROOT / f).read_text()
        accepted = r'== "?s3://\$\{?BUCKET\}?/runs/stage=autolabel-train/"?\*'
        assert re.search(accepted, code_only(text)), f"{f}: the training run folders"
        assert not re.search(r"s3://\$\{?BUCKET\}?/runs/autolabel-train/", text), f"{f}: the older layout"
    # the training runs (only AutolabelTrainInstanceRole writes them)
    assert S.AUTOLABEL_MODEL_PREFIXES == ("datasets/", "runs/stage=autolabel-train/")
    rid = S.LAYOUT.new_run_id(ms=1_700_000_000_000)
    S.check_locations(
        "autolabel", {"CHECKPOINT_S3": f"s3://b/{S.LAYOUT.run_prefix('autolabel-train', rid)}checkpoint.pth"}, "b"
    )
    S.check_locations("autolabel-train", {"CHECKPOINT_S3": "s3://b/datasets/autolabel/model/c.pth"}, "b")
    for bad in (
        "s3://b/runs/nurec/r1/checkpoint.pth",
        "s3://other/datasets/c.pth",
        "s3://b/runs/autolabel-train/r1/checkpoint.pth",
    ):
        with pytest.raises(S.InvalidInput, match="CHECKPOINT_S3 must be under"):
            S.check_locations("autolabel", {"CHECKPOINT_S3": bad}, "b")


def test_stage_user_data_and_guard():
    ud = S.user_data("autolabel-train", bucket="b", run_id="r1", params={"EPOCHS": "3", "TRAIN_CLIPS": f"{UUID_A}"})
    assert "shutdown -h +600" in ud and "scripts/run_autolabel_train.sh" in ud and " EPOCHS=3 " in ud
    assert "HOME=/root" in ud and "SECRET_ARN" not in ud
    assert S.guard_minutes("autolabel-train", {}) == (600, 610)
    assert S.ROLE_CONTRACT[S.STAGES["autolabel-train"]["role"]] == ("autolabel-train", "instance-role-arn")
    with pytest.raises(S.InvalidInput, match="autolabel-train: "):
        S.validate_params("autolabel-train", {"EPOCHS": "500"})
    with pytest.raises(S.InvalidInput, match="unknown parameter"):
        S.validate_params("autolabel-train", {"CLIP_ID": UUID_A})


# ---------------------------------------------------------------------------------------------------------
# CDK (offline synth). Shared stage checks: test_synth.py, test_hardening.py, test_launch_disks.py, test_cost_tags.py,
# test_ssm_contract.py, test_orchestration_backends.py and test_iam_least_privilege.py
# ---------------------------------------------------------------------------------------------------------
def test_launch_template(full_asm):
    (lt,) = full_asm.resources("PhysicalAiAutoAutolabelTrain", "AWS::EC2::LaunchTemplate").values()
    # no ASG / buckets / security group of its own (no ingress at all)
    assert {r["Type"] for r in full_asm.resources("PhysicalAiAutoAutolabelTrain").values()} == {
        "AWS::EC2::LaunchTemplate",
        "AWS::IAM::InstanceProfile",
        "AWS::IAM::Policy",
        "AWS::IAM::Role",
        "AWS::SSM::Parameter",
    }
    d = lt["Properties"]["LaunchTemplateData"]
    assert d["MetadataOptions"] == {"HttpPutResponseHopLimit": 1, "HttpTokens": "required"}
    assert d["BlockDeviceMappings"][0]["Ebs"]["DeleteOnTermination"] is True, "a kept volume bills"
    assert "KeyName" not in d, "no SSH key"
    ud = json.dumps(d["UserData"])
    assert "shutdown -h +600" in ud and "run_autolabel_train.sh" in ud


def test_training_role_is_least_privilege(full_asm):
    sts = cfn.statements_for_role(full_asm, "PhysicalAiAutoAutolabelTrain", "AutolabelTrainInstanceRole")
    acts = cfn.allowed_actions(sts)
    # ec2:DescribeInstances only: a claim's proof that the previous attempt stopped
    assert not {a for a in acts if a.startswith(("ec2:", "iam:", "ecr:")) or a.endswith(":*")} - {
        "ec2:DescribeInstances"
    }, acts
    ssm = [
        cfn.render(r)
        for s in sts
        if cfn.is_allow(s) and "ssm:GetParameter" in cfn.as_list(s["Action"])
        for r in cfn.as_list(s["Resource"])
    ]
    assert sorted(r.rsplit(":parameter/", 1)[1] for r in ssm) == sorted(
        ["pai-auto/base/hf-secret-arn", "pai-auto/base/cache-fs-id", "pai-auto/base/cache-mode"]
    )
    # the only secret it reads is the HF token (gated PhysicalAI-AV)
    secrets = [
        cfn.render(r)
        for s in sts
        if cfn.is_allow(s) and any(a.startswith("secretsmanager:") for a in cfn.as_list(s["Action"]))
        for r in cfn.as_list(s["Resource"])
    ]
    assert len(secrets) == 1 and "HfToken" in secrets[0], secrets
    s3 = json.dumps([s for s in sts if any(a.startswith("s3:") for a in cfn.as_list(s["Action"]))])
    for p in ("code/scripts/*", "datasets/*", "runs/stage=autolabel-train/*"):
        assert f"/{p}" in s3, p
    for p in ("clips/*", "code/config/*", 'runs/*"', "runs/stage=autolabel/*", "runs/stage=nurec/*"):
        assert f"/{p}" not in s3, p


def test_stage_machine_and_launch_permissions():
    asm = cfn.synth({**cfn.ALL_FLAGS, "desktopTrigger": "true"})
    fn = [
        r
        for r in asm.resources("PhysicalAiAutoOrchestration", "AWS::Lambda::Function").values()
        if "LT_AUTOLABEL_TRAIN" in (r["Properties"].get("Environment") or {}).get("Variables", {})
    ]
    assert len(fn) == 1
    assert "PhysicalAiAutoAutolabelTrain" in asm.manifest["artifacts"]["PhysicalAiAutoOrchestration"]["dependencies"]
    assert "PhysicalAiAutoAutolabelTrain" in asm.manifest["artifacts"]["PhysicalAiAutoDesktop"]["dependencies"]
    # desktop: the training types and PassRole of the training role only, in their own policy
    (pol,) = [
        r
        for k, r in asm.resources("PhysicalAiAutoDesktop", "AWS::IAM::ManagedPolicy").items()
        if k.startswith("DesktopAutolabelTrainTriggerPolicy")
    ]
    sts = {s["Sid"]: s for s in pol["Properties"]["PolicyDocument"]["Statement"]}
    assert (
        sts["RunAutolabelTrainInstanceTypes"]["Condition"]["StringEquals"]["ec2:InstanceType"]
        == RUNNER_INSTANCE_TYPES["autolabel-train"]
        == S.STAGES["autolabel-train"]["types"]
    )
    pr = sts["PassAutolabelTrainRole"]
    assert pr["Condition"] == {"StringEquals": {"iam:PassedToService": "ec2.amazonaws.com"}}
    assert "paiautoautolabeltraininstancerolearn" in cfn.render(pr["Resource"]).lower()

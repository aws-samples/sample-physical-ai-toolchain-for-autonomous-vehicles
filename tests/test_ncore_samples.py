"""`pai data samples` and `pai data sync-samples`, on in-memory buckets, a made-up sequence and a fake aws CLI
(docs/design/alpamayo2-edge.md D10)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import sys

import pytest
from test_recording import (
    BUCKET,
    DRIVE,
    NC_OUT,
    NC_RUN,
    SEQ,
    SRC,
    LakeS3,
    _data_ncore,
    _Listed,
    active_drive,
    ncore_checks,
    status_of,
)

from helpers import ROOT, load_module, run_python, write_exe
from stacks import layout

FRONT, LEFT, TELE = "camera_front_wide_120fov", "camera_cross_left_120fov", "camera_front_tele_30fov"
PAI_DRIVE = "physicalai-av-0a1b2c3d-0000-4000-8000-000000000001"  # a made-up drive of a PhysicalAI-AV import
SIZE = (64, 32)
XID = "01m8000000000000000000sm01"  # a made-up samples run


@pytest.fixture
def sm(monkeypatch):
    """ncore_samples.py, with its directory on sys.path as in the job."""
    monkeypatch.syspath_prepend(str(ROOT / "containers/recording"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    return load_module("ncore_samples", ROOT / "containers/recording/ncore_samples.py")


def _pose(yaw0: float = 0.7, speed: float = 10.0):
    """rig -> world at t µs: straight at `speed` m/s along yaw0 in a rotated, offset world."""
    c, s = math.cos(yaw0), math.sin(yaw0)

    def pose(t: int):
        d = speed * t / 1e6
        return [[c, -s, 0, 500 + d * c], [s, c, 0, -200 + d * s], [0, 0, 1, 3.0], [0, 0, 0, 1]]

    return pose


def test_the_poses_are_in_the_ego_frame_at_t0(sm):
    """At 10 m/s the ego is 19 m behind 1.9 s before t0, and 64 m ahead 6.4 s after."""
    hist, rot, future = sm.ego_track(_pose(), 4_000_000)
    assert len(hist) == 20 and len(future) == 64
    assert hist[-1] == [0.0, 0.0, 0.0] and rot[-1] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert hist[0] == pytest.approx([-19.0, 0.0, 0.0], abs=1e-6) and future[-1] == pytest.approx([64.0, 0.0, 0.0])
    assert sm.nav_text(future) == "Continue straight"


class _Params:
    """An OpenCV pinhole model as nvidia-ncore holds it (the class name is what calibration() reads)."""

    resolution, focal_length, principal_point = [*SIZE], [50.0, 50.0], [31.5, 15.5]
    radial_coeffs, tangential_coeffs, thin_prism_coeffs = [0.1, -0.05, 0.01, 0, 0, 0], [0.001, 0.002], [0, 0, 0, 0]
    external_distortion_parameters = None


_Params.__name__ = "OpenCVPinholeCameraModelParameters"


class _Camera:
    def __init__(self, size=SIZE):
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", size, (90, 120, 30)).save(buf, "JPEG")
        self.jpeg, self.resolution, self.params = buf.getvalue(), size, _Params()
        self.times = list(range(10_000, 20_000_000, 33_333))  # 30 Hz, the first frame 10 ms after the first pose
        self.T_cam_rig = [[0, 0, 1, 1.5], [-1, 0, 0, 0], [0, -1, 0, 1.4], [0, 0, 0, 1]]

    def frame(self, i: int):
        return self.jpeg, "jpg"


class _Sequence:
    """A made-up 20 s window; the tele camera has another size, so it is a uniform fill."""

    start_us, end_us = 1_000_000_000, 1_020_000_000

    def __init__(self, meta):
        self.camera_ids = [FRONT, LEFT, TELE, "lidar_top"]
        self.pose = _pose()
        self._cams = {FRONT: _Camera(), LEFT: _Camera(), TELE: _Camera((32, 16))}

    def camera(self, cid: str):
        return self._cams[cid]


WINDOW = {"start_s": 0, "duration_s": 20, "poses_s": 20.0}


@pytest.mark.parametrize("hashed", [True, False])
def test_the_samples_job_writes_a_set_that_passes_the_benchs_checks(sm, tmp_path, hashed):
    """Each file is checked against sequence.sha256; a PASS without sequence_sha256 writes nothing."""
    lake, gpu = LakeS3(), LakeS3()
    active_drive(lake)
    doc = ncore_checks((FRONT, LEFT, TELE), ("lidar_top",), window=WINDOW)
    seq_dir = tmp_path / "seq" / "sequence"
    seq_dir.mkdir(parents=True)
    for f in [f"{SEQ}.json", *(s["path"] for s in doc["sequence_meta"]["component_stores"])]:
        (seq_dir / f).write_bytes(f.encode())
        lake.upload(NC_OUT + "sequence/" + f, f.encode())
    doc["sequence_sha256"] = sm.NC.sequence_sha256(seq_dir)
    lake.upload(NC_OUT + "sequence/sequence.sha256", (seq_dir / "sequence.sha256").read_bytes())
    if not hashed:  # the files are there, but checks.json holds no sha256 of their list
        del doc["sequence_sha256"]
    lake.upload(NC_OUT + "checks/checks.json", json.dumps(doc))
    rc = sm.NC.drive_catalog().RC
    rc.allocate(
        rc.Boto3Store(BUCKET, "us-east-2", client=lake),
        stage="ncore-export",
        job="ncore-export",
        region="us-east-2",
        launcher="bin/data_ncore.py",
        command="data samples",
        backend="batch",
        wait_min=60,
        max_skew_s=60,
        run_id=XID,
        params={"DRIVE": DRIVE},
    )
    env = {
        "RUN_ID": XID,
        "NCORE_SOURCE": SRC,
        "NCORE_DRIVE": DRIVE,
        "NCORE_RUN": NC_RUN,
        "AWS_REGION": "us-east-2",
        "DEST_REGION": "us-east-2",
        "NCORE_EXPORT_TARGETS": "us-east-2=gpu",
        "SAMPLES_NAME": "own01",
        "SAMPLES_T0_US": "4000000,9500000",
        "AWS_BATCH_JOB_ID": "job-1",
        "AWS_BATCH_JOB_ATTEMPT": "1",
    }
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
        code = sm.run_job(lake, BUCKET, BUCKET, env=env, dest_s3=gpu, opener=_Sequence)
    rj = lake.json(layout.run_prefix("ncore-export", XID, "restricted") + "run.json")
    if not hashed:
        assert code == 1 and gpu.puts() == [] and rj["status"] == "FAILED"
        assert rj["params"]["reasons"] == ["checks:sequence_sha256"] and rj["outputs"] == []
        return
    assert code == 0, err.getvalue()
    got = [k for op, k, _ in lake.calls if op == "get" and k.startswith(NC_OUT + "sequence/")]
    assert not [k for k in got if "lidar_top" in k] and any(FRONT in k for k in got)
    out = layout.ncore_samples_prefix(SRC, DRIVE, NC_RUN, "own01")
    puts = gpu.puts()
    assert puts[-1] == out + "manifest.json" and all(k.startswith(out) for k in puts)
    assert {c.get("Tagging") for op, k, c in gpu.calls if op == "put"} == {"pai-pii=unredacted"}
    root = tmp_path / "set"
    for k in puts:
        (root / k[len(out) :]).parent.mkdir(parents=True, exist_ok=True)
        (root / k[len(out) :]).write_bytes(gpu._version(k)[2])
    sha = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    docs = sm.S.check_set(root, sha)  # the bench's one full check of a downloaded set
    assert [d["sample_id"] for d in docs] == ["t004000", "t009500"]
    assert json.loads((root / "manifest.json").read_text())["source"] == {"drive": DRIVE, "ncore_run": NC_RUN}
    d = docs[0]
    assert sorted(d["uniform_cameras"]) == sorted(n for n in sm.S.NAMES if n.lower() not in (FRONT, LEFT))
    assert set(d["calibration"]) == {FRONT.upper(), LEFT.upper()} and d["nav_text"] == "Continue straight"
    assert d["calibration"][FRONT.upper()]["distortion"] == [0.1, -0.05, 0.001, 0.002, 0.01]
    # NCore's principal point [31.5, 15.5] (from the first pixel's corner) is OpenCV's [31.0, 15.0] (from its centre)
    assert [d["calibration"][FRONT.upper()][k] for k in ("cx", "cy")] == [31.0, 15.0]
    # The front camera at or before each 0.1 s step from t0 - 1.9 s to t0 + 6.4 s (30 Hz here)
    shown = [f["t_us"] for f in d["display_frames"]]
    assert len(shown) == 84 and shown[0] <= 4_000_000 - 1_900_000 < shown[0] + 100_000 and shown[-1] <= 10_400_000
    assert (
        all(b > a for a, b in zip(shown, shown[1:])) and (root / "t004000" / d["display_frames"][0]["file"]).is_file()
    )
    assert rj["status"] == "SUCCEEDED" and rj["outputs"] == [{"uri": f"s3://gpu/{out}", "name": "samples"}]
    assert rj["params"]["mode"] == "samples" and rj["params"]["manifest_sha256"] == sha
    assert f"size:{TELE}" in rj["params"]["warnings"] and status_of(lake, "ncore-export", XID)["status"] == "succeeded"


# A folder for data samples --sequence-s3: an NCore run's sequence/ or an own datasets/ folder without checks.json
FOLDER = "datasets/own/bag01/"
STORES = ["bag01.ncore4.zarr.itar", f"bag01.ncore4-{FRONT}.zarr.itar", f"bag01.ncore4-{LEFT}.zarr.itar"]
META = {
    "sequence_id": "bag01",
    "sequence_timestamp_interval_us": {"start": 1_000_000_000, "stop": 1_020_000_001},
    "component_stores": [
        {"path": STORES[0], "components": {"poses": {"default": {}}, "intrinsics": {"default": {}}}},
        {"path": STORES[1], "components": {"cameras": {FRONT: {}}}},
        {"path": STORES[2], "components": {"cameras": {LEFT: {}}}},
        {"path": "bag01.ncore4-lidar_top.zarr.itar", "components": {"lidars": {"lidar_top": {}}}},
    ],
}


class _Folder(LakeS3):
    """LakeS3 with the one-folder listing (Delimiter "/") that the plan reads."""

    def list_objects_v2(self, Bucket, Prefix, Delimiter=None, ContinuationToken=None):
        files = [k for k in self.keys(Prefix) if "/" not in k[len(Prefix) :]]
        return {"Contents": [{"Key": k, "Size": len(self._version(k)[2])} for k in files], "IsTruncated": False}


def _sequence(bucket: LakeS3, folder: str, front: str = FRONT) -> list[str]:
    """The folder's meta .json and stores, its front camera named front -> the stores that a set reads."""
    stores = [s.replace(FRONT, front) for s in STORES]
    bucket.upload(folder + "bag01.json", json.dumps(META).replace(FRONT, front))
    for s in [*stores, "bag01.ncore4-lidar_top.zarr.itar"]:
        bucket.upload(folder + s, s.encode())
    return stores


class _Boreas(_Sequence):
    """The made-up window with a Boreas import's front camera name."""

    def __init__(self, meta):
        super().__init__(meta)
        self.camera_ids[0] = "camera_front"
        self._cams["camera_front"] = self._cams.pop(FRONT)


@pytest.mark.parametrize("kind", ["import", "folder", "fail", "boreas"])
def test_the_samples_job_makes_a_set_from_a_sequence_folder_of_the_artifacts_bucket(sm, tmp_path, kind):
    """SAMPLES_FRONT_CAMERA puts another camera, with its calibration, in the front wide slot."""
    lake, gpu = LakeS3(), LakeS3()
    active_drive(lake)
    folder = FOLDER if kind == "folder" else NC_OUT + "sequence/"
    _sequence(gpu, folder)
    if kind != "folder":
        gpu.upload(
            NC_OUT + "checks/checks.json", json.dumps({"verdict": "FAIL" if kind == "fail" else "PASS", "drive": DRIVE})
        )
    rc = sm.NC.drive_catalog().RC
    rc.allocate(
        rc.Boto3Store(BUCKET, "us-east-2", client=lake),
        stage="ncore-export",
        job="ncore-export",
        region="us-east-2",
        launcher="bin/data_ncore.py",
        command="data samples",
        backend="batch",
        wait_min=60,
        max_skew_s=60,
        run_id=XID,
        params={"DATASET_S3": f"s3://gpu/{folder}"},
    )
    env = {
        "RUN_ID": XID,
        "SAMPLES_SEQUENCE": folder,
        "SAMPLES_STORES": ",".join(STORES),
        **({} if kind == "folder" else {"SAMPLES_PARENT": f"dataset-import/{NC_RUN}"}),
        **({"SAMPLES_FRONT_CAMERA": "camera_front"} if kind == "boreas" else {}),
        "AWS_REGION": "us-east-2",
        "DEST_REGION": "us-east-2",
        "NCORE_EXPORT_TARGETS": "us-east-2=gpu",
        "SAMPLES_NAME": "own01",
        "SAMPLES_T0_US": "4000000",
        "AWS_BATCH_JOB_ID": "job-1",
        "AWS_BATCH_JOB_ATTEMPT": "1",
    }
    opened = []
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
        code = sm.run_job(
            lake,
            BUCKET,
            BUCKET,
            env=env,
            dest_s3=gpu,
            opener=lambda s: opened.append(s) or (_Boreas if kind == "boreas" else _Sequence)(s),
        )
    rj = lake.json(layout.run_prefix("ncore-export", XID, "restricted") + "run.json")
    if kind == "fail":
        assert code == 1 and gpu.puts() == [] and rj["params"]["reasons"] == ["checks:verdict:FAIL"]
        return
    assert code == 0, err.getvalue()
    assert [k for op, k, _ in gpu.calls if op == "get" and k.startswith(folder)] == [folder + s for s in STORES]
    assert [p.name for p in opened[0]] == STORES
    out = layout.sequence_samples_prefix(folder, "own01")
    puts = gpu.puts()
    assert puts[-1] == out + "manifest.json" and all(k.startswith(out) for k in puts)
    assert {c.get("Tagging") for op, k, c in gpu.calls if op == "put"} == {"pai-pii=unredacted"}
    root = tmp_path / "set"
    for k in puts:
        (root / k[len(out) :]).parent.mkdir(parents=True, exist_ok=True)
        (root / k[len(out) :]).write_bytes(gpu._version(k)[2])
    docs = sm.S.check_set(root, hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest())
    sha = sm.stores_sha256({s: hashlib.sha256(s.encode()).hexdigest() for s in STORES})
    want = {"sequence": FOLDER, "sha256": sha} if kind == "folder" else {"drive": DRIVE, "ncore_run": NC_RUN}
    assert json.loads((root / "manifest.json").read_text())["source"] == want and len(docs) == 1
    assert rj["inputs"][0] == {"uri": f"s3://gpu/{folder}", "name": "sequence", "sha256": sha}
    parents = [(p["stage"], p["run_id"]) for p in rj["parents"]]
    assert parents == ([] if kind == "folder" else [("dataset-import", NC_RUN)]) and rj["status"] == "SUCCEEDED"
    assert FRONT.upper() not in docs[0]["uniform_cameras"] and FRONT.upper() in docs[0]["calibration"]
    assert rj["params"].get("front_camera") == ("camera_front" if kind == "boreas" else None)


def test_the_recipe_format_writes_the_sft_recipes_tartan_layout_of_the_whole_sequence(sm, tmp_path):
    """The rig poses go at 100 Hz into super_odom/ as x y z qx qy qz qw (D14)."""
    import tarfile

    import numpy as np

    lake, gpu = LakeS3(), LakeS3()
    active_drive(lake)
    folder = NC_OUT + "sequence/"
    _sequence(gpu, folder)
    gpu.upload(NC_OUT + "checks/checks.json", json.dumps({"verdict": "PASS", "drive": DRIVE}))
    rc = sm.NC.drive_catalog().RC
    rc.allocate(
        rc.Boto3Store(BUCKET, "us-east-2", client=lake),
        stage="ncore-export",
        job="ncore-export",
        region="us-east-2",
        launcher="bin/data_ncore.py",
        command="data samples",
        backend="batch",
        wait_min=60,
        max_skew_s=60,
        run_id=XID,
        params={"DATASET_S3": f"s3://gpu/{folder}"},
    )
    env = {
        "RUN_ID": XID,
        "SAMPLES_SEQUENCE": folder,
        "SAMPLES_STORES": ",".join(STORES),
        "SAMPLES_PARENT": f"dataset-import/{NC_RUN}",
        "AWS_REGION": "us-east-2",
        "DEST_REGION": "us-east-2",
        "NCORE_EXPORT_TARGETS": "us-east-2=gpu",
        "SAMPLES_NAME": "sft01",
        "SAMPLES_FORMAT": "recipe",
        "AWS_BATCH_JOB_ID": "job-1",
        "AWS_BATCH_JOB_ATTEMPT": "1",
    }
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
        code = sm.run_job(lake, BUCKET, BUCKET, env=env, dest_s3=gpu, opener=_Sequence)
    assert code == 0, err.getvalue()
    out = layout.sequence_recipe_prefix(folder, "sft01")
    assert out == layout.drive_prefix("ncore", SRC, DRIVE, NC_RUN) + "recipe/sft01/"
    puts = gpu.puts()
    assert puts[-1] == out + "recipe.json" and all(k.startswith(out) for k in puts)
    assert {c.get("Tagging") for op, k, c in gpu.calls if op == "put"} == {"pai-pii=unredacted"}
    root = tmp_path / "recipe"
    for k in puts:
        (root / k[len(out) :]).parent.mkdir(parents=True, exist_ok=True)
        (root / k[len(out) :]).write_bytes(gpu._version(k)[2])
    doc = json.loads((root / "recipe.json").read_text())
    assert (doc["format"], doc["recording"], doc["camera"]) == (sm.RECIPE_FORMAT, DRIVE, FRONT)
    assert all(hashlib.sha256((root / f).read_bytes()).hexdigest() == h for f, h in doc["files"].items())
    with tarfile.open(root / DRIVE / "image_left_color.tar") as tar:
        names = tar.getnames()
        stamps = tar.extractfile("image_left_color/timestamps.txt").read().decode().split()
    images = sorted(n for n in names if n.endswith(".jpg"))
    assert images == [f"image_left_color/{i:06d}.jpg" for i in range(len(images))] == images
    times = [round(float(t) * 1e6) for t in stamps]
    assert len(times) == len(images) == doc["frames"] and all(b > a for a, b in zip(times, times[1:]))
    assert times[0] == _Sequence.start_us + 10_000  # the camera's own times, made absolute
    odo = np.load(root / DRIVE / "super_odom/odometry.npy", allow_pickle=False)
    pose_t = [round(float(t) * 1e6) for t in (root / DRIVE / "super_odom/timestamps.txt").read_text().split()]
    assert odo.shape == (len(pose_t), 7) == (doc["poses"], 7) and np.isfinite(odo).all()
    assert pose_t[0] == _Sequence.start_us and pose_t[-1] == _Sequence.end_us and pose_t[1] - pose_t[0] == 10_000
    assert np.allclose(np.linalg.norm(odo[:, 3:7], axis=1), 1.0)
    assert (doc["start_time_us"], doc["end_time_us"]) == (_Sequence.start_us, _Sequence.end_us)
    rj = lake.json(layout.run_prefix("ncore-export", XID, "restricted") + "run.json")
    assert rj["params"]["mode"] == "recipe" and rj["outputs"] == [{"uri": f"s3://gpu/{out}", "name": "recipe"}]
    # A t0 or a run of the restricted bucket is refused before any write
    for bad in ({"SAMPLES_T0_US": "4000000"}, {"SAMPLES_SEQUENCE": "", "SAMPLES_FORMAT": "recipe"}):
        assert sm.job_values(sm.NC.drive_catalog().L, {**env, **bad}) is None


def test_the_quaternion_of_a_rotation_has_unit_length_and_round_trips(sm):
    import numpy as np

    for yaw, pitch in ((0.0, 0.0), (3.1, 0.2), (-1.0, -1.4), (1.57, 0.0)):
        cz, sz, cy, sy = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        x, y, z, w = sm.rot_quat(R)
        back = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        assert np.allclose(back, R, atol=1e-9) and w >= 0


@pytest.mark.parametrize("folder", [FOLDER, NC_OUT + "sequence/"])
def test_the_lineage_of_a_sequence_folder_run_lists_the_set_that_it_staged(folder):
    """A data samples --sequence-s3 run has a dataset import or no run as its parent."""
    from pipeline_cli.lib import runs

    names, prefix = {"gpu": "gpu", "restricted": "restricted"}, layout.run_prefix("ncore-export", XID, "restricted")
    staged = runs.sequence_staged("ncore-export", {"mode": "samples", "sequence": folder, "name": "own01"})

    def mine(name: str) -> bool:
        uri = f"s3://gpu/{layout.sequence_samples_prefix(folder, name)}"
        return runs.own_write("restricted", "ncore-export", XID, prefix, names, set(), uri, staged)

    assert mine("own01") and not mine("own02")
    assert runs.sequence_staged("ncore-export", {"mode": "samples", "name": "own01"}) is None


@pytest.mark.parametrize(
    "kind,t0,code",
    [
        ("folder", "4.0,9.5", 0),
        ("folder", "15.0", 2),
        ("physicalai-av", "4.0", 2),
        ("import", "4.0", 0),
        ("fail", "4.0", 2),
        ("boreas", "4.0", 0),
        ("no-front", "4.0", 2),
        ("no-sha256", "4.0", 2),
    ],
)
def test_data_samples_plans_a_sequence_folder_from_its_meta_json(monkeypatch, kind, t0, code):
    """--sequence-s3: the folder's one meta .json gives the stores, the cameras and the pose span."""
    s3, gpu = _Listed(), _Folder()
    active_drive(s3)
    s3.upload(layout.status_key("dataset-import", NC_RUN), json.dumps({"stage": "dataset-import", "run_id": NC_RUN}))
    folder = {"folder": FOLDER, "physicalai-av": "datasets/physicalai-av/clip01/"}.get(kind, NC_OUT + "sequence/")
    stores = _sequence(gpu, folder, "camera_front" if kind in ("boreas", "no-front") else FRONT)
    checks = {"verdict": "FAIL" if kind == "fail" else "PASS", "drive": DRIVE}
    gpu.upload(
        NC_OUT + "checks/checks.json",
        json.dumps({**checks, **({"sequence_sha256": "a" * 64} if kind == "no-sha256" else {})}),
    )
    env = {
        "CMD": "samples",
        "SEQUENCE_S3": f"s3://gpu/{folder}",
        "T0": t0,
        "NAME": "own01",
        "REGION": "us-east-2",
        "SRC_REGION": "us-east-1",
        "ALLOW_UNREDACTED": "1",
        **({"FRONT_CAMERA": "camera_front"} if kind == "boreas" else {}),
    }
    got, allocated, submitted, text = _data_ncore(monkeypatch, s3, {**env, "DRY_RUN": "1"}, gpu=gpu)
    assert got == code and allocated == submitted == [], text
    if code:
        why = {
            "folder": "before t0 + 6.4 s",
            "physicalai-av": "PhysicalAI-AV",
            "fail": "is FAIL",
            "no-sha256": "no sequence.sha256",
        }
        assert why.get(kind, f"has no {FRONT}: a bench sample needs the frames of the front wide slot") in text, text
        return
    shown = f"camera_front (as {FRONT})" if kind == "boreas" else FRONT
    assert f"cameras  {LEFT}, {shown}; uniform fill: 4" in text and "reads    3 store files of bag01.json" in text
    got, allocated, submitted, text = _data_ncore(monkeypatch, s3, env, gpu=gpu)
    assert got == 0 and allocated == [
        ("ncore-export", {"DATASET_S3": f"s3://gpu/{folder}", **({} if kind == "folder" else {"DRIVE": DRIVE})})
    ]
    (job,) = submitted
    sent = {e["name"]: e["value"] for e in job["containerOverrides"]["environment"]}
    assert sent == {
        "RUN_ID": NC_RUN,
        "DEST_REGION": "us-east-2",
        "SAMPLES_NAME": "own01",
        "SAMPLES_T0_US": "4000000" + (",9500000" if kind == "folder" else ""),
        "SAMPLES_SEQUENCE": folder,
        "SAMPLES_STORES": ",".join(stores),
        **({} if kind == "folder" else {"SAMPLES_PARENT": f"dataset-import/{NC_RUN}"}),
        **({"SAMPLES_FRONT_CAMERA": "camera_front"} if kind == "boreas" else {}),
    }
    assert f"--sequence-s3 s3://gpu/{folder} --name own01" in text


def test_data_samples_format_recipe_plans_the_whole_sequence_and_takes_no_t0(monkeypatch):
    """--format recipe (D14): the whole --sequence-s3 sequence, the front camera only."""
    s3, gpu = _Listed(), _Folder()
    active_drive(s3)
    s3.upload(layout.status_key("dataset-import", NC_RUN), json.dumps({"stage": "dataset-import", "run_id": NC_RUN}))
    folder = NC_OUT + "sequence/"
    _sequence(gpu, folder, FRONT)
    gpu.upload(NC_OUT + "checks/checks.json", json.dumps({"verdict": "PASS", "drive": DRIVE}))
    env = {
        "CMD": "samples",
        "SEQUENCE_S3": f"s3://gpu/{folder}",
        "FORMAT": "recipe",
        "NAME": "sft01",
        "REGION": "us-east-2",
        "SRC_REGION": "us-east-1",
        "ALLOW_UNREDACTED": "1",
    }
    got, _, submitted, text = _data_ncore(monkeypatch, s3, dict(env), gpu=gpu)
    assert got == 0, text
    assert "recipe   the whole sequence" in text and f"the {FRONT} camera's JPEGs" in text
    assert f"output   s3://gpu/{layout.sequence_recipe_prefix(folder, 'sft01')}" in text
    sent = {e["name"]: e["value"] for e in submitted[0]["containerOverrides"]["environment"]}
    assert (sent["SAMPLES_FORMAT"], sent.get("SAMPLES_T0_US", "")) == ("recipe", "")
    for bad in ({"T0": "4.0"}, {"SEQUENCE_S3": "", "DRIVE": DRIVE, "RUN": NC_RUN}):
        got, allocated, submitted, text = _data_ncore(monkeypatch, s3, {**env, **bad, "DRY_RUN": "1"}, gpu=gpu)
        assert got == 2 and allocated == submitted == [] and "--format recipe takes the whole sequence" in text


@pytest.mark.parametrize("t0,code", [("4.0,9.5,13.6", 0), ("4.0,15.0", 2), ("1.5", 2)])
def test_data_samples_plans_only_windows_that_the_poses_cover(monkeypatch, t0, code):
    """Each t0 needs 2 s of the window before it and 6.4 s of poses after it."""
    s3 = _Listed()
    active_drive(s3)
    s3.upload(NC_OUT + "checks/checks.json", json.dumps(ncore_checks((FRONT,), window=WINDOW)))
    env = {
        "CMD": "samples",
        "DRIVE": DRIVE,
        "RUN": NC_RUN,
        "T0": t0,
        "NAME": "own01",
        "REGION": "us-east-2",
        "SRC_REGION": "us-east-1",
    }
    got, allocated, submitted, text = _data_ncore(monkeypatch, s3, dict(env))
    assert got == 2 and "--allow-unredacted" in text and allocated == submitted == []
    got, allocated, submitted, text = _data_ncore(monkeypatch, s3, {**env, "ALLOW_UNREDACTED": "1", "DRY_RUN": "1"})
    assert got == code and allocated == submitted == [], text
    if code:
        assert "a sample needs 2 s of history" in text or "before t0 + 6.4 s" in text, text
        return
    assert f"cameras  {FRONT}; uniform fill: 5" in text and "/samples/own01/" in text
    got, allocated, submitted, text = _data_ncore(monkeypatch, s3, {**env, "ALLOW_UNREDACTED": "1"})
    assert got == 0 and allocated == [("ncore-export", {"DRIVE": DRIVE, "INGEST_KEY": NC_OUT + "checks/checks.json"})]
    (job,) = submitted
    assert job["jobDefinition"] == "samples-jd" and {
        e["name"]: e["value"] for e in job["containerOverrides"]["environment"]
    } == {
        "RUN_ID": NC_RUN,
        "NCORE_SOURCE": SRC,
        "NCORE_DRIVE": DRIVE,
        "NCORE_RUN": NC_RUN,
        "DEST_REGION": "us-east-2",
        "SAMPLES_NAME": "own01",
        "SAMPLES_T0_US": "4000000,9500000,13600000",
    }


# The copy's fake aws: nothing at the destination; put-object stores its --body under FAKE_LOG.store/
_SYNC_AWS = r"""
import json, os, shutil, sys
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(json.dumps(a) + "\n")
if a[:2] == ["ssm", "get-parameter"]:
    name = a[a.index("--name") + 1]
    print({"/pai-auto/artifacts/bucket": "gpu-bucket", "/pai-auto/datalake/bucket": "lake-bucket"}[name]); sys.exit(0)
if a[:2] == ["s3api", "get-object"]:
    key = a[a.index("--key") + 1]
    if key.startswith("catalog/drives/"):
        open(a[-1], "w").write(os.environ["FAKE_DRIVE"]); sys.exit(0)
    shutil.copy(os.path.join(os.environ["STAGED"], key.rsplit("/samples/", 1)[1].split("/", 1)[1]), a[-1]); sys.exit(0)
if a[:2] == ["s3", "cp"]:
    rel = a[2].rsplit("/samples/", 1)[1].split("/", 1)[1]
    shutil.copy(os.path.join(os.environ["STAGED"], rel), a[3]); sys.exit(0)
if a[:2] == ["s3api", "head-object"]:
    sys.exit(254)
if a[:2] == ["s3api", "put-object"]:
    store = os.environ["FAKE_LOG"] + ".store"
    os.makedirs(store, exist_ok=True)
    shutil.copy(a[a.index("--body") + 1], os.path.join(store, a[a.index("--key") + 1].replace("/", "|")))
sys.exit(0)
"""


@pytest.mark.parametrize("source", ["own", "other", "folder", "other-folder", "other-bucket", "physicalai-av"])
def test_sync_samples_copies_a_checked_set_of_its_drive_into_datasets(sm, tmp_path, source):
    """A set of a datasets/ folder is staged under ncore/datasets/ and names the folder."""
    other = "01m8000000000000000000nc09"
    folders = ("folder", "other-folder", "other-bucket")
    made = sm.build_set(
        _Sequence(None),
        [4_000_000],
        tmp_path / "staged",
        {"sequence": "datasets/own/other/" if source == "other-folder" else FOLDER, "sha256": "a" * 64}
        if source in folders
        else {"drive": DRIVE, "ncore_run": NC_RUN if source == "own" else other},
    )
    bucket = "other-bucket" if source == "other-bucket" else "gpu-bucket"
    folder = {"DRIVE": "", "RUN": "", "SEQUENCE_S3": f"s3://{bucket}/{FOLDER}"} if source in folders else {}
    if source == "physicalai-av":  # the drive record of an import of PhysicalAI-AV
        record = {"drive_id": PAI_DRIVE, "source": "physicalai-av", "status": "active"}
        folder = {"DRIVE": PAI_DRIVE, "FAKE_DRIVE": json.dumps(record)}
    bindir, log = tmp_path / "bin", tmp_path / "aws.log"
    bindir.mkdir()
    write_exe(bindir, "aws", _SYNC_AWS, shebang=f"#!{sys.executable}\n")

    def sync(**extra):
        log.write_text("")
        r = run_python(
            "-I",
            ROOT / "bin/upload_samples.py",
            "sync",
            capture_output=True,
            text=True,
            timeout=60,
            env={
                "PATH": f"{bindir}:/usr/bin:/bin",
                "HOME": str(tmp_path),
                "FAKE_LOG": str(log),
                "STAGED": str(tmp_path / "staged"),
                "FAKE_DRIVE": json.dumps({"drive_id": DRIVE, "source": SRC, "status": "active"}),
                "REGION": "us-east-2",
                "DRIVE": DRIVE,
                "RUN": NC_RUN,
                "NAME": "own01",
                "TMPDIR": str(tmp_path),
                **extra,
            },
        )
        return r, [json.loads(x) for x in log.read_text().splitlines()]

    r, calls = sync(DRY_RUN="1", **folder)
    key = f"datasets/alpamayo2edge/samples/own01/{made['sha256']}/"
    refused = {
        "other": "its source is not drive",
        "other-folder": f"its source is not the folder {FOLDER}",
        "other-bucket": "not a folder of s3://gpu-bucket/",
        "physicalai-av": "PhysicalAI-AV data",
    }
    if source in refused:
        assert r.returncode == 2 and refused[source] in r.stderr and "nothing was copied" in r.stderr
        assert not [c for c in calls if c[:2] == ["s3api", "put-object"]]
        return
    assert r.returncode == 0 and f"destination: s3://gpu-bucket/{key} (not there yet)" in r.stdout, r.stderr
    assert not [c for c in calls if c[:2] in (["s3", "cp"], ["s3api", "put-object"])]  # the plan: the manifest only
    staged = (
        layout.sequence_samples_prefix(FOLDER, "own01")
        if folder
        else layout.ncore_samples_prefix(SRC, DRIVE, NC_RUN, "own01")
    )
    assert f"source: s3://gpu-bucket/{staged} (" in r.stdout
    r, calls = sync(**folder)
    puts = [c[c.index("--key") + 1] for c in calls if c[:2] == ["s3api", "put-object"]]
    # sample.json, the 22 frames and the 84 display frames of the one sample, then manifest.json
    assert r.returncode == 0 and puts[-1] == key + "manifest.json" and len(puts) == 24 + 84, r.stderr
    assert all(c[c.index("--tagging") + 1] == "pai-pii=unredacted" for c in calls if c[:2] == ["s3api", "put-object"])
    stored = (tmp_path / "aws.log.store" / (key + "manifest.json").replace("/", "|")).read_bytes()
    assert stored == made["manifest"] and f"--samples s3://gpu-bucket/{key}" in r.stdout


def _job_env(folder: str, **over) -> dict:
    """The samples job's environment for a sequence folder; an NCore sequence/ gets its parent."""
    env = {
        "RUN_ID": XID,
        "SAMPLES_SEQUENCE": folder,
        "SAMPLES_STORES": ",".join(STORES),
        **({"SAMPLES_PARENT": f"dataset-import/{NC_RUN}"} if folder.startswith("ncore/") else {}),
        "DEST_REGION": "us-east-2",
        "SAMPLES_NAME": "own01",
        "SAMPLES_T0_US": "4000000",
    }
    return {k: v for k, v in {**env, **over}.items() if v is not None}


@pytest.mark.parametrize(
    "over",
    [
        {},
        {"SAMPLES_STORES": "../bag01.ncore4.zarr.itar"},
        {"SAMPLES_STORES": "bag01.json"},
        {"SAMPLES_STORES": f"{STORES[0]},{STORES[0]}"},
        {"SAMPLES_PARENT": "dataset-import/01m8000000000000000000nc09"},  # another run than the key's
        {"SAMPLES_PARENT": f"nurec/{NC_RUN}"},  # a stage that writes no sequence/
        {"SAMPLES_PARENT": None},
        {"SAMPLES_FRONT_CAMERA": LEFT},  # the camera of another slot
        {"SAMPLES_FRONT_CAMERA": "camera_front"},
        {"SAMPLES_SEQUENCE": f"ncore/source=physicalai-av/drive_id={PAI_DRIVE}/run_id={NC_RUN}/sequence/"},
        {"SAMPLES_SEQUENCE": "datasets/copy/clipgt-0a1b2c3d-0000-4000-8000-000000000001/", "SAMPLES_PARENT": None},
        {"SAMPLES_SEQUENCE": "datasets/own/../bag01/", "SAMPLES_PARENT": None},
    ],
)
def test_the_samples_job_takes_only_the_sequence_stores_parent_and_camera_of_their_rules(sm, over):
    """A value that breaks a rule gives None, and the job writes nothing (exit 2)."""
    ok = over in ({}, {"SAMPLES_FRONT_CAMERA": "camera_front"})
    with contextlib.redirect_stderr(io.StringIO()) as err:
        got = sm.job_values(layout, _job_env(NC_OUT + "sequence/", **over))
    assert (got is not None) is ok, err.getvalue()
    if "physicalai-av" in str(over) or "clipgt-" in str(over):
        assert "PhysicalAI-AV" in err.getvalue()


@pytest.mark.parametrize("kind", ["tied", "tampered"])
def test_an_ncore_export_copys_stores_must_match_the_sequence_sha256_of_its_pass(sm, tmp_path, kind):
    """The job reads sequence.sha256 first, which must hash to the PASS's sequence_sha256."""
    lake, gpu = LakeS3(), LakeS3()
    active_drive(lake)
    folder = NC_OUT + "sequence/"
    _sequence(gpu, folder)
    lines = "".join(f"{s}\t{hashlib.sha256(s.encode()).hexdigest()}\n" for s in sorted(STORES)).encode()
    gpu.upload(folder + "sequence.sha256", lines)
    doc = {"verdict": "PASS", "drive": DRIVE, "sequence_sha256": hashlib.sha256(lines).hexdigest()}
    gpu.upload(NC_OUT + "checks/checks.json", json.dumps(doc))
    if kind == "tampered":
        gpu.upload(folder + STORES[1], b"another camera store")
    rc = sm.NC.drive_catalog().RC
    rc.allocate(
        rc.Boto3Store(BUCKET, "us-east-2", client=lake),
        stage="ncore-export",
        job="ncore-export",
        region="us-east-2",
        launcher="bin/data_ncore.py",
        command="data samples",
        backend="batch",
        wait_min=60,
        max_skew_s=60,
        run_id=XID,
        params={"DATASET_S3": f"s3://gpu/{folder}", "DRIVE": DRIVE},
    )
    env = {**_job_env(folder), "AWS_REGION": "us-east-2", "NCORE_EXPORT_TARGETS": "us-east-2=gpu"}
    env.update(AWS_BATCH_JOB_ID="job-1", AWS_BATCH_JOB_ATTEMPT="1")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        code = sm.run_job(lake, BUCKET, BUCKET, env=env, dest_s3=gpu, opener=_Sequence)
    rj = lake.json(layout.run_prefix("ncore-export", XID, "restricted") + "run.json")
    got = [k for op, k, _ in gpu.calls if op == "get" and k.startswith(folder)]
    assert got[0] == folder + "sequence.sha256"
    if kind == "tampered":
        assert code == 1 and gpu.puts() == [] and rj["params"]["reasons"] == [f"sha256:{STORES[1]}"]
    else:
        assert code == 0 and rj["status"] == "SUCCEEDED"


def test_the_front_camera_fills_the_front_wide_slot_of_a_run_of_the_restricted_bucket(sm, tmp_path):
    lake, gpu = LakeS3(), LakeS3()
    active_drive(lake)
    doc = ncore_checks(("camera_front", LEFT, TELE), ("lidar_top",), window=WINDOW)
    seq_dir = tmp_path / "seq" / "sequence"
    seq_dir.mkdir(parents=True)
    for f in [f"{SEQ}.json", *(s["path"] for s in doc["sequence_meta"]["component_stores"])]:
        (seq_dir / f).write_bytes(f.encode())
        lake.upload(NC_OUT + "sequence/" + f, f.encode())
    doc["sequence_sha256"] = sm.NC.sequence_sha256(seq_dir)
    lake.upload(NC_OUT + "sequence/sequence.sha256", (seq_dir / "sequence.sha256").read_bytes())
    lake.upload(NC_OUT + "checks/checks.json", json.dumps(doc))
    rc = sm.NC.drive_catalog().RC
    rc.allocate(
        rc.Boto3Store(BUCKET, "us-east-2", client=lake),
        stage="ncore-export",
        job="ncore-export",
        region="us-east-2",
        launcher="bin/data_ncore.py",
        command="data samples",
        backend="batch",
        wait_min=60,
        max_skew_s=60,
        run_id=XID,
        params={"DRIVE": DRIVE},
    )
    env = {
        "RUN_ID": XID,
        "NCORE_SOURCE": SRC,
        "NCORE_DRIVE": DRIVE,
        "NCORE_RUN": NC_RUN,
        "AWS_REGION": "us-east-2",
        "DEST_REGION": "us-east-2",
        "NCORE_EXPORT_TARGETS": "us-east-2=gpu",
        "SAMPLES_NAME": "own01",
        "SAMPLES_T0_US": "4000000",
        "SAMPLES_FRONT_CAMERA": "camera_front",
        "AWS_BATCH_JOB_ID": "job-1",
        "AWS_BATCH_JOB_ATTEMPT": "1",
    }
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
        code = sm.run_job(lake, BUCKET, BUCKET, env=env, dest_s3=gpu, opener=_Boreas)
    assert code == 0, err.getvalue()
    got = [k for op, k, _ in lake.calls if op == "get" and k.startswith(NC_OUT + "sequence/")]
    assert any(k.endswith(f"{SEQ}.ncore4-camera_front.zarr.itar") for k in got)
    out = layout.ncore_samples_prefix(SRC, DRIVE, NC_RUN, "own01")
    sample = json.loads(gpu._version(out + "t004000/sample.json")[2])
    assert FRONT.upper() not in sample["uniform_cameras"] and FRONT.upper() in sample["calibration"]


@pytest.mark.parametrize("kind", ["drive", "meta", "store", "two-slots"])
def test_data_samples_refuses_physicalai_av_data_and_a_front_camera_of_another_slot(monkeypatch, kind):
    """The plan refuses by the drive record or a clipgt-<uuid> name in the meta .json, before the job starts."""
    s3, gpu = _Listed(), _Folder()
    record = {"schema_version": 1, "drive_id": PAI_DRIVE, "source": "physicalai-av", "status": "active"}
    s3.upload(f"catalog/drives/{PAI_DRIVE}.json", json.dumps(record))
    clip = "clipgt-0a1b2c3d-0000-4000-8000-000000000001"
    if kind == "store":
        gpu.upload(FOLDER + "bag01.json", json.dumps(META).replace(STORES[2], f"{clip}.ncore4-{LEFT}.zarr.itar"))
    else:
        gpu.upload(FOLDER + "bag01.json", json.dumps({**META, "sequence_id": clip}))
    for s in STORES:
        gpu.upload(FOLDER + s, s.encode())
    env = {"CMD": "samples", "T0": "4.0", "NAME": "own01", "REGION": "us-east-2", "SRC_REGION": "us-east-1"}
    env.update(ALLOW_UNREDACTED="1", DRY_RUN="1")
    if kind == "drive":
        env.update(DRIVE=PAI_DRIVE, RUN=NC_RUN)
    else:
        env.update(SEQUENCE_S3=f"s3://gpu/{FOLDER}", **({"FRONT_CAMERA": LEFT} if kind == "two-slots" else {}))
    got, allocated, submitted, text = _data_ncore(monkeypatch, s3, env, gpu=gpu)
    assert got == 2 and allocated == submitted == [], text
    assert ("not the camera of another slot" if kind == "two-slots" else "PhysicalAI-AV data") in text, text

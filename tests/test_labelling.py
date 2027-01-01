"""External labelling: the package, the camera rule, labels import and download, the Segments.ai adapter. Made-up data,
no AWS, no network (docs/design/external-labelling.md)."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
from test_ncore_samples import FRONT, LEFT, XID, _Camera, _Folder, _Params, _pose, _sequence, sm  # noqa: F401
from test_recording import BUCKET, DRIVE, NC_OUT, NC_RUN, LakeS3, _data_ncore, _Listed, active_drive

from helpers import ROOT, load_module
from pipeline_cli.core.errors import BadKey, Forbidden, NotFound
from pipeline_cli.lib import labelling
from stacks import layout

PK = labelling.PK
OBJECT_RIG = (12.0, 2.0, 0.8)  # a made-up object 12 m ahead and 2 m left of the rig, in frames 0-2 only


class _Fisheye(_Params):
    pass


_Fisheye.__name__ = "OpenCVFisheyeCameraModelParameters"


class _Lidar:
    """10 Hz frames. The first 120 hold a 27-point cube around OBJECT_RIG, every frame a far ground row."""

    def __init__(self):
        self.times = list(range(50_000, 20_000_000, 100_000))

    def points(self, i: int):
        ground = [[x, 0.0, 0.0, 0.5] for x in range(30, 40)]
        cube = [
            [OBJECT_RIG[0] + dx, OBJECT_RIG[1] + dy, OBJECT_RIG[2] + dz, 0.9]
            for dx in (-0.5, 0, 0.5)
            for dy in (-0.3, 0, 0.3)
            for dz in (-0.3, 0, 0.3)
        ]
        return np.asarray(ground + (cube if i < 120 else []), np.float32)  # 3 of 5 frames


class _LabSequence:
    """20 s in a turning, offset world: one lidar, two pinhole cameras and one fisheye."""

    start_us, end_us = 1_000_000_000, 1_020_000_000
    sequence_id = "bag01"

    def __init__(self, stores=None):
        self.camera_ids, self.lidar_ids = [FRONT, LEFT, "camera_rear_fisheye"], ["lidar_top"]
        self.pose = _pose(yaw0=0.7, speed=5.0)
        self._cams = {FRONT: _Camera(), LEFT: _Camera(), "camera_rear_fisheye": _Camera()}
        self._cams["camera_rear_fisheye"].params = _Fisheye()

    def camera(self, cid: str):
        return self._cams[cid]

    def lidar(self, lid: str):
        return _Lidar()


def _run_export(sm, frames: str = "5", camera_source: str = "anonymised"):  # noqa: F811
    lake, gpu = LakeS3(), LakeS3()
    active_drive(lake)
    folder = NC_OUT + "sequence/"
    _sequence(gpu, folder)
    checks = {"verdict": "PASS", "drive": DRIVE, "camera_source": camera_source}
    gpu.upload(NC_OUT + "checks/checks.json", json.dumps(checks))
    rc = sm.NC.drive_catalog().RC
    rc.allocate(
        rc.Boto3Store(BUCKET, "us-east-2", client=lake),
        stage="ncore-export",
        job="ncore-export",
        region="us-east-2",
        launcher="bin/data_ncore.py",
        command="labels export",
        backend="batch",
        wait_min=60,
        max_skew_s=60,
        run_id=XID,
        params={"DATASET_S3": f"s3://gpu/{folder}"},
    )
    env = {
        "RUN_ID": XID,
        "SAMPLES_SEQUENCE": folder,
        "SAMPLES_STORES": "bag01.ncore4.zarr.itar,bag01.ncore4-lidar_top.zarr.itar",
        "SAMPLES_PARENT": f"dataset-import/{NC_RUN}",
        "AWS_REGION": "us-east-2",
        "DEST_REGION": "us-east-2",
        "NCORE_EXPORT_TARGETS": "us-east-2=gpu",
        "SAMPLES_NAME": "lab01",
        "SAMPLES_FORMAT": "labelling",
        "SAMPLES_FRAMES": frames,
        "AWS_BATCH_JOB_ID": "job-1",
        "AWS_BATCH_JOB_ATTEMPT": "1",
    }
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
        code = sm.run_job(lake, BUCKET, BUCKET, env=env, dest_s3=gpu, opener=_LabSequence)
    return code, err.getvalue(), lake, gpu, folder


def _download(gpu: LakeS3, out: str, dest: Path) -> Path:
    for k in gpu.puts():
        (dest / k[len(out) :]).parent.mkdir(parents=True, exist_ok=True)
        (dest / k[len(out) :]).write_bytes(gpu._version(k)[2])
    return dest


def test_the_labelling_package_holds_no_ids_or_absolute_times_and_batch_json_comes_last(sm, tmp_path):  # noqa: F811
    """The tool gets random IDs, times from the first frame, positions from its rig position and no fisheye.
    batch.json keeps the sequence, the absolute times and the rig poses."""
    code, err, lake, gpu, folder = _run_export(sm)
    assert code == 0, err
    out = layout.sequence_labelling_prefix(folder, "lab01")
    assert out == layout.drive_prefix("ncore", "own", DRIVE, NC_RUN) + "labelling/lab01/"
    puts = gpu.puts()
    assert puts[-2:] == [out + "package/package.json", out + "batch.json"] and all(k.startswith(out) for k in puts)
    assert {c.get("Tagging") for op, k, c in gpu.calls if op == "put"} == {"pai-pii=unredacted"}
    root = _download(gpu, out, tmp_path / "pkg")
    package, batch, _ = PK.load_package(root)
    text = (root / "package/package.json").read_text()
    for secret in (DRIVE, NC_RUN, "bag01", "gpu", str(_LabSequence.start_us + 50_000), "lidar_top", FRONT):
        assert secret not in text
    (s,) = package["samples"]
    assert [f["index"] for f in s["frames"]] == list(range(5)) and s["frames"][0]["t_ns"] == 0
    assert s["frames"][0]["ego_pose"]["translation"] == [0.0, 0.0, 0.0]
    assert sorted(package["cameras"]) == ["c0", "c1"] and batch["cameras"] == {"c0": FRONT, "c1": LEFT}
    assert [b["timestamp_us"] for b in batch["samples"][0]["frames"]][0] == _LabSequence.start_us + 50_000
    assert batch["sequence"]["sequence_id"] == "bag01" and batch["lidar_id"] == "lidar_top"
    pts = PK.read_pcd(root / "package" / s["frames"][0]["lidar"]["file"])
    assert len(pts) == 4 * s["frames"][0]["lidar"]["points"] == 4 * 37
    rj = lake.json(layout.run_prefix("ncore-export", XID, "restricted") + "run.json")
    assert rj["params"]["mode"] == "labelling" and rj["outputs"] == [{"uri": f"s3://gpu/{out}", "name": "labelling"}]


@pytest.mark.parametrize(
    "camera_source,no_cameras,code",
    [(None, False, 2), ("extracted", False, 2), ("anonymised", False, 0), (None, True, 0)],
)
def test_labels_export_sends_camera_frames_only_when_they_are_anonymised(monkeypatch, camera_source, no_cameras, code):
    """A labelling tool's people see the camera frames. --no-cameras reads no camera store."""
    s3, gpu = _Listed(), _Folder()
    active_drive(s3)
    s3.upload(layout.status_key("dataset-import", NC_RUN), json.dumps({"stage": "dataset-import", "run_id": NC_RUN}))
    folder = NC_OUT + "sequence/"
    _sequence(gpu, folder)
    checks = {"verdict": "PASS", "drive": DRIVE, **({"camera_source": camera_source} if camera_source else {})}
    gpu.upload(NC_OUT + "checks/checks.json", json.dumps(checks))
    env = {
        "CMD": "samples",
        "SEQUENCE_S3": f"s3://gpu/{folder}",
        "FORMAT": "labelling",
        "NAME": "lab01",
        "REGION": "us-east-2",
        "SRC_REGION": "us-east-1",
        "ALLOW_UNREDACTED": "1",
        **({"NO_CAMERAS": "1"} if no_cameras else {}),
    }
    got, allocated, submitted, text = _data_ncore(monkeypatch, s3, env, gpu=gpu)
    assert got == code, text
    if code:
        assert allocated == submitted == [] and "add --no-cameras" in text
        return
    sent = {e["name"]: e["value"] for e in submitted[0]["containerOverrides"]["environment"]}
    assert (sent["SAMPLES_FORMAT"], sent["SAMPLES_FRAMES"], sent["SAMPLES_CAMERAS"]) == (
        "labelling",
        str(PK.FRAMES_DEFAULT),
        "0" if no_cameras else "1",
    )
    stores = sent["SAMPLES_STORES"].split(",")
    assert "bag01.ncore4-lidar_top.zarr.itar" in stores and (FRONT in sent["SAMPLES_STORES"]) != no_cameras
    assert allocated[0][0] == "ncore-export" and "labels download --sequence-s3" in text
    assert "runs watch --lake ncore-export/" in text  # the export's run folder is in the restricted bucket


def test_the_labelling_job_refuses_camera_frames_that_are_not_anonymised(sm):  # noqa: F811
    """The job checks the camera rule again after its start."""
    code, err, _, gpu, _ = _run_export(sm, camera_source="extracted")
    assert code == 1 and "cameras:not_anonymised" in err and gpu.puts() == []


def _exchange(package: dict, batch: dict, status: str = "reviewed", cls: str = "automobile") -> dict:
    """One track at OBJECT_RIG (yaw 0.3 in the rig) in every frame, written in the package's world frame."""
    s, rows = package["samples"][0], []
    for f in batch["samples"][0]["frames"]:
        T = f["T_world_rig"]
        c = [sum(T[i][j] * OBJECT_RIG[j] for j in range(3)) + T[i][3] - batch["origin_world"][i] for i in range(3)]
        yaw = 0.3 + math.atan2(T[1][0], T[0][0])
        rows.append(
            {
                "index": f["index"],
                "boxes": [{"track": "7", "class": cls, "center": c, "size": [2.0, 1.0, 1.0], "yaw": yaw}],
            }
        )
    return {
        "schema": PK.EXCHANGE_SCHEMA,
        "package": package["package"],
        "tool": {"name": "made-up", "release": "v1"},
        "samples": [{"sample": s["sample"], "status": status, "frames": rows}],
    }


@pytest.fixture
def exported(sm, tmp_path):  # noqa: F811
    code, err, _, gpu, folder = _run_export(sm)
    assert code == 0, err
    root = _download(gpu, layout.sequence_labelling_prefix(folder, "lab01"), tmp_path / "pkg")
    package, batch, _ = PK.load_package(root)
    return root, package, batch


def test_the_import_puts_each_box_into_the_rig_frame_of_its_lidar_frame(exported):
    """A box under MIN_POINTS points is left out; an unknown class stops the import."""
    root, package, batch = exported
    li = load_module("labels_import", ROOT / "bin/labels_import.py")
    ex = _exchange(package, batch)
    assert PK.exchange_errors(ex, package) == []
    got = li.labels(package, batch, ex, root, "reviewed", 5)
    assert (got["kept"], got["dropped"], len(got["frames"])) == (3, 2, 5)  # the object is in frames 0-2 only
    for o in got["observations"]:
        assert o["bbox3"]["centroid"] == pytest.approx(list(OBJECT_RIG), abs=1e-4)
        assert o["bbox3"]["rot"] == pytest.approx([0.0, 0.0, 0.3], abs=1e-6) and o["source"] == "GT_ANNOTATION"
    assert li.labels(package, batch, ex, root, "reviewed", 0)["kept"] == 5
    labelled = _exchange(package, batch, status="labelled")
    assert li.labels(package, batch, labelled, root, "reviewed", 5)["frames"] == []
    assert len(li.labels(package, batch, labelled, root, "labelled", 5)["frames"]) == 5
    with pytest.raises(li.Refused, match="not the package's"):
        li.labels(package, batch, _exchange(package, batch, cls="object"), root, "reviewed", 5)
    assert li.labels(package, batch, _exchange(package, batch, cls="animal"), root, "reviewed", 5)["by_class"] == {
        "animal": 3
    }
    # a box size from outside is bounded: the point count reads the cells that the box covers
    ex["samples"][0]["frames"][0]["boxes"][0]["size"] = [1e9, 1.0, 1.0]
    assert "a size of 0 to 50 m" in " ".join(PK.exchange_errors(ex, package))


class _Aws:
    """subprocess.run of labels_import.py over one in-memory bucket."""

    def __init__(self, objects: dict):
        self.objects, self.calls = objects, []

    def __call__(self, cmd, env=None, capture_output=False, text=False, check=False, stdout=None):
        from types import SimpleNamespace

        ok = lambda out="": SimpleNamespace(returncode=0, stdout=out, stderr="")  # noqa: E731
        if cmd[0] == "bash":
            return ok("gpu\n")
        args, self.calls = cmd[1:], self.calls + [cmd[1:]]
        opt = lambda name: args[args.index(name) + 1]  # noqa: E731
        if args[:2] == ["s3api", "get-object"]:
            body = self.objects.get(opt("--key"))
            if body is None:
                return SimpleNamespace(returncode=255, stdout="", stderr="An error occurred (NoSuchKey)")
            Path(args[-1]).write_bytes(body)
            return ok()
        if args[:2] == ["s3api", "list-objects-v2"]:
            p = opt("--prefix")
            keys = [k for k in self.objects if k.startswith(p) and "/" not in k[len(p) :]]
            return ok(json.dumps({"Contents": [{"Key": k, "Size": len(self.objects[k])} for k in keys]}))
        if args[:2] == ["s3", "cp"]:
            self.objects[args[-1][len("s3://gpu/") :]] = self.objects[args[-2][len("s3://gpu/") :]]
            return ok()
        if args[:2] == ["s3api", "put-object"]:
            assert opt("--tagging") == "pai-pii=unredacted" and opt("--checksum-algorithm") == "SHA256"
            self.objects[opt("--key")] = Path(opt("--body")).read_bytes()
            return ok()
        raise AssertionError(cmd)


def test_labels_import_copies_the_sequence_into_datasets_and_writes_labels_json_last(exported, tmp_path, monkeypatch):
    """The meta .json goes last of the copy, labels.json last of all. A set that is there keeps its other sequences."""
    root, package, batch = exported
    li = load_module("labels_import", ROOT / "bin/labels_import.py")
    seq = NC_OUT + "sequence/"
    objects = {
        seq + n: n.encode() for n in ("bag01.json", "bag01.ncore4.zarr.itar", "bag01.ncore4-lidar_top.zarr.itar")
    }
    other = {  # an eval sequence of an earlier import
        "sequence_id": "other",
        "split": "eval",
        "source": {"type": "s3", "uri": "s3://gpu/datasets/x/"},
        "lidar_id": "lidar_top",
        "reference_frame_id": "rig",
        "frames_reviewed": [1],
        "cuboids": "other/cuboids.json",
        "sha256": "0" * 64,
    }
    objects["datasets/labels/own/labels.json"] = json.dumps({"schema": li.RL.SCHEMA, "sequences": [other]}).encode()
    aws = _Aws(objects)
    monkeypatch.setattr(li.subprocess, "run", aws)
    # the made-up contract's bucket is gpu, as in the job test
    ex = tmp_path / "exchange.json"
    ex.write_text(json.dumps(_exchange(package, batch)))
    env = {"EXCHANGE": str(ex), "PACKAGE": str(root), "SET": "own", "SPLIT": "train", "REGION": "us-east-2"}
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
        assert li.main({**env, "DRY_RUN": "1"}) == 0, err.getvalue()
    assert not any(c[:2] in (["s3", "cp"], ["s3api", "put-object"]) for c in aws.calls), "the plan writes nothing"
    assert "left out 2 boxes" in out.getvalue() and "launch autolabel-train --labels-s3" in out.getvalue()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
        assert li.main(env) == 0, err.getvalue()
    writes = [
        c[-1][len("s3://gpu/") :] if c[0] == "s3" else c[c.index("--key") + 1]
        for c in aws.calls
        if c[0] == "s3" or "put-object" in c
    ]
    copy = f"datasets/ncore/bag01/{NC_RUN}/"
    assert writes[:3] == [
        copy + "bag01.ncore4-lidar_top.zarr.itar",
        copy + "bag01.ncore4.zarr.itar",
        copy + "bag01.json",
    ]
    assert writes[3:] == ["datasets/labels/own/bag01/cuboids.json", "datasets/labels/own/labels.json"]
    doc = json.loads(objects["datasets/labels/own/labels.json"])
    assert [s["sequence_id"] for s in doc["sequences"]] == ["other", "bag01"]
    (mine,) = [s for s in doc["sequences"] if s["sequence_id"] == "bag01"]
    assert mine["source"] == {"type": "s3", "uri": f"s3://gpu/{copy}"} and mine["lidar_id"] == "lidar_top"
    assert len(mine["frames_reviewed"]) == 5 and f"drive_id={DRIVE}/" in mine["review"]["sequence_s3"]
    assert li.RL.observation_errors(json.loads(objects["datasets/labels/own/bag01/cuboids.json"]), mine) == []


class _Reader:
    """The reads of labelling.download: the artifacts bucket of a LakeS3."""

    def __init__(self, s3: LakeS3, bucket: str = "gpu"):
        self._s3, self._bucket = s3, bucket
        self.aws = type("A", (), {"region": "us-east-2", "client": lambda _a, service, where: s3})()

    def bucket_or_404(self, where):
        return self._bucket

    def check_key(self, where, key):
        assert key.startswith("ncore/")


def test_labels_download_needs_batch_json_and_each_files_sha256(sm, tmp_path):  # noqa: F811
    code, err, _, gpu, folder = _run_export(sm)
    assert code == 0, err
    uri = f"s3://gpu/{folder}"
    got = labelling.download(_Reader(gpu), uri, "lab01", tmp_path / "a")
    assert (
        got["frames"] == 5 and (tmp_path / "a/batch.json").is_file() and (tmp_path / "a/package/package.json").is_file()
    )
    PK.load_package(tmp_path / "a")
    assert (tmp_path / "a/batch.json").stat().st_mode & 0o777 == 0o600
    with pytest.raises(Forbidden, match="never overwrites"):
        labelling.download(_Reader(gpu), uri, "lab01", tmp_path / "a")
    with pytest.raises(Forbidden, match="PhysicalAI-AV data stays in the account"):
        labelling.download(_Reader(gpu), uri.replace("source=own", "source=physicalai-av"), "lab01", tmp_path / "e")
    assert not (tmp_path / "e").exists()
    with pytest.raises(BadKey, match="not a folder of the artifacts bucket"):
        labelling.download(_Reader(gpu, "other"), uri, "lab01", tmp_path / "b")
    out = layout.sequence_labelling_prefix(folder, "lab01")
    pcd = next(k for k in gpu.puts() if k.endswith(".pcd"))
    gpu.upload(pcd, b"changed")
    with pytest.raises(Forbidden, match="not the sha256"):
        labelling.download(_Reader(gpu), uri, "lab01", tmp_path / "c")
    gpu.versions.pop(out + "batch.json")
    with pytest.raises(NotFound, match="has not ended"):
        labelling.download(_Reader(gpu), uri, "lab01", tmp_path / "d")


@pytest.fixture
def sg():
    return load_module("segmentsai", ROOT / "scripts/partner/segmentsai.py")


class _Client:
    def __init__(self, task: str):
        self.task, self.assets, self.samples, self.labels = task, [], [], []
        self.categories = {c: n for n, c in enumerate(PK.CLASSES, 11)}

    def dataset(self, dataset):
        return self.task, self.categories

    def upload_asset(self, name, data):
        self.assets.append(name)
        return f"https://assets.example/{len(self.assets)}"

    def add_sample(self, dataset, name, attributes):
        self.samples.append((dataset, name, attributes))
        return {"uuid": "u-1"}

    def add_label(self, uuid, attributes):
        self.labels.append((uuid, attributes))


@pytest.mark.parametrize("task", ["multisensor-sequence", "pointcloud-cuboid-sequence"])
def test_the_segments_adapter_uploads_package_only_and_maps_the_calibration(sg, exported, task, capsys):
    """The plan calls nothing. --yes sends one sample named by the package's random sample ID."""
    root, package, _ = exported
    client = _Client(task)
    assert sg.main(["upload", str(root), "--dataset", "me/set"], client=client) == 0
    assert client.assets == client.samples == []
    # the dataset's categories must carry these names
    (line,) = [s for s in capsys.readouterr().out.splitlines() if s.startswith("classes")]
    assert set(PK.CLASSES) <= set(line.replace(",", " ").replace(":", " ").split())
    assert sg.main(["upload", str(root), "--dataset", "me/set", "--yes"], client=client) == 0
    assert len(client.assets) == len(package["files"]) and "batch.json" not in client.assets
    ((dataset, name, attrs),) = client.samples
    assert (dataset, name) == ("me/set", package["samples"][0]["sample"])
    frames = attrs["frames"] if task == "pointcloud-cuboid-sequence" else attrs["sensors"][0]["attributes"]["frames"]
    if task == "multisensor-sequence":
        assert [s["name"] for s in attrs["sensors"]] == ["Lidar", "Camera c0", "Camera c1"]
    img = frames[0]["images"][0]
    assert img["camera_convention"] == "OpenCV" and img["distortion"]["model"] == "brown-conrady"
    assert img["intrinsics"]["intrinsic_matrix"][0][2] == package["cameras"]["c0"]["cx"]
    assert frames[0]["ego_pose"]["position"] == {"x": 0.0, "y": 0.0, "z": 0.0} and len(frames) == 5


@pytest.mark.parametrize("task", ["multisensor-sequence", "pointcloud-cuboid-sequence"])
def test_the_segments_adapter_sends_auto_labels_as_pre_labels(sg, exported, task, tmp_path, capsys):
    """Boxes go in the package's world frame, so a release gives back the rig-frame boxes."""
    root, package, batch = exported
    times = [f["timestamp_us"] for f in batch["samples"][0]["frames"]]

    def row(t, cls="automobile"):
        box = {"centroid": list(OBJECT_RIG), "dim": [2.0, 1.0, 1.0], "rot": [0.0, 0.0, 0.3]}
        return {"track_id": "al-7", "class_id": cls, "timestamp_us": t, "reference_frame_id": "rig", "bbox3": box}

    path = tmp_path / "cuboids.json"
    path.write_text(json.dumps({"cuboid_track_observations": [row(t) for t in times] + [row(times[0] + 1)]}))
    argv = ["upload", str(root), "--dataset", "me/set", "--labels", str(path)]
    client = _Client(task)
    client.categories["object"] = 1  # a category of the tool's default: the upload warns
    assert sg.main(argv, client=client) == 0 and client.labels == client.assets == []
    assert f"{len(times)} boxes of 1 tracks as pre-labels ({len(times) + 1} in the file" in capsys.readouterr().out
    assert sg.main([*argv, "--yes"], client=client) == 0
    assert "WARNING: labels import refuses a box of the dataset's categories object:" in capsys.readouterr().out
    ((uuid, attrs),) = client.labels
    assert uuid == "u-1"
    cats = [{"id": n, "name": c} for c, n in client.categories.items()]
    label = {"label_status": "REVIEWED", "attributes": attrs}
    release = {
        "name": "v1",
        "dataset": {
            "task_attributes": {"categories": cats},
            "samples": [{"name": package["samples"][0]["sample"], "labels": {"ground-truth": label}}],
        },
    }
    frames = sg.convert(release, package)["samples"][0]["frames"]
    for f, b in zip(frames, batch["samples"][0]["frames"]):
        (box,) = f["boxes"]
        center, yaw = PK.world_to_rig(box, b["T_world_rig"], batch["origin_world"])
        assert center == pytest.approx(OBJECT_RIG, abs=1e-6) and yaw == pytest.approx(0.3)
        assert box["class"] == "automobile"

    fresh = _Client(task)
    del fresh.categories["automobile"]
    assert sg.main([*argv, "--yes"], client=fresh) == 2 and fresh.assets == fresh.samples == []
    assert "no category automobile" in capsys.readouterr().err
    path.write_text(json.dumps({"cuboid_track_observations": [row(times[0] + 1)]}))
    assert sg.main(argv) == 2 and "another sequence" in capsys.readouterr().err


def test_the_segments_adapter_converts_a_release_to_the_exchange_format(sg, exported, tmp_path, capsys):
    """Another sample is ignored, VERIFIED means reviewed, and a cuboid that is not level stops it."""
    root, package, batch = exported
    sid = package["samples"][0]["sample"]
    cuboid = {
        "type": "cuboid",
        "track_id": 3,
        "category_id": 1,
        "position": {"x": 1.0, "y": 2.0, "z": 0.5},
        "dimensions": {"x": 4.0, "y": 2.0, "z": 1.5},
        "yaw": 0.25,
        "rotation": {"qx": 0.0, "qy": 0.0, "qz": math.sin(0.125), "qw": math.cos(0.125)},
        "is_keyframe": True,
    }
    frames = [{"annotations": [cuboid] if k == 0 else []} for k in range(5)]
    release = {
        "name": "v0.1",
        "dataset": {
            "task_attributes": {"categories": [{"id": 1, "name": "automobile"}]},
            "samples": [
                {"name": "someone-else", "labels": {}},
                {
                    "name": sid,
                    "labels": {
                        "ground-truth": {
                            "label_status": "VERIFIED",
                            "attributes": {"sensors": [{"name": "Lidar", "attributes": {"frames": frames}}]},
                        }
                    },
                },
            ],
        },
    }
    path = tmp_path / "release.json"
    path.write_text(json.dumps(release))
    assert sg.main(["convert", str(path), str(root)]) == 0
    doc = json.loads((tmp_path / "exchange.json").read_text())
    assert PK.exchange_errors(doc, package) == [] and doc["tool"] == {"name": "segments.ai", "release": "v0.1"}
    (s,) = doc["samples"]
    assert s["status"] == "reviewed" and s["frames"][0]["boxes"] == [
        {
            "track": "3",
            "class": "automobile",
            "center": [1.0, 2.0, 0.5],
            "size": [4.0, 2.0, 1.5],
            "yaw": 0.25,
            "keyframe": True,
        }
    ]
    cats, argv = release["dataset"]["task_attributes"]["categories"], ["convert", str(path), str(root), "--out"]
    cats[0]["name"] = "object"  # not a class of the package: the refusal names the box
    path.write_text(json.dumps(release))
    capsys.readouterr()
    assert sg.main([*argv, str(tmp_path / "x.json")]) == 2 and not (tmp_path / "x.json").exists()
    assert "track 3 is 'object' from frame_000000" in capsys.readouterr().err
    cats[0]["name"] = "automobile"
    cuboid["rotation"] = {"qx": math.sin(0.1), "qy": 0.0, "qz": 0.0, "qw": math.cos(0.1)}  # 0.2 rad of roll
    path.write_text(json.dumps(release))
    assert sg.main([*argv, str(tmp_path / "x.json")]) == 2


def test_the_segments_adapter_refuses_a_camera_model_that_it_cannot_map(sg):
    assert sg.distortion([0.1, 0.01, 0.0, 0.0, 0.001])["coefficients"]["k3"] == 0.001
    with pytest.raises(sg.Refused, match="rational"):
        sg.distortion([0.1, 0.01, 0.0, 0.0, 0.001, 0.2, 0.0, 0.0])


def test_the_segments_adapter_sends_its_key_to_the_api_host_only(sg):
    """A redirect of an API call is an error: urllib would send the Authorization header on to the redirect's host."""
    import email
    import urllib.error
    import urllib.request
    import urllib.response

    seen = []

    class _Redirect(urllib.request.BaseHandler):
        handler_order = 50  # before the proxy and https handlers: no network

        def https_open(self, req):
            seen.append((req.host, req.get_header("Authorization")))
            r = urllib.response.addinfourl(
                io.BytesIO(b""),
                email.message_from_string("Location: https://elsewhere.example/\n\n"),
                req.full_url,
                302,
            )
            r.msg = "Found"
            return r

    opener = sg._https_opener()
    opener.add_handler(_Redirect())
    key = "k" * 20
    with pytest.raises(urllib.error.HTTPError, match="302"):
        sg.Client(key, open=opener.open).dataset("me/set")
    assert seen == [("api.segments.ai", f"APIKey {key}")]


def test_the_segments_adapter_sends_an_asset_again_but_never_a_sample(sg):
    """A new try of a sample's add after a lost answer would add the sample twice."""
    import urllib.error

    calls, fails = [], {"assets": 1, "form": 1, "samples": 1}

    def _open(req, timeout):
        what = "form" if req.host == "upload.example" else req.full_url.rstrip("/").rsplit("/", 1)[-1]
        calls.append(what)
        if fails.get(what):
            fails[what] -= 1
            if what == "form":
                raise urllib.error.HTTPError(req.full_url, 503, "Slow Down", None, None)
            raise urllib.error.URLError(ConnectionResetError(54, "Connection reset by peer"))
        form = {"url": "https://upload.example/", "fields": {"key": "a.pcd"}}
        return io.BytesIO(json.dumps({"url": "https://assets.example/a", "presignedPostFields": form}).encode())

    waits = []
    client = sg.Client("k" * 20, open=_open, sleep=waits.append)
    assert client.upload_asset("a.pcd", b"x") == "https://assets.example/a"
    assert calls == ["assets", "assets", "form", "form"] and waits == [sg.RETRY_WAITS_S[0]] * 2
    with pytest.raises(urllib.error.URLError):
        client.add_sample("me/set", "s", {})
    assert calls.count("samples") == 1 and len(waits) == 2


def test_the_layout_keeps_labelling_folders_out_of_sequence_folders():
    assert layout.sequence_folder("datasets/own/labelling/lab01/") is None
    assert (
        layout.sequence_labelling_prefix("datasets/own/bag01/", "lab01") == "ncore/datasets/own/bag01/labelling/lab01/"
    )
    with pytest.raises(ValueError):
        layout.sequence_labelling_prefix("datasets/own/bag01/", "bad name")


def test_each_class_of_a_package_is_named_by_training_and_by_nurec():
    """Named classes: a new class never changes a model silently, and NuRec models a labelled track that moves."""
    gtc = load_module("ncore_gt_converter", ROOT / "scripts/autolabel/ncore_gt_converter.py")
    nt = load_module("nurec_tracks", ROOT / "scripts/nurec_tracks.py")
    assert set(PK.CLASSES) <= set(gtc.NCORE_TO_NUSCENES) and gtc.NCORE_TO_NUSCENES["animal"] is None
    assert set(PK.CLASSES) <= nt.load_classes()["known"]

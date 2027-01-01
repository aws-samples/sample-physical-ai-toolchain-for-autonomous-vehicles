"""The nuScenes adapter of pai data import: the pinned v1.0-mini.tgz read once, scenes into clips/ with the map kept
byte for byte, and --ncore through NCore's own converter (D2, D3, D11)."""

import hashlib
import io
import json
import sys
import tarfile
import types
from pathlib import Path

import pytest
import yaml

from helpers import ROOT, SETTINGS_ENV, load_module
from test_dataset_import import ARTS, GPU, LAKE, IM, J, L, Launcher, O, RC, A, S3Error, _run, _run_json, _setup, dc
from test_dataset_import import fake_check_videos

import adapter_nuscenes as N  # test_dataset_import puts containers/dataset_import on sys.path
import adapter_nuscenes_ncore as NN
import dataset_nutables as NT

SCENE = "scene-0061"
DID = A.drive_id("nuscenes", SCENE)
# bev_video of checks.json, as ncore_convert.bev_video writes it
VIDEOS = {
    "camera": "camera_front",
    "lidar": "lidar_top",
    "camera_video": "checks/camera_camera_front.mp4",
    "lidar_video": "checks/lidar_bev_lidar_top.mp4",
    "frames": 2,
}
T0_US = 1_532_402_927_000_000  # the made-up scene's first camera frame
LOGFILE = "n015-2018-07-24-11-22-45+0800"
SIZE = (16, 12)


def _tok(*parts) -> str:
    return hashlib.md5("/".join(map(str, parts)).encode(), usedforsecurity=False).hexdigest()


MAP_TOKEN = _tok("map")


def _jpeg(n: int, mode: str = "RGB") -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new(mode, SIZE, (n * 7 % 256, 0, 0) if mode == "RGB" else n).save(buf, format="JPEG")
    return buf.getvalue()


def _png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("L", (8, 8), 255).save(buf, format="PNG")
    return buf.getvalue()


def _mini(frames: int = 40, grey=None, drop=None, maps: bool = True) -> dict:
    """A made-up v1.0-mini.tgz: one 4 s scene at 5 m/s. grey: a CAM_FRONT frame that is no RGB JPEG. drop: a CAM_FRONT
    frame with no file."""
    scene, log = _tok("scene"), _tok("log")
    samples = [{"token": _tok("sample", k), "timestamp": T0_US + k * 500_000, "scene_token": scene} for k in range(8)]
    for a, b in zip(samples, samples[1:]):
        a["next"], b["prev"] = b["token"], a["token"]
    channels = {
        "CAM_FRONT": ("camera", 100_000, frames, 0),
        "CAM_BACK": ("camera", 100_000, frames, 5_000),
        "LIDAR_TOP": ("lidar", 50_000, frames * 2, 0),
        "RADAR_FRONT": ("radar", 77_000, frames // 2, 0),
    }
    sensors = [{"token": _tok("sensor", c), "channel": c, "modality": m} for c, (m, *_) in channels.items()]
    calibs = [
        {
            "token": _tok("calib", c),
            "sensor_token": _tok("sensor", c),
            "translation": [1.0, 0.0, 1.5],
            "rotation": [0.5, -0.5, 0.5, -0.5],
            "camera_intrinsic": [[10.0, 0, 8.0], [0, 10.0, 6.0], [0, 0, 1]] if m == "camera" else [],
        }
        for c, (m, *_) in channels.items()
    ]
    data, poses, files = [], [], {}
    for c, (m, step, n, offset) in channels.items():
        ext = {"camera": "jpg", "lidar": "pcd.bin", "radar": "pcd"}[m]
        for i in range(n):
            t = T0_US + offset + i * step
            key = m == "camera" and i % 5 == 0
            name = f"{'samples' if key else 'sweeps'}/{c}/{LOGFILE}__{c}__{t}.{ext}"
            token = _tok("sd", c, i)
            data.append(
                {
                    "token": token,
                    "sample_token": samples[min(i * step // 500_000, len(samples) - 1)]["token"],
                    "ego_pose_token": token,
                    "calibrated_sensor_token": _tok("calib", c),
                    "timestamp": t,
                    "fileformat": ext.split(".")[0],
                    "is_key_frame": key,
                    "height": SIZE[1] if m == "camera" else 0,
                    "width": SIZE[0] if m == "camera" else 0,
                    "filename": name,
                    "prev": "",
                    "next": "",
                }
            )
            poses.append(
                {
                    "token": token,
                    "timestamp": t,
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                    "translation": [5 * (t - T0_US) / 1e6, 0.0, 0.0],
                }
            )
            if not (c == "CAM_FRONT" and i == drop):
                files[name] = (
                    _jpeg(i, "L" if (c == "CAM_FRONT" and i == grey) else "RGB") if m == "camera" else b"x" * 40
                )
    instances = [{"token": _tok("inst", k), "category_token": _tok("cat"), "nbr_annotations": 4} for k in range(2)]
    annotations = [
        {
            "token": _tok("ann", k, s),
            "sample_token": samples[s]["token"],
            "instance_token": instances[k]["token"],
            "translation": [10.0, 2.0 * k, 0.5],
            "size": [1.8, 4.5, 1.5],
            "rotation": [1.0, 0.0, 0.0, 0.0],
        }
        for k in range(2)
        for s in range(4)
    ]
    tables = {
        "scene": [
            {
                "token": scene,
                "name": SCENE,
                "log_token": log,
                "nbr_samples": len(samples),
                "first_sample_token": samples[0]["token"],
                "last_sample_token": samples[-1]["token"],
                "description": "made up",
            }
        ],
        "sample": samples,
        "sample_data": data,
        "ego_pose": poses,
        "calibrated_sensor": calibs,
        "sensor": sensors,
        "log": [{"token": log, "logfile": LOGFILE, "vehicle": "n015", "date_captured": "2018-07-24", "location": "x"}],
        "map": [
            {
                "token": MAP_TOKEN,
                "category": "semantic_prior",
                "filename": f"maps/{MAP_TOKEN}.png",
                "log_tokens": [log] if maps else [],
            }
        ],
        "sample_annotation": annotations,
        "instance": instances,
        "category": [{"token": _tok("cat"), "name": "vehicle.car", "description": "made up"}],
        "attribute": [],
        "visibility": [],
    }
    return {
        "LICENSE": b"the made-up terms",
        f"maps/{MAP_TOKEN}.png": _png(),
        **files,
        **{f"{N.VERSION}/{k}.json": json.dumps(v).encode() for k, v in tables.items()},
    }


def _tgz(members: dict) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(f"./{name}" if name.startswith("maps") else name)  # both forms of a name
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


class Upstream:
    """s3://motional-nuscenes in memory. serve: bytes other than those of the ETag."""

    def __init__(self, archive: bytes):
        self.archive, self.serve, self.calls = archive, None, []

    def get_object(self, Bucket, Key, IfMatch=None, **kw):
        assert (Bucket, Key) == (N.BUCKET, N.KEY) and not kw
        self.calls.append(IfMatch)
        if IfMatch != f'"{_md5(self.archive)}"':
            raise S3Error("PreconditionFailed")
        return {"Body": io.BytesIO(self.serve or self.archive)}


@pytest.fixture(autouse=True)
def _no_check_videos(monkeypatch):
    """No NCore here: the check videos are a fake that writes none."""
    fake_check_videos(monkeypatch)


@pytest.fixture
def nuscenes(monkeypatch):
    monkeypatch.setattr(N, "SIZE", SIZE)
    return N.ADAPTER


def _records() -> tuple:
    doc = yaml.safe_load((ROOT / "containers/dataset_import/nuscenes.records.example.yaml").read_text())
    return {**doc["sources"][0], "allowed_regions": ["us-east-2", GPU]}, doc["licences"][0]


def _job(tmp_path, monkeypatch, adapter, up: Upstream, etag: str = "", cameras=("camera_front",), ncore=False):
    """One import of SCENE, pinned by default to the archive's own size and ETag. Returns (rc, s3, params, run ID)."""
    monkeypatch.setattr(adapter, "upstream_client", lambda: up)
    source, licence = _records()
    pins = {N.SIZE_PIN: len(up.archive), N.ETAG_PIN: etag or _md5(up.archive)}
    s3, env, run_id, path = _setup(tmp_path, licence, {}, source, SCENE, pins, cameras=cameras, ncore=ncore)
    if ncore:
        env = {**env, "IMPORT_NCORE_SET": adapter.ncore_pip}
    rc = _run(s3, env, path, adapter)
    return rc, s3, _run_json(s3, run_id)["params"], run_id


def test_nuscenes_imports_a_pinned_scene_into_clips_with_its_map_and_the_archive_read_once(
    tmp_path, monkeypatch, nuscenes
):
    """The stream keeps only the tables, the maps and the plan's camera. run.json records the archive's sha256."""
    members = _mini()
    up = Upstream(_tgz(members))
    kept = []
    extract = O.extract
    monkeypatch.setattr(O, "extract", lambda tar, dest, want=None: kept.extend(extract(tar, dest, want)) or kept)
    rc, s3, params, run_id = _job(tmp_path, monkeypatch, nuscenes, up)
    assert rc == 0, params
    assert up.calls == [f'"{_md5(up.archive)}"']
    channels = {k.split("/")[1] for k in kept if k.startswith(("samples/", "sweeps/"))}
    assert channels == {"CAM_FRONT"} and f"{N.VERSION}/sample_data.json" in kept and "LICENSE" not in kept
    clips = L.clips_prefix("nuscenes", DID, 4)
    mp4 = [k for k in s3.keys(LAKE, clips) if k.endswith("camera_front.mp4")]
    assert len(mp4) == 1 and s3.objects[(LAKE, mp4[0])][0].count(b".jpg") == 40
    native = L.map_native_key("nuscenes", DID, run_id, f"{MAP_TOKEN}.png")
    assert s3.objects[(ARTS, native)][0] == members[f"maps/{MAP_TOKEN}.png"]
    drive = s3.json(LAKE, L.drive_key(DID))
    _, licence = _records()
    assert (drive["pii"], drive["date"], drive["licence"]["attribution"]) == (
        "redacted",
        "2018-07-24",
        licence["attribution"],
    )
    m = drive["measured"]
    assert m["ego_pose"]["rate_hz"] == 20.0 and m["distance_m"] == pytest.approx(20.0, abs=0.3)
    assert m["actors"] == {"cuboids": True, "tracks": 2, "median_track_s": 1.5}
    assert m["map"] == {"native_files": 1, "xodr": False}
    assert [r["uri"] for r in params["read"]] == [N.UPSTREAM]
    assert params["read"][0]["sha256"] == hashlib.sha256(up.archive).hexdigest()
    assert params["revision"] == {"size": str(len(up.archive)), "etag": _md5(up.archive)}
    sidecar = s3.json(LAKE, mp4[0][: -len(".mp4")] + ".json")
    assert sidecar["origin"]["scene"] == SCENE and sidecar["origin"]["version"] == N.VERSION
    assert "location" not in json.dumps(sidecar["origin"]) and LOGFILE not in json.dumps(sidecar)


@pytest.mark.parametrize("case", ["other bytes", "changed upstream", "grey frame", "missing file", "no map"])
def test_nuscenes_writes_nothing_of_an_archive_or_a_scene_that_is_not_the_pinned_one(
    tmp_path, monkeypatch, nuscenes, case
):
    """The archive's refusals refuse the shard, the others refuse the scene."""
    members = _mini(grey=3 if case == "grey frame" else None, drop=7 if case == "missing file" else None)
    if case == "no map":
        members = _mini(maps=False)
    up = Upstream(_tgz(members))
    if case == "other bytes":
        up.serve = up.archive[:-1] + bytes([up.archive[-1] ^ 1])  # the same size, other bytes
    rc, s3, params, _ = _job(tmp_path, monkeypatch, nuscenes, up, "0" * 32 if case == "changed upstream" else "")
    assert rc == 1 and not s3.keys(LAKE, "catalog/drives/") and not s3.keys(LAKE, "clips/")
    assert not s3.keys(ARTS, "maps/")
    why = {
        "other bytes": "the bytes read are not the pinned ones (size or ETag)",
        "changed upstream": "not the pinned archive (PreconditionFailed)",
        "grey frame": "frame 3 of camera_front: not an RGB JPEG",
        "missing file": "not in the archive",
        "no map": "the source holds a native map",
    }[case]
    assert why in (" ".join(params["reasons"]) + json.dumps(params["failed"])), params


def test_the_plan_of_nuscenes_takes_the_mini_scenes_from_the_pins_and_streams_the_archive_once(monkeypatch, capsys):
    """One shard streams the whole archive, so its pinned size is the plan's bytes. A scene outside mini is refused."""
    s3, (source, licence) = Launcher(), _records()
    lake = RC.Boto3Store(LAKE, "us-east-2", client=s3)
    for kind, rec in (("sources", source), ("licences", licence)):
        dc.create(lake, kind, dc.canonical(rec))
    values = {
        ("datalake", "bucket"): LAKE,
        ("datalake", "restricted-bucket"): "restricted",
        ("artifacts", "bucket"): ARTS,
        ("ingest", "dataset-import-job-queue"): "queue",
        ("ingest", "dataset-import-job-definition"): "jobdef",
    }
    monkeypatch.setattr(IM, "contract", lambda c, k, r, verb="get": values.get((c, k), ""))
    pins = {N.SIZE_PIN: "123456789", N.ETAG_PIN: "a" * 32 + "-15"}  # made-up values of the pins' form
    monkeypatch.setattr(IM, "pin_value", lambda name: pins.get(name))
    env = {**SETTINGS_ENV, "SOURCE": "nuscenes", "REGION": GPU, "SRC_REGION": "us-east-2", "DRY_RUN": "1"}
    store = IM.DC.Store(LAKE, "us-east-2", client=s3)
    run = lambda **e: IM.main({**env, **e}, lambda service, region: s3, store)  # noqa: E731
    assert run(SCENES=SCENE) == 0
    out = capsys.readouterr().out
    assert f"origin: fetched {N.UPSTREAM} (pinned: {N.SIZE_PIN}=123456789" in out
    assert "scenes: 1 (--scenes) in 1 shards" in out and f"target: s3://{LAKE}/clips/source=nuscenes/" in out
    assert f"maps: s3://{ARTS}/maps/source=nuscenes/" in out and "attribution: nuScenes, Motional AD Inc." in out
    assert (
        "read: each shard streams the whole v1.0-mini.tgz once" in out
        and "bytes: the children read about 123456789" in out
    )
    assert run(LIMIT="10") == 0 and "scenes: 10 (--limit 10) in 1 shards" in capsys.readouterr().out
    assert run(SCENES=SCENE, NCORE="1", CAMERAS="all") == 0
    assert "installs the pip set ncore-nuscenes" in capsys.readouterr().out
    assert run(SCENES="scene-0001") == 2 and "are not in the origin" in capsys.readouterr().err
    monkeypatch.setattr(IM, "pin_value", lambda name: None)
    assert run(SCENES=SCENE) == 2 and N.SIZE_PIN in capsys.readouterr().err


def test_nuscenes_declares_the_documented_sensors_and_its_native_map():
    """A raster map per location makes maps() required. What the format leaves open stays unknown."""
    U = A.M.UNKNOWN
    p = A.profile_of(A.get("nuscenes"))
    d = p["declared"]
    assert p["derives"] == {"camera_clips": True, "ncore_v4": True}
    assert [c["id"] for c in d["cameras"]] == list(N.CAMERAS) and d["camera_coverage"] == "surround"
    assert {(c["lens"], c["width"], c["height"], c["fps"], c["shutter"]) for c in d["cameras"]} == {
        ("pinhole", 1600, 900, 12, U)
    }
    assert (d["lidar"]["beams"], d["lidar"]["rate_hz"], d["lidar"]["point_times"]) == ([32], 20, U)
    assert (d["radar"]["count"], d["labels"]["cuboids_3d"], d["labels"]["boxes_2d"]) == (5, True, U)
    assert (d["map"]["native"], d["map"]["format"], d["anonymisation"]) == (
        True,
        "dataset_raster",
        "blurred_by_provider",
    )
    assert A.declares_map(N.ADAPTER) and A.writes_maps(N.ADAPTER) and not N.ADAPTER.ncore_blurred
    source, _ = _records()
    assert J.route(J.pii_class(source)) == "datalake"


def _tables(tmp_path, records: dict) -> NT.Tables:
    folder = tmp_path / "tables"
    folder.mkdir(parents=True)
    base = {n: [] for n in NT.TABLES + NT.LABEL_TABLES}
    for name, recs in {**base, **records}.items():
        (folder / f"{name}.json").write_text(json.dumps(recs))
    return NT.Tables(folder)


def test_the_ncore_frame_count_starts_at_the_first_keyframe_where_the_converter_starts():
    """NCore's converter walks a channel from the first sample, so earlier sweeps are not in the read-back."""
    frames = [{"is_key_frame": k} for k in (False, False, True, False, True)]
    assert N.from_first_keyframe(frames) == frames[2:]
    assert N.from_first_keyframe(frames[:2]) == frames[:2]


def test_the_table_reader_takes_any_channels_of_the_schema_and_refuses_what_breaks_it(tmp_path):
    S0, C0, SC, L0, SE = (_tok(x) for x in ("sample", "calib", "scene", "log", "sensor"))
    sd = lambda i, t, name: {  # noqa: E731
        "token": f"sd{i}",
        "sample_token": S0,
        "ego_pose_token": f"sd{i}",
        "calibrated_sensor_token": C0,
        "timestamp": t,
        "is_key_frame": i == 0,
        "filename": name,
        "width": 4,
        "height": 3,
    }
    records = {
        "scene": [{"token": SC, "name": "a scene", "log_token": L0}],
        "sample": [{"token": S0, "timestamp": 10, "scene_token": SC}],
        "sensor": [{"token": SE, "channel": "CAMERA_LEFT", "modality": "camera"}],
        "calibrated_sensor": [{"token": C0, "sensor_token": SE, "rotation": [1, 0, 0, 0], "translation": [0, 0, 1]}],
        "log": [{"token": L0, "location": "x"}],
        "sample_data": [sd(1, 30, "sweeps/CAMERA_LEFT/b.jpg"), sd(0, 20, "samples/CAMERA_LEFT/a.jpg")],
        "ego_pose": [],
    }
    t = _tables(tmp_path / "ok", records)
    frames = t.frames("a scene", "CAMERA_LEFT")
    assert [f["timestamp"] for f in frames] == [20, 30] and t.path(frames[0]) == "samples/CAMERA_LEFT/a.jpg"
    assert t.time_base_us("a scene", ["CAMERA_LEFT", "CAMERA_RIGHT"]) == 20 and t.map_file("a scene") is None
    assert t.calibration(frames)["translation"] == [0, 0, 1]
    with pytest.raises(ValueError, match="not a scene"):
        t.frames("another scene", "CAMERA_LEFT")
    with pytest.raises(ValueError, match="no ego pose"):
        t.pose(frames[0])
    for name in ("samples/CAMERA_LEFT/../x.jpg", "/samples/CAMERA_LEFT/a.jpg", "samples/CAMERA_RIGHT/a.jpg", "a.jpg"):
        bad = _tables(tmp_path / str(abs(hash(name))), {**records, "sample_data": [sd(0, 20, name)]})
        with pytest.raises(ValueError, match="file name"):
            bad.path(bad.frames("a scene", "CAMERA_LEFT")[0])
    twice = _tables(tmp_path / "twice", {**records, "sample_data": [sd(0, 20, "samples/CAMERA_LEFT/a.jpg")] * 2})
    with pytest.raises(ValueError, match="two frames at one time"):
        twice.frames("a scene", "CAMERA_LEFT")
    with pytest.raises(ValueError, match="sample.json record 0: no timestamp"):
        _tables(tmp_path / "type", {**records, "sample": [{"token": S0, "timestamp": "10", "scene_token": SC}]})


def _fake_convert(calls):
    """A fake of NCore's converter."""

    def convert(root, token, out, cameras):
        calls.append((root, token, cameras))
        seq = out / SCENE
        seq.mkdir(parents=True)
        for g in ("", *cameras, *NN.LIDARS):
            (seq / f"{SCENE}.ncore4{'-' + g if g else ''}.zarr.itar").write_bytes(f"store {g}".encode())
        (seq / f"{SCENE}.json").write_text(json.dumps({"sequence_id": SCENE}))
        return {"ref": "the pinned commit", **NN.SETTINGS}

    return convert


def _fake_read_back(
    lidar_model: bool = True, lidar_frames: int = 80, lidar_columns: int = 3255, box: dict | None = NN.VEHICLE_BBOX
):
    def read(meta):
        frames = {c: (40 if ch in ("CAM_FRONT", "CAM_BACK") else 0) for c, ch in N.CAMERAS.items()}
        return {
            "cameras": list(N.CAMERAS),
            "lidars": list(NN.LIDARS),
            "frames": {**frames, "lidar_top": lidar_frames},
            "lidar_models": {"lidar_top": lidar_model},
            "lidar_columns": {"lidar_top": lidar_columns},
            "finite": True,
            "cuboids": {"observations": 8, "tracks": 2},
            "vehicle_bbox": box,
        }

    return read


@pytest.mark.parametrize("case", ["pass", "no lidar model", "too many lidar columns", "a scan left out", "no ego box"])
def test_ncore_converts_the_scene_with_nvidia_s_converter_and_checks_its_lidar_model(
    tmp_path, monkeypatch, nuscenes, case
):
    """A read-back without the lidar model (NuRec's lidar recipe), with more than NUREC_LIDAR_COLUMNS_MAX columns (4 x
    the HDL-32E's) or without the ego box fails the scene. A missing scan is a warning. checks.json goes last."""
    calls, kept = [], []
    videos = fake_check_videos(monkeypatch, VIDEOS)
    monkeypatch.setattr(NN, "convert", _fake_convert(calls))
    monkeypatch.setattr(
        NN,
        "read_back",
        _fake_read_back(
            case != "no lidar model",
            79 if case == "a scan left out" else 80,
            4340 if case == "too many lidar columns" else 3255,
            None if case == "no ego box" else NN.VEHICLE_BBOX,
        ),
    )
    extract = O.extract
    monkeypatch.setattr(O, "extract", lambda tar, dest, want=None: kept.extend(extract(tar, dest, want)) or kept)
    up = Upstream(_tgz(_mini()))
    rc, s3, params, run_id = _job(tmp_path, monkeypatch, nuscenes, up, ncore=True)
    assert {k.split("/")[1] for k in kept if k.startswith(("samples/", "sweeps/"))} == {
        "CAM_FRONT",
        "CAM_BACK",
        "LIDAR_TOP",
    }
    ((root, token, cameras),) = calls
    assert root.name == "nuscenes" and token == _tok("scene") and cameras == tuple(N.CAMERAS)
    base = L.drive_prefix("ncore", "nuscenes", DID, run_id)
    keys = [k for b, k, _ in s3.puts if b == ARTS and k.startswith(base)]
    checks = s3.json(ARTS, L.ncore_checks_key("nuscenes", DID, run_id))
    assert keys[-1] == L.ncore_checks_key("nuscenes", DID, run_id) and all(
        L.payload_name_ok(k[len(base) :]) for k in keys[:-1]
    )
    assert checks["licence"]["attribution"].startswith("nuScenes, Motional AD Inc.")
    assert "radars are not converted" in checks["licence"]["modification"]
    if checks["verdict"] == "FAIL":
        assert videos == [] and checks["bev_video"] is None
    if case == "no lidar model":
        assert rc == 1 and checks["verdict"] == "FAIL" and checks["reasons"] == ["read_back:lidar_model:lidar_top"]
        assert params["failed"][SCENE].startswith("ncore:read_back:lidar_model")
        return
    if case == "too many lidar columns":
        assert rc == 1 and checks["verdict"] == "FAIL" and checks["reasons"] == ["read_back:lidar_columns:lidar_top"]
        return
    if case == "no ego box":
        assert rc == 1 and checks["verdict"] == "FAIL" and checks["reasons"] == ["read_back:vehicle_bbox"]
        return
    assert rc == 0, params
    assert checks["verdict"] == "PASS" and checks["converter"]["lidar_model_source"] == "empirical"
    assert checks["warnings"] == (["lidar_frames:79_of_80"] if case == "a scan left out" else [])
    assert params["profile"]["drives"][DID]["checks"]["ncore"]["verdict"] == "PASS"
    ((meta, out, front),) = videos
    assert front == "camera_front"
    assert meta.name == f"{SCENE}.json" and meta.parent == out / "sequence" and checks["bev_video"] == VIDEOS
    assert {base + VIDEOS["camera_video"], base + VIDEOS["lidar_video"]} <= set(keys[:-1])


def test_ncore_needs_the_converter_set_and_its_code_comes_against_its_pins(tmp_path, monkeypatch, nuscenes):
    """--ncore needs IMPORT_NCORE_SET. The converter's commit is the tag of the nvidia-ncore wheel."""
    up = Upstream(_tgz(_mini()))
    monkeypatch.setattr(nuscenes, "upstream_client", lambda: up)
    source, licence = _records()
    pins = {N.SIZE_PIN: len(up.archive), N.ETAG_PIN: _md5(up.archive)}
    s3, env, run_id, path = _setup(tmp_path, licence, {}, source, SCENE, pins, cameras=("camera_front",), ncore=True)
    assert _run(s3, env, path, nuscenes) == 1 and not up.calls
    assert "IMPORT_NCORE_SET" in _run_json(s3, run_id)["params"]["reasons"][0]
    P = load_module("pins_nuscenes_ncore", ROOT / "stacks/pins.py")
    assert all(P._RECS[name].meta["file"] == rel for rel, name in NN.SOURCES)
    assert P._RECS["NCORE_NUSCENES_REF"].meta["tag"] == "v" + P.value("NCORE_VERSION")
    files = {rel: f"# {rel}\n".encode() for rel, _ in NN.SOURCES}
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    values = {"NCORE_NUSCENES_REF": "c" * 40, **{name: sha(files[rel]) for rel, name in NN.SOURCES}}
    urls = {NN.NC.RAW_URL.format(ref="c" * 40, path=rel): data for rel, data in files.items()}
    root = NN.prepare(values, tmp_path / "a", get=lambda url, limit: urls[url])
    got = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    assert got == sorted([*files, *(f"{d}/__init__.py" for d in NN.PACKAGES)])
    urls[NN.NC.RAW_URL.format(ref="c" * 40, path=NN.SOURCES[2][0])] = b"other bytes"
    with pytest.raises(O.Refused, match="not the bytes of its pin"):
        NN.prepare(values, tmp_path / "b", get=lambda url, limit: urls[url])
    assert not (tmp_path / "b" / NN.SOURCES[2][0]).exists()


def _sdk(monkeypatch, instances: dict) -> list:
    """A fake of nvidia-ncore with these cuboid instances. Returns what its writer stores."""
    wrote: list = []

    class CuboidsComponent:
        class Reader:
            pass

        class Writer:
            pass

    class Reader:
        def __init__(self, paths):
            self.paths, self.sequence_id = [Path(p) for p in paths], SCENE

        @staticmethod
        def expand_component_group_paths(paths):
            meta = Path(paths[0])
            return [meta.parent / s["path"] for s in json.loads(meta.read_text())["component_stores"]]

        def open_component_readers(self, kind):
            return instances if kind is CuboidsComponent.Reader else {}

        def get_sequence_meta(self):
            stores = [{"path": p.name} for p in self.paths]
            return types.SimpleNamespace(to_dict=lambda: {"sequence_id": SCENE, "component_stores": stores})

    class Store:
        def store_observations(self, observations):
            wrote.append(("observations", observations))
            return self

    class Writer:
        @staticmethod
        def from_reader(out, base, reader):
            w = Writer()
            w.out, w.base = Path(out), base
            return w

        def register_component_writer(self, kind, name, group_name=None):
            wrote.append(("component", kind is CuboidsComponent.Writer, name, group_name))
            self.group = group_name
            return Store()

        def finalize(self):
            store = self.out / f"{self.base}.ncore4-{self.group}.zarr.itar"
            store.write_bytes(b"a store")
            return [store]

    v4 = types.ModuleType("ncore.data.v4")
    v4.CuboidsComponent, v4.SequenceComponentGroupsReader, v4.SequenceComponentGroupsWriter = (
        CuboidsComponent,
        Reader,
        Writer,
    )
    upath = types.ModuleType("upath")
    upath.UPath = Path
    for name in ("ncore", "ncore.data"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "ncore.data.v4", v4)
    monkeypatch.setitem(sys.modules, "upath", upath)
    return wrote


@pytest.mark.parametrize("annotated", [False, True])
def test_the_converted_scene_has_a_default_cuboid_group_also_without_annotations(tmp_path, monkeypatch, annotated):
    """NuRec's aux data step opens the CuboidsComponent "default", so a scene without one gets an empty group."""
    wrote = _sdk(monkeypatch, {"default": object()} if annotated else {})
    main = f"{SCENE}.ncore4.zarr.itar"

    class Converter:
        def __init__(self, config):
            self.out = Path(config["output_dir"]) / SCENE

        def convert_sequence(self, token):
            self.out.mkdir(parents=True)
            (self.out / main).write_bytes(b"the converter's store")
            (self.out / f"{SCENE}.json").write_text(json.dumps({"component_stores": [{"path": main}]}))

    conv = types.SimpleNamespace(NuScenesConverter4Config=lambda **kw: kw, NuScenesConverter4=Converter)
    monkeypatch.setattr(NN, "pins_of", lambda path="": {"NCORE_NUSCENES_REF": "c" * 40})
    monkeypatch.setattr(NN, "_converter", lambda pins: conv)
    NN.convert(tmp_path / "nuscenes", _tok("scene"), tmp_path / "out", tuple(N.CAMERAS))
    stores = [
        s["path"] for s in json.loads((tmp_path / "out" / SCENE / f"{SCENE}.json").read_text())["component_stores"]
    ]
    if annotated:
        assert wrote == [] and stores == [main]
        return
    assert wrote == [("component", True, "default", "cuboids"), ("observations", [])]
    assert stores == [main, f"{SCENE}.ncore4-cuboids.zarr.itar"]
    assert all(L.payload_name_ok("sequence/" + s) for s in stores)


def test_the_converter_writes_each_camera_as_an_opencv_pinhole_with_zero_distortion(tmp_path, monkeypatch):
    """The rule of scripts/ncore_write.py."""
    import numpy as np

    _sdk(monkeypatch, {"default": object()})
    nd = sys.modules["ncore.data"]
    nd.OpenCVPinholeCameraModelParameters = lambda **kw: ("opencv-pinhole", kw)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    wrote = []

    class Converter:
        def __init__(self, config):
            self.out = Path(config["output_dir"]) / SCENE

        def convert_sequence(self, token):
            # as the converter calls the name that its module imports
            wrote.append(
                conv.IdealPinholeCameraModelParameters(
                    resolution=np.array([1600, 900], np.uint64),
                    shutter_type="GLOBAL",
                    external_distortion_parameters=None,
                    principal_point=np.array([800.0, 450.0], np.float32),
                    focal_length=np.array([1266.0, 1266.0], np.float32),
                )
            )
            self.out.mkdir(parents=True)
            (self.out / f"{SCENE}.json").write_text(json.dumps({"component_stores": []}))

    conv = types.SimpleNamespace(
        NuScenesConverter4Config=lambda **kw: kw,
        NuScenesConverter4=Converter,
        IdealPinholeCameraModelParameters=lambda **kw: ("ideal-pinhole", kw),
    )
    monkeypatch.setattr(NN, "pins_of", lambda path="": {"NCORE_NUSCENES_REF": "c" * 40})
    monkeypatch.setattr(NN, "_converter", lambda pins: conv)
    NN.convert(tmp_path / "nuscenes", _tok("scene"), tmp_path / "out", tuple(N.CAMERAS))
    [(model, kw)] = wrote
    assert model == "opencv-pinhole"
    assert kw["focal_length"].tolist() == [1266.0, 1266.0] and kw["principal_point"].tolist() == [800.0, 450.0]
    assert {k: kw[k].tolist() for k in ("radial_coeffs", "tangential_coeffs", "thin_prism_coeffs")} == {
        "radial_coeffs": [0.0] * 6,
        "tangential_coeffs": [0.0] * 2,
        "thin_prism_coeffs": [0.0] * 4,
    }


def test_the_converter_writes_the_ego_box_into_the_sequence_meta(tmp_path, monkeypatch):
    """NuRec writes vehicle-bbox as the scene's rig_bbox, so AlpaSim needs no --wiz-extra vehicle box. The box is
    AlpaSim's vehicle override, on the ground at the rig origin (the rear axle)."""

    def prepare(pins, root, get=None):
        for pkg in NN.PACKAGES:
            (root / pkg).mkdir(parents=True, exist_ok=True)
            (root / pkg / "__init__.py").write_text("")
        (root / "tools/data_converter/nuscenes/converter.py").write_text(
            "def SequenceComponentGroupsWriter(**kw):\n    return kw\n\n\n"
            "def writer():\n"
            "    return SequenceComponentGroupsWriter(sequence_id='s', generic_meta_data={'source_dataset': 'nuscenes'})\n"
        )
        return root

    for name in [n for n in sys.modules if n == "tools" or n.startswith("tools.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("TQDM_DISABLE", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setattr(NN, "_CONVERTER", None)
    monkeypatch.setattr(NN, "prepare", prepare)
    monkeypatch.setattr(NN.tempfile, "mkdtemp", lambda prefix: str(tmp_path))
    try:
        conv = NN._converter({})
        meta = {"source_dataset": "nuscenes", "vehicle-bbox": NN.VEHICLE_BBOX}
        assert conv.writer() == {"sequence_id": "s", "generic_meta_data": meta}
    finally:
        for name in [n for n in sys.modules if n == "tools" or n.startswith("tools.")]:
            del sys.modules[name]
    c, d = NN.VEHICLE_BBOX["centroid"], NN.VEHICLE_BBOX["dim"]
    assert d == [4.08, 1.73, 1.56] and (round(c[0] - d[0] / 2, 6), c[1], c[2] - d[2] / 2) == (-0.65, 0.0, 0.0)

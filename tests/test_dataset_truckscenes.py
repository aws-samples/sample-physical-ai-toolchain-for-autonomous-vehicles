"""The MAN TruckScenes adapter of pai data import: the pinned mini metadata zip read whole, the sensor zip by ranges
with IfMatch, scenes into clips/, and the PCD lidar scans of --ncore (D2, D3)."""

import hashlib
import io
import json
import math
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from helpers import ROOT, SETTINGS_ENV
from test_dataset_import import ARTS, GPU, LAKE, IM, J, L, Launcher, O, RC, A, S3Error, _run, _run_json, _setup, dc

import adapter_truckscenes as T  # test_dataset_import puts containers/dataset_import on sys.path
import dataset_ncore as N
import dataset_nutables as NT

SCENE = T.SCENES[0]
DID = A.drive_id("truckscenes", SCENE)
T0_US = 1_695_473_372_100_000  # the made-up scene's first camera frame
SIZE = (16, 12)
ROWS_DEG = np.linspace(15, -25, 16)  # a made-up 16-laser spinning lidar
DATA_ETAG = "c" * 32 + "-2"  # a made-up multipart ETag of the sensor zip
TAGS = "weather.rain;area.terminal;daytime.noon"
FRONT, BACK = "CAMERA_LEFT_FRONT", "CAMERA_RIGHT_BACK"
EMPTY = ""


def _tok(*parts) -> str:
    return hashlib.md5("/".join(map(str, parts)).encode(), usedforsecurity=False).hexdigest()


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _jpeg(n: int, mode: str = "RGB", size: tuple = SIZE) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new(mode, size, (n * 7 % 256, 0, 0) if mode == "RGB" else n).save(buf, format="JPEG")
    return buf.getvalue()


def _lzf(data: bytes) -> bytes:
    """data as LZF of literal runs only: the control byte k - 1, then k bytes."""
    out = bytearray()
    for i in range(0, len(data), 32):
        run = data[i : i + 32]
        out += bytes([len(run) - 1]) + run
    return bytes(out)


def _pcd(xyz, inten, t, compressed: bool = True) -> bytes:
    """A PCD of x, y, z, intensity (float32) and timestamp (uint64 µs), binary_compressed (LZF) or binary."""
    n = len(xyz)
    head = (
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z intensity timestamp\nSIZE 4 4 4 4 8\n"
        f"TYPE F F F F U\nCOUNT 1 1 1 1 1\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\n"
        f"DATA {'binary_compressed' if compressed else 'binary'}\n"
    ).encode()
    cols = [np.asarray(xyz[:, i], "<f4") for i in range(3)] + [np.asarray(inten, "<f4"), np.asarray(t, "<u8")]
    if not compressed:
        rec = np.zeros(n, [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "<f4"), ("t", "<u8")])
        for name, c in zip(rec.dtype.names, cols):
            rec[name] = c
        return head + rec.tobytes()
    raw = b"".join(c.tobytes() for c in cols)
    packed = _lzf(raw)
    return head + struct.pack("<II", len(packed), len(raw)) + packed


def _spin(t_us: int, rows=ROWS_DEG, seed: int = 0) -> tuple:
    """A spinning lidar's scan that ends at t_us: one clockwise turn from behind (azimuth pi) in 100 ms."""
    rng = np.random.default_rng(seed)
    k = np.repeat(np.arange(360), len(rows))
    el = np.radians(np.tile(rows, 360) + rng.normal(0, 0.02, len(k)))
    az = np.pi - k * (2 * np.pi / 360)
    xyz = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)] * 20.0
    t = t_us - 100_000 + (k * 100_000) // 360
    return xyz, np.full(len(k), 40.0), t


def _mini(
    frames: int = 40, grey=None, drop=None, jump: bool = False, flat_rear: bool = False, size: tuple = SIZE
) -> tuple:
    """(metadata zip, sensor zip) of a made-up mini split: one 4 s scene, poses at 100 Hz (some times as floats, as the
    provider's), no log or map table. grey: a front frame that is no RGB JPEG. drop: a front frame with no file. jump:
    a pose of another drive. flat_rear: LIDAR_REAR points of no fixed rows."""
    scene = _tok("scene")
    samples = [{"token": _tok("sample", k), "timestamp": T0_US + k * 500_000, "scene_token": scene} for k in range(8)]
    channels = {
        FRONT: ("camera", 100_000, frames, 0),
        BACK: ("camera", 100_000, frames, 5_000),
        "LIDAR_LEFT": ("lidar", 100_000, frames, 12_000),
        "LIDAR_REAR": ("lidar", 100_000, frames, 30_000),
        "RADAR_LEFT_FRONT": ("radar", 50_000, frames * 2, 0),
    }
    sensors = [{"token": _tok("sensor", c), "channel": c, "modality": m} for c, (m, *_) in channels.items()]
    calibs = [
        {
            "token": _tok("calib", c),
            "sensor_token": _tok("sensor", c),
            "translation": [5.2, 1.3 if "LEFT" in c else -1.3, 2.1],
            "rotation": [0.5, -0.5, 0.5, -0.5] if m == "camera" else [1.0, 0.0, 0.0, 0.0],
            "camera_intrinsic": [[10.0, 0.0, 8.0], [0.0, 10.0, 6.0], [0.0, 0.0, 1.0]] if m == "camera" else [],
        }
        for c, (m, *_) in channels.items()
    ]
    data, files = [], {}
    for c, (m, step, n, offset) in channels.items():
        for i in range(n):
            t = T0_US + offset + i * step
            key = i % 5 == 0
            name = f"{'samples' if key else 'sweeps'}/{c}/{c}_{t}.{'jpg' if m == 'camera' else 'pcd'}"
            data.append(
                {
                    "token": _tok("sd", c, i),
                    "sample_token": samples[min(i * step // 500_000, len(samples) - 1)]["token"],
                    "ego_pose_token": _tok("pose", round((t - T0_US) / 10_000) + 30),
                    "calibrated_sensor_token": _tok("calib", c),
                    "timestamp": t,
                    "fileformat": "jpg" if m == "camera" else "pcd",
                    "is_key_frame": key,
                    "height": size[1] if m == "camera" else 1,
                    "width": size[0] if m == "camera" else 5760,
                    "filename": name,
                    "prev": "",
                    "next": "",
                }
            )
            if c == FRONT and i == drop:
                continue
            if m == "camera":
                files[name] = _jpeg(i, "L" if (c == FRONT and i == grey) else "RGB", size)
            elif m == "lidar":
                xyz, inten, ts = _spin(t, seed=i)
                if c == "LIDAR_REAR" and flat_rear:
                    xyz = np.c_[xyz[:, :2], np.random.default_rng(i).uniform(-15, 15, len(xyz))]
                files[name] = _pcd(xyz, inten, ts, compressed=i % 2 == 0)
            else:
                files[name] = b"radar points"
    poses = [
        {
            "token": _tok("pose", k),
            "timestamp": float(T0_US - 300_000 + k * 10_000) if k % 3 == 0 else T0_US - 300_000 + k * 10_000,
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "translation": [571_000.0 + 0.05 * k, 5_367_000.0, 594.0],
        }
        for k in range(460)
    ]
    if jump:
        poses[200]["translation"] = [600_000.0, 5_300_000.0, 0.0]
    # a pose of another drive, days later: not in the scene's time span
    poses.append(
        {
            "token": _tok("other"),
            "timestamp": T0_US + 86_400_000_000,
            "rotation": [1, 0, 0, 0],
            "translation": [0, 0, 0],
        }
    )
    instances = [{"token": _tok("inst", k), "category_token": _tok("cat"), "nbr_annotations": 4} for k in range(2)]
    tables = {
        "scene": [
            {
                "token": scene,
                "name": SCENE,
                "description": TAGS,
                "log_token": EMPTY,  # the provider's scenes name no log
                "nbr_samples": len(samples),
                "first_sample_token": samples[0]["token"],
                "last_sample_token": samples[-1]["token"],
            }
        ],
        "sample": samples,
        "sample_data": data,
        "ego_pose": poses,
        "calibrated_sensor": calibs,
        "sensor": sensors,
        "sample_annotation": [
            {"token": _tok("ann", k, s), "sample_token": samples[s]["token"], "instance_token": instances[k]["token"]}
            for k in range(2)
            for s in range(4)
        ],
        "instance": instances,
        "category": [{"token": _tok("cat"), "name": "vehicle.truck", "description": "made up", "index": 2}],
        "attribute": [],
        "visibility": [],
        "ego_motion_cabin": [],
        "ego_motion_chassis": [],
        "weather_annotation": [],
    }
    meta = _zip({f"{T.ROOT}/{T.VERSION}/{k}.json": json.dumps(v).encode() for k, v in tables.items()})
    return meta, _zip({f"{T.ROOT}/{k}": v for k, v in files.items()}, zipfile.ZIP_STORED)


def _zip(members: dict, compression=zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as z:
        z.writestr(f"{T.ROOT}/", b"")
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


class Upstream:
    """s3://man-truckscenes in memory. serve: metadata bytes other than those of the ETag."""

    def __init__(self, meta: bytes, data: bytes):
        self.meta, self.data, self.serve, self.calls, self.ranges = meta, data, None, [], []

    def get_object(self, Bucket, Key, IfMatch=None, Range=None, **kw):
        assert Bucket == T.BUCKET and not kw
        self.calls.append((Key, IfMatch, Range))
        if Key == T.META_KEY:
            assert Range is None
            if IfMatch != f'"{_md5(self.meta)}"':
                raise S3Error("PreconditionFailed")
            return {"Body": io.BytesIO(self.serve or self.meta)}
        assert Key == T.DATA_KEY and Range and Range.startswith("bytes=")
        if IfMatch != f'"{DATA_ETAG}"':
            raise S3Error("PreconditionFailed")
        a, z = (int(x) for x in Range[len("bytes=") :].split("-"))
        z = min(z, len(self.data) - 1)
        self.ranges.append((a, z))
        return {"Body": io.BytesIO(self.data[a : z + 1]), "ContentRange": f"bytes {a}-{z}/{len(self.data)}"}


@pytest.fixture
def truckscenes(monkeypatch):
    monkeypatch.setattr(T, "SIZE", SIZE)
    return T.ADAPTER


def _records() -> tuple:
    doc = yaml.safe_load((ROOT / "containers/dataset_import/truckscenes.records.example.yaml").read_text())
    return {**doc["sources"][0], "allowed_regions": ["us-east-2", GPU]}, doc["licences"][0]


def _pins(up: Upstream, meta_etag: str = "", data_etag: str = DATA_ETAG) -> dict:
    return {
        T.PINS["meta_size"]: len(up.meta),
        T.PINS["meta_etag"]: meta_etag or _md5(up.meta),
        T.PINS["data_size"]: len(up.data),
        T.PINS["data_etag"]: data_etag,
    }


def _job(tmp_path, monkeypatch, adapter, up: Upstream, cameras=("camera_left_front",), ncore=False, **pins):
    """One import of SCENE, pinned by default to the zips' own sizes and ETags. Returns (rc, s3, params, run ID)."""
    monkeypatch.setattr(adapter, "upstream_client", lambda: up)
    source, licence = _records()
    s3, env, run_id, path = _setup(
        tmp_path, licence, {}, source, SCENE, _pins(up, **pins), cameras=cameras, ncore=ncore
    )
    rc = _run(s3, env, path, adapter)
    return rc, s3, _run_json(s3, run_id)["params"], run_id


def _numbers(value) -> list:
    """Every number of a JSON value, also one written as a string ("11354306")."""
    if isinstance(value, dict):
        return [n for v in value.values() for n in _numbers(v)]
    if isinstance(value, list):
        return [n for v in value for n in _numbers(v)]
    if isinstance(value, str):
        try:
            return [float(value)]
        except ValueError:
            return []
    return [value] if isinstance(value, (int, float)) and not isinstance(value, bool) else []


def test_truckscenes_imports_a_pinned_scene_into_clips_reading_only_its_members(tmp_path, monkeypatch, truckscenes):
    """Both zips are read with IfMatch on the pinned ETag. The sidecar's origin holds the scene's tags but no
    position."""
    meta, data = _mini()
    up = Upstream(meta, data)
    rc, s3, params, run_id = _job(tmp_path, monkeypatch, truckscenes, up)
    assert rc == 0, params
    assert [c[:2] for c in up.calls if c[0] == T.META_KEY] == [(T.META_KEY, f'"{_md5(meta)}"')]
    assert {c[1] for c in up.calls if c[0] == T.DATA_KEY} == {f'"{DATA_ETAG}"'}
    members = [r["uri"].split("#", 1)[1] for r in params["read"] if "#" in r["uri"]]
    assert len(members) == 40 and {m.split("/")[2] for m in members} == {FRONT}
    assert params["read"][0]["uri"] == f"s3://{T.BUCKET}/{T.META_KEY}"
    assert params["read"][0]["sha256"] == hashlib.sha256(meta).hexdigest()
    first = next(r for r in params["read"] if r["uri"].endswith(members[0]))
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert first["sha256"] == hashlib.sha256(z.read(members[0])).hexdigest()
    assert sum(z - a + 1 for a, z in up.ranges) < len(data)  # the index and the front camera's members, not the zip
    clips = L.clips_prefix("truckscenes", DID, 4)
    mp4 = [k for k in s3.keys(LAKE, clips) if k.endswith("camera_left_front.mp4")]
    assert len(mp4) == 1 and s3.objects[(LAKE, mp4[0])][0].count(b".jpg") == 40
    drive = s3.json(LAKE, L.drive_key(DID))
    _, licence = _records()
    assert (drive["pii"], drive["date"], drive["licence"]["attribution"]) == (
        "redacted",
        "2023-09-23",
        licence["attribution"],
    )
    m = drive["measured"]
    assert m["ego_pose"]["rate_hz"] == 100.0 and m["ego_pose"]["start_s"] == pytest.approx(-0.2)
    assert m["distance_m"] == pytest.approx(0.05 * 433, abs=0.1) and m["actors"]["tracks"] == 2
    assert params["revision"] == {k: str(v) for k, v in zip(T.PINS, _pins(up).values())}
    sidecar = s3.json(LAKE, mp4[0][: -len(".mp4")] + ".json")
    assert sidecar["origin"]["scene"] == SCENE and sidecar["origin"]["scene_tags"] == TAGS.split(";")
    # no number of the origin is an easting (571 km) or the northing (5,367 km) of the poses
    assert not [n for n in _numbers(sidecar["origin"]) if 571_000 <= n < 571_100 or n == 5_367_000]
    assert not s3.keys(ARTS, "maps/")


def test_a_long_list_of_reads_goes_to_its_own_file_beside_a_small_run_json(tmp_path, monkeypatch, truckscenes):
    """Past READ_INLINE files, params.read names reads-<sha256>.json with its sha256."""
    monkeypatch.setattr(J, "READ_INLINE", 10)
    meta, data = _mini()
    rc, s3, params, run_id = _job(tmp_path, monkeypatch, truckscenes, Upstream(meta, data))
    assert rc == 0, params
    sha = params["read"]["sha256"]
    key = L.key_for("run", "datalake", stage=J.STAGE, run_id=run_id, path=f"reads-{sha}.json")
    body = s3.objects[(LAKE, key)][0]
    reads = json.loads(body)
    assert len(reads) == 41 and f"s3://{T.BUCKET}/{T.META_KEY}" in {r["uri"] for r in reads}
    assert params["read"] == {
        "uri": f"s3://{LAKE}/{key}",
        "sha256": hashlib.sha256(body).hexdigest(),
        "files": 41,
        "bytes": sum(r["bytes"] for r in reads),
    }


@pytest.mark.parametrize(
    "case", ["other bytes", "changed metadata", "changed sensor zip", "bad crc", "grey frame", "missing file", "jump"]
)
def test_truckscenes_writes_nothing_of_a_zip_or_a_scene_that_is_not_the_pinned_one(
    tmp_path, monkeypatch, truckscenes, case
):
    """The zips' refusals refuse the shard, the others refuse the scene."""
    meta, data = _mini(
        grey=3 if case == "grey frame" else None, drop=7 if case == "missing file" else None, jump=case == "jump"
    )
    if case == "bad crc":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            info = next(i for i in z.infolist() if FRONT in i.filename and i.filename.endswith(".jpg"))
        at = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra) + 3
        data = data[:at] + bytes([data[at] ^ 0xFF]) + data[at + 1 :]
    up = Upstream(meta, data)
    if case == "other bytes":
        up.serve = meta[:-1] + bytes([meta[-1] ^ 1])  # the same size, other bytes
    pins = {"meta_etag": "0" * 32} if case == "changed metadata" else {}
    pins = {"data_etag": "d" * 32 + "-2"} if case == "changed sensor zip" else pins
    rc, s3, params, _ = _job(tmp_path, monkeypatch, truckscenes, up, **pins)
    assert rc == 1 and not s3.keys(LAKE, "catalog/drives/") and not s3.keys(LAKE, "clips/")
    why = {
        "other bytes": "the bytes read are not the pinned ones (size or ETag)",
        "changed metadata": "not the pinned zip (PreconditionFailed)",
        "changed sensor zip": "not the pinned object (PreconditionFailed)",
        "bad crc": "Bad CRC-32",
        "grey frame": "frame 3 of camera_left_front: not an RGB JPEG",
        "missing file": "not in the sensor zip",
        "jump": "poses of another drive",
    }[case]
    assert why in (" ".join(params["reasons"]) + json.dumps(params["failed"])), params


def test_the_plan_of_truckscenes_takes_the_mini_scenes_from_the_pins(monkeypatch, capsys):
    """--ncore needs no pip set of its own. A scene outside mini, or a missing pin, is refused."""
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
    pins = {T.PINS["meta_size"]: "1000", T.PINS["meta_etag"]: "a" * 32, T.PINS["data_size"]: "9000"}
    pins[T.PINS["data_etag"]] = "b" * 32 + "-2"  # made-up values of the pins' form
    monkeypatch.setattr(IM, "pin_value", lambda name: pins.get(name))
    env = {**SETTINGS_ENV, "SOURCE": "truckscenes", "REGION": GPU, "SRC_REGION": "us-east-2", "DRY_RUN": "1"}
    store = IM.DC.Store(LAKE, "us-east-2", client=s3)
    run = lambda **e: IM.main({**env, **e}, lambda service, region: s3, store)  # noqa: E731
    assert run(SCENES=SCENE) == 0
    out = capsys.readouterr().out
    assert f"origin: fetched {T.UPSTREAM} (pinned: {T.PINS['meta_size']}=1000" in out
    assert "scenes: 1 (--scenes) in 1 shards" in out and f"target: s3://{LAKE}/clips/source=truckscenes/" in out
    assert "read: each shard reads man-truckscenes_metadata_v1.2-mini.zip whole (1000 bytes)" in out
    assert "across Regions" in out and "attribution: MAN TruckScenes, MAN Truck & Bus SE" in out
    assert "maps: " not in out
    assert run(LIMIT="10") == 0 and "scenes: 10 (--limit 10) in 5 shards" in capsys.readouterr().out
    assert run(SCENES=SCENE, NCORE="1", CAMERAS="all") == 0
    out = capsys.readouterr().out
    assert f"ncore: s3://{ARTS}/ncore/source=truckscenes/" in out and "installs the pip set" not in out
    assert run(SCENES="scene-0001") == 2 and "are not in the origin" in capsys.readouterr().err
    monkeypatch.setattr(IM, "pin_value", lambda name: None)
    assert run(SCENES=SCENE) == 2 and T.PINS["meta_size"] in capsys.readouterr().err


def test_truckscenes_declares_the_documented_sensors_and_no_map():
    """What the format leaves open stays unknown."""
    U = A.M.UNKNOWN
    p = A.profile_of(A.get("truckscenes"))
    d = p["declared"]
    assert p["derives"] == {"camera_clips": True, "ncore_v4": True}
    assert [c["id"] for c in d["cameras"]] == list(T.CAMERAS) and d["camera_coverage"] == "multi_view"
    assert {(c["lens"], c["width"], c["height"], c["fps"], c["shutter"], c["readout_us"]) for c in d["cameras"]} == {
        ("pinhole", 1980, 943, 10, "rolling_top_to_bottom", U)
    }
    assert (d["lidar"]["count"], d["lidar"]["beams"], d["lidar"]["point_times"], d["lidar"]["deskewed"]) == (
        6,
        [64] * 6,
        True,
        False,
    )
    assert (d["radar"]["count"], d["ego_pose"]["frame"], d["labels"]["cuboids_3d"], d["ego_box"]) == (6, "utm", True, U)
    assert (d["map"]["native"], d["anonymisation"]) == (False, "blurred_by_provider")
    assert not A.declares_map(T.ADAPTER) and not A.writes_maps(T.ADAPTER) and not T.ADAPTER.ncore_blurred
    source, _ = _records()
    assert J.route(J.pii_class(source)) == "datalake"


def test_the_table_reader_takes_tables_without_a_log_and_poses_at_float_times(tmp_path):
    """A pose time with a fraction is refused."""
    meta, _ = _mini()
    with zipfile.ZipFile(io.BytesIO(meta)) as z:
        z.extractall(tmp_path)
    folder = tmp_path / T.ROOT / T.VERSION
    t = NT.Tables(folder)
    assert t.map_file(SCENE) is None and "log" not in t.t
    with pytest.raises(ValueError, match="its log is not in log.json"):
        t.log(SCENE)
    got = t.poses_between(T0_US, T0_US + 50_000)
    assert [p[0] for p in got] == [T0_US + k * 10_000 for k in range(6)] and all(isinstance(p[0], int) for p in got)
    poses = json.loads((folder / "ego_pose.json").read_text())
    (folder / "ego_pose.json").write_text(json.dumps([*poses, {**poses[1], "token": _tok("pose", 99_999)}]))
    t = NT.Tables(folder)
    for _ in range(2):  # each call refuses two poses at one time
        with pytest.raises(ValueError, match="two poses at one time"):
            t.poses_between(T0_US, T0_US + 50_000)
    poses[0]["timestamp"] = poses[0]["timestamp"] + 0.5
    (folder / "ego_pose.json").write_text(json.dumps(poses))
    with pytest.raises(ValueError, match="ego_pose.json record 0: no timestamp"):
        NT.Tables(folder)


def test_the_pcd_reader_takes_binary_and_lzf_data_and_refuses_another_form():
    """LZF back references expand, also overlapping ones."""
    xyz, inten, t = _spin(T0_US)
    for compressed in (True, False):
        got = T.pcd_points(_pcd(xyz, inten, t, compressed))
        assert np.allclose(got["xyz"], xyz.astype(np.float32)) and (got["t"] == t).all()
        assert np.allclose(got["intensity"], 40.0)
    # "abc" as literals, then a back reference of 9 bytes at distance 3 (overlapping), then one of 3 at distance 5
    assert T.lzf_decompress(bytes([2]) + b"abc" + bytes([7 << 5, 0, 2, 1 << 5, 4]), 15) == b"abcabcabcabcbca"
    for bad in (bytes([5]) + b"abc", bytes([1 << 5, 9]), bytes([2]) + b"abc"):
        with pytest.raises(ValueError, match="lzf"):
            T.lzf_decompress(bad, 14)
    ascii_pcd = _pcd(xyz, inten, t, False).replace(b"DATA binary", b"DATA ascii")
    no_xyz = _pcd(xyz, inten, t).replace(b"FIELDS x y z", b"FIELDS a b c")
    short = _pcd(xyz, inten, t, False)[:-100]
    for bad, why in ((ascii_pcd, "not binary"), (no_xyz, "x, y and z"), (short, "shorter"), (b"\x00" * 10, "header")):
        with pytest.raises(ValueError, match=why):
            T.pcd_points(bad)


def test_the_lidar_model_finds_the_rows_spin_and_start_of_a_scan_with_point_times(tmp_path):
    """The turn of LIDAR_COLUMNS columns starts at the scan's first azimuth. scan_rays refuses times far from the
    frame. Points of no fixed rows are refused."""
    scans = []
    for i in range(10):
        p = tmp_path / f"{i}.pcd"
        p.write_bytes(_pcd(*_spin(T0_US + i * 100_000, seed=i)))
        scans.append((T0_US + i * 100_000, str(p)))
    m = T.lidar_model(scans, "lidar_left")
    rows = np.degrees(m["row_elevations_rad"])
    assert len(rows) == 16 and np.all(np.diff(rows) < 0) and np.allclose(rows, ROWS_DEG, atol=0.05)
    assert m["spinning_frequency_hz"] == pytest.approx(10.0) and m["spinning_direction"] == "cw" and m["fit"] > 0.95
    assert len(m["column_azimuths_rad"]) == T.LIDAR_COLUMNS and abs(abs(m["column_azimuths_rad"][0]) - math.pi) < 0.05
    xyz, inten, t, start, end = T.scan_rays(scans[0][1], scans[0][0])
    assert xyz.dtype == np.float32 and (start, end) == (int(t.min()), int(t.max())) and end - start > 90_000
    el = N.model_elements(xyz, m)
    assert el.dtype == np.uint16 and el[:, 1].max() < T.LIDAR_COLUMNS
    assert (el[:, 0] == np.argmin(np.abs(N.elevations_deg(xyz)[:, None] - rows[None, :]), axis=1)).all()
    assert (np.diff(el[np.argsort(t, kind="stable"), 1].astype(int)) < 0).sum() <= 1  # the columns follow the spin
    with pytest.raises(ValueError, match="point times not within"):
        T.scan_rays(scans[0][1], scans[0][0] + 10_000_000)
    flat = tmp_path / "flat.pcd"
    xyz, inten, t = _spin(T0_US)
    flat.write_bytes(_pcd(np.c_[xyz[:, :2], np.random.default_rng(0).uniform(-15, 15, len(xyz))], inten, t))
    with pytest.raises(ValueError, match="lidar_rear") as e:
        T.lidar_model([(T0_US, str(flat)), (T0_US + 100_000, str(flat))], "lidar_rear")
    assert not isinstance(e.value, T.ScanError)
    bad = tmp_path / "bad.pcd"
    bad.write_bytes(b"\x00" * 10)
    with pytest.raises(T.ScanError, match="bad.pcd"):  # a scan of another form refuses the scene, not the lidar
        T.lidar_model([(T0_US, str(bad)), *scans[1:]], "lidar_left")


def test_ncore_reads_every_camera_and_lidar_and_maps_the_scene_to_the_writer(tmp_path, monkeypatch, truckscenes):
    """The radar is not read. Each camera's principal point gets half a pixel. A lidar of no fixed rows is left out
    with a warning."""
    got = {}

    def write(out, doc, t_us, T_rig_world, static, cameras, lidars, meta, base_us, lidar_models=None):
        got.update(t_us=t_us, T=T_rig_world, static=static, meta=meta, models=lidar_models, warnings=doc["warnings"])
        got["cameras"] = {c: (intr, list(frames)) for c, (intr, frames) in cameras.items()}
        got["lidars"] = {lid: list(frames) for lid, frames in lidars.items()}
        (out / "sequence").mkdir(parents=True)
        (out / "sequence" / f"{doc['sequence_id']}.json").write_text("{}")
        return N._finish(Path(out), {**doc, "reasons": []}, base_us)

    monkeypatch.setattr(N, "write", write)
    monkeypatch.setattr(N, "camera_frames", lambda frames, base, cam, video=None, crop=None: iter(frames))
    meta, data = _mini(flat_rear=True)
    up = Upstream(meta, data)
    rc, s3, params, run_id = _job(tmp_path, monkeypatch, truckscenes, up, cameras=("camera_left_front",), ncore=True)
    assert rc == 0, params
    members = {r["uri"].split("#", 1)[1].split("/")[2] for r in params["read"] if "#" in r["uri"]}
    assert members == {FRONT, BACK, "LIDAR_LEFT", "LIDAR_REAR"}
    assert np.allclose(got["T"][0], np.eye(4)) and got["T"][-1][0, 3] == pytest.approx(0.05 * 433)
    assert got["static"]["lidar_left"][:3, 3].tolist() == [5.2, 1.3, 2.1] and "lidar_rear" not in got["static"]
    intr, frames = got["cameras"]["camera_left_front"]
    assert intr["model"] == "ideal-pinhole" and intr["principal_point"] == [8.5, 6.5] and len(frames) == 40
    assert set(got["cameras"]) == {"camera_left_front", "camera_right_back"}
    assert set(got["lidars"]) == set(got["models"]) == {"lidar_left"}
    xyz, inten, t, start, end, elements = got["lidars"]["lidar_left"][0]
    assert len(got["lidars"]["lidar_left"]) == 40 and elements.shape == (len(xyz), 2) and start < end
    assert len(got["models"]["lidar_left"]["row_elevations_rad"]) == 16
    assert any(w.startswith("lidar_model:lidar_rear:") for w in got["warnings"]), got["warnings"]
    assert got["meta"]["vehicle-bbox"] == T.VEHICLE_BBOX
    checks = s3.json(ARTS, L.ncore_checks_key("truckscenes", DID, run_id))
    assert (
        checks["verdict"] == "PASS" and "radars and the cuboids are not converted" in checks["licence"]["modification"]
    )
    assert params["profile"]["drives"][DID]["lidar"] == {"count": 1, "scans": 40, "rate_hz": 10.0}


def test_the_ncore_copy_crops_a_frame_of_an_odd_height_to_an_even_one(tmp_path, monkeypatch, truckscenes):
    """NuRec's default recipe subsamples pixels by 2, and the provider's frames are 943 high. The principal point
    stays, as the crop keeps row 0. The licence text names the crop."""
    from PIL import Image

    odd = (SIZE[0], SIZE[1] + 1)
    monkeypatch.setattr(T, "SIZE", odd)
    got = {}

    def write(out, doc, t_us, T_rig_world, static, cameras, lidars, meta, base_us, lidar_models=None):
        got.update(doc=doc, cameras={c: (intr, [f[0] for f in frames]) for c, (intr, frames) in cameras.items()})
        return {"verdict": "PASS", "reasons": []}

    monkeypatch.setattr(N, "write", write)
    meta, data = _mini(size=odd)
    up = Upstream(meta, data)
    monkeypatch.setattr(truckscenes, "upstream_client", lambda: up)
    pinned = O.Pinned({role: _pins(up)[name] for role, name in T.PINS.items()}, T.UPSTREAM)
    pinned.want = {"cameras": ["camera_left_front"], "ncore": True}
    (f,) = truckscenes.fetch(pinned, [A.Scene(SCENE)], tmp_path / "w")
    assert truckscenes.to_ncore(f, tmp_path / "out", {"run": "r", "licence": {}})["verdict"] == "PASS"
    intr, jpegs = got["cameras"]["camera_left_front"]
    assert intr["resolution"] == list(SIZE) and intr["principal_point"] == [8.5, 6.5]
    sizes = set()
    for b in jpegs:
        with Image.open(io.BytesIO(b)) as im:
            sizes.add(im.size)
    assert len(jpegs) == 40 and sizes == {SIZE}
    assert got["doc"]["conversion"]["camera_crop"] == [0, 0, *SIZE]
    assert "cropped by their last row to an even height" in got["doc"]["licence"]["modification"]


def test_the_ncore_writer_refuses_a_camera_of_an_odd_width_or_height(tmp_path):
    """It refuses before the writer runs: checks.json says FAIL and no sequence is written."""

    def camera(w: int, h: int) -> tuple:
        pinhole = {"focal_length": [10.0, 10.0], "principal_point": [8.5, 6.5], "shutter_type": "GLOBAL"}
        return {"model": "ideal-pinhole", "resolution": [w, h], **pinhole}, iter(())

    optical = T.transform([0.5, -0.5, 0.5, -0.5], [5.2, 1.3, 2.1])  # the camera's y axis down: camera_frame passes
    cams = {
        "camera_left_front": camera(16, 13),
        "camera_right_back": camera(15, 12),
        "camera_left_back": camera(16, 12),
    }
    doc = N.checks_doc(DID, "truckscenes", "r", "origin", {}, 4)
    T_rig_world = np.stack([np.eye(4)] * 2)
    got = N.write(
        tmp_path, doc, [T0_US, T0_US + 100_000], T_rig_world, dict.fromkeys(cams, optical), cams, {}, {}, T0_US
    )
    assert got == {
        "verdict": "FAIL",
        "reasons": ["camera_odd_resolution:camera_left_front:16x13", "camera_odd_resolution:camera_right_back:15x12"],
    }
    assert not (tmp_path / "sequence").exists() and not doc["warnings"]
    assert json.loads((tmp_path / "checks" / "checks.json").read_text())["verdict"] == "FAIL"


def test_truckscenes_ncore_writes_and_reads_back_with_nvidia_ncore(tmp_path, monkeypatch, truckscenes):
    pytest.importorskip("ncore")
    meta, data = _mini()
    monkeypatch.setattr(truckscenes, "upstream_client", lambda: Upstream(meta, data))
    pinned = O.Pinned({role: _pins(Upstream(meta, data))[name] for role, name in T.PINS.items()}, T.UPSTREAM)
    pinned.want = {"cameras": ["camera_left_front"], "ncore": True}
    (f,) = truckscenes.fetch(pinned, [A.Scene(SCENE)], tmp_path / "w")
    got = truckscenes.to_ncore(f, tmp_path / "out", {"run": "r", "licence": {}})
    assert got["verdict"] == "PASS", got

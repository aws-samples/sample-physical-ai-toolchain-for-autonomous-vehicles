"""The TartanDrive 2.0 adapter of pai data import: the CMU AirLab store over https against a pinned manifest, each
recording through raw/ of an unredacted source, and the pin mode (D2, D3, D13)."""

import hashlib
import io
import json
import re
import tarfile
import urllib.error
import urllib.parse
from pathlib import Path

import numpy as np
import pytest
import yaml

from helpers import ROOT, SETTINGS_ENV, load_module
from test_dataset_import import LAKE, RESTRICTED, IM, J, L, Launcher, O, RC, A, _run, _setup, dc

import adapter_tartan as T  # test_dataset_import puts containers/dataset_import on sys.path

REC = "2023-11-14-15-11-49_rough_rider_turnpike_loop"
PIN = T.pin_name(REC)
ACCOUNT = "AUTH_" + "0" * 32  # a made-up account of the pin's form
T0_S = 1_699_974_709.0  # the made-up recording's first frame
DID = A.drive_id("tartan", REC)


def _png(n: int, mode: str = "RGB") -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new(mode, (16, 12), (n * 7 % 256, 0, 0) if mode == "RGB" else n).save(buf, format="PNG")
    return buf.getvalue()


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _tar(members: dict) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _npy(a) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return buf.getvalue()


RIG_H = 1.7  # the made-up roof lidar's height over the ground


def _pickled() -> bytes:
    """An .npy of an object array: np.load refuses it without allow_pickle."""
    buf = io.BytesIO()
    np.save(buf, np.array([{"x": 1}], dtype=object), allow_pickle=True)
    return buf.getvalue()


def _scan(i: int, h: float = RIG_H, tilt_deg: float = 0.0, extent: float = 18.0) -> np.ndarray:
    """A scan in the vehicle frame: level ground h below (or tilted about y) and a wall ahead."""
    rng = np.random.default_rng(i)
    xy = rng.uniform(-extent, extent, (600, 2))
    z = -h + np.tan(np.radians(tilt_deg)) * xy[:, 0] + rng.normal(0, 0.02, len(xy))
    wall = np.c_[np.full(100, 12.0), rng.uniform(-5, 5, 100), rng.uniform(-h, 1, 100)]
    pts = np.vstack([np.c_[xy, z], wall])
    return np.c_[pts, np.ones(len(pts))].astype(np.float32)


def _lidar(n: int = 8, **kw) -> bytes:
    return _tar(
        {**{f"velodyne_0/{i:06d}.npy": _npy(_scan(i, **kw)) for i in range(n)}, "velodyne_0/timestamps.txt": b"1\n"}
    )


def _recording(n_frames: int = 40, frames=None, stamps=None, folder: str = "image_left_color/", lidar=None) -> dict:
    """One made-up recording: the camera at 10 Hz in folder of its tar ("" for the top), super_odom at 5 m/s."""
    frames = {f"{folder}{i:06d}.png": _png(i) for i in range(n_frames)} if frames is None else frames
    stamps = [T0_S + i * 0.1 for i in range(n_frames)] if stamps is None else stamps
    camera = {**frames, f"{folder}timestamps.txt": "".join(f"{t:.6f}\n" for t in stamps).encode()}
    t = T0_S - 1 + np.arange(0, n_frames * 0.1 + 2, 0.05)
    odo = np.zeros((len(t), 13))
    odo[:, 0], odo[:, 6] = 5 * (t - t[0]), 1.0
    k = f"kitti/all_topics/{REC}"
    return {
        f"bags/{REC}/gps.npy": _npy(np.zeros((3, 3))),
        f"bags/{REC}/info.yaml": b"duration: 4\n",
        f"{k}/gps_odom/odometry.npy": _npy(np.zeros((3, 13))),
        f"{k}/gps_odom/timestamps.txt": b"1.0\n2.0\n3.0\n",
        f"{k}/image_left_color.tar": _tar(camera),
        f"{k}/super_odom/odometry.npy": _npy(odo),
        f"{k}/super_odom/timestamps.txt": "".join(f"{x:.6f}\n" for x in t).encode(),
        f"{k}/velodyne_0.tar": _lidar() if lidar is None else lidar,
    }


def _sha(up) -> str:
    """The manifest sha256 of REC, as the job makes it."""
    files = []
    for k in T.keys(REC):
        data, part = up.objects[k], None
        if k.endswith("/velodyne_0.tar") and REC not in T.LIDAR_SCENES:
            part = min(len(data), T.LIDAR_PREFIX)
            data = data[:part]
        sha = hashlib.sha256(data).hexdigest()
        files.append({"key": k, "size": len(up.objects[k]), "sha256": sha, **({"prefix": part} if part else {})})
    return T.manifest_sha256(T.manifest(REC, files))


class Store:
    """The object store over https in memory. etags: an ETag other than the MD5. serve: bytes other than the ETag's."""

    def __init__(self, objects: dict):
        self.objects, self.serve, self.etags, self.calls = dict(objects), {}, {}, []

    def open(self, req, timeout=None):
        prefix = f"https://{T.HOST}:{T.PORT}/swift/v1/{ACCOUNT}/{T.CONTAINER}/"
        assert req.full_url.startswith(prefix) and timeout
        key = urllib.parse.unquote(req.full_url[len(prefix) :])
        self.calls.append((req.get_method(), key))
        if key not in self.objects:
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        data = self.objects[key]
        body = self.serve.get(key, data)
        rng = req.get_header("Range")
        if rng:
            body = body[: int(rng.split("-")[1]) + 1]
            self.calls[-1] = (req.get_method(), key, rng)
        r = io.BytesIO(b"" if req.get_method() == "HEAD" else body)
        r.headers = {"Content-Length": str(len(data)), "ETag": f'"{self.etags.get(key, _md5(data))}"'}
        return r


@pytest.fixture
def tartan(monkeypatch):
    """The adapter with REC pinned."""
    monkeypatch.setattr(T, "SIZE", (16, 12))
    monkeypatch.setattr(T, "LIDAR_PREFIX", 100_000)  # about 4 of the made-up scans
    monkeypatch.setattr(T, "SCENES", {REC: PIN})
    monkeypatch.setattr(T.ADAPTER, "origin_pins", {"account": T.ACCOUNT_PIN, REC: PIN})
    return T.ADAPTER


def _records() -> tuple:
    doc = yaml.safe_load((ROOT / "containers/dataset_import/tartan.records.example.yaml").read_text())
    return doc["sources"][0], doc["licences"][0]


def _job(tmp_path, monkeypatch, adapter, up: Store, pin: str = "", plan_pin: bool = False) -> tuple:
    """One import of REC (plan_pin: a pin run), pinned by default to the manifest's own sha256. Returns (rc, s3, params,
    run ID)."""
    monkeypatch.setattr(adapter, "store", lambda account: T.Store(account, opener=up))
    source, licence = _records()
    pins = {T.ACCOUNT_PIN: ACCOUNT, PIN: pin or _sha(up)}
    s3, env, run_id, path = _setup(tmp_path, licence, {}, source, REC, pins, cameras=(T.CAMERA,))
    if plan_pin:
        key = L.key_for("run", "datalake", stage=J.STAGE, run_id=run_id, path="plan.json")
        doc = {**s3.json(LAKE, key), "pin": True}
        s3.put_object(LAKE, key, json.dumps(doc).encode())
    rc = _run(s3, env, path, adapter)
    return rc, s3, s3.json(LAKE, L.run_prefix(J.STAGE, run_id) + "run.json")["params"], run_id


def test_tartan_imports_a_pinned_recording_through_raw_with_the_records_of_an_own_upload(tmp_path, monkeypatch, tartan):
    """The manifest is a HEAD of the fixed keys of FILES."""
    up = Store(_recording())
    rc, s3, params, _ = _job(tmp_path, monkeypatch, tartan, up)
    assert rc == 0, params
    assert {c[0] for c in up.calls} == {"HEAD", "GET"}
    assert sorted(c[1] for c in up.calls if c[0] == "GET") == sorted(T.keys(REC))  # every file once, no listing
    assert [c[2] for c in up.calls if len(c) == 3] == [f"bytes=0-{T.LIDAR_PREFIX - 1}"]  # the lidar's first bytes
    raw = L.drive_prefix("raw", "tartan", DID)
    assert s3.keys(RESTRICTED, raw) == [raw + "camera_left.mp4", raw + "upload.json"] and not s3.keys(LAKE, "clips/")
    assert s3.objects[(RESTRICTED, raw + "camera_left.mp4")][0].count(b".png") == 40
    drive = s3.json(LAKE, L.drive_key(DID))
    _, licence = _records()
    assert (drive["cameras"], drive["pii"], drive["date"]) == (["camera_left"], "unredacted", "2023-11-14")
    assert drive["licence"]["attribution"] == licence["attribution"]
    assert drive["measured"]["ego_pose"]["rate_hz"] == 20.0 and drive["measured"]["distance_m"] > 25
    read = {r["uri"].split(f"/{T.CONTAINER}/", 1)[1]: r["sha256"] for r in params["read"]}
    lidar = f"kitti/all_topics/{REC}/velodyne_0.tar"
    assert read == {
        k: hashlib.sha256(up.objects[k][: T.LIDAR_PREFIX] if k == lidar else up.objects[k]).hexdigest()
        for k in T.keys(REC)
    }
    assert params["revision"] == {"account": ACCOUNT, REC: _sha(up)}


@pytest.mark.parametrize("case", ["other bytes", "changed upstream", "grey PNG", "missing image", "no clock"])
def test_tartan_writes_nothing_of_a_recording_that_is_not_the_pinned_one(tmp_path, monkeypatch, tartan, case):
    """Also a recording whose camera tar breaks the format."""
    frames = {f"image_left_color/{i:06d}.png": _png(i) for i in range(40)}
    if case == "grey PNG":
        frames["image_left_color/000003.png"] = _png(3, mode="L")
    if case == "missing image":
        del frames["image_left_color/000007.png"]
    objects = _recording(frames=frames)
    if case == "no clock":
        k = f"kitti/all_topics/{REC}/image_left_color.tar"
        objects[k] = _tar(frames)
    up = Store(objects)
    pin = "0" * 64 if case == "changed upstream" else ""
    if case == "other bytes":
        k = f"kitti/all_topics/{REC}/super_odom/odometry.npy"
        up.serve[k] = up.objects[k][:-1] + b"x"  # the same size, other bytes
    rc, s3, params, _ = _job(tmp_path, monkeypatch, tartan, up, pin)
    assert rc == 1 and not s3.keys(LAKE, "catalog/drives/") and not s3.keys(RESTRICTED, "raw/")
    assert {
        "other bytes": "are not the pinned ones (manifest sha256",
        "changed upstream": "are not the pinned ones (manifest sha256",
        "grey PNG": "frame 3 of image_left_color: not an 8-bit RGB PNG",
        "missing image": "want one row per image",
        "no clock": "has no timestamps.txt beside its images",
    }[case] in params["failed"][REC]


def test_the_pin_mode_writes_only_the_pin_lines_of_each_recording(tmp_path, monkeypatch, tartan):
    """The manifest takes each file's sha256: a Swift large object's ETag is no hash of the bytes. A short file fails
    the recording."""
    up = Store(_recording())
    up.etags[f"kitti/all_topics/{REC}/image_left_color.tar"] = _md5(b"segments")  # a large object's ETag
    rc, s3, params, run_id = _job(tmp_path, monkeypatch, tartan, up, plan_pin=True)
    assert rc == 0, params
    text = s3.objects[(LAKE, L.run_prefix(J.STAGE, run_id) + "pins.txt")][0].decode()
    sha = _sha(up)
    assert (
        f'{PIN} = "{sha}"' in text
        and f'"{REC}": "{PIN}",' in text
        and "40 frames of 16 x 12" in text
        and "rig height 1.7" in text
    )
    assert not s3.keys(LAKE, "catalog/drives/") and not s3.keys(RESTRICTED, "raw/")
    assert len(params["read"]) == len(T.FILES)
    k = f"bags/{REC}/info.yaml"
    up.serve[k] = up.objects[k][:-2]
    (tmp_path / "short").mkdir()
    rc, s3, params, _ = _job(tmp_path / "short", monkeypatch, tartan, up, plan_pin=True)
    assert rc == 1 and "bytes read, not the" in params["failed"][REC]


def test_the_pin_lines_show_no_upstream_member_name_that_would_add_a_line(tmp_path, monkeypatch, tartan):
    """Member names show only [A-Za-z0-9._/-], so a line break cannot add a TOML line to pins/pins.toml."""
    monkeypatch.setattr(T, "scans", lambda path, n=T.LIDAR_SCANS: ([], ["x/a\n[lock]\nKEY = 1", "y/b\r\n# c"]))
    rc, s3, params, run_id = _job(tmp_path, monkeypatch, tartan, Store(_recording()), plan_pin=True)
    assert rc == 0, params
    text = s3.objects[(LAKE, L.run_prefix(J.STAGE, run_id) + "pins.txt")][0].decode()
    lines = [x for x in text.splitlines() if x.strip()]
    assert lines and all(x.startswith("#") or re.fullmatch(r'[A-Z0-9_]+ = "[0-9a-f]{64}"', x) for x in lines)
    assert "x/a??lock??KEY???1" in text


def test_the_plan_of_tartan_pins_any_recording_and_imports_only_pinned_ones(monkeypatch, capsys, tartan):
    s3, (source, licence) = Launcher(), _records()
    lake = RC.Boto3Store(LAKE, "us-east-2", client=s3)
    for kind, rec in (("sources", source), ("licences", licence)):
        dc.create(lake, kind, dc.canonical(rec))
    values = {
        ("datalake", "bucket"): LAKE,
        ("datalake", "restricted-bucket"): RESTRICTED,
        ("ingest", "dataset-import-job-queue"): "queue",
        ("ingest", "dataset-import-job-definition"): "jobdef",
    }
    monkeypatch.setattr(IM, "contract", lambda c, k, r, verb="get": values.get((c, k), ""))
    pins = {T.ACCOUNT_PIN: ACCOUNT, PIN: "a" * 64}
    monkeypatch.setattr(IM, "pin_value", lambda name: pins.get(name))
    loaded = IM.DA.get("tartan")
    monkeypatch.setattr(loaded, "origin_pins", {"account": T.ACCOUNT_PIN, REC: PIN})
    monkeypatch.setitem(type(loaded).scenes.__globals__, "SCENES", {REC: PIN})
    env = {**SETTINGS_ENV, "SOURCE": "tartan", "REGION": "us-east-2", "DRY_RUN": "1"}
    store = IM.DC.Store(LAKE, "us-east-2", client=s3)
    other = "meadows_2023-09-14-11-45-21"
    assert IM.main({**env, "PIN": "1", "SCENES": f"{REC},{other}"}, lambda service, region: s3, store) == 0
    out = capsys.readouterr().out
    assert "pin mode: each child reads every file of its scenes once" in out and "pins.txt" in out
    assert "scenes: 2 (--scenes) in 2 shards" in out and "target:" not in out
    assert IM.main({**env, "PIN": "1", "SCENES": "not-a-recording"}, lambda service, region: s3, store) == 2
    assert "are not in the origin" in capsys.readouterr().err
    assert IM.main({**env, "PIN": "1", "SCENES": REC, "NCORE": "1"}, lambda service, region: s3, store) == 2
    assert "--pin writes only pins.txt" in capsys.readouterr().err
    assert IM.main({**env, "SCENES": REC}, lambda service, region: s3, store) == 0
    out = capsys.readouterr().out
    assert f"target: s3://{RESTRICTED}/raw/source=tartan/drive_id=<drive>/<camera>.mp4" in out
    assert "attribution: TartanDrive 2.0" in out
    assert IM.main({**env, "SCENES": other}, lambda service, region: s3, store) == 2
    assert "are not in the origin" in capsys.readouterr().err


def _fetched(tmp_path, monkeypatch, tartan, n_frames: int = 40):
    up = Store(_recording(n_frames))
    monkeypatch.setattr(tartan, "store", lambda account: T.Store(account, opener=up))
    origin = O.Pinned({"account": ACCOUNT, REC: _sha(up)}, tartan.upstream)
    (f,) = tartan.fetch(origin, [A.Scene(REC)], tmp_path / "w")
    return f


def test_the_ncore_inputs_put_the_camera_on_the_rig_of_the_super_odom_poses(tmp_path, monkeypatch, tartan):
    """The trajectory is re-based to the first pose. An import of raw/ with -c anonymise=true needs blurred video."""
    import dataset_ncore as N

    f = _fetched(tmp_path, monkeypatch, tartan)
    frames = tartan.streams(f, [T.CAMERA])[T.CAMERA].frames
    doc = N.checks_doc(DID, "tartan", "r", "origin", {}, 4)
    args = tartan._ncore_inputs(f, frames, doc, {"camera_source": "origin"})
    t, Tw = args["t_us"], args["T_rig_world"]
    first, last = round(T0_S * 1e6), round(T0_S * 1e6) + 3_900_000
    assert t[0] <= first and t[-1] >= last and np.allclose(Tw[0], np.eye(4))
    assert 15 < Tw[-1][0, 3] < 25 and abs(Tw[-1][1, 3]) < 1e-6  # 5 m/s along x for about 4.2 s
    R = args["static"][T.CAMERA][:3, :3]
    assert R[0, 2] > 0.95 and R[2, 2] < -0.1  # optical z: forward, a little down
    assert R[1, 0] < -0.99  # optical x: to the right (minus y of the rig)
    intr = args["cameras"][T.CAMERA][0]
    assert intr["model"] == "ideal-pinhole" and intr["resolution"] == [16, 12]
    # the rig is on the ground: the poses and the camera move up by the lidar's height
    assert doc["conversion"]["rig_height_m"] == pytest.approx(RIG_H, abs=0.05) and args["lidars"] == {}
    assert args["static"][T.CAMERA][2, 3] == pytest.approx(RIG_H - 0.136 + 0.0, abs=0.12)
    assert not [w for w in doc["warnings"] if w.startswith("rig_height")]
    with pytest.raises(ValueError, match="anonymised_missing:camera_left"):
        tartan._ncore_inputs(
            f, frames, N.checks_doc(DID, "tartan", "r", "anonymised", {}, 4), {"camera_source": "anonymised"}
        )
    frames_late = tuple(fr._replace(t_ns=fr.t_ns + 10**10) for fr in frames)
    with pytest.raises(ValueError, match="window_outside_poses"):
        tartan._ncore_inputs(f, frames_late, N.checks_doc(DID, "tartan", "r", "origin", {}, 4), {})
    # poses that start after the first frame (the recording's own case: 3 ms): a warning, the writer drops it
    early = (frames[0]._replace(t_ns=frames[0].t_ns - 1_003_000_000),) + frames[1:]
    doc = N.checks_doc(DID, "tartan", "r", "origin", {}, 4)
    tartan._ncore_inputs(f, early, doc, {})
    assert "frames_outside_poses:1" in doc["warnings"]


@pytest.mark.parametrize(
    "case, why",
    [("tilted", "tilt:"), ("high", "3.5"), ("no scans", "no_scans"), ("pickle", "no_scans")],
)
def test_the_rig_height_is_used_only_on_level_ground_in_its_range(tmp_path, monkeypatch, tartan, case, why):
    """Scans that need pickle give no height either. The rig stays at the vehicle frame, with the reason in a
    warning."""
    import dataset_ncore as N

    lidar = {
        "tilted": _lidar(tilt_deg=9, extent=8),
        "high": _lidar(h=3.5),
        "no scans": _tar({"velodyne_0/readme.txt": b"x"}),
        "pickle": _tar({"velodyne_0/000000.npy": _pickled()}),
    }[case]
    up = Store(_recording(lidar=lidar))
    monkeypatch.setattr(tartan, "store", lambda account: T.Store(account, opener=up))
    (f,) = tartan.fetch(O.Pinned({"account": ACCOUNT, REC: _sha(up)}, tartan.upstream), [A.Scene(REC)], tmp_path / "w")
    frames = tartan.streams(f, [T.CAMERA])[T.CAMERA].frames
    doc = N.checks_doc(DID, "tartan", "r", "origin", {}, 4)
    args = tartan._ncore_inputs(f, frames, doc, {})
    assert doc["conversion"]["rig_height_m"] is None
    assert any(w.startswith("rig_height:unmeasured:") and why in w for w in doc["warnings"]), doc["warnings"]
    assert args["static"][T.CAMERA][2, 3] == pytest.approx(-0.14, abs=0.02)


ROWS_DEG = np.linspace(15, -25, 32)  # a made-up 32-laser spinning lidar


def _spin(i: int, h: float = RIG_H) -> np.ndarray:
    """A spinning lidar's scan of level ground h below or a 20 m sphere. Rows: x y z intensity."""
    rng = np.random.default_rng(i)
    el = np.radians(np.repeat(ROWS_DEG, 900) + rng.normal(0, 0.02, 32 * 900))
    az = np.tile(np.linspace(-np.pi, np.pi, 900, endpoint=False), 32)
    d = np.where(el < -0.02, h / np.sin(-np.minimum(el, -1e-3)), 20.0)
    d = np.minimum(d, 20.0)
    xyz = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)] * d[:, None]
    return np.c_[xyz, np.full(len(xyz), 40.0)].astype(np.float32)


def _lidar_stamped(n: int = 40) -> bytes:
    """A whole velodyne_0.tar of a LIDAR_SCENES recording: n scans at 10 Hz."""
    stamps = "".join(f"{T0_S + i * 0.1:.6f}\n" for i in range(n)).encode()
    return _tar({**{f"velodyne_0/{i:06d}.npy": _npy(_spin(i)) for i in range(n)}, "velodyne_0/timestamps.txt": stamps})


def test_the_lidar_model_finds_the_rows_of_a_spinning_lidar(tmp_path):
    """NCore's RowOffsetStructuredSpinningLidarModelParameters must accept the model. Each ray gets its own row."""
    tar = tmp_path / "v.tar"
    tar.write_bytes(_lidar_stamped(10))
    scans = T.lidar_scans(tar, tmp_path / "a")
    m = T.lidar_model(scans)
    rows = np.degrees(m["row_elevations_rad"])
    assert len(rows) == 32 and np.all(np.diff(rows) < 0) and np.allclose(rows, ROWS_DEG, atol=0.05)
    assert m["spinning_frequency_hz"] == pytest.approx(10.0) and m["spinning_direction"] == "cw" and m["fit"] > 0.95
    assert len(m["column_azimuths_rad"]) == T.LIDAR_COLUMNS
    xyz = T.scan_rays(scans[0][1], scans[0][0])[0]
    el = T.lidar_elements(xyz, m)
    assert el.dtype == np.uint16 and el.shape == (len(xyz), 2) and el[:, 1].max() < T.LIDAR_COLUMNS
    want = np.argmin(np.abs(np.degrees(T._elevations(xyz.astype(float)))[:, None] - rows[None, :]), axis=1)
    assert (el[:, 0] == want).all()
    nd = pytest.importorskip("ncore.data")
    nw = load_module("pai_ncore_write_tartan", ROOT / "scripts/ncore_write.py")
    p = nw.lidar_parameters({k: v for k, v in m.items() if k != "fit"})
    assert isinstance(p, nd.RowOffsetStructuredSpinningLidarModelParameters)


def test_the_lidar_model_refuses_points_of_no_fixed_rows(tmp_path):
    tar = tmp_path / "v.tar"
    stamps = "".join(f"{T0_S + i * 0.1:.6f}\n" for i in range(5)).encode()
    tar.write_bytes(_tar({**{f"v/{i:06d}.npy": _npy(_scan(i)) for i in range(5)}, "v/timestamps.txt": stamps}))
    with pytest.raises(ValueError, match="velodyne_0"):
        T.lidar_model(T.lidar_scans(tar, tmp_path / "b"))


def test_a_lidar_scene_reads_its_whole_lidar_tar_and_writes_its_scans(tmp_path, monkeypatch, tartan):
    """Every scan inside the poses goes in, without the vehicle's returns. T_sensor_rig shifts the lidar up by the rig
    height. Another recording keeps the prefix and no lidar."""
    import dataset_ncore as N

    monkeypatch.setattr(T, "LIDAR_SCENES", frozenset({REC}))
    up = Store(_recording(lidar=_lidar_stamped()))
    monkeypatch.setattr(tartan, "store", lambda account: T.Store(account, opener=up))
    origin = O.Pinned({"account": ACCOUNT, REC: _sha(up)}, tartan.upstream)
    (f,) = tartan.fetch(origin, [A.Scene(REC)], tmp_path / "w")
    assert not (Path(f.dir) / "scene.json").read_text().count('"problem": "the upstream')
    frames = tartan.streams(f, [T.CAMERA])[T.CAMERA].frames
    doc = N.checks_doc(DID, "tartan", "r", "origin", {}, 4)
    args = tartan._ncore_inputs(f, frames, doc, {"camera_source": "origin"})
    assert args["static"][T.LIDAR][2, 3] == pytest.approx(RIG_H, abs=0.05)
    scans = list(args["lidars"][T.LIDAR])
    assert len(scans) == len(args["lidar_us"]) == 40
    assert len(args["lidar_models"][T.LIDAR]["row_elevations_rad"]) == 32
    xyz, inten, t, start, end, elements = scans[0]
    assert elements.shape == (len(xyz), 2)
    assert xyz.dtype == np.float32 and len(xyz) == len(inten) == len(t) and start == end == round(T0_S * 1e6)
    assert (np.linalg.norm(xyz, axis=1) >= T.LIDAR_MIN_RANGE_M).all() and 0 <= inten.min() <= inten.max() <= 1
    assert "lidar" in doc["conversion"]
    # the ego box goes into the sequence meta, so AlpaSim needs no --wiz-extra vehicle box
    box = args["meta"]["vehicle-bbox"]
    assert box["dim"] == [3.13, 1.58, 1.94] and box["centroid"][2] == pytest.approx(0.97) and box["rot"] == [0, 0, 0]


def test_the_lidar_tar_wants_one_row_of_timestamps_per_scan(tmp_path):
    tar = tmp_path / "v.tar"
    tar.write_bytes(_lidar(n=3))  # timestamps.txt has one row for three scans
    with pytest.raises(ValueError, match="3 scans and 1 rows"):
        T.lidar_scans(tar, tmp_path / "a")
    tar.write_bytes(_tar({"velodyne_0/000000.npy": _npy(_scan(0))}))
    with pytest.raises(ValueError, match="no timestamps.txt"):
        T.lidar_scans(tar, tmp_path / "b")
    p = tmp_path / "bad.npy"
    p.write_bytes(_npy(np.zeros((4, 2))))
    with pytest.raises(ValueError, match="not rows of x, y, z"):
        T.scan_rays(p, 1)


def test_tartan_ncore_with_lidar_reads_back_and_passes(tmp_path, monkeypatch, tartan):
    """A LIDAR_SCENES recording through NCore's writer and read-back."""
    pytest.importorskip("ncore")
    monkeypatch.setattr(T, "LIDAR_SCENES", frozenset({REC}))
    up = Store(_recording(lidar=_lidar_stamped()))
    monkeypatch.setattr(tartan, "store", lambda account: T.Store(account, opener=up))
    (f,) = tartan.fetch(O.Pinned({"account": ACCOUNT, REC: _sha(up)}, tartan.upstream), [A.Scene(REC)], tmp_path / "w")
    got = tartan.to_ncore(f, tmp_path / "out", {"run": "r", "camera_source": "origin", "licence": {}})
    assert got["verdict"] == "PASS", got
    assert got["measured"]["lidar"]["scans"] == 40


def test_tartan_ncore_reads_back_and_passes_the_checks_after_conversion(tmp_path, monkeypatch, tartan):
    pytest.importorskip("ncore")
    f = _fetched(tmp_path, monkeypatch, tartan)
    got = tartan.to_ncore(f, tmp_path / "out", {"run": "r", "camera_source": "origin", "licence": {}})
    assert got["verdict"] == "PASS", got
    assert (tmp_path / "out/checks/checks.json").is_file() and got["measured"]["ego_pose"]["rate_hz"] == 20.0


@pytest.mark.parametrize("folder", ["", "./", "left/", "a/b/"])
def test_the_camera_tar_takes_its_images_in_any_one_folder(tmp_path, folder):
    """The provider's exports put the images at the top or in a folder of any name. A refusal gives the tar's
    layout."""
    objects = _recording(folder=folder)
    tar = tmp_path / "c.tar"
    tar.write_bytes(objects[f"kitti/all_topics/{REC}/image_left_color.tar"])
    got = T.camera_frames(tar, tmp_path / "out")
    assert len(got) == 40 and got[0][0] == round(T0_S * 1e6) and all(Path(p).is_file() for _, p in got)
    two = {"x/000000.png": _png(0), "y/000001.png": _png(1), "x/timestamps.txt": b"1.0\n2.0\n"}
    tar.write_bytes(_tar(two))
    with pytest.raises(ValueError, match="want the images in one folder"):
        T.camera_frames(tar, tmp_path / "two")
    tar.write_bytes(_tar({"x/000000.png": _png(0), "readme.txt": b"hi"}))
    with pytest.raises(ValueError, match=r"no timestamps.txt beside its images \(2 files: 1 images in \['x'\]"):
        T.camera_frames(tar, tmp_path / "none")


def test_the_adapter_refuses_the_frame_intervals_that_qc_refuses():
    qc = load_module("pai_qc_tartan", ROOT / "containers/quality_check/qc.py")
    assert (T.QC_FRAMES, T.QC_GAP_FACTOR) == (qc.SAMPLE_FRAMES, qc.MAX_TS_GAP_FACTOR)


def test_the_recordings_have_pin_names_and_the_store_only_fixed_keys():
    """The job never lists the store, so a key comes only from a name of RECORDINGS."""
    names = [T.pin_name(r) for r in T.RECORDINGS]
    assert len(set(names)) == len(T.RECORDINGS) == 54 and all(re.fullmatch(r"TARTAN_[A-Z0-9_]+", n) for n in names)
    assert all(k.startswith(("bags/" + REC + "/", "kitti/all_topics/" + REC + "/")) for k in T.keys(REC))
    for bad in ("../x", "gupta_2023-09-14-10-47-09", f"{REC}/../.."):
        with pytest.raises(ValueError):
            T.keys(bad)
    with pytest.raises(ValueError):
        T.url("AUTH_x", "k")
    assert len(T.SCENES) <= T.MAX_SCENES

"""The Boreas adapter of pai data import, offline: a made-up sequence on an in-memory bucket (docs/design/datasets.md
D2, D3, D14)."""

import contextlib
import hashlib
import io
import json

import pytest
import yaml

from helpers import ROOT, SETTINGS_ENV, load_module
from test_dataset_import import (
    LAKE,
    RESTRICTED,
    IM,
    J,
    L,
    Launcher,
    O,
    RC,
    S3Error,
    A,
    _plan_run,
    _run,
    _setup,
    dc,
)

import adapter_boreas as B  # test_dataset_import puts containers/dataset_import on sys.path

SEQ, SCENE = "boreas-2020-01-01-00-00", "2020-01-01-00-00-t0002"
NAME = SEQ.removeprefix("boreas-")  # the sequence's key in the release index
T0_US = 1_577_836_800_000_000
AS_OF = "2026-01-01T00:00:00Z"
OLD, NEW = "2021-01-01T00:00:00+00:00", "2030-01-01T00:00:00+00:00"  # before and after AS_OF
DID = A.drive_id("boreas", SCENE)


def _png(n: int, mode: str = "RGB", fmt: str = "PNG") -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new(mode, (16, 12), (n * 7 % 256, 0, 0) if mode == "RGB" else n).save(buf, format=fmt)
    return buf.getvalue()


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


class Upstream:
    """s3://boreas in memory: each key's versions, newest first ([version ID, bytes, LastModified, delete marker])."""

    PAGE = 7

    def __init__(self):
        self.keys, self.serve, self.n, self.vanish = {}, {}, 0, set()

    def put(self, key: str, data: bytes = b"", at: str = OLD, deleted: bool = False) -> None:
        self.n += 1
        self.keys.setdefault(key, []).insert(0, [f"v{self.n}", data, at, deleted])

    def list_object_versions(self, Bucket, Prefix="", KeyMarker="", VersionIdMarker="", Delimiter=None, **_):
        assert Bucket == B.BUCKET
        # on the first page only: the folder listings of these tests fit in one
        under = [k[len(Prefix) :] for k in self.keys if k.startswith(Prefix)] if Delimiter and not KeyMarker else []
        folders = sorted({Prefix + k.split(Delimiter)[0] + Delimiter for k in under if Delimiter in k})
        es = [
            (k, *v)
            for k in sorted(self.keys)
            if k.startswith(Prefix) and not (Delimiter and Delimiter in k[len(Prefix) :])
            for v in self.keys[k]
        ]
        if KeyMarker:
            start = (
                next(n + 1 for n, e in enumerate(es) if e[:2] == (KeyMarker, VersionIdMarker))
                if VersionIdMarker
                else next((n for n, e in enumerate(es) if e[0] > KeyMarker), len(es))
            )
            es = es[start:]
        page = es[: self.PAGE]
        r = {
            "Versions": [
                {"Key": k, "VersionId": v, "Size": len(d), "ETag": f'"{_md5(d)}"', "LastModified": at}
                for k, v, d, at, gone in page
                if not gone
            ],
            "DeleteMarkers": [{"Key": k, "VersionId": v, "LastModified": at} for k, v, _, at, gone in page if gone],
            "CommonPrefixes": [{"Prefix": p} for p in folders],
            "IsTruncated": len(es) > self.PAGE,
        }
        if r["IsTruncated"]:
            r["NextKeyMarker"], r["NextVersionIdMarker"] = page[-1][0], page[-1][1]
        return r

    def get_object(self, Bucket, Key, VersionId, IfMatch=None, **_):
        got = next((v for v in self.keys.get(Key, ()) if v[0] == VersionId and not v[3]), None)
        if Key in self.vanish:  # listed, but GetObject no longer has it
            got = None
        if got is None:
            raise S3Error("NoSuchVersion")
        if IfMatch != f'"{_md5(got[1])}"':
            raise S3Error("PreconditionFailed")
        return {"Body": io.BytesIO(self.serve.get(Key, got[1]))}


def _sequence(frames=range(60), extra=None) -> Upstream:
    """Camera PNGs at 10 Hz from T0_US with one near-duplicate at +2.5 s. Frame 25 has a newer version and frame 30 a
    delete marker after AS_OF. Beside it, a calibration recording that is not a sequence."""
    up = Upstream()
    for n in frames:
        up.put(f"{SEQ}/camera/{T0_US + n * 100_000:016d}.png", (extra or {}).get(n, _png(n)))
    up.put(f"{SEQ}/camera/{T0_US + 2_500_006:016d}.png", _png(99))
    up.put(f"{SEQ}/camera/{T0_US + 25 * 100_000:016d}.png", _png(98), at=NEW)
    up.put(f"{SEQ}/camera/{T0_US + 30 * 100_000:016d}.png", at=NEW, deleted=True)
    for t in (1_000_000, 2_050_000, 4_950_000, 5_050_000, 5_200_000):
        up.put(f"{SEQ}/lidar/{T0_US + t:016d}.bin", bytes(24))
    for name in (*B.CALIB, ".T_radar_lidar.txt.swp", "additional_calib/x.txt"):
        up.put(f"{SEQ}/calib/{name}", name.encode())
    for name in ("gps_post_process.csv", "lsync_params.obj", "raw_logs/default.000"):
        up.put(f"{SEQ}/applanix/{name}", name.encode())
    up.put(f"{SEQ}/video.mp4", b"not read")
    up.put(f"{SEQ}-cam-lidar-calib/camera/{T0_US:016d}.png", _png(1))
    return up


def _index(up: Upstream) -> dict:
    """As the index helper prints it."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert B.main(["index", "--as-of", AS_OF], s3=up) == 0
    return json.loads(out.getvalue())


@pytest.fixture
def boreas(monkeypatch):
    """3 s windows and frames of 16 x 12."""
    monkeypatch.setattr(B, "WINDOW_S", 3)
    monkeypatch.setattr(B, "SIZE", (16, 12))
    return B.ADAPTER


def _records() -> tuple:
    doc = yaml.safe_load((ROOT / "containers/dataset_import/boreas.records.example.yaml").read_text())
    return doc["sources"][0], doc["licences"][0]


def _job(
    tmp_path, monkeypatch, adapter, up: Upstream, scene: str = SCENE, s3=None, ncore=False, env=None, index=None
) -> tuple:
    """One import of a scene with the example's records. index: default the index helper's of up. s3: one more run on
    an earlier import's buckets. env: more job variables. Returns (exit code, buckets, run.json params)."""
    monkeypatch.setattr(adapter, "upstream_client", lambda: up)
    source, licence = _records()
    plan = {"ncore": ncore, "cameras": (B.CAMERA,)}
    if s3 is None:
        index = index or _index(up)
        (tmp_path / B.INDEX).write_text(json.dumps(index))
        pins = {B.AS_OF_PIN: AS_OF, B.INDEX_PIN: O.index_sha256(index)}
        s3, job_env, run_id, path = _setup(tmp_path, licence, {}, source, scene, pins, **plan)
    else:
        job_env, run_id = _plan_run(s3, source, licence, scene, **plan)
        path = tmp_path / "pins.env"
    rc = _run(s3, {**job_env, **(env or {})}, path, adapter)
    return rc, s3, s3.json(LAKE, L.run_prefix(J.STAGE, run_id) + "run.json")["params"]


def test_boreas_imports_a_window_of_the_release_through_raw_with_the_records_of_an_own_upload(
    tmp_path, monkeypatch, boreas
):
    """Each frame is the newest version from before AS_OF, so a later version or delete marker changes nothing. The
    drive record carries the licence texts for split's sidecars."""
    up = _sequence()
    index = _index(up)
    seq_doc = B.sequence_manifest(up, SEQ, AS_OF)
    assert index["scenes"] == {NAME: B.index_entry(seq_doc)} and index["_comment"] == B.INDEX_COMMENT
    doc = B.window_manifest(seq_doc, SCENE)
    keys = [e["key"].split("/", 1)[1] for e in doc["files"]]
    cams = [k for k in keys if k.startswith("camera/")]
    assert len(cams) == 31 and cams[0] == f"camera/{T0_US + 2_000_000:016d}.png"
    assert [k for k in keys if not k.startswith("camera/")] == [
        "applanix/gps_post_process.csv",
        *(f"calib/{n}" for n in B.CALIB),
        *(f"lidar/{T0_US + t:016d}.bin" for t in (2_050_000, 4_950_000, 5_050_000)),
    ]
    old = up.keys[f"{SEQ}/camera/{T0_US + 2_500_000:016d}.png"][-1][0]
    assert next(e for e in doc["files"] if e["key"].endswith(f"{T0_US + 2_500_000:016d}.png"))["version_id"] == old
    rc, s3, params = _job(tmp_path, monkeypatch, boreas, up)
    assert rc == 0, params
    raw = L.drive_prefix("raw", "boreas", DID)
    assert s3.keys(RESTRICTED, raw) == [raw + "camera_front.mp4", raw + "upload.json"] and not s3.keys(LAKE, "clips/")
    mp4 = s3.objects[(RESTRICTED, raw + "camera_front.mp4")][0]
    assert mp4.count(b".png") == 30 and b"000006.png" not in mp4  # the near-duplicate after frame 2.5 s is dropped
    assert s3.json(RESTRICTED, raw + "upload.json")["units"] == [
        {"path": "camera_front.mp4", "t_start_ns": 0, "t_end_ns": 3_000_000_000}
    ]
    drive = s3.json(LAKE, L.drive_key(DID))
    _, licence = _records()
    assert (drive["kind"], drive["cameras"], drive["pii"], drive["date"]) == (
        "video",
        ["camera_front"],
        "unredacted",
        "2020-01-01",
    )
    assert (drive["licence"]["attribution"], drive["licence"]["notice"]) == (licence["attribution"], licence["notice"])
    assert drive["measured"]["cameras"]["camera_front"]["frames"] == 30
    read = {r["uri"].split("/", 4)[-1]: r for r in params["read"]}
    assert sorted(read) == cams and read[cams[5]]["version_id"] == old
    assert read[cams[0]]["sha256"] == hashlib.sha256(_png(20)).hexdigest()
    sha = index["scenes"][NAME]["manifest_sha256"]
    assert params["revision"] == {"as_of": AS_OF, "index": O.index_sha256(index), NAME: sha}
    assert params["origin"] == "fetched" and params["manifests"] == {SCENE: B.manifest_sha256(doc)}


WINDOWS = {
    "no sequence": "2020-01-01-00-01-t0002",
    "past the end": "2020-01-01-00-00-t0009",
    "cut by the end": "2020-01-01-00-00-t0004",
}


@pytest.mark.parametrize(
    "case",
    [
        "version deleted",
        "version gone",
        "other bytes",
        "grey PNG",
        "JPEG",
        "gap",
        "no sequence",
        "past the end",
        "cut by the end",
    ],
)
def test_boreas_writes_nothing_of_a_scene_whose_files_are_not_the_ones_of_the_release(
    tmp_path, monkeypatch, boreas, case
):
    """run.json records the scene's manifest sha256 only when the fetch took its files."""
    extra = {23: _png(23, mode="L"), 24: _png(24, fmt="JPEG")}
    up = _sequence(
        frames=[n for n in range(60) if not 21 <= n <= 28] if case == "gap" else range(60),
        extra={k: v for k, v in extra.items() if case == {23: "grey PNG", 24: "JPEG"}.get(k)},
    )
    index = _index(up)
    if case == "version deleted":  # it leaves the listing, which changes the manifest sha256
        del up.keys[f"{SEQ}/camera/{T0_US + 3_300_000:016d}.png"]
    if case == "version gone":
        up.vanish.add(f"{SEQ}/camera/{T0_US + 2_500_000:016d}.png")
    if case == "other bytes":
        up.serve[f"{SEQ}/camera/{T0_US + 2_200_000:016d}.png"] = _png(77)
    scene = WINDOWS.get(case, SCENE)
    rc, s3, params = _job(tmp_path, monkeypatch, boreas, up, scene, index=index)
    assert rc == 1 and not s3.keys(LAKE, "catalog/drives/") and not s3.keys(RESTRICTED, "raw/")
    fetched = case in ("grey PNG", "JPEG", "gap")  # refused by streams(), after a fetch without a problem
    assert bool(params.get("manifests")) == fetched
    assert {
        "version deleted": "are not the ones of the release index (manifest sha256",
        "version gone": "the pinned version is not there (NoSuchVersion)",
        "other bytes": "not the pinned ones (size or ETag)",
        "grey PNG": "frame 3 of camera/: not an 8-bit RGB PNG",
        "JPEG": "frame 4 of camera/: not a PNG",
        "gap": "QC refuses an interval",
        "no sequence": "not in the release index",
        "past the end": "ends after the sequence's last camera frame",
        "cut by the end": "ends after the sequence's last camera frame",
    }[case] in params["failed"][scene]


def test_a_window_that_ends_at_the_sequences_last_frame_imports_and_a_file_that_is_no_frame_extends_nothing(
    tmp_path, monkeypatch, boreas
):
    """The frames run to 5.9 s, so the window from 3 s ends one frame interval after the last frame."""
    up = _sequence()
    up.put(f"{SEQ}/camera/timestamps.txt", b"not a frame")
    rc, s3, params = _job(tmp_path, monkeypatch, boreas, up, "2020-01-01-00-00-t0003")
    assert rc == 0, params
    cut = "2020-01-01-00-00-t0004"
    rc, _, params = _job(tmp_path, monkeypatch, boreas, up, cut, s3=s3)
    assert rc == 1 and "ends after the sequence's last camera frame" in params["failed"][cut]
    index = _index(up)["scenes"]
    assert B.index_problem(index, "2020-01-01-00-00-t0003") == ""
    assert "ends after the sequence's last camera frame" in B.index_problem(index, cut)


def test_the_adapter_refuses_the_frame_intervals_that_qc_refuses():
    qc = load_module("pai_qc_boreas", ROOT / "containers/quality_check/qc.py")
    assert (B.QC_FRAMES, B.QC_GAP_FACTOR) == (qc.SAMPLE_FRAMES, qc.MAX_TS_GAP_FACTOR)


def test_a_multipart_etag_is_the_md5_of_the_md5s_of_its_parts(monkeypatch):
    monkeypatch.setattr(O, "PART", 4)
    data = b"0123456789"
    parts = b"".join(hashlib.md5(data[i : i + 4], usedforsecurity=False).digest() for i in (0, 4, 8))
    origin = O.Pinned({}, B.UPSTREAM)

    def read(etag, size):
        with origin.verify_etag("s3://boreas/k", io.BytesIO(data), f'"{etag}"', size, "v1") as f:
            f.read(3)

    read(f"{_md5(parts)}-3", 10)
    read(_md5(data), 10)
    for etag, size in ((f"{_md5(parts)}-2", 10), (_md5(data), 11)):
        with pytest.raises(O.Refused):
            read(etag, size)
    assert (
        origin.read
        == [{"uri": "s3://boreas/k", "bytes": 10, "sha256": hashlib.sha256(data).hexdigest(), "version_id": "v1"}] * 2
    )


IMPORTED = (  # windows with drives in the data lake: whole in the index, so their drive IDs stay
    "2021-06-03-16-00-t0100",
    "2021-11-06-18-55-t0200",
    "2022-08-05-12-59-t0060",
)


def test_the_release_index_holds_each_example_and_imported_window_whole():
    P = load_module("pins_boreas", ROOT / "stacks/pins.py")
    assert B.ADAPTER.origin_pins == {"as_of": B.AS_OF_PIN, "index": B.INDEX_PIN} and B.ADAPTER.index == B.INDEX
    doc = json.loads((ROOT / "pins/datasets" / B.INDEX).read_text())
    assert O.index_sha256(doc) == P.value(B.INDEX_PIN)
    assert {s: B.index_problem(doc["scenes"], s) for s in (*B.EXAMPLES, *IMPORTED)} == dict.fromkeys(
        (*B.EXAMPLES, *IMPORTED), ""
    )


def test_the_plan_of_boreas_takes_any_window_of_the_release_and_names_the_raw_route(monkeypatch, capsys):
    """--scenes takes any whole window of an indexed sequence, not only EXAMPLES. With -c anonymise=true, --ncore waits
    for each scene's blurred video."""
    s3, (source, licence) = Launcher(), _records()
    lake = RC.Boto3Store(LAKE, "us-east-2", client=s3)
    for kind, rec in (("sources", source), ("licences", licence)):
        dc.create(lake, kind, dc.canonical(rec))
    values = {
        ("datalake", "bucket"): LAKE,
        ("datalake", "restricted-bucket"): RESTRICTED,
        ("artifacts", "bucket"): "arts",
        ("ingest", "dataset-import-job-queue"): "queue",
        ("ingest", "dataset-import-job-definition"): "jobdef",
    }
    monkeypatch.setattr(IM, "contract", lambda c, k, r, verb="get": values.get((c, k), ""))
    env = {
        **SETTINGS_ENV,
        "SOURCE": "boreas",
        "SCENES": "2021-09-02-11-42-t0460",
        "REGION": "us-east-2",
        "DRY_RUN": "1",
    }
    store = IM.DC.Store(LAKE, "us-east-2", client=s3)
    assert IM.main(env, lambda service, region: s3, store) == 0
    out = capsys.readouterr().out
    assert f"origin: fetched {B.UPSTREAM} (pinned: {B.AS_OF_PIN}=" in out and "MANIFEST_SHA256" not in out
    assert f"target: s3://{RESTRICTED}/raw/source=boreas/drive_id=<drive>/<camera>.mp4" in out
    assert "boreas-2021-09-02-11-42-t0460" in out and "attribution: Boreas dataset" in out
    index = json.loads((ROOT / "pins/datasets" / B.INDEX).read_text())["scenes"]
    assert f"index: pins/datasets/{B.INDEX}: {len(index)} sequences" in out
    assert "2021-09-02-11-42-t0100" not in B.EXAMPLES
    assert IM.main({**env, "SCENES": "2021-09-02-11-42-t0100"}, lambda service, region: s3, store) == 0
    assert "boreas-2021-09-02-11-42-t0100" in capsys.readouterr().out
    assert IM.main({**env, "SCENES": "2021-09-02-11-42-t460"}, lambda service, region: s3, store) == 2
    assert "matches" in capsys.readouterr().err
    assert "2020-01-01-00-00" not in index
    for scene, why in (
        ("2020-01-01-00-00-t0000", "not in the release index"),
        ("2021-09-02-11-42-t9999", "the window ends after the sequence's last camera frame"),
    ):
        assert IM.main({**env, "SCENES": scene}, lambda service, region: s3, store) == 2
        assert why in capsys.readouterr().err
    assert IM.main({**{k: v for k, v in env.items() if k != "SCENES"}, "LIMIT": "2"}, lambda s, r: s3, store) == 0
    out = capsys.readouterr().out
    assert (
        all(A.drive_id("boreas", s) in out for s in B.EXAMPLES[:2]) and A.drive_id("boreas", B.EXAMPLES[2]) not in out
    )
    two = B.EXAMPLES[:2]  # one shard, two sequences
    assert IM.main({**env, "SCENES": ",".join(two), "DRY_RUN": ""}, lambda service, region: s3, store) == 0
    ids = next(e["value"] for e in s3.submits[0]["containerOverrides"]["environment"] if e["name"] == "IMPORT_RUN_IDS")
    plan = s3.json(LAKE, L.run_prefix(J.STAGE, ids) + "plan.json")
    P = load_module("pins_boreas_plan", ROOT / "stacks/pins.py")
    assert plan["revision"] == {
        "as_of": P.value(B.AS_OF_PIN),
        "index": P.value(B.INDEX_PIN),
        **{s[:16]: index[s[:16]]["manifest_sha256"] for s in two},
    }
    assert IM.main({**env, "NCORE": "1"}, lambda service, region: s3, store) == 0
    out, did = capsys.readouterr().out, "boreas-2021-09-02-11-42-t0460"
    assert (
        "ncore: s3://arts/ncore/source=boreas/drive_id=<drive>/run_id=<run>/ (unredacted; checks last); camera "
        "frames: the origin's frames (unblurred: [stages.anonymise] enabled = false)" in out
    )
    assert (
        f"then: {IM.CLI} launch nurec --region us-east-2 --dataset-s3 s3://arts/ncore/source=boreas/drive_id="
        "<drive>/run_id=<run>/sequence/" in out
    )
    anon = IM.runpy.run_path(str(ROOT / "bin/lib/anonymise_setup.py"))
    for f in anon["FILES"]:
        s3.put_object(LAKE, anon["PREFIX"] + f, b"model")
    values[("ingest", "anonymise-job-queue")] = "anon"
    assert IM.main({**env, "NCORE": "1"}, lambda service, region: s3, store) == 2
    assert f"which 1 of 1 scenes lack, first {did}: import them without --ncore" in capsys.readouterr().err
    key = J.blurred_key(L, "boreas", did, B.CAMERA) + ".anon.json"
    s3.put_object(
        LAKE,
        key,
        json.dumps(
            {
                "verdict": "PASS",
                "original": {"uri": f"s3://{RESTRICTED}/{L.payload_key('raw', 'boreas', did, 'camera_front.mp4')}"},
            }
        ).encode(),
    )
    assert IM.main({**env, "NCORE": "1"}, lambda service, region: s3, store) == 0
    assert "camera frames: the anonymise job's blurred video of each camera" in capsys.readouterr().out
    real = IM.pin_value
    monkeypatch.setattr(IM, "pin_value", lambda name: None if name == B.AS_OF_PIN else real(name))
    assert IM.main(env, lambda service, region: s3, store) == 2
    assert f"no value of the pin {B.AS_OF_PIN}" in capsys.readouterr().err


# --- NCore (V4) (--ncore): a made-up drive with its calib, poses and lidar -------------------------------------------
H, SPEED = 2.0, 10.0  # the Applanix origin's height (m) over the ground, east at 10 m/s
P_CAMERA = "10 0 8 0\n0 10 5 0\n0 0 1 0\n0 0 0 1\n"  # a rectified pinhole of the frames' top 10 rows


def _rig_geometry():
    """(T_applanix_lidar, T_lidar_rig, T_camera_rig) with the rig on the ground. T_sensor_rig: sensor -> rig."""
    import numpy as np

    c = np.cos(np.pi / 4)
    T_applanix_lidar = np.array([[c, -c, 0, 0], [c, c, 0, 0], [0, 0, 1, 0.13], [0, 0, 0, 1]])
    T_rig_applanix = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, H], [0, 0, 0, 1.0]])
    T_camera_rig = np.array([[0, 0, 1, 0.6], [-1, 0, 0, 0], [0, -1, 0, H - 0.1], [0, 0, 0, 1.0]])
    return T_applanix_lidar, T_rig_applanix @ T_applanix_lidar, T_camera_rig


def _scan(T_lidar_rig, n: int) -> bytes:
    """A ground ring, a wall and one return of the car itself, as float32 rows x, y, z, intensity, laser, t."""
    import numpy as np

    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    r = np.linspace(3, 19, 48)
    ground = np.column_stack([r * np.cos(a), r * np.sin(a), np.zeros(48), np.ones(48)])
    wall = np.column_stack([np.full(8, 12.0), np.linspace(-4, 4, 8), np.full(8, 1.5), np.ones(8)])
    pts = (np.linalg.inv(T_lidar_rig) @ np.vstack([ground, wall]).T).T[:, :3]
    pts = np.vstack([pts, [[1.0, 0.0, 0.0]]])
    k = len(pts)
    rows = np.column_stack([pts, np.full(k, (n * 9) % 256), np.arange(k) % 128, np.linspace(-0.049, 0.049, k)])
    return rows.astype("<f4").tobytes()


def _poses_csv(t0_s: float, seconds: float) -> bytes:
    """200 Hz from 1 s before the first frame, heading east (pi / 2)."""
    import math

    lines = [",".join(B.POSES_HEADER)]
    for k in range(round(seconds * 200)):
        dt = k * 0.005 - 1.0
        lines.append(f"{t0_s + dt:.6f},{SPEED * dt:.6f},0,{H},{SPEED},0,0,0,0,{math.pi / 2},0,0,0,0,0,0,0.76,-1.38")
    return ("\n".join(lines) + "\n").encode()


def _drive() -> Upstream:
    """With real calib, poses and lidar scans at 10 Hz around the window."""
    up = _sequence()
    for k in [k for k in up.keys if "/lidar/" in k or "/calib/" in k or k.endswith("gps_post_process.csv")]:
        del up.keys[k]
    T_applanix_lidar, T_lidar_rig, T_camera_rig = _rig_geometry()
    up.put(f"{SEQ}/calib/P_camera.txt", P_CAMERA.encode())
    up.put(
        f"{SEQ}/calib/T_applanix_lidar.txt",
        "\n".join(" ".join(f"{v:.18e}" for v in row) for row in T_applanix_lidar).encode(),
    )
    import numpy as np

    T_camera_lidar = np.linalg.inv(T_camera_rig) @ T_lidar_rig
    up.put(
        f"{SEQ}/calib/T_camera_lidar.txt",
        "\n".join(
            "\t\t".join(f"{v:.12g}" for v in row[:2]) + "\t" + "\t".join(f"{v:.12g}" for v in row[2:])
            for row in T_camera_lidar
        ).encode(),
    )
    up.put(f"{SEQ}/applanix/gps_post_process.csv", _poses_csv(T0_US / 1e6, 8.0))
    for n in range(32):
        up.put(f"{SEQ}/lidar/{T0_US + 1_950_000 + n * 100_000:016d}.bin", _scan(T_lidar_rig, n))
    return up


def _blurred_video(path, n_frames: int) -> None:
    """The anonymise job's video: 100 ms steps and one closing frame, in a colour that no PNG frame has."""
    from fractions import Fraction

    import av
    from PIL import Image

    with av.open(str(path), "w", format="mp4") as c:
        st = c.add_stream("mpeg4", rate=10)
        st.width, st.height, st.pix_fmt = 16, 12, "yuv420p"
        st.codec_context.time_base = Fraction(1, 1000)
        for k in range(n_frames + 1):
            f = av.VideoFrame.from_image(Image.new("RGB", (16, 12), (0, 200, 0)))
            f.pts, f.time_base = k * 100, Fraction(1, 1000)
            for p in st.encode(f):
                c.mux(p)
        for p in st.encode():
            c.mux(p)


@pytest.mark.parametrize("camera_source", ["origin", "anonymised"])
def test_boreas_ncore_reads_back_with_its_rig_and_passes_the_checks_after_conversion(
    tmp_path, monkeypatch, boreas, camera_source
):
    """Needs nvidia-ncore and CPU torch. The rig's x is along the drive, its origin on the ground at the height measured
    on the lidar. With -c anonymise=true and no blurred video the scene fails and nothing of the sequence is written
    (multi-sensor-ingest.md D8, D9)."""
    pytest.importorskip("ncore")
    pytest.importorskip("torch")
    import numpy as np
    from ncore.data import OpenCVPinholeCameraModelParameters
    from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4

    monkeypatch.setattr(B, "HOOD_ROW", 10)
    up, s3, env = _drive(), None, {"IMPORT_CAMERA_SOURCE": camera_source}
    if camera_source == "anonymised":  # the anonymise job blurs raw/ after the first import
        rc, s3, _ = _job(tmp_path, monkeypatch, boreas, up)
        assert rc == 0
        rc, _, params = _job(tmp_path, monkeypatch, boreas, up, s3=s3, ncore=True, env=env)
        assert rc == 1 and params["failed"][SCENE] == "ncore:anonymised_missing:camera_front"
        assert not s3.keys("arts", "ncore/")
        key = J.blurred_key(L, "boreas", DID, B.CAMERA)
        _blurred_video(tmp_path / "blurred.mp4", 30)
        s3.put_object(LAKE, key, (tmp_path / "blurred.mp4").read_bytes())
        s3.put_object(
            LAKE,
            key + ".anon.json",
            json.dumps(
                {
                    "verdict": "PASS",
                    "original": {"uri": f"s3://{RESTRICTED}/{L.payload_key('raw', 'boreas', DID, 'camera_front.mp4')}"},
                }
            ).encode(),
        )
    rc, s3, params = _job(tmp_path, monkeypatch, boreas, up, s3=s3, ncore=True, env=env)
    assert rc == 0, params
    prefix = next(k for k in s3.keys("arts", "ncore/") if k.endswith("checks/checks.json"))[
        : -len("checks/checks.json")
    ]
    puts = [k for b, k, _ in s3.puts if b == "arts"]
    assert puts[-1] == prefix + "checks/checks.json" and prefix.startswith(f"ncore/source=boreas/drive_id={DID}/")
    assert {t for b, _, t in s3.puts if b == "arts"} == {"pai-pii=unredacted"}
    for k in s3.keys("arts", prefix):
        (tmp_path / "copy" / k[len(prefix) :]).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "copy" / k[len(prefix) :]).write_bytes(s3.objects[("arts", k)][0])
    checks = json.loads((tmp_path / "copy/checks/checks.json").read_text())
    seq = f"{DID}_t0_d3"
    assert (checks["verdict"], checks["sequence_id"], checks["camera_source"]) == ("PASS", seq, camera_source)
    assert checks["conversion"]["rig_height_m"] == H and checks["licence"]["licence_record"] == "boreas-l001"
    if camera_source == "anonymised":
        assert "EgoBlur" in checks["licence"]["modification"]
    loader = SequenceLoaderV4(SequenceComponentGroupsReader([tmp_path / "copy/sequence" / f"{seq}.json"]))
    assert (loader.camera_ids, loader.lidar_ids) == ([B.CAMERA], [B.LIDAR])
    cam, lidar = loader.get_camera_sensor(B.CAMERA), loader.get_lidar_sensor(B.LIDAR)
    assert cam.frames_count == 30 and lidar.frames_count == checks["sensors"][B.LIDAR]["written"] >= 28
    model = lidar.model_parameters  # NuRec's NCore source needs it. One row per elevation.
    assert (model.n_rows, model.n_columns) == (52, B.LIDAR_COLUMNS) and model.spinning_frequency_hz == pytest.approx(10)
    assert checks["conversion"]["lidar_model"]["rows"] == 52 and checks["conversion"]["lidar_model"]["row_fit"] == 1.0
    params_cam = cam.model_parameters
    # zero coefficients: the same projection as an ideal pinhole
    assert isinstance(params_cam, OpenCVPinholeCameraModelParameters)
    assert not any(
        np.asarray(getattr(params_cam, k)).any() for k in ("radial_coeffs", "tangential_coeffs", "thin_prism_coeffs")
    )
    np.testing.assert_allclose(params_cam.resolution, [16, 10])
    np.testing.assert_allclose(params_cam.principal_point, [8.5, 5.5])
    T_applanix_lidar, T_lidar_rig, T_camera_rig = _rig_geometry()
    at = np.array([0], np.uint64)
    got_cam = loader.pose_graph.evaluate_poses(B.CAMERA, "rig", at)[0]
    got_lidar = loader.pose_graph.evaluate_poses(B.LIDAR, "rig", at)[0]
    np.testing.assert_allclose(got_cam, T_camera_rig, atol=1e-5)
    np.testing.assert_allclose(got_lidar, T_lidar_rig, atol=1e-5)
    np.testing.assert_allclose(np.linalg.inv(got_cam) @ got_lidar, np.linalg.inv(T_camera_rig) @ T_lidar_rig, atol=1e-5)
    start, end = checks["window"]["t_start_ns"] // 1000, checks["window"]["t_end_ns"] // 1000
    ends = np.array([T0_US + 2_000_000 + start, T0_US + 2_000_000 + end], np.uint64)
    T = loader.pose_graph.evaluate_poses("rig", "world", ends)
    np.testing.assert_allclose(T[1][:3, 3], [SPEED * (end - start) / 1e6, 0, 0], atol=1e-3)
    for i in (0, lidar.frames_count - 1):
        s, e = lidar.frames_timestamps_us[i]
        t = lidar.get_frame_ray_bundle_timestamp_us(i)
        assert s <= t.min() and t.max() <= e and len(t) == 56  # the car's own return is left out
    rgb = np.asarray(cam.get_frame_image(0).convert("RGB"), float).mean(axis=(0, 1))
    assert (rgb[1] > rgb[0]) == (camera_source == "anonymised")  # the blurred video's frames, else the PNGs
    facts = params["profile"]["drives"][DID]
    assert facts["ego_pose"]["rate_hz"] == 200 and facts["ego_pose"]["largest_gap_s"] == 0.005
    assert facts["trajectory"] == {"rate_hz": 200, "horizon_s": 2.995} and facts["distance_m"] == pytest.approx(
        29.95, abs=0.1
    )
    assert facts["lidar"] == {"scans": 30, "rate_hz": 10.0} and facts["checks"]["ncore"]["verdict"] == "PASS"


def _alpha_prime(path, t_us: int, seed: int, flat: bool = False) -> None:
    """128 lasers 0.1 deg apart in an interleaved order, one clockwise turn in 0.1 s. flat: no fixed elevations."""
    import numpy as np

    rng = np.random.default_rng(seed)
    n = 128 * 90
    laser = np.tile(np.r_[np.arange(0, 128, 2), np.arange(1, 128, 2)], 90)
    el = np.radians(rng.uniform(-15, 15, n) if flat else (laser - 63.5) * 0.1 + rng.normal(0, 0.01, n))
    t = np.linspace(-0.049, 0.049, n)
    az = np.pi - (t + 0.05) / 0.1 * 2 * np.pi
    r = rng.uniform(5, 40, n)
    xyz = np.c_[r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)]
    np.c_[xyz, np.full(n, 100.0), laser, t].astype("<f4").tofile(path)


def test_the_lidar_model_has_one_row_per_laser_and_each_ray_the_row_of_its_laser(tmp_path):
    """Peaks of the elevations alone would merge the rows. Points of no fixed elevation per laser are refused."""
    import math

    import numpy as np

    scans = []
    for i in range(10):
        _alpha_prime(tmp_path / f"{i}.bin", T0_US + i * 100_000, i)
        scans.append((T0_US + i * 100_000, str(tmp_path / f"{i}.bin")))
    m = B.lidar_model(scans)
    rows = np.degrees(m["row_elevations_rad"])
    assert (
        len(rows) == 128 and np.all(np.diff(rows) < 0) and np.allclose(rows, np.arange(63.5, -64, -1) * 0.1, atol=0.01)
    )
    assert m["laser_rows"] == [127 - k for k in range(128)] and m["fit"] > 0.95
    assert m["spinning_frequency_hz"] == pytest.approx(10.0) and m["spinning_direction"] == "cw"
    assert (
        len(m["column_azimuths_rad"]) == B.LIDAR_COLUMNS
        and abs(m["column_azimuths_rad"][0] - (math.pi - 0.0628)) < 0.05
    )
    xyz, inten, t, start, end, el = next(B._lidar_frames(scans[:1], m))
    lasers = B.scan(scans[0][1], scans[0][0], "scan 0", lasers=True)[5]
    assert el.dtype == np.uint16 and (el[:, 0] == 127 - lasers.astype(int)).all() and el[:, 1].max() < B.LIDAR_COLUMNS
    assert (np.diff(el[np.argsort(t, kind="stable"), 1].astype(int)) < 0).sum() <= 1  # the columns follow the spin
    _alpha_prime(tmp_path / "flat.bin", T0_US, 0, flat=True)
    with pytest.raises(ValueError, match="lidar_top: only"):
        B.lidar_model([(T0_US, str(tmp_path / "flat.bin")), (T0_US + 100_000, str(tmp_path / "flat.bin"))])


def test_a_blurred_video_matches_its_frames_by_order_or_refuses(tmp_path):
    """The closing frame after the last is left out."""
    import dataset_ncore as N

    _blurred_video(tmp_path / "v.mp4", 5)
    frames = [k * 100_000_000 for k in range(5)]
    assert sorted(N.video_index(tmp_path / "v.mp4", frames, "cam").values()) == [0, 1, 2, 3, 4]
    for other in ([k * 100_000_000 for k in range(7)], [k * 150_000_000 for k in range(5)]):
        with pytest.raises(ValueError, match="anonymised_frames:cam"):
            N.video_index(tmp_path / "v.mp4", other, "cam")

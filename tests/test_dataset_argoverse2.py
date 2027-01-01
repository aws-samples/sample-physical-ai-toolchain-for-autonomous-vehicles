"""The Argoverse 2 adapter of pai data import, offline: a made-up log on an in-memory bucket and a fake NCore
converter. The Feather tests skip without pyarrow (docs/design/datasets.md D2, D3, D11)."""

import hashlib
import html
import io
import json
import math
import re
import shutil
import sys

import pytest
import yaml

from helpers import ROOT, SETTINGS_ENV, load_module
from test_dataset_import import ARTS, LAKE, RESTRICTED, IM, J, L, Launcher, O, RC, S3Error, A, _run, _setup, dc
from test_dataset_import import fake_check_videos

import adapter_argoverse2 as AV  # test_dataset_import puts containers/dataset_import on sys.path
import adapter_argoverse2_ncore as NA
import adapter_ncore as NC

LOG, SPLIT = "0123abcd-0000-4000-8000-00000000a2a2", "val"
PREFIX = AV.log_prefix(LOG, SPLIT)
T0 = 315_969_904_000_000_000  # the first sweep, in ns. The provider's times give no date.
FRAMES, SWEEPS, SPEED = 100, 50, 10.0  # 5 s of frames at 20 Hz and sweeps at 10 Hz, at 10 m/s
DID = A.drive_id("argoverse2", LOG)
FRONT = AV.CAMERAS[0]
MAPS = (
    f"log_map_archive_{LOG}____PIT_city_1.json",
    f"{LOG}_ground_height_surface____PIT.npy",
    f"{LOG}___img_Sim2_city.json",
)
# the optical axes in the egovehicle frame (z forward, x right, y down) as (qw, qx, qy, qz)
OPTICAL = (0.5, -0.5, 0.5, -0.5)


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _jpeg(size: tuple, mode: str = "RGB", fmt: str = "JPEG") -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new(mode, size, (40, 90, 140) if mode == "RGB" else 90).save(buf, format=fmt)
    return buf.getvalue()


def _feather(columns: dict) -> bytes:
    import pyarrow as pa
    import pyarrow.feather as feather

    buf = io.BytesIO()
    feather.write_feather(pa.table(columns), buf)
    return buf.getvalue()


def _size(camera: str) -> tuple:
    return (12, 16) if camera == FRONT else (16, 12)


def _cam_t(n: int, c: int) -> int:
    return T0 + 2_000_000 + n * 50_000_000 + c * 1_000_000


def _log(pose_hz: int = 100, ground_z: float = 0.0, poses_end: int = T0 + 5_200_000_000) -> dict:
    """{key: bytes} in the user guide's layout, plus keys that the manifest leaves out. poses_end: ns, not included."""
    import numpy as np

    sizes = {c: _size(c) for c in AV.CAMERAS}
    files = {
        "calibration/intrinsics.feather": _feather(
            {
                "sensor_name": list(AV.CAMERAS),
                **{k: [10.0] * 9 for k in ("fx_px", "fy_px")},
                "cx_px": [sizes[c][0] / 2 for c in AV.CAMERAS],
                "cy_px": [sizes[c][1] / 2 for c in AV.CAMERAS],
                **{k: [0.0] * 9 for k in ("k1", "k2", "k3")},
                "height_px": [sizes[c][1] for c in AV.CAMERAS],
                "width_px": [sizes[c][0] for c in AV.CAMERAS],
            }
        ),
        "calibration/egovehicle_SE3_sensor.feather": _feather(
            {
                "sensor_name": [*AV.CAMERAS, *AV.LIDARS],
                **{
                    k: [OPTICAL[i]] * 9 + [1.0 if k == "qw" else 0.0] * 2
                    for i, k in enumerate(("qw", "qx", "qy", "qz"))
                },
                "tx_m": [1.5] * 11,
                "ty_m": [0.0] * 11,
                "tz_m": [1.4] * 9 + [1.6, 1.5],
            }
        ),
    }
    t = np.arange(T0 - 100_000_000, poses_end, 1_000_000_000 // pose_hz, dtype=np.int64)
    s = (t - T0) / 1e9
    files["city_SE3_egovehicle.feather"] = _feather(
        {
            "timestamp_ns": t,
            "qw": np.ones(len(t)),
            **{k: np.zeros(len(t)) for k in ("qx", "qy", "qz")},
            "tx_m": 1000.0 + SPEED * s,
            "ty_m": np.full(len(t), 2000.0),
            "tz_m": np.full(len(t), -20.0),
        }
    )
    ann_t = [T0 + n * 100_000_000 for n in range(SWEEPS) for _ in range(2)]
    files["annotations.feather"] = _feather(
        {
            "timestamp_ns": ann_t,
            "track_uuid": ["a" if i % 2 else "b" for i in range(len(ann_t))],
            "category": ["REGULAR_VEHICLE", "PEDESTRIAN"] * SWEEPS,
            **{k: [1.0] * len(ann_t) for k in ("length_m", "width_m", "height_m", "qw")},
            **{k: [0.0] * len(ann_t) for k in ("qx", "qy", "qz", "tx_m", "ty_m", "tz_m")},
            "num_interior_pts": [10] * len(ann_t),
        }
    )
    a = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    r = np.repeat([4.0, 8.0, 12.0, 16.0], 100)
    sweep = _feather(
        {
            "x": (r * np.cos(a)).astype(np.float32),
            "y": (r * np.sin(a)).astype(np.float32),
            "z": np.full(400, ground_z, np.float32),
            "intensity": np.full(400, 20, np.uint8),
            "laser_number": (np.arange(400) % 64).astype(np.uint8),
            "offset_ns": (np.arange(400) * 250_000).astype(np.uint32),
        }
    )
    files.update({f"sensors/lidar/{T0 + n * 100_000_000}.feather": sweep for n in range(SWEEPS)})
    for c, cam in enumerate(AV.CAMERAS):
        frame = _jpeg(sizes[cam])
        files.update({f"sensors/cameras/{cam}/{_cam_t(n, c)}.jpg": frame for n in range(FRAMES)})
    files.update({f"map/{name}": f"the provider's map file {name}".encode() for name in MAPS})
    files.update({"README.txt": b"not of the layout", f"sensors/cameras/{FRONT}/notes.txt": b"not a frame"})
    return {PREFIX + k: v for k, v in files.items()}


class Upstream:
    """s3://argoverse in memory, no versions. serve: other bytes than the ETag's, as a changed object would give."""

    PAGE = 250

    def __init__(self, files: dict):
        self.files, self.serve, self.got = dict(files), {}, []

    def list_objects_v2(self, Bucket, Prefix="", ContinuationToken=None, Delimiter=None, **_):
        assert Bucket == AV.BUCKET
        keys = sorted(k for k in self.files if k.startswith(Prefix))
        if Delimiter:  # CommonPrefixes
            keys = sorted({Prefix + k[len(Prefix) :].split(Delimiter, 1)[0] + Delimiter for k in keys})
        start = int(ContinuationToken or 0)
        page = keys[start : start + self.PAGE]
        r = {
            "Contents": [{"Key": k, "Size": len(self.files[k]), "ETag": f'"{_md5(self.files[k])}"'} for k in page]
            if not Delimiter
            else [],
            "IsTruncated": start + self.PAGE < len(keys),
        }
        if Delimiter:
            r["CommonPrefixes"] = [{"Prefix": k} for k in page]
        if r["IsTruncated"]:
            r["NextContinuationToken"] = str(start + self.PAGE)
        return r

    def get_object(self, Bucket, Key, IfMatch=None, **_):
        assert Bucket == AV.BUCKET
        if Key not in self.files:
            raise S3Error("NoSuchKey")
        if IfMatch != f'"{_md5(self.files[Key])}"':
            raise S3Error("PreconditionFailed")
        self.got.append(Key)
        return {"Body": io.BytesIO(self.serve.get(Key, self.files[Key]))}


@pytest.fixture(autouse=True)
def _no_check_videos(monkeypatch):
    """No NCore here: the check videos are a fake that writes none."""
    fake_check_videos(monkeypatch)


@pytest.fixture
def av2(monkeypatch):
    """The Feather files need pyarrow."""
    pytest.importorskip("pyarrow")
    pytest.importorskip("PIL")
    return AV.ADAPTER


def _records() -> tuple:
    doc = yaml.safe_load((ROOT / "containers/dataset_import/argoverse2.records.example.yaml").read_text())
    return doc["sources"][0], doc["licences"][0]


def _index(up: Upstream, pin: str = "") -> dict:
    """A release index of LOG. pin: the manifest sha256, default the manifest's own."""
    return {
        "scenes": {LOG: {"split": SPLIT, "manifest_sha256": pin or AV.manifest_sha256(AV.manifest(up, LOG, SPLIT))}}
    }


def _job(
    tmp_path, monkeypatch, adapter, up: Upstream, pin: str = "", ncore=False, cameras=(FRONT,), pins=None, revision=None
) -> tuple:
    """One import of LOG with the example's records. pin: the log's manifest sha256, default the manifest's own. pins:
    other pins.env values. revision: the plan's. Returns (exit code, buckets, run ID, run.json params)."""
    monkeypatch.setattr(adapter, "upstream_client", lambda: up)
    source, licence = _records()
    source = {**source, "allowed_regions": ["us-east-2", "us-west-2"]}
    doc = _index(up, pin)
    (tmp_path / AV.INDEX).write_text(json.dumps({"_comment": "a test's index", **doc}))
    pins = pins or {AV.INDEX_PIN: O.index_sha256(doc)}
    plan = {"ncore": ncore, "cameras": cameras, **({"revision": revision} if revision else {})}
    s3, env, run_id, path = _setup(tmp_path, licence, {}, source, LOG, pins, **plan)
    env = {**env, **({"IMPORT_NCORE_SET": adapter.ncore_pip} if ncore else {})}
    rc = _run(s3, env, path, adapter)
    return rc, s3, run_id, s3.json(LAKE, L.run_prefix(J.STAGE, run_id) + "run.json")["params"]


def test_the_manifest_takes_only_the_keys_of_the_layout_of_its_own_log():
    """The manifest's sha256 changes with any key, size or ETag of the layout."""
    keys = [
        "annotations.feather",
        "calibration/intrinsics.feather",
        f"map/{MAPS[0]}",
        "sensors/lidar/315969904359876000.feather",
        f"sensors/cameras/{FRONT}/315969904399927214.jpg",
        "README.txt",
        "sensors/cameras/ring_top/315969904399927214.jpg",
        f"sensors/cameras/{FRONT}/../../x.jpg",
        "map/../annotations.json",
        "map/sub/x.json",
    ]
    listed = [{"key": PREFIX + k, "size": 1, "etag": f'"{"0" * 32}"'} for k in keys]
    listed.append({"key": AV.log_prefix(LOG, "train") + "annotations.feather", "size": 1, "etag": "0" * 32})
    doc = AV.manifest_of(LOG, SPLIT, listed)
    assert [e["key"][len(PREFIX) :] for e in doc["files"]] == sorted(keys[:5])
    assert doc["files"][0] == {"key": PREFIX + "annotations.feather", "size": 1, "etag": "0" * 32}
    other = AV.manifest_of(LOG, SPLIT, [{**e, "size": 2} if e["key"].endswith(".jpg") else e for e in listed])
    assert AV.manifest_sha256(other) != AV.manifest_sha256(doc)
    with pytest.raises(ValueError):
        AV.log_prefix("../02678d04", SPLIT)
    with pytest.raises(ValueError):
        AV.log_prefix(LOG, "mini")


IMPORTED = (  # logs with drives in the data lake: the index keeps each in its split, so their drive IDs stay
    "02678d04-cc9f-3148-9f95-1ba66347dff9",
    "02a00399-3857-444e-8db3-a8f58489c394",
    "0b5142c1-420b-3fea-9e98-b87327ae22c6",
    "0bae3b5e-417d-3b03-abaa-806b433233b8",
    "25e5c600-36fe-3245-9cc0-40ef91620c22",
)


def test_the_release_index_holds_every_split_and_the_source_states_only_documented_facts():
    P = load_module("pins_argoverse2", ROOT / "stacks/pins.py")
    assert AV.ADAPTER.origin_pins == {"index": AV.INDEX_PIN} and AV.ADAPTER.index == AV.INDEX
    doc = json.loads((ROOT / "pins/datasets" / AV.INDEX).read_text())
    index = doc["scenes"]
    assert all(AV._LOG.fullmatch(log) and e["split"] in AV.SPLITS for log, e in index.items())
    assert {e["split"] for e in index.values()} == set(AV.SPLITS)
    assert all(index[log]["split"] == "val" for log in IMPORTED)
    assert O.index_sha256(doc) == P.value(AV.INDEX_PIN)
    a = A.get("argoverse2")
    assert (a.form, a.origin, a.upstream, a.cameras[0]) == (
        "frames",
        "fetched",
        "s3://argoverse/datasets/av2/sensor/",
        FRONT,
    )
    assert A.declares_map(a) and A.writes_maps(a) and a.ncore and a.ncore_pip == "ncore-av2"
    declared = A.profile_of(a)["declared"]
    assert [(c["id"], c["width"], c["height"]) for c in declared["cameras"][:2]] == [
        (FRONT, 1550, 2048),
        ("ring_front_left", 2048, 1550),
    ]
    assert declared["anonymisation"] == "blurred_by_provider" and declared["ego_pose"]["source"] == "unknown"
    assert declared["lidar"] == {"count": 2, "beams": [32, 32], "rate_hz": 10, "point_times": True, "deskewed": True}


def test_a_note_inside_the_scenes_of_the_release_index_is_not_a_log(tmp_path):
    """A note key inside scenes keeps the index's sha256, as its pin's rule says."""
    entry = {"split": SPLIT, "manifest_sha256": "a" * 64}
    doc = {"scenes": {"_comment": "a note on the logs", LOG: entry}}
    (tmp_path / AV.INDEX).write_text(json.dumps(doc))
    pin = O.index_sha256(doc)
    assert pin == O.index_sha256({"scenes": {LOG: entry}})
    view = O.fetched(AV.ADAPTER, {"index": pin}, index_dir=str(tmp_path))
    scenes, problems = AV.ADAPTER.scenes(view)
    assert [s.id for s in scenes] == [LOG] and not problems
    assert AV.ADAPTER.revision(view, [s.id for s in scenes]) == {"index": pin, LOG: "a" * 64}


def test_argoverse2_imports_a_pinned_log_into_clips_with_its_map_files_and_measured_facts(tmp_path, monkeypatch, av2):
    """Without --ncore it reads no sweep and no other camera. clips/ because the source is redacted. The log's times
    give no date."""
    files = _log()
    up = Upstream(files)
    rc, s3, run_id, params = _job(tmp_path, monkeypatch, av2, up)
    assert rc == 0, params
    clips = L.clips_prefix("argoverse2", DID, 4)
    assert any(k.endswith(f"/{FRONT}.mp4") for k in s3.keys(LAKE, clips)) and not s3.keys(RESTRICTED, "raw/")
    assert not [k for k in s3.keys(LAKE, clips) if "ring_front_left" in k]
    native = L.drive_prefix("maps", "argoverse2", DID, run_id) + "native/"
    assert s3.keys(ARTS, native) == sorted(native + n for n in MAPS)
    assert all(s3.objects[(ARTS, native + n)][0] == files[f"{PREFIX}map/{n}"] for n in MAPS)
    assert not [k for k in s3.keys(ARTS) if k.endswith("map.xodr")]
    read = sorted(k[len(PREFIX) :] for k in up.got)
    assert "README.txt" not in read and not [k for k in read if k.startswith("sensors/lidar/")]
    assert {k.split("/")[2] for k in read if k.startswith("sensors/cameras/")} == {FRONT}
    assert len(read) == FRAMES + 2 + 2 + len(MAPS)  # frames, calibration, poses and annotations, map files
    drive = s3.json(LAKE, L.drive_key(DID))
    assert (drive["kind"], drive["pii"], drive["scene"]) == ("import", "redacted", LOG)
    assert "date" not in drive and "month" not in drive and "time_base_ns" not in drive
    m = drive["measured"]
    assert m["cameras"][FRONT]["frames"] == FRAMES and m["map"] == {"native_files": 3, "xodr": False}
    assert m["ego_pose"]["rate_hz"] == 100.0 and m["distance_m"] == pytest.approx(SPEED * 5.3, abs=0.2)
    assert m["actors"] == {"cuboids": True, "tracks": 2, "median_track_s": 4.9}
    assert {r["uri"] for r in params["read"]} == {f"s3://{AV.BUCKET}/{k}" for k in up.got}
    sha = {r["uri"]: r["sha256"] for r in params["read"]}
    key = next(k for k in up.got if k.endswith(".jpg"))
    assert sha[f"s3://{AV.BUCKET}/{key}"] == hashlib.sha256(files[key]).hexdigest()
    doc = _index(up)
    revision = {"index": O.index_sha256(doc), LOG: doc["scenes"][LOG]["manifest_sha256"]}
    assert params["revision"] == revision and params["origin"] == "fetched"
    sidecar = next(k for k in s3.keys(LAKE, clips) if k.endswith(f"/{FRONT}.json"))
    origin = s3.json(LAKE, sidecar)["origin"]
    assert (origin["dataset"], origin["split"], origin["scene"]) == ("Argoverse 2 Sensor Dataset", SPLIT, LOG)
    assert origin["revision"] == revision


GROUND = -0.36  # the road below the egovehicle origin, as in the provider's logs (rig_origin_not_on_ground)


def _lane(lid, left, right, succ=(), pred=(), kind="VEHICLE") -> dict:
    """A lane segment in the user guide's form. Boundaries are [(x, y, z)] in the city frame."""
    return {
        "id": lid,
        "is_intersection": False,
        "lane_type": kind,
        "left_lane_boundary": [{"x": x, "y": y, "z": z} for x, y, z in left],
        "right_lane_boundary": [{"x": x, "y": y, "z": z} for x, y, z in right],
        "left_lane_mark_type": "DASHED_WHITE",
        "right_lane_mark_type": "SOLID_WHITE",
        "successors": list(succ),
        "predecessors": list(pred),
        "left_neighbor_id": None,
        "right_neighbor_id": None,
    }


def _vector_map(lanes: list) -> bytes:
    """log_map_archive_*.json, with a pedestrian crossing and a drivable area."""
    edge = [{"x": 1010.0, "y": 1995.0, "z": -20.36}, {"x": 1010.0, "y": 2005.0, "z": -20.36}]
    doc = {
        "lane_segments": {str(lane["id"]): lane for lane in lanes},
        "pedestrian_crossings": {"7": {"id": 7, "edge1": edge, "edge2": edge}},
        "drivable_areas": {"8": {"id": 8, "area_boundary": edge * 2}},
    }
    return json.dumps(doc).encode()


def test_argoverse2_converts_the_vector_map_to_a_map_xodr_in_the_frame_of_the_first_ego_pose(
    tmp_path, monkeypatch, av2
):
    """The first ego pose's frame is the world of NCore's converter. The source's other elements stay only in the
    native file."""
    z = -20.0 + GROUND
    lanes = [
        _lane(11, [(990.0, 2001.75, z), (1030.0, 2001.75, z)], [(990.0, 1998.25, z), (1030.0, 1998.25, z)], succ=[12]),
        _lane(  # widens from 3.5 m to 4 m
            12,
            [(1030.0, 2001.75, z), (1085.0, 2001.75, z), (1140.0, 2001.75, z)],
            [(1030.0, 1998.25, z), (1140.0, 1997.75, z)],
            pred=[11],
        ),
        _lane(13, [(1140.0, 2005.25, z), (990.0, 2005.25, z)], [(1140.0, 2008.75, z), (990.0, 2008.75, z)]),
        _lane(14, [(990.0, 1994.5, z), (1140.0, 1994.5, z)], [(990.0, 1993.0, z), (1140.0, 1993.0, z)], kind="BIKE"),
    ]
    files = _log()
    files[f"{PREFIX}map/{MAPS[0]}"] = _vector_map(lanes)
    rc, s3, run_id, params = _job(tmp_path, monkeypatch, av2, Upstream(files))
    assert rc == 0, params
    base = L.drive_prefix("maps", "argoverse2", DID, run_id)
    assert s3.objects[(ARTS, base + f"native/{MAPS[0]}")][0] == files[f"{PREFIX}map/{MAPS[0]}"]
    xodr = s3.objects[(ARTS, base + "map.xodr")][0].decode()
    road = {r.split('"', 1)[0]: r.split("</road>")[0] for r in xodr.split('<road id="')[1:]}
    assert sorted(road) == ["11", "12", "13", "14"]
    mc = load_module("map_check_argoverse2", ROOT / "scripts/map_check.py")
    got, fails, _, _ = mc.read_map(xodr)
    lane = {ln.road: ln for ln in got}
    assert not fails and [got[i].road for i in lane["11"].next] == ["12"]
    # city x 990 is 9 m behind the first ego pose (x 999)
    assert lane["11"].pts[0] == pytest.approx((-9.0, 0.0, 0.0), abs=1e-3)
    assert lane["13"].pts[0] == pytest.approx((141.0, 7.0, 0.0), abs=1e-3)  # the other way
    assert '<width sOffset="0" a="3.5000" b="0"' in road["11"] and '<laneOffset s="0" a="1.7500"' in road["11"]
    width = re.search(r'<width sOffset="0" a="([0-9.]+)" b="([0-9.]+)"', road["12"])
    assert float(width[1]) == 3.5 and float(width[2]) == pytest.approx(0.5 / 110, rel=1e-3)
    assert 'elementId="12" contactPoint="start"' in road["11"] and 'elementId="11" contactPoint="end"' in road["12"]
    assert 'type="driving"' in road["13"] and 'type="biking"' in road["14"]
    assert "&quot;pedestrian_crossings&quot;: 1" in xodr and "&quot;height_shift_m&quot;: 0.36" in xodr
    assert html.escape(AV.MAP_MODIFICATION) in xodr
    check = s3.json(ARTS, base + "map_check.json")
    assert check["verdict"] == "PASS" and check["poses"] == 530, check
    assert s3.json(LAKE, L.drive_key(DID))["measured"]["map"] == {"native_files": 3, "xodr": True}


def test_the_map_turns_with_the_first_ego_pose_and_a_broken_vector_map_keeps_the_native_files(
    tmp_path, monkeypatch, av2
):
    """A drive that starts heading north (+y of the city frame): its frame turns the lane along +y onto +x. A point
    that is not a number gives no map.xodr."""
    import numpy as np

    t = np.arange(T0, T0 + 3_000_000_000, 10_000_000, dtype=np.int64)
    q = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))  # 90 degrees of yaw
    path = tmp_path / "frame" / "city_SE3_egovehicle.feather"
    path.parent.mkdir()
    path.write_bytes(
        _feather(
            {
                "timestamp_ns": t,
                **{k: np.full(len(t), v) for k, v in zip(("qw", "qx", "qy", "qz"), q)},
                "tx_m": np.full(len(t), 500.0),
                "ty_m": 300.0 + SPEED * (t - T0) / 1e9,
                "tz_m": np.full(len(t), 10.0),
            }
        )
    )
    T, rig = AV.scene_poses(path)
    assert rig["T_rig_world_timestamps_us"][0] == T0 // 1000 and np.allclose(rig["T_rig_worlds"][0], np.eye(4))
    z = 10.0 + GROUND
    lane = _lane(1, [(498.25, 290.0, z), (498.25, 400.0, z)], [(501.75, 290.0, z), (501.75, 400.0, z)])
    xodr, summary = AV.opendrive(AV.vector_map(_vector_map([lane])), T, rig, MAPS[0], "0" * 64)
    mc = load_module("map_check_argoverse2_turn", ROOT / "scripts/map_check.py")
    got, fails, _, _ = mc.read_map(xodr)
    assert not fails and summary["height_shift_m"] == pytest.approx(-GROUND)
    assert got[0].pts[0] == pytest.approx((-10.0, 0.0, 0.0), abs=1e-3)
    assert got[0].pts[-1] == pytest.approx((100.0, 0.0, 0.0), abs=1e-3)
    fails, _, _ = mc.check_scene(mc.scene_of(rig, "the rig poses"), xodr.encode(), 0)
    assert not fails, fails
    files = _log()
    files[f"{PREFIX}map/{MAPS[0]}"] = _vector_map([lane]).replace(b'"x": 498.25', b'"x": NaN', 1)
    rc, s3, run_id, params = _job(tmp_path, monkeypatch, av2, Upstream(files))
    base = L.drive_prefix("maps", "argoverse2", DID, run_id)
    assert rc == 0 and s3.keys(ARTS, base) == sorted(base + "native/" + n for n in MAPS), params


def test_a_log_without_annotations_records_no_cuboids_and_no_tracks(tmp_path, monkeypatch, av2):
    """A test-split log has no annotations.feather, whatever the source declares for the train and val logs."""
    files = _log()
    files.pop(PREFIX + "annotations.feather")
    rc, s3, _, params = _job(tmp_path, monkeypatch, av2, Upstream(files))
    assert rc == 0, params
    assert s3.json(LAKE, L.drive_key(DID))["measured"]["actors"] == {"cuboids": False, "tracks": 0}
    assert params["profile"]["drives"][DID]["actors"] == {"cuboids": False, "tracks": 0}
    assert (params["profile"]["total"]["actors"]["cuboids"], params["profile"]["total"]["actors"]["tracks"]) == (0, 0)


@pytest.mark.parametrize("case", ["listing", "other bytes", "grey JPEG", "PNG", "size", "no map"])
def test_argoverse2_writes_nothing_of_a_log_whose_files_are_not_the_pinned_ones(tmp_path, monkeypatch, av2, case):
    """A log without map files is refused too: the source holds a map, and a map is never dropped."""
    files = _log()
    pin = AV.manifest_sha256(
        AV.manifest_of(LOG, SPLIT, [{"key": k, "size": len(v), "etag": _md5(v)} for k, v in files.items()])
    )
    frame = f"{PREFIX}sensors/cameras/{FRONT}/{_cam_t(3, 0)}.jpg"
    if case == "listing":
        files[f"{PREFIX}sensors/cameras/{FRONT}/{_cam_t(FRAMES, 0)}.jpg"] = _jpeg(_size(FRONT))
    if case in ("grey JPEG", "PNG", "size"):
        files[frame] = {
            "grey JPEG": _jpeg(_size(FRONT), "L"),
            "PNG": _jpeg(_size(FRONT), fmt="PNG"),
            "size": _jpeg((16, 12)),
        }[case]
    if case == "no map":
        for name in MAPS:
            files.pop(f"{PREFIX}map/{name}")
    up = Upstream(files)
    if case == "other bytes":
        up.serve[frame] = _jpeg(_size(FRONT), "L")
    if case in ("grey JPEG", "PNG", "size", "no map"):
        pin = ""  # the upstream is the pinned one: the import's own checks refuse it
    rc, s3, _, params = _job(tmp_path, monkeypatch, av2, up, pin)
    assert rc == 1 and not s3.keys(LAKE, "catalog/drives/") and not s3.keys(LAKE, "clips/") and not s3.keys(ARTS)
    assert {
        "listing": "not the ones of the release index (manifest sha256",
        "other bytes": "not the pinned ones (size or ETag)",
        "grey JPEG": f"frame 3 of {FRONT}: L 12 x 16, not RGB 12 x 16",
        "PNG": f"frame 3 of {FRONT}: not a JPEG",
        "size": f"frame 3 of {FRONT}: RGB 16 x 12, not RGB 12 x 16",
        "no map": "a map is never discarded",
    }[case] in params["failed"][LOG]


@pytest.mark.parametrize("case", ["pins.env", "plan"])
def test_the_job_refuses_an_index_that_is_not_the_one_of_the_plan_or_of_pins_env(tmp_path, monkeypatch, av2, case):
    """The job refuses the shard before any read of the upstream."""
    up = Upstream(_log())
    doc = _index(up)
    pins = {AV.INDEX_PIN: "0" * 64} if case == "pins.env" else None
    revision = {"index": O.index_sha256(doc), LOG: "1" * 64} if case == "plan" else None
    rc, s3, _, params = _job(tmp_path, monkeypatch, av2, up, pins=pins, revision=revision)
    assert rc == 1 and not up.got and not s3.keys(LAKE, "catalog/drives/") and not s3.keys(LAKE, "clips/")
    assert {
        "pins.env": "the release index is not the one of its pin",
        "plan": "other origin revisions than the plan named",
    }[case] in params["reasons"][0]


def test_the_plan_of_argoverse2_takes_its_logs_from_the_release_index_and_names_the_clips_route(monkeypatch, capsys):
    """The launcher loads the adapter by path. --limit takes the first logs in sorted order."""
    s3, (source, licence) = Launcher(), _records()
    lake = RC.Boto3Store(LAKE, "us-east-2", client=s3)
    for kind, rec in (("sources", {**source, "allowed_regions": ["us-east-2"]}), ("licences", licence)):
        dc.create(lake, kind, dc.canonical(rec))
    values = {
        ("datalake", "bucket"): LAKE,
        ("datalake", "restricted-bucket"): RESTRICTED,
        ("artifacts", "bucket"): "arts",
        ("ingest", "dataset-import-job-queue"): "queue",
        ("ingest", "dataset-import-job-definition"): "jobdef",
    }
    monkeypatch.setattr(IM, "contract", lambda c, k, r, verb="get": values.get((c, k), ""))
    index = json.loads((ROOT / "pins/datasets" / AV.INDEX).read_text())["scenes"]
    log = sorted(index)[0]
    env = {**SETTINGS_ENV, "SOURCE": "argoverse2", "SCENES": log, "REGION": "us-east-2", "DRY_RUN": "1"}
    store = IM.DC.Store(LAKE, "us-east-2", client=s3)
    assert IM.main(env, lambda service, region: s3, store) == 0
    out = capsys.readouterr().out
    assert f"origin: fetched {AV.UPSTREAM} (pinned: {AV.INDEX_PIN}=" in out
    assert f"index: pins/datasets/{AV.INDEX}: {len(index)} logs" in out
    assert (
        f"target: s3://{LAKE}/clips/source=argoverse2/drive_id=<drive>/window=4s/" in out and f"argoverse2-{log}" in out
    )
    assert "maps: s3://arts/maps/source=argoverse2/drive_id=<drive>/run_id=<run>/" in out
    assert "attribution: Argoverse 2 Sensor Dataset, © 2021 Argo AI, LLC" in out and "reads: the calibration" in out
    assert IM.main({**env, "NCORE": "1"}, lambda service, region: s3, store) == 0
    assert "installs the pip set ncore-av2" in capsys.readouterr().out
    assert LOG not in index and IM.main({**env, "SCENES": LOG}, lambda service, region: s3, store) == 2
    assert "not in the origin" in capsys.readouterr().err
    limit = {k: v for k, v in env.items() if k != "SCENES"}
    assert IM.main({**limit, "LIMIT": "2"}, lambda service, region: s3, store) == 0
    out = capsys.readouterr().out
    assert all(f"argoverse2-{s}" in out for s in sorted(index)[:2]) and f"argoverse2-{sorted(index)[2]}" not in out
    assert IM.main({**env, "DRY_RUN": ""}, lambda service, region: s3, store) == 0
    ids = next(e["value"] for e in s3.submits[0]["containerOverrides"]["environment"] if e["name"] == "IMPORT_RUN_IDS")
    plan = s3.json(LAKE, L.run_prefix(J.STAGE, ids) + "plan.json")
    P = load_module("pins_argoverse2_plan", ROOT / "stacks/pins.py")
    assert plan["revision"] == {"index": P.value(AV.INDEX_PIN), log: index[log]["manifest_sha256"]}
    real = IM.pin_value
    monkeypatch.setattr(IM, "pin_value", lambda name: None if name == AV.INDEX_PIN else real(name))
    assert IM.main(env, lambda service, region: s3, store) == 2
    assert f"no value of the pin {AV.INDEX_PIN}" in capsys.readouterr().err


def test_the_index_helper_lists_every_log_of_every_split(tmp_path):
    """adapter_argoverse2.py index writes a file that stacks/pins.py loads as a release index."""
    pytest.importorskip("pyarrow")
    pytest.importorskip("PIL")
    other = "0123abcd-0000-4000-8000-00000000b3b3"
    files = _log()
    files.update({AV.log_prefix(other, "train") + k[len(PREFIX) :]: v for k, v in files.items()})
    up = Upstream(files)
    out = tmp_path / "pins" / "datasets" / AV.INDEX
    assert AV.main(["index"], s3=up, out=out) == 0
    doc = json.loads(out.read_text())
    assert doc["scenes"] == {
        log: {"split": split, "manifest_sha256": AV.manifest_sha256(AV.manifest(up, log, split))}
        for log, split in ((LOG, SPLIT), (other, "train"))
    }
    shutil.copytree(ROOT / "pins", tmp_path / "copy" / "pins", ignore=shutil.ignore_patterns(AV.INDEX))
    (tmp_path / "copy" / "stacks").mkdir()
    shutil.copy(ROOT / "stacks/pins.py", tmp_path / "copy" / "stacks" / "pins.py")
    shutil.copy(out, tmp_path / "copy" / "pins" / "datasets" / AV.INDEX)
    got = load_module("pins_argoverse2_helper", tmp_path / "copy" / "stacks" / "pins.py")
    assert got.value(AV.INDEX_PIN) == O.index_sha256(doc)


# --- NCore (V4) (--ncore): NCore's converter and its read-back are fakes ----------------------------------------------
def _converter(calls: list):
    """<log>/ with <log>.json and one store per sensor."""

    def convert(root, split, log, out):
        calls.append((root, split, log))
        assert (root / split / log / "city_SE3_egovehicle.feather").is_file()
        seq = out / log
        seq.mkdir(parents=True)
        for g in ("", *AV.CAMERAS, *AV.LIDARS):
            (seq / f"{log}.ncore4{'-' + g if g else ''}.zarr.itar").write_bytes(f"store {g}".encode())
        (seq / f"{log}.json").write_text(json.dumps({"sequence_id": log}))
        return {"tool": "the fake converter", **NA.SETTINGS}

    return convert


def _read_back(frames: dict, columns: dict | None = None, models: dict | None = None, box=NA.VEHICLE_BBOX):
    def read(meta):
        return {
            "cameras": list(AV.CAMERAS),
            "lidars": list(AV.LIDARS),
            "frames": frames,
            "camera_models": {**{c: "OpenCVPinholeCameraModelParameters" for c in AV.CAMERAS}, **(models or {})},
            "lidar_columns": columns or {lid: 1808 * NA.LIDAR_MODEL_RESOLUTION for lid in AV.LIDARS},
            "finite": True,
            "cuboids": {"observations": 100, "tracks": 2},
            "vehicle_bbox": box,
        }

    return read


@pytest.mark.parametrize("case", ["pass", "slow poses", "grey frame", "frames lost", "outside the conversion's rule"])
def test_ncore_runs_the_recording_checks_then_the_converter_and_checks_its_read_back(tmp_path, monkeypatch, av2, case):
    """A grey frame in a camera that the plan does not name refuses the conversion: the sequence takes every camera. The
    converter's default, 4 x the 1808 columns of a VLP-32C sweep, is wider than NUREC_LIDAR_COLUMNS_MAX."""
    pytest.importorskip("numpy")
    calls: list = []
    videos = fake_check_videos(monkeypatch)
    monkeypatch.setattr(NA, "convert", _converter(calls))
    frames = {**{c: FRAMES for c in AV.CAMERAS}, **{lid: SWEEPS for lid in AV.LIDARS}}
    lost = {**frames, "up_lidar": SWEEPS - 1} if case == "frames lost" else frames
    refused = case == "outside the conversion's rule"
    wide = {"up_lidar": 1808 * 4, "down_lidar": 0} if refused else None
    ideal = {FRONT: NC.NUREC_REFUSED_CAMERA_MODEL} if refused else None
    monkeypatch.setattr(NA, "read_back", _read_back(lost, wide, ideal, None if refused else NA.VEHICLE_BBOX))
    files = _log(pose_hz=2 if case == "slow poses" else 100)
    side = "ring_side_left"
    if case == "grey frame":
        files[f"{PREFIX}sensors/cameras/{side}/{_cam_t(3, AV.CAMERAS.index(side))}.jpg"] = _jpeg(_size(side), "L")
    up = Upstream(files)
    rc, s3, run_id, params = _job(tmp_path, monkeypatch, av2, up, ncore=True)
    assert len(up.got) == len(AV.manifest(up, LOG, SPLIT)["files"])
    base = L.drive_prefix("ncore", "argoverse2", DID, run_id)
    keys = [k for b, k, _ in s3.puts if b == ARTS and k.startswith(base)]
    checks = s3.json(ARTS, L.ncore_checks_key("argoverse2", DID, run_id))
    assert keys[-1] == L.ncore_checks_key("argoverse2", DID, run_id)
    assert checks["licence"]["attribution"].startswith("Argoverse 2 Sensor Dataset")
    assert checks["licence"]["modification"] == AV.NCORE_MODIFICATION
    if case == "slow poses":
        assert rc == 1 and not calls and keys == [keys[-1]] and checks["verdict"] == "FAIL"
        assert checks["reasons"] == ["poses:city_SE3_egovehicle:rate:2.0<10"]
        assert params["failed"][LOG].startswith("ncore:poses:city_SE3_egovehicle:rate")
        return
    if case == "grey frame":
        assert rc == 1 and not calls and keys == [keys[-1]] and checks["verdict"] == "FAIL"
        assert checks["reasons"] == [f"frame 3 of {side}: L 16 x 12, not RGB 16 x 12"]
        return
    assert calls == [(calls[0][0], SPLIT, LOG)]
    rec = checks["recording"]
    assert rec["sensors"][FRONT]["rate_hz"] == 20.0 and rec["sensors"][AV.SWEEPS]["rate_hz"] == 10.0
    assert rec["cameras"][FRONT]["down_angle_deg"] == 0.0 and rec["rig_origin"]["ground_z_m"] == 0.0
    stores = sorted(k[len(base) + len("sequence/") :] for k in keys[:-1])
    assert len(stores) == 1 + len(AV.CAMERAS) + len(AV.LIDARS) + 1 and f"{LOG}.json" in stores
    assert all(L.payload_name_ok("sequence/" + s) for s in stores)
    if case == "frames lost":
        assert rc == 1 and checks["verdict"] == "FAIL" and checks["reasons"] == ["read_back:frames:up_lidar"]
        return
    if refused:
        assert rc == 1 and checks["verdict"] == "FAIL"
        assert checks["reasons"] == [
            f"read_back:camera_model:{FRONT}",
            "read_back:lidar_model:down_lidar",
            "read_back:lidar_columns:up_lidar",
            "read_back:vehicle_bbox",
        ]
        return
    assert rc == 0 and checks["verdict"] == "PASS" and checks["warnings"] == []
    assert checks["converter"]["tool"] == "the fake converter" and checks["sensors"] == frames
    facts = params["profile"]["drives"][DID]
    assert facts["checks"]["ncore"]["verdict"] == "PASS"
    assert facts["lidar"] == {"count": 2, "scans": SWEEPS, "rate_hz": 10.0}
    assert [front for _, _, front in videos] == ["ring_front_center"] == [FRONT]


def test_the_converter_writes_the_lidar_and_camera_models_and_the_ego_box_of_the_conversions_rule(
    tmp_path, monkeypatch
):
    """_converter loads it once per shard. NuRec writes vehicle-bbox as the scene's rig_bbox. The box is AlpaSim's
    vehicle override, on the ground 0.33 m below the egovehicle origin (the rear axle)."""

    def prepare(pins, root, get=None):
        for pkg in NA.PACKAGES:
            (root / pkg).mkdir(parents=True, exist_ok=True)
            (root / pkg / "__init__.py").write_text("")
        (root / "tools/data_converter/argoverse2/converter.py").write_text(
            "def derive_vlp32c_geometry(xyz, resolution_factor=4):\n    return 1808 * resolution_factor\n\n\n"
            "def lidar_columns():\n    return derive_vlp32c_geometry(None)\n\n\n"
            "def SequenceComponentGroupsWriter(**kw):\n    return kw\n\n\n"
            "def writer():\n    return SequenceComponentGroupsWriter(generic_meta_data={'source_dataset': 'argoverse2'})\n"
        )
        (root / "tools/data_converter/argoverse2/utils.py").write_text(
            "def IdealPinholeCameraModelParameters(**kw):\n    return 'ideal pinhole'\n\n\n"
            "def read_intrinsics():\n    return IdealPinholeCameraModelParameters(focal_length=1)\n"
        )
        return root

    for name in [n for n in sys.modules if n == "tools" or n.startswith("tools.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("TQDM_DISABLE", "1")
    monkeypatch.setattr(NA, "_CONVERTER", None)
    monkeypatch.setattr(NA, "prepare", prepare)
    monkeypatch.setattr(NA.tempfile, "mkdtemp", lambda prefix: str(tmp_path))
    monkeypatch.setattr(NC, "opencv_pinhole", lambda **kw: ("opencv pinhole", kw))
    try:
        conv = NA._converter({})
        assert conv.lidar_columns() == 1808 * NA.LIDAR_MODEL_RESOLUTION <= NC.NUREC_LIDAR_COLUMNS_MAX
        assert NA._converter({}) is conv and conv.lidar_columns() == 1808 * NA.LIDAR_MODEL_RESOLUTION
        utils = sys.modules["tools.data_converter.argoverse2.utils"]
        assert utils.read_intrinsics() == ("opencv pinhole", {"focal_length": 1})
        meta = {"source_dataset": "argoverse2", "vehicle-bbox": NA.VEHICLE_BBOX}
        assert conv.writer() == {"generic_meta_data": meta}
    finally:
        for name in [n for n in sys.modules if n == "tools" or n.startswith("tools.")]:
            del sys.modules[name]
    c, d = NA.VEHICLE_BBOX["centroid"], NA.VEHICLE_BBOX["dim"]
    assert d == [4.87, 1.85, 1.48] and (round(c[0] - d[0] / 2, 6), c[1], round(c[2] - d[2] / 2, 6)) == (-1.07, 0, -0.33)


def test_the_conversion_takes_only_the_frames_inside_the_ego_poses(tmp_path, monkeypatch, av2):
    """Poses end at T0 + 4.84 s. The last two sweeps have points up to 99.75 ms after T0 + 4.8 s and 4.9 s. Each count
    is a warning."""
    pytest.importorskip("numpy")
    seen: dict = {}
    convert = _converter([])

    def counting(root, split, log, out):
        folder = root / split / log / "sensors"
        seen["lidar"] = len(list((folder / "lidar").glob("*.feather")))
        seen["camera"] = len(list((folder / "cameras" / FRONT).glob("*.jpg")))
        seen["cuboids"] = len(AV.table(root / split / log / "annotations.feather", ("timestamp_ns",))["timestamp_ns"])
        return convert(root, split, log, out)

    monkeypatch.setattr(NA, "convert", counting)
    frames = {**{c: FRAMES - 3 for c in AV.CAMERAS}, **{lid: SWEEPS - 2 for lid in AV.LIDARS}}
    monkeypatch.setattr(NA, "read_back", _read_back(frames))
    rc, s3, run_id, params = _job(tmp_path, monkeypatch, av2, Upstream(_log(poses_end=T0 + 4_850_000_000)), ncore=True)
    checks = s3.json(ARTS, L.ncore_checks_key("argoverse2", DID, run_id))
    assert rc == 0 and checks["verdict"] == "PASS" and checks["sensors"] == frames
    assert seen == {"lidar": SWEEPS - 2, "camera": FRAMES - 3, "cuboids": 2 * SWEEPS - 2}
    want = [f"frames_outside_poses:{c}:3" for c in AV.CAMERAS] + ["frames_outside_poses:lidar:2"]
    assert sorted(checks["warnings"]) == sorted([*want, "frames_outside_poses:cuboids:2"])
    assert params["profile"]["drives"][DID]["lidar"]["scans"] == SWEEPS - 2


def test_a_sweep_whose_own_time_is_before_the_first_pose_stays_out(tmp_path):
    """The converter takes a sweep's own time as its reference pose, also when its points come after the first pose."""
    pytest.importorskip("pyarrow")
    import numpy as np

    log_dir = tmp_path / SPLIT / LOG
    (log_dir / "sensors" / "lidar").mkdir(parents=True)
    t = np.arange(T0 + 20_000, T0 + 1_000_000_000, 10_000_000, dtype=np.int64)
    zeros = {k: np.zeros(len(t)) for k in ("qx", "qy", "qz", "tx_m", "ty_m", "tz_m")}
    (log_dir / "city_SE3_egovehicle.feather").write_bytes(_feather({"timestamp_ns": t, "qw": np.ones(len(t)), **zeros}))
    sweep = _feather({"offset_ns": np.arange(30_000, 50_000, 1_000).astype(np.uint32)})
    for s in (T0, T0 + 100_000_000):
        (log_dir / "sensors" / "lidar" / f"{s}.feather").write_bytes(sweep)
    kept, left = AV.inside_poses(log_dir, {AV.SWEEPS: [T0, T0 + 100_000_000], FRONT: [T0 + 20_000, T0 + 10]})
    assert kept == {AV.SWEEPS: [T0 + 100_000_000], FRONT: [T0 + 20_000]} and left == {AV.SWEEPS: 1, FRONT: 1}


def test_an_egovehicle_origin_above_the_ground_is_a_warning_of_the_recording_checks(tmp_path, av2):
    """NCore's rig origin is on the ground, so the checks warn and the conversion goes on."""
    pytest.importorskip("numpy")
    log_dir = tmp_path / SPLIT / LOG
    files = _log(ground_z=-0.3)
    for key, data in files.items():
        if AV.LAYOUT.fullmatch(key[len(PREFIX) :]):
            (log_dir / key[len(PREFIX) :]).parent.mkdir(parents=True, exist_ok=True)
            (log_dir / key[len(PREFIX) :]).write_bytes(data)
    doc = AV.manifest_of(LOG, SPLIT, [{"key": k, "size": len(v), "etag": _md5(v)} for k, v in files.items()])
    got = AV.log_checks(log_dir, AV._stamps(doc, PREFIX))
    assert got["reasons"] == [] and got["warnings"] == ["rig_origin_not_on_ground:-0.30"]


def test_the_converter_code_is_fetched_against_its_pins(tmp_path):
    """A file with other bytes is refused and not written. The converter's commit is the nvidia-ncore wheel's tag."""
    P = load_module("pins_argoverse2_ncore", ROOT / "stacks/pins.py")
    assert all(P._RECS[name].meta["file"] == rel for rel, name in NA.SOURCES)
    assert P._RECS["NCORE_AV2_REF"].meta["tag"] == "v" + P.value("NCORE_VERSION")
    files = {rel: f"# {rel}\n".encode() for rel, _ in NA.SOURCES}
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    pins = {"NCORE_AV2_REF": "c" * 40, **{name: sha(files[rel]) for rel, name in NA.SOURCES}}
    urls = {NA.NC.RAW_URL.format(ref="c" * 40, path=rel): data for rel, data in files.items()}
    root = NA.prepare(pins, tmp_path / "a", get=lambda url, limit: urls[url])
    got = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    assert got == sorted([*files, *(f"{pkg}/__init__.py" for pkg in NA.PACKAGES)])
    bad = {**urls, NA.NC.RAW_URL.format(ref="c" * 40, path=NA.SOURCES[2][0]): b"other bytes"}
    with pytest.raises(O.Refused):
        NA.prepare(pins, tmp_path / "b", get=lambda url, limit: bad[url])
    assert not (tmp_path / "b" / NA.SOURCES[2][0]).exists()


def test_the_job_definition_installs_the_converters_set_only_for_its_import(full_asm):
    """Without the HF token, as the nuScenes converter's set."""
    import cfn
    from stacks import pins as P

    tmpl = full_asm.templates["PhysicalAiAutoIngest"]
    jd = next(
        r
        for lid, r in tmpl["Resources"].items()
        if r["Type"] == "AWS::Batch::JobDefinition" and lid.startswith("DatasetImportJobDef")
    )
    command = cfn.render(jd["Properties"]["ContainerProperties"]["Command"]).replace('\\"', '"')
    # the converter's imports beside nvidia-ncore's own. Their versions live in pins/ only.
    assert [spec.split("==")[0] for spec in P.NCORE_AV2_PIP] == ["click", "tqdm"]
    assert (
        f'if [ "${{IMPORT_NCORE:-0}}" = 1 ] && [ "${{IMPORT_NCORE_SET:-}}" = ncore-av2 ]; then '
        f"env -u HF_TOKEN {P.pip_install(P.NCORE_AV2_PIP)} && true; fi"
    ) in command
    assert "'pipeline/ingest/adapter_argoverse2_ncore.py','/tmp/adapter_argoverse2_ncore.py'" in command

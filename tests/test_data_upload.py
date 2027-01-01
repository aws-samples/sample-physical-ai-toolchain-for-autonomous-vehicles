"""`pai data upload` (bin/data_upload.py) on in-memory buckets with S3's conditional writes. No AWS: boto3 only for its
config objects."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct

import numpy as np
import pytest
from rosbags import rosbag2
from rosbags.rosbag2 import StoragePlugin
from rosbags.typesys import Stores, get_typestore

from helpers import ROOT, SETTINGS_ENV, feature_flags_cdk_json, load_module

up = load_module("data_upload", ROOT / "bin/data_upload.py")
DC, RC = up.DC, up.RC
HUMBLE = get_typestore(Stores.ROS2_HUMBLE)
IMU = "sensor_msgs/msg/Imu"
T0_NS = 1_700_000_000 * 10**9
LAKE, RESTRICTED = "lake-bucket", "restricted-bucket"
SOURCE = {
    "source": "own",
    "licence": "an own recording",
    "pii": "unredacted",
    "private_places": False,
    "drive_id_format": "opaque",
    "metadata_policy": "date-only",
    "allowed_regions": ["us-east-2"],
}
VEHICLE = {"vehicle_id": "van01", "platform": "car"}
REV = {"rig_id": "kit", "rig_rev": 1, "sensors": {"imu": {"type": "imu", "topic": "/imu", "rate_hz": 100}}}
MOUNT = {"mount_id": "kit-m001", "rig_id": "kit", "rig_rev": 1, "vehicle_id": "van01", "start": "2023-01-01T00:00:00Z"}


class Store:
    """One bucket with S3's If-None-Match (412 when the key is there)."""

    def __init__(self, bucket, log):
        self.bucket, self.log, self.objects = bucket, log, {}

    def get(self, key, limit=None):
        return (self.objects[key], '"e"') if key in self.objects else None

    def put(self, key, body, *, if_none_match=False, if_match=None, tags=None, meta=None):
        self.log.append((self.bucket, key))
        if if_none_match and key in self.objects:
            raise RC.PreconditionFailed(key)
        self.objects[key] = body
        return '"e"'

    def keys(self, prefix, limit=1000):
        return sorted(k for k in self.objects if k.startswith(prefix))[:limit]

    def upload(self, body, key, content_type):
        self.log.append((self.bucket, key))
        self.objects[key] = b"".join(iter(lambda: body.read(1 << 20), b""))  # in parts, as a multipart upload


class Aws:
    region = "us-east-2"

    def __init__(self, params=None):
        self.log = []
        self.params = {
            "datalake/bucket": LAKE,
            "datalake/restricted-bucket": RESTRICTED,
            "ingest/recording-job-queue": "rec-queue",
            **(params or {}),
        }
        self.stores = {b: Store(b, self.log) for b in (LAKE, RESTRICTED)}

    def param(self, component, key):
        return self.params.get(f"{component}/{key}")

    def store(self, bucket):
        return self.stores[bucket]

    def catalogue(self, *records):
        for kind, rec in records:
            DC.create(self.stores[LAKE], kind, rec)
        self.log.clear()

    def payload(self):
        return [k for b, k in self.log if b == RESTRICTED]


def _bag(path, plugin, offset_s=0):
    """One second of /imu at 100 Hz, from T0_NS + offset_s."""
    with rosbag2.Writer(path, version=9, storage_plugin=plugin) as w:
        c = w.add_connection("/imu", IMU, typestore=HUMBLE)
        for i in range(100):
            t = T0_NS + offset_s * 10**9 + i * 10**7
            sec, ns = divmod(t, 10**9)
            stamp = HUMBLE.types["builtin_interfaces/msg/Time"](sec=sec, nanosec=ns)
            header = HUMBLE.types["std_msgs/msg/Header"](stamp=stamp, frame_id="imu")
            q = HUMBLE.types["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0)
            v = HUMBLE.types["geometry_msgs/msg/Vector3"](x=0.0, y=0.0, z=0.0)
            msg = HUMBLE.types[IMU](
                header=header,
                orientation=q,
                orientation_covariance=np.zeros(9),
                angular_velocity=v,
                angular_velocity_covariance=np.zeros(9),
                linear_acceleration=v,
                linear_acceleration_covariance=np.zeros(9),
            )
            w.write(c, t, HUMBLE.serialize_cdr(msg, IMU))


@pytest.fixture
def drive(tmp_path):
    """A .db3 bag folder, a bare .mcap a second later, a camera mask and a note."""
    d = tmp_path / "rec-20231114-221320"
    d.mkdir()
    _bag(d / "bag", StoragePlugin.SQLITE3)
    _bag(d / "front", StoragePlugin.MCAP, offset_s=1)
    shutil.move(str(d / "front/front.mcap"), d / "front.mcap")
    shutil.rmtree(d / "front")
    (d / "masks").mkdir()
    (d / "masks/imu.png").write_bytes(b"png")
    (d / "notes.txt").write_text("not a recording")
    return d


def _env(tmp_path, **kw):
    return {
        "SOURCE": "own",
        "PAI_CDK_JSON": feature_flags_cdk_json(tmp_path),
        "PYTHON": up.sys.executable,
        **SETTINGS_ENV,
        **kw,
    }


def _records(aws, source=SOURCE):
    aws.catalogue(("sources", source), ("vehicles", VEHICLE), ("rig-revisions", REV), ("mounts", MOUNT))


def test_a_recording_goes_up_with_neutral_names_and_its_records_and_rig_yaml_last(tmp_path, drive, capsys):
    aws = Aws()
    _records(aws, {**SOURCE, "neutral_names": True})
    assert up.main(_env(tmp_path, DIR=str(drive), VEHICLE="van01", DRY_RUN="1"), aws) == 0, capsys.readouterr().err
    assert aws.log == [], "the plan writes nothing"
    did = next(line.split()[1] for line in capsys.readouterr().out.splitlines() if line.startswith("drive "))
    assert up.main(_env(tmp_path, DIR=str(drive), VEHICLE="van01"), aws) == 0, capsys.readouterr().err
    assert f"DRIVE_ID={did}" in capsys.readouterr().out, "the plan and the upload give the same opaque ID"
    raw = f"raw/source=own/drive_id={did}/"
    assert aws.log == [
        (LAKE, f"catalog/drives/{did}.json"),
        *(
            (RESTRICTED, raw + p)
            for p in ("dir-01/part-0001.db3", "dir-01/metadata.yaml", "part-0002.mcap", "masks/imu.png", "upload.json")
        ),
        (RESTRICTED, f"private/drives/{did}.json"),
        (RESTRICTED, raw + "rig.yaml"),
    ]
    objects = aws.stores[RESTRICTED].objects
    # the bag still opens under its new names
    copy = tmp_path / "copy"
    for key, body in objects.items():
        if key.startswith(raw + "dir-01/"):
            (copy / key[len(raw) :]).parent.mkdir(parents=True, exist_ok=True)
            (copy / key[len(raw) :]).write_bytes(body)
    with rosbag2.Reader(copy / "dir-01") as r:
        assert r.message_count == 100
    upload = json.loads(objects[raw + "upload.json"])
    assert [f["path"] for f in upload["files"]] == ["dir-01/part-0001.db3", "dir-01/metadata.yaml", "part-0002.mcap"]
    assert {(u["path"], u["t_start_ns"]) for u in upload["units"]} == {("dir-01", 0), ("part-0002.mcap", 10**9)}
    shared = json.loads(aws.stores[LAKE].objects[f"catalog/drives/{did}.json"])
    assert (
        shared["date"] == "2023-11-14"
        and shared["status"] == "active"
        and shared["mounts"][0]["mount_id"] == "kit-m001"
    )
    private = json.loads(objects[f"private/drives/{did}.json"])
    assert private["time_base_ns"] == T0_NS and {f["original"] for f in private["files"]} == {
        "bag/metadata.yaml",
        "bag/bag.db3",
        "front.mcap",
    }
    names = json.dumps(shared) + objects[raw + "upload.json"].decode()
    assert "front" not in names and "rec-2023" not in names and str(T0_NS) not in names, "no local name or time"
    assert DC.rig_errors(json.loads(objects[raw + "rig.yaml"])) == []
    # the same files again: rig.yaml, written last, is there, so nothing is written
    aws.log.clear()
    assert up.main(_env(tmp_path, DIR=str(drive), VEHICLE="van01"), aws) == 0
    assert aws.log == [] and "uploaded already" in capsys.readouterr().out


def test_neutral_names_keep_the_units_of_a_bag_at_the_top(tmp_path, capsys):
    """Next to the bag's metadata.yaml, another unit's part file would belong to the bag."""
    folder = tmp_path / "rec"
    _bag(folder, StoragePlugin.SQLITE3)
    _bag(tmp_path / "f", StoragePlugin.MCAP, offset_s=1)
    (folder / "extra").mkdir()
    shutil.move(str(tmp_path / "f/f.mcap"), folder / "extra/side.mcap")
    aws = Aws()
    _records(aws, {**SOURCE, "neutral_names": True})
    assert up.main(_env(tmp_path, DIR=str(folder), VEHICLE="van01"), aws) == 0, capsys.readouterr().err
    (key,) = [k for k in aws.payload() if k.endswith("/upload.json")]
    paths = [f["path"] for f in json.loads(aws.stores[RESTRICTED].objects[key])["files"]]
    local = up.RIG.upload_plan(folder)["units"]
    keys = up.RIG.recording_units(paths)[0]
    assert [u["kind"] for u in keys] == [u["kind"] for u in local] == ["bag_dir", "file"]
    assert keys[0]["path"] == "dir-00"
    assert [len(u["files"]) for u in keys] == [len(u["files"]) for u in local], paths
    # a reserved name, here inside a bag folder whose metadata.yaml names it
    assert up.safe_names({"a": "bag/upload.json", "b": "bag/_upload.json", "c": "x.mcap"})[0] == {
        "a": "bag/__upload.json",
        "b": "bag/_upload.json",
        "c": "x.mcap",
    }


def test_a_taken_drive_id_gives_the_next_one_and_a_retry_resumes_it(tmp_path, drive, capsys):
    aws = Aws()
    _records(aws)
    aws.stores[LAKE].objects["catalog/drives/clash1.json"] = b'{"drive_id": "clash1", "status": "erased"}'
    assert up.main(_env(tmp_path, DIR=str(drive), VEHICLE="van01", DRIVE="clash1"), aws) == 0
    out = capsys.readouterr()
    assert "the drive ID clash1 holds another drive" in out.err and "DRIVE_ID=clash1-r1" in out.out
    # the same files with their own rig file
    rig = tmp_path / "rig.yaml"
    rig.write_text(DC.render_rig_yaml(REV))
    ids = []
    for env in ({"VEHICLE": "van01"}, {"RIG": str(rig)}, {"RIG": str(rig)}):
        assert up.main(_env(tmp_path, DIR=str(drive), **env), aws) == 0, capsys.readouterr().err
        ids.append(next(ln[9:] for ln in capsys.readouterr().out.splitlines() if ln.startswith("DRIVE_ID=")))
    assert ids[0] != ids[1] == ids[2]


def test_each_file_goes_up_from_the_file_of_its_sha256_and_never_through_a_link(tmp_path, drive, capsys, monkeypatch):
    """A changed file stops the upload before rig.yaml, which starts the job. PUT_MAX 1 sends every file on the
    multipart path."""
    monkeypatch.setattr(up, "PUT_MAX", 1)
    secret = tmp_path / "secret"
    (secret / "bag").mkdir(parents=True)
    for name in ("front.mcap", "bag/bag.db3"):
        (secret / name).write_bytes(b"operator only")

    def link(d, name):
        shutil.rmtree(d / name) if (d / name).is_dir() else (d / name).unlink()
        (d / name).symlink_to(secret / name)

    def upload(case):
        d, aws = tmp_path / case, Aws()
        shutil.copytree(drive, d)
        _records(aws)
        return d, aws

    d, aws = upload("plain")
    assert up.main(_env(tmp_path, DIR=str(d), VEHICLE="van01"), aws) == 0, capsys.readouterr().err
    objects = aws.stores[RESTRICTED].objects
    (key,) = [k for k in objects if k.endswith("/upload.json")]
    listed = json.loads(objects[key])
    assert {
        hashlib.sha256(objects[key[: -len("upload.json")] + f["path"]]).hexdigest() == f["sha256"]
        for f in listed["files"] + listed["masks"]
    } == {True}
    # a link after the listing and before the sha256 pass
    d, aws = upload("before-sha256")
    check = up.rig_check
    monkeypatch.setattr(up, "rig_check", lambda *a, **kw: (check(*a, **kw), link(d, "front.mcap")))
    assert up.main(_env(tmp_path, DIR=str(d), VEHICLE="van01"), aws) == 2
    assert "front.mcap: it cannot be opened without following a symbolic link" in capsys.readouterr().err
    assert aws.log == []
    monkeypatch.setattr(up, "rig_check", check)
    # a bag folder replaced by a link after the sha256 pass
    d, aws = upload("after-sha256")
    send = up.send
    monkeypatch.setattr(up, "send", lambda *a: ((d / "bag").is_symlink() or link(d, "bag"), send(*a)))
    assert up.main(_env(tmp_path, DIR=str(d), VEHICLE="van01"), aws) == 2
    assert "The upload stopped at this file" in capsys.readouterr().err and aws.payload() == []
    monkeypatch.setattr(up, "send", send)
    # a file written in place while it goes up
    d, aws = upload("in-place")
    store, put = aws.stores[RESTRICTED], aws.stores[RESTRICTED].upload

    def write_then_upload(body, key, content_type):
        if key.endswith("/front.mcap"):
            with open(d / "front.mcap", "r+b") as f:
                f.write(b"X")
        put(body, key, content_type)

    store.upload = write_then_upload
    assert up.main(_env(tmp_path, DIR=str(d), VEHICLE="van01"), aws) == 2
    assert "front.mcap: it changed while it went up" in capsys.readouterr().err
    assert not [k for k in aws.payload() if k.endswith(("/upload.json", "/rig.yaml"))]
    # a link in any part of the path or of RIG is refused before anything is read
    (tmp_path / "rig.yaml").write_text(DC.render_rig_yaml(REV))
    (tmp_path / "via").symlink_to(tmp_path)
    for env in (
        {"DIR": str(tmp_path / "via/plain"), "VEHICLE": "van01"},
        {"DIR": str(drive), "RIG": str(tmp_path / "via/rig.yaml")},
    ):
        with pytest.raises(up.Refused, match="symbolic link|links are not followed"):
            up.request(_env(tmp_path, **env))


def test_own_rig_file_and_own_names_go_up_without_a_source_record(tmp_path, capsys):
    """The built-in `own` policy warns. Key names follow recording_rig key_name."""
    folder = tmp_path / "Drive 1"
    (folder / "Session 1").mkdir(parents=True)
    _bag(tmp_path / "f", StoragePlugin.MCAP)
    shutil.move(str(tmp_path / "f/f.mcap"), folder / "Session 1/Front Cam.MCAP")
    (folder / ".DS_Store").write_bytes(b"x")
    rig = tmp_path / "rig.yaml"
    rig.write_text("schema_version: 1\nsensors:\n  imu: {type: imu, topic: /imu, rate_hz: 100}\n")
    aws = Aws()
    env = {k: v for k, v in _env(tmp_path, DIR=str(folder), RIG=str(rig)).items() if k != "SOURCE"}
    assert up.main({**env, "DRY_RUN": "1"}, aws) == 0
    out = capsys.readouterr()
    assert "warning: no source record catalog/sources/own.json: the built-in policy" in out.err, out.err
    assert "name in the key: Session 1/Front Cam.MCAP -> Session_1/Front_Cam.mcap" in out.err
    assert "OS file, not uploaded: .DS_Store" in out.err and "/Session_1/Front_Cam.mcap (" in out.out, out
    assert "rig.yaml: the rig file RIG" in out.out and "drive d" in out.out
    one = folder / "Session 1/Front Cam.MCAP"
    assert up.main({**env, "DIR": str(one)}, aws) == 0, capsys.readouterr().err
    assert [k.rsplit("/", 1)[1] for k in aws.payload() if k.endswith(".mcap")] == ["Front_Cam.mcap"]
    (key,) = [k for k in aws.payload() if k.endswith("/rig.yaml")]
    assert aws.stores[RESTRICTED].objects[key] == rig.read_bytes() and key.startswith("raw/source=own/")
    (folder / "Session_1").mkdir()
    (folder / "Session_1/Front_Cam.mcap").write_bytes(b"x")
    aws.log.clear()
    assert up.main(env, aws) == 2
    assert "name_collision:Session_1/Front_Cam.mcap" in capsys.readouterr().err and aws.log == []
    video = _mp4(tmp_path / "Front Cam (1).MOV", 1_700_000_000)
    assert up.main(_env(tmp_path, FILE=str(video), CAMERA="front"), aws) == 0, capsys.readouterr().err
    assert aws.payload()[-1].endswith("/front.mp4")
    aws.catalogue(("sources", {**SOURCE, "source": "fleet", "catalog_rig": True}))
    assert up.main({**env, "DIR": str(one), "SOURCE": "fleet"}, aws) == 2
    assert "takes its rig from the catalogue" in capsys.readouterr().err


def _mp4(path, created_s, seconds=4):
    """ftyp and a moov box with an mvhd (version 0)."""
    mvhd = struct.pack(">4sB3sIIII", b"mvhd", 0, b"\0\0\0", created_s + up.MAC_EPOCH_S, 0, 1000, seconds * 1000)
    mvhd = struct.pack(">I", 4 + len(mvhd) + 80) + mvhd + b"\0" * 80
    path.write_bytes(
        struct.pack(">I4s4sI4s", 20, b"ftyp", b"isom", 0, b"isom") + struct.pack(">I4s", 8 + len(mvhd), b"moov") + mvhd
    )
    return path


def test_a_video_takes_its_time_base_from_the_mp4_and_goes_up_after_its_records(tmp_path, capsys):
    video = _mp4(tmp_path / "VID_20231114.mp4", 1_700_000_000)
    with open(video, "rb") as f:
        assert up.mp4_times(f) == (T0_NS, 4 * 10**9)
    aws = Aws()
    readable = {
        **SOURCE,
        "drive_id_format": "readable",
        "metadata_policy": "month-only",
        "no_person_identifiable": True,
    }
    aws.catalogue(("sources", readable), ("vehicles", VEHICLE))
    assert up.main(_env(tmp_path, FILE=str(video), CAMERA="front", VEHICLE="van01"), aws) == 0, capsys.readouterr().err
    did = "van01-20231114-221320"
    raw = f"raw/source=own/drive_id={did}/"
    assert aws.log == [
        (LAKE, f"catalog/drives/{did}.json"),
        (RESTRICTED, raw + "upload.json"),
        (RESTRICTED, f"private/drives/{did}.json"),
        (RESTRICTED, raw + "front.mp4"),
    ]
    shared = json.loads(aws.stores[LAKE].objects[f"catalog/drives/{did}.json"])
    assert shared["month"] == "2023-11" and "date" not in shared and shared["duration_s"] == 4.0
    # START overrides the mp4's clock. A video takes no rig.
    assert (
        up.request(_env(tmp_path, FILE=str(video), CAMERA="front", START="2024-01-01T00:00:00Z")).start_ns
        == 1_704_067_200 * 10**9
    )
    for kw in ({"MOUNT": "kit-m001"}, {"CAMERA": ""}, {"START": "yesterday"}):
        with pytest.raises(up.Refused):
            up.request(_env(tmp_path, FILE=str(video), **{"CAMERA": "front", **kw}))
    # a long file list: upload.json drops the sha256 and the times to stay a readable record
    big = {
        "files": [{"path": f"part-{i:04d}.mcap", "bytes": 1, "sha256": "0" * 64} for i in range(1500)],
        "masks": [],
        "units": [{"path": "x", "t_start_ns": 0, "t_end_ns": 1}] * 1500,
    }
    slim = json.loads(up.upload_body(big))
    assert len(slim["files"]) == 1500 and "sha256" not in slim["files"][0] and slim["units"] == []


def test_an_upload_stops_before_an_anonymisation_it_would_not_get(tmp_path, capsys):
    """The checks of the anonymisation and the recording queue come before any write."""
    video = _mp4(tmp_path / "front.mp4", 1_700_000_000)
    files = up._anon()["FILES"]
    on = tmp_path / "cdk-anon.json"
    on.write_text(json.dumps({"context": {"anonymise": True}}))
    cases = [
        ({"ingest/anonymise-job-queue": "anon-queue"}, files[1:], {}, "lacks " + files[0]),
        ({}, (), {"PAI_CDK_JSON": str(on)}, "the video would reach clips/ unblurred"),
    ]
    for params, models, env, why in cases:
        aws = Aws(params)
        aws.catalogue(("sources", SOURCE))
        for f in models:
            aws.stores[LAKE].objects[up._anon()["PREFIX"] + f] = b"m"
        assert up.main({**_env(tmp_path, FILE=str(video), CAMERA="front"), **env}, aws) == 1
        assert why in capsys.readouterr().err and aws.log == []
    aws = Aws({"ingest/anonymise-job-queue": "anon-queue"})
    aws.catalogue(("sources", SOURCE))
    for f in files:
        aws.stores[LAKE].objects[up._anon()["PREFIX"] + f] = b"m"
    assert up.main(_env(tmp_path, FILE=str(video), CAMERA="front"), aws) == 0
    folder = tmp_path / "rec"
    _bag(folder / "bag", StoragePlugin.SQLITE3)
    aws = Aws({"ingest/recording-job-queue": None})
    _records(aws)
    assert up.main(_env(tmp_path, DIR=str(folder), VEHICLE="van01"), aws) == 1
    assert "no recording queue" in capsys.readouterr().err and aws.log == []


def test_a_payload_goes_up_on_its_own_client_with_more_attempts_and_fewer_parts_at_once(monkeypatch):
    """For a large recording on an operator's uplink. The records keep the store's client."""
    import io

    import boto3

    made, sent = [], []

    class Client:
        def upload_fileobj(self, body, bucket, key, ExtraArgs=None, Config=None):
            sent.append((bucket, key, body.read(), ExtraArgs, Config))

    class Session:
        """Only a region: the credentials are boto3's own chain (AWS_PROFILE), as the records'."""

        def __init__(self, region_name=None):
            self.region = region_name

        def client(self, service, region_name=None, config=None):
            made.append((service, self.region, region_name, config))
            return Client()

    monkeypatch.setattr(boto3.session, "Session", Session)
    records = object()
    store = up.UploadStore(RESTRICTED, "us-east-2", client=records)
    store.upload(io.BytesIO(b"payload"), "raw/x.mcap", "application/octet-stream")
    store.upload(io.BytesIO(b"again"), "raw/y.mcap", "video/mp4")
    assert [m[:3] for m in made] == [("s3", "us-east-2", "us-east-2")]
    # total_max_attempts counts the first attempt too (botocore's max_attempts counts the retries only)
    assert made[0][3].retries == {"mode": "standard", "total_max_attempts": up.PART_ATTEMPTS}
    assert [(b, k, d, a) for b, k, d, a, _ in sent] == [
        (RESTRICTED, "raw/x.mcap", b"payload", {"ContentType": "application/octet-stream"}),
        (RESTRICTED, "raw/y.mcap", b"again", {"ContentType": "video/mp4"}),
    ]
    # the classic client reads each part once and in order, as _Hashed needs
    assert {(c.max_request_concurrency, c.preferred_transfer_client) for *_, c in sent} == {
        (up.PARTS_AT_ONCE, "classic")
    }
    assert store._client() is records and up.PART_ATTEMPTS > 4

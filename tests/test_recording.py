"""The operator's recordings (ROS bags, MCAP), from the probe to the NCore export (docs/design/multi-sensor-ingest.md).

Each recording is synthetic, from rosbags' own writers. S3 runs on LakeS3, an in-memory versioned bucket."""

from __future__ import annotations

import ast
import base64
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image
from rosbags import rosbag1, rosbag2
from rosbags.rosbag2 import StoragePlugin
from rosbags.rosbag2.storage_mcap import McapReader
from rosbags.typesys import Stores, get_typestore
from rosbags.typesys.store import Typestore

import cfn
from helpers import CLI, ROOT, fake_aws_env, load_module, pins_env
from pipeline_cli.lib import ingest, pins as pins_lib
from stacks import layout, pins
from stacks.ops_stack import queue_watched

BUCKET = "lake"
HUMBLE = get_typestore(Stores.ROS2_HUMBLE)
NOETIC = get_typestore(Stores.ROS1_NOETIC)
T0_NS = 1_700_000_000 * 10**9  # a product: the hygiene scan reads 12-digit literals as account IDs
IMU = "sensor_msgs/msg/Imu"
STRING = "std_msgs/msg/String"


@pytest.fixture
def rec(monkeypatch):
    """recording.py, imported as the job imports it."""
    monkeypatch.syspath_prepend(str(ROOT / "containers/recording"))
    import recording

    return recording


def _split_module():
    return load_module("split_job", ROOT / "containers/curation/split.py")


# --- an in-memory data lake -----------------------------------------------------------------------------------
class S3Error(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class _Body:
    def __init__(self, data: bytes):
        self._data = data

    def read(self, n: int = -1) -> bytes:
        return self._data if n < 0 else self._data[:n]


def _crc32(data: bytes) -> str:
    return base64.b64encode(zlib.crc32(data).to_bytes(4, "big")).decode()


class LakeS3:
    """A versioned bucket with a new ETag per write, for the restricted bucket and the catalogue.
    Thread-safe: the job uploads lidar frames from a pool."""

    def __init__(self):
        self.versions: dict[str, list[tuple[str, str, bytes]]] = {}
        self.calls: list[tuple[str, str, dict]] = []
        self.after_put = None  # callable(key) after each PutObject: a later run's write
        self._n = 0
        self._lock = threading.Lock()

    def upload(self, key: str, data: bytes | str) -> str:
        data = data.encode() if isinstance(data, str) else bytes(data)
        with self._lock:
            self._n += 1
            self.versions.setdefault(key, []).append((f"v{self._n}", f'"e{self._n}"', data))
            return f"v{self._n}"

    def _version(self, key: str, version_id: str | None = None):
        for v in reversed(self.versions.get(key, [])):
            if version_id in (None, v[0]):
                return v
        raise S3Error("NoSuchKey")

    def head_object(self, Bucket, Key, VersionId=None, ChecksumMode=None):
        self.calls.append(("head", Key, {"VersionId": VersionId, "ChecksumMode": ChecksumMode}))
        try:
            vid, etag, data = self._version(Key, VersionId)
        except S3Error:
            raise S3Error("404") from None
        crc = {"ChecksumCRC32": _crc32(data)} if ChecksumMode == "ENABLED" else {}  # S3's stored CRC32 of one PUT
        return {"ContentLength": len(data), "ETag": etag, "VersionId": vid, **crc}

    def get_object(self, Bucket, Key, VersionId=None, Range=None):
        self.calls.append(("get", Key, {"VersionId": VersionId, "Range": Range}))
        vid, etag, data = self._version(Key, VersionId)
        if Range:
            a, b = map(int, Range.removeprefix("bytes=").split("-"))
            data = data[a : b + 1]
        return {"Body": _Body(data), "ETag": etag, "VersionId": vid}

    def put_object(
        self, Bucket, Key, Body, IfMatch=None, IfNoneMatch=None, ChecksumCRC32=None, Tagging=None, Metadata=None, **_
    ):
        self.calls.append(("put", Key, {"IfMatch": IfMatch, "Tagging": Tagging, "Metadata": Metadata}))
        if IfMatch is not None and (Key not in self.versions or self._version(Key)[1] != IfMatch):
            raise S3Error("PreconditionFailed")
        if IfNoneMatch == "*" and Key in self.versions:
            raise S3Error("PreconditionFailed")
        if ChecksumCRC32 is not None and ChecksumCRC32 != _crc32(bytes(Body)):
            raise S3Error("BadDigest")
        vid = self.upload(Key, Body)
        written = {"ETag": self._version(Key)[1], "VersionId": vid}
        if self.after_put:
            self.after_put(Key)
        return written

    def upload_file(self, Filename, Bucket, Key, ExtraArgs=None):
        self.calls.append(("put", Key, dict(ExtraArgs or {})))
        self.upload(Key, open(Filename, "rb").read())

    def download_file(self, Bucket, Key, Filename, ExtraArgs=None):
        self.calls.append(("get", Key, dict(ExtraArgs or {})))
        Path(Filename).write_bytes(self._version(Key)[2])

    def copy_object(self, Bucket, Key, CopySource):
        self.calls.append(("copy", Key, dict(CopySource)))
        self.upload(Key, self._version(CopySource["Key"], CopySource.get("VersionId"))[2])

    def json(self, key: str):
        return json.loads(self._version(key)[2])

    def puts(self) -> list[str]:
        """Keys in the order they were written."""
        return [key for op, key, _ in self.calls if op in ("put", "copy")]

    def keys(self, prefix: str = "") -> list[str]:
        return sorted(k for k in self.versions if k.startswith(prefix))


# --- a drive and its job events ------------------------------------------------------------------------------------
SRC, DRIVE = "own", "dr-test1"
RAW = f"raw/source={SRC}/drive_id={DRIVE}/"
VAL, QUA = f"validated/source={SRC}/drive_id={DRIVE}/", f"quarantine/source={SRC}/drive_id={DRIVE}/"
EVENT_TIME = "2026-10-30T10:00:00Z"


def active_drive(lake: LakeS3, kind: str = "recording", status: str = "active") -> None:
    """The drive's catalogue record (the jobs' fence reads it)."""
    lake.upload(
        f"catalog/drives/{DRIVE}.json",
        json.dumps(
            {
                "schema_version": 1,
                "drive_id": DRIVE,
                "source": SRC,
                "kind": kind,
                "status": status,
                "cameras": ["front"],
            }
        ),
    )


def job_env(monkeypatch, event: str = "e-1", job: str = "job-1") -> str:
    """Set the env of a rule-started ingest job. Returns the run ID that it derives."""
    for k, v in (
        ("PAI_EVENT_TIME", EVENT_TIME),
        ("PAI_EVENT_ID", event),
        ("AWS_BATCH_JOB_ID", job),
        ("AWS_BATCH_JOB_ATTEMPT", "1"),
        ("AWS_REGION", "us-east-2"),
    ):
        monkeypatch.setenv(k, v)
    return layout.derive_run_id(1793354400000, event)  # EVENT_TIME in ms


def status_of(lake: LakeS3, stage: str, run_id: str) -> dict:
    return lake.json(layout.status_key(stage, run_id))


# --- synthetic recordings -------------------------------------------------------------------------------------
def _header(ts, t_ns: int, frame: str):
    T = ts.types
    stamp = T["builtin_interfaces/msg/Time"](sec=t_ns // 10**9, nanosec=t_ns % 10**9)
    return T["std_msgs/msg/Header"](**({"seq": 0} if ts is NOETIC else {}), stamp=stamp, frame_id=frame)


def imu_msg(ts, t_ns: int, wz: float = 0.0):
    T = ts.types
    vec = T["geometry_msgs/msg/Vector3"]
    return T[IMU](
        header=_header(ts, t_ns, "imu"),
        orientation=T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0),
        orientation_covariance=np.zeros(9),
        angular_velocity=vec(x=0.0, y=0.0, z=wz),
        angular_velocity_covariance=np.zeros(9),
        linear_acceleration=vec(x=0.0, y=0.0, z=9.8),
        linear_acceleration_covariance=np.zeros(9),
    )


def small_drive(ts) -> list[tuple[str, str, int, object]]:
    """One second: /imu at 100 Hz and /note (an unsupported type) twice, in log order."""
    msgs = [("/imu", IMU, T0_NS + i * 10**7, imu_msg(ts, T0_NS + i * 10**7)) for i in range(100)]
    msgs += [("/note", STRING, T0_NS + i * 5 * 10**8, ts.types[STRING](data="hi")) for i in (0, 1)]
    return sorted(msgs, key=lambda m: m[2])


def write_ros2(path, plugin, msgs, ts=HUMBLE, msgdefs: dict | None = None):
    """A ROS 2 bag directory (metadata.yaml + <name>.mcap|.db3)."""
    with rosbag2.Writer(path, version=9, storage_plugin=plugin) as w:
        conns = {}
        for topic, typ, t, msg in msgs:
            if topic not in conns:
                conns[topic] = w.add_connection(topic, typ, typestore=ts, **(msgdefs or {}).get(topic, {}))
            w.write(conns[topic], t, ts.serialize_cdr(msg, typ))
    return path


def write_ros1(path, msgs):
    with rosbag1.Writer(path) as w:
        conns = {}
        for topic, typ, t, msg in msgs:
            if topic not in conns:
                conns[topic] = w.add_connection(topic, typ, typestore=NOETIC)
            w.write(conns[topic], t, NOETIC.serialize_ros1(msg, typ))
    return path


def bare(bag_dir, suffix: str):
    """The storage file of a one-file bag directory, moved out of it (a bare .mcap / .db3)."""
    out = bag_dir.parent / f"{bag_dir.name}{suffix}"
    shutil.move(str(bag_dir / f"{bag_dir.name}{suffix}"), out)
    shutil.rmtree(bag_dir)
    return out


IMU_RIG = {"schema_version": 1, "sensors": {"imu": {"type": "imu", "topic": "/imu", "rate_hz": 100}}}


def local_mcap(tmp_path, msgs, **kw) -> Path:
    """tmp_path/rec with one MCAP of msgs."""
    (tmp_path / "rec").mkdir()
    mcap = bare(write_ros2(tmp_path / "drive", StoragePlugin.MCAP, msgs, **kw), ".mcap")
    shutil.move(str(mcap), tmp_path / "rec/a.mcap")
    return tmp_path / "rec"


def run_local(rec, capsys, folder: Path, rig: dict, *args) -> tuple[int, dict]:
    """recording.py run --local-dir -> (exit code, printed verdict)."""
    rig_file = folder.parent / "rig.yaml"
    rig_file.write_text(json.dumps(rig))
    capsys.readouterr()
    code = rec.main(["run", "--local-dir", str(folder), "--rig", str(rig_file), *args])
    return code, json.loads(capsys.readouterr().out)


def upload_tree(lake: LakeS3, local, prefix: str) -> dict[str, dict]:
    """Upload a file or a directory under <prefix>. Returns the HeadObject table."""
    files = [local] if local.is_file() else sorted(p for p in local.rglob("*") if p.is_file())
    table = {}
    for f in files:
        key = f"{prefix}/{f.name}" if local.is_file() else f"{prefix}/{f.relative_to(local).as_posix()}"
        lake.upload(key, f.read_bytes())
        r = lake.head_object(Bucket=BUCKET, Key=key)
        table[key] = {"bytes": r["ContentLength"], "etag": r["ETag"], "version_id": r["VersionId"]}
    return table


FORMATS = {  # case: (writer, unit kind, format, profile, summary_source, encoding)
    "mcap": (
        lambda d: bare(write_ros2(d / "drive", StoragePlugin.MCAP, small_drive(HUMBLE)), ".mcap"),
        "file",
        "mcap",
        "ros2",
        "mcap-summary",
        "cdr",
    ),
    "db3": (
        lambda d: bare(write_ros2(d / "drive", StoragePlugin.SQLITE3, small_drive(HUMBLE)), ".db3"),
        "file",
        "rosbag2-sqlite3",
        "ros2",
        "sqlite-tables",
        "cdr",
    ),
    "bag_dir": (
        lambda d: write_ros2(d / "drive", StoragePlugin.MCAP, small_drive(HUMBLE)),
        "bag_dir",
        "mcap",
        "ros2",
        "rosbag2-metadata",
        "cdr",
    ),
    "ros1": (
        lambda d: write_ros1(d / "drive.bag", small_drive(NOETIC)),
        "file",
        "rosbag1",
        "ros1",
        "rosbag1-index",
        "ros1",
    ),
}


@pytest.mark.parametrize("case", sorted(FORMATS))
def test_probe_reads_each_format_through_s3_path(rec, tmp_path, case):
    """Each GetObject is pinned to the HeadObject version. A .db3 goes through rosbags' apsw VFS with the
    untrusted-file settings."""
    from recording_s3 import S3Path

    write, kind, fmt, profile, summary, encoding = FORMATS[case]
    local = write(tmp_path)
    lake = LakeS3()
    key = f"raw/d1/{local.name}"
    table = upload_tree(lake, local, key if local.is_dir() else "raw/d1")
    path = S3Path(lake, BUCKET, key, table)

    m = rec.probe(path, kind, {"uri": f"s3://{BUCKET}/{key}"})
    assert (m["format"], m["profile"], m["summary_source"], m["reasons"]) == (fmt, profile, summary, [])
    assert (m["message_count"], m["start_ns"], m["end_ns"]) == (102, T0_NS, T0_NS + 99 * 10**7)
    by_topic = {c["topic"]: c for c in m["channels"]}
    assert by_topic["/imu"] == {
        "topic": "/imu",
        "type": IMU,
        "encoding": encoding,
        "count": 100,
        "definition": "embedded",
        "rate_hz_approx": round(100 / 0.99, 3),
        "supported": True,
    }
    assert (by_topic["/note"]["type"], by_topic["/note"]["supported"]) == (STRING, False)

    gets = [c for c in lake.calls if c[0] == "get"]
    assert gets and all(kw["VersionId"] == table[k]["version_id"] for _, k, kw in gets)
    if case == "db3":
        reader, _ = rec.open_unit(path, kind)
        try:
            con = reader.storage.dbconn
            assert con.open_vfs == "rpathvfs"  # rosbags' read-only VFS over RPath (S3Path is not a pathlib.Path)
            assert con.execute("PRAGMA trusted_schema").fetchall() == [(0,)]
            assert con.execute("PRAGMA cell_size_check").fetchall() == [(1,)]
        finally:
            reader.close()


def _patch(data: bytes, offset: int, new: bytes) -> bytes:
    return data[:offset] + new + data[offset + len(new) :]


def test_probe_refuses_mcap_without_summary_or_ros2_profile(rec, tmp_path, monkeypatch):
    """Without a summary rosbags would scan the whole file."""
    monkeypatch.setattr(McapReader, "meta_scan", lambda self: pytest.fail("rosbags scanned the whole file"))
    data = bare(write_ros2(tmp_path / "drive", StoragePlugin.MCAP, small_drive(HUMBLE)), ".mcap").read_bytes()
    no_summary = _patch(data, len(data) - 37 + 9, struct.pack("<Q", 0))
    i = data.index(b"ros2", 8, 64)
    ros1 = _patch(data, i, b"ros1")
    lake = LakeS3()
    active_drive(lake)
    for name, body, reason in (
        ("a.mcap", no_summary, "no_summary"),
        ("b.mcap", ros1, "unsupported_mcap_profile:ros1"),
        ("c.mcap", data, None),
    ):
        run_id = job_env(monkeypatch, event=f"e-{name}")
        lake.upload(RAW + name, body)
        assert rec.main(["probe", "--bucket", BUCKET, "--catalog", BUCKET, "--key", RAW + name], s3=lake) == (
            0 if reason is None else 1
        )
        m = lake.json(f"{VAL if reason is None else QUA}{name}.qc.json")
        assert (m["reasons"], m["source"]["version_id"]) == (
            [reason] if reason else [],
            lake.versions[RAW + name][-1][0],
        )
        assert (m["run_id"], m["drive_id"], m["file"]) == (run_id, DRIVE, name)
        # the span only, no epoch start or end (the source's metadata_policy)
        assert ("start_ns" in m, "end_ns" in m, m["span_ns"]) == (False, False, 0 if reason else 99 * 10**7)
        st = status_of(lake, "probe", run_id)
        assert (st["status"], st["verdict"], st["drive_ids"], st["sources"]) == (
            "succeeded",
            "fail" if reason else "pass",
            [DRIVE],
            [SRC],
        )


@pytest.mark.parametrize(
    "key",
    [
        RAW + "../x.mcap",
        RAW + "a%2F.mcap",  # unquoted before the check: a/.mcap
        RAW + "a.mp4",
        "raw/source=own/drive_id=d.1/a.mcap",
        VAL + "a.mcap",
    ],
)
def test_bad_probe_keys_exit_2_and_write_nothing(rec, monkeypatch, key):
    lake = LakeS3()
    active_drive(lake)
    job_env(monkeypatch)
    lake.upload(key, b"x")
    assert rec.main(["probe", "--bucket", BUCKET, "--catalog", BUCKET, "--key", key], s3=lake) == 2
    assert not [c for c in lake.calls if c[0] in ("put", "get")]


@pytest.mark.parametrize("case", ["no_record", "erasing", "no_event"])
def test_a_fenced_drive_or_a_start_without_its_event_writes_nothing(rec, monkeypatch, case):
    """An erased drive's late upload, or a start by hand, leaves nothing behind."""
    lake = LakeS3()
    if case != "no_record":
        active_drive(lake, status="erasing" if case == "erasing" else "active")
    job_env(monkeypatch)
    if case == "no_event":
        monkeypatch.delenv("PAI_EVENT_ID")
    lake.upload(RAW + "a.mcap", b"x")
    lake.upload(RAW + "rig.yaml", "{}")
    assert rec.main(["probe", "--bucket", BUCKET, "--catalog", BUCKET, "--key", RAW + "a.mcap"], s3=lake) == 2
    assert rec.main(["run", "--bucket", BUCKET, "--catalog", BUCKET, "--rig-key", RAW + "rig.yaml"], s3=lake) == 2
    assert not [c for c in lake.calls if c[0] in ("put", "copy")]


def test_drive_ids_paths_and_units(rec):
    import recording_rig as rig

    assert [d for d in ("d1", "Drive_2-x", "0") if rig.DRIVE_ID.fullmatch(d)] == ["d1", "Drive_2-x", "0"]
    assert not [d for d in ("-d", "_d", "d.1", "d/1", "", "d 1") if rig.DRIVE_ID.fullmatch(d)]
    assert all(rig.REL_PATH.fullmatch(p) for p in ("a.mcap", "bag_1/bag_1_0.db3", "x-1/y.z/c.bag"))
    assert not [
        p
        for p in ("../a.mcap", "a/../b.mcap", ".a.mcap", "a//b.mcap", "/a.mcap", "a b.mcap", "a?.mcap")
        if rig.REL_PATH.fullmatch(p)
    ]
    units, skipped, errors = rig.recording_units(
        [
            "front.mcap",
            "bag/metadata.yaml",
            "bag/bag_0.mcap",
            "bag/bag_1.mcap",
            "notes.txt",
            "rig.yaml",
            "masks/cam.png",
            "old/a b.bag",
        ]
    )
    assert [(u["path"], u["kind"], u["files"]) for u in units] == [
        ("bag", "bag_dir", ["bag/bag_0.mcap", "bag/bag_1.mcap", "bag/metadata.yaml"]),
        ("front.mcap", "file", ["front.mcap"]),
        ("old/a b.bag", "file", ["old/a b.bag"]),
    ]
    assert (skipped, errors) == (["masks/cam.png", "notes.txt", "rig.yaml"], ["bad_path:old/a b.bag"])
    _, _, errors = rig.recording_units(["metadata.yaml", "x_0.mcap", "inner/metadata.yaml", "inner/y.db3"])
    assert errors == ["nested_bag_dir:inner"]


def _rule(res: dict, prefix: str) -> dict:
    (rule,) = [r["Properties"] for lid, r in res.items() if lid.startswith(prefix) and r["Type"] == "AWS::Events::Rule"]
    return rule


def _job_def(res: dict, prefix: str) -> dict:
    (jd,) = [
        r["Properties"] for lid, r in res.items() if lid.startswith(prefix) and r["Type"] == "AWS::Batch::JobDefinition"
    ]
    return jd


def _event_env(target: dict) -> dict[str, str]:
    """{variable: event path} that a rule's Batch target gives its job."""
    t = target["InputTransformer"]
    pairs = re.findall(r'"Name"\s*:\s*"(\w+)"\s*,\s*"Value"\s*:\s*<([\w-]+)>', t["InputTemplate"])
    return {name: t["InputPathsMap"][field] for name, field in pairs}


def test_the_restricted_rules_name_their_bucket_carry_their_event_and_hold_no_equals_sign(full_asm):
    """The event's time and ID give the run ID. No pattern holds '=': the event's key may be URL-encoded.
    -c ingestTriggers=false pauses them."""
    from stacks.ingest_stack import CODE_PREFIX

    res = full_asm.templates["PhysicalAiAutoIngest"]["Resources"]
    rules = {
        lid: r["Properties"]
        for lid, r in res.items()
        if r["Type"] == "AWS::Events::Rule" and not lid.startswith("OnRestoreCompleted")
    }  # log-only rule, no ingest trigger
    assert rules and not [
        w for r in rules.values() for w in r["EventPattern"]["detail"]["object"]["key"] if "=" in w["wildcard"]
    ]
    for rid in ("OnRawUpload", "OnRecordingFile", "OnRigFile", "OnValidated"):
        rule = _rule(res, rid)
        assert "restrictedbucket" in cfn.render(rule["EventPattern"]["detail"]["bucket"]["name"]).lower(), rid
        target = rule["Targets"][0]
        if "BatchParameters" in target:  # drive_catalog.event_run_id reads them
            env = _event_env(target)
            assert (env["PAI_EVENT_TIME"], env["PAI_EVENT_ID"]) == ("$.time", "$.id"), rid
        else:  # a GPU job's state machine (pai-auto-anonymise) passes them on as PAI_EVENT_TIME / _ID
            assert {"$.time", "$.id"} <= set(target["InputTransformer"]["InputPathsMap"].values()), rid
    # the jobs' code prefix holds the pins.env copy that `pai pins deployed` reads
    assert {row[3] for row in pins_lib.DEPLOYED if row[0] == "PhysicalAiAutoIngest"} == {CODE_PREFIX + "pins.env"}
    # the register wait comes from the job timeout and attempts: a run past it reads as lost
    dc = load_module("drive_catalog_wait", ROOT / "scripts/drive_catalog.py")
    for jd, stage in (
        ("QcJobDef", "qc"),
        ("ProbeJobDef", "probe"),
        ("RecordingJobDef", "extract"),
        ("SplitJobDef", "split"),
    ):
        job = _job_def(res, jd)
        assert job["Timeout"]["AttemptDurationSeconds"] == dc.JOB_LIMIT_MIN[stage] * 60, jd
        assert job["RetryStrategy"]["Attempts"] == dc.JOB_ATTEMPTS[stage], jd
    off = cfn.synth({**cfn.ALL_FLAGS, "ingestTriggers": "false"}).templates["PhysicalAiAutoIngest"]["Resources"]
    assert {_rule(off, rid)["State"] for rid in rules} == {"DISABLED"}


def test_recordings_gate_wiring(default_asm, full_asm):
    """A probe FAIL (exit 1) is not retried."""
    off = default_asm.templates["PhysicalAiAutoIngest"]["Resources"]
    assert not [lid for lid in off if lid.startswith(("Probe", "Recording", "OnRecordingFile", "OnRigFile", "Ncore"))]
    res = full_asm.templates["PhysicalAiAutoIngest"]["Resources"]
    rule = _rule(res, "OnRecordingFile")
    assert rule["EventPattern"]["detail"]["object"]["key"] == [
        {"wildcard": "raw/*.mcap"},
        {"wildcard": "raw/*.bag"},
        {"wildcard": "raw/*.db3"},
    ]
    (target,) = rule["Targets"]
    assert cfn.base_id(target["Arn"]["Fn::GetAtt"][0]) == "QcQueue"
    assert cfn.base_id(target["BatchParameters"]["JobDefinition"]["Ref"]) == "ProbeJobDef"
    probe = _job_def(res, "ProbeJobDef")
    assert probe["RetryStrategy"] == {
        "Attempts": 4,
        "EvaluateOnExit": [  # in this order: a reclaimed task has the exit code 137 too
            {"Action": "RETRY", "OnStatusReason": "Your Spot Task was interrupted*"},
            {"Action": "EXIT", "OnExitCode": "1*"},
            {"Action": "EXIT", "OnExitCode": "2*"},
        ],
    }
    command = probe["ContainerProperties"]["Command"][2]
    assert _event_env(target)["PROBE_KEY"] == "$.detail.object.key" and "$PROBE_KEY" in command, "the uploaded key"

    rule = _rule(res, "OnRigFile")
    assert rule["EventPattern"]["detail"]["object"]["key"] == [{"wildcard": "raw/*/rig.yaml"}]
    (target,) = rule["Targets"]
    assert cfn.base_id(target["Arn"]["Fn::GetAtt"][0]) == "RecordingQueue"
    assert cfn.base_id(target["BatchParameters"]["JobDefinition"]["Ref"]) == "RecordingJobDef"
    job = _job_def(res, "RecordingJobDef")
    props = job["ContainerProperties"]
    assert job["RetryStrategy"]["Attempts"] == 1
    assert _event_env(target)["RIG_KEY"] == "$.detail.object.key" and "$RIG_KEY" in props["Command"][2], "the rig key"
    assert {e["Name"] for e in props["Environment"]} == {"QC_BUCKET", "RESTRICTED_BUCKET"}
    # the FAILED-job alert knows CloudFormation's queue names
    # pragma: allowlist nextline secret  CDK-style queue names
    assert queue_watched("PhysicalAiAutoIngest-RecordingQueue1A2B3C4D") and queue_watched("RecordingQueue1A2B3C4D-x")


def test_the_recording_jobs_read_past_the_payload_deny(full_asm):
    ingest_stack = full_asm.templates["PhysicalAiAutoIngest"]
    (deny,) = [
        st
        for r in full_asm.templates["PhysicalAiAutoDataLake"]["Resources"].values()
        if r["Type"] == "AWS::S3::BucketPolicy"
        for st in r["Properties"]["PolicyDocument"]["Statement"]
        if st.get("Sid") == "DenyPayloadReads"
    ]
    exempt = deny["Condition"]["ArnNotEquals"]["aws:PrincipalArn"]
    for role in ("ProbeJobRole", "RecordingJobRole", "NcoreJobRole"):
        name = ingest_stack["Resources"][cfn.role_logical_id(ingest_stack, role)]["Properties"]["RoleName"]
        assert f"arn:aws:iam::{cfn.TEST_ACCOUNT}:role/{name}" in exempt, role


def test_the_recording_job_runs_on_demand_with_https_egress_only(full_asm):
    """It reads raw/ and writes unblurred video. On demand only: a reclaim would restart the whole pass."""
    res = full_asm.templates["PhysicalAiAutoIngest"]["Resources"]
    (ce,) = [
        r["Properties"]
        for lid, r in res.items()
        if lid.startswith("RecordingCe") and r["Type"] == "AWS::Batch::ComputeEnvironment"
    ]
    assert ce["ComputeResources"]["Type"] == "FARGATE"
    (sg_ref,) = ce["ComputeResources"]["SecurityGroupIds"]
    sg = res[sg_ref["Fn::GetAtt"][0]]["Properties"]
    assert cfn.base_id(sg_ref["Fn::GetAtt"][0]) == "RecordingSg" and not sg.get("SecurityGroupIngress")
    assert [(e["IpProtocol"], e["FromPort"], e["ToPort"]) for e in sg["SecurityGroupEgress"]] == [("tcp", 443, 443)]
    (queue,) = [
        r["Properties"]
        for lid, r in res.items()
        if lid.startswith("RecordingQueue") and r["Type"] == "AWS::Batch::JobQueue"
    ]
    assert [cfn.base_id(o["ComputeEnvironment"]["Fn::GetAtt"][0]) for o in queue["ComputeEnvironmentOrder"]] == [
        "RecordingCe"
    ]


def _top_level_imports(path: Path) -> set[str]:
    """The modules that a file imports at load time."""
    names, todo = set(), list(ast.parse(path.read_text(encoding="utf-8")).body)
    while todo:
        node = todo.pop()
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            todo += [c for c in ast.iter_child_nodes(node) if isinstance(c, ast.stmt)]
    return names


def test_each_ingest_job_gets_the_modules_that_its_files_import():
    """A job copies only its own file list to /tmp: a missing import fails it with ModuleNotFoundError."""
    from stacks import ingest_stack as I

    dirs = ["containers/recording", "scripts/transfer_ncore", "containers/dataset_import", "scripts", "stacks"]
    local = {}
    for d in reversed(dirs):  # the first folder wins
        local.update({p.stem: p for p in (ROOT / d).glob("*.py")})
    jobs = {
        "NCORE_FILES": I.NCORE_FILES,
        "NCORE_EXPORT_FILES": I.NCORE_EXPORT_FILES,
        "NCORE_SAMPLES_FILES": I.NCORE_SAMPLES_FILES,
        "DATASET_IMPORT_FILES": I.DATASET_IMPORT_FILES,
        "RECORDING_FILES": I.RECORDING_FILES,
    }
    missing = [
        f"{job}: {name} imports {mod}"
        for job, files in jobs.items()
        for name in files
        if name.endswith(".py") and name[:-3] in local
        for mod in sorted(_top_level_imports(local[name[:-3]]) & local.keys())
        if f"{mod}.py" not in files
    ]
    assert not missing, missing


def test_the_ncore_jobs_install_the_cpu_torch_first_and_read_the_blurred_videos(full_asm):
    """nvidia-ncore pulls the CUDA torch unless the CPU torch pin comes first."""
    res = full_asm.templates["PhysicalAiAutoIngest"]["Resources"]
    cpu_torch = pins.pip_install(pins.NCORE_TORCH_PIP, index_url=pins.TORCH_CPU_INDEX_URL)
    ncore_pip = pins.pip_install(pins.INGEST_NCORE_PIP)
    ncore = _job_def(res, "NcoreJobDef")
    assert ncore["RetryStrategy"]["Attempts"] == 1 and ncore["Timeout"] == {"AttemptDurationSeconds": 2 * 3600}
    command = ncore["ContainerProperties"]["Command"][2]
    assert command.startswith(cpu_torch) and ncore_pip in command, "the CPU torch pin first"
    only = cfn.synth({"recordings": "true"}).templates["PhysicalAiAutoIngest"]["Resources"]
    only_command = _job_def(only, "NcoreJobDef")["ContainerProperties"]["Command"][2]
    assert "--camera-source anonymised" in command and "--camera-source extracted" in only_command, "camera source"
    # export: each GPU Region's artifacts bucket in its env
    export = _job_def(res, "NcoreExportJobDef")
    assert export["RetryStrategy"]["Attempts"] == 1 and export["Timeout"] == {"AttemptDurationSeconds": 3600}
    env = {e["Name"]: e["Value"] for e in export["ContainerProperties"]["Environment"]}
    assert env["NCORE_EXPORT_TARGETS"] == f"us-east-2=pai-auto-artifacts-{cfn.TEST_ACCOUNT}-us-east-2-an"
    # samples: the export job's role and targets, the NCore reader's pins
    samples = _job_def(res, "NcoreSamplesJobDef")
    role = cfn.role_logical_id(full_asm.templates["PhysicalAiAutoIngest"], "NcoreExportJobRole")
    assert samples["ContainerProperties"]["JobRoleArn"] == {"Fn::GetAtt": [role, "Arn"]}
    assert samples["RetryStrategy"]["Attempts"] == 1 and samples["Timeout"] == {"AttemptDurationSeconds": 3600}
    command = samples["ContainerProperties"]["Command"][2]
    assert command.startswith(cpu_torch) and ncore_pip in command, "the CPU torch pin first"
    samples_env = {e["Name"]: e["Value"] for e in samples["ContainerProperties"]["Environment"]}
    assert samples_env["NCORE_EXPORT_TARGETS"] == env["NCORE_EXPORT_TARGETS"]
    # the NCore pins of `launch autolabel` (pins/pip/pcdet) agree with the NCore job's
    pcdet = {p for p in pins_env()["PIN_PCDET_PIP"].split() if p.startswith(("nvidia-ncore==", "numpy=="))}
    assert len(pcdet) == 2 and pcdet <= set(pins.INGEST_NCORE_PIP)


# --- the rig file and `data upload` (design D3) ---------------------------------------------------------
CAMERA_INFO = "sensor_msgs/msg/CameraInfo"
CHANNELS = [
    {"topic": "/cam", "type": "sensor_msgs/msg/CompressedImage"},
    {"topic": "/cam_info", "type": CAMERA_INFO},
    {"topic": "/imu", "type": IMU},
    {"topic": "/odom", "type": "nav_msgs/msg/Odometry"},
]
RIG = {
    "schema_version": 1,
    "poses": "odom",
    "sensors": {
        "cam": {"type": "camera", "topic": "/cam", "rate_hz": 10, "intrinsics": "/cam_info"},
        "imu": {"type": "imu", "topic": "/imu", "rate_hz": 100},
        "odom": {"type": "odometry", "topic": "/odom", "rate_hz": 50, "required": False},
    },
}


def _rig_errors(rig: dict, fmt: str = "mcap", masks: tuple[str, ...] = ()) -> tuple[dict | None, list[str]]:
    import recording_rig

    manifests = [{"format": fmt, "channels": CHANNELS}]
    return recording_rig.check_rig(yaml.safe_dump(rig), manifests, lambda sid: sid in masks)


def _with(path: str, value, base: dict | None = None):
    """RIG (or base) with one dotted path set. None removes the key."""
    rig = json.loads(json.dumps(base or RIG))
    *parents, last = path.split(".")
    d = rig
    for k in parents:
        d = d[k]
    if value is None:
        d.pop(last)
    else:
        d[last] = value
    return rig


def test_a_valid_rig_is_normalized_with_its_defaults(rec):
    rig, errors = _rig_errors(RIG)
    assert errors == [] and rig["schema_version"] == 1
    # schema_version is the only version key
    assert _rig_errors({**_with("schema_version", None), "rig_version": 1})[1] == [
        "unknown_key:rig_version",
        "missing_key:schema_version",
    ]
    assert {k: rig[k] for k in ("ros_distro", "rig_frame", "time", "transforms", "poses")} == {
        "ros_distro": "humble",
        "rig_frame": "base_link",
        "time": "header",
        "transforms": [],
        "poses": "odom",
    }
    assert rig["sensors"]["cam"] == {
        "type": "camera",
        "topic": "/cam",
        "rate_hz": 10,
        "required": True,
        "frame": None,
        "time": "header",
        "intrinsics": "/cam_info",
        "rectified": False,
        "shutter": "global",
        "readout_us": None,
        "stamp": None,
        "ego_mask": False,
    }
    assert rig["sensors"]["odom"]["required"] is False
    # required defaults to true for the cameras and the poses sensor only
    default = _rig_errors(_with("sensors.odom.required", None))[0]["sensors"]
    assert {sid: s["required"] for sid, s in default.items()} == {"cam": True, "imu": False, "odom": True}
    rolling = _with("sensors.cam.shutter", "rolling_top_to_bottom")
    rolling["sensors"]["cam"].update(readout_us=30000, stamp="end", ego_mask=True)
    assert _rig_errors(rolling, masks=("cam",))[1] == []
    lidar = {"type": "lidar", "topic": "/cam", "rate_hz": 10}
    rig, _ = _rig_errors({**RIG, "sensors": {"lidar_top": lidar}})
    assert {k: rig["sensors"]["lidar_top"][k] for k in ("point_time", "deskewed", "intensity")} == {
        "point_time": None,
        "deskewed": False,
        "intensity": {"field": "intensity", "scale": 1.0},
    }


@pytest.mark.parametrize(
    "rig,fmt,error",
    [
        (_with("sensors.imu.colour", "red"), "mcap", "unknown_key:sensors.imu.colour"),
        (_with("frame_rate", 10), "mcap", "unknown_key:frame_rate"),
        ({**RIG, "sensors": {**RIG["sensors"], "Cam": RIG["sensors"]["cam"]}}, "mcap", "bad_id:Cam"),
        (
            {**RIG, "sensors": {**RIG["sensors"], "world": {"type": "imu", "topic": "/imu2", "rate_hz": 1}}},
            "mcap",
            "reserved_id:world",
        ),
        (_with("sensors.imu.topic", "/imu_missing"), "mcap", "topic_missing:/imu_missing"),
        (_with("sensors.cam.topic", "/imu"), "mcap", "type_not_supported:/imu:sensor_msgs/msg/Imu"),
        (_with("sensors.cam.intrinsics", "/imu"), "mcap", "intrinsics_not_camera_info:/imu"),
        (
            _with("sensors.cam.shutter", "rolling_top_to_bottom"),
            "mcap",
            "rolling_shutter_needs_readout_us_and_stamp:cam",
        ),
        (_with("sensors.cam.ego_mask", True), "mcap", "ego_mask_missing:masks/cam.png"),
        (_with("poses", "imu"), "mcap", "poses_not_odometry:imu"),
        (_with("sensors.imu.rate_hz", 0), "mcap", "bad_value:sensors.imu.rate_hz"),
        (_with("schema_version", None), "mcap", "missing_key:schema_version"),
        (_with("schema_version", 2), "mcap", "bad_value:schema_version"),
        (_with("vehicle_bbox", {"centroid": [0, 0, 0], "dim": [4.8, 0, 1.5]}), "mcap", "bad_value:vehicle_bbox.dim"),
        (_with("ros_distro", "humble"), "rosbag1", "ros_distro_not_ros1:humble"),
        (_with("ros_distro", "noetic"), "mcap", "ros_distro_not_ros2:noetic"),
    ],
)
def test_rig_errors(rec, rig, fmt, error):
    _, errors = _rig_errors(rig, fmt)
    assert error in errors, errors


def test_upload_skips_os_files_and_what_a_bag_folder_does_not_name(rec, tmp_path):
    """A rig.yaml in a bag folder would start a job of its own. Each skip has a note."""
    import recording_rig as rig

    drive = tmp_path / "drive"
    write_ros2(drive / "bag", StoragePlugin.SQLITE3, small_drive(HUMBLE))
    for junk in (
        "bag/.DS_Store",
        "bag/._bag.db3",
        ".DS_Store",
        "Thumbs.db",
        "bag/desktop.ini",
        "bag/rig.yaml",
        "bag/front.mp4",
    ):
        (drive / junk).write_bytes(b"x")
    plan = rig.upload_plan(drive)
    assert (plan["errors"], [key for _, key, _ in plan["files"]]) == ([], ["bag/bag.db3", "bag/metadata.yaml"])
    assert {n for n in plan["notes"] if n.startswith("OS file")} == {
        f"OS file, not uploaded: {p}"
        for p in (".DS_Store", "Thumbs.db", "bag/.DS_Store", "bag/._bag.db3", "bag/desktop.ini")
    }
    assert "not named in bag/metadata.yaml, not uploaded: bag/rig.yaml" in plan["notes"]
    assert "not named in bag/metadata.yaml, not uploaded: bag/front.mp4" in plan["notes"]
    (tmp_path / "junk").mkdir()
    (tmp_path / "junk/._drive.mcap").write_bytes(b"x")
    assert ingest.has_recording(str(drive)) and not ingest.has_recording(str(tmp_path / "junk"))


# --- checks, verdict and quarantine (design D6) -----------------------------------------------------------------
@pytest.fixture
def chk(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "containers/recording"))
    import recording_checks

    return recording_checks


@pytest.mark.parametrize(
    "key",
    [
        RAW + "sub/rig.yaml",
        "raw/source=own/drive_id=d.1/rig.yaml",
        RAW + "rig.yml",
        VAL + "rig.yaml",
        "raw/../rig.yaml",
    ],
)
def test_bad_rig_keys_exit_2_and_write_nothing(rec, monkeypatch, key):
    job_env(monkeypatch)
    lake = LakeS3()
    assert rec.main(["run", "--bucket", BUCKET, "--catalog", BUCKET, "--rig-key", key], s3=lake) == 2
    assert lake.calls == []


SERIES_FAULTS = {  # sensor c of three 10 Hz sensors over 20 s: ((log_us, stamp_us) change, reason, fails)
    "gap": (lambda log, st: (np.delete(log, range(51, 70)), np.delete(st, range(51, 70))), "gaps:c:2.0s", False),
    "backwards": (
        lambda log, st: (log, np.where(np.isin(np.arange(len(st)), [20, 60, 100, 140, 180]), st - 250_000, st)),
        "monotonic:c:0.0250",
        True,
    ),
    "offset_18s": (lambda log, st: (log, st - 18 * 10**6), "sensor_offsets:c:18000", True),
    "offset_200ms": (lambda log, st: (log, st - 200_000), "sensor_offsets:c:200", False),
    "rate_low": (
        lambda log, st: (log[0] + np.arange(160) * 125_000, log[0] - 20_000 + np.arange(160) * 125_000),
        "rate:c:8.0<9.0",
        False,
    ),
    "zero_stamps": (lambda log, st: (log, np.zeros_like(st)), "stamp:c:200:log_time", False),
}


@pytest.mark.parametrize("fault", sorted(SERIES_FAULTS))
def test_series_checks_fail_with_reasons(chk, fault):
    """Only a backwards time and an offset above 1 s fail, and never on a required: false sensor."""

    def judge(change, required: bool):
        log = T0_NS // 1000 + np.arange(200) * 100_000 + 20_000
        series = {"a": (log, log - 20_000), "b": (log + 1_000, log - 19_000), "c": change(log.copy(), log - 20_000)}
        span = max(int(lg.max()) for lg, _ in series.values()) - min(int(lg.min()) for lg, _ in series.values())
        findings, medians = [], {}
        for sid, (lg, st) in series.items():
            m, f = chk.sensor_checks(sid, lg, st, 10.0, "header", span, 1.0)
            findings += f
            if "latency_ms" in m:
                medians[sid] = m["latency_ms"]["median"]
        findings += chk.sensor_offsets(medians)[1]
        rig = {"sensors": {sid: {"required": required or sid != "c"} for sid in series}}
        return chk.verdict(findings, rig)

    assert judge(lambda log, st: (log, st), True) == ("PASS", [], [])
    change, reason, fails = SERIES_FAULTS[fault]
    verdict, reasons, warnings = judge(change, True)
    assert (verdict, reason in reasons, reason in warnings) == (
        ("FAIL", True, False) if fails else ("PASS", False, True)
    )
    verdict, reasons, warnings = judge(change, False)
    assert (verdict, reasons) == ("PASS", []) and reason in warnings


def test_timing_warns_so_the_video_keeps_its_clips(chk):
    """A latency spread of 496 ms (limit 200) and a clock lag only warn, but both block NCore."""
    cam = "camera_front_wide_120fov"
    stamp = T0_NS // 1000 + np.round(np.arange(334) * 1e6 / 16.7).astype(np.int64)
    latency = np.full(334, 17_900)
    latency[:17], latency[-17:] = 6_700, 502_600
    m, found = chk.sensor_checks(cam, stamp + latency, stamp, 16.7, "header", int(stamp[-1] - stamp[0]), 1.0)
    assert (m["latency_ms"], m["gaps"]) == ({"p1": 6.7, "median": 17.9, "p99": 502.6}, 0)
    found += chk.clock_findings((cam, "imu"), {"status": "fail", "lag_ms": 45.0})
    reasons = [f"latency:{cam}:spread:496", f"clock:{cam}/imu:45ms"]
    assert chk.verdict(found, {"sensors": {cam: {"required": True}, "imu": {"required": True}}}) == (
        "PASS",
        [],
        reasons,
    )
    assert chk.ncore_readiness("PASS", found) == (False, reasons)


def test_a_known_recording_delay_is_no_clock_offset(chk):
    """A LiDAR that logs after its 100 ms sweep and cameras that log after 50 ms do not block NCore when the clock check
    confirms a camera; a camera with an offset of its own still does, and so does a delay that nothing confirms."""
    medians = {"front": 48.0, "rear": 56.0, "lidar": 100.0, "imu": 3.0}
    cameras, sweep = ["front", "rear"], {"lidar": 98.0}
    clock = [{"pair": ["front", "imu"], "status": "ok"}, {"pair": ["rear", "imu"], "status": "weak_peak"}]
    known = chk.known_delays(medians, cameras, sweep, clock)
    measured, found = chk.sensor_offsets(medians, known)
    assert measured == medians and found == []
    assert chk.sensor_offsets(medians)[1]
    assert _reasons(chk.sensor_offsets({**medians, "rear": 136.0}, known)[1])[0].startswith("sensor_offsets:rear:")
    unconfirmed = chk.known_delays(medians, cameras, sweep, clock[1:])
    assert _reasons(chk.sensor_offsets(medians, unconfirmed)[1])[0].startswith("sensor_offsets:")
    far = chk.sensor_offsets({**medians, "rear": 1200.0}, known)[1]  # above the FAIL limit also with known delays
    assert [f.warn for f in far] == [False] and far[0].reason.startswith("sensor_offsets:rear:")


def low_turning_drive(chk, cameras, turning=7.6, **change) -> dict:
    """The measured checks of a drive whose gyro and cameras cover it, and whose clock check is inconclusive. change:
    {sensor: its metrics} or rates=<n>."""
    rates = change.pop("rates", 600)
    row = {"status": "inconclusive", "seconds": turning, "rates": rates}
    sensors = {sid: {"coverage": 0.99, "max_gap_s": 0.0} for sid in (*cameras, "imu")}
    return {
        "clock": [{"pair": [c, "imu"], **row} for c in cameras],
        "turning_s": turning,
        "sensors": {**sensors, **change},
    }


def offsets_of(chk, medians, sweep, cameras, measured) -> list:
    low = chk.low_turning(cameras, measured) is not None
    return chk.checked_offsets(medians, cameras, {"lidar": sweep}, measured["clock"], low)[2]


def test_a_drive_that_turns_too_little_stays_ready_and_one_camera_with_another_delay_still_blocks(chk):
    """Below clock_min_excited_s of rotation no camera clock can be checked. The common delay of the cameras then
    counts as known; a camera that differs from the others, and a LiDAR with an offset, still block NCore."""
    medians = {"front": 48.0, "rear": 56.0, "side": 50.0, "lidar": 100.0, "imu": 3.0}
    cameras = ["front", "rear", "side"]
    low = low_turning_drive(chk, cameras, 9.9)
    assert chk.low_turning(cameras, low) == 9.9 and offsets_of(chk, medians, 98.0, cameras, low) == []
    assert offsets_of(chk, {**medians, "rear": 136.0}, 98.0, cameras, low)
    assert offsets_of(chk, {**medians, "lidar": 200.0}, 98.0, cameras, low)
    enough = low_turning_drive(chk, cameras, 10.0)
    assert chk.low_turning(cameras, enough) is None and offsets_of(chk, medians, 98.0, cameras, enough)


@pytest.mark.parametrize("cameras", [["front"], ["front", "rear", "side"]])
@pytest.mark.parametrize(
    "delay, result",
    [(45, "ready"), (100, "ready"), (101, "blocks"), (300, "blocks"), (450, "blocks"), (1200, "fails")]
    + [(18045, "fails"), (-60, "blocks")],
)
def test_an_unconfirmed_delay_of_the_cameras_counts_only_as_far_as_readout_and_encoding_explain_it(
    chk, cameras, delay, result
):
    """An offset that every camera shares (or the offset of the only one) cannot be told from a delay. Above
    unconfirmed_delay_max_ms it blocks NCore, and above max_sensor_offset_fail_ms it fails the drive when the sensor that
    the reason names is required: here every sensor is."""
    medians = {**dict.fromkeys(cameras, 3.0 + delay), "lidar": 100.0, "imu": 3.0}
    found = offsets_of(chk, medians, 98.0, cameras, low_turning_drive(chk, cameras))
    verdict, _, _ = chk.verdict(found, {"sensors": {sid: {"required": True} for sid in medians}})
    ready, _ = chk.ncore_readiness(verdict, found)
    assert (verdict, ready) == {"ready": ("PASS", True), "blocks": ("PASS", False), "fails": ("FAIL", False)}[result]


@pytest.mark.parametrize("cameras, verdict", [(["front"], "FAIL"), (["front", "rear", "side"], "PASS")])
def test_a_shared_offset_above_the_fail_limit_never_reaches_ncore_with_the_default_required_sensors(
    chk, cameras, verdict
):
    """By default the cameras are required, a LiDAR and an IMU are not. With three cameras their offset is the median,
    so the reason names the LiDAR and is a warning. The latency of each camera blocks NCore then."""
    medians = {**dict.fromkeys(cameras, 1203.0), "lidar": 100.0, "imu": 3.0}
    found = offsets_of(chk, medians, 98.0, cameras, low_turning_drive(chk, cameras))
    stamp = T0_NS // 1000 + np.arange(600) * 100_000
    for sid in cameras:
        found += chk.sensor_checks(sid, stamp + 1_203_000, stamp, 10, "header", int(stamp[-1] - stamp[0]), 1.0)[1]
    rig = {"sensors": {sid: {"required": sid in cameras} for sid in medians}}
    assert chk.verdict(found, rig)[0] == verdict and not chk.ncore_readiness(verdict, found)[0]


@pytest.mark.parametrize(
    "medians",
    [
        {"a": 10.0, "b": 40.0, "odom": 45.0, "imu": 2.0},
        {"a": 5.0, "b": 30.0, "c": 35.0, "odom": 45.0, "imu": 2.0},
    ],
)
def test_an_unconfirmed_delay_never_makes_good_offsets_worse(chk, medians):
    """The offsets are inside the limit as they are. To take out the delay of the cameras would move them away from the
    late odometry."""
    cameras = [sid for sid in medians if len(sid) == 1]
    low = low_turning_drive(chk, cameras)
    assert chk.low_turning(cameras, low) is not None and offsets_of(chk, medians, 0.0, cameras, low) == []


def test_the_job_warns_about_low_turning_and_keeps_the_drive_ready(rec):
    """The checks of the job from the read-through series to the findings: 5 s of rotation in 60 s, cameras that log
    after 48 ms and a LiDAR that logs after its sweep."""
    t = T0_NS // 1000 + np.arange(600) * 100_000
    gyro_t = T0_NS // 1000 + np.arange(6000) * 10_000
    gyro_w = np.where((gyro_t - gyro_t[0] >= 10_000_000) & (gyro_t - gyro_t[0] < 15_000_000), 0.3, 0.0)
    rig = {"poses": None, "sensors": {}}
    for sid, kind, rate in (("cam", "camera", 10), ("lidar", "lidar", 10), ("imu", "imu", 100)):
        rig["sensors"][sid] = {"type": kind, "topic": f"/{sid}", "rate_hz": rate, "time": "header"}
    rig["sensors"]["lidar"] |= {"deskewed": False, "point_time": {"field": "t"}}

    def series(s, ms):
        return {"log_us": (s + ms * 1000).tolist(), "stamp_us": s.tolist(), "frame_id": "f", "undecodable": 0}

    rates = {"cam": 1, "t0": t[:-1], "t1": t[1:], "rate": np.zeros(599), "undecoded": 0}

    def checked(camera_ms):
        found = {
            "series": {"cam": series(t, camera_ms), "lidar": series(t, 100), "imu": series(gyro_t, 3)},
            "camera_info": {},
            "imu": "imu",
            "rotation": {"imu": (gyro_t, gyro_w)},
            "tracks": {"cam": SimpleNamespace(**rates)},
        }
        measured, first = rec._sensor_findings(found, rig)
        done = {
            "calibration": {"sensors": {sid: {"T_sensor_rig": None} for sid in rig["sensors"]}},
            "sensors": {sid: {"frames": 600} for sid in rig["sensors"]},
            "inputs": {"lidar": {"t_us": t, "start_us": t, "end_us": t + 98_000, "ground_xyz": np.empty((0, 3))}},
        }
        out, found = rec._output_findings(rig, measured, done)
        reasons = _reasons(first + found)
        return measured["turning_s"], out["known_delays_ms"]["cam"], reasons

    turning, delay, reasons = checked(60)
    assert (turning, delay) == (5.0, 57.0) and "low_turning:5.0s" in reasons
    assert not [r for r in reasons if r.startswith("sensor_offsets:")]
    _, delay, reasons = checked(300)
    assert delay == 0.0 and "low_turning:5.0s" in reasons
    assert [r for r in reasons if r.startswith("sensor_offsets:")]


@pytest.mark.parametrize(
    "change",
    [
        {"imu": {"count": 0}, "turning": 0.0},  # an IMU without messages
        {"imu": {"coverage": 0.13, "max_gap_s": 0.0}},  # a gyro that stops after 8 s of 60 s
        {"imu": {"coverage": 0.99, "max_gap_s": 20.0}},
        {"front": {"coverage": 0.13, "max_gap_s": 0.0}},
        {"rates": 2},  # few features, or images that do not decode
    ],
)
def test_missing_data_is_no_low_turning(chk, change):
    measured = low_turning_drive(chk, ["front"], **change)
    assert chk.low_turning(["front"], measured) is None
    assert offsets_of(chk, {"front": 90.0, "lidar": 100.0, "imu": 3.0}, 98.0, ["front"], measured)


def test_the_turning_time_counts_the_whole_gyro_series(chk):
    t, w = np.arange(0, 60, 0.01) * 1e6, np.zeros(6000)
    w[1000:1500] = -0.3
    assert chk.turning_s(t, w) == 5.0 and chk.turning_s([], []) == 0.0


def test_an_offset_that_a_camera_shares_with_the_gyro_is_not_a_known_delay(chk):
    """The clock check proves that a camera and the gyro have one clock, not that it is the clock of the log times. A
    drive whose sensors all have the same offset (GPS time against UTC) has no spread; a gyro and a camera 45 ms behind
    hide no camera that is 90 ms behind."""
    cameras, clock = ["front", "rear"], [{"pair": ["front", "imu"], "status": "ok"}]

    def found(medians, sweep):
        return chk.sensor_offsets(medians, chk.known_delays(medians, cameras, {"lidar": sweep}, clock))[1]

    gps = {"front": 18048.0, "rear": 18056.0, "lidar": 18100.0, "imu": 18003.0}
    assert found(gps, 98.0) == []
    assert _reasons(found({"front": 45.0, "rear": 90.0, "lidar": 0.0, "imu": 45.0}, 0.0))


def test_a_lidar_sweep_is_the_time_from_the_stamp_to_the_last_point_up_to_one_period(chk):
    lidar, t = {"rate_hz": 10}, np.arange(5) * 100_000
    assert [chk.lidar_sweep_ms(lidar, t, t + d) for d in (98_000, 0, -98_000, 250_000)] == [98.0, 0.0, 0.0, 100.0]


def test_only_a_lidar_with_accepted_point_times_has_a_known_sweep(rec):
    """A LiDAR that logs 80 ms late: its sweep explains that only when lidar_timing accepts its point times. Rejected
    times, or a LiDAR without point_time, give no known delay, so the offset still blocks NCore."""
    t = T0_NS // 1000 + np.arange(20) * 100_000
    point_time = {"field": "t", "unit": "ns", "relative_to": "header"}

    def offsets(end_us, point_time=point_time):
        lidar = {"type": "lidar", "rate_hz": 10, "time": "header", "deskewed": False, "point_time": point_time}
        rig = {"poses": "odom", "sensors": {"lidar": lidar, "odom": {"type": "odometry", "time": "header"}}}
        measured = {
            "sensors": {"lidar": {"latency_ms": {"median": 80.0}}, "odom": {"latency_ms": {"median": 0.0}}},
            "clock": [],
        }
        cal = {sid: {"T_sensor_rig": None} for sid in rig["sensors"]}
        done = {
            "calibration": {"sensors": cal},
            "sensors": {sid: {"frames": 20} for sid in rig["sensors"]},
            "inputs": {"lidar": {"t_us": t, "start_us": t, "end_us": end_us, "ground_xyz": np.empty((0, 3))}},
        }
        out, found = rec._output_findings(rig, measured, done)
        return out["known_delays_ms"], [r for r in _reasons(found) if r.startswith("sensor_offsets:")]

    assert offsets(t + 80_000) == ({"lidar": 80.0}, [])
    for known, blocked in (offsets(t + 80_000_000), offsets(t, None)):
        assert known == {} and blocked


def test_a_recording_over_an_hour_fails(rec, tmp_path, capsys):
    long = [("/imu", IMU, T0_NS + t * 10**9, imu_msg(HUMBLE, T0_NS + t * 10**9)) for t in (0, 3601)]
    rig = {"schema_version": 1, "sensors": {"imu": {"type": "imu", "topic": "/imu", "rate_hz": 1}}}
    code, v = run_local(rec, capsys, local_mcap(tmp_path, long), rig)
    assert (code, v["verdict"], v["reasons"]) == (1, "FAIL", ["too_long:3601"])


def _reasons(findings) -> list[str]:
    return [f.reason for f in findings]


def test_camera_frames_and_poses_decide_ncore_readiness_only(chk):
    """The NCore job leaves a *_skipped camera out. Missing poses block NCore but do not fail the drive."""
    optical = np.array([[0, 0, 1, 1.5], [-1, 0, 0, 0], [0, -1, 0, 1.2], [0, 0, 0, 1]], float)
    c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
    pitched = optical.copy()
    pitched[:3, :3] = optical[:3, :3] @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])  # 20° about the camera's x
    intr = {"model": "opencv-pinhole"}
    for T, angle, reasons in (
        (optical, 0.0, []),
        (pitched, 20.0, []),
        (np.eye(4), 90.0, ["camera_frame_not_optical_skipped:cam"]),
    ):
        m, f = chk.camera_frame("cam", {"intrinsics": intr, "T_sensor_rig": T.tolist()})
        assert (m["down_angle_deg"], _reasons(f)) == (angle, reasons)
    _, uncalibrated = chk.camera_frame("cam", {"intrinsics": None, "T_sensor_rig": None})
    assert _reasons(uncalibrated) == ["no_intrinsics_skipped:cam", "no_T_sensor_rig_skipped:cam"]

    identity = {"T_sensor_rig": np.eye(4).tolist()}
    assert chk.poses_checks("odom", {"count": 500, "rate_hz": 50.0, "max_gap_s": 0.0}, identity) == []
    assert _reasons(
        chk.poses_checks("odom", {"count": 50, "rate_hz": 5.0, "max_gap_s": 0.8}, {"T_sensor_rig": None})
    ) == ["poses:odom:rate:5.0<10", "poses:odom:gap:0.8s", "poses:odom:no_T_sensor_rig"]
    assert _reasons(chk.poses_checks(None, None, None)) == ["poses:missing"]

    findings = uncalibrated + chk.poses_checks(None, None, None)
    assert chk.verdict(findings, {"sensors": {"cam": {"required": True}}}) == ("PASS", [], _reasons(uncalibrated))
    assert chk.ncore_readiness("PASS", findings) == (False, ["poses:missing"])
    assert chk.ncore_readiness("PASS", uncalibrated) == (True, [])
    assert chk.ncore_readiness("PASS", []) == (True, []) and chk.ncore_readiness("FAIL", []) == (False, [])
    assert chk.ncore_input({"verdict": "PASS", "ncore_ready": True, "ncore_blockers": []}) == []
    for doc in (
        {"verdict": "RUNNING"},
        {"verdict": "FAIL", "ncore_ready": False},
        {"verdict": "PASS"},
        {"verdict": "PASS", "ncore_ready": False, "ncore_blockers": ["poses:missing"]},
    ):
        assert chk.ncore_input(doc), doc


def test_rig_origin_lidar_timing_and_gnss_only_warn(chk):
    a = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    ground = np.c_[8 * np.cos(a), 8 * np.sin(a), np.zeros(200)]
    scene = np.r_[ground, ground[:50] + [0, 0, 1.5], [[0.5, 0.0, -0.3]]]  # obstacles, and a point under the car
    m, f = chk.rig_origin(scene)
    assert (m["ground_z_m"], f) == (0.0, [])
    m, f = chk.rig_origin(scene - [0, 0, 0.35])
    assert (m["ground_z_m"], _reasons(f)) == (-0.35, ["rig_origin_not_on_ground:-0.35"])

    t = 1_700_000_000 * 10**6 + np.arange(100) * 100_000
    lidar = {"rate_hz": 10, "point_time": {"field": "t", "unit": "us", "relative_to": "header"}}
    m, f = chk.lidar_timing("top", lidar, t, t, t + 99_000)
    assert (m["outside_frame"], f) == (0, [])
    _, f = chk.lidar_timing("top", lidar, t, t, t + 99_000 * 1000)  # nanoseconds read as microseconds
    assert _reasons(f) == ["lidar_timing:top:outside_frame:1.000"]
    _, f = chk.lidar_timing("top", {**lidar, "point_time": None}, t, t, t)
    assert _reasons(f) == ["lidar_timing_approximate:top"]

    fix, cov, known = np.zeros(100, int), np.ones(100), np.full(100, 2)
    m, f = chk.gnss_checks("gnss", fix, cov, cov, known)
    assert (m, f) == ({"messages": 100, "fix_share": 1.0, "sigma_m": 1.0}, [])
    _, f = chk.gnss_checks("gnss", np.r_[fix[:80], -np.ones(20, int)], cov * 100, cov * 100, known)
    assert _reasons(f) == ["gnss:gnss:fix_share:0.80", "gnss:gnss:sigma:10.0m"]
    _, f = chk.gnss_checks("gnss", fix, cov, cov, np.zeros(100, int))
    assert _reasons(f) == ["gnss:gnss:no_covariance"]
    rig = {"sensors": {"top": {"required": True}, "gnss": {"required": True}}}
    assert chk.verdict(f, rig)[:2] == ("PASS", [])


def test_clock_lag_is_recovered_from_jittered_frames(chk):
    """D7: the camera's rotation rate per frame interval is the gyro's mean 37 ms earlier. A drive without turns is
    inconclusive, not a failure."""
    rng = np.random.default_rng(0)

    def omega(t):  # |ω| in rad/s: straight driving with six turns
        return 0.02 + sum(0.4 * np.exp(-(((t - c) / 1.5) ** 2)) for c in (5, 15, 25, 35, 45, 55))

    def mean(a, b):
        xs = np.linspace(a, b, 64)
        return np.trapezoid(omega(xs), xs) / (b - a)

    gyro_t = np.arange(0, 60, 0.005)  # 200 Hz
    t = np.arange(1, 59, 0.1) + rng.uniform(-0.005, 0.005, 580)
    t0, t1, d = t[:-1], t[1:], 0.037
    rate = np.array([mean(a - d, b - d) for a, b in zip(t0, t1)]) * (1 + 0.02 * rng.standard_normal(len(t0)))
    r = chk.clock_lag(t0 * 1e6, t1 * 1e6, rate, gyro_t * 1e6, omega(gyro_t), 0.1)
    assert abs(r["lag_ms"] - 37) < 2 and r["peak"] > 0.9 and r["status"] == "ok", r
    flat = chk.clock_lag(t0 * 1e6, t1 * 1e6, np.full(len(t0), 0.02), gyro_t * 1e6, np.full(len(gyro_t), 0.02), 0.1)
    assert flat["status"] == "inconclusive"
    assert chk.clock_findings(("cam", "imu"), flat) == [chk.Finding("clock:cam/imu:inconclusive", ("cam", "imu"), True)]


@pytest.mark.parametrize("gyro", [False, True])
def test_a_pose_that_jumps_warns_and_a_smooth_turn_does_not(chk, gyro):
    """The gyro is in an IMU frame that the rig does not know. One pose 10° off gives the warning."""
    t = np.arange(0, 20, 0.1)
    rate = np.radians(20) * np.clip((t - 5) / 3, 0, 1)
    yaw = np.cumsum(rate * 0.1)
    R_imu_rig = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])
    gyro_t = np.arange(0, 20, 0.005)
    args = (
        ((gyro_t * 1e6).astype(np.int64), np.outer(np.interp(gyro_t, t, rate), R_imu_rig.T @ [0, 0, 1])) if gyro else ()
    )

    def poses(yaw):
        T = np.tile(np.eye(4), (len(yaw), 1, 1))
        T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = np.cos(yaw), -np.sin(yaw), np.sin(yaw), np.cos(yaw)
        return T.astype(np.float32)

    warnings, q = chk.pose_quality((t * 1e6).astype(np.int64), poses(yaw), *args)
    assert warnings == [] and q["reference"] == ("gyro" if gyro else "smooth") and q["max_deg"] < 1, q
    yaw[100] += np.radians(10)
    warnings, q = chk.pose_quality((t * 1e6).astype(np.int64), poses(yaw), *args)
    assert len(warnings) == 1 and warnings[0].startswith("poses:jitter:p95=") and warnings[0].endswith(",max=10deg")
    assert q["p95_deg"] < 1 and q["limits"] == {"p95_deg": 1.0, "max_deg": 5.0}, q


def _path_poses(xy):
    T = np.tile(np.eye(4), (len(xy), 1, 1))
    T[:, :2, 3] = xy
    return T.astype(np.float32)


def test_a_path_that_jumps_or_turns_back_warns_and_names_the_clean_span(chk):
    t = np.arange(0, 30, 0.1)
    t_us = (t * 1e6).astype(np.int64)
    smooth = np.c_[5 * t, 20 * np.sin(t / 10)]
    warnings, p = chk.pose_path(t_us, _path_poses(smooth))
    assert warnings == [] and p["jumps"] == [] and p["foldbacks"] == [], p
    assert p["clean"] == {"start_s": 0.0, "end_s": 29.9} and p["start_offset_us"] == 0
    x = np.where(t < 9, 5 * t, 90 - 5 * (t - 9))  # straight, then straight back from 9 s
    xy = np.c_[x, np.zeros_like(t)]
    xy[t >= 6] += [20, 0]
    warnings, p = chk.pose_path(t_us, _path_poses(xy))
    assert [w.split(":")[1] for w in warnings] == ["jump", "foldback"], warnings
    assert any(a <= 6 <= b for a, b in p["jumps"]) and all(a >= 4 for a, _ in p["jumps"]), p
    assert len(p["foldbacks"]) == 1 and abs(p["foldbacks"][0] - 9) < 0.5, p
    assert 9 < p["clean"]["start_s"] < 11 and p["clean"]["end_s"] == 29.9
    assert p["start_offset_us"] == int(p["clean"]["start_s"] * 1e6)
    assert chk.pose_path(t_us[:2], _path_poses(xy[:2])) == ([], None)


def test_the_clean_span_lies_after_the_last_fold_back(chk):
    """AlpaSim's route runs from the rollout start to the last pose, so a turn back breaks a rollout from 0, even
    when the span before it is longer."""
    t = np.arange(0, 30, 0.1)
    x = np.where(t < 25, 5 * t, 125 - 5 * (t - 25))
    _, p = chk.pose_path((t * 1e6).astype(np.int64), _path_poses(np.c_[x, np.zeros_like(t)]))
    assert len(p["foldbacks"]) == 1 and 25 < p["clean"]["start_s"] < 27 and p["clean"]["end_s"] == 29.9, p


def test_path_warnings_name_the_clean_span_and_go_quiet_inside_it():
    from pipeline_cli.lib import recording as R

    doc = {
        "warnings": ["poses:jump:5.5-6.5s", "poses:foldback:9s", "lidar_timing_approximate"],
        "pose_path": {"clean": {"start_s": 10.5, "end_s": 29.9}, "start_offset_us": 10500000},
    }
    lines = R.path_warnings(doc)
    assert len(lines) == 2 and all("--start-offset-us 10500000" in x for x in lines), lines
    assert R.path_warnings(doc, 0) == lines
    assert R.path_warnings(doc, 12_500_000) == []
    assert R.path_warnings({"warnings": ["poses:jitter:p95=2deg,max=9deg"]}) == []
    row = R.summary("ncore", "<run-id>", {"verdict": "PASS", **doc})
    assert any("clean span 10.5-29.9 s" in m for m in row["meaning"]), row["meaning"]


def test_the_alpasim_plan_on_a_scene_of_your_own_says_how_long_the_driver_drives():
    """A rollout drives from its start plus the driver's warm-up. The warm-ups must equal the driver configs' and
    the renderers'."""
    from pipeline_cli.core import repo
    from pipeline_cli.lib import recording as R

    root = Path(__file__).resolve().parents[1]
    edge = root / "scripts/alpasim_a2e_driver/plugin/pai_alpamayo2_edge/configs/driver"
    cfgs = {"a2e_robotics_1cam": root / "scripts/alpasim_a2er_driver/plugin/pai_a2e_robotics/configs/driver"}
    for name, us in R.WARMUP_US.items():
        cfg = yaml.safe_load((cfgs.get(name, edge) / f"{name}_configs.yaml").read_text())
        assert cfg["runtime"]["simulation_config"]["force_gt_duration_us"] == us, name
    for renderer, sh in (("omnidreams", "alpasim_renderer.sh"), ("sim-auto", "sim_auto_renderer/sim_auto.sh")):
        assert f"RENDERER_A2E_FORCE_GT_US={R.RENDERER_WARMUP_US[renderer]}\n" in (root / "scripts" / sh).read_text()
    short = {"window": {"start_s": 32, "duration_s": 4, "poses_s": 3.9}}
    line, warn = R.driving_lines(short, None, "alpamayo2_edge_1cam", None, "drv1")
    assert line.startswith("driving    1.5 s of the scene's 3.9 s") and "(2.4 s, force_gt_duration_us)" in line, line
    assert (
        warn.startswith("WARNING: the driver drives less than 5 s")
        and "data ncore --drive drv1 --duration-s 20" in warn
    )
    assert "--yes" not in warn
    # the world-model renderer has its own warm-up. Other drivers get map_check's shortest, as a bound.
    assert "(2.57 s, force_gt" in R.driving_lines(short, None, "alpamayo2_edge_1cam", "omnidreams")[0]
    fgt = repo.load("scripts/map_check.py").FORCE_GT_DURATION_US
    other = R.driving_lines(short, 600_000, None, None)[0]
    assert other.startswith("driving    at most 1.6 s") and f"({round(fgt / 1e6, 2):g} s or more" in other, other
    # 20 s of poses: no warning. No window length: no line.
    assert R.driving_lines({"window": {"duration_s": 20, "poses_s": 19.9}}, None, "alpamayo2_edge_1cam", None) == [
        "driving    17.5 s of the scene's 19.9 s: after the start (0 s, --start-offset-us) and the driver's warm-up on "
        "the recorded path (2.4 s, force_gt_duration_us)"
    ]
    assert R.driving_lines({"window": {}}, None, None, None) == R.driving_lines("x", None, None, None) == []


def test_rotation_angle_from_points(chk):
    """A 2° yaw with 0.5 m forward motion through plumb_bob distortion comes back within 0.05°."""
    rng = np.random.default_rng(1)
    pts = np.c_[rng.uniform(-10, 10, 200), rng.uniform(-3, 3, 200), rng.uniform(5, 40, 200)]
    K = np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1]])
    D = np.array([-0.1, 0.02, 0.001, -0.001, 0.0])
    rvec = np.array([0.0, np.deg2rad(2.0), 0.0])
    a, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, D)
    b, _ = cv2.projectPoints(pts, rvec, np.array([0.0, 0.0, -0.5]), K, D)
    angle = chk.rotation_angle(a.reshape(-1, 2), b.reshape(-1, 2), {"model": "pinhole", "K": K, "D": D})
    assert abs(np.rad2deg(angle) - 2.0) < 0.05
    assert chk.rotation_angle(a.reshape(-1, 2)[:5], b.reshape(-1, 2)[:5], {"model": "pinhole", "K": K, "D": D}) is None


def test_frames_decode_to_reduced_gray(rec):
    """Clock-check frames: JPEG, rgb8 and bayer only, with the intrinsics scaled."""
    T = HUMBLE.types
    img = np.random.default_rng(2).integers(0, 255, (720, 1280, 3), np.uint8)
    jpeg = T["sensor_msgs/msg/CompressedImage"](
        header=_header(HUMBLE, T0_NS, "cam"),
        format="jpeg",
        data=np.frombuffer(cv2.imencode(".jpg", img)[1].tobytes(), np.uint8),
    )

    def raw(enc, data, step):
        return T["sensor_msgs/msg/Image"](
            header=_header(HUMBLE, T0_NS, "cam"),
            height=720,
            width=1280,
            encoding=enc,
            is_bigendian=0,
            step=step,
            data=data.reshape(-1),
        )

    for msg in (jpeg, raw("rgb8", img, 3 * 1280), raw("bayer_rggb8", img[:, :, 0], 1280)):
        gray, f = rec._gray(msg, 1280)
        assert (gray.shape, gray.dtype, f) == ((360, 640), np.uint8, 2)
    assert rec._gray(raw("16UC1", img[:, :, :2], 2 * 1280), 1280) is None
    # the same intrinsics as calibration.json, so both refuse the same models
    sensor = {"intrinsics": "/cam/info", "rectified": False, "shutter": "global"}
    info = {
        "width": 1280,
        "height": 720,
        "distortion_model": "plumb_bob",
        "d": [0.1, 0, 0, 0, 0],
        "k": [800, 0, 640, 0, 800, 360, 0, 0, 1],
        "r": [],
        "p": [],
    }
    cam = rec.camera_model(sensor, {"first": info})
    assert cam["model"] == "pinhole" and np.allclose(rec._scaled(cam, 2)["K"][0], [400, 0, 319.75])
    assert np.allclose(cam["D"], [0.1, 0, 0, 0, 0, 0, 0, 0])  # OpenCV order: k1 k2 p1 p2 k3 k4 k5 k6
    assert rec.camera_model(sensor, {"first": {**info, "distortion_model": "rational_polynomial"}}) is None


COMPRESSED = "sensor_msgs/msg/CompressedImage"
POINTCLOUD = "sensor_msgs/msg/PointCloud2"
ODOMETRY = "nav_msgs/msg/Odometry"
# PointCloud2 layout: (name, offset, numpy kind, PointField datatype); point_step 24 leaves 4 bytes of padding
CLOUD_FIELDS = [("x", 0, "f4", 7), ("y", 4, "f4", 7), ("z", 8, "f4", 7), ("intensity", 12, "f4", 7), ("t", 16, "u4", 6)]


def jpeg_msg(t_ns: int, gray: int, w: int, h: int, frame: str = "cam"):
    data = cv2.imencode(".jpg", np.full((h, w, 3), gray, np.uint8))[1]
    return HUMBLE.types[COMPRESSED](
        header=_header(HUMBLE, t_ns, frame), format="jpeg", data=np.frombuffer(data.tobytes(), np.uint8)
    )


def cloud_msg(t_ns: int, values, fields=CLOUD_FIELDS, big: bool = False, step: int = 24, frame: str = "lidar"):
    """A one-row PointCloud2, one point per row of values."""
    T = HUMBLE.types
    values = np.asarray(values, float)
    dt = np.dtype(
        {
            "names": [f[0] for f in fields],
            "formats": [(">" if big else "<") + f[2] for f in fields],
            "offsets": [f[1] for f in fields],
            "itemsize": step,
        }
    )
    arr = np.zeros(len(values), dt)
    for i, (name, *_ignored) in enumerate(fields):
        arr[name] = values[:, i]
    return T[POINTCLOUD](
        header=_header(HUMBLE, t_ns, frame),
        height=1,
        width=len(values),
        fields=[T["sensor_msgs/msg/PointField"](name=n, offset=o, datatype=d, count=1) for n, o, _k, d in fields],
        is_bigendian=big,
        point_step=step,
        row_step=step * len(values),
        data=np.frombuffer(arr.tobytes(), np.uint8),
        is_dense=False,
    )


def odom_msg(t_ns: int):
    T = HUMBLE.types
    vec, quat = T["geometry_msgs/msg/Vector3"], T["geometry_msgs/msg/Quaternion"]
    pose = T["geometry_msgs/msg/PoseWithCovariance"](
        pose=T["geometry_msgs/msg/Pose"](
            position=T["geometry_msgs/msg/Point"](x=0.0, y=0.0, z=0.0), orientation=quat(x=0.0, y=0.0, z=0.0, w=1.0)
        ),
        covariance=np.zeros(36),
    )
    twist = T["geometry_msgs/msg/TwistWithCovariance"](
        twist=T["geometry_msgs/msg/Twist"](linear=vec(x=5.0, y=0.0, z=0.0), angular=vec(x=0.0, y=0.0, z=0.0)),
        covariance=np.zeros(36),
    )
    return T[ODOMETRY](header=_header(HUMBLE, t_ns, "odom"), child_frame_id="base_link", pose=pose, twist=twist)


def camera_info_msg(t_ns: int, w: int, h: int, d, k, frame: str = "cam"):
    T = HUMBLE.types
    return T[CAMERA_INFO](
        header=_header(HUMBLE, t_ns, frame),
        height=h,
        width=w,
        distortion_model="plumb_bob",
        d=np.asarray(d, float),
        k=np.asarray(k, float),
        r=np.eye(3).ravel(),
        p=np.zeros(12),
        binning_x=0,
        binning_y=0,
        roi=T["sensor_msgs/msg/RegionOfInterest"](x_offset=0, y_offset=0, height=0, width=0, do_rectify=False),
    )


def camera_drive(rate_s: int = 20) -> list[tuple[str, str, int, object]]:
    """/cam 10 Hz (a uniform 640×480 JPEG), /imu 100 Hz, /odom 50 Hz, /lidar 10 Hz (no per-point time).
    Stamps are 5 ms before log time."""
    ring = [(10 * np.cos(a), 10 * np.sin(a), 0.5, 0.5, 0) for a in np.linspace(0, 2 * np.pi, 20, endpoint=False)]
    msgs = []
    for topic, typ, hz, make in (
        (
            "/cam_info",
            CAMERA_INFO,
            10,
            lambda t: camera_info_msg(t, 640, 480, np.zeros(5), [500.0, 0, 320, 0, 500, 240, 0, 0, 1]),
        ),
        ("/cam", COMPRESSED, 10, lambda t: jpeg_msg(t, 128, 640, 480)),
        ("/imu", IMU, 100, lambda t: imu_msg(HUMBLE, t)),
        ("/odom", ODOMETRY, 50, odom_msg),
        ("/lidar", POINTCLOUD, 10, lambda t: cloud_msg(t, ring)),
    ):
        for i in range(rate_s * hz):
            t = T0_NS + i * 10**9 // hz
            msgs.append((topic, typ, t + 5 * 10**6, make(t)))
    return sorted(msgs, key=lambda m: m[2])


DRIVE_RIG = {
    "schema_version": 1,
    "poses": "odom",
    "transforms": [  # the camera's frame "cam" is optical
        {"parent": "base_link", "child": "cam", "xyz": [1.5, 0.0, 1.2], "quat_xyzw": [-0.5, 0.5, -0.5, 0.5]}
    ],
    "sensors": {
        "cam": {"type": "camera", "topic": "/cam", "rate_hz": 10, "intrinsics": "/cam_info"},
        "imu": {"type": "imu", "topic": "/imu", "rate_hz": 100},
        "odom": {"type": "odometry", "topic": "/odom", "rate_hz": 50},
        "lidar": {"type": "lidar", "topic": "/lidar", "rate_hz": 10},
    },
}


@pytest.fixture(scope="module")
def drive_mcap(tmp_path_factory) -> bytes:
    d = tmp_path_factory.mktemp("drive")
    return bare(write_ros2(d / "drive", StoragePlugin.MCAP, camera_drive()), ".mcap").read_bytes()


def upload_drive(lake: LakeS3, mcap: bytes, rig: dict, files: list | None = None) -> None:
    """A drive as pai data upload writes it. The private time base is 1 s before the camera's first frame."""
    active_drive(lake)
    lake.upload(RAW + "drive.mcap", mcap)
    if files is not False:
        lake.upload(
            RAW + "upload.json",
            json.dumps(
                {
                    "schema": "physical-ai/recording-files",
                    "schema_version": 1,
                    "files": files or [{"path": "drive.mcap", "bytes": len(mcap)}],
                }
            ),
        )
    lake.upload(f"private/drives/{DRIVE}.json", json.dumps({"drive_id": DRIVE, "time_base_ns": T0_NS - 10**9}))
    lake.upload(RAW + "rig.yaml", yaml.safe_dump(rig))


def run(rec, lake, monkeypatch, event: str) -> tuple[int, str]:
    """The recording job of one rig.yaml event -> (exit code, its run ID)."""
    run_id = job_env(monkeypatch, event=event)
    return rec.main(["run", "--bucket", BUCKET, "--catalog", BUCKET, "--rig-key", RAW + "rig.yaml"], s3=lake), run_id


def ext_prefix(run_id: str) -> str:
    return f"extracted/source={SRC}/drive_id={DRIVE}/run_id={run_id}/"


def test_job_pass_then_failed_rerun(rec, chk, monkeypatch, drive_mcap):
    """Write order: outputs, verdict.json, the private record, and last the camera manifest that starts split.
    A later FAIL rerun gets its own folder."""
    lake = LakeS3()
    upload_drive(lake, drive_mcap, DRIVE_RIG)
    code, rid = run(rec, lake, monkeypatch, "e-1")
    assert code == 0
    out = ext_prefix(rid)
    v = lake.json(out + "verdict.json")
    rig_version = lake.versions[RAW + "rig.yaml"][-1][0]
    assert (v["verdict"], v["reasons"], v["run_id"], v["drive_id"], v["rig"]["version_id"]) == (
        "PASS",
        [],
        rid,
        DRIVE,
        rig_version,
    )
    # no turns, uniform frames, no per-point lidar time: warnings only
    assert set(v["warnings"]) == {
        "clock:cam/imu:inconclusive",
        "clock:odom/imu:inconclusive",
        "lidar_timing_approximate:lidar",
    }
    assert (v["ncore_ready"], v["ncore_blockers"], chk.ncore_input(v), v["passed_cameras"]) == (True, [], [], ["cam"])
    assert v["checks"]["definitions"] == {"/cam": "ok", "/cam_info": "ok", "/imu": "ok", "/odom": "ok", "/lidar": "ok"}
    assert v["checks"]["sensors"]["imu"]["count"] == 2000 and v["sources"][0]["source"]["version_id"]
    # start and end go only to the private record (below)
    assert not {"start_ns", "end_ns"} & set(v["sources"][0]) and v["sources"][0]["span_ns"] > 0
    rig_json = lake.json(out + "rig.json")["source"]
    assert rig_json["version_id"] == rig_version and len(rig_json["sha256"]) == 64
    run_keys = {k.removeprefix(out) for k in lake.keys(out)}
    assert {k for k in run_keys if not k.startswith("lidars/lidar/")} == {
        "rig.json",
        "calibration.json",
        "verdict.json",
        "cameras/cam.mp4",
        "cameras/cam.frames.parquet",
        "lidars/lidar.frames.parquet",
        "signals/imu.parquet",
        "signals/odom.parquet",
        "time_base.json",
    }
    assert len(run_keys) - 9 == 200  # one .npy per lidar frame, uploaded during the pass
    # the NCore time base (an absolute time, a payload) is the private record's
    assert (
        lake.json(out + "time_base.json")["time_base_ns"] == lake.json(f"private/drives/{DRIVE}.json")["time_base_ns"]
    )
    assert not [k for k in lake.keys() if k.endswith(".recording.json")]  # no drive-level verdict, no copies

    uri = f"s3://{BUCKET}/{out}"
    manifest = lake.json(VAL + "cam.mp4.qc.json")
    assert (manifest["verdict"], manifest["s3_source"], manifest["timing"], manifest["extraction"]) == (
        "PASS",
        uri + "cameras/cam.mp4",
        uri + "cameras/cam.frames.parquet",
        uri + "verdict.json",
    )
    assert (manifest["run_id"], manifest["camera"], manifest["t0_ns"], manifest["expected_cameras"]) == (
        rid,
        "cam",
        10**9,
        ["cam"],
    )
    private = lake.json(f"private/drives/{DRIVE}.json")
    assert (private["time_base_ns"], private["start_ns"], private["extract_run_id"]) == (
        T0_NS - 10**9,
        T0_NS + 5 * 10**6,
        rid,
    )
    puts = lake.puts()
    run_json = f"runs/stage=extract/dt=2026-10-30/run_id={rid}/run.json"
    assert puts.index(out + "verdict.json") > puts.index(out + "cameras/cam.mp4")
    assert puts.index(VAL + "cam.mp4.qc.json") > puts.index(out + "verdict.json")  # split only sees a finished run
    assert puts.index(run_json) > puts.index(VAL + "cam.mp4.qc.json")
    assert lake.json(run_json)["params"] == {"drive": DRIVE, "source": SRC, "verdict": "PASS", "ncore_ready": True}
    st = status_of(lake, "extract", rid)
    assert (st["status"], st["verdict"], st["batch_job_id"], st["drive_ids"]) == ("succeeded", "pass", "job-1", [DRIVE])

    upload_drive(lake, drive_mcap, _with("sensors.imu.topic", "/imu_gone", DRIVE_RIG))
    code, rid2 = run(rec, lake, monkeypatch, "e-2")
    assert code == 1 and rid2 != rid  # another event, another run folder
    v2 = lake.json(ext_prefix(rid2) + "verdict.json")
    assert (v2["verdict"], v2["run_id"]) == ("FAIL", rid2) and "rig:topic_missing:/imu_gone" in v2["reasons"]
    assert v2["ncore_ready"] is False and chk.ncore_input(v2) == ["verdict:FAIL"]
    assert len(lake.versions[out + "verdict.json"]) == 1  # the earlier verdict stays
    assert len(lake.versions[VAL + "cam.mp4.qc.json"]) == 1
    assert lake.keys("validated/") == [VAL + "cam.mp4.qc.json"] and not lake.keys("quarantine/")
    assert status_of(lake, "extract", rid2)["verdict"] == "fail"


def test_embedded_definition_mismatch_is_refused_without_registering(rec, monkeypatch, tmp_path, capsys):
    """Compared by parsing only: Typestore.register execs Python generated from the recording's text."""
    monkeypatch.setattr(Typestore, "register", lambda *a: pytest.fail("a recording's definitions were registered"))
    text, _ = HUMBLE.generate_msgdef(IMU, ros_version=2)
    altered = text.replace("float64[9] orientation_covariance", "float32[9] orientation_covariance")
    assert altered != text
    msgdefs = {"/imu": {"msgdef": altered, "rihs01": "RIHS01_" + "0" * 64}}
    code, v = run_local(rec, capsys, local_mcap(tmp_path, small_drive(HUMBLE), msgdefs=msgdefs), IMU_RIG)
    assert (code, v["reasons"], v["checks"]["definitions"]) == (1, ["format:type_mismatch:/imu"], {"/imu": "mismatch"})


@pytest.mark.parametrize("case", ["no_file_list", "incomplete_upload", "exception", "same_event"])
def test_job_failure_paths(rec, monkeypatch, drive_mcap, case):
    """EventBridge delivers at least once: a second job of the same event finds the run claimed and writes nothing."""
    lake = LakeS3()
    files = {"no_file_list": False, "incomplete_upload": [{"path": "drive.mcap", "bytes": len(drive_mcap) - 1}]}
    upload_drive(lake, drive_mcap, DRIVE_RIG, files.get(case))
    if case == "same_event":  # job-1 holds the claim, then job-dup of the same event starts
        rid = job_env(monkeypatch)
        dc = rec.drive_catalog()
        dc.job_start(dc.RC.Boto3Store(BUCKET, "us-east-2", client=lake), "extract", RAW + "rig.yaml")
        monkeypatch.setenv("AWS_BATCH_JOB_ID", "job-dup")
        assert rec.main(["run", "--bucket", BUCKET, "--catalog", BUCKET, "--rig-key", RAW + "rig.yaml"], s3=lake) == 2
        st = status_of(lake, "extract", rid)
        assert (st["status"], st["batch_job_id"], st["attempt"]) == ("running", "job-1", 1)
        assert not lake.keys("extracted/") and not lake.keys("validated/")
        return
    if case == "exception":

        def scan(*_):
            raise RuntimeError("the pass broke")

        monkeypatch.setattr(rec, "scan", scan)
    code, rid = run(rec, lake, monkeypatch, "e-1")
    assert code == 1
    v = lake.json(ext_prefix(rid) + "verdict.json")
    reason = {
        "no_file_list": "files:no_file_list",
        "incomplete_upload": "files:incomplete_upload:drive.mcap",
        "exception": "error:RuntimeError",
    }[case]
    assert (v["verdict"], v["reasons"]) == ("FAIL", [reason])
    assert {k.removeprefix(ext_prefix(rid)) for k in lake.keys("extracted/")} <= {"verdict.json", "rig.json"}
    assert not lake.keys("validated/")  # nothing extracted, nothing to split
    assert status_of(lake, "extract", rid)["verdict"] == "fail"


def test_ros1_drive_is_checked_with_the_noetic_store(rec, tmp_path, capsys):
    (tmp_path / "rec").mkdir()
    write_ros1(tmp_path / "rec/drive.bag", small_drive(NOETIC))
    code, v = run_local(rec, capsys, tmp_path / "rec", IMU_RIG)
    assert (code, v["rig"]["ros_distro"], v["checks"]["definitions"]) == (0, "noetic", {"/imu": "ok"})
    assert v["checks"]["sensors"]["imu"]["count"] == 100


# --- extraction onto one clock (design D5) ------------------------------------------------------------------
GNSS = "sensor_msgs/msg/NavSatFix"
TF = "tf2_msgs/msg/TFMessage"
TF_STATIC = "/tf_static"
OPTICAL = [-0.5, 0.5, -0.5, 0.5]  # camera_link (x forward, z up) → camera_optical (z forward, x right, y down)
EXTRACT_RIG = {
    "schema_version": 1,
    "poses": "odom",
    "vehicle_bbox": {"centroid": [1.4, 0.0, 0.75], "dim": [4.8, 1.9, 1.5]},
    "transforms": [{"parent": "base_link", "child": "gnss_antenna", "xyz": [0.5, 0.0, 1.6], "quat_xyzw": [0, 0, 0, 1]}],
    "sensors": {
        "cam": {"type": "camera", "topic": "/cam", "rate_hz": 10, "intrinsics": "/cam_info"},
        "lidar_top": {
            "type": "lidar",
            "topic": "/lidar",
            "rate_hz": 10,
            "point_time": {"field": "t", "unit": "ns", "relative_to": "header"},
            "intensity": {"field": "intensity", "scale": 1 / 255},
        },
        "imu": {"type": "imu", "topic": "/imu", "rate_hz": 100},
        "gnss": {"type": "gnss", "topic": "/gnss", "rate_hz": 10, "required": False},
        "odom": {"type": "odometry", "topic": "/odom", "rate_hz": 50},
    },
}


def _jitter_ns(i: int) -> int:
    return ((i * 37 + 5) % 11 - 5) * 10**6  # ±5 ms, far inside half a frame


def extraction_drive() -> list[tuple[str, str, int, object]]:
    """9 s at T0. /cam has jittered stamps and grey level 2 × index. Frame 30 is missing, slot 50 has a second frame
    and frame 70 is stamped before frame 69. /lidar has one NaN and one zero point. Log time is stamp + 5 ms."""
    T = HUMBLE.types
    msgs = []

    def add(topic, typ, stamp_ns, msg, log_ns=None):
        msgs.append((topic, typ, (stamp_ns if log_ns is None else log_ns) + 5 * 10**6, msg))

    stamps = {i: T0_NS + i * 10**8 + _jitter_ns(i) for i in range(90)}
    stamps[70] = stamps[69] - 10**7
    for i in range(90):
        if i != 30:
            add(
                "/cam",
                COMPRESSED,
                stamps[i],
                jpeg_msg(stamps[i], 2 * i, 320, 240, "camera_optical"),
                log_ns=T0_NS + i * 10**8 + _jitter_ns(i),
            )
    add("/cam", COMPRESSED, stamps[50] + 3 * 10**7, jpeg_msg(stamps[50] + 3 * 10**7, 255, 320, 240, "camera_optical"))
    for i in range(9):
        add(
            "/cam_info",
            CAMERA_INFO,
            T0_NS + i * 10**9,
            camera_info_msg(
                T0_NS + i * 10**9,
                320,
                240,
                [0.1, -0.05, 0.001, 0.002, 0.01],
                [300.0, 0, 160, 0, 300, 120, 0, 0, 1],
                "camera_optical",
            ),
        )
    angles = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    points = np.c_[
        10 * np.cos(angles), 10 * np.sin(angles), np.full(50, -1.5), np.arange(50) * 255 / 49, np.arange(50) * 10**6
    ]
    points[3, 0], points[7, :3] = np.nan, 0.0
    for i in range(90):
        add("/lidar", POINTCLOUD, T0_NS + i * 10**8, cloud_msg(T0_NS + i * 10**8, points, frame="lidar_top"))
    for i in range(900):
        msg = imu_msg(HUMBLE, T0_NS + i * 10**7)
        msg.orientation_covariance[0] = -1.0
        add("/imu", IMU, T0_NS + i * 10**7, msg)
    for i in range(90):
        t = T0_NS + i * 10**8
        add(
            "/gnss",
            GNSS,
            t,
            T[GNSS](
                header=_header(HUMBLE, t, "gnss_antenna"),
                status=T["sensor_msgs/msg/NavSatStatus"](status=0, service=1),
                latitude=35.0,
                longitude=139.0,
                altitude=40.0,
                position_covariance=np.diag([4.0, 4.0, 9.0]).ravel(),
                position_covariance_type=2,
            ),
        )
    for i in range(450):
        add("/odom", ODOMETRY, T0_NS + i * 2 * 10**7, odom_msg(T0_NS + i * 2 * 10**7))

    def edge(parent, child, xyz, quat):
        return T["geometry_msgs/msg/TransformStamped"](
            header=_header(HUMBLE, T0_NS, parent),
            child_frame_id=child,
            transform=T["geometry_msgs/msg/Transform"](
                translation=T["geometry_msgs/msg/Vector3"](x=xyz[0], y=xyz[1], z=xyz[2]),
                rotation=T["geometry_msgs/msg/Quaternion"](x=quat[0], y=quat[1], z=quat[2], w=quat[3]),
            ),
        )

    add(
        TF_STATIC,
        TF,
        T0_NS - 10**7,
        T[TF](
            transforms=[
                edge("base_link", "camera_link", [1.5, 0.0, 1.2], [0, 0, 0, 1]),
                edge("camera_link", "camera_optical", [0.0, 0.0, 0.0], OPTICAL),
                edge("/base_link", "lidar_top", [0.0, 0.0, 2.0], [0, 0, 0, 1]),
            ]
        ),
    )
    return sorted(msgs, key=lambda m: m[2])


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    """recording.py run on extraction_drive() → (exit code, printed verdict, out dir)."""
    d = tmp_path_factory.mktemp("extract")
    (d / "rec").mkdir()
    shutil.move(
        str(bare(write_ros2(d / "drive", StoragePlugin.MCAP, extraction_drive()), ".mcap")), d / "rec/drive.mcap"
    )
    (d / "rig.yaml").write_text(yaml.safe_dump(EXTRACT_RIG))
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(ROOT / "containers/recording"))
        import recording

        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = recording.main(
                ["run", "--local-dir", str(d / "rec"), "--rig", str(d / "rig.yaml"), "--out-dir", str(d / "out")]
            )
    return code, json.loads(out.getvalue()), d / "out"


def test_extraction_writes_outputs_even_when_a_check_fails(extracted):
    code, v, out = extracted
    assert (code, v["verdict"], v["reasons"]) == (1, "FAIL", [f"monotonic:cam:{1 / 90:.4f}"])
    assert sorted(
        p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and not p.parent.name == "lidar_top"
    ) == [
        "calibration.json",
        "cameras/cam.frames.parquet",
        "cameras/cam.mp4",
        "lidars/lidar_top.frames.parquet",
        "rig.json",
        "signals/gnss.parquet",
        "signals/imu.parquet",
        "signals/odom.parquet",
    ]


def test_checks_on_the_extraction_outputs(extracted):
    _, v, _ = extracted
    c = v["checks"]
    assert c["calibration"] == {"cam": {"down_angle_deg": 0.0}}
    assert c["rig_origin"]["ground_z_m"] == 0.5 and "rig_origin_not_on_ground:0.50" in v["warnings"]
    assert c["lidar_timing"] == {"lidar_top": {"point_time": True, "frames": 90, "outside_frame": 0}}
    assert set(c["sensor_offsets_ms"].values()) == {5.0} and set(c["known_delays_ms"]) == {"cam", "lidar_top"}
    assert c["gnss"] == {"gnss": {"messages": 90, "fix_share": 1.0, "sigma_m": 2.0}}
    assert (v["ncore_ready"], v["ncore_blockers"]) == (False, [])


def test_camera_mp4_and_timing(extracted):
    """One frame per slot round((t − t0) × rate_hz), a keyframe every CLIP_SECONDS. A missing slot repeats the
    previous frame."""
    split = _split_module()
    _, v, out = extracted
    timing = pq.read_table(out / "cameras/cam.frames.parquet").to_pydict()
    assert list(timing) == ["frame", "t_us", "start_us", "end_us", "stamp_us", "log_us", "filled"]
    # the index (moov) before the frames (mdat): a browser plays the file while it loads
    data, boxes, at = (out / "cameras/cam.mp4").read_bytes(), [], 0
    while at + 8 <= len(data):
        size = int.from_bytes(data[at : at + 4], "big")
        boxes.append(data[at + 4 : at + 8])
        at += size if size >= 8 else len(data)
    assert boxes.index(b"moov") < boxes.index(b"mdat"), boxes
    with av.open(str(out / "cameras/cam.mp4")) as c:
        vs = c.streams.video[0]
        packets = [p for p in c.demux(vs) if p.size]
        keyframes = sorted(round(p.pts * vs.time_base * 10) for p in packets if p.is_keyframe)
        assert all(p.pts == p.dts for p in packets)  # no B-frames: decode order is display order
    with av.open(str(out / "cameras/cam.mp4")) as c:
        grey = [float(f.to_ndarray(format="gray").mean()) for f in c.decode(c.streams.video[0])]
    assert timing["frame"] == list(range(90)) and len(grey) == 90
    assert keyframes == list(range(0, 90, round(split.CLIP_SECONDS * 10)))
    assert [i for i, f in enumerate(timing["filled"]) if f] == [30, 70]
    assert abs(grey[30] - grey[29]) < 1 and abs(grey[70] - grey[69]) < 1 and abs(grey[31] - grey[29]) > 2
    assert abs(grey[50] - 100) < 3  # the frame recorded in slot 50, not the later one (grey 255)
    t0 = timing["t_us"][0]
    assert all(
        abs(k / 10 - (t - t0) / 1e6) <= 0.05
        for k, t, f in zip(timing["frame"], timing["t_us"], timing["filled"])
        if not f
    )
    counts = v["checks"]["extraction"]["cam"]
    assert {k: counts[k] for k in ("frames", "filled", "dropped", "non_monotonic", "undecoded")} == {
        "frames": 88,
        "filled": 2,
        "dropped": 1,
        "non_monotonic": 1,
        "undecoded": 0,
    }
    assert counts["mp4"]["verdict"] == "PASS"


def test_qc_hands_a_video_drive_s_camera_to_split_from_its_time_base(monkeypatch):
    """A recording drive's mp4 is refused: its cameras come from the extraction."""
    qc = load_module("qc_job", ROOT / "containers/quality_check/qc.py")
    got = {"verdict": "PASS"}
    monkeypatch.setattr(
        qc,
        "check_video",
        lambda path: {
            "file": path,
            "checks": {},
            "verdict": got["verdict"],
            "reasons": [] if got["verdict"] == "PASS" else ["too_short"],
        },
    )
    lake = LakeS3()
    active_drive(lake, kind="video")
    for name in ("front.mp4", "rear.mp4"):
        lake.upload(RAW + name, b"v")
    rid = job_env(monkeypatch)
    encoded = RAW.replace("=", "%3D") + "front.mp4"
    assert qc.main(["--bucket", BUCKET, "--catalog", BUCKET, "--key", encoded], s3=lake) == 0
    m = lake.json(VAL + "front.mp4.qc.json")
    assert (m["run_id"], m["camera"], m["t0_ns"], m["expected_cameras"], m["s3_source"]) == (
        rid,
        "front",
        0,
        ["front"],
        f"s3://{BUCKET}/{RAW}front.mp4",
    )
    assert (status_of(lake, "qc", rid)["status"], status_of(lake, "qc", rid)["verdict"]) == ("succeeded", "pass")
    got["verdict"] = "FAIL"
    rid = job_env(monkeypatch, event="e-2")
    assert qc.main(["--bucket", BUCKET, "--catalog", BUCKET, "--key", RAW + "rear.mp4"], s3=lake) == 1
    assert "t0_ns" not in lake.json(QUA + "rear.mp4.qc.json") and status_of(lake, "qc", rid)["verdict"] == "fail"
    active_drive(lake, kind="recording")
    job_env(monkeypatch, event="e-3")
    before = lake.puts()
    assert qc.main(["--bucket", BUCKET, "--catalog", BUCKET, "--key", RAW + "front.mp4"], s3=lake) == 2
    assert lake.puts() == before


def test_uploaded_video_is_opened_as_mp4_only(tmp_path):
    """Not a demuxer that the bytes choose: a playlist demuxer could open nested files."""
    qc = load_module("qc_mp4", ROOT / "containers/quality_check/qc.py")
    split = _split_module()
    anon = load_module("anonymise_mp4", ROOT / "containers/anonymisation/anonymise.py")
    for fmt in ("mp4", "matroska"):
        with av.open(str(tmp_path / f"{fmt}.mp4"), "w", format=fmt) as c:
            s = c.add_stream("mpeg4", rate=10)
            s.width, s.height, s.pix_fmt = 320, 240, "yuv420p"
            for i in range(20):
                c.mux(s.encode(av.VideoFrame.from_ndarray(np.full((240, 320, 3), i * 10, np.uint8), format="rgb24")))
            c.mux(s.encode())
    assert "container_unreadable" not in str(qc.check_video(str(tmp_path / "mp4.mp4"))["reasons"])
    assert any(r.startswith("container_unreadable") for r in qc.check_video(str(tmp_path / "matroska.mp4"))["reasons"])
    with pytest.raises(av.error.InvalidDataError):
        anon.anonymise_file(str(tmp_path / "matroska.mp4"), str(tmp_path / "out.mp4"), None, None)
    ff = shutil.which("ffmpeg")  # the job's is imageio-ffmpeg's static build
    if ff:
        assert split.probe_duration(ff, str(tmp_path / "mp4.mp4")) > 1.5
        with pytest.raises(RuntimeError, match="duration probe failed"):
            split.probe_duration(ff, str(tmp_path / "matroska.mp4"))


def test_lidar_frames(extracted):
    """One float32 (N, 5) .npy per frame, named by its end time. NaN and zero points are dropped."""
    _, _, out = extracted
    table = pq.read_table(out / "lidars/lidar_top.frames.parquet")
    assert table.schema.names == ["file", "start_us", "end_us", "stamp_us", "log_us", "points"]
    assert json.loads(table.schema.metadata[b"returns"]) == "all"
    rows = table.to_pylist()
    assert len(rows) == 90
    for r in rows[:3]:
        pts = np.load(out / "lidars/lidar_top" / r["file"])
        assert (pts.dtype, pts.shape, r["points"]) == (np.float32, (48, 5), 48)
        assert r["file"] == f"{r['end_us']}.npy"
        assert (r["start_us"], r["end_us"]) == (r["stamp_us"], r["stamp_us"] + 49_000)
        assert pts[:, 4].min() == 0 and pts[:, 4].max() == 49_000
        assert 0 <= pts[:, 3].min() and pts[:, 3].max() == pytest.approx(1.0)
        assert np.isfinite(pts).all() and (np.abs(pts[:, :3]).sum(axis=1) > 0).all()


def test_signal_tables(extracted):
    _, _, out = extracted
    times = ["t_us", "stamp_us", "log_us"]
    imu, gnss, odom = (pq.read_table(out / f"signals/{s}.parquet") for s in ("imu", "gnss", "odom"))
    assert imu.schema.names == times + ["ax", "ay", "az", "wx", "wy", "wz", "qx", "qy", "qz", "qw"]
    assert gnss.schema.names == times + [
        "lat_deg",
        "lon_deg",
        "alt_m",
        "status",
        "service",
        *(f"cov_{i}" for i in range(9)),
        "cov_type",
    ]
    assert odom.schema.names == times + ["x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz", "wx", "wy", "wz"]
    assert (imu.num_rows, gnss.num_rows, odom.num_rows) == (900, 90, 450)
    assert imu.column("qw").null_count == 900 and imu.column("az").null_count == 0  # covariance[0] = -1: no orientation
    assert str(gnss.schema.field("cov_type").type) == "int32" and gnss.column("cov_8")[0].as_py() == 9.0
    meta = {k.decode(): json.loads(v) for k, v in odom.schema.metadata.items()}
    assert {k: meta[k] for k in ("sensor", "type", "frame_id", "child_frame_id")} == {
        "sensor": "odom",
        "type": "odometry",
        "frame_id": "odom",
        "child_frame_id": "base_link",
    }


def test_calibration_from_tf_static_and_camera_info(extracted, rec):
    """/tf_static tolerates a leading '/'. Inline intrinsics win."""
    import recording_extract as extract

    _, _, out = extracted
    cal = json.loads((out / "calibration.json").read_text())
    s = cal["sensors"]
    np.testing.assert_allclose(
        s["cam"]["T_sensor_rig"], [[0, 0, 1, 1.5], [-1, 0, 0, 0], [0, -1, 0, 1.2], [0, 0, 0, 1]], atol=1e-12
    )
    np.testing.assert_allclose(np.array(s["gnss"]["T_sensor_rig"])[:3, 3], [0.5, 0.0, 1.6])
    np.testing.assert_allclose(np.array(s["lidar_top"]["T_sensor_rig"])[:3, 3], [0.0, 0.0, 2.0])
    assert {sid: (e["frame"], e["source"]["frame"], e["source"]["T_sensor_rig"]) for sid, e in s.items()} == {
        "cam": ("camera_optical", "header", "tf_static"),
        "lidar_top": ("lidar_top", "header", "tf_static"),
        "imu": ("imu", "header", "missing"),
        "gnss": ("gnss_antenna", "header", "rig"),
        "odom": ("base_link", "child_frame_id", "identity"),
    }
    assert s["imu"]["T_sensor_rig"] is None
    assert (s["cam"]["intrinsics"], s["cam"]["source"]["intrinsics"]) == (
        {
            "model": "opencv-pinhole",
            "resolution": [320, 240],
            "focal_length": [300.0, 300.0],
            "principal_point": [160.0, 120.0],
            "radial_coeffs": [0.1, -0.05, 0.01, 0.0, 0.0, 0.0],
            "tangential_coeffs": [0.001, 0.002],
            "thin_prism_coeffs": [0.0, 0.0, 0.0, 0.0],
            "shutter_type": "global",
        },
        "camera_info:/cam_info",
    )

    info = {
        "first": {
            "width": 320,
            "height": 240,
            "distortion_model": "plumb_bob",
            "d": [0.1] * 5,
            "k": [300.0, 0, 160, 0, 300, 120, 0, 0, 1],
            "p": [0.0] * 12,
        },
        "changed": False,
    }
    inline = {
        "model": "opencv-fisheye",
        "width": 320,
        "height": 240,
        "fx": 200.0,
        "fy": 200.0,
        "cx": 160.0,
        "cy": 120.0,
        "k": [0.1, 0.01, 0.0, 0.0],
        "p": [],
    }
    camera = {"intrinsics": inline, "rectified": False, "shutter": "global"}
    got, source = extract.intrinsics(camera, info)
    assert (got["model"], got["focal_length"], got["radial_coeffs"], source) == (
        "opencv-fisheye",
        [200.0, 200.0],
        [0.1, 0.01, 0.0, 0.0],
        "rig",
    )
    fov = {**info, "first": {**info["first"], "distortion_model": "fov", "d": [0.9]}}
    assert extract.intrinsics({**camera, "intrinsics": "/cam_info"}, fov) == (None, "unsupported:fov:1")


@pytest.mark.parametrize("enc", ["rgb8", "bgr8", "mono8", "bayer_rggb8", "bayer_bggr8", "bayer_gbrg8", "bayer_grbg8"])
def test_image_encodings(rec, enc):
    """The Bayer patterns map to OpenCV's codes as cv_bridge maps them: a wrong code swaps red and blue."""
    import recording_extract as extract

    b, g, r = 30, 120, 200
    h, w = 8, 8
    if enc in ("rgb8", "bgr8"):
        img, want = np.tile(np.array([r, g, b] if enc == "rgb8" else [b, g, r], np.uint8), (h, w, 1)), (b, g, r)
    elif enc == "mono8":
        img, want = np.full((h, w), g, np.uint8), (g, g, g)
    else:  # the 2×2 colour pattern named after "bayer_", repeated
        pattern = enc.removeprefix("bayer_").removesuffix("8")
        value = {"r": r, "g": g, "b": b}
        img = np.array([[value[pattern[(y % 2) * 2 + x % 2]] for x in range(w)] for y in range(h)], np.uint8)
        want = (b, g, r)
    rows = img.reshape(h, -1)
    padded = np.zeros((h, rows.shape[1] + 4), np.uint8)
    padded[:, : rows.shape[1]] = rows
    msg = HUMBLE.types["sensor_msgs/msg/Image"](
        header=_header(HUMBLE, T0_NS, "cam"),
        height=h,
        width=w,
        encoding=enc,
        is_bigendian=0,
        step=padded.shape[1],
        data=padded.reshape(-1),
    )
    out = extract.decode_image(msg)
    assert out.shape == (h, w, 3) and np.abs(out[h // 2, w // 2].astype(int) - want).max() <= 1
    msg.data = padded.reshape(-1)[:-5]
    assert extract.decode_image(msg) is None  # shorter than step × height
    msg.encoding = "16UC1"
    with pytest.raises(extract.Unsupported):
        extract.decode_image(msg)


def test_pointcloud2_byte_order_and_bounds(rec):
    import recording_extract as extract

    fields = [("x", 0, "f4", 7), ("y", 4, "f4", 7), ("z", 8, "f4", 7), ("intensity", 12, "u2", 4), ("t", 14, "u4", 6)]
    values = [(1, 2, 3, 128, 5000), (0, 0, 0, 10, 6000), (4, 5, 6, 1000, 9000)]
    lidar = {
        "point_time": {"field": "t", "unit": "ns", "relative_to": "header"},
        "intensity": {"field": "intensity", "scale": 1 / 255},
    }
    t_us = T0_NS // 1000
    parsed = [
        extract.parse_pointcloud2(cloud_msg(T0_NS, values, fields, big, step=20), lidar, t_us) for big in (False, True)
    ]
    for pts, start, end in parsed:
        np.testing.assert_allclose(pts, [[1, 2, 3, 128 / 255, 0], [4, 5, 6, 1, 4]], rtol=1e-6)
        assert (start, end) == (t_us + 5, t_us + 9)
    msg = cloud_msg(T0_NS, values, fields, step=20)
    msg.fields[4].offset = 18  # 18 + 4 > point_step 20
    with pytest.raises(extract.BadCloud):
        extract.parse_pointcloud2(msg, lidar, t_us)
    msg = cloud_msg(T0_NS, values, fields, step=20)
    msg.data = msg.data[:-1]
    with pytest.raises(extract.BadCloud):
        extract.parse_pointcloud2(msg, lidar, t_us)
    with pytest.raises(extract.MissingField):
        extract.parse_pointcloud2(msg, {**lidar, "point_time": {**lidar["point_time"], "field": "time"}}, t_us)


# --- the clip split ------------------------------------------------------------------------------------------------
EXT = f"extracted/source={SRC}/drive_id={DRIVE}/run_id=01jcx8q2m5v6w7y8z9a0b1c2d3/"
ANON = f"anonymised/source={SRC}/drive_id={DRIVE}/"
CLIPS = f"clips/source={SRC}/drive_id={DRIVE}/window=4s/"
S = 1_000_000_000


def test_clip_windows_follow_the_drive_s_time_base():
    """Window k is [k·4 s, (k+1)·4 s) after the time base, whenever the camera starts. A part under MIN_CLIP_S at an
    end is dropped."""
    split = _split_module()
    assert [(k, a, b) for k, a, b, *_ in split.windows(0, 9.0)] == [(0, 0.0, 4.0), (1, 4.0, 8.0), (2, 8.0, 9.0)]
    assert [(k, round(a, 3), round(b, 3), ta, tb) for k, a, b, ta, tb in split.windows(13 * S // 10, 9.0)] == [
        (0, 0.0, 2.7, 13 * S // 10, 4 * S),
        (1, 2.7, 6.7, 4 * S, 8 * S),
        (2, 6.7, 9.0, 8 * S, 103 * S // 10),
    ]
    assert [k for k, *_ in split.windows(38 * S // 10, 8.3)] == [1, 2]  # 0.2 s of window 0 and 0.1 s of 3 dropped
    assert [(k, a, b) for k, a, b, *_ in split.windows(-S, 6.0)] == [(0, 1.0, 5.0), (1, 5.0, 6.0)]


def test_the_join_writes_clips_json_once_and_never_while_a_camera_stopped_halfway(monkeypatch):
    """The job that finds every camera done and each clip at its stored CRC32 creates clips.json. A changed clip
    blocks it too."""
    split = _split_module()
    lake = LakeS3()
    active_drive(lake)
    cams = ["front", "rear"]
    durations = {"front-video": 9.0, "rear-video": 5.0}
    monkeypatch.setattr(split, "ffmpeg_bin", lambda: "ffmpeg")
    monkeypatch.setattr(split, "probe_duration", lambda ff, src: durations[Path(src).read_text()])

    def cut(ff, src, spans, out):
        out.mkdir(parents=True, exist_ok=True)
        for k, *_ in spans:
            (out / f"{k:06d}.mp4").write_text(f"{Path(src).read_text()}-{k}")

    monkeypatch.setattr(split, "cut", cut)

    rids = {}

    def run(camera: str, t0_ns: int, event: str) -> int:
        """Hand off one camera as the recording job does, then split on its event."""
        rids[event] = job_env(monkeypatch, event=event)
        lake.upload(EXT + f"cameras/{camera}.mp4", f"{camera}-video")
        manifest = {
            "verdict": "PASS",
            "s3_source": f"s3://{BUCKET}/{EXT}cameras/{camera}.mp4",
            "camera": camera,
            "drive_id": DRIVE,
            "source": SRC,
            "t0_ns": t0_ns,
            "expected_cameras": cams,
            "timing": f"s3://{BUCKET}/{EXT}cameras/{camera}.frames.parquet",
        }
        lake.upload(VAL + f"{camera}.mp4.qc.json", json.dumps(manifest))
        key = (VAL + f"{camera}.mp4.qc.json").replace("=", "%3D")  # the event's key may be URL-encoded
        return split.main(["--restricted", BUCKET, "--lake", BUCKET, "--key", key], s3=lake)

    assert run("front", 0, "e-1") == 0
    front = lake.json(CLIPS + "done/front.json")
    assert [(c["clip"], c["crc32"]) for c in front["clips"]] == [
        (k, _crc32(f"front-video-{k}".encode())) for k in range(3)
    ]
    assert (front["t0_ns"], front["first"], front["last"], front["count"]) == (0, 0, 2, 3)
    assert lake.json(CLIPS + "clip=000001/front.json")["t_start_ns"] == 4 * S
    assert not lake.keys(CLIPS + "clips.json")
    # rear starts at 4.5 s (windows 1 and 2) and stops after its second clip

    def killed(key: str) -> None:
        if key == CLIPS + "clip=000002/rear.mp4":
            raise RuntimeError("killed")

    lake.after_put = killed
    with pytest.raises(RuntimeError):
        run("rear", 45 * S // 10, "e-2")
    lake.after_put = None
    assert not lake.keys(CLIPS + "done/rear.json") and not lake.keys(CLIPS + "clips.json")
    assert run("rear", 45 * S // 10, "e-3") == 0
    index = lake.json(CLIPS + "clips.json")
    assert (index["cameras"], index["count"]) == (cams, 3)
    assert [(c["clip_id"], c["cameras"]) for c in index["clips"]] == [
        (f"{DRIVE}-4s-000000", ["front"]),
        (f"{DRIVE}-4s-000001", cams),
        (f"{DRIVE}-4s-000002", cams),
    ]
    assert len(lake.versions[CLIPS + "clips.json"]) == 1
    heads = [c for op, k, c in lake.calls if op == "head" and k.startswith(CLIPS)]
    assert len(heads) == 5 and all(c["ChecksumMode"] == "ENABLED" for c in heads)
    assert status_of(lake, "split", rids["e-3"])["status"] == "succeeded"
    # clips and sidecars: unredacted, with their run. done/ and clips.json: none.
    tags = {
        k: (c["Tagging"], (c["Metadata"] or {}).get("pai-run"))
        for op, k, c in lake.calls
        if op == "put" and k.startswith(CLIPS) and "Tagging" in c
    }
    assert {k: v[0] for k, v in tags.items() if "/clip=" in k} == {
        k: "pai-pii=unredacted" for k in tags if "/clip=" in k
    }
    assert (
        tags[CLIPS + "clips.json"] == ("pai-pii=none", rids["e-3"])
        and tags[CLIPS + "done/rear.json"][0] == "pai-pii=none"
    )
    assert tags[CLIPS + "clip=000001/rear.mp4"][1] == rids["e-3"]
    # a second hand-off of a done camera cuts nothing
    assert run("front", 0, "e-4") == 0
    assert len(lake.versions[CLIPS + "done/front.json"]) == 1
    # a clip that changed after its done record blocks the join
    lake.upload(CLIPS + "clip=000001/rear.mp4", b"other")
    store = split.drive_catalog().RC.Boto3Store(BUCKET, "us-east-2", client=lake)
    inp = split.input_of(VAL + "rear.mp4.qc.json", {"restricted": BUCKET, "datalake": BUCKET})
    assert split.join(lake, store, inp, cams, lambda: None, "run-1").startswith("not joined: 1 clip(s)")


# (s3_source, anonymise may read it). Split's own rule: test_anonymise.py.
CAMERA_SOURCES = [(EXT + "cameras/cam.mp4", True), (RAW + "cam.mp4", True), (ANON + "cam.mp4", False)]


@pytest.mark.parametrize("source,ok", CAMERA_SOURCES)
def test_anonymise_takes_this_cameras_video_and_hands_it_to_split(monkeypatch, capsys, source, ok):
    """It reads the named version and writes .anon.json last. Another source fails before a download."""
    anon = load_module("anonymise", ROOT / "containers/anonymisation/anonymise.py")
    lake = LakeS3()
    active_drive(lake)
    job_env(monkeypatch)
    timing = f"s3://{BUCKET}/{EXT}cameras/cam.frames.parquet"
    key = VAL + "cam.mp4.qc.json"
    lake.upload(
        key,
        json.dumps(
            {
                "verdict": "PASS",
                "s3_source": f"s3://{BUCKET}/{source}",
                "timing": timing,
                "camera": "cam",
                "t0_ns": 7,
                "expected_cameras": ["cam", "rear"],
            }
        ),
    )
    version = lake.upload(source, b"video")
    stats = {
        "frames_in": 3,
        "frames_out": 3,
        "face_boxes": 0,
        "lp_boxes": 0,
        "frames_with_face": 0,
        "frames_with_lp": 0,
        "detect_s": 0.0,
    }
    monkeypatch.setattr(anon, "_patch_instances", contextlib.nullcontext)
    monkeypatch.setattr(anon, "load_detectors", lambda models: (None, None))
    monkeypatch.setattr(anon, "selftest", lambda *a: None)
    monkeypatch.setattr(
        anon, "anonymise_file", lambda src, dst, face, lp: (Path(dst).write_bytes(b"blurred"), stats)[1]
    )
    qc = ["--bucket", BUCKET, "--catalog", BUCKET, "--qc-key", key.replace("=", "%3D")]
    args = [*qc, "--models", "models", "--run", f"s3://{BUCKET}/runs/stage=anonymise/run_id=r1/run.json"]
    before = lake.puts()
    if not ok:
        for argv in (["--plan", *qc], args):
            with pytest.raises(SystemExit) as e:
                anon.main(argv, s3=lake)
            assert e.value.code == 1
        assert lake.puts() == before and not [c for c in lake.calls if c[0] == "get" and c[1] == source]
        return
    assert anon.main(["--plan", *qc], s3=lake) == 0
    # run_anonymise.sh records the original and the output's class (redacted without a source record)
    assert capsys.readouterr().out.strip().split("\t") == [
        key,
        f"s3://{BUCKET}/{source}",
        f"s3://{BUCKET}/{ANON}cam.mp4",
        "redacted",
    ]
    assert anon.main(args, s3=lake) == 0
    assert ("get", source, {"VersionId": version}) in lake.calls
    assert lake.puts()[len(before) :] == [ANON + "cam.mp4", ANON + "cam.mp4.anon.json"]
    m = lake.json(ANON + "cam.mp4.anon.json")
    assert (m["original"], m["timing"], m["s3_source"], m["t0_ns"], m["expected_cameras"]) == (
        {"uri": f"s3://{BUCKET}/{source}", "version_id": version},
        timing,
        f"s3://{BUCKET}/{ANON}cam.mp4",
        7,
        ["cam", "rear"],
    )
    sent = {k: c for op, k, c in lake.calls if op == "put" and k.startswith(ANON)}
    assert (sent[ANON + "cam.mp4"]["Tagging"], sent[ANON + "cam.mp4"]["Metadata"]) == (
        "pai-pii=redacted",
        {"pai-run": "r1"},
    )
    assert sent[ANON + "cam.mp4.anon.json"]["Tagging"] == "pai-pii=none" and m["pii"] == "redacted"
    split = _split_module()  # split takes this hand-off as it comes
    inp = split.input_of(ANON + "cam.mp4.anon.json", {"restricted": BUCKET, "datalake": BUCKET})
    assert split.check_manifest(inp, m) == (ANON + "cam.mp4", 7, ["cam", "rear"])


def test_a_private_places_source_keeps_its_anonymised_video_unredacted(monkeypatch):
    """A blur of faces and plates does not clear a place that identifies a person. No class means unredacted."""
    anon = load_module("anonymise_class", ROOT / "containers/anonymisation/anonymise.py")
    monkeypatch.setenv("AWS_REGION", "us-east-2")
    lake, inp = LakeS3(), {"source": SRC}
    assert anon.out_class(lake, BUCKET, inp) == "redacted"
    lake.upload(f"catalog/sources/{SRC}.json", json.dumps({"source": SRC, "private_places": True}))
    assert anon.out_class(lake, BUCKET, inp) == "unredacted"
    split = _split_module()
    for doc, want in (
        ({"pii": "redacted"}, "redacted"),
        ({"pii": "none"}, "none"),
        ({"pii": "x"}, "unredacted"),
        ({}, "unredacted"),
    ):
        assert split.clip_pii({"tier": "anonymised"}, doc) == want
    assert split.clip_pii({"tier": "validated"}, {"pii": "redacted"}) == "unredacted"


# --- NCore conversion (design D8) -----------------------------------------------------------------------------------
@pytest.fixture
def nc(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.syspath_prepend(str(ROOT / "containers/recording"))
    import ncore_convert
    import ncore_write

    return ncore_convert, ncore_write


def _record_writer(nc_write, monkeypatch, read_back=None) -> dict:
    """Swap write_sequence for a recorder that drains the frame iterators (no NCore needed)."""
    got = {}

    def write_sequence(
        out_dir,
        seq_id,
        rig_t_us,
        T_rig_world,
        static,
        cameras,
        lidars,
        masks,
        meta,
        T_world_global=None,
        lidar_models=None,
    ):
        got.update(
            seq=seq_id,
            t_us=rig_t_us,
            T=T_rig_world,
            static=static,
            masks=masks,
            meta=meta,
            T_world_global=T_world_global,
            cameras={c: (intr, list(frames)) for c, (intr, frames) in cameras.items()},
            lidars={lid: list(frames) for lid, frames in lidars.items()},
            lidar_models=lidar_models,
        )
        counts = {
            s: {"written": len(f), "outside": 0}
            for s, f in [*((c, f) for c, (_, f) in got["cameras"].items()), *got["lidars"].items()]
        }
        return {"paths": [], "meta": {"component_stores": []}, "counts": counts}

    monkeypatch.setattr(nc_write, "write_sequence", write_sequence)
    return got


@pytest.mark.parametrize("start_s,duration_s", [(0, 20), (2, 3), (8, 20)])
def test_ncore_convert_feeds_the_writer(nc, monkeypatch, tmp_path, extracted, start_s, duration_s):
    """Only recorded frames inside the window's poses reach the writer. A still drive has no georeference."""
    convert, write = nc
    _, _, run_dir = extracted
    got = _record_writer(write, monkeypatch)
    monkeypatch.setattr(convert, "read_back", lambda *a: {"reasons": [], "warnings": [], "projection": {}})
    with contextlib.redirect_stdout(io.StringIO()):
        assert (
            convert.main(
                [
                    "convert",
                    "--extraction-dir",
                    str(run_dir),
                    "--drive",
                    "d1",
                    "--start-s",
                    str(start_s),
                    "--duration-s",
                    str(duration_s),
                    "--out",
                    str(tmp_path / "out"),
                ]
            )
            == 0
        )

    odom = pq.read_table(run_dir / "signals/odom.parquet").column("t_us").to_pylist()
    t0 = odom[0] + start_s * 10**6
    poses = [t for t in odom if t0 <= t < t0 + duration_s * 10**6]
    assert got["seq"] == f"d1_t{start_s}_d{duration_s}" and got["t_us"].dtype == np.uint64
    assert got["t_us"].tolist() == poses and np.allclose(got["T"][0], np.eye(4))
    timing = pq.read_table(run_dir / "cameras/cam.frames.parquet").to_pydict()
    want = [
        (k, s, e)
        for k, s, e, f in zip(timing["frame"], timing["start_us"], timing["end_us"], timing["filled"])
        if not f and poses[0] <= s and e <= poses[-1]
    ]
    intr, frames = got["cameras"]["cam"]
    assert [(s, e) for _, _, s, e in frames] == [(s, e) for _, s, e in want] and want
    for (jpeg, fmt, _, _), (k, _, _) in zip(frames, want):
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        # frame k is grey 2k. The round trip moves the mean up to 3 on x86. A frame two away is 4 off.
        assert fmt == "jpeg" and img.shape == (240, 320) and abs(float(img.mean()) - 2 * k) <= 3, k

    lidar = pq.read_table(run_dir / "lidars/lidar_top.frames.parquet").to_pydict()
    assert [(f[3], f[4]) for f in got["lidars"]["lidar_top"]] == [
        (s, e) for s, e in zip(lidar["start_us"], lidar["end_us"]) if poses[0] <= s and e <= poses[-1]
    ]
    # NuRec's lidar model: one ring at one elevation, 10 Hz, each ray in its own cell
    model = got["lidar_models"]["lidar_top"]
    assert len(model["row_elevations_rad"]) == 1 and len(model["column_azimuths_rad"]) * convert.LIDAR_GRID_DEG > 352
    assert model["spinning_frequency_hz"] == pytest.approx(10.0)
    for xyz, intensity, t_us, s, e, cells in got["lidars"]["lidar_top"][:3]:
        direction, distance = write.rays(xyz)
        np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(distance, np.linalg.norm(xyz, axis=1), rtol=1e-6)
        assert t_us.dtype == np.uint64 and s <= t_us.min() and t_us.max() <= e and 0 <= intensity.min()
        assert cells.dtype == np.uint16 and not cells[:, 0].any() and len(np.unique(cells[:, 1])) == len(xyz)

    cal = json.loads((run_dir / "calibration.json").read_text())["sensors"]
    assert set(got["static"]) == {"cam", "lidar_top"}  # imu, gnss and odom are not NCore sensors
    for sid in ("cam", "lidar_top"):
        np.testing.assert_allclose(got["static"][sid], cal[sid]["T_sensor_rig"])
    # calibration.json puts CameraInfo's pixel centres at whole numbers. NCore starts at the first pixel's corner.
    (cx, cy), rest = cal["cam"]["intrinsics"]["principal_point"], dict(cal["cam"]["intrinsics"])
    assert intr == {**rest, "principal_point": [cx + 0.5, cy + 0.5]} and got["masks"] == {}
    assert {k: got["meta"][k] for k in ("drive", "camera_source")} == {"drive": "d1", "camera_source": "extracted"}
    assert got["meta"]["window"]["start_s"] == start_s and "recording_run" in got["meta"]
    # NuRec writes NCore's vehicle-bbox as the scene's rig_bbox, AlpaSim's ego box
    assert got["meta"]["vehicle-bbox"] == {"centroid": [1.4, 0.0, 0.75], "dim": [4.8, 1.9, 1.5], "rot": [0.0, 0.0, 0.0]}
    georef = json.loads((tmp_path / "out/georeference.json").read_text())
    checks = json.loads((tmp_path / "out/checks/checks.json").read_text())
    assert (
        got["T_world_global"] is None and georef["status"] == "insufficient" and georef["T_world_world_global"] is None
    )
    assert "georef:insufficient" in checks["warnings"] and georef["window_us"] == [t0, t0 + duration_s * 10**6]
    # the poses against the IMU's gyro: neither turns, so no jitter
    assert checks["pose_quality"]["reference"] == "gyro" and not [w for w in checks["warnings"] if "jitter" in w]
    assert checks["lidar_models"]["lidar_top"]["shared"] == 0 and not [
        w for w in checks["warnings"] if "lidar_model" in w
    ]


def test_a_flash_lidar_gets_a_grid_model_that_each_ray_fits(nc):
    """A flash lidar fires all rays at once, in rows that bend as in a fisheye grid. The frame rate is the spin rate."""
    convert, write = nc
    u, v = np.meshgrid(np.linspace(-1.4, 1.4, 120), np.linspace(-0.9, 0.9, 60))
    xyz = np.stack([np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.sin(v) / np.cos(u / 2)], -1).reshape(-1, 3) * 5

    class Run:
        def read(self, key):
            b = io.BytesIO()
            np.save(b, np.c_[xyz, np.ones(len(xyz)), np.zeros(len(xyz))].astype(np.float32))
            return b.getvalue()

    rows = [(f"{e}.npy", e - 1000, e, len(xyz)) for e in range(200_000, 2_000_000, 200_000)]
    m = convert.lidar_grid_model(Run(), "lidar_front", rows)
    assert m["spinning_frequency_hz"] == pytest.approx(5.0) and m["shared"] == 0 and m["spinning_direction"] == "cw"
    rows_deg, cols_deg = np.degrees(m["row_elevations_rad"]), np.degrees(m["column_azimuths_rad"])
    assert np.all(np.diff(rows_deg) < 0) and np.all(np.diff(cols_deg) < 0)
    cells = convert.lidar_grid_elements(xyz, m)
    el, az = convert._angles_deg(xyz)
    off = np.hypot(el - rows_deg[cells[:, 0]], (az - cols_deg[cells[:, 1]]) * np.cos(np.radians(el)))
    assert off.max() <= convert.LIDAR_GRID_DEG / np.sqrt(2) + 1e-6
    nd = pytest.importorskip("ncore.data")
    assert isinstance(write.lidar_parameters(m), nd.RowOffsetStructuredSpinningLidarModelParameters)


@pytest.mark.parametrize(
    "model,cls,arrays",
    [
        (
            "opencv-pinhole",
            "OpenCVPinholeCameraModelParameters",
            {"radial_coeffs": 6, "tangential_coeffs": 2, "thin_prism_coeffs": 4},
        ),
        ("opencv-fisheye", "OpenCVFisheyeCameraModelParameters", {"radial_coeffs": 4}),
        # an ideal pinhole is an OpenCV pinhole (the same projection)
        (
            "ideal-pinhole",
            "OpenCVPinholeCameraModelParameters",
            {"radial_coeffs": 6, "tangential_coeffs": 2, "thin_prism_coeffs": 4},
        ),
        ("fov", None, None),
    ],
)
def test_ncore_camera_model_arrays(nc, model, cls, arrays):
    _, write = nc
    intr = {
        "model": model,
        "resolution": [320, 240],
        "focal_length": [300.0, 301.0],
        "principal_point": [160.0, 120.0],
        "radial_coeffs": [0.1] * (arrays or {}).get("radial_coeffs", 0),
        "tangential_coeffs": [0.01, 0.02],
        "thin_prism_coeffs": [0.0] * 4,
        "shutter_type": "rolling_top_to_bottom",
    }
    if cls is None:
        with pytest.raises(ValueError):
            write.camera_arrays(intr)
        return
    name, kw = write.camera_arrays(intr)
    assert name == cls and kw["shutter_type"] == "ROLLING_TOP_TO_BOTTOM"
    assert kw["resolution"].dtype == np.uint64 and kw["resolution"].tolist() == [320, 240]
    assert set(kw) == {"resolution", "shutter_type", "principal_point", "focal_length", *arrays}
    for key, n in {"principal_point": 2, "focal_length": 2, **arrays}.items():
        assert kw[key].dtype == np.float32 and kw[key].shape == (n,), key
    if model == "ideal-pinhole":  # zero coefficients, whatever the file held
        assert not any(kw[k].any() for k in arrays), kw


def test_ncore_mask_is_decoded_as_png_only(nc, tmp_path):
    """The mask comes unchanged from the supplier. Pillow would sniff and decode another format named .png."""
    convert, _ = nc
    (tmp_path / "masks").mkdir()
    run, path = convert.LocalRun(tmp_path), tmp_path / "masks/cam.png"
    Image.new("L", (4, 3), 255).save(path, format="PNG")
    assert convert._mask(run, "cam", [4, 3]).size == (4, 3)
    with pytest.raises(convert.Refused, match="mask_size:cam"):
        convert._mask(run, "cam", [8, 6])
    Image.new("L", (4, 3), 255).save(path, format="JPEG")
    with pytest.raises(convert.Refused, match="mask_not_png:cam"):
        convert._mask(run, "cam", [4, 3])


EXT_RUN, NC_RUN = "01m8000000000000000000ext1", "01m8000000000000000000nc01"
EXT = f"extracted/source={SRC}/drive_id={DRIVE}/run_id={EXT_RUN}/"
NC_OUT = f"ncore/source={SRC}/drive_id={DRIVE}/run_id={NC_RUN}/"
SEQ = f"{DRIVE}_t0_d20"


def ncore_checks(cameras=(), lidars=(), **extra) -> dict:
    """A PASS checks.json of NC_RUN: a main store and one store per sensor."""
    stores = [
        {"path": f"{SEQ}.ncore4.zarr.itar", "components": {}},
        *({"path": f"{SEQ}.ncore4-{c}.zarr.itar", "components": {"cameras": {c: {}}}} for c in cameras),
        *({"path": f"{SEQ}.ncore4-{x}.zarr.itar", "components": {"lidars": {x: {}}}} for x in lidars),
    ]
    return {
        "schema": "physical-ai/ncore-checks",
        "verdict": "PASS",
        "drive": DRIVE,
        "source": SRC,
        "run": NC_RUN,
        "sequence_id": SEQ,
        "sequence_sha256": "a" * 64,
        "sequence_meta": {"component_stores": stores},
        **extra,
    }


NCORE_VERDICT = {
    "schema": "physical-ai/recording-qc",
    "schema_version": 1,
    "drive": DRIVE,
    "run": EXT_RUN,
    "drive_id": DRIVE,
    "run_id": EXT_RUN,
    "verdict": "PASS",
    "ncore_ready": True,
    "ncore_blockers": [],
}
NCORE_FAILURES = {  # case: (verdict changes, NCORE_* env changes, camera source, anonymised/ objects, reasons)
    "fail": ({"verdict": "FAIL"}, {}, "extracted", False, ["verdict:FAIL"]),
    "not_ncore_ready": (
        {"ncore_ready": False, "ncore_blockers": ["poses:missing"]},
        {},
        "extracted",
        False,
        ["not_ncore_ready", "poses:missing"],
    ),
    "other_run": (
        {"run": "01m8000000000000000000ext0", "run_id": "01m8000000000000000000ext0"},
        {},
        "extracted",
        False,
        ["verdict:run"],
    ),
    "anonymised_missing": ({}, {}, "anonymised", False, ["anonymised_missing:cam"]),
    "anonymised_stale": ({}, {}, "anonymised", True, ["anonymised_stale:cam"]),
    "window_outside_poses": ({}, {"NCORE_START_S": "100"}, "extracted", False, ["window_outside_poses"]),
    "window_too_large": ({}, {}, "extracted", False, ["window_too_large"]),
    # no frames table is readable (a 403 on HeadObject is missing too)
    "no_sensors": ({}, {}, "anonymised", False, ["no_sensors"]),
}


def _ncore_job(convert, monkeypatch, lake, tmp_path, source="extracted", **env) -> tuple[int, Path]:
    """convert.main job with the env of data ncore -> (exit code, the records file)."""
    for k, v in {
        "RUN_ID": NC_RUN,
        "NCORE_SOURCE": SRC,
        "NCORE_DRIVE": DRIVE,
        "NCORE_EXTRACT_RUN": EXT_RUN,
        "NCORE_START_S": "0",
        "NCORE_DURATION_S": "20",
        "AWS_REGION": "us-east-2",
        **env,
    }.items():
        monkeypatch.setenv(k, v)
    records = tmp_path / "records.tsv"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        code = convert.main(
            ["job", "--bucket", BUCKET, "--catalog", BUCKET, "--camera-source", source, "--records", str(records)],
            s3=lake,
        )
    return code, records


@pytest.mark.parametrize("case", [*sorted(NCORE_FAILURES), "bad_drive", "erased"])
def test_ncore_job_fails_closed(nc, monkeypatch, tmp_path, extracted, case):
    """Each refusal comes before NCore is imported. A bad NCORE_DRIVE or an inactive drive writes nothing."""
    convert, _ = nc
    _, _, run_dir = extracted
    monkeypatch.setitem(sys.modules, "ncore", None)  # any NCore import fails
    lake = LakeS3()
    active_drive(lake, status="erasing" if case == "erased" else "active")
    upload_tree(lake, run_dir, EXT.rstrip("/"))
    changes, env, source, anonymised, reasons = NCORE_FAILURES.get(
        case, ({}, {"NCORE_DRIVE": "d.1"} if case == "bad_drive" else {}, "extracted", False, None)
    )
    lake.upload(EXT + "verdict.json", json.dumps({**NCORE_VERDICT, **changes}))
    anon = f"anonymised/source={SRC}/drive_id={DRIVE}/cam.mp4"
    if anonymised:  # the blurred video of an earlier extraction run
        lake.upload(anon, (run_dir / "cameras/cam.mp4").read_bytes())
        lake.upload(
            anon + ".anon.json",
            json.dumps(
                {
                    "verdict": "PASS",
                    "original": {
                        "uri": f"s3://{BUCKET}/extracted/source={SRC}/drive_id={DRIVE}/run_id=01m8000000000000000000ext0/"
                        "cameras/cam.mp4"
                    },
                }
            ),
        )
    if case == "window_too_large":
        monkeypatch.setattr(convert, "free_bytes", lambda path: 1)
    if case == "no_sensors":
        for k in ("cameras/cam.frames.parquet", "lidars/lidar_top.frames.parquet"):
            del lake.versions[EXT + k]
    before = len(lake.puts())
    code, records = _ncore_job(convert, monkeypatch, lake, tmp_path, source, **env)
    if reasons is None:
        assert code == 2 and lake.puts()[before:] == [] and not records.exists()
        return
    doc = lake.json(NC_OUT + "checks/checks.json")
    sensors = [w for w in doc["warnings"] if not w.startswith("time_base:")]  # no time_base.json here: first pose
    skipped = ["no_frames_skipped:cam", "no_frames_skipped:lidar_top"] if case == "no_sensors" else []
    assert (code, doc["verdict"], doc["reasons"], sensors) == (1, "FAIL", reasons, skipped)
    assert lake.keys("ncore/") == [NC_OUT + "checks/checks.json"] and lake.puts()[before:] == [
        NC_OUT + "checks/checks.json"
    ]
    lines = records.read_text().splitlines()
    assert (
        f"param\tdrive\t{DRIVE}" in lines
        and f"param\tsource\t{SRC}" in lines
        and any(line.startswith(f"input\ts3://{BUCKET}/{EXT}verdict.json\tverdict.json\t{{") for line in lines)
    )


def test_ncore_job_writes_its_run_in_the_ncore_tier(nc, monkeypatch, tmp_path, extracted):
    """START_S counts from the time base. checks.json goes last: under 128 KB, no absolute time or position."""
    convert, write = nc
    _, _, run_dir = extracted
    got = _record_writer(write, monkeypatch)
    monkeypatch.setattr(convert, "read_back", lambda *a: {"reasons": [], "warnings": [], "projection": {}})
    lake = LakeS3()
    active_drive(lake)
    upload_tree(lake, run_dir, EXT.rstrip("/"))
    lake.upload(EXT + "verdict.json", json.dumps(NCORE_VERDICT))
    first = pq.read_table(run_dir / "signals/odom.parquet").column("t_us").to_pylist()[0]
    base_ns = (first - 3 * 10**6) * 1000  # the drive starts 3 s before its first pose
    lake.upload(EXT + "time_base.json", json.dumps({"time_base": DRIVE, "time_base_ns": base_ns}))
    code, _ = _ncore_job(convert, monkeypatch, lake, tmp_path, NCORE_START_S="5", NCORE_DURATION_S="3")
    assert code == 0 and got["t_us"][0] >= first + 2 * 10**6 and got["seq"] == f"{DRIVE}_t5_d3"
    outs = [k for k in lake.puts() if k.startswith("ncore/")]
    assert outs[-1] == NC_OUT + "checks/checks.json" and all(k.startswith(NC_OUT) for k in outs)
    assert NC_OUT + "georeference.json" in outs
    body = lake._version(NC_OUT + "checks/checks.json")[2]
    doc = json.loads(body)
    assert len(body) < 128 * 1024 and doc["verdict"] == "PASS" and doc["time_base"] == DRIVE
    assert doc["window"]["t_start_ns"] == int(got["t_us"][0]) * 1000 - base_ns and "start_us" not in doc["window"]
    assert doc["georeference"]["status"] == "insufficient" and "origin_llh" not in doc["georeference"]


@pytest.mark.parametrize("case", ["no_intrinsics", "not_anonymised"])
def test_ncore_job_leaves_out_a_camera_it_cannot_take(nc, monkeypatch, tmp_path, extracted, case):
    """The run PASSes without it. A verdict without passed_cameras waits for each blurred video (fail closed)."""
    convert, write = nc
    _, _, run_dir = extracted
    got = _record_writer(write, monkeypatch)
    monkeypatch.setattr(convert, "read_back", lambda *a: {"reasons": [], "warnings": [], "projection": {}})
    lake = LakeS3()
    active_drive(lake)
    upload_tree(lake, run_dir, EXT.rstrip("/"))
    passed = {"passed_cameras": []} if case == "not_anonymised" else {}
    if case == "no_intrinsics":
        cal = json.loads((run_dir / "calibration.json").read_text())
        cal["sensors"]["cam"]["intrinsics"] = None
        lake.upload(EXT + "calibration.json", json.dumps(cal))
    lake.upload(EXT + "verdict.json", json.dumps({**NCORE_VERDICT, **passed}))
    source = "anonymised" if case == "not_anonymised" else "extracted"
    code, _ = _ncore_job(convert, monkeypatch, lake, tmp_path, source)
    doc = lake.json(NC_OUT + "checks/checks.json")
    skipped = {"no_intrinsics": "no_intrinsics_skipped:cam", "not_anonymised": "not_anonymised_skipped:cam"}[case]
    assert (code, doc["verdict"], skipped in doc["warnings"]) == (0, "PASS", True), doc
    assert (sorted(got["cameras"]), sorted(got["lidars"])) == ([], ["lidar_top"])
    assert not [k for op, k, _ in lake.calls if k.startswith("anonymised/")]

    rig_doc = {"sensors": {"cam": {"type": "camera"}, "rear": {"type": "camera"}}}
    extracted_uri = f"s3://{BUCKET}/{EXT}"
    assert convert.anonymised_waiting(
        rig_doc, lambda cid: None, extracted_uri, convert.passed_cameras({"passed_cameras": ["rear"]})
    ) == ["rear"]
    assert convert.anonymised_waiting(rig_doc, lambda cid: None, extracted_uri, convert.passed_cameras({})) == [
        "cam",
        "rear",
    ]


@pytest.mark.parametrize("typ", ["geometry_msgs/msg/PoseStamped", "geometry_msgs/msg/PoseWithCovarianceStamped"])
def test_a_pose_topic_gives_the_poses(rec, tmp_path, capsys, typ):
    """The pose of the rig frame, no velocities. Without a camera or lidar the only NCore blocker is no_sensors."""
    T = HUMBLE.types
    pose = T["geometry_msgs/msg/Pose"](
        position=T["geometry_msgs/msg/Point"](x=1.0, y=0.0, z=0.0),
        orientation=T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0),
    )
    if typ.endswith("WithCovarianceStamped"):
        pose = T["geometry_msgs/msg/PoseWithCovariance"](pose=pose, covariance=np.zeros(36))
    msgs = [
        ("/pose", typ, T0_NS + i * 2 * 10**7, T[typ](header=_header(HUMBLE, T0_NS + i * 2 * 10**7, "map"), pose=pose))
        for i in range(250)
    ]
    rig = {
        "schema_version": 1,
        "poses": "pose",
        "sensors": {"pose": {"type": "odometry", "topic": "/pose", "rate_hz": 50}},
    }
    code, v = run_local(rec, capsys, local_mcap(tmp_path, msgs), rig, "--out-dir", str(tmp_path / "out"))
    assert (code, v["verdict"], v["ncore_blockers"]) == (0, "PASS", ["no_sensors"])
    assert v["checks"]["sensors"]["pose"]["count"] == 250
    table = pq.read_table(tmp_path / "out/signals/pose.parquet").to_pydict()
    assert set(table["x"]) == {1.0} and set(table["vx"]) == {None}


def test_ncore_export_plan_copies_only_listed_files(nc):
    """sequence.sha256 first and checks.json last, only from a PASS of the named run with a 64-hex sequence_sha256."""
    convert, _ = nc
    doc = ncore_checks(
        ("cam_front",),
        ("lidar_top",),
        files=[
            f"sequence/{SEQ}.json",
            "georeference.json",
            "checks/projection_cam_front_standstill.png",
            "checks/projection_cam_front_motion.png",
            "checks/camera_cam_front.mp4",
            "checks/lidar_bev_lidar_top.mp4",
            "notes.txt",
            "checks/../x.png",
            "checks/../x.mp4",
        ],
    )
    files, errors = convert.export_files(doc, NC_RUN)
    assert not errors and files == [
        "sequence/sequence.sha256",
        f"sequence/{SEQ}.json",
        *(f"sequence/{s['path']}" for s in doc["sequence_meta"]["component_stores"]),
        "checks/camera_cam_front.mp4",
        "checks/lidar_bev_lidar_top.mp4",
        "checks/projection_cam_front_motion.png",
        "checks/projection_cam_front_standstill.png",
        "georeference.json",
        "checks/checks.json",
    ]
    # without the list's sha256 the export cannot check the files
    unhashed = {k: v for k, v in doc.items() if k != "sequence_sha256"}
    for bad in (unhashed, {**doc, "sequence_sha256": "A" * 64}):
        assert convert.export_files(bad, NC_RUN) == ([], ["sequence_sha256"]), bad
    assert convert.launch_values(doc, "s3://gpu/x/sequence/") == [
        "DATASET_S3=s3://gpu/x/sequence/",
        "CAMERAS=cam_front",
        "LIDAR=lidar_top",
        "LIDAR_ID=lidar_top",
    ]
    stores = doc["sequence_meta"]["component_stores"]
    other = {**doc, "sequence_meta": {"component_stores": [*stores, {"path": "d2_t0_d20.ncore4-cam.zarr.itar"}]}}
    outside = {**doc, "sequence_meta": {"component_stores": [*stores, {"path": f"../{SEQ}.ncore4-cam.zarr.itar"}]}}
    for bad, run in (
        ({**doc, "verdict": "FAIL"}, NC_RUN),
        (other, NC_RUN),
        (outside, NC_RUN),
        (doc, EXT_RUN),
        ({**doc, "sequence_id": f"{SEQ}/.."}, NC_RUN),
    ):
        assert convert.export_files(bad, run)[0] == [], (bad, run)


class _Sensor:
    """The part of an NCore sensor that bev_video reads. Lidar points are in the sensor frame at the sweep's end."""

    def __init__(self, times_us, T_sensor_rig, points=None):
        self.frames_timestamps_us = np.asarray(times_us, np.uint64)
        self.T_sensor_rig, self.points = T_sensor_rig, points

    def get_frame_image(self, i: int):
        return Image.new("RGB", (64, 48), (8 * i, 0, 0))

    def get_closest_frame_index(self, t_us: int, relative_frame_time: float) -> int:
        mid = self.frames_timestamps_us.astype(np.int64).mean(axis=1)
        return int(np.argmin(np.abs(mid - t_us)))

    def get_frame_point_cloud(self, i: int, motion_compensation: bool, with_start_points: bool):
        if self.points is None:
            raise RuntimeError("no sweep")
        return type("Cloud", (), {"xyz_m_end": self.points})()


def test_check_videos_pair_the_front_camera_with_the_lidar_from_above(nc, tmp_path):
    """The same frames and times, as H.264 with the index first. A lidar that does not read warns and leaves no
    video."""
    if "libx264" not in av.codecs_available:
        pytest.skip("this computer's PyAV has no libx264 (the NCore job's wheel has it)")
    convert, _ = nc
    t0 = 1_700_000_000_000_000
    cam_times = [(t0 + i * 33_333, t0 + i * 33_333) for i in range(30)]
    ahead, behind = np.eye(4), np.eye(4)  # camera -> rig: the optical axis (z) along rig x, or against it
    ahead[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    behind[:3, :3] = [[0, 0, -1], [1, 0, 0], [0, -1, 0]]
    lidar_T = np.eye(4)
    lidar_T[2, 3] = 1.8
    points = np.array([[10.0, 0.0, -1.8], [0.0, 10.0, 0.5]])
    sweeps = [(t0 + j * 100_000, t0 + j * 100_000 + 99_000) for j in range(4)]

    class Loader:  # SequenceLoaderV4's sensor getters
        def __init__(self, lidar_points):
            self.sensors = {
                "back": _Sensor(cam_times, behind),
                "front": _Sensor(cam_times, ahead),
                "lidar_top": _Sensor(sweeps, lidar_T, lidar_points),
            }
            self.get_camera_sensor = self.get_lidar_sensor = self.sensors.__getitem__

    out = tmp_path / "checks"
    warnings, entry = convert.bev_video(Loader(points), out, ["back", "front"], ["lidar_top"], t0)
    assert warnings == [] and entry["camera"] == "front" and entry["lidar"] == "lidar_top"
    assert (entry["frames"], entry["fps"], entry["frame_step"]) == (10, 10.0, 3)
    assert entry["t_s"][:2] == [0.0, 0.1] and len(entry["t_s"]) == 10
    assert [entry["camera_video"], entry["lidar_video"]] == [
        "checks/camera_front.mp4",
        "checks/lidar_bev_lidar_top.mp4",
    ]
    for rel in (entry["camera_video"], entry["lidar_video"]):
        path = tmp_path / rel
        with av.open(str(path)) as c:
            vs = c.streams.video[0]
            assert (sum(1 for _ in c.decode(vs)), float(vs.average_rate), vs.codec_context.name) == (10, 10.0, "h264")
        head = path.read_bytes()[:4096]
        assert -1 < head.find(b"moov") < head.find(b"mdat") or b"mdat" not in head  # faststart: the index first
    doc = {**convert._checks("d1", None, 0, 20, "extracted"), "bev_video": entry}
    assert json.loads(convert.readable_checks(doc, None))["bev_video"] == entry
    # from above: x forward up the image, y to the left. 7.2 pixels a metre around the centre (360, 360).
    img = convert.bev_image(points + [0, 0, 1.8], 0.0, 0.0)
    assert img[288, 360].any() and img[360, 288].any() and not img[432, 360].any() and not img[360, 432].any()

    # the dataset's front camera wins (Argoverse 2: ring_front_center, not the more forward stereo camera),
    # else the camera that looks most forward
    assert convert.bev_video(Loader(points), out, ["back", "front"], ["lidar_top"], t0, "back")[1]["camera"] == "back"
    assert convert.bev_video(Loader(points), out, ["back", "front"], ["lidar_top"], t0, "side")[1]["camera"] == "front"
    for f in out.iterdir():
        f.unlink()
    assert convert.bev_video(Loader(points), out, ["front"], [], t0) == ([], None)
    assert convert.bev_video(Loader(None), out, ["front"], ["lidar_top"], t0) == (["bev_video:RuntimeError"], None)
    assert list(out.iterdir()) == []


@pytest.mark.parametrize("case", ["pass", "fail", "region", "tampered", "unhashed"])
def test_ncore_export_job_copies_a_pass_run_last_checks(nc, monkeypatch, tmp_path, case):
    """Each file is checked against sequence.sha256, and checks.json goes last. A changed file stops the copy."""
    monkeypatch.syspath_prepend(str(ROOT / "containers/recording"))
    export = load_module("ncore_export", ROOT / "containers/recording/ncore_export.py")
    convert, _ = nc
    lake, gpu = LakeS3(), LakeS3()
    active_drive(lake)
    xid = "01m8000000000000000000xp01"
    rc = convert.drive_catalog().RC
    rc.allocate(
        rc.Boto3Store(BUCKET, "us-east-2", client=lake),
        stage="ncore-export",
        job="ncore-export",
        region="us-east-2",
        launcher="bin/data_ncore.py",
        command="data ncore-export",
        backend="batch",
        wait_min=60,
        max_skew_s=60,
        run_id=xid,
        params={"DRIVE": DRIVE},
    )
    files = [f"sequence/{SEQ}.json", f"sequence/{SEQ}.ncore4.zarr.itar", "georeference.json"]
    for f in [*files, "sequence/other.bin"]:
        lake.upload(NC_OUT + f, b"x" * 10)
    # the sequence files' sha256 list, as ncore_convert.sequence_sha256 writes it
    (tmp_path / "sequence").mkdir()
    for f in files[:2]:
        (tmp_path / f).write_bytes(b"x" * 10)
    digest = convert.sequence_sha256(tmp_path / "sequence")
    lines = (tmp_path / "sequence/sequence.sha256").read_bytes()
    assert digest == hashlib.sha256(lines).hexdigest() and lines.count(b"\n") == 2
    lake.upload(NC_OUT + "sequence/sequence.sha256", lines)
    if case == "tampered":
        lake.upload(NC_OUT + files[1], b"y" * 10)  # replaced after the conversion: another sha256, the same name
    checks = ncore_checks(
        verdict="FAIL" if case == "fail" else "PASS", files=[*files, "sequence/other.bin"], sequence_sha256=digest
    )
    if case == "unhashed":
        del checks["sequence_sha256"]
    lake.upload(NC_OUT + "checks/checks.json", json.dumps(checks))
    env = {
        "RUN_ID": xid,
        "NCORE_SOURCE": SRC,
        "NCORE_DRIVE": DRIVE,
        "NCORE_RUN": NC_RUN,
        "AWS_REGION": "us-east-2",
        "DEST_REGION": "us-west-2" if case == "region" else "us-east-2",
        "NCORE_EXPORT_TARGETS": "us-east-2=gpu",
        "AWS_BATCH_JOB_ID": "job-1",
        "AWS_BATCH_JOB_ATTEMPT": "1",
    }
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
        code = export.run_job(lake, BUCKET, BUCKET, env=env, dest_s3=gpu)
    if case == "region":
        assert code == 2 and gpu.puts() == [] and status_of(lake, "ncore-export", xid)["status"] == "allocated"
        return
    rj = lake.json(layout.run_prefix("ncore-export", xid, "restricted") + "run.json")
    if case in ("fail", "unhashed"):
        assert code == 1 and gpu.puts() == [] and rj["status"] == "FAILED"
        assert status_of(lake, "ncore-export", xid)["status"] == "failed"
        assert rj["params"]["reasons"] == (
            ["checks:sequence_sha256"] if case == "unhashed" else ["checks:verdict:FAIL"]
        )
        return
    if case == "tampered":
        assert code == 1 and rj["status"] == "FAILED" and rj["params"]["reasons"] == [f"sha256:{SEQ}.ncore4.zarr.itar"]
        assert NC_OUT + "checks/checks.json" not in gpu.puts() and NC_OUT + files[1] not in gpu.puts()
        return
    assert code == 0 and gpu.puts() == [
        NC_OUT + f for f in ["sequence/sequence.sha256", files[0], files[1], files[2], "checks/checks.json"]
    ]
    assert {c.get("Tagging") for op, k, c in gpu.calls if op == "put"} == {"pai-pii=unredacted"}  # the unblurred frames
    assert json.loads(gpu._version(NC_OUT + "checks/checks.json")[2]) == checks
    assert rj["status"] == "SUCCEEDED" and status_of(lake, "ncore-export", xid)["status"] == "succeeded"
    assert f"DATASET_S3=s3://gpu/{NC_OUT}sequence/" in out.getvalue()


def test_ncore_convert_round_trip(nc, tmp_path, extracted):
    pytest.importorskip("ncore")
    pytest.importorskip("torch")
    from ncore.data import OpenCVPinholeCameraModelParameters
    from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4

    convert, _ = nc
    _, _, run_dir = extracted
    out = tmp_path / "out"
    with contextlib.redirect_stdout(io.StringIO()):
        assert convert.main(["convert", "--extraction-dir", str(run_dir), "--drive", "d1", "--out", str(out)]) == 0
    doc = json.loads((out / "checks/checks.json").read_text())
    assert (doc["verdict"], doc["sequence_id"]) == ("PASS", "d1_t0_d20")
    assert "projection:cam:no_motion" in doc["warnings"] and (out / "checks/projection_cam_standstill.png").is_file()
    seq_json = out / "sequence/d1_t0_d20.json"
    assert sorted(s["path"] for s in json.loads(seq_json.read_text())["component_stores"]) == [
        "d1_t0_d20.ncore4-cam.zarr.itar",
        "d1_t0_d20.ncore4-lidar_top.zarr.itar",
        "d1_t0_d20.ncore4.zarr.itar",
    ]

    loader = SequenceLoaderV4(SequenceComponentGroupsReader([seq_json]))
    assert (loader.camera_ids, loader.lidar_ids) == (["cam"], ["lidar_top"])
    cam, lidar = loader.get_camera_sensor("cam"), loader.get_lidar_sensor("lidar_top")
    assert (cam.frames_count, lidar.frames_count) == (doc["sensors"]["cam"]["written"], 90)
    # NuRec's reader needs the lidar model and each ray's cell
    assert lidar.model_parameters.n_rows == 1 and lidar.get_frame_ray_bundle_model_element(0).shape[1] == 2
    params = cam.model_parameters
    assert isinstance(params, OpenCVPinholeCameraModelParameters)
    np.testing.assert_allclose(params.focal_length, [300, 300])
    np.testing.assert_allclose(params.radial_coeffs, [0.1, -0.05, 0.01, 0, 0, 0], rtol=1e-6)
    cal = json.loads((run_dir / "calibration.json").read_text())["sensors"]
    for sid in ("cam", "lidar_top"):
        np.testing.assert_allclose(
            loader.pose_graph.evaluate_poses(sid, "rig", np.array([0], np.uint64))[0],
            cal[sid]["T_sensor_rig"],
            atol=1e-6,
        )
    ends = np.array([doc["window"]["start_us"], doc["window"]["end_us"]], np.uint64)
    np.testing.assert_allclose(
        loader.pose_graph.evaluate_poses("rig", "world", ends), np.tile(np.eye(4), (2, 1, 1)), atol=1e-6
    )
    for i in (0, lidar.frames_count - 1):
        start, end = lidar.frames_timestamps_us[i]
        t = lidar.get_frame_ray_bundle_timestamp_us(i)
        assert start <= t.min() and t.max() <= end


# --- GNSS georeference (design D10) -------------------------------------------------------------------------------
GEO_ORIGIN = (45.0, 9.0, 120.0)  # latitude, longitude (degrees), ellipsoidal height (m)
WGS84_A, WGS84_F = 6378137.0, 1 / 298.257223563


@pytest.fixture
def geo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "containers/recording"))
    import recording_georef

    return recording_georef


def _enu_to_llh(enu):
    """ENU at GEO_ORIGIN -> WGS 84, independent of the code under test. Within a millimetre over tens of metres."""
    lat0, lon0, h0 = GEO_ORIGIN
    e2 = WGS84_F * (2 - WGS84_F)
    s2 = np.sin(np.radians(lat0)) ** 2
    meridian, prime = WGS84_A * (1 - e2) / (1 - e2 * s2) ** 1.5, WGS84_A / np.sqrt(1 - e2 * s2)
    e, n, u = np.asarray(enu, float).T
    return lat0 + np.degrees(n / meridian), lon0 + np.degrees(e / (prime * np.cos(np.radians(lat0)))), h0 + u


GEOREF_DRIVES = {  # case: (seconds, speed m/s, turn rate rad/s, fix status, expected status, reason prefix)
    "loop": (40, 5.0, 1 / 6, 0, "ok", None),  # one circle of 30 m radius
    "short": (10, 1.0, 0.0, 0, "insufficient", "baseline:"),  # 10 m straight: no heading
    "no_fix": (40, 5.0, 1 / 6, -1, "insufficient", "fixes:0<"),
}


@pytest.mark.parametrize("case", sorted(GEOREF_DRIVES))
def test_georeference_recovers_a_known_yaw_and_offset(geo, case):
    """The fit places the first rig pose at its WGS 84 position. A short straight drive or no fix is insufficient."""
    seconds, speed, turn, status, want, reason = GEOREF_DRIVES[case]
    yaw, offset, lever = np.radians(30.0), np.array([12.0, -7.0, 3.0]), np.array([0.5, 0.0, 1.6])
    c, s = np.cos(yaw), np.sin(yaw)
    R_true = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def rig(t):  # rig position and heading in the odometry world after t seconds
        h = turn * t
        xy = (np.sin(h) / turn, (1 - np.cos(h)) / turn) if turn else (speed * t, 0.0)
        return np.array([*xy, 0.0]) * (speed if turn else 1.0), h

    t0 = 1_700_000_000 * 10**6
    pt = np.arange(seconds * 10) / 10
    pos, head = zip(*(rig(t) for t in pt))
    odom = {
        "x": [p[0] for p in pos],
        "y": [p[1] for p in pos],
        "z": [p[2] for p in pos],
        "qx": [0.0] * len(pt),
        "qy": [0.0] * len(pt),
        "qz": list(np.sin(np.array(head) / 2)),
        "qw": list(np.cos(np.array(head) / 2)),
    }
    ft = np.arange(seconds * 5) / 5 + 0.05
    antenna = []
    for t in ft:
        p, h = rig(t)
        antenna.append(
            R_true @ (p + np.array([[np.cos(h), -np.sin(h), 0], [np.sin(h), np.cos(h), 0], [0, 0, 1]]) @ lever) + offset
        )
    lat, lon, alt = _enu_to_llh(antenna)
    fixes = {
        "t_us": t0 + np.round(ft * 1e6).astype(np.int64),
        "lat_deg": lat,
        "lon_deg": lon,
        "alt_m": alt,
        "status": np.full(len(ft), status),
        "cov_0": np.full(len(ft), 4e-4),
        "cov_4": np.full(len(ft), 4e-4),
        "cov_type": np.full(len(ft), 2),
    }
    t_us = t0 + np.round(pt * 1e6).astype(np.int64)
    T_rig = geo.rig_poses(odom, np.eye(4))
    window = geo.window_us(t_us, 0, seconds)
    out = geo.georeference(fixes, t_us, T_rig, lever, window)
    assert out["status"] == want, out["reasons"]
    if reason:
        assert any(r.startswith(reason) for r in out["reasons"]) and out["T_world_world_global"] is None, out
        return
    T_oe = np.array(out["T_odomworld_enu"])
    assert abs(np.degrees(np.arctan2(T_oe[1, 0], T_oe[0, 0])) - 30.0) < 0.01
    assert out["fixes_used"] == len(ft) and out["rms_m"] < 0.01 and out["baseline_m"] > 2 * 30 - 1
    first = geo.geodetic_to_ecef(*(x[0] for x in _enu_to_llh([R_true @ pos[0] + offset])))
    np.testing.assert_allclose(np.array(out["T_world_world_global"])[:3, 3], first, atol=0.02)
    # the world frame is the first rig pose: its x axis is the rig's heading, turned by the yaw into ENU
    np.testing.assert_allclose(
        np.array(out["T_world_world_global"])[:3, :3],
        np.array(out["T_odomworld_ecef"])[:3, :3] @ T_rig[0][:3, :3],
        atol=1e-12,
    )


@pytest.mark.parametrize("impl", ["recording_georef", "map_georef"])
def test_wgs84_to_ecef_reference_points(geo, impl):
    """The numpy georeference and the standard-library supplier-map move give the closed-form values."""
    f = (
        geo.geodetic_to_ecef
        if impl == "recording_georef"
        else load_module("map_georef", ROOT / "scripts/map_georef.py").geodetic_to_ecef
    )
    a, b = WGS84_A, WGS84_A * (1 - WGS84_F)
    for llh, want in (
        ((0.0, 0.0, 0.0), (a, 0, 0)),
        ((0.0, 90.0, 0.0), (0, a, 0)),
        ((0.0, 180.0, 0.0), (-a, 0, 0)),
        ((90.0, 0.0, 0.0), (0, 0, b)),
        ((-90.0, 0.0, 0.0), (0, 0, -b)),
        ((0.0, 0.0, 1000.0), (a + 1000, 0, 0)),
    ):
        np.testing.assert_allclose(np.asarray(f(*llh), float), want, rtol=0, atol=1e-6)


class _Listed(LakeS3):
    """LakeS3 with the one-level listing (Delimiter "/") that the launcher reads."""

    def list_objects_v2(self, Bucket, Prefix, Delimiter=None, ContinuationToken=None):
        subs = sorted(
            {Prefix + k[len(Prefix) :].split("/", 1)[0] + "/" for k in self.keys(Prefix) if "/" in k[len(Prefix) :]}
        )
        return {"CommonPrefixes": [{"Prefix": p} for p in subs], "IsTruncated": False}


def _data_ncore(monkeypatch, s3, env: dict, gpu=None, anonymise=False) -> tuple[int, list, list, str]:
    """bin/data_ncore.py on fakes (s3: the data lake Region's, gpu: us-east-2's artifacts bucket) -> (exit code,
    allocations, submitted jobs, output)."""
    monkeypatch.setattr(sys, "path", list(sys.path))  # ncore_convert.py, which the launcher loads, adds its folders
    mod = load_module("data_ncore", ROOT / "bin/data_ncore.py")
    contract = {
        "bucket": BUCKET,
        "restricted-bucket": BUCKET,
        "recording-job-queue": "rec-queue",
        "ncore-job-definition": "ncore-jd",
        "ncore-export-job-definition": "export-jd",
        "ncore-samples-job-definition": "samples-jd",
    }
    monkeypatch.setattr(mod, "contract", lambda c, k, r: "gpu" if (c, k) == ("artifacts", "bucket") else contract[k])
    monkeypatch.setattr(mod, "anonymises", lambda region: anonymise)
    allocated, submitted = [], []
    monkeypatch.setattr(
        mod, "allocate", lambda lake, region, stage, wait, params, **kw: allocated.append((stage, params)) or NC_RUN
    )

    class Batch:
        def submit_job(self, **kw):
            submitted.append(kw)
            return {"jobId": "job-42"}

    clients = lambda service, region: (
        Batch() if service == "batch" else (gpu or _Listed()) if region == "us-east-2" else s3
    )  # noqa: E731
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
        code = mod.main([env.pop("CMD")], env, clients)
    return code, allocated, submitted, out.getvalue() + err.getvalue()


@pytest.mark.parametrize("ready", [True, False])
def test_data_ncore_submits_only_an_ncore_ready_current_extraction(monkeypatch, ready):
    """The newest PASS extraction counts, not a newer FAIL. A ready drive gets its run's records, then the job."""
    s3 = _Listed()
    active_drive(s3)
    s3.upload(EXT + "verdict.json", json.dumps({**NCORE_VERDICT, **({} if ready else {"ncore_ready": False})}))
    newer = f"extracted/source={SRC}/drive_id={DRIVE}/run_id=01m9000000000000000000ext2/"
    s3.upload(newer + "verdict.json", json.dumps({**NCORE_VERDICT, "verdict": "FAIL"}))
    env = {"DRIVE": DRIVE, "START_S": "30", "REGION": "us-east-1"}
    code, allocated, submitted, _ = _data_ncore(monkeypatch, s3, {**env, "CMD": "ncore", "DRY_RUN": "1"})
    assert code == (0 if ready else 2) and allocated == submitted == []
    code, allocated, submitted, text = _data_ncore(monkeypatch, s3, {**env, "CMD": "ncore"})
    if not ready:
        assert code == 2 and allocated == submitted == [] and "not_ncore_ready" in text
        return
    assert code == 0 and allocated == [("ncore", {"DRIVE": DRIVE, "INGEST_KEY": EXT + "verdict.json"})]
    (job,) = submitted
    assert (job["jobQueue"], job["jobDefinition"], job["jobName"]) == ("rec-queue", "ncore-jd", f"ncore-{DRIVE}")
    assert {e["name"]: e["value"] for e in job["containerOverrides"]["environment"]} == {
        "RUN_ID": NC_RUN,
        "NCORE_SOURCE": SRC,
        "NCORE_DRIVE": DRIVE,
        "NCORE_EXTRACT_RUN": EXT_RUN,
        "NCORE_START_S": "30",
    }
    assert f"RUN_ID={NC_RUN}" in text.splitlines()


@pytest.mark.parametrize("anon", ["missing", "stale", "ready"])
def test_data_ncore_waits_for_the_anonymised_videos(monkeypatch, anon):
    """The plan and the start refuse until each passed camera's blurred video of this run is there."""
    s3 = _Listed()
    active_drive(s3)
    s3.upload(EXT + "verdict.json", json.dumps({**NCORE_VERDICT, "passed_cameras": ["cam"]}))
    s3.upload(
        EXT + "rig.json",
        json.dumps(
            {"sensors": {"cam": {"type": "camera"}, "rear": {"type": "camera"}, "lidar_top": {"type": "lidar"}}}
        ),
    )
    run = EXT_RUN if anon == "ready" else "01m8000000000000000000ext0"  # stale: of an earlier extraction run
    anonymised = f"anonymised/source={SRC}/drive_id={DRIVE}/"
    original = f"s3://{BUCKET}/extracted/source={SRC}/drive_id={DRIVE}/run_id={run}/cameras/cam.mp4"
    if anon != "missing":
        s3.upload(anonymised + "cam.mp4.anon.json", json.dumps({"verdict": "PASS", "original": {"uri": original}}))
    for extra in ({"DRY_RUN": "1"}, {}):
        code, allocated, submitted, text = _data_ncore(
            monkeypatch, s3, {"CMD": "ncore", "DRIVE": DRIVE, "REGION": "us-east-1", **extra}, anonymise=True
        )
        if anon == "ready":
            assert code == 0, text
            continue
        assert code == 2 and allocated == submitted == [], text
        assert (
            f"anonymise has not written {anonymised} yet (cam; the job starts after QC; {CLI} runs jobs --queue "
            "anonymise shows it): run this again when it SUCCEEDED"
        ) in text, text
    assert len(submitted) == (anon == "ready")


@pytest.mark.parametrize("case", ["no_flag", "fail", "no_sha256", "pass", "copied"])
def test_data_ncore_export_needs_allow_unredacted_and_a_pass(monkeypatch, case):
    """Without sequence_sha256 it names the step that makes one. A copy with its checks.json is not copied again."""
    s3 = _Listed()
    active_drive(s3)
    doc = ncore_checks(verdict="FAIL" if case == "fail" else "PASS")
    if case == "no_sha256":
        del doc["sequence_sha256"]
    s3.upload(NC_OUT + "checks/checks.json", json.dumps(doc))
    gpu = _Listed()
    if case == "copied":  # the export job's copy of the same run is there (checks.json last)
        gpu.upload(NC_OUT + "checks/checks.json", s3._version(NC_OUT + "checks/checks.json")[2])
    env = {
        "CMD": "export",
        "DRIVE": DRIVE,
        "RUN": NC_RUN,
        "REGION": "us-east-2",
        "SRC_REGION": "us-east-1",
        **({} if case == "no_flag" else {"ALLOW_UNREDACTED": "1"}),
    }
    code, allocated, submitted, text = _data_ncore(monkeypatch, s3, env, gpu)
    if case in ("no_flag", "fail"):
        assert (
            code == 2
            and allocated == submitted == []
            and ("--allow-unredacted" in text if case == "no_flag" else "only a PASS conversion" in text)
        )
        return
    if case == "no_sha256":
        assert code == 2 and allocated == submitted == [], text
        assert (
            f"{NC_RUN}: checks.json has no sequence_sha256 (the sha256 of the sequence's file list), so the copy "
            f"cannot check the files: convert the window again with {CLI} data ncore --drive {DRIVE}"
        ) in text, text
        return
    if case == "copied":
        assert code == 0 and submitted == [] and "the copy is there already" in text
        return
    assert code == 0 and allocated == [("ncore-export", {"DRIVE": DRIVE, "INGEST_KEY": NC_OUT + "checks/checks.json"})]
    (job,) = submitted
    assert job["jobDefinition"] == "export-jd" and {
        e["name"]: e["value"] for e in job["containerOverrides"]["environment"]
    } == {"RUN_ID": NC_RUN, "NCORE_SOURCE": SRC, "NCORE_DRIVE": DRIVE, "NCORE_RUN": NC_RUN, "DEST_REGION": "us-east-2"}
    assert f"DATASET_S3=s3://gpu/{NC_OUT}sequence/" in text


@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
def test_sync_ncore_of_a_transfer_run_copies_only_a_pass_sequence(tmp_path, verdict):
    """bin/recording.sh sync-ncore TRANSFER_RUN=: a `launch transfer --ncore-out` sequence to datasets/ncore/."""
    run = "01mcc5rm000000000000000009"
    folder = f"runs/stage=transfer/dt=2027-01-15/run_id={run}/"
    seq, stem, cam = "own_t160_d40-real2real_snow", "own_front_wide_real2real_snow", "camera_front_wide_120fov"
    files = [f"{seq}.json", f"{seq}.ncore4.zarr.itar", f"{seq}.ncore4-{cam}.zarr.itar"]
    checks = tmp_path / "checks.json"
    checks.write_text(
        json.dumps(
            {
                "schema": "pai-auto/transfer-ncore-checks",
                "verdict": verdict,
                "transfer_run": run,
                "preset": "real2real_snow",
                "stem": stem,
                "camera": cam,
                "sequence_id": seq,
                "files": files,
                "window": {"first_rig_pose_us": 160_040_000, "shift_us": 160_000_000},
            }
        )
    )
    prefix = f"{folder}ncore/real2real_snow/{stem}"
    listing = tmp_path / "ls.txt"
    listing.write_text(
        "".join(
            f"2026-11-06 00:00:00 9 {k}\n"
            for k in [*(f"{prefix}/{f}" for f in [*files, "checks.json"]), f"{prefix}.log", f"{folder}ncore/x.json"]
        )
    )
    log = tmp_path / "aws.log"  # every aws call
    env = fake_aws_env(
        tmp_path,
        f'''echo "$*" >> "{log}"
        [ "$1" = --region ] && shift 2   # contract.sh with PAI_REGION
        case "$1 $2 $4" in
          "ssm get-parameter /pai-auto/artifacts/bucket") echo gpu ;;
        esac
        case "$1 $2" in
          "s3 ls") cat "{listing}" ;;
          "s3 cp") case "${{@: -2:1}}" in *checks.json) cp "{checks}" "${{@: -1}}" ;; esac ;;
        esac''',
    )
    env["PATH"] = (
        f"{env['PATH'].split(':', 1)[0]}:{os.path.dirname(sys.executable)}:{os.environ['PATH']}"  # this Python
    )

    def sync(**extra):
        return subprocess.run(
            ["bash", str(ROOT / "bin/recording.sh"), "sync-ncore"],
            capture_output=True,
            text=True,
            timeout=120,
            env={**env, "TRANSFER_RUN": run, **extra},
        )

    dry = sync(DRY_RUN="1")
    assert dry.returncode == (0 if verdict == "PASS" else 2) and "/datasets/" not in log.read_text(), dry.stderr
    r = sync()
    copies = [c.split()[-2:] for c in log.read_text().splitlines() if c.startswith("s3 cp") and "/datasets/" in c]
    if verdict == "FAIL":
        assert r.returncode == 2 and copies == [] and f"not copied: real2real_snow/{stem}" in r.stderr
        return
    assert r.returncode == 0, r.stderr
    dst = f"s3://gpu/datasets/ncore/{seq}/{run}/"
    assert copies == [[f"s3://gpu/{prefix}/{f}", dst + f] for f in files]
    assert f"DATASET_S3={dst}" in r.stdout and f"CAMERAS={cam}" in r.stdout and "LIDAR=none" in r.stdout
    assert "START_OFFSET_US counts from this sequence's first rig pose (t=160040000 us)" in r.stdout


def test_a_symbolic_link_in_the_recording_folder_is_named_not_skipped_silently(rec, tmp_path, capsys):
    # the upload copies only regular files: a link is named, never a silent no_recording_files or topic_missing
    import recording_rig as rig

    real = tmp_path / "real"
    real.mkdir()
    bare(write_ros2(real / "front", StoragePlugin.MCAP, small_drive(HUMBLE)), ".mcap")
    drive = tmp_path / "drive"
    drive.mkdir()
    (drive / "front.mcap").symlink_to(real / "front.mcap")
    assert rig.local_files(drive) == ([], ["front.mcap"])
    assert rig.main(["files", str(drive)]) == 1
    err = capsys.readouterr().err
    assert "warning: symbolic link not followed: front.mcap" in err and "hard link" in err
    assert "not a recording file" not in err and "error: no_recording_files" in err
    rig_file = tmp_path / "rig.yaml"
    rig_file.write_text("schema_version: 1\nsensors: {}\n")
    rig.main(["check", str(rig_file), str(drive)])
    assert "warning: symbolic link not followed: front.mcap" in capsys.readouterr().err
    # a linked ego mask (or masks/) is missing for the rig check, as the upload skips it
    (real / "masks").mkdir()
    (real / "masks/cam.png").write_bytes(b"png")
    (drive / "masks").mkdir()
    (drive / "masks/cam.png").symlink_to(real / "masks/cam.png")
    (drive / "masks/side.png").write_bytes(b"png")
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "masks").symlink_to(real / "masks")
    assert (rig.local_mask(drive, "side"), rig.local_mask(drive, "cam"), rig.local_mask(linked, "cam")) == (
        True,
        False,
        False,
    )


def test_a_changed_max_vcpus_makes_a_new_compute_environment_and_moves_the_queue(full_asm):
    """CloudFormation cannot change a Fargate compute environment's maxvCpus in place: update and rollback fail.
    The default keeps its logical ID."""

    def ces(asm):
        found = asm.resources("PhysicalAiAutoIngest", "AWS::Batch::ComputeEnvironment").items()
        fargate = {i: r["Properties"]["ComputeResources"] for i, r in found if "FARGATE" in str(r["Properties"])}
        used = json.dumps(asm.resources("PhysicalAiAutoIngest", "AWS::Batch::JobQueue"))
        assert all(f'"{i}"' in used for i in fargate)
        return {i: r["MaxvCpus"] for i, r in fargate.items()}

    before = ces(full_asm)
    assert len(before) == 3 and set(before.values()) == {16}
    values = {"qcMaxVcpus": "32", "recordingsMaxVcpus": "40", "datasetImportMaxVcpus": "8"}
    after = ces(cfn.synth({**cfn.ALL_FLAGS, **values}))
    assert sorted(after.values()) == [8, 32, 40] and not set(after) & set(before)


def test_the_split_limit_is_its_setting_and_the_records_of_its_queue_wait_for_it(full_asm):
    """QC, the probe and the split share a queue: deadline_at covers each attempt and the splits ahead, so a job that
    waits or runs again does not read as lost. disk_gib is the disk of the QC and split jobs."""
    other = cfn.synth({**cfn.ALL_FLAGS, "splitTimeoutHours": "6", "ingestDiskGib": "150"})
    for asm, hours, disk in ((full_asm, 4, 100), (other, 6, 150)):
        res = asm.templates["PhysicalAiAutoIngest"]["Resources"]
        assert _job_def(res, "SplitJobDef")["Timeout"]["AttemptDurationSeconds"] == hours * 3600
        for jd in ("QcJobDef", "SplitJobDef"):
            assert _job_def(res, jd)["ContainerProperties"]["EphemeralStorage"] == {"SizeInGiB": disk}, jd
        for jd in ("QcJobDef", "ProbeJobDef", "SplitJobDef"):
            env = {e["Name"]: e["Value"] for e in _job_def(res, jd)["ContainerProperties"]["Environment"]}
            assert env["SPLIT_TIMEOUT_MIN"] == str(hours * 60), jd

    dc, lake = load_module("drive_catalog_split", ROOT / "scripts/drive_catalog.py"), LakeS3()
    for stage, attempts_min in (("qc", 4 * 15), ("probe", 4 * 30), ("split", 4 * 360)):
        env = {"PAI_EVENT_TIME": EVENT_TIME, "PAI_EVENT_ID": stage, "SPLIT_TIMEOUT_MIN": "360", "AWS_BATCH_JOB_ID": "j"}
        job = dc.job_start(dc.RC.Boto3Store(BUCKET, "us-east-2", client=lake), stage, RAW + "cam.mp4", env)
        deadline = lake.json(layout.register_key(job.run_id))["deadline_at"]
        wait_s = dc.RC.parse_time(deadline) - dc.RC.parse_time(EVENT_TIME)
        assert wait_s == (attempts_min + 360 * dc.QUEUE_WAVES) * 60, stage


@pytest.mark.parametrize("stage", ["qc", "probe", "split"])
def test_an_ingest_job_goes_on_after_an_attempt_that_spot_reclaimed_during_its_start(stage):
    dc, lake = load_module("drive_catalog_retry", ROOT / "scripts/drive_catalog.py"), LakeS3()
    store = dc.RC.Boto3Store(BUCKET, "us-east-2", client=lake)
    env = {"PAI_EVENT_TIME": EVENT_TIME, "PAI_EVENT_ID": stage, "AWS_BATCH_JOB_ID": "job-1"}
    claims = [dc.job_start(store, stage, RAW + "cam.mp4", {**env, "AWS_BATCH_JOB_ATTEMPT": n}) for n in ("1", "3")]
    assert [c.attempt for c in claims] == [1, 2] and claims[0].run_id == claims[1].run_id
    with pytest.raises(dc.RC.CatalogError):  # attempt 1 no longer holds the run
        dc.job_end(store, claims[0], succeeded=True, passed=True)
    dc.job_end(store, claims[1], succeeded=True, passed=True)
    assert status_of(lake, stage, claims[1].run_id)["status"] == "succeeded"

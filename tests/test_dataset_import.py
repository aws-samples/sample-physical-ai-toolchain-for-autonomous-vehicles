"""The import of public datasets, offline: the job's stack resources, the framework with made-up adapters on in-memory
buckets, the launchers and the ZOD adapter (docs/design/datasets.md D2, D3)."""

import ast
import base64
import datetime
import email.utils
import gzip
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
import time
import zlib
from pathlib import Path

import pytest
import yaml

import cfn
from helpers import RIG_Z, ROOT, SETTINGS_ENV, load_module, xodr_road

sys.path.insert(0, str(ROOT / "containers/dataset_import"))
import dataset_adapters as A  # noqa: E402
import dataset_clips as C  # noqa: E402
import dataset_import as J  # noqa: E402
import dataset_origin as O  # noqa: E402
import adapter_zod as Z  # noqa: E402

ST = load_module("data_stage", ROOT / "bin/data_stage.py")
IM = load_module("data_import", ROOT / "bin/data_import.py")


def test_the_import_role_reads_only_staged_origins_and_creates_its_records_once(full_asm):
    """The fixed-name role writes only with If-None-Match and reads no secret. The restricted bucket's payload deny
    exempts it by name."""
    tmpl = full_asm.templates["PhysicalAiAutoIngest"]
    roles = [
        r
        for r in tmpl["Resources"].values()
        if r["Type"] == "AWS::IAM::Role"
        and cfn.render(r["Properties"].get("RoleName", "")).startswith("pai-auto-ingest-dataset-import-")
    ]
    assert len(roles) == 1
    statements = cfn.allow_statements_for_role(full_asm, "PhysicalAiAutoIngest", "DatasetImportJobRole")

    def tails(sid):
        return sorted(
            cfn.render(r).split("}/", 1)[1]
            for st in statements
            if st.get("Sid") == sid
            for r in cfn.as_list(st["Resource"])
        )

    assert tails("RestrictedRead") == ["raw/source=*/drive_id=*/upload.json", "raw/source=*/origin/*"]
    assert tails("RestrictedCreate") == [
        "private/drives/*",
        "raw/source=*/drive_id=*/*.mp4",
        "raw/source=*/drive_id=*/upload.json",
    ]
    assert all(
        st["Condition"] == {"Null": {"s3:if-none-match": "false"}} and cfn.as_list(st["Action"]) == ["s3:PutObject"]
        for st in statements
        if st.get("Sid") == "RestrictedCreate"
    )
    # S3 authorizes the tag of a created object as PutObjectTagging, which has no s3:if-none-match. So it is its own
    # grant, for the highest class only: a tag write lowers no class. Each create prefix gets only the tag value of
    # its writer (dataset_import.py _raw).
    assert tails("RestrictedCreateTagUnredacted") == ["raw/source=*/drive_id=*/*.mp4"]
    assert tails("RestrictedCreateTagNone") == ["raw/source=*/drive_id=*/upload.json"]
    for sid, pii in (("RestrictedCreateTagUnredacted", "unredacted"), ("RestrictedCreateTagNone", "none")):
        assert [st["Condition"] for st in statements if st.get("Sid") == sid] == [
            {
                "StringEquals": {"s3:RequestObjectTag/pai-pii": pii},
                "ForAllValues:StringEquals": {"s3:RequestObjectTagKeys": ["pai-pii"]},
            }
        ]
    assert not [st for st in statements if st.get("Sid") == "RestrictedWrite"]
    drives = [
        st
        for st in statements
        if any(cfn.render(r).endswith("/catalog/drives/*") for r in cfn.as_list(st["Resource"]))
        and "s3:PutObject" in cfn.as_list(st["Action"])
    ]
    assert drives and all(st["Condition"] == {"Null": {"s3:if-none-match": "false"}} for st in drives), drives
    tags = [st for st in statements if st.get("Sid") == "TagDriveRecords"]
    assert [cfn.as_list(st["Action"]) for st in tags] == [["s3:PutObjectTagging"]], tags
    assert tags[0]["Condition"]["StringEquals"] == {"s3:RequestObjectTag/pai-pii": "none"}, tags  # RECORD_PII
    # the artifacts bucket gets the NCore sequences and the maps only: the clips go to the data lake (D11)
    assert {st["Sid"] for st in statements if str(st.get("Sid", "")).startswith("Import")} == {
        "ImportNcore0",
        "ImportNcore0Key",
        "ImportMaps0",
        "ImportMaps0Key",
    }
    maps = [cfn.render(r) for st in statements if st.get("Sid") == "ImportMaps0" for r in cfn.as_list(st["Resource"])]
    assert len(maps) == 1 and "pai-auto-artifacts-" in maps[0] and maps[0].endswith("/maps/*"), maps
    actions = cfn.allowed_actions(statements)
    assert not [a for a in actions if a.startswith(("secretsmanager:", "ssm:")) or "Delete" in a], actions
    # -c anonymise=true: the NCore frames of a raw/ scene are the anonymise job's blurred videos, read only
    blurred = [
        st for st in statements if any(cfn.render(r).endswith("/anonymised/*") for r in cfn.as_list(st["Resource"]))
    ]
    assert blurred and not [a for st in blurred for a in cfn.as_list(st["Action"]) if a.startswith("s3:Put")]
    policy = cfn.render(full_asm.templates["PhysicalAiAutoDataLake"])
    assert "pai-auto-ingest-dataset-import-" in policy


def test_the_import_job_is_billed_per_import_with_a_timeout_and_443_egress(full_asm, default_asm):
    tmpl = full_asm.templates["PhysicalAiAutoIngest"]
    jd = next(
        r
        for lid, r in tmpl["Resources"].items()
        if r["Type"] == "AWS::Batch::JobDefinition" and lid.startswith("DatasetImportJobDef")
    )
    assert jd["Properties"]["Timeout"]["AttemptDurationSeconds"] == 6 * 3600
    assert jd["Properties"]["RetryStrategy"]["Attempts"] == 1
    command = cfn.render(jd["Properties"]["ContainerProperties"]["Command"])
    env = {e["Name"]: e["Value"] for e in jd["Properties"]["ContainerProperties"]["Environment"]}
    assert env["IMPORT_CAMERA_SOURCE"] == "anonymised"  # full_asm has -c anonymise=true: the gate fixes the frames
    # an adapter's own NCore set only with --ncore and the set's name, without the HF token (full_asm has the Hub
    # origin's secret)
    from stacks import pins as P

    for name, pkgs in (
        ("ncore-nuscenes", P.NCORE_NUSCENES_PIP),
        ("ncore-av2", P.NCORE_AV2_PIP),
        ("ncore-pai", P.NCORE_PAI_PIP),
    ):
        assert (
            f'if [ "${{IMPORT_NCORE:-0}}" = 1 ] && [ "${{IMPORT_NCORE_SET:-}}" = {name} ]; then '
            f"env -u HF_TOKEN {P.pip_install(pkgs)} && true; fi"
        ) in command.replace('\\"', '"'), name
    for name in ("adapter_ncore.py", "adapter_nuscenes_ncore.py", "dataset_nutables.py"):
        assert f"'pipeline/ingest/{name}','/tmp/{name}'" in command, name
    sg = next(
        r
        for lid, r in tmpl["Resources"].items()
        if r["Type"] == "AWS::EC2::SecurityGroup" and lid.startswith("DatasetImportSg")
    )
    egress = sg["Properties"]["SecurityGroupEgress"]
    assert {(e.get("FromPort"), e.get("ToPort")) for e in egress} <= {(443, 443), (53, 53), (8080, 8080)}
    # outside 443 only the TartanDrive store's address and port
    from stacks import ingest_stack as IS

    assert (
        [(e["CidrIp"], e["FromPort"]) for e in egress if e.get("FromPort") == 8080]
        == [(c, p) for c, p, _ in IS.DATASET_IMPORT_EXTRA_EGRESS]
        == [("128.237.74.20/32", 8080)]
    )
    assert "SecurityGroupIngress" not in sg["Properties"]
    # a new description replaces the group, which the Fargate compute environment cannot take in place
    assert sg["Properties"]["GroupDescription"] == "Dataset import jobs: no ingress, egress 443 only (S3 / ECR / pip)"
    ce = next(
        r
        for lid, r in tmpl["Resources"].items()
        if r["Type"] == "AWS::Batch::ComputeEnvironment" and lid.startswith("DatasetImportCe")
    )
    assert ce["Properties"]["ComputeResources"]["MaxvCpus"] == 16
    assert not [
        lid for lid in default_asm.templates["PhysicalAiAutoIngest"]["Resources"] if lid.startswith("DatasetImport")
    ]


# --- the framework: containers/dataset_import/ ----------------------------------------------------------------------
dc = C.split().drive_catalog()
L, RC = dc.L, dc.RC
SRC, CAM, ARCHIVE, PIN = "demo-av", "camera_front_wide_120fov", "demo.tar.gz", "DEMO_ORIGIN_SHA256"
LAKE, RESTRICTED, ARTS, GPU = "lake", "restricted", "arts", "us-west-2"
T0_NS = 1_700_000_000_000_000_000  # UTC
SOURCE = {
    "source": SRC,
    "licence": "CC-BY-SA-4.0",
    "pii": "redacted",
    "private_places": False,
    "drive_id_format": "opaque",
    "metadata_policy": "date-only",
    "allowed_regions": ["us-east-2", GPU],
}
LICENCE = {
    "licence_record": f"{SRC}-l001",
    "source": SRC,
    "licence_id": "CC-BY-SA-4.0",
    "url": "https://example.com/l",
    "expires_days": None,
    "attribution": "Demo AV dataset, CC BY-SA 4.0",
    "notice": "The entire notice.",
    "citation": "A. Author, Demo AV, 2026",
}


class S3Error(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class Buckets:
    """In-memory buckets with S3's conditional writes, versions, stored CRC32 and listings."""

    def __init__(self):
        self.objects, self.puts, self.n = {}, [], 0

    def _crc(self, data):
        return base64.b64encode(zlib.crc32(data).to_bytes(4, "big")).decode()

    def put_object(
        self, Bucket, Key, Body, IfNoneMatch=None, IfMatch=None, Tagging=None, Metadata=None, ChecksumCRC32=None, **_
    ):
        data = bytes(Body)
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise S3Error("PreconditionFailed")
        if ChecksumCRC32 is not None and ChecksumCRC32 != self._crc(data):
            raise S3Error("BadDigest")
        self.n += 1
        self.objects[(Bucket, Key)] = (data, f'"e{self.n}"', f"v{self.n}", Tagging)
        self.puts.append((Bucket, Key, Tagging))
        return {"ETag": f'"e{self.n}"', "VersionId": f"v{self.n}"}

    def upload_file(self, Filename, Bucket, Key, ExtraArgs=None):
        self.put_object(Bucket, Key, Path(Filename).read_bytes(), **(ExtraArgs or {}))

    def upload_fileobj(self, f, Bucket, Key, ExtraArgs=None):
        self.put_object(Bucket, Key, f.read(), **(ExtraArgs or {}))

    def download_file(self, Bucket, Key, Filename, ExtraArgs=None):
        Path(Filename).write_bytes(self.objects[(Bucket, Key)][0])

    def get_object(self, Bucket, Key, VersionId=None, **_):
        o = self.objects.get((Bucket, Key))
        if o is None or VersionId not in (None, o[2]):
            # the import role has no ListBucket on the restricted bucket: a key that is not there reads as 403
            raise S3Error("AccessDenied" if Bucket == RESTRICTED else "NoSuchKey")
        return {"Body": io.BytesIO(o[0]), "ETag": o[1], "VersionId": o[2]}

    def head_object(self, Bucket, Key, ChecksumMode=None, **_):
        o = self.objects.get((Bucket, Key))
        if o is None:
            raise S3Error("403" if Bucket == RESTRICTED else "404")
        return {"ETag": o[1], "ContentLength": len(o[0]), "ChecksumCRC32": self._crc(o[0])}

    def list_objects_v2(self, Bucket, Prefix="", Delimiter=None, **_):
        old = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
        keys, folders = [], set()
        for k in self.keys(Bucket, Prefix):
            rest = k[len(Prefix) :]
            if Delimiter and Delimiter in rest:
                folders.add(Prefix + rest.split(Delimiter, 1)[0] + Delimiter)
            else:
                keys.append(k)
        return {
            "Contents": [{"Key": k, "Size": len(self.objects[(Bucket, k)][0]), "LastModified": old} for k in keys],
            "CommonPrefixes": [{"Prefix": f} for f in sorted(folders)],
            "IsTruncated": False,
        }

    def json(self, bucket, key):
        return json.loads(self.objects[(bucket, key)][0])

    def keys(self, bucket, prefix=""):
        return sorted(k for b, k in self.objects if b == bucket and k.startswith(prefix))


def _jpeg(n: int) -> bytes:
    return b"\xff\xd8\xff" + bytes([n % 256])


class DemoAdapter(A.Adapter):
    """A made-up staged dataset: scenes/<id>/index.json (the start and the frame names) and scenes/<id>/<n>.jpg at
    10 Hz."""

    source, form, origin, cameras, shard_scenes = SRC, "frames", "staged", (CAM, "camera_rear"), 2
    layout = "  scenes/<id>/index.json and scenes/<id>/<n>.jpg"
    modification = "encoded from the JPEG frames to MP4 (H.264)"

    def scenes(self, listing):
        _, folders = listing.list("scenes/", delimiter=True)
        problems = [] if folders else ["no folder scenes/<id>/"]
        return [A.Scene(f.split("/")[1]) for f in folders], problems

    def fetch(self, origin, scenes, work):
        out = []
        for s in scenes:
            try:
                with origin.open(f"scenes/{s.id}/index.json") as f:
                    meta = json.loads(f.read())
            except O.Missing:
                continue
            for name in meta["frames"]:  # the paths come from the index, never from a listing
                origin.download(f"scenes/{s.id}/{name}", work / s.id / name)
            out.append(A.Fetched(s, str(work / s.id), meta["start_ns"], {"collection": "demo"}))
        return out

    def streams(self, fetched, cameras):
        d = Path(fetched.dir)
        frames = tuple(A.Frame(int(p.stem) * 100_000_000, str(p)) for p in sorted(d.glob("*.jpg")))
        return {CAM: A.Camera(frames=frames)} if CAM in cameras else {}


def _staged(n_frames=46, scene="s1") -> dict:
    """{path under the origin: bytes} of one staged scene."""
    names = [f"{n:03d}.jpg" for n in range(n_frames)]
    return {
        f"scenes/{scene}/index.json": json.dumps({"start_ns": T0_NS, "frames": names}).encode(),
        **{f"scenes/{scene}/{name}": _jpeg(n) for n, name in enumerate(names)},
    }


def _setup(tmp_path, licence=LICENCE, files=None, source=SOURCE, scene="s1", pins=None, **plan):
    """The buckets of one import of one scene. files: {path: bytes}. plan: _plan_run's options. pins: {name: value}.
    Returns (s3, env, run_id, pins path)."""
    s3, src = Buckets(), source["source"]
    lake = RC.Boto3Store(LAKE, "us-east-2", client=s3)
    for kind, rec in (("sources", source), ("licences", licence)):
        if rec is not None:
            dc.create(lake, kind, dc.canonical(rec))
    for path, data in (_staged(scene=scene) if files is None else files).items():
        s3.put_object(RESTRICTED, L.origin_key(src, path), data)
    env, run_id = _plan_run(s3, source, licence, scene, **plan)
    path = tmp_path / "pins.env"
    path.write_text("".join(f"PIN_{k}='{v}'\n" for k, v in (pins or {}).items()) + "PIN__END=1\n")
    return s3, env, run_id, path


def _plan_run(
    s3, source=SOURCE, licence=LICENCE, scene="s1", *, caption=True, ncore=False, cameras=(CAM,), revision=None
) -> tuple:
    """(the job's env, the run ID) of one more run, as pai data import leaves them."""
    lake, src = RC.Boto3Store(LAKE, "us-east-2", client=s3), source["source"]
    run_id, did = L.new_run_id(), A.drive_id(src, scene)
    RC.allocate(
        lake,
        stage=J.STAGE,
        job=J.STAGE,
        region="us-east-2",
        launcher="bin/data_import.py",
        command="data import",
        backend="batch",
        wait_min=360,
        max_skew_s=0,
        run_id=run_id,
        params={"CLIPS": f"clips/source={src}/drive_id={did}/"},
    )
    plan = J.plan_record(
        run_id,
        source=src,
        licence_record=(licence or LICENCE)["licence_record"],
        shard=0,
        shards=1,
        scenes=[{"id": scene, "drive_id": did}],
        cameras=list(cameras),
        window=4,
        caption=caption,
        ncore=ncore,
        target=J.route(J.pii_class(source)),
        region=GPU,
        revision=revision,
    )
    s3.put_object(LAKE, L.run_prefix(J.STAGE, run_id) + "plan.json", json.dumps(plan).encode())
    return {
        "IMPORT_RUN_IDS": run_id,
        "AWS_REGION": "us-east-2",
        "AWS_BATCH_JOB_ID": "job-1",
        "AWS_BATCH_JOB_ATTEMPT": "1",
        "IMPORT_TARGETS": f"{GPU}={ARTS}",
        **({"IMPORT_NCORE": "1"} if ncore else {}),
    }, run_id


def _run(s3, env, pins, adapter=None) -> int:
    def encode(paths, durations, out):
        out.write_bytes(b"mp4:" + ",".join(Path(p).name for p in paths).encode())

    adapter = adapter or DemoAdapter()
    return J.run_job(
        s3,
        LAKE,
        RESTRICTED,
        env=env,
        clients=lambda region: s3,
        adapter_of={adapter.source: adapter}.__getitem__,
        encode=encode,
        pins_path=str(pins),
    )


def _run_json(s3, run_id) -> dict:
    return s3.json(LAKE, L.run_prefix(J.STAGE, run_id) + "run.json")


def fake_check_videos(monkeypatch, entry: dict | None = None) -> list:
    """dataset_ncore.check_videos without NCore. Returns the calls. entry: the bev_video of checks.json to write."""
    import dataset_ncore

    calls = []

    def videos(meta, out, front=None):
        calls.append((Path(meta), Path(out), front))
        for rel in (entry["camera_video"], entry["lidar_video"]) if entry else ():
            (Path(out) / rel).parent.mkdir(parents=True, exist_ok=True)
            (Path(out) / rel).write_bytes(b"mp4 " + rel.encode())
        return [], entry

    monkeypatch.setattr(dataset_ncore, "check_videos", videos)
    return calls


def test_an_import_writes_the_clip_layout_with_the_licence_and_lists_each_file_that_it_read(tmp_path):
    """A staged source of pii redacted. clips.json starts the captions."""
    s3, env, run_id, pins = _setup(tmp_path)
    assert _run(s3, env, pins) == 0
    did = A.drive_id(SRC, "s1")
    clips = L.clips_prefix(SRC, did)
    assert s3.keys(LAKE, clips) == [
        clips + p
        for p in (
            f"clip=000000/{CAM}.json",
            f"clip=000000/{CAM}.mp4",
            f"clip=000001/{CAM}.json",
            f"clip=000001/{CAM}.mp4",
            "clips.json",
            f"done/{CAM}.json",
        )
    ]
    side = s3.json(LAKE, clips + f"clip=000000/{CAM}.json")
    assert side["licence"] == {
        k: LICENCE[k] for k in ("licence_record", "licence_id", "url", "attribution", "notice", "citation")
    }
    assert side["origin"] == {"collection": "demo", "scene": "s1"} and side["input"].endswith("/origin/")
    assert side["start"] == "2023-11-14" and len(side["frames"]) == 40
    assert side["modification"].endswith("cut into 4 s windows")
    last = s3.json(LAKE, clips + f"clip=000001/{CAM}.json")
    assert (last["t_start_ns"], last["t_end_ns"]) == (4_000_000_000, 4_600_000_000)
    index = s3.json(LAKE, clips + "clips.json")
    assert [c["clip_id"] for c in index["clips"]] == [f"{did}-4s-000000", f"{did}-4s-000001"]
    assert (index["window"], index["cameras"], index["runs"]) == ("4s", [CAM], {CAM: run_id})
    tags = {k: t for b, k, t in s3.puts if b == LAKE and k.startswith(clips)}
    assert {t for k, t in tags.items() if "/clip=" in k} == {"pai-pii=redacted"}
    assert tags[clips + "clips.json"] == "pai-pii=none"
    drive = s3.json(LAKE, L.drive_key(did))
    assert (drive["kind"], drive["status"], drive["scene"], drive["date"]) == ("import", "active", "s1", "2023-11-14")
    assert s3.json(LAKE, L.status_key(J.STAGE, run_id))["status"] == "succeeded"
    params = _run_json(s3, run_id)["params"]
    assert params["licence"] == side["licence"] and params["origin"] == "staged"
    staged = _staged()
    assert sorted((r["uri"], r["bytes"], r["sha256"]) for r in params["read"]) == sorted(
        (f"s3://{RESTRICTED}/{L.origin_key(SRC, k)}", len(v), hashlib.sha256(v).hexdigest()) for k, v in staged.items()
    )


UNREDACTED = {**SOURCE, "pii": "unredacted"}


def test_an_unredacted_source_goes_through_raw_with_the_records_of_an_own_upload(tmp_path, monkeypatch):
    """pii unredacted: no clip in the data lake. The drive record holds the kind and cameras that QC reads (D3)."""
    s3, env, run_id, pins = _setup(tmp_path, source=UNREDACTED)
    assert _run(s3, env, pins) == 0
    did = A.drive_id(SRC, "s1")
    raw = L.drive_prefix("raw", SRC, did)
    assert not s3.keys(LAKE, "clips/") and s3.keys(RESTRICTED, raw) == [raw + f"{CAM}.mp4", raw + "upload.json"]
    drive = s3.json(LAKE, L.drive_key(did))
    assert (drive["kind"], drive["cameras"], drive["pii"], drive["licence"]["notice"]) == (
        "video",
        [CAM],
        "unredacted",
        LICENCE["notice"],
    )
    # split cuts the windows later: the measured facts leave them unknown
    assert drive["measured"]["windows"] == "unknown" and drive["measured"]["cameras"][CAM]["frames"] == 46
    mp4 = s3.objects[(RESTRICTED, raw + f"{CAM}.mp4")][0]
    assert mp4.startswith(b"mp4:000.jpg,") and mp4.count(b".jpg") == 46  # the whole stream as one video
    up = s3.json(RESTRICTED, raw + "upload.json")
    assert (up["kind"], up["files"]) == (
        "video",
        [{"path": f"{CAM}.mp4", "bytes": len(mp4), "sha256": hashlib.sha256(mp4).hexdigest()}],
    )
    assert up["units"] == [{"path": f"{CAM}.mp4", "t_start_ns": 0, "t_end_ns": 4_600_000_000}]
    assert s3.json(RESTRICTED, L.private_drive_key(did))["recording_id"] == "s1"
    puts = [k for b, k, _ in s3.puts if b == RESTRICTED and not k.startswith("raw/source=demo-av/origin/")]
    assert puts == [L.private_drive_key(did), raw + f"{CAM}.mp4", raw + "upload.json"]
    assert _run_json(s3, run_id)["params"]["target"] == "raw"
    env2, _ = _plan_run(s3, UNREDACTED)
    assert _run(s3, env2, pins) == 0
    assert [k for b, k, _ in s3.puts if b == RESTRICTED and k.startswith("raw/source=demo-av/drive_id")] == puts[1:]
    # QC's hand-off (a video drive starts at its time base), then split: its sidecars carry the drive's licence
    sp = C.split()
    s3.put_object(
        RESTRICTED,
        L.qc_key(True, SRC, did, f"{CAM}.mp4"),
        json.dumps(
            {
                "verdict": "PASS",
                "s3_source": f"s3://{RESTRICTED}/{raw}{CAM}.mp4",
                "camera": CAM,
                "drive_id": did,
                "source": SRC,
                "t0_ns": 0,
                "expected_cameras": drive["cameras"],
            }
        ).encode(),
    )
    monkeypatch.setattr(sp, "ffmpeg_bin", lambda: "ffmpeg")
    monkeypatch.setattr(sp, "probe_duration", lambda ff, src: 4.6)
    monkeypatch.setattr(
        sp,
        "cut",
        lambda ff, src, spans, out: [
            (out.mkdir(parents=True, exist_ok=True), (out / f"{k:06d}.mp4").write_bytes(b"clip")) for k, *_ in spans
        ],
    )
    for k, v in (
        ("PAI_EVENT_TIME", "2026-10-30T10:00:00Z"),
        ("PAI_EVENT_ID", "e-1"),
        ("AWS_BATCH_JOB_ID", "job-2"),
        ("AWS_BATCH_JOB_ATTEMPT", "1"),
        ("AWS_REGION", "us-east-2"),
    ):
        monkeypatch.setenv(k, v)
    assert (
        sp.main(["--restricted", RESTRICTED, "--lake", LAKE, "--key", L.qc_key(True, SRC, did, f"{CAM}.mp4")], s3=s3)
        == 0
    )
    side = s3.json(LAKE, L.clips_prefix(SRC, did) + f"clip=000000/{CAM}.json")
    assert side["licence"] == drive["licence"]


def test_a_private_places_source_takes_the_raw_route_with_its_videos_unredacted(tmp_path, monkeypatch, capsys):
    """The class is unredacted, as for a drive of the operator (s3_put.clip_class, D3)."""
    private = {**SOURCE, "private_places": True}
    s3, env, run_id, pins = _setup(tmp_path, source=private)
    assert _run(s3, env, pins) == 0 and not s3.keys(LAKE, "clips/")
    raw = L.drive_prefix("raw", SRC, A.drive_id(SRC, "s1"))
    assert [t for b, k, t in s3.puts if b == RESTRICTED and k == raw + f"{CAM}.mp4"] == ["pai-pii=unredacted"]
    (tmp_path / "plan").mkdir()
    launcher, store, env = _import_env(tmp_path / "plan", monkeypatch, source=private)
    assert IM.main(env, lambda service, region: launcher, store) == 0
    out = capsys.readouterr().out
    assert f"target: s3://{RESTRICTED}/raw/source={SRC}/" in out and "private_places: true" in out


def test_no_caption_writes_no_clips_json(tmp_path):
    s3, env, _, pins = _setup(tmp_path, caption=False)
    assert _run(s3, env, pins) == 0
    assert s3.keys(LAKE, "clips/") and not [k for k in s3.keys(LAKE, "clips/") if k.endswith("clips.json")]


class NcoreDemo(DemoAdapter):
    """With an NCore sequence whose checks.json holds the verdict."""

    ncore = True
    profile = {"cameras": [{"id": CAM, "lens": "pinhole"}], "camera_coverage": "front"}

    def __init__(self, verdict="PASS"):
        self.verdict = verdict

    def to_ncore(self, fetched, out_dir, meta):
        assert meta["camera_source"] == "origin" and meta["licence"]["licence_record"] == LICENCE["licence_record"]
        (out_dir / "sequence").mkdir()
        (out_dir / "sequence" / "meta.json").write_text("{}")
        (out_dir / "checks").mkdir()
        (out_dir / "checks" / "checks.json").write_text(json.dumps({"verdict": self.verdict}))
        return {"verdict": self.verdict, "reasons": []}


@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
def test_the_import_records_each_drives_measured_facts_and_its_checks_for_a_read_to_sum(tmp_path, verdict):
    """The streams give the facts before any write. A FAIL keeps its pointer to checks.json (D10)."""
    s3, env, run_id, pins = _setup(tmp_path, ncore=True)
    assert _run(s3, env, pins, NcoreDemo(verdict)) == (0 if verdict == "PASS" else 1)
    did = A.drive_id(SRC, "s1")
    facts = s3.json(LAKE, L.drive_key(did))["measured"]
    assert (facts["windows"], facts["duration_s"], facts["distance_m"], facts["map"]) == (
        2,
        4.6,
        "unknown",
        {"native_files": 0, "xodr": False},
    )
    assert facts["cameras"] == {CAM: {"frames": 46, "duration_s": 4.6, "windows": 2, "fps": 10.0}}
    profile = _run_json(s3, run_id)["params"]["profile"]
    assert profile["declared"]["cameras"][0]["lens"] == "pinhole" and profile["declared"]["radar"] == "unknown"
    assert profile["derives"] == {"camera_clips": True, "ncore_v4": True}
    checks_key = L.ncore_checks_key(SRC, did, run_id)
    body = s3.objects[(ARTS, checks_key)][0]
    assert profile["drives"][did]["checks"] == {
        "ncore": {"verdict": verdict, "uri": f"s3://{ARTS}/{checks_key}", "sha256": hashlib.sha256(body).hexdigest()}
    }
    total = profile["total"]
    assert (total["drives"], total["windows"], total["nurec_ready"]) == (1, 2, 1 if verdict == "PASS" else 0)


# bytes that a text read or a re-encode would change
NATIVE, NATIVE_NAME = b"\x00\xffnative map\r\n\x1a kept as it is", "lanelet2_map.osm"


class MapDemo(DemoAdapter):
    """A native map and its OpenDRIVE conversion, with rig poses at 10 Hz along y = 0 at the rig height."""

    profile = {"map": {"native": True, "format": "lanelet2"}}

    def __init__(self, xodr=None, native=True, link=False, rig=True):
        self.xodr, self.native, self.link, self.rig = xodr_road() if xodr is None else xodr, native, link, rig

    def fetch(self, origin, scenes, work):
        out = super().fetch(origin, scenes, work)
        for f in out:
            origin.download(f"scenes/{f.scene.id}/{NATIVE_NAME}", Path(f.dir) / "map" / NATIVE_NAME)
        return out

    def maps(self, fetched, out_dir):
        path = Path(fetched.dir) / "map" / NATIVE_NAME
        if self.link:
            (out_dir / "link.osm").symlink_to(path)
            path = out_dir / "link.osm"
        (out_dir / "map.xodr").write_text(self.xodr)
        rig = {
            "T_rig_world_timestamps_us": [i * 100_000 for i in range(61)],
            "T_rig_worlds": [[[1, 0, 0, float(x)], [0, 1, 0, 0], [0, 0, 1, RIG_Z], [0, 0, 0, 1]] for x in range(61)],
        }
        return A.SceneMap(
            native=((NATIVE_NAME, str(path)),) if self.native else (),
            xodr=str(out_dir / "map.xodr"),
            rig=rig if self.rig else {},
        )


def _map_setup(tmp_path):
    return _setup(tmp_path, files={**_staged(), f"scenes/s1/{NATIVE_NAME}": NATIVE})


@pytest.mark.parametrize("offset,verdict", [(1.75, "PASS"), (30.0, "FAIL")])
def test_an_import_keeps_the_native_map_byte_for_byte_and_checks_its_opendrive_map(tmp_path, offset, verdict):
    """A map in another frame is kept with its FAIL, and the scene is imported (D11)."""
    s3, env, run_id, pins = _map_setup(tmp_path)
    xodr = xodr_road(offset=offset).encode()
    assert _run(s3, env, pins, MapDemo(xodr.decode())) == 0
    did = A.drive_id(SRC, "s1")
    base = L.drive_prefix("maps", SRC, did, run_id)
    assert s3.keys(ARTS) == [base + "map.xodr", base + "map_check.json", base + f"native/{NATIVE_NAME}"]
    assert s3.objects[(ARTS, base + f"native/{NATIVE_NAME}")][0] == NATIVE
    assert s3.objects[(ARTS, base + "map.xodr")][0] == xodr
    assert [k for b, k, _ in s3.puts if b == ARTS][-1] == base + "map_check.json"
    assert {t for b, _, t in s3.puts if b == ARTS} == {"pai-pii=unredacted"}
    body = s3.objects[(ARTS, base + "map_check.json")][0]
    record = json.loads(body)
    assert (record["verdict"], record["poses"], record["start_us"], record["map_sha256"]) == (
        verdict,
        61,
        0,
        hashlib.sha256(xodr).hexdigest(),
    )
    assert [f["rule"] for f in record["fails"]] == ([] if verdict == "PASS" else ["OFF_MAP_THRESHOLD_M"])
    assert s3.json(LAKE, L.drive_key(did))["measured"]["map"] == {"native_files": 1, "xodr": True}
    run = _run_json(s3, run_id)
    profile = run["params"]["profile"]
    assert profile["drives"][did]["checks"] == {
        "map": {
            "verdict": verdict,
            "uri": f"s3://{ARTS}/{base}map_check.json",
            "sha256": hashlib.sha256(body).hexdigest(),
        }
    }
    assert profile["total"]["checks"] == {"map": {verdict: 1}}
    assert {(o["name"], o["uri"], o.get("sha256")) for o in run["outputs"] if o["name"].startswith("map-")} == {
        ("map-native", f"s3://{ARTS}/{base}native/{NATIVE_NAME}", hashlib.sha256(NATIVE).hexdigest()),
        ("map-xodr", f"s3://{ARTS}/{base}map.xodr", hashlib.sha256(xodr).hexdigest()),
        ("map-check", f"s3://{ARTS}/{base}map_check.json", hashlib.sha256(body).hexdigest()),
    }
    assert f"s3://{RESTRICTED}/{L.origin_key(SRC, f'scenes/s1/{NATIVE_NAME}')}" in [
        r["uri"] for r in run["params"]["read"]
    ]
    assert re.fullmatch(L.MAP_XODR_KEY, base + "map.xodr")  # the form of a SCENE_MAP under maps/


@pytest.mark.parametrize(
    "case,needle",
    [
        ("no maps()", "a map is never discarded"),
        ("no native file", "gives no native file"),
        ("a link", "not a regular file"),
        ("no rig poses", "needs the rig poses"),
    ],
)
def test_no_adapter_drops_a_map_and_a_scene_with_a_bad_one_writes_nothing(tmp_path, monkeypatch, case, needle):
    """An adapter whose profile states a native map loads only with maps() (D11)."""
    if case == "no maps()":
        (tmp_path / "adapter_nomaps.py").write_text(
            "import dataset_adapters as A\n\n\nclass D(A.Adapter):\n    source, cameras, layout = 'demo-m', ('cam',), "
            "'x'\n    profile = {'map': {'native': True}}\n\n\nADAPTER = D()\n"
        )
        monkeypatch.setattr(A, "HERE", str(tmp_path))
        monkeypatch.setitem(A.ADAPTERS, "demo-m", "adapter_nomaps.py")
        with pytest.raises(A.NoAdapter, match=needle):
            A.get("demo-m")
        adapter = type("NoMaps", (DemoAdapter,), {"profile": MapDemo.profile})()  # the job's own rule, past get()
    else:
        adapter = MapDemo(native=case != "no native file", link=case == "a link", rig=case != "no rig poses")
    s3, env, run_id, pins = _map_setup(tmp_path)
    assert _run(s3, env, pins, adapter) == 1
    assert not s3.keys(LAKE, "catalog/drives/") and not s3.keys(LAKE, "clips/") and not s3.keys(ARTS)
    assert needle in _run_json(s3, run_id)["params"]["failed"]["s1"]


@pytest.mark.parametrize("case", ["no licence", "not staged"])
def test_an_import_writes_nothing_without_its_licence_record_or_its_staged_scene(tmp_path, case):
    s3, env, run_id, pins = _setup(
        tmp_path,
        licence=None if case == "no licence" else LICENCE,
        files={"scenes/s2/index.json": b"{}"} if case == "not staged" else None,
    )
    assert _run(s3, env, pins) == 1
    assert not s3.keys(LAKE, "clips/") and not s3.keys(LAKE, "catalog/drives/")
    params = _run_json(s3, run_id)["params"]
    why = params["reasons"][0] if case == "no licence" else params["failed"]["s1"]
    assert {"no licence": "no valid licence record", "not staged": "the origin does not hold the scene"}[case] in why


class FetchedDemo(DemoAdapter):
    """One tar.gz of the demo scenes at a pinned upstream, in memory. Its sha256 is the pin DEMO_ORIGIN_SHA256."""

    origin, layout, upstream, origin_pins = "fetched", "", "s3://demo-upstream/", {"archive": PIN}

    def __init__(self, blob: bytes):
        self.blob = blob

    def fetch(self, origin, scenes, work):
        with (
            origin.verify(self.upstream + ARCHIVE, io.BytesIO(self.blob), origin.pins["archive"]) as f,
            tarfile.open(fileobj=f, mode="r|gz") as tar,
        ):
            O.extract(tar, work, lambda name: name.endswith(".jpg") or name.endswith("index.json"))
        return [
            A.Fetched(s, str(work / "scenes" / s.id), T0_NS, {}) for s in scenes if (work / "scenes" / s.id).is_dir()
        ]


def _tar_gz(files: dict) -> bytes:
    buf = io.BytesIO()
    # mtime 0: the same members give the same bytes
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.mark.parametrize("case", ["pinned", "other bytes", "no pin", "bad member"])
def test_a_fetched_origin_is_read_only_as_its_pinned_bytes(tmp_path, case):
    """The pin is the sidecars' origin revision."""
    blob = _tar_gz({**_staged(), **({"../escape.txt": b"x"} if case == "bad member" else {})})
    pin = {
        "pinned": hashlib.sha256(blob).hexdigest(),
        "other bytes": "0" * 64,
        "no pin": None,
        "bad member": hashlib.sha256(blob).hexdigest(),
    }[case]
    s3, env, run_id, pins = _setup(tmp_path, files={}, pins={PIN: pin} if pin else {})
    assert _run(s3, env, pins, FetchedDemo(blob)) == (0 if case == "pinned" else 1)
    params = _run_json(s3, run_id)["params"]
    if case == "pinned":
        side = s3.json(LAKE, L.clips_prefix(SRC, A.drive_id(SRC, "s1")) + f"clip=000000/{CAM}.json")
        assert side["origin"]["revision"] == {"archive": pin} and params["revision"] == {"archive": pin}
        assert [r["uri"] for r in params["read"]] == [FetchedDemo.upstream + ARCHIVE] and params["origin"] == "fetched"
        return
    assert not s3.keys(LAKE, "clips/") and not s3.keys(LAKE, "catalog/drives/")
    assert {
        "other bytes": "not the pinned ones",
        "no pin": f"no value of the pin {PIN}",
        "bad member": "an absolute name or '..'",
    }[case] in params["reasons"][0]


def test_an_unexpected_s3_error_names_its_call(tmp_path):
    """The operation_name of a ClientError names the missing grant."""

    class AccessDenied(Exception):  # botocore's modeled 403 of S3 has this name
        operation_name = "PutObject"

    class Denied(FetchedDemo):
        def fetch(self, origin, scenes, work):
            raise AccessDenied("denied")

    blob = _tar_gz(_staged())
    s3, env, run_id, pins = _setup(tmp_path, files={}, pins={PIN: hashlib.sha256(blob).hexdigest()})
    assert _run(s3, env, pins, Denied(blob)) == 1
    assert _run_json(s3, run_id)["params"]["reasons"] == ["error:AccessDenied (PutObject)"]


def test_a_scene_whose_streams_fail_gets_no_drive_record(tmp_path):
    """The adapter's streams come before the drive record."""

    class NoCamera(DemoAdapter):
        def streams(self, fetched, cameras):
            return {}

    s3, env, run_id, pins = _setup(tmp_path)
    assert _run(s3, env, pins, NoCamera()) == 1
    assert not s3.keys(LAKE, "catalog/drives/") and not s3.keys(LAKE, "clips/")
    assert "no camera" in _run_json(s3, run_id)["params"]["failed"]["s1"]


def test_an_adapter_subclasses_the_interface_that_loads_it(tmp_path, monkeypatch):
    """The launchers load dataset_adapters.py by path under another name."""
    (tmp_path / "adapter_demo.py").write_text(
        "import dataset_adapters as A\n\n\nclass Demo(A.Adapter):\n    source, cameras, layout = 'demo-x', ('cam',), 'x'"
        "\n\n\nADAPTER = Demo()\n"
    )
    for da in (A, load_module("pai_dataset_adapters", ROOT / "containers/dataset_import/dataset_adapters.py")):
        monkeypatch.setattr(da, "HERE", str(tmp_path))
        monkeypatch.setitem(da.ADAPTERS, "demo-x", "adapter_demo.py")
        assert isinstance(da.get("demo-x"), da.Adapter)
        da._LOADED.pop("demo-x")
    assert sys.modules["dataset_adapters"] is A


def test_the_origin_revision_of_every_adapter_s_shard_fits_the_plan_check(tmp_path, monkeypatch):
    """With a release index, one pin per scene. get() refuses an adapter whose shards would not fit."""
    for src in A.ADAPTERS:
        a = A.get(src)
        assert len(a.origin_pins) + (a.shard_scenes if a.index else 0) <= A.REVISION_MAX, src
    plan = J.plan_record(
        L.new_run_id(),
        source=SRC,
        licence_record=f"{SRC}-l001",
        shard=0,
        shards=1,
        scenes=[{"id": "s1", "drive_id": A.drive_id(SRC, "s1")}],
        cameras=[CAM],
        window=4,
        caption=True,
        ncore=False,
        target="datalake",
        region=GPU,
        revision={f"s{i}": "a" * 64 for i in range(A.REVISION_MAX + 1)},
    )
    assert J.plan_errors(plan, plan["run_id"]) == ["revision: {role: pin value} of the fetched origin"]
    (tmp_path / "adapter_demo.py").write_text(
        "import dataset_adapters as A\n\n\nclass Demo(A.Adapter):\n"
        "    source, cameras, origin, upstream = 'demo-x', ('cam',), 'fetched', 's3://demo/'\n"
        f"    origin_pins, index, shard_scenes = {{'index': 'DEMO_X_INDEX_SHA256'}}, 'demo-x.json', {A.REVISION_MAX}\n"
        "\n\nADAPTER = Demo()\n"
    )
    monkeypatch.setattr(A, "HERE", str(tmp_path))
    monkeypatch.setitem(A.ADAPTERS, "demo-x", "adapter_demo.py")
    with pytest.raises(A.NoAdapter, match=f"more than the {A.REVISION_MAX} that the plan takes"):
        A.get("demo-x")


def test_the_drive_id_rule_and_a_plan_cannot_name_other_keys():
    assert A.drive_id("zod", "000045") == "zod-000045"
    long_id = "Scene/" + "x" * 80
    assert A.drive_id("zod", long_id) == "zod-" + hashlib.sha256(long_id.encode()).hexdigest()[:12]
    plan = J.plan_record(
        L.new_run_id(),
        source="zod",
        licence_record="zod-l001",
        shard=0,
        shards=1,
        scenes=[{"id": "000045", "drive_id": "own-drive"}],
        cameras=[CAM],
        window=4,
        caption=True,
        ncore=False,
        target="datalake",
        region=GPU,
    )
    assert J.plan_errors(plan, plan["run_id"]) == [
        "scenes[0]: expected {id, drive_id} with the drive ID of the D2 rule"
    ]


def test_a_staged_origin_refuses_a_name_that_the_bucket_makes_readable():
    for bad in ("x/upload.json", "rig.yaml", "../x", "a\\b"):
        with pytest.raises(ValueError):
            L.origin_key("zod", bad)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg on this computer (the job has the pinned wheel's)")
def test_frames_of_one_image_type_encode_to_an_mp4(tmp_path):
    """JPEG frames are ZOD's, PNG frames Boreas'."""
    from PIL import Image

    paths = {}
    for fmt in ("JPEG", "PNG"):
        paths[fmt] = []
        for n in range(3):
            p = tmp_path / f"{fmt}{n}.{fmt.lower()}"
            Image.new("RGB", (64, 36), (n * 40, 0, 0)).save(p, format=fmt)
            paths[fmt].append(str(p))
        C.encode_frames("ffmpeg", paths[fmt], [0.1] * 3, tmp_path / f"{fmt}.mp4")
        assert (tmp_path / f"{fmt}.mp4").read_bytes()[4:8] == b"ftyp", fmt
    (tmp_path / "f9.jpg").write_bytes(b"not a jpeg")
    with pytest.raises(ValueError, match="not a JPEG or a PNG"):
        C.encode_frames("ffmpeg", [str(tmp_path / "f9.jpg")], [0.1], tmp_path / "x.mp4")
    with pytest.raises(ValueError, match="frame 3 is not a png"):
        C.encode_frames("ffmpeg", paths["PNG"] + paths["JPEG"][:1], [0.1] * 4, tmp_path / "mixed.mp4")


# --- the CLI's launchers: bin/data_stage.py (pai data stage) and bin/data_import.py (pai data import) ----------------
class Launcher(Buckets):
    """With the launchers' calls: the clock and Batch."""

    def __init__(self):
        super().__init__()
        self.submits, self.fail_submit = [], False

    def list_object_versions(self, Bucket, Prefix="", **_):
        return {
            "Versions": [
                {"Key": k, "VersionId": self.objects[(Bucket, k)][2], "IsLatest": True}
                for k in self.keys(Bucket, Prefix)
            ]
        }

    def head_bucket(self, Bucket):
        return {"ResponseMetadata": {"HTTPHeaders": {"date": email.utils.formatdate(time.time(), usegmt=True)}}}

    def submit_job(self, **kw):
        if self.fail_submit:
            raise S3Error("ClientException")
        self.submits.append(kw)
        return {"jobId": "job-1"}


def _folder(root: Path, files: dict) -> Path:
    for path, data in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
    return root


def test_the_staging_checks_the_layout_and_uploads_each_file_once(tmp_path, monkeypatch, capsys):
    """A file there with the same size is skipped. A copy that is not the layout, or that holds a link, is refused
    with nothing written."""
    s3 = Launcher()
    folder = _folder(tmp_path / "download", _staged())
    ST.DA.register(DemoAdapter())
    monkeypatch.setattr(ST, "contract", lambda component, key, region: RESTRICTED)
    env = {"SOURCE": SRC, "DIR": str(folder), "REGION": "us-east-2", "DRY_RUN": "1"}
    assert ST.main(env, s3) == 0 and not s3.puts and "1 scenes in 47 files" in capsys.readouterr().out
    assert ST.main({**env, "DRY_RUN": ""}, s3) == 0
    assert s3.keys(RESTRICTED) == sorted(L.origin_key(SRC, k) for k in _staged())
    puts = len(s3.puts)
    assert ST.main({**env, "DRY_RUN": ""}, s3) == 0 and len(s3.puts) == puts  # all there with the same size
    other = _folder(tmp_path / "other", {"README.txt": b"x"})
    assert ST.main({**env, "DIR": str(other)}, s3) == 2 and "no folder scenes/<id>/" in capsys.readouterr().err
    (folder / "scenes" / "link").symlink_to(folder / "scenes" / "s1")
    assert ST.main(env, s3) == 2 and "a symbolic link" in capsys.readouterr().err


def _import_env(tmp_path, monkeypatch, licence=LICENCE, files=None, source=SOURCE):
    """SETTINGS_ENV, else bin/data_import.py reads the checkout's pai.toml."""
    s3, _, _, _ = _setup(tmp_path, licence=licence, files=files, source=source)
    launcher = Launcher()
    launcher.objects = s3.objects
    IM.DA.register(DemoAdapter())
    values = {
        ("datalake", "bucket"): LAKE,
        ("datalake", "restricted-bucket"): RESTRICTED,
        ("artifacts", "bucket"): ARTS,
        ("ingest", "dataset-import-job-queue"): "queue",
        ("ingest", "dataset-import-job-definition"): "jobdef",
        ("ingest", "caption-state-machine-arn"): "arn",
    }
    monkeypatch.setattr(IM, "contract", lambda c, k, r, verb="get": values.get((c, k), ""))
    store = IM.DC.Store(LAKE, "us-east-2", client=launcher)
    return launcher, store, {**SETTINGS_ENV, "SOURCE": SRC, "REGION": GPU, "SRC_REGION": "us-east-2", "DRY_RUN": "1"}


def test_the_import_plan_names_the_licence_warns_on_an_ended_term_and_refuses_what_breaks_the_import(
    tmp_path, monkeypatch, capsys
):
    s3, store, env = _import_env(tmp_path, monkeypatch)
    run = lambda **e: IM.main({**env, **e}, lambda service, region: s3, store)
    assert run() == 0 and not s3.submits
    out = capsys.readouterr().out
    assert f"licence {SRC}-l001: CC-BY-SA-4.0 (https://example.com/l)" in out and "term: demo-av-l001: no term" in out
    assert f"attribution: {LICENCE['attribution']}" in out and "notice: The entire notice." in out
    assert f"origin: staged s3://{RESTRICTED}/raw/source={SRC}/origin/" in out
    assert f"target: s3://{LAKE}/clips/source={SRC}/" in out and "captions: clips.json starts 1 executions" in out
    for refused, why in (
        ({"WINDOW": "8"}, "--no-caption"),
        ({"SCENES": "s9"}, "not in the staged origin"),
        ({"SOURCE": "other-av"}, "no dataset adapter"),
    ):
        assert run(**refused) == 2 and why in capsys.readouterr().err
    # an ended term: the plan warns and goes on
    lake = RC.Boto3Store(LAKE, "us-east-2", client=s3)
    dc.create(
        lake,
        "licences",
        dc.canonical({**LICENCE, "licence_record": f"{SRC}-l002", "supersedes": f"{SRC}-l001", "expires_days": 2}),
    )
    s3.put_object(LAKE, L.drive_key(A.drive_id(SRC, "s0")), b"{}")
    assert run() == 0 and "warning: demo-av-l002: its term of 2 days from the first import" in capsys.readouterr().out
    # an earlier import's clips.json stays, and starts no caption job
    s3.put_object(LAKE, L.clips_index_key(SRC, A.drive_id(SRC, "s1")), b"{}")
    assert run() == 0
    out = capsys.readouterr().out
    assert "captions: clips.json starts 0 executions" in out and "1 drive(s) already have their clips.json" in out
    s3, store, env = _import_env(tmp_path, monkeypatch, files={"README.txt": b"x"})
    assert IM.main(env, lambda service, region: s3, store) == 2
    err = capsys.readouterr().err
    assert "  - no folder scenes/<id>/" in err and DemoAdapter.layout in err and "is not the layout of demo-av" in err


def test_the_plan_of_an_unredacted_source_names_the_raw_route_and_its_anonymisation(tmp_path, monkeypatch, capsys):
    s3, store, env = _import_env(tmp_path, monkeypatch, source=UNREDACTED)
    assert IM.main(env, lambda service, region: s3, store) == 0
    out = capsys.readouterr().out
    assert f"target: s3://{RESTRICTED}/raw/source={SRC}/drive_id=<drive>/<camera>.mp4 with the records of" in out
    assert "then QC, no anonymisation ([stages.anonymise] enabled = false" in out
    assert "captions: split's clips.json starts 1" in out
    assert IM.main({**env, "NO_CAPTION": "1"}, lambda service, region: s3, store) == 2
    assert "no --window or --no-caption" in capsys.readouterr().err


class OriginFramesNcore(DemoAdapter):
    """A converter that reads the origin's files only."""

    ncore = True

    def to_ncore(self, fetched, out_dir, meta):
        raise AssertionError("refused before the conversion")


def test_ncore_with_anonymise_is_refused_for_an_adapter_that_converts_only_the_origin_s_frames(
    tmp_path, monkeypatch, capsys
):
    """On the raw/ route with -c anonymise=true the NCore sequence takes the blurred video."""
    s3, store, env = _import_env(tmp_path, monkeypatch, source=UNREDACTED)
    monkeypatch.setitem(IM.DA._LOADED, SRC, OriginFramesNcore())
    monkeypatch.setattr(IM, "anonymisation", lambda *_a: (True, "EgoBlur on each camera"))
    assert IM.main({**env, "NCORE": "1"}, lambda service, region: s3, store) == 2
    assert "converts only the origin's frames" in capsys.readouterr().err
    s3, env, run_id, pins = _setup(tmp_path, source=UNREDACTED, ncore=True)
    assert _run(s3, {**env, "IMPORT_CAMERA_SOURCE": "anonymised"}, pins, OriginFramesNcore()) == 1
    assert "ncore_blurred" in _run_json(s3, run_id)["params"]["reasons"][0]
    assert not s3.keys(RESTRICTED, f"raw/source={SRC}/drive_id") and not s3.keys(LAKE, "catalog/drives/")


def test_the_import_start_allocates_one_run_per_shard_and_submits_one_array_job(tmp_path, monkeypatch, capsys):
    s3, store, env = _import_env(tmp_path, monkeypatch)
    assert IM.main({**env, "DRY_RUN": ""}, lambda service, region: s3, store) == 0
    sub = s3.submits[0]
    ids = next(e["value"] for e in sub["containerOverrides"]["environment"] if e["name"] == "IMPORT_RUN_IDS").split(",")
    assert (sub["jobQueue"], sub["jobDefinition"], len(ids)) == ("queue", "jobdef", 1) and "arrayProperties" not in sub
    plan = s3.json(LAKE, L.run_prefix(J.STAGE, ids[0]) + "plan.json")
    assert J.plan_errors(plan, ids[0]) == [] and plan["scenes"] == [{"id": "s1", "drive_id": A.drive_id(SRC, "s1")}]
    assert s3.json(LAKE, L.status_key(J.STAGE, ids[0]))["status"] == "allocated"
    assert f"RUN_ID={ids[0]}" in capsys.readouterr().out
    s3.fail_submit = True  # a failed submit cancels the runs that it allocated
    assert IM.main({**env, "DRY_RUN": ""}, lambda service, region: s3, store) == 1
    statuses = [s3.json(LAKE, k)["status"] for k in s3.keys(LAKE, f"catalog/status/stage={J.STAGE}/")]
    assert statuses.count("cancelled") == 1


def test_a_refused_later_shard_registers_no_run(tmp_path, monkeypatch, capsys):
    """The start checks the plan.json of every shard before it registers the first run."""
    files = {**_staged(scene="s1"), **_staged(scene="s2"), **_staged(scene="s3")}  # 2 shards of shard_scenes 2
    s3, store, env = _import_env(tmp_path, monkeypatch, files=files)
    before = set(s3.objects)
    real = IM.DJ.plan_errors
    monkeypatch.setattr(IM.DJ, "plan_errors", lambda doc, rid: ["refused"] if doc["shard"] == 1 else real(doc, rid))
    assert IM.main({**env, "DRY_RUN": ""}, lambda service, region: s3, store) == 2
    assert set(s3.objects) == before and not s3.submits and "refused" in capsys.readouterr().err


# --- the ZOD Sequences adapter (adapter_zod.py) on a made-up staged copy -------------------------------------------
ZOD_T0_NS = int(datetime.datetime(2022, 2, 14, 13, 23, 32, tzinfo=datetime.timezone.utc).timestamp()) * 10**9


def _zod_time(t_ns: int) -> str:
    """As a ZOD file name writes it: microseconds, Z."""
    d = datetime.datetime.fromtimestamp(t_ns // 10**9, datetime.timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%S") + f".{t_ns % 10**9 // 1000:06d}Z"


def _zod_mini(bad_frame=None, drop_frame=None) -> dict:
    """ZOD Sequences mini as zod download extracts it: sequence 000001 has 47 front_blur JPEGs at 10 Hz from 50 ms
    before its start_time. The infos list frames newest first, in another ISO form.
    bad_frame: that entry's infos time is 1 s off. drop_frame: that entry's JPEG is not there."""
    from PIL import Image

    members, frames = {}, []
    for n in range(-1, 46):
        t = ZOD_T0_NS + 50_000_000 + n * 100_000_000
        path = f"sequences/000001/camera_front_blur/000001_test_{_zod_time(t)}.jpg"
        buf = io.BytesIO()
        Image.new("RGB", (64, 36), (n * 5 % 256, 0, 0)).save(buf, format="JPEG")
        members[path] = buf.getvalue()
        frames.append({"filepath": path, "time": _zod_time(t).replace("Z", "+00:00"), "height": 36, "width": 64})
    frames.reverse()
    if bad_frame is not None:
        frames[bad_frame]["time"] = _zod_time(Z.file_time_ns(frames[bad_frame]["filepath"]) + 10**9)
    if drop_frame is not None:
        del members[frames[drop_frame]["filepath"]]
    lidar = f"sequences/000001/lidar_velodyne/000001_test_{_zod_time(ZOD_T0_NS)}.npy"
    members[lidar] = b"\x93NUMPY"
    members["sequences/000001/metadata.json"] = b'{"sequence_id": "000001"}'
    members["sequences/000002/metadata.json"] = b'{"sequence_id": "000002"}'
    info = {
        "id": "000001",
        "start_time": _zod_time(ZOD_T0_NS).replace("Z", "+00:00"),
        "end_time": _zod_time(ZOD_T0_NS + 5 * 10**9),
        "keyframe_time": _zod_time(ZOD_T0_NS + 2 * 10**9),
        "calibration_path": "sequences/000001/calibration.json",
        "metadata_path": "sequences/000001/metadata.json",
        "ego_motion_path": "sequences/000001/ego_motion.json",
        "oxts_path": "sequences/000001/oxts.hdf5",
        "vehicle_data_path": None,
        "annotations": {},
        "camera_frames": {"front_blur": frames},
        "lidar_frames": {"velodyne": [{"filepath": lidar, "time": _zod_time(ZOD_T0_NS), "is_compensated": False}]},
        "radar_frames": None,
    }
    other = {**info, "id": "000002", "camera_frames": {}}
    members[Z.TRAINVAL["mini"]] = json.dumps({"train": [info], "val": [other]}).encode()
    return members


def _zod_records() -> tuple:
    doc = yaml.safe_load((ROOT / "containers/dataset_import/zod.records.example.yaml").read_text())
    return doc["sources"][0], doc["licences"][0]


def _zod_setup(tmp_path, files):
    source, licence = _zod_records()
    return _setup(tmp_path, licence=licence, files=files, source=source, scene="000001")


def test_zod_lists_its_sequences_and_imports_the_blurred_front_camera_with_the_notice(tmp_path):
    """Each frame is at its file name's time after start_time, and the frame before start_time is dropped. A sidecar
    carries Zenseact's notice but no file name."""
    files = _zod_mini()
    zod = A.get("zod")
    assert zod.scenes(O.Listing.local(_folder(tmp_path / "copy", files))) == (
        [A.Scene("000001"), A.Scene("000002")],
        [],
    )
    s3, env, run_id, pins = _zod_setup(tmp_path, files)
    assert _run(s3, env, pins, zod) == 0
    clips = L.clips_prefix("zod", "zod-000001")
    side = s3.json(LAKE, clips + f"clip=000000/{CAM}.json")
    assert side["frames"][:2] == [50_000_000, 150_000_000] and len(side["frames"]) == 40
    last = s3.json(LAKE, clips + f"clip=000001/{CAM}.json")
    assert (last["frames"][-1], last["t_start_ns"], last["t_end_ns"]) == (4_550_000_000, 4_050_000_000, 4_650_000_000)
    first = s3.objects[(LAKE, clips + f"clip=000000/{CAM}.mp4")][0]
    assert first.startswith(f"mp4:000001_test_{_zod_time(ZOD_T0_NS + 50_000_000)}.jpg,".encode())
    _, licence = _zod_records()
    assert (side["licence"]["attribution"], side["licence"]["notice"]) == (licence["attribution"], licence["notice"])
    assert {k: side["origin"][k] for k in ("scene", "version", "split", "stream")} == {
        "scene": "000001",
        "version": "mini",
        "split": "train",
        "stream": "front_blur",
    }
    assert side["start"] == "2022-02-14" and "000001_test_" not in json.dumps(side)
    assert s3.json(LAKE, L.drive_key("zod-000001"))["scene"] == "000001"
    read = {r["uri"].rsplit("/origin/", 1)[1] for r in _run_json(s3, run_id)["params"]["read"]}
    assert read == {Z.TRAINVAL["mini"]} | {k for k in files if "camera_front_blur" in k}  # no lidar, no metadata


@pytest.mark.parametrize("case", ["infos time", "missing frame", "no infos"])
def test_zod_writes_nothing_of_a_scene_whose_frames_are_not_its_infos(tmp_path, case):
    files = _zod_mini(bad_frame=3 if case == "infos time" else None, drop_frame=3 if case == "missing frame" else None)
    if case == "no infos":
        del files[Z.TRAINVAL["mini"]]
    s3, env, run_id, pins = _zod_setup(tmp_path, files)
    assert _run(s3, env, pins, A.get("zod")) == 1
    assert not s3.keys(LAKE, "clips/") and not s3.keys(LAKE, "catalog/drives/")
    params = _run_json(s3, run_id)["params"]
    why = params["reasons"][0] if case == "no infos" else params["failed"].get("000001", "")
    assert {
        "infos time": "frame 3 of front_blur: its infos time",
        "missing frame": "frame 3 of front_blur: not in the staged origin",
        "no infos": "has no trainval-sequences-full.json or",
    }[case] in why


def test_zod_staging_names_what_its_layout_lacks(tmp_path, monkeypatch, capsys):
    """The launcher loads the interface by path."""
    monkeypatch.setattr(ST, "contract", lambda component, key, region: RESTRICTED)
    files = _zod_mini()
    infos = files.pop(Z.TRAINVAL["mini"])
    env = {"SOURCE": "zod", "DIR": str(_folder(tmp_path / "copy", files)), "REGION": "us-east-2", "DRY_RUN": "1"}
    assert ST.main(env, Launcher()) == 2
    err = capsys.readouterr().err
    assert f"no {Z.TRAINVAL['full']} or {Z.TRAINVAL['mini']} at the top" in err and "camera_front_blur" in err
    (tmp_path / "copy" / Z.TRAINVAL["mini"]).write_bytes(infos)
    assert ST.main(env, Launcher()) == 0 and "2 scenes in" in capsys.readouterr().out


def test_every_adapter_imports_only_the_standard_library_at_module_level():
    """The launchers load each registered adapter with python3 -I, without the job's pip set."""
    for name in A.ADAPTERS.values():
        tree = ast.parse((ROOT / "containers/dataset_import" / name).read_text())
        top = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
        top |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
        assert top <= set(sys.stdlib_module_names) | {"__future__", "dataset_adapters"}, (name, top)


def test_the_check_videos_of_a_converted_sequence_open_it_as_the_read_back_does(tmp_path, monkeypatch):
    """For the NVIDIA converters' sequences and the PhysicalAI-AV copy. A sequence that does not open is a warning,
    never a FAIL."""
    import types

    import dataset_ncore as D

    class Loader:
        camera_ids, lidar_ids = ["camera_back", "camera_front"], ["lidar_top"]
        sequence_timestamp_interval_us = range(1_000, 9_000)

        def __init__(self, reader):
            self.reader = reader

    def reader(paths):
        if paths[0].name == "broken.json":
            raise OSError("no store")
        return paths

    v4 = types.ModuleType("ncore.data.v4")
    v4.SequenceComponentGroupsReader, v4.SequenceLoaderV4 = reader, Loader
    for name in ("ncore", "ncore.data"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "ncore.data.v4", v4)
    got = []
    monkeypatch.setattr(D.NC, "bev_video", lambda *a: got.append(a) or ([], {"frames": 1}))
    assert D.check_videos(tmp_path / "sequence" / "s.json", tmp_path, "camera_front") == ([], {"frames": 1})
    ((loader, out, cams, lids, start, front),) = got
    assert loader.reader == [tmp_path / "sequence" / "s.json"] and out == tmp_path / "checks"
    assert (cams, lids, start, front) == (["camera_back", "camera_front"], ["lidar_top"], 1_000, "camera_front")
    assert D.check_videos(tmp_path / "broken.json", tmp_path) == (["bev_video:OSError"], None) and len(got) == 1

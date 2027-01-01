"""The CLI's data commands: upload (T4), the unredacted-data flags, find, pii-report and the erase's plan digest and
proof. Offline: a fake runner or tests/aws_fakes.py."""

import hashlib
import json
import sys

import pytest
from click.testing import CliRunner

from aws_fakes import FakeAws, FakeS3
from pipeline_cli import cli
from pipeline_cli.core import aws, repo
from pipeline_cli.lib import ingest, jobs, store

REGIONS = ["--region", "us-east-2", "--src-region", "us-east-1"]
LAUNCHER = [sys.executable, "-I", "bin/data_upload.py"]


def _upload(*args):
    return CliRunner().invoke(cli.root, ["data", "upload", *args, *REGIONS])


def test_data_upload_routes_a_video_and_a_recording_to_the_launcher(tmp_path, cli_calls):
    """Every launcher key is set, so a value exported in the shell never reaches it."""
    video, one = tmp_path / "Front Cam.MOV", tmp_path / "Lab Drive.MCAP"
    video.write_bytes(b"")
    one.write_bytes(b"")
    rec = tmp_path / "drive"
    rec.mkdir()
    (rec / "run.mcap").write_bytes(b"")

    assert _upload(str(video), "--source", "own", "--camera", "front").exit_code == 0
    assert _upload(str(rec), "--source", "own", "--vehicle", "van01", "--yes").exit_code == 0
    rig = tmp_path / "rig.yaml"
    rig.write_text("schema_version: 1\n")
    assert _upload(str(rec), "--rig", str(rig)).exit_code == 0
    assert _upload(str(one), "--source", "own", "--vehicle", "van01").exit_code == 0
    empty = dict.fromkeys(ingest.UPLOAD_KEYS, "")
    assert cli_calls == [
        {
            "argv": LAUNCHER,
            "options": {**empty, "FILE": str(video), "SOURCE": "own", "CAMERA": "front", "DRY_RUN": "1"},
            "region": "us-east-1",
        },
        {
            "argv": LAUNCHER,
            "options": {**empty, "DIR": str(rec), "SOURCE": "own", "VEHICLE": "van01"},
            "region": "us-east-1",
        },
        {
            "argv": LAUNCHER,
            "options": {**empty, "DIR": str(rec), "RIG": str(rig), "DRY_RUN": "1"},
            "region": "us-east-1",
        },
        {
            "argv": LAUNCHER,
            "options": {**empty, "DIR": str(one), "SOURCE": "own", "VEHICLE": "van01", "DRY_RUN": "1"},
            "region": "us-east-1",
        },
    ]


def test_data_upload_refuses_what_does_not_fit_before_any_call(tmp_path, cli_calls):
    rec = tmp_path / "drive"
    rec.mkdir()
    (rec / "run.mcap").write_bytes(b"")
    video = tmp_path / "front.mp4"
    video.write_bytes(b"")
    hf = tmp_path / "datasets--nvidia--PhysicalAI-Autonomous-Vehicles" / "clip.mp4"
    hf.parent.mkdir()
    hf.write_bytes(b"")
    (tmp_path / "notes.txt").write_bytes(b"")

    for args, why in (
        ((str(rec), "--source", "own"), "vehicle or mount"),
        ((str(video), "--source", "own"), "the video's camera ID"),
        ((str(video), "--source", "own", "--camera", "front", "--mount", "kit-m001"), "a video drive has no rig"),
        ((str(video), "--source", "own", "--camera", "front", "--drive", "Bad_Drive"), "breaks its rule"),
        ((str(hf), "--source", "own", "--camera", "front"), ingest.pai_av_route()),
        ((str(tmp_path / "notes.txt"), "--source", "own", "--camera", "front"), "must be a video"),
    ):
        r = _upload(*args, "--yes")
        assert r.exit_code == 1 and why in r.output, (args, r.output)
    assert cli_calls == []


def test_ncore_export_needs_allow_unredacted_and_sync_ncore_names_it(cli_calls):
    """An NCore run holds unredacted frames and places."""
    r = CliRunner().invoke(cli.root, ["data", "ncore-export", "--drive", "d1", *REGIONS])
    assert r.exit_code == 2 and "--allow-unredacted" in r.output and cli_calls == []
    r = CliRunner().invoke(cli.root, ["data", "sync-ncore", "ncore/01m8000000000000000000nc01", *REGIONS])
    assert r.exit_code == 2 and "data ncore-export --drive DRIVE --run 01m8000000000000000000nc01" in r.output
    assert cli_calls == []


@pytest.mark.parametrize("private,flag,starts", [(False, False, True), (True, False, False), (True, True, True)])
def test_sync_clips_needs_allow_unredacted_only_for_a_private_places_source(
    monkeypatch, cli_calls, private, flag, starts
):
    """An ordinary drive copies with a note; a source with private_places: true needs the flag."""
    monkeypatch.setattr(store.Store, "bucket", lambda _reader, where: f"{where}-bucket")
    monkeypatch.setattr(jobs.Jobs, "drive_record", lambda _reader, name: {"drive_id": name, "source": "own"})
    monkeypatch.setattr(jobs.Jobs, "source_private_places", lambda _reader, source: private)
    r = CliRunner().invoke(
        cli.root, ["data", "sync-clips", "--drive", "drive001", *REGIONS, *(["--allow-unredacted"] * flag)]
    )
    assert (r.exit_code == 0) is starts and bool(cli_calls) is starts, r.output
    if not starts:
        assert r.exit_code == 2 and "--allow-unredacted" in r.output
    elif not private:
        assert "unredacted unless the anonymise stage ran: [stages.anonymise] enabled" in r.output


class Versioned(FakeS3):
    """FakeS3 with versions: extra holds older (key, version) pairs; a delete marker has the version "marker"."""

    def __init__(self, objects, extra=()):
        super().__init__(objects)
        self.extra = extra

    def list_object_versions(self, Bucket, Prefix, MaxKeys=1000, KeyMarker=None, VersionIdMarker=None):
        return {
            "Versions": [
                {"Key": k, "VersionId": "v1", "IsLatest": True, "Size": len(v)}
                for k, v in sorted(self.objects.items())
                if k.startswith(Prefix)
            ]
            + [
                {"Key": k, "VersionId": v, "IsLatest": False, "Size": 5}
                for k, v in self.extra
                if k.startswith(Prefix) and v != "marker"
            ],
            "DeleteMarkers": [
                {"Key": k, "VersionId": v, "IsLatest": True}
                for k, v in self.extra
                if k.startswith(Prefix) and v == "marker"
            ],
            "IsTruncated": False,
        }


def test_data_find_lists_the_drive_its_runs_and_every_version(monkeypatch):
    # another drive's run and keys stay out. Reads only
    layout, rc = repo.layout(), repo.run_catalog()
    first, child, other = (layout.new_run_id(1_790_000_000_000 + n) for n in range(3))

    def status(stage, run_id, forged=None, **over):
        """The register and status records of a run. forged: fields that a runtime role wrote into the status only."""
        reg = {
            **rc.register_record(
                run_id,
                stage=stage,
                job=stage,
                region="us-east-2",
                launcher="bin/run-gpu.sh",
                command=f"launch {stage}",
                backend="ec2",
                wait_min=60,
            ),
            **over,
        }
        return [
            (layout.register_key(run_id), json.dumps(reg).encode()),
            (layout.status_key(stage, run_id), json.dumps({**rc.status_new(reg), **(forged or {})}).encode()),
        ]

    drive = "lab03"
    base = f"source=own/drive_id={drive}/"
    restricted = {
        f"raw/{base}a.mcap": b"m",
        f"extracted/{base}run_id={first}/rig.json": b"{}",
        f"private/drives/{drive}.json": b"{}",
        "raw/source=own/drive_id=other/x.mcap": b"x",
        layout.run_prefix("extract", first, "restricted") + "run.json": b"{}",
    }
    lake = {
        f"catalog/drives/{drive}.json": json.dumps({"drive_id": drive, "source": "own", "status": "active"}).encode(),
        f"anonymised/{base}a.mp4": b"blur",
        # other's status record names the drive, but its write-once register record does not: it stays out
        **dict(
            [
                *status("extract", first, drive_ids=[drive]),
                *status("nurec", child, parents=[f"extract/{first}"]),
                *status("nurec", other, forged={"drive_ids": [drive]}, drive_ids=["other"]),
            ]
        ),
    }
    gpu = {
        f"clips/{base}window=4s/clip=000001/cam.mp4": b"c",
        layout.run_prefix("nurec", child, "artifacts") + "log": b"l",
        layout.run_prefix("nurec", other, "artifacts") + "log": b"l",
    }
    fake = FakeAws(gpu=gpu, lake=lake, restricted=restricted)
    fake.s3 = {
        "gpu": Versioned(gpu),
        "lake": Versioned(lake, [(f"anonymised/{base}a.mp4", "v0"), (f"anonymised/{base}b.mp4", "marker")]),
        "restricted": Versioned(restricted),
    }
    monkeypatch.setattr(aws, "session", lambda env: fake)

    def find():
        r = CliRunner().invoke(cli.root, ["data", "find", drive, "--json", "--region", "us-east-2"])
        assert r.exit_code == 0, r.output
        return json.loads(r.output)

    got = find()
    assert [(r["stage"], r["run_id"], r["via"]) for r in got["runs"]] == [
        ("extract", first, "drive"),
        ("nurec", child, f"parent extract/{first}"),
    ]
    assert got["totals"]["noncurrent"] == 1 and got["totals"]["markers"] == 1
    assert got["totals"]["objects"] == 12  # 4 restricted, 6 data lake (2 status, 2 register records), 2 artifacts
    assert got["source"] == "own" and any("MLflow" in m for m in got["manual"])
    # the erase plan sends the operator here for its manual steps, also those of this computer
    assert any("build/transfer-compare/" in m for m in got["manual"]) and any("pai/ui" in m for m in got["manual"])
    assert other not in json.dumps(got) and "drive_id=other" not in json.dumps(got)
    assert find()["digest"] == got["digest"]
    fake.s3["lake"].extra.append((f"anonymised/{base}a.mp4", "v9"))
    assert find()["digest"] != got["digest"]  # a new version moves the digest that a later erase must match
    assert not [c for c in fake.calls if not c[1].startswith(("get_", "list_", "head_"))]
    text = CliRunner().invoke(cli.root, ["data", "find", drive, "--region", "us-east-2"]).output
    assert f"find digest: {find()['digest']}" in text and "manual steps" in text


def test_data_find_lists_a_synced_sample_set_of_the_drive_and_the_bench_run_that_read_it(monkeypatch):
    # the copy names its drive and NCore run in manifest.json (source); another drive's set stays out. Reads only
    layout, rc = repo.layout(), repo.run_catalog()
    ncore, bench = (layout.new_run_id(1_790_000_000_000 + n) for n in range(2))
    drive, sha, other_sha = "lab03", "a" * 64, "b" * 64
    mine, theirs = (f"datasets/alpamayo2edge/samples/own01/{h}/" for h in (sha, other_sha))

    def records(stage, run_id, **params):
        reg = rc.register_record(
            run_id,
            stage=stage,
            job=stage,
            region="us-east-2",
            launcher="bin/x",
            command="x",
            backend="batch",
            wait_min=60,
            params=params,
        )
        return [
            (layout.register_key(run_id), json.dumps(reg).encode()),
            (layout.status_key(stage, run_id), json.dumps(rc.status_new(reg)).encode()),
        ]

    lake = {
        f"catalog/drives/{drive}.json": json.dumps({"drive_id": drive, "source": "own", "status": "active"}).encode(),
        **dict(
            [
                *records("ncore-export", ncore, DRIVE=drive),
                *records("alpamayo2edge", bench, ALPAMAYO_SAMPLES=f"s3://gpu-bucket/{mine}"),
            ]
        ),
    }
    gpu = {
        mine + "manifest.json": json.dumps(
            {"schema": 1, "samples": [], "source": {"drive": drive, "ncore_run": ncore}}
        ).encode(),
        mine + "t004000/sample.json": b"{}",
        theirs + "manifest.json": json.dumps(
            {
                "schema": 1,
                "samples": [],
                "source": {"drive": "lab04", "ncore_run": layout.new_run_id(1_790_000_000_009)},
            }
        ).encode(),
    }
    # A copy without its manifest.json (an interrupted sync) is found by its staged set: the copy's key is the sha256
    # of the staged manifest. A staged set with no copy adds no folder
    staged = {n: layout.ncore_samples_prefix("own", drive, ncore, n) + "manifest.json" for n in ("own02", "own03")}
    gpu |= {staged["own02"]: b'{"half": 1}', staged["own03"]: b'{"none": 1}'}
    half = f"datasets/alpamayo2edge/samples/own02/{hashlib.sha256(gpu[staged['own02']]).hexdigest()}/"
    gpu[half + "t004000/sample.json"] = b"{}"
    fake = FakeAws(gpu=gpu, lake=lake)
    fake.s3 = {"gpu": Versioned(gpu), "lake": Versioned(lake), "restricted": Versioned({})}
    monkeypatch.setattr(aws, "session", lambda env: fake)
    r = CliRunner().invoke(cli.root, ["data", "find", drive, "--json", "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    got = json.loads(r.output)
    assert {(s["prefix"], s["objects"]) for s in got["stores"] if s["prefix"].startswith("datasets/")} == {
        (mine, 2),
        (half, 1),
    }
    assert [(x["stage"], x["run_id"], x["via"]) for x in got["runs"]] == [
        ("alpamayo2edge", bench, f"sample set own01/{sha}"),
        ("ncore-export", ncore, "drive"),
    ]


def test_data_find_lists_the_sets_staged_from_a_sequence_folder_of_a_run_of_the_drive_by_their_key(monkeypatch):
    # each set by its key, also after a stopped samples job or sync; the set of an own folder stays out. Reads only
    layout, rc = repo.layout(), repo.run_catalog()
    run, drive = layout.new_run_id(1_790_000_000_000), "lab03"
    reg = rc.register_record(
        run,
        stage="transfer",
        job="transfer",
        region="us-east-2",
        launcher="bin/x",
        command="x",
        backend="batch",
        wait_min=60,
        params={"DRIVE": drive},
    )
    lake = {
        f"catalog/drives/{drive}.json": json.dumps({"drive_id": drive, "source": "own", "status": "active"}).encode(),
        layout.register_key(run): json.dumps(reg).encode(),
        layout.status_key("transfer", run): json.dumps(rc.status_new(reg)).encode(),
    }
    folder = f"datasets/ncore/{drive}_t0_d20/{run}/"
    stopped, synced, own = (
        layout.sequence_samples_prefix(f, n)
        for f, n in ((folder, "own01"), (folder, "own02"), ("datasets/own/b/", "x"))
    )
    manifest = json.dumps({"schema": 1, "samples": [], "source": {"sequence": folder, "sha256": "a" * 64}}).encode()
    copy = f"datasets/alpamayo2edge/samples/own02/{hashlib.sha256(manifest).hexdigest()}/"
    gpu = {
        stopped + "t004000/sample.json": b"{}",
        synced + "manifest.json": manifest,
        synced + "t004000/sample.json": b"{}",
        copy + "t004000/sample.json": b"{}",
        own + "t004000/sample.json": b"{}",
    }
    fake = FakeAws(gpu=gpu, lake=lake)
    fake.s3 = {"gpu": Versioned(gpu), "lake": Versioned(lake), "restricted": Versioned({})}
    monkeypatch.setattr(aws, "session", lambda env: fake)
    r = CliRunner().invoke(cli.root, ["data", "find", drive, "--json", "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    listed = {s["prefix"] for s in json.loads(r.output)["stores"]}
    assert {stopped, synced, copy} <= listed and own not in listed


def test_data_pii_report_lists_untagged_invalid_and_mismatched_objects(monkeypatch):
    # Reads only (list and GetObjectTagging)
    layout, rc = repo.layout(), repo.run_catalog()
    run_id = layout.new_run_id(1_790_000_000_000)
    reg = rc.register_record(
        run_id,
        stage="nurec",
        job="nurec",
        region="us-east-2",
        launcher="bin/run-gpu.sh",
        command="launch nurec",
        backend="ec2",
        wait_min=60,
    )
    folder = layout.run_prefix("nurec", run_id, "artifacts")
    clip = "clips/source=own/drive_id=lab03/window=4s/clip=000001/cam.mp4"
    tags = {
        folder + "good": "unredacted",
        folder + "wrong": "none",
        folder + "odd": "secret",
        folder + "bare": None,
        clip: None,
    }

    class Tagged(FakeS3):
        def get_object_tagging(self, Bucket, Key):
            return {"TagSet": [] if tags[Key] is None else [{"Key": layout.PII_TAG, "Value": tags[Key]}]}

    gpu = {k: b"x" for k in tags}
    lake = {layout.register_key(run_id): json.dumps(reg).encode()}
    fake = FakeAws(gpu=gpu, lake=lake)
    fake.s3["gpu"] = Tagged(gpu)
    monkeypatch.setattr(aws, "session", lambda env: fake)
    r = CliRunner().invoke(cli.root, ["data", "pii-report", "--json", "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    got = json.loads(r.output)
    assert {(f["key"].rsplit("/", 1)[-1], f["state"]) for f in got["findings"]} == {
        ("wrong", "mismatch"),
        ("odd", "invalid"),
        ("bare", "untagged"),
        ("cam.mp4", "untagged"),
    }
    assert got["runs"] == {run_id: "unredacted"} and any("sample" in n for n in got["notes"])
    assert not [c for c in fake.calls if not c[1].startswith(("get_", "list_", "head_"))]
    assert CliRunner().invoke(cli.root, ["data", "pii-report", "--limit", "0"]).exit_code == 2


def test_data_erase_needs_the_plan_digest_to_start(cli_calls):
    # the plan runs the launcher's reads
    assert CliRunner().invoke(cli.root, ["data", "erase", "lab03", *REGIONS]).exit_code == 0
    assert [c["options"] for c in cli_calls] == [{"DRIVE": "lab03", "DRY_RUN": "1"}]
    cli_calls.clear()
    r = CliRunner().invoke(cli.root, ["data", "erase", "lab03", "--yes", *REGIONS])
    assert r.exit_code == 2 and "--plan-digest" in r.output and cli_calls == []


def test_data_erase_verify_proves_an_erased_drive_and_fails_on_a_leftover_version(monkeypatch):
    # an older version under the drive's prefix (found by the tombstone's source) is not proven
    layout = repo.layout()
    drive, run_id = "lab03", layout.new_run_id(1_790_000_000_000)
    tomb = {
        "erasure_id": f"drive-{drive}",
        "status": "done",
        "source": "own",
        "run_ids": [run_id],
        "started_at": "2026-11-14T01:00:00Z",
        "finished_at": "2026-11-14T01:30:00Z",
        "counts": {"runs": 1, "stopped": 0, "uploads": 2, "versions": {"lake": 7}, "late": {}},
        "leftovers": [{"store": "the S3 Metadata journal", "expires": "2027-02-12"}],
    }
    lake = {
        layout.drive_tombstone_key(drive): json.dumps(tomb).encode(),
        layout.drive_key(drive): json.dumps(
            {"drive_id": drive, "status": "erased", "erasure_id": tomb["erasure_id"]}
        ).encode(),
    }
    fake = FakeAws(gpu={}, lake=lake, restricted={}, params={"/pai-auto/base/gpu-regions": "us-east-2,us-west-2"})
    fake.s3 = {
        "gpu": Versioned({}, []),
        "lake": Versioned(lake),
        "restricted": Versioned({}),
        "us-west-2": Versioned({}, []),
    }  # the artifacts bucket of the other GPU region
    monkeypatch.setattr(aws, "session", lambda env: fake)

    def verify(*args):
        return CliRunner().invoke(cli.root, ["data", "erase-verify", drive, *args, "--region", "us-east-2"])

    r = verify("--json")
    assert r.exit_code == 0, r.output
    got = json.loads(r.output)
    assert got["ok"] and got["tombstone"]["counts"]["uploads"] == 2 and got["leftover_stores"][0]["expires"]
    # the proof names what it checked: the artifacts bucket of every GPU region of the SSM contract
    assert got["checked"] == {
        "region": "us-east-2",
        "src_region": "us-east-2",
        "buckets": {"gpu": "gpu-bucket", "lake": "lake-bucket", "restricted": "restricted-bucket"},
        "gpu_regions": {"us-west-2": "gpu-bucket"},
    }
    text = verify().output
    assert "erased, nothing is left" in text and "S3 Metadata journal" in text
    fake.s3["gpu"].extra.append((f"clips/source=own/drive_id={drive}/window=4s/clip=000001/cam.mp4", "v9"))
    r = verify()
    assert (
        r.exit_code == 1 and "NOT PROVEN" in r.output and "[FAIL] objects and versions: 0 objects, 1 older" in r.output
    )
    assert not [c for c in fake.calls if not c[1].startswith(("get_", "list_", "head_"))]
    fake.s3["gpu"].extra.clear()
    # a run folder left in the other GPU region's artifacts bucket, and an open upload under the drive's prefix
    fake.s3["us-west-2"].objects[layout.run_prefix("nurec", run_id, "artifacts") + "run.json"] = b"{}"
    r = verify()
    assert r.exit_code == 1 and "left: us-west-2 runs/stage=nurec/" in r.output
    fake.s3["us-west-2"].objects.clear()
    fake.s3["gpu"].uploads.append((f"clips/source=own/drive_id={drive}/window=4s/big.mp4", "u1"))
    r = verify()
    assert r.exit_code == 1 and "[FAIL] open uploads: 1 open multipart uploads" in r.output
    fake.s3["gpu"].uploads.clear()
    fake.s3["gpu"].objects["state/reuse/stage=nurec/name=a/" + "a" * 64 + ".json"] = json.dumps(
        {"run_id": run_id}
    ).encode()
    r = verify()
    assert r.exit_code == 1 and "[FAIL] index keys: 1 reuse or model keys" in r.output
    fake.s3["gpu"].objects.clear()
    # a data sync-ncore copy of an erased run is a leftover too
    fake.s3["gpu"].objects[f"datasets/ncore/seqa/{run_id}/seqa.json"] = b"{}"
    r = verify()
    assert r.exit_code == 1 and f"left: gpu datasets/ncore/seqa/{run_id}/: 1 objects" in r.output
    fake.s3["gpu"].objects.clear()
    lake[layout.status_key("nurec", run_id)] = b"{not json"
    r = verify()
    assert r.exit_code != 0 and "status record" in r.output and "NOT PROVEN" not in r.output

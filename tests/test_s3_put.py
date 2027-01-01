"""scripts/s3_put.py: the lake writers' write path puts the PII tag, the run, the storage class and a checksum on
every object."""

import re

import pytest
from helpers import ROOT, load_module

S3P = load_module("s3_put", ROOT / "scripts/s3_put.py")


class FakeS3:
    def __init__(self):
        self.calls = []

    def put_object(self, **kw):
        self.calls.append(("put_object", kw))

    def upload_file(self, filename, bucket, key, ExtraArgs=None):
        self.calls.append(("upload_file", {"Filename": filename, "Bucket": bucket, "Key": key, **(ExtraArgs or {})}))


@pytest.mark.parametrize("how", ["body", "path"])
def test_every_write_has_the_tag_the_run_the_storage_class_and_a_checksum(how, tmp_path):
    s3, f = FakeS3(), tmp_path / "v.mp4"
    f.write_bytes(b"x")
    S3P.put(
        s3,
        "b",
        "clips/k.mp4",
        **({"body": b"x"} if how == "body" else {"path": f}),
        pii="redacted",
        run="01jcx8q2m5v6w7y8z9a0b1c2d3",
        content_type="video/mp4",
    )
    op, kw = s3.calls[0]
    assert op == ("put_object" if how == "body" else "upload_file")
    assert (kw["Tagging"], kw["Metadata"], kw["StorageClass"], kw["ChecksumAlgorithm"], kw["ContentType"]) == (
        "pai-pii=redacted",
        {"pai-run": "01jcx8q2m5v6w7y8z9a0b1c2d3"},
        "INTELLIGENT_TIERING",
        "CRC32",
        "video/mp4",
    )


def test_a_bad_class_or_no_run_is_refused_and_a_given_checksum_stays():
    s3 = FakeS3()
    for pii, run in (("public", "r1"), (None, "r1"), ("none", ""), ("none", None), ("none", "a b")):
        with pytest.raises(ValueError):
            S3P.put(s3, "b", "k", body=b"x", pii=pii, run=run)
    assert s3.calls == []
    S3P.put(s3, "b", "k", body=b"x", pii="none", run="r1", ChecksumCRC32="AAAA==")
    assert "ChecksumAlgorithm" not in s3.calls[0][1] and s3.calls[0][1]["ChecksumCRC32"] == "AAAA=="


def test_a_clip_is_unredacted_unless_anonymised_without_private_places():
    assert [S3P.clip_class(a, p) for a, p in ((False, False), (False, True), (True, True), (True, False))] == [
        "unredacted",
        "unredacted",
        "unredacted",
        "redacted",
    ]


def test_the_cp_command_of_a_shell_caller_refuses_a_bad_run(tmp_path):
    f, s3 = tmp_path / "f", FakeS3()
    f.write_bytes(b"x")
    assert S3P.main(["cp", str(f), "s3://b/k", "--pii", "none", "--run", "bad run"], s3=s3) == 2
    assert S3P.main(["cp", str(f), "s3://b/k", "--pii", "none", "--run", "r1"], s3=s3) == 0
    assert s3.calls[0][1]["Key"] == "k" and s3.calls[0][1]["Tagging"] == "pai-pii=none"


# direct S3 writers and why their objects need no class (none is under layout.PII_PREFIXES)
RAW_WRITERS = {
    "containers/recording/recording.py": "restricted bucket: the extraction",
    "containers/recording/ncore_convert.py": "restricted bucket: the NCore run",
    "containers/quality_check/qc.py": "restricted bucket: the QC manifest",
    "containers/lineage/build_lineage.py": "lineage/ export, no payload",
    "bin/data_upload.py": "restricted bucket: the upload",
    "bin/data_stage.py": "restricted bucket: a source's staged origin",
    "stacks/sfn_runner/handler.py": "state/ slots and HyperPod requests, no payload",
}


def test_the_python_writers_of_lake_objects_go_through_the_wrapper():
    """Every other writer goes through s3_put, as bin/data_import.py does for its plan.json under runs/ (a PII
    prefix)."""
    call = re.compile(r"\.(put_object|upload_file|upload_fileobj|copy_object)\(")
    found = {
        str(p.relative_to(ROOT))
        for d in ("containers", "scripts", "bin", "stacks", "pipeline_cli")
        for p in (ROOT / d).rglob("*.py")
        if call.search(p.read_text(encoding="utf-8"))
    } - {"scripts/s3_put.py"}
    assert found == set(RAW_WRITERS), sorted(found ^ set(RAW_WRITERS))
    assert "s3_put" in (ROOT / "bin/data_import.py").read_text(encoding="utf-8"), (
        "bin/data_import.py: plan.json goes through s3_put"
    )


# AWS CLI S3 writes in a subprocess, and how their objects get their class
TAGGED = "its puts carry --tagging"
CLI_S3_CALLERS = {
    "bin/upload_samples.py": TAGGED,  # datasets/ of the artifacts bucket
    "bin/labels_import.py": TAGGED,  # datasets/labels/; its aws s3 cp bucket to bucket keeps the source's tags
    "bin/usdz-graft-map.py": TAGGED,  # a file in a NuRec run's folder after the end of the run tagged it
    "scripts/resume.py": "its run's folder (the end of the run tags it) and state/reuse/ (not a PII prefix)",
    "scripts/alpasim_batch.py": "its own run folder: the status stays tagged false until pai runs repair tags it",
    "pipeline_cli/lib/ingest.py": "aws s3 sync from bucket to bucket: the copies keep the source's tags",
    "scripts/track.py": "reads only",
    "scripts/alpasim_library.py": "reads only",
    "scripts/alpamayo2edge/samples.py": "reads only",
    "scripts/rollout_judge/core.py": "reads only",
    "bin/transfer_compare.py": "reads only",
    "scripts/nurec_serve/scenes.py": "reads only",  # the run.json files of the render service's scene check
    "scripts/alpasim_env/prepare.py": "reads only",  # the run.json files of the scene check
    "bin/lib/ncore_lidars.py": "reads only",  # the sequence JSON of the plan's LiDAR check
}


def test_the_python_callers_of_the_aws_cli_s3_writes_name_how_their_objects_get_a_class():
    """A file that tags its own puts passes --tagging."""
    q = r"""["']"""
    call = re.compile(
        rf"{q}(?:s3{q},\s*{q}(?:cp|sync|mv)|s3api{q},\s*{q}(?:put-object|copy-object|"
        rf"create-multipart-upload)){q}"
    )
    found = {
        str(p.relative_to(ROOT))
        for d in ("containers", "scripts", "bin", "stacks", "pipeline_cli")
        for p in (ROOT / d).rglob("*.py")
        if call.search(p.read_text(encoding="utf-8"))
    }
    assert found == set(CLI_S3_CALLERS), sorted(found ^ set(CLI_S3_CALLERS))
    for rel, how in CLI_S3_CALLERS.items():
        assert how != TAGGED or "--tagging" in (ROOT / rel).read_text(encoding="utf-8"), f"{rel}: no --tagging"

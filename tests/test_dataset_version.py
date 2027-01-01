"""open_version of scripts/dataset_version.py opens only a complete, unrevoked version whose version.json is its own and
whose manifest has the recorded sha256. It never reads an ETag."""

import hashlib
import json

import pytest

from helpers import ROOT, load_module

DV = load_module("dataset_version_under_test", ROOT / "scripts/dataset_version.py")
PREFIX = "datasets/verifier-labels/dataset=flywheel/version=v001/"


class BodyStore:
    """get answers (body,) without the ETag, so a reader that takes the ETag fails."""

    def __init__(self, objects):
        self.objects = dict(objects)

    def get(self, key, limit=None):
        body = self.objects.get(key)
        return None if body is None else (body,)

    def head(self, key):
        raise AssertionError("the reader made a head call")


def _version():
    """A version as a writer leaves it."""
    manifest = b'{"row": 1}\n{"row": 2}\n'
    sha = hashlib.sha256(manifest).hexdigest()
    doc = {
        "v": 1,
        "kind": "verifier-labels",
        "dataset": "flywheel",
        "version": "v001",
        "manifest": "manifest.jsonl",
        "manifest_sha256": sha,
    }
    return {
        PREFIX + "version.json": json.dumps(doc).encode(),
        PREFIX + "manifest.jsonl": manifest,
        PREFIX + "COMPLETE": (sha + "\n").encode(),
    }, sha


def test_a_reader_opens_only_a_complete_version_of_the_bytes_that_it_expects():
    objects, sha = _version()
    store = BodyStore(objects)
    doc, body, rows, warnings = DV.open_version(store, PREFIX, expect_sha256=sha)
    assert (doc["dataset"], rows, warnings) == ("flywheel", [{"row": 1}, {"row": 2}], [])
    assert hashlib.sha256(body).hexdigest() == sha
    assert DV.ref("verifier-labels", "flywheel", 1, sha) == f"verifier-labels/flywheel@v001#sha256:{sha}"
    m = DV.ref_re("verifier-labels").fullmatch(DV.ref("verifier-labels", "flywheel", 1, sha))
    assert m.groups() == ("flywheel", "001", sha) and DV.is_open(store, PREFIX)

    def refused(objs, match, **kw):
        with pytest.raises(DV.Refused, match=match):
            DV.open_version(BodyStore(objs), kw.pop("prefix", PREFIX), **kw)

    refused({k: v for k, v in objects.items() if not k.endswith("COMPLETE")}, "no COMPLETE")
    refused({**objects, PREFIX + "REVOKED": b"withdrawn\n"}, "revoked")
    assert not DV.is_open(BodyStore({**objects, PREFIX + "REVOKED": b""}), PREFIX)
    refused(objects, "not the one that the approval recorded", expect_sha256="0" * 64, recorded_by="the approval")
    refused({**objects, PREFIX + "manifest.jsonl": b'{"row": 3}\n'}, "sha256 of manifest.jsonl is not that of")
    # version.json names another kind, dataset or version
    for other in (
        "datasets/selector-pairs/dataset=flywheel/version=v001/",
        "datasets/verifier-labels/dataset=other/version=v001/",
        "datasets/verifier-labels/dataset=flywheel/version=v002/",
    ):
        moved = {other + k[len(PREFIX) :]: v for k, v in objects.items()}
        refused(moved, "version.json is not that of", prefix=other)

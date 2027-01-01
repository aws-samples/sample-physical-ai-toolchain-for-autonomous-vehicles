"""scripts/drive_catalog.py and `pai data catalog import|list` (pipeline_cli/lib/catalog.py) on an in-memory bucket."""

import json

import pytest
import yaml
from click.testing import CliRunner

from helpers import ROOT, load_module

dc = load_module("drive_catalog", ROOT / "scripts/drive_catalog.py")
rig_reader = dc._rig_reader()  # containers/recording/recording_rig.py, the recording job's rig reader

VIN = "2ABCD34EFGH567890"  # made up, in the form of a VIN
T0, T1, T2 = "2026-01-01T00:00:00Z", "2026-02-01T00:00:00Z", "2026-03-01T00:00:00Z"
SOURCE = {
    "source": "own",
    "licence": "an own recording",
    "pii": "unredacted",
    "private_places": False,
    "drive_id_format": "opaque",
    "metadata_policy": "date-only",
    "allowed_regions": ["us-east-2"],
}
VEHICLE = {
    "vehicle_id": "van01",
    "platform": "car",
    "vehicle_bbox": {"centroid": [1.4, 0.0, 0.75], "dim": [4.8, 1.9, 1.5]},
}
REV = {
    "rig_id": "kit",
    "rig_rev": 1,
    "poses": "odom",
    "sensors": {
        "cam": {"type": "camera", "topic": "/cam", "rate_hz": 10},
        "imu": {"type": "imu", "topic": "/imu", "rate_hz": 100},
        "odom": {"type": "odometry", "topic": "/odom", "rate_hz": 50},
    },
}
CAL = {
    "calibration_id": "kit-cal001",
    "rig_id": "kit",
    "rig_rev": 1,
    "kind": "offline",
    "valid_from": T0,
    "intrinsics": {
        "cam": {
            "model": "opencv-pinhole",
            "width": 1920,
            "height": 1080,
            "fx": 1000.0,
            "fy": 1000.0,
            "cx": 960.0,
            "cy": 540.0,
        }
    },
    "transforms": [{"parent": "kit_base", "child": "cam", "xyz": [0.1, 0.0, 0.0], "quat_xyzw": [0, 0, 0, 1]}],
}
MOUNT = {
    "mount_id": "kit-m001",
    "rig_id": "kit",
    "rig_rev": 1,
    "vehicle_id": "van01",
    "start": T0,
    "transforms": [{"parent": "base_link", "child": "kit_base", "xyz": [0.5, 0.0, 1.6], "quat_xyzw": [0, 0, 0, 1]}],
}
LICENCE = {
    "licence_record": "own-l001",
    "source": "own",
    "licence_id": "CC-BY-4.0",
    "url": "https://example.com/licence",
    "expires_days": None,
    "attribution": "Example dataset, CC BY 4.0",
}


DOC = {"sources": [SOURCE], "vehicles": [VEHICLE], "rig-revisions": [REV], "calibrations": [CAL], "mounts": [MOUNT]}


class FakeStore:
    """One bucket with S3's conditional writes (412 on If-None-Match or If-Match) and a key listing."""

    bucket = "lake-bucket"

    def __init__(self):
        self.objects, self.puts, self.n = {}, [], 0

    def get(self, key, limit=None):
        o = self.objects.get(key)
        return None if o is None else (o[0], o[1])

    def put(self, key, body, *, if_none_match=False, if_match=None, tags=None, meta=None):
        self.puts.append(key)
        cur = self.objects.get(key)
        if (if_none_match and cur) or (if_match is not None and (cur is None or cur[1] != if_match)):
            raise dc.RC.PreconditionFailed(key)
        self.n += 1
        self.objects[key] = (body, f'"e{self.n}"', tags)
        return f'"e{self.n}"'

    def keys(self, prefix, limit=1000):
        return sorted(k for k in self.objects if k.startswith(prefix))[:limit]


def imported(store, doc) -> list:
    steps, errors = dc.plan(store, doc)
    if not errors:
        dc.apply(store, steps)
    return errors


def test_a_token_like_a_vin_is_refused_in_an_id_and_warns_elsewhere_in_either_letter_case_and_inside_a_slug():
    """An ID goes into S3 keys, so a VIN there is refused (docs/organisation-rollout.md)."""
    vehicle = {**VEHICLE, "vehicle_id": f"van-{VIN.lower()}"}
    assert dc.validate("vehicles", vehicle) == [f"vehicle_id: {dc.VIN_WHY}"]
    warned = [
        ("sources", {**SOURCE, "licence": f"bought as {VIN}"}, "licence"),
        (
            "rig-revisions",
            {**REV, "sensors": {**REV["sensors"], f"cam_{VIN.lower()}": REV["sensors"]["cam"]}},
            "sensors.<key>",
        ),
    ]
    for kind, rec, path in warned:
        assert dc.validate(kind, rec) == [] and dc.vin_warnings(rec) == [f"{path}: {dc.VIN_WHY}"], kind
    lines = dc.warnings({"sources": [warned[0][1]]}) + dc.validate("vehicles", vehicle)
    assert lines[0].startswith("sources[0]: licence: ") and VIN.lower() not in " ".join(lines).lower(), (
        "a message never shows the VIN"
    )
    assert [
        dc.validate(k, r)
        for k, r in (
            ("sources", SOURCE),
            ("vehicles", VEHICLE),
            ("rig-revisions", REV),
            ("calibrations", CAL),
            ("mounts", MOUNT),
        )
    ] == [[]] * 5
    # readable drive IDs and precise times need the source's confirmation that they identify no person
    readable = {**SOURCE, "drive_id_format": "readable"}
    assert dc.validate("sources", readable) == [dc.READABLE_WHY]
    assert dc.validate("sources", {**readable, "no_person_identifiable": True}) == []


def test_a_record_is_written_once_and_equal_content_counts_as_done():
    store, rec = FakeStore(), dc.canonical(SOURCE)
    dc.create(store, "sources", rec)
    dc.create(store, "sources", rec)  # an earlier try of the same write: done
    with pytest.raises(dc.Refused):
        dc.create(store, "sources", {**rec, "pii": "redacted"})
    body, _, tags = store.objects["catalog/sources/own.json"]
    assert body.count(b"\n") == 1 and body.endswith(b"\n")  # one line: Athena reads one record per line
    assert json.loads(body) == rec and tags == {"pai-pii": "none"} and len(store.puts) == 3
    _, errors = dc.plan(store, {"sources": [{**SOURCE, "pii": "redacted"}]})
    assert errors == ["sources/own: differs from the record in the catalogue, which is written once"]


def test_a_rig_has_one_open_mount_and_a_mount_closes_once():
    store = FakeStore()
    assert imported(store, DOC) == []
    second = {**MOUNT, "mount_id": "kit-m002", "start": T1}
    _, errors = dc.plan(store, {"mounts": [second]})
    assert len(errors) == 1 and "the rig kit has an open mount (kit-m001)" in errors[0]
    steps, errors = dc.plan(store, {"mounts": [second, {**MOUNT, "end": T1}]})
    assert errors == [] and [(s.action, s.id) for s in steps] == [("close", "kit-m001"), ("create", "kit-m002")]
    dc.apply(store, steps)
    assert dc.open_mounts(store, "kit") == ["kit-m002"]
    _, errors = dc.plan(store, {"mounts": [{**MOUNT, "end": T2}]})  # closed once: another end is refused
    assert len(errors) == 1 and "differs" in errors[0]
    assert imported(store, {"mounts": [{**MOUNT, "end": T1}]}) == []  # the same close again: done


def test_the_rendered_rig_is_one_that_the_recording_job_reads():
    text = dc.render_rig_yaml(*map(dc.canonical, (REV, CAL, MOUNT, VEHICLE)))
    raw = yaml.safe_load(text)
    assert raw == json.loads(text)
    rig, errors = rig_reader.normalize(raw, 2)
    assert errors == []
    assert rig["schema_version"] == 1 and rig["sensors"]["cam"]["intrinsics"]["fx"] == 1000.0
    assert [t["child"] for t in rig["transforms"]] == ["kit_base", "cam"]
    assert rig["vehicle_bbox"]["dim"] == [4.8, 1.9, 1.5]
    # the import renders each revision, calibration and mount that it writes through the same reader
    bad = {**REV, "sensors": {**REV["sensors"], "cam": {"type": "camera", "topic": "cam", "rate_hz": 10}}}
    _, errors = dc.plan(FakeStore(), {"rig-revisions": [bad]})
    assert errors == ["rig-revisions/kit-r01: rig.yaml: bad_value:sensors.cam.topic"]
    _, errors = dc.plan(FakeStore(), {"mounts": [MOUNT]})
    assert errors == [
        "mounts/kit-m001: names the rig revision kit-r01, which is neither in the file nor in the catalogue"
    ]


def test_the_fence_lets_a_job_write_only_while_its_drive_is_active():
    store, drive = FakeStore(), "dq7m2k9x4c8"
    with pytest.raises(dc.Fenced):
        dc.fence(store, drive, now=0)  # no drive record
    key = f"catalog/drives/{drive}.json"
    store.objects[key] = (json.dumps({"drive_id": drive, "status": "active"}).encode(), '"e1"', None)
    assert dc.fence(store, drive, now=0)["status"] == "active"
    store.objects[key] = (json.dumps({"drive_id": drive, "status": "erasing"}).encode(), '"e2"', None)
    assert dc.fence(store, drive, now=30)["status"] == "active"  # kept FENCE_TTL_S
    with pytest.raises(dc.Fenced, match="erasing"):
        dc.fence(store, drive, now=61)


def test_the_import_plan_writes_nothing_and_the_start_writes_each_record_once(tmp_path, capsys):
    ci = load_module("catalog_import", ROOT / "bin/catalog_import.py")
    f = tmp_path / "catalog.yaml"
    f.write_text(yaml.safe_dump(DOC))
    store = FakeStore()
    assert ci.main({"FILE": str(f), "DRY_RUN": "1"}, store) == 0 and store.puts == []
    assert "would create: catalog/mounts/kit-m001.json" in capsys.readouterr().out
    assert ci.main({"FILE": str(f)}, store) == 0 and len(store.objects) == 5
    assert ci.main({"FILE": str(f)}, store) == 0 and len(store.objects) == 5  # again: every record is there
    assert "there (equal content): catalog/sources/own.json" in capsys.readouterr().out
    (tmp_path / "link.yaml").symlink_to(f)
    assert ci.main({"FILE": str(tmp_path / "link.yaml"), "DRY_RUN": "1"}, store) == 2


def test_catalog_list_shows_each_record_of_the_folders(monkeypatch):
    from aws_fakes import FakeAws
    from pipeline_cli import cli
    from pipeline_cli.core import aws

    lake = {
        "catalog/sources/own.json": json.dumps(dc.canonical(SOURCE)).encode(),
        "catalog/mounts/kit-m001.json": json.dumps(dc.canonical(MOUNT)).encode(),
        "catalog/mounts/notes.txt": b"not a record",
    }
    monkeypatch.setattr(aws, "session", lambda env: FakeAws(lake=lake))
    r = CliRunner().invoke(cli.root, ["data", "catalog", "list", "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    assert r.output.splitlines() == [
        "sources  own  pii=unredacted  drive_id_format=opaque  metadata_policy=date-only  private_places=False  "
        "allowed_regions=us-east-2",
        f"mounts   kit-m001  vehicle_id=van01  rig_id=kit  rig_rev=1  start={T0}",
    ]


def test_mounts_at_refuses_a_listing_that_reaches_its_cap():
    store = FakeStore()
    for i in range(dc.MOUNTS_MAX + 1):
        store.objects[f"catalog/mounts/rig{i}-m001.json"] = (b"{}", '"e"', None)
    with pytest.raises(dc.Refused, match="cannot be proven"):
        dc.mounts_at(store, "van01", 0.0)


def test_a_licence_record_is_information_chained_to_its_source():
    """A closed set of fields that only records the licence. The highest number applies (docs/design/datasets.md D1)."""
    assert dc.validate("licences", LICENCE) == []
    assert dc.validate("licences", {**LICENCE, "citation": "A. Author, 2026", "notice": "The notice."}) == []
    assert dc.validate("licences", {**LICENCE, "display": "public"}) == ["unknown field display"]
    assert "expected own-l<NNN>" in dc.validate("licences", {**LICENCE, "licence_record": "other-l001"})[0]
    store = FakeStore()
    _, errors = dc.plan(store, {"licences": [LICENCE]})
    assert errors == ["licences/own-l001: names the source own, which is neither in the file nor in the catalogue"]
    assert imported(store, {"sources": [SOURCE], "licences": [LICENCE]}) == []
    second = {**LICENCE, "licence_record": "own-l002", "expires_days": 365}
    _, errors = dc.plan(store, {"licences": [second]})
    assert errors == ["licences/own-l002: supersedes must name own-l001, the record before it"]
    assert imported(store, {"licences": [{**second, "supersedes": "own-l001"}]}) == []
    assert dc.current_licence(store, "own")["licence_record"] == "own-l002"
    _, errors = dc.plan(store, {"licences": [{**LICENCE, "licence_record": "own-l000"}]})
    assert errors == ["licences/own-l000: own-l002 is newer: a new licence record of a source has the next number"]
    assert dc.current_licence(store, "zod") is None


def test_a_licence_term_counts_from_the_first_import_and_an_ended_one_only_warns():
    """D4: the first import is the source's oldest drive record."""
    store = FakeStore()
    store.oldest = lambda prefix: {"catalog/drives/own-": 1000.0}.get(prefix)
    assert imported(store, {"sources": [SOURCE], "licences": [{**LICENCE, "expires_days": 2}]}) == []
    assert dc.licence_terms(store, now=1000.0 + 86400)[0][0] == "PASS"
    level, line = dc.licence_terms(store, now=1000.0 + 3 * 86400)[0]
    assert level == "WARN" and line.startswith("own-l001: its term of 2 days from the first import (1970-01-01)")
    assert dc.term_line({**LICENCE, "expires_days": 2}, None) == (
        "PASS",
        "own-l001: a term of 2 days from the first import (none yet)",
    )
    assert dc.licence_terms(FakeStore())[0][0] == "SKIP"


def test_each_example_records_file_imports_and_zod_carries_its_notice():
    """ZOD's licence carries Zenseact's entire notice and the citation."""
    sources, licences = {}, {}
    for path in sorted((ROOT / "containers/dataset_import").glob("*.records.example.yaml")):
        store, doc = FakeStore(), yaml.safe_load(path.read_text())
        assert imported(store, doc) == [], path.name
        for s in doc["sources"]:
            sources[s["source"]], licences[s["source"]] = s, dc.current_licence(store, s["source"])
    assert set(sources) == {
        "argoverse2",
        "boreas",
        "nuscenes",
        "physicalai-av",
        "tartan",
        "truckscenes",
        "zod",
    }
    zod = licences["zod"]
    assert zod["notice"].startswith("For this dataset, Zenseact AB has taken all reasonable measures")
    assert zod["citation"].startswith("M. Alibeigi et al.") and zod["expires_days"] is None

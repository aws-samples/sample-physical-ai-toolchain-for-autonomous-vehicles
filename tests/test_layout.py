"""stacks/layout.py, the one source of the S3 layout. Offline."""

import ast
import datetime
import json
import pathlib
import shutil
import subprocess
import sys
import time

import pytest

from helpers import ROOT, fake_aws_cli, load_module, run_python
from stacks import layout as L
from stacks.base_stack import RUNS_WRITE_PREFIXES
from stacks.sfn_runner import stages

UTC = datetime.timezone.utc
MS = 1_800_000_000_000
RID = L.new_run_id(ms=MS, rnd=12345)
PID = L.derive_run_id(MS, "pipeline")
DRIVE = "dq7m2k9x4c8"
SAMPLE = {
    "source": "own",
    "drive_id": DRIVE,
    "run_id": RID,
    "pipeline_id": PID,
    "window": "4s",
    "clip": "000003",
    "camera": "front_wide",
    "step": "0000012000",
    "kind": "train",
    "dataset": "demo",
    "version": "v001",
    "family": "egoblur",
    "model": "face",
    "rev": "a" * 40,
    "name": "demo",
    "sha256": "0" * 64,
    "sha12": "0" * 12,
    "vehicle_id": "veh1",
    "rig_id": "kit-a",
    "rig_rev": "01",
    "calibration_id": "kit-a-cal001",
    "mount_id": "kit-a-m001",
    "licence_record": "own-l001",
    "erasure_id": "drive-" + DRIVE,
    "record": "verdict.json",
    "file": "dir-01/part-0000.db3",
    "component": "simulator",
    "version_key": "0" * 64,
}
# The longest legal value of each field
LONGEST = {
    **SAMPLE,
    "source": "s" * 32,
    "drive_id": "d" * 63,
    "window": "9999s",
    "camera": "c" * 64,
    "kind": "samples",
    "dataset": "n" * 64,
    "version": "v999",
    "family": "f" * 64,
    "model": "m" * 64,
    "rev": "r" * 64,
    "name": "n" * 64,
    "vehicle_id": "v" * 63,
    "rig_id": "r" * 32,
    "calibration_id": "r" * 32 + "-cal999",
    "mount_id": "r" * 32 + "-m999",
    "licence_record": "s" * 32 + "-l999",
    "erasure_id": "drive-" + "d" * 63,
    "record": "calibration.json",
    "file": "f" * 255,
    "component": "c" * 32,
}
TAILS = {
    "data": "outputs/clip_id=dq7m2k9x4c8-4s-000003/run.json",
    "payload": "dir-01/part-0001.db3",
    "any": "workspace/AROAEXAMPLE:i-0example/notes.txt",
    "origin": "sequences/000001/camera_front_blur/000001_q_2022-02-14T13:23:32.140954Z.jpg",
}


def _values(name, bucket, values=SAMPLE, path=None):
    """The values of one template's key (dt comes from the ID)."""
    t = L.TEMPLATES[name]
    out = {f: values[f] for f in t.fields if f not in ("dt", "stage", "path")}
    if "stage" in t.fields:
        stages_ = L.STATUS_STAGES if name == "status" else L.RUN_DIRS[bucket]
        out["stage"] = max(stages_, key=len) if values is LONGEST else stages_[0]
    if "path" in t.fields:
        # A restricted run folder holds only the run's record and logs
        default = "run.json" if name == "run" and bucket == "restricted" else TAILS[t.tail]
        out["path"] = default if path is None else path
    return out


def _all(values=SAMPLE, path=None):
    return [(n, b, _values(n, b, values, path)) for n, t in L.TEMPLATES.items() for b in t.buckets]


def test_it_parses_as_python_3_8_and_uses_the_standard_library_only():
    tree = ast.parse((ROOT / "stacks/layout.py").read_text(), feature_version=(3, 8))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}, imported


@pytest.mark.parametrize("path", [None, ""])
def test_every_template_round_trips_through_parse_key(path):
    for name, bucket, values in _all(path=path):
        key = L.key_for(name, bucket, **values)
        got = L.parse_key(bucket, key)
        assert got and got["template"] == name and got["tier"] == L.TEMPLATES[name].tier, (name, key, got)
        fields = {f: got[f] for f in L.TEMPLATES[name].fields}
        expect = dict(values)
        if "dt" in fields:
            expect["dt"] = L.run_dt(values.get("run_id") or values["pipeline_id"])
        assert fields == expect, name
        assert L.key_for(name, bucket, **fields) == key
    clip = L.parse_key("datalake", L.clip_dir("own", DRIVE, 3) + "front_wide.mp4")
    assert clip["clip_id"] == L.clip_id(DRIVE, 3) and L.parse_clip_id(clip["clip_id"]) == (DRIVE, 3, 4)
    run = L.parse_key("artifacts", L.run_prefix("nurec", RID) + TAILS["data"])
    assert (run["stage"], run["run_id"], run["clip_id"]) == ("nurec", RID, L.clip_id(DRIVE, 3))
    assert L.parse_key("datalake", L.status_key("qc", RID))["stage"] == "qc"


def test_the_named_functions_give_the_design_keys():
    dt = L.run_dt(RID)
    assert L.run_prefix("nurec", RID) == f"runs/stage=nurec/dt={dt}/run_id={RID}/"
    assert L.register_key(RID) == f"catalog/runs/dt={dt}/{RID}.json"
    assert L.status_key("split", RID) == f"catalog/status/stage=split/dt={dt}/{RID}.json"
    assert L.rig_revision_key("kit-a", 2) == "catalog/rig-revisions/kit-a-r02.json"
    assert L.calibration_key("kit-a", 7) == "catalog/calibrations/kit-a-cal007.json"
    assert L.mount_key("kit-a", 1) == "catalog/mounts/kit-a-m001.json"
    assert (
        L.clip_tombstone_key("25cd4769-5dcf-4b53-a351-bf2c5deb6124")
        == "catalog/erasures/clip-25cd4769-5dcf-4b53-a351-bf2c5deb6124.json"
    )
    assert L.clip_dir("own", DRIVE, 3) == f"clips/source=own/drive_id={DRIVE}/window=4s/clip=000003/"
    assert (
        L.checkpoint_prefix("autolabel-train", RID, 12000)
        == f"checkpoints/stage=autolabel-train/dt={dt}/run_id={RID}/step=0000012000/"
    )
    assert L.dataset_prefix("split", "demo", 2) == "datasets/split/dataset=demo/version=v002/"
    assert L.drive_prefix("ncore", "own", DRIVE, RID) == f"ncore/source=own/drive_id={DRIVE}/run_id={RID}/"
    assert L.registry_key("simulator", "0" * 64) == f"registry/component=simulator/version={'0' * 64}/record.json"
    assert L.registry_key("simulator", "0" * 64).startswith(L.registry_prefix("simulator"))


def test_every_key_stays_under_1024_bytes_at_the_longest_values():
    for name, bucket, values in _all(LONGEST, path=""):
        key = L.key_for(name, bucket, **values)
        # A key with a tail keeps room for at least one full S3 Files path component
        limit = L.KEY_MAX_BYTES - (256 if {"path", "file"} & set(values) else 0)
        assert len(key.encode()) < limit, (name, len(key))
    with pytest.raises(ValueError, match="bytes or longer"):
        L.payload_key("raw", "own", DRIVE, "a/" * 600 + "b")


def test_run_ids_sort_by_time_derive_is_stable_and_dt_agrees():
    times = [0, 1, 86_399_999, 86_400_000, MS, MS + 1, 253402300799999]
    ids = [L.new_run_id(ms=t) for t in times]
    assert sorted(ids) == ids and [L.run_id_ms(i) for i in ids] == times
    assert L.new_run_id(ms=MS, rnd=(1 << 80) - 1) < L.new_run_id(ms=MS + 1, rnd=0)
    assert L.new_run_id(ms=1, rnd=31) == "0000000001" + "0" * 15 + "z"
    for t, i in zip(times, ids):
        assert L.run_dt(i) == (datetime.datetime(1970, 1, 1, tzinfo=UTC) + datetime.timedelta(milliseconds=t)).strftime(
            "%Y-%m-%d"
        ).zfill(10)
    assert L.run_dt(ids[2]) != L.run_dt(ids[3])  # the last and first millisecond of a UTC day
    seed = "arn:aws:states:us-east-2:000000000000:execution:pai:x/step/0"
    assert L.derive_run_id(MS, seed) == L.derive_run_id(MS, seed.encode()) != L.derive_run_id(MS, seed + "1")
    assert L.run_id_ms(L.derive_run_id(MS, seed)) == MS
    assert abs(L.run_id_ms(L.new_run_id()) - time.time() * 1000) < 60_000
    assert L.new_run_id() != L.new_run_id()


@pytest.mark.parametrize(
    "bad",
    [
        lambda: L.run_prefix("nurec", RID.upper()),
        lambda: L.run_prefix("nurec", "7" + "z" * 25),  # after the year 9999
        lambda: L.checkpoint_prefix("split", RID),
        lambda: L.new_run_id(ms=1 << 48),
        lambda: L.new_run_id(ms=True),
        lambda: L.new_run_id(rnd=1 << 80),
        lambda: L.derive_run_id(MS, b""),
        lambda: L.drive_key("a/b-c"),
        lambda: L.drive_key("veh-1hgcm82633a004352"),  # a VIN
        lambda: L.source_key("own/x"),
        lambda: L.vehicle_key("veh-1hgcm82633a004352"),  # a VIN
        lambda: L.clip_dir("own", DRIVE, 10**6),
        lambda: L.clip_dir("own", DRIVE, 1, window=0),
        lambda: L.clip_id(DRIVE, True),
        lambda: L.payload_key("raw", "own", DRIVE, "dir-01/upload.json"),
        lambda: L.payload_key("raw", "own", DRIVE, "../part-0000.mcap"),
        lambda: L.payload_key("raw", "own", DRIVE, "x", run_id=RID),
        lambda: L.payload_key("extracted", "own", DRIVE, "cameras/front_wide.mp4"),
        lambda: L.dataset_prefix("other", "demo", 1),
        lambda: L.dataset_prefix("train", "demo", 1000),
        lambda: L.key_for("register", run_id=RID, dt="2000-01-01"),
        lambda: L.key_for("drive", drive_id=DRIVE, source="own"),
        lambda: L.qc_key(True, "own", DRIVE, ""),
        lambda: L.qc_key("false", "own", DRIVE, "a.mcap"),
        lambda: L.erasure_key("person-x"),
        lambda: L.key_for("run", "restricted", stage="ncore", run_id=RID, path="checks/projection_front_wide.png"),
        lambda: L.run_prefix("split", RID),  # a per-object job has no run folder
        lambda: L.extracted_record_key("own", DRIVE, RID, "other.json"),
        lambda: L.drive_prefix("raw", "own", DRIVE, RID),
        lambda: L.drive_prefix("runs", "own", DRIVE),
        lambda: L.rig_revision_key("kit-a", 100),
        lambda: L.parse_clip_id(DRIVE + "-4s-03"),
    ],
)
def test_bad_ids_and_values_are_refused(bad):
    with pytest.raises(ValueError):
        bad()


def test_keys_outside_the_layout_parse_to_none():
    run = L.run_prefix("nurec", RID) + "run.json"
    for bucket, key in [
        ("restricted", "unknown/x"),
        ("datalake", "catalog/runs/_probe.json"),
        ("artifacts", run.replace("nurec", "split")),
        ("restricted", run),
        ("artifacts", run.replace(L.run_dt(RID), "2000-01-01")),
        ("artifacts", run.replace(RID, RID.upper())),
        ("artifacts", L.run_prefix("nurec", RID) + "../run.json"),
        ("restricted", L.drive_prefix("raw", "own", DRIVE) + "dir-01/upload.json"),
        ("restricted", L.drive_prefix("ncore", "own", DRIVE, RID) + "seq/checks/checks.json"),
        ("datalake", "catalog/drives/Upper.json"),
        ("artifacts", None),
        ("restricted", L.run_prefix("ncore", RID) + "outputs/front_wide.mp4"),
    ]:
        assert L.parse_key(bucket, key) is None, key


def test_drive_and_clip_ids():
    start = datetime.datetime(2030, 5, 6, 7, 8, 9, tzinfo=datetime.timezone(datetime.timedelta(hours=2)))
    readable = "veh1-20300506-050809"
    assert L.readable_drive_id("veh1", start) == L.readable_drive_id("veh1", start.timestamp()) == readable
    assert L.readable_drive_id("veh1", start, "trim") == "veh1-20300506-050809-trim"
    for bad in [
        lambda: L.readable_drive_id("veh1", start.replace(tzinfo=None)),
        lambda: L.readable_drive_id("1hgcm82633a004352", start),
        lambda: L.readable_drive_id("v" * 48, start),
        lambda: L.readable_drive_id("veh1", start, "r2"),
        lambda: L.opaque_drive_id(rnd=1 << 50),
    ]:
        with pytest.raises(ValueError):
            bad()
    assert L.opaque_drive_id(rnd=0) == "d0000000000"
    assert L.OPAQUE_DRIVE_ID_RE.fullmatch(L.opaque_drive_id()) and L.DRIVE_ID_RE.fullmatch(L.opaque_drive_id())
    assert L.reingest_drive_id(readable) == readable + "-r1"
    assert L.reingest_drive_id(readable, {readable + "-r1"}) == readable + "-r2"
    assert L.reingest_drive_id(readable + "-r1", {readable}) == readable + "-r2"
    assert L.reingest_drive_id(DRIVE, rnd=5) == "d0000000005"
    with pytest.raises(ValueError):
        L.reingest_drive_id(DRIVE, {"d0000000005"}, rnd=5)
    assert L.clip_id(readable, 3) == readable + "-4s-000003"
    assert L.parse_clip_id(L.clip_id(readable, 21599, window=20)) == (readable, 21599, 20)
    assert L.clip_id(DRIVE, 3) != L.clip_id(DRIVE, 3, window=20)
    assert L.vin_like("1HGCM82633A004352") and L.vin_like("veh_1hgcm82633a004352-x")
    # The splitter cuts the windows that the clip keys and IDs name
    split = ast.parse((ROOT / "containers/curation/split.py").read_text())
    assert [
        n.value.value
        for n in split.body
        if isinstance(n, ast.Assign) and [getattr(t, "id", None) for t in n.targets] == ["CLIP_SECONDS"]
    ] == [L.WINDOW_SECONDS]
    assert not L.vin_like(readable) and not L.vin_like(RID) and not L.vin_like("1HGCM82633A00435O")


def test_the_read_deny_allows_every_readable_template_and_no_payload():
    src, dp, rp = "own", L.drive_prefix("raw", "own", DRIVE), L.drive_prefix("extracted", "own", DRIVE, RID)
    readable = {
        "upload": [L.upload_key(src, DRIVE)],
        "rig_yaml": [L.rig_yaml_key(src, DRIVE)],
        "validated": [L.qc_key(True, src, DRIVE, "part-0000.mcap"), L.qc_key(True, src, DRIVE, "dir-00/a.db3")],
        "quarantine": [L.qc_key(False, src, DRIVE, "part-0000.mcap")],
        "extracted_record": [L.extracted_record_key(src, DRIVE, RID, n) for n in L.EXTRACTED_RECORDS],
        "ncore_checks": [L.ncore_checks_key(src, DRIVE, RID)],
        "run": [
            L.run_prefix(s, RID) + f
            for s in L.RUN_DIRS["restricted"]
            for f in ("run.json", f"{s}.log", "boot-2.log", "resume/state.json")
        ],
        "inventory": [L.key_for("inventory", path="pai/weekly/data/a.parquet")],
        "layout": [L.key_for("layout", path=f) for f in ("layout.json", "README.txt")],
    }
    payload = {
        "raw": [
            L.payload_key("raw", src, DRIVE, p)
            for p in (
                "part-0000.mcap",
                "dir-01/part-0001.db3",
                "dir-01/metadata.yaml",
                "masks/front_wide.png",
                "meta/part-0000.json",
                "front_wide.mp4",
                "upload.json.bak",
                "dir-01/xrig.yaml",
            )
        ]
        + [dp],
        "extracted": [
            L.payload_key("extracted", src, DRIVE, p, RID)
            for p in ("cameras/front_wide.mp4", "lidars/top.bin", "signals/imu.parquet", "cameras/verdict.json.mp4")
        ]
        + [rp],
        "ncore": [
            L.payload_key("ncore", src, DRIVE, p, RID)
            for p in (
                "sequence/a.zarr/meta.json",
                "checks/projection_front_wide.png",
                "georeference.json",
                "checks/checks.json.png",
            )
        ],
        "private_drive": [L.private_drive_key(DRIVE)],
        # a staged origin keeps the provider's names, never a readable one
        "origin": [
            L.origin_key("zod", p)
            for p in (
                "trainval-sequences-full.json",
                "sequences/000001/calibration.json",
                "sequences/000001/x/000001_q_2022-02-14T13:23:32.140954Z.jpg",
            )
        ],
    }
    # Every restricted template is classified, so a new one cannot become readable or payload unseen
    assert set(readable) | set(payload) == {n for n, t in L.TEMPLATES.items() if "restricted" in t.buckets}
    assert all(L.restricted_readable(k) for ks in readable.values() for k in ks)
    assert not any(L.restricted_readable(k) for ks in payload.values() for k in ks)
    # a restricted run folder reads only its record and logs, even for a key that bypasses key_for
    assert not L.restricted_readable(L.run_prefix("ncore", RID) + "checks/projection_front_wide.png")
    # the readable patterns match at any depth, so a nested name that matches one is refused
    for nested in ("outputs/run.json", "x/resume/state.json", "outputs/camera.log", "state.json", "x.log"):
        bad = L.run_prefix("ncore", RID) + nested
        assert L.parse_key("restricted", bad) is None
        with pytest.raises(ValueError):
            L.key_for("run", "restricted", stage="ncore", run_id=RID, path=nested)
    assert all(any(L.iam_match(p, k) for ks in readable.values() for k in ks) for p in L.RESTRICTED_READABLE)
    assert L.iam_match(L.RESTRICTED_CAMERAS, payload["extracted"][0]) and L.iam_match(
        L.RESTRICTED_PRIVATE, payload["private_drive"][0]
    )
    # The camera deny takes the pixels only: the ncore role's HeadObject of the frame table needs GetObject, and
    # without it NCore finds no frames
    cams = L.drive_prefix("extracted", src, DRIVE, RID) + "cameras/"
    assert L.iam_match(L.RESTRICTED_CAMERAS, cams + "cam.mp4")
    assert not L.iam_match(L.RESTRICTED_CAMERAS, cams + "cam.frames.parquet")
    # A payload file with a reserved name at any depth would be readable: the writers refuse it
    for pattern in L.RESTRICTED_READABLE:
        tier, _, end = pattern.partition("/*/")
        if tier + "/" not in L.ARCHIVE_PREFIXES:
            continue
        for nest in ("", "dir-01/", "cameras/a/"):
            key = (dp if tier == "raw" else L.drive_prefix(tier, src, DRIVE, RID)) + nest + end
            assert L.restricted_readable(key) and not L.payload_name_ok(nest + end), key
            with pytest.raises(ValueError):
                L.payload_key(tier, src, DRIVE, nest + end, None if tier == "raw" else RID)


def test_every_tier_is_drive_keyed_run_keyed_or_holds_no_drive_data():
    for b in L.BUCKETS:
        assert {t.tier for t in L.TEMPLATES.values() if b in t.buckets} == set(L.TIERS[b]), b
        assert all(x.find in L.FIND_RULES for x in L.TIERS[b].values()), b
        assert {p.split("/")[0] for p in L.DRIVE_PREFIXES[b]} == {
            t for t, x in L.TIERS[b].items() if x.find in ("drive", "catalog")
        }
        prefixes = [p.format(source="own", drive_id=DRIVE) for p in L.DRIVE_PREFIXES[b]]
        for name, bucket, values in _all():
            t = L.TEMPLATES[name]
            if bucket != b:
                continue
            key = L.key_for(name, b, **values)
            if "drive_id" in t.fields:  # pai data find walks every key that holds a drive ID
                assert any(key.startswith(p) for p in prefixes), (b, name)
            if L.TIERS[b][t.tier].find == "run":
                assert "run_id" in t.fields, (b, name)


def test_the_fill_markers_have_one_template_in_the_buckets_of_both_fills():
    rev = "ab" * 20  # a made-up 40-hex revision
    for b in ("datalake", "artifacts"):
        assert L.TIERS[b]["cache-fill"].find == "none", b
        key = L.fill_marker_key("cosmos_guardrail1_lists", rev, b)
        assert key == f"cache-fill/markers/cosmos_guardrail1_lists@{rev}", b
        got = L.parse_key(b, key)
        assert (got["template"], got["name"], got["rev"]) == ("fill_marker", "cosmos_guardrail1_lists", rev), b
    assert "cache-fill" not in L.TIERS["restricted"]
    for bad in (("x", rev, "restricted"), ("Bad/Key", rev, None), ("x", "a/b", None)):
        with pytest.raises(ValueError):
            L.fill_marker_key(*bad)


PASS = {"verdict": "pass", "framework_ref": "a" * 40, "guardrail1_rev": "b" * 40, "qwen3guard_rev": "c" * 40}
WITHHELD = {"caption": None, "withheld": "text-guardrail"}  # the record of a caption that did not pass


def _captions(schema=2, **entry):
    """A <camera>.captions.json of caption.py with the one clip front.mp4 (schema None: no schema_version)."""
    clip = {"name": "front.mp4", "start_s": 0.0, "end_s": 4.0, "caption": "a wet road at dusk", "caption_s": 1.5}
    doc = {"model": "nvidia/Cosmos-Reason1-7B", "camera": "front", "clips": [{**clip, **entry}]}
    return doc if schema is None else {"schema_version": schema, **doc}


@pytest.mark.parametrize(
    "doc, name, text",
    [
        (_captions(text_guardrail=PASS), "front.mp4", "a wet road at dusk"),
        (_captions(1, text_guardrail=PASS), "front.mp4", "a wet road at dusk"),
        (_captions(), "front.mp4", None),  # no verdict: never counts, of any schema
        (_captions(1), "front.mp4", None),
        (_captions(None), "front.mp4", None),
        (_captions(**WITHHELD, text_guardrail={**PASS, "verdict": "blocked"}), "front.mp4", None),
        (_captions(**WITHHELD, text_guardrail={**PASS, "verdict": "error"}), "front.mp4", None),
        (_captions(text_guardrail={**PASS, "verdict": "blocked"}), "front.mp4", None),
        (_captions(1, text_guardrail={**PASS, "verdict": "error"}), "front.mp4", None),
        (_captions(text_guardrail=PASS, withheld="text-guardrail"), "front.mp4", None),
        (_captions(text_guardrail="pass"), "front.mp4", None),  # a verdict is a record, not a word
        (_captions(caption="", text_guardrail=PASS), "front.mp4", None),
        (_captions(caption="  \n", text_guardrail=PASS), "front.mp4", None),
        (_captions(caption=7, text_guardrail=PASS), "front.mp4", None),
        (_captions(text_guardrail=PASS), "rear.mp4", None),  # another clip's name
        ({"schema_version": 2, "clips": {"front.mp4": "a road"}}, "front.mp4", None),
        ([], "front.mp4", None),
    ],
)
def test_a_caption_counts_only_with_its_own_pass(doc, name, text):
    assert L.caption_text(doc, name) == text
    assert L.TEXT_WITHHELD == "text-guardrail" and L.TEXT_VERDICTS[0] == "pass" and L.CAPTION_SCHEMA == 2


@pytest.mark.parametrize(
    "entry, caption_counts, counts",
    [
        ({"fingerprint": "f", "tags": {}}, True, True),  # no verdict: the tags Lambda's, beside a caption that counts
        ({"fingerprint": "f", "tags": {}, "text_guardrail": PASS}, True, True),
        ({"fingerprint": "f", "tags": {}, "text_guardrail": PASS}, False, False),  # beside a withheld caption
        ({"fingerprint": "f", "tags": {}}, False, False),
        ({"fingerprint": "f", "tags": {}, "text_guardrail": {**PASS, "verdict": "blocked"}}, True, False),
        ({"fingerprint": "f", "tags": {}, "text_guardrail": {**PASS, "verdict": "error"}}, True, False),
        ({"fingerprint": "f", "tags": {}, "text_guardrail": None}, True, False),
        (None, True, False),
    ],
)
def test_tags_count_only_beside_a_caption_that_counts_and_with_their_own_pass(entry, caption_counts, counts):
    assert L.tags_count(entry, caption_counts) is counts
    doc = _captions(text_guardrail=PASS) if caption_counts else _captions(**WITHHELD)
    assert L.tags_count(entry, L.caption_text(doc, "front.mp4") is not None) is counts


def test_lifecycle_days_ranges():
    assert L.lifecycle_days(lambda k: None) == {k: d.default for k, d in L.LIFECYCLE_DEFAULTS.items()}
    assert L.lifecycle_days({"rawRetentionDays": ""}.get)["rawRetentionDays"] is None
    pair = ("archiveAccessDays", "deepArchiveAccessDays")
    for k, d in L.LIFECYCLE_DEFAULTS.items():
        assert d.low <= d.high and (d.default is None or d.low <= d.default <= d.high), k
        for bad in (d.low - 1, d.high + 1, True, "1.5", "-1", 1.0, str(d.high + 1)):
            with pytest.raises(ValueError):
                L.lifecycle_days({k: bad}.get)
        if k not in pair:
            assert L.lifecycle_days({k: d.low}.get)[k] == d.low and L.lifecycle_days({k: str(d.high)}.get)[k] == d.high
    low = L.lifecycle_days({"archiveAccessDays": 90, "deepArchiveAccessDays": "180"}.get)
    assert (low["archiveAccessDays"], low["deepArchiveAccessDays"]) == (90, 180)
    with pytest.raises(ValueError, match="more than"):
        L.lifecycle_days({"archiveAccessDays": 730, "deepArchiveAccessDays": 730}.get)


def test_archive_prefixes_are_only_the_restricted_payload_tiers():
    payload = {t.tier + "/" for t in L.TEMPLATES.values() if t.tail == "payload" and "restricted" in t.buckets}
    assert set(L.ARCHIVE_PREFIXES) == payload
    assert not set(L.ARCHIVE_PREFIXES) & set(L.STANDARD_PREFIXES)
    assert all(p[:-1] in L.TIERS[b] for b, ps in L.PII_PREFIXES.items() for p in ps)
    assert all(any(p[:-1] in L.TIERS[b] for b in L.BUCKETS) for p in L.STANDARD_PREFIXES)


def test_run_dirs_are_disjoint_and_the_artifacts_ones_are_the_gpu_stages():
    gpu = {stages.runs_dir(s) for s in stages.STAGES}
    other = set(L.OTHER_ARTIFACTS_STAGES)
    assert set(L.RUN_DIRS["artifacts"]) == gpu | other and not gpu & other
    # Every run folder that a GPU role can write has its stage
    assert {p.split("/")[1].removeprefix("stage=") for ps in RUNS_WRITE_PREFIXES.values() for p in ps} <= set(
        L.RUN_DIRS["artifacts"]
    )
    every = [s for b in L.BUCKETS for s in L.RUN_DIRS[b]]
    assert len(every) == len(set(every)) and not set(every) & set(L.STATUS_ONLY_STAGES)
    assert all(L.stage_bucket(s) == b for b in L.BUCKETS for s in L.RUN_DIRS[b])


def test_a_run_folder_parses_and_a_reference_reads_only_the_layout_form():
    """A run folder is runs/stage=<stage>/dt=<dt>/run_id=<ULID>/."""
    new, old, inst = L.run_prefix("nurec", RID), f"runs/nurec/{RID}/", "i-0123456789abcdef0"
    assert L.run_folders("nurec", RID, "artifacts") == (new,)
    assert L.run_folders("ncore", RID, "restricted") == (L.run_prefix("ncore", RID),)
    got = L.parse_run_folder("artifacts", new + "output/last.usdz")
    assert got == {"stage": "nurec", "run_id": RID, "prefix": new, "path": "output/last.usdz"}
    # any file name below the folder: the runners name their own files
    assert L.parse_run_folder("artifacts", new + "a b+c.txt")["prefix"] == new
    for bad in (
        new.replace(L.run_dt(RID), "2000-01-01"),
        new.replace(RID, RID.upper()),
        new[:-1],
        old,
        f"runs/caption/live-{inst}.log",
        "runs/stage=nurec/",
        f"runs/stage=nurec/dt={L.run_dt(RID)}/",
        "runs/nurec/../x",
        "runs/nurec/",
        "runs/Nurec/x/",
        "clips/nurec/x/",
    ):
        assert L.parse_run_folder("artifacts", bad) is None, bad
    assert L.parse_run_folder("datalake", new) is None  # nurec runs are in the artifacts bucket
    uri = "s3://pai-auto-artifacts-123456789012-us-east-2-an/"
    for ref in (RID, RID.upper(), f"nurec/{RID}", f"nurec/{RID.upper()}/", new, new[:-1], uri + new, uri + new[:-1]):
        assert L.parse_run_ref(ref, "nurec") == ("nurec", RID), ref
    assert L.parse_run_ref(RID) == (None, RID)
    for bad, stage in [
        (f"alpagym/{RID}", "nurec"),
        (new, "alpagym"),
        ("nurec/..", None),
        ("...", "nurec"),
        ("nurec/", None),
        ("nurec/a/b", None),
        ("/nurec/x", None),
        ("Nurec/x", None),
        (new + "output/", None),
        ("s3://b/nurec/x", None),
        ("s3:///runs/nurec/x/", None),
        (f"nurec/{RID}\n", None),
        ("", None),
        (None, None),
        ("x", "Nurec"),
        (inst, None),
        (f"nurec/{inst}", None),
        ("nurec/pai-nurec-20261030T070000Z-abc123", None),
        (old, "nurec"),
        (uri + old, "nurec"),
    ]:
        with pytest.raises(ValueError):
            L.parse_run_ref(bad, stage)
    for bad in [
        lambda: L.run_folders("nurec", "..", "artifacts"),
        lambda: L.run_folders("Nurec", RID, "artifacts"),
        lambda: L.run_folders("nurec", RID, "gpu"),
        lambda: L.run_folders("nurec", inst, "artifacts"),
        lambda: L.run_folders("nurec", RID, "datalake"),  # nurec is not a data lake stage
        lambda: L.run_folders("desktop", "labels", "artifacts"),
        lambda: L.parse_run_folder("gpu", new),
    ]:
        with pytest.raises(ValueError):
            bad()


def test_bash_gets_the_run_folder_and_pai_run_paths_checks_it_with_one_list(tmp_path):
    """A run of another stage or an older run ID exits before any AWS call."""
    new = L.run_prefix("alpagym", RID)

    def folders(*args):
        return run_python(
            "-I", ROOT / "stacks/layout.py", "run-folders", *args, cwd=tmp_path, capture_output=True, text=True
        )

    out = folders("artifacts", "alpagym", f"s3://b/{new}")
    assert out.returncode == 0 and out.stdout.splitlines() == [new]
    for ref in (f"nurec/{RID}", "i-0123456789abcdef0", f"s3://b/runs/alpagym/{RID}/"):
        out = folders("artifacts", "alpagym", ref)
        assert out.returncode != 0 and not out.stdout and out.stderr, ref
    env, s3, log = fake_aws_cli(tmp_path)
    env["PATH"] = f"{env['PATH'].split(':', 1)[0]}:{pathlib.Path(sys.executable).parent}:/usr/bin:/bin"
    new = L.run_prefix("nurec", RID)

    def sh(fn, ref):
        log.write_text("")
        r = subprocess.run(
            ["bash", "-c", '. "$1" && "$2" artifacts nurec "$3" b', "_", str(ROOT / "scripts/run_paths.sh"), fn, ref],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
        probed = [c.split("--prefix ", 1)[1].split()[0] for c in log.read_text().splitlines()]
        return r.returncode, r.stdout.strip(), probed, r.stderr

    assert sh("pai_find_run", RID)[:3] == (1, "", [new])
    (s3 / "b" / new).mkdir(parents=True)
    (s3 / "b" / new / "run.json").write_text("{}")
    assert sh("pai_find_run", f"nurec/{RID.upper()}")[:3] == (0, new, [new])
    code, out, probed, err = sh("pai_find_run", f"transfer/{RID}")
    assert (code, out, probed) == (2, "", []) and "a run of transfer, not of nurec" in err
    assert sh("pai_find_run", "i-0abc")[:3] == (2, "", [])
    # pai_run_dir, the folder where a run writes: no AWS call
    for rid, want in ((RID, (0, new)), ("i-0abc", (1, ""))):
        assert sh("pai_run_dir", rid)[:2] == want, rid


def test_status_transitions():
    assert set(L.TRANSITIONS) | set(L.FINAL_STATUSES) == set(L.STATUSES)
    assert not set(L.TRANSITIONS) & set(L.FINAL_STATUSES)
    assert all(set(to) <= set(L.STATUSES) for to in L.TRANSITIONS.values())
    for old, new in [
        ("allocated", "running"),
        ("running", "running"),
        ("running", "interrupted"),
        ("interrupted", "running"),
        ("running", "failed"),
        ("interrupted", "cancelled"),
    ]:
        assert L.transition_ok(old, new), (old, new)
    for old, new in [
        ("allocated", "succeeded"),
        ("allocated", "interrupted"),
        ("interrupted", "succeeded"),
        ("succeeded", "running"),
        ("cancelled", "running"),
        ("lost", "running"),
        (None, "running"),
    ]:
        assert not L.transition_ok(old, new), (old, new)


def test_the_renders_and_the_main_by_path(tmp_path):
    doc = L.layout_json()
    assert set(doc["buckets"]) == set(L.BUCKETS)
    assert doc["bucket_name"].format(purpose="datalake", account="<account>", region="<region>") == L.bucket_name(
        "datalake", "<account>", "<region>"
    )

    def run(*args, check=True):
        return run_python(
            "-I", ROOT / "stacks/layout.py", *args, cwd=tmp_path, capture_output=True, text=True, check=check
        )

    assert json.loads(run("layout.json").stdout) == doc
    for b in L.BUCKETS:
        text = L.readme_text(b)
        assert all(f"{t}/" in text for t in L.TIERS[b]), b
        assert run("README.txt", b).stdout == text
    assert run("README.txt", check=False).returncode != 0
    # bash reads from layout.env the values of layout.json
    (tmp_path / "layout.env").write_text(run("layout.env").stdout)
    dump = 'set -e; . ./layout.env; for k in ${!LAYOUT_@}; do printf "%s=%s\\0" "$k" "${!k}"; done'
    out = subprocess.run(
        ["env", "-i", shutil.which("bash"), "-c", dump], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout
    got = dict(x.split("=", 1) for x in out.split("\0") if x)
    assert got.pop("LAYOUT__END") == "1" and got == L.env()
    assert all(got["LAYOUT_T_" + n.upper()] == t["key"] for n, t in doc["templates"].items())
    assert got["LAYOUT_RUN_DIRS_ARTIFACTS"].split() == doc["buckets"]["artifacts"]["run_dirs"]
    assert got["LAYOUT_ID_RUN_ID"] == doc["ids"]["run_id"]


def _asset_dirs(asm, keys) -> list[pathlib.Path]:
    """The staged asset folders of the SourceObjectKeys of a BucketDeployment or the S3Key of a Lambda."""
    return [asm.outdir / f"asset.{k.removesuffix('.zip')}" for k in keys if isinstance(k, str)]


def _shipped(asm, stack: str, prefix: str) -> dict[str, bytes]:
    """File name -> content of every file at the root of the sources of the BucketDeployment `prefix` of `stack`."""
    (dep,) = [r for lid, r in asm.resources(stack, "Custom::CDKBucketDeployment").items() if lid.startswith(prefix)]
    return {
        p.name: p.read_bytes()
        for d in _asset_dirs(asm, dep["Properties"]["SourceObjectKeys"])
        for p in d.iterdir()
        if p.is_file()
    }


def test_the_runner_lambda_and_the_bundles_carry_layout_and_run_catalog(full_asm):
    """The record tools ship together wherever a runner runs. allocate needs stages.py on a HyperPod node."""
    both = {
        "layout.py": (ROOT / "stacks/layout.py").read_bytes(),
        "run_catalog.py": (ROOT / "scripts/run_catalog.py").read_bytes(),
    }
    for stack, prefix, files in (
        ("PhysicalAiAutoBase", "Scripts", {**both, "stages.py": (ROOT / "stacks/sfn_runner/stages.py").read_bytes()}),
        ("PhysicalAiAutoIngest", "PipelineCode", both),
        ("PhysicalAiAutoSearch", "SearchScripts", both),
        ("PhysicalAiAutoLineage", "LineageCode", {"layout.py": both["layout.py"]}),
    ):
        got = _shipped(full_asm, stack, prefix)
        assert {k: got.get(k) for k in files} == files, stack
    # The RUNNER_EXTRA files sit at the Lambda's root, where the handler and their own imports load them
    (fn,) = [
        r
        for r in full_asm.resources("PhysicalAiAutoOrchestration", "AWS::Lambda::Function").values()
        if "EC2 capacity fallback" in r["Properties"].get("Description", "")
    ]
    (asset,) = _asset_dirs(full_asm, [fn["Properties"]["Code"]["S3Key"]])
    want = {
        p.name
        for p in (ROOT / "stacks/sfn_runner").iterdir()
        if p.is_file() and p.suffix != ".pyc" and not p.name.startswith(".")
    }
    extra = {
        "layout.py",
        "run_catalog.py",
        "verdict.py",
        "metric_contract.py",
        "metric_contract.json",
        "run_manifest.py",
    }
    assert sorted(p.name for p in asset.iterdir()) == sorted(want - {"__init__.py"} | extra)
    # a stage start's plan compares this digest with the checkout's
    [digest] = [
        r["Properties"]["Value"]
        for r in full_asm.resources("PhysicalAiAutoOrchestration", "AWS::SSM::Parameter").values()
        if r["Properties"]["Name"] == "/pai-auto/orchestration/runner-code-sha256"
    ]
    assert digest == stages.runner_sha256(ROOT)
    assert all(
        (asset / pathlib.Path(f).name).read_bytes() == (ROOT / f).read_bytes() for f in stages.runner_files(ROOT)
    )
    out = run_python(
        "-I",
        "-c",
        "import sys; sys.path.insert(0, '.'); import handler; "
        "rc = handler.catalog(); print(rc.__file__); print(rc.L.__file__); "
        "v = handler.verdict_mod(); print(v.__file__); print(v.MC.PATH); "
        "print(handler.manifest_mod().__file__)",
        cwd=asset,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == [
        str(asset.resolve() / n)
        for n in ("run_catalog.py", "layout.py", "verdict.py", "metric_contract.json", "run_manifest.py")
    ]


@pytest.mark.parametrize(
    "key,ok",
    [
        (f"ncore/source=own/drive_id={DRIVE}/run_id={RID}/sequence/", True),
        ("datasets/own/bag01/", True),
        ("datasets/" + "a/" * L.SEQUENCE_DEPTH, True),
        ("datasets/" + "a/" * (L.SEQUENCE_DEPTH + 1), False),  # deeper than the bench's manifest source takes
        ("datasets/own/../bag01/", False),
        ("datasets/own/bag 01/", False),  # a segment outside [0-9A-Za-z_.=-]
        ("datasets/own/samples/bag01/", False),  # the staged sets' prefix ends in samples/<name>/
        ("datasets/own/bag01", False),
        (f"ncore/source=own/drive_id={DRIVE}/run_id={RID}/", False),  # not the run's sequence/
        (f"ncore/source=own/drive_id={DRIVE}/run_id={RID}/sequence/x/", False),
        ("ncore/source=own/drive_id=dq/run_id=x/sequence/", False),
        ("clips/own/bag01/", False),
    ],
)
def test_a_sequence_folder_is_an_ncore_runs_sequence_or_a_datasets_folder_of_the_benchs_depth(key, ok):
    """The depth limit is the bench's (scripts/alpamayo2edge/samples.py SOURCE_SEQUENCE), so every staged set names a
    source that the bench reads."""
    sp = load_module("_layout_test_samples", ROOT / "scripts/alpamayo2edge/samples.py")
    assert (L.sequence_folder(key) is not None) is ok
    if key.startswith("datasets/") and "samples/" not in key:
        assert (sp.SOURCE_SEQUENCE.fullmatch(key) is not None and ".." not in key.split("/")) is ok

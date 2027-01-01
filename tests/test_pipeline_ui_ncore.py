"""The UI's NCore pages of a restricted run (`data ncore`) and an imported drive (`data import --ncore`). Offline."""

import json

import pytest
from aws_fakes import MS, ClientError, sample_aws
from helpers import CLI, ui_namespace
from stacks import layout

ui = ui_namespace()
CAM, LIDAR = "camera_front_wide_120fov", "lidar_top_360fov"


def _checks(drive: str, run_id: str) -> dict:
    """checks.json of ncore_convert.readable_checks: a PASS of one camera and one lidar."""
    doc = ui.NC._checks(drive, run_id, 30, 20, "extracted")
    seq, t0 = doc["sequence_id"], 1_700_000_000_000_000 + 30 * 10**6
    stores = [
        {"path": f"{seq}.ncore4.zarr.itar", "components": {}},
        *(
            {"path": f"{seq}.ncore4-{s}.zarr.itar", "components": {k: {s: {}}}}
            for k, s in (("cameras", CAM), ("lidars", LIDAR))
        ),
    ]
    doc.update(
        source="own",
        recording_run="r1",
        verdict="PASS",
        sequence_meta={"component_stores": stores},
        sequence_sha256="a" * 64,
        window={"start_s": 30, "duration_s": 20, "start_us": t0, "end_us": t0 + 19_900_000},
        sensors={CAM: {"written": 600, "outside": 0}, LIDAR: {"written": 200, "outside": 0}},
        projection={
            CAM: {"standstill": {"frame": 12, "lidar_frame": 4, "speed_mps": 0.04, "points": 3412}, "motion": None}
        },
        files=["sequence/sequence.sha256", f"sequence/{seq}.json", *(f"sequence/{s['path']}" for s in stores)],
    )
    return json.loads(ui.NC.readable_checks(doc, 1_700_000_000_000_000))


def test_a_restricted_ncore_run_offers_its_export_then_shows_the_copy(monkeypatch):
    """The copy writes checks.json last, at the same keys of the artifacts bucket."""
    monkeypatch.setenv("AWS_PROFILE", "ops")
    fake, drv, rid = sample_aws(), "dr-test1", layout.new_run_id(ms=MS + 3600_000, rnd=7)
    c = _checks(drv, rid)
    base = layout.drive_prefix("ncore", "own", drv, rid)
    restricted, gpu = fake.s3["restricted"].objects, fake.s3["gpu"].objects
    for f in c["files"]:
        restricted[base + f] = b"store " + f.encode()
    restricted[base + "checks/checks.json"] = json.dumps(c).encode()
    restricted[layout.run_prefix("ncore", rid, "restricted") + "run.json"] = json.dumps(
        {
            "stage": "ncore",
            "run_id": rid,
            "status": "SUCCEEDED",
            "started": "2026-10-30T10:00:00Z",
            "params": {"drive": drv, "source": "own", "start_s": "30", "duration_s": "20"},
        }
    ).encode()
    app = ui.App(fake)
    r = app.run("ncore", rid, "restricted")
    res = r["results"]
    assert res["b"] == "restricted" and res["sources"] == [base + "checks/checks.json"]
    assert dict((f[0], f[1]) for f in res["facts"])["Window"].startswith("30–50 s after the drive's time base")
    assert any("data ncore-export" in n for n in res["notes"])  # the images are payload until the copy
    assert r["next"] == [] and r["ncore_sync"]["command"] == (
        f"{CLI} data ncore-export --drive {drv} --run {rid} --allow-unredacted --region us-east-2 --profile ops"
    )
    for f in c["files"]:
        gpu[base + f] = restricted[base + f]
    gpu[base + f"checks/projection_{CAM}_standstill.png"] = b"\x89PNG\r\n\x1a\n"
    gpu[base + "checks/checks.json"] = restricted[base + "checks/checks.json"]
    app.cache.clear()
    r = app.run("ncore", rid, "restricted")
    figs = [f["key"] for b in r["results"]["blocks"] for f in b.get("figures") or []]
    assert r["results"]["b"] == "gpu" and figs == [base + f"checks/projection_{CAM}_standstill.png"]
    assert (
        r["ncore_sync"]["state"] == "copied"
        and r["next"][0]["params"]["DATASET_S3"] == f"s3://gpu-bucket/{base}sequence/"
    )
    # an Output row, not a note under Next
    (copy,) = [x for x in r["io"]["output"] if x["k"] == "Artifacts copy"]
    assert copy["browse"] == {"b": "gpu", "key": r["ncore_sync"]["dataset"]}
    assert copy["v"] == f"{r['ncore_sync']['files']} files"
    for n in r["next"]:
        ui.stages.check_locations(n["stage"], ui.stages.validate_params(n["stage"], n["params"]), "gpu-bucket")
    # Browse offers the copy. A run folder with only samples/ is no sequence
    gpu[
        layout.ncore_samples_prefix("own", drv, layout.new_run_id(ms=MS + 7200_000, rnd=8), "own01") + "manifest.json"
    ] = b"{}"
    app.cache.clear()
    assert [(e["value"], e["status"]) for e in app.lookup("dataset:ncore")["entries"] if "/ncore/" in e["value"]] == [
        (f"s3://gpu-bucket/{base}sequence/", "SUCCEEDED")
    ]


def test_an_imported_drive_shows_the_ncore_checks_of_its_newest_import_run():
    fake, src, drv = sample_aws(), "truckscenes", "truckscenes-scene-0001-11"
    old, rid = (layout.new_run_id(ms=MS + n * 3600_000, rnd=n) for n in (1, 2))
    gpu = fake.s3["gpu"].objects
    base = layout.drive_prefix("ncore", src, drv, rid)
    videos = [f"checks/camera_{CAM}.mp4", f"checks/lidar_bev_{LIDAR}.mp4"]
    c = {**_checks(drv, rid), "source": src, "camera_source": "origin"}
    c["bev_video"] = {"camera": CAM, "lidar": LIDAR, "camera_video": videos[0], "lidar_video": videos[1], "fps": 10.0}
    c["bev_video"] |= {"frames": 60, "frame_step": 3, "frames_without_points": 0, "range_m": 50.0}
    for f in [*c["files"], *videos, f"checks/projection_{CAM}_standstill.png"]:
        gpu[base + f] = b"x"
    gpu[base + "checks/checks.json"] = json.dumps(c).encode()
    gpu[layout.ncore_checks_key(src, drv, old)] = json.dumps({**c, "verdict": "FAIL"}).encode()
    app = ui.App(fake)
    d = app.drive_ncore(src, drv)
    assert (d["state"], d["run_id"], d["runs"], d["checks"]) == ("read", rid, 2, base + "checks/")
    res = d["results"]
    assert res["status"]["word"] == "Checks passed" and not res.get("notes")  # no export to ask for: it is the copy
    assert dict((f[0], f[1]) for f in res["facts"])["Camera videos"] == "The dataset's own frames"
    blocks = {b.get("title_key") or b["title"]: b for b in res["blocks"]}
    assert [f["key"] for f in blocks[CAM]["figures"]] == [base + f"checks/projection_{CAM}_standstill.png"]
    assert [v["key"] for v in blocks["Camera and lidar from above"]["videos"]] == [base + v for v in videos]
    assert [n["stage"] for n in d["next"]] == ["nurec", "autolabel"]
    assert d["next"][0]["params"]["DATASET_S3"] == f"s3://gpu-bucket/{base}sequence/"
    # no check videos (bev_video null), and one sequence file missing
    gpu[base + "checks/checks.json"] = json.dumps({**c, "bev_video": None}).encode()
    del gpu[base + c["files"][-1]]
    app.cache.clear()
    d = app.drive_ncore(src, drv)
    assert [b.get("title_key") for b in d["results"]["blocks"]] == [CAM] and d["next"] == []
    n = len(c["files"])
    # why there is no Next goes in next_note, not in the Results notes
    assert not d["results"].get("notes") and not d["meta_unread"]
    assert d["next_note"] == (
        f"{n - 1} of {n} sequence files are in the artifacts bucket: NuRec and auto-labelling wait for all of them"
    )
    # nuScenes, Argoverse 2 and PhysicalAI-AV write no projection key: never an error
    bare = {k: v for k, v in c.items() if k != "projection"}
    # PhysicalAI-AV: NVIDIA's form, sensors as lists, no window and no recording run
    nvidia = {"verdict": "PASS", "sequence_id": "pai_0a1b2c3d", "sensors": {"cameras": [CAM], "lidars": [LIDAR]}}
    for doc, titles in ((bare, ["Camera and lidar from above"]), ({**bare, "bev_video": None}, []), (nvidia, [])):
        gpu[base + "checks/checks.json"] = json.dumps(doc).encode()
        app.cache.clear()
        res = app.drive_ncore(src, drv)["results"]
        assert [b["title"] for b in res.get("blocks") or []] == titles and res["status"]["word"] == "Checks passed"
        assert not res.get("warnings") and not any("projection" in a for a in res.get("about") or [])
    assert dict((f[0], f[1]) for f in res["facts"])["Sensors"] == "1 camera, 1 lidar"  # NVIDIA's lists
    # a dataset route's converter (nuScenes, Argoverse 2): frames per sensor, boxes, meta only in sequence/<seq>.json
    seq_meta = "sequence/scene-0061.json"
    route = {"verdict": "PASS", "sequence_id": "scene-0061", "sensors": {CAM: 40, LIDAR: 20}}
    route["cuboids"] = {"observations": 812, "tracks": 1}
    gpu[base + "checks/checks.json"] = json.dumps(route).encode()
    app.cache.clear()
    d = app.drive_ncore(src, drv)
    res = d["results"]
    assert dict((f[0], f[1]) for f in res["facts"])["Annotations"] == "812 boxes · 1 track"
    assert res["columns"] == ["Sensor", "Frames"]  # a PASS: the sensor table is the result's own
    # names as the tiles say them, the ID in the title
    assert [(i["name"], i["name_title"], i["cells"]) for i in res["items"]] == [
        ("Front wide", CAM, ["40"]),
        ("Lidar top", LIDAR, ["20"]),
    ]
    # no meta, no step. The note does not name the file, and the head says Next is unknown
    no_step = "NuRec and auto-labelling get no step here: "
    assert d["next"] == [] and d["next_note"] == f"{no_step}the sequence has no meta file" and d["meta_unread"]
    assert not res.get("notes")
    real_get = fake.s3["gpu"].get_object

    def refuse_meta(**kw):
        if kw["Key"] == base + seq_meta:
            raise ClientError("AccessDenied")
        return real_get(**kw)

    fake.s3["gpu"].get_object = refuse_meta
    app.cache.clear()
    assert app.drive_ncore(src, drv)["next_note"] == f"{no_step}the sequence's meta file is not readable (AccessDenied)"
    fake.s3["gpu"].get_object = real_get
    stores = [("scene-0061.ncore4.zarr.itar", {})]
    gpu[base + seq_meta] = json.dumps({"component_stores": [{"path": stores[0][0]}]}).encode()
    gpu[base + "sequence/" + stores[0][0]] = b"x"
    app.cache.clear()
    d = app.drive_ncore(src, drv)
    assert (d["next_note"], d["meta_unread"]) == (
        f"{no_step}the checks and the sequence of this run name no camera or lidar that {CLI} launch takes",
        False,
    )
    stores += [(f"scene-0061.ncore4-{s}.zarr.itar", {k: {s: {}}}) for k, s in (("cameras", CAM), ("lidars", LIDAR))]
    meta = {"component_stores": [{"path": p, "components": comp} for p, comp in stores]}
    gpu[base + seq_meta] = json.dumps(meta).encode()
    for p, _ in stores:
        gpu[base + "sequence/" + p] = b"x"
    app.cache.clear()
    d = app.drive_ncore(src, drv)
    res = d["results"]
    assert dict((f[0], f[1]) for f in res["facts"])["Sensors"] == "1 camera, 1 lidar" and not res.get("notes")
    assert d["next_note"] is None and not d["meta_unread"]
    assert res["columns"] == ["Sensor", "Type", "Frames"] and res["items"][0]["cells"] == ["camera", "40"]
    assert [(n["stage"], n["params"]) for n in d["next"]] == [
        ("nurec", {"DATASET_S3": f"s3://gpu-bucket/{base}sequence/", "CAMERAS": CAM, "LIDAR": LIDAR}),
        ("autolabel", {"DATASET_S3": f"s3://gpu-bucket/{base}sequence/", "LIDAR_ID": LIDAR}),
    ]
    del gpu[base + "sequence/" + stores[-1][0]]
    app.cache.clear()
    d = app.drive_ncore(src, drv)
    assert d["next"] == [] and d["next_note"] == (
        "3 of 4 sequence files are in the artifacts bucket: NuRec and auto-labelling wait for all of them"
    )
    # a newer run without checks (converting or stopped): the page stays on the one before
    new = layout.new_run_id(ms=MS + 3 * 3600_000, rnd=3)
    gpu[layout.drive_prefix("ncore", src, drv, new) + "sequence/sequence.sha256"] = b"x"
    app.cache.clear()
    d = app.drive_ncore(src, drv)
    assert (d["run_id"], d["runs"], d["pending"], d["results"]["status"]["word"]) == (rid, 3, 1, "Checks passed")
    # the head names the newer run, not the Results notes
    assert d["pending_run"] == new and not d["results"].get("notes")
    only = layout.drive_prefix("ncore", src, "truckscenes-scene-0003-11", new)
    gpu[only + "sequence/sequence.sha256"] = b"x"
    d = app.drive_ncore(src, "truckscenes-scene-0003-11")
    assert (d["run_id"], d["results"]["status"]["word"]) == (new, "No checks.json")
    assert app.drive_ncore(src, "truckscenes-scene-0002-11") == {
        "source": src,
        "drive": "truckscenes-scene-0002-11",
        "confidential": False,
        "state": "none",
        "runs": 0,
    }
    with pytest.raises(ui.BadKey):
        app.drive_ncore("../x", drv)

    def denied(*a, **kw):
        raise ClientError("AccessDenied")

    fake.s3["gpu"].list_objects_v2 = denied
    app.cache.clear()
    d = app.drive_ncore(src, drv)
    assert (d["state"], d["error"], d["folder"]) == ("unknown", "AccessDenied", layout.drive_prefix("ncore", src, drv))


def test_an_imported_physicalai_av_drive_s_checks_page_is_confidential(monkeypatch):
    """Its check videos are the drive's frames: the tag holds in every state and when the rule cannot tell."""
    fake, src, drv = sample_aws(), "physicalai-av", "physicalai-av-0a1b2c3d4e5f"
    rid = layout.new_run_id(ms=MS + 3600_000, rnd=1)
    base = layout.drive_prefix("ncore", src, drv, rid)
    doc = {"verdict": "PASS", "sequence_id": "pai_0a1b2c3d", "sensors": {"cameras": [CAM], "lidars": [LIDAR]}}
    # the drive and the provider's sequence meta (adapter_physicalai_av.py)
    doc |= {"drive": drv, "sequence_meta": {"sequence_timestamp_interval_us": {"start": 1_000_000, "stop": 21_000_000}}}
    fake.s3["gpu"].objects[base + "checks/checks.json"] = json.dumps(doc).encode()
    app = ui.App(fake)
    d = app.drive_ncore(src, drv)
    assert (d["state"], d["confidential"]) == ("read", True)
    # no window block: the whole clip, of its meta's time range
    facts = {f[0]: f[1] for f in d["results"]["facts"]}
    assert (facts["Drive"], facts["Window"]) == (drv, "The whole sequence, 20.0 s")
    assert app.drive_ncore(src, "physicalai-av-ffffffffffff") == {
        "source": src,
        "drive": "physicalai-av-ffffffffffff",
        "confidential": True,
        "state": "none",
        "runs": 0,
    }

    def unsure(_):
        raise RuntimeError("no answer")

    monkeypatch.setattr(ui.lib_search.SRC, "confidential_source", unsure)
    assert app.drive_ncore("truckscenes", "truckscenes-scene-0002-11")["confidential"] is True

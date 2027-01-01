"""`pai data readiness <drive>`: the study steps that a drive supports, from its job records, and the next plan.

The rules copy the cameras and the frame size of scripts/own_scene.sh."""

import json
import re

import pytest
from click.testing import CliRunner

from aws_fakes import sample_aws
from helpers import CLI, ROOT, run_bash
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws, repo
from pipeline_cli.lib import readiness

SRC, DRIVE = "own", "dr-ready1"


@pytest.fixture
def fake(monkeypatch):
    aws = sample_aws()
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: aws)
    return aws


def _drive(fake, cameras: tuple[str, ...], small: tuple[str, ...] = (), full_rig: bool = False):
    """A PASS drive: a 10 s NCore run, a camera-only NuRec scene with 0 tracks, two windows (one captioned).
    full_rig: a vehicle box and a lidar that is not deskewed. small: 480x270 cameras."""
    L, rc = repo.layout(), repo.run_catalog()
    ext, nc, nr = (L.new_run_id(ms=1793354400000 + i * 60000, rnd=i) for i in (1, 2, 3))
    fake.s3["lake"].objects[L.drive_key(DRIVE)] = json.dumps({"drive_id": DRIVE, "source": SRC}).encode()
    point_time = {"field": "t", "unit": "ns", "relative_to": "header"} if full_rig else None
    rig = {
        "sensors": {
            **{c: {"type": "camera", "rate_hz": 30} for c in cameras},
            "lidar_top": {"type": "lidar", "deskewed": not full_rig, "point_time": point_time},
            "odom": {"type": "odometry"},
        },
        "poses": "odom",
        **({"vehicle_bbox": {"centroid": [1, 0, 1], "dim": [4, 2, 1.5]}} if full_rig else {}),
    }
    cal = {
        "sensors": {
            **{
                c: {"T_sensor_rig": [[1]], "intrinsics": {"resolution": [480, 270] if c in small else [1920, 1080]}}
                for c in cameras
            },
            "lidar_top": {"T_sensor_rig": [[1]]},
        }
    }
    checks = json.dumps(
        {
            "verdict": "PASS",
            "window": {"start_s": 0, "duration_s": 10, "poses_s": 9.9},
            "sensors": {c: {"written": 100} for c in cameras},
            "georeference": {"status": "ok"},
            "warnings": [],
        }
    ).encode()
    fake.s3["restricted"].objects.update(
        {
            L.extracted_record_key(SRC, DRIVE, ext, "verdict.json"): json.dumps(
                {"verdict": "PASS", "ncore_ready": True, "ncore_blockers": [], "warnings": []}
            ).encode(),
            L.extracted_record_key(SRC, DRIVE, ext, "rig.json"): json.dumps(rig).encode(),
            L.extracted_record_key(SRC, DRIVE, ext, "calibration.json"): json.dumps(cal).encode(),
            L.ncore_checks_key(SRC, DRIVE, nc): checks,
        }
    )
    copy = f"s3://gpu-bucket/{L.drive_prefix('ncore', SRC, DRIVE, nc)}sequence/"
    reg = rc.register_record(
        nr,
        stage="nurec",
        job="nurec",
        region="us-east-2",
        launcher="bin/run-gpu.sh",
        command="launch nurec",
        backend="ec2",
        wait_min=60,
        params={"DATASET_S3": copy},
    )
    fake.s3["lake"].objects[L.status_key("nurec", nr)] = json.dumps(
        {**rc.status_new(reg), "status": "succeeded"}
    ).encode()
    fake.s3["gpu"].objects.update(
        {
            L.ncore_checks_key(SRC, DRIVE, nc): checks,
            L.run_prefix("nurec", nr) + "run.json": json.dumps(
                {
                    "stage": "nurec",
                    "run_id": nr,
                    "status": "SUCCEEDED",
                    "params": {
                        "cameras": ",".join(cameras),
                        "lidar": "none",
                        "scene_tracks": "0",
                        "recon_quality": "measured",
                        "train_steps_state": "complete",
                    },
                }
            ).encode(),
        }
    )
    clips = L.clips_prefix(SRC, DRIVE)
    fake.s3["lake"].objects.update(
        {
            clips + "clip=000000/cam.mp4": b"v",
            clips + "clip=000000/cam.captions.json": _caption("cam", "pass"),
            clips + "clip=000001/cam.mp4": b"v",
        }
    )
    return nr


def _caption(camera: str, verdict: str) -> bytes:
    """caption.py's <camera>.captions.json: the caption on a pass, else the withheld record (stacks/layout.py)."""
    L = repo.layout()
    g = {"verdict": verdict, "framework_ref": "a" * 40, "guardrail1_rev": "b" * 40, "qwen3guard_rev": "c" * 40}
    entry = {"name": f"{camera}.mp4", "caption": "A wet road.", "text_guardrail": g}
    if verdict != "pass":
        entry.update(caption=None, withheld=L.TEXT_WITHHELD)
    return json.dumps({"schema_version": L.CAPTION_SCHEMA, "clips": [entry]}).encode()


def _readiness(drive: str, *extra) -> str:
    r = CliRunner().invoke(
        cli.root, ["data", "readiness", drive, "--region", "us-east-2", "--src-region", "us-east-2", *extra]
    )
    assert r.exit_code == 0, r.output
    return r.output


def _rows(*extra, drive=DRIVE):
    """({step: its text}, the whole output)."""
    out = _readiness(drive, *extra)
    rows = {
        line[2:].split("  ", 1)[0]: line.split("  ", 2)[-1].strip()
        for line in out.splitlines()
        if line.startswith("  ")
    }
    return rows, out


def test_readiness_names_the_steps_that_a_drive_does_not_support_and_the_next_plan(fake):
    nr = _drive(fake, ("front_cam",))
    rows, out = _rows()
    assert rows["closed loop"].startswith("no: no vehicle_bbox in the rig"), rows
    assert f"no camera named {readiness.FRONT}" in rows["closed loop"], rows
    assert rows["actors"] == (
        f"no: 0 tracks in the scene of nurec/{nr}: collision and obstacle checks will be NO_ACTORS"
    ), rows
    assert rows["nurec lidar"].startswith("limited: lidar_top is deskewed"), rows
    assert rows["map"].startswith("limited: georeference ok"), rows
    assert (
        rows["odd"] == "limited: 1 of 2 windows captioned: the ODD tags cover only those (a caption run captions "
        "the first [stages.captions] windows; --max-clips 0 captions every window)"
    ), rows
    assert rows["open loop"] == f"no: no {readiness.FRONT}: a bench sample needs its frames", rows
    assert out.splitlines()[-1] == (
        f"next: {CLI} map georef --scene-usdz LAST.usdz --supplier-map SUPPLIER.xodr --scene-map MAP.xodr"
    ), out


def test_a_drive_that_turns_too_little_is_limited_for_ncore(fake):
    _drive(fake, ("front_cam",))
    assert _rows()[0]["ncore"].startswith("yes: ")
    objects = fake.s3["restricted"].objects
    (key,) = [k for k in objects if k.endswith("/verdict.json")]
    objects[key] = json.dumps({**json.loads(objects[key]), "warnings": ["low_turning:7.6s"]}).encode()
    row = _rows()[0]["ncore"]
    assert row.startswith("limited: ") and row.endswith("low_turning:7.6s: the camera clocks are not checked"), row


def test_a_window_counts_as_captioned_only_with_a_caption_that_counts(fake, monkeypatch):
    """A withheld record is no caption (stacks/layout.py caption_text). The reads stop at CAPTION_READS."""
    from pipeline_cli.lib import sources

    _drive(fake, ("front_cam",))
    clips, lake = repo.layout().clips_prefix(SRC, DRIVE), fake.s3["lake"]
    lake.objects[clips + "clip=000001/cam.captions.json"] = _caption("cam", "blocked")
    read, get = [], lake.get_object
    monkeypatch.setattr(lake, "get_object", lambda **kw: read.append(kw["Key"]) or get(**kw))
    rows, _ = _rows()
    assert rows["odd"].startswith("limited: 1 of 2 windows captioned: "), rows
    assert sorted(k for k in read if k.endswith(".captions.json")) == [
        clips + "clip=000000/cam.captions.json",
        clips + "clip=000001/cam.captions.json",
    ]
    lake.objects[clips + "clip=000001/cam.captions.json"] = _caption("cam", "pass")
    assert _rows()[0]["odd"] == "yes: 2 of 2 windows captioned", rows
    # AccessDenied counts as no caption and does not stop the command
    from botocore.exceptions import ClientError

    def refuse(**kw):
        if kw["Key"] == clips + "clip=000001/cam.captions.json":
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "GetObject")
        return get(**kw)

    monkeypatch.setattr(lake, "get_object", refuse)
    assert _rows()[0]["odd"].startswith("limited: 1 of 2 windows captioned: ")
    monkeypatch.setattr(lake, "get_object", lambda **kw: read.append(kw["Key"]) or get(**kw))
    monkeypatch.setattr(sources, "CAPTION_READS", 1)
    read.clear()
    rows, _ = _rows()
    assert [k for k in read if k.endswith(".captions.json")] == [clips + "clip=000000/cam.captions.json"]
    assert rows["odd"].startswith("limited: 1 of 2 windows captioned (by the first 1 caption files): "), rows


def test_a_map_and_the_four_cameras_give_yes(fake, tmp_path):
    nr = _drive(fake, readiness.FOUR)
    fake.s3["gpu"].objects[f"datasets/maps/{DRIVE}/map.xodr"] = b"<OpenDRIVE/>"
    split = tmp_path / "split.csv"
    split.write_text(f"drive,set,scene\n{DRIVE},gold,nurec:{nr}\n")
    rows, _ = _rows("--split", str(split))
    assert rows["map"].startswith(f"yes: datasets/maps/{DRIVE}/map.xodr"), rows
    # no vehicle box: still no, but no word on the cameras
    assert rows["closed loop"] == (
        "no: no vehicle_bbox in the rig (AlpaSim refuses a scene from your drives without the ego "
        "box); flat ground (no lidar for a ground mesh)"
    ), rows
    assert rows["log-to-sim"].startswith("yes: "), rows
    # the Alpamayo 2 Edge rear cameras that the rig lacks get a uniform fill
    assert rows["open loop"].startswith("limited: ") and rows["open loop"].endswith(
        "uniform fill for camera_rear_left_70fov, camera_rear_right_70fov"
    ), rows
    assert rows["held out"].startswith("yes: the gold set of split.csv (seal "), rows


def test_a_small_cross_camera_and_a_camera_only_scene_limit_the_closed_loop(fake):
    nr = _drive(fake, readiness.FOUR, small=("camera_cross_left_120fov",), full_rig=True)
    rows, _ = _rows()
    assert rows["closed loop"] == (
        "limited: camera_cross_left_120fov is 480x270: the Alpamayo (1) and Alpamayo (1.5) drivers take 576x320 or "
        "more "
        f"(alpamayo1_5_1cam renders {readiness.FRONT} only); flat ground (the scene of nurec/{nr} is "
        "camera-only)"
    ), rows
    # no artifacts bucket in --region: unknown, not "no tracks"
    del fake.ssm.params["/pai-auto/artifacts/bucket"]
    rows, _ = _rows()
    assert rows["actors"] == "unknown: the artifacts bucket of us-east-2 cannot be read", rows


def _autolabel(fake, copy: str) -> str:
    """A succeeded auto-label run of the copy with 2 tracks. Returns its run ID."""
    L, rc = repo.layout(), repo.run_catalog()
    al = L.new_run_id(ms=1793354400000 + 4 * 60000, rnd=4)
    reg = rc.register_record(
        al,
        stage="autolabel",
        job="autolabel",
        region="us-east-2",
        launcher="bin/run-gpu.sh",
        command="launch autolabel",
        backend="ec2",
        wait_min=60,
        params={"DATASET_S3": copy},
    )
    fake.s3["lake"].objects[L.status_key("autolabel", al)] = json.dumps(
        {**rc.status_new(reg), "status": "succeeded"}
    ).encode()
    fake.s3["gpu"].objects[L.run_prefix("autolabel", al) + "manifest.json"] = json.dumps(
        {
            "input": {"source": "s3", "uri": copy.rstrip("/")},
            "counts": {"tracks": 2, "observations_by_class": {"automobile": 30, "person": 12}},
        }
    ).encode()
    return al


def _actors(drive: str) -> dict:
    return next(x for x in json.loads(_readiness(drive, "--json"))["rows"] if x["step"] == "actors")


def test_auto_label_tracks_in_no_scene_give_the_plan_that_puts_them_in(fake):
    """The plan uses the sequence that the auto-label run read (its manifest.json)."""
    nr = _drive(fake, ("front_cam",), full_rig=True)
    L = repo.layout()
    nc = L.new_run_id(ms=1793354400000 + 2 * 60000, rnd=2)
    copy = f"s3://gpu-bucket/{L.drive_prefix('ncore', SRC, DRIVE, nc)}sequence/"
    al = _autolabel(fake, copy)
    row = _actors(DRIVE)
    assert row["reason"].startswith(f"0 tracks in the scene of nurec/{nr} (2 tracks in autolabel/{al} "), row
    assert row["next"] == f"{CLI} launch nurec --dataset-s3 {copy} --autolabel-run autolabel/{al}", row


UNRECORDED = "the recording job reads recording uploads only; this drive is kind import"


def _import(fake, verdict: str = "PASS"):
    """A dataset import (no extraction) with an NCore copy in NVIDIA's form, in the artifacts bucket only."""
    L, uuid, src = repo.layout(), "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d", "physicalai-av"
    drive, run = f"physicalai-av-{uuid}", L.new_run_id(ms=1793354400000, rnd=7)
    fake.s3["lake"].objects[L.drive_key(drive)] = json.dumps(
        {"drive_id": drive, "source": src, "kind": "import"}
    ).encode()
    fake.s3["gpu"].objects[L.ncore_checks_key(src, drive, run)] = json.dumps(
        {
            "schema": "physical-ai/ncore-checks",
            "schema_version": 1,
            "verdict": verdict,
            "reasons": [] if verdict == "PASS" else ["read_back:ValueError"],
            "warnings": [],
            "drive": drive,
            "sequence_id": f"pai_{uuid}",
            "sensors": {"cameras": list(readiness.FOUR), "lidars": ["lidar_top_360fov"]},
        }
    ).encode()
    return L, src, drive, run


def test_a_physicalai_av_ncore_copy_in_nvidia_form_counts_without_a_run_or_window(fake):
    """The missing window and rig.json are unknown, not a refusal."""
    L, src, drive, run = _import(fake)
    rows, out = _rows(drive=drive)
    assert rows["ncore"].startswith(f"yes: NCore run {run} PASS: a copy in the artifacts bucket of us-east-2"), rows
    assert rows["open loop"] == f"unknown: the pose span of NCore run {run} (window.poses_s)", rows
    assert rows["closed loop"] == f"unknown: rig.json ({UNRECORDED})", rows
    copy = f"s3://gpu-bucket/{L.drive_prefix('ncore', src, drive, run)}sequence/"
    assert out.splitlines()[-1] == f"next: {CLI} launch nurec --dataset-s3 {copy} --cameras {','.join(readiness.FOUR)}"
    # The copy has its dataset's cuboids, and the runner refuses --autolabel-run on such a sequence: no plan
    al = _autolabel(fake, copy)
    row = _actors(drive)
    assert row["state"] == "unknown" and row["next"] is None, row
    assert row["reason"].endswith(f"; 2 tracks in autolabel/{al} (automobile,person)"), row


@pytest.mark.parametrize("count,kind", [(599, "import"), ({"written": 599, "outside": 0}, "video")])
def test_an_import_that_converted_its_sequence_has_its_cameras(fake, count, kind):
    """It lists each sensor with its frames. A data ncore run (recording_run) is not read this way."""
    L, src, drive, run = _import(fake)
    rec = json.loads(fake.s3["lake"].objects[L.drive_key(drive)])
    fake.s3["lake"].objects[L.drive_key(drive)] = json.dumps({**rec, "kind": kind}).encode()
    key = L.ncore_checks_key(src, drive, run)
    doc = json.loads(fake.s3["gpu"].objects[key])
    doc["sensors"] = {**dict.fromkeys(readiness.FOUR, count), "lidar_top_360fov": count, "camera_rear_tele_30fov": 0}
    fake.s3["gpu"].objects[key] = json.dumps(doc).encode()
    rows, _ = _rows(drive=drive)
    assert rows["open loop"] == f"unknown: the pose span of NCore run {run} (window.poses_s)", rows
    listed = lambda **kw: readiness._listed({"ncore": {"checks": {**doc, **kw}}}, "cameras")
    assert listed() == list(readiness.FOUR) and listed(recording_run="r1") is None


def test_an_import_without_a_pass_copy_names_the_copy_not_the_recording_job(fake):
    """No copy: an import of the camera clips only."""
    L, src, drive, run = _import(fake, verdict="FAIL")
    rows, _ = _rows(drive=drive)
    assert (
        rows["ncore"] == f"no: the NCore copy of run {run} in the artifacts bucket of us-east-2 is FAIL: "
        "read_back:ValueError"
    ), rows
    del fake.s3["gpu"].objects[L.ncore_checks_key(src, drive, run)]
    rows, out = _rows(drive=drive)
    assert (
        rows["ncore"] == f"no: no NCore copy in the artifacts bucket of us-east-2 and no recording verdict "
        f"({UNRECORDED})"
    ), rows
    assert rows["poses"] == f"unknown: the recording verdict ({UNRECORDED})", rows
    assert "data status" not in out, out


@pytest.mark.parametrize("rule", ["PASS", "ROUTE_SNAP", "CHECK_ERROR", None])
def test_the_map_of_the_newest_dataset_import_gives_the_map_row(fake, rule):
    """The AlpaSim launch checks the map again from the rollout start (scripts/own_scene.sh own_scene_map)."""
    L, src, drive, run = _import(fake)
    older = L.new_run_id(ms=1793354400000 - 60000, rnd=6)
    for rid, r in ((older, "ROUTE_SNAP" if rule == "PASS" else "PASS"), (run, rule)):
        fake.s3["gpu"].objects[L.map_xodr_key(src, drive, rid)] = b"<OpenDRIVE/>"
        if r is None:
            continue
        fake.s3["gpu"].objects[L.map_check_key(src, drive, rid)] = json.dumps(
            {
                "schema": "physical-ai/map-check",
                "verdict": "PASS" if r == "PASS" else "FAIL",
                "fails": [] if r == "PASS" else [{"rule": r, "text": "the map check found a fault"}],
                "warns": [],
            }
        ).encode()
    row = _rows(drive=drive)[0]["map"]
    imp, uri = f"the map.xodr of dataset-import/{run}", f"s3://gpu-bucket/{L.map_xodr_key(src, drive, run)}"
    expect = {
        "PASS": f"yes: {imp}, map check PASS: --scene-map {uri} ",
        "ROUTE_SNAP": f"no: {imp}, map check FAIL (ROUTE_SNAP) over the whole recording: the AlpaSim launch checks it "
        "again from the rollout start",
        "CHECK_ERROR": f"unknown: the map check of {imp} (it stopped: CHECK_ERROR; the AlpaSim launch checks "
        f"--scene-map {uri} again",
        None: f"unknown: the map check of {imp} (no map_check.json: the import writes it last",
    }[rule]
    assert row.startswith(expect), row


def test_the_driver_cameras_and_frame_size_are_those_of_own_scene_sh():
    out = run_bash(
        '. "$1"; echo "$OWN_FOUR_CAMERAS"; own_scene_driver_cameras alpamayo1_5_1cam; own_scene_min_hw alpamayo1_5',
        ROOT / "scripts/own_scene.sh",
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.splitlines()
    four, front, (h, w) = out[0].split(), out[1], out[2].split()
    assert (tuple(four), front, (int(w), int(h))) == (readiness.FOUR, readiness.FRONT, readiness.MIN_FRAME_WH)


def test_a_path_that_jumps_shows_in_the_poses_row_and_in_the_alpasim_plan_before_the_clean_span(fake, cli_calls):
    """checks.json's poses:jump and poses:foldback. No warning with --start-offset-us inside the clean span."""
    nr = _drive(fake, readiness.FOUR)
    L = repo.layout()
    path = {"clean": {"start_s": 6.5, "end_s": 9.9}, "start_offset_us": 6500000}
    warnings = ["poses:jump:2-3.5s", "poses:foldback:5s"]
    for where in ("restricted", "gpu"):
        for k, v in list(fake.s3[where].objects.items()):
            if k.endswith("checks.json") and "ncore" in k:
                fake.s3[where].objects[k] = json.dumps(
                    {**json.loads(v), "warnings": warnings, "pose_path": path}
                ).encode()
                copy = f"s3://gpu-bucket/{re.match(r'.+?/run_id=[^/]+/', k)[0]}sequence/"
    rows, _ = _rows()
    assert rows["poses"].startswith("limited: ") and "clean span 6.5-9.9 s" in rows["poses"], rows["poses"]
    key = L.run_prefix("nurec", nr) + "run.json"
    fake.s3["gpu"].objects[key] = json.dumps(
        {**json.loads(fake.s3["gpu"].objects[key]), "inputs": [{"name": "ncore", "uri": copy}]}
    ).encode()

    def plan(*extra):
        r = CliRunner().invoke(cli.root, ["launch", "alpasim", "--nurec-run", nr, "--region", "us-east-2", *extra])
        assert r.exit_code == 0, r.output
        return r.output

    out = plan()
    assert "WARNING: poses:foldback:5s: the path turns back on itself" in out, out
    assert "--start-offset-us 6500000" in out, out
    assert "WARNING: poses:" not in plan("--start-offset-us", "7000000")

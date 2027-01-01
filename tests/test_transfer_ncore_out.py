"""NCORE_OUT=1: scripts/transfer_ncore/ncore_from_mp4.py writes a Stage 5 output back into an NCore (V4) sequence.
Offline: the NCore SDK, ffprobe, ffmpeg and write_sequence are fakes."""

from __future__ import annotations

import io
import json
import sys

import numpy as np
import pytest

import cfn

ROOT = cfn.REPO_ROOT
sys.path.insert(0, str(ROOT / "scripts/transfer_ncore"))
import ncore_from_mp4 as F  # noqa: E402

CAM = "camera_front_wide_120fov"


def test_pad_box_inverts_the_encoder_scale_and_pad():
    # ncore_to_mp4.py: scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2
    assert F.content_box((1920, 1080), (1280, 720)) == (0, 0, 1280, 720)
    assert F.content_box((1920, 1200), (1280, 720)) == (64, 0, 1152, 720)  # 16:10, pillarboxed
    assert F.content_box((640, 480), (1280, 720)) == (160, 0, 960, 720)  # 4:3
    assert F.content_box((1280, 480), (1280, 720)) == (0, 120, 1280, 480)  # wide, letterboxed
    # the box scales with a scaled Transfer output (720p as 1280x704)
    assert F.crop_box((1920, 1200), (1280, 720), (1280, 720)) == (64, 0, 1216, 720)
    assert F.crop_box((640, 480), (1280, 720), (1280, 704)) == (160, 0, 1120, 704)
    with pytest.raises(F.Refused, match="mp4_size"):
        F.crop_box((640, 480), (1280, 720), (960, 720))  # another shape: cropped, not scaled


def test_frame_count_timestamps_and_pose_window():
    tl = {"fps": 16, "times_us": [0, 62_500, 125_000], "cameras": {CAM: [0, 2, 4]}, "width": 1280, "height": 720}
    assert F.frame_indices(tl, CAM) == [0, 2, 4]
    # a repeat is kept for keep_slots. A frame that goes back is refused
    assert F.frame_indices({**tl, "cameras": {CAM: [0, 2, 2]}}, CAM) == [0, 2, 2]
    with pytest.raises(F.Refused, match="slot 2 goes back to source frame 1"):
        F.frame_indices({**tl, "cameras": {CAM: [0, 2, 1]}}, CAM)
    with pytest.raises(F.Refused, match="timeline"):
        F.frame_indices({**tl, "cameras": {CAM: [0, 2]}}, CAM)
    F.check_frame_count(3, 3)
    with pytest.raises(F.Refused, match="frame_count:the mp4 has 2 frames, timeline.json 3"):
        F.check_frame_count(2, 3)
    source = [(1000 + 33_333 * i, 2000 + 33_333 * i) for i in range(6)]
    assert F.frame_times([0, 2, 4], source) == [source[0], source[2], source[4]]
    with pytest.raises(F.Refused):
        F.frame_times([0, 6], source)
    poses = [0, 100_000, 200_000, 300_000]
    assert F.pose_window(poses, 1000, 135_000) == (0, 2)  # the last pose before, the first pose after
    assert F.pose_window(poses, 100_000, 200_000) == (1, 2)  # poses on the edges are enough
    for first, last in ((-1, 50_000), (1000, 300_001)):
        with pytest.raises(F.Refused, match="do not cover"):
            F.pose_window(poses, first, last)


def test_a_slower_camera_keeps_each_recorded_frame_once_at_its_own_time():
    """Each recorded frame comes from the slot nearest its exposure end. A faster camera drops only the repeat in a
    gap. No exposure time is made up."""
    plan = F.ncore_plan
    ends = [33_000 + 100_000 * i for i in range(20)]  # 10 fps, 2 s
    tl = plan.plan_timeline({CAM: ends}, CAM, plan.SV_FPS, 0, 1.5)
    idx = F.frame_indices(tl, CAM)
    kept, dropped = F.keep_slots(tl["times_us"], idx, ends)
    assert [idx[k] for k in kept] == sorted(set(idx)) == list(range(len(set(idx))))
    assert len(kept) + len(dropped) == len(idx) == 24 and len(dropped) == 9
    for k in kept:  # the nearest of the slots that hold its frame
        same = [n for n in range(len(idx)) if idx[n] == idx[k]]
        assert abs(tl["times_us"][k] - ends[idx[k]]) == min(abs(tl["times_us"][n] - ends[idx[k]]) for n in same)
    # 17 fps with one dropped recorded frame: only the slot in the gap repeats a frame
    fast = [round(1e6 * i / 17) for i in range(34) if i != 20]
    tl = plan.plan_timeline({CAM: fast}, CAM, plan.SV_FPS, 0, 1.9)
    idx = F.frame_indices(tl, CAM)
    kept, dropped = F.keep_slots(tl["times_us"], idx, fast)
    assert len(dropped) == 1 and len({idx[k] for k in kept}) == len(kept)
    rate = F.frame_rate(tl, kept, dropped, [(e - 1000, e) for e in (fast[idx[k]] for k in kept)])
    assert rate["timeline_fps"] == 16 and rate["dropped"] == 1 and rate["written"] == len(kept)


def test_names_and_the_sample_check():
    assert F.out_sequence_id("d1_t160_d40", "real2real_snow") == "d1_t160_d40-real2real_snow"
    assert F.out_sequence_id("rec-0s-60s-x2.50", "p") == "rec-0s-60s-x2_50-p"  # no '.' in the ID
    stem = "own_front_wide_real2real_snow"
    ok = {
        "clip_id": "own_front_wide",
        "preset": "real2real_snow",
        "guardrail": "passed",
        "ok": True,
        "output": f"s3://b/runs/transfer/r/outputs/real2real_snow/{stem}.mp4",
        "verdict": "accept",
    }
    assert F.sample_errors({"samples": [ok]}, "real2real_snow", stem) == []
    for bad, why in (
        ({"guardrail": "blocked"}, "guardrail:blocked"),
        ({"ok": False, "error": "upload"}, "transfer:upload"),
        (
            {"verdict": "reject", "output": f"s3://b/runs/transfer/r/rejected/real2real_snow/{stem}.mp4"},
            "quality_gate:reject",
        ),
    ):
        assert F.sample_errors({"samples": [{**ok, **bad}]}, "real2real_snow", stem) == [why]
    assert F.sample_errors({"samples": []}, "real2real_snow", stem) == ["summary:0 samples for real2real_snow/" + stem]


BOX = {"centroid": [1.4, 0.0, 0.75], "dim": [4.8, 1.9, 1.5], "rot": [0.0, 0.0, 0.0]}


@pytest.fixture
def fake_convert(monkeypatch, tmp_path):
    """convert() with a 1920x1200 source camera, a 1280x704 Transfer output and write_sequence recorded."""
    from PIL import Image
    import ncore_write

    n = 4
    frames_us = [(10_000 + 50_000 * i, 12_000 + 50_000 * i) for i in range(2 * n)]  # 20 Hz camera
    rig_us = [i * 40_000 for i in range(20)]
    T = np.repeat(np.eye(4)[None], len(rig_us), 0)
    T[:, 0, 3] = np.arange(len(rig_us))  # x = pose number
    params, mask, T_wg = object(), Image.new("L", (1920, 1200), 255), np.eye(4)
    monkeypatch.setattr(
        F,
        "read_source",
        lambda d, c: {
            "sequence_id": "own_t160_d40",
            "params": params,
            "resolution": (1920, 1200),
            "frames_us": frames_us,
            "rig_us": rig_us,
            "T_rig_world": T,
            "T_camera_rig": np.eye(4),
            "T_world_global": T_wg,
            "mask": mask,
            "generic_meta": {"vehicle-bbox": BOX, "project": {"rig_origin": "rear-axle"}},
        },
    )
    monkeypatch.setattr(F, "probe", lambda mp4: {"width": 1280, "height": 704, "frames": n})
    monkeypatch.setattr(F, "decode_frames", lambda mp4, w, h: (np.full((h, w, 3), 40 * i, np.uint8) for i in range(n)))
    monkeypatch.setattr(F, "read_back", lambda *a: [])
    calls = []

    def write_sequence(
        out_dir, seq_id, rig_t_us, T_rig_world, static, cameras, lidars, masks, meta, T_world_global=None
    ):
        ((cid, (intr, it)),) = cameras.items()
        got = [(Image.open(io.BytesIO(data)).size, fmt, s, e) for data, fmt, s, e in it]
        calls.append(
            {
                "seq": seq_id,
                "rig_t_us": list(rig_t_us),
                "x": list(T_rig_world[:, 0, 3]),
                "cid": cid,
                "intr": intr,
                "frames": got,
                "lidars": lidars,
                "mask": masks[cid],
                "meta": meta,
                "T_wg": T_world_global,
            }
        )
        paths = [out_dir / f"{seq_id}.ncore4.zarr.itar", out_dir / f"{seq_id}.ncore4-{cid}.zarr.itar"]
        return {"paths": paths, "meta": {}, "counts": {cid: {"written": len(got), "outside": 0}}}

    monkeypatch.setattr(ncore_write, "write_sequence", write_sequence)
    stem = "own_front_wide_real2real_snow"
    timeline = {
        "fps": 16,
        "start_s": 160,
        "times_us": [0] * n,
        "cameras": {CAM: [1, 3, 4, 6]},
        "width": 1280,
        "height": 720,
    }
    summary = {
        "samples": [
            {
                "clip_id": "own_front_wide",
                "preset": "real2real_snow",
                "guardrail": "passed",
                "ok": True,
                "output": f"s3://b/runs/transfer/r1/outputs/real2real_snow/{stem}.mp4",
            }
        ]
    }
    mp4 = tmp_path / "out.mp4"
    mp4.write_bytes(b"mp4")
    files = {"timeline": tmp_path / "timeline.json", "summary": tmp_path / "summary.json"}
    files["timeline"].write_text(json.dumps(timeline))
    files["summary"].write_text(json.dumps(summary))

    args = ["convert", "--ncore-dir", str(tmp_path), "--timeline", str(files["timeline"]), "--camera", CAM]
    args += ["--mp4", str(mp4), "--summary", str(files["summary"]), "--preset", "real2real_snow", "--stem", stem]
    args += ["--transfer-run", "r1", "--ncore-s3", "s3://b/datasets/own/"]

    def run(out_dir):
        return F.main([*args, "--out-dir", str(out_dir)])

    return run, calls, files, {"frames_us": frames_us, "rig_us": rig_us, "params": params, "mask": mask, "T_wg": T_wg}


def test_convert_keeps_the_source_world_camera_and_exposure_times(fake_convert, tmp_path):
    """The rig poses are cut to the window that covers the frames. A PASS checks.json lists the three files and the
    window."""
    run, calls, _, src = fake_convert
    assert run(tmp_path / "seq") == 0
    (c,) = calls
    assert c["seq"] == "own_t160_d40-real2real_snow" and c["cid"] == CAM and c["lidars"] == {}
    # frames 1..6 expose 60_000..312_000 us: poses from 40_000 (the last before) to 320_000 (the first after)
    assert c["rig_t_us"] == src["rig_us"][1:9] and c["x"] == list(range(1, 9))
    assert c["intr"] is src["params"] and c["mask"] is src["mask"] and c["T_wg"] is src["T_wg"]
    assert c["frames"] == [((1920, 1200), "jpeg", *src["frames_us"][i]) for i in (1, 3, 4, 6)]
    assert c["meta"]["source"] == {"ncore_s3": "s3://b/datasets/own/", "sequence_id": "own_t160_d40", "camera": CAM}
    assert c["meta"]["transfer"]["run"] == "r1" and len(c["meta"]["transfer"]["mp4_sha256"]) == 64
    # generic_meta_data carries over: NuRec writes vehicle-bbox as rig_bbox, AlpaSim's ego box
    assert c["meta"]["vehicle-bbox"] == BOX and c["meta"]["project"] == {"rig_origin": "rear-axle"}
    doc = json.loads((tmp_path / "seq/checks.json").read_text())
    assert doc["verdict"] == "PASS" and doc["files"] == F.sequence_files("own_t160_d40-real2real_snow", CAM)
    assert doc["crop"] == [64, 0, 1216, 704] and doc["nurec"] == {"CAMERAS": CAM, "LIDAR": "none"}
    assert doc["window"]["first_rig_pose_us"] == 40_000 and doc["window"]["shift_us"] == 40_000


def test_convert_writes_a_repeated_frame_once_and_says_so(fake_convert, tmp_path, capsys):
    """The frame comes from the slot nearest its exposure end. checks.json frame_rate and the runners' line say what
    was dropped."""
    run, calls, files, src = fake_convert
    timeline = json.loads(files["timeline"].read_text())
    end1 = src["frames_us"][1][1]
    timeline.update(cameras={CAM: [1, 1, 3, 4]}, times_us=[end1 - 30_000, end1 + 5_000, 0, 0])
    files["timeline"].write_text(json.dumps(timeline))
    assert run(tmp_path / "seq") == 0
    (c,) = calls
    assert c["frames"] == [((1920, 1200), "jpeg", *src["frames_us"][i]) for i in (1, 3, 4)]
    assert c["meta"]["transfer"]["slots"] == 4 and c["meta"]["transfer"]["frames"] == 3
    doc = json.loads((tmp_path / "seq/checks.json").read_text())
    rate = doc["frame_rate"]
    assert doc["verdict"] == "PASS" and doc["frames"] == 3
    assert (rate["timeline_fps"], rate["slots"], rate["written"], rate["dropped"], rate["dropped_slots"]) == (
        16,
        4,
        3,
        1,
        [0],
    )
    capsys.readouterr()  # convert's own output
    assert F.main(["frame-rate", "--checks", str(tmp_path / "seq/checks.json"), "--short"]) == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith("timeline 16 fps, camera ") and line.endswith("3 of 4 generated frames written, 1 dropped")
    assert F.main(["frame-rate", "--checks", str(tmp_path / "seq/checks.json")]) == 0
    assert "frame rate: Cosmos runs at 16 fps" in capsys.readouterr().out


def test_the_launch_plan_states_the_forced_frame_rate():
    """--ncore-out says before the start that repeats on the fixed Transfer timeline are dropped. Other launches say
    nothing."""
    from pipeline_cli.lib import launch as lib

    for stage in ("transfer", "cosmos3-transfer"):
        note = lib.ncore_out_note(stage, {"NCORE_OUT": "1"})
        assert note and f"{F.ncore_plan.SV_FPS} fps" in note and "drops the repeats" in note, note
        assert lib.ncore_out_note(stage, {}) is None
    assert lib.ncore_out_note("nurec", {"NCORE_OUT": "1"}) is None


def test_convert_refuses_another_frame_count_and_writes_nothing(fake_convert, monkeypatch, tmp_path):
    run, calls, files, _ = fake_convert
    monkeypatch.setattr(F, "probe", lambda mp4: {"width": 1280, "height": 704, "frames": 5})
    assert run(tmp_path / "seq") == 1 and calls == []
    doc = json.loads((tmp_path / "seq/checks.json").read_text())
    assert doc["verdict"] == "FAIL" and doc["reasons"] == ["frame_count:the mp4 has 5 frames, timeline.json 4"]
    # a rejected or blocked sample is not converted either
    summary = json.loads(files["summary"].read_text())
    summary["samples"][0]["guardrail"] = "blocked"
    files["summary"].write_text(json.dumps(summary))
    assert run(tmp_path / "seq2") == 1 and calls == []
    assert json.loads((tmp_path / "seq2/checks.json").read_text())["reasons"] == ["guardrail:blocked"]


def test_sync_plan_copies_only_a_pass_sequences_three_files(tmp_path, capsys):
    """`data sync-ncore` copies into datasets/ncore/<seq>/<run>/. Any other schema, verdict, place or file list is
    refused."""
    seq, stem = "own_t160_d40-real2real_snow", "own_front_wide_real2real_snow"
    doc = {
        "schema": F.CHECKS_SCHEMA,
        "verdict": "PASS",
        "transfer_run": "i-0abc",
        "preset": "real2real_snow",
        "stem": stem,
        "camera": CAM,
        "sequence_id": seq,
        "files": F.sequence_files(seq, CAM),
        "window": {"first_rig_pose_us": 160_040_000, "shift_us": 160_000_000},
    }

    def plan(d, run="i-0abc", preset="real2real_snow", s=stem):
        (tmp_path / "checks.json").write_text(json.dumps(d))
        args = ["--checks", str(tmp_path / "checks.json"), "--transfer-run", run, "--preset", preset, "--stem", s]
        code = F.main(["sync-plan", *args, "--gpu-bucket", "gpu-bucket"])
        return code, capsys.readouterr().out.splitlines()

    code, lines = plan(doc)
    assert code == 0 and lines == [
        *(f"copy {f}" for f in F.sequence_files(seq, CAM)),
        f"DATASET_S3=s3://gpu-bucket/datasets/ncore/{seq}/i-0abc/",
        f"CAMERAS={CAM}",
        "LIDAR=none",
        "FIRST_RIG_POSE_US=160040000",
        "SHIFT_US=160000000",
    ]
    for bad, args in (
        ({**doc, "verdict": "FAIL"}, {}),
        (doc, {"run": "i-0other"}),
        (doc, {"preset": "real2real_rain"}),
        (doc, {"s": "other"}),
        ({**doc, "files": [*doc["files"], "checks.json"]}, {}),
        ({**doc, "sequence_id": "../x-real2real_snow"}, {}),
        ({**doc, "camera": "../camera_x"}, {}),
        ({**doc, "schema": "other/transfer-ncore-checks"}, {}),
        (doc, {"run": "../i-0abc"}),
    ):
        code, lines = plan(bad, **args)
        assert code == 1 and lines == [], (bad, args)

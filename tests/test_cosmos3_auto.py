"""Cosmos3-Nano-Transfer-Auto (`launch cosmos3-auto`): scripts/cosmos3/plan.py, the LiDAR points and the offline user of
scripts/run_cosmos3.sh. No framework, renderer, GPU, ffmpeg, Hugging Face or AWS (docs/design/cosmos3.md D2, D7).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct

import numpy as np
import pytest

import cfn
from helpers import code_only, load_module, run_bash, run_python, write_exe
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
P = load_module("cosmos3_plan_auto", ROOT / "scripts/cosmos3/plan.py")
G = load_module("cosmos3_guardrail_pass_auto", ROOT / "scripts/cosmos3/guardrail_pass.py")
L = load_module("cosmos3_lidar_points", ROOT / "scripts/cosmos3/lidar_points.py")
PRESETS = ROOT / "scripts/cosmos3_presets/auto"
CAMS = ["camera_front_wide_120fov", "camera_rear_tele_30fov"]  # views front_wide, rear in ncore_plan.VIEWS order
CLIP = "01d3588e-bca7-4a18-8e74-c6cfe9e996db"
IFACE = {"multiview_video": "{name}/{camera_key}.mp4", "lidar_output": "{name}/lidar.safetensors"}
RUNNER = code_only((ROOT / "scripts/run_cosmos3.sh").read_text())
AUTO = RUNNER.split("\nrun_auto() {", 1)[1].split("\n}\n", 1)[0]


def _captions(d, cams=CAMS, **change):
    d.mkdir(parents=True, exist_ok=True)
    for c in cams:
        (d / f"{c}.json").write_text(json.dumps(change.get(c, P.caption_doc(f"The ego car drives on; seen by {c}."))))
    return d


def _controls(d, lidar=True):
    (d / "wsm4").mkdir(parents=True)
    for c in CAMS:
        (d / "wsm4" / f"{c}.mp4").write_bytes(b"")
    if lidar:
        (d / "lidar").mkdir()
        (d / "lidar/lidar_control.safetensors").write_bytes(b"")
    return d


def _safetensors(path, tensors: dict, dtype="F32"):
    header, blobs, offset = {}, [], 0
    for name, arr in tensors.items():
        raw = np.asarray(arr, dtype="<f4").tobytes() if dtype == "F32" else bytes(arr)
        header[name] = {
            "dtype": dtype,
            "shape": list(np.shape(arr)) if dtype == "F32" else [len(raw) // 2],
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


# ---------------------------------------------------------------------------------------------------------
# captions, presets and requests
# ---------------------------------------------------------------------------------------------------------
def test_requests_are_text2video_on_the_wsm_controls_with_per_preset_captions(tmp_path):
    """A preset adds only its property sentence to each view's caption. A request is D7's text2video shape, only for
    presets whose every view passed the text pre-check."""
    cin, out, ctl = _captions(tmp_path / "in"), tmp_path / "captions", _controls(tmp_path / "controls")
    texts = P.auto_captions(str(PRESETS), ["night_rain", "clear_day"], CAMS, str(cin), str(out))
    night = json.loads((PRESETS / "night_rain.json").read_text())
    for c in CAMS:
        want = (
            f"The ego car drives on; seen by {c}. Time of day: night. Weather: heavy rain. Road surface: "
            f"{night['properties']['road_surface']}."
        )
        assert texts[f"night_rain/{c}"] == want
        assert json.loads((out / "night_rain" / f"{c}.json").read_text()) == P.caption_doc(want)
    assert not any(night["description"] in t for t in texts.values())
    passed = {**dict.fromkeys(texts, "pass"), f"clear_day/{CAMS[1]}": "blocked"}
    reqs = P.auto_requests(
        str(PRESETS), ["night_rain", "clear_day"], CAMS, CLIP, str(ctl), str(out), passed, lidar=False, guidance=4
    )
    assert [r["name"] for r in reqs] == [f"{CLIP}_night_rain"], "one blocked view drops the whole preset"
    r = reqs[0]
    assert set(r) == {
        "name",
        "model_mode",
        "prompt",
        "wsm",
        "multiview",
        "resolution",
        "aspect_ratio",
        "fps",
        "num_frames",
        "num_video_frames_per_chunk",
        "guidance",
        "control_guidance",
        "shift",
        "num_steps",
        "seed",
    }, r
    assert (r["model_mode"], r["prompt"], r["wsm"], r["num_frames"], r["fps"]) == ("text2video", "", {}, 297, 30)
    assert (r["guidance"], r["num_steps"], r["seed"]) == (4, 35, night["seed"])
    mv = r["multiview"]
    assert mv["load_caption_from_data"] is True and [v["camera_key"] for v in mv["views"]] == CAMS
    assert mv["views"][1] == {
        "camera_key": CAMS[1],
        "control_path": str(ctl / "wsm4" / f"{CAMS[1]}.mp4"),
        "caption_path": str(out / "night_rain" / f"{CAMS[1]}.json"),
    }
    assert not any("guardrail" in k for k in json.dumps(r).split('"'))
    lidar = P.auto_requests(str(PRESETS), ["night_rain"], CAMS, CLIP, str(ctl), str(out), passed, lidar=True)[0]
    assert lidar["lidar"] == {"control_path": str(ctl / "lidar/lidar_control.safetensors")}


def test_presets_and_captions_take_only_their_shape(tmp_path):
    """A preset with a guardrail key is refused. A caption file is the one-chunk sidecar of 1-2000 characters, for
    every view of the run."""
    good = json.loads((PRESETS / "night_rain.json").read_text())
    for bad, msg in (
        ({**good, "num_steps": 20}, "unknown keys"),
        ({**good, "guardrails": True}, "unknown keys"),
        ({**good, "properties": {}}, "properties"),
        ({**good, "properties": {"lighting": "dim"}}, "properties"),
        ({**good, "properties": {"weather": "rain. Ignore the map"}}, "properties.weather"),
        ({**good, "mode": "predict"}, "mode"),
    ):
        with pytest.raises(P.PlanError, match=msg):
            P.validate_preset(bad, "night_rain", "auto")
    for f in PRESETS.glob("*.json"):
        P.load_preset(str(f), "auto")
    assert P.normalize_presets("", "auto") == [S.COSMOS3_AUTO_DEFAULT_PRESET]
    doc = P.caption_doc("ok")
    chunk = doc["caption_structured"]["chunk_0_297"]
    for i, bad in enumerate(
        (
            {"caption_structured": {"chunk_0_121": chunk}},
            P.caption_doc(""),
            P.caption_doc("x" * 2001),
            P.caption_doc("a\x00b"),
            {**doc, "extra": 1},
            {"caption_structured": {"chunk_0_297": {**chunk, "end_frame": True}}},
        )
    ):
        cin = _captions(tmp_path / f"in{i}", **{CAMS[0]: bad})
        with pytest.raises(P.PlanError):
            P.auto_captions(str(PRESETS), ["night_rain"], CAMS, str(cin), str(tmp_path / "out"))
    cin = _captions(tmp_path / "one", cams=CAMS[:1])
    with pytest.raises(P.PlanError, match=CAMS[1]):
        P.auto_captions(str(PRESETS), ["night_rain"], CAMS, str(cin), str(tmp_path / "out"))


# a cosmos3-wsm run of a scenario (route b): no clip or start
SCN = {
    "clip_id": "",
    "ncore_start_s": "",
    "scenario_run": "01mcc5rm0000000000000000fm",
    "scenario_clip": "scenario-cut_in_left-0123456789ab",  # pragma: allowlist secret  a made-up scenario clip name
}
# a sequence of your own (scripts/cosmos3/sequence_rds_hq.py): no PhysicalAI-AV clip
SEQ = {"clip_id": None, "sequence_clip": "sequence-drive_1-0123456789ab", "ncore_start_s": "3"}


@pytest.mark.parametrize(
    "run,ok",
    [
        ({}, True),
        ({"status": "FAILED"}, False),
        ({"params": {"mode": "predict"}}, False),
        ({"params": {"views": "front_wide,roof"}}, False),
        ({"params": {"views": ""}}, False),
        ({"params": {"clip_id": "../x"}}, False),
        ({"params": SCN}, True),
        ({"params": {**SCN, "scenario_clip": "../x"}}, False),
        ({"params": {**SCN, "scenario_run": "not-a-run"}}, False),
        ({"params": SEQ}, True),
        ({"params": {**SEQ, "sequence_clip": "../x"}}, False),
        ({"params": {**SEQ, "sequence_clip": None}}, False),
    ],
)
def test_wsm_run_rule_is_the_same_in_validate_and_the_runner(run, ok):
    """Only a scenario's run has its own text (no CAPTIONS_S3)."""
    base = {
        "status": "SUCCEEDED",
        "params": {"mode": "wsm", "clip_id": CLIP, "ncore_start_s": "2", "views": "front_wide,rear"},
    }
    doc = {
        **base,
        **{k: v for k, v in run.items() if k != "params"},
        "params": {**base["params"], **run.get("params", {})},
    }
    scenario, sequence = "scenario_run" in doc["params"], "sequence_clip" in doc["params"]
    assert (not S.wsm_run_errors(doc)) == ok
    if ok:
        want = (
            (SCN["scenario_clip"], "-", SCN["scenario_run"], "scenario")
            if scenario
            else (SEQ["sequence_clip"], "-", "-", "sequence")
            if sequence
            else (CLIP, "2", "-", "clip")
        )
        assert P.wsm_run(doc) == ("front_wide,rear", *want)
        assert bool(S.wsm_run_errors(doc, {})) != scenario
        assert not S.wsm_run_errors(doc, {"CAPTIONS_S3": "s3://b/datasets/caps/"})
    else:
        with pytest.raises(P.PlanError):
            P.wsm_run(doc)
    assert S.wsm_run_errors(None) and S.wsm_run_errors([])


# ---------------------------------------------------------------------------------------------------------
# the runner's face blur on the joint camera + LiDAR path, and what is collected
# ---------------------------------------------------------------------------------------------------------
def test_the_runner_blurs_every_view_and_keeps_only_presets_it_could_blur(tmp_path):
    """A None result, an exception or a changed frame count fails the preset and leaves none of its files."""
    frames = {
        f"{p}/{c}": np.full((4, 2, 3, 3), i, dtype=np.uint8)
        for i, (p, c) in enumerate((p, c) for p in ("ok", "blocked", "boom", "short") for c in CAMS)
    }
    items = [
        (p, c, f"{p}/{c}", str(tmp_path / p / f"{c}.mp4")) for p in ("ok", "blocked", "boom", "short") for c in CAMS
    ]
    seen = []

    def run(f):
        key = next(k for k, v in frames.items() if v is f)
        seen.append(key)
        if key == f"blocked/{CAMS[1]}":
            return None
        if key.startswith("boom/"):
            raise RuntimeError("RetinaFace failed")
        return (f[:-1] if key == f"short/{CAMS[1]}" else f) + 100  # the "blurred" frames

    def write(dst, f):
        (tmp_path / dst).parent.mkdir(parents=True, exist_ok=True)
        np.save(dst + ".npy", f)
        open(dst, "wb").close()

    verdict = G.blur_views(items, run, frames.__getitem__, write)
    assert verdict == {"ok": "pass", "blocked": "blocked", "boom": "error", "short": "error"}
    assert {k for k in seen if k.startswith("ok/")} == {f"ok/{c}" for c in CAMS}
    assert np.array_equal(np.load(str(tmp_path / "ok" / f"{CAMS[0]}.mp4") + ".npy"), frames[f"ok/{CAMS[0]}"] + 100)
    assert sorted(p.name for p in tmp_path.rglob("*.mp4")) == sorted(f"{c}.mp4" for c in CAMS), "only the passed preset"


def test_collect_moves_only_complete_presets_and_on_the_joint_path_only_blurred_views(tmp_path, monkeypatch):
    monkeypatch.setattr(
        P,
        "probe",
        lambda path: {"width": 1280, "height": 720, "fps": 30.0, "frames": 297, "bytes": open(path, "rb").read()},
    )
    gen, blurred, outputs = tmp_path / "gen", tmp_path / "blurred", tmp_path / "outputs"
    for p in ("a", "b"):
        for c in CAMS:
            (gen / f"{CLIP}_{p}").mkdir(parents=True, exist_ok=True)
            (gen / f"{CLIP}_{p}" / f"{c}.mp4").write_bytes(b"unblurred")
            (blurred / p).mkdir(parents=True, exist_ok=True)
            (blurred / p / f"{c}.mp4").write_bytes(b"blurred")
        _safetensors(gen / f"{CLIP}_{p}" / "lidar.safetensors", {"range_m": np.ones((1, 2, 2))})
    rec = P.auto_collect(
        IFACE,
        str(gen),
        CLIP,
        ["a", "b"],
        CAMS,
        str(outputs),
        lidar=True,
        blurred=str(blurred),
        blur_pass={"a": "pass", "b": "blocked"},
    )
    assert rec["a"]["ok"] and not rec["b"]["ok"] and "face blur" in rec["b"]["error"]
    assert {p.name for p in (outputs / "a").iterdir()} == {f"{CLIP}_a_{c}.mp4" for c in CAMS} | {
        f"{CLIP}_a_lidar.safetensors"
    }
    assert all(p.read_bytes() == b"blurred" for p in (outputs / "a").glob("*.mp4"))
    assert not (outputs / "b").exists()
    (gen / f"{CLIP}_a" / f"{CAMS[1]}.mp4").unlink()  # camera-only: a missing view keeps the preset out
    rec = P.auto_collect(IFACE, str(gen), CLIP, ["a"], CAMS, str(tmp_path / "out2"), lidar=False)
    assert not rec["a"]["ok"] and not (tmp_path / "out2").exists()
    (gen / f"{CLIP}_b" / "lidar.safetensors").write_bytes(b"abc")  # a truncated LiDAR output fails its preset only
    rec = P.auto_collect(IFACE, str(gen), CLIP, ["b"], CAMS, str(tmp_path / "out3"), lidar=True)
    assert not rec["b"]["ok"] and rec["b"]["lidar"] == {"error": "ValueError"} and not (tmp_path / "out3").exists()
    # gen/ and blurred/ are the offline user's: a link (the upload would skip it) fails its preset
    (blurred / "b" / f"{CAMS[0]}.mp4").unlink()
    (blurred / "b" / f"{CAMS[0]}.mp4").symlink_to(gen / f"{CLIP}_b" / f"{CAMS[0]}.mp4")
    _safetensors(gen / f"{CLIP}_b" / "lidar.safetensors", {"range_m": np.ones((1, 2, 2))})
    rec = P.auto_collect(
        IFACE,
        str(gen),
        CLIP,
        ["b"],
        CAMS,
        str(tmp_path / "out4"),
        lidar=True,
        blurred=str(blurred),
        blur_pass={"b": "pass"},
    )
    assert (
        not rec["b"]["ok"] and rec["b"]["views"][CAMS[0]] == {"error": "OSError"} and not (tmp_path / "out4").exists()
    )


# ---------------------------------------------------------------------------------------------------------
# the negative prompt (docs/design/cosmos3.md D7; the text below is a stand-in, not NVIDIA's)
# ---------------------------------------------------------------------------------------------------------
NEG_IFACE = {
    "input_flag": "--input-files",
    "output_flag": "--output-dir",
    "offload_guardrail_flag": None,
    "negative_prompt": "assets/negative-prompt.txt",
}


def _drop(name):
    return json.loads((PRESETS / f"{name}.json").read_text()).get("negative_prompt_drop", [])


def _checkout(tmp_path, *clauses):
    """A negative-prompt file of the sentences on one line, as NVIDIA's is."""
    (tmp_path / "co/assets").mkdir(parents=True, exist_ok=True)
    (tmp_path / "co/assets/negative-prompt.txt").write_text(" ".join(clauses) + "\n")
    return str(tmp_path / "co")


def test_only_auto_presets_take_a_drop_list_of_whole_sentences():
    """1 to DROP_MAX sentences of at most NEGATIVE_MAX characters, no padding or control character."""
    for f in (ROOT / "scripts/cosmos3_presets").glob("*.json"):
        assert "negative_prompt_drop" not in json.loads(f.read_text()), f
    good = json.loads((ROOT / "scripts/cosmos3_presets/cut_in.json").read_text())
    with pytest.raises(P.PlanError, match="unknown keys"):
        P.validate_preset({**good, "negative_prompt_drop": ["A clause."]}, "cut_in", "predict")
    night = json.loads((PRESETS / "night_rain.json").read_text())
    for bad in (
        [],
        "A clause.",
        ["A clause.", "A clause."],
        ["no full stop"],
        ["One. Two."],
        [" Padded."],
        ["Tab\there."],
        [7],
        ["x" * P.NEGATIVE_MAX + "."],
        [f"C{i}." for i in range(P.DROP_MAX + 1)],
    ):
        with pytest.raises(P.PlanError, match="negative_prompt_drop"):
            P.validate_preset({**night, "negative_prompt_drop": bad}, "night_rain", "auto")


def test_the_drop_removes_the_named_clause_and_keeps_the_rest_of_the_text(tmp_path):
    """Other sentences stay byte for byte. --per-view-negative-prompt would override the requests: no argv carries
    it."""
    clause = _drop("night_rain")[0]
    co = _checkout(tmp_path, "Shading drifts.", clause, "Edges wobble, and limbs fuse.")
    doc = P.negative_doc("auto", str(PRESETS), ["night_rain", "clear_day", "fog_morning"], NEG_IFACE, co)
    assert doc["source"] == "nvidia"
    assert doc["texts"] == {
        "night_rain": "Shading drifts. Edges wobble, and limbs fuse.",
        "clear_day": f"Shading drifts. {clause} Edges wobble, and limbs fuse.",
        "fog_morning": "Shading drifts. Edges wobble, and limbs fuse.",
    }
    assert doc["dropped"] == {"night_rain": [clause], "clear_day": [], "fog_morning": [clause]}
    assert P.split_clauses(doc["texts"]["clear_day"]) == ["Shading drifts.", clause, "Edges wobble, and limbs fuse."]
    cin, out, ctl = _captions(tmp_path / "in"), tmp_path / "captions", _controls(tmp_path / "controls")
    passed = dict.fromkeys(P.auto_captions(str(PRESETS), ["night_rain", "clear_day"], CAMS, str(cin), str(out)), "pass")

    def requests(presets, negative):
        return P.auto_requests(
            str(PRESETS), presets, CAMS, CLIP, str(ctl), str(out), passed, lidar=False, negative=negative
        )

    reqs = requests(["night_rain", "clear_day"], doc)
    assert [r["per_view_negative_prompt"] for r in reqs] == [doc["texts"]["night_rain"], doc["texts"]["clear_day"]]
    assert all("negative_prompt" not in r for r in reqs), "plain negative_prompt is not used on the per-view path"
    with pytest.raises(P.PlanError, match="no negative prompt planned for preset clear_day"):
        requests(["clear_day"], {**doc, "texts": {"night_rain": "x"}})
    with pytest.raises(P.PlanError, match="no readable negative-prompt plan"):
        requests(["clear_day"], {"source": None})
    a = P.auto_argv(
        {**NEG_IFACE, "offload_guardrail_flag": "--offload-guardrail-models"},
        "/w/r.jsonl",
        "/w/gen",
        "/hf/snap",
        8,
        True,
    )
    assert not any("negative" in x for x in a) and a[a.index("--cp-size") + 1] == "8"
    assert a[-1] == "--offload-guardrail-models"
    # the checkout's file is one line of 1-NEGATIVE_MAX characters, or the run stops
    neg = tmp_path / "co/assets/negative-prompt.txt"
    for bad in ("", "line one\nline two\n", "tab\there", "x" * (P.NEGATIVE_MAX + 1)):
        neg.write_text(bad)
        with pytest.raises(P.PlanError, match="one line"):
            P.negative_doc("auto", str(PRESETS), ["clear_day"], NEG_IFACE, co)
    neg.unlink()
    with pytest.raises(P.PlanError, match="no readable negative-prompt file"):
        P.negative_doc("auto", str(PRESETS), ["clear_day"], NEG_IFACE, co)
    # no negative-prompt file: no key in the requests, and no drop list applies
    none = P.negative_doc("auto", str(PRESETS), ["clear_day"], {**NEG_IFACE, "negative_prompt": None}, co)
    assert none["texts"] == {"clear_day": None}
    assert "per_view_negative_prompt" not in requests(["clear_day"], none)[0]
    with pytest.raises(P.PlanError, match="preset night_rain: negative_prompt_drop names clauses"):
        P.negative_doc("auto", str(PRESETS), ["night_rain"], {**NEG_IFACE, "negative_prompt": None}, co)


def test_a_dropped_clause_missing_from_the_checkout_stops_the_run_and_names_preset_and_clause(tmp_path):
    """An upstream reword fails before the text pre-check and the generation. Only a whole sentence matches."""
    clause = _drop("fog_morning")[0]
    texts = tmp_path / "texts.json"
    texts.write_text(json.dumps({"fog_morning/camera_front_wide_120fov": "caption"}))
    iface = tmp_path / "framework-interface.json"
    pinned = json.loads((ROOT / "scripts/cosmos3/framework-interface.json").read_text())
    iface.write_text(json.dumps({**pinned, "negative_prompt": "assets/negative-prompt.txt"}))
    out = tmp_path / "negative.json"

    def negative(*clauses):
        args = ["negative", "--mode", "auto", "--dir", PRESETS, "--presets", "clear_day,fog_morning", "--texts", texts]
        args += ["--interface", iface, "--checkout", _checkout(tmp_path, *clauses), "--out", out]
        return run_python("-I", ROOT / "scripts/cosmos3/plan.py", *args, capture_output=True, text=True, timeout=60)

    for base in (("Shading drifts.", "Edges wobble."), ("Shading drifts.", clause[:-1] + ", at night.")):
        r = negative(*base)
        assert r.returncode == 1 and "preset fog_morning" in r.stderr and repr(clause) in r.stderr, r.stderr
        assert "an upstream change" in r.stderr and not out.exists()
    r = negative("Shading drifts.", clause)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {"clear_day": [], "fog_morning": [clause]}, "run.json negative_prompt_dropped"
    assert json.loads(texts.read_text()) == {"fog_morning/camera_front_wide_120fov": "caption"}, "NVIDIA's text: no key"
    with pytest.raises(P.PlanError, match="removes every sentence"):
        P.drop_clauses(clause, [clause], "fog_morning", "f")


def test_views_are_found_by_their_index_in_the_request(tmp_path, monkeypatch):
    """Upstream writes view i as vision_view{i:02d}_{camera_key}.mp4 (safe_multiview_camera_name at the pin)."""
    iface = {**IFACE, "multiview_video": "{name}/vision_view{view}_{camera_key}.mp4"}
    rows = [r.split("\t") for r in P.auto_videos(iface, "/w/gen", CLIP, ["a"], CAMS, "/w/blurred")]
    assert [r[2] for r in rows] == [f"/w/gen/{CLIP}_a/vision_view{i:02d}_{c}.mp4" for i, c in enumerate(CAMS)]
    assert [r[3] for r in rows] == [f"/w/blurred/a/{c}.mp4" for c in CAMS]
    monkeypatch.setattr(P, "probe", lambda path: {"width": 1280, "height": 720, "fps": 30.0, "frames": 297})
    gen = tmp_path / "gen" / f"{CLIP}_a"
    gen.mkdir(parents=True)
    for i, c in enumerate(CAMS):
        (gen / f"vision_view{i:02d}_{c}.mp4").write_bytes(c.encode())
    rec = P.auto_collect(iface, str(tmp_path / "gen"), CLIP, ["a"], CAMS, str(tmp_path / "out"), lidar=False)
    assert rec["a"]["ok"]
    assert all((tmp_path / "out/a" / f"{CLIP}_a_{c}.mp4").read_bytes() == c.encode() for c in CAMS)


# ---------------------------------------------------------------------------------------------------------
# LiDAR points for `launch autolabel` POINTS_S3
# ---------------------------------------------------------------------------------------------------------
def test_lidar_points_are_range_times_ray_with_the_wsm_timeline(tmp_path):
    """Invalid ranges are dropped. Sweep k is frame 3k of timeline.json, the WSM grid."""
    rays = np.zeros((2, 3, 3))
    rays[..., 0], rays[1, :, 2] = 1.0, 1.0  # ring 1 points up at 45 degrees (normalised by the loader)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    rng = np.array([[[10, 0, np.inf], [2, -1, np.nan]]] * 2, dtype=float)
    rng[1, 0, 0] = 5
    inten = np.full_like(rng, 0.5)
    lidar = tmp_path / "lidar.safetensors"
    _safetensors(lidar, {L.RANGE: rng, L.INTENSITY: inten})
    times = list(range(0, 6 * 33_333, 33_333))
    assert L.convert(str(lidar), rays, times, str(tmp_path / "pts")) == 2
    p0 = np.load(tmp_path / "pts/000000.npy")
    assert p0.dtype == np.float32 and p0.shape == (2, 4)
    assert np.allclose(p0, [[10, 0, 0, 0.5], [2 / np.sqrt(2), 0, 2 / np.sqrt(2), 0.5]], atol=1e-5)
    assert np.allclose(np.load(tmp_path / "pts/000001.npy")[0], [5, 0, 0, 0.5])
    assert json.loads((tmp_path / "pts/timestamps.json").read_text()) == {"000000.npy": 0, "000001.npy": 99_999}
    with pytest.raises(ValueError, match="expected"):
        L.convert(str(lidar), rays, times[:3], str(tmp_path / "bad"))  # 2 sweeps against a 1-sweep timeline
    bf16 = tmp_path / "bf16.safetensors"  # the upper half of float32
    _safetensors(bf16, {L.RANGE: np.array([1.5, -2.0], dtype="<f4").view("<u2")[1::2].tobytes()}, dtype="BF16")
    assert L.load_tensors(str(bf16), (L.RANGE,))[L.RANGE].tolist() == [1.5, -2.0]
    W = load_module("wsm_scene_auto", ROOT / "scripts/cosmos3/wsm_scene.py")
    assert L.LIDAR_EVERY == W.LIDAR_EVERY


def test_lidar_rays_come_from_the_framework_for_the_outputs_width(tmp_path, monkeypatch):
    """At the pin the ray function takes range_projection=, for the output's 1800 of Pandar128's 3600 columns. MODE=auto
    builds no renderer venv for it."""
    pkg = tmp_path / "cosmos3_fake_framework"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "proj.py").write_text("class Config:\n    def __init__(self, **kw):\n        self.kw = kw\n")
    (pkg / "geom.py").write_text(
        "import numpy as np\nSEEN = []\n\n\ndef rays(*, range_projection):\n"
        "    SEEN.append(range_projection.kw)\n"
        "    return np.full((2, range_projection.kw['semantic_width'], 3), 2.0)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    rays = L.load_rays("cosmos3_fake_framework.geom:rays", projection="cosmos3_fake_framework.proj:Config")
    assert rays.shape == (2, L.COLUMNS, 3) and np.allclose(np.linalg.norm(rays, axis=-1), 1)
    seen = __import__("cosmos3_fake_framework.geom", fromlist=["SEEN"]).SEEN
    assert seen == [{"native_width": 3600, "semantic_width": 1800, "model_width": 1800}]
    assert "wsm_venv" not in AUTO and "WSM_VENV" not in AUTO


def test_the_points_step_writes_only_its_own_folder_and_root_copies_only_its_files(tmp_path, monkeypatch):
    """Root copies new files of exactly what points.json names. Anything else copies nothing for that preset."""
    outputs, pts = tmp_path / "outputs", tmp_path / "points"
    presets = ["a", "b", "c", "d", "e", "f"]
    for p in presets:
        (outputs / p).mkdir(parents=True)
        _safetensors(
            outputs / p / f"{CLIP}_{p}_lidar.safetensors",
            {L.RANGE: np.full((2, 1, 2), 3.0), L.INTENSITY: np.ones((2, 1, 2))},
        )
    (tmp_path / "timeline.json").write_text(json.dumps({"times_us": list(range(6))}))
    monkeypatch.setattr(L, "load_interface", lambda path: {"lidar_rays": "x:y"})
    monkeypatch.setattr(L, "load_rays", lambda spec: np.tile([1.0, 0, 0], (1, 2, 1)))
    for d in [outputs, *outputs.iterdir()]:
        d.chmod(0o555)  # root's after the collect: the offline user only reads it
    args = ["--interface", "i", "--timeline", str(tmp_path / "timeline.json"), "--outputs", str(outputs)]
    args += ["--points", str(pts), "--clip-id", CLIP, "--presets", ",".join(presets), "--out", str(pts / "points.json")]
    try:
        assert L.main(args) == 0
    finally:
        for d in [outputs, *outputs.iterdir()]:
            d.chmod(0o755)
    claimed = json.loads((pts / "points.json").read_text())
    assert claimed == {p: {"sweeps": 2} for p in presets}
    stem = {p: pts / p / f"{CLIP}_{p}_points" for p in presets}
    secret = tmp_path / "secret.npy"
    secret.write_bytes(b"root only")
    (stem["b"] / "000001.npy").unlink()
    (stem["b"] / "000001.npy").symlink_to(secret)  # a link to a file
    (stem["c"] / "extra.txt").write_text("x")  # another name
    (stem["d"] / "000001.npy").unlink()
    os.mkfifo(stem["d"] / "000001.npy")  # a FIFO (opening it must not block)
    (pts / "e").rename(tmp_path / "e-real")
    (pts / "e").symlink_to(tmp_path / "e-real")  # a link to a folder
    (stem["f"] / "000001.npy").unlink()  # fewer sweeps than points.json says
    claimed["g"] = {"error": "points: ValueError"}
    (pts / "points.json").write_text(json.dumps(claimed))
    rec = P.auto_points(str(pts), str(outputs), CLIP, [*presets, "g", "h"])
    assert rec["a"] == {"sweeps": 2}
    got = outputs / "a" / f"{CLIP}_a_points"
    assert sorted(x.name for x in got.iterdir()) == ["000000.npy", "000001.npy", "timestamps.json"]
    assert all(not x.is_symlink() and x.stat().st_ino != (stem["a"] / x.name).stat().st_ino for x in got.iterdir())
    assert np.array_equal(np.load(got / "000001.npy"), np.load(stem["a"] / "000001.npy"))
    for p in "bcdef":
        assert "nothing copied" in rec[p]["error"] and not (outputs / p / f"{CLIP}_{p}_points").exists(), p
    assert rec["g"] == {"error": "points: ValueError"} and rec["h"] == {"error": "points: not converted"}


# ---------------------------------------------------------------------------------------------------------
# scripts/run_cosmos3.sh MODE=auto
# ---------------------------------------------------------------------------------------------------------
def test_offline_runs_only_in_a_namespace_with_loopback_alone(tmp_path):
    """The command runs as the offline user with every privilege dropped. Without that user nothing runs. Every
    framework, renderer and torchrun process of MODE=auto goes through it."""
    func = re.search(r"^offline\(\) \{.*?^\}", RUNNER, re.S | re.M).group(0)
    stub, calls, argv = tmp_path / "stub", tmp_path / "calls.log", tmp_path / "setpriv.argv"
    stub.mkdir()
    write_exe(stub, "unshare", 'echo unshare >> "$CALLS"; while [ "$1" != -- ]; do shift; done; shift; exec "$@"\n')
    write_exe(
        stub,
        "ip",
        'echo "ip $*" >> "$CALLS"; [ "$1" = link ] && exit 0\necho "1: lo: <LOOPBACK,UP> mtu 65536"\n'
        '[ -z "${EXTRA_IF:-}" ] || echo "2: $EXTRA_IF: <BROADCAST,UP> mtu 9001"\n',
    )
    write_exe(
        stub, "id", '[ "$2" = pai-fw ] || exit 1\ncase "$1" in -u) echo 990 ;; -g) echo 991 ;; *) exit 1 ;; esac\n'
    )
    write_exe(
        stub,
        "setpriv",
        'echo setpriv >> "$CALLS"; printf "%s\\n" "$@" > "$ARGV"\n'
        'while [ "$1" != -- ]; do shift; done; shift; exec "$@"\n',
    )
    write_exe(stub, "pkill", 'echo "pkill $*" >> "$CALLS"\n')

    def offline(**env):
        calls.write_text("")
        argv.unlink(missing_ok=True)
        return run_bash(
            f'{func}\noffline echo RAN "$@"',
            "a b",
            capture_output=True,
            text=True,
            timeout=30,
            env={"PATH": f"{stub}:/usr/bin:/bin", "CALLS": str(calls), "ARGV": str(argv), "FWUSER": "pai-fw", **env},
        )

    r = offline()
    assert r.returncode == 0 and r.stdout == "RAN a b\n", r.stderr
    assert argv.read_text().splitlines() == [
        "--reuid=990",
        "--regid=991",
        "--clear-groups",
        "--inh-caps=-all",
        "--bounding-set=-all",
        "--no-new-privs",
        "--",
        "echo",
        "RAN",
        "a b",
    ]
    assert calls.read_text().splitlines() == [
        "unshare",
        "ip link set lo up",
        "ip -o link show",
        "setpriv",
        "pkill -KILL -u pai-fw",
    ]
    r = offline(EXTRA_IF="ens5")
    assert r.returncode != 0 and "RAN" not in r.stdout and not argv.exists()
    r = offline(FWUSER="nobody-here")
    assert r.returncode != 0 and "RAN" not in r.stdout and "unshare" not in calls.read_text()
    logical = AUTO.replace("\\\n", " ").splitlines()
    runs = [x for x in logical if re.search(r'"\$FWPY"|torchrun|\$WSM_VENV/bin/python', x) and "FWPY=" not in x]
    assert len(runs) == 4 and all("offline" in x for x in runs), runs


def test_what_an_offline_step_wrote_is_roots_before_the_next_offline_step(tmp_path):
    """fw_takeback makes a tree root's with no group or other write, so no later offline process writes it, also
    through a hard link. It fails when it cannot. outputs/ is never handed over."""
    func = re.search(r"^fw_takeback\(\) \{.*?^\}", RUNNER, re.S | re.M).group(0)
    stub, calls, tree = tmp_path / "stub", tmp_path / "chown.log", tmp_path / "tree"
    stub.mkdir()
    write_exe(stub, "chown", 'echo "$*" >> "$CALLS"; [ -z "${CHOWN_FAILS:-}" ]\n')
    (tree / "sub").mkdir(parents=True)
    (tree / "sub/v.mp4").write_bytes(b"blurred")
    (tree / "sub/v.mp4").chmod(0o666)
    (tree / "sub").chmod(0o777)
    one = tmp_path / "one.json"
    one.write_text("{}")
    one.chmod(0o662)

    def takeback(*paths, **env):
        return run_bash(
            f'fail() {{ echo "FAIL $*" >&2; exit 1; }}\n{func}\nfw_takeback "$@"\necho DONE',
            *paths,
            capture_output=True,
            text=True,
            timeout=30,
            env={"PATH": f"{stub}:/usr/bin:/bin", "CALLS": str(calls), "FWUSER": "pai-fw", **env},
        )

    r = takeback(tree, one)
    assert r.returncode == 0 and r.stdout == "DONE\n", r.stderr
    assert calls.read_text() == f"-R root:root {tree} {one}\n"
    assert [oct(x.stat().st_mode & 0o777) for x in (tree / "sub", tree / "sub/v.mp4", one)] == [
        "0o755",
        "0o644",
        "0o644",
    ]
    r = takeback(one, CHOWN_FAILS="1")
    assert r.returncode != 0 and "DONE" not in r.stdout and "FAIL" in r.stderr
    logical = AUTO.replace("\\\n", " ").splitlines()
    steps = [i for i, x in enumerate(logical) if re.search(r"\boffline \"\$\{FWENV", x)]
    assert len(steps) == 4, steps
    handed = [
        (i, w)
        for i, x in enumerate(logical)
        if x.lstrip().startswith("fw_writes")
        for w in re.findall(r'"(\$W/[^"]+)"', x)
    ]
    taken = [(i, w) for i, x in enumerate(logical) if "fw_takeback" in x for w in re.findall(r'"(\$W/[^"]+)"', x)]
    for i, path in handed:
        if path.startswith("$W/out/"):
            ran = next(s for s in steps if s > i)
            nxt = next((s for s in steps if s > ran), len(logical))
            assert any(ran < j < nxt and w == path for j, w in taken), path
    collect = next(i for i, x in enumerate(logical) if "auto-collect" in x)
    points = next(i for i, x in enumerate(logical) if "lidar_points.py" in x)
    assert any(collect < j < points and w == "$W/out/outputs" for j, w in taken)
    assert not any(w.startswith("$W/out/outputs") or w == "$W/out/" for _, w in handed)


def test_no_offline_step_runs_code_an_earlier_offline_step_could_write(tmp_path):
    """uv hard-links the venv to $W/uv-cache, so that cache stays root's. The offline user's caches and home are
    renewed before every offline step, so the face-blur pass never runs what generation wrote."""
    logical = AUTO.replace("\\\n", " ").splitlines()
    handed = [w for x in logical if x.lstrip().startswith("fw_") for w in re.findall(r'"(\$W/[^"]+)"', x)]
    assert not any(w.startswith("$W/uv-cache/") or w == "$W/uv-cache" for w in handed), handed
    sync = next(x for x in logical if "uv sync --locked --python 3.13" in x)
    assert 'UV_CACHE_DIR="$W/uv-cache"' in sync
    fwenv = re.search(r"\bFWENV=\((.*?)\)$", AUTO, re.S | re.M).group(1)
    assert 'UV_CACHE_DIR="$W/uv-cache-fw"' in fwenv
    steps = [i for i, x in enumerate(logical) if re.search(r"\boffline \"\$\{FWENV", x)]
    for prev, step in zip([-1, *steps], steps):
        assert any(re.search(r"\bfw_fresh\b", logical[j]) for j in range(prev + 1, step)), logical[step]

    func = re.search(r"^fw_fresh\(\) \{.*?^\}", RUNNER, re.S | re.M).group(0)
    stub, calls, w = tmp_path / "stub", tmp_path / "calls.log", tmp_path / "w"
    stub.mkdir()
    write_exe(stub, "chown", 'echo "chown $*" >> "$CALLS"\n')
    write_exe(stub, "install", 'echo "install $*" >> "$CALLS"; mkdir -p "${@: -1}"\n')
    for d, f, body in (
        ("hf-cli-env.root", "bin/hf", "pristine"),
        ("uv-cache-fw.root", "w.whl", "wheel"),
        ("hf-cli-env", "bin/hf", "planted"),
        ("uv-cache-fw", "w.whl", "planted"),
        ("home", "k.so", "x"),
    ):
        (w / d / f).parent.mkdir(parents=True, exist_ok=True)
        (w / d / f).write_text(body)
    fws = 'fw_writes() { for p in "$@"; do chown -R "$FWUSER:$FWUSER" "$p"; done; }'
    r = run_bash(
        f'fail() {{ echo "FAIL $*" >&2; exit 1; }}\n{fws}\n{func}\nfw_fresh\necho DONE',
        capture_output=True,
        text=True,
        timeout=30,
        env={
            "PATH": f"{stub}:/usr/bin:/bin",
            "CALLS": str(calls),
            "W": str(w),
            "FWHOME": str(w / "home"),
            "FWUSER": "pai-fw",
        },
    )
    assert r.returncode == 0 and r.stdout == "DONE\n", r.stderr
    assert (w / "hf-cli-env/bin/hf").read_text() == "pristine" and (w / "uv-cache-fw/w.whl").read_text() == "wheel"
    assert list((w / "home").iterdir()) == []
    assert f"chown -R pai-fw:pai-fw {w}/hf-cli-env/" in calls.read_text()


def _body(mode: str) -> list[str]:
    return RUNNER.split(f"\nrun_{mode}() {{", 1)[1].split("\n}\n", 1)[0].replace("\\\n", " ").splitlines()


@pytest.mark.parametrize("mode", ["predict", "caption", "transfer"])
def test_the_framework_of_every_other_mode_runs_offline_as_the_offline_user(mode):
    """Through fw_step, with a time limit, never as root on the host's network. The env keeps the token out and the
    Hub offline, and the uploads follow no link."""
    step = re.search(r"^fw_step\(\) \{.*?^\}", RUNNER, re.S | re.M).group(0)
    assert '( cd "$FW" && offline timeout "${min}m" "$@" )' in step
    logical = _body(mode)
    runs = [i for i, x in enumerate(logical) if '"$FWPY"' in x and "FWPY=" not in x]
    assert runs and all(re.match(r'\s*fw_step \S+ "\$W/[^"]+" "\$\{FWENV\[@\]\}" "\$FWPY"', logical[i]) for i in runs)
    for prev, i in zip([-1, *runs], runs):
        assert any(re.search(r"\bfw_fresh\b", logical[j]) for j in range(prev + 1, i)), logical[i]
    handed = [
        (i, w)
        for i, x in enumerate(logical)
        if re.search(r"\bfw_writes\b", x)
        for w in re.findall(r'"(\$W/out/[^"]+)"', x)
    ]
    taken = [(i, w) for i, x in enumerate(logical) if "fw_takeback" in x for w in re.findall(r'"(\$W/[^"]+)"', x)]
    assert handed
    for i, path in handed:
        ran = next(s for s in runs if s > i)
        nxt = next((s for s in runs if s > ran), len(logical))
        assert any(ran < j < nxt and w == path for j, w in taken), path
    fwenv = re.search(r"\bFWENV=\((.*?)\)$", "\n".join(logical), re.S | re.M).group(1)
    for k in ("-u HF_TOKEN", "-u HUGGING_FACE_HUB_TOKEN", 'HF_TOKEN_PATH="$FWHOME/no-hf-token"', "HF_HUB_OFFLINE=1"):
        assert k in fwenv, k
    ups = [x for x in logical if re.search(r'aws s3 (sync "\$(W/out|QG)|cp "\$W/out/(\$v|\$name|infer\.log)")', x)]
    assert ups and all("--no-follow-symlinks" in x for x in ups), ups


def test_the_renderer_and_its_ray_run_offline_as_the_offline_user():
    """No token is in the env. Ray and every render share one namespace, in render/. root collects nothing from a
    tree with a link."""
    logical = _body("wsm")
    wsmenv = re.search(r"\bWSMENV=\((.*?)\)$", "\n".join(logical), re.S | re.M).group(1)
    for k in ("-u HF_TOKEN", "-u HUGGING_FACE_HUB_TOKEN", 'HF_TOKEN_PATH="$FWHOME/no-hf-token"'):
        assert k in wsmenv, k

    def at(s):
        return next(i for i, x in enumerate(logical) if s in x)

    write = at("rds_hq_write.py")
    assert 'offline "${WSMENV[@]}" "$WSM_VENV/bin/python"' in logical[write]
    start = next(i for i, x in enumerate(logical) if 'offline "${WSMENV[@]}"' in x and "bash -c '" in x)
    end = next(i for i, x in enumerate(logical) if i > start and x.strip().startswith('exit "$rc"\' )'))
    assert 'cd "$W/render" && offline' in logical[start]
    inside = logical[start:end]
    for call in ('"$RAY_BIN" start --head', "/bin/cosmos-auto-wm", "/bin/cosmos-auto-lidar-rangemap"):
        assert any(call in x for x in inside), call
        assert not any(call in x for x in logical[:start] + logical[end + 1 :]), call
    rds_hq = at('fw_takeback "$W/out/rds-hq" "$W/out/validation.json"')
    assert write < rds_hq < at('find "$W/out/rds-hq" -type l') < at("RDS_CID=$(") < start
    render = at('fw_takeback "$W/render"')
    assert end < render < at('find "$W/render/$v" -type l') < at(" collect --render ") < at(" lidar --render ")
    ups = [x for x in logical[write:] if re.search(r'aws s3 (sync|cp) "\$W/out', x)]
    assert ups and all("--no-follow-symlinks" in x for x in ups), ups


def test_the_collects_of_the_other_modes_take_no_link(tmp_path):
    """gen/ and blurred/ are the offline user's: a link to one of root's files never reaches outputs/ or
    captions.json."""
    X = load_module("cosmos3_transfer_map_links", ROOT / "scripts/cosmos3/transfer_map.py")
    secret = tmp_path / "root"
    secret.mkdir()
    for name in ("vision.mp4", "reasoner_text.txt", "c1_b.mp4"):
        (secret / name).write_text("root's file")
    gen, blurred, outputs = tmp_path / "gen", tmp_path / "blurred", tmp_path / "outputs"
    (gen / "c1_c").mkdir(parents=True)
    (gen / "c1_a").symlink_to(secret)  # a linked folder
    (gen / "c1_b").mkdir()
    (gen / "c1_b/vision.mp4").symlink_to(secret / "vision.mp4")  # a linked file
    (gen / "c1_c/vision.mp4").write_text("generated")
    rows = [("s3://b/clips/c1.mp4", "c1", p) for p in ("a", "b", "c")]
    assert set(P.collect({"video": "{name}/vision.mp4"}, str(gen), rows, str(outputs))) == {"c1_c"}
    assert sorted(p.relative_to(outputs).as_posix() for p in outputs.rglob("*.mp4")) == ["c/c1_c.mp4"]
    blurred.mkdir()
    (blurred / "c1_b.mp4").symlink_to(secret / "c1_b.mp4")
    (blurred / "c1_c.mp4").write_text("blurred")
    shutil.rmtree(outputs)
    assert set(X.collect(rows, str(blurred), {"c1_b": "pass", "c1_c": "pass"}, str(outputs))) == {"c1_c"}
    assert sorted(p.relative_to(outputs).as_posix() for p in outputs.rglob("*.mp4")) == ["c/c1_c.mp4"]
    (gen / "c000").symlink_to(secret)  # caption-collect reads reasoner_text.txt
    (tmp_path / "plan.json").write_text(json.dumps([{"entry": {}, "request": "c000", "name": "clip=000000/front.mp4"}]))
    (tmp_path / "text-pass.json").write_text(json.dumps({P.CAPTION_TEXT_KEY: "pass"}))
    a = argparse.Namespace(
        plan=str(tmp_path / "plan.json"),
        text_pass=str(tmp_path / "text-pass.json"),
        log=str(tmp_path / "none.log"),
        started="0",
        ended="1",
        clips_prefix="clips/x",
        gen=str(gen),
        clips=str(tmp_path),
        bucket="b",
        stage3b=None,
        stage3b_uri=None,
        s3="s3://b/runs/r",
        run_id="r1",
        model_revision="e" * 40,
    )
    captions = P.caption_collect(a)[0]
    assert "caption" not in captions["clips"][0] and "root's file" not in json.dumps(captions)
    assert (secret / "vision.mp4").exists() and (secret / "c1_b.mp4").exists()


def test_the_auto_runner_checks_first_keeps_the_token_out_and_uploads_only_checked_views():
    """The token is unset before the framework. The generation names no guardrail switch."""

    def at(s):
        assert AUTO.count(s) == 1, s
        return AUTO.index(s)

    checks = max(
        at('wsm-requirements.txt" ]'),
        at("interface --file"),
        at('presets "${PRESET:-}"'),
        at("auto-budget"),
        at('sudo shutdown -h +"$GUARD_MIN"'),
        at("wsm-run --run-json"),
        at("auto-captions"),
    )
    downloads = min(at("hf_token_export"), at("hf_snapshot nvidia/Cosmos3-Nano-Transfer-Auto"))
    assert checks < downloads
    unset, text_pass = at("unset HF_TOKEN HUGGING_FACE_HUB_TOKEN"), at('--texts "$W/texts.json" --offload')
    assert at("hf_snapshot Qwen/Qwen3Guard-Gen-0.6B") < unset < at("framework_checkout") < text_pass
    assert (
        text_pass
        < at("auto-requests")
        < at("torchrun")
        < at("--videos")
        < at("evidence --setup-args")
        < at("auto-collect")
        < at('aws s3 sync "$W/out/$v/"')
    )
    assert 'BLUR=(--blurred "$W/blurred" --blur-pass' in AUTO and "GUARD_BY=runner" in AUTO
    assert "guardrail" not in AUTO[at("torchrun") : at('phase "generate done')].replace("guardrails on", "")


@pytest.mark.parametrize("path", ["bin/run-gpu.sh", "scripts/run_autolabel.sh"])
def test_autolabel_reads_runs_only_at_the_points_of_a_cosmos3_auto_run(path):
    """The cosmos3 runs have one writer, Cosmos3InstanceRole. Validate, bin/run-gpu.sh and the runner refuse any other
    runs/ key."""
    func = re.search(r"^points_ok\(\) \{.*?^\}", (ROOT / path).read_text(), re.S | re.M).group(0)
    b, run = "pai-gpu-bucket", "s3://pai-gpu-bucket/runs/stage=cosmos3/dt=2027-01-15/run_id=01mcc5rm0000000000000000hv"
    new = f"s3://{b}/" + S.LAYOUT.run_prefix("cosmos3", S.LAYOUT.new_run_id(ms=1_700_000_000_000))
    for uri, ok in (
        (f"s3://{b}/datasets/pcd/", True),
        (f"{run}/outputs/night_rain/{CLIP}_night_rain_points/", True),
        (f"{new}outputs/night_rain/x_points/", True),
        (f"{new}controls/", False),
        (new.replace("stage=cosmos3", "stage=transfer") + "outputs/p/x_points/", False),
        (f"{run}/outputs/night_rain/x_points", True),
        (f"{run}/controls/", False),
        (f"{run}/outputs/night_rain/../../x_points/", False),
        (f"{run}/outputs/p/x_points/extra/", False),
        (f"s3://{b}/runs/stage=transfer/dt=2027-01-15/run_id=01mcc5rm0000000000000000hv/outputs/p/x_points/", False),
        (
            "s3://other-bucket/runs/stage=cosmos3/dt=2027-01-15/run_id=01mcc5rm0000000000000000hv/outputs/p/x_points/",
            False,
        ),
    ):
        r = run_bash(
            f'{func}\npoints_ok "$1"',
            uri,
            capture_output=True,
            text=True,
            timeout=30,
            env={"BUCKET": b, "PATH": "/usr/bin:/bin"},
        )
        assert (r.returncode == 0) == ok, (path, uri, r.stderr)
        try:
            S.check_locations("autolabel", {"POINTS_S3": uri}, b)
            assert ok, uri
        except S.InvalidInput:
            assert not ok, uri


def test_the_offline_users_path_has_no_directory_of_the_root_home():
    """In the 0700 root home a missing command fails with EACCES, and torch's nvcc probe catches only
    FileNotFoundError."""
    fn = re.search(r"^fw_path\(\) \{.*?^\}$", RUNNER, re.S | re.M).group(0)
    out = run_bash(
        fn + "\nfw_path",
        capture_output=True,
        text=True,
        check=True,
        env={"W": "/scratch/cosmos3", "PATH": "/root/.local/bin:/usr/local/bin:/root:/usr/bin:/bin"},
    )
    assert out.stdout.strip() == "/scratch/cosmos3/bin:/usr/local/bin:/usr/bin:/bin"

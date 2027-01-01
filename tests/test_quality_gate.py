"""Offline tests of the stage 5 video quality gate, scripts/quality_gate.py (docs/design/video-quality-gate.md).

The gate only warns without a threshold and fails closed with one.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import types

import pytest

import cfn
from helpers import code_only, load_module, pins_env, run_python, script_default, write_exe

ROOT = cfn.REPO_ROOT
GATE_PY = ROOT / "scripts/quality_gate.py"
SPEC_PY = ROOT / "scripts/transfer_spec.py"
QG = load_module("quality_gate", GATE_PY)
TS = load_module("transfer_spec", SPEC_PY)
S3 = "s3://b/runs/transfer/r1"
PINS = pins_env()
EVALUATOR = PINS[QG.PINNED_EVALUATOR]  # pins.env PIN_EVALUATOR_REF
ANALYSIS = {"frames": 80, "fps": 16.0, "width": 1280, "height": QG.ANALYSIS_HEIGHT, "format": QG.ANALYSIS_FORMAT}
# Integrity writes one into each scores file before the evaluator runs.
VI_OK = {
    "status": "ok",
    "structure": 0.9,
    "analysis": QG.VI_ANALYSIS,
    "broken": [],
    "views": {"video": {"class": "ok", "format": []}},
}


def _sample(out, preset, cid) -> list[str]:
    """The files Transfer writes for one sample (cosmos_transfer2/inference.py), with the edge control."""
    stem = f"{cid}_{preset}"
    names = [f"{stem}.mp4", f"{stem}.json", f"{stem}.txt", f"{stem}_control_edge.mp4", f"{stem}_mask_edge.mp4"]
    (out / preset).mkdir(parents=True, exist_ok=True)
    for n in names:
        (out / preset / n).write_text(n)
    return names


def _scores(gate, preset, cid, **checks):
    path = gate / "scores" / preset / f"{cid}_{preset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    checks = {"view_integrity": VI_OK, **checks}
    path.write_text(
        json.dumps(
            {
                "video": f"outputs/{preset}/{cid}_{preset}.mp4",
                "preset": preset,
                "clip_id": cid,
                "analysis": ANALYSIS,
                "checks": {k: v for k, v in checks.items() if v is not None},
            }
        )
    )


def _ok(score, passed=True):
    return {"status": "ok", "score": score, "upstream_passed": passed}


def _layout(tmp_path, samples: dict):
    """outputs/, gate/ and the manifest for {(cid, preset): hallucination result, or None (only view_integrity ran)}."""
    out, gate = tmp_path / "outputs", tmp_path / "gate"
    gate.mkdir(parents=True)
    rows = []
    for (cid, preset), result in samples.items():
        _sample(out, preset, cid)
        _scores(gate, preset, cid, hallucination=result)
        rows.append(f"s3://b/clips/{cid}.mp4\t{cid}\t{preset}\n")
    man = tmp_path / "manifest.tsv"
    man.write_text("".join(rows))
    return out, gate, man


def _decide(out, gate, man, capsys, *extra):
    assert QG.main(["decide", "--gate", str(gate), "--manifest", str(man), "--outputs", str(out), *extra]) == 0
    line = capsys.readouterr().out.strip()
    return line, json.loads((gate / "status.json").read_text())


def _doc(gate, preset, cid):
    return json.loads((gate / "scores" / preset / f"{cid}_{preset}.json").read_text())


WEATHER = ["clear", "rain", "snow", "fog"]
SNOW = {"question": "What is the weather in this video?", "options": WEATHER, "expected": "snow"}


def _presets(tmp_path, **attributes):
    """Preset files <name>.json with the given attribute (None: a preset without one)."""
    d = tmp_path / "presets"
    d.mkdir(exist_ok=True)
    for name, attr in attributes.items():
        doc = {"name": name, "prompt": "x", "edge": {}, **({"attribute": attr} if attr else {})}
        (d / f"{name}.json").write_text(json.dumps(doc))
    return d


def _attribute(passed: bool | None = True, **kw):
    return {"status": "ok", "expected": "snow", "answer": "snow" if passed else "rain", "passed": passed, **kw}


# ---------------------------------------------------------------------------------------------------------
# decide
# ---------------------------------------------------------------------------------------------------------
def test_decide_rejects_per_video_and_moves_every_file(tmp_path, monkeypatch, capsys):
    """A glob on c1_p would also take c1_p_x_p, another clip's sample."""
    monkeypatch.setitem(QG.THRESHOLDS, "hallucination", 0.8)
    out, gate, man = _layout(tmp_path, {("c1", "p"): _ok(0.5), ("c1_p_x", "p"): _ok(0.9)})
    rejected_names, kept_names = _sample(out, "p", "c1"), _sample(out, "p", "c1_p_x")
    line, status = _decide(out, gate, man, capsys)
    assert sorted(p.name for p in (gate / "rejected/p").iterdir()) == sorted(rejected_names)
    assert all((out / "p" / n).is_file() for n in kept_names) and not any(
        (out / "p" / n).exists() for n in rejected_names
    )
    rej, acc = _doc(gate, "p", "c1"), _doc(gate, "p", "c1_p_x")
    assert (rej["verdict"], rej["failed"], rej["video"]) == ("reject", ["hallucination: fail"], "rejected/p/c1_p.mp4")
    assert (acc["verdict"], acc["failed"], acc["video"]) == ("accept", [], "outputs/p/c1_p_x_p.mp4")
    assert status["counts"] == {"accept": 1, "reject": 1, "degraded": 0} and status["status"] == "ok"
    assert line == "ok: accept 1, reject 1, degraded 0"
    assert status["thresholds"]["hallucination"] == 0.8 and status["checks"]["hallucination"] == "on"
    assert set(QG.CONTROL_KEYS) == TS.CONTROL_KEYS, "the sample's files follow the Transfer controls"


@pytest.mark.parametrize(
    "result,expected",
    [
        ({"status": "error", "error": "boom"}, "error"),
        ({"status": "skipped", "reason": "short"}, "skipped"),
        (None, "missing"),
    ],
)
def test_enforced_check_fails_closed(tmp_path, monkeypatch, capsys, result, expected):
    """An error or a missing result also fails the run (the Cosmos Data Factory rule). A skip (short video) degrades."""
    monkeypatch.setitem(QG.THRESHOLDS, "hallucination", 0.8)
    out, gate, man = _layout(tmp_path, {("c1", "p"): result})
    line, status = _decide(out, gate, man, capsys)
    doc = _doc(gate, "p", "c1")
    assert doc["verdict"] == "reject" and doc["failed"] == [f"hallucination: {expected}"]
    assert (gate / "rejected/p/c1_p.mp4").is_file() and not (out / "p/c1_p.mp4").exists()
    assert status["status"] == ("degraded" if expected == "skipped" else "failed") and status["counts"]["reject"] == 1
    assert line.startswith(f"{status['status']}: accept 0, reject 1")


def test_warn_only_never_moves_and_reports_degraded(tmp_path, capsys):
    """An unscored video degrades the run, and so does a failed gate step (errors.txt)."""
    assert all(t is None for t in QG.THRESHOLDS.values())
    out, gate, man = _layout(
        tmp_path, {("low", "p"): _ok(0.3, passed=False), ("err", "p"): {"status": "error"}, ("none", "p"): None}
    )
    line, status = _decide(out, gate, man, capsys)
    assert not (gate / "rejected").exists() and all(
        (out / "p" / f"{c}_p.mp4").is_file() for c in ("low", "err", "none")
    )
    low, err, none = (_doc(gate, "p", c) for c in ("low", "err", "none"))
    assert (low["verdict"], low["warnings"]) == ("accept", ["hallucination: below upstream default"])
    assert (err["verdict"], err["warnings"]) == ("degraded", ["hallucination: error"])
    assert none["verdict"] == "degraded" and none["checks"]["hallucination"] == {"status": "missing"}
    assert status["status"] == "degraded" and status["reason"] == "2 of 3 video(s) not scored by every check"
    assert status["counts"] == {"accept": 1, "reject": 0, "degraded": 2} and line.startswith("degraded: accept 1")
    # all scored, then a failed step (setup, score timeout): its line is the reason
    out, gate, man = _layout(tmp_path / "all", {("a", "p"): _ok(0.9), ("b", "p"): _ok(0.2, passed=False)})
    assert _decide(out, gate, man, capsys)[1]["status"] == "ok"
    (gate / "errors.txt").write_text("\nscore: exit 124 (timed out)\n")
    status = _decide(out, gate, man, capsys)[1]
    assert (status["status"], status["reason"]) == ("degraded", "score: exit 124 (timed out)")
    # no generated video: nothing to gate
    (out / "p/a_p.mp4").unlink()
    (out / "p/b_p.mp4").unlink()
    status = _decide(out, gate, man, capsys)[1]
    assert (status["status"], status["reason"], status["counts"]["accept"]) == ("off", "no outputs", 0)


def test_decide_for_cosmos3_gates_only_the_checks_that_apply_to_prediction(tmp_path, monkeypatch, capsys):
    """A prediction changes the motion on purpose: hallucination is left out, as 'skipped' would degrade each output."""
    out, gate, man = _layout(tmp_path, {("c1", "cut_in"): None})
    args = ["decide", "--stage", "cosmos3", "--gate", str(gate), "--manifest", str(man), "--outputs", str(out)]
    assert QG.main(args) == 0
    status, doc = json.loads((gate / "status.json").read_text()), _doc(gate, "cut_in", "c1")
    assert status["status"] == "ok" and status["counts"] == {"accept": 1, "reject": 0, "degraded": 0}
    assert status["checks"]["hallucination"].startswith("n/a: ") and status["checks"][
        "physical_plausibility"
    ].startswith("off: ")
    assert status["checks"]["view_integrity"] == "on" and set(doc["checks"]) == {"view_integrity"}, doc
    monkeypatch.setitem(QG.ENABLED, "physical_plausibility", True)
    assert QG.main(args) == 0
    status, doc = json.loads((gate / "status.json").read_text()), _doc(gate, "cut_in", "c1")
    assert doc["verdict"] == "degraded" and set(doc["checks"]) == {"physical_plausibility", "view_integrity"}, doc
    assert status["status"] == "degraded" and status["counts"]["degraded"] == 1
    # no scores file: integrity did not run
    (gate / "scores/cut_in/c1_cut_in.json").unlink()
    assert QG.main(args) == 0
    status = json.loads((gate / "status.json").read_text())
    assert status["status"] == "failed" and "c1_cut_in: view_integrity" in status["reason"]
    assert (gate / "rejected/cut_in/c1_cut_in.mp4").is_file()
    capsys.readouterr()


# ---------------------------------------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------------------------------------
def test_check_result_reports_errors_and_missing_scores(monkeypatch):
    assert QG.ENABLED == {"hallucination": True, "physical_plausibility": False, "view_integrity": True}, (
        "physical plausibility stays off until the V-JEPA 2.1 weights licence is confirmed"
    )

    def boom():
        raise RuntimeError("evaluator\nfailed")

    assert QG.check_result("hallucination", boom, 100) == {"status": "error", "error": "RuntimeError: evaluator failed"}
    for result in ({"score": None}, {"score": math.nan}, {"score": True}, {}):
        assert QG.check_result("hallucination", lambda: result, 100) == {"status": "error", "error": "no score"}
    upstream = {"score": 0.83, "passed": True, "threshold": 0.682, "total_frames": 120, "per_frame": [0.1, 0.2]}
    assert QG.check_result("hallucination", lambda: upstream, 120) == {
        "status": "ok",
        "score": 0.83,
        "upstream_passed": True,
        "upstream_threshold": 0.682,
        "total_frames": 120,
    }

    class Result:  # a pydantic result model
        def model_dump(self):
            return {"bad_logit": -1.52, "plausibility_score": 0.82, "passed": True}

    monkeypatch.setitem(QG.ENABLED, "physical_plausibility", True)
    assert QG.check_result("physical_plausibility", Result, 63)["status"] == "skipped"
    assert QG.check_result("physical_plausibility", Result, 64) == {
        "status": "ok",
        "bad_logit": -1.52,
        "plausibility_score": 0.82,
        "upstream_passed": True,
    }
    monkeypatch.setitem(QG.ENABLED, "physical_plausibility", False)
    calls = []
    assert QG.check_result("physical_plausibility", lambda: calls.append(1), 100) is None and not calls


FAKE_FFPROBE = """import json, sys
print(json.dumps({"streams": [{"width": 1280, "height": 720, "avg_frame_rate": "16/1", "nb_read_packets": "80"}]}))
"""
FAKE_FFMPEG = """import os, sys
assert "LD_LIBRARY_PATH" not in os.environ, "Ubuntu's ffmpeg must not load the vendored libraries"
args = sys.argv[1:]
open(os.environ["FFMPEG_LOG"], "a").write(args[args.index("-i") + 1] + "\\n")
# the evaluator's checks/utils/video.py opens only h264 / av1 / vp9: the analysis copy is lossless VP9 in WebM
assert args[args.index("-c:v") + 1] == "libvpx-vp9" and args[args.index("-lossless") + 1] == "1", args
assert args[-1].endswith(".webm") and args[len(args) - 1 - args[::-1].index("-f") + 1] == "webm", args
# the input: files only, and the MP4 demuxer
i = args.index("-i")
assert args[i - 4 : i] == ["-protocol_whitelist", "file", "-f", "mov,mp4,m4a,3gp,3g2,mj2"], args
open(args[-1], "w").write("webm")
"""


def _fake_ffmpeg(monkeypatch, tmp_path, ffmpeg: str) -> None:
    bins = tmp_path / "bin"
    bins.mkdir()
    monkeypatch.setattr(QG, "FFPROBE", str(write_exe(bins, "ffprobe", FAKE_FFPROBE, "#!/usr/bin/env python3\n")))
    monkeypatch.setattr(QG, "FFMPEG", str(write_exe(bins, "ffmpeg", ffmpeg, "#!/usr/bin/env python3\n")))


def test_score_writes_one_file_per_video_and_survives_failures(tmp_path, monkeypatch):
    """The original is normalised once per clip."""
    _fake_ffmpeg(monkeypatch, tmp_path, FAKE_FFMPEG)
    monkeypatch.setenv("FFMPEG_LOG", str(tmp_path / "ffmpeg.log"))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/gate/ffmpeg/usr/local/lib")
    monkeypatch.setattr(sys, "path", list(sys.path))  # score puts the evaluator checkout first on sys.path

    def checker(config_dir):
        assert config_dir.endswith("gate/evaluator/checks")

        def run(original, output):
            if "c2_p" in output:
                raise ValueError("cannot decode")
            return {"score": 0.9, "passed": True}

        return run

    monkeypatch.setattr(QG, "hallucination_checker", checker)
    out, inputs, gate = tmp_path / "outputs", tmp_path / "inputs", tmp_path / "gate"
    inputs.mkdir()
    for cid, presets in (("c1", ("p", "q")), ("c2", ("p",))):
        (inputs / f"{cid}.mp4").write_text("in")
        for p in presets:
            _sample(out, p, cid)
    man = tmp_path / "manifest.tsv"
    man.write_text(
        "s3://b/clips/c1.mp4\tc1\tp\ns3://b/clips/c1.mp4\tc1\tq\ns3://b/clips/c2.mp4\tc2\tp\n"
        "s3://b/clips/c3.mp4\tc3\tp\n"
    )
    _scores(gate, "p", "c1")  # integrity runs first: score keeps its result
    args = ["score", "--gate", str(gate), "--manifest", str(man), "--input", "clips", "--s3", S3]
    assert QG.main([*args, "--inputs", str(inputs), "--outputs", str(out)]) == 0
    c1 = _doc(gate, "p", "c1")
    assert c1["checks"] == {
        "view_integrity": VI_OK,
        "hallucination": {"status": "ok", "score": 0.9, "upstream_passed": True},
    }
    assert (
        c1["analysis"] == ANALYSIS and c1["original"] == "s3://b/clips/c1.mp4" and c1["video"] == "outputs/p/c1_p.mp4"
    )
    assert _doc(gate, "q", "c1")["checks"]["hallucination"]["status"] == "ok"
    assert _doc(gate, "p", "c2")["checks"] == {
        "hallucination": {"status": "error", "error": "ValueError: cannot decode"}
    }
    assert not (gate / "scores/p/c3_p.json").exists(), "no output, nothing scored"
    assert not list((gate / "work").iterdir()), "scratch files removed"
    inputs_read = (tmp_path / "ffmpeg.log").read_text().split()
    assert inputs_read.count(str(inputs / "c1.mp4")) == 1, "the original is normalised once for its presets"
    assert (gate / "stub/python/runfiles/runfiles.py").is_file()


# ---------------------------------------------------------------------------------------------------------
# attributes
# ---------------------------------------------------------------------------------------------------------
# 20 rgb24 frames at the -vf scale size
FAKE_FRAMES = """import re, sys
args = sys.argv[1:]
w, h = map(int, re.search(r"scale=(\\d+):(\\d+)", args[args.index("-vf") + 1]).groups())
open(args[-1], "wb").write(bytes(20 * w * h * 3))
"""


def test_attributes_adds_its_result_to_the_scores_file(tmp_path, monkeypatch, capsys):
    """Reason2 loads once. An unparsable reply or a failure is an error, never ok. A captioner of the verifier's
    family adds a warning."""
    for k, v in PINS.items():
        monkeypatch.setenv(k, v)
    _fake_ffmpeg(monkeypatch, tmp_path, FAKE_FRAMES)
    monkeypatch.setattr(QG, "ANALYSIS_HEIGHT", 36)  # 1280x720 scales to 64x36
    monkeypatch.setattr(QG, "wait_for_gpu", lambda: None)
    loads, asked, replies = [], [], iter(["C", "maybe", RuntimeError("CUDA out of memory")])

    def answerer(revision):
        loads.append(revision)

        def ask(frames, fps, prompt):
            asked.append((frames.shape, prompt))
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        return ask

    monkeypatch.setattr(QG, "reason2_answerer", answerer)
    out, gate, man = _layout(tmp_path, {("c1", "p"): _ok(0.9), ("c2", "p"): None, ("c3", "p"): None, ("c1", "q"): None})
    with man.open("a") as f:
        f.write("s3://b/clips/c4.mp4\tc4\tp\n")  # no output
    rev = "a" * 40
    args = ["attributes", "--gate", str(gate), "--manifest", str(man), "--outputs", str(out), "--revision", rev]
    assert QG.main([*args, "--presets", str(_presets(tmp_path, p=SNOW, q=None))]) == 0
    c1 = _doc(gate, "p", "c1")["checks"]
    assert c1["hallucination"] == _ok(0.9), "the score results stay"
    assert {k: c1["attribute"][k] for k in ("status", "expected", "answer", "passed", "frames")} == {
        "status": "ok",
        "expected": "snow",
        "answer": "snow",
        "passed": True,
        "frames": QG.VLM_MAX_FRAMES,
    }
    # at the pins they share a family: one warning in the log
    family = PINS["PIN_ATTRIBUTE_MODEL_FAMILY"]
    assert family in PINS["PIN_CAPTION_FAMILIES"].split()
    assert (c1["attribute"]["verifier_family"], c1["attribute"]["verifier_warning"]) == (family, QG.SAME_FAMILY)
    assert capsys.readouterr().out.count(QG.SAME_FAMILY) == 1
    monkeypatch.setenv("PIN_CAPTION_FAMILIES", "another-family")
    assert QG.verifier() == {"verifier_family": family}
    c2, c3 = (_doc(gate, "p", c)["checks"]["attribute"] for c in ("c2", "c3"))
    # an unparsable reply keeps its length, never the model's text
    assert (c2["status"], c2["error"], c2["reply_chars"]) == ("error", "unparsable", 5) and "reply" not in c2
    assert c3["status"] == "error" and "CUDA out of memory" in c3["error"]
    assert "attribute" not in _doc(gate, "q", "c1")["checks"] and not (gate / "scores/p/c4_p.json").exists()
    assert loads == [rev] and len(asked) == 3
    shape, prompt = asked[0]
    assert shape == (QG.VLM_MAX_FRAMES, 36, 64, 3)
    assert all(f"{letter}. {option}" in prompt.splitlines() for letter, option in zip("ABCD", WEATHER))
    assert not (gate / "work/attributes").exists()


@pytest.mark.parametrize(
    "reply,options,answer",
    [
        ("C", WEATHER, "snow"),
        ("(B)", WEATHER, "rain"),
        ("Answer: D.", WEATHER, "fog"),
        ("<think>A or C?</think>\nC", WEATHER, "snow"),
        ("", WEATHER, None),
        ("A or B", WEATHER, None),
        ("snow", WEATHER, None),
        ("A snowy road: C", WEATHER, None),
        ("D", WEATHER[:3], None),
    ],
)
def test_attribute_answer_is_exactly_one_option_letter(reply, options, answer):
    """None (no letter, several, or one past the options) records error: unparsable."""
    assert QG.parse_choice(reply, options) == answer


FAIL, ERROR = _attribute(False), {"status": "error", "error": "unparsable", "expected": "snow"}


@pytest.mark.parametrize(
    "enforce,free,result,verdict,listed",
    [
        (False, False, FAIL, "accept", ("warnings", ["attribute: fail"])),
        (False, False, ERROR, "degraded", ("warnings", ["attribute: error"])),
        (False, False, None, "degraded", ("warnings", ["attribute: missing"])),
        (True, False, FAIL, "reject", ("failed", ["attribute: fail"])),
        (True, False, None, "reject", ("failed", ["attribute: missing"])),
        (True, False, _attribute(True), "accept", ("failed", [])),
        (True, True, None, "accept", ("failed", [])),
    ],
)  # PROMPT_TEXT: the preset's attribute is not asked
def test_decide_warns_on_the_attribute_until_enforced(
    tmp_path, monkeypatch, capsys, enforce, free, result, verdict, listed
):
    """Warn-only, a video without an answer is degraded, never accept. A free prompt may ask for something else."""
    monkeypatch.setattr(QG, "ENFORCE_ATTRIBUTE", enforce)
    out, gate, man = _layout(tmp_path, {("c1", "p"): _ok(0.9)})
    if result is not None:
        path = gate / "scores/p/c1_p.json"
        checks = {"hallucination": _ok(0.9), "view_integrity": VI_OK, "attribute": result}
        path.write_text(json.dumps({**_doc(gate, "p", "c1"), "checks": checks}))
    _line, status = _decide(
        out, gate, man, capsys, "--presets", str(_presets(tmp_path, p=SNOW)), *(["--free-prompt"] if free else [])
    )
    doc = _doc(gate, "p", "c1")
    assert doc["verdict"] == verdict and doc[listed[0]] == listed[1], doc
    assert (gate / "rejected/p/c1_p.mp4").is_file() == (verdict == "reject")
    assert ("attribute" in doc["checks"]) is not free
    state = status["checks"]["attribute"]
    assert state.startswith("off") if free else state == "on"
    assert status["enforce_attribute"] is enforce


# options that are no tag_time_of_day values: odd_values maps each one
DUSK = {
    "question": "What time of day is it in this video?",
    "options": ["daytime", "sunrise or sunset", "night"],
    "expected": "sunrise or sunset",
    "odd_key": "time_of_day",
    "odd_values": {
        "daytime": ["morning", "midday", "afternoon"],
        "sunrise or sunset": ["dawn", "dusk"],
        "night": ["night"],
    },
}


def test_the_variant_checks_compare_the_odd_and_mark_a_lost_object(tmp_path, monkeypatch, capsys):
    """One yes/no question per kept class, on frames sampled once per video. Neither check changes a verdict."""
    for k, v in PINS.items():
        monkeypatch.setenv(k, v)
    _fake_ffmpeg(monkeypatch, tmp_path, FAKE_FRAMES)
    monkeypatch.setattr(QG, "ANALYSIS_HEIGHT", 36)
    monkeypatch.setattr(QG, "wait_for_gpu", lambda: None)
    sampled, prompts = [], []
    real = QG.sample_frames
    monkeypatch.setattr(QG, "sample_frames", lambda video, work: (sampled.append(video), real(video, work))[1])
    # c1: sunrise or sunset, a car, no pedestrian; c2: daytime, both; c3 (no attribute): both
    replies = iter(["B", "A", "B", "A", "A", "A", "A", "A"])
    monkeypatch.setattr(
        QG, "reason2_answerer", lambda revision: lambda frames, fps, p: (prompts.append(p), next(replies))[1]
    )
    out, gate, man = _layout(tmp_path, {("c1", "p"): _ok(0.9), ("c2", "p"): _ok(0.9), ("c3", "q"): _ok(0.9)})
    presets = tmp_path / "presets"
    presets.mkdir()
    for name, extra in (("p", {"odd": ["time_of_day=dusk"], "attribute": DUSK}), ("q", {"odd": ["weather=overcast"]})):
        (presets / f"{name}.json").write_text(json.dumps({"name": name, "prompt": "x", "edge": {}, **extra}))
    keep = ["--keep-classes", "car,pedestrian"]
    args = ["attributes", "--gate", str(gate), "--manifest", str(man), "--presets", str(presets), "--outputs", str(out)]
    assert QG.main([*args, "--revision", "a" * 40, *keep]) == 0
    assert len(sampled) == 3 and len(prompts) == 8, (sampled, prompts)
    assert "Is any pedestrian visible in this video?" in prompts[2] and "B. no" in prompts[2].splitlines()
    _line, status = _decide(out, gate, man, capsys, "--presets", str(presets), *keep)
    c1, c2, c3 = _doc(gate, "p", "c1"), _doc(gate, "p", "c2"), _doc(gate, "q", "c3")
    assert c1["checks"]["odd"] == {
        "intended": ["time_of_day=dusk"],
        "observed": ["time_of_day=dawn", "time_of_day=dusk"],
        "source": "attribute",
        "match": True,
    }
    assert c1["checks"]["objects"]["missing"] == ["pedestrian"] and c1["lost_object"] is True
    assert "objects: lost pedestrian" in c1["warnings"] and c1["verdict"] == "accept", "advisory: no verdict changes"
    assert (c2["checks"]["odd"]["match"], c2["lost_object"]) == (False, False)
    assert any(w.startswith("odd: observed time_of_day=morning or ") for w in c2["warnings"])
    assert (c3["checks"]["odd"]["match"], c3["checks"]["odd"]["observed"], c3["lost_object"]) == (None, [], False)
    assert status["checks"]["objects"] == "on" and status["counts"] == {"accept": 3, "reject": 0, "degraded": 0}
    _guardrail_log(out / "p/debug.log", ["c1_p", "c2_p"])
    _guardrail_log(out / "q/debug.log", ["c3_q"])
    s1 = _summary(tmp_path, out, gate, man)[1]["samples"][0]
    assert (s1["odd"], s1["objects"], s1["lost_object"]) == (c1["checks"]["odd"], c1["checks"]["objects"], True)


def test_a_preset_s_intended_odd_and_the_kept_classes_are_checked():
    """odd uses the tag schema's vocabulary. The GPU host has no schema and checks the form only."""
    vocab = TS.odd_vocabulary()
    snow = {
        "name": "p",
        "prompt": "snow",
        "edge": {},
        "odd": ["weather=snow"],
        "attribute": {**SNOW, "odd_key": "weather"},
    }
    TS.validate_preset(snow, vocab=vocab)
    TS.validate_preset({**snow, "odd": ["time_of_day=dusk", "critical_objects=bus"], "attribute": DUSK}, vocab=vocab)
    for bad in (
        {"odd": ["weather=hail"]},
        {"odd": []},
        {"odd": ["weather=snow", "weather=snow"]},
        {"attribute": {**SNOW, "options": ["clear", "snowy"], "expected": "snowy", "odd_key": "weather"}},
        {"attribute": {**DUSK, "odd_key": "weather"}},
        {"attribute": {**DUSK, "odd_values": {"daytime": ["midday"], "night": ["night"]}}},
        {"attribute": {**SNOW, "expected": "rain", "odd_key": "weather"}},
        {"attribute": {**SNOW, "odd_values": {o: [o] for o in WEATHER}}},
        {"attribute": {**SNOW, "odd_key": "critical_objects"}},
    ):
        with pytest.raises(TS.PresetError):
            TS.validate_preset({**snow, **bad}, vocab=vocab)
    hail = {k: v for k, v in snow.items() if k != "attribute"} | {"odd": ["weather=hail"]}
    assert TS.validate_preset(hail) and TS.odd_vocabulary() is not None
    shipped = [TS.load_preset(str(p)) for p in sorted((ROOT / "scripts/transfer_presets").glob("*.json"))]
    assert all(p.get("odd") for p in shipped) and sum("odd_key" in p.get("attribute", {}) for p in shipped) >= 6
    assert TS.keep_classes("car, pedestrian,car") == ["car", "pedestrian"]
    for bad in ("tree", "", "car,bus,truck,animal,debris"):
        with pytest.raises(TS.PresetError):
            TS.keep_classes(bad)
    assert set(TS.KEEP_CLASS_WORDS) == set(vocab[1]["critical_objects"]) | {"car"}
    stages = load_module("stages_qg", ROOT / "stacks/sfn_runner/stages.py")
    assert (stages.KEEP_CLASS_WORDS, stages.MAX_KEEP_CLASSES) == (TS.KEEP_CLASS_WORDS, TS.MAX_KEEP_CLASSES)


# ---------------------------------------------------------------------------------------------------------
# integrity: view_integrity
# ---------------------------------------------------------------------------------------------------------
W, H = QG.VI_WIDTH, QG.VI_HEIGHT


def _scene(t: int) -> bytes:
    """A grey frame at the analysis size: a pattern that moves 3 pixels per frame."""
    return bytes(int(128 + 50 * math.sin((x + 3 * t) / 6) * math.cos(y / 5)) for y in range(H) for x in range(W))


def _fake_decoder(monkeypatch, frames: dict):
    """Decoder stand-ins: {path: grey frames}, each video 1280x720 at 10 fps."""
    monkeypatch.setattr(QG, "grey_frames", lambda video, rate=None: frames[str(video)])
    monkeypatch.setattr(
        QG,
        "probe",
        lambda video: {"rate": "10/1", "fps": 10.0, "frames": len(frames[str(video)]), "width": 1280, "height": 720},
    )


def _integrity(gate, man, out, inputs, *extra):
    args = ["integrity", "--gate", str(gate), "--manifest", str(man), "--inputs", str(inputs), "--outputs", str(out)]
    assert QG.main([*args, *extra]) == 0


def test_view_integrity_passes_a_copy_and_breaks_noise_black_and_frozen_views(tmp_path, monkeypatch, capsys):
    """Model-free, so it fails closed before any calibration. held: noise that the video VAE holds for 4 frames.
    An unreadable input fails the run."""
    rnd, scene = random.Random(7), [_scene(t) for t in range(20)]
    made = {
        "copy": scene,
        "noise": [rnd.randbytes(W * H) for _ in scene],
        "black": [bytes(W * H)] * len(scene),
        "frozen": [scene[0]] * len(scene),
        "lost": scene,
        "held": [f for _ in range(5) for f in [rnd.randbytes(W * H)] * 4],
    }
    out, gate, man, inputs = tmp_path / "out", tmp_path / "gate", tmp_path / "manifest.tsv", tmp_path / "in"
    inputs.mkdir()
    frames = {}
    for cid, fr in made.items():
        _sample(out, "p", cid)
        frames[str(out / "p" / f"{cid}_p.mp4")] = fr
        if cid != "lost":
            frames[str(inputs / f"{cid}.mp4")] = scene
    man.write_text("".join(f"s3://b/clips/{c}.mp4\t{c}\tp\n" for c in made))
    _fake_decoder(monkeypatch, frames)
    _integrity(gate, man, out, inputs)
    copy = _doc(gate, "p", "copy")["checks"]["view_integrity"]
    assert copy["status"] == "ok" and copy["views"]["video"]["class"] == "ok" and copy["views"]["video"]["format"] == []
    assert copy["structure"] > 0.99 and copy["broken"] == []
    line, status = _decide(out, gate, man, capsys)
    verdicts = {c: (_doc(gate, "p", c)["verdict"], _doc(gate, "p", c)["failed"]) for c in made}
    # copy: degraded only because the evaluator does not run here
    assert verdicts == {
        "copy": ("degraded", []),
        "noise": ("reject", ["view_integrity: broken (video: noise)"]),
        "black": ("reject", ["view_integrity: broken (video: black)"]),
        "frozen": ("reject", ["view_integrity: broken (video: frozen)"]),
        "lost": ("reject", ["view_integrity: error"]),
        "held": ("reject", ["view_integrity: broken (video: noise)"]),
    }
    assert sorted(
        p.name for p in (gate / "rejected/p").glob("*.mp4") if "_control_" not in p.name and "_mask_" not in p.name
    ) == ["black_p.mp4", "frozen_p.mp4", "held_p.mp4", "lost_p.mp4", "noise_p.mp4"]
    assert status["status"] == "failed" and "lost_p: view_integrity" in status["reason"]
    assert line.splitlines()[-1].startswith("failed: accept 0, reject 5, degraded 1")
    assert status["checks"]["view_integrity"] == "on"


def test_view_integrity_keeps_a_fault_its_input_shows_and_only_warns_on_the_format(tmp_path, monkeypatch, capsys):
    rnd, scene = random.Random(11), [_scene(t) for t in range(20)]
    still, black = [scene[0]] * 20, [bytes(W * H)] * 20
    made = {
        "still": (still, still),
        "night": (black, black),
        "grainy": ([rnd.randbytes(W * H) for _ in scene], [rnd.randbytes(W * H) for _ in scene]),
        "short": (scene[:19], scene),
    }  # (output, input)
    out, gate, man, inputs = tmp_path / "out", tmp_path / "gate", tmp_path / "manifest.tsv", tmp_path / "in"
    inputs.mkdir()
    frames = {}
    for cid, (fr, ref) in made.items():
        _sample(out, "p", cid)
        frames[str(out / "p" / f"{cid}_p.mp4")], frames[str(inputs / f"{cid}.mp4")] = fr, ref
    man.write_text("".join(f"s3://b/clips/{c}.mp4\t{c}\tp\n" for c in made))
    _fake_decoder(monkeypatch, frames)
    _integrity(gate, man, out, inputs)
    _line, status = _decide(out, gate, man, capsys)
    got = {
        c: (
            _doc(gate, "p", c)["checks"]["view_integrity"]["views"]["video"]["class"],
            _doc(gate, "p", c)["failed"],
            [w for w in _doc(gate, "p", c)["warnings"] if w.startswith("view_integrity")],
        )
        for c in made
    }
    assert got == {
        "still": ("ok", [], []),
        "night": ("ok", [], []),
        "grainy": ("ok", [], []),
        "short": ("ok", [], ["view_integrity: video frames 19, requested 20"]),
    }
    assert status["status"] != "failed" and not (gate / "rejected").exists()


def test_view_integrity_without_ffmpeg_is_an_error_not_a_broken_view(tmp_path, monkeypatch):
    """An error fails the run. A broken view would only reject each sample."""
    monkeypatch.setattr(QG, "FFPROBE", str(tmp_path / "no-ffprobe"))
    monkeypatch.setattr(QG, "FFMPEG", str(tmp_path / "no-ffmpeg"))
    (tmp_path / "out.mp4").write_bytes(b"mp4")
    r = QG.integrity_result({"video": (str(tmp_path / "out.mp4"), None)}, {}, {})
    assert r["status"] == "error" and "FileNotFoundError" in r["error"]
    assert QG.judge({"view_integrity": r}, "cosmos3")[3] == ["view_integrity"]


def test_a_multiview_sample_with_a_broken_view_is_rejected_whole(tmp_path, monkeypatch, capsys):
    """Each view is checked against the same camera of the input. Rejects alone do not fail the gate."""
    rnd, scene = random.Random(3), [_scene(t) for t in range(29)]
    noise = [rnd.randbytes(W * H) for _ in scene]
    views = {"front_wide": "camera_front_wide_120fov", "rear": "camera_rear_tele_30fov"}
    out, gate, inputs = tmp_path / "out", tmp_path / "gate", tmp_path / "in"
    inputs.mkdir()
    (tmp_path / "views.tsv").write_text("".join(f"{v}\t{c}\n" for v, c in views.items()))
    frames = {str(inputs / f"{c}.mp4"): scene for c in views.values()}
    looks = {"p": {"front_wide": scene, "rear": noise}, "q": {"front_wide": noise, "rear": noise}}
    for preset, by_view in looks.items():
        (out / preset).mkdir(parents=True)
        for v, fr in [*by_view.items(), ("grid", scene)]:
            (out / preset / f"c_{preset}_{v}.mp4").write_bytes(b"mp4")
            frames[str(out / preset / f"c_{preset}_{v}.mp4")] = fr
    man = tmp_path / "manifest.tsv"
    man.write_text("".join(f"hf://ncore/c/\tc\t{p}\n" for p in looks))
    _fake_decoder(monkeypatch, frames)
    _integrity(
        gate,
        man,
        out,
        inputs,
        "--stage",
        "transfer-mv",
        "--views",
        "front_wide,rear",
        "--view-inputs",
        str(tmp_path / "views.tsv"),
        "--expect",
        "frames=29,fps=10,size=1280x720",
    )
    _line, status = _decide(out, gate, man, capsys, "--stage", "transfer-mv", "--views", "front_wide,rear")
    p, q = _doc(gate, "p", "c"), _doc(gate, "q", "c")
    assert (p["verdict"], p["failed"], p["warnings"]) == ("reject", ["view_integrity: broken (rear: noise)"], [])
    assert q["failed"] == ["view_integrity: broken (front_wide: noise)", "view_integrity: broken (rear: noise)"]
    assert p["video"] == "rejected/p/c_p_grid.mp4" and not any((out / "p").iterdir())
    assert sorted(f.name for f in (gate / "rejected/p").iterdir()) == [
        "c_p_front_wide.mp4",
        "c_p_grid.mp4",
        "c_p_rear.mp4",
    ]
    assert (status["status"], status["counts"]) == ("ok", {"accept": 0, "reject": 2, "degraded": 0})
    assert {c: v.split(":")[0] for c, v in status["checks"].items()} == {
        "hallucination": "n/a",
        "physical_plausibility": "n/a",
        "view_integrity": "on",
        "attribute": "off",
    }
    s = _summary(tmp_path, out, gate, man, "--views", "front_wide,rear")[1]["samples"][0]
    assert (s["verdict"], s["output"], s["views"]["rear"]) == (
        "reject",
        f"{S3}/rejected/p/c_p_grid.mp4",
        f"{S3}/rejected/p/c_p_rear.mp4",
    )


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs FFmpeg on PATH")
def test_view_integrity_reads_real_videos_with_ffmpeg(tmp_path, monkeypatch):
    """The FFmpeg calls of integrity on real H.264 files. The instances use Ubuntu's FFmpeg."""
    ff = shutil.which("ffmpeg")
    for name, src, vf in (
        ("in.mp4", "testsrc2=size=320x180:rate=10", []),
        ("noise.mp4", "color=gray:size=320x180:rate=10", ["-vf", "noise=alls=100:allf=t+u"]),
    ):
        args = ["-f", "lavfi", "-i", src, *vf, "-t", "2", "-pix_fmt", "yuv420p", str(tmp_path / name)]
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, timeout=120)
    monkeypatch.setattr(QG, "FFMPEG", ff)
    monkeypatch.setattr(QG, "FFPROBE", shutil.which("ffprobe"))
    refs: dict = {}
    copy = QG.view_result(str(tmp_path / "in.mp4"), str(tmp_path / "in.mp4"), None, refs)
    noise = QG.view_result(str(tmp_path / "noise.mp4"), str(tmp_path / "in.mp4"), None, refs)
    assert (copy["class"], copy["format"], copy["frames"]) == ("ok", [], 20) and copy["structure"] > 0.9
    assert (noise["class"], noise["reason"]) == ("broken", "noise")


# ---------------------------------------------------------------------------------------------------------
# calibrate (desktop)
# ---------------------------------------------------------------------------------------------------------
def _calibrate(tmp_path, labels: list[tuple[str, str]], *extra):
    f = tmp_path / "labels.csv"
    f.write_text("video,label\n" + "".join(f"{v},{lab}\n" for v, lab in labels))
    args = ["--labels", f, "--scores-root", tmp_path / "root", *extra]
    return run_python("-I", GATE_PY, "calibrate", *args, capture_output=True, text=True, timeout=60)


def _labelled(tmp_path, n_accept, n_reject, height=QG.ANALYSIS_HEIGHT):
    """Scores files and labels: accepted videos score high and look plausible."""
    labels, acc = [], {"hallucination": [], "physical_plausibility": []}
    for i in range(n_accept + n_reject):
        good, j = i < n_accept, i - n_accept
        h, b = (0.70 + 0.02 * i, -3.0 + 0.1 * i) if good else (0.40 + 0.02 * j, 0.5 + 0.1 * j)
        path = tmp_path / f"root/r1/scores/p/v{i}_p.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "analysis": {**ANALYSIS, "height": height},
                    "checks": {
                        "hallucination": {"status": "ok", "score": h},
                        "physical_plausibility": {"status": "ok", "bad_logit": b},
                    },
                }
            )
        )
        labels.append((f"r1/outputs/p/v{i}_p.mp4", "accept" if good else "reject"))
        if good:
            acc["hallucination"].append(h)
            acc["physical_plausibility"].append(b)
    return labels, acc


def test_calibrate_respects_the_cap_and_refuses_small_sets(tmp_path):
    labels, acc = _labelled(tmp_path, 15, 12)
    # an accepted video at another analysis size: not usable, so not counted
    other = tmp_path / "other"
    _labelled(other, 1, 0, height=1080)
    (tmp_path / "root/r1/scores/p/x_p.json").write_text((other / "root/r1/scores/p/v0_p.json").read_text())
    r = _calibrate(tmp_path, [*labels, ("r1/outputs/p/x_p.mp4", "accept")])
    assert r.returncode == 0, r.stdout + r.stderr
    loss = math.floor(0.1 * 15)
    for check, order in (("hallucination", sorted), ("physical_plausibility", lambda v: sorted(v, reverse=True))):
        t = order(acc[check])[loss]
        line = next(x for x in r.stdout.splitlines() if x.startswith(f"{check}: threshold"))
        assert f"threshold {t!r} " in line and f"loses {loss} of 15 accepted" in line and "catches 12 of 12" in line
        assert f'"{check}": {t!r}' in r.stdout.splitlines()[-1]
    assert r.stdout.splitlines()[-1].startswith("THRESHOLDS = {") and "x_p.mp4" not in r.stdout
    # under MIN_PER_CLASS per label: exit 1
    small, _ = _labelled(tmp_path / "small", QG.MIN_PER_CLASS - 1, 12)
    r = _calibrate(tmp_path / "small", small)
    assert r.returncode == 1 and r.stdout.count("refused") == len(QG.CHECKS) and "need 10 each" in r.stdout
    # bad label files: exit 2
    for bad in (
        [("r1/outputs/p/../../x.mp4", "accept")],
        [("r1/outputs/p/v0_p.mp4", "maybe")],
        [("r1/outputs/p/v0_p.mp4", "accept"), ("r1/rejected/p/v0_p.mp4", "reject")],
    ):
        r = _calibrate(tmp_path, bad)
        assert r.returncode == 2 and "ERROR" in r.stderr, bad


def _attribute_labelled(tmp_path, n_accept, n_accept_passed, n_reject, n_reject_failed):
    """Scores files with only an attribute result, and labels."""
    labels = []
    for i in range(n_accept + n_reject):
        good = i < n_accept
        passed = i < n_accept_passed if good else i - n_accept >= n_reject_failed
        path = tmp_path / f"root/r1/scores/p/a{i}_p.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"analysis": ANALYSIS, "checks": {"attribute": _attribute(passed)}}))
        labels.append((f"r1/outputs/p/a{i}_p.mp4", "accept" if good else "reject"))
    return labels


def test_calibrate_prints_the_attribute_agreement(tmp_path):
    """And an ENFORCE_ATTRIBUTE suggestion within the accept-loss cap."""
    labels = _attribute_labelled(tmp_path, 12, 11, 10, 8)
    r = _calibrate(tmp_path, labels)
    lines = r.stdout.splitlines()
    assert r.returncode == 0, r.stdout + r.stderr
    assert "attribute: enforcing it would catch 8 of 10 rejected, lose 1 of 12 accepted (cap 0.1)" in lines
    assert lines[-2] == "ENFORCE_ATTRIBUTE = True" and lines[-1].startswith("THRESHOLDS = {")
    strict = _calibrate(tmp_path, labels, "--max-accept-loss", "0.05")
    assert strict.stdout.splitlines()[-2] == "ENFORCE_ATTRIBUTE = False"
    small = _attribute_labelled(tmp_path / "small", QG.MIN_PER_CLASS - 1, QG.MIN_PER_CLASS - 1, 10, 8)
    r = _calibrate(tmp_path / "small", small)
    assert r.returncode == 1 and "attribute: refused (9 accept / 10 reject usable, need 10 each)" in r.stdout
    assert r.stdout.splitlines()[-2] == "ENFORCE_ATTRIBUTE = False"


# ---------------------------------------------------------------------------------------------------------
# records (run.json) and transfer_spec.py
# ---------------------------------------------------------------------------------------------------------
def _records(gate, commit=EVALUATOR, *extra) -> list[list[str]]:
    args = ["--gate", gate, "--s3", S3, "--evaluator-commit", commit, *extra]
    r = run_python(
        "-I", GATE_PY, "records", *args, capture_output=True, text=True, timeout=60, env={**os.environ, **PINS}
    )
    assert r.returncode == 0, r.stderr
    return [line.split("\t") for line in r.stdout.splitlines()]


def test_records_are_per_run_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(QG.THRESHOLDS, "hallucination", 0.8)
    for k, v in PINS.items():
        monkeypatch.setenv(k, v)
    out, gate, man = _layout(tmp_path, {("clipA", "p"): _ok(0.123456), ("clipB", "p"): _ok(0.987654)})
    _decide(out, gate, man, capsys)
    recs = _records(gate)
    text = json.dumps(recs)
    assert "clipA" not in text and "clipB" not in text and "0.123456" not in text, (
        "no per-video value leaves the bucket"
    )
    params = {r[1]: r[2] for r in recs if r[0] == "param"}
    assert params["quality_gate_status"] == "ok" and params["quality_checks"] == "hallucination,view_integrity"
    assert json.loads(params["quality_counts"]) == {"accept": 1, "reject": 1, "degraded": 0}
    assert json.loads(params["quality_thresholds"]) == {
        "hallucination": 0.8,
        "physical_plausibility": None,
        "view_integrity": None,
    }
    assert ["output", f"{S3}/scores/", "scores"] in recs and ["output", f"{S3}/rejected/", "rejected"] in recs
    assert ["code", "cosmos-evaluator", "https://github.com/NVIDIA/cosmos-evaluator", EVALUATOR] in recs
    assert not [r for r in recs if "vjepa2" in "".join(r)], "plausibility did not run"
    # no reject: no rejected/ pointer. Gate off: its status only.
    status = json.loads((gate / "status.json").read_text())
    assert not [
        r
        for r in QG.records({**status, "counts": {"accept": 2, "reject": 0, "degraded": 0}}, S3, "")
        if r[0] == "output" and r[2] == "rejected"
    ]
    assert QG.records({"status": "off", "reason": "multiview"}, S3, "") == [("param", "quality_gate_status", "off")]
    assert QG.records({}, S3, "") == [("param", "quality_gate_status", "degraded")]
    # plausibility on: its pins only at the pinned evaluator commit, else unknown (never "hf" with no revision)
    on = {**status, "checks": {"hallucination": "on", "physical_plausibility": "on"}}
    pinned = {r[1]: r for r in QG.records(on, S3, EVALUATOR) if r[0] in ("code", "model")}
    assert pinned["vjepa2"][3] == PINS["PIN_PLAUSIBILITY_VJEPA2_REF"]
    assert pinned["nvidia/physical-plausibility-evaluator"][2:] == (
        PINS["PIN_PLAUSIBILITY_CLASSIFIER_REV"],
        "hf-pinned-by-cosmos-evaluator",
    )
    assert pinned["vjepa2_1_vitl_dist_vitG_384"][2] == f"sha256:{PINS['PIN_PLAUSIBILITY_CHECKPOINT_SHA256']}"
    other = {r[1]: r for r in QG.records(on, S3, "f" * 40) if r[0] == "model"}
    assert all(r[2:] == ("", QG.UNPINNED_SOURCE) for r in other.values()) and len(other) == 2
    monkeypatch.delenv(QG.PINNED_EVALUATOR)  # no pins.env: stop, never record the pins as unknown
    with pytest.raises(SystemExit, match="PIN_EVALUATOR_REF is not set .pins.env not loaded"):
        QG.records(on, S3, EVALUATOR)
    # attribute on: Reason2 is recorded at its revision, and no answer leaves
    path = gate / "scores/p/clipB_p.json"
    path.write_text(
        json.dumps(
            {
                **_doc(gate, "p", "clipB"),
                "checks": {"hallucination": _ok(0.987654), "view_integrity": VI_OK, "attribute": _attribute(True)},
            }
        )
    )
    _decide(out, gate, man, capsys, "--presets", str(_presets(tmp_path, p=SNOW)))
    rev = "b" * 40
    recs = _records(gate, EVALUATOR, "--attribute-revision", rev)
    assert "snow" not in json.dumps(recs) and "clipB" not in json.dumps(recs)
    params = {r[1]: r[2] for r in recs if r[0] == "param"}
    assert params["quality_checks"] == "hallucination,view_integrity,attribute"
    assert json.loads(params["quality_thresholds"]) == {
        "hallucination": 0.8,
        "physical_plausibility": None,
        "view_integrity": None,
        "enforce_attribute": False,
    }
    assert ["model", PINS["PIN_ATTRIBUTE_MODEL_ID"], rev, "hf"] in recs


def test_preset_attribute_is_validated_and_never_reaches_the_spec():
    """Checked before a GPU starts: 2 to 4 options (A to D in quality_gate.py). The spec forbids unknown keys."""
    base = {"name": "p", "prompt": "snow", "edge": {"control_weight": 1.0}, "attribute": SNOW}
    TS.validate_preset(base)
    for bad in (
        {**SNOW, "options": ["snow"]},
        {**SNOW, "options": ["a", "b", "c", "d", "snow"]},
        {**SNOW, "options": ["clear", " ", "snow"]},
        {**SNOW, "options": ["snow", "Snow "]},
        {**SNOW, "expected": "hail"},
        {**SNOW, "extra": 1},
        {k: v for k, v in SNOW.items() if k != "question"},
    ):
        with pytest.raises(TS.PresetError):
            TS.validate_preset({**base, "attribute": bad})
    assert "attribute" not in TS.build_spec(base, "n", "in.mp4")


def _guardrail_log(path, names):
    path.write_text(
        "".join(
            f"[{i}/{len(names)}] Processing sample {n}\n" + "\n".join(TS.GUARDRAIL_RAN) + "\n"
            for i, n in enumerate(names, 1)
        )
    )


def _summary(tmp_path, out, gate, man, *extra):
    args = ["--run-id", "r1", "--s3", S3, "--manifest", man, "--outputs", out, "--gate", gate, *extra]
    r = run_python(
        "-I", SPEC_PY, "summary", *args, "--out", tmp_path / "summary.json", capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    return r.stdout.split(), json.loads((tmp_path / "summary.json").read_text())


def test_summary_and_aggregate_read_the_gate(tmp_path, monkeypatch, capsys):
    """A rejected sample keeps ok (generation worked), so consumers read verdict."""
    monkeypatch.setitem(QG.THRESHOLDS, "hallucination", 0.8)
    out, gate, man = _layout(tmp_path, {("a", "p"): _ok(0.5), ("b", "p"): _ok(0.9)})
    _guardrail_log(out / "p/debug.log", ["a_p", "b_p"])
    _decide(out, gate, man, capsys)
    stdout, doc = _summary(tmp_path, out, gate, man)
    assert stdout == ["2", "2", "on"]
    a, b = doc["samples"]
    assert (a["ok"], a["verdict"], a["output"]) == (True, "reject", f"{S3}/rejected/p/a_p.mp4")
    assert (b["ok"], b["verdict"], b["output"]) == (True, "accept", f"{S3}/outputs/p/b_p.mp4")
    assert doc["quality_gate"] == json.loads((gate / "status.json").read_text())
    clips = tmp_path / "clips.txt"
    clips.write_text("s3://b/clips/a.mp4\ns3://b/clips/b.mp4\n")
    jobs = tmp_path / "jobs.tsv"
    jobs.write_text(f"0\t0\ti-1\t{clips}\t{tmp_path / 'summary.json'}\n")
    args = ["--jobs", jobs, "--presets", "p", "--out", tmp_path / "all.json"]
    r = run_python("-I", SPEC_PY, "aggregate", *args, capture_output=True, text=True, timeout=60)
    agg = json.loads((tmp_path / "all.json").read_text())
    assert r.returncode == 0, "rejects do not fail the fan-out"
    assert (agg["samples_ok"], agg["samples_accepted"], agg["samples_rejected"], agg["samples_degraded"]) == (
        2,
        1,
        1,
        0,
    )
    assert agg["jobs"][0]["summary"]["quality_gate"] == "ok" and "rejected 1" in r.stdout
    # the gate left no status.json: degraded, not silently passed
    (gate / "status.json").unlink()
    assert _summary(tmp_path, out, gate, man)[1]["quality_gate"] == {"status": "degraded", "reason": "no status.json"}


# ---------------------------------------------------------------------------------------------------------
# scripts/run_transfer.sh wiring
# ---------------------------------------------------------------------------------------------------------
def test_runner_runs_the_gate_between_inference_and_upload():
    """Setup runs in the background during inference. The gate steps end UPLOAD_MARGIN before the guard and run
    without the HF token. decide has no timeout."""
    code = code_only((ROOT / "scripts/run_transfer.sh").read_text())
    lines = code.splitlines()
    start, infer = code.index("( qg_setup ) >>"), code.index('timeout "${LEFT}m" python examples/inference.py')
    loop_end, score = code.index("\ndone\n", infer), code.index('"$QGP" score')
    integrity, attributes = code.index('"$QGP" integrity'), code.index('"$QGP" attributes')
    decide, upload = code.index('"$QGP" decide'), code.index('aws s3 sync "$OUT_DIR/" "$S3/outputs/"')
    mv_infer, mv_check = (
        code.index("examples/multiview.py"),
        code.index('"$SPEC_PY" mv-checkpoint --outputs "$OUT_DIR"'),
    )
    assert (
        mv_infer < mv_check < integrity and start < infer < loop_end < integrity < score < attributes < decide < upload
    )
    assert "exit 1" in code[mv_check : code.index("\n  fi\n", mv_check)], "a wrong checkpoint fails before the upload"
    run = code[code.rindex("LEFT=$(( GUARD_END - UPLOAD_MARGIN * 60", 0, integrity) : integrity]
    assert 'timeout "${LEFT}s" python3 -I' in run and "--stage transfer-mv" in run and "mv-expect" in run
    assert "qg_status off multiview" not in code, "multiview is gated by view_integrity"
    decide_args = code[decide : code.index("\n", code.index("\n", decide) + 1)]
    assert 'DECIDE=(--stage transfer-mv --views "$MV_VIEWS")' in code and '${DECIDE[@]+"${DECIDE[@]}"}' in decide_args
    assert 'qg_status failed "decide failed"' in decide_args
    assert 'case "$QG_NOTE" in failed:*) QG_FAILED=1' in code and '[ "$QG_FAILED" = 0 ] && [ "$RC" -eq 0 ]' in code
    assert "timeout" not in next(line for line in lines if '"$QGP" decide' in line)
    run = code[code.index('( cd "$QG/work"') : score]
    assert "env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN" in run and 'timeout "${LEFT}s"' in run
    # Reason2 downloads at its pin in setup (the one gate step with the token) and loads offline without it
    run = code[code.rindex('( cd "$QG/work"', 0, attributes) : attributes]
    assert "env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE=1" in run and 'timeout "${LEFT}s"' in run
    reason2 = code[code.index("qg_reason2() {") : code.index("\n}\n", code.index("qg_reason2() {"))]
    assert 'download "$PIN_ATTRIBUTE_MODEL_ID" --revision "$R2_REV"' in reason2
    assert "GUARD_END - UPLOAD_MARGIN * 60" in reason2 and 'pinned_rev "$PIN_ATTRIBUTE_MODEL_ID")' in code
    decide_line = next(line for line in lines if '"$QGP" decide' in line)
    assert '--presets "$SPEC_DIR/presets"' in decide_line and "${PROMPT_TEXT:+--free-prompt}" in decide_line
    assert '--attribute-revision "$R2_REV"' in code
    step = code[code.index("qg_step() {") : code.index("qg_setup() {")]
    assert 'env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u VIRTUAL_ENV nice -n 10 timeout "${left}s" "$@"' in step
    assert "GUARD_END - UPLOAD_MARGIN * 60" in step
    setup = code[code.index("qg_setup() {") : code.index("\n}\n", code.index("qg_setup() {"))]
    for cmd in ("git clone", "fetch -q origin", "checkout -q", "lfs pull", "uv venv", "pip install", "tar -xzf"):
        line = next(x for x in setup.splitlines() if cmd in x)
        assert 0 <= line.find("qg_step ") < line.index(cmd), f"{cmd} runs outside qg_step: {line}"
    assert 'touch "$QG/setup.ok" && { [ "$QG_ATTR" = 0 ] || qg_reason2; }' in setup
    assert "for d in rejected scores; do" in code and 'aws s3 sync "$QG/$d/" "$S3/$d/" --quiet' in code
    # every guard sets GUARD_END
    for i, line in enumerate(lines):
        if 'sudo shutdown -h +"$GUARD_MIN"' in line:
            assert lines[i + 1].lstrip().startswith("GUARD_END=$(( $(date +%s) + GUARD_MIN * 60 ))"), line
    assert '--gate "$QG"' in code and "SUCCESS: $OK/$TOTAL augmented video(s) synced; quality gate $QG_NOTE" in code
    assert script_default("scripts/run_transfer.sh", "EVALUATOR_REF") == EVALUATOR


def test_checkers_call_the_evaluator_with_its_pinned_signatures(monkeypatch, tmp_path):
    """The stand-ins copy the signatures of cosmos-evaluator at EVALUATOR_REF (checks/hallucination/processor.py,
    checks/physical_plausibility/processor.py). A mismatch is a TypeError on the GPU instance, which leaves every
    video degraded."""
    seen = []

    class Hallucination:
        def __init__(self, params, config_dir=None, verbose="INFO"):
            seen.append(("h", params, config_dir))

        def process(self, clip_id, original_video_path, augmented_video_path, cancel_event=None):
            return {"clip_id": clip_id, "score": 0.9, "a": original_video_path, "b": augmented_video_path}

    class Plausibility:
        def __init__(self, params=None, *, encoder=None, checkpoint_uri=None, config_dir=None):
            seen.append(("p", params, config_dir))

        def process(self, clip_id, video_path, *, bad_threshold=None):
            return {"clip_id": clip_id, "bad_logit": 0.1, "v": video_path}

    for name, cls in (
        ("checks.hallucination.processor", Hallucination),
        ("checks.physical_plausibility.processor", Plausibility),
    ):
        mod = types.ModuleType(name)
        setattr(mod, "HallucinationProcessor" if cls is Hallucination else "PhysicalPlausibilityProcessor", cls)
        monkeypatch.setitem(sys.modules, name, mod)
    assert QG.hallucination_checker("cfg")("in.nut", "/w/c_p.nut") == {
        "clip_id": "c_p",
        "score": 0.9,
        "a": "in.nut",
        "b": "/w/c_p.nut",
    }
    assert QG.plausibility_checker("cfg")("/w/c_p.nut") == {"clip_id": "c_p", "bad_logit": 0.1, "v": "/w/c_p.nut"}
    assert seen == [("h", None, "cfg"), ("p", None, "cfg")]

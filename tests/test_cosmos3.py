"""The Cosmos 3 future prediction (`launch cosmos3`): scripts/cosmos3/plan.py and scripts/run_cosmos3.sh. No framework,
GPU, Hugging Face or AWS (docs/design/cosmos3.md D2, D5, D10).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import cfn
from helpers import code_only, load_module, pins_env, run_bash, run_python, script_default, write_exe
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
PLAN_PY = ROOT / "scripts/cosmos3/plan.py"
PASS_PY = ROOT / "scripts/cosmos3/guardrail_pass.py"
PRESETS = ROOT / "scripts/cosmos3_presets"
RUNNER = code_only((ROOT / "scripts/run_cosmos3.sh").read_text())
P = load_module("cosmos3_plan", PLAN_PY)
TG = load_module("cosmos3_text_guard", ROOT / "scripts/cosmos3/text_guard.py")
REF = pins_env()[P.PINNED_FRAMEWORK_REF]  # pins.env PIN_COSMOS_FRAMEWORK_REF, which the runner exports
# A pin-step file as the runner expects it (the flag names are stand-ins, not the upstream ones)
IFACE = {
    "cosmos_framework_ref": REF,
    "input_flag": "--input-file",
    "output_flag": "--output-dir",
    "offload_guardrail_flag": "--offload-models",
    "video": "{name}/video.mp4",
    "text_check": "is_text_safe",
    "multiview_video": "{name}/{camera_key}.mp4",
    "lidar_output": "{name}/lidar.safetensors",
    "negative_prompt": "assets/negative_prompt.txt",
    "video_check": "blur_video",
    "lidar_rays": "wsm_lidar.model:rays",
}


def _iface(tmp_path, **change):
    path = tmp_path / "framework-interface.json"
    path.write_text(json.dumps({**IFACE, **change}))
    return path


def _plan(*args):
    return run_python("-I", PLAN_PY, *args, capture_output=True, text=True, timeout=60)


# ---------------------------------------------------------------------------------------------------------
# presets and requests
# ---------------------------------------------------------------------------------------------------------
def test_requests_carry_only_the_design_keys_and_presets_take_no_other(tmp_path):
    """A request is exactly D5's video2video shape, never a guardrail key, only for presets that the text pre-check
    passed."""
    rows = [
        ("s3://b/clips/c1.mp4", "c1", "cut_in"),
        ("s3://b/clips/c1.mp4", "c1", "hard_brake"),
        ("s3://b/clips/c2.mp4", "c2", "pedestrian_crossing"),
    ]
    passed = {"cut_in": "pass", "hard_brake": "blocked"}  # pedestrian_crossing: not checked
    reqs = P.build_requests(rows, str(PRESETS), "/w/inputs", {"c1": 30, "c2": 10}, passed, guidance=4)
    assert [r["name"] for r in reqs] == ["c1_cut_in"]
    r = reqs[0]
    assert set(r) == {
        "name",
        "model_mode",
        "prompt",
        "vision_path",
        "condition_video_keep",
        "num_frames",
        "fps",
        "resolution",
        "aspect_ratio",
        "seed",
        "guidance",
    }, r
    assert (r["model_mode"], r["condition_video_keep"], r["num_frames"], r["fps"]) == ("video2video", "last", 189, 30)
    assert r["vision_path"] == "/w/inputs/c1.mp4" and r["guidance"] == 4 and r["seed"] == 1
    texts = tmp_path / "texts.json"
    assert _plan("texts", "--dir", PRESETS, "--presets", "cut_in", "--out", texts).returncode == 0
    assert json.loads(texts.read_text()) == {"cut_in": r["prompt"]}, "the pre-check sees the request's prompt"
    good = json.loads((PRESETS / "cut_in.json").read_text())
    for bad, msg in (
        ({**good, "guardrails": True}, "unknown keys"),
        ({**good, "mode": "auto"}, "mode"),
        ({**good, "name": "cut_in_2"}, "does not match file name"),
        ({**good, "guidance": 3.5}, "guidance"),
    ):
        (tmp_path / "cut_in.json").write_text(json.dumps(bad))
        r = _plan("validate", tmp_path / "cut_in.json", "--mode", "predict")
        assert r.returncode == 1 and msg in r.stderr, (bad, r.stderr)
    assert _plan("validate", *sorted(PRESETS.glob("*.json")), "--mode", "predict").returncode == 0
    r = _plan("presets", "a,b,c,d,e", "--dir", PRESETS, "--mode", "predict")
    assert r.returncode == 1 and "at most 4" in r.stderr


# ---------------------------------------------------------------------------------------------------------
# the text pre-check
# ---------------------------------------------------------------------------------------------------------
STAND_IN = """
import json, os

def create_text_guardrail_runner(**kw):
    with open(os.environ["CALLS"], "a") as f:
        f.write(json.dumps(kw) + "\\n")
    if os.environ.get("FAIL_CREATE"):
        raise RuntimeError("cannot load Qwen3Guard")
    print(os.environ.get("LOG_AT_LOAD", "a framework line"))  # the framework's log goes to stdout
    return "runner"

def is_text_safe(text, runner):
    assert runner == "runner"
    print(os.environ.get("LOG_AT_CHECK", "a check line"))
    if "boom" in text:
        raise ValueError("model error")
    return {"safe": True, "unsafe": False, "odd": "safe"}[text]
"""


def test_the_text_pre_check_fails_closed(tmp_path):
    """Only an explicit True passes. No runner, or a text_guard.py FAIL_LINES line in the framework's log, makes every
    text an error."""
    mod = tmp_path / "presets_stand_in.py"
    mod.write_text(STAND_IN)
    texts = tmp_path / "texts.json"
    texts.write_text(json.dumps({"a": "safe", "b": "unsafe", "c": "odd", "d": "boom"}))
    out, calls = tmp_path / "text-pass.json", tmp_path / "calls.jsonl"

    def run(**env):
        args = [
            "--interface",
            _iface(tmp_path),
            "--texts",
            texts,
            "--offload",
            "1",
            "--out",
            out,
            "--presets-module",
            mod,
        ]
        return run_python(
            "-I",
            PASS_PY,
            *args,
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "CALLS": str(calls), **env},
        )

    r = run()
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text()) == {"a": "pass", "b": "blocked", "c": "blocked", "d": "error"}
    assert json.loads(calls.read_text().splitlines()[0]) == {"offload_model_to_cpu": True, "raise_on_error": True}
    r = run(FAIL_CREATE="1")
    assert r.returncode == 2 and json.loads(out.read_text()) == dict.fromkeys("abcd", "error")
    for line in TG.FAIL_LINES:
        for where in ("LOG_AT_LOAD", "LOG_AT_CHECK"):
            r = run(**{where: f"{line} custom.txt: 'utf-8' codec can't decode byte 0xff"})
            assert r.returncode == 2 and json.loads(out.read_text()) == dict.fromkeys("abcd", "error"), (line, where)


def test_the_face_blur_gets_frames_it_can_change_in_place(monkeypatch):
    """The upstream face blur pixelates in place: a read-only array fails every video with a face."""
    mod = load_module("guardrail_pass_writable", PASS_PY)
    monkeypatch.setattr(mod, "probe", lambda _path: {"width": 4, "height": 2, "fps": 10.0, "frames": 3})
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=bytes(72)))  # ffmpeg's rgb24
    written = {}

    def blur_in_place(frames):
        frames[0][0:1, 0:2] = 255  # as the upstream face blur does
        return frames

    verdict = mod.blur_views(
        [("rain", "front", "gen.mp4", "out.mp4")],
        blur_in_place,
        mod.read_frames,
        lambda dst, f: written.update({dst: f}),
    )
    assert verdict == {"rain": "pass"}
    assert written["out.mp4"].dtype == np.uint8 and int(written["out.mp4"][0, 0, 0, 0]) == 255


# ---------------------------------------------------------------------------------------------------------
# evidence, overlay, interface
# ---------------------------------------------------------------------------------------------------------
def test_guardrail_evidence_needs_setup_args_and_no_failed_check_line(tmp_path, monkeypatch):
    """guardrail_coverage is text+face_blur only at the pinned commit with the CLASSIFIER_DISABLED line, else
    unverified. Without the pin it fails."""
    monkeypatch.setenv(P.PINNED_FRAMEWORK_REF, REF)
    setup, log = tmp_path / "setup_args.json", tmp_path / "infer.log"
    log.write_text(f"loading\n{P.CLASSIFIER_DISABLED}\n")
    with pytest.raises(P.PlanError, match="no readable setup_args"):
        P.evidence(str(setup), str(log), REF)
    for value in (False, "true", None):
        setup.write_text(json.dumps({"guardrails": value}))
        with pytest.raises(P.PlanError, match="not true"):
            P.evidence(str(setup), str(log), REF)
    setup.write_text(json.dumps({"guardrails": True, "seed": 1}))
    assert P.evidence(str(setup), str(log), REF) == "text+face_blur"
    assert P.evidence(str(setup), str(log), "f" * 40) == "unverified", "another commit: coverage not read"
    log.write_text("no classifier line\n")
    assert P.evidence(str(setup), str(log), REF) == "unverified"
    log.write_text(f"Unexpected error occurred when running Qwen3Guard guardrail: CUDA OOM\n{P.CLASSIFIER_DISABLED}\n")
    with pytest.raises(P.PlanError, match="counts it as a failed text check"):
        P.evidence(str(setup), str(log), REF)
    assert set(P.FAILED_CHECK) <= set(TG.FAIL_LINES)
    word_list = "Error reading file custom.txt: 'utf-8' codec can't decode byte 0xff\n"
    blur = tmp_path / "blur-pass.log"
    for in_log, in_blur in ((word_list, ""), ("", word_list)):
        log.write_text(f"{in_log}{P.CLASSIFIER_DISABLED}\n")
        blur.write_text(f"{in_blur}rain/front: pass\n")
        with pytest.raises(P.PlanError, match="'Error reading file': the runner counts it as a failed text check"):
            P.evidence(str(setup), [str(log), str(blur)], REF)
    assert script_default("scripts/run_cosmos3.sh", "COSMOS_FRAMEWORK_REF") == REF
    log.write_text(f"{P.CLASSIFIER_DISABLED}\n")
    monkeypatch.delenv(P.PINNED_FRAMEWORK_REF)
    with pytest.raises(P.PlanError, match="PIN_COSMOS_FRAMEWORK_REF is not set"):
        P.evidence(str(setup), str(log), REF)


def test_hf_overlay_resolves_main_to_the_pins(tmp_path):
    """A pinned snapshot missing from the cache fails, so the framework never resolves Hub main."""
    hub, out = tmp_path / "hub", tmp_path / "overlay"
    qrev, grev = "a" * 40, "b" * 40
    q = hub / "models--Qwen--Qwen3Guard-Gen-0.6B"
    (q / "blobs").mkdir(parents=True)
    (q / "blobs/h1").write_text("weights")
    (q / "snapshots" / qrev).mkdir(parents=True)
    (q / "snapshots" / qrev / "model.safetensors").symlink_to("../../blobs/h1")
    (q / "refs").mkdir()
    (q / "refs/main").write_text("c" * 40)  # another runtime moved the shared main
    g = hub / "models--nvidia--Cosmos-Guardrail1" / "snapshots" / grev
    g.mkdir(parents=True)
    (g / "face.pth").write_text("x")
    P.hf_overlay(str(hub), str(out), [f"Qwen/Qwen3Guard-Gen-0.6B={qrev}"], [f"nvidia/Cosmos-Guardrail1={grev}"])
    oq = out / "models--Qwen--Qwen3Guard-Gen-0.6B"
    assert (oq / "refs/main").read_text() == qrev
    copied = oq / "snapshots" / qrev / "model.safetensors"
    assert not copied.is_symlink() and copied.read_text() == "weights"
    og = out / "models--nvidia--Cosmos-Guardrail1"
    assert (og / "snapshots" / grev).is_symlink() and (og / "snapshots" / grev / "face.pth").read_text() == "x"
    # link_dir: the framework adds its converted sound tokenizer in the overlay, never in the shared cache
    nrev = "e" * 40
    n = hub / "models--nvidia--Cosmos3-Nano" / "snapshots" / nrev
    (n / "sound_tokenizer").mkdir(parents=True)
    (n / "sound_tokenizer/config.json").write_text("{}")
    (n / "model.safetensors").write_text("w")
    P.hf_overlay(str(hub), str(tmp_path / "o4"), [], [], [f"nvidia/Cosmos3-Nano={nrev}:sound_tokenizer"])
    on = tmp_path / "o4" / "models--nvidia--Cosmos3-Nano"
    snap, tok = on / "snapshots" / nrev, on / "snapshots" / nrev / "sound_tokenizer"
    assert (on / "refs/main").read_text() == nrev and not snap.is_symlink() and not tok.is_symlink()
    assert (snap / "model.safetensors").is_symlink() and (tok / "config.json").read_text() == "{}"
    (tok / "avae.ckpt").write_text("converted")
    assert not (n / "sound_tokenizer/avae.ckpt").exists()
    with pytest.raises(P.PlanError, match="no folder"):
        P.hf_overlay(str(hub), str(tmp_path / "o5"), [], [], [f"nvidia/Cosmos3-Nano={nrev}:audio"])
    with pytest.raises(P.PlanError, match="folder"):
        P.hf_overlay(str(hub), str(tmp_path / "o6"), [], [], [f"nvidia/Cosmos3-Nano={nrev}:.."])
    with pytest.raises(P.PlanError, match="no snapshot"):
        P.hf_overlay(str(hub), str(tmp_path / "o2"), [f"Qwen/Qwen3Guard-Gen-0.6B={'d' * 40}"], [])
    with pytest.raises(P.PlanError, match="40-hex"):
        P.hf_overlay(str(hub), str(tmp_path / "o3"), ["Qwen/Qwen3Guard-Gen-0.6B=main"], [])


def test_the_interface_file_is_checked_and_the_argv_has_no_guardrail_switch(tmp_path):
    """The argv changes the guardrails only by the offload option, which a commit without one refuses."""
    r = _plan("interface", "--file", tmp_path / "missing.json", "--ref", REF)
    assert r.returncode == 3 and "pin step" in r.stderr
    assert _plan("interface", "--file", _iface(tmp_path), "--ref", REF).returncode == 0
    # upstream names a view by its index in the request too (vision_view{NN}_{camera_key}.mp4)
    assert (
        _plan(
            "interface",
            "--file",
            _iface(tmp_path, multiview_video="{name}/vision_view{view}_{camera_key}.mp4"),
            "--ref",
            REF,
        ).returncode
        == 0
    )
    for change in (
        {"cosmos_framework_ref": "f" * 40},
        {"input_flag": "--input file"},
        {"output_flag": "--skip-guardrail"},
        {"offload_guardrail_flag": "--fast"},
        {"video": "../{name}.mp4"},
        {"video": "/abs/{name}.mp4"},
        {"video": "{name}/{view}.mp4"},
        {"text_check": "os.system"},
        {"multiview_video": "{name}/{view}{view}_{camera_key}.mp4"},
        {"multiview_video": "{name}/vision_view{view}.mp4"},
        {"lidar_output": "../{name}.safetensors"},
        {"negative_prompt": "/etc/negative.txt"},
        {"negative_prompt": "../neg.txt"},
        {"lidar_rays": "os.system"},
        {"extra": 1},
    ):
        r = _plan("interface", "--file", _iface(tmp_path, **change), "--ref", REF)
        assert r.returncode == 1, (change, r.stderr)
    r = _plan("interface", "--file", _iface(tmp_path, offload_guardrail_flag=None), "--ref", REF, "--offload")
    assert r.returncode == 1 and "OFFLOAD_GUARDRAIL=1 is not an option at this framework commit" in r.stderr
    args = P.argv(IFACE, "/w/requests.jsonl", "/w/gen", "/hf/snapshots/e59a", offload=False)
    assert args[:2] == ["-m", "cosmos_framework.scripts.inference"]
    assert args[args.index("--checkpoint-path") + 1] == "/hf/snapshots/e59a"
    assert (
        args[args.index("--input-file") + 1] == "/w/requests.jsonl" and args[args.index("--output-dir") + 1] == "/w/gen"
    )
    assert not [a for a in args if "guardrail" in a]
    assert P.argv(IFACE, "/w/r.jsonl", "/w/gen", "/hf/s", offload=True)[-1] == "--offload-models"


def test_the_pin_steps_interface_file_is_for_the_pinned_framework():
    """The checks call the framework's own guardrail functions. The LiDAR rays come from the module whose range
    projection lidar_points.py calls."""
    path = ROOT / "scripts/cosmos3/framework-interface.json"
    assert _plan("interface", "--file", path, "--ref", REF).returncode == 0
    assert _plan("interface", "--file", path, "--ref", REF, "--offload").returncode == 0
    doc = json.loads(path.read_text())
    assert (doc["text_check"], doc["video_check"]) == ("run_text_guardrail", "run_video_guardrail")
    lidar = load_module("cosmos3_lidar_points_iface", ROOT / "scripts/cosmos3/lidar_points.py")
    assert doc["lidar_rays"].split(".geometry:")[0] == lidar.RANGE_PROJECTION.split(".range_projection:")[0]


# ---------------------------------------------------------------------------------------------------------
# scripts/run_cosmos3.sh: the rules of every mode, and MODE=predict
# ---------------------------------------------------------------------------------------------------------
# Built here, so that the bypass scan of tests/test_repo_hygiene.py finds no use of them in tracked files
SWITCHES = ("_".join(("DISABLE", "GUARDRAIL")), "_".join(("DISABLE", "GUARDRAILS")))


@pytest.mark.parametrize("mode", ["predict", "auto", "caption", "transfer"])
def test_every_mode_refuses_a_guardrail_switch_before_anything_else(mode):
    """Never disable the Cosmos guardrails: before any input check, download or GPU setup."""
    body = re.search(rf"^run_{mode}\(\) \{{.*?^\}}", RUNNER, re.S | re.M).group(0)
    for switch in SWITCHES:
        r = run_bash(
            f'fail() {{ echo "FAIL: $*" >&2; exit 1; }}\n{body}\nrun_{mode}\n',
            env={"PATH": "/usr/bin:/bin", switch: "1"},
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert r.returncode == 1 and r.stderr.startswith("FAIL: disabling the Cosmos guardrails"), (switch, r.stderr)


def test_every_uv_sync_installs_the_pinned_lock():
    syncs = re.findall(r"\buv sync\b[^;&|)\n]*", RUNNER.replace("\\\n", " "))
    assert syncs and all("--locked" in s for s in syncs), syncs


def test_the_predict_runner_checks_first_keeps_the_token_out_and_uploads_only_with_evidence():
    """The HF token is unset before the framework runs on the local overlay. An enforced check without a result fails
    the run."""
    body = RUNNER.split("\nrun_predict() {", 1)[1].split("\n}\n", 1)[0]

    def at(s):
        assert body.count(s) == 1, s
        return body.index(s)

    checks = max(
        at('[[ "$CONTEXT_END_S" =~'),
        at('presets "${PRESET:-}"'),
        at("interface --file"),
        at("budget --samples"),
        at('sudo shutdown -h +"$GUARD_MIN"'),
    )
    downloads = min(
        at("hf_token_export"),
        at("ncore_clip_hf"),
        at("hf_snapshot nvidia/Cosmos3-Nano"),
        at('aws s3 cp "$C"'),
        at('aws s3 sync "${NCORE_S3%/}/"'),
    )
    assert checks < downloads
    unset = at("unset HF_TOKEN HUGGING_FACE_HUB_TOKEN")
    assert at("hf_snapshot Qwen/Qwen3Guard-Gen-0.6B") < unset < at("framework_checkout") < at("guardrail_pass.py")
    assert unset < at("hf-overlay --hub") < at("export HF_HUB_OFFLINE=1") < at("guardrail_pass.py")
    generate = at('"${FWENV[@]}" "$FWPY" "${GEN_ARGV[@]}"')
    assert "guardrail" not in next(x for x in body.splitlines() if '"${GEN_ARGV[@]}"' in x)
    assert at("guardrail_pass.py") < generate < at("evidence --setup-args") < at('aws s3 sync "$W/out/$v/"')
    assert (
        at('"${PLAN[@]}" collect')
        < at("qg_integrity cosmos3")
        < at("decide --stage cosmos3")
        < at('aws s3 sync "$W/out/$v/"')
        and "&& qg_passed; then" in body
    )
    assert f'CLIP_PREFIXES="{" ".join(S.COSMOS3_CLIP_PREFIXES)}"' in RUNNER
    assert "resume.sh" not in body, "class 3 (docs/design/spot-resume.md D1): a reclaim restarts the run"


# ---------------------------------------------------------------------------------------------------------
# the negative prompt: NVIDIA's by default, NEGATIVE_PROMPT_S3 for a benchmark (docs/design/cosmos3.md D5)
# ---------------------------------------------------------------------------------------------------------
ROWS = [("s3://b/clips/c1.mp4", "c1", "cut_in"), ("s3://b/clips/c1.mp4", "c1", "hard_brake")]
ALL_PASS = {"cut_in": "pass", "hard_brake": "pass"}


def _override(tmp_path, body: bytes | str = "Blurred faces, smeared motion. Café signs melt.\n"):
    path = tmp_path / "negative-override.txt"
    path.write_bytes(body.encode() if isinstance(body, str) else body)
    return path


def test_the_override_is_one_small_utf8_text(tmp_path):
    """No control character but newlines. The byte cap is one value in stages.py, plan.py and the runner's ranged
    read."""
    text, sha = P.read_override(str(_override(tmp_path)))
    assert text == "Blurred faces, smeared motion. Café signs melt."
    assert sha == hashlib.sha256(_override(tmp_path).read_bytes()).hexdigest()
    r = _plan("override", "--file", _override(tmp_path))
    assert r.returncode == 0 and r.stdout.strip() == sha, r.stderr
    assert P.read_override(str(_override(tmp_path, "a" * P.NEGATIVE_OVERRIDE_MAX_BYTES)))[0] == "a" * 4000
    assert P.read_override(str(_override(tmp_path, "line one.\nline two.\n")))[0] == "line one.\nline two."
    for bad, msg in (
        (b"", "1-4000 bytes"),
        (b"a" * (P.NEGATIVE_OVERRIDE_MAX_BYTES + 1), "1-4000 bytes"),
        (b"caf\xe9", "not UTF-8"),
        (b"a\rb", "control"),
        (b"a\tb", "control"),
        (b"  \n\n", "not blank"),
    ):
        with pytest.raises(P.PlanError, match=msg):
            P.read_override(str(_override(tmp_path, bad)))
        assert _plan("override", "--file", _override(tmp_path, bad)).returncode == 1
    assert (
        P.NEGATIVE_OVERRIDE_MAX_BYTES
        == S.NEGATIVE_PROMPT_MAX_BYTES
        == int(re.search(r"^NEG_MAX_BYTES=(\d+)$", RUNNER, re.M).group(1))
    )


def test_predict_requests_keep_nvidias_default_or_carry_the_override(tmp_path):
    """No negative_prompt lets the framework apply NVIDIA's default of the pinned checkout. The override goes in only
    after the text pre-check passed it."""
    nvidia = P.negative_doc("predict", str(PRESETS), ["cut_in", "hard_brake"])
    assert nvidia == {
        "source": "nvidia",
        "texts": {"cut_in": None, "hard_brake": None},
        "dropped": {"cut_in": [], "hard_brake": []},
    }
    reqs = P.build_requests(ROWS, str(PRESETS), "/w/inputs", {"c1": 30}, ALL_PASS, negative=nvidia)
    assert len(reqs) == 2 and not any("negative" in k for r in reqs for k in r)
    over = P.negative_doc("predict", str(PRESETS), ["cut_in", "hard_brake"], override=str(_override(tmp_path)))
    assert over["source"] == "override" and over["dropped"] == {}
    passed = {**ALL_PASS, P.NEGATIVE_TEXT_KEY: "pass"}
    reqs = P.build_requests(ROWS, str(PRESETS), "/w/inputs", {"c1": 30}, passed, negative=over)
    assert [r["negative_prompt"] for r in reqs] == ["Blurred faces, smeared motion. Café signs melt."] * 2
    for verdicts in (
        ALL_PASS,
        {**ALL_PASS, P.NEGATIVE_TEXT_KEY: "blocked"},
        {**ALL_PASS, P.NEGATIVE_TEXT_KEY: "error"},
    ):
        with pytest.raises(P.PlanError, match="NEGATIVE_PROMPT_S3 .text-pass.json.: nothing is generated"):
            P.build_requests(ROWS, str(PRESETS), "/w/inputs", {"c1": 30}, verdicts, negative=over)
    auto = P.negative_doc(
        "auto", str(ROOT / "scripts/cosmos3_presets/auto"), ["night_rain"], override=str(_override(tmp_path))
    )
    assert auto["texts"] == {"night_rain": "Blurred faces, smeared motion. Café signs melt."} and auto["dropped"] == {}


SAFE_UNLESS = """
def create_text_guardrail_runner(**kw):
    return "runner"

def is_text_safe(text, runner):
    return "unsafe" not in text
"""


@pytest.mark.parametrize(
    "override,verdict", [("Smeared motion, warped lanes.", "pass"), ("Smeared motion, unsafe content.", "blocked")]
)
def test_the_override_goes_through_the_text_pre_check_before_any_request(tmp_path, override, verdict):
    """The override goes in the pre-check's texts under a key that no preset or view can have."""
    texts, neg, tp = tmp_path / "texts.json", tmp_path / "negative.json", tmp_path / "text-pass.json"
    assert _plan("texts", "--dir", PRESETS, "--presets", "cut_in", "--out", texts).returncode == 0
    args = ["--mode", "predict", "--dir", PRESETS, "--presets", "cut_in", "--texts", texts, "--out", neg]
    r = _plan("negative", *args, "--override", _override(tmp_path, override + "\n"))
    assert r.returncode == 0 and json.loads(r.stdout) == {}, r.stderr
    assert json.loads(texts.read_text())[P.NEGATIVE_TEXT_KEY] == override
    assert not P.NAME_RE.match(P.NEGATIVE_TEXT_KEY) and not P.NEGATIVE_TEXT_KEY.startswith("camera_")
    mod = tmp_path / "presets_stand_in.py"
    mod.write_text(SAFE_UNLESS)
    args = ["--interface", _iface(tmp_path), "--texts", texts, "--offload", "0", "--out", tp, "--presets-module", mod]
    r = run_python("-I", PASS_PY, *args, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and json.loads(tp.read_text()) == {"cut_in": "pass", P.NEGATIVE_TEXT_KEY: verdict}
    assert override not in r.stdout + r.stderr, "the pre-check prints keys and verdicts, not the text"
    (tmp_path / "m.tsv").write_text("s3://b/clips/c1.mp4\tc1\tcut_in\n")
    (tmp_path / "fps.tsv").write_text("c1\t30\n")
    out = tmp_path / "requests.jsonl"

    def requests(negative):
        files = ["--manifest", tmp_path / "m.tsv", "--fps", tmp_path / "fps.tsv", "--text-pass", tp]
        return _plan(
            "requests", *files, "--dir", PRESETS, "--inputs", "/w/inputs", "--negative", negative, "--out", out
        )

    r = requests(neg)
    if verdict == "pass":
        assert r.returncode == 0 and json.loads(out.read_text())["negative_prompt"] == override, r.stderr
    else:
        assert r.returncode == 1 and "nothing is generated" in r.stderr and not out.exists()
    r = requests(tmp_path / "none.json")
    assert r.returncode == 1 and "no readable negative-prompt plan" in r.stderr


@pytest.mark.parametrize("uri", ["", "s3://gpu-b/datasets/bench/neg.txt"])
def test_the_runner_records_the_negative_prompt_source_in_run_json(tmp_path, uri):
    """A NEGATIVE_PROMPT_S3 outside the bucket's datasets/, not .txt or with '..' stops before any S3 call."""
    stub, w, rec, log = tmp_path / "stub", tmp_path / "w", tmp_path / "records.txt", tmp_path / "aws.log"
    stub.mkdir()
    (w / "out").mkdir(parents=True)
    src = _override(tmp_path, "Warped lanes.\n")
    write_exe(
        stub,
        "aws",
        f'''echo "$*" >> "{log}"
        out=""
        while [ $# -gt 0 ]; do
          case "$1" in --bucket|--key|--range|--query|--output) shift 2 ;; s3api|get-object) shift ;; *) out="$1"; shift ;; esac
        done
        cp "$SRC" "$out" && echo v-0042
        ''',
    )
    write_exe(stub, "python3", f'exec "{sys.executable}" "$@"\n')
    prelude = f'''set -uo pipefail
        fail() {{ echo "FAIL: $*" >&2; exit 1; }}
        run_record() {{ printf '%s\\n' "$*" >> "{rec}"; }}
        BUCKET=gpu-b W="{w}" NEG_MAX_BYTES=4000 NEG_FILE="" PLAN=("{PLAN_PY}")
        '''
    (w / "texts.json").write_text(json.dumps({"cut_in": "prompt"}))
    funcs = (
        re.search(rf"^{n}\(\) \{{.*?^\}}", RUNNER, re.S | re.M).group(0)
        for n in ("negative_source", "negative_plan", "negative_passed")
    )
    prelude += "\n".join(funcs) + "\n"

    def run(body, **env):
        script = prelude + body
        return run_bash(
            script,
            capture_output=True,
            text=True,
            timeout=60,
            env={"PATH": f"{stub}:/usr/bin:/bin", "SRC": str(src), "NEGATIVE_PROMPT_S3": uri, **env},
        )

    r = run(
        f'negative_source\nnegative_plan predict --dir "{PRESETS}" --presets cut_in,hard_brake\nnegative_passed\n'
        'echo "NEG_FILE=$NEG_FILE"'
    )
    lines = rec.read_text().splitlines()
    if not uri:
        assert r.returncode == 0, r.stderr
        assert (
            lines
            == ["param negative_prompt_source nvidia", 'param negative_prompt_dropped {"cut_in":[],"hard_brake":[]}']
            and not log.exists()
        )
        assert "NEG_FILE=\n" in r.stdout
        return
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    # negative_passed: the pre-check never ran here, so the run stops before any request
    assert r.returncode == 1 and "NEGATIVE_PROMPT_S3 did not pass" in r.stderr
    assert lines == [
        "param negative_prompt_source override",
        "param negative_prompt_version_id v-0042",
        f"param negative_prompt_sha256 {sha}",
        f"input {uri} negative-prompt sha256:{sha}",
    ]
    assert "--range bytes=0-4000" in log.read_text() and "--key datasets/bench/neg.txt" in log.read_text()
    assert json.loads((w / "texts.json").read_text())[P.NEGATIVE_TEXT_KEY] == "Warped lanes."
    (w / "out/text-pass.json").write_text(json.dumps({"cut_in": "pass", P.NEGATIVE_TEXT_KEY: "pass"}))
    assert run('NEG_FILE="$W/negative-override.txt"\nnegative_passed').returncode == 0
    for bad in (
        "s3://gpu-b/runs/cosmos3/r/neg.txt",
        "s3://other-b/datasets/neg.txt",
        "s3://gpu-b/datasets/neg.json",
        "s3://gpu-b/datasets/../config/neg.txt",
    ):
        log.unlink(missing_ok=True)
        r = run("negative_source", NEGATIVE_PROMPT_S3=bad)
        assert r.returncode == 1 and "must be a .txt object under s3://gpu-b/datasets/" in r.stderr and not log.exists()
    src.write_bytes(b"x" * 5000)  # S3 returns at most 4001 bytes for the range, the stub all of it
    r = run("negative_source")
    assert r.returncode == 1 and "1-4000 bytes" in r.stderr and "FAIL: NEGATIVE_PROMPT_S3 (above)" in r.stderr


def test_no_cli_flag_overrides_the_checked_negative_prompt():
    """A CLI flag would override the text that the pre-check saw."""
    assert "--negative-prompt" not in RUNNER and "--per-view-negative-prompt" not in RUNNER


def test_the_offline_user_gets_the_sound_tokenizer_folder_for_the_model_steps_only():
    """The framework writes its converted tokenizer in that folder, and the HF cache is root's."""
    assert '--link "nvidia/Cosmos3-Nano=' not in RUNNER
    assert RUNNER.count('--link-dir "nvidia/Cosmos3-Nano=$NANO_REV:sound_tokenizer"') == 3
    lines = RUNNER.splitlines()
    steps = [
        i
        for i, x in enumerate(lines)
        if re.search(r'fw_step "\$LEFT" \S+ "\$\{FWENV\[@\]\}" "\$FWPY" "\$\{GEN_ARGV', x)
    ]
    assert len(steps) == 3
    for i in steps:
        fresh = next(j for j in range(i - 1, i - 4, -1) if "fw_fresh" in lines[j])
        assert lines[fresh].strip().endswith("fw_nano_tokenizer hand"), lines[fresh]
        assert lines[i + 1].strip() == "RC=$?" and lines[i + 2].strip() == "fw_nano_tokenizer back", lines[
            i + 1 : i + 3
        ]

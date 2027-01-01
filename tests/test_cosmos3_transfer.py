"""The Cosmos 3 transfer of Stage 5 (`launch transfer --model cosmos3`) and the read-only A/B (`runs compare`). No
framework, GPU, Hugging Face or AWS (docs/design/cosmos3.md D4).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

import cfn
from helpers import CLI, code_only, load_module, run_python, stage_sandbox, write_exe
from stacks import layout
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
X = load_module("cosmos3_transfer_map", ROOT / "scripts/cosmos3/transfer_map.py")
C = load_module("transfer_compare", ROOT / "bin/transfer_compare.py")
NOUT = load_module("ncore_from_mp4_x", ROOT / "scripts/transfer_ncore/ncore_from_mp4.py")
QG = load_module("cosmos3_transfer_gate", ROOT / "scripts/quality_gate.py")
PRESETS = ROOT / "scripts/transfer_presets"
UUID = "0a1b2c3d-4e5f-6071-8293-a4b5c6d7e8f9"


def _preset(tmp_path, name, **body):
    (tmp_path / f"{name}.json").write_text(json.dumps({"name": name, "prompt": "Rainy street.", **body}))
    return str(tmp_path)


# ---------------------------------------------------------------------------------------------------------
# the selector: TRANSFER_MODEL picks the stage; Cosmos (Transfer 2.5) stays the default and keeps its options
# ---------------------------------------------------------------------------------------------------------
def test_transfer_model_selects_the_stage_and_cosmos3_refuses_transfer25_options():
    assert S.transfer_model_stage("transfer", {}) == "transfer"
    assert (
        S.transfer_model_stage("transfer", {"TRANSFER_MODEL": "transfer2.5", "BACKEND": "batch", "MV_VIEWS": "rear"})
        == "transfer"
    )
    assert S.transfer_model_stage("transfer", {"TRANSFER_MODEL": "cosmos3"}) == "cosmos3-transfer"
    assert S.transfer_model_stage("cosmos3-transfer", {}) == "cosmos3-transfer"
    with pytest.raises(S.InvalidInput, match="expected one of transfer2.5, cosmos3"):
        S.transfer_model_stage("transfer", {"TRANSFER_MODEL": "cosmos2"})
    with pytest.raises(S.InvalidInput, match="TRANSFER_MODEL=transfer2.5 is `launch transfer`"):
        S.transfer_model_stage("cosmos3-transfer", {"TRANSFER_MODEL": "transfer2.5"})
    for env, named in (
        ({"BACKEND": "batch"}, "BACKEND=batch"),
        ({"MV_CONTROL": "lidar"}, "MV_CONTROL"),
        ({"MULTIVIEW": "1"}, "MULTIVIEW"),
        ({"CLIP_S3": "s3://b/clips/a.mp4"}, "CLIP_S3"),
        ({"MAX_PARALLEL": "2"}, "MAX_PARALLEL"),
        ({"KEEP_CLASSES": "car"}, "KEEP_CLASSES"),
        ({"SCENARIO_RUN": "01mcc5rm00000000000000001d"}, "SCENARIO_RUN"),
    ):
        with pytest.raises(S.InvalidInput, match=rf"does not take the options of Cosmos \(Transfer 2\.5\): {named}"):
            S.transfer_model_stage("transfer", {"TRANSFER_MODEL": "cosmos3", **env})
    st = S.STAGES["cosmos3-transfer"]
    assert (st["lt"], st["role"], st["backends"], st["fixed_env"], st["types"]) == (
        "cosmos3",
        "cosmos3",
        ["ec2"],
        {"MODE": "transfer"},
        S.COSMOS3_PREDICT_TYPES,
    )


def test_every_launcher_routes_or_refuses_the_model_before_any_aws_call(tmp_path):
    """A direct run-gpu.sh transfer, the fan-out and the Batch Map refuse TRANSFER_MODEL=cosmos3."""
    repo, sandbox = stage_sandbox(tmp_path / "stage", "exit 1\n")
    write_exe(repo / "bin", "run-gpu.sh", 'echo "stage=$1"\n')
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "transfer"],
        env={**sandbox, "ORCH": "0", "TRANSFER_MODEL": "cosmos3", "CLIPS": "s3://b/clips/a.mp4"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0 and "stage=cosmos3-transfer" in r.stdout.splitlines(), r.stdout + r.stderr
    env = {
        "PATH": f"{tmp_path}:{os.path.dirname(sys.executable)}:/usr/bin:/bin",
        "REGION": "us-east-2",
        "HOME": str(tmp_path),
        "TRANSFER_MODEL": "cosmos3",
    }
    write_exe(tmp_path, "aws", 'echo called >> "$HOME/aws.log"; exit 1\n')
    for cmd, env2, msg in (
        ([str(ROOT / "bin/run-gpu.sh"), "transfer"], {}, "runs cosmos3-transfer"),
        (
            [str(ROOT / "bin/transfer-fanout.sh")],
            {"CLIPS_PREFIX": "clips/d1/"},
            "the fan-out (CLIPS_PREFIX) runs Cosmos (Transfer 2.5) only",
        ),
        (
            [str(ROOT / "bin/pipeline-run.sh"), "run"],
            {"CLIPS": "clips/d1/"},
            f"{CLI} pipeline run runs Cosmos (Transfer 2.5) on Batch",
        ),
    ):
        r = subprocess.run(["bash", *cmd], env={**env, **env2}, capture_output=True, text=True, timeout=60, cwd=ROOT)
        assert r.returncode != 0 and msg in r.stderr, (cmd, r.stderr)
    assert not (tmp_path / "aws.log").exists()


# ---------------------------------------------------------------------------------------------------------
# the preset mapping and the request (verified at the pinned COSMOS_FRAMEWORK_REF)
# ---------------------------------------------------------------------------------------------------------
def test_the_request_maps_each_preset_field_and_has_no_guardrail_key(tmp_path, capsys):
    rain = json.loads((PRESETS / "real2real_rain.json").read_text())
    r = X.request(rain, "c1_real2real_rain", "/w/inputs/c1.mp4", 30, 300)
    assert set(r) == {
        "name",
        "model_mode",
        "prompt",
        "vision_path",
        "resolution",
        "aspect_ratio",
        "fps",
        "num_frames",
        "max_frames",
        "num_video_frames_per_chunk",
        "num_conditional_frames",
        "num_first_chunk_conditional_frames",
        "share_vision_temporal_positions",
        "negative_metadata_mode",
        "negative_prompt_keep_metadata",
        "emphasize_control_in_prompt",
        "guidance",
        "control_guidance",
        "shift",
        "num_steps",
        "negative_prompt",
        "edge",
    }
    assert (r["model_mode"], r["prompt"], r["negative_prompt"]) == (
        "video2video",
        rain["prompt"],
        rain["negative_prompt"],
    )
    assert (r["num_frames"], r["num_video_frames_per_chunk"], r["num_conditional_frames"], r["max_frames"]) == (
        121,
        121,
        1,
        300,
    )
    assert (r["guidance"], r["control_guidance"], r["shift"], r["num_steps"]) == (3.0, 1.5, 10.0, 50)
    assert r["edge"] == {"weight": 1.0} and "control_path" not in r["edge"]  # the framework derives edge itself
    # lidar replaces the controls, both adds depth (Transfer 2.5's rule)
    o = X.request(rain, "n", "/w/v.mp4", 30, 600, prompt_text="Snowy street.", seed=7, guidance=5, num_steps=40)
    assert (o["prompt"], o["seed"], o["guidance"], o["num_steps"]) == ("Snowy street.", 7, 5.0, 40)
    lidar = X.request(rain, "n", "/w/v.mp4", 30, 300, "lidar", "/w/v.lidar.mp4")
    assert "edge" not in lidar and lidar["depth"] == {"weight": 1.0, "control_path": "/w/v.lidar.mp4"}
    both = X.request(rain, "n", "/w/v.mp4", 30, 300, "both", "/w/v.lidar.mp4")
    assert set(both) >= {"edge", "depth"} and both["control_guidance"] == X.MULTI_CONTROL_GUIDANCE
    # no negative prompt leaves NVIDIA's default. Only Cosmos (Transfer 2.5) has real2real_low_edge's seg prompt
    assert "negative_prompt" not in X.request(
        json.loads((PRESETS / "real2real_snow.json").read_text()), "n", "/v", 30, 30
    )

    def check(d, presets, control):
        return X.main(["check", "--dir", str(d), "--presets", presets, "--input", "clips", "--ncore-control", control])

    names = [p.stem for p in sorted(PRESETS.glob("*.json")) if p.stem != "real2real_low_edge"]
    for i in range(0, len(names), X.MAX_PRESETS):
        assert check(PRESETS, ",".join(names[i : i + X.MAX_PRESETS]), "preset") == 0
    capsys.readouterr()
    assert check(PRESETS, "real2real_low_edge", "preset") == 1
    assert (
        "preset real2real_low_edge: seg.control_prompt (the SAM2 prompt of Cosmos (Transfer 2.5) for its own "
        "segmentation): no Cosmos 3 mapping" in capsys.readouterr().err
    )
    low = X._preset(str(PRESETS), "real2real_low_edge")
    with pytest.raises(X.PlanError, match="seg.control_prompt"):
        X.request(low, "n", "/v.mp4", 30, 30, "both", "/v.lidar.mp4")
    deep = X._preset(_preset(tmp_path, "d", depth={"control_weight": 1.0}), "d")
    with pytest.raises(X.PlanError, match="depth needs a control video"):
        X.request(deep, "n", "/v.mp4", 30, 30)
    assert X.request(deep, "n", "/v.mp4", 30, 30, "both", "/v.lidar.mp4")["depth"]["control_path"] == "/v.lidar.mp4"
    assert check(tmp_path, "d", "lidar") == 1


@pytest.mark.parametrize(
    "body,why",
    [
        ({"depth": {"control_weight": 1.0}}, "depth needs a control video"),
        ({"seg": {"control_weight": 1.0}}, "seg needs a control video"),
        ({"edge": {}, "sigma_max": "80"}, "sigma_max .*no Cosmos 3 mapping"),
        ({"edge": {}, "num_video_frames_per_chunk": 93}, "num_video_frames_per_chunk .*no Cosmos 3 mapping"),
        ({"seg": {"control_prompt": "car"}}, "control_prompt"),
        ({"edge": {"control_weight": 0.0}}, "add up to 0"),
        ({"edge": {"preset_edge_threshold": "extreme"}}, "preset_edge_threshold"),
    ],
)
def test_presets_the_phase_1_path_cannot_produce_are_refused(tmp_path, body, why):
    d = _preset(tmp_path, "p", **body)
    with pytest.raises(X.PlanError, match=why):
        X.request(X._preset(d, "p"), "n", "/v.mp4", 30, 30)


def test_requests_need_both_texts_passed_and_the_texts_are_the_requests():
    rows = [("s3://b/clips/c1.mp4", "c1", "real2real_rain"), ("s3://b/clips/c1.mp4", "c1", "real2real_snow")]
    texts = X.texts(str(PRESETS), ["real2real_rain", "real2real_snow"], prompt_text=None)
    assert set(texts) == {"real2real_rain", "real2real_rain/negative_prompt", "real2real_snow"}
    shapes = {"c1": {"fps": 30.0, "frames": 300}}
    passed = {"real2real_rain": "pass", "real2real_rain/negative_prompt": "blocked", "real2real_snow": "pass"}
    reqs = X.build_requests(rows, str(PRESETS), "/w/in", shapes, passed)
    assert [r["name"] for r in reqs] == ["c1_real2real_snow"]
    assert reqs[0]["prompt"] == texts["real2real_snow"]
    over = X.texts(str(PRESETS), ["real2real_snow"], prompt_text="Night street.")
    assert over == {"real2real_snow": "Night street."}


# ---------------------------------------------------------------------------------------------------------
# length, budget, NCORE_OUT
# ---------------------------------------------------------------------------------------------------------
def test_the_window_is_up_to_20_s_in_the_framework_chunks_and_the_guard_is_the_cap():
    assert X.frames(20, 30) == (600, 5) and X.frames(4, 30) == (120, 1) and X.chunks(122) == 2
    with pytest.raises(X.PlanError, match="1-20 s"):
        X.frames(21, 30)
    with pytest.raises(S.InvalidInput, match="NCORE_SECONDS"):
        S.validate_params(
            "cosmos3-transfer", {"INPUT": "ncore", "NCORE_S3": "s3://b/datasets/s/", "NCORE_SECONDS": "21"}
        )
    with pytest.raises(S.InvalidInput, match="inside the 20 s PhysicalAI-AV clip"):
        S.validate_params(
            "cosmos3-transfer", {"INPUT": "ncore", "CLIP_ID": UUID, "NCORE_START_S": "15", "NCORE_SECONDS": "10"}
        )
    with pytest.raises(S.InvalidInput, match="max 4"):
        S.validate_params(
            "cosmos3-transfer",
            {"CLIPS": "s3://b/clips/a.mp4 s3://b/clips/b.mp4", "PRESET": "real2real_rain,real2real_snow,sim2real"},
        )
    assert (X.MAX_SAMPLES, X.MAX_SECONDS) == (S.COSMOS3_XFER_MAX_SAMPLES, S.COSMOS3_XFER_MAX_SECONDS)
    _gen, guard, _up = X.budget(X.MAX_SAMPLES, X.chunks(X.MAX_SECONDS * X.NCORE_FPS), True, True)
    assert S.guard_minutes("cosmos3-transfer", {}) == (guard + 10, guard + 20)


def test_a_clip_is_read_at_the_ncore_rate_so_the_window_is_what_the_guard_counted(tmp_path, monkeypatch):
    """The runner budgets a CLIPS input as 20 s at XFER_NCORE_FPS. A 30 fps clip would need 5 chunks, over the guard."""
    counted = X.frames(X.MAX_SECONDS, X.NCORE_FPS)
    monkeypatch.setattr(X, "probe", lambda path: {"frames": 600, "fps": 30.0, "width": 1280, "height": 720})
    with pytest.raises(X.PlanError, match="counts 16 fps"):
        X.window(str(tmp_path), ["c"])
    monkeypatch.undo()
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("the resample needs ffmpeg and ffprobe")
    src = tmp_path / "src.mp4"
    lavfi = ["-f", "lavfi", "-i", "testsrc=size=64x36:rate=30:duration=25"]
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", *lavfi, "-pix_fmt", "yuv420p", str(src)], check=True, timeout=120
    )
    X.resample(str(src), str(tmp_path / "in" / "c.mp4"))
    shape = X.window(str(tmp_path / "in"), ["c"])["c"]
    assert (shape["fps"], shape["frames"], shape["chunks"]) == (16.0, *counted) == (16.0, 320, 3)


def test_ncore_out_takes_an_own_sequence_and_only_aligned_blurred_outputs(tmp_path, monkeypatch):
    for bad in (
        {"INPUT": "ncore", "CLIP_ID": UUID, "NCORE_OUT": "1"},
        {"CLIPS": "s3://b/clips/a.mp4", "NCORE_OUT": "1"},
    ):
        with pytest.raises(S.InvalidInput, match="only from an NCORE_S3 sequence of your own data"):
            S.validate_params("cosmos3-transfer", bad)
    # ncore_from_mp4.py converts only a text-passed, blurred, uploaded output
    blurred, out, gate = tmp_path / "blurred", tmp_path / "outputs", tmp_path / "gate"
    for d in (blurred, gate):
        d.mkdir()
    man = tmp_path / "man.tsv"
    man.write_text("s3://b/datasets/s/\tseq_cam\treal2real_rain\ns3://b/datasets/s/\tseq_cam\treal2real_snow\n")
    for p in ("real2real_rain", "real2real_snow"):
        (blurred / f"seq_cam_{p}.mp4").write_bytes(b"x")
    monkeypatch.setattr(X, "probe", lambda path: {"frames": 300, "fps": 30.0, "width": 1280, "height": 720})
    shapes = X.collect(
        X.read_manifest(str(man)),
        str(blurred),
        {"seq_cam_real2real_rain": "pass", "seq_cam_real2real_snow": "error"},
        str(out),
    )
    assert list(shapes) == ["seq_cam_real2real_rain"] and (blurred / "seq_cam_real2real_snow.mp4").exists()
    files = {
        "collect": shapes,
        "text_pass": {"real2real_rain": "pass", "real2real_snow": "pass"},
        "blur_pass": {"seq_cam_real2real_rain": "pass", "seq_cam_real2real_snow": "error"},
        "shapes": {"seq_cam": {"fps": 30.0, "frames": 300}},
    }
    for k, v in files.items():
        (tmp_path / f"{k}.json").write_text(json.dumps(v))
    doc = X.summary(
        SimpleNamespace(
            run_id="r1",
            s3="s3://b/runs/cosmos3/r1",
            manifest=str(man),
            outputs=str(out),
            gate=str(gate),
            coverage="text+face_blur",
            upload_ok="1",
            **{k: str(tmp_path / f"{k}.json") for k in files},
        )
    )
    rain, snow = doc["samples"]
    assert rain["aligned"] is True and NOUT.sample_errors(doc, "real2real_rain", "seq_cam_real2real_rain") == []
    assert NOUT.sample_errors(doc, "real2real_snow", "seq_cam_real2real_snow") == ["guardrail:not_verified"]
    assert not X.aligned({"frames": 299, "fps": 30.0}, {"frames": 300, "fps": 30.0})
    assert doc["guardrails"]["video_guardrail_by"] == doc["guardrails"]["text_guardrail_by"] == "runner"


# ---------------------------------------------------------------------------------------------------------
# the runner (its guardrail refusal: tests/test_cosmos3.py)
# ---------------------------------------------------------------------------------------------------------
RUNNER = code_only((ROOT / "scripts/run_cosmos3.sh").read_text())
RUN_TRANSFER = RUNNER.split("\nrun_transfer() {", 1)[1].split("\n}\n", 1)[0]


def test_the_transfer_runner_guards_its_downloads_and_every_output():
    """bin/transfer_compare.py and the UI read run.json's guardrail coverage, blurrer and data licence."""
    body = RUN_TRANSFER.replace("\\\n", " ")  # one line per command

    def at(pattern):
        m = re.search(pattern, body, re.M)
        assert m, pattern
        return m.start()

    download = at(r"\b(?:hf_token_export|ncore_clip_hf|hf_snapshot|aws s3 (?:cp|sync))\b")
    assert at(r"\bbudget --samples\b") < at(r'\bshutdown -h \+"?\$\{?GUARD_MIN\b') < download, (
        "the budget's billing guard before the first download"
    )
    assert at(r"\bunset HF_TOKEN HUGGING_FACE_HUB_TOKEN\b") < at(r"\bframework_checkout\b"), (
        "no HF token for the framework"
    )
    assert "guardrail" not in re.search(r".*\bGEN_ARGV\[@\].*", body).group(), "the generation gets no guardrail option"
    assert (
        at(r"guardrail_pass\.py\b.*--texts\b")
        < at(r"\bGEN_ARGV\[@\]")
        < at(r"guardrail_pass\.py\b.*--videos\b")
        < at(r"\bevidence --setup-args\b")
        < at(r'\baws s3 sync "?\$W/out/\$v/')
    ), "text pre-check < generation < face blur < evidence < output upload"
    for key in ("guardrail_coverage", "data_licence"):
        assert re.search(rf"\brun_record param {key}\b", body), key
    assert re.search(r"\brun_record param video_guardrail_by runner\b", body), "the licence record: the runner blurs"
    pointed = {r[2] for r in QG.records({"status": "ok", "counts": {"reject": 1}}, "s3://b/r", "") if r[0] == "output"}
    synced = re.search(r'^\s*for v in ([\w ]+); do\n.*\baws s3 sync "?\$QG/\$v/', body, re.M)
    assert synced and set(synced.group(1).split()) == pointed, "a gate folder that run.json points to is not uploaded"
    assert "cosmos-evaluator" not in body, "its Transfer checks need Git LFS files (docs/design/cosmos3.md D10)"
    assert "resume.sh" not in body, "class 3 (docs/design/spot-resume.md D1): a reclaim restarts the run"


# ---------------------------------------------------------------------------------------------------------
# `runs compare`
# ---------------------------------------------------------------------------------------------------------
def _run(stage="cosmos3", inputs=(), **params):
    return {
        "stage": stage,
        "run_id": "x",
        "status": "SUCCEEDED",
        "inputs": list(inputs),
        "params": {**({"mode": "transfer"} if stage == "cosmos3" else {}), **params},
    }


OWN = _run(inputs=[{"uri": "s3://gpu/datasets/ncore/drive1/r0/", "name": "ncore"}], ncore_camera="camera_front")
# a PhysicalAI-AV run whose NCore variant data sync-ncore copied to datasets/ncore/<seq>/<run>/
SYNCED = layout.new_run_id(ms=1_800_000_000_000, rnd=23)
IMPORTED = f"clips/source=physicalai-av/drive_id=physicalai-av-{UUID}/window=4s/clip=000001/camera_front.mp4"
REFUSED = {
    "an imported PhysicalAI-AV clip": _run(
        "transfer",
        [
            {
                "uri": f"s3://gpu/{IMPORTED}",
                "name": (f"clip:source_physicalai-av_drive_id_physicalai-av-{UUID}_window_4s_clip_000001_camera_front"),
            }
        ],
    ),
    "a synced variant of a PhysicalAI-AV run": _run(
        "transfer", [{"uri": f"s3://gpu/datasets/ncore/seq-a-snow/{SYNCED}/", "name": "ncore"}]
    ),
    "transfer INPUT=ncore CLIP_ID": _run(
        "transfer",
        [{"uri": f"hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NCore/clips/{UUID}/", "name": f"clip:{UUID}"}],
        ncore_camera="camera_front",
    ),
    "clips from the HF dataset": _run(
        "transfer", [{"uri": "hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles/camera/a.mp4", "name": "clip:a"}]
    ),
    "cosmos3 on a PhysicalAI-AV clip": _run(clip_id=UUID),
    "a clip:<uuid> input": _run(inputs=[{"uri": "s3://gpu/clips/x.mp4", "name": f"clip:{UUID}"}]),
    "a data_licence note on inputs that name no source": _run(
        inputs=[  # fail closed
            {"uri": "s3://gpu/datasets/own-clips/drive1_front.mp4", "name": "clip:drive1_front"}
        ],
        data_licence="x",
    ),
    "no run.json": None,
    "an unreadable run.json": {"stage": "transfer", "inputs": "?"},
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_compare_refuses_a_physicalai_run_from_its_run_json_and_reads_nothing_else(case):
    own, bad = (layout.new_run_id(ms=1_800_000_000_000, rnd=n) for n in (21, 22))
    synced = {**REFUSED["transfer INPUT=ncore CLIP_ID"], "run_id": SYNCED}  # the variant's source run
    docs = {
        layout.run_prefix("cosmos3", own) + "run.json": OWN,
        layout.run_prefix("transfer", bad) + "run.json": REFUSED[case],
        layout.run_prefix("transfer", SYNCED) + "run.json": synced,
    }
    read = []

    def reader(key):
        read.append(key)
        return docs.get(key)

    with pytest.raises(C.Refused, match=rf"desktop \({re.escape(CLI)} desktop connect\)") as e:
        C.check_runs([f"cosmos3/{own}", bad], reader)
    assert "confidential" in str(e.value)
    assert all(k.endswith("/run.json") for k in read), read


def test_compare_follows_a_synced_variant_to_its_cosmos3_run():
    """A Transfer run on a synced copy has the source of the Cosmos 3 run's input, so a PhysicalAI-AV copy is refused
    (bin/recording.sh looks in both folders)."""
    c3, t, other, conv = (layout.new_run_id(ms=1_800_000_000_000, rnd=n) for n in (30, 31, 32, 33))

    def docs(source):
        seq = f"s3://gpu/ncore/source={source}/drive_id={source}-drive1/run_id={conv}/sequence/"
        return {
            layout.run_prefix("cosmos3", c3) + "run.json": {
                **_run(inputs=[{"uri": seq, "name": "ncore"}], data_licence="x"),
                "run_id": c3,
            },
            layout.run_prefix("transfer", t) + "run.json": {
                **_run(
                    "transfer",
                    [{"uri": f"s3://gpu/datasets/ncore/seq-a-snow/{c3}/", "name": "ncore"}],
                    data_licence="x",
                ),
                "run_id": t,
            },
            layout.run_prefix("cosmos3", other) + "run.json": {**OWN, "run_id": other},
        }

    assert [r for _, r, _ in C.check_runs([t, f"cosmos3/{other}"], docs("own").get)] == [t, other]
    with pytest.raises(C.Refused, match=f"cosmos3/{c3} read "):
        C.check_runs([t, f"cosmos3/{other}"], docs("physicalai-av").get)


def test_compare_pairs_own_runs_and_only_copies_from_s3_to_this_computer(tmp_path):
    """No path through a link in OUT leads out of OUT."""
    # the Cosmos (Transfer 2.5) run given as its run ID, the Cosmos 3 run as its RUN_URI=
    c1, t1 = (layout.new_run_id(ms=1_800_000_000_000, rnd=n) for n in (8, 9))
    t_dir, c_dir = layout.run_prefix("transfer", t1), layout.run_prefix("cosmos3", c1)
    transfer = {
        **_run(
            "transfer",
            [{"uri": "s3://gpu/datasets/ncore/drive1/r0/", "name": "ncore"}],
            ncore_camera="camera_front",
            ncore_seconds="10",
            guardrails="on",
        ),
        "run_id": t1,
    }
    cosmos = {**OWN, "run_id": c1, "params": {**OWN["params"], "guardrail_coverage": "text+face_blur"}}

    def sample(d):
        return {
            "clip_id": "seq_cam",
            "preset": "real2real_rain",
            "output": f"s3://gpu/{d}outputs/real2real_rain/seq_cam_real2real_rain.mp4",
        }

    s3 = tmp_path / "s3"
    objects = {
        f"{t_dir}run.json": transfer,
        f"{c_dir}run.json": cosmos,
        f"{t_dir}summary.json": {"samples": [sample(t_dir)]},
        f"{c_dir}summary.json": {"mode": "transfer", "samples": [sample(c_dir)]},
    }
    for k, v in objects.items():
        (s3 / k).parent.mkdir(parents=True, exist_ok=True)
        (s3 / k).write_text(json.dumps(v))
    for d in (t_dir, c_dir):
        p = s3 / f"{d}outputs/real2real_rain/seq_cam_real2real_rain.mp4"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"mp4")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    write_exe(
        bindir,
        "aws",
        f"""\
        [ "$1" = --region ] && shift 2
        echo "$*" >> "{tmp_path}/aws.log"
        [ "$1 $2" = "ssm get-parameter" ] && {{ echo gpu; exit 0; }}
        [ "$1 $2" = "s3 cp" ] || exit 1
        src="${{3#s3://gpu/}}"; [ -f "{s3}/$src" ] || exit 1
        if [ "$4" = - ]; then cat "{s3}/$src"; else cp "{s3}/$src" "$4"; fi
        """,
    )
    write_exe(
        bindir,
        "ffprobe",
        'echo \'{"streams": [{"width": 1280, "height": 720, "nb_read_frames": 300, "avg_frame_rate": "30/1"}]}\'\n',
    )
    write_exe(bindir, "ffmpeg", 'for a in "$@"; do last="$a"; done; echo sbs > "$last"\n')
    out = tmp_path / "out"
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "REGION": "us-east-2",
        "RUNS": f"{t1} s3://gpu/{c_dir}",
        "OUT": str(out),
        "PAI_CDK_JSON": str(tmp_path / "none.json"),
    }
    r = run_python(
        "-I", ROOT / "bin/transfer_compare.py", env=env, capture_output=True, text=True, timeout=120, cwd=tmp_path
    )
    assert r.returncode == 0, r.stderr
    md = (out / "compare.md").read_text()
    assert "nvidia/Cosmos-Transfer2.5-2B" in md and "nvidia/Cosmos3-Nano" in md and "Guardrail coverage" in md
    assert "video safety classifier and face blur, run by the guardrail of Cosmos (Transfer 2.5)" in md
    assert "text checks (Blocklist, Qwen3Guard) and face blur, run by the runner with cosmos-framework's own" in md
    assert (out / "seq_cam_real2real_rain.mp4").read_text().strip() == "sbs"
    calls = [line.split() for line in (tmp_path / "aws.log").read_text().splitlines()]
    s3_calls = [c for c in calls if c[0] == "s3"]
    assert s3_calls and all(
        c[1] == "cp" and c[2].startswith("s3://") and not c[3].startswith("s3://") for c in s3_calls
    )
    assert all(c[:2] in (["s3", "cp"], ["ssm", "get-parameter"]) for c in calls), calls
    (out / "link").symlink_to(tmp_path)
    with pytest.raises(C.Refused, match="resolves outside"):
        C.inside(out / "link" / "x.mp4", out)


def test_compare_reads_a_preset_file_of_a_run_from_its_own_folder():
    """A --preset-file preset is the copy in presets/ of the run's folder, also when the checkout has a preset of that
    name. A shared preset is the checkout's."""
    folder = "runs/stage=transfer/dt=2027-01-15/run_id=r1/"
    params = {"preset_source": "real2real_rain=preset-file", "preset_sha256": "real2real_rain=" + "ab" * 32}
    own = {"stage": "transfer", "run_id": "r1", "params": params}
    read = {f"{folder}presets/real2real_rain.json": {"prompt": "Own prompt.", "depth": {"control_weight": 1.0}}}.get
    pr = C.preset_doc("real2real_rain", own, folder, read)
    rows = dict(C.facts("transfer", own, {}, "real2real_rain", pr))
    assert rows["Preset"] == f"real2real_rain (a preset file of the run, sha256 {'ab' * 6})", rows
    assert (rows["Prompt"], rows["Controls"]) == ("Own prompt.", "depth"), rows
    shared = {"stage": "transfer", "params": {"preset_source": "real2real_rain=deployed"}}
    assert C.preset_doc("real2real_rain", shared, folder, read) == C._preset_doc("real2real_rain") != pr
    assert dict(C.facts("transfer", shared, {}, "real2real_rain"))["Preset"] == "real2real_rain"


def test_compare_lists_the_lidar_depth_in_place_of_the_preset_s_depth():
    """NCORE_CONTROL=both, as transfer_spec.py add_controls."""
    both = {"stage": "transfer", "params": {"ncore_control": "both"}}
    deep = {"edge": {"control_weight": 0.15}, "depth": {"control_weight": 0.5}, "seg": {"control_weight": 0.4}}
    assert dict(C.facts("transfer", both, {}, "deep", deep))["Controls"] == "edge, seg, depth (LiDAR)"
    assert dict(C.facts("transfer", both, {}, "real2real_rain"))["Controls"] == "edge, depth (LiDAR)"


@pytest.mark.parametrize(
    "field, value",
    [
        ("output", "s3://gpu/runs/stage=transfer/other/outputs/p/c_p.mp4"),  # another run
        ("output", "s3://other-bucket/runs/stage=transfer/x/outputs/p/c_p.mp4"),
        ("output", "s3://gpu/{root}outputs/../../x/c_p.mp4"),
        ("clip_id", "../../.ssh/c"),
        ("clip_id", ".hidden"),
        ("preset", "a/b"),
        ("preset", ".."),
    ],
)
def test_compare_refuses_a_summary_sample_outside_its_own_run_or_with_a_path_name(field, value):
    """summary.json comes from the GPU instance: its names become local paths and its output the copy source."""
    root = "s3://gpu/" + layout.run_prefix("transfer", layout.new_run_id(ms=1_800_000_000_000, rnd=3))
    good = {"clip_id": "seq_cam", "preset": "p", "output": f"{root}outputs/p/seq_cam_p.mp4"}
    assert C.pairs({"samples": [good]}, {"samples": [good]}, (root, root)) == [(good, good)]
    bad = {**good, field: value.replace("s3://gpu/{root}", root)}
    with pytest.raises(C.Refused, match="unexpected clip_id, preset or output"):
        C.pairs({"samples": [bad]}, {"samples": [good]}, (root, root))


def test_ncore_input_is_read_at_transfer_25s_single_view_rate():
    """A camera slower than 30 fps gets no source frame twice (NCORE_OUT=1 keeps one frame per recorded frame)."""
    plan = load_module("ncore_plan_fps", ROOT / "scripts/transfer_ncore/ncore_plan.py")
    assert X.NCORE_FPS == plan.SV_FPS == 16
    assert re.search(r"^XFER_NCORE_FPS=(\d+)$", RUNNER, re.M).group(1) == str(plan.SV_FPS)
    assert "--fps 30" not in RUN_TRANSFER, "the transfer reads no 30 fps window"
    transfer25 = (ROOT / "scripts/run_transfer.sh").read_text()
    assert re.search(rf"--fps {plan.SV_FPS}\b", transfer25), "the single-view rate of Cosmos (Transfer 2.5)"

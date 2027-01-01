"""A scenario preview run as the input of Transfer and of route b, with no GPU or AWS (docs/scenario-builder.md)."""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import cfn
from helpers import CLI, fake_aws_cli, load_module, pins_env, run_bash, run_python, stage_sandbox, write_exe
from sfn_fakes import FakeEc2, FakeS3, use, validate
from stacks import layout as L
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
TS = load_module("transfer_spec_scenario", ROOT / "scripts/transfer_spec.py")
P = load_module("cosmos3_plan_scenario", ROOT / "scripts/cosmos3/plan.py")
RID = "01mcc5rm00000000000000001d"
FOLDER = L.run_prefix("scenario", RID)
# the scenario.json fields that these steps read (scripts/scenario/spec.py)
SCENARIO = {
    "schema": 1,
    "name": "cut_in_left",
    "description": "A car in the left lane cuts in 12 m ahead of the ego, 3 m/s slower.",
    "route": "b",
    "sha256": {"xosc": "a" * 64, "xodr": "b" * 64},
    "look": {"weather": "rain", "time_of_day": "midday"},
    "map": {"kind": "template", "ref": "straight_2lane"},
}
PROMPT = (
    "Photorealistic video from a camera of a car driving on a road: A car in the left lane cuts in 12 metres ahead of "
    "the ego, 3 metres per second slower. Weather: rain. Time of day: midday."
)


TRANSFER_FILES = ("input/scenario.json", "preview/front.mp4", "preview/front_depth.mp4", "preview/front_seg.mp4")
CLEAN, CRASH = {"collision": None}, {"collision": "Cutter"}  # verdict.json shown: the videos' Ego meets nobody, a car
ROUTE_B_FILES = ("input/scenario.json", "input/map.xodr", "preview/tracks.json", "preview/verdict.json")


def _function(text: str, name: str) -> str:
    """The shell function `name` of a script's text (one line, or up to its closing brace)."""
    start = text.index(f"\n{name}() {{") + 1
    line = text[start : text.index("\n", start) + 1]
    return line if line.rstrip().endswith("}") else text[start : text.index("\n}\n", start) + 3]


def _preview(s3: Path, files=TRANSFER_FILES, scenario=SCENARIO) -> None:
    """A preview run's files in the fake S3 (bucket b)."""
    for f in files:
        p = s3 / "b" / FOLDER / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(scenario) if f == "input/scenario.json" else f)


def _env(env: dict, **more) -> dict:
    """The fake aws's environment with the suite's Python first (the scripts run python3)."""
    return {
        **env,
        "PATH": f"{env['PATH'].split(':', 1)[0]}:{Path(sys.executable).parent}:/usr/bin:/bin",
        "BUCKET": "b",
        **more,
    }


# ---------------------------------------------------------------------------------------------------------
# Validate (Step Functions) and the direct check (bin/run-gpu.sh): the same rule of stages.py
# ---------------------------------------------------------------------------------------------------------
def test_validate_takes_a_finished_preview_with_the_files_of_the_stage(sfn_env):
    """Route b takes only a kept preview, Transfer also a missed one."""
    now = dt.datetime.now(dt.timezone.utc)

    def check(stage, params=None, run=None, verdict=None, missing=()):
        docs = {
            "run.json": run or {"status": "SUCCEEDED"},
            "preview/verdict.json": verdict or {"keep": True, "shown": CLEAN},
        }
        s3 = FakeS3(objects={FOLDER + k: (json.dumps(v).encode(), now) for k, v in docs.items()}, missing=missing)
        s3.scripts.add("cosmos3/wsm-requirements.txt")
        use(FakeEc2(), s3)
        return validate(stage, "ec2", {"SCENARIO_RUN": RID, **(params or {})})

    assert check("cosmos3-wsm")["params"] == {"SCENARIO_RUN": RID}
    missed = {"label": "missed", "keep": False, "shown": CLEAN}
    assert check("transfer", {"SCENARIO_CONTROL": "preset"}, verdict=missed, missing=(f"{FOLDER}preview/front_seg",))
    for stage, kw, msg in (
        ("transfer", {"missing": (f"{FOLDER}preview/front_seg",)}, r"preview/front_seg\.mp4 \(SCENARIO_RUN"),
        ("transfer", {"run": {"status": "FAILED"}}, "the preview run is 'FAILED', not SUCCEEDED"),
        ("cosmos3-wsm", {"verdict": missed}, "label 'missed', keep false: route b renders a kept preview only"),
        ("transfer", {"verdict": {"keep": True}}, "no shown block .a preview made before the videos' Ego brakes"),
        ("cosmos3-wsm", {"verdict": {"keep": True, "shown": CRASH}}, "shown.collision 'Cutter': the Ego of the videos"),
        ("cosmos3-wsm", {"missing": (f"{FOLDER}input/map.xodr",)}, r"input/map\.xodr \(SCENARIO_RUN"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            check(stage, **kw)
    with pytest.raises(S.InvalidInput, match=r"\['SCENARIO_RUN'\] not supported on batch"):
        S.validate_for("transfer", "batch", {"SCENARIO_RUN": RID})


@pytest.mark.parametrize(
    "stage,files,verdict,error",
    [
        (
            "cosmos3-wsm",
            ("input/scenario.json", "input/map.xodr", "preview/tracks.json"),
            {"keep": True, "shown": CLEAN},
            None,
        ),
        (
            "cosmos3-wsm",
            ("input/scenario.json", "input/map.xodr"),
            {"keep": True, "shown": CLEAN},
            "preview/tracks.json not found",
        ),
        (
            "cosmos3-wsm",
            ("input/scenario.json", "input/map.xodr", "preview/tracks.json"),
            {"keep": False, "shown": CLEAN},
            "keep false",
        ),
        (
            "transfer",
            ("input/scenario.json", "preview/front.mp4", "preview/front_depth.mp4"),
            {"keep": False, "shown": CLEAN},
            "preview/front_seg.mp4 not found",
        ),
        (
            "transfer",
            ("input/scenario.json", "preview/front.mp4", "preview/front_depth.mp4", "preview/front_seg.mp4"),
            {"keep": True, "shown": CRASH},
            "shown.collision 'Cutter'",
        ),
    ],
)
def test_the_direct_launch_checks_a_preview_as_validate_does(tmp_path, stage, files, verdict, error):
    """bin/run-gpu.sh check_scenario_run runs before any instance."""
    env, s3, _ = fake_aws_cli(tmp_path)
    _preview(s3, files)
    for name, doc in (("run.json", {"status": "SUCCEEDED"}), ("preview/verdict.json", verdict)):
        (s3 / "b" / FOLDER / name).parent.mkdir(parents=True, exist_ok=True)
        (s3 / "b" / FOLDER / name).write_text(json.dumps(doc))
    text = (ROOT / "bin/run-gpu.sh").read_text()
    script = (
        "set -uo pipefail\n"
        + "".join(_function(text, f) for f in ("die", "obj", "run_folder", "check_scenario_run"))
        + 'check_scenario_run "$1"\n'
    )
    r = run_bash(
        script,
        stage,
        env=_env(
            env,
            SCENARIO_RUN=RID,
            REPO_DIR=str(ROOT),
            SCRIPTS_DIR=str(ROOT / "scripts"),
            PYTHON=sys.executable,
            CLI=CLI,  # the launcher's name of the CLI (bin/run-gpu.sh sets it)
        ),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if error is None:
        assert r.returncode == 0 and f"input: scenario preview s3://b/{FOLDER}" in r.stdout, r.stdout + r.stderr
    else:
        assert r.returncode == 1 and error in r.stderr and "input: scenario" not in r.stdout, r.stdout + r.stderr


def test_the_step_functions_plan_of_a_preview_takes_no_clip_of_clips(tmp_path):
    """The default path once PhysicalAiAutoOrchestration is deployed. SCENARIO_RUN is the one input."""
    aws = (
        'echo "$*" >> "$HOME/aws.log"\n'
        'case "$*" in *artifacts/bucket*) echo gpu-bucket ;; *orchestration/*) echo arn:aws:states:us-east-2:1:x ;;\n'
        '  *"s3 ls"*) echo "2026-01-01 00:00:00 1 clips/a.mp4" ;; *) exit 1 ;; esac\n'
    )
    repo, env = stage_sandbox(tmp_path, aws)
    run = {**env, "DRY_RUN": "1", "SCENARIO_RUN": RID, "PRESET": "sim2real"}
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "transfer"],
        env=run,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    (line,) = [x for x in r.stdout.splitlines() if x.startswith("input: ")]
    params = json.loads(line[len("input: ") :])["params"]
    assert params["SCENARIO_RUN"] == RID and "CLIPS" not in params, params
    assert "s3 ls" not in (tmp_path / "aws.log").read_text()
    clip = {**run, "CLIP_S3": "s3://gpu-bucket/clips/a.mp4"}
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "transfer"],
        env=clip,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode != 0 and "SCENARIO_RUN is the one input" in r.stderr, r.stdout + r.stderr


# ---------------------------------------------------------------------------------------------------------
# Transfer: the preview's front video, its depth and seg renders as controls, the scenario's text as the prompt
# ---------------------------------------------------------------------------------------------------------
def test_the_preview_renders_become_controls_and_the_look_a_requested_prompt():
    """A render keeps the preset's weight of its key, else the first control's. A text that the guardrail could not
    read is refused. An unknown map kind gets a scene's confidential note."""
    spec = {
        "name": "n",
        "video_path": "v.mp4",
        "prompt": "p",
        "edge": {"control_weight": 0.8},
        "depth": {"control_weight": 0.3},
    }
    paths = {"depth": "/in/c.depth.mp4", "seg": "/in/c.seg.mp4"}
    both = TS.add_controls(spec, paths, "both")
    assert both["edge"] == {"control_weight": 0.8}
    assert both["depth"] == {"control_weight": 0.3, "control_path": "/in/c.depth.mp4"}
    assert both["seg"] == {"control_weight": 0.8, "control_path": "/in/c.seg.mp4"}
    assert set(TS.add_controls(spec, paths, "only")) & TS.CONTROL_KEYS == {"depth", "seg"}
    for bad, mode in (({"edge": "/x"}, "both"), ({}, "only"), (paths, "preview")):
        with pytest.raises(TS.PresetError):
            TS.add_controls(spec, bad, mode)
    assert spec["depth"] == {"control_weight": 0.3}, "not mutated"

    assert TS.scenario_prompt(SCENARIO) == PROMPT and TS.scenario_look(SCENARIO) == "weather=rain,time_of_day=midday"
    plain = {**SCENARIO, "look": {"weather": "unknown"}}
    assert (
        TS.scenario_prompt(plain).endswith("3 metres per second slower.")
        and TS.scenario_look(plain) == "weather=unknown"
    )
    # each unit in words; a unit sign without a number stays
    one = {"description": "1 m/s, 1 m, 1 s, 6 m/s2, 50 km/h, 2.5m/s, gap 8m; ms, m/s alone"}
    assert TS.scenario_prompt(one).split(": ", 1)[1] == (
        "1 metre per second, 1 metre, 1 second, 6 metres per second squared, 50 kilometres per hour, "
        "2.5 metres per second, gap 8 metres; ms, m/s alone."
    )
    for bad in ({**SCENARIO, "description": "cut \x1b[31min"}, {**SCENARIO, "description": "x " * 400}, []):
        with pytest.raises(TS.PresetError):
            TS.scenario_prompt(bad)
    assert TS.scenario_licence(SCENARIO) == ""  # no dataset content, and no note that would mark it confidential
    for kind in ("scene", "usdz", None):
        assert "PhysicalAI-AV" in TS.scenario_licence({**SCENARIO, "map": {"kind": kind}}), kind


@pytest.mark.parametrize("control", ["both", "preset"])
def test_the_runner_takes_the_preview_as_its_one_clip(tmp_path, control):
    """run_transfer.sh scenario_input records the preview and its map's terms, but not a prompt made from the
    scenario."""
    env, s3, _ = fake_aws_cli(tmp_path)
    scene = {**SCENARIO, "map": {"kind": "scene", "ref": "<nurec-run-id>"}}  # can be PhysicalAI-AV: confidential
    _preview(s3, *((TRANSFER_FILES[:2], scene) if control == "preset" else (TRANSFER_FILES, SCENARIO)))
    text = (ROOT / "scripts/run_transfer.sh").read_text()
    block = text[text.index("CONTROL_ARGS=()\n") : text.index('[ -z "$SCENARIO_RUN" ] || scenario_input\n')]
    start = text.index("# A scenario's prompt is not recorded")
    record = text[start : text.index("\n", text.index("run_record param prompt_text", start)) + 1]  # PROMPT_TEXT
    script = (
        'set -uo pipefail\n. "$1/scripts/run_paths.sh"\nphase() { echo "$1"; }\nin_fail() { echo "FAIL: $1"; exit 1; }\n'
        'run_record() { echo "$*" >> "$T_REC"; }\n' + block + "scenario_input\n" + record + "\n"
        'printf "%s\\n" "$PROMPT_TEXT" > "$SPEC_DIR/prompt.txt"\n'
        'python3 -I "$SPEC_PY" build --preset "$1/scripts/transfer_presets/sim2real.json" --name "${CID}_sim2real" '
        '--video "$IN_DIR/$CID.mp4" --out "$SPEC_DIR/spec.json" --prompt-file "$SPEC_DIR/prompt.txt" '
        '${CONTROL_ARGS[@]+"${CONTROL_ARGS[@]}"}\n'
    )
    spec_dir, in_dir, rec = tmp_path / "spec", tmp_path / "in", tmp_path / "records"
    given = {"PROMPT_TEXT": "Night, wet road."} if control == "preset" else {}
    run_env = _env(
        env,
        SCENARIO_RUN=RID,
        SCENARIO_CONTROL=control,
        SPEC_PY=str(ROOT / "scripts/transfer_spec.py"),
        SPEC_DIR=str(spec_dir),
        IN_DIR=str(in_dir),
        T_REC=str(rec),
        **given,
    )
    r = run_bash(script, ROOT, env=run_env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    cid = f"scenario-{RID}"
    spec = json.loads((spec_dir / "spec.json").read_text())
    assert (
        spec["video_path"] == str(in_dir / f"{cid}.mp4") and (in_dir / f"{cid}.mp4").read_text() == "preview/front.mp4"
    )
    assert spec["edge"] == {"control_weight": 1.0}, "the preset's control stays"
    records = rec.read_text().splitlines()
    assert f"input s3://b/{FOLDER}preview/front.mp4 clip:{cid}" in records
    assert "param scenario_look weather=rain,time_of_day=midday" in records and f"param scenario_run {RID}" in records
    if control == "both":
        assert spec["prompt"] == PROMPT and "param prompt_from scenario" in records
        assert not any(x.startswith("param prompt_text") for x in records), "the scenario's text stays out of run.json"
        assert not any(x.startswith("param data_licence") for x in records), "a template road: no note"
        for k in ("depth", "seg"):
            assert spec[k] == {"control_weight": 1.0, "control_path": str(in_dir / f"{cid}.{k}.mp4")}
    else:
        assert spec["prompt"] == "Night, wet road." and "param prompt_from scenario" not in records
        assert "param prompt_text Night, wet road." in records
        assert any(x.startswith("param data_licence") and "PhysicalAI-AV" in x for x in records), records
        assert "depth" not in spec and "seg" not in spec


# ---------------------------------------------------------------------------------------------------------
# Route b: cosmos3-wsm steps 0 to 6 of a scenario, and the captions of cosmos3-auto
# ---------------------------------------------------------------------------------------------------------
ADAPTER = """\
out="${@: -1}"; echo "$*" > "$out/adapter-args"
mkdir -p "$out/scene" && echo '{}' > "$out/scene/timeline.json"
echo '{"ok": true}' > "$out/roundtrip.json" && echo '{"ok": true, "source": "scenario"}' > "$out/map-alignment.json"
echo '{"ok": true, "clip_id": "scenario-cut_in_left-aaaaaaaaaaaa"}'
"""


def _run_wsm_head(tmp_path: Path, env: dict, given: dict, adapter_body: str):
    """run_cosmos3.sh run_wsm up to the render, a fake adapter as NCORE_PY: (result, records folder, W)."""
    tools, t = tmp_path / "tools", tmp_path / "t"
    (tools / "cosmos3").mkdir(parents=True)
    t.mkdir()
    (tools / "cosmos3/wsm-requirements.txt").write_text("")
    (tools / "transfer_ncore").symlink_to(ROOT / "scripts/transfer_ncore")
    adapter = write_exe(t, "adapter", adapter_body)
    for name, body in (
        ("fetch_verified.sh", "install_uv() { :; }\n"),
        ("cache.sh", ":\n"),
        ("ncore_clip.sh", f'ncore_venv() {{ echo "$*" > "$T/venv"; NCORE_PY="{adapter}"; }}\n'),
        ("hf_token.sh", 'hf_token_export() { echo used > "$T/hf"; return 1; }\n'),
    ):
        (tools / name).write_text(body)
    text = (ROOT / "scripts/run_cosmos3.sh").read_text()
    head = text[text.index("\nrun_wsm() {") + 1 : text.index("  # --- 7. Render")] + "}\n"
    script = (
        'set -uo pipefail\n. "$ROOT/scripts/run_paths.sh"\nphase() { echo "$1"; }\nfail() { echo "FAIL: $1"; exit 1; }\n'
        'retry3() { "$@"; }\nrun_record() { echo "$*" >> "$T/records"; }\nfetch_tools() { echo "$*" >> "$T/fetched"; }\n'
        'sudo() { echo "$*" >> "$T/sudo"; }\n'
        'framework_checkout() { mkdir -p "$WSM_DIR/skills/scenario-to-rds-hq/assets" '
        '&& echo "{}" > "$WSM_DIR/skills/scenario-to-rds-hq/assets/hyperion8.json"; }\n'
        + "".join(_function(text, f) for f in ("wsm_adapter_env", "wsm_scenario", "wsm_sequence"))
        + head
        + "run_wsm && echo HEAD_OK\n"
    )
    w = tmp_path / "w"
    run_env = _env(
        env,
        **pins_env(),
        **{
            "SCENARIO_RUN": "",
            "CLIP_ID": "",
            "NCORE_S3": "",
            "SCENE_MAP": "",
            "NCORE_START_S": "0",
            "WSM_V3": "0",
            **given,
        },
        ROOT=str(ROOT),
        T=str(t),
        TOOLS=str(tools),
        W=str(w),
        HOME=str(tmp_path),
        MODE="wsm",
        COSMOS_FRAMEWORK_REF="c" * 40,
        MAP_ALIGN_MAX_M="2",
        MV_VIEWS="",
        UD_GUARD_MIN="120",
        S3="s3://b/runs/stage=cosmos3/x",
        WSM_DIR=str(tmp_path / "fw/wsm"),
    )
    r = run_bash(script, env=run_env, capture_output=True, text=True, timeout=60)
    assert not (t / "hf").exists(), "no Hugging Face token"
    return r, t, w


@pytest.mark.parametrize(
    "change,error",
    [
        ({}, None),
        ({"map": {"kind": "scene", "ref": RID}}, "route b reads a road that compile makes"),
        (
            {"map": {"kind": "xodr", "ref": "s3://b/datasets/maps/m/map.xodr"}},
            "route b reads a road that compile makes",
        ),
        ({"CLIP_ID": "01d3588e-bca7-4a18-8e74-c6cfe9e996db"}, "set exactly one of CLIP_ID, SCENARIO_RUN and NCORE_S3"),
        ({"WSM_V3": "1"}, "WSM_V3=1 needs CLIP_ID"),
    ],
)
def test_route_b_reads_no_dataset_and_hands_the_render_the_adapters_scene(tmp_path, change, error):
    """With SCENARIO_RUN: no Hugging Face token, no NVIDIA map, no NCore clip. run.json records the road's terms."""
    env, s3, _ = fake_aws_cli(tmp_path)
    scenario = {**SCENARIO, **{k: v for k, v in change.items() if k == "map"}}
    _preview(s3, ROUTE_B_FILES, scenario)
    given = {"SCENARIO_RUN": RID, **{k: v for k, v in change.items() if k != "map"}}
    r, t, w = _run_wsm_head(tmp_path, env, given, ADAPTER)
    if error:
        assert r.returncode == 1 and error in r.stdout and not (w / "adapter-args").exists(), r.stdout + r.stderr
        return
    assert r.returncode == 0 and "HEAD_OK" in r.stdout, r.stdout + r.stderr
    records = (t / "records").read_text().splitlines()
    assert f"input s3://b/{FOLDER}input/ scenario" in records and f"param scenario_run {RID}" in records
    assert "param scenario_clip scenario-cut_in_left-aaaaaaaaaaaa" in records
    assert not any(x.startswith("param data_licence") for x in records), "a template road: no note"
    assert not any(x.startswith(("param clip_id", "hf_account")) for x in records), records
    # run_wsm's fetches alone must load the adapter and its map reader
    box = tmp_path / "box"
    for p in (t / "fetched").read_text().split():
        src, dst = ROOT / "scripts" / p, box / p
        if p.endswith("/"):
            shutil.copytree(src, dst)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    code = "import runpy, sys; runpy.run_path(sys.argv[1])['_scene_module'](); print('ok')"
    got = run_python("-I", "-c", code, box / "cosmos3/scenario_rds_hq.py", capture_output=True, text=True, cwd=box)
    assert got.stdout == "ok\n", got.stderr
    venv = (t / "venv").read_text().split()
    assert any(v.startswith("pyarrow==") for v in venv) and any(v.startswith("defusedxml==") for v in venv)
    args = (w / "adapter-args").read_text()
    assert f"--run {w}/scenario --rig {tmp_path}/fw/wsm/skills/scenario-to-rds-hq/assets/hyperion8.json" in args
    assert "--cameras camera_front_wide_120fov," in args
    for f in ("roundtrip.json", "map-alignment.json", "timeline.json", "scenario/scenario.json"):
        assert (w / "out" / f).is_file(), f


SEQ_ADAPTER = """\
out="${@: -1}"; echo "$*" > "$out/adapter-args"
mkdir -p "$out/scene" && echo '{}' > "$out/scene/timeline.json"
echo '{"ok": true, "source": "sequence"}' > "$out/map-alignment.json"
echo '{"clip_id": "sequence-drive_1-aaaaaaaaaaaa"}'
"""


@pytest.mark.parametrize(
    "change,error",
    [
        ({}, None),
        (
            {"SCENE_MAP": "s3://b/maps/source=a/drive_id=bb1/run_id=01mcc5rm00000000000000001d/map.xodr"},
            "SCENE_MAP must",
        ),
        ({"SCENE_MAP": "s3://other/datasets/drive_1/map.xodr"}, "SCENE_MAP must"),
        ({"NCORE_S3": "s3://b/runs/stage=nurec/x/"}, "NCORE_S3 must be under"),
        ({"NCORE_START_S": "3601"}, "NCORE_START_S must be 0-3600"),
    ],
)
def test_a_sequence_of_your_own_reads_no_dataset_and_hands_the_render_its_scene(tmp_path, change, error):
    """With NCORE_S3 and SCENE_MAP: no Hugging Face token, no NVIDIA map. cosmos3-auto reads the recorded RDS-HQ clip
    name (plan.py wsm-run)."""
    env, s3, _ = fake_aws_cli(tmp_path)
    for f in ("drive_1.json", "drive_1.ncore4.zarr.itar", "map.xodr"):
        (s3 / "b/datasets/drive_1").mkdir(parents=True, exist_ok=True)
        (s3 / "b/datasets/drive_1" / f).write_text(f)
    given = {
        "NCORE_S3": "s3://b/datasets/drive_1/",
        "SCENE_MAP": "s3://b/datasets/drive_1/map.xodr",
        "NCORE_START_S": "3",
        **change,
    }
    r, t, w = _run_wsm_head(tmp_path, env, given, SEQ_ADAPTER)
    if error:
        assert r.returncode == 1 and error in r.stdout and not (w / "adapter-args").exists(), r.stdout + r.stderr
        return
    assert r.returncode == 0 and "HEAD_OK" in r.stdout, r.stdout + r.stderr
    records = (t / "records").read_text().splitlines()
    assert "input s3://b/datasets/drive_1/ ncore" in records and "input s3://b/datasets/drive_1/map.xodr map" in records
    assert "param sequence_clip sequence-drive_1-aaaaaaaaaaaa" in records and "param ncore_start_s 3" in records
    assert not any(x.startswith(("param clip_id", "hf_account", "param scenario")) for x in records), records
    rig = f"{tmp_path}/fw/wsm/skills/scenario-to-rds-hq/assets/hyperion8.json"
    args = (w / "adapter-args").read_text()
    assert f"--meta {w}/clip/drive_1.json --map {w}/map.xodr --rig {rig} --cameras camera_front_wide_120fov," in args
    assert args.rstrip().endswith(f"--start 3 --out {w}")
    assert (w / "out/map-alignment.json").is_file() and (w / "out/timeline.json").is_file()
    # the same check of the fetched tools
    box = tmp_path / "box"
    for f in (t / "fetched").read_text().split():
        src, dst = ROOT / "scripts" / f, box / f
        if f.endswith("/"):
            shutil.copytree(src, dst)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    code = "import runpy, sys; runpy.run_path(sys.argv[1])['srb']._scene_module()._sibling('map_check'); print('ok')"
    got = run_python("-I", "-c", code, box / "cosmos3/sequence_rds_hq.py", capture_output=True, text=True, cwd=box)
    assert got.stdout == "ok\n", got.stderr


def test_transfer_auto_of_a_scenario_captions_every_view_with_its_text(tmp_path):
    """run_auto without CAPTIONS_S3. The preset's values replace the look's. The text pre-check reads the texts as for
    a clip."""
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(SCENARIO))
    cams = ["camera_front_wide_120fov", "camera_rear_tele_30fov"]
    r = run_python(
        "-I",
        ROOT / "scripts/cosmos3/plan.py",
        "scenario-captions",
        "--scenario",
        path,
        "--cameras",
        ",".join(cams),
        "--out",
        tmp_path / "in",
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    texts = P.auto_captions(
        str(ROOT / "scripts/cosmos3_presets/auto"), ["night_rain"], cams, str(tmp_path / "in"), str(tmp_path / "out")
    )
    night = P.load_preset(str(ROOT / "scripts/cosmos3_presets/auto/night_rain.json"), "auto")
    want = f"{PROMPT.removesuffix(' Weather: rain. Time of day: midday.')} {P.property_sentence(night)}"
    assert texts == {f"night_rain/{c}": want for c in cams} and want.count("Time of day:") == 1
    path.write_text(json.dumps({**SCENARIO, "description": "\x07"}))
    with pytest.raises(P.PlanError):
        P.scenario_captions(str(path), cams, str(tmp_path / "bad"))
    assert not os.path.exists(tmp_path / "bad")

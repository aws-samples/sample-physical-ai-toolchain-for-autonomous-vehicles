"""The Sim-Auto renderer of AlpaSim (RENDERER=sim-auto): input rules, fetch, service, guardrail proxy, GPU checks and
image (docs/design/generative-simulation.md D36-D45). OmniDreams: tests/test_omnidreams_renderer.py."""

from __future__ import annotations

import datetime as dt
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

import cfn
from helpers import (
    ALPASIM_PIN,
    UNSPECIFIED,
    alpasim_clone,
    code_only,
    load_module,
    pins_env,
    run_bash,
)
from sfn_fakes import FakeEc2, FakeS3, use, validate
from stacks import layout as L
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
DIR = ROOT / "scripts/sim_auto_renderer"
OMNI = ROOT / "scripts/omnidreams_renderer"
OMNI_HELPER = ROOT / "scripts/alpasim_renderer.sh"
HELPER = DIR / "sim_auto.sh"
RUNNER = ROOT / "scripts/run_alpasim.sh"
fetch = load_module("sim_auto_renderer_fetch", DIR / "fetch.py")
check = load_module("sim_auto_renderer_check", DIR / "check.py")
sim_proxy = load_module("sim_auto_renderer_proxy", DIR / "sim_auto_proxy.py")
omni_proxy = load_module("sim_auto_omnidreams_guard_proxy", OMNI / "guard_proxy.py")
sim_auto_fetch = load_module("sim_auto_fetch_of_the_desktop", ROOT / "scripts/desktop/lib/sim_auto_fetch.py")
PINS = pins_env()
SA = {"RENDERER": "sim-auto", "DRIVER": "alpamayo1_5_1cam", "SCENE_IDS": "clipgt-a,clipgt-b"}
# What run_alpasim.sh sets before its checks: every launch key, and its defaults
RUNNER_DEFAULTS = {
    **{k: "" for k in S.STAGES["alpasim"]["env"]},
    **{"DRIVER": S.OMNIDREAMS_DRIVER, "EGO": "closed", "TRAFFIC": "replay", "HARMONIZER": "0", "SCENE_EDIT": "0"},
    **{"RENDERER": "nurec", "TOPOLOGY": "1gpu"},
}
PLUGIN = {"DRIVER_PLUGIN": "s3://gpu-bucket/models/alpasim/p/p-1.0-py3-none-any.whl", "DRIVER_PLUGIN_SHA256": "a" * 64}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sh(tmp: Path, body: str, env: dict, *args) -> subprocess.CompletedProcess:
    """`body` after the OmniDreams and Sim-Auto helpers, sourced as run_alpasim.sh does. `args` are $3…"""
    records = tmp / "records.log"
    records.write_text("")
    pre = 'phase() { echo "[PHASE] $*"; }; run_record() { echo "$*" >> "$RECORDS"; }\n. "$1"\n. "$2"\n'
    return run_bash(
        pre + body,
        OMNI_HELPER,
        HELPER,
        *args,
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "RECORDS": str(records), **PINS, **env},
    )


# --- D8: the same input rules in the runner and in stages.py ----------------------------------------------------------
@pytest.mark.parametrize(
    "change",
    [
        {},
        {"DRIVER": "", "SCENE_IDS": ""},  # a bare --renderer sim-auto: its driver and the default scene
        {"DRIVER": "vavam"},
        {"DRIVER": "alpamayo2_edge_1cam"},
        {"SCENE_IDS": "clipgt-a", "SCENE_UUID": "0a1b2c3d-0000-4000-8000-000000000001", "SCENE_SHA256": "a" * 64},
        {"SCENE_IDS": "", "SUITE": "public_2604"},
        {"SCENE_IDS": "", "SUITE": "public_2601_video_model", "WIZ_EXTRA": "scenes.limit_to_first_n=3"},
        {"SCENE_IDS": "", "SUITE": "public_2601"},  # a suite that has no video-model conditioning
        {"TRAFFIC": "catk", "KEEP_STEPS": "1"},
        {"ATTENTION": "flex"},  # the GPU decides auto and refuses flash4 on 12.0 (renderer_gpu_check)
        {"ATTENTION": "flash4"},
        # one camera: the six-camera drivers are refused, as are the others of AlpaSim
        {"DRIVER": "alpamayo2_edge"},
        {"DRIVER": "alpamayo1_5"},
        {"DRIVER": "alpamayo2"},
        {"DRIVER": "alpamayo1"},
        # a scene from your drives is taken, an NVIDIA scene's start and a driver plugin are not (D37, D44)
        {"SCENE_IDS": "", "NUREC_RUN": "01mcc5rm000000000000000018"},
        {"SCENE_IDS": "", "SCENE_USDZ": "s3://gpu-bucket/runs/stage=nurec/x/artifacts/last.usdz"},
        {"SCENE_IDS": "", "NUREC_RUN": "01mcc5rm000000000000000018", "START_OFFSET_US": "1680271"},
        {"SCENE_IDS": "", "NUREC_RUN": "01mcc5rm000000000000000018", "FRONT_CAMERA": "camera_front"},
        {"START_OFFSET_US": "1000"},  # an NVIDIA scene starts from its first frame
        {"SCENE_IDS": "", "SCENE_USDZ": "s3://gpu-bucket/runs/stage=nurec/x/artifacts/last.usdz", "GROUND": "none"},
        {"SCENE_IDS": "", "NUREC_RUN": "01mcc5rm000000000000000018", "SCENE_START_US": "2000000"},
        {"SCENE_IDS": "", "NUREC_RUN": "01mcc5rm000000000000000018", "WIZ_EXTRA": "++runtime.extra_cameras=[]"},
        {
            "SCENE_IDS": "clipgt-a",
            "SCENE_UUID": "0a1b2c3d-0000-4000-8000-000000000001",
            "SCENE_START_US": "2000000",
        },
        {"FRONT_CAMERA": "camera_front"},
        {"GROUND": "none"},
        {"SCENE_MAP": "s3://gpu-bucket/datasets/maps/a/map.xodr"},
        {**PLUGIN, "DRIVER": "own_student"},
        # what changes NuRec scenes or the path, as for OmniDreams
        {"EGO": "logged"},
        {"HARMONIZER": "1"},
        {"SCENE_EDIT": "1", "NAV_TEXT": "Turn left in 40m"},
        {"ALPAGYM_RUN": "01mcc5rm00000000000000001b"},
        {"OPENSCENARIO": "s3://gpu-bucket/datasets/a.xosc", "OPENSCENARIO_TRACKS": "Lead:4"},
        {"PLANNER_DELAY_MS": "00"},
        {"PLANNER_DELAY_MS": "120"},
        # WIZ_EXTRA: what the runner sets itself
        {"WIZ_EXTRA": "+cameras=4cam_1080"},
        {"WIZ_EXTRA": "a=1;++chunking=8frame"},
        {"WIZ_EXTRA": "chunking=cosmos3_sim_auto_requery_100ms"},
        {"WIZ_EXTRA": "renderer=cosmos3_sim_auto_external"},
        {"WIZ_EXTRA": "defines.cosmos3_sim_auto_resolution=720p"},
        {"WIZ_EXTRA": "defines.cosmos3_sim_auto_checkpoint=/tmp/other"},
        {"WIZ_EXTRA": "services.renderer.command=[x]"},
        {"WIZ_EXTRA": "~services.renderer.environments"},
        {"WIZ_EXTRA": "scenes.test_suite_id=public_2604"},
        {"WIZ_EXTRA": "wizard.external_services.renderer=['10.0.1.5:50051']"},
        {"WIZ_EXTRA": "runtime.renderer.video_model_config.chunk_frames=3"},
        {"WIZ_EXTRA": "runtime.simulation_config.control_timestep_us=99999"},
        {"WIZ_EXTRA": "runtime.simulation_config.force_gt_duration_us=3000000"},
        {"WIZ_EXTRA": "++runtime.simulation_config.start_time_offset_us=4000000"},
        {"WIZ_EXTRA": "runtime.simulation_config.cameras=[{logical_id:camera_front_wide_120fov,height:480,width:832}]"},
        {"WIZ_EXTRA": "runtime.renderer.video_model_config.text_prompt_positive=Rainy street at dusk"},  # guarded
        # prompt items that Hydra stops on the instance or that change nothing (D48)
        {"WIZ_EXTRA": "runtime.renderer.video_model_config.text_prompt_positive=Rainy, wet street"},
        {"WIZ_EXTRA": 'runtime.renderer.video_model_config.text_prompt_positive="Rainy, wet street"'},
        {"WIZ_EXTRA": "++runtime.renderer.video_model_config.text_prompt_positive='Rainy, wet street'"},
        {"WIZ_EXTRA": "runtime.renderer.video_model_config.text_prompt_positive='The driver's view, rainy'"},
        {"WIZ_EXTRA": 'runtime.renderer.video_model_config.text_prompt_positive="He said "stop" now"'},
        {"WIZ_EXTRA": 'runtime.renderer.video_model_config.text_prompt_positive="Rainy street\\"'},
        {"WIZ_EXTRA": "runtime.renderer.video_model_config.text_prompt_positive=  "},
        {"WIZ_EXTRA": "runtime.renderer.video_model_config.text_prompt_positive=NULL"},
        {"WIZ_EXTRA": "+runtime.renderer.video_model_config.text_prompt_positive=Rain"},
        {"WIZ_EXTRA": "~runtime.renderer.video_model_config.text_prompt_positive"},
        {"WIZ_EXTRA": 'runtime.renderer.video_model_config.text_prompt_positive="Rain at ${oc.env:HOME}"'},
        {"WIZ_EXTRA": "++runtime.renderer.video_model_config.text_prompt_negative=blur"},
        {"WIZ_EXTRA": "wizard.log_level=DEBUG"},
    ],
)
def test_the_runner_and_the_launch_paths_refuse_the_same_sim_auto_inputs(tmp_path, change):
    """renderer_validate runs before the clone. Each refusal says what to do instead."""
    env = {k: v for k, v in {**SA, **change}.items() if v}
    try:
        S.validate_params("alpasim", env)
        launch = True
    except S.InvalidInput as e:
        launch, why = False, str(e)
    r = _sh(tmp_path, "set -u\nrenderer_validate", {**RUNNER_DEFAULTS, **env})
    assert (r.returncode == 0) == launch, (change, r.stdout + r.stderr)
    if not launch:
        assert re.search(r"\b(give|drop|run them with|runs? with)\b", why), why
        fail = next(line for line in r.stdout.splitlines() if "FAIL:" in line)
        assert re.search(r"\b(give|drop|run them with|runs with)\b", fail), fail


@pytest.mark.parametrize(
    "wiz_extra",
    [
        "deploy=managed_flashdreams",
        "+runtime.renderer.kind=sensorsim",
        "wizard.debug_flags.use_localhost=true",
        "++wizard.run_mode=SERVER",
    ],
)
def test_the_keys_of_every_renderer_are_refused_by_both_paths_too(tmp_path, wiz_extra):
    """The runner sets these itself (wizard_choices). stages.py refuses them with the generic rule."""
    env = {**SA, "WIZ_EXTRA": wiz_extra}
    with pytest.raises(S.InvalidInput, match="WIZ_EXTRA"):
        S.validate_params("alpasim", env)
    r = _sh(tmp_path, "set -u\nrenderer_validate", {**RUNNER_DEFAULTS, **env})
    assert r.returncode == 1 and "FAIL: RENDERER=sim-auto: WIZ_EXTRA" in r.stdout, r.stdout


def test_the_runner_and_stages_share_the_sim_auto_facts(tmp_path):
    """bin/run-gpu.sh checks the deployed copy of each file that renderer_code loads. The runner's marker is the
    helper."""
    body = (
        'printf "%s\\n" "$RENDERER_DRIVER" "$RENDERER_DRIVERS" "$RENDERER_SUITES"\n'
        'echo "${RENDERER_WIZ_REFUSED[*]}"; echo "$RENDERER_WIZ_TAKEN"\n'
        "echo $RENDERER_REFUSED_EDIT; echo $RENDERER_REFUSED_DRIVER; echo $RENDERER_REFUSED_OWN_SCENE\n"
        "echo $RENDERER_REFUSED_PLUGIN\n"
        'aws() { echo "${3#s3://b/code/scripts/}"; }\nrenderer_code'  # what it loads: aws s3 cp <key> <file>
    )
    r = _sh(tmp_path, body, {"BUCKET": "b", "RENDERER_CODE": str(tmp_path / "code")})
    assert r.returncode == 0, r.stdout + r.stderr
    driver, drivers, suites, wiz, taken, edit, alpagym, own, plugin, *loads = r.stdout.splitlines()
    assert (driver, tuple(drivers.split()), tuple(suites.split())) == (
        S.OMNIDREAMS_DRIVER,
        S.SIM_AUTO_DRIVERS,
        S.OMNIDREAMS_SUITES,
    )
    assert (tuple(wiz.split()), (taken,)) == (S.SIM_AUTO_WIZ_EXTRA_REFUSED, S.OMNIDREAMS_WIZ_EXTRA_TAKEN)
    groups = list(S.SIM_AUTO_REFUSED_WHY.values())
    assert [sorted(edit.split()), sorted(alpagym.split())] == [sorted(g) for g in groups]
    assert (sorted(own.split()), sorted(plugin.split())) == (
        sorted(S.SIM_AUTO_REFUSED_OWN_SCENE),
        sorted(S.SIM_AUTO_REFUSED_PLUGIN),
    )
    assert check.SUITES == S.OMNIDREAMS_SUITES  # the suites of the runner's scene check, in order
    assert check.SUBSAMPLE == load_module("omnidreams_check_for_facts", OMNI / "check.py").SUBSAMPLE
    runner = RUNNER.read_text()
    # OmniDreams' default scene, so that the two world models run the same one
    line = re.search(r'^\[ "\$\{RENDERER:-\}" != sim-auto \](?:[^\n]*\\\n)*[^\n]*$', runner, re.M)
    assert line
    r = run_bash(
        f'SCENE_IDS= SUITE=\n{line.group(0)}\necho "$SCENE_IDS"',
        env={"PATH": "/usr/bin:/bin", "RENDERER": "sim-auto"},
        capture_output=True,
        text=True,
    )
    assert r.stdout.split() == [S.OMNIDREAMS_SCENE]
    # a route b scene: the checked params' renderer without RENDERER, and no NVIDIA scene (D49)
    head = re.search(
        r'^TRANSFER_AUTO_RUN="\$\{TRANSFER_AUTO_RUN:-\}"\n.*?^\[ "\$\{RENDERER:-\}" != sim-auto \](?:[^\n]*\\\n)*[^\n]*$',
        runner,
        re.M | re.S,
    ).group(0)
    for given, want in (({}, S.TRANSFER_AUTO_RENDERER), ({"RENDERER": "omnidreams"}, "omnidreams")):
        r = run_bash(
            f'SCENE_IDS= SUITE=\n{head}\necho "$RENDERER" "[$SCENE_IDS]"',
            env={"PATH": "/usr/bin:/bin", "TRANSFER_AUTO_RUN": "01mcc5rm000000000000000021", **given},
            capture_output=True,
            text=True,
        )
        assert r.stdout.split() == [want, "[]"], r.stdout + r.stderr
    # the wizard's driver preset: AlpaSim's own, or the video model's VaVAM preset
    block = re.search(
        r'^if \[ "\$RENDERER" = sim-auto \]; then\n  \[ "\$DRIVER" != vavam \].*?^fi\n', runner, re.S | re.M
    ).group(0)
    for d, want in (("vavam", "vavam_video_model"), ("alpamayo1_5_1cam", "alpamayo1_5_1cam")):
        r = run_bash(f'run_record() {{ :; }}\nRENDERER=sim-auto DRIVER={d} WIZ_DRIVER={d}\n{block}echo "$WIZ_DRIVER"',
                     capture_output=True, text=True)  # fmt: skip
        assert r.stdout.split() == [want]
    assert sorted(check.SUBSAMPLE) == sorted(["vavam_video_model", "alpamayo1_5_1cam", "alpamayo2_edge_1cam"])
    run_gpu = code_only((ROOT / "bin/run-gpu.sh").read_text())
    assert re.findall(r"!= sim-auto \] \|\| WAIT_EXTRA_MIN=\$\(\( WAIT_EXTRA_MIN \+ (\d+) \)\)", run_gpu) == [
        str(S.SIM_AUTO_GUARD_EXTRA_MIN)
    ]
    deployed = re.search(r"^SIM_AUTO_DEPLOYED=\((.*?)\)", run_gpu, re.M | re.S).group(1).split()
    assert loads and sorted(deployed) == sorted({"run_alpasim.sh", "alpasim_renderer.sh", "sim_auto_renderer/sim_auto.sh", "pins.env"} | set(loads) | {"omnidreams_renderer/check.py", "map_from_path.py"}), deployed  # fmt: skip
    assert all((ROOT / "scripts" / f).is_file() for f in loads), loads
    assert "sim_auto_renderer/sim_auto.sh" not in loads  # the runner loads it itself, before renderer_code
    assert S.RENDERER_RUNNER_SCRIPTS["sim-auto"] == "code/scripts/sim_auto_renderer/sim_auto.sh"
    assert (ROOT / "scripts/sim_auto_renderer/sim_auto.sh").is_file()


def test_a_bare_sim_auto_launch_gets_the_defaults_of_the_world_model_renderers():
    """The wait covers the runner's longer guard. Batch does not take it. A batch's summaries keep it apart from
    NuRec."""
    p = S.validate_params("alpasim", {"RENDERER": "sim-auto"})
    assert (p["DRIVER"], p["SCENE_IDS"]) == (S.OMNIDREAMS_DRIVER, S.OMNIDREAMS_SCENE)
    assert S.validate_params("alpasim", {"RENDERER": "sim-auto", "SUITE": "public_2604"}).get("SCENE_IDS") is None
    assert S.instance_types("alpasim", p) == S.OMNIDREAMS_TYPES + S.SIM_AUTO_FLASH4_TYPES
    assert S.instance_types("alpasim", {**p, "DRIVER": "alpamayo1_5_1cam"}) == (
        S.OMNIDREAMS_ALPAMAYO_TYPES + S.SIM_AUTO_FLASH4_TYPES
    )
    ud = S.STAGES["alpasim"]["ud_guard_min"]
    assert S.guard_minutes("alpasim", p) == (ud, ud + S.WAIT_MARGIN_MIN + S.SIM_AUTO_GUARD_EXTRA_MIN)
    assert S.guard_minutes("alpasim", {**p, "DRIVER": "alpamayo2_edge_1cam"})[1] == (
        ud + S.WAIT_MARGIN_MIN + S.SIM_AUTO_GUARD_EXTRA_MIN + S.A2E_GUARD_EXTRA_MIN
    )
    assert S.max_wait_min("alpasim") >= max(S.guard_minutes("alpasim", {**p, "DRIVER": d})[1] for d in S.A2E_DRIVERS)
    assert S.validate_for("alpasim", "ec2", {"RENDERER": "sim-auto"})["params"] == p
    with pytest.raises(S.InvalidInput, match="BACKEND=ec2"):
        S.validate_for("alpasim", "batch", {"RENDERER": "sim-auto"})
    ab = load_module("alpasim_batch_for_sim_auto", ROOT / "scripts/alpasim_batch.py")
    assert ab.WORLD_MODEL_RENDERERS == S.WORLD_MODEL_RENDERERS and "sim-auto" in S.WORLD_MODEL_RENDERERS


def test_sim_auto_takes_g7e_first_and_each_type_gets_the_attention_of_its_gpu(tmp_path):
    """After OmniDreams' types, the 8-GPU types of the released FlashAttention-4 config, which the runner role's
    patterns take. The runner's copies of the capabilities and types are stages.py's. The plan's instance line names
    the cost class of the p types (D37)."""
    from pipeline_cli.lib import launch as lib

    g7e, p = S.OMNIDREAMS_TYPES, S.SIM_AUTO_FLASH4_TYPES
    for driver in S.SIM_AUTO_DRIVERS:
        want = (S.OMNIDREAMS_ALPAMAYO_TYPES if driver == S.OMNIDREAMS_OWN_GPU_DRIVER else g7e) + p
        assert S.instance_types("alpasim", {"RENDERER": "sim-auto", "DRIVER": driver}) == want, driver
        assert S.instance_types("alpasim", {"RENDERER": "sim-auto", "DRIVER": driver, "ATTENTION": "flash4"}) == p
    assert S.instance_types("alpasim", {"RENDERER": "omnidreams"}) == g7e
    for t in p:  # the runner role's ec2:InstanceType condition (orchestration_stack, StringLike)
        assert any(fnmatch.fnmatchcase(t, pat) for pat in S.EXPLICIT_TYPE_PATTERNS), t
        assert not any(fnmatch.fnmatchcase(t, pat) for pat in S.EXPLICIT_TYPE_EXCLUDED), t
    flash4 = {"RENDERER": "sim-auto", "ATTENTION": "flash4"}
    no_flash4 = r"ATTENTION=flash4 runs on compute capability .* only, not on g7e.12xlarge \(RTX PRO 6000, 12.0\): give"
    with pytest.raises(S.InvalidInput, match=no_flash4):
        S.instance_types("alpasim", flash4, ["g7e.12xlarge"])
    assert S.instance_types("alpasim", flash4, ["g7e.12xlarge", "p5.48xlarge"]) == ["g7e.12xlarge", "p5.48xlarge"]
    for attention in ("auto", "flex"):
        assert S.instance_types("alpasim", {**flash4, "ATTENTION": attention}, ["g7e.12xlarge"]) == ["g7e.12xlarge"]
    assert [S.sim_auto_attention(a, t) for a in ("", "flex", "flash4") for t in ("g7e.4xlarge", "p5.48xlarge")] == [
        "flex", "flash4", "flex", "flex", None, "flash4"
    ]  # fmt: skip
    assert S.validate_params("alpasim", {"RENDERER": "sim-auto", "ATTENTION": "flex"})["ATTENTION"] == "flex"
    with pytest.raises(S.InvalidInput, match="ATTENTION needs RENDERER=sim-auto"):
        S.validate_params("alpasim", {"RENDERER": "omnidreams", "ATTENTION": "flex"})
    row = next(r for r in lib.stage_rows("alpasim") if r.env == "ATTENTION")
    assert (row.flag, row.kind, row.choices) == ("--attention", lib.CHOICE, S.SIM_AUTO_ATTENTIONS)
    r = _sh(tmp_path, 'echo "$RENDERER_FLASH4_CAPS"; echo "$RENDERER_FLEX_CAPS"; echo "$RENDERER_FLASH4_TYPES"', {})
    assert [x.split() for x in r.stdout.splitlines()] == [list(S.SIM_AUTO_FLASH4_CAPS), list(S.SIM_AUTO_FLEX_CAPS), p]

    def instance(given: dict) -> str:
        return next(
            x for x in lib.renderer_notes("alpasim", {"RENDERER": "sim-auto", **given}) if x.startswith("instance ")
        )

    line = instance({})
    assert line.startswith(f"instance   {' '.join(g7e + p)} (the default):"), line
    assert f"--attention auto: FlexAttention (the runner's copy of the released config) on {' '.join(g7e)}; " in line
    assert f"FlashAttention-4 (the released config) on {' '.join(p)}." in line and "cost class of p5.48xlarge" in line
    line = instance({"ATTENTION": "flash4", "TYPES": "g7e.12xlarge p5.48xlarge"})
    assert "no attention (the runner stops: give --attention auto or flex) on g7e.12xlarge; Flash" in line, line
    assert "cost class" not in instance({"TYPES": "g7e.12xlarge"})


def test_a_batch_item_gives_its_launches_the_attention_of_sim_auto():
    """Another renderer, another value, or flash4 on RTX PRO 6000 types alone: the plan refuses the item."""
    ab = load_module("alpasim_batch_for_attention", ROOT / "scripts/alpasim_batch.py")
    (run,) = ab.expand([{"scenes": ["clipgt-a"], "renderer": "sim-auto", "attention": "flex"}])
    assert S.validate_params("alpasim", ab.launch_env(run))["ATTENTION"] == "flex"  # what the launch checks
    (plain,) = ab.expand([{"scenes": ["clipgt-a"], "renderer": "sim-auto"}])
    assert "ATTENTION" not in ab.launch_env(plain) and "ATTENTION" in ab.LAUNCH_SET_KEYS  # never from the shell
    for item, match in (
        ({"renderer": "omnidreams", "attention": "flex"}, "renderer: sim-auto item"),
        ({"renderer": "sim-auto", "attention": "flash3"}, "auto or flash4 or flex"),
        ({"renderer": "sim-auto", "attention": "flash4", "types": "g7e.12xlarge"}, "ATTENTION=flash4"),
    ):
        with pytest.raises(ValueError, match=match):
            ab.expand([{"scenes": ["clipgt-a"], **item}])


def test_the_plan_of_a_sim_auto_launch_names_its_pins_and_its_limits():
    """OmniDreams' plan keeps its own lines."""
    from pipeline_cli.lib import launch as lib

    text = "\n".join(lib.renderer_notes("alpasim", {"RENDERER": "sim-auto"}))
    assert "sim-auto: Cosmos 3 (Nano Sim-Auto)" in text and "399,996" in text and "seed 1" in text
    for _, pin in lib.SIM_AUTO_PINS:
        assert f"@{PINS['PIN_' + pin][:12]}" in text, pin
    assert "NuRec stays the renderer of validation scores" in text
    assert "no driver plugin: use OmniDreams for that" in text
    assert "palette" not in text and "guardrail term" not in text
    assert "Cosmos-Guardrail1" in text and "OMNIDREAMS" not in text
    other = "\n".join(lib.renderer_notes("alpasim", {"RENDERER": "omnidreams"}))
    assert "OmniDreams world model" in other and "Sim-Auto" not in other


# --- D7: the pinned files, and the code that names them ---------------------------------------------------------------
def _fake_hub(monkeypatch, files: dict[tuple[str, str], bytes], calls: list | None = None) -> None:
    """A huggingface_hub that writes `files` into the HF cache layout, with the real one's pattern rules."""

    def target(repo: str, rev: str, cache_dir) -> Path:
        return Path(cache_dir) / f"models--{repo.replace('/', '--')}" / "snapshots" / rev

    def hf_hub_download(repo_id, filename, *, revision, cache_dir, **_):
        p = target(repo_id, revision, cache_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(files[(repo_id, filename)])
        return str(p)

    def snapshot_download(repo_id, *, revision, cache_dir, allow_patterns=None, ignore_patterns=None, **_):
        if calls is not None:
            calls.append((repo_id, revision, allow_patterns, ignore_patterns))
        root = target(repo_id, revision, cache_dir)
        for (repo, name), data in files.items():
            if (
                repo == repo_id
                and (allow_patterns is None or any(fnmatch.fnmatch(name, p) for p in allow_patterns))
                and not any(fnmatch.fnmatch(name, p) for p in ignore_patterns or ())
            ):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(data)
        root.mkdir(parents=True, exist_ok=True)
        return str(root)

    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download, hub.snapshot_download = hf_hub_download, snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)


def _renderer_files() -> dict[tuple[str, str], bytes]:
    names = fetch.file_pins(PINS["PIN_SIM_AUTO_CKPT_SHA256"])
    files = {(fetch.CKPT_REPO, n): f"weights {n}".encode() for n in names}
    files[(fetch.CKPT_REPO, "model.safetensors.index.json")] = b"{}"
    files[(fetch.CKPT_REPO, "images/overview.png")] = b"png"  # the card's pictures: never downloaded
    files[(fetch.QWEN_REPO, "tokenizer.json")] = b"{}"
    files[(fetch.QWEN_REPO, "model-00001-of-00004.safetensors")] = b"not a tokenizer file"
    files[(fetch.WAN_REPO, fetch.WAN_FILE)] = b"vae"
    return files


def _pin_to(monkeypatch, files) -> None:
    """The real revisions, and checks that these stand-in bytes pass."""
    for k, v in PINS.items():
        monkeypatch.setenv(k, v)
    names = fetch.file_pins(PINS["PIN_SIM_AUTO_CKPT_SHA256"])
    monkeypatch.setenv("PIN_SIM_AUTO_CKPT_SHA256", " ".join(f"{n}={sha(files[(fetch.CKPT_REPO, n)])}" for n in names))


def test_the_checkpoint_pins_are_the_weight_files_of_the_pinned_revision():
    """The 6 transformer shards (the checkpoint's own index lists them), the VAE and the lidar VAE, by relative path."""
    pins = fetch.file_pins(PINS["PIN_SIM_AUTO_CKPT_SHA256"])
    shards = [n for n in pins if n.startswith("transformer/diffusion_pytorch_model-")]
    assert [re.search(r"-(\d{5}-of-\d{5})\.safetensors$", n).group(1) for n in shards] == [
        f"{i:05d}-of-00006" for i in range(1, 7)
    ]
    assert set(pins) - set(shards) == {"vae/diffusion_pytorch_model.safetensors", "lidar_vae/diffusion_pytorch_model.safetensors"}  # fmt: skip
    assert len(set(pins.values())) == len(pins)
    for bad in ("a.safetensors", "a.safetensors=xyz", "=" + "0" * 64):
        with pytest.raises(SystemExit, match="not <file>=<sha256>"):
            fetch.file_pins(bad)


def test_the_fetch_records_the_pinned_files_and_deletes_any_other(tmp_path, monkeypatch):
    """main points to each auxiliary repository's pin. stdout holds each weight file's sha256 for run.json."""
    files, calls = _renderer_files(), []
    _fake_hub(monkeypatch, files, calls)
    _pin_to(monkeypatch, files)
    hub = tmp_path / "hf/hub"
    rows = fetch.fetch_renderer(hub, sim_auto_fetch)
    names = fetch.file_pins(PINS["PIN_SIM_AUTO_CKPT_SHA256"])
    rev = PINS["PIN_SIM_AUTO_HF_REV"]
    name = next(iter(names))
    assert (f"{fetch.CKPT_REPO}/{name}", f"sha256:{sha(files[(fetch.CKPT_REPO, name)])}", f"hf@{rev}") in rows
    assert (fetch.CKPT_REPO, rev, "hf") in rows and len(rows) == len(names) + 3
    snap = hub / f"models--{fetch.CKPT_REPO.replace('/', '--')}/snapshots/{rev}"
    assert (snap / name).is_file() and not (snap / "images").exists()
    assert calls[0] == (fetch.CKPT_REPO, rev, None, ["images/*"])
    qwen = hub / f"models--{fetch.QWEN_REPO.replace('/', '--')}/snapshots/{PINS['PIN_QWEN3_VL_REV']}"
    assert (qwen / "tokenizer.json").is_file() and not (qwen / "model-00001-of-00004.safetensors").exists()
    for repo, pin in ((fetch.QWEN_REPO, "PIN_QWEN3_VL_REV"), (fetch.WAN_REPO, "PIN_WAN_VAE_REV")):
        assert (hub / f"models--{repo.replace('/', '--')}/refs/main").read_text() == PINS[pin]
    # the runner passes that snapshot to the generator
    got = run_bash('. "$1"\nrenderer_checkpoint /pai/hf', HELPER, capture_output=True, text=True, env=PINS)
    assert got.stdout == f"/pai/hf/hub/models--nvidia--Cosmos3-Nano-Sim-Auto/snapshots/{rev}"
    _fake_hub(monkeypatch, {**files, (fetch.CKPT_REPO, name): files[(fetch.CKPT_REPO, name)] + b"!"})
    with pytest.raises(SystemExit, match="does not match SIM_AUTO_CKPT_SHA256"):
        fetch.fetch_renderer(tmp_path / "bad/hub", sim_auto_fetch)
    assert not (tmp_path / f"bad/hub/models--nvidia--Cosmos3-Nano-Sim-Auto/snapshots/{rev}/{name}").exists()
    missing = {k: v for k, v in files.items() if k != (fetch.CKPT_REPO, name)}
    _fake_hub(monkeypatch, missing)
    with pytest.raises(SystemExit, match="is not in the snapshot"):
        fetch.fetch_renderer(tmp_path / "missing/hub", sim_auto_fetch)


def _upstream_files(tmp_path: Path) -> tuple[Path, Path]:
    """AlpaSim's files that fetch.py reads, from the pinned clone, and a cosmos-framework checkout."""
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")
    alpasim = tmp_path / "alpasim"
    for rel in (f"{fetch.ADAPTER}/Dockerfile", f"{fetch.ADAPTER}/server.py", "data/auto-init.sh",
                "docs/renderers/cosmos3_sim_auto.md"):  # fmt: skip
        out = subprocess.run(["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{rel}"], capture_output=True, check=True)
        (alpasim / rel).parent.mkdir(parents=True, exist_ok=True)
        (alpasim / rel).write_bytes(out.stdout)
    cosmos = tmp_path / "cosmos"
    (cosmos / fetch.FRAMEWORK_CHECKPOINTS).parent.mkdir(parents=True)
    # register_checkpoints' form: the repository and the revision as string constants
    (cosmos / fetch.FRAMEWORK_CHECKPOINTS).write_text(
        f'A = [("Qwen/Qwen3-VL-8B-Instruct", "{PINS["PIN_QWEN3_VL_REV"]}")]\n'
        f'B = dict(repository="Wan-AI/Wan2.2-TI2V-5B", revision="{PINS["PIN_WAN_VAE_REV"]}")\n'
    )
    return alpasim, cosmos


def test_the_fetch_stops_before_any_download_when_the_adapter_or_the_framework_name_other_files(tmp_path, monkeypatch):
    """The image and the proxy rely on the one bind and the seed rule (D7, D36)."""
    for k, v in PINS.items():
        monkeypatch.setenv(k, v)
    alpasim, cosmos = _upstream_files(tmp_path)
    assert fetch.code_errors(alpasim, cosmos) == []
    adapter = alpasim / fetch.ADAPTER
    original = {
        p: p.read_text() for p in (adapter / "Dockerfile", adapter / "server.py", alpasim / "data/auto-init.sh")
    }

    def bad(path: Path, old: str, new: str, error: str) -> None:
        path.write_text(original[path].replace(old, new))
        err = fetch.code_errors(alpasim, cosmos)
        path.write_text(original[path])
        assert any(error in e for e in err), (error, err)

    dockerfile = adapter / "Dockerfile"
    bad(dockerfile, PINS["PIN_SIM_AUTO_FLASHDREAMS_REF"], "0" * 40, "FLASHDREAMS_REV")
    bad(dockerfile, PINS["PIN_SIM_AUTO_COSMOS_FRAMEWORK_REF"], PINS["PIN_COSMOS_FRAMEWORK_REF"], "COSMOS_FRAMEWORK_REV")
    bad(alpasim / "data/auto-init.sh", PINS["PIN_SIM_AUTO_HF_REV"], "0" * 40, "SIM_AUTO_HF_REV")
    bad(adapter / "server.py", fetch.BIND, 'add_insecure_port(f"0.0.0.0:{args.port}")', "no single bind")
    bad(adapter / "server.py", fetch.SEED_RULE, "int(self.request.random_seed) or 7", "seed rule")
    (cosmos / fetch.FRAMEWORK_CHECKPOINTS).write_text('A = "Qwen/Qwen3-VL-8B-Instruct"\n')
    err = fetch.code_errors(alpasim, cosmos)
    assert len(err) == 2 and all("does not name" in e for e in err), err
    with pytest.raises(SystemExit, match="does not name"):
        fetch.code_check(alpasim, cosmos)
    with pytest.raises(SystemExit, match="cannot read"):
        fetch.code_check(tmp_path / "none", cosmos)


def test_the_proxys_seed_is_the_adapters_seed_1():
    """The proxy gives the default prompt's session seed 0, which is the adapter's seed 1. renderer_prepare records
    that as renderer_seed."""
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")
    server = subprocess.run(
        ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{fetch.ADAPTER}/server.py"], capture_output=True, text=True
    ).stdout
    r = run_bash('. "$1"\n. "$2"\necho "$RENDERER_SEED"', OMNI_HELPER, HELPER,
                 capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})  # fmt: skip
    (seed,) = r.stdout.splitlines()
    assert f"seed=int(self.request.random_seed) or {seed}" in server
    prompt = (ROOT / "scripts/alpasim_prompts/sim-auto.txt").read_text().strip()
    session = types.SimpleNamespace(text_prompt=types.SimpleNamespace(positive=prompt, negative=""), random_seed=123456)
    omni_proxy.check_session(session, types.SimpleNamespace(text=lambda t: "pass"))
    assert session.random_seed == 0  # the adapter then takes `or 1`, for every rollout


# --- D6, D14: the renderer command and service from the pins, and the dry-run check ------------------------------------
def _args(tmp: Path, env: dict[str, str] | None = None, pre: str = "") -> list[str]:
    """RENDERER_ARGS after `pre` (what renderer_gpu_check sets: RENDERER_AUX_GPU, RENDERER_ATTENTION)."""
    r = _sh(
        tmp,
        f"{pre}\nSIM_AUTO_IMAGE=pai-sim-auto-renderer:t\nRENDERER_HOME=/home/ubuntu/pai-sim-auto\n"
        'renderer_wizard_args || exit 1\nprintf "%s\\n" "${RENDERER_ARGS[@]}"',
        env or {},
    )
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout.splitlines()


def _hydra_list(value: str) -> list[str]:
    assert value.startswith("[") and value.endswith("]"), value
    return re.findall(r"'([^']*)'", value)


def _service(args: list[str], key: str) -> str:
    return next(a.split("=", 1)[1] for a in args if a.startswith(f"services.renderer.{key}="))


def test_the_renderer_service_comes_from_the_pins(tmp_path):
    """The generator is AlpaSim's launcher on the container's loopback, behind the proxy on the compose bridge. The
    service reads its caches read-only, offline and without the token."""
    args = _args(tmp_path)
    assert args[0] == "renderer=cosmos3_sim_auto"
    words = _hydra_list(_service(args, "command"))
    assert words[:3] == ["/opt/cosmos/bin/python", "-I", "/opt/pai-renderer/sim_auto_proxy.py"]
    log_dir, rest = sim_proxy.take_log_dir([w.replace("{port}", "6000") for w in words[3:]])
    assert log_dir == Path("/workspace/cosmos3")
    parsed = omni_proxy.parse(rest)
    assert (parsed.host, parsed.port, parsed.upstream_port) == (UNSPECIFIED, 6000, 50051)
    assert parsed.guard_python == "/opt/cosmos-framework/.venv/bin/python"
    assert parsed.server == [
        "/opt/cosmos/bin/python", "-m", "cosmos3_sim_auto.launch", "--ports", "50051",
        "--checkpoint", f"/pai/hf/hub/models--nvidia--Cosmos3-Nano-Sim-Auto/snapshots/{PINS['PIN_SIM_AUTO_HF_REV']}",
        "--output-dir", "/workspace/cosmos3", "--cadence", "native", "--resolution", "480p",
    ]  # fmt: skip
    env = omni_proxy.guard_env(parsed.guard_env)
    assert not {k for k in env if "TOKEN" in k} and env["HF_HUB_OFFLINE"] == "1" and env["HF_HOME"] == "/pai/guard-hf"
    assert env["IMAGINAIRE_HF_CLI_ENVIRONMENT"] == "/home/flashdreams/hf-cli-env-guard"
    wenv = _hydra_list(_service(args, "environments"))
    assert "HF_HUB_OFFLINE=1" in wenv and not [e for e in wenv if "TOKEN" in e.split("=")[0]]
    assert all(v.endswith(":ro") for v in _hydra_list(_service(args, "volumes")))
    assert "runtime.endpoints.renderer.n_concurrent_rollouts=1" in args
    assert _service(args, "image") == "pai-sim-auto-renderer:t" and "defines.cosmos3_sim_auto_image=pai-sim-auto-renderer:t" in args  # fmt: skip
    assert not [a for a in args if a.startswith("+chunking") or re.search("subsample|force_gt|text_prompt", a)]
    # A prompt in WIZ_EXTRA (the proxy checks it) replaces the runner's default
    runner = RUNNER.read_text()
    assert runner.index('WIZ_ARGS+=("${RENDERER_PROMPT_ARGS[@]}")') < runner.index('WIZ_ARGS+=("${WX[@]}")')


def test_the_runner_gives_alpamayo_2_edge_its_frame_subsample_and_warm_up(tmp_path):
    """A warm-up of whole 12-frame chunks that holds the first plan and the driver's own warm-up (D41)."""
    import yaml

    args = _args(tmp_path, {"DRIVER": "alpamayo2_edge_1cam"})
    tail = dict(a.split("=", 1) for a in args[-2:])
    assert set(tail) == {"driver.inference.subsample_factor", "runtime.simulation_config.force_gt_duration_us"}, args
    sub, gt = (
        int(tail["driver.inference.subsample_factor"]),
        int(tail["runtime.simulation_config.force_gt_duration_us"]),
    )
    assert sub == check.SUBSAMPLE["alpamayo2_edge_1cam"]
    first, chunk = (check.CHUNKS[k] * check.FRAME_US for k in ("first_chunk_frames", "chunk_frames"))
    assert (gt - first) % chunk == 0 and chunk == check.CONTROL_STEP_US  # the form of AlpaSim's timing check
    base = ROOT / "scripts/alpasim_a2e_driver/plugin/pai_alpamayo2_edge/configs/driver"
    driver = yaml.safe_load((base / "alpamayo2_edge_1cam.yaml").read_text())
    own_gt = yaml.safe_load((base / "alpamayo2_edge_1cam_configs.yaml").read_text())["runtime"]["simulation_config"]
    ctx = driver["inference"]["context_length"]
    frames = 1 + 12 * ((gt - first) // chunk)
    assert frames >= (ctx - 1) * sub + 1 > frames - 12  # the least whole chunks that hold the first plan
    assert gt >= own_gt["force_gt_duration_us"]
    driver["inference"]["subsample_factor"] = sub
    cfg = _wizard_config(gt)
    cfg["runtime"]["simulation_config"]["cameras"] = [{"logical_id": check.CAMERA}]
    assert check.config_errors(cfg, driver, "img", "alpamayo2_edge_1cam") == []
    for env in ({}, {"DRIVER": "vavam"}, {"DRIVER": "alpamayo1_5_1cam"}):
        assert not [a for a in _args(tmp_path, env) if "force_gt" in a or "subsample" in a], env


def _compose(runner_command: str, **renderer) -> dict:
    """docker-compose.yaml as AlpaSim's compose writer makes it (the wizard's port for {port})."""
    gpu = lambda n: {"resources": {"reservations": {"devices": [{"driver": "nvidia", "device_ids": [n]}]}}}  # noqa: E731
    svc = {
        "networks": ["microservices_network"],
        "image": "pai-sim-auto-renderer:t",
        "volumes": ["/home/ubuntu/pai-sim-auto/hf:/pai/hf:ro"],
        "environment": ["HF_HOME=/pai/hf", "HF_HUB_OFFLINE=1"],
        "entrypoint": "bash",
        "command": ["-c", "umask 0000\n" + runner_command.replace("{port}", "6001")],
        "deploy": gpu("0"),
        **renderer,
    }
    driver = {"command": ["-c", "umask 0000\nuv run -m alpasim_driver.main"], "deploy": gpu("1")}
    return {
        "networks": {"microservices_network": {"driver": "bridge"}},
        "services": {"renderer-0": {k: v for k, v in svc.items() if v is not None}, "driver-0": driver},
    }


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"environment": ["HF_HOME=/pai/hf", "HF_HUB_OFFLINE=1", "HF_TOKEN"]},
        {"ports": ["6001:6001"]},
        {"network_mode": "host", "networks": None},
        {"volumes": ["/home/ubuntu/pai-sim-auto/hf:/pai/hf"]},
        {"deploy": None},
        {"command": ["-c", "umask 0000\n/opt/cosmos/bin/python -m cosmos3_sim_auto.launch --ports 6001"]},
    ],
)
def test_the_dry_run_check_takes_only_the_renderer_that_the_runner_set(tmp_path, change):
    """The compose service runs exactly the runner's command on GPU 0 of the compose bridge, with read-only caches, no
    published port, no host network and no token (D14)."""
    words = _hydra_list(_service(_args(tmp_path), "command"))
    command = " ".join(words)
    err = check.oc.compose_errors(_compose(command, **change), "pai-sim-auto-renderer:t", command, 1)
    assert (err == []) == (change == {}), err


# The 12-frame chunking's force-GT time (AlpaSim chunking/cosmos3_sim_auto.yaml)
CHUNKING_FORCE_GT_US = 2_033_313


def _wizard_config(force_gt_us: int = CHUNKING_FORCE_GT_US, **wizard) -> dict:
    """The dry run's wizard-config.yaml. wizard: more keys of its wizard block."""
    return {
        "runtime": {
            "renderer": {"kind": "video_model", "video_model_config": {**check.CHUNKS, "text_prompt_positive": "road"}},
            "simulation_config": {
                "control_timestep_us": check.CONTROL_STEP_US,
                "force_gt_duration_us": force_gt_us,
                "planner_delay_us": 0,
            },
            "endpoints": {"renderer": {"n_concurrent_rollouts": 1, "skip": False}},
        },
        "wizard": {"debug_flags": {"use_localhost": False}, "run_mode": "ONESHOT", **wizard},
        "services": {"renderer": {"image": "img"}},
    }


@pytest.mark.parametrize(
    "preset,subsample,context,force_gt,ok",
    [
        ("alpamayo1_5_1cam", 3, 4, CHUNKING_FORCE_GT_US, True),
        ("vavam_video_model", 1, 1, CHUNKING_FORCE_GT_US, True),
        ("alpamayo1_5_1cam", 1, 4, CHUNKING_FORCE_GT_US, False),
        (
            "vavam",
            1,
            1,
            CHUNKING_FORCE_GT_US,
            False,
        ),  # driver=vavam asks for a pinhole view that the model does not make
        # Alpamayo 2 Edge: 24 frames at 10 Hz need (24-1)*3+1 = 70 of the 30 Hz frames: 73 after 1 + 6 chunks of 12
        ("alpamayo2_edge_1cam", 3, 24, 2_433_309, True),
        ("alpamayo2_edge_1cam", 1, 24, 2_433_309, False),
        ("alpamayo2_edge_1cam", 3, 24, CHUNKING_FORCE_GT_US, False),  # 61 frames: the first plan is empty
        ("alpamayo2_edge_1cam", 3, 24, 2_433_309 - 399_996, False),  # 61 frames
    ],
)
def test_the_dry_run_check_takes_the_frame_subsample_of_the_driver_preset(preset, subsample, context, force_gt, ok):
    """The warm-up must hold the driver's first plan: (context_length - 1) x subsample + 1 frames (AlpaSim
    frame_cache)."""
    driver = {"inference": {"use_cameras": [check.CAMERA], "subsample_factor": subsample, "context_length": context}}
    cfg = _wizard_config(force_gt)
    err = check.config_errors(cfg, driver, "img", preset)
    assert (err == []) == ok, err
    if not ok and preset == "alpamayo2_edge_1cam" and subsample == 3:
        assert any("the warm-up (force_gt_duration_us" in e for e in err), err


@pytest.mark.parametrize(
    "edit,what",
    [
        (lambda c: c["runtime"]["renderer"]["video_model_config"].update(chunk_frames=8), "chunk_frames"),
        (lambda c: c["runtime"]["renderer"]["video_model_config"].update(first_chunk_frames=5), "first_chunk_frames"),
        (lambda c: c["runtime"]["renderer"]["video_model_config"].update(text_prompt_positive=" "), "text_prompt"),
        (lambda c: c["runtime"]["simulation_config"].update(control_timestep_us=266_664), "control_timestep_us"),
        (lambda c: c["runtime"]["simulation_config"].update(planner_delay_us=100_000), "planner_delay_us"),
        (lambda c: c["runtime"]["endpoints"]["renderer"].update(n_concurrent_rollouts=4), "n_concurrent_rollouts"),
        (lambda c: c["runtime"]["renderer"].update(kind="sensorsim"), "kind"),
        (lambda c: c["wizard"]["debug_flags"].update(use_localhost=True), "use_localhost"),
        (lambda c: c["wizard"].update(external_services={"renderer": ["10.0.1.5:50051"]}), "external_services"),
        (lambda c: c["services"]["renderer"].update(image="other"), "services.renderer.image"),
    ],
)
def test_the_dry_run_check_stops_a_config_that_is_not_the_one_the_runner_set(edit, what):
    cfg = _wizard_config()
    driver = {"inference": {"use_cameras": [check.CAMERA], "subsample_factor": 3, "context_length": 4}}
    assert check.config_errors(cfg, driver, "img", "alpamayo1_5_1cam") == []
    edit(cfg)
    err = check.config_errors(cfg, driver, "img", "alpamayo1_5_1cam")
    assert err and any(what in e for e in err), err


def test_the_dry_run_check_keeps_every_session_on_the_guardrail_proxy():
    """The runtime's one renderer address is the run's renderer service, else a session could reach a renderer
    without the proxy."""
    ok = {"renderer": {"endpoints": [{"managed": True, "address": "renderer-0:6001"}]}}
    assert check.oc.network_errors(ok) == []
    assert check.oc.network_errors({"renderer": {"endpoints": [{"managed": True}, {"address": "10.0.1.5:50051"}]}})
    assert check.main(["unknown"]) == 2


def test_each_scene_runs_its_suites_artifact(tmp_path, capsys):
    """Each scene's row of the first suite that has it goes into the suite file. A scene in no suite stops the run
    with the renderer's name."""
    suites = tmp_path / "scene_suites"
    suites.mkdir()
    (suites / "public_2601_video_model.csv").write_text("clip_id,uuid,event_t0_us\nclipgt-a,u1,AUTO\n")
    (suites / "public_2604.csv").write_text("clip_id,uuid,event_t0_us\nclipgt-a,u2,AUTO\nclipgt-b,u3,AUTO\n")
    out = tmp_path / "suite.csv"
    assert check.main(["scenes", str(suites), str(out), "clipgt-a,clipgt-b"]) == 0
    assert out.read_text() == "clip_id,uuid,event_t0_us\nclipgt-a,u1,AUTO\nclipgt-b,u3,AUTO\n"
    assert check.main(["scenes", str(suites), str(tmp_path / "o2.csv"), "clipgt-a", "u2"]) == 0
    assert check.main(["scenes", str(suites), str(tmp_path / "o3.csv"), "clipgt-z"]) == 1
    err = capsys.readouterr().err
    assert "clipgt-z is in none of the suites" in err and "omnidreams" not in err


# --- D3, D20: the proxy in front of an adapter on the loopback ---------------------------------------------------------
def test_the_proxy_wrapper_runs_the_guard_proxy_with_alpasims_stubs_and_copies_the_adapters_logs(
    tmp_path, monkeypatch, capsys
):
    """stderr is the renderer's log in the wizard's txt-logs. The real guard_proxy.py reads STUBS at the call."""
    (tmp_path / "guard_proxy.py").write_text(
        "import sys\nSTUBS = 'omnidreams.impl.grpc.protos'\n"
        "def main(argv):\n    print('main', STUBS, argv, file=sys.stderr)\n    return 7\n"
    )
    logs = tmp_path / "cosmos3" / "50051"
    logs.mkdir(parents=True)
    (logs / "cosmos.log").write_text("model loaded\nSim-Auto ready on port 50051\n")
    (logs / "ludus.log").write_text("ludus up\n")
    monkeypatch.setattr(sim_proxy, "HERE", tmp_path)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)  # main() drops it from this process
    assert (
        sim_proxy.main(["--host", UNSPECIFIED, "--log-dir", str(tmp_path / "cosmos3"), "--port", "6000", "--", "x"])
        == 7
    )
    err = capsys.readouterr().err
    assert "main alpasim_grpc.v0 ['--host', '0.0.0.0', '--port', '6000', '--', 'x']" in err
    assert "[50051/cosmos] Sim-Auto ready on port 50051" in err and "[50051/ludus] ludus up" in err
    assert sim_proxy.main(["--port", "1"]) == 7 and "--log-dir" not in capsys.readouterr().err
    with pytest.raises(SystemExit, match="needs a folder"):
        sim_proxy.take_log_dir(["--log-dir"])
    real = (OMNI / "guard_proxy.py").read_text()
    assert 'importlib.import_module(f"{STUBS}.common_pb2")' in real and 'importlib.import_module(f"{STUBS}.video_model_pb2_grpc")' in real  # fmt: skip
    assert sim_proxy.STUBS == "alpasim_grpc.v0" and sim_proxy.WIRE == "/opt/wire"


def test_the_model_server_starts_without_the_toolkits_library_path_and_the_log_names_its_cublaslt(
    tmp_path, monkeypatch, capfd
):
    """The base image puts the toolkit's cuBLAS on LD_LIBRARY_PATH, but the generator's torch takes its venv's cuBLAS
    wheel. A failed probe does not stop the server."""
    (tmp_path / "guard_proxy.py").write_text(
        "import subprocess\nSTUBS = ''\n"
        "def main(argv):\n    return subprocess.run(argv[argv.index('--') + 1 :]).returncode\n"
    )
    python = tmp_path / "python"
    monkeypatch.setattr(sim_proxy, "HERE", tmp_path)
    for probe, line in (
        ('echo "libcublasLt wheel ${LD_LIBRARY_PATH:-alone}"; exit 0', "libcublasLt wheel alone"),
        ('echo "RuntimeError: no CUDA GPUs" >&2; exit 1', "libcublasLt unknown: RuntimeError: no CUDA GPUs"),
    ):
        python.write_text(
            f'#!/bin/sh\n[ "$1" != -I ] || {{ {probe}; }}\necho "server ${{LD_LIBRARY_PATH:-alone}}" >&2\nexit 5\n'
        )
        python.chmod(0o755)
        monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64")
        assert sim_proxy.main(["--port", "6000", "--", str(python), "-m", "cosmos3_sim_auto.launch"]) == 5
        err = capfd.readouterr().err.splitlines()
        assert err.count(f"sim_auto_proxy: {line}") == 1 and "server alone" in err, err
    # the real guard_proxy.py starts the server with this process's environment
    assert "server = subprocess.Popen(args.server)" in (OMNI / "guard_proxy.py").read_text()


def test_the_runner_fails_the_run_on_a_guardrail_stop_and_on_an_end_of_the_generator(tmp_path):
    """STOP is a guardrail stop, END an end of the guard worker or the generator."""
    (tmp_path / "txt-logs").mkdir()
    for line, cause in (
        ("guard_proxy: STOP: text guardrail verdict: fail", "the Cosmos guardrails stopped"),
        (
            "guard_proxy: END: the FlashDreams server ended (exit 1)",
            "the Cosmos 3 (Nano Sim-Auto) generator of the renderer ended",
        ),
        ("", None),
    ):
        (tmp_path / "txt-logs" / "renderer-0.log").write_text(line + "\n")
        r = _sh(tmp_path, 'renderer_stopped "$3/wizard-output.log" "$3" && echo failed', {}, tmp_path)
        if cause:
            assert "failed" in r.stdout and cause in r.stdout, r.stdout + r.stderr
        else:
            assert "failed" not in r.stdout and "FAIL" not in r.stdout, r.stdout + r.stderr


# --- D5: the image from the pinned base, on the instance only ---------------------------------------------------------
def test_the_renderer_image_is_built_from_the_pinned_base_and_never_leaves_the_instance():
    """The image has a non-root user and no unpinned download of a tool. The build stops unless the loopback is the
    server's one bind."""
    text = (DIR / "Dockerfile").read_text()
    dockerfile = code_only(text)
    assert re.findall(r"^FROM .*$", dockerfile, re.M) == ["FROM ${CUDA_BASE}"]
    assert dockerfile.rstrip().splitlines()[-2:] == ["USER flashdreams", "WORKDIR /workspace"]
    assert not re.search(r"(?i)^#\s*syntax=", text, re.M)
    assert not re.search(r":latest\b|\b(curl|wget)\b|git (fetch|clone)|--network", dockerfile)
    assert re.fullmatch(
        r"nvcr\.io/nvidia/cuda:13\.2\.1-cudnn-devel-ubuntu24\.04@sha256:[0-9a-f]{64}", PINS["PIN_OMNIDREAMS_CUDA_BASE"]
    )
    assert (
        'add_insecure_port(f"127.0.0.1:{args.port}")' in dockerfile and r"\[::\]\|0\.0\.0\.0" in dockerfile
    )  # the checks
    assert dockerfile.index("sed -i") < dockerfile.index("-m cosmos3_sim_auto.server --help")
    helper = code_only(HELPER.read_text())
    assert '--build-arg "CUDA_BASE=$PIN_OMNIDREAMS_CUDA_BASE"' in helper
    assert '--build-arg "WIRE_PIP=$PIN_SIM_AUTO_WIRE_PIP"' in helper
    assert not re.search(r"--network[ =]host|docker (push|tag)\b|\bbuildx\b", helper)
    # the helper stages what the Dockerfile copies
    for src in re.findall(r"^COPY (?:--[a-z]+=\S+ )?(\S+)", dockerfile, re.M):
        assert re.match(r"^(uv|flashdreams/|cosmos-framework/|guard-framework/|pai/|src/)", src), src
    for part in ('"$ctx/pai/"', '"$ctx/uv"', '"$ctx/src/cosmos3_sim_auto/"', '"$ctx/src/grpc/alpasim_grpc/v0/"'):
        assert part in helper, part
    for d in ("flashdreams", "cosmos-framework", "guard-framework"):
        assert f'"$ctx/{d}"' in helper, d


def test_the_image_follows_the_adapter_dockerfile_of_the_pinned_alpasim():
    """A pin step that changes the base tag or a CUDA group shows here."""
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")
    up = subprocess.run(
        ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{fetch.ADAPTER}/Dockerfile"], capture_output=True, text=True
    ).stdout
    ours = code_only((DIR / "Dockerfile").read_text())
    base = re.search(r"^ARG CUDA_IMAGE=nvidia/cuda:(\S+)", up, re.M).group(1)
    assert PINS["PIN_OMNIDREAMS_CUDA_BASE"].startswith(f"nvcr.io/nvidia/cuda:{base}@sha256:")
    for arg in ("COSMOS_CUDA_GROUP=cu130", "FLASHDREAMS_CUDA_GROUP=cuda13"):
        assert f"ARG {arg}" in up and f"ARG {arg}" in ours, arg
    for frag in (
        "--package flashdreams-omnidreams --package flashdreams",
        "--no-default-groups",
        "--python 3.13",
        "-m grpc_tools.protoc -I/tmp/wire",
        "common.proto",
        "sensorsim.proto",
        "video_model.proto",
        "-m cosmos3_sim_auto.server --help",
        "-m cosmos3_sim_auto.ludus_server --help",
        "cosmos-framework-block-preview.patch",
        "utils/hf_cli",
    ):
        assert re.sub(r"\s+", " ", frag) in re.sub(r"\s+", " ", up.replace("\\\n", " ")), ("upstream", frag)
        assert re.sub(r"\s+", " ", frag) in re.sub(r"\s+", " ", ours.replace("\\\n", " ")), ("ours", frag)
    # the wire step's pinned set has upstream's versions (pins/pip/sim-auto-wire)
    wire = re.search(
        r"install --python /opt/cosmos/bin/python\s+(grpcio==\S+ grpcio-tools==\S+ protobuf==\S+)",
        up.replace("\\\n", " "),
    )
    assert wire and sorted(wire.group(1).split()) == sorted(PINS["PIN_SIM_AUTO_WIRE_PIP"].split())
    assert "$WIRE_PIP" in ours and not re.search(r"==\d", ours)
    # the three CUDA environments, the guardrail worker's as in the OmniDreams image
    assert all(d in ours for d in ("/opt/ludus", "UV_PROJECT_ENVIRONMENT=/opt/cosmos ", "/opt/cosmos-framework/"))
    assert "--group cu130-train --extra train --extra guardrail" in ours


# --- the pinned AlpaSim: the preset, the chunking, the launcher and the drivers ----------------------------------------
def test_the_pinned_alpasim_has_the_preset_chunks_launcher_and_drivers_that_the_renderer_uses(tmp_path):
    """At ALPASIM_REF, renderer=cosmos3_sim_auto is the video_model renderer of check.py's 12-frame chunking."""
    yaml = pytest.importorskip("yaml")
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")

    def show(path: str) -> str:
        return subprocess.run(
            ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{path}"], capture_output=True, text=True, check=True
        ).stdout

    cfgs = "src/wizard/configs"
    preset = yaml.safe_load(show(f"{cfgs}/renderer/cosmos3_sim_auto.yaml"))
    common = yaml.safe_load(show(f"{cfgs}/renderer/cosmos3_sim_auto_common.yaml"))
    assert preset["defaults"][0] == {"/chunking": "cosmos3_sim_auto"}
    assert common["runtime"]["renderer"]["kind"] == "video_model"
    assert common["runtime"]["endpoints"]["renderer"] == {"n_concurrent_rollouts": 1, "skip": False}
    assert common["runtime"]["simulation_config"] == {"planner_delay_us": 0, "assert_zero_decision_delay": True}
    chunk = yaml.safe_load(show(f"{cfgs}/chunking/cosmos3_sim_auto.yaml"))
    vm = chunk["runtime"]["renderer"]["video_model_config"]
    assert vm == check.CHUNKS and chunk["defines"]["cosmos3_sim_auto_cadence"] == "native"
    sim = chunk["runtime"]["simulation_config"]
    assert (sim["control_timestep_us"], sim["force_gt_duration_us"]) == (check.CONTROL_STEP_US, CHUNKING_FORCE_GT_US)
    assert check.CONTROL_STEP_US == check.CHUNKS["chunk_frames"] * check.FRAME_US
    assert (CHUNKING_FORCE_GT_US - check.FRAME_US) % check.CONTROL_STEP_US == 0
    # the runner overrides the preset's service but keeps the defines it reads
    svc = preset["services"]["renderer"]
    assert preset["defines"]["cosmos3_sim_auto_checkpoint"] == "???" and preset["defines"]["cosmos3_sim_auto_resolution"] == "480p"  # fmt: skip
    assert "${defines.cosmos3_sim_auto_checkpoint}:/mnt/checkpoint:ro" in svc["volumes"][0]
    assert (
        svc["command"][0] == "/opt/cosmos/bin/python -m cosmos3_sim_auto.launch" and "--ports {port}" in svc["command"]
    )
    launch = show(f"{fetch.ADAPTER}/launch.py")
    for opt in ("--ports", "--checkpoint", "--output-dir", "--resolution", "--cadence"):
        assert f'"{opt}"' in launch and opt in " ".join(svc["command"]), opt
    assert 'choices=("480p", "720p")' in launch and 'choices=("native", "requery")' in launch
    helper_defaults = run_bash('. "$1"\n. "$2"\necho "$RENDERER_CADENCE $RENDERER_RESOLUTION"', OMNI_HELPER, HELPER,
                               capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}).stdout  # fmt: skip
    assert helper_defaults.split() == ["native", "480p"]
    # a bare launch's scene is in the video-model suite
    suite_dir = tmp_path / "scene_suites"
    suite_dir.mkdir()
    for suite in check.SUITES:
        (suite_dir / f"{suite}.csv").write_text(show(f"data/scenes/scene_suites/{suite}.csv"))
    rows, err = check.oc.scene_rows(suite_dir, S.OMNIDREAMS_SCENE)
    assert err == [] and rows[0][0] == S.OMNIDREAMS_SCENE
    # the drivers: 30 Hz frames, Alpamayo at 10 Hz (AlpaSim VIDEO_MODEL.md)
    one_cam = yaml.safe_load(show(f"{cfgs}/driver/alpamayo1_5_1cam.yaml"))["inference"]
    one_cam["context_length"] = yaml.safe_load(show(f"{cfgs}/driver/alpamayo1_5.yaml"))["inference"]["context_length"]
    vavam = yaml.safe_load(show(f"{cfgs}/driver/vavam.yaml"))["inference"]
    assert (one_cam["subsample_factor"], vavam["subsample_factor"]) == (3, 1)
    assert one_cam["use_cameras"] == vavam["use_cameras"] == [check.CAMERA]
    assert "vavam@driver" in yaml.safe_load(show(f"{cfgs}/driver/vavam_video_model.yaml"))["defaults"]
    # the context of the built-in drivers is held by the chunking's own warm-up
    for ctx, sub in ((one_cam["context_length"], 3), (vavam["context_length"], 1)):
        assert check.oc.warmup_errors(_wizard_config(), {"context_length": ctx, "subsample_factor": sub}) == []
    # camera_front_wide_120fov is view 0 (cosmos-framework CAMERA_VIEW_MAPPING)
    assert check.CAMERA == "camera_front_wide_120fov"
    # validate_timing_alignment takes the control step and the warm-up
    timing = show("src/runtime/alpasim_runtime/services/video_model_service.py")
    assert "must equal chunk_frames * " in timing and "first_chunk_frames * frame_interval_us + N * " in timing


# --- D9: the time budget -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("driver", ["vavam", "alpamayo2_edge_1cam"])
def test_the_runner_extends_its_guard_by_what_the_launch_waits_for(driver):
    """As stages.py guard_minutes, which the launcher's wait and the Step Functions wait add."""
    block = re.search(r"^GUARD_ADD_MIN=0\n.*?^fi\n", RUNNER.read_text(), re.S | re.M)
    assert block
    r = run_bash(
        f'sudo() {{ echo "$*"; }}\nGUARD_MIN=170 GUARD_END=1000 RENDERER=sim-auto DRIVER={driver}\n'
        + block.group(0)
        + 'echo "end=$GUARD_END"',
        capture_output=True,
        text=True,
    )
    ud, wait = S.guard_minutes("alpasim", {"RENDERER": "sim-auto", "DRIVER": driver})
    extra = wait - ud - S.WAIT_MARGIN_MIN
    assert extra == S.SIM_AUTO_GUARD_EXTRA_MIN + (S.A2E_GUARD_EXTRA_MIN if driver in S.A2E_DRIVERS else 0)
    assert r.stdout.splitlines() == ["shutdown -c", f"shutdown -h +{170 + extra}", f"end={1000 + extra * 60}"], r.stdout


# 180: a first run on a cold cache, at typical download and build times
@pytest.mark.parametrize(
    "left_min,prepare_ok,wizard_ok", [(40, False, False), (100, False, True), (180, True, True), (250, True, True)]
)
def test_the_renderer_stops_before_its_downloads_when_the_guard_leaves_too_little_time(
    tmp_path, left_min, prepare_ok, wizard_ok
):
    """The wizard gets at most the time that is left, never less than the start-up wait plus one scene's rollouts
    (D9)."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name in ("sudo", "git"):  # nothing may start when the time is short
        (bin_ / name).write_text(f"#!/bin/bash\necho {name} >> {tmp_path}/started; exit 1\n")
        (bin_ / name).chmod(0o755)
    body = (
        "GUARD_END=$(( $(date +%s) + 600 + $3 * 60 )); WIZARD_TIMEOUT=90m\n"
        'echo "least=$RENDERER_ROLLOUT_MIN start=$RENDERER_STARTUP_TIMEOUT_S"\n'
        'renderer_wizard_timeout && echo "wizard=$WIZARD_TIMEOUT"\necho ---\nrenderer_prepare'
    )
    r = _sh(tmp_path, body, {"PATH": f"{bin_}:/usr/bin:/bin", "RENDERER_HOME": str(tmp_path / "home")}, left_min)
    wizard, prepare = r.stdout.split("---\n")
    least, start = map(int, re.findall(r"^least=(\d+) start=(\d+)$", wizard, re.M)[0])
    assert least * 60 > start
    got = re.search(r"^wizard=(\d+)m$", wizard, re.M)
    assert bool(got) == wizard_ok, wizard
    if got:
        assert int(got.group(1)) in {min(90, left_min - 5), min(90, left_min - 6)}
    assert ("the billing guard leaves" in prepare) == (not prepare_ok), prepare
    started = (tmp_path / "started").read_text().split() if (tmp_path / "started").exists() else []
    assert started == ([] if not prepare_ok else ["sudo"])


# --- the GPUs and the attention (D36, D37) ---------------------------------------------------------------------------
H100 = "\n".join(["81559"] * 8)  # p5.48xlarge, as nvidia-smi reports it (MiB)
G7E = "97887"  # the one RTX PRO 6000 of g7e.4xlarge


def _nvidia_smi(tmp: Path, driver: str = "580.95.05") -> Path:
    """A stand-in nvidia-smi: $MIB per GPU, $CAP each GPU's compute capability. Each query goes to <tmp>/queries."""
    bin_ = tmp / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text(
        f"#!/bin/bash\necho \"$*\" >> '{tmp}/queries'\n"
        f'case "$*" in *memory.total*) printf "%s\\n" $MIB ;; *driver_version*) echo {driver} ;;\n'
        '  *compute_cap*) [ -z "$CAP" ] || printf "%s\\n%s\\n" "$CAP" "$CAP" ;;\nesac\n'
    )
    (bin_ / "nvidia-smi").chmod(0o755)
    return bin_


@pytest.mark.parametrize(
    "mib,driver,gpus",
    [
        (H100, "vavam", "gpu=1 aux=2"),  # the renderer alone on GPU 0, the driver GPU 1, physics and traffic GPU 2
        (H100, "alpamayo1_5_1cam", "gpu=1 aux=2"),
        ("97887\n97887", "alpamayo1_5_1cam", "gpu=1 aux=1"),  # g7e.12xlarge: physics and traffic beside the driver
        (G7E, "vavam", "gpu=0 aux=0"),  # one 96 GB GPU, shared as with OmniDreams
        (G7E, "alpamayo2_edge_1cam", "gpu=0 aux=0"),
        (G7E, "alpamayo1_5_1cam", None),  # Alpamayo (1.5) never shares it
        ("81559", "vavam", None),  # p5.4xlarge: one GPU under 90 GB
        ("49140\n49140", "vavam", None),  # 48 GB GPUs
        ("", "vavam", None),
    ],
)
def test_the_renderer_and_the_driver_take_one_or_two_gpus_as_with_omnidreams(tmp_path, mib, driver, gpus):
    """On 2 or more GPUs of 80 GB or more, the renderer has GPU 0 alone. One GPU of 90 GB or more is shared with VaVAM
    or Alpamayo 2 Edge, never with Alpamayo (1.5). Anything else stops the check before the downloads (D36)."""
    cap = "9.0" if mib == H100 else "12.0"
    env = {"PATH": f"{_nvidia_smi(tmp_path)}:/usr/bin:/bin", "MIB": mib.replace("\n", " "), "CAP": cap}
    r = _sh(tmp_path, 'renderer_gpu_check && echo "gpu=$DRIVER_GPU aux=$RENDERER_AUX_GPU"', {**env, "DRIVER": driver})
    fails = [line for line in r.stdout.splitlines() if "FAIL" in line]
    assert (r.returncode == 0) == bool(gpus) and len(fails) == (0 if gpus else 1), r.stdout + r.stderr
    if gpus:
        assert gpus in r.stdout and ("the renderer alone" in r.stdout) == (gpus != "gpu=0 aux=0"), r.stdout


@pytest.mark.parametrize(
    "attention,cap,ran",
    [
        ("", "12.0", "flex"),  # auto (the default) on the RTX PRO 6000 of g7e: the FlexAttention copy
        ("auto", "9.0", "flash4"),  # auto on an H100: the released config
        ("auto", "10.3", "flash4"),
        ("flash4", "10.0", "flash4"),
        ("flex", "9.0", "flex"),  # flex on every GPU that the runner takes
        ("flex", "12.0", "flex"),
        ("flash4", "12.0", None),  # FlashAttention-4 on sm120
        ("auto", "8.9", None),  # an L40S
        ("", "", None),
    ],
)
def test_the_runner_takes_the_attention_of_gpu_0_and_records_it(tmp_path, attention, cap, ran):
    """flash4 on 12.0, or another GPU, stops the check before the memory query, with one line that says what to give
    instead (D37)."""
    mib = G7E if cap == "12.0" else H100
    env = {"PATH": f"{_nvidia_smi(tmp_path)}:/usr/bin:/bin", "MIB": mib.replace("\n", " "), "CAP": cap}
    body = 'renderer_gpu_check && echo "attention=$RENDERER_ATTENTION"'
    r = _sh(tmp_path, body, {**env, "DRIVER": "vavam", "ATTENTION": attention})
    fails = [line for line in r.stdout.splitlines() if "FAIL" in line]
    records = (tmp_path / "records.log").read_text()
    if ran:
        assert r.returncode == 0 and not fails and f"attention={ran}" in r.stdout, r.stdout + r.stderr
        assert f"param attention {ran}\n" in records and f"attention {ran} (ATTENTION={attention or 'auto'}" in r.stdout
        return
    assert r.returncode == 1 and len(fails) == 1 and S.SIM_AUTO_FLASH4_TYPES[0] in fails[0], r.stdout + r.stderr
    assert ("give ATTENTION=auto or flex" in fails[0]) == (cap == "12.0"), fails
    assert "param attention" not in records and "memory.total" not in (tmp_path / "queries").read_text()


def _snapshot(home: Path, **model_config) -> Path:
    """A made-up checkpoint snapshot: config.json with the released values of the keys that the copy changes."""
    snap = home / "hf/hub/models--nvidia--Cosmos3-Nano-Sim-Auto/snapshots" / PINS["PIN_SIM_AUTO_HF_REV"]
    (snap / "transformer").mkdir(parents=True)
    (snap / "transformer/diffusion_pytorch_model-00001-of-00006.safetensors").write_bytes(b"weights")
    released = {
        "model": {
            "config": {
                "teacher_forcing_kv_implementation": "multiview_maskless_kv",
                "teacher_forcing_replay_policy": {"multiview_attention_scope": "decomposed"},
                "multiview_attention": {"backend": "maskless", "mask": {"attention_scope": "decomposed"}},
                "rolling_kv_cache_chunks": 2,
                **model_config,
            }
        },
        "model_type": "cosmos3",
    }
    (snap / "config.json").write_text(json.dumps(released))
    return snap


@pytest.mark.parametrize("cap", ["12.0", "9.0"])
def test_the_generator_reads_the_flexattention_copy_on_12_0_and_the_released_config_on_9_0(tmp_path, cap):
    """The copy's relative links resolve in the container's mount of the HF home too. run.json gets the config.json's
    sha256 and the changed keys (D37)."""
    home = tmp_path / "home"
    snap = _snapshot(home)
    released = json.loads((snap / "config.json").read_text())
    bin_ = _nvidia_smi(tmp_path)
    (bin_ / "python3").symlink_to(sys.executable)
    env = {
        **{"PATH": f"{bin_}:/usr/bin:/bin:/usr/sbin:/sbin", "MIB": (G7E if cap == "12.0" else H100).replace("\n", " ")},
        **{"CAP": cap, "DRIVER": "vavam", "RENDERER_HOME": str(home), "RENDERER_CODE": str(DIR)},
    }
    body = (
        'renderer_gpu_check && renderer_attention_config || exit 1\necho "host=$(renderer_checkpoint "$RENDERER_HOME/hf")"\n'
        'echo "container=$(renderer_checkpoint /pai/hf)"'
    )
    r = _sh(tmp_path, body, env)
    assert r.returncode == 0, r.stdout + r.stderr
    out = dict(line.split("=", 1) for line in r.stdout.splitlines() if line.startswith(("host=", "container=")))
    records = (tmp_path / "records.log").read_text().splitlines()
    copy = home / "hf/pai-attention/Cosmos3-Nano-Sim-Auto-flex"
    if cap == "9.0":
        assert out == {"host": str(snap), "container": f"/pai/hf/{snap.relative_to(home / 'hf')}"} and not copy.exists()
        assert {"param attention flash4", f"param renderer_config_sha256 {sha((snap / 'config.json').read_bytes())}"} <= set(records)  # fmt: skip
        assert not [x for x in records if "renderer_config_changes" in x]
        return
    assert out == {"host": str(copy), "container": "/pai/hf/pai-attention/Cosmos3-Nano-Sim-Auto-flex"}
    config = json.loads((copy / "config.json").read_text())
    mc = config["model"]["config"]
    assert (mc["teacher_forcing_kv_implementation"], mc["multiview_attention"]["backend"]) == ("multiview_flex_kv", "flex_triton")  # fmt: skip
    mc["teacher_forcing_kv_implementation"], mc["multiview_attention"]["backend"] = "multiview_maskless_kv", "maskless"
    assert config == released  # nothing else changes
    link = copy / "transformer"
    assert link.is_symlink() and not Path(os.readlink(link)).is_absolute()
    assert (link / "diffusion_pytorch_model-00001-of-00006.safetensors").read_bytes() == b"weights"
    inside = os.path.normpath(os.path.join(out["container"], os.readlink(link)))  # the same link in the container
    assert inside == f"/pai/hf/{(snap / 'transformer').relative_to(home / 'hf')}", inside
    changes = "model.config.teacher_forcing_kv_implementation=multiview_flex_kv,model.config.multiview_attention.backend=flex_triton"  # fmt: skip
    assert {"param attention flex", f"param renderer_config_sha256 {sha((copy / 'config.json').read_bytes())}",
            f"param renderer_config_changes {changes}"} <= set(records)  # fmt: skip
    words = _hydra_list(_service(_args(tmp_path, pre="RENDERER_ATTENTION=flex"), "command"))
    assert words[words.index("--checkpoint") + 1] == out["container"]
    # another value in the config stops the copy
    attention = load_module("sim_auto_attention", DIR / "attention.py")
    with pytest.raises(ValueError, match="multiview_attention.backend is 'flex_flash'"):
        attention.flex_config(json.loads(json.dumps(released).replace('"maskless"', '"flex_flash"')))


def test_a_driver_below_580_stops_the_renderer(tmp_path):
    """The image takes CUDA 13 wheels."""
    env = {"PATH": f"{_nvidia_smi(tmp_path, driver='570.1')}:/usr/bin:/bin", "MIB": H100.replace("\n", " ")}
    r = _sh(tmp_path, "renderer_gpu_check", {**env, "CAP": "9.0", "DRIVER": "vavam"})
    assert r.returncode == 1 and "below 580" in r.stdout


def test_the_renderer_has_gpu_0_alone_and_the_runner_logs_the_memory(tmp_path):
    """The dry-run check refuses another service on GPU 0 when the driver has a GPU of its own (D36)."""
    args = _args(tmp_path, pre="RENDERER_AUX_GPU=2")
    assert {"services.physics.gpus=[2]", "services.trafficsim.gpus=[2]"} <= set(args), args
    command = " ".join(_hydra_list(_service(args, "command")))
    compose = _compose(command)
    assert check.placement_errors(compose, "pai-sim-auto-renderer:t", 1) == []
    gpu = lambda n: {"resources": {"reservations": {"devices": [{"driver": "nvidia", "device_ids": [n]}]}}}  # noqa: E731
    for n, bad in (("2", False), ("0", True)):
        compose["services"]["physics-0"] = {"command": ["-c", "physics"], "deploy": gpu(n)}
        err = check.placement_errors(compose, "pai-sim-auto-renderer:t", 1)
        assert bool(err) == bad and (not bad or "physics-0 on GPU 0" in err[0]), err
    assert check.placement_errors(compose, "pai-sim-auto-renderer:t", 0) == []  # one shared GPU
    bin_ = tmp_path / "smi"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text('#!/bin/bash\nprintf "0, 61000 MiB, 81559 MiB\\n1, 20000 MiB, 81559 MiB\\n"\n')
    (bin_ / "nvidia-smi").chmod(0o755)
    out = tmp_path / "wizard-output.log"
    out.write_text("renderer-0  | guard_proxy: listening on 0.0.0.0:6001, the FlashDreams server on 127.0.0.1:50051\n")
    r = _sh(tmp_path, 'renderer_gpu_log "$3"', {"PATH": f"{bin_}:/usr/bin:/bin"}, out)
    lines = [x for x in r.stdout.splitlines() if "GPU memory" in x]
    assert r.returncode == 0 and len(lines) == 1, r.stdout + r.stderr
    assert lines[0].endswith("0, 61000 MiB, 81559 MiB;1, 20000 MiB, 81559 MiB"), lines
    runner = RUNNER.read_text()
    assert runner.index("renderer_gpu_log /home/ubuntu/wizard-output.log &") < runner.index(
        'run_wizard tutorial "$WIZARD_TIMEOUT"'
    )


# --- D44: a scene from your drives ------------------------------------------------------------------------------------
OWN = {"NUREC_RUN": "01mcc5rm000000000000000018"}


def test_a_scene_from_your_drives_is_taken_with_the_defaults_of_the_world_model_renderers():
    """As OmniDreams. An NVIDIA scene's start and the scene's extra cameras are refused."""
    p = S.validate_params("alpasim", {"RENDERER": "sim-auto", **OWN, "START_OFFSET_US": "1680271"})
    assert p["DRIVER"] == S.OMNIDREAMS_DRIVER and "SCENE_IDS" not in p
    full = {
        "RENDERER": "sim-auto",
        **OWN,
        "FRONT_CAMERA": "camera_front",
        "GROUND": "none",
        "SCENE_MAP": "s3://gpu-bucket/datasets/maps/a/map.xodr",
    }
    assert S.validate_params("alpasim", full)["FRONT_CAMERA"] == "camera_front"
    assert S.sim_auto_errors({"RENDERER": "sim-auto", **OWN}) == []
    for bad, match in (
        ({"SCENE_IDS": "clipgt-a", "SCENE_UUID": "0a1b2c3d-0000-4000-8000-000000000001", "SCENE_START_US": "1"}, "SCENE_START_US"),
        ({**OWN, "WIZ_EXTRA": "++runtime.extra_cameras=[]"}, "extra_cameras"),
        ({**OWN, **PLUGIN, "DRIVER": "own_student"}, "DRIVER_PLUGIN"),
        ({"FRONT_CAMERA": "camera_front"}, "FRONT_CAMERA"),
    ):  # fmt: skip
        with pytest.raises(S.InvalidInput, match=match):
            S.validate_params("alpasim", {"RENDERER": "sim-auto", **bad})
    # the batch takes the same launch (renderer: sim-auto on a nurec: scene)
    ab = load_module("alpasim_batch_for_sim_auto_own", ROOT / "scripts/alpasim_batch.py")
    assert ab.WORLD_MODEL_RENDERERS == S.WORLD_MODEL_RENDERERS


def test_the_proxy_of_a_scene_from_your_drives_gets_its_camera_files_and_the_mount(tmp_path):
    """Only on a scene from your drives (RENDERER_SCENE_PROXY). The proxy parses --scene-camera (D33)."""
    body = (
        "SIM_AUTO_IMAGE=pai-sim-auto-renderer:t\nRENDERER_HOME=/home/ubuntu/pai-sim-auto\n"
        "RENDERER_SCENE_PROXY=/home/ubuntu/pai-sim-auto-scene/proxy\n"  # pragma: allowlist secret  a variable and a path
        'renderer_wizard_args || exit 1\nprintf "%s\\n" "${RENDERER_ARGS[@]}"'
    )
    r = _sh(tmp_path, body, {})
    assert r.returncode == 0, r.stdout + r.stderr
    args = r.stdout.splitlines()
    assert "/home/ubuntu/pai-sim-auto-scene/proxy:/pai/scene:ro" in _hydra_list(_service(args, "volumes"))
    assert all(v.endswith(":ro") for v in _hydra_list(_service(args, "volumes")))
    words = _hydra_list(_service(args, "command"))
    _, rest = sim_proxy.take_log_dir([w.replace("{port}", "6000") for w in words[3:]])
    parsed = omni_proxy.parse(rest)
    assert parsed.scene_camera == "/pai/scene" and parsed.server[:3] == ["/opt/cosmos/bin/python", "-m", "cosmos3_sim_auto.launch"]  # fmt: skip
    plain = _args(tmp_path)  # an NVIDIA scene: neither the mount nor the option
    assert "/pai/scene" not in _service(plain, "volumes") and "--scene-camera" not in _service(plain, "command")


# --- D49: the scene of a route b scenario -----------------------------------------------------------------------------
TA_RUN, TA_WSM, TA_SCN = "01mcc5rm000000000000000021", "01mcc5rm000000000000000022", "01mcc5rm000000000000000023"
TA = {"TRANSFER_AUTO_RUN": TA_RUN}
TA_SCENARIO = {"scenario_run": TA_SCN, "scenario_clip": "scenario-cut_in-0123456789ab"}
TA_AUTO = {
    "status": "SUCCEEDED",
    "params": {"mode": "auto", "wsm_run": TA_WSM, "views": "front_wide", "presets": "clear_day", **TA_SCENARIO},
}
TA_WSM_RUN = {"status": "SUCCEEDED", "params": {"mode": "wsm", "views": "front_wide", **TA_SCENARIO}}


def test_a_route_b_scene_takes_sim_auto_by_default_and_refuses_what_the_scene_sets_itself():
    """sim-auto is the one default that the launchers read back. omnidreams takes it too. Each refusal says what to
    do."""
    assert S.rule_errors("alpasim", dict(TA)) == []
    p = S.validate_params("alpasim", dict(TA))
    assert p["RENDERER"] == S.TRANSFER_AUTO_RENDERER == "sim-auto" and "SCENE_IDS" not in p
    omni = {**TA, "RENDERER": "omnidreams", "START_OFFSET_US": "2150000", "GROUND": "auto"}
    assert S.validate_params("alpasim", omni) == {**omni, "DRIVER": S.OMNIDREAMS_DRIVER}
    for bad, match in (
        ({"GROUND": "none"}, "takes no GROUND=none: the scene has no ground mesh of its own"),
        ({"RENDERER": "nurec"}, "TRANSFER_AUTO_RUN needs RENDERER=sim-auto or RENDERER=omnidreams"),
        ({"RENDERER": "recorded"}, "TRANSFER_AUTO_RUN needs RENDERER=sim-auto or RENDERER=omnidreams"),
        ({"SCENE_IDS": "clipgt-a"}, "set only one of SCENE_IDS, SUITE, NUREC_RUN / SCENE_USDZ, TRANSFER_AUTO_RUN"),
        (OWN, "set only one of"),
        ({"SCENE_MAP": "s3://gpu-bucket/datasets/maps/a/map.xodr"}, "takes no SCENE_MAP: the scene has the map.xodr"),
        ({"FRONT_CAMERA": "camera_front"}, "takes no FRONT_CAMERA: the scene has one camera"),
        ({"SCENE_SHA256": "a" * 64}, "takes no SCENE_SHA256: the runner builds the scene's bytes"),
    ):
        with pytest.raises(S.InvalidInput, match=match):
            S.validate_params("alpasim", {**TA, **bad})


@pytest.mark.parametrize(
    "auto, wsm, error",
    [
        (TA_AUTO, TA_WSM_RUN, None),
        (None, TA_WSM_RUN, "no readable run.json"),
        ({**TA_AUTO, "status": "FAILED"}, TA_WSM_RUN, "not SUCCEEDED"),
        ({**TA_AUTO, "params": {**TA_AUTO["params"], "scenario_run": None}}, TA_WSM_RUN, "PhysicalAI-AV clip"),
        ({**TA_AUTO, "params": {**TA_AUTO["params"], "views": "rear"}}, TA_WSM_RUN, "no front_wide view"),
        (TA_AUTO, None, f"its WSM run {TA_WSM}: no readable run.json"),
        (TA_AUTO, {**TA_WSM_RUN, "params": {**TA_WSM_RUN["params"], "scenario_run": TA_RUN}}, "renders scenario"),
    ],
    ids=["route-b", "no-run", "failed", "physicalai-av", "no-front-wide", "no-wsm-run", "wsm-of-another-scenario"],
)
def test_the_transfer_auto_run_must_be_of_a_route_b_scenario(auto, wsm, error):
    errors = S.transfer_auto_run_errors(auto, wsm)
    assert (errors == []) if error is None else any(error in e for e in errors), errors


def _ta_s3(auto=TA_AUTO, **kw) -> FakeS3:
    now = dt.datetime.now(dt.timezone.utc)
    s3 = FakeS3(
        objects={
            f"{L.run_prefix('cosmos3', TA_RUN)}run.json": (json.dumps(auto).encode(), now),
            f"{L.run_prefix('cosmos3', TA_WSM)}run.json": (json.dumps(TA_WSM_RUN).encode(), now),
        },
        **kw,
    )
    s3.scripts.update(S.ROUTE_B_SCENE_FILES)
    return s3


def test_validate_checks_the_route_b_runs_and_the_runner_that_builds_their_scene(sfn_env):
    """The start needs each deployed file of the converter, not only route_b_scene.py, else it stops before a GPU
    starts."""
    use(FakeEc2(), _ta_s3())
    assert validate("alpasim", "ec2", dict(TA))["params"]["RENDERER"] == "sim-auto"
    for name in ("route_b_scene.py", "cosmos3/scenario_rds_hq.py"):
        s3 = _ta_s3()
        s3.scripts.discard(name)
        use(FakeEc2(), s3)
        with pytest.raises(S.InvalidInput, match=f"scripts/{name} differs from this checkout"):
            validate("alpasim", "ec2", dict(TA))
    use(
        FakeEc2(),
        _ta_s3(auto={**TA_AUTO, "params": {k: v for k, v in TA_AUTO["params"].items() if k != "scenario_run"}}),
    )
    with pytest.raises(S.InvalidInput, match="TRANSFER_AUTO_RUN: the run has no scenario"):
        validate("alpasim", "ec2", dict(TA))
    video = f"{L.run_prefix('cosmos3', TA_RUN)}outputs/clear_day/scenario-cut_in-0123456789ab_clear_day_camera_front_wide_120fov.mp4"  # fmt: skip
    use(FakeEc2(), _ta_s3(missing=(video,)))
    with pytest.raises(S.InvalidInput, match=re.escape(f"{video} (TRANSFER_AUTO_RUN: a file of route b")):
        validate("alpasim", "ec2", dict(TA))

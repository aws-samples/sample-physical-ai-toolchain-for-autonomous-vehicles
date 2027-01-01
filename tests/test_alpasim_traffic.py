"""AlpaSim and AlpaGym runs: TRAFFIC=replay|catk|track_idm (trafficsim=disabled|catk|track_idm), RENDERER=omnidreams.

D-numbers: docs/design/generative-simulation.md."""

from __future__ import annotations

import csv
import hashlib
import os
import re
import subprocess
from pathlib import Path

import pytest

import cfn
from helpers import ALPASIM_PIN, alpasim_clone, batch_launch_env, code_only, git, load_module, run_bash, xodr_road
from test_alpasim_map import _own_scene
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
RUNNER = ROOT / "scripts/run_alpasim.sh"
AB = load_module("alpasim_batch_traffic", ROOT / "scripts/alpasim_batch.py")


def _runner_part(pattern: str) -> str:
    m = re.search(pattern, RUNNER.read_text(), re.S | re.M)
    assert m, f"{pattern!r} not found in run_alpasim.sh"
    return m.group(0)


def _sh(tmp: Path, body: str, env: dict, *args) -> tuple[subprocess.CompletedProcess, list[str]]:
    """Run `body` (runner parts, then the calls) with stand-ins for phase and run_record."""
    records, script = tmp / "records.log", tmp / "runner-part.sh"
    records.write_text("")
    script.write_text('phase() { echo "[PHASE] $*"; }; run_record() { echo "$*" >> "$RECORDS"; }\n' + body)
    r = subprocess.run(
        ["bash", str(script), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "RECORDS": str(records), **env},
    )
    return r, records.read_text().splitlines()


@pytest.mark.parametrize(
    "traffic,wiz_extra,trafficsim,requirement,ego,renderer",
    [
        (None, None, "disabled", "REQ-1,SYS:2.3", None, None),
        ("catk", "runtime.simulation_config.n_rollouts=3;trafficsim.server.max_workers=2", "catk", None, None, None),
        ("track_idm", None, "track_idm", None, None, None),
        ("reactive", None, None, None, None, None),
        ("replay", "a=1;trafficsim=catk", None, None, None, None),
        # one key switches the model inside catk.yaml (AlpaSim fills the track_idm defaults): run.json would say catk
        ("catk", "trafficsim.model=track_idm", None, None, None, None),
        # Hydra merges the parent block: the traffic would be off while run.json says track_idm
        ("track_idm", "runtime.endpoints={trafficsim:{skip:true}}", None, None, None, None),
        ("catk", "++runtime.endpoints.trafficsim.skip=true", None, None, None, None),
        ("replay", " ~trafficsim", None, None, None, None),
        ("replay", "trafficsim@_global_=catk", None, None, None, None),
        ("replay", "deploy=managed_flashdreams", None, None, None, None),
        ("replay", "+runtime.renderer.kind=video_model", None, None, None, None),
        # host networking or the server mode would publish the services' 0.0.0.0 ports on the instance
        ("replay", "wizard.debug_flags.use_localhost=true", None, None, None, None),
        ("catk", "++wizard.run_mode=SERVER", None, None, None, None),
        ("replay", "wizard.log_level=DEBUG", "disabled", None, None, None),
        # requirement IDs only: the text stays in the requirements tool
        ("replay", None, None, "1REQ", None, None),
        ("replay", None, None, "REQ-1;REQ-2", None, None),
        # log replay with the logged frames runs. Another ego mode or renderer stops
        ("catk", "wizard.log_level=DEBUG", "catk", "REQ-1", "logged", "recorded"),
        (None, None, None, None, "open", None),
        (None, None, None, None, None, "fixer"),
    ],
)
def test_wizard_choices(tmp_path, traffic, wiz_extra, trafficsim, requirement, ego, renderer):
    """WIZ_EXTRA cannot pick the traffic or the renderer again, so run.json says what ran. A batch item is refused at
    --plan exactly when the runner refuses it."""
    env = {
        k: v
        for k, v in (
            ("TRAFFIC", traffic),
            ("WIZ_EXTRA", wiz_extra),
            ("REQUIREMENT", requirement),
            ("EGO", ego),
            ("RENDERER", renderer),
        )
        if v is not None
    }
    body = (
        _runner_part(r"^TRAFFIC=.*?$")
        + "\n"
        + _runner_part(r"^REQUIREMENT=.*?$")
        + "\n"
        + _runner_part(r"^EGO=.*?$")
        + "\n"
        + _runner_part(r"^RENDERER=.*?$")
        + "\n"
        + _runner_part(r"^wizard_choices\(\) \{.*?^\}\n")
        + 'wizard_choices; rc=$?; echo "TRAFFICSIM=${TRAFFICSIM:-}"; exit $rc'
    )
    r, records = _sh(tmp_path, body, env)
    item = {"scenes": ["clipgt-a"], "traffic": traffic, "wiz_extra": wiz_extra}
    if trafficsim is None:
        assert r.returncode == 1 and "FAIL:" in r.stdout and records == [], r.stdout + r.stderr
        if (
            requirement is None and ego is renderer is None
        ):  # the batch never sets REQUIREMENT, nor these EGO / RENDERER
            with pytest.raises(ValueError):
                AB.expand([item])
    else:
        assert r.returncode == 0 and f"TRAFFICSIM={trafficsim}" in r.stdout, r.stdout + r.stderr
        assert records == [
            f"param traffic {traffic or 'replay'}",
            f"param renderer {renderer or AB.RENDERER}",
            f"param ego {ego or 'closed'}",
            *([f"param requirement {requirement}"] if requirement else []),
            *([f"param wiz_extra {wiz_extra}"] if wiz_extra else []),
        ]
        assert AB.expand([item])[0]["traffic"] == (traffic or "replay")


def test_batch_refuses_the_runner_wiz_extra_keys():
    """A refused key then stops at --plan or before a launch, not on a booted instance."""
    case = _runner_part(r'^\s+case "\$k" in\n.*?^\s+esac')
    patterns = [p for alt in re.findall(r"^\s+([^\s()]+)\)", case, re.M) for p in alt.split("|")]
    assert sorted(patterns) == sorted(AB.WIZ_EXTRA_REFUSED) == sorted(S.WIZ_EXTRA_REFUSED)
    for x in ("  ++wizard.run_mode=SERVER", "~trafficsim", "deploy@x=y", "runtime.renderer.kind value", "+wizard=x"):
        assert S.hydra_key(x) == AB._hydra_key(x), x
        assert S.wiz_extra_errors({"WIZ_EXTRA": f"a=1;{x}"}), x
    assert not S.wiz_extra_errors({"WIZ_EXTRA": "a=1;wizardry=1;runtime.renderer_x=1"})


@pytest.mark.parametrize(
    "preset,ok",
    [
        ('alpasim:\n  wizard_args:\n    extra_overrides: "+cameras=4cam_1080"\n', True),
        ('alpasim:\n  wizard_args:\n    extra_overrides: "deploy=managed_flashdreams"\n', False),
        ('alpasim:\n  wizard_args:\n    extra_overrides: "+runtime.renderer.kind=video_model"\n', False),
        (None, False),
    ],
)
def test_alpagym_renders_with_nurec_only(tmp_path, preset, ok):
    """A preset with a world-model renderer stops before the uv sync: AlpaGym refuses one (D15)."""
    gym = (ROOT / "scripts/run_alpagym.sh").read_text()
    fn = re.search(r"^alpagym_renderer\(\) \{.*?^\}\n", gym, re.S | re.M)
    call = re.search(r"^alpagym_renderer\s[^\n]*\|\|\s*exit 1\b", gym, re.M)
    sync = re.search(r"^\s*(?:timeout \S+ )?uv sync\b", gym, re.M)
    assert fn and call and sync and call.start() < sync.start(), "the renderer check stops the run before the uv sync"
    exp = tmp_path / "exp.yaml"
    if preset is not None:
        exp.write_text(preset)
    r, records = _sh(tmp_path, fn.group(0) + 'alpagym_renderer "$1"', {"EXPERIMENT": "exp"}, exp)
    if ok:
        assert r.returncode == 0 and records == [f"param renderer {AB.RENDERER}"], r.stdout + r.stderr
    else:
        assert r.returncode == 1 and "FAIL:" in r.stdout and records == [], r.stdout + r.stderr


def test_catk_weights_must_be_the_pinned_lfs_objects(tmp_path):
    """CATK unpickles its checkpoint and tokens. A failed git lfs pull leaves the pointer."""
    repo, data = tmp_path / "alpasim", {"catk_v120/latest.ckpt": b"ckpt", "tokens/agent_vocab.pkl": b"tokens"}
    for rel, blob in data.items():
        p = repo / "data/trafficsim-models" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            f"version https://git-lfs.github.com/spec/v1\noid sha256:{hashlib.sha256(blob).hexdigest()}\n"
            f"size {len(blob)}\n"
        )
    git("init", "-q", cwd=repo)
    git("add", ".", cwd=repo)
    git("commit", "-qm", "pointers", cwd=repo)
    body = _runner_part(r"^catk_weights\(\) \{.*?^\}\n") + 'catk_weights "$1"'
    r, records = _sh(tmp_path, body, {}, repo)
    assert r.returncode == 1 and "FAIL: CATK weights" in r.stdout and records == [], r.stdout + r.stderr
    for rel, blob in data.items():
        (repo / "data/trafficsim-models" / rel).write_bytes(blob)
    r, records = _sh(tmp_path, body, {}, repo)
    assert r.returncode == 0, r.stdout + r.stderr
    assert records == [f"model catk_v120 sha256:{hashlib.sha256(b'ckpt').hexdigest()} alpasim:data/trafficsim-models"]
    (repo / "data/trafficsim-models/tokens/agent_vocab.pkl").write_bytes(b"other tokens")
    r, records = _sh(tmp_path, body, {}, repo)
    assert r.returncode == 1 and "tokens/agent_vocab.pkl is not the Git LFS object" in r.stdout and records == []


@pytest.mark.parametrize(
    "env,scene_has_map,ok,recorded_route",
    [
        ({"TRAFFIC": "catk"}, False, False, False),
        ({"TRAFFIC": "catk"}, True, True, False),
        ({"TRAFFIC": "catk", "SCENE_MAP": "s3://b/datasets/maps/a/map.xodr"}, False, True, False),
        ({}, False, True, True),
        ({"TRAFFIC": "track_idm"}, False, True, True),
    ],
)
def test_own_scene_needs_a_map_for_catk(tmp_path, env, scene_has_map, ok, recorded_route):
    """CATK predicts the other agents from the map. Replay and track_idm follow the logged paths (RECORDED routes)."""
    r, _ = _own_scene(tmp_path, xodr_road(), env=env, scene_extra={"map.xodr": xodr_road()} if scene_has_map else None)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    assert ("TRAFFIC=catk needs a map in the own scene" in r.stdout) == (not ok)
    assert ("route_generator_type=RECORDED" in r.stdout) == recorded_route


def test_traffic_choices_are_the_pinned_alpasim_configs():
    """CATK loads its weights from the LFS tree that catk_weights checks. track_idm mounts none, so none is checked."""
    yaml = pytest.importorskip("yaml")
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")

    def show(path: str) -> str:
        return subprocess.run(
            ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{path}"],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        ).stdout

    assert {"trafficsim": "disabled"} in yaml.safe_load(show("src/wizard/configs/base_config.yaml"))["defaults"]
    disabled = yaml.safe_load(show("src/wizard/configs/trafficsim/disabled.yaml"))
    assert disabled["runtime"]["endpoints"]["trafficsim"]["skip"] is True
    model = yaml.safe_load(show("src/wizard/configs/trafficsim/catk.yaml"))["trafficsim"]["catk"]["model"]
    assert model["ckpt_path"] == "/mnt/trafficsim-models/catk_v120/latest.ckpt"
    idm = yaml.safe_load(show("src/wizard/configs/trafficsim/track_idm.yaml"))
    assert idm["trafficsim"]["model"] == "track_idm" and idm["services"]["trafficsim"]["gpus"] is None
    assert not any("trafficsim-models" in v for v in idm["services"]["trafficsim"]["volumes"])
    assert "data/trafficsim-models/** filter=lfs" in show(".gitattributes")


def test_runner_checks_the_traffic_and_the_catk_weights_before_the_wizard():
    """The wizard gets the TRAFFICSIM of wizard_choices and runs in the checked directory."""
    code = code_only(RUNNER.read_text())
    choices = re.search(r"^wizard_choices\s*\|\|\s*exit 1\b", code, re.M)
    weights = re.search(r'\[ "\$TRAFFIC" = catk \][^\n]*\bcatk_weights "\$PWD"\s*\|\|\s*exit 1\b', code)
    wiz_args = re.search(r'^WIZ_ARGS=\([^)\n]*"trafficsim=\$TRAFFICSIM"', code, re.M)
    wizard = re.search(r"\brun alpasim_wizard\b", code)
    assert choices and weights and wiz_args and wizard, "a traffic check or the wizard's trafficsim= is missing"
    assert choices.start() < wiz_args.start(), "the choice is checked before the wizard's arguments"
    assert weights.start() < wizard.start(), "the weights are checked before the wizard"
    assert not re.search(r"(?:^|[;&|(])\s*cd\s", code[weights.end() : wizard.start()], re.M), "no cd after the check"


def test_batch_keeps_traffic_modes_apart(monkeypatch, tmp_path):
    """The item's traffic beats the shell value. The summary never averages replayed and reactive traffic together."""
    catk, replay, idm = AB.expand(
        [
            {"scenes": ["clipgt-a"], "traffic": "catk"},
            {"scenes": ["clipgt-a"]},
            {"scenes": ["clipgt-a"], "traffic": "track_idm"},
        ]
    )
    assert (catk["traffic"], replay["traffic"], idm["traffic"], catk["renderer"]) == (
        "catk",
        "replay",
        "track_idm",
        "nurec",
    )
    for item, err in (
        ({"traffic": "reactive"}, "traffic must be"),
        ({"wiz_extra": "a=1;++trafficsim=catk"}, "use traffic:"),
    ):
        with pytest.raises(ValueError, match=err):
            AB.expand([{"scenes": ["clipgt-a"], **item}])
    monkeypatch.setenv("TRAFFIC", "catk")
    assert batch_launch_env(AB, replay, tmp_path, monkeypatch)["TRAFFIC"] == "replay"
    results = [
        {**r, "status": "OK", "instance": f"i-{n}", "metrics": {"KPI": kpi}}
        for n, (r, kpi) in enumerate(((catk, 0.25), (replay, 0.75), (idm, 0.5)))
    ]
    summary_csv, md = AB.write_reports(results, tmp_path, ["KPI"])
    rows = list(csv.DictReader(summary_csv.open()))
    assert sorted((r["traffic"], r["renderer"], r["runs_ok"], r["KPI"]) for r in rows) == [
        ("catk", "nurec", "1/1", "0.250"),
        ("replay", "nurec", "1/1", "0.750"),
        ("track_idm", "nurec", "1/1", "0.500"),
    ]
    assert [(r["traffic"], r["renderer"]) for r in csv.DictReader((tmp_path / "runs.csv").open())] == [
        ("catk", "nurec"),
        ("replay", "nurec"),
        ("track_idm", "nurec"),
    ]
    assert "| traffic | renderer |" in md.read_text() and "| catk | nurec | 1/1 | 0.250 |" in md.read_text()
    # every row of the Markdown table has the same cell count
    assert len({line.count("|") for line in md.read_text().splitlines() if line.startswith("|")}) == 1


@pytest.mark.parametrize(
    "value,override,ok",
    [
        ("0", None, True),
        ("200", "runtime.simulation_config.planner_delay_us=200000", True),
        ("020", "runtime.simulation_config.planner_delay_us=20000", True),
        ("9999", "runtime.simulation_config.planner_delay_us=9999000", True),
        ("10000", None, False),
        ("1e3", None, False),
    ],
)
def test_the_planner_delay_becomes_alpasims_planner_delay_us_and_a_bad_value_stops(tmp_path, value, override, ok):
    """PLANNER_DELAY_MS is whole ms. 0 adds no override."""
    block = _runner_part(r"^# Planner latency: the key.*?^fi\n")
    r, _ = _sh(
        tmp_path,
        'WIZ_ARGS=()\nPLANNER_DELAY_MS="$PDM"\n' + block + 'printf "ARG %s\\n" "${WIZ_ARGS[@]}"\n',
        {"PDM": value},
    )
    assert (r.returncode == 0) is ok, r.stdout + r.stderr
    args = [line[4:] for line in r.stdout.splitlines() if line.startswith("ARG ") and line[4:]]
    assert args == ([override] if override else []) if ok else "FAIL: PLANNER_DELAY_MS" in r.stdout
    assert bool(re.fullmatch(S.FORMATS["PLANNER_DELAY_MS"], value)) is ok, "the launch takes the runner's values"
    assert "PLANNER_DELAY_MS" in S.STAGES["alpasim"]["env"]


# --- RENDERER=omnidreams (D1, D8) ------------------------------------------------------------------------------------
HELPER = ROOT / "scripts/alpasim_renderer.sh"
OMNI = {"RENDERER": "omnidreams", "DRIVER": "alpamayo1_5_1cam", "SCENE_IDS": "clipgt-a,clipgt-b"}
# what run_alpasim.sh sets before its renderer checks
RUNNER_DEFAULTS = {
    **{k: "" for k in S.STAGES["alpasim"]["env"]},
    **{"DRIVER": S.OMNIDREAMS_DRIVER, "EGO": "closed", "TRAFFIC": "replay", "HARMONIZER": "0", "SCENE_EDIT": "0"},
    **{"RENDERER": "nurec", "TOPOLOGY": "1gpu"},
}
PLUGIN = {"DRIVER_PLUGIN": "s3://gpu-bucket/models/alpasim/p/p-1.0-py3-none-any.whl", "DRIVER_PLUGIN_SHA256": "a" * 64}


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"DRIVER": "", "SCENE_IDS": ""},  # a bare --renderer omnidreams
        {"SCENE_IDS": "clipgt-a", "SCENE_UUID": "0a1b2c3d-0000-4000-8000-000000000001", "SCENE_SHA256": "a" * 64},
        {"WIZ_EXTRA": "runtime.simulation_config.n_rollouts=2"},
        {"REASONING_OVERLAY": "1", "REQUIREMENT": "REQ-1"},
        {"DRIVER": "vavam"},  # AlpaSim's vavam_video_model
        {"DRIVER": "alpamayo1_5"},  # its cameras, which the model does not make
        {"DRIVER": "alpamayo2"},
        {"SCENE_IDS": "", "SUITE": "public_2601_video_model"},
        {"SCENE_IDS": "", "SUITE": "public_2604"},
        {"SCENE_IDS": "", "SUITE": "public_2601"},  # scenes without what the model reads
        {"TRAFFIC": "catk"},
        {"DRIVER_CKPT_S3": "s3://gpu-bucket/datasets/drivers/sft-1/"},
        # a scene from your drives (D27: the runner converts it)
        {"SCENE_IDS": "", "NUREC_RUN": "01mcc5rm000000000000000018"},
        {"SCENE_IDS": "", "SCENE_USDZ": "s3://gpu-bucket/runs/stage=nurec/a/last.usdz"},
        {
            "SCENE_IDS": "",
            "NUREC_RUN": "01mcc5rm000000000000000018",
            "SCENE_MAP": "s3://gpu-bucket/datasets/maps/a/map.xodr",
            "START_OFFSET_US": "1680271",
            "FRONT_CAMERA": "camera_front",
        },
        {"SCENE_IDS": "", "NUREC_RUN": "01mcc5rm000000000000000018", "DRIVER": "alpamayo1_5_1cam"},
        # Alpamayo 2 Edge on the front-wide camera (D35). Its six cameras are refused
        {"DRIVER": "alpamayo2_edge_1cam"},
        {
            "SCENE_IDS": "",
            "NUREC_RUN": "01mcc5rm000000000000000018",
            "FRONT_CAMERA": "camera_front",
            "DRIVER": "alpamayo2_edge_1cam",
        },
        {"DRIVER": "alpamayo2_edge"},
        # a driver plugin, with the renderer's one camera only (D32)
        {**PLUGIN, "DRIVER": "own_student"},
        {**PLUGIN, "DRIVER": "own_student", "SCENE_IDS": "", "NUREC_RUN": "01mcc5rm000000000000000018"},
        # refusals: they would fail on the instance or take the guardrail out of the path (decision I)
        # the session starts at the scene's first frame: START_OFFSET_US cuts only a scene from your drives
        {"WIZ_EXTRA": "++runtime.simulation_config.start_time_offset_us=4000000"},
        {"START_OFFSET_US": "1000"},  # of an NVIDIA scene: the refusal says to drop it, not to use WIZ_EXTRA
        # the proxy takes the converted camera only (D33). An NVIDIA scene takes another size: the server scales it
        {"WIZ_EXTRA": "runtime.extra_cameras=[{logical_id:camera_front_wide_120fov,resolution_hw:[704,1280]}]"},
        {
            "SCENE_IDS": "",
            "NUREC_RUN": "01mcc5rm000000000000000018",
            "WIZ_EXTRA": "runtime.extra_cameras=[{logical_id:camera_front_wide_120fov,resolution_hw:[704,1280]}]",
        },
        {"EGO": "logged"},
        {"HARMONIZER": "1"},
        {"SCENE_EDIT": "1", "NAV_TEXT": "Turn left in 40m"},
        {"ALPAGYM_RUN": "01mcc5rm00000000000000001b"},
        {**PLUGIN, "DRIVER": "own_student", "ALPAGYM_RUN": "01mcc5rm00000000000000001b"},
        {"OPENSCENARIO": "s3://gpu-bucket/datasets/a.xosc", "OPENSCENARIO_TRACKS": "Lead:4"},
        {"WIZ_EXTRA": "+cameras=4cam_1080"},
        # the guardrail proxy takes only the renderer's one camera
        {
            "WIZ_EXTRA": "runtime.simulation_config.cameras=[{logical_id:camera_front_wide_120fov,height:704,width:1280}]"
        },
        {"WIZ_EXTRA": "++runtime.simulation_config.cameras.0.height=1080"},
        {"WIZ_EXTRA": "a=1;++chunking=8frame"},
        {"WIZ_EXTRA": "services.renderer.command=[x]"},
        {"WIZ_EXTRA": "~services.renderer.environments"},
        # the scenes are the suite file of the checked scenes (D24)
        {"WIZ_EXTRA": "scenes.test_suite_id=public_2604"},
        {"WIZ_EXTRA": "++scenes.scene_ids=[clipgt-x]"},
        # a whole suite does not fit one launch: its first scenes do
        {"SCENE_IDS": "", "SUITE": "public_2604", "WIZ_EXTRA": "scenes.limit_to_first_n=3"},
        # an external renderer would get sessions without the guardrail proxy
        {"WIZ_EXTRA": "+wizard.external_services={renderer:['10.0.1.5:50051']}"},
        {"WIZ_EXTRA": "wizard.external_services.renderer=['10.0.1.5:50051']"},
        # the model needs these (the dry-run check would stop the run later)
        {"WIZ_EXTRA": "runtime.renderer.video_model_config.chunk_frames=16"},
        {"WIZ_EXTRA": "runtime.simulation_config.control_timestep_us=100000"},
        {"WIZ_EXTRA": "runtime.renderer.video_model_config.text_prompt_positive=Rainy street at dusk"},  # guarded
        # prompts that Hydra stops on the instance (a ',' makes a sweep) or that change nothing (D48)
        {"WIZ_EXTRA": "runtime.renderer.video_model_config.text_prompt_positive=Rainy, wet street"},
        {"WIZ_EXTRA": 'runtime.renderer.video_model_config.text_prompt_positive="Rainy, wet street"'},
        {"WIZ_EXTRA": 'runtime.renderer.video_model_config.text_prompt_positive= "Rainy, wet street"'},
        {"WIZ_EXTRA": 'runtime.renderer.video_model_config.text_prompt_positive="Rainy, wet street" '},
        {"WIZ_EXTRA": 'runtime.renderer.video_model_config.text_prompt_positive="Rainy", "wet"'},
        {"WIZ_EXTRA": 'runtime.renderer.video_model_config.text_prompt_positive="Rainy; wet street"'},
        {"WIZ_EXTRA": "runtime.renderer.video_model_config.text_prompt_positive=null"},
        {"WIZ_EXTRA": "runtime.renderer.video_model_config.text_prompt_negative=blur"},
        # AlpaSim's video-model deploy asserts a zero decision delay
        {"PLANNER_DELAY_MS": "00"},
        {"PLANNER_DELAY_MS": "120"},
        {"WIZ_EXTRA": "runtime.simulation_config.planner_delay_us=100000"},
        {"WIZ_EXTRA": "++runtime.simulation_config.assert_zero_decision_delay=false"},
    ],
)
def test_the_runner_and_the_launch_paths_refuse_the_same_omnidreams_inputs(tmp_path, change):
    """renderer_validate (the runner) and stages.py (the launches). Each refusal says what to do instead."""
    env = {k: v for k, v in {**OMNI, **change}.items() if v}
    try:
        S.validate_params("alpasim", env)
        launch = True
    except S.InvalidInput as e:
        launch, why = False, str(e)
    r, _ = _sh(tmp_path, 'set -u\n. "$1"\nrenderer_validate', {**RUNNER_DEFAULTS, **env}, HELPER)
    assert (r.returncode == 0) == launch, (change, r.stdout + r.stderr)
    if not launch:
        assert re.search(r"\b(give|drop|run them with|runs? with)\b", why), why
        fail = next(line for line in r.stdout.splitlines() if "FAIL:" in line)
        assert re.search(r"\b(give|drop|run them with|runs with)\b", fail), fail


def test_the_runner_and_stages_share_the_omnidreams_facts(tmp_path):
    """Refused keys, drivers, suites, defaults. bin/run-gpu.sh checks the deployed copy of each file that renderer_code
    loads, and its wait adds the guard minutes of stages.py."""
    body = (
        '. "$1"\nprintf "%s\\n" "$RENDERER_DRIVER" "$RENDERER_DRIVERS" "$RENDERER_SUITES"\n'
        'echo "${RENDERER_WIZ_REFUSED[*]}"; echo "$RENDERER_WIZ_TAKEN"\n'
        "echo $RENDERER_REFUSED_EDIT; echo $RENDERER_REFUSED_DRIVER\n"
        'aws() { echo "${3#s3://b/code/scripts/}"; }\nrenderer_code'  # what it loads: aws s3 cp <key> <file>
    )
    r, _ = _sh(tmp_path, body, {"BUCKET": "b", "RENDERER_CODE": str(tmp_path / "code")}, HELPER)
    assert r.returncode == 0, r.stdout + r.stderr
    driver, drivers, suites, wiz, taken, *out = r.stdout.splitlines()
    groups, loads = out[: len(S.OMNIDREAMS_REFUSED_WHY)], out[len(S.OMNIDREAMS_REFUSED_WHY) :]
    assert (driver, tuple(drivers.split()), tuple(suites.split())) == (
        S.OMNIDREAMS_DRIVER,
        S.OMNIDREAMS_DRIVERS,
        S.OMNIDREAMS_SUITES,
    )
    assert (tuple(wiz.split()), (taken,)) == (S.OMNIDREAMS_WIZ_EXTRA_REFUSED, S.OMNIDREAMS_WIZ_EXTRA_TAKEN)
    assert [sorted(g.split()) for g in groups] == [sorted(keys) for keys in S.OMNIDREAMS_REFUSED_WHY.values()]
    check = load_module("omnidreams_check_facts", ROOT / "scripts/omnidreams_renderer/check.py")
    assert check.SUITES == S.OMNIDREAMS_SUITES  # the suites whose rows the runner's scene check keeps, in that order
    text = RUNNER.read_text()
    # the default driver (of a launch without a plugin), then the default scene
    lines = re.findall(r'^if \[ -n "\$\{DRIVER_PLUGIN:-\}" \]; then DRIVER=.*$', text, re.M)
    lines += re.findall(r'^\[ "\$\{RENDERER:-\}" != omnidreams \](?:[^\n]*\\\n)*[^\n]*$', text, re.M)
    assert len(lines) == 2
    defaults = "\n".join(lines) + '\necho "$DRIVER $SCENE_IDS"'
    r = run_bash(f'SCENE_IDS= SUITE=\n{defaults}', env={"PATH": "/usr/bin:/bin", "RENDERER": "omnidreams"}, capture_output=True,
                 text=True)  # fmt: skip
    assert r.stdout.split() == [S.OMNIDREAMS_DRIVER, S.OMNIDREAMS_SCENE]
    # each driver's wizard preset, which the dry-run check knows
    block = re.search(r"^WIZ_DEPLOY=local WIZ_DRIVER=.*?^fi\n", text, re.S | re.M).group(0)
    presets = []
    for d in S.OMNIDREAMS_DRIVERS:
        r = run_bash(f'run_record() {{ :; }}\nRENDERER=omnidreams DRIVER={d}\n{block}echo "$WIZ_DEPLOY $WIZ_DRIVER"',
                     capture_output=True, text=True)  # fmt: skip
        deploy, preset = r.stdout.split()
        assert deploy == "managed_flashdreams"
        presets.append(preset)
    assert sorted(presets) == sorted(check.SUBSAMPLE) and "vavam_video_model" in presets
    run_gpu = code_only((ROOT / "bin/run-gpu.sh").read_text())
    # added to an edge driver's minutes: both set-ups run before the wizard
    assert re.findall(r"!= omnidreams \] \|\| WAIT_EXTRA_MIN=\$\(\( WAIT_EXTRA_MIN \+ (\d+) \)\)", run_gpu) == [
        str(S.OMNIDREAMS_GUARD_EXTRA_MIN)
    ]
    # another alpasim type starts too: the runner checks its GPUs
    assert not re.search(r"RENDERER=omnidreams runs on", run_gpu)
    deployed = re.search(r"^OMNIDREAMS_DEPLOYED=\((.*?)\)", run_gpu, re.M | re.S).group(1).split()
    assert loads and sorted(deployed) == sorted({"run_alpasim.sh", "alpasim_renderer.sh", "pins.env", *loads})
    assert all((ROOT / "scripts" / f).is_file() for f in loads), loads


def test_a_bare_omnidreams_launch_gets_its_defaults_and_any_alpasim_type():
    """Its wait covers the runner's longer guard. Any alpasim type goes: the runner checks the GPUs. Batch is refused:
    it has no IMDS drop."""
    p = S.validate_params("alpasim", {"RENDERER": "omnidreams"})
    assert (p["DRIVER"], p["SCENE_IDS"]) == (S.OMNIDREAMS_DRIVER, S.OMNIDREAMS_SCENE)
    assert S.validate_params("alpasim", {"RENDERER": "omnidreams", "SUITE": "public_2604"}).get("SCENE_IDS") is None
    assert S.instance_types("alpasim", p) == S.OMNIDREAMS_TYPES
    ud = S.STAGES["alpasim"]["ud_guard_min"]
    assert S.guard_minutes("alpasim", p) == (ud, ud + S.WAIT_MARGIN_MIN + S.OMNIDREAMS_GUARD_EXTRA_MIN)
    assert S.max_wait_min("alpasim") >= S.guard_minutes("alpasim", p)[1]  # the state machine's and the overdue limit
    assert set(S.OMNIDREAMS_TYPES) <= set(S.all_instance_types(["alpasim"]))  # within the IAM allowlist
    for other in ("g6e.4xlarge", "g6e.12xlarge"):
        assert S.instance_types("alpasim", p, [*S.OMNIDREAMS_TYPES, other]) == [*S.OMNIDREAMS_TYPES, other]
    assert S.validate_for("alpasim", "ec2", {"RENDERER": "omnidreams"})["params"] == p
    with pytest.raises(S.InvalidInput, match=r"runs on BACKEND=ec2 \(the default\) only: .*IMDS"):
        S.validate_for("alpasim", "batch", {"RENDERER": "omnidreams"})


def test_a_bare_omnidreams_launch_drives_vavam_on_g7e_4xlarge_first():
    """No g7e type is a tested type of Alpamayo (1.5), and one 96 GB GPU holds the renderer and VaVAM (D8)."""
    p = S.validate_params("alpasim", {"RENDERER": "omnidreams"})
    assert p["DRIVER"] == "vavam"
    assert S.instance_types("alpasim", p) == ["g7e.4xlarge", "g7e.8xlarge", "g7e.12xlarge"]
    assert S.renderer_errors(p) == [] and S.validate_for("alpasim", "ec2", {"RENDERER": "omnidreams"})["params"] == p


def test_a_driver_plugin_runs_beside_the_renderer_with_its_camera_check_in_the_plan():
    """D32: on a launch and as a batch item, with no Alpamayo warning."""
    from pipeline_cli.lib import launch

    given = {"RENDERER": "omnidreams", **PLUGIN, "DRIVER": "own_student", "NUREC_RUN": "01mcc5rm000000000000000018"}
    p = S.validate_params("alpasim", given)
    assert p["DRIVER"] == "own_student" and S.renderer_errors(p) == []
    lines = launch.renderer_notes("alpasim", given)
    drv = next(x for x in lines if x.startswith("driver"))
    assert "driver plugin" in drv and S.OMNIDREAMS_CAMERA in drv and "no Policy evidence" in drv
    assert not any(x.startswith("warning") for x in lines)
    with pytest.raises(S.InvalidInput, match="DRIVER_PLUGIN needs DRIVER="):  # a plugin names its own driver config
        S.validate_params("alpasim", {"RENDERER": "omnidreams", **PLUGIN})
    item = {"driver_plugin": PLUGIN["DRIVER_PLUGIN"], "driver_plugin_sha256": "a" * 64, "drivers": ["own_student"]}
    (run,) = AB.expand([{"scenes": ["nurec:01mcc5rm000000000000000018"], "renderer": "omnidreams", **item}])
    assert (run["renderer"], run["driver"], run["plugin"]["DRIVER_PLUGIN"]) == (
        "omnidreams",
        "own_student",
        PLUGIN["DRIVER_PLUGIN"],
    )


def test_alpamayo_1_5_with_omnidreams_gets_its_own_gpu_by_default():
    """The renderer with Alpamayo (1.5) needs 96 GB before the guardrail models, more than one 96 GB GPU holds (D8).
    Another type is accepted: the runner's GPU check refuses one GPU after the start."""
    given = {"RENDERER": "omnidreams", "DRIVER": "alpamayo1_5_1cam"}
    p = S.validate_params("alpasim", given)
    assert p["DRIVER"] == "alpamayo1_5_1cam" and p["SCENE_IDS"] == S.OMNIDREAMS_SCENE and S.renderer_errors(p) == []
    assert S.instance_types("alpasim", p) == S.OMNIDREAMS_ALPAMAYO_TYPES == ["g7e.12xlarge"]
    assert S.validate_for("alpasim", "ec2", given)["params"] == p
    assert set(S.OMNIDREAMS_ALPAMAYO_TYPES) <= set(S.all_instance_types(["alpasim"]))  # within the IAM allowlist
    assert S.instance_types("alpasim", p, ["g7e.4xlarge"]) == ["g7e.4xlarge"]
    assert S.instance_types("alpasim", {**p, "DRIVER": S.OMNIDREAMS_DRIVER}) == S.OMNIDREAMS_TYPES


@pytest.mark.parametrize("driver", ["", "vavam", "alpamayo1_5_1cam", "alpamayo2_edge_1cam"])
def test_alpamayo_1_5_with_omnidreams_is_accepted_with_a_warning(tmp_path, driver):
    """The default driver and Alpamayo 2 Edge, whose tested types include g7e, get no warning."""
    given = {**OMNI, "DRIVER": driver}
    assert S.validate_params("alpasim", {k: v for k, v in given.items() if v})["DRIVER"] == (driver or "vavam")
    env = {**RUNNER_DEFAULTS, **{k: v for k, v in given.items() if v}}  # the runner's default driver when empty
    r, _ = _sh(tmp_path, 'set -u\n. "$1"\nrenderer_validate', env, HELPER)
    assert r.returncode == 0, r.stdout + r.stderr
    warned = [line for line in r.stdout.splitlines() if "WARNING" in line]
    if driver == "alpamayo1_5_1cam":
        tested = " ".join(S.DRIVER_TYPES["alpamayo1_5_1cam"])
        assert len(warned) == 1 and f"its tested type, {tested}, with NuRec" in warned[0], warned
        assert "as a test (the default is DRIVER=vavam)" in warned[0], warned
    else:
        assert warned == [], warned


def test_batch_world_model_items_follow_the_launch_rules_and_stay_out_of_the_summary(tmp_path, monkeypatch, capsys):
    """An omnidreams item is never a library scenario. Its rows never go into the summary, statistics or deltas."""
    assert AB.WORLD_MODEL_RENDERERS == S.WORLD_MODEL_RENDERERS
    omni, nurec = AB.expand(
        [{"scenes": ["clipgt-a"], "renderer": "omnidreams"}, {"scenes": ["clipgt-a"], "drivers": ["alpamayo1_5"]}]
    )
    assert (omni["driver"], omni["renderer"], nurec["renderer"]) == (S.OMNIDREAMS_DRIVER, "omnidreams", "nurec")
    assert S.validate_params("alpasim", AB.launch_env(omni))["RENDERER"] == "omnidreams"  # what the launch checks
    monkeypatch.setenv("RENDERER", "omnidreams")  # never from the operator's shell
    assert "RENDERER" not in batch_launch_env(AB, nurec, tmp_path, monkeypatch)
    assert batch_launch_env(AB, omni, tmp_path, monkeypatch)["RENDERER"] == "omnidreams"
    for item in (
        {"drivers": ["alpamayo1_5_1cam"]},
        {"scenes": ["suite:public_2604"]},
        {"traffic": "catk"},
        {"types": "g7e.4xlarge"},
        # a scene from your drives with its start (D28)
        {"scenes": ["nurec:01mcc5rm000000000000000018"], "start_us": 1680271},
    ):
        assert AB.expand([{"scenes": ["clipgt-a"], "renderer": "omnidreams", **item}])
    for item, err in (
        ({"drivers": ["alpamayo1_5"]}, "vavam or alpamayo1_5_1cam"),
        ({"scenes": ["suite:public_2601"]}, "SUITE=public_2601"),
        ({"harmonizer": True}, "HARMONIZER=1"),
        ({"wiz_extra": "+cameras=4cam_1080"}, "drop WIZ_EXTRA"),
        ({"length_s": 10}, "length_s is for nurec items"),
        ({"start_us": 4000000}, "start_us is for nurec items"),
        # NVIDIA scenes beside a scene from your drives: the start goes with the item's own scenes only
        (
            {"scenes": ["clipgt-a", "nurec:01mcc5rm000000000000000018"], "start_us": 1680271},
            "put the NVIDIA scenes in an item of their own",
        ),
        ({"wiz_extra": "++runtime.simulation_config.start_time_offset_us=4000000"}, "the rollout start"),
        ({"renderer": "recorded"}, "renderer must be"),
        ({"id": "s1", "rollouts": 1}, "a library scenario renders with nurec"),
    ):
        with pytest.raises(ValueError, match=err):
            AB.expand([{"scenes": ["clipgt-a"], "renderer": "omnidreams", **item}])
    # --alpagym-run reaches every launch from the shell: the plan refuses it for a world-model item
    monkeypatch.setenv("ALPAGYM_RUN", "01mcc5rm00000000000000001b")
    with pytest.raises(ValueError, match=r"takes no ALPAGYM_RUN: AlpaGym weights"):
        AB.expand([{"scenes": ["clipgt-a"], "renderer": "omnidreams"}])
    assert batch_launch_env(AB, nurec, tmp_path, monkeypatch)["ALPAGYM_RUN"] == "01mcc5rm00000000000000001b"
    monkeypatch.delenv("ALPAGYM_RUN")
    AB.print_plan([omni, nurec], None, Path("batch.yaml"))
    out = capsys.readouterr()
    plan = out.out
    assert "renderer=omnidreams" in plan and "renderer omnidreams: 1 launch(es)" in plan and AB.WORLD_MODEL_FILE in plan
    assert "tested type" not in out.err  # vavam: no warning
    # alpamayo1_5_1cam: the plan warns once, as the runner does (D8)
    (alp,) = AB.expand([{"scenes": ["clipgt-a"], "renderer": "omnidreams", "drivers": ["alpamayo1_5_1cam"]}])
    AB.print_plan([alp, alp, nurec], None, Path("batch.yaml"))
    warned = [line for line in capsys.readouterr().err.splitlines() if "tested type" in line]
    assert len(warned) == 1 and "DRIVER=alpamayo1_5_1cam" in warned[0] and "g6e.12xlarge, with NuRec" in warned[0]
    assert "as a test (the default is DRIVER=vavam)" in warned[0], warned
    results = [
        {
            **r,
            "status": "OK",
            "instance": f"i-{n}",
            "metrics": {"KPI": kpi},
            "per_rollout": [{"error": None, "metrics": {"KPI": kpi}}],
        }
        for n, (r, kpi) in enumerate(((omni, 0.9), (nurec, 0.5)))
    ]
    summary_csv, md = AB.write_reports(results, tmp_path, ["KPI"])
    assert [(r["renderer"], r["KPI"]) for r in csv.DictReader(summary_csv.open())] == [("nurec", "0.500")]
    world = tmp_path / AB.WORLD_MODEL_FILE
    assert [(r["renderer"], r["KPI"]) for r in csv.DictReader(world.open())] == [("omnidreams", "0.900")]
    assert {r["renderer"] for r in csv.DictReader((tmp_path / "stats.csv").open())} == {"nurec"}
    main, world_md = md.read_text().split(f"## {AB.WORLD_MODEL_TITLE}")
    assert "| omnidreams |" not in main and "| omnidreams |" in world_md and "| nurec |" not in world_md
    assert len({line.count("|") for line in md.read_text().splitlines() if line.startswith("|")}) == 1
    assert AB.WORLD_MODEL_TITLE in (tmp_path / "report.html").read_text()
    world.unlink()
    AB.write_reports(results[1:], tmp_path, ["KPI"])
    assert not world.exists()  # a NuRec batch writes no world-model file


@pytest.mark.parametrize(
    "driver,types,warned",
    [
        ("alpamayo1_5_1cam", "g7e.4xlarge g7e.12xlarge", "g7e.4xlarge"),
        ("alpamayo1_5_1cam", "g7e.12xlarge", ""),
        ("vavam", "g7e.4xlarge", ""),
    ],
)
def test_the_batch_plan_warns_where_the_runner_stops_alpamayo_1_5_on_one_gpu(capsys, driver, types, warned):
    """The launch plan's warning (renderer_notes): the runner stops alpamayo1_5_1cam on one GPU after the start."""
    from pipeline_cli.lib import launch

    runs = AB.expand([{"scenes": ["clipgt-a"], "renderer": "omnidreams", "drivers": [driver], "types": types}])
    AB.print_plan([*runs, *runs], None, Path("batch.yaml"))
    err = [line for line in capsys.readouterr().err.splitlines() if "one GPU, where" in line]
    given = {"RENDERER": "omnidreams", "DRIVER": driver, "TYPES": types}
    notes = [line for line in launch.renderer_notes("alpasim", given) if "one GPU, where" in line]
    assert len(err) == len(notes) == (1 if warned else 0), (err, notes)
    if warned:
        assert err == [
            f"WARNING: {warned}: one GPU, where DRIVER={driver} stops after the start; drop types (for "
            f"{' '.join(S.OMNIDREAMS_ALPAMAYO_TYPES)}) or run the default DRIVER={S.OMNIDREAMS_DRIVER}"
        ]

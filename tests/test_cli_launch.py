"""T2: `launch <stage>` for every STAGES key of stacks/sfn_runner/stages.py, with a fake runner. The plan's DRY_RUN=1 is
in test_cli_safety.py."""

import hashlib
import json

import pytest
from click.testing import CliRunner

from pipeline_cli import cli
from pipeline_cli.commands import launch as launch_cmd
from pipeline_cli.core import repo
from pipeline_cli.lib import launch as lib

STAGES = repo.stages().STAGES


def _invoke(*args):
    r = CliRunner().invoke(cli.root, [*args, "--region", "us-east-2"])
    assert r.exit_code == 0, r.output


def _given(row):
    """A flag of `row` and the value it sends."""
    if row.kind == lib.ONOFF:
        return ["--no-" + row.flag[2:]], "0"
    value = row.choices[0] if row.kind == lib.CHOICE else "v"
    if row.env.endswith("_RUN") or row.env == "RESUME_FROM":  # a run reference takes a ULID run
        value = repo.layout().new_run_id(ms=1_800_000_000_000, rnd=7)
    return [row.flag, value], value


@pytest.mark.parametrize("stage", list(STAGES))
def test_every_stage_launches_through_pipeline_run(cli_calls, stage):
    spec = STAGES[stage]
    params = {p.name: p for p in cli.root.commands["launch"].commands[stage].params}
    for key in spec["env"]:
        if key not in lib.DERIVED and key not in lib.LAUNCHER_KEYS:
            assert params[key].opts == ["--" + key.lower().replace("_", "-")], key
    assert ("BACKEND" in params) == (len(spec["backends"]) > 1)
    assert {r.env for r in (*lib.LAUNCH_OPTIONS, *lib.STAGE_OPTIONS.get(stage, ()))} <= set(params)
    rows = {r.env: r for r in lib.stage_rows(stage)}
    key = next((k for k in spec["env"] if rows[k].kind == lib.ONOFF), spec["env"][0])
    words, value = _given(rows[key])
    _invoke("launch", stage, *words, "--yes")
    # WAIT=0: the CLI follows the execution only with --wait (lib.follow)
    assert (cli_calls[-1]["argv"], cli_calls[-1]["options"]) == (
        ["bin/pipeline-run.sh", "stage", stage],
        {key: value, "WAIT": "0"},
    )


def test_launch_transfer_model_sends_transfer_model(cli_calls):
    """bin/pipeline-run.sh runs the model's stage (tests/test_cosmos3_transfer.py)."""
    _invoke("launch", "transfer", "--model", "cosmos3", "--clips", "s3://b/clips/a.mp4")
    assert (cli_calls[-1]["argv"], cli_calls[-1]["options"]) == (
        ["bin/pipeline-run.sh", "stage", "transfer"],
        {"TRANSFER_MODEL": "cosmos3", "CLIPS": "s3://b/clips/a.mp4", "DRY_RUN": "1"},
    )


def test_a_run_reference_reaches_the_launcher_as_its_run_id(cli_calls):
    """A run ID, <stage>/<run-id> or a run URI becomes the bare lower-case ID that the Lambda and runners take."""
    layout = repo.layout()
    rid = layout.new_run_id(ms=1_800_000_000_000, rnd=5)
    for words in (("alpasim", "--nurec-run", f"transfer/{rid}"), ("cosmos3-wsm", "--scenario-run", f"nurec/{rid}")):
        r = CliRunner().invoke(cli.root, ["launch", *words, "--region", "us-east-2"])
        assert r.exit_code == 1 and words[1] in r.output and f"not of {words[1][2:-4]}" in r.output, r.output
    assert cli_calls == []
    for ref in (rid.upper(), f"nurec/{rid}", f"s3://b/{layout.run_prefix('nurec', rid)}"):
        _invoke("launch", "alpasim", "--nurec-run", ref)
        assert cli_calls[-1]["options"]["NUREC_RUN"] == rid, ref
    for words, key in (
        (("launch", "nurec", "--resume-from", f"nurec/{rid}"), "RESUME_FROM"),
        (("launch", "cosmos3-auto", "--wsm-run", f"cosmos3/{rid}"), "WSM_RUN"),
        (("launch", "transfer", "--scenario-run", f"scenario/{rid}"), "SCENARIO_RUN"),  # a pai scenario preview
        (("launch", "cosmos3-wsm", "--scenario-run", f"s3://b/{layout.run_prefix('scenario', rid)}"), "SCENARIO_RUN"),
        (("pipeline", "improve", "--nurec-run", f"nurec/{rid}"), "NUREC_RUN"),
        (("pipeline", "run", "--search-run", f"search-query/{rid}"), "SEARCH_RUN"),
    ):
        _invoke(*words)
        assert cli_calls[-1]["options"][key] == rid, words


def test_an_alpamayo_resume_names_a_run_of_its_bench(cli_calls):
    """The run ID is of the bench's own stage (2sft: alpamayo2super). No --alpamayo-version is refused."""
    layout = repo.layout()
    rid = layout.new_run_id(ms=1_800_000_000_000, rnd=5)
    base = ("launch", "alpamayo-bench", "--alpamayo-save-steps", "10")
    for version, ref in (
        ("1.5", f"s3://b/{layout.run_prefix('alpamayo15', rid)}"),
        ("2sft", f"alpamayo2super/{rid}"),
        ("2edgesft", rid.upper()),
    ):
        _invoke(*base, "--alpamayo-version", version, "--resume-from", ref)
        assert cli_calls[-1]["argv"] == ["bin/launch-alpamayo.sh"] and cli_calls[-1]["options"]["RESUME_FROM"] == rid
    for words, why in (
        (("--alpamayo-version", "1.5", "--resume-from", f"alpamayo1/{rid}"), "not of alpamayo15"),
        (("--resume-from", rid), "give --alpamayo-version"),
    ):
        r = CliRunner().invoke(cli.root, [*base, *words, "--region", "us-east-2"])
        assert r.exit_code == 1 and why in r.output, r.output
    assert len(cli_calls) == 3


@pytest.mark.parametrize(
    "words",
    [
        ("alpagym",),
        ("alpamayo-bench",),  # code/config/alpamayo_job.env: alpamayo15_bench.sh after a deploy
        ("alpamayo-bench", "--alpamayo-version", "1"),
        ("alpamayo-bench", "--alpamayo-version", "1.5"),
        ("alpamayo-export",),
    ],
)
def test_a_launch_of_alpamayo_1_or_1_5_states_the_licence_and_no_card_warning(cli_calls, words):
    """Alpamayo (1) or (1.5): the plan prints no model-card warning, and the help states the weights' licence."""
    r = CliRunner().invoke(cli.root, ["launch", *words, "--region", "us-east-2"])
    assert r.exit_code == 0 and len(cli_calls) == 1, r.output
    assert "commercial" not in r.output, r.output
    usage = "".join(CliRunner().invoke(cli.root, ["launch", words[0], "--help"]).output.split())  # Click wraps at "-"
    assert "weightsOpenMDW-1.1" in usage and "commercial" not in usage, usage


@pytest.mark.parametrize(
    "stage,names",
    [
        ("alpasim", "research-only"),
        ("alpagym", "OpenMDW-1.1"),
        ("alpamayo-export", "OpenMDW-1.1"),
        ("alpamayo-bench", "OpenMDW-1.1"),
        ("autolabel-train", "NVIDIA Autonomous Vehicle Dataset License"),  # its default lists are PhysicalAI-AV clips
        ("rollout-judge", "NVIDIA Open Model License"),
    ],
)
def test_the_help_of_a_launch_prints_its_licence_note(stage, names):
    """Click wraps the help after a hyphen too, so the comparison ignores whitespace."""
    usage = CliRunner().invoke(cli.root, ["launch", stage, "--help"])
    assert usage.exit_code == 0, usage.output
    note = launch_cmd.LICENCE[stage]
    assert names in note and "".join(note.split()) in "".join(usage.output.split()), usage.output


@pytest.mark.parametrize(
    "words,refusal",
    [
        # bin/run-gpu.sh never reads WAIT
        (("--orch", "ec2", "--no-wait"), "--no-wait is for a Step Functions run"),
        (("--orch", "auto", "--no-wait"), None),
    ],
)
def test_an_option_the_launcher_would_ignore_is_refused_before_any_process(cli_calls, words, refusal):
    r = CliRunner().invoke(cli.root, ["launch", "nurec", *words, "--region", "us-east-2"])
    if refusal is None:
        assert r.exit_code == 0 and cli_calls[-1]["options"]["WAIT"] == "0", r.output
    else:
        assert r.exit_code == 1 and refusal in r.output and cli_calls == [], r.output


def test_the_plan_prints_the_guard_of_the_stage_and_its_source(cli_calls, tmp_path, monkeypatch):
    toml = tmp_path / "pai.toml"
    monkeypatch.setenv("PAI_CONFIG", str(toml))
    monkeypatch.setenv("PAI_CDK_JSON", str(tmp_path / "cdk.json"))
    lines = []
    for text in ("", "[stages.nurec]\nguard_min = 400\n"):
        toml.write_text(text)
        r = CliRunner().invoke(cli.root, ["launch", "nurec", "--region", "us-east-2"])
        assert r.exit_code == 0, r.output
        lines.append(next(line for line in r.stderr.splitlines() if line.startswith("billing guard:")))
    assert lines[0].startswith("billing guard: 320 min (the default; [stages.nurec] guard_min of pai.toml changes it)")
    assert lines[1].startswith("billing guard: 400 min (pai.toml [stages.nurec] guard_min; the default is 320)")
    assert f"The runner adds {repo.stages().NUREC_QUALITY_MIN} min for the quality phase" in lines[0], lines[0]
    assert cli_calls[-1]["options"] == {"DRY_RUN": "1"}  # the guard goes as a setting, not an option


def test_a_bare_omnidreams_plan_names_its_defaults_pins_and_guardrail(cli_calls):
    """The plan adds what the launcher's dry run does not say. Alpamayo (1.5) gets a warning, never a refusal."""
    st, pins = repo.stages(), repo.load("stacks/pins.py").env()
    args = ["launch", "alpasim", "--renderer", "omnidreams", "--region", "us-east-2"]
    r = CliRunner().invoke(cli.root, args)
    assert r.exit_code == 0, r.output
    assert cli_calls[-1]["options"] == {"RENDERER": "omnidreams", "DRY_RUN": "1"}
    plan = r.stderr
    for pin in ("FLASHDREAMS_GRPC_REF", "OMNIDREAMS_HF_REV", "LIGHTX2V_HF_REV", "GUARDRAIL1_REV", "QWEN3GUARD_REV"):
        assert pins["PIN_" + pin][:12] in plan, pin
    assert f"driver     {st.OMNIDREAMS_DRIVER} (the default); --driver alpamayo1_5_1cam" in plan
    assert f"scenes     {st.OMNIDREAMS_SCENE} (the default" in plan
    assert f"instance   {' '.join(st.OMNIDREAMS_TYPES)} (the default):" in plan
    assert "backend    ec2 (the default)" in plan and f"{st.OMNIDREAMS_GUARD_EXTRA_MIN} min" in plan
    assert "guardrail  Cosmos Guardrail (" in plan and "nvidia/Cosmos-Guardrail1@" in plan
    assert "Built on NVIDIA Cosmos" in plan and "NuRec stays the renderer" in plan
    assert "tested type" not in plan  # the default driver has no Alpamayo (1.5) warning
    assert "steps      " not in plan
    r = CliRunner().invoke(cli.root, [*args, "--keep-steps"])
    assert r.exit_code == 0 and cli_calls[-1]["options"]["KEEP_STEPS"] == "1", r.output
    assert "steps      --keep-steps keeps the generated frames in the run folder only" in r.stderr, r.stderr
    given = ["--driver", "alpamayo1_5_1cam", "--suite", "public_2604", "--types", "g7e.12xlarge"]
    r = CliRunner().invoke(cli.root, [*args, *given])
    assert r.exit_code == 0 and cli_calls[-1]["options"]["DRIVER"] == "alpamayo1_5_1cam", r.output
    for line in (
        "driver     alpamayo1_5_1cam; --driver vavam",
        "scenes     the suite public_2604 (a whole suite does not fit one launch: --wiz-extra "
        "scenes.limit_to_first_n=<n> runs its first n scenes)",
        "instance   g7e.12xlarge:",
        # its tested type (stages.py DRIVER_TYPES) is not a g7e type
        "warning    --driver alpamayo1_5_1cam runs on its tested type, g6e.12xlarge, with NuRec",
        "as a test (the default is --driver vavam)",
    ):
        assert line in r.stderr, r.stderr
    r = CliRunner().invoke(cli.root, [*args, *given, "--wiz-extra", "scenes.limit_to_first_n=3"])
    assert r.exit_code == 0 and "does not fit one launch" not in r.stderr, r.output
    n = len(cli_calls)
    r = CliRunner().invoke(cli.root, [*args, "--backend", "batch"])
    assert r.exit_code == 1 and "--backend ec2 (the default) only" in r.output and "IMDS" in r.output, r.output
    assert len(cli_calls) == n
    r = CliRunner().invoke(cli.root, [*args[:2], *args[4:]])
    assert r.exit_code == 0 and "Cosmos-Guardrail1" not in r.stderr, r.output
    CliRunner().invoke(cli.root, [*args, "--yes"])
    assert cli_calls[-1]["options"] == {"RENDERER": "omnidreams", "WAIT": "0"}


def test_an_alpamayo_2_edge_omnidreams_plan_shares_the_gpu_and_adds_both_set_ups(cli_calls):
    """Its tested types include g7e types, so no warning (D35 of generative-simulation.md)."""
    st = repo.stages()
    args = ["launch", "alpasim", "--renderer", "omnidreams", "--driver", "alpamayo2_edge_1cam", "--region", "us-east-2"]
    r = CliRunner().invoke(cli.root, args)
    assert r.exit_code == 0, r.output
    assert cli_calls[-1]["options"] == {"RENDERER": "omnidreams", "DRIVER": "alpamayo2_edge_1cam", "DRY_RUN": "1"}
    assert "driver     alpamayo2_edge_1cam; --driver vavam or alpamayo1_5_1cam are the other choices" in r.stderr
    line = next(x for x in r.stderr.splitlines() if x.startswith("instance   "))
    assert line.startswith(f"instance   {' '.join(st.OMNIDREAMS_TYPES)} (the default):"), line
    minutes = st.A2E_GUARD_EXTRA_MIN + st.OMNIDREAMS_GUARD_EXTRA_MIN
    assert f"adds {minutes} min to its billing guard" in line and "the driver's venv and weights" in line, line
    assert "tested type" not in r.stderr and "warning    " not in r.stderr, r.stderr


def test_a_route_b_plan_names_the_default_renderer_and_how_the_runner_builds_the_scene(cli_calls):
    """`--transfer-auto-run` goes alone: the launchers read the renderer back from the checked params (D49)."""
    rid = repo.layout().new_run_id(ms=1_800_000_000_000, rnd=5)
    args = ["launch", "alpasim", "--transfer-auto-run", f"cosmos3/{rid}", "--driver", "alpamayo2_edge_1cam"]
    r = CliRunner().invoke(cli.root, [*args, "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    assert cli_calls[-1]["options"] == {"TRANSFER_AUTO_RUN": rid, "DRIVER": "alpamayo2_edge_1cam", "DRY_RUN": "1"}
    assert "renderer   sim-auto: Cosmos 3 (Nano Sim-Auto)" in r.stderr, r.stderr
    assert "(the default with --transfer-auto-run)" in r.stderr, r.stderr
    assert f"scenes     the scene of Cosmos 3 (Nano Transfer-Auto) run {rid} (route b:" in r.stderr, r.stderr
    assert "map        the map.xodr of its preview run" in r.stderr and "start      " in r.stderr, r.stderr
    n = len(cli_calls)
    r = CliRunner().invoke(
        cli.root, ["launch", "alpasim", "--transfer-auto-run", f"nurec/{rid}", "--region", "us-east-2"]
    )
    assert r.exit_code == 1 and "not of cosmos3" in r.output and len(cli_calls) == n, r.output


def test_an_alpamayo_1_5_omnidreams_plan_names_its_own_gpu(cli_calls):
    """The renderer and Alpamayo (1.5) need 96 GB before the guardrail models. The launcher gets no TYPES:
    bin/run-gpu.sh picks the same (tests/test_orchestration_backends.py)."""
    st = repo.stages()
    args = ["launch", "alpasim", "--renderer", "omnidreams", "--driver", "alpamayo1_5_1cam", "--region", "us-east-2"]
    r = CliRunner().invoke(cli.root, args)
    assert r.exit_code == 0, r.output
    assert cli_calls[-1]["options"] == {"RENDERER": "omnidreams", "DRIVER": "alpamayo1_5_1cam", "DRY_RUN": "1"}
    types = st.instance_types("alpasim", {"RENDERER": "omnidreams", "DRIVER": "alpamayo1_5_1cam"})
    assert types == st.OMNIDREAMS_ALPAMAYO_TYPES == ["g7e.12xlarge"]
    line = next(x for x in r.stderr.splitlines() if x.startswith("instance   "))
    assert line.startswith("instance   g7e.12xlarge (the default for --driver alpamayo1_5_1cam):"), line
    assert "gets its own GPU" in line and "one GPU, or GPUs under 80 GB, stop the run after the start" in line, line
    assert "(drop --types for g7e.12xlarge, or run the default --driver vavam)" in line, line
    assert "one GPU, where" not in r.stderr, r.stderr
    # an operator's one-GPU type passes with a warning
    r = CliRunner().invoke(cli.root, [*args, "--types", "g7e.4xlarge", "--types", "g7e.12xlarge"])
    assert r.exit_code == 0 and cli_calls[-1]["options"]["TYPES"] == "g7e.4xlarge g7e.12xlarge", r.output
    warning = next(x for x in r.stderr.splitlines() if x.startswith("warning    g7e."))
    assert warning.startswith("warning    g7e.4xlarge: one GPU, where --driver alpamayo1_5_1cam stops"), warning
    assert "--types (for g7e.12xlarge)" in warning and "--driver vavam" in warning, warning
    # VaVAM shares one GPU with the renderer
    r = CliRunner().invoke(cli.root, [*args[:4], *args[6:], "--types", "g7e.4xlarge"])
    assert r.exit_code == 0 and "DRIVER" not in cli_calls[-1]["options"] and "one GPU, where" not in r.stderr, r.output


PRESET = {"prompt": "Night, wet road, street lights.", "edge": {"control_weight": 0.8}}
CLIP = "s3://b/clips/a.mp4"


def _preset(folder, name, doc=PRESET):
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{name}.json"
    p.write_text(json.dumps(doc))
    return p


def test_a_preset_file_reaches_the_launcher_and_the_plan_prints_its_sha256_and_spec(cli_calls, tmp_path):
    """bin/pipeline-run.sh sets PRESET_FILES itself: no option sends that key."""
    mine, rain = _preset(tmp_path, "my_night"), _preset(tmp_path / "b", "my_rain", {**PRESET, "guidance": 2})
    base = ["launch", "transfer", "--clips", CLIP, "--preset", "real2real_snow", "--region", "us-east-2"]
    r = CliRunner().invoke(cli.root, [*base, "--preset-file", str(mine), "--preset-file", str(rain), "--guidance", "5"])
    assert r.exit_code == 0, r.output
    assert cli_calls[-1]["argv"] == ["bin/pipeline-run.sh", "stage", "transfer"]
    assert cli_calls[-1]["options"] == {
        "CLIPS": CLIP,
        "PRESET": "real2real_snow",
        "PRESET_FILE": f"{mine} {rain}",
        "GUIDANCE": "5",
        "DRY_RUN": "1",
    }
    sha = hashlib.sha256(mine.read_bytes()).hexdigest()
    assert f"preset-file my_night  sha256 {sha}  {mine}" in r.output, r.output
    assert '"name": "<clip>_my_rain"' in r.output and '"guidance": 5' in r.output and '"guidance": 2' not in r.output
    # --ncore-control lidar: the LiDAR depth video is the only control
    ncore = ["--input", "ncore", "--clip-id", "0123abcd-0000-4000-8000-000000000000", "--ncore-control", "lidar"]
    r = CliRunner().invoke(
        cli.root, ["launch", "transfer", "--preset-file", str(mine), *ncore, "--region", "us-east-2"]
    )
    assert r.exit_code == 0, r.output
    lines = r.output.splitlines()
    at = next(i for i, x in enumerate(lines) if x.startswith("preset-file my_night "))
    spec = json.loads("\n".join(lines[at + 1 : lines.index("  }", at) + 1]))
    assert "edge" not in spec and spec["depth"] == {
        "control_weight": 0.8,
        "control_path": "<the LiDAR depth video of the input>",
    }, spec
    assert "--preset-files" not in CliRunner().invoke(cli.root, ["launch", "transfer", "--help"]).output
    rows = lib.stage_rows("transfer")
    assert lib.words(
        rows, {"PRESET": "real2real_snow,mine", "PRESET_FILES": f"mine={sha}", "PRESET_FILE": "/a /b"}
    ) == [
        "--preset",
        "real2real_snow,mine",
        "--preset-file",
        "/a",
        "--preset-file",
        "/b",
    ]


@pytest.mark.parametrize(
    "case,refusal",
    [
        ("cosmos3", "a preset file is a Cosmos (Transfer 2.5) preset"),
        ("fanout", "--clips-prefix runs deployed presets only"),
        ("stem", "a preset file is <name>.json"),
        ("reserved", "a preset file is <name>.json"),
        ("twice", "a second preset file named my_night"),
        ("preset", "my_night is also a --preset name"),
        ("shared", "real2real_snow is the name of a shared preset"),
        ("five", "1 to 4 preset files"),
        ("invalid", "prompt is required"),
        ("blank", "a path with a space"),
    ],
)
def test_a_preset_file_is_refused_before_any_process(cli_calls, tmp_path, case, refusal):
    """scripts/transfer_spec.py check_preset_files runs in the CLI's process on the plan and the start."""
    mine = _preset(tmp_path, "my_night")
    words = {
        "cosmos3": ["--model", "cosmos3", "--preset-file", mine],
        "fanout": ["--clips-prefix", "clips/d1/front", "--preset-file", mine],
        "stem": ["--preset-file", _preset(tmp_path, "My-Night")],
        "reserved": ["--preset-file", _preset(tmp_path, "mv")],
        "twice": ["--preset-file", mine, "--preset-file", _preset(tmp_path / "b", "my_night")],
        "preset": ["--preset", "real2real_snow,my_night", "--preset-file", mine],
        "shared": ["--preset-file", _preset(tmp_path, "real2real_snow")],
        "five": [w for i in range(5) for w in ("--preset-file", _preset(tmp_path, f"p{i}"))],
        "invalid": ["--preset-file", _preset(tmp_path, "no_prompt", {"edge": {}})],
        "blank": ["--preset-file", _preset(tmp_path / "my folder", "my_night")],
    }[case]
    clips = [] if case == "fanout" else ["--clips", CLIP]
    for yes in ([], ["--yes"]):
        r = CliRunner().invoke(
            cli.root, ["launch", "transfer", *clips, *map(str, words), *yes, "--region", "us-east-2"]
        )
        assert r.exit_code != 0 and refusal in "".join(r.output.split("\n")), r.output
    assert cli_calls == []
    with pytest.raises(lib.Refused, match="PRESET_FILES: only the launcher sets it"):
        lib.stage_request("transfer", {"CLIPS": CLIP, "PRESET_FILES": f"my_night={'a' * 64}"})


def test_an_unknown_preset_name_is_refused_before_any_process(cli_calls, tmp_path):
    """The Lambda's Validate would fail the start on it; a name of a --preset-file still passes."""
    base = ["launch", "transfer", "--clips", CLIP, "--region", "us-east-2"]
    r = CliRunner().invoke(cli.root, [*base, "--preset", "real2real_rain,rain"])
    assert r.exit_code != 0 and "unknown preset rain" in r.output and "launch presets transfer" in r.output, r.output
    assert "start it:" not in r.output and cli_calls == []
    r = CliRunner().invoke(
        cli.root, [*base, "--preset", "real2real_rain", "--preset-file", str(_preset(tmp_path, "mine"))]
    )
    assert r.exit_code == 0, r.output
    assert cli_calls[-1]["options"]["PRESET"] == "real2real_rain"

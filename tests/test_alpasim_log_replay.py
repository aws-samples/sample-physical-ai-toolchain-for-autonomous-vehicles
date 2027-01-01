"""Log replay (EGO=logged) and logged camera frames (RENDERER=recorded): scripts/log_replay.sh and
scripts/recorded_frames.py (docs/design/safety-evidence.md D3, D4)."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import cfn
from helpers import ALPASIM_PIN, alpasim_clone, load_module, run_bash
from stacks import pins
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
RF = load_module("recorded_frames", ROOT / "scripts/recorded_frames.py")
HELPER = ROOT / "scripts/log_replay.sh"
RUNNER = ROOT / "scripts/run_alpasim.sh"


def _sh(fn: str, env: dict) -> subprocess.CompletedProcess:
    return run_bash(
        'set -u; . "$1"; "$2"',
        HELPER,
        fn,
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": "/usr/bin:/bin", **env},
    )


def _array(fn: str, name: str, env: dict) -> list[str]:
    """The array `name` after `fn`, by an indirect expansion: bash 3.2 has no nameref."""
    r = run_bash(
        'set -u; . "$1"; "$2"; set +u; ref="$3[@]"; items=("${!ref}"); printf "%s\\n" "${#items[@]}" "${items[@]}"',
        HELPER,
        fn,
        name,
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": "/usr/bin:/bin", **env},
    )
    assert r.returncode == 0, r.stderr
    n, *items = r.stdout.splitlines()
    assert int(n) == len(items), r.stdout
    return items


def test_log_replay_overrides_come_after_wiz_extra():
    """The overrides follow WIZ_EXTRA, so an operator override cannot undo what run.json records."""
    assert _array("log_replay_wizard_args", "LOG_REPLAY_ARGS", {"EGO": "logged"}) == [
        "++runtime.endpoints.physics.skip=true",
        "++runtime.endpoints.trafficsim.skip=true",
        "++runtime.endpoints.controller.skip=true",
        "++runtime.simulation_config.physics_update_mode=NONE",
        "++runtime.simulation_config.force_gt_duration_us=2000000000",  # below 2**31: an int32 field
        "++runtime.simulation_config.skip_driver_during_force_gt=false",
        "++eval.aggregation_modifiers.remove_preengagement_timesteps=false",
    ]
    assert _array("log_replay_wizard_args", "LOG_REPLAY_ARGS", {"EGO": "closed"}) == []
    text = RUNNER.read_text()
    wiz_extra = text.index('IFS=\';\' read -ra WX <<< "$WIZ_EXTRA"; WIZ_ARGS+=("${WX[@]}")')
    assert wiz_extra < text.index('WIZ_ARGS+=("${LOG_REPLAY_ARGS[@]}")') < text.index('phase "wizard: ${WIZ_ARGS[*]}')
    assert text.index("log_replay_validate || exit 1") < text.index('phase "setup: deps + clone"')  # before billed work


def _class_fields(source: str, name: str) -> set[str]:
    body = re.search(rf"^class {name}\b.*?:\n(.*?)(?=^\S)", source, re.S | re.M).group(1)
    return set(re.findall(r"^    ([a-z_]+): ", body, re.M))


def test_log_replay_keys_are_the_pinned_alpasim_configs():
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

    config = show("src/runtime/alpasim_runtime/config.py")
    assert {"physics", "trafficsim", "controller"} <= _class_fields(config, "UserEndpointConfig")
    assert "skip" in _class_fields(config, "SingleUserEndpointConfig")
    assert {"physics_update_mode", "force_gt_duration_us", "skip_driver_during_force_gt"} <= _class_fields(
        config, "SimulationConfig"
    )
    assert re.search(r"^class PhysicsUpdateMode\(Enum\):\n    NONE = ", config, re.M)
    assert "remove_preengagement_timesteps" in _class_fields(
        show("src/eval/src/eval/schema.py"), "MetricAggregationModifiersConfig"
    )


# --- the ego history of the drivers that check it (alpasim-0fceec9e-logged-history.patch) ----------------------------
NUREC_RUN = "01mcc5rm0000000000000000j4"
SCENE_UUID = "0a1b2c3d-0000-4000-8000-000000000001"  # a made-up scene catalogue UUID
PATCHES = ROOT / "scripts/patches"
HISTORY_PATCH = PATCHES / Path(S.LOGGED_HISTORY_RUNNER_SCRIPT).name
# the only names that the patch adds: the setting, the field and the helper
HISTORY_NAMES = {"ego_history_us", "recorded_ego_history", "_recorded_ego_history"}


def _start(env: dict) -> str:
    """START_OFFSET_US|SCENE_START_US after the helper's log_replay_start."""
    r = run_bash(
        'set -u; . "$1"; log_replay_start >&2; printf "%s|%s" "${START_OFFSET_US:-}" "${SCENE_START_US:-}"',
        HELPER,
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": "/usr/bin:/bin", **env},
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_the_drivers_that_check_their_history_get_it_and_a_start_on_the_logged_path():
    base = _array("log_replay_wizard_args", "LOG_REPLAY_ARGS", {"EGO": "logged"})
    for driver in S.LOGGED_HISTORY_DRIVERS:
        assert _array("log_replay_wizard_args", "LOG_REPLAY_ARGS", {"EGO": "logged", "DRIVER": driver}) == [
            *base,
            f"++runtime.simulation_config.ego_history_us={S.LOGGED_HISTORY_US}",
        ]
    for driver in ("vavam", "alpamayo2_edge_1cam"):
        assert _array("log_replay_wizard_args", "LOG_REPLAY_ARGS", {"EGO": "logged", "DRIVER": driver}) == base
    own = {"EGO": "logged", "DRIVER": "alpamayo1_5_1cam", "NUREC_RUN": NUREC_RUN}
    us = S.LOGGED_HISTORY_US
    assert _start(own) == _start({**own, "START_OFFSET_US": "0"}) == f"{us}|"
    assert _start({**own, "START_OFFSET_US": "900000"}) == "900000|"
    assert _start({"EGO": "logged", "DRIVER": "alpamayo1_5", "SCENE_IDS": "a", "SCENE_UUID": SCENE_UUID}) == f"|{us}"
    for other in ({**own, "DRIVER": "vavam"}, {**own, "DRIVER": "alpamayo2_edge_1cam"}, {**own, "EGO": "closed"}):
        assert _start(other) == "|", other
    text = RUNNER.read_text()
    assert text.index("  log_replay_start\n") < text.index('run_record param start_offset_us "$START_OFFSET_US"')
    from pipeline_cli.lib import launch

    assert launch.logged_start_note("alpasim", own) == [
        f"start: START_OFFSET_US={us} (the rollout starts {us} us after the recording's first pose, so that "
        "DRIVER=alpamayo1_5_1cam gets 1.5 s of recorded ego poses before its first plan; run.json "
        "params.start_offset_us)"
    ]
    assert launch.logged_start_note("alpasim", {**own, "START_OFFSET_US": "900000"}) == []
    assert launch.logged_start_note("alpasim", {**own, "DRIVER": "vavam"}) == []


def _pinned_files(dest: Path, *patches: Path) -> Path:
    """The files that the patches change, at the pin, patched in order outside the clone."""
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")
    dest.mkdir(parents=True)
    env = {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0", "GIT_CEILING_DIRECTORIES": str(dest)}
    for f in sorted({f for p in patches for f in re.findall(r"^diff --git a/(\S+) b/", p.read_text(), re.M)}):
        r = subprocess.run(["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{f}"], capture_output=True, env=env)
        if r.returncode == 0:  # else a file that a patch adds
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            (dest / f).write_bytes(r.stdout)
        elif re.search(rb"promisor|lazy fetch|could not fetch", r.stderr, re.I):
            pytest.skip(f"{clone} is a partial clone without the blobs of {ALPASIM_PIN[:12]}")
    for p in patches:
        r = subprocess.run(["git", "apply", str(p)], cwd=dest, env=env, capture_output=True, text=True)
        assert r.returncode == 0, (p.name, r.stderr)
    return dest


def _mentions(node: ast.AST) -> bool:
    return any(
        (isinstance(n, ast.Name) and n.id in HISTORY_NAMES)
        or (isinstance(n, ast.Attribute) and n.attr in HISTORY_NAMES)
        or (isinstance(n, ast.keyword) and n.arg in HISTORY_NAMES)
        for n in ast.walk(node)
    )


class _WithoutHistory(ast.NodeTransformer):
    """Drop each statement or keyword that names one of HISTORY_NAMES."""

    def generic_visit(self, node):
        super().generic_visit(node)
        for name in ("body", "orelse", "finalbody"):
            stmts = getattr(node, name, None)
            if isinstance(stmts, list):
                setattr(node, name, [s for s in stmts if not self._added(s)])
        if isinstance(node, ast.Call):
            node.keywords = [k for k in node.keywords if k.arg not in HISTORY_NAMES]
        return node

    @staticmethod
    def _added(s: ast.stmt) -> bool:
        if isinstance(s, ast.FunctionDef):
            return s.name in HISTORY_NAMES
        if isinstance(s, ast.If):
            return _mentions(s.test)
        return isinstance(s, (ast.Assign, ast.AnnAssign)) and _mentions(s)


def test_the_logged_history_patch_changes_nothing_while_ego_history_us_is_0(tmp_path):
    """It applies after the scene-edit patch (the order of scene_edit_tree). Without the names it adds, each file is
    the same code as before."""
    scene_edit = PATCHES / "alpasim-0fceec9e-scene-edit.patch"
    base = _pinned_files(tmp_path / "base", scene_edit)
    patched = _pinned_files(tmp_path / "patched", scene_edit, HISTORY_PATCH)
    text = HISTORY_PATCH.read_text()
    files = re.findall(r"^diff --git a/(\S+) b/", text, re.M)
    runtime = "src/runtime/alpasim_runtime/"
    assert files == [runtime + "config.py", runtime + "event_loop.py", runtime + "unbound_rollout.py"]
    assert not re.search(r"^-(?!--)", text, re.M), "the patch removes a line"
    added = {}
    for f in files:
        block = text.split(f"diff --git a/{f} ", 1)[1].split("\ndiff --git ", 1)[0]
        assert "modified by amazon" in block.lower(), f  # Apache-2.0 section 4(b)
        tree = ast.parse((patched / f).read_text())
        added[f] = [n for n in ast.walk(tree) if isinstance(n, (ast.If, ast.Assign, ast.AnnAssign)) and _mentions(n)]
        stripped = _WithoutHistory().visit(tree)
        assert ast.dump(stripped) == ast.dump(ast.parse((base / f).read_text())), f
    (setting,) = added[runtime + "config.py"]
    assert ast.unparse(setting) == "ego_history_us: int = 0"
    (field,) = [n for n in added[runtime + "unbound_rollout.py"] if isinstance(n, ast.AnnAssign)]
    assert ast.unparse(field) == "recorded_ego_history: Trajectory | None = None"
    (seed,) = [n for n in added[runtime + "unbound_rollout.py"] if isinstance(n, ast.Assign)]
    assert isinstance(seed.value, ast.IfExp) and ast.unparse(seed.value.orelse) == "None"
    assert ast.unparse(seed.value.test) == "simulation_config.ego_history_us > 0 and fork_ego_history is None"
    (guard,) = [n for n in added[runtime + "event_loop.py"] if isinstance(n, ast.If)]
    assert ast.unparse(guard.test) == "unbound.recorded_ego_history is not None"


def test_the_runner_applies_the_history_patch_on_the_logged_path_of_those_drivers_only():
    text = RUNNER.read_text()
    assert 'if [ "$EGO" = logged ] && logged_history_min "$DRIVER" >/dev/null; then LOGGED_HISTORY=1; fi' in text
    assert '"$SE_PATCH" ${LH_PATCH[@]+"${LH_PATCH[@]}"}' in text
    assert text.index('if [ "$LOGGED_HISTORY" = 1 ]; then') < text.index('LH_PATCH=("/opt/$LOGGED_HISTORY_PATCH_NAME")')


# --- RENDERER=recorded (D4) ------------------------------------------------------------------------------------------
RECORDED = {"RENDERER": "recorded", "EGO": "logged", "DRIVER": "alpamayo1_5", "NUREC_RUN": "01mcc5rm0000000000000000j4"}
USDZ = "s3://gpu-bucket/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm0000000000000000j4/output/a/artifacts/last.usdz"
# the same scene in a layout-form run folder
USDZ_NEW = f"s3://gpu-bucket/{S.LAYOUT.run_prefix('nurec', S.LAYOUT.new_run_id(ms=1_700_000_000_000))}output/a/artifacts/last.usdz"


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"EGO": "closed"},
        {"EGO": "logged"},
        {"EGO": "logged", "TRAFFIC": "replay"},
        {"EGO": "logged", "TRAFFIC": "catk"},
        {"EGO": "closed", "TRAFFIC": "catk"},
        {"EGO": "logged", "TRAFFIC": "track_idm"},
        {"EGO": "open"},
        {"EGO": "Logged"},
        # a driver that needs ego history: the start must leave it 1.5 s of poses
        {"EGO": "logged", "DRIVER": "alpamayo1_5_1cam", "NUREC_RUN": NUREC_RUN},
        {"EGO": "logged", "DRIVER": "alpamayo1_5_1cam", "NUREC_RUN": NUREC_RUN, "START_OFFSET_US": "600000"},
        {"EGO": "logged", "DRIVER": "alpamayo1_5_1cam", "NUREC_RUN": NUREC_RUN, "START_OFFSET_US": "800000"},
        {"EGO": "logged", "DRIVER": "alpamayo1_5", "SCENE_IDS": "clipgt-a"},
        {"EGO": "logged", "DRIVER": "alpamayo1_5", "SCENE_IDS": "clipgt-a", "SCENE_UUID": SCENE_UUID},
        {
            "EGO": "logged",
            "DRIVER": "alpamayo2",
            "SCENE_IDS": "clipgt-a",
            "SCENE_UUID": SCENE_UUID,
            "SCENE_START_US": "1000000",
        },
        {"EGO": "logged", "DRIVER": "alpamayo2_edge_1cam", "SCENE_IDS": "clipgt-a"},
        # RENDERER=recorded: RECORDED with one change ("" unsets the key)
        *(
            {**RECORDED, **change}
            for change in (
                {},
                {"DRIVER": "alpamayo1"},
                {"NUREC_RUN": "", "SCENE_USDZ": USDZ},
                {"NUREC_RUN": "", "SCENE_USDZ": USDZ_NEW},
                {"NUREC_RUN": "", "SCENE_USDZ": USDZ_NEW.replace("stage=nurec", "stage=alpagym")},
                {"EGO": "closed"},
                {"DRIVER": "vavam"},
                {"DRIVER": "alpamayo2"},
                {"DRIVER": ""},
                {"NUREC_RUN": ""},
                {"NUREC_RUN": "", "SCENE_IDS": "clipgt-a"},
                {
                    "NUREC_RUN": "",
                    "SCENE_USDZ": USDZ.replace("output/a/artifacts/last.usdz", "repackaged/repackaged.usdz"),
                },
                {"NUREC_RUN": "", "SCENE_USDZ": USDZ.replace("stage=nurec", "stage=alpagym")},
                {"SCENE_EDIT": "1", "ASSET_SWAP": "4:12"},
                {"SCENE_EDIT": "1", "EXCLUDE_OBJECTS": "107"},
                {"SCENE_EDIT": "1", "NAV_TEXT": "Turn left in 40m"},
                {"HARMONIZER": "1"},
                {
                    "DRIVER_PLUGIN": "s3://gpu-bucket/models/alpasim/p/p-1.0-py3-none-any.whl",
                    "DRIVER_PLUGIN_SHA256": "a" * 64,
                },
                {"RENDERER": "fixer"},
                {"RENDERER": "nurec", "DRIVER": "vavam"},
            )
        ),
    ],
)
def test_the_runner_and_step_functions_accept_the_same_log_replays(env):
    """RENDERER=recorded needs EGO=logged, Alpamayo 1 or 1.5, a `launch nurec` scene, no scene edit or plugin."""
    env = {k: v for k, v in env.items() if v}
    try:
        S.validate_params("alpasim", env)
        sfn = True
    except S.InvalidInput:
        sfn = False
    r = _sh("log_replay_validate", env)
    assert (r.returncode == 0) == sfn, (env, r.stdout + r.stderr)


def test_the_runner_s_recorded_rules_are_copies_of_stages_py_s():
    text = HELPER.read_text()
    assert f'RECORDED_DRIVERS="{" ".join(S.RECORDED_DRIVERS)}"' in text
    pairs = " ".join(f"{d}:{us}" for d, us in S.LOGGED_HISTORY_DRIVERS.items())
    assert f'LOGGED_HISTORY_DRIVERS="{pairs}"' in text and f"LOGGED_HISTORY_US={S.LOGGED_HISTORY_US}\n" in text
    assert f"LOGGED_HISTORY_PATCH_NAME={Path(S.LOGGED_HISTORY_RUNNER_SCRIPT).name}\n" in text
    assert f"RECORDED_WIZ_EXTRA_RE='^({S.RECORDED_WIZ_EXTRA.pattern})$'" in text


@pytest.mark.parametrize(
    "wiz_extra,ok",
    [
        ("runtime.simulation_config.n_rollouts=2;eval.parse_unstructured_debug_info=false", True),
        ("", True),
        ("runtime.simulation_config.n_rollouts=2;++runtime.simulation_config.render_bundling=BATCH_RENDER_RGB", False),
        ("services.renderer.command=[x]", False),
        ("runtime.simulation_config.cameras=[]", False),
        ("++runtime.simulation_config.force_gt_frame_cache.cache_dir=/tmp", False),
        ("runtime.simulation_config.n_rollouts=2 ", False),
        # as the runner's IFS=';' read -ra cuts them: a last ';' ends the list, an empty item before it does not
        ("runtime.simulation_config.n_rollouts=2;", True),
        (";eval.parse_unstructured_debug_info=false", False),
        ("eval.parse_unstructured_debug_info=false;;", False),
    ],
)
def test_recorded_frames_take_only_the_batch_wiz_extra(wiz_extra, ok):
    """Only the WIZ_EXTRA of `launch alpasim-batch`: no override reaches cameras, renderer command or cache."""
    env = {**RECORDED, "WIZ_EXTRA": wiz_extra}
    r = _sh("recorded_wiz_extra_check", env)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    try:
        S.validate_params("alpasim", env)
        sfn = True
    except S.InvalidInput:
        sfn = False
    assert sfn == ok, wiz_extra


def test_recorded_frame_cache_overrides_come_last():
    assert _array("recorded_wizard_args", "RECORDED_ARGS", {}) == [
        "++runtime.simulation_config.render_bundling=NONE",
        "++runtime.simulation_config.force_gt_frame_cache.enabled=true",
        "++runtime.simulation_config.force_gt_frame_cache.cache_dir=/mnt/log_dir/force_gt_frame_cache",
    ]
    text = RUNNER.read_text()
    assert (
        text.index('WIZ_ARGS+=("${LOG_REPLAY_ARGS[@]}")')
        < text.index('WIZ_ARGS+=("${RECORDED_ARGS[@]}")')
        < text.index('phase "wizard: ${WIZ_ARGS[*]}')
    )
    assert text.index('recorded_source "$SCENE_USDZ"') < text.index(
        "git clone -q https://github.com/NVlabs/alpasim.git"
    )
    assert "force_gt_frame_cache" not in "".join(l for l in text.splitlines() if "upload_dir" in l or "s3 sync" in l)


# --- scripts/recorded_frames.py --------------------------------------------------------------------------------------
REV = pins.value("HF_DATASET_REV")  # the NCore clips' pinned revision
CLIP = "11111111-2222-4333-8444-555555555555"


def _clip_record(**over) -> dict:
    return {
        "stage": "nurec",
        "run_id": "01mcc5rm0000000000000000j4",
        "inputs": [{"uri": f"{RF.NCORE_CLIPS}{CLIP}/", "name": f"clip:{CLIP}", "revision": REV}],
        **over,
    }


def _dataset_record(**entry) -> dict:
    listing = {
        "uri": "s3://gpu-bucket/datasets/drive1/seq/",
        "name": "dataset",
        "resolved": True,
        "truncated": False,
        "objects": [
            {"key": "datasets/drive1/seq/seq.zarr.itar", "etag": "a" * 32, "size": 3},
            {"key": "datasets/drive1/seq/meta/seq.json", "etag": "b" * 32 + "-2", "size": 2},
            {"key": "datasets/drive1/seq/", "etag": "c" * 32, "size": 0},
        ],
    }
    return {"stage": "nurec", "run_id": "01mcc5rm0000000000000000j4", "inputs": [{**listing, **entry}]}


def test_frame_source_accepts_only_a_pinned_clip_or_an_untruncated_listing():
    """The run.json is a claim: one source, a pinned HF NCore clip or a full ETag listing under datasets/ or ncore/
    of the same bucket."""
    src = RF.source_from_record(_clip_record(), "gpu-bucket", "01mcc5rm0000000000000000j4")
    assert (src["kind"], src["id"], src["revision"]) == ("clip", CLIP, REV)
    src = RF.source_from_record(_dataset_record(), "gpu-bucket", "01mcc5rm0000000000000000j4")
    assert (src["kind"], src["id"], [o["rel"] for o in src["objects"]]) == (
        "dataset",
        "seq",
        ["seq.zarr.itar", "meta/seq.json"],
    )
    # a `pai data ncore-export` of the operator's recording
    seq = "ncore/source=own/drive_id=d1/run_id=01mcc5rm0000000000000000j5/sequence/"
    src = RF.source_from_record(
        _dataset_record(uri=f"s3://gpu-bucket/{seq}", objects=[{"key": f"{seq}seq.json", "etag": "a" * 32, "size": 3}]),
        "gpu-bucket",
        "01mcc5rm0000000000000000j4",
    )
    assert (src["kind"], src["id"], [o["rel"] for o in src["objects"]]) == ("dataset", "sequence", ["seq.json"])
    clip_entry = _clip_record()["inputs"][0]
    for record in (
        _clip_record(run_id="nr-2"),
        _clip_record(stage="alpasim"),
        [],
        _clip_record(inputs=[{**clip_entry, "revision": "main"}]),
        _clip_record(inputs=[{**clip_entry, "uri": "hf://datasets/someone/else/clips/x/"}]),
        _clip_record(inputs=[clip_entry, *_dataset_record()["inputs"]]),  # two sources
        _clip_record(inputs=[{"uri": "s3://gpu-bucket/datasets/aux/", "name": "aux"}]),  # none
        _dataset_record(truncated=True),
        _dataset_record(resolved=False),
        _dataset_record(objects=[]),
        _dataset_record(uri="s3://other-bucket/datasets/drive1/seq/"),
        _dataset_record(uri="s3://gpu-bucket/runs/nurec/nr-0/"),
        _dataset_record(objects=[{"key": "datasets/drive1/seq/../x", "etag": "a" * 32, "size": 1}]),
        _dataset_record(objects=[{"key": "datasets/drive1/other", "etag": "a" * 32, "size": 1}]),
        _dataset_record(objects=[{"key": "datasets/drive1/seq/x", "etag": '"; rm -rf /', "size": 1}]),
        _dataset_record(objects=[{"key": "datasets/drive1/seq/x", "etag": "a" * 32, "size": True}]),
    ):
        with pytest.raises(ValueError):
            RF.source_from_record(record, "gpu-bucket", "01mcc5rm0000000000000000j4")


def test_frame_source_cli_prints_what_the_shell_fetches(tmp_path, capsys):
    (tmp_path / "run.json").write_text(json.dumps(_dataset_record()))
    assert (
        RF.main(
            [
                "source",
                str(tmp_path / "run.json"),
                "--bucket",
                "gpu-bucket",
                "--run-id",
                "01mcc5rm0000000000000000j4",
                "--out",
                str(tmp_path / "source.json"),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [
        "dataset\tseq\ts3://gpu-bucket/datasets/drive1/seq/\t-",
        f"object\tdatasets/drive1/seq/seq.zarr.itar\t{'a' * 32}\t3\tseq.zarr.itar",
        f"object\tdatasets/drive1/seq/meta/seq.json\t{'b' * 32}-2\t2\tmeta/seq.json",
    ]
    src = json.loads((tmp_path / "source.json").read_text())
    (tmp_path / "clip/meta").mkdir(parents=True)
    (tmp_path / "clip/seq.zarr.itar").write_bytes(b"abc")
    (tmp_path / "clip/meta/seq.json").write_bytes(b"{}")
    assert RF.fetched_errors(src, tmp_path / "clip") == []
    (tmp_path / "clip/meta/seq.json").write_bytes(b"{} ")
    assert RF.fetched_errors(src, tmp_path / "clip") == [
        "datasets/drive1/seq/meta/seq.json: 3 bytes, the listing says 2"
    ]


def _cache(root, names=("camera_front_wide_120fov__900000_1000000.jpeg",), size=(960, 540), fmt="JPEG"):
    d = root / "scene-uuid" / "sig0"
    d.mkdir(parents=True)
    for n in names:
        Image.new("RGB", size, (200, 10, 10)).save(d / n, fmt, quality=60)
    return d


def test_cache_names_are_read_strictly(tmp_path):
    """The driver can write the log dir: one <scene>/<signature>/ of regular files <camera>__<start>_<end>.jpeg|png,
    nothing else."""
    d = _cache(tmp_path / "ok")
    frames = RF.cache_frames(tmp_path / "ok")
    assert [(f["camera"], f["start"], f["end"], f["ext"]) for f in frames] == [
        ("camera_front_wide_120fov", 900000, 1000000, "jpeg")
    ]
    assert frames[0]["path"] == "scene-uuid/sig0/camera_front_wide_120fov__900000_1000000.jpeg"
    for name, make in (
        ("link", lambda: (d / "camera_x__1_2.jpeg").symlink_to("/etc/hosts")),
        ("tmp", lambda: (d / ".tmp-abc.jpeg").write_bytes(b"x")),
        ("ext", lambda: (d / "camera_x__1_2.jpg").write_bytes(b"x")),
        ("dir", lambda: (d / "camera_x__1_2.jpeg").mkdir()),
        ("scene", lambda: (tmp_path / name / "scene-two" / "sig").mkdir(parents=True)),
        ("sig", lambda: (d.parent / "sig1").mkdir()),
    ):
        d = _cache(tmp_path / name)
        make()
        with pytest.raises(ValueError):
            RF.cache_frames(tmp_path / name)


def test_nearest_logged_frame_within_half_a_period():
    times = [1_000_000 + 100_000 * i for i in range(10)]
    assert RF.nearest_frame(times, 1_249_000) == 2 and RF.nearest_frame(times, 1_251_000) == 3
    assert RF.nearest_frame(times, 950_000) == 0 and RF.nearest_frame(times, 1_950_000) == 9
    for end in (949_999, 1_950_001, 0, 200_000_000_000):  # also a constant clock offset: never a guess
        with pytest.raises(ValueError, match="half a frame period"):
            RF.nearest_frame(times, end)
    with pytest.raises(ValueError, match="two logged frames"):
        RF.nearest_frame([5], 5)


class _Clip:
    """A logged clip: one camera at 10 Hz."""

    camera_ids = ["camera_front_wide_120fov"]

    def __init__(self, size=(1920, 1080)):
        self.size = size

    def timestamps(self, camera):
        return [500_000 + 100_000 * i for i in range(10)]

    def image(self, camera, i):
        return np.full((self.size[1], self.size[0], 3), 20 * i, dtype=np.uint8)


def test_swap_writes_the_logged_frame_and_check_counts_any_other(tmp_path):
    """After the recorded pass, a file that the swap did not write, or that changed, counts as an NRE frame."""
    names = ("camera_front_wide_120fov__900000_1000000.jpeg", "camera_front_wide_120fov__1000000_1100000.jpeg")
    _cache(tmp_path / "c1", names)
    src = {"id": CLIP, "uri": f"{RF.NCORE_CLIPS}{CLIP}/", "revision": REV}
    index = RF.swap(tmp_path / "c1", tmp_path / "c2", _Clip(), src)
    assert [(f["frame_end_us"], f["logged_end_us"]) for f in index["frames"]] == [
        (1_000_000, 1_000_000),
        (1_100_000, 1_100_000),
    ]
    with (
        Image.open(tmp_path / "c2" / index["frames"][0]["path"]) as out,
        Image.open(tmp_path / "c1" / index["frames"][0]["path"]) as cached,
    ):
        assert (out.format, out.size) == ("JPEG", (960, 540)) and out.quantization == cached.quantization
        assert out.getpixel((10, 10))[0] == pytest.approx(100, abs=3)  # logged frame 5 (shade 100), not NuRec's red
    got = RF.check(tmp_path / "c2", index)
    assert (got["recorded_frames"], got["nre_frames"], got["missing"]) == (2, 0, 0) and got["revision"] == REV
    assert set(got["frames"][0]) == {"camera", "frame_end_us", "logged_end_us"}
    sig = tmp_path / "c2/scene-uuid/sig0"
    Image.new("RGB", (960, 540)).save(sig / "camera_front_wide_120fov__1100000_1200000.jpeg")  # rendered by NRE
    (sig / names[0]).write_bytes(b"changed")
    got = RF.check(tmp_path / "c2", index)
    assert (got["recorded_frames"], got["nre_frames"], got["missing"]) == (1, 2, 1)
    assert (
        RF.main(
            [
                "check",
                "--out-cache",
                str(tmp_path / "c2"),
                "--index",
                str(tmp_path / "i.json"),
                "--out",
                str(tmp_path / "out.json"),
            ]
        )
        == 1
    )  # no index: fails closed
    _cache(tmp_path / "a", size=(960, 600))
    with pytest.raises(ValueError, match="another aspect"):
        RF.swap(tmp_path / "a", tmp_path / "a2", _Clip(), src)
    _cache(tmp_path / "m", ("camera_rear_tele_30fov__900000_1000000.png",), fmt="PNG")
    with pytest.raises(ValueError, match="not in the clip"):
        RF.swap(tmp_path / "m", tmp_path / "m2", _Clip(), src)
    _cache(tmp_path / "t", ("camera_front_wide_120fov__0_1.jpeg",))
    with pytest.raises(ValueError, match="half a frame period"):
        RF.swap(tmp_path / "t", tmp_path / "t2", _Clip(), src)

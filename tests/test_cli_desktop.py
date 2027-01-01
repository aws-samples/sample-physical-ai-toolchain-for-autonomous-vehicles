"""The desktop and ui commands' refusals, with a fake runner. R6: desktop ssh sends the remote words after `--`, so ssh
reads no option from them, and the agent guard judges only those. R10: an exported OPERATE, PORT or TRACKER_URL is never
read. desktop open hands pai-gui's words to bin/desktop.sh open (GUI_ARGS: NUL-separated base64)."""

import base64
import hashlib
import io
import json
import re
import shlex
import sys
import zipfile

import pytest
from click.testing import CliRunner

from aws_fakes import FakeAws, run_key, ulid_run
from helpers import run_python
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from pipeline_cli.core import repo
from pipeline_cli.lib import desktop


@pytest.fixture
def started(cli_calls, monkeypatch):
    """The (argv, options) of every process the CLI would start or exec; the fake runner starts none."""
    monkeypatch.setenv("REGION", "us-east-2")
    return cli_calls


def _pai(*args: str):
    return CliRunner().invoke(cli.root, list(args))


def _seen(started):
    return [(c["argv"], c["options"]) for c in started]


def _gui(options) -> list[str]:
    """The pai-gui words in bin/desktop.sh open's GUI_ARGS."""
    return [w.decode() for w in base64.b64decode(options["GUI_ARGS"]).split(b"\0")[:-1]]


def test_desktop_ssh_passes_remote_words_after_dashes_only(started):
    assert _pai("desktop", "ssh", "--", "nvidia-smi", "-q").exit_code == 0
    assert _seen(started) == [(["bin/desktop.sh", "ssh", "--", "nvidia-smi", "-q"], {})]
    for words in (["--", "-oProxyCommand=sh -c id"], ["make", "nurec"]):
        r = _pai("desktop", "ssh", *words)
        assert r.exit_code == 1 and len(started) == 1, (words, r.output)


def test_ui_reads_no_exported_operate_port_or_tracker(started, monkeypatch):
    for k, v in {"OPERATE": "1", "PORT": "9999", "TRACKER_URL": "https://t.example/{run_id}"}.items():
        monkeypatch.setenv(k, v)
    assert _pai("ui").exit_code == 0
    read_only = {"port": None, "operate": False, "tracker": None, "theme": None, "mode": None}
    assert _seen(started) == [(["serve"], read_only)]


def test_the_ui_loads_only_when_pai_ui_runs():
    """`pai --help` and `commands` never import pipeline_cli.ui (it loads the repo's scripts): a fresh interpreter."""
    code = (
        "import sys; from pipeline_cli import cli; cli.root.main(['commands', '--json'], standalone_mode=False); "
        "sys.exit(any(m.startswith('pipeline_cli.ui') for m in sys.modules))"
    )
    r = run_python("-c", code, cwd=repo.ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# --- desktop open: the scene, the map and the NCORE_OUT window from the artifacts bucket, then pai-gui over SSH -------
MAP_D2 = b"<OpenDRIVE>d2</OpenDRIVE>"
R1, R2, R3, R4, R5, T9 = (ulid_run(n, 0) for n in (1, 2, 3, 4, 5, 9))
P2, P3, P4, P5 = (run_key("nurec", r) for r in (R2, R3, R4, R5))
PT9 = run_key("transfer", T9)
SCENES = {
    f"{P2}output/nre-a/artifacts/last.usdz": b"usd",
    f"{P2}experiments/nvmap/last.usdz": b"usd",
    f"{P3}output/x/artifacts/last.usdz": b"usd",
    f"{P3}run.json": json.dumps(
        {"inputs": [{"name": "dataset", "uri": f"s3://gpu-bucket/datasets/ncore/seq1-rain/{T9}/"}]}
    ).encode(),
    f"{PT9}ncore/rain/front/checks.json": json.dumps(
        {"sequence_id": "seq1-rain", "window": {"first_rig_pose_us": 1_500_000, "shift_us": 1_200_000}}
    ).encode(),
    "datasets/maps/d1/map.xodr": b"<OpenDRIVE>d1</OpenDRIVE>",
    "datasets/maps/d2/map.xodr": MAP_D2,
}


@pytest.fixture
def gpu(started, monkeypatch):
    fake = FakeAws(gpu=dict(SCENES))
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: fake)
    return fake


def test_desktop_open_resolves_the_scene_and_map_and_hands_pai_gui_its_words(gpu, started):
    r = _pai("desktop", "open", "alpasim-drive", "--nurec-run", R2, "--experiment", "nope")
    assert r.exit_code == 1 and started == [], r.output
    assert "has no experiment 'nope':" in r.stderr
    assert f"nre-a ({P2}output/nre-a/artifacts/last.usdz)" in r.stderr and "nvmap (" in r.stderr

    words = [
        "desktop",
        "open",
        "alpasim-drive",
        "--nurec-run",
        R2,
        "--experiment",
        "nvmap",
        "--map",
        "d1",
        "--start-offset-us",
        "300000",
        "--ego-box",
        "4.6,1.9,1.5,-1.1",
        "--",
        "++wizard.x=1",
    ]
    gui = [
        "--map",
        "s3://gpu-bucket/datasets/maps/d1/map.xodr",
        "--start-offset-us",
        "300000",
        "--usdz",
        f"s3://gpu-bucket/{P2}experiments/nvmap/last.usdz",
        "++runtime.simulation_config.vehicle={aabb_x_m:4.6,aabb_y_m:1.9,aabb_z_m:1.5,aabb_x_offset_m:-1.1}",
        "++wizard.x=1",
    ]
    plan = _pai(*words)
    assert plan.exit_code == 0, plan.output
    ((argv, options),) = _seen(started)
    assert argv == ["bin/desktop.sh", "open"] and _gui(options) == gui
    assert options == {"GUI_APP": "alpasim-drive", "GUI_ARGS": options["GUI_ARGS"], "GUI_FOLLOW": "1", "DRY_RUN": "1"}
    assert f"or in a terminal on the desktop: pai-gui alpasim-drive {shlex.join(gui)}" in plan.stderr
    assert f"scene: s3://gpu-bucket/{P2}experiments/nvmap/last.usdz (experiment nvmap)" in plan.stderr
    assert _pai(*words[:-2], "--yes", "--no-follow", "--", "++wizard.x=1").exit_code == 0
    argv, options = _seen(started)[-1]
    assert argv == ["bin/desktop.sh", "open"] and _gui(options) == gui and options["GUI_FOLLOW"] == "0"
    assert "DRY_RUN" not in options
    assert {op for _, op in gpu.calls} <= {"list_objects_v2", "get_object", "head_object", "get_parameter"}


def test_desktop_open_finds_a_map_by_sha256_and_states_the_ncore_out_shift(gpu, started):
    sha = hashlib.sha256(MAP_D2).hexdigest()
    r = _pai("desktop", "open", "alpasim-drive", "--nurec-run", R3, "--map", sha[:12])
    assert r.exit_code == 0, r.output
    assert "map: s3://gpu-bucket/datasets/maps/d2/map.xodr" in r.stderr
    assert (
        f"the scene is the NCORE_OUT sequence seq1-rain of transfer run {T9}: START_OFFSET_US counts from its first "
        "rig pose (t=1500000 µs), SHIFT_US=1200000 µs after its source's"
    ) in r.stderr
    r = _pai("desktop", "open", "alpasim-drive", "--nurec-run", R3, "--map", "map")  # both are map.xodr
    assert (
        r.exit_code == 1
        and "names 2 maps, so give its path under datasets/: maps/d1/map.xodr, maps/d2/map.xodr" in r.stderr
    ), r.output
    assert _pai("desktop", "open", "nurec-view", "--nurec-run", R3).exit_code == 0
    assert _gui(_seen(started)[-1][1]) == [f"/mnt/{P3}output/x/artifacts/last.usdz"]


def _usdz(rig_bbox: bool) -> bytes:
    """A stored zip with rig_trajectories.json, as NuRec writes a USDZ (the rig's box or none)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("default.usda", "#usda 1.0\n")
        z.writestr(
            "rig_trajectories.json",
            json.dumps(
                {
                    "rig_trajectories": [
                        {
                            "rig_bbox": {"centroid": [1.4, 0, 0.8], "dim": [4.6, 1.9, 1.5], "rot": [0, 0, 0]}
                            if rig_bbox
                            else None
                        }
                    ]
                }
            ),
        )
    return buf.getvalue()


def _alpasim_run(
    run_id: str, scene: str, started: str | None = None, map_key: str = "datasets/maps/d2/map.xodr", **params
) -> dict:
    return {
        run_key("alpasim", run_id, "run.json"): json.dumps(
            {
                "inputs": [
                    {"name": "scene_usdz", "uri": f"s3://gpu-bucket/{scene}"},
                    {"name": "scene_map", "uri": f"s3://gpu-bucket/{map_key}"},
                ],
                "params": params,
                **({"started": started} if started else {}),
            }
        ).encode()
    }


def test_the_scene_is_the_experiment_else_last_usdz_with_the_known_map_start_and_ego_box(gpu, started):
    """The map, the start and (without a rig_bbox) the ego box come from the newest AlpaSim run on the scene. With no
    ego box, the open is refused."""
    copy = f"{P4}experiments/with-ground/scene-ground.usdz"
    gpu.s3["gpu"].objects.update(
        {
            f"{P4}output/a/artifacts/last.usdz": _usdz(True),
            copy: _usdz(False),
            **_alpasim_run(ulid_run(63, -30), copy, start_offset_us="100"),
            **_alpasim_run(
                ulid_run(64, 0),
                copy,
                start_offset_us="2000000",
                wiz_extra="++a=1;++runtime.simulation_config.vehicle={aabb_x_m:4.5,"
                "aabb_y_m:1.8,aabb_z_m:1.4,aabb_x_offset_m:-1.0}",
            ),
        }
    )
    r = _pai("desktop", "open", "alpasim-drive", "--nurec-run", R4, "--experiment", "with-ground")
    assert r.exit_code == 0, r.output
    assert _gui(_seen(started)[-1][1]) == [
        "--map",
        "s3://gpu-bucket/datasets/maps/d2/map.xodr",
        "--start-offset-us",
        "2000000",
        "--usdz",
        f"s3://gpu-bucket/{copy}",
        "++runtime.simulation_config.vehicle={aabb_x_m:4.5,aabb_y_m:1.8,aabb_z_m:1.4,aabb_x_offset_m:-1}",
    ]
    assert "(experiment with-ground)" in r.stderr
    assert f"as AlpaSim run {ulid_run(64, 0)} ran this scene" in r.stderr

    # NuRec's own scene: it has rig_bbox, and no AlpaSim run ran it
    r = _pai("desktop", "open", "alpasim-drive", "--nurec-run", R4)
    assert r.exit_code == 0, r.output
    assert _gui(_seen(started)[-1][1]) == ["--usdz", f"s3://gpu-bucket/{P4}output/a/artifacts/last.usdz"]
    assert "ego box: the scene's rig_bbox" in r.stderr and "map: none" in r.stderr
    # the plan names the run's other scene and how to open it
    assert "other scenes of this run: with-ground (open one with --experiment <name>)" in r.stderr

    gpu.s3["gpu"].objects[f"{P4}output/a/artifacts/last.usdz"] = _usdz(False)
    n = len(started)
    r = _pai("desktop", "open", "alpasim-drive", "--nurec-run", R4)
    assert r.exit_code == 1 and "has no ego box (rig_bbox)" in r.stderr and len(started) == n, r.output
    assert _pai("desktop", "open", "alpasim-drive", "--nurec-run", R4, "--ego-box", "4,2,1.5,-1").exit_code == 0


def test_the_known_values_come_from_the_alpasim_run_whose_run_json_started_last(gpu, started):
    """Not the newest by the time in its run ID."""
    scene = f"{P5}output/a/artifacts/last.usdz"
    gpu.s3["gpu"].objects.update(
        {
            scene: _usdz(True),
            **_alpasim_run(ulid_run(61, 5), scene, "2026-11-02T00:00:00Z", start_offset_us="100"),
            **_alpasim_run(ulid_run(62, -5), scene, "2026-11-03T00:00:00Z", start_offset_us="2000000"),
        }
    )
    r = _pai("desktop", "open", "alpasim-drive", "--nurec-run", R5)
    assert r.exit_code == 0, r.output
    assert f"as AlpaSim run {ulid_run(62, -5)} ran this scene" in r.stderr
    assert _gui(_seen(started)[-1][1]) == [
        "--map",
        "s3://gpu-bucket/datasets/maps/d2/map.xodr",
        "--start-offset-us",
        "2000000",
        "--usdz",
        f"s3://gpu-bucket/{scene}",
    ]


def test_the_map_xodr_of_a_dataset_import_opens_as_map_and_as_the_known_map_but_no_native_file(gpu, started):
    """maps/…/run_id=<run>/map.xodr is a --scene-map of launch alpasim; the native files beside it are refused."""
    base = f"maps/source=argoverse2/drive_id=argoverse2-0123456789ab/run_id={ulid_run(70, 0)}/"
    scene = f"{P5}output/a/artifacts/last.usdz"
    gpu.s3["gpu"].objects.update(
        {
            base + "map.xodr": b"<OpenDRIVE/>",
            base + "native/map.xodr": b"<OpenDRIVE/>",
            scene: _usdz(True),
            **_alpasim_run(ulid_run(65, 0), scene, map_key=base + "map.xodr"),
        }
    )
    want = ["--map", f"s3://gpu-bucket/{base}map.xodr", "--usdz", f"s3://gpu-bucket/{scene}"]
    for extra in ((), ("--map", f"s3://gpu-bucket/{base}map.xodr")):
        r = _pai("desktop", "open", "alpasim-drive", "--nurec-run", R5, *extra)
        assert r.exit_code == 0 and _gui(_seen(started)[-1][1]) == want, (extra, r.output)
    r = _pai("desktop", "open", "alpasim-drive", "--nurec-run", R5, "--map", f"s3://gpu-bucket/{base}native/map.xodr")
    assert r.exit_code == 1 and "the map.xodr of a dataset import" in r.stderr, r.output


def test_desktop_logs_reads_the_newest_launch_and_starts_nothing(started):
    assert _pai("desktop", "logs", "--app", "alpasim-drive", "--follow").exit_code == 0
    assert _seen(started) == [
        (["bin/desktop.sh", "logs"], {"GUI_APP": "alpasim-drive", "GUI_ARGS": "", "GUI_FOLLOW": "1"})
    ]
    assert _pai("desktop", "logs").exit_code == 0
    assert _seen(started)[-1][1] == {"GUI_APP": "", "GUI_ARGS": "", "GUI_FOLLOW": "0"}


def test_desktop_open_refuses_a_map_uri_under_a_hidden_prefix_before_reading_it(gpu, started):
    """runs/desktop/ holds a desktop's own files; every read refuses a hidden prefix."""
    key = "runs/desktop/i-0123456789abcdef0/m.xodr"
    gpu.s3["gpu"].objects[key] = b"<OpenDRIVE/>"
    r = _pai("desktop", "open", "alpasim-drive", "--nurec-run", R3, "--map", f"s3://gpu-bucket/{key}")
    assert r.exit_code == 1 and "this prefix is not shown" in r.stderr and started == [], r.output
    assert ("s3", "head_object") not in gpu.calls and ("s3", "get_object") not in gpu.calls


def test_desktop_open_refuses_a_map_or_start_offset_with_an_nvidia_scene_before_any_read(started, monkeypatch):
    """pai-gui refuses them on the desktop too; the CLI refuses first, before it lists or hashes the maps."""
    sessions = []
    monkeypatch.setattr(core_aws, "session", lambda *a, **_k: sessions.append(a))
    for more in (["--map", "d1"], ["--start-offset-us", "0"]):
        r = _pai("desktop", "open", "alpasim-drive", "--scene", "clipgt-a", *more)
        assert r.exit_code == 1 and "for a scene of your own" in r.stderr, r.output
    assert sessions == [] and started == []


def test_desktop_open_names_only_pai_gui_s_apps_and_their_own_options(started):
    gui = (repo.ROOT / "scripts/desktop/bin/pai-gui").read_text()
    assert tuple(re.search(r'^APPS="([^"]+)"', gui, re.M).group(1).split()) == desktop.GUI_APPS
    for words in (
        ["xterm"],
        ["rerun", "--nurec-run", R1],
        ["fiftyone", "--", "++a=1"],
        ["alpasim-drive"],
        ["alpasim-drive", "--nurec-run", R1, "--scene", "clipgt-a"],
        ["nurec-view", "x.usdz"],
    ):
        r = _pai("desktop", "open", *words)
        assert r.exit_code != 0 and started == [], (words, r.output)


def test_the_followed_desktop_log_is_masked_here(gpu, monkeypatch, capfd):
    """AlpaSim's result lines become one withheld line per block (R-CONF): the log belongs to no run."""
    from pipeline_cli.core import mask, runner
    from pipeline_cli.lib import follow

    shows = []
    monkeypatch.setattr(runner, "run", lambda argv, options=None, env=None, **kw: shows.append(kw.get("show")) or 0)
    assert _pai("desktop", "open", "nurec-view", "--nurec-run", R3, "--yes").exit_code == 0
    assert _pai("desktop", "logs", "--follow").exit_code == 0
    token = "hf_" + "c" * 34
    uv = [
        "  × Failed to download `torch==2.5.1`\n",
        "  ├─▶ Failed to fetch: `https://pypi.org/simple/torch/`\n",
        "  ╰─▶ error sending request for url\n",
    ]
    log = [
        f"\x1b[31mHF_TOKEN={token}\x07 ok\n",
        "runtime-0-1  | 12:00:00.000 INFO:\tAggregated metrics for r-1: {'offroad': '0.4242'}\n",
        "runtime-0-1  | ┏━━━━━━━━━┳━━━━━━━━┓\n",
        "runtime-0-1  | │ offroad │ 0.4242 │\n",
        "runtime-0-1  | \x0f│ collide │ 0.4242 │\n",  # a control character that for_terminal drops comes first
        "runtime-0-1  | └─────────┴────────┘\n",
        *uv,
        "done\n",
    ]
    assert len(shows) == 2
    for show in shows:
        out = "".join(show(x) for x in log)
        assert token not in out and "\x1b" not in out and "\x07" not in out and "0.4242" not in out, out
        assert out.count(follow.DESKTOP_WITHHELD) == 1 and out.endswith("".join(uv) + "done\n") and "ok" in out, out
    monkeypatch.undo()
    code = runner.run([sys.executable, "-c", f"print('\\x1b[31mHF_TOKEN={token}\\x07 ok')"], show=mask.for_terminal)
    out = capfd.readouterr().out
    assert code == 0 and token not in out and "\x1b" not in out and "\x07" not in out and "ok" in out


def test_launch_no_idle_stop_maps_to_idle_stop_0_and_hours_are_bounded(started):
    assert _pai("desktop", "launch", "--no-idle-stop", "--hours", "168").exit_code == 0
    assert _seen(started)[-1] == (
        ["bin/desktop.sh", "launch"],
        {"IDLE_STOP": "0", "DESKTOP_HOURS": "168", "DRY_RUN": "1"},
    )
    assert _pai("desktop", "launch").exit_code == 0 and _seen(started)[-1][1] == {"DRY_RUN": "1"}  # the defaults
    n = len(started)
    for hours in ("0", "169"):
        r = _pai("desktop", "launch", "--hours", hours)
        assert r.exit_code == 2 and "1<=x<=168" in r.output and len(started) == n, r.output

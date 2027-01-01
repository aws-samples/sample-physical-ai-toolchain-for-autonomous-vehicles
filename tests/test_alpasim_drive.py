"""The desktop's alpasim-drive (manual driving) and its SCENE_MAP and START_OFFSET_US.
The tail of the script, from LOGDIR=, runs with a fake uv, hostname and sudo."""

from __future__ import annotations

import os
import re
import socket
import subprocess
from pathlib import Path

import pytest

import cfn
from helpers import ALPASIM_PIN, alpasim_clone, write_exe

DRIVE = cfn.REPO_ROOT / "scripts/desktop/bin/alpasim-drive"
RUN_IMAGE = "123456789012.dkr.ecr.us-east-2.amazonaws.com/pai-auto/cache/nurec-run:ffce36678416"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _tail(port: int) -> str:
    """The script from LOGDIR=, with the driver on `port`, not 6789, so that test runs in parallel do not share it."""
    text = DRIVE.read_text()
    tail = text[text.index('LOGDIR="$HOME/drives/') :]
    assert tail.count("/dev/tcp/127.0.0.1/6789") == 1
    return tail.replace("/dev/tcp/127.0.0.1/6789", f"/dev/tcp/127.0.0.1/{port}")


def _run(
    tmp: Path,
    driver: str,
    wizard_rc: int = 0,
    wait_s: str = "5",
    iptables_rc: int = 0,
    pre: str = "",
) -> subprocess.CompletedProcess:
    """`driver`: 'exit' (the Hydra config error), 'listen' or 'silent'. `pre` sets what prepare_own_scene sets."""
    stubs = tmp / "stubs"
    stubs.mkdir(exist_ok=True)
    port = _free_port()
    listen = (
        "import socket, time; s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); "
        f"s.bind(('127.0.0.1', {port})); s.listen(4); time.sleep(20)"
    )
    start = {
        "exit": "echo 'Primary config directory not found.'; exit 1",
        "listen": f'exec python3 -c "{listen}"',
        "silent": "exec sleep 30",
    }[driver]
    write_exe(
        stubs,
        "uv",
        f"""\
        echo "uv $*" >> "$CALLS"
        case "$*" in
          *alpasim_driver.main*) {start} ;;
          *alpasim_wizard*) exit {wizard_rc} ;;
        esac
        """,
    )
    write_exe(stubs, "hostname", '[ "$1" = -I ] && echo "10.0.0.5 172.17.0.1"\n')
    write_exe(stubs, "sudo", f'echo "sudo $*" >> "$CALLS"; [ "$2" = -C ] && exit 1; exit {iptables_rc}\n')
    write_exe(stubs, "docker", 'echo "docker $*" >> "$CALLS"\n')
    (tmp / "home").mkdir(exist_ok=True)
    (tmp / "alpasim").mkdir(exist_ok=True)
    script = tmp / "drive-tail.sh"  # the slice does not read $0
    script.write_text(
        f"set -uo pipefail\nSCENE=(scenes.scene_ids=x); SCENE_EDIT_ARGS=(); NUREC_RUN_IMAGE={RUN_IMAGE}\n{pre}\n{_tail(port)}"
    )
    return subprocess.run(
        ["bash", str(script)],
        cwd=tmp / "alpasim",
        capture_output=True,
        text=True,
        timeout=60,
        env={
            **os.environ,
            "PATH": f"{stubs}:{os.environ['PATH']}",
            "HOME": str(tmp / "home"),
            "CALLS": str(tmp / "calls.log"),
            "DRIVER_WAIT_S": wait_s,
        },
    )


def _calls(tmp: Path) -> list[str]:
    return (tmp / "calls.log").read_text().splitlines()


def test_the_driver_gets_the_absolute_config_directory(tmp_path):
    r = _run(tmp_path, "listen")
    driver = next(c for c in _calls(tmp_path) if "alpasim_driver.main" in c)
    configs = f"{os.path.realpath(tmp_path / 'alpasim')}/src/driver/configs"
    assert f"--config-path={configs} " in driver, driver + r.stdout + r.stderr


def test_a_driver_that_exits_stops_before_the_wizard(tmp_path):
    r = _run(tmp_path, "exit")
    assert r.returncode == 1
    assert "ERROR: the manual driver exited" in r.stdout and "Primary config directory not found." in r.stdout
    assert "alpasim_wizard" not in (tmp_path / "calls.log").read_text()
    assert not any("nvcr.io" in c for c in _calls(tmp_path))  # no NGC login: the renderer is in private ECR


def test_the_wizard_runs_once_the_driver_listens_and_its_exit_code_is_returned(tmp_path):
    r = _run(tmp_path, "listen", wizard_rc=3)
    assert r.returncode == 3, r.stdout + r.stderr
    calls = _calls(tmp_path)
    assert any("alpasim_driver.main" in c for c in calls)
    wizard = next(c for c in calls if "alpasim_wizard" in c)
    # on the compose bridge, localhost:6789 is the container itself
    assert "wizard.external_services.driver=['10.0.0.5:6789']" in wizard
    assert wizard.index("external_services") < wizard.index("scenes.scene_ids=x")  # extra arguments can override it
    assert "logs and results:" in r.stdout


def test_an_explicit_start_of_a_scene_of_your_own_reaches_the_wizard(tmp_path):
    """prepare_own_scene sets OWN_START_PENDING=1 for START_OFFSET_US > 0."""
    pre = (
        "OWN_START_PENDING=1\n"
        'own_scene_start_resolve() { echo "RESOLVE $*" >> "$CALLS"; OWN_START_ARGS=(runtime.simulation_config.n_sim_steps=7); }'
    )
    r = _run(tmp_path, "listen", pre=pre)
    assert r.returncode == 0, r.stdout + r.stderr
    resolve = next(c for c in _calls(tmp_path) if c.startswith("RESOLVE "))
    wizard = next(c for c in _calls(tmp_path) if "alpasim_wizard" in c)
    assert resolve.startswith("RESOLVE uv run --project src/wizard python -- deploy=local topology=1gpu driver=manual")
    assert "scenes.scene_ids=x" in resolve and "wizard.log_dir" not in resolve
    assert wizard.index("scenes.scene_ids=x") < wizard.index("n_sim_steps=7") < wizard.index("wizard.log_dir=")
    # no pending start
    other = tmp_path / "plain"
    other.mkdir()
    _run(other, "listen", pre='own_scene_start_resolve() { echo "RESOLVE" >> "$CALLS"; }')
    assert "RESOLVE" not in (other / "calls.log").read_text()


def test_the_wizard_containers_are_cut_off_from_imds_first(tmp_path):
    """The desktop has IMDS hop limit 2: the wizard's bridge containers must not get the desktop role."""
    r = _run(tmp_path, "listen")
    calls = _calls(tmp_path)
    rule = "iptables -I DOCKER-USER -d 169.254.169.254/32 -m comment --comment pai-alpasim-drive -j DROP"
    i = next(n for n, c in enumerate(calls) if c == f"sudo {rule}")
    assert i < next(n for n, c in enumerate(calls) if "alpasim_wizard" in c), r.stdout + r.stderr
    other = tmp_path / "fail"
    other.mkdir()
    r = _run(other, "listen", iptables_rc=1)
    assert r.returncode == 1 and "cannot block IMDS" in r.stdout
    assert "alpasim_wizard" not in (other / "calls.log").read_text()


def test_a_driver_that_never_listens_times_out(tmp_path):
    r = _run(tmp_path, "silent", wait_s="2")
    assert r.returncode == 1 and "not listening on localhost:6789 after 2 s" in r.stdout, r.stdout + r.stderr


def _renderer_volumes() -> list[str]:
    m = re.search(r'^RENDERER_VOLUMES="services\.renderer\.volumes=\[(.*)\]"$', DRIVE.read_text(), re.M)
    assert m, "RENDERER_VOLUMES not found in alpasim-drive"
    return [v.strip("'").replace("\\$", "$") for v in m.group(1).split("','")]


def test_the_renderer_keeps_its_kernel_cache_on_the_host(tmp_path):
    """The first frame compiles CUDA kernels into /tmp/.nv and /tmp/torchinductor, which go with the container. So
    both are writable host mounts."""
    alpasim = ["${scenes.scene_cache}:/mnt/nre-data", "${ego_hoods.banks}:/mnt/ego-hoods"]
    r = _run(tmp_path, "listen")
    wizard = next(c for c in _calls(tmp_path) if "alpasim_wizard" in c)
    assert f"services.renderer.image='{RUN_IMAGE}'" in wizard, wizard  # the NuRec run image of `pai cache fill`
    assert "services.renderer.volumes=['{}','{}',".format(*alpasim) in wizard, (
        "unexpanded on the wizard's argv: " + wizard
    )
    for cache in ("/tmp/.nv", "/tmp/torchinductor"):  # nosec B108  # the container mount targets that the test reads from the wizard argv; no file is made
        host = re.search(rf"services\.renderer\.volumes=\[[^\]]*'([^':]+):{re.escape(cache)}'", wizard)
        assert host, wizard + r.stdout + r.stderr
        assert Path(host[1]).stat().st_mode & 0o7777 == 0o1777, host[1]


def test_the_renderer_volume_defaults_match_the_pinned_alpasim():
    """The override replaces the whole list, so it must start with AlpaSim's own two volumes."""
    yaml = pytest.importorskip("yaml")
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")
    r = subprocess.run(
        ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:src/wizard/configs/base_config.yaml"],
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )
    if r.returncode:
        pytest.skip(f"{clone} is a partial clone without the blobs of {ALPASIM_PIN[:12]}")
    assert _renderer_volumes()[:2] == yaml.safe_load(r.stdout)["services"]["renderer"]["volumes"]


def _map_rule(tmp: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    """Run the head of alpasim-drive that checks SCENE_MAP and START_OFFSET_US, in `tmp`."""
    text = DRIVE.read_text()
    head = text[
        text.index('if [ -n "${SCENE_MAP:-}${START_OFFSET_US:-}" ] && [ "${1:-}" = --scene ]') : text.index(
            "cd ~/alpasim || exit 1"
        )
    ]
    head = head.replace("/opt/own_scene.sh", str(cfn.REPO_ROOT / "scripts/own_scene.sh"))  # the desktop's copy
    script = tmp / "drive-head.sh"
    script.write_text(head + 'echo "SCENE_MAP=${SCENE_MAP:-}"\n')
    return subprocess.run(
        ["bash", str(script), *args],
        cwd=tmp,
        capture_output=True,
        text=True,
        timeout=30,
        env={"PATH": os.environ["PATH"], "BUCKET": "gpu-bucket", **env},
    )


def test_the_drive_takes_an_s3_or_a_local_map_for_an_own_scene(tmp_path):
    """An .xodr in datasets/ or runs/ of the artifacts bucket. A local .xodr resolves before the move to ~/alpasim."""
    (tmp_path / "drive.xodr").write_text("<OpenDRIVE/>")
    own = ("--nurec-run", "r1")
    r = _map_rule(tmp_path, *own, SCENE_MAP="drive.xodr")
    assert r.returncode == 0 and f"SCENE_MAP={os.path.realpath(tmp_path / 'drive.xodr')}" in r.stdout, r.stdout
    s3 = "s3://gpu-bucket/datasets/maps/a/map.xodr"
    assert f"SCENE_MAP={s3}" in _map_rule(tmp_path, *own, SCENE_MAP=s3).stdout
    for value in (
        "s3://other-bucket/datasets/m.xodr",
        "s3://gpu-bucket/models/alpasim/m.xodr",
        "s3://gpu-bucket/runs/../datasets/m.xodr",
        "missing.xodr",
        "drive.json",
    ):
        r = _map_rule(tmp_path, *own, SCENE_MAP=value)
        assert r.returncode == 1 and "SCENE_MAP" in r.stdout, value
    for env in ({"SCENE_MAP": s3}, {"START_OFFSET_US": "3000000"}):
        r = _map_rule(tmp_path, "--scene", "clipgt-a", **env)
        assert r.returncode == 1 and "are for scenes of your own" in r.stdout, env

"""The OmniDreams renderer of AlpaSim, RENDERER=omnidreams (docs/design/generative-simulation.md). The IMDS drop
(D10, D21) is in tests/test_alpasim_imds.py."""

from __future__ import annotations

import csv
import fnmatch
import hashlib
import io
import json
import re
import subprocess
import sys
import time
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import cfn
from helpers import (
    ALPASIM_PIN,
    GIT_ENV,
    UNSPECIFIED,
    alpasim_clone,
    code_only,
    git,
    load_module,
    pins_env,
    popen_python,
    run_bash,
    run_python,
)
from stacks import pins
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
DIR = ROOT / "scripts/omnidreams_renderer"
HELPER = ROOT / "scripts/alpasim_renderer.sh"
RUNNER = ROOT / "scripts/run_alpasim.sh"
GUARD = ROOT / "scripts/desktop/lib/sim_auto_guard.py"
fetch = load_module("omnidreams_fetch", DIR / "fetch.py")
check = load_module("omnidreams_check", DIR / "check.py")
proxy = load_module("omnidreams_guard_proxy", DIR / "guard_proxy.py")
scene = load_module("omnidreams_scene_of_proxy", DIR / "scene.py")
sim_auto_fetch = load_module("sim_auto_fetch", ROOT / "scripts/desktop/lib/sim_auto_fetch.py")
PINS = pins_env()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- decision B: the pinned files and the gated checkpoint -----------------------------------------------------
def test_the_lfs_pointer_gives_the_public_blob_id_of_a_file():
    """A blob ID follows from the pinned sha256 and size. The same rule proves the gated checkpoint, whose sha256 is
    not public."""
    for pin, size, blob in (
        # pragma: allowlist nextline secret  the git blob ID of a public LFS pointer
        ("PIN_LIGHTVAE_SHA256", 32208043, "c1819c90d55e312713a12e36aad8f384420315f0"),
        # pragma: allowlist nextline secret  the git blob ID of a public LFS pointer
        ("PIN_LIGHTTAE_SHA256", 45301802, "49786dff3305730a79d05ca62947202c721233f8"),
    ):
        assert fetch.lfs_blob(PINS[pin], size) == blob
        assert fetch.lfs_matches(PINS[pin], size, blob, size)
        assert not fetch.lfs_matches(PINS[pin], size + 1, blob, size)
        assert not fetch.lfs_matches("0" * 64, size, blob, size)


def _fake_hub(monkeypatch, files: dict[tuple[str, str], bytes]) -> None:
    def target(repo: str, rev: str, cache_dir) -> Path:
        return Path(cache_dir) / f"models--{repo.replace('/', '--')}" / "snapshots" / rev

    def hf_hub_download(repo_id, filename, *, revision, cache_dir, **_):
        p = target(repo_id, revision, cache_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(files[(repo_id, filename)])
        return str(p)

    def snapshot_download(repo_id, *, revision, cache_dir, allow_patterns=None, **_):
        root = target(repo_id, revision, cache_dir)
        for (repo, name), data in files.items():
            if repo == repo_id and (allow_patterns is None or any(fnmatch.fnmatch(name, p) for p in allow_patterns)):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(data)
        root.mkdir(parents=True, exist_ok=True)
        return str(root)

    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download, hub.snapshot_download = hf_hub_download, snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)


def _renderer_files() -> dict[tuple[str, str], bytes]:
    shards = fetch.shard_pins(PINS["PIN_OMNIDREAMS_REASON1_SHA256"])
    files = {
        (fetch.DIT_REPO, fetch.DIT_FILE): b"dit weights",
        (fetch.AE_REPO, "lightvaew2_1.pth"): b"vae",
        (fetch.AE_REPO, "lighttaew2_1.pth"): b"tae",
    }
    files.update({(fetch.REASON1_REPO, n): f"shard {n}".encode() for n in shards})
    return files


def _pin_to(monkeypatch, files: dict[tuple[str, str], bytes]) -> None:
    """The real revisions, with pins that these stand-in bytes pass (the gated file by its pointer only)."""
    for k, v in PINS.items():
        monkeypatch.setenv(k, v)
    dit = files[(fetch.DIT_REPO, fetch.DIT_FILE)]
    monkeypatch.setenv("PIN_OMNIDREAMS_DIT_SIZE", str(len(dit)))
    monkeypatch.setenv("PIN_OMNIDREAMS_DIT_LFS_BLOB", fetch.lfs_blob(sha(dit), len(dit)))
    monkeypatch.setenv("PIN_LIGHTVAE_SHA256", sha(files[(fetch.AE_REPO, "lightvaew2_1.pth")]))
    monkeypatch.setenv("PIN_LIGHTTAE_SHA256", sha(files[(fetch.AE_REPO, "lighttaew2_1.pth")]))
    shards = [f"{n}={sha(d)}" for (r, n), d in files.items() if r == fetch.REASON1_REPO]
    monkeypatch.setenv("PIN_OMNIDREAMS_REASON1_SHA256", " ".join(shards))


def test_the_fetch_records_the_pinned_files_and_deletes_any_other(tmp_path, monkeypatch, capsys):
    """refs/main points to the pin: FlashDreams reads some repositories from main."""
    files = _renderer_files()
    _fake_hub(monkeypatch, files)
    _pin_to(monkeypatch, files)
    hub = tmp_path / "hf/hub"
    rows = fetch.fetch_renderer(hub, sim_auto_fetch)
    dit = files[(fetch.DIT_REPO, fetch.DIT_FILE)]
    assert (f"{fetch.DIT_REPO}/{fetch.DIT_FILE}", f"sha256:{sha(dit)}", f"hf@{PINS['PIN_OMNIDREAMS_HF_REV']}") in rows
    assert len(rows) == 3 + len(fetch.shard_pins(PINS["PIN_OMNIDREAMS_REASON1_SHA256"]))
    for repo, rev in ((fetch.DIT_REPO, "PIN_OMNIDREAMS_HF_REV"), (fetch.AE_REPO, "PIN_LIGHTX2V_HF_REV")):
        assert (hub / f"models--{repo.replace('/', '--')}/refs/main").read_text() == PINS[rev]
    revs = {
        fetch.DIT_REPO: "PIN_OMNIDREAMS_HF_REV",
        fetch.AE_REPO: "PIN_LIGHTX2V_HF_REV",
        fetch.REASON1_REPO: "PIN_T25_REASON1_REV",
    }
    first_shard = next(iter(fetch.shard_pins(PINS["PIN_OMNIDREAMS_REASON1_SHA256"])))
    for n, (repo, name) in enumerate(
        ((fetch.DIT_REPO, fetch.DIT_FILE), (fetch.AE_REPO, "lighttaew2_1.pth"), (fetch.REASON1_REPO, first_shard))
    ):
        _fake_hub(monkeypatch, {**files, (repo, name): files[(repo, name)] + b"!"})
        with pytest.raises(SystemExit, match="does not match|is not the file"):
            fetch.fetch_renderer(tmp_path / f"bad-{n}", sim_auto_fetch)
        snap = tmp_path / f"bad-{n}" / f"models--{repo.replace('/', '--')}/snapshots/{PINS[revs[repo]]}"
        assert not (snap / name).exists(), name


def test_the_fetch_stops_before_any_download_when_flashdreams_reads_other_files(tmp_path, monkeypatch):
    """FlashDreams must name exactly the pinned files as string constants. Upstream's config.py splits the checkpoint
    URL over two literals. A URL only in a comment does not count."""
    for k, v in PINS.items():
        monkeypatch.setenv(k, v)
    for rel, needles in fetch.CODE.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("".join(f"X{i} = {PINS.get(n, n)!r}\n" for i, n in enumerate(needles)))
    rel = "integrations_v2/omnidreams/config.py"
    head, tail = fetch.CODE[rel][0].split("single_view/")
    upstream = 'PATHS = {{\n    "1view-vae-chunk2": (\n        "{}"\n        "{}"\n    ),\n}}\n'
    (tmp_path / rel).write_text(upstream.format(head, "single_view/" + tail))  # the form at FLASHDREAMS_GRPC_REF
    fetch.code_check(tmp_path)
    for text in (upstream.format(head, "multi_view/" + tail), f"# {fetch.CODE[rel][0]}\nPATHS = {{}}\n"):
        (tmp_path / rel).write_text(text)
        with pytest.raises(SystemExit, match="other files than the pins"):
            fetch.code_check(tmp_path)


# The Hub tree, not taken from fetch.py: a file that the server reads offline cannot drop out unseen
REASON1_TREE = (
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
    "model-00004-of-00004.safetensors",
    "model.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "chat_template.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "README.md",
    ".gitattributes",
)


def test_the_text_encoder_download_takes_only_the_files_that_the_server_reads(tmp_path, monkeypatch):
    files = _renderer_files()
    assert {n for r, n in files if r == fetch.REASON1_REPO} <= set(REASON1_TREE)
    _pin_to(monkeypatch, files)
    _fake_hub(monkeypatch, {**{(fetch.REASON1_REPO, n): b"{}" for n in REASON1_TREE}, **files})
    hub = tmp_path / "hf/hub"
    fetch.fetch_renderer(hub, sim_auto_fetch)
    snap = hub / f"models--{fetch.REASON1_REPO.replace('/', '--')}/snapshots/{PINS['PIN_T25_REASON1_REV']}"
    assert {p.name for p in snap.iterdir()} == set(REASON1_TREE) - {"README.md", ".gitattributes"}


def test_the_gated_check_reads_the_file_that_the_fetch_reads():
    """A missing licence consent stops the run before the GPU set-up. The renderer uses only its own FlashDreams
    commit."""
    entry = next(e for e in pins.HF_GATED if e["repo"] == fetch.DIT_REPO)
    assert (entry["revision"], entry["payload"]) == (PINS["PIN_OMNIDREAMS_HF_REV"], fetch.DIT_FILE)
    assert PINS["PIN_FLASHDREAMS_GRPC_REF"] != PINS["PIN_FLASHDREAMS_REF"]
    assert re.fullmatch(r"[0-9a-f]{40}", PINS["PIN_FLASHDREAMS_GRPC_REF"])


# --- decision C: the suite's own artifact of each scene ------------------------------------------------------------
SUITE_ROWS = {  # data/scenes/scene_suites/<suite id>.csv: clip_id,uuid,event_t0_us
    "public_2604": [("clipgt-b", "bb"), ("clipgt-c", "0c")],
    "public_2601": [("clipgt-a", "0a"), ("clipgt-d", "0d")],
    "public_2601_video_model": [("clipgt-a", "0a"), ("clipgt-b", "0b")],
}


def _write_suites(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for suite, rows in SUITE_ROWS.items():
        body = "".join(f"{s},00000000-0000-4000-8000-0000000000{u},AUTO\n" for s, u in rows)
        (directory / f"{suite}.csv").write_text("clip_id,uuid,event_t0_us\n" + body)


@pytest.mark.parametrize(
    "ids,uuid,rows",
    [
        ("clipgt-b,clipgt-a", "", [("clipgt-b", "0b"), ("clipgt-a", "0a")]),  # public_2601_video_model first
        ("clipgt-a,clipgt-c", "", [("clipgt-a", "0a"), ("clipgt-c", "0c")]),  # clipgt-c is in public_2604 only
        ("clipgt-b", "00000000-0000-4000-8000-00000000000b", [("clipgt-b", "0b")]),
        ("clipgt-b", "00000000-0000-4000-8000-0000000000bb", [("clipgt-b", "bb")]),  # its public_2604 artifact
        ("clipgt-b", "00000000-0000-4000-8000-00000000000a", None),  # the artifact of another scene
        ("clipgt-a,clipgt-d", "", None),  # clipgt-d has no artifact for the video model
    ],
)
def test_each_scene_runs_its_suites_artifact(tmp_path, ids, uuid, rows):
    """A scene takes its row of the first video-model suite that has it, never the newest artifact of the ID."""
    _write_suites(tmp_path / "scene_suites")
    out = tmp_path / "suite.csv"
    r = run_python(
        "-I",
        DIR / "check.py",
        "scenes",
        tmp_path / "scene_suites",
        out,
        ids,
        *([uuid] if uuid else []),
        capture_output=True,
        text=True,
    )
    if rows is None:
        assert r.returncode == 1 and "check:" in r.stderr and not out.exists(), r.stderr
        return
    assert r.returncode == 0, r.stderr
    got = [(x["clip_id"], x["uuid"][-2:], x["event_t0_us"]) for x in csv.DictReader(out.open())]
    assert got == [(s, u, "AUTO") for s, u in rows]


@pytest.mark.parametrize(
    "suite,ids,args", [("public_2604", "", ["scenes.suite_ids=[public_2604]"]), ("", "clipgt-c", None)]
)
def test_the_runner_gives_the_wizard_a_whole_suite_or_the_suite_file_of_its_scenes(tmp_path, suite, ids, args):
    _write_suites(tmp_path / "data/scenes/scene_suites")
    body = 'phase() { :; }\n. "$1"\nrenderer_scene_check "$HOME" && printf "%s\\n" "${RENDERER_SCENE_ARGS[@]}"'
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "RENDERER_CODE": str(DIR), "SUITE": suite, "SCENE_IDS": ids}
    r = run_bash(body, HELPER, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    csv_file = tmp_path / "pai-scene-suite.csv"
    assert r.stdout.splitlines() == (args or [f"scenes.suite_configs=[{{csv_path:'{csv_file}',t0_offset_us:0}}]"])
    assert csv_file.exists() == (args is None)


# --- D8: the instance, and the FlashDreams checkout --------------------------------------------------------------
@pytest.mark.parametrize(
    "mib,driver,gpu",
    [
        ("97887\n97887", "580.95.05", "1"),  # g7e.12xlarge: the driver gets GPU 1
        ("81559\n81559", "580.95.05", "1"),  # 80 GB each
        ("97887", "580.95.05", "0"),  # one 96 GB GPU (g7e.4xlarge, the default), shared with vavam
        ("81559", "580.95.05", None),  # one 80 GB GPU
        ("46068\n46068\n46068\n46068", "580.95.05", None),  # 48 GB each
        ("97887\n97887", "570.172.08", None),  # no CUDA 13
        ("97887\n97887", "", None),
    ],
)
def test_the_renderer_needs_large_gpus_and_a_cuda_13_driver(tmp_path, mib, driver, gpu):
    """2 GPUs of 80 GB or more, or one of 90 GB or more shared with vavam, and a 580 driver for the CUDA 13 image.
    One shared GPU is the default type: a line, not a warning."""
    ok = gpu is not None
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (tmp_path / "mib").write_text(mib + "\n")
    (tmp_path / "drv").write_text("".join(f"{driver}\n" for _ in mib.splitlines()) if driver else "")
    (bin_ / "nvidia-smi").write_text(
        f'#!/bin/bash\ncase "$*" in\n  *memory.total*) cat {tmp_path}/mib ;;\n  *driver_version*) cat {tmp_path}/drv ;;\n'
        "esac\n"
    )
    (bin_ / "nvidia-smi").chmod(0o755)
    body = (
        'phase() { echo "[PHASE] $*"; }; run_record() { echo "REC $*"; }\n. "$1"\n'
        'DRIVER_GPU=\nrenderer_gpu_check && echo "driver_gpu=$DRIVER_GPU"'
    )
    r = run_bash(body, HELPER, capture_output=True, text=True, env={"PATH": f"{bin_}:/usr/bin:/bin"})
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    assert (f"REC param nvidia_driver {driver}" in r.stdout) == ok, r.stdout
    assert (f"driver_gpu={gpu}" in r.stdout.splitlines()) == ok, r.stdout
    assert ("[PHASE] renderer: the renderer and the driver share GPU 0" in r.stdout) == (gpu == "0"), r.stdout
    assert "WARNING" not in r.stdout, r.stdout


@pytest.mark.parametrize("driver,shared", [("vavam", "0"), ("alpamayo1_5_1cam", None), ("alpamayo2_edge_1cam", "0")])
def test_alpamayo_1_5_never_shares_the_renderer_s_gpu(tmp_path, driver, shared):
    """The renderer and Alpamayo (1.5) need 96 GB before the guardrail models. VaVAM and Alpamayo 2 Edge (about 12 GiB)
    share the GPU. The default types of stages.py hold the same rule (D35)."""
    assert S.OMNIDREAMS_DRIVER == "vavam" and driver in S.OMNIDREAMS_DRIVERS
    own = S.instance_types("alpasim", {"RENDERER": "omnidreams", "DRIVER": driver}) == S.OMNIDREAMS_ALPAMAYO_TYPES
    assert own == (shared is None)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text(
        '#!/bin/bash\ncase "$*" in\n  *memory.total*) printf "%s\\n" $MIB ;;\n'
        "  *driver_version*) for g in $MIB; do echo 580.95.05; done ;;\nesac\n"
    )
    (bin_ / "nvidia-smi").chmod(0o755)
    body = (
        'phase() { echo "[PHASE] $*"; }; run_record() { :; }\n. "$1"\n'
        'DRIVER_GPU=\nrenderer_gpu_check && echo "driver_gpu=$DRIVER_GPU"'
    )
    for mib, gpu in (("97887", shared), ("97887 97887", "1")):
        env = {"PATH": f"{bin_}:/usr/bin:/bin", "DRIVER": driver, "MIB": mib}
        r = run_bash(body, HELPER, capture_output=True, text=True, env=env)
        assert (r.returncode == 0) == (gpu is not None), r.stdout + r.stderr
        if gpu is not None:
            assert f"driver_gpu={gpu}" in r.stdout.splitlines(), r.stdout
            continue
        fail = next(line for line in r.stdout.splitlines() if line.startswith("[PHASE] FAIL:"))
        assert f"DRIVER={driver} needs 2 GPUs of 80 GB or more" in fail, fail
        assert f"--types {' '.join(S.OMNIDREAMS_ALPAMAYO_TYPES)}" in fail, fail
        assert f"the default DRIVER={S.OMNIDREAMS_DRIVER}" in fail, fail
        assert "share GPU 0" not in r.stdout, r.stdout


def test_a_plugin_named_like_alpamayo_keeps_the_plugin_rules(tmp_path):
    """The runner cannot know a plugin's memory, so only the built-in OMNIDREAMS_OWN_GPU_DRIVER gets a GPU of its own
    (D32)."""
    params = {"RENDERER": "omnidreams", "DRIVER": "alpamayo_ft", "DRIVER_PLUGIN": "s3://b/models/alpasim/x/x.whl"}
    assert S.instance_types("alpasim", params) == S.OMNIDREAMS_TYPES
    no_plugin = {k: v for k, v in params.items() if k != "DRIVER_PLUGIN"} | {"DRIVER": S.OMNIDREAMS_OWN_GPU_DRIVER}
    assert S.instance_types("alpasim", no_plugin) == S.OMNIDREAMS_ALPAMAYO_TYPES
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text(
        '#!/bin/bash\ncase "$*" in\n  *memory.total*) echo 97887 ;;\n  *driver_version*) echo 580.95.05 ;;\nesac\n'
    )
    (bin_ / "nvidia-smi").chmod(0o755)
    body = 'phase() { echo "[PHASE] $*"; }; run_record() { :; }\n. "$1"\nDRIVER_GPU=\nrenderer_gpu_check && echo "driver_gpu=$DRIVER_GPU"'
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "DRIVER": params["DRIVER"], "DRIVER_PLUGIN": params["DRIVER_PLUGIN"]}
    r = run_bash(body, HELPER, capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "driver_gpu=0" in r.stdout.splitlines(), r.stdout + r.stderr


@pytest.mark.parametrize("cap,warned", [("12.0", False), ("9.0", False), ("8.0", True), ("", False)])
def test_the_gpu_check_warns_for_a_gpu_older_than_hopper_and_takes_it(tmp_path, cap, warned):
    """OmniDreams' model card lists Blackwell and Hopper, so an older GPU gets a warning, not a refusal."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text(
        '#!/bin/bash\ncase "$*" in\n  *memory.total*) printf "81559\\n81559\\n" ;;\n'
        '  *driver_version*) printf "580.95.05\\n580.95.05\\n" ;;\n'
        '  *compute_cap*) [ -z "$CAP" ] || printf "%s\\n%s\\n" "$CAP" "$CAP" ;;\nesac\n'
    )
    (bin_ / "nvidia-smi").chmod(0o755)
    body = 'phase() { echo "[PHASE] $*"; }; run_record() { :; }\n. "$1"\nDRIVER_GPU=\nrenderer_gpu_check'
    r = run_bash(body, HELPER, capture_output=True, text=True, env={"PATH": f"{bin_}:/usr/bin:/bin", "CAP": cap})
    assert r.returncode == 0, r.stdout + r.stderr
    warning = [line for line in r.stdout.splitlines() if "WARNING" in line]
    assert warning == (
        [
            f"[PHASE] WARNING: GPU 0 has compute capability {cap}: the renderer may not run; OmniDreams lists "
            "Blackwell or Hopper (the default g7e types)"
        ]
        if warned
        else []
    ), r.stdout


def test_the_dry_run_check_reads_the_scene_cache_dry_run_and_writes_that_cache_no_more(tmp_path):
    """The cache preparation's dry run ran under the cache's .download.lock: a second one would write the cache
    outside the lock (D14)."""
    (tmp_path / ".local/bin").mkdir(parents=True)
    calls = tmp_path / "calls"
    (tmp_path / ".local/bin/uv").write_text('#!/bin/bash\necho "uv $*" >> "$CALLS"\n')
    (tmp_path / ".local/bin/uv").chmod(0o755)
    body = (
        'phase() { echo "[PHASE] $*"; }; sudo() { echo "sudo $*" >> "$CALLS"; }\n. "$1"\n'
        "OMNIDREAMS_IMAGE=img DRIVER_GPU=0 PIN_DRIVER_PLUGIN_PIP=pyyaml==6.0.2\n"
        'renderer_dryrun_check ${REUSE:+--reuse "$REUSE"} "$HOME/check" vavam_video_model deploy=managed_flashdreams '
        '"$SCENES" && echo ok'
    )
    prep = tmp_path / "tutorial-scene-prep"
    for reuse, scenes in (
        (prep, "scenes.scene_cache=/mnt/cache/alpasim/nre-artifacts"),
        ("", "scenes.limit_to_first_n=1"),
    ):
        calls.write_text("")
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "CALLS": str(calls),
            "RENDERER_HOME": str(tmp_path),
            "RENDERER_CODE": str(DIR),
            "REUSE": str(reuse),
            "SCENES": scenes,
        }
        r = run_bash(body, HELPER, capture_output=True, text=True, env=env)
        assert r.stdout.splitlines()[-1] == "ok", r.stdout + r.stderr
        log = calls.read_text().splitlines()
        wizard = [line for line in log if "alpasim_wizard" in line]
        (checked,) = [line for line in log if f"{DIR / 'check.py'} dryrun" in line]
        if reuse:
            assert wizard == [] and f"dryrun {prep} --image img" in checked, log
        else:
            assert len(wizard) == 1 and wizard[0].endswith(f"wizard.dry_run=true wizard.log_dir={tmp_path}/check"), log
            assert f"dryrun {tmp_path}/check --image img" in checked, log


def test_the_flashdreams_checkout_leaves_out_the_code_that_the_renderer_never_runs(tmp_path):
    """RENDERER_LEFT_OUT stays out even as git objects, so it never reaches the image. hy_worldplay's pyproject.toml
    stays for uv sync --locked."""
    left = re.search(r'^RENDERER_LEFT_OUT="([^"]*)"', HELPER.read_text(), re.M).group(1).split()
    assert "integrations_v2/hy_worldplay/impl" in left
    src = tmp_path / "flashdreams"
    files = {
        "integrations_v2/hy_worldplay/pyproject.toml": "[project]\n",
        "integrations_v2/omnidreams/config.py": "X = 1\n",
        **{f"{p}/_pose.py": f"# left out {p}\n" for p in left},
    }
    for rel, text in files.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(text)
    git("init", "-q", cwd=src)
    git("config", "uploadpack.allowFilter", "true", cwd=src)
    git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=src)
    git("add", ".", cwd=src)
    git("commit", "-qm", "tree", cwd=src)
    rev = git("rev-parse", "HEAD", cwd=src)
    blobs = [git("rev-parse", f"HEAD:{p}/_pose.py", cwd=src) for p in left]
    body = (
        'phase() { echo "[PHASE] $*"; }; timeout() { shift; "$@"; }\n. "$1"\n'  # macOS has no coreutils timeout
        '# shellcheck disable=SC2086\nrenderer_checkout "$2" "$3" "$4" $RENDERER_LEFT_OUT'
    )
    dst = tmp_path / "ctx/flashdreams"
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), **GIT_ENV}
    r = run_bash(body, HELPER, f"file://{src}", dst, rev, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    got = sorted(str(p.relative_to(dst)) for p in dst.rglob("*") if p.is_file() and ".git" not in p.parts)
    assert got == ["integrations_v2/hy_worldplay/pyproject.toml", "integrations_v2/omnidreams/config.py"]
    missing = git("rev-list", "--objects", "--missing=print", "HEAD", cwd=dst).splitlines()  # fetches nothing
    assert {f"?{b}" for b in blobs} <= set(missing), missing
    r = run_bash(body, HELPER, f"file://{src}", tmp_path / "other", "0" * 40, capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "FAIL: cannot check out" in r.stdout, r.stdout


# --- decision 2: the guardrail proxy fails closed ------------------------------------------------------------------
STAND_IN = """
import numpy as np
FAIL = {fail!r}
class Runner: pass
def create_text_guardrail_runner(offload_model_to_cpu=False, *, raise_on_error=False):
    if FAIL == "runner": raise RuntimeError("no model")
    return Runner()
def create_video_guardrail_runner(offload_model_to_cpu=False):
    return Runner()
def run_text_guardrail(prompt, runner):
    if "boom" in prompt: raise RuntimeError("check failed")
    if "hang" in prompt: __import__("time").sleep(120)
    return "unsafe" not in prompt
def run_video_guardrail(frames, runner):
    if frames[0, 0, 0, 0] == 7: return None
    return np.zeros_like(frames)
"""


class Aborted(Exception):
    pass


class Context:
    def abort(self, code, details):
        raise Aborted(code, details)


class Upstream:
    """A FlashDreams server stub."""

    def __init__(self, reply=None):
        self.calls, self.reply = [], reply

    def _call(self, name, request):
        self.calls.append((name, request))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def start_session(self, request, timeout):
        return self._call("start_session", request)

    def render_video_chunk(self, request, timeout):
        return self._call("render_video_chunk", request)


def _guard(tmp_path: Path, fail: str = "", timeout_s: float = 900) -> tuple[proxy.Guard, subprocess.Popen]:
    (tmp_path / "presets.py").write_text(STAND_IN.format(fail=fail))
    worker = popen_python(
        GUARD, "--presets-module", tmp_path / "presets.py", stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    return proxy.Guard(worker, proxy.load_worker_module(str(GUARD)), timeout_s), worker


def _image(value: int, fmt: int) -> types.SimpleNamespace:
    buf = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8), "RGB").save(buf, format=proxy.FORMATS.get(fmt, "PNG"))
    return types.SimpleNamespace(data=buf.getvalue(), format=fmt)


def _chunk(*images, hdmap=()) -> types.SimpleNamespace:
    cam = types.SimpleNamespace(
        camera_logical_id="camera_front_wide_120fov", rgb_frames=list(images), hdmap_condition_frames=list(hdmap)
    )
    return types.SimpleNamespace(camera_outputs=[cam])


def _session(positive: str, negative: str = "") -> types.SimpleNamespace:
    return types.SimpleNamespace(text_prompt=types.SimpleNamespace(positive=positive, negative=negative), random_seed=7)


STATUS = types.SimpleNamespace(FAILED_PRECONDITION="FAILED_PRECONDITION", UNAVAILABLE="UNAVAILABLE")


def test_the_proxy_passes_only_checked_prompts_and_blurred_frames(tmp_path):
    """The server's own seed applies. The HD map frames go through the face blur too."""
    guard, worker = _guard(tmp_path)
    try:
        up = Upstream(reply="session-1")
        p = proxy.Proxy(up, guard, STATUS, 10)
        req = _session("a quiet street at noon", "blurry")
        assert p.start_session(req, Context()) == "session-1"
        assert up.calls == [("start_session", req)] and req.random_seed == 0 and not p.failed.is_set()
        up.reply = _chunk(_image(200, 2), _image(180, 2), hdmap=[_image(90, 1)])
        out = p.render_video_chunk("chunk", Context())
        frames = [img for cam in out.camera_outputs for img in (*cam.rgb_frames, *cam.hdmap_condition_frames)]
        assert [f.format for f in frames] == [2, 2, 1]
        assert all(np.asarray(Image.open(io.BytesIO(f.data))).max() <= 2 for f in frames)  # the stand-in's blur
    finally:
        guard.close()


@pytest.mark.parametrize(
    "call,arg",
    [
        ("start_session", _session("unsafe street")),
        ("start_session", _session("a street", "boom")),  # an error of the check is no pass
        ("start_session", _session("  ")),  # the server's built-in prompt is not checked
        ("render_video_chunk", _chunk(_image(7, 1))),  # the face blur refuses the frames
        ("render_video_chunk", _chunk(_image(100, 4))),  # a format that the proxy cannot check
        ("render_video_chunk", _chunk(types.SimpleNamespace(data=b"not an image", format=2))),
        ("render_video_chunk", _chunk()),
    ],
)
def test_the_proxy_fails_closed(tmp_path, call, arg):
    """Any verdict but pass ends the proxy, and main then stops the container and the run."""
    guard, worker = _guard(tmp_path)
    try:
        up = Upstream(reply=arg if call == "render_video_chunk" else "session-1")
        p = proxy.Proxy(up, guard, STATUS, 10)
        with pytest.raises(Aborted) as e:
            getattr(p, call)(arg if call == "start_session" else "chunk", Context())
        assert e.value.args[0] == "FAILED_PRECONDITION" and p.failed.is_set()
        assert up.calls == ([] if call == "start_session" else [("render_video_chunk", "chunk")])
    finally:
        guard.close()


def test_a_gone_worker_or_server_fails_every_call(tmp_path):
    (tmp_path / "presets.py").write_text(STAND_IN.format(fail="runner"))
    failing = popen_python(
        GUARD, "--presets-module", tmp_path / "presets.py", stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    with pytest.raises(proxy.GuardError):
        proxy.Guard(failing, proxy.load_worker_module(str(GUARD)))
    assert failing.wait(timeout=30) == 2
    guard, worker = _guard(tmp_path)
    up = Upstream(reply=RuntimeError("server down"))
    p = proxy.Proxy(up, guard, STATUS, 10)
    with pytest.raises(Aborted) as e:
        p.render_video_chunk("chunk", Context())
    assert e.value.args[0] == "UNAVAILABLE"
    worker.kill()
    worker.wait(timeout=30)
    assert not guard.alive()
    with pytest.raises(Aborted) as e:
        proxy.Proxy(Upstream(reply="s"), guard, STATUS, 10).start_session(_session("a street"), Context())
    assert e.value.args[0] == "FAILED_PRECONDITION"


class _Alive:
    stdin = stdout = None

    def poll(self):
        return None

    def kill(self):
        pass


def test_a_proxy_that_cannot_load_ends_with_an_end_line_that_names_the_error(monkeypatch, capsys):
    """Without the FlashDreams venv grpc does not load. The runner's renderer_stopped reads the END line."""
    import signal

    monkeypatch.setattr(signal, "signal", lambda *a: None)  # main sets the SIGTERM handler of its own process
    argv = ["--host", "127.0.0.1", "--port", "1", "--guard-python", sys.executable, "--guard-script", str(GUARD)]
    assert proxy.main([*argv, "--", "server"]) == 4
    (line,) = [x for x in capsys.readouterr().err.splitlines() if x.startswith(proxy.END_MARK)]
    assert line.startswith("guard_proxy: END: the proxy failed: ModuleNotFoundError: No module named"), line


def test_a_malformed_guardrail_reply_ends_the_proxy():
    """The log marks it END, because no check ran."""
    replies = iter([{"ready": True}, [], {"verdict": "pass", "shape": [1, 8]}])
    proto = types.SimpleNamespace(
        read_message=lambda stream: next(replies), write_message=lambda *a: None, read_exact=lambda stream, n: b""
    )
    guard = proxy.Guard(_Alive(), proto)
    for call, arg in (("start_session", _session("a street")), ("render_video_chunk", "chunk")):
        p = proxy.Proxy(Upstream(reply=_chunk(_image(100, 2))), guard, STATUS, 10)
        with pytest.raises(Aborted) as e:
            getattr(p, call)(arg, Context())
        assert e.value.args[0] == "FAILED_PRECONDITION" and "malformed" in e.value.args[1] and p.failed.is_set()
    with pytest.raises(proxy.GuardError, match="malformed"):  # nor does the proxy start
        proxy.Guard(_Alive(), types.SimpleNamespace(read_message=lambda stream: ["ready"]))


def test_the_runner_fails_the_run_on_a_guardrail_stop_and_on_an_end_of_the_server(tmp_path):
    """A failed check is a STOP. An END means that no check ran: a relaunch can help."""
    server = types.SimpleNamespace(poll=lambda: 1, returncode=1)
    fake = types.SimpleNamespace(insecure_channel=lambda *a, **k: None)
    stubs = types.SimpleNamespace(video_model_pb2_grpc=types.SimpleNamespace(WorldModelServiceStub=lambda ch: None))
    with pytest.raises(proxy.ServerError, match="ended"):
        proxy.wait_upstream(fake, stubs, server, 50051, time.monotonic() + 60)
    assert (proxy.STOP_MARK, proxy.END_MARK) == ("guard_proxy: STOP", "guard_proxy: END")
    assert issubclass(proxy.WorkerError, proxy.GuardError)
    assert proxy.mark(proxy.WorkerError("the guardrail worker is gone")) == "END"
    assert proxy.mark(proxy.GuardError("text guardrail verdict: fail")) == "STOP"
    # a server reply that no check can read
    assert issubclass(proxy.OutputError, proxy.GuardError)
    with pytest.raises(proxy.OutputError) as e:
        proxy.decode(b"not an image", 2)
    assert proxy.mark(e.value) == "END"
    (tmp_path / "txt-logs").mkdir()
    for line, cause in (
        ("guard_proxy: STOP: text guardrail verdict: fail", "the Cosmos guardrails stopped"),
        ("guard_proxy: END: the FlashDreams server ended (exit 1)", "the FlashDreams server of the renderer ended"),
        ("", None),
    ):
        (tmp_path / "txt-logs" / "renderer-0.log").write_text(line + "\n")
        body = 'phase() { echo "$*"; }\n. "$1"\nrenderer_stopped "$2/wizard-output.log" "$2" && echo failed'
        r = run_bash(body, HELPER, tmp_path, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
        if cause:
            assert "failed" in r.stdout and cause in r.stdout, r.stdout + r.stderr
        else:
            assert "failed" not in r.stdout and "FAIL" not in r.stdout, r.stdout + r.stderr


def test_a_worker_that_does_not_answer_in_time_fails_the_call_and_is_stopped(tmp_path):
    """A hung check must not hold the GPU instance."""
    guard, worker = _guard(tmp_path, timeout_s=2)
    up = Upstream(reply="session-1")
    p = proxy.Proxy(up, guard, STATUS, 10)
    with pytest.raises(Aborted) as e:
        p.start_session(_session("a street where the check would hang"), Context())
    assert e.value.args[0] == "FAILED_PRECONDITION" and "in time" in e.value.args[1] and p.failed.is_set()
    assert worker.wait(timeout=30) != 0 and up.calls == []


# --- D33: the camera of a scene from your drives: the model sees its FTheta camera, AlpaSim the scene's own -----------
def _scene_camera(tmp_path: Path) -> tuple[Path, dict]:
    """The converter's --scene-camera files of PINHOLE, fitted."""
    from test_omnidreams_scene import PINHOLE, T_SENSOR_RIG

    m = scene.scene_model({"camera_model": PINHOLE})
    fitted = scene.fit_ftheta(m)
    runtime = scene.at_scene_size(fitted["model"], fitted["letterbox"], 640, 480)
    files = scene.proxy_files(
        scene.sensor_json(runtime, T_SENSOR_RIG),
        scene.sensor_json(fitted["model"], T_SENSOR_RIG),
        scene.camera_maps(m, fitted),
    )
    d = tmp_path / "scene-camera"
    d.mkdir(parents=True)
    for name, data in files.items():
        (d / name).write_bytes(data)
    return d, json.loads(files["camera.json"])


def _spec(v: dict, logical_id: str = check.CAMERA, model: str = "ftheta_param") -> types.SimpleNamespace:
    """A CameraSpec of AlpaSim's session from camera.json's FTheta values."""
    f = types.SimpleNamespace(
        principal_point_x=v["principal_point_x"],
        principal_point_y=v["principal_point_y"],
        reference_poly=proxy.ANGLE_TO_PIXELDIST,
        pixeldist_to_angle_poly=[],
        angle_to_pixeldist_poly=list(v["angle_to_pixeldist_poly"]),
        linear_cde=types.SimpleNamespace(**dict(zip(("linear_c", "linear_d", "linear_e"), v["linear_cde"]))),
    )
    return types.SimpleNamespace(
        logical_id=logical_id,
        resolution_w=v["resolution_w"],
        resolution_h=v["resolution_h"],
        ftheta_param=f,
        WhichOneof=lambda oneof: model,
    )


def _frame(w: int, h: int, fmt: int = 2) -> types.SimpleNamespace:
    buf = io.BytesIO()
    Image.fromarray(np.full((h, w, 3), 120, np.uint8), "RGB").save(buf, format=proxy.FORMATS[fmt])
    return types.SimpleNamespace(data=buf.getvalue(), format=fmt)


def _hdmap(*names: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.writestr(n, f"bytes of {n}")
    return buf.getvalue()


def _scene_session(runtime: dict, specs=None, frame=None, hdmap=None) -> types.SimpleNamespace:
    req = _session("a quiet street at noon")
    req.camera_specs = [_spec(runtime)] if specs is None else specs
    req.rig_to_camera = ["pose"] * len(req.camera_specs)
    req.initial_frames = [frame or _frame(640, 480)]
    world = _hdmap("own-1.calibration_estimate.parquet", "own-1.road_boundary.parquet") if hdmap is None else hdmap
    req.static_world_map = types.SimpleNamespace(hdmap_parquets=world)
    return req


def test_the_proxy_gives_the_model_its_camera_and_alpasim_the_scene_camera(tmp_path):
    """The server gets the model's camera in the spec, first frame and map calibration."""
    folder, doc = _scene_camera(tmp_path)
    cam = proxy.SceneCamera(str(folder))
    guard, worker = _guard(tmp_path)
    try:
        up = Upstream(reply="session-1")
        p = proxy.Proxy(up, guard, STATUS, 10, cam)
        assert p.start_session(_scene_session(doc["runtime"]), Context()) == "session-1"
        (_, sent), want = up.calls[0], doc["model"]
        assert proxy._same(proxy._spec(sent.camera_specs[0]), want)  # the model's camera, as AlpaSim would parse it
        assert Image.open(io.BytesIO(sent.initial_frames[0].data)).size == (1280, 704)
        with zipfile.ZipFile(io.BytesIO(sent.static_world_map.hdmap_parquets)) as z:
            assert (
                z.read("own-1.calibration_estimate.parquet") == (folder / "calibration_estimate.parquet").read_bytes()
            )
            assert z.read("own-1.road_boundary.parquet") == b"bytes of own-1.road_boundary.parquet"
        up.reply = _chunk(_frame(1280, 704), _frame(1280, 704, 1))
        out = p.render_video_chunk("chunk", Context())
        frames = out.camera_outputs[0].rgb_frames
        assert [(Image.open(io.BytesIO(f.data)).size, f.format) for f in frames] == [((640, 480), 2), ((640, 480), 1)]
        assert not p.failed.is_set()
    finally:
        guard.close()


def _bad_spec(runtime: dict, **change) -> list:
    return [_spec({**runtime, **change})]


@pytest.mark.parametrize(
    "call,bad",
    [
        ("start_session", lambda rt: {"specs": _bad_spec(rt, principal_point_x=rt["principal_point_x"] + 1)}),
        ("start_session", lambda rt: {"specs": _bad_spec(rt, resolution_w=1280, resolution_h=704)}),
        ("start_session", lambda rt: {"specs": [_spec(rt), _spec(rt)]}),  # the one camera of the converted scene
        ("start_session", lambda rt: {"specs": [_spec(rt, "camera_cross_left_120fov")]}),
        ("start_session", lambda rt: {"specs": [_spec(rt, model="opencv_pinhole_param")]}),
        ("start_session", lambda rt: {"frame": _frame(1280, 704)}),  # a first frame of another size
        ("start_session", lambda rt: {"hdmap": _hdmap("own-1.road_boundary.parquet")}),  # no calibration in the map
        ("start_session", lambda rt: {"hdmap": b"not a zip"}),
        ("render_video_chunk", lambda rt: _chunk(_frame(640, 480))),  # not the model's size
        (
            "render_video_chunk",
            lambda rt: types.SimpleNamespace(
                camera_outputs=[
                    types.SimpleNamespace(
                        camera_logical_id="camera_cross_left_120fov",
                        rgb_frames=[_frame(1280, 704)],
                        hdmap_condition_frames=[],
                    )
                ]
            ),
        ),  # fmt: skip
    ],
)
def test_the_proxy_with_a_scene_camera_fails_closed(tmp_path, call, bad):
    """A mismatch is an END: no re-projection can run."""
    folder, doc = _scene_camera(tmp_path)
    guard, worker = _guard(tmp_path)
    try:
        arg = bad(doc["runtime"])
        up = Upstream(reply=arg if call == "render_video_chunk" else "session-1")
        p = proxy.Proxy(up, guard, STATUS, 10, proxy.SceneCamera(str(folder)))
        with pytest.raises(Aborted) as e:
            getattr(p, call)(_scene_session(doc["runtime"], **arg) if call == "start_session" else "chunk", Context())
        assert e.value.args[0] == "FAILED_PRECONDITION" and p.failed.is_set()
        assert up.calls == ([] if call == "start_session" else [("render_video_chunk", "chunk")])
    finally:
        guard.close()


def test_the_proxy_does_not_start_on_camera_files_that_do_not_read(tmp_path):
    """The proxy reads the converter's files before its children start."""
    for i, change in enumerate(
        (
            lambda d, doc: (d / "maps.npz").write_bytes((d / "maps.npz").read_bytes()[:-8] + b"\0" * 8),  # not named
            lambda d, doc: (d / "camera.json").write_text(json.dumps({**doc, "camera": "camera_cross_left_120fov"})),
            lambda d, doc: (d / "maps.npz").unlink(),
        )
    ):
        folder, doc = _scene_camera(tmp_path / str(i))
        proxy.SceneCamera(str(folder))  # as written: it reads
        change(folder, doc)
        with pytest.raises(proxy.CameraError) as e:
            proxy.SceneCamera(str(folder))
        assert proxy.mark(e.value) == "END"


# --- D6, D14: the renderer service and the dry-run check ---------------------------------------------------------
def _renderer_args(env: dict[str, str] | None = None) -> list[str]:
    r = run_bash(
        '. "$1"\nOMNIDREAMS_IMAGE=pai-omnidreams-renderer:t\nrenderer_wizard_args || exit 1\nprintf "%s\\n" "${RENDERER_ARGS[@]}"',
        HELPER,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", **PINS, **(env or {})},
    )
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout.splitlines()


def _hydra_list(value: str) -> list[str]:
    assert value.startswith("[") and value.endswith("]"), value
    return re.findall(r"'([^']*)'", value)


def _service(args: list[str], key: str) -> str:
    return next(a.split("=", 1)[1] for a in args if a.startswith(f"services.renderer.{key}="))


def test_the_renderer_service_comes_from_the_pins():
    args = _renderer_args()
    words = _hydra_list(_service(args, "command"))
    server = words[words.index("--") + 1 :]
    assert server == [
        "/opt/flashdreams/bin/python", "-m", "omnidreams.impl.grpc.server",
        "--pipeline_config_name", PINS["PIN_OMNIDREAMS_PIPELINE_CONFIG"], "--host", "127.0.0.1", "--port", "50051",
        "--seed_for_every_rollout", PINS["PIN_OMNIDREAMS_SEED"], "--output_format", "jpeg", "--jpeg_quality", "90",
    ]  # fmt: skip
    assert words[:3] == ["/opt/flashdreams/bin/python", "-I", "/opt/pai-renderer/guard_proxy.py"]
    parsed = proxy.parse([w.replace("{port}", "6000") for w in words[3:]])
    assert (parsed.host, parsed.port, parsed.upstream_port, parsed.server) == (UNSPECIFIED, 6000, 50051, server)
    assert not {k for k in proxy.guard_env(parsed.guard_env) if "TOKEN" in k}
    env = _hydra_list(_service(args, "environments"))
    assert "HF_HUB_OFFLINE=1" in env and not [e for e in env if "TOKEN" in e.split("=")[0]]
    assert all(v.endswith(":ro") for v in _hydra_list(_service(args, "volumes")))
    assert {"runtime.endpoints.renderer.n_concurrent_rollouts=1", "+chunking=8frame"} <= set(args)
    assert _service(args, "image") == "pai-omnidreams-renderer:t"


def _compose(runner_command: str, **renderer) -> dict:
    """docker-compose.yaml as AlpaSim's compose writer makes it (the wizard's port for {port})."""
    gpu = lambda n: {"resources": {"reservations": {"devices": [{"driver": "nvidia", "device_ids": [n]}]}}}  # noqa: E731
    svc = {
        "networks": ["microservices_network"],
        "image": "pai-omnidreams-renderer:t",
        "volumes": ["/home/ubuntu/pai-omnidreams/hf:/pai/hf:ro"],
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
        {"volumes": ["/home/ubuntu/pai-omnidreams/hf:/pai/hf"]},
        {"deploy": None},
        {"command": ["-c", "umask 0000\n/opt/flashdreams/bin/python -m omnidreams.impl.grpc.server --host 0.0.0.0"]},
    ],
)
def test_the_dry_run_check_takes_only_the_renderer_that_the_runner_set(change):
    """The compose service must be exactly what the runner set: each change fails (D14)."""
    words = _hydra_list(_service(_renderer_args(), "command"))
    err = check.compose_errors(_compose(" ".join(words), **change), "pai-omnidreams-renderer:t", " ".join(words), 1)
    assert (err == []) == (change == {}), err
    # one shared GPU: the driver beside the renderer on GPU 0 (renderer_gpu_check), and only there
    shared = _compose(" ".join(words))
    shared["services"]["driver-0"]["deploy"] = shared["services"]["renderer-0"]["deploy"]
    assert check.compose_errors(shared, "pai-omnidreams-renderer:t", " ".join(words), 0) == []
    assert check.compose_errors(shared, "pai-omnidreams-renderer:t", " ".join(words), 1)


# The 8-frame chunking's force-GT time (AlpaSim chunking/8frame.yaml at ALPASIM_REF)
CHUNKING_FORCE_GT_US = 2_033_313


def _wizard_config(force_gt_us: int = CHUNKING_FORCE_GT_US, **wizard) -> dict:
    """The dry run's wizard-config.yaml. `wizard`: more keys of its wizard block."""
    return {
        "runtime": {
            "renderer": {"kind": "video_model", "video_model_config": {**check.CHUNKS, "text_prompt_positive": "road"}},
            "simulation_config": {
                "control_timestep_us": check.CHUNKS["chunk_frames"] * check.FRAME_US,
                "force_gt_duration_us": force_gt_us,
            },
            "endpoints": {"renderer": {"n_concurrent_rollouts": 1}},
        },
        "wizard": {"debug_flags": {"use_localhost": False}, "run_mode": "ONESHOT", **wizard},
        "services": {"renderer": {"image": "img"}},
    }


# A warm-up of the first chunk and 9 chunks (77 frames)
A2E_FORCE_GT_US = 2_566_641


@pytest.mark.parametrize(
    "preset,subsample,context,force_gt,plugin,ok",
    [
        ("alpamayo1_5_1cam", 3, 4, CHUNKING_FORCE_GT_US, False, True),
        ("vavam_video_model", 1, 1, CHUNKING_FORCE_GT_US, False, True),
        ("alpamayo1_5_1cam", 1, 4, CHUNKING_FORCE_GT_US, False, False),
        ("vavam", 1, 1, CHUNKING_FORCE_GT_US, False, False),
        # Alpamayo 2 Edge's own config (D35): 10 Hz, and 24 frames need (24-1)*3+1 = 70
        ("alpamayo2_edge_1cam", 3, 24, A2E_FORCE_GT_US, True, True),
        ("alpamayo2_edge_1cam", 1, 24, A2E_FORCE_GT_US, True, False),
        ("alpamayo2_edge_1cam", 3, 24, CHUNKING_FORCE_GT_US, True, False),  # 61 frames: the first plan is empty
        ("alpamayo2_edge_1cam", 3, 24, A2E_FORCE_GT_US - 266_664, True, False),  # 69 frames
        # a plugin of your own: the runner sets no warm-up, so the check leaves it to the run
        ("own_student", 3, 30, CHUNKING_FORCE_GT_US, True, True),
    ],
)
def test_the_dry_run_check_takes_the_frame_subsample_of_the_driver_preset(
    preset, subsample, context, force_gt, plugin, ok
):
    """Alpamayo reads every third frame (10 Hz). driver=vavam is refused: it asks for a pinhole view. The warm-up must
    hold (context_length - 1) x subsample + 1 frames (AlpaSim frame_cache)."""
    driver = {"inference": {"use_cameras": [check.CAMERA], "subsample_factor": subsample, "context_length": context}}
    cfg = _wizard_config(force_gt)
    cfg["runtime"]["simulation_config"]["cameras"] = [{"logical_id": check.CAMERA}]
    err = check.config_errors(cfg, driver, "img", preset, plugin=plugin)
    assert (err == []) == ok, err
    if force_gt != A2E_FORCE_GT_US and subsample == 3 and plugin and not ok:
        assert any("the warm-up (force_gt_duration_us" in e for e in err), err


def test_the_runner_gives_alpamayo_2_edge_its_frame_subsample_and_warm_up():
    """The driver's subsample and warm-up come after +chunking=8frame, so they win over the chunking and the driver
    config (D35)."""
    import yaml

    args = _renderer_args({"DRIVER": "alpamayo2_edge_1cam"})
    i = args.index("+chunking=8frame")
    tail = dict(a.split("=", 1) for a in args[i + 1 :])
    assert set(tail) == {"driver.inference.subsample_factor", "runtime.simulation_config.force_gt_duration_us"}, args
    sub = int(tail["driver.inference.subsample_factor"])
    gt = int(tail["runtime.simulation_config.force_gt_duration_us"])
    assert sub == check.SUBSAMPLE["alpamayo2_edge_1cam"]
    # AlpaSim's timing check takes the first chunk, then whole chunks
    first, chunk = (check.CHUNKS[k] * check.FRAME_US for k in ("first_chunk_frames", "chunk_frames"))
    assert (gt - first) % chunk == 0
    cfg = _wizard_config(gt)
    cfg["runtime"]["simulation_config"]["cameras"] = [{"logical_id": check.CAMERA}]
    # the driver's own context_length must fit the runner's warm-up
    own = ROOT / "scripts/alpasim_a2e_driver/plugin/pai_alpamayo2_edge/configs/driver/alpamayo2_edge_1cam.yaml"
    driver = yaml.safe_load(own.read_text())
    driver["inference"]["subsample_factor"] = sub
    assert check.config_errors(cfg, driver, "img", "alpamayo2_edge_1cam", plugin=True) == []
    for env in ({}, {"DRIVER": "vavam"}, {"DRIVER": "alpamayo1_5_1cam"}):
        assert _renderer_args(env)[-1] == "+chunking=8frame", env


@pytest.mark.parametrize(
    "runtime_cams,extra,use,ok",
    [
        ([check.CAMERA], [], [check.CAMERA], True),
        ([check.CAMERA], None, [check.CAMERA], True),  # the runtime's default: no extra camera
        ([check.CAMERA], [], ["camera_cross_left_120fov"], False),  # the driver reads a camera the model does not make
        ([check.CAMERA, "camera_front_tele_30fov"], [], [check.CAMERA], False),  # the runtime renders two
        ([check.CAMERA], [{"logical_id": check.CAMERA, "resolution_hw": [480, 640]}], [check.CAMERA], False),
        (None, [], [check.CAMERA], False),
    ],
)
def test_a_driver_plugin_beside_the_renderer_asks_for_exactly_its_one_camera(runtime_cams, extra, use, ok):
    """The runtime renders only the renderer's camera, and the driver reads exactly that one. The plugin sets its own
    subsample (D32)."""
    cfg = _wizard_config()
    if runtime_cams is not None:
        cfg["runtime"]["simulation_config"]["cameras"] = [
            {"logical_id": c, "height": 480, "width": 640} for c in runtime_cams
        ]
    if extra is not None:
        cfg["runtime"]["extra_cameras"] = extra
    driver = {"inference": {"use_cameras": use, "subsample_factor": 2}}
    err = check.config_errors(cfg, driver, "img", "own_student", plugin=True)
    assert (err == []) == ok, err
    assert all("give the plugin a driver config of that one camera" in e for e in err)
    assert check.config_errors(cfg, driver, "img", "own_student")  # not a built-in preset
    assert (
        check.main(["dryrun", "d", "--image", "i", "--command", "c", "--driver-gpu", "0", "--driver", "p", "-x"]) == 2
    )


@pytest.mark.parametrize(
    "files,ok",
    [
        # its one camera, or none: the dry run reads AlpaSim's configs
        ({"own_student.yaml": f"inference:\n  use_cameras: [{check.CAMERA}]\n"}, True),
        ({"own_student.yaml": "model:\n  model_type: own\n"}, True),
        # an interpolation resolves in the composed config only: the dry run reads it
        ({"own_student.yaml": "inference:\n  use_cameras: ${driver.cams}\n"}, True),
        # another camera of its driver config, after its defaults (Hydra's order: _self_ last when not listed)
        ({"own_student.yaml": "inference:\n  use_cameras: [camera_front_tele_30fov]\n"}, False),
        (
            {
                "own_student.yaml": "defaults: [_self_, own_base]\ninference:\n  use_cameras: [camera_front_tele_30fov]\n",
                "own_base.yaml": f"inference:\n  use_cameras: [{check.CAMERA}]\n",
            },
            True,
        ),
        (
            {
                "own_student.yaml": "defaults: [own_base]\n",
                "own_base.yaml": "inference:\n  use_cameras: [camera_front_wide_120fov, camera_front_tele_30fov]\n",
            },
            False,
        ),
        # its '# @package _global_' files: a second runtime camera, or an extra camera
        (
            {
                "own_student.yaml": "defaults: [own_runtime, _self_]\n",
                "own_runtime.yaml": "# @package _global_\nruntime:\n  simulation_config:\n    cameras:\n"
                f"      - {{logical_id: {check.CAMERA}}}\n      - {{logical_id: camera_front_tele_30fov}}\n",
            },
            False,
        ),
        (
            {
                "own_student.yaml": "defaults: [own_runtime, _self_]\n",
                "own_runtime.yaml": "# @package _global_\nruntime:\n  extra_cameras:\n"
                f"    - {{logical_id: {check.CAMERA}, resolution_hw: [480, 640]}}\n",
            },
            False,
        ),
    ],
)
def test_a_driver_plugin_s_own_config_of_another_camera_stops_before_the_downloads(tmp_path, files, ok):
    """The camera rules, applied before the downloads and build: such a run stops an hour earlier (D32)."""
    (tmp_path / "driver").mkdir()
    for name, text in files.items():
        (tmp_path / "driver" / name).write_text(text)
    err = check.plugin_config_errors(tmp_path, "own_student")
    assert (err == []) == ok, err
    assert all("give the plugin a driver config of that one camera, or run it with RENDERER=nurec" in e for e in err)
    assert check.main(["plugin", str(tmp_path), "own_student"]) == (0 if ok else 1)


def test_the_dry_run_check_keeps_every_session_on_the_guardrail_proxy():
    """The one renderer address is the guardrail proxy: an external or unmanaged one stops the run."""
    driver = {"inference": {"use_cameras": [check.CAMERA], "subsample_factor": 3}}
    assert check.config_errors(_wizard_config(external_services=None), driver, "img", "alpamayo1_5_1cam") == []
    external = _wizard_config(external_services={"renderer": ["10.0.1.5:50051"]})
    assert check.config_errors(external, driver, "img", "alpamayo1_5_1cam")
    managed = {"address": "renderer-0:6000", "managed": True}
    assert check.network_errors({"renderer": {"endpoints": [managed]}}) == []
    for ends in ([managed, {"address": "10.0.1.5:50051", "managed": False}], [], [{**managed, "managed": False}]):
        assert check.network_errors({"renderer": {"endpoints": ends}}), ends


def test_the_pinned_alpasim_has_the_deploy_chunks_and_suite_that_the_renderer_uses(tmp_path):
    """deploy=managed_flashdreams passes HF_TOKEN to the renderer, so the runner replaces its environments."""
    yaml = pytest.importorskip("yaml")
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")

    def show(path: str) -> str:
        return subprocess.run(
            ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{path}"], capture_output=True, text=True, check=True
        ).stdout

    deploy = yaml.safe_load(show("src/wizard/configs/deploy/managed_flashdreams.yaml"))
    assert deploy["runtime"]["renderer"]["kind"] == "video_model"
    assert "HF_TOKEN" in deploy["services"]["renderer"]["environments"]
    chunk = yaml.safe_load(show("src/wizard/configs/chunking/8frame.yaml"))
    vm = chunk["runtime"]["renderer"]["video_model_config"]
    assert (vm["first_chunk_frames"], vm["chunk_frames"]) == (
        check.CHUNKS["first_chunk_frames"],
        check.CHUNKS["chunk_frames"],
    )
    assert chunk["runtime"]["simulation_config"]["control_timestep_us"] == check.CHUNKS["chunk_frames"] * check.FRAME_US
    assert deploy["scenes"]["clip_ids"] == [S.OMNIDREAMS_SCENE]  # the scene of a launch without one
    suite_dir = tmp_path / "scene_suites"
    suite_dir.mkdir()
    for suite in check.SUITES:
        (suite_dir / f"{suite}.csv").write_text(show(f"data/scenes/scene_suites/{suite}.csv"))
    rows, err = check.scene_rows(suite_dir, S.OMNIDREAMS_SCENE)
    first = list(csv.DictReader((suite_dir / f"{check.SUITES[0]}.csv").open()))
    assert err == [] and rows == [(S.OMNIDREAMS_SCENE, next(r["uuid"] for r in first if r["clip_id"] == rows[0][0]))]
    one_cam = yaml.safe_load(show("src/wizard/configs/driver/alpamayo1_5_1cam.yaml"))["inference"]
    vavam = yaml.safe_load(show("src/wizard/configs/driver/vavam.yaml"))["inference"]
    assert "vavam@driver" in yaml.safe_load(show("src/wizard/configs/driver/vavam_video_model.yaml"))["defaults"]
    assert (one_cam["subsample_factor"], vavam["subsample_factor"]) == (
        check.SUBSAMPLE["alpamayo1_5_1cam"],
        check.SUBSAMPLE["vavam_video_model"],
    )
    assert one_cam["use_cameras"] == vavam["use_cameras"] == [check.CAMERA]


# --- D5: the image from the pinned base, on the instance only ------------------------------------------------------
def test_the_renderer_image_is_built_from_the_pinned_base_and_never_leaves_the_instance():
    """The pinned base has the tag of FlashDreams' own base."""
    dockerfile = code_only((DIR / "Dockerfile").read_text())
    assert re.findall(r"^FROM .*$", dockerfile, re.M) == ["FROM ${CUDA_BASE}"]
    assert dockerfile.rstrip().splitlines()[-2:] == ["USER flashdreams", "WORKDIR /workspace/flashdreams"]
    assert not re.search(r"(?i)^#\s*syntax=", (DIR / "Dockerfile").read_text(), re.M)
    assert not re.search(r":latest\b|\b(curl|wget)\b", dockerfile)
    assert re.fullmatch(
        r"nvcr\.io/nvidia/cuda:13\.2\.1-cudnn-devel-ubuntu24\.04@sha256:[0-9a-f]{64}", PINS["PIN_OMNIDREAMS_CUDA_BASE"]
    )
    helper = code_only(HELPER.read_text())
    assert '--build-arg "CUDA_BASE=$PIN_OMNIDREAMS_CUDA_BASE"' in helper
    assert not re.search(r"--network[ =]host|docker (push|tag)\b|\bbuildx\b", helper)


# --- D9: the time budget -----------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "renderer,driver",
    [
        ("omnidreams", "vavam"),
        ("omnidreams", "alpamayo2_edge_1cam"),
        ("nurec", "alpamayo2_edge_1cam"),
        ("nurec", "a2e_robotics_1cam"),
        ("nurec", "vavam"),
    ],
)
def test_the_runner_extends_its_guard_by_what_the_launch_waits_for(tmp_path, renderer, driver):
    """The guard grows by what the launch waits add in stages.py guard_minutes. Nothing to add: no new shutdown
    (D35)."""
    block = re.search(r"^GUARD_ADD_MIN=0\n.*?^fi\n", RUNNER.read_text(), re.S | re.M)
    assert block
    r = run_bash(
        f'sudo() {{ echo "$*"; }}\nGUARD_MIN=170 GUARD_END=1000 RENDERER={renderer} DRIVER={driver}\n'
        + block.group(0)
        + 'echo "end=$GUARD_END"',
        capture_output=True,
        text=True,
    )
    ud, wait = S.guard_minutes("alpasim", {"RENDERER": renderer, "DRIVER": driver})
    extra = wait - ud - S.WAIT_MARGIN_MIN
    assert extra == (S.OMNIDREAMS_GUARD_EXTRA_MIN if renderer == "omnidreams" else 0) + (
        S.A2E_GUARD_EXTRA_MIN if driver in S.PREPARED_DRIVERS else 0
    )
    shutdown = ["shutdown -c", f"shutdown -h +{170 + extra}"] if extra else []
    assert r.stdout.splitlines() == [*shutdown, f"end={1000 + extra * 60}"], r.stdout + r.stderr


# 180: a cold first run fits at typical download and build times. The check before the wizard stops a longer one.
@pytest.mark.parametrize(
    "left_min,prepare_ok,wizard_ok", [(40, False, False), (100, False, True), (180, True, True), (250, True, True)]
)
def test_the_renderer_stops_before_its_downloads_when_the_guard_leaves_too_little_time(
    tmp_path, left_min, prepare_ok, wizard_ok
):
    """The wizard gets at most the time left, and never less than the start-up wait plus one scene's rollouts (D9)."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name in ("sudo", "git"):  # nothing may start when the time is short
        (bin_ / name).write_text(f"#!/bin/bash\necho {name} >> {tmp_path}/started; exit 1\n")
        (bin_ / name).chmod(0o755)
    body = (
        'phase() { echo "[PHASE] $*"; }; run_record() { :; }\n. "$1"\n'
        "GUARD_END=$(( $(date +%s) + 600 + $2 * 60 )); WIZARD_TIMEOUT=90m\n"
        'echo "least=$RENDERER_ROLLOUT_MIN start=$RENDERER_STARTUP_TIMEOUT_S"\n'
        'renderer_wizard_timeout && echo "wizard=$WIZARD_TIMEOUT"\necho ---\nrenderer_prepare'
    )
    env = {"PATH": f"{bin_}:/usr/bin:/bin", **PINS, "RENDERER_HOME": str(tmp_path / "home")}
    r = run_bash(body, HELPER, left_min, capture_output=True, text=True, env=env)
    wizard, prepare = r.stdout.split("---\n")
    least, start = map(int, re.findall(r"^least=(\d+) start=(\d+)$", wizard, re.M)[0])
    assert least * 60 > start
    got = re.search(r"^wizard=(\d+)m$", wizard, re.M)
    assert bool(got) == wizard_ok, wizard
    if got:  # its own timeout, or the time left less 5 minutes for the uploads (a second can pass in between)
        assert int(got.group(1)) in {min(90, left_min - 5), min(90, left_min - 6)}
    assert ("the billing guard leaves" in prepare) == (not prepare_ok), prepare
    started = (tmp_path / "started").read_text().split() if (tmp_path / "started").exists() else []
    assert started == ([] if not prepare_ok else ["sudo"])

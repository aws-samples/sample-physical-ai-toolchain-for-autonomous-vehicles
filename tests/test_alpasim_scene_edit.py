"""Offline checks of the AlpaSim scene edit (SCENE_EDIT=1): the patch, its helpers, the launch paths, the scripts asset.

The `git apply --check` test needs a local AlpaSim clone at the pin (ALPASIM_CLONE), else it skips. It never fetches.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import cfn
from helpers import ALPASIM_PIN, alpasim_clone, batch_launch_env, code_only, git, load_module, pins_env, script_default
from stacks.sfn_runner import stages as S  # same module object as the handler tests (InvalidInput identity)
from test_orchestration_backends import _direct_launch

ROOT = cfn.REPO_ROOT
if str(ROOT / "scripts") not in sys.path:
    sys.path.append(str(ROOT / "scripts"))
import alpasim_batch as AB  # noqa: E402
import scene_edit_usdz as SE  # noqa: E402

PATCH = ROOT / "scripts/patches/alpasim-0fceec9e-scene-edit.patch"
HELPER = ROOT / "scripts/scene_edit.sh"


# --- the patch ---------------------------------------------------------------------------------------------
def test_patch_marks_each_modified_file_and_leaves_fixer_and_guardrails_out():
    text = PATCH.read_text()
    files = re.findall(r"^diff --git a/(\S+) b/", text, re.M)
    assert files, "no file in the patch"
    # Apache-2.0 section 4(b): each changed upstream file says so
    for f in files:
        block = text.split(f"diff --git a/{f} ", 1)[1].split("\ndiff --git ", 1)[0]
        assert "modified by Amazon" in block, f
    assert "fixer" not in text.lower() and "guardrail" not in text.lower(), "the patch touches Fixer or guardrail code"


def test_patch_helper_and_runner_agree_on_the_pin():
    """The helper fetches the patch by its file name."""
    assert _helper_value("SCENE_EDIT_PATCH_NAME") == PATCH.name, "scene_edit.sh names another patch file"
    assert pins_env()["PIN_SCENE_EDIT_BASE"] == ALPASIM_PIN
    for p in ("scripts/run_alpasim.sh", "scripts/desktop_setup.sh"):
        assert script_default(p, "ALPASIM_REF") == ALPASIM_PIN, p


def test_patch_applies_cleanly_at_the_pinned_commit(tmp_path):
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")
    env = {
        **os.environ,
        "GIT_INDEX_FILE": str(tmp_path / "index"),
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_TERMINAL_PROMPT": "0",
    }
    opts = ["-C", str(clone), "-c", "fetch.negotiationAlgorithm=noop"]
    r = subprocess.run(["git", *opts, "read-tree", ALPASIM_PIN], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    # a throw-away index: the clone's working tree and index stay untouched
    r = subprocess.run(
        ["git", *opts, "apply", "--check", "--cached", str(PATCH)], env=env, capture_output=True, text=True
    )
    if r.returncode and re.search(r"promisor|lazy fetch|unable to read|could not fetch", r.stderr, re.I):
        pytest.skip(f"{clone} is a partial clone without the blobs of {ALPASIM_PIN[:12]}")
    assert r.returncode == 0, r.stderr


def _added_function(name: str) -> str:
    """Source of a function the patch adds (its '+' lines)."""
    hunks = re.split(r"^@@[^\n]*\n", PATCH.read_text(), flags=re.M)
    hunk = next(h for h in hunks if f"+def {name}(" in h)
    lines = [l[1:] for l in hunk.splitlines() if l.startswith("+") and not l.startswith("+++")]
    start = next(i for i, l in enumerate(lines) if l.startswith(f"def {name}("))
    end = next((i for i in range(start + 1, len(lines)) if lines[i] and not lines[i][0].isspace()), len(lines))
    return "\n".join(lines[start:end])


def test_patched_parse_asset_replacements(tmp_path):
    path = tmp_path / "asset_replacements.py"
    path.write_text("from __future__ import annotations\n" + _added_function("parse_asset_replacements") + "\n")
    f = load_module("asset_replacements", path).parse_asset_replacements
    assert f(["4:12", " 0 : 7 "]) == (("4", "12"), ("0", "7"))
    assert f([]) == () and f(None) == ()
    for bad in (["4"], ["4:"], [":12"], ["4:12:1"], ["4:4"], ["4:12", "4:7"]):
        with pytest.raises(ValueError):
            f(bad)


# --- scripts/scene_edit.sh ---------------------------------------------------------------------------------
# each value is an argument, never shell code
_CALL = 'set -u; . "$1"; shift; "$@"'
# prints the image, the argument count, then each argument, one per line
_WIZARD = (
    'set -u; . "$1"; scene_edit_wizard_args "$PWD" || exit; set +u; '
    'printf "%s\\n" "$SCENE_EDIT_IMAGE" "${#SCENE_EDIT_ARGS[@]}" "${SCENE_EDIT_ARGS[@]}"'
)


def _sh_env(env: dict | None) -> dict:
    e = {
        k: v
        for k, v in os.environ.items()
        if k not in ("SCENE_EDIT", "ASSET_SWAP", "EXCLUDE_OBJECTS", "NAV_TEXT", "ASSET_SWAP_SCALE", "ALLOW_UNPINNED")
    }
    e.update(pins_env())  # the runner and the desktop load pins.env before they source the helper
    e.update(env or {})
    return e


def _sh(words: tuple, env: dict | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Run a helper function and its arguments."""
    return subprocess.run(
        ["bash", "-c", _CALL, "_", str(HELPER), *map(str, words)],
        env=_sh_env(env),
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _wizard_args(cwd: Path, env: dict | None = None) -> tuple[str, list[str]]:
    """(SCENE_EDIT_IMAGE, SCENE_EDIT_ARGS) after scene_edit_wizard_args in `cwd`."""
    r = subprocess.run(
        ["bash", "-c", _WIZARD, "_", str(HELPER)], env=_sh_env(env), cwd=cwd, capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    image, n, *args = r.stdout.split("\n")[:-1]
    assert int(n) == len(args), r.stdout
    return image, args


def _helper_value(name: str) -> str:
    r = _sh(("eval", f'printf %s "${name}"'))
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.parametrize(
    "env,driver,ok",
    [
        ({}, "vavam", True),
        ({"SCENE_EDIT": "0"}, "vavam", True),
        ({"ASSET_SWAP": "4:12"}, "vavam", False),  # values without SCENE_EDIT=1
        ({"SCENE_EDIT": "2"}, "vavam", False),
        ({"SCENE_EDIT": "1"}, "vavam", False),  # nothing to edit
        ({"SCENE_EDIT": "1", "ASSET_SWAP": "4:12,0:7"}, "vavam", True),
        ({"SCENE_EDIT": "1", "ASSET_SWAP": "4:12;rm"}, "vavam", False),
        ({"SCENE_EDIT": "1", "ASSET_SWAP": "4:4"}, "vavam", False),
        ({"SCENE_EDIT": "1", "ASSET_SWAP": "4:1,4:2"}, "vavam", False),
        ({"SCENE_EDIT": "1", "EXCLUDE_OBJECTS": "107,106"}, "manual", True),
        ({"SCENE_EDIT": "1", "EXCLUDE_OBJECTS": "107 106"}, "manual", False),
        ({"SCENE_EDIT": "1", "ASSET_SWAP": "4:1", "EXCLUDE_OBJECTS": "4"}, "vavam", False),
        ({"SCENE_EDIT": "1", "NAV_TEXT": "Turn left in 40m"}, "alpamayo1_5", True),
        ({"SCENE_EDIT": "1", "NAV_TEXT": "Turn left in 40m"}, "manual", False),  # manual / VaVAM / A2 ignore it
        ({"SCENE_EDIT": "1", "NAV_TEXT": "it's"}, "alpamayo1_5", False),  # Hydra quote
        ({"SCENE_EDIT": "1", "NAV_TEXT": "${oc.env:HF_TOKEN}"}, "alpamayo1_5", False),  # OmegaConf interpolation
        ({"SCENE_EDIT": "1", "NAV_TEXT": "a" * 161}, "alpamayo1_5", False),
        ({"SCENE_EDIT": "1", "ASSET_SWAP": "4:12", "ASSET_SWAP_SCALE": "1.3"}, "vavam", True),
        ({"SCENE_EDIT": "1", "ASSET_SWAP": "4:12", "ASSET_SWAP_SCALE": "0"}, "vavam", False),
        ({"SCENE_EDIT": "1", "ASSET_SWAP": "4:12", "ASSET_SWAP_SCALE": "1e3"}, "vavam", False),
        ({"ASSET_SWAP_SCALE": "1.5"}, "vavam", False),  # same rules as stages.py / alpasim_batch
        ({"SCENE_EDIT": "1", "NAV_TEXT": "Turn left", "ASSET_SWAP_SCALE": "2"}, "alpamayo1_5", False),
    ],
)
def test_scene_edit_validate(env, driver, ok):
    r = _sh(("scene_edit_validate", driver), env)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr


def test_a_lone_asset_swap_scale_triggers_the_scene_edit_checks(tmp_path):
    """No gate leaves ASSET_SWAP_SCALE out, so ASSET_SWAP_SCALE=2 alone never runs an unedited AlpaSim job."""
    for f in ("scripts/run_alpasim.sh", "scripts/desktop/bin/alpasim-drive"):  # these two are not run here
        assert '${ASSET_SWAP:-}${EXCLUDE_OBJECTS:-}${NAV_TEXT:-}"' not in (ROOT / f).read_text(), f
    r, runner_env = _direct_launch(tmp_path, "alpasim", ASSET_SWAP_SCALE="2")
    assert r.returncode != 0 and runner_env is None, "run-gpu.sh launched a lone ASSET_SWAP_SCALE"
    assert "need SCENE_EDIT=1" in r.stdout + r.stderr, r.stdout + r.stderr


def test_scene_edit_wizard_args(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.134.0"\n')
    (tmp_path / ".pai-scene-edit").write_text(f"{ALPASIM_PIN} {'ab' * 32}\n")
    image, args = _wizard_args(
        tmp_path,
        {"SCENE_EDIT": "1", "ASSET_SWAP": "4:12,0:7", "EXCLUDE_OBJECTS": "107", "NAV_TEXT": "Turn left in 40m"},
    )
    assert [image, *args] == [
        "alpasim-base:0.134.0-scene-edit-abababababab",
        "defines.base_image=alpasim-base:0.134.0-scene-edit-abababababab",
        "++runtime.simulation_config.asset_replacements=['4:12','0:7']",
        "++runtime.simulation_config.excluded_object_ids=['107']",
        "++driver.model.nav_text='Turn left in 40m'",
    ]
    patch = PATCH.read_text()
    for arg in args[1:]:
        key = arg.split("=", 1)[0].rsplit(".", 1)[1]
        assert re.search(rf"^\+ +{key}: ", patch, re.M), f"the patch adds no config field {key}"
    assert _wizard_args(tmp_path) == ("", [])


@pytest.fixture
def fake_alpasim(tmp_path):
    src = tmp_path / "alpasim"
    src.mkdir()
    git("init", "-q", cwd=src)
    (src / "a.txt").write_text("one\n")
    git("add", "a.txt", cwd=src)
    git("commit", "-qm", "base", cwd=src)
    work = tmp_path / "w"
    shutil.copytree(src, work)
    (work / "a.txt").write_text("one\ntwo\n")
    patch = tmp_path / "p.patch"
    patch.write_text(git("diff", cwd=work) + "\n")
    return src, patch, tmp_path


def test_scene_edit_tree_leaves_the_default_checkout_alone(fake_alpasim):
    src, patch, tmp = fake_alpasim
    dest = tmp / "alpasim-scene-edit"
    run = lambda: _sh(("scene_edit_tree", src, dest, patch), {"ALLOW_UNPINNED": "1"})
    r = run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert (dest / "a.txt").read_text() == "one\ntwo\n"
    assert (src / "a.txt").read_text() == "one\n" and git("status", "--porcelain", cwd=src) == ""
    head = git("rev-parse", "HEAD", cwd=src)
    sha = hashlib.sha256(patch.read_bytes()).hexdigest()
    assert (dest / ".pai-scene-edit").read_text().split() == [head, sha]
    r = run()
    assert r.returncode == 0 and "reusing" in r.stdout, r.stdout + r.stderr  # idempotent
    # without ALLOW_UNPINNED only the pinned commit takes the patch
    r = _sh(("scene_edit_tree", src, dest, patch))
    assert r.returncode != 0 and "is for AlpaSim" in r.stdout
    r = _sh(("scene_edit_tree", src, dest, patch), {"ALLOW_UNPINNED": "1", "PIN_SCENE_EDIT_BASE": ""})
    assert r.returncode != 0 and "pins.env not loaded" in r.stderr


def test_scene_edit_tree_uses_the_dcgm_stripped_dockerfile_of_the_main_clone(fake_alpasim):
    """The worktree comes from the commit, so its own Dockerfile is upstream's, with dcgm-exporter.
    scripts/alpasim_dockerfile.py strips only the main clone's copy."""
    src, patch, tmp = fake_alpasim
    upstream = "FROM nvcr.io/nvidia/k8s/dcgm-exporter:x AS dcgm-exporter\nFROM ubuntu\n"
    (src / "Dockerfile").write_text(upstream)
    git("add", "Dockerfile", cwd=src)
    git("commit", "-qm", "dockerfile", cwd=src)
    (src / "Dockerfile").write_text("FROM ubuntu\n")  # stripped in the working tree, not committed
    dest = tmp / "alpasim-scene-edit"
    run = lambda: _sh(("scene_edit_tree", src, dest, patch), {"ALLOW_UNPINNED": "1"})
    r = run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert (dest / "Dockerfile").read_text() == "FROM ubuntu\n"
    (dest / "Dockerfile").write_text(upstream)  # e.g. left from an earlier ALPASIM_DCGM_EXPORTER=1 run
    r = run()
    assert r.returncode == 0 and "reusing" in r.stdout, r.stdout + r.stderr
    assert (dest / "Dockerfile").read_text() == "FROM ubuntu\n"


def test_scene_edit_tree_also_applies_the_always_on_patches_and_keys_by_all(fake_alpasim):
    """The marker, and so the image tag, hashes all patches: a build without the always-on ones is not reused."""
    src, patch, tmp = fake_alpasim
    (src / "b.txt").write_text("b\n")
    git("add", "b.txt", cwd=src)
    git("commit", "-qm", "b", cwd=src)
    work = tmp / "w2"
    shutil.copytree(src, work)
    (work / "b.txt").write_text("b fixed\n")
    fix = tmp / "fix.patch"
    fix.write_text(git("diff", cwd=work) + "\n")
    dest = tmp / "alpasim-scene-edit"
    assert _sh(("scene_edit_tree", src, dest, patch), {"ALLOW_UNPINNED": "1"}).returncode == 0
    r = _sh(("scene_edit_tree", src, dest, patch, fix), {"ALLOW_UNPINNED": "1"})
    assert r.returncode == 0 and "reusing" not in r.stdout, r.stdout + r.stderr  # a new key: rebuilt
    assert (dest / "a.txt").read_text() == "one\ntwo\n" and (dest / "b.txt").read_text() == "b fixed\n"
    sha = hashlib.sha256(patch.read_bytes() + fix.read_bytes()).hexdigest()
    assert (dest / ".pai-scene-edit").read_text().split() == [git("rev-parse", "HEAD", cwd=src), sha]
    assert git("status", "--porcelain", cwd=src) == ""
    fix.write_text(fix.read_text().replace("-b\n", "-zzz\n"))
    r = _sh(("scene_edit_tree", src, tmp / "d2", patch, fix), {"ALLOW_UNPINNED": "1"})
    assert r.returncode != 0 and "does not apply" in r.stdout


def test_scene_edit_tree_rejects_a_patch_that_does_not_apply(fake_alpasim):
    src, patch, tmp = fake_alpasim
    patch.write_text(patch.read_text().replace("-one", "-zzz").replace(" one", " zzz"))
    r = _sh(("scene_edit_tree", src, tmp / "d", patch), {"ALLOW_UNPINNED": "1"})
    assert r.returncode != 0 and "does not apply" in r.stdout


# --- scripts/scene_edit_usdz.py ------------------------------------------------------------------------------
PROPS = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity"]


def _ply(rows: list[tuple]) -> bytes:
    head = (
        "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(rows)
        + "".join(f"property float {p}\n" for p in PROPS)
        + "end_header\n"
    ).encode()
    return head + b"".join(struct.pack("<" + "f" * len(PROPS), *r) for r in rows)


def _rows(data: bytes) -> list[tuple]:
    body = data[data.index(b"end_header\n") + len(b"end_header\n") :]
    return list(struct.iter_unpack("<" + "f" * len(PROPS), body))


def _usdz(path: Path, *, external=("12",)) -> Path:
    tracks = {
        "seq": {
            "tracks_data": {
                "tracks_id": ["4", "107", "9"],
                "tracks_label_class": ["car", "car", "sign"],
                "tracks_flags": ["CONTROLLABLE", "CONTROLLABLE", ""],
                "tracks_poses": [
                    [[0, 0, 0, 0, 0, 0, 1], [10, 0, 0, 0, 0, 0, 1]],
                    [[0, 0, 0, 0, 0, 0, 1], [0, 5, 0, 0, 0, 0, 1]],
                    [[1, 1, 0, 0, 0, 0, 1], [1.2, 1, 0, 0, 0, 0, 1]],
                ],
                "tracks_timestamps_us": [[0, 1], [0, 1], [0, 1]],
            },
            "cuboidtracks_data": {"cuboids_dims": [[4, 2, 1.5]] * 3},
        }
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("metadata.yaml", "scene_id: own-scene\n")
        z.writestr("sequence_tracks.json", json.dumps(tracks))
        for t in external:
            z.writestr(f"external_assets/{t}/gaussians.ply", _ply([(1, 2, 3, -1, -2, -3, 0.5), (0, 0, 1, 0, 0, 0, 1)]))
    return path


def test_usdz_inventory(tmp_path):
    inv = SE.inventory(str(_usdz(tmp_path / "s.usdz")))
    rows = {r["track_id"]: r for r in inv["tracks"]}
    assert set(rows) == {"4", "9", "12", "107"}
    assert rows["4"]["displacement_m"] == 10 and not rows["4"]["static"]
    assert rows["9"]["static"]  # moves 0.2 m < 1 m (STATIC_DISPLACEMENT_M)
    assert rows["12"]["ply"] == ["external_assets/12/gaussians.ply"] and not rows["12"]["in_tracks"]


@pytest.mark.parametrize(
    "swap,exclude,problem",
    [
        ("4:12", "107", None),
        ("4:13", "", "no external_assets/13"),
        ("5:12", "", "track 5 is not in"),
        ("9:12", "", "track 9 is static"),
        ("", "9", "track 9 is static"),
        ("", "55", "track 55 is not in"),
        ("4:12", "4", "both swapped and excluded"),
    ],
)
def test_usdz_check(tmp_path, swap, exclude, problem):
    inv = SE.inventory(str(_usdz(tmp_path / "s.usdz")))
    got = SE.check(inv, SE.parse_swap(swap), SE.parse_ids(exclude))
    assert (not got) if problem is None else any(problem in p for p in got), got


def test_usdz_scale_is_applied_once_and_keeps_the_rest(tmp_path):
    p = _usdz(tmp_path / "s.usdz")
    before = {i.filename: zipfile.ZipFile(p).read(i) for i in zipfile.ZipFile(p).infolist()}
    assert SE.main(["scale", str(p), "--tracks", "12", "--scale", "1.3"]) == 0
    with zipfile.ZipFile(p) as z:
        assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
        rows = _rows(z.read("external_assets/12/gaussians.ply"))
        for n in ("metadata.yaml", "sequence_tracks.json"):
            assert z.read(n) == before[n]
        marker = json.loads(z.read("external_assets/.prepared"))
    assert rows[0][:3] == pytest.approx((1.3, 2.6, 3.9), rel=1e-6)
    assert rows[0][3:6] == pytest.approx((-1 + math.log(1.3), -2 + math.log(1.3), -3 + math.log(1.3)), rel=1e-6)
    assert rows[0][6] == pytest.approx(0.5)
    assert marker["tracks"] == ["12"] and marker["scale"] == 1.3
    # a second run does not compound the scale
    assert SE.scale_usdz(str(p), ["12"], 1.3) == {"scaled": [], "skipped": ["12"], "scale": 1.3}
    assert _rows(zipfile.ZipFile(p).read("external_assets/12/gaussians.ply"))[0][:3] == pytest.approx((1.3, 2.6, 3.9))
    with pytest.raises(ValueError, match="already scaled"):
        SE.scale_usdz(str(p), ["12"], 2.0)


def _data_offsets(path):
    with open(path, "rb") as f, zipfile.ZipFile(path) as z:
        out = {}
        for i in z.infolist():
            f.seek(i.header_offset)
            h = f.read(30)
            assert h[:4] == b"PK\x03\x04"
            n, m = struct.unpack("<HH", h[26:30])
            out[i.filename] = i.header_offset + 30 + n + m
        return out


def test_usdz_scale_keeps_64_byte_member_alignment(tmp_path):
    """USDZ needs each member's data at a 64-byte offset. ZIP_STORED does not pad."""
    p = _usdz(tmp_path / "s.usdz")
    assert SE.main(["scale", str(p), "--tracks", "12", "--scale", "1.3"]) == 0
    offs = _data_offsets(p)
    assert offs and all(o % 64 == 0 for o in offs.values()), offs
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        assert json.loads(z.read("external_assets/.prepared"))["scale"] == 1.3
    # names of every length (the padding needs at least the 4-byte extra-field header)
    q = tmp_path / "names.zip"
    with zipfile.ZipFile(q, "w") as z:
        for k in range(70):
            SE.write_aligned(z, "a" * (k + 1), (1980, 1, 1, 0, 0, 0), b"x" * k)
    assert all(o % 64 == 0 for o in _data_offsets(q).values())
    with zipfile.ZipFile(q) as z:
        assert z.testzip() is None and z.read("a" * 70) == b"x" * 69


@pytest.mark.parametrize(
    "ply,msg",
    [
        (b"ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nend_header\n", "binary_little_endian"),
        (
            b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty list uchar int x\nend_header\n",
            "unsupported",
        ),
        (
            b"ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\n"
            b"property float z\nend_header\n\x00\x00",
            "too short",
        ),
        (b"not a ply", "not a PLY"),
    ],
)
def test_scale_ply_refuses_what_it_cannot_rewrite(ply, msg):
    with pytest.raises(ValueError, match=msg):
        SE.scale_ply(ply, 1.3)


def test_scene_edit_prepare_usdz_end_to_end(tmp_path):
    p = _usdz(tmp_path / "s.usdz")
    tool = ROOT / "scripts/scene_edit_usdz.py"
    plain = _sh(("scene_edit_prepare_usdz", p, tool), {"SCENE_EDIT": "1", "ASSET_SWAP": "4:12"})
    assert plain.returncode == 0 and "external_assets/.prepared" not in zipfile.ZipFile(p).namelist()  # its own size
    env = {"SCENE_EDIT": "1", "ASSET_SWAP": "4:12", "ASSET_SWAP_SCALE": "1.2"}
    ok = _sh(("scene_edit_prepare_usdz", p, tool), env)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "12" in json.loads(zipfile.ZipFile(p).read("external_assets/.prepared"))["tracks"]
    bad = _sh(("scene_edit_prepare_usdz", p, tool), {"SCENE_EDIT": "1", "ASSET_SWAP": "4:99"})
    assert bad.returncode != 0 and "do not match the scene" in bad.stdout
    off = _sh(("scene_edit_prepare_usdz", p, tool), {"ASSET_SWAP": "4:99"})  # not enabled: no-op
    assert off.returncode == 0


# --- runner, run-gpu.sh, Step Functions, batch ------------------------------------------------------------
def test_run_alpasim_applies_no_patch_itself():
    """The next job on a Batch host shares ~/alpasim: the patches go into a worktree or through alpasim_patches.sh."""
    code = code_only((ROOT / "scripts/run_alpasim.sh").read_text())
    assert "git apply" not in code, "run_alpasim.sh applies a patch itself"


def test_sfn_stage_formats_match_the_shell_helper():
    for key, var in (("ASSET_SWAP", "SWAP"), ("EXCLUDE_OBJECTS", "IDS"), ("NAV_TEXT", "NAV")):
        assert _helper_value(f"SCENE_EDIT_{var}_RE") == f"^{S.FORMATS[key]}$", key
    assert set(S.SCENE_EDIT_KEYS) | {"SCENE_EDIT"} <= set(S.STAGES["alpasim"]["env"])
    nav = set(_helper_value("SCENE_EDIT_NAV_DRIVERS").split())
    assert nav == set(S.NAV_TEXT_DRIVERS) == AB.NAV_TEXT_DRIVERS, nav


@pytest.mark.parametrize(
    "params,match",
    [
        ({"ASSET_SWAP": "4:12"}, "need SCENE_EDIT=1"),
        ({"SCENE_EDIT": "1"}, "needs ASSET_SWAP"),
        ({"SCENE_EDIT": "1", "ASSET_SWAP": "4:4"}, "itself"),
        ({"SCENE_EDIT": "1", "ASSET_SWAP": "4:1,4:2"}, "more than once"),
        ({"SCENE_EDIT": "1", "ASSET_SWAP": "4:1", "EXCLUDE_OBJECTS": "4"}, "both swapped"),
        ({"SCENE_EDIT": "1", "NAV_TEXT": "Turn left"}, r"Alpamayo \(1\.5\)"),
        ({"SCENE_EDIT": "1", "NAV_TEXT": "x'; rm -rf /", "DRIVER": "alpamayo1_5"}, "expected"),
        ({"SCENE_EDIT": "1", "ASSET_SWAP": "4:12", "ASSET_SWAP_SCALE": "20"}, "0.1 to 10"),
        ({"ASSET_SWAP_SCALE": "1.5"}, "need SCENE_EDIT=1"),
        (
            {"SCENE_EDIT": "1", "NAV_TEXT": "Turn left", "DRIVER": "alpamayo1_5", "ASSET_SWAP_SCALE": "2"},
            "needs ASSET_SWAP",
        ),
    ],
)
def test_sfn_rejects_bad_scene_edits(params, match):
    with pytest.raises(S.InvalidInput, match=match):
        S.validate_params("alpasim", params)


def test_sfn_scene_edit_reaches_the_runner_quoted():
    p = S.validate_params(
        "alpasim",
        {
            "SCENE_EDIT": "1",
            "NAV_TEXT": "Turn left in 40m (then stop)",
            "DRIVER": "alpamayo1_5",
            "ASSET_SWAP": "4:12",
            "NUREC_RUN": "01mcc5rm00000000000000001w",
        },
    )
    ud = S.user_data("alpasim", bucket="b", run_id="r1", params=p)
    line = next(l for l in ud.splitlines() if l.startswith("setsid nohup env "))
    assert "'NAV_TEXT=Turn left in 40m (then stop)'" in line and "SCENE_EDIT=1" in line and "ASSET_SWAP=4:12" in line
    # Batch does not carry the scene edit (its job definition reads BATCH_ENV only)
    with pytest.raises(S.InvalidInput, match="not supported on batch"):
        S.validate_for("alpasim", "batch", {"SCENE_EDIT": "1", "EXCLUDE_OBJECTS": "107"})


def test_run_gpu_direct_path_passes_the_scene_edit(tmp_path):
    """A NAV_TEXT with spaces and parentheses reaches the runner as typed."""
    edit = {
        "SCENE_EDIT": "1",
        "ASSET_SWAP": "4:12",
        "ASSET_SWAP_SCALE": "1.3",
        "EXCLUDE_OBJECTS": "107",
        "NAV_TEXT": "Turn left in 40m (then stop)",
    }
    r, runner_env = _direct_launch(tmp_path, "alpasim", DRIVER="alpamayo1_5", **edit)
    assert r.returncode == 0 and runner_env, r.stdout + r.stderr
    assert {k: runner_env.get(k) for k in edit} == edit


def test_batch_items_carry_the_scene_edit(tmp_path):
    f = tmp_path / "b.yaml"
    f.write_text(
        "runs:\n  - scenes: [nurec:i-1:repackaged]\n    drivers: [alpamayo1_5]\n"
        '    asset_swap: "4:12,0:7"\n    exclude_objects: [107, 106]\n    nav_text: "Turn left in 40m"\n'
        "  - scenes: [clipgt-a]\n"
    )
    want = {"ASSET_SWAP": "4:12,0:7", "EXCLUDE_OBJECTS": "107,106", "NAV_TEXT": "Turn left in 40m", "SCENE_EDIT": "1"}
    # PyYAML (when installed) and the PyYAML-free parser give the same runs
    for items in (AB.load_batch(f), AB.mini_yaml(f.read_text())["runs"]):
        runs = AB.expand(items)
        assert runs[0]["scene_edit"] == want and runs[1]["scene_edit"] == {}
    csvf = tmp_path / "b.csv"
    csvf.write_text('scenes,drivers,asset_swap,nav_text\nclipgt-a,alpamayo1_5,4:12|0:7,"Turn left, then stop"\n')
    assert AB.expand(AB.load_batch(csvf))[0]["scene_edit"]["ASSET_SWAP"] == "4:12,0:7"


@pytest.mark.parametrize(
    "item,match",
    [
        ({"scenes": ["a"], "nav_text": "Turn left"}, r"Alpamayo \(1\.5\)"),
        ({"scenes": ["a"], "drivers": ["alpamayo1_5"], "nav_text": "a'b"}, "nav_text"),
        ({"scenes": ["a"], "asset_swap": "4"}, "bad track"),
        ({"scenes": ["a"], "asset_swap": "4:4"}, "itself"),
        ({"scenes": ["a"], "asset_swap": "4:1", "exclude_objects": "4"}, "both"),
        ({"scenes": ["a"], "asset_swap_scale": "1.3"}, "without asset_swap"),
    ],
)
def test_batch_rejects_bad_scene_edits(item, match):
    with pytest.raises(ValueError, match=match):
        AB.expand([item])


def test_batch_rejects_an_unquoted_asset_swap(tmp_path):
    f = tmp_path / "b.yaml"
    f.write_text("runs:\n  - scenes: [clipgt-a]\n    asset_swap: 4:12\n")
    for items in ([{"scenes": ["a"], "asset_swap": 252}], [{"scenes": ["a"], "asset_swap": [252, "0:7"]}]):
        with pytest.raises(ValueError, match="quote it"):
            AB.expand(items)
    try:
        import yaml  # noqa: F401
    except ImportError:
        return
    with pytest.raises(ValueError, match="quote it"):
        AB.expand(AB.load_batch(f))


def test_batch_launch_env_replaces_the_operator_scene_edit(monkeypatch, tmp_path):
    monkeypatch.setenv("NAV_TEXT", "from the operator shell")
    run = AB.expand([{"scenes": ["clipgt-a"], "exclude_objects": "107"}])[0]
    seen = batch_launch_env(AB, run, tmp_path, monkeypatch)
    assert seen["SCENE_EDIT"] == "1" and seen["EXCLUDE_OBJECTS"] == "107" and "NAV_TEXT" not in seen


# --- synth: the scripts asset and the roles that fetch it -------------------------------------------------
def test_scripts_asset_ships_the_alpasim_helpers(default_asm):
    """The runner and the desktop fetch these from code/scripts/."""
    staged = [p for p in default_asm.outdir.glob("asset.*/patches/" + PATCH.name)]
    assert staged, "scripts/patches/ is not in the staged scripts asset"
    assert all(p.read_bytes() == PATCH.read_bytes() for p in staged)
    for f in (
        "scene_edit.sh",
        "scene_edit_usdz.py",
        "patches/NOTICE",
        "driver_plugin.sh",
        "driver_plugin.py",
        "run_alpasim.sh",
    ):
        assert (staged[0].parent.parent / f).is_file(), f
    deploys = [
        r
        for _s, _l, r in default_asm.all_resources("Custom::CDKBucketDeployment")
        if r["Properties"].get("DestinationBucketKeyPrefix") == "code/scripts/"
    ]
    assert len(deploys) == 1


@pytest.mark.parametrize(
    "stack,role", [("PhysicalAiAutoBase", "AlpaSimInstanceRole"), ("PhysicalAiAutoDesktop", "DesktopInstanceRole")]
)
def test_scene_edit_fetchers_read_but_cannot_write_scripts(full_asm, stack, role):
    reads, writes = set(), set()
    for st in cfn.statements_for_role(full_asm, stack, role):
        acts = [a for a in cfn.as_list(st.get("Action")) if a.startswith("s3:")]
        if st.get("Effect") != "Allow" or not acts:
            continue
        res = {cfn.render(r) for r in cfn.as_list(st.get("Resource"))}
        if any(a.startswith(("s3:Get", "s3:List")) for a in acts):
            reads |= res
        if any(re.match(r"s3:(Put|Delete|Abort|\*)", a) for a in acts):
            writes |= res
    assert any(r.endswith("/scripts/*") for r in reads), (role, sorted(reads))
    # A role that can rewrite scripts/ could change what later runs. The desktop owns its workspace and logs prefixes.
    assert not any(
        r.endswith(("/scripts/*", "/*"))
        and "/runs/" not in r
        and "/cache" not in r
        and not r.endswith(("/desktop/workspace/${aws:userid}/*", "/desktop/logs/*"))
        for r in writes
        if "paiautoartifactsbucket" in r
    ), (role, sorted(writes))

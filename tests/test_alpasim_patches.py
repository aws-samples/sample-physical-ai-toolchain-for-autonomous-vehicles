"""The AlpaSim patches and how the runner, CodeBuild and the desktop apply them and key the image caches. Without
ALPASIM_CLONE the apply test skips and fetches nothing. Scene-edit worktree: test_alpasim_scene_edit.py."""

from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess

import numpy as np
import pytest

import cfn
from helpers import ALPASIM_PIN, alpasim_clone, code_only, git, load_module, pins_env, write_exe
from stacks import pins
from stacks.base_stack import ALPASIM_HARMONIZER_PATCH, ALPASIM_WORLD_MODEL_PATCH, alpasim_patch_tag
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
HELPER = ROOT / "scripts/alpasim_patches.sh"
PATCHES = ROOT / "scripts/patches"
WRONG_LANE = PATCHES / "alpasim-0fceec9e-wrong-lane.patch"
FTHETA = PATCHES / "alpasim-0fceec9e-ftheta-rectify.patch"
SCORER = "src/eval/src/eval/scorers/offroad.py"
RECTIFIER = "src/driver/src/alpasim_driver/rectification.py"
VIDEO_MODEL = "src/runtime/alpasim_runtime/services/video_model_service.py"
SENSORSIM = "src/runtime/alpasim_runtime/services/sensorsim_service.py"
# the patches that a world-model or HARMONIZER=1 run adds to the list of pins/
EXTRA = (ALPASIM_WORLD_MODEL_PATCH, ALPASIM_HARMONIZER_PATCH)


# Every value is an argument, never shell code. An empty base ($2) keeps the helper's own.
_SH = r""". "$1"; [ -z "$2" ] || ALPASIM_PATCHES_BASE=$2
case $5 in
  apply) alpasim_patches_apply "$3" "$4" \
           && printf '%s|%s|%s\n' "$ALPASIM_PATCH_TAG" "$ALPASIM_PATCH_SUM" "${#ALPASIM_PATCH_FILES[@]}" ;;
  restore) alpasim_patches_restore "$3" "$4" ;;
  stale) alpasim_patches_apply "$3" "$4" >/dev/null && alpasim_patches_image_stale "$6" "$3" "$4" ;;
  *) exit 64 ;;
esac
"""
# Each add runs twice: the patch must join the list once.
_EXTRA_SH = r""". "$1"; ALPASIM_PATCHES_BASE=$2 PIN_ALPASIM_PATCHES_BASE=$3
before="${ALPASIM_PATCHES[*]}"
case $6 in
  world_model) alpasim_patches_world_model; alpasim_patches_world_model ;;
  harmonizer) alpasim_patches_harmonizer; alpasim_patches_harmonizer ;;
  *) exit 64 ;;
esac
alpasim_patches_apply "$4" "$5" && printf '%s|%s|%s\n' "$before" "${ALPASIM_PATCHES[*]}" "$ALPASIM_PATCH_TAG"
"""


def _sh(what: str, src, pdir, base: str = "", image: str = "", env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", _SH, "_", str(HELPER), base, str(src), str(pdir), what, image],
        capture_output=True,
        text=True,
        env={**os.environ, **(env or {})},
        timeout=60,
    )


def _helper_list() -> list[str]:
    return re.search(r"^ALPASIM_PATCHES=\(([^)]*)\)$", HELPER.read_text(), re.M).group(1).split()


# --- the patch ---------------------------------------------------------------------------------------------
def test_each_patch_says_what_it_modified_and_is_recorded():
    """Apache-2.0 section 4(b): each changed file says that Amazon modified it, and the NOTICE names it. The NOTICE
    and docs/alpasim-patches.md name every patch."""
    notice = (PATCHES / "NOTICE").read_text()
    for name in (*pins.ALPASIM_PATCHES, *EXTRA):
        blocks = re.split(r"^diff --git a/", (PATCHES / name).read_text(), flags=re.M)[1:]
        assert blocks, f"{name} changes no file"
        for block in blocks:
            path = block.split()[0]
            added = [l for l in block.splitlines() if l.startswith("+") and not l.startswith("+++")]
            assert any("modified by amazon" in l.lower() for l in added), f"{name}: {path} has no modification notice"
            assert path in notice, f"the NOTICE does not name {path} of {name}"
    docs = (ROOT / "docs/alpasim-patches.md").read_text()
    for patch in sorted(PATCHES.glob("*.patch")):
        assert patch.name in notice and f"`{patch.name}`" in docs, patch.name


def test_the_patches_apply_cleanly_at_the_pinned_commit(tmp_path):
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
    # a throw-away index keeps the clone's working tree and index untouched
    for name in (*_helper_list(), *EXTRA):
        r = subprocess.run(
            ["git", *opts, "apply", "--check", "--cached", str(PATCHES / name)], env=env, capture_output=True, text=True
        )
        if r.returncode and re.search(r"promisor|lazy fetch|unable to read|could not fetch", r.stderr, re.I):
            pytest.skip(f"{clone} is a partial clone without the blobs of {ALPASIM_PIN[:12]}")
        assert r.returncode == 0, (name, r.stderr)


def _wrap_angle(tmp_path):
    """The patch's _wrap_angle from its '+' lines, with numpy as np as in the scorer."""
    lines = [l[1:] for l in WRONG_LANE.read_text().splitlines() if l.startswith("+") and not l.startswith("+++")]
    start = next(i for i, l in enumerate(lines) if l.startswith("def _wrap_angle("))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("    return ")) + 1
    path = tmp_path / "wrap_angle.py"
    path.write_text("import numpy as np\n\n\n" + "\n".join(lines[start:end]) + "\n")
    return load_module("wrap_angle", path)._wrap_angle


def _wrong_lane(lane_deg: float, ego_deg: float, wrap) -> bool:
    """AlpaSim's comparison: the lane's heading against the ego's, flagged above 2*pi/3."""
    d = math.radians(lane_deg) - math.radians(ego_deg)
    return bool(np.abs(wrap(d)) > np.pi * 2 / 3)


def test_the_wrapped_comparison_flags_only_driving_against_the_lane(tmp_path):
    wrap = _wrap_angle(tmp_path)
    unwrapped = lambda d: d
    # yaws on either side of +-pi: the same direction, 1.1 degrees apart
    assert _wrong_lane(-179.5, 179.4, unwrapped) and _wrong_lane(179.4, -179.5, unwrapped)
    assert not _wrong_lane(-179.5, 179.4, wrap) and not _wrong_lane(179.4, -179.5, wrap)
    assert math.isclose(math.degrees(wrap(math.radians(-179.5 - 179.4))), 1.1, abs_tol=1e-9)
    # really against the lane, and a sharp turn that is not
    assert _wrong_lane(0.0, 180.0, wrap) and _wrong_lane(-170.0, 10.0, wrap) and _wrong_lane(90.0, -90.0, wrap)
    assert not _wrong_lane(0.0, 119.0, wrap) and _wrong_lane(0.0, 121.0, wrap)
    # (-pi, pi] and the same angle modulo 2*pi, for every difference two atan2 yaws can make
    rng = np.random.default_rng(0)
    for d in np.concatenate([rng.uniform(-2 * np.pi, 2 * np.pi, 2000), [np.pi, -np.pi, 0.0, 2 * np.pi - 1e-12]]):
        w = wrap(float(d))
        assert (
            -np.pi < w <= np.pi
            and math.isclose(math.cos(w), math.cos(d), abs_tol=1e-9)
            and math.isclose(math.sin(w), math.sin(d), abs_tol=1e-9)
        ), d
    assert wrap(np.pi) == pytest.approx(np.pi) and wrap(-np.pi) == pytest.approx(np.pi)


def _inverse_table(tmp_path):
    """The patch's _inverse_table from its '+' lines, with the rectifier's imports."""
    lines = [l[1:] for l in FTHETA.read_text().splitlines() if l.startswith("+") and not l.startswith("+++")]
    start = next(i for i, l in enumerate(lines) if l.startswith("def _inverse_table("))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("    return ")) + 1
    path = tmp_path / "inverse_table.py"
    head = (
        "import logging\nfrom typing import Tuple\n\nimport numpy as np\n\nlogger = logging.getLogger(__name__)\n\n\n"
    )
    path.write_text(head + "\n".join(lines[start:end]) + "\n")
    return load_module("inverse_table", path)._inverse_table


def test_a_camera_with_only_the_inverse_polynomial_projects_through_its_table(tmp_path, caplog):
    table = _inverse_table(tmp_path)
    poly = np.polynomial.polynomial
    # a made-up 120-degree f-theta camera, and the inverse that a calibration stores
    forward = np.array([0.0, 1000.0, 0.0, -40.0, 3.0])
    theta = np.linspace(0.0, 1.2, 4000)
    inverse = poly.polyfit(poly.polyval(theta, forward), theta, 5)
    hw, pp, lin = (1080, 1920), np.array([959.5, 539.5]), np.eye(2)
    with caplog.at_level("INFO"):
        th, r = table(inverse, pp, lin, hw, None)
    assert "largest round-trip error" in caplog.text
    corner = float(np.hypot(960.0, 540.0))
    assert np.all(np.diff(th) > 0) and math.isclose(r[-1], corner, rel_tol=1e-9)
    # every radius of the image survives the round trip
    radii = np.linspace(0.0, corner, 3001)
    assert np.abs(np.interp(poly.polyval(radii, inverse), th, r) - radii).max() < 0.01
    # with a linear part, the radius is the one before it (pixel = linear @ offset + principal point)
    skew = np.array([[1.01, 0.002], [0.001, 1.0]])
    _, r2 = table(inverse, pp, skew, hw, None)
    corners = np.array([[-0.5, -0.5], [1919.5, -0.5], [-0.5, 1079.5], [1919.5, 1079.5]]) - pp
    assert math.isclose(r2[-1], np.linalg.norm(np.linalg.solve(skew, corners.T), axis=0).max(), rel_tol=1e-9)
    # max_angle ends the table at the camera's field of view
    th3, r3 = table(inverse, pp, lin, hw, 0.6)
    assert th3[-1] >= 0.6 and th3[-2] < 0.6 and r3[-1] < corner
    # an inverse that turns back inside the image is refused, not projected
    folds = np.array([0.0, 1e-3, 0.0, -4e-10])  # theta peaks near r = 913 px, 0.609 rad
    with pytest.raises(ValueError, match="does not rise"):
        table(folds, pp, lin, hw, None)
    # ...unless it turns back only past max_angle
    th4, r4 = table(folds, pp, lin, hw, 0.58)
    assert th4[-1] >= 0.58 and th4[-2] < 0.58 and r4[-1] < 913


def test_a_world_model_camera_is_logged_with_the_plan_in_front_of_it():
    """The eval draws a plan point only at depth z > 0 in sensorsim's OpenCV axes, but clipgt poses are FLU."""
    lines = (PATCHES / ALPASIM_WORLD_MODEL_PATCH).read_text().splitlines()
    added = "\n".join(l[1:] for l in lines if l.startswith("+") and not l.startswith("+++"))
    quat = re.search(r"_FLU_FROM_OPENCV = geometry\.Pose\(.*?np\.array\(\[([^\]]+)\]", added, re.S).group(1)
    x, y, z, w = (float(v) for v in quat.split(","))
    flu_from_cv = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    # the FLU pose of the front camera (rotation identity), with the patch's rotation on its right
    rig_to_camera = np.eye(4)
    rig_to_camera[:3, :3], rig_to_camera[:3, 3] = flu_from_cv, (1.7, 0.0, 1.4)
    ahead = np.array([[d, 0.0, 0.0, 1.0] for d in (5.0, 10.0, 40.0)]).T  # plan points on the road, in the rig frame
    cam_x, cam_y, depth = (np.linalg.inv(rig_to_camera) @ ahead)[:3]
    assert np.allclose(depth, [3.3, 8.3, 38.3]) and np.allclose(cam_x, 0.0) and np.allclose(cam_y, 1.4)


def test_a_harmonizer_run_asks_nurec_for_the_harmonizer_on_each_frame():
    """NuRec's --enable-harmonizer only loads the model: a frame is harmonized only if its request sets
    apply_harmonizer (field 21). The patch adds it, off by default."""
    assert S.HARMONIZER_PATCH == ALPASIM_HARMONIZER_PATCH  # the rule for a candidate reads its commit
    lines = (PATCHES / ALPASIM_HARMONIZER_PATCH).read_text().splitlines()
    added = [l[1:].strip() for l in lines if l.startswith("+") and not l.startswith("+++")]
    assert "optional bool apply_harmonizer = 21;" in added and "apply_harmonizer: bool = False" in added
    assert "request.apply_harmonizer = True" in added  # set on the one request builder of every render path
    sim = code_only((ROOT / "scripts/run_alpasim.sh").read_text())
    block = sim[sim.index('if [ "$HARMONIZER" = 1 ]; then') :]
    assert '"++runtime.renderer.apply_harmonizer=true"' in block[: block.index("\nfi\n")]
    # without the patch (a candidate's own base), the run stops before the clone
    assert sim.index("FAIL: HARMONIZER=1 needs $ALPASIM_HARMONIZER_PATCH") < sim.index(
        "git clone -q https://github.com/NVlabs/alpasim.git"
    )


# --- one list, one commit, one key -------------------------------------------------------------------------
def test_the_helper_the_pins_and_the_image_key_agree():
    assert pins_env()["PIN_ALPASIM_PATCHES_BASE"] == pins.ALPASIM_PATCH_BASE == ALPASIM_PIN
    assert tuple(_helper_list()) == pins.ALPASIM_PATCHES and pins.ALPASIM_PATCHES
    for name in pins.ALPASIM_PATCHES:
        assert (PATCHES / name).is_file() and name.startswith(f"alpasim-{ALPASIM_PIN[:8]}-"), name
    manifest = pins.cache_manifest()
    assert manifest["alpasim_images"]["run_alpasim"] == ALPASIM_PIN
    data = b"".join((PATCHES / n).read_bytes() for n in pins.ALPASIM_PATCHES)
    assert alpasim_patch_tag(ALPASIM_PIN) == "-patch-" + hashlib.sha256(data).hexdigest()[:12]
    assert alpasim_patch_tag(manifest["alpasim_images"]["run_alpagym"]) == ""  # AlpaGym's AlpaSim is not patched


@pytest.fixture
def tree(tmp_path):
    """A git checkout of the patched files, and a copy of every patch."""
    src = tmp_path / "alpasim"
    # a stand-in for each pinned file: its patch's context and removed lines at their line numbers, filler between
    for name in (*_helper_list(), *EXTRA):
        for block in re.split(r"^diff --git a/", (PATCHES / name).read_text(), flags=re.M)[1:]:
            path = src / block.split()[0]
            path.parent.mkdir(parents=True, exist_ok=True)
            body, hunks = [], re.split(r"^@@ -(\d+),\d+ \+\d+,\d+ @@.*$", block, flags=re.M)
            for start, hunk in zip(hunks[1::2], hunks[2::2]):
                while len(body) < int(start) - 1:
                    body.append(f"# line {len(body) + 1}")
                body += [l[1:] for l in hunk.strip("\n").splitlines() if l[:1] in " -"]
            path.write_text("\n".join(body) + "\n")
    git("init", "-q", cwd=src)
    git("add", "-A", cwd=src)
    git("commit", "-qm", "base", cwd=src)
    pdir = tmp_path / "patches"
    pdir.mkdir()
    for n in (*_helper_list(), *EXTRA):
        (pdir / n).write_bytes((PATCHES / n).read_bytes())
    return src, pdir, git("rev-parse", "HEAD", cwd=src)


@pytest.mark.parametrize(
    "run_kind,patch,path,marker",
    [
        (
            "world_model",
            ALPASIM_WORLD_MODEL_PATCH,
            VIDEO_MODEL,
            "available_cameras_return=sensorsim_pb2.AvailableCamerasReturn(",
        ),
        ("harmonizer", ALPASIM_HARMONIZER_PATCH, SENSORSIM, "request.apply_harmonizer = True"),
    ],
)
def test_a_run_that_adds_a_patch_gets_an_image_tag_of_its_own(tree, run_kind, patch, path, marker):
    """Other runs take the patch out of an earlier job's tree. The Base lifecycle rule keeps the tag
    (test_cache_supplychain.py)."""
    src, pdir, head = tree

    def run(base: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", "-c", _EXTRA_SH, "_", str(HELPER), base, head, str(src), str(pdir), run_kind],
            capture_output=True,
            text=True,
            timeout=60,
        )

    r = run(head)
    assert r.returncode == 0, r.stderr
    before, after, tag = r.stdout.strip().split("|")
    assert before.split() == list(pins.ALPASIM_PATCHES)
    assert after.split() == [*pins.ALPASIM_PATCHES, patch]
    assert tag == alpasim_patch_tag(ALPASIM_PIN, (patch,)) != alpasim_patch_tag(ALPASIM_PIN)
    assert marker in (src / path).read_text()
    # the next job in the same tree (a Batch host), with the list of pins/
    r = _sh("apply", src, pdir, head)
    assert r.returncode == 0 and r.stdout.split("|")[0] == alpasim_patch_tag(ALPASIM_PIN), r.stderr
    assert marker not in (src / path).read_text()
    r = run("0" * 40)  # a candidate's own base keeps its own list
    assert r.returncode == 0 and r.stdout.strip() == f"{before}|{before}|", r.stderr


def test_apply_is_idempotent_keys_the_tag_and_skips_other_commits(tree):
    src, pdir, head = tree
    pristine = (src / SCORER).read_text()
    r = _sh("apply", src, pdir, head)
    assert r.returncode == 0, r.stderr
    tag, total, n = r.stdout.strip().split("|")
    want = hashlib.sha256(b"".join((pdir / x).read_bytes() for x in _helper_list())).hexdigest()
    assert (tag, total, n) == ("-patch-" + want[:12], want, str(len(_helper_list())))
    patched = (src / SCORER).read_text()
    assert "_wrap_angle(center_line_yaw - ego_yaw)" in patched and patched != pristine
    r = _sh("apply", src, pdir, head)  # again
    assert r.returncode == 0 and r.stdout.strip() == f"{tag}|{total}|{n}" and (src / SCORER).read_text() == patched
    r = _sh("restore", src, pdir, head)
    assert r.returncode == 0 and (src / SCORER).read_text() == pristine and git("status", "--porcelain", cwd=src) == ""
    # without pins.env the helper stops: it must not skip the tree as another commit
    r = _sh("apply", src, pdir, env={"PIN_ALPASIM_PATCHES_BASE": ""})
    assert r.returncode != 0 and "pins.env not loaded" in r.stderr and (src / SCORER).read_text() == pristine
    r = _sh("apply", src, pdir, env={"PIN_ALPASIM_PATCHES_BASE": head})
    assert r.returncode == 0 and r.stdout.strip() == f"{tag}|{total}|{n}", r.stderr
    # a harness candidate's own base (ALPASIM_PATCHES_BASE) wins over the pin
    r = _sh("apply", src, pdir, env={"ALPASIM_PATCHES_BASE": head, "PIN_ALPASIM_PATCHES_BASE": "0" * 40})
    assert r.returncode == 0 and r.stdout.strip() == f"{tag}|{total}|{n}", r.stderr
    _sh("restore", src, pdir, head)
    # a tree left with something else in the patched file is put back and patched
    (src / SCORER).write_text(pristine.replace("center_line_yaw - ego_yaw", "center_line_yaw - ego_yaw  # x"))
    r = _sh("apply", src, pdir, head)
    assert r.returncode == 0 and (src / SCORER).read_text() == patched, r.stderr
    # another commit
    r = _sh("apply", src, pdir, "0" * 40)
    assert r.returncode == 0 and r.stdout.strip() == "||0" and "not applied" in r.stderr
    assert (src / SCORER).read_text() == pristine
    # a missing patch fails closed
    (pdir / _helper_list()[0]).unlink()
    r = _sh("apply", src, pdir, head)
    assert r.returncode != 0 and "missing" in r.stderr


def test_a_changed_patch_keeps_the_patches_before_it(tree):
    """A reused checkout (Batch host) is reset and fully patched again: the key never names a patch the tree lacks."""
    src, pdir, head = tree
    assert _sh("apply", src, pdir, head).returncode == 0
    first = {f: (src / f).read_text() for f in (SCORER, RECTIFIER)}
    last = pdir / _helper_list()[-1]
    tool = "(sample-physical-ai-autonomous-vehicle-toolchain)"
    last.write_text(last.read_text().replace(tool, "(a changed patch)", 1))
    r = _sh("apply", src, pdir, head)
    assert r.returncode == 0, r.stderr
    after = {f: (src / f).read_text() for f in (SCORER, RECTIFIER)}
    changed = [f for f in after if after[f] != first[f]]
    assert len(changed) == 1 and "(a changed patch)" in after[changed[0]]  # only the last patch's file moved


def test_a_local_image_with_other_patched_files_is_stale(tree, tmp_path):
    """Also for a file that only a run's own patch changes (an earlier job's image on a Batch host). The stub docker
    serves /repo as a tar, like docker cp."""
    src, pdir, head = tree
    image = tmp_path / "image-repo"
    extra = sorted(
        {b.split()[0] for n in EXTRA for b in re.split(r"^diff --git a/", (pdir / n).read_text(), flags=re.M)[1:]}
    )
    for f in (SCORER, RECTIFIER, *extra):
        (image / os.path.dirname(f)).mkdir(parents=True, exist_ok=True)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    write_exe(
        bindir,
        "docker",
        f"""\
        case "$1" in
          create) echo cid ;;
          cp) f="${{2#cid:/repo/}}"; [ -f "{image}/$f" ] || exit 1; tar -C "{image}/$(dirname "$f")" -cf - "$(basename "$f")" ;;
          rm) echo "$*" >> "{tmp_path}/rm.log" ;;
        esac
        """,
    )
    env = {"PATH": f"{bindir}:{os.environ['PATH']}"}
    stale = lambda: _sh("stale", src, pdir, head, "alpasim-base:0", env).returncode == 0
    assert stale()  # the image has no such file
    (image / SCORER).write_text("old\n")
    assert stale()  # an unpatched copy
    _sh("apply", src, pdir, head)
    (image / SCORER).write_bytes((src / SCORER).read_bytes())
    assert stale()  # one patched file of two
    (image / RECTIFIER).write_bytes((src / RECTIFIER).read_bytes())
    assert stale()  # none of the runs' own patched files
    for f in extra:
        (image / f).write_bytes((src / f).read_bytes())
    assert not stale()  # the same patched files
    (image / SENSORSIM).write_text((src / SENSORSIM).read_text() + "request.apply_harmonizer = True\n")
    assert stale()  # the image of an earlier HARMONIZER=1 job
    (image / SENSORSIM).write_bytes((src / SENSORSIM).read_bytes())
    assert "rm -f cid" in (tmp_path / "rm.log").read_text()


# --- where the patches are applied --------------------------------------------------------------------------
def test_the_runner_patches_the_tree_before_the_image_and_keys_every_cache():
    text = code_only((ROOT / "scripts/run_alpasim.sh").read_text())
    at = text.index
    fetch = at('aws s3 cp "s3://$BUCKET/code/scripts/alpasim_patches.sh" /opt/alpasim_patches.sh')
    restore = at('|| alpasim_patches_restore "$PWD" "$AP_DIR"')
    apply = at('alpasim_patches_apply "$PWD" "$AP_DIR"')
    assert (
        fetch
        < at("git clone -q https://github.com/NVlabs/alpasim.git")
        < restore
        < at('git checkout -q "$ALPASIM_REF"')
        < at("python3 /tmp/alpasim_dockerfile.py strip Dockerfile")
        < apply
    )
    # a world-model renderer's patch joins the list before the download, so fetch, apply, run.json and the tag have it
    assert (
        fetch < at("{ ! world_model_renderer || alpasim_patches_world_model; }") < at('alpasim_patches_fetch "$AP_DIR"')
    )
    assert (
        fetch < at('{ [ "$HARMONIZER" != 1 ] || alpasim_patches_harmonizer; }') < at('alpasim_patches_fetch "$AP_DIR"')
    )
    # the patches that the list lacks too, so that apply takes an earlier job's one out of a shared tree
    assert at('alpasim_patches_fetch "$AP_DIR"') < at('alpasim_patches_fetch_extra "$AP_DIR"') < apply
    # restored only when the checkout moves to another commit (a job sharing the host never sees it unpatched)
    assert '[ "$(git rev-parse HEAD 2>/dev/null)" = "$ALPASIM_REF" ] || alpasim_patches_restore' in text
    assert apply < at("run_record param alpasim_patches") < at('scene_edit_tree "$@"')
    assert 'CACHE_TAG="$(git rev-parse --short=12 HEAD)$DCGM_TAG_SUFFIX$ALPASIM_PATCH_TAG"' in text
    stale = at('alpasim_patches_image_stale "$LOCAL_IMG" "$PWD" "$AP_DIR"')
    assert at('CACHE_TAG="$(git rev-parse') < stale < at("docker buildx build") and stale < at("image cache: pulling")
    fill = code_only((ROOT / "scripts/cache_fill.sh").read_text())
    assert (
        fill.index('strip "$WORK/alpasim/Dockerfile"')
        < fill.index('alpasim_patches_apply "$WORK/alpasim"')
        < fill.index('tag="${ref:0:12}$suffix$ALPASIM_PATCH_TAG"')
        < fill.index("docker buildx build")
    )
    desk = code_only((ROOT / "scripts/desktop_setup.sh").read_text())
    assert (
        desk.index("alpasim_patches_restore")
        < desk.index("git checkout -q $ALPASIM_REF")
        < desk.index("alpasim_patches_apply")
        < desk.index("TAG=${ALPASIM_REF:0:12}$DCGM_TAG_SUFFIX$PATCH_TAG")
    )
    assert desk.index('alpasim_patches_image_stale "alpasim-base:$VER"') < desk.index(
        'docker pull -q "$REG/$ECR_REPO:$TAG"'
    )

"""scripts/usdz_add_flat_ground.py: a flat mesh_ground.ply for an own scene that has none (camera-only data)."""

import struct
import subprocess
import zipfile

import pytest
from helpers import ROOT, RIG_Z, load_module, nurec_scene
from test_alpasim_map import RIG_BBOX

G = load_module("usdz_add_flat_ground", ROOT / "scripts/usdz_add_flat_ground.py")


def _members(path):
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist()}


def test_a_scene_without_a_ground_mesh_gets_a_flat_plane_under_the_rig_box(tmp_path):
    scene = nurec_scene(tmp_path / "s.usdz", [float(x) for x in range(0, 41, 2)], rig={"rig_bbox": RIG_BBOX})
    before = _members(scene)
    out = G.add_flat_ground(str(scene), "auto", margin=50.0)
    after = _members(scene)
    z = RIG_Z + RIG_BBOX["centroid"][2] - RIG_BBOX["dim"][2] / 2  # the rig z, down to the underside of the box
    assert (
        out["ground"] == "added" and out["height"] == pytest.approx(z) and out["extent"] == [-50.0, -50.0, 90.0, 50.0]
    )
    assert {k: v for k, v in after.items() if k != "mesh_ground.ply"} == before
    ply = after["mesh_ground.ply"]
    head, body = ply.split(b"end_header\n", 1)
    nv = int(head.split(b"element vertex ")[1].split()[0])
    zs = {struct.unpack_from("<3f", body, 12 * i)[2] for i in range(nv)}
    assert len(zs) == 1 and zs.pop() == pytest.approx(z, abs=1e-5) and b"binary_little_endian" in head


def test_an_existing_mesh_is_kept_and_none_changes_nothing(tmp_path):
    scene = nurec_scene(tmp_path / "s.usdz", [0.0, 5.0], extra={"mesh_ground.ply": b"operator mesh"})
    plain = nurec_scene(tmp_path / "p.usdz", [0.0, 5.0])
    for path, mode, want in ((scene, "auto", "present"), (plain, "none", "none")):
        before = path.read_bytes()
        assert G.add_flat_ground(str(path), mode)["ground"] == want and path.read_bytes() == before


def test_prepare_own_scene_adds_the_ground_and_run_json_can_record_it(tmp_path):
    """own_scene_ground sets OWN_GROUND and OWN_GROUND_HEIGHT. GROUND=none leaves the scene without a mesh."""
    scripts = ROOT / "scripts"
    for ground, want in (("auto", "added"), ("none", "none")):
        d = tmp_path / ground
        d.mkdir()
        nurec_scene(d / "scene.usdz", [0.0, 3.0], rig={"rig_bbox": RIG_BBOX})
        r = subprocess.run(
            [
                "bash",
                "-c",
                '. "$1/own_scene.sh"; GROUND="$2" own_scene_ground "$3" && echo "$OWN_GROUND|$OWN_GROUND_HEIGHT"',
                "_",
                str(scripts),
                ground,
                str(d),
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0 and r.stdout.strip().splitlines()[-1].split("|")[0] == want, r.stdout + r.stderr
        assert ("mesh_ground.ply" in _members(d / "scene.usdz")) == (ground == "auto")


@pytest.mark.parametrize("runner", ["scripts/run_alpasim.sh", "scripts/run_alpagym.sh"])
@pytest.mark.parametrize(
    "ground,scene_map,want",
    [
        ("", "", {"usdz_add_flat_ground.py", "scene_edit_usdz.py"}),
        ("none", "", set()),
        ("none", "s3://b/map.xodr", {"map_check.py", "scene_edit_usdz.py"}),
        ("auto", "s3://b/map.xodr", {"usdz_add_flat_ground.py", "scene_edit_usdz.py", "map_check.py"}),
    ],
)
def test_the_runners_fetch_the_own_scene_helpers(tmp_path, runner, ground, scene_map, want):
    """own_scene.sh runs from /opt, so the runner fetches its helpers: the ground mesh by default, the map check with
    SCENE_MAP."""
    src = (ROOT / runner).read_text()
    start = src.index("  # own_scene.sh needs its helpers next to it")
    block = src[start : src.index("done\n", start) + len("done\n")]
    if block.count("if [") > block.count("fi"):
        block += "  fi\n"
    log = tmp_path / "calls"
    # the runner's block as a script file: $1 the call log, $2 GROUND, $3 SCENE_MAP
    script = tmp_path / "block.sh"
    script.write_text(
        'T_LOG=$1; aws() { echo "$4" >> "$T_LOG"; }; phase() { echo "$*"; }; BUCKET=b; GROUND=$2; '
        "SCENE_MAP=$3\n" + block
    )
    r = subprocess.run(["bash", str(script), str(log), ground, scene_map], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    got = {p.rsplit("/", 1)[-1] for p in log.read_text().split()} if log.exists() else set()
    assert got == want


FRONT = {"camera_front_wide_120fov": [[0, 1]]}
# NuRec writes each camera key with "@<sequence>"
FOUR_AT = {
    f"{c}@pai_clip-1": [[0, 1]]
    for c in (
        "camera_front_wide_120fov",
        "camera_front_tele_30fov",
        "camera_cross_left_120fov",
        "camera_cross_right_120fov",
    )
}


# An imported scene whose front camera has another name (nuScenes)
OTHER_FRONT = {"camera_front": [[0, 1]], "camera_back": [[0, 1]]}
TELE = "camera_front_tele_30fov"


@pytest.mark.parametrize(
    "driver,cams,missing",
    [
        ("alpamayo1_5", FRONT, TELE),  # a four-camera driver on a front-camera scene stops early
        ("alpamayo1_5_1cam", FRONT, None),
        ("alpamayo2_edge", FRONT, TELE),
        ("vavam", FRONT, None),
        ("vavam", OTHER_FRONT, "camera_front_wide_120fov"),  # its extra camera replaces the rig's front wide camera
        ("alpamayo1_5", None, None),  # a rig without a camera list: not checked
        ("alpamayo1_5", FOUR_AT, None),
    ],
)
def test_a_driver_whose_cameras_the_scene_lacks_stops_before_the_gpu_setup(tmp_path, driver, cams, missing):
    """own_scene_check_cameras stops in the first minute and names the cameras and the one-camera drivers."""
    scene = nurec_scene(
        tmp_path / "scene.usdz", [0.0, 1.0], rig={"cameras_frame_timestamps_us": cams} if cams else None
    )
    r = subprocess.run(
        [
            "bash",
            "-c",
            'phase() { echo "$*"; }; . "$1/scripts/own_scene.sh"; '
            'own_scene_check_cameras "$2" "--driver $3" "$(own_scene_driver_cameras "$3")"',
            "_",
            str(ROOT),
            str(scene),
            driver,
        ],
        capture_output=True,
        text=True,
    )
    assert (r.returncode == 0) == (missing is None), r.stdout + r.stderr
    if missing:
        assert (
            missing in r.stdout
            and "alpamayo1_5_1cam" in r.stdout
            and f"its cameras: {' '.join(sorted(cams))}" in r.stdout
        )


@pytest.mark.parametrize(
    "version,rc,said",
    [
        ("26.10.0-ffce3667+dirty", 1, "FAIL: NuRec 26.10 reconstructed this scene"),
        ("27.01.0", 1, "FAIL: NuRec 27.01"),
        ("26.04.0-abc", 0, ""),
        ("25.7.9", 0, ""),
        (None, 0, "WARNING: could not read the NuRec release"),
    ],
)
def test_alpagym_refuses_a_scene_of_a_nurec_later_than_26_04(tmp_path, version, rc, said):
    """A later release stops before the GPU setup. An unknown release only warns."""
    scene = tmp_path / "scene.usdz"
    with zipfile.ZipFile(scene, "w", zipfile.ZIP_STORED) as z:
        z.writestr("metadata.yaml", "uuid: x\n" + (f"version_string: {version}\n" if version else ""))
    r = subprocess.run(
        [
            "bash",
            "-c",
            'phase() { echo "$*"; }; . "$1/scripts/own_scene.sh"; own_scene_check_alpagym_nurec "$2"',
            "_",
            str(ROOT),
            str(scene),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == rc, r.stdout + r.stderr
    assert said in r.stdout if said else r.stdout == ""

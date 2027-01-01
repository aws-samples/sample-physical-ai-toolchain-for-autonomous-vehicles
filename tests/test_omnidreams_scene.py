"""RENDERER=omnidreams on a scene of your drives (docs/design/generative-simulation.md D27-D31). The pixel maps of
scripts/omnidreams_renderer/scene.py keep rays and pixels in agreement (D33)."""

from __future__ import annotations

import io
import json
import math
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

import cfn
from helpers import RIG_Z, load_module, pins_env, run_bash, write_exe, xodr_road
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
SC = load_module("omnidreams_scene", ROOT / "scripts/omnidreams_renderer/scene.py")
CHECK = load_module("omnidreams_scene_check", ROOT / "scripts/omnidreams_renderer/check.py")
GP = load_module("omnidreams_scene_proxy", ROOT / "scripts/omnidreams_renderer/guard_proxy.py")
GP_MOUNT = "/pai/scene"  # RENDERER_SCENE_MOUNT of alpasim_renderer.sh
HELPER = ROOT / "scripts/alpasim_renderer.sh"
SIM_AUTO_HELPER = ROOT / "scripts/sim_auto_renderer/sim_auto.sh"
T0 = 1_000_000_000  # absolute times, as in a NuRec scene of a recording
UID = "camera_front_wide_120fov@seq-1"
# A small robot's camera: plumb_bob distortion, about 61 degrees wide
PINHOLE = {
    "type": "opencv-pinhole",
    "parameters": {
        "resolution": [640, 480],
        "shutter_type": "ROLLING_TOP_TO_BOTTOM",
        "external_distortion_parameters": None,
        "principal_point": [320.4, 239.6],
        "focal_length": [544.8, 544.6],
        "radial_coeffs": [0.116, -0.197, 0.0, 0.0, 0.0, 0.0],
        "tangential_coeffs": [0.001, -0.001],
        "thin_prism_coeffs": [0.0, 0.0, 0.0, 0.0],
    },
}
FTHETA = {
    "type": "ftheta",
    "parameters": {
        "resolution": [1920, 1080],
        "shutter_type": "ROLLING_TOP_TO_BOTTOM",
        "principal_point": [958.2, 541.7],
        "reference_poly": "PIXELDIST_TO_ANGLE",
        "pixeldist_to_angle_poly": [0.0, 1.1e-3, 0.0, 0.0, 0.0, 0.0],
        "angle_to_pixeldist_poly": [0.0, 905.0, -8.0, -22.0, 1.5, 0.0],
        "linear_cde": [1.0, 0.0, 0.0],
        "max_angle": 1.2,
    },
}
# OpenCV axes (x right, y down, z forward), looking along the rig's x axis, 1.3 m up
T_SENSOR_RIG = [[0, 0, 1, 1.2], [-1, 0, 0, 0.0], [0, -1, 0, 1.3], [0, 0, 0, 1]]


def _model(cm: dict) -> dict:
    return SC.scene_model({"camera_model": cm})


def _scene(path: Path, cm: dict = PINHOLE, *, name: str = "camera_front_wide_120fov", extra: dict | None = None,
           also: dict | None = None, t0: int = T0) -> Path:  # fmt: skip
    """A NuRec-shaped scene: 10 Hz rig poses for 20 s and a 16 Hz camera with 30 ms exposures. `also`: more
    cameras, name -> model."""
    cams = {UID: {"logical_sensor_name": name, "T_sensor_rig": T_SENSOR_RIG, "camera_model": cm}}
    frames = {UID: [[t0 + 62_500 * k - 30_000 + 7_000, t0 + 62_500 * k + 7_000] for k in range(1, 320)]}
    for other, ocm in (also or {}).items():
        cams[f"{other}-2@seq-1"] = {"logical_sensor_name": other, "T_sensor_rig": T_SENSOR_RIG, "camera_model": ocm}
        frames[f"{other}-2@seq-1"] = frames[UID]
    traj = {
        "sequence_id": "seq-1",
        "rig_bbox": {"centroid": [1.5, 0, 0.8], "dim": [4.5, 1.9, 1.6], "rot": [0, 0, 0]},
        "T_rig_world_timestamps_us": [t0 + 100_000 * i for i in range(201)],
        "T_rig_worlds": [[[1, 0, 0, 0.5 * i], [0, 1, 0, 0], [0, 0, 1, RIG_Z], [0, 0, 0, 1]] for i in range(201)],
        "cameras_frame_timestamps_us": frames,
    }
    rig = {"world_to_nre": {"matrix": np.eye(4).tolist()}, "camera_calibrations": cams, "rig_trajectories": [traj]}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("metadata.yaml", f"scene_id: own-scene-1\ntime_range:\n  start: {t0}\n  end: {t0 + 20_000_000}\n")
        z.writestr("rig_trajectories.json", json.dumps(rig))
        z.writestr("sequence_tracks.json", "{}")
        z.writestr("data_info.json", json.dumps({"generic_meta_data": {"robot": {"scale": 10.5, "units": "m x 10.5"}}}))
        for k, v in (extra or {}).items():
            z.writestr(k, v)
    return path


class Frames:
    """A 16 Hz frame source of NcoreClip's interface: each frame is filled with its index."""

    def __init__(self, cm: dict = PINHOLE, camera: str = "camera_front_wide_120fov", shift_us: int = 0):
        self.w, self.h = cm["parameters"]["resolution"]
        self.camera_ids = [camera]
        self.times = [T0 + 62_500 * k + 7_000 + shift_us for k in range(1, 320)]

    def timestamps(self, camera):
        return list(self.times)

    def image(self, camera, i):
        return np.full((self.h, self.w, 3), i % 250, np.uint8)


def _members(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist()}


def _rows(data: bytes) -> list[dict]:
    return pq.read_table(io.BytesIO(data)).to_pylist()


def _rays(m: dict, n: int = 400):
    """Rays that land in the camera's own image."""
    rng = np.random.default_rng(1)
    th, ph = rng.uniform(0, math.radians(40), n), rng.uniform(0, 2 * math.pi, n)
    u, v = SC.project(m, th, ph)
    ok = (u >= 0) & (u <= m["resolution_w"] - 1) & (v >= 0) & (v <= m["resolution_h"] - 1)
    return th[ok], ph[ok], u[ok], v[ok]


def test_the_copies_of_the_converter_facts_are_those_of_stages():
    assert SC.CAMERA == S.OMNIDREAMS_CAMERA == CHECK.CAMERA
    assert (SC.FRAME_W, SC.FRAME_H) == S.OMNIDREAMS_FRAME
    assert SC.FIT_LIMIT_PX == S.OMNIDREAMS_FIT_LIMIT_PX
    assert SC.CONTROL_STEP_US == CHECK.CHUNKS["chunk_frames"] * CHECK.FRAME_US
    assert (SC.CAMERA, SC.PROXY_FILES) == (GP.CAMERA, GP.SCENE_FILES)  # the proxy reads what the converter writes


def test_a_pinhole_camera_is_fitted_and_each_ray_lands_on_its_letterboxed_pixel():
    m = _model(PINHOLE)
    got = SC.fit_ftheta(m)
    f, fit, lb = got["model"], got["fit"], got["letterbox"]
    assert got["fitted"] and (f["model"], f["resolution_w"], f["resolution_h"]) == ("ftheta", 1280, 704)
    poly = f["params"]["angle_to_pixeldist_poly"]
    assert len(poly) == 6 and poly[0] == 0 and f["params"]["reference_poly"] == "ANGLE_TO_PIXELDIST"
    assert SC._rising_to(poly, SC._corner_radius(f["params"]["principal_point_x"], f["params"]["principal_point_y"]))
    assert 0 < fit["max_px"] < SC.FIT_LIMIT_PX and fit["mean_px"] <= fit["max_px"]
    assert (
        lb["scale"] == pytest.approx(704 / 480)
        and lb["offset_y"] == 0
        and lb["offset_x"] == pytest.approx((1280 - 640 * 704 / 480) / 2)
    )
    th, ph, u, v = _rays(m)
    um, vm = SC.to_model(lb, u, v)
    fu, fv = SC.project(f, th, ph)
    assert np.hypot(fu - um, fv - vm).max() <= fit["max_model_px"] + 1e-6
    # the optical axis lands on the principal point, before and after
    assert SC.to_model(lb, 320.4, 239.6) == pytest.approx(SC.project(f, 0.0, 0.0))


def test_an_ftheta_camera_is_scaled_not_fitted():
    """With a forward polynomial the letterbox scales the model exactly."""
    m = _model(FTHETA)
    got = SC.fit_ftheta(m)
    assert not got["fitted"] and got["fit"] is None
    th, ph, u, v = _rays(m)
    assert np.allclose(SC.project(got["model"], th, ph), SC.to_model(got["letterbox"], u, v), atol=1e-6)


@pytest.mark.parametrize("cm", [PINHOLE, FTHETA])
def test_the_re_projection_round_trip_keeps_the_scene_camera_s_pixels(cm):
    """The fit's error stays with the model's camera only: the round trip gives the pattern back (D33)."""
    m = _model(cm)
    fitted = SC.fit_ftheta(m)
    into, back, unmapped = SC.camera_maps(m, fitted)
    w, h = m["resolution_w"], m["resolution_h"]
    assert (into.shape, back.shape, unmapped) == ((704, 1280, 2), (h, w, 2), 0)
    th, ph, u, v = _rays(m)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    fu, fv = SC.project(fitted["model"], th, ph)
    assert np.hypot(back[vi, ui, 0] - fu, back[vi, ui, 1] - fv).max() < 1.5  # half a scene pixel, in model pixels
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    img = np.stack([127 + 100 * np.sin(us / 23.0), 127 + 100 * np.cos(vs / 17.0), np.full(us.shape, 60.0)], -1)
    img = img.astype(np.uint8)
    model_frame = GP.Remap(into, (h, w))(img)
    assert model_frame.shape == (704, 1280, 3)
    bar = int(fitted["letterbox"]["offset_x"]) - 3
    assert bar < 1 or model_frame[:, :bar].max() == 0
    # the edge rows too: the fit can put edge rays up to its error outside the frame on the tight axis
    assert np.isfinite(back).all() and back[..., 0].min() >= -0.5 and back[..., 1].min() >= -0.5
    assert back[..., 0].max() <= 1280 - 0.5 and back[..., 1].max() <= 704 - 0.5
    out = GP.Remap(back, (704, 1280))(model_frame)
    diff = np.abs(out.astype(float) - img)
    assert out.shape == img.shape and diff.mean() < 2 and np.percentile(diff, 99) < 12, (diff.mean(), diff.max())
    assert out.min(axis=2).min() > 0  # no black pixel, also on the borders


def test_the_converter_writes_what_alpasim_and_the_server_read(tmp_path):
    """lane.parquet stays out: AlpaSim keeps reading map.xodr. The first frame opens at or after the start (AlpaSim's
    rule) and is named by its exposure end."""
    usdz = _scene(tmp_path / "scene.usdz", extra={"map.xodr": xodr_road(offset=1.75)})
    offset = 1_680_271
    (tmp_path / "proxy").mkdir()
    record, warnings = SC.convert(
        usdz, "camera_front_wide_120fov", offset, Frames(), {"scene_usdz": {"sha256": "a" * 64}}, tmp_path / "proxy"
    )
    assert warnings == [w for w in warnings if "shutter" in w]  # a rolling shutter: a warning, nothing else
    m = _members(usdz)
    (cal,) = _rows(m["clipgt/calibration_estimate.parquet"])
    (sensor,) = json.loads(cal["calibration_estimate"]["rig_json"])["rig"]["sensors"]
    props = sensor["properties"]
    assert (sensor["name"], props["Model"], props["polynomial-type"]) == (
        "camera:front:wide:120fov",
        "ftheta",
        "angle-to-pixeldistance",
    )
    assert (int(props["width"]), int(props["height"]), len(props["polynomial"].split())) == (640, 480, 6)
    assert (float(props["cx"]), float(props["cy"])) == pytest.approx((320.4, 239.6))
    doc = json.loads((tmp_path / "proxy/camera.json").read_text())
    (model_sensor,) = json.loads(_rows((tmp_path / "proxy/calibration_estimate.parquet").read_bytes())[0]
                                 ["calibration_estimate"]["rig_json"])["rig"]["sensors"]  # fmt: skip
    assert doc["runtime"] == SC.spec_values(props) and doc["model"] == SC.spec_values(model_sensor["properties"])
    assert (doc["model"]["resolution_w"], doc["model"]["resolution_h"]) == (1280, 704)
    s = record["camera"]["letterbox"]["scale"]
    assert doc["model"]["angle_to_pixeldist_poly"] == pytest.approx(
        [s * c for c in doc["runtime"]["angle_to_pixeldist_poly"]]
    )
    assert model_sensor["nominalSensor2Rig_FLU"] == sensor["nominalSensor2Rig_FLU"]
    assert set(record["proxy"]) == set(SC.PROXY_FILES) and record["camera"]["frames"] == "scene_model"
    assert sensor["nominalSensor2Rig_FLU"]["roll-pitch-yaw"] == pytest.approx([0, 0, 0], abs=1e-9)
    assert sensor["nominalSensor2Rig_FLU"]["t"] == [1.2, 0.0, 1.3]
    start = T0 + offset
    ego = _rows(m["clipgt/egomotion_estimate.parquet"])
    assert ego[0]["key"]["timestamp_micros"] == start and len(ego) == 201 - 16
    assert ego[0]["egomotion_estimate"]["location"]["x"] == pytest.approx(0.5 * offset / 100_000)
    assert ego[0]["egomotion_estimate"]["orientation"] == pytest.approx({"x": 0, "y": 0, "z": 0, "w": 1})
    assert len(_rows(m["clipgt/road_boundary.parquet"])) == 2 and _rows(m["clipgt/lane_line.parquet"]) == []
    assert "clipgt/lane.parquet" not in m and "map.xodr" in m
    rig = json.loads(m["rig_trajectories.json"])["rig_trajectories"][0]
    first = rig["cameras_frame_timestamps_us"][UID][0]
    assert rig["T_rig_world_timestamps_us"][0] == start and first[0] >= start > first[0] - 62_500
    (frame,) = [n for n in m if n.startswith("frames/")]
    assert frame == f"frames/camera_front_wide_120fov/{first[1]}.jpeg" and m[frame][:3] == b"\xff\xd8\xff"
    assert Image.open(io.BytesIO(m[frame])).size == (640, 480)  # as recorded: the proxy puts it into the model's
    cam = record["camera"]
    assert (cam["scene_model"]["model"], cam["model"]["model"], cam["fitted"]) == ("opencv_pinhole", "ftheta", True)
    assert (cam["runtime"]["resolution_w"], cam["runtime"]["resolution_h"]) == (640, 480)
    assert record["inputs"] == {"scene_usdz": {"sha256": "a" * 64}} and record["scale"]["scale"] == 10.5
    assert (record["map"], record["first_frame"]["frame_end_us"]) == (
        {"source": "map.xodr", "road_boundaries": 2, "lane_lines": 0, "junction_roads": 0, "z_offset_m": 0.0},
        first[1],
    )
    params = dict(SC.params(record))
    assert params["renderer_scene_camera_fitted"] == "1" and float(params["renderer_scene_camera_fit_max_px"]) > 0
    assert params["renderer_scene_map"] == "map.xodr" and params["renderer_scene_scale"] == "10.5"


def test_another_front_camera_is_renamed_and_the_one_of_that_name_leaves_the_rig(tmp_path):
    usdz = _scene(tmp_path / "scene.usdz", FTHETA, name="camera_front", also={"camera_front_wide_120fov": PINHOLE},
                  extra={"frames/camera_front_wide_120fov/1000037000.jpeg": b"\xff\xd8\xff old"})  # fmt: skip
    record, _ = SC.convert(usdz, "camera_front", 400_000, Frames(FTHETA, "camera_front"))
    rig = json.loads(_members(usdz)["rig_trajectories.json"])
    assert [c["logical_sensor_name"] for c in rig["camera_calibrations"].values()] == ["camera_front_wide_120fov"]
    assert list(rig["rig_trajectories"][0]["cameras_frame_timestamps_us"]) == [UID]
    assert [n for n in _members(usdz) if n.startswith("frames/")] == [record["first_frame"]["member"]]
    assert (record["camera"]["scene_camera"], record["camera"]["fitted"]) == ("camera_front", False)


def test_a_scene_without_a_map_gets_empty_map_files_and_a_warning(tmp_path):
    usdz = _scene(tmp_path / "scene.usdz")
    record, warnings = SC.convert(usdz, "camera_front_wide_120fov", 0, Frames())
    m = _members(usdz)
    assert _rows(m["clipgt/road_boundary.parquet"]) == [] and _rows(m["clipgt/lane_line.parquet"]) == []
    assert record["map"]["source"] == "none" and any("no road or lane conditioning" in w for w in warnings)
    assert record["start"]["rig_start_us"] == T0  # no offset: nothing is cut, as AlpaSim cuts nothing at 0


def test_a_poor_fit_warns_and_the_scene_still_converts(tmp_path):
    """Focal lengths far apart fit no FTheta model well."""
    cm = json.loads(json.dumps(PINHOLE))
    cm["parameters"]["focal_length"] = [400.0, 700.0]
    _, warnings = SC.convert(_scene(tmp_path / "scene.usdz", cm), "camera_front_wide_120fov", 0, Frames(cm))
    assert any(f"above {SC.FIT_LIMIT_PX:g} px" in w for w in warnings), warnings


@pytest.mark.parametrize(
    "camera,offset,frames,why",
    [
        ("camera_front", 0, Frames(), r"has 0 camera\(s\) camera_front"),
        ("camera_front_wide_120fov", 30_000_000, Frames(), "after the last rig pose"),
        ("camera_front_wide_120fov", 0, Frames(shift_us=-T0), "within half a frame period"),  # another time base
    ],
)
def test_the_converter_stops_on_a_scene_that_would_fail(tmp_path, camera, offset, frames, why):
    with pytest.raises(ValueError, match=why):
        SC.convert(_scene(tmp_path / "scene.usdz"), camera, offset, frames)


def test_a_start_within_one_control_step_of_time_0_says_what_to_give(tmp_path):
    """A clip that starts at 0: the video model's force-GT blend needs one control step before the first pose."""
    usdz = _scene(tmp_path / "scene.usdz", t0=0)
    with pytest.raises(ValueError, match=rf"give START_OFFSET_US of {SC.CONTROL_STEP_US} or more"):
        SC.convert(usdz, "camera_front_wide_120fov", 100_000, Frames())


def _pinhole(f: float, k: list[float]) -> dict:
    cm = json.loads(json.dumps(PINHOLE))
    cm["parameters"].update(focal_length=[f, f], radial_coeffs=[*k, 0.0, 0.0, 0.0][:6])
    return cm


def test_a_lens_that_folds_inside_the_frame_s_corner_keeps_a_close_fit():
    """The fit keeps the closest polynomial that rises to the frame's corner."""
    fit = SC.fit_ftheta(_model(_pinhole(544.8, [0.116, -0.197, -0.1])))["fit"]
    assert fit["max_px"] < SC.FIT_LIMIT_PX and fit["degree"] >= 4 and fit["domain"] in ("image", "frame")
    assert fit["rises_to_deg"] > 45 and 0 <= fit["inverse_max_model_px"] < SC.FIT_LIMIT_PX


def test_a_strongly_distorted_lens_warns_about_the_inverse_too(tmp_path):
    """The server derives the backward polynomial from the forward one. Off by more than the limit is a warning,
    never a refusal."""
    cm = _pinhole(400.0, [-0.3, 0.08])
    _, warnings = SC.convert(_scene(tmp_path / "scene.usdz", cm), "camera_front_wide_120fov", 0, Frames(cm))
    assert any(w.startswith("the FTheta fit of") and "inverse that the server derives" in w for w in warnings)


def test_a_first_frame_of_another_scale_is_resized_and_another_aspect_says_what_to_do(tmp_path):
    """The same rule as RENDERER=recorded."""
    big = json.loads(json.dumps(PINHOLE))
    big["parameters"]["resolution"] = [1280, 960]
    usdz = _scene(tmp_path / "scene.usdz")
    record, _ = SC.convert(usdz, "camera_front_wide_120fov", 0, Frames(big))
    assert record["first_frame"]["source_size"] == [1280, 960] and record["first_frame"]["member"] in _members(usdz)
    big["parameters"]["resolution"] = [1280, 720]
    with pytest.raises(ValueError, match=r"another aspect ratio\): give --front-camera"):
        SC.convert(_scene(tmp_path / "other.usdz"), "camera_front_wide_120fov", 0, Frames(big))


def test_junction_roads_give_no_road_edges_and_the_lines_lie_on_the_road():
    """Junction edges would cross the intersection, and ClipGT maps have none there. The lines drop from the rig's z by
    the rig box's underside (usdz_add_flat_ground.py's rule)."""
    connector = (
        '  <road id="2" length="20" junction="{j}">\n'
        '    <planView><geometry s="0" x="200" y="50" hdg="0" length="20"><line/></geometry></planView>\n'
        f'    <elevationProfile><elevation s="0" a="{RIG_Z}" b="0" c="0" d="0"/></elevationProfile>\n'
        '    <lanes><laneSection s="0"><center><lane id="0" type="none"/></center>\n'
        '      <right><lane id="-1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane></right>\n'
        "    </laneSection></lanes>\n  </road>\n</OpenDRIVE>"
    )
    plain, _, plain_skipped = SC.map_lines(xodr_road().replace("</OpenDRIVE>", connector.format(j="-1")))
    bounds, lines, skipped = SC.map_lines(xodr_road().replace("</OpenDRIVE>", connector.format(j="1")), -0.4)
    assert (plain_skipped, skipped, len(plain) - len(bounds), lines) == (0, 1, 2, [])
    assert all(y < 40 for b in bounds for _, y, _ in b)  # nothing at the connector (y = 50)
    assert {round(z, 6) for b in bounds for *_, z in b} == {round(RIG_Z - 0.4, 6)}
    below = SC.ground_below({"rig_bbox": {"centroid": [1.5, 0, 0.4], "dim": [4.5, 1.9, 1.6]}})
    assert below == pytest.approx(-0.4) and SC.ground_below({}) == 0.0


def _own_scene_runner(
    tmp_path: Path, usdz: Path, scene_usdz: str, sim_auto: bool = False, start_us: str = "400000"
) -> tuple[subprocess.CompletedProcess, Path]:
    """renderer_own_scene with a stub aws and ncore_venv (this Python, which has numpy, Pillow, pyarrow and
    defusedxml). sim_auto: source the Sim-Auto helper after the OmniDreams one, as run_alpasim.sh does (D44)."""
    import sys

    code, up, stub = tmp_path / "code", tmp_path / "up", tmp_path / "stub"
    for d in (code, up, stub):
        d.mkdir()
    for f in ("omnidreams_renderer/scene.py", "map_check.py", "scene_edit_usdz.py"):
        (code / Path(f).name).write_bytes((ROOT / "scripts" / f).read_bytes())
    (tmp_path / "ncore_clip.sh").write_text(f"ncore_venv() {{ NCORE_PY={sys.executable}; }}\n")
    write_exe(
        stub,
        "aws",
        f"""[ "$1 $2" = "s3 cp" ] || exit 2
case "$3" in
  s3://b/code/scripts/ncore_clip.sh) cp "{tmp_path}/ncore_clip.sh" "$4" ;;
  s3://b/code/scripts/*) cp "{ROOT}/scripts/${{3#s3://b/code/scripts/}}" "$4" ;;
  *) cp "$3" "{up}/${{4##*/}}" ;;
esac
""",
    )
    body = (
        'phase() { echo "[PHASE] $*"; }; run_record() { echo "RECORD $*"; }\n. "$1"\n'
        + (
            '. "$3"\nSIM_AUTO_IMAGE=pai-sim-auto-renderer:t RENDERER_HOME=/home/ubuntu/pai-sim-auto\n'
            if sim_auto
            else ""
        )
        + 'OWN_SCENE_ARGS=("scenes.suite_configs=[x]"); OWN_START_PENDING=1\n'
        'renderer_own_scene "$2"; rc=$?; printf "ARG %s\\n" "${OWN_SCENE_ARGS[@]}"; echo "PENDING=$OWN_START_PENDING"\n'
        '[ "$rc" != 0 ] || { renderer_wizard_args && printf "WIZ %s\\n" "${RENDERER_ARGS[@]}"; }; exit $rc\n'
    )
    r = subprocess.run(
        ["bash", "-c", body, "_", str(HELPER), str(usdz), *([str(SIM_AUTO_HELPER)] if sim_auto else [])],
        capture_output=True,
        text=True,
        timeout=120,
        env={
            "PATH": f"{stub}:/usr/bin:/bin:/usr/sbin:/sbin",
            "BUCKET": "b",
            "S3": "s3://b/runs/stage=alpasim/dt=2026-01-01/run_id=r",
            "RENDERER_CODE": str(code),
            "RENDERER_SCENE_DIR": str(tmp_path / "scene-dir"),
            "SCENE_USDZ": scene_usdz,
            "START_OFFSET_US": start_us,
            "SCENE_SHA256_GOT": "b" * 64,
            "PIN_INGEST_NCORE_PIP": "nvidia-ncore==19.8.6 numpy==1.26.4 pyarrow==25.0.1 pillow==13.0.0",
            "PIN_MAP_TOOLS_PIP": "defusedxml==0.7.1",
            "PIN_OMNIDREAMS_PIPELINE_CONFIG": "omnidreams",
            "PIN_OMNIDREAMS_SEED": "1",
            **(pins_env() if sim_auto else {}),
        },
    )
    return r, up


def test_the_runner_converts_the_scene_and_starts_alpasim_at_0(tmp_path):
    """The copy is already cut, and AlpaSim's video-model renderer takes no start offset. The proxy takes the camera
    files (D33)."""
    first = T0 + 62_500 * 7 + 7_000  # the first frame that opens 400 ms after the first rig pose
    frames = {f"frames/camera_front_wide_120fov/{T0 + 62_500 * k + 7_000}.jpeg": _jpeg(640, 480) for k in (6, 7, 8)}
    usdz = _scene(tmp_path / "scene.usdz", extra=frames)
    r, up = _own_scene_runner(tmp_path, usdz, "s3://b/runs/stage=alpasim/x/scene.usdz")
    assert r.returncode == 0, r.stdout + r.stderr
    # the scene's suite stays AUTO: own_scene_start_resolve writes no explicit start
    assert "PENDING=0" in r.stdout.splitlines() and "ARG scenes.suite_configs=[x]" in r.stdout
    assert f"RECORD param renderer_scene_first_frame_us {first}" in r.stdout
    assert "RECORD param renderer_scene_camera camera_front_wide_120fov" in r.stdout
    record = (up / "renderer-scene.json").read_bytes()
    assert f"RECORD param renderer_scene_record sha256:{__import__('hashlib').sha256(record).hexdigest()}" in r.stdout
    assert json.loads(record)["inputs"] == {"scene_usdz": {"sha256": "b" * 64}}
    assert [n for n in _members(usdz) if n.startswith("frames/")] == [f"frames/camera_front_wide_120fov/{first}.jpeg"]
    proxy = tmp_path / "scene-dir" / "proxy"
    assert sorted(p.name for p in proxy.iterdir()) == sorted(SC.PROXY_FILES)
    wiz = dict(a.removeprefix("WIZ ").split("=", 1) for a in r.stdout.splitlines() if a.startswith("WIZ services."))
    assert f"'{proxy}:{GP_MOUNT}:ro'" in wiz["services.renderer.volumes"]
    assert f"'--scene-camera','{GP_MOUNT}'" in wiz["services.renderer.command"]
    GP.SceneCamera(str(proxy))


def test_a_scene_with_no_frame_source_says_to_give_its_nurec_run(tmp_path):
    r, _ = _own_scene_runner(tmp_path, _scene(tmp_path / "scene.usdz"), "s3://b/runs/stage=alpasim/x/scene.usdz")
    assert r.returncode == 1 and "give NUREC_RUN=<run-id>" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize(
    "driver,size,ok",
    [("alpamayo1_5_1cam", [512, 288], False), ("alpamayo1_5_1cam", [640, 480], True), ("vavam", [512, 288], True)],
)
def test_a_built_in_driver_s_smallest_frame_applies_to_the_scene_camera(tmp_path, driver, size, ok):
    """The driver gets the frames at the scene camera's size. VaVAM rectifies to its own size (D33)."""
    cm = json.loads(json.dumps(PINHOLE))
    cm["parameters"]["resolution"] = size
    usdz = _scene(tmp_path / "scene.usdz", cm)
    body = 'phase() { echo "[PHASE] $*"; }\n. "$1"\n. "$2"\nrenderer_scene_min_hw "$3" camera_front_wide_120fov'
    r = subprocess.run(
        ["bash", "-c", body, "_", str(ROOT / "scripts/own_scene.sh"), str(HELPER), str(usdz)],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": "/usr/bin:/bin", "DRIVER": driver},
    )
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    assert ok or "use DRIVER=vavam, or --front-camera of a camera of at least 576x320" in r.stdout


def test_frames_of_the_scene_without_the_frame_at_the_start_are_not_its_source(tmp_path):
    """An NVIDIA artifact holds its first frame only: the runner needs the NCore sequence of the scene's NuRec run."""
    first = {f"frames/camera_front_wide_120fov/{T0 + 62_500 + 7_000}.jpeg": _jpeg(640, 480)}
    usdz = _scene(tmp_path / "scene.usdz", extra=first)
    r, _ = _own_scene_runner(tmp_path, usdz, "s3://b/runs/stage=alpasim/x/scene.usdz")
    assert r.returncode == 1 and "has no frame at that start" in r.stdout, r.stdout + r.stderr
    assert "give NUREC_RUN=<run-id>" in r.stdout


def _jpeg(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (90, 90, 90)).save(buf, "JPEG")
    return buf.getvalue()


def test_the_plan_names_the_scene_the_camera_and_the_map():
    from pipeline_cli.lib import launch

    given = {"RENDERER": "omnidreams", "NUREC_RUN": "01mcc5rm000000000000000018", "FRONT_CAMERA": "camera_front"}
    lines = launch.renderer_notes("alpasim", given)
    text = "\n".join(lines)
    assert "a scene from your drives (01mcc5rm000000000000000018)" in text
    start = next(x for x in lines if x.startswith("start"))  # the default of own_scene.sh, with its value
    assert f"{load_module('map_check_plan', ROOT / 'scripts/map_check.py').OWN_SCENE_START_OFFSET_US} us" in start
    cam = next(x for x in lines if x.startswith("camera"))
    assert "camera_front" in cam and f"above {S.OMNIDREAMS_FIT_LIMIT_PX:g} px" in cam and "1280x704" in cam
    assert "no road or lane conditioning" in next(x for x in lines if x.startswith("map"))
    lines = launch.renderer_notes("alpasim", {**given, "SCENE_MAP": "s3://b/datasets/maps/a/map.xodr"})
    assert "s3://b/datasets/maps/a/map.xodr" in next(x for x in lines if x.startswith("map"))
    assert not any(
        x.startswith(("camera", "map")) for x in launch.renderer_notes("alpasim", {"RENDERER": "omnidreams"})
    )


def test_calibration_json_of_the_steps_holds_both_camera_models(tmp_path):
    from test_rollout_steps import _log

    rs = load_module("rollout_steps_scene", ROOT / "scripts/flywheel/rollout_steps.py")
    usdz = _scene(tmp_path / "scene.usdz")
    record, _ = SC.convert(usdz, "camera_front_wide_120fov", 0, Frames())
    (tmp_path / "renderer-scene.json").write_text(json.dumps(record))
    root = tmp_path / "rollouts"
    (root / "own-scene-1" / "r0").mkdir(parents=True)
    (root / "own-scene-1" / "r0" / "rollout.asl").write_bytes(_log(2))
    assert rs.main([str(root), str(tmp_path / "steps"), str(tmp_path / "renderer-scene.json")]) == 0
    (cam,) = json.loads((tmp_path / "steps/own-scene-1/r0/calibration.json").read_text())["cameras"]
    assert cam["model"] == "opencv_pinhole"  # what the made-up log's CameraSpec has
    assert cam["scene"]["scene_model"]["model"] == "opencv_pinhole" and cam["scene"]["fitted"] is True
    assert set(cam["scene"]) == set(rs.SCENE_CAMERA_KEYS)
    # the proxy re-projects the driver's frames: only the model saw FTheta
    assert (cam["scene"]["frames"], cam["scene"]["model"]["resolution_w"]) == ("scene_model", 1280)
    (tmp_path / "bad.json").write_text("{}")
    assert rs.main([str(root), str(tmp_path / "steps2"), str(tmp_path / "bad.json")]) == 1


def test_the_cut_moves_each_cameras_linear_start_frame_index():
    """NuRec's index of each camera's first frame in the sequence: a cut of n frames moves it by n."""
    traj = {
        "T_rig_world_timestamps_us": [1_000_000 + 100_000 * i for i in range(11)],
        "T_rig_worlds": [[[1, 0, 0, 0.1 * i], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] for i in range(11)],
        "cameras_frame_timestamps_us": {"cam": [[1_000_000 + 62_500 * k, 1_010_000 + 62_500 * k] for k in range(16)]},
        "cameras_linear_start_frame_indices": {"cam": 5},
    }
    SC.cut(traj, 0)
    assert traj["cameras_linear_start_frame_indices"] == {"cam": 5}
    SC.cut(traj, 200_000)  # the frames that open at or after 1_200_000: k >= 4 (3.2 rounds up)
    assert traj["cameras_frame_timestamps_us"]["cam"][0][0] == 1_000_000 + 62_500 * 4
    assert traj["cameras_linear_start_frame_indices"] == {"cam": 5 + 4}


# --- D44: the converter at Sim-Auto's frame and control step -----------------------------------------------------
SIM_FRAME = (832, 480)  # stages.SIM_AUTO_FRAME
SIM_STEP = 399_996  # stages.SIM_AUTO_CONTROL_STEP_US


def test_the_converter_facts_of_sim_auto_are_those_of_stages_and_the_adapter():
    """The preset's chunk is 12 frames of 30 FPS, and the adapter's launcher takes 480p."""
    sim_check = load_module("sim_auto_scene_check", ROOT / "scripts/sim_auto_renderer/check.py")
    assert SIM_FRAME == S.SIM_AUTO_FRAME and SIM_STEP == S.SIM_AUTO_CONTROL_STEP_US == sim_check.CONTROL_STEP_US
    assert SIM_STEP == sim_check.CHUNKS["chunk_frames"] * sim_check.FRAME_US
    body = '. "$1"\n. "$2"\necho "$RENDERER_MODEL_FRAME $RENDERER_CONTROL_STEP_US $RENDERER_NAME $RENDERER_RESOLUTION"'
    r = run_bash(body, HELPER, SIM_AUTO_HELPER, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.stdout.split() == ["832x480", str(SIM_STEP), "sim-auto", "480p"], r.stdout + r.stderr
    assert SC.parse_frame("832x480") == SIM_FRAME
    for bad in ("832", "832x", "x480", "0x480", "832x-1", "9999x480", "832x480x1", "a x b"):
        with pytest.raises(ValueError, match="width>x<height"):
            SC.parse_frame(bad)


@pytest.mark.parametrize("cm", [PINHOLE, FTHETA])
def test_a_model_frame_of_832x480_gets_its_own_camera_letterbox_and_pixel_maps(cm):
    """The generator makes 832x480 and Ludus draws its controls in it, so the adapter's resize and Ludus' rescale
    change nothing."""
    m = _model(cm)
    w, h = m["resolution_w"], m["resolution_h"]
    with SC.model_frame(SIM_FRAME):
        fitted = SC.fit_ftheta(m)
        into, back, unmapped = SC.camera_maps(m, fitted)
    model, lb = fitted["model"], fitted["letterbox"]
    assert (SC.FRAME_W, SC.FRAME_H) == S.OMNIDREAMS_FRAME  # restored
    assert (model["resolution_w"], model["resolution_h"]) == SIM_FRAME
    assert (lb["width"], lb["height"]) == SIM_FRAME and lb["scale"] == pytest.approx(min(832 / w, 480 / h))
    assert lb["offset_x"] == pytest.approx((832 - lb["scale"] * w) / 2)
    assert lb["offset_y"] == pytest.approx((480 - lb["scale"] * h) / 2)
    assert (into.shape, back.shape, unmapped) == ((480, 832, 2), (h, w, 2), 0)
    assert np.isfinite(back).all() and back[..., 0].max() <= 832 - 0.5 and back[..., 1].max() <= 480 - 0.5
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    img = np.stack([127 + 100 * np.sin(us / 23.0), 127 + 100 * np.cos(vs / 17.0), np.full(us.shape, 60.0)], -1)
    img = img.astype(np.uint8)
    out = GP.Remap(back, (480, 832))(GP.Remap(into, (h, w))(img))
    diff = np.abs(out.astype(float) - img)
    assert out.shape == img.shape and diff.mean() < 2.5 and np.percentile(diff, 99) < 14, (diff.mean(), diff.max())


def test_the_converter_writes_the_sim_auto_frame_into_the_proxy_files_and_the_record(tmp_path):
    """The next default conversion is OmniDreams' again."""
    usdz = _scene(tmp_path / "scene.usdz", extra={"map.xodr": xodr_road(offset=1.75)})
    (tmp_path / "proxy").mkdir()
    record, _ = SC.convert(
        usdz, "camera_front_wide_120fov", 1_680_271, Frames(), None, tmp_path / "proxy", SIM_FRAME, SIM_STEP
    )
    doc = json.loads((tmp_path / "proxy/camera.json").read_text())
    assert (doc["model"]["resolution_w"], doc["model"]["resolution_h"]) == SIM_FRAME
    assert (doc["runtime"]["resolution_w"], doc["runtime"]["resolution_h"]) == (640, 480)
    assert record["model_frame"] == list(SIM_FRAME) and record["start"]["control_step_us"] == SIM_STEP
    assert record["camera"]["model"]["resolution_w"] == 832 and record["camera"]["letterbox"]["height"] == 480
    assert dict(SC.params(record))["renderer_scene_model_frame"] == "832x480"
    GP.SceneCamera(str(tmp_path / "proxy"))  # the proxy checks the maps against the sizes of camera.json
    (tmp_path / "default").mkdir()
    again, _ = SC.convert(
        _scene(tmp_path / "again.usdz"), "camera_front_wide_120fov", 1_680_271, Frames(), None, tmp_path / "default"
    )
    assert again["model_frame"] == list(S.OMNIDREAMS_FRAME) and again["start"]["control_step_us"] == SC.CONTROL_STEP_US
    assert dict(SC.params(again))["renderer_scene_model_frame"] == "1280x704"


def test_the_start_rule_takes_the_control_step_of_the_renderer(tmp_path):
    """A clip that starts at 0: 300 ms passes for OmniDreams' chunk (266,664 us), not for Sim-Auto's (399,996 us)."""
    frames = Frames(shift_us=-T0)
    SC.convert(_scene(tmp_path / "a.usdz", t0=0), "camera_front_wide_120fov", 300_000, frames)
    with pytest.raises(ValueError, match=rf"\({SIM_STEP} us\): give START_OFFSET_US of {SIM_STEP} or more"):
        SC.convert(
            _scene(tmp_path / "b.usdz", t0=0), "camera_front_wide_120fov", 300_000, frames,
            frame=SIM_FRAME, control_step_us=SIM_STEP,
        )  # fmt: skip
    SC.convert(
        _scene(tmp_path / "c.usdz", t0=0), "camera_front_wide_120fov", SIM_STEP, frames,
        frame=SIM_FRAME, control_step_us=SIM_STEP,
    )  # fmt: skip


def test_the_runner_converts_a_scene_from_your_drives_for_sim_auto(tmp_path):
    """The renderer mounts the proxy's files as for OmniDreams (D44)."""
    frames = {f"frames/camera_front_wide_120fov/{T0 + 62_500 * k + 7_000}.jpeg": _jpeg(640, 480) for k in (6, 7, 8)}
    usdz = _scene(tmp_path / "scene.usdz", extra=frames)
    r, up = _own_scene_runner(tmp_path, usdz, "s3://b/runs/stage=alpasim/x/scene.usdz", sim_auto=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PENDING=0" in r.stdout.splitlines() and "RECORD param renderer_scene_model_frame 832x480" in r.stdout
    record = json.loads((up / "renderer-scene.json").read_bytes())
    assert record["model_frame"] == [832, 480] and record["start"]["control_step_us"] == SIM_STEP
    proxy = tmp_path / "scene-dir" / "proxy"
    assert sorted(p.name for p in proxy.iterdir()) == sorted(SC.PROXY_FILES)
    assert json.loads((proxy / "camera.json").read_text())["model"]["resolution_w"] == 832
    wiz = dict(a.removeprefix("WIZ ").split("=", 1) for a in r.stdout.splitlines() if a.startswith("WIZ services."))
    assert f"'{proxy}:{GP_MOUNT}:ro'" in wiz["services.renderer.volumes"]
    command = wiz["services.renderer.command"]
    assert "'/opt/pai-renderer/sim_auto_proxy.py'" in command
    assert f"'--scene-camera','{GP_MOUNT}','--','/opt/cosmos/bin/python'" in command
    GP.SceneCamera(str(proxy))
    # a start within the renderer's own chunk stops the converter
    (tmp_path / "short").mkdir()
    early = {f"frames/camera_front_wide_120fov/{62_500 * k + 7_000}.jpeg": _jpeg(640, 480) for k in (5, 6, 7)}
    s0 = _scene(tmp_path / "short" / "s0.usdz", extra=early, t0=0)
    short, _ = _own_scene_runner(tmp_path / "short", s0, "s3://b/x/s.usdz", True, "300000")
    assert short.returncode == 1 and "FAIL: the scene cannot be converted for RENDERER=sim-auto" in short.stdout

#!/usr/bin/env python3
"""scene.py: a scene from your drives in the form that AlpaSim's video-model renderer reads (RENDERER=omnidreams;
docs/design/generative-simulation.md D27-D31, D33). scripts/alpasim_renderer.sh renderer_own_scene runs it on the GPU
host, after own_scene.sh prepare_own_scene and before the clone, in the NCore venv (numpy, pillow, pyarrow and
defusedxml; scripts/ncore_clip.sh ncore_venv), with map_check.py and scene_edit_usdz.py next to it or one folder up.

  <python> -I scene.py <scene.usdz> --camera <name> --start-offset-us <us> --record <out.json> --proxy-dir <dir>
      [--model-frame <W>x<H>] [--control-step-us <us>]
      [--ncore-clip <dir> --ncore-tools <dir>] [--input <name>=<sha256>]...

--model-frame is the frame that the video model makes (default: OmniDreams' 1280x704; Sim-Auto: 832x480, D44) and
--control-step-us the control step of its chunking (default: OmniDreams' 8 frames; Sim-Auto: 399996).

It rewrites this run's copy of the scene in place (the scene in S3 does not change), in the scene camera's own size,
which AlpaSim's runtime, the driver and the videos see (D29, D33):
  rig_trajectories.json                 cut at the rollout start by AlpaSim's own rule (Rig.clip_start: the rig from
                                        the start, the camera frames that open at or after it), and the chosen camera
                                        named camera_front_wide_120fov, the one camera of the renderer and its drivers
  clipgt/calibration_estimate.parquet   that camera as a forward FTheta model at its own size (AlpaSim's video-model
                                        path takes FTheta cameras only): the model's FTheta camera (an FTheta camera
                                        scaled, any other model fitted) taken back to the scene's size
  clipgt/egomotion_estimate.parquet     the rig poses from the start
  clipgt/road_boundary.parquet, clipgt/lane_line.parquet
                                        the map of map.xodr (road boundaries and lane lines from the lane borders), or
                                        zero rows without a map; a map that clipgt/ of the scene has stays as it is
  frames/camera_front_wide_120fov/<us>.jpeg
                                        the camera's frame at the start, as recorded; <us> is its exposure end
--proxy-dir gets what only the model sees, for guard_proxy.py --scene-camera (a read-only mount; D33):
  camera.json                           the camera of AlpaSim's session (the runtime's) and the model's camera
                                        (the model frame), as AlpaSim parses them, and the sha256 of the two files
  calibration_estimate.parquet          the model's camera in the ClipGT form, for the session's map
  maps.npz                              model_to_scene: the scene pixel of each model pixel (the first frame into the
                                        model's camera); scene_to_model: the model pixel of each scene pixel (the
                                        model's frames back to the scene camera's own model and size)
The first frame comes from the NCore sequence of the scene's NuRec run (--ncore-clip, with recorded_frames.py and
transfer_ncore/ in --ncore-tools: scripts/log_replay.sh recorded_source), else from frames/<camera>/ of the scene.
--record gets the converter's record (renderer-scene.json of the run folder). stdout: "param <key> <value>" lines for
run.json, "warning <text>" and "note <text>" lines for the runner's log. Exit 0, 1 (a finding on stderr), 2 (usage).
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import statistics
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# 2: the copy holds the scene camera at its own size and its recorded first frame. The model's camera goes to
# --proxy-dir (D33)
VERSION = "2"
# As CAMERA of check.py. AlpaSim's logical ID is the ClipGT sensor name with ':' as '_'
CAMERA = "camera_front_wide_120fov"
SENSOR = "camera:front:wide:120fov"
# OMNIDREAMS_FRAME of stages.py. The server resizes a first frame of another size and scales a camera of another size
# by one factor for both axes, so the camera and the frame are written at this size. model_frame() sets another size
# for one conversion
FRAME_W, FRAME_H = 1280, 704
DEFAULT_FRAME = (FRAME_W, FRAME_H)
# Pixels of the scene's camera: above it a fit warns, never refuses (OMNIDREAMS_FIT_LIMIT_PX of stages.py)
FIT_LIMIT_PX = 3.0
# The server keeps 6 coefficients of the polynomial (c0 = 0, then up to the 5th power)
DEGREE = 5
# One 8-frame chunk at 30 FPS. The rollout start must be one control step or more after time 0. Sim-Auto passes its
# own step (SIM_AUTO_CONTROL_STEP_US of stages.py)
CONTROL_STEP_US = 8 * 33_333
JPEG_QUALITY = 95
# NuRec's camera_model type -> the model word of scripts/flywheel/rollout_steps.py. An ideal pinhole is an OpenCV
# pinhole with zero coefficients
MODELS = {
    "opencv-pinhole": "opencv_pinhole",
    "ideal-pinhole": "opencv_pinhole",
    "opencv-fisheye": "opencv_fisheye",
    "ftheta": "ftheta",
    "f-theta": "ftheta",
}
POLYS = ("ANGLE_TO_PIXELDIST", "PIXELDIST_TO_ANGLE")
# Each refusal of the chosen camera says what to do instead
OTHER_CAMERA = "give --front-camera of another camera of the scene, or run this scene with --renderer nurec"
# The fit's second domain beside the model's whole frame: the rays of the scene's image, where the fit's error is
# measured, and a margin of this part of the frame's corner radius
FIT_MARGIN = 0.05
# camera (FLU: x forward, y left, z up) -> OpenCV camera (x right, y down, z forward). ClipGT poses are FLU
FLU_TO_CV = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
MAP_MEMBERS = ("clipgt/lane.parquet", "clipgt/lane_line.parquet", "clipgt/road_boundary.parquet")
# guard_proxy.py SCENE_FILES reads these names, never names from the files
PROXY_FILES = ("camera.json", "calibration_estimate.parquet", "maps.npz")
# Pixels of the scene's camera between a pixel and the reprojection of its inverted ray: beyond it, the pixel is black
INVERSE_TOL_PX = 0.01


def _sibling(name: str):
    """A helper of scripts/ by path: next to this file on the instance (renderer_code), one folder up in the checkout."""
    for d in (HERE, HERE.parent):
        f = d / f"{name}.py"
        if f.is_file():
            spec = importlib.util.spec_from_file_location(f"pai_scene_{name}", f)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(f"{name}.py is not next to {Path(__file__).name}")


@contextlib.contextmanager
def model_frame(frame: tuple[int, int] | None):
    """Run with the model's frame set to frame (width, height; None: the default). The functions below read FRAME_W and
    FRAME_H, so a conversion at another frame sets them for its length and restores them."""
    global FRAME_W, FRAME_H
    keep = (FRAME_W, FRAME_H)
    FRAME_W, FRAME_H = frame or DEFAULT_FRAME
    try:
        yield
    finally:
        FRAME_W, FRAME_H = keep


def parse_frame(text: str) -> tuple[int, int]:
    """'832x480' -> (832, 480); anything else is a ValueError."""
    w, x, h = text.partition("x")
    if not (x and w.isdigit() and h.isdigit() and 0 < int(w) <= 4096 and 0 < int(h) <= 4096):
        raise ValueError(f"the model frame {text!r} is not <width>x<height> (each 1 to 4096)")
    return int(w), int(h)


# --- The scene's camera ----------------------------------------------------------------------------------------------
def _floats(v, n: int) -> list[float]:
    vals = [float(x) for x in (v or [])][:n]
    return vals + [0.0] * (n - len(vals))


def scene_model(cal: dict) -> dict:
    """NuRec's camera_calibrations entry {camera_model: {type, parameters}} -> the camera model in the form of
    rollout_steps.py (calibration.json): {model, params, resolution_w, resolution_h, shutter}."""
    cm = cal["camera_model"]
    kind, p = str(cm["type"]), cm["parameters"]
    if kind not in MODELS:
        raise ValueError(f"camera model {kind!r}: the converter reads {', '.join(MODELS)}: {OTHER_CAMERA}")
    word = MODELS[kind]
    w, h = (int(v) for v in p["resolution"])
    if not (0 < w <= 16384 and 0 < h <= 16384):
        raise ValueError(f"camera resolution {w}x{h}: {OTHER_CAMERA}")
    pp = _floats(p["principal_point"], 2)
    params: dict = {"principal_point_x": pp[0], "principal_point_y": pp[1]}
    if word in ("opencv_pinhole", "opencv_fisheye"):
        f = _floats(p["focal_length"], 2)
        params.update(focal_length_x=f[0], focal_length_y=f[1])
        if not (f[0] > 0 and f[1] > 0):
            raise ValueError(f"focal length {f}: {OTHER_CAMERA}")
    if word == "opencv_pinhole":
        ideal = kind == "ideal-pinhole"
        params.update(
            radial_coeffs=_floats(None if ideal else p.get("radial_coeffs"), 6),
            tangential_coeffs=_floats(None if ideal else p.get("tangential_coeffs"), 2),
            thin_prism_coeffs=_floats(None if ideal else p.get("thin_prism_coeffs"), 4),
        )
    elif word == "opencv_fisheye":
        params.update(radial_coeffs=_floats(p.get("radial_coeffs"), 4), max_angle=p.get("max_angle"))
    else:
        cde = p.get("linear_cde")
        if isinstance(cde, dict):
            cde = [cde.get("linear_c", 1.0), cde.get("linear_d", 0.0), cde.get("linear_e", 0.0)]
        c, d, e = (1.0, 0.0, 0.0) if cde is None else _floats(cde, 3)
        ref = str(p.get("reference_poly") or "").upper().rsplit(".", 1)[-1]
        params.update(
            reference_poly=ref if ref in POLYS else "UNKNOWN",
            pixeldist_to_angle_poly=[float(x) for x in p.get("pixeldist_to_angle_poly") or []],
            angle_to_pixeldist_poly=[float(x) for x in p.get("angle_to_pixeldist_poly") or []],
            max_angle=p.get("max_angle"),
            linear_cde={"linear_c": c, "linear_d": d, "linear_e": e},
        )
        if not (params["angle_to_pixeldist_poly"] or params["pixeldist_to_angle_poly"]):
            raise ValueError(f"an FTheta camera without a polynomial: {OTHER_CAMERA}")
    out = {"model": word, "params": params, "resolution_w": w, "resolution_h": h}
    out["shutter"] = str(p.get("shutter_type") or "UNKNOWN").upper().rsplit(".", 1)[-1]
    if p.get("external_distortion_parameters") is not None:
        out["external_distortion"] = True  # a windshield model: not in the fit (a warning)
    return out


def _poly(coeffs, x):
    return sum(c * x**k for k, c in enumerate(coeffs))


def _ftheta_rho(params: dict, theta):
    """FTheta: the pixel distance from the principal point of the rays at angle theta (the forward polynomial, else
    the backward one inverted along its rising part)."""
    fw = params["angle_to_pixeldist_poly"]
    if fw:
        return _poly(fw, theta)
    bw = params["pixeldist_to_angle_poly"]
    rho = np.linspace(0.0, 4.0 * 16384, 200_001)
    th = _poly(bw, rho)
    rising = np.concatenate([[True], np.cumprod(np.diff(th) > 0).astype(bool)])
    rho, th = rho[rising], th[rising]
    return np.where(theta <= th[-1], np.interp(theta, th, rho), np.nan)


def project(m: dict, theta, phi):
    """The rays at angle theta from the optical axis and at azimuth phi (OpenCV camera: x right, y down, z forward)
    -> pixels (u, v) of the camera model (the centre of the first pixel is 0, 0)."""
    p = m["params"]
    cx, cy = p["principal_point_x"], p["principal_point_y"]
    cos, sin = np.cos(phi), np.sin(phi)
    if m["model"] == "opencv_pinhole":
        t = np.tan(theta)
        x, y = t * cos, t * sin
        r2 = x * x + y * y
        k, (p1, p2), s = p["radial_coeffs"], p["tangential_coeffs"], p["thin_prism_coeffs"]
        radial = (1 + k[0] * r2 + k[1] * r2**2 + k[2] * r2**3) / (1 + k[3] * r2 + k[4] * r2**2 + k[5] * r2**3)
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x) + s[0] * r2 + s[1] * r2**2
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y + s[2] * r2 + s[3] * r2**2
        return p["focal_length_x"] * xd + cx, p["focal_length_y"] * yd + cy
    if m["model"] == "opencv_fisheye":
        k = p["radial_coeffs"]
        thd = theta * (1 + k[0] * theta**2 + k[1] * theta**4 + k[2] * theta**6 + k[3] * theta**8)
        return p["focal_length_x"] * thd * cos + cx, p["focal_length_y"] * thd * sin + cy
    rho, cde = _ftheta_rho(p, theta), p["linear_cde"]
    dx, dy = rho * cos, rho * sin
    return cx + cde["linear_c"] * dx + cde["linear_d"] * dy, cy + cde["linear_e"] * dx + dy


def letterbox(w: int, h: int) -> dict:
    """The uniform scale and the offsets that put a w x h frame into the model's frame (bars on two sides). In pixel
    edges: x_model = scale * x + offset_x; in pixel centres: u_model = scale * (u + 1/2) - 1/2 + offset_x."""
    s = min(FRAME_W / w, FRAME_H / h)
    return {
        "scale": s,
        "offset_x": (FRAME_W - s * w) / 2,
        "offset_y": (FRAME_H - s * h) / 2,
        "width": FRAME_W,
        "height": FRAME_H,
    }


def to_model(lb: dict, u, v):
    """Scene pixels (centres) -> model pixels (centres) by the letterbox."""
    s = lb["scale"]
    return s * (u + 0.5) - 0.5 + lb["offset_x"], s * (v + 0.5) - 0.5 + lb["offset_y"]


def _corner_radius(cx: float, cy: float) -> float:
    """The farthest corner of the model's frame from the principal point (the server's max ray angle is at it)."""
    return max(math.hypot(x - cx, y - cy) for x in (0, FRAME_W - 1) for y in (0, FRAME_H - 1))


def _rising_to(coeffs: list[float], radius: float) -> float | None:
    """The angle where the forward polynomial reaches radius, when it rises all the way to it (the server stops a
    session whose forward polynomial falls before the frame's corner); else None."""
    th = np.linspace(0.0, math.pi, 20_001)
    rho = _poly(coeffs, th)
    d = _poly([k * c for k, c in enumerate(coeffs)][1:], th)
    reach = np.nonzero(rho >= radius)[0]
    if not len(reach) or not np.all(d[: reach[0] + 2] > 0):
        return None
    return float(th[reach[0]])


def rises_to(coeffs: list[float]) -> float:
    """The angle (radians, up to pi) up to which a forward polynomial rises: past it, rays fold back onto pixels of
    smaller angles (renderer-scene.json records it for a driver that projects rays through the camera)."""
    th = np.linspace(0.0, math.pi, 20_001)
    fall = np.nonzero(_poly([k * c for k, c in enumerate(coeffs)][1:], th) <= 0)[0]
    return float(th[fall[0]]) if len(fall) else math.pi


def inverse_error(coeffs: list[float], cx: float, cy: float) -> float:
    """Our own check of the camera that the converter writes: the largest distance (pixels of the model's frame)
    between a pixel radius and the forward polynomial of the angle that a backward polynomial gives for it. The
    backward polynomial is fitted as the server derives it from a forward one at FLASHDREAMS_GRPC_REF (degree 5, c0 = 0,
    least squares on 500 angles up to where the forward polynomial first falls or passes the farthest border corner
    from the principal point)."""
    rmax = math.hypot(max(cx, FRAME_W - cx), max(cy, FRAME_H - cy))
    th = np.arange(1, 2001) * (math.pi / 2000)
    fall = np.nonzero(_poly([k * c for k, c in enumerate(coeffs)][1:], th) <= 0)[0]
    past = np.nonzero(_poly(coeffs, th) > rmax)[0]
    if len(past) and (not len(fall) or past[0] < fall[0]):
        top = th[past[0]]
    else:
        top = th[fall[0] - 1] if len(fall) and fall[0] > 0 else (0.0 if len(fall) else th[-1])
    if top <= 0:
        return math.inf
    ys = np.linspace(0.0, top, 500)
    xs = _poly(coeffs, ys)
    bw = [0.0, *np.linalg.lstsq(np.stack([xs**k for k in range(1, 6)], axis=1), ys, rcond=None)[0]]
    rho = np.linspace(0.0, min(_poly(coeffs, top), rmax), 2000)
    return float(np.abs(_poly(coeffs, _poly(bw, rho)) - rho).max())


def fit_ftheta(m: dict) -> dict:
    """The scene's camera as a forward FTheta model of the model's frame: {"model": its rollout_steps form, "fitted",
    "fit" (the errors when fitted), "letterbox"}.

    An FTheta camera with a forward polynomial of up to 6 coefficients is scaled by the letterbox: exact. Any other
    model is fitted: forward polynomials (c0 = 0, degree DEGREE down to 1) on two sets of the scene model's rays, those
    of its image with a margin (FIT_MARGIN) and all that land in the model's frame (the bars too: the model's own
    extension of the lens). Of those that rise to the frame's corner, the one with the smallest error wins. The error
    is the distance between the fitted pixel and the letterboxed pixel of each ray of the scene's image."""
    w, h = m["resolution_w"], m["resolution_h"]
    lb = letterbox(w, h)
    s = lb["scale"]
    p = m["params"]
    cx, cy = to_model(lb, p["principal_point_x"], p["principal_point_y"])
    radius = _corner_radius(cx, cy)
    cde = {"linear_c": 1.0, "linear_d": 0.0, "linear_e": 0.0}
    coeffs, fitted, fit = None, True, None
    if m["model"] == "ftheta" and 0 < len(p["angle_to_pixeldist_poly"]) <= DEGREE + 1:
        scaled = [0.0, *(s * c for c in p["angle_to_pixeldist_poly"][1:])]
        if abs(p["angle_to_pixeldist_poly"][0]) < 1e-6 and _rising_to(scaled, radius) is not None:
            coeffs, fitted, cde = scaled, False, dict(p["linear_cde"])
    if coeffs is None:
        top = {"opencv_pinhole": math.radians(89.0)}.get(m["model"], math.radians(179.0))
        theta = np.linspace(1e-5, top, 1200)[:, None]
        phi = np.linspace(0.0, 2 * math.pi, 720, endpoint=False)[None, :]
        u, v = project(m, theta, phi)
        um, vm = to_model(lb, u, v)
        r = np.hypot(um - cx, vm - cy)
        # per azimuth: the rays until one leaves the corner circle or the lens folds back
        ok = np.isfinite(r)
        ok[1:] &= np.diff(np.where(ok, r, -1.0), axis=0) > 0
        ok = np.cumprod(ok & (r <= radius * 1.02), axis=0).astype(bool)
        th_all, az_all = np.broadcast_to(theta, r.shape), np.broadcast_to(phi, r.shape)
        target = (um - cx) * np.cos(az_all) + (vm - cy) * np.sin(az_all)
        img = ok & (u >= -0.5) & (u <= w - 0.5) & (v >= -0.5) & (v <= h - 0.5)
        if not img.any():
            raise ValueError(f"no ray of the camera model lands in its own image: {OTHER_CAMERA}")
        mg = FIT_MARGIN * radius / s
        near = ok & (u >= -0.5 - mg) & (u <= w - 0.5 + mg) & (v >= -0.5 - mg) & (v <= h - 0.5 + mg)
        ti, ai = th_all[img], az_all[img]
        best = None
        for domain, sel in (("image", near), ("frame", ok)):
            for deg in range(DEGREE, 0, -1):
                a = np.stack([th_all[sel] ** k for k in range(1, deg + 1)], axis=1)
                cand = [0.0, *(float(c) for c in np.linalg.lstsq(a, target[sel], rcond=None)[0])]
                if _rising_to(cand, radius) is None:
                    continue
                rho = _poly(cand, ti)
                err = np.hypot(cx + rho * np.cos(ai) - um[img], cy + rho * np.sin(ai) - vm[img])
                if best is None or err.max() < best[0].max():
                    best = (err, cand, domain)
        if best is None:
            raise ValueError(f"no forward FTheta polynomial rises to the corner of the model's frame: {OTHER_CAMERA}")
        err, coeffs, domain = best
        fit = {
            "max_px": float(err.max() / s),
            "mean_px": float(err.mean() / s),
            "max_model_px": float(err.max()),
            "limit_px": FIT_LIMIT_PX,
            "degree": len(coeffs) - 1,
            "domain": domain,
            "rays": int(img.sum()),
            "inverse_max_model_px": inverse_error(coeffs, cx, cy),
            "rises_to_deg": math.degrees(rises_to(coeffs)),
        }
    coeffs = (coeffs + [0.0] * (DEGREE + 1))[: DEGREE + 1]
    corner = _rising_to(coeffs, radius)
    model = {
        "model": "ftheta",
        "params": {
            "principal_point_x": cx,
            "principal_point_y": cy,
            "reference_poly": "ANGLE_TO_PIXELDIST",
            "pixeldist_to_angle_poly": [],
            "angle_to_pixeldist_poly": coeffs,
            "max_angle": corner,
            "linear_cde": cde,
        },
        "resolution_w": FRAME_W,
        "resolution_h": FRAME_H,
        "shutter": "GLOBAL",  # AlpaSim's video-model cameras are global shutter (usdz_calibration.py)
    }
    return {"model": model, "fitted": fitted, "fit": fit, "letterbox": lb, "corner_angle_deg": math.degrees(corner)}


def at_scene_size(cam: dict, lb: dict, w: int, h: int) -> dict:
    """The model's FTheta camera taken back to the scene camera's own size by the inverse of the letterbox (a uniform
    scale and an offset of the same FTheta model): the camera that AlpaSim's runtime registers from the copy and gives
    the driver. AlpaSim's video-model path takes FTheta cameras only; guard_proxy.py gives the model its own camera
    (D33)."""
    s, p = lb["scale"], cam["params"]
    coeffs = [c / s for c in p["angle_to_pixeldist_poly"]]
    cx = (p["principal_point_x"] + 0.5 - lb["offset_x"]) / s - 0.5
    cy = (p["principal_point_y"] + 0.5 - lb["offset_y"]) / s - 0.5
    radius = max(math.hypot(x - cx, y - cy) for x in (0, w - 1) for y in (0, h - 1))
    params = {
        **p,
        "principal_point_x": cx,
        "principal_point_y": cy,
        "angle_to_pixeldist_poly": coeffs,
        "max_angle": _rising_to(coeffs, radius),
    }
    return {**cam, "params": params, "resolution_w": w, "resolution_h": h}


def _ftheta_rays(m: dict, u, v):
    """Pixels of a forward FTheta model (identity linear_cde) -> rays (theta, phi), up to its max_angle (NaN beyond)."""
    p = m["params"]
    dx, dy = u - p["principal_point_x"], v - p["principal_point_y"]
    th = np.linspace(0.0, p["max_angle"], 20_001)
    theta = np.interp(np.hypot(dx, dy), _poly(p["angle_to_pixeldist_poly"], th), th, right=np.nan)
    return theta, np.arctan2(dy, dx)


def _fold(m: dict) -> np.ndarray:
    """Per azimuth (720 bins over a turn), the largest ray angle up to which the image radius of the model keeps
    growing: a ray past it would land on the wrong side of the lens."""
    top = {"opencv_pinhole": math.radians(89.0)}.get(m["model"], math.radians(179.0))
    th = np.linspace(1e-5, top, 1200)[:, None]
    u, v = project(m, th, np.linspace(0.0, 2 * math.pi, 720, endpoint=False)[None, :])
    r = np.hypot(u - m["params"]["principal_point_x"], v - m["params"]["principal_point_y"])
    grow = np.isfinite(r)
    grow[1:] &= np.diff(np.where(grow, r, -1.0), axis=0) > 0
    n = np.cumprod(grow, axis=0).sum(axis=0)
    return np.where(n > 0, th[np.maximum(n - 1, 0), 0], 0.0)


def _rays_of(m: dict, u, v, guess) -> tuple:
    """Pixels of any camera model -> rays (theta, phi), by Newton steps on the ray's angle vector from guess (theta,
    phi); a pixel whose ray does not reproject within INVERSE_TOL_PX is NaN."""
    a = np.stack([guess[0] * np.cos(guess[1]), guess[0] * np.sin(guess[1])], axis=-1)
    a = np.where(np.isfinite(a), a, 0.0)
    h = 1e-6

    def at(x):
        return np.stack(project(m, np.hypot(x[..., 0], x[..., 1]), np.arctan2(x[..., 1], x[..., 0])), axis=-1)

    want = np.stack([u, v], axis=-1).astype(float)
    for _ in range(30):
        f = at(a) - want
        if np.nanmax(np.abs(f)) < 1e-6:
            break
        j0 = (at(a + [h, 0.0]) - at(a)) / h
        j1 = (at(a + [0.0, h]) - at(a)) / h
        det = j0[..., 0] * j1[..., 1] - j1[..., 0] * j0[..., 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            d0 = (j1[..., 1] * f[..., 0] - j1[..., 0] * f[..., 1]) / det
            d1 = (j0[..., 0] * f[..., 1] - j0[..., 1] * f[..., 0]) / det
        a = a - np.stack([d0, d1], axis=-1)
        a = np.where(np.isfinite(a), a, 0.0)
    ok = np.hypot(*np.moveaxis(at(a) - want, -1, 0)) <= INVERSE_TOL_PX
    theta, phi = np.hypot(a[..., 0], a[..., 1]), np.arctan2(a[..., 1], a[..., 0])
    return np.where(ok, theta, np.nan), phi


def camera_maps(scene: dict, fitted: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """The pixel maps of guard_proxy.py (x, y of pixel centres, float32, NaN: black): model_to_scene [FRAME_H, FRAME_W,
    2], the scene pixel that each model pixel sees (the first frame into the model's camera), scene_to_model [h, w,
    2], the model pixel that each scene pixel sees (the model's frames back to the scene camera's own model and size);
    and the count of scene pixels that come back black (no ray, or no pixel of the model's frame). An FTheta camera that the letterbox scales maps by the letterbox
    exactly; a fitted camera maps ray by ray through its own model, so the round trip is exact and the fit's error stays
    with the model's camera only (D33)."""
    w, h, lb, model = scene["resolution_w"], scene["resolution_h"], fitted["letterbox"], fitted["model"]
    s, ox, oy = lb["scale"], lb["offset_x"], lb["offset_y"]
    um, vm = np.meshgrid(np.arange(FRAME_W, dtype=float), np.arange(FRAME_H, dtype=float))
    us, vs = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    if not fitted["fitted"]:
        into = np.stack([(um + 0.5 - ox) / s - 0.5, (vm + 0.5 - oy) / s - 0.5], axis=-1)
        back = np.stack(to_model(lb, us, vs), axis=-1)
        return into.astype(np.float32), back.astype(np.float32), 0
    theta, phi = _ftheta_rays(model, um, vm)
    fold = _fold(scene)[np.round(np.mod(phi, 2 * math.pi) / (2 * math.pi) * 720).astype(int) % 720]
    with np.errstate(invalid="ignore"):
        theta = np.where(theta <= fold, theta, np.nan)
    into = np.stack(project(scene, theta, phi), axis=-1)
    theta, phi = _rays_of(scene, us, vs, _ftheta_rays(model, *to_model(lb, us, vs)))
    back = np.stack(project(model, theta, phi), axis=-1)
    # The fit can put an edge ray up to its error outside the frame: that pixel takes the frame's edge pixel, not black
    lo, hi, tol = np.zeros(2), np.array([FRAME_W - 1.0, FRAME_H - 1.0]), fitted["fit"]["max_model_px"] + 1
    with np.errstate(invalid="ignore"):
        near = np.all((back >= lo - tol) & (back <= hi + tol), axis=-1)
        back = np.where(near[..., None], np.clip(back, lo, hi), back)
        black = ~np.all(np.isfinite(back) & (back >= lo - 0.5) & (back <= hi + 0.5), axis=-1)
    return into.astype(np.float32), back.astype(np.float32), int(black.sum())


def spec_values(props: dict) -> dict:
    """The camera of ClipGT properties as AlpaSim's usdz_calibration.py parses them into the session's CameraSpec (what
    guard_proxy.py compares and sets)."""
    return {
        "resolution_w": int(props["width"]),
        "resolution_h": int(props["height"]),
        "principal_point_x": float(props["cx"]),
        "principal_point_y": float(props["cy"]),
        "angle_to_pixeldist_poly": [float(c) for c in props["polynomial"].split()],
        "linear_cde": [float(props["linear-c"]), float(props["linear-d"]), float(props["linear-e"])],
    }


def rpy_deg(r) -> list[float]:
    """A rotation -> roll, pitch, yaw in degrees of Rotation.from_euler("xyz") (AlpaSim and FlashDreams read it so)."""
    roll = math.atan2(float(r[2][1]), float(r[2][2]))
    pitch = math.asin(max(-1.0, min(1.0, -float(r[2][0]))))
    yaw = math.atan2(float(r[1][0]), float(r[0][0]))
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


def sensor_json(cam: dict, sensor_rig) -> str:
    """The ClipGT rig JSON of the one camera: AlpaSim (usdz_calibration.py) and both FlashDreams readers take it."""
    t = np.asarray(sensor_rig, float)
    r_flu = t[:3, :3] @ FLU_TO_CV  # the rotation of the camera's FLU axes into the rig
    p = cam["params"]
    props = {
        "Model": "ftheta",
        "cx": f"{p['principal_point_x']:.9g}",
        "cy": f"{p['principal_point_y']:.9g}",
        "width": str(cam["resolution_w"]),
        "height": str(cam["resolution_h"]),
        "polynomial": " ".join(f"{c:.12g}" for c in p["angle_to_pixeldist_poly"]),
        "polynomial-type": "angle-to-pixeldistance",
        "linear-c": f"{p['linear_cde']['linear_c']:.9g}",
        "linear-d": f"{p['linear_cde']['linear_d']:.9g}",
        "linear-e": f"{p['linear_cde']['linear_e']:.9g}",
    }
    sensor = {
        "name": SENSOR,
        "properties": props,
        "nominalSensor2Rig_FLU": {"roll-pitch-yaw": rpy_deg(r_flu), "t": [float(x) for x in t[:3, 3]]},
        "correction_sensor_R_FLU": {"roll-pitch-yaw": [0.0, 0.0, 0.0]},
        "correction_rig_T": [0.0, 0.0, 0.0],
    }
    return json.dumps({"rig": {"sensors": [sensor]}}, separators=(",", ":"))


# --- The rig, cut at the start ---------------------------------------------------------------------------------------
def _quat(m) -> np.ndarray:
    """A rotation matrix -> its unit quaternion (x, y, z, w)."""
    m = np.asarray(m, float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = 2 * math.sqrt(tr + 1)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2 * math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2 * math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def _matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _slerp(q0, q1, a: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    om = math.acos(d)
    return (math.sin((1 - a) * om) * q0 + math.sin(a * om) * q1) / math.sin(om)


def pose_at(t0: int, p0, t1: int, p1, t: int) -> list:
    """The rig pose at t between two poses (4 x 4): the translation linear, the rotation by slerp, as AlpaSim's
    Trajectory.clip interpolates a pose at the new start."""
    a = (t - t0) / (t1 - t0)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    out = np.eye(4)
    out[:3, :3] = _matrix(_slerp(_quat(p0[:3, :3]), _quat(p1[:3, :3]), a))
    out[:3, 3] = p0[:3, 3] + a * (p1[:3, 3] - p0[:3, 3])
    return out.tolist()


def cut(traj: dict, offset_us: int) -> int:
    """Rig.clip_start of AlpaSim on one rig trajectory, in place: the rig poses from the first pose + offset_us (a pose
    interpolated at that time), and the camera frames whose exposure opens at or after it. AlpaSim cuts nothing at an
    offset of 0. Returns the start."""
    ts = [int(t) for t in traj["T_rig_world_timestamps_us"]]
    poses = traj["T_rig_worlds"]
    if len(ts) < 2 or len(poses) != len(ts) or ts != sorted(ts):
        raise ValueError(
            "rig_trajectories.json: the rig needs 2 poses or more in time order: give the scene of a NuRec run of one "
            "drive (pai launch nurec)"
        )
    start = ts[0] + offset_us
    if offset_us == 0:
        return start
    if start >= ts[-1]:
        raise ValueError(
            f"START_OFFSET_US={offset_us} is at or after the last rig pose ({ts[-1] - ts[0]} us): give a smaller "
            "--start-offset-us"
        )
    i = bisect.bisect_left(ts, start)
    if ts[i] == start:
        traj["T_rig_world_timestamps_us"], traj["T_rig_worlds"] = ts[i:], poses[i:]
    else:
        first = pose_at(ts[i - 1], poses[i - 1], ts[i], poses[i], start)
        traj["T_rig_world_timestamps_us"], traj["T_rig_worlds"] = [start, *ts[i:]], [first, *poses[i:]]
    frames = traj.get("cameras_frame_timestamps_us") or {}
    poses_of = traj.get("cameras_frame_T_rig_worlds")
    # the index of each camera's first frame in the sequence's frame numbering (NuRec): it moves with the cut
    linear = traj.get("cameras_linear_start_frame_indices")
    for uid, fr in frames.items():
        keep = [k for k, f in enumerate(fr) if int(f[0]) >= start]
        frames[uid] = [fr[k] for k in keep]
        if isinstance(poses_of, dict) and isinstance(poses_of.get(uid), list) and len(poses_of[uid]) == len(fr):
            poses_of[uid] = [poses_of[uid][k] for k in keep]
        if keep and isinstance(linear, dict) and isinstance(linear.get(uid), int):
            linear[uid] += keep[0]
    return start


def choose_camera(rig: dict, name: str) -> str:
    """The unique ID of the camera <name> in the one rig trajectory, named CAMERA in this copy. A different camera
    that has that name leaves the rig (AlpaSim needs each frame list's camera in camera_calibrations)."""
    cals, traj = rig["camera_calibrations"], rig["rig_trajectories"][0]
    frames = traj.get("cameras_frame_timestamps_us") or {}
    uids = [u for u in frames if (cals.get(u) or {}).get("logical_sensor_name") == name]
    if len(uids) != 1:
        have = sorted({c.get("logical_sensor_name") for c in cals.values() if isinstance(c, dict)} - {None})
        raise ValueError(
            f"the scene's rig has {len(uids)} camera(s) {name} with frames (its cameras: {have}): give --front-camera "
            "of one of them"
        )
    uid = uids[0]
    if name != CAMERA:
        for u in [u for u, c in cals.items() if c.get("logical_sensor_name") == CAMERA]:
            del cals[u]
            for key in (
                "cameras_frame_timestamps_us",
                "cameras_frame_T_rig_worlds",
                "cameras_linear_start_frame_indices",
            ):
                if isinstance(traj.get(key), dict):
                    traj[key].pop(u, None)
        cals[uid]["logical_sensor_name"] = CAMERA
    return uid


# --- The map -----------------------------------------------------------------------------------------------------
def ground_below(traj: dict) -> float:
    """The rig box's underside in the rig frame (usdz_add_flat_ground.py ground_height's rule; 0 without the box): the
    road surface lies this far from the rig's z."""
    box = traj.get("rig_bbox")
    try:
        return float(box["centroid"][2]) - float(box["dim"][2]) / 2 if isinstance(box, dict) else 0.0
    except (KeyError, IndexError, TypeError, ValueError):
        return 0.0


def map_lines(xodr: str, z_offset: float = 0.0) -> tuple[list[list], list[tuple[list, str, str]], int]:
    """OpenDRIVE (map_check.read_map: trajdata's reading at AlpaSim's pin, in the scene's frame) -> the road
    boundaries [points], the lane lines [(points, colour, style)] and the number of junction roads left out. On each
    road and side, the outer border of the outermost lane is a road boundary, and the borders between its lanes are
    white dashed lines. The reference line is a yellow solid line between the two directions, and a road boundary when
    one side has no lane. Each colour and style is a pair of the RDS-HQ lane line vocabulary (rds_hq_write
    LANE_LINE_TYPES), which the WSM renderer of route b draws by its palette. A road inside a junction (junction other
    than -1) gives no line: its edges would cross the intersection, where ClipGT maps have no road boundary. z is that
    of the nearest point of the lane's centre line (the rig's z, which AlpaSim's lane match needs) plus z_offset, so
    that the lines lie on the road."""
    mc = _sibling("map_check")
    lanes, fails, _warns, _roads = mc.read_map(xodr)
    bad = [f"{rule}: {text}" for rule, text in fails if rule in ("XODR", "GEO_REFERENCE")]
    if bad:
        raise ValueError("the map: " + "; ".join(bad) + ": give a --scene-map that passes pai map check, or none")
    junction = {r.get("id"): (r.get("junction") or "-1") for r in mc.parse_xml(xodr, "the map").findall("road")}

    def with_z(edge, lane) -> list:
        c = np.asarray(lane.pts, float)
        out = []
        for x, y in edge:
            k = int(np.argmin((c[:, 0] - x) ** 2 + (c[:, 1] - y) ** 2))
            out.append((float(x), float(y), float(c[k, 2]) + z_offset))
        return out

    roads: dict[str, dict[int, object]] = {}
    for ln in lanes:
        roads.setdefault(ln.road, {})[ln.lid] = ln
    bounds, lines, skipped = [], [], 0
    for road, by_id in roads.items():
        if junction.get(road, "-1") != "-1":
            skipped += 1
            continue
        sides = {sign: sorted((k for k in by_id if k * sign > 0), key=abs) for sign in (1, -1)}
        for ids in sides.values():
            if not ids:
                continue
            bounds.append(with_z(by_id[ids[-1]].edges[1], by_id[ids[-1]]))
            lines += [(with_z(by_id[k].edges[0], by_id[k]), "WHITE", "LONG_DASHED_SINGLE") for k in ids[1:]]
        if sides[1] and sides[-1]:
            lines.append((with_z(by_id[sides[-1][0]].edges[0], by_id[sides[-1][0]]), "YELLOW", "SOLID_SINGLE"))
        else:
            ids = sides[1] or sides[-1]
            bounds.append(with_z(by_id[ids[0]].edges[0], by_id[ids[0]]))
    return [b for b in bounds if len(b) > 1], [x for x in lines if len(x[0]) > 1], skipped


# --- The parquets (pyarrow) ------------------------------------------------------------------------------------
def _parquet(columns: dict) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    buf = io.BytesIO()
    pq.write_table(pa.table(columns), buf)
    return buf.getvalue()


def calibration(rig_json: str) -> bytes:
    """The ClipGT calibration: one row, a struct with rig_json, as FlashDreams reads it."""
    import pyarrow as pa

    return _parquet(
        {"calibration_estimate": pa.array([{"rig_json": rig_json}], pa.struct([("rig_json", pa.string())]))}
    )


def parquets(rig_json: str, times: list[int], poses: list, bounds: list | None, lines: list | None) -> dict[str, bytes]:
    """The ClipGT members: the calibration (a struct with rig_json, as FlashDreams reads it), the ego poses, and the
    road boundaries and lane lines (None: not written)."""
    import pyarrow as pa

    xyz = pa.struct([("x", pa.float64()), ("y", pa.float64()), ("z", pa.float64())])
    quat = pa.struct([("x", pa.float64()), ("y", pa.float64()), ("z", pa.float64()), ("w", pa.float64())])
    ego = []
    for p in poses:
        m = np.asarray(p, float)
        q = _quat(m[:3, :3])
        ego.append(
            {"location": dict(zip("xyz", map(float, m[:3, 3]))), "orientation": dict(zip("xyzw", map(float, q)))}
        )
    out = {
        "clipgt/calibration_estimate.parquet": calibration(rig_json),
        "clipgt/egomotion_estimate.parquet": _parquet(
            {
                "key": pa.array(
                    [{"timestamp_micros": int(t)} for t in times], pa.struct([("timestamp_micros", pa.int64())])
                ),
                "egomotion_estimate": pa.array(ego, pa.struct([("location", xyz), ("orientation", quat)])),
            }
        ),
    }
    pts = lambda line: [dict(zip("xyz", p)) for p in line]  # noqa: E731
    if bounds is not None:
        out["clipgt/road_boundary.parquet"] = _parquet(
            {
                "road_boundary": pa.array(
                    [{"location": pts(b)} for b in bounds], pa.struct([("location", pa.list_(xyz))])
                )
            }
        )
    if lines is not None:
        kind = pa.struct(
            [("line_rail", pa.list_(xyz)), ("colors", pa.list_(pa.string())), ("styles", pa.list_(pa.string()))]
        )
        out["clipgt/lane_line.parquet"] = _parquet(
            {"lane_line": pa.array([{"line_rail": pts(p), "colors": [c], "styles": [s]} for p, c, s in lines], kind)}
        )
    return out


# --- The first frame ---------------------------------------------------------------------------------------------
def nearest(times: list[int], t: int, period: float | None = None) -> int:
    """The index of the time nearest t, within half the camera's frame period (recorded_frames.nearest_frame's rule;
    the period of the rig's frames of the camera, else that of the source's frames)."""
    order = sorted(range(len(times)), key=lambda k: times[k])
    ts = [times[k] for k in order]
    if period is None:
        if len(ts) < 2:
            raise ValueError(
                "the frame source needs two frames of the camera for its frame period: give NUREC_RUN=<run-id> so "
                "that the frame comes from its NCore sequence"
            )
        period = statistics.median(b - a for a, b in zip(ts, ts[1:]))
    if not ts:
        raise ValueError("the frame source has no frame of the camera: give NUREC_RUN=<run-id> (its NCore sequence)")
    i = bisect.bisect_left(ts, t)
    j = min((k for k in (i - 1, i) if 0 <= k < len(ts)), key=lambda k: abs(ts[k] - t))
    if 2 * abs(ts[j] - t) > period:
        raise ValueError(
            f"no frame of the source within half a frame period of {t} us (nearest {ts[j]} us): give "
            "NUREC_RUN=<run-id> so that the frame comes from its NCore sequence, or a START_OFFSET_US at a recorded frame"
        )
    return order[j]


def fit_frame(rgb, w: int, h: int):
    """The first frame at the camera's own size: as it is, or resized (Lanczos) when only the scale differs, as
    recorded_frames.py swap does for RENDERER=recorded (the intrinsics refer to the calibration's size)."""
    from PIL import Image

    rgb = np.asarray(rgb)
    rh, rw = rgb.shape[:2]
    if (rh, rw) == (h, w):
        return rgb
    if abs(round(rh * w / rw) - h) > 1:
        raise ValueError(f"the first frame is {rw}x{rh}, the camera {w}x{h} (another aspect ratio): {OTHER_CAMERA}")
    img = Image.fromarray(np.asarray(rgb, np.uint8)).convert("RGB")
    return np.asarray(img.resize((w, h), Image.Resampling.LANCZOS))


class UsdzFrames:
    """frames/<camera>/<us>.jpeg of the scene as a frame source (timestamps / image, as recorded_frames.NcoreClip)."""

    def __init__(self, z: zipfile.ZipFile):
        self.z, self.files = z, {}
        for n in z.namelist():
            parts = n.split("/")
            if len(parts) == 3 and parts[0] == "frames" and parts[2].endswith(".jpeg") and parts[2][:-5].isdigit():
                self.files.setdefault(parts[1].replace(":", "_"), []).append((int(parts[2][:-5]), n))
        self.camera_ids = sorted(self.files)

    def timestamps(self, camera: str) -> list[int]:
        return [t for t, _ in self.files[camera]]

    def image(self, camera: str, i: int):
        from PIL import Image

        with Image.open(io.BytesIO(self.z.read(self.files[camera][i][1]))) as im:
            return np.asarray(im.convert("RGB"))


def jpeg(rgb) -> bytes:
    """The recorded frame as JPEG at its own size: guard_proxy.py puts it into the model's camera (model_to_scene)."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, np.uint8)).convert("RGB").save(buf, "JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def proxy_files(runtime_json: str, model_json: str, maps: tuple) -> dict[str, bytes]:
    """The files of --proxy-dir (PROXY_FILES): camera.json, the model's ClipGT calibration and the pixel maps."""
    cal = calibration(model_json)
    buf = io.BytesIO()
    np.savez(buf, model_to_scene=maps[0], scene_to_model=maps[1])
    props = [json.loads(j)["rig"]["sensors"][0]["properties"] for j in (runtime_json, model_json)]
    doc = {
        "v": 1,
        "camera": CAMERA,
        "runtime": spec_values(props[0]),
        "model": spec_values(props[1]),
        "sha256": {"calibration_estimate.parquet": _sha(cal), "maps.npz": _sha(buf.getvalue())},
    }
    return {
        "camera.json": json.dumps(doc, indent=1).encode(),
        "calibration_estimate.parquet": cal,
        "maps.npz": buf.getvalue(),
    }


# --- The conversion ----------------------------------------------------------------------------------------------
def _rewrite(path: Path, members: dict[str, bytes], drop) -> None:
    """scene_edit_usdz.rewrite_usdz with members left out (drop(name) is true): stored, 64-byte aligned, then
    os.replace."""
    import os

    se = _sibling("scene_edit_usdz")
    new, tmp = dict(members), str(path) + ".tmp"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zout:
        for info in zin.infolist():
            if info.filename in new:
                se.write_aligned(zout, info.filename, info.date_time, new.pop(info.filename))
            elif not drop(info.filename):
                se.copy_aligned(zout, zin, info)
        for name, data in new.items():
            se.write_aligned(zout, name, (1980, 1, 1, 0, 0, 0), data)
    os.replace(tmp, path)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stated_scale(z: zipfile.ZipFile) -> dict | None:
    """A scale that the scene states (data_info.json generic_meta_data.<source>.scale, as a converter of your own can write it)."""
    try:
        meta = json.loads(z.read("data_info.json")).get("generic_meta_data")
    except (KeyError, ValueError, AttributeError):
        return None
    for k, v in (meta or {}).items() if isinstance(meta, dict) else ():
        if isinstance(v, dict) and isinstance(v.get("scale"), (int, float)) and not isinstance(v["scale"], bool):
            units = v.get("units") if isinstance(v.get("units"), str) else None
            return {"scale": float(v["scale"]), "units": units, "from": f"data_info.json generic_meta_data.{k}.scale"}
    return None


def convert(
    usdz: Path,
    camera: str,
    offset_us: int,
    frames=None,
    inputs: dict | None = None,
    proxy_dir: Path | None = None,
    frame: tuple[int, int] | None = None,
    control_step_us: int | None = None,
) -> tuple[dict, list[str]]:
    """Convert this run's copy of the scene in place; return the record and the warnings. frames: a frame source
    (timestamps / image of a camera), else frames/<camera>/ of the scene. proxy_dir gets PROXY_FILES (D33). frame: the
    video model's frame (width, height; default OmniDreams'), control_step_us: its control step (default OmniDreams')."""
    with model_frame(frame):
        return _convert(usdz, camera, offset_us, frames, inputs, proxy_dir, control_step_us or CONTROL_STEP_US)


def _convert(
    usdz: Path,
    camera: str,
    offset_us: int,
    frames,
    inputs: dict | None,
    proxy_dir: Path | None,
    control_step_us: int,
) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    before = _sha(usdz.read_bytes())
    with zipfile.ZipFile(usdz) as z:
        names = set(z.namelist())
        rig = json.loads(z.read("rig_trajectories.json"))
        if len(rig.get("rig_trajectories") or []) != 1:
            raise ValueError(
                "rig_trajectories.json: AlpaSim reads scenes with exactly one rig trajectory: give the scene of a "
                "NuRec run of one drive (pai launch nurec)"
            )
        uid = choose_camera(rig, camera)
        cal = rig["camera_calibrations"][uid]
        model = scene_model(cal)
        traj = rig["rig_trajectories"][0]
        below, junctions = ground_below(traj), 0  # the map's lines from the rig's z down to the road
        ends = [int(f[1]) for f in traj["cameras_frame_timestamps_us"][uid]]
        period = statistics.median(b - a for a, b in zip(ends, ends[1:])) if len(ends) > 1 else None
        start = cut(traj, offset_us)
        if start < control_step_us:
            raise ValueError(
                f"the rollout starts {start} us after time 0, less than one control step of the video model "
                f"({control_step_us} us): give START_OFFSET_US of {control_step_us - start + offset_us} or more"
            )
        kept = traj["cameras_frame_timestamps_us"][uid]
        if not kept:
            raise ValueError(
                f"no frame of {camera} opens at or after the rollout start ({start} us): give a smaller --start-offset-us"
            )
        f_start, f_end = int(kept[0][0]), int(kept[0][1])
        source = frames if frames is not None else UsdzFrames(z)
        cam_ids = list(getattr(source, "camera_ids", []))
        if camera not in cam_ids:
            raise ValueError(
                f"the frame source has no camera {camera} (it has {', '.join(cam_ids[:8]) or 'none'}): give "
                "NUREC_RUN=<run-id> (its NCore sequence), or --front-camera of one of them"
            )
        times = [int(t) for t in source.timestamps(camera)]
        i = nearest(times, f_end, period)
        rgb = source.image(camera, i)
        source_size = [int(np.asarray(rgb).shape[1]), int(np.asarray(rgb).shape[0])]
        rgb = fit_frame(rgb, model["resolution_w"], model["resolution_h"])
        fitted = fit_ftheta(model)
        runtime = at_scene_size(fitted["model"], fitted["letterbox"], model["resolution_w"], model["resolution_h"])
        first = jpeg(rgb)
        rig_json = sensor_json(runtime, cal["T_sensor_rig"])
        maps = camera_maps(model, fitted)
        files = proxy_files(rig_json, sensor_json(fitted["model"], cal["T_sensor_rig"]), maps)
        clipgt_map = any(n in names for n in MAP_MEMBERS)
        if clipgt_map:
            map_source = "clipgt"
            bounds = lines = None
            if not ({"clipgt/lane_line.parquet", "clipgt/road_boundary.parquet"} & names):
                lines = []  # the map renderer finds a ClipGT folder by these files
                warnings.append("the scene's clipgt/ map has no road_boundary or lane_line: the model draws no map")
        elif "map.xodr" in names:
            map_source = "map.xodr"
            bounds, lines, junctions = map_lines(z.read("map.xodr").decode("utf-8"), below)
            if not bounds and not lines:
                warnings.append("map.xodr gives no road boundary or lane line: the model draws no map")
        else:
            map_source, bounds, lines = "none", [], []
            warnings.append(
                "no map (SCENE_MAP or map.xodr in the scene): the model gets no road or lane conditioning, and the "
                "route follows the recorded path"
            )
        scale = stated_scale(z)
    members = parquets(rig_json, traj["T_rig_world_timestamps_us"], traj["T_rig_worlds"], bounds, lines)
    members["rig_trajectories.json"] = json.dumps(rig).encode()
    frame_name = f"frames/{CAMERA}/{f_end}.jpeg"
    members[frame_name] = first
    old = {camera, CAMERA, camera.replace("_", ":"), SENSOR}
    _rewrite(usdz, members, lambda n: n.startswith("frames/") and n.count("/") == 2 and n.split("/")[1] in old)
    fit = fitted["fit"]
    if model.get("external_distortion"):
        warnings.append(f"{camera} has an external distortion model, which the FTheta model leaves out")
    if fit and fit["max_px"] > FIT_LIMIT_PX:
        warnings.append(
            f"the FTheta fit of {camera} ({model['model']}): the FTheta camera that AlpaSim gives the driver differs "
            f"from its frames (the scene's own {model['model']}) by up to {fit['max_px']:.2f} px of the camera, above "
            f"{FIT_LIMIT_PX:g} px: a driver that rectifies with it (VaVAM) is off by that much"
        )
    # the server's pixel rays come from the backward polynomial that it derives from the forward one
    if fit and fit["inverse_max_model_px"] > FIT_LIMIT_PX * fitted["letterbox"]["scale"]:
        warnings.append(
            f"the FTheta fit of {camera}: the forward polynomial of the model's camera and the degree-5 inverse that "
            f"the server derives from it differ by up to {fit['inverse_max_model_px']:.2f} px of the model's frame "
            f"(our check), above {FIT_LIMIT_PX:g} px of the camera: the model's pixel rays are off by that much"
        )
    if model["shutter"] not in ("GLOBAL", "UNKNOWN"):
        warnings.append(f"{camera} has a {model['shutter']} shutter: the video model's camera is global shutter")
    if maps[2]:
        warnings.append(
            f"{maps[2]} pixel(s) of {camera} have no ray in its own model or no pixel in the model's frame: they come "
            "back black"
        )
    for name, data in files.items() if proxy_dir is not None else ():
        (proxy_dir / name).write_bytes(data)
    record = {
        "v": 1,
        "converter": {"name": "scripts/omnidreams_renderer/scene.py", "version": VERSION},
        "inputs": dict(inputs or {}),
        "scene_copy": {"sha256_before": before, "sha256_after": _sha(usdz.read_bytes())},
        "scale": scale,
        "camera": {
            "scene_camera": camera,
            "as": CAMERA,
            "scene_model": model,
            # what the model sees, and what AlpaSim's runtime gives the driver
            "model": fitted["model"],
            "runtime": runtime,
            # the proxy re-projects the model's frames to the scene camera's own model and size (D33)
            "frames": "scene_model",
            "fitted": fitted["fitted"],
            "fit": fit,
            "letterbox": fitted["letterbox"],
            "corner_angle_deg": fitted["corner_angle_deg"],
            "unmapped_px": maps[2],
        },
        "proxy": {name: _sha(data) for name, data in files.items()},
        "model_frame": [FRAME_W, FRAME_H],
        "start": {
            "offset_us": offset_us,
            "control_step_us": control_step_us,
            "rig_start_us": start,
            "rule": "AlpaSim Rig.clip_start: the rig from the start, the frames that open at or after it",
        },
        "first_frame": {
            "member": frame_name,
            "frame_start_us": f_start,
            "frame_end_us": f_end,
            "source_size": source_size,  # resized to the camera's size when only the scale differs
            "source": "ncore" if frames is not None else "usdz",
            "source_time_us": times[i],
            "sha256": _sha(first),
        },
        "map": {
            "source": map_source,
            "road_boundaries": None if bounds is None else len(bounds),
            "lane_lines": None if lines is None else len(lines),
            # map.xodr: the junction roads left out, and the shift of its lines from the rig's z to the road
            "junction_roads": junctions,
            "z_offset_m": below if map_source == "map.xodr" else 0.0,
        },
    }
    return record, warnings


def params(record: dict) -> list[tuple[str, str]]:
    """The run.json params of the record (run_record param <key> <value>)."""
    cam, lb, fit = record["camera"], record["camera"]["letterbox"], record["camera"]["fit"]
    out = [
        ("renderer_scene_converter", record["converter"]["version"]),
        ("renderer_scene_camera", cam["scene_camera"]),
        ("renderer_scene_camera_model", cam["scene_model"]["model"]),
        ("renderer_scene_camera_fitted", "1" if cam["fitted"] else "0"),
        (
            "renderer_scene_letterbox",
            f"scale={lb['scale']:.6f} x={lb['offset_x']:.3f} y={lb['offset_y']:.3f} {lb['width']}x{lb['height']}",
        ),
        ("renderer_scene_model_frame", "x".join(str(v) for v in record["model_frame"])),
        ("renderer_scene_first_frame_us", str(record["first_frame"]["frame_end_us"])),
        ("renderer_scene_map", record["map"]["source"]),
    ]
    if fit:
        out += [("renderer_scene_camera_fit_max_px", f"{fit['max_px']:.3f}"),
                ("renderer_scene_camera_fit_limit_px", f"{fit['limit_px']:g}")]  # fmt: skip
    if record["scale"]:
        out.append(("renderer_scene_scale", f"{record['scale']['scale']:g}"))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("usdz", type=Path)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--start-offset-us", required=True, type=int)
    ap.add_argument("--record", required=True, type=Path)
    ap.add_argument("--proxy-dir", required=True, type=Path)
    ap.add_argument("--model-frame", default="x".join(str(v) for v in DEFAULT_FRAME))
    ap.add_argument("--control-step-us", type=int, default=CONTROL_STEP_US)
    ap.add_argument("--ncore-clip", type=Path)
    ap.add_argument("--ncore-tools", type=Path)
    ap.add_argument("--input", action="append", default=[])
    a = ap.parse_args(argv)
    if (a.ncore_clip is None) != (a.ncore_tools is None) or a.start_offset_us < 0 or a.control_step_us <= 0:
        ap.print_usage(sys.stderr)
        return 2
    try:
        frame = parse_frame(a.model_frame)
    except ValueError as e:
        print(f"scene: {e}", file=sys.stderr)
        return 2
    inputs = {}
    for x in a.input:
        k, _, v = x.partition("=")
        inputs[k] = {"sha256": v}
    try:
        frames = None
        if a.ncore_clip is not None:
            rf = _load_tool(a.ncore_tools / "recorded_frames.py")
            frames = rf.NcoreClip(a.ncore_clip, a.ncore_tools / "transfer_ncore")
        a.proxy_dir.mkdir(parents=True, exist_ok=True)
        record, warnings = convert(
            a.usdz, a.camera, a.start_offset_us, frames, inputs, a.proxy_dir, frame, a.control_step_us
        )
    except Exception as e:  # noqa: BLE001 (the scene and the frame source are inputs: any fault stops the run)
        print(f"scene: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    a.record.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    for k, v in params(record):
        print(f"param {k} {v}")
    for w in warnings:
        print(f"warning {w}")
    cam = record["camera"]
    how = f"fitted (max {cam['fit']['max_px']:.2f} px)" if cam["fitted"] else "scaled"
    print(
        f"note {cam['scene_camera']} ({cam['scene_model']['model']} {cam['scene_model']['resolution_w']}x"
        f"{cam['scene_model']['resolution_h']}) as the model's FTheta camera "
        f"{record['model_frame'][0]}x{record['model_frame'][1]}, {how}; AlpaSim, the "
        f"driver and the videos get its own model and size; first frame at {record['first_frame']['frame_end_us']} "
        f"us; map {record['map']['source']}"
    )
    return 0


def _load_tool(path: Path):
    spec = importlib.util.spec_from_file_location("pai_scene_recorded_frames", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    sys.exit(main())

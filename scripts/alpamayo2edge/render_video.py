"""render_video.py — one video per event of the Alpamayo 2 Edge open-loop bench (docs/design/alpamayo2-edge.md D9).

bench2edge.py calls it outside the timed spans. Only numpy, Pillow and PyAV (all in upstream's lock). An event's video
derives from PhysicalAI-AV (NVIDIA Confidential): artifacts bucket and desktop only. A sample's video is private
operator data: artifacts bucket only. Nothing here prints the reasoning text.
"""

from __future__ import annotations

import bisect
import importlib.util
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np


def _load_overlay():
    # By path, not sys.path: this runs in the bench's process, next to upstream's code. Needs annotation/ next to
    # alpamayo2edge/.
    path = Path(__file__).resolve().parent.parent / "annotation" / "overlay.py"
    spec = importlib.util.spec_from_file_location("pai_annotation_overlay", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


overlay = _load_overlay()

FPS = 10
STEP_US = 100_000  # one frame per waypoint step
HISTORY_STEPS = 20  # from t0 - 2 s: the front cameras' history (load_physical_aiavdataset)
WIDTH, HEIGHT = 900, 1000
TOP, BEV_W = 500, 600  # the bird's-eye view and the text panel
CAM_H = 380  # the camera panel, above the caption strip
CAPTION_Y = TOP + CAM_H
BEV_EGO_Y = 360  # more room ahead than behind
DECODE_CHUNK = 16  # camera frames decoded at a time (a 1080p frame is 6 MB)
# As scripts/annotation/render_overlays.py, plus faststart so that a browser plays the file while it loads. PyAV's
# wheel carries libx264: no ffmpeg executable.
CODEC, PIX_FMT, CODEC_OPTIONS, CONTAINER_OPTIONS = (
    "libx264",
    "yuv420p",
    {"crf": "23", "preset": "fast"},
    {"movflags": "+faststart"},
)
EGO_BOX_M = (-1.0, 3.8, 0.95)  # rear and front from the rear axle (the ego origin), half the width
COLORS = {
    "candidate": (150, 215, 150),
    "best": (0, 120, 0),
    "logged": (30, 90, 220),
    "history": (150, 150, 150),
    "ego": (60, 179, 60),
    "heading": (255, 140, 0),
    "frame": (0, 0, 0),
    "head": (230, 230, 230),
    "best_row": (215, 240, 215),
    "label": (30, 30, 30),
    "caption": (245, 245, 245),
}
CAMERA_COLORS = {"candidate": (170, 255, 170), "best": (0, 255, 0), "logged": (80, 160, 255)}
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
# The model's text for routine driving (adaptive reasoning). The same rule as scripts/bench2edge.py is_nominal.
NOMINAL = "<NOMINAL>"
NOMINAL_CAPTION = "Nominal driving: the model gave no reasoning text (<NOMINAL>)"


def video_name(clip_id: str, t0_us: int) -> str:
    return f"{clip_id}_{t0_us}.mp4"


def frame_times(t0_us: int, lo: int, hi: int, future_steps: int) -> np.ndarray:
    """t0 - 2 s to t0 + future_steps * 0.1 s, cut to [lo, hi] (the clip's camera and egomotion)."""
    ts = t0_us + STEP_US * np.arange(-HISTORY_STEPS, future_steps + 1, dtype=np.int64)
    return ts[(ts >= lo) & (ts <= hi)]


def poses(egomotion, ts) -> tuple[np.ndarray, np.ndarray]:
    """The ego's world positions [N, 3] and rotations [N, 3, 3] at ts (the SDK's egomotion interpolator)."""
    p = egomotion(np.asarray(ts, dtype=np.int64)).pose
    return np.asarray(p.translation, dtype=np.float64), np.asarray(p.rotation.as_matrix(), dtype=np.float64)


def to_world(points, xyz, rot) -> np.ndarray:
    """Ego-frame points at the pose (xyz, rot) -> the world."""
    return np.asarray(points, dtype=np.float64) @ rot.T + xyz


def to_ego(world, xyz, rot) -> np.ndarray:
    """World points -> the ego frame at the pose: Rᵀ (p - t)."""
    return (np.asarray(world, dtype=np.float64) - xyz) @ rot


def bev_scale(paths, history) -> float:
    """Pixels per metre that fit the paths and the ego history into the bird's-eye view."""
    pts = np.concatenate([np.asarray(paths).reshape(-1, 3), np.asarray(history).reshape(-1, 3), np.zeros((1, 3))])
    ahead, behind = max(float(pts[:, 0].max()), 10.0), max(float(-pts[:, 0].min()), 5.0)
    side = max(float(np.abs(pts[:, 1]).max()), 5.0)
    s = min((BEV_EGO_Y - 30) / ahead, (TOP - BEV_EGO_Y - 30) / behind, (BEV_W / 2 - 30) / side)
    return float(np.clip(s, 1.0, 20.0))


def bev_px(points, scale: float) -> list[tuple[float, float]]:
    """Ego-frame points at t0 (x ahead, y left) -> bird's-eye pixels, heading up."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return [(BEV_W / 2 - y * scale, BEV_EGO_Y - x * scale) for x, y in p[:, :2]]


def ego_outline(xyz, rot) -> tuple[np.ndarray, np.ndarray]:
    """The ego's box corners [4, 3] and heading line [2, 3] at the pose (xyz, rot)."""
    rear, front, half = EGO_BOX_M
    box = np.array([[front, half, 0.0], [front, -half, 0.0], [rear, -half, 0.0], [rear, half, 0.0]])
    heading = np.array([[front, 0.0, 0.0], [front + 3.0, 0.0, 0.0]])
    return to_world(box, xyz, rot), to_world(heading, xyz, rot)


def pose_at(ts, xyz, rot, t_us: int) -> tuple[np.ndarray, np.ndarray]:
    """The ego pose at t_us (ts in µs, ascending): the position interpolated, the rotation of the nearer pose, held at
    either end."""
    ts = np.asarray(ts, dtype=np.int64)
    k = int(np.searchsorted(ts, t_us, side="right"))
    if k <= 0:
        return np.asarray(xyz[0], float), np.asarray(rot[0], float)
    if k >= len(ts):
        return np.asarray(xyz[-1], float), np.asarray(rot[-1], float)
    a = float((t_us - ts[k - 1]) / (ts[k] - ts[k - 1]))
    p = np.asarray(xyz[k - 1], float) + a * (np.asarray(xyz[k], float) - np.asarray(xyz[k - 1], float))
    return p, np.asarray(rot[k] if a >= 0.5 else rot[k - 1], float)


def to_camera(points_ego, T_ego_cam) -> np.ndarray:
    """Ego-frame points -> the camera frame (z ahead, x right, y down). T_ego_cam maps camera to ego."""
    T = np.asarray(T_ego_cam, dtype=np.float64)
    return (np.asarray(points_ego, dtype=np.float64) - T[:3, 3]) @ T[:3, :3]


def camera_lines(points_ego, T_ego_cam, model, size) -> list[list[tuple[float, float]]]:
    """The visible runs of ego-frame points in pixels of an image of `size` (w, h), with the SDK's FThetaCameraModel.
    Points beyond the farthest image corner are dropped: the polynomial fits inside the image only and can fold back."""
    cam = to_camera(points_ego, T_ego_cam)
    pp = np.asarray(model.principal_point, dtype=np.float64)
    corner = float(np.hypot(max(pp[0], model.width - pp[0]), max(pp[1], model.height - pp[1])))
    px, valid = overlay.ftheta_project(
        cam, np.asarray(model.th2r.coef), pp, (model.width, model.height), max_angle=float(model.r2th(corner))
    )
    return _runs(px * (size[0] / model.width, size[1] / model.height), valid)


def ftheta_max_angle(fw_poly, principal_point, resolution) -> float:
    """The angle at which fw_poly (lowest order first) reaches the farthest image corner, before it stops rising."""
    pp, (w, h) = np.asarray(principal_point, dtype=np.float64), resolution
    corner = float(np.hypot(max(pp[0], w - pp[0]), max(pp[1], h - pp[1])))
    th = np.linspace(0.0, np.pi, 3601)
    r = np.polyval(np.asarray(fw_poly, dtype=np.float64)[::-1], th)
    fold = np.flatnonzero(np.diff(r) <= 0)
    end = int(fold[0]) + 1 if fold.size else len(th)
    hit = np.flatnonzero(r[:end] >= corner)
    return float(th[hit[0]] if hit.size else th[end - 1])


def pinhole_project(points_cam, fx, fy, cx, cy, distortion, resolution) -> tuple[np.ndarray, np.ndarray]:
    """cv2.projectPoints without rotation or translation: camera-frame points -> (pixels, valid). distortion is in
    OpenCV order, k1 k2 p1 p2 [k3 [k4 k5 k6]]. Valid ends where the radial distortion stops rising: beyond, it folds."""
    p = np.asarray(points_cam, dtype=np.float64).reshape(-1, 3)
    k1, k2, p1, p2, k3, k4, k5, k6 = (list(distortion) + [0.0] * 8)[:8]
    ahead = p[:, 2] > overlay.MIN_DEPTH_M
    z = np.where(ahead, p[:, 2], 1.0)
    x, y = p[:, 0] / z, p[:, 1] / z
    r2 = x * x + y * y

    def radial(rr):
        return (1 + k1 * rr + k2 * rr**2 + k3 * rr**3) / (1 + k4 * rr + k5 * rr**2 + k6 * rr**3)

    rs = np.linspace(0.0, 4.0, 4001)  # up to about 76° off the axis
    fold = np.flatnonzero(np.diff(rs * radial(rs * rs)) <= 0)
    r_max = rs[fold[0]] if fold.size else rs[-1]
    f = radial(r2)
    xd = x * f + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * f + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    u, v = fx * xd + cx, fy * yd + cy
    w, h = resolution
    valid = ahead & (r2 <= r_max**2) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return np.stack([u, v], axis=-1), valid


def calibration_lines(points_ego, cal: dict, size) -> list[list[tuple[float, float]]]:
    """camera_lines for a sample set's calibration: ftheta or opencv_pinhole (D10)."""
    cam, res = to_camera(points_ego, cal["T_ego_cam"]), cal["resolution"]
    if cal["model"] == "ftheta":
        px, valid = overlay.ftheta_project(
            cam,
            cal["fw_poly"],
            cal["principal_point"],
            res,
            max_angle=ftheta_max_angle(cal["fw_poly"], cal["principal_point"], res),
        )
    else:
        px, valid = pinhole_project(cam, cal["fx"], cal["fy"], cal["cx"], cal["cy"], cal["distortion"], res)
    return _runs(px * (size[0] / res[0], size[1] / res[1]), valid)


def _runs(px, valid) -> list[list[tuple[float, float]]]:
    """The runs of consecutive valid pixels (polylines of two points or more)."""
    lines, run = [], []
    for p, ok in zip(px, valid):
        if ok:
            run.append((float(p[0]), float(p[1])))
        elif run:
            lines.append(run)
            run = []
    lines.append(run)
    return [x for x in lines if len(x) > 1]


def reasoning(cot, best: int | None, candidates: int) -> tuple[str, str]:
    """(heading, text) of the caption from upstream's cot: the best candidate's text when cot has one per candidate
    and there is a best, else the first text."""
    flat: list[str] = []

    def walk(x):
        if isinstance(x, str):
            flat.append(x)
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)

    walk(cot)
    if len(flat) == candidates and best is None:
        head, text = "Reasoning of candidate 1", flat[0]
    elif len(flat) == candidates:
        head, text = f"Reasoning of candidate {best + 1} (best)", flat[best]
    else:
        head, text = "Reasoning", flat[0] if flat else ""
    return (head, NOMINAL_CAPTION) if is_nominal(text) else (head, text)


def is_nominal(text: str) -> bool:
    """True when a reasoning text is only the model's NOMINAL token."""
    upper = text.upper()
    return NOMINAL in upper and not upper.replace(NOMINAL, "").strip()


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow before 10.1: the small bitmap font
        return ImageFont.load_default()


def _wrap(draw, text: str, font, width: int, lines: int) -> list[str]:
    """Greedy word wrap into at most `lines` lines; a cut text ends with an ellipsis."""
    words = " ".join(_CONTROL.sub(" ", text).split()).split(" ")
    out, line = [], ""
    for w in words:
        if not w:
            continue
        cand = f"{line} {w}".strip()
        if draw.textlength(cand, font=font) <= width:
            line = cand
            continue
        if line:
            out.append(line)
        line = w
        if len(out) == lines:
            break
    if len(out) < lines and line:
        out.append(line)
    if len(out) == lines and " ".join(out) != " ".join(x for x in words if x):
        while out[-1] and draw.textlength(out[-1] + " …", font=font) > width:
            out[-1] = out[-1][:-1]
        out[-1] += " …"
    return out


def _polyline(draw, pts, color, width: int) -> None:
    if len(pts) > 1:
        draw.line(pts, fill=color, width=width, joint="curve")


def draw_bev(paths, logged, history, best: int | None, scale: float, show_paths: bool, ego=None):
    """The bird's-eye view in the ego frame at t0, so that the paths and the whole history stay in view.
    ego: this frame's pose (the origin when None). logged and best are None without a logged future."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (BEV_W, TOP), (255, 255, 255))
    d = ImageDraw.Draw(img)
    _polyline(d, bev_px(history, scale), COLORS["history"], 3)
    if show_paths:
        if logged is not None:
            _polyline(d, bev_px(logged, scale), COLORS["logged"], 3)
        for k, p in enumerate(paths):
            if k != best:
                _polyline(d, bev_px(p, scale), COLORS["candidate"], 1)
        if best is not None:
            _polyline(d, bev_px(paths[best], scale), COLORS["best"], 3)
    box, heading = ego_outline(*(ego if ego is not None else (np.zeros(3), np.eye(3))))
    d.polygon(bev_px(box, scale), fill=COLORS["ego"], outline=(0, 90, 0))
    _polyline(d, bev_px(heading, scale), COLORS["heading"], 3)
    f = _font(12)
    for n, (key, label) in enumerate(
        (
            ("candidate", "candidates"),
            ("best", "best (lowest ADE)"),
            ("logged", "logged path"),
            ("history", "ego history"),
        )
    ):
        y = 10 + 16 * n
        d.line([(10, y + 7), (34, y + 7)], fill=COLORS[key], width=3)
        d.text((40, y), label, fill=(0, 0, 0), font=f)
    bar = 10.0 * scale
    d.line([(10, TOP - 16), (10 + bar, TOP - 16)], fill=(0, 0, 0), width=2)
    d.text((14 + bar, TOP - 24), "10 m", fill=(0, 0, 0), font=f)
    d.rectangle([0, 0, BEV_W - 1, TOP - 1], outline=COLORS["frame"], width=2)
    return img


def draw_static(event: dict, tag, ade, fde, best: int | None, caption: tuple[str, str], notes=(), candidates: int = 0):
    """The score panel and caption that every frame shares. ade, fde and best are None without a logged future."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (WIDTH, HEIGHT), (255, 255, 255))
    d = ImageDraw.Draw(img)
    small, body = _font(11), _font(13)
    x, y = BEV_W + 12, 12
    d.text((x, y), "Alpamayo 2 Edge, open loop", fill=(0, 0, 0), font=body)
    what = f"clip {event['clip_id']}" if "clip_id" in event else f"sample {event['sample_id']}"
    # PyTorch BF16 on the bench's GPU, with CUDA warm-up in the first event: not the latency on the vehicle
    speed = (
        f"inference {event['infer_s']:.2f} s{' (warm-up)' if event.get('warm_up') else ''}"
        if isinstance(event.get("infer_s"), (int, float))
        else "inference -"
    )
    for n, line in enumerate((what, f"t0 {event['t0_us']} us", f"tag {tag or '-'}", speed)):
        d.text((x, y + 22 + 15 * n), line, fill=(60, 60, 60), font=small)
    y += 95
    if ade is None:
        d.text((x, y), f"{candidates} candidates", fill=(0, 0, 0), font=body)
        d.text((x, y + 22), "No logged future: no scores", fill=(60, 60, 60), font=small)
        _notes(d, notes, x, y + 44, small)
        return _caption(img, d, caption, small, body)
    cols = (x, x + 70, x + 160)
    d.rectangle([x - 4, y - 2, WIDTH - 12, y + 18], fill=COLORS["head"])
    for c, h in zip(cols, ("Candidate", "ADE m", "FDE m")):
        d.text((c, y), h, fill=(0, 0, 0), font=body)
    for k in range(len(ade)):
        ry = y + 22 + 20 * k
        if k == best:
            d.rectangle([x - 4, ry - 2, WIDTH - 12, ry + 16], fill=COLORS["best_row"])
        for c, v in zip(cols, (f"{k + 1}{' *' if k == best else ''}", f"{ade[k]:.2f}", f"{fde[k]:.2f}")):
            d.text((c, ry), v, fill=(0, 0, 0), font=body)
    d.text((x, y + 30 + 20 * len(ade)), "At 5 s, x and y. * best: lowest ADE", fill=(60, 60, 60), font=small)
    _notes(d, notes, x, y + 50 + 20 * len(ade), small)
    return _caption(img, d, caption, small, body)


def _notes(d, notes, x: int, y: int, font) -> None:
    for n, line in enumerate(line for note in notes for line in _wrap(d, note, font, WIDTH - x - 12, 3)):
        d.text((x, y + 15 * n), line, fill=(150, 60, 0), font=font)


def _caption(img, d, caption: tuple[str, str], small, body):
    d.rectangle([0, CAPTION_Y, WIDTH - 1, HEIGHT - 1], fill=COLORS["caption"])
    head, text = caption
    d.text((12, CAPTION_Y + 6), head, fill=(0, 0, 0), font=body)
    for n, line in enumerate(_wrap(d, text, small, WIDTH - 24, 6)):
        d.text((12, CAPTION_Y + 26 + 15 * n), line, fill=(30, 30, 30), font=small)
    return img


def draw_frame(static, bev, camera, cam_lines, nav_text: str, frame_us: int, t0_us: int, note: str | None = None):
    """One frame: the static parts, the bird's-eye view and the camera image with the projected paths.
    cam_lines: [(key, polylines in camera pixels)]."""
    from PIL import Image, ImageDraw

    img = static.copy()
    img.paste(bev, (0, 0))
    cam = Image.fromarray(np.asarray(camera, dtype=np.uint8))
    s = min(WIDTH / cam.width, CAM_H / cam.height)
    size = (max(2, round(cam.width * s)), max(2, round(cam.height * s)))
    cam = cam.resize(size)
    d = ImageDraw.Draw(cam)
    for key, lines in cam_lines:
        for line in lines:
            _polyline(d, [(u * s, v * s) for u, v in line], CAMERA_COLORS[key], 4 if key == "best" else 2)
    label, f = f"Command: {' '.join(_CONTROL.sub(' ', nav_text).split())}", _font(14)
    box = d.textbbox((10, 8), label, font=f)
    d.rounded_rectangle([box[0] - 5, box[1] - 4, box[2] + 5, box[3] + 4], radius=4, fill=COLORS["label"])
    d.text((10, 8), label, fill=(255, 255, 255), font=f)
    if note:
        box = d.textbbox((10, size[1] - 26), note, font=f)
        d.rounded_rectangle([box[0] - 5, box[1] - 4, box[2] + 5, box[3] + 4], radius=4, fill=(150, 60, 0))
        d.text((10, size[1] - 26), note, fill=(255, 255, 255), font=f)
    img.paste(cam, ((WIDTH - size[0]) // 2, TOP + (CAM_H - size[1]) // 2))
    d = ImageDraw.Draw(img)
    f = _font(13)
    d.text((BEV_W + 12, TOP - 44), f"Time: {int(frame_us)}", fill=(0, 0, 0), font=f)
    d.text((BEV_W + 12, TOP - 26), f"t0 {(frame_us - t0_us) / 1e6:+.1f} s", fill=(60, 60, 60), font=f)
    return img


def encode(frames, out: Path, fps: int = FPS) -> int:
    """Encode WIDTH × HEIGHT PIL images into an H.264 mp4 with PyAV and return the frame count."""
    import av

    n = 0
    with av.open(str(out), mode="w", options=dict(CONTAINER_OPTIONS)) as c:
        s = c.add_stream(CODEC, rate=fps, options=dict(CODEC_OPTIONS))
        s.width, s.height, s.pix_fmt = WIDTH, HEIGHT, PIX_FMT
        for img in frames:
            for pkt in s.encode(av.VideoFrame.from_ndarray(np.asarray(img), format="rgb24")):
                c.mux(pkt)
            n += 1
        for pkt in s.encode():
            c.mux(pkt)
    return n


def _in_time(deadline) -> None:
    if deadline is not None and time.monotonic() > deadline:
        raise TimeoutError("past the video's time limit")


def render_event(avdi, event: dict, pred, logged, errors, cot, out_dir, tag=None, deadline=None) -> dict:
    """Write <out_dir>/videos/<clip>_<t0>.mp4 for one measured event and return its videos.json entry.

    pred and logged are in the ego frame at t0. A video past deadline (time.monotonic()) leaves no file. It reuses
    upstream's camera reader of the event, so that it needs no second Hub stream, and closes it."""
    t = time.perf_counter()
    clip = event["clip_id"]
    camera = avdi.take_camera(clip) or avdi.get_clip_feature(
        clip, avdi.features.CAMERA.CAMERA_FRONT_WIDE_120FOV, maybe_stream=True
    )
    try:
        entry = _render(avdi, camera, event, pred, logged, errors, cot, out_dir, tag, deadline)
    finally:
        camera.close()
    return {**entry, "render_s": round(time.perf_counter() - t, 3)}


def _render(avdi, camera, event: dict, pred, logged, errors, cot, out_dir, tag, deadline) -> dict:
    clip, t0 = event["clip_id"], int(event["t0_us"])
    pred, logged = np.asarray(pred, dtype=np.float64)[..., :3], np.asarray(logged, dtype=np.float64)[:, :3]
    ade, fde = (np.asarray(x, dtype=np.float64) for x in errors)
    best = int(np.argmin(ade))
    cam_id = avdi.features.CAMERA.CAMERA_FRONT_WIDE_120FOV
    ego = avdi.egomotion(clip)
    model = avdi.get_clip_feature(clip, avdi.features.CALIBRATION.CAMERA_INTRINSICS, maybe_stream=True).camera_models[
        cam_id
    ]
    T = np.asarray(
        avdi.get_clip_feature(clip, avdi.features.CALIBRATION.SENSOR_EXTRINSICS, maybe_stream=True)
        .sensor_poses[cam_id]
        .as_matrix(),
        dtype=np.float64,
    )
    cam_ts = np.asarray(camera.timestamps, dtype=np.int64)
    lo, hi = (int(v) for v in ego.time_range)
    ts = frame_times(t0, max(lo, int(cam_ts[0])), min(hi, int(cam_ts[-1])), pred.shape[1])
    if not len(ts) or ts[0] > t0:
        raise ValueError("the camera or the egomotion does not cover t0")
    (xyz0,), (rot0,) = poses(ego, [t0])
    start = np.zeros((1, 3))
    # Every path starts at the ego at t0, fixed in the world
    paths_w = to_world(np.concatenate([np.broadcast_to(start, (len(pred), 1, 3)), pred], axis=1), xyz0, rot0)
    logged_w = to_world(np.concatenate([start, logged]), xyz0, rot0)
    hist_w, _ = poses(ego, ts)
    paths0, logged0, hist0 = (to_ego(x, xyz0, rot0) for x in (paths_w, logged_w, hist_w))
    scale = bev_scale(paths0, hist0)
    static = draw_static(event, tag, ade, fde, best, reasoning(cot, best, len(pred)))

    def frames():
        trail = []  # ego positions at the capture times, ego frame at t0
        for i in range(0, len(ts), DECODE_CHUNK):
            images, got = camera.decode_images_from_timestamps(ts[i : i + DECODE_CHUNK])
            xyz, rot = poses(ego, np.clip(np.asarray(got, dtype=np.int64), lo, hi))
            for j, (img, frame_us) in enumerate(zip(images, got)):
                _in_time(deadline)
                # The capture time decides, not the requested one: the frame for t0 can be from just before it
                show = bool(frame_us >= t0)
                here = to_ego(xyz[j], xyz0, rot0)
                trail.append(here)
                paths, path = to_ego(paths_w, xyz[j], rot[j]), to_ego(logged_w, xyz[j], rot[j])
                bev = draw_bev(paths0, logged0, np.array(trail), best, scale, show, (here, rot0.T @ rot[j]))
                size = (np.shape(img)[1], np.shape(img)[0])
                lines = (
                    []
                    if not show
                    else [("logged", camera_lines(path, T, model, size))]
                    + [("candidate", camera_lines(p, T, model, size)) for k, p in enumerate(paths) if k != best]
                    + [("best", camera_lines(paths[best], T, model, size))]
                )
                yield draw_frame(static, bev, img, lines, event.get("nav_text", ""), int(frame_us), t0)

    videos = Path(out_dir) / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    name = video_name(clip, t0)
    # Encode outside the uploaded folder, so a stopped run uploads no half-written file
    with tempfile.TemporaryDirectory(prefix="a2e-video-") as tmp:
        part = Path(tmp) / name
        count = encode(frames(), part)
        _in_time(deadline)
        shutil.move(str(part), str(videos / name))
    return {
        "clip_id": clip,
        "t0_us": t0,
        "file": f"videos/{name}",
        "frames": count,
        "from_us": int(ts[0]),
        "to_us": int(ts[-1]),
        "best": best + 1,
    }


def path_headings(points, yaw0: float = 0.0) -> np.ndarray:
    """Yaw rotations [N, 3, 3] along a path [N, 3]: a sample set's logged future has no rotations. A step under 5 cm
    keeps the heading before."""
    yaws, yaw, last = [], yaw0, np.zeros(2)
    for q in np.asarray(points, dtype=np.float64)[:, :2]:
        if np.hypot(*(q - last)) > 0.05:
            yaw, last = float(np.arctan2(*(q - last)[::-1])), q
        yaws.append(yaw)
    c, s = np.cos(yaws), np.sin(yaws)
    out = np.zeros((len(yaws), 3, 3))
    out[:, 0, 0], out[:, 0, 1], out[:, 1, 0], out[:, 1, 1], out[:, 2, 2] = c, -s, s, c, 1.0
    return out


def sample_video_name(sample_id: str) -> str:
    return f"{sample_id}.mp4"


def render_sample(sample: dict, folder, pred, logged, errors, cot, out_dir, tag=None, deadline=None, *, decode) -> dict:
    """Write <out_dir>/videos/<sample-id>.mp4 for one operator sample and return its videos.json entry.

    sample is the checked sample.json (samples.py). The camera panel shows the set's display_frames, else the model's
    input frames, which end at t0. The paths show on the camera only with its calibration, and move with the ego only
    with display frames and a logged future (D10)."""
    t = time.perf_counter()
    return {
        **_render_sample(sample, Path(folder), pred, logged, errors, cot, out_dir, tag, deadline, decode),
        "render_s": round(time.perf_counter() - t, 3),
    }


def _render_sample(sample, folder: Path, pred, logged, errors, cot, out_dir, tag, deadline, decode) -> dict:
    sid, t0 = sample["sample_id"], int(sample["t0_us"])
    pred = np.asarray(pred, dtype=np.float64)[..., :3]
    logged = None if logged is None else np.asarray(logged, dtype=np.float64)[:, :3]
    ade, fde = (None, None) if errors is None else (np.asarray(x, dtype=np.float64) for x in errors)
    best = None if ade is None else int(np.argmin(ade))
    hist = np.asarray(sample["ego_history_xyz"], dtype=np.float64)
    hist_rot = np.asarray(sample["ego_history_rot"], dtype=np.float64)
    steps = pred.shape[1]
    ts = t0 + STEP_US * np.arange(1 - len(hist), steps + 1, dtype=np.int64)
    # Without a logged future, the ego holds at t0.
    if logged is not None:
        ego_xyz = np.concatenate([hist, logged])
        ego_rot = np.concatenate([hist_rot, path_headings(logged)])
    else:
        ego_xyz = np.concatenate([hist, np.repeat(hist[-1:], steps, axis=0)])
        ego_rot = np.concatenate([hist_rot, np.repeat(hist_rot[-1:], steps, axis=0)])
    front = sample.get("display_frames") or next(
        c["frames"] for c in sample["cameras"] if c["name"] == "CAMERA_FRONT_WIDE_120FOV"
    )
    moving = bool(sample.get("display_frames")) and logged is not None
    images = []
    for f in front:
        _in_time(deadline)
        images.append((int(f["t_us"]), decode(folder / f["file"])))
    start = np.zeros((1, 3))
    paths0 = np.concatenate([np.broadcast_to(start, (len(pred), 1, 3)), pred], axis=1)
    logged0 = None if logged is None else np.concatenate([start, logged])
    scale = bev_scale(paths0 if logged0 is None else np.concatenate([paths0, logged0[None]]), ego_xyz)
    uniform = list(sample.get("uniform_cameras") or ())
    notes = [f"Uniform fill: {', '.join(n.removeprefix('CAMERA_') for n in uniform)}"] if uniform else []
    static = draw_static(sample, tag, ade, fde, best, reasoning(cot, best, len(pred)), notes, len(pred))
    note = "Uniform fill: not a camera image" if "CAMERA_FRONT_WIDE_120FOV" in uniform else None
    cal = (sample.get("calibration") or {}).get("CAMERA_FRONT_WIDE_120FOV")
    lines = []
    if cal is not None:
        # The t0 frame is from up to 0.1 s before t0: interpolate between the last two history poses
        tc, img = images[max(0, bisect.bisect_right([x for x, _ in images], t0) - 1)]
        a = float(np.clip((tc - (t0 - STEP_US)) / STEP_US, 0.0, 1.0))
        xyz, rot = hist[-2] + a * (hist[-1] - hist[-2]), hist_rot[-1] if a >= 0.5 else hist_rot[-2]
        size = (img.shape[1], img.shape[0])
        here = [(to_ego(p, xyz, rot)) for p in paths0]
        lines = (
            ([("logged", calibration_lines(to_ego(logged0, xyz, rot), cal, size))] if logged0 is not None else [])
            + [("candidate", calibration_lines(p, cal, size)) for k, p in enumerate(here) if k != best]
            + ([("best", calibration_lines(here[best], cal, size))] if best is not None else [])
        )
    stamps = [x for x, _ in images]
    seen: dict = {}

    def lines_at(k: int) -> list:
        """The paths on image k in the ego pose at its capture time. They stay where the model put them at t0."""
        if k not in seen:
            tc, img = images[k]
            xyz, rot = pose_at(ts, ego_xyz, ego_rot, tc)
            size = (img.shape[1], img.shape[0])
            here = [to_ego(p, xyz, rot) for p in paths0]
            seen[k] = (
                [("logged", calibration_lines(to_ego(logged0, xyz, rot), cal, size))]
                + [("candidate", calibration_lines(p, cal, size)) for j, p in enumerate(here) if j != best]
                + ([("best", calibration_lines(here[best], cal, size))] if best is not None else [])
            )
        return seen[k]

    def frames():
        for i, frame_us in enumerate(ts):
            _in_time(deadline)
            show = bool(frame_us >= t0)
            k = max(0, bisect.bisect_right(stamps, int(frame_us)) - 1)
            img = images[k][1]
            on = (lines_at(k) if moving and cal is not None else lines) if show else []
            bev = draw_bev(paths0, logged0, ego_xyz[: i + 1], best, scale, show, (ego_xyz[i], ego_rot[i]))
            yield draw_frame(static, bev, img, on, sample.get("nav_text", ""), int(frame_us), t0, note)

    videos = Path(out_dir) / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    name = sample_video_name(sid)
    with tempfile.TemporaryDirectory(prefix="a2e-video-") as tmp:
        part = Path(tmp) / name
        count = encode(frames(), part)
        _in_time(deadline)
        shutil.move(str(part), str(videos / name))
    return {
        "sample_id": sid,
        "t0_us": t0,
        "file": f"videos/{name}",
        "frames": count,
        "from_us": int(ts[0]),
        "to_us": int(ts[-1]),
        "best": None if best is None else best + 1,
        "camera_overlay": cal is not None,
    }


def write_index(out_dir, entries: list[dict], camera: str) -> None:
    """<out_dir>/videos/videos.json: the layout and one entry per event (its file, or the reason it has none)."""
    videos = Path(out_dir) / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    doc = {"camera": camera, "fps": FPS, "size": [WIDTH, HEIGHT], "videos": entries}
    tmp = videos / "videos.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, videos / "videos.json")

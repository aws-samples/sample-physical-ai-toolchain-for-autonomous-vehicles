#!/usr/bin/env python3
"""The schematic videos of a scenario preview (front, front_depth, front_seg, bev) and poster.png, from tracks.json
and map.xodr. front_depth has the LiDAR depth encoding of ncore_lidar_render.py. The spec's look (weather, time of
day) does not reach them. With a PhysicalAI-AV scene, they are confidential derived data.
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    """A module of scripts/ by path, once per process."""
    key = f"pai_scenario_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


preview = _load("preview", HERE / "preview.py")
map_check = preview.map_check
EGO = preview.EGO

FRAME_W, FRAME_H = 1280, 720
HFOV_DEG = 90.0
FOCAL_PX = FRAME_W / 2 / math.tan(math.radians(HFOV_DEG) / 2)
CX, CY = FRAME_W / 2, FRAME_H / 2
CAMERA_HEIGHT_M = 1.5
CAMERA_FORWARD_M = 0.5
NEAR_M, FAR_M = 0.1, 250.0
MAX_DEPTH_M = 75.0  # the depth video's far end, ncore_lidar_render.py's default
CHUNK = 20  # map samples per polygon (10 m), so that each is nearly flat
MARK_WIDTH_M, MARK_STEP_M = 0.2, 0.5
DASH_M, DASH_GAP_M = 3.0, 6.0
BEV_SIZE, BEV_PX_PER_M, BEV_EGO_ROW = 720, 8.0, 0.7  # 90 m across; the Ego at 70 % of the height
POSTER_INSET = 288
# As Transfer's inputs (ncore_to_mp4.py). faststart: a browser plays it at once
CODEC, PIX_FMT, CODEC_OPTIONS, CONTAINER_OPTIONS = (
    "libx264",
    "yuv420p",
    {"crf": "18", "preset": "fast"},
    {"movflags": "+faststart"},
)

SKY, TERRAIN, ROAD, OUTLINE = (176, 204, 232), (104, 124, 88), (78, 78, 84), (25, 25, 25)
MARK_RGB = {"WHITE": (235, 235, 235), "YELLOW": (232, 190, 50)}
CLASS_RGB = {"car": (205, 70, 60), "truck": (70, 120, 205), "bus": (230, 165, 45), "vehicle": (160, 95, 180)}
EGO_RGB = (60, 175, 95)
# front_seg.mp4 colours. Black: no class (the sky)
SEG_COLOURS = {
    "sky": (0, 0, 0),
    "terrain": (60, 160, 60),
    "road": (90, 60, 140),
    "lane_line": (250, 250, 250),
    "car": (230, 50, 50),
    "truck": (50, 90, 230),
    "bus": (240, 170, 30),
    "vehicle": (200, 60, 200),
}
# Box faces of front.mp4: (corners, outward normal in the box frame, brightness)
FACES = (
    ((4, 5, 6, 7), (0, 0, 1), 1.0),
    ((0, 3, 7, 4), (1, 0, 0), 0.82),
    ((2, 1, 5, 6), (-1, 0, 0), 0.82),
    ((1, 0, 4, 5), (0, 1, 0), 0.66),
    ((3, 2, 6, 7), (0, -1, 0), 0.66),
)


def vehicle_class(kind: str) -> str:
    """An actor type -> its class in CLASS_RGB and SEG_COLOURS."""
    k = preview.openscenario._label(kind)  # compared as openscenario compares VEHICLE_LABELS
    if k in ("truck", "heavy_truck", "trailer"):
        return "truck"
    if k in ("bus", "car"):
        return k
    return "car" if k in ("auto", "automobile", "passenger_car") else "vehicle"


# --- The map ------------------------------------------------------------------------------------------------------
def _resample(pts, step: float) -> np.ndarray:
    """A polyline (x, y, z) at points `step` apart along it (both ends kept)."""
    p = np.asarray(pts, float)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) > 1e-9])
    p = p[keep]
    if len(p) < 2:
        return p
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))])
    q = np.append(np.arange(0.0, s[-1], step), s[-1])
    return np.stack([np.interp(q, s, p[:, k]) for k in range(3)], axis=1)


def _strips(left: np.ndarray, right: np.ndarray) -> list[np.ndarray]:
    """A band between two polylines of the same length, in polygons of CHUNK samples."""
    out = []
    for i in range(0, len(left) - 1, CHUNK):
        j = min(i + CHUNK, len(left) - 1)
        out.append(np.vstack([left[i : j + 1], right[i : j + 1][::-1]]))
    return out


def _band(line: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    """The two sides of a band of `width` along a polyline."""
    tangent = np.gradient(line[:, :2], axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-tangent[:, 1], tangent[:, 0], np.zeros(len(line))], axis=1) * width / 2
    return line + normal, line - normal


def _dashes(line: np.ndarray) -> list[np.ndarray]:
    """The DASH_M pieces of a polyline sampled every MARK_STEP_M, DASH_GAP_M apart."""
    s = np.arange(len(line)) * MARK_STEP_M
    on = (s % (DASH_M + DASH_GAP_M)) < DASH_M
    out, start = [], None
    for i, flag in enumerate([*on, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start > 1:
                out.append(line[start:i])
            start = None
    return out


def _nearest_z(xy: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """z of the nearest centre-line point for each point, as map_lines takes z."""
    return np.concatenate(
        [
            centre[np.argmin(((xy[i : i + 256, None, :] - centre[None, :, :2]) ** 2).sum(-1), axis=1), 2]
            for i in range(0, len(xy), 256)
        ]
    )


def scene_of(xodr_text: str) -> dict:
    """map.xodr -> ground polygons [(points (n, 3), class, rgb, layer)] and the bird's-eye view's lanes and marks."""
    scene_py = _load("omnidreams_scene", HERE.parent / "omnidreams_renderer" / "scene.py")
    lanes, _fails, _warns, _roads = map_check.read_map(xodr_text)
    ground, bev_lanes, bev_marks = [], [], []
    for lane in lanes:
        inner, outer = (np.asarray(e, float) for e in lane.edges)
        if len(inner) < 2:
            continue
        z = _nearest_z(inner, np.asarray(lane.pts, float))
        inner3, outer3 = np.column_stack([inner, z]), np.column_stack([outer, z])
        ground += [(p, "road", ROAD, 0) for p in _strips(inner3, outer3)]
        bev_lanes.append(np.vstack([inner, outer[::-1]]))
    bounds, lines, _junctions = scene_py.map_lines(xodr_text)
    for pts, colour, style in [(b, "WHITE", "SOLID") for b in bounds] + lines:
        line = _resample(pts, MARK_STEP_M)
        if len(line) < 2:
            continue
        rgb = MARK_RGB.get(colour, MARK_RGB["WHITE"])
        for piece in _dashes(line) if "DASH" in style else [line]:
            ground += [(p, "lane_line", rgb, 1) for p in _strips(*_band(piece, MARK_WIDTH_M))]
            bev_marks.append((piece[:, :2], rgb))
    return {"ground": ground, "bev_lanes": bev_lanes, "bev_marks": bev_marks}


# --- The front camera ---------------------------------------------------------------------------------------------
_V, _U = np.mgrid[0:FRAME_H, 0:FRAME_W]
RAY_X, RAY_Y = (_U + 0.5 - CX) / FOCAL_PX, (_V + 0.5 - CY) / FOCAL_PX  # the ray of each pixel (camera z = 1)
del _U, _V


def camera(tracks: dict, t: float) -> tuple[np.ndarray, np.ndarray]:
    """(centre, rotation world -> camera) at t, in OpenCV's frame (x right, y down, z forward). The camera is level, so
    the horizon is the middle row."""
    x, y, z, yaw, _v = preview.pose_at(tracks, EGO, t)
    c, s = math.cos(yaw), math.sin(yaw)
    centre = np.array([x + c * CAMERA_FORWARD_M, y + s * CAMERA_FORWARD_M, z + CAMERA_HEIGHT_M])
    return centre, np.array([[s, -c, 0.0], [0.0, 0.0, -1.0], [c, s, 0.0]])


def _clip_near(p: np.ndarray) -> np.ndarray:
    """The part of a polygon (camera frame) at depth NEAR_M or more."""
    out = []
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        if a[2] >= NEAR_M:
            out.append(a)
        if (a[2] >= NEAR_M) != (b[2] >= NEAR_M):
            out.append(a + (b - a) * (NEAR_M - a[2]) / (b[2] - a[2]))
    return np.asarray(out)


def _outside(p: np.ndarray) -> bool:
    """The polygon (camera frame) lies wholly out of view."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    tan_x, tan_y = CX / FOCAL_PX, CY / FOCAL_PX
    return bool(
        (z < NEAR_M).all()
        or (z > FAR_M).all()
        or (x > z * tan_x).all()
        or (x < -z * tan_x).all()
        or (y > z * tan_y).all()
        or (y < -z * tan_y).all()
    )


class _Canvas:
    """One front frame. Depth and classes come from an image of face numbers, so the three videos agree pixel for
    pixel."""

    def __init__(self):
        self.rgb = Image.new("RGB", (FRAME_W, FRAME_H), SKY)
        self.ids = Image.new("I", (FRAME_W, FRAME_H), 0)
        self.draw_rgb, self.draw_ids = ImageDraw.Draw(self.rgb), ImageDraw.Draw(self.ids)
        self.planes, self.seg = [(0.0, 0.0, 0.0, 0.0)], [SEG_COLOURS["sky"]]  # face 0: the sky (no depth)
        # face 1: the level ground under the Ego, below the horizon
        self.draw_rgb.rectangle([0, CY, FRAME_W, FRAME_H], fill=TERRAIN)
        self.draw_ids.rectangle([0, CY, FRAME_W, FRAME_H], fill=1)
        self.planes.append((0.0, 1.0, 0.0, CAMERA_HEIGHT_M))
        self.seg.append(SEG_COLOURS["terrain"])

    def face(self, cam: np.ndarray, rgb: tuple, cls: str, outline: tuple | None = None) -> None:
        p = _clip_near(cam)
        if len(p) < 3:
            return
        q = np.roll(p, -1, axis=0)  # Newell's normal: also for a polygon that is not quite flat
        n = np.array([((p[:, k] - q[:, k]) * (p[:, j] + q[:, j])).sum() for k, j in ((1, 2), (2, 0), (0, 1))])
        if np.linalg.norm(n) < 1e-9:
            return
        n /= np.linalg.norm(n)
        uv = [(CX + FOCAL_PX * x / z, CY + FOCAL_PX * y / z) for x, y, z in p]
        self.planes.append((*n, float(n @ p.mean(axis=0))))
        self.seg.append(SEG_COLOURS[cls])
        self.draw_rgb.polygon(uv, fill=rgb, outline=outline)
        self.draw_ids.polygon(uv, fill=len(self.planes) - 1)

    def images(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ids = np.asarray(self.ids, dtype=np.int32)
        pl = np.asarray(self.planes, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = pl[ids, 3] / (pl[ids, 0] * RAY_X + pl[ids, 1] * RAY_Y + pl[ids, 2])
        ok = (ids > 0) & np.isfinite(depth) & (depth > 0)
        depth = np.where(ok, np.clip(depth, NEAR_M, FAR_M), 0.0).astype(np.float32)
        return np.asarray(self.rgb), depth, np.asarray(self.seg, np.uint8)[ids]


def _box(x: float, y: float, z: float, yaw: float, dims) -> np.ndarray:
    """The 8 corners of a box: bottom 0-3, top 4-7, each in preview._corners order (front left first)."""
    length, width, height = dims
    xy = preview._corners(x, y, yaw, length, width)
    return np.array([(px, py, zz) for zz in (z, z + height) for px, py in xy])


def front_frame(scene: dict, tracks: dict, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rgb, depth in m along the camera axis with 0 = the sky, seg) of the front camera at t."""
    centre, rot = camera(tracks, t)
    canvas = _Canvas()
    to_cam = lambda p: (p - centre) @ rot.T  # noqa: E731
    ground = []
    for pts, cls, rgb, layer in scene["ground"]:
        cam = to_cam(pts)
        if not _outside(cam):
            ground.append((layer, -cam[:, 2].mean(), cam, rgb, cls))
    for _layer, _far, cam, rgb, cls in sorted(ground, key=lambda g: g[:2]):  # the lanes, then the markings; far to near
        canvas.face(cam, rgb, cls)
    actors = []
    for name, ent in tracks["entities"].items():
        if ent["role"] == "actor":
            x, y, z, yaw, _v = preview.pose_at(tracks, name, t)
            actors.append((math.dist((x, y, z), centre), name, ent, (x, y, z, yaw)))
    for _dist, _name, ent, (x, y, z, yaw) in sorted(actors, reverse=True, key=lambda a: a[0]):
        corners = _box(x, y, z, yaw, ent["dims"])
        cam = to_cam(corners)
        if _outside(cam):
            continue
        cls = vehicle_class(ent["type"])
        c, s = math.cos(yaw), math.sin(yaw)
        for idx, (nx, ny, nz), shade in FACES:
            normal = np.array([c * nx - s * ny, s * nx + c * ny, nz])
            if normal @ (corners[list(idx)].mean(axis=0) - centre) >= 0:  # faces away from the camera
                continue
            rgb = tuple(int(v * shade) for v in CLASS_RGB[cls])
            canvas.face(cam[list(idx)], rgb, cls, outline=OUTLINE)
    return canvas.images()


# --- The bird's-eye view ------------------------------------------------------------------------------------------
def _font(size: int):
    try:
        return ImageFont.load_default(size)
    except TypeError:  # a Pillow before 10.1 has one size
        return ImageFont.load_default()


def bev_frame(scene: dict, tracks: dict, t: float, size: int = BEV_SIZE) -> Image.Image:
    """The bird's-eye view at time t: BEV_PX_PER_M around the Ego, its heading up."""
    x0, y0, _z, yaw, _v = preview.pose_at(tracks, EGO, t)
    c, s = math.cos(yaw), math.sin(yaw)

    def px(p) -> list[tuple[float, float]]:
        d = np.asarray(p, float)[:, :2] - (x0, y0)
        fwd, left = d @ (c, s), d @ (-s, c)
        return list(zip(size / 2 - left * BEV_PX_PER_M, size * BEV_EGO_ROW - fwd * BEV_PX_PER_M))

    img = Image.new("RGB", (size, size), TERRAIN)
    draw = ImageDraw.Draw(img)
    for poly in scene["bev_lanes"]:
        draw.polygon(px(poly), fill=ROAD)
    for line, rgb in scene["bev_marks"]:
        draw.line(px(line), fill=rgb, width=2)
    font = _font(14)
    for name, ent in sorted(tracks["entities"].items(), key=lambda e: e[1]["role"] == "ego"):
        x, y, z, h, _v = preview.pose_at(tracks, name, t)
        corners = px(_box(x, y, z, h, ent["dims"])[:4])
        rgb = EGO_RGB if ent["role"] == "ego" else CLASS_RGB[vehicle_class(ent["type"])]
        draw.polygon(corners, fill=rgb, outline=OUTLINE)
        front = ((corners[0][0] + corners[3][0]) / 2, (corners[0][1] + corners[3][1]) / 2)
        draw.line([px([(x, y)])[0], front], fill=OUTLINE, width=2)  # the heading
        draw.text((max(corners)[0] + 4, min(p[1] for p in corners)), name, fill=(255, 255, 255), font=font)
    draw.text((10, 10), f"t = {t:5.2f} s", fill=(255, 255, 255), font=_font(18))
    return img


def poster(scene: dict, tracks: dict, t: float) -> Image.Image:
    """The front frame at time t with the bird's-eye view in its top right corner."""
    img = Image.fromarray(front_frame(scene, tracks, t)[0])
    inset = bev_frame(scene, tracks, t).resize((POSTER_INSET, POSTER_INSET))
    x = FRAME_W - POSTER_INSET - 12
    ImageDraw.Draw(img).rectangle([x - 2, 10, x + POSTER_INSET + 1, 12 + POSTER_INSET + 1], fill=OUTLINE)
    img.paste(inset, (x, 12))
    return img


# --- The files ----------------------------------------------------------------------------------------------------
class _Mp4:
    """An H.264 mp4 that takes (H, W, 3) uint8 frames one at a time."""

    def __init__(self, path: Path, width: int, height: int, fps: int):
        import av  # only here: the frame functions need numpy and Pillow only

        self.av, self.box = av, av.open(str(path), mode="w", options=dict(CONTAINER_OPTIONS))
        self.stream = self.box.add_stream(
            CODEC, rate=Fraction(fps).limit_denominator(1000), options=dict(CODEC_OPTIONS)
        )
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, PIX_FMT

    def write(self, frame: np.ndarray) -> None:
        for pkt in self.stream.encode(self.av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")):
            self.box.mux(pkt)

    def close(self) -> None:
        for pkt in self.stream.encode():
            self.box.mux(pkt)
        self.box.close()


def load_depth_tool():
    """ncore_lidar_render.py, the depth encoding of front_depth.mp4. The preview job loads it before esmini runs."""
    return _load("ncore_lidar_render", HERE.parent / "transfer_ncore" / "ncore_lidar_render.py")


def render_preview(
    tracks: dict, xodr_text: str, out_dir, fps: int = preview.FPS, poster_t_s: float | None = None
) -> dict:
    """Write the four videos and poster.png to out_dir. The poster shows poster_t_s, else the middle frame."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    depth_tool = load_depth_tool()
    scene, times = scene_of(xodr_text), preview.frame_times(tracks, fps)
    with contextlib.ExitStack() as stack:
        files = {}
        for name, size in (("front", FRAME_W), ("front_depth", FRAME_W), ("front_seg", FRAME_W), ("bev", BEV_SIZE)):
            files[name] = _Mp4(out / f"{name}.mp4", size, FRAME_H if size == FRAME_W else BEV_SIZE, fps)
            stack.callback(files[name].close)
        for t in times:
            rgb, depth, seg = front_frame(scene, tracks, t)
            files["front"].write(rgb)
            files["front_depth"].write(depth_tool.depth_to_greyscale(depth, MAX_DEPTH_M, "inverse"))
            files["front_seg"].write(seg)
            files["bev"].write(np.asarray(bev_frame(scene, tracks, t)))
    t = times[len(times) // 2] if poster_t_s is None else min(max(poster_t_s, times[0]), times[-1])
    poster(scene, tracks, t).save(out / "poster.png")
    return {"frames": len(times), "fps": fps, "window_s": [times[0], times[-1]]}

"""overlay.py — the math that draws the launch autolabel output (cuboids.json, detections.jsonl) on the point
clouds and camera images of an NCore clip.

It needs numpy only (no GPU, ncore, FiftyOne or Pillow; draw_boxes imports Pillow inside), so unit tests can run it
(tests/test_annotation.py). Callers:
  - scripts/annotation/extract_frames.py   NCore clip -> point clouds (PCD), camera images, projected 2D boxes
                                           (frames.json)
  - scripts/annotation/render_overlays.py  frames.json -> camera videos with boxes and the video from above
                                           (launch annotation, runs/annotation/<id>/)
  - scripts/desktop/lib/fo_dataset.py      reads frames.json (it does not import this module)

Parts:
  - cuboid_corners / ftheta_project / bbox_from_projection project the 8 corners into the camera. If 4 corners or more
    are visible, the bounding rectangle is clipped to the image. A box under 5 px is dropped.
  - NCORE_TO_LABEL / LABEL_COLORS / draw_boxes: the display name and colour of each class, and the 2D box drawing.
  - bev_image: the points and boxes of a frame from above, in the same colours.
  - write_pcd / read_pcd: a binary PCD v0.7 point cloud.
The boxes come from the launch autolabel output (and the clip's own ground-truth cuboids, if any). The camera model
for the projection is a function argument: ncore_frames.py gives the NCore camera model. The ftheta_project here is
the fallback when NCore is not available, and is for the tests.

A box is [x, y, z, length, width, height, yaw] in the reference_frame_id coordinates. It is the same as the bbox3 of
cuboids.json (centroid / dim / rot[2]) and box[:7] of detections.jsonl.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

FRAMES_SCHEMA = "physical-ai/annotation-frames/v1"  # frames.json: extract_frames.py writes, render_overlays.py reads

# Box sources (the FiftyOne label field names and the video legend)
AUTOLABEL = "autolabel"  # cuboids.json (tracked, NCore class_id, after min_track_len)
AUTOLABEL_RAW = "autolabel_raw"  # detections.jsonl (raw detections above the threshold, model class, score)
GROUND_TRUTH = "ground_truth"  # the clip's own CuboidsComponent (PhysicalAI-AV ground truth, if present)
SOURCES = (AUTOLABEL, AUTOLABEL_RAW, GROUND_TRUTH)

# NCore class_id (the PhysicalAI-AV vocabulary) and CenterPoint classes -> display name. The model classes map the
# same way as cuboid_tracks.DEFAULT_CLASS_MAP.
NCORE_TO_LABEL: Dict[str, str] = {
    "automobile": "Car",
    "heavy_truck": "Truck",
    "bus": "Bus",
    "person": "Pedestrian",
    "rider": "Cyclist",
    "animal": "Animal",
    "protruding_object": "Misc",
    "car": "Car",
    "truck": "Truck",
    "construction_vehicle": "Truck",
    "trailer": "Truck",
    "motorcycle": "Cyclist",
    "bicycle": "Cyclist",
    "pedestrian": "Pedestrian",
    "barrier": "Misc",
    "traffic_cone": "Misc",
}
# display name -> colour
LABEL_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Car": (255, 0, 0),
    "Truck": (0, 0, 255),
    "Bus": (0, 128, 255),
    "Pedestrian": (0, 255, 0),
    "Cyclist": (255, 255, 0),
    "Animal": (255, 128, 0),
    "Misc": (200, 200, 200),
}
DEFAULT_COLOR = (255, 255, 255)
GROUND_TRUTH_COLOR = (255, 0, 255)  # one colour for ground truth, so it stays visible over the auto-labels

# The video from above (bev.mp4): BEV_RANGE_M on each side of the reference frame's origin in BEV_PX x BEV_PX, x
# forward up the image, the points coloured by their height over BEV_HEIGHT_M from the ground (the 2nd percentile of
# the first point cloud), in the height colours of the NCore check videos (containers/recording/ncore_convert.py)
BEV_RANGE_M = 50.0
BEV_PX = 720
BEV_HEIGHT_M = 4.0
BEV_SCALE_M = 10  # the scale bar
BEV_COLOURS = ((40, 60, 200), (0, 200, 255), (60, 220, 60), (255, 230, 0), (255, 40, 40))  # from the ground up

# Projection limits
MIN_VISIBLE_CORNERS = 4
MIN_BOX_PX = 5.0
MIN_DEPTH_M = 0.1


def display_label(label: str) -> str:
    return NCORE_TO_LABEL.get(label, label)


def color_for(label: str, source: str = AUTOLABEL) -> Tuple[int, int, int]:
    if source == GROUND_TRUTH:
        return GROUND_TRUTH_COLOR
    return LABEL_COLORS.get(display_label(label), DEFAULT_COLOR)


# --- Read the launch autolabel output ------------------------------------------------------------------------
def read_cuboids(path: Path) -> List[dict]:
    """The observations of cuboids.json ({"cuboid_track_observations": [...]}). Empty if the file is missing."""
    p = Path(path)
    if not p.exists():
        return []
    doc = json.loads(p.read_text())
    obs = doc.get("cuboid_track_observations") if isinstance(doc, dict) else None
    if not isinstance(obs, list):
        raise ValueError(f"{p}: expected {{'cuboid_track_observations': [...]}}")
    return obs


def read_detections(path: Path) -> List[dict]:
    """detections.jsonl (one line = one frame). Empty if the file is missing."""
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for n, line in enumerate(p.read_text().splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError as e:
                raise ValueError(f"{p}:{n}: {e}") from None
    return out


def box_of_observation(o: dict) -> List[float]:
    """A dict of an NCore CuboidTrackObservation (cuboids.json, CuboidTrackObservation.to_dict()) -> a 7-value box."""
    b = o["bbox3"]
    c, d, r = b["centroid"], b["dim"], b.get("rot") or [0.0, 0.0, 0.0]
    return [float(c[0]), float(c[1]), float(c[2]), float(d[0]), float(d[1]), float(d[2]), float(r[2])]


def frames_from_run(cuboids: Sequence[dict], detections: Sequence[dict], *, min_score: float = 0.0) -> List[dict]:
    """An auto-label run -> frames in time order. Each frame:
      {"timestamp_us", "frame_index", "reference_frame_id", "autolabel": [box], "autolabel_raw": [box]}
    A box: {"source", "label", "track_id", "score", "model_class", "box"}.
    The frame list comes from detections.jsonl (every processed frame, also frames with no detection). Without that
    file, it comes from the times in cuboids.json. The observations in cuboids.json have no score, so the score and
    the model class come from the raw detection with the same time and track.
    """
    frames: Dict[int, dict] = {}
    raw_by_key: Dict[Tuple[int, str], dict] = {}
    for f in detections:
        ts = int(f["timestamp_us"])
        fr = frames.setdefault(
            ts,
            {
                "timestamp_us": ts,
                "frame_index": f.get("frame_index"),
                "reference_frame_id": f.get("reference_frame_id"),
                AUTOLABEL: [],
                AUTOLABEL_RAW: [],
            },
        )
        for d in f.get("detections") or []:
            score = float(d.get("score", 0.0))
            if d.get("track_id") is not None:  # an untracked detection (no track_id) never links to an observation
                raw_by_key[(ts, str(d["track_id"]))] = d
            if score < min_score:
                continue
            fr[AUTOLABEL_RAW].append(
                {
                    "source": AUTOLABEL_RAW,
                    "label": d["model_class"],
                    "track_id": d.get("track_id"),
                    "score": score,
                    "model_class": d["model_class"],
                    "box": [float(v) for v in d["box"][:7]],
                }
            )
    for o in cuboids:
        ts = int(o["timestamp_us"])
        fr = frames.setdefault(
            ts,
            {
                "timestamp_us": ts,
                "frame_index": None,
                "reference_frame_id": o.get("reference_frame_id"),
                AUTOLABEL: [],
                AUTOLABEL_RAW: [],
            },
        )
        if fr.get("reference_frame_id") is None:
            fr["reference_frame_id"] = o.get("reference_frame_id")
        raw = raw_by_key.get((ts, str(o["track_id"])), {}) if o.get("track_id") is not None else {}
        score = float(raw["score"]) if "score" in raw else None
        if score is not None and score < min_score:
            continue
        fr[AUTOLABEL].append(
            {
                "source": AUTOLABEL,
                "label": o["class_id"],
                "track_id": o.get("track_id"),
                "score": score,
                "model_class": raw.get("model_class"),
                "box": box_of_observation(o),
            }
        )
    return [frames[t] for t in sorted(frames)]


def select_frames(frames: Sequence[dict], step: int = 1, max_frames: Optional[int] = None) -> List[dict]:
    if step < 1 or (max_frames is not None and max_frames < 1):
        raise ValueError("step and max_frames must be >= 1")
    out = list(frames)[::step]
    return out[:max_frames] if max_frames is not None else out


def nearest_index(timestamps: Sequence[int], t: int) -> int:
    """The index of the time nearest to t in an ascending list. On a tie, the earlier one."""
    ts = np.asarray(timestamps, dtype=np.int64)
    if ts.size == 0:
        raise ValueError("no timestamps")
    i = int(np.searchsorted(ts, t))
    if i <= 0:
        return 0
    if i >= ts.size:
        return int(ts.size - 1)
    return i - 1 if (t - ts[i - 1]) <= (ts[i] - t) else i


def match_observations(observations: Iterable[dict], frame_ts: Sequence[int], tol_us: int) -> Dict[int, List[dict]]:
    """Assign observations whose times are not lidar frame times (for example the clip's ground truth) to the
    nearest frame within tol_us."""
    out: Dict[int, List[dict]] = {int(t): [] for t in frame_ts}
    if not out:
        return out
    ts = sorted(out)
    for o in observations:
        t = int(o["timestamp_us"])
        j = ts[nearest_index(ts, t)]
        if abs(j - t) <= tol_us:
            out[j].append(o)
    return out


# --- Geometry ---------------------------------------------------------------------------------------------
def yaw_of(R: np.ndarray) -> float:
    return float(math.atan2(R[1, 0], R[0, 0]))


def wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def transform_box(box: Sequence[float], T: np.ndarray) -> List[float]:
    """Move a box into another frame: T transforms the centre, and the yaw gets T's rotation about z.

    Roll and pitch are ignored.
    """
    T = np.asarray(T, dtype=np.float64)
    c = T[:3, :3] @ np.asarray(box[:3], dtype=np.float64) + T[:3, 3]
    return [
        float(c[0]),
        float(c[1]),
        float(c[2]),
        float(box[3]),
        float(box[4]),
        float(box[5]),
        wrap_angle(float(box[6]) + yaw_of(T[:3, :3])),
    ]


def cuboid_corners(box: Sequence[float]) -> np.ndarray:
    """The 8 corners (8, 3) of a box: the 4 top corners (+z), then the 4 bottom corners in the same order.

    length = x, width = y, height = z, yaw = rotation about z.
    """
    cx, cy, cz, l, w, h, rz = (float(v) for v in box[:7])
    dx, dy, dz = l / 2, w / 2, h / 2
    local = np.array(
        [
            [dx, dy, dz],
            [dx, -dy, dz],
            [-dx, -dy, dz],
            [-dx, dy, dz],
            [dx, dy, -dz],
            [dx, -dy, -dz],
            [-dx, -dy, -dz],
            [-dx, dy, -dz],
        ]
    )
    c, s = math.cos(rz), math.sin(rz)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return (R @ local.T).T + np.array([cx, cy, cz])


def apply(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    return np.asarray(pts, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]


ProjectFn = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


def ftheta_project(
    points_cam: np.ndarray,
    fw_poly: Sequence[float],
    principal_point: Sequence[float],
    resolution: Sequence[int],
    max_angle: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """The forward f-theta model.

    Points in camera coordinates (z forward) -> pixels and a valid flag. fw_poly is the polynomial from angle to pixel
    distance, lowest order first (NCore angle_to_pixeldist_poly).
    """
    p = np.asarray(points_cam, dtype=np.float64)
    X, Y, Z = p[:, 0], p[:, 1], p[:, 2]
    rho = np.sqrt(X**2 + Y**2)
    theta = np.arctan2(rho, Z)
    r = np.polyval(np.asarray(fw_poly, dtype=np.float64)[::-1], theta)
    safe = np.where(rho > 1e-8, rho, 1.0)
    u = np.where(rho < 1e-8, principal_point[0], principal_point[0] + r * (X / safe))
    v = np.where(rho < 1e-8, principal_point[1], principal_point[1] + r * (Y / safe))
    w, h = resolution
    valid = (Z > MIN_DEPTH_M) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if max_angle is not None:
        valid &= theta <= max_angle
    return np.stack([u, v], axis=-1), valid


def bbox_from_projection(
    pixels: np.ndarray,
    valid: np.ndarray,
    resolution: Sequence[int],
    min_visible: int = MIN_VISIBLE_CORNERS,
    min_size: float = MIN_BOX_PX,
) -> Optional[List[float]]:
    """Projected corners -> the bounding rectangle [x1, y1, x2, y2] inside the image.

    None if fewer than min_visible corners are visible or a side of the clipped rectangle is under min_size pixels.
    """
    valid = np.asarray(valid, dtype=bool)
    if int(valid.sum()) < min_visible:
        return None
    vp = np.asarray(pixels, dtype=np.float64)[valid]
    x1, y1 = vp.min(axis=0)
    x2, y2 = vp.max(axis=0)
    w, h = resolution
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(w - 1.0, x2), min(h - 1.0, y2)
    if (x2 - x1) < min_size or (y2 - y1) < min_size:
        return None
    return [float(x1), float(y1), float(x2), float(y2)]


def project_box(
    box: Sequence[float], T_ref_cam: np.ndarray, project: ProjectFn, resolution: Sequence[int]
) -> Optional[dict]:
    """Project a box (in reference_frame_id coordinates) into the camera. None if it is not visible."""
    corners = apply(T_ref_cam, cuboid_corners(box))
    if not np.any(corners[:, 2] > MIN_DEPTH_M):  # all corners behind the camera (fisheye models project them too)
        return None
    pixels, valid = project(corners)
    valid = np.asarray(valid, dtype=bool) & (corners[:, 2] > MIN_DEPTH_M)
    bbox = bbox_from_projection(pixels, valid, resolution)
    if bbox is None:
        return None
    return {"bbox": bbox, "n_visible_corners": int(valid.sum())}


def project_boxes(
    boxes: Iterable[dict], T_ref_cam: np.ndarray, project: ProjectFn, resolution: Sequence[int]
) -> List[dict]:
    """Box dicts -> only the visible boxes, as {source, label, track_id, score, bbox, n_visible_corners}."""
    out = []
    for b in boxes:
        p = project_box(b["box"], T_ref_cam, project, resolution)
        if p is not None:
            out.append({k: b.get(k) for k in ("source", "label", "track_id", "score")} | p)
    return out


# --- Draw and write ---------------------------------------------------------------------------------------
def box_caption(b: dict) -> str:
    s = display_label(str(b.get("label", "")))
    if b.get("source") == GROUND_TRUTH:
        s = "GT " + s
    if b.get("score") is not None:
        s += f" {float(b['score']):.2f}"
    return s


def draw_boxes(img, boxes2d: Iterable[dict], width: int = 2):
    """Draw 2D boxes on a PIL image."""
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    for b in boxes2d:
        x1, y1, x2, y2 = b["bbox"]
        color = color_for(str(b.get("label", "")), str(b.get("source", AUTOLABEL)))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        text = box_caption(b)
        try:
            tb = draw.textbbox((x1, y1 - 14), text)
            draw.rectangle(tb, fill=color)
            draw.text((x1, y1 - 14), text, fill=(0, 0, 0))
        except Exception:  # an old Pillow without textbbox
            draw.text((x1, y1 - 10), text, fill=color)
    return img


def bev_image(points: np.ndarray, boxes: Iterable[dict], ground: float, t_s: Optional[float] = None):
    """A frame from above as a PIL image (BEV_* above): the points (N, 3+) in the reference frame, each 2 x 2 pixels
    in its height colour (the higher point on top), the footprint of each box (a dict with box, label and source) in
    its colour of the camera videos (color_for) with a line to its front, a white triangle at the origin pointing
    forward, a scale bar of BEV_SCALE_M and, with t_s, the frame's time."""
    from PIL import Image, ImageDraw

    px, k = BEV_PX, BEV_PX / (2 * BEV_RANGE_M)  # pixels per metre
    img = np.zeros((px, px, 3), np.uint8)
    p = np.asarray(points, np.float64).reshape(len(points), -1)[:, :3] if len(points) else np.zeros((0, 3))
    p = p[np.isfinite(p).all(axis=1) & (np.abs(p[:, 0]) < BEV_RANGE_M) & (np.abs(p[:, 1]) < BEV_RANGE_M)]
    p = p[np.argsort(p[:, 2], kind="stable")]
    row = np.clip(((BEV_RANGE_M - p[:, 0]) * k).astype(np.int64), 0, px - 2)
    col = np.clip(((BEV_RANGE_M - p[:, 1]) * k).astype(np.int64), 0, px - 2)
    s = np.clip((p[:, 2] - ground) / BEV_HEIGHT_M, 0.0, 1.0)
    stops, c = np.linspace(0.0, 1.0, len(BEV_COLOURS)), np.asarray(BEV_COLOURS, np.float64)
    rgb = np.stack([np.interp(s, stops, c[:, j]) for j in range(3)], axis=1).astype(np.uint8)
    for dr in (0, 1):
        for dc in (0, 1):
            img[row + dr, col + dc] = rgb
    out = Image.fromarray(img)
    draw = ImageDraw.Draw(out)

    def pixel(x: float, y: float) -> Tuple[float, float]:
        return ((BEV_RANGE_M - y) * k, (BEV_RANGE_M - x) * k)

    for b in boxes:
        top = cuboid_corners(b["box"])[:4]  # front left, front right, rear right, rear left
        colour = color_for(str(b.get("label", "")), str(b.get("source", AUTOLABEL)))
        draw.polygon([pixel(x, y) for x, y, _ in top], outline=colour, width=2)
        centre, front = top[:, :2].mean(axis=0), top[:2, :2].mean(axis=0)
        draw.line([pixel(*centre), pixel(*front)], fill=colour, width=2)
    o = px / 2
    draw.polygon([(o, o - 2.3 * k), (o - 0.95 * k, o + 2.3 * k), (o + 0.95 * k, o + 2.3 * k)], fill=(255, 255, 255))
    x0, y0 = 16, px - 20
    draw.line([(x0, y0), (x0 + BEV_SCALE_M * k, y0)], fill=(255, 255, 255), width=2)
    draw.text((x0, y0 - 16), f"{BEV_SCALE_M} m", fill=(255, 255, 255))
    if t_s is not None:
        draw.text((px - 70, 12), f"{t_s:.1f} s", fill=(255, 255, 255))
    return out


def pcd_bytes(points: np.ndarray) -> bytes:
    """(N, 4) float32 (x y z intensity) -> binary PCD v0.7."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 4)
    n = len(pts)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION .7\nFIELDS x y z intensity\nSIZE 4 4 4 4\n"
        f"TYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
    )
    return header.encode("ascii") + pts.tobytes()


def write_pcd(path: Path, points: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pcd_bytes(points))


def read_pcd(path: Path) -> np.ndarray:
    """A file of write_pcd -> (N, 4) float32 (x y z intensity). ValueError for another layout."""
    head, sep, body = Path(path).read_bytes().partition(b"DATA binary\n")
    lines = dict(line.split(" ", 1) for line in head.decode("ascii").splitlines() if " " in line)
    if not sep or lines.get("FIELDS") != "x y z intensity" or lines.get("TYPE") != "F F F F":
        raise ValueError(f"{path}: not a PCD of write_pcd")
    pts = np.frombuffer(body, dtype=np.float32)
    if pts.size != 4 * int(lines.get("POINTS", -1)):
        raise ValueError(f"{path}: {pts.size} values for POINTS {lines.get('POINTS')}")
    return pts.reshape(-1, 4)


DEFAULT_CAMERA = "camera_front_wide_120fov"  # the front camera of PhysicalAI-AV (also in scripts/run_annotation.sh)


def default_cameras(available: Sequence[str]) -> List[str]:
    """The camera of a run without CAMERAS: PhysicalAI-AV's front camera, else the clip's first front camera, else its
    first camera. Another dataset names its cameras its own way (camera_front in a Boreas NCore clip)."""
    if DEFAULT_CAMERA in available:
        return [DEFAULT_CAMERA]
    front = sorted(c for c in available if "front" in c.lower())
    return (front or sorted(available))[:1]


def camera_short(cam_id: str) -> str:
    """camera_front_wide_120fov -> front_wide."""
    s = re.sub(r"^camera_", "", cam_id)
    return re.sub(r"_\d+fov$", "", s)

#!/usr/bin/env python3
"""The outputs of one read-through of the operator's recording, on one clock (docs/design/multi-sensor-ingest.md D5).

recording.py's scan passes the messages here in log-time order. Each sensor's time stays µs since the Unix epoch: no
offset is added, as recording_checks measures the offsets.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
# qc.py and split.py under python3 -I: the job's /tmp, or the sibling directories in the repository
for _d in (
    HERE,
    os.path.normpath(os.path.join(HERE, "..", "quality_check")),
    os.path.normpath(os.path.join(HERE, "..", "curation")),
):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)

# At OpenCV's default 2^30 pixels, one compressed image can allocate several GB. Set it before the first decode.
MAX_IMAGE_PIXELS = 1 << 26
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(MAX_IMAGE_PIXELS))

import av  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from qc import check_video  # noqa: E402
from recording_checks import Finding  # noqa: E402
from split import CLIP_SECONDS  # noqa: E402

# The design's start values: set them again from the measured read-through time and x264 speed.
CRF = 18  # keep enough quality for split's re-encode at CRF 23
X264_PRESET = "veryfast"  # the same as split.py
MAX_FILL_S = 5.0  # the longest hole filled with the previous frame. A longer one stops the camera: broken times must
# not add frames
# The LiDAR sample of recording_checks.rig_origin: every n-th frame, max frames, max points
GROUND_EVERY, GROUND_FRAMES, GROUND_POINTS = 50, 20, 20000
ROW_GROUP = 65536  # parquet row group of the signals (streamed: 1 hour of IMU does not stay in memory)
CALIBRATION_SCHEMA = "physical-ai/recording-calibration"

# ROS Bayer order -> OpenCV conversion name (the same map as cv_bridge; an OpenCV name means an order 1 pixel shifted)
BAYER = {"bayer_rggb8": "BayerBG", "bayer_bggr8": "BayerRG", "bayer_gbrg8": "BayerGR", "bayer_grbg8": "BayerGB"}
RAW_CHANNELS = {"rgb8": 3, "bgr8": 3, "mono8": 1, **dict.fromkeys(BAYER, 1)}
POINT_TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}  # sensor_msgs/PointField
TIME_UNIT_US = {"ns": 1e-3, "us": 1.0, "s": 1e6}
SIGNALS = {  # the columns of the signal parquet (after t_us, stamp_us, log_us)
    "imu": ["ax", "ay", "az", "wx", "wy", "wz", "qx", "qy", "qz", "qw"],
    "gnss": ["lat_deg", "lon_deg", "alt_m", "status", "service", *(f"cov_{i}" for i in range(9)), "cov_type"],
    "odometry": ["x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz", "wx", "wy", "wz"],
}
INT_SIGNALS = {"status", "service", "cov_type"}
CHECKED = {"gnss": ("status", "cov_0", "cov_4", "cov_type")}  # kept for gnss_checks (a flush empties rows)
TIMES = [
    ("t_us", pa.int64()),
    ("start_us", pa.int64()),
    ("end_us", pa.int64()),
    ("stamp_us", pa.int64()),
    ("log_us", pa.int64()),
]
CAMERA_FRAMES = pa.schema([("frame", pa.int32()), *TIMES, ("filled", pa.bool_())])
LIDAR_FRAMES = pa.schema([("file", pa.string()), *TIMES[1:], ("points", pa.int32())])


class Unsupported(ValueError):
    """An image encoding that cannot go into an mp4 (stops that camera)."""


class BadCloud(ValueError):
    """A PointCloud2 that breaks its own declared size: skip the frame."""


class MissingField(ValueError):
    """A field that the rig names is not in the PointCloud2 (stops that LiDAR)."""


def _label(value) -> str:
    """A recording value for a reason (safe characters only, short)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "?", str(value))[:32]


def _frame_id(name) -> str:
    return str(name).lstrip("/")  # ROS 1 tf allows a leading /. A rig frame does not start with /


def exposure_us(t_us: int, sensor: dict) -> tuple[int, int]:
    """The exposure interval [start, end] from the rig's shutter, readout_us and stamp."""
    if sensor["shutter"] == "global":
        return t_us, t_us
    r = int(round(sensor["readout_us"]))
    return {"end": (t_us - r, t_us), "start": (t_us, t_us + r), "middle": (t_us - r // 2, t_us + r // 2)}[
        sensor["stamp"]
    ]


def decode_image(msg) -> np.ndarray | None:
    """CompressedImage (JPEG / PNG) or Image (rgb8 / bgr8 / mono8 / bayer_*8) -> BGR uint8, None if broken.
    Another encoding raises Unsupported. The Image data must match its own step (row padding is allowed)."""
    if hasattr(msg, "format"):
        if not re.search(r"jpe?g|png", str(msg.format), re.I):
            raise Unsupported(msg.format)
        return cv2.imdecode(np.asarray(msg.data, np.uint8), cv2.IMREAD_COLOR)
    enc = str(msg.encoding)
    ch = RAW_CHANNELS.get(enc)
    if ch is None:
        raise Unsupported(enc)
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    data = np.asarray(msg.data, np.uint8)
    if h <= 0 or w <= 0 or step < w * ch or data.size < step * h:
        return None
    rows = np.ascontiguousarray(data[: step * h].reshape(h, step)[:, : w * ch])
    if enc == "bgr8":
        return rows.reshape(h, w, 3)
    if enc == "rgb8":
        return cv2.cvtColor(rows.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    if enc == "mono8":
        return cv2.cvtColor(rows, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(rows, getattr(cv2, f"COLOR_{BAYER[enc]}2BGR"))


def parse_pointcloud2(msg, sensor: dict, t_us: int) -> tuple[np.ndarray, int, int]:
    """PointCloud2 -> (float32 (N, 5): x y z intensity t_rel_us, start_us, end_us), t_rel_us from start_us.
    The data must match its own row_step, point_step and field offsets (count 1 only), else BadCloud. NaN points and
    points at the origin are dropped."""
    pt, it = sensor["point_time"], sensor["intensity"]
    fields = {str(f.name): f for f in msg.fields}
    step, row, h, w = (int(v) for v in (msg.point_step, msg.row_step, msg.height, msg.width))
    if step <= 0:
        raise BadCloud("point_step")
    order = ">" if msg.is_bigendian else "<"
    spec: dict = {"names": [], "formats": [], "offsets": [], "itemsize": step}
    for name in dict.fromkeys(["x", "y", "z", it["field"], *([pt["field"]] if pt else [])]):
        f = fields.get(name)
        if f is None:
            raise MissingField(name)
        kind = POINT_TYPES.get(int(f.datatype))
        if kind is None or int(f.count) != 1 or int(f.offset) + np.dtype(kind).itemsize > step:
            raise BadCloud(name)
        spec["names"].append(name)
        spec["formats"].append(order + kind)
        spec["offsets"].append(int(f.offset))
    data = np.asarray(msg.data, np.uint8)
    if row < w * step or data.size < row * h:
        raise BadCloud("size")
    cloud = np.ascontiguousarray(data[: row * h].reshape(h, row)[:, : w * step]).view(np.dtype(spec)).reshape(-1)
    xyz = np.stack([cloud["x"], cloud["y"], cloud["z"]], axis=1).astype(np.float64)
    if pt is None:
        t = np.full(len(cloud), float(t_us))
    else:
        t = cloud[pt["field"]].astype(np.float64) * TIME_UNIT_US[pt["unit"]]
        if pt["relative_to"] == "header":
            t = t + t_us
    keep = np.isfinite(xyz).all(axis=1) & (xyz != 0).any(axis=1) & np.isfinite(t)
    if not keep.any():
        return np.empty((0, 5), np.float32), t_us, t_us
    xyz, t = xyz[keep], t[keep]
    intensity = np.clip(np.nan_to_num(cloud[it["field"]][keep].astype(np.float64) * it["scale"], nan=0.0), 0.0, 1.0)
    start, end = math.floor(t.min()), math.ceil(t.max())
    return np.column_stack([xyz, intensity, t - start]).astype(np.float32), start, end


def signal_values(typ: str, msg) -> list:
    """An IMU, NavSatFix or Odometry message -> SIGNALS[typ], in the message frame. A pose message has no twist:
    null velocities."""
    if typ == "imu":
        a, w, q = msg.linear_acceleration, msg.angular_velocity, msg.orientation
        # orientation_covariance[0] = -1 means an IMU with no orientation (the sensor_msgs/Imu convention)
        quat = [None] * 4 if msg.orientation_covariance[0] == -1 else [q.x, q.y, q.z, q.w]
        return [a.x, a.y, a.z, w.x, w.y, w.z, *quat]
    if typ == "gnss":
        return [
            msg.latitude,
            msg.longitude,
            msg.altitude,
            msg.status.status,
            msg.status.service,
            *msg.position_covariance,
            msg.position_covariance_type,
        ]
    pose = msg.pose.pose if hasattr(msg.pose, "pose") else msg.pose  # PoseStamped has the Pose itself
    p, o = pose.position, pose.orientation
    if not hasattr(msg, "twist"):
        return [p.x, p.y, p.z, o.x, o.y, o.z, o.w, *[None] * 6]
    v, w = msg.twist.twist.linear, msg.twist.twist.angular
    return [p.x, p.y, p.z, o.x, o.y, o.z, o.w, v.x, v.y, v.z, w.x, w.y, w.z]


def _write_table(path: Path, schema: pa.Schema, rows: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = schema.with_metadata({k: json.dumps(v) for k, v in meta.items()})
    pq.write_table(pa.table(rows, schema=schema), path)


class CameraWriter:
    """The mp4 and the timing file of one camera. A frame goes to slot round((t − t0) × rate_hz): an empty slot repeats
    the previous frame and a second one is dropped. So the mp4 frame number is the slot, and the mp4 time is within half
    a frame of the sensor time."""

    def __init__(self, sid: str, sensor: dict, root: Path):
        self.sid, self.sensor, self.root = sid, sensor, root
        self.mp4, self.timing = f"cameras/{sid}.mp4", f"cameras/{sid}.frames.parquet"
        self.rate = Fraction(sensor["rate_hz"]).limit_denominator(1001)
        self.counts = {"messages": 0, "frames": 0, "filled": 0, "dropped": 0, "non_monotonic": 0, "undecoded": 0}
        self.rows: dict[str, list] = {name: [] for name in CAMERA_FRAMES.names}
        self.stopped: str | None = None
        self.container = self.stream = self.size = self.t0 = self.last_t = self.prev = None
        self.next_slot = 0

    def frame(self, msg, t_us: int, stamp_us: int, log_us: int) -> None:
        self.counts["messages"] += 1
        if self.stopped:
            return
        if self.last_t is not None and t_us <= self.last_t:
            self.counts["non_monotonic"] += 1
            return
        self.last_t = t_us
        try:
            img = decode_image(msg)
        except Unsupported as e:
            self.stopped = f"encoding:{_label(e)}"
            return
        except cv2.error:
            img = None
        if img is None:  # a broken image: the previous frame fills its slot
            self.counts["undecoded"] += 1
            return
        h, w = img.shape[:2]
        if self.container is None:
            if w % 2 or h % 2:  # yuv420p needs an even width and height (a crop would not match calibration.json)
                self.stopped = f"odd_resolution:{w}x{h}"
                return
            self._open(w, h)
            self.t0 = t_us
        elif (w, h) != self.size:
            self.stopped = f"resolution_changed:{w}x{h}"
            return
        slot = math.floor((t_us - self.t0) * self.rate / 10**6 + Fraction(1, 2))
        if slot < self.next_slot:
            self.counts["dropped"] += 1
            return
        gap_s = (slot - self.next_slot) / self.rate
        if gap_s > MAX_FILL_S:
            self.stopped = f"gap:{float(gap_s):.1f}s"
            return
        while self.next_slot < slot:
            self._encode(*self.prev, filled=True)
        start, end = exposure_us(t_us, self.sensor)
        self.prev = (
            av.VideoFrame.from_ndarray(img, format="bgr24").reformat(format="yuv420p"),
            (t_us, start, end, stamp_us, log_us),
        )
        self._encode(*self.prev, filled=False)

    def _open(self, w: int, h: int) -> None:
        (self.root / self.mp4).parent.mkdir(parents=True, exist_ok=True)
        # faststart: a browser plays the video while it loads
        self.container = av.open(
            str(self.root / self.mp4), "w", format="mp4", container_options={"movflags": "faststart"}
        )
        g = max(1, round(CLIP_SECONDS * self.rate))
        # Keyframes exactly at split's clip boundaries: none at scene cuts
        self.stream = self.container.add_stream(
            "libx264",
            rate=self.rate,
            options={
                "crf": str(CRF),
                "preset": X264_PRESET,
                "x264-params": f"keyint={g}:min-keyint={g}:scenecut=0:bframes=0",
            },
        )
        self.stream.width, self.stream.height, self.stream.pix_fmt = w, h, "yuv420p"
        self.size = (w, h)

    def _encode(self, frame, times: tuple, filled: bool) -> None:
        frame.pts, frame.time_base = self.next_slot, 1 / self.rate
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        for name, v in zip(CAMERA_FRAMES.names, (self.next_slot, *times, filled)):
            self.rows[name].append(v)
        self.counts["filled" if filled else "frames"] += 1
        self.next_slot += 1

    def close(self) -> list[str]:
        if self.container is None:
            return []
        for packet in self.stream.encode(None):
            self.container.mux(packet)
        self.container.close()
        _write_table(
            self.root / self.timing,
            CAMERA_FRAMES,
            self.rows,
            {"sensor": self.sid, "rate_hz": self.sensor["rate_hz"], "t0_us": self.t0},
        )
        return [self.mp4, self.timing]

    def findings(self) -> list[Finding]:
        out = []
        if self.stopped:
            out.append(Finding(f"mp4:{self.sid}:{self.stopped}", (self.sid,)))
        elif self.counts["messages"] and not self.counts["frames"]:
            out.append(Finding(f"mp4:{self.sid}:no_frames", (self.sid,)))
        if self.counts["undecoded"]:
            out.append(Finding(f"mp4:{self.sid}:undecoded:{self.counts['undecoded']}", (self.sid,), warn=True))
        return out


class LidarWriter:
    """One LiDAR: lidars/<id>/<end_us>.npy per frame, passed to on_file (the job uploads and deletes it), and the frame
    table. All points stay: the rig has no key that names a return (D5)."""

    def __init__(self, sid: str, sensor: dict, root: Path, on_file):
        self.sid, self.sensor, self.root, self.on_file = sid, sensor, root, on_file
        self.dir, self.table = f"lidars/{sid}", f"lidars/{sid}.frames.parquet"
        self.counts = {"messages": 0, "frames": 0, "points": 0, "empty_frames": 0, "bad_frames": 0, "non_monotonic": 0}
        self.rows: dict[str, list] = {name: [] for name in LIDAR_FRAMES.names}
        self.stopped: str | None = None
        self.last_end = None
        self.t_us: list[int] = []  # for lidar_timing
        self.ground: list[np.ndarray] = []  # in the sensor frame, for rig_origin

    def frame(self, msg, t_us: int, stamp_us: int, log_us: int) -> None:
        self.counts["messages"] += 1
        if self.stopped:
            return
        try:
            points, start, end = parse_pointcloud2(msg, self.sensor, t_us)
        except MissingField as e:
            self.stopped = f"missing_field:{_label(e)}"
            return
        except BadCloud:
            self.counts["bad_frames"] += 1
            return
        if not len(points):
            self.counts["empty_frames"] += 1
            return
        if self.last_end is not None and end <= self.last_end:  # file names (end_us) must increase
            self.counts["non_monotonic"] += 1
            return
        self.last_end = end
        rel = f"{self.dir}/{end}.npy"
        (self.root / self.dir).mkdir(parents=True, exist_ok=True)
        np.save(self.root / rel, points)
        self.on_file(rel)
        for name, v in zip(LIDAR_FRAMES.names, (f"{end}.npy", start, end, stamp_us, log_us, len(points))):
            self.rows[name].append(v)
        self.t_us.append(t_us)
        if not self.counts["frames"] % GROUND_EVERY and len(self.ground) < GROUND_FRAMES:
            self.ground.append(points[:: -(-len(points) // GROUND_POINTS), :3].copy())
        self.counts["frames"] += 1
        self.counts["points"] += len(points)

    def close(self) -> list[str]:
        if not self.counts["frames"]:
            return []
        _write_table(
            self.root / self.table,
            LIDAR_FRAMES,
            self.rows,
            {
                "sensor": self.sid,
                "topic": self.sensor["topic"],
                "point_time": self.sensor["point_time"],
                "returns": "all",
            },
        )
        return [self.table]

    def findings(self) -> list[Finding]:
        out = []
        if self.stopped:
            out.append(Finding(f"lidar:{self.sid}:{self.stopped}", (self.sid,)))
        elif self.counts["messages"] and not self.counts["frames"]:
            out.append(Finding(f"lidar:{self.sid}:no_frames", (self.sid,)))
        if self.counts["bad_frames"]:
            out.append(Finding(f"lidar:{self.sid}:bad_frames:{self.counts['bad_frames']}", (self.sid,), warn=True))
        return out


class SignalWriter:
    """One IMU, GNSS or odometry sensor -> signals/<id>.parquet. A message whose time does not increase is dropped, by
    the same rule as the monotonic check."""

    def __init__(self, sid: str, sensor: dict, root: Path):
        self.sid, self.type, self.root = sid, sensor["type"], root
        self.rel = f"signals/{sid}.parquet"
        self.schema = pa.schema(
            [(name, typ) for name, typ in TIMES if name not in ("start_us", "end_us")]
            + [(c, pa.int32() if c in INT_SIGNALS else pa.float64()) for c in SIGNALS[self.type]]
        )
        self.rows: dict[str, list] = {name: [] for name in self.schema.names}
        self.meta = {"sensor": sid, "type": self.type, "topic": sensor["topic"]}
        self.counts = {"messages": 0, "rows": 0, "non_monotonic": 0}
        self.checked: dict[str, list] = {c: [] for c in CHECKED.get(self.type, ())}
        self.writer = self.last_t = None

    def frame(self, msg, t_us: int, stamp_us: int, log_us: int) -> None:
        self.counts["messages"] += 1
        if self.last_t is not None and t_us <= self.last_t:
            self.counts["non_monotonic"] += 1
            return
        self.last_t = t_us
        if not self.counts["rows"]:
            self.meta["frame_id"] = str(msg.header.frame_id)
            if self.type == "odometry" and hasattr(msg, "child_frame_id"):
                self.meta["child_frame_id"] = str(msg.child_frame_id)
        for name, v in zip(self.schema.names, (t_us, stamp_us, log_us, *signal_values(self.type, msg))):
            v = v if v is None or name in INT_SIGNALS or name.endswith("_us") else float(v)
            self.rows[name].append(v)
            if name in self.checked:
                self.checked[name].append(v)
        self.counts["rows"] += 1
        if len(self.rows["t_us"]) >= ROW_GROUP:
            self._flush()

    def _flush(self) -> None:
        schema = self.schema.with_metadata({k: json.dumps(v) for k, v in self.meta.items()})
        if self.writer is None:
            (self.root / self.rel).parent.mkdir(parents=True, exist_ok=True)
            self.writer = pq.ParquetWriter(self.root / self.rel, schema)
        self.writer.write_table(pa.table(self.rows, schema=schema))
        self.rows = {name: [] for name in self.schema.names}

    def close(self) -> list[str]:
        if not self.counts["rows"]:
            return []
        if self.rows["t_us"]:
            self._flush()
        self.writer.close()
        return [self.rel]

    def findings(self) -> list[Finding]:
        return []  # recording_checks measures counts, times that go back and gaps from the message times


def transform(xyz, quat_xyzw) -> np.ndarray | None:
    """Translation and quaternion -> 4×4 T_child_parent (p_parent = T · p_child), None for a zero quaternion."""
    q = np.asarray(quat_xyzw, float)
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n < 1e-9 or not np.isfinite(xyz).all():
        return None
    x, y, z, w = q / n
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = xyz
    return T


def intrinsics(sensor: dict, info: dict | None) -> tuple[dict | None, str]:
    """The camera intrinsics (NCore names, OpenCV order) and their source. Inline rig values win over CameraInfo. The
    principal point stays OpenCV's: ncore_convert.ncore_intrinsics moves it to NCore's."""
    inline = sensor["intrinsics"]
    if isinstance(inline, dict):
        out = {
            "model": inline["model"],
            "resolution": [inline["width"], inline["height"]],
            "focal_length": [inline["fx"], inline["fy"]],
            "principal_point": [inline["cx"], inline["cy"]],
        }
        k, p = list(inline["k"]), list(inline["p"])
        if inline["model"] == "opencv-pinhole":
            out.update(
                radial_coeffs=(k + [0.0] * 6)[:6], tangential_coeffs=p or [0.0, 0.0], thin_prism_coeffs=[0.0] * 4
            )
        elif inline["model"] == "opencv-fisheye":
            out["radial_coeffs"] = (k + [0.0] * 4)[:4]
        return {**out, "shutter_type": sensor["shutter"]}, "rig"
    if info is None:
        return None, "missing"
    c, source = info["first"], f"camera_info:{sensor['intrinsics']}"
    base = {"resolution": [c["width"], c["height"]]}
    K, P, d, model = c["k"], c["p"], c["d"], c["distortion_model"]
    if sensor["rectified"]:
        if len(P) != 12:
            return None, "unsupported:p"
        out = {"model": "ideal-pinhole", **base, "focal_length": [P[0], P[5]], "principal_point": [P[2], P[6]]}
        return {**out, "shutter_type": sensor["shutter"]}, source
    if len(K) != 9:
        return None, "unsupported:k"
    out = {**base, "focal_length": [K[0], K[4]], "principal_point": [K[2], K[5]]}
    if model == "plumb_bob" and len(d) in (0, 5):
        k1, k2, t1, t2, k3 = d or [0.0] * 5
        out.update(
            model="opencv-pinhole",
            radial_coeffs=[k1, k2, k3, 0.0, 0.0, 0.0],
            tangential_coeffs=[t1, t2],
            thin_prism_coeffs=[0.0] * 4,
        )
    elif model == "rational_polynomial" and len(d) == 8:
        k1, k2, t1, t2, k3, k4, k5, k6 = d
        out.update(
            model="opencv-pinhole",
            radial_coeffs=[k1, k2, k3, k4, k5, k6],
            tangential_coeffs=[t1, t2],
            thin_prism_coeffs=[0.0] * 4,
        )
    elif model == "equidistant" and len(d) == 4:
        out.update(model="opencv-fisheye", radial_coeffs=list(d))
    else:
        return None, f"unsupported:{_label(model)}:{len(d)}"
    return {"model": out.pop("model"), **out, "shutter_type": sensor["shutter"]}, source


class Calibration:
    """The static tree of /tf_static and the rig transforms -> T_sensor_rig per sensor (p_rig = T · p_sensor)."""

    def __init__(self, rig: dict):
        self.rig = rig
        self.edges: dict[str, tuple] = {}  # child frame -> (parent, T_child_parent, source). A later one replaces

    def tf_static(self, msg) -> None:
        for tr in msg.transforms:
            t, q = tr.transform.translation, tr.transform.rotation
            T = transform([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
            if T is not None:
                self.edges[_frame_id(tr.child_frame_id)] = (_frame_id(tr.header.frame_id), T, "tf_static")

    @staticmethod
    def _to_root(edges: dict, frame: str) -> tuple[str | None, np.ndarray, set]:
        """Follow the parents from frame to the root -> (root, T_frame_root, sources). A cycle gives root None."""
        T, sources, seen = np.eye(4), set(), set()
        while frame in edges:
            if frame in seen:
                return None, T, {"tf_cycle"}
            seen.add(frame)
            parent, T_cp, source = edges[frame]
            T, frame = T_cp @ T, parent
            sources.add(source)
        return frame, T, sources

    def sensor_to_rig(self, edges: dict, frame: str | None) -> tuple[np.ndarray | None, str]:
        """T_sensor_rig = T_rig_root⁻¹ · T_sensor_root (only if both are in a tree with one root), and the source."""
        if frame is None:
            return None, "missing"
        root_s, T_s, src_s = self._to_root(edges, frame)
        root_r, T_r, src_r = self._to_root(edges, self.rig["rig_frame"])
        if root_s is None or root_r is None:
            return None, "tf_cycle"
        if root_s != root_r:
            return None, "missing"
        return np.linalg.inv(T_r) @ T_s, "+".join(sorted(src_s | src_r)) or "identity"

    def document(self, frames: dict, camera_info: dict) -> dict:
        """calibration.json. frames: {sensor: (frame, source)}."""
        edges = dict(self.edges)
        for t in self.rig["transforms"]:  # the rig transforms add to /tf_static or replace its edges
            edges[t["child"]] = (t["parent"], transform(t["xyz"], t["quat_xyzw"]), "rig")
        sensors = {}
        for sid, s in self.rig["sensors"].items():
            frame, frame_source = frames.get(sid, (None, "missing"))
            T, T_source = self.sensor_to_rig(edges, frame)
            entry = {
                "type": s["type"],
                "frame": frame,
                "T_sensor_rig": None if T is None else T.tolist(),
                "source": {"frame": frame_source, "T_sensor_rig": T_source},
            }
            if s["type"] == "camera":
                info = camera_info.get(sid)
                entry["intrinsics"], entry["source"]["intrinsics"] = intrinsics(s, info)
                if info:
                    entry["camera_info"] = {
                        "changed": info["changed"],
                        "binning": info["first"]["binning"],
                        "roi": info["first"]["roi"],
                    }
            sensors[sid] = entry
        return {
            "schema": CALIBRATION_SCHEMA,
            "schema_version": 1,
            "rig_frame": self.rig["rig_frame"],
            "convention": "p_rig = T_sensor_rig · p_sensor; T is 4x4, row-major; times in µs since the epoch",
            "sensors": sensors,
        }


class Extraction:
    """The outputs of one read-through: each message goes to its sensor's writer."""

    def __init__(self, rig: dict, root: Path, on_file=None):
        self.rig, self.root = rig, Path(root)
        on_file = on_file or (lambda rel: None)
        self.writers = {}
        for sid, s in rig["sensors"].items():
            if s["type"] == "camera":
                self.writers[sid] = CameraWriter(sid, s, self.root)
            elif s["type"] == "lidar":
                self.writers[sid] = LidarWriter(sid, s, self.root, on_file)
            else:
                self.writers[sid] = SignalWriter(sid, s, self.root)
        self.calibration = Calibration(rig)
        self.frames: dict[str, tuple[str, str]] = {}  # sensor -> (frame, source)

    def message(self, sid: str, msg, t_us: int, stamp_us: int, log_us: int) -> None:
        if sid not in self.frames:
            s = self.rig["sensors"][sid]
            if s["frame"]:
                self.frames[sid] = (s["frame"], "rig")
            elif s["type"] == "odometry" and hasattr(msg, "child_frame_id"):  # an odometry pose is of the child
                self.frames[sid] = (_frame_id(msg.child_frame_id), "child_frame_id")  # frame (NCore's T_rig_child)
            elif s["type"] == "odometry":  # a PoseStamped names no child frame: its pose is of the rig frame
                self.frames[sid] = (self.rig["rig_frame"], "rig_frame")
            else:
                self.frames[sid] = (_frame_id(msg.header.frame_id), "header")
        self.writers[sid].frame(msg, t_us, stamp_us, log_us)

    def tf_static(self, msg) -> None:
        self.calibration.tf_static(msg)

    def finish(self, camera_info: dict) -> dict:
        """Close the writers, check the mp4 files and write calibration.json. files leaves out the LiDAR frames of
        on_file, and cameras are the ones that can go to split."""
        findings, files, sensors, cameras, inputs = [], [], {}, {}, {}
        for sid, w in self.writers.items():
            if isinstance(w, LidarWriter):
                inputs[sid] = {
                    "t_us": w.t_us,
                    "start_us": w.rows["start_us"],
                    "end_us": w.rows["end_us"],
                    "ground_xyz": np.concatenate(w.ground) if w.ground else np.empty((0, 3)),
                }
            elif isinstance(w, SignalWriter) and w.checked:
                inputs[sid] = w.checked
            files += w.close()
            sensors[sid] = dict(w.counts)
            found = w.findings()
            if isinstance(w, CameraWriter) and w.container is not None:
                qc = check_video(str(self.root / w.mp4))
                sensors[sid]["mp4"] = {k: qc[k] for k in ("verdict", "reasons", "checks")}
                found += [Finding(f"mp4:{sid}:{r.split(':', 1)[0]}", (sid,)) for r in qc["reasons"]]
                if not found:
                    cameras[sid] = {"mp4": w.mp4, "timing": w.timing, "qc": qc, "t0_us": w.t0}
            findings += found
        doc = self.calibration.document(self.frames, camera_info)
        (self.root / "calibration.json").write_text(json.dumps(doc, indent=1))
        return {
            "findings": findings,
            "files": [*files, "calibration.json"],
            "sensors": sensors,
            "cameras": cameras,
            "calibration": doc,
            "inputs": inputs,
        }

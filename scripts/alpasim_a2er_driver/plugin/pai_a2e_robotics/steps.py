"""The per-call logic of the AlpaSim driver a2e_robotics_1cam, without AlpaSim (numpy only, so the offline tests run
it): the planar track, the sessions, which camera frames the model gets (kept frames), when the worker predicts (the
replan rule), the offroad odometry and goal point, the turns as arcs, the waypoint times and the conversion to rig
positions and headings (scripts/alpasim_a2er_driver/README.md).

Lengths that the model sees are real metres: scene metres divided by the scene's scale. Angles are not scaled.
"""

# No `from __future__ import annotations`: the dataclasses below then need no module entry in sys.modules (the tests
# load this file by path)
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

CAMERA = "camera_front_wide_120fov"
MODES = ("indoor", "offroad")
# One indoor step: 0.25 m forward or a 15-degree turn (STEP_M, STEP_RAD of upstream's G1 executor), and the motion
# that makes a partial step after a prediction (its 1 cm and 1 degree)
STEP_M = 0.25
STEP_RAD = math.pi / 12.0
PARTIAL_M = 0.01
PARTIAL_RAD = math.radians(1.0)
# A segment of a plan (upstream's adapter.py moving_segments): stationary under these, else a turn when its forward
# part is smaller than its turn, both counted in steps
SEGMENT_X_M = 0.05
SEGMENT_YAW_RAD = 0.05
# A plan is held until it is this old or has ended; then the worker predicts from the newest frame (the fallback)
REPLAN_AFTER_S = 2.0
# A turn segment becomes an arc of at least TURN_RADIUS_M real metres, and at least MIN_TURN_RADIUS_SCENE_M scene
# metres: 1.5 times the smallest radius of AlpaSim's default vehicle and controller at ALPASIM_REF (wheelbase 2.85 m
# / tan(atan(0.35 1/m x 2.85 m)) = 2.86 m; the vehicle cannot turn on the spot)
TURN_RADIUS_M = 0.5
MIN_TURN_RADIUS_SCENE_M = 4.3
# The least time of one indoor waypoint, so that the times increase also for a stop
MIN_DT_S = 0.1
# The offroad odometry before the frame: more than the 3.5 s of the model's pose history
ODOMETRY_S = 4.0
# The stall check: no motion in this window before t0 while the held plan is not a stop
STALL_S = 2.0
MAX_SESSIONS = 8
# The session's own copy of the track: AlpaSim keeps only its last 100 poses
TRACK_KEEP_US = 20_000_000
_EPS = 1e-6


class InputError(ValueError):
    """A call that the driver cannot answer (model.py raises it as AlpaSim's ModelInputValidationError)."""


def wrap(angle: float) -> float:
    """An angle in [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_of(qx: float, qy: float, qz: float, qw: float) -> float:
    """The heading of a rig quaternion (xyzw) on the ground plane, positive to the left."""
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def planar_rows(poses) -> list[tuple[int, float, float, float, Any]]:
    """(t_us, x, y, yaw, pose) of AlpaSim's ego poses (PoseAtTime: timestamp_us, pose.vec, pose.quat)."""
    rows = []
    for p in poses:
        v, q = p.pose.vec, p.pose.quat
        rows.append((int(p.timestamp_us), float(v.x), float(v.y), yaw_of(q.x, q.y, q.z, q.w), p))
    return rows


class Track:
    """The planar rig poses of one session by time (local frame, scene metres). A later pose of the same time
    replaces the earlier one."""

    def __init__(self, keep_us: int = TRACK_KEEP_US):
        self._rows: dict[int, tuple[float, float, float, Any]] = {}
        self._keep_us = keep_us
        self.t = np.zeros(0, dtype=np.int64)
        self.xy = np.zeros((0, 2))
        self.yaw = np.zeros(0)

    def merge(self, rows) -> None:
        for t, x, y, yaw, raw in rows:
            self._rows[int(t)] = (float(x), float(y), float(yaw), raw)
        if not self._rows:
            return
        newest = max(self._rows)
        for t in [t for t in self._rows if t < newest - self._keep_us]:
            del self._rows[t]
        times = sorted(self._rows)
        self.t = np.array(times, dtype=np.int64)
        self.xy = np.array([self._rows[t][:2] for t in times], dtype=np.float64)
        self.yaw = np.array([self._rows[t][2] for t in times], dtype=np.float64)

    def __len__(self) -> int:
        return len(self.t)

    def raw(self) -> list:
        """The poses as AlpaSim sent them, oldest first (for AlpaSim's own build_ego_history)."""
        return [self._rows[int(t)][3] for t in self.t]

    def pose(self, t_us: int) -> tuple[float, float, float]:
        """(x, y, yaw) at a time: linear inside the track (yaw by its wrapped difference), the nearest pose outside."""
        if not len(self.t):
            raise InputError("no ego pose")
        if t_us <= self.t[0]:
            return float(self.xy[0, 0]), float(self.xy[0, 1]), float(self.yaw[0])
        if t_us >= self.t[-1]:
            return float(self.xy[-1, 0]), float(self.xy[-1, 1]), float(self.yaw[-1])
        i = int(np.searchsorted(self.t, t_us, side="right")) - 1
        f = (t_us - self.t[i]) / (self.t[i + 1] - self.t[i])
        x, y = self.xy[i] + f * (self.xy[i + 1] - self.xy[i])
        return float(x), float(y), wrap(float(self.yaw[i]) + f * wrap(float(self.yaw[i + 1] - self.yaw[i])))


@dataclass
class Kept:
    index: int
    t_us: int
    pose: tuple[float, float, float]


@dataclass
class Held:
    """The last worker answer of a session, as AlpaSim got it."""

    prediction: Any
    t_img_us: int
    last_us: int
    stop: bool


@dataclass
class Session:
    """One rollout as the driver sees it: its seeds follow each other, and its t0 grows."""

    id: int
    last_seed: int
    last_t0_us: int
    track: Track = field(default_factory=Track)
    clip: int = 0
    kept: list[Kept] = field(default_factory=list)  # the kept frames of the current clip
    kept_total: int = 0
    looked: tuple[int, tuple[float, float, float], Any] | None = None  # the newest frame looked at: t, pose, image
    path_m: float = 0.0  # scene metres driven since the last kept frame (offroad)
    reset_store: bool = True  # the worker empties this session's frames at the next call
    held: Held | None = None
    held_calls: int = 0
    speed: tuple[float, float] | None = None  # (recorded, used) real m/s, from the first worker call


class Sessions:
    """The sessions of the driver process. A call continues the session whose last seed is one less and whose last
    t0 is earlier (AlpaSim: seed = session seed + inference count); else it starts a new one."""

    def __init__(self, max_sessions: int = MAX_SESSIONS):
        self._max = max_sessions
        self._sessions: OrderedDict[int, Session] = OrderedDict()
        self._next = 1

    def __len__(self) -> int:
        return len(self._sessions)

    def get(self, seed: int, t0_us: int) -> tuple[Session, bool]:
        """(session, True when it continues a known one). Records the seed and t0 of this call."""
        for s in reversed(self._sessions.values()):
            if seed == s.last_seed + 1 and t0_us > s.last_t0_us:
                self._sessions.move_to_end(s.id)
                s.last_seed, s.last_t0_us = seed, t0_us
                return s, True
        s = Session(self._next, seed, t0_us)
        self._next += 1
        self._sessions[s.id] = s
        while len(self._sessions) > self._max:
            self._sessions.popitem(last=False)
        return s, False


@dataclass
class Decision:
    """What one call does. kind: kept (the newest frame was kept: predict from it), hold (return the held plan),
    transient or refresh (predict from the newest frame, which is not kept; keep holds the frames that the call kept
    before it, else it is the fallback)."""

    kind: str
    new_kept: list[int] = field(default_factory=list)
    keep: list[tuple[int, Any]] = field(default_factory=list)  # (index, image) for the worker to store
    current: int = 0
    current_image: Any = None  # the newest image when it is not kept (the worker does not store it)
    t_img_us: int = 0
    pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    new_session: bool = False


def _keeps(mode: str, s: Session, pose, scale: float, spacing_m: float) -> bool:
    if not s.kept:
        return True
    if mode == "indoor":
        last = s.kept[-1].pose
        moved = math.hypot(pose[0] - last[0], pose[1] - last[1]) / scale
        return moved >= STEP_M - _EPS or abs(wrap(pose[2] - last[2])) >= STEP_RAD - _EPS
    return s.path_m / scale >= spacing_m - _EPS


def _newest(s: Session, mode: str, scale: float) -> tuple[int, str]:
    """(index, kind) of the newest frame looked at when it is not kept. Indoor, the next step (transient) after more
    than 1 cm or 1 degree since the last kept frame, else the last kept index (refresh); offroad always refresh."""
    pose, k = s.looked[1], s.kept[-1]
    if mode == "indoor":
        moved = math.hypot(pose[0] - k.pose[0], pose[1] - k.pose[1]) / scale
        if moved > PARTIAL_M or abs(wrap(pose[2] - k.pose[2])) > PARTIAL_RAD:
            return len(s.kept), "transient"
    return k.index, "refresh"


def decide(
    s: Session,
    frames,
    t0_us: int,
    mode: str,
    scale: float,
    spacing_m: float,
    clip_frames: int,
) -> Decision:
    """Look at the frames that are newer than the last one looked at and not after t0 (each at its planar pose; a
    frame before the first pose is skipped), keep the frames of the mode's rule, and choose what the call does."""
    looked_t = s.looked[0] if s.looked is not None else None
    fresh = sorted(
        (
            (int(t), img)
            for t, img in frames
            if (looked_t is None or int(t) > looked_t) and int(t) <= t0_us and len(s.track) and int(t) >= s.track.t[0]
        ),
        key=lambda f: f[0],
    )
    new_kept: list[int] = []
    keep: list[tuple[int, Any]] = []
    last: Kept | None = None
    for t, img in fresh:
        pose = s.track.pose(t)
        if mode == "offroad" and s.looked is not None:
            prev = s.looked[1]
            s.path_m += math.hypot(pose[0] - prev[0], pose[1] - prev[1])
        if _keeps(mode, s, pose, scale, spacing_m):
            index = len(s.kept)
            if mode == "offroad" and index >= clip_frames:
                # A new clip: its indices restart at 0, the worker empties its frames, the old clip's frames of this
                # call are not sent (no prompt shows them again), so neither new_kept nor kept_total counts them
                s.clip += 1
                s.kept_total -= len(keep)
                s.kept, keep, new_kept, index = [], [], [], 0
                s.reset_store = True
            last = Kept(index, t, pose)
            s.kept.append(last)
            s.kept_total += 1
            s.path_m = 0.0
            new_kept.append(index)
            keep.append((index, img))
        s.looked = (t, pose, img)
    if last is not None:
        if s.looked[0] > last.t_us:
            # A newer frame that is not kept (the first call sees the whole force-GT prefix) is the current frame, so
            # that the plan starts at the newest frame and not up to the prefix's length before t0
            t, pose, img = s.looked
            current, kind = _newest(s, mode, scale)
            d = Decision(kind, new_kept, keep, current, img, t, pose, s.reset_store)
        else:
            d = Decision("kept", new_kept, keep, last.index, None, last.t_us, last.pose, s.reset_store)
        s.reset_store = False
        return d
    h = s.held
    if h is not None and t0_us - h.t_img_us < REPLAN_AFTER_S * 1e6 and t0_us < h.last_us:
        return Decision("hold")
    if s.looked is None or not s.kept:
        raise InputError(f"no camera frame of {CAMERA} at or before t0={t0_us} and no plan to hold")
    t, pose, img = s.looked
    current, kind = _newest(s, mode, scale)
    d = Decision(kind, [], [], current, img, t, pose, s.reset_store)
    s.reset_store = False
    return d


def stalled(s: Session, t0_us: int, scale: float) -> bool:
    """The robot moved less than 1 cm real and turned less than 1 degree in the STALL_S before t0, while the held plan
    was not a stop."""
    if s.held is None or s.held.stop or not len(s.track):
        return False
    a, b = s.track.pose(t0_us - int(STALL_S * 1e6)), s.track.pose(t0_us)
    return math.hypot(b[0] - a[0], b[1] - a[1]) / scale < PARTIAL_M and abs(wrap(b[2] - a[2])) < PARTIAL_RAD


def recorded_speed(track: Track, scale: float, floor_mps: float) -> tuple[float, float]:
    """(path length / time over the track, in real m/s; that speed with the floor)."""
    if len(track) < 2 or track.t[-1] <= track.t[0]:
        return 0.0, float(floor_mps)
    path = float(np.hypot(*np.diff(track.xy, axis=0).T).sum()) / scale
    v = path / ((track.t[-1] - track.t[0]) / 1e6)
    return v, max(v, float(floor_mps))


def odometry_rows(track: Track, t_img_us: int, scale: float) -> np.ndarray:
    """float32 [M, 4] rows [t_s, x_m, y_m, yaw_rad] of the track from t_img - ODOMETRY_S to t_img, with a row at
    exactly t_img: times relative to t_img and positions to the pose at t_img, in real metres. Centring first keeps
    float32 precise; the yaw stays the world yaw."""
    x0, y0, yaw0 = track.pose(t_img_us)
    sel = (track.t >= t_img_us - int(ODOMETRY_S * 1e6)) & (track.t < t_img_us)
    rows = [
        ((t - t_img_us) / 1e6, (x - x0) / scale, (y - y0) / scale, yaw)
        for t, (x, y), yaw in zip(track.t[sel], track.xy[sel], track.yaw[sel])
    ]
    rows.append((0.0, 0.0, 0.0, yaw0))
    return np.array(rows, dtype=np.float32)


def _to_body(points: np.ndarray, pose) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    d = points - np.array(pose[:2])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)


def _to_local(points: np.ndarray, pose) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([pose[0] + c * points[:, 0] - s * points[:, 1], pose[1] + s * points[:, 0] + c * points[:, 1]], 1)


def route_goal(
    route_rig: np.ndarray | None,
    route_pose,
    image_pose,
    scale: float,
    ahead_m: float,
) -> tuple[list[float], str]:
    """The offroad goal point [forward_m, left_m] in the body frame at the frame: the point ahead_m real metres along
    the route from the route point nearest the body ("route"), its last point when the route ends before
    ("route_end"), or ahead_m straight ahead without a route ("straight"). route_rig: the route's waypoints [N, 3] in
    the rig frame at its own time (NaN padded); route_pose: the planar pose at that time."""
    pts = np.zeros((0, 2)) if route_rig is None else np.asarray(route_rig, dtype=np.float64).reshape(-1, 3)[:, :2]
    pts = pts[np.isfinite(pts).all(axis=1)]
    if not len(pts):
        return [float(ahead_m), 0.0], "straight"
    body = _to_body(_to_local(pts, route_pose), image_pose)
    if len(body) == 1:
        return [float(v) / scale for v in body[0]], "route_end"
    a, b = body[:-1], body[1:]
    seg = b - a
    length = np.hypot(seg[:, 0], seg[:, 1])
    f = np.clip(-(a * seg).sum(axis=1) / np.where(length > 0, length**2, 1.0), 0.0, 1.0)
    near = a + f[:, None] * seg
    i = int(np.argmin(np.hypot(near[:, 0], near[:, 1])))
    left = ahead_m * scale - (1.0 - f[i]) * length[i]
    if left <= 0:
        p = near[i] + (ahead_m * scale / length[i]) * seg[i]
        return [float(v) / scale for v in p], "route"
    for j in range(i + 1, len(seg)):
        if left <= length[j]:
            p = a[j] + (left / length[j]) * seg[j]
            return [float(v) / scale for v in p], "route"
        left -= length[j]
    return [float(v) / scale for v in body[-1]], "route_end"


def _rz(psi: float) -> np.ndarray:
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, -s], [s, c]])


def segments(waypoints: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
    """(kind, d, dpsi) of each segment: from waypoint k-1 to k (waypoint 0 at the origin), d in the frame of waypoint
    k-1. kind: stationary, turn or forward (the rule of upstream's adapter.py moving_segments)."""
    out = []
    prev_xy, prev_psi = np.zeros(2), 0.0
    for x, y, psi in np.asarray(waypoints, dtype=np.float64):
        d = _rz(-prev_psi) @ (np.array([x, y]) - prev_xy)
        dpsi = wrap(psi - prev_psi)
        if abs(d[0]) < SEGMENT_X_M and abs(dpsi) < SEGMENT_YAW_RAD:
            kind = "stationary"
        elif abs(d[0]) / STEP_M < abs(dpsi) / STEP_RAD:
            kind = "turn"
        else:
            kind = "forward"
        out.append((kind, d, dpsi))
        prev_xy, prev_psi = np.array([x, y]), float(psi)
    return out


def arc_radius_m(scale: float) -> float:
    """The real radius of a turn: TURN_RADIUS_M, and at least MIN_TURN_RADIUS_SCENE_M in scene metres."""
    return max(TURN_RADIUS_M, MIN_TURN_RADIUS_SCENE_M / scale)


def turns_as_arcs(waypoints: np.ndarray, scale: float) -> dict:
    """An indoor plan without turns on the spot: each turn segment becomes an arc of the segment's angle, and the
    waypoints are rebuilt as a unicycle from the origin. A plan with no turn comes out unchanged; a plan of stationary
    segments only is a stop (every waypoint at the origin). Returns waypoints [8, 3], the segment lengths (real m),
    the arcs, the radius and stop."""
    w = np.asarray(waypoints, dtype=np.float64)
    segs = segments(w)
    radius = arc_radius_m(scale)
    arcs = sum(kind == "turn" for kind, _, _ in segs)
    stop = all(kind == "stationary" for kind, _, _ in segs)
    if stop:
        return {
            "waypoints": np.zeros_like(w),
            "lengths": [0.0] * len(segs),
            "arcs": 0,
            "radius_m": radius,
            "stop": True,
        }
    # A stationary segment keeps its small motion, so its time comes from that motion too: no segment asks for more
    # than the speed
    lengths = [radius * abs(dpsi) if kind == "turn" else float(np.hypot(*d)) for kind, d, dpsi in segs]
    if not arcs:
        return {"waypoints": w.copy(), "lengths": lengths, "arcs": 0, "radius_m": radius, "stop": False}
    out = np.zeros_like(w)
    xy, psi = np.zeros(2), 0.0
    for k, (kind, d, dpsi) in enumerate(segs):
        if kind == "turn":
            d = np.array([radius * math.sin(abs(dpsi)), math.copysign(radius * (1.0 - math.cos(dpsi)), dpsi)])
        xy = xy + _rz(psi) @ d
        psi = psi + dpsi
        out[k] = (xy[0], xy[1], psi)
    return {"waypoints": out, "lengths": lengths, "arcs": int(arcs), "radius_m": radius, "stop": False}


def indoor_dt(lengths: list[float], speed_mps: float) -> list[float]:
    """The time of each indoor segment: its length at the speed, at least MIN_DT_S."""
    return [max(L / speed_mps, MIN_DT_S) for L in lengths]


def stamps_us(t_img_us: int, dt_s: list[float]) -> np.ndarray:
    """The waypoint times: t_img plus the summed segment times, rounded to the microsecond."""
    return (int(t_img_us) + np.round(np.cumsum(dt_s) * 1e6).astype(np.int64)).astype(np.uint64)


def rig_plan(waypoints: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """[x_m, y_m, yaw] in the body frame at the frame -> AlpaSim's rig positions [T, 3] (scene metres, z 0) and
    rotations [T, 3, 3] about z (ModelPrediction.from_planar). FLU, yaw positive to the left, as the rig frame."""
    w = np.asarray(waypoints, dtype=np.float64)
    pos = np.zeros((len(w), 3))
    pos[:, :2] = w[:, :2] * scale
    c, s = np.cos(w[:, 2]), np.sin(w[:, 2])
    rot = np.zeros((len(w), 3, 3))
    rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = c, -s, s, c, 1.0
    return pos, rot


def plan(waypoints: np.ndarray, mode: str, scale: float, t_img_us: int, interval_s: float, speed_mps: float) -> dict:
    """The model's waypoints as AlpaSim's plan: positions, rotations, times, and what the step line logs."""
    w = np.asarray(waypoints, dtype=np.float64)
    if mode == "indoor":
        arcs = turns_as_arcs(w, scale)
        dt = indoor_dt(arcs["lengths"], speed_mps)
        w, info = arcs["waypoints"], {k: arcs[k] for k in ("arcs", "radius_m", "stop")}
    else:
        dt = [float(interval_s)] * len(w)
        info = {"arcs": 0, "radius_m": None, "stop": False}
    pos, rot = rig_plan(w, scale)
    return {"positions": pos, "rotations": rot, "stamps_us": stamps_us(t_img_us, dt), "dt_s": dt, **info}

#!/usr/bin/env python3
"""segmentsai.py — the Segments.ai adapter of external labelling (docs/design/external-labelling.md): a labelling
package (pai labels download) to a Segments.ai dataset, and a Segments.ai release back to a label-exchange file
(pai labels import). Standard library only; it holds only the field mapping and the upload. Run it with python3 -I on
the operator's computer. The API key comes from SEGMENTS_API_KEY or a hidden prompt, never from the command line.

  python3 -I scripts/partner/segmentsai.py upload <package folder> --dataset <owner>/<name>
      [--labels <cuboids.json>] [--yes]
  python3 -I scripts/partner/segmentsai.py convert <release.json> <package folder> [--out <file>]

upload: without --yes the plan (no key, no network): the samples, frames, files and bytes it would send, and the
  package's classes, the names of the dataset's cuboid categories. With --yes
  it reads the dataset's task type (pointcloud-cuboid-sequence, or multisensor-sequence: a Lidar sensor and one image
  sequence sensor per camera slot, "Camera c0" …), sends each PCD and JPEG of package/ to Segments' asset storage
  (POST /assets/, then the upload form that it returns) and adds one sample per package sample, named by its random
  ID. Only package/ goes: batch.json stays with you. A connection reset, a timeout or an HTTP 5xx of the dataset read
  or an asset upload is sent again (RETRY_WAITS_S); the add of a sample never is, so a lost answer adds no second one.
  --labels: the cuboids.json of a pai launch autolabel run on the same sequence. Its boxes become the pre-labels of
  the sample (label status PRELABELED), so people correct boxes instead of drawing them. The boxes are put into the
  package's world frame here, with batch.json, which is read and not sent; no time or ID of the run goes.
convert: the release JSON that you download from the dataset's Releases tab -> a pai-auto/label-exchange/v1 file
  (default: exchange.json beside the release) with the ground-truth labels of the package's samples: per sample its
  status (REVIEWED and VERIFIED: reviewed, LABELED: labelled, …) and per frame its cuboids (position, dimensions,
  yaw, track ID, category name, keyframe). A cuboid that is not level (roll or pitch above TILT_RAD) stops it. Delete
  the release file after: it names the asset URLs.
Exit codes: 0 done (or the plan), 1 a request failed, 2 refused.
"""

from __future__ import annotations

import argparse
import getpass
import importlib.util
import json
import math
import os
import secrets
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
API = "https://api.segments.ai/"
TOOL = "segments.ai"
TASK_TYPES = ("pointcloud-cuboid-sequence", "multisensor-sequence")
LIDAR_SENSOR = "Lidar"
# A new cuboid's base: NCore's rig origin is on the ground
DEFAULT_Z = 0.0
TILT_RAD = 0.05
TIMEOUT = 60
# Retries of a request that is safe to repeat: in a long upload the asset storage can reset a connection.
# socket.timeout is no TimeoutError before Python 3.10
RETRY_WAITS_S = (2, 5, 15, 30)
TRANSIENT = (ConnectionError, TimeoutError, socket.timeout)
JSON_MAX = 64 << 20
LABELSET = "ground-truth"
STATUS = {
    "UNLABELED": "unlabelled",
    "PRELABELED": "in_progress",
    "LABELING_IN_PROGRESS": "in_progress",
    "LABELED": "labelled",
    "REVIEWING_IN_PROGRESS": "labelled",
    "REVIEWED": "reviewed",
    "VERIFIED": "reviewed",
    "REJECTED": "rejected",
    "SKIPPED": "skipped",
}


def _package_module():
    spec = importlib.util.spec_from_file_location("_pai_labelling_package", ROOT / "scripts/labelling/package.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PK = _package_module()


class Refused(Exception):
    pass


# --- the field mapping -----------------------------------------------------------------------------------------------
def _xyz(v) -> dict:
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def _quat(q) -> dict:
    return {"qx": float(q[0]), "qy": float(q[1]), "qz": float(q[2]), "qw": float(q[3])}


def distortion(d: list) -> dict:
    """The package's OpenCV coefficients [k1, k2, p1, p2, k3(, k4, k5, k6)] -> Segments' brown-conrady model (k4-k6:
    Refused, Segments has no rational model)."""
    d = [float(x) for x in d] + [0.0] * (8 - len(d))
    if any(d[5:8]):
        raise Refused("a camera with k4-k6 (the rational model): Segments.ai has brown-conrady and fisheye only")
    return {"model": "brown-conrady", "coefficients": {"k1": d[0], "k2": d[1], "k3": d[4], "p1": d[2], "p2": d[3]}}


def image(slot: str, cal: dict, url: str, col: int) -> dict:
    """One calibrated image of a point cloud frame (OpenCV convention, extrinsics camera -> ego)."""
    K = [[cal["fx"], 0.0, cal["cx"]], [0.0, cal["fy"], cal["cy"]], [0.0, 0.0, 1.0]]
    return {
        "name": slot,
        "url": url,
        "row": 0,
        "col": col,
        "intrinsics": {"intrinsic_matrix": K},
        "extrinsics": {
            "translation": _xyz(cal["T_rig_cam"]["translation"]),
            "rotation": _quat(cal["T_rig_cam"]["rotation_xyzw"]),
        },
        "distortion": distortion(cal["distortion"]),
        "camera_convention": "OpenCV",
    }


def sample_attributes(package: dict, sample: dict, urls: dict, task_type: str) -> dict:
    """The attributes of one Segments sample of a package sample; urls: {package file: asset URL}."""
    frames = []
    for f in sample["frames"]:
        shots = [
            image(c["slot"], package["cameras"][c["slot"]], urls[c["file"]], n) for n, c in enumerate(f["cameras"])
        ]
        frames.append(
            {
                "pcd": {"url": urls[f["lidar"]["file"]], "type": "pcd"},
                "name": f"frame_{f['index']:06d}",
                "timestamp": f["t_ns"],
                "ego_pose": {
                    "position": _xyz(f["ego_pose"]["translation"]),
                    "heading": _quat(f["ego_pose"]["rotation_xyzw"]),
                },
                "images": shots,
                "default_z": DEFAULT_Z,
            }
        )
    if task_type == "pointcloud-cuboid-sequence":
        return {"frames": frames}
    sensors = [{"name": LIDAR_SENSOR, "task_type": "pointcloud-cuboid-sequence", "attributes": {"frames": frames}}]
    for slot in sorted(package["cameras"]):
        shots = [next((c for c in f["cameras"] if c["slot"] == slot), None) for f in sample["frames"]]
        if None in shots:  # an image sequence has an image in every frame
            continue
        rows = [
            {"image": {"url": urls[c["file"]]}, "name": f"frame_{f['index']:06d}", "timestamp": f["t_ns"]}
            for c, f in zip(shots, sample["frames"])
        ]
        sensors.append({"name": f"Camera {slot}", "task_type": "image-vector-sequence", "attributes": {"frames": rows}})
    return {"sensors": sensors}


def prelabels(observations: dict, package: dict, batch: dict, categories: dict) -> tuple[dict, dict]:
    """The boxes of an auto-label run (cuboids.json: rig frame, at the lidar frames' end times) in the package's world
    frame -> ({sample: the frames of a cuboid sequence label}, counts). categories: {class: category ID} of the
    dataset. A box of a frame that the package does not hold is left out."""
    obs = observations.get("cuboid_track_observations") if isinstance(observations, dict) else None
    if not isinstance(obs, list) or not obs:
        raise Refused("--labels: no cuboid_track_observations (the cuboids.json of a pai launch autolabel run)")
    if any(o.get("reference_frame_id") != "rig" for o in obs):
        raise Refused("--labels: a box is not in the rig frame")
    classes = {str(o["class_id"]) for o in obs}
    if unknown := sorted(classes - set(package["classes"])):
        raise Refused(f"--labels: the package has no class {', '.join(unknown)[:200]}")
    if missing := sorted(classes - set(categories)):
        raise Refused(f"the dataset has no category {', '.join(missing)}: add it in Segments.ai (Settings, Labeling)")
    at: dict[int, list] = {}
    for o in obs:
        at.setdefault(int(o["timestamp_us"]), []).append(o)
    origin, tracks, out, boxes = batch["origin_world"], {}, {}, 0
    for s in batch["samples"]:
        rows = []
        for f in s["frames"]:
            T, rows_f = f["T_world_rig"], []
            for o in at.get(int(f["timestamp_us"]), ()):
                p, dim = o["bbox3"]["centroid"], o["bbox3"]["dim"]
                c = [sum(T[i][j] * p[j] for j in range(3)) + T[i][3] - origin[i] for i in range(3)]
                yaw = PK.wrap(float(o["bbox3"]["rot"][2]) + math.atan2(T[1][0], T[0][0]))
                boxes += 1
                rows_f.append(
                    {
                        "id": len(rows_f) + 1,
                        "track_id": tracks.setdefault(str(o["track_id"]), len(tracks) + 1),
                        "category_id": categories[str(o["class_id"])],
                        "type": "cuboid",
                        "position": _xyz(c),
                        "dimensions": _xyz(dim),
                        "yaw": yaw,
                        "is_keyframe": True,
                    }
                )
            rows.append({"annotations": rows_f})
        out[s["sample"]] = rows
    if not boxes:
        raise Refused("--labels: no box is at the time of a frame of the package (another sequence?)")
    return out, {"boxes": boxes, "tracks": len(tracks), "of": len(obs)}


def label_attributes(frames: list, task_type: str) -> dict:
    """The attributes of a label from prelabels' frames, in the form of the dataset's task type."""
    if task_type == "pointcloud-cuboid-sequence":
        return {"format_version": "0.2", "frames": frames}
    return {
        "sensors": [
            {
                "name": LIDAR_SENSOR,
                "task_type": "pointcloud-cuboid-sequence",
                "attributes": {"format_version": "0.2", "frames": frames},
            }
        ]
    }


def _tilt(q: dict) -> float:
    """The angle between a cuboid's z axis and the world's z axis, of its rotation quaternion."""
    x, y = float(q.get("qx", 0)), float(q.get("qy", 0))
    n = math.sqrt(sum(float(q.get(k, 0)) ** 2 for k in ("qx", "qy", "qz", "qw"))) or 1.0
    return math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y) / (n * n))))


def _cuboid_frames(attributes: dict) -> list | None:
    """The frames of the point cloud cuboid sequence of a label: a multi-sensor label's lidar sensor, else the label."""
    if "sensors" in attributes:
        for s in attributes["sensors"] or ():
            if isinstance(s, dict) and s.get("task_type", "pointcloud-cuboid-sequence") == "pointcloud-cuboid-sequence":
                a = s.get("attributes")
                if isinstance(a, dict) and isinstance(a.get("frames"), list):
                    return a["frames"]
        return None
    return attributes.get("frames") if isinstance(attributes.get("frames"), list) else None


def convert(release: dict, package: dict) -> dict:
    """A release JSON -> the label-exchange file of the package's samples in it."""
    ds = release.get("dataset") if isinstance(release.get("dataset"), dict) else {}
    cats = {
        int(c["id"]): str(c.get("name"))
        for c in ((ds.get("task_attributes") or {}).get("categories") or [])
        if isinstance(c, dict) and isinstance(c.get("id"), int)
    }
    samples = ds.get("samples") if isinstance(ds.get("samples"), list) else release.get("samples") or []
    frames_of = {s["sample"]: len(s["frames"]) for s in package["samples"]}
    out = []
    for s in samples:
        sid = s.get("name") if isinstance(s, dict) else None
        if sid not in frames_of:
            continue  # another sample of the dataset
        label = ((s.get("labels") or {}).get("ground-truth")) or {}
        status = STATUS.get(str(label.get("label_status") or "UNLABELED"))
        if status is None:
            raise Refused(f"sample {sid}: label status {str(label.get('label_status'))[:40]!r}")
        attrs = label.get("attributes") if isinstance(label.get("attributes"), dict) else {}
        frames = _cuboid_frames(attrs) if attrs else [{} for _ in range(frames_of[sid])]
        if frames is None or len(frames) != frames_of[sid]:
            raise Refused(f"sample {sid}: {len(frames or [])} cuboid frames, the package has {frames_of[sid]}")
        rows = []
        for k, fr in enumerate(frames):
            boxes = []
            for an in (fr.get("annotations") if isinstance(fr, dict) else None) or ():
                if not isinstance(an, dict) or an.get("type") != "cuboid":
                    continue
                if isinstance(an.get("rotation"), dict) and _tilt(an["rotation"]) > TILT_RAD:
                    raise Refused(f"sample {sid} frame {k} track {an.get('track_id')}: the cuboid is not level")
                cid = an.get("category_id")
                boxes.append(
                    {
                        "track": str(an.get("track_id")),
                        "class": cats.get(cid, f"category-{cid}"),
                        "center": [float(an["position"][a]) for a in "xyz"],
                        "size": [float(an["dimensions"][a]) for a in "xyz"],  # x length, y width, z height
                        "yaw": float(an["yaw"]),
                        "keyframe": bool(an.get("is_keyframe", True)),
                    }
                )
            rows.append({"index": k, "boxes": boxes})
        out.append({"sample": sid, "status": status, "frames": rows})
    doc = {
        "schema": PK.EXCHANGE_SCHEMA,
        "package": package["package"],
        "tool": {"name": TOOL, "release": str(release.get("name") or "")[:64]},
        "samples": out,
    }
    errors = PK.exchange_errors(doc, package)
    if errors:
        raise Refused(*errors)
    return doc


# --- the API ---------------------------------------------------------------------------------------------------------
def _https_opener() -> urllib.request.OpenerDirector:
    """urlopen's handlers for https only, with the certificate and host name checked: UnknownHandler refuses a URL of
    another scheme. No redirect handler: urllib sends the Authorization header on to a redirect's host, so a redirect
    is an error and the key goes only to API."""
    opener = urllib.request.OpenerDirector()
    for h in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(h)
    return opener


class Client:
    """The few REST calls of the upload. open: a urllib opener's open, sleep: time.sleep (tests pass fakes)."""

    def __init__(self, key: str, open=None, sleep=time.sleep):
        self._key, self._open, self._sleep = key, open or _https_opener().open, sleep

    def _send(self, req: urllib.request.Request, retry: bool = False) -> bytes:
        """One request. retry (only for a request that is safe to repeat): a connection reset, a timeout or an HTTP
        5xx sends it again after each wait of RETRY_WAITS_S; any other error, or the last one, is raised."""
        for wait in (*RETRY_WAITS_S, None) if retry else (None,):
            try:
                with self._open(req, timeout=TIMEOUT) as r:
                    return r.read(JSON_MAX + 1)
            except urllib.error.HTTPError as e:  # before URLError, its base class
                if wait is None or e.code < 500:
                    raise
                why = f"HTTP {e.code}"
            except (urllib.error.URLError, *TRANSIENT) as e:
                reason = getattr(e, "reason", e)
                if wait is None or not isinstance(reason, TRANSIENT):
                    raise
                why = type(reason).__name__
            print(f"  {why} from {req.host}: again in {wait} s", file=sys.stderr)
            self._sleep(wait)

    def _call(self, method: str, path: str, body: dict | None = None, retry: bool = False):
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Authorization": f"APIKey {self._key}", "Content-Type": "application/json"}
        got = self._send(urllib.request.Request(API + path, data=data, headers=headers, method=method), retry)
        return json.loads(got) if got else None

    def dataset(self, dataset: str) -> tuple[str, dict]:
        """(the dataset's task type, {category name: ID})."""
        d = self._call("GET", f"datasets/{dataset}/", retry=True) or {}
        cats = (d.get("task_attributes") or {}).get("categories") or []
        return str(d.get("task_type")), {str(c.get("name")): c.get("id") for c in cats if isinstance(c, dict)}

    def upload_asset(self, name: str, data: bytes) -> str:
        """The file in Segments' asset storage -> its URL: POST /assets/, then the presigned form POST it returns.
        Both are sent again on a transient error: a lost answer of POST /assets/ leaves only an unused asset, and the
        form writes the same object again."""
        r = self._call("POST", "assets/", {"filename": name}, retry=True)
        form = r["presignedPostFields"]
        if not str(form.get("url", "")).startswith("https://"):
            raise Refused("the asset upload form is not https")
        b = secrets.token_hex(16)
        parts = [
            f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
            for k, v in (form.get("fields") or {}).items()
        ]
        head = f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
        parts.append((head + "Content-Type: application/octet-stream\r\n\r\n").encode() + data + b"\r\n")
        body = b"".join(parts) + f"--{b}--\r\n".encode()
        headers = {"Content-Type": f"multipart/form-data; boundary={b}"}
        self._send(urllib.request.Request(form["url"], data=body, headers=headers, method="POST"), retry=True)
        return str(r["url"])

    def add_sample(self, dataset: str, name: str, attributes: dict) -> dict:
        """Sent once: when its answer is lost, a new try would add the sample a second time."""
        return self._call("POST", f"datasets/{dataset}/samples/", {"name": name, "attributes": attributes})

    def add_label(self, uuid: str, attributes: dict) -> None:
        """The pre-labels of a sample. A PUT writes the same label again, so it is safe to repeat."""
        body = {"label_status": "PRELABELED", "attributes": attributes}
        self._call("PUT", f"labels/{uuid}/{LABELSET}/", body, retry=True)


# --- the commands ----------------------------------------------------------------------------------------------------
def _package(folder: str) -> dict:
    root = Path(folder) / PK.PACKAGE_DIR
    package = PK.read_json(root / PK.PACKAGE_JSON)
    errors = PK.package_errors(package)
    if errors:
        raise Refused(*errors)
    for rel, want in sorted(package["files"].items()):
        p = root / rel
        if p.is_symlink() or not p.is_file() or PK.file_sha256(p) != want:
            raise Refused(f"{rel}: missing, or not the sha256 of package.json")
    return package


def cmd_upload(a, client=None) -> int:
    package = _package(a.package)
    root = Path(a.package) / PK.PACKAGE_DIR
    size = sum((root / rel).stat().st_size for rel in package["files"])
    frames = sum(len(s["frames"]) for s in package["samples"])
    print(
        f"package  {package['package']}: {len(package['samples'])} sample(s), {frames} frames, cameras "
        f"{', '.join(sorted(package['cameras'])) or 'none'}"
    )
    # labels import refuses a box of a class outside the package's
    print(f"classes  {', '.join(package.get('classes') or [])}: the names of the dataset's cuboid categories")
    print(
        f"send     {len(package['files'])} files, {size / 1e6:.1f} MB to Segments.ai's asset storage, then the samples to {a.dataset}"
    )
    found = batch = None
    if a.labels:
        found, batch = PK.read_json(Path(a.labels)), PK.load_package(Path(a.package))[1]
        _, n = prelabels(found, package, batch, {c: 0 for c in package["classes"]})
        print(
            f"labels   {n['boxes']} boxes of {n['tracks']} tracks as pre-labels ({n['of']} in the file: the others are "
            "between the package's frames)"
        )
    for cal in package["cameras"].values():
        distortion(cal["distortion"])  # a camera that Segments cannot model stops the plan, not the upload
    if not a.yes:
        print("plan only: add --yes to upload (the key comes from SEGMENTS_API_KEY or a hidden prompt)")
        return 0
    if client is None:
        client = Client(os.environ.get("SEGMENTS_API_KEY") or getpass.getpass("Segments.ai API key (hidden): "))
    task, categories = client.dataset(a.dataset)
    if task not in TASK_TYPES:
        raise Refused(f"dataset {a.dataset}: task type {task[:40]!r}, not {' or '.join(TASK_TYPES)}")
    labels = prelabels(found, package, batch, categories)[0] if a.labels else {}  # before anything is sent
    if other := sorted(set(categories) - set(package["classes"])):
        print(
            f"WARNING: labels import refuses a box of the dataset's categories {', '.join(other)}: rename or remove them"
        )
    urls = {}
    for n, rel in enumerate(sorted(package["files"]), 1):
        urls[rel] = client.upload_asset(Path(rel).name, (root / rel).read_bytes())
        if n % 20 == 0 or n == len(package["files"]):
            print(f"  {n}/{len(package['files'])} files")
    for s in package["samples"]:
        got = client.add_sample(a.dataset, s["sample"], sample_attributes(package, s, urls, task))
        uuid = str((got or {}).get("uuid"))
        print(f"sample   {s['sample']} added ({task}, uuid {uuid})")
        if s["sample"] in labels:
            client.add_label(uuid, label_attributes(labels[s["sample"]], task))
            print(f"labels   {sum(len(f['annotations']) for f in labels[s['sample']])} boxes added as pre-labels")
    return 0


def cmd_convert(a) -> int:
    package = _package(a.package)
    release = PK.read_json(Path(a.release))
    if not isinstance(release, dict):
        raise Refused(f"{a.release}: not a release JSON")
    doc = convert(release, package)
    wrong = {}  # (track, class) -> the first frame that has it
    for s in doc["samples"]:
        for f in s["frames"]:
            for b in f["boxes"]:
                if b["class"] not in package["classes"]:
                    wrong.setdefault((b["track"], b["class"]), f["index"])
    if wrong:
        where = ", ".join(f"track {t} is {c!r} from frame_{k:06d}" for (t, c), k in list(wrong.items())[:10])
        raise Refused(f"{where}: give it a class of {', '.join(package['classes'])}, then make a new release")
    out = Path(a.out) if a.out else Path(a.release).with_name("exchange.json")
    out.write_bytes(PK.dumps(doc))
    for s in doc["samples"]:
        boxes = sum(len(f["boxes"]) for f in s["frames"])
        print(f"sample   {s['sample']}: {s['status']}, {boxes} boxes on {len(s['frames'])} frames")
    missing = {s["sample"] for s in package["samples"]} - {s["sample"] for s in doc["samples"]}
    if missing:
        print(f"not in the release: {', '.join(sorted(missing))}")
    print(f"wrote {out}")
    print(f"delete {a.release} now: it names the asset URLs of the package")
    return 0


def main(argv=None, client=None) -> int:
    # allow_abbrev=False: only the whole --yes starts an upload (the agent guard matches that word)
    ap = argparse.ArgumentParser(prog="segmentsai.py", description=__doc__.split("\n", 1)[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("upload", help="a labelling package to a Segments.ai dataset", allow_abbrev=False)
    up.add_argument("package", help="the folder of pai labels download")
    up.add_argument("--dataset", required=True, help="<owner>/<name>")
    up.add_argument("--labels", help="the cuboids.json of an auto-label run on this sequence: its boxes as pre-labels")
    up.add_argument("--yes", action="store_true", help="upload (without it: the plan)")
    cv = sub.add_parser("convert", help="a Segments.ai release JSON to a label-exchange file")
    cv.add_argument("release")
    cv.add_argument("package", help="the folder of pai labels download")
    cv.add_argument("--out", help="the exchange file [default: exchange.json beside the release]")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "upload":
            if not (
                a.dataset.count("/") == 1
                and all(p and p.replace("-", "").replace("_", "").isalnum() for p in a.dataset.split("/"))
            ):
                raise Refused(f"--dataset {a.dataset[:80]!r}: <owner>/<name>")
            return cmd_upload(a, client)
        return cmd_convert(a)
    except (Refused, PK.Refused) as r:
        for why in r.args:
            print(f"refused: {why}", file=sys.stderr)
        return 2
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as e:
        print(f"ERROR: {type(e).__name__}: {str(getattr(e, 'reason', e))[:300]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

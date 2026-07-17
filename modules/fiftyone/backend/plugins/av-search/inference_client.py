"""
inference_client.py — CenterPoint V3 inference client for FiftyOne auto-labelling.

Reads PCD files from the CVAT export directory and calls the CenterPoint
serving API to get 3D cuboid predictions.

The serving API URL is resolved at runtime via invocation_client.get_param()
from SSM parameter /idp/autolabelling/endpoint. This parameter is written
at runtime by the autolabelling EC2 instance (NOT by CDK), so it must use
runtime SSM resolution — never SSMRegistry.get() which is deploy-time only.
"""
from __future__ import annotations

import io
import json
import logging
import os
import struct
from pathlib import Path

import boto3
import numpy as np

try:
    from .invocation_client import get_param, ParamNotFoundError, _safe_urlopen
except ImportError:
    from invocation_client import get_param, ParamNotFoundError, _safe_urlopen

logger = logging.getLogger(__name__)

# ── Class mapping: CenterPoint NuScenes → CVAT labels ────────────────────────
# Must match CVAT_LABELS in ncore_cvat_export.py
CENTERPOINT_TO_CVAT: dict[str, str] = {
    "car":                  "Car",
    "truck":                "Truck",
    "bus":                  "Bus",
    "pedestrian":           "Pedestrian",
    "bicycle":              "Cyclist",
    "construction_vehicle": "Misc",
    "trailer":              "Misc",
    "barrier":              "Misc",
    "motorcycle":           "Cyclist",
    "traffic_cone":         "Misc",
}

# Runtime SSM path for autolabelling endpoint — written by EC2, not CDK
AUTOLABEL_ENDPOINT_SSM = "/idp/autolabelling/endpoint"


def get_serving_url() -> str | None:
    """Read serving API URL from SSM. Returns None if not deployed."""
    try:
        url = get_param(AUTOLABEL_ENDPOINT_SSM)
        return url.rstrip("/")
    except (ParamNotFoundError, Exception):
        return None


def is_serving_available() -> bool:
    """Check if the serving stack is deployed and the API is reachable."""
    url = get_serving_url()
    if not url:
        return False
    try:
        import urllib.request
        req = urllib.request.Request(f"{url}/health", method="GET")
        # In-VPC serving endpoint is plain http (see /idp/autolabelling/endpoint); allow
        # http+https but reject file:/ftp:/custom schemes via the allowlist (ARCC BSC12 SSRF).
        resp = _safe_urlopen(req, allowed=("https", "http"), timeout=5)
        data = json.loads(resp.read())
        return data.get("status") == "ok"
    except Exception:
        return False


def read_pcd_points(pcd_path: str | Path) -> np.ndarray:
    """Read a PCD file (ASCII or binary) → numpy [N, 4+] float32.

    Returns at least [x, y, z, intensity]. Pads with zeros if fewer fields.
    """
    path = Path(pcd_path)
    with open(path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline().decode("utf-8", errors="replace").strip()
            header_lines.append(line)
            if line.startswith("DATA"):
                break

        # Parse header
        n_points = 0
        n_fields = 0
        data_format = "ascii"
        field_sizes = []
        for line in header_lines:
            if line.startswith("POINTS"):
                n_points = int(line.split()[1])
            elif line.startswith("FIELDS"):
                n_fields = len(line.split()) - 1
            elif line.startswith("SIZE"):
                field_sizes = [int(x) for x in line.split()[1:]]
            elif line.startswith("DATA"):
                data_format = line.split()[1].lower()

        if n_points == 0:
            return np.zeros((0, 4), dtype=np.float32)

        if data_format == "binary":
            row_bytes = sum(field_sizes) if field_sizes else n_fields * 4
            raw = f.read(n_points * row_bytes)
            points = np.frombuffer(raw, dtype=np.float32).reshape(n_points, -1)
        else:
            # ASCII
            data = f.read().decode("utf-8", errors="replace")
            points = np.loadtxt(io.StringIO(data), dtype=np.float32)
            if points.ndim == 1:
                points = points.reshape(1, -1)

    # Ensure at least 4 columns
    if points.shape[1] < 4:
        pad = np.zeros((len(points), 4 - points.shape[1]), dtype=np.float32)
        points = np.hstack([points, pad])

    return points[:, :4]  # x, y, z, intensity


def predict_frame(
    pcd_path: str | Path,
    api_url: str,
    score_threshold: float = 0.3,
) -> list[dict]:
    """Run CenterPoint inference on a single PCD file.

    Args:
        pcd_path: Path to .pcd file (from ncore_cvat_export.py output)
        api_url: Base URL of serving API (e.g. http://10.0.1.5:8080)
        score_threshold: Minimum confidence for predictions

    Returns:
        List of cuboid dicts: [{x, y, z, l, w, h, rz, class, score}]
    """
    import urllib.request
    import tempfile

    points = read_pcd_points(pcd_path)
    if len(points) == 0:
        return []

    # Pad to 5 columns (add timestamp=0)
    points_5 = np.hstack([points, np.zeros((len(points), 1), dtype=np.float32)])

    # Save as .npy for file upload (faster than JSON)
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as tmp:
        np.save(tmp, points_5)
        tmp_path = tmp.name

    try:
        # Build multipart form data
        boundary = "----AutoLabelBoundary"
        with open(tmp_path, "rb") as f:
            file_data = f.read()

        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="frame.npy"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n"
        ).encode() + file_data + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="score_threshold"\r\n\r\n'
            f"{score_threshold}\r\n"
            f"--{boundary}--\r\n"
        ).encode()

        req = urllib.request.Request(
            f"{api_url}/predict/file",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        # In-VPC serving endpoint is plain http (api_url e.g. http://10.0.1.5:8080); allow
        # http+https but reject file:/ftp:/custom schemes via the allowlist (ARCC BSC12 SSRF).
        resp = _safe_urlopen(req, allowed=("https", "http"), timeout=30)
        result = json.loads(resp.read())
    finally:
        os.unlink(tmp_path)

    # Convert API response to cuboid dicts
    cuboids = []
    for det in result.get("detections", []):
        box = det["box"]  # [x, y, z, dx, dy, dz, heading, vx, vy]
        cvat_class = CENTERPOINT_TO_CVAT.get(det["class_name"], "Misc")
        cuboids.append({
            "x": box[0],
            "y": box[1],
            "z": box[2],
            "l": box[3],  # dx = length
            "w": box[4],  # dy = width
            "h": box[5],  # dz = height
            "rz": box[6],  # heading
            "class": cvat_class,
            "score": det["score"],
        })

    return cuboids


def run_autolabel(
    pcd_dir: str | Path,
    api_url: str,
    score_threshold: float = 0.3,
) -> dict[str, list[tuple[int, dict]]]:
    """Run CenterPoint inference on all PCD files in a directory.

    Args:
        pcd_dir: Directory containing 000000.pcd, 000001.pcd, ...
        api_url: Base URL of serving API
        score_threshold: Minimum confidence

    Returns:
        cuboid_tracks: {track_id: [(frame_idx, cuboid_dict)]}
        Track IDs are synthetic: "cp_<frame>_<det_idx>" (no temporal tracking).
    """
    pcd_dir = Path(pcd_dir)
    pcd_files = sorted(pcd_dir.glob("*.pcd"))

    if not pcd_files:
        logger.warning("No PCD files found in %s", pcd_dir)
        return {}

    logger.info("Auto-labelling %d frames from %s", len(pcd_files), pcd_dir)

    # Per-frame predictions → synthetic tracks (one track per detection)
    tracks: dict[str, list[tuple[int, dict]]] = {}
    total_dets = 0

    for frame_idx, pcd_path in enumerate(pcd_files):
        try:
            cuboids = predict_frame(pcd_path, api_url, score_threshold)
        except Exception as e:
            logger.warning("Frame %d inference failed: %s", frame_idx, e)
            continue

        for det_idx, cub in enumerate(cuboids):
            track_id = f"cp_{frame_idx:04d}_{det_idx:02d}"
            tracks[track_id] = [(frame_idx, cub)]
            total_dets += 1

        if frame_idx % 50 == 0:
            logger.info("  Frame %d/%d: %d detections", frame_idx, len(pcd_files), len(cuboids))

    logger.info("Auto-label complete: %d detections across %d frames", total_dets, len(pcd_files))
    return tracks

"""Scene discovery: list local USDZs, extract metadata, list assets per scene."""

from __future__ import annotations

import json as _json
import logging
import math
import os
import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import boto3
import yaml
from botocore.exceptions import ClientError

from .alpasim_runner import _resolve_region

log = logging.getLogger(__name__)

USDZ_DIR = Path.home() / "alpasim" / "data" / "nre-artifacts" / "all-usdzs"
EXTERNAL_ASSETS_DIR = USDZ_DIR / "external_assets"
VIEWERS_DIR = Path.home() / "alpasim-viewers"

# Region resolution: delegate to alpasim_runner._resolve_region to keep both
# services behaving identically (env > boto3 default chain > us-east-2 fallback).
REGION = _resolve_region()
INPUT_BUCKET = os.environ["INPUT_BUCKET"]
# Optional cross-workload bucket; empty means not configured. Callers MUST check before use.
COSMOS_CURATE_BUCKET = os.environ.get("COSMOS_CURATE_BUCKET") or ""

# Cache for parsed metadata.yaml per scene
_metadata_cache: dict[str, dict | None] = {}

# Cache for displacement data from sequence_tracks.json per scene
# Maps scene_id -> {track_id_str: displacement_m}
_displacement_cache: dict[str, dict[str, float] | None] = {}

DISPLACEMENT_THRESHOLD_M = 1.0


@dataclass
class AssetInfo:
    track_id: str
    scene_id: str
    ply_files: list[str] = field(default_factory=list)
    class_label: str = ""
    dimensions_m: dict | None = None  # {length, width, height}
    swappable: bool = True
    displacement_m: float | None = None


@dataclass
class SceneInfo:
    scene_id: str
    usdz_path: str
    size_bytes: int
    track_count: int = 0
    assets: list[AssetInfo] = field(default_factory=list)


def list_scenes() -> list[SceneInfo]:
    """List all local USDZ files and return basic metadata."""
    scenes: list[SceneInfo] = []
    if not USDZ_DIR.is_dir():
        return scenes

    for usdz_path in sorted(USDZ_DIR.glob("*.usdz")):
        scene_id = usdz_path.stem
        stat = usdz_path.stat()
        track_count = _count_tracks_in_usdz(usdz_path)
        scenes.append(SceneInfo(
            scene_id=scene_id,
            usdz_path=str(usdz_path),
            size_bytes=stat.st_size,
            track_count=track_count,
        ))
    return scenes


def get_scene_meta(scene_id: str) -> SceneInfo | None:
    """Get metadata for a single scene."""
    usdz_path = USDZ_DIR / f"{scene_id}.usdz"
    if not usdz_path.is_file():
        return None
    stat = usdz_path.stat()
    track_count = _count_tracks_in_usdz(usdz_path)
    return SceneInfo(
        scene_id=scene_id,
        usdz_path=str(usdz_path),
        size_bytes=stat.st_size,
        track_count=track_count,
    )


def list_assets(scene_id: str) -> list[AssetInfo]:
    """List assets for a scene, enriched with metadata.yaml from S3 when available."""
    assets: list[AssetInfo] = []

    # Try full scene_id first, then first 12 chars (short id)
    candidates = [scene_id, scene_id[:12]]
    asset_dir = None
    for candidate in candidates:
        test_dir = EXTERNAL_ASSETS_DIR / candidate
        if test_dir.is_dir():
            asset_dir = test_dir
            break

    # Also try extracting from the USDZ if no external_assets dir
    if asset_dir is None:
        asset_dir = _try_extract_assets(scene_id)

    if asset_dir is None or not asset_dir.is_dir():
        return assets

    # Try to enrich with metadata.yaml from S3
    meta_assets = _fetch_metadata_yaml(scene_id)

    for track_dir in sorted(asset_dir.iterdir()):
        if not track_dir.is_dir():
            continue
        track_id = track_dir.name
        ply_files = [f.name for f in track_dir.glob("*.ply")]

        # Check metadata.yaml for this track
        class_label = ""
        dimensions = None
        if meta_assets and track_id in meta_assets:
            entry = meta_assets[track_id]
            class_label = entry.get("label_class", "")
            dims = entry.get("cuboids_dims")
            if dims and len(dims) >= 3:
                dimensions = {
                    "length": round(dims[0], 2),
                    "width": round(dims[1], 2),
                    "height": round(dims[2], 2),
                }
            # Count PLY files from metadata if local dir is empty
            if not ply_files and entry.get("ply_file"):
                ply_files = [entry["ply_file"].split("/")[-1]]

        # Fallback to filesystem-based inference
        if not class_label:
            class_label = _infer_class_label(track_dir)

        # Look up displacement for swappable flag
        displacements = _load_displacement_data(scene_id)
        displacement = displacements.get(track_id) if displacements else None
        swappable = True
        if displacement is not None and displacement < DISPLACEMENT_THRESHOLD_M:
            swappable = False

        assets.append(AssetInfo(
            track_id=track_id,
            scene_id=scene_id,
            ply_files=ply_files,
            class_label=class_label,
            dimensions_m=dimensions,
            swappable=swappable,
            displacement_m=round(displacement, 3) if displacement is not None else None,
        ))

    return assets


def get_preview_video_stream(scene_id: str):
    """Stream the scene preview video from S3.

    Checks INPUT_BUCKET for gt-video/video.mp4 (copied there by sync).
    Returns (stream_iterator, content_length) or (None, 0) if not found.
    """
    try:
        s3 = boto3.client("s3", region_name=REGION,
                          endpoint_url=f"https://s3.{REGION}.amazonaws.com")

        clip_uuid = scene_id[4:] if scene_id.startswith("pai_") else scene_id

        candidates = [
            (INPUT_BUCKET, f"{scene_id}/gt-video/video.mp4"),
            (INPUT_BUCKET, f"{scene_id}/fiftyone/video.mp4"),
        ]

        for bucket, k in candidates:
            try:
                resp = s3.get_object(Bucket=bucket, Key=k)
                return resp["Body"].iter_chunks(1024 * 64), resp["ContentLength"]
            except ClientError:
                continue
    except Exception:
        log.exception("Failed to stream preview for %s", scene_id)
    return None, 0


def get_preview_url(scene_id: str) -> str | None:
    """Check if a preview video exists for the scene (returns URL path or None)."""
    try:
        s3 = boto3.client("s3", region_name=REGION,
                          endpoint_url=f"https://s3.{REGION}.amazonaws.com")

        for key in [
            f"{scene_id}/gt-video/video.mp4",
            f"{scene_id}/fiftyone/video.mp4",
        ]:
            try:
                s3.head_object(Bucket=INPUT_BUCKET, Key=key)
                return f"/api/scenes/{scene_id}/preview.mp4"
            except Exception:
                continue
    except Exception:
        pass
    return None


def _load_displacement_data(scene_id: str) -> dict[str, float] | None:
    """Parse sequence_tracks.json from the USDZ and compute end-to-end displacement per track.

    Returns a dict mapping track_id (str) -> displacement in meters, or None on failure.
    Results are cached per scene_id.
    """
    if scene_id in _displacement_cache:
        return _displacement_cache[scene_id]

    usdz_path = USDZ_DIR / f"{scene_id}.usdz"
    if not usdz_path.is_file():
        _displacement_cache[scene_id] = None
        return None

    try:
        with zipfile.ZipFile(usdz_path, "r") as zf:
            # Find sequence_tracks.json inside the zip
            target = None
            for name in zf.namelist():
                if name.endswith("sequence_tracks.json"):
                    target = name
                    break
            if target is None:
                _displacement_cache[scene_id] = None
                return None

            data = _json.loads(zf.read(target))

        result: dict[str, float] = {}
        # Structure: {chunk_id: {tracks_data: {tracks_id: [...], tracks_poses: [...]}}}
        for _chunk_id, chunk in data.items():
            tracks_data = chunk.get("tracks_data", {})
            tracks_id = tracks_data.get("tracks_id", [])
            tracks_poses = tracks_data.get("tracks_poses", [])
            for i, tid in enumerate(tracks_id):
                if i >= len(tracks_poses):
                    break
                poses = tracks_poses[i]
                if not poses or len(poses) < 2:
                    result[str(tid)] = 0.0
                    continue
                first = poses[0]
                last = poses[-1]
                dx = last[0] - first[0]
                dy = last[1] - first[1]
                dz = last[2] - first[2]
                result[str(tid)] = math.sqrt(dx * dx + dy * dy + dz * dz)

        _displacement_cache[scene_id] = result
        return result
    except (zipfile.BadZipFile, OSError, KeyError, ValueError):
        log.exception("Failed to load displacement data for %s", scene_id)
        _displacement_cache[scene_id] = None
        return None


def _count_tracks_in_usdz(usdz_path: Path) -> int:
    """Count track directories inside a USDZ (which is a zip archive)."""
    try:
        with zipfile.ZipFile(usdz_path, "r") as zf:
            # Look for external_assets/<track_id>/ patterns
            track_ids = set()
            for name in zf.namelist():
                parts = name.split("/")
                # Pattern: */external_assets/<track_id>/...
                for i, part in enumerate(parts):
                    if part == "external_assets" and i + 1 < len(parts) and parts[i + 1]:
                        track_ids.add(parts[i + 1])
                        break
            return len(track_ids)
    except (zipfile.BadZipFile, OSError):
        return 0


def _try_extract_assets(scene_id: str) -> Path | None:
    """Try to find assets by looking inside the USDZ zip."""
    usdz_path = USDZ_DIR / f"{scene_id}.usdz"
    if not usdz_path.is_file():
        return None

    # Check if we already extracted
    extract_dir = EXTERNAL_ASSETS_DIR / scene_id
    if extract_dir.is_dir():
        return extract_dir

    try:
        with zipfile.ZipFile(usdz_path, "r") as zf:
            asset_members = [n for n in zf.namelist() if "external_assets/" in n]
            if not asset_members:
                return None

            extract_dir.mkdir(parents=True, exist_ok=True)
            for member in asset_members:
                # Extract just the external_assets/<track_id>/... part
                idx = member.find("external_assets/")
                if idx < 0:
                    continue
                rel_path = member[idx + len("external_assets/"):]
                if not rel_path or rel_path.endswith("/"):
                    # directory entry
                    (extract_dir / rel_path.rstrip("/")).mkdir(parents=True, exist_ok=True)
                    continue
                target = extract_dir / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())
            return extract_dir
    except (zipfile.BadZipFile, OSError):
        return None


def _infer_class_label(track_dir: Path) -> str:
    """Try to infer a class label from metadata files or directory naming."""
    # Check for a metadata.json or label file
    meta_file = track_dir / "metadata.json"
    if meta_file.is_file():
        try:
            import json
            with open(meta_file) as f:
                data = json.load(f)
            return data.get("class", data.get("label", data.get("type", "")))
        except Exception:
            pass

    # Check for class_ prefix in ply filenames
    for ply in track_dir.glob("*.ply"):
        name = ply.stem.lower()
        for label in ("car", "truck", "bus", "pedestrian", "cyclist", "motorcycle"):
            if label in name:
                return label

    return "vehicle"


def _fetch_metadata_yaml(scene_id: str) -> dict[str, dict] | None:
    """Fetch and cache metadata.yaml from S3 for a scene.

    Returns a dict keyed by track_id string, or None on failure.
    """
    if scene_id in _metadata_cache:
        return _metadata_cache[scene_id]

    try:
        s3 = boto3.client("s3", region_name=REGION,
                          endpoint_url=f"https://s3.{REGION}.amazonaws.com")
        key = f"{scene_id}/assets/metadata.yaml"
        resp = s3.get_object(Bucket=INPUT_BUCKET, Key=key)
        data = yaml.safe_load(resp["Body"].read())
        assets_map = data.get("assets", {}) if data else {}
        # Normalise keys to strings
        result = {str(k): v for k, v in assets_map.items()}
        _metadata_cache[scene_id] = result
        return result
    except ClientError:
        _metadata_cache[scene_id] = None
        return None
    except Exception:
        log.exception("Failed to fetch metadata.yaml for %s", scene_id)
        _metadata_cache[scene_id] = None
        return None


def get_asset_thumbnail(scene_id: str, track_id: str):
    """Stream the multiview/10.png thumbnail for an asset from S3.

    Path: s3://{INPUT_BUCKET}/{scene_id}/assets/{class}/{track_id}/multiview/10.png
    Returns (stream_iterator, content_length) or (None, 0).
    """
    try:
        s3 = boto3.client("s3", region_name=REGION,
                          endpoint_url=f"https://s3.{REGION}.amazonaws.com")

        # Get class_label from metadata
        meta = _fetch_metadata_yaml(scene_id)
        class_label = None
        if meta:
            asset_info = meta.get(str(track_id), {})
            class_label = asset_info.get("label_class")

        # Try with class_label path first, then scan common classes
        candidates = []
        if class_label:
            candidates.append(f"{scene_id}/assets/{class_label}/{track_id}/multiview/10.png")
        for cls in ["automobile", "heavy_truck", "trailer", "person", "rider", "bus"]:
            key = f"{scene_id}/assets/{cls}/{track_id}/multiview/10.png"
            if key not in candidates:
                candidates.append(key)

        for key in candidates:
            try:
                resp = s3.get_object(Bucket=INPUT_BUCKET, Key=key)
                return resp["Body"].iter_chunks(1024 * 16), resp["ContentLength"]
            except ClientError:
                continue
    except Exception:
        log.exception("Failed to get thumbnail for %s/%s", scene_id, track_id)
    return None, 0


def generate_viewer(scene_id: str, track_id: str) -> Path | None:
    """Generate a 3D HTML viewer for a PLY asset using splat-transform.

    Returns the path to the generated HTML file, or None on failure.
    """
    VIEWERS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = VIEWERS_DIR / f"{scene_id}_{track_id}.html"

    if cache_path.is_file():
        return cache_path

    # Find PLY file on local filesystem
    ply_path = _find_ply(scene_id, track_id)
    if not ply_path:
        return None

    try:
        result = subprocess.run(
            ["splat-transform", str(ply_path), "--rotate", "180,0,0", str(cache_path)],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            log.error("splat-transform failed: %s", result.stderr)
            return None
        if cache_path.is_file():
            return cache_path
    except FileNotFoundError:
        log.error("splat-transform not found — is Node.js installed?")
    except subprocess.TimeoutExpired:
        log.error("splat-transform timed out for %s/%s", scene_id, track_id)

    return None


def _find_ply(scene_id: str, track_id: str) -> Path | None:
    """Locate a PLY file for a given scene + track on the local filesystem."""
    base = EXTERNAL_ASSETS_DIR

    # Try direct paths under external_assets/{scene_id}/
    for scene_key in [scene_id, scene_id[:12]]:
        scene_dir = base / scene_key
        if not scene_dir.is_dir():
            continue

        track_dir = scene_dir / track_id
        if track_dir.is_dir():
            gaussians = track_dir / "gaussians.ply"
            if gaussians.is_file():
                return gaussians
            # Check subdirectories for gaussians.ply
            for dirpath, _dirnames, filenames in os.walk(track_dir):
                for fn in filenames:
                    if fn.endswith(".ply"):
                        return Path(dirpath) / fn

        # Also try: walk all subdirs looking for {track_id}/gaussians.ply
        for dirpath, dirnames, filenames in os.walk(scene_dir):
            if Path(dirpath).name == track_id:
                gaussians = Path(dirpath) / "gaussians.ply"
                if gaussians.is_file():
                    return gaussians
                for fn in filenames:
                    if fn.endswith(".ply"):
                        return Path(dirpath) / fn

    # Try the label_class-based path from metadata
    meta_assets = _fetch_metadata_yaml(scene_id)
    if meta_assets and track_id in meta_assets:
        entry = meta_assets[track_id]
        ply_file = entry.get("ply_file", "")
        label_class = entry.get("label_class", "")
        if ply_file and label_class:
            for scene_key in [scene_id, scene_id[:12]]:
                candidate = base / scene_key / label_class / track_id / "gaussians.ply"
                if candidate.is_file():
                    return candidate
                candidate = base / scene_key / ply_file
                if candidate.is_file():
                    return candidate

    return None

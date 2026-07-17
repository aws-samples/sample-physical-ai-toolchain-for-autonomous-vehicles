#!/usr/bin/env python3
"""Fargate entrypoint — dispatches on ACTION env var ("convert" or "validate").

Convert flow (fully S3-native, no HuggingFace dependency):
  1. ClipIndex: loads clip_index.parquet + features.csv from S3 via boto3
  2. For each zip feature (camera/lidar/radar/labels): open zip via S3
     Range requests (S3SeekableFile), read central directory, extract only
     clip-specific files. No full download — lidar zips are 28 GB.
  3. For each parquet feature (calibration): download via boto3, filter rows
  4. pai-v4 converter: reads from /tmp/staged/, writes to /tmp/ncore-v4/

Note: presigned URL + remotezip approach did NOT work on S3 in the original
a prior deployment (returned 403). S3SeekableFile uses authenticated boto3
Range requests instead.
"""
import io
import json
import logging
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

logging.basicConfig(level=logging.INFO, stream=sys.stdout)
log = logging.getLogger(__name__)

NCORE_SRC = Path("/opt/ncore-src")
CONVERTER = NCORE_SRC / "tools" / "data_converter" / "pai" / "converter.py"
REGION = os.environ.get("AWS_DEFAULT_REGION", os.environ.get("AWS_REGION", ""))

# Allowlist for clip ids that arrive via pipeline env vars (CLIP_ID / SOURCE_CLIP_ID) and flow
# into subprocess argv and filesystem paths (ARCC BSC1). Commands are delivered as list args
# (shell=False) regardless; valid clip ids are accepted unchanged (req 3.8).
_CLIP_ID_RE = re.compile(r"^(?:pai_)?[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


# ─── helpers ──────────────────────────────────────────────────────────────────

def get_env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def s3_client():
    import boto3
    return boto3.client("s3", region_name=REGION)


def upload_directory(local_dir: Path, bucket: str, s3_prefix: str) -> int:
    client = s3_client()
    count = 0
    for f in local_dir.rglob("*"):
        if f.is_file():
            key = s3_prefix + str(f.relative_to(local_dir))
            log.info(f"Uploading {f} -> s3://{bucket}/{key}")
            client.upload_file(str(f), bucket, key)
            count += 1
    return count


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


# ─── S3Remote: replaces HFRemote, serves chunk files from our S3 bucket ──────

class S3Remote:
    """Drop-in replacement for HFRemote that reads from S3.

    The S3 bucket mirrors the HuggingFace repo layout exactly — same
    clip_index.parquet, features.csv, chunk zips and parquets.

    S3 presigned URLs support HTTP Range requests, so remotezip's
    StreamingZipAccess works without modification.
    """

    def __init__(self, bucket: str, region: str = REGION, key_prefix: str = "") -> None:
        import boto3
        from botocore.config import Config as BotoConfig
        self.bucket = bucket
        self._region = region
        # §5.5: key_prefix prepended to all S3 keys (e.g. "dataset/" for input bucket routing)
        self._key_prefix = key_prefix
        # Use virtual-hosted style URLs (https://{bucket}.s3.{region}.amazonaws.com/...)
        # with SigV4 signing. Path-style URLs (https://s3.{region}.amazonaws.com/{bucket}/...)
        # cause 403 errors with remotezip because of host header signature mismatches.
        self._s3 = boto3.client(
            "s3",
            region_name=region,
            config=BotoConfig(
                signature_version="s3v4",
                s3={"addressing_style": "virtual"},
            ),
        )
        self.commit_sha: str | None = "s3-mirror"
        # config is accessed by ClipDownloader / ClipIndex for repo metadata
        self.config = SimpleNamespace(  # nosec B106  # empty token default for S3-mirror repo (no auth needed)
            repo_id=bucket,
            revision="s3",
            cache_dir=Path("/tmp/s3-index-cache"),
            token="",
        )
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)

    # ── index file access (cached locally) ────────────────────────────────────

    def _prefixed_key(self, repo_path: str) -> str:
        """Prepend key_prefix to S3 key for §5.5 prefix-based input routing."""
        return f"{self._key_prefix}{repo_path}" if self._key_prefix else repo_path

    def get_cached_or_download(self, repo_path: str) -> Path:
        """Return local path to repo_path, downloading from S3 if not cached."""
        local = self.config.cache_dir / repo_path
        if local.exists():
            log.debug(f"S3Remote cache hit: {repo_path}")
            return local
        local.parent.mkdir(parents=True, exist_ok=True)
        log.info(f"S3Remote: downloading {repo_path} -> {local}")
        self._s3.download_file(self.bucket, self._prefixed_key(repo_path), str(local))
        return local

    # ── raw data access ────────────────────────────────────────────────────────

    def download_bytes(self, repo_path: str) -> bytes:
        log.info(f"S3Remote: download_bytes {repo_path}")
        obj = self._s3.get_object(Bucket=self.bucket, Key=self._prefixed_key(repo_path))
        return obj["Body"].read()

    def download_file(self, repo_path: str, dest: Path, **_kwargs) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        log.info(f"S3Remote: download_file {repo_path} -> {dest}")
        self._s3.download_file(self.bucket, self._prefixed_key(repo_path), str(dest))
        return dest

    def download_to_buffer(self, repo_path: str) -> io.BytesIO:
        return io.BytesIO(self.download_bytes(repo_path))

    # resolve_cdn_url intentionally NOT implemented — remotezip + presigned URLs
    # fail on S3 (403) even with virtual-hosted style. We bypass remotezip entirely.


class S3SeekableFile:
    """File-like wrapper for S3 objects that supports seek/read via Range requests.

    Python's zipfile.ZipFile requires a seekable file to read the central
    directory (at end of file) and then seek to individual file entries.
    This class provides that via boto3 get_object(Range=...) — no presigned
    URLs, no remotezip, just authenticated SDK calls.

    This is critical for large zips (e.g. lidar_top_360fov: 28 GB) where
    downloading the full file is infeasible.
    """

    def __init__(self, s3_client, bucket: str, key: str):
        self._s3 = s3_client
        self._bucket = bucket
        self._key = key
        # Get object size
        head = self._s3.head_object(Bucket=bucket, Key=key)
        self._size = head["ContentLength"]
        self._pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        elif whence == 2:
            self._pos = self._size + offset
        self._pos = max(0, min(self._pos, self._size))
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size == -1 or size is None:
            end = self._size - 1
        else:
            end = min(self._pos + size - 1, self._size - 1)
        range_header = f"bytes={self._pos}-{end}"
        resp = self._s3.get_object(
            Bucket=self._bucket, Key=self._key, Range=range_header
        )
        data = resp["Body"].read()
        self._pos += len(data)
        return data

    def __len__(self) -> int:
        return self._size

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def _filter_parquet_to_clip(df, clip_id: str):
    """Replicate ClipDownloader._filter_parquet_to_clip() logic."""
    import pandas as pd
    if isinstance(df.index, pd.MultiIndex):
        if "clip_id" in df.index.names:
            try:
                return df.xs(clip_id, level="clip_id", drop_level=False)
            except KeyError:
                return df.iloc[0:0]
    elif df.index.name == "clip_id":
        if clip_id in df.index:
            return df.loc[[clip_id]]
        return df.iloc[0:0]
    elif "clip_id" in df.columns:
        return df[df["clip_id"] == clip_id]
    return df


def _remap_clip_id(df, old_id: str, new_id: str):
    """Remap clip_id from old_id → new_id in index or column.

    Handles all three cases: MultiIndex with clip_id level,
    single clip_id index, or clip_id as a regular column.
    """
    import pandas as pd
    index_names = list(df.index.names) if isinstance(df.index, pd.MultiIndex) else [df.index.name]
    had_clip_id_index = "clip_id" in index_names
    if had_clip_id_index:
        df = df.reset_index()
    if "clip_id" in df.columns:
        df = df.copy()
        df["clip_id"] = df["clip_id"].replace(old_id, new_id)
    if had_clip_id_index:
        idx_cols = [n for n in index_names if n is not None]
        if idx_cols:
            df = df.set_index(idx_cols)
    return df


# ─── convert ──────────────────────────────────────────────────────────────────

def stage_clip_from_s3(clip_id: str, source_clip_id: str, bucket: str, stage_dir: Path, key_prefix: str = "") -> None:
    """Download and stage one clip from S3, bypassing remotezip entirely.

    source_clip_id is used for feature file lookups (zip filenames, feature
    presence); clip_id (curated) is used for the output directory to maintain
    traceability. source_chunk is resolved at runtime from ClipIndex.

    Presigned URL + remotezip failed on S3 in a prior deployment (403). Instead:
    - For zip features (camera/lidar/radar/labels): open the S3 object as a
      seekable file via boto3 Range requests, read zip central directory,
      extract only this clip's files. No full download needed — critical for
      lidar zips (28 GB) that don't fit in ephemeral storage.
    - For parquet features (calibration): download via boto3, filter rows.
    - Metadata + provenance: written per-clip.

    Output structure matches ClipDownloader's pai-clip-dl layout:
        <stage_dir>/<clip_id>/labels/<clip_id>.egomotion.parquet
        <stage_dir>/<clip_id>/camera/<clip_id>.camera_front_wide_120fov.mp4
        ...
    """
    import io
    import json as _json
    import zipfile
    from datetime import datetime, timezone

    import pandas as pd
    sys.path.insert(0, str(NCORE_SRC))
    from tools.data_converter.pai.pai_remote.index import ClipIndex

    remote = S3Remote(bucket, key_prefix=key_prefix)
    index = ClipIndex(remote)
    source_chunk = index.get_chunk_id(source_clip_id)
    log.info(f"Staging clip {clip_id} (source={source_clip_id}, chunk={source_chunk}) from s3://{bucket}")

    # Pre-flight: verify offline calibration is present (required by pai-v4 converter)
    required_offline = ["camera_intrinsics.offline", "sensor_extrinsics.offline"]
    missing = [f for f in required_offline if not index.is_feature_present(source_clip_id, f)]
    if missing:
        raise RuntimeError(
            f"Source clip {source_clip_id} is missing required offline calibration: {missing}. "
            f"This PAI clip (~2.6% of the dataset) was never reprocessed with offline calibration by NVIDIA. "
            f"NCore V4 conversion requires camera_intrinsics.offline (model_type + model_parameters). "
            f"Tag this clip as ncore_convertible=False in FiftyOne."
        )

    for feature in index.features:
        if not index.is_feature_present(source_clip_id, feature.name):
            log.debug(f"Skipping {feature.name} (absent for source clip {source_clip_id})")
            continue

        dest_dir = stage_dir / clip_id / feature.directory
        dest_dir.mkdir(parents=True, exist_ok=True)
        s3_key = remote._prefixed_key(feature.chunk_path(source_chunk))

        if feature.is_zip:
            log.info(f"Opening {s3_key} via S3 range requests ...")
            s3file = S3SeekableFile(remote._s3, bucket, s3_key)
            log.info(f"  Zip size: {len(s3file)/1e6:.1f} MB")

            # Expected filenames for the source clip inside the zip
            clip_filenames = set(feature.clip_filenames(source_clip_id).values())

            with zipfile.ZipFile(s3file, "r") as zf:
                for name in zf.namelist():
                    if name in clip_filenames:
                        data = zf.read(name)
                        # Rename source_clip_id → clip_id so converter finds files
                        dest_name = name.replace(source_clip_id, clip_id)
                        dest = dest_dir / dest_name
                        dest.write_bytes(data)
                        log.info(f"  Extracted {name} → {dest_name} ({len(data)/1024:.0f} KB)")

        elif feature.is_parquet:
            log.info(f"Downloading parquet {s3_key} ...")
            # s3_key is already prefixed — use get_object directly to avoid double-prefix
            raw = remote._s3.get_object(Bucket=bucket, Key=s3_key)["Body"].read()
            df = pd.read_parquet(io.BytesIO(raw))
            filtered = _filter_parquet_to_clip(df, source_clip_id)
            # Remap clip_id so converter finds this clip by curated ID
            filtered = _remap_clip_id(filtered, source_clip_id, clip_id)
            dest = dest_dir / f"{feature.name}.parquet"
            filtered.to_parquet(dest)
            log.info(f"  Saved {dest} ({len(filtered)} rows)")

    # Metadata
    meta_dir = stage_dir / clip_id / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    for name in ("data_collection", "feature_presence"):
        try:
            raw = remote.download_bytes(f"metadata/{name}.parquet")
            df = pd.read_parquet(io.BytesIO(raw))
            filtered = _filter_parquet_to_clip(df, source_clip_id)
            # Remap clip_id so converter finds this clip by curated ID
            filtered = _remap_clip_id(filtered, source_clip_id, clip_id)
            filtered.to_parquet(meta_dir / f"{name}.parquet")
        except Exception as e:
            log.warning(f"Failed metadata/{name}: {e}")

    # Provenance
    provenance = {
        "repo_id": bucket,
        "revision": "s3-direct",
        "commit_sha": "n/a",
        "download_timestamp": datetime.now(timezone.utc).isoformat(),
        "clip_id": clip_id,
        "source_clip_id": source_clip_id,
        "source_chunk": source_chunk,
    }
    (meta_dir / "provenance.json").write_text(_json.dumps(provenance, indent=2))
    log.info(f"Staged clip to {stage_dir / clip_id}")


def do_convert(
    clip_id: str,
    source_clip_id: str,
    dataset_bucket: str,
    output_bucket: str,
    seek_sec: float | None = None,
    duration_sec: float | None = None,
    dataset_key_prefix: str = "",
) -> None:
    log.info(f"=== CONVERT clip_id={clip_id} source_clip_id={source_clip_id} seek_sec={seek_sec} duration_sec={duration_sec} ===")
    t0 = time.time()

    stage_dir = Path("/tmp/staged")
    output_dir = Path("/tmp/ncore-v4")
    stage_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage raw clip data from S3 into pai-clip-dl format (reads dataset_bucket)
    log.info("Step 1: staging clip from S3...")
    stage_clip_from_s3(clip_id, source_clip_id, dataset_bucket, stage_dir, key_prefix=dataset_key_prefix)

    # 2. Run pai-v4 converter (local mode — no HuggingFace)
    # Detect which cameras were staged (files: {clip_id}.{sensor}.mp4 in stage_dir/clip_id/camera/)
    # Detect staged sensors dynamically — convert whatever was downloaded.
    # Cameras: {clip_id}.{sensor}.mp4 in camera/
    staged_cam_dir = stage_dir / clip_id / "camera"
    available_cameras = []
    if staged_cam_dir.exists():
        for mp4 in staged_cam_dir.glob(f"{clip_id}.*.mp4"):
            sensor = mp4.stem[len(clip_id) + 1:]
            available_cameras.append(sensor)
    log.info(f"Available cameras for conversion: {available_cameras}")
    if not available_cameras:
        log.error("No staged camera files found — cannot convert")
        sys.exit(1)

    # Lidar: {clip_id}.lidar_*.parquet in lidar/
    staged_lidar_dir = stage_dir / clip_id / "lidar"
    has_lidar = staged_lidar_dir.exists() and any(staged_lidar_dir.glob(f"{clip_id}.lidar_*"))
    log.info(f"Lidar staged: {has_lidar}")

    # Radar: {clip_id}.radar_*.parquet in radar/
    staged_radar_dir = stage_dir / clip_id / "radar"
    has_radar = staged_radar_dir.exists() and any(staged_radar_dir.glob(f"{clip_id}.radar_*"))
    log.info(f"Radar staged: {has_radar}")

    cmd = [
        "python3", str(CONVERTER),
        "--root-dir", str(stage_dir),
        "--output-dir", str(output_dir),
    ]
    if not has_lidar:
        cmd.append("--no-lidars")
    if not has_radar:
        cmd.append("--no-radars")
    for cam in available_cameras:
        cmd.extend(["--camera-id", cam])
    cmd.extend([
        "pai-v4",
        "--clip-id", clip_id,
        "--profile", "separate-sensors",
        "--store-type", "itar",
    ])
    if seek_sec is not None and seek_sec > 0:
        cmd.extend(["--seek-sec", str(seek_sec)])
    if duration_sec is not None and duration_sec > 0:
        cmd.extend(["--duration-sec", str(duration_sec)])

    env = os.environ.copy()
    env["PYTHONPATH"] = str(NCORE_SRC)

    log.info(f"Step 2: running converter: {' '.join(cmd)}")
    # list args (shell=False); clip_id allowlist-validated in main() (ARCC BSC1).
    proc = subprocess.run(cmd, env=env, cwd=str(NCORE_SRC), capture_output=False)  # nosec B603  # list args, validated input  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    elapsed = time.time() - t0

    if proc.returncode != 0:
        log.error(f"Conversion failed with rc={proc.returncode}")
        sys.exit(1)

    clip_output = output_dir / f"pai_{clip_id}"
    output_size = dir_size_mb(clip_output)

    # 3. Upload converted output to output_bucket
    s3_prefix = f"ncore-v4/pai_{clip_id}/"
    upload_directory(clip_output, output_bucket, s3_prefix)

    # 4. Write status JSON to output_bucket
    status_doc = {
        "clip_id": clip_id,
        "status": "success",
        "duration_sec": round(elapsed, 1),
        "output_size_mb": round(output_size, 1),
        "zarr_path": f"s3://{output_bucket}/ncore-v4/pai_{clip_id}/",
        "sfn_execution_id": os.environ.get("SFN_EXECUTION_ID", ""),
        "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seek_sec": seek_sec,
        "trim_duration_sec": duration_sec,
    }
    client = s3_client()
    client.put_object(
        Bucket=output_bucket,
        Key=f"ncore-v4-status/pai_{clip_id}/convert.json",
        Body=json.dumps(status_doc, indent=2),
        ContentType="application/json",
    )
    log.info(f"Convert complete: {elapsed:.0f}s, {output_size:.1f} MB")
    sys.exit(0)


# ─── validate ─────────────────────────────────────────────────────────────────

def do_validate(clip_id: str, output_bucket: str) -> None:
    log.info(f"=== VALIDATE clip_id={clip_id} ===")

    client = s3_client()
    local_base = Path(f"/tmp/ncore-v4/pai_{clip_id}")
    local_base.mkdir(parents=True, exist_ok=True)

    # Download converted output from output_bucket
    prefix = f"ncore-v4/pai_{clip_id}/"
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=output_bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len(prefix):]
            local_path = local_base / rel
            local_path.parent.mkdir(parents=True, exist_ok=True)
            log.info(f"Downloading s3://{output_bucket}/{key}")
            client.download_file(output_bucket, key, str(local_path))

    # Part A: Sensor completeness
    sensors = {}
    checks = {}
    validation_pass = False
    try:
        meta_path = local_base / f"pai_{clip_id}.json"
        sys.path.insert(0, str(NCORE_SRC))
        from ncore.data.v4 import (
            CameraSensorComponent,
            CuboidsComponent,
            LidarSensorComponent,
            PosesComponent,
            SequenceComponentGroupsReader,
        )

        reader = SequenceComponentGroupsReader([meta_path])

        cameras = reader.open_component_readers(CameraSensorComponent.Reader)
        lidars = reader.open_component_readers(LidarSensorComponent.Reader)
        cuboids = reader.open_component_readers(CuboidsComponent.Reader)

        cam_frames = sum(c.frames_count for c in cameras.values())
        lidar_frames = sum(l.frames_count for l in lidars.values())
        cuboid_obs = sum(len(list(c.get_observations())) for c in cuboids.values())

        sensors = {
            "cameras": len(cameras),
            "lidar": len(lidars),
            "camera_frames": cam_frames,
            "lidar_frames": lidar_frames,
            "cuboid_observations": cuboid_obs,
        }

        checks = {
            "has_7_cameras": len(cameras) == 7,
            "has_lidar": len(lidars) == 1,
            "has_poses": len(reader.open_component_readers(PosesComponent.Reader)) > 0,
            "has_cuboids": cuboid_obs > 0,
            "camera_frames_ok": all(c.frames_count >= 200 for c in cameras.values()),
        }
        validation_pass = all(checks.values())

        log.info(f"Sensor check: cameras={len(cameras)}, lidar={len(lidars)}, cuboid_obs={cuboid_obs}")
    except Exception as e:
        log.error(f"Sensor completeness check failed: {e}")
        checks["error"] = str(e)

    # Part B: LiDAR projection
    projection_images = 0
    try:
        projection_tool = NCORE_SRC / "tools" / "ncore_project_pc_to_img.py"
        meta_path = local_base / f"pai_{clip_id}.json"
        img_dir = Path(f"/tmp/validation/pai_{clip_id}/projection_images")
        img_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "python3", str(projection_tool),
            "--sensor-id", "lidar_top_360fov",
            "--camera-id", "camera_front_wide_120fov",
            "--device", "cpu",
            "--output-dir", str(img_dir),
            "--encode-images",
            "--start-frame", "0",
            "--stop-frame", "3",
            "--step-frame", "1",
            "v4",
            "--component-group", str(meta_path),
        ]

        env = os.environ.copy()
        env["PYTHONPATH"] = str(NCORE_SRC)
        env["MPLBACKEND"] = "Agg"

        log.info(f"Running LiDAR projection: {' '.join(cmd)}")
        # list args (shell=False); clip_id allowlist-validated in main() (ARCC BSC1).
        proc = subprocess.run(cmd, env=env, cwd=str(NCORE_SRC), capture_output=True, text=True)  # nosec B603  # list args, validated input  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit

        if proc.returncode != 0:
            log.warning(f"Projection exited {proc.returncode}: {proc.stderr[-500:]}")

        saved = list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg"))
        projection_images = len(saved)
        log.info(f"Projection produced {projection_images} images")

        if saved:
            upload_directory(img_dir, output_bucket, f"ncore-v4-validation/pai_{clip_id}/projection_images/")
    except Exception as e:
        log.error(f"LiDAR projection failed: {e}")

    # Write validation status JSON to output_bucket
    val_doc = {
        "clip_id": clip_id,
        "pass": validation_pass,
        "sensors": sensors,
        "projection_images": projection_images,
        "checks": checks,
    }
    client.put_object(
        Bucket=output_bucket,
        Key=f"ncore-v4-status/pai_{clip_id}/validate.json",
        Body=json.dumps(val_doc, indent=2),
        ContentType="application/json",
    )
    log.info(f"Validate complete: pass={validation_pass}")
    sys.exit(0)


# ─── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    action = get_env("ACTION")
    clip_id = get_env("CLIP_ID")
    # §5.5: single input bucket with prefix-based routing replaces direct curate bucket reads
    input_bucket = get_env("INPUT_BUCKET")
    dataset_prefix = get_env("DATASET_PREFIX", "dataset/")
    output_bucket = get_env("OUTPUT_BUCKET")
    source_clip_id = get_env("SOURCE_CLIP_ID")
    seek_sec_raw = get_env("SEEK_SEC")
    duration_sec_raw = get_env("DURATION_SEC")

    if not action:
        log.error("ACTION env var not set")
        sys.exit(1)
    if not clip_id:
        log.error("CLIP_ID env var not set")
        sys.exit(1)
    if not _CLIP_ID_RE.match(clip_id):  # ARCC BSC1: allowlist before clip_id reaches argv/paths
        log.error(f"CLIP_ID failed allowlist validation: {clip_id!r}")
        sys.exit(1)
    if not input_bucket:
        log.error("INPUT_BUCKET env var not set")
        sys.exit(1)
    if not output_bucket:
        log.error("OUTPUT_BUCKET env var not set")
        sys.exit(1)

    if action == "convert":
        if not source_clip_id:
            log.error("SOURCE_CLIP_ID env var not set")
            sys.exit(1)
        if not _CLIP_ID_RE.match(source_clip_id):  # ARCC BSC1: allowlist before use in argv/paths
            log.error(f"SOURCE_CLIP_ID failed allowlist validation: {source_clip_id!r}")
            sys.exit(1)

    # §5.5: dataset_bucket is input_bucket + dataset_prefix for S3Remote compatibility
    dataset_bucket = input_bucket
    dataset_bucket_prefix = dataset_prefix

    log.info(f"Entrypoint: action={action}, clip_id={clip_id}, input_bucket={input_bucket}, dataset_prefix={dataset_prefix}, output_bucket={output_bucket}")

    if action == "convert":
        seek_sec = float(seek_sec_raw) if seek_sec_raw and seek_sec_raw != "null" else None
        duration_sec = float(duration_sec_raw) if duration_sec_raw and duration_sec_raw != "null" else None
        do_convert(clip_id, source_clip_id, dataset_bucket, output_bucket, seek_sec, duration_sec, dataset_bucket_prefix)
    elif action == "validate":
        do_validate(clip_id, output_bucket)
    else:
        log.error(f"Unknown action: {action}")
        sys.exit(1)


if __name__ == "__main__":
    main()

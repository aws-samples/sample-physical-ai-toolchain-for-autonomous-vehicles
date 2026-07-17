#!/usr/bin/env python3
"""
Cosmos-Curate v3 — Streaming HuggingFace → S3 Downloader

Streams dataset chunks directly from HuggingFace to S3 without local disk cache.
On completion writes markers/download-complete.json to signal the curate pipeline.

File layout mirrors the NVIDIA PhysicalAI-AV HuggingFace repo:
  camera/<sensor>/<sensor>.chunk_NNNN.zip
  lidar/lidar_top_360fov/lidar_top_360fov.chunk_NNNN.zip
  labels/...  calibration/...  metadata/...
  clip_index.parquet
"""
import os
import sys
import json
import time
import logging
import boto3
import requests
from huggingface_hub import hf_hub_url

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("download")

REPO_ID = "nvidia/PhysicalAI-Autonomous-Vehicles"
REPO_TYPE = "dataset"

# ── Sensor definitions (match actual HuggingFace dataset) ─────────────────────
CAMERA_SENSORS = [
    "camera_front_wide_120fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
    "camera_front_tele_30fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
    "camera_rear_tele_30fov",
]

MINIMAL_CAMERA_SENSORS = [
    "camera_front_wide_120fov",
]

RADAR_SENSORS = [
    "radar_corner_front_left_srr_0",
    "radar_corner_front_right_srr_0",
    "radar_corner_rear_left_srr_0",
    "radar_corner_rear_right_srr_0",
    "radar_front_center_srr_0",
    "radar_rear_left_srr_0",
    "radar_rear_right_srr_0",
    "radar_side_left_srr_0",
    "radar_side_right_srr_0",
]

# ── Non-chunked files to download once regardless of chunk range ──────────────
GLOBAL_FILES = [
    "clip_index.parquet",
    "features.csv",
    "metadata/data_collection.parquet",
    "metadata/feature_presence.parquet",
]

# ── Environment (set by CDK UserData) ─────────────────────────────────────────
CHUNK_START = int(os.environ["CHUNK_START"])
CHUNK_END = int(os.environ["CHUNK_END"])
SENSORS = os.environ.get("SENSORS", "all")
REGION = os.environ["AWS_DEFAULT_REGION"]


def get_hf_token() -> str:
    """Read HF token from env (set by user_data) or SSM fallback."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    ssm = boto3.client("ssm", region_name=REGION)
    resp = ssm.get_parameter(Name="/idp/credentials/hf-token", WithDecryption=True)
    return resp["Parameter"]["Value"]


def get_dataset_bucket() -> str:
    """Read destination bucket from SSM /idp/curate/source-bucket.
    Published by aoss stack — never hardcode here.
    """
    ssm = boto3.client("ssm", region_name=REGION)
    resp = ssm.get_parameter(Name="/idp/curate/source-bucket")
    return resp["Parameter"]["Value"]


def get_s3_client():
    return boto3.client("s3", region_name=REGION)


def file_exists_in_s3(s3, bucket: str, key: str, expected_size: int = 0) -> bool:
    """Check if file exists in S3 with correct size (not just existence)."""
    try:
        head = s3.head_object(Bucket=bucket, Key=key)
        actual_size = head["ContentLength"]
        if expected_size > 0 and actual_size != expected_size:
            logger.info(f"  Size mismatch: S3={actual_size} expected={expected_size} — re-downloading")
            return False
        return True
    except s3.exceptions.ClientError:
        return False


def get_hf_file_size(url: str, headers: dict) -> int:
    """HEAD request to HF to get expected file size."""
    try:
        r = requests.head(url, headers=headers, timeout=(10, 30), allow_redirects=True)
        r.raise_for_status()
        return int(r.headers.get("Content-Length", 0))
    except Exception:
        return 0


def upload_hf_file_to_s3(
    s3,
    bucket: str,
    hf_path: str,
    s3_key: str,
    hf_token: str,
    max_retries: int = 3,
) -> bool:
    """Stream a single HF file directly to S3. Returns True on success."""
    url = hf_hub_url(REPO_ID, hf_path, repo_type=REPO_TYPE)
    headers = {"Authorization": f"Bearer {hf_token}"}

    # Resume check: skip if S3 has correct-sized file
    expected_size = get_hf_file_size(url, headers)
    if expected_size > 0 and file_exists_in_s3(s3, bucket, s3_key, expected_size):
        logger.info(f"  skip (already uploaded, {expected_size:,} bytes): {s3_key}")
        return True

    for attempt in range(max_retries):
        try:
            # Stream with timeouts: 30s connect, 600s read (kills XET hangs)
            with requests.get(
                url, headers=headers, stream=True,
                timeout=(30, 600), allow_redirects=True,
            ) as r:
                r.raise_for_status()
                content_length = int(r.headers.get("Content-Length", 0))

                # HuggingFace may return gzip-compressed responses for small
                # text files (features.csv, etc.). Decompress before uploading
                # so downstream consumers (Copy Lambda, ClipIndex) read plain text.
                content_encoding = r.headers.get("Content-Encoding", "").lower()
                if content_encoding == "gzip" or (
                    s3_key.endswith(".csv") and content_length < 100_000
                ):
                    import gzip as _gzip
                    raw_data = r.content  # read fully for small files
                    try:
                        decompressed = _gzip.decompress(raw_data)
                        import io as _io
                        s3.upload_fileobj(_io.BytesIO(decompressed), bucket, s3_key)
                        content_length = len(decompressed)
                    except Exception:
                        # Not actually gzipped — upload as-is
                        import io as _io
                        s3.upload_fileobj(_io.BytesIO(raw_data), bucket, s3_key)
                        content_length = len(raw_data)
                else:
                    s3.upload_fileobj(r.raw, bucket, s3_key)

            logger.info(f"  uploaded: {s3_key} ({content_length:,} bytes)")
            return True

        except Exception as e:
            # 404 = file doesn't exist in the dataset — skip immediately, no retry
            if "404" in str(e) or "Not Found" in str(e):
                logger.warning(f"  skip (404 not found): {s3_key}")
                return False
            wait = 10 * (2 ** attempt)  # 10s, 20s, 40s
            logger.warning(
                f"  attempt {attempt + 1}/{max_retries} failed for {s3_key}: {e}. "
                f"Retry in {wait}s"
            )
            time.sleep(wait)

    logger.error(f"  FAILED after {max_retries} attempts: {s3_key}")
    return False


def build_file_list(chunk_num: int, sensors: str) -> list[str]:
    """Build HF file paths for a given chunk based on sensor config.

    Dataset layout: camera/<sensor>/<sensor>.chunk_NNNN.zip
    """
    chunk_tag = f"chunk_{chunk_num:04d}"
    files: list[str] = []

    if sensors == "minimal":
        camera_list = MINIMAL_CAMERA_SENSORS
    else:
        camera_list = CAMERA_SENSORS

    for cam in camera_list:
        files.append(f"camera/{cam}/{cam}.{chunk_tag}.zip")

    if sensors in ("all", "minimal"):
        files.append(f"lidar/lidar_top_360fov/lidar_top_360fov.{chunk_tag}.zip")

    if sensors == "all":
        # Radar sensors
        for radar in RADAR_SENSORS:
            files.append(f"radar/{radar}/{radar}.{chunk_tag}.zip")
        # Labels are chunked .zip files
        for label_dir in ["labels/egomotion", "labels/egomotion.offline", "labels/obstacle.offline"]:
            name = label_dir.split('/')[-1]
            files.append(f"{label_dir}/{name}.{chunk_tag}.zip")
        # Calibration is chunked .parquet files (not zips)
        for cal_dir in [
            "calibration/camera_intrinsics",
            "calibration/camera_intrinsics.offline",
            "calibration/lidar_intrinsics.offline",
            "calibration/sensor_extrinsics",
            "calibration/sensor_extrinsics.offline",
            "calibration/vehicle_dimensions",
        ]:
            name = cal_dir.split('/')[-1]
            files.append(f"{cal_dir}/{name}.{chunk_tag}.parquet")

    return files


def main():
    logger.info(f"Starting download: chunks {CHUNK_START:04d}-{CHUNK_END:04d}, sensors={SENSORS}")

    # Resolve destination bucket from SSM — published by aoss stack
    dataset_bucket = get_dataset_bucket()
    logger.info(f"Target: s3://{dataset_bucket}/")

    hf_token = get_hf_token()
    s3 = get_s3_client()

    total_uploaded = 0
    total_skipped = 0
    total_errors = 0

    # ── Download non-chunked global files once ────────────────────────────────
    logger.info("Downloading global metadata files...")
    for hf_path in GLOBAL_FILES:
        s3_key = hf_path
        ok = upload_hf_file_to_s3(s3, dataset_bucket, hf_path, s3_key, hf_token)
        if ok:
            total_uploaded += 1
        else:
            total_errors += 1

    # ── Download chunked sensor data ──────────────────────────────────────────
    for chunk_num in range(CHUNK_START, CHUNK_END + 1):
        chunk = f"chunk_{chunk_num:04d}"
        logger.info(f"Processing {chunk}...")

        files = build_file_list(chunk_num, SENSORS)

        for hf_path in files:
            s3_key = hf_path  # mirror HF path structure in S3
            ok = upload_hf_file_to_s3(s3, dataset_bucket, hf_path, s3_key, hf_token)
            if ok:
                total_uploaded += 1
            else:
                total_errors += 1

    # ── Write completion marker ───────────────────────────────────────────────
    marker = {
        "chunks": f"{CHUNK_START:04d}-{CHUNK_END:04d}",
        "sensors": SENSORS,
        "files_uploaded": total_uploaded,
        "files_skipped": total_skipped,
        "errors": total_errors,
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    s3.put_object(
        Bucket=dataset_bucket,
        Key="markers/download-complete.json",
        Body=json.dumps(marker, indent=2),
        ContentType="application/json",
    )
    logger.info(
        f"Download complete. uploaded={total_uploaded} "
        f"skipped={total_skipped} errors={total_errors}"
    )
    logger.info(f"Marker written: s3://{dataset_bucket}/markers/download-complete.json")

    if total_errors > 0:
        logger.warning(f"{total_errors} files failed — check logs before proceeding.")
        sys.exit(1)


if __name__ == "__main__":
    main()

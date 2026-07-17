"""source-enrich Lambda — enriches a single AOSS doc with source lineage fields.

Called per clip by Distributed Map. For each document:
1. Loads chunk_to_bucket lookup from S3 (cached at cold start)
2. Fetches curate metadata JSON from S3 to get duration_span
3. Looks up source_bucket from chunk mapping
4. Updates AOSS doc with 6 enrichment fields via _update API

Returns {clip_id, status, source_bucket, dry_run} on success,
or {clip_id, status: "error", reason: "..."} on failure.
"""

import json
import logging
import os
from datetime import datetime, timezone

import boto3
import requests
from requests_aws4auth import AWS4Auth

logger = logging.getLogger()
logger.setLevel(logging.INFO)

AOSS_ENDPOINT = os.environ["AOSS_ENDPOINT"]
AOSS_INDEX = os.environ["AOSS_INDEX"]
S3_BUCKET = os.environ["S3_BUCKET"]
CURATE_OUTPUT_BUCKET = os.environ["CURATE_OUTPUT_BUCKET"]
CURATE_META_PREFIX = os.environ["CURATE_META_PREFIX"]

s3_client = boto3.client("s3")

# Cold-start cache for config data (NOT auth — safe to cache)
_chunk_to_bucket = None

SOURCE_ENRICHMENT_VERSION = "v1"
SOURCE_CAMERAS = [
    "camera_front_wide_120fov",
    "camera_front_tele_30fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
    "camera_rear_tele_30fov",
]


def _load_chunk_lookup():
    """Load chunk_to_bucket.json from S3 on cold start.

    Falls back to SOURCE_BUCKET env var if lookup file doesn't exist.
    """
    global _chunk_to_bucket
    if _chunk_to_bucket is None:
        try:
            resp = s3_client.get_object(
                Bucket=S3_BUCKET,
                Key="lookups/chunk_to_bucket.json",
            )
            _chunk_to_bucket = json.loads(resp["Body"].read().decode("utf-8"))
            logger.info("Loaded chunk_to_bucket lookup: %d entries", len(_chunk_to_bucket))
        except s3_client.exceptions.NoSuchKey:
            # Fallback: use CURATE_OUTPUT_BUCKET's source bucket from env
            fallback_bucket = os.environ.get("SOURCE_BUCKET", "")
            if fallback_bucket:
                logger.warning("chunk_to_bucket.json not found — using SOURCE_BUCKET fallback: %s", fallback_bucket)
                _chunk_to_bucket = {"__default__": fallback_bucket}
            else:
                raise


def _get_auth():
    """Fresh STS credentials for AOSS SigV4 auth — NEVER cache at module level."""
    creds = boto3.Session().get_credentials().get_frozen_credentials()
    return AWS4Auth(
        creds.access_key,
        creds.secret_key,
        os.environ["AWS_REGION"],
        "aoss",
        session_token=creds.token,
    )


def handler(event, context):
    """Enrich a single doc with source lineage fields."""
    _load_chunk_lookup()

    clip_id = event["clip_id"]
    aoss_id = event["aoss_id"]  # URL-encoded AOSS internal _id — required for _update
    source_clip_id = event.get("source_clip_id", "")
    source_chunk = event.get("source_chunk", 0)
    dry_run = event.get("dry_run", False)

    try:
        # Look up source_bucket from chunk mapping
        chunk_key = str(source_chunk)
        source_bucket = _chunk_to_bucket.get(chunk_key) or _chunk_to_bucket.get("__default__")
        if source_bucket is None:
            raise ValueError(f"Chunk {source_chunk} not found in chunk_to_bucket lookup and no __default__")

        # Fetch curate metadata to get duration_span
        meta_key = f"{CURATE_META_PREFIX}{clip_id}.json"
        meta_resp = s3_client.get_object(Bucket=CURATE_OUTPUT_BUCKET, Key=meta_key)
        meta = json.loads(meta_resp["Body"].read().decode("utf-8"))
        duration_span = meta.get("duration_span", [0.0, 0.0])

        # Build enrichment document
        enrichment = {
            "source_bucket": source_bucket,
            "duration_span_start": float(duration_span[0]),
            "duration_span_end": float(duration_span[1]),
            "source_cameras": SOURCE_CAMERAS,
            "source_enrichment_version": SOURCE_ENRICHMENT_VERSION,
            "source_enriched_at": datetime.now(timezone.utc).isoformat(),
        }

        if dry_run:
            logger.info("DRY RUN clip_id=%s enrichment=%s", clip_id, json.dumps(enrichment))
            return {
                "clip_id": clip_id,
                "status": "dry_run",
                "source_bucket": source_bucket,
                "dry_run": True,
            }

        # Update AOSS doc via _update API (must use aoss_id, not clip_id)
        _update_aoss(aoss_id, enrichment)

        return {
            "clip_id": clip_id,
            "status": "enriched",
            "source_bucket": source_bucket,
            "dry_run": False,
        }

    except Exception as e:
        logger.exception("Enrichment failed for clip_id=%s", clip_id)
        return {
            "clip_id": clip_id,
            "status": "error",
            "reason": str(e),
        }


def _update_aoss(aoss_id: str, enrichment: dict):
    """Partial-update AOSS document via _update API.

    AOSS rejects PUT for existing docs — must use POST _update.
    aoss_id is the URL-encoded internal AOSS _id (e.g. "1%3A0%3AF1dtCJ0BgOK2FTGdavv0"),
    NOT the clip_id UUID. requests handles URL encoding correctly.
    Retries up to 2 times on failure.
    """
    import time

    last_error = None
    for attempt in range(3):
        try:
            auth = _get_auth()
            url = f"{AOSS_ENDPOINT}/{AOSS_INDEX}/_update/{aoss_id}"
            resp = requests.post(
                url,
                auth=auth,
                json={"doc": enrichment},
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
            return
        except Exception as e:
            last_error = e
            if attempt < 2:
                logger.warning(
                    "AOSS write attempt %d failed for %s: %s — retrying",
                    attempt + 1, aoss_id, e,
                )
                time.sleep(1)

    raise last_error

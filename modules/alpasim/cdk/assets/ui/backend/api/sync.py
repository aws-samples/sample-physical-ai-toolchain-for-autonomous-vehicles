"""Scene sync endpoint — copies from NuRec/Curate outputs into AlpaSim input bucket.

This is the ONLY place that knows about cross-module bucket locations.
Everything else in AlpaSim reads exclusively from INPUT_BUCKET.
"""

import asyncio
import json
import logging
import os
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from services.scene_service import USDZ_DIR, REGION

log = logging.getLogger(__name__)

router = APIRouter(tags=["sync"])

# State: prevent concurrent syncs
_sync_running = False

INPUT_BUCKET = os.environ.get("INPUT_BUCKET", "")
HF_FALLBACK_URL = "https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"


def _resolve_nurec_bucket() -> str:
    """Resolve NuRec output bucket from SSM (preferred) or env."""
    try:
        ssm = boto3.client("ssm", region_name=REGION)
        resp = ssm.get_parameter(Name="/idp/nurec/output-bucket")
        return resp["Parameter"]["Value"]
    except (ClientError, KeyError):
        pass
    # Fallback to env
    return os.environ.get("NUREC_OUTPUT_BUCKET") or os.environ.get("FALLBACK_USDZ_BUCKET") or ""


def _resolve_curate_bucket() -> str:
    """Resolve Curate output bucket from SSM (preferred) or env."""
    try:
        ssm = boto3.client("ssm", region_name=REGION)
        resp = ssm.get_parameter(Name="/idp/curate/output-bucket")
        return resp["Parameter"]["Value"]
    except (ClientError, KeyError):
        pass
    # Fallback to env
    return os.environ.get("COSMOS_CURATE_BUCKET") or ""


def _check_bucket_exists(bucket: str) -> bool:
    """Check if an S3 bucket exists and is accessible."""
    try:
        s3 = boto3.client("s3", region_name=REGION)
        s3.head_bucket(Bucket=bucket)
        return True
    except ClientError:
        return False


def _find_clip_video(s3, curate_bucket: str, scene_id: str) -> str | None:
    """Find the clip video in the curate output bucket. Returns the S3 key or None."""
    clip_uuid = scene_id[4:] if scene_id.startswith("pai_") else scene_id
    for prefix in ["", "chunk_0000/", "chunk_0001/", "chunk_0002/", "chunk_0003/"]:
        key = f"av-curate-output/{prefix}clips/{clip_uuid}.mp4"
        try:
            s3.head_object(Bucket=curate_bucket, Key=key)
            return key
        except ClientError:
            continue
    return None


def _get_video_span_from_aoss(scene_id: str) -> dict | None:
    """Query AOSS for the video span (duration_span_start/end).

    Returns dict with keys or None if AOSS is unreachable.
    """
    try:
        from opensearchpy import OpenSearch, RequestsHttpConnection
        from requests_aws4auth import AWS4Auth

        ssm = boto3.client("ssm", region_name=REGION)
        endpoint_url = ssm.get_parameter(Name="/idp/curate/aoss-endpoint")["Parameter"]["Value"]
        host = endpoint_url.replace("https://", "").rstrip("/")

        creds = boto3.Session().get_credentials().get_frozen_credentials()
        auth = AWS4Auth(creds.access_key, creds.secret_key, REGION, "aoss",
                        session_token=creds.token)
        client = OpenSearch(
            hosts=[{"host": host, "port": 443}],
            http_auth=auth, use_ssl=True,
            connection_class=RequestsHttpConnection,
        )
        resp = client.search(
            index="av-clips-metadata",
            body={"query": {"match": {"clip_id": scene_id}}, "size": 1},
        )
        hits = resp["hits"]["hits"]
        if hits:
            src = hits[0]["_source"]
            return {
                "duration_span_start": float(src.get("duration_span_start", 0)),
                "duration_span_end": float(src.get("duration_span_end", 10)),
            }
    except Exception as e:
        log.warning("AOSS query failed for %s (video_span): %s", scene_id, e)
    return None


@router.get("/scenes/sync/status")
async def sync_status():
    """Check if a sync is currently running."""
    return {"running": _sync_running}


@router.post("/scenes/sync")
async def sync_scenes():
    """Sync scenes from NuRec output + Curate output into AlpaSim input bucket.

    Copies:
      - USDZs from NuRec output → INPUT_BUCKET/<scene_id>/usdz/repackaged.usdz
      - Assets (metadata, thumbnails, PLYs) from NuRec → INPUT_BUCKET/<scene_id>/assets/
      - Clip videos from Curate output → INPUT_BUCKET/<scene_id>/gt-video/video.mp4
    Then downloads USDZs to local disk for the UI.
    """
    global _sync_running

    if _sync_running:
        raise HTTPException(status_code=409, detail="Sync already in progress")

    nurec_bucket = _resolve_nurec_bucket()
    if not nurec_bucket:
        raise HTTPException(
            status_code=404,
            detail=(
                "NuRec output bucket not configured. "
                "Ensure the NuRec stack is deployed (/idp/nurec/output-bucket SSM param), "
                f"or download scenes manually from {HF_FALLBACK_URL}"
            ),
        )

    if not _check_bucket_exists(nurec_bucket):
        raise HTTPException(
            status_code=404,
            detail=(
                f"NuRec output bucket '{nurec_bucket}' does not exist or is not accessible. "
                "Deploy the NuRec pipeline first, or download scenes from "
                f"{HF_FALLBACK_URL}"
            ),
        )

    curate_bucket = _resolve_curate_bucket()

    async def _stream_sync():
        global _sync_running
        _sync_running = True
        try:
            s3 = boto3.client("s3", region_name=REGION)

            yield f"data: Scanning NuRec output: {nurec_bucket}...\n\n"

            # Discover scenes: list top-level prefixes that have a USDZ
            SKIP_PREFIXES = {"training", "staging", "logs", "_ui-update"}
            paginator = s3.get_paginator("list_objects_v2")
            scene_ids = set()

            for page in paginator.paginate(Bucket=nurec_bucket, Delimiter="/"):
                for prefix in page.get("CommonPrefixes", []):
                    scene_id = prefix["Prefix"].rstrip("/")
                    if scene_id in SKIP_PREFIXES:
                        continue
                    # Check for USDZ
                    try:
                        s3.head_object(Bucket=nurec_bucket, Key=f"{scene_id}/usdz/repackaged.usdz")
                        scene_ids.add(scene_id)
                    except ClientError:
                        try:
                            s3.head_object(Bucket=nurec_bucket, Key=f"staging/{scene_id}/artifacts/last.usdz")
                            scene_ids.add(scene_id)
                        except ClientError:
                            pass

            if not scene_ids:
                yield "data: No scenes with USDZ output found in NuRec bucket.\n\n"
                yield f"data: Download scenes manually from {HF_FALLBACK_URL}\n\n"
                yield "data: DONE:0\n\n"
                return

            yield f"data: Found {len(scene_ids)} scene(s)\n\n"

            USDZ_DIR.mkdir(parents=True, exist_ok=True)
            synced = 0
            skipped = 0

            for scene_id in sorted(scene_ids):
                # Check if already fully synced (USDZ exists in input bucket)
                already_synced = False
                try:
                    s3.head_object(Bucket=INPUT_BUCKET, Key=f"{scene_id}/usdz/repackaged.usdz")
                    already_synced = True
                except ClientError:
                    pass

                if already_synced:
                    # Check for missing components (video, assets) and fill gaps
                    needs_update = False

                    # Check video
                    try:
                        s3.head_object(Bucket=INPUT_BUCKET, Key=f"{scene_id}/gt-video/video.mp4")
                    except ClientError:
                        if curate_bucket:
                            video_key = _find_clip_video(s3, curate_bucket, scene_id)
                            if video_key:
                                s3.copy_object(
                                    CopySource={"Bucket": curate_bucket, "Key": video_key},
                                    Bucket=INPUT_BUCKET,
                                    Key=f"{scene_id}/gt-video/video.mp4",
                                )
                                yield f"data:   ├ clip video added for {scene_id}\n\n"
                                needs_update = True

                    # Check assets/metadata.yaml
                    try:
                        s3.head_object(Bucket=INPUT_BUCKET, Key=f"{scene_id}/assets/metadata.yaml")
                    except ClientError:
                        # Try to copy assets from NuRec
                        asset_prefix = f"{scene_id}/assets/"
                        asset_count = 0
                        for page in paginator.paginate(Bucket=nurec_bucket, Prefix=asset_prefix):
                            for obj in page.get("Contents", []):
                                s3.copy_object(
                                    CopySource={"Bucket": nurec_bucket, "Key": obj["Key"]},
                                    Bucket=INPUT_BUCKET,
                                    Key=obj["Key"],
                                )
                                asset_count += 1
                        if asset_count:
                            yield f"data:   ├ {asset_count} asset files added for {scene_id}\n\n"
                            needs_update = True

                    # Ensure local USDZ exists
                    local_path = USDZ_DIR / f"{scene_id}.usdz"
                    if not local_path.is_file():
                        yield f"data: ⬇ {scene_id} (downloading locally)...\n\n"
                        s3.download_file(INPUT_BUCKET, f"{scene_id}/usdz/repackaged.usdz", str(local_path))
                        size_mb = round(local_path.stat().st_size / (1024 * 1024), 1)
                        yield f"data: ✓ {scene_id} ({size_mb} MB, local only)\n\n"
                        needs_update = True

                    if not needs_update:
                        skipped += 1
                        yield f"data: ⏭ {scene_id} (already synced)\n\n"
                    else:
                        synced += 1
                    continue

                yield f"data: ⬇ Syncing {scene_id}...\n\n"

                try:
                    # 1. Copy USDZ: NuRec → AlpaSim input
                    src_key = f"{scene_id}/usdz/repackaged.usdz"
                    try:
                        s3.head_object(Bucket=nurec_bucket, Key=src_key)
                    except ClientError:
                        src_key = f"staging/{scene_id}/artifacts/last.usdz"

                    s3.copy_object(
                        CopySource={"Bucket": nurec_bucket, "Key": src_key},
                        Bucket=INPUT_BUCKET,
                        Key=f"{scene_id}/usdz/repackaged.usdz",
                    )
                    yield f"data:   ├ USDZ copied\n\n"

                    # 2. Copy assets dir: NuRec → AlpaSim input
                    asset_prefix = f"{scene_id}/assets/"
                    asset_count = 0
                    for page in paginator.paginate(Bucket=nurec_bucket, Prefix=asset_prefix):
                        for obj in page.get("Contents", []):
                            s3.copy_object(
                                CopySource={"Bucket": nurec_bucket, "Key": obj["Key"]},
                                Bucket=INPUT_BUCKET,
                                Key=obj["Key"],
                            )
                            asset_count += 1
                    if asset_count:
                        yield f"data:   ├ {asset_count} asset files copied\n\n"

                    # 3. Copy clip video from Curate output → AlpaSim input
                    if curate_bucket:
                        video_key = _find_clip_video(s3, curate_bucket, scene_id)
                        if video_key:
                            s3.copy_object(
                                CopySource={"Bucket": curate_bucket, "Key": video_key},
                                Bucket=INPUT_BUCKET,
                                Key=f"{scene_id}/gt-video/video.mp4",
                            )
                            yield f"data:   ├ clip video copied\n\n"

                    # 4. Write video_span.json (for bbox temporal alignment)
                    video_span = _get_video_span_from_aoss(scene_id)
                    if video_span:
                        s3.put_object(
                            Bucket=INPUT_BUCKET,
                            Key=f"{scene_id}/video_span.json",
                            Body=json.dumps(video_span),
                            ContentType="application/json",
                        )
                        yield f"data:   ├ video_span.json written ({video_span['duration_span_start']}-{video_span['duration_span_end']}s)\n\n"

                    # 5. Download USDZ locally
                    local_path = USDZ_DIR / f"{scene_id}.usdz"
                    s3.download_file(INPUT_BUCKET, f"{scene_id}/usdz/repackaged.usdz", str(local_path))
                    size_mb = round(local_path.stat().st_size / (1024 * 1024), 1)

                    synced += 1
                    yield f"data:   └ ✓ {scene_id} ({size_mb} MB)\n\n"

                except Exception as e:
                    yield f"data:   └ ✗ {scene_id}: {e}\n\n"
                    log.exception("Failed to sync scene %s", scene_id)

                await asyncio.sleep(0)

            yield f"data: Sync complete: {synced} new, {skipped} already present\n\n"
            yield f"data: DONE:{synced}\n\n"

        except Exception as e:
            log.exception("Sync failed")
            yield f"data: ERROR: {e}\n\n"
            yield "data: DONE:0\n\n"
        finally:
            _sync_running = False

    return StreamingResponse(
        _stream_sync(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

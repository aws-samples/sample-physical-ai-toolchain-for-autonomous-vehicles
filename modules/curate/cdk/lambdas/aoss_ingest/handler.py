"""AOSS Ingest Lambda — bulk-index curate pipeline output into OpenSearch Serverless.

Reads Cosmos-Embed1 embeddings, captions, and metadata from the curate output
bucket and bulk-indexes them into 3 AOSS indices:
  - av-clips-visual:   768D kNN vectors (Cosmos-Embed1)
  - av-clips-metadata: BM25 text + structured fields
  - av-clips-caption:  caption text (no vector — Cohere not used in IDP v1)

Creates indices automatically if they don't exist (idempotent).

Adapted from: cosmos-curate/aoss/scripts/ingest.py (Fargate version)
              cosmos-curate/aoss/scripts/create_indices.py

Environment variables (set by CDK):
  AOSS_ENDPOINT    — OpenSearch Serverless endpoint URL
  OUTPUT_BUCKET    — S3 bucket with curate pipeline output
  OUTPUT_PREFIX    — S3 prefix (default: av-curate-output)
  SOURCE_BUCKET    — S3 bucket with raw dataset (clip_index.parquet)
  REGION           — AWS region
  INDEX_VISUAL     — Visual index name (default: av-clips-visual)
  INDEX_METADATA   — Metadata index name (default: av-clips-metadata)
  INDEX_CAPTION    — Caption index name (default: av-clips-caption)
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
from typing import Any

import boto3
import numpy as np
from opensearchpy import OpenSearch, RequestsHttpConnection, helpers
from requests_aws4auth import AWS4Auth

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# ── Config from environment ─────────────────────────────────────────────
AOSS_ENDPOINT = os.environ.get("AOSS_ENDPOINT", "")
OUTPUT_BUCKET = os.environ.get("OUTPUT_BUCKET", "")
OUTPUT_PREFIX = os.environ.get("OUTPUT_PREFIX", "av-curate-output")
SOURCE_BUCKET = os.environ.get("SOURCE_BUCKET", "")
REGION = os.environ.get("REGION", os.environ.get("AWS_REGION", ""))
ENRICHMENT_BUCKET = os.environ.get("ENRICHMENT_BUCKET", "")
INDEX_VISUAL = os.environ.get("INDEX_VISUAL", "av-clips-visual")
INDEX_METADATA = os.environ.get("INDEX_METADATA", "av-clips-metadata")
INDEX_CAPTION = os.environ.get("INDEX_CAPTION", "av-clips-caption")

BATCH_SIZE = 100  # clips per bulk batch
EMBEDDING_DIR = os.environ.get("EMBEDDING_DIR", "ce1_embd_336p")

# ── Index Definitions (from cosmos-curate/aoss/scripts/create_indices.py) ──
INDEX_DEFINITIONS = {
    INDEX_VISUAL: {
        "settings": {"index": {"knn": True}},
        "mappings": {
            "properties": {
                "clip_id": {"type": "keyword"},
                "chunk_id": {"type": "keyword"},
                "cosmos_embed1": {
                    "type": "knn_vector",
                    "dimension": 768,
                    "method": {
                        "name": "hnsw",
                        "engine": "faiss",
                        "space_type": "innerproduct",
                    },
                },
                "video_url": {"type": "keyword"},
                "duration_sec": {"type": "float"},
                "frame_count": {"type": "integer"},
                "source_clip_id": {"type": "keyword"},
                "source_chunk": {"type": "integer"},
            }
        },
    },
    INDEX_METADATA: {
        "settings": {},
        "mappings": {
            "properties": {
                "clip_id": {"type": "keyword"},
                "chunk_id": {"type": "keyword"},
                "country": {"type": "keyword"},
                "platform_class": {"type": "keyword"},
                "hour_of_day": {"type": "integer"},
                "month": {"type": "integer"},
                "radar_config": {"type": "keyword"},
                "cuboid_count": {"type": "integer"},
                "cuboid_classes": {"type": "keyword"},
                "video_url": {"type": "keyword"},
                "all_captions": {"type": "text"},
                "duration_sec": {"type": "float"},
                "frame_count": {"type": "integer"},
                "source_video": {"type": "text"},
                "valid": {"type": "boolean"},
                "source_clip_id": {"type": "keyword"},
                "source_chunk": {"type": "integer"},
                "source_video_uuid": {"type": "keyword"},
                "duration_span_start": {"type": "float"},
                "duration_span_end": {"type": "float"},
                "source_bucket": {"type": "keyword"},
                "ncore_convertible": {"type": "boolean"},
            }
        },
    },
    INDEX_CAPTION: {
        "settings": {},
        "mappings": {
            "properties": {
                "clip_id": {"type": "keyword"},
                "chunk_id": {"type": "keyword"},
                "window_index": {"type": "integer"},
                "caption_text": {"type": "text"},
                "video_url": {"type": "keyword"},
                "source_clip_id": {"type": "keyword"},
                "source_chunk": {"type": "integer"},
            }
        },
    },
}


# ── AOSS Client ─────────────────────────────────────────────────────────
def _get_client() -> OpenSearch:
    """Build an OpenSearch client with SigV4 auth for AOSS."""
    credentials = boto3.Session().get_credentials().get_frozen_credentials()
    auth = AWS4Auth(
        credentials.access_key,
        credentials.secret_key,
        REGION,
        "aoss",
        session_token=credentials.token,
    )
    host = AOSS_ENDPOINT.replace("https://", "")
    return OpenSearch(
        hosts=[{"host": host, "port": 443}],
        http_auth=auth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        timeout=60,
    )


def _ensure_indices(client: OpenSearch) -> None:
    """Create AOSS indices if they don't exist (idempotent)."""
    for index_name, definition in INDEX_DEFINITIONS.items():
        try:
            if not client.indices.exists(index=index_name):
                logger.info("Creating index: %s", index_name)
                client.indices.create(index=index_name, body=definition)
                logger.info("Created index: %s", index_name)
                time.sleep(1)  # AOSS needs a moment after creation
            else:
                logger.info("Index already exists: %s", index_name)
        except Exception as e:
            # AOSS may return 409 if index was just created by another invocation
            if "already exists" in str(e).lower() or "resource_already_exists" in str(e).lower():
                logger.info("Index %s already exists (race condition OK)", index_name)
            else:
                raise


# ── Idempotency ─────────────────────────────────────────────────────────
def _delete_chunk_docs(client: OpenSearch, chunk_id_str: str) -> None:
    """Delete all documents for a chunk from all 3 indices (idempotent re-ingest).

    AOSS vector-search collections don't support _id, so we can't upsert.
    Instead we delete-then-reindex to avoid duplicates on re-runs.
    """
    if not chunk_id_str:
        return
    query = {"query": {"term": {"chunk_id": chunk_id_str}}}
    for index_name in [INDEX_VISUAL, INDEX_METADATA, INDEX_CAPTION]:
        try:
            resp = client.delete_by_query(index=index_name, body=query, conflicts="proceed")
            deleted = resp.get("deleted", 0)
            if deleted:
                logger.info("Deleted %d existing docs from %s for %s", deleted, index_name, chunk_id_str)
        except Exception as e:
            # Index might not exist yet or be empty — that's fine
            if "index_not_found" not in str(e).lower():
                logger.warning("delete_by_query %s failed (non-fatal): %s", index_name, e)


# ── S3 Helpers ──────────────────────────────────────────────────────────
def _discover_clip_ids(s3_client: Any, chunk_id_str: str) -> list[str]:
    """List clip IDs from ce1_embd/*.npy files in output bucket, scoped to chunk."""
    clip_ids = []
    paginator = s3_client.get_paginator("list_objects_v2")
    prefix = f"{OUTPUT_PREFIX}/{chunk_id_str}/{EMBEDDING_DIR}/"

    for page in paginator.paginate(Bucket=OUTPUT_BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".npy"):
                filename = key.rsplit("/", 1)[-1]
                clip_ids.append(filename.replace(".npy", ""))

    clip_ids.sort()
    return clip_ids


def _load_embedding(s3_client: Any, key: str) -> np.ndarray:
    """Download and load a Cosmos-Embed1 embedding (.npy) from S3.

    Uses np.load with allow_pickle=False to prevent arbitrary code execution.
    Per ARCC BSC12: never deserialize untrusted data without type validation.
    """
    resp = s3_client.get_object(Bucket=OUTPUT_BUCKET, Key=key)
    return np.load(io.BytesIO(resp["Body"].read()), allow_pickle=False)


def _load_json(s3_client: Any, bucket: str, key: str) -> Any:
    """Download and parse JSON from S3."""
    resp = s3_client.get_object(Bucket=bucket, Key=key)
    return json.loads(resp["Body"].read())


def _load_captions(s3_client: Any, chunk_id_str: str) -> dict[str, list[str]]:
    """Load all_window_captions.json → {clip_uuid: [caption_str, ...]}, scoped to chunk."""
    key = f"{OUTPUT_PREFIX}/{chunk_id_str}/v0/all_window_captions.json"
    raw = _load_json(s3_client, OUTPUT_BUCKET, key)
    captions_by_clip: dict[str, list[str]] = {}
    for _src_video, clips in raw.items():
        for clip_uuid, windows in clips.items():
            captions_by_clip[clip_uuid] = list(windows.values())
    return captions_by_clip


def _load_clip_metadata(s3_client: Any, clip_id: str, chunk_id_str: str) -> dict | None:
    """Load per-clip metadata JSON from metas/v0/, scoped to chunk."""
    key = f"{OUTPUT_PREFIX}/{chunk_id_str}/metas/v0/{clip_id}.json"
    try:
        return _load_json(s3_client, OUTPUT_BUCKET, key)
    except Exception:
        return None


# ── Bulk Ingest ─────────────────────────────────────────────────────────
def _ingest_batch(
    client: OpenSearch,
    s3_client: Any,
    clip_ids: list[str],
    captions_by_clip: dict[str, list[str]],
    chunk_id_str: str = "",
) -> dict:
    """Ingest a batch of clips into the 3 AOSS indices."""
    visual_actions = []
    metadata_actions = []
    caption_actions = []

    for clip_id in clip_ids:
        # 1. Load embedding
        embd_key = f"{OUTPUT_PREFIX}/{chunk_id_str}/{EMBEDDING_DIR}/{clip_id}.npy"
        try:
            embd_array = _load_embedding(s3_client, embd_key)
            embd_vector = embd_array.flatten().tolist()
        except Exception as e:
            logger.warning("Skip %s — embedding load failed: %s", clip_id, e)
            continue

        # 2. Load metadata
        meta = _load_clip_metadata(s3_client, clip_id, chunk_id_str)

        # 3. Get captions
        clip_captions = captions_by_clip.get(clip_id, [])

        # Video URL for FiftyOne — per-chunk path
        video_url = f"s3://{OUTPUT_BUCKET}/{OUTPUT_PREFIX}/{chunk_id_str}/clips/{clip_id}.mp4"

        # Source clip ID (the original PAI clip UUID, before cosmos-curate splitting)
        source_clip_id = meta.get("source_clip_id", "") if meta else ""

        # Duration and frame count from metadata
        duration_sec = meta.get("duration_sec", 0.0) if meta else 0.0
        frame_count = meta.get("frame_count", 0) if meta else 0

        # NCore source fields from meta JSON
        source_video_uuid = ""
        duration_span_start = 0.0
        duration_span_end = 0.0
        if meta:
            sv = meta.get("source_video", "")
            if sv:
                source_video_uuid = os.path.basename(sv).split(".")[0]
            ds = meta.get("duration_span")
            if ds and len(ds) >= 2:
                duration_span_start = float(ds[0])
                duration_span_end = float(ds[1])

        # ── Visual index action ─────────────
        visual_actions.append({
            "_index": INDEX_VISUAL,
            "_source": {
                "clip_id": clip_id,
                "chunk_id": chunk_id_str,
                "cosmos_embed1": embd_vector,
                "video_url": video_url,
                "duration_sec": duration_sec,
                "frame_count": frame_count,
                "source_clip_id": source_clip_id,
            },
        })

        # ── Metadata index action ───────────
        all_captions_text = " ".join(clip_captions)
        metadata_doc = {
            "clip_id": clip_id,
            "chunk_id": chunk_id_str,
            "video_url": video_url,
            "all_captions": all_captions_text,
            "duration_sec": duration_sec,
            "frame_count": frame_count,
            "source_clip_id": source_clip_id,
            "source_video_uuid": source_video_uuid,
            "duration_span_start": duration_span_start,
            "duration_span_end": duration_span_end,
            "source_bucket": SOURCE_BUCKET,
            "valid": True,
            "ncore_convertible": meta.get("ncore_convertible", True) if meta else True,
        }
        # Add structured fields from metadata if available
        if meta:
            for field in ["country", "platform_class", "hour_of_day", "month",
                          "radar_config", "cuboid_count", "cuboid_classes",
                          "source_video"]:
                if field in meta:
                    metadata_doc[field] = meta[field]

        metadata_actions.append({
            "_index": INDEX_METADATA,
            "_source": metadata_doc,
        })

        # ── Caption index actions (one per window) ──────
        for w_idx, caption in enumerate(clip_captions):
            caption_actions.append({
                "_index": INDEX_CAPTION,
                "_source": {
                    "clip_id": clip_id,
                    "chunk_id": chunk_id_str,
                    "window_index": w_idx,
                    "caption_text": caption,
                    "video_url": video_url,
                    "source_clip_id": source_clip_id,
                },
            })

    # Bulk index
    # NOTE: AOSS vector-search collections do NOT support explicit document _id.
    # We strip _id before sending. Idempotency is handled by delete-before-reindex.
    stats = {"visual": 0, "metadata": 0, "caption": 0, "errors": 0}

    for label, actions in [("visual", visual_actions), ("metadata", metadata_actions), ("caption", caption_actions)]:
        if actions:
            # Remove _id from actions — AOSS auto-generates IDs
            for action in actions:
                action.pop("_id", None)
            try:
                success, errors = helpers.bulk(client, actions, raise_on_error=False)
                stats[label] = success
                if errors:
                    stats["errors"] += len(errors)
                    # Log first error for debugging
                    sample = errors[0] if errors else {}
                    logger.warning("Bulk %s: %d errors. Sample: %s", label, len(errors), str(sample)[:200])
            except Exception as e:
                logger.error("Bulk %s failed: %s", label, e)
                stats["errors"] += len(actions)

    return stats



def _generate_chunk_lookup(s3_client):
    """Generate chunk_to_bucket.json in the enrichment bucket.

    Maps chunk numbers to the source S3 bucket. In IDP, all chunks come from
    the same source bucket, so the mapping is trivial. This file is required
    by the source enrichment Lambda.
    """
    if not ENRICHMENT_BUCKET or not SOURCE_BUCKET:
        logger.warning("ENRICHMENT_BUCKET or SOURCE_BUCKET not set — skipping lookup generation")
        return

    # Discover chunk numbers from the downloaded data
    paginator = s3_client.get_paginator("list_objects_v2")
    chunks = set()
    for page in paginator.paginate(Bucket=SOURCE_BUCKET, Prefix="camera/", Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            sensor_prefix = cp["Prefix"]
            for inner_page in paginator.paginate(Bucket=SOURCE_BUCKET, Prefix=sensor_prefix):
                for obj in inner_page.get("Contents", []):
                    key = obj["Key"]
                    if ".chunk_" in key:
                        try:
                            chunk_str = key.split(".chunk_")[1].split(".")[0]
                            chunks.add(int(chunk_str))
                        except (IndexError, ValueError):
                            pass
            break  # only need first sensor to discover chunk numbers
        break

    if not chunks:
        logger.warning("No chunks discovered in source bucket — lookup not generated")
        return

    # Map every chunk to the source bucket
    lookup = {str(c): SOURCE_BUCKET for c in sorted(chunks)}
    logger.info("Generated chunk_to_bucket lookup: %d chunks → %s", len(lookup), SOURCE_BUCKET)

    # Upload to enrichment bucket
    s3_client.put_object(
        Bucket=ENRICHMENT_BUCKET,
        Key="lookups/chunk_to_bucket.json",
        Body=json.dumps(lookup, indent=2),
        ContentType="application/json",
    )
    logger.info("Uploaded lookups/chunk_to_bucket.json to s3://%s", ENRICHMENT_BUCKET)


# ── Lambda Handler ──────────────────────────────────────────────────────
def handler(event, context):
    """Lambda entry point. Invoked by Step Functions after curate pipeline completes.

    Event can optionally include:
      - output_prefix: override OUTPUT_PREFIX
      - incremental: if true, skip clips already in AOSS
    """
    global OUTPUT_PREFIX
    output_prefix = event.get("output_prefix", OUTPUT_PREFIX)
    OUTPUT_PREFIX = output_prefix

    # Resolve chunk range from SFN execution input
    chunk_start = event.get("chunk_start") if "chunk_start" in event else event.get("chunk_id")
    chunk_end = event.get("chunk_end", chunk_start)

    if chunk_start is None:
        logger.error("No chunk_start or chunk_id in event")
        return {"status": "ERROR", "reason": "Missing chunk_start"}

    chunk_start = int(chunk_start)
    chunk_end = int(chunk_end)
    chunk_ids = [f"chunk_{c:04d}" for c in range(chunk_start, chunk_end + 1)]
    logger.info("Processing chunks: %s", chunk_ids)

    logger.info("AOSS Ingest starting: bucket=%s prefix=%s endpoint=%s",
                OUTPUT_BUCKET, OUTPUT_PREFIX, AOSS_ENDPOINT[:50])

    s3_client = boto3.client("s3", region_name=REGION)
    client = _get_client()

    # 1. Create indices if needed
    _ensure_indices(client)

    grand_total = 0
    grand_stats = {"visual": 0, "metadata": 0, "caption": 0, "errors": 0}

    for chunk_id_str in chunk_ids:
        logger.info("=== Ingesting %s ===", chunk_id_str)

        # 1b. Delete existing docs for this chunk (idempotent re-ingest)
        _delete_chunk_docs(client, chunk_id_str)

        # 2. Discover clips (scoped to chunk prefix)
        clip_ids = _discover_clip_ids(s3_client, chunk_id_str)
        total = len(clip_ids)
        logger.info("Found %d clips to ingest for %s", total, chunk_id_str)

        if total == 0:
            logger.warning("No clips found for %s — skipping", chunk_id_str)
            continue

        # 3. Load captions (scoped to chunk prefix)
        captions_by_clip = _load_captions(s3_client, chunk_id_str)
        logger.info("Loaded captions for %d clips", len(captions_by_clip))

        # 4. Ingest in batches
        for i in range(0, total, BATCH_SIZE):
            batch = clip_ids[i:i + BATCH_SIZE]
            batch_num = i // BATCH_SIZE + 1
            total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
            logger.info("Batch %d/%d (%d clips) [%s]", batch_num, total_batches, len(batch), chunk_id_str)

            stats = _ingest_batch(client, s3_client, batch, captions_by_clip, chunk_id_str)
            for k in grand_stats:
                grand_stats[k] += stats[k]

        grand_total += total
        logger.info("Chunk %s done: %d clips", chunk_id_str, total)

    logger.info("Ingest complete: total_clips=%d stats=%s", grand_total, grand_stats)

    # 5. Generate chunk_to_bucket lookup for source enrichment
    _generate_chunk_lookup(s3_client)

    return {
        "status": "OK",
        "total_clips": grand_total,
        "indexed": grand_stats,
    }

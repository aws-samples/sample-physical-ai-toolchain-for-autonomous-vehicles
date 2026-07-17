"""Lambda handler — resolve curated clip_ids to source_clip_id via AOSS."""
import json
import logging
import os

import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

AOSS_HOST = os.environ.get("AOSS_HOST", "").removeprefix("https://").removeprefix("http://")
AOSS_REGION = os.environ.get("AOSS_REGION", os.environ["AWS_REGION"])
INDEX_NAME = os.environ.get("AOSS_INDEX_METADATA", "av-clips-metadata")
INPUT_BUCKET = os.environ.get("INPUT_BUCKET", "")  # §5.5: reads from module-owned input bucket
# §5.5: curate meta lives under this prefix in the input bucket (replaces direct curate bucket read)
CURATE_META_BASE = os.environ.get("CURATE_META_PREFIX", "curate-meta/") + "av-curate-output"


def _get_curate_time_span(s3_client, clip_id: str, chunk_id: str) -> tuple[str, str | None]:
    """Read curate metadata JSON and return (seek_sec, duration_sec) as strings.

    Returns ("0.0", None) if the meta file or duration_span is missing.
    """
    key = f"{CURATE_META_BASE}/{chunk_id}/metas/v0/{clip_id}.json"
    try:
        resp = s3_client.get_object(Bucket=INPUT_BUCKET, Key=key)
        meta = json.loads(resp["Body"].read())
        span = meta.get("duration_span")
        if span and len(span) == 2:
            seek = float(span[0])
            dur = float(span[1]) - seek
            return (str(seek), str(dur))
    except s3_client.exceptions.NoSuchKey:
        logger.warning(f"Input meta not found: s3://{INPUT_BUCKET}/{key}")
    except Exception as e:
        logger.warning(f"Failed to read curate meta for {clip_id}: {e}")
    return ("0.0", None)


def _get_aoss_client():
    """Create AOSS client with fresh credentials — NEVER cache at module level."""
    from opensearchpy import OpenSearch, RequestsHttpConnection
    from requests_aws4auth import AWS4Auth

    session = boto3.Session()
    credentials = session.get_credentials().get_frozen_credentials()
    awsauth = AWS4Auth(
        credentials.access_key,
        credentials.secret_key,
        AOSS_REGION,
        "aoss",
        session_token=credentials.token,
    )
    return OpenSearch(
        hosts=[{"host": AOSS_HOST, "port": 443}],
        http_auth=awsauth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
    )


def handler(event, context):
    clip_ids = event.get("clip_ids", [])
    if not clip_ids:
        raise ValueError("clip_ids is empty")

    logger.info(f"Resolving {len(clip_ids)} clip_ids against {INDEX_NAME}")

    client = _get_aoss_client()

    # Batch lookup: use mget-style query with terms filter
    resp = client.search(
        index=INDEX_NAME,
        body={
            "size": len(clip_ids),
            "query": {
                "terms": {"clip_id": clip_ids}
            },
            "_source": ["clip_id", "source_clip_id", "source_video_uuid", "chunk_id",
                         "duration_span_start", "duration_span_end"],
        },
    )

    hits = resp.get("hits", {}).get("hits", [])
    resolved_map = {}
    for hit in hits:
        src = hit["_source"]
        # source_clip_id links curated clip → original source video.
        # Fall back to source_video_uuid if source_clip_id is empty/missing.
        source_id = src.get("source_clip_id") or src.get("source_video_uuid") or src["clip_id"]
        resolved_map[src["clip_id"]] = {
            "clip_id": src["clip_id"],
            "source_clip_id": source_id,
            "chunk_id": src.get("chunk_id", "chunk_0000"),
            "duration_span_start": src.get("duration_span_start"),
            "duration_span_end": src.get("duration_span_end"),
        }

    # Verify all clip_ids were found
    missing = [cid for cid in clip_ids if cid not in resolved_map]
    if missing:
        raise ValueError(f"clip_ids not found in {INDEX_NAME}: {missing}")

    # Enrich with curate time-trim boundaries
    # Prefer AOSS duration_span_start/end (already fetched). Fall back to S3 meta.
    s3 = boto3.client("s3", region_name=AOSS_REGION)
    for cid, rec in resolved_map.items():
        span_start = rec.pop("duration_span_start", None)
        span_end = rec.pop("duration_span_end", None)
        if span_start is not None and span_end is not None:
            seek = float(span_start)
            dur = float(span_end) - seek
            rec["seek_sec"] = str(seek)
            rec["duration_sec"] = str(dur)
            logger.info(f"Clip {cid}: span from AOSS: seek={seek}s, dur={dur}s")
        else:
            # Fallback: try S3 curate meta file
            seek_sec, duration_sec = _get_curate_time_span(s3, cid, rec["chunk_id"])
            rec["seek_sec"] = seek_sec
            rec["duration_sec"] = duration_sec if duration_sec is not None else "null"
            logger.info(f"Clip {cid}: span from S3 meta: seek={seek_sec}s, dur={duration_sec}s")

    resolved_clips = [resolved_map[cid] for cid in clip_ids]
    logger.info(f"Resolved {len(resolved_clips)} clips")

    return {"resolved_clips": resolved_clips}

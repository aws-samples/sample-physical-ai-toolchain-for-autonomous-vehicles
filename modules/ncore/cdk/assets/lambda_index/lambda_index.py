"""Lambda handler — index NCore conversion results into OpenSearch Serverless."""
import json
import logging
import os

logger = logging.getLogger()
logger.setLevel(logging.INFO)

OUTPUT_BUCKET = os.environ.get("OUTPUT_BUCKET", "")
AOSS_HOST = os.environ.get("AOSS_HOST", "").removeprefix("https://").removeprefix("http://")
AOSS_REGION = os.environ.get("AOSS_REGION", os.environ["AWS_REGION"])

INDEX_NAME = os.environ.get("AOSS_INDEX_NCORE", "ncore-conversions")
INDEX_MAPPING = {
    "mappings": {
        "properties": {
            "clip_id": {"type": "keyword"},
            "completed_at": {"type": "date"},
            "status": {"type": "keyword"},
            "zarr_path": {"type": "keyword"},
            "sensors": {
                "properties": {
                    "cameras": {"type": "integer"},
                    "lidar": {"type": "integer"},
                    "camera_frames": {"type": "integer"},
                    "lidar_frames": {"type": "integer"},
                    "cuboid_observations": {"type": "integer"},
                }
            },
            "validation_passed": {"type": "boolean"},
            "output_size_mb": {"type": "float"},
            "sfn_execution_arn": {"type": "keyword"},
            "source_clip_id": {"type": "keyword"},
            "source_chunk": {"type": "integer"},
        }
    }
}


def _get_aoss_client():
    """Create AOSS client with fresh credentials — NEVER cache at module level."""
    import boto3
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


def _read_s3_json(bucket, key):
    import boto3
    client = boto3.client("s3")
    resp = client.get_object(Bucket=bucket, Key=key)
    return json.loads(resp["Body"].read().decode("utf-8"))


def handler(event, context):
    clip_ids = event.get("clip_ids", [])
    logger.info(f"Indexing {len(clip_ids)} clips")

    client = _get_aoss_client()

    # Ensure index exists (AOSS: use keyword arg for exists())
    try:
        if not client.indices.exists(index=INDEX_NAME):
            client.indices.create(index=INDEX_NAME, body=INDEX_MAPPING)
            logger.info(f"Created index {INDEX_NAME}")
    except Exception as e:
        logger.warning(f"Index check/create: {e}")

    indexed = 0
    failed = 0

    for clip_id in clip_ids:
        try:
            conv = _read_s3_json(OUTPUT_BUCKET, f"ncore-v4-status/pai_{clip_id}/convert.json")
            val = _read_s3_json(OUTPUT_BUCKET, f"ncore-v4-status/pai_{clip_id}/validate.json")

            doc = {
                "clip_id": clip_id,
                "completed_at": conv.get("completed_at"),
                "status": conv.get("status", "success"),
                "zarr_path": conv.get("zarr_path"),
                "sensors": val.get("sensors", {}),
                "validation_passed": val.get("pass", False),
                "output_size_mb": conv.get("output_size_mb", 0),
                "sfn_execution_arn": event.get("sfn_execution_arn", conv.get("sfn_execution_id", "")),
            }

            # Best-effort: include source provenance if available
            resolved_clips = event.get("resolve_result", {}).get("resolved_clips", [])
            for rc in resolved_clips:
                if rc.get("clip_id") == clip_id:
                    doc["source_clip_id"] = rc["source_clip_id"]
                    # source_chunk resolved at runtime by entrypoint; not in resolve result
                    break

            # AOSS doesn't support custom doc IDs — delete any existing doc for this clip first
            try:
                existing = client.search(
                    index=INDEX_NAME,
                    body={"size": 10, "query": {"term": {"clip_id.keyword": clip_id}}, "_source": False},
                )
                for old_hit in existing.get("hits", {}).get("hits", []):
                    client.delete(index=INDEX_NAME, id=old_hit["_id"])
                    logger.info(f"Deleted stale ncore-conversions doc for {clip_id}")
            except Exception as e:
                logger.debug("Pre-index cleanup skipped (index may not exist yet): %s", e)

            resp = client.index(index=INDEX_NAME, body=doc)
            if resp.get("_id"):
                indexed += 1
                logger.info(f"Indexed {clip_id} (aoss_id={resp.get('_id')})")
            else:
                logger.error(f"Failed to index {clip_id}: no _id in response {resp}")
                failed += 1
        except Exception as e:
            logger.error(f"Failed to index {clip_id}: {e}")
            failed += 1

    # Update av-clips-metadata with ncore_v4_ready flag so FiftyOne filters work
    # AOSS doesn't support _update or index-with-id — must delete old doc + re-index
    metadata_index = os.environ.get("AOSS_INDEX_METADATA", "av-clips-metadata")
    metadata_updated = 0
    for clip_id in clip_ids:
        try:
            search = client.search(
                index=metadata_index,
                body={"size": 1, "query": {"term": {"clip_id": clip_id}}},
            )
            hits = search.get("hits", {}).get("hits", [])
            if not hits:
                logger.warning(f"Clip {clip_id} not found in {metadata_index} — skipping metadata update")
                continue

            existing = hits[0]["_source"]
            doc_id = hits[0]["_id"]

            # Add NCore fields
            existing["ncore_v4_ready"] = True
            existing["ncore_zarr_path"] = f"s3://{OUTPUT_BUCKET}/ncore-v4/pai_{clip_id}/"

            # Delete old doc, then re-index without specifying ID
            client.delete(index=metadata_index, id=doc_id)
            client.index(index=metadata_index, body=existing)
            metadata_updated += 1
            logger.info(f"Updated {metadata_index} for {clip_id}: ncore_v4_ready=True")
        except Exception as e:
            logger.warning(f"Failed to update {metadata_index} for {clip_id}: {e}")

    logger.info(f"Metadata updates: {metadata_updated}/{len(clip_ids)}")
    return {"indexed": indexed, "failed": failed, "metadata_updated": metadata_updated}

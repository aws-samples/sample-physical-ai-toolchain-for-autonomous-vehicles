"""source-query Lambda — queries AOSS for docs missing source enrichment, writes JSONL to S3.

Queries for all docs where source_enrichment_version does not exist.
Uses search_after pagination (AOSS does not support scroll API).

Returns {s3_bucket, s3_key, doc_count} for the Step Functions state machine.
"""

import json
import logging
import os

import boto3
import requests
from requests_aws4auth import AWS4Auth

logger = logging.getLogger()
logger.setLevel(logging.INFO)

AOSS_ENDPOINT = os.environ["AOSS_ENDPOINT"]
AOSS_INDEX = os.environ["AOSS_INDEX"]
S3_BUCKET = os.environ["S3_BUCKET"]

s3_client = boto3.client("s3")

# TODO: Add incremental mode triggered by EventBridge for new curate outputs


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
    """Entry point — query AOSS for unenriched docs and write JSONL to S3."""
    inp = event.get("Input", event)
    execution_id = inp.get("execution_id", context.aws_request_id)
    max_docs = inp.get("max_docs")
    dry_run = inp.get("dry_run", False)

    docs = _query_unenriched_docs(max_docs)
    logger.info("Found %d unenriched docs (max_docs=%s, dry_run=%s)", len(docs), max_docs, dry_run)

    if not docs:
        return {
            "s3_bucket": S3_BUCKET,
            "s3_key": "",
            "doc_count": 0,
        }

    s3_key = f"source-enrichment/runs/{execution_id}/clips.jsonl"
    jsonl_body = "\n".join(
        json.dumps({
            "clip_id": doc["clip_id"],
            "aoss_id": doc["aoss_id"],
            "source_clip_id": doc["source_clip_id"],
            "source_chunk": doc["source_chunk"],
            "dry_run": dry_run,
        })
        for doc in docs
    )
    s3_client.put_object(Bucket=S3_BUCKET, Key=s3_key, Body=jsonl_body.encode("utf-8"))
    logger.info("Wrote %d items to s3://%s/%s", len(docs), S3_BUCKET, s3_key)

    return {
        "s3_bucket": S3_BUCKET,
        "s3_key": s3_key,
        "doc_count": len(docs),
    }


def _query_unenriched_docs(max_docs=None):
    """Query AOSS for documents where source_enrichment_version does NOT exist.

    Uses search_after pagination (AOSS does NOT support scroll API).
    """
    auth = _get_auth()
    url = f"{AOSS_ENDPOINT}/{AOSS_INDEX}/_search"
    headers = {"Content-Type": "application/json"}

    query = {
        "bool": {
            "must_not": [{"exists": {"field": "source_enrichment_version"}}],
        }
    }

    docs = []
    search_after = None
    page_size = 500

    while True:
        body = {
            "size": page_size,
            "query": query,
            "sort": [{"_doc": "asc"}],
            "_source": ["clip_id", "source_clip_id", "source_chunk"],
        }
        if search_after is not None:
            body["search_after"] = search_after

        resp = requests.post(url, auth=auth, json=body, headers=headers)
        resp.raise_for_status()
        result = resp.json()

        hits = result.get("hits", {}).get("hits", [])
        if not hits:
            break

        for hit in hits:
            src = hit["_source"]
            docs.append({
                "clip_id": src.get("clip_id", ""),
                "aoss_id": hit["_id"],  # URL-encoded AOSS internal _id — needed for _update
                "source_clip_id": src.get("source_clip_id", ""),
                "source_chunk": src.get("source_chunk", 0),
            })
            if max_docs and len(docs) >= max_docs:
                return docs

        search_after = hits[-1]["sort"]
        logger.info("Paginated: %d docs so far", len(docs))

    return docs

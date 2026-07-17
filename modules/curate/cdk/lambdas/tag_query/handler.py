"""tag-query Lambda — queries AOSS for untagged documents, writes JSONL to S3.

Supports two modes:
- backfill: queries AOSS for all docs missing tag_version field
- incremental: stub — raises NotImplementedError (see TAG-EXTRACTION-SPEC.md S9)

Returns {s3_bucket, s3_key, doc_count, mode, dry_run} for the Step Functions state machine.
"""

import json
import logging
import os
import uuid

import boto3
import requests
from requests_aws4auth import AWS4Auth

logger = logging.getLogger()
logger.setLevel(logging.INFO)

AOSS_ENDPOINT = os.environ["AOSS_ENDPOINT"]
AOSS_INDEX = os.environ["AOSS_INDEX"]
AOSS_REGION = os.environ["AOSS_REGION"]
TAG_BUCKET = os.environ["TAG_BUCKET"]

s3_client = boto3.client("s3")


def _get_auth():
    """Fresh STS credentials for AOSS SigV4 auth — NEVER cache at module level."""
    creds = boto3.Session().get_credentials().get_frozen_credentials()
    return AWS4Auth(
        creds.access_key,
        creds.secret_key,
        AOSS_REGION,
        "aoss",
        session_token=creds.token,
    )


def handler(event, context):
    """Entry point — dispatches to backfill or incremental mode."""
    # Step Functions wraps the execution input under "Input" when using
    # a LambdaInvoke task; fall back to top-level keys for direct invocation.
    inp = event.get("Input", event)
    mode = inp.get("mode", "backfill")
    max_docs = inp.get("max_docs")
    dry_run = inp.get("dry_run", False)

    if mode == "incremental":
        raise NotImplementedError(
            "Incremental mode not yet implemented -- see TAG-EXTRACTION-SPEC.md S9"
        )

    if mode != "backfill":
        raise ValueError(f"Unknown mode: {mode}")

    docs = _query_untagged_docs(max_docs)
    logger.info("Found %d untagged documents (max_docs=%s, dry_run=%s)", len(docs), max_docs, dry_run)

    if not docs:
        return {
            "s3_bucket": TAG_BUCKET,
            "s3_key": "",
            "doc_count": 0,
            "mode": mode,
            "dry_run": dry_run,
        }

    # Write JSONL to S3 for Distributed Map ItemReader
    run_id = str(uuid.uuid4())
    s3_key = f"runs/{run_id}/input.jsonl"
    jsonl_body = "\n".join(
        json.dumps({
            "doc_id": doc["doc_id"],
            "clip_id": doc["clip_id"],
            "caption": doc["caption"],
            "dry_run": dry_run,
        })
        for doc in docs
    )
    s3_client.put_object(Bucket=TAG_BUCKET, Key=s3_key, Body=jsonl_body.encode("utf-8"))
    logger.info("Wrote %d items to s3://%s/%s", len(docs), TAG_BUCKET, s3_key)

    return {
        "s3_bucket": TAG_BUCKET,
        "s3_key": s3_key,
        "doc_count": len(docs),
        "mode": mode,
        "dry_run": dry_run,
    }


def _query_untagged_docs(max_docs=None):
    """Query AOSS for documents where tag_version does NOT exist.

    Uses search_after pagination (AOSS does NOT support scroll API).
    """
    auth = _get_auth()
    url = f"{AOSS_ENDPOINT}/{AOSS_INDEX}/_search"
    headers = {"Content-Type": "application/json"}

    query = {
        "bool": {
            "must_not": [{"exists": {"field": "tag_version"}}],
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
            "_source": ["clip_id", "all_captions"],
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
            docs.append({
                "doc_id": hit["_id"],
                "clip_id": hit["_source"].get("clip_id", ""),
                "caption": hit["_source"].get("all_captions", ""),
            })
            if max_docs and len(docs) >= max_docs:
                return docs

        search_after = hits[-1]["sort"]
        logger.info("Paginated: %d docs so far", len(docs))

    return docs

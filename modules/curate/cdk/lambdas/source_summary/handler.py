"""source-summary Lambda — aggregates Distributed Map results and writes summary to S3.

Reads result files written by Step Functions ResultWriter from S3,
counts enriched/dry_run/error statuses, and writes a summary JSON.
"""

import json
import logging
import os
from datetime import datetime, timezone

import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

S3_BUCKET = os.environ["S3_BUCKET"]

s3_client = boto3.client("s3")


def handler(event, context):
    """Aggregate Distributed Map results and write summary."""
    map_result = event.get("map_result", {})

    # ResultWriter puts results in S3 under a manifest file
    result_prefix = map_result.get("ResultWriterDetails", {}).get("Key", "")

    results = []
    if result_prefix:
        # Read the manifest to find all result files
        manifest_resp = s3_client.get_object(Bucket=S3_BUCKET, Key=result_prefix)
        manifest = json.loads(manifest_resp["Body"].read().decode("utf-8"))

        # Read SUCCEEDED results
        for result_file in manifest.get("ResultFiles", {}).get("SUCCEEDED", []):
            key = result_file["Key"]
            resp = s3_client.get_object(Bucket=S3_BUCKET, Key=key)
            batch = json.loads(resp["Body"].read().decode("utf-8"))
            if isinstance(batch, list):
                results.extend(batch)
            else:
                results.append(batch)

        # Read FAILED results
        for result_file in manifest.get("ResultFiles", {}).get("FAILED", []):
            key = result_file["Key"]
            resp = s3_client.get_object(Bucket=S3_BUCKET, Key=key)
            batch = json.loads(resp["Body"].read().decode("utf-8"))
            if isinstance(batch, list):
                for item in batch:
                    results.append({"clip_id": item.get("clip_id", "unknown"), "status": "error"})
            else:
                results.append({"clip_id": batch.get("clip_id", "unknown"), "status": "error"})

    # Count statuses from Distributed Map execution results
    counts = {"enriched": 0, "dry_run": 0, "error": 0}
    for r in results:
        try:
            output = json.loads(r.get("Output", "{}"))
            result_inner = output.get("result", output)
            status = result_inner.get("status", "error")
        except (json.JSONDecodeError, AttributeError):
            status = "error"
        counts[status] = counts.get(status, 0) + 1

    total = sum(counts.values())
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # Derive execution_id from query_result if available
    query_result = event.get("query_result", {}).get("body", {})
    s3_key = query_result.get("s3_key", "")
    # Extract execution_id from path: source-enrichment/runs/{execution_id}/clips.jsonl
    execution_id = ""
    if "runs/" in s3_key:
        parts = s3_key.split("runs/")
        if len(parts) > 1:
            execution_id = parts[1].split("/")[0]

    summary = {
        "execution_id": execution_id,
        "execution_timestamp": run_ts,
        "total_processed": total,
        "enriched": counts["enriched"],
        "dry_run": counts["dry_run"],
        "error": counts["error"],
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }

    # Write summary to S3
    if execution_id:
        summary_key = f"source-enrichment/runs/{execution_id}/summary.json"
    else:
        summary_key = f"source-enrichment/runs/{run_ts}/summary.json"

    s3_client.put_object(
        Bucket=S3_BUCKET,
        Key=summary_key,
        Body=json.dumps(summary, indent=2).encode("utf-8"),
        ContentType="application/json",
    )
    logger.info("Summary written to s3://%s/%s: %s", S3_BUCKET, summary_key, json.dumps(summary))

    return summary

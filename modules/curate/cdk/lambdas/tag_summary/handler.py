"""tag-summary Lambda — aggregates Distributed Map results and writes summary to S3.

Reads result files written by Step Functions ResultWriter from S3,
counts tagged/dry_run/tag_error, and writes a summary JSON.
"""

import json
import logging
import os
from datetime import datetime, timezone

import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

TAG_BUCKET = os.environ["TAG_BUCKET"]

s3_client = boto3.client("s3")


def handler(event, context):
    """Aggregate Distributed Map results and write summary."""
    map_result = event.get("map_result", {})

    # ResultWriter puts results in S3 under a manifest file
    result_prefix = map_result.get("ResultWriterDetails", {}).get("Key", "")

    results = []
    if result_prefix:
        # Read the manifest to find all result files
        manifest_resp = s3_client.get_object(Bucket=TAG_BUCKET, Key=result_prefix)
        manifest = json.loads(manifest_resp["Body"].read().decode("utf-8"))

        # Read SUCCEEDED results
        for result_file in manifest.get("ResultFiles", {}).get("SUCCEEDED", []):
            key = result_file["Key"]
            resp = s3_client.get_object(Bucket=TAG_BUCKET, Key=key)
            batch = json.loads(resp["Body"].read().decode("utf-8"))
            if isinstance(batch, list):
                results.extend(batch)
            else:
                results.append(batch)

        # Read FAILED results (if any)
        for result_file in manifest.get("ResultFiles", {}).get("FAILED", []):
            key = result_file["Key"]
            resp = s3_client.get_object(Bucket=TAG_BUCKET, Key=key)
            batch = json.loads(resp["Body"].read().decode("utf-8"))
            if isinstance(batch, list):
                for item in batch:
                    results.append({"doc_id": item.get("doc_id", "unknown"), "status": "tag_error"})
            else:
                results.append({"doc_id": batch.get("doc_id", "unknown"), "status": "tag_error"})

    # Count statuses.
    # Each batch item from ResultWriter is a Distributed Map execution result:
    # {"ExecutionArn": "...", "Output": "{\"result\": {\"status\": \"tagged\"}}", "Status": "SUCCEEDED", ...}
    # We need to parse the Output JSON to get the Lambda's actual return value.
    counts = {"tagged": 0, "dry_run": 0, "tag_error": 0}
    for r in results:
        try:
            output = json.loads(r.get("Output", "{}"))
            # Lambda returns {"result": {"doc_id": ..., "status": ...}}
            result_inner = output.get("result", output)
            status = result_inner.get("status", "tag_error")
        except (json.JSONDecodeError, AttributeError):
            status = "tag_error"
        counts[status] = counts.get(status, 0) + 1

    total = sum(counts.values())

    # Derive execution ID from the context or event
    execution_arn = event.get("_execution_arn", context.function_name if context else "unknown")
    # Use a timestamp-based ID for the summary path
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    summary = {
        "execution_timestamp": run_ts,
        "total_processed": total,
        "tagged": counts["tagged"],
        "dry_run": counts["dry_run"],
        "tag_error": counts["tag_error"],
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }

    # Write summary to S3
    summary_key = f"output/runs/{run_ts}/summary.json"
    s3_client.put_object(
        Bucket=TAG_BUCKET,
        Key=summary_key,
        Body=json.dumps(summary, indent=2).encode("utf-8"),
        ContentType="application/json",
    )
    logger.info("Summary written to s3://%s/%s: %s", TAG_BUCKET, summary_key, json.dumps(summary))

    return summary

"""tag-extract Lambda — extracts structured tags from a single caption via Bedrock.

For each document:
1. Loads prompt template + schema from S3 (cached at cold start)
2. Calls Bedrock (Claude Sonnet 4.6) to extract tags
3. Validates response against enum schema
4. If not dry_run: updates AOSS doc + writes S3 sidecar
5. Returns {doc_id, status}
"""

import json
import logging
import os
import re
from datetime import datetime, timezone

import boto3
import requests
from requests_aws4auth import AWS4Auth

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# ── Environment ──────────────────────────────────────────────────────────────
AOSS_ENDPOINT = os.environ["AOSS_ENDPOINT"]
AOSS_INDEX = os.environ["AOSS_INDEX"]
AOSS_REGION = os.environ["AOSS_REGION"]
TAG_BUCKET = os.environ["TAG_BUCKET"]
BEDROCK_REGION = os.environ["BEDROCK_REGION"]
MODEL_ID = os.environ["BEDROCK_MODEL_ID"]

# ── Cold-start caches (OK for S3 config, NOT for auth) ──────────────────────
_prompt_template = None
_schema = None

s3_client = boto3.client("s3")
bedrock = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)

# Required tag fields that come from the model (not pipeline metadata)
_REQUIRED_FIELDS = [
    "tag_weather", "tag_time_of_day", "tag_road_type", "tag_ego_maneuver",
    "tag_traffic_density", "tag_has_pedestrians", "tag_has_cyclists",
    "tag_has_vulnerable_road_users", "tag_critical_objects", "tag_risk_indicators",
    "tag_scene_complexity", "tag_description_one_line", "tag_infrastructure",
]

_BOOLEAN_FIELDS = {"tag_has_pedestrians", "tag_has_cyclists", "tag_has_vulnerable_road_users"}
_ARRAY_FIELDS = {"tag_critical_objects", "tag_risk_indicators", "tag_infrastructure"}


def _load_config():
    """Load prompt template and schema from S3 on cold start."""
    global _prompt_template, _schema
    if _prompt_template is None:
        resp = s3_client.get_object(Bucket=TAG_BUCKET, Key="prompts/extract_tags_v1.txt")
        _prompt_template = resp["Body"].read().decode("utf-8")
    if _schema is None:
        resp = s3_client.get_object(Bucket=TAG_BUCKET, Key="config/tag_schema_v1.json")
        _schema = json.loads(resp["Body"].read().decode("utf-8"))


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
    """Process a single document: extract tags, validate, write AOSS + S3."""
    _load_config()

    doc_id = event["doc_id"]       # AOSS _id (for update operations)
    clip_id = event.get("clip_id", doc_id)  # clip_id (for S3 sidecar naming)
    caption = event["caption"]
    dry_run = event.get("dry_run", False)

    try:
        tags = _extract_tags(caption)
    except Exception:
        logger.exception("Tag extraction failed for doc_id=%s", doc_id)
        return {"doc_id": doc_id, "clip_id": clip_id, "status": "tag_error"}

    # Add pipeline metadata
    tags["tag_version"] = "v1"
    tags["tag_model"] = MODEL_ID
    tags["tag_extracted_at"] = datetime.now(timezone.utc).isoformat()

    if dry_run:
        logger.info("DRY RUN doc_id=%s tags=%s", doc_id, json.dumps(tags))
        return {"doc_id": doc_id, "clip_id": clip_id, "status": "dry_run"}

    try:
        _update_aoss(doc_id, tags)
        _write_s3_sidecar(clip_id, caption, tags)
    except Exception:
        logger.exception("Write failed for doc_id=%s", doc_id)
        return {"doc_id": doc_id, "clip_id": clip_id, "status": "tag_error"}

    return {"doc_id": doc_id, "clip_id": clip_id, "status": "tagged"}


def _extract_tags(caption: str) -> dict:
    """Call Bedrock to extract tags, then validate."""
    enum_block = "\n".join(
        f"- {field}: {', '.join(values)}"
        for field, values in _schema["enums"].items()
    )
    prompt = _prompt_template.replace("{caption_text}", caption)
    prompt = prompt.replace("{schema_enums_injected_here}", enum_block)

    response = bedrock.invoke_model(
        modelId=MODEL_ID,
        contentType="application/json",
        accept="application/json",
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 512,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }),
    )

    result = json.loads(response["body"].read())
    raw_text = result["content"][0]["text"].strip()

    # Strip markdown fences if the model wraps output
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    tags = json.loads(cleaned)
    return _validate_tags(tags)


def _validate_tags(tags: dict) -> dict:
    """Validate and sanitize tags against the schema."""
    enums = _schema["enums"]

    # Check required fields
    for field in _REQUIRED_FIELDS:
        if field not in tags:
            logger.warning("Missing required field: %s", field)
            if field in _BOOLEAN_FIELDS:
                tags[field] = False
            elif field in _ARRAY_FIELDS:
                tags[field] = []
            elif field == "tag_scene_complexity":
                tags[field] = 5
            elif field == "tag_description_one_line":
                tags[field] = ""
            else:
                tags[field] = "unknown"

    # Validate enum fields
    for field, allowed in enums.items():
        if field in _ARRAY_FIELDS:
            # Array fields: wrap if string, filter invalid values
            val = tags.get(field, [])
            if isinstance(val, str):
                val = [val] if val else []
                logger.warning("Wrapped string to array for %s", field)
            validated = []
            for item in val:
                if item in allowed:
                    validated.append(item)
                else:
                    logger.warning("Invalid enum value '%s' for %s — dropping", item, field)
            tags[field] = validated
        elif field in tags:
            # Scalar enum fields
            if tags[field] not in allowed:
                logger.warning("Invalid enum value '%s' for %s — keeping as-is", tags[field], field)

    # Validate booleans
    for field in _BOOLEAN_FIELDS:
        val = tags.get(field)
        if isinstance(val, str):
            tags[field] = val.lower() == "true"
            logger.warning("Cast string to bool for %s", field)
        elif not isinstance(val, bool):
            tags[field] = bool(val)

    # Clamp scene_complexity to 1-10
    complexity = tags.get("tag_scene_complexity", 5)
    if isinstance(complexity, str):
        complexity = int(complexity)
    tags["tag_scene_complexity"] = max(1, min(10, complexity))

    # Truncate description to 150 chars
    desc = tags.get("tag_description_one_line", "")
    if len(desc) > 150:
        tags["tag_description_one_line"] = desc[:150]
        logger.warning("Truncated tag_description_one_line from %d to 150 chars", len(desc))

    return tags


def _update_aoss(doc_id: str, tags: dict):
    """Partial-update AOSS document with tags via _update API.

    AOSS supports _update with {"doc": {...}} for partial merges.
    doc_id from AOSS _search is URL-encoded (e.g. %3A for :) — requests
    will further encode it in the URL, but AOSS handles this correctly.
    Retries up to 2 times on failure per spec S7c.
    """
    import time

    last_error = None
    for attempt in range(3):
        try:
            auth = _get_auth()
            url = f"{AOSS_ENDPOINT}/{AOSS_INDEX}/_update/{doc_id}"

            resp = requests.post(
                url, auth=auth,
                json={"doc": tags},
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
            return

        except Exception as e:
            last_error = e
            if attempt < 2:
                logger.warning("AOSS write attempt %d failed for %s: %s — retrying",
                               attempt + 1, doc_id, e)
                time.sleep(1)

    raise last_error


def _write_s3_sidecar(clip_id: str, caption: str, tags: dict):
    """Write sidecar JSON to S3 as durable source of truth."""
    # Separate pipeline metadata from extracted tags
    metadata_keys = {"tag_version", "tag_model", "tag_extracted_at"}
    metadata = {k: v for k, v in tags.items() if k in metadata_keys}
    extracted_tags = {k: v for k, v in tags.items() if k not in metadata_keys}

    sidecar = {
        "clip_id": clip_id,
        "source_caption": caption,
        "tags": extracted_tags,
        "metadata": metadata,
    }

    s3_client.put_object(
        Bucket=TAG_BUCKET,
        Key=f"output/tags/{clip_id}_tags.json",
        Body=json.dumps(sidecar, indent=2).encode("utf-8"),
        ContentType="application/json",
    )

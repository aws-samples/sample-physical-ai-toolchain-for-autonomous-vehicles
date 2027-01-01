"""search-tags Lambda (Stage 4): <camera>.captions.json -> Bedrock (Claude) -> <camera>.tags.json for hybrid search.

Idempotent per fingerprint (caption, prompt, schema, model). It writes the data lake only: the embed job and the search
instance (SYNC=1) copy the tags into the index. Triggers: a new captions file (-c searchTags=true), or search tags.
"""

import importlib.util
import json
import logging
import os
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

import tag_schema

log = logging.getLogger()
log.setLevel(logging.INFO)

BUCKET = os.environ["BUCKET"]
MODEL_ID = os.environ["MODEL_ID"]
PROMPT_VERSION = tag_schema.PROMPT_VERSION
MAX_CLIPS = int(os.environ.get("MAX_CLIPS", "500"))
# A Stage 3b caption is at most 256 tokens: the cap stops a changed captions file from sending a long text to Bedrock.
MAX_CAPTION_CHARS = 4000
WORKERS = int(os.environ.get("WORKERS", "4"))
# RESERVE_MS: the worst Bedrock call and a margin for the write. With less time left no call starts, so the Lambda
# writes its partial result before its timeout and a retry does the rest.
BEDROCK_ATTEMPTS, BEDROCK_READ_S, BEDROCK_CONNECT_S = 3, 120, 10
RESERVE_MS = (BEDROCK_ATTEMPTS * (BEDROCK_READ_S + BEDROCK_CONNECT_S) + 60) * 1000

_here = os.path.dirname(os.path.abspath(__file__))


def _layout():
    """stacks/layout.py next to this file (the Lambda: stacks/search_stack.py tags_code), else the checkout's"""
    for path in (os.path.join(_here, "layout.py"), os.path.join(_here, "..", "..", "stacks", "layout.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_pai_layout_tags", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("layout.py")


L = _layout()


def _s3_put():
    """scripts/s3_put.py next to this file, else the checkout's"""
    for path in (os.path.join(_here, "s3_put.py"), os.path.join(_here, "..", "..", "scripts", "s3_put.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_pai_s3_put_tags", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("s3_put.py")


s3_put = _s3_put()
# The base schema with the deployment's tag_extension.json
SCHEMA = tag_schema.load()
SCHEMA_SHA256 = tag_schema.digest(SCHEMA)
OUTPUT_SCHEMA = tag_schema.json_schema(SCHEMA)
# The caption job's tags use the same prompt rules
PROMPT = tag_schema.prompt(SCHEMA)

s3 = boto3.client("s3")
bedrock = boto3.client(
    "bedrock-runtime",
    config=Config(
        connect_timeout=BEDROCK_CONNECT_S,
        read_timeout=BEDROCK_READ_S,
        # total_max_attempts counts the first call too; max_attempts does not
        retries={"total_max_attempts": BEDROCK_ATTEMPTS, "mode": "adaptive"},
    ),
)


def _fingerprint(caption: str) -> str:
    return tag_schema.fingerprint(caption, PROMPT_VERSION, SCHEMA["schema_version"], SCHEMA_SHA256, MODEL_ID)


def _get_json(key: str):
    """(content, ETag). (None, None) if missing"""
    try:
        resp = s3.get_object(Bucket=BUCKET, Key=key)
    except ClientError as e:
        if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
            return None, None
        raise
    return json.loads(resp["Body"].read()), resp.get("ETag")


def caption_class(key: str) -> str:
    """The captions file's PII class, which its tags keep, as they are words about the caption: its pai-pii tag, else
    the highest class (an untagged object counts as unredacted)"""
    try:
        tags = s3.get_object_tagging(Bucket=BUCKET, Key=key).get("TagSet") or []
    except ClientError as e:
        log.warning(
            "%s: its %s tag is not readable (%s): the tags get %s",
            key,
            L.PII_TAG,
            e.response.get("Error", {}).get("Code"),
            L.PII_CLASSES[0],
        )
        return L.PII_CLASSES[0]
    cls = next((t.get("Value") for t in tags if isinstance(t, dict) and t.get("Key") == L.PII_TAG), None)
    return cls if cls in L.PII_CLASSES else L.PII_CLASSES[0]


def _etag(key: str):
    try:
        return s3.head_object(Bucket=BUCKET, Key=key).get("ETag")
    except ClientError as e:
        if e.response["Error"]["Code"] in ("NoSuchKey", "404", "NotFound"):
            return None
        raise


def extract_tags(caption: str, window_s=None) -> dict:
    """One caption -> validated tags, with relation times inside window_s seconds.
    A refusal, a cut-off or invalid JSON raises an exception"""
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        # Thinking tokens count in max_tokens: keep it well above the output (a few hundred tokens)
        "max_tokens": 16000,
        # A simple classification, so thinking stays short even when it is always on
        "output_config": {
            "effort": "low",
            "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
        },
        "messages": [{"role": "user", "content": tag_schema.with_caption(PROMPT, caption)}],
    }
    resp = bedrock.invoke_model(
        modelId=MODEL_ID, contentType="application/json", accept="application/json", body=json.dumps(body)
    )
    result = json.loads(resp["body"].read())
    stop = result.get("stop_reason")
    if stop != "end_turn":
        detail = result.get("stop_details") or {}
        raise RuntimeError(f"stop_reason={stop} {detail.get('category') or ''}".strip())
    texts = [b.get("text", "") for b in result.get("content", []) if b.get("type") == "text"]
    if not texts:
        raise RuntimeError("no text block in response")
    return tag_schema.validate(SCHEMA, json.loads("".join(texts)), window_s=window_s)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _ts(value):
    """ISO time -> aware datetime (no time zone means UTC). None if invalid"""
    try:
        t = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def tags_key_of(captions_key: str) -> tuple[str, str, int]:
    """(The tags key, the clip file <camera>.mp4, the window in s) of a clip's <camera>.captions.json.
    ValueError for any other key"""
    p = L.parse_clip_file("datalake", captions_key)
    if not p or p["kind"] != "captions.json":
        raise ValueError(f"not a clips/…/clip=<NNNNNN>/<camera>.captions.json key: {str(captions_key)[:200]!r}")
    return captions_key[: -len("captions.json")] + "tags.json", f"{p['camera']}.mp4", int(p["window"][:-1])


def process(captions_key: str, force_before=None, deadline=None) -> dict:
    """Tag one captions file. force_before (ISO time) tags again a clip tagged before it, so a rerun resumes"""
    cutoff = _ts(force_before) if force_before is not None else None
    if force_before is not None and cutoff is None:
        raise ValueError(f"force_before must be an ISO 8601 time, got {force_before!r}")
    tags_key, clip_name, window_s = tags_key_of(captions_key)
    prefix = captions_key.rsplit("/", 1)[0]

    captions, source_etag = _get_json(captions_key)
    if captions is None:
        raise FileNotFoundError(f"s3://{BUCKET}/{captions_key} not found")
    previous, _ = _get_json(tags_key)
    previous = previous if isinstance(previous, dict) else {}
    prev_clips = previous.get("clips") if isinstance(previous.get("clips"), dict) else {}

    clips_out, errors, todo, current = {}, {}, [], {}
    caps = captions if isinstance(captions, dict) else {}
    entries = caps.get("clips") if isinstance(caps.get("clips"), list) else []
    # Only the clip's first entry (each more costs a Bedrock call), and only a caption that counts
    cap = L.caption_text({**caps, "clips": entries[:MAX_CLIPS]}, clip_name)
    skipped = int(cap is None)
    if cap is not None:
        name, cap = clip_name, cap.strip()[:MAX_CAPTION_CHARS]
        fp = current[name] = _fingerprint(cap)
        old = prev_clips.get(name)
        done_at = _ts(old.get("extracted_at")) if isinstance(old, dict) else None
        if (
            isinstance(old, dict)
            and old.get("fingerprint") == fp
            and (cutoff is None or (done_at is not None and done_at >= cutoff))
        ):
            clips_out[name] = old
        else:
            todo.append((name, cap, fp))

    def run(item):
        name, cap, fp = item
        if deadline is not None and deadline() < RESERVE_MS:
            return name, None, "deferred"
        try:
            tags, gone = tag_schema.ground(extract_tags(cap, window_s), cap)  # no road-user kind that cap does not name
            marks = {"ungrounded": gone} if gone else {}
            return name, {"fingerprint": fp, "tags": tags, "extracted_at": _now(), **marks}, None
        except Exception as e:  # record per clip and go on
            log.exception("tagging failed: %s/%s", prefix, name)
            return name, None, f"{type(e).__name__}: {str(e)[:300]}"

    fps = {name: fp for name, _, fp in todo}

    def keep_previous(name):
        # Not if the caption changed: old tags must not be indexed with a new caption
        old = prev_clips.get(name)
        if isinstance(old, dict) and old.get("fingerprint") == fps[name]:
            clips_out[name] = old

    unchanged, tagged, deferred = len(clips_out), 0, set()
    with ThreadPoolExecutor(max_workers=max(1, WORKERS)) as pool:
        for name, entry, err in pool.map(run, todo):
            if entry is not None:
                clips_out[name] = entry
                tagged += 1
            elif err == "deferred":
                deferred.add(name)
                keep_previous(name)
            else:
                errors[name] = err
                keep_previous(name)

    # A duplicate delivery of the event may have written first: take its entries of the current captions that are new
    # or newer
    latest, _ = _get_json(tags_key)
    latest = latest if isinstance(latest, dict) else {}
    if latest and latest != previous and isinstance(latest.get("clips"), dict):
        for name, ent in latest["clips"].items():
            if not isinstance(ent, dict) or ent.get("fingerprint") != current.get(name):
                continue
            mine = clips_out.get(name)
            t_new, t_mine = _ts(ent.get("extracted_at")), _ts((mine or {}).get("extracted_at"))
            if mine is None or (t_new is not None and (t_mine is None or t_new > t_mine)):
                clips_out[name] = ent
                errors.pop(name, None)
                deferred.discard(name)

    doc = tag_schema.tags_file(
        SCHEMA, SCHEMA_SHA256, PROMPT_VERSION, MODEL_ID, captions_key, source_etag, clips_out, errors
    )
    changed = any(doc.get(k) != latest.get(k) for k in doc) if latest else True
    # A captions file written again during the run: its newer event tags it, and old tags must not overwrite newer ones
    superseded = changed and _etag(captions_key) != source_etag
    if changed and not superseded:
        # The run is the captions' run, else this writer
        run = caps.get("run_id") if isinstance(caps.get("run_id"), str) else "tags-lambda"
        s3_put.put(
            s3,
            BUCKET,
            tags_key,
            body=json.dumps(doc, indent=1, ensure_ascii=False).encode("utf-8"),
            pii=caption_class(captions_key),
            run=run if s3_put.valid_run(run) else "tags-lambda",
            content_type="application/json",
        )
    summary = {
        "captions_key": captions_key,
        "tags_key": tags_key,
        "tagged": tagged,
        "unchanged": unchanged,
        "skipped": skipped,  # no caption that counts: its earlier tags leave the file
        "failed": len(errors),
        "deferred": len(deferred),
        "written": changed and not superseded,
        "superseded": superseded,
    }
    if force_before:
        summary["force_before"] = force_before
    log.info(json.dumps(summary))
    return summary


def captions_keys(clips_prefix: str) -> list[str]:
    """Every <camera>.captions.json under a drive's window folder clips/source=…/drive_id=…/window=<L>s/.
    ValueError for any other prefix"""
    p = L.parse_key("datalake", clips_prefix)
    if not p or p["template"] != "clips":
        raise ValueError(f"not a drive's clips/source=…/drive_id=…/window=…/ folder: {str(clips_prefix)[:200]!r}")
    out = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=clips_prefix):
        for o in page.get("Contents") or []:
            got = L.parse_clip_file("datalake", o["Key"])
            if got and got["kind"] == "captions.json":
                out.append(o["Key"])
    return sorted(out)


def process_drive(clips_prefix: str, force_before=None, deadline=None) -> dict:
    """process() of each captions file of a drive's window folder; the files left at the time limit count as deferred"""
    keys = captions_keys(clips_prefix)
    out = {
        "clips_prefix": clips_prefix,
        "files": len(keys),
        "tagged": 0,
        "unchanged": 0,
        "skipped": 0,
        "failed": 0,
        "deferred": 0,
        "written": 0,
        "superseded": 0,
    }
    for i, key in enumerate(keys):
        if deadline is not None and deadline() < RESERVE_MS:
            out["deferred"] += len(keys) - i
            break
        one = process(key, force_before=force_before, deadline=deadline)
        for k in ("tagged", "unchanged", "skipped", "failed", "deferred", "written", "superseded"):
            out[k] += int(one[k])
    if force_before:
        out["force_before"] = force_before
    return out


def handler(event, context):
    deadline = context.get_remaining_time_in_millis if context else None
    force_before = None
    if "detail" in event:  # EventBridge (S3 Object Created)
        bucket = event["detail"]["bucket"]["name"]
        if bucket != BUCKET:
            raise ValueError(f"unexpected bucket {bucket}")
        key = urllib.parse.unquote(event["detail"]["object"]["key"])  # keys hold no '%' or '+' (layout.py)
    else:  # a manual call (search tags --drive)
        key = event.get("captions_key")
        force_before = event.get("force_before") or (_now() if event.get("force") else None)
    t0 = time.time()
    if "detail" not in event and event.get("clips_prefix") is not None:
        summary = process_drive(event["clips_prefix"], force_before=force_before, deadline=deadline)
    else:
        summary = process(key, force_before=force_before, deadline=deadline)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    if summary["superseded"] and "files" not in summary:  # one file (a drive's call ends below)
        log.info("the captions file changed during the run; its newer event will tag it")
        return summary
    if summary["deferred"] or summary["failed"]:
        # Raise, so the Lambda async retry does the rest. An event out of retries goes to the failure queue (TagsFailed)
        raise RuntimeError(
            f"incomplete: {summary['deferred']} deferred, {summary['failed']} failed: {json.dumps(summary)}"
        )
    return summary

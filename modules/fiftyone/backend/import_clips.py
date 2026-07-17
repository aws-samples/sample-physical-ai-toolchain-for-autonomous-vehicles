"""
Incremental import of AV clips from AOSS into FiftyOne dataset.

Designed to run every 30 minutes via systemd timer. Idempotent:
- Skips clips already in the dataset (by clip_id)
- Only adds new clips found in AOSS
- Recomputes UMAP only when new clips are added
- Never deletes existing samples

Manual run: python /opt/fiftyone/app/scripts/import_clips.py
Force full rebuild: python /opt/fiftyone/app/scripts/import_clips.py --full

AOSS indexes:
  av-clips-metadata  — BM25 + structured fields
  av-clips-visual    — kNN 768D Cosmos-Embed1
  av-clips-caption   — kNN 1536D Cohere Embed v4 (tag fields)
"""
import os
import sys
import json
import logging
import time
import numpy as np
import boto3
import fiftyone as fo
import fiftyone.brain as fob
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("import-clips")

OPENSEARCH_ENDPOINT = os.environ.get("OPENSEARCH_ENDPOINT", "")
if OPENSEARCH_ENDPOINT:
    OPENSEARCH_ENDPOINT = OPENSEARCH_ENDPOINT.replace('https://', '').replace('http://', '').rstrip('/')
REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-2")
METADATA_INDEX = os.environ.get("AOSS_INDEX_METADATA", "av-clips-metadata")
VISUAL_INDEX = os.environ.get("AOSS_INDEX_VISUAL", "av-clips-visual")
CAPTION_INDEX = os.environ.get("AOSS_INDEX_CAPTION", "av-clips-caption")
S3_MOUNT = os.environ.get("S3_MOUNT", "/opt/fiftyone/s3curate")
OUTPUT_BUCKET_NAME = os.environ.get("OUTPUT_BUCKET", "")
DATASET_NAME = f"av-clips-{REGION}"


def get_auth():
    """Fresh SigV4 auth every call — never cache."""
    creds = boto3.Session().get_credentials().get_frozen_credentials()
    return AWS4Auth(creds.access_key, creds.secret_key, REGION, "aoss", session_token=creds.token)


def get_client():
    if not OPENSEARCH_ENDPOINT:
        raise RuntimeError("OPENSEARCH_ENDPOINT not set")
    return OpenSearch(
        hosts=[{"host": OPENSEARCH_ENDPOINT, "port": 443}],
        http_auth=get_auth(),
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
    )


def scroll_all(client, index, source_fields, id_field="clip_id"):
    """Generic search_after pagination. Returns list of _source dicts."""
    page_size = 500
    all_docs = []
    search_after = None

    while True:
        body = {
            "query": {"match_all": {}},
            "size": page_size,
            "sort": [{id_field: {"order": "asc"}}],
            "_source": source_fields,
        }
        if search_after:
            body["search_after"] = search_after

        resp = client.search(index=index, body=body)
        hits = resp["hits"]["hits"]
        if not hits:
            break

        for hit in hits:
            all_docs.append(hit["_source"])
        search_after = hits[-1]["sort"]

        if len(hits) < page_size:
            break

    return all_docs


def get_existing_clip_ids(dataset):
    """Get set of clip_ids already in the FiftyOne dataset."""
    if not dataset or len(dataset) == 0:
        return set()
    return set(dataset.values("clip_id"))


def build_sample(doc):
    """Create a FiftyOne Sample from an AOSS metadata doc."""
    clip_id = doc.get("clip_id", "unknown")

    video_url_s3 = doc.get("video_url", "")
    if video_url_s3 and OUTPUT_BUCKET_NAME:
        video_path = video_url_s3.replace(f"s3://{OUTPUT_BUCKET_NAME}/", f"{S3_MOUNT}/")
    else:
        video_path = f"{S3_MOUNT}/av-curate-output/clips/{clip_id}.mp4"

    sample = fo.Sample(filepath=video_path)
    sample["clip_id"] = clip_id
    sample["chunk_id"] = doc.get("chunk_id")
    sample["country"] = doc.get("country")
    sample["duration_sec"] = doc.get("duration_sec")
    sample["source_clip_id"] = doc.get("source_clip_id")
    sample["source_chunk"] = doc.get("source_chunk")

    nc = doc.get("ncore_convertible")
    sample["ncore_convertible"] = bool(nc) if nc is not None else True
    sample["ncore_v4_ready"] = bool(doc.get("ncore_v4_ready", False))

    captions = doc.get("all_captions", [])
    sample["caption"] = " | ".join(captions) if isinstance(captions, list) else (captions or "")

    return sample


TAG_FIELDS = [
    "tag_weather", "tag_time_of_day", "tag_road_type", "tag_ego_maneuver",
    "tag_traffic_density", "tag_scene_complexity",
    "tag_has_pedestrians", "tag_has_cyclists", "tag_has_vulnerable_road_users",
    "tag_critical_objects", "tag_risk_indicators", "tag_infrastructure",
]


def apply_tags(dataset, client, clip_ids):
    """Backfill tag fields from AOSS metadata index onto specific samples."""
    if not clip_ids:
        return

    all_tags = scroll_all(client, METADATA_INDEX, ["clip_id"] + TAG_FIELDS)
    clip_tags = {d["clip_id"]: d for d in all_tags if d.get("clip_id") in clip_ids}

    tagged = 0
    view = dataset.match({"clip_id": {"$in": list(clip_ids)}})
    for sample in view.iter_samples(autosave=True, progress=False):
        cid = sample.get_field("clip_id")
        tags = clip_tags.get(cid)
        if tags:
            for field in TAG_FIELDS:
                value = tags.get(field)
                if value is not None:
                    sample[field] = value
            tagged += 1

    if tagged:
        dataset.add_dynamic_sample_fields()
        logger.info("Tagged %d new samples with structured fields", tagged)


def recompute_umap(dataset, client):
    """Recompute UMAP visualization with all current embeddings."""
    logger.info("Fetching vectors from %s for UMAP...", VISUAL_INDEX)
    all_vectors = scroll_all(client, VISUAL_INDEX, ["clip_id", "cosmos_embed1"])
    clip_vectors = {d["clip_id"]: d["cosmos_embed1"] for d in all_vectors if d.get("cosmos_embed1")}

    clip_ids_in_order = dataset.values("clip_id")
    embeddings_list = []
    missing = 0
    for cid in clip_ids_in_order:
        vec = clip_vectors.get(cid)
        if vec is not None:
            embeddings_list.append(vec)
        else:
            embeddings_list.append([0.0] * 768)
            missing += 1

    if missing:
        logger.warning("Missing vectors for %d / %d clips", missing, len(clip_ids_in_order))

    embeddings_array = np.array(embeddings_list, dtype=np.float32)
    logger.info("Computing UMAP on %d × %d...", *embeddings_array.shape)

    t0 = time.time()
    fob.compute_visualization(
        dataset,
        embeddings=embeddings_array,
        method="umap",
        seed=51,
        brain_key="clip_viz",
        overwrite=True,
    )
    logger.info("UMAP complete in %.1fs", time.time() - t0)


def main():
    full_rebuild = "--full" in sys.argv

    if not OPENSEARCH_ENDPOINT:
        logger.error("OPENSEARCH_ENDPOINT not set — cannot import")
        sys.exit(1)

    logger.info("Connecting to AOSS: %s", OPENSEARCH_ENDPOINT)
    client = get_client()

    # Fetch all metadata from AOSS
    source_fields = [
        "clip_id", "chunk_id", "country", "all_captions", "video_url",
        "duration_sec", "source_clip_id", "source_chunk",
        "ncore_convertible", "ncore_v4_ready",
    ]
    docs = scroll_all(client, METADATA_INDEX, source_fields)

    if not docs:
        logger.info("No clips in AOSS — nothing to import")
        return

    aoss_clip_ids = {d["clip_id"] for d in docs if d.get("clip_id")}
    logger.info("AOSS has %d clips", len(aoss_clip_ids))

    # Get or create dataset
    if full_rebuild and fo.dataset_exists(DATASET_NAME):
        fo.delete_dataset(DATASET_NAME)
        logger.info("--full: deleted existing dataset for clean rebuild")

    if fo.dataset_exists(DATASET_NAME):
        dataset = fo.load_dataset(DATASET_NAME)
        existing_ids = get_existing_clip_ids(dataset)
        logger.info("Dataset '%s' has %d existing samples", DATASET_NAME, len(existing_ids))
    else:
        dataset = fo.Dataset(DATASET_NAME, persistent=True)
        existing_ids = set()
        logger.info("Created new dataset '%s'", DATASET_NAME)

    # Find new clips to import
    new_ids = aoss_clip_ids - existing_ids
    if not new_ids:
        logger.info("No new clips to import — dataset is up to date (%d samples)", len(dataset))
        return

    logger.info("Importing %d new clips (skipping %d existing)", len(new_ids), len(existing_ids))

    # Build and add samples for new clips only
    new_docs = [d for d in docs if d.get("clip_id") in new_ids]
    samples = [build_sample(doc) for doc in new_docs]
    dataset.add_samples(samples)
    logger.info("Added %d new samples → total: %d", len(samples), len(dataset))

    # Compute metadata for new samples only
    new_view = dataset.match({"clip_id": {"$in": list(new_ids)}})
    logger.info("Computing metadata for %d new samples...", len(new_view))
    new_view.compute_metadata()

    # Apply tags to new samples
    apply_tags(dataset, client, new_ids)

    # Recompute UMAP (needs all embeddings — can't do incremental)
    recompute_umap(dataset, client)

    logger.info("Import complete: %d total samples in '%s'", len(dataset), DATASET_NAME)


if __name__ == "__main__":
    main()

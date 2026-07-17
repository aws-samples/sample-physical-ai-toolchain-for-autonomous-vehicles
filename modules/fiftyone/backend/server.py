import fiftyone as fo
import os
import time
import logging
import sys

import boto3
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth

logging.basicConfig(level=logging.INFO, stream=sys.stdout)
logger = logging.getLogger("fiftyone-server")

# AOSS + region config must be defined before DATASET_NAME (which derives from AOSS_REGION)
AOSS_HOST = os.environ.get("OPENSEARCH_ENDPOINT", "")
AOSS_HOST = AOSS_HOST.replace('https://', '').replace('http://', '').rstrip('/')
AOSS_REGION = os.environ["AWS_DEFAULT_REGION"]

CAPTION_INDEX = os.environ.get("AOSS_INDEX_CAPTION", "av-clips-caption")
DATASET_NAME = f"av-clips-{AOSS_REGION}"

if fo.dataset_exists(DATASET_NAME):
    dataset = fo.load_dataset(DATASET_NAME)
    logger.info("Loaded existing dataset '%s'", DATASET_NAME)
else:
    dataset = fo.Dataset(DATASET_NAME, persistent=True)
    logger.info("Created new dataset '%s'", DATASET_NAME)

# Start media proxy (port 5152) — serves fresh S3 presigned URLs for video thumbnails
from media_proxy import start_media_proxy
start_media_proxy()


def _get_aoss_client():
    """SigV4 AOSS client — fresh credentials every call."""
    creds = boto3.Session().get_credentials().get_frozen_credentials()
    auth = AWS4Auth(
        creds.access_key, creds.secret_key, AOSS_REGION, "aoss",
        session_token=creds.token,
    )
    return OpenSearch(
        hosts=[{"host": AOSS_HOST, "port": 443}],
        http_auth=auth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        timeout=30,
    )


# Empty default — CDK UserData injects the resolved /idp/fiftyone/output-bucket value.
ANNOTATION_BUCKET = os.environ.get("ANNOTATION_BUCKET", "")


def _reload_annotations_from_s3():
    """Reload CVAT annotations from S3 for completed clips into the av-multisensor dataset."""
    if not AOSS_HOST:
        return

    ms_name = "av-multisensor"
    if not fo.dataset_exists(ms_name):
        logger.info("[startup] No av-multisensor dataset — skipping annotation reload")
        return

    import json
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "plugins", "av-search"))
    from cvat_client import parse_cvat_xml, load_annotations_into_sample

    client = _get_aoss_client()
    resp = client.search(
        index=CAPTION_INDEX,
        body={
            "size": 10000,
            "_source": ["clip_id", "cvat_task_ids", "annotation_s3_path"],
            "query": {"term": {"annotation_status": "complete"}},
        },
    )
    hits = resp["hits"]["hits"]
    if not hits:
        logger.info("[startup] No completed annotations in AOSS")
        return

    from fiftyone import ViewField as F

    s3 = boto3.client("s3", region_name=AOSS_REGION)
    ms_dataset = fo.load_dataset(ms_name)
    loaded = 0

    for hit in hits:
        src = hit["_source"]
        clip_id = src["clip_id"]
        try:
            task_ids = json.loads(src.get("cvat_task_ids", "{}"))
        except (json.JSONDecodeError, TypeError):
            continue

        for camera in task_ids:
            try:
                obj = s3.get_object(
                    Bucket=ANNOTATION_BUCKET,
                    Key=f"annotations/{clip_id}/{camera}_cvat.xml",
                )
                xml_bytes = obj["Body"].read()
                parsed = parse_cvat_xml(xml_bytes)
                if not parsed:
                    continue

                view = ms_dataset.select_group_slices(camera).match(
                    F("clip_id") == clip_id
                )
                if len(view) == 0:
                    continue
                sample = view.first()
                load_annotations_into_sample(sample, parsed)
                loaded += 1
            except Exception as e:
                logger.warning("[startup] Annotation reload failed for %s/%s: %s", clip_id, camera, e)

    logger.info("[startup] Reloaded annotations for %d camera-clips", loaded)


try:
    _reload_annotations_from_s3()
except Exception as e:
    print(f"[startup] Annotation reload failed (non-fatal): {e}")

# Default layout: Samples on left, Embeddings (clip_viz) on right
default_spaces = fo.Space(
    children=[
        fo.Space(children=[fo.Panel(type="Samples", pinned=True)]),
        fo.Space(children=[fo.Panel(
            type="Embeddings",
            pinned=True,
            state=dict(brainResult="clip_viz"),
        )]),
    ],
    orientation="horizontal",
)

# Configurable bind host; loopback by default (SSH tunnel access)
_bind_host = os.environ.get("IDP_BIND_HOST", "127.0.0.1")

session = fo.launch_app(dataset, port=5151, address=_bind_host, remote=True, spaces=default_spaces)
logger.info("FiftyOne app launched on port 5151")

# Pre-warm Cosmos-Embed1 encoder on GPU
try:
    from cosmos_encoder import get_encoder
    encoder = get_encoder()
    logger.info("Cosmos-Embed1 encoder pre-warmed: ready=%s", encoder.is_ready())
except Exception:
    logger.exception("Failed to pre-warm Cosmos encoder (visual search will be unavailable)")

while True:
    time.sleep(60)

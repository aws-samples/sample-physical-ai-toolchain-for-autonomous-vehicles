"""
Media proxy — serves S3 assets via fresh presigned URL redirects.
Runs on port 5152 alongside FiftyOne (:5151).

Routes:
  GET /media/<clip_id>
      → 302 to PAI dataset bucket: extracted/camera_front_wide_120fov/<clip_id>.mp4

  GET /ncore/<clip_id>/projection/<image_name>
      → 302 to NCore output bucket: ncore-v4-validation/pai_<clip_id>/projection_images/<image_name>
      (only active when NCORE_OUTPUT_BUCKET_NAME is set)
"""

import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

import os

import boto3

logger = logging.getLogger("media-proxy")

S3_BUCKET = os.environ["PAI_DATASET_BUCKET_NAME"]       # injected by CDK UserData / systemd
NCORE_BUCKET = os.environ.get("NCORE_OUTPUT_BUCKET_NAME", "")  # optional — NCore stack
S3_REGION = os.environ["AWS_DEFAULT_REGION"]
VIDEO_PREFIX = "extracted/camera_front_wide_120fov"
PROXY_PORT = 5152


class MediaHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path).path
        parts = path.strip("/").split("/")

        # Route: /media/<clip_id>
        if len(parts) == 2 and parts[0] == "media":
            clip_id = parts[1]
            self._presign_redirect(
                bucket=S3_BUCKET,
                key=f"{VIDEO_PREFIX}/{clip_id}.mp4",
                label=clip_id,
            )

        # Route: /ncore/<clip_id>/projection/<image_name>
        elif len(parts) == 4 and parts[0] == "ncore" and parts[2] == "projection":
            clip_id, image_name = parts[1], parts[3]
            if not NCORE_BUCKET:
                logger.warning("NCORE_OUTPUT_BUCKET_NAME not set — NCore media route unavailable")
                self.send_response(503)
                self.end_headers()
                return
            self._presign_redirect(
                bucket=NCORE_BUCKET,
                key=f"ncore-v4-validation/pai_{clip_id}/projection_images/{image_name}",
                label=f"{clip_id}/{image_name}",
            )

        else:
            self.send_response(404)
            self.end_headers()

    def _presign_redirect(self, bucket: str, key: str, label: str):
        try:
            s3 = boto3.client("s3", region_name=S3_REGION)
            url = s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": key},
                ExpiresIn=3600,
            )
            self.send_response(302)
            self.send_header("Location", url)
            self.end_headers()
        except Exception as e:
            logger.error("Failed to generate presigned URL for %s: %s", label, e)
            self.send_response(500)
            self.end_headers()

    def log_message(self, format, *args):
        pass  # suppress access logs


def start_media_proxy():
    """Start media proxy in a background daemon thread."""
    # Configurable bind host; loopback by default (SSH tunnel access)
    bind_host = os.environ.get("IDP_BIND_HOST", "127.0.0.1")
    server = HTTPServer((bind_host, PROXY_PORT), MediaHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    logger.info("Media proxy started on port %d (NCORE_BUCKET=%s)",
                PROXY_PORT, NCORE_BUCKET or "not set")
    return server

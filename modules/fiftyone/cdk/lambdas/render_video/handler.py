"""render_video Lambda — draws 2D bounding boxes on camera frames, encodes to mp4.

Called per camera by Step Functions Map. For one camera:
1. Download camera JPEG frames from S3 (from the CVAT export)
2. Draw 2D bounding boxes from annotation JSON
3. ffmpeg encode frames → mp4
4. Upload mp4 to output S3 bucket

Input:
  {
    "clip_id": "pai_...",
    "camera": "front_wide",
    "source_bucket": "av-annotations-...",
    "source_prefix": "cvat-exports/pai_.../related_images/",
    "annotations_key": "cvat-exports/pai_.../fetchback.json",
    "output_bucket": "av-annotations-...",
    "output_key": "annotation-videos/pai_.../front_wide.mp4",
    "n_frames": 30,
    "resolution": [1920, 1080]
  }
"""

import json
import logging
import os
import subprocess
import glob
from pathlib import Path

import boto3
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")

# Label → color mapping
LABEL_COLORS = {
    "Car":        (255, 0, 0),
    "Truck":      (0, 0, 255),
    "Bus":        (0, 128, 255),
    "Pedestrian": (0, 255, 0),
    "Cyclist":    (255, 255, 0),
    "Animal":     (255, 128, 0),
    "Misc":       (200, 200, 200),
}
DEFAULT_COLOR = (255, 255, 255)


def _draw_detections(img: Image.Image, detections: list, resolution: tuple) -> Image.Image:
    """Draw 2D bounding boxes on a PIL image."""
    draw = ImageDraw.Draw(img)
    W, H = resolution

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = det["label"]
        color = LABEL_COLORS.get(label, DEFAULT_COLOR)

        # Draw box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        # Draw label text
        text = "%s" % label
        try:
            # Small font background
            bbox = draw.textbbox((x1, y1 - 14), text)
            draw.rectangle(bbox, fill=color)
            draw.text((x1, y1 - 14), text, fill=(0, 0, 0))
        except Exception:
            draw.text((x1, y1 - 10), text, fill=color)

    return img


def _cleanup_tmp():
    for pattern in ["/tmp/*.jpg", "/tmp/*.png", "/tmp/*.mp4", "/tmp/*.json"]:
        for f in glob.glob(pattern):
            try:
                os.remove(f)
            except OSError:
                pass


def handler(event, context):
    clip_id = event["clip_id"]
    camera = event["camera"]
    source_bucket = event["source_bucket"]
    source_prefix = event["source_prefix"]
    annotations_key = event["annotations_key"]
    output_bucket = event["output_bucket"]
    output_key = event["output_key"]
    n_frames = event["n_frames"]
    resolution = tuple(event.get("resolution", [1920, 1080]))

    try:
        # 1. Download annotations JSON
        logger.info("Downloading annotations from s3://%s/%s", source_bucket, annotations_key)
        resp = s3.get_object(Bucket=source_bucket, Key=annotations_key)
        annotations = json.loads(resp["Body"].read())

        # 2. Process each frame
        frames_dir = Path("/tmp/frames")
        frames_dir.mkdir(exist_ok=True)

        for frame_idx in range(n_frames):
            # Download camera frame
            frame_key = "%s%06d_pcd/%s.jpg" % (source_prefix, frame_idx, camera)
            local_frame = frames_dir / ("%06d.jpg" % frame_idx)

            try:
                s3.download_file(source_bucket, frame_key, str(local_frame))
            except Exception as e:
                logger.warning("Frame %d missing: %s", frame_idx, e)
                # Create black frame as placeholder
                img = Image.new("RGB", resolution, (0, 0, 0))
                img.save(str(local_frame), quality=90)
                continue

            # Load and draw detections
            img = Image.open(str(local_frame))

            # Get detections for this frame + camera
            frame_data = annotations["frames"][frame_idx] if frame_idx < len(annotations["frames"]) else None
            if frame_data:
                dets = frame_data.get("detections_2d", {}).get(camera, [])
                if dets:
                    img = _draw_detections(img, dets, resolution)

            # Save annotated frame
            img.save(str(local_frame), quality=90)

        # 3. ffmpeg encode → mp4
        output_path = "/tmp/output.mp4"
        ffmpeg_cmd = [
            "/opt/bin/ffmpeg", "-y",
            "-framerate", "10",  # LiDAR runs at 10 Hz
            "-i", str(frames_dir / "%06d.jpg"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "23",
            "-preset", "fast",
            output_path,
        ]
        logger.info("Running ffmpeg: %s", " ".join(ffmpeg_cmd))
        # Fully static ffmpeg command (literal flags + /tmp paths); no event/external input
        # reaches argv, and it is delivered as list args (shell=False). ARCC BSC1.
        result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, timeout=120)  # nosec B603  # list args, static command  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
        if result.returncode != 0:
            raise RuntimeError("ffmpeg failed: %s" % result.stderr[-500:])

        video_size = os.path.getsize(output_path)
        logger.info("Video encoded: %d bytes", video_size)

        # 4. Upload to S3
        s3.upload_file(output_path, output_bucket, output_key)
        logger.info("Uploaded s3://%s/%s", output_bucket, output_key)

        return {
            "clip_id": clip_id,
            "camera": camera,
            "status": "success",
            "video_size_bytes": video_size,
            "n_frames": n_frames,
            "output": "s3://%s/%s" % (output_bucket, output_key),
        }

    except Exception as e:
        logger.exception("Render failed for %s/%s", clip_id, camera)
        return {
            "clip_id": clip_id,
            "camera": camera,
            "status": "error",
            "reason": str(e),
        }
    finally:
        _cleanup_tmp()

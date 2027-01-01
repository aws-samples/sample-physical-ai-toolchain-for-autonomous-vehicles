#!/usr/bin/env python3
"""qc.py: the quality check of a drive recording (Stage 2, the AWS Batch quality gate): the video opens and decodes,
its fps, resolution and duration are in range, and its frame times have no gaps and do not go back.

  python3 qc.py --local-file video.mp4
  python3 qc.py --bucket <restricted> --catalog <data lake> --key raw/source=<s>/drive_id=<id>/<cam>.mp4
      The EventBridge rule's PAI_EVENT_TIME and PAI_EVENT_ID give the run ID. A PASS goes to
      validated/…/<cam>.mp4.qc.json, which starts split; a FAIL to quarantine/.
Exit codes: 0 PASS, 1 FAIL, 2 a key, drive or record that the job refuses (nothing written).
"""

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time
import urllib.parse
from fractions import Fraction

# Valid ranges (defaults for vehicle cameras; adjust them to the sensor specification)
MIN_DURATION_S = 1.0
FPS_RANGE = (5.0, 120.0)
MIN_RESOLUTION = (320, 240)
SAMPLE_FRAMES = 60  # the number of frames from the start that the check decodes
MAX_TS_GAP_FACTOR = 3.0  # a frame interval above 3 times the nominal one is a "dropped frame"


def check_video(path: str) -> dict:
    import av

    result = {"file": path, "checks": {}, "verdict": "PASS", "reasons": []}

    def fail(reason: str):
        result["verdict"] = "FAIL"
        result["reasons"].append(reason)

    # --- 1. Container and stream health ---
    try:
        # mp4 input only (raw/*.mp4): do not let the content select the demuxer (do not open nested HLS reads)
        container = av.open(path, format="mp4")
    except Exception as e:
        fail(f"container_unreadable: {e}")
        return result

    vstreams = [s for s in container.streams if s.type == "video"]
    result["checks"]["video_streams"] = len(vstreams)
    if not vstreams:
        fail("no_video_stream")
        return result
    vs = vstreams[0]

    # --- 2. Metadata ranges ---
    fps = float(vs.average_rate or 0)
    dur = float((container.duration or 0) / 1_000_000)
    w, h = vs.codec_context.width, vs.codec_context.height
    result["checks"].update(
        {"fps": fps, "duration_s": round(dur, 2), "width": w, "height": h, "codec": vs.codec_context.name}
    )
    if not (FPS_RANGE[0] <= fps <= FPS_RANGE[1]):
        fail(f"fps_out_of_range: {fps}")
    if dur < MIN_DURATION_S:
        fail(f"too_short: {dur}s")
    if w < MIN_RESOLUTION[0] or h < MIN_RESOLUTION[1]:
        fail(f"resolution_too_low: {w}x{h}")

    # --- 3. Decode check + timestamp continuity ---
    decoded, ts_anomalies, prev_pts = 0, 0, None
    expected_gap = 1.0 / fps if fps > 0 else None
    tb = float(vs.time_base or Fraction(1, 90000))
    try:
        for frame in container.decode(vs):
            decoded += 1
            if frame.pts is not None and prev_pts is not None and expected_gap:
                gap = (frame.pts - prev_pts) * tb
                if gap <= 0 or gap > expected_gap * MAX_TS_GAP_FACTOR:
                    ts_anomalies += 1
            if frame.pts is not None:
                prev_pts = frame.pts
            if decoded >= SAMPLE_FRAMES:
                break
    except Exception as e:
        fail(f"decode_error_at_frame_{decoded}: {e}")
    result["checks"]["decoded_frames"] = decoded
    result["checks"]["timestamp_anomalies"] = ts_anomalies
    if decoded == 0:
        fail("no_decodable_frames")
    if ts_anomalies > 0:
        fail(f"timestamp_anomalies: {ts_anomalies}")

    container.close()
    return result


def drive_catalog():
    """scripts/drive_catalog.py next to this file (the job's /tmp), else in the checkout, by path."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "drive_catalog.py"), os.path.join(here, "..", "..", "scripts", "drive_catalog.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_pai_drive_catalog", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("drive_catalog.py")


def run_job(s3, bucket: str, catalog: str, key: str, env=None) -> int:
    """QC of one uploaded video of the restricted bucket: the fence, the run records, the check, its verdict in
    validated/ or quarantine/ (under 128 KB, so it is readable) and the final status."""
    dc = drive_catalog()
    L, RC = dc.L, dc.RC
    key = urllib.parse.unquote(key or "")
    p = L.parse_key("restricted", key)
    if not p or p["template"] != "raw" or not p["path"].endswith(".mp4"):
        print(f"unexpected key: {key[:200]!r} (raw/source=<s>/drive_id=<id>/<camera>.mp4)", file=sys.stderr)
        return 2
    store = RC.Boto3Store(catalog, RC.host_region(env) or "", client=s3)
    try:
        drive = dc.fence(store, p["drive_id"])
        if drive.get("kind") != "video" or drive.get("source") != p["source"]:
            raise dc.Fenced(
                f"{p['drive_id']}: not a video drive of {p['source']} (a recording's cameras come from its extraction)"
            )
        job = dc.job_start(store, "qc", key, env)
    except (ValueError, RC.CatalogError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    t0 = time.time()
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        s3.download_file(bucket, key, tmp.name)
        result = check_video(tmp.name)
    passed = result["verdict"] == "PASS"
    result.update(
        file=p["path"],
        s3_source=f"s3://{bucket}/{key}",
        run_id=job.run_id,
        drive_id=p["drive_id"],
        source=p["source"],
        time_base=p["drive_id"],
        elapsed_s=round(time.time() - t0, 2),
    )
    if passed:  # the hand-off to split: a video drive starts at its time base
        result.update(
            camera=p["path"][: -len(".mp4")],
            t0_ns=0,
            expected_cameras=list(drive.get("cameras") or [p["path"][: -len(".mp4")]]),
        )
    body = json.dumps(result, indent=1).encode()
    if len(body) >= L.READABLE_MAX_BYTES:
        result = {k: result[k] for k in result if k != "checks"}
        body = json.dumps({**result, "checks_dropped": True}, indent=1).encode()
    out = L.qc_key(passed, p["source"], p["drive_id"], p["path"])
    s3.put_object(Bucket=bucket, Key=out, Body=body, ContentType="application/json")
    print(json.dumps(result, indent=1))
    print(f"wrote s3://{bucket}/{out}")
    dc.job_end(store, job, succeeded=True, passed=passed)
    return 0 if passed else 1


def main(argv=None, s3=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-file", help="local check mode")
    ap.add_argument("--bucket", help="the restricted bucket")
    ap.add_argument("--catalog", help="the data lake bucket (the drive records and the run records)")
    ap.add_argument("--key")
    args = ap.parse_args(argv)
    if args.local_file:
        t0 = time.time()
        result = check_video(args.local_file)
        result["elapsed_s"] = round(time.time() - t0, 2)
        print(json.dumps(result, indent=1))
        return 0 if result["verdict"] == "PASS" else 1
    if not (args.bucket and args.catalog and args.key):
        ap.error("--bucket, --catalog and --key, or --local-file")
    if s3 is None:
        import boto3

        s3 = boto3.client("s3")
    return run_job(s3, args.bucket, args.catalog, args.key)


if __name__ == "__main__":
    sys.exit(main())

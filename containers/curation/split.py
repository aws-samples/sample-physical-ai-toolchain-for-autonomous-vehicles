#!/usr/bin/env python3
"""Stage 3a: cut one camera video of a drive into the drive's clip windows and transcode them (CPU, Batch Fargate).

Clip k is the window [k·L, (k+1)·L) on the drive's time base, on every camera (docs/design/s3-layout.md). A drive's
clips are written once. Exit codes: 0 done (also: waiting for other cameras), 1 failed, 2 refused (nothing written).
"""

import argparse
import base64
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

CLIP_SECONDS = 4.0  # the window length L, = layout.WINDOW_SECONDS
MIN_CLIP_S = 0.5  # a window with less video than this is not cut (the start and the end of a camera)
SCHEMA_VERSION = 1
MANIFEST_MAX = 1 << 20  # bytes read of a hand-off manifest
DONE_MAX = 16 << 20  # bytes read of a done record (about 70 per clip)
HEADS = 16  # HeadObject calls of the join at a time
# tier -> (its layout bucket, the manifest suffix after <camera>.mp4)
MANIFESTS = {"validated": ("restricted", ".qc.json"), "anonymised": ("datalake", ".anon.json")}
# The videos that a manifest may name: (template, path) of the same drive and camera
SOURCES = {
    "validated": (("raw", "{camera}.mp4"), ("extracted", "cameras/{camera}.mp4")),
    "anonymised": (("anonymised", "{camera}.mp4"),),
}


class Refused(Exception):
    """A key, manifest or camera that the job does not take: it writes nothing."""


@lru_cache(maxsize=None)
def drive_catalog():
    """scripts/drive_catalog.py next to this file (the job's /tmp), else in the checkout."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "drive_catalog.py"), os.path.join(here, "..", "..", "scripts", "drive_catalog.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_pai_drive_catalog_split", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("drive_catalog.py")


def input_of(key: str, buckets: dict) -> dict:
    """The unquoted event key -> {tier, bucket, bucket_name, source, drive_id, camera, key}. buckets: layout name ->
    S3 name. Refused unless a MANIFESTS file directly under the drive, with a valid camera ID."""
    L = drive_catalog().L
    for tier, (bucket, suffix) in MANIFESTS.items():
        p = L.parse_key(bucket, key) if key.startswith(tier + "/") else None
        if not p or p["template"] != tier:
            continue
        name = p["file"] if tier == "validated" else p["path"]
        name = name[: -len(suffix)] if tier == "anonymised" and name.endswith(suffix) else name
        if "/" in name or not name.endswith(".mp4") or (tier == "anonymised" and not p["path"].endswith(suffix)):
            break
        camera = name[: -len(".mp4")]
        try:
            L.clip_done_key(p["source"], p["drive_id"], camera)
        except ValueError:
            break
        return {
            "tier": tier,
            "bucket": bucket,
            "bucket_name": buckets[bucket],
            "source": p["source"],
            "drive_id": p["drive_id"],
            "camera": camera,
            "key": key,
        }
    raise Refused(
        f"unexpected key: {key[:200]!r} (validated/…/<camera>.mp4.qc.json or anonymised/…/<camera>.mp4.anon.json)"
    )


def source_key(inp: dict, s3_source) -> str | None:
    """The key of the manifest's video, or None unless it is this drive's and camera's (SOURCES): a manifest cannot
    make the job read another place."""
    uri = f"s3://{inp['bucket_name']}/"
    if not isinstance(s3_source, str) or not s3_source.startswith(uri):
        return None
    key = s3_source[len(uri) :]
    p = drive_catalog().L.parse_key(inp["bucket"], key)
    if not p or (p.get("source"), p.get("drive_id")) != (inp["source"], inp["drive_id"]):
        return None
    ok = {(t, path.format(camera=inp["camera"])) for t, path in SOURCES[inp["tier"]]}
    return key if (p["template"], p.get("path")) in ok else None


def check_manifest(inp: dict, doc) -> tuple[str, int, list]:
    """(source video key, t0_ns, expected cameras) of a PASS manifest that fits its key. Refused otherwise."""
    L = drive_catalog().L
    if not isinstance(doc, dict) or doc.get("verdict") != "PASS":
        raise Refused(f"{inp['key']}: not a manifest with the verdict PASS")
    for field in ("drive_id", "source", "camera"):
        if doc.get(field, inp[field]) != inp[field]:
            raise Refused(f"{inp['key']}: {field} {str(doc.get(field))[:80]!r} is not its key's")
    src = source_key(inp, doc.get("s3_source"))
    if src is None:
        raise Refused(f"{inp['key']}: s3_source {str(doc.get('s3_source'))[:200]!r} is not this camera's video")
    t0 = doc.get("t0_ns")
    if not isinstance(t0, int) or isinstance(t0, bool):
        raise Refused(f"{inp['key']}: no t0_ns (the camera's first frame after the drive's time base)")
    expected = doc.get("expected_cameras")
    if not isinstance(expected, list) or inp["camera"] not in expected:
        raise Refused(f"{inp['key']}: expected_cameras does not list {inp['camera']}")
    for cam in expected:
        try:
            L.clip_done_key(inp["source"], inp["drive_id"], cam)
        except ValueError:
            raise Refused(f"{inp['key']}: expected camera {str(cam)[:80]!r} breaks the camera rule") from None
    return src, t0, sorted(set(expected))


def windows(t0_ns: int, duration_s: float, window_s: float = CLIP_SECONDS) -> list[tuple]:
    """(k, start_s, end_s, t_start_ns, t_end_ns) of one camera: start_s and end_s in the video's seconds, t_ns after
    the drive's time base. Nothing before the time base is cut."""
    step, end = round(window_s * 1e9), t0_ns + round(duration_s * 1e9)
    out = []
    for k in range(max(0, t0_ns // step), max(0, -(-end // step))):
        a, b = max(k * step, t0_ns, 0), min((k + 1) * step, end)
        if b - a >= MIN_CLIP_S * 1e9:
            out.append((k, (a - t0_ns) / 1e9, (b - t0_ns) / 1e9, a, b))
    return out


def crc32(data: bytes) -> str:
    """The base64 CRC32 that S3 checks on a PUT, stores and returns from HeadObject (ChecksumCRC32)."""
    return base64.b64encode(zlib.crc32(data).to_bytes(4, "big")).decode()


def ffmpeg_bin() -> str:
    # The imageio-ffmpeg wheel's static binary (no apt). _ffmpeg runs only an absolute path to an executable file.
    import imageio_ffmpeg

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    if not (os.path.isabs(exe) and os.path.isfile(exe) and os.access(exe, os.X_OK)):
        raise RuntimeError(f"imageio-ffmpeg gave no executable absolute path: {exe!r}")
    return exe


def _ffmpeg(ff: str, *args: str) -> subprocess.CompletedProcess:
    """Run ff (the path that ffmpeg_bin checked) with args, without a shell."""
    # nosemgrep: dangerous-subprocess-use-audit - the pinned wheel's FFmpeg, an absolute path (ffmpeg_bin), no shell
    return subprocess.run([ff, *args], capture_output=True, text=True)


def probe_duration(ff: str, src: str) -> float:
    """The duration from an ffmpeg null output (the wheel has no ffprobe)."""
    # -f mp4 fixes the demuxer: content detection could open HLS or other formats
    p = _ffmpeg(ff, "-f", "mp4", "-i", src, "-f", "null", "-")
    m = re.findall(r"time=(\d+):(\d+):(\d+\.\d+)", p.stderr)
    if not m:
        raise RuntimeError("duration probe failed")
    h, mi, s = m[-1]
    return int(h) * 3600 + int(mi) * 60 + float(s)


def cut(ff: str, src: str, spans: list, out_dir: Path) -> None:
    """Transcode each window of src to <out_dir>/<NNNNNN>.mp4. -ss before the input seeks from a keyframe, then -t
    cuts the exact length."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, start, end, *_ in spans:
        r = _ffmpeg(
            ff,
            "-y",
            "-ss",
            f"{start:.3f}",
            "-f",
            "mp4",
            "-i",
            src,
            "-t",
            f"{end - start:.3f}",
            # A camera file can hold GPS, time and device tags that must not reach the clips.
            "-map",
            "0:v:0",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-sn",
            "-dn",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-an",
            "-movflags",
            "+faststart",
            str(out_dir / f"{k:06d}.mp4"),
        )
        if r.returncode != 0:
            raise RuntimeError(f"transcode failed at clip {k}: {r.stderr[-500:]}")


def _get_json(store, key: str):
    got = store.get(key, limit=DONE_MAX)
    if got is not None and len(got[0]) > DONE_MAX:
        raise ValueError(f"{key}: larger than {DONE_MAX} bytes")
    return None if got is None else json.loads(got[0])


def clip_pii(inp: dict, doc: dict) -> str:
    """The clips' PII class: an .anon.json's class, else unredacted (a QC manifest names the raw video)."""
    L = drive_catalog().L
    if inp["tier"] == "anonymised" and doc.get("pii") in L.PII_CLASSES:
        return doc["pii"]
    return L.PII_CLASSES[0]


def _put_clip(s3, lake: str, inp: dict, run_id: str, timing, span: tuple, path: Path, pii: str, licence=None) -> dict:
    """Put the mp4 with its CRC32 (S3 refuses other bytes), then its sidecar <camera>.json. licence: the drive
    record's licence values for the sidecar (docs/design/datasets.md D3)."""
    put = drive_catalog().s3_put().put
    L = drive_catalog().L
    k, start_s, end_s, a, b = span
    data = path.read_bytes()
    crc, folder, cam = crc32(data), L.clip_dir(inp["source"], inp["drive_id"], k), inp["camera"]
    put(s3, lake, folder + cam + ".mp4", body=data, pii=pii, run=run_id, content_type="video/mp4", ChecksumCRC32=crc)
    side = {
        "schema_version": SCHEMA_VERSION,
        "clip_id": L.clip_id(inp["drive_id"], k),
        "drive_id": inp["drive_id"],
        "source": inp["source"],
        "camera": cam,
        "time_base": inp["drive_id"],
        "t_start_ns": a,
        "t_end_ns": b,
        "start_s": round(start_s, 3),
        "end_s": round(end_s, 3),
        "bytes": len(data),
        "crc32": crc,
        "run_id": run_id,
        "input": f"s3://{inp['bucket_name']}/{inp['key']}",
        **({"timing": timing} if timing else {}),
        **({"licence": licence} if isinstance(licence, dict) else {}),
    }
    put(
        s3,
        lake,
        folder + cam + ".json",
        body=json.dumps(side, indent=1).encode(),
        pii=pii,
        run=run_id,
        content_type="application/json",
    )
    return {"clip": k, "bytes": len(data), "crc32": crc}


def _error_code(e: BaseException) -> str:
    return str((getattr(e, "response", None) or {}).get("Error", {}).get("Code", "")) or type(e).__name__


def record_tags(run_id: str) -> dict:
    """The tags and metadata of a done record and clips.json: counts and checksums, no pixels, so the class is none."""
    L = drive_catalog().L
    return {"tags": {L.PII_TAG: "none"}, "meta": {L.RUN_META: run_id}}


def join(s3, store, inp: dict, expected: list, fence, run_id: str, window=None) -> str:
    """Create clips.json once every expected camera is done and each clip has its recorded CRC32. window: seconds (the
    dataset import uses others). Returns written, there (another job wrote it), or why not yet."""
    L = drive_catalog().L
    src, drive = inp["source"], inp["drive_id"]
    window = L.WINDOW_SECONDS if window is None else window
    done = {cam: _get_json(store, L.clip_done_key(src, drive, cam, window)) for cam in expected}
    waiting = [cam for cam, rec in done.items() if rec is None]
    if waiting:
        return f"waiting for {', '.join(waiting)}"
    items = []
    for cam, rec in done.items():
        clips = rec.get("clips") if isinstance(rec, dict) and rec.get("camera") == cam else None
        if not isinstance(clips, list) or not all(
            isinstance(c, dict) and isinstance(c.get("clip"), int) and isinstance(c.get("crc32"), str) for c in clips
        ):
            return f"not joined: done/{cam}.json is not a completion record"
        items += [(cam, c) for c in clips]

    def changed(item) -> str | None:
        cam, c = item
        key = L.clip_dir(src, drive, c["clip"], window) + cam + ".mp4"
        try:
            got = s3.head_object(Bucket=store.bucket, Key=key, ChecksumMode="ENABLED")
        except Exception as e:  # a missing or unreadable clip blocks the join
            return f"{key} ({_error_code(e)})"
        return None if got.get("ChecksumCRC32") == c["crc32"] else f"{key} (another checksum)"

    with ThreadPoolExecutor(HEADS) as pool:
        bad = [m for m in pool.map(changed, items) if m]
    if bad:
        return f"not joined: {len(bad)} clip(s) missing or changed, first {bad[0]}"
    by_clip: dict = {}
    for cam, c in items:
        by_clip.setdefault(c["clip"], []).append(cam)
    index = {
        "schema_version": SCHEMA_VERSION,
        "drive_id": drive,
        "source": src,
        "window": f"{window}s",
        "time_base": drive,
        "cameras": list(expected),
        "runs": {cam: done[cam].get("run_id") for cam in expected},
        "count": len(by_clip),
        "clips": [
            {"clip": k, "clip_id": L.clip_id(drive, k, window), "cameras": sorted(cams)}
            for k, cams in sorted(by_clip.items())
        ],
    }
    fence()
    try:
        store.put(
            L.clips_index_key(src, drive, window),
            json.dumps(index, indent=1).encode(),
            if_none_match=True,
            **record_tags(run_id),
        )
    except drive_catalog().RC.PreconditionFailed:
        return "there"
    return "written"


def run_job(s3, restricted: str, lake: str, key: str, env=None) -> int:
    """Split one camera (the event's key), then join. A camera with a done record is not cut again."""
    dc = drive_catalog()
    L, RC = dc.L, dc.RC
    env = os.environ if env is None else env
    key = urllib.parse.unquote(key or "")
    store = RC.Boto3Store(lake, RC.host_region(env) or "", client=s3)
    try:
        inp = input_of(key, {"restricted": restricted, "datalake": lake})
        drive = dc.fence(store, inp["drive_id"])
        if drive.get("source") != inp["source"]:
            raise dc.Fenced(f"{inp['drive_id']}: a drive of another source than {inp['source']}")
        doc = json.loads(s3.get_object(Bucket=inp["bucket_name"], Key=key)["Body"].read(MANIFEST_MAX + 1))
        src, t0, expected = check_manifest(inp, doc)
        done_key = L.clip_done_key(inp["source"], inp["drive_id"], inp["camera"])
        prior, rid = _get_json(store, done_key), dc.event_run_id(env)
        if prior is not None and prior.get("run_id") != rid:
            print(
                f"warning: {inp['camera']}: the clips of this camera are done (run {str(prior.get('run_id'))[:26]}) "
                "and stay: a drive's clips are written once (erase the drive to cut a changed video again)",
                file=sys.stderr,
            )
        job = dc.job_start(store, "split", key, env)
    except (Refused, ValueError, RC.CatalogError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    fence = lambda: dc.fence(store, inp["drive_id"])  # noqa: E731
    if prior is None:
        with tempfile.TemporaryDirectory() as td:
            local, out = f"{td}/src.mp4", Path(td) / "clips"
            s3.download_file(inp["bucket_name"], src, local)
            ff = ffmpeg_bin()
            spans = windows(t0, probe_duration(ff, local))
            cut(ff, local, spans, out)
            pii = clip_pii(inp, doc)
            clips = [
                _put_clip(
                    s3, lake, inp, job.run_id, doc.get("timing"), s, out / f"{s[0]:06d}.mp4", pii, drive.get("licence")
                )
                for s in spans
            ]
        record = {
            "schema_version": SCHEMA_VERSION,
            "drive_id": inp["drive_id"],
            "source": inp["source"],
            "camera": inp["camera"],
            "window": f"{L.WINDOW_SECONDS}s",
            "time_base": inp["drive_id"],
            "t0_ns": t0,
            "run_id": job.run_id,
            "input": f"s3://{inp['bucket_name']}/{key}",
            "first": clips[0]["clip"] if clips else None,
            "last": clips[-1]["clip"] if clips else None,
            "count": len(clips),
            "clips": clips,
        }
        try:
            fence()
            store.put(done_key, json.dumps(record, indent=1).encode(), if_none_match=True, **record_tags(job.run_id))
        except RC.PreconditionFailed:
            print(f"FAIL: another run of {inp['camera']} wrote {done_key} first", file=sys.stderr)
            dc.job_end(store, job, succeeded=False, passed=None)
            return 1
        print(f"wrote {len(clips)} clips of {inp['camera']} and s3://{lake}/{done_key}")
    joined = join(s3, store, inp, expected, fence, job.run_id)
    print(f"clips.json: {joined}")
    dc.job_end(store, job, succeeded=True, passed=True)
    return 0


def main(argv=None, s3=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-file")
    ap.add_argument("--t0-ns", type=int, default=0, help="local: the video's first frame after the time base")
    ap.add_argument("--out-dir", help="local: the folder for the clips")
    ap.add_argument("--restricted", help="the restricted bucket (validated/ manifests and their videos)")
    ap.add_argument("--lake", help="the data lake bucket (anonymised/, clips/ and the catalogue)")
    ap.add_argument("--key", help="validated/…/<camera>.mp4.qc.json or anonymised/…/<camera>.mp4.anon.json")
    args = ap.parse_args(argv)
    if args.local_file:
        # No shared default such as /tmp/clips: another user could own it or put links in it
        if not args.out_dir:
            ap.error("--local-file needs --out-dir")
        t0 = time.time()
        ff = ffmpeg_bin()
        spans = windows(args.t0_ns, probe_duration(ff, args.local_file))
        cut(ff, args.local_file, spans, Path(args.out_dir))
        print(
            json.dumps(
                {
                    "clip_seconds": CLIP_SECONDS,
                    "clips": [{"clip": k, "start_s": a, "end_s": b} for k, a, b, *_ in spans],
                    "elapsed_s": round(time.time() - t0, 2),
                }
            )
        )
        return 0
    if not (args.restricted and args.lake and args.key):
        ap.error("--restricted, --lake and --key, or --local-file")
    if s3 is None:
        import boto3

        s3 = boto3.client("s3")
    return run_job(s3, args.restricted, args.lake, args.key)


if __name__ == "__main__":
    sys.exit(main())

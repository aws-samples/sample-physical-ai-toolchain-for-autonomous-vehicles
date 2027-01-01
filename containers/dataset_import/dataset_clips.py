#!/usr/bin/env python3
"""dataset_clips.py: the shared clip writer of the dataset import (docs/design/datasets.md D2).

It writes one camera stream of a scene as the drive's clip windows, in the layout and records of Stage 3a
(containers/curation/split.py), so that the captions, the embed and the search take them unchanged. done/ and
clips.json are byte for byte as split writes them, with the PII class none; each clip and sidecar has the source's.
Standard library at import. The encode runs the static ffmpeg of the pinned imageio-ffmpeg wheel (split.ffmpeg_bin).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import statistics
import sys
from functools import lru_cache
from pathlib import Path
from typing import Callable, NamedTuple, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA_VERSION = 1
JPEG_MAGIC = b"\xff\xd8\xff"
# magic bytes -> the extension of the frame's copy for ffmpeg
IMAGE_TYPES = {JPEG_MAGIC: "jpg", b"\x89PNG\r\n\x1a\n": "png"}
CRF = 23  # the clips (split's quality)
RAW_CRF = 17  # a whole stream for the raw/ route: the anonymise job's quality, as it is encoded again
WHOLE_S = 10**6  # a window longer than any scene: frame_spans() of a whole stream


@lru_cache(maxsize=None)
def split():
    """containers/curation/split.py next to this file (the job's /tmp), else in the checkout, by path."""
    for p in (os.path.join(HERE, "split.py"), os.path.join(HERE, "..", "curation", "split.py")):
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location("_pai_split_dataset", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("split.py")


class Target(NamedTuple):
    """Where and how one drive's clips are written."""

    s3: object  # the client of the target bucket's Region
    store: object  # run_catalog.Boto3Store of the target bucket (the done records, clips.json)
    source: str
    drive_id: str
    window: int  # seconds
    pii: str  # the class of the clips and sidecars (the source record's)
    run_id: str
    input: str  # the URI that the records name as their input (the staged origin's upload.json)
    sidecar: dict  # origin, start, licence and modification of every sidecar
    fence: Callable  # the drive's fence (drive_catalog.fence on the catalogue), before done/ and clips.json


class Span(NamedTuple):
    k: int
    start_s: float  # in the camera's own stream: seconds after its first frame
    end_s: float
    t_start_ns: int  # after the time base
    t_end_ns: int
    frames: tuple = ()  # indices of the frames in the window (an image sequence)
    durations: tuple = ()  # their durations in seconds


def frame_spans(frames, window_s: int) -> list:
    """The windows of the frames at t_ns >= 0. A frame lasts until the next one (the last: the median step, or 0.1 s
    for a single frame), cut at its window's end."""
    sp = split()
    ts = [f.t_ns for f in frames]
    if any(b <= a for a, b in zip(ts, ts[1:])):
        raise ValueError("the frames are not in strictly increasing time")
    keep = [i for i, t in enumerate(ts) if t >= 0]
    if not keep:
        return []
    steps = [b - a for a, b in zip(ts, ts[1:])]
    last_step = int(statistics.median(steps)) if steps else 100_000_000
    step, first = round(window_s * 1e9), ts[keep[0]]
    by_k: dict = {}
    for i in keep:
        by_k.setdefault(ts[i] // step, []).append(i)
    out = []
    for k, idx in sorted(by_k.items()):
        end = (k + 1) * step
        durs = [min(ts[i + 1] if i + 1 < len(ts) else ts[i] + last_step, end) - ts[i] for i in idx]
        a, b = ts[idx[0]], ts[idx[-1]] + durs[-1]
        if b - a >= sp.MIN_CLIP_S * 1e9:
            out.append(Span(k, (a - first) / 1e9, (b - first) / 1e9, a, b, tuple(idx), tuple(d / 1e9 for d in durs)))
    return out


def measure(streams: dict, window_s: int) -> dict:
    """The measured facts of a drive's camera streams, before any write (stacks/modalities.py MEASURED). A fact that a
    stream does not give is left out (unknown)."""
    sp, cams, ks = split(), {}, set()
    for cam, stream in streams.items():
        if stream.frames:
            spans = frame_spans(stream.frames, window_s)
            ts = [f.t_ns for f in stream.frames if f.t_ns >= 0]
            steps = [b - a for a, b in zip(ts, ts[1:])]
            step = statistics.median(steps) if steps else 0
            c = {
                "frames": len(ts),
                "duration_s": round((ts[-1] + step - ts[0]) / 1e9, 3) if ts else 0,
                "windows": len(spans),
                **({"fps": round(1e9 / step, 3)} if step else {}),
            }
            ks |= {s.k for s in spans}
        else:
            d = sp.probe_duration(sp.ffmpeg_bin(), stream.video)
            spans = sp.windows(stream.t0_ns, d, window_s)
            c = {"duration_s": round(d, 3), "windows": len(spans)}
            ks |= {s[0] for s in spans}
        cams[cam] = c
    out = {"windows": len(ks), "cameras": cams}
    if cams:
        out["duration_s"] = max(c["duration_s"] for c in cams.values())
    return out


def encode_frames(ff: str, paths: list, durations: list, out: Path, crf: int = CRF) -> None:
    """One H.264 MP4 from frames of one type with their durations. The concat demuxer reads numbered copies in a folder
    of their own (safe mode), so a frame's own path never reaches ffmpeg."""
    sp = split()
    folder = out.parent / (out.stem + ".frames")
    folder.mkdir(parents=True, exist_ok=False)
    lines, ext = ["ffconcat version 1.0"], None
    for n, (p, d) in enumerate(zip(paths, durations)):
        with open(p, "rb") as f:
            head = f.read(8)
        got = next((e for magic, e in IMAGE_TYPES.items() if head.startswith(magic)), None)
        if got is None or ext not in (None, got):
            raise ValueError(f"frame {n} is not a JPEG or a PNG" if got is None else f"frame {n} is not a {ext}")
        ext = got
        shutil.copyfile(p, folder / f"{n:06d}.{ext}")
        lines += [f"file '{n:06d}.{ext}'", f"duration {d:.6f}"]
    lines.append(f"file '{len(paths) - 1:06d}.{ext}'")  # the demuxer needs the last file again for its duration
    (folder / "list.ffconcat").write_text("\n".join(lines) + "\n")
    r = sp._ffmpeg(
        ff,
        "-y",
        "-f",
        "concat",
        "-safe",
        "1",
        "-i",
        str(folder / "list.ffconcat"),
        "-fps_mode",
        "vfr",
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-movflags",
        "+faststart",
        str(out),
    )
    shutil.rmtree(folder, ignore_errors=True)
    if r.returncode != 0:
        raise RuntimeError(f"encode failed: {r.stderr[-500:]}")


def _encoder(crf: int = CRF):
    ff = split().ffmpeg_bin()
    return lambda paths, durations, out: encode_frames(ff, paths, durations, out, crf)


def encode_stream(stream, out: Path, encode: Optional[Callable] = None) -> tuple:
    """(MP4, first frame, end; ns after the time base) of one camera's whole stream: its frames at RAW_CRF, or its
    video as it is. ValueError for less than split.MIN_CLIP_S of frames."""
    if stream.frames:
        spans = frame_spans(stream.frames, WHOLE_S)
        if not spans:
            raise ValueError(f"less than {split().MIN_CLIP_S} s of frames after the time base")
        s = spans[0]
        out.parent.mkdir(parents=True, exist_ok=True)
        (encode or _encoder(RAW_CRF))([stream.frames[i].path for i in s.frames], list(s.durations), out)
        return out, s.t_start_ns, s.t_end_ns
    sp = split()
    return (
        Path(stream.video),
        stream.t0_ns,
        stream.t0_ns + round(sp.probe_duration(sp.ffmpeg_bin(), stream.video) * 1e9),
    )


def _put(t: Target, span: Span, camera: str, path: Path, extra: dict) -> dict:
    """One clip and its sidecar, as split._put_clip writes them, with the import's fields."""
    sp = split()
    dc = sp.drive_catalog()
    L, put = dc.L, dc.s3_put().put
    data = path.read_bytes()
    crc, folder = sp.crc32(data), L.clip_dir(t.source, t.drive_id, span.k, t.window)
    put(
        t.s3,
        t.store.bucket,
        folder + camera + ".mp4",
        body=data,
        pii=t.pii,
        run=t.run_id,
        content_type="video/mp4",
        ChecksumCRC32=crc,
    )
    side = {
        "schema_version": SCHEMA_VERSION,
        "clip_id": L.clip_id(t.drive_id, span.k, t.window),
        "drive_id": t.drive_id,
        "source": t.source,
        "camera": camera,
        "time_base": t.drive_id,
        "t_start_ns": span.t_start_ns,
        "t_end_ns": span.t_end_ns,
        "start_s": round(span.start_s, 3),
        "end_s": round(span.end_s, 3),
        "bytes": len(data),
        "crc32": crc,
        "run_id": t.run_id,
        "input": t.input,
        **extra,
        **t.sidecar,
        "modification": f"{t.sidecar.get('modification', 're-encoded')}, cut into {t.window} s windows",
    }
    put(
        t.s3,
        t.store.bucket,
        folder + camera + ".json",
        body=json.dumps(side, indent=1).encode(),
        pii=t.pii,
        run=t.run_id,
        content_type="application/json",
    )
    return {"clip": span.k, "bytes": len(data), "crc32": crc}


def write_camera(t: Target, camera: str, stream, work: Path, encode: Optional[Callable] = None) -> dict:
    """The clips of one camera, then its done record. A camera that another run finished stays, with a warning: a
    drive's clips are written once."""
    sp = split()
    dc = sp.drive_catalog()
    L, RC = dc.L, dc.RC
    done_key = L.clip_done_key(t.source, t.drive_id, camera, t.window)
    prior = sp._get_json(t.store, done_key)
    if prior is not None:
        if prior.get("run_id") != t.run_id:
            print(
                f"warning: {t.drive_id}/{camera}: the clips are done (run {str(prior.get('run_id'))[:26]}) and "
                "stay: a drive's clips are written once",
                file=sys.stderr,
            )
        return {"camera": camera, "status": "there", "count": prior.get("count")}
    out = work / camera
    out.mkdir(parents=True, exist_ok=True)
    if stream.frames:
        spans = frame_spans(stream.frames, t.window)
        encode = encode or _encoder()
        clips = []
        for s in spans:
            mp4 = out / f"{s.k:06d}.mp4"
            encode([stream.frames[i].path for i in s.frames], list(s.durations), mp4)
            clips.append(_put(t, s, camera, mp4, {"frames": [stream.frames[i].t_ns for i in s.frames]}))
            mp4.unlink()
        t0 = stream.frames[0].t_ns
    else:
        ff = sp.ffmpeg_bin()
        spans = [Span(*w) for w in sp.windows(stream.t0_ns, sp.probe_duration(ff, stream.video), t.window)]
        sp.cut(ff, stream.video, spans, out)
        clips = [_put(t, s, camera, out / f"{s.k:06d}.mp4", {}) for s in spans]
        t0 = stream.t0_ns
    record = {
        "schema_version": SCHEMA_VERSION,
        "drive_id": t.drive_id,
        "source": t.source,
        "camera": camera,
        "window": f"{t.window}s",
        "time_base": t.drive_id,
        "t0_ns": t0,
        "run_id": t.run_id,
        "input": t.input,
        "first": clips[0]["clip"] if clips else None,
        "last": clips[-1]["clip"] if clips else None,
        "count": len(clips),
        "clips": clips,
    }
    t.fence()
    try:
        t.store.put(done_key, json.dumps(record, indent=1).encode(), if_none_match=True, **sp.record_tags(t.run_id))
    except RC.PreconditionFailed:
        raise RuntimeError(f"another run of {t.drive_id}/{camera} wrote {done_key} first") from None
    return {"camera": camera, "status": "written", "count": len(clips)}


def join(t: Target, cameras: list) -> str:
    """clips.json of the drive once every camera is done (split.join, with the import's window)."""
    sp = split()
    return sp.join(
        t.s3, t.store, {"source": t.source, "drive_id": t.drive_id}, sorted(cameras), t.fence, t.run_id, window=t.window
    )

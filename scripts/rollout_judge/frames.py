#!/usr/bin/env python3
"""frames.py: the frames that the rollout judge sees (standard library only, Python 3.10 syntax, loaded by path).

The metrics table (the never box) names the scorers' answer, so no byte of it may reach the model. check_name() and
compose(hide_text=True) keep the driver's own text out. ffmpeg reads local MP4 files only (the AlpaSim containers wrote
them), and the frames stay in memory.
"""

from __future__ import annotations

import re
import subprocess

FFMPEG_IN = ("-nostdin", "-hide_banner", "-protocol_whitelist", "file", "-f", "mov,mp4,m4a,3gp,3g2,mj2")
_SIZE = re.compile(r"Stream #\S+.*?Video:.*?\b([1-9][0-9]{1,4})x([1-9][0-9]{1,4})\b")


def check_name(key: str, layout: dict) -> str | None:
    """Why a video key cannot be read (None when it is a DEFAULT video)."""
    if key.endswith(layout["refused_suffix"]):
        return "the reasoning-overlay video shows the driver's own text: never read"
    if not key.endswith(layout["video_suffix"]):
        return f"not a DEFAULT video (*{layout['video_suffix']})"
    return None


def video_size(ffmpeg: str, video: str, timeout: int = 120) -> tuple[int, int] | None:
    """(width, height) of the first video stream from ffmpeg's stream line, or None."""
    # nosemgrep: dangerous-subprocess-use-audit - the static FFmpeg that the runner installed, argv words, no shell
    r = subprocess.run([ffmpeg, *FFMPEG_IN, "-i", video], capture_output=True, text=True, timeout=timeout)
    m = _SIZE.search(r.stderr)
    return (int(m.group(1)), int(m.group(2))) if m else None


def decode(ffmpeg: str, video: str, fps: float, size: tuple[int, int], timeout: int = 600) -> list[bytes]:
    """The frames at fps as raw rgb24 bytes, each width x height x 3. RuntimeError when ffmpeg fails."""
    w, h = size
    # nosemgrep: dangerous-subprocess-use-audit - the static FFmpeg that the runner installed, argv words, no shell
    r = subprocess.run(
        [
            ffmpeg,
            *FFMPEG_IN,
            "-v",
            "error",
            "-i",
            video,
            "-an",
            "-vf",
            f"fps={fps}",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        capture_output=True,
        timeout=timeout,
    )
    if r.returncode != 0:
        raise RuntimeError("ffmpeg could not decode the video")
    n = w * h * 3
    if not r.stdout or len(r.stdout) % n:
        raise RuntimeError("ffmpeg gave a partial frame")
    return [r.stdout[i : i + n] for i in range(0, len(r.stdout), n)]


def select(n: int, fps: float, max_frames: int) -> tuple[list[int], float]:
    """The indices of at most max_frames evenly spaced frames of n, and the rate of the kept frames."""
    if n <= max_frames:
        return list(range(n)), fps
    idx = sorted({round(i * (n - 1) / (max_frames - 1)) for i in range(max_frames)})
    return idx, fps * (len(idx) - 1) / (n - 1)


def crop(frame: bytes, width: int, box: list[int]) -> bytes:
    """The rows of box [x0, y0, x1, y1] of one rgb24 frame of the given width."""
    x0, y0, x1, y1 = box
    row = width * 3
    return b"".join(frame[y * row + x0 * 3 : y * row + x1 * 3] for y in range(y0, y1))


def compose(
    frame: bytes, size: tuple[int, int], layout: dict, hide_text: bool = False
) -> tuple[bytes, tuple[int, int]]:
    """Only the camera and map panels of one frame, side by side, and the composite's size. hide_text: the
    layout.driver_text band is black."""
    w, h = size
    if tuple(layout["size"]) != (w, h) or len(frame) != w * h * 3:
        raise ValueError(f"a frame of {w} x {h} is not the {layout['size'][0]} x {layout['size'][1]} layout")
    cam, mp = layout["panels"]["camera"], layout["panels"]["map"]
    rows = cam[3] - cam[1]
    if mp[3] - mp[1] != rows:
        raise ValueError("the camera and map panels have one height")
    a, b = crop(frame, w, cam), crop(frame, w, mp)
    wa, wb = (cam[2] - cam[0]) * 3, (mp[2] - mp[0]) * 3
    if hide_text:
        y0, y1 = (y - cam[1] for y in layout["driver_text"][1::2])
        a = a[: y0 * wa] + bytes((y1 - y0) * wa) + a[y1 * wa :]
    out = b"".join(a[y * wa : (y + 1) * wa] + b[y * wb : (y + 1) * wb] for y in range(rows))
    return out, (cam[2] - cam[0] + mp[2] - mp[0], rows)

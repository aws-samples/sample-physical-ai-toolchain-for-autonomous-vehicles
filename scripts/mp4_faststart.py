#!/usr/bin/env python3
"""mp4_faststart.py IN OUT: write IN with its index (moov) before its frames (mdat), so that a browser plays it
while it loads. It reads only box headers and offset tables: no native parser runs on files that a container wrote.

Exit 0: OUT is written. Exit 3: OUT is not written. Standard library only, Python 3.9 and newer.
"""

from __future__ import annotations

import os
import shutil
import struct
import sys

SKIP = 3
MOOV_MAX = 64 << 20  # a larger index is not a rollout video's
CONTAINERS = (b"trak", b"mdia", b"minf", b"stbl")  # the path from moov to stco and co64


class Skip(Exception):
    """The file is left as it is."""


def boxes(f, start: int, end: int) -> list[tuple[bytes, int, int, int]]:
    """The boxes of f in [start, end): (type, start, header size, size)."""
    out, at = [], start
    while at < end:
        f.seek(at)
        head = f.read(8)
        if len(head) < 8:
            raise Skip("a box header past the end")
        size, kind = struct.unpack(">I4s", head)
        hdr = 8
        if size == 1:
            big = f.read(8)
            if len(big) < 8:
                raise Skip("a 64-bit box size past the end")
            size, hdr = struct.unpack(">Q", big)[0], 16
        elif size == 0:
            size = end - at
        if size < hdr or at + size > end:
            raise Skip(f"box {kind!r} at {at} does not fit")
        out.append((kind, at, hdr, size))
        at += size
    return out


def patch(moov: bytearray, lo: int, hi: int, delta: int) -> int:
    """Add delta to the stco and co64 chunk offsets in [lo, hi). Returns how many it moved."""
    n = 0

    def walk(start: int, end: int) -> None:
        nonlocal n
        at = start
        while at < end:
            if at + 8 > end:
                raise Skip("a box header past its parent")
            size, kind = struct.unpack_from(">I4s", moov, at)
            hdr = 8
            if size == 1:
                if at + 16 > end:
                    raise Skip("a 64-bit box size past its parent")
                size, hdr = struct.unpack_from(">Q", moov, at + 8)[0], 16
            elif size == 0:
                size = end - at
            if size < hdr or at + size > end:
                raise Skip(f"box {kind!r} does not fit its parent")
            body = at + hdr
            if kind in CONTAINERS:
                walk(body, at + size)
            elif kind in (b"stco", b"co64"):
                wide = kind == b"co64"
                if body + 8 > at + size:
                    raise Skip(f"{kind!r} too short")
                count = struct.unpack_from(">I", moov, body + 4)[0]
                width, fmt, top = (8, ">Q", (1 << 64) - 1) if wide else (4, ">I", 0xFFFFFFFF)
                if body + 8 + count * width > at + size:
                    raise Skip(f"{kind!r} entries past its end")
                for i in range(count):
                    p = body + 8 + i * width
                    off = struct.unpack_from(fmt, moov, p)[0]
                    if lo <= off < hi:
                        if off + delta > top:
                            raise Skip("a chunk offset does not fit after the move")
                        struct.pack_into(fmt, moov, p, off + delta)
                        n += 1
            at += size

    walk(8 if struct.unpack_from(">I", moov, 0)[0] != 1 else 16, len(moov))
    return n


def faststart(src: str, dst: str) -> None:
    """Write src to dst with moov just before the first mdat (Skip: leave it)."""
    size = os.path.getsize(src)
    with open(src, "rb") as f:
        top = boxes(f, 0, size)
        kinds = [k for k, *_ in top]
        if b"moof" in kinds or kinds.count(b"moov") != 1 or b"mdat" not in kinds:
            raise Skip("not one moov and an mdat, or fragmented")
        _, m_at, _, m_size = top[kinds.index(b"moov")]
        first = top[kinds.index(b"mdat")][1]
        if m_at < first:
            raise Skip("moov is already first")
        if m_size > MOOV_MAX:
            raise Skip("moov too large")
        f.seek(m_at)
        moov = bytearray(f.read(m_size))
        if struct.unpack_from(">I", moov, 0)[0] == 0:
            # size 0 means "to the end of the file", only right for the last box
            struct.pack_into(">I", moov, 0, m_size)
        # Only the data between the first mdat and moov moves
        if patch(moov, first, m_at, m_size) == 0:
            raise Skip("no chunk offset into the moved data")
        with open(dst, "wb") as out:
            f.seek(0)
            _copy(f, out, first)
            out.write(moov)
            _copy(f, out, m_at - first)
            f.seek(m_at + m_size)
            shutil.copyfileobj(f, out, 1 << 20)


def _copy(f, out, n: int) -> None:
    while n > 0:
        chunk = f.read(min(n, 1 << 20))
        if not chunk:
            raise Skip("the file ended early")
        out.write(chunk)
        n -= len(chunk)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: mp4_faststart.py IN OUT", file=sys.stderr)
        return 2
    try:
        faststart(argv[1], argv[2])
    except (Skip, struct.error, OSError) as e:
        if os.path.exists(argv[2]):
            os.remove(argv[2])
        print(f"mp4_faststart: left as it is ({e})", file=sys.stderr)
        return 1 if isinstance(e, OSError) else SKIP
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

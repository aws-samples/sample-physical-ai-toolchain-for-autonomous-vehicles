"""Recordings in S3 as rosbags RPath objects, with no copy on the Fargate disk (docs/design/multi-sensor-ingest.md D2).

It reads only the keys of the caller's object table and never lists, and every GetObject reads the table's VersionId,
so a write during the run cannot mix versions.
"""

from __future__ import annotations

import io
from collections import OrderedDict
from types import SimpleNamespace

BLOCK_BYTES = 8 << 20  # one GetObject range (set it again from a measured read)
CACHE_BLOCKS = 4  # enough to move between MCAP chunks and the ROS 1 index


def error_code(exc: BaseException) -> str:
    """The Error.Code of a botocore ClientError ("" for any other exception)."""
    return str((getattr(exc, "response", None) or {}).get("Error", {}).get("Code", ""))


def head(s3, bucket: str, key: str) -> dict | None:
    """One row of the object table {"bytes", "etag", "version_id"}, None for a 404 or 403."""
    try:
        r = s3.head_object(Bucket=bucket, Key=key)
    except Exception as e:
        if error_code(e) in ("404", "NoSuchKey", "NotFound", "403", "AccessDenied"):
            return None
        raise
    return {"bytes": int(r["ContentLength"]), "etag": r.get("ETag", ""), "version_id": r.get("VersionId")}


def _version(entry: dict) -> dict:
    return {"VersionId": entry["version_id"]} if entry.get("version_id") else {}


class RangeReader(io.RawIOBase):
    """A seekable read-only file over one object version, in ranged blocks."""

    def __init__(self, s3, bucket: str, key: str, entry: dict):
        super().__init__()
        self.s3, self.bucket, self.key, self.entry = s3, bucket, key, entry
        self.size, self.pos = entry["bytes"], 0
        self._blocks: OrderedDict[int, bytes] = OrderedDict()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise ValueError(f"negative seek position in {self.key}")
        self.pos = base + offset
        return self.pos

    def _block(self, n: int) -> bytes:
        if n in self._blocks:
            self._blocks.move_to_end(n)
            return self._blocks[n]
        start = n * BLOCK_BYTES
        end = min(start + BLOCK_BYTES, self.size) - 1
        data = self.s3.get_object(
            Bucket=self.bucket, Key=self.key, Range=f"bytes={start}-{end}", **_version(self.entry)
        )["Body"].read()
        if len(data) != end - start + 1:
            raise OSError(f"short read of {self.key} at {start}: {len(data)} bytes")
        self._blocks[n] = data
        if len(self._blocks) > CACHE_BLOCKS:
            self._blocks.popitem(last=False)
        return data

    def readinto(self, buf) -> int:
        out = memoryview(buf).cast("B")
        done = 0
        while done < len(out) and self.pos < self.size:
            n, offset = divmod(self.pos, BLOCK_BYTES)
            data = self._block(n)
            k = min(len(out) - done, len(data) - offset)
            out[done : done + k] = data[offset : offset + k]
            done += k
            self.pos += k
        return done


class S3Path:
    """A rosbags RPath, not a pathlib.Path, so the rosbags SQLite reader uses the read-only apsw VFS. str() is the key,
    safe by recording_rig.PATH_SEGMENT."""

    def __init__(self, s3, bucket: str, key: str, table: dict[str, dict]):
        self.s3, self.bucket, self.key, self.table = s3, bucket, key, table

    def __str__(self) -> str:
        return self.key

    def __repr__(self) -> str:
        return f"S3Path(s3://{self.bucket}/{self.key})"

    def __truediv__(self, name) -> S3Path:
        return S3Path(self.s3, self.bucket, f"{self.key}/{name}", self.table)

    @property
    def name(self) -> str:
        return self.key.rsplit("/", 1)[-1]

    @property
    def suffix(self) -> str:
        i = self.name.rfind(".")
        return self.name[i:] if 0 < i < len(self.name) - 1 else ""

    @property
    def stem(self) -> str:
        return self.name[: -len(self.suffix)] if self.suffix else self.name

    def is_dir(self) -> bool:
        return any(k.startswith(self.key + "/") for k in self.table)

    def exists(self) -> bool:
        return self.key in self.table or self.is_dir()

    def stat(self, *, follow_symlinks: bool = True) -> SimpleNamespace:
        return SimpleNamespace(st_size=self.table[self.key]["bytes"])

    def open(self, mode: str = "rb", *args, **kwargs) -> io.BufferedReader:
        if mode != "rb":
            raise OSError(f"{self.key}: read-only ({mode!r})")
        if self.key not in self.table:
            raise FileNotFoundError(self.key)
        return io.BufferedReader(RangeReader(self.s3, self.bucket, self.key, self.table[self.key]))

    def read_bytes(self) -> bytes:
        entry = self.table[self.key]
        return self.s3.get_object(Bucket=self.bucket, Key=self.key, **_version(entry))["Body"].read()

    def read_text(self, encoding: str | None = None) -> str:
        return self.read_bytes().decode(encoding or "utf-8")

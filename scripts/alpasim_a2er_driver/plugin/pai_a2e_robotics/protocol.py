"""The pipe between the driver and its worker (docs/design/alpamayo2-edge.md D13).

One message: an 8-byte big-endian length, a JSON header of that length, then the bytes of each array that the header
names, in order. Standard library and numpy only: worker.py loads this same file from its own folder.
"""

from __future__ import annotations

import json
import struct

MAX_HEADER = 1 << 20
DTYPES = ("uint8", "int64", "float32")


class ProtocolError(ValueError):
    pass


def _read(stream, n: int) -> bytes:
    data = b""
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            raise EOFError(f"the pipe closed after {len(data)} of {n} bytes")
        data += chunk
    return data


def send(stream, header: dict, arrays: dict | None = None) -> None:
    import numpy as np

    arrays = arrays or {}
    specs, blobs = [], []
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        if a.dtype.name not in DTYPES:
            raise ProtocolError(f"{name}: dtype {a.dtype.name} is not one of {DTYPES}")
        specs.append({"name": name, "dtype": a.dtype.name, "shape": list(a.shape)})
        blobs.append(a.tobytes())
    head = json.dumps({**header, "arrays": specs}).encode("utf-8")
    stream.write(struct.pack(">Q", len(head)) + head)
    for b in blobs:
        stream.write(b)
    stream.flush()


def recv(stream) -> tuple[dict, dict]:
    import numpy as np

    (n,) = struct.unpack(">Q", _read(stream, 8))
    if n > MAX_HEADER:
        raise ProtocolError(f"a header of {n} bytes (at most {MAX_HEADER})")
    header = json.loads(_read(stream, n).decode("utf-8"))
    arrays = {}
    for spec in header.pop("arrays", []):
        if spec.get("dtype") not in DTYPES:
            raise ProtocolError(f"{spec.get('name')}: dtype {spec.get('dtype')!r}")
        shape = tuple(int(x) for x in spec["shape"])
        size = int(np.prod(shape, dtype=np.int64)) * np.dtype(spec["dtype"]).itemsize
        arrays[spec["name"]] = np.frombuffer(_read(stream, size), dtype=spec["dtype"]).reshape(shape)
    return header, arrays

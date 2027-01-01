#!/usr/bin/env python3
"""scene_edit_usdz.py — inspect and prepare a NuRec USDZ for AlpaSim scene editing (SCENE_EDIT=1). Stdlib only.

  assets <usdz> [--json]                    list the objects (tracks of sequence_tracks.json) and the replacement
                                            assets (external_assets/<track>/*.ply). Less than 1 m of motion = static
  check  <usdz> [--swap 4:12,0:7] [--exclude 107,106] [--allow-static]
                                            are the IDs in the USDZ? A replacement needs a PLY in external_assets.
                                            Stops a swap or removal of a static object (less than 1 m of motion)
  scale  <usdz> --tracks 12,7 --scale 1.2   scale the replacement PLYs (3DGS) uniformly and rewrite the USDZ

Rules:
  - No double scaling on repeated runs: external_assets/.prepared records the scaled tracks, and a listed track is
    skipped
  - The USDZ is rewritten uncompressed (ZIP_STORED, as in own_scene.sh), through a temporary file and os.replace
  - Only the vertex element of a binary_little_endian PLY (scalar properties only) is accepted. Anything else stops
    without a change
  - No numpy (it runs with the system python3 of the runners and the desktop)
The runners scale nothing by default: the renderer of the pinned NuRec release shows a harvested asset at its size.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import sys
import zipfile
from datetime import datetime, timezone

STATIC_DISPLACEMENT_M = 1.0  # less motion = a static track
MARKER = ".prepared"
TRACK_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
PLY_TYPES = {
    "char": "b",
    "int8": "b",
    "uchar": "B",
    "uint8": "B",
    "short": "h",
    "int16": "h",
    "ushort": "H",
    "uint16": "H",
    "int": "i",
    "int32": "i",
    "uint": "I",
    "uint32": "I",
    "float": "f",
    "float32": "f",
    "double": "d",
    "float64": "d",
}


# --- USDZ content ---------------------------------------------------------------------------------------------
def external_assets(names: list[str]) -> dict[str, list[str]]:
    """track ID -> the member name of its PLY (external_assets/<track>/<file>.ply; parent directories are allowed)."""
    out: dict[str, list[str]] = {}
    for n in names:
        parts = n.split("/")
        for i, p in enumerate(parts):
            if p == "external_assets" and len(parts) == i + 3 and parts[i + 2].lower().endswith(".ply"):
                out.setdefault(parts[i + 1], []).append(n)
                break
    return out


def marker_name(names: list[str]) -> str:
    """Location of .prepared (in the first external_assets/ found; else in external_assets/ at the USDZ root)."""
    for n in names:
        i = n.find("external_assets/")
        if i >= 0 and (i == 0 or n[i - 1] == "/"):
            return n[: i + len("external_assets/")] + MARKER
    return "external_assets/" + MARKER


def tracks(z: zipfile.ZipFile) -> dict[str, dict]:
    """track ID of sequence_tracks.json -> {label, flags, displacement_m} (empty if there is none)."""
    name = next((n for n in z.namelist() if n.endswith("sequence_tracks.json")), None)
    if name is None:
        return {}
    out: dict[str, dict] = {}
    for seq in json.loads(z.read(name)).values():
        td = seq.get("tracks_data", {})
        ids = td.get("tracks_id", [])
        labels = td.get("tracks_label_class", [])
        flags = td.get("tracks_flags", [])
        poses = td.get("tracks_poses", [])
        for i, tid in enumerate(ids):
            p = poses[i] if i < len(poses) else []
            disp = math.dist(p[0][:3], p[-1][:3]) if len(p) >= 2 else 0.0
            out[str(tid)] = {
                "label": labels[i] if i < len(labels) else "",
                "flags": flags[i] if i < len(flags) else "",
                "displacement_m": round(disp, 3),
            }
    return out


def read_marker(z: zipfile.ZipFile) -> dict:
    m = marker_name(z.namelist())
    if m not in z.namelist():
        return {}
    try:
        return json.loads(z.read(m))
    except ValueError:
        return {}


def inventory(path: str) -> dict:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        tr = tracks(z)
        ea = external_assets(names)
        prepared = read_marker(z)
    rows = []
    for tid in sorted(set(tr) | set(ea), key=lambda t: (not t.isdigit(), int(t) if t.isdigit() else 0, t)):
        t = tr.get(tid, {})
        disp = t.get("displacement_m")
        rows.append(
            {
                "track_id": tid,
                "label": t.get("label", ""),
                "flags": t.get("flags", ""),
                "displacement_m": disp,
                "static": disp is not None and disp < STATIC_DISPLACEMENT_M,
                "in_tracks": tid in tr,
                "ply": ea.get(tid, []),
                "scaled": tid in prepared.get("tracks", []),
            }
        )
    return {"usdz": path, "tracks": rows, "prepared": prepared}


# --- Checks -------------------------------------------------------------------------------------------------------
def parse_swap(text: str) -> list[tuple[str, str]]:
    pairs = []
    for item in [x.strip() for x in (text or "").split(",") if x.strip()]:
        o, sep, r = item.partition(":")
        if not sep or not TRACK_RE.match(o) or not TRACK_RE.match(r):
            raise ValueError(f"bad swap {item!r} (expected original_id:replacement_id)")
        if o == r:
            raise ValueError(f"swap {item!r} replaces a track with itself")
        pairs.append((o, r))
    if len({o for o, _ in pairs}) != len(pairs):
        raise ValueError("a track is swapped more than once")
    return pairs


def parse_ids(text: str) -> list[str]:
    ids = [x.strip() for x in (text or "").split(",") if x.strip()]
    bad = [i for i in ids if not TRACK_RE.match(i)]
    if bad:
        raise ValueError(f"bad track ID(s) {bad}")
    return ids


def check(inv: dict, swap: list[tuple[str, str]], exclude: list[str], allow_static: bool = False) -> list[str]:
    """The list of problems (empty = OK)."""
    by_id = {r["track_id"]: r for r in inv["tracks"]}
    problems = []
    for o, r in swap:
        if o not in by_id or not by_id[o]["in_tracks"]:
            problems.append(f"swap {o}:{r}: track {o} is not in sequence_tracks.json")
        elif by_id[o]["static"] and not allow_static:
            problems.append(f"swap {o}:{r}: track {o} is static (moves {by_id[o]['displacement_m']} m)")
        if r not in by_id or not by_id[r]["ply"]:
            problems.append(f"swap {o}:{r}: no external_assets/{r}/*.ply in the USDZ (`launch nurec --harvest`)")
    for e in exclude:
        if e not in by_id or not by_id[e]["in_tracks"]:
            problems.append(f"exclude {e}: track {e} is not in sequence_tracks.json")
        elif by_id[e]["static"] and not allow_static:
            problems.append(f"exclude {e}: track {e} is static (moves {by_id[e]['displacement_m']} m)")
    overlap = sorted({o for o, _ in swap} & set(exclude))
    if overlap:
        problems.append(f"tracks both swapped and excluded: {overlap}")
    return problems


# --- PLY scaling --------------------------------------------------------------------------------------------------
def scale_ply(data: bytes, s: float) -> bytes:
    """Scale a 3DGS PLY uniformly by s: multiply x/y/z by s and add ln(s) to scale_0..2 (log scale).

    The header and the tail do not change.
    """
    end = data.find(b"end_header\n")
    if not data.startswith(b"ply\n") or end < 0:
        raise ValueError("not a PLY file (no 'ply' / 'end_header')")
    header = data[: end + len(b"end_header\n")]
    lines = header.decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError("only binary_little_endian PLY is supported")
    elements = [l.split() for l in lines if l.startswith("element ")]
    if len(elements) != 1 or elements[0][1] != "vertex":
        raise ValueError(f"expected exactly one 'vertex' element, got {[e[1] for e in elements]}")
    count = int(elements[0][2])
    props = []
    for l in lines:
        if l.startswith("property "):
            p = l.split()
            if p[1] == "list" or p[1] not in PLY_TYPES:
                raise ValueError(f"unsupported PLY property: {l}")
            props.append((p[2], PLY_TYPES[p[1]]))
    names = [n for n, _ in props]
    if not {"x", "y", "z"} <= set(names):
        raise ValueError("PLY has no x / y / z")
    rec = struct.Struct("<" + "".join(t for _, t in props))
    body = bytearray(data[len(header) :])
    if len(body) < count * rec.size:
        raise ValueError(f"PLY body too short: {len(body)} < {count} x {rec.size}")
    pos = [names.index(k) for k in ("x", "y", "z")]
    logs = [names.index(k) for k in ("scale_0", "scale_1", "scale_2") if k in names]
    ln = math.log(s)
    for off in range(0, count * rec.size, rec.size):
        v = list(rec.unpack_from(body, off))
        for i in pos:
            v[i] *= s
        for i in logs:
            v[i] += ln
        rec.pack_into(body, off, *v)
    return header + bytes(body)


USDZ_ALIGN = 64  # bytes: the USDZ specification aligns the data of each (uncompressed) member
_PAD_EXTRA_ID = 0x1986  # the alignment extra field (readers skip unknown IDs)
_LOCAL_HEADER = 30  # bytes of a ZIP local header
_ZIP64_EXTRA = 20  # bytes of the zip64 extra (<HHQQ) of force_zip64 or a large member


def aligned_info(zout: zipfile.ZipFile, name: str, date_time, *, zip64: bool) -> zipfile.ZipInfo:
    """A ZipInfo (ZIP_STORED) padded with an extra field, so that the data of the next member starts on a USDZ_ALIGN
    boundary.

    ZIP_STORED of zipfile does not compress, but it does not align either (usdzip of OpenUSD aligns). zout must be a
    seekable file.
    """
    zi = zipfile.ZipInfo(name, date_time)
    zi.compress_type = zipfile.ZIP_STORED
    try:
        fname = name.encode("ascii")
    except UnicodeEncodeError:
        fname = name.encode("utf-8")
    start = zout.fp.tell() + _LOCAL_HEADER + len(fname) + (_ZIP64_EXTRA if zip64 else 0)
    pad = -start % USDZ_ALIGN
    if pad:
        if pad < 4:  # the extra field header is 4 bytes
            pad += USDZ_ALIGN
        zi.extra = struct.pack("<HH", _PAD_EXTRA_ID, pad - 4) + b"\0" * (pad - 4)
    return zi


def write_aligned(zout: zipfile.ZipFile, name: str, date_time, data: bytes) -> None:
    zip64 = len(data) * 1.05 > zipfile.ZIP64_LIMIT  # the same test as zipfile._open_to_write
    zout.writestr(aligned_info(zout, name, date_time, zip64=zip64), data)


def copy_aligned(zout: zipfile.ZipFile, zin: zipfile.ZipFile, info: zipfile.ZipInfo) -> None:
    """Copy a member of zin unchanged and aligned.

    The copy streams without a size, so force_zip64 always adds the zip64 extra, and aligned_info(zip64=True) counts it
    (if only one of the two changes, the data moves off the 64-byte boundary).
    """
    with (
        zin.open(info) as f,
        zout.open(aligned_info(zout, info.filename, info.date_time, zip64=True), "w", force_zip64=True) as g,
    ):
        shutil.copyfileobj(f, g, 1 << 24)


def rewrite_usdz(path: str, members: dict[str, bytes]) -> None:
    """Replace the members in members (add new names at the end) and rewrite the USDZ.

    The other members keep their content and order. All members are uncompressed, and their data starts on a 64-byte
    boundary (USDZ specification; aligned_info). It writes a temporary file, then os.replace. map_check.py add_map and
    openscenario.py apply also use it.
    """
    new = dict(members)
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zout:
        for info in zin.infolist():
            if info.filename in new:
                write_aligned(zout, info.filename, info.date_time, new.pop(info.filename))
            else:
                copy_aligned(zout, zin, info)
        for name, data in new.items():
            write_aligned(zout, name, (1980, 1, 1, 0, 0, 0), data)
    os.replace(tmp, path)


def scale_usdz(path: str, track_ids: list[str], s: float) -> dict:
    """Scale the PLYs of track_ids by s and rewrite the USDZ. Skip the tracks that are already scaled (in .prepared)."""
    if not (0.1 <= s <= 10.0):
        raise ValueError(f"scale {s} out of range 0.1..10")
    with zipfile.ZipFile(path) as zin:
        names = zin.namelist()
        ea = external_assets(names)
        missing = [t for t in track_ids if t not in ea]
        if missing:
            raise ValueError(f"no external_assets/<track>/*.ply for {missing}")
        prepared = read_marker(zin)
        done = set(prepared.get("tracks", []))
        if done and prepared.get("scale") not in (None, s):
            raise ValueError(f"USDZ was already scaled by {prepared.get('scale')}, not {s}")
        todo = [t for t in track_ids if t not in done]
        if not todo:
            return {"scaled": [], "skipped": sorted(track_ids), "scale": s}
        record = {
            "scale": s,
            "tracks": sorted(done | set(todo)),
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tool": "scripts/scene_edit_usdz.py",
        }
        members = {m: scale_ply(zin.read(m), s) for t in todo for m in ea[t]}
    members[marker_name(names)] = json.dumps(record, indent=2).encode()
    rewrite_usdz(path, members)
    return {"scaled": todo, "skipped": sorted(set(track_ids) - set(todo)), "scale": s}


# --- CLI ----------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("assets")
    a.add_argument("usdz")
    a.add_argument("--json", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("usdz")
    c.add_argument("--swap", default="")
    c.add_argument("--exclude", default="")
    c.add_argument("--allow-static", action="store_true")
    s = sub.add_parser("scale")
    s.add_argument("usdz")
    s.add_argument("--tracks", required=True)
    s.add_argument("--scale", type=float, required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "assets":
            inv = inventory(args.usdz)
            if args.json:
                print(json.dumps(inv, indent=2))
                return 0
            print(f"{'track':>8}  {'label':<14} {'moves_m':>8}  {'static':<6} {'asset':<5} scaled")
            for r in inv["tracks"]:
                print(
                    f"{r['track_id']:>8}  {str(r['label'])[:14]:<14} {fmt(r['displacement_m']):>8}  "
                    f"{'yes' if r['static'] else 'no':<6} {'ply' if r['ply'] else '-':<5} "
                    f"{'yes' if r['scaled'] else ''}"
                )
            print("ASSET_SWAP=<track>:<asset track> (asset = a row with 'ply'), EXCLUDE_OBJECTS=<track>,…")
            return 0
        if args.cmd == "check":
            problems = check(inventory(args.usdz), parse_swap(args.swap), parse_ids(args.exclude), args.allow_static)
            for p in problems:
                print(f"scene edit: {p}", file=sys.stderr)
            return 1 if problems else 0
        r = scale_usdz(args.usdz, parse_ids(args.tracks), args.scale)
        print(
            f"scaled x{r['scale']}: {','.join(r['scaled']) or '-'}"
            f"{'  (already scaled: ' + ','.join(r['skipped']) + ')' if r['skipped'] else ''}"
        )
        return 0
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        print(f"scene_edit_usdz: {e}", file=sys.stderr)
        return 2


def fmt(v) -> str:
    return "" if v is None else f"{v:.2f}"


if __name__ == "__main__":
    sys.exit(main())

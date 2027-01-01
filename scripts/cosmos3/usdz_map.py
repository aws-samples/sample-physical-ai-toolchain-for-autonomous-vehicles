#!/usr/bin/env python3
"""usdz_map.py: extracts only NVIDIA's map (clipgt/*.parquet and rig_trajectories.json of a NuRec sample USDZ).

  uvx --with huggingface_hub==<HF_HUB_VERSION> python -I usdz_map.py --clip <uuid> --revision <commit> --out DIR

The script reads byte ranges of the USDZ through HfFileSystem and does not download the whole USDZ. It writes to DIR
only the members whose names and sizes it checked in the zip index. It does not write any other name (with '..', an
absolute path or a subdirectory). It stops on a member over the size cap or a repeated name (zip slip and zip bomb).
The token is HF_TOKEN from the environment (scripts/hf_token.sh).
stdout: each written member and its sha256 (TAB-separated, one per line). Exit code 3 = this clip has no NVIDIA map
(an empty map does not mean "no lanes").
WARNING: the NuRec dataset is gated and confidential (THIRD_PARTY_LICENSES.md). Keep what this script writes on the
GPU instance.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import zipfile
from pathlib import Path

REPO = "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"
RELEASE = "26.04_release"  # the NuRec samples (sample_set/<release>/<clip>/<clip>.usdz)
MAP_ENTRY = re.compile(r"clipgt/[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}\.parquet")
RIG_ENTRY = "rig_trajectories.json"
# Limits, not measured sizes
MAX_ENTRY_BYTES = 256 << 20
MAX_TOTAL_BYTES = 1 << 30
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
REVISION_RE = re.compile(r"[A-Za-z0-9._/-]{1,128}")  # the runner requires a pinned commit (unless ALLOW_UNPINNED=1)
NO_MAP = 3


class NoMap(Exception):
    """This clip has no NVIDIA map."""


def usdz_path(clip: str, release: str = RELEASE) -> str:
    return f"datasets/{REPO}/sample_set/{release}/{clip}/{clip}.usdz"


def map_entries(infos: list[zipfile.ZipInfo]) -> list[zipfile.ZipInfo]:
    """Picks from the zip index the members to write (clipgt/<name>.parquet and rig_trajectories.json), and no other
    name."""
    picked = [i for i in infos if MAP_ENTRY.fullmatch(i.filename) or i.filename == RIG_ENTRY]
    names = [i.filename for i in picked]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"the USDZ lists {dup} more than once")
    big = [i.filename for i in picked if i.file_size > MAX_ENTRY_BYTES]
    if big:
        raise ValueError(f"{big} larger than {MAX_ENTRY_BYTES >> 20} MiB")
    if sum(i.file_size for i in picked) > MAX_TOTAL_BYTES:
        raise ValueError(f"the map entries are larger than {MAX_TOTAL_BYTES >> 20} MiB in total")
    if not any(MAP_ENTRY.fullmatch(n) for n in names):
        raise NoMap("the USDZ has no clipgt/*.parquet map entries")
    if RIG_ENTRY not in names:
        raise ValueError(f"the USDZ has map entries but no {RIG_ENTRY} (the map cannot be placed)")
    return picked


def extract(zf: zipfile.ZipFile, infos: list[zipfile.ZipInfo], out: Path) -> list[tuple[str, str]]:
    """Writes the picked members to out/<name>. It checks the cap against the bytes read, not the size in the index.
    Returns [(name, sha256)]."""
    done = []
    for info in infos:
        dest = out / info.filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        h, n = hashlib.sha256(), 0
        with zf.open(info) as src, open(dest, "wb") as dst:
            while chunk := src.read(1 << 20):
                n += len(chunk)
                if n > MAX_ENTRY_BYTES:
                    raise ValueError(f"{info.filename} expands beyond {MAX_ENTRY_BYTES >> 20} MiB")
                h.update(chunk)
                dst.write(chunk)
        done.append((info.filename, h.hexdigest()))
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clip", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--release", default=RELEASE)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if (
        not UUID_RE.fullmatch(a.clip)
        or not REVISION_RE.fullmatch(a.revision)
        or not re.fullmatch(r"[0-9a-z_.]+", a.release)
    ):
        ap.error("--clip is a clip UUID, --revision a commit (or branch), --release a release folder name")
    from huggingface_hub import HfFileSystem

    path = usdz_path(a.clip, a.release)
    try:
        with HfFileSystem().open(path, "rb", revision=a.revision) as f, zipfile.ZipFile(f) as zf:
            rows = extract(zf, map_entries(zf.infolist()), a.out)
    except FileNotFoundError:
        print(f"no NVIDIA map: {path} is not in {REPO}@{a.revision}", file=sys.stderr)
        return NO_MAP
    except NoMap as e:
        print(f"no NVIDIA map: {path}: {e}", file=sys.stderr)
        return NO_MAP
    except (ValueError, zipfile.BadZipFile) as e:
        print(f"ERROR: {path}: {e}", file=sys.stderr)
        return 1
    for name, sha in rows:
        print(f"{name}\t{sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

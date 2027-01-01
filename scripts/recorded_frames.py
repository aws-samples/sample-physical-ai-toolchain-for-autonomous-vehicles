#!/usr/bin/env python3
"""recorded_frames.py — AlpaSim RENDERER=recorded: replace NuRec's force-GT frame cache with the logged camera images.

docs/design/safety-evidence.md D4. scripts/log_replay.sh calls it. The first log replay pass (EGO=logged, the NuRec
pass) fills the AlpaSim cache <cache_dir>/<scene>/<signature>/<camera>__<start_us>_<end_us>.<jpeg|png> at the trigger
times of the runtime itself. The script replaces each frame with the logged frame whose exposure end is nearest to
its <end_us>, and puts it at the same relative path in the cache of the second pass (the recorded pass). In the second
pass, every frame hits the cache, so NRE renders no frame (if it rendered one, a new file would appear in the cache,
and check counts it).

  python3 -I recorded_frames.py source <run.json of NuRec> --bucket B --run-id R --out source.json
      the frame source. stdout is TSV: line 1 "clip<TAB><uuid><TAB><uri><TAB><revision>" or
      "dataset<TAB><seq><TAB><uri><TAB>-". For a dataset, "object<TAB><key><TAB><etag><TAB><size><TAB><rel>" lines
      follow (the keys to fetch and the ETags to compare)
  python3 -I recorded_frames.py fetched source.json <dir>          is each listed object in <dir>, with its listed size?
  <python of the ncore venv> -I recorded_frames.py swap --nurec-cache C1 --out-cache C2 --ncore-dir D --ncore-lib L \
      --source source.json --index index.json
  python3 -I recorded_frames.py check --out-cache C2 --index index.json --out aggregate/recorded-frames.json
      "recorded_frames=<n> nre_frames=<m>". Exit 1 if a file other than the replaced ones (a frame that NRE rendered)
      or a changed file exists, or if replaced files are missing or none exist

Inputs are not trusted: the run.json of NuRec is only a claim about the source. The script accepts
only an NCore clip on HF (with a 40-hex revision) or a complete listing under datasets/ or ncore/ of the same bucket. The driver
container can also write the cache, so the script reads only regular files with matching names, and Pillow opens only
the image headers, under its pixel limit.
Dependencies: source / fetched / check use only the standard library. swap needs Pillow, nvidia-ncore
(scripts/ncore_clip.sh ncore_venv) and scripts/transfer_ncore/ncore_to_mp4.py.
⚠️ The logged frames and their listing are PhysicalAI-AV (NVIDIA confidential): keep them in the artifacts bucket and on the
desktop.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import os
import re
import stat
import statistics
import sys
from pathlib import Path

NCORE_CLIPS = "hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NCore/clips/"
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
REV_RE = re.compile(r"[0-9a-f]{40}")
# One segment of an S3 key ('.' / '..' fail on the first character; '=' for the key=value folders of ncore/)
SEG_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._=-]{0,254}")
# NCore scenes and NCore exports: the AlpaSim role reads both (stacks/base_stack.py GPU_READ_PREFIXES)
DATASET_PREFIXES = ("datasets/", "ncore/")
# An S3 ETag: 32 hex, multipart: -<part count>
ETAG_RE = re.compile(r"[0-9a-f]{32}(-[1-9][0-9]{0,4})?")
# The names of AlpaSim's force_gt_frame_cache.py: <scene>/<signature>/ ('/' and '..' become '_') and
# <camera>__<start_us>_<end_us>.<ImageFormat name in lower case>
DIR_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,254}")
FRAME_RE = re.compile(
    r"(?P<camera>[A-Za-z0-9_.-]{1,128})__(?P<start>[0-9]{1,19})_(?P<end>[0-9]{1,19})\.(?P<ext>jpeg|png)"
)
FORMATS = {"jpeg": "JPEG", "png": "PNG"}


# --- Frame source (run.json of NuRec) --------------------------------------------------------------------------
def source_from_record(record, bucket: str, run_id: str) -> dict:
    """The inputs of a NuRec run.json -> the frame source.

    stage and run_id must match the run folder where the runner read it (runs/stage=nurec/dt=<dt>/run_id=<run_id>/), and there must be exactly one source: an NCore clip on HF (clip:<uuid>,
    40-hex revision), or a datasets/ or ncore/ prefix of the same bucket (a resolved, complete listing with an ETag and a
    size for each key). Anything else raises ValueError.
    """
    where = f"the run.json of nurec run {run_id}"
    if not isinstance(record, dict) or record.get("stage") != "nurec" or record.get("run_id") != run_id:
        raise ValueError(f"{where} is not that NuRec run's record")
    entries = [
        e
        for e in record.get("inputs") or []
        if isinstance(e, dict) and (str(e.get("name") or "").startswith("clip:") or e.get("name") == "dataset")
    ]
    if len(entries) != 1:
        raise ValueError(f"{where} names {len(entries)} frame sources (clip:<uuid> or dataset), not one")
    e, uri = entries[0], entries[0].get("uri")
    if e["name"] != "dataset":
        clip, rev = e["name"][len("clip:") :], e.get("revision")
        if not UUID_RE.fullmatch(clip) or uri != f"{NCORE_CLIPS}{clip}/":
            raise ValueError(f"{where}: {e['name']} at {uri!r} is not a clip of {NCORE_CLIPS}")
        if not (isinstance(rev, str) and REV_RE.fullmatch(rev)):
            raise ValueError(f"{where}: clip {clip} at revision {rev!r}, not a 40-hex commit")
        return {"kind": "clip", "id": clip, "uri": uri, "revision": rev, "objects": []}
    base = f"s3://{bucket}/"
    allowed = tuple(base + p for p in DATASET_PREFIXES)
    key_prefix = uri[len(base) :] if isinstance(uri, str) and uri.startswith(allowed) else ""
    if not key_prefix.endswith("/") or not all(SEG_RE.fullmatch(s) for s in key_prefix[:-1].split("/")):
        raise ValueError(f"{where}: dataset {uri!r} is not a prefix under {' or '.join(allowed)}")
    listed = e.get("objects")
    if e.get("resolved") is not True or e.get("truncated") is not False or not isinstance(listed, list) or not listed:
        raise ValueError(f"{where}: the listing of {uri} is unresolved, truncated or empty")
    objects = []
    for o in listed:
        key, etag, size = (o.get("key"), o.get("etag"), o.get("size")) if isinstance(o, dict) else (None, None, None)
        if isinstance(key, str) and key.endswith("/") and size == 0:
            continue  # a folder marker
        rel = key[len(key_prefix) :] if isinstance(key, str) and key.startswith(key_prefix) else ""
        if not rel or not all(SEG_RE.fullmatch(s) for s in rel.split("/")):
            raise ValueError(f"{where}: listed key {key!r} is not a plain key under {key_prefix}")
        if not (isinstance(etag, str) and ETAG_RE.fullmatch(etag)):
            raise ValueError(f"{where}: {key} has no S3 ETag ({etag!r})")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"{where}: {key} has no size ({size!r})")
        objects.append({"key": key, "etag": etag, "size": size, "rel": rel})
    if not objects or len({o["rel"] for o in objects}) != len(objects):
        raise ValueError(f"{where}: the listing of {uri} has no objects or repeats a key")
    return {
        "kind": "dataset",
        "id": key_prefix[:-1].rsplit("/", 1)[-1],
        "uri": uri,
        "revision": None,
        "objects": objects,
    }


def fetched_errors(source: dict, root: Path) -> list[str]:
    """Is each listed object a regular file at <root>/<rel>, with its listed size? (The fetch compared the ETags.)"""
    errors = []
    for o in source["objects"]:
        try:
            st = (root / o["rel"]).lstat()
        except FileNotFoundError:
            errors.append(f"{o['key']}: not fetched")
            continue
        if not stat.S_ISREG(st.st_mode) or st.st_size != o["size"]:
            errors.append(f"{o['key']}: {st.st_size} bytes, the listing says {o['size']}")
    return errors


# --- Reading the cache and matching the times ------------------------------------------------------------------
def _only_dir(d: Path, what: str) -> Path:
    entries = list(os.scandir(d))
    if len(entries) != 1 or not entries[0].is_dir(follow_symlinks=False) or not DIR_RE.fullmatch(entries[0].name):
        raise ValueError(f"{d}: expected exactly one {what} directory, found {sorted(e.name for e in entries)[:5]}")
    return Path(entries[0].path)


def cache_frames(root: Path) -> list[dict]:
    """The cache of the NuRec pass: exactly one <scene>/<signature>/, with only regular files with matching names in it.

    It stops at a symbolic link, another name, a nested directory or an unfinished .tmp-* file.
    """
    sig = _only_dir(_only_dir(root, "scene"), "render signature")
    frames = []
    for e in sorted(os.scandir(sig), key=lambda x: x.name):
        m = FRAME_RE.fullmatch(e.name)
        if not m or not e.is_file(follow_symlinks=False):
            raise ValueError(f"{sig}: unexpected entry {e.name!r} (only <camera>__<start>_<end>.jpeg|png files)")
        frames.append(
            {
                "path": str(Path(e.path).relative_to(root)),
                "camera": m["camera"],
                "start": int(m["start"]),
                "end": int(m["end"]),
                "ext": m["ext"],
            }
        )
    if not frames:
        raise ValueError(f"{sig}: no cached frame")
    return sorted(frames, key=lambda f: (f["camera"], f["end"], f["start"]))


def nearest_frame(times: list[int], end: int) -> int:
    """The index of the exposure end time (ascending) nearest to end.

    If it is more than half the logged frame period (the median interval) away, raise ValueError (an offset of the time
    base also stops here).
    """
    if len(times) < 2:
        raise ValueError("a camera needs two logged frames for its frame period")
    period = statistics.median(b - a for a, b in zip(times, times[1:]))
    i = bisect.bisect_left(times, end)
    j = min((k for k in (i - 1, i) if 0 <= k < len(times)), key=lambda k: abs(times[k] - end))
    if 2 * abs(times[j] - end) > period:
        raise ValueError(
            f"no logged frame within half a frame period ({period / 2:g} us) of {end} us "
            f"(nearest {times[j]} us, {times[j] - end:+d} us)"
        )
    return j


class NcoreClip:
    """The logged clip (NCore (V4) loader of scripts/transfer_ncore/ncore_to_mp4.py): camera_ids / timestamps / image"""

    def __init__(self, ncore_dir: Path, ncore_lib: Path):
        sys.path.insert(0, str(ncore_lib))
        import ncore_to_mp4  # noqa: E402  (scripts/transfer_ncore/, copied next to the clip by log_replay.sh)

        self._n = ncore_to_mp4
        self._loader = ncore_to_mp4.load_ncore_clip(ncore_dir)
        self.camera_ids = list(self._loader.camera_ids)

    def timestamps(self, camera: str) -> list[int]:
        return self._n.camera_timestamps(self._loader, camera)

    def image(self, camera: str, i: int):
        return self._loader.get_camera_sensor(camera).get_frame_image_array(i)


def swap(nurec_cache: Path, out_cache: Path, clip, source: dict) -> dict:
    """Replace each cached frame with a logged frame.

    The logged frame is the one of the same camera whose exposure end is nearest to <end> (within half a period). It is
    written at the same relative path in out_cache, with the size and format of the cached frame (for JPEG, the same
    quantisation tables and subsampling). If the aspect ratios differ by more than a rounding of 1 pixel, it stops.
    Returns the index (camera, frame_end_us, logged_end_us, path and sha256 of each frame).
    """
    from PIL import Image, JpegImagePlugin  # only swap uses it (the pillow of the ncore venv)

    times: dict[str, list[tuple[int, int]]] = {}
    out = []
    for f in cache_frames(nurec_cache):
        cam = f["camera"]
        if cam not in clip.camera_ids:
            raise ValueError(f"{f['path']}: camera {cam} is not in the clip (has {', '.join(clip.camera_ids)})")
        if cam not in times:
            times[cam] = sorted((t, i) for i, t in enumerate(clip.timestamps(cam)))
        order = times[cam]
        try:
            j = nearest_frame([t for t, _ in order], f["end"])
        except ValueError as e:
            raise ValueError(f"{f['path']}: {e}") from None
        logged_end, index = order[j]
        with Image.open(nurec_cache / f["path"]) as cached:  # header only (under Pillow's MAX_IMAGE_PIXELS)
            if cached.format != FORMATS[f["ext"]]:
                raise ValueError(f"{f['path']}: a {cached.format} image, not {FORMATS[f['ext']]}")
            (cw, ch), mode = cached.size, cached.mode
            save = {"qtables": cached.quantization} if cached.format == "JPEG" else {}
            if cached.format == "JPEG" and JpegImagePlugin.get_sampling(cached) >= 0:
                save["subsampling"] = JpegImagePlugin.get_sampling(cached)
        real = Image.fromarray(clip.image(cam, index))
        rw, rh = real.size
        if abs(round(rh * cw / rw) - ch) > 1:
            raise ValueError(f"{f['path']}: the cached frame is {cw}x{ch}, the logged one {rw}x{rh} (another aspect)")
        buf = io.BytesIO()
        real.resize((cw, ch), Image.Resampling.LANCZOS).convert(mode).save(buf, FORMATS[f["ext"]], **save)
        dest = out_cache / f["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        for d in (dest.parent, dest.parent.parent, out_cache):
            d.chmod(0o777)  # as the AlpaSim cache: the runtime can write a missed frame, and check counts it
        with open(dest, "xb") as fh:  # the second-pass cache starts empty (stop if the file exists)
            fh.write(buf.getvalue())
        out.append(
            {
                "camera": cam,
                "frame_end_us": f["end"],
                "logged_end_us": logged_end,
                "path": f["path"],
                "sha256": hashlib.sha256(buf.getvalue()).hexdigest(),
            }
        )
    return {"clip": source["id"], "source": source["uri"], "revision": source["revision"], "frames": out}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(out_cache: Path, index: dict) -> dict:
    """The cache after the recorded pass: the count of replaced files (path and sha256 as in the index), the count of
    other files (frames that NRE rendered, changed or irregular files), and the count of missing files.

    This is the content of recorded-frames.json.
    """
    want = {f["path"]: f["sha256"] for f in index["frames"]}
    recorded, nre = set(), []

    def walk(d: Path, rel: str) -> None:
        for e in os.scandir(d):
            r = f"{rel}{e.name}"
            if e.is_dir(follow_symlinks=False):
                walk(Path(e.path), r + "/")
            elif e.is_file(follow_symlinks=False) and want.get(r) == _sha256(e.path):
                recorded.add(r)
            else:
                nre.append(r)

    if out_cache.is_dir():
        walk(out_cache, "")
    return {
        "clip": index["clip"],
        "source": index["source"],
        "revision": index["revision"],
        "frames": [{k: f[k] for k in ("camera", "frame_end_us", "logged_end_us")} for f in index["frames"]],
        "recorded_frames": len(recorded),
        "nre_frames": len(nre),
        "missing": len(set(want) - recorded),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("source")
    s.add_argument("record", type=Path)
    s.add_argument("--bucket", required=True)
    s.add_argument("--run-id", required=True)
    s.add_argument("--out", required=True, type=Path)
    f = sub.add_parser("fetched")
    f.add_argument("source", type=Path)
    f.add_argument("dir", type=Path)
    w = sub.add_parser("swap")
    for k in ("--nurec-cache", "--out-cache", "--ncore-dir", "--ncore-lib", "--source", "--index"):
        w.add_argument(k, required=True, type=Path)
    c = sub.add_parser("check")
    for k in ("--out-cache", "--index", "--out"):
        c.add_argument(k, required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "source":
            src = source_from_record(json.loads(a.record.read_text(encoding="utf-8")), a.bucket, a.run_id)
            a.out.write_text(json.dumps(src, indent=1), encoding="utf-8")
            print("\t".join((src["kind"], src["id"], src["uri"], src["revision"] or "-")))
            for o in src["objects"]:
                print("\t".join(("object", o["key"], o["etag"], str(o["size"]), o["rel"])))
            return 0
        if a.cmd == "fetched":
            errors = fetched_errors(json.loads(a.source.read_text(encoding="utf-8")), a.dir)
            for e in errors:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1 if errors else 0
        if a.cmd == "swap":
            source = json.loads(a.source.read_text(encoding="utf-8"))
            index = swap(a.nurec_cache, a.out_cache, NcoreClip(a.ncore_dir, a.ncore_lib), source)
            a.index.write_text(json.dumps(index, indent=1), encoding="utf-8")
            deltas = [abs(x["logged_end_us"] - x["frame_end_us"]) for x in index["frames"]]
            print(f"swapped={len(deltas)} max_delta_us={max(deltas)}")
            return 0
        got = check(a.out_cache, json.loads(a.index.read_text(encoding="utf-8")))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(got, indent=1), encoding="utf-8")
        print(
            f"recorded_frames={got['recorded_frames']} nre_frames={got['nre_frames']}"
            + (f" missing={got['missing']}" if got["missing"] else "")
        )
        return 1 if got["nre_frames"] or got["missing"] or not got["recorded_frames"] else 0
    except (OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

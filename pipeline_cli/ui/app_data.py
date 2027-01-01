"""The data pages: a drive's inputs and outputs, its clips and captions, a clip, a label set and Datasets."""

from __future__ import annotations

import contextlib
import hashlib
import re
from pathlib import Path
from pipeline_cli.core import aws as core_aws, hints, mask, prefixes
from pipeline_cli.core.errors import BadKey, NotDeployed, NotFound
from pipeline_cli.lib import coverage as lib_coverage
from pipeline_cli.lib import readiness as lib_readiness
from pipeline_cli.lib import recording as lib_recording
from pipeline_cli.lib import search as lib_search
from pipeline_cli.lib import sources as lib_sources
from pipeline_cli.lib.runs import (
    LAYOUT_BUCKET,
    state,
)
from pipeline_cli.ui.common import (
    NC,
    QS,
    as_profile,
    aws_profile,
    layout,
    repo,
)
from pipeline_cli.ui.app_common import CAPTIONS_SUFFIX, CURATE_CAPTIONS, io_ref, launch_row
from pipeline_cli.ui.app_runs import ncore_handoffs
from pipeline_cli.ui.results import finish_results
from pipeline_cli.ui.results_data import _cam_word, _caption_counts, _hit_tags, read_ncore, tag_view
from pipeline_cli.ui.results_words import _clean, _count


# A drive's clip window folder and a camera ID of its clips.json
CLIP_WINDOW_DIR = re.compile(r"clips/source=([^/]+)/drive_id=([^/]+)/window=([0-9]{1,4})s/")
CLIP_CAMERA = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
CLIPS_PAGE = 48  # cards per read: each reads its captions and tags
CLIP_CAPTION_MAX = 2000  # a card holds its whole caption
# An NCore sequence: <seq>.json beside <seq>.ncore4.zarr.itar. A name with a drive and its seconds opens the drive's
# original clips: ncore_convert.sequence_id's <drive>_t<start s>_d<duration s>, or a converter's own window name
# <drive>-<start s>s-<end s>s[-<tag>]. The drive is case-folded (drive IDs are lower case).
NCORE_SEQUENCE_META = re.compile(r"(?P<seq>[A-Za-z0-9][A-Za-z0-9_.-]{0,191})\.json")
NCORE_SEQUENCE_NAMES = (
    re.compile(r"(?P<drive>.{1,128})_t(?P<start>[0-9]{1,6})_d(?P<duration>[0-9]{1,6})"),
    re.compile(r"(?P<drive>.{1,128}?)-(?P<start>[0-9]{1,6})s-(?P<end>[0-9]{1,6})s(?:-[A-Za-z0-9_.-]{1,64})?"),
)
CLIP_WINDOW_NAME = re.compile(r"window=([0-9]{1,4})s/")
ORIGIN_CLIPS = 60
# Most caption outputs of a run.json that its run page reads (one read each). caption.py names them "captions" (they
# passed the text check) and "captions-withheld"
CAPTION_RUN_MAX = 200
CAPTION_OUTPUTS = ("captions", "captions-withheld")
CAPTION_WITHHELD_SAY = "Withheld by the text check"
# ODD coverage keeps its listing of the index metadata this long. Refresh reads it again
COVERAGE_S = 600
# The newest import runs whose checks/ a drive's checks page lists to find checks.json
NCORE_RUNS_READ = 5
# The sequence ID of a dataset route's own converter (nuScenes, Argoverse 2), as in sequence/<sequence>.json
NCORE_SEQUENCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
ODD_EXAMPLES = "docs/examples"
ODD_PATH_MAX = 1024


def odd_files() -> list[dict]:
    """The checkout's example ODD files: {path (relative to the checkout), name}."""
    return [
        {"path": f"{ODD_EXAMPLES}/{p.name}", "name": p.stem}
        for p in sorted((repo.ROOT / ODD_EXAMPLES).glob("odd-*.yaml"))
        if p.is_file()
    ]


def odd_path(given: str) -> str | None:
    """The real path of a target ODD .yaml or .yml file, None for ''. BadKey unless it is under the home folder or the
    checkout: the page opens no other file."""
    if not given:
        return None
    p = Path(given) if len(given) <= ODD_PATH_MAX and given.isprintable() else None
    if p is None or p.suffix.lower() not in (".yaml", ".yml"):
        raise BadKey(f"{given[:80]!r} is not a .yaml or .yml file: give a path in this checkout or an absolute path")
    # A link loop (RuntimeError on Python 3.12), a long name or an unreadable folder (OSError) is a refusal, not a
    # server error
    try:
        real = (p if p.is_absolute() else repo.ROOT / p).resolve()
        inside = any(real.is_relative_to(r) for r in (Path.home().resolve(), repo.ROOT.resolve()))
        found = inside and real.is_file()
    except (OSError, RuntimeError) as e:
        raise BadKey(f"{given[:80]!r}: {getattr(e, 'strerror', None) or 'cannot be read'}") from None
    if not inside:
        raise BadKey(f"{given[:80]!r} is outside your home folder and this checkout")
    if not found:
        raise BadKey(f"{given[:80]!r}: no such file")
    return str(real)


def odd_label(path: str | None) -> str | None:
    """The panel's name of an ODD file: relative to the checkout, or ~/…, so a screenshot holds no user name. The plan
    line keeps the real path."""
    if not path:
        return None
    real = Path(path)
    for root, lead in ((repo.ROOT.resolve(), ""), (Path.home().resolve(), "~/")):
        if real.is_relative_to(root):
            return lead + str(real.relative_to(root))
    return path


def _setting(key: str):
    """A pai.toml setting by its context key, else its default. None when pai.toml cannot be read."""
    cfg = repo.config()
    try:
        s = next(x for x in cfg.SETTINGS if x.ctx == key)
        return cfg.effective().get(key, cfg.default(s))
    except cfg.ConfigError:
        return None


def odd_setting() -> str | None:
    """pai.toml [ui] odd_file, the target ODD of the Overview and ODD coverage, else None."""
    got = _setting("oddFile")
    return got if isinstance(got, str) and got else None


def _caption_windows() -> int | None:
    """[stages.captions] windows: the windows of each drive that a caption job captions (0: every one)."""
    got = _setting("captionWindows")
    try:
        return None if got is None else int(got)
    except (TypeError, ValueError):
        return None


def _caption_of(doc, name: str) -> tuple[dict | None, str | None, bool]:
    """(entry, caption, withheld) of name in a <camera>.captions.json, by the readers' rule (layout.caption_text). The
    page never shows a text that the rule drops."""
    clips = doc.get("clips") if isinstance(doc, dict) and not doc.get("_unreadable") else None
    entry = (
        next((c for c in clips if isinstance(c, dict) and c.get("name") == name), None)
        if isinstance(clips, list)
        else None
    )
    if entry is None:
        return None, None, False
    text = layout.caption_text(doc, name)
    raw = entry.get("caption")
    held = text is None and ("withheld" in entry or (isinstance(raw, str) and bool(raw.strip())))
    return entry, text, held


CURATE_CAPTIONS_MAX = 8 << 20  # a run with many clips exceeds prefixes.TEXT_MAX
_CLIP_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_WINDOW = re.compile(r"([0-9]{1,9})_([0-9]{1,9})")
# The guide of a staged source's download step (import_flow)
DATASETS_GUIDE = "docs/datasets.md"
# caption_image states in which a caption launch refuses until a fill: a tag other than the checkout's, or none in ECR
CAPTION_IMAGE_NOT_READY = ("differs", "stale", "missing")
# A drive step's state (lib/recording.py _box) as the block's lamp and word
IO_BOX = {
    "done": ("ok", "Done"),
    "failed": ("failed", "Failed"),
    "negative": ("negative", "Did not pass"),
    "running": ("running", "Running"),
    "waiting": ("idle", "Waiting"),
    "open": ("idle", "Not yet"),
}


def _example_licence(rel: str) -> dict | None:
    """The first licence (licence_id, https url) of a source's example records file, for the import table. The
    operator's own copy is the record: the page decides nothing from it."""
    try:
        text = (repo.ROOT / rel).read_text(encoding="utf-8")
    except OSError:
        return None
    at = text.find("\nlicences:")
    lid = re.search(r"^\s+licence_id:\s*([^#\n]*[^#\s])", text[at:], re.M) if at >= 0 else None
    url = re.search(r"^\s+url:\s*(https://[^\s\"'<>]+)\s*$", text[at:], re.M) if lid else None
    if not lid:
        return None
    return {"id": mask.one_line(lid.group(1), 80), **({"url": url.group(1)} if url else {})}


def _confidential_source(name: str) -> bool:
    """Whether a source's data is PhysicalAI-AV's, by lineage's rule. Fails closed: True when the rule cannot tell."""
    try:
        return bool(lib_search.SRC.confidential_source(f"clips/source={name}/"))
    except Exception:  # noqa: BLE001
        return True


def io_box(word: str, box: dict | None) -> dict:
    """A drive step (its word and state) as a row with its lamp."""
    kind, said = IO_BOX.get((box or {}).get("state"), ("unknown", "Not known"))
    return {"k": word, "v": said, "lamp": kind}


class DataPages:
    """The data pages' methods of App."""

    def curate_captions(self, where: str, prefix: str, objects: list[dict], live: bool) -> dict:
        """A `launch curate` run's CURATE_CAPTIONS as clip_captions rows, with frames instead of times."""
        key = prefix + CURATE_CAPTIONS
        doc = self.cache.get(
            ("curate-captions", where, key),
            30 if live else 3600,
            lambda: self.read_json(where, key, CURATE_CAPTIONS_MAX),
        )
        if not isinstance(doc, dict) or doc.get("_unreadable"):
            return {"key": key, "unreadable": True, "clips": []}
        have = {o["key"] for o in objects}
        rows: list[dict] = []
        for source, clips in doc.items():
            if not isinstance(clips, dict):
                continue
            for uid, windows in clips.items():
                if not (isinstance(uid, str) and _CLIP_UUID.fullmatch(uid)) or not isinstance(windows, dict):
                    continue
                clip = f"{prefix}output/clips/{uid}.mp4"
                for w, text in sorted(
                    windows.items(), key=lambda kv: int(m.group(1)) if (m := _WINDOW.fullmatch(str(kv[0]))) else 0
                ):
                    m = _WINDOW.fullmatch(str(w))
                    if not m or len(rows) >= prefixes.MAX_LIST:
                        continue
                    rows.append(
                        {
                            "name": f"{uid}.mp4",
                            "key": clip if clip in have else None,
                            "frames": [int(m.group(1)), int(m.group(2))],
                            "source": source if isinstance(source, str) else None,
                            # the whole caption, not a search hit's line (CAPTION_MAX)
                            "caption": text[:CLIP_CAPTION_MAX] if isinstance(text, str) else None,
                        }
                    )
        return {"key": key, "model": None, "clips": rows}

    def clip_captions(self, where: str, prefix: str, objects: list[dict]) -> dict:
        """A clip folder's <camera>.captions.json files, one row per camera. A file counts only for its own
        <camera>.mp4. A withheld row has no text (_caption_of). The text is model output: the page shows it as text."""
        files = sorted(
            o["key"] for o in objects if o["key"].endswith(CAPTIONS_SUFFIX) and "/" not in o["key"][len(prefix) :]
        )[: prefixes.MAX_LIST]
        have = {o["key"] for o in objects}
        num = lambda v: v if isinstance(v, (int, float)) and not isinstance(v, bool) else None  # noqa: E731
        rows, models = [], set()
        for key in files:
            doc = self.get_json(where, key, ttl=60)
            name = key[len(prefix) : -len(CAPTIONS_SUFFIX)] + ".mp4"
            c, text, held = _caption_of(doc, name)
            if c is None:
                continue
            clip = layout.parse_clip_file(LAYOUT_BUCKET[where], key) if held and where in LAYOUT_BUCKET else None
            drive, n = (clip or {}).get("drive_id"), (clip or {}).get("clip")  # n: the folder's clip=<NNNNNN>
            n = int(n) if isinstance(n, str) and n.isdigit() else None
            rows.append(
                {
                    "name": name,
                    "key": f"{prefix}{name}" if f"{prefix}{name}" in have else None,
                    "start_s": num(c.get("start_s")),
                    "end_s": num(c.get("end_s")),
                    "caption": text[:CLIP_CAPTION_MAX] if text else None,
                    **({"withheld": True, **self.held_say(doc, c, drive, n)} if held else {}),
                }
            )
            if isinstance(doc.get("model"), str):
                models.add(doc["model"])
        key = f"{prefix}*{CAPTIONS_SUFFIX}"
        if not rows:
            return {"key": key, "unreadable": True, "clips": []}
        return {"key": key, "model": ", ".join(sorted(models)) or None, "clips": rows}

    def _clip_index(self, src: str, drive: str, window: int) -> tuple[list[str], list[dict]]:
        """A window's clips.json: (cameras, [{clip, cameras it has}]). NotFound before split writes it."""
        idx = self.get_json("lake", layout.clips_index_key(src, drive, window), ttl=600)
        if not isinstance(idx, dict) or idx.get("_unreadable"):
            raise NotFound("no clips.json in this folder yet: split writes it once every camera is cut")
        cams = [c for c in (idx.get("cameras") or []) if isinstance(c, str) and CLIP_CAMERA.fullmatch(c)]
        clips = [
            {"clip": c["clip"], "cameras": [x for x in c.get("cameras") or [] if x in cams]}
            for c in (idx.get("clips") or [])
            if isinstance(c, dict) and type(c.get("clip")) is int and isinstance(c.get("cameras") or [], list)
        ]
        return cams, clips

    def _clip_camera(self, folder: str, cam: str, ts, schema: dict) -> dict:
        """One camera of a clip folder: its captions and tags files, and what of them counts by the readers' rule.
        held: the text check withheld the caption."""
        name = f"{cam}.mp4"
        doc = self.get_json("lake", f"{folder}{cam}.captions.json", ttl=600)
        entry, text, held = _caption_of(doc, name)
        tdoc = self.get_json("lake", f"{folder}{cam}.tags.json", ttl=600)
        tentry = (
            (tdoc.get("clips") or {}).get(name)
            if isinstance(tdoc, dict) and isinstance(tdoc.get("clips"), dict)
            else None
        )
        tags = None
        if layout.tags_count(tentry, text is not None) and isinstance(tentry.get("tags"), dict):
            try:
                tags = ts.read(schema, tentry["tags"])  # as the search index reads them
            except (ValueError, KeyError, TypeError):
                tags = None
        return {
            "doc": doc,
            "entry": entry,
            "text": text,
            "held": held,
            "tags_doc": tdoc,
            "tags_entry": tentry,
            "tags": tags,
        }

    def window_clips(self, prefix: str, camera: str | None = None, offset: int = 0) -> dict:
        """A clip window folder as cards like search hits: CLIPS_PAGE clips from offset, of one camera (default: the
        first front one). cache_first: a card's caption plan refuses until the cache is ready. Model output comes back
        cleaned."""
        m = CLIP_WINDOW_DIR.fullmatch(prefix or "")
        L = layout
        if not m or not L.SOURCE_RE.fullmatch(m[1]) or not L.DRIVE_ID_RE.fullmatch(m[2]) or not 1 <= int(m[3]) <= 9999:
            raise BadKey("not a clip window folder (clips/source=<s>/drive_id=<d>/window=<w>s/)")
        if not isinstance(offset, int) or offset < 0:
            raise BadKey("offset: a whole number from 0")
        src, drive, window = m[1], m[2], int(m[3])
        cams, clips = self._clip_index(src, drive, window)
        if camera and camera not in cams:
            raise BadKey("camera: not a camera of this drive's clips")
        cam = camera or next((c for c in cams if "front" in c), cams[0] if cams else None)
        ts, schema = lib_sources._tag_schema([])

        def card(c: dict) -> dict:
            n, name = c["clip"], f"{cam}.mp4"
            folder = f"{prefix}clip={n:06d}/"
            here = cam is not None and cam in c["cameras"]
            s = self._clip_camera(folder, cam, ts, schema) if here else {}
            cap, held, tags = s.get("text"), s.get("held"), s.get("tags")
            try:
                chips = _hit_tags(ts.index_values(schema, tags)) if isinstance(tags, dict) else {}
            except (ValueError, KeyError, TypeError):
                chips = {}
            start = n * window
            return {
                "name": f"{folder}{name}",
                "cells": [f"{start}–{start + window} s", ""],
                **(
                    {"caption": _clean(cap, CLIP_CAPTION_MAX)}
                    if cap
                    else {"note": f"Caption {CAPTION_WITHHELD_SAY[0].lower()}{CAPTION_WITHHELD_SAY[1:]}"}
                    if held
                    else {}
                ),
                **chips,
                "files": [{"b": "lake", "key": f"{folder}{name}", "kind": "video"}] if here else [],
                "state": "absent"
                if not here
                else "withheld"
                if held
                else "none"
                if not cap
                else "tags"
                if isinstance(tags, dict)
                else "caption",
                # for the card's camera switch
                **({"cameras": c["cameras"]} if not here else {}),
                **(self.held_say(s["doc"], s["entry"], drive, n) if held else {}),
            }

        items = list(self.pool.map(card, clips[offset : offset + CLIPS_PAGE]))
        # Only a page with a plan reads the caption image's state (both reads cached). bin/lake_machine.py names the
        # fill of each state
        try:
            img_state = (self.caption_image([]) or {}).get("state") if any("plan" in x for x in items) else None
            first = img_state in CAPTION_IMAGE_NOT_READY
        except Exception:  # noqa: BLE001  unreadable: no line before the plan (the cards still show)
            first = False
        return {
            "drive": drive,
            "source": src,
            "window": window,
            "cameras": cams,
            "camera": cam,
            "total": len(clips),
            "offset": offset,
            "page": CLIPS_PAGE,
            "items": items,
            **({"cache_first": True} if first else {}),
        }

    def clip(self, key: str) -> dict:
        """One clip for the clip page (GET /api/clip): key is a <camera>.mp4 or the clip's folder (its first front
        camera), BadKey for any other. Reads only. A withheld caption has held_say, never its text. Model output comes
        back cleaned."""
        L, lake = layout, LAYOUT_BUCKET["lake"]
        p = L.parse_key(lake, key) if isinstance(key, str) and len(key) <= 1024 else None
        f = L.parse_clip_file(lake, key) if p and p["template"] == "clip" and p["path"] else None
        if not p or p["template"] != "clip" or (p["path"] and (not f or f["kind"] != "mp4")):
            raise BadKey(
                "not a clip of a drive's clip window (clips/source=<s>/drive_id=<d>/window=<w>s/clip=<NNNNNN>/ or "
                "a <camera>.mp4 in it)"
            )
        self.check_key("lake", key)
        src, drive, n, window = p["source"], p["drive_id"], int(p["clip"]), int(p["window"][:-1])
        folder = L.clip_dir(src, drive, n, window)
        cams, clips = self._clip_index(src, drive, window)
        at = next((i for i, c in enumerate(clips) if c["clip"] == n), None)
        if at is None:
            raise NotFound(f"clip {n:06d} is not in this window's clips.json")
        mine = clips[at]["cameras"]
        cam = f["camera"] if f else next((c for c in mine if "front" in c), mine[0] if mine else None)
        if cam is not None and cam not in cams:
            raise BadKey("camera: not a camera of this drive's clips")
        ts, schema = lib_sources._tag_schema([])
        sides = dict(zip(mine, self.pool.map(lambda c: self._clip_camera(folder, c, ts, schema), mine)))

        def state(c: str) -> str:
            s = sides.get(c)
            if s is None:
                return "absent"
            # as window_clips: an entry that counts is tags, even with no values
            tagged = isinstance(s["tags"], dict)
            return "withheld" if s["held"] else "none" if not s["text"] else "tags" if tagged else "caption"

        s, here, name = sides.get(cam) or {}, cam in sides, f"{cam}.mp4"
        doc, entry, text = s.get("doc"), s.get("entry"), s.get("text")

        def text_of(d, k: str, most: int) -> str | None:
            return _clean(d[k], most) if isinstance(d, dict) and isinstance(d.get(k), str) and d[k] else None

        g = entry.get("text_guardrail") if isinstance(entry, dict) else None
        rid = doc.get("run_id") if isinstance(doc, dict) else None
        caption = (
            {"state": "absent"}
            if not here
            else {
                "state": "ok",
                "text": _clean(text, CLIP_CAPTION_MAX),
                "model": text_of(doc, "model", 80),
                # what the model got with the video
                "prompt": text_of(doc, "prompt", 2000),
                "verdict": g.get("verdict") if isinstance(g, dict) and g.get("verdict") in L.TEXT_VERDICTS else None,
                **({"run_id": rid} if isinstance(rid, str) and prefixes.RUN_ID.fullmatch(rid) else {}),
            }
            if text
            else {"state": "withheld", "model": text_of(doc, "model", 80), **self.held_say(doc, entry, drive, n)}
            if s["held"]
            else {"state": "unreadable"}
            if doc is not None and (not isinstance(doc, dict) or doc.get("_unreadable"))
            else {"state": "none", "plan": self.caption_cmd(drive)}
        )
        tdoc, tentry, tags = s.get("tags_doc"), s.get("tags_entry"), s.get("tags")
        readable = isinstance(tdoc, dict) and not tdoc.get("_unreadable")
        errs = tdoc.get("errors") if readable and isinstance(tdoc.get("errors"), dict) else {}
        meta = {
            "model": text_of(tdoc, "model", 80) if readable else None,
            "schema_version": text_of(tdoc, "schema_version", 16) if readable else None,
            "prompt_version": text_of(tdoc, "prompt_version", 16) if readable else None,
        }
        tags_out = (
            {"state": "absent"}
            if not here
            else {"state": "held"}
            if s["held"]
            else {"state": "none"}
            if not text
            else {"state": "none", "plan": self.tags_cmd(drive)}
            if tdoc is None
            else {"state": "unreadable"}
            if not readable
            else {
                "state": "ok",
                **meta,
                # Fields that the model left out (filled) are named apart, never as its answer. Derived ones say so
                **tag_view(
                    ts,
                    schema,
                    tags,
                    tentry.get("filled") if isinstance(tentry, dict) else (),
                    tentry.get("derived") if isinstance(tentry, dict) else (),
                ),
                **({"v1": True, "plan": self.tags_cmd(drive)} if meta["schema_version"] == "v1" else {}),
            }
            if isinstance(tags, dict)
            else {"state": "withheld", **meta}
            if isinstance(tentry, dict) and not layout.tags_count(tentry, True)
            # an entry that counts but that the schema does not read: not the text check's doing
            else {"state": "unreadable", **meta}
            if isinstance(tentry, dict)
            else {"state": "error", "error": _clean(errs[name], 300)}
            if isinstance(errs.get(name), str) and errs[name]
            else {"state": "none", "plan": self.tags_cmd(drive)}
        )

        def near(i: int) -> str | None:
            if not 0 <= i < len(clips):
                return None
            d = L.clip_dir(src, drive, clips[i]["clip"], window)
            return f"{d}{cam}.mp4" if cam in clips[i]["cameras"] else d

        rec = self.drive_record(drive)
        setup = QS.clip_index.drive_setup(rec or {}, drive)
        try:  # Find similar: an example clip that `search query --query-clip` takes
            example = here and bool(QS.clip_index.example_drive(f"{folder}{name}"))
        except ValueError:
            example = False
        scene = self.clip_scene(rec, f"{folder}{name}", [c["clip"] for c in clips]) if cam else None
        return {
            "key": key,
            # for Copy S3 URI
            "bucket_uri": f"s3://{self.bucket_or_404('lake')}/",
            **({"example": f"{folder}{name}"} if example else {}),
            "clip": {
                "folder": folder,
                "n": n,
                "drive": drive,
                "source": src,
                "vehicle": setup["vehicle"],
                "rig": (setup["rig"] or [None])[0],
                "window": {"s": window, "start_s": n * window, "end_s": (n + 1) * window},
                "camera": cam,
                "cameras": [
                    {"camera": c, "state": state(c), **({"key": f"{folder}{c}.mp4"} if c in sides else {})}
                    for c in cams
                ],
            },
            "caption": caption,
            "tags": tags_out,
            "files": {
                "video": f"{folder}{name}" if here else None,
                "captions": f"{folder}{cam}.captions.json" if here and doc is not None else None,
                "tags": f"{folder}{cam}.tags.json" if here and tdoc is not None else None,
            },
            "before": near(at - 1),
            "after": near(at + 1),
            "confidential": lib_search.confidential({"id": key}),
            **({"scene": scene} if scene else {}),
        }

    def clip_scene(self, rec: dict | None, key: str, clips: list[int]) -> dict | None:
        """A NuRec scene around the clip of key: the scene window and its data ncore plan for a recorded drive, or
        NuRec's Use in on a passed dataset import's sequence (data import --ncore converts the whole scene)."""
        if not isinstance(rec, dict):
            return None
        drive, src = rec["drive_id"], rec["source"]
        try:
            if rec.get("kind") == "import":
                seq = lib_readiness.import_sequence(self, src, drive)
                gpu = self.bucket("gpu") if seq else None
                rows = [r for r in ncore_handoffs(seq, gpu) if r["stage"] == "nurec"] if seq and gpu else []
                return {"dataset": f"s3://{gpu}/{seq['dataset']}", "next": rows} if rows else None
            if not lib_recording.ncore_convertible(self, drive, rec):
                return None
        except Exception:  # noqa: BLE001  unreadable: no scene (the clip page does not fail)
            return None
        win = lib_recording.scene_window(key, clips)
        plan = (
            self.ncore_rerun({"drive": drive, "start_s": str(win["start_s"]), "duration_s": str(win["duration_s"])})
            if win
            else None
        )
        return {**win, "plan": plan} if plan else None

    def folder_origin(self, prefix: str, objects: list[dict]) -> dict | None:
        """Per clip window, the clips that overlap a folder's one NCore sequence (NCORE_SEQUENCE_NAMES): clip n holds
        n·w to (n+1)·w s from the drive's time base, as the name's seconds. None for other folders. A failed read gives
        error and no windows, never none."""
        names = {o["key"][len(prefix) :] for o in objects}
        seqs = []
        for name in names:
            meta = NCORE_SEQUENCE_META.fullmatch(name)
            if not meta or f"{meta['seq']}.ncore4.zarr.itar" not in names:
                continue
            seqs.append(meta["seq"])
        if len(seqs) != 1:  # none, or several sequences: no one origin
            return None
        seq = seqs[0]
        m = next((m for r in NCORE_SEQUENCE_NAMES if (m := r.fullmatch(seq))), None)
        if not m:
            return None
        drive, start = m["drive"].lower(), int(m["start"])
        end = int(m["end"]) if "end" in m.groupdict() else start + int(m["duration"])
        if not layout.DRIVE_ID_RE.fullmatch(drive) or end <= start:
            return None
        out = {"sequence": seq, "drive": drive, "start_s": start, "end_s": end, "windows": []}
        try:
            rec = self.drive_record(drive)
            if not rec:
                return out
            out["source"] = src = rec["source"]
            base = layout.drive_prefix("clips", src, drive)
            for p in self.list_prefix("lake", base)["prefixes"]:
                w = CLIP_WINDOW_NAME.fullmatch(p[len(base) :])
                if not w or not 1 <= int(w[1]) <= 9999:
                    continue
                window = int(w[1])
                try:
                    _cams, clips = self._clip_index(src, drive, window)
                except NotFound:
                    continue
                hit = [c["clip"] for c in clips if c["clip"] * window < end and (c["clip"] + 1) * window > start]
                out["windows"].append(
                    {
                        "window": window,
                        "prefix": p,
                        "clips": [
                            {"clip": n, "start_s": n * window, "end_s": (n + 1) * window, "prefix": f"{p}clip={n:06d}/"}
                            for n in sorted(hit)[:ORIGIN_CLIPS]
                        ],
                        "more": max(0, len(hit) - ORIGIN_CLIPS),
                    }
                )
        except Exception as e:  # noqa: BLE001  unreadable: the drive and why (the folder's page does not fail)
            out["windows"], out["error"] = [], core_aws.code(e) or type(e).__name__
        out["windows"].sort(key=lambda x: x["window"])
        return out

    def caption_run_captions(self, doc) -> dict | None:
        """A caption run's captions, which Stage 3b writes beside each clip and run.json lists (CAPTION_OUTPUTS), with
        their tags as chips. truncated, shown and total say when it lists more than CAPTION_RUN_MAX. None for none."""
        lake = self.bucket("lake")
        ts, schema = lib_sources._tag_schema([])
        outs = doc.get("outputs") if isinstance(doc, dict) and isinstance(doc.get("outputs"), list) else []
        mine: dict[str, set[str]] = {}
        total = 0
        for e in outs:
            uri = e.get("uri") if isinstance(e, dict) and e.get("name") in CAPTION_OUTPUTS else None
            key = (
                uri[len(f"s3://{lake}/") :] if lake and isinstance(uri, str) and uri.startswith(f"s3://{lake}/") else ""
            )
            p = layout.parse_clip_file(LAYOUT_BUCKET["lake"], key) if key.startswith("clips/") else None
            if not p or p["kind"] != CAPTIONS_SUFFIX[1:]:
                continue
            try:
                self.check_key("lake", key)
            except ValueError:
                continue
            if total < CAPTION_RUN_MAX:
                mine.setdefault(key[: key.rindex("/") + 1], set()).add(key)
            total += 1
        if not mine:
            return None
        cut = {"truncated": True, "shown": CAPTION_RUN_MAX, "total": total} if total > CAPTION_RUN_MAX else {}

        def tags_of(folder: str, row: dict, have: set) -> tuple[dict, str | None, str | None]:
            """(tags, model, schema version) of a row with a caption that counts and a listed tags file."""
            key = f"{folder}{row['name'][: -len('.mp4')]}.tags.json"
            if not row.get("caption") or key not in have:
                return {}, None, None
            tdoc = self.get_json("lake", key, ttl=600)
            if not isinstance(tdoc, dict) or not isinstance(tdoc.get("clips"), dict):
                return {}, None, None
            entry = tdoc["clips"].get(row["name"])
            said = {k: _clean(tdoc[k], 80) for k in ("model", "schema_version") if isinstance(tdoc.get(k), str)}
            if not isinstance(entry, dict):
                return {}, None, None
            if not layout.tags_count(entry, True):
                return {"tags_withheld": True}, said.get("model"), said.get("schema_version")
            try:
                chips = _hit_tags(ts.index_values(schema, ts.read(schema, entry.get("tags") or {})))
            except (ValueError, KeyError, TypeError, AttributeError):
                return {}, None, None
            return (
                {"tags": chips.get("tags", []), **({"more": chips["more"]} if chips.get("more") else {})},
                said.get("model"),
                said.get("schema_version"),
            )

        def one(folder: str) -> dict:
            try:
                listed = self.list_prefix("lake", folder)["objects"]
                objs = [o for o in listed if not o["key"].endswith(CAPTIONS_SUFFIX) or o["key"] in mine[folder]]
                c = self.clip_captions("lake", folder, objs)
            except Exception:  # noqa: BLE001  unreadable: just no rows (the run page does not fail)
                return {"clips": []}
            have, out, tm, tv = {o["key"] for o in listed}, [], set(), set()
            for r in c["clips"]:
                try:
                    more, m, v = tags_of(folder, r, have)
                except Exception:  # noqa: BLE001  an unreadable tags file: the row has no tags
                    more, m, v = {}, None, None
                out.append({**r, **more})
                tm |= {m} - {None}
                tv |= {v} - {None}
            return {**c, "clips": out, "tag_models": tm, "tag_schemas": tv}

        folders = sorted(mine)
        rows, models, tag_models, tag_schemas = [], set(), set(), set()
        for folder, c in zip(folders, self.pool.map(one, folders)):
            rows += [{**r, "folder": folder} for r in c["clips"]]
            if c.get("model"):
                models.add(c["model"])
            tag_models |= c.get("tag_models") or set()
            tag_schemas |= c.get("tag_schemas") or set()
        key = folders[0].rsplit("clip=", 1)[0] + f"clip=*/*{CAPTIONS_SUFFIX}"
        if not rows:
            return {"key": key, "unreadable": True, "clips": [], **cut}
        return {
            "key": key,
            "model": ", ".join(sorted(models)) or None,
            "clips": rows,
            **({"tag_model": ", ".join(sorted(tag_models))} if tag_models else {}),
            **({"tag_schema": ", ".join(sorted(tag_schemas))} if tag_schemas else {}),
            **cut,
        }

    def label_set(self, name: str, bucket: str) -> dict:
        """A reviewed label set against the copy that training reads, by names and sizes. The page never copies: it
        gives the aws s3 cp line. pai-fiftyone labels-export uploads labels.json last: without it the set is
        half-written."""
        src_p, dst_p = f"runs/desktop/labels/{name}/", f"datasets/labels/{name}/"
        out: dict = {"set": name, "dataset": dst_p, "next": []}
        try:
            src = {
                o["key"][len(src_p) :]: o.get("size")
                for o in self.list_prefix("gpu", src_p, delimiter=False)["objects"]
            }
            have = {
                o["key"][len(dst_p) :]: o.get("size")
                for o in self.list_prefix("gpu", dst_p, delimiter=False)["objects"]
            }
        except Exception as e:  # noqa: BLE001  unreadable: just say so (the page does not fail)
            return {**out, "state": "unknown", "why": core_aws.code(e) or type(e).__name__}
        if "labels.json" not in src:
            return {**out, "state": "incomplete"}
        copied = sum(have.get(f) == size for f, size in src.items())
        state = "copied" if copied == len(src) else "partly" if have else "not_copied"
        out.update(state=state, files=len(src), copied=copied)
        if state == "copied":
            out["next"] = [
                x
                for x in [
                    launch_row(
                        "Train on these labels", "autolabel-train", {"LABELS_S3": f"s3://{bucket}/{dst_p}"}, bucket
                    )
                ]
                if x
            ]
        else:
            out["command"] = as_profile(
                f"aws s3 cp --recursive s3://{bucket}/{src_p} s3://{bucket}/{dst_p} --region {self.aws.region}",
                aws_profile(),
            )
        return out

    def drive_io(self, s: dict, out: dict, runs: list[dict]) -> dict:
        """The drive block of Ingest, QC and Curation: the drive of the recording check, of QC's newest run or job, or
        Curation's newest ready drive with clips."""
        sid = s["id"]
        table = out.get("drive_rows") if sid == "ingest" else self.drive_rows()
        rows = [
            x
            for x in (table or {}).get("drives") or []
            if isinstance(x, dict) and isinstance(x.get("name"), str) and prefixes.DRIVE.fullmatch(x["name"])
        ]
        if not rows:
            return {"kind": "drive"}
        name, clips, total, ready = None, 0, 0, []
        if sid == "ingest":
            name = out.get("drive")
        elif sid == "curation":
            ready = [
                x
                for x in rows
                if any(b.get("id") == "index" and b.get("state") == "done" for b in x.get("steps") or [])
            ]
            counts = list(self.pool.map(self._clip_count, ready))
            at = next((i for i, k in enumerate(counts) if k), None)
            if at is not None:
                name, clips, total = ready[at]["name"], counts[at], sum(counts)
        else:
            e = out.get("latest") or {}
            ds = next(
                (r.get("drives") or [] for r in runs if e.get("kind") == "run" and r["run_id"] == e.get("id")), []
            )
            job = next((j for j in out.get("jobs") or [] if e.get("kind") == "job" and j.get("id") == e.get("id")), {})
            m = re.search(r"drive_id=([^/]+)/", str(job.get("input") or ""))
            name = ds[0] if ds else m.group(1) if m and layout.DRIVE_ID_RE.fullmatch(m.group(1)) else None
        lanes_of = lambda x: [ln for ln in (x.get("flow") or {}).get("lanes") or [] if ln.get("camera")]  # noqa: E731
        x = next((r for r in rows if r["name"] == name), None)
        if sid == "qc" and x is None:
            # No QC run or job yet: the fresh block, never another drive. A newest one of an unknown drive: Not recorded
            return {"kind": "drive", **({"none": "Not recorded"} if out.get("latest") else {})}
        x = x or rows[0]
        steps = {b["id"]: b for b in x.get("steps") or [] if isinstance(b, dict) and isinstance(b.get("id"), str)}
        lanes = lanes_of(x)
        cams = [ln["camera"] for ln in lanes] or [c for c in x.get("cameras") or [] if isinstance(c, str)]
        if not cams and sid == "curation" and clips and x["name"] == name:
            # The cameras of the clip index, from _clip_count's cached read. A failed read names none
            try:
                idx = self.get_json("lake", layout.clips_index_key(x["source"], x["name"]), ttl=600)
            except (NotFound, BadKey, ValueError):
                idx = None
            got = idx.get("cameras") if isinstance(idx, dict) and not idx.get("_unreadable") else None
            cams = [c for c in got or [] if isinstance(c, str) and CLIP_CAMERA.fullmatch(c)]
        cams_v = mask.one_line(", ".join(map(_cam_word, cams)), 300) if cams else None
        inp: list[dict] = []
        outp: list[dict] = []
        if sid == "ingest":
            how = "imported" if x.get("origin") == "import" else "uploaded"
            inp = [
                {"k": "Source", "v": f"{x.get('source') or 'unknown'} · {how}"},
                {"k": "Kind", "v": "ROS or MCAP recording" if x.get("kind") == "recording" else "Camera video"},
                *([{"k": "Cameras", "v": cams_v}] if cams_v else []),
                *([{"k": "Size", "bytes": x["bytes"]}] if isinstance(x.get("bytes"), int) else []),
                *([{"k": "Vehicle", "v": x["vehicle"]}] if x.get("vehicle") else []),
                *([{"k": "Rig", "v": x["rig"]}] if x.get("rig") else []),
            ]
            # A step not started is no output: the drive's state names where it stopped
            outp = [
                io_box("Upload" if b.get("id") == "raw" else b["word"], b)
                for b in (x.get("flow") or {}).get("head") or []
                if b.get("word") and b.get("state") != "open"
            ]
        elif sid == "qc":
            inp = [{"k": "Cameras", "v": cams_v}] if cams_v else []
            for i, b in enumerate(lanes[0]["steps"] if lanes else []):
                st = [ln["steps"][i].get("state") for ln in lanes if len(ln["steps"]) > i]
                said = " · ".join(f"{st.count(k)} {IO_BOX[k][1].lower()}" for k in IO_BOX if st.count(k))
                kind = next(
                    (IO_BOX[k][0] for k in ("failed", "negative", "running", "waiting", "open") if k in st), "ok"
                )
                outp.append({"k": b.get("word") or b["id"], "v": said, "lamp": kind})
            outp += [io_box(b["word"], b) for b in (x.get("flow") or {}).get("branch") or [] if b.get("word")]
        else:
            inp = [{"k": "Cameras", "v": cams_v}] if cams_v else []
            if "index" in steps:
                outp.append(io_box(steps["index"].get("word") or "Clip index", steps["index"]))
            if clips and x["name"] == name:
                at = layout.clips_prefix(x["source"], x["name"])
                outp.append(
                    {
                        "k": "Clips",
                        "v": f"{clips} clip{'' if clips == 1 else 's'}",
                        "browse": {"b": "lake", "key": at},
                        **({"sub": f"{total} across {len(ready)} ready drives"} if total != clips else {}),
                    }
                )
            outp += self._drive_captions(x, runs, layout.clips_prefix(x["source"], x["name"]) if clips else None)
        # QC lists only the drives with cameras
        others = sum(bool(lanes_of(r)) for r in rows if r is not x) if sid == "qc" else len(rows) - 1
        return {
            "kind": "drive",
            "state": "ok",
            "subject": {
                "drive": x["name"],
                # Curation's subject is the clip index, whose state is its Output row: no drive lamp
                "state": None if sid == "curation" else x.get("state"),
                "time": x.get("ingested"),
                "source": x.get("source"),
            },
            "others": others,
            "input": inp,
            "output": outp,
            # The block's clip window: Curation's counted drive, Ingest's once its clip index is done (an import's clips
            # come straight from its job)
            **(
                {"clips_prefix": layout.clips_prefix(x["source"], x["name"])}
                if (sid == "curation" and clips and x["name"] == name)
                or (sid == "ingest" and (steps.get("index") or {}).get("state") == "done")
                else {}
            ),
        }

    def _drive_captions(self, x: dict, runs: list[dict], window: str | None) -> list[dict]:
        """Curation's Captions and Tags rows from the drive's newest caption run: one whose register record, run.json
        inputs or caption records name the drive. A withheld caption is never a plain Succeeded. Not recorded when the
        run cannot be told or the listing was cut, never a claim of none."""
        drive = x["name"]
        # A run ID only reserved, or cancelled before it started, never ran (as step_io)
        caps = [
            r
            for r in runs
            if r["dir"] == "caption"
            and r["bucket"] == "lake"
            and r["status"] != "ALLOCATED"
            and not (r["status"] == "CANCELLED" and not r.get("started"))
        ]
        wrote: set[str] = set()
        if window and caps:
            try:
                idx = self.get_json("lake", layout.clips_index_key(x["source"], drive), ttl=600)
            except (NotFound, BadKey):
                idx = None
            idx = idx if isinstance(idx, dict) and not idx.get("_unreadable") else {}
            cams = [c for c in idx.get("cameras") or [] if isinstance(c, str) and CLIP_CAMERA.fullmatch(c)]
            # the cards' first camera (window_clips)
            cam = next((c for c in cams if "front" in c), cams[0] if cams else None)
            nums = [c["clip"] for c in idx.get("clips") or [] if isinstance(c, dict) and type(c.get("clip")) is int]
            keys = [f"{window}clip={n:06d}/{cam}{CAPTIONS_SUFFIX}" for n in nums[:CLIPS_PAGE]] if cam else []

            def run_of(key: str):
                try:
                    doc = self.get_json("lake", key, ttl=600)
                except (NotFound, BadKey):
                    return None
                rid = doc.get("run_id") if isinstance(doc, dict) else None
                return rid if isinstance(rid, str) and prefixes.RUN_ID.fullmatch(rid) else None

            wrote = {rid for rid in self.pool.map(run_of, keys) if rid}
        mine, unknown = [], self.runs_truncated("caption", "lake")
        tag = f"drive_id={drive}/"
        # run.json of the runs that no record names, in parallel: a drive can have many caption runs
        ask = [r for r in caps if r["run_id"] not in wrote and drive not in (r.get("drives") or [])]
        read = self.pool.map(lambda r: self.get_json("lake", r["prefix"] + "run.json"), ask)
        docs = dict(zip((id(r) for r in ask), read))
        for r in caps:
            if id(r) not in docs:
                mine.append(r)
                continue
            doc = docs[id(r)]
            ins = doc.get("inputs") if isinstance(doc, dict) and isinstance(doc.get("inputs"), list) else []
            uris = [str(e.get("uri") or "") for e in ins if isinstance(e, dict)]
            if any(tag in u for u in uris):
                mine.append(r)
            elif not uris and not r.get("drives") and not mine:
                # A newer run of an unknown drive: the newest is not known
                return [{"k": "Captions"}]  # the page says Not recorded
        if not mine:
            if unknown:
                return [{"k": "Captions"}]
            return [
                {
                    "k": "Captions",
                    "v": "No caption run of this drive yet" if caps else "No caption run yet",
                    "lamp": "idle",
                }
            ]
        r = mine[0]
        res = r.get("result") or {}
        ref = io_ref(r["bucket"], r["dir"], r["run_id"])
        # a failed run is never a bare ID
        said = (
            {"v": res["word"], "lamp": res["kind"]}
            if res.get("word") and res.get("kind")
            else {"v": str(r["status"]).replace("_", " ").capitalize(), "lamp": state(r["status"])}
            if isinstance(r.get("status"), str) and r["status"]
            else {}
        )
        captions = {
            "k": "Captions",
            **said,
            **({"run": ref} if ref else {}),
            **({"sub": f"{len(mine)} caption runs of this drive"} if len(mine) > 1 else {}),
        }
        return [captions, *self._drive_tags(r, ref)]

    def _drive_tags(self, r: dict, ref) -> list[dict]:
        """Curation's Tags row of caption run r, counted as its run page counts. Empty without tags or run.json."""
        try:
            doc = self.get_json("lake", r["prefix"] + "run.json")
        except (NotFound, BadKey):
            return []
        if not isinstance(doc, dict) or doc.get("_unreadable"):
            return []
        _, _, tags, _, held, _ = _caption_counts(doc)
        p = doc.get("params") if isinstance(doc.get("params"), dict) else {}
        filled = _count(p.get("tags_filled")) or 0
        if not tags and not held:
            return []
        say = [
            f"{tags} clip{'' if tags == 1 else 's'}" if tags else "",
            f"{held} withheld" if held else "",
            f"{filled} with left-out fields" if filled else "",
        ]
        line = " · ".join(x for x in say if x) + (" so far" if r.get("status") == "RUNNING" else "")
        return [{"k": "Tags", "v": line, **({"run": ref} if ref else {})}]

    # --- Datasets (☰ Datasets, #/data) -----------------------------------------------------------------------------
    # The read is lib.sources, the CLI's own (`data sources --json`): each source's licence, profile, counts, checks,
    # copies, captions and tags. It reads every drive record and lists each source's clips: kept 60 s
    def data_sources(self) -> dict:
        """The Datasets page, with the plan lines of its read and of a re-tag (billed per model call)."""
        d = self.cache.get(("data-sources",), 60, lambda: lib_sources.sources(self))
        imp = self.importable(d.get("sources") or [])
        names = {s.get("source") for s in d.get("sources") or () if isinstance(s, dict)} | {x["source"] for x in imp}
        return {
            **d,
            "commands": [hints.cmd(["data", "sources"])],
            "retag": hints.cmd(["search", "tags"], drive="<drive>"),
            "importable": imp,
            "confidential_sources": sorted(n for n in names if isinstance(n, str) and _confidential_source(n)),
        }

    def drive_ncore(self, source: str, drive: str) -> dict:
        """A drive's NCore checks of its newest import run with checks.json, which `data import --ncore` writes last: a
        newer run without it is converting or stopped (pending). Use in needs every file of the copy plan. NVIDIA's
        form gets NuRec's only. confidential (the check videos are its frames) fails closed."""
        if not (layout.SOURCE_RE.fullmatch(source or "") and layout.DRIVE_ID_RE.fullmatch(drive or "")):
            raise BadKey("source and drive: a source name and a drive ID")
        folder = layout.drive_prefix("ncore", source, drive)
        try:
            secret = any(lib_search.SRC.confidential_source(k) for k in (f"clips/source={source}/", folder))
        except Exception:  # noqa: BLE001  fail closed: an unknown answer keeps the tag
            secret = True
        out = {"source": source, "drive": drive, "confidential": secret}
        try:
            self.check_key("gpu", folder)
            ids = sorted(
                r
                for p in self.list_prefix("gpu", folder)["prefixes"]
                if layout.RUN_ID_RE.fullmatch(r := p[len(folder) + len("run_id=") : -1])
            )
            if not ids:
                return {**out, "state": "none", "runs": 0}
            pending, found = [], None
            for rid in ids[::-1][:NCORE_RUNS_READ]:
                base = layout.drive_prefix("ncore", source, drive, rid)
                names = {
                    o["key"][len(base) :] for o in self.list_prefix("gpu", base + "checks/", delimiter=False)["objects"]
                }
                if "checks/checks.json" in names:
                    found = (rid, base, names)
                    break
                pending.append(rid)
            # none has checks yet: the page says No checks.json
            run_id, base, names = found or (ids[-1], layout.drive_prefix("ncore", source, drive, ids[-1]), set())
            # written once, last: an unreadable one is said, not retried
            checks = self._read_or_unreadable("gpu", base + "checks/checks.json") if found else None
        except Exception as e:  # noqa: BLE001  unreadable: the page says so (BadKey and NotFound are the server's)
            if isinstance(e, (BadKey, NotFound)):
                raise
            return {**out, "state": "unknown", "error": core_aws.code(e) or type(e).__name__, "folder": folder}
        # A dataset route's own converter (nuScenes, Argoverse 2) keeps its sensors and files only in
        # sequence/<sequence>.json. NVIDIA's form (PhysicalAI-AV) lists its sensors in the checks
        meta, unread, seq_id = None, None, checks.get("sequence_id") if isinstance(checks, dict) else None
        listed = checks.get("sensors") if isinstance(checks, dict) and isinstance(checks.get("sensors"), dict) else {}
        if (
            isinstance(seq_id, str)
            and NCORE_SEQUENCE.fullmatch(seq_id)
            and checks.get("verdict") == "PASS"
            and not checks.get("sequence_meta")
            and not isinstance(listed.get("cameras"), list)
        ):
            # why there is no step: the page says it where Next goes, without the file name
            try:
                meta = self.read_result("gpu", f"{base}sequence/{seq_id}.json")
                why = (
                    "the sequence has no meta file"
                    if meta is None
                    else "the sequence's meta file is not JSON or is too large"
                    if isinstance(meta, dict) and meta.get("_unreadable")
                    else "the sequence's meta file lists no component stores"
                )
            except Exception as e:  # noqa: BLE001  the read's own error code
                meta, why = None, f"the sequence's meta file is not readable ({core_aws.code(e) or type(e).__name__})"
            if isinstance(meta, dict) and isinstance(meta.get("component_stores"), list):
                checks = {**checks, "sequence_meta": meta}
            else:
                meta, unread = None, why
        ctx = {"doc": {}, "names": names, "prefix": base, "buckets": self.bucket_names(), "run_id": run_id}
        ctx.update(lake_region=self.aws.region_of("lake"), region=self.aws.region, live=False, exported=True)
        raw = read_ncore({"checks/checks.json": checks}, ctx | {"imported": True})
        plan, nxt, next_note, waiting = raw.pop("sync", None), [], None, False
        if not plan and meta and raw["status"]["kind"] == "ok":
            try:
                cams, lids = (NC.sensor_ids(meta, k) for k in ("cameras", "lidars"))
                stores = [str(s["path"]) for s in meta["component_stores"]]
                plan = {
                    "files": [f"{seq_id}.json", *stores],
                    "cameras": cams,
                    "lidars": lids,
                    "dataset": base + "sequence/",
                }
            except (AttributeError, KeyError, TypeError):
                plan = None
        if plan:
            try:
                have = {
                    o["key"][len(plan["dataset"]) :]
                    for o in self.list_prefix("gpu", plan["dataset"], delimiter=False)["objects"]
                }
            except Exception:  # noqa: BLE001  the sequence cannot be listed: no Use in
                have = set()
            if set(plan["files"]) <= have:
                nxt = ncore_handoffs(plan, self.bucket("gpu"))
            else:
                waiting = True
                next_note = (
                    f"{len(set(plan['files']) & have)} of {len(plan['files'])} sequence files are in the artifacts "
                    "bucket: NuRec and auto-labelling wait for all of them"
                )
        elif checks and raw["status"]["kind"] == "ok" and isinstance(listed.get("cameras"), list):  # NVIDIA's form
            try:
                seq = lib_readiness.import_sequence(self, source, drive)
            except Exception:  # noqa: BLE001  unreadable: no Use in
                seq = None
            if seq and seq["run"] == run_id:
                nxt = [r for r in ncore_handoffs(seq, self.bucket("gpu")) if r["stage"] == "nurec"]
        if checks and raw["status"]["kind"] == "ok" and not nxt and not waiting:
            next_note = (
                f"NuRec and auto-labelling get no step here: {unread}"
                if unread
                else "NuRec and auto-labelling get no step here: the checks and the sequence of this run name no "
                f"camera or lidar that {hints.cmd('launch')} takes"
            )
        res = finish_results(raw, "gpu", base, names, ["checks/checks.json"] if checks else [])
        res.pop("next", None)
        return {
            **out,
            "state": "read",
            "run_id": run_id,
            "runs": len(ids),
            # newer runs without checks yet: the page's run is then not the newest
            "pending": len(pending) if found else 0,
            "pending_run": pending[0] if found and pending else None,
            "checks": base + "checks/",
            "results": res,
            "next": nxt,
            "next_note": next_note,
            # a passed check's sequence meta could not be read: the head says so
            "meta_unread": bool(unread) and not nxt,
        }

    # --- ODD coverage (☰ Datasets › ODD coverage, #/coverage) -----------------------------------------------------
    # lib.coverage (`data coverage --json`). The page filters the sources itself: each value has its hours per source.
    # An ODD is judged on the clips of its own match
    def data_coverage(self, odd: str | None = None) -> dict:
        """ODD coverage, judged on the ODD that odd names (None: pai.toml [ui] odd_file, '': none). Without the Search
        stack: absent and the error, not a failed request, as pages read it on every visit."""
        try:
            return self._data_coverage(odd)
        except NotDeployed as e:
            return {"absent": True, "error": str(e)}

    def _data_coverage(self, odd: str | None) -> dict:
        odd_error = doc = None
        setting = odd_setting()
        try:
            path = odd_path(setting if odd is None else odd)
            doc = self._coverage(path) if path else None
        except BadKey as e:  # the ODD's own refusal: no setup filter is passed, so no other BadKey comes first
            path, odd_error = None, str(e)
        doc = doc or self._coverage(None)
        secret = [
            s["source"]
            for s in doc.get("sources") or ()
            if lib_search.SRC.confidential_source(f"clips/source={s['source']}/")
        ]
        ts, schema = lib_sources._tag_schema([])
        can = set(ts.filterable(schema))
        return {
            **doc,
            "fields": [{**f, "filterable": f.get("field") in can} for f in doc.get("fields") or ()],
            "odd_path": path,
            "odd_label": odd_label(path),
            "odd_error": mask.one_line(odd_error, 400) if odd_error else None,
            "odd_files": odd_files(),
            "odd_setting": setting,
            "odd_setting_label": odd_label(setting),
            "caption_windows": _caption_windows(),
            "confidential": bool(secret),
            "confidential_sources": secret,
            "commands": [hints.cmd(["data", "coverage"], odd=path)],
        }

    def _coverage(self, path: str | None) -> dict:
        """lib.coverage.coverage, kept COVERAGE_S per ODD path and content."""
        digest = None
        if path:
            with contextlib.suppress(OSError), open(path, "rb") as f:
                digest = hashlib.sha256(f.read(lib_coverage.ODD_BYTES_MAX + 1)).hexdigest()
        return self.cache.get(
            ("data-coverage", path, digest), COVERAGE_S, lambda: lib_coverage.coverage(self, odd=path)
        )

    def importable(self, sources: list) -> list:
        """The public datasets with an import adapter. physicalai-av waits while the launcher refuses it
        (bin/data_import.py confidential_checks_cover_imports)."""
        A = repo.load("containers/dataset_import/dataset_adapters.py")
        imp = repo.load("bin/data_import.py")
        have = {s.get("source"): s for s in sources if isinstance(s, dict)}
        out = []
        for src in A.ADAPTERS:
            try:
                a = A.get(src)
            except A.NoAdapter:
                continue
            s = have.get(src) or {}
            prof = a.profile if isinstance(a.profile, dict) else {}
            lidar = prof.get("lidar") if isinstance(prof.get("lidar"), dict) else {}
            labels = prof.get("labels") if isinstance(prof.get("labels"), dict) else {}
            records = f"containers/dataset_import/{src}.records.example.yaml"
            row = {
                "source": src,
                "origin": lib_sources._origin_kind(a.origin, a.upstream) or a.origin,
                "staged": a.origin == "staged",
                "cameras": len(a.cameras),
                "lidars": lidar["count"] if isinstance(lidar.get("count"), int) else None,
                "labels_3d": labels["cuboids_3d"] if isinstance(labels.get("cuboids_3d"), bool) else None,
                "ncore": bool(a.ncore),
                "maps": A.writes_maps(a),
                "recorded": bool(s.get("record")),
                "drives": (s.get("counts") or {}).get("drives", 0),
                "waits": src == imp.CONFIDENTIAL_SOURCE and not imp.confidential_checks_cover_imports(),
                "records": records,
                **({"licence": lic} if (lic := _example_licence(records)) else {}),
            }
            out.append({**row, "steps": self.import_flow(row, a, s)})
        return out

    def import_flow(self, row: dict, a, s: dict) -> list[dict]:
        """A source's first-import steps, with plan lines that bin/data_import.py takes as they are (docs/datasets.md).
        On the raw/ route the first import has no --ncore: --ncore takes the blurred video that this import makes."""
        src = row["source"]
        text = ""
        with contextlib.suppress(OSError):
            text = (repo.ROOT / row["records"]).read_text(encoding="utf-8")
        pii = s.get("pii") or (m[1] if (m := re.search(r"^\s*pii:\s*([a-z]+)", text, re.M)) else None)
        m = re.search(r"^\s*allowed_regions:\s*\[([^\]]*)\]", text, re.M)
        allowed = [r.strip() for r in (m[1] if m else "").split(",") if r.strip()]
        mine = list(dict.fromkeys(r for r in (self.aws.src_region, self.aws.region) if r))
        raw = pii == "unredacted"
        first = hints.cmd(["data", "import", src], limit=1, ncore=True if row["ncore"] and not raw else None)
        # The data lake and Ingest stacks and the HF token are in the data lake's region
        ingest = hints.cmd(
            ["infra", "deploy", "PhysicalAiAutoDataLake", "PhysicalAiAutoIngest"], region=self.aws.src_region
        )
        steps = [
            {
                "say": "Turn on the import job: set these lines in pai.toml, then deploy the data lake and Ingest "
                "stacks (once): the restricted bucket lets the import role read only with the setting.",
                "toml": "[stages.dataset-import]\nenabled = true",
                "cmds": [ingest],
            }
        ]
        if raw:
            steps.append(
                {
                    "say": f"{src} is not blurred: its scenes go through raw/, QC and EgoBlur, as your own uploads do. "
                    "Turn on anonymisation, check the EgoBlur models and upload them, then deploy the data lake and "
                    "Ingest stacks again (once). Without it the clips stay unblurred.",
                    "toml": "[stages.anonymise]\nenabled = true",
                    "cmds": [
                        hints.cmd(["data", "anonymise-stage"], dir="/abs/path/<egoblur-models>"),
                        hints.cmd(["data", "anonymise-upload"], dir="/abs/path/<egoblur-models>"),
                        ingest,
                    ],
                }
            )
        if a.upstream.startswith("hf://"):
            steps.append(
                {
                    "say": "The Hugging Face datasets are gated: accept their licences on huggingface.co with the "
                    "account of the token, then store the token for PhysicalAiAutoBase in the data lake's Region, "
                    "in your own terminal (once).",
                    "cmds": [hints.cmd(["secrets", "set", "hf"], region=self.aws.src_region)],
                }
            )
        fits = bool(allowed) and all(r in allowed for r in mine)
        steps.append(
            {
                "say": "Read the licence and accept it for your use, then record the source and its licence (from the checkout)."
                + (
                    ""
                    if fits
                    else f" The file allows {', '.join(allowed) or 'no Region'}: copy it, set allowed_regions to "
                    f"{', '.join(mine) or 'your Regions'}, and record your copy."
                ),
                "cmds": [hints.cmd(["data", "catalog", "import"], row["records"])],
                "done": row["recorded"],
            }
        )
        if row["staged"]:
            steps.append(
                {
                    "say": f"Download {src} into an empty folder of its own, in the provider's layout "
                    f"({DATASETS_GUIDE} says how), then stage it.",
                    "cmds": [hints.cmd(["data", "stage"], src, "/abs/path/<dir>")],
                }
            )
        steps.append(
            {
                "say": "Import a first scene. --scenes or --manifest pick other scenes, --limit more of them."
                + (" --ncore also writes its NCore sequence for NuRec." if row["ncore"] and not raw else ""),
                "cmds": [first],
            }
        )
        if row["ncore"] and raw:
            steps.append(
                {
                    "say": "For NuRec: when the scene's anonymise jobs have ended, import it again with --ncore (it "
                    "takes the blurred video).",
                    "cmds": [
                        hints.cmd(["runs", "jobs"], queue="anonymise"),
                        hints.cmd(["data", "import", src], limit=1, ncore=True),
                    ],
                }
            )
        steps.append(
            {
                "say": "Follow the import run that the start prints; its drives then show on this page.",
                "cmds": [hints.cmd(["runs", "watch"], "dataset-import/<run-id>")],
            }
        )
        return steps

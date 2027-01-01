"""The scenario builder: compile and check a spec, bind its actors to a NuRec scene's tracks, show a preview run.
Data in, data out: no Click, no printing (docs/scenario-builder.md).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from pipeline_cli.core import hints, prefixes, repo
from pipeline_cli.core.errors import BadKey

OUT = Path("build") / "scenarios"  # the default compile folder (git-ignored)
STAGE = "scenario"
LAUNCHER = [sys.executable, "-I", "bin/scenario.py", "preview"]
# Files that show and pai ui read by name, with show's check. input/map.xodr only when scenario.json lists one
SPEC = "input/scenario.yaml"
RECORD = "input/scenario.json"
VERDICT = "preview/verdict.json"
MEDIA = {
    "front": "preview/front.mp4",
    "depth": "preview/front_depth.mp4",
    "seg": "preview/front_seg.mp4",
    "bev": "preview/bev.mp4",
    "poster": "preview/poster.png",
}
RUN_FILES = (
    (SPEC, "text"),
    ("input/scenario.xosc", "xml"),
    ("input/map.xodr", "xml"),
    (RECORD, "json"),
    ("resolved.xosc", "xml"),
    ("esmini.csv", "text"),
    ("esmini.log", "text"),
    ("preview/tracks.json", "json"),
    *((rel, "png" if k == "poster" else "mp4") for k, rel in MEDIA.items()),
    (VERDICT, "json"),
    ("run.json", "json"),
)
READ_MAX = 64 << 20  # bytes of a JSON or XML file that show parses (openscenario.py MAX_CSV_BYTES)
PNG = b"\x89PNG\r\n\x1a\n"
# The verdict's measured values: show prints them only for operator data (R-CONF)
MEASURED = ("min_gap_m", "min_ttc_s", "t_min_ttc_s", "reason", "event_starts", "shown")


def spec():
    """scripts/scenario/spec.py, loaded at first use."""
    return repo.load("scripts/scenario/spec.py")


def refusals() -> tuple[type[Exception], ...]:
    """The errors that a command prints as FAIL lines and exit 2."""
    return (spec().Refused, spec().MC.Unreadable)


def templates() -> dict:
    return spec().catalogue()


def _summary(files: dict, sp: dict, warns: list) -> dict:
    return {
        "name": sp["scenario"]["name"],
        "route": sp["scenario"]["route"],
        "length_s": sp["scenario"]["length_s"],
        "actors": [a["name"] for a in sp["actors"]],
        "events": [e["name"] for e in sp["events"]],
        "map": next(k for k in spec().MAP_KINDS if k in sp["map"]),
        "sha256": {name: spec()._sha(data) for name, data in files.items()},
        "warnings": warns,
    }


def compile_to(path: Path, out: Path | None) -> dict:
    """Compile the spec and write its folder. A map.xodr there that no compile wrote refuses it, and nothing is
    written."""
    S = spec()
    files, sp, warns = S.compile_spec(S.read_spec(Path(path)))
    out = Path(out) if out else repo.ROOT / OUT / sp["scenario"]["name"]
    if out.exists() and not out.is_dir():
        raise BadKey(f"--out {out}: not a folder")
    S.write_folder(files, out)
    return {**_summary(files, sp, warns), "out": str(out)}


def check(path: Path) -> dict:
    """Check a spec file, or a compiled folder against the compile of its scenario.yaml."""
    S, path = spec(), Path(path)
    files, sp, warns = S.check_dir(path) if path.is_dir() else S.compile_spec(S.read_spec(path))
    return {**_summary(files, sp, warns), "folder": path.is_dir()}


def bind(path: Path, tracks: Path, nurec_run: str | None = None, bucket: str | None = None) -> dict:
    """A scene track for each actor of the spec, and the AlpaSim plan hint. A --nurec-run that is not map.scene is
    refused."""
    S = spec()
    if nurec_run is not None:
        try:  # any ref that launch alpasim takes
            nurec_run = repo.layout().parse_run_ref(nurec_run, "nurec")[1]
        except ValueError as e:
            raise BadKey(f"--nurec-run {e}") from None
    if bucket is not None and not re.fullmatch(S.O.BUCKET_RE, bucket):
        raise BadKey(f"--bucket {bucket[:80]!r} is not a bucket name")
    path = Path(path)
    files, sp, warns = S.check_dir(path) if path.is_dir() else S.compile_spec(S.read_spec(path))
    scene = sp["map"].get("scene")
    if nurec_run and scene and nurec_run != scene:
        raise BadKey(f"--nurec-run {nurec_run} is not the spec's map.scene {scene}: give the scene of the spec")
    seq, rows, has_map = S.read_tracks(Path(tracks))
    doc = S.propose(sp, seq, rows)
    name = sp["scenario"]["name"]
    # scenario.json holds bind:, so only a spec that holds this binding has its S3 key. Another gets it after the edit
    held = {e: str(t) for e, t in sp["bind"].items()} == dict(p.split(":", 1) for p in doc["binding"].split(",") if p)
    key = S.folder_key(files, name) if held else S.folder_key(files, name).rsplit("/", 2)[0] + "/<sha12>/"
    uri = f"s3://{bucket or '<artifacts-bucket>'}/{key}scenario.xosc"
    # The launch reads the scene's map.xodr. A spec with an S3 map, or a scene without one, names it
    scene_map = sp["map"].get("xodr")
    if scene_map is None and has_map is False:
        scene_map = "s3://<artifacts-bucket>/datasets/maps/<drive>/map.xodr"
    doc.update(name=name, openscenario=uri, has_map=has_map, scene_map=scene_map, warnings=warns, hint=None, held=held)
    if not doc["unbound"] and held:
        doc["hint"] = hints.cmd(
            "launch alpasim",
            nurec_run=nurec_run or scene or "<nurec-run-id>",
            openscenario=uri,
            openscenario_tracks=doc["binding"],
            scene_map=scene_map,
        )
    return doc


# --- the preview run ------------------------------------------------------------------------------------------------
def run_id(ref: str) -> str:
    """The run ID of a `scenario show` ref. BadKey for another stage."""
    layout = repo.layout()
    rid = layout.run_id_of(ref)
    if prefixes.RUN_ID.fullmatch(rid or ""):
        return rid
    d, rid = prefixes.parse_ref(ref)
    if d != STAGE:
        raise BadKey(f"{ref[:80]}: a run of {d}, not of {STAGE}")
    return rid


def _head(reader, key: str, n: int) -> bytes:
    return reader.open_object("gpu", key, f"bytes=0-{n - 1}")["Body"].read(n)


def _xml(reader, key: str) -> None:
    bucket = reader.bucket_or_404("gpu")
    body = reader.aws.client("s3", "gpu").get_object(Bucket=bucket, Key=key, Range=f"bytes=0-{READ_MAX}")["Body"]
    data = body.read(READ_MAX + 1)
    if len(data) > READ_MAX:
        raise ValueError(f"more than {READ_MAX} bytes")
    spec().MC.parse_xml(data.decode("utf-8"), key.rsplit("/", 1)[-1])


def check_file(reader, key: str, how: str) -> str | None:
    """None when the file parses as `how`, else why not."""
    try:
        if how == "json":
            doc = reader.read_json("gpu", key, READ_MAX)
            if doc is None:
                return "missing"
            return None if isinstance(doc, dict) and not doc.get("_unreadable") else "not a JSON object"
        head = reader.head("gpu", key)
        if head is None:
            return "missing"
        if not head.get("size"):
            return "empty"
        if how == "xml":
            _xml(reader, key)
        elif how == "mp4" and _head(reader, key, 16)[4:8] != b"ftyp":
            return "not an MP4 file"
        elif how == "png" and _head(reader, key, len(PNG)) != PNG:
            return "not a PNG file"
    except Exception as e:  # noqa: BLE001  a file that does not parse (or cannot be read) fails the show
        return f"does not parse ({type(e).__name__})"
    return None


def compiled_xosc(doc: dict) -> str | None:
    """The scenario.xosc that a preview ran (its `scenario` input), else None."""
    folder = _input(doc, "scenario")
    return f"{folder}scenario.xosc" if isinstance(folder, str) and folder.endswith("/") else None


def _input(doc: dict, name: str) -> str | None:
    return next((e.get("uri") for e in doc.get("inputs") or [] if isinstance(e, dict) and e.get("name") == name), None)


def next_steps(
    rid: str, doc: dict, scenario: dict, bucket: str, keep: bool = False, clean: bool = True
) -> list[tuple[str, str]]:
    """(route, plan line) of the runs that take this preview. Route b needs a clean, kept preview (its spec check
    proved the Cosmos 3 window)."""
    # sim2real: the preview is a render, and the Transfer default (real2real_snow) is for a recorded clip
    out = [("Transfer", hints.cmd("launch transfer", scenario_run=rid, preset="sim2real"))] if clean else []
    kind = (scenario.get("map") or {}).get("kind")
    if kind == "scene":
        parent = next((p.get("run_id") for p in doc.get("parents") or [] if p.get("stage") == "nurec"), None)
        folder = _input(doc, "scenario") or f"s3://{bucket}/datasets/scenarios/<name>/<sha12>/"
        bind = scenario.get("bind") or {}
        actors = [a.get("name") for a in scenario.get("actors") or []]
        tracks = ",".join(f"{a}:{bind[a]}" for a in actors) if actors and set(actors) <= set(bind) else None
        out.append(
            (
                "Route a",
                hints.cmd(
                    "launch alpasim",
                    nurec_run=parent or "<nurec-run-id>",
                    openscenario=folder + "scenario.xosc",
                    openscenario_tracks=tracks or "<entity>:<track>",
                ),
            )
        )
    elif scenario.get("route") == "b" and keep and clean:  # scenario_rds_hq.py
        out.append(("Route b", hints.cmd("launch cosmos3-wsm", scenario_run=rid)))
    return out


def videos_clean(verdict) -> bool:
    """Whether verdict.json's shown block (an Ego that brakes) has no collision. Shared by show and pai ui."""
    shown = verdict.get("shown") if isinstance(verdict, dict) else None
    return isinstance(shown, dict) and shown.get("collision") is None


def confidential(reader, rid: str, doc: dict, scenario: dict) -> bool:
    """Whether a preview is of PhysicalAI-AV data, fail closed, by the rule of an AlpaSim run on a NuRec scene
    (R-CONF)."""
    from pipeline_cli.lib import bench

    try:
        nurec = [
            str(p.get("run_id") or "")
            for p in doc.get("parents") or []
            if isinstance(p, dict) and p.get("stage") == "nurec"
        ]
        if (scenario.get("map") or {}).get("kind") == "scene" and not nurec:
            return True
        return any(bench.nurec_confidential(reader, r) for r in nurec) or bench.lineage_confidential(
            reader, STAGE, rid, doc=doc
        )
    except Exception:  # noqa: BLE001  fail closed: a record that does not read withholds the values
        return True


def show(reader, ref: str) -> dict:
    """A preview run: status, verdict, RUN_FILES checks, inputs and next steps. Measured values are withheld for
    PhysicalAI-AV data."""
    rid = run_id(ref)
    base, bucket = reader.run_base("gpu", STAGE, rid), reader.bucket_or_404("gpu")
    doc = reader.run_json("gpu", STAGE, rid)
    scenario = reader.read_json("gpu", base + RECORD, READ_MAX)
    scenario = scenario if isinstance(scenario, dict) and not scenario.get("_unreadable") else {}
    map_file = (scenario.get("sha256") or {}).get("xodr") is not None
    files = [
        {"path": rel, "problem": check_file(reader, base + rel, how)}
        for rel, how in RUN_FILES
        if rel != "input/map.xodr" or map_file
    ]
    verdict = reader.read_json("gpu", base + VERDICT, READ_MAX)
    verdict = verdict if isinstance(verdict, dict) and not verdict.get("_unreadable") else None
    secret = confidential(reader, rid, doc, scenario)
    clean = videos_clean(verdict)  # a flag, no value
    keep = bool(verdict) and verdict.get("keep") is True
    nxt = next_steps(rid, doc, scenario, bucket, keep=keep, clean=clean) if verdict else []
    if verdict and secret:
        verdict = {
            **{k: v for k, v in verdict.items() if k not in MEASURED},
            "events_started": len(verdict.get("event_starts") or {}),
        }
    failure = doc.get("failure") if isinstance(doc.get("failure"), dict) else {}
    return {
        "run_id": rid,
        "run_uri": f"s3://{bucket}/{base}",
        "status": doc.get("status"),
        "failure": failure.get("phase"),
        "name": scenario.get("name"),
        "confidential": secret,
        "verdict": verdict,
        "videos_clean": clean if verdict else None,
        "files": files,
        "inputs": [e for e in doc.get("inputs") or [] if isinstance(e, dict)],
        "parents": [p for p in doc.get("parents") or [] if isinstance(p, dict)],
        "next": nxt,
        "ok": doc.get("status") == "SUCCEEDED" and all(f["problem"] is None for f in files),
    }

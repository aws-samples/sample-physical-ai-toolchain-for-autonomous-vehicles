"""The cuboid tracks of a NuRec scene and what a camera sees of them (`pai runs tracks`). Two USDZ members are read by
range into memory: the scene stays in the bucket."""

from __future__ import annotations

import io

from pipeline_cli.core import hints, prefixes, repo
from pipeline_cli.core.errors import BadKey, NotFound
from pipeline_cli.lib.store import Ranged

ST = repo.load("scripts/scene_tracks.py")
STAGES = ("nurec", "nurec-render")
WHOLE = "whole"


def _entry(doc: dict, field: str, **match) -> dict:
    return next(
        (e for e in doc.get(field) or [] if isinstance(e, dict) and all(e.get(k) == v for k, v in match.items())),
        {},
    )


def _key(reader, uri, what: str) -> str:
    head = f"s3://{reader.bucket_or_404('gpu')}/"
    if not isinstance(uri, str) or not uri.startswith(head):
        raise NotFound(f"the run records no {what} in {head}")
    key = uri[len(head) :]
    prefixes.check_key("gpu", key)
    return key


def scene_ref(reader, d: str, run_id: str) -> dict:
    """{key, nurec_run, render_run}: the USDZ of a nurec or nurec-render run (nurec_run None for another source)."""
    if d not in STAGES:
        raise BadKey(f"{d}/{run_id}: give a nurec or nurec-render run (the tracks of its scene)")
    doc = reader.run_json("gpu", d, run_id)
    if d == "nurec":
        uri = _entry(doc, "outputs", name="usdz").get("uri")
        return {"key": _key(reader, uri, "scene (output usdz)"), "nurec_run": run_id, "render_run": None}
    uri = _entry(doc, "inputs", name="scene").get("uri")
    parent = _entry(doc, "parents", stage="nurec").get("run_id")
    return {"key": _key(reader, uri, "scene (input scene)"), "nurec_run": parent, "render_run": run_id}


def load_scene(reader, key: str) -> dict:
    """ST.scene() of the USDZ at key, read by range. BadKey when it is not a NuRec scene that the views read."""
    head = reader.head("gpu", key)
    if not head:
        raise NotFound(f"no s3://{reader.bucket_or_404('gpu')}/{key}")
    raw = Ranged(reader.aws.client("s3", "gpu"), reader.bucket_or_404("gpu"), key, head["size"])
    try:
        return ST.scene(*ST.read_usdz(io.BufferedReader(raw, 1 << 20)))
    except ST.SceneError as e:
        raise BadKey(f"{key}: {e}") from None


def tracks(reader, d: str, run_id: str, camera: str | None = None, at: float | None = None) -> dict:
    """A run scene's tracks, or each track's largest view in camera, or what camera sees at a time. Time 0: a render's
    first video frame, else the camera's first frame of the scene."""
    if at is not None and camera is None:
        raise BadKey("--at needs --camera")
    ref = scene_ref(reader, d, run_id)
    sc = load_scene(reader, ref["key"])
    out = {
        "run": f"{d}/{run_id}",
        "scene": f"s3://{reader.bucket_or_404('gpu')}/{ref['key']}",
        "nurec_run": ref["nurec_run"],
        "cameras": sorted(sc["cameras"]),
    }
    if camera is None:
        return {**out, "view": "tracks", "rows": ST.inventory(sc)}
    t0, zero = None, "the camera's first frame of the scene"
    if ref["render_run"]:
        ts_key = reader.run_base("gpu", d, run_id) + "timestamps.json"
        prefixes.check_key("gpu", ts_key)
        record = reader.read_json("gpu", ts_key)
        t0 = ST.render_start(sc, camera, record)
        if t0 is not None:
            zero = "the first frame of the render's video of the camera"
    try:
        view = ST.best_views(sc, camera, t0=t0) if at is None else ST.in_view(sc, camera, at, t0=t0)
    except ST.SceneError as e:
        raise BadKey(str(e)) from None
    return {**out, "view": "best" if at is None else "at", "time_zero": zero, **view}


def harvest_hint(doc: dict, limit: int = 5) -> str | None:
    """The plan of a harvest of the rows' whole views on the scene's nurec run, or None. An ID loses a suffix "@…"
    (Asset Harvester drops it too)."""
    ids = [r["id"].split("@", 1)[0] for r in doc.get("rows") or [] if r.get("fit") == WHOLE][:limit]
    if not ids or not doc.get("nurec_run"):
        return None
    return hints.cmd(["launch", "nurec"], harvest=True, nurec_run=doc["nurec_run"], harvest_tracks=",".join(ids))

"""The Events under an AlpaSim rollout's video (rollout-facts.json at the video's seconds) and a run's verdict words."""

from __future__ import annotations

from pipeline_cli.ui.common import repo

AL = repo.load("scripts/alpasim_library.py")

# Not "takes over", which is a human's takeover from the automation: here the log replay ends
HANDOVER_SAY = "Log replay ends: the driver's plans move the car"

# The Events' ⓘ: plain words, no file names
EVENTS_ABOUT = (
    "AlpaSim's evaluator computes each event at every step of the rollout. After the run, the pipeline keeps the steps "
    "that AlpaSim's scores count: from the handover, where the replay of the log ends and the driver's plans move the "
    "car, to the first collision or off-road, or until the car is "
    f"{AL.MAX_DIST_TO_GT_M:g} m off the logged path. Collision at fault is a front or side contact at that step. The "
    "video shows one frame per step, so a bar sits under the frames of its steps."
)

# One crash is several collision metrics at one step: one row of the Events
COLLISION_SIDES = {"collision_front": "front", "collision_lateral": "side", "collision_rear": "rear"}
# The events that fail AlpaSim's scene score: their bars take the failed colour
SCENE_RULE_EVENTS = ("collision_at_fault", "offroad", "left_corridor_laterally")


# Events that a video shows after AlpaSim stopped scoring (after_cut), in the verdict's order
AFTER_SAY = {"collision_at_fault": "collided", "offroad": "left the road"}
AFTER_TILES = ("collision_at_fault", "offroad", "wrong_lane")


def facts_of(facts_doc) -> dict:
    """{(clipgt_id, rollout_id): entry} of a readable rollout-facts.json, else {}."""
    return AL.RF.check(facts_doc) if isinstance(facts_doc, dict) and not facts_doc.get("_unreadable") else {}


def after_of(x, facts: dict) -> dict:
    """One results-summary.json rollout's events after the scoring stopped: {metric: {at_s, video_s}}, or {}."""
    if not isinstance(x, dict):
        return {}
    return AL.RF.after_cut(facts.get((x.get("scene_key"), x.get("rollout_id"))))


def cut_word(cut: list, n: int | None = None) -> str:
    """The words of rollouts that passed on a scored part only, in seconds from the handover. They fit the 60
    characters of a status word."""
    secs = sorted({round(x, 1) for x in cut if x is not None})
    to = f"{secs[0]:g} s" if len(secs) == 1 else f"{secs[0]:g}–{secs[-1]:g} s" if secs else None
    head = f"{len(cut)} of {n} scored" if n and n > 1 else "Scored"
    return f"{head} {'for ' + to if to else 'in part'} only: left the logged path"


def after_word(after: list, n: int) -> str | None:
    """The verdict words of an event after the scoring stopped, a collision first, with the gap in seconds (not a
    video time). None without one. They fit the 60 characters of a status word."""
    for m, did in AFTER_SAY.items():
        hit = [a for a in after if m in a["events"]]
        if not hit:
            continue
        if n > 1:
            return f"{len(hit)} of {n} {did} after scoring stopped"
        at, cut = hit[0]["events"][m].get("at_s"), hit[0].get("scored_s")
        if at is not None and cut is not None and round(at - cut, 1) > 0:
            return f"{did.capitalize()} {round(at - cut, 1):g} s after scoring stopped"
        return f"{did.capitalize()} after AlpaSim stopped scoring"
    return None


# A rollout's failure_reason in the status word. left_corridor_laterally: the car got max_dist_to_gt_trajectory or
# more sideways from the logged path
FAIL_WORDS = {
    "offroad": "off-road",
    "collision_at_fault": "an at-fault collision",
    "collision": "a collision",
    "left_corridor_laterally": "off the logged path",
}


def _rollouts_status(s: dict | None) -> dict:
    if s is None:
        return {"kind": "unknown", "word": "Not readable"}
    n, k = s["rollouts"], s["errors"]
    if not n:
        return {"kind": "caution", "word": "No metrics" if not s["means"] else "No rollouts"}
    if k == n:
        return {"kind": "failed", "word": "The rollout failed" if n == 1 else f"All {n} rollouts failed"}
    if k:
        return {"kind": "caution", "word": f"{k} of {n} rollouts failed"}
    f, why = (
        s.get("fails") or 0,
        list(dict.fromkeys(FAIL_WORDS.get(r, r.replace("_", " ")) for r in s.get("reasons") or [])),
    )
    # completed rollouts that broke a scene-score rule: ⊘, not × (a rollout that did not complete)
    if s.get("scored") and f == n:
        return {
            "kind": "negative",
            "word": f"Did not pass: {', '.join(why[:2])}" if why else "Did not pass the scene score",
        }
    if s.get("scored") and f:
        return {"kind": "caution", "word": f"{f} of {n} did not pass the scene score"}
    if not s["means"]:
        return {"kind": "caution", "word": "No metrics"}
    words = f"{n} rollout{'s' if n != 1 else ''}"
    # without the scene score nothing passed: never the green mark, which a reader takes for safe
    u = s.get("unscored") or 0
    if not s.get("scored") or u == n:
        # a safety event is a fact without the score too
        ev = s.get("events") or {}
        hit = [
            f"{ev[k]} of {n} {say}"
            for k, say in (("collision_at_fault", "collided at fault"), ("offroad", "left the road"))
            if ev.get(k)
        ]
        if hit:
            return {"kind": "caution", "word": f"{' · '.join(hit)} · no scene score"}
        if late := after_word(s.get("after") or [], n):
            return {"kind": "caution", "word": late}
        # the count leads, so the collision answer is in one place on each row
        if "collision_at_fault" in ev and NO_ROAD_USERS not in (s.get("gaps") or []):
            return {"kind": "idle", "word": f"0 of {n} collided at fault · no scene score"}
        return {"kind": "idle", "word": f"No scene score · {words}"}
    if late := after_word(s.get("after") or [], n):
        return {"kind": "caution", "word": late}
    # a pass that left the logged path (4 m) is never green
    if s.get("cut"):
        # it wins over "u of n not scored": both do not fit in 60 characters
        return {"kind": "caution", "word": cut_word(s["cut"], n)}
    # unscored rollouts passed nothing either
    if u:
        return {"kind": "caution", "word": f"{u} of {n} not scored"}
    return without_evidence({"kind": "ok", "word": words}, *(s.get("gaps") or []))


NO_ROAD_USERS, NO_MAP = "no road users", "no map"


def without_evidence(status: dict, *gaps: str) -> dict:
    """A passed status with the checks that had no evidence (no road users, no map) in words: the neutral mark, never
    the green one. Any other status stays."""
    word = str(status.get("word") or "")
    if not gaps or status.get("kind") not in ("ok", "idle"):
        return status
    if status["kind"] == "ok":
        return {**status, "kind": "idle", "word": f"{word} · not scored: {', '.join(gaps)}"}
    return {**status, "word": f"{word}, {', '.join(gaps)}"} if " · not scored: " in word else status


def merge_collisions(at: dict, words) -> list[dict]:
    """One rollout's Events from {metric: video second}, in time order, a second's collisions as one row."""
    out = []
    for t in sorted(set(at.values())):
        ms = [m for m, x in at.items() if x == t]
        hit = [m for m in ms if m in COLLISION_SIDES or m in ("collision_any", "collision_at_fault")]
        if hit:
            sides = [w for m, w in COLLISION_SIDES.items() if m in ms]
            head = "Collision at fault" if "collision_at_fault" in ms else "Collision"
            out.append({"at": t, "say": f"{head}: {', '.join(sides)}" if sides else head, "fail": head != "Collision"})
        out += [{"at": t, "say": words(m), "fail": m in SCENE_RULE_EVENTS} for m in ms if m not in hit]
    return out


def rollout_cues(facts_doc: dict, vids: list[str], words) -> dict:
    """The Events under each rollout video, by name. vids: the main pass's videos, as the facts are its. to is None
    when AlpaSim dropped the rollout."""
    out: dict = {}
    for (clip, rid), e in AL.RF.check(facts_doc).items():
        ev = e.get("events")
        if not isinstance(ev, dict) or ev.get("handover_us") is None or ev.get("first_us") is None:
            continue
        end = (AL.RF.end_cue(e) or {}).get("video_s")
        # an event that only the unscored part shows is late, never also a scored row
        cut = AL.RF.after_cut(e)
        late = {m: round(c["video_s"], 1) for m, c in cut.items() if c.get("video_s") is not None}
        at = {
            m: round(c["video_s"], 1)
            for m in sorted(ev.get("metrics") or {})
            if m not in cut and (c := AL.RF.cue(e, m)) and c.get("video_s") is not None
        }
        cue = {
            "from": round((ev["handover_us"] - ev["first_us"]) / 1e6, 1),
            "to": None if end is None else round(end, 1),
            "step": round(ev["step_us"] / 1e6, 3) if ev.get("step_us") else None,
            "events": sorted(
                merge_collisions(at, words) + [{**x, "late": True} for x in merge_collisions(late, words)],
                key=lambda x: x["at"],
            ),
        }
        for n in vids:
            if f"/{clip}/{rid}/" in f"/{n}":
                out[n] = cue
    return out

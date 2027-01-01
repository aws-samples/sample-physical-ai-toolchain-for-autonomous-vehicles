#!/usr/bin/env python3
"""Failure mining over AlpaSim results, the review of a failure set, and a scenario library skeleton (pai flywheel
mine, review, library new). Standard library, loaded by path, Python 3.10+. R-CONF: the values, event times and labels
stay in failures.json and review.json. The printed lines and the skeleton hold IDs, names, counts and states only.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AL = _load("_pai_fw_alpasim_library", HERE.parent / "alpasim_library.py")
MY = _load("_pai_fw_mini_yaml_mining", HERE / "mini_yaml.py")
RF = _load("_pai_fw_rollout_facts", HERE / "rollout_facts.py")
MC, CONTRACT, layout = AL.MC, AL.CONTRACT, AL.layout

FAILURES_V = REVIEW_V = 1
RULES_V = 2
SOURCES = ("alpasim-batch", "alpasim")
FAILED = "failed_rollout"  # a rollout with metrics.error
REASONS = ("benign-trigger", "simulator-artefact", "map-problem", "label-problem", "other")
RULE_FIELDS = {"version", "defaults", "failed_rollouts", "left_logged_path", "metrics", "fell_behind", "all_of"}
GROUP_LIMITS = (2, 8)  # one limit is a rule of metrics
# AlpaSim's at-fault contact is a front or lateral one (processing.py DEFAULT_MODIFIERS), and its scene score fails a
# rollout only on collision_at_fault, offroad or left_corridor_laterally (scene_score.py). So a rear contact, and
# collision_any that holds it, do not trigger by default.
EGO_TRIGGERS = ("collision_at_fault", "offroad", "left_corridor_laterally", "wrong_lane", "safety_monitor_triggered")
# a contact above 0 that did not trigger is context
CONTACTS = ("collision_any", "collision_front", "collision_lateral", "collision_rear", "collision_at_fault")
# Context, not a trigger, on a rear_only rollout: AlpaSim stops scoring at the first contact, a rear one too, so the
# low progress is not the driver's (progress_rel, a MIN, is not cut). The obstacle distance is 0 at that contact.
REAR_CONTEXT = ("progress", "progress_rel_to_total", "progress_clipped_rel", "duration_frac_20s", MC.OBSTACLE_METRIC)
# no_motion: the ego did not move while the logged ego did (only with the host's rollout facts)
REAR_ONLY, FELL_BEHIND, NO_MOTION, LEFT_PATH = "rear_only", "fell_behind", "no_motion", "left_logged_path"
# all_of limits of the form {is: true}
IS_CLASSES = (REAR_ONLY, NO_MOTION, LEFT_PATH)
RULES_MAX = 64 * 1024  # bytes
NOTE_MAX = 300
LABEL_FIELDS = ("launch", "rollout", "outcome", "mode", "fault", "video_s", "note", "trigger")
LABELS_MAX = 2000  # labelled rollouts of one review
LABEL_FILE_MAX = 1 << 20  # bytes
_CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")  # also line breaks: no forged output line
_UUID = re.compile(AL.UUID)
CLIPGT = re.compile(r"clipgt-[A-Za-z0-9_.-]+")  # an NVIDIA scene ID (alpasim_batch.scene_env's form)
# skeleton placeholders: the owner sets the real ones
DEFAULT_DRIVER = "alpamayo1_5"
ROLLOUTS = 5


class Refused(ValueError):
    """Input that the rules of mining refuse. The text is one line."""


# --- rules -----------------------------------------------------------------------------------------------------
def default_rules() -> dict:
    """The rules without a rules file: the ego's own events above 0, failed rollouts and left_logged_path."""
    return {
        "source": "default",
        "sha256": None,
        "failed_rollouts": True,
        "left_logged_path": True,
        "metrics": {m: {"worse_than": 0.0} for m in EGO_TRIGGERS},
        "fell_behind": None,
        "all_of": [],
    }


def triggers(rules: dict) -> list:
    """The names that a rollout can trigger on alone (the all_of groups: group_counts)."""
    return [
        *rules["metrics"],
        *([FELL_BEHIND] if rules.get("fell_behind") else []),
        *([LEFT_PATH] if rules.get("left_logged_path") else []),
        *([FAILED] if rules["failed_rollouts"] else []),
    ]


def _number(v, where: str, field: str = "worse_than") -> float:
    try:
        x = float(v) if not isinstance(v, bool) else math.nan
    except (TypeError, ValueError):
        x = math.nan
    if not math.isfinite(x):
        raise Refused(f"{where}: {field} must be a finite number (got {v!r})")
    return x


def _entry(name, where: str) -> dict:
    """The metric contract's entry of a rule's metric name, else Refused."""
    e = MC.entry(CONTRACT, name) if isinstance(name, str) and AL.METRIC_RE.fullmatch(name) else None
    if e is None:
        raise Refused(f"{where}: not a metric of scripts/flywheel/metric_contract.json")
    return e


def _limit(name, rule, where: str) -> dict:
    """{worse_than: limit} of a contract metric's rule, else Refused."""
    e = _entry(name, where)
    if not isinstance(rule, dict) or set(rule) != {"worse_than"}:
        raise Refused(f"{where}: give {{worse_than: <limit>}}")
    limit = _number(rule["worse_than"], where)
    if e["kind"] == "event" and not 0 <= limit < 1:
        raise Refused(f"{where}: an event metric is 0 or 1 per rollout: worse_than from 0 to below 1")
    return {"worse_than": limit}


def _behind_limit(rule, where: str) -> dict:
    """{progress_rel_below: limit} of a fell_behind rule, else Refused."""
    if not isinstance(rule, dict) or set(rule) != {"progress_rel_below"}:
        raise Refused(f"{where}: give {{progress_rel_below: <limit>}}")
    limit = _number(rule["progress_rel_below"], where, "progress_rel_below")
    if not 0 < limit <= 1:
        raise Refused(
            f"{where}: progress_rel is about 1 when the ego keeps pace with the log: a limit above 0 and at most 1"
        )
    return {"progress_rel_below": limit}


def _groups(raw, name: str) -> list:
    """The checked all_of groups. A group's fell_behind limit is its own: the file's fell_behind need not be on."""
    if not isinstance(raw, list):
        raise Refused(
            f"{name}: all_of is a list of groups {{name: <name>, limits: {{<metric>: {{worse_than: <limit>}}, …}}}}"
        )
    out, seen = [], set()
    lo, hi = GROUP_LIMITS
    for g in raw:
        where = f"{name}: all_of"
        if not isinstance(g, dict) or set(g) != {"name", "limits"}:
            raise Refused(f"{where}: each group is {{name: <name>, limits: {{…}}}}")
        gname = g["name"]
        if not isinstance(gname, str) or not AL.NAME_RE.fullmatch(gname):
            raise Refused(f"{where}: name {str(gname)[:80]!r}: [a-z][a-z0-9_-]{{0,63}}")
        if gname in seen:
            raise Refused(f"{where}: name {gname!r} twice: each group has its own name")
        seen.add(gname)
        where = f"{where} {gname}"
        limits = g["limits"]
        if not isinstance(limits, dict) or not lo <= len(limits) <= hi:
            raise Refused(f"{where}: {lo} to {hi} limits (one limit is a rule of metrics)")
        got = {}
        for m, rule in limits.items():
            if m in IS_CLASSES:
                if not (isinstance(rule, dict) and set(rule) == {"is"} and rule["is"] is True):
                    raise Refused(f"{where}: {m}: give {{is: true}}")
                got[m] = {"is": True}
            elif m == FELL_BEHIND:
                got[m] = _behind_limit(rule, f"{where}: {m}")
            else:
                got[m] = _limit(m, rule, f"{where}: metric {m!r}")
        out.append({"name": gname, "limits": got})
    return out


def load_rules(path) -> dict:
    """A rules file (YAML or JSON) of the form of scripts/flywheel/mine.example.yaml, else Refused.
    Each metric is a name of the metric contract, not a pattern."""
    p = Path(path)
    data = p.read_bytes()
    if len(data) > RULES_MAX:
        raise Refused(f"{p.name}: larger than {RULES_MAX >> 10} KiB")
    try:
        doc = MY.load(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise Refused(f"{p.name}: not the YAML subset ({e})") from None
    block = doc.get("mine_rules") if isinstance(doc, dict) else None
    if not isinstance(block, dict) or set(block) - RULE_FIELDS:
        raise Refused(f"{p.name}: needs mine_rules: {{version: {RULES_V}}} with only {sorted(RULE_FIELDS)}")
    version = block.get("version")
    if version != RULES_V or isinstance(version, bool):
        raise Refused(
            f"{p.name}: mine_rules version {str(version)[:20]!r}: only version {RULES_V} is read; set "
            f"version: {RULES_V} (scripts/flywheel/mine.example.yaml)"
        )
    flags = {k: block.get(k, True) for k in ("defaults", "failed_rollouts")}
    flags[LEFT_PATH] = block.get(LEFT_PATH, flags["defaults"])
    if not all(isinstance(v, bool) for v in flags.values()):
        raise Refused(f"{p.name}: defaults, failed_rollouts and {LEFT_PATH} are true or false")
    rules = default_rules() if flags["defaults"] else {"metrics": {}}
    metrics = dict(rules["metrics"])
    raw = block.get("metrics") or {}
    if not isinstance(raw, dict):
        raise Refused(f"{p.name}: metrics is a mapping of metric names")
    for name, rule in raw.items():
        where = f"{p.name}: metric {name!r}"
        _entry(name, where)
        if isinstance(rule, dict) and set(rule) == {"skip"}:
            if rule["skip"] is not True:
                raise Refused(f"{where}: skip: true")
            metrics.pop(name, None)
            continue
        if not isinstance(rule, dict) or set(rule) != {"worse_than"}:
            raise Refused(f"{where}: give {{worse_than: <limit>}} or {{skip: true}}")
        metrics[name] = _limit(name, rule, where)
    behind = block.get("fell_behind")
    if behind is not None:
        behind = _behind_limit(behind, f"{p.name}: fell_behind")
    return {
        "source": p.name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "failed_rollouts": flags["failed_rollouts"],
        "left_logged_path": flags[LEFT_PATH],
        "metrics": metrics,
        "fell_behind": behind,
        "all_of": _groups(block.get("all_of") or [], p.name),
    }


def _behind(m: dict, limit: float) -> bool:
    """The ego fell behind a logged drive that moved."""
    return m.get("gt_dist_traveled_m", 0) >= AL.MIN_GT_DISTANCE_M and m.get("progress_rel", math.inf) < limit


def _classes(m: dict, rules: dict, facts=None) -> list:
    """The derived classes of one rollout (facts: rollout_facts.entry)."""
    out = []
    if m.get("collision_rear", 0) > 0 and not any(
        m.get(k, 0) > 0 for k in ("collision_front", "collision_lateral", "collision_at_fault")
    ):
        out.append(REAR_ONLY)
    behind = rules.get("fell_behind")
    if behind and _behind(m, behind["progress_rel_below"]):
        out.append(FELL_BEHIND)
    if MC.scoring_cut(m):
        out.append(LEFT_PATH)
    if ((facts or {}).get("motion") or {}).get("no_motion") is True:
        out.append(NO_MOTION)
    return out


def _broken(name: str, rule: dict, row: dict, has_map: bool) -> float | None:
    """The value of a metric rule that the rollout breaks, else None. None also without its evidence (needs_map,
    needs_actors)."""
    e = MC.entry(CONTRACT, name)
    v = row["metrics"].get(name)
    if v is None or (e["needs_map"] and not has_map) or (e["needs_actors"] and row.get("actors_seen") is False):
        return None
    return v if ((v > rule["worse_than"]) if e["direction"] == "lower" else (v < rule["worse_than"])) else None


def _group_hits(group: dict, row: dict, has_map: bool, classes: list) -> dict | None:
    """{metric: value} of an all_of group whose every limit the rollout breaks, else None. On a rear_only rollout a
    REAR_CONTEXT limit breaks only in a group that names rear_only (rear-ended rollouts on purpose). A group of only
    classes gives them with no value, so that the group is a failure."""
    m, got = row["metrics"], {}
    rear = REAR_ONLY in classes and REAR_ONLY not in group["limits"]
    for name, rule in group["limits"].items():
        if name in IS_CLASSES:
            ok = name in classes
        elif name == FELL_BEHIND:
            ok = _behind(m, rule["progress_rel_below"])
            got[name] = m.get("progress_rel")
        else:
            v = None if rear and name in REAR_CONTEXT else _broken(name, rule, row, has_map)
            ok, got[name] = v is not None, v
        if not ok:
            return None
    return got or dict.fromkeys(group["limits"])


def _hits(row: dict, has_map: bool, rules: dict) -> tuple:
    """(hits, context, classes, groups) of one rollout. context: what did not trigger (other contacts, the
    REAR_CONTEXT rules of a rear_only rollout), what cut AlpaSim's scoring and the events after the cut."""
    if row["error"]:
        return ({FAILED: None} if rules["failed_rollouts"] else {}), {}, [], []
    m = row["metrics"]
    classes = _classes(m, rules, row.get("facts"))
    hits, ctx, groups = {}, {}, []
    for name, rule in rules["metrics"].items():
        v = _broken(name, rule, row, has_map)
        if v is not None:
            (ctx if REAR_ONLY in classes and name in REAR_CONTEXT else hits)[name] = v
    if FELL_BEHIND in classes:
        hits[FELL_BEHIND] = m["progress_rel"]
    if LEFT_PATH in classes and rules.get("left_logged_path"):
        hits[LEFT_PATH] = m[MC.CUT_METRIC]
    for g in rules.get("all_of") or ():
        got = _group_hits(g, row, has_map, classes)
        if got is not None:
            groups.append(g["name"])
            # a group of classes gives no value: it keeps the value of a rule that triggered alone
            hits.update({k: v for k, v in got.items() if v is not None or k not in hits})
    if FELL_BEHIND in hits and FELL_BEHIND not in classes:
        classes.append(FELL_BEHIND)
    ctx = {k: v for k, v in ctx.items() if k not in hits}
    ctx.update({k: m[k] for k in CONTACTS if m.get(k, 0) > 0 and k not in hits})
    context = {"metrics": ctx} if ctx else {}
    if REAR_ONLY in classes:
        context["cut_short_by"] = "collision_rear"
    elif LEFT_PATH in classes:
        context["cut_short_by"] = MC.CUT_METRIC
    late = RF.after_cut(row.get("facts")) if LEFT_PATH in classes else {}
    if late:
        context["after_cut"] = late
    return hits, context, classes, groups


def rear_contact_only(failure) -> bool:
    """A failure that only its rear contact made. A rear_only rollout that broke another rule is the driver's."""
    m = failure.get("metrics") if isinstance(failure, dict) else None
    classes = failure.get("classes") if isinstance(failure, dict) else None
    return (
        isinstance(classes, list)
        and REAR_ONLY in classes
        and isinstance(m, dict)
        and bool(m)
        and set(m) <= set(CONTACTS)
    )


# --- the launches of a source run ----------------------------------------------------------------------------
def _rows(rows, facts: dict | None = None) -> list:
    """Per-rollout rows as alpasim_batch.parse_summary keeps them, checked again. The pinned AlpaSim names a row's scene
    scene_key (<clip>@t0=<start>): it is kept as clipgt_id, as parse_summary does."""
    out = []
    for x in rows if isinstance(rows, list) else []:
        if isinstance(x, dict) and "scene_key" in x and "clipgt_id" not in x:
            x = {**x, "clipgt_id": x["scene_key"]}
        m = x.get("metrics") if isinstance(x, dict) else None
        good = {
            k: float(v)
            for k, v in (m.items() if isinstance(m, dict) else ())
            if isinstance(k, str)
            and AL.METRIC_RE.fullmatch(k)
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
        }
        seen = x.get("actors_seen") if isinstance(x, dict) and "actors_seen" in x else MC.actors_seen(m)
        ids = {k: x[k] for k in ("clipgt_id", "rollout_id") if isinstance(x, dict) and RF.is_id(x.get(k))}
        f = (
            RF.entry(x["facts"])
            if isinstance(x, dict) and "facts" in x
            else (facts or {}).get((ids.get("clipgt_id"), ids.get("rollout_id")))
        )
        out.append(
            {
                "metrics": good,
                "error": bool(x.get("error"))
                if isinstance(x, dict) and "error" in x
                else not isinstance(m, dict) or bool(m.get("error")),
                "actors_seen": seen if isinstance(seen, bool) else None,
                **ids,
                **(
                    {"facts": f}
                    if f and (f["clipgt_id"], f["rollout_id"]) == (ids.get("clipgt_id"), ids.get("rollout_id"))
                    else {}
                ),
            }
        )
    return out


def _folder(uri) -> str | None:
    """s3://<bucket>/<an alpasim run folder>/ of a launch, else None."""
    m = re.fullmatch(r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/(.+)", str(uri or ""))
    got = layout.parse_run_folder("artifacts", m.group(2)) if m else None
    return uri if got and got["stage"] == "alpasim" and not got["path"] else None


def _scene(scene) -> str:
    try:
        AL.scene_key(scene)
    except ValueError as e:
        raise Refused(str(e)) from None
    return scene


# not_read reasons of a launch that ended OK
SUITE_SKIP = "a suite: its rollouts name no one scene"
LOGGED_SKIP = "the ego replays the log (consistency)"
# A world model's events need not reproduce on the scene: NuRec stays the renderer of validation scores
# (docs/design/generative-simulation.md)
WORLD_SKIP = "a world-model renderer: generated frames, not evidence of the driver"


def _skip(suite: bool, logged: bool, renderer) -> str | None:
    """Why mine leaves out a launch that ended OK, else None. An unset renderer is nurec."""
    if suite:
        return SUITE_SKIP
    if logged:
        return LOGGED_SKIP
    return WORLD_SKIP if str(renderer or "nurec") != "nurec" else None


def batch_launches(results, odd: dict | None = None) -> list:
    """The launches of an alpasim-batch's runs.json. NVIDIA scenes do not set scene_has_map. A consistency launch drives
    the logged path and is never gated (D2). odd: scenario ID -> its ODD tags."""
    if not isinstance(results, list):
        raise Refused("runs.json is not a list of launches")
    out = []
    for r in results:
        if not isinstance(r, dict) or not isinstance(r.get("scene"), str):
            raise Refused("runs.json: a launch without its scene")
        rid, rec = str(r.get("run_id") or ""), r.get("record") if isinstance(r.get("record"), dict) else {}
        env = r.get("scene_env") if isinstance(r.get("scene_env"), dict) else {}
        driver, scenario = str(r.get("driver") or ""), str(r.get("scenario") or "")
        if not AL.DRIVER_RE.fullmatch(driver) or (scenario and not AL.NAME_RE.fullmatch(scenario)):
            raise Refused(f"runs.json: launch {r.get('n')}: not a driver or scenario of a batch")
        uuid = (
            env.get("SCENE_UUID")
            if isinstance(env.get("SCENE_UUID"), str) and _UUID.fullmatch(env["SCENE_UUID"])
            else None
        )
        suite = r["scene"].startswith("suite:")
        logged = r.get("consistency") is True or "logged" in (r.get("ego"), rec.get("ego"))
        out.append(
            {
                "launch": f"alpasim/{rid}" if layout.RUN_ID_RE.fullmatch(rid) else None,
                "skip": _skip(suite, logged, r.get("renderer") or rec.get("renderer")),
                "folder": _folder(r.get("s3")),
                "scenario": scenario,
                "scene": r["scene"] if suite else _scene(r["scene"]),
                "driver": driver,
                "repeat": r.get("repeat") if isinstance(r.get("repeat"), int) else 1,
                "status": str(r.get("status") or ""),
                "rows": _rows(r.get("per_rollout")),
                "has_map": str(rec.get("scene_has_map")) != "0",
                "uuid": uuid,
                "odd": odd_tags((odd or {}).get(scenario)),
            }
        )
    return out


def odd_tags(tags) -> list:
    """The key=value tags of the library's ODD vocabulary (others left out: a file in S3 gives them)."""
    single, multi = AL.odd_vocabulary()
    every = {**single, **multi}
    return [
        t
        for t in dict.fromkeys(tags if isinstance(tags, list) else [])
        if isinstance(t, str) and t.partition("=")[2] in (every.get(t.partition("=")[0]) or ())
    ]


def run_launches(record: dict, summary, folder: str, facts: dict | None = None) -> list:
    """The one launch of an alpasim run (facts: rollout_facts.check). Refused unless the run had one scene."""
    params = record.get("params") if isinstance(record.get("params"), dict) else {}
    ids = [w for w in re.split(r"[\s,]+", str(params.get("scene_ids") or "")) if w]
    usdz = [e.get("uri") for e in record.get("inputs") or [] if isinstance(e, dict) and e.get("name") == "scene_usdz"]
    scenes = ids + [u for u in dict.fromkeys(usdz) if isinstance(u, str)]
    if params.get("suite") or len(scenes) != 1:
        raise Refused(
            "an alpasim run of one scene (SCENE_IDS with one ID, or a scene of your own): mine a batch for more"
        )
    scene = _scene(scenes[0])
    key = AL.scene_key(scene)
    ok = record.get("status") == "SUCCEEDED" and isinstance(summary, dict) and isinstance(summary.get("rollouts"), list)
    uuid = (
        params.get("scene_uuid")
        if isinstance(params.get("scene_uuid"), str) and _UUID.fullmatch(params["scene_uuid"])
        else None
    )
    return [
        {
            "launch": f"alpasim/{record.get('run_id')}",
            "folder": folder,
            "scenario": "",
            "skip": _skip(False, params.get("ego") == "logged", params.get("renderer")),
            "scene": key if key.startswith("nurec:") else scene,
            "driver": str(params.get("driver") or ""),
            "repeat": 1,
            "status": "OK" if ok else "FAIL",
            "rows": _rows(summary.get("rollouts"), facts) if ok else [],
            "has_map": str(params.get("scene_has_map")) != "0",
            "uuid": uuid,
            "odd": [],
        }
    ]


def scene_uuid(record, scene_id: str) -> str | None:
    """The artifact uuid of an NVIDIA scene that a launch loaded (run_alpasim.sh record_nvidia_scenes)."""
    for e in (record.get("inputs") if isinstance(record, dict) else None) or []:
        if (
            isinstance(e, dict)
            and e.get("name") == f"scene:{scene_id}"
            and isinstance(e.get("uuid"), str)
            and _UUID.fullmatch(e["uuid"])
        ):
            return e["uuid"]
    return None


# --- mine ------------------------------------------------------------------------------------------------------
def mine(launches: list, rules: dict) -> dict:
    """The failure set of the launches. A launch that did not end OK, or has a skip reason, goes to not_read: its
    rollouts are no failures of the driver."""
    scenes, not_read, seen = {}, [], {}
    counts = {"launches": len(launches), "read": 0, "rollouts": 0, "failures": 0, "context_only": 0}
    for ln in launches:
        if ln["status"] != "OK" or ln.get("skip"):
            not_read.append({"launch": ln["launch"], "status": ln["status"] or None, "reason": ln.get("skip")})
            continue
        counts["read"] += 1
        e = seen.setdefault(AL.scene_key(ln["scene"]), {"map": False, "actors": []})
        e["map"] = e["map"] or ln["has_map"]
        e["actors"] += [row.get("actors_seen") for row in ln["rows"] if not row["error"]]
        for i, row in enumerate(ln["rows"]):
            counts["rollouts"] += 1
            hits, context, classes, groups = _hits(row, ln["has_map"], rules)
            if not hits:
                counts["context_only"] += bool(context)
                continue
            counts["failures"] += 1
            key = AL.scene_key(ln["scene"])
            s = scenes.setdefault(
                key,
                {
                    "scene": ln["scene"],
                    "key": key,
                    "uuid": None,
                    "odd": ln["odd"],
                    "scenarios": [],
                    "drivers": [],
                    "failures": [],
                },
            )
            s["uuid"] = s["uuid"] or ln["uuid"]
            for field, v in (("scenarios", ln["scenario"]), ("drivers", ln["driver"])):
                if v and v not in s[field]:
                    s[field].append(v)
            s["failures"].append(
                {
                    "launch": ln["launch"],
                    "scenario": ln["scenario"] or None,
                    "driver": ln["driver"],
                    "repeat": ln["repeat"],
                    "rollout": i,
                    "metrics": hits,
                    **({"context": context} if context else {}),
                    **({"classes": classes} if classes else {}),
                    **({"groups": groups} if groups else {}),
                    "videos": ln["folder"] + "videos/" if ln["folder"] else None,
                    # generate tells a launch without rollout-facts.json from facts without an event
                    **({"facts": True} if isinstance((row.get("facts") or {}).get("events"), dict) else {}),
                    **_cue(row, hits, ln["folder"]),
                }
            )
    for s in scenes.values():
        s["metrics"] = sorted({m for f in s["failures"] for m in f["metrics"]})
        s["groups"] = sorted({g for f in s["failures"] for g in f.get("groups", ())})
    return {
        "rules": rules,
        "scenes": list(scenes.values()),
        "counts": counts,
        "not_read": not_read,
        "not_evaluable": not_evaluable(rules, seen),
    }


def _cue(row: dict, hits: dict, folder: str | None) -> dict:
    """The failure's video folder and event times. The review starts the video at the first scored trigger, else the
    first event after the cut (a crash that AlpaSim did not score), else the cut."""
    out: dict = {}
    if folder and "clipgt_id" in row and "rollout_id" in row:
        out["video"] = f"{folder}videos/{row['clipgt_id']}/{row['rollout_id']}/"
    f = row.get("facts")
    if RF.video_len(f):
        out["video_len_s"] = RF.video_len(f)
    times = {m: c for m in hits for c in ((RF.end_cue(f) if m == LEFT_PATH else RF.cue(f, m)),) if c}
    late = RF.after_cut(f) if LEFT_PATH in hits else {}
    scored = [c for m, c in times.items() if m != LEFT_PATH]
    first = (
        min(scored, key=lambda c: c["at_s"])
        if scored
        else min(late.values(), key=lambda c: c["video_s"])
        if late
        else times.get(LEFT_PATH)
    )
    times.update({m: c for m, c in late.items() if m not in times})
    if times and first:
        out.update({"times": times, "at_s": first["at_s"], "video_s": first["video_s"]})
    return out


def _needs(name: str, field: str) -> bool:
    e = MC.entry(CONTRACT, name)
    return bool(e and e[field])


def not_evaluable(rules: dict, seen: dict) -> list:
    """Per read scene, the rules that it cannot fire (NO_MAP, NO_ACTORS), so that a scene without a map or road users
    does not read as a scene without failures. NO_ACTORS needs every rollout without another road user."""
    out = []
    for key, e in seen.items():
        lacks = {
            "NO_MAP": ("needs_map", not e["map"]),
            "NO_ACTORS": ("needs_actors", bool(e["actors"]) and all(a is False for a in e["actors"])),
        }
        entry = {}
        for state, (field, lacking) in lacks.items():
            names = [m for m in rules["metrics"] if _needs(m, field)] + [
                f"all of {g['name']}" for g in rules.get("all_of") or () if any(_needs(m, field) for m in g["limits"])
            ]
            if lacking and names:
                entry[state] = names
        if entry:
            out.append({"scene": key, **entry})
    return out


def seal(doc: dict, split: dict | None, read) -> None:
    """Each scene's NuRec sources, its drives in the split, and whether it may train: not when it or its NuRec source is
    in the split's validation or gold set. Without a split, training is None: the improve loop's --scene-split checks
    it before training."""
    doc["split"] = {"checked": True, "file": split["file"], "sha256": split["sha256"]} if split else {"checked": False}
    for s in doc["scenes"]:
        key = s["key"]
        rid = key.removeprefix("nurec:") if key.startswith("nurec:") else None
        src = (AL.nurec_sources(read(rid), rid) if rid and read else None) or set()
        s["sources"] = sorted(src)
        s["drives"] = sorted({split["drives"][k] for k in (key, *src) if k in split["drives"]}) if split else []
        if split is None:
            s["training"], s["held_out"] = None, []
        else:
            problems = [p.removeprefix(f"{s['scene']}: ") for p in AL.training_problems(split, [s["scene"]], read)]
            s["training"], s["held_out"] = not problems, problems


def _training(s: dict) -> str:
    if s["training"] is None:
        return "not checked (no split)"
    return "a training candidate" if s["training"] else f"held out ({s['held_out'][0]})"


def group_counts(doc) -> list:
    """[(name, limit names, failures)] of a failure set's all_of groups. pai ui also gives other forms: a group or a
    failure of another form is left out."""
    if not isinstance(doc, dict):
        return []
    rules = doc.get("rules")
    raw = rules.get("all_of") if isinstance(rules, dict) else None
    fired: dict = {}
    for s in doc.get("scenes") if isinstance(doc.get("scenes"), list) else []:
        for f in s.get("failures") if isinstance(s, dict) and isinstance(s.get("failures"), list) else []:
            got = f.get("groups") if isinstance(f, dict) else None
            for g in dict.fromkeys(got if isinstance(got, list) else []):
                if isinstance(g, str):
                    fired[g] = fired.get(g, 0) + 1
    return [
        (
            g["name"],
            [m for m in g["limits"] if isinstance(m, str) and AL.METRIC_RE.fullmatch(m)],
            fired.get(g["name"], 0),
        )
        for g in (raw if isinstance(raw, list) else [])
        if isinstance(g, dict)
        and isinstance(g.get("name"), str)
        and AL.NAME_RE.fullmatch(g["name"])
        and isinstance(g.get("limits"), dict)
    ]


def lines(doc: dict) -> list:
    """The failure set as text (R-CONF: no metric value and no limit)."""
    c = doc["counts"]
    out = [
        f"{len(doc['scenes'])} scene(s) with a failure: {c['failures']} of {c['rollouts']} rollout(s) in "
        f"{c['read']} of {c['launches']} launch(es); rules: {doc['rules']['source']}, split: "
        + (doc["split"]["file"] if doc["split"]["checked"] else "none (training scenes not checked)"),
        f"  triggers: {', '.join(triggers(doc['rules'])) or 'none'}; context only (a contact that did not "
        f"trigger, a progress or obstacle rule after a rear contact, or a scoring cut off the logged path): "
        f"{c['context_only']} rollout(s)",
        f"  event times: {timed(doc)} of {c['failures']} failure(s) (the rollout's own video at the event, "
        "in failures.json)",
    ]
    out += [f"  all of {name} ({' and '.join(limits)}): {n} failure(s)" for name, limits, n in group_counts(doc)]
    for s in doc["scenes"]:
        rear = sum(map(rear_contact_only, s["failures"]))
        late = after_cut_names(s)
        out.append(
            f"  {s['key']}  {len(s['failures'])} failure(s): {', '.join(s['metrics'])}"
            + (f" ({rear} rear contact only, not at fault)" if rear else "")
            + (f"; not scored, after the scoring stopped: {', '.join(late)}" if late else "")
            + (f"; all of {', '.join(s['groups'])}" if s.get("groups") else "")
            + f"; {_training(s)}"
        )
    out += [
        f"  {x['scene']}  not evaluable: "
        + "; ".join(f"{', '.join(x[s])} ({s})" for s in ("NO_MAP", "NO_ACTORS") if x.get(s))
        for x in doc.get("not_evaluable") or []
    ]
    out += [
        f"  not read: {x['launch'] or 'a launch without a run ID'} ({x.get('reason') or x['status'] or 'no status'})"
        for x in doc["not_read"]
    ]
    return out


def after_cut_names(scene) -> list:
    """The event names after AlpaSim stopped scoring a failure of the scene: names only (R-CONF)."""
    names: set = set()
    for f in (scene.get("failures") or []) if isinstance(scene, dict) else []:
        ctx = f.get("context") if isinstance(f, dict) else None
        late = ctx.get("after_cut") if isinstance(ctx, dict) else None
        names |= {
            m for m in (late if isinstance(late, dict) else {}) if isinstance(m, str) and AL.METRIC_RE.fullmatch(m)
        }
    return sorted(names)


def timed(doc) -> int:
    """The failures with an event time (at_s): a count only (R-CONF)."""
    return sum(
        1
        for s in doc.get("scenes") or []
        if isinstance(s, dict)
        for f in s.get("failures") or []
        if isinstance(f, dict) and isinstance(f.get("at_s"), (int, float))
    )


def check_failures(doc) -> dict:
    """A failures.json as mine wrote it, else Refused."""
    scenes = doc.get("scenes") if isinstance(doc, dict) and doc.get("v") == FAILURES_V else None
    if not isinstance(scenes, list):
        raise Refused("not a failures.json of flywheel mine (v1)")
    for s in scenes:
        if not (
            isinstance(s, dict)
            and isinstance(s.get("scene"), str)
            and s.get("training") in (True, False, None)
            and isinstance(s.get("odd"), list)
            and isinstance(s.get("drivers"), list)
            and isinstance(s.get("metrics"), list)
        ):
            raise Refused("failures.json: a scene entry of another form")
        try:
            ok = AL.scene_key(s["scene"]) == s.get("key")
        except ValueError:
            ok = False
        if not ok or (s.get("uuid") is not None and not (isinstance(s["uuid"], str) and _UUID.fullmatch(s["uuid"]))):
            raise Refused("failures.json: a scene entry of another form")
    return doc


# --- review ----------------------------------------------------------------------------------------------------
def scene_word(text) -> str:
    """The scene key of a scene that the operator names (any form of alpasim_library.scene_key)."""
    if not isinstance(text, str) or _CTRL.search(text) or " " in text:
        raise Refused(f"{str(text)[:80]!r}: a scene of the failure set (its ID as mine printed it)")
    try:
        return AL.scene_key(text)
    except ValueError as e:
        raise Refused(str(e)) from None


def drop_word(text) -> tuple:
    """(scene key, reason) of SCENE:REASON. A scene can hold colons."""
    scene, _, reason = str(text).rpartition(":")
    if reason not in REASONS or not scene:
        raise Refused(f"--drop {str(text)[:80]!r}: SCENE:REASON with a reason of {', '.join(REASONS)}")
    return scene_word(scene), reason


def note_text(value) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > NOTE_MAX or _CTRL.search(value):
        raise Refused(f"--note: 1 to {NOTE_MAX} characters, no control characters")
    return value.strip()


@functools.cache
def _judge():
    """judge_check.py, loaded on use: the Outer loop's job loads this file without it."""
    return _load("_pai_fw_judge_check_mining", HERE / "judge_check.py")


def _seconds(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def label_file(body: bytes) -> list:
    """[(line number, label)] of a review's JSON-lines labels file. launch and rollout name the failure as failures.json
    does. A line with only those is not labelled and is left out."""
    if len(body) > LABEL_FILE_MAX:
        raise Refused(f"the labels file is larger than {LABEL_FILE_MAX >> 10} KB")
    J = _judge()
    c = J.contract()
    out = []
    for i, line in enumerate(body.decode("utf-8", "replace").splitlines(), 1):
        if not line.strip():
            continue
        where = f"the labels file, line {i}"
        try:
            row = json.loads(line)
        except ValueError:
            raise Refused(f"{where}: not JSON") from None
        if not isinstance(row, dict) or set(row) - set(LABEL_FIELDS) or not {"launch", "rollout"} <= set(row):
            raise Refused(f"{where}: an object with {', '.join(LABEL_FIELDS)} (launch and rollout name the failure)")
        if all(row.get(k) in (None, "") for k in LABEL_FIELDS[2:]):
            continue
        launch, rollout = row["launch"], row["rollout"]
        if not (
            isinstance(launch, str)
            and launch.startswith("alpasim/")
            and layout.RUN_ID_RE.fullmatch(launch.removeprefix("alpasim/"))
            and type(rollout) is int
            and rollout >= 0
        ):
            raise Refused(f"{where}: the launch (alpasim/<run-id>) and the rollout (its index) of a failure")
        try:
            got = J.check_answer(where, row.get("outcome"), row.get("mode"), row.get("fault"), c)
            text = note_text(row.get("note"))
        except J.Refused as e:
            raise Refused(str(e)) from None
        except Refused:
            raise Refused(f"{where}: note: 1 to {NOTE_MAX} characters, no control characters") from None
        t, rule = row.get("video_s"), row.get("trigger")
        if t is not None and not _seconds(t):
            raise Refused(f"{where}: video_s, the event's second in the rollout's video (0 or more)")
        if rule is not None and not (
            isinstance(rule, str) and (AL.METRIC_RE.fullmatch(rule) or AL.NAME_RE.fullmatch(rule))
        ):
            raise Refused(f"{where}: trigger: the name of a rule that fired on the rollout")
        out.append((i, {"launch": launch, "rollout": rollout, **got, "video_s": t, "note": text, "trigger": rule}))
    if len(out) > LABELS_MAX:
        raise Refused(f"more than {LABELS_MAX} labels in one review")
    return out


def review_labels(failures: dict, decided: dict, labels: list) -> list:
    """label_file's labels, checked against the failure set and decided ({scene key: None for a keep, else the reason}).
    A trigger names a rule that fired wrongly: on a rollout labelled pass or of a dropped scene."""
    where: dict = {}
    for s in failures["scenes"]:
        for f in s.get("failures") or []:
            if isinstance(f, dict):
                where.setdefault((f.get("launch"), f.get("rollout")), []).append((s["key"], f))
    out, seen = [], set()
    for i, lab in labels:
        at, ref = f"the labels file, line {i}", (lab["launch"], lab["rollout"])
        got = where.get(ref) or []
        if len(got) != 1:
            raise Refused(f"{at}: {lab['launch']} rollout {lab['rollout']} is not a failure of this failure set")
        if ref in seen:
            raise Refused(f"{at}: {lab['launch']} rollout {lab['rollout']}: labelled twice")
        seen.add(ref)
        key, f = got[0]
        end = f.get("video_len_s")
        if lab["video_s"] is not None and _seconds(end) and lab["video_s"] > end:
            raise Refused(f"{at}: video_s is after the end of the rollout's video")
        if lab["trigger"] is not None:
            fired = [m for m in f.get("metrics") or {} if isinstance(m, str)]
            fired += [g for g in f.get("groups") or [] if isinstance(g, str)]
            if lab["trigger"] not in fired:
                raise Refused(f"{at}: trigger: a rule that fired on this rollout ({', '.join(fired) or 'none'})")
            if lab["outcome"] != "pass" and decided.get(key) is None:
                raise Refused(f"{at}: trigger names a rule that fired wrongly: on a rollout labelled pass or of a drop")
        out.append({"key": key, **lab})
    return out


def labels_of(doc) -> dict:
    """{(scene key, launch, rollout): label} of a review.json, for generate and the policy export. A label of another
    form is left out."""
    out = {}
    for x in doc.get("labels") if isinstance(doc, dict) and isinstance(doc.get("labels"), list) else []:
        if not (
            isinstance(x, dict)
            and isinstance(x.get("key"), str)
            and isinstance(x.get("launch"), str)
            and type(x.get("rollout")) is int
            and x.get("outcome") in ("pass", "fail", "cannot-tell")
        ):
            continue
        label = {k: x.get(k) for k in LABEL_FIELDS[2:]}
        label["video_s"] = label["video_s"] if _seconds(label["video_s"]) else None
        out[(x["key"], x["launch"], x["rollout"])] = label
    return out


def review(failures: dict, keep: list, drop: list, note: str | None, labels: list = ()) -> dict:
    """The review of a failure set. An undecided training candidate blocks training: the human gate of the Inner loop.
    A rollout without a label keeps its scene's decision."""
    by = {s["key"]: s for s in failures["scenes"]}
    decided: dict = {}
    for text, reason in [(k, None) for k in keep] + list(drop):
        key = scene_word(text)
        if key not in by:
            raise Refused(f"{key}: not a scene of this failure set")
        if key in decided:
            raise Refused(f"{key}: decided twice")
        if reason is None and by[key]["training"] is False:
            raise Refused(f"{key}: held out ({(by[key].get('held_out') or ['the split'])[0]}): never a training scene")
        decided[key] = reason
    if not decided and not labels:
        raise Refused("name at least one scene with --keep or --drop, or label its rollouts with --labels FILE")
    if "other" in decided.values() and not note:
        raise Refused("the reason other needs --note TEXT")
    undecided = [k for k, s in by.items() if s["training"] is not False and k not in decided]
    return {
        "kept": [{"scene": by[k]["scene"], "key": k} for k, r in decided.items() if r is None],
        "dropped": [{"scene": by[k]["scene"], "key": k, "reason": r} for k, r in decided.items() if r is not None],
        "undecided": undecided,
        "held_out": [k for k, s in by.items() if s["training"] is False],
        "complete": not undecided,
        "split_checked": bool((failures.get("split") or {}).get("checked")),
        "note": note,
        "labels": review_labels(failures, decided, labels),
    }


def review_lines(doc: dict) -> list:
    """The review as text (R-CONF: never an outcome, a mode or an event time)."""
    out = [
        f"kept {len(doc['kept'])}, dropped {len(doc['dropped'])}, undecided {len(doc['undecided'])}, held out "
        f"{len(doc['held_out'])}" + ("" if doc["split_checked"] else " (no split: training scenes not checked)")
    ]
    out += [f"  keep {x['key']}" for x in doc["kept"]] + [f"  drop {x['key']}: {x['reason']}" for x in doc["dropped"]]
    out += [f"  undecided {k}" for k in doc["undecided"]]
    labels = doc.get("labels") or []
    if labels:
        out.append(
            f"labels {len(labels)} rollout(s) of {len({x['key'] for x in labels})} scene(s): "
            f"{sum(x['video_s'] is not None for x in labels)} with an event time, "
            f"{sum(x['trigger'] is not None for x in labels)} naming the rule that fired wrongly (the values stay in "
            "review.json)"
        )
    out.append(
        "complete: every training candidate is decided"
        if doc["complete"]
        else "not complete: the undecided scenes block training"
    )
    return out


# --- library skeleton ------------------------------------------------------------------------------------------
def odd_of_tags(tags) -> list:
    """ODD tags of a clip's tags.json (Stage 3b) in the library's vocabulary, unknown left out."""
    single, multi = AL.odd_vocabulary()
    tags = tags if isinstance(tags, dict) else {}
    out = [
        f"{k}={tags['tag_' + k]}"
        for k, vals in single.items()
        if tags.get("tag_" + k) in vals and tags["tag_" + k] != "unknown"
    ]
    for k, vals in multi.items():
        got = tags.get("tag_" + k)
        out += [f"{k}={v}" for v in dict.fromkeys(got if isinstance(got, list) else []) if v in vals]
    return out


def runnable(scene: str) -> str | None:
    """The scene as a library scenario names it (clipgt-… or nurec:<run-id>[:repackaged]), None for a split form that
    AlpaSim does not run (clip:<uuid>, datasets/<path>)."""
    key = AL.scene_key(scene)
    if key.startswith("nurec:"):
        return scene if scene.startswith("nurec:") else key
    return key if CLIPGT.fullmatch(key) else None


def _scenario_id(key: str, taken: set) -> str:
    base = re.sub(r"[^a-z0-9_-]+", "-", key.lower()).strip("-")[:56]
    base = base if base[:1].isalpha() else f"s-{base}"
    sid, n = base, 2
    while sid in taken:
        sid, n = f"{base}-{n}", n + 1
    taken.add(sid)
    return sid


def _driver(label: str) -> str:
    """The library's driver entry of a batch's driver label (scripts/alpasim_batch.py driver_entries)."""
    drv, gym = AL.driver_parts(label)
    cand = AL.candidate_of(label)
    if cand:
        return f"{{driver: {drv}, policy_candidate: {cand}}}"
    return f"{{driver: {drv}, alpagym_run: {gym}}}" if gym else drv


def skeleton(
    candidates: list, split: dict, *, name: str, source: str, cli: str, drivers=None, metrics=None, notes=()
) -> tuple:
    """(YAML text, notes) of a library with one scenario per candidate scene of the first candidate's held-out set.
    Any other scene is a note. Refused when none is left."""
    if not AL.NAME_RE.fullmatch(name):
        raise Refused(f"--name {name[:80]!r}: [a-z][a-z0-9_-]{{0,63}}")
    notes, rows, seen = list(notes), [], set()
    for c in candidates:
        key = AL.scene_key(c["scene"])
        if key in seen:
            continue
        seen.add(key)
        scene, got = runnable(c["scene"]), split["sets"].get(key)
        if scene is None:
            notes.append(f"{key}: not a scene that AlpaSim runs (clipgt-… or nurec:<run-id>): left out")
        elif got not in AL.HELD_OUT:
            notes.append(
                f"{key}: {'not in the split' if got is None else 'in the ' + got + ' set'}: a library "
                "evaluates on validation or gold scenes only: left out"
            )
        elif rows and got != rows[0]["set"]:
            notes.append(f"{key}: in the {got} set, the library's is {rows[0]['set']}: left out (one library per set)")
        else:
            rows.append({**c, "scene": scene, "key": key, "set": got})
    if not rows:
        raise Refused(
            f"no scene of {source} is in the validation or gold set of {split['file']}"
            + (f" ({'; '.join(notes)})" if notes else "")
        )
    q = json.dumps
    out = [
        f"# A scenario library skeleton from {source} ({cli} flywheel library new). Check each scenario, set the",
        "# rollouts and the gates (the limits here are placeholders: they are yours), raise version on every change,",
        f"# then plan it with {cli} launch alpasim-batch <this file>. split is relative to this file: save it next",
        f"# to {split['file']}. docs/nurec-alpasim-extras.md §4.",
        "library:",
        f"  name: {q(name)}",
        "  version: 1",
        f"  split: {q(split['file'])}",
        f"  set: {rows[0]['set']}",
        "defaults:",
        f"  drivers: [{', '.join(_driver(d) for d in (drivers or [DEFAULT_DRIVER]))}]",
        f"  rollouts: {ROLLOUTS}",
        "gates:",
    ]
    for m in metrics or ["collision_at_fault"]:
        out += [f"  - metric: {m}", "    max: 0"]
    out += [
        "# A relative gate against a baseline batch of this file (--baseline):",
        "# gate_policy:",
        "#   version: 1",
        "#   metrics:",
        "#     collision_at_fault: {stat: new_events}",
        "runs:",
    ]
    ids: set = set()
    for r in rows:
        if r.get("from"):
            out.append(f"  # {r['from']}")
        out += [f"  - id: {q(_scenario_id(r['key'], ids))}", f"    scenes: [{q(r['scene'])}]"]
        if r.get("uuid"):
            out.append(f"    uuid: {q(r['uuid'])}")
        elif CLIPGT.fullmatch(r["key"]):
            out.append("    # uuid: the artifact of the scene's row in clip_catalog.csv at ALPASIM_REF (none recorded)")
        out.append(f"    odd: [{', '.join(odd_tags(r.get('odd')))}]")
    return "\n".join(out) + "\n", notes


# --- training scenes of the improve loop -----------------------------------------------------------------------
def search_training(result: dict, split: dict) -> tuple:
    """(scene keys, notes) of a search's hits for training: in rank order, the runnable scenes of each hit's drive in
    the train set. Any other drive is a note."""
    by_drive: dict = {}
    for k, d in split["drives"].items():
        if runnable(k):
            by_drive.setdefault(d, []).append(k)
    out, notes, seen = [], [], set()
    hits = result.get("hits") if isinstance(result, dict) and isinstance(result.get("hits"), list) else []
    for rank, h in enumerate(hits, 1):
        key = h.get("id") if isinstance(h, dict) else None
        p = layout.parse_clip_file("datalake", key) if isinstance(key, str) else None
        if not p or p["kind"] != "mp4" or p["drive_id"] in seen:
            continue
        drive = p["drive_id"]
        seen.add(drive)
        got = split["sets"].get(by_drive[drive][0]) if drive in by_drive else None
        if got is None:
            notes.append(f"hit {rank}: drive {drive} has no NuRec or NVIDIA scene in {split['file']}: left out")
        elif got in AL.HELD_OUT:
            notes.append(f"hit {rank}: drive {drive} is in the {got} set: never a training scene")
        else:
            out += sorted(by_drive[drive])
    return out, notes


def training_scenes(keys) -> tuple:
    """({"SCENE_IDS": [...]} or {"NUREC_RUNS": [...]}, notes) of an improve loop's training scenes. One AlpaGym run
    takes one kind: a folder of NuRec scenes replaces AlpaSim's NVIDIA scene source. Refused with both kinds or none."""
    ids, runs, notes = [], [], []
    for k in dict.fromkeys(AL.scene_key(x) for x in keys):
        rid = k.removeprefix("nurec:") if k.startswith("nurec:") else None
        if CLIPGT.fullmatch(k):
            ids.append(k)
        elif rid and layout.RUN_ID_RE.fullmatch(rid):
            runs.append(rid)
        else:
            notes.append(
                f"{k}: AlpaGym trains on NVIDIA scenes (clipgt-…) and NuRec runs (nurec:<run-id>) only: left out"
            )
    if ids and runs:
        raise Refused(
            f"{len(ids)} NVIDIA and {len(runs)} NuRec scenes of your own: one AlpaGym run trains on one kind "
            "(its own scene folder replaces AlpaSim's NVIDIA scenes); keep one kind in the review or the split"
        )
    if not (ids or runs):
        raise Refused("no scene to train on" + (f" ({'; '.join(notes)})" if notes else ""))
    return ({"SCENE_IDS": ids} if ids else {"NUREC_RUNS": runs}), notes

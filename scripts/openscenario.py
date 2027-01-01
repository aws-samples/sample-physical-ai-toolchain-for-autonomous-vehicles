#!/usr/bin/env python3
"""openscenario.py — run an OpenSCENARIO XML scenario in an AlpaSim scene of your own (OPENSCENARIO). Standard
library, and defusedxml for the XML (map_check.parse_xml; `env` parses nothing and runs without it).

  check   <file.xosc> [--tracks Entity:track[,…]] [--env]
          checks of the file only (no scene, no esmini): size, DTD, accepted elements (the Subset of
          docs/design/openscenario.md), names, the Ego rules, the end time and the binding. --env also checks the
          environment variable rules (env_errors).
  env     only the environment variable rules (before the file is fetched)
  prepare <scene.usdz> <file.xosc> --tracks … --work <dir> [--start-us N]
          checks the scene, map, track and time rules, and writes resolved.xosc, map.xodr and prepare.json to <dir>
  apply   <scene.usdz> --work <dir> [--dry-run] [--esmini-ref <sha>]
          writes the trajectories of the bound tracks from esmini.csv / esmini.log in <dir> into the USDZ (this run's
          copy), and writes report.json
  Exit codes: 0 = PASS / 1 = refused (rule and location) / 2 = unreadable input
  A scene made from PhysicalAI-AV is confidential derived data: run prepare and apply on the desktop from /mnt/runs
  (do not copy it to other machines). The output lines hold only counts, times and distances, never coordinates
  (bin/run-gpu.sh streams the runner's log to the operator).
Usage: docs/openscenario.md. Design: docs/design/openscenario.md
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import re
import stat
import statistics
import sys
import zipfile
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_check  # noqa: E402  (in the same scripts/; the runner downloads both into /opt)
import scene_edit_usdz  # noqa: E402
from map_check import Element, Unreadable, sub_element  # noqa: E402

MAX_XOSC_BYTES = 1 << 20
MAX_CSV_BYTES = 64 << 20  # esmini.csv / esmini.log
NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
EGO = "Ego"
REV_MINORS = ("0", "1", "2", "3")  # esmini runs XML 1.0 to 1.3 (esmini README)
# The vehicle labels of AlpaSim 0fceec9 (runtime/alpasim_runtime/video_model/utils.py,
# trafficsim/alpasim_trafficsim/catk/obstacle_classes.py). _label normalises as utils.py does.
VEHICLE_LABELS = frozenset(
    {"auto", "automobile", "car", "passenger_car", "vehicle", "heavy_truck", "truck", "bus", "trailer", "other_vehicle"}
)
# Defaults of AlpaSim 0fceec9 (runtime.simulation_config in src/wizard/configs/base_config.yaml). A test checks them
CONTROL_TIMESTEP_US = 100_000
FORCE_GT_DURATION_US = 1_700_000
MIN_TRAFFIC_DURATION_US = 3_000_000
# Drivers whose wizard config sets another (control_timestep_us, force_gt_duration_us). run_alpasim.sh compares the
# step with the final wizard config, so a stale row cannot pass.
DRIVER_TIMING = {
    "vavam": (500_000, 3_000_000),
    "alpamayo2_edge": (CONTROL_TIMESTEP_US, 2_400_000),
    "alpamayo2_edge_1cam": (CONTROL_TIMESTEP_US, 2_400_000),
    "a2e_robotics_1cam": (CONTROL_TIMESTEP_US, 4_000_000),
}
# Values of this conversion only
YAW_TOLERANCE_DEG = 20.0  # max median difference of track heading and travel direction (the x axis points forward)
YAW_MIN_SPEED_MPS = 2.0  # at low speed the direction is unclear
GROUND_GAP_WARN_M = 0.3  # warn at this gap between the map height and the logged ground
SHAPES = ("step", "linear", "sinusoidal")  # dynamicsShape (cubic is refused)
# Hydra keys that WIZ_EXTRA cannot set with OPENSCENARIO (fnmatch patterns, no leading + / ++ / ~). WIZ_EXTRA comes
# last, so each would silently run a rollout that differs from the conversion.
WIZ_EXTRA_REFUSED = (
    "*start_time_offset_us",
    "trafficsim*",
    "runtime.endpoints",
    "runtime.endpoints.trafficsim*",
    "runtime",
    "runtime.simulation_config",
    "runtime.simulation_config.n_sim_steps",
    "runtime.simulation_config.control_timestep_us",
    "runtime.simulation_config.force_gt_duration_us",
    "runtime.simulation_config.min_traffic_duration_us",
    "runtime.simulation_config.physics_update_mode",
    "runtime.simulation_config.vehicle",
    "runtime.simulation_config.vehicle.*",
    "runtime.simulation_config.excluded_object_ids",
    "runtime.smooth_trajectories",
    "scenes",
    "scenes.*",
)
START_RE = re.compile(r"0|[1-9][0-9]{0,9}")
PAIR_RE = re.compile(r"([A-Za-z0-9_.-]{1,64}):([A-Za-z0-9_.-]{1,64})")
URI_RE = r"s3://{bucket}/datasets/[A-Za-z0-9._/-]+\.xosc"
BUCKET_RE = r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]"

# Accepted elements (parent -> child tags). Only the children of PrivateAction differ between Init and Story.
CHILDREN: dict[str, set[str]] = {
    "OpenSCENARIO": {
        "FileHeader",
        "ParameterDeclarations",
        "CatalogLocations",
        "RoadNetwork",
        "Entities",
        "Storyboard",
    },
    "ParameterDeclarations": {"ParameterDeclaration"},
    "CatalogLocations": set(),  # only the empty element that the 1.0 schema requires (catalogs are refused)
    "RoadNetwork": {"LogicFile", "SceneGraphFile"},
    "Entities": {"ScenarioObject"},
    "ScenarioObject": {"Vehicle"},
    "Vehicle": {"ParameterDeclarations", "BoundingBox", "Performance", "Axles", "Properties"},
    "BoundingBox": {"Center", "Dimensions"},
    "Axles": {"FrontAxle", "RearAxle", "AdditionalAxle"},
    "Properties": {"Property"},
    "Storyboard": {"Init", "Story", "StopTrigger"},
    "Init": {"Actions"},
    "Actions": {"Private"},
    "Private": {"PrivateAction"},
    "TeleportAction": {"Position"},
    "Position": {"RelativeLanePosition"},
    "LongitudinalAction": {"SpeedAction"},
    "SpeedAction": {"SpeedActionDynamics", "SpeedActionTarget"},
    "SpeedActionTarget": {"AbsoluteTargetSpeed", "RelativeTargetSpeed"},
    "LateralAction": {"LaneChangeAction"},
    "LaneChangeAction": {"LaneChangeActionDynamics", "LaneChangeTarget"},
    "LaneChangeTarget": {"RelativeTargetLane"},
    "Story": {"ParameterDeclarations", "Act"},
    "Act": {"ManeuverGroup", "StartTrigger", "StopTrigger"},
    "ManeuverGroup": {"Actors", "Maneuver"},
    "Actors": {"EntityRef"},
    "Maneuver": {"ParameterDeclarations", "Event"},
    "Event": {"Action", "StartTrigger"},
    "Action": {"PrivateAction"},
    "StartTrigger": {"ConditionGroup"},
    "StopTrigger": {"ConditionGroup"},
    "ConditionGroup": {"Condition"},
    "Condition": {"ByValueCondition", "ByEntityCondition"},
    "ByValueCondition": {"SimulationTimeCondition", "StoryboardElementStateCondition"},
    "ByEntityCondition": {"TriggeringEntities", "EntityCondition"},
    "TriggeringEntities": {"EntityRef"},
    "EntityCondition": {"RelativeDistanceCondition"},
}
PRIVATE_ACTIONS = {"init": {"TeleportAction", "LongitudinalAction"}, "story": {"LongitudinalAction", "LateralAction"}}
# storyboardElementType of StoryboardElementStateCondition -> the element tag
ELEMENT_TYPES = {
    "story": "Story",
    "act": "Act",
    "maneuverGroup": "ManeuverGroup",
    "maneuver": "Maneuver",
    "event": "Event",
    "action": "Action",
}


class Refused(Exception):
    """The file breaks a rule (exit code 1). fails = [(rule, text)]"""

    def __init__(self, fails: list[tuple[str, str]]):
        super().__init__(fails)
        self.fails = fails


# --- Checks of the file (no scene) -------------------------------------------------------------------------------
def _walk(el: Element, path: str, ctx: str, paths: dict, fails: list) -> None:
    """Refuse children outside the allowlist, and record the location of each accepted element
    (/OpenSCENARIO/…/Private[2]/…) in paths."""
    paths[el] = path
    allowed = PRIVATE_ACTIONS[ctx] if el.tag == "PrivateAction" else CHILDREN.get(el.tag, set())
    total, seen = Counter(c.tag for c in el), Counter()
    for c in el:
        seen[c.tag] += 1
        p = f"{path}/{c.tag}" + (f"[{seen[c.tag]}]" if total[c.tag] > 1 else "")
        if c.tag not in allowed:
            fails.append(
                ("SUBSET", f"<{c.tag}> at {p} is outside the accepted subset (docs/design/openscenario.md, Subset)")
            )
            continue
        _walk(c, p, "story" if c.tag == "Story" else ctx, paths, fails)


def _literal(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _value(v: str | None, params: dict) -> float | None:
    """A number, or the value of a $Param declared as a number at the top level (expressions ${…} are not read here)."""
    if v is not None and v.startswith("$") and NAME_RE.fullmatch(v[1:]):
        return _literal(params.get(v[1:]))
    return _literal(v)


def _semantics(root: Element, paths: dict, fails: list) -> dict:
    where = lambda el: paths.get(el, f"<{el.tag}>")  # noqa: E731
    header = root.findall("FileHeader")
    if len(header) != 1 or header[0].get("revMajor") != "1" or header[0].get("revMinor") not in REV_MINORS:
        got = [f"{h.get('revMajor')}.{h.get('revMinor')}" for h in header]
        fails.append(
            (
                "HEADER",
                f"/OpenSCENARIO/FileHeader: one FileHeader with revMajor 1 and revMinor 0-3 (esmini runs "
                f"OpenSCENARIO XML 1.0-1.3), got {got or 'none'}",
            )
        )
    for el in root.iter():
        name = el.get("name")
        if name is not None and not NAME_RE.fullmatch(name):
            fails.append(("NAME", f"{where(el)}: name {name!r} must match [A-Za-z0-9_.-]{{1,64}} (no parameters)"))
        for k in ("entityRef", "storyboardElementRef"):
            ref = el.get(k)
            if ref == "$owner":
                fails.append(
                    ("NAME", f'{where(el)}: {k}="$owner" (esmini\'s owner reference) is refused: name the entity')
                )
            elif ref is not None and not NAME_RE.fullmatch(ref):
                fails.append(("NAME", f"{where(el)}: {k} {ref!r} must be a name, not a parameter or expression"))
    elements = [el for tag in ELEMENT_TYPES.values() for el in root.iter(tag)]
    dup = sorted(n for n, c in Counter(el.get("name") for el in elements).items() if n is not None and c > 1)
    if dup:
        fails.append(
            (
                "NAME",
                f"storyboard element name(s) {dup} used more than once: Event, Action, Maneuver, "
                "ManeuverGroup, Act and Story names are unique (the esmini log names them)",
            )
        )
    params = {p.get("name"): p.get("value") for p in root.findall("ParameterDeclarations/ParameterDeclaration")}
    objs = root.findall("Entities/ScenarioObject")
    names = [o.get("name") for o in objs]
    if names.count(EGO) != 1:
        fails.append(
            (
                "ENTITY",
                f"/OpenSCENARIO/Entities: exactly one ScenarioObject named {EGO} (the driver under test), "
                f"got {names.count(EGO)}",
            )
        )
    for o in objs:
        if o.find("Vehicle") is None:
            fails.append(("ENTITY", f"{where(o)}: every ScenarioObject is a <Vehicle>"))
    dup = sorted(n for n, c in Counter(names).items() if c > 1 and n is not None)
    if dup:
        fails.append(("ENTITY", f"/OpenSCENARIO/Entities: entity name(s) {dup} used more than once"))
    agents = [n for n in dict.fromkeys(names) if n != EGO and n is not None]
    if not agents:
        fails.append(("ENTITY", "/OpenSCENARIO/Entities: no entity besides Ego: the file scripts nothing"))
    for el in root.iter():
        ref = el.get("entityRef")
        if ref is not None and NAME_RE.fullmatch(ref) and ref not in names:
            fails.append(("ENTITY", f"{where(el)}: entityRef {ref!r} is not a declared entity"))
    ego_msg = (
        "the file may not script Ego (the driver under test drives it; set the rollout start with "
        "START_OFFSET_US= or the batch's start_us:)"
    )
    teleports = Counter()
    for priv in root.findall("Storyboard/Init/Actions/Private"):
        ref = priv.get("entityRef")
        if ref == EGO:
            fails.append(("EGO_ACTION", f"{where(priv)}: {ego_msg}"))
            continue
        for tp in priv.iter("TeleportAction"):
            teleports[ref] += 1
            rlp = tp.find("Position/RelativeLanePosition")
            if rlp is None or rlp.get("entityRef") != EGO:
                fails.append(("INIT", f"{where(tp)}: an agent starts at a <RelativeLanePosition> to {EGO}"))
        for sa in priv.iter("SpeedAction"):
            dyn = sa.find("SpeedActionDynamics")
            if dyn is None or dyn.get("dynamicsShape") != "step":
                fails.append(("INIT", f'{where(sa)}: an agent\'s initial speed is a step (dynamicsShape="step")'))
            rel = sa.find("SpeedActionTarget/RelativeTargetSpeed")
            if rel is not None and rel.get("entityRef") != EGO:
                fails.append(
                    ("INIT", f"{where(rel)}: an initial RelativeTargetSpeed is relative to {EGO} (its logged speed)")
                )
    for a in agents:
        if teleports[a] != 1:
            fails.append(
                (
                    "INIT",
                    f"agent {a}: exactly one Init <TeleportAction> to a RelativeLanePosition to {EGO}, got "
                    f"{teleports[a]}",
                )
            )
    for actors in root.iter("Actors"):
        if actors.get("selectTriggeringEntities", "false").lower() not in ("false", "0"):
            fails.append(("ACTION", f'{where(actors)}: selectTriggeringEntities="true" is outside the accepted subset'))
        if any(e.get("entityRef") == EGO for e in actors.findall("EntityRef")):
            fails.append(("EGO_ACTION", f"{where(actors)}: {ego_msg}"))
    for tag in ("SpeedActionDynamics", "LaneChangeActionDynamics"):
        for dyn in root.iter(tag):
            if "followingMode" in dyn.attrib:
                fails.append(("ACTION", f"{where(dyn)}: followingMode is outside the accepted subset"))
            if dyn.get("dynamicsShape") not in SHAPES:
                fails.append(
                    (
                        "ACTION",
                        f"{where(dyn)}: dynamicsShape {dyn.get('dynamicsShape')!r} (accepted: {', '.join(SHAPES)})",
                    )
                )
    for rdc in root.iter("RelativeDistanceCondition"):
        if rdc.get("coordinateSystem", "entity") not in ("entity", "road"):
            fails.append(
                (
                    "CONDITION",
                    f"{where(rdc)}: coordinateSystem {rdc.get('coordinateSystem')!r} (accepted: "
                    "entity, road; esmini reads lane as road)",
                )
            )
    by_type = {t: {el.get("name") for el in root.iter(tag)} for t, tag in ELEMENT_TYPES.items()}
    for c in root.iter("StoryboardElementStateCondition"):
        t, ref = c.get("storyboardElementType"), c.get("storyboardElementRef")
        if ref not in by_type.get(t, set()):
            fails.append(("CONDITION", f"{where(c)}: no {t} named {ref!r} in the storyboard"))
    st = root.find("Storyboard/StopTrigger")
    conds = st.findall("ConditionGroup/Condition") if st is not None else []
    stc = conds[0].find("ByValueCondition/SimulationTimeCondition") if len(conds) == 1 else None
    length = None
    if (
        stc is None
        or len(st.findall("ConditionGroup")) != 1
        or stc.get("rule") not in ("greaterThan", "greaterOrEqual")
        or _literal(conds[0].get("delay", 0)) != 0
    ):
        fails.append(
            (
                "STOP_TRIGGER",
                "/OpenSCENARIO/Storyboard/StopTrigger: exactly one condition, a "
                "SimulationTimeCondition with rule greaterThan and no delay (it is the scenario's length)",
            )
        )
    else:
        length = _value(stc.get("value"), params)
        if length is None or length <= 0:
            fails.append(
                (
                    "STOP_TRIGGER",
                    f"{where(stc)}: value {stc.get('value')!r} must be a positive number or a "
                    "$Parameter declared with one",
                )
            )
    return {"T_s": length, "agents": agents, "events": [e.get("name") for e in root.iter("Event")], "stop": stc}


def parse(data: bytes) -> tuple[Element | None, list, dict]:
    """-> (element tree, FAILs, locations).

    A file that is too large or has a DTD is refused before parsing (map_check.parse_xml, defusedxml, refuses a DTD
    too).
    """
    if len(data) > MAX_XOSC_BYTES:
        return None, [("SIZE", f"the file has more than MAX_XOSC_BYTES ({MAX_XOSC_BYTES}) bytes")], {}
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise Unreadable(f"the file is not UTF-8 ({e})")
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        return None, [("DTD", "the file has a DTD (<!DOCTYPE / <!ENTITY): refused before parsing")], {}
    root = map_check.parse_xml(text, "the file")
    fails: list = []
    paths: dict = {}
    if root.tag != "OpenSCENARIO":
        return None, [("SUBSET", f"the root element is <{root.tag}>, not <OpenSCENARIO>")], {}
    _walk(root, "/OpenSCENARIO", "init", paths, fails)
    return root, fails, paths


def binding(text: str, agents: list[str]) -> tuple[dict, list]:
    """OPENSCENARIO_TRACKS="Lead:4,Cutter:7" -> ({entity: track}, FAILs).

    Each entity other than Ego must be bound once, and each track once.
    """
    pairs, fails = [], []
    for item in [x.strip() for x in (text or "").split(",") if x.strip()]:
        m = PAIR_RE.fullmatch(item)
        if m is None:
            fails.append(("BINDING", f"OPENSCENARIO_TRACKS: {item!r} is not Entity:track ([A-Za-z0-9_.-])"))
        else:
            pairs.append((m.group(1), m.group(2)))
    for kind, values in (("entity", [e for e, _ in pairs]), ("track", [t for _, t in pairs])):
        dup = sorted(v for v, c in Counter(values).items() if c > 1)
        if dup:
            fails.append(("BINDING", f"OPENSCENARIO_TRACKS binds {kind}(s) {dup} more than once"))
    bound = {e for e, _ in pairs}
    other = sorted(bound - set(agents))
    if other:
        fails.append(
            (
                "BINDING",
                f"OPENSCENARIO_TRACKS names {other}, not agents of the file (Ego is the driver; agents: {agents})",
            )
        )
    missing = [a for a in agents if a not in bound]
    if missing:
        fails.append(
            (
                "BINDING",
                f"OPENSCENARIO_TRACKS does not bind {missing} (every entity besides Ego is a track of the scene)",
            )
        )
    return dict(pairs), fails


def check(data: bytes, tracks: str | None = None) -> tuple[list, dict]:
    """Check the file (and the binding) -> (FAILs, summary). Raises Unreadable if the file cannot be read."""
    root, fails, paths = parse(data)
    if root is None:
        return fails, {}
    info = _semantics(root, paths, fails)
    info["root"] = root
    if tracks is not None:
        info["binding"], more = binding(tracks, info["agents"])
        fails += more
    return fails, info


def _hydra_key(override: str) -> str:
    """The Hydra key of a wizard override, without a leading + / ++ / ~, the = value and the @ package.

    Same as alpasim_batch._hydra_key.
    """
    return re.split(r"[=@ ]", override.lstrip("+~ "), maxsplit=1)[0]


def env_errors(env: dict) -> list[str]:
    """The launch rules of OPENSCENARIO (bin/run-gpu.sh, scripts/alpasim_batch.py and the runner use this function).

    An empty list = OK.
    """
    osc, tracks = env.get("OPENSCENARIO") or "", env.get("OPENSCENARIO_TRACKS") or ""
    if not osc and not tracks:
        return []
    errs = []
    if not osc or not tracks:
        errs.append("OPENSCENARIO and OPENSCENARIO_TRACKS go together (the file and its Entity:track binding)")
    bucket = env.get("BUCKET") or ""
    if osc and (not re.fullmatch(URI_RE.format(bucket=re.escape(bucket) if bucket else BUCKET_RE), osc) or ".." in osc):
        errs.append(
            f"OPENSCENARIO must be an .xosc under s3://{bucket or '<artifacts-bucket>'}/datasets/ ([A-Za-z0-9._/-], "
            "no '..'): only the operator writes there"
        )
    pairs = [x.strip() for x in tracks.split(",") if x.strip()]
    if tracks and not all(PAIR_RE.fullmatch(p) for p in pairs):
        errs.append(f"OPENSCENARIO_TRACKS={tracks!r} must be Entity:track[,Entity:track] ([A-Za-z0-9_.-])")
    if env.get("SCENE_IDS") or env.get("SUITE"):
        errs.append(
            "OPENSCENARIO needs a scene of your own: the wizard downloads NVIDIA scenes (SCENE_IDS, SUITE), so "
            "their tracks cannot be rewritten"
        )
    elif not (env.get("SCENE_USDZ") or env.get("NUREC_RUN")):
        errs.append(
            "OPENSCENARIO needs a scene of your own with a map (NUREC_RUN= or SCENE_USDZ=, and SCENE_MAP= or "
            "map.xodr in the USDZ)"
        )
    if (env.get("TRAFFIC") or "replay") != "replay":
        errs.append(
            "OPENSCENARIO needs TRAFFIC=replay: CATK and track_idm would change the scripted agents after the force-GT "
            "window"
        )
    if (env.get("EGO") or "closed") != "closed":
        errs.append("OPENSCENARIO needs EGO=closed: the scenario tests the driver in closed loop")
    if (env.get("RENDERER") or "nurec") != "nurec":
        errs.append("OPENSCENARIO needs RENDERER=nurec: the rewritten tracks are drawn by NuRec")
    for x in (env.get("WIZ_EXTRA") or "").split(";"):
        if x.strip() and any(fnmatch.fnmatchcase(_hydra_key(x), pat) for pat in WIZ_EXTRA_REFUSED):
            errs.append(
                f"WIZ_EXTRA {x.strip()!r}: OPENSCENARIO fixes the start, length, traffic, physics, vehicle box, "
                "tracks and scene the conversion used (set the start with START_OFFSET_US=)"
            )
    start = env.get("START_OFFSET_US") or ""
    if start and not START_RE.fullmatch(start):
        errs.append(f"START_OFFSET_US must be us after the first rig pose, 0 or a positive integer (got {start!r})")
    excluded = {x.strip() for x in (env.get("EXCLUDE_OBJECTS") or "").split(",") if x.strip()}
    both = sorted({p.split(":", 1)[1] for p in pairs if ":" in p} & excluded)
    if both:
        errs.append(f"track(s) {both} are bound in OPENSCENARIO_TRACKS and removed by EXCLUDE_OBJECTS")
    return errs


# --- Scene, map and time (prepare) ---------------------------------------------------------------------------
def _yaw_of_matrix(m) -> float:
    return math.atan2(m[1][0], m[0][0])


def _yaw_of_quat(p) -> float:
    qx, qy, qz, qw = p[3:7]
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def _rig_samples(rig: dict) -> list[tuple]:
    """(t, x, y, z, yaw) of the rig. Call it after map_check.read_scene has checked the 4x4 matrices and the increasing
    times."""
    return [
        (int(t), float(m[0][3]), float(m[1][3]), float(m[2][3]), _yaw_of_matrix(m))
        for t, m in zip(rig["T_rig_world_timestamps_us"], rig["T_rig_worlds"])
    ]


def _at(samples: list[tuple], t: int) -> tuple:
    """The pose at time t (linear interpolation of the samples before and after; the heading turns the short way)."""
    after = next(i for i, s in enumerate(samples) if s[0] >= t)
    b = samples[after]
    if b[0] == t or after == 0:
        return (t, *b[1:])
    a = samples[after - 1]
    f = (t - a[0]) / (b[0] - a[0])
    yaw = a[4] + map_check.wrap(b[4] - a[4]) * f
    return (t, *(a[k] + (b[k] - a[k]) * f for k in (1, 2, 3)), yaw)


def _speed_at(samples: list[tuple], t: int) -> float:
    """The horizontal speed (m/s) between the two samples around time t."""
    i = max(1, next((i for i, s in enumerate(samples) if s[0] > t), len(samples) - 1))
    a, b = samples[i - 1], samples[i]
    return math.hypot(b[1] - a[1], b[2] - a[2]) / ((b[0] - a[0]) / 1e6)


def _label(v) -> str:
    return re.sub(r"[\s/-]+", "_", str(v).strip().lower()).strip("_")


def _vec3(v) -> bool:
    return (
        isinstance(v, list)
        and len(v) == 3
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)
    )


def _tracks(z: zipfile.ZipFile) -> tuple[str | None, dict]:
    name = next((n for n in z.namelist() if n.endswith("sequence_tracks.json")), None)
    return name, (json.loads(z.read(name)) if name else {})


def _track_index(seq: dict) -> dict[str, tuple[str, int]]:
    """track ID -> (sequence, index)"""
    return {
        str(tid): (key, i)
        for key, s in seq.items()
        for i, tid in enumerate(s.get("tracks_data", {}).get("tracks_id", []))
    }


def _heading_check(ts: list, poses: list) -> float | None:
    """The median difference of heading and travel direction (degrees) over the intervals faster than
    YAW_MIN_SPEED_MPS; None without one. The median: a real track has single poses with a wrong yaw."""
    errs = []
    for i in range(len(ts) - 1):
        dt = (ts[i + 1] - ts[i]) / 1e6
        dx, dy = poses[i + 1][0] - poses[i][0], poses[i + 1][1] - poses[i][1]
        if dt <= 0 or math.hypot(dx, dy) / dt <= YAW_MIN_SPEED_MPS:
            continue
        errs.append(abs(math.degrees(map_check.wrap(_yaw_of_quat(poses[i]) - math.atan2(dy, dx)))))
    return statistics.median(errs) if errs else None


def _track_fails(entity: str, tid: str, row: dict | None, seq: dict, where: tuple | None) -> list:
    tag = f"{entity}:{tid}"
    if row is None or not row["in_tracks"] or where is None:
        return [
            (
                "TRACK",
                f"{tag}: track {tid} is not in sequence_tracks.json (python3 -I scripts/scene_edit_usdz.py "
                "assets <usdz> lists the tracks)",
            )
        ]
    fails = []
    if "CONTROLLABLE" not in row["flags"]:
        fails.append(("TRACK", f"{tag}: track {tid} is not CONTROLLABLE: AlpaSim treats it as static"))
    if row["static"]:
        fails.append(
            (
                "TRACK",
                f"{tag}: track {tid} moves {row['displacement_m']} m (< STATIC_DISPLACEMENT_M "
                f"{scene_edit_usdz.STATIC_DISPLACEMENT_M:g} m): the check refuses a static track",
            )
        )
    if _label(row["label"]) not in VEHICLE_LABELS:
        fails.append(
            ("TRACK", f"{tag}: track {tid} is labelled {row['label']!r}, not a vehicle ({sorted(VEHICLE_LABELS)})")
        )
    key, i = where
    td, dims = seq[key]["tracks_data"], seq[key]["cuboidtracks_data"]["cuboids_dims"][i]
    if not _vec3(dims) or min(dims) <= 0:
        fails.append(("TRACK", f"{tag}: track {tid} has no positive cuboids_dims"))
    ts, poses = td["tracks_timestamps_us"][i], td["tracks_poses"][i]
    off = _heading_check(ts, poses)
    if off is None:
        fails.append(
            (
                "TRACK",
                f"{tag}: track {tid} never moves faster than {YAW_MIN_SPEED_MPS:g} m/s: its heading "
                "cannot be checked against its travel",
            )
        )
    elif off > YAW_TOLERANCE_DEG:
        fails.append(
            (
                "TRACK",
                f"{tag}: track {tid}'s heading is {off:.0f} deg off its direction of travel (the median, > "
                f"{YAW_TOLERANCE_DEG:g} deg): its x axis does not point forward",
            )
        )
    return fails


def _fmt(v: float, digits: int = 4) -> str:
    return f"{v:.{digits}f}".rstrip("0").rstrip(".") or "0"


def _set_box(vehicle: Element, center: tuple, dims: list) -> None:
    """Replace the BoundingBox of a Vehicle (center from the reference point; length / width / height =
    cuboids_dims[0/1/2])."""
    bb = vehicle.find("BoundingBox")
    if bb is None:
        bb = vehicle.makeelement("BoundingBox", {})
        vehicle.insert(1 if len(vehicle) and vehicle[0].tag == "ParameterDeclarations" else 0, bb)
    for c in list(bb):
        bb.remove(c)
    sub_element(bb, "Center", {k: _fmt(v) for k, v in zip("xyz", center)})
    sub_element(bb, "Dimensions", {"width": _fmt(dims[1]), "length": _fmt(dims[0]), "height": _fmt(dims[2])})


def _world(parent: Element, x: float, y: float, h: float) -> Element:
    """A new last child <Position><WorldPosition …/></Position> of parent."""
    pos = sub_element(parent, "Position")
    sub_element(pos, "WorldPosition", {"x": _fmt(x), "y": _fmt(y), "h": _fmt(h, 6)})
    return pos


def _indent(el: Element, level: int = 0, space: str = "  ") -> None:
    """ElementTree's indent(): every child on its own line, `space` once per level. Only empty or whitespace text and
    tails change."""
    if not len(el):
        return
    inner = "\n" + space * (level + 1)
    if not (el.text or "").strip():
        el.text = inner
    for child in el:
        _indent(child, level + 1, space)
        if not (child.tail or "").strip():
            child.tail = inner
    if not child.tail.strip():
        child.tail = "\n" + space * level


def resolve(
    root: Element, stop: Element, dims: dict, rig_bbox: dict, path: list[tuple], t0: int, stop_s: float
) -> bytes:
    """resolved.xosc: the map is the scene's map.xodr, the boxes are the track cuboids and rig_bbox, Ego follows the
    logged trajectory (first in Init), and the end is T + 2 control steps.

    esmini starts the Init actions in file order: the Ego speed is set first, and the relative speeds of the agents
    read it.
    """
    rn = root.find("RoadNetwork")
    if rn is None:
        rn = root.makeelement("RoadNetwork", {})
        root.insert(list(root).index(root.find("Entities")), rn)
    for c in list(rn):
        rn.remove(c)
    sub_element(rn, "LogicFile", {"filepath": "map.xodr"})
    for so in root.findall("Entities/ScenarioObject"):
        name, vehicle = so.get("name"), so.find("Vehicle")
        if name == EGO:
            _set_box(vehicle, tuple(rig_bbox["centroid"]), rig_bbox["dim"])
        else:
            d = dims[name]
            _set_box(vehicle, (0.0, 0.0, d[2] / 2), d)
    actions = root.find("Storyboard/Init/Actions")
    ego = root.makeelement("Private", {"entityRef": EGO})
    tp = sub_element(sub_element(ego, "PrivateAction"), "TeleportAction")
    _world(tp, *path[0][1:3], path[0][4])
    fta = sub_element(sub_element(sub_element(ego, "PrivateAction"), "RoutingAction"), "FollowTrajectoryAction")
    poly = sub_element(
        sub_element(sub_element(fta, "Trajectory", {"name": "EgoLog", "closed": "false"}), "Shape"), "Polyline"
    )
    for t, x, y, _z, yaw in path:
        _world(sub_element(poly, "Vertex", {"time": _fmt((t - t0) / 1e6, 6)}), x, y, yaw)
    sub_element(
        sub_element(fta, "TimeReference"), "Timing", {"domainAbsoluteRelative": "absolute", "scale": "1", "offset": "0"}
    )
    sub_element(fta, "TrajectoryFollowingMode", {"followingMode": "position"})
    actions.insert(0, ego)
    stop.set("value", _fmt(stop_s, 6))
    _indent(root)
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + map_check.xml_bytes(root, encoding="utf-8") + b"\n"


def _write_json(path: str, doc: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")


def prepare(usdz: str, xosc: bytes, tracks: str, start_us: int | None, work: str, driver: str = "") -> dict:
    """Write resolved.xosc, map.xodr and prepare.json to work, from the scene (this run's copy) and the file.

    If a rule fails, raise Refused (prepare.json keeps the details of the map check).
    """
    fails, info = check(xosc, tracks)
    if fails:
        raise Refused(fails)
    step_us, force_gt_us = DRIVER_TIMING.get(driver, (CONTROL_TIMESTEP_US, FORCE_GT_DURATION_US))
    scene = map_check.read_scene(usdz)
    if "map.xodr" not in scene["names"]:
        raise Refused(
            [
                (
                    "MAP",
                    "the scene has no map.xodr: the agents are placed on the scene's OpenDRIVE map "
                    "(SCENE_MAP=s3://<artifacts-bucket>/datasets/…/map.xodr)",
                )
            ]
        )
    with zipfile.ZipFile(usdz) as z:
        xodr = z.read("map.xodr")
        _, seq = _tracks(z)
    start = map_check.default_start_us(scene["meta"]) if start_us is None else start_us
    mfails, mwarns, mlines = map_check.check(usdz, xodr, start)
    mwarns = [w for w in mwarns if w[0] != "MAP_XODR"]  # here the map is in the scene
    os.makedirs(work, exist_ok=True)
    record: dict = {
        "tool": "scripts/openscenario.py",
        "start_us": start,
        "map_check": {"fails": mfails, "warnings": mwarns, "lines": mlines},
    }
    # A map rule's text can hold pose coordinates: print only the rule name. prepare.json holds the details.
    fails = [
        (
            "MAP_CHECK",
            f"the scene's map.xodr fails map_check.py {rule} (the pose is in prepare.json; `map check` on the desktop)",
        )
        for rule, _ in mfails
    ]
    map_root = map_check.parse_xml(xodr.decode("utf-8"), "the map")  # after map_check has checked DTD, UTF-8 and XML
    borders = sorted(
        {
            f"road {r.get('id')} lane {ln.get('id')}"
            for r in map_root.iter("road")
            for ln in r.iter("lane")
            if ln.find("border") is not None
        }
    )
    if borders:
        fails.append(
            (
                "BORDER",
                f"{len(borders)} lane(s) defined by <border> ({', '.join(borders[:5])}): this sample "
                "takes only lanes defined by <width>",
            )
        )
    rig = scene["rig"]
    bbox = rig.get("rig_bbox")
    if not isinstance(bbox, dict) or not all(_vec3(bbox.get(k)) for k in ("centroid", "dim", "rot")):
        fails.append(
            (
                "RIG_BBOX",
                "the rig trajectory has no rig_bbox (centroid, dim, rot): esmini's Ego box and the "
                "ground under the agents come from it",
            )
        )
        bbox = None
    elif any(abs(r) >= 1e-4 for r in bbox["rot"]):
        fails.append(("RIG_BBOX", "rig_bbox is rotated: the check takes an unrotated rig_bbox only"))
    samples = _rig_samples(rig)
    t_first, t_last = samples[0][0], samples[-1][0]
    t0 = t_first + start
    T_us = round(info["T_s"] * 1e6)
    n_sim_steps = T_us // step_us
    end_us = t0 + T_us + 2 * step_us
    if start < 0 or t0 < step_us:
        fails.append(
            (
                "START",
                f"the rollout starts at {t0} us, less than one control step ({step_us} us) "
                "or before the first rig pose: raise START_OFFSET_US",
            )
        )
    if n_sim_steps * step_us < MIN_TRAFFIC_DURATION_US:
        fails.append(
            (
                "DURATION",
                f"the scenario lasts {info['T_s']:g} s, {n_sim_steps} control steps: shorter than "
                f"min_traffic_duration_us ({MIN_TRAFFIC_DURATION_US / 1e6:g} s)",
            )
        )
    if end_us > t_last:
        fails.append(
            (
                "RECORDING",
                f"the scenario runs from {start / 1e6:g} s to {(end_us - t_first) / 1e6:g} s of the "
                f"recording (its length plus two control steps), which ends at {(t_last - t_first) / 1e6:g} s",
            )
        )
    cams = rig.get("cameras_frame_timestamps_us")
    render = []
    if not isinstance(cams, dict) or not cams:
        fails.append(("CAMERA", "the rig trajectory has no cameras_frame_timestamps_us"))
    else:
        for cam, frames in sorted(cams.items()):
            first = next((f for f in frames if isinstance(f, list) and len(f) >= 2 and f[0] >= t0), None)
            if first is None or first[1] > t0 + 2 * step_us:
                fails.append(
                    (
                        "CAMERA",
                        f"camera {cam}: its first frame from the rollout start closes "
                        f"{'never' if first is None else f'{(first[1] - t0) / 1e6:g} s after it'}, later than "
                        "two control steps: the rollout would end after the rewritten tracks",
                    )
                )
            else:
                render.append(first[1])
    inv = {r["track_id"]: r for r in scene_edit_usdz.inventory(usdz)["tracks"]}
    index = _track_index(seq)
    dims = {}
    for entity, tid in info["binding"].items():
        more = _track_fails(entity, tid, inv.get(tid), seq, index.get(tid))
        fails += more
        if not more:
            key, i = index[tid]
            dims[entity] = seq[key]["cuboidtracks_data"]["cuboids_dims"][i]
    record.update(
        {
            "t0_us": t0,
            "T_s": info["T_s"],
            "n_sim_steps": n_sim_steps,
            "end_us": end_us,
            "control_timestep_us": step_us,
            "binding": info["binding"],
            "events": info["events"],
        }
    )
    if fails:
        _write_json(os.path.join(work, "prepare.json"), {**record, "status": "refused", "fails": fails})
        raise Refused(fails)
    record["force_gt_end_us"] = min(render) + force_gt_us
    path = [_at(samples, t0)] + [s for s in samples if t0 < s[0] <= end_us]
    after = [s for s in samples if s[0] > end_us]
    path += after[:1]
    resolved = resolve(info["root"], info["stop"], dims, bbox, path, t0, (T_us + 2 * step_us) / 1e6)
    with open(os.path.join(work, "resolved.xosc"), "wb") as f:
        f.write(resolved)
    with open(os.path.join(work, "map.xodr"), "wb") as f:
        f.write(xodr)
    record["status"] = "ok"
    _write_json(os.path.join(work, "prepare.json"), record)
    return record


# --- esmini output -> tracks (apply) ---------------------------------------------------------------------------
ENTITY_CELL = re.compile(r"#(\d+)\s+(\w+)\s*(?:\[([^\]]*)\])?")
# Per entity "#<n> <name> [unit]". esmini spells the name column Entitity_Name
CSV_FIELDS = {
    "name": (("Entitity_Name", "Entity_Name"), None),
    "x": (("World_Position_X",), ("m",)),
    "y": (("World_Position_Y",), ("m",)),
    "z": (("World_Position_Z",), ("m",)),
    "h": (("World_Heading_Angle",), ("rad",)),
    "speed": (("Current_Speed",), ("m/s", "m/sec")),
}
LOG_TIME = re.compile(r"\s*\[?\s*(\d+(?:\.\d+)?)")


def read_output(path: str) -> str:
    """Read a file that esmini wrote (uid 65534 in the container could write it).

    Only a regular file, not a symbolic link, of MAX_CSV_BYTES or less.
    """
    name = os.path.basename(path)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError as e:
        raise Refused([("ESMINI", f"{name}: missing, or a symbolic link ({e.strerror})")])
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise Refused([("ESMINI", f"{name} is not a regular file")])
        data = f.read(MAX_CSV_BYTES + 1)
    if len(data) > MAX_CSV_BYTES:
        raise Refused([("ESMINI", f"{name} has more than MAX_CSV_BYTES ({MAX_CSV_BYTES}) bytes")])
    return data.decode("utf-8", "replace")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.split(",")]


def read_csv(text: str, entities: set[str]) -> dict[str, list[tuple]]:
    """esmini.csv -> {entity: [(t_s, x, y, z, heading, speed)]}. The header line starts with Index and has TimeStamp.

    An unknown column layout is refused, and the header (it has no coordinates) is shown. Of two rows with the same
    time, the later row wins. A time that goes back is refused.
    """
    lines = text.splitlines()
    hi = next((i for i, ln in enumerate(lines) if _cells(ln)[0].startswith("Index")), None)
    header = _cells(lines[hi]) if hi is not None else []
    ts_col = next((i for i, c in enumerate(header) if c.split(" ")[0] == "TimeStamp"), None)
    blocks: dict = {}
    for i, c in enumerate(header):
        m = ENTITY_CELL.fullmatch(c)
        if m:
            blocks.setdefault(int(m.group(1)), {})[m.group(2)] = (i, (m.group(3) or "").strip())
    cols = []
    for fields in blocks.values():
        cols.append(
            {
                k: next((fields[n][0] for n in names if n in fields and (units is None or fields[n][1] in units)), None)
                for k, (names, units) in CSV_FIELDS.items()
            }
        )
    if ts_col is None or not cols or any(None in c.values() for c in cols):
        shown = lines[hi][:4000] if hi is not None else "(no line starting with Index)"
        raise Refused(
            [
                (
                    "ESMINI",
                    "esmini.csv's columns are not the ones this reader knows (Index, TimeStamp, and per "
                    "entity #<n> Entitity_Name, World_Position_X/Y/Z [m], World_Heading_Angle [rad], Current_Speed "
                    f"[m/s]; ESMINI_REF changed?): {shown}",
                )
            ]
        )
    rows: list[tuple[float, dict]] = []
    last = max(i for c in cols for i in c.values())
    for k, line in enumerate(lines[hi + 1 :], hi + 2):
        if not line.strip():
            continue
        cells = _cells(line)
        if len(cells) <= max(last, ts_col):
            raise Refused([("ESMINI", f"esmini.csv line {k}: {len(cells)} cells, fewer than its header names")])
        t = _literal(cells[ts_col])
        if t is None:
            raise Refused([("ESMINI", f"esmini.csv line {k}: its time is not a finite number")])
        row = {}
        for c in cols:
            name = cells[c["name"]]
            if name in entities:
                vals = [_literal(cells[c[f]]) for f in ("x", "y", "z", "h", "speed")]
                if None in vals:
                    raise Refused([("ESMINI", f"esmini.csv line {k}: a value of {name} is not a finite number")])
                row[name] = (t, *vals)
        if rows and t == rows[-1][0]:
            rows[-1] = (t, row)  # same time (esmini's initialisation rows): the later row
        elif rows and t < rows[-1][0]:
            raise Refused(
                [
                    (
                        "TIME",
                        f"esmini.csv line {k}: time {t:g} s comes after {rows[-1][0]:g} s (AlpaSim's track "
                        "smoothing needs increasing times)",
                    )
                ]
            )
        else:
            rows.append((t, row))
    out = {e: [r[e] for _, r in rows if e in r] for e in entities}
    missing = sorted(e for e, v in out.items() if not v)
    if missing:
        raise Refused([("ESMINI", f"esmini.csv has no rows of {missing}")])
    return out


def event_times(text: str, events: list[str]) -> tuple[dict[str, float], list[str]]:
    """The state lines of esmini.log ("<name> standbyState -> startTransition -> runningState", the leading number =
    time in s) -> ({Event: its start}, [the Events that never started]).

    It refuses only a start line without a leading time (another log layout); the scenario preview's verdict reports
    the Events that never started.
    """
    lines = text.splitlines()
    out, missing = {}, []
    for ev in events:
        rx = re.compile(rf"(?:^|\s){re.escape(ev)}\s+standbyState -> startTransition -> runningState")
        line = next((ln for ln in lines if rx.search(ln)), None)
        if line is None:
            missing.append(ev)
            continue
        m = LOG_TIME.match(line)
        if m is None:
            raise Refused(
                [("ESMINI", f"esmini.log: the line that starts Event {ev} has no leading time (ESMINI_REF changed?)")]
            )
        out[ev] = float(m.group(1))
    return out, missing


def event_starts(text: str, events: list[str]) -> dict[str, float]:
    """event_times -> the start of each Event. An Event that never started is refused (the scenario did not happen)."""
    out, missing = event_times(text, events)
    if missing:
        raise Refused(
            [
                (
                    "EVENT",
                    f"Event(s) {missing} never started in esmini (no 'standbyState -> startTransition -> "
                    "runningState' line in esmini.log): the scenario did not happen on this scene",
                )
            ]
        )
    return out


def _segment_dist(p: tuple, a: tuple, b: tuple) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    n2 = dx * dx + dy * dy
    u = 0.0 if n2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / n2))
    return math.hypot(p[0] - a[0] - u * dx, p[1] - a[1] - u * dy)


def _path_dist(p: tuple, path: list) -> float:
    """Distance from a point to the logged trajectory (a horizontal polyline)."""
    if len(path) == 1:
        return math.hypot(p[0] - path[0][0], p[1] - path[0][1])
    return min(_segment_dist(p, a, b) for a, b in zip(path, path[1:]))


def apply(usdz: str, work: str, dry_run: bool = False, esmini_ref: str = "") -> dict:
    """Write the esmini output to the bound tracks.

    Time t0 + round(t × 10⁶). Position: esmini's x / y. z: the ground at the horizontally nearest rig pose (rig z +
    centroid_z − dim_z / 2 of rig_bbox) + half the box height. Heading: yaw only. Other tracks and members do not
    change. dry_run writes no USDZ. report.json goes to work.
    """
    try:
        with open(os.path.join(work, "prepare.json"), encoding="utf-8") as f:
            prep = json.load(f)
    except (OSError, ValueError) as e:
        raise Unreadable(f"{work}/prepare.json ({e}): run prepare first")
    if prep.get("status") != "ok":
        raise Refused([("PREPARE", f"{work}/prepare.json is not a passed prepare")])
    bind, t0 = prep["binding"], prep["t0_us"]
    rows = read_csv(read_output(os.path.join(work, "esmini.csv")), set(bind) | {EGO})
    starts = event_starts(read_output(os.path.join(work, "esmini.log")), prep["events"])
    with zipfile.ZipFile(usdz) as z:
        tname, seq = _tracks(z)
        rig = json.loads(z.read("rig_trajectories.json"))["rig_trajectories"][0]
    samples = _rig_samples(rig)
    bbox = rig["rig_bbox"]
    ground_offset = bbox["centroid"][2] - bbox["dim"][2] / 2  # AlpaSim's aabb_z_offset_m
    index = _track_index(seq)
    warns, tracks = [], []
    for ev, t in starts.items():
        if t0 + t * 1e6 < prep["force_gt_end_us"]:
            warns.append(
                f"Event {ev} starts at {t:.2f} s, inside the force-GT window (the ego follows the log until "
                f"{(prep['force_gt_end_us'] - t0) / 1e6:.2f} s)"
            )
    for entity, tid in bind.items():
        if tid not in index:
            raise Refused([("TRACK", f"{entity}:{tid}: track {tid} is not in sequence_tracks.json any more")])
        key, i = index[tid]
        td, dims = seq[key]["tracks_data"], seq[key]["cuboidtracks_data"]["cuboids_dims"][i]
        rec_ts, rec_poses = td["tracks_timestamps_us"][i], td["tracks_poses"][i]
        ts, poses, gap, far = [], [], 0.0, 0.0
        for t, x, y, zmap, h, _v in rows[entity]:
            g = min(samples, key=lambda s: (s[1] - x) ** 2 + (s[2] - y) ** 2)[3] + ground_offset
            gap, far = max(gap, abs(zmap - g)), max(far, _path_dist((x, y), rec_poses))
            ts.append(t0 + round(t * 1e6))
            poses.append([x, y, g + dims[2] / 2, 0.0, 0.0, math.sin(h / 2), math.cos(h / 2)])
        moved = math.dist(poses[0][:2], poses[-1][:2])
        outside = max(0, rec_ts[0] - ts[0]) + max(0, ts[-1] - rec_ts[-1])
        tracks.append(
            {
                "entity": entity,
                "track": tid,
                "label": td["tracks_label_class"][i],
                "dims": dims,
                "recorded_span_us": [rec_ts[0], rec_ts[-1]],
                "span_us": [ts[0], ts[-1]],
                "samples": len(ts),
                "max_distance_from_recorded_path_m": round(far, 3),
                "max_map_ground_gap_m": round(gap, 3),
                "first_speed_mps": round(rows[entity][0][5], 3),
                "moves_m": round(moved, 3),
            }
        )
        if outside:
            warns.append(
                f"{entity} (track {tid}) is drawn {outside / 1e6:.1f} s outside its recorded time span "
                "(NuRec may not show it there)"
            )
        if moved < scene_edit_usdz.STATIC_DISPLACEMENT_M:
            warns.append(
                f"{entity} (track {tid}) moves {moved:.2f} m (< {scene_edit_usdz.STATIC_DISPLACEMENT_M:g} m): "
                "NuRec may draw it at its recorded place"
            )
        if gap > GROUND_GAP_WARN_M:
            warns.append(
                f"{entity} (track {tid}): the map's height is up to {gap:.2f} m from the recorded ground "
                f"(> {GROUND_GAP_WARN_M:g} m); the agent is placed on the recorded ground"
            )
        td["tracks_timestamps_us"][i], td["tracks_poses"][i] = ts, poses
    report = {
        "tool": "scripts/openscenario.py",
        "esmini_ref": esmini_ref or None,
        "dry_run": dry_run,
        "start_us": prep["start_us"],
        "t0_us": t0,
        "T_s": prep["T_s"],
        "n_sim_steps": prep["n_sim_steps"],
        "events": starts,
        "ego_speed_at_t0_mps": round(_speed_at(samples, t0), 3),
        "ego_esmini_first_speed_mps": round(rows[EGO][0][5], 3),
        "tracks": tracks,
        "map_check": {"warnings": prep["map_check"]["warnings"]},
        "warnings": warns,
    }
    if not dry_run:
        scene_edit_usdz.rewrite_usdz(usdz, {tname: json.dumps(seq).encode()})
    _write_json(os.path.join(work, "report.json"), report)
    return report


# --- CLI ----------------------------------------------------------------------------------------------------
def _read(path: str, limit: int) -> bytes:
    with open(path, "rb") as f:
        return f.read(limit + 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("xosc")
    c.add_argument("--tracks")
    c.add_argument("--env", action="store_true", help="also the launch rules on this environment (env_errors)")
    sub.add_parser("env")
    p = sub.add_parser("prepare")
    p.add_argument("usdz")
    p.add_argument("xosc")
    p.add_argument("--tracks", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--start-us", type=int, help="START_OFFSET_US (default: as scripts/own_scene.sh)")
    p.add_argument("--driver", default="", help="the AlpaSim driver: its control step and force-GT window")
    a = sub.add_parser("apply")
    a.add_argument("usdz")
    a.add_argument("--work", required=True)
    a.add_argument("--dry-run", action="store_true", help="check esmini's output and write report.json, not the USDZ")
    a.add_argument("--esmini-ref", default="", help="the esmini commit, for report.json")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "env":
            fails = [("ENV", e) for e in env_errors(dict(os.environ))]
            if fails:
                raise Refused(fails)
            return 0
        if args.cmd == "check":
            fails, info = check(_read(args.xosc, MAX_XOSC_BYTES), args.tracks)
            fails += [("ENV", e) for e in (env_errors(dict(os.environ)) if args.env else [])]
            if fails:
                raise Refused(fails)
            print(
                f"openscenario: {args.xosc}: PASS ({len(info['agents'])} agent(s), {len(info['events'])} event(s), "
                f"{info['T_s']:g} s)"
            )
            return 0
        if args.cmd == "prepare":
            r = prepare(args.usdz, _read(args.xosc, MAX_XOSC_BYTES), args.tracks, args.start_us, args.work, args.driver)
            print(
                f"openscenario: prepare PASS: {len(r['binding'])} agent(s) bound, {r['T_s']:g} s from "
                f"{r['start_us'] / 1e6:g} s ({r['n_sim_steps']} control steps), {len(r['events'])} event(s), "
                f"{len(r['map_check']['warnings'])} map warning(s) (prepare.json)"
            )
            return 0
        r = apply(args.usdz, args.work, args.dry_run, args.esmini_ref)
        for t in r["tracks"]:
            print(
                f"openscenario: {t['entity']} -> track {t['track']} ({t['label']}): {t['samples']} samples over "
                f"{(t['span_us'][1] - t['span_us'][0]) / 1e6:.1f} s, first speed {t['first_speed_mps']:.1f} m/s, up "
                f"to {t['max_distance_from_recorded_path_m']:.1f} m from its recorded path"
            )
        for ev, t in r["events"].items():
            print(f"openscenario: Event {ev} started at {t:.2f} s")
        print(
            f"openscenario: ego speed at the rollout start {r['ego_speed_at_t0_mps']:.1f} m/s (logged), "
            f"{r['ego_esmini_first_speed_mps']:.1f} m/s (esmini)"
        )
        for w in r["warnings"]:
            print(f"WARN: {w}")
        print(f"openscenario: apply PASS{' (dry run: the USDZ is unchanged)' if r['dry_run'] else ''} (report.json)")
        return 0
    except Refused as e:
        for rule, text in e.fails:
            print(f"FAIL {rule}: {text}")
        return 1
    except (Unreadable, OSError, KeyError, IndexError, TypeError, ValueError, zipfile.BadZipFile) as e:
        print(f"openscenario: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

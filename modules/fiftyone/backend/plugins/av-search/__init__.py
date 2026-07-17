"""AV clip search + NCore pipeline trigger plugin for FiftyOne."""

import json
import logging
import os
import re
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import boto3
import fiftyone.operators as foo
import fiftyone.operators.types as types
from fiftyone import ViewField as F
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth

try:
    from .cvat_client import (
        ANNOTATION_CLASSES,
        CAMERAS,
        CVATClient,
        load_annotations_into_sample,
        parse_cvat_xml,
        server_file_path,
    )
except ImportError:
    from cvat_client import (
        ANNOTATION_CLASSES,
        CAMERAS,
        CVATClient,
        load_annotations_into_sample,
        parse_cvat_xml,
        server_file_path,
    )

try:
    from .inference_client import get_serving_url, is_serving_available, run_autolabel
    from .invocation_client import get_param, start_sfn, describe_sfn, ParamNotFoundError
except ImportError:
    from inference_client import get_serving_url, is_serving_available, run_autolabel
    from invocation_client import get_param, start_sfn, describe_sfn, ParamNotFoundError

logger = logging.getLogger(__name__)

# Clip identifiers flow from the FiftyOne operator UI / dataset fields into subprocess argv and
# filesystem paths. They are always passed to subprocess as list args (shell=False), but per
# ARCC BSC1 we additionally allowlist-validate them (UUID / NCore clip-id shape) before use.
# Valid clip ids (with or without the NCore "pai_" prefix) are accepted unchanged (req 3.8).
_CLIP_ID_RE = re.compile(r"^(?:pai_)?[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def _validate_clip_id(clip_id: str) -> str:
    """Raise ValueError unless clip_id matches the allowlist (ARCC BSC1)."""
    if not isinstance(clip_id, str) or not _CLIP_ID_RE.match(clip_id):
        raise ValueError(f"invalid clip_id (failed allowlist): {clip_id!r}")
    return clip_id

AOSS_HOST = os.environ.get("OPENSEARCH_ENDPOINT", "").replace("https://", "").replace("http://", "").rstrip("/")
AWS_REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-2")
NCORE_SFN_SSM = "/idp/ncore/state-machine-arn"
NCORE_INPUT_BUCKET_SSM = "/idp/ncore/input-bucket"
CURATE_SOURCE_BUCKET_SSM = "/idp/curate/source-bucket"
CURATE_OUTPUT_BUCKET_SSM = "/idp/curate/output-bucket"
NUREC_SFN_SSM = "/idp/nurec/state-machine-arn"
NUCORE_OUTPUT_BUCKET_SSM = "/idp/ncore/output-bucket"
NUREC_INPUT_BUCKET_SSM = "/idp/nurec/input-bucket"
TRANSFER_SFN_SSM = "/idp/transfer/state-machine-arn"
TRANSFER_INPUT_BUCKET_SSM = "/idp/transfer/input-bucket"

# Index names — read from SSM at plugin load time; defaults preserve backward compat
# if params don't exist yet (e.g. search_v2 not yet deployed in a fresh region)
def _ssm_get(path: str, default: str) -> str:
    try:
        return get_param(path)
    except Exception:
        return default

INDEX_METADATA = _ssm_get("/idp/curate/aoss-index-metadata", "av-clips-metadata")
INDEX_VISUAL   = _ssm_get("/idp/curate/aoss-index-visual",   "av-clips-visual")
INDEX_CAPTION  = _ssm_get("/idp/curate/aoss-index-caption",  "av-clips-caption")
INDEX_NCORE    = _ssm_get("/idp/curate/aoss-index-ncore",    "ncore-conversions")

# ── Tag filter known values (from live AOSS terms aggregation, 2026-03-22, n=4799) ──
KNOWN_WEATHER          = ["clear", "overcast", "rain", "snow", "fog", "haze"]
KNOWN_TIME_OF_DAY      = ["midday", "afternoon", "morning", "night", "dusk", "dawn"]
KNOWN_ROAD_TYPE        = ["highway", "intersection", "urban", "suburban", "rural",
                          "residential", "parking", "roundabout", "industrial"]
KNOWN_MANEUVER         = ["straight", "stopping", "left_turn", "stationary", "right_turn",
                          "lane_change_left", "starting", "lane_change_right",
                          "u_turn", "reversing"]
KNOWN_DENSITY          = ["empty", "light", "moderate", "heavy"]
KNOWN_CRITICAL_OBJECTS = ["truck", "pedestrian", "construction_zone", "cyclist", "bus",
                          "debris", "motorcycle", "emergency_vehicle", "animal"]
KNOWN_RISK_INDICATORS  = ["occluded_object", "pedestrian_crossing", "sudden_braking",
                          "erratic_driver", "traffic_violation", "red_light_run",
                          "near_miss", "wrong_way"]
KNOWN_INFRASTRUCTURE   = ["lane_markings", "traffic_light", "crosswalk", "stop_sign",
                          "guardrail", "median", "yield_sign", "speed_bump", "toll_booth"]
COMPLEXITY_MIN, COMPLEXITY_MAX = 1, 8

# Hardcoded /opt/fiftyone/* paths are a RUNTIME CONTRACT with the
# workstation bootstrap script (modules/fiftyone/cdk/assets/bootstrap.sh)
# that mounts S3 buckets via mount-s3 at these exact paths. Both sides
# must change together; do NOT parameterize unilaterally.

# Local path for NCore output bucket via Mountpoint (optional — graceful if not mounted)
NCORE_MOUNT  = "/opt/fiftyone/s3ncore"
# viewer.py daemon wrapper (installed by install_viser.sh)
VIEWER_PY    = "/opt/fiftyone/viewer.py"
VIEWER_PORT  = 8888


# ──────────────────────────────────────────────────────────────────────────────
# AOSS helpers
# ──────────────────────────────────────────────────────────────────────────────

def _get_client() -> OpenSearch:
    """SigV4 AOSS client — fresh credentials every call (STS stale token protection)."""
    creds = boto3.Session().get_credentials().get_frozen_credentials()
    auth = AWS4Auth(
        creds.access_key, creds.secret_key, AWS_REGION, "aoss",
        session_token=creds.token,
    )
    return OpenSearch(
        hosts=[{"host": AOSS_HOST, "port": 443}],
        http_auth=auth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        timeout=30,
    )


def _search_keyword(query: str, top_k: int) -> list[dict]:
    """BM25 on av-clips-metadata.all_captions."""
    client = _get_client()
    body = {
        "size": top_k,
        "_source": ["clip_id"],
        "query": {"match": {"all_captions": {"query": query}}},
    }
    resp = client.search(index=INDEX_METADATA, body=body)
    return [
        {"clip_id": h["_source"]["clip_id"], "score": h["_score"]}
        for h in resp["hits"]["hits"]
    ]


def _search_visual(query: str, top_k: int) -> list[dict]:
    """Cosmos-Embed1 kNN on av-clips-visual (768D, L2-normalized)."""
    import sys
    sys.path.insert(0, "/opt/fiftyone/app")
    from cosmos_encoder import get_encoder

    vec = get_encoder().encode(query)
    client = _get_client()
    body = {
        "size": top_k,
        "_source": ["clip_id"],
        "query": {"knn": {"cosmos_embed1": {"vector": vec, "k": top_k}}},
    }
    resp = client.search(index=INDEX_VISUAL, body=body)
    return [
        {"clip_id": h["_source"]["clip_id"], "score": h["_score"]}
        for h in resp["hits"]["hits"]
    ]


def _normalize(results: list[dict]) -> dict[str, float]:
    """Min-max normalize scores → {clip_id: normalized_score}."""
    if not results:
        return {}
    max_s = max(r["score"] for r in results)
    min_s = min(r["score"] for r in results)
    rng = max_s - min_s or 1.0
    return {r["clip_id"]: (r["score"] - min_s) / rng for r in results}


def _search_hybrid_visual(query: str, top_k: int) -> list[dict]:
    """Hybrid: Cosmos visual kNN (0.60) + BM25 (0.40), min-max normalized and weighted."""
    visual = _search_visual(query, top_k)
    keyword = _search_keyword(query, top_k)

    vis_norm = _normalize(visual)
    bm25_norm = _normalize(keyword)

    all_ids = set(vis_norm) | set(bm25_norm)
    combined = {
        cid: 0.60 * vis_norm.get(cid, 0.0) + 0.40 * bm25_norm.get(cid, 0.0)
        for cid in all_ids
    }
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [{"clip_id": cid, "score": sc} for cid, sc in ranked]


# ──────────────────────────────────────────────────────────────────────────────
# NCore helpers
# ──────────────────────────────────────────────────────────────────────────────

def _get_state_machine_arn() -> str:
    """Read pipeline ARN from SSM. Raises RuntimeError if not deployed yet."""
    try:
        return get_param(NCORE_SFN_SSM)
    except ParamNotFoundError as e:
        raise RuntimeError(
            f"NCore pipeline not reachable — SSM param '{NCORE_SFN_SSM}' unavailable. "
            f"Deploy the ncore module first (grants ssm:GetParameter + populates param). "
            f"Underlying error: {e}"
        )


def _get_nurec_state_machine_arn() -> str:
    """Read NuRec pipeline ARN from SSM. Raises RuntimeError if not deployed yet."""
    try:
        return get_param(NUREC_SFN_SSM)
    except ParamNotFoundError as e:
        raise RuntimeError(
            f"NuRec pipeline not reachable — SSM param '{NUREC_SFN_SSM}' unavailable. "
            f"Deploy the nurec module first. Underlying error: {e}"
        )


def _get_transfer_state_machine_arn() -> str:
    """Read Transfer pipeline ARN from SSM. Raises RuntimeError if not deployed yet."""
    try:
        return get_param(TRANSFER_SFN_SSM)
    except ParamNotFoundError as e:
        raise RuntimeError(
            f"Transfer pipeline not reachable — SSM param '{TRANSFER_SFN_SSM}' unavailable. "
            f"Deploy the transfer module first. Underlying error: {e}"
        )


def _parse_cvat_xml_tracks(xml_path) -> dict:
    """Parse annotations_3d.xml into {track_id: [(frame_idx, cuboid_dict)]}.

    This is the bridge between cuboid sources (NCore offline, model inference, etc.)
    and the CVAT JSON upload API. Any cuboid source that produces the same dict
    format can be plugged in here.

    Cuboid dict: {x, y, z, l, w, h, rz, class}
    """
    import defusedxml.ElementTree as ET  # hardened XML parser (XXE-safe) — ARCC BSC12
    from collections import defaultdict

    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    tracks = defaultdict(list)
    for track_el in root.findall("track"):
        track_id = track_el.get("id", "0")
        label = track_el.get("label", "Misc")
        for shape in track_el.findall("cuboid_3d"):
            frame = int(shape.get("frame", 0))
            tracks[track_id].append((frame, {
                "x": float(shape.get("position_x", 0)),
                "y": float(shape.get("position_y", 0)),
                "z": float(shape.get("position_z", 0)),
                "l": float(shape.get("scale_x", 0)),
                "w": float(shape.get("scale_y", 0)),
                "h": float(shape.get("scale_z", 0)),
                "rz": float(shape.get("rotation_z", 0)),
                "class": label,
            }))
    return dict(tracks)


def _query_ncore_status(clip_ids: list[str]) -> dict[str, dict]:
    """
    Query ncore-conversions index for a batch of clip_ids.
    Returns {clip_id: {status, zarr_path, output_size_mb, camera_frames, cuboid_observations, validation_passed}}.
    Returns empty dict if index doesn't exist yet.
    Note: NCore pipeline writes status="success" (not "completed").
    """
    if not clip_ids:
        return {}
    try:
        client = _get_client()
        body = {
            "size": min(len(clip_ids), 10000),
            "_source": ["clip_id", "status", "zarr_path", "s3_prefix",
                        "completed_at", "output_size_mb", "sensors", "validation_passed"],
            "query": {"terms": {"clip_id": clip_ids}},
        }
        resp = client.search(index=INDEX_NCORE, body=body)
        result = {}
        for h in resp["hits"]["hits"]:
            src = h.get("_source", {})
            cid = src.get("clip_id")
            if not cid:
                continue
            sensors = src.get("sensors", {})
            result[cid] = {
                "status": src.get("status", "unknown"),
                # Handle both field names — older pipeline used s3_prefix, newer uses zarr_path
                "zarr_path": src.get("zarr_path") or src.get("s3_prefix") or "",
                "completed_at": src.get("completed_at"),
                "output_size_mb": src.get("output_size_mb"),
                "camera_frames": sensors.get("camera_frames"),
                "cuboid_observations": sensors.get("cuboid_observations"),
                "validation_passed": src.get("validation_passed"),
            }
        return result
    except Exception as e:
        logger.warning("ncore-conversions index not reachable: %s", e)
        return {}


# ──────────────────────────────────────────────────────────────────────────────
# Operators
# ──────────────────────────────────────────────────────────────────────────────

class AVSearch(foo.Operator):
    @property
    def config(self):
        return foo.OperatorConfig(
            name="av_search",
            label="AV Search",
            description="Hybrid AV search: Cosmos-Embed1 visual kNN + BM25",
            icon="manage_search",
        )

    def resolve_placement(self, ctx):
        return types.Placement(
            types.Places.SAMPLES_GRID_SECONDARY_ACTIONS,
            types.Button(
                label="AV Search",
                icon="manage_search",
                prompt=True,
            ),
        )

    def resolve_input(self, ctx):
        inputs = types.Object()
        inputs.str("query", required=True, label="Search query")
        inputs.enum(
            "mode",
            values=["hybrid", "visual", "keyword"],
            default="hybrid",
            label="Mode (hybrid=visual kNN+BM25, visual=Cosmos kNN, keyword=BM25)",
        )
        inputs.int("top_k", default=50, label="Results", min=1, max=200)
        return types.Property(inputs)

    def execute(self, ctx):
        query = ctx.params["query"]
        mode = ctx.params.get("mode", "hybrid")
        top_k = ctx.params.get("top_k", 50)

        if mode == "visual":
            results = _search_visual(query, top_k)
        elif mode == "keyword":
            results = _search_keyword(query, top_k)
        else:
            results = _search_hybrid_visual(query, top_k)

        clip_ids = [r["clip_id"] for r in results]
        view = ctx.dataset.match(F("clip_id").is_in(clip_ids))
        ctx.trigger("set_view", params={"view": view._serialize()})

        return {"count": len(clip_ids), "mode": mode, "query": query}

    def resolve_output(self, ctx):
        outputs = types.Object()
        outputs.int("count", label="Clips matched")
        outputs.str("mode", label="Mode")
        outputs.str("query", label="Query")
        return types.Property(outputs)

class AVTagFilter(foo.Operator):
    """
    Filter AV clips by structured tags stored in AOSS av-clips-caption index.
    All fields optional — no selection = show all 4,800 clips.
    Optionally combine with a semantic query (visual kNN intersection).
    """

    @property
    def config(self):
        return foo.OperatorConfig(
            name="av_tag_filter",
            label="Tag Filter",
            description="Filter clips by structured tags (weather, road type, maneuver, etc.)",
            icon="filter_alt",
        )

    def resolve_placement(self, ctx):
        return types.Placement(
            types.Places.SAMPLES_GRID_SECONDARY_ACTIONS,
            types.Button(
                label="Tag Filter",
                icon="filter_alt",
                prompt=True,
            ),
        )

    def resolve_input(self, ctx):
        _any = "(any)"
        inputs = types.Object()

        inputs.enum(
            "tag_weather",
            values=[_any] + KNOWN_WEATHER,
            default=_any,
            label="Weather",
            required=False,
        )
        inputs.enum(
            "tag_time_of_day",
            values=[_any] + KNOWN_TIME_OF_DAY,
            default=_any,
            label="Time of day",
            required=False,
        )
        inputs.enum(
            "tag_road_type",
            values=[_any] + KNOWN_ROAD_TYPE,
            default=_any,
            label="Road type",
            required=False,
        )
        inputs.enum(
            "tag_ego_maneuver",
            values=[_any] + KNOWN_MANEUVER,
            default=_any,
            label="Ego maneuver",
            required=False,
        )
        inputs.enum(
            "tag_traffic_density",
            values=[_any] + KNOWN_DENSITY,
            default=_any,
            label="Traffic density",
            required=False,
        )
        inputs.int(
            "complexity_min",
            default=1, min=1, max=8,
            label="Min scene complexity (1–8)",
            required=False,
        )
        inputs.int(
            "complexity_max",
            default=8, min=1, max=8,
            label="Max scene complexity (1–8)",
            required=False,
        )
        inputs.enum(
            "has_pedestrians",
            values=["any", "yes", "no"],
            default="any",
            label="Has pedestrians",
            required=False,
        )
        inputs.enum(
            "has_cyclists",
            values=["any", "yes", "no"],
            default="any",
            label="Has cyclists",
            required=False,
        )
        inputs.enum(
            "has_vru",
            values=["any", "yes", "no"],
            default="any",
            label="Has vulnerable road users",
            required=False,
        )
        inputs.enum(
            "critical_object",
            values=[_any] + KNOWN_CRITICAL_OBJECTS,
            default=_any,
            label="Critical object present",
            required=False,
        )
        inputs.enum(
            "risk_indicator",
            values=[_any] + KNOWN_RISK_INDICATORS,
            default=_any,
            label="Risk indicator present",
            required=False,
        )
        inputs.enum(
            "infrastructure",
            values=[_any] + KNOWN_INFRASTRUCTURE,
            default=_any,
            label="Infrastructure present",
            required=False,
        )
        inputs.str(
            "also_search",
            default="",
            label="Also search (semantic)",
            description="Combine tag filter with Cosmos visual kNN — returns ranked intersection",
            required=False,
        )
        inputs.int(
            "top_k",
            default=200, min=1, max=500,
            label="Max results",
            required=False,
        )
        return types.Property(inputs)

    def execute(self, ctx):
        _any = "(any)"
        p = ctx.params

        # ── Parse inputs ───────────────────────────────────────────────────────
        weather      = p.get("tag_weather", _any)
        time_of_day  = p.get("tag_time_of_day", _any)
        road_type    = p.get("tag_road_type", _any)
        maneuver     = p.get("tag_ego_maneuver", _any)
        density      = p.get("tag_traffic_density", _any)
        c_min        = p.get("complexity_min", 1)
        c_max        = p.get("complexity_max", 8)
        has_peds     = p.get("has_pedestrians", "any")
        has_cyc      = p.get("has_cyclists", "any")
        has_vru      = p.get("has_vru", "any")
        crit_obj     = p.get("critical_object", _any)
        risk_ind     = p.get("risk_indicator", _any)
        infra        = p.get("infrastructure", _any)
        also_search  = (p.get("also_search") or "").strip()
        top_k        = p.get("top_k", 200)

        # ── Build AOSS bool.filter ─────────────────────────────────────────────
        filters = []

        if weather and weather != _any:
            filters.append({"term": {"tag_weather": weather}})
        if time_of_day and time_of_day != _any:
            filters.append({"term": {"tag_time_of_day": time_of_day}})
        if road_type and road_type != _any:
            filters.append({"term": {"tag_road_type": road_type}})
        if maneuver and maneuver != _any:
            filters.append({"term": {"tag_ego_maneuver": maneuver}})
        if density and density != _any:
            filters.append({"term": {"tag_traffic_density": density}})
        if c_min > 1 or c_max < 8:
            filters.append({"range": {"tag_scene_complexity":
                                       {"gte": c_min, "lte": c_max}}})
        if has_peds == "yes":
            filters.append({"term": {"tag_has_pedestrians": True}})
        elif has_peds == "no":
            filters.append({"term": {"tag_has_pedestrians": False}})
        if has_cyc == "yes":
            filters.append({"term": {"tag_has_cyclists": True}})
        elif has_cyc == "no":
            filters.append({"term": {"tag_has_cyclists": False}})
        if has_vru == "yes":
            filters.append({"term": {"tag_has_vulnerable_road_users": True}})
        elif has_vru == "no":
            filters.append({"term": {"tag_has_vulnerable_road_users": False}})
        # Array keyword fields — "term" on a keyword array matches if ANY element matches
        if crit_obj and crit_obj != _any:
            filters.append({"term": {"tag_critical_objects": crit_obj}})
        if risk_ind and risk_ind != _any:
            filters.append({"term": {"tag_risk_indicators": risk_ind}})
        if infra and infra != _any:
            filters.append({"term": {"tag_infrastructure": infra}})

        query = {"bool": {"filter": filters}} if filters else {"match_all": {}}

        # ── No filters + no semantic search → reset to full dataset ────────────
        if not filters and not also_search:
            ctx.trigger("clear_view")
            return {"count": len(ctx.dataset), "filters_applied": 0}

        # ── Query AOSS av-clips-caption ────────────────────────────────────────
        # Fetch up to 4,800 so semantic intersection has the full candidate set.
        # _get_client() called here — never cached at module level (hard rule).
        client = _get_client()
        resp = client.search(
            index=INDEX_CAPTION,
            body={
                "size": 4800,
                "_source": ["clip_id"],
                "query": query,
            },
        )
        tag_clip_ids = [h["_source"]["clip_id"] for h in resp["hits"]["hits"]]

        # ── Semantic combo: visual kNN ∩ tag results, preserving visual rank ───
        if also_search:
            visual_results = _search_visual(also_search, top_k)
            tag_set = set(tag_clip_ids)
            clip_ids = [
                r["clip_id"] for r in visual_results
                if r["clip_id"] in tag_set
            ][:top_k]
        else:
            clip_ids = tag_clip_ids[:top_k]

        # ── Drive FiftyOne view ────────────────────────────────────────────────
        view = ctx.dataset.match(F("clip_id").is_in(clip_ids))
        ctx.trigger("set_view", params={"view": view._serialize()})

        return {"count": len(clip_ids), "filters_applied": len(filters)}

    def resolve_output(self, ctx):
        outputs = types.Object()
        outputs.int("count",           label="Clips matched")
        outputs.int("filters_applied", label="Filters applied")
        return types.Property(outputs)


ANNOTATION_BUCKET = os.environ.get("ANNOTATION_BUCKET", "")


def _aoss_search(query_body: dict, source_fields: list[str] | None = None) -> list[dict]:
    """Search AOSS INDEX_CAPTION and return raw hits (with _id, _source)."""
    client = _get_client()
    body = {"size": 4800}
    body["query"] = query_body
    if source_fields:
        body["_source"] = source_fields
    resp = client.search(index=INDEX_CAPTION, body=body)
    return resp["hits"]["hits"]


def _aoss_bulk_update(updates: list[tuple[str, dict]]):
    """Bulk-update AOSS docs. updates = [(doc_id, {field: value, ...}), ...]."""
    if not updates:
        return
    client = _get_client()
    body_lines = []
    for doc_id, fields in updates:
        body_lines.append(json.dumps({"update": {"_index": INDEX_CAPTION, "_id": doc_id}}))
        body_lines.append(json.dumps({"doc": fields}))
    bulk_body = "\n".join(body_lines) + "\n"
    client.bulk(body=bulk_body)


class CVATAnnotate(foo.Operator):
    """Send selected NCore-ready clips to CVAT for 3D annotation."""

    NCORE_DIR = "/opt/fiftyone/s3ncore/ncore-v4"
    EXPORT_ROOT = "/opt/fiftyone/cvat-export"

    @property
    def config(self):
        return foo.OperatorConfig(
            name="cvat_annotate",
            label="Send to CVAT",
            description="Export NCore 3D data and create CVAT 3D tasks for selected clips",
            icon="edit_note",
        )

    def resolve_placement(self, ctx):
        return types.Placement(
            types.Places.SAMPLES_GRID_SECONDARY_ACTIONS,
            types.Button(label="Send to CVAT", icon="edit_note", prompt=True),
        )

    def resolve_input(self, ctx):
        inputs = types.Object()

        if ctx.selected:
            clip_ids = list(set(ctx.dataset.select(ctx.selected).values("clip_id")))
        else:
            clip_ids = ctx.view.distinct("clip_id")
        clip_ids = [c for c in clip_ids if c]

        # Count NCore-ready clips
        if ctx.selected:
            ready_view = ctx.dataset.select(ctx.selected).match(F("ncore_v4_ready") == True)
        else:
            ready_view = ctx.view.match(F("ncore_v4_ready") == True)
        ready_ids = ready_view.distinct("clip_id")
        ready_ids = [c for c in ready_ids if c]

        if not ready_ids:
            inputs.str(
                "warn",
                label=f"No NCore-ready clips in selection ({len(clip_ids)} clips selected, 0 with ncore_v4_ready=True).",
                description="Run NCore pipeline first to produce V4 data.",
            )
            return types.Property(inputs)

        inputs.str(
            "task_name",
            label=f"Task name ({len(ready_ids)} NCore-ready clip{'s' if len(ready_ids) != 1 else ''})",
            description="A short name for this annotation batch (e.g. 'rain-night-batch1')",
            required=True,
        )
        inputs.int(
            "max_frames",
            label="Max frames per clip (blank = all)",
            description="Limit LiDAR frames exported per clip (for testing). Leave blank for all ~200 frames.",
            required=False,
        )

        # Auto-label toggle — availability checked at execute time
        inputs.enum(
            "cuboid_source",
            ["ncore", "centerpoint", "both"],
            label="Cuboid source",
            description=(
                "ncore = NCore offline cuboids only (default). "
                "centerpoint = CenterPoint V3 model predictions only. "
                "both = NCore + CenterPoint side by side. "
                "CenterPoint requires serving stack deployed."
            ),
            default="ncore",
            view=types.RadioGroup(),
        )
        inputs.float(
            "score_threshold",
            label="Model confidence threshold (0.0–1.0)",
            description="Only show CenterPoint predictions above this score. Ignored if NCore-only.",
            default=0.3,
            min=0.0,
            max=1.0,
        )

        return types.Property(inputs)

    def execute(self, ctx):
        import subprocess

        # Labels for CVAT project (same as ncore_cvat_export.py CVAT_LABELS)
        CVAT_LABELS = ["Animal", "Bus", "Car", "Cyclist", "Misc", "Pedestrian", "Truck"]

        task_name = ctx.params.get("task_name", "").strip()
        if not task_name:
            return {"status": "no task name", "tasks_created": 0, "clips_sent": 0, "cvat_url": ""}

        max_frames = ctx.params.get("max_frames") or None

        # Get NCore-ready clip_ids
        if ctx.selected:
            ready_view = ctx.dataset.select(ctx.selected).match(F("ncore_v4_ready") == True)
        else:
            ready_view = ctx.view.match(F("ncore_v4_ready") == True)
        clip_ids = list(set(ready_view.values("clip_id")))
        clip_ids = [c for c in clip_ids if c]

        if not clip_ids:
            return {"status": "no NCore-ready clips", "tasks_created": 0, "clips_sent": 0, "cvat_url": ""}

        cvat = CVATClient()
        project_id = cvat.create_project(f"AV3D-{task_name}", CVAT_LABELS)
        logger.info("Created CVAT project %d: AV3D-%s", project_id, task_name)

        tasks_created = 0
        failed_clips = []
        cuboid_error = ""

        for i, clip_id in enumerate(clip_ids):
            try:
                _validate_clip_id(clip_id)  # ARCC BSC1: allowlist before clip_id reaches path/argv
            except ValueError as e:
                logger.error("Skipping invalid clip_id %r: %s", clip_id, e)
                failed_clips.append(clip_id)
                continue
            # NCore uses pai_ prefix
            ncore_clip_id = f"pai_{clip_id}" if not clip_id.startswith("pai_") else clip_id
            export_dir = Path(self.EXPORT_ROOT) / task_name / clip_id

            logger.info("[%d/%d] Exporting %s → %s", i + 1, len(clip_ids), ncore_clip_id, export_dir)

            # Step 1: Run NCore → CVAT export (subprocess, like run_lidar_pipeline.sh)
            try:
                export_script = "/opt/fiftyone/app/plugins/av-search/ncore_cvat_export.py"
                cmd = [
                    "/opt/fiftyone/venv/bin/python3", export_script,
                    "--clip-id", ncore_clip_id,
                    "--ncore-dir", self.NCORE_DIR,
                    "--output-dir", str(export_dir),
                ]
                if max_frames:
                    cmd.extend(["--max-frames", str(max_frames)])
                # list args (shell=False); clip_id allowlist-validated above (ARCC BSC1).
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)  # nosec B603  # list args, validated input  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
                if proc.returncode != 0:
                    logger.error("NCore export failed for %s: %s", clip_id, proc.stderr[-500:])
                    failed_clips.append(clip_id)
                    continue
            except Exception as e:
                logger.error("NCore export failed for %s: %s", clip_id, e)
                failed_clips.append(clip_id)
                continue

            # Step 2: Create 3D CVAT task
            # ncore_cvat_export.py creates output_dir/pai_{clip_id}/ subdirectory
            ncore_output_subdir = export_dir / ncore_clip_id
            share_path = f"cvat-export/{task_name}/{clip_id}/{ncore_clip_id}"

            try:
                tid = cvat.create_3d_task(
                    project_id=project_id,
                    name=f"{task_name}_{clip_id[:8]}",
                    share_dir_path=share_path,
                )
                tasks_created += 1
                logger.info("[%d/%d] CVAT task %d created for %s", i + 1, len(clip_ids), tid, clip_id)
            except Exception as e:
                logger.error("CVAT task creation failed for %s: %s", clip_id, e)
                failed_clips.append(clip_id)
                continue

            # Step 3+4: Upload cuboids based on user's cuboid_source choice
            cuboid_source = ctx.params.get("cuboid_source", "ncore")
            score_threshold = ctx.params.get("score_threshold", 0.3)
            cuboid_error = ""
            autolabel_status = ""
            label_map = cvat.get_label_map(project_id)

            # ── NCore cuboids (tracks — temporal, interpolated) ──
            if cuboid_source in ("ncore", "both"):
                annotations_path = ncore_output_subdir / "annotations_3d.xml"
                if annotations_path.exists():
                    try:
                        cuboid_tracks = _parse_cvat_xml_tracks(annotations_path)
                        n_tracks = cvat.upload_cuboids_json(tid, cuboid_tracks, label_map)
                        logger.info("[%d/%d] Uploaded %d NCore cuboid tracks for %s", i + 1, len(clip_ids), n_tracks, clip_id)
                    except Exception as e:
                        cuboid_error = str(e)
                        logger.warning("NCore cuboid upload failed for %s (task OK): %s", clip_id, e)
                else:
                    cuboid_error = f"annotations_3d.xml not found at {annotations_path}"
                    logger.warning("No annotations XML for %s", clip_id)

            # ── CenterPoint cuboids (shapes — per-frame, no interpolation) ──
            if cuboid_source in ("centerpoint", "both"):
                serving_url = get_serving_url()
                if serving_url:
                    pcd_dir = ncore_output_subdir / "pointcloud"
                    try:
                        model_tracks = run_autolabel(
                            pcd_dir=pcd_dir,
                            api_url=serving_url,
                            score_threshold=score_threshold,
                        )
                        if model_tracks:
                            n_shapes = cvat.upload_cuboids_shapes(
                                tid, model_tracks, label_map,
                                source="centerpoint_v3",
                            )
                            autolabel_status = f"{n_shapes} model shapes uploaded"
                            logger.info("[%d/%d] Auto-labelled %d shapes for %s",
                                        i + 1, len(clip_ids), n_shapes, clip_id)
                        else:
                            autolabel_status = "0 model detections"
                    except Exception as e:
                        autolabel_status = f"auto-label failed: {e}"
                        logger.warning("Auto-label failed for %s: %s", clip_id, e)
                else:
                    autolabel_status = "serving stack not deployed"

        cvat_url = f"http://localhost:8181/projects/{project_id}"
        ip = _get_instance_ip()
        key = _get_key_name()
        tunnel = f"ssh -i ~/.ssh/{key}.pem -L 8181:localhost:8181 ubuntu@{ip}"
        dcv_url = f"https://{ip}:8443"

        try:
            cvat_pw = get_param("/idp/credentials/fiftyone-dcv-password")
        except Exception:
            cvat_pw = "(see SSM /idp/credentials/fiftyone-dcv-password)"

        status = "ok" if not failed_clips else f"ok ({len(failed_clips)} clips failed)"
        return {
            "status": status,
            "tasks_created": tasks_created,
            "clips_sent": len(clip_ids) - len(failed_clips),
            "cvat_url": cvat_url,
            "tunnel": tunnel,
            "cvat_login": f"admin / {cvat_pw}",
            "cuboid_status": cuboid_error or "loaded",
            "autolabel_status": autolabel_status or ("not selected" if cuboid_source == "ncore" else "n/a"),
            "dcv_tip": f"⚠️ For heavy 3D scenes, use DCV remote desktop (GPU-accelerated WebGL): {dcv_url}",
            "dcv_login": f"ubuntu / {cvat_pw}",
        }

    def resolve_output(self, ctx):
        outputs = types.Object()
        outputs.str("status", label="Status")
        outputs.int("tasks_created", label="CVAT 3D tasks created")
        outputs.int("clips_sent", label="Clips exported")
        outputs.str("cvat_url", label="CVAT project URL")
        outputs.str("tunnel", label="SSH tunnel")
        outputs.str("cvat_login", label="CVAT login")
        outputs.str("cuboid_status", label="Cuboid seeds")
        outputs.str("autolabel_status", label="🤖 Auto-label")
        outputs.str("dcv_tip", label="💡 Performance tip")
        outputs.str("dcv_login", label="DCV login")
        return types.Property(outputs)


def compute_frame_offset(cvat_export_dir, video_path):
    """Compute the 1-indexed video frame that corresponds to LiDAR frame 0.

    Compares the CVAT export's related_images/000000_pcd/front_wide.jpg against
    early video frames and returns the best-matching frame number.
    """
    import cv2
    import numpy as np

    ref_img_path = Path(cvat_export_dir) / "related_images" / "000000_pcd" / "front_wide.jpg"
    if not ref_img_path.exists():
        raise FileNotFoundError(f"Reference image not found: {ref_img_path}")

    ref = cv2.imread(str(ref_img_path))
    if ref is None:
        raise ValueError(f"Could not decode reference image: {ref_img_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    best_frame = 1
    best_diff = float("inf")

    try:
        for frame_num in range(1, 21):
            ret, frame = cap.read()
            if not ret:
                break
            # Resize reference to match video frame if dimensions differ
            if frame.shape[:2] != ref.shape[:2]:
                ref_resized = cv2.resize(ref, (frame.shape[1], frame.shape[0]))
            else:
                ref_resized = ref
            diff = np.mean(np.abs(frame.astype(np.float32) - ref_resized.astype(np.float32)))
            if diff < best_diff:
                best_diff = diff
                best_frame = frame_num
    finally:
        cap.release()

    return best_frame


class CVATFetchAnnotations(foo.Operator):
    """Fetch 3D cuboid annotations from CVAT, project to 2D, save fetchback JSON."""

    NCORE_DIR = "/opt/fiftyone/s3ncore/ncore-v4"
    EXPORT_ROOT = "/opt/fiftyone/cvat-export"

    @property
    def config(self):
        return foo.OperatorConfig(
            name="cvat_fetch_annotations",
            label="Fetch CVAT Annotations",
            description="Fetch 3D cuboids from CVAT, project to 2D via f-theta, save results",
            icon="download",
        )

    def resolve_placement(self, ctx):
        return types.Placement(
            types.Places.SAMPLES_GRID_SECONDARY_ACTIONS,
            types.Button(label="Fetch CVAT Annotations", icon="download", prompt=True),
        )

    def resolve_input(self, ctx):
        inputs = types.Object()

        # List CVAT tasks with annotations (query CVAT directly, not AOSS)
        try:
            cvat = CVATClient()
            r = cvat.session.get("http://localhost:8181/api/tasks", params={"sort": "-id", "page_size": 50})
            tasks = r.json().get("results", [])
        except Exception:
            tasks = []

        # Filter to AV3D tasks with tracks
        annotated_tasks = []
        for t in tasks:
            if not t.get("project_name", "").startswith("AV3D-"):
                continue
            try:
                ann = cvat.session.get(f"http://localhost:8181/api/tasks/{t['id']}/annotations").json()
                n_tracks = len(ann.get("tracks", []))
                if n_tracks > 0:
                    annotated_tasks.append({
                        "id": t["id"],
                        "name": t["name"],
                        "frames": t["size"],
                        "tracks": n_tracks,
                        "project": t.get("project_name", ""),
                    })
            except Exception:
                pass

        if not annotated_tasks:
            inputs.str(
                "info",
                label="No annotated CVAT 3D tasks found.",
                description="Send clips to CVAT and annotate them first.",
            )
            return types.Property(inputs)

        # Group tasks by project for project-level fetch option
        from collections import defaultdict
        projects = defaultdict(list)
        for t in annotated_tasks:
            projects[t["project"]].append(t)

        choices = types.RadioGroup()

        # Add project-level options first
        for proj_name in sorted(projects.keys()):
            proj_tasks = projects[proj_name]
            if len(proj_tasks) > 1:
                label = f"All tasks in {proj_name} ({len(proj_tasks)} tasks)"
                choices.add_choice(f"project:{proj_name}", label=label)

        # Add individual task options
        for t in annotated_tasks:
            label = f"{t['name']} — {t['tracks']} tracks, {t['frames']} frames ({t['project']})"
            choices.add_choice(str(t["id"]), label=label)

        inputs.enum(
            "task_id",
            choices.values(),
            label="CVAT task to fetch",
            description="Select the annotated CVAT 3D task or entire project to fetch back",
            required=True,
            view=choices,
        )
        return types.Property(inputs)

    def _fetchback_single_task(self, task_id, cvat, cvat_pw):
        """Fetch annotations for a single CVAT task. Returns a result dict."""
        import subprocess

        task_resp = cvat.session.get(f"http://localhost:8181/api/tasks/{task_id}").json()
        task_name = task_resp.get("name", "")

        jobs_resp = cvat.session.get("http://localhost:8181/api/jobs", params={"task_id": task_id}).json()
        jobs = jobs_resp.get("results", [])
        if not jobs:
            return {"status": "no jobs found for task", "clip_id": None, "cuboids_3d": 0, "detections_2d": 0, "frames_with_detections": 0, "fetchback_json": ""}
        job_id = jobs[0]["id"]

        # Extract clip_id from task name (format: "{task_name}_{clip_id[:8]}")
        clip_id_short = task_name.split("_")[-1]
        export_dirs = list(Path(self.EXPORT_ROOT).rglob(f"{clip_id_short}*"))
        clip_id = None
        ncore_clip_id = None
        for d in export_dirs:
            if d.is_dir() and len(d.name) > 8:
                clip_id = d.name
                ncore_clip_id = f"pai_{clip_id}"
                break

        if not clip_id:
            return {"status": f"could not find export dir for {clip_id_short}", "clip_id": None, "cuboids_3d": 0, "detections_2d": 0, "frames_with_detections": 0, "fetchback_json": ""}

        if not _CLIP_ID_RE.match(clip_id):  # ARCC BSC1: allowlist before clip_id reaches path/argv
            return {"status": f"invalid clip_id: {clip_id!r}", "clip_id": None, "cuboids_3d": 0, "detections_2d": 0, "frames_with_detections": 0, "fetchback_json": ""}

        # Run cvat_fetchback.py via subprocess
        output_path = Path(self.EXPORT_ROOT) / "fetchback" / f"{clip_id}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fetchback_script = "/opt/fiftyone/app/plugins/av-search/cvat_fetchback.py"
        cmd = [
            "/opt/fiftyone/venv/bin/python3", fetchback_script,
            "--clip-id", ncore_clip_id,
            "--ncore-dir", self.NCORE_DIR,
            "--cvat-url", "http://localhost:8181",
            "--cvat-user", "admin",
            "--cvat-pass", cvat_pw,
            "--job-id", str(job_id),
            "--output", str(output_path),
        ]

        logger.info("Running fetchback for clip %s (job %d)", clip_id, job_id)
        # list args (shell=False); clip_id allowlist-validated above (ARCC BSC1).
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)  # nosec B603  # list args, validated input  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit

        if proc.returncode != 0:
            return {"status": f"fetchback failed: {proc.stderr[-300:]}", "clip_id": clip_id, "cuboids_3d": 0, "detections_2d": 0, "frames_with_detections": 0, "fetchback_json": ""}

        # Parse results
        try:
            results = json.loads(output_path.read_text())
            n_cuboids = results.get("total_cuboids_3d", 0)
            n_detections = results.get("total_detections_2d", 0)
        except Exception as e:
            return {"status": f"failed to parse fetchback results: {e}", "clip_id": clip_id, "cuboids_3d": 0, "detections_2d": 0, "frames_with_detections": 0, "fetchback_json": ""}

        # Compute per-clip frame offset (LiDAR frame 0 -> video frame N)
        video_path = Path("/opt/fiftyone/s3curate/av-curate-output/clips") / f"{clip_id}.mp4"
        # Find the CVAT export dir containing related_images
        cvat_export_dir = None
        for batch_dir in Path(self.EXPORT_ROOT).iterdir():
            candidate = batch_dir / clip_id / ncore_clip_id
            if candidate.is_dir():
                cvat_export_dir = candidate
                break

        offset = 1  # default fallback (old behavior)
        if cvat_export_dir and video_path.exists():
            try:
                offset = compute_frame_offset(cvat_export_dir, video_path)
                logger.info("Computed frame offset=%d for clip %s", offset, clip_id)
            except Exception as e:
                logger.warning("Frame offset computation failed for %s, using offset=1: %s", clip_id, e)
        else:
            logger.warning("Missing export dir or video for %s, using offset=1", clip_id)

        # Load front_wide 2D detections onto existing FiftyOne video sample
        import fiftyone as fo
        ds = fo.load_dataset(os.environ.get("FIFTYONE_DATASET_NAME", "av-clips"))
        sample_view = ds.match(F("clip_id") == clip_id)
        loaded_frames = 0

        if len(sample_view) > 0:
            sample = sample_view.first()

            # Get video dimensions for bbox normalization
            if sample.metadata is None:
                sample.compute_metadata()
                sample.save()
            img_w = sample.metadata.frame_width or 1920
            img_h = sample.metadata.frame_height or 1080

            # Build per-track keyframe data for interpolation
            # {track_key: [(video_frame, [rel_x, rel_y, rel_w, rel_h])]}
            from collections import defaultdict
            track_keyframes = defaultdict(list)

            for frame_data in results.get("frames", []):
                frame_idx = frame_data["frame_idx"]
                video_frame = frame_idx * 3 + offset  # 10Hz LiDAR → 30fps video, per-clip offset
                front_dets = frame_data.get("detections_2d", {}).get("front_wide", [])

                for det in front_dets:
                    x1, y1, x2, y2 = det["bbox"]
                    rel_x = max(0, x1 / img_w)
                    rel_y = max(0, y1 / img_h)
                    rel_w = min(1 - rel_x, (x2 - x1) / img_w)
                    rel_h = min(1 - rel_y, (y2 - y1) / img_h)
                    if rel_w > 0 and rel_h > 0:
                        key = (det["label"], det.get("track_id", ""))
                        track_keyframes[key].append((video_frame, [rel_x, rel_y, rel_w, rel_h]))

            # Interpolate: for each track, fill intermediate frames between keyframes
            # frame_detections: {video_frame: [fo.Detection, ...]}
            frame_detections = defaultdict(list)

            for (label, track_id), keyframes in track_keyframes.items():
                keyframes.sort(key=lambda x: x[0])
                for i in range(len(keyframes)):
                    vf, bbox = keyframes[i]
                    frame_detections[vf].append(fo.Detection(
                        label=label, bounding_box=list(bbox), interpolated=False,
                    ))

                    # Interpolate to next keyframe
                    if i + 1 < len(keyframes):
                        vf_next, bbox_next = keyframes[i + 1]
                        gap = vf_next - vf
                        for mid in range(1, gap):
                            t = mid / gap
                            interp_bbox = [
                                bbox[j] + t * (bbox_next[j] - bbox[j]) for j in range(4)
                            ]
                            frame_detections[vf + mid].append(fo.Detection(
                                label=label, bounding_box=interp_bbox, interpolated=True,
                            ))

            # Write all frames
            for vf in sorted(frame_detections.keys()):
                sample[vf]["cvat_detections"] = fo.Detections(detections=frame_detections[vf])
                loaded_frames += 1

            sample["ncore_v4_annotated"] = True
            sample.save()
            logger.info("Loaded %d frames of detections onto sample %s", loaded_frames, clip_id)

            # Update AOSS av-clips-metadata
            try:
                aoss_client = _get_client()
                r = aoss_client.search(
                    index=INDEX_METADATA,
                    body={"size": 1, "query": {"term": {"clip_id": clip_id}}},
                )
                hits = r.get("hits", {}).get("hits", [])
                if hits:
                    doc = hits[0]["_source"]
                    doc["ncore_v4_annotated"] = True
                    doc_id = hits[0]["_id"]
                    # atomic upsert (was delete+index which risked data loss on crash between ops)
                    aoss_client.index(index=INDEX_METADATA, id=doc_id, body=doc)
                    logger.info("Set ncore_v4_annotated=True in AOSS for %s", clip_id)
            except Exception as e:
                logger.warning("AOSS update failed for %s: %s", clip_id, e)
        else:
            logger.warning("Sample not found for clip_id %s", clip_id)

        return {
            "status": "ok",
            "clip_id": clip_id,
            "cuboids_3d": n_cuboids,
            "detections_2d": n_detections,
            "frames_with_detections": loaded_frames,
            "fetchback_json": str(output_path),
        }

    def execute(self, ctx):
        task_id_str = ctx.params.get("task_id", "")
        if not task_id_str:
            return {"status": "no task selected", "cuboids_3d": 0, "detections_2d": 0}

        # Get CVAT password for API auth
        try:
            cvat_pw = get_param("/idp/credentials/fiftyone-dcv-password")
        except Exception:
            return {"status": "could not read CVAT password from SSM", "cuboids_3d": 0, "detections_2d": 0}

        cvat = CVATClient()

        # Project-level fetchback: loop over all tasks in the project
        if task_id_str.startswith("project:"):
            project_name = task_id_str[len("project:"):]
            # Fetch all tasks in this project
            r = cvat.session.get("http://localhost:8181/api/tasks", params={"sort": "-id", "page_size": 200})
            all_tasks = r.json().get("results", [])
            project_task_ids = []
            for t in all_tasks:
                if t.get("project_name", "") == project_name:
                    try:
                        ann = cvat.session.get(f"http://localhost:8181/api/tasks/{t['id']}/annotations").json()
                        if len(ann.get("tracks", [])) > 0:
                            project_task_ids.append(t["id"])
                    except Exception:
                        pass

            if not project_task_ids:
                return {"status": f"no annotated tasks in project {project_name}", "cuboids_3d": 0, "detections_2d": 0}

            total_cuboids = 0
            total_detections = 0
            total_frames = 0
            successes = 0
            failures = 0
            clip_ids = []

            for tid in project_task_ids:
                result = self._fetchback_single_task(tid, cvat, cvat_pw)
                if result["status"] == "ok":
                    successes += 1
                    total_cuboids += result["cuboids_3d"]
                    total_detections += result["detections_2d"]
                    total_frames += result["frames_with_detections"]
                    if result["clip_id"]:
                        clip_ids.append(result["clip_id"])
                else:
                    failures += 1
                    logger.warning("Fetchback failed for task %d: %s", tid, result["status"])

            return {
                "status": f"project {project_name}: {successes} ok, {failures} failed",
                "cuboids_3d": total_cuboids,
                "detections_2d": total_detections,
                "frames_with_detections": total_frames,
                "fetchback_json": f"{successes} clips: {', '.join(clip_ids)}",
            }

        # Single task fetchback
        task_id = int(task_id_str)
        result = self._fetchback_single_task(task_id, cvat, cvat_pw)
        return {
            "status": result["status"],
            "cuboids_3d": result["cuboids_3d"],
            "detections_2d": result["detections_2d"],
            "frames_with_detections": result["frames_with_detections"],
            "fetchback_json": result["fetchback_json"],
        }

    def resolve_output(self, ctx):
        outputs = types.Object()
        outputs.str("status", label="Status")
        outputs.int("cuboids_3d", label="3D cuboids fetched")
        outputs.int("detections_2d", label="2D detections (front_wide projected)")
        outputs.int("frames_with_detections", label="Video frames with detections")
        outputs.str("fetchback_json", label="Results JSON")
        return types.Property(outputs)


def register(plugin):
    plugin.register(AVSearch)
    plugin.register(NCoreTrigger)
    plugin.register(NCoreStatus)
    plugin.register(ViewIn3D)
    plugin.register(AVTagFilter)
    plugin.register(CVATAnnotate)
    plugin.register(CVATFetchAnnotations)
    plugin.register(NuRecTrigger)
    plugin.register(TransferTrigger)


class NCoreTrigger(foo.Operator):
    """
    Trigger the NCore V4 conversion pipeline for selected clips (or current view).
    Reads the Step Functions ARN from SSM at runtime — no hardcoded ARNs.
    API contract: POST {"clip_ids": [...]} → states:StartExecution.
    """

    @property
    def config(self):
        return foo.OperatorConfig(
            name="ncore_trigger",
            label="Convert to NCore V4",
            description="Trigger NCore V4 (.zarr.itar) conversion for selected clips via Step Functions",
            icon="rocket_launch",
        )

    def resolve_placement(self, ctx):
        return types.Placement(
            types.Places.SAMPLES_GRID_SECONDARY_ACTIONS,
            types.Button(
                label="Convert to NCore V4",
                icon="rocket_launch",
                prompt=True,
            ),
        )

    def resolve_input(self, ctx):
        # Check NCore availability upfront — better UX than showing confirm then failing
        try:
            _get_state_machine_arn()
            ncore_available = True
        except RuntimeError:
            ncore_available = False

        inputs = types.Object()

        if not ncore_available:
            inputs.str(
                "confirm",
                label="⚠️ NCore pipeline not deployed",
                description="Deploy the ncore module first, then retry. Type 'ok' to dismiss.",
                default="",
            )
            return types.Property(inputs)

        # NCore is live — show normal confirmation
        if ctx.selected:
            clip_ids = ctx.dataset.select(ctx.selected).values("clip_id")
            source = "selected"
        else:
            clip_ids = ctx.view.values("clip_id")
            source = "current view"

        clip_ids = [c for c in clip_ids if c]
        n = len(clip_ids)

        inputs.str(
            "confirm",
            label=f"Submit {n} clip{'s' if n != 1 else ''} from {source} to NCore V4 pipeline?",
            description="Type 'yes' to confirm",
            required=True,
        )
        return types.Property(inputs)

    def execute(self, ctx):
        confirm = ctx.params.get("confirm", "").strip().lower()
        if confirm != "yes":
            return {"status": "cancelled", "clip_count": 0, "execution_arn": ""}

        # Resolve clip IDs — selected takes priority over view
        if ctx.selected:
            clip_ids = ctx.dataset.select(ctx.selected).values("clip_id")
        else:
            clip_ids = ctx.view.values("clip_id")
        clip_ids = [c for c in clip_ids if c]

        if not clip_ids:
            return {"status": "no clips resolved", "clip_count": 0, "execution_arn": ""}

        # Read ARN from SSM — soft dependency, fail gracefully if NCore not deployed
        try:
            arn = _get_state_machine_arn()
        except RuntimeError as e:
            return {
                "status": f"NCore pipeline not deployed — deploy the ncore module first.",
                "clip_count": 0,
                "execution_arn": "",
            }

        # NCore reads directly from curate-source bucket (ncore_input_source=curate).
        # No staging/copy needed — the SSM wiring handles bucket resolution.
        execution_arn = start_sfn(NCORE_SFN_SSM, {"clip_ids": clip_ids})
        logger.info("NCore pipeline started: %s (%d clips)", execution_arn, len(clip_ids))

        return {
            "status": "submitted",
            "clip_count": len(clip_ids),
            "execution_arn": execution_arn,
        }

    def resolve_output(self, ctx):
        outputs = types.Object()
        outputs.str("status", label="Status")
        outputs.int("clip_count", label="Clips submitted")
        outputs.str("execution_arn", label="Execution ARN")
        return types.Property(outputs)


class NCoreStatus(foo.Operator):
    """
    Check NCore V4 conversion status for clips in the current view.
    Runs immediately (no input dialog), shows SFN execution status + AOSS counts
    in the output panel. Writes ncore_v4_ready + ncore_zarr_path onto each sample.
    """

    @property
    def config(self):
        return foo.OperatorConfig(
            name="ncore_status",
            label="NCore V4 Status",
            description="Check NCore V4 conversion status for clips in the current view",
            icon="verified",
        )

    def resolve_placement(self, ctx):
        return types.Placement(
            types.Places.SAMPLES_GRID_SECONDARY_ACTIONS,
            types.Button(
                label="NCore V4 Status",
                icon="verified",
                prompt=False,
            ),
        )

    def execute(self, ctx):
        clip_ids = [c for c in ctx.view.values("clip_id") if c]
        total = len(clip_ids)

        if not clip_ids:
            return {"pipeline_status": "N/A", "summary": "No clips in current view.",
                    "ready": 0, "pending": 0, "total": 0}

        # Fetch recent SFN executions
        _icon = {"RUNNING": "⏳", "SUCCEEDED": "✅", "FAILED": "❌", "ABORTED": "⛔"}
        exec_lines = []
        try:
            arn = _get_state_machine_arn()
            sfn_client = boto3.client("stepfunctions")
            execs = sfn_client.list_executions(stateMachineArn=arn, maxResults=5)["executions"]
            for ex in execs:
                age_min = int((time.time() - ex["startDate"].timestamp()) / 60)
                exec_lines.append(f"{_icon.get(ex['status'], '❓')} {ex['status']} — {age_min}m ago")
            if not execs:
                exec_lines.append("No executions found.")
        except RuntimeError:
            exec_lines.append("⚠️ NCore pipeline not deployed")
        except Exception as e:
            exec_lines.append(f"⚠️ Could not fetch executions: {e}")

        pipeline_status = "  |  ".join(exec_lines)

        # Query AOSS ncore-conversions index
        status_map = _query_ncore_status(clip_ids)
        ready_set = {cid for cid, s in status_map.items() if s["status"] == "success"}

        # Write NCore fields onto each sample (no view reset)
        ncore_mounted = os.path.isdir(NCORE_MOUNT)
        for sample in ctx.view.select_fields(["clip_id"]).iter_samples(autosave=True, progress=False):
            cid = sample.get_field("clip_id")
            if cid and cid in status_map:
                info = status_map[cid]
                is_ready = info["status"] == "success"
                sample["ncore_v4_ready"]            = is_ready
                sample["ncore_zarr_path"]           = info.get("zarr_path") or ""
                sample["ncore_output_size_mb"]      = info.get("output_size_mb")
                sample["ncore_camera_frames"]       = info.get("camera_frames")
                sample["ncore_cuboid_observations"] = info.get("cuboid_observations")
                sample["ncore_validation_passed"]   = info.get("validation_passed")
                # Projection image via Mountpoint — graceful if NCore bucket not mounted
                if is_ready and ncore_mounted:
                    proj = f"{NCORE_MOUNT}/ncore-v4-validation/pai_{cid}/projection_images/000000.png"
                    sample["ncore_projection_image"] = proj if os.path.exists(proj) else ""
                else:
                    sample["ncore_projection_image"] = ""
            elif cid:
                sample["ncore_v4_ready"]            = False
                sample["ncore_zarr_path"]           = ""
                sample["ncore_projection_image"]    = ""

        ready = len(ready_set)
        pending = total - ready

        if ready == 0:
            summary = f"None of the {total} clips converted yet — pipeline may still be running."
        elif ready == total:
            summary = f"All {total} clips converted to NCore V4. ✅"
        else:
            summary = f"{ready}/{total} clips converted."

        results = {"pipeline_status": pipeline_status, "summary": summary,
                   "ready": ready, "pending": pending, "total": total,
                   "ncore_mounted": ncore_mounted}
        # Explicitly show output panel — required for prompt=False operators
        ctx.ops.show_output(self.resolve_output(ctx).to_json(), results)
        return results

    def resolve_output(self, ctx):
        outputs = types.Object()
        outputs.str("pipeline_status", label="Pipeline executions")
        outputs.str("summary",         label="AOSS result")
        outputs.int("ready",           label="✅ NCore V4 ready")
        outputs.int("pending",         label="Not converted")
        outputs.int("total",           label="Total clips checked")
        outputs.bool("ncore_mounted",  label="NCore Mountpoint active")
        return types.Property(outputs)


def _get_instance_ip() -> str:
    """Fetch public IPv4 from EC2 IMDSv2 endpoint."""
    try:
        token = _imds_get_token()
        ip_req = urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/public-ipv4",
            headers={"X-aws-ec2-metadata-token": token},
        )
        return urllib.request.urlopen(ip_req, timeout=2).read().decode().strip()  # nosec B310  # static IMDS endpoint (169.254.169.254), IMDSv2 token-authed
    except Exception:
        return "localhost"


def _get_key_name() -> str:
    """Fetch EC2 key pair name from IMDSv2 metadata."""
    try:
        token = _imds_get_token()
        req = urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/public-keys/",
            headers={"X-aws-ec2-metadata-token": token},
        )
        # Response format: "0=KeyName"
        resp = urllib.request.urlopen(req, timeout=2).read().decode().strip()  # nosec B310  # static IMDS endpoint (169.254.169.254), IMDSv2 token-authed
        return resp.split("=", 1)[1] if "=" in resp else "id_rsa"
    except Exception:
        return "id_rsa"


def _imds_get_token() -> str:
    """Get IMDSv2 session token."""
    token_req = urllib.request.Request(
        "http://169.254.169.254/latest/api/token",
        headers={"X-aws-ec2-metadata-token-ttl-seconds": "10"},
        method="PUT",
    )
    return urllib.request.urlopen(token_req, timeout=2).read().decode().strip()  # nosec B310  # static IMDS endpoint (169.254.169.254), IMDSv2 token-authed



class ViewIn3D(foo.Operator):
    """Launch the viser 3D viewer for a NCore V4 converted clip.

    Picks the clip to view in this order:
      1. First selected sample that has ncore_v4_ready=True
      2. First sample in the current view that has ncore_v4_ready=True
    Then launches viewer.py as a background daemon and shows the access URL.
    """

    @property
    def config(self):
        return foo.OperatorConfig(
            name="view_in_3d",
            label="View in 3D 🔭",
            description="Launch viser 3D viewer for the selected NCore V4 clip",
        )

    def resolve_placement(self, ctx):
        return types.Placement(
            types.Places.SAMPLES_GRID_SECONDARY_ACTIONS,
            types.Button(
                label="View in 3D",
                icon="view_in_ar",
                prompt=False,
            ),
        )

    def execute(self, ctx):
        import fiftyone as fo

        # ── Find a ready clip ─────────────────────────────────────────────────
        clip_id = None

        # 1. Selected samples first
        for sid in (ctx.selected or []):
            try:
                s = ctx.dataset[sid]
                if s.get_field("ncore_v4_ready"):
                    clip_id = s.get_field("clip_id")
                    break
            except Exception:
                continue

        # 2. First ready clip in current view
        if not clip_id:
            try:
                view = ctx.view.match(fo.ViewField("ncore_v4_ready") == True).limit(1)
                for s in view.select_fields(["clip_id"]).iter_samples():
                    clip_id = s.get_field("clip_id")
                    break
            except Exception:
                pass

        if not clip_id:
            results = {
                "status": "❌ No NCore V4 ready clips in current view.",
                "hint":   "Run NCore V4 Status first to mark converted clips.",
                "url": "", "tunnel": "", "clip_id": "",
            }
            ctx.ops.show_output(self.resolve_output(ctx).to_json(), results)
            return results

        if not _CLIP_ID_RE.match(str(clip_id)):  # ARCC BSC1: allowlist before clip_id reaches path/argv
            results = {
                "status": f"❌ Invalid clip_id: {clip_id!r}",
                "hint":   "clip_id failed allowlist validation (ARCC BSC1).",
                "url": "", "tunnel": "", "clip_id": clip_id,
            }
            ctx.ops.show_output(self.resolve_output(ctx).to_json(), results)
            return results

        # ── Verify mount + meta file ──────────────────────────────────────────
        if not os.path.isdir(NCORE_MOUNT):
            results = {
                "status": f"❌ NCore mount not found at {NCORE_MOUNT}.",
                "hint":   "NCore output bucket is not mounted (bootstrap may need to run install_viser.sh).",
                "url": "", "tunnel": "", "clip_id": clip_id,
            }
            ctx.ops.show_output(self.resolve_output(ctx).to_json(), results)
            return results

        meta_path = os.path.join(NCORE_MOUNT, "ncore-v4", f"pai_{clip_id}", f"pai_{clip_id}.json")
        if not os.path.exists(meta_path):
            results = {
                "status": f"❌ Meta file not found for clip {clip_id[:8]}…",
                "hint":   f"Expected: {meta_path}",
                "url": "", "tunnel": "", "clip_id": clip_id,
            }
            ctx.ops.show_output(self.resolve_output(ctx).to_json(), results)
            return results

        # ── Launch viewer daemon ──────────────────────────────────────────────
        import sys
        try:
            # list args (shell=False); clip_id allowlist-validated above (ARCC BSC1).
            proc = subprocess.run(  # nosec B603  # list args, validated input  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
                [sys.executable, VIEWER_PY,
                 "--clip-id", clip_id,
                 "--port",    str(VIEWER_PORT),
                 "--daemon"],
                capture_output=True, text=True, timeout=15,
            )
            if proc.returncode != 0:
                results = {
                    "status": f"❌ Viewer failed to start.",
                    "hint":   proc.stderr[:300] or proc.stdout[:300],
                    "url": "", "tunnel": "", "clip_id": clip_id,
                }
                ctx.ops.show_output(self.resolve_output(ctx).to_json(), results)
                return results
        except Exception as e:
            results = {
                "status": f"❌ Could not launch viewer: {e}",
                "hint": "Check that install_viser.sh ran during bootstrap.",
                "url": "", "tunnel": "", "clip_id": clip_id,
            }
            ctx.ops.show_output(self.resolve_output(ctx).to_json(), results)
            return results

        # ── Report back ───────────────────────────────────────────────────────
        # Viewer is reached over the DCV session / SSH tunnel on the workstation,
        # so advertise localhost rather than the instance's public IP.
        url = f"http://localhost:{VIEWER_PORT}"

        results = {
            "status":  f"✅ Viewer running — clip {clip_id[:8]}…",
            "hint":    "⚠️ Once the viewer is live, refresh the browser to calibrate the view.",
            "url":     url,
            "clip_id": clip_id,
        }
        ctx.ops.show_output(self.resolve_output(ctx).to_json(), results)
        return results

    def resolve_output(self, ctx):
        outputs = types.Object()
        outputs.str("status",  label="Status")
        outputs.str("hint",    label="")
        outputs.str("clip_id", label="Clip ID")
        outputs.str("url",     label="URL")
        return types.Property(outputs)



# FO NuRecTrigger operator
class NuRecTrigger(foo.Operator):
    """Trigger the NuRec rendering pipeline for selected clips via Step Functions."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="nurec_trigger",
            label="Trigger NuRec Rendering",
            description="Trigger NuRec rendering for selected clips via Step Functions",
            icon="rocket_launch",
        )

    def resolve_placement(self, ctx):
        return types.Placement(
            types.Places.SAMPLES_GRID_SECONDARY_ACTIONS,
            types.Button(label="Trigger NuRec Rendering", icon="rocket_launch", prompt=True),
        )

    def resolve_input(self, ctx):
        try:
            _get_nurec_state_machine_arn()
            available = True
        except RuntimeError:
            available = False

        inputs = types.Object()

        if not available:
            inputs.str(
                "confirm",
                label="⚠️ NuRec pipeline not deployed",
                description="Deploy the nurec module first, then retry. Type 'ok' to dismiss.",
                default="",
            )
            return types.Property(inputs)

        if ctx.selected:
            clip_ids = ctx.dataset.select(ctx.selected).values("clip_id")
            source = "selected"
        else:
            clip_ids = ctx.view.values("clip_id")
            source = "current view"

        clip_ids = [c for c in clip_ids if c]
        n = len(clip_ids)

        inputs.str(
            "confirm",
            label=f"Submit {n} clip{'s' if n != 1 else ''} from {source} to NuRec pipeline?",
            description="Type 'yes' to confirm",
            required=True,
        )
        return types.Property(inputs)

    def execute(self, ctx):
        confirm = ctx.params.get("confirm", "").strip().lower()
        if confirm != "yes":
            return {"status": "cancelled", "clip_count": 0, "execution_arn": ""}

        if ctx.selected:
            clip_ids = ctx.dataset.select(ctx.selected).values("clip_id")
        else:
            clip_ids = ctx.view.values("clip_id")
        clip_ids = [c for c in clip_ids if c]

        if not clip_ids:
            return {"status": "no clips resolved", "clip_count": 0, "execution_arn": ""}

        try:
            _get_nurec_state_machine_arn()
        except RuntimeError:
            return {"status": "NuRec pipeline not deployed — deploy the nurec module first.", "clip_count": 0, "execution_arn": ""}

        # Stage NCore V4 data to NuRec input bucket before triggering.
        # NCore output: ncore-v4/pai_<clip_id>/pai_<clip_id>.*
        # NuRec expects: ncore-v4/<clip_id>/pai_<clip_id>.*
        copied = self._stage_clips_for_nurec(clip_ids)
        logger.info("Staged %d objects for NuRec", copied)

        execution_arn = start_sfn(NUREC_SFN_SSM, {"clip_ids": clip_ids})
        logger.info("NuRec pipeline started: %s (%d clips)", execution_arn, len(clip_ids))

        return {"status": "submitted", "clip_count": len(clip_ids), "copied_objects": copied, "execution_arn": execution_arn}

    @staticmethod
    def _stage_clips_for_nurec(clip_ids: list) -> int:
        """Copy NCore V4 clips from ncore-output to nurec-input bucket.

        Strips pai_ from the folder path but preserves it in filenames
        (the .json manifest references files by their pai_ names).
        """
        s3 = boto3.client("s3", region_name=AWS_REGION)
        src_bucket = get_param(NUCORE_OUTPUT_BUCKET_SSM)
        dst_bucket = get_param(NUREC_INPUT_BUCKET_SSM)
        total = 0
        for clip_id in clip_ids:
            src_prefix = f"ncore-v4/pai_{clip_id}/"
            dst_prefix = f"ncore-v4/{clip_id}/"
            paginator = s3.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=src_bucket, Prefix=src_prefix):
                for obj in page.get("Contents", []):
                    src_key = obj["Key"]
                    filename = src_key[len(src_prefix):]
                    s3.copy_object(
                        CopySource={"Bucket": src_bucket, "Key": src_key},
                        Bucket=dst_bucket,
                        Key=dst_prefix + filename,
                    )
                    total += 1
            logger.info("Staged clip %s (%s -> %s)", clip_id, src_prefix, dst_prefix)
        return total

    def resolve_output(self, ctx):
        outputs = types.Object()
        outputs.str("status", label="Status")
        outputs.int("clip_count", label="Clips submitted")
        outputs.str("execution_arn", label="Execution ARN")
        return types.Property(outputs)


# FO TransferTrigger operator
# Available weather variants (match configs bucket JSON filenames)
TRANSFER_WEATHER_VARIANTS = [
    ("rain", "🌧️ Rain"),
    ("snow", "❄️ Snow"),
    ("night", "🌙 Night"),
    ("fog", "🌫️ Fog"),
    ("golden_hour", "🌅 Golden Hour"),
    ("overcast", "☁️ Overcast"),
]


class TransferTrigger(foo.Operator):
    """Trigger the Transfer weather augmentation pipeline for selected clips.

    Generates photorealistic weather variants (rain, snow, night, etc.) from
    NCore V4 clips using Cosmos Transfer 2.5. Users select weather conditions
    and the pipeline handles preprocessing, inference, and optional multiview.
    """

    @property
    def config(self):
        return foo.OperatorConfig(
            name="transfer_trigger",
            label="Trigger Transfer",
            description="Generate weather-augmented video variants for selected clips",
            icon="rocket_launch",
        )

    def resolve_placement(self, ctx):
        return types.Placement(
            types.Places.SAMPLES_GRID_SECONDARY_ACTIONS,
            types.Button(label="Trigger Transfer", icon="rocket_launch", prompt=True),
        )

    def resolve_input(self, ctx):
        try:
            _get_transfer_state_machine_arn()
            available = True
        except RuntimeError:
            available = False

        inputs = types.Object()

        if not available:
            inputs.str(
                "not_deployed",
                label="⚠️ Transfer pipeline not deployed",
                description="Deploy the transfer module first, then retry. Type 'ok' to dismiss.",
                default="",
            )
            return types.Property(inputs)

        if ctx.selected:
            clip_ids = ctx.dataset.select(ctx.selected).values("clip_id")
            source = "selected"
        else:
            clip_ids = ctx.view.values("clip_id")
            source = "current view"

        clip_ids = [c for c in clip_ids if c]
        n = len(clip_ids)

        if n == 0:
            inputs.str(
                "no_clips",
                label="⚠️ No clips in selection",
                description="Select clips or apply a view filter first.",
                default="",
            )
            return types.Property(inputs)

        inputs.message(
            "header",
            label=f"🎬 {n} clip{'s' if n != 1 else ''} from {source}",
        )

        # Weather selection (multi-select checkboxes)
        for variant_key, variant_label in TRANSFER_WEATHER_VARIANTS:
            inputs.bool(
                f"weather_{variant_key}",
                label=variant_label,
                default=False,
            )

        inputs.int(
            "duration_sec",
            label="Duration (seconds)",
            description="Clip duration in seconds (max 10).",
            default=10,
        )
        inputs.enum(
            "num_steps",
            values=["4", "35"],
            label="Inference steps",
            default="35",
            description="4 = distilled/fast (~2 min), 35 = full quality (~8 min)",
        )
        inputs.int(
            "guidance",
            label="Guidance scale (1–7)",
            description="Prompt guidance strength (higher = more stylized, max 7)",
            default=5,
        )
        inputs.int(
            "seed",
            label="Random seed",
            description="For reproducibility (default: 42)",
            default=42,
        )
        inputs.str(
            "confirm",
            label="Type 'yes' to submit",
            required=True,
        )
        return types.Property(inputs)

    def execute(self, ctx):
        if ctx.params.get("not_deployed") is not None:
            return {"status": "not_deployed", "clip_count": 0, "execution_arn": ""}
        if ctx.params.get("no_clips") is not None:
            return {"status": "no_clips", "clip_count": 0, "execution_arn": ""}

        confirm = ctx.params.get("confirm", "").strip().lower()
        if confirm != "yes":
            return {"status": "cancelled", "clip_count": 0, "execution_arn": ""}

        if ctx.selected:
            clip_ids = ctx.dataset.select(ctx.selected).values("clip_id")
        else:
            clip_ids = ctx.view.values("clip_id")
        clip_ids = [c for c in clip_ids if c]

        if not clip_ids:
            return {"status": "no clips resolved", "clip_count": 0, "execution_arn": ""}

        weather_variants = [
            key for key, _ in TRANSFER_WEATHER_VARIANTS
            if ctx.params.get(f"weather_{key}", False)
        ]
        if not weather_variants:
            return {"status": "error: select at least one weather variant", "clip_count": 0, "execution_arn": ""}

        try:
            _get_transfer_state_machine_arn()
        except RuntimeError:
            return {"status": "Transfer pipeline not deployed.", "clip_count": 0, "execution_arn": ""}

        duration_sec = ctx.params.get("duration_sec", 10)
        num_steps = int(ctx.params.get("num_steps", "35"))
        guidance = min(int(ctx.params.get("guidance", 5)), 7)
        seed = ctx.params.get("seed", 42)
        num_input_frames = min(duration_sec * 8, 80)

        sfn_input = {
            "clip_ids": clip_ids,
            "weather_variants": weather_variants,
            "multiview": False,
            "duration_sec": duration_sec,
            "num_input_frames": num_input_frames,
            "num_steps": num_steps,
            "guidance": guidance,
            "seed": seed,
        }

        # Stage NCore V4 data to Transfer input bucket before triggering.
        # NCore output:  ncore-v4/pai_<clip_id>/pai_<clip_id>.ncore4-<sensor>.zarr.itar
        # Transfer input: ncore-v4/<clip_id>/<clip_id>.ncore4-<sensor>.zarr.itar
        staged = self._stage_clips_for_transfer(clip_ids)
        logger.info("Staged %d objects for Transfer", staged)

        execution_arn = start_sfn(TRANSFER_SFN_SSM, sfn_input)
        logger.info(
            "Transfer pipeline started: %s (%d clips × %d weathers, steps=%d)",
            execution_arn, len(clip_ids), len(weather_variants), num_steps,
        )

        return {
            "status": "submitted",
            "clip_count": len(clip_ids),
            "weather_variants": weather_variants,
            "num_steps": num_steps,
            "execution_arn": execution_arn,
        }

    @staticmethod
    def _stage_clips_for_transfer(clip_ids: list) -> int:
        """Copy NCore V4 clips from ncore-output to transfer-input bucket.

        NCore output path:   ncore-v4/pai_<clip_id>/pai_<clip_id>.ncore4-<sensor>.zarr.itar
        Transfer input path: ncore-v4/<clip_id>/<clip_id>.ncore4-<sensor>.zarr.itar

        Both the folder prefix AND filenames have pai_ stripped.
        """
        s3 = boto3.client("s3", region_name=AWS_REGION)
        src_bucket = get_param(NUCORE_OUTPUT_BUCKET_SSM)
        dst_bucket = get_param(TRANSFER_INPUT_BUCKET_SSM)
        total = 0
        for clip_id in clip_ids:
            src_prefix = f"ncore-v4/pai_{clip_id}/"
            dst_prefix = f"ncore-v4/{clip_id}/"
            paginator = s3.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=src_bucket, Prefix=src_prefix):
                for obj in page.get("Contents", []):
                    src_key = obj["Key"]
                    # Strip pai_ from filename: pai_<id>.ncore4-* → <id>.ncore4-*
                    filename = src_key[len(src_prefix):].replace(f"pai_{clip_id}", clip_id, 1)
                    s3.copy_object(
                        CopySource={"Bucket": src_bucket, "Key": src_key},
                        Bucket=dst_bucket,
                        Key=dst_prefix + filename,
                    )
                    total += 1
            logger.info("Staged Transfer clip %s (%s -> %s)", clip_id, src_prefix, dst_prefix)
        return total

    def resolve_output(self, ctx):
        outputs = types.Object()
        outputs.str("status", label="Status")
        outputs.int("clip_count", label="Clips submitted")
        outputs.list("weather_variants", types.String(), label="Weather variants")
        outputs.int("num_steps", label="Inference steps")
        outputs.str("execution_arn", label="Execution ARN")
        return types.Property(outputs)

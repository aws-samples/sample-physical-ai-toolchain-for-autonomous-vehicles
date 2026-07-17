"""Simulation launch, status, and result endpoints."""

import asyncio
import csv
import json
import math
import subprocess
import tempfile
import time
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from services.alpasim_runner import AlpaSimRunner, RunStatus, SuiteRunner, REGION, OUTPUT_BUCKET

router = APIRouter(tags=["simulation"])

# Singleton runner — one sim at a time
runner = AlpaSimRunner()
suite_runner = SuiteRunner(runner)

# S3 client for fetching remote run data (regional endpoint for presigned URLs)
_s3 = boto3.client(
    "s3",
    region_name=REGION,
    config=boto3.session.Config(s3={"addressing_style": "virtual"}),
    endpoint_url=f"https://s3.{REGION}.amazonaws.com",
)


def _download_and_transcode_s3_video(s3_prefix: str, run_id: str) -> Path | None:
    """Download video from S3, transcode to H.264, return cached path (blocking)."""
    cache_dir = Path.home() / "alpasim-cache" / run_id
    h264_cached = cache_dir / "video_h264.mp4"
    if h264_cached.exists():
        return h264_cached

    # Find video key
    video_key = None
    try:
        paginator = _s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=OUTPUT_BUCKET, Prefix=f"{s3_prefix}/aggregate/videos/all/"):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(".mp4"):
                    video_key = obj["Key"]
                    break
            if video_key:
                break
    except ClientError:
        pass

    if not video_key:
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_path = cache_dir / "video_raw.mp4"
    try:
        _s3.download_file(OUTPUT_BUCKET, video_key, str(raw_path))
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_path), "-c:v", "libx264",
             "-preset", "fast", "-crf", "23", "-c:a", "aac",
             "-movflags", "+faststart", str(h264_cached)],
            check=True, capture_output=True, timeout=120,
        )
        raw_path.unlink(missing_ok=True)
        return h264_cached
    except Exception:
        if raw_path.exists():
            return raw_path  # fallback to raw mpeg4
        return None


def _get_s3_file(s3_prefix: str, relative_path: str) -> bytes | None:
    """Download a file from S3 run prefix. Returns None if not found."""
    key = f"{s3_prefix}/{relative_path}"
    try:
        resp = _s3.get_object(Bucket=OUTPUT_BUCKET, Key=key)
        return resp["Body"].read()
    except ClientError:
        return None


def _get_s3_video_url(s3_prefix: str) -> str | None:
    """Generate presigned URL for the video in an S3 run."""
    # Find video key
    try:
        paginator = _s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=OUTPUT_BUCKET, Prefix=f"{s3_prefix}/aggregate/videos/all/"):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(".mp4"):
                    # Generate presigned URL (1 hour)
                    url = _s3.generate_presigned_url(
                        "get_object",
                        Params={"Bucket": OUTPUT_BUCKET, "Key": obj["Key"]},
                        ExpiresIn=3600,
                    )
                    return url
    except ClientError:
        pass
    return None


def _get_s3_controller_csv(s3_prefix: str) -> str | None:
    """Download controller CSV from S3 and return as text."""
    try:
        paginator = _s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=OUTPUT_BUCKET, Prefix=f"{s3_prefix}/controller/"):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(".csv"):
                    resp = _s3.get_object(Bucket=OUTPUT_BUCKET, Key=obj["Key"])
                    return resp["Body"].read().decode("utf-8", errors="replace")
    except Exception:
        pass
    return None


class LaunchRequest(BaseModel):
    scene_id: str
    policy: str = "ar1"  # ar1, vavam
    nav_text: str = ""
    fixer_enabled: bool = False
    fixer_replicas: int = 1
    cfg_enabled: bool = False
    cfg_weight: float = 1.5  # CFG guidance weight: 1.0=neutral, 1.5=NVIDIA default, up to 3.0
    diffusion_temperature: float = 0.6
    traj_optimizer: bool = True  # Trajectory smoothing/comfort optimizer
    control_hz: int = 5  # Control/replanning frequency
    sim_duration: int = 10  # Sim duration in seconds (0=scene length, 10-30s)
    swap_assets: str = ""  # "orig:repl,orig:repl"
    exclude_objects: str = ""  # "107,106"


@router.post("/sim/launch", status_code=202)
async def launch_simulation(req: LaunchRequest):
    """Launch a new simulation. Returns 409 if one is already running."""
    if runner.is_running:
        raise HTTPException(
            status_code=409,
            detail="A simulation is already running. Only one at a time (GPU constraint).",
        )

    config = req.model_dump()
    try:
        run = await runner.launch(config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "run_id": run.run_id,
        "status": run.status.value,
        "scene_id": run.scene_id,
        "policy": run.policy,
    }


@router.get("/sim/status")
async def get_sim_status():
    """Get current and past run status."""
    return runner.get_status()


@router.get("/sim/{run_id}/result")
async def get_sim_result(run_id: str):
    """Get result details for a specific run."""
    result = runner.get_run_result(run_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return result


@router.post("/sim/cancel")
async def cancel_simulation():
    """Cancel the currently running simulation.

    Works even if the runner lost track of the process — force-kills
    Docker containers, manual driver, and run-alpasim.sh orphans.
    """
    cancelled = await runner.cancel()
    # Force-cleanup regardless: kill orphan docker containers + manual driver
    await asyncio.to_thread(_force_cleanup_sim)
    if not cancelled:
        # Runner had nothing to cancel, but we cleaned up orphans
        return {"status": "force_cleaned"}
    return {"status": "cancelled"}


def _force_cleanup_sim():
    """Kill Docker compose containers and manual driver from any orphaned sim."""
    import subprocess as sp
    # Stop all Docker containers (sim containers). Capture the id list first, then remove via
    # list-args (shell=False) so no shell parsing occurs. Command is fully static, no external
    # input (ARCC BSC1).
    try:
        _ps = sp.run(["docker", "ps", "-aq"], capture_output=True, text=True, timeout=15)  # nosec B603  # list args, static command
        _ids = _ps.stdout.split()
        if _ids:
            sp.run(["docker", "rm", "-f", *_ids], capture_output=True, timeout=15)  # nosec B603  # list args, IDs from local docker ps
    except Exception:
        pass
    # Kill manual driver
    try:
        sp.run(["pkill", "-f", "web_manual_driver.py"],
               capture_output=True, timeout=5)  # nosec B603  # list args, static command
    except Exception:
        pass
    # Kill stale run-alpasim.sh (children of PID 1 or uvicorn)
    try:
        sp.run(["pkill", "-f", "run-alpasim.sh"],
               capture_output=True, timeout=5)  # nosec B603  # list args, static command
    except Exception:
        pass


@router.get("/sim/{run_id}/video")
async def stream_run_video(run_id: str):
    """Stream the main result video for a run (transcoded to H.264 for browser compat)."""
    result = runner.get_run_result(run_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    # S3-only run: download, transcode to H.264, cache locally, serve
    s3_prefix = result.get("s3_prefix")
    if s3_prefix and not result.get("run_dir"):
        cache_dir = Path.home() / "alpasim-cache" / run_id
        h264_cached = cache_dir / "video_h264.mp4"
        if h264_cached.exists():
            return FileResponse(str(h264_cached), media_type="video/mp4",
                                filename=f"{run_id}.mp4")

        path = await asyncio.to_thread(_download_and_transcode_s3_video, s3_prefix, run_id)
        if path:
            return FileResponse(str(path), media_type="video/mp4",
                                filename=f"{run_id}.mp4")
        raise HTTPException(status_code=404, detail="No video found for this run in S3")

    # Local run
    run_dir = result.get("run_dir")
    if not run_dir:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' has no local directory")

    run_path = Path(run_dir)

    # Find original video
    source = None
    for pattern in ["aggregate/videos/all/*.mp4", "**/*.mp4"]:
        videos = sorted(run_path.glob(pattern))
        if videos:
            source = videos[0]
            break

    if not source:
        raise HTTPException(status_code=404, detail="No video found for this run")

    # Check if H.264 version is cached
    import subprocess
    h264_path = source.parent / f"{source.stem}_h264.mp4"
    if not h264_path.exists():
        # Transcode: mpeg4 → H.264 (fast, CPU-only)
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(source), "-c:v", "libx264",
                 "-preset", "fast", "-crf", "23", "-c:a", "aac",
                 "-movflags", "+faststart", str(h264_path)],
                check=True, capture_output=True, timeout=120,
            )
        except Exception:
            # Fallback: serve original
            return FileResponse(str(source), media_type="video/mp4",
                                filename=f"{run_id}.mp4")

    return FileResponse(str(h264_path), media_type="video/mp4",
                        filename=f"{run_id}.mp4")


@router.get("/sim/{run_id}/metrics")
async def get_sim_metrics(run_id: str):
    """Return aggregated metrics + config for a run."""
    result = runner.get_run_result(run_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    run_dir = result.get("run_dir")
    s3_prefix = result.get("s3_prefix")
    run_path = Path(run_dir) if run_dir else None

    # ── Parse config from generated YAML or run_id ──
    config = _parse_run_config(run_path, run_id, s3_prefix=s3_prefix or "")

    # ── Try report.json first (aggregated metrics) ──
    report = {}
    if run_path:
        for rp in [run_path / "report.json", *run_path.rglob("report.json")]:
            if rp.is_file():
                try:
                    report = json.loads(rp.read_text())
                except Exception:
                    pass
                break

    # ── Try metrics parquet (local or S3) ──
    parquet_metrics = {}
    parquet_data = None
    if run_path:
        parquet_files = (
            list(run_path.glob("aggregate/metrics_unprocessed.parquet"))
            + list(run_path.glob("rollouts/*/metrics.parquet"))
            + list(run_path.rglob("metrics.parquet"))
        )
        if parquet_files:
            parquet_data = parquet_files[0].read_bytes()
    elif s3_prefix:
        parquet_data = _get_s3_file(s3_prefix, "aggregate/metrics_unprocessed.parquet")

    if parquet_data:
        try:
            import pyarrow.parquet as pq
            import io
            table = pq.read_table(io.BytesIO(parquet_data))
            if "name" in table.column_names and "values" in table.column_names:
                names = table.column("name").to_pylist()
                values = table.column("values").to_pylist()
                raw = {}
                for n, v in zip(names, values):
                    if v is not None:
                        raw.setdefault(n, []).append(v)
                parquet_metrics = _extract_parquet_metrics_long(raw)
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning("Parquet parse failed: %s", e)

    # ── Fallback/supplement: parse metrics_results.txt (NVIDIA eval output) ──
    # Always try this — it contains computed metrics (duration_frac_20s) not in raw parquet
    if run_path:
        txt_file = run_path / "aggregate" / "metrics_results.txt"
        if txt_file.is_file():
            txt_metrics = _parse_metrics_txt(txt_file)
            # Merge: parquet takes priority, txt fills gaps
            for k, v in txt_metrics.items():
                if k not in parquet_metrics:
                    parquet_metrics[k] = v

    # ── Controller CSV stats (local only) ──
    csv_stats = _parse_controller_csv_stats(run_path) if run_path else {}

    # ── Chain of causation ──
    coc_text = ""
    if run_path:
        coc_file = run_path / "chain_of_causation.txt"
        if coc_file.is_file():
            try:
                coc_text = coc_file.read_text(errors="replace").strip()
            except Exception:
                pass

    # ── Merge results ──
    progress = report.get("progress", parquet_metrics.get("progress"))
    dist_traveled = report.get("dist_traveled_m", csv_stats.get("dist_traveled_m"))
    duration_frac = report.get("duration_frac_20s", parquet_metrics.get("duration_frac"))
    collision_type = report.get("collisions", parquet_metrics.get("collision_type", "none"))
    if isinstance(collision_type, (int, float)):
        collision_type = "none" if collision_type == 0 else "collision"
    max_dist_gt = report.get("dist_to_gt", parquet_metrics.get("max_dist_to_gt"))
    mean_plan_dev = parquet_metrics.get("mean_plan_deviation")
    safety = parquet_metrics.get("safety_monitor", False)

    return {
        "progress_pct": _safe_round(progress, 2),
        "dist_traveled_m": _safe_round(dist_traveled, 1),
        "duration_frac": _safe_round(duration_frac, 3),
        "collision_type": str(collision_type) if collision_type is not None else "unknown",
        "max_dist_to_gt": _safe_round(max_dist_gt, 2),
        "mean_plan_deviation": _safe_round(mean_plan_dev, 3),
        "safety_monitor": bool(safety),
        "chain_of_causation": coc_text,
        "config": config,
    }


@router.get("/sim/{run_id}/trajectory")
async def get_sim_trajectory(run_id: str):
    """Parse controller CSV and return ego + GT trajectory data."""
    result = runner.get_run_result(run_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    run_dir = result.get("run_dir")
    s3_prefix = result.get("s3_prefix")
    csv_text = None

    # Try local first
    if run_dir:
        run_path = Path(run_dir)
        csv_files = sorted(run_path.glob("controller/*.csv"))
        if not csv_files:
            csv_files = sorted(run_path.rglob("*.csv"))
        if csv_files:
            try:
                csv_text = csv_files[0].read_text()
            except Exception:
                pass

    # Fall back to S3
    if csv_text is None and s3_prefix:
        csv_text = await asyncio.to_thread(_get_s3_controller_csv, s3_prefix)

    ego = []
    gt = []

    if csv_text:
        try:
            import io
            reader = csv.DictReader(io.StringIO(csv_text))
            for row in reader:
                    t_us = _float_or_none(row.get("timestamp_us"))
                    t = _float_or_none(row.get("timestamp_s") or row.get("t") or row.get("time"))
                    if t is None and t_us is not None:
                        t = t_us / 1_000_000.0
                    x = _float_or_none(row.get("x") or row.get("pos_x") or row.get("ego_x"))
                    y = _float_or_none(row.get("y") or row.get("pos_y") or row.get("ego_y"))
                    vx = _float_or_none(row.get("vx") or row.get("vel_x"))
                    vy = _float_or_none(row.get("vy") or row.get("vel_y"))
                    steer = _float_or_none(row.get("u_steering_angle") or row.get("steering"))

                    speed = None
                    if vx is not None and vy is not None:
                        speed = math.sqrt(vx ** 2 + vy ** 2)

                    if t is not None and x is not None and y is not None:
                        ego.append({"t": round(t, 3), "x": round(x, 3), "y": round(y, 3),
                                    "speed": round(speed, 3) if speed is not None else None,
                                    "steering": round(steer, 4) if steer is not None else None})

                    # GT / reference trajectory columns
                    ref_x = _float_or_none(row.get("ref_traj_0_x") or row.get("ref_traj_x") or row.get("gt_x") or row.get("ref_x"))
                    ref_y = _float_or_none(row.get("ref_traj_0_y") or row.get("ref_traj_y") or row.get("gt_y") or row.get("ref_y"))
                    # Filter out zero refs (A15 only provides ref during warmup)
                    if (t is not None and ref_x is not None and ref_y is not None
                            and not (abs(ref_x) < 1e-6 and abs(ref_y) < 1e-6)):
                        gt.append({"t": round(t, 3), "x": round(ref_x, 3), "y": round(ref_y, 3)})
        except Exception:
            pass

    return {"ego": ego, "gt": gt}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _safe_round(val, digits):
    if val is None:
        return None
    try:
        return round(float(val), digits)
    except (TypeError, ValueError):
        return None


def _float_or_none(val):
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_run_config(run_path: Path | None, run_id: str, s3_prefix: str = "") -> dict:
    """Extract config from saved UI config, generated YAML, or parse run_id."""
    config = {"scene_id": "", "policy": "", "nav_text": "", "cfg_enabled": False,
              "cfg_weight": 1.5, "traj_optimizer": True, "fixer_enabled": False, "fixer_replicas": 1, "swaps": [], "excludes": []}

    # Parse from run_id: YYYYMMDD_HHMMSS_policy_sceneshort
    parts = run_id.split("_", 3)
    if len(parts) >= 3:
        config["policy"] = parts[2]
    if len(parts) >= 4:
        config["scene_id"] = parts[3]

    if not run_path:
        # For S3 runs: download and parse config YAMLs
        if s3_prefix:
            _parse_yaml_configs_from_s3(config, s3_prefix)
        return config

    # Try ui_launch_config.json first (saved by the runner at launch/completion)
    ui_config_path = run_path / "ui_launch_config.json"
    if ui_config_path.is_file():
        try:
            saved = json.loads(ui_config_path.read_text())
            config["scene_id"] = saved.get("scene_id", config["scene_id"])
            config["policy"] = saved.get("policy", config["policy"])
            config["nav_text"] = saved.get("nav_text", "")
            config["cfg_enabled"] = saved.get("cfg_enabled", False)
            config["cfg_weight"] = saved.get("cfg_weight", 1.5)
            config["traj_optimizer"] = saved.get("traj_optimizer", True)
            config["fixer_enabled"] = saved.get("fixer_enabled", False)
            config["fixer_replicas"] = saved.get("fixer_replicas", 1)
            # Swaps: "orig:repl,orig:repl" -> list of dicts
            swap_str = saved.get("swap_assets", "")
            if swap_str:
                config["swaps"] = [{"from": s.split(":")[0], "to": s.split(":")[1]}
                                   for s in swap_str.split(",") if ":" in s]
            # Excludes: "107,106" -> list of ints
            excl_str = saved.get("exclude_objects", "")
            if excl_str:
                config["excludes"] = [int(x.strip()) for x in excl_str.split(",") if x.strip()]
            return config
        except Exception:
            pass

    # Fallback: read generated config YAML
    yaml_files = list(run_path.glob("generated-user-config-*.yaml"))
    if yaml_files:
        try:
            text = yaml_files[0].read_text()
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("scene_id:"):
                    config["scene_id"] = line.split(":", 1)[1].strip().strip("'\"")
                elif line.startswith("nav_text:"):
                    config["nav_text"] = line.split(":", 1)[1].strip().strip("'\"")
                elif "classifier_free_guidance_nav" in line and "true" in line.lower():
                    config["cfg_enabled"] = True
                elif "fixer" in line.lower() and "true" in line.lower():
                    config["fixer_enabled"] = True
        except Exception:
            pass

    # Also scrape wizard-config.yaml and driver-config.yaml for detailed config
    import yaml as _yaml
    for yaml_name in ["wizard-config.yaml", "wizard-config-loadable.yaml", "driver-config.yaml"]:
        yaml_path = run_path / yaml_name
        if not yaml_path.is_file():
            continue
        try:
            doc = _yaml.safe_load(yaml_path.read_text())
            _extract_config_from_yaml(config, doc)
        except Exception:
            pass

    # For S3 runs: download and parse config YAMLs
    if s3_prefix and not run_path:
        _parse_yaml_configs_from_s3(config, s3_prefix)

    return config


def _parse_yaml_configs_from_s3(config: dict, s3_prefix: str):
    """Download and parse config YAMLs from S3."""
    import yaml

    for yaml_name in ["wizard-config.yaml", "driver-config.yaml", "generated-user-config-0.yaml"]:
        data = _get_s3_file(s3_prefix, yaml_name)
        if not data:
            continue
        try:
            doc = yaml.safe_load(data.decode("utf-8", errors="replace"))
            _extract_config_from_yaml(config, doc)
        except Exception:
            pass


def _extract_config_from_yaml(config: dict, doc, prefix=""):
    """Recursively extract known config keys from a parsed YAML doc."""
    if not isinstance(doc, dict):
        return
    for key, val in doc.items():
        if key == "use_classifier_free_guidance_nav" and val:
            config["cfg_enabled"] = True
        elif key == "nav_text" and val and not config.get("nav_text"):
            config["nav_text"] = str(val).strip("'\"")
        elif key == "excluded_object_ids" and val and not config.get("excludes"):
            if isinstance(val, list):
                config["excludes"] = [int(x) for x in val if str(x).strip().isdigit()]
        elif key == "asset_replacements" and val and not config.get("swaps"):
            if isinstance(val, list):
                config["swaps"] = [{"from": str(s).split(":")[0], "to": str(s).split(":")[1]}
                                   for s in val if ":" in str(s)]
        elif key == "fixer_endpoints" and val:
            config["fixer_enabled"] = True
        elif isinstance(val, dict):
            _extract_config_from_yaml(config, val, f"{prefix}.{key}")


def _extract_parquet_metrics(df: dict) -> dict:
    """Extract summary metrics from a parquet dataframe dict."""
    metrics = {}
    if "progress" in df and df["progress"]:
        metrics["progress"] = max(df["progress"])
    if "duration_frac_20s" in df and df["duration_frac_20s"]:
        metrics["duration_frac"] = max(df["duration_frac_20s"])
    if "collision_any" in df and df["collision_any"]:
        val = max(df["collision_any"])
        metrics["collision_type"] = "collision" if val > 0 else "none"
    if "dist_to_gt" in df and df["dist_to_gt"]:
        vals = [v for v in df["dist_to_gt"] if v is not None]
        if vals:
            metrics["max_dist_to_gt"] = max(vals)
    if "offroad" in df and df["offroad"]:
        metrics["safety_monitor"] = max(df["offroad"]) > 0
    return metrics


def _parse_metrics_txt(txt_file: Path) -> dict:
    """Parse NVIDIA metrics_results.txt (rich table format) as fallback."""
    import re
    metrics = {}
    try:
        text = txt_file.read_text(errors="replace")
        # Extract rows like: │ metric_name   │   value   │ aggregation │
        for line in text.split("\n"):
            parts = [p.strip() for p in line.split("│") if p.strip()]
            if len(parts) >= 2:
                name, val_str = parts[0], parts[1]
                try:
                    val = float(val_str)
                except ValueError:
                    continue
                if name == "progress":
                    metrics["progress"] = val
                elif name == "duration_frac_20s":
                    metrics["duration_frac"] = val
                elif name == "dist_to_gt_trajectory":
                    metrics["max_dist_to_gt"] = val
                elif name == "plan_deviation":
                    metrics["mean_plan_deviation"] = val
                elif name == "safety_monitor_triggered":
                    metrics["safety_monitor"] = val > 0
                elif name == "dist_traveled_m":
                    metrics["dist_traveled_m"] = val
                elif name == "collision_any":
                    if val > 0:
                        metrics.setdefault("collision_type", "collision")
                elif name == "collision_front" and val > 0:
                    metrics["collision_type"] = "front"
                elif name == "collision_lateral" and val > 0:
                    metrics["collision_type"] = "lateral"
                elif name == "collision_rear" and val > 0:
                    metrics["collision_type"] = "rear"
        if "collision_type" not in metrics:
            metrics["collision_type"] = "none"
    except Exception:
        pass
    return metrics


def _extract_parquet_metrics_long(raw: dict) -> dict:
    """Extract metrics from long-format parquet (name -> list of values)."""
    metrics = {}
    if "progress" in raw:
        metrics["progress"] = max(raw["progress"])
    if "duration_frac_20s" in raw:
        metrics["duration_frac"] = max(raw["duration_frac_20s"])
    # Collision type
    collision_type = "none"
    if "collision_front" in raw and max(raw["collision_front"]) > 0:
        collision_type = "front"
    elif "collision_rear" in raw and max(raw["collision_rear"]) > 0:
        collision_type = "rear"
    elif "collision_lateral" in raw and max(raw["collision_lateral"]) > 0:
        collision_type = "lateral"
    elif "collision_any" in raw and max(raw["collision_any"]) > 0:
        collision_type = "collision"
    metrics["collision_type"] = collision_type
    if "dist_to_gt_trajectory" in raw:
        metrics["max_dist_to_gt"] = max(raw["dist_to_gt_trajectory"])
    if "plan_deviation" in raw:
        vals = [v for v in raw["plan_deviation"] if v == v]  # filter NaN
        if vals:
            metrics["mean_plan_deviation"] = sum(vals) / len(vals)
    if "safety_monitor_triggered" in raw:
        metrics["safety_monitor"] = max(raw["safety_monitor_triggered"]) > 0
    if "dist_traveled_m" in raw:
        metrics["dist_traveled_m"] = max(raw["dist_traveled_m"])
    return metrics


def _parse_controller_csv_stats(run_path: Path) -> dict:
    """Quick pass over controller CSV for distance traveled."""
    csv_files = sorted(run_path.glob("controller/*.csv"))
    if not csv_files:
        return {}

    stats = {}
    try:
        total_dist = 0.0
        prev_x = prev_y = None
        with open(csv_files[0], newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                x = _float_or_none(row.get("x") or row.get("pos_x") or row.get("ego_x"))
                y = _float_or_none(row.get("y") or row.get("pos_y") or row.get("ego_y"))
                if x is not None and y is not None:
                    if prev_x is not None:
                        total_dist += math.sqrt((x - prev_x) ** 2 + (y - prev_y) ** 2)
                    prev_x, prev_y = x, y
        stats["dist_traveled_m"] = round(total_dist, 1)
    except Exception:
        pass
    return stats


def get_runner() -> AlpaSimRunner:
    """Get the singleton runner instance (used by logs.py for WS subscriptions)."""
    return runner


def get_suite_runner() -> SuiteRunner:
    """Get the singleton suite runner instance."""
    return suite_runner


# ─── Suite Endpoints (ADR-012) ────────────────────────────────────────────

class SuiteLaunchRequest(BaseModel):
    scene_ids: list[str]
    policy: str = "manual"
    fixer_enabled: bool = False
    fixer_replicas: int = 1
    cfg_enabled: bool = False
    cfg_weight: float = 1.5
    diffusion_temperature: float = 0.6
    traj_optimizer: bool = True
    control_hz: int = 5
    sim_duration: int = 0


@router.post("/suite/launch", status_code=202)
async def launch_suite(req: SuiteLaunchRequest):
    """Launch Drive Suite with sliding window over scenes.

    If more scenes are selected than available GPU stacks, the first N
    scenes launch immediately and the rest queue.  Use POST /suite/advance
    to rotate the window.
    """
    if suite_runner.is_suite_running:
        raise HTTPException(
            status_code=409,
            detail="A suite is already running.",
        )
    if runner.is_running:
        raise HTTPException(
            status_code=409,
            detail="A simulation is already running.",
        )

    config = req.model_dump()
    scene_ids = config.pop("scene_ids")
    try:
        suite = await suite_runner.launch_suite(scene_ids, config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return suite.to_dict()


@router.get("/suite/status")
async def get_suite_status():
    """Get current suite state including per-stack readiness."""
    return suite_runner.get_suite_status()


@router.post("/suite/stop")
async def stop_suite():
    """Cancel the entire drive suite — kills all parallel stacks."""
    cancelled = await suite_runner.stop_suite()
    await asyncio.to_thread(_force_cleanup_sim)
    return {"status": "cancelled" if cancelled else "force_cleaned"}


@router.post("/suite/advance")
async def advance_suite():
    """Advance to the next scene in the sliding window.

    Rotates active_index to the next stack (round-robin) and, if there are
    queued scenes, kills the just-left stack and relaunches it with the
    next scene from the queue.
    """
    return await suite_runner.advance_scene()


@router.get("/sim/{run_id}/gpu-metrics")
async def get_gpu_metrics(run_id: str):
    """Get current GPU utilization snapshot (live polling during a running sim)."""
    run = runner._find_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    if run.status != RunStatus.RUNNING:
        raise HTTPException(status_code=400, detail="Run is not currently running")
    gpus = runner._query_nvidia_smi()
    if not gpus:
        return {"timestamp_ms": int(time.time() * 1000), "gpus": []}
    return {"timestamp_ms": int(time.time() * 1000), "gpus": gpus}


@router.get("/sim/{run_id}/gpu-history")
async def get_gpu_history(run_id: str):
    """Get full accumulated GPU metrics history for a run."""
    metrics = runner.get_gpu_metrics_for_run(run_id)
    return {"metrics": metrics}


class NavTextUpdate(BaseModel):
    nav_text: str = ""  # Empty or "auto" = fall back to route-derived nav


@router.post("/sim/nav_text")
async def update_nav_text(req: NavTextUpdate):
    """Update the A15 driver's nav_text override mid-run.

    Writes to <run_dir>/nav_text_override.txt which the driver reads per-step.
    - Non-empty text: use as nav_text override
    - Empty or "auto": fall back to auto-derived nav from route geometry
    """
    run = runner.current_run
    if not run or run.status != RunStatus.RUNNING:
        return {"error": "No active run"}
    if not run.run_dir:
        return {"error": "Run directory not yet resolved"}

    nav_file = Path(run.run_dir) / "nav_text_override.txt"
    text = req.nav_text.strip()
    nav_file.write_text(text)

    if text and text.lower() != "auto":
        return {"ok": True, "nav_text": text, "mode": "override"}
    else:
        return {"ok": True, "nav_text": None, "mode": "auto"}

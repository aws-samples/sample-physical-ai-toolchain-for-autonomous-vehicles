"""Core subprocess orchestration for AlpaSim simulations.

Builds CLI args from config, spawns run-alpasim.sh, parses log output
(sim_time progress, fixer batches, errors), manages run lifecycle.
Only one sim at a time (GPU constraint).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

# Region resolution: env var > boto3 default chain (IMDSv2). No hardcoded fallback.
def _resolve_region() -> str:
    env = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    if env:
        return env
    session_region = boto3.Session().region_name
    if session_region:
        return session_region
    raise RuntimeError(
        "Cannot determine AWS region: set AWS_REGION or AWS_DEFAULT_REGION, "
        "or ensure instance metadata (IMDSv2) is available."
    )


REGION = _resolve_region()

# OUTPUT_BUCKET MUST come from env (set by systemd unit via EnvironmentFile=/etc/alpasim.env
# written by bootstrap.sh). Fail fast if not set — no hardcoded account fallback.
OUTPUT_BUCKET = os.environ["OUTPUT_BUCKET"]
RUNS_DIR = Path.home() / "alpasim-runs"
RUN_SCRIPT = Path.home() / "run-alpasim.sh"

# sim_time progress: "sim_time X_XXX_XXXus" — sim typically runs 0 to ~10_000_000us
SIM_TIME_RE = re.compile(r"sim_time\s+(\d[\d_]*)us")
FIXER_BATCH_RE = re.compile(r"_apply_fixer_batch")
ERROR_RE = re.compile(r"(?i)\bError\b")
FINISHED_RE = re.compile(r"Alpasim finished|Simulation complete")

# Allowlist validation for the externally-influenced launch identifiers (ARCC BSC1 input
# validation). The launch command is always handed to subprocess as a list (shell=False), so
# these guards are defense-in-depth against a tainted scene_id/policy reaching run-alpasim.sh;
# valid inputs are accepted unchanged (req 3.8). scene_id must start alphanumeric so it can
# never be mistaken for a CLI flag.
_SCENE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")
_POLICY_RE = re.compile(r"^[A-Za-z0-9_-]+$")

MAX_SIM_TIME_US = 10_000_000


class RunStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class RunState:
    run_id: str
    scene_id: str
    policy: str
    status: RunStatus = RunStatus.RUNNING
    sim_time_us: int = 0
    progress_percent: float = 0.0
    fixer_frames: int = 0
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    error_lines: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    run_dir: str = ""
    s3_prefix: str = ""  # e.g. runs/pai_xxx/a15/2026-04-05/143023
    video_url: str | None = None
    gpu_metrics: list[dict[str, Any]] = field(default_factory=list)

    @property
    def elapsed_sec(self) -> float:
        end = self.finished_at or time.time()
        return end - self.started_at

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "scene_id": self.scene_id,
            "policy": self.policy,
            "status": self.status.value,
            "sim_time_us": self.sim_time_us,
            "progress_percent": round(self.progress_percent, 1),
            "fixer_frames": self.fixer_frames,
            "elapsed_sec": round(self.elapsed_sec, 1),
            "error_count": len(self.error_lines),
            "run_dir": self.run_dir,
            "s3_prefix": self.s3_prefix,
            "video_url": self.video_url,
        }


class AlpaSimRunner:
    """Manages a single AlpaSim simulation subprocess."""

    def __init__(self):
        self.current_run: RunState | None = None
        self.past_runs: list[RunState] = []
        self._process: asyncio.subprocess.Process | None = None
        self._ws_subscribers: list[asyncio.Queue] = []
        self._log_lines: list[str] = []
        self._monitor_task: asyncio.Task | None = None
        self._gpu_poll_task: asyncio.Task | None = None
        # Load past runs from disk on init
        self._scan_past_runs()

    @property
    def is_running(self) -> bool:
        return (
            self.current_run is not None
            and self.current_run.status == RunStatus.RUNNING
        )

    async def launch(self, config: dict[str, Any]) -> RunState:
        """Launch a new simulation. Raises if one is already running."""
        if self.is_running:
            raise RuntimeError("A simulation is already running. Only one at a time (GPU constraint).")

        cmd = self._build_cmd(config)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        scene_short = config["scene_id"][:12]
        policy = config.get("policy", "ar1")
        run_id = f"{timestamp}_{policy}_{scene_short}"

        self.current_run = RunState(
            run_id=run_id,
            scene_id=config["scene_id"],
            policy=policy,
            config=config,
        )
        self._log_lines = []

        # exec form (shell=False) with list args from _build_cmd, where scene_id/policy are
        # allowlist-validated (ARCC BSC1); env is os.environ plus a constant. Not shell-parseable.
        self._process = await asyncio.create_subprocess_exec(  # nosec B603  # list args, validated input  # nosemgrep: python.lang.security.audit.dangerous-asyncio-create-exec-audit,python.lang.security.audit.dangerous-asyncio-create-exec-tainted-env-args
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            start_new_session=True,  # own process group for clean cancel
        )

        self._monitor_task = asyncio.create_task(self._monitor_logs())
        self._gpu_poll_task = asyncio.create_task(self._poll_gpu_metrics())

        # Pre-save launch config (run_dir not known yet, save to temp location)
        self._pending_config = config

        return self.current_run

    async def cancel(self) -> bool:
        """Cancel the currently running simulation."""
        if not self.current_run:
            return False

        # If process is already dead but current_run is stuck, just clear it
        proc_alive = self._process is not None and self._process.returncode is None

        if proc_alive:
            # Kill entire process group (run-alpasim.sh + manual driver + wizard)
            try:
                pgid = os.getpgid(self._process.pid)
                os.killpg(pgid, 9)  # SIGKILL the group
            except (ProcessLookupError, OSError):
                try:
                    self._process.terminate()
                except ProcessLookupError:
                    pass
            try:
                await asyncio.wait_for(self._process.wait(), timeout=10)
            except (asyncio.TimeoutError, ProcessLookupError):
                try:
                    self._process.kill()
                except ProcessLookupError:
                    pass

        self.current_run.status = RunStatus.CANCELLED
        self.current_run.finished_at = time.time()
        if self._gpu_poll_task and not self._gpu_poll_task.done():
            self._gpu_poll_task.cancel()
        if self._monitor_task and not self._monitor_task.done():
            self._monitor_task.cancel()
        self._save_gpu_metrics(self.current_run)
        self.past_runs.insert(0, self.current_run)
        await self._broadcast({"type": "status", "status": "cancelled", "run_id": self.current_run.run_id})
        self.current_run = None
        return True

    def subscribe(self) -> asyncio.Queue:
        """Subscribe to live log/progress events."""
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        self._ws_subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue):
        """Remove a subscriber."""
        if q in self._ws_subscribers:
            self._ws_subscribers.remove(q)

    def get_status(self) -> dict:
        """Get current and past run status."""
        return {
            "current_run": self.current_run.to_dict() if self.current_run else None,
            "past_runs": [r.to_dict() for r in self.past_runs[:20]],
        }

    def get_run_result(self, run_id: str) -> dict | None:
        """Get result details for a specific run."""
        run = self._find_run(run_id)
        if not run:
            return None

        result = run.to_dict()

        # Try to find video URL
        if not run.video_url:
            run.video_url = self._find_video_url(run)
        result["video_url"] = run.video_url

        # Try to find local video
        if run.run_dir:
            run_path = Path(run.run_dir)
            videos = list(run_path.rglob("*.mp4"))
            result["local_videos"] = [str(v) for v in videos[:5]]

        return result

    def get_log_lines(self) -> list[str]:
        """Get buffered log lines for the current run."""
        return list(self._log_lines)

    def _build_cmd(self, config: dict[str, Any]) -> list[str]:
        """Build the run-alpasim.sh command from config."""
        # Validate the externally-influenced identifiers against an allowlist before they reach
        # the launch command (ARCC BSC1). Args are still delivered as a list (shell=False).
        scene_id = config["scene_id"]
        if not isinstance(scene_id, str) or not _SCENE_ID_RE.match(scene_id):
            raise ValueError(f"invalid scene_id (failed allowlist): {scene_id!r}")
        args = [str(RUN_SCRIPT), scene_id]

        policy = config.get("policy", "ar1")
        if not _POLICY_RE.match(str(policy)):
            raise ValueError(f"invalid policy (failed allowlist): {policy!r}")
        args.append(f"--{policy}")

        if config.get("fixer_enabled"):
            args.append("--fixer")
            replicas = config.get("fixer_replicas", 1)
            if replicas > 1:
                args.extend(["--fixer-replicas", str(replicas)])

        if config.get("cfg_enabled"):
            args.append("--cfg")
            cfg_weight = config.get("cfg_weight")
            if cfg_weight is not None and cfg_weight != 1.5:
                args.extend(["--cfg-weight", str(cfg_weight)])

        diff_temp = config.get("diffusion_temperature")
        if diff_temp is not None and diff_temp != 0.6:
            args.extend(["--diffusion-temp", str(diff_temp)])

        if config.get("nav_text"):
            args.extend(["--nav-text", config["nav_text"]])

        if config.get("traj_optimizer") is False:
            args.append("--no-traj-optimizer")

        control_hz = config.get("control_hz")
        if control_hz and int(control_hz) != 5:
            args.extend(["--control-hz", str(control_hz)])

        sim_duration = config.get("sim_duration", 0)
        if sim_duration and int(sim_duration) > 0:
            args.extend(["--sim-duration", str(int(sim_duration))])

        print(f"[alpasim_runner] Launch config: {config}", flush=True)
        print(f"[alpasim_runner] Launch cmd: {' '.join(args)}", flush=True)

        if config.get("swap_assets"):
            args.extend(["--swap-assets", config["swap_assets"]])

        if config.get("exclude_objects"):
            args.extend(["--exclude-objects", config["exclude_objects"]])

        return args

    async def _monitor_logs(self):
        """Parse stdout in real-time from the subprocess."""
        run = self.current_run
        proc = self._process
        if not run or not proc or not proc.stdout:
            print(f"[monitor] EARLY EXIT: run={run is not None} proc={proc is not None}", flush=True)
            return

        print(f"[monitor] Started for {run.run_id} (PID {proc.pid})", flush=True)
        line_count = 0

        try:
            async for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace").rstrip()
                self._log_lines.append(line)
                line_count += 1

                # ── Filter: suppress per-step event spam for manual/infinite sims ──
                # Only forward meaningful lines to the UI WebSocket.
                # All lines still go to self._log_lines for debugging.
                _skip_ws = (
                    "sim_time" in line and ("Event @" in line or "GroupedRender" in line)
                ) or (
                    "render_rgb" in line
                ) or (
                    "Draining" in line and "outstanding" in line
                )

                event: dict[str, Any] = {"type": "log", "text": line}

                # Parse sim_time progress (send as progress event, not log spam)
                m = SIM_TIME_RE.search(line)
                if m:
                    raw_time = m.group(1).replace("_", "")
                    run.sim_time_us = int(raw_time)
                    run.progress_percent = min(
                        100.0, (run.sim_time_us / MAX_SIM_TIME_US) * 100
                    )
                    # Only send progress updates every 5 seconds of sim time
                    if run.sim_time_us % 5_000_000 < 200_000:
                        event = {
                            "type": "progress",
                            "sim_time_us": run.sim_time_us,
                            "progress_percent": round(run.progress_percent, 1),
                            "elapsed_sec": round(run.elapsed_sec, 1),
                        }
                    else:
                        _skip_ws = True

                # Count fixer batches
                if FIXER_BATCH_RE.search(line):
                    run.fixer_frames += 1
                    event["fixer_frames"] = run.fixer_frames

                # Flag errors (always forward)
                if ERROR_RE.search(line):
                    run.error_lines.append(line)
                    event = {"type": "error", "text": line}
                    _skip_ws = False

                # Detect completion
                if FINISHED_RE.search(line):
                    event = {"type": "status", "status": "finishing"}
                    _skip_ws = False  # always send completion

                if not _skip_ws:
                    await self._broadcast(event)

        except asyncio.CancelledError:
            print(f"[monitor] CANCELLED for {run.run_id} after {line_count} lines", flush=True)
            return
        except Exception as e:
            print(f"[monitor] EXCEPTION for {run.run_id}: {e}", flush=True)
            await self._broadcast({"type": "error", "text": f"Log monitor error: {e}"})

        print(f"[monitor] stdout EOF for {run.run_id} after {line_count} lines, waiting for exit...", flush=True)

        # Wait for process to exit
        await proc.wait()
        exit_code = proc.returncode
        print(f"[monitor] {run.run_id} exited with code {exit_code}", flush=True)

        run.finished_at = time.time()
        if exit_code == 0:
            run.status = RunStatus.COMPLETED
            run.progress_percent = 100.0
        elif run.status != RunStatus.CANCELLED:
            run.status = RunStatus.FAILED

        # Try to discover run_dir and video URL
        run.run_dir = self._find_run_dir(run)
        run.video_url = self._find_video_url(run)

        # If exit code was non-zero but we have videos, the sim actually completed
        # (non-zero exit may come from S3 upload or cleanup steps)
        if run.status == RunStatus.FAILED and run.run_dir:
            run_path = Path(run.run_dir)
            if list(run_path.rglob("*.mp4")):
                run.status = RunStatus.COMPLETED
                run.progress_percent = 100.0

        # Save launch config for later retrieval
        if run.run_dir and run.config:
            try:
                config_path = Path(run.run_dir) / "ui_launch_config.json"
                config_path.write_text(json.dumps(run.config, indent=2))
            except Exception:
                pass

        # Stop GPU polling and save metrics
        if self._gpu_poll_task and not self._gpu_poll_task.done():
            self._gpu_poll_task.cancel()
        self._save_gpu_metrics(run)

        await self._broadcast({
            "type": "status",
            "status": run.status.value,
            "run_id": run.run_id,
            "video_url": run.video_url,
            "elapsed_sec": round(run.elapsed_sec, 1),
        })

        self.past_runs.insert(0, run)
        # Only clear current_run if it still points to THIS run
        # (avoids clobbering a newer run launched after cancel)
        if self.current_run is run:
            self.current_run = None

    async def _broadcast(self, event: dict):
        """Send an event to all WebSocket subscribers."""
        dead: list[asyncio.Queue] = []
        for q in self._ws_subscribers:
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self._ws_subscribers.remove(q)

    def _find_run(self, run_id: str) -> RunState | None:
        """Find a run by ID in current or past runs."""
        if self.current_run and self.current_run.run_id == run_id:
            return self.current_run
        for r in self.past_runs:
            if r.run_id == run_id:
                return r
        return None

    def _find_run_dir(self, run: RunState) -> str:
        """Find the output directory for a run."""
        if run.run_dir and Path(run.run_dir).is_dir():
            return run.run_dir

        # Match by timestamp + policy + scene prefix
        if not RUNS_DIR.is_dir():
            return ""

        # Try exact run_id match
        candidate = RUNS_DIR / run.run_id
        if candidate.is_dir():
            return str(candidate)

        # Scan for matching directory
        scene_short = run.scene_id[:12]
        for d in sorted(RUNS_DIR.iterdir(), reverse=True):
            if d.is_dir() and run.policy in d.name and scene_short in d.name:
                return str(d)

        return ""

    def _find_video_url(self, run: RunState) -> str | None:
        """Generate a presigned S3 URL for the run's video."""
        try:
            s3 = boto3.client("s3", region_name=REGION,
                              endpoint_url=f"https://s3.{REGION}.amazonaws.com")

            # S3 path structure: runs/<scene_id>/<policy>/<date>/<time>/
            # We need to find the mp4 in aggregate/videos/all/
            prefix = f"runs/{run.scene_id}/{run.policy}/"

            resp = s3.list_objects_v2(
                Bucket=OUTPUT_BUCKET, Prefix=prefix, MaxKeys=100
            )
            for obj in resp.get("Contents", []):
                if obj["Key"].endswith(".mp4"):
                    return s3.generate_presigned_url(
                        "get_object",
                        Params={"Bucket": OUTPUT_BUCKET, "Key": obj["Key"]},
                        ExpiresIn=86400,
                    )
        except (ClientError, Exception):
            pass
        return None

    @staticmethod
    def _query_nvidia_smi() -> list[dict] | None:
        """Query nvidia-smi for GPU utilization and memory. Returns list of GPU dicts or None on error."""
        try:
            result = subprocess.run(  # nosec B603  # list args, static command
                ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode != 0:
                return None
            gpus = []
            for line in result.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    gpus.append({
                        "index": int(parts[0]),
                        "utilization_pct": int(parts[1]),
                        "memory_used_mb": int(parts[2]),
                        "memory_total_mb": int(parts[3]),
                    })
            return gpus if gpus else None
        except Exception:
            return None

    async def _poll_gpu_metrics(self):
        """Background task: poll nvidia-smi every 5 seconds while the run is active."""
        run = self.current_run
        if not run:
            return
        try:
            while run.status == RunStatus.RUNNING:
                gpus = await asyncio.to_thread(self._query_nvidia_smi)
                if gpus:
                    snapshot = {
                        "timestamp_ms": int(time.time() * 1000),
                        "gpus": gpus,
                    }
                    run.gpu_metrics.append(snapshot)
                await asyncio.sleep(5)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    def _save_gpu_metrics(self, run: RunState):
        """Save accumulated GPU metrics to a JSON file in the run directory."""
        if not run.run_dir or not run.gpu_metrics:
            return
        try:
            metrics_path = Path(run.run_dir) / "gpu_metrics.json"
            metrics_path.write_text(json.dumps(run.gpu_metrics))
        except Exception:
            pass

    def get_gpu_metrics_for_run(self, run_id: str) -> list[dict]:
        """Get GPU metrics for a run (from memory or disk)."""
        run = self._find_run(run_id)
        if not run:
            return []

        # In-memory metrics (running or recently completed)
        if run.gpu_metrics:
            return run.gpu_metrics

        # Try loading from disk
        if run.run_dir:
            metrics_path = Path(run.run_dir) / "gpu_metrics.json"
            if metrics_path.is_file():
                try:
                    run.gpu_metrics = json.loads(metrics_path.read_text())
                    return run.gpu_metrics
                except Exception:
                    pass
        return []

    def _scan_past_runs(self):
        """Scan ~/alpasim-runs/ for past run directories + S3."""
        if not RUNS_DIR.is_dir():
            # No local runs, but still scan S3
            self._scan_s3_runs()
            return

        for d in sorted(RUNS_DIR.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            # Parse directory name: YYYYMMDD_HHMMSS_policy_scene
            name = d.name
            parts = name.split("_", 3)
            if len(parts) < 4:
                continue

            timestamp_str = f"{parts[0]}_{parts[1]}"
            policy = parts[2]
            scene_short = parts[3] if len(parts) > 3 else ""

            try:
                dt = datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                started = dt.timestamp()
            except ValueError:
                continue

            # Check for video to determine completion
            videos = list(d.rglob("*.mp4"))
            status = RunStatus.COMPLETED if videos else RunStatus.FAILED

            run = RunState(
                run_id=name,
                scene_id=scene_short,
                policy=policy,
                status=status,
                started_at=started,
                finished_at=started,  # approximate
                progress_percent=100.0 if status == RunStatus.COMPLETED else 0.0,
                run_dir=str(d),
            )
            self.past_runs.append(run)

        # Limit to 50 most recent
        self.past_runs = self.past_runs[:50]

        # Also scan S3 for runs not on local disk
        self._scan_s3_runs()

    def get_run_dir(self) -> str:
        """Return the run_dir of the current run (if known)."""
        if self.current_run and self.current_run.run_dir:
            return self.current_run.run_dir
        # Try to discover it
        if self.current_run:
            self.current_run.run_dir = self._find_run_dir(self.current_run)
            return self.current_run.run_dir
        return ""

    def _scan_s3_runs(self):
        """Scan S3 output bucket for runs not present locally."""
        try:
            s3 = boto3.client("s3", region_name=REGION)
            # List all metrics_results.txt files to find completed runs
            paginator = s3.get_paginator("list_objects_v2")
            pages = paginator.paginate(Bucket=OUTPUT_BUCKET, Prefix="runs/")

            local_run_ids = {r.run_id for r in self.past_runs}
            s3_runs = []

            for page in pages:
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    if not key.endswith("aggregate/metrics_results.txt"):
                        continue
                    # Parse: runs/{scene_id}/{policy}/{date}/{time}/aggregate/metrics_results.txt
                    parts = key.split("/")
                    if len(parts) < 6:
                        continue
                    scene_full = parts[1]  # pai_xxx-xxxx-xxxx-xxxx-xxxx
                    policy = parts[2]
                    date_str = parts[3]  # 2026-04-05
                    time_str = parts[4]  # 143023

                    # Build run_id in our local format: YYYYMMDD_HHMMSS_policy_scene_short
                    date_compact = date_str.replace("-", "")
                    # Extract scene_short to match local format: pai_XXXXXXXX (first segment only)
                    scene_short = scene_full.split("-")[0] if "-" in scene_full else scene_full[:12]
                    run_id = f"{date_compact}_{time_str}_{policy}_{scene_short}"

                    if run_id in local_run_ids:
                        continue  # Already have this run locally

                    # Parse timestamp
                    try:
                        dt = datetime.strptime(f"{date_str}_{time_str}", "%Y-%m-%d_%H%M%S")
                        started = dt.timestamp()
                    except ValueError:
                        continue

                    s3_prefix = f"runs/{scene_full}/{policy}/{date_str}/{time_str}"
                    s3_runs.append(RunState(
                        run_id=run_id,
                        scene_id=scene_short,
                        policy=policy,
                        status=RunStatus.COMPLETED,
                        started_at=started,
                        finished_at=started,
                        progress_percent=100.0,
                        run_dir="",  # No local dir
                        s3_prefix=s3_prefix,
                    ))

            # Merge and sort by started_at descending
            self.past_runs.extend(s3_runs)
            self.past_runs.sort(key=lambda r: r.started_at, reverse=True)
            self.past_runs = self.past_runs[:50]

        except ClientError as e:
            print(f"S3 scan error: {e}")


class SuiteStatus(str, Enum):
    IDLE = "idle"
    WARMING_A = "warming_a"      # Stack A wizard starting up
    WARMING_B = "warming_b"      # Stack B wizard starting up
    WARMING_BOTH = "warming_both"  # Both starting
    RUNNING = "running"          # At least one stack is ready
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


# Per-stack config: which GPUs, ports, suffix for each parallel stack
# Dynamically detect GPU count and create 1 stack per 2 GPUs.
# g6e.12xlarge (4 GPUs) → 2 stacks; g6e.48xlarge (8 GPUs) → 4 stacks.
def _build_stack_configs() -> list[dict]:
    """Build stack configs based on available GPUs (2 GPUs per stack)."""
    try:
        import subprocess
        result = subprocess.run(  # nosec B603  # list args, static command
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        gpu_count = len(result.stdout.strip().splitlines()) if result.returncode == 0 else 4
    except Exception:
        gpu_count = 4  # default fallback
    num_stacks = gpu_count // 2
    labels = "abcdefgh"
    configs = []
    for i in range(num_stacks):
        configs.append({
            "label": labels[i],
            "gpu_offset": i * 2,
            "baseport": 6000 + i * 1000,
            "manual_port": 8081 + i,
            "suffix": f"_{labels[i]}",
        })
    return configs

STACK_CONFIGS = _build_stack_configs()


@dataclass
class StackInfo:
    """State for one parallel stack."""
    label: str
    scene_id: str
    port: int           # manual driver port
    gpu_offset: int
    baseport: int
    pid: int | None = None
    ready: bool = False
    finished: bool = False
    exit_code: int | None = None
    log_file: str = ""

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "scene_id": self.scene_id,
            "port": self.port,
            "gpu_offset": self.gpu_offset,
            "ready": self.ready,
            "finished": self.finished,
            "exit_code": self.exit_code,
        }


@dataclass
class SuiteState:
    scenes: list[str]
    stacks: list[StackInfo]
    active_index: int = 0     # which stack the UI proxy points to
    status: SuiteStatus = SuiteStatus.WARMING_BOTH

    @property
    def current_scene(self) -> str | None:
        if 0 <= self.active_index < len(self.stacks):
            return self.stacks[self.active_index].scene_id
        return None

    @property
    def active_port(self) -> int:
        if 0 <= self.active_index < len(self.stacks):
            return self.stacks[self.active_index].port
        return 8081

    @property
    def total(self) -> int:
        return len(self.scenes)

    def to_dict(self) -> dict:
        return {
            "scenes": self.scenes,
            "active_index": self.active_index,
            "current_scene": self.current_scene,
            "active_port": self.active_port,
            "total": self.total,
            "status": self.status.value,
            "stacks": [s.to_dict() for s in self.stacks],
        }


class SuiteRunner:
    """Manages parallel Drive Suite stacks.

    Each scene gets its own run-alpasim.sh process with separate GPU offset,
    baseport, and manual driver port. This avoids Docker port collisions
    (the wizard uses network_mode: host).
    """

    def __init__(self, runner: AlpaSimRunner):
        self.runner = runner
        self.suite: SuiteState | None = None
        self._processes: list[subprocess.Popen | None] = []
        self._monitor_tasks: list[asyncio.Task] = []
        self._watchdog_task: asyncio.Task | None = None

    @property
    def is_suite_running(self) -> bool:
        return self.suite is not None and self.suite.status in (
            SuiteStatus.WARMING_A, SuiteStatus.WARMING_B,
            SuiteStatus.WARMING_BOTH, SuiteStatus.RUNNING,
        )

    async def launch_suite(self, scene_ids: list[str], config: dict[str, Any]) -> SuiteState:
        """Launch parallel stacks with sliding window over scenes.

        If len(scene_ids) <= num_stacks, each scene gets its own stack.
        If len(scene_ids) > num_stacks, the first N scenes launch immediately
        and the rest queue.  advance_scene() rotates the window.
        """
        if self.runner.is_running:
            raise RuntimeError("A simulation is already running.")
        if not scene_ids:
            raise ValueError("No scenes provided for suite.")

        num_stacks = min(len(scene_ids), len(STACK_CONFIGS))
        initial_scenes = scene_ids[:num_stacks]
        self._scene_queue: list[str] = list(scene_ids[num_stacks:])
        self._suite_config: dict[str, Any] = config
        self._scene_order: list[str] = list(scene_ids)
        self._scenes_driven: int = 0  # how many scenes the user has finished driving

        # Build stacks
        stacks: list[StackInfo] = []
        for i, scene_id in enumerate(initial_scenes):
            sc = STACK_CONFIGS[i]
            stacks.append(StackInfo(
                label=sc["label"],
                scene_id=scene_id,
                port=sc["manual_port"],
                gpu_offset=sc["gpu_offset"],
                baseport=sc["baseport"],
                log_file=str(RUNS_DIR / f"suite_stack_{sc['label']}.log"),
            ))

        self.suite = SuiteState(
            scenes=list(scene_ids),
            stacks=stacks,
            status=SuiteStatus.WARMING_BOTH,
        )
        self._processes = []
        self._monitor_tasks = []

        # Force-clean any prior Docker containers + manual drivers. Rewritten to list-args
        # (shell=False); the command is fully static, no external input (ARCC BSC1).
        _ps = subprocess.run(["docker", "ps", "-aq"], capture_output=True, text=True, timeout=15)  # nosec B603  # list args, static command
        _ids = _ps.stdout.split()
        if _ids:
            subprocess.run(["docker", "rm", "-f", *_ids], capture_output=True, timeout=15)  # nosec B603  # list args, IDs from local docker ps
        subprocess.run(["pkill", "-9", "-f", "web_manual_driver.py"], capture_output=True, timeout=15)  # nosec B603  # list args, static command

        policy = config.get("policy", "manual")

        # Launch each stack sequentially (A first, then B) so GPU memory
        # clears between starts; each run-alpasim.sh waits for GPU clear internally.
        for i, stack in enumerate(stacks):
            cmd = self._build_stack_cmd(stack, config)
            print(f"[suite] Stack {stack.label}: {' '.join(cmd)}", flush=True)

            log_path = Path(stack.log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = open(log_path, "w")

            # list args (shell=False); cmd from _build_stack_cmd -> _build_cmd with
            # allowlist-validated scene_id/policy (ARCC BSC1). Not shell-parseable.
            proc = subprocess.Popen(  # nosec B603  # list args, validated input  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                start_new_session=True,
            )
            stack.pid = proc.pid
            self._processes.append(proc)
            print(f"[suite] Stack {stack.label} launched PID={proc.pid} log={stack.log_file}", flush=True)

            # Small delay between launches to stagger GPU init
            if i < len(stacks) - 1:
                await asyncio.sleep(1)

        # Start monitor tasks
        for i in range(len(stacks)):
            task = asyncio.create_task(self._monitor_stack(i))
            self._monitor_tasks.append(task)

        # Start watchdog
        self._watchdog_task = asyncio.create_task(self._watchdog())

        return self.suite

    def _build_stack_cmd(self, stack: StackInfo, config: dict[str, Any]) -> list[str]:
        """Build run-alpasim.sh command for one stack."""
        launch_config = {
            "scene_id": stack.scene_id,
            "policy": config.get("policy", "manual"),
            **{k: v for k, v in config.items() if k not in ("scene_ids", "scene_id")},
        }
        cmd = self.runner._build_cmd(launch_config)

        # Add parallel stack flags
        cmd.extend(["--gpu-offset", str(stack.gpu_offset)])
        cmd.extend(["--baseport", str(stack.baseport)])
        cmd.extend(["--manual-port", str(stack.port)])
        cmd.extend(["--run-dir-suffix", stack.label])  # _a, _b

        return cmd

    async def _monitor_stack(self, index: int):
        """Watch a stack's log file for readiness and completion."""
        if not self.suite:
            return
        stack = self.suite.stacks[index]
        proc = self._processes[index] if index < len(self._processes) else None
        if not proc:
            return

        log_path = Path(stack.log_file)
        # Wait for log file to appear
        for _ in range(60):
            if log_path.exists() and log_path.stat().st_size > 0:
                break
            await asyncio.sleep(1)

        # Tail the log looking for readiness markers
        last_pos = 0
        while True:
            # Check if process is still alive
            ret = proc.poll()
            if ret is not None:
                stack.finished = True
                stack.exit_code = ret
                print(f"[suite] Stack {stack.label} process {proc.pid} exited code={ret}", flush=True)
                break

            # Read new log content
            try:
                if log_path.exists():
                    with open(log_path, "r") as f:
                        f.seek(last_pos)
                        new_content = f.read()
                        last_pos = f.tell()

                    if new_content and not stack.ready:
                        # Readiness: manual driver is serving OR docker containers are up
                        if "Starting manual web driver" in new_content or \
                           "Manual Drive UI:" in new_content:
                            stack.ready = True
                            print(f"[suite] Stack {stack.label} READY (manual driver up) port={stack.port}", flush=True)
                            self._update_suite_status()
            except Exception as e:
                print(f"[suite-mon] Error reading log for stack {stack.label}: {e}", flush=True)

            await asyncio.sleep(2)

        self._update_suite_status()

    def _update_suite_status(self):
        """Update suite status based on stack states."""
        if not self.suite:
            return
        if self.suite.status in (SuiteStatus.CANCELLED, SuiteStatus.COMPLETED, SuiteStatus.FAILED):
            return

        stacks = self.suite.stacks
        any_ready = any(s.ready for s in stacks)
        all_ready = all(s.ready for s in stacks)
        all_finished = all(s.finished for s in stacks)
        any_failed = any(s.finished and s.exit_code != 0 for s in stacks)

        if all_finished:
            self.suite.status = SuiteStatus.COMPLETED if not any_failed else SuiteStatus.FAILED
        elif all_ready:
            self.suite.status = SuiteStatus.RUNNING
        elif any_ready:
            # At least one ready, transition based on which
            if stacks[0].ready and not stacks[0].finished:
                self.suite.status = SuiteStatus.WARMING_B
            elif len(stacks) > 1 and stacks[1].ready and not stacks[1].finished:
                self.suite.status = SuiteStatus.WARMING_A
            else:
                self.suite.status = SuiteStatus.RUNNING
        else:
            self.suite.status = SuiteStatus.WARMING_BOTH

    async def _watchdog(self):
        """Monitor all stacks for completion."""
        try:
            while self.is_suite_running:
                await asyncio.sleep(5)

                # Check if all processes exited
                all_dead = all(
                    proc is not None and proc.poll() is not None
                    for proc in self._processes
                )
                if all_dead and self.suite and self.suite.status not in (
                    SuiteStatus.COMPLETED, SuiteStatus.CANCELLED, SuiteStatus.FAILED,
                ):
                    # Give monitors a moment to update
                    await asyncio.sleep(2)
                    self._update_suite_status()
                    break
        except asyncio.CancelledError:
            pass

    async def advance_scene(self) -> dict:
        """Advance to the next scene in the sliding window.

        1. Record the active stack index.
        2. Move active_index to the next stack (round-robin).
        3. If there are queued scenes, kill the *old* stack's process and
           relaunch it with the next queued scene.
        4. Return updated suite status.
        """
        if not self.suite or not self.is_suite_running:
            return {"error": "No running suite"}

        stacks = self.suite.stacks
        num_stacks = len(stacks)
        if num_stacks == 0:
            return {"error": "No stacks"}

        old_index = self.suite.active_index
        self._scenes_driven = getattr(self, '_scenes_driven', 0) + 1

        # Check if all scenes have been driven
        total_scenes = len(self._scene_order) if hasattr(self, '_scene_order') else len(self.suite.scenes)
        if self._scenes_driven >= total_scenes:
            # All scenes driven — mark suite complete
            await self.stop_suite()
            self.suite.status = SuiteStatus.COMPLETED
            return self.get_suite_status()

        # Rotate active_index
        new_index = (old_index + 1) % num_stacks
        self.suite.active_index = new_index

        # If there are queued scenes, recycle the old stack with the next scene
        if hasattr(self, '_scene_queue') and self._scene_queue:
            next_scene = self._scene_queue.pop(0)
            await self._recycle_stack(old_index, next_scene)

        return self.get_suite_status()

    async def _recycle_stack(self, stack_index: int, new_scene_id: str):
        """Kill the process on a stack and relaunch it with a new scene."""
        if not self.suite:
            return

        stack = self.suite.stacks[stack_index]
        print(f"[suite] Recycling stack {stack.label} (port {stack.port}): "
              f"{stack.scene_id} → {new_scene_id}", flush=True)

        # Kill the old process
        if stack_index < len(self._processes):
            proc = self._processes[stack_index]
            if proc and proc.poll() is None:
                try:
                    pgid = os.getpgid(proc.pid)
                    os.killpg(pgid, 9)
                except (ProcessLookupError, OSError):
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                try:
                    proc.wait(timeout=10)
                except Exception:
                    pass

        # Cancel old monitor task
        if stack_index < len(self._monitor_tasks):
            task = self._monitor_tasks[stack_index]
            if task and not task.done():
                task.cancel()

        # Update stack info
        stack.scene_id = new_scene_id
        stack.ready = False
        stack.finished = False
        stack.exit_code = None
        stack.log_file = str(RUNS_DIR / f"suite_stack_{stack.label}.log")

        # Launch new process
        config = self._suite_config if hasattr(self, '_suite_config') else {}
        cmd = self._build_stack_cmd(stack, config)
        print(f"[suite] Relaunching stack {stack.label}: {' '.join(cmd)}", flush=True)

        log_path = Path(stack.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Truncate old log
        log_fh = open(log_path, "w")

        # list args (shell=False); cmd from _build_stack_cmd -> _build_cmd with
        # allowlist-validated scene_id/policy (ARCC BSC1). Not shell-parseable.
        proc = subprocess.Popen(  # nosec B603  # list args, validated input  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            start_new_session=True,
        )
        stack.pid = proc.pid
        self._processes[stack_index] = proc
        print(f"[suite] Stack {stack.label} relaunched PID={proc.pid} scene={new_scene_id}", flush=True)

        # Start new monitor
        monitor_task = asyncio.create_task(self._monitor_stack(stack_index))
        self._monitor_tasks[stack_index] = monitor_task

    def get_suite_status(self) -> dict:
        """Return current suite state."""
        if not self.suite:
            return {"status": "idle"}
        result = self.suite.to_dict()
        result["queue_remaining"] = len(self._scene_queue) if hasattr(self, '_scene_queue') else 0
        result["scenes_driven"] = getattr(self, '_scenes_driven', 0)
        result["total_scenes"] = len(self._scene_order) if hasattr(self, '_scene_order') else len(self.suite.scenes)
        return result

    async def stop_suite(self) -> bool:
        """Cancel the entire suite — kill all stack processes."""
        if self.suite:
            self.suite.status = SuiteStatus.CANCELLED

        # Cancel monitor tasks
        for task in self._monitor_tasks:
            if not task.done():
                task.cancel()
        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()

        # Kill all stack processes
        for proc in self._processes:
            if proc and proc.poll() is None:
                try:
                    pgid = os.getpgid(proc.pid)
                    os.killpg(pgid, 9)
                except (ProcessLookupError, OSError):
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass

        # Force cleanup Docker + manual drivers. Rewritten to list-args (shell=False); the
        # command is fully static, no external input (ARCC BSC1).
        _ps = subprocess.run(["docker", "ps", "-aq"], capture_output=True, text=True, timeout=15)
        _ids = _ps.stdout.split()
        if _ids:
            subprocess.run(["docker", "rm", "-f", *_ids], capture_output=True, timeout=15)
        subprocess.run(["pkill", "-9", "-f", "web_manual_driver.py"], capture_output=True, timeout=15)

        self._processes = []
        self._monitor_tasks = []
        return True

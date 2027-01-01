"""Build and check the commands that the FiftyOne plugin starts. It imports no fiftyone, so the tests can import it.

Each identifier passes an allowlist before it goes on argv, and a value goes only into one argv element or env.
Billed commands start only after Start in a dialog on the desktop screen (docs/design/desktop-search-and-labels.md D7).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

RUN_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
CAMERAS_RE = re.compile(r"^(all|[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*)$")
FILTER_RE = re.compile(r"^[A-Za-z0-9_=|,.-]*$")  # search query --filter
EXECUTION_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")  # a Step Functions execution name
# runs/transfer/<execution>-<i>/ (bin/pipeline-run.sh run_name)
TRANSFER_JOB_RE = re.compile(r"^(pai-(?:search-)?\d{8}T\d{6}Z-[0-9a-f]{6})-(\d{1,4})$")
# The same as HIT_KEY in bin/lib/search_generate.py
CLIP_KEY_RE = re.compile(
    r"^clips/source=[a-z0-9][a-z0-9-]{1,31}/drive_id=[a-z0-9][a-z0-9-]{2,62}/window=[1-9][0-9]{0,3}s/clip=[0-9]{6}/[a-z0-9][a-z0-9_-]{0,63}\.mp4$"
)
MODES = ("hybrid", "vector", "keyword")
SOURCES = ("cuboids", "detections", "both")
MAX_QUERY = 500
CDS_DATASET = "pai-cds-clips"  # replaced at each search
MAX_VARIANT_CLIPS = 20  # the same as QUERY_K_MAX of bin/pipeline-run.sh
PRESET_PREFIX = "real2real_"  # sim2real takes a simulator render as input
DEFAULT_PRESET = "real2real_snow"
MAX_PARALLEL_MAX = 2  # Transfer CE: maxvCpus 16 / 8 vCPU (stacks/gpu_batch_stack.py)
CLIPS_PER_JOB_MAX = 8  # the same as bin/pipeline-run.sh
# The annotation run key of pai-fiftyone review
ANNO_KEY_RE = re.compile(r"^cvat_[0-9]{8}_[0-9]{6}$")
GT_CHOICES = ("auto", "ground_truth", "reviewed")  # auto = reviewed if there is one, else ground_truth


def check_run(run: str, what: str = "run ID") -> str:
    if not isinstance(run, str) or not RUN_RE.match(run) or set(run) == {"."}:
        raise ValueError(f"invalid {what}: {run!r}")
    return run


def check_cameras(cams: str) -> str:
    cams = (cams or "all").strip()
    if not CAMERAS_RE.match(cams):
        raise ValueError(f"CAMERAS must be all or camera IDs separated by commas: {cams!r}")
    return cams


def _int(v, lo: int, hi: int, what: str) -> Optional[str]:
    if v in (None, ""):
        return None
    if not (isinstance(v, int) or (isinstance(v, str) and v.isdigit())) or not lo <= int(v) <= hi:
        raise ValueError(f"{what} must be an integer in [{lo}, {hi}]")
    return str(int(v))


def cli(repo: Path, *words: str) -> List[str]:
    """The clone's CLI with -I (no working directory, no PYTHON* variables): the form that confirm accepts."""
    return [str(Path(repo) / ".venv" / "bin" / "python"), "-I", "-m", "pipeline_cli", *words]


def confirmed(text: str, argv: List[str]) -> List[str]:
    """Wrap a billed argv in pai-fiftyone confirm: it runs only after Start in the desktop dialog."""
    return ["pai-fiftyone", "confirm", text, *argv]


def _query(query: str) -> str:
    q = (query or "").strip()
    if not q or len(q) > MAX_QUERY or any(ord(c) < 32 for c in q):
        raise ValueError(f"query must be 1-{MAX_QUERY} printable characters")
    return q


def search_command(query: str, k=10, mode: str = "hybrid", flt: str = "") -> Tuple[List[str], Dict[str, str]]:
    """pai-fiftyone search. The search instance bills, so it starts only after the desktop dialog."""
    q = _query(query)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if not FILTER_RE.match(flt or ""):
        raise ValueError(
            "filter: use the search query --filter syntax, e.g. tag_weather=rain|snow,tag_has_pedestrians=true"
        )
    env = {"K": _int(k, 1, 100, "top_k") or "10", "MODE": mode, "FILTER": flt or "", "SYNC": "0"}
    text = (
        f"search query: one query instance in the ingest VPC, billed until it ends on its own.\n"
        f"Query: {q}\nResults: {env['K']}, mode {mode}, filter {flt or '-'}"
    )
    return confirmed(text, ["pai-fiftyone", "search", q]), env


def cds_search_command(query: str, k=10) -> Tuple[List[str], Dict[str, str]]:
    """A text search in the desktop's CDS -> CDS_DATASET. Nothing bills."""
    return ["pai-fiftyone", "cds-search", _query(query)], {"K": _int(k, 1, 100, "top_k") or "10"}


def presets(repo: Path) -> List[str]:
    """The real2real_* presets of scripts/transfer_presets/."""
    d = Path(repo) / "scripts" / "transfer_presets"
    return sorted(p.stem for p in d.glob(f"{PRESET_PREFIX}*.json") if RUN_RE.match(p.stem))


def check_clip_keys(keys) -> List[str]:
    """Unique clip keys in order, each an .mp4 under clips/, at most MAX_VARIANT_CLIPS."""
    out: List[str] = []
    for k in keys or []:
        if not isinstance(k, str) or not CLIP_KEY_RE.match(k) or ".." in k:
            raise ValueError(f"not a clip key clips/source=<s>/drive_id=<id>/…/<clip>.mp4: {k!r}")
        if k not in out:
            out.append(k)
    if not out:
        raise ValueError("no clip keys in the selection")
    if len(out) > MAX_VARIANT_CLIPS:
        raise ValueError(
            f"select at most {MAX_VARIANT_CLIPS} clips ({len(out)} selected); for more run "
            "`pipeline run --clips clips/source=<s>/drive_id=<id>/` in a terminal"
        )
    return out


def generate_command(
    repo: Path, dataset: str, keys, chosen, max_parallel=MAX_PARALLEL_MAX, clips_per_job=1
) -> Tuple[List[str], Dict[str, str]]:
    """pai-fiftyone generate <dataset> <key>…. Guardrail and quality gate values cannot be passed: the jobs use the
    defaults."""
    names = presets(repo)
    wanted = list(chosen or [])
    if not wanted or any(p not in names for p in wanted):
        raise ValueError(f"choose presets from {names} (got {wanted})")
    env = {
        "PRESET": ",".join(p for p in names if p in wanted),
        "MAX_PARALLEL": _int(max_parallel, 1, MAX_PARALLEL_MAX, "max_parallel") or str(MAX_PARALLEL_MAX),
        "CLIPS_PER_JOB": _int(clips_per_job, 1, CLIPS_PER_JOB_MAX, "clips_per_job") or "1",
    }
    return ["pai-fiftyone", "generate", check_run(dataset, "dataset name"), *check_clip_keys(keys)], env


def load_command(
    run: str, cameras: str = "all", frame_step=None, max_frames=None, min_score=None
) -> Tuple[List[str], Dict[str, str]]:
    env = {"CAMERAS": check_cameras(cameras)}
    for k, v, lo, hi in (("FRAME_STEP", frame_step, 1, 10**6), ("MAX_FRAMES", max_frames, 1, 10**6)):
        x = _int(v, lo, hi, k)
        if x:
            env[k] = x
    if min_score not in (None, ""):
        f = float(min_score)
        if not 0.0 <= f <= 1.0:
            raise ValueError("min_score must be in [0, 1]")
        env["MIN_SCORE"] = str(f)
    return ["pai-fiftyone", "load", check_run(run, "autolabel run ID")], env


def render_command(
    repo: Path, run: str, cameras: str = "camera_front_wide_120fov", source: str = "cuboids"
) -> Tuple[List[str], Dict[str, str]]:
    """launch annotation. The GPU instance bills, so --yes comes only after the desktop dialog."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    run, cameras = check_run(run, "autolabel run ID"), check_cameras(cameras)
    text = (
        f"launch annotation: one GPU instance, billed until it terminates itself.\n"
        f"Auto-label run: {run}\nCameras: {cameras}, boxes: {source}"
    )
    return confirmed(
        text,
        [
            *cli(repo, "launch", "annotation"),
            f"--autolabel-run={run}",
            f"--cameras={cameras}",
            f"--source={source}",
            "--yes",
        ],
    ), {}


def _fraction(v, lo: float, hi: float, what: str) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number in ({lo}, {hi})") from None
    if not lo < f < hi:
        raise ValueError(f"{what} must be a number in ({lo}, {hi})")
    return str(f)


def review_command(dataset: str) -> Tuple[List[str], Dict[str, str]]:
    """Send the frames and cuboids to this desktop's CVAT. Nothing bills: the only target is localhost."""
    return ["pai-fiftyone", "review", check_run(dataset, "dataset name")], {}


def review_load_command(dataset: str, anno_key: str) -> Tuple[List[str], Dict[str, str]]:
    if not isinstance(anno_key, str) or not ANNO_KEY_RE.match(anno_key):
        raise ValueError(f"not an annotation run of pai-fiftyone review: {anno_key!r}")
    return ["pai-fiftyone", "review-load", check_run(dataset, "dataset name"), anno_key], {}


def evaluate_command(dataset: str, gt: str = "auto", iou=0.5) -> Tuple[List[str], Dict[str, str]]:
    if gt not in GT_CHOICES:
        raise ValueError(f"ground truth must be one of {GT_CHOICES}")
    return ["pai-fiftyone", "evaluate", check_run(dataset, "dataset name")], {
        "GT": gt,
        "IOU": _fraction(iou, 0.0, 1.0, "IoU"),
    }


def brain_command(dataset: str, threshold=0.2) -> Tuple[List[str], Dict[str, str]]:
    return ["pai-fiftyone", "brain", check_run(dataset, "dataset name")], {
        "THRESHOLD": _fraction(threshold, 0.0, 2.0, "threshold")
    }


def videos_command(run: str) -> Tuple[List[str], Dict[str, str]]:
    return ["pai-fiftyone", "videos", check_run(run, "annotation run ID")], {}


def variants_load_command(execution: str) -> Tuple[List[str], Dict[str, str]]:
    if not isinstance(execution, str) or not EXECUTION_RE.match(execution):
        raise ValueError(f"invalid execution name: {execution!r}")
    return ["pai-fiftyone", "variants", execution], {}


def list_executions(root: Path = Path("/mnt/runs"), limit: int = 50) -> List[str]:
    """Execution names from the child jobs in /mnt/runs/transfer/, newest first. Empty without S3 Files."""
    newest: Dict[str, float] = {}
    try:
        for p in (Path(root) / "transfer").iterdir():
            m = TRANSFER_JOB_RE.match(p.name)
            if m and p.is_dir():
                newest[m.group(1)] = max(newest.get(m.group(1), 0.0), p.stat().st_mtime)
    except OSError:
        return []
    return sorted(newest, key=newest.get, reverse=True)[:limit]


def search_load_command(run: str) -> Tuple[List[str], Dict[str, str]]:
    return ["pai-fiftyone", "search-load", check_run(run, "search run ID")], {}


def list_runs(stage: str, root: Path = Path("/mnt/runs"), limit: int = 50) -> List[str]:
    """The runs of a stage on /mnt/runs, newest first (stacks/layout.py). Empty without S3 Files."""
    root = Path(root)
    runs = []
    for d in sorted((root / f"stage={stage}").glob("dt=*")):
        try:
            for p in d.iterdir():
                name = p.name[len("run_id=") :] if p.name.startswith("run_id=") else None
                if name and RUN_RE.match(name) and p.is_dir():
                    runs.append((p.stat().st_mtime, name))
        except OSError:
            continue
    return [n for _, n in sorted(runs, reverse=True)[:limit]]


def log_path(name: str, home: Optional[Path] = None) -> Path:
    base = Path(home or os.environ.get("PAI_FIFTYONE_HOME") or Path.home() / "pai-fiftyone") / "logs"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{re.sub(r'[^A-Za-z0-9._-]+', '-', name)}.log"

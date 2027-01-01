"""@pai-auto/review: the desktop's FiftyOne plugin. Each operator runs a pai-fiftyone command of pai_commands.py.

It has no connection to the search index and starts no stage (pai-run does). Billed actions start only after Start
in a dialog on the desktop's screen, which a browser page cannot answer.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import fiftyone.operators as foo
import fiftyone.operators.types as types

try:
    from . import pai_commands as pc
except ImportError:
    import pai_commands as pc

sys.path.insert(0, os.environ.get("PAI_LIB", "/usr/local/lib/pai"))
try:
    import fo_dataset  # scripts/desktop/lib/
except ImportError:  # pragma: no cover - outside the desktop
    fo_dataset = None

logger = logging.getLogger(__name__)
REPO = Path(os.environ.get("PAI_REPO", str(Path.home() / "sample-physical-ai-autonomous-vehicle-toolchain")))
ANY = "(any)"


def _words(argv) -> list:
    """The words after pai-fiftyone: the plugin starts no other program."""
    if not argv or argv[0] != "pai-fiftyone":
        raise ValueError("the plugin starts pai-fiftyone only")
    return list(argv[1:])


def _spawn(argv, env: dict, name: str) -> str:
    """Start in a new session, so it goes on after FiftyOne stops. Returns the log path."""
    log = pc.log_path(name)
    with open(log, "ab") as f:
        subprocess.Popen(
            ["pai-fiftyone", *_words(argv)],
            stdout=f,
            stderr=subprocess.STDOUT,  # noqa: S603,S607
            stdin=subprocess.DEVNULL,
            env={**os.environ, **env},
            start_new_session=True,
        )
    return str(log)


def _call(argv, env: dict, timeout: int) -> subprocess.CompletedProcess:
    """Run to the end and keep its output."""
    return subprocess.run(
        ["pai-fiftyone", *_words(argv)],
        capture_output=True,
        text=True,  # noqa: S603,S607
        timeout=timeout,
        env={**os.environ, **env},
    )


def _run_choices(inputs, name: str, stage: str, label: str, required: bool = True):
    runs = pc.list_runs(stage)
    if runs:
        ch = types.Choices()
        for r in runs:
            ch.add_choice(r, label=r)
        inputs.enum(name, ch.values(), required=required, label=label, view=types.AutocompleteView())
    else:
        inputs.str(name, required=required, label=label, description=f"a {stage} run ID (pai runs list {stage})")


def _button(label: str, icon: str):
    """A sample-grid button that opens the input dialog."""
    return types.Placement(
        types.Places.SAMPLES_GRID_SECONDARY_ACTIONS, types.Button(label=label, icon=icon, prompt=True)
    )


def _outputs(*fields):  # string outputs only
    outputs = types.Object()
    for name, label in fields:
        outputs.str(name, label=label)
    return types.Property(outputs)


class PaiSearch(foo.Operator):
    """Start search query in the background."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_search",
            label="Search clips (search query)",
            description="Cosmos-Embed1 k-NN + BM25 over the PhysicalAiAutoSearch index",
            icon="manage_search",
        )

    def resolve_placement(self, ctx):
        return _button("Search clips", "manage_search")

    def resolve_input(self, ctx):
        inputs = types.Object()
        inputs.str("query", required=True, label="Search query")
        inputs.enum(
            "mode",
            list(pc.MODES),
            default="hybrid",
            label="Mode (hybrid = vector k-NN + BM25, vector = Cosmos-Embed1 k-NN, keyword = BM25)",
        )
        inputs.int("top_k", default=10, min=1, max=100, label="Results")
        inputs.str(
            "filter",
            default="",
            required=False,
            label="Tag filter (search query --filter)",
            description="e.g. tag_weather=rain|snow,tag_has_pedestrians=true",
        )
        inputs.view(
            "note",
            types.Notice(
                label=(
                    "Billed: starts one query instance after you press Start in a dialog on the desktop display. It needs "
                    "operator credentials (the desktop role only reads results): set AWS_PROFILE before pai-fiftyone app, or "
                    "run `search query` elsewhere and use 'Load search result'."
                )
            ),
        )
        return types.Property(inputs)

    def execute(self, ctx):
        argv, env = pc.search_command(
            ctx.params["query"],
            ctx.params.get("top_k", 10),
            ctx.params.get("mode", "hybrid"),
            ctx.params.get("filter") or "",
        )
        log = _spawn(argv, env, "search")
        return {
            "status": (
                "a dialog on the desktop display asks first; after Start the search takes about 10 minutes "
                "and loads as dataset pai-search-<run>"
            ),
            "log": log,
        }

    def resolve_output(self, ctx):
        return _outputs(("status", "Status"), ("log", "Log"))


class PaiSearchLoad(foo.Operator):
    """A search query result and its hit clips -> the dataset pai-search-<run>."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_search_load",
            label="Load search result",
            description="search query result -> dataset (read only)",
            icon="cloud_download",
        )

    def resolve_placement(self, ctx):
        return _button("Load search result", "cloud_download")

    def resolve_input(self, ctx):
        inputs = types.Object()
        runs = []
        try:
            out = subprocess.run(["pai-fiftyone", "search-runs"], capture_output=True, text=True, timeout=60)  # noqa: S603,S607
            runs = [r for r in out.stdout.split() if pc.RUN_RE.match(r)][::-1]
        except (OSError, subprocess.SubprocessError):
            pass
        if runs:
            inputs.enum("run", runs, required=True, label="Search run (newest first)", view=types.AutocompleteView())
        else:
            inputs.str("run", required=True, label="Search run ID (search query prints RUN_ID=<id>)")
        return types.Property(inputs)

    def execute(self, ctx):
        argv, env = pc.search_load_command(ctx.params["run"])
        r = _call(argv, env, 1800)
        if r.returncode != 0:
            return {"dataset": "", "status": (r.stderr or r.stdout)[-500:]}
        return {"dataset": f"pai-search-{ctx.params['run']}", "status": "loaded: select the dataset (sort by rank)"}

    def resolve_output(self, ctx):
        return _outputs(("dataset", "Dataset"), ("status", "Status"))


class PaiCdsSearch(foo.Operator):
    """A text search in this desktop's CDS -> pai-cds-clips (nothing bills)."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_cds_search",
            label="Search clips (desktop CDS)",
            description="Cosmos-Embed1-224p text search over this desktop's CDS index",
            icon="travel_explore",
        )

    def resolve_placement(self, ctx):
        return _button("Search clips (desktop CDS)", "travel_explore")

    def resolve_input(self, ctx):
        inputs = types.Object()
        inputs.str("query", required=True, label="Search query")
        inputs.int("top_k", default=10, min=1, max=100, label="Results")
        inputs.view(
            "note",
            types.Notice(
                label=(
                    "Searches the CDS index on this desktop (pai-cds up; clips come in with pai-cds sync). Its scores come from "
                    "Cosmos-Embed1-224p and are not comparable with search query. The result replaces dataset pai-cds-clips."
                )
            ),
        )
        return types.Property(inputs)

    def execute(self, ctx):
        argv, env = pc.cds_search_command(ctx.params["query"], ctx.params.get("top_k", 10))
        r = _call(argv, env, 600)
        if r.returncode != 0:
            return {"dataset": "", "status": (r.stderr or r.stdout)[-500:]}
        return {"dataset": pc.CDS_DATASET, "status": "loaded: open the dataset (sort by rank)"}

    def resolve_output(self, ctx):
        return _outputs(("dataset", "Dataset"), ("status", "Status"))


class PaiTagFilter(foo.Operator):
    """Filter the loaded samples by the search tags (tag_*)."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_tag_filter",
            label="Tag filter",
            description="Filter loaded clips by structured tags",
            icon="filter_alt",
            dynamic=True,
        )

    def resolve_placement(self, ctx):
        return _button("Tag filter", "filter_alt")

    def _tag_fields(self, ctx) -> dict:
        if ctx.dataset is None:
            return {}
        return {k: v for k, v in ctx.dataset.get_field_schema().items() if k.startswith("tag_")}

    def resolve_input(self, ctx):
        import fiftyone as fo

        inputs = types.Object()
        fields = self._tag_fields(ctx)
        if not fields:
            inputs.view("none", types.Notice(label="No tag_* fields in this dataset (load a search result first)"))
        for k, f in sorted(fields.items()):
            label = k[len("tag_") :].replace("_", " ")
            if isinstance(f, fo.BooleanField):
                inputs.enum(k, ["any", "yes", "no"], default="any", label=label, required=False)
            elif isinstance(f, fo.IntField):
                inputs.int(k + "__min", required=False, label=f"{label} (min)")
                inputs.int(k + "__max", required=False, label=f"{label} (max)")
            elif isinstance(f, (fo.StringField, fo.ListField)):
                try:
                    values = sorted(str(v) for v in ctx.dataset.distinct(k) if v is not None)
                except Exception:
                    values = []
                if values and len(values) <= 50:
                    inputs.enum(k, [ANY] + values, default=ANY, label=label, required=False)
        inputs.str(
            "filter",
            default="",
            required=False,
            label="Or a search query --filter string",
            description="e.g. tag_weather=rain|snow,tag_scene_complexity=3-8",
        )
        return types.Property(inputs)

    def execute(self, ctx):
        import fiftyone as fo

        if fo_dataset is None:
            raise RuntimeError("fo_dataset.py not found under /usr/local/lib/pai (desktop setup)")
        fields = self._tag_fields(ctx)
        sel = {}
        for k in fields:
            if (k + "__min") in ctx.params or (k + "__max") in ctx.params:
                lo, hi = ctx.params.get(k + "__min"), ctx.params.get(k + "__max")
                if lo is not None or hi is not None:
                    sel[k] = (int(lo if lo is not None else -(10**6)), int(hi if hi is not None else 10**6))
            elif ctx.params.get(k) not in (None, "", ANY, "any"):
                sel[k] = ctx.params[k]
        conds = fo_dataset.tag_conditions(sel) + fo_dataset.filter_conditions(ctx.params.get("filter") or "")
        if not conds:
            ctx.trigger("clear_view")
            return {"count": len(ctx.dataset), "filters_applied": 0}
        arrays = [k for k, f in fields.items() if isinstance(f, fo.ListField)]
        view = ctx.dataset.match(fo_dataset.view_expression(conds, arrays))
        if "rank" in ctx.dataset.get_field_schema():
            view = view.sort_by("rank")
        ctx.trigger("set_view", params={"view": view._serialize()})
        return {"count": len(view), "filters_applied": len(conds)}

    def resolve_output(self, ctx):
        outputs = types.Object()
        outputs.int("count", label="Clips matched")
        outputs.int("filters_applied", label="Filters applied")
        return types.Property(outputs)


class PaiLoadAutolabel(foo.Operator):
    """An autolabel run -> 3D and 2D boxes, in the background."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_load_autolabel",
            label="Load auto-label run",
            description="autolabel run -> grouped dataset (3D cuboids + 2D projections)",
            icon="view_in_ar",
        )

    def resolve_placement(self, ctx):
        return _button("Load auto-labels", "view_in_ar")

    def resolve_input(self, ctx):
        inputs = types.Object()
        _run_choices(inputs, "run", "autolabel", "Auto-label run (newest first)")
        inputs.str("cameras", default="all", label="Cameras (all or camera IDs, comma-separated)")
        inputs.int("frame_step", default=1, min=1, label="Every Nth lidar frame")
        inputs.int("max_frames", required=False, min=1, label="Max frames (empty = all)")
        inputs.float("min_score", default=0.0, min=0.0, max=1.0, label="Min score")
        return types.Property(inputs)

    def execute(self, ctx):
        p = ctx.params
        argv, env = pc.load_command(
            p["run"], p.get("cameras") or "all", p.get("frame_step"), p.get("max_frames"), p.get("min_score")
        )
        log = _spawn(argv, env, f"load-{p['run']}")
        return {"status": f"loading as dataset pai-autolabel-{p['run']} (clip download + frame extraction)", "log": log}

    def resolve_output(self, ctx):
        return _outputs(("status", "Status"), ("log", "Log"))


class PaiRenderOverlays(foo.Operator):
    """Start the annotation videos: launch annotation."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_render_overlays",
            label="Render overlay videos (launch annotation)",
            description="Draw the auto-label boxes on the clip cameras (one GPU instance)",
            icon="movie",
        )

    def resolve_placement(self, ctx):
        return _button("Render overlays", "movie")

    def resolve_input(self, ctx):
        inputs = types.Object()
        _run_choices(inputs, "run", "autolabel", "Auto-label run (newest first)")
        inputs.str("cameras", default="camera_front_wide_120fov", label="Cameras (all or camera IDs)")
        inputs.enum(
            "source",
            list(pc.SOURCES),
            default="cuboids",
            label="Boxes (cuboids = tracks, detections = raw detections, both)",
        )
        inputs.view(
            "note",
            types.Notice(
                label=(
                    "Billed: launches one GPU instance (until it self-terminates at the runner's shutdown guard) after you "
                    "press Start in a dialog on the desktop display. Needs PhysicalAiAutoDesktop with [tools.desktop] "
                    "trigger = true and PhysicalAiAutoAnnotation ([stages.annotation] enabled = true)."
                )
            ),
        )
        return types.Property(inputs)

    def execute(self, ctx):
        p = ctx.params
        argv, env = pc.render_command(
            REPO, p["run"], p.get("cameras") or "camera_front_wide_120fov", p.get("source") or "cuboids"
        )
        log = _spawn(argv, env, f"annotation-{p['run']}")
        return {
            "status": (
                "a dialog on the desktop display asks first; after Start, load the result with 'Load overlay videos'"
            ),
            "log": log,
        }

    def resolve_output(self, ctx):
        return _outputs(("status", "Status"), ("log", "Log"))


class PaiGenerateVariants(foo.Operator):
    """Transfer presets on the selected clips: the plan shows in a desktop dialog and starts only on Start."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_generate_variants",
            label="Generate variants: Cosmos (Transfer 2.5)",
            description="Transfer presets on the selected clips (pai-auto-transfer, billed)",
            icon="auto_awesome",
        )

    def resolve_placement(self, ctx):
        return _button("Generate variants", "auto_awesome")

    def resolve_input(self, ctx):
        inputs = types.Object()
        inputs.view(
            "selection",
            types.Notice(
                label=(
                    f"{len(ctx.selected or [])} sample(s) selected; their clip_key clips go to Transfer "
                    f"(at most {pc.MAX_VARIANT_CLIPS})."
                )
            ),
        )
        for p in pc.presets(REPO):
            inputs.bool(f"preset_{p}", default=p == pc.DEFAULT_PRESET, label=p)
        inputs.int(
            "max_parallel",
            default=pc.MAX_PARALLEL_MAX,
            min=1,
            max=pc.MAX_PARALLEL_MAX,
            label="Jobs at a time (MAX_PARALLEL)",
        )
        inputs.int("clips_per_job", default=1, min=1, max=pc.CLIPS_PER_JOB_MAX, label="Clips per job (CLIPS_PER_JOB)")
        inputs.view(
            "note",
            types.Notice(
                label=(
                    "Billed: starts pai-auto-transfer, GPU jobs on AWS Batch billed until each job ends. A dialog on the "
                    "desktop display shows the plan and its job-hour cap; nothing starts unless you press Start there. Needs "
                    "PhysicalAiAutoDesktop with [tools.desktop] trigger = true and [stages.orchestration] enabled = true "
                    "(data lake clips: [storage] data_lake_read = true)."
                )
            ),
        )
        return types.Property(inputs)

    def execute(self, ctx):
        ids = list(ctx.selected or [])
        if not ids:
            return {"status": "nothing selected: select clips in the grid first", "log": ""}
        if "clip_key" not in ctx.dataset.get_field_schema():
            return {
                "status": "this dataset has no clip_key: use Search clips (desktop CDS) or Load search result",
                "log": "",
            }
        keys = [k for k in ctx.dataset.select(ids).values("clip_key") if k]
        chosen = [p for p in pc.presets(REPO) if ctx.params.get(f"preset_{p}")]
        argv, env = pc.generate_command(
            REPO, ctx.dataset.name, keys, chosen, ctx.params.get("max_parallel"), ctx.params.get("clips_per_job")
        )
        log = _spawn(argv, env, f"generate-{ctx.dataset.name}")
        return {
            "status": (
                f"{len(argv) - 3} clip(s): a dialog on the desktop display shows the plan; nothing starts "
                "until you press Start there"
            ),
            "log": log,
        }

    def resolve_output(self, ctx):
        return _outputs(("status", "Status"), ("log", "Log"))


class PaiLoadVariants(foo.Operator):
    """The outputs of a pai-auto-transfer execution -> pai-variants-<name>."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_load_variants",
            label="Load variants",
            description="pai-auto-transfer outputs -> dataset (read only)",
            icon="collections",
        )

    def resolve_placement(self, ctx):
        return _button("Load variants", "collections")

    def resolve_input(self, ctx):
        inputs = types.Object()
        # Child runs have ULIDs, so /mnt/runs names only older executions: the operator types the name.
        names = pc.list_executions()
        inputs.str(
            "execution",
            required=True,
            label="Transfer execution name (Generate variants prints it)",
            description=("older executions: " + ", ".join(names[:5])) if names else None,
        )
        return types.Property(inputs)

    def execute(self, ctx):
        argv, env = pc.variants_load_command(ctx.params["execution"])
        r = _call(argv, env, 1800)
        if r.returncode != 0:
            return {"dataset": "", "status": (r.stderr or r.stdout)[-500:]}
        return {
            "dataset": f"pai-variants-{ctx.params['execution']}",
            "status": "loaded: verdict and guardrail per variant; rejected = moved to rejected/ by the quality gate",
        }

    def resolve_output(self, ctx):
        return _outputs(("dataset", "Dataset"), ("status", "Status"))


def _run(argv, env: dict, timeout: int = 1800) -> str:
    """Wait, then return the last output (stderr on a failure)."""
    r = _call(argv, env, timeout)
    return ((r.stdout if r.returncode == 0 else (r.stderr or r.stdout)) or "").strip()[-800:]


class PaiCvatReview(foo.Operator):
    """Send the autolabel cuboids to this desktop's CVAT as a 3D task."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_cvat_review",
            label="Review in CVAT",
            description="Send this dataset's lidar frames and auto-label cuboids to the desktop CVAT",
            icon="edit",
        )

    def resolve_placement(self, ctx):
        return _button("Review in CVAT", "edit")

    def resolve_input(self, ctx):
        inputs = types.Object()
        inputs.view(
            "note",
            types.Notice(
                label=(
                    "Sends the lidar frames of this dataset (load fewer with FRAME_STEP / MAX_FRAMES) with their auto-label "
                    "cuboids to CVAT on this desktop (run pai-cvat up first; nothing leaves the desktop). Correct them in Firefox "
                    "at http://localhost:8080 (user pai-admin, password: pai-cvat password), set every job to completed, then "
                    "use 'Load CVAT review'. One review per dataset."
                )
            ),
        )
        return types.Property(inputs)

    def execute(self, ctx):
        argv, env = pc.review_command(ctx.dataset.name)
        log = _spawn(argv, env, f"review-{ctx.dataset.name}")
        return {"status": "uploading to CVAT; the log names the annotation run for 'Load CVAT review'", "log": log}

    def resolve_output(self, ctx):
        return _outputs(("status", "Status"), ("log", "Log"))


class PaiCvatLoad(foo.Operator):
    """Load the CVAT corrections into reviewed, only when every job is completed."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_cvat_load",
            label="Load CVAT review",
            description="Corrected cuboids from the desktop CVAT -> field 'reviewed'",
            icon="download_done",
        )

    def resolve_placement(self, ctx):
        return _button("Load CVAT review", "download_done")

    def resolve_input(self, ctx):
        inputs = types.Object()
        runs = [k for k in (ctx.dataset.list_annotation_runs() if ctx.dataset else []) if pc.ANNO_KEY_RE.match(k)]
        if runs:
            inputs.enum("anno_key", runs, required=True, label="CVAT review run")
        else:
            inputs.view("none", types.Notice(label="No CVAT review of this dataset yet: use 'Review in CVAT' first"))
        return types.Property(inputs)

    def execute(self, ctx):
        argv, env = pc.review_load_command(ctx.dataset.name, ctx.params.get("anno_key"))
        return {"status": _run(argv, env)}

    def resolve_output(self, ctx):
        return _outputs(("status", "Status"))


class PaiEvaluate(foo.Operator):
    """Compare autolabel with ground_truth or reviewed."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_evaluate",
            label="Evaluate auto-labels",
            description="evaluate_detections: autolabel vs ground_truth or reviewed (3D IoU)",
            icon="fact_check",
        )

    def resolve_placement(self, ctx):
        return _button("Evaluate auto-labels", "fact_check")

    def resolve_input(self, ctx):
        inputs = types.Object()
        inputs.enum(
            "gt",
            list(pc.GT_CHOICES),
            default="auto",
            label="Ground truth (auto = reviewed when loaded, else the clip's ground_truth)",
        )
        inputs.float("iou", default=0.5, min=0.05, max=0.95, label="IoU threshold")
        return types.Property(inputs)

    def execute(self, ctx):
        argv, env = pc.evaluate_command(ctx.dataset.name, ctx.params.get("gt") or "auto", ctx.params.get("iou", 0.5))
        return {"status": _run(argv, env)}

    def resolve_output(self, ctx):
        return _outputs(("status", "Status"))


class PaiBrain(foo.Operator):
    """FiftyOne Brain on the CDS embedding ce1_224p."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_brain",
            label="Clip similarity (Brain)",
            description="Uniqueness, near duplicates and a t-SNE map from the CDS embeddings",
            icon="hub",
        )

    def resolve_placement(self, ctx):
        return _button("Clip similarity (Brain)", "hub")

    def resolve_input(self, ctx):
        inputs = types.Object()
        inputs.float("threshold", default=0.2, min=0.01, max=1.0, label="Near-duplicate distance threshold")
        inputs.view(
            "note",
            types.Notice(
                label=(
                    "Needs the ce1_224p embeddings of 'Search clips (desktop CDS)'; it refuses a dataset without them, so no "
                    "model is downloaded. Writes uniqueness, the near_duplicate tag and the t-SNE map ce1_tsne."
                )
            ),
        )
        return types.Property(inputs)

    def execute(self, ctx):
        argv, env = pc.brain_command(ctx.dataset.name, ctx.params.get("threshold", 0.2))
        return {"status": _run(argv, env)}

    def resolve_output(self, ctx):
        return _outputs(("status", "Status"))


class PaiLoadVideos(foo.Operator):
    """The videos of an annotation run -> pai-annotation-<run>."""

    @property
    def config(self):
        return foo.OperatorConfig(
            name="pai_load_videos",
            label="Load overlay videos",
            description="annotation run videos -> dataset",
            icon="video_library",
        )

    def resolve_placement(self, ctx):
        return _button("Load overlay videos", "video_library")

    def resolve_input(self, ctx):
        inputs = types.Object()
        _run_choices(inputs, "run", "annotation", "Annotation run (newest first)")
        return types.Property(inputs)

    def execute(self, ctx):
        argv, env = pc.videos_command(ctx.params["run"])
        r = _call(argv, env, 1800)
        status = "loaded" if r.returncode == 0 else (r.stderr or r.stdout)[-500:]
        return {"dataset": f"pai-annotation-{ctx.params['run']}", "status": status}

    def resolve_output(self, ctx):
        return _outputs(("dataset", "Dataset"), ("status", "Status"))


OPERATORS = (
    PaiSearch,
    PaiSearchLoad,
    PaiCdsSearch,
    PaiTagFilter,
    PaiLoadAutolabel,
    PaiRenderOverlays,
    PaiGenerateVariants,
    PaiLoadVariants,
    PaiLoadVideos,
    PaiCvatReview,
    PaiCvatLoad,
    PaiEvaluate,
    PaiBrain,
)


def register(plugin):
    for op in OPERATORS:
        plugin.register(op)
    logger.info("@pai-auto/review: %d operators", len(OPERATORS))

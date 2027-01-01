"""The shell scripts of scripts/ and containers/: RUNNERS (one run each, with the facts that the runner checks read)
and HELPERS (the others, with why each is no runner). tests/test_run_manifest.py checks that each is in one table.
"""

DEFAULTS = {
    "bucket": "gpu",  # of its run folder: gpu (artifacts), lake or restricted
    "record": "run.json",  # what ends its status record: "run.json", "evidence" or None (the search jobs' `catalog`)
    "evidence": None,  # the result file that ends the record with record="evidence" (RUN_MANIFEST_EVIDENCE)
    "hf": True,  # it reads the Hugging Face token
    "fail_closed": False,  # it stops before its work when it cannot load run_manifest.sh
    # "starter" (without it a runner stops after its billing guard), "event" (its S3 event), "job" (`pai data ncore`
    # allocates it) or None (no run of its own)
    "run_id": "starter",
    "pins_env": True,  # it loads pins.env itself (False: its job definition sets PIN_*)
    "sft": False,  # an Alpamayo SFT bench: checkpoints go into resume/ of its run folder
    "log": "{family}.log",  # uploaded into its run folder (None: no log)
    "hyperpod": False,  # it also runs on a shared HyperPod node, where PAI_NO_SHUTDOWN=1 skips every shutdown
}


def _row(family: str, roles: list[str], **facts) -> dict:
    """One runner: its folder family (runs/stage=<family>/), its IAM roles, DEFAULTS, then the row's own facts."""
    assert facts.keys() <= DEFAULTS.keys(), sorted(facts.keys() - DEFAULTS.keys())
    row = {"family": family, "roles": roles, **DEFAULTS, **facts}
    return {**row, "log": row["log"] and row["log"].format(family=family)}


RUNNERS = {
    # The stage runners of stacks/sfn_runner/stages.py
    "scripts/run_transfer.sh": _row("transfer", ["GpuInstanceRole", "TransferJobRole"]),
    "scripts/run_nurec.sh": _row("nurec", ["GpuInstanceRole", "NuRecJobRole"]),
    "scripts/run_nurec_render.sh": _row("nurec-render", ["GpuInstanceRole"]),
    # no Hugging Face model: an NGC renderer and NuRec scenes
    "scripts/run_nurec_serve.sh": _row("nurec-serve", ["AlpaSimInstanceRole"], hf=False),
    "scripts/run_alpasim.sh": _row("alpasim", ["AlpaSimInstanceRole", "AlpaSimJobRole"]),
    "scripts/run_alpagym.sh": _row("alpagym", ["AlpaSimInstanceRole", "ClusterExecRole"], hyperpod=True),
    # the operator's scenes and no driver weights: no Hugging Face token
    "scripts/run_alpasim_env.sh": _row("alpasim-env", ["AlpaSimInstanceRole"], hf=False),
    "scripts/run_curate.sh": _row("curate", ["GpuInstanceRole"]),
    "scripts/run_autolabel.sh": _row("autolabel", ["GpuInstanceRole"]),
    "scripts/run_annotation.sh": _row("annotation", ["AnnotationInstanceRole"]),
    "scripts/run_autolabel_train.sh": _row("autolabel-train", ["AutolabelTrainInstanceRole"]),
    "scripts/run_cosmos3.sh": _row("cosmos3", ["Cosmos3InstanceRole"]),
    "scripts/run_alpamayo_export.sh": _row("alpamayo-export", ["AlpamayoExportInstanceRole"]),
    # the rollout judge reads its model from the shared cache only
    "scripts/run_rollout_judge.sh": _row("rollout-judge", ["RolloutJudgeInstanceRole"], hf=False),
    # The Alpamayo benches (scripts/alpamayo_bench.sh picks one)
    "scripts/alpamayo1_bench.sh": _row(
        "alpamayo1", ["AlpamayoInstanceRole"], record="evidence", evidence="result.json", sft=True, log="bench.log"
    ),
    "scripts/alpamayo15_bench.sh": _row(
        "alpamayo15", ["AlpamayoInstanceRole"], record="evidence", evidence="result.json", sft=True, log="bench.log"
    ),
    "scripts/alpamayo2super_bench.sh": _row(
        "alpamayo2super", ["AlpamayoInstanceRole"], record="evidence", evidence="timing.json", log="bench.log"
    ),
    "scripts/alpamayo2super_sft.sh": _row(
        "alpamayo2super", ["AlpamayoInstanceRole"], record="evidence", evidence="result.json", sft=True, log="bench.log"
    ),
    "scripts/alpamayo2edge_bench.sh": _row("alpamayo2edge", ["AlpamayoInstanceRole"]),
    "scripts/alpamayo2edge_sft.sh": _row("alpamayo2edgesft", ["AlpamayoInstanceRole"], sft=True),
    # writes into the folder of the TRAIN_RUN training run, with no status record of its own
    "scripts/nurec_novel_views.sh": _row("nurec", ["GpuInstanceRole"], record=None, hf=False, run_id=None, log=None),
    # The jobs of PhysicalAiAutoIngest and PhysicalAiAutoSearch. The caption model is not gated, and the anonymise
    # models come from the data lake.
    "containers/curation/run_caption.sh": _row(
        "caption", ["CaptionJobRole", "ClusterExecRole"], bucket="lake", hf=False, hyperpod=True
    ),
    "containers/anonymisation/run_anonymise.sh": _row(
        "anonymise",
        ["AnonymiseJobRole"],
        bucket="restricted",
        hf=False,
        fail_closed=True,
        run_id="event",
        pins_env=False,
    ),
    "containers/recording/run_ncore.sh": _row(
        "ncore", ["NcoreJobRole"], bucket="restricted", hf=False, fail_closed=True, run_id="job", pins_env=False
    ),
    "containers/search/run_embed.sh": _row(
        "search", ["EmbedJobRole"], bucket="lake", record=None, hf=False, log="embed.log"
    ),
    "containers/search/run_query.sh": _row(
        "search-query", ["EmbedRole"], bucket="lake", record=None, hf=False, log="query.log"
    ),
}

_DESKTOP = "a script of the developer desktop: desktop_setup.sh copies scripts/desktop/ to /opt/desktop"
_SLURM = "a SLURM wrapper on HyperPod: it runs a runner with PAI_NO_SHUTDOWN=1 (tests/test_scripts.py)"

HELPERS = {
    "scripts/run_paths.sh": "sourced by the runners: a run's folder (pai_run_dir) and a drive's clip folder",
    "scripts/lineage/run_manifest.sh": "sourced by the runners: the status record's claim and run.json",
    "scripts/hf_token.sh": "sourced by the runners and the desktop: the Hugging Face token and its licence check",
    "scripts/fetch_verified.sh": "sourced by the runners and the desktop: downloads checked against a pinned sha256",
    "scripts/cache.sh": "sourced by the runners: mounts the shared model cache",
    "scripts/cosmos3/text_guard.sh": (
        "sourced by run_rollout_judge.sh, run_caption.sh and the caption image build: the text guardrail's env"
    ),
    "scripts/resume.sh": "sourced by the runners: Spot resume",
    "scripts/ncore_clip.sh": "sourced by the runners: a PhysicalAI-AV NCore clip and its Python env",
    "scripts/log_replay.sh": "sourced by run_alpasim.sh: log replay",
    "scripts/openscenario.sh": "sourced by run_alpasim.sh: OpenSCENARIO scenarios",
    "scripts/own_scene.sh": "sourced by the AlpaSim and NuRec runners: a NuRec scene of this pipeline",
    "scripts/scene_edit.sh": "sourced by run_alpasim.sh and the desktop: scene editing",
    "scripts/alpasim_patches.sh": "sourced by each user of the pinned AlpaSim commit: its patches",
    "scripts/nurec_images.sh": "sourced by the NuRec and AlpaSim runners: the NuRec images of the pinned commit in ECR",
    "scripts/driver_plugin.sh": "sourced by the runners: a custom AlpaSim driver",
    "scripts/alpasim_a2e_driver/a2e_driver.sh": "sourced by run_alpasim.sh: the Alpamayo 2 Edge driver",
    "scripts/alpasim_a2er_driver/a2er_driver.sh": "sourced by run_alpasim.sh: the Alpamayo 2 Edge for Robotics driver",
    "scripts/alpamayo2edge/sft_eval.sh": "run by alpamayo2edge_sft.sh under its time limit: the Tartan evaluation",
    "scripts/alpasim_renderer.sh": "sourced by run_alpasim.sh: the OmniDreams world-model renderer",
    "scripts/sim_auto_renderer/sim_auto.sh": "sourced by run_alpasim.sh: the Cosmos3-Nano-Sim-Auto renderer",
    "scripts/autolabel/pcdet_env.sh": "sourced by run_autolabel.sh and run_autolabel_train.sh: the OpenPCDet env",
    "scripts/alpamayo_bench.sh": "the dispatcher of the Alpamayo user data: it runs the bench of the instance's tag",
    "scripts/batch_shim.sh": "the layer that runs the EC2 runners unchanged in a GPU Batch job container",
    "scripts/cache_fill.sh": "the CodeBuild jobs of pai cache fill (SIDE=gpu|lake): no run folder",
    "scripts/colmap_to_ncore.sh": "a converter run by hand (a local COLMAP model to NCore), no run folder",
    "scripts/hyperpod/on_create.sh": "the HyperPod lifecycle script",
    "scripts/hyperpod/sfn_inbox.sh": "a timer of the HyperPod controller: it passes Step Functions requests to SLURM",
    "scripts/hyperpod/sbatch_alpagym.sh": _SLURM,
    "scripts/hyperpod/sbatch_curator.sh": _SLURM,
    "scripts/desktop_setup.sh": "the first-boot setup of the desktop",
    "scripts/desktop/cleanup.sh": _DESKTOP,
    "scripts/desktop/gl.sh": _DESKTOP,
    "scripts/desktop/guard.sh": _DESKTOP,
    "scripts/desktop/launchers.sh": _DESKTOP,
    "scripts/desktop/lib.sh": _DESKTOP,
    "scripts/desktop/lib/compose_stack.sh": _DESKTOP,
    "scripts/desktop/lib/frames.sh": _DESKTOP,
    "scripts/desktop/session-ensure.sh": _DESKTOP,
    "scripts/desktop/session-watcher.sh": _DESKTOP,
    "scripts/desktop/tools.sh": _DESKTOP,
}

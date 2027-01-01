# Design: NVIDIA Alpamayo 2 Edge

This record gives the decisions behind NVIDIA Alpamayo 2 Edge (`nvidia/Alpamayo2-Edge`) as an open-loop bench, a
single-node SFT and NVIDIA AlpaSim drivers. For the steps, see [Alpamayo versions](../components.md#alpamayo-versions)
and [Alpamayo 2 Edge in AlpaSim](../nurec-alpasim-extras.md#alpamayo-2-edge).

## Decisions

### D1. Upstream facts

At `A2E_REF`, the 2B model on `nvidia/Cosmos3-Edge` reads a navigation text, 20 ego poses and 22 frames of six
cameras. Its pinned `config.json` has no `auto_map`, so no remote code runs.

### D2. Closed loop: its own venv

The driver runs the model in its own venv, because AlpaSim's driver venv pins Transformers 4 and the model needs 5. It
runs on L40S or RTX PRO 6000 GPUs, because AlpaSim's renderer needs RT cores, which H100 and A100 lack.

### D3. Open loop: the bench

The bench runs on one GPU, on Spot only, under a 6 h billing guard. It has no Spot resume, because a restart repeats
the measurement. A bench on NVIDIA events needs the gated `nvidia/PhysicalAI-Autonomous-Vehicles` accepted.

### D4. Events: the navigation demo

The bench reads the `NVlabs/alpamayo1.5` demo events at `A15_NOTEBOOK_REF`, because the model takes a navigation text.
It keeps the events within 250 m and after 2 s of history, as the Edge recipe does.

### D5. Pins and environment

The environment is upstream's `uv.lock` at `A2E_REF`. Its one sdist builds after the hash-pinned build tools of
`ALPAMAYO2EDGE_BUILD_LOCK`, so no unpinned build backend runs. Every install is hash-pinned, with no HF token.

### D6. Licences and gating

Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep them in
the artifacts bucket and on the desktop ([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).
The weights and `nvidia/Cosmos3-Edge` are under OpenMDW-1.1, not gated. A kept model gets `LICENSE.OpenMDW-1.1` and a
`NOTICE` in `model/checkpoint-<N>/`. Copy both with the model.

### D7. Writes

The runs write only their own folders under `runs/stage=alpamayo2edge/` and `runs/stage=alpamayo2edgesft/`, so a
sample set's outputs never share a folder with the events' confidential outputs.

### D8. PyTorch inference

The bench and the driver run upstream's PyTorch inference in BF16, not its NVIDIA TensorRT Edge-LLM recipe, which is for
NVIDIA Thor.

### D9. A video per event

The bench draws one video per event, because the numbers do not show the plan. No log holds the reasoning text, and a
failed video keeps only its error type, because an error message can carry the text.

### D10. Operator sample sets

The bench also runs on a set from your own data (`--samples`), in the format of `scripts/alpamayo2edge/samples.py`.
Each object has the tag `pai-pii=unredacted`, because frames can show people or plates. `pai data samples` makes a set
from your drive in a billed Fargate job, and `pai data sync-samples` copies it to `datasets/` for `--samples`.
`pai data erase` of a drive deletes the sets made from it. You erase an uploaded set yourself.

### D11. Single-node SFT: `alpamayo2edge_sft.sh`

> `--full-recipe`, or `--recipe` without a step count, can bill an 8-GPU host for up to 13 hours, hundreds of
> dollars.

The runner runs NVIDIA's `recipes/alpamayo2edge_sft` at `A2E_SFT_RECIPES_REF`, by default 20 steps of
`sft_joint_single_node_debug`. No metric leaves the account, because the results are confidential. A resume needs the
same GPU count, because DeepSpeed keeps one state per GPU. A restore of more than 30 minutes starts from step 0.

### D12. AlpaJudge, the reasoning judge

`judge` scores the bench's reasoning texts with AlpaJudge, in its own venv, because the judge pins Transformers 4. A
score shows agreement with a rubric, not correct driving. The judge tier is `advisory`, so a score changes no verdict.
Each score carries its contract, because a judge upgrade can move it. The RB scores are for evaluation only.

### D13. Closed loop: the AlpaSim driver `alpamayo2_edge`

A plugin wheel in AlpaSim's driver venv talks to a worker in the bench's environment. The wheel builds from the
deployed `scripts/`, so it has no sha256 pin, and it gets every check of a custom driver. NVIDIA validates the model on
H100 only, so the run log warns on other GPUs.

### D14. SFT data from NVIDIA NCore

The recipe does not read NCore, so `pai data samples --format recipe` writes its layout from an NCore sequence. The
files are unredacted frames of your drive, so they stay in `ncore/` and need `--allow-unredacted`. The launch plan
refuses a train and a val recording less than 24 h apart, so a refused split bills nothing.

### D15. The bench on a fine-tuned checkpoint

`--checkpoint-run <run-id>` runs the same bench on the last checkpoint in `model/` of a `--full-recipe` or `--recipe`
run of `2edgesft`, so only the weights change.

### D16. Closed loop: `a2e_robotics_1cam`, research or evaluation only

`nvidia/Alpamayo2-Edge-Robotics` is under the NVIDIA OneWay Noncommercial License, so the driver runs only when you name
it, and the run records `licence_use` `research-only`. It takes only the `nurec` renderer, and
`pai launch alpasim-batch` refuses it.

## Interfaces

`EDGE_TYPES` of `bin/launch-alpamayo.sh` holds the bench's tested one-GPU types.

## Limits

minADE and minFDE check frames and units. They are not the card's minADE_6.

## Checks after deployment

Keep the values and frames private.

1. The log shows the locked `torch`, CUDA and BF16, and `load_model` reports no missing keys.
2. The events of D4 load, and a straight event's candidates follow the logged path.
3. Peak GPU memory fits 16 GB, and the run ends inside its 6 h guard.
4. An uploaded set and a drive's set run.
5. SFT runs on 8 GPUs, and a resume continues (`resumed_from_step`).
6. `judge.log` shows `status=scored`.
7. `alpamayo2_edge` drives one NVIDIA Omniverse NuRec scene.

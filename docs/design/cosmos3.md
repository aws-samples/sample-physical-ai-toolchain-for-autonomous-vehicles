# Design: NVIDIA Cosmos 3 stages

This record gives the decisions behind the five NVIDIA Cosmos 3 stages. For the steps, see
[components.md](../components.md#cosmos-3).

Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep them in
the artifacts bucket and on the desktop ([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

## Design

### D1. The `cosmos-framework` batch CLI

The generation and caption stages run the framework's batch CLI from the pinned checkout, because NVIDIA documents it
for every part used here.

### D2. Licence, guardrails and data

The runner refuses `DISABLE_GUARDRAIL(S)`, and fails a run without `guardrails: true` in
`meta/setup_args-<step>.json`, because the NVIDIA Open Model License of Cosmos Guardrail asks that the guardrails stay
on. At the pin, `run.json` `guardrail_coverage` is `text+face_blur` (`text` for captions). Accept the gated
`nvidia/Cosmos-Guardrail1` before a run ([accept the gated models](../components.md#accept-the-gated-models)). Your
legal team decides where the `inputs/` context clips stay
([licences and legal](../organisation-rollout.md#licences-and-legal)).

### D3. GPU sizing

The types follow NVIDIA's Cosmos 3 support matrix. `cosmos3-wsm` takes g7e only, because its renderer needs EGL, and
`cosmos3-auto` takes 8 H200 or B200 GPUs ([limits.md](../limits.md)). `p6-b200.48xlarge` is not tested with the locked
torch, NCCL and DLAMI.

### D4. One runner for five stages

`scripts/run_cosmos3.sh` runs the five stages, one `MODE` each, so they share one checkout and one `run.json` shape.
`cosmos3-auto` reads a finished `cosmos3-wsm` run, so you check the controls before 8 GPUs bill.

### D4a. The `cosmos3-transfer` stage

`transfer_map.py` maps each `transfer` preset to a Cosmos 3 request. It refuses a key with no mapping, and `seg`,
because the stage makes no segmentation video. The quality gate checks view integrity only, because the runner
fetches no Git LFS file of Cosmos Evaluator.

### D5. Future prediction (`cosmos3`)

`cosmos3` continues the second before `--context-end-s` (default 2 s). No prompt upsampler runs, because confidential
frames and prompts must not leave the instance.

### D6. WSM controls: NVIDIA's renderer, unmodified

`cosmos3-wsm` runs NVIDIA's renderer unchanged, because its guide says that other control colours need a retrained
model. A map more than `MAP_ALIGN_MAX_M` (0.5 m) off the clip's ego path stops the run, because it is then of another
drive, time base or scale. Each view's caption, `<camera>.json`, is
`{"caption_structured": {"chunk_0_297": {"start_frame": 0, "end_frame": 297, "caption": "…"}}}` (1-2000 characters):
`cosmos3-auto` refuses another shape on the 8-GPU host.

### D7. Camera views (`cosmos3-auto`)

The captions come from the operator (`--captions-s3`) or a scenario's saved text. A preset's `negative_prompt_drop`
removes NVIDIA's negative-prompt sentences that conflict with its scene. The step count stays at 35, because the
billing guard depends on it.

### D8. Quality gate

The runner calls `scripts/quality_gate.py` ([video-quality-gate.md](video-quality-gate.md) D1). Hallucination is
`n/a` on `cosmos3`, because the event changes the motion on purpose. `cosmos3-auto` has no gate.

### D9. Stack and role

`Cosmos3InstanceRole` writes only `runs/stage=cosmos3/`, because the stages run third-party code on PhysicalAI-AV
data.

### D10. Pins and supply chain

The runner pins the framework, each model and the renderer venv (a hash lock). `HF_TOKEN` serves only the downloads,
and the framework and the renderer run offline. When `COSMOS_FRAMEWORK_REF` moves, the pin step:

1. Updates `wsm-requirements.in` from the renderer's `pyproject.toml`, with a Ray that has token authentication, then
   runs the `command` of `COSMOS3_WSM_LOCK` with `-o wsm-requirements.txt`.
2. Updates `scripts/cosmos3/framework-interface.json`.
3. Checks the [upstream interface](#upstream-interface-at-cosmos_framework_ref).
4. Records the licences in `THIRD_PARTY_LICENSES.md` §3.

Never edit the lock by hand.

## Limits

`cosmos3-wsm` needs NVIDIA's map for a PhysicalAI-AV drive. For your drive, give its NVIDIA NCore sequence and OpenDRIVE
map (`--ncore-s3`, `--scene-map`).

Generated LiDAR is not measured LiDAR, and uses the Pandar128 rays whatever the rig: evaluate it before you train on it.

## Checks after deployment

1. DLAMI driver 580 or later.
2. `cosmos3`: peak VRAM (58 GiB) and guard minutes.
3. Every `meta/setup_args-<step>.json` has `guardrails: true`, and `infer.log` has the framework's coverage line. If
   the line is absent after a pin change, update D2.
4. Generation downloads nothing.
5. No third-party network access.
6. The renderer lock installs.
7. NVIDIA's sample data runs.
8. `cosmos3-wsm`: the anchor residuals stay inside `MAP_ALIGN_MAX_M`, the clip window lies inside the map's trajectory
   (50 ms tolerance), and `object_is_moving` matches the clip (0.5 m).
9. `cosmos3-auto` with LiDAR: guard minutes.
10. With `--lidar-out`, `meta/blur-pass.json` covers every view.
11. `cosmos3-auto --types g7e.48xlarge` ends `SUCCEEDED` inside its guard.
12. `pai launch transfer-mv --mv-control s3 --mv-control-s3 s3://…/run_id=<wsm-run>/controls/wsm3/`, with the clip ID,
    start and views of that `--wsm-v3` run, against Cosmos' own world-scenario controls.
13. `autolabel --points-s3` on `--lidar-out` points against the source cuboids.
14. Your captions against NVIDIA's sample captions.
15. `cosmos3-auto` starts on Spot or a Capacity Block of `p5en.48xlarge`.
16. `meta/requests.jsonl` of `night_rain` has no fog and rain sentence. With `--negative-prompt-s3`, every request
    holds that text.
17. `cosmos3-caption`: peak VRAM (34 GB) and guard minutes.
18. `cosmos3-transfer`: peak VRAM (64 GiB) and guard minutes.

## Upstream interface at `COSMOS_FRAMEWORK_REF`

The pin step checks `scripts/cosmos3/framework-interface.json` and these parts of the checkout:

- The renderer at `WSM_REL` of `scripts/run_cosmos3.sh`, with its Ray.
- `ludus_renderer/clipgt.py`.
- In `cosmos_framework/`: `scripts/inference.py`, `inference/`, `auxiliary/guardrail/`,
  `model/generator/tokenizers/lidar/` and `utils/hf_cli/`.
- In `.agents/skills/cookbooks/cosmos3/`: `reasoner/` and `generator/transfer/specs/`.

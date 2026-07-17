# Autolabelling Model Weights

> **⚠️ Weights are NOT distributed with this sample.**
> The `.pth` inference checkpoint is fine-tuned from **NuScenes-pretrained**
> CenterPoint weights, whose lineage is **CC-BY-NC-SA-4.0 (non-commercial)** —
> `prohibited_bll` for distribution under Amazon's OSPR ruleset. It is therefore
> excluded from this MIT-0 repository (`*.pth` is git-ignored).
>
> **What this means for you:** the autolabelling **inference server will not
> deploy** without a checkpoint — the CDK serving stack detects the missing file
> at synth time and gracefully skips the GPU instance (the models bucket is still
> created). FiftyOne `av-search` inference stays unavailable until a checkpoint
> is present.
>
> **To enable inference**, supply a checkpoint at
> `v3-best-model/centerpoint_v3_epoch20_inference.pth` (same filename, or update
> the paths in `serving_stack.py` / `serving_bootstrap.sh`) by either:
> 1. **Training your own** via the autolabelling training stack — but note a
>    NuScenes-pretrained base inherits the **non-commercial** license; or
> 2. **Bringing a permissively-licensed checkpoint** (e.g. trained from a base
>    you have rights to) compatible with the CenterPoint config below.

This directory is the source for the CDK `BucketDeployment` that populates the
models bucket (`s3://idp-autolabelling-models-{account}-{region}/`, published to
SSM as `/idp/autolabelling/models-bucket`) at deploy time. The serving stack
reads from the same bucket at boot via the `MODELS_BUCKET` env var.

## Layout

```
models/
└── v3-best-model/
    ├── centerpoint_v3_epoch20_inference.pth   # trained weights — NOT shipped (operator-supplied; git-ignored)
    ├── centerpoint_pai_finetune_v3.yaml       # OpenPCDet model + fine-tune config
    └── torch_scatter_compat.py                # runtime shim for torch_scatter (net-new, MIT-0)
```

The `dynamic_pillar_vfe.py` module is **not vendored here** — it is a modified
OpenPCDet (Apache-2.0) file applied to a pinned upstream clone at deploy time via
`patches/openpcdet-dynamic-pillar-vfe.patch`. See `../patches/README.md`.

## Model card

| Field | Value |
|-------|-------|
| Architecture | CenterPoint (OpenPCDet), NuScenes 10-class backbone |
| Variant | V3 PAI fine-tune — 7 active classes, balanced GT oversampling |
| Base weights | NuScenes-pretrained CenterPoint |
| Training | 20 epochs, 1 warmup epoch, fine-tuned on the PAI NCore V3 dataset |
| Classes | car, truck, construction_vehicle, bus, trailer, barrier, motorcycle, bicycle, pedestrian, traffic_cone |
| Format | `.pth` TorchScript checkpoint for inference (~24 MB) |

See `centerpoint_pai_finetune_v3.yaml` for the full training configuration.

> **License note:** the CenterPoint architecture and OpenPCDet are Apache 2.0.
> The checkpoint is fine-tuned from NuScenes-pretrained weights; the NuScenes
> dataset and derived pretrained weights carry a **CC BY-NC-SA 4.0
> (non-commercial)** license. Confirm your intended use complies with the
> upstream NuScenes terms before redistributing or deploying commercially.

## Updating weights

1. Place your checkpoint under `v3-best-model/` (keep the same filename, or
   update the paths in `training_stack.py` / `serving_stack.py`).
2. `.pth` files are **git-ignored** in this repo (see root `.gitignore`) — they
   are intentionally not committed. Keep your operator-supplied checkpoint local
   to your deployment tree; do not commit non-commercially-licensed weights.
3. Redeploy the autolabelling stacks — `BucketDeployment` syncs the files to the
   models bucket and the serving stack loads them on next boot. With no
   checkpoint present, the serving stack skips the GPU instance (see the gate
   note at the top of this file).

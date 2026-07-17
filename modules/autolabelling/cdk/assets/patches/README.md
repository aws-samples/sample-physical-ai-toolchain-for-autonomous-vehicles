# OpenPCDet patches

This directory holds **diffs** applied to a pinned [OpenPCDet](https://github.com/open-mmlab/OpenPCDet)
clone at deploy time. We patch rather than vendor so this MIT-0 repository does
not redistribute OpenPCDet's Apache-2.0 source files.

## Upstream pin

| | |
|---|---|
| Repo | `https://github.com/open-mmlab/OpenPCDet` |
| Commit | `233f849829b6ac19afb8af8837a0246890908755` |
| License | Apache-2.0 (`ok_distribution` / pre-approved in OSPR) |

Both `serving_bootstrap.sh` and `bootstrap.sh` clone OpenPCDet and
`git checkout` this exact commit before applying patches, so the diffs apply
reproducibly. If you bump the pin, regenerate every patch below against the new
commit (see "Regenerating").

## Patches

| Patch | Applied by | Purpose |
|---|---|---|
| `openpcdet-dynamic-pillar-vfe.patch` | `serving_bootstrap.sh` (inference) | Adds a `torch_scatter` → native-PyTorch fallback to `pcdet/models/backbones_3d/vfe/dynamic_pillar_vfe.py` so inference runs without the `torch_scatter` C++ extension. Pairs with the net-new `torch_scatter_compat.py` shim. |
| `openpcdet-v2.patch` | `bootstrap.sh` (training) | Custom-dataset + augmentor fixes for the NCore training pipeline (argo2 import guard, `np.int`→`int` for modern NumPy, empty-GT retry, etc.). |
| `openpcdet-finetune.patch` | training scripts | Fine-tuning configuration changes. |

> `torch_scatter_compat.py` (in `../models/v3-best-model/`) is **net-new
> IDP-authored** code (MIT-0), not derived from OpenPCDet, so it ships as a
> normal asset rather than a patch.

## Verifying

All three patches `git apply --check` cleanly against the pinned commit:

```bash
git clone --depth 1 https://github.com/open-mmlab/OpenPCDet.git /tmp/opcd
git -C /tmp/opcd checkout 233f849829b6ac19afb8af8837a0246890908755
git -C /tmp/opcd apply --check /path/to/openpcdet-dynamic-pillar-vfe.patch
git -C /tmp/opcd apply --check /path/to/openpcdet-v2.patch
git -C /tmp/opcd apply --check /path/to/openpcdet-finetune.patch
```

## Regenerating (after a pin bump)

```bash
git -C /tmp/opcd checkout <NEW_COMMIT>
# edit the upstream file(s) as needed, then:
git -C /tmp/opcd diff -- pcdet/models/backbones_3d/vfe/dynamic_pillar_vfe.py \
    > openpcdet-dynamic-pillar-vfe.patch
```

Then update the pin in this README, `serving_bootstrap.sh`, and `bootstrap.sh`.

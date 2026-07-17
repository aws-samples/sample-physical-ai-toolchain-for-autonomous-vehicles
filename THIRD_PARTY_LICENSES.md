# Third-Party Licenses & Attributions

This project (the "IDP" sample) is licensed under **MIT-0** (see [LICENSE](LICENSE)).

It does **not vendor** third-party source code. Every external component is
**cloned, pulled, or pip-installed at build/deploy time** from its authoritative
source, pinned to a specific commit/tag where possible. The only in-repo
references to upstream code are the `.patch` files under
`modules/*/cdk/assets/patches/`, which contain small diffs applied to the
projects they patch.

This document provides attribution for those third-party components.

- **Dependency manifests are not redistribution.** `requirements.txt`,
  Dockerfile `git clone`/`pip install` lines, and model/dataset download scripts
  instruct *your* infrastructure to fetch components at deploy time; this
  repository does not ship those components.
- **Models, datasets, and container images** are downloaded at deploy time and
  remain governed by their own licenses/EULAs. None are redistributed by this
  repository. Review and accept each artifact's license before use, and confirm
  your intended use (including any commercial use) complies with its terms.

## 1. Upstream code repositories (cloned/pulled at build or deploy time)

Confirm each license against the project's `LICENSE` file at the pinned commit.

| Component | Source | Pin | How obtained | Modified? | License |
|---|---|---|---|---|---|
| AlpaSim | github.com/NVlabs/alpasim | `a5767fd` | clone + `git apply` patch | Yes — `patches/alpasim-a5767fd.patch` | Apache-2.0 |
| OpenPCDet | github.com/open-mmlab/OpenPCDet | `233f849` | clone + `git apply` patches | Yes — `patches/openpcdet-dynamic-pillar-vfe.patch`, `openpcdet-v2.patch`, `openpcdet-finetune.patch` | Apache-2.0 |
| Cosmos-Transfer1 | github.com/nvidia-cosmos/cosmos-transfer1 | `5005e82` | clone in Docker build | Yes — in-place via `patch_guardrail_bypass.py` | Apache-2.0 (code); model weights separate |
| Cosmos-Transfer2.5 | github.com/nvidia-cosmos/cosmos-transfer2.5 | `2ff49d0` | clone in Docker build | Yes — `sed` checkpoint rev | Apache-2.0 (code); model weights separate |
| cosmos-curate | github.com/nvidia-cosmos/cosmos-curate | `v1.4.0` | clone in Image Builder | No | Apache-2.0 |
| NVIDIA/ncore | github.com/NVIDIA/ncore | `6ea118e` | clone in Docker / on instance | Yes — `sed` parquet rename | see project LICENSE |
| asset-harvester | github.com/NVIDIA/asset-harvester | `e08b1b2` | clone + submodules in Docker build | No | see project LICENSE |
| Cosmos-Drive-Dreams | github.com/nv-tlabs/Cosmos-Drive-Dreams | `915f79f` | clone on instance; one file copied into plugin dir | Copies one file | see project LICENSE |
| Fixer | github.com/nv-tlabs/Fixer | `46b1011` | clone in `build-fixer.sh` | No | see project LICENSE |
| CVAT | github.com/cvat-ai/cvat | `v2.61.0` | docker compose images | No (config patched) | MIT (CVAT has mixed components — verify) |
| gsplat | github.com/nerfstudio-project/gsplat | `b60e917c` | `pip install git+…` in Docker build | No | Apache-2.0 |

The `.patch` files are diffs against the projects above. Where a component is
marked "modified", a brief "modified by Amazon" note applies to the patched
portions; the upstream copyright and license are retained.

## 2. Models, datasets & container images (downloaded at deploy — not redistributed)

Each artifact is governed by its own license/EULA. None are redistributed in
this repository. Most are gated downloads requiring you to accept terms with the
provider.

| Artifact | Source | Where used | License / terms |
|---|---|---|---|
| CenterPoint checkpoint (`.pth`) | **not distributed** (operator-supplied; `*.pth` git-ignored) | autolabelling serving | Fine-tuned from NuScenes-pretrained weights → **CC-BY-NC-SA-4.0 (non-commercial)**. Not included; supply your own. The serving stack gracefully skips the GPU instance when absent. |
| Qwen3-VL-8B-Instruct | HF `Qwen/Qwen3-VL-8B-Instruct` | alpasim (Alpamayo processor) | Apache-2.0 |
| Alpamayo-R1-10B | HF `nvidia/Alpamayo-R1-10B` | alpasim driver | NVIDIA model license (`license:other`); trained on NVIDIA PhysicalAI datasets |
| Cosmos-Transfer2.5-2B | HF `nvidia/Cosmos-Transfer2.5-2B` | transfer | NVIDIA Open Model License (gated). Redistribution requires shipping the license + a `"Built on NVIDIA Cosmos"` notice; rights terminate if guardrails are disabled |
| asset-harvester checkpoints | HF `nvidia/asset-harvester` | nurec | NVIDIA Open Model License — redistribution requires a `"Licensed by NVIDIA Corporation under the NVIDIA Open Model License"` notice |
| VaVAM-B | HF (download script) | alpasim driver | verify with the model card before use |
| NuRec / NRE container | `nvcr.io/nvidia/nre/nre-ga:26.02.00` | alpasim sensorsim | NGC EULA — requires NGC authentication |
| PhysicalAI-AV NuRec dataset | HF `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec` | alpasim fallback | NVIDIA AV Dataset License (gated): AV-development use only, no redistribution or derivative works. Download-only; do not re-host |
| Llama-Guard | (referenced by Cosmos-Transfer1) | transfer — bypassed by `patch_guardrail_bypass.py` | Llama Community License (use-restricted) |
| Base images | `pytorch/pytorch`, `nvidia/cuda`, `nvcr.io/nvidia/tritonserver` | Docker builds | respective EULAs |
| NVIDIA prebuilt wheels | `cosmos-dependencies` releases `v1.1.0` (apex, flash_attn, natten, transformer_engine, torch, torchvision) | transfer | per-package |

> **Content note:** `patch_guardrail_bypass.py` disables the Cosmos-Transfer
> Llama-Guard safety guardrail. Review the implications for your use case before
> deploying; note that the NVIDIA Open Model License rights terminate if
> guardrails are disabled without a substitute.

## 3. Python / pip dependencies

Each module's runtime dependencies are declared in `requirements.txt` and
Dockerfile/bootstrap `pip install` lines (e.g. boto3, fastapi, uvicorn,
pydantic, numpy, opencv-python-headless, omegaconf, hydra-core, diffusers,
transformers, xformers). These are dependency manifests — fetched at deploy
time — not redistributed source. Refer to each package's own license on PyPI.

## 4. Frontend JavaScript (fetched + integrity-verified at deploy time)

The AlpaSim UI is vanilla JS with no build step. Its one third-party library is
fetched at deploy time from an authoritative source, pinned to an exact version,
and verified against a Subresource-Integrity (SRI) hash before being served
**same-origin** — the browser never loads it from a public CDN at runtime. The
file is git-ignored (not redistributed in-tree); see
`modules/alpasim/cdk/assets/ui/frontend/README.md` and the fetch script
`modules/alpasim/cdk/assets/scripts/vendor-frontend.sh`.

| Component | Version | Source | How obtained | License |
|---|---|---|---|---|
| Chart.js | `4.5.0` | chartjs.org / npm `chart.js` | fetched at deploy time by `vendor-frontend.sh`, pinned + SRI-verified (`sha512-Y51n9mtKTVBh3Jbx5pZSJNDDMyY+yGe77DGtBPzRlgsf/YLCh13kSZ3JmfHGzYFCmOndraf0sQgfM654b7dJ3w==`) | MIT |

# Transfer Module — Deployment & Operations

## Deployment Lifecycle

```bash
# From modules/transfer/cdk/:
CDK_DEFAULT_REGION=us-east-2 CDK_DEFAULT_ACCOUNT=<your-account-id> \
  npx cdk deploy idp-transfer \
    --context region=us-east-2 --context account=<your-account-id> \
    --require-approval never
```

### What happens on `cdk deploy`:

1. **Docker images** — CDK builds 6 images locally, pushes to ECR:
   - `preprocess` (Fargate, NCore → 720p MP4)
   - `inference` (EC2 g7e, Cosmos Transfer 2.5)
   - `trim` / `split_trim` / `concat` (Fargate, multiview post-processing)
   - `transfer1` (EC2 g6e, Transfer 1 multiview — built via CodeBuild)

2. **CloudFormation** — Creates/updates all infrastructure (~115 resources)

3. **CodeBuild auto-trigger** — CDK Custom Resource starts `transfer-model-bootstrap`:
   - Downloads all HF models in **standard HF hub cache format**
   - Syncs to `s3://idp-transfer-models-*/hub/models--<org>--<model>/...`
   - ~45 min on first run (downloads ~52GB from HuggingFace)
   - Fire-and-forget: deploy completes while CodeBuild runs in background

4. **Weather configs** — CDK BucketDeployment pushes `configs/*.json` to configs bucket

### Runtime flow (when pipeline runs):

```
FiftyOne trigger → Stage NCore clips to transfer-input bucket
                 → Start SFN execution

SFN: ValidateInput → Map(clips) →
       Preprocess (Fargate, ~3 min)
         → Map(weathers) →
             SV Inference (EC2 g7e spot, ~8 min/weather at 35 steps)
               → IsMultiview? → No → Done (output to S3)
```

## Model Cache Architecture

```
CodeBuild (on deploy):
  huggingface-cli download nvidia/Cosmos-Transfer2.5-2B
    → $HF_HOME/hub/models--nvidia--Cosmos-Transfer2.5-2B/snapshots/<rev>/<files>
  aws s3 sync $HF_HOME/hub/ s3://models-bucket/hub/

Inference container (at runtime):
  aws s3 sync s3://models-bucket/hub/ /tmp/hf-cache/hub/ (same-region, ~3 min for 27GB)
  export HF_HOME=/tmp/hf-cache
  → cosmos code calls `hf download` → finds models in cache → no re-download
```

**Cold start budget:**
| Phase | First run | Warm instance |
|-------|-----------|---------------|
| ECS task placement | 0s | 0s |
| ASG spot scale-up | ~5 min (if cold) | 0s (instance exists) |
| S3 model sync | ~3 min (27GB) | ~10s (already synced) |
| Inference (35 steps) | ~8 min | ~8 min |
| **Total** | **~16 min** | **~8 min** |

## Instance Types

| Cluster | Instance | Use | Pricing |
|---------|----------|-----|---------|
| SingleView | g7e.2xlarge/4xlarge/8xlarge | Transfer 2.5 (1× B200, ~65GB VRAM) | **100% spot** — on-demand unavailable in us-east-2 |
| MultiviewT1 | g6e.4xlarge/8xlarge/16xlarge | Transfer 1 (1× L40S) | Mixed on-demand |

## Rebuilding the Inference Docker Image

The inference image is ~12GB and requires a machine with >16GB RAM to build.
**Do not build on a small instance** (e.g. 4GB RAM → OOM).

Options:
1. Build on the FiftyOne g6e instance (64GB RAM): `docker build`, tag, push to ECR
2. Add a CodeBuild project for it (like Transfer 1 already has)
3. Build locally on a beefy machine

The Dockerfile requires `--python 3.10` in the `uv sync` step (flash-attn only has cp310 wheels).

## Weather Configs

Located in `configs/` directory, deployed to `s3://idp-transfer-configs-*/`:

| File | Weather |
|------|---------|
| `rain.json` | Heavy rain, wet pavement |
| `snow.json` | Heavy snowfall |
| `night.json` | Night driving |
| `fog.json` | Dense fog |
| `golden_hour.json` | Sunset/golden light |
| `overcast.json` | Cloudy/overcast |

Each config contains: `prompt`, `negative_prompt`, `guidance`, `num_steps`, `edge.control_weight`, `seed`.

## Data Flow

```
NCore output bucket          Transfer input bucket         Transfer output bucket
ncore-v4/pai_<id>/     →     ncore-v4/<id>/          →     <id>/<weather>/<weather>.mp4
  pai_<id>.ncore4-*.itar       <id>.ncore4-*.itar
  (staging strips pai_)
```

Staging is done by the FiftyOne `transfer_trigger` plugin before SFN start.
For manual testing: `aws s3 cp` with filename transform (strip `pai_` prefix).

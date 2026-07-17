# transfer — Weather Augmentation Pipeline

## Purpose

Generates photorealistic weather variants (rain, snow, night, fog, golden hour, overcast) from
NCore V4 clips using Cosmos Transfer 2.5. Single-view, 10-second clips, g7e spot instances.

## Pipeline Flow

```
FiftyOne (select clips → Trigger Transfer)
    ↓ stages NCore clips to transfer-input bucket (strips pai_ prefix)
    ↓ starts Step Functions

SFN: ValidateInput → Map(clips, parallel) →
       Preprocess (Fargate, ~3 min — extract 720p MP4 from NCore zarr)
         → Map(weathers, parallel) →
             SV Inference (EC2 g7e spot, ~8 min/weather at 35 steps)
               → Output MP4 to S3
```

## Deploy

```bash
cd modules/transfer/cdk
CDK_DEFAULT_REGION=us-east-2 CDK_DEFAULT_ACCOUNT=<account> \
  npx cdk deploy idp-transfer \
    --context region=us-east-2 --context account=<account>
```

On first deploy, CodeBuild auto-triggers to download HF models (~45 min, background).
See `DEPLOYMENT.md` for full lifecycle details.

## Standalone Deployment

Transfer deploys and runs **fully independently** of the rest of the IDP pipeline — no `curate`,
`ncore`, or `fiftyone` required first, and no `/idp/ncore/*` parameter needed. The pipeline reads
clips only from its own `/idp/transfer/input-bucket`.

### Step 1 — Populate credentials

```bash
R=us-east-2
aws ssm put-parameter --region "$R" --overwrite \
  --name /idp/credentials/hf-token --type SecureString --value "hf_xxxxxxxx"
```

### Step 2 — Deploy (raw CDK, not `deploy.sh`)

```bash
cd modules/transfer/cdk
pip install -r requirements.txt
CDK_DEFAULT_REGION=$R CDK_DEFAULT_ACCOUNT=<account> \
  npx cdk deploy idp-transfer --context region=$R --context account=<account>
```

On first deploy, CodeBuild auto-triggers to download HF models (~45 min, background). The GPU
ASG is min=0, so the stack is **$0 at rest**.

### Step 3 — Stage clips into the input bucket

The pipeline expects each clip under `ncore-v4/<clip_id>/` in the input bucket, with `pai_`
stripped from **both** the folder and filenames (mirroring FiftyOne's `_stage_clips_for_transfer`):

```bash
INPUT_BUCKET=$(aws ssm get-parameter --region "$R" \
  --name /idp/transfer/input-bucket --query 'Parameter.Value' --output text)

CLIP_ID=<clip_id>
# NCore layout: ncore-v4/pai_<id>/pai_<id>.*  →  transfer layout: ncore-v4/<id>/<id>.*
aws s3 cp "s3://<your-ncore-output-bucket>/ncore-v4/pai_${CLIP_ID}/" \
         "s3://${INPUT_BUCKET}/ncore-v4/${CLIP_ID}/" --recursive
# (rename files to strip the pai_<id> prefix as FiftyOne does, if present)
```

### Step 4 — Trigger the pipeline

```bash
SFN_ARN=$(aws ssm get-parameter --region "$R" \
  --name /idp/transfer/state-machine-arn --query 'Parameter.Value' --output text)
aws stepfunctions start-execution --region "$R" --state-machine-arn "$SFN_ARN" \
  --input "{\"clip_ids\": [\"${CLIP_ID}\"], \"weather\": \"rain\"}"
```

### Teardown

```bash
CDK_DEFAULT_REGION=$R CDK_DEFAULT_ACCOUNT=<account> \
  npx cdk destroy idp-transfer --context region=$R --context account=<account>
```

## Infrastructure

| Component | Spec |
|-----------|------|
| State Machine | `idp-transfer-pipeline` |
| SingleView cluster | g7e.2xl/4xl/8xl, **100% spot**, min=0, max=20 |
| Multiview cluster | g6e.4xl/8xl/16xl (not used in SV-only mode) |
| Model cache | S3 bucket, pre-warmed by CodeBuild in HF hub cache format |
| Weather configs | 6 JSON files in configs bucket (prompt + guidance + edge weights) |

## Data Flow

```
idp-ncore-output-*                  idp-transfer-input-*              idp-transfer-output-*
ncore-v4/pai_<id>/pai_<id>.*   →    ncore-v4/<id>/<id>.*        →    <id>/<weather>/<weather>.mp4
        (FiftyOne staging strips pai_ — out-of-band, not a Transfer deploy dependency)
```

## SSM Contract

**Published:** `/idp/transfer/{state-machine-arn, input-bucket, output-bucket, work-bucket, model-bucket, configs-bucket, cluster-name}`

**Consumed (deploy time):** `/idp/credentials/hf-token` only.

> **No deploy-time dependency on ncore.** The ECS tasks read exclusively from transfer's own
> `/idp/transfer/input-bucket`. In a full-pipeline deployment, FiftyOne's `TransferTrigger`
> operator (`_stage_clips_for_transfer`) reads `/idp/ncore/output-bucket` and
> `/idp/transfer/input-bucket` itself, copies NCore V4 clips between them, then starts the
> pipeline. That coupling lives entirely in the **FiftyOne** module — Transfer neither reads
> nor requires the ncore bucket parameter. See [Standalone Deployment](#standalone-deployment).

## Weather Configs

| Config | Description |
|--------|-------------|
| `rain.json` | Heavy rain, wet pavement, reduced visibility |
| `snow.json` | Heavy snowfall, snow-covered roads |
| `night.json` | Night driving, dark sky |
| `fog.json` | Dense fog, reduced visibility |
| `golden_hour.json` | Sunset/golden light |
| `overcast.json` | Cloudy/overcast sky |

## Cost

- **Idle:** $0/day (ASG min=0)
- **Per weather variant:** ~$0.30 (g7e spot ~$2.50/hr × 8 min)
- **Cold start (first run):** +3 min (S3 model sync) or +15 min (if models not in S3 yet)

## Destroy

```bash
CDK_DEFAULT_REGION=us-east-2 CDK_DEFAULT_ACCOUNT=<account> \
  npx cdk destroy idp-transfer --context region=us-east-2 --context account=<account>
```

Destroy order is independent of ncore — Transfer no longer references `/idp/ncore/output-bucket`
at synth time, so the two modules can be created or destroyed in any order.

## Approved External GPU Dependencies

The following container images are sourced from NVIDIA NGC or Docker Hub (GPU-specific) because
no equivalent exists on ECR Public. Each is **digest-pinned** for supply-chain integrity and the
exact pinned tag is retained in a comment for human readability:

| Image | Source | Used by |
|---|---|---|
| `nvcr.io/nvidia/tritonserver:25.04-vllm-python-py3` | NGC | `cdk/assets/transfer1/Dockerfile` |
| `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04` | Docker Hub (NVIDIA) | `cdk/assets/inference/Dockerfile` |

**Maintenance:** when upgrading an image version, update both the digest (`@sha256:…`) and the
human-readable tag comment. Obtain the new digest via `docker pull <image>:<tag>` then
`docker inspect --format='{{index .RepoDigests 0}}' <image>:<tag>`.

## Container Base Images: ECR Public

The CPU-only pipeline Dockerfiles (preprocess, concat, split_trim, trim) use **ECR Public** for
their base images (migrated from Docker Hub for supply-chain integrity per ARCC BSC14/BSC7):

| Image | Source | Used by |
|---|---|---|
| `public.ecr.aws/docker/library/python:3.10-slim` | ECR Public (Docker Official mirror) | `cdk/assets/{concat,preprocess,split_trim,trim}/Dockerfile` |

This is a mirror of the Docker Hub `python:3.10-slim` image hosted on ECR Public — identical
content, but sourced from AWS infrastructure.

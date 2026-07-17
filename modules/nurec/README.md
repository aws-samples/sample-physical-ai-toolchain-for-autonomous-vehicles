# nurec — Neural Reconstruction Pipeline

## Purpose

Neural Reconstruction pipeline that converts NCore V4 clips into AlpaSim-ready USDZ bundles plus
harvested 3D assets via a 4-phase Step Functions GPU pipeline on ECS EC2. It processes NCore V4
data staged into its **own** input bucket and produces USDZ + PLY assets consumed downstream by
`alpasim`. The
`NuRecPipelineStack` (stack id `idp-nurec-pipeline`) provisions a single ECS cluster with a
MixedInstancesPolicy GPU ASG (g6e.2xlarge / g6e.4xlarge / g6e.8xlarge, 1× L40S each, ASG min=0
max=20), an ECR repository, input/output S3 buckets, and the `idp-nurec-pipeline` state machine.

> **Module independence.** NuRec has **no deploy-time dependency on any other module.** The Step
> Functions pipeline reads clips exclusively from its own `/idp/nurec/input-bucket`. Staging of
> NCore output into that bucket is performed **out-of-band** by the FiftyOne `NuRecTrigger`
> operator (`_stage_clips_for_nurec`), or manually for standalone use — see
> [Standalone Deployment](#standalone-deployment). The only SSM parameters NuRec reads are the
> shared `/idp/credentials/*` tokens.

### Pipeline flow

The Step Functions state machine orchestrates 4 ECS EC2 GPU phases per clip:

1. **Phase 1a** — Aux data generation (Mask2Former, depth, DINOv2, LiDAR projection) via `nre-tools-ga`.
2. **Phase 1b** — NRE-GA training (40K steps, ~76 min on L40S) + USDZ export.
3. **Phase 3** — Asset Harvester: multiview diffusion + Gaussian lifting → PLY assets + 90° Y rotation for NRE.
4. **Phase 4** — Repackage USDZ with harvested assets + upload to S3.

### Runtime credential prerequisites

Two SSM SecureString parameters must be pre-populated **before** `cdk deploy`. They are fetched
at EC2 bootstrap time via IMDSv2 + the instance IAM role (not at deploy time).
If either is missing, the EC2 bootstrap fails silently and phases stall on image pull / model
download.

| Parameter | Type | Description |
|---|---|---|
| `/idp/credentials/hf-token` | SecureString | HuggingFace token for model/dataset downloads (canonical path). |
| `/idp/credentials/ngc-api-key` | SecureString | NVIDIA NGC API key for private registry + model access (canonical path). |

> **Deprecation note:** The old paths `/idp/nurec/hf-token` and `/idp/nurec/ngc-api-key` are
> deprecated duplicates that may still exist in SSM. New code should use `/idp/credentials/*`.

## Architecture

```
NCore V4 clips (staged into idp-nurec-input bucket)
      ↓
[Phase 1a] Aux generation (Mask2Former, depth, DINOv2, LiDAR) — ECS EC2 GPU
      ↓
[Phase 1b] NRE-GA training (40K steps, ~76 min L40S) + USDZ export — ECS EC2 GPU
      ↓
[Phase 3]  Asset Harvester (multiview diffusion + Gaussian lifting → PLY) — ECS EC2 GPU
           + 90° Y rotation (orient_gaussians_for_nurec.py) for NRE coordinate frame
      ↓
[Phase 4]  Repackage USDZ + harvested assets → S3 output-bucket
      ↓
USDZ + PLY assets → downstream (alpasim)
```

Single CDK stack (`idp-nurec-pipeline`) with Step Functions orchestrating 4
GPU phases on an ECS EC2 cluster (g6e MixedInstancesPolicy, L40S, ASG 0–20).

## Deploy

Prerequisites:

- AWS account bootstrapped for your target region.
- Environment credentials set via `source scripts/setup-credentials.sh` from repo root.
- `/idp/credentials/hf-token` and `/idp/credentials/ngc-api-key` populated as SSM SecureString (see **Purpose → Runtime credential prerequisites**).

> NuRec does **not** require any other IDP module to be deployed first. In a full-pipeline
> deployment, FiftyOne's `NuRecTrigger` stages NCore output into `/idp/nurec/input-bucket`
> before starting the pipeline. To deploy and run NuRec on its own, see
> [Standalone Deployment](#standalone-deployment).

From `modules/nurec/cdk/`:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Synth to validate
cdk synth

# 3. Deploy
cdk deploy idp-nurec-pipeline -c environment=production
```

## Standalone Deployment

NuRec is designed to deploy and run **fully independently** of the rest of the IDP pipeline.
Because the pipeline reads only from its own `/idp/nurec/input-bucket`, you do **not** need to
deploy `curate`, `ncore`, or `fiftyone` first, and you do **not** need to create any
`/idp/ncore/*` parameter. This is useful for iterating on the module in isolation, for a
customer who only wants Neural Reconstruction, or for a focused end-to-end test.

### What "standalone" does and does not include

- ✅ **Deploys with zero cross-module SSM dependencies.** The only params read are the shared
  `/idp/credentials/hf-token` and `/idp/credentials/ngc-api-key` SecureStrings.
- ✅ **Runs end-to-end** once you stage clips into the input bucket in the expected layout.
- ⚠️ **You own data staging.** In a full deployment FiftyOne's `NuRecTrigger` copies NCore
  output into the input bucket for you. Standalone, you place the clips there yourself.

### Step 1 — Populate credentials (once per account/region)

```bash
R=us-east-2   # match your deploy region; {{resolve:ssm}} + bootstrap reads are region-local

aws ssm put-parameter --region "$R" --overwrite \
  --name /idp/credentials/hf-token   --type SecureString --value "hf_xxxxxxxx"
aws ssm put-parameter --region "$R" --overwrite \
  --name /idp/credentials/ngc-api-key --type SecureString --value "nvapi-xxxxxxxx"
```

> These are read at two points: the NGC value is read at **deploy time** by the secret-seeding
> Custom Resource, and both are read at **runtime** by the EC2 bootstrap. Populate them before
> deploying.

### Step 2 — Deploy the pipeline stack (raw CDK, not `deploy.sh`)

`deploy.sh` runs a fleet-wide precheck; for a single standalone module, call CDK directly.

```bash
cd modules/nurec/cdk
pip install -r requirements.txt
cdk synth                                          # validates with no AWS calls
cdk deploy idp-nurec-pipeline -c environment=production --region "$R"
```

This creates the ECS cluster, GPU ASG (min=0, so **$0 at rest**), ECR repo, the
`idp-nurec-input-<account>-<region>` and `idp-nurec-output-<account>-<region>` buckets, and the
`idp-nurec-pipeline` state machine. It publishes the 5 `/idp/nurec/*` params.

> **Dashboard stack ordering.** `idp-nurec-dashboard` reads the `/idp/nurec/*` params published
> by the pipeline stack, so deploy the pipeline **first**. For standalone iteration you can skip
> the dashboard entirely.

### Step 3 — Stage clips into the input bucket

The pipeline expects each clip under the `ncore-v4/<clip_id>/` prefix (note: **no** `pai_`
prefix on the folder; filenames keep their original names). Mirror what FiftyOne's
`_stage_clips_for_nurec` does:

```bash
INPUT_BUCKET=$(aws ssm get-parameter --region "$R" \
  --name /idp/nurec/input-bucket --query 'Parameter.Value' --output text)

# Example: copy one clip's NCore V4 artifacts into the expected layout
CLIP_ID=<clip_id>
aws s3 cp "s3://<your-ncore-output-bucket>/ncore-v4/pai_${CLIP_ID}/" \
         "s3://${INPUT_BUCKET}/ncore-v4/${CLIP_ID}/" --recursive
```

If you have no NCore output at all, any NCore-V4-shaped clip tree placed under
`ncore-v4/<clip_id>/` in the input bucket will be processed.

### Step 4 — Trigger the pipeline

```bash
SFN_ARN=$(aws ssm get-parameter --region "$R" \
  --name /idp/nurec/state-machine-arn --query 'Parameter.Value' --output text)

aws stepfunctions start-execution --region "$R" \
  --state-machine-arn "$SFN_ARN" \
  --input "{\"clip_ids\": [\"${CLIP_ID}\"]}"
```

The state machine `Map`s over `clip_ids` (max concurrency = ASG max), running the 4 GPU phases
per clip. The ASG scales up from 0 on demand (cold start ~5–8 min; retries are tuned for this).

### Step 5 — Verify

```bash
./deploy.sh smoke nurec --region "$R"     # infra smoke (see Smoke Test section)
```

### Teardown

```bash
cdk destroy idp-nurec-pipeline -c environment=production --region "$R"
```

Buckets default to `RemovalPolicy.RETAIN` — empty them first if you want a clean slate (or
deploy with `-c remove_outputs_bucket=true` to opt into `DESTROY` + auto-delete).

## Destroy

```bash
cdk destroy idp-nurec-pipeline -c environment=production
```

> ⚠️ Destroy does NOT empty data buckets if `RemovalPolicy.RETAIN` is set.
> Check `/idp/nurec/input-bucket` and `/idp/nurec/output-bucket` state after destroy completes.
> Downstream `alpasim` reads nurec output at runtime — destroy `alpasim` first or its bootstrap
> will fail on missing S3 objects.

## SSM I/O Contract

All parameters under `/idp/nurec/*` are published via `SSMRegistry.publish()` and consumed via
`SSMRegistry.get()` (see `shared/idp_constructs`).

### Published

| Parameter | Type | Description |
|---|---|---|
| `/idp/nurec/cluster-name` | String | ECS cluster name backing the GPU ASG. |
| `/idp/nurec/ecr-repo-uri` | String | ECR repository URI for the asset-harvester image. |
| `/idp/nurec/input-bucket` | String | S3 bucket name for staged NCore V4 input clips. |
| `/idp/nurec/output-bucket` | String | S3 bucket name for USDZ + harvested PLY asset output. |
| `/idp/nurec/state-machine-arn` | String | ARN of the `idp-nurec-pipeline` Step Functions state machine. |

### Consumed

**None at deploy time.** NuRec has no cross-module deploy-time SSM dependency — the pipeline
stack synthesizes and deploys against an empty account with only the shared credential params
present.

Runtime-only reads (fetched by EC2 bootstrap via IMDSv2 + IAM role, not at deploy time):
`/idp/credentials/hf-token`, `/idp/credentials/ngc-api-key` (SSM SecureString).

> **Data staging (not an SSM dependency).** In a full-pipeline deployment, the FiftyOne
> `NuRecTrigger` operator reads `/idp/ncore/output-bucket` and `/idp/nurec/input-bucket`
> itself, copies NCore V4 clips between them, then starts the NuRec state machine. That
> coupling lives entirely in the **FiftyOne** module — NuRec neither reads nor requires the
> ncore bucket parameter.

## Smoke Test

Unattended smoke checks — AWS-CLI only, ≤30 s, zero operator input. Runs automatically from `./deploy.sh smoke nurec` or `./tests/smoke/modules/nurec.sh`.

```bash
set -euo pipefail; R=${AWS_DEFAULT_REGION:-us-east-2}
aws cloudformation describe-stacks --stack-name idp-nurec-pipeline --region $R \
  --query 'Stacks[0].StackStatus' --output text | grep -qE '^(CREATE|UPDATE)_COMPLETE$'
c=$(aws ssm get-parameters-by-path --path /idp/nurec/ --recursive --region $R \
  --query 'length(Parameters)' --output text); [[ "$c" -eq 5 ]]
sfn=$(aws ssm get-parameter --name /idp/nurec/state-machine-arn --region $R \
  --query 'Parameter.Value' --output text); [[ "$sfn" == arn:aws:states:*: ]]
aws stepfunctions describe-state-machine --state-machine-arn "$sfn" --region $R \
  --query 'status' --output text | grep -qx ACTIVE
cl=$(aws ssm get-parameter --name /idp/nurec/cluster-name --region $R --query 'Parameter.Value' --output text)
aws ecs describe-clusters --clusters "$cl" --region $R \
  --query 'clusters[0].status' --output text | grep -qx ACTIVE
for b in input-bucket output-bucket; do
  bk=$(aws ssm get-parameter --name /idp/nurec/$b --region $R --query 'Parameter.Value' --output text)
  aws s3api head-bucket --bucket "$bk" --region $R
done
```

**What this asserts:**

- CloudFormation stack `idp-nurec-pipeline` is in terminal-success state (`CREATE_COMPLETE` or `UPDATE_COMPLETE`).
- Exactly 5 SSM parameters published under `/idp/nurec/`.
- `/idp/nurec/state-machine-arn` is a valid ARN and the state machine is `ACTIVE`.
- ECS cluster named by `/idp/nurec/cluster-name` is `ACTIVE`.
- Both S3 buckets (`/idp/nurec/input-bucket`, `/idp/nurec/output-bucket`) exist and are accessible.

**What this does NOT do:** no Step Functions `start-execution`, no GPU ASG boot, no HuggingFace / NGC token validation (those are runtime-only concerns). End-to-end 4-phase pipeline execution and credential-validation drills are covered separately, not by smoke.

## Cost Envelope

Steady-state (module idle, pipeline not running):

- GPU ASG min=0: **$0/day** when idle (no EC2 capacity reserved).
- Step Functions + ECR storage: **$0/day** (per-state-transition billing; ECR storage negligible at repo scale).
- Input/output S3 buckets: storage-only — variable with retained clip + asset volume (Standard-tier rates).

Per-run (typical NCore V4 clip, 4-phase end-to-end):

- 1× g6e.2xlarge / g6e.4xlarge / g6e.8xlarge (MixedInstancesPolicy, 1× L40S): **~$5–$30 per clip** depending on scene complexity and instance size selected by the ASG.
- Step Functions state transitions + Lambda glue: negligible (<$0.10/run).

**Rough total:** **~$0/day idle**, **~$5–$30 per clip** end-to-end.
All estimates on-demand pricing; subject to AWS list-price changes.

## Known Limits

### Coordinate Conventions (PLY orientation)

The Asset Harvester produces PLY files in a standard coordinate frame. NRE-GA expects a 90°
Y-axis rotation for correct rendering. This is applied in Phase 3 via NVIDIA's
`orient_gaussians_for_nurec.py` (pinned at commit `e08b1b2`). Key facts:

- **Raw PLY** (harvester output): correct in standard viewers (e.g. Mac Preview).
- **After 90° Y rotation**: correct for NRE-GA rendering (both base scene and edit_assets gRPC).
- **AlpaSim asset swap** additionally needs 1.3× scale (handled by `prepare-usdz.py --tracks`).
- **Do NOT apply** the legacy rotation matrix `[[0,0,1],[0,-1,0],[-1,0,0]]` — it was incorrect.

- **Region:** Deploys to the region set via CDK context or `AWS_DEFAULT_REGION`.
- **Quota:** EC2 G/VT vCPU — `L-DB2E81BA` (g6e family). See root `README.md` Prerequisites for required quota values.
- **Scale ceiling:** ASG max=20 per cluster; beyond that, request an EC2 G/VT vCPU quota bump.
- **Credential preseed:** `/idp/credentials/hf-token` and `/idp/credentials/ngc-api-key` MUST be populated as SSM SecureString **before** deploy. Missing values cause EC2 bootstrap to fail silently (phases stall on image pull / model download with no CloudFormation-level signal). The old `/idp/nurec/hf-token` and `/idp/nurec/ngc-api-key` paths are deprecated duplicates.
- **Upstream data (not a deploy dependency):** the pipeline processes whatever is present under
  `ncore-v4/<clip_id>/` in `/idp/nurec/input-bucket`. In full-pipeline mode FiftyOne's
  `NuRecTrigger` stages this from the ncore output bucket; standalone, you stage it yourself
  (see [Standalone Deployment](#standalone-deployment)).
- **Bucket retention:** Default `RemovalPolicy.RETAIN` on input/output buckets — data persists after `cdk destroy`.
- **Bucket naming:** All S3 buckets follow `idp-{module}-{purpose}-{account}-{region}`. See [ADR-001](../../docs/adr/ADR-001-bucket-naming.md).

## Approved External GPU Dependencies

The following container image is sourced from Docker Hub (GPU-specific) because no equivalent
exists on ECR Public. It is **digest-pinned** for supply-chain integrity and the exact pinned
tag is retained in a comment for human readability:

| Image | Source | Used by |
|---|---|---|
| `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel` | Docker Hub | `cdk/assets/asset-harvester/Dockerfile` |

**Maintenance:** when upgrading the PyTorch base image, update both the digest (`@sha256:…`)
and the human-readable tag comment. Obtain the new digest via
`docker pull <image>:<tag>` then `docker inspect --format='{{index .RepoDigests 0}}' <image>:<tag>`.

> ⚠️ Do NOT upgrade to PyTorch 2.10+ or CUDA 12.8 — see `asset-harvester/Dockerfile` header for
> the CUBLAS compatibility constraint.

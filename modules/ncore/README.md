# ncore — PhysicalAI-AV → NCore V4 Conversion

## Purpose

Converts PhysicalAI-AV clips to NCore V4 format via a Step Functions pipeline orchestrating ECS
Fargate tasks and Lambda functions. Consumes AOSS indexes published by `curate` (metadata + ncore
indexes) to resolve source clips, and publishes the conversion output bucket consumed by downstream
modules. **ncore is the deploy-order root for downstream modules** — `autolabelling`, `fiftyone`,
and `transfer` all read `/idp/ncore/output-bucket`, so this stack must be deployed (and its SSM
params populated) before any of those.

### Pipeline flow

The `NcorePipelineStack` (stack id `idp-ncore`) synthesizes a single Step Functions state machine:

```
Resolve (Lambda)  →  Map(Convert Fargate → Validate Fargate)  →  Index (Lambda)
```

- **Resolve** — Lambda, maps `clip_id → source_clip_id` via AOSS lookup on the curate metadata/ncore indexes. Also reads `duration_span_start/end` from AOSS to emit `seek_sec`/`duration_sec` — the converter uses these to time-trim the source recording to the exact curate clip window.
- **Convert** — ECS Fargate task, **4 vCPU / 16 GB / 30 GB ephemeral**, runs the PhysicalAI-AV → NCore V4 conversion.
- **Validate** — ECS Fargate task, **2 vCPU / 8 GB / 21 GB ephemeral**, validates the converted clip.
- **Index** — Lambda, writes the converted clip metadata back into AOSS.

### CDK resources

| Resource | Description |
|---|---|
| `AWS::StepFunctions::StateMachine` | `idp-ncore-pipeline` — Resolve → Map(Convert → Validate) → Index |
| `AWS::ECS::Cluster` | `ncore-pipeline` — Fargate-only (no EC2 capacity) |
| `AWS::ECS::TaskDefinition` ×2 | Convert (4vCPU/16GB/30GB) and Validate (2vCPU/8GB/21GB) |
| `AWS::Lambda::Function` ×2 | Index (AOSS indexer) and Resolve (clip_id → source_clip_id) |
| `AWS::S3::Bucket` | `idp-ncore-output-{account}-{region}` — pipeline output |
| `AWS::SSM::Parameter` ×6 | Published under `/idp/ncore/*` |
| `AWS::OpenSearchServerless::AccessPolicy` | Data access for Lambda roles |

## Architecture

```
AOSS (curate indexes)
      ↓
[Resolve Lambda] → clip_id → source_clip_id lookup
      ↓
Map(clips) ──→ [Convert (Fargate 4vCPU/16GB)] → [Validate (Fargate 2vCPU/8GB)]
      ↓
[Index Lambda] → write conversion records → AOSS ncore-conversions
      ↓
S3 idp-ncore-output-bucket → downstream (autolabelling, fiftyone, transfer)
```

Single CDK stack (`idp-ncore`) with one Step Functions state machine
orchestrating Lambda + ECS Fargate tasks. No GPU required.

## Deploy

Prerequisites:

- AWS account bootstrapped for your target region.
- Environment credentials set via `source scripts/setup-credentials.sh` from repo root.
- **Full-pipeline mode (default):** `curate` stack deployed and `/idp/curate/aoss-*` SSM params
  populated (see **SSM I/O Contract → Consumed**).
- **Standalone mode** needs none of the above — see [Standalone Deployment](#standalone-deployment).

From `modules/ncore/cdk/`:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Synth to validate
cdk synth

# 3. Deploy
cdk deploy idp-ncore -c environment=production
```

Optional context flags:

- `-c environment=production` — applies production tagging.
- `-c remove_outputs_bucket=true` — sets `RemovalPolicy.DESTROY` on the output S3 bucket so `cdk destroy` will empty and delete it. Omit (default) to retain bucket contents on destroy.
- `-c ncore_standalone=true` — deploy as an independent conversion engine with no curate/AOSS dependency (see below).

## Standalone Deployment

NCore's default (full-pipeline) mode couples to `curate` because the **Resolve** and **Index**
Lambdas talk to curate's AOSS collection (clip-id resolution + conversion-record indexing).
That is a real dependency — but it only wraps the actual conversion work. The Convert/Validate
core needs **zero** curate/AOSS.

Passing `-c ncore_standalone=true` deploys NCore as a **fully independent** module:

- **No** `/idp/curate/*` reads, **no** Resolve/Index Lambdas, **no** AOSS access policy, **no**
  Lambda deps layer — so `cdk synth`/`deploy` succeed in an account where `curate` was never
  deployed and no AOSS collection exists.
- The state machine becomes **`Map[Convert → Validate]`** with the `Map` as the entry state
  (the `ResolveClips` prefix and `IndexResults` suffix are omitted).
- NCore uses its **own** input bucket (`idp-ncore-input-<account>-<region>`); the caller stages
  clips there and supplies **pre-resolved** clip records directly to the execution.

### Deploy

```bash
cd modules/ncore/cdk
pip install -r requirements.txt
cdk synth  idp-ncore -c ncore_standalone=true -c environment=production
cdk deploy idp-ncore -c ncore_standalone=true -c environment=production
```

### Stage clips + run

Place NCore-input data under the `dataset/` prefix of the module-owned input bucket
(`/idp/ncore/input-bucket`), then start the state machine with **already-resolved** clips.
Each item must carry the same fields the Resolve Lambda would have produced in full mode:

```bash
R=us-east-2
SFN_ARN=$(aws ssm get-parameter --region "$R" \
  --name /idp/ncore/state-machine-arn --query 'Parameter.Value' --output text)

aws stepfunctions start-execution --region "$R" --state-machine-arn "$SFN_ARN" --input '{
  "resolved_clips": [
    {"clip_id": "abc", "source_clip_id": "src-abc", "seek_sec": "12.5", "duration_sec": "10.0"}
  ]
}'
```

> In full-pipeline mode the input is `{"clip_ids": [...]}` and Resolve produces
> `resolve_result.resolved_clips`; in standalone mode you provide `resolved_clips` directly.
> The per-clip Convert/Validate behavior is identical in both modes.

> **Limitation:** standalone mode does not write conversion records back to AOSS (no Index
> step), so FiftyOne's `av-search` status view will not reflect standalone runs. Output
> artifacts still land in `/idp/ncore/output-bucket` as usual.

## Destroy

```bash
cdk destroy idp-ncore -c environment=production
```

To tear down the output bucket as well, the stack must have been **deployed** with `-c remove_outputs_bucket=true`; pass the same flag on destroy:

```bash
cdk destroy idp-ncore -c environment=production -c remove_outputs_bucket=true
```

> ⚠️ Without `-c remove_outputs_bucket=true`, the `idp-ncore-output-{account}-{region}` bucket is
> retained (`RemovalPolicy.RETAIN`) on destroy. Downstream modules (`autolabelling`, `fiftyone`,
> `transfer`) still reference `/idp/ncore/output-bucket` — destroy those **first** or their SSM
> reads will fail on redeploy.

## SSM I/O Contract

All parameters under `/idp/ncore/*` are published via `SSMRegistry.publish()` and consumed via
`SSMRegistry.get()` (see `shared/idp_constructs`).

### Published

| Parameter | Type | Description |
|---|---|---|
| `/idp/ncore/index-lambda-role-arn` | String | IAM role ARN for the Index Lambda (AOSS writer). |
| `/idp/ncore/input-bucket` | String | S3 bucket name holding PhysicalAI-AV source clips. |
| `/idp/ncore/output-bucket` | String | S3 bucket name for NCore V4 converted output. Read by `autolabelling`, `fiftyone`, `transfer`. |
| `/idp/ncore/replication-role-arn` | String | IAM role ARN used for S3 replication into the output bucket. |
| `/idp/ncore/resolve-lambda-role-arn` | String | IAM role ARN for the Resolve Lambda (AOSS reader). |
| `/idp/ncore/state-machine-arn` | String | ARN of the `idp-ncore-pipeline` Step Functions state machine. |

### Consumed

**Full-pipeline mode only** (skipped entirely when `-c ncore_standalone=true`):

| Parameter | Type | Publisher | Description |
|---|---|---|---|
| `/idp/curate/aoss-collection-arn` | String | curate | AOSS collection ARN — granted to Resolve/Index Lambda roles. |
| `/idp/curate/aoss-endpoint` | String | curate | AOSS collection HTTPS endpoint used by Resolve/Index. |
| `/idp/curate/aoss-index-metadata` | String | curate | AOSS index name for clip metadata (Resolve lookup). |
| `/idp/curate/aoss-index-ncore` | String | curate | AOSS index name for converted NCore V4 records (Index writer). |
| `/idp/curate/source-bucket` | String | curate | Source clips, read directly (only when `ncore_input_source=curate`, the default). |

> In **standalone** mode NCore reads none of these — it has no cross-module deploy-time dependency.

## Smoke Test

Unattended smoke checks — AWS-CLI only, ≤30 s, zero operator input. Runs automatically from `./deploy.sh smoke ncore` or `./tests/smoke/modules/ncore.sh`.

```bash
set -euo pipefail; R=${AWS_DEFAULT_REGION:-us-east-2}
aws cloudformation describe-stacks --stack-name idp-ncore --region $R \
  --query 'Stacks[0].StackStatus' --output text | grep -qE '^(CREATE|UPDATE)_COMPLETE$'
c=$(aws ssm get-parameters-by-path --path /idp/ncore/ --recursive --region $R \
  --query 'length(Parameters)' --output text); [[ "$c" -eq 6 ]]
sfn=$(aws ssm get-parameter --name /idp/ncore/state-machine-arn --region $R \
  --query 'Parameter.Value' --output text); [[ "$sfn" == arn:aws:states:*: ]]
aws stepfunctions describe-state-machine --state-machine-arn "$sfn" --region $R \
  --query 'status' --output text | grep -qx ACTIVE
for p in index-lambda-role-arn resolve-lambda-role-arn replication-role-arn; do
  arn=$(aws ssm get-parameter --name /idp/ncore/$p --region $R --query 'Parameter.Value' --output text)
  aws iam get-role --role-name "${arn##*/}" --query 'Role.Arn' --output text >/dev/null
done
for b in input-bucket output-bucket; do
  bk=$(aws ssm get-parameter --name /idp/ncore/$b --region $R --query 'Parameter.Value' --output text)
  aws s3api head-bucket --bucket "$bk" --region $R
done
```

**What this asserts:**

* CloudFormation stack `idp-ncore` is in a terminal-success state (`CREATE_COMPLETE` or `UPDATE_COMPLETE`).
* Exactly 6 SSM parameters are published under `/idp/ncore/`.
* `/idp/ncore/state-machine-arn` is a valid Step Functions ARN for the deployed region.
* The referenced Step Functions state machine is `ACTIVE`.
* All 3 IAM roles exist: index-lambda, resolve-lambda, replication.
* Both S3 buckets exist and are accessible: input-bucket, output-bucket.

**What this does NOT do:** no `stepfunctions start-execution`, no S3 writes, no ECS task launch. Full end-to-end pipeline validation with a real PhysicalAI-AV clip is covered separately as an E2E conversion exercise.

## Cost Envelope

Steady-state (module idle, pipeline not running):

- Fargate tasks: **$0/day** (per-execution billing; no capacity reserved when idle).
- Lambdas (Resolve, Index): **$0/day** (per-invoke billing).
- Step Functions: **$0/day** (per-state-transition billing).
- Output S3 bucket: storage-only — variable with retained clip volume (Standard-tier rates).

Per-run (typical 1-hour PhysicalAI-AV clip, end-to-end):

- Convert Fargate 4 vCPU / 16 GB: ~$0.20/hour.
- Validate Fargate 2 vCPU / 8 GB: ~$0.10/hour.
- Lambda + Step Functions state transitions: negligible (<$0.01/run).

**Rough total:** $0/day idle (excluding S3 storage); **~$0.50–$1.00 per 1-hour clip** end-to-end.
All estimates on-demand pricing; rough order-of-magnitude, subject to AWS list-price changes.

## Known Limits

- **Region:** Deploys to the region set via CDK context or `AWS_DEFAULT_REGION`.
- **Quota:** Fargate On-Demand Standard vCPU — `L-1216C47A`. See root `README.md` Prerequisites Tier 1 for required quota values.
- **Upstream dependency (full mode):** Requires `curate` AOSS indexes (`aoss-index-metadata`, `aoss-index-ncore`) to be populated before Resolve/Index Lambdas can succeed. Deploying ncore against an empty curate collection will surface as runtime `AuthorizationException` or empty-result failures in the Step Functions execution. **Standalone mode (`-c ncore_standalone=true`) removes this dependency entirely** — see [Standalone Deployment](#standalone-deployment).
- **Deploy order:** ncore must deploy **before** `autolabelling`, `fiftyone`, and `transfer`; all three consume `/idp/ncore/output-bucket` at deploy time.
- **Bucket retention:** Default `RemovalPolicy.RETAIN` on the output bucket — data persists after `cdk destroy` unless `-c remove_outputs_bucket=true` was set at deploy time.
- **Bucket naming:** All S3 buckets follow `idp-{module}-{purpose}-{account}-{region}`. See [ADR-001](../../docs/adr/ADR-001-bucket-naming.md).
- **No GPU:** Fargate-only module; GPU-accelerated conversion is out of scope here (see `nurec`, `autolabelling` for GPU workloads).

## Container Base Image: ECR Public

The NCore converter Dockerfile uses **ECR Public** for its base image (migrated from Docker Hub
for supply-chain integrity per ARCC BSC14/BSC7):

| Image | Source | Used by |
|---|---|---|
| `public.ecr.aws/docker/library/python:3.11-slim` | ECR Public (Docker Official mirror) | `cdk/assets/pipeline/Dockerfile` |

This is a mirror of the Docker Hub `python:3.11-slim` image hosted on ECR Public — identical
content, but sourced from AWS infrastructure.

## Version Pinning: NCore SDK (ffmpeg constraint)

The NCore converter Dockerfile pins to **commit `6ea118e`** (2026-05-18) — the last upstream revision that uses `imageio-ffmpeg` for H.264 decode.

**Why:** The very next upstream commit (`711ff8e`) replaced ffmpeg-based decode with **PyNvVideoCodec**, which requires an NVIDIA GPU (Turing+). Since this module runs on **Fargate (CPU-only)**, we cannot use any commit after `711ff8e`.

**If bumping past `711ff8e`:**
- The ECS Convert task must move from Fargate CPU to a **GPU launch type** (e.g., `EC2` with GPU instance, or Fargate GPU when available).
- Alternatively, add a GPU sidecar for the decode step.
- The Validate task is unaffected (no video decode).

See `cdk/assets/pipeline/Dockerfile` lines 23–29 for the full inline rationale.

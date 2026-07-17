# autolabelling - CenterPoint V3 3D Cuboid Auto-Labelling

> **⚠️ Model weights are not distributed with this sample.** The CenterPoint
> inference checkpoint (`.pth`) is fine-tuned from NuScenes-pretrained weights
> whose lineage is **CC-BY-NC-SA-4.0 (non-commercial)**, so it is excluded from
> this MIT-0 repository. The serving stack detects the missing checkpoint at
> CDK synth time and **gracefully skips the GPU inference server** (the models
> bucket is still created); FiftyOne `av-search` inference is unavailable until
> a checkpoint is supplied. To enable inference, train your own (note the
> non-commercial NuScenes lineage) or bring a permissively-licensed checkpoint —
> see [`cdk/assets/models/README.md`](cdk/assets/models/README.md).

## Purpose

CenterPoint V3 3D cuboid auto-labelling module for the IDP monorepo. Ships two independent
stacks: a GPU inference server (serving) that exposes a FastAPI endpoint for on-demand
labelling of NCore V4 clips, and a GPU training/benchmark instance (training) used to
iterate on the CenterPoint model itself. Consumes NCore V4 clips via `/idp/ncore/output-bucket`
and publishes per-stack input/output buckets for downstream annotation review.

### Stacks

- **AutolabellingServingStack** (`idp-autolabelling-serving`) - `g6.xlarge` (L4) inference
  server running CenterPoint V3 via FastAPI.
- **AutolabellingTrainingStack** (`idp-autolabelling-training`) - `g6e.8xlarge` (L40S)
  training/benchmark instance for CenterPoint model development.

## Architecture

```
NCore V4 clips (S3)
      ↓
┌─────────────────────────────────────────────┐
│  Serving Stack (idp-autolabelling-serving)  │
│  g6.xlarge (L4) ASG → systemd service        │
│  CenterPoint V3 model weights (S3 → local)  │
│  FastAPI endpoint (:8080) for 3D inference   │
│  Publishes /idp/autolabelling/endpoint (SSM) │
└─────────────────────────────────────────────┘
┌─────────────────────────────────────────────┐
│  Training Stack (idp-autolabelling-training)│
│  g6e.8xlarge (L40S) ASG                     │
│  Model training / benchmarking              │
│  Input bucket → checkpoints → Output bucket │
└─────────────────────────────────────────────┘
```

Two stacks - serving is always required, training is optional (for model retraining only).
Serving owns the models bucket; training reads from it to push checkpoints.

### Serving Instance Lifecycle

The inference server runs as a **systemd service** (`inference-server.service`) with:
- `Restart=always` with 10s backoff — survives crashes without manual intervention
- Health check via `/health` endpoint → writes `/idp/autolabelling/endpoint` to SSM on success (via **boto3**, not AWS CLI — CLI v2 misinterprets `http://...` as a URL to fetch)
- FiftyOne’s `av-search` plugin reads this SSM param at runtime for on-demand inference
- Logs via `journalctl -u inference-server.service`

### Networking

The serving Security Group allows:
- **External access:** gateway IPs + admin IP on port 8080 (configured via `gateway_ips`/`admin_ip` context keys)
- **VPC-internal access:** full VPC CIDR on port 8080 — required for FiftyOne workstation → inference calls via private IP

### Bootstrap Hardening

The `serving_bootstrap.sh` script disables `unattended-upgrades` and waits on all dpkg lock files (up to 5 min) before running `apt-get`. This prevents race conditions with the OS auto-updater that can brick a fresh instance.

The inference results (3D cuboids) are returned directly in the API response -
they never touch S3. The flow is: API response → Python memory → CVAT API upload
(handled by the FiftyOne plugin).

## Deploy

Prerequisites:

- AWS account bootstrapped for your target region (`cdk bootstrap aws:/<account>/<region>`).
- Environment credentials set via `source scripts/setup-credentials.sh` from repo root.
- A source bucket of NCore V4 clips. In a full-pipeline deployment this is the `ncore`
  module's `/idp/ncore/output-bucket` (resolved automatically). For a **standalone** deploy,
  point both stacks at any bucket via `-c ncore_output_bucket=<bucket-name>` (see
  [Standalone Deployment](#standalone-deployment)).
- `cdk.json` context keys filled in (see **Context keys** below).

From `modules/autolabelling/cdk/`:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Synth to validate
cdk synth

# 3. Deploy serving stack (L4 inference - always required)
cdk deploy idp-autolabelling-serving -c environment=production

# 4. (Optional) Deploy training stack (L40S - only for model retraining)
cdk deploy idp-autolabelling-training -c environment=production
```

Serving must be deployed first (it owns the models bucket). Training is optional.

## Standalone Deployment

Unlike `nurec` and `transfer`, autolabelling reads NCore V4 clips **directly** at runtime (the
serving and training instances pull from the source bucket in their bootstrap) — it has no own
input bucket and no FiftyOne staging step. That data dependency is real and cannot be removed
without redesigning the data flow.

To deploy autolabelling **operationally independent** of the `ncore` module, override the source
bucket via context so it does not resolve `/idp/ncore/output-bucket`:

```bash
cd modules/autolabelling/cdk
pip install -r requirements.txt

# Point at ANY bucket containing NCore-V4-shaped clips (ncore-v4/<clip_id>/...)
cdk deploy idp-autolabelling-serving \
  -c ncore_output_bucket=<your-source-bucket> \
  -c environment=production

# Optional training stack (same override)
cdk deploy idp-autolabelling-training \
  -c ncore_output_bucket=<your-source-bucket> \
  -c environment=production
```

With the override present, neither stack reads any `/idp/ncore/*` parameter, so the module
deploys into an account where `ncore` was never deployed. Without it, the stacks fall back to
the `ncore` module's published SSM param (full-pipeline behavior).

### Context keys (cdk.json)

| Key | Description |
|---|---|
| `validation_ami_ids` | Dict with `serving` and `training` AMI IDs. Must be filled before `cdk deploy`. |
| `validation_key_pair` | EC2 key pair name for SSH access. Must be filled before `cdk deploy`. |
| `gateway_ips` | JSON list of operator/admin CIDR strings allowed inbound to the serving API (port 8080) via the Security Group. |
| `admin_ip` | Optional additional admin IP (CIDR notation). |
| `desired` | ASG desired capacity (default: 1 for serving, 0 for training). |

## Destroy

```bash
cdk destroy idp-autolabelling-serving -c environment=production
cdk destroy idp-autolabelling-training -c environment=production
```

> ⚠️ Input/output S3 buckets may be retained on destroy depending on `RemovalPolicy`.
> Check bucket state after destroy completes and empty manually if needed.

## SSM I/O Contract

All parameters under `/idp/autolabelling/*` are published via `SSMRegistry.publish()` and
consumed via `SSMRegistry.get()` (see `shared/idp_constructs`).

### Published

| Parameter | Type | Description |
|---|---|---|
| `/idp/autolabelling/endpoint` | String | Runtime-published by serving instance after health check passes. Used by FiftyOne `av-search` plugin for on-demand inference. |
| `/idp/autolabelling/models-bucket` | String | S3 bucket name holding model weights/configs; read by the training stack and serving bootstrap. |
| `/idp/autolabelling/serving/input-bucket` | String | S3 bucket name holding serving input clips. |
| `/idp/autolabelling/serving/output-bucket` | String | S3 bucket name for serving labelled output. |
| `/idp/autolabelling/training/input-bucket` | String | S3 bucket name holding training datasets. |
| `/idp/autolabelling/training/output-bucket` | String | S3 bucket name for training artefacts (checkpoints, metrics). |

### Consumed

| Parameter | Type | Publisher | Description |
|---|---|---|---|
| `/idp/ncore/output-bucket` | String | ncore | NCore V4 output bucket — source clips for auto-labelling. **Deploy-time; overridable** via `-c ncore_output_bucket=<name>` for standalone use (then no `/idp/ncore/*` read occurs). |

## Smoke Test

Unattended smoke checks - AWS-CLI only, ≤30 s, zero operator input. Serving is always deployed by `./deploy.sh --all`; the training stack is optional (model retraining only) and is validated only when present. Runs automatically from `./deploy.sh smoke autolabelling`.

```bash
set -euo pipefail; R=${AWS_DEFAULT_REGION:-us-east-2}

# Serving stack is always required.
aws cloudformation describe-stacks --stack-name idp-autolabelling-serving --region $R \
  --query 'Stacks[0].StackStatus' --output text | grep -qE '^(CREATE|UPDATE)_COMPLETE$'

# Training stack is optional — validate only if present.
aws cloudformation describe-stacks --stack-name idp-autolabelling-training --region $R \
  --query 'Stacks[0].StackStatus' --output text 2>/dev/null | grep -qE '^(CREATE|UPDATE)_COMPLETE$' || true

# Serving publishes a single models bucket param.
bk=$(aws ssm get-parameter --name /idp/autolabelling/models-bucket --region $R \
  --query 'Parameter.Value' --output text)
aws s3api head-bucket --bucket "$bk" --region $R

# Upstream resolvability only; wiring belongs to test_ssm_contract.py.
aws ssm get-parameter --name /idp/ncore/output-bucket --region $R \
  --query 'Parameter.Value' --output text >/dev/null
```

What this asserts:

- `idp-autolabelling-serving` in terminal-success state (`CREATE_COMPLETE` or `UPDATE_COMPLETE`); `idp-autolabelling-training` validated only if deployed (optional).
- The serving models bucket (`/idp/autolabelling/models-bucket`) exists and is accessible.
- Upstream `/idp/ncore/output-bucket` SSM param resolves (within-module pre-flight only).

What this does **NOT** do: no inference endpoint invoke, no SageMaker endpoint probe (billable), no training job launch (deferred to end-to-end validation).

## Cost Envelope

Steady-state:

- Serving ASG `desired=1`: **always-on** for on-demand inference from CVAT/FiftyOne.
- Training ASG `desired=0`: **$0/day** when idle - scale up only for retraining.
- S3 input/output buckets: storage-only - variable with retained clip/checkpoint volume.

To retrain the model:
```bash
cdk deploy idp-autolabelling-training -c desired=1  # scale up training instance
# ... run training ...
cdk deploy idp-autolabelling-training -c desired=0  # scale back down
```

Per-run (typical workload):

- Serving `g6.xlarge` (L4): **~$1-2/hour** while the ASG keeps an instance up.
- Training `g6e.8xlarge` (L40S) for a typical 4-hour run: **~$25-40/run**.

**Rough total:** $0/day idle (excluding S3 storage); **~$1-2 per serving-hour**,
**~$25-40 per 4-hour training run**. All estimates on-demand pricing;
subject to AWS list-price changes.

## Known Limits

- **Region:** Deploys to the region set via CDK context or AWS_DEFAULT_REGION.
- **Quota:** Training `g6e.8xlarge` is GPU capacity - depends on EC2 G/VT Spot/On-Demand quota
  `L-DB2E81BA`. Serving `g6.xlarge` similarly. `L-1216C47A` (Standard vCPU) does **not** apply
  to this module - both instance families are GPU, not Standard.
- **Deploy order:** In a full-pipeline deployment `ncore` must deploy **before** autolabelling;
  both stacks read `/idp/ncore/output-bucket` at deploy time. For standalone use, pass
  `-c ncore_output_bucket=<name>` to remove that dependency (see **Standalone Deployment**).
- **Context flags required:** `validation_ami_ids` and `validation_key_pair` in `cdk.json`
  have no safe defaults - `cdk deploy` will fail fast until both are populated.
- **Bucket retention:** Input/output S3 buckets may use `RemovalPolicy.RETAIN` — inspect
  and empty manually after `cdk destroy` if full teardown is required.
- **Bucket naming:** All S3 buckets follow `idp-{module}-{purpose}-{account}-{region}`. See [ADR-001](../../docs/adr/ADR-001-bucket-naming.md).

## Bind Host Configuration (`IDP_BIND_HOST`)

The inference server (FastAPI on `:8080`) binds to `0.0.0.0` by default because it runs behind
an ALB/ECS Security Group and must accept health-check and inference traffic from the load
balancer. Ingress is restricted by the Security Group attached to the serving instance.

To override the bind address (e.g. for local development), set `IDP_BIND_HOST`:

```bash
export IDP_BIND_HOST=127.0.0.1   # loopback only (direct access via SSH tunnel)
```

| Value | When to use |
|---|---|
| `0.0.0.0` (default) | Behind ALB/SG — required for health checks and inference traffic |
| `127.0.0.1` | Local development or SSH tunnel access |

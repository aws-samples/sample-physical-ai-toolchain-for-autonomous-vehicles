# curate — AV Data Curation & AOSS Indexing

## Purpose

Data curation module — ingests raw AV sensor recordings, splits them into clips, generates
Cosmos-Embed1 768-D visual embeddings, extracts structured tags from captions via Bedrock
(Claude / Nova), and indexes everything into OpenSearch Serverless (AOSS) for downstream
search and curation. `curate` is the **upstream root of the IDP pipeline**: the AOSS
collection and `output-bucket` published here are consumed by `ncore`, `fiftyone`, and
other downstream modules, so this stack must be deployed first in a fresh account.

### Stacks

| Stack | ID | Description |
|-------|----|-------------|
| AOSS | `idp-curate-aoss` | OpenSearch Serverless VECTORSEARCH collection, S3 buckets, SSM params |
| Image | `idp-curate-image` | EC2 Image Builder — pre-baked AMI with Docker image; CodeBuild → S3 for models |
| Pipeline | `idp-curate-pipeline` | Single GPU instance (`g6e.12xlarge`, 4x L40S) launched on-demand via RunInstances + Step Functions orchestration |
| Enrichment | `idp-curate-enrichment` | Tag extraction + source enrichment (Step Functions + Lambda + Bedrock) |
| Download | `idp-curate-download` | EC2 `m7i.xlarge` data onboarding (HuggingFace -> S3) |
| Dashboard | `idp-curate-dashboard` | CloudWatch dashboard (SFN metrics, AOSS, S3) |

### AOSS Indexes

| Index | Content |
|-------|---------|
| `av-clips-visual` | Cosmos-Embed1 768-D kNN visual embeddings |
| `av-clips-metadata` | BM25 + structured fields (egomotion, scene, tags, captions) |
| `ncore-conversions` | NCore conversion status records |

### Enrichment Pipeline

- 6 Lambda functions: `tag_extract`, `tag_query`, `tag_summary`, `source_enrich`, `source_query`, `source_summary`.
- 2 Step Functions state machines with Distributed Map for parallel processing.
- Bedrock Claude / Nova for structured tag extraction from captions.
- Lambda layer: `opensearch-py` + `requests-aws4auth` (build-time, no vendored blobs).

## Architecture

```
[CodeBuild] → S3 models bucket (8 HF models, ~45 GB)
[Image Builder] → Custom AMI (EBS: Docker image — no models, no scripts)

HuggingFace Dataset
      |
[Download EC2 (m7i.xlarge)] → S3 source-bucket
      |
[Step Functions: idp-curate-pipeline]
  LaunchInstance (RunInstances from LT $Latest, g6e.12xlarge 4× L40S,
                  falls back to g6e.4xlarge / g6e.2xlarge on capacity)
    → WaitForInstance (instance running + SSM online)
    → RunPipeline (SSM RunCommand):
        1. Download scripts from S3 CDK asset (always fresh — no AMI rebuild)
        2. Sync all models from S3 models bucket → NVMe (~30s)
        3. Sync raw data from S3 → NVMe
        4. Configure HF token (path from env var, resolved via SSM)
        5. Per-chunk loop: extract zips → docker run → upload to chunk_NNNN/
    → IngestToAOSS (Lambda: bulk-index embeddings + metadata, scoped to chunk)
    → TriggerEnrichment (tag extraction SFN + source enrichment SFN)
    → ScaleDown (TerminateInstances)

On error at any stage → TerminateInstances → Fail
      |

> **Why RunInstances, not ECS RunTask?** NCore/NuRec/Transfer drive their
> compute via ECS (`EcsRunTask` + Fargate or an ASG Capacity Provider). Curate
> deliberately does **not**: its pre-baked cosmos-curate image is **42.7 GB**
> on disk (~14 GB unique). Pulling that from ECR at task launch measured at
> ~15-20 min, which would destroy the ~2-min boot the custom AMI exists to
> provide. So curate bakes the image into a custom AMI and launches the GPU box
> directly with `ec2:RunInstances` from the launch template's `$Latest`
> version.
AOSS: av-clips-visual (kNN)     AOSS: av-clips-metadata (BM25)
      |
[Enrichment SFNs] → Bedrock Claude/Nova → tag extraction
                   → source lineage enrichment
      |
S3 output-bucket → downstream (ncore, fiftyone)
```

Key design decisions:
- **Models managed via CodeBuild → S3**, synced to NVMe at boot (~30s vs 15 min HF download).
- **Scripts downloaded from S3 at runtime** — script changes don't require AMI rebuilds.
- **Per-chunk output structure** (`chunk_NNNN/`) — idempotent, resumable.
- **All config via SSM** — no hardcoded paths; SSM param paths and bucket names passed as env vars.

### Pipeline Step Functions Flow

```
Start (SFN input: chunk_start, chunk_end, sensors, limit)
  |
  v
LaunchInstance (RunInstances from launch template $Latest version)
  |
  v
WaitForInstance (poll: instance running + SSM agent online)
  |
  v
RunPipeline (SSM RunCommand -> run-curate.sh: extract zips + curate)
  |
  v
PollPipeline (poll SSM command status, loop every 60s)
  |
  v
IngestToAOSS (Lambda: bulk-index embeddings + captions + metadata to AOSS)
  |
  v
TriggerEnrichment (start tag-extraction + source-enrichment SFNs)
  |
  v
ScaleDown (TerminateInstances)
  |
  v
Done

On error at any stage -> TerminateInstances -> Fail
```

Six CDK stacks deployed in order: `idp-curate-aoss` -> `idp-curate-image` /
`idp-curate-enrichment` -> `idp-curate-pipeline` -> `idp-curate-download` ->
`idp-curate-dashboard`.

## Image Builder (Pre-baked AMI)

> ⚠️ **The curate pipeline requires a pre-baked AMI to actually run.**
> On a fresh deploy the SSM parameter `/idp/curate/pipeline-ami-id` does not yet
> point to a custom AMI, so the pipeline falls back to the **base DLAMI**.
> The stacks deploy fine on the base DLAMI, but a pipeline run will **fail at
> runtime** (`Docker image 'cosmos-curate:1.0.0' not found`) because the base
> DLAMI has no cosmos-curate image baked in.
>
> **Rule of thumb:** deploy curate freely, but only **trigger a pipeline run
> once `/idp/curate/pipeline-ami-id` points to an Image-Builder-produced AMI**
> (tagged `idp:purpose=curate-pipeline-ami`). Either build a fresh AMI (below,
> ~35-45 min) or reuse the latest existing one — point the SSM param at it and
> redeploy `idp-curate-pipeline` to refresh the launch template:
>
> ```bash
> # reuse latest prebuilt curate AMI instead of waiting for a build
> AMI=$(aws ec2 describe-images --owners self --region us-east-2 \
>   --filters 'Name=tag:idp:purpose,Values=curate-pipeline-ami' 'Name=state,Values=available' \
>   --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
> aws ssm put-parameter --name /idp/curate/pipeline-ami-id --type String \
>   --overwrite --value "$AMI" --region us-east-2
> cdk deploy idp-curate-pipeline -c region=us-east-2 -c account=<ACCOUNT_ID>
> ```

The cosmos-curate Docker image build + model download takes ~35 minutes. Without
a pre-baked AMI, every pipeline run would spend this time before any actual
curation happens. The `idp-curate-image` stack solves this by building a custom
AMI once, with everything pre-installed. Pipeline runs then boot in ~2 minutes
instead of 35+.

This is the same pattern used by production ML pipelines: separate the
environment build (slow, infrequent) from the execution (fast, frequent).

The `idp-curate-image` stack creates an EC2 Image Builder pipeline that builds
a custom AMI with the cosmos-curate Docker image, models, and pipeline scripts
pre-installed. This eliminates ~35 minutes of build overhead from each pipeline
run.

### What the AMI includes

All persistent content lives on the **EBS root volume** (NVMe instance store
does not survive AMI creation):

- Base: DLAMI PyTorch 2.6 / Ubuntu 22.04
- `cosmos-curate:1.0.0` Docker image in `/var/lib/docker` (Docker default EBS storage)
- Pipeline scripts at `/opt/curate-scripts/`

**Models are NOT in the AMI.** They are managed separately via CodeBuild → S3
(`idp-curate-models-*` bucket) and synced to NVMe at pipeline runtime (~30s).
This allows model updates without rebuilding the AMI.

At runtime, UserData mounts NVMe for pipeline data I/O (S3 sync, curate output).
Docker stays on EBS — the pre-built image is immediately available without any
load or migration step.

**Build note:** The AMI build uses a dedicated `docker-container` buildx builder
(created in the EnsureDocker step) because the DLAMI's default builder has a
known gRPC frontend crash. This is handled automatically by the Image Builder
component.

### How to trigger

The Image Builder pipeline uses manual trigger (not auto-scheduled). After
deploying the stack:

```bash
# Get the pipeline ARN
PIPELINE_ARN=$(aws cloudformation describe-stacks \
  --stack-name idp-curate-image \
  --query 'Stacks[0].Outputs[?OutputKey==`ImagePipelineArn`].OutputValue' \
  --output text)

# Start the build
aws imagebuilder start-image-pipeline-execution \
  --image-pipeline-arn "$PIPELINE_ARN"
```

### After the build completes (~45 min)

The `AmiUpdateFn` Lambda (triggered by EventBridge on Image Builder success)
automatically updates the SSM parameter `/idp/curate/pipeline-ami-id` with the
new AMI ID. No manual step required.

**Picking up a new AMI — no redeploy needed.** The pipeline launches its GPU
instance directly via `ec2:RunInstances` from the launch template's `$Latest`
version (see `LaunchInstanceFn` in `pipeline_stack.py`). At deploy time the
launch template's AMI is resolved from `/idp/curate/pipeline-ami-id`, so a
`cdk deploy` of the pipeline stack after an AMI rebuild points `$Latest` at the
new AMI and the next run uses it automatically.

> **Why no ASG?** Earlier revisions used an AutoScalingGroup +
> MixedInstancesPolicy to launch the single GPU box. CloudFormation forbids
> `$Latest`/`$Default` for an ASG launch-template version and pins a concrete
> version number at deploy time. When Image Builder baked a new AMI (new LT
> version), the ASG kept booting the *old* one — the base DLAMI with no
> `cosmos-curate` image — failing with
> `FATAL: Docker image 'cosmos-curate:1.0.0' not found`. `RunInstances`
> accepts `$Latest` natively, so dropping the ASG removed both the bug and the
> launch/scale orchestration lambdas it required. GPU capacity fallback
> (g6e.12xlarge → g6e.4xlarge → g6e.2xlarge) is preserved as a simple retry
> loop in `LaunchInstanceFn`.

To force a specific AMI at deploy time you can override explicitly:

```bash
cdk deploy idp-curate-pipeline -c curate_ami=ami-081dce51518410aa7
```

**AMI resolution:**
1. CDK context: `-c curate_ami=ami-xxx` (explicit deploy-time override)
2. SSM `/idp/curate/pipeline-ami-id` — resolved into the launch template at
   deploy time (set automatically by Image Builder); `RunInstances` uses the
   LT `$Latest` version at run time
3. Base DLAMI from AWS public SSM (fallback for first deploy, before Image
   Builder has run — `run-curate.sh` refuses to run without the baked image)

### When to rebuild

- cosmos-curate version upgrade
- Model updates (new or changed model weights)
- Base DLAMI update

### Fallback behavior

On first deploy (before Image Builder runs), the SSM param
`/idp/curate/pipeline-ami-id` defaults to the base DLAMI AMI ID. The pipeline
works normally — `run-curate.sh` detects the missing Docker image and builds it
on the fly (~35 min extra). After Image Builder runs and the SSM param is
updated with the custom AMI ID, subsequent pipeline runs skip the build.

## Deploy

Prerequisites:

- AWS account bootstrapped for target region (`cdk bootstrap aws://<account>/<region>`).
- Environment credentials set via `source scripts/setup-credentials.sh` from repo root.
- Bedrock model access granted for Claude and Nova (see **Known Limits**).
- Lambda layer built (below) — required before first `cdk deploy`.
- Before first deploy, run `./scripts/fetch-lambda-deps.sh` (auto-invoked by `deploy.sh` if layer deps are missing).

> **Independently deployable.** `curate` is the pipeline root — it has no upstream IDP
> module dependency, so `cdk deploy --all` below stands it up on its own (given the
> account-level prerequisites above). Downstream modules consume its `/idp/curate/*`
> SSM outputs.

From `modules/curate/cdk/`:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build Lambda layer (required before first deploy; build-time, not deploy-time)
cd lambdas/enrichment_layer
pip install -r requirements.txt -t python/ \
  --platform manylinux2014_aarch64 --only-binary=:all: --python-version 3.12
cd ../..

# 3. Synth to validate
cdk synth

# 4. Deploy all stacks in dependency order (single-command form)
cdk deploy --all
```

Deploy order (enforced by inter-stack SSM reads): `idp-curate-aoss` ->
`idp-curate-image` / `idp-curate-enrichment` -> `idp-curate-pipeline` ->
`idp-curate-download`. `cdk deploy --all` resolves this order automatically.

> **⚠️ AOSS Access Policy — Event-Driven Refresh:** The AOSS data access policy
> needs role ARNs from `idp-curate-pipeline`, `idp-curate-enrichment`, and other
> downstream modules. Since AOSS deploys first, these don't exist yet on first pass.
>
> **This is now handled automatically via EventBridge.** When any stack publishes
> a role ARN to SSM under `/idp/curate/*`, `/idp/ncore/*`, or `/idp/fiftyone/*`,
> an EventBridge rule fires the `AossPolicyFn` Lambda which re-resolves all SSM
> params and updates the AOSS access policy within seconds. No manual second-pass
> is required.
>
> The `deploy.sh` second-pass is retained as belt-and-suspenders redundancy.
> If deploying manually and the EventBridge rule doesn't exist yet (first-ever deploy),
> run:
>
> ```bash
> # Fallback: manual refresh after initial `cdk deploy --all`
> cdk deploy idp-curate-aoss --exclusively
> ```
>
> **Pattern:** EventBridge (SSM Parameter Store Change) → AossPolicyFn → UpdateAccessPolicy.

### Downloading Data

The download instance (`idp-curate-download`) is an always-ready EC2 that streams
NVIDIA PhysicalAI-AV data from HuggingFace directly to S3. It does NOT auto-download
on boot — you trigger downloads on-demand with a chunk range.

**From the repo root (recommended):**

```bash
# Download chunks 0 and 1 (all sensors)
./modules/curate/scripts/trigger-download.sh --chunks 0-1

# Download chunks 5-9, minimal cameras only
./modules/curate/scripts/trigger-download.sh --chunks 5-9 --sensors minimal
```

**Directly via SSM Run Command:**

```bash
# The download instance runs under an AutoScalingGroup (resilient to single-AZ
# capacity shortages), so resolve the running instance id via the ASG.
ASG_NAME=$(aws cloudformation describe-stacks \
  --stack-name idp-curate-download --region us-east-2 \
  --query 'Stacks[0].Outputs[?OutputKey==`DownloadAsgName`].OutputValue' --output text)
INSTANCE_ID=$(aws autoscaling describe-auto-scaling-groups \
  --auto-scaling-group-names "$ASG_NAME" --region us-east-2 \
  --query 'AutoScalingGroups[0].Instances[?LifecycleState==`InService`]|[0].InstanceId' --output text)

aws ssm send-command \
  --instance-ids $INSTANCE_ID \
  --document-name AWS-RunShellScript \
  --parameters '{"commands":["cd /opt/scripts && bash run-download.sh 0 1 all"]}' \
  --region us-east-2
```

**Parameters:**
- `chunk_start` — First chunk index (0-based)
- `chunk_end` — Last chunk index (inclusive)
- `sensors` — `all` (default), `minimal` (front camera only), `cameras_only`

**Monitor progress:**

```bash
# Check download log on the instance
aws ssm send-command --instance-ids $INSTANCE_ID \
  --document-name AWS-RunShellScript \
  --parameters '{"commands":["tail -20 /var/log/download-chunk0-1.log"]}' \
  --region us-east-2
```

Each chunk is ~15-20 GB (all sensors). The download instance is `m7i.xlarge` with
high network bandwidth. Downloads stream directly to S3 (no local disk required).

---

### Running the Pipeline

**Prerequisites:** Data must be downloaded to the source S3 bucket before running
the pipeline. Download is decoupled — use the Download EC2 instance (via SSM
RunCommand or by starting the instance) to pull chunks from HuggingFace. The
pipeline checks for a `markers/download-complete.json` file in the source bucket.

Start the pipeline via Step Functions execution input:

```json
{
  "chunk_start": 0,
  "chunk_end": 3,
  "sensors": "all",
  "limit": 0,
  "captioning_algorithm": "cosmos_r2",
  "embedding_algorithm": "cosmos-embed1-336p",
  "splitting_algorithm": "fixed-stride"
}
```

Via AWS CLI:

```bash
aws stepfunctions start-execution \
  --state-machine-arn $(aws ssm get-parameter --name /idp/curate/pipeline-sfn-arn --query Parameter.Value --output text) \
  --input '{"chunk_start": 0, "chunk_end": 3, "sensors": "all", "limit": 0}'
```

Parameters:
- `chunk_start` (required) — integer, first chunk to process
- `chunk_end` (required) — integer, last chunk to process (inclusive)
- `sensors` (required) — sensor subset: `"all"` for everything, `"minimal"` for front camera only
- `limit` (required) — max clips per chunk (0 = unlimited)
- `captioning_algorithm` — set automatically (default: `"cosmos_r2"`)
- `embedding_algorithm` — set automatically (default: `"cosmos-embed1-336p"`)
- `splitting_algorithm` — set automatically (default: `"fixed-stride"`)

> **Note:** All four top-level fields (`chunk_start`, `chunk_end`, `sensors`, `limit`) must be
> provided in the execution input. Algorithm fields are injected by the SFN and don't need
> to be specified unless you want to override them.

Context flags (deploy-time):

- `-c curate:instance_type=g6e.12xlarge` — GPU instance type (default: `g6e.12xlarge`).
- `-c curate:disk_size_gb=500` — EBS root volume size.
- `-c curate:ami_ssm_param=...` — override DLAMI SSM parameter.
- EC2 key pair is read from SSM `/idp/shared/key-pair-name` (shared across all EC2 modules).

## Operations Quick Reference

After deploy, the three main operations are: build AMI, download data, run pipeline.

### 1. Build the custom AMI (first time only, or after Docker image changes)

```bash
PIPELINE_ARN=$(aws ssm get-parameter --name /idp/curate/image-pipeline-arn --region us-east-2 --query 'Parameter.Value' --output text)
aws imagebuilder start-image-pipeline-execution --image-pipeline-arn "$PIPELINE_ARN" --region us-east-2
```

Takes ~35 min. Monitor: check EC2 Image Builder console or poll `idp/curate/pipeline-ami-id` SSM param.
The pipeline **will not work** until this AMI exists.

### 2. Download data from HuggingFace

```bash
cd modules/curate
./scripts/trigger-download.sh --chunks <start>-<end> --sensors all
```

Examples:
- `--chunks 0-1` — first 2 chunks (~30 GB)
- `--chunks 2-3` — chunks 2 and 3
- `--sensors minimal` — front camera only (faster, less data)

Runs on the download EC2 instance via SSM. Streams directly to S3 (no local disk). ~15-20 min per chunk.

### 3. Run the curate pipeline

```bash
aws stepfunctions start-execution \
  --state-machine-arn $(aws ssm get-parameter --name /idp/curate/pipeline-sfn-arn --region us-east-2 --query 'Parameter.Value' --output text) \
  --input '{"chunk_start":2,"chunk_end":3,"sensors":"all","limit":0}' \
  --region us-east-2
```

The SFN orchestrates: LaunchInstance (g6e via RunInstances) → RunPipeline (embeddings + captioning) → IngestToAOSS → Enrichment → TerminateInstances.

Monitor in the Step Functions console or:
```bash
aws stepfunctions describe-execution --execution-arn <arn> --region us-east-2 --query '{Status:status,Start:startDate}'
```

---

## Destroy

```bash
cdk destroy --all -c environment=production
```

Ordering constraints:

- Destroy downstream modules (`ncore`, `fiftyone`, `autolabelling`, `transfer`) **first** —
  they read `/idp/curate/aoss-*` and `/idp/curate/output-bucket` at deploy time and will
  fail redeploy if the publishers are gone.
- Empty `source-bucket` and `output-bucket` before destroy if `RemovalPolicy.RETAIN` is set
  (default).

> Warning: AOSS collection deletion is irreversible — all indexed embeddings and metadata are
> lost. Re-running the full ingest to rebuild the collection is non-trivial.

## SSM I/O Contract

All parameters under `/idp/curate/*` are published via `SSMRegistry.publish()` and consumed
via `SSMRegistry.get()` (see `shared/idp_constructs`).

### Published

| Parameter | Type | Description |
|---|---|---|
| `/idp/curate/aoss-collection-arn` | String | AOSS VECTORSEARCH collection ARN. |
| `/idp/curate/aoss-endpoint` | String | AOSS collection HTTPS endpoint. |
| `/idp/curate/aoss-index-metadata` | String | Index name for clip metadata (BM25 + structured fields). |
| `/idp/curate/aoss-index-ncore` | String | Index name for NCore conversion status records. |
| `/idp/curate/aoss-index-visual` | String | Index name for Cosmos-Embed1 768-D visual kNN embeddings. |
| `/idp/curate/output-bucket` | String | Curate pipeline output S3 bucket. |
| `/idp/curate/source-bucket` | String | PAI source dataset S3 bucket. |
| `/idp/curate/pipeline-ami-id` | String | Custom AMI ID for pipeline instances (from Image Builder). |
| `/idp/curate/image-pipeline-arn` | String | EC2 Image Builder pipeline ARN. |
| `/idp/curate/pipeline-sfn-arn` | String | Pipeline Step Functions ARN. |
| `/idp/curate/aoss-ingest-lambda-role-arn` | String | IAM role ARN for AOSS ingest Lambda (for AOSS data access policy). |
| `/idp/curate/enrichment-bucket` | String | Enrichment S3 bucket (config, prompts, lookup files). |
| `/idp/curate/source-enrichment-lambda-role-arn` | String | IAM role ARN for source enrichment Lambdas. |
| `/idp/curate/source-enrichment-query-lambda-role-arn` | String | IAM role ARN for source enrichment query Lambda. |
| `/idp/curate/source-enrichment-sfn-arn` | String | Step Functions ARN for source enrichment pipeline. |
| `/idp/curate/tag-extraction-lambda-role-arn` | String | IAM role ARN for tag extraction Lambdas (Bedrock invoker). |
| `/idp/curate/tag-extraction-sfn-arn` | String | Step Functions ARN for tag extraction pipeline. |

### Consumed

All consumed params are **intra-module cross-stack reads** (self-reads) — not external
dependencies. They exist because curate is composed of 6 stacks that share state via SSM.

| Parameter | Type | Publisher | Description |
|---|---|---|---|
| `/idp/curate/aoss-endpoint` | String | curate (AossStack) | Read by Pipeline / Enrichment stacks to configure AOSS clients. |
| `/idp/curate/output-bucket` | String | curate (AossStack) | Read by Pipeline / Enrichment / Download stacks for pipeline output. |
| `/idp/curate/source-bucket` | String | curate (AossStack) | Read by Pipeline / Enrichment / Download stacks for source data. |
| `/idp/curate/pipeline-ami-id` | String | curate (ImageStack) | Read by Pipeline stack for custom AMI; falls back to DLAMI if pending. |
| `/idp/curate/source-enrichment-sfn-arn` | String | curate (EnrichmentStack) | Read by Pipeline stack to trigger enrichment after curation. |
| `/idp/curate/tag-extraction-sfn-arn` | String | curate (EnrichmentStack) | Read by Pipeline stack to trigger tag extraction after curation. |
| `/idp/shared/key-pair-name` | String | shared | EC2 key pair for SSH access to pipeline instance. |

## Smoke Test

Minimum verification after deploy. Run from repo root unless stated otherwise.

```bash
# 1. Verify all stacks are healthy
for STACK in idp-curate-aoss idp-curate-image idp-curate-pipeline idp-curate-enrichment idp-curate-download; do
  aws cloudformation describe-stacks --stack-name "$STACK" \
    --query 'Stacks[0].StackStatus' --output text
done

# 2. Verify SSM params are populated
aws ssm get-parameters-by-path --path /idp/curate/ \
  --query 'Parameters[*].[Name]' --output table

# 3. AOSS collection health check
export AOSS_ENDPOINT=$(aws ssm get-parameter --name /idp/curate/aoss-endpoint \
  --query 'Parameter.Value' --output text)

python3 - <<'PY'
import os, boto3, requests
from requests_aws4auth import AWS4Auth
ep = os.environ["AOSS_ENDPOINT"]
s = boto3.Session()
c = s.get_credentials().get_frozen_credentials()
auth = AWS4Auth(c.access_key, c.secret_key, boto3.session.Session().region_name, "aoss", session_token=c.token)
r = requests.get(f"{ep}/_cat/indices", auth=auth, timeout=10)
print(r.status_code, r.text[:500])
PY
# Expected: HTTP 200 and the three indexes (av-clips-visual, av-clips-metadata,
# ncore-conversions) listed.

# 4. Verify no pipeline GPU instance is running when idle (launched on-demand)
aws ec2 describe-instances \
  --filters 'Name=tag:Name,Values=idp-curate-pipeline' 'Name=instance-state-name,Values=running' \
  --query 'Reservations[].Instances[].InstanceId' --output text
# Expected: empty (instances exist only during a pipeline run)
```

## Cost Envelope

Steady-state (module idle, pipeline not running):

- AOSS collection: **~$0.24/hour = ~$5.70/day FIXED** (AOSS is always-on; no scale-to-zero).
- Pipeline GPU: **$0/day** when idle (instances are launched on-demand per run and terminated at the end).
- Download EC2: **$0/day** when not running (ASG / on-demand instance stopped between runs).
- Lambdas / Step Functions: **$0/day** (per-invoke / per-transition billing).
- S3 buckets: storage-only — variable with ingested clip volume (Standard-tier rates).

Per-run (typical curation job):

- Pipeline GPU instance: `g6e.12xlarge` (4x L40S) ~$7-$10/hour on-demand; scales to zero
  automatically after pipeline completes.
- Download EC2 (`m7i.xlarge`): ~$0.20/hour, runs for the duration of the HuggingFace -> S3
  pull.
- Bedrock Claude / Nova invocations: per-token billing; negligible at smoke-test scale,
  material at full-corpus extraction scale.

**Rough total:** **~$5.70/day idle floor** (AOSS always-on); **+~$7-$10/hour per active
curate job** (scale-to-zero when idle). All estimates on-demand pricing; subject to AWS
list-price changes.

## Known Limits

- **Region:** parameterized (currently deployed in us-east-2). No multi-region support.
- **GPU quota:** `g6e.12xlarge` (4x L40S) EC2 on-demand quota — confirm sufficient on
  target account before first run.
- **Bedrock model access:** Claude and Nova model access must be granted in the target
  account before first tag-extraction run; otherwise enrichment Step Functions
  fail with `AccessDeniedException`. Request via the Bedrock console.
- **AOSS always-on:** Collection cannot be paused or scaled to zero — ~$5.70/day floor
  cost is unavoidable for as long as the stack exists.
- **Lambda layer build-time dependency:** `lambdas/enrichment_layer` must be built with
  `pip install -r requirements.txt -t python/ --platform manylinux2014_aarch64` **before**
  `cdk deploy`; it is not synthesized at deploy time. Missing layer manifests cause
  `EnrichmentStack` synth to fail.
- **Bucket retention:** `source-bucket` and `output-bucket` default to
  `RemovalPolicy.RETAIN` — data persists after `cdk destroy` and buckets must be emptied
  manually before re-destroy.
- **Bucket naming:** All S3 buckets follow `idp-{module}-{purpose}-{account}-{region}`. See [ADR-001](../../docs/adr/ADR-001-bucket-naming.md).
- **Pipeline duration:** With a custom AMI, the pipeline runs in ~1-2 hours depending on
  chunk count and clip volume. Without a custom AMI (DLAMI fallback), add ~35 minutes for
  Docker image build + model download. The SSM RunCommand timeout is set to 2 hours; the
  SFN timeout is 6 hours.
- **Image Builder:** AMI build takes ~45 minutes. The pipeline is manual-trigger only.
- **Upstream dependency:** None — curate is the root of the IDP pipeline.

## Embedding Serialization Format

Cosmos-Embed1 768-D visual embeddings are produced by cosmos-curate as pickled NumPy arrays
(`.pickle`). Before upload, `run-curate.sh` (step 5b4) converts them to standard NumPy `.npy`
files (`np.save`) so that downstream consumers never deserialize pickle from S3. The conversion
is **fail-loud**: if any `.pickle` remains unconverted, the pipeline aborts rather than
uploading data the ingest step can't read. The AOSS ingest Lambda then reads embeddings with
`np.load(..., allow_pickle=False)` to prevent arbitrary code execution from untrusted data
(per ARCC BSC12). If you add a new embedding producer, ensure the final artifact in the output
bucket is standard NumPy `.npy` — pickle-serialized embeddings are not read by the ingest Lambda.

# fiftyone — Visualization & Annotation Orchestration Hub

## Purpose

FiftyOne is the IDP **orchestration hub**: a GPU workstation for interactive dataset exploration
plus a Step Functions pipeline for video annotation rendering. It consumes outputs from `curate`
(AOSS indexes for search) and `ncore` (converted clips), and — via the `av-search` FiftyOne
plugin — dispatches work to downstream Step Functions (`idp-ncore-*`, `idp-nurec-*`,
`idp-fiftyone-annotation-*`) at runtime. Because it is the operator's entry point into the pipeline,
fiftyone is deployed **last** among non-alpasim modules.

### Stacks

| Stack id | Class | Role |
|---|---|---|
| `idp-fiftyone` | `WorkstationStack` | GPU EC2 (`g6e.4xlarge`, L40S) + ASG + module-owned input/output S3 buckets. |
| `idp-fiftyone-annotation` | `AnnotationStack` | Lambda + Step Functions for video annotation rendering. |
| `idp-fiftyone-dashboard` | `DashboardStack` | CloudWatch dashboard for workstation and annotation metrics. |

## Architecture

```
curate (AOSS indexes) ──→ dataset search queries
ncore (output-bucket)  ──→ CRR → fiftyone input-bucket
      ↓
┌──────────────────────────────────────────────────────────┐
│  WorkstationStack (idp-fiftyone)                         │
│  g6e.4xlarge (L40S) + ASG                                │
│  FiftyOne app + av-search plugin                         │
│  Interactive dataset exploration / curation               │
└──────────────────────────────────────────────────────────┘
      ↓ dispatches to
┌──────────────────────────────────────────────────────────┐
│  AnnotationStack (idp-fiftyone-annotation)               │
│  Lambda + Step Functions                                 │
│  Video annotation rendering pipeline                     │
└──────────────────────────────────────────────────────────┘
      ↓
S3 output-bucket (annotated clips + rendered overlays)
```

Two stacks: deploy `idp-fiftyone` first, then `idp-fiftyone-annotation`.

## SSM Prerequisites

Most of these must exist **before** the first `cdk deploy` (the CDK app reads them at
synth/deploy time or the workstation bootstrap fetches them at boot). The one exception
is `/idp/fiftyone/dcv-password`, which is **auto-generated on first boot** if absent —
pre-seed it only if you want a specific password.

| Parameter | Type | How to create | Purpose |
|---|---|---|---|
| `/idp/shared/key-pair-name` | String | Published by `alpasim` or operator bootstrap | EC2 key pair name for SSH |
| `/idp/shared/ssh-private-key` | SecureString | See below | SSH key backup for disaster recovery |
| `/idp/credentials/hf-token` | SecureString | See below | HuggingFace token for model downloads |
| `/idp/fiftyone/dcv-password` | SecureString | Auto-generated on first boot (or pre-seed) | DCV desktop + CVAT login password. **Auto-generated on first boot if absent** — `install_dcv.sh` creates a strong 24-char SecureString (the instance role has `ssm:PutParameter` on this path); CVAT reuses the same value. Pre-seed it only if you want a specific password. |

**Create the SecureString params (run once per region):**

```bash
REGION=us-east-2

# DCV password — OPTIONAL: auto-generated on first boot if omitted. Seed it only
# to choose your own (24-char alphanumeric recommended).
aws ssm put-parameter \
  --name /idp/fiftyone/dcv-password \
  --value "$(openssl rand -base64 24 | tr -dc 'A-Za-z0-9' | head -c 24)" \
  --type SecureString --region $REGION

# HuggingFace token
aws ssm put-parameter \
  --name /idp/credentials/hf-token \
  --value '<your-hf-token>' \
  --type SecureString --region $REGION

# SSH private key backup (for disaster recovery of the EC2 key pair)
aws ssm put-parameter \
  --name /idp/shared/ssh-private-key \
  --value "$(cat ~/.ssh/<your-key-pair>.pem)" \
  --type SecureString --region $REGION
```

**Restore SSH key from SSM:**

```bash
aws ssm get-parameter \
  --name /idp/shared/ssh-private-key --with-decryption \
  --query Parameter.Value --output text --region us-east-2 \
  > ~/.ssh/<your-key-pair>.pem && chmod 600 ~/.ssh/<your-key-pair>.pem
```

## Deploy

Prerequisites:

- AWS account bootstrapped for target region (`cdk bootstrap aws://<account>/<region>`).
- Environment credentials set via `source scripts/setup-credentials.sh` from repo root.
- SSM prerequisites above are populated.
- Upstream modules deployed first (see **SSM I/O Contract → Consumed**):
    - `curate` — publishes `/idp/curate/aoss-*` and `/idp/curate/output-bucket`.
    - `ncore` — publishes `/idp/ncore/output-bucket` and `/idp/ncore/replication-role-arn`.
- GPU vCPU quota `L-DB2E81BA` (EC2 G/VT vCPU) sufficient for `g6e.4xlarge` (16 vCPU).

AMI and key pair are auto-resolved from SSM at deploy time:

- **AMI**: resolved via DLAMI SSM public parameter (default: PyTorch 2.6 / Ubuntu 22.04). Override with `-c ami_ssm_param=<SSM_PATH>`.
- **Key pair**: read from `/idp/shared/key-pair-name` via `SSMRegistry` (published by `alpasim` or operator bootstrap).

> **Region context is REQUIRED.** The CDK app requires explicit region context. Pass via
> us-east-2. Without `-c region=... -c account=...`, CDK cannot resolve SSM params and deploy
> fails with `Unable to fetch parameters`.

Replace `<ACCOUNT_ID>` with your AWS account ID (`aws sts get-caller-identity --query Account --output text`).

From `modules/fiftyone/cdk/`:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Synth to validate
cdk synth -c region=us-east-2 -c account=<ACCOUNT_ID>

# 3. Deploy all stacks (workstation first, then annotation, then dashboard)
cdk deploy idp-fiftyone -c environment=production -c region=us-east-2 -c account=<ACCOUNT_ID>
cdk deploy idp-fiftyone-annotation -c environment=production -c region=us-east-2 -c account=<ACCOUNT_ID>
cdk deploy idp-fiftyone-dashboard -c environment=production -c region=us-east-2 -c account=<ACCOUNT_ID>
```

Deploy ordering within the module: `idp-fiftyone` publishes `/idp/fiftyone/output-bucket`, which
`idp-fiftyone-annotation` self-reads. Deploy the workstation stack first.

## Destroy

```bash
# Destroy in reverse order
cdk destroy idp-fiftyone-dashboard -c environment=production -c region=us-east-2 -c account=<ACCOUNT_ID>
cdk destroy idp-fiftyone-annotation -c environment=production -c region=us-east-2 -c account=<ACCOUNT_ID>
cdk destroy idp-fiftyone -c environment=production -c region=us-east-2 -c account=<ACCOUNT_ID>
```

> The `/idp/fiftyone/input-bucket` is `versioned=True` (CRR destination for ncore replication).
> `RemovalPolicy.RETAIN` applies by default — buckets persist after `cdk destroy`. Empty and
> delete them manually if a clean teardown is required.

## Services & Access

The workstation runs three services. ASG defaults to `desired=0` — scale up before connecting.

| Service | Port | Systemd / Process | Access |
|---|---|---|---|
| FiftyOne | 5151 (local) | `fiftyone.service` | Browser **inside the DCV desktop**: `http://localhost:5151`. Not exposed on the SG. |
| DCV | 8443 | `dcvserver.service` (session: `fiftyone-session`) | `https://<IP>:8443` — the **sole browser entry point**. username: `ubuntu`, password from `/idp/fiftyone/dcv-password` |
| CVAT | 8181 (local) | Docker Compose (`/opt/cvat/`) | Browser inside the DCV desktop: `http://localhost:8181` (or SSH tunnel `-L 8181:localhost:8181`) |
| Cosmos-Embed1 | — | Pre-cached on GPU | Model at `/opt/dlami/nvme/hf-cache`, `HF_TOKEN` fetched via SSM decrypt at boot |

**Security group rules:**

- Gateway IP (`<YOUR_IP>/32`) always has SSH access (port 22).
- For the desktop, pass `-c allowed_cidrs='["YOUR_IP/32"]'` at deploy time — this opens **DCV (8443/HTTPS)** and SSH.
- **Only ports 22 and 8443 are opened.** All application HTTP ports (FiftyOne 5151, media
  proxy 5152, CVAT 8181) are bound to `127.0.0.1` and are **never** reachable from the network.
  A fail-fast guard in `install_cvat.sh` aborts the bootstrap if any CVAT container port
  is not loopback-scoped, so CVAT can never silently fall back to a `0.0.0.0` bind.
  You reach them from a browser running inside the DCV desktop session, or optionally via an
  SSH tunnel. This removes all plaintext-HTTP exposure: the only network-facing app protocol
  is DCV over TLS on 8443.

**Bind host configuration (`IDP_BIND_HOST`):**

All workstation network services (FiftyOne, media proxy, viewer) bind to **`127.0.0.1`** and
**must stay that way** — the security posture depends on it. They are accessed from the browser
inside the DCV desktop (recommended) or via an SSH tunnel.

> ⚠️ Do **not** set `IDP_BIND_HOST=0.0.0.0`. The SG no longer opens 5151/8181, so binding to
> all interfaces would only re-expose plaintext HTTP without any way to reach it — and defeats
> the DCV-only design. The variable exists for local debugging on the box only.

| Value | When to use |
|---|---|
| `127.0.0.1` (default, required) | DCV desktop or SSH tunnel — the only supported patterns |

**Access pattern — DCV desktop (recommended):**

1. Deploy with `-c allowed_cidrs='["YOUR_IP/32"]'`.
2. Open `https://<IP>:8443` in your browser, log in as `ubuntu` with the `/idp/fiftyone/dcv-password` value.
3. Inside the desktop, open Chrome to `http://localhost:5151` (FiftyOne) or `http://localhost:8181` (CVAT).

**Optional — SSH tunnel** (when you prefer a local browser over the DCV desktop):

```bash
# Tunnel the local-only app ports over SSH (DCV is already HTTPS on 8443)
ssh -i ~/.ssh/<your-key-pair>.pem -L 5151:localhost:5151 -L 8181:localhost:8181 ubuntu@<IP>
```

## Re-import Clips (Data Refresh)

FiftyOne uses an **incremental** import strategy by default: `import_clips.py` scrolls ALL
documents from AOSS, compares against the existing dataset, and only adds new clips (never
deletes existing samples). A systemd timer (`fiftyone-import.timer`) runs this every **30 minutes**
automatically — new clips appear silently without interrupting active users.

For a full clean rebuild (delete + recreate), use the `--full` flag:

```bash
ssh fiftyone 'cd /opt/fiftyone/app && /opt/fiftyone/venv/bin/python import_clips.py --full'
```

**When to re-run manually:**
- After curate pipeline processes new chunks (auto-import picks this up within 30 min)
- After enrichment adds/updates tags (re-run with `--full` to pick up field changes)
- After any AOSS reindex (use `--full`)

The script reads AOSS endpoint and index names from environment variables set in
`/etc/environment` during bootstrap. No arguments needed for incremental mode.

**First boot:** `bootstrap.sh` runs the import automatically with a retry loop (10 attempts,
60s apart) to handle AOSS data access policy propagation delay.

> The AOSS endpoint stored in SSM is a full URL (`https://...`). Both `server.py` and
> `import_clips.py` strip the scheme — `opensearchpy` expects just the hostname. Any new AOSS
> consumer must do the same.

## SSM I/O Contract

All parameters under `/idp/fiftyone/*` are published via `SSMRegistry.publish()` and consumed via
`SSMRegistry.get()` (see `shared/idp_constructs`).

### Published

| Parameter | Type | Description |
|---|---|---|
| `/idp/fiftyone/annotation-sfn-arn` | String | ARN of the annotation Step Functions state machine (invoked by `av-search` plugin). |
| `/idp/fiftyone/input-bucket` | String | S3 bucket name for workstation inputs; CRR destination from `ncore` output. |
| `/idp/fiftyone/output-bucket` | String | S3 bucket name for workstation/annotation outputs. Self-read by `idp-fiftyone-annotation`. |
| `/idp/fiftyone/instance-role-arn` | String | ARN of the workstation EC2 instance role (for cross-stack IAM grants). |
| `/idp/fiftyone/workstation-asg-name` | String | AutoScalingGroup name for the workstation — used by the Scale Up / Scale Down operator commands. |

### Consumed

| Parameter | Type | Publisher | Description |
|---|---|---|---|
| `/idp/curate/aoss-collection-arn` | String | curate | AOSS collection ARN — grants workstation IAM role AOSS data access. |
| `/idp/curate/aoss-endpoint` | String | curate | AOSS HTTPS endpoint used by workstation for dataset search queries. |
| `/idp/curate/output-bucket` | String | curate | Curated clip bucket read by workstation for dataset import. |
| `/idp/curate/source-bucket` | String | curate | PAI dataset source bucket — workstation has S3 read access. |
| `/idp/fiftyone/output-bucket` | String | fiftyone | Self-read by `idp-fiftyone-annotation` to wire outputs. |
| `/idp/ncore/input-bucket` | String | ncore | NCore input bucket — workstation has S3 read access. |
| `/idp/ncore/output-bucket` | String | ncore | NCore V4 converted clip bucket; replication source into `/idp/fiftyone/input-bucket`. |
| `/idp/ncore/replication-role-arn` | String | ncore | IAM role ARN authorized to replicate into the fiftyone input bucket. |

Runtime SSM reads (not deploy-time): the `av-search` FiftyOne plugin calls
`boto3.client('ssm').get_parameter(...)` at invocation time for `/idp/autolabelling/endpoint`
(runtime-published by the autolabelling serving EC2) and other downstream SFN ARNs.

`HF_TOKEN` is fetched at boot via SSM decrypt (`/idp/credentials/hf-token`). The CDK UserData
runs `aws ssm get-parameter --with-decryption` — the token is NOT inlined in UserData. The IAM
role has `ssm:GetParameter` on `/idp/*`.

## Smoke Test

Unattended smoke checks — AWS-CLI only, ≤30 s, zero operator input. Dual-stack module
(workstation GPU + annotation SFN). Runs automatically from `./deploy.sh smoke fiftyone`.

```bash
set -euo pipefail; R=${IDP_REGION:-us-east-2}
for s in idp-fiftyone idp-fiftyone-annotation; do
  aws cloudformation describe-stacks --stack-name "$s" --region $R \
    --query 'Stacks[0].StackStatus' --output text | grep -qE '^(CREATE|UPDATE)_COMPLETE$'
done
c=$(aws ssm get-parameters-by-path --path /idp/fiftyone/ --recursive --region $R \
  --query 'length(Parameters)' --output text); [[ "$c" -ge 3 ]]
sfn=$(aws ssm get-parameter --name /idp/fiftyone/annotation-sfn-arn --region $R \
  --query 'Parameter.Value' --output text); [[ "$sfn" == arn:aws:states:${R}:* ]]
aws stepfunctions describe-state-machine --state-machine-arn "$sfn" --region $R \
  --query 'status' --output text | grep -qx ACTIVE
for b in input-bucket output-bucket; do
  bk=$(aws ssm get-parameter --name /idp/fiftyone/$b --region $R --query 'Parameter.Value' --output text)
  aws s3api head-bucket --bucket "$bk" --region $R
done
# Upstream curate AOSS endpoint resolvability (not a live probe).
aws ssm get-parameter --name /idp/curate/aoss-endpoint --region $R \
  --query 'Parameter.Value' --output text >/dev/null
```

What this asserts:

- Both `idp-fiftyone` and `idp-fiftyone-annotation` stacks reached terminal success
  (`CREATE_COMPLETE` or `UPDATE_COMPLETE`).
- At least 3 SSM parameters exist under `/idp/fiftyone/`.
- `/idp/fiftyone/annotation-sfn-arn` value has the `arn:aws:states:<region>:` prefix and the
  annotation state machine reports `ACTIVE`.
- Both module-owned S3 buckets (input + output) exist and are accessible.
- Upstream `/idp/curate/aoss-endpoint` parameter resolves (within-module pre-flight only).

What this does NOT do: no workstation SSH, no AOSS live probe (that's curate's smoke), no
annotation SFN `start-execution`, no `av-search` plugin invocation — all deferred to end-to-end validation
runbooks.

## Scale Up / Scale Down

The workstation ASG defaults to `desired=0` (no idle GPU spend). Scale up when needed:

```bash
# Scale up
aws autoscaling set-desired-capacity \
  --auto-scaling-group-name $(aws ssm get-parameter --name /idp/fiftyone/workstation-asg-name --query Parameter.Value --output text --region us-east-2) \
  --desired-capacity 1 --region us-east-2

# Scale down: same but --desired-capacity 0
aws autoscaling set-desired-capacity \
  --auto-scaling-group-name $(aws ssm get-parameter --name /idp/fiftyone/workstation-asg-name --query Parameter.Value --output text --region us-east-2) \
  --desired-capacity 0 --region us-east-2
```

## SSH Access

```bash
ssh -i ~/.ssh/<your-key-pair>.pem ubuntu@<public-ip>

# Get IP:
aws ec2 describe-instances \
  --filters Name=tag:Name,Values=fiftyone-dev Name=instance-state-name,Values=running \
  --query 'Reservations[].Instances[].PublicIpAddress' --output text --region us-east-2
```

## Troubleshooting

### WebGL unavailable in CVAT 3D viewer

WebGL requires a real Xorg server with NVIDIA GLX. The bootstrap sets this up via:
- LightDM (display manager) starts Xorg on `:0` with NVIDIA driver
- XFCE autologin for ubuntu user
- DCV **console session** attaches to that Xorg display
- Chrome 146 (pinned — 148+ broke WebGL)

If WebGL shows "Unavailable" in `chrome://gpu`:
1. Check LightDM is running: `systemctl status lightdm`
2. Check Xorg is on `:0`: `ps aux | grep Xorg`
3. Verify DCV session is console type: `dcv list-sessions` (should show `type:console`)
4. If LightDM failed: `echo /usr/sbin/lightdm > /etc/X11/default-display-manager && systemctl restart lightdm`

### Check services

```bash
# Bootstrap log (full provisioning output)
ssh ... 'cat /var/log/fiftyone-bootstrap.log'

# UserData log
ssh ... 'cat /var/log/fiftyone-userdata.log'

# FiftyOne service
ssh ... 'sudo systemctl status fiftyone.service'

# DCV service + session
ssh ... 'sudo systemctl status dcvserver.service'
ssh ... 'dcv list-sessions'

# CVAT (Docker Compose)
ssh ... 'cd /opt/cvat && docker compose ps'
```

### dpkg lock / unattended-upgrades

The Deep Learning AMI runs `unattended-upgrades` at boot, which grabs the dpkg lock for 5+
minutes. The `bootstrap.sh` script disables it before any `apt` operations. If you see
`E: Could not get lock /var/lib/dpkg/lock-frontend`, wait for unattended-upgrades to finish or
kill it:

```bash
sudo systemctl stop unattended-upgrades
sudo killall -9 unattended-upgrades 2>/dev/null || true
```

### AOSS 403 / propagation delay

After initial stack creation, the AOSS data access policy (`fiftyone-workstation-access`) can
take 2–5 minutes to propagate. During this window, `_search` calls return 403. Wait and retry —
or re-run the import (see **Re-import Clips**).

The data access policy requires **full CRUD** permissions (not just read). A read-only subset
(`DescribeCollectionItems`, `DescribeIndex`, `ReadDocument`) returns 403 on `_search`. This is
a known AOSS quirk — the CDK creates `fiftyone-workstation-access` with full CRUD matching the
`ncore` pattern.

### OPENSEARCH_ENDPOINT format

SSM stores the full URL (`https://...`) but `opensearchpy` expects just the hostname. Both
`server.py` and `import_clips.py` strip the scheme. If adding a new AOSS consumer, ensure it
does the same: `endpoint.replace('https://', '')`.

## Cost Envelope

Steady-state (module idle, workstation stopped, pipeline not running):

- Annotation Step Functions + Fargate tasks: **$0/day** (per-execution billing; no capacity reserved).
- Workstation EC2 (`g6e.4xlarge`): **$0/day** only if the ASG is scaled to 0 — see **Known Limits**.
- S3 buckets (input/output): storage-only; variable with retained clip/annotation volume.

Per-run (workstation running):

- `g6e.4xlarge` on-demand: **~$4/hour** (us-east-2 list price; 1x L40S, 16 vCPU, 128 GB RAM).
- Annotation Fargate task per clip: negligible (seconds–minutes of 2–4 vCPU / 8–16 GB).
- Step Functions state transitions: negligible (<$0.01/run).

**Rough total:** ~$0/day idle **IF workstation ASG is scaled to 0**, else ~$96/day running
24x7. Annotation pipeline ~$0/day idle regardless. All estimates us-east-2 on-demand pricing;
subject to AWS list-price changes.

## Known Limits

- **Region-portable:** The module deploys to any region via `-c region=<region>`. IDP infra is
  currently in **us-east-2**. All `cdk` commands must include `-c region=us-east-2 -c account=<ACCOUNT_ID>`.
- **AOSS full CRUD required:** AOSS data access policy must grant full CRUD (not read-only) for
  `_search` to work. See Troubleshooting → AOSS 403.
- **Quota:** EC2 G/VT On-Demand vCPU — `L-DB2E81BA` (applies to `g6e` workstation). See root
  `README.md` Prerequisites Tier 1 for required quota values.
- **Deploy order:** fiftyone is the **orchestration hub** and deploys **last** among non-alpasim
  modules. Requires `curate` (AOSS indexes + output bucket) and `ncore` (output bucket +
  replication role) to be fully deployed with SSM params populated first.
- **Workstation does not auto-scale to 0:** the ASG does not automatically scale down when idle.
  If the workstation is left running, cost accrues at ~$4/hour continuously. Operators must
  manually stop the instance (or set ASG `desired=0`) to reach the $0/day idle envelope.
- **Input bucket replication:** `/idp/fiftyone/input-bucket` is `versioned=True` as a prerequisite
  for CRR from ncore; disabling versioning will break the replication contract.
- **Bucket retention:** `RemovalPolicy.RETAIN` on input/output buckets — data persists after
  `cdk destroy`. Manual cleanup required for a clean teardown.

# IDP — Deploy to a Fresh AWS Account

Last updated: 2026-05-26 · Tested on: us-east-2

---

## 1. TL;DR

This runbook stands up the entire IDP platform from scratch in a new AWS account. Budget 2–4 hours (most of that is waiting for GPU quota approval and model weight upload). When done you have 19 CloudFormation stacks across 7 modules deployed, all SSM cross-module wiring in place, and 2 interactive workstations reachable (fiftyone and alpasim, both via a NICE DCV desktop over HTTPS/8443). The 5 pipeline modules (curate, ncore, nurec, autolabelling, transfer) are triggered on-demand via Step Functions.

---

## 2. Prerequisites

Complete these before touching the repo.

- [ ] AWS account with admin credentials configured locally
  ```bash
  aws sts get-caller-identity   # must succeed
  ```
- [ ] Region: **us-east-2** (or any region with the required GPU instance types and service quotas)
- [ ] AWS CDK v2 installed
  ```bash
  npm i -g aws-cdk
  cdk --version   # 2.x required
  ```
- [ ] Python 3.10+
- [ ] `jq`, `git`, `docker` (docker needed for Lambda layer builds)
- [ ] Git LFS (if autolabelling model weights are tracked via LFS)
- [ ] **GPU quota increase** — submit early, approval takes 24–72 hours:
  ```bash
  aws service-quotas request-service-quota-increase \
    --service-code ec2 \
    --quota-code L-DB2E81BA \
    --desired-value 96 \
    --region us-east-2
  ```
  Or via console: `https://us-east-2.console.aws.amazon.com/servicequotas/home/services/ec2/quotas/L-DB2E81BA`
  This covers G/VT vCPUs for alpasim (g6e.12xlarge) and nurec GPU instances. Without it, alpasim deploy auto-skips (exit 10) — the rest of the platform still deploys.
- [ ] **Hugging Face token** — used by curate and nurec. Get one at https://huggingface.co/settings/tokens
- [ ] **NVIDIA NGC API key** — used by nurec for container pulls. Get one at https://ngc.nvidia.com/setup/api-key

---

## 3. One-Time Bootstrap

Run these steps in order from the repo root.

### 3.1 Clone and install shared constructs

```bash
git clone <REPO_URL> && cd idp
pip install -e shared/idp_constructs
```

### 3.2 Bootstrap CDK

```bash
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
cdk bootstrap aws://${ACCOUNT_ID}/us-east-2
```

### 3.3 Create EC2 key pair

```bash
aws ec2 create-key-pair \
  --key-name <your-key-pair> \
  --region us-east-2 \
  --query KeyMaterial \
  --output text > ~/.ssh/<your-key-pair>.pem
chmod 600 ~/.ssh/<your-key-pair>.pem
```

Skip if `<your-key-pair>` already exists: `aws ec2 describe-key-pairs --key-names <your-key-pair> --region us-east-2`

### 3.4 Seed credentials

```bash
./scripts/setup-credentials.sh \
  --hf-token <YOUR_HF_TOKEN> \
  --ngc-api-key <YOUR_NGC_API_KEY> \
  --key-name <your-key-pair> \
  --account-id "$(aws sts get-caller-identity --query Account --output text)" \
  --user-ip <YOUR_PUBLIC_IP>/32
```

This creates all required credential resources in one shot:

| # | Resource | Type | Service | Used by |
|---|----------|------|---------|---------|
| 1 | `/idp/shared/region` | String | SSM Parameter Store | all modules |
| 2 | `/idp/shared/account-id` | String | SSM Parameter Store | all modules |
| 3 | `/idp/shared/key-pair-name` | String | SSM Parameter Store | alpasim, fiftyone |
| 4 | `/idp/shared/user-ip` | String | SSM Parameter Store | alpasim, fiftyone, autolabelling, curate (SG ingress) |
| 5 | `/idp/credentials/hf-token` | SecureString | SSM Parameter Store | curate (canonical) |
| 6 | `/idp/credentials/ngc-api-key` | SecureString | SSM Parameter Store | shared ref (canonical) |
| 7 | `/idp/nurec/hf-token` | SecureString | SSM Parameter Store | DEPRECATED alias of `/idp/credentials/hf-token` — retained for backward compat |
| 8 | `/idp/nurec/ngc-api-key` | SecureString | SSM Parameter Store | DEPRECATED alias of `/idp/credentials/ngc-api-key` — retained for backward compat |
| 9 | `/idp/credentials/ngc-pull-secret` | JSON secret | Secrets Manager | nurec ECS pulls |
| 10 | `/idp/fiftyone/dcv-password` | SecureString | SSM Parameter Store | fiftyone DCV desktop + CVAT login — seeded by this script, but **auto-generated on first boot if absent** (the workstation self-heals it; no fail-fast) |

The Secrets Manager secret stores `{"username":"$oauthtoken","password":"<NGC_API_KEY>"}` for NGC container registry auth.

> **Note:** The `/idp/nurec/*` credential paths are **deprecated aliases** of the canonical `/idp/credentials/*` paths, retained only for backward compatibility. New modules and consumers should read from `/idp/credentials/hf-token` and `/idp/credentials/ngc-api-key`.

Flags: `--overwrite` to update existing values, `--dry-run` to preview. See `scripts/setup-credentials.sh` for full usage.

### 3.5 Stage autolabelling model weights

Place model files into `modules/autolabelling/cdk/assets/models/v3-best-model/` before deploying autolabelling. Required files: `.pth` (weights), `.yaml` (config), and 2× `.py` (model definition).

```bash
# Option A: Git LFS
git lfs pull

# Option B: S3 sync
aws s3 sync s3://<SOURCE_BUCKET>/v3-best-model/ \
  modules/autolabelling/cdk/assets/models/v3-best-model/
```

> **Warning:** The autolabelling stack deploys successfully with an empty models directory, but serving instances will fail health checks at runtime because no model can be loaded.

### 3.6 Fetch Lambda layer dependencies

```bash
./scripts/fetch-lambda-deps.sh
```

Installs pinned Python packages (opensearch-py, requests-aws4auth) into the curate Lambda layer directory. Auto-invoked by `deploy.sh` if missing, but can be run standalone. Use `--force` to wipe and reinstall.

---

## 4. Deploy

```bash
./deploy.sh deploy --all
```

This deploys all 7 modules in canonical order. The order is load-bearing — each module publishes SSM parameters that downstream modules consume at deploy time.

| Order | Module | Stacks | Publishes (SSM) | Consumes (SSM) |
|-------|--------|--------|-----------------|----------------|
| 1 | curate | 6 stacks (`idp-curate-aoss`, `-image`, `-pipeline`, `-enrichment`, `-download`, `-dashboard`) | `/idp/curate/output-bucket`, AOSS endpoints, indexes | — |
| 2 | ncore | `idp-ncore` | `/idp/ncore/output-bucket`, `state-machine-arn`, role ARNs | `/idp/curate/aoss-*` (4 params) |
| 3 | nurec | `idp-nurec-pipeline` | `/idp/nurec/state-machine-arn`, `output-bucket`, `cluster-name` | — |
| 4 | autolabelling | `idp-autolabelling-serving`, `-training` | bucket params | `/idp/ncore/output-bucket` |
| 5 | transfer | `idp-transfer` | `state-machine-arn`, bucket params | — (own input bucket; FiftyOne stages at runtime) |
| 6 | alpasim | `idp-alpasim` | ASG name, `output-bucket` | — |
| 7 | fiftyone | `idp-fiftyone`, `-annotation` | `annotation-sfn-arn`, `workstation-asg-name` | `/idp/curate/*` (buckets + AOSS), `/idp/ncore/*` (buckets + SFN), `/idp/nurec/*` (input + SFN), `/idp/transfer/*` (input + SFN) |

**alpasim quota gate:** If GPU quota `L-DB2E81BA` is not yet approved, alpasim auto-skips with exit code 10. This is intentional and non-fatal — the `--all` loop continues with the remaining modules. Once quota is approved:

```bash
IDP_ALLOW_ALPASIM=1 ./deploy.sh deploy alpasim
```

**Per-module deploy** (if needed):

```bash
./deploy.sh deploy <module>   # e.g., ./deploy.sh deploy nurec
```

---

## 5. Smoke Tests

```bash
./deploy.sh smoke --all
```

Each module has an unattended smoke script under `tests/smoke/modules/<module>.sh`. All are AWS-CLI-only, ≤30 seconds, no operator input.

| Module | Checks |
|--------|--------|
| curate | 6 stacks healthy, 12 SSM params under `/idp/curate/` |
| ncore | Stack healthy, 6 SSM params, state machine ACTIVE, IAM roles exist |
| nurec | Stack healthy, 5 SSM params, state machine ACTIVE, ECS cluster exists |
| autolabelling | Both stacks healthy, 4 SSM params, S3 buckets exist |
| transfer | Stack healthy, 7 SSM params, state machine ACTIVE, ECS cluster + 5 S3 buckets |
| alpasim | Stack healthy, 5 SSM params, ASG exists (skips with exit 10 if quota gate not set) |
| fiftyone | Both stacks healthy, 3 SSM params, annotation state machine ACTIVE |

**Pass:** exit 0, log line `DONE smoke pass`. **Fail:** non-zero exit, log line identifies first failing assertion. Logs written to `--log-dir` (default: temp dir printed at start).

---

## 6. Per-Module Access

| Module | Type | How to reach |
|--------|------|-------------|
| fiftyone | Interactive workstation | SSH to instance. Get IP: `aws ssm get-parameter --name /idp/fiftyone/workstation-asg-name --region us-east-2 --query Parameter.Value --output text` → use ASG to find instance IP. FiftyOne web UI on the instance (port 5151). Security group requires `allowed_cidrs` CDK context. |
| alpasim | Interactive workstation | Connect over the NICE DCV desktop on `https://<public-ip>:8443` (log in as `ubuntu` with `/idp/alpasim/dcv-password`). Resolve the instance via its ASG: `/idp/alpasim/asg-name`. Requires `alpasim:allowed_ip` CDK context set to your IP. |
| curate | Pipeline | `aws stepfunctions start-execution --state-machine-arn $(aws ssm get-parameter --name /idp/curate/pipeline-sfn-arn --region us-east-2 --query Parameter.Value --output text) --region us-east-2` |
| ncore | Pipeline | SSM param: `/idp/ncore/state-machine-arn` |
| nurec | Pipeline | SSM param: `/idp/nurec/state-machine-arn` |
| transfer | Pipeline | SSM param: `/idp/transfer/state-machine-arn` |
| autolabelling | Pipeline | Triggered via serving/training infrastructure; see `modules/autolabelling/README.md` |

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `ECS task cannot pull image: NoCredentials` | NGC pull secret missing or malformed | Re-run `./scripts/setup-credentials.sh --overwrite --ngc-api-key <KEY> --hf-token <HF> --key-name <your-key-pair> --account-id "$(aws sts get-caller-identity --query Account --output text)"` |
| `SSM parameter not found: /idp/curate/aoss-*` during ncore deploy | curate not deployed yet | Deploy curate first: `./deploy.sh deploy curate` |
| `LimitExceededException: ... vCPU limit` | GPU quota `L-DB2E81BA` not approved | Request increase (see §2), wait for approval |
| autolabelling serving instance fails health check | Model weights missing in `modules/autolabelling/cdk/assets/models/v3-best-model/` | Stage weights per §3.5, redeploy |
| `alpasim deploy skipped with exit 10` | Expected behavior when quota pending | Not a failure. Deploy alpasim after quota approval: `IDP_ALLOW_ALPASIM=1 ./deploy.sh deploy alpasim` |
| `Account <X> not bootstrapped` | CDK bootstrap not run | `cdk bootstrap aws://<ACCOUNT_ID>/us-east-2` |
| `ResourceExistsException` from Secrets Manager on re-run | Credential resources already exist | Pass `--overwrite` to `setup-credentials.sh` |
| `precheck_module_ssm` fails for a module | Upstream module not deployed | Check the deploy order table in §4. Deploy the upstream module first. |

---

## 8. Teardown

```bash
./deploy.sh destroy --all --yes
```

Destroys stacks in reverse canonical order (fiftyone → alpasim → … → curate).

> **Warning:** Removal policies currently RETAIN S3 buckets that contain data (curate source/output buckets, model buckets, fiftyone dataset buckets). These must be emptied and deleted manually after stack destruction.

---

## 9. Links

- [`docs/architecture/overview.md`](../architecture/overview.md) — system architecture and module relationships
- [`docs/architecture/data-flow.md`](../architecture/data-flow.md) — SSM interconnect and S3 data lineage
- [`docs/architecture/cost-model.md`](../architecture/cost-model.md) — per-module cost estimates
- Per-module details: `modules/*/README.md`
- Deploy script reference: `deploy.sh` (subcommands: `deploy`, `destroy`, `smoke`, `status`)
- Credential setup: `scripts/setup-credentials.sh`

# IDP Deploy Guide

Top-level orchestration guide for deploying the full IDP (Intelligent Data Platform)
pipeline into a clean AWS account. This document is a **narrative pointer
doc**: the canonical command reference for each module lives in that module's
`README.md`. All commands shown below either bootstrap the environment or call the
`deploy.sh` orchestrator — every `cdk deploy` / `cdk destroy` invocation is documented
in the per-module READMEs and linked from the table in §5.

**Audience:** an engineer doing a first-time IDP deploy into an empty, bootstrapped
us-east-2 account (primary region).

---

## 1. Scope + Non-Goals

**In scope for this document:**

- Which modules exist, what they publish, and the order they must be deployed in.
- Account-level prerequisites (credentials, CDK bootstrap, Python/CDK versions, service quotas).
- The canonical three-command happy path for a full deploy + smoke run.
- Where to look when something fails (troubleshooting index).
- How to tear the environment down cleanly.

**Out of scope (intentionally not covered here):**

- Per-module `cdk deploy` / `cdk destroy` / smoke-test command prose — see the linked
  `modules/<m>/README.md` sections in §5. This guide does not restate those commands.
- The internal implementation of the `deploy.sh` orchestrator and the smoke/integration
  test harness.
- Detailed architecture narrative (see `docs/architecture/overview.md`).

For the authoritative platform architecture, see `docs/architecture/overview.md`.

---

## 2. Prerequisites

See [deployment/prerequisites.md](deployment/prerequisites.md) for the full
prerequisites reference (credentials, tooling versions, service quotas, region).

---

## 3. Deploy Order

See [deployment/deploy-order.md](deployment/deploy-order.md) for the full deploy
order reference with dependency graph.

**Quick reference:** `curate` → `ncore` → { `nurec`, `autolabelling`, `transfer` } → `alpasim` → `fiftyone`

Reverse order (for `destroy --all`): `fiftyone` → `alpasim` → `transfer` → `autolabelling` → `nurec` → `ncore` → `curate`.

---

## 4. Canonical Deploy Flow

The full, unambiguous happy path for a first-time deploy is **three commands**. Every
other deploy-time operation is a variant linked from §5 or covered by troubleshooting
(§6) / destroy (§7).

```bash
# 1. Credentials → env vars for us-east-2
source scripts/setup-credentials.sh

# 2. Deploy all 7 modules in canonical order (§3)
./deploy.sh deploy --all

# 3. Run smoke tests for every deployed module
./deploy.sh smoke --all
```

**What each command does:**

| # | Command | Effect |
|---|---------|--------|
| 1 | `source scripts/setup-credentials.sh` | Sets AWS SDK env vars for the target account. Must be `source`-d (not executed) to export into the current shell. |
| 2 | `./deploy.sh deploy --all` | Orchestrates `cdk deploy` for every module in the order listed in §3, tee-ing logs to `.deploy-logs/<UTC-timestamp>/<module>.log`. Runs precondition checks (credentials, region, CDK, upstream SSM params) before each module. |
| 3 | `./deploy.sh smoke --all` | Dispatches to each module's `## Smoke Test` commands via `tests/smoke/modules/<m>.sh`. Produces a pass/skip/fail table and a JSON summary. `alpasim` reports `skip` (reason `quota:L-DB2E81BA`) — overall run still succeeds. |

**Single-module variants** (for iterating on one module **within a full pipeline**):

- `./deploy.sh deploy <module>` — deploy one module. Still enforces that module's upstream
  dependencies (`UPSTREAM_SSM` precheck + canonical order), so the rest of the
  pipeline must already be deployed.
- `./deploy.sh smoke <module>` — smoke-test one module.
- `./deploy.sh status` — print each module's CFN stack status + SSM param count.

> **Standalone (operationally independent) deploys are NOT done via `deploy.sh`.**
> The orchestrator's prechecks assume the full pipeline is present. To deploy a
> module on its own, use `cdk deploy` directly with the module's prerequisites —
> see the **Standalone Deployment** section in each `modules/<name>/README.md`.
> (`nurec` and `transfer` are fully standalone; `ncore` supports
> `-c ncore_standalone=true`; `autolabelling` supports `-c ncore_output_bucket=<name>`;
> `alpasim` supports `-c alpasim:skip_aoss=true` plus context-supplied bucket names.)

For the full `deploy.sh` interface, flags, and exit codes, see the `deploy.sh --help`
output and the root `README.md`.

### 4a. User IP (Security Group Ingress)

`deploy.sh` resolves the operator's public IP from SSM (`/idp/shared/user-ip`) and
injects it into all modules that need security-group ingress rules (alpasim, fiftyone,
autolabelling, curate/download). Set it once during credential bootstrap:

```bash
scripts/setup-credentials.sh --user-ip <YOUR_PUBLIC_IP>/32 ...
```

Or update later:
```bash
aws ssm put-parameter --name /idp/shared/user-ip --value '<YOUR_IP>/32' \
  --type String --region us-east-2 --overwrite
```

### 4b. Module-Specific CDK Context Params

Some modules require additional CDK context params beyond the standard
`environment`, `region`, and `account` that `deploy.sh` passes automatically.
Pass these via the `IDP_<MODULE>_EXTRA_CDK_ARGS` environment variable — the value
is word-split and appended to the `cdk deploy` command.

> **Note:** User IP (`/idp/shared/user-ip`) is auto-resolved by `deploy.sh` and
> injected into alpasim, fiftyone, autolabelling, and curate. You do NOT need to
> set IP-related context manually if it's in SSM.

**ncore** (optional — for bucket cleanup on destroy):

```bash
export IDP_NCORE_EXTRA_CDK_ARGS='-c remove_outputs_bucket=true'
```

**fiftyone** (optional — override AMI):

```bash
export IDP_FIFTYONE_EXTRA_CDK_ARGS='-c ami_ssm_param=/my/custom/ami/path'
```

---

## 5. Per-Module Pointer List

One row per module. Every link targets a canonical anchor in that module's `README.md`.
Commands live in the README; this guide only tells you which module to consult.

| Module | One-line purpose | Deploy | Destroy | Smoke | SSM I/O |
|--------|------------------|--------|---------|-------|---------|
| **curate** | Ingests raw AV recordings, generates visual embeddings, extracts tags via Bedrock, and indexes everything into AOSS. Pipeline root. | [Deploy](../modules/curate/README.md#deploy) | [Destroy](../modules/curate/README.md#destroy) | [Smoke](../modules/curate/README.md#smoke-test) | [SSM I/O](../modules/curate/README.md#ssm-io-contract) |
| **ncore** | Converts PhysicalAI-AV clips to NCore V4 via a Step Functions pipeline (Fargate Convert/Validate + Lambda Resolve/Index). | [Deploy](../modules/ncore/README.md#deploy) | [Destroy](../modules/ncore/README.md#destroy) | [Smoke](../modules/ncore/README.md#smoke-test) | [SSM I/O](../modules/ncore/README.md#ssm-io-contract) |
| **nurec** | Neural Reconstruction — converts NCore V4 clips into AlpaSim-ready USDZ + harvested 3D assets via a 4-phase GPU Step Functions pipeline. | [Deploy](../modules/nurec/README.md#deploy) | [Destroy](../modules/nurec/README.md#destroy) | [Smoke](../modules/nurec/README.md#smoke-test) | [SSM I/O](../modules/nurec/README.md#ssm-io-contract) |
| **autolabelling** | CenterPoint V3 3D cuboid auto-labelling — serving (`g6.xlarge`) + training (`g6e.8xlarge`) stacks. | [Deploy](../modules/autolabelling/README.md#deploy) | [Destroy](../modules/autolabelling/README.md#destroy) | [Smoke](../modules/autolabelling/README.md#smoke-test) | [SSM I/O](../modules/autolabelling/README.md#ssm-io-contract) |
| **transfer** | Sim-to-real weather augmentation via NVIDIA Cosmos Transfer — single `idp-transfer` stack with two GPU capacity pools. ("Transfer" = the Cosmos Transfer model, not S3 data transfer.) | [Deploy](../modules/transfer/README.md#deploy) | [Destroy](../modules/transfer/README.md#destroy) | [Smoke](../modules/transfer/README.md#smoke-test) | [SSM I/O](../modules/transfer/README.md#ssm-io-contract) |
| **alpasim** | AlpaSim simulation environment — single `g6e.12xlarge` GPU workstation (ASG `min=0/max=1/desired=1`) for AlpaSim Drive Suite runs. **Quota-blocked.** | [Deploy](../modules/alpasim/README.md#deploy) | [Destroy](../modules/alpasim/README.md#destroy) | [Smoke](../modules/alpasim/README.md#smoke-test) | [SSM I/O](../modules/alpasim/README.md#ssm-io-contract) |
| **fiftyone** | FiftyOne visualization / dataset exploration server (`g6e.4xlarge` workstation) + annotation Step Functions. Pipeline orchestration hub. | [Deploy](../modules/fiftyone/README.md#deploy) | [Destroy](../modules/fiftyone/README.md#destroy) | [Smoke](../modules/fiftyone/README.md#smoke-test) | [SSM I/O](../modules/fiftyone/README.md#ssm-io-contract) |

---

## 5a. Known Issues & Operational Notes

| # | Issue | Impact | Mitigation |
|---|-------|--------|------------|
| 1 | **AOSS second-pass requirement** | First deploy of `curate/aoss` creates the collection but data access policy Custom Resource may fail on initial apply. | `deploy.sh` handles this: runs a second `cdk deploy idp-curate-aoss` pass automatically. If deploying manually, re-run `cdk deploy idp-curate-aoss` once. |
| 2 | **Image Builder AMI build** | Curate pipeline requires a custom AMI (Docker + cosmos-curate). It does NOT exist on first deploy. | After deploying `curate/image`, trigger the pipeline: `aws imagebuilder start-image-pipeline-execution --image-pipeline-arn <from stack output>`. Takes ~30-45 min. Pipeline won't work until AMI is built. |
| 3 | **GPU OOM on L4 (g6)** | Captioning model (Cosmos-Reason2-8B via vLLM) requires 48GB VRAM. L4 GPUs (24GB) will OOM. | Only use `g6e` (L40S, 48GB) for the curate pipeline ASG. Do NOT add g6 to the fallback chain. |
| 4 | **Orphan S3 buckets** | `RemovalPolicy.RETAIN` means buckets persist after `cdk destroy`. Re-deploying into the same account will find them. | CDK reuses existing buckets with matching names. To force clean: empty and `aws s3 rb` before redeploy. |
| 5 | **AlpaSim quota** | `g6e.12xlarge` requires EC2 G/VT vCPU quota `L-DB2E81BA` >= 48. Default is 0. | Request increase ahead of time; takes 1-5 days. AlpaSim smoke reports `SKIP` while pending. |
| 6 | **VPC** | All modules use the default VPC. | Ensure default VPC exists in the target region with subnets in all 3+ AZs. |

## 5b. Post-Deploy Validation Checklist

After deploying all curate stacks:
- [ ] 6 curate stacks in `CREATE_COMPLETE`
- [ ] SSM params under `/idp/curate/` populated (source-bucket, output-bucket, pipeline-sfn-arn, etc.)
- [ ] Image Builder pipeline exists and `ENABLED`
- [ ] Trigger Image Builder → AMI builds successfully (~30-45 min)
- [ ] Trigger download: `bash scripts/trigger-download.sh --chunks 0-1`
- [ ] Trigger pipeline: start SFN with `{"chunk_start": 0, "chunk_end": 1, "sensors": "all", "limit": 0}`
- [ ] Pipeline runs end-to-end: ScaleUp → RunPipeline → IngestToAOSS → TriggerEnrichment → ScaleDown
- [ ] AOSS indexes have data (check via `curl` to AOSS endpoint)

After all modules:
- [ ] All 19 stacks deployed (`./deploy.sh status`)
- [ ] NCore pipeline converts a test clip
- [ ] FiftyOne instance accessible via browser
- [ ] End-to-end: trigger curate → ncore picks up output → FiftyOne shows clips

---

## 6. Troubleshooting Index

See [operations/troubleshooting.md](operations/troubleshooting.md) for the full
troubleshooting guide, and [operations/runbooks/](operations/runbooks/) for
detailed operational runbooks.

> **Note:** `deploy.sh` auto-recovers from false CDK exit-code failures. CDK v2 sometimes exits non-zero due to warnings even when stacks succeed; the script verifies actual CloudFormation stack state (`CREATE_COMPLETE` / `UPDATE_COMPLETE`) before reporting failure.

---

## 7. Destroy Guidance

Destroy runs in **reverse** of §3 deploy order:

`fiftyone` → `alpasim` → `transfer` → `autolabelling` → `nurec` → `ncore` → `curate`

This ordering matters: every downstream module that consumes `/idp/<upstream>/*` must
be destroyed **before** the upstream is removed, or the upstream destroy will leave
dangling SSM references and future redeploys will fail on missing params.

### 7.1 Canonical destroy command

For a **full clean teardown** (stacks + retained S3 buckets + SSM params + secrets),
use the dedicated teardown script:

```bash
./scripts/teardown.sh --region us-east-2
```

This runs `deploy.sh destroy --all`, then removes retained S3 buckets, SSM parameters,
and the NGC Secrets Manager secret. Use `--keep-credentials` to preserve `/idp/credentials/*`
and `/idp/shared/*` params if you plan to redeploy soon.

For a **stack-only destroy** (keeps S3 data and credentials):

```bash
./deploy.sh destroy --all --yes
```

The `--yes` flag is required for `--all` (guardrail against accidental full teardown).
`deploy.sh` walks the reverse order in §3, empties retained S3 buckets per module
before `cdk destroy`, and tees logs to `.deploy-logs/<UTC-timestamp>/<module>.log`.

Single-module destroy: `./deploy.sh destroy <module>`.

### 7.2 S3 retention caveat

Several modules default `RemovalPolicy.RETAIN` on their S3 buckets so production data
is not deleted accidentally. If you want buckets to be emptied and deleted as part of
destroy, **module-specific** overrides apply:

- `ncore` — pass `-c remove_outputs_bucket=true` on **both deploy and destroy** to flag
  `ncore-output-{account}-{region}` for destruction. See
  [`modules/ncore/README.md#destroy`](../modules/ncore/README.md#destroy) for the exact
  flag behaviour and the deploy/destroy parity requirement.
- `curate` — output / source buckets are `RemovalPolicy.RETAIN`; **empty them manually
  before destroy** if you want them removed. AOSS collection deletion is
  **irreversible** (all embeddings and metadata are lost). See
  [`modules/curate/README.md#destroy`](../modules/curate/README.md#destroy).
- `alpasim` — `idp-alpasim-{input,output}-*` use default retention; empty manually
  before destroy. See [`modules/alpasim/README.md#destroy`](../modules/alpasim/README.md#destroy).
- Other modules (`nurec`, `autolabelling`, `transfer`, `fiftyone`) — see each module's
  `## Destroy` section for per-module bucket handling; the general rule is **empty any
  retained buckets first**.

> ⚠️ The `-c remove_outputs_bucket=true` context flag is **not** propagated by
> `deploy.sh` automatically — it is a module-specific override and must be passed via
> `IDP_NCORE_EXTRA_CDK_ARGS` (or equivalent per-module env var; see `deploy.sh --help`).
> This is intentional: retention defaults exist to protect production data.

### 7.3 Order-of-operations tips

- If you only want to tear down downstream experiments, destroy `fiftyone` and
  `alpasim` first and leave `curate` / `ncore` up — they are the expensive always-on
  and pipeline-root modules respectively.
- `curate`'s AOSS collection carries a persistent `~$5.70/day` floor cost (see
  `modules/curate/README.md#cost-envelope`); destroying `curate` is the only way to
  stop that meter but deletion is irreversible.
- Always confirm `./deploy.sh status` shows the expected stacks as `DELETE_COMPLETE`
  after a `destroy --all` run before re-deploying.

---

*End of Deploy Guide.*

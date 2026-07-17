# IDP — Intelligent Data Platform

> A modular, end-to-end AWS CDK platform for Physical AI / Autonomous Vehicle data pipelines — from curation to simulation.

<!-- Badges placeholder -->
![License](https://img.shields.io/badge/license-MIT--0-blue)

---

## Overview

IDP takes raw autonomous-vehicle sensor data through eight processing stages —
**curation, search, labelling, normalization, augmentation, reconstruction,
training, and simulation** — producing simulation-ready assets from raw
recordings. Each stage is implemented as an independent, self-contained AWS CDK
application that can be deployed, updated, and torn down on its own.

The platform ships **7 deployable modules**, each owning its own CloudFormation
stacks, S3 buckets, compute resources, and IAM roles. Cross-module service
discovery is handled entirely through **AWS SSM Parameter Store**: every module
publishes its outputs (bucket names, state-machine ARNs, endpoint URLs) under a
`/idp/<module>/` namespace, and downstream modules resolve those values at
deploy time via a shared `SSMRegistry` construct. This decoupled wiring means
you can deploy any subset of the pipeline without editing configuration files.

A **shared constructs library** (`shared/idp_constructs/`) provides reusable CDK
building blocks — `SSMRegistry` for parameter publishing and lookup,
`GPUCluster` for ECS GPU capacity pools, and `Tags` for consistent resource
tagging. The pipeline is powered by the **NVIDIA Cosmos ecosystem** (Cosmos
Embed, Cosmos Transfer, NuRec, AlpaSim) for embedding generation, weather
augmentation, neural reconstruction, and closed-loop simulation.

---

## Architecture

```
Raw AV Data → [Curate] → [Search/FiftyOne] → [Label] → [Normalize/NCore]
                                                        ↓             ↓
                                           [Augment/Transfer] or [Reconstruct/NuRec]
                                                                        ↓
                                                                 [Simulate/AlpaSim]
```

---

![IDP platform architecture](docs/architecture/archi.png)

---

## Modules

Numbers below match the labels in the [architecture diagram](#architecture).

| Module | Diagram | Description |
|--------|---------|-------------|
| curate | 1 | Data curation + AOSS indexing |
| fiftyone | 2 | Visual search & annotation hub |
| ncore | 3 | Format normalization (NCore V4) |
| nurec | 4a | Neural reconstruction (NuRec) |
| transfer | 4b | Weather augmentation (Cosmos Transfer) |
| alpasim | 5 | Closed-loop simulation (AlpaSim) |
| autolabelling | — | Optional 3D auto-labelling side-path (CenterPoint V3 cuboids), attached to the fiftyone labelling flow — not a standalone numbered module in the diagram |

Each module lives under `modules/<name>/` with its own README, CDK app, and smoke tests.

---

## Prerequisites

- **Python 3.10+**
- **AWS CDK CLI v2** (`npm i -g aws-cdk`)
- **AWS CLI v1 or v2**
- An **AWS account** with appropriate service quotas (GPU modules require `L-DB2E81BA` G/VT vCPU quota increase)
- **HuggingFace API token** — <https://huggingface.co/settings/tokens>
- **NVIDIA NGC API key** — <https://ngc.nvidia.com/setup/api-key>

---

## Quickstart

A full first-time deploy is **three commands** after a one-time credential
bootstrap. The complete runbook (per-module stacks, SSM wiring, troubleshooting,
teardown) lives in **[docs/DEPLOY.md](docs/DEPLOY.md)**.

### Step 0 — Bootstrap credentials (once per account/region)

Creates the `/idp/shared/*` and `/idp/credentials/*` SSM parameters that every
module resolves at deploy time:

```bash
export CDK_DEFAULT_REGION=us-east-2
export CDK_DEFAULT_ACCOUNT=<your-account-id>

./scripts/setup-credentials.sh \
  --hf-token "$HF_TOKEN" \
  --ngc-api-key "$NGC_API_KEY" \
  --key-name <your-keypair> \
  --account-id $CDK_DEFAULT_ACCOUNT \
  --region $CDK_DEFAULT_REGION
```

This publishes the region, account ID, EC2 key-pair name, operator IP, and the
HuggingFace / NGC credentials (as SecureStrings) under the `/idp/` namespace.
See [docs/deployment/new-account.md](docs/deployment/new-account.md) for the
full fresh-account walkthrough.

### Step 1 — Deploy

```bash
./deploy.sh deploy --all --region us-east-2
```

Deploys all modules in dependency order and runs a second-pass AOSS policy
refresh:

```
curate → ncore → { nurec, autolabelling, transfer } → alpasim → fiftyone
```

> **First deploy only — Curate AMI:** the curate pipeline needs a pre-baked AMI
> with the cosmos-curate Docker image. Trigger Image Builder once and redeploy
> curate to pick it up — see [docs/DEPLOY.md](docs/DEPLOY.md). Without it the
> pipeline fails at runtime with `Docker image 'cosmos-curate:1.0.0' not found`.

### Step 2 — Smoke test

```bash
./deploy.sh smoke --all
```

### Deploy / destroy individual modules (within a full pipeline)

`deploy.sh` can target a single module **in a full-pipeline context** — it still
enforces that module's upstream dependencies (via the `UPSTREAM_SSM` precheck and
canonical order), so use it when the rest of the pipeline is already deployed:

```bash
./deploy.sh deploy curate  --region us-east-2
./deploy.sh destroy nurec  --yes
```

> **Deploying a module on its own (operational independence)?** The orchestrator is
> *not* the path for that — its prechecks assume the full pipeline. Several modules
> can be deployed **standalone** (no other IDP module required) directly with
> `cdk deploy` plus a small set of prerequisites. See each module's
> **Standalone Deployment** section in its `modules/<name>/README.md`.

### Teardown

Full clean teardown (stacks + retained buckets + SSM params + secrets) is a
single script:

```bash
./scripts/teardown.sh --region us-east-2
```

Most data buckets default to `RETAIN` removal policy, so a plain `cdk destroy`
leaves them intact. See [docs/DEPLOY.md §7 (Destroy Guidance)](docs/DEPLOY.md)
for the retention caveats, order-of-operations, and recovery steps.

## Deploy Order & Dependencies

Modules communicate through **SSM Parameter Store** (`/idp/<module>/*`). Each module
publishes outputs that downstream modules resolve at deploy time. The table below is the
**orchestrated (full-pipeline) dependency view**; several modules can also deploy
**standalone** (see each module README's *Standalone Deployment*).

| # | Module | Consumes (full pipeline) | Standalone? | Publishes |
|---|--------|--------------------------|-------------|----------|
| 1 | **curate** | — | ✅ root (no IDP upstream) | AOSS endpoints, curate buckets, AMI param |
| 2 | **ncore** | curate (AOSS params + source-bucket) | ✅ `-c ncore_standalone=true` | output-bucket, input-bucket, SFN ARN, lambda-role ARNs |
| 3 | **nurec** | — (staged into own input bucket by FiftyOne) | ✅ fully | SFN ARN, input/output buckets |
| 4 | **autolabelling** | ncore (output-bucket) | ✅ `-c ncore_output_bucket=<name>` | serving endpoint, models-bucket |
| 5 | **transfer** | — (staged into own input bucket by FiftyOne) | ✅ fully | SFN ARN (`idp-transfer-pipeline`), output-bucket |
| 6 | **alpasim** | nurec + curate (output buckets, AOSS) | ✅ `-c alpasim:skip_aoss=true` + context buckets | input-bucket, ASG name |
| 7 | **fiftyone** | curate + ncore + nurec + transfer | 🟡 aggregation point (by design) | orchestrator (triggers all pipelines) |

> **Second-pass:** After all modules deploy, `deploy.sh` re-deploys `idp-curate-aoss`
> to update the AOSS data access policy with IAM principals from pipeline/enrichment stacks.

See [docs/DEPLOY.md](docs/DEPLOY.md) for per-module stack details, SSM wiring,
and troubleshooting.

---

## Documentation

- [Architecture](docs/architecture/overview.md) — system architecture and module relationships
- [Data Flow](docs/architecture/data-flow.md) — SSM interconnect and S3 data lineage
- [Cost Model](docs/architecture/cost-model.md) — per-module cost estimates
- [Deployment Guide](docs/DEPLOY.md) — full deploy/destroy/smoke runbook
- [Deploy Order](docs/deployment/deploy-order.md) — module dependency graph
- [Fresh Account Setup](docs/deployment/new-account.md) — first-time account bootstrap
- [Operations / Runbooks](docs/operations/runbooks/) — operational runbooks
- [Troubleshooting](docs/operations/troubleshooting.md) — common failure modes and fixes
- [ADR-001: Bucket Naming Convention](docs/adr/ADR-001-bucket-naming.md) — S3 naming pattern (`idp-{module}-{purpose}-{account}-{region}`)
- Per-module docs: `modules/<name>/README.md`

---

## Cost Considerations

GPU-backed modules (`alpasim`, `autolabelling`, `nurec`, `transfer`, `fiftyone`)
can incur significant compute costs when instances are running. The `curate`
module's AOSS collection has a fixed ~$5.70/day floor cost while deployed.

Refer to each module's README for detailed cost estimates. **We strongly
recommend destroying stacks when not actively in use** — `./deploy.sh destroy --all`
tears down the full platform in reverse dependency order.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on submitting issues and
pull requests.

## Security

See [CONTRIBUTING.md](CONTRIBUTING.md#security-issue-notifications) for how to
report a security issue. Please do **not** create a public GitHub issue for
security vulnerabilities.

This is sample code intended as a starting point, not a production-ready
deployment. Before deploying, review IAM policies, security-group ingress
rules (restrict to your own CIDRs), and encryption settings for your
environment.

## License

This project is licensed under the [MIT-0 License](LICENSE) (MIT No Attribution).

Third-party components are downloaded or cloned at build/deploy time and are
governed by their own licenses — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

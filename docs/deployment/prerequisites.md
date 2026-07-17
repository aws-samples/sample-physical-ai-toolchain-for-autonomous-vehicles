# IDP Prerequisites

Extracted from the [Deploy Guide](../DEPLOY.md) for quick reference.

---

## Credentials

Source the repo's credential helper before any `cdk` or `deploy.sh` invocation:

```bash
source scripts/setup-credentials.sh
```

The script sets the AWS SDK env vars for the target account in `us-east-2` (primary). The
`deploy.sh` orchestrator checks that credentials are set but does not source
them for you — sourcing is a user action.

## Account Bootstrap (one-time per account)

```bash
cdk bootstrap aws://<account-id>/us-east-2
```

## Tooling Version Matrix

| Tool | Required version | Notes |
|------|------------------|-------|
| Python | 3.10+ | CDK apps use `python3 app.py` per each module's `cdk.json`. |
| AWS CDK CLI | 2.x | `cdk --version` must succeed; precondition-checked by `deploy.sh`. |
| Bash | 4+ | `deploy.sh` requires Bash 4 features. macOS default is Bash 3.x — install via Homebrew. |
| AWS CLI | v2 | Used by smoke tests and `deploy.sh` SSM precondition checks. |
| `pip` package `idp-constructs` | installed | Shared CDK construct library; `deploy.sh` checks presence. |

## Region

Primary region: **`us-east-2`**. Override via `--region` flag or `AWS_DEFAULT_REGION`.
Any region with the required GPU instance types and service quotas works.

## Service Quotas

GPU-backed modules require G/VT On-Demand vCPU quota (`L-DB2E81BA`). Request the
increase **early** — approval can take 24–72 hours. Sizing is per-module:

| Module | Quota | Notes |
|--------|-------|-------|
| curate | EC2 G/VT On-Demand vCPU (`L-DB2E81BA`, L40S) + `m7i.xlarge` download | `g6e.12xlarge` pipeline instance (on-demand, terminated after run) + download EC2 |
| ncore | Fargate On-Demand Standard vCPU `L-1216C47A` | Convert (4 vCPU) + Validate (2 vCPU) concurrent |
| nurec | EC2 G/VT On-Demand vCPU (L40S) | `g6e.{2,4,8}xlarge` ASG, desired 0 |
| autolabelling | EC2 G/VT On-Demand vCPU | `g6.xlarge` serving + `g6e.8xlarge` training |
| transfer | EC2 G/VT On-Demand vCPU | `g7e` (B200) + `g6e` (L40S) pools, dynamic per-run |
| alpasim | `L-DB2E81BA` EC2 G/VT On-Demand vCPU | ≥ 96 vCPUs (`g6e.12xlarge` = 48 vCPU + headroom) |
| fiftyone | EC2 G/VT On-Demand vCPU | `g6e.4xlarge` workstation |

## Per-Module Prerequisites

Each module's `## Deploy` section lists its own prerequisites (Bedrock model access,
Lambda layer builds, upstream SSM params). Before running `./deploy.sh deploy --all`, skim
the `## Deploy` section of each module README.

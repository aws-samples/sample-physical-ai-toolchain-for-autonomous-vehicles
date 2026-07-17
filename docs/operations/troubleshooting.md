# IDP Troubleshooting Guide

Extracted from the [Deploy Guide](../DEPLOY.md) for quick reference.

---

## Common Failures

| # | Symptom | Likely Cause | Where to Look |
|---|---------|--------------|---------------|
| 1 | `MISSING_UPSTREAM_SSM` precondition failure | Upstream module wasn't deployed first, or was destroyed out of order. | Re-check [deploy order](../deployment/deploy-order.md). Re-deploy the upstream module. |
| 2 | `alpasim` deploys but ASG never launches; smoke returns exit 10 (`SKIP`). | EC2 G/VT vCPU quota `L-DB2E81BA` not yet approved. | Expected while quota is pending — see [prerequisites](../deployment/prerequisites.md). Request quota increase to >= 96 vCPU. |
| 3 | `idp-curate-enrichment` synth/deploy fails with missing Lambda layer manifest. | Lambda layer not built before `cdk deploy`. | Follow layer build steps in `modules/curate/README.md#deploy` before re-running `./deploy.sh deploy curate`. |
| 4 | `cdk destroy` "succeeds" but S3 bucket still exists with data. | Default `RemovalPolicy.RETAIN` — intentional data-safety default. | Re-deploy with module-specific retention override, then destroy. See each module's `## Destroy` section. |
| 5 | `.deploy-logs/` is enormous / stale. | `deploy.sh` writes every run to `.deploy-logs/<UTC-timestamp>/`; old runs are not auto-pruned. | Delete stale trees: `rm -rf .deploy-logs/` from repo root. |
| 6 | Stack stuck in `DELETE_FAILED` after teardown, blocking redeploy. | VPC/subnet deletion failed due to orphan ENIs (Lambda-in-VPC), GuardDuty artifacts, or non-empty subnets. | `deploy.sh` now auto-retries with `--retain-resources` during precheck. For manual fix: `aws cloudformation delete-stack --stack-name <name> --retain-resources <LogicalId1> <LogicalId2>`, then clean the VPC via `teardown.sh` Phase 1b. |
| 7 | `teardown.sh` completes but orphan VPCs/subnets remain. | Resources retained via `--retain-resources` are not tracked by CloudFormation. | Run `aws ec2 describe-vpcs --filters 'Name=tag:aws:cloudformation:stack-name,Values=idp-*'` to find them. `teardown.sh` Phase 1b now handles full VPC cleanup (ENIs, subnets, IGWs, route tables). |

## Additional Entry Points

- **Any precondition failure** (credentials, region, CDK version, `pip show idp-constructs`): the root `README.md` Prerequisites section is the top-level fix list. `deploy.sh` prints the remediation command for each failed check.
- **CDK deploy failure on a specific stack** (exit code `3`): tail the module's log at `.deploy-logs/<UTC-timestamp>/<module>.log` and cross-reference the module's `## Deploy` section.
- **Smoke fails but stack is healthy** (exit `4`): the module's `## Smoke Test` section lists what each step verifies; run the steps manually to narrow down.
- **Cross-module SSM wiring mismatch** (e.g. `fiftyone` can't find AOSS endpoint): confirm the param name. `fiftyone` reads `/idp/curate/aoss-endpoint`.

## Module-Specific Troubleshooting

For module-specific issues, consult the relevant module README:

- [curate](../../modules/curate/README.md)
- [ncore](../../modules/ncore/README.md)
- [nurec](../../modules/nurec/README.md)
- [autolabelling](../../modules/autolabelling/README.md)
- [transfer](../../modules/transfer/README.md)
- [alpasim](../../modules/alpasim/README.md)
- [fiftyone](../../modules/fiftyone/README.md)

## Runbooks

Detailed operational runbooks are available in [operations/runbooks/](runbooks/):

- [Runbook Index](runbooks/README.md)
- [AlpaSim Quota Blocked](runbooks/alpasim-quota-blocked.md)
- [Curate Lambda Layer Rebuild](runbooks/curate-lambda-layer-rebuild.md)
- [Deploy Logs Stale](runbooks/deploy-logs-stale.md)
- [Image Builder Trigger](runbooks/image-builder-trigger.md)
- [Missing Upstream SSM](runbooks/missing-upstream-ssm.md)
- [NuRec Rollback Recovery](runbooks/nurec-rollback-recovery.md)
- [S3 Bucket Retention Cleanup](runbooks/s3-bucket-retention-cleanup.md)

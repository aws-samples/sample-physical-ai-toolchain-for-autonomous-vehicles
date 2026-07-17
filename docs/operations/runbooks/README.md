# IDP Runbooks

Operational incident-response runbooks for the IDP monorepo. Each file covers one failure mode observed during deploy or post-deploy: symptom → pre-checks → numbered steps → rollback → verification. Triage starts in [`docs/DEPLOY.md` §6](../../DEPLOY.md#6-troubleshooting-index); this directory owns the *fix*.

| Runbook | Symptom (1 line) | Link |
|---------|------------------|------|
| Missing upstream SSM | `deploy.sh` fails with `MISSING_UPSTREAM_SSM: /idp/<upstream>/<param>` before a module's `cdk deploy` runs. | [missing-upstream-ssm.md](./missing-upstream-ssm.md) |
| S3 bucket retention cleanup | `cdk destroy` reports success but `ncore-output-*` / `curate-*` / `idp-alpasim-*` / `nurec-*` / `fiftyone-*` buckets remain (intentional `RemovalPolicy.RETAIN`). | [s3-bucket-retention-cleanup.md](./s3-bucket-retention-cleanup.md) |
| alpasim quota blocked | `cdk deploy idp-alpasim` succeeds but ASG cannot launch `g6e.12xlarge` — quota `L-DB2E81BA` at 0. | [alpasim-quota-blocked.md](./alpasim-quota-blocked.md) |
| curate Lambda layer rebuild | `idp-curate-enrichment` synth/deploy fails on missing/stale Lambda layer under `lambdas/enrichment_layer`. | [curate-lambda-layer-rebuild.md](./curate-lambda-layer-rebuild.md) |
| Stale `.deploy-logs/` | `.deploy-logs/` tree accumulates across runs; disk / context pressure on the workstation. | [deploy-logs-stale.md](./deploy-logs-stale.md) |
| NuRec rollback recovery | Stack in `ROLLBACK_COMPLETE` or `REVIEW_IN_PROGRESS` after `SeedNgcSecret` failure; orphan S3 buckets block redeploy. | [nurec-rollback-recovery.md](./nurec-rollback-recovery.md) |
| Image Builder trigger | Curate pipeline falls back to base DLAMI with warning — custom AMI not yet built. | [image-builder-trigger.md](./image-builder-trigger.md) |

See also: [`docs/DEPLOY.md`](../../DEPLOY.md) for the deploy narrative and §6 troubleshooting index; module READMEs under [`modules/`](../../../modules/) for per-module Known Limits and Deploy/Destroy commands.

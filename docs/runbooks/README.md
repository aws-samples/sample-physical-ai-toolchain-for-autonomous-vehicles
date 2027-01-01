# Runbooks

Each runbook fixes one fault, or does one setup or maintenance task. Find what you see or want to do in the tables.

| What you see | Runbook |
|---|---|
| `pai infra deploy` fails, or a stack rolls back | [stack-deploy-failed.md](stack-deploy-failed.md) |
| `VcpuLimitExceeded`, or a Batch job stays `RUNNABLE` | [gpu-quota-blocked.md](gpu-quota-blocked.md) |
| `ERROR: no capacity for: …`, or Spot reclaims a run | [gpu-capacity-exhausted.md](gpu-capacity-exhausted.md) |
| `pai launch nurec` ends `INCOMPLETE` or `FAIL` | [nurec-retry-aux-s3.md](nurec-retry-aux-s3.md) |
| `continuing without cache` in the log of a run | [s3files-mount-failure.md](s3files-mount-failure.md) |
| The desktop does not connect or load, or is gone | [desktop-not-reachable.md](desktop-not-reachable.md) |
| NVIDIA AlpaSim fails on an NVIDIA Omniverse NuRec scene | [alpasim-own-scene-failures.md](alpasim-own-scene-failures.md) |
| AlpaSim refuses or stops a `--driver-plugin` run | [alpasim-plugin-failures.md](alpasim-plugin-failures.md) |
| A Batch job fails, or succeeds with no outputs | [batch-job-failed.md](batch-job-failed.md) |
| A `pai-auto-*` alarm fires, or an execution fails | [step-functions-execution-failed.md](step-functions-execution-failed.md) |

| To | Runbook |
|---|---|
| Set up an account or a region | [fresh-account-setup.md](fresh-account-setup.md) |
| Switch to the read-only shared cache | [cache-read-only-switch.md](cache-read-only-switch.md) |
| Switch the KMS key of the secrets on or off | [kms-caches-and-secrets-key.md](kms-caches-and-secrets-key.md) |
| Stop all charges | [teardown.md](../teardown.md) |

## Before you start

- Load your profile and region with `. ./.env` ([step 3 of the setup](fresh-account-setup.md#steps) writes this file).
  Its region is the data-lake region, and deploys run from it.
- For a fault in another GPU region, add `--region <gpu-region>` to the commands.
- Run `pai desktop connect`, `pai desktop password` and `pai secrets set` in your own terminal, because they handle a
  secret.

The runbooks use these placeholders:

| Placeholder | Where to find it |
|---|---|
| `<run-id>` | The `RUN_ID=` line of the launch |
| `<stage>/<run-id>` | The `pai runs watch` line of the launch, or `pai runs list` |
| `<artifacts-bucket>` | The command below. Each GPU region has its own bucket |

```bash
aws ssm get-parameter --name /pai-auto/artifacts/bucket --region <gpu-region> --query Parameter.Value --output text
```

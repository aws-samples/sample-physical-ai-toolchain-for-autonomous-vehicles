# Runbook — Missing Upstream SSM Parameter

One-sentence summary: resolves a `deploy.sh` precondition failure or CDK synth error caused by a missing `/idp/<upstream>/*` parameter; applies to any downstream module (`ncore`, `nurec`, `autolabelling`, `transfer`, `alpasim`, `fiftyone`).

## Symptom

`./deploy.sh deploy <module>` aborts before `cdk deploy` runs, printing:

```
MISSING_UPSTREAM_SSM: /idp/<upstream>/<param>
```

Or — if the precondition check is bypassed — `cdk synth` / `cdk deploy` fails during asset resolution with:

```
ParameterNotFound: /idp/<upstream>/<param>
```

or an `ssm:GetParameter` AccessDenied / not-found error referencing `/idp/<upstream>/*`.

## Scope

Covers: a declared downstream SSM dependency not being resolvable at deploy time (upstream never deployed, upstream destroyed out of order, or the SSM param was hand-deleted).

Out of scope: runtime SSM reads from EC2 userdata (e.g. `alpasim` bootstrap reading `/idp/nurec/hf-token`) — those surface as bootstrap failures, not `MISSING_UPSTREAM_SSM`. If the stack deployed successfully but an EC2 instance fails to bootstrap, check the module's Known Limits → "Runtime dependency" section in its README.

If the symptom is actually an orphaned retained bucket blocking redeploy, see [s3-bucket-retention-cleanup.md](./s3-bucket-retention-cleanup.md) instead.

## Pre-checks

Confirm the missing-param signal before remediation. Set `UPSTREAM` and `PARAM` from the error message:

```bash
export UPSTREAM=<upstream-module>   # e.g. curate, ncore, nurec
export PARAM=<param-name>           # e.g. aoss-endpoint, output-bucket
```

1. Upstream param is indeed absent (should error `ParameterNotFound`):

    ```bash
    aws ssm get-parameter --name "/idp/${UPSTREAM}/${PARAM}" --region us-east-2 \
      --query 'Parameter.Value' --output text
    ```

2. Upstream stack status (should be missing or not `*_COMPLETE`):

    ```bash
    aws cloudformation describe-stacks --stack-name "idp-${UPSTREAM}" --region us-east-2 \
      --query 'Stacks[0].StackStatus' --output text
    ```

3. Caller identity is the expected account:

    ```bash
    aws sts get-caller-identity --query Account --output text
    ```

## Steps

1. **Identify the canonical upstream publisher.** Intent: confirm which module publishes the missing param so you deploy the right thing.

    ```bash
    grep -r "\"/idp/${UPSTREAM}/${PARAM}\"" modules/${UPSTREAM}/ || true
    ```

    Expected outcome: a `SSMRegistry.publish(...)` hit inside `modules/${UPSTREAM}/cdk/`. If no hit, the param name is wrong — re-read the error string and the module's README `## SSM I/O Contract → Published` table.

2. **Source credentials (if not already sourced this shell).** Intent: `deploy.sh` checks credentials but does not source them.

    ```bash
    source scripts/setup-credentials.sh
    ```

    Expected outcome: AWS SDK env vars exported for us-east-2.

3. **Deploy the upstream module.** Intent: re-run the publisher in canonical order so it writes the missing param.

    ```bash
    ./deploy.sh deploy "${UPSTREAM}"
    ```

    Expected outcome: exit 0; stack reaches `CREATE_COMPLETE` / `UPDATE_COMPLETE`; log tee'd to `.deploy-logs/<UTC>/${UPSTREAM}.log`.

4. **Verify the missing param now resolves.** Intent: upstream publish actually landed.

    ```bash
    aws ssm get-parameter --name "/idp/${UPSTREAM}/${PARAM}" --region us-east-2 \
      --query 'Parameter.Value' --output text
    ```

    Expected outcome: a non-empty value (bucket name, ARN, etc.).

5. **Re-run the failed downstream deploy.** Intent: resume the original operator goal.

    ```bash
    ./deploy.sh deploy <module>
    ```

    Expected outcome: precondition check passes; `cdk deploy` proceeds to `CREATE_COMPLETE` / `UPDATE_COMPLETE`.

## Rollback

Not applicable — deploying an upstream module only *adds* resources; it does not modify existing ones. If the upstream deploy itself fails, that is a different failure to triage via `.deploy-logs/<UTC>/${UPSTREAM}.log` and the upstream module's `## Deploy` section.

## Verification

Run the smoke test for the originally failing downstream module — smoke primitives are defined in `tests/smoke/`, dispatched via `tests/smoke/modules/<module>.sh`:

```bash
./deploy.sh smoke <module>
```

Exit 0 confirms full recovery. For quota-gated modules (`alpasim`), exit 10 (`SKIP`) is the expected pass signal — see [alpasim-quota-blocked.md](./alpasim-quota-blocked.md).

## Getting Help

If this runbook doesn't resolve the issue, open a GitHub issue with the failing
command, the relevant `.deploy-logs/<UTC>/<module>.log` excerpt, and the output
of the Pre-checks above.

## Related

- [`docs/DEPLOY.md` §3 Deploy Order](../../DEPLOY.md#3-deploy-order) — canonical upstream→downstream graph.
- [`docs/DEPLOY.md` §6](../../DEPLOY.md#6-troubleshooting-index) — symptom row 1 names this failure.
- [`modules/curate/README.md#ssm-io-contract`](../../../modules/curate/README.md#ssm-io-contract) — most common upstream publisher for `ncore` / `fiftyone`.
- [`modules/ncore/README.md#ssm-io-contract`](../../../modules/ncore/README.md#ssm-io-contract) — upstream publisher for `autolabelling` / `transfer` / `fiftyone`.
- [s3-bucket-retention-cleanup.md](./s3-bucket-retention-cleanup.md) — if redeploy fails on bucket-name collision instead of missing SSM.

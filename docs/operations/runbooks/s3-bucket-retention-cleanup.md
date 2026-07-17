# Runbook — S3 Bucket Retention Cleanup After `cdk destroy`

One-sentence summary: removes S3 buckets intentionally retained by `RemovalPolicy.RETAIN` after a successful `cdk destroy`; applies to `ncore`, `curate`, `alpasim`, `nurec`, `fiftyone`, and `autolabelling`.

## Symptom

`cdk destroy idp-<module>` exits 0, the CloudFormation stack is gone, but one or more S3 buckets still exist. On redeploy, `cdk deploy` fails with:

```
BucketAlreadyOwnedByYou: Your previous request to create the named bucket succeeded and you already own it
```

or listing the buckets shows survivors:

```bash
aws s3api list-buckets --query 'Buckets[?starts_with(Name, `ncore-output-`) || starts_with(Name, `idp-alpasim-`) || starts_with(Name, `idp-curate-`) || starts_with(Name, `idp-nurec-`) || starts_with(Name, `idp-fiftyone-`)].Name' \
  --output text
```

## Scope

Covers: manual teardown of retained buckets after the owning stack has been destroyed, so the bucket name can be reused on redeploy.

Out of scope:

- Buckets that are still owned by a live stack — use the module's `## Destroy` section instead.
- AOSS collection / index deletion (irreversible; handled by `curate` destroy) — see [`modules/curate/README.md#destroy`](../../../modules/curate/README.md#destroy).
- If redeploy is failing because an **upstream** SSM param is missing (not a bucket collision), see [missing-upstream-ssm.md](./missing-upstream-ssm.md).

> ⚠️ **Destructive operation.** Deleting these buckets permanently erases their contents. Confirm you want the data gone before proceeding.

## Pre-checks

Set the target bucket once; remediation is per-bucket.

```bash
export BUCKET=<bucket-name>   # e.g. ncore-output-123456789012-us-east-2
```

1. Bucket exists and you own it:

    ```bash
    aws s3api head-bucket --bucket "${BUCKET}" --region us-east-2
    ```

2. Owning stack is gone (should return `DELETE_COMPLETE` or error `does not exist`):

    ```bash
    aws cloudformation describe-stacks --stack-name "idp-<module>" --region us-east-2 \
      --query 'Stacks[0].StackStatus' --output text 2>&1 | grep -E 'DELETE_COMPLETE|does not exist'
    ```

3. Bucket is not referenced by any `/idp/*` SSM param (prevents deleting a live bucket):

    ```bash
    aws ssm get-parameters-by-path --path /idp/ --recursive --region us-east-2 \
      --query "Parameters[?Value=='${BUCKET}'].Name" --output text
    ```

    Expected outcome: empty output. Any hit means the bucket is still wired into the live pipeline — stop and reassess.

## Steps

1. **Resolve the bucket name via SSM first if the stack is still up.** Intent: never hand-type a bucket name for a live module.

    ```bash
    # Example for ncore:
    aws ssm get-parameter --name /idp/ncore/output-bucket --region us-east-2 \
      --query 'Parameter.Value' --output text
    ```

    Expected outcome: the exact bucket name to set as `${BUCKET}`.

2. **Check bucket versioning status.** Intent: versioned buckets need all versions + delete markers removed, not just current objects.

    ```bash
    aws s3api get-bucket-versioning --bucket "${BUCKET}" --region us-east-2 \
      --query 'Status' --output text
    ```

    Expected outcome: `Enabled`, `Suspended`, or `None` / empty. If `Enabled` or `Suspended`, use step 3b; otherwise use 3a.

3a. **Empty an unversioned bucket.** Intent: `aws s3 rb --force` recursively deletes objects then the bucket itself.

    ```bash
    aws s3 rb "s3://${BUCKET}" --force --region us-east-2
    ```

    Expected outcome: objects deleted, bucket removed. Skip step 4.

3b. **Empty a versioned bucket (all versions + delete markers).** Intent: `aws s3 rb --force` alone does not remove non-current versions.

    ```bash
    aws s3api delete-objects --bucket "${BUCKET}" --region us-east-2 \
      --delete "$(aws s3api list-object-versions --bucket "${BUCKET}" --region us-east-2 \
        --query '{Objects: Versions[].{Key:Key,VersionId:VersionId}}' --output json)" \
      2>/dev/null || true

    aws s3api delete-objects --bucket "${BUCKET}" --region us-east-2 \
      --delete "$(aws s3api list-object-versions --bucket "${BUCKET}" --region us-east-2 \
        --query '{Objects: DeleteMarkers[].{Key:Key,VersionId:VersionId}}' --output json)" \
      2>/dev/null || true
    ```

    Expected outcome: no `Versions` or `DeleteMarkers` remain. Proceed to step 4.

4. **Delete the now-empty versioned bucket.**

    ```bash
    aws s3api delete-bucket --bucket "${BUCKET}" --region us-east-2
    ```

    Expected outcome: no output, exit 0.

5. **Confirm the bucket is gone.**

    ```bash
    aws s3api head-bucket --bucket "${BUCKET}" --region us-east-2 2>&1 | grep -q 'Not Found'
    ```

    Expected outcome: matched; bucket no longer exists.

## Rollback

Not applicable — bucket deletion is irreversible. Rollback is "verify pre-check assertions before running steps 3 and 4." If you need the data back, restore from an external backup (AWS Backup / cross-account replication / off-cloud copy) — none of which this runbook provisions.

For `ncore` specifically: the preferred path is to redeploy with `-c remove_outputs_bucket=true` **and then** destroy, which lets CloudFormation handle the bucket — see [`modules/ncore/README.md#destroy`](../../../modules/ncore/README.md#destroy). This runbook applies when that window has already passed.

## Verification

Redeploy the owning module and run its smoke test — smoke primitives are defined in `tests/smoke/`, dispatched via `tests/smoke/modules/<module>.sh`:

```bash
./deploy.sh deploy <module>
./deploy.sh smoke <module>
```

Smoke exit 0 confirms the bucket was recreated cleanly and downstream SSM wiring resolves.

## Getting Help

If this runbook doesn't resolve the issue, open a GitHub issue with the failing
command, the relevant `.deploy-logs/<UTC>/<module>.log` excerpt, and the output
of the Pre-checks above.

## Related

- [`docs/DEPLOY.md` §6](../../DEPLOY.md#6-troubleshooting-index) — symptom row 4 names this failure.
- [`docs/DEPLOY.md` §7.2 S3 retention caveat](../../DEPLOY.md#72-s3-retention-caveat) — module-by-module retention defaults.
- [`modules/ncore/README.md#destroy`](../../../modules/ncore/README.md#destroy) — `-c remove_outputs_bucket=true` flag behaviour.
- [`modules/alpasim/README.md#destroy`](../../../modules/alpasim/README.md#destroy) — alpasim input/output bucket retention notes.
- [missing-upstream-ssm.md](./missing-upstream-ssm.md) — if redeploy fails on missing SSM param instead of bucket collision.

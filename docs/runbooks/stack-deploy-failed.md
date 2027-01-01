# Runbook: a stack deploy failed

Use this runbook when `pai infra deploy` fails on a stack. If it stops with an `ERROR:` line before it runs `cdk`,
nothing was deployed: do what that line says, then deploy again.

## Symptom

- `pai status` shows the stack in a `ROLLBACK` or `FAILED` state.
- A deploy fails with `… already exists` on a bucket.
- A deploy stops on `leftover S3 Metadata tables`.

## Cause

A resource failed on a quota, a permission, a value in `pai.toml` or a change by hand. Or a bucket, or the S3 Metadata
tables of a deleted bucket, are left from an earlier deployment.

## Steps

1. Find the first resource that failed. The list has the newest event first, so read the earliest event of the failed
   deploy:

    ```bash
    aws cloudformation describe-stack-events --stack-name <stack> --query "StackEvents[?contains(ResourceStatus, 'FAILED')].[Timestamp,LogicalResourceId,ResourceStatusReason]" --output table
    ```

    Fix what it names. Then find your case:

    | What you see | Do |
    |---|---|
    | `UPDATE_ROLLBACK_COMPLETE` | Step 2 |
    | `ROLLBACK_COMPLETE` | Step 3 |
    | `UPDATE_ROLLBACK_FAILED` | Step 4 |
    | `… already exists` on a bucket | Step 5 |
    | `leftover S3 Metadata tables` | Step 6 |

2. Deploy the stack again:

    ```bash
    pai infra deploy <stack>
    ```

    Check: `pai status` shows `CREATE_COMPLETE` or `UPDATE_COMPLETE`, and `pai smoke` shows no FAIL.

3. On `ROLLBACK_COMPLETE`, delete the stack before you deploy it again.

    > **Data loss:** this command has no plan. First
    > [copy the data that you need](../teardown.md#2-copy-results-you-want-to-keep). In a second GPU region, the
    > `<cdk-id>` is `<stack>-<gpu-region>`: the name without the region deletes the stack of the primary GPU region.

    Keep the `enabled` setting of the stack at `true` in `pai.toml`, or CDK does not find it:

    ```bash
    npx cdk destroy <cdk-id> --exclusively
    ```

    Then do step 2.

4. On `UPDATE_ROLLBACK_FAILED`, put the resource back as CloudFormation expects it. Then
   [continue the rollback](https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/using-cfn-updating-stacks-continueupdaterollback.html):

    ```bash
    aws cloudformation continue-update-rollback --stack-name <stack>
    ```

    When the stack shows `UPDATE_ROLLBACK_COMPLETE`, do step 2.

5. If a bucket already exists, check that no stack holds it and that `pai.toml` does not name it.

    > **Data loss:** the deletes of this step are permanent. Copy the data of the bucket first.

    Delete the bucket, its S3 Metadata tables and its KMS key
    ([commands](../teardown.md#6-what-remains-after-cdk-destroy)). Then do step 2.

6. If S3 Metadata tables are left over, delete only the tables and their namespace
   ([commands](../teardown.md#6-what-remains-after-cdk-destroy)). Or set `metadata = false` under `[storage]`. Then do
   step 2.

## Prevention

- Before each deploy, run `pai preflight` and read `pai infra diff`.
- Change the stacks only through CDK, and remove them with `pai infra teardown`.

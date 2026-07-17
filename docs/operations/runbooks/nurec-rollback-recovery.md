# NuRec Rollback Recovery

## Symptom

One of these:

1. `deploy.sh` reports `[nurec] [DEPLOY] cdk deploy failed` with:
   ```
   ChangeSet 'cdk-deploy-change-set' on stack 'idp-nurec-pipeline' failed early validation
   ```
   and the stack is in `REVIEW_IN_PROGRESS` or `ROLLBACK_COMPLETE`.

2. `idp-nurec-pipeline` shows `ROLLBACK_COMPLETE` in `./deploy.sh status`.

3. Re-deploy fails with:
   ```
   Resource of type 'AWS::S3::Bucket' with identifier 'idp-nurec-output-...' already exists.
   ```

---

## Root Cause

NuRec's `SeedNgcSecret` custom resource (a Lambda that seeds the NGC registry auth
secret from SSM) runs at deploy time. If `/idp/credentials/ngc-api-key` is missing
or the Lambda lacks IAM access to read it, the custom resource returns `FAILED` and
CloudFormation rolls the entire stack back.

After a rollback:
- The stack is in `ROLLBACK_COMPLETE` (or `REVIEW_IN_PROGRESS` if a changeset was
  left pending).
- The S3 buckets (`idp-nurec-input-*`, `idp-nurec-output-*`) may still exist on disk
  because they use `RemovalPolicy.RETAIN` — CloudFormation deleted the stack but kept
  the buckets.
- A fresh `cdk deploy` fails immediately because it tries to create buckets that already
  exist.

---

## Pre-checks

```bash
# 1. Confirm the stack state
aws cloudformation describe-stacks \
  --stack-name idp-nurec-pipeline --region us-east-2 \
  --query 'Stacks[0].StackStatus' --output text

# 2. Verify the NGC credential exists
aws ssm get-parameter \
  --name /idp/credentials/ngc-api-key \
  --region us-east-2 \
  --with-decryption \
  --query 'Parameter.Value' --output text | wc -c
# Expected: > 10 chars. If missing, run setup-credentials.sh first.

# 3. Check for orphan buckets
aws s3 ls | grep "idp-nurec"
```

---

## Fix

### Step 1 — Seed the NGC credential (if missing)

```bash
cd <repo-root>
./scripts/setup-credentials.sh \
  --ngc-api-key <YOUR_NGC_API_KEY> \
  --hf-token <YOUR_HF_TOKEN> \
  --key-name <YOUR_KEY_PAIR_NAME> \
  --account-id "$(aws sts get-caller-identity --query Account --output text)" \
  --user-ip <YOUR_IP>/32 \
  --overwrite
```

### Step 2 — Delete the stuck stack

```bash
aws cloudformation delete-stack \
  --stack-name idp-nurec-pipeline \
  --region us-east-2

aws cloudformation wait stack-delete-complete \
  --stack-name idp-nurec-pipeline \
  --region us-east-2
echo "✅ Stack deleted"
```

> **Note:** If the delete itself fails due to orphan resources, see troubleshooting below.

### Step 3 — Remove orphan S3 buckets

```bash
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
for bucket in \
  "idp-nurec-input-${ACCOUNT_ID}-us-east-2" \
  "idp-nurec-output-${ACCOUNT_ID}-us-east-2"; do
  if aws s3 ls "s3://${bucket}" --region us-east-2 &>/dev/null; then
    echo "Emptying and deleting ${bucket}..."
    aws s3 rm "s3://${bucket}" --recursive --region us-east-2
    aws s3 rb "s3://${bucket}" --region us-east-2
  fi
done
echo "✅ Orphan buckets removed"
```

### Step 4 — Redeploy

```bash
./deploy.sh deploy nurec --region us-east-2
```

---

## Rollback

No state was modified before step 1. Steps 2-3 only remove failed/stuck resources.
If step 4 fails again, loop back to step 1 and re-check credentials.

---

## Verification

```bash
# Stack is healthy
aws cloudformation describe-stacks \
  --stack-name idp-nurec-pipeline --region us-east-2 \
  --query 'Stacks[0].StackStatus' --output text
# Expected: CREATE_COMPLETE

# SSM params published
aws ssm get-parameters-by-path --path /idp/nurec --region us-east-2 \
  --query 'Parameters[].Name' --output json
# Expected: input-bucket, output-bucket, state-machine-arn, cluster-name, ...
```

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `delete-stack` fails — stack stuck in `DELETE_FAILED` | A VPC endpoint or ENI is attached. Check CloudFormation events: `aws cloudformation describe-stack-events --stack-name idp-nurec-pipeline --region us-east-2 --query 'StackEvents[?ResourceStatus==\`DELETE_FAILED\`]'`. Delete the blocking resource manually, then retry. |
| Step 3 fails — bucket has versioned objects | Add `--recursive` then delete versions: `aws s3api delete-objects ...` or use the S3 console Empty Bucket button. |
| Step 4 still fails with `SeedNgcSecret FAILED` | The NGC key value is wrong. Verify it works: `docker login nvcr.io --username \$oauthtoken --password <NGC_KEY>`. Update SSM with the correct value and retry. |

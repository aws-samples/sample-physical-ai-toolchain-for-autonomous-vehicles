# Image Builder Trigger — Curate Custom AMI

## When to run this

After deploying `idp-curate-image` for the first time (or after changing the Docker
image or pipeline scripts). The curate pipeline **will not work** until the custom AMI
exists — it falls back to the base DLAMI and emits a deploy-time warning:

```
⚠️  No custom AMI found at /idp/curate/pipeline-ami-id.
⚠️  Pipeline will FAIL at runtime until Image Builder produces a custom AMI.
```

**Estimated time:** 30-45 min on a `g6.4xlarge` builder instance.  
**Cost:** ~$0.50 for the build run (instance auto-terminates when done).

---

## Pre-checks

```bash
# 1. curate/image stack is deployed
aws cloudformation describe-stacks \
  --stack-name idp-curate-image --region us-east-2 \
  --query 'Stacks[0].StackStatus' --output text
# Expected: CREATE_COMPLETE

# 2. Get the pipeline ARN from SSM
PIPELINE_ARN=$(aws ssm get-parameter \
  --name /idp/curate/image-pipeline-arn \
  --region us-east-2 --query 'Parameter.Value' --output text)
echo "Pipeline ARN: $PIPELINE_ARN"
```

---

## Trigger the build

```bash
PIPELINE_ARN=$(aws ssm get-parameter \
  --name /idp/curate/image-pipeline-arn \
  --region us-east-2 --query 'Parameter.Value' --output text)

BUILD=$(aws imagebuilder start-image-pipeline-execution \
  --image-pipeline-arn "$PIPELINE_ARN" \
  --region us-east-2 \
  --query 'imageBuildVersionArn' --output text)

echo "Build started: $BUILD"
```

---

## Monitor progress

```bash
# Check build status (poll every 2 min)
watch -n 120 "aws imagebuilder list-image-pipeline-images \
  --image-pipeline-arn '$PIPELINE_ARN' \
  --region us-east-2 \
  --query 'imageSummaryList[0].{Status:state.status,Reason:state.reason,Date:dateCreated}' \
  --output table"
```

States in order: `BUILDING` → `TESTING` → `DISTRIBUTING` → `AVAILABLE`

Or check the EC2 Image Builder console:  
`https://us-east-2.console.aws.amazon.com/imagebuilder/home?region=us-east-2`

---

## Verify the AMI is registered in SSM

Once status is `AVAILABLE`:

```bash
aws ssm get-parameter \
  --name /idp/curate/pipeline-ami-id \
  --region us-east-2 \
  --query 'Parameter.Value' --output text
# Expected: ami-xxxxxxxxxxxxxxxxx
```

The `AmiParamSeed` custom resource in `idp-curate-image` auto-writes the latest AMI ID
to SSM when a new image becomes `AVAILABLE`. If it doesn't appear within 5 minutes of
the build completing, redeploy the image stack:

```bash
cd <repo-root>
./deploy.sh deploy curate --region us-east-2  # runs all curate stacks including image
```

---

## Rollback

Not applicable — Image Builder only adds a new AMI. The pipeline ASG falls back to the
base DLAMI if no custom AMI exists; existing pipeline runs are unaffected.

---

## Verification

```bash
# 1. Custom AMI is in SSM
AMI=$(aws ssm get-parameter --name /idp/curate/pipeline-ami-id \
  --region us-east-2 --query 'Parameter.Value' --output text)
echo "Custom AMI: $AMI"

# 2. AMI exists in EC2
aws ec2 describe-images --image-ids "$AMI" --region us-east-2 \
  --query 'Images[0].{State:State,Name:Name}' --output table

# 3. Trigger a test pipeline run (optional)
# Start the curate SFN with a minimal test payload:
SFN=$(aws ssm get-parameter --name /idp/curate/pipeline-sfn-arn \
  --region us-east-2 --query 'Parameter.Value' --output text)
aws stepfunctions start-execution \
  --state-machine-arn "$SFN" \
  --input '{"chunk_start":0,"chunk_end":1,"sensors":"all","limit":1}' \
  --region us-east-2
```

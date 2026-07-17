#!/usr/bin/env bash
# Unattended smoke test for fiftyone (dual-stack: workstation + annotation).
# Source of truth: modules/fiftyone/README.md#smoke-test (oracle §3.6).
# AWS-CLI only, ≤30 s, zero operator input. Exit 0 pass, non-0 first-fail.
set -euo pipefail; R=${AWS_DEFAULT_REGION:-us-east-2}
for s in idp-fiftyone idp-fiftyone-annotation; do
  aws cloudformation describe-stacks --stack-name "$s" --region $R \
    --query 'Stacks[0].StackStatus' --output text | grep -qE '^(CREATE|UPDATE)_COMPLETE$'
done
c=$(aws ssm get-parameters-by-path --path /idp/fiftyone/ --recursive --region $R \
  --query 'length(Parameters)' --output text --no-paginate | head -1); [[ "${c:-0}" -ge 3 ]]
sfn=$(aws ssm get-parameter --name /idp/fiftyone/annotation-sfn-arn --region $R \
  --query 'Parameter.Value' --output text); [[ "$sfn" == arn:aws:states:${R}:* ]]
aws stepfunctions describe-state-machine --state-machine-arn "$sfn" --region $R \
  --query 'status' --output text | grep -qx ACTIVE
for b in input-bucket output-bucket; do
  bk=$(aws ssm get-parameter --name /idp/fiftyone/$b --region $R --query 'Parameter.Value' --output text)
  aws s3api head-bucket --bucket "$bk" --region $R
done
# Upstream curate AOSS endpoint resolvability (not a live probe).
aws ssm get-parameter --name /idp/curate/aoss-endpoint --region $R \
  --query 'Parameter.Value' --output text >/dev/null

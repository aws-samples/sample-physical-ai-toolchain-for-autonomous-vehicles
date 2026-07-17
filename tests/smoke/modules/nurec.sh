#!/usr/bin/env bash
# Smoke test for nurec — unattended, AWS-CLI only, ≤30 s.
# Source of truth: modules/nurec/README.md#smoke-test (oracle recipe §3.2).
# If you edit here, update the README in lockstep.
set -euo pipefail; R=${AWS_DEFAULT_REGION:-us-east-2}
aws cloudformation describe-stacks --stack-name idp-nurec-pipeline --region $R \
  --query 'Stacks[0].StackStatus' --output text | grep -qE '^(CREATE|UPDATE)_COMPLETE$'
c=$(aws ssm get-parameters-by-path --path /idp/nurec/ --recursive --region $R \
  --query 'length(Parameters)' --output text --no-paginate | head -1); [[ "${c:-0}" -ge 5 ]]
sfn=$(aws ssm get-parameter --name /idp/nurec/state-machine-arn --region $R \
  --query 'Parameter.Value' --output text); [[ "$sfn" == arn:aws:states:${R}:* ]]
aws stepfunctions describe-state-machine --state-machine-arn "$sfn" --region $R \
  --query 'status' --output text | grep -qx ACTIVE
cl=$(aws ssm get-parameter --name /idp/nurec/cluster-name --region $R --query 'Parameter.Value' --output text)
aws ecs describe-clusters --clusters "$cl" --region $R \
  --query 'clusters[0].status' --output text | grep -qx ACTIVE
for b in input-bucket output-bucket; do
  bk=$(aws ssm get-parameter --name /idp/nurec/$b --region $R --query 'Parameter.Value' --output text)
  aws s3api head-bucket --bucket "$bk" --region $R
done

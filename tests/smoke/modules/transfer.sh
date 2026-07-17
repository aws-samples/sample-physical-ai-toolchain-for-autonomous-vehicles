#!/usr/bin/env bash
# Smoke test for transfer — unattended AWS-CLI-only checks per oracle §3.4.
# Asserts: idp-transfer CFN stack, 7 SSM params, state-machine-arn ACTIVE,
# ECS cluster ACTIVE, 5 S3 buckets (configs/input/model/output/work) exist.
# No SFN start-execution (requires InstanceType input) — covered by E2E validation.
set -euo pipefail; R=${AWS_DEFAULT_REGION:-us-east-2}
aws cloudformation describe-stacks --stack-name idp-transfer --region $R \
  --query 'Stacks[0].StackStatus' --output text | grep -qE '^(CREATE|UPDATE)_COMPLETE$'
c=$(aws ssm get-parameters-by-path --path /idp/transfer/ --recursive --region $R \
  --query 'length(Parameters)' --output text --no-paginate | head -1); [[ "${c:-0}" -ge 7 ]]
sfn=$(aws ssm get-parameter --name /idp/transfer/state-machine-arn --region $R \
  --query 'Parameter.Value' --output text); [[ "$sfn" == arn:aws:states:${R}:* ]]
aws stepfunctions describe-state-machine --state-machine-arn "$sfn" --region $R \
  --query 'status' --output text | grep -qx ACTIVE
cl=$(aws ssm get-parameter --name /idp/transfer/cluster-name --region $R --query 'Parameter.Value' --output text)
aws ecs describe-clusters --clusters "$cl" --region $R \
  --query 'clusters[0].status' --output text | grep -qx ACTIVE
for b in configs-bucket input-bucket model-bucket output-bucket work-bucket; do
  bk=$(aws ssm get-parameter --name /idp/transfer/$b --region $R --query 'Parameter.Value' --output text)
  aws s3api head-bucket --bucket "$bk" --region $R
done

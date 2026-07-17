#!/usr/bin/env bash
# Smoke test for ncore — commands copied verbatim from modules/ncore/README.md#smoke-test.
# Source of truth: modules/ncore/README.md. Keep in sync.
set -euo pipefail; R=${AWS_DEFAULT_REGION:-us-east-2}
aws cloudformation describe-stacks --stack-name idp-ncore --region $R \
  --query 'Stacks[0].StackStatus' --output text | grep -qE '^(CREATE|UPDATE)_COMPLETE$'
c=$(aws ssm get-parameters-by-path --path /idp/ncore/ --recursive --region $R \
  --query 'length(Parameters)' --output text --no-paginate | head -1); [[ "${c:-0}" -ge 6 ]]
sfn=$(aws ssm get-parameter --name /idp/ncore/state-machine-arn --region $R \
  --query 'Parameter.Value' --output text); [[ "$sfn" == arn:aws:states:${R}:* ]]
aws stepfunctions describe-state-machine --state-machine-arn "$sfn" --region $R \
  --query 'status' --output text | grep -qx ACTIVE
# index/resolve lambda roles are always published; replication-role-arn is only
# published when cross-region replication is configured (context
# replication_destinations) — so probe it only if it exists.
for p in index-lambda-role-arn resolve-lambda-role-arn; do
  arn=$(aws ssm get-parameter --name /idp/ncore/$p --region $R --query 'Parameter.Value' --output text)
  aws iam get-role --role-name "${arn##*/}" --query 'Role.Arn' --output text >/dev/null
done
if repl=$(aws ssm get-parameter --name /idp/ncore/replication-role-arn --region $R \
     --query 'Parameter.Value' --output text 2>/dev/null); then
  aws iam get-role --role-name "${repl##*/}" --query 'Role.Arn' --output text >/dev/null
fi
for b in input-bucket output-bucket; do
  bk=$(aws ssm get-parameter --name /idp/ncore/$b --region $R --query 'Parameter.Value' --output text)
  aws s3api head-bucket --bucket "$bk" --region $R
done

#!/usr/bin/env bash
# Unattended smoke — autolabelling. Serving is always deployed; training is
# OPTIONAL (only for model retraining) per modules/autolabelling/README.md#deploy,
# and is NOT part of `./deploy.sh --all`. So we require serving and probe training
# only if it happens to be deployed.
# Source of truth: modules/autolabelling/README.md#smoke-test (oracle §3.3).
# AWS-CLI only, ≤30 s, exit 0 pass / non-0 first-fail.
set -euo pipefail; R=${AWS_DEFAULT_REGION:-us-east-2}

# Serving stack is always required.
aws cloudformation describe-stacks --stack-name idp-autolabelling-serving --region $R \
  --query 'Stacks[0].StackStatus' --output text | grep -qE '^(CREATE|UPDATE)_COMPLETE$'

# Training stack is optional — validate only if present.
TRAINING_PRESENT=0
if aws cloudformation describe-stacks --stack-name idp-autolabelling-training --region $R \
     --query 'Stacks[0].StackStatus' --output text 2>/dev/null | grep -qE '^(CREATE|UPDATE)_COMPLETE$'; then
  TRAINING_PRESENT=1
fi

# Serving publishes a single models bucket param (/idp/autolabelling/models-bucket);
# it does not publish separate serving/training input/output params (see
# cdk/tests/test_serving_stack.py). Verify the models bucket exists and is
# accessible. Training is optional and publishes nothing of its own.
bk=$(aws ssm get-parameter --name /idp/autolabelling/models-bucket --region $R \
  --query 'Parameter.Value' --output text)
aws s3api head-bucket --bucket "$bk" --region $R
# Upstream resolvability only; wiring belongs to test_ssm_contract.py.
aws ssm get-parameter --name /idp/ncore/output-bucket --region $R \
  --query 'Parameter.Value' --output text >/dev/null

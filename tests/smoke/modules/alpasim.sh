#!/usr/bin/env bash
# Unattended smoke for alpasim — verbatim from modules/alpasim/README.md#smoke-test
# (oracle recipe §3.5). Quota-aware: asserts ASG existence always; asserts
# DesiredCapacity==1 only when IDP_ALLOW_ALPASIM=1 (operator opt-in past
# EC2 G/VT vCPU quota L-DB2E81BA). Dispatcher short-circuits to exit 10
# unless the gate is set.

set -euo pipefail; R=${AWS_DEFAULT_REGION:-us-east-2}
aws cloudformation describe-stacks --stack-name idp-alpasim --region $R \
  --query 'Stacks[0].StackStatus' --output text | grep -qE '^(CREATE|UPDATE)_COMPLETE$'
c=$(aws ssm get-parameters-by-path --path /idp/alpasim/ --recursive --region $R \
  --query 'length(Parameters)' --output text --no-paginate | head -1); [[ "${c:-0}" -ge 5 ]]
asg=$(aws ssm get-parameter --name /idp/alpasim/asg-name --region $R --query 'Parameter.Value' --output text)
n=$(aws autoscaling describe-auto-scaling-groups --auto-scaling-group-names "$asg" --region $R \
  --query 'length(AutoScalingGroups)' --output text); [[ "$n" -eq 1 ]]
# Quota gate L-DB2E81BA: assert desired=1 only when operator opts in; else desired=0 OK.
if [[ "${IDP_ALLOW_ALPASIM:-}" == "1" ]]; then
  d=$(aws autoscaling describe-auto-scaling-groups --auto-scaling-group-names "$asg" --region $R \
    --query 'AutoScalingGroups[0].DesiredCapacity' --output text); [[ "$d" -eq 1 ]]
fi
sg=$(aws ssm get-parameter --name /idp/alpasim/security-group-id --region $R --query 'Parameter.Value' --output text)
[[ "$sg" == sg-* ]]
for b in input-bucket output-bucket; do
  bk=$(aws ssm get-parameter --name /idp/alpasim/$b --region $R --query 'Parameter.Value' --output text)
  aws s3api head-bucket --bucket "$bk" --region $R
done

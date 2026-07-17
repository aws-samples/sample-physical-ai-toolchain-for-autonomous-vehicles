# Runbook — alpasim Quota Blocked on `L-DB2E81BA`

> Valid while EC2 G/VT On-Demand vCPU quota `L-DB2E81BA` is pending approval in us-east-2. Becomes a historical reference once the quota lands.

One-sentence summary: resolves the state where `idp-alpasim` deploys successfully but the ASG cannot launch a `g6e.12xlarge` because the EC2 G/VT On-Demand vCPU quota is at 0; applies to `alpasim` only.

## Symptom

`./deploy.sh deploy alpasim` exits 0, CloudFormation reports `CREATE_COMPLETE`, but:

- `./deploy.sh smoke alpasim` returns exit 10 (`SKIP`, reason `quota:L-DB2E81BA`).
- `aws autoscaling describe-auto-scaling-groups` shows the alpasim ASG with `DesiredCapacity=1` but `Instances=[]`.
- ASG scaling activities include a failure of the form:

    ```
    Could not launch On-Demand Instances. VcpuLimitExceeded - You have requested more vCPU capacity than your current vCPU limit ... for instance bucket G allows.
    ```

## Scope

Covers: the quota-pending lifecycle from initial deploy through approval and first-instance launch.

Out of scope:

- Other quota codes (Fargate `L-1216C47A`, curate/nurec GPU `L-DB2E81BA`) — see [`docs/DEPLOY.md` §2](../../DEPLOY.md#2-prerequisites).
- Bootstrap / userdata failures after the instance *does* launch — those are out of scope for this infra runbook and covered by module Known Limits.
- If `cdk deploy` itself fails (stack not `CREATE_COMPLETE`), this is not the right runbook — check `.deploy-logs/<UTC>/alpasim.log`.

## Pre-checks

1. Stack deployed successfully:

    ```bash
    aws cloudformation describe-stacks --stack-name idp-alpasim --region us-east-2 \
      --query 'Stacks[0].StackStatus' --output text
    ```

    Expected outcome: `CREATE_COMPLETE` or `UPDATE_COMPLETE`.

2. ASG exists but has no instances:

    ```bash
    ASG=$(aws ssm get-parameter --name /idp/alpasim/asg-name --region us-east-2 \
      --query 'Parameter.Value' --output text)
    aws autoscaling describe-auto-scaling-groups --auto-scaling-group-names "${ASG}" \
      --region us-east-2 \
      --query 'AutoScalingGroups[0].{Desired:DesiredCapacity,Instances:length(Instances)}'
    ```

    Expected outcome: `{"Desired": 1, "Instances": 0}`.

3. Quota currently at 0 (confirms the block is `L-DB2E81BA`):

    ```bash
    aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA \
      --region us-east-2 --query 'Quota.Value' --output text
    ```

    Expected outcome: `0.0` (or any value `<96`).

4. Most recent scaling activity names a vCPU limit error:

    ```bash
    aws autoscaling describe-scaling-activities --auto-scaling-group-name "${ASG}" \
      --region us-east-2 --max-items 1 \
      --query 'Activities[0].StatusMessage' --output text
    ```

    Expected outcome: string contains `VcpuLimitExceeded` or `vCPU limit`.

## Steps

1. **Check whether a quota-increase request is already open.** Intent: avoid duplicate requests.

    ```bash
    aws service-quotas list-requested-service-quota-change-history \
      --service-code ec2 --region us-east-2 \
      --query "RequestedQuotas[?QuotaCode=='L-DB2E81BA'].{Status:Status,Desired:DesiredValue,Id:Id}" \
      --output table
    ```

    Expected outcome: either an empty list (go to step 2) or an entry with `Status=PENDING` / `CASE_OPENED` (skip to step 3).

2. **Submit a quota-increase request to ≥96 vCPU.** Intent: 48 vCPU for one `g6e.12xlarge` + 2× headroom for replacement / rolling updates, matching the root `README.md` Prerequisites Tier 2 table.

    ```bash
    aws service-quotas request-service-quota-increase \
      --service-code ec2 --quota-code L-DB2E81BA \
      --desired-value 96 --region us-east-2
    ```

    Expected outcome: JSON response with `RequestedQuota.Status=PENDING` and a `CaseId`. Record the case id.

3. **Wait for approval.** Intent: quota increases are AWS-side and typically take hours to days; no client-side action hurries them.

    ```bash
    aws service-quotas get-requested-service-quota-change --request-id <Id> --region us-east-2 \
      --query 'RequestedQuota.Status' --output text
    ```

    Expected outcome: eventually `APPROVED`. Until then, `./deploy.sh smoke alpasim` continues to return exit 10 (non-fatal in `--all` runs).

4. **Once approved, force an ASG launch attempt.** Intent: ASG re-evaluates capacity on activity; nudging `desired` guarantees a fresh launch try.

    ```bash
    aws autoscaling set-desired-capacity --auto-scaling-group-name "${ASG}" \
      --desired-capacity 0 --region us-east-2
    aws autoscaling set-desired-capacity --auto-scaling-group-name "${ASG}" \
      --desired-capacity 1 --region us-east-2
    ```

    Expected outcome: within ~2 min, `describe-auto-scaling-groups` shows 1 instance in `Lifecycle=InService`.

5. **Confirm the instance launched.**

    ```bash
    aws autoscaling describe-auto-scaling-groups --auto-scaling-group-names "${ASG}" \
      --region us-east-2 \
      --query 'AutoScalingGroups[0].Instances[].{Id:InstanceId,State:LifecycleState,Health:HealthStatus}'
    ```

    Expected outcome: one entry with `State=InService` and `Health=Healthy`.

## Rollback

Not applicable — all remediation here is either a one-way quota request (no-op if unused) or a benign ASG desired-capacity nudge. If the instance launches but bootstrap fails, terminate via:

```bash
aws autoscaling set-desired-capacity --auto-scaling-group-name "${ASG}" \
  --desired-capacity 0 --region us-east-2
```

and triage bootstrap separately.

## Verification

Smoke primitives are defined in `tests/smoke/`, dispatched via `tests/smoke/modules/alpasim.sh`. Once quota has been approved and the instance is `InService`:

```bash
IDP_ALLOW_ALPASIM=1 ./deploy.sh smoke alpasim
```

Exit 0 confirms `DesiredCapacity=1` is satisfied. Before approval, the expected pass signal is exit 10 with `DesiredCapacity=1 / Instances=0`.

## Getting Help

If this runbook doesn't resolve the issue, open a GitHub issue with the failing
command, the relevant `.deploy-logs/<UTC>/<module>.log` excerpt, and the output
of the Pre-checks above.

## Related

- [`docs/DEPLOY.md` §2 Prerequisites (service quotas)](../../DEPLOY.md#2-prerequisites) — quota table lists `L-DB2E81BA` as BLOCKED.
- [`docs/DEPLOY.md` §6](../../DEPLOY.md#6-troubleshooting-index) — symptom row 2 names this failure.
- [`modules/alpasim/README.md#known-limits`](../../../modules/alpasim/README.md#known-limits) — quota-block lifecycle.
- [`modules/alpasim/README.md#smoke-test`](../../../modules/alpasim/README.md#smoke-test) — `IDP_ALLOW_ALPASIM=1` opt-in semantics.
- [missing-upstream-ssm.md](./missing-upstream-ssm.md) — if `alpasim` bootstrap fails reading `/idp/nurec/*` runtime secrets (runtime SSM, not deploy-time).

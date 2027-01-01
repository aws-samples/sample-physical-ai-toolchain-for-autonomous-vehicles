# Runbook: GPU quota blocked

Use this runbook when the vCPU quota of your account is too small for a GPU instance. If the quota is large enough but
AWS has no free instance, see [gpu-capacity-exhausted.md](gpu-capacity-exhausted.md).

## Symptom

- A launch or an execution (`Ec2LaunchFailed`) stops with `VcpuLimitExceeded: …`.
- A `pai-auto-gpu` Batch job stays `RUNNABLE`, and the `PhysicalAiAutoOps` dashboard shows 0 GPU vCPUs in use.

## Cause

AWS limits the vCPUs that run at the same time. Each region has its own quota for each instance family, and one each
for Spot and On-Demand:

| Quota code | Quota |
|---|---|
| `L-DB2E81BA` | Running On-Demand G and VT instances |
| `L-3819A6DF` | All G and VT Spot Instance Requests |
| `L-417A185B` | Running On-Demand P instances |
| `L-7212CCBC` | All P Spot Instance Requests |

## Steps

1. Read the quotas and the running instances:

    ```bash
    pai preflight --region <region>
    aws ec2 describe-instances --region <region> --filters Name=instance-state-name,Values=pending,running --query "Reservations[].Instances[].[InstanceType,InstanceLifecycle]" --output text
    ```

2. Calculate the total that you need: the vCPUs of the largest type that you launch (48 for `g6e.12xlarge`) and the
   vCPUs that already run in the same family, on Spot or On-Demand.

3. Check that no request is open:

    ```bash
    aws service-quotas list-requested-service-quota-change-history --service-code ec2 --region <region>
    ```

    Then request the total, once with the Spot code and once with the On-Demand code of the family. This command
    changes the account and has no plan. Ask the account owner first:

    ```bash
    aws service-quotas request-service-quota-increase --service-code ec2 --quota-code <code> --desired-value <total> --region <region>
    ```

4. An approval can take days. While you wait, you can launch in another region ([multi-region.md](../multi-region.md)).
   That region bills its idle cost until you tear it down. A teardown without `--keep-data` deletes its artifacts
   bucket.

5. Check: `pai preflight --region <region>` shows PASS for the quota, and the quota minus the vCPUs in use covers the
   type.

## Prevention

Request the Spot and On-Demand quotas of a region before its first launch.

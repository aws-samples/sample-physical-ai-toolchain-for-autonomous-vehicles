# Runbook: GPU capacity exhausted (Spot and On-Demand)

Use this runbook when AWS has no free GPU instance for a run, or takes a Spot instance back. For `VcpuLimitExceeded`,
see [gpu-quota-blocked.md](gpu-quota-blocked.md).

## Symptom

- The launcher ends with `ERROR: no capacity for: <types> (last error: …). Retry later.`
- A Batch job stays `RUNNABLE`, or a Step Functions execution fails with `Ec2LaunchFailed`.
- Spot reclaimed a run: `Server.SpotInstanceTermination`, or `Host EC2 … terminated` on Batch.

## Cause

AWS has no free instance of these types in the region. The launch tries each type in each Availability Zone (AZ), on
Spot and then On-Demand. It tries again for about an hour, and nothing bills while it waits. After a Spot reclaim, a run
starts once more by itself ([Spot resume](../orchestration.md#spot-resume)).

## Steps

1. Find the fix for your case:

    | To | Do |
    |---|---|
    | Use another instance size | Steps 2 and 3 |
    | Continue a run that Spot reclaimed | Step 7 |
    | Free a job that stays `RUNNABLE` in the queue `pai-auto-gpu` | Step 5 |
    | Run in another region | Step 4 |
    | Run at a fixed time | Step 6 |

2. Check that the region offers the type, and that `pai status` shows no other run that uses it:

    ```bash
    aws ec2 describe-instance-type-offerings --location-type availability-zone --filters Name=instance-type,Values=<type> --query "InstanceTypeOfferings[].Location" --output text
    ```

3. Launch again with the types of the error and more sizes of the same GPU, if the stage allows them:

    ```bash
    pai launch <stage> <the same parameters> --types g7e.2xlarge --types g7e.4xlarge --types g7e.8xlarge
    ```

4. Try a second GPU region ([multi-region.md](../multi-region.md)). It bills its idle cost until you tear it down. A
   teardown without `--keep-data` deletes its artifacts bucket.

5. A job in the queue `pai-auto-gpu` does not move to On-Demand when Spot has no capacity. Cancel it. This command has
   no plan:

    ```bash
    aws batch cancel-job --job-id <job-id> --reason spot
    ```

    Then start the run again with `pai launch <stage>` and `--backend batch` or `--orch ec2`.

6. Reserve capacity, and tag the reservation `Project=pai-auto` ([how](../components.md#capacity-and-regions)). A
   reservation bills, used or not. You pay a Capacity Block in advance, with no refund. Launch into it without
   `--types`:

    ```bash
    pai launch <stage> --reservation <cr-id>
    ```

7. If Spot reclaimed every attempt, some stages can continue from what they saved. Start another run:

    ```bash
    pai launch <stage> <the same parameters> --resume-from <run-id>
    ```

    | Stage | Can continue |
    |---|---|
    | `nurec`, `autolabel-train` | Yes, unless you gave `--no-resume` |
    | `alpagym` | If you gave `--resume-ckpt` |
    | NVIDIA Alpamayo bench (`alpamayo-bench`) | A fine-tuning bench, if you gave `--alpamayo-save-steps` ([how](../components.md#continue-a-bench-after-a-spot-interruption)) |

8. Check: `pai runs watch <stage>/<run-id>` shows that the attempt started.

## Prevention

- Reserve capacity for a run that must start at a fixed time. For HyperPod, use Flexible Training Plans.
- Cancel the queued Batch jobs that you do not need: Batch starts instances for them.

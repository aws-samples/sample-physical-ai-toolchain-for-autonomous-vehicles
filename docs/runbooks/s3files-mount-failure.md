# Runbook: the shared cache does not mount

Use this runbook when a run or the desktop starts without the shared cache of models and packages. The run still works,
but it downloads its models again through the NAT gateway, which can bill for tens of GB.

## Symptom

- The runner log (`pai runs logs <stage>/<run-id> --head`) has `continuing without cache` or `no cache`.
- A deploy of `PhysicalAiAutoBase` fails with
  `Mount targets are not supported in the provided subnet's availability zone`.
- The desktop log has `[runs] WARNING: could not mount fs-…`.

## Cause

| What you see | Cause | Fix |
|---|---|---|
| `no S3 Files cache configured in this region` | The cache is off, or not deployed | Steps 1 and 2 |
| `Mount targets are not supported …` | Amazon S3 Files does not support the Availability Zone (AZ) | Step 3 |
| `amazon-efs-utils install failed` | The mount helper did not install | Step 4 |
| `mount of fs-… failed`, `could not mount fs-…` | The AZ has no mount target, or a security group rule is missing | Steps 5 and 6 |

## Steps

1. Check that the cache is deployed:

    ```bash
    pai smoke
    ```

    Check: it shows `/pai-auto/base/cache-fs-id exists` and `/pai-auto/base/runs-fs-id exists`. If the cache is off, it
    shows `S3 Files disabled`.

2. If the cache is off, remove `enabled = false` under `[tools.cache]` in `pai.toml`. Then deploy all stacks, because
   each one gets its permission to mount at its own deploy:

    ```bash
    pai infra deploy --all
    ```

3. If the deploy failed, read the subnet of the failed mount target, then the ID of its AZ:

    ```bash
    aws cloudformation describe-stack-events --stack-name PhysicalAiAutoBase --query "StackEvents[?ResourceType=='AWS::S3Files::MountTarget' && ResourceStatus=='CREATE_FAILED'].ResourceProperties" --output text
    aws ec2 describe-subnets --subnet-ids <subnet-id> --query "Subnets[0].AvailabilityZoneId" --output text
    ```

    Add the AZ ID to `pai.toml`, and deploy again. Runs in this AZ then work without the cache. Your list replaces the
    built-in one, so if `us-east-1` is a GPU region, also list `use1-az3`:

    ```toml
    [tools.cache]
    skip_azs = ["<az-id>"]
    ```

4. If the mount helper did not install, check that the instance can reach the internet on port 443. On the desktop, read
   the log of the install:

    ```bash
    pai desktop ssh -- tail -50 /tmp/efs-utils-install.log
    ```

    For a `sha256 mismatch`, see [Debugging](../pinned-dependencies.md#debugging).

5. If the mount failed, compare the AZ of the instance with the AZs of the mount targets. The first command prints
   `<mount-target-sg>`:

    ```bash
    aws cloudformation describe-stack-resources --stack-name PhysicalAiAutoBase --query "StackResources[?starts_with(LogicalResourceId, 'CacheMountTargetSg') && ResourceType=='AWS::EC2::SecurityGroup'].PhysicalResourceId" --output text
    aws ec2 describe-network-interfaces --filters Name=group-id,Values=<mount-target-sg> --query "NetworkInterfaces[].AvailabilityZone" --output text
    aws ec2 describe-instances --instance-ids <instance-id> --query "Reservations[0].Instances[0].Placement.AvailabilityZone" --output text
    ```

    If the AZ of the instance is not in the list, runs in that AZ have no cache. You can stop here.

6. If the AZ has a mount target, check the security group rules for TCP port 2049:

    ```bash
    aws ec2 describe-security-group-rules --filters Name=group-id,Values=<mount-target-sg>,<instance-sg> --query "SecurityGroupRules[?FromPort==\`2049\`].[GroupId,IsEgress,ReferencedGroupInfo.GroupId]" --output text
    ```

    There must be two rules. Add a missing one with the command of its row:

    | Rule | Command |
    |---|---|
    | Into `<mount-target-sg>`, from `<instance-sg>` | `aws ec2 authorize-security-group-ingress` |
    | Out of `<instance-sg>`, to `<mount-target-sg>` | `aws ec2 authorize-security-group-egress` |

7. Check: the next run logs `[cache] mounted fs-… at /mnt/cache`, or `read-only at /mnt/cache-shared`.

## Prevention

- Load your credentials (`. ./.env`) before each deploy. CDK needs them to find the AZs of `skip_azs`.
- Do not change the security groups by hand. A deploy does not restore a rule that you removed.

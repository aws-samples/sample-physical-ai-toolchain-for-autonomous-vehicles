# Tear down and clean up

How to remove the deployment, so that it stops billing, with or without your data. If you deployed to more than one
region ([multi-region.md](multi-region.md)), repeat the steps for each region.

| To | Do |
|---|---|
| Remove everything | [Scripted teardown](#scripted-teardown) |
| Remove everything but your data | [Scripted teardown](#scripted-teardown) with `--keep-data` |
| Deploy again on the data that you kept | [Keep the data and deploy again](#keep-the-data-and-deploy-again) |
| Finish by hand a teardown that stopped, or remove one stack | Sections [0](#0-find-what-is-deployed-and-running) to [7](#7-verify-nothing-is-left-running) |

## Scripted teardown

`pai infra teardown` does the steps of sections 0 to 7 in order, except two that you do yourself: copy results
([§2](#2-copy-results-you-want-to-keep)) and cancel the Capacity Reservations that you made
([§1](#1-stop-running-work)).

> **Data loss:** both teardowns stop all running work and delete resources that you cannot get back. Save what you need
> from them first.

| What you have | Teardown | With `--keep-data` |
|---|---|---|
| GPU desktops and their disks | Deleted | Deleted |
| MLflow App, with its experiment records | Deleted | Deleted |
| Search index | Deleted | Deleted. Build it again with `pai search embed` |
| Stored Hugging Face and NGC tokens | Deleted | Deleted |
| Container images in the image caches | Deleted | Deleted |
| Logs of the removed stacks | Deleted | Deleted |
| Data buckets: your drives, clips and run results, with every version | **Deleted** | Kept |
| KMS keys of the buckets | **Deleted** after 7 days | Kept |
| Lineage tables and S3 Metadata tables | **Deleted** | Kept |
| Desktop AMIs | **Deleted** | Kept |
| A network, buckets and keys that you brought yourself | Kept | Kept |

1. If `pai.toml` sets `[stages.hyperpod] worker`, comment that line out. Some instance types, for example
   `ml.p4d.24xlarge`, make every destroy fail.
2. Read the plan. To keep your data, add `--keep-data` here and in the next step:

   ```bash
   pai infra teardown --region <region>
   ```

3. Start it in your own terminal. Before it deletes anything, it asks you to type a sentence with the account, the
   region and the date. With `--keep-data`, it asks for the region name only:

   ```bash
   pai infra teardown --region <region> --yes
   ```

4. Check that nothing is left ([§7](#7-verify-nothing-is-left-running)).

In a script, `--keep-data --confirm-region <region>` answers the question. A teardown that deletes the data always needs
a person at a terminal.

## 0. Find what is deployed and running

`pai status --regions <gpu-region>,<data-lake-region>` lists what runs and bills.

## 1. Stop running work

- First stop the running Step Functions executions, which start jobs and instances:

    ```bash
    aws stepfunctions list-state-machines --query "stateMachines[?starts_with(name,'pai-auto')].stateMachineArn"
    aws stepfunctions list-executions --state-machine-arn <state-machine-arn> --status-filter RUNNING --query "executions[].executionArn"
    aws stepfunctions stop-execution --execution-arn <execution-arn>
    ```

- Cancel the queued Batch jobs (`aws batch cancel-job`) and terminate the running ones (`terminate-job`).
- Terminate the instances of the GPU runs ([billing guards](limits.md#how-the-guards-work)).
- Save the files of each desktop, then end it with `pai desktop stop` (`pai desktop terminate` for a persistent one
  and its disks).
- Stop the builds of `pai-auto-cache-fill` and `pai-auto-lake-cache-fill` (`aws codebuild stop-build`).
- An On-Demand Capacity Reservation that you made bills until you cancel it
  (`aws ec2 describe-capacity-reservations` lists them).

## 2. Copy results you want to keep

GPU outputs are under `runs/` in the artifacts bucket of their region. With `--keep-data`, the buckets stay, and you
need no copy.

> **Confidential data:** Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA
> Confidential Information. If you export them, your own licence agreement with NVIDIA applies
> ([licence notes](../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

Copy the results of a second GPU region to a region that you keep. The copy bills as data transfer
between regions:

```bash
aws s3 sync s3://<second-artifacts-bucket>/runs/ s3://<artifacts-bucket>/runs/ --source-region <second-region> --region <primary-region>
```

## 3. Destroy stacks with out-of-band resources first

Run each `cdk destroy` in the checkout with the deployment's `pai.toml`. CDK can destroy a stack only while its
`enabled` setting is `true`, so turn a part off after you destroy it. `PhysicalAiAutoLakeCacheFill` also needs
`[stages.captions]` on, and `PhysicalAiAutoSearchRuntime` needs `[stages.search]` on.

> **Data loss:** the next commands delete the lineage tables and the search index. Export the tables that you need
> first.

Before you destroy `PhysicalAiAutoLineage`, empty its table bucket:

```bash
TB=arn:aws:s3tables:<region>:<account>:bucket/pai-auto-lineage-<account>-<region>
aws s3tables list-tables --table-bucket-arn $TB
aws s3tables delete-table --table-bucket-arn $TB --namespace lineage --name <table>
aws s3tables delete-namespace --table-bucket-arn $TB --namespace lineage
```

Then run:

```bash
npx cdk destroy PhysicalAiAutoHyperPod PhysicalAiAutoSearchRuntime --exclusively
```

```bash
npx cdk destroy PhysicalAiAutoSearch PhysicalAiAutoLineage PhysicalAiAutoLakeCacheFill --exclusively
```

If `PhysicalAiAutoSearchRuntime` fails with `DependencyViolation`, wait up to 8 hours and retry.

## 4. Destroy the GPU side (per region)

In each region, set `AWS_REGION`, `AWS_DEFAULT_REGION` and `[global] gpu_regions = ["<region>"]` to that region.
Restore them after the teardown.

> **Data loss:** `PhysicalAiAutoTracking` deletes the MLflow App and its copy of the results. `PhysicalAiAutoBase`
> deletes the ECR image caches and the S3 Files file system. `cache/` stays in the artifacts bucket.

```bash
npx cdk destroy --exclusively \
  PhysicalAiAutoTracking PhysicalAiAutoScenario PhysicalAiAutoOps PhysicalAiAutoOrchestration PhysicalAiAutoCacheFill \
  PhysicalAiAutoDesktop PhysicalAiAutoGpuBatch PhysicalAiAutoCurate PhysicalAiAutoAutolabel PhysicalAiAutoAnnotation \
  PhysicalAiAutoAutolabelTrain PhysicalAiAutoTransferMultiview PhysicalAiAutoCosmos3 PhysicalAiAutoAlpamayoExport \
  PhysicalAiAutoRolloutJudge PhysicalAiAutoTransfer PhysicalAiAutoNuRec PhysicalAiAutoAlpamayo PhysicalAiAutoAlpaSim
```

```bash
npx cdk destroy --exclusively PhysicalAiAutoBase
```

## 5. Destroy the ingest side (data-lake region)

```bash
npx cdk destroy --exclusively PhysicalAiAutoIngest PhysicalAiAutoQuery
```

To [deploy again on the same data](#keep-the-data-and-deploy-again), destroy only `PhysicalAiAutoNetwork` below.
Otherwise, in each region, note the key ARNs for §6, then destroy the storage stacks and the network:

```bash
aws ssm get-parameters-by-path --path /pai-auto/ --recursive --query "Parameters[?ends_with(Name,'key-arn')].[Name,Value]" --output text
```

```bash
npx cdk destroy --exclusively PhysicalAiAutoArtifacts PhysicalAiAutoDataLake
```

```bash
npx cdk destroy --exclusively PhysicalAiAutoNetwork
```

If the network destroy fails on a security group or endpoint of GuardDuty or of an
[old compute environment](limits.md#changing-a-limit), delete it and destroy again.

## 6. What remains after `cdk destroy`

These resources stay after a manual `cdk destroy`, and bill until you delete them by hand. `pai infra teardown` without
`--keep-data` deletes the buckets, keys and tables only when it also destroys their stack, and the AMIs only when no
stack is left.

- The buckets `pai-auto-{datalake,restricted,artifacts}-<account>-<region>-an` and their access-log buckets.
- Their KMS keys, each with a fee. Objects stay readable only while their key exists.
- The S3 Metadata tables (`journal`, `inventory`) of the buckets.
- The desktop AMIs, their snapshots and `/pai-auto/desktop/ami-id`.

`CDKToolkit`, an attached VPC and the buckets and keys that you brought stay.

> **Data loss:** these deletes are permanent. Check each name first.

Empty each bucket ("Empty bucket" in the S3 console deletes every version), then run these lines in order:

```bash
aws s3api delete-bucket --bucket <bucket>
aws s3tables delete-table --table-bucket-arn arn:aws:s3tables:<region>:<account>:bucket/aws-s3 --namespace b_<bucket> --name <table>
aws s3tables delete-namespace --table-bucket-arn arn:aws:s3tables:<region>:<account>:bucket/aws-s3 --namespace b_<bucket>
aws kms schedule-key-deletion --key-id <key-id> --pending-window-in-days 7
aws ec2 deregister-image --image-id <ami-id>
aws ec2 delete-snapshot --snapshot-id <snapshot-id>
aws ssm delete-parameter --name /pai-auto/desktop/ami-id
```

## 7. Verify nothing is left running

```bash
pai status --regions <data-lake-region>,<gpu-region>,<second-gpu-region>
```

Check: the output ends with `Summary: nothing deployed or billing in <regions>`. After a teardown with `--keep-data`, it
lists only the stacks that stay ([below](#keep-the-data-and-deploy-again)). It never lists the resources of §6.

## Keep the data and deploy again

`--keep-data` keeps the storage stacks (`PhysicalAiAutoDataLake`, `PhysicalAiAutoArtifacts`) with their buckets, KMS
keys and parameters, and the desktop AMIs. They [go on billing](cost-model.md#idle-floor-per-region).

If you turned on lineage and its table bucket has tables, `PhysicalAiAutoLineage`, `PhysicalAiAutoIngest` and the
network stay too, so Neptune and the NAT gateway bill. To remove them, export and delete the lineage tables
([§3](#3-destroy-stacks-with-out-of-band-resources-first)), then run the teardown with `--keep-data` again.

To deploy again on the kept data:

1. Deploy. With more than one region, deploy from the data-lake region with the original `gpu_regions`:

   ```bash
   pai infra deploy --region <region> --all
   ```

2. [Store the tokens and fill the cache](deploy-and-run.md#4-store-the-tokens-and-fill-the-cache) again. Until the fill
   ends, captions are not stored.
3. If you use search, build its index again with `pai search embed`.
4. Check: `pai smoke --region <region>` shows no `FAIL`.

To delete the kept data too, run the teardown again without `--keep-data`.

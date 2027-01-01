# Optional parts and commands

Parts and commands that the [guide](deploy-and-run.md) does not use: more stages, the lineage graph, captions on a
cluster, experiment tracking, and starting NVIDIA Cosmos when GPUs are scarce.

## More commands

| Command | What it does | More |
|---|---|---|
| `pai launch curate` | Splits videos at scene cuts, then captions and embeds the clips | [curate.md](curate.md) |
| `pai launch autolabel` | Finds the other road users in lidar data | [autolabel.md](autolabel.md) |
| `pai launch transfer --clips-prefix <folder>` | Makes variants of each clip in a folder | [Cosmos](components.md#stage-5-quality-gate) |
| `pai launch transfer-mv --clip-id <clip-uuid>` | Makes variants of several cameras together | [Cosmos](components.md#stage-5-quality-gate) |
| `pai launch cosmos3` | Predicts how a scene goes on, with NVIDIA Cosmos 3 | [Cosmos 3](components.md#cosmos-3-transfer) |
| `pai launch alpamayo-bench` | Compares NVIDIA Alpamayo with recorded driving, without a simulator | [Alpamayo versions](components.md#alpamayo-versions) |
| `pai launch alpamayo-export` | Exports Alpamayo for NVIDIA TensorRT Edge-LLM | [Exported Alpamayo](nurec-alpasim-extras.md#exported-alpamayo) |
| `pai launch rollout-judge` | Gives an advisory verdict on simulation videos | [The rollout judge](flywheel-ops.md#the-rollout-judge) |

## Lineage

The lineage graph shows which data and runs a result comes from. Its database, Amazon Neptune, bills over $100 a month
while `PhysicalAiAutoLineage` exists. Destroy the stack when you do not need the graph
([teardown.md](teardown.md)).

1. Once in each account and region, turn on the S3 Tables integration with AWS analytics services in the S3 console
   ([S3 Tables integration](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-tables-integrating-aws.html)).
2. In `pai.toml`, turn on the stack. `runs = true` adds the runs of the artifacts bucket to the graph. If that bucket
   is in another region than the data lake, set `runs_bucket` and `runs_key_arn` in its place
   ([multi-region.md](multi-region.md#lineage-runs-and-the-search-runtime)):

    ```toml
    [stages.lineage]
    enabled = true
    runs = true
    ```

3. Deploy the stack:

    ```bash
    pai infra deploy PhysicalAiAutoLineage --allow-standing-cost
    ```

4. Build the graph:

    ```bash
    pai lineage build
    ```

5. Query `"s3tablescatalog/<table bucket>"."lineage"."assets"` in the `pai-auto-lineage` Athena workgroup, or the
   graph in Neptune ([How to query](design/s3-layout.md#how-to-query)).

## Captions on SageMaker HyperPod

The cluster bills by the hour while it exists. Destroy it after use ([teardown.md](teardown.md)).

1. In `pai.toml`, give the cluster access to the data lake. If the data lake is in another region, set `lake_bucket` and
   `lake_key_arn` in place of `lake`:

    ```toml
    [stages.hyperpod]
    enabled = true
    lake = true
    ```

2. Deploy the stack:

    ```bash
    pai infra deploy PhysicalAiAutoHyperPod --allow-standing-cost
    ```

3. In an SSM session on the controller, submit the caption job. For a data lake in another region, also set
   `LAKE_REGION` and add it to `--export`:

    ```bash
    aws s3 cp s3://<artifacts-bucket>/code/scripts/hyperpod/sbatch_curator.sh .
    BUCKET=<data-lake-bucket> CLIPS_INDEX=clips/source=<source>/drive_id=<drive-id>/window=4s/clips.json \
      sbatch --export=ALL,BUCKET,CLIPS_INDEX sbatch_curator.sh
    ```

The job captions the first 8 windows of the drive. For more, add `MAX_CLIPS=<n>` in the same way (0 for every window).

## Experiment tracking

Compare your training, simulation and Alpamayo 2 Edge runs in MLflow. The sample makes one MLflow App on Amazon
SageMaker AI, in the first region of `[global] gpu_regions`
([MLflow Regions](https://docs.aws.amazon.com/sagemaker/latest/dg/mlflow.html)). It serves every GPU region.

1. Set `[tools.tracking] enabled = true` in `pai.toml`, and deploy the stack:

    ```bash
    pai infra deploy PhysicalAiAutoTracking --allow-standing-cost
    ```

    AWS states that the App has no extra charge. Check: a day after the deploy, with no runs, Cost Explorer shows no
    SageMaker MLflow usage.

2. Add the record of each NVIDIA AlpaGym, NVIDIA AlpaSim and Alpamayo 2 Edge run to the App. This needs
   `sagemaker:CallMlflowAppApi`:

    ```bash
    pai track log
    ```

3. In your own terminal, get a login URL of the MLflow UI. It is a secret and works once. This needs
   `sagemaker:CreatePresignedMlflowAppUrl`:

    ```bash
    pai track ui
    ```

- If your region is not the App's region, add `--tracking-region <app-region>` to steps 2 and 3.
- For a run in a GPU region without the data lake, name it in step 2:
  `pai track log --run <stage>/<run-id> --region <gpu-region> --tracking-region <app-region>`.
- For a self-hosted MLflow server, add `--tracking-uri http://127.0.0.1:<port>` to step 2. Put its credentials in
  `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`, not on the command line.
- **Deleted data:** a change of `environment` or `cost_center` under `[global]` can replace the App, which deletes the
  notes and metrics that you added by hand. Read `pai infra diff PhysicalAiAutoTracking` first, and do not deploy a
  replacement.

### Results in MLflow

By default, MLflow gets the records of the runs, without the result metrics.

**Confidential data.** Keep the metrics off while an artifacts bucket that logs to the App holds runs on NVIDIA scenes
or NVIDIA PhysicalAI-AV clips, unless your legal team confirms that the dataset terms allow it. The default events of
the Alpamayo 2 Edge bench are PhysicalAI-AV clips. The same rule holds for a self-hosted server.

| To | Do |
|---|---|
| Send the metrics to the App | Set `results = true` under `[tools.tracking]`, and deploy `PhysicalAiAutoTracking` again |
| Send them to a self-hosted server | Add `--results` to `pai track log` |
| Delete the metrics that the App holds | Destroy `PhysicalAiAutoTracking`. With `results` off again, the App keeps them, in the SageMaker service account |

## Start NVIDIA Cosmos when GPUs are scarce

**These two scripts have no plan.** They start a billed GPU instance at once, or as soon as they find one.

To try each region of `[global] gpu_regions` every 5 minutes until a deadline in UTC:

```bash
./bin/transfer-hunter.sh "<YYYY-MM-DD HH:MM>"
```

To launch Cosmos in a Capacity Block that you bought, at or after its start time, give its reservation ID:

```bash
./bin/launch-transfer-cb.sh <cr-id> <region>
```

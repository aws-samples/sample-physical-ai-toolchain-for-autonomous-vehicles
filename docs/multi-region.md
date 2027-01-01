# Running GPU stages in a second region

This page shows how to keep your data in one region and run the GPU stages in another one, or in two. Use it when your
data-lake region has too few GPUs.

| Region | What runs there |
|---|---|
| The **data-lake region** (one) | Your recordings and clips, ingest, captions and search |
| The **primary GPU region** | The GPU stages, and also the desktop, orchestration, HyperPod, experiment tracking and the scenario preview |
| A **second GPU region** (optional) | The GPU stages only |

The primary GPU region can be the data-lake region.

Each extra region adds a NAT gateway and its idle cost ([cost-model.md](cost-model.md#idle-floor-per-region)). S3
copies between regions bill as data transfer.

## Choose the regions

1. Compare the Spot capacity of the regions. The command gives each one a score from 1 to 10. Give three instance types
   or more:

   ```bash
   aws ec2 get-spot-placement-scores --instance-types <type> <type> <type> --target-capacity 1 \
     --region-names <region> <region>
   ```

2. Check your GPU quota in each region, because quotas are per region
   ([gpu-quota-blocked.md](runbooks/gpu-quota-blocked.md)).
3. Name one or two GPU regions in `pai.toml`, the primary first. Without this setting, every stack goes to the region
   that you deploy from:

   ```toml
   [global]
   gpu_regions = ["us-east-2", "us-west-2"]
   ```

To name a stack of the second region in `pai infra deploy`, add the region to its name, for example
`PhysicalAiAutoBase-us-west-2`.

### Settings that need the data lake in the primary GPU region

If the primary GPU region is not the data-lake region, the deploy stops on these settings. Use the other ones:

| Do not use | Use |
|---|---|
| `[storage] data_lake_read = true` | `pai data sync-clips` for each drive, or [`[storage.replica]`](pai-toml-settings-reference.md#storagereplica) |
| `[stages.lineage] runs = true` | `runs_bucket` and `runs_key_arn` |
| `[stages.hyperpod] lake = true` | `lake_bucket` and `lake_key_arn` |
| `[stages.search-runtime] enabled = true` alone | The same, with `model_bucket` and `model_key_arn` |

`pai data import physicalai-av` also needs the data-lake region as the first entry of `gpu_regions`
([datasets.md](datasets.md#deploys-and-gates)).

## Region settings

| Variable | Set it to | In place of it, for one command |
|---|---|---|
| `AWS_REGION` and `AWS_DEFAULT_REGION` | The data-lake region. Set both: with only one, a deploy can go to another region and report "no changes" | `--region` |
| `SRC_REGION` | The data-lake region. The default is the GPU region of the command | `--src-region` |
| `REGION` | The GPU region. The default is `AWS_REGION` | `--region` |

Only `pai` and its launch scripts read `SRC_REGION` and `REGION`. Deploy from the data-lake region.

With an existing VPC (`vpc_id` under `[network]`), `gpu_regions` can name only the VPC's region.

## Example: data lake in us-east-1, GPU stages in us-east-2 and us-west-2

1. Put these lines in `.env`, and run `. ./.env` in each shell:

    ```bash
    export AWS_PROFILE=<profile>
    export AWS_REGION=us-east-1
    export AWS_DEFAULT_REGION=us-east-1
    export SRC_REGION=us-east-1
    ```

2. Set these keys in `pai.toml`. If you copied `pai.example.toml`, it has both sections already. Leave
   `[stages.lineage] runs` and `[stages.search-runtime] enabled` off for the first deploy:

    ```toml
    [global]
    gpu_regions = ["us-east-2", "us-west-2"]

    [tools.cache-fill]
    enabled = true
    ```

    Check: `pai config show` shows `gpu_regions`.

3. Check each GPU region:

    ```bash
    pai preflight --region us-east-2 --src-region us-east-1
    pai preflight --region us-west-2 --src-region us-east-1
    ```

    Check: no `FAIL`, except a missing bootstrap.

4. Bootstrap CDK in the three regions:

    ```bash
    npx cdk bootstrap aws://<account-id>/us-east-1 aws://<account-id>/us-east-2 aws://<account-id>/us-west-2
    ```

    Check: step 3 shows no bootstrap `FAIL`.

5. Deploy every stack:

    ```bash
    pai infra deploy --region us-east-1 --all
    ```

    Check: `pai status --regions us-east-1,us-east-2,us-west-2` lists `PhysicalAiAutoBase` in each GPU region.
    If you set `alert_email`, confirm the mail of each region.

6. In your own terminal, store the secrets:

    ```bash
    pai secrets set all --regions us-east-2,us-west-2 --src-region us-east-1
    ```

    Check: step 3 shows `set after deploy` for the NGC API key, the HF token and `LakeHfToken`.

7. Fill the cache of the first GPU region:

    ```bash
    pai cache fill --region us-east-2 --src-region us-east-1
    ```

    Check: `pai cache status --build <id> --region us-east-2 --src-region us-east-1` shows `SUCCEEDED`. Only then do
    the same for `us-west-2`.

8. Copy the clips of a drive. A source with `private_places: true` also needs `--allow-unredacted`.

    ```bash
    pai data sync-clips --region us-east-2 --src-region us-east-1 --drive <drive>
    ```

    Check: the clips are in the us-east-2 artifacts bucket.

9. Launch stages with `--region us-east-2`.

### Lineage runs and the search runtime

Both read the artifacts bucket of the primary GPU region. Do these steps after the cache fill of step 7, because the
search runtime loads its model from the cache:

1. Print the `pai.toml` lines that name the bucket and its key:

    ```bash
    pai infra gpu-bucket-context --region us-east-2 --src-region us-east-1
    ```

2. Copy the sections that you use into `pai.toml`. If `pai.toml` already has a section, add the keys to it.
   - `[stages.lineage]`: this turns on lineage, which has a [standing cost](cost-model.md#summary). Leave `runs` off.
   - `[stages.search-runtime]`: also set `enabled = true`.
   - `[storage.replica]`: this turns on the replication of clips to the GPU region. It also needs `sources` and
     `[stages.anonymise] enabled = true`.
3. Deploy again. The two `-c` options are for the search runtime: give them in each deploy that includes it, and leave
   them out without it.

    ```bash
    pai infra deploy --region us-east-1 --all -c searchModelBucket=<model_bucket> -c searchModelKeyArn=<model_key_arn>
    ```

For the subnet and the Docker needs of the runtime, see [the search runtime](search-tools.md#the-search-runtime).

## Remove a region

Copy its results, then follow [teardown.md](teardown.md) with `--region <region>`.

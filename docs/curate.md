# Stage 3: NVIDIA Cosmos Curator (`pai launch curate`)

This page shows how to split long videos into clips at scene cuts, and give each clip a caption and a search vector.
[NVIDIA Cosmos Curator](https://github.com/NVIDIA/cosmos-curator) (Apache-2.0) does this on one GPU instance, which
ends with the run.

You do not need it for the videos and recordings that you upload: the pipeline cuts and captions those by itself
([deploy-and-run.md](deploy-and-run.md#11-use-your-own-data)).

## Licences

- A run downloads NVIDIA Cosmos Embed and NVIDIA Cosmos Reason (`nvidia/Cosmos-Reason2-8B`), under the NVIDIA Open Model
  License. [Accept the terms](components.md#accept-the-gated-models) of Cosmos Reason on Hugging Face with the account
  of your token, and store the token once with `pai secrets set hf`.
- The `nvidia/cuda` base image is under the NVIDIA Deep Learning Container License. Keep the image in your private
  Amazon ECR.
- Third-party licences apply, [NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.

## Deploy

If you deployed with the settings of `pai.example.toml` and filled the cache
([steps 3 and 4 of the guide](deploy-and-run.md#3-deploy)), go to [Run](#run).

1. Turn on Cosmos Curator and the cache fill in `pai.toml`:

   ```toml
   [stages.curate]
   enabled = true

   [tools.cache-fill]
   enabled = true
   ```

2. Deploy the two stacks in the GPU region. They have no idle cost, except for the image in Amazon ECR:

   ```bash
   pai infra deploy PhysicalAiAutoCurate PhysicalAiAutoCacheFill
   ```

3. Build the Cosmos Curator image. Do this again after each upgrade of Cosmos Curator:

   ```bash
   pai cache fill --fill curator
   ```

   Check: `pai cache status` shows `SUCCEEDED`.

Without the image, each run builds it on its GPU instance, with the NGC key that `pai secrets set ngc` stores.

## Run

1. Put the videos into the artifacts bucket:

   | You have | Do this |
   |---|---|
   | A drive in the data lake | Run `pai data sync-clips --drive <drive-id>`, which copies its 4 s clips |
   | Other videos | Copy them to `s3://<artifacts-bucket>/datasets/<name>/` |

2. Start the run, with the command for your input:

   ```bash
   pai launch curate --drive <drive-id>
   pai launch curate --clips-prefix datasets/<name>/
   ```

   Check: `pai runs watch curate/<run-id>` ends with `exit=0`.

`pai launch curate --help` lists the options, for example `--no-caption`. A type that you choose with `--types` needs a
GPU with 48 GB, of compute capability 8.0 or higher.

## Read the results

The run folder is `runs/stage=curate/dt=<date>/run_id=<run-id>/` in the artifacts bucket:

| File or folder | Content |
|---|---|
| `output/clips/` | The clips |
| `output/metas/v0/` | The details of each clip, as JSON |
| `output/v0/all_window_captions.json` | The captions |
| `output/ce1_embd_<variant>_parquet/` | The search vectors |
| `manifest.json` | The input videos, the models and the number of clips |

Never load the `.pickle` files, because that can run code. Read the vectors from the Parquet files.

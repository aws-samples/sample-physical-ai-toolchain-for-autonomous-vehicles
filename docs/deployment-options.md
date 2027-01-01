# Deployment options

How to deploy only some parts, change a deployment, and use your own network or buckets. For the first deploy, follow
the [guide](deploy-and-run.md).

## Deploy only some parts

Start with the part that helps your team most:

| You want to | Start with |
|---|---|
| Try a closed-loop test first | The [Quick start](../README.md#quick-start) |
| Find rare events in your drives | [Your own data](deploy-and-run.md#11-use-your-own-data), then [search](search-tools.md) |
| Test your own driving model | [Custom drivers](nurec-alpasim-extras.md#6-custom-drivers-plugins) in NVIDIA AlpaSim |
| Turn one of your drives into a simulation | [The NVIDIA Omniverse NuRec workflow](components.md#nurec-workflow) |
| Create a scenario that no drive recorded | [The scenario builder](scenario-builder.md) |
| Run the full loop | [Flywheel Ops](flywheel-ops.md#quick-start) |

To deploy only one part, name its stack. `--deps` adds the stacks that it needs:

```bash
pai infra deploy PhysicalAiAutoSearch --deps
```

For the stack of each part, see [Stages and stacks](overview.md#stages-and-stacks), and for what it costs,
[cost-model.md](cost-model.md#summary).

## Change a deployment

- Deploy while no run is active (`pai status`). A run that restarts after a deploy uses the new code.
- `--all` does not stop to ask about access changes (IAM, security groups). Read them in `pai infra diff` first.
- A part with a high standing cost asks for `--allow-standing-cost`. The `start it:` line of the plan adds it.
- Turning a part off in `pai.toml` does not delete it, so it goes on billing. To remove it, follow
  [teardown.md](teardown.md).

Keep the settings of the parts that you use in `pai.toml`. A deploy compares them with what is deployed:

- **The deploy stops** if a setting is missing for anonymisation, recordings, dataset import, automatic tags, data-lake
  access of the GPU stages or the desktop's extra permissions. So you do not remove one by accident. To remove it on
  purpose, set it to `false`.
- **These go away without a stop** if their setting is missing: your own search tags (`tags_extension`), the
  budget and the alert address (`[ops]`), extra readers of the raw data (`raw_readers`) and the scheduled loop
  (`[tools.flywheel] schedule`).

Some changes need more care:

- **Anonymisation, recordings and dataset import** change two existing stacks. Deploy both:

  ```bash
  pai infra deploy PhysicalAiAutoDataLake PhysicalAiAutoIngest
  ```

- **A shorter log retention** deletes the older logs.
- **The secrets key and the read-only cache** have a runbook each:
  [secrets key](runbooks/kms-caches-and-secrets-key.md), [read-only cache](runbooks/cache-read-only-switch.md).

## Use your own network or buckets

Set these before the first deploy:

- **An existing VPC:** the settings under `[network]` ([how it works](design/network-attach.md)).
- **Existing buckets:** the bucket and key settings under
  [`[storage]`](pai-toml-settings-reference.md#storage). You then set the bucket policies yourself, and send the
  bucket's events to Amazon EventBridge: without them, an upload starts no job. For a data lake that you bring, the
  first deploy fails until its owner adds a `DenyRegisterOverwrite` statement to the bucket policy. Then deploy again.

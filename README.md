# Physical AI Toolchain for Autonomous Vehicles on AWS

![Six steps of the pipeline on driving video: auto-label, search, simulate, generate, augment and train](docs/images/pipeline.gif)

A curated collection of infrastructure as code modules, integrations and tooling to help customers run a
[Physical AI data pipeline for autonomous vehicles](https://aws.amazon.com/blogs/industries/building-an-end-to-end-physical-ai-data-pipeline-for-autonomous-vehicle-3-0-on-aws-with-nvidia/)
on Amazon Web Services (AWS).

It turns the AWS and NVIDIA [reference architecture](#architecture) for autonomous driving into code that you can
deploy, modify, combine and extend to fit your autonomous vehicle (AV) or advanced driver-assistance systems (ADAS) use
case.

## The data flywheel

This sample allows teams to set up a data flywheel: find rare events in drives, generate more of them, augment others,
then test your driving model on them and retrain it where it falls short.

![The data flywheel in six steps: explore, curate and label; generate scenes; simulate; find failures; train; validate. People review the failures and approve the model.](docs/images/flywheel.png)

To learn why this matters and how the stages fit in, see [The data flywheel](docs/flywheel-concept.md).

## Who this is for

- **ML engineers** who train or evaluate a driving model.
- **Simulation and validation engineers** who need repeatable closed-loop tests.
- **Data engineers** who prepare and search fleet recordings.
- **Solutions architects and platform teams** who run NVIDIA's AV tools on AWS.

## Toolchain components

<a id="deploy-only-some-parts"></a>
You do not need every part. For where to start, see
[Deploy only some parts](docs/deployment-options.md#deploy-only-some-parts).

*Default* parts deploy with no setting. You turn on *optional* parts in `pai.toml`; the example file turns on several.
See the [setting of each part](docs/overview.md#stages-and-stacks), [what ran on AWS](docs/overview.md#tested-on-aws)
and [what is still to be tested](docs/roadmap.md#additional-component-tests).

| Component | What it does | Deployed |
|---|---|---|
| [Foundation](docs/deploy-and-run.md#3-deploy) | Networks, buckets, secrets, roles and the shared model cache | Default |
| [Ingest and quality checks](docs/deploy-and-run.md#11-use-your-own-data) | Turns video into checked clips | Default |
| [Recordings and public datasets](docs/datasets.md) | Reads ROS bag and MCAP recordings, imports public datasets, converts to NVIDIA NCore | Optional |
| [Anonymisation](docs/components.md#face-and-licence-plate-anonymisation) | Blurs faces and licence plates with Meta EgoBlur | Optional |
| [Captions](docs/search-tools.md) | Describes clips in words with NVIDIA Cosmos Reason | Default |
| [Curation](docs/curate.md) | Splits videos at scene cuts, then captions and embeds the clips, with NVIDIA Cosmos Curator | Optional |
| [Auto-labels](docs/autolabel.md) | Labels objects in lidar data, with a review in FiftyOne and CVAT | Optional |
| [Search](docs/search-tools.md) | Finds clips by text or by example, with NVIDIA Cosmos Embed and Amazon S3 Vectors | Optional |
| [Augmentation](docs/components.md#stage-5-quality-gate) | Changes weather and light with Cosmos, and checks the quality | Default |
| [Video generation](docs/components.md#cosmos-3-future-prediction) | Predicts what happens next and makes other camera views, with NVIDIA Cosmos 3 | Optional |
| [3D reconstruction](docs/components.md#nurec-workflow) | Rebuilds drives as 3D scenes with NVIDIA Omniverse NuRec | Default |
| [Training](docs/components.md#alpamayo-versions) | Trains NVIDIA Alpamayo with NVIDIA AlpaGym, and exports it for NVIDIA TensorRT Edge-LLM (optional) | Default |
| [Simulation](docs/nurec-alpasim-extras.md) | Tests Alpamayo or your own driving model in closed loop with NVIDIA AlpaSim | Default |
| [Rollout judge](docs/flywheel-ops.md#the-rollout-judge) | Gives an advisory verdict on each simulated drive | Optional |
| [Scenario builder](docs/scenario-builder.md) | Makes traffic scenarios from a description in words | Optional |
| [Orchestration](docs/orchestration.md) | Chains the stages with AWS Step Functions, and scales them with AWS Batch and Amazon SageMaker HyperPod | Optional |
| [Flywheel Ops](docs/flywheel-ops.md#quick-start) | Finds failures, compares model versions and records approvals | Optional |
| [GPU desktop](docs/desktop.md) | A remote desktop to drive scenes by hand and review results | Default |
| [Lineage and operations](docs/deploy-and-run.md#3-deploy) | Alerts and dashboards (default), lineage and experiment tracking (optional) | Default |

## Architecture

![Simplified architecture in six columns, with NVIDIA components at the top and AWS services below. Ingest and Prepare: NVIDIA PhysicalAI-AV and NCore, plus your data, on Amazon S3 and AWS Batch. Find Rare Events: Cosmos Reason and Cosmos Embed on Amazon S3 Vectors and AWS Batch. Generate Scenes: Cosmos 3, Cosmos and Omniverse NuRec on Amazon EC2 and AWS Batch. Train: AlpaGym and Alpamayo on Amazon EC2 and Amazon SageMaker HyperPod. Simulate and Validate: AlpaSim, NVIDIA OmniDreams and Cosmos 3 on Amazon EC2 and AWS Step Functions. Export for Edge: TensorRT Edge-LLM for DRIVE AGX Thor on Amazon EC2 and Amazon S3. Coding agents work across all six.](docs/images/architecture-simple.png)

For the detail, see [the architecture of each stage](docs/images/architecture-overview.png) and the
[full architecture](docs/images/architecture.png), with every stack.

The stages follow an
[AWS for Industries blog post](https://aws.amazon.com/blogs/industries/building-an-end-to-end-physical-ai-data-pipeline-for-autonomous-vehicle-3-0-on-aws-with-nvidia/).

### How it maps to AWS

| Stage | AWS compute | Supporting services | NVIDIA and other components |
|---|---|---|---|
| **1–3a: Ingest and quality checks** | AWS Batch on AWS Fargate; AWS Batch (G6 / L4) for anonymisation | Amazon S3, Amazon EventBridge, AWS KMS | NCore, Meta EgoBlur |
| **3, 3b: Captions, curation, auto-labels** | AWS Batch (G6 / L4), Amazon EC2 (G6 / L4, G6e / L40S) | Amazon S3, Amazon ECR | Cosmos Reason, Cosmos Curator, OpenPCDet |
| **4: Search** | AWS Batch (G6 / L4), Amazon Bedrock AgentCore Runtime | Amazon S3 Vectors, Amazon Bedrock | Cosmos Embed, Cosmos Dataset Search |
| **5: Augmentation and generation** | Amazon EC2 and AWS Batch (G7e / RTX PRO 6000), Amazon EC2 (P5en / H200) | Amazon S3 Files, AWS Secrets Manager | Cosmos, Cosmos 3 |
| **6: 3D reconstruction** | Amazon EC2 and AWS Batch (G6e / L40S) | Amazon S3 Files | NuRec |
| **7: Training and export** | Amazon EC2 (G6e / L40S, G7e / RTX PRO 6000), Amazon SageMaker HyperPod (P4d / A100) | Amazon S3 Files | AlpaGym, Alpamayo, TensorRT Edge-LLM |
| **8: Simulation and validation** | Amazon EC2 and AWS Batch (G6e / L40S), Amazon EC2 (G7e / RTX PRO 6000), AWS Batch on AWS Fargate | Amazon S3, Amazon ECR | AlpaSim, Alpamayo, NVIDIA OmniDreams, Cosmos 3, Cosmos Reason, esmini |
| **Orchestration** | AWS Step Functions, AWS Lambda | Amazon EventBridge Scheduler | — |
| **Analytics and lineage** | Amazon Athena | Amazon S3 Tables, Amazon Neptune, AWS Glue | — |

The brackets show the instance family that a run tries first, and its GPU.

Additional information:

- [Data lake region](docs/images/architecture-data-lake.png): the region where the data is stored
- [GPU region](docs/images/architecture-gpu.png): the region where the compute runs
- [overview.md](docs/overview.md#data-flow): how the pipeline works, with the eight stages and the stacks behind them
- [limits.md](docs/limits.md): billing guards, instance types and caps

## How it works

- **Plan first:** a command that costs money or changes something first prints its plan. To start it, add `--yes`, or
  run the `start it:` line of the plan. The documentation shows most commands without `--yes`.
- **Billing guards:** GPU runs on EC2 and AWS Batch end by themselves. An idle desktop terminates with its disk, or
  stops with `--persist` ([limits.md](docs/limits.md)).
- **Settings:** `pai.toml` holds the settings of your deployment ([reference](docs/pai-toml-settings-reference.md)). To
  use an existing VPC or your own buckets, set `[network]` or `[storage]` before the first deploy.

## Prerequisites

- **An AWS account and a region with G6, G6e and G7e instances**, for example `us-east-1`, `us-east-2`, `us-west-2` or
  `eu-central-1`. Use an account only for this sample if you can. It needs G-family GPU quota, and P family for larger
  stages ([Capacity and regions](docs/components.md#capacity-and-regions)). A quota increase can take days
  ([gpu-quota-blocked.md](docs/runbooks/gpu-quota-blocked.md)).
- **Permissions:** an administrator role, or the
  [CDK bootstrap permissions](https://docs.aws.amazon.com/cdk/v2/guide/bootstrapping-env.html#bootstrapping-env-permissions)
  and [narrower roles](docs/organisation-rollout.md#identity-and-access).
- **Tools:** AWS CLI v2, make, git, Node.js 22+, python3 3.8+, and the Session Manager plugin for the desktop. On
  Windows, use WSL2.
- **Credentials:** a [Hugging Face token](docs/deploy-and-run.md#create-a-hugging-face-token) and an
  [NVIDIA NGC API key](docs/deploy-and-run.md#create-an-nvidia-ngc-api-key). Anonymisation and auto-labels also need
  [models that you download yourself](docs/deploy-and-run.md#optional-models-that-you-download-yourself).

## Quick start

### With a coding agent (guided)

A coding agent can guide you through the setup, one step at a time. It helps you choose the settings, and checks each
step by using the [first-setup.md](.agents/skills/pai-setup-deploy/references/first-setup.md) skill. Copy
this prompt into your agent:

```text
Guide me through the setup of the Physical AI Toolchain for Autonomous Vehicles on AWS.
If the repository is not here yet, clone it and work in its folder:
https://github.com/aws-samples/sample-physical-ai-toolchain-for-autonomous-vehicles
Then read .agents/skills/pai-setup-deploy/references/first-setup.md and follow it step by step.
```

### Step by step (manual)

You deploy the toolchain and run one simulation: VaVAM, a small driving model for research use only, drives through an
NVIDIA scene in AlpaSim. Third-party licences apply,
[NVIDIA's dataset terms](THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.

To see the plan of a command first, run it without `--yes`. If a step fails, see
[fresh-account-setup.md](docs/runbooks/fresh-account-setup.md).

1. **Install the tools.**

   ```bash
   git clone https://github.com/aws-samples/sample-physical-ai-toolchain-for-autonomous-vehicles.git
   cd sample-physical-ai-toolchain-for-autonomous-vehicles
   make prerequisites
   make bootstrap
   ```

   Check: `make bootstrap` prints `Done:`.

2. **Set your AWS profile and region.** Run the two `.` lines again in every new shell.

   ```bash
   cat > .env <<'EOF'
   export AWS_PROFILE=<profile>
   export AWS_REGION=<region>
   export AWS_DEFAULT_REGION=<region>
   EOF
   . ./.env
   . .venv/bin/activate
   aws sts get-caller-identity
   ```

3. **Choose the settings.** The example works without a change. To use an existing VPC or your own buckets,
   [set them now](docs/deployment-options.md#use-your-own-network-or-buckets), before the first deploy.

   ```bash
   cp pai.example.toml pai.toml
   ```

4. **Check the account.** These commands only read. If `CDKToolkit` fails, run the `npx cdk bootstrap` command that
   `pai setup` prints.

   ```bash
   pai setup
   pai preflight
   ```

   Check: no FAIL other than `default stacks not deployed`.

5. **Deploy.**

   ```bash
   pai infra deploy --all --yes
   ```

6. **Store your tokens.** Create a [Hugging Face token](docs/deploy-and-run.md#create-a-hugging-face-token) and an
   [NGC API key](docs/deploy-and-run.md#create-an-nvidia-ngc-api-key). Then run this in your own terminal, not through a
   coding agent:

   ```bash
   pai secrets set all --yes
   ```

   Check: `HF licence accepted` for each repository.

7. **Fill the cache** with the models and images.

   ```bash
   pai cache fill --yes
   ```

   Check: `pai cache status` shows `SUCCEEDED`, and `pai smoke` shows no FAIL.

8. **Run the simulation,** on one GPU instance.

   ```bash
   pai launch alpasim --yes
   ```

   Check: the `pai runs watch` command that it prints ends with `exit=0`. `pai ui` shows the video.

**Next step:** [Deploy and run](docs/deploy-and-run.md) continues from here. It takes an NVIDIA drive through every step
of the pipeline, and then shows how to [use your own data](docs/deploy-and-run.md#11-use-your-own-data).

## What bills

| Item | What bills | While |
|---|---|---|
| The Quick start stacks | a NAT gateway, KMS keys, secrets and storage in each region | they exist |
| A GPU run | its instance | it runs; a billing guard caps its time |
| The GPU desktop | its instance, and its disk | it runs; the disk also while stopped with `--persist` |
| Lineage (optional) | an Amazon Neptune database | it exists |
| A HyperPod cluster (optional) | its instances | it exists, with no billing guard |
| The daily Outer loop of Flywheel Ops (optional) | a library batch on GPUs each day | its schedule is on |

`pai infra deploy` asks for `--allow-standing-cost` before it creates Lineage, HyperPod, MLflow tracking or the daily
Outer loop. For the detail, see [cost-model.md](docs/cost-model.md). To estimate your cost, use the
[AWS Pricing Calculator](https://calculator.aws/).

## Clean up

| To | Run |
|---|---|
| See what would be deleted | `pai infra teardown --region <region>` |
| Delete everything, your data included | `pai infra teardown --region <region> --yes` |
| Delete the stacks, but keep your data | `pai infra teardown --region <region> --keep-data --yes` |
| Stop only the GPU desktop | `pai desktop stop --region <region> --yes` |
| Delete only the HyperPod cluster | `npx cdk destroy PhysicalAiAutoHyperPod --exclusively` |
| Check what is left | `pai status --region <region>` |

> [!WARNING]
> Both teardowns also delete the GPU desktops and the MLflow App. Save what you need from them first.

For more than one region, or if something is left, see [teardown.md](docs/teardown.md).

## Security

No host has a public IP or an inbound rule from outside the VPC ([ADR-001](docs/adr/ADR-001-no-public-ip-desktop.md)).
Report a vulnerability as [SECURITY.md](SECURITY.md) says.

## Related projects

[The Physical AI Toolchain on AWS](https://github.com/aws-samples/sample-the-physical-ai-toolchain-on-aws) is the
robotics counterpart, and [Virtual Engineering Workbench](https://github.com/awslabs/virtual-engineering-workbench)
gives many engineers desktops. Read each project's licence and third-party terms before you combine them.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

## Agent instructions

If you are an AI agent that helps with this repository, read [AGENTS.md](AGENTS.md) before you make changes, and
[CONTRIBUTING.md](CONTRIBUTING.md#for-coding-agents) before you open an issue or a pull request.

## Solution Adoption Metrics

This sample collects anonymous [solution adoption metrics](docs/solution-adoption-metrics.md) to help AWS improve it. To
turn them off, follow [these steps](docs/solution-adoption-metrics.md#turn-it-off).

## Licence

Apache-2.0 ([LICENSE](LICENSE)). The deployment downloads third-party models, datasets and images under their own
licences ([THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md),
[licence notes for operators](THIRD_PARTY_LICENSES.md#licence-notes-for-operators)). Built on NVIDIA Cosmos.
[NOTICE](NOTICE) holds the attributions.

## Trademarks

This repository uses company and product names, NVIDIA's among them, only to identify those companies and products.
The trademarks among these names belong to their respective owners. AWS provides this sample. It is not an NVIDIA
product, and NVIDIA does not endorse or support it. Report a problem in NVIDIA software to its upstream project.

## Authors & Contributors

- [Aubrey Oosthuizen](https://github.com/a13zen), Sr. Solutions Architect - Automotive, AWS
- [Duwan Cheun](https://github.com/duwan-cheun), Sr. Solutions Architect - Automotive, AWS
- [Shota Nagai](https://github.com/shotangi), Solutions Architect, AWS
- [Miguel Ferreira](https://github.com/mpaf), Sr. Solutions Architect, AWS
- [Jacob Perrin](https://github.com/jlperrin123), AV-ADAS Tech Specialist, AWS
- [Olivier Sutter](https://github.com/olivier-sutter)
- [Gabriel Verreault](https://github.com/gabrielmverreault), Partner Solutions Architect, AWS

## Disclaimer

This is sample code for learning and evaluation, not for production use or for use in a vehicle. Review, test and secure
it to your own standards before you build on it. For the details, see [DISCLAIMER.md](DISCLAIMER.md).

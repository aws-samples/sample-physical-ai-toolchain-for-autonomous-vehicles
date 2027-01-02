# Documentation

All documentation, by task. New here? Start with the [README](../README.md).

## Get started

- [flywheel-concept.md](flywheel-concept.md): the data flywheel, and why it matters.
- [overview.md](overview.md): the stages, stacks and commands, the tests on AWS and the known limits.
- [fresh-account-setup.md](runbooks/fresh-account-setup.md): set up an account or a region.
- [Deploy and run](deploy-and-run.md): the guide through every step, with an NVIDIA drive and then with your own data.
- [What bills](cost-model.md#summary): while idle and per run.

## Architecture

- [Data flow](overview.md#data-flow) and [Stages and stacks](overview.md#stages-and-stacks).
- [components.md](components.md): what each stage reads and writes, and the setup of some stages.
- Diagrams: [the simplified architecture](images/architecture-simple.png),
  [the stages](images/architecture-overview.png), [the flywheel](images/flywheel.png),
  [the data-lake region](images/architecture-data-lake.png), [the GPU region](images/architecture-gpu.png) and
  [every stack](images/architecture.png). The source of all but the flywheel is
  [architecture.drawio](diagrams/architecture.drawio).

## Stages and features

- [pai-toml-settings-reference.md](pai-toml-settings-reference.md): every setting of `pai.toml`, with its default.
- [datasets.md](datasets.md): public AV datasets as drives.
- [curate.md](curate.md): curation with NVIDIA Cosmos Curator.
- [autolabel.md](autolabel.md): lidar auto-labels.
- [search-tools.md](search-tools.md): search, captions and tags.
- [nurec-alpasim-extras.md](nurec-alpasim-extras.md): NVIDIA Omniverse NuRec and NVIDIA AlpaSim options.
- [alpasim-scene-edit.md](alpasim-scene-edit.md): edit an AlpaSim scene.
- [openscenario.md](openscenario.md): OpenSCENARIO scenarios in AlpaSim.
- [scenario-builder.md](scenario-builder.md): a scenario from words.
- [orchestration.md](orchestration.md): Step Functions and the improve loop.
- [flywheel-ops.md](flywheel-ops.md): the registry, gates, loops and benchmarks.
- [own-data-study.md](own-data-study.md): a Flywheel study on your drives.
- [desktop.md](desktop.md): the GPU desktop.
- [pipeline-ui.md](pipeline-ui.md): the local web UI, `pai ui`.

## Operate

- [deployment-options.md](deployment-options.md): deploy only some parts, change a deployment, use your own network or
  buckets.
- [optional-parts.md](optional-parts.md): more commands, lineage, captions on a cluster, experiment tracking.
- [solution-adoption-metrics.md](solution-adoption-metrics.md): what AWS measures, and how to turn it off.
- [teardown.md](teardown.md): remove the sample, or keep its buckets.
- [limits.md](limits.md): the billing guards, instance types and caps.
- [cost-model.md](cost-model.md): what bills while idle and per run.
- [multi-region.md](multi-region.md): the GPU stages in other regions.
- [checks-after-deployment.md](checks-after-deployment.md): what to check after a deploy.
- [runbooks/README.md](runbooks/README.md): a runbook for each failure or maintenance task.
- [organisation-rollout.md](organisation-rollout.md): before a team uses the pipeline.
- [agent-autonomy.md](design/agent-autonomy.md): the agent guard (`pai agent`).

## Reference

- [pinned-dependencies.md](pinned-dependencies.md): the pinned versions.
- [naming-conventions.md](naming-conventions.md): the names of stacks, resources, parameters and tags.
- [infra-ownership.md](infra-ownership.md): the writes that scripts can do.
- [alpasim-patches.md](alpasim-patches.md): the patches to AlpaSim.
- [adr/README.md](adr/README.md): the architecture decision records.
- [design/README.md](design/README.md): the design of each feature.

## Contribute

- [CONTRIBUTING.md](../CONTRIBUTING.md): set up, test, commit and open pull requests.
- [writing-style.md](writing-style.md): the rules for the docs and comments.
- [roadmap.md](roadmap.md): the planned features.
- [AGENTS.md](../AGENTS.md): the guide for coding agents.

---
name: pai-ops
description: Operations that change a deployed pipeline outside the GPU stages - fill the shared model and image cache (also the Curator and caption images), log runs to MLflow, rebuild the lineage graph, cancel or repair a run, the CloudWatch dashboard, the cost-allocation tags and the GPU-hours of a run or scene. Use when the owner asks to fill the cache, log runs to MLflow or open its UI, query the lineage graph, stop a stuck run, tag a run's objects, find the dashboard, check cost tags, or what a run cost. Not for reading runs, logs, cache status or what bills now (pai-inspect), deploy or teardown (pai-setup-deploy), or starting a stage (pai-launch).
---

# pai-ops

## Purpose

The operations around the GPU stages: the caches that the runners and the caption job read, the MLflow and lineage
records of the runs, the cancel and repair of a run, and the views of cost. The agent runs the reads and the plans.
The operator starts each fill, tracking upload, lineage build, cancel and repair, and only the operator opens the
MLflow login URL.

## When to use

- "Fill the cache with model X", "build the Curator image", "fill the word lists of the captions' text check",
  "build the caption image".
- "Log the AlpaSim / AlpaGym runs to MLflow", "open MLflow".
- "Rebuild the lineage graph", "query the lineage graph".
- "Stop this stuck run", "close the runs that will not start", "tag the objects of this run", "finish the status of
  a crashed run".
- "Where is the dashboard", "are the cost tags active", "what did this run or scene cost".

## Not for

- Reading runs (`run.json`, logs, files, Batch jobs, `pai runs list|watch`, `pai runs lineage` without `--time`),
  executions, the cache status alone, `pai status` and what bills now: `pai-inspect`.
- Deploying a stack of the table below, secrets and teardown: `pai-setup-deploy`. `--keep-data` keeps
  `PhysicalAiAutoDataLake` and `PhysicalAiAutoArtifacts`, which bill for their storage and KMS keys until a teardown
  without it.
- Starting a stage: `pai-launch`. The pin of a cached model: `pai-pins`. The registry and a Policy's approval:
  `pai-flywheel`.

## Prerequisites

| Feature | Stack and `pai.toml` setting | Region |
|---|---|---|
| Cache, GPU side | `PhysicalAiAutoCacheFill` (`[tools.cache-fill] enabled = true`); the HF token set | `--region` (GPU) |
| Cache, data-lake side | `PhysicalAiAutoLakeCacheFill` (default while a caption path runs: `[stages.captions] enabled` or the HyperPod captions, with `[tools.lake-cache-fill] enabled`, on by default); `LakeHfToken` set (`pai secrets set hf --src-region <data-lake region>`) | data lake (`--src-region`) |
| Tracking | `PhysicalAiAutoTracking` (`[tools.tracking] enabled = true`, `--allow-standing-cost` on its first deploy) | `--tracking-region` (default `--region`) |
| Lineage | `PhysicalAiAutoLineage` (`[stages.lineage] enabled = true`, `--allow-standing-cost`: Neptune bills while it exists); the S3 Tables integration once per account and region (console); `[stages.lineage] runs = true` to read the artifacts bucket's `run.json` | data lake (`--src-region`) |
| Dashboard, alerts, budget | `PhysicalAiAutoOps` (default set); `alert_email` and `budget_usd` under `[ops]` in the home region | `--region` |
| Cost tags | `PhysicalAiAutoOps` with `[ops] activate_cost_tags = true` | us-east-1 (Billing) |

Deploying any of them: `pai-setup-deploy`. Flags: `pai <cmd> --help`.

## Workflow

### Cache

`pai cache fill` runs CodeBuild builds on each selected side that is deployed, each side in its own region. The GPU
side fills the models of `cache/` and the AlpaSim images; a whole fill (`--fill all` with `--models default` or
`all`) also starts a Cosmos Curator, a NuRec and a scenario preview build while ECR lacks their images. The data-lake
side puts the word lists of the captions' text guardrail and builds the caption image; until it ends, a caption job
stores no caption.

1. `pai cache fill [--models default|all|KEY,KEY] [--fill all|models|image|curator|nurec|scenario] [--force]`: the plan
   prints, for each deployed side, its region, project, targets, HF secret state and each build it would start.
   Model keys: `pins/cache.json`. What each value selects: [references/cache-fill.md](references/cache-fill.md).
2. Give the operator the plan's `start it:` line. Every check runs before the first start. If the data-lake models are
   selected and `LakeHfToken` still holds the generated placeholder, every build stops: run the plan
   `pai secrets set hf --overwrite --src-region <data-lake region>` (`pai-setup-deploy`) and give it to the operator. It
   also replaces the token of the GPU side.
3. The start prints `started: <id>` and a `follow:` line for each build. Follow each with its line,
   `pai cache status --build <id>` (the data-lake line has `--src-region`).
4. After a deploy of `PhysicalAiAutoIngest` that moves the caption image's tag, plan
   `pai cache fill --models cosmos_guardrail1_lists --fill image --src-region <data-lake region>`. `pai setup` names
   that fill while the image is missing.

### Experiment tracking

1. `pai track log [--run STAGE/RUN_ID] [--tracking-region R]`: the plan checks the bucket and the tracking URI and
   prints the indexer's arguments; it installs and logs nothing. Give the operator the `start it:` line. The `run.json`
   of each alpagym, alpasim and alpamayo2edge run folder, `runs/stage=<stage>/dt=<dt>/run_id=<id>/`, becomes one
   MLflow run. The runs come from the status records of the catalogue, then from the folders that no record names.
   Nothing is copied, and a second `track log` logs only what is new.
2. A self-hosted server: `--tracking-uri http://127.0.0.1:<port> [--results]`, on its host or through an SSM forward.
   Its login comes from `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`, which the operator exports. Never
   put a password in `--tracking-uri` or another argument.
3. The App takes results only with `[tools.tracking] results = true`. Set it only while the artifacts bucket holds no
   runs on NVIDIA scenes or PhysicalAI-AV clips: results derived from PhysicalAI-AV are confidential.
4. The UI: `pai track ui [--tracking-region R]` is a secret command, so never run it. The operator runs it in their own
   terminal (it needs a TTY). The URL works once, for 60 s, and logs in whoever opens it.

`track log` logs the launches of a library batch as alpasim runs. It does not log the batch's gates, a Flywheel gate
or a cycle, and it sets no MLflow alias for an approved Policy: the registry's S3 records hold the Flywheel's state
(`pai flywheel registry list`, `pai-flywheel`).

### Lineage

1. `pai lineage build`: the plan checks the stack, that no runner is running, and the permissions
   (`run-instances --dry-run`).
2. Give the operator the `start it:` line. One billed runner rebuilds the graph and terminates itself. It finds the
   runs through the status records `catalog/status/` and lists the run folders that have none. It writes
   `lineage/brief/` in the data lake, with its log `lineage/brief/runner.log` every 30 s.
3. Queries: in the `pai-auto-lineage` Athena workgroup (a `SELECT` is a read) or in Neptune. When the work is
   done, the operator destroys `PhysicalAiAutoLineage`.

### Cancel or repair a run

- `pai runs cancel STAGE/RUN_ID` (run) stops the compute that the run's status record names (execution, Batch job,
  instance), waits until it ended, then writes `cancelled`. It stops first the execution that the run ID names: a stage
  machine's, `pai-auto-caption`'s or `pai-auto-embed`'s.
- An `ALLOCATED` run (no compute yet; `Will not start` or `Not started` in `pai runs list`) needs no other stop. The
  cancel stops that execution while it runs (its job may wait in a queue) and closes its record. In
  `pai ui --operate`, the run page of such a run has **Cancel run**.
- `pai runs repair STAGE/RUN_ID` (run) completes the final status from `run.json` after a crash. It also tags the
  objects of a run that its end did not tag (the run page shows Objects tagged: No). A HyperPod run needs its cancel
  marker first; the plan says so.
- For both: run the plan (reads only) and give the operator its `start it:` line.

### Cost and health

- `pai infra dashboard`: the URL of the `PhysicalAiAutoOps` dashboard (running instances by `Stage` tag, Batch jobs by
  status).
- `pai infra cost-tags`: whether each cost-allocation tag key is active in Billing. Exit 4: a key is not active or not
  seen yet (Billing lists a key once a tagged resource has billed). Exit 3: an API failure. It also shows `RunLabel`,
  the `--run-tag` label of a run (its `RunId` is the run ID). `[ops] activate_cost_tags = true` does not cover
  `RunLabel`, so its state does not change the exit code.
- What a run or a scene cost: `pai runs lineage STAGE/RUN_ID --time` (a read). It prints each run's instance type,
  purchase option, GPUs and duration: the run, every run that its inputs came from, then the runs that read it. Then
  the instance-hours and GPU-hours by stage and in total. For a scene, read its NuRec run (`nurec/<run-id>`): its
  readers are its AlpaSim launches.
- It prints no price: give the owner the hours and the way to price them in `docs/cost-model.md` "The time of a run,
  a board and a scene". The duration leaves out the boot and earlier attempts.
- CodeBuild builds cannot carry cost tags; `docs/cost-model.md` attributes their cost. Budgets and the anomaly monitor
  are account-wide: one `PhysicalAiAutoOps` per account carries them.

## Troubleshooting

| Symptom | Diagnose with |
|---|---|
| `no MLflow App in <region>` | `pai status --regions R`; `--tracking-region`; `PhysicalAiAutoTracking` deployed |
| Lineage plan: a runner is running | wait; `aws s3 cp s3://<data-lake>/lineage/brief/runner.log -` |
| `infra dashboard` names a missing contract key | `PhysicalAiAutoOps` not deployed in `--region` |
| Cost tags exit 4 | `PhysicalAiAutoOps` deployed with `[ops] activate_cost_tags = true`; wait for a billed, tagged resource |
| A cache side not deployed, a placeholder `LakeHfToken`, a cache build `FAILED` | [references/cache-fill.md](references/cache-fill.md) |

A failed run or execution, or an unexpected bill: `pai-inspect`.

## Skill rules

- Start the CodeBuild builds, the tracking upload and the lineage runner only through `pai cache fill`,
  `pai track log` and `pai lineage build`: no `aws codebuild start-build` or `aws ec2 run-instances` in their place.
- The caption image stays in the private ECR of its account and region: no replication rule, no pull-through cache
  and no push elsewhere. `pai preflight` warns about a replication rule (THIRD_PARTY_LICENSES.md "The caption image").

## References

- Read [references/cache-fill.md](references/cache-fill.md) when you plan or debug a cache fill: what each option
  selects, the plan's lines, the read-only cache, the caption image, the failures of a build and the upstream NVIDIA
  skills of the cached models.

## Shared rules

Every skill of this repository ends with these rules, the same text in each. AGENTS.md has the full rules and binds
every agent.

- **Billing.** Never type `--yes`. Run the plan and give the operator its `start it:` line to run: as `! <line>` in
  Claude Code, else in their own terminal. Run the plan's line alone, as printed, in Claude Code guard mode `ask` or
  `auto`, or in Codex guard mode `auto`. Hand a denied start to the operator. Never reach the same result another
  way (`bin/*.sh`, `cdk deploy`, AWS CLI writes), and never retry a denied call another way. Never remove a billing
  guard (`shutdown -h +N`, timeouts).
- **Hand-offs.** Hand over the exact command with the real IDs: resolve them with the read commands and check the
  command with its plan. Never hand over a placeholder (`<run-id>`, `…`, "your run"). Ask for a value that only the
  operator knows (a vehicle's box, their profile); never guess it. Report a failed check with the command that fixes
  it.
- **Secrets.** Never run a secret command or read a secret value. Secrets travel on stdin or in the environment,
  never in argv, a log or the chat.
- **Network.** No public IP and no inbound rule from outside the VPC; people get in through SSM.
- **Confidentiality.** Outputs derived from PhysicalAI-AV stay in the account's private buckets and on the desktop.
  Never copy them to a local folder, another bucket or account, the chat or a tracked file.
- **Licences.** Follow AGENTS.md "Licences": the Cosmos guardrails stay on, no weights in this repository or an image of
  its own, and no NVIDIA image leaves the account (never shared, pushed to another registry or made public).

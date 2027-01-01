---
name: pai-pipeline
description: Plan the Step Functions pipelines with pai pipeline run, improve, library and summary, and read executions with pai pipeline list and show. Use when the owner wants stages chained (NuRec then AlpaSim), Transfer over many clips, a folder, NCore clips or a saved search's top hits on Batch, the improve loop on NVIDIA scenes (--mine-run, --search-run) and its verdict, a scenario library batch, or the status, children or summary of an execution. Not for one stage on one input (pai-launch), writing a scenario (pai-scenario), the search (pai-search), run logs and failed jobs (pai-inspect), approvals, mining or the held-out verdict (pai-flywheel).
---

# pai pipeline: Step Functions pipelines

## Purpose

- How this repository runs its multi-step pipelines: `pai pipeline run` and `pai pipeline improve` call
  `bin/pipeline-run.sh run|improve`, which start `pai-auto-transfer`, `pai-auto-loop` or
  `pai-auto-improve-loop`; `pai pipeline library` starts `pai-auto-alpasim-library`; `pai pipeline list|show` read
  the executions of every state machine.
- The agent plans and reads; the operator starts. Flags: `pai pipeline <cmd> --help` (the CLI is the reference).

## When to use

- Chained stages and many clips. One stage on one input is the `pai-launch` skill.
- Transfer with Cosmos (`nvidia/Cosmos-Transfer2.5-2B`) over a `clips/source=<s>/drive_id=<drive>/window=4s/`
  prefix or a list of clip keys, over the NCore clips of PhysicalAI-AV, or over the top K hits of a
  saved search, as Batch jobs.
- NuRec then AlpaSim as one chain on one PhysicalAI-AV clip or one NCore scene of your own.
  Each stage alone is `pai launch nurec` and `pai launch alpasim` (`pai-launch`).
- The improve loop on NVIDIA scenes: the reviewed scenes of a mined failure set or a search (`--mine-run`,
  `--search-run`), with its reward, AlpaGym settings and verdict.
- A scenario library batch on Step Functions, without the operator's computer.
- The status, error, cause and children of an execution (its name, such as `transfer-<pipeline-id>`, or its ARN);
  the summary of an ended `pai-auto-transfer` execution.

## Not for

- One stage on one clip, scene or folder, a batch of `pai launch alpasim-batch` from the operator's computer: the
  `pai-launch` skill.
- The search query itself and the index: the `pai-search` skill.
- A child run's logs, a failed or `RUNNABLE` Batch job, what is billing: the `pai-inspect` skill.
- Registry approvals, failure mining and its review, cycle records, exports and the held-out verdict
  (`pai flywheel verdict`): the `pai-flywheel` skill.
- Copying clips to the artifacts bucket (`pai data sync-clips`): the `pai-ingest` skill.
- Writing a scenario from words (a spec, its compile and check, the tracks of a scene for its actors): the
  `pai-scenario` skill.

## Prerequisites

- `pai preflight` passes (operator AWS credentials, the stored HF and NGC secrets, the accepted licences).
- `PhysicalAiAutoOrchestration` (`[stages.orchestration] enabled = true` in `pai.toml`) and `PhysicalAiAutoGpuBatch`
  in the GPU region. The improve loop also needs `PhysicalAiAutoNuRec` and `PhysicalAiAutoAlpaSim`, and HyperPod
  AlpaGym `[stages.orchestration] hyperpod = true` and `[stages.hyperpod] enabled = true`.
- A search hand-off needs `PhysicalAiAutoSearch` (`[stages.search] enabled = true`) in the data-lake region: pass
  `--src-region` when it is not the GPU region. With `[storage] data_lake_read = true` the Transfer jobs read the data
  lake's clips; otherwise the clips must be in the artifacts bucket (`pai data sync-clips --drive <drive>`,
  `pai-ingest`).

## Tasks

Steps 1 to 3 are the order of every `pai pipeline run`. The other entries are tasks of their own.

1. **Pick the input**, exactly one per `pai pipeline run`:

   | Flag | Runs | State machine |
   |---|---|---|
   | `--clip-id <clip-uuid>` | NuRec then AlpaSim on a PhysicalAI-AV clip | `pai-auto-loop` |
   | `--dataset-s3 s3://<artifacts-bucket>/datasets/<scene>/` | NuRec then AlpaSim on an NCore scene of your own | `pai-auto-loop` |
   | `--clips clips/source=<s>/drive_id=<drive>/window=4s/` or clip keys (repeat) | Transfer, `--clips-per-job` clips per job; each clip of the data lake as the scene of `--clips-seconds` (4-20, default 10) around it | `pai-auto-transfer` |
   | `--clip-ids <clip-uuid>` (repeat) | Transfer of NCore clips, one per job, `--ncore-control` | `pai-auto-transfer` |
   | `--search-run <RUN_ID>` | Transfer of a saved search's top `--k` hits, each the scene of `--clips-seconds` around the hit | `pai-auto-transfer` |

   `--preset` is optional for a Transfer: the default is `real2real_snow`.

   A `--clip-id` or `--clip-ids` clip must be in the pinned NCore revision (`HF_DATASET_REV`): the plan reads the
   Hub's tree (no token) and refuses another, with the page that lists the revision's clips.

2. **Plan.** For example
   `pai pipeline run --clips clips/source=own/drive_id=<drive-id>/window=4s/ --preset real2real_rain --limit 4`.
   It prints `+ … bin/pipeline-run.sh run`, then the launcher's dry run: `Stage 5 Transfer: N clip(s) …, preset=…,
   parallel=…`, the jobs, samples, jobs at a time, the 72 h wall-time check and the job-hour cap (`BATCH_ATTEMPTS` ×
   the job timeouts, a bound, not a forecast), `state machine: … execution: transfer-<pipeline-id>`, `input: …`
   (without IDs), `[dry-run] aws stepfunctions start-execution …`, and last `start it: pai pipeline run … --yes`.
   `--run-tag <label>` labels the pipeline and its runs (records and the `RunLabel` tag).
3. **Check it and hand over:** the clip count and the presets (`pai launch presets transfer`), the job-hour cap
   against what the owner wants to spend (`docs/cost-model.md`), `--max-parallel`, the region. Then give the operator
   the plan's `start it:` line. The start prints `pipeline ID: <pipeline-id>` and `started: <execution-arn>`
   (`loop-<pipeline-id>` or `transfer-<pipeline-id>`). Child run IDs and records:
   [references/executions.md](references/executions.md).
4. **Search, then Transfer** (the search runs first, on its own):
   1. Plan `pai search query "rainy night pedestrian crossing" -k 10` (the `pai-search` skill). The operator starts
      it; it prints `RUN_ID=<search-run>`.
   2. `pai search show <search-run>`: the hits with rank, score, drive and key.
   3. `pai pipeline run --search-run <search-run> --k 5 --preset real2real_rain`: the plan lists the top K clips,
      checks each exists (`head-object`) and prints the job-hour cap. A clip missing from the artifacts bucket stops it
      with a `pai data sync-clips --drive <drive>` hint: plan that, the operator starts it, then plan again.
   4. Give the operator the plan's `start it:` line.
5. **Summary of a Transfer execution**, after it ended: `pai pipeline summary <execution>` prints the summary (the
   plan, a read: jobs, samples, verdicts, guardrail blocks, measured times; ranks and scores for a search) and keeps
   the samples in a local file. The operator writes the end and each run's status into its pipeline record once,
   with the plan's `start it:` line. Use samples with `verdict: "accept"`, never `ok` alone;
   `quality_gate_enforced: false` means some gate only warned.
6. **Improve loop** (AlpaSim baseline, AlpaGym, AlpaSim trained). The improve loop runs on NVIDIA scenes only.
   - Plan `pai pipeline improve --mine-run flywheel-mine/<run-id>` or `--search-run <run-id>` (NVIDIA scenes).
   - Options: `--steps`, `--experiment`, `--baseline-driver`, `--alpagym-backend`, `--scene-split split.csv`. The
     plan checks every child before anything starts, so a bad AlpaGym value fails before the baseline AlpaSim starts.
   - The plan refuses `--clip-id`, `--dataset-s3` and a `--nurec-run` of this pipeline's NuRec: tell the owner, and
     offer `--mine-run` or `--search-run` with NVIDIA scenes.
   - The plan's `AlpaGym trains:` line names the experiment and the steps. Without `--steps`, the default experiment
     is AlpaGym's smoke experiment and the plan prints a `WARNING:`: the loop is a smoke test of the flow, and its
     verdict says nothing about the driver. Tell the owner, and ask for the step count (`--steps <N>`) when the loop
     is to train.
   - On several scenes the plan prints `recommended: --cpu-decode`: tell the owner. With the flag, both AlpaSim runs
     decode on the CPU; the default is NVIDIA's GPU decode.
   - Give the operator the plan's `start it:` line (`improve-loop-<pipeline-id>`). `pai pipeline show <execution>`
     lists the children.
   - Many scenes (`--mine-run`, `--search-run`), the reward, `--alpagym-overrides`, a second round and a verdict with
     `--criteria`: [references/improve-loop.md](references/improve-loop.md).
7. **A scenario library in the cloud.** Plan `pai pipeline library <library.yaml>`, with
   `--baseline <batch-run-id>|approved`, `--max-parallel N`, `--no-canary`, `--cpu-decode` or `--reuse` as needed.
   Give the operator the plan's `start it:` line (`alpasim-library-<pipeline-id>`). Read the batch with
   `pai runs show alpasim-batch/<run-id>`. A training batch to mine is a library with `set: train` (no gates, no
   verdict, no value printed). Launch causes, `--causes`, `--reuse` and train libraries:
   [references/library.md](references/library.md).
8. **Read executions.**
   - `pai pipeline list [--machine <key>] [--limit N] [--json]`: the newest executions per state machine. Keys are
     `loop`, `transfer`, `improve-loop`, `alpasim-library`, `flywheel-outer` and `<stage>-stage`.
   - `pai pipeline show <name|arn> [--json]`: status, start, stop, error and cause, the states, and a pipeline's
     children.
   - Without `--wait`, the start's last line is `next: pai runs watch <execution>`: follow it with the watch rule of
     the `pai-launch` skill. Names, child runs and `--wait`:
     [references/executions.md](references/executions.md).

## Skill rules

- Customer drives' clips and their variants are personal data: they stay in the artifacts bucket and on the desktop
  too. Give the owner a verdict's states and N; do not fetch `verdict.json`, `heldout.json` or `gates.json` into the
  chat.
- `summary.json` `samples_blocked` counts the guardrails' blocks: running a blocked sample again spends GPU time on
  content that is blocked again.

## Limitations

- `pipeline run` takes no query options: the search runs first (`pai search query`), then `--search-run`.
  `--k` is 1-20 and at most the saved search's k; `--limit` does not combine with a search.
- The plan skips the HF / NGC / egress launch check (`pai preflight` covers it); the job-hour cap is an upper bound.
- `pai-auto-loop` and `pai-auto-transfer` keep their job's exit code; the stage machines also check declared
  outputs. Their first Lambda state refuses, before any job, what the stage machines refuse on Batch, and the plan
  applies the same rules first: the loop's AlpaSim runs VaVAM only, `--dataset-s3` is under `datasets/` or `ncore/`,
  and a Transfer job runs at most `TRANSFER_MAX_SAMPLES` (`stages.py`) samples, its clips x the presets (lower
  `--clips-per-job` or the presets).
- The improve loop takes no `--start-offset-us` and no OpenSCENARIO.
- The GPU region's Batch jobs (Transfer over many clips) have no `pai` command: `pai-inspect` lists the AWS CLI
  reads for them (`pai runs jobs` is the data lake's queues).

## Troubleshooting

| Symptom | Read first | Then |
|---|---|---|
| `PhysicalAiAutoOrchestration not deployed` | `pai status` | plan `pai infra deploy PhysicalAiAutoOrchestration`; the operator deploys |
| `clips missing in s3://<artifacts-bucket>/clips/` | the plan's per-drive hints | plan `pai data sync-clips --drive <drive>`; the operator starts it |
| `invalid PRESET` / no preset file | `pai launch presets transfer` | a listed name |
| execution `FAILED` / `TIMED_OUT` | `pai pipeline show <name>` | `docs/runbooks/step-functions-execution-failed.md` |
| a Transfer job failed | `pai pipeline summary <execution>` | `docs/runbooks/batch-job-failed.md` |
| a child of the improve loop failed | `pai pipeline show <execution>`, then `pai pipeline show <child-run-id>` | the child's stage runbook |
| Batch jobs stay `RUNNABLE` | `aws batch list-jobs --job-queue <queue> --job-status RUNNABLE` | `docs/runbooks/gpu-quota-blocked.md` |

## References

- Read [references/improve-loop.md](references/improve-loop.md) when the owner asks for many scenes, a reward,
  AlpaGym overrides, a second round, criteria, a verdict or held-out scenes.
- Read [references/library.md](references/library.md) when you plan a library batch, or its launches did not all end
  OK.
- Read [references/executions.md](references/executions.md) when you need execution and child run names, the
  pipeline record or what `--wait` does.
- Read [references/upstream.md](references/upstream.md) when the owner asks how Cosmos, NuRec or NVIDIA's
  search-then-generate workflow work inside a job.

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

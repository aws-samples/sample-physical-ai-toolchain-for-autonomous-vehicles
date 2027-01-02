# Orchestration: Step Functions for the GPU stages

This page shows how to run the GPU stages with AWS Step Functions: one stage, a chain of stages, or a test on many
scenes at once. A run then goes on when you close your terminal.

| To | Run |
|---|---|
| Run [one stage](#pai-launch) | `pai launch <stage>` |
| Rebuild a drive as a 3D scene, then test the VaVAM driver in it | `pai pipeline run --clip-id <pai-clip-uuid>` |
| Create variants of [many clips](#the-transfer-map) | `pai pipeline run --clips <prefix>` |
| Test a driver, train it, and test it again ([improve loop](#the-improve-loop)) | `pai pipeline improve --mine-run flywheel-mine/<run-id>` |
| Test a driver on [many scenes](#the-scenario-library-batch) | `pai pipeline library <library.yaml>` |
| Repeat that test each day | [The scheduled Outer loop](#the-scheduled-outer-loop) |
| See what ran, and why a run failed | `pai pipeline list`, `pai pipeline show <arn>` |

## Deploy

1. Under `[stages.orchestration]` in `pai.toml`, set `enabled = true`. The example file already does. Optional keys:
   - `max_running` caps the GPU instances that Step Functions runs at the same time
     ([limits.md](limits.md#step-functions-physicalaiautoorchestration)).
   - `hyperpod = true` adds the [HyperPod backend](#hyperpod-backend).
2. Deploy the stack:

   ```bash
   pai infra deploy PhysicalAiAutoOrchestration
   ```

   Check: the plan lists the stack.

### After a change to the code

The runs use the deployed code, not your checkout. If you change the code, deploy each stack that holds it:

| You changed | Deploy |
|---|---|
| `scripts/`, `pins/`, `stacks/layout.py` or `stacks/sfn_runner/stages.py` | `PhysicalAiAutoBase` |
| `stacks/sfn_runner/`, `stacks/layout.py`, the runner's scripts (`RUNNER_EXTRA` in `stages.py`), the library's Report job or the Outer loop | `PhysicalAiAutoOrchestration` |

The plan warns when the deployed parts differ from your checkout
([Deploying after a change](pinned-dependencies.md#deploying-after-a-change)).

## `pai launch`

`pai launch <stage>` runs one stage. For example, for NVIDIA Omniverse NuRec:

```bash
pai launch nurec --clip-id <pai-clip-uuid>
```

Check: the plan names the backend.

| To | Do this |
|---|---|
| Choose [where the stage runs](#backends) | Add `--backend ec2`, `--backend batch` or `--backend hyperpod` |
| Follow the run to its end | Add `--wait`. Ctrl-C stops only the CLI, not the run |
| Follow a run that you started before | `pai runs watch <stage>/<run-id>` ([exit codes](design/pai-cli.md#watching-a-run)) |
| Read its log | `pai runs logs <stage>/<run-id> --follow` |
| Run without Step Functions | Add `--orch ec2` |

With `--orch ec2`, the CLI starts the GPU instance itself. This is the **direct EC2 path**. Keep the command running,
because it waits for capacity and starts the run again after a Spot reclaim.

`pai launch` also takes the direct EC2 path when the stack is not deployed, or when your role may not start an execution
on the `ec2` backend (then under another run ID). To stop instead, add `--orch sfn`.

## Run ID for callers

A script that starts runs reads only these lines of the output:

| Command, with `--yes` | Prints |
|---|---|
| `pai launch <stage>` | `RUN_ID=<id>` and `RUN_URI=s3://<bucket>/runs/stage=<stage>/dt=<dt>/run_id=<id>/` |
| `pai pipeline run`, `pai pipeline improve` | `started: <execution-arn>` |

- `transfer-mv` writes under `stage=transfer`, and each `cosmos3-*` stage under `stage=cosmos3`.
- A run ID is used once.
- To start runs from the GPU desktop, set `[tools.desktop] trigger = true` and deploy `PhysicalAiAutoDesktop`.

### Pipeline IDs and child run IDs

A pipeline execution has a pipeline ID. Its record in the data lake lists the run ID of each stage that it ran.

### Runs that never start

A run shows as **Allocated** in `pai runs list` and `pai ui` until its first attempt starts.

- When an execution fails, times out or is aborted, the `RunnerCleanup` rule terminates its instances and cancels its
  allocated runs.
- When a launch stopped before its start, the run stays allocated. Close it with
  `pai runs cancel <stage>/<run-id>`.

## The improve loop

The loop tests a driver on NVIDIA scenes, trains NVIDIA Alpamayo (`nvidia/Alpamayo-1.5-10B`) on them, and tests the
trained driver on the same scenes. The tests run in NVIDIA AlpaSim, the training in NVIDIA AlpaGym.

1. Collect the failures of a test on NVIDIA scenes, and review them
   ([failure mining](nurec-alpasim-extras.md#failure-mining-and-library-skeletons)). The loop trains on the scenes that
   the review keeps.
2. Start the loop on them:

   ```bash
   pai pipeline improve --mine-run flywheel-mine/<run-id> --steps <N>
   ```

> Without `--steps <N>` or `--experiment`, AlpaGym runs its smoke experiment. The verdict then says nothing about the
> driver.

| To | Add |
|---|---|
| Train on the scenes of a saved search instead | `--search-run <run-id> --scene-split <split.csv>`, in place of `--mine-run` |
| Refuse scenes of the validation and gold sets | `--scene-split <split.csv>` ([splits](nurec-alpasim-extras.md#scenario-libraries-splits-and-gates)) |
| Test another baseline driver than `alpamayo1_5` | `--baseline-driver <driver>` |
| Do another round, from the weights of an earlier one | `--init-alpagym-run <alpagym-run-id>` (EC2 only) |
| Train on the HyperPod cluster | `--alpagym-backend hyperpod` |

### The reward and the settings of AlpaGym

`pai launch alpagym` and `pai pipeline improve` take the same AlpaGym options (EC2 only):

| Option | What it sets |
|---|---|
| `--reward <name>` | `distance_to_gt`, `metrics` or `progress_safety` (the default) |
| `--reward-file s3://<artifacts-bucket>/datasets/<name>.yaml --reward-file-sha256 <sha256>` | Your own reward `terms` |
| `--alpagym-overrides <key>=<value>,…` | Three training keys that `--help` lists |

A term is `{kind: metric, metric_name: <name>, scale: N}` or `{kind: distance_to_gt, scale: N}`, with a `metric_name`
of the [metric contract](../scripts/flywheel/metric_contract.json).

The trained driver is in the `driver/` folder of the AlpaGym run. It holds `LICENSE.OpenMDW-1.1`, the licence of the
Alpamayo weights, and a `NOTICE`.

### The verdict against declared criteria

To get a verdict, declare what "better" means before the training:

1. Write the criteria ([`criteria.example.yaml`](../scripts/flywheel/criteria.example.yaml)), and add
   `--criteria <criteria.yaml>` to the loop. A criterion with the scope `heldout` also needs
   `--eval-library <library.yaml>` with a `validation` or `gold` split. That split is then the default
   `--scene-split`.
2. When the loop ends, read the verdict in `pai ui`. The loop writes it as `verdict.json`.
3. A `heldout` criterion is `PENDING` until you test it. This runs the held-out library from your computer, and
   writes `heldout.json` once:

   ```bash
   pai flywheel verdict <execution> --eval-library <library.yaml>
   ```

   If the loop ran with `--cpu-decode`, give it here too.

The verdict is `FAIL` when a criterion is `FAIL`, `MISSING` or `NO_ACTORS`, or when the trained driver did not end a
scene that the baseline ended. The `train` criteria measure only the scenes that ended in both AlpaSim runs. A `FAIL`
verdict does not fail the execution.

## The scenario library batch

A scenario library is a file that lists scenes and the results that they must reach
([how to write one](nurec-alpasim-extras.md#scenario-libraries-splits-and-gates)). To run each scene of it:

| To run it | Run | At the same time |
|---|---|---|
| In Step Functions, with no open terminal | `pai pipeline library <library.yaml>` | `--max-parallel` launches (default 2, at most 8 and `max_running`) |
| From your computer | `pai launch alpasim-batch <library.yaml>` | `--parallel` launches (default 1) |

Both write the same result files, such as `gates.json`. The first launch, the canary, runs alone, and the others start
only when it succeeds. From your computer, this needs `--parallel` above 1. `--no-canary` turns it off.

- Before the first launch, the start checks the Hugging Face licences that the launches need ([gated
  models](components.md#accept-the-gated-models)).
- The execution fails when a launch failed, had no metrics or never started. A gate that does not pass is not a
  failure. `pai runs show alpasim-batch/<run-id> --causes` lists the failed launches
  ([runbook](runbooks/step-functions-execution-failed.md#a-library-batch-failed)).
- To run again only the launches that did not end OK, add `--reuse alpasim-batch/<run-id>`
  ([rerun](nurec-alpasim-extras.md#rerun-only-the-launches-that-did-not-end-ok)).
- `--keep-steps`, for [another trainer](flywheel-ops.md#a-trainer-of-your-own), works only from your computer.

## The scheduled Outer loop

The Outer loop tests your approved driver again on its scenario library, by default each day. It is off
until you turn it on.

> While the schedule is on, each start runs one library batch on GPUs
> ([what bills](cost-model.md#the-scheduled-outer-loop)). To turn it off, set `schedule = false` and deploy
> `PhysicalAiAutoOrchestration` again.

To turn it on:

1. Approve a driver version whose evidence is a library batch with the verdict `PASS` or `GO`
   ([Flywheel Ops](flywheel-ops.md)). The library needs a `gate_policy`.
2. Under `[tools.flywheel]` in `pai.toml`, set `schedule = true`, `schedule_cron` (UTC, default daily at 03:00) and
   `schedule_max_launches`.
3. Deploy `PhysicalAiAutoOrchestration`. Its plan asks for `--allow-standing-cost`.

`Plan` takes the newest approved Policy (driver version) with such a batch. It fails before any GPU starts when there is
none, or when the library has more launches than `schedule_max_launches`. `Library` runs the library again, with that
batch as the baseline. `Conclude` collects the failures and records a cycle. With `PhysicalAiAutoOps` deployed, it sends
a notice to its topic.

`pai flywheel cycle list` shows the results. The review of the failures is yours. After a change to the library, approve
the Policy again with a batch of it.

## State machines

Each GPU stage has the machine `pai-auto-stage-<stage>`. A stage with an `enabled`
setting, such as `[stages.curate] enabled`, has it only when the setting is `true`. The NVIDIA Cosmos 3 machines
refuse a launch until the files of their pin step are deployed ([design](design/cosmos3.md)). The pipelines have these
machines:

| State machine | What it runs | Backend |
|---|---|---|
| `pai-auto-improve-loop` | [The improve loop](#the-improve-loop) | Per step |
| `pai-auto-alpasim-library` | [The scenario library batch](#the-scenario-library-batch) | `ec2` |
| `pai-auto-flywheel-outer` | [The scheduled Outer loop](#the-scheduled-outer-loop) | `ec2` |
| `pai-auto-loop` | NuRec, then AlpaSim (`pai pipeline run --clip-id …`) | `batch` |
| `pai-auto-transfer` | [The `transfer` Map](#the-transfer-map) (`pai pipeline run --clips …`) | `batch` |

### The data lake machines

These machines are in the data-lake region. Each runs one AWS Batch job.

| State machine | Stack and setting | Started by |
|---|---|---|
| `pai-auto-caption` | `PhysicalAiAutoIngest` | A drive's `clips.json`, or `pai launch caption --drive <drive>` |
| `pai-auto-anonymise` | `PhysicalAiAutoIngest`, `[stages.anonymise] enabled = true` | A camera's QC pass |
| `pai-auto-embed` | `PhysicalAiAutoSearch`, `[stages.search] enabled = true` | `pai search embed` |

- The caption job captions the first `[stages.captions] windows` windows (0: every window). A second run skips the
  done clips.
- The ingest jobs try On-Demand first ([limits.md](limits.md#stages-14)).
- If an execution ends before its job started, run `pai runs cancel caption/<run-id>` (or `search/<run-id>`).

### The `transfer` Map

`pai pipeline run` with clips creates variants of many clips, with one Batch job for each group of clips. The plan
prints the jobs and the cap on job hours.

| To use | Give |
|---|---|
| A folder of clips, or named clips | `--clips <prefix or key>` |
| NVIDIA NCore clips of NVIDIA PhysicalAI-AV | `--clip-ids <pai-clip-uuid>` |
| The best results of a saved search | `--search-run <run-id>` ([search, then generate](search-tools.md#search-then-generate)) |

When it ends, `pai pipeline summary <execution>` writes the status of each run into the pipeline record. It also copies
the samples to a file that only you can read, or none when any sample is from PhysicalAI-AV clips.

## Backends

A **backend** is where a stage runs:

| Backend | What runs the stage | Stages |
|---|---|---|
| `ec2` (the default) | One GPU instance | Every stage |
| `batch` | An AWS Batch job | `transfer`, `nurec`, `alpasim` (VaVAM only) |
| `hyperpod` | A Slurm job on an Amazon SageMaker HyperPod cluster | `alpagym` |

### EC2 backend

The start checks the inputs before any GPU starts. It tries every instance type on Spot, then On-Demand, for
about an hour ([capacity](runbooks/gpu-capacity-exhausted.md)). With `--reservation`, it launches only into the
reservation ([Capacity and regions](components.md#capacity-and-regions)).

### Batch backend

A job tries Spot first. If it waits too long for capacity, or Spot reclaims its last attempt, it moves to On-Demand.
AlpaSim on Batch runs VaVAM only, because the queue has one instance type with a single GPU. For
[your own driver](nurec-alpasim-extras.md#6-custom-drivers-plugins), use `ec2`.

### HyperPod backend

> A HyperPod cluster costs money while it exists, also when nothing runs ([cost-model.md](cost-model.md#summary)).

This backend is for AlpaGym only. To add it, set `[stages.hyperpod] enabled = true` and
`[stages.orchestration] hyperpod = true`, then deploy.

- AlpaGym needs 2 or more GPUs with RT cores, such as `ml.g6e.12xlarge`. The deploy refuses a
  `[stages.hyperpod] worker` without RT cores, such as p4d or p5.
- After a deploy of `PhysicalAiAutoBase`, replace the controller node while no job runs.
- When an execution fails, read `state/hyperpod/rejected/` and `state/hyperpod/failed/`.

## Every backend

### Failure classes

The class of a failed run decides whether Step Functions tries again. For the fixes, see
[the runbook](runbooks/step-functions-execution-failed.md).

| Class | Error | Tried again |
|---|---|---|
| Invalid input, or a used run ID | `InvalidInput` | Never |
| No capacity, or too many runners | `GpuCapacityExhausted`, `TooManyRunners` | Yes |
| A Spot reclaim, or an instance lost before the runner started | `SPOT_INTERRUPTED`, `LAUNCH_LOST` | Once, same run ID |
| AWS throttling or 5xx | The error of the AWS call | A few times (the EC2 launch: throttling only) |
| The runner failed, or `run.json` is not `SUCCEEDED` | `RunnerFailed` | Never |
| A declared output has no key from this attempt | `OutputsMissing` | Never |
| `run.json` is not a JSON object | `StateUnreadable` | By the polls only |
| The wait limit passed | `RunnerTimedOut`, `TIMED_OUT` | Never |

### Run identity (every backend)

To see what differs between two runs, compare them:

```bash
pai runs diff <stage>/<run-id> <stage>/<run-id>
```

It prints a verdict, such as `attributable` for one change. It exits 0 for every verdict, so a script reads `verdict`
from `--json`.

It compares the identity of each run, a SHA-256 over what the run used, which `pai runs show` prints. Two launches of
the same plan on the same deployment get the same value. Identity is a consistency check, not protection against
tampering.

### Spot resume

These stages save their finished work under `resume/` of the run folder, and continue from it after a Spot reclaim
([design](design/spot-resume.md)):

| Stage | Saved | Switch |
|---|---|---|
| NuRec (`ec2`, `batch`) | Its phases, and with `--resume-ckpt` its checkpoints | On, `--no-resume` ([NuRec](nurec-alpasim-extras.md#10-spot-resume)) |
| autolabel-train (`ec2`) | The newest epoch checkpoint | On, `--no-resume` ([autolabel.md](autolabel.md#training)) |
| AlpaGym (`ec2`) | The newest checkpoint, only with `alpasim-base` from the ECR cache | `--resume-ckpt`, off by default |
| `transfer`, `transfer-mv` | Each finished sample | On, except with a non-default `TRANSFER_REF` |

- A relaunch or retry keeps the run ID. It continues only when its identity matches.
- A NuRec, autolabel-train or AlpaGym (`--resume-ckpt`) run that used all its attempts can continue in another run:
  `pai launch <stage> <the same parameters> --resume-from <run-id>` (AlpaGym: with `--resume-ckpt`).
- The AlpaGym step of the improve loop runs without resume.
- The resume state of a run that did not succeed stays in S3, and bills, until you delete it.

## Checks after deployment

> Each check starts GPU runs. Use the smallest inputs and libraries that you have.

1. Launch each stage and backend that you use with `--wait`. Check: each run ends `SUCCEEDED`.
2. Stop an execution in the console. Check: its CloudWatch alarm reaches the `PhysicalAiAutoOps` topic.
3. Check with `pai runs files alpagym/<run-id>` that the AlpaGym run has its `driver/` export, because Step
   Functions does not check it. Launch AlpaSim with `--alpagym-run <run-id>`. Check: the run drives the trained weights.
4. With HyperPod, launch AlpaGym with `--backend hyperpod`, then stop the execution. Check: the stop cancels the job.
   Then destroy the cluster.
5. Run `pai pipeline library` on a small library. Check: the canary runs first.
6. With the Outer loop on, set `schedule_cron` a few minutes ahead, and deploy. Check: the start writes `cycle.json`
   with the loop `outer`, and sends the notice.
7. Interrupt a NuRec, autolabel-train or AlpaGym (`--resume-ckpt`) run with the AWS FIS action
   `aws:ec2:send-spot-instance-interruptions`. Nothing relaunches. Continue it with `--resume-from <run-id>`. Check:
   `resume` in `pai runs show <stage>/<run-id>` shows the restored state.

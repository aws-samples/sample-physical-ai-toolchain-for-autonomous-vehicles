---
name: pai-launch
description: Plan one GPU stage on one clip, scene or folder with pai launch STAGE (Cosmos, Cosmos 3, NuRec, AlpaSim, AlpaGym, Curator, auto-labels, captions, Alpamayo export and benches, rollout judge) and hand the start to the operator. Use when the owner asks to run, rerun or size one stage, which flags, backend or preset fit, what a start bills, to fine-tune or bench Alpamayo 2 Edge, or to label in an external tool. Not for writing a scenario (pai-scenario), chained stages or many clips (pai-pipeline), following or diagnosing a run (pai-inspect), a cache fill (pai-ops), sample sets (pai-ingest), gates or approvals (pai-flywheel).
---

# pai launch: one GPU stage

## Purpose

- `pai launch <stage>` runs one GPU stage. It calls `bin/pipeline-run.sh stage <stage>`, which starts the stage's Step
  Functions machine (`pai-auto-stage-<stage>`) or, without it, a direct EC2 run (`bin/run-gpu.sh`).
- The agent plans and checks; the operator starts billed work. The CLI is the reference for every flag:
  `pai launch <stage> --help` and `pai commands --json`. The flags come from `stacks/sfn_runner/stages.py`.

## When to use

- One stage on one input: a Transfer of a clip or an NCore clip, a NuRec reconstruction, an AlpaSim rollout, an
  AlpaGym training, a Curator pass over a folder, auto-labels, a Cosmos 3 prediction, an export, a caption run, an
  Alpamayo bench (also a fine-tune on your drives with `--recipe`, or a bench of a fine-tuned checkpoint with
  `--checkpoint-run`), the rollout judge over AlpaSim rollouts, the NuRec render service of scenes from your drives
  for an outside simulator (`pai launch nurec-serve`), the environment API for the owner's own RL trainer on scenes
  from the owner's drives (`pai launch alpasim-env`).
- Which stage, flags, backend, preset or instance type fit; what a start bills and for how long its guard lets it.
- The external labelling round trip for `autolabel-train` (`pai labels export|download|import`):
  [references/stages.md](references/stages.md#autolabel-annotation-autolabel-train-lidar-centerpoint).

## Not for

- Chained stages and many clips: Transfer over many clips or a folder on Batch, a search's top hits, NuRec then
  AlpaSim as one chain, the improve loop and a scenario library on Step Functions are the `pai-pipeline` skill
  (`pai pipeline run|improve|library`).
- Following or diagnosing a started run, its logs, jobs and outputs: the `pai-inspect` skill. A stage's Batch jobs
  in the GPU region have no `pai` command; `pai-inspect` lists the AWS CLI reads for them.
- The shared cache fill and a cancel or repair of a run: `pai-ops`. Clip search: `pai-search`. Bench sample sets and
  SFT recipe data (`pai data samples`): `pai-ingest`. Library gates, approvals and Transfer variants of kept failures:
  `pai-flywheel`. A stack or gate to deploy: `pai-setup-deploy`.
- Writing a scenario from words (a spec, its compile and check, its preview and verdict, the tracks of a scene for
  its actors): the `pai-scenario` skill.

## Prerequisites

- `pip install -e .` in the repo venv; `pai` (or `.venv/bin/pai`) on the PATH. Operator AWS credentials in the shell;
  `--region` is the GPU region, `--src-region` the data-lake region (defaults: help of each command).
- `PhysicalAiAutoBase` and the stage's stack deployed, with its gate on in `pai.toml`: `pai status`,
  `pai config show`. The stack and gate of each stage:
  [references/backends.md](references/backends.md#stacks-and-gates).
- Secrets stored by the operator (`pai secrets set`) and the gated Hugging Face licences accepted
  (`docs/deploy-and-run.md` "Create your tokens", `THIRD_PARTY_LICENSES.md` "Licence notes for operators").
  `pai preflight` checks both without reading a value.

## Workflow

1. **Pick the stage.** `pai launch list` (offline) prints every stage with its step and backends.
   `pai launch presets transfer` / `pai launch presets cosmos3` list the presets and what each checks. A preset of
   the owner's own is a JSON file: `pai launch transfer --preset-file <path>/<name>.json`
   (Cosmos (`--model transfer2.5`), single view; [presets](references/stages.md#transfer-cosmos-single-view)).
   Per-stage notes: [references/stages.md](references/stages.md); the Transfer variant checks (`--keep-classes`,
   advisory, Cosmos only): [transfer](references/stages.md#transfer-cosmos-single-view). A world model inside
   AlpaSim's closed loop, or Transfer on whole clips before training:
   [world models](references/stages.md#world-models-in-the-loop-transfer-before-training).
   - The Alpamayo benches are `pai launch alpamayo-bench`. Its `judge` word is off by default, and its scores are for
     evaluation only: before a `judge` start, tell the owner its [licence note](references/stages.md#alpamayo-bench).
   - For a trainer of your own, an AlpaSim run keeps the steps of its rollouts with `--keep-steps` (plan
     `pai launch alpasim --nurec-run <run-id> --keep-steps`, or `pai launch alpasim-batch <batch.yaml> --keep-steps`).
     Decide it before the start: a later launch makes other rollouts
     ([Steps](references/stages.md#alpasim-alpasim-batch-alpagym)).
2. **Read its flags.** `pai launch <stage> --help`. Each flag names the env key it sends (`--input ncore` sends
   `INPUT=ncore`; `--x/--no-x` send 1 / 0). The epilog lists the rules the launcher's dry run checks (exactly one of,
   needs). Only flags given on the command line reach the launcher; the launcher owns every default. Backends,
   `--orch`, `--types`, `--reservation`, `--wait`, `--force`, `--run-tag`:
   [references/backends.md](references/backends.md).
3. **Read the inputs and the account.**
   - `pai status`: nothing of the same stage left running, the stacks there.
   - `pai preflight`: HF token, NGC key, egress. A plan skips these launch checks.
   - The input run, for example `pai runs show nurec/<run-id>` before an AlpaSim run on that scene.
   - A run of another launch (`--nurec-run`, `--alpagym-run`, `--autolabel-run`, `--wsm-run`, `--resume-from`) takes
     its run ID, `<stage>/<run-id>` or its `RUN_URI=`. The CLI sends the run ID and refuses a run of another stage.
     Validate and the runners find that run's folder in either form, so `--resume-from` continues a run of another day.
4. **Plan.** Run the command without `--yes`, for example
   `pai launch nurec --clip-id <clip-uuid> --backend batch`. It prints:
   - `+ KEY=value … bin/pipeline-run.sh stage nurec`: what the CLI sends (never the inherited environment);
   - the launcher's dry run. Step Functions path: `state machine: …  execution: <run-id>`, `input: {…}` and
     `[dry-run] aws stepfunctions start-execution …`. Direct EC2 path: a `try <type> <az> <market> →
     DryRunOperation` line and `DRY_RUN ok: request would have succeeded (<type>, <market>)`;
   - `start it: pai launch nurec … --yes` when the dry run passed.
   Exit 0 is a passing plan; 1 a CLI refusal; 2 a usage error or a launcher precondition; others are the launcher's.
5. **Check the plan** before the hand-over: the path (state machine or direct EC2), the backend, the instance types,
   every value in `input:` is the one meant (a run ID is used once), the region, and what bills (`docs/limits.md`
   guards, `docs/cost-model.md`). Tell the owner what will bill and for how long the guard lets it: the plan's
   `billing guard: <N> min (<source>)` line, with the minutes that it says the runner adds (NuRec's quality phase and
   options). A run that needs longer gets `guard_min` in its `[stages.<stage>]` section of `pai.toml`, never a flag
   (Step Functions and Batch after a deploy: the `pai-setup-deploy` skill).
   A Step Functions plan prints `WARNING: … is not this checkout's` (or `… the pins changed …`) when the deployed
   runner Lambda, `code/scripts/` or `pins.env` differs from the checkout; each line names the stack to deploy. The
   plan still passes. Give the owner the deploy plan `pai infra deploy <stack>` (`pai-setup-deploy`) first; a start
   before the deploy runs the deployed version, and a stale runner can refuse it (`InvalidInput`, nothing billed).
6. **Hand over.** Give the operator the plan's `start it:` line. The start prints `RUN_ID=<id>` and
   `RUN_URI=<its folder>`; on Step Functions it returns with `next: pai runs watch <dir>/<RUN_ID>`. Run IDs, output
   folders, `--wait`, Ctrl-C and direct EC2 following: [references/after-the-start.md](references/after-the-start.md).
   - With `--json` (plan `pai launch nurec … --json`), stdout is one JSON object: the plan's `start` is its
     `start it:` command (with `--json`), and the start's `started`, `ref`, `run_id`, `next` and `exit` name the run
     and its watch command. `started: false` with `error` (the launcher's last `ERROR` line) is a start that
     declared no run: read the error before you plan the start again.
7. **Follow it** with `pai runs watch <dir>/<RUN_ID>`, the start's `next:` line: a read with one line per event, the
   `end` line last and the result as its exit code (the `pai-inspect` skill). This step is the watch rule of every
   skill:
   - Any agent: `pai runs watch <dir>/<RUN_ID> --timeout N`, with N under the host's limit for one call (for
     example 100; Codex 240). Run it again while it exits 124 (still running): it repeats nothing.
   - Each event (Claude Code): run it with the Monitor tool, description `<stage> <RUN_ID>`, `timeout_ms` 1800000,
     no grep filter (the `end` line covers every end). At the deadline notice, start it again.
   - Only the result (Claude Code): run it with Bash and `run_in_background`; its last line and exit code are the
     result.
   - While it runs, read and plan: diagnose, or plan the next stage from the run ID. A stop is the operator's: run
     the plan `pai runs cancel <dir>/<RUN_ID>` and give the operator its `start it:` line.
   - Never follow the raw log `pai runs logs <dir>/<RUN_ID> --follow` with a background or monitor tool, and write
     no `sleep` loop over `aws`. A long log: `pai runs logs <dir>/<RUN_ID> --tail`.

## Skill rules

- Name an instance type with `--types` only when the owner asks for it, and say that an untested type can bill and
  fail.
- A run that makes a model from Alpamayo weights (AlpaGym `driver/`, the `model/checkpoint-<N>/` of `2edgesft` with
  `--recipe`, the export's `onnx/` and `engines/sm120/`) puts `LICENSE.OpenMDW-1.1` and a `NOTICE` next to it, and a
  `licence` block into `run.json` (the base model, its revision, the source record of each training input). Tell the
  owner to keep the two files with the model when they copy it.
- `--renderer omnidreams` and `sim-auto` run Cosmos Guardrail (`nvidia/Cosmos-Guardrail1`) on prompts and frames,
  fail closed; without its licence the launch stops before billing. Their images never leave the instance
  ([AlpaSim](references/stages.md#alpasim-alpasim-batch-alpagym)).
- No flag turns the guardrails off (`--offload-guardrail` only moves the guardrail models off the GPU). A runner log
  `FAIL: … IMDS …` or `guard_proxy: STOP` is a security control or the guardrail: never route around it; tell the
  owner ([references/troubleshooting.md](references/troubleshooting.md)).
- `--clip-id` runs, and the scenes and runs made from them, are PhysicalAI-AV outputs: no `aws s3 cp` to a local
  path, no scores or metric values in tracked files.
- A `--clip-id` plan (and `autolabel-train --train-clips|--eval-clips`) reads the NCore tree on huggingface.co (no
  token) and refuses a clip that its revision (`HF_DATASET_REV`, or `--hf-dataset-rev`; `--hf-revision` of
  autolabel, annotation and autolabel-train) does not have, with the page that lists
  the revision's clips: pick one of them, or a newer commit. `WARNING: cannot read the tree` means not checked; the
  runner checks the clip again.
- Auto-label checkpoints and driver weights are the owner's, pinned by sha256 under `datasets/` or `models/alpasim/`.
  The default AlpaSim driver VaVAM is research-only; the licence of each driver: `THIRD_PARTY_LICENSES.md`
  "Licence notes for operators".
- `HF_TOKEN` stays in the operator's shell for `pai preflight`, never as a flag value or in a log.

## Limitations

- A plan is not complete: `DRY_RUN=1` skips the HF / NGC / egress launch check, so `--yes` can still stop
  before billing where the plan passed. `pai preflight` covers that check.
- The Step Functions Validate runs after the start (input objects, deployed runner scripts, an unused run ID), with the
  stage rules of the deployed runner: a plan can pass and the execution still end `InvalidInput` within seconds,
  before any GPU starts. The plan's `WARNING` lines (step 5) show a deployed runner that is not the checkout's.

## Troubleshooting

| Symptom | Read first | Then |
|---|---|---|
| `Error: No such option` / exit 2 | `pai launch <stage> --help` | the flag is generated per stage; a stage without it does not take it |
| `no capacity: next sweep in …` | nothing: the launch waits and sweeps again, for about an hour in all | let it wait, or Ctrl-C (closes the allocated run) |
| `InsufficientInstanceCapacity`, `no capacity for:` | `pai status` | other `--types`, `--backend batch`, later; `docs/runbooks/gpu-capacity-exhausted.md` |
| refused as stale scripts | `pai infra diff PhysicalAiAutoBase` | the operator redeploys `PhysicalAiAutoBase` (`pai-setup-deploy`) |
| `InvalidInput` after the start | `pai pipeline show <RUN_ID>` | `docs/runbooks/step-functions-execution-failed.md` |
| plan `WARNING: the runner Lambda … is not this checkout's` | the plan's other `WARNING` lines | the plan `pai infra deploy PhysicalAiAutoOrchestration` (and `PhysicalAiAutoBase` if named) to the operator (`pai-setup-deploy`) |

Other symptoms (quota, reservation, register, claim, AlpaSim scenes, maps, driver plugins, OmniDreams, NuRec `INCOMPLETE`):
[references/troubleshooting.md](references/troubleshooting.md).

## References

- Read [references/stages.md](references/stages.md) when you plan a stage: what each stage needs beyond its `--help`.
- Read [references/backends.md](references/backends.md) when you choose `--orch`, `--backend`, `--types` or
  `--reservation`, or check a stage's stack and gate.
- Read [references/after-the-start.md](references/after-the-start.md) when the operator has started a stage: run IDs,
  output folders, `--wait` and Ctrl-C.
- Read [references/troubleshooting.md](references/troubleshooting.md) when a symptom is not in the table above.
- Read [references/upstream.md](references/upstream.md) when the owner asks how NuRec, Cosmos or Curator work
  inside a run (NVIDIA's skills).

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

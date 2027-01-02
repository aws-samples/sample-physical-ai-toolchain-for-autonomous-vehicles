---
name: pai-inspect
description: Read-only diagnosis of the deployment and its runs - what is running or billing, whether a run finished and what it wrote, why a run, Batch job or execution failed, what differs between two runs, why a clip read is AccessDenied, the checks before and after a launch, and the read-only AWS CLI calls where pai has none. Use when the owner asks is it still running, is it stuck, what bills now, show the log or run.json, or follow a run. Not for starting a stage (pai-launch) or a pipeline (pai-pipeline), cancel, repair, cache fill or a run's GPU-hours (pai-ops), whether one change explains a difference (pai-flywheel), or deploys (pai-setup-deploy).
---

# pai-inspect: read-only diagnosis

## Purpose

See the state of this deployment and its runs without changing anything. Use the CLI's `read` commands first: they
use a read-only session, mask secrets and stay off hidden prefixes. Use read-only AWS CLI calls only for what the CLI
does not cover (the GPU region's Batch jobs, EC2 instances, Lambda logs, the status record). A fix that bills or
changes something is the plan of another skill (Not for).

## When to use

- "Is anything still running or billing?", "is my run stuck?", "did it finish?", "what did it write?", "why did it
  fail?", "what differs between these two runs?".
- An `AccessDenied` on a clip or its sidecar.
- Before a launch (the inputs exist, no run of the same stage runs) and after it (nothing is left running).

## Not for

- An end-to-end test before a release: `pai-e2e-test`. Starting or rerunning a stage: `pai-launch`. Chained stages and
  many clips: `pai-pipeline`. A clip search: `pai-search`.
- Cancelling or repairing a run, the cache fill, MLflow, the lineage graph, the dashboard, the cost tags and the
  GPU-hours of a run (`pai runs lineage … --time`): `pai-ops`.
- Deploys, secrets and teardown: `pai-setup-deploy`. Whether a result is attributable, approved or gated:
  `pai-flywheel`. Work with the desktop's tools: `pai-desktop-tools`.

## Prerequisites

- The operator's AWS credentials in the shell. A read-only role covers the reads; the egress check of `pai preflight`
  also invokes the `PreflightCheck` Lambda. `--region` is the GPU region, `--src-region` the data-lake region.
- `HF_TOKEN` in the operator's environment for the licence checks of `pai preflight`, never on a command line.
- The `pai runs` commands take `<dir>/<RUN_ID>`, the folder key or its `RUN_URI=`. `<dir>` is the stage, but
  `transfer-mv` writes to `transfer`, and every `cosmos3-*` stage writes to `cosmos3`. A ULID run ID works in any letter
  case. Where each ID, folder and record is: [references/run-ids-and-paths.md](references/run-ids-and-paths.md).

## Workflow

1. **The account.** `pai status [--regions R,R]`: stacks, running instances, Batch jobs, running cache fill builds,
   NAT gateways, and each standing cost as a WARN (not a FAIL). Past cost is in Cost Explorer, what bills in
   `docs/cost-model.md`. State no amount: for one, point to the AWS Pricing Calculator (https://calculator.aws/).
   `pai smoke`: the post-deploy checks. `pai preflight`: tools, credentials, quotas, secrets (never their values),
   licences, egress. `pai setup`: per feature, what is done and the next commands. Exit codes:
   0 no FAIL, 10 all skipped, 4 a FAIL, 2 a precondition missing.
2. **An execution.** `pai pipeline list [--machine KEY] [--limit N]`, then `pai pipeline show EXECUTION [--json]` (a
   name or ARN): status, start, stop, error and cause. Map the error with the table of
   `docs/runbooks/step-functions-execution-failed.md`.
3. **The runs of a stage.** `pai runs list [--lake]`: every stage with its runs by state and its newest run.
   `pai runs list DIR [--since YYYY-MM-DD] [--status S] [--param KEY=VALUE] [--lake]`: that stage's runs, newest
   first; on a long history give `--since`. `--param` keeps the runs whose `run.json` params hold that value
   (`alpasim --param renderer=sim-auto`). A running run shows its minutes against the stage's limit; `past its …
   limit` can be stuck.
   - `ALLOCATED`: a launch or a pipeline reserved the run ID and no compute has it. It is not running and bills
     nothing; its line says what it waits for. If it will not start (`Will not start`, `Not started`), run the plan
     `pai runs cancel DIR/RUN_ID` (`pai-ops`) and give the operator its `start it:` line.
   - Many runs at once (all failed runs of a week, the latest good run of a clip): an Athena `SELECT`
     ([references/aws-reads.md](references/aws-reads.md)).
4. **One run.**
   - `pai runs show DIR/RUN_ID [--lake]`: `run.json` (masked) with status, params, inputs, timings, `failure.phase`,
     `compute.attempt`, `resume`, the quality gate and `tagged`. A run without `run.json` has no `runs show`: read its
     log.
   - `pai runs logs DIR/RUN_ID`: the last MiB of the runner log (`--head`: the first); grep it for `PHASE`. On
     PhysicalAI-AV data or NVIDIA scenes it prints `[result lines withheld: …]` in place of AlpaSim's
     result lines and the drivers' reasoning text, and `pai ui` shows the values. Never read those lines another way.
   - `pai runs logs DIR/RUN_ID --file NAME`: another text file of the run's folder, its path as `pai runs files`
     lists it (`train.log`, `aux.log`), with the same withheld lines; on those runs only the runner log
     and the logs without result values that its refusal names.
   - `pai runs logs DIR/RUN_ID --follow` holds the terminal until the run ends: read the log again instead.
   - `pai runs watch DIR/RUN_ID` (or an execution's name or ARN): follow a run, one line per event, the `end` line
     last with `next=`, the read to run next; a search embed adds `progress` lines (clips done, rate, estimated end).
     Exit 0 succeeded, 1 any other end, 124 still running at `--timeout`.
     Give `--timeout N` below the host's limit for one call, and run it again while it exits 124 (the watch rule of
     the `pai-launch` skill).
   - `pai runs files DIR/RUN_ID`: names and sizes, no content. `pai runs lineage DIR/RUN_ID`: what it read and wrote,
     the runs it came from and the runs that read it, from the `run.json` records (no lineage stack needed).
   - `pai runs tracks nurec/RUN_ID|nurec-render/RUN_ID [--camera CAM [--at S]]`: the cuboid tracks of the scene and
     what a camera sees of them (ID, class, distance, part of the frame, fit for a harvest), read by range from the
     operator's computer. Run it only on scenes of the owner's drives; a PhysicalAI-AV scene: on the desktop. The
     objects to harvest: the `pai-launch` skill (`--harvest --nurec-run`).
   - `pai runs diff REF REF`: what differs between two runs' records. It reads `run.json` only, so it also works on
     PhysicalAI-AV runs. Whether one change explains the difference, and what that means for a gate: the
     `pai-flywheel` skill.
   - `pai runs compare RUN RUN` copies the mp4s of two finished transfer runs to a local folder. Run it only when the
     owner asks for that copy, and only for runs on the owner's own drives. It refuses runs on PhysicalAI-AV: compare
     those on the desktop.
   - The detail of each read (a caption run, the watch events, the withheld lines, the refusals of `runs compare`):
     [references/run-reads.md](references/run-reads.md).
5. **The data lake's jobs and drives.** `pai runs jobs [--queue Q]`: the Batch jobs of the last 7 days.
   `pai runs job JOB_ID` (an array child: `JOB_ID:INDEX`): status, exit code, input, environment (secrets redacted)
   and the last 1000 log lines. `pai data status --drive DRIVE`: the extraction verdicts and each file's way from raw
   to clips; `--run RUN`: the NCore job's checks; neither: every drive.
6. **Other state.** `pai search show RUN_ID`, `pai desktop status`, `pai cache status [--build ID]` (the latest build
   of the GPU side and of the data-lake side; a side that is not deployed prints its setting and deploy line).
7. **Beyond the CLI.** Only read-only AWS CLI calls (`describe-`, `list-`, `get-`, `head-`, `lookup-`, `filter-`,
   `batch-get-`, `s3 ls`, `s3 cp` to `-`, `logs tail`, Logs Insights): the GPU region's Batch jobs, EC2 instances,
   Lambda logs, the status record. The commands:
   [references/aws-reads.md](references/aws-reads.md).
8. **After a run.** `pai status` again: no instance, Batch job or execution is left that nobody expects.
9. **The UI.** To browse every step's runs, logs and outputs, the operator opens `pai ui` (read-only on 127.0.0.1;
   it holds the terminal until Ctrl-C). `--operate` serves start buttons: it is not for diagnosis.

## The data classification (`pai-pii`)

Each object under `PII_PREFIXES` has the tag `pai-pii`: `unredacted`, `redacted` or `none`. With
`[stages.anonymise] enabled = true` (it refuses `unredacted`; an untagged object stays readable) or
`[storage] pii_strict_reads = true` (only `redacted` and `none`), the compute roles' reads of the data lake's `clips/`
refuse some classes. Under those gates, an `AccessDenied` on a clip or its sidecar is usually its class, not a missing
grant. Check it with `pai config show`, `pai data pii-report` and `pai runs show DIR/RUN_ID` (`tagged`). What sets
each class and who reads what: [references/pai-pii.md](references/pai-pii.md).

## Troubleshooting

| Symptom | Read | Runbook (`docs/runbooks/`) |
|---|---|---|
| an execution `FAILED` / `TIMED_OUT` / `ABORTED`, a `pai-auto-*` alarm | `pai pipeline show <name>` | `step-functions-execution-failed.md` |
| a stage plan's `WARNING: … is not this checkout's` or `… the pins changed …`, or `InvalidInput` after a plan that passed | the plan's `WARNING` lines (each names its stack), `pai infra diff <stack>`, `pai pins deployed` | the deployed runner Lambda, `code/scripts/` or `pins.env` is older than the checkout: the plan `pai infra deploy <stack>` to the operator (`pai-setup-deploy`) |
| `InsufficientInstanceCapacity` or `MaxSpotInstanceCountExceeded` on each try, `no capacity: next sweep in …`, `no capacity for: …` | the launch output, `pai runs watch` (`wait` lines), `pai status` | the launcher tries Spot, then On-Demand, on each type and AZ, waits and sweeps again; nothing bills while it waits, so let it wait (no cancel). `gpu-capacity-exhausted.md` |
| a Batch job `FAILED`, or `SUCCEEDED` with no output | `pai runs job <job-id>` (data lake), `aws batch describe-jobs …` (GPU region), `pai runs show` | `batch-job-failed.md` |
| an unexpected bill | `pai status --regions R,R` (the WARN lines), `pai desktop status` (kept disks) | `docs/cost-model.md` |

Other symptoms (NuRec, AlpaSim, caption runs, the cache, the desktop, stale scripts, a launch
template in use, a mirror sync, an execution `RUNNING` after `run.json`) and the upstream NVIDIA skills:
[references/symptoms.md](references/symptoms.md). Index of every runbook: `docs/runbooks/README.md`.

## Skill rules

- Reads only. Never stop, terminate, delete or restart anything, even when a runbook's Rollback names the command
  (`aws stepfunctions stop-execution`, `aws ec2 terminate-instances`): show it to the operator. A stop is the plan
  `pai runs cancel DIR/RUN_ID` (`pai-ops`) and its `start it:` line.
- The Secrets rule below covers the raw reads too: no `--with-decryption`, no `secretsmanager get-secret-value`, no
  `sts` or `configure export-credentials` credential calls. The secret commands (`pai desktop connect`,
  `pai desktop password`, `pai track ui`) are the operator's, in their own terminal. If a raw read shows something
  like a token or a password, do not repeat it: tell the operator where it is.
- The outputs of the operator's own drives also stay in the account's private buckets and on the desktop. Read text
  records to `-` only: `run.json` and the logs of any run, a result file only of a run on the operator's own data.
  Never copy videos, USDZ scenes, NCore sequences or other outputs to a local path; `pai runs compare` on the owner's
  ask is the one exception.
- The results of runs on PhysicalAI-AV data or NVIDIA scenes reach the owner only through the CLI's states, counts and
  IDs, `pai ui` and the desktop.
- Raw reads skip the CLI's masking: stay off `runs/desktop/` (the desktop workspace backups; `runs/desktop/labels/`
  is fine) and `state/reuse/`.
- A guardrail block in a log is a result, not a failure to work around.
  A Transfer run's cause names the check that blocked (`BLOCKLIST` or `QWEN3GUARD` on the prompt,
  `VIDEOCONTENTSAFETYFILTER` on the generated video) and, for `BLOCKLIST`, the prompt with the matched words masked
  (`****`): give the owner the words to change; the same prompt is blocked again.

## References

- Read [references/run-ids-and-paths.md](references/run-ids-and-paths.md) when you resolve a run ID, a run folder,
  its register or status record, or a pipeline's record, or need a file other than the runner log (`train.log`).
- Read [references/run-reads.md](references/run-reads.md) when a read needs more than its line above: the machine
  keys and errors, the statuses of `runs list`, a caption run, the withheld lines, the watch events and exit codes,
  the fields of `runs diff`, `runs compare`, the data lake's jobs, the cache status, log retention.
- Read [references/aws-reads.md](references/aws-reads.md) before a raw AWS CLI read: Athena, EC2, the GPU region's
  Batch jobs, Logs.
- Read [references/pai-pii.md](references/pai-pii.md) when a clip or sidecar read is `AccessDenied`.
- Read [references/symptoms.md](references/symptoms.md) when a symptom is not in the table above.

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

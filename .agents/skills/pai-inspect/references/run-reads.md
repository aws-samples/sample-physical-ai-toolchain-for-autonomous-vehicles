# The detail of the reads

Read this when a read needs more than its line in SKILL.md: what it prints, its options and its exit codes.

## The account

- `pai smoke`: an undeployed stack is SKIP. `PhysicalAiAutoLakeCacheFill` missing while a caption path is deployed is
  a FAIL.
- `docs/cost-model.md` also says what each stack bills while it exists.

## An execution

- `pai pipeline list --machine KEY`: the keys are `loop`, `transfer`, `improve-loop`, `alpasim-library`,
  `flywheel-outer` and `<stage>-stage`.
- The errors that `pai pipeline show` prints, mapped in the table of
  `docs/runbooks/step-functions-execution-failed.md`: `InvalidInput`, `RunnerFailed` (with the runner's failed
  phase), `OutputsMissing`, `Ec2LaunchFailed`, `RunnerTimedOut`, `LibraryBatchFailed`.

## The runs of a stage

- `pai runs list` without a stage: every stage (`runs/stage=<dir>/`, and a stage with status records but no folder
  yet) with its runs by state and its newest run.
- `pai runs list <dir>` reads the status records in `catalog/status/` (a final record needs no `run.json` and no
  backend call) and the run folders without a record. It merges the status of any other run from `run.json`, its
  execution, its instance or its job.
- `--status` takes `allocated`, `running`, `interrupted`, `succeeded`, `failed`, `cancelled`, `lost` or `unknown`;
  `failed` also takes timed-out and aborted runs. `lost`: not final, past its deadline, no `run.json`.
- `--since` also limits the status partitions that the command reads: use it on a long history.
- `--param KEY=VALUE` keeps the runs whose `run.json` params hold KEY with VALUE: a string as it is, any other value
  as JSON (`true`, `3`). Give it again for more; a run matches each. It also reads the `run.json` of each run that a
  final status record lists, so give `--since` on a long history. A run's inputs are not params: `pai runs lineage`
  names the runs that read a run's outputs.
- An `ALLOCATED` run has no limit. Its line says what it waits for:
  - `Waiting to start (the earlier steps of <pipeline> run)`
  - `Will not start: <pipeline> ended FAILED`
  - `Not started: its launch did not start it`
- The plan `pai runs cancel <dir>/<RUN_ID>` (`pai-ops`) shows the record and that it would write `cancelled`.

## pai runs show

- It prints `run.json`: status, params, inputs, timings, `failure.phase`, `compute.attempt`, `resume` and the quality
  gate. It prints the record, not the outputs.
- `--lake` reads the data lake's ingest runs (`ncore`, `anonymise`). The `caption`, `search` and `search-query` runs
  are read in the data lake without it. A search writes no `run.json`, so `runs show` prints its status and its result
  file.
- A run of the artifacts bucket adds `tagged`: `true` when the end of the run tagged its objects with `pai-pii`,
  `false` when it could not (a denied or slow call; the run itself is unaffected). The plan
  `pai runs repair <dir>/<RUN_ID>` (`pai-ops`) tags them.
- stderr gets the run's identity: the short `identity.sha256` (the same for two runs of one plan on one deployment)
  and `complete`, or the unresolved parts. stdout holds the JSON alone: parse only stdout. With stderr merged in
  (`2>&1`), a JSON parser stops at the identity line (`Extra data`).
- An `alpasim-batch` run: `--causes` prints each launch that did not end OK, with its run ID, scene, cause and its
  line, and no metric value.

## A caption run

- `pai runs show caption/<RUN_ID>` gives the params `captions_checked`, `captions_withheld`, `tags_withheld`,
  `tags_filled` (the tags entries with a left-out field, named under `filled`) and `nvidia_driver`.
- Its outputs are `captions-withheld` and `tags-withheld` beside `captions` and `tags`. Its folder holds
  `text-guardrail.json` (keys and verdicts only).
- Its log has the `text guardrail:` lines (the setup, the driver, `ready`, the check). It names keys and counts,
  never a caption.
- Exit 3: the text check did not run, and the job stored nothing. The `FAIL` line names why
  (`docs/design/cache-fill.md` D9, D10).

## pai runs logs

- It reads 1 MiB at most: the end of a log, or its start with `--head`; any other text file from its start, or its
  end with `--tail`. `pai runs files` lists names, not content.
- `--file NAME` reads another text file of the run's folder instead of the runner log: its path in the folder, as
  `pai runs files` lists it (`train.log`, `aux.log`, `configs.txt`), with the same withheld lines. On a
  run on PhysicalAI-AV data or NVIDIA scenes, or without its `run.json` yet, it reads only the runner log and the
  logs without result values (NuRec's `train.log` and `aux.log`, AlpaSim's `image-build.log`; the refusal names
  them) and refuses any other file, which can hold result values (`quality.json`, `quality.log`, AlpaSim's service
  logs): `pai ui` shows it. Not with `--follow`.
- The withheld lines: on a run on PhysicalAI-AV data or NVIDIA scenes (also a scene file that is not from a NuRec run
  of this pipeline), or on a run without its `run.json` yet, it prints one `[result lines withheld: …]` line for each
  block of AlpaSim's result lines and of the drivers' reasoning text (`Chain-of-Causation:`; also with `--follow`).
  `pai ui` shows the result values. Never read those lines another way.
- `--follow` prints, from the last MiB, the log as it grows, on any path. A Step Functions run adds its states and
  ends with the execution's status, error and cause. A direct EC2 run ends when its `run.json` is written or its
  instance ended. Exit 0 when it succeeded, 1 when not. It holds the terminal until the run ends, so read the log
  again instead.
- Log retention: every log group keeps 30 days (`[global] log_retention_days`), the VPC flow logs 90 days
  (`audit_log_retention_days`). A destroy of its stack deletes the log group. A Batch job's log:
  `pai runs job <job-id>`.

## pai runs watch

- It takes `<dir>/<RUN_ID>` or an execution's name or ARN. It prints one line per event and no log line: `attach`
  first (the status when the watch starts, no history), then `state`, `phase`, `wait`, `relaunch`, `child`, `warn`,
  and `end` last with `next=`, the read to run next.
- Exit 0: succeeded. 1: any other end. 3: the reads failed. 124: still running at `--timeout`. 130: Ctrl-C. After 3,
  124 and 130 the run goes on. `--json` gives JSON Lines.
- A stop is the operator's: the plan `pai runs cancel <dir>/<RUN_ID>` (`pai-ops`) first.

## pai runs lineage

- It prints what a run read and wrote: what produced its inputs and which runs read its outputs, from the `run.json`
  records. It needs no lineage stack; the Neptune lineage graph is `pai-ops`'.

## pai runs diff

- It prints one row for each field that differs between the two runs' records: the request, the harness, params,
  inputs, compute and, for a batch, its library, scene set and split seal.
- The last line says whether one change explains the difference: `attributable: yes (1 change: …)`,
  `confounded: N changes (…)`, `not comparable: …` or `no change`.
- It reads `run.json` only, so it also works on PhysicalAI-AV runs.

## pai runs compare

- It copies the mp4s of two finished transfer runs, Cosmos (`--model transfer2.5`) or Cosmos 3 (`--model cosmos3`),
  to a local folder (`build/transfer-compare/`, or `--out`) with `compare.md`. It is a read kind, but not a plain read.
- Run it only when the owner asks for that local copy, and only for runs on the owner's data: clips of their drives
  under `clips/source=<own source>/` and NCore copies of their drives.
- It refuses runs on PhysicalAI-AV and, fail closed, a run with a `data_licence` note whose inputs name no source
  (`datasets/`): compare those on the desktop.

## The data lake's jobs and drives

- `pai runs jobs --queue` takes `ingest`, `anonymise`, `caption`, `recording` or `dataset-import`.
- `pai runs job <job-id>` withholds AlpaSim's result lines as `pai runs logs` does, also for a job without a run.
- `pai data status --drive <drive>`: the newest extraction's verdict, the current one (the newest PASS), and each
  file's way raw, QC, anonymised, clips. `--run <run>`: the NCore job's checks. Neither: every drive with its videos,
  recording files and recording verdict.

## The cache status

- `pai cache status [--build <id>]` reads the latest CodeBuild build of each side: the GPU side
  (`PhysicalAiAutoCacheFill`, `--region`) and the data-lake side (`PhysicalAiAutoLakeCacheFill`, `--src-region`). Each
  build shows its id, status, phase, start, end and log link.
- A side that is not deployed prints its stack, setting and deploy line. `--build` reads the side of that ID's
  project. `--json` gives `{"gpu": …, "lake": …}`. Exit 1 when no side is deployed.

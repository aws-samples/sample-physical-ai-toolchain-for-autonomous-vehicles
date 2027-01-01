# After the start of a stage

Read this file when the operator has started a stage and you need its run ID, its output folder, what `--wait` or
Ctrl-C does, or how a direct EC2 launch follows its instance; and before you hand over a direct EC2 start of
`alpasim-env` or `nurec-serve`.

## What the start prints

- The start prints one `RUN_ID=<id>`, then `RUN_URI=<its folder>`. The ID is a ULID that the start allocates with its
  register and status records in the data lake; on Step Functions it is also the execution name.
- A start without these records refuses before anything bills, and a runner whose claim fails stops before its work.
- The plan shows a preview run ID (direct EC2) or `<run-id>` (Step Functions), which no record has: the real ID comes
  only with `--yes`.

## Output folders

Outputs go to `s3://<artifacts-bucket>/runs/stage=<dir>/dt=<dt>/run_id=<RUN_ID>/`. `<dir>` is the stage, except that
transfer-mv writes to `transfer`, and every `cosmos3-*` stage writes to `cosmos3`. `dt` is the UTC date of the ID.

## Following in the operator's terminal

- Step Functions: the start returns, and its last line is `next: pai runs watch <dir>/<RUN_ID>`. With `--wait` it
  follows the run to its end in that terminal instead: the runner log with the execution's states, its status, error
  and cause, then the `end` line. The exit code is the execution's.
- Direct EC2: `bin/run-gpu.sh` follows the instance log to the end either way, then prints the same `next:` line.
  While it follows, it starts the run again after a Spot reclaim; after Ctrl-C or a closed terminal it does not, and
  the instance still stops by itself. The agent watches the same run with `pai runs watch`.
- The services on direct EC2 (`pai launch alpasim-env` and `pai launch nurec-serve` with `--orch ec2`, or with
  `--orch auto` when `PhysicalAiAutoOrchestration` is not deployed) follow their instance until the service stops:
  its idle stop (`--idle-minutes`), `--max-episodes` (alpasim-env), `--hours` (nurec-serve) or the billing guard.
  Before the hand-over, tell the operator to run that `start it:` line in a terminal of their own, which stays busy
  while the service runs. On Step Functions the same start returns at once with its `next:` line.
- Ctrl-C stops following only. On Step Functions it prints the `aws stepfunctions stop-execution` command, which is
  the operator's.

## Other reads of a started run

`pai runs list <dir>`, `pai pipeline show <RUN_ID>`, `pai runs show <dir>/<RUN_ID>`, and for a long log
`pai runs logs <dir>/<RUN_ID> --tail`. Diagnosis of a failed run is the `pai-inspect` skill.

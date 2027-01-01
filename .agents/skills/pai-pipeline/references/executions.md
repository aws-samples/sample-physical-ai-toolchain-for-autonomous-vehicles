# Executions, pipeline IDs and child runs

Read this file when you need the names of a pipeline's executions and child runs, what a start prints, what `--wait`
does, or where a pipeline's records are. The full rules: `docs/orchestration.md` "Pipeline IDs and child run IDs" and
"`pai launch`".

## What a start prints

- `pipeline ID: <pipeline-id>` and `started: <execution-arn>`.
- Each child has its own run ID (a ULID) in the execution input (`run_ids`, or `jobs[i].run_id` of the Map) and in its
  records, which name the pipeline.
- The pipeline record is `catalog/pipelines/dt=<dt>/<pipeline-id>.json` in the data lake.
- Each child writes its own run folder `runs/stage=<dir>/dt=<dt>/run_id=<run-id>/`. `pai pipeline show` and the UI
  list the children.

## Execution names

- The pipelines' executions are `loop-<pipeline-id>`, `transfer-<pipeline-id>`, `improve-loop-<pipeline-id>` and
  `alpasim-library-<pipeline-id>`.
- A child of the improve loop is a stage execution named by its run ID: `run_ids` `alpasim_base`, `alpagym` and
  `alpasim_trained` of the input. `pai pipeline show <execution>` lists them, and `pai pipeline show <child-run-id>`
  reads one.
- The executions of a `<stage>-stage` machine come from `pai launch <stage>`: each name is that run's ID (a ULID), so
  `pai pipeline show <RUN_ID>` reads it.
- A start from the console without IDs gets IDs that the runner Lambda derives from the execution, with their records.

## Following an execution

- Without `--wait`, the start's last line is `next: pai runs watch <execution>`. Follow it with the watch rule of the
  `pai-launch` skill; its `child` lines name each child run.
- `--wait` on a start follows the execution in the operator's terminal: the improve loop's children in turn and the
  loop's two runs (each runner log with the states), a Transfer Map's children by status, which then writes the
  summary of its pipeline record. The exit code is the execution's, and Ctrl-C stops following only.
- A child run's status and log: `pai runs list <dir>`, `pai runs logs <dir>/<child-run> --tail`, or
  `pai runs watch <dir>/<child-run>` (the `pai-inspect` skill).

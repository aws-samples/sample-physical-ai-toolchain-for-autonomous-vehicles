# S3 layout and run IDs in code

Read this when code builds an S3 key, finds the folder of a run, makes a run ID or writes a run record.

- `stacks/layout.py` is the one source of S3 keys, run and drive IDs and lifecycle values
  ([design](../../../../docs/design/s3-layout.md)). Code reads it and writes no copy of them.
- Build no `runs/stage=<stage>/dt=<dt>/run_id=<id>/` key by hand. A run's folder is `layout.run_prefix` of a ULID run
  ID (`layout.run_folders` / `find_run_folder` for a probe; the CLI: `Reader.run_base`; bash: `scripts/run_paths.sh`
  `pai_find_run`, which a runner loads with `pai_layout_fetch`; a URI rule: `stages.run_in`).
- Run IDs come only from `scripts/run_catalog.py allocate` (a pipeline's: `run_catalog.py pipeline`, its pipeline ID
  first), once per run, in the launcher that starts it (the clock check and the register record). A Step Functions
  start without IDs gets them from the runner Lambda (`derived_ids`, `stage_run_id`). A plan shows a
  `run_catalog.py new` ID, which no record has. New code makes no run ID of its own.
- Deployed code loads `layout.py` and `run_catalog.py` from its own folder (the deploys put them there;
  [where](../../../../docs/design/s3-layout.md#where-the-record-tools-run)) and writes records only through
  `run_catalog.host_store()`.

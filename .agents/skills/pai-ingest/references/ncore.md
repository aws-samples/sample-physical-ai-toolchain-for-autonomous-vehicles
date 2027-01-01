# NCore: conversion, checks and the GPU side

Read this file when you plan `pai data ncore`, `pai data ncore-export` or `pai data sync-ncore`, read the checks
of an NCore run, or the owner asks for NuRec with the lidar of their drive ("NuRec with my lidar on drive X").

## Own drive with lidar to NuRec

The steps go in this order. Each step takes the ID or the values that the step before it printed. Each start is the
operator's: plan it and give the operator its `start it:` line.

| Step | Takes | Prints (a run command: its start) |
|---|---|---|
| `pai data ncore --drive <drive> --start-s <s> --duration-s <n>` | the drive | `RUN_ID=<ncore-run>` and `output: s3://<restricted-bucket>/ncore/…/run_id=<ncore-run>/` |
| `pai data status --run <ncore-run>` (a read) | the NCore run | PASS or FAIL, the reasons and the warnings |
| `pai data ncore-export --drive <drive> --run <ncore-run> --allow-unredacted` | a PASS NCore run | the export's `RUN_ID=`, then `DATASET_S3=`, `CAMERAS=` and `LIDAR=` |
| `pai launch nurec --dataset-s3 <DATASET_S3> --cameras <CAMERAS> --lidar <LIDAR>` (`pai-launch`) | those values | `RUN_ID=<nurec-run>` |
| `pai launch nurec-render --nurec-run <nurec-run>` or `pai launch alpasim --nurec-run <nurec-run>` (`pai-launch`) | the NuRec run | their own `RUN_ID=` |

The sections below give the detail of each step.

## Convert a window

`pai data ncore --drive lab03 [--start-s 10] [--duration-s 20]`. `--start-s` counts from the drive's time base, the
same base as the 4 s clips (clip k starts at 4k s). The `nurec:` line of `pai search show` and the clip page of
`pai ui` give the 20 s window around a hit or clip.

- The plan checks the current extraction (the newest PASS). It submits nothing for a drive that is not NCore-ready.
- With the anonymise gate on, the plan also waits for the anonymise job. That job starts after QC. It writes the
  blurred video of each camera that the verdict passed, and leaves the others out.
- Until the anonymise job is done, the plan refuses (`pai runs jobs --queue anonymise`). The `next:` line of
  `pai data status --drive lab03` says so.
- The start prints `RUN_ID=<run>` and its `output:` folder in the restricted bucket.

## Read the checks

`pai data status --run <run>` reads the job's `checks.json` in the restricted bucket: PASS or FAIL with reasons, and
each warning.

- The job writes `checks.json` last, at `checks/checks.json` of the output folder, not at the folder's root. The
  export copies it to the same key of the artifacts bucket.
- `poses:jitter:…` (a PASS too): the camera poses jump between frames. Tell the owner to check the odometry before a
  NuRec start. The `pai launch nurec` plan on the copy repeats the warning.
- `poses:jump:…` and `poses:foldback:…` (a PASS too): the times where the odometry jumps or the path turns back. The
  line names the clean span and its `--start-offset-us`, the start of `pai launch alpasim` on this drive's scene.
- `lidar_model_none:<id>`: the window has fewer than 2 frames of that lidar, or no rays, so that lidar has no lidar
  model ("The next stage").
- `lidar_model_shared:<id>`: more than `LIDAR_GRID_SHARED` of one frame's rays fall into one cell of the lidar
  model's grid (`containers/recording/ncore_convert.py`), so the grid is coarser than the lidar. It is a warning only.
- `pai data status` does not print the lidar models. `checks.json` is a readable record: read it to `-` with the
  folder of the start's `output:` line, written out in full:
  `aws s3 cp s3://<restricted-bucket>/ncore/…/run_id=<run>/checks/checks.json -`. Its `lidar_models` has one entry
  for each lidar: `rows`, `columns`, `grid_deg`, `frames` and `shared`, or `null` for a lidar without a model.
- `bev_video:<error>` (a warning only): the check videos failed. With a camera and a lidar, `checks/` holds
  `camera_<camera>.mp4` (the front camera) and `lidar_bev_<lidar>.mp4` (the first lidar from above), with the same
  frames and times; `checks.json` `bev_video` names them.

## Copy to the artifacts bucket

- `pai data ncore-export --drive lab03 --run <run> --allow-unredacted`: the plan lists each file of a PASS run that
  the export job copies to the same keys of the artifacts bucket (`--region`). Without `--run`, it takes the drive's
  newest PASS run.
- The start prints the export's `RUN_ID=` (`pai runs watch --lake ncore-export/<run>` follows it) and the values of
  the next stage: `DATASET_S3=` (the copy's `sequence/`), `CAMERAS=`, `LIDAR=` (the sequence's first lidar, or
  `none`) and, with a lidar, `LIDAR_ID=` for `pai launch autolabel`. Use them after the export ends. When the copy is
  there already, the plan prints the same values and copies nothing.
- The run page shows `checks/projection_*.png` of the copy. Points off the image at a standstill mean a calibration
  problem. A misfit only in motion means a timing problem. The export also copies the check videos.
- The NCore output of a Transfer run: `pai data sync-ncore transfer/<run> [--preset P]` (or `cosmos3/<run>`) copies
  its PASS sequences into `datasets/ncore/` of the artifacts bucket, with operator credentials.

## The next stage

The `pai-launch` skill plans the next stage, NuRec or the auto-labels:

```text
pai launch nurec --dataset-s3 s3://<artifacts-bucket>/ncore/…/run_id=<run>/sequence/ --cameras <ids> --lidar <id|none>
pai launch autolabel --dataset-s3 … --lidar-id <id>
```

Each lidar has a lidar model (`checks.json` `lidar_models`); plan NuRec on a lidar only with its model. For
`lidar_model_none:<id>`, convert the window again.

For a window with no road (indoor, a warehouse, a garage, off-road), plan NuRec with the road overrides of the
[`pai-launch` troubleshooting](../../pai-launch/references/troubleshooting.md) row `Too few road points`.

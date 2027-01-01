# Sample sets for the Alpamayo 2 Edge bench, and SFT data

Read this file when you plan `pai data upload-samples`, `pai data samples` or `pai data sync-samples`. The bench and
the recipe runs themselves are the `pai-launch` skill's. The outputs are operator data, private: the artifacts bucket
only.

## An operator sample set

`pai data upload-samples /abs/path/set --name set01` plans the upload of a sample set that the operator made:

- One `<sample-id>/` folder per sample: `sample.json` and the 22 frames (`docs/design/alpamayo2-edge.md` D10).
- For the bench's `judge` word, `sample.json` can carry `reference_cot` (AlpaJudge-RB), and `meta_action_history`
  with `meta_action_future` (AlpaJudge-RF). RF needs real frames of both front cameras: the plan names a sample
  whose RF it skips (a uniform fill).
- The plan checks the set as the bench does. It prints the content-addressed key
  `datasets/alpamayo2edge/samples/set01/<sha256>/` of the artifacts bucket and the `--samples` value.

Then the `pai-launch` skill: `pai launch alpamayo-bench --alpamayo-version 2edge --samples s3://…/`.

## A set from a drive's NCore window

No hand-made folder is needed:

1. `pai data samples --drive <drive> --run <ncore-run> --t0 4.0,9.5 --name own01 --allow-unredacted` builds an Edge
   bench sample set from an NCore window. It is a billed Fargate job. `--t0` counts seconds from the window's first
   rig pose; each sample takes 2 s before its t0 and 6.4 s after it. `pai data readiness <drive>` says whether the
   drive can.
2. After the job ends: `pai data sync-samples --drive <drive> --run <ncore-run> --name own01` copies the set into
   `datasets/` and prints the `--samples` value.

`pai data find` and `pai data erase` cover the copy by the drive.

## A set from an NCore sequence in the artifacts bucket

The sequence is in the artifacts bucket of `--region`: the `DATASET_S3=` of `pai data import --ncore`, or a folder
that another tool made under `datasets/`, with one meta `.json` and its `.zarr.itar` stores.

1. `pai data samples --sequence-s3 s3://<artifacts-bucket>/<folder>/ --t0 4.0 --name own02 --allow-unredacted`, in
   place of `--drive` and `--run`.
2. `pai data sync-samples --sequence-s3 s3://<artifacts-bucket>/<folder>/ --name own02`.

What the plan checks:

- It takes the cameras and the pose span from the meta `.json`. A folder under `datasets/` needs no `checks.json`; an
  import's `sequence/` needs its PASS `checks.json`. Missing cameras are a uniform fill.
- A sequence whose front camera has another name needs `--front-camera <camera>`: `camera_front` of a Boreas import,
  `ring_front_center` of Argoverse 2, never another slot's camera. Else the plan refuses it. `--front-camera` works
  with `--drive --run` too. The other sources' front cameras: `docs/datasets.md` §6.
- The plan, the job and `sync-samples` refuse a PhysicalAI-AV sequence.

Where the set goes, and who deletes it:

- A set of a `datasets/` folder is staged under `ncore/datasets/<folder>/samples/<name>/` and names the folder in its
  manifest.
- `pai data find` and `pai data erase` judge that staged set by its key. They take it, and its copy in `datasets/`,
  when the folder's key holds a run ID of the drive (a `pai data sync-ncore` copy). They do so also when a stopped
  job, sync or erase left it without its `manifest.json`.
- A set of any other folder is the operator's to delete.

## Training data for the Alpamayo 2 Edge SFT recipe

In place of a bench set, use the same command with `--format recipe` and no `--t0`:

```text
pai data samples --sequence-s3 s3://<artifacts-bucket>/<folder>/ --format recipe --name sft01 --allow-unredacted
```

- It writes the whole sequence in the recipe's Tartan layout to `recipe/<name>/` beside it.
- Use the same `--name` for each recording.

Then the `pai-launch` skill plans the recipe run:

```text
pai launch alpamayo-bench --alpamayo-version 2edgesft --alpamayo-args 'tartan01 20' --recipe sft01 --recipe-val-day <YYYY-MM-DD>
```

- `'tartan01 20'` is a 20-step check. Without the steps, the run is the recipe's full training and the evaluation of
  each checkpoint.
- The plan lists the recording folders. It refuses a split that the recipe would refuse (train and val at least 24 h
  apart).

# The phases of the test

Read this before you plan the first step of a phase. Each command here is a read or a plan. When the two regions differ,
add these options right after the command path: `--region <gpu-region> --src-region <data-lake-region>`. The guard mode
`auto` always needs them there.

For every run, PASS needs two reads, and the phase adds its own:

- `pai runs watch <stage>/<run-id>` ends with `exit=0`.
- `pai runs files <stage>/<run-id>` lists `run.json` and the outputs that the phase names.

The runs of phases 3 to 9 stop their own instances. Their outputs stay until phase 11, where the owner decides.

## 1. Deploy the commit

- **Before:** the checkout is clean and on the commit. No run is active (`pai status`).
- **Plan:** `pai infra diff`, then `pai infra deploy <Stack> <Stack>` with the changed stacks. Read each replacement,
  deletion and IAM change. Name each stack that stays out, with the reason.
- **Then:** if the caption image changed, plan `pai cache fill --fill image` after `PhysicalAiAutoIngest` is deployed.
  The plan must say that the image is not in ECR. No upload or import starts before the fill ends.
- **PASS:** `pai infra diff <Stack>` shows no difference for each deployed stack. After a fill, `pai cache status` shows
  `SUCCEEDED`.
- **Clean-up:** none.

## 2. Checks after the deploy

- **Run:** the reads of [checks after
  deployment](../../../../docs/checks-after-deployment.md#the-first-deploy-upload-and-runs): `pai setup`,
  `pai preflight`, `pai smoke`, `pai status`, `pai cache status`.
- **PASS:** no FAIL. A FAIL of a part that the test does not use goes into the result table with its reason.

## 3. First simulation

- **Plan:** `pai launch alpasim` with its defaults: an NVIDIA scene, and no data of yours.
- **PASS:** the files hold a video and `aggregate/`.

## 4. Your own video

- **Plan:** `pai data upload <file.mp4> --source <source> --camera <camera>`. Use a real recording of 20 s or more.
- **PASS:** `pai data status --drive <drive-id>` shows the quality check passed, each camera cut and its windows
  captioned. With anonymisation on, it shows that stage too.
- **Clean-up:** keep the drive for phase 7. To erase it is the owner's decision (`pai-ingest`).

## 5. A public dataset with NCore

- **Before:** the source and its licence are recorded ([datasets](../../../../docs/datasets.md)).
- **Plan:** `pai data import argoverse2 --scenes <scene-id> --cameras all --ncore`. This source has labels and a map, so
  the later phases can test road users and the map. `boreas` and `tartan` with anonymisation on need two imports.
- **PASS:** the `dataset-import` run passes, and `pai data readiness <drive-id>` gives `yes` for `ncore` and names the
  next plan. If it gives no map for a source that has one, read the log of the import job:
  `pai runs jobs --queue dataset-import`, then `pai runs job <job-id>`.

## 6. 3D scene, labels, variant

Three runs on the drive of phase 5. Each can pass or fail alone.

- **3D scene:** the `pai launch nurec --dataset-s3` plan of `pai data readiness <drive-id>`, with the cameras that
  [datasets](../../../../docs/datasets.md#6-ncore-for-nurec) gives for the source.
  **PASS:** the files hold `last.usdz`. For a source with labels, `scene_tracks` in
  `pai runs show nurec/<run-id>` is more than 0.
- **Labels:** `pai launch autolabel --dataset-s3 <sequence>` with the `--checkpoint-s3` and `--checkpoint-sha256` of
  your checkpoint, then `pai launch annotation --autolabel-run <run-id>`.
  **PASS:** the files hold `cuboids.json`, then one review video for each camera.
- **Variant:** `pai data sync-clips --drive <drive-id>` when the GPU side cannot read the lake, then
  `pai launch transfer --clips <clip-key> --preset <preset>` with a name from `pai launch presets transfer`.
  **PASS:** the files hold a video in `outputs/`. A video in `rejected/` means that the run and its gate worked: try
  one other clip or seed before you call it a fail.

## 7. Index and search

- **Before:** the captions of phases 4 and 5 are there. The count of clips that wait is small.
- **Plan:** `pai search embed`, then `pai search query "<text>"` and `pai search query --query-clip <clip-key>`.
- **PASS:** `pai runs show search/<run-id>` of the embed run gives all clips done and none refused. A clip of phase 4
  or 5 is in the hits of a query with its source as the filter (`--filter source=<source>`).

## 8. Simulation in your scene, and the judge

- **Plan:** `pai launch alpasim --nurec-run <run-id> --driver alpamayo2_edge_1cam --front-camera <camera>`, with the
  `--scene-map` of `pai data readiness <drive-id>` when its map check passed. Then
  `pai launch rollout-judge --source-run alpasim/<run-id>`.
- **PASS:** the simulation has a video and `aggregate/`, and the judge has one line in `outcomes.jsonl` for each
  rollout. For a scene with road users and a map, the plan `pai flywheel mine alpasim/<run-id>` names no `NO_ACTORS`
  and no `NO_MAP`. A source without them leaves these checks "not run".

## 9. One PhysicalAI-AV drive

Only with your own accepted licence. Keep its results and outputs confidential.

- **Plan:** `pai data import physicalai-av --scenes <clip-id>,<clip-id> --cameras all --ncore` with two or three drives
  that are not in the lake. Then phases 6 to 8 on the first one whose map check passed.
- **PASS:** the rules of phases 5 to 8. Write states, counts and run IDs only.

## 10. Records

- **Run:** `pai runs diff <stage>/<earlier-run-id> <stage>/<run-id>` against an earlier run of the same input. Then
  `pai flywheel registry check` and, once after the last run, the plan `pai lineage build`.
- **PASS:** the diff names only the changes that you expect. The registry check exits with 0. The lineage build passes,
  and `pai runs lineage nurec/<run-id>` shows the drive and the simulation of this test.

## 11. A person looks, and the close

- **A person:** opens the runs of the test in `pai ui` and watches the videos of phases 3, 6 and 8. Does each page show
  the newest run? Is the picture right? A run can pass its checks and still show a wrong picture.
- **The agent:** `pai status`. PASS: no instance or job of the test is running.
- **Clean-up:** list what stays and bills (stacks with a standing cost, a stopped desktop), and the drives and runs of
  the test. The owner decides what to delete.
- **Close:** file one issue for each finding with the command and placeholders for the IDs. Tell the others that they
  can merge and deploy.

# A trainer of your own: the policy export and the plugin Policy gate

Read this before you plan a batch with `--keep-steps` for an export, `pai flywheel export policy`,
`pai flywheel candidate create policy`, or the approve of a driver plugin Policy. This is for an owner who trains a
driver model of their own, outside the sample, on the reviewed failures of scenes from their drives
([docs/flywheel-ops.md](../../../../docs/flywheel-ops.md#a-trainer-of-your-own)).

## Export the kept failures

1. The launches keep their steps before the mining: plan `pai launch alpasim-batch <batch.yaml> --keep-steps`
   (`pai-launch`). A launch without it has no steps. A second launch makes other rollouts, whose failures need their
   own mining and review.
2. Mine and review the failures ([mine-review.md](mine-review.md)).
3. Plan `pai flywheel export policy --review flywheel-review/<RUN_ID> --criteria <file> --eval-library <library>`
   (`--name <name>`; no `--since`).
   - It prints the rows by scene, each refused failure with its reason, the sources and the PII classes, never a
     value.
   - It refuses an incomplete review, and a review that a later review of its mine run replaced (name the newest).
     It leaves out a rollout that the review labels `pass`; a row carries the review's label of its rollout.
   - It refuses an NVIDIA scene, data from PhysicalAI-AV, and a scene that the library's split holds out.
   - It refuses steps that the launch's `run.json` does not record, and a rollout whose log holds an egomotion error
     that is not the identity (`egomotion_error_model: true`: its label and its state would be in other frames).
   - A scene of a public dataset that `pai data import` brought in (any source except PhysicalAI-AV) passes. Tell the
     owner that its licence is their check.
   - A version of class `unredacted` (each row of the owner's drive) gives the frames of the owner's drives, which can
     show faces and number plates, to the trainer. The plan prints a `WARNING:` line, and its `start it:` line carries
     `--allow-unredacted`. Tell the owner.
   - Give the operator the `start it:` line: the operator's credentials write the version, and the start prints
     `DATASET_REF=`.
4. The trainer reads the version with `scripts/flywheel/policy_failures.py` (`open_version`, `check_steps`) and the
   operator's credentials, on the desktop or the operator's computer:
   - the state from `ego.jsonl` (estimated);
   - the label from `logged.jsonl` (true);
   - the plan of each step as what the driver did, only for the steps with `warmup: false`, not `true` or
     `null` (`null`: the log does not give the timing).

   The owner sees the version and each rollout's steps and frames in `pai ui`
   ([concepts.md](concepts.md#the-owners-views-in-pai-ui)).

## Gate the trained driver plugin

The trained driver enters the Policy gate as a driver plugin: the Spec's `policy` has `artefact: driver_plugin`
([docs/flywheel-ops.md](../../../../docs/flywheel-ops.md#gate-a-trained-driver-plugin-policy)).

5. After the training, the operator uploads the wheel and the weights, one object each, with their SHA256 checksum
   (the plugin guide). The export holds rollouts, not weights. When the trainer starts from Alpamayo weights, tell the
   owner to keep the licence file and the notices of the base model with the weights (`LICENSE.OpenMDW-1.1` and
   `NOTICE`, as in an AlpaGym `driver/`): the sample does not know the base model of a plugin of their own.
6. Plan `pai flywheel candidate create policy --driver-plugin <s3-uri> --driver-plugin-sha256 <hex> --driver <name>`
   with `--driver-weights <s3-uri> --driver-weights-sha256 <hex> --trained-on <DATASET_REF>`.
   - Add `--driver-data` and its sha256 (`--driver-data-sha256`) when the plugin has data.
   - Add `--driver-plugin-requirements-sha256` when a requirements file is next to the wheel.
   - Add `--types <type>`, repeated, when the plugin needs other GPUs than a plugin's default.
   - It checks each object's S3 checksum against its pin and opens the export. It refuses the export when its
     `COMPLETE` is not older than the wheel and the weights (S3 `LastModified`). It inspects the wheel without
     running it.
   - The operator starts it (`RUN_ID=` of a `flywheel-candidate` run, the record `candidate`).
   - The times show only that the criteria came first. That the trainer read no row before the export is the owner's
     word: say so with the plan.
7. Add the driver entry `{driver: <name>, policy_candidate: <RUN_ID>}` next to the baseline driver in the Policy's
   library, then plan `pai pipeline library <library>`.
   - The batch takes the plugin values and the `--types` from the candidate's `candidate.json`, never from the
     library, and labels the driver `<name>@candidate:<RUN_ID>`.
   - A `driver_plugin` field in a library scenario stays refused.
8. The owner decides on the batch of step 7, with the plan
   `pai flywheel registry approve policy flywheel-candidate/<RUN_ID> --evidence alpasim-batch/<RUN_ID>`.
   - It refuses evidence that did not run every value of the version: the driver and the sha256 of the wheel,
     weights, data and requirements file, in every launch of the candidate's label.
   - The record keeps `graded_by: plugin`. Say so to the owner with the verdict.

# Design: quality gate for generated video

The quality gate in `scripts/quality_gate.py` checks the Stage 5 videos of NVIDIA Cosmos before the upload and is
on by default (`QUALITY_GATE=1`, [operator view](../components.md#stage-5-quality-gate)).

### D1. Checks per stage

Single-view `transfer` gets view integrity, hallucination (NVIDIA Cosmos Evaluator), the attribute and variant
checks. `transfer-mv`, `cosmos3` and `cosmos3-transfer` get view integrity only: `transfer-mv` views can be too short
and have no single-view threshold, `cosmos3` changes the motion on purpose, and the `cosmos3-transfer` runner fetches
no Git LFS file of Cosmos Evaluator. `cosmos3-auto` gets none. Physical plausibility stays off (`ENABLED`) until your
legal team confirms the V-JEPA 2.1 terms for your use ([terms](../../THIRD_PARTY_LICENSES.md)).

### D2. Pinned checkout

The runner installs Cosmos Evaluator at `EVALUATOR_REF` in a hash-locked venv and calls its Python API
in-process. So the same code runs on EC2 and Batch, with no NGC secret or Docker socket.

### D3. Step order

The setup and check steps stop at the latest `UPLOAD_MARGIN` minutes before the billing guard, so the upload has
time. `decide` has no limit, so no timeout stops its move half-way, and it writes each verdict first.

### D4. Normalisation

`score` converts the original and each output to lossless VP9, 720 px high, at the output's frame rate. A threshold
holds only on one pixel scale, so `calibrate` uses no other.

### D5. In-process attribute check

`attributes` runs NVIDIA Cosmos Reason (`nvidia/Cosmos-Reason2-8B`) in-process, offline, with no port, so the
frames never leave it. A verifier with a captioner's `family` warns `same-family-as-captioner`, because it
shares their blind spots.

### D6. Decision rule

The gate uses its own `THRESHOLDS` (all `None`), not the upstream defaults, because a person sets them from labelled
videos (D7). A check with a threshold fails closed: anything but a pass rejects the sample, and so does a `broken`
view. Rejects move to `rejected/<preset>/` on the instance, because the roles have no `s3:DeleteObject`. An enforced
check without a result fails the run, as does a reject with `--ncore-out`. A rejected sample keeps `ok: true`, so
consumers read `verdict`.

### D7. Calibration

`quality_gate.py calibrate` proposes thresholds from at least 10 `accept` and 10 `reject` labelled videos per check.
It has no `pai` command, because its inputs stay on the desktop ([steps](../desktop.md#quality-gate-labels)). Outputs
made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep them in the
artifacts bucket and on the desktop ([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).
Commit thresholds from them only if your legal team agrees.

### D8. No SegFormer check

The gate skips the SegFormer objects check of Cosmos Evaluator. `objects` holds the kept-object check of D14.

### D9. Preset attribute

A `transfer` preset can add an `attribute` and an `odd`. `transfer_spec.py validate` checks them, and `build` keeps
them out of the Cosmos spec, which refuses unknown keys. The attribute check runs only without `PROMPT_TEXT`,
because a free prompt can ask for something else.

### D10. Budget

A single-view billing guard adds `QG_MIN + QG_MIN_PER_VIDEO × samples` minutes, also with `QUALITY_GATE=0`,
because the guard is a cap and billing follows the real run time. Multiview adds none: view integrity takes seconds.

### D11. Pins and token

The runner refuses an `EVALUATOR_REF` that is not a 40-hex commit, unless `ALLOW_UNPINNED=1`, because a tag can move.
Only the Cosmos Reason download gets `HF_TOKEN`, because that repository is gated.

### D12. View integrity

A model-free CPU check marks a view `broken` when it is missing, noise, black, blank or frozen and its input is not.
Its `VI_*` limits are fixed and conservative, so they hold before any calibration.

### D13. Multiview checkpoint

`transfer_spec.py mv-checkpoint` fails the run before the upload when its checkpoint differs from
`pins/pins.toml`, because the views must come from the pinned model.

### D14. Variant checks

`checks.odd` and, with `--keep-classes`, `lost_object` only warn. `pai flywheel cycle close` counts a variant only
when it is not rejected, matches its `odd` and lost no kept object, because only then does it test the driver under
the preset's conditions. The operator names the classes, because the gate reads only the preset.

## Checks after deployment

<!-- Cited by number: do not renumber. -->

Run checks 1 to 7 and 9 on single-view `transfer` runs: 3 and 7 need an `attribute` preset, 9 needs `--keep-classes`
(EC2 only).

1. The evaluator venv installs on the DLAMI and Batch, with the names that `quality_gate.py` calls.
2. Its torch works on g7e, p5 and Batch.
3. Cosmos Reason answers with one option letter. Record the peak GPU memory.
4. The scores' frame count and fps match the output.
5. Inference is not slower than with `QUALITY_GATE=0`. Set `QG_MIN` and `QG_MIN_PER_VIDEO` from it.
6. With plausibility on, compare its scores at native and 10 fps.
7. With every threshold `None` and no `broken` view, nothing is rejected.
8. On `transfer-mv` and `cosmos3`, no sound view is `broken`. On `transfer-mv`, `mv-checkpoint` passes.
9. `checks.odd` maps each answer, and the time fits `QG_MIN_PER_VIDEO`.

## Appendix: sources

- Cosmos Evaluator: https://github.com/NVIDIA/cosmos-evaluator
- V-JEPA 2: https://github.com/facebookresearch/vjepa2

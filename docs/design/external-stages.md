# Design: external stages

This record covers external stages: tools that another repository deploys and owns, such as your own simulator or
trainer, whose runs show next to the built-in runs. For a trainer, see
[flywheel-ops](../flywheel-ops.md#a-trainer-in-another-repository-an-external-training-stage).

## Decisions

### D1. An external stage is a folder family `ext<N>-<name>` in the artifacts bucket

The tool writes its runs to `runs/stage=ext<N>-<name>/dt=<dt>/run_id=<run-id>/`, each with a `run.json` of
`scripts/lineage/run_manifest.py`, and its status records to `catalog/status/stage=ext<N>-<name>/` of the data lake.
`<name>` matches `[a-z][a-z0-9-]{0,26}`.
`python3 -I scripts/run_catalog.py allocate --job ext<N>-<name> --wait-min <minutes> --require-register` gives a run ID
only with its catalogue record (`--help` lists the other required options). The name alone places the stage, so no
list of this repository names the tool.

### D2. The reference stage places the runs in the lineage

`N` (1 to 8) is the reference stage. The lineage gives an external run the stage `N`, so a closed-loop simulator is
`ext8-…` (Validation) and a trainer is `ext7-…` (Training).

### D3. The page shows an external stage as a step of its station

`pai ui` adds each external stage to the first station of its reference stage, as the step `<name> (external)`. If
`runs/` cannot be listed, the page shows only the built-in steps, so that it still answers without credentials.

### D4. `result.json` is the Results section

A run folder can hold `result.json` with `"schema": "physical-ai/result"` and `"version": 1`. Only `status`, `facts`,
`columns`, `items`, `notes`, `blocks`, `files`, `figures` and `warnings` pass, as untrusted text, and `line` sets the
run list's line. A block's `commands` and `place` do not pass, because only this repository builds them from checked
values. An unreadable file, or another schema or version, shows a `?` lamp.

### D5. What the external stack owns

`pai data erase`, the retention report and the Athena status table cover only the built-in stages, because they read
this repository's list of stages. So when you erase a drive, an external tool that read its clips must erase its own
outputs. The external stack's own role writes its runs and records. `pai runs cancel` can stop an external run and
write its `cancelled` status.

### D6. The other repository launches its runs

`pai launch` and the page start no first run of an external stage, because the other repository owns the tool. The
next round of an external trainer goes through the Flywheel (D7).

### D7. The Flywheel takes an external Training stage as a Policy component

A Spec component with `artefact: external_run` and `stage: ext7-<name>` is a Policy. `pai flywheel continue` runs its
next round with the `continue:` command and `options:` words of the owner's Spec, never from S3. On NVIDIA
PhysicalAI-AV data, `pai flywheel compare` prints only the lamp words. Each approval of a run needs
`--override <reason>`, because `result.json` is the tool's output, not a verdict of this repository.

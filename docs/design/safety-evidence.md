# Design: safety evidence

This record covers how `pai launch alpasim-batch` turns NVIDIA AlpaSim results into evidence
([batch runs](../nurec-alpasim-extras.md#4-batch-runs-pai-launch-alpasim-batch)).

### D1. Scenario libraries

A batch file with a `library:` block is a versioned scenario library. A `split:` CSV seals each drive in `train`,
`validation` or `gold`, and the batch refuses a scenario of another set, because a gated scenario must not be one that
the driver trained on.

### D2. Regression gates are limits per driver and metric on per-rollout values

A `gates:` list sets the author's `max` or `min` per metric and driver. Missing evidence fails closed, as `ERROR` or
`DROPPED`, never `PASS`. `upper95` counts a scenario as one trial, because the rollouts of one scene are not
independent.

### D3. Log-to-sim consistency: the driver on the logged path, NVIDIA Omniverse NuRec frames against real frames

The driver follows the logged path on NVIDIA Omniverse NuRec frames and on real frames, so only the pixels differ. The
gap is reported, never gated, because the reconstruction trained on these frames: it is an in-sample measure.

### D4. Real frames through force-GT

Real frames replace the NuRec frames in AlpaSim's force-GT frame cache, at the runtime's own trigger times, and the
recorded pass renders none. So the runtime, driver and evaluation stay AlpaSim's own on both sides.

### D5. The batch record

The batch writes its own `run.json` under `runs/stage=alpasim-batch/`. No role of a launch writes there, so a launch
cannot change the verdicts. Each library launch gets `eval.parse_unstructured_debug_info=false` after the scenario's
overrides, so the metrics process reads no driver debug data.

### D6. Requirement traceability: IDs only, linked in the graph

Runs and scenarios carry requirement IDs only, and the text stays in your requirements tool. The IDs reach UserData,
`run.json` and the lineage graph, so use IDs that are not confidential. A requirement's evidence, in Neptune:
`MATCH (q:Requirement)<-[:VERIFIES]-(s:Scenario)<-[:OF]-(r:Result) WHERE id(q) = 'req:REQ-x' RETURN s, r.uri`.

### D7. Relative gates: a gate_policy against a baseline batch

A `gate_policy` pairs each rollout with the same rollout of a baseline batch (`--baseline`), because an absolute limit
says nothing about a change. The batch refuses a baseline of another library file, split seal or metric contract, or
one that shares a launch. Fewer than 10 pairs give `INSUFFICIENT_EVIDENCE`.

## Launch causes

`launch_cause()` in `scripts/alpasim_batch.py` gives each failed launch one `cause` in `runs.json`. Check its
`LOG_CAUSES` and `RETRIED` against AlpaSim's log texts before `ALPASIM_REF` moves.

## Limits

- Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep them
  in the artifacts bucket and on the desktop
  ([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).
- `pai flywheel generate` assumes one clock for the NVIDIA scene `clipgt-<uuid>` and the NVIDIA NCore clip `<uuid>`.

## Standards

Nothing here is assessed or certified against ISO 26262, ISO 21448, ISO/PAS 8800, UL 4600, ISO 34502 or
ISO 34503. The safety case is your team's
([organisation rollout](../organisation-rollout.md#licences-and-legal)).

# Design: continue after a Spot interruption

This record covers how a stage on Spot continues after an interruption. For the operator view, see
[orchestration.md](../orchestration.md#spot-resume).

## Decisions

### D1. Inventory and class per stage

The unit of work of a stage sets its class:

1. **Training** resumes from a checkpoint: autolabel-train, nurec, alpagym (`RESUME_CKPT=1`), the NVIDIA Alpamayo SFT
   benches (`SAVE_STEPS`).
2. **Many items** skips the items with complete outputs: caption, `transfer`, `transfer-mv`.
3. **Restart** runs again under the same run ID: every other stage.

### D2. One run ID across attempts, and the direct-path relaunch

Every relaunch or retry keeps `RUN_ID`, so the next attempt finds the resume state in its run folder. One rule,
`stages.relaunch_status`, decides the relaunch for the runner Lambda and `bin/run-gpu.sh`, which relaunches only while
it follows the run.

### D3. Resume state under the run prefix

The helper writes the data under `resume/` first and the pointer `resume/state.json` last, so a pointer never names a
half-written set. Runtime roles cannot delete, so the helper empties the sets that the pointer does not name, and only
a success empties `resume/`. Emptied data bills as noncurrent versions until
`[storage.lifecycle] artifacts_noncurrent_days`, and unfinished multipart uploads until `abort_multipart_days`.
Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep them in
the artifacts bucket and on the desktop ([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

### D4. Identity gate

An attempt continues only when its identity (request, inputs, images, config, models, code) is complete and equal to
the saved one, because an unresolved part, such as a model at `refs/main`, can change. Else it starts fresh, and an
incomplete identity saves nothing. Unreadable resume state stops the run, because a fresh start would overwrite it.

### D5. Training stages (class 1)

A checkpoint counts only after 60 s without a change, so a save never takes a file that the trainer still writes. A
run that may mix a partial load with fresh training never reports success. The Alpamayo SFT benches save only with
`SAVE_STEPS`, on `/scratch` (NVMe), because a save adds to the step time that they measure.

### D6. Many-item stages (class 2)

An item is done when its outputs are complete and its checks passed. A `transfer` sample is judged on the guardrail
log of its own attempt. Caption needs no markers, because its stored captions are the markers. NVIDIA Cosmos 3 stays
class 3, because one process holds the guardrail evidence of all samples, so a done rule could keep a sample whose face
blur did not finish.

### D7. Short runs (class 3)

A relaunch or retry restarts the run. A partial output never succeeds, because the stage writes its final record
last, or `CheckOutputs` needs each declared output from this attempt. search-embed writes its vectors in groups, so the
next run embeds only the rest.

### D10. The Spot interruption notice

A watcher polls IMDSv2 and, on a notice, saves the newest complete checkpoint at once, because EC2 sends the notice
only about two minutes before a reclaim, on a best-effort basis.

### D11. Continuing a reclaimed run (`RESUME_FROM`)

`RESUME_FROM=<run-id>` (`--resume-from`) continues a run whose attempts are used up, in another run of the same stage.
The launch checks the saved state before a GPU starts, and a mismatched identity stops the run, so an explicit request
never trains fresh without a record in `run.json`. The Alpamayo benches never relaunch, so an SFT bench continues only
this way.

### D12. Aux reuse across runs (NVIDIA Omniverse NuRec)

NuRec reuses the aux phase of an earlier run with the same aux identity, which holds only the parts that decide the
aux output ([extras §11](../nurec-alpasim-extras.md#11-aux-reuse-across-runs)).

## Checks after deployment

The check bills. Before you turn on `RESUME_CKPT=1`, and after each pin update, run the resume check of
[orchestration.md](../orchestration.md#checks-after-deployment).

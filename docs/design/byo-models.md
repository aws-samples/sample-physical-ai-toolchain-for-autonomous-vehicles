# Design: bring your own driver model and vehicle

This record gives the decisions behind three seams on NVIDIA AlpaSim at `ALPASIM_REF`: the export and Policy gate,
the environment API and the render service. For the steps, see
[Flywheel Ops](../flywheel-ops.md#gate-a-trained-driver-plugin-policy) and the
[extras](../nurec-alpasim-extras.md#20-the-environment-api-for-your-own-trainer-pai-launch-alpasim-env).

## Decisions

### D1. Operator data only

Each seam sends frames to a client that can run outside the account, so it refuses NVIDIA scenes and scenes derived
from NVIDIA PhysicalAI-AV. The check does not read a dataset's licence, so check it before a scene of an imported
dataset goes to an outside trainer ([datasets](../datasets.md)).

### D2. The steps of a rollout come from AlpaSim's own log

`--keep-steps` extracts the driver's inputs and plans from `rollout.asl`, so the frames are the driver's own and no
second GPU run is needed. The run keeps the steps, not `rollout.asl`, which can be gigabytes. A rollout that breaks a
limit is refused, never the run.

### D3. The failure set is a dataset version of kind `policy-failures`, schema 1

`pai flywheel export policy` writes the kept failures of a complete review as rows that point at run files, and copies
no frame. `--review` must be the newest review of its mine run, and complete, because a later review can drop a scene. A
change of a field that `scripts/flywheel/policy_failures.py` reads raises the schema.

### D4. What an export may hold

Only training scenes of operator data, from rollouts with steps and without an egomotion error model, because their
steps do not link the state to the label (`null` passes). A row of your drive needs `--allow-unredacted`, because the
frames leave the account. `pai data erase` of a drive deletes each version with a row of the drive, other drives'
rows included, and lists the candidates trained on them as manual steps.

### D5. Criteria sealed before training

The export seals the criteria and the held-out library in `criteria.json`. `candidate create` refuses an export that
is not older than the wheel and the weights. You confirm that the trainer read no rows before the export.

### D6. A trained plugin is a Policy candidate, artefact `driver_plugin`

`pai flywheel candidate create policy` checks each full-object checksum and inspects the wheel without running it. The
version key covers the driver name and the bytes, not `--types`, because the same bytes on another GPU are the same
version. The weights and the data must each be one object, because a prefix has no sha256.

### D7. A plugin Policy passes the gate of an NVIDIA AlpaGym run

1. No verdict on the training scenes: the improve loop does not run on a plugin.
2. A held-out batch: `pai pipeline library` with a `policy_candidate` entry. Remove it to stop a rejected version.
3. `pai flywheel bench compare`.
4. `pai flywheel registry approve policy` binds the evidence to the version.

The binding shows only that the evidence ran the version's bytes.

### D8. Measures in a sandbox

Every plugin run reads AlpaSim's metrics in a sandbox container of the plugin image, because plugin containers can
write the host's AlpaSim checkout. Without a measure, the gates count the launch as not checked.

### D9. The evidence of a plugin Policy is plugin-graded

A plugin can reach its metric files, so its runs, gates and registry decisions record `graded_by: plugin`. The label
changes no gate state.

### D10. The environment API is an external AlpaSim driver

`pai launch alpasim-env` starts AlpaSim with `driver_source=external_dynamic`, as AlpaGym does. A reset starts one
rollout and ends the running one, so one episode runs at a time. Only the scenes of the launch can be reset.

### D11. Loopback and SSM

The API listens on `127.0.0.1`, and the instance has no public IP and no ingress
([ADR-001](../adr/ADR-001-no-public-ip-desktop.md)). The trainer reaches it with your IAM credentials, through the
SSM port forward of `pai runs forward alpasim-env/<run-id>`.

### D12. Episodes and reward

The reward reads only AlpaSim's metrics, which hold no recorded path, so the launch refuses a `distance_to_gt` term.
The instance bills until it stops: after `--idle-minutes` (default 30) with no request, after `--max-episodes`, or
20 minutes before its billing guard.

### D14. The vehicle hook

The render service is the vehicle hook. Your vehicle model, controller and loop stay outside, and none of your code
runs on the GPU instance.

### D15. The render service is AlpaSim's sensor simulation service, on loopback only

`pai launch nurec-serve` runs only AlpaSim's renderer, unchanged, and publishes its port on `127.0.0.1` only, behind
`pai runs forward nurec-serve/<run-id>`. It keeps no render. It bills until `--idle-minutes` (default 30) with no open
connection, `--hours` after the renderer is ready, or its guard. Check the terms of the NVIDIA Omniverse NuRec image's
third-party parts before an outside client renders ([licences](../../THIRD_PARTY_LICENSES.md)).

## Checks after deployment

1. `--keep-steps` writes the steps.
2. The reader reads an export back.
3. `registry approve` shows `graded_by: plugin`.
4. `nurec-serve` renders and stops when idle.
5. `alpasim-env` steps to the end of an episode.
6. `alpagym` refuses this pipeline's NuRec scenes.

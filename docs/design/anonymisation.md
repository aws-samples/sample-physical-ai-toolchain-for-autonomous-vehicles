# Design: face and licence-plate anonymisation

This record covers the Stage 2 step that blurs faces and licence plates in camera video before split
([setup](../components.md#face-and-licence-plate-anonymisation),
[decisions](../organisation-rollout.md#data-handling-with-anonymise-or-recordings)). `[stages.anonymise] enabled` turns
it on (off by default).

Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep them in
the account's private buckets and on the desktop
([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

## Design

- With the step on, `SplitJobRole` cannot read the restricted bucket, so split reads only blurred video.
- The job writes the blurred mp4 to `anonymised/`, then the `.anon.json` that starts split, so a failed job makes no
  clips.

### Originals

- `DenyPayloadReads` lets only the ingest roles and `[storage] raw_readers` read the originals.
- `[storage.lifecycle] raw_retention_days = <N>` has no default. If set, an original stays N plus
  `restricted_noncurrent_days` (default 30) days. A blurred copy in `anonymised/` never expires, unless a
  `private_places` source keeps it `unredacted`: then `raw_retention_days` expires it.

### Regional context (EU GDPR, Japan APPI, not legal advice)

Treat `anonymised/` and `clips/` as personal data ([data handling](../organisation-rollout.md#data-handling)). The
step detects faces but never recognises them.

### Cost and the setting

- Each camera file is one L4 GPU job, with no standing cost. Detection takes roughly 0.6 to 6 GPU-hours per 30 fps
  camera-hour, so a one-hour file can reach the 6-hour timeout of each attempt ([limits.md](../limits.md#stages-14)).
  Each job pulls several GB through the NAT gateway, billed per GB.
- While the step is deployed, a `pai infra deploy` that updates `PhysicalAiAutoIngest` or `PhysicalAiAutoDataLake`
  stops if `pai.toml` does not set `[stages.anonymise] enabled`. `enabled = false`, or a `cdk deploy` without the
  setting, turns the step off: later uploads reach `clips/` unblurred
  ([deploy settings](../deployment-options.md#change-a-deployment)).

### Licences

Each deployment accepts the EgoBlur Model License Agreement before it downloads the weights
([setup](../components.md#set-up-the-models), [THIRD_PARTY_LICENSES.md](../../THIRD_PARTY_LICENSES.md)).

## Interfaces and contracts

To run the step again for one file, start a billed GPU job with operator credentials:

```bash
aws stepfunctions start-execution --region <data-lake-region> \
  --state-machine-arn "$(aws ssm get-parameter --region <data-lake-region> --name /pai-auto/ingest/anonymise-state-machine-arn --query Parameter.Value --output text)" \
  --input '{"key": "validated/source=<source>/drive_id=<drive-id>/<camera>.mp4.qc.json", "time": "<UTC time, ISO 8601>", "id": "<a new id>"}'
```

On a local CUDA GPU, with the models and self-test images in `<dir>`:

```bash
pip install -r pins/pip/anon/requirements.txt
pip install --no-deps -r pins/pip/anon-nodeps/requirements.txt
python3 containers/anonymisation/anonymise.py --local-file in.mp4 --out out.mp4 --models <dir>
```

## Checks after deployment

<!-- Cited by number: do not renumber. -->

1. Count the misses on your own labelled frames, then set the `anonymise.py` thresholds.
2. Set the file length and `ANONYMISE_TIMEOUT` (`stacks/ingest_stack.py`) from `detect_s` and `elapsed_s`.
3. The g6 types exist in your region, and the self-test passes.
4. Split makes the same clip count as with the step off.
5. An operator principal outside `raw_readers` gets `AccessDenied` on restricted `raw/`.
6. A failed job makes no clips and fires the Ops alert.
7. `pai infra diff` shows no change to `OnValidated` or `SplitJobRole`.
8. Look for burned-in overlays, reflections, interior cameras and plates readable in lidar intensity. Decide on a
   fixed overlay mask per camera.
9. Clips split with the step off stay unblurred
   ([steps](../organisation-rollout.md#data-handling-with-anonymise-or-recordings)).

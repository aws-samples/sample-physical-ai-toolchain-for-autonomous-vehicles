# SimulationStack CloudFormation Snapshot

`idp-alpasim.template.json` is the canonicalized (sort_keys=True, indent=2)
CFN template synthesized from `SimulationStack` with the test fixture context
(see `_make_template` in `tests/test_simulation_stack.py`):

- `allowed_ip=203.0.113.42/32`
- `key_pair=test-key-pair`
- `account=123456789012`, `region=us-west-2`

## Regeneration

Run from `modules/alpasim/cdk/`:

```sh
UPDATE_SNAPSHOTS=1 python -m pytest tests/test_snapshot.py
```

This rewrites the snapshot and clears any stale `*.actual.json`.

## When to refresh

The snapshot **intentionally** includes CDK-generated metadata
(`CDKMetadata` resource, asset S3 keys/hashes). Refresh it when:

- CDK library version bumps change synth output.
- Files under `modules/alpasim/cdk/assets/` change (asset hash shifts).
- Intentional stack changes alter resources/properties.

After refreshing, also update `EXPECTED_RESOURCE_COUNT` in
`tests/test_snapshot.py` if the resource count changed, and review the diff
carefully before committing.

## Diffing on failure

On mismatch the test writes `idp-alpasim.template.actual.json` next to the
snapshot. Inspect with:

```sh
diff -u tests/snapshots/idp-alpasim.template.json \
        tests/snapshots/idp-alpasim.template.actual.json
```

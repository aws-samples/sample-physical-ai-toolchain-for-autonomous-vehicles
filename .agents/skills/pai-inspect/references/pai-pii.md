# The data classification (`pai-pii`)

Read this when a read of a clip or its sidecar is `AccessDenied`, or when you check which class an object has.

## The classes

- Each object under `PII_PREFIXES` has the tag `pai-pii`: `unredacted`, `redacted` or `none` (`stacks/layout.py`
  `PII_CLASSES`). A missing tag counts as `unredacted` under `[storage] pii_strict_reads = true`;
  `pai data pii-report` lists it as `untagged`.

## What sets the class

- Split gives a clip and its `<camera>.json` the class of its manifest: `unredacted` for a QC manifest, the class in
  the anonymise job's `.anon.json`.
- A `<camera>.captions.json` takes its clip's class. If the caption job cannot read a clip's tag, it gives
  `unredacted` and logs `its pai-pii tag is not readable`.
- A run folder gets `pii_out` of the run's register record.
- `clips.json`, `done/` and `*.tags.json` are `none`.

## Who reads what

The condition is on the compute roles' reads of the data lake's `clips/` (`stacks/buckets.py` `lake_read_condition`):

- By default there is no condition.
- `[stages.anonymise] enabled = true` refuses only the tag `unredacted`, so an untagged object stays readable.
- `[storage] pii_strict_reads = true` allows only `redacted` and `none`.

Under those gates, an `AccessDenied` on a clip or its sidecar is usually its class, not a missing grant.

## Check it

Use reads, not raw tag calls:

- `pai config show`: which gate is on.
- `pai data pii-report`: untagged, invalid or mismatched objects. `--json` lists each run's `pii_out` under `runs`.
- `pai runs show <dir>/<run-id>`: `tagged: false` means that the end of the run did not tag. The plan
  `pai runs repair <dir>/<run-id>` (`pai-ops`) tags it.
- `pai runs logs caption/<run-id>`: grep it for `not readable`.

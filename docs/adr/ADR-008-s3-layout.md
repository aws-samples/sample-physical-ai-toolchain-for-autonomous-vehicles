# ADR-008: Three KMS-encrypted buckets, `name=value` keys, ULID run IDs and one catalogue

**Status:** Accepted

## Context

Raw recordings hold personal data until anonymisation, and the GPU stages run third-party code. A GPU runtime must not
change the code of later runs, delete data or read raw recordings. S3 controls select objects by a leading prefix or
by tags. An erasure must find every object of one drive.

## Decision

- **Three buckets, each with its own customer-managed KMS key.** The restricted bucket holds everything before
  anonymisation, the data lake the clips and the catalogue, and the artifacts bucket of each GPU region the run
  outputs. A key for each bucket keeps the trust levels apart, and CloudTrail records each use.
- **An allowlist deny on the restricted bucket.** It denies every read of a file that `stacks/layout.py` does not
  name, except by the job roles that need it. CDK puts no policy on a bucket that `pai.toml` brings.
- **No delete for the workload roles, and IAM scoped to prefixes.** A GPU runtime writes the `runs/` folders and status
  records of its stages, and the shared cache when it is writable. Only CDK writes `code/`.
- **Tier-first `name=value` keys.** The first folder is the tier, and each variable segment is `name=value`, so each
  control needs one prefix.
- **ULID run IDs.** One ID serves every attempt of a run. It sorts by time, so "the latest good run" needs no pointer
  file.
- **One catalogue, in the data lake.** `catalog/` holds the run register, status records, drive records and erasure
  tombstones. A bucket policy keeps the register write-once.
- **PII classes.** Every data object carries the tag `pai-pii`, and replication copies only `redacted` and `none`.
- **Explicit bucket names**, so the synth is deterministic. Scripts find the buckets through the SSM contract
  ([ADR-005](ADR-005-ssm-contract.md)).

For the details, see the [S3 layout design](../design/s3-layout.md).

## Consequences

- Each KMS key has a monthly fee and must outlive the data of its bucket.
- The operator's credentials cannot read the restricted payloads. A job role reads them, or a role in
  `[storage] raw_readers`.
- Runners in other GPU regions write the home catalogue, so they need a grant on the data lake key.

## Alternatives considered

- **S3-managed encryption.** It gives no second permission boundary.
- **Instance IDs or UUIDv4 as run IDs.** An instance ID changes with a Spot relaunch, and neither sorts by time.

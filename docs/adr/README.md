# Architecture decision records

An architecture decision record (ADR) records one decision and why. It has the sections Status, Context, Decision,
Consequences and Alternatives considered.

To add one, create `ADR-NNN-<slug>.md` with the number after the highest ADR. A number is never reused. To change a
decision, write an ADR that supersedes the old one, and set the old status to "Superseded by ADR-NNN". Docs link
only to accepted ADRs.

| ADR | Decision |
|---|---|
| [ADR-001](ADR-001-no-public-ip-desktop.md) | No host has a public IP. DCV goes through an SSM port forward |
| [ADR-003](ADR-003-single-cdk-app-with-context-gates.md) | One CDK app, with each standing-cost stack behind a setting (amended by ADR-009) |
| [ADR-004](ADR-004-gpu-execution-backends.md) | GPU stages run behind Step Functions, on the backend that each run picks |
| [ADR-005](ADR-005-ssm-contract.md) | Code finds resources through SSM parameters |
| [ADR-006](ADR-006-one-source-for-pins.md) | Every pinned version lives once, in `pins/` |
| [ADR-007](ADR-007-cli-plans-by-default.md) | A run command prints its plan, and only `--yes` starts it |
| [ADR-008](ADR-008-s3-layout.md) | Three KMS-encrypted buckets, `name=value` keys, ULID run IDs, one catalogue |
| [ADR-009](ADR-009-settings-in-pai-toml.md) | The settings of a deployment live in the git-ignored `pai.toml` |
| [ADR-010](ADR-010-search-on-s3-vectors.md) | Stage 4 searches Amazon S3 Vectors with weighted hybrid scoring |
| [ADR-011](ADR-011-flywheel-registry.md) | The Flywheel registry keeps the state of each version in S3 records |

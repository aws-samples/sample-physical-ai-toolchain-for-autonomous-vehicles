# ADR-011: The Flywheel registry keeps state in S3 records beside the pins

**Status:** Accepted

## Context

`pins/` fixes every version that a deployment runs ([ADR-006](ADR-006-one-source-for-pins.md)), but not which
component version is approved or rejected, on what evidence. A gate needs the approved version as its baseline.

## Decision

- The Spec (`[tools.flywheel] spec`) names the components and the library that gates each one. A component version is
  the SHA-256 of its resolved values.
- The registry is one JSON record for each component version, in the artifacts bucket of the first of
  `[global] gpu_regions`. A record holds the state (`candidate`, `approved`, `rejected`, `retired`, `confounded`) and
  its events with the evidence run IDs, but no pin or metric value.
- One registry serves every GPU region. Only `pai flywheel` run commands, with the operator's credentials, write it.
  Approve and reject are a person's decision.

## Consequences

- `pai flywheel registry check` reports a live version that skipped the gate or has no record.
- `pai launch alpasim-batch <library.yaml> --baseline approved` compares with a passing batch of the approved version.
- Another try of a rejected version needs `--retry` with a reason.
- One operator gates and approves ([organisation rollout](../organisation-rollout.md#cost-and-operations)).
- A runner-script change is deployed before its gate, and its reject means a rollback. Compare it with
  `--baseline <run-id>` of the last approved batch.

## Alternatives considered

- **State fields in `pins/`.** Each state change would be a commit.
- **A model registry (MLflow, SageMaker).** It holds models, not the pins of a component.
- **DynamoDB.** It adds a table for a few records.

For the steps, see [flywheel-ops.md](../flywheel-ops.md). For the record format, see the
[S3 layout design](../design/s3-layout.md#flywheel-registry).

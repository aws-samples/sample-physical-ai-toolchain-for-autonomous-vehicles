# ADR-004: GPU stages behind Step Functions, with the backend chosen for each run

**Status:** Accepted

## Context

A GPU stage can run on EC2, AWS Batch or SageMaker HyperPod. The best backend depends on the start latency, the
capacity and the cost, which differ between accounts and regions.

## Decision

- Step Functions runs each GPU stage of `stacks/sfn_runner/stages.py`, with one state machine for each stage. Each
  execution picks a backend that the stage lists (`pai launch <stage> --backend ec2|batch|hyperpod`). `--orch ec2`
  runs on EC2 without Step Functions.
- The default, `ec2`, runs every stage with no idle cost, and one launch tries every instance type, zone and market.
- AWS Batch runs `nurec`, `alpasim` (VaVAM) and `transfer` on shared hosts. HyperPod runs `alpagym`, and its cluster
  bills while it exists.
- Every backend uses the same run contract: the runner script, `RUN_ID` and `run.json` in the run folder.

## Consequences

- A stage moves between its backends with `--backend`, with no change to the runners or the lineage.
- Three code paths must keep working. Tests check that the stage table and `bin/run-gpu.sh` agree.

## Alternatives considered

- **Step Functions with Batch only.** The multi-GPU stages would stay outside Step Functions.

For the state machines, see [orchestration.md](../orchestration.md).

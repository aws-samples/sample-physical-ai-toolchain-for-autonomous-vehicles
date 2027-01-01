# ADR-006: Every pinned version lives once, in `pins/`

**Status:** Accepted

## Context

An install without a pin changes without notice, and a version that many files repeat gets out of step.

## Decision

- Every image digest, version, commit, model revision and checksum of the pipeline lives once, in `pins/`. Dependabot
  reads the formats that it supports, and `pai pins outdated` checks the others.
- The repository's Python dependencies stay in `requirements.txt`, `requirements-dev.txt` and `pyproject.toml`.
- The stacks render `pins.env` from `pins/` and deploy it. A runner sets its billing guard before it
  loads `pins.env`.
- Without `--allow-stale-scripts`, a direct launch stops when the deployed GPU copy of `pins.env` differs from the
  checkout in a pin that the copy's readers use. A search launch, `pai launch caption` and `pai search embed` make
  the same check, with no override. `pai pins deployed` shows the copies.
- `pai pins check` and the tests fail on a pinned value outside `pins/`.

## Consequences

- An upgrade is one change in `pins/`, a test run and a deploy of the stacks that hold the pin. `pins/ci.toml` needs
  no deploy.
- A run through PhysicalAiAutoOrchestration uses the deployed pins, and its plan only warns when they differ. Deploy
  first.

## Alternatives considered

- **Versions next to each install command.** Copies get out of step.
- **Lock files for each runner.** Images, model revisions and tool downloads have no common lock format.

For the steps, see [pinned-dependencies.md](../pinned-dependencies.md).

# ADR-003: One CDK app, with optional stacks behind context gates

**Status:** Accepted. [ADR-009](ADR-009-settings-in-pai-toml.md) amends it: a deployment sets the gates in `pai.toml`.

## Context

The default stacks have a small idle cost, mostly the NAT gateway and the KMS keys. `PhysicalAiAutoLineage`,
`PhysicalAiAutoHyperPod`, `PhysicalAiAutoTracking` and the scheduled Outer loop bill more
([cost-model.md](../cost-model.md)). Separate CDK apps would need a fixed deploy order.

## Decision

- One `app.py` defines every stack, and CDK computes the deploy order.
- A stack with a standing cost, and the scheduled Outer loop, exist only when their setting is on. `pai infra deploy`
  makes them only with `--allow-standing-cost`.
- Other optional features are off by default, except a few with a near-zero idle cost
  ([defaults](../pai-toml-settings-reference.md)). `pai.example.toml` turns more of them on.
- A stack takes no construct reference to another when a name, an SSM parameter or a SEARCH expression is enough.
- Stack names and `Project` tags never change, because a rename replaces the resources.

## Consequences

- A setting set to `false` leaves a deployed stack out of the deploy but does not remove it. It bills until you
  destroy it ([teardown.md](../teardown.md)).
- CDK synthesizes no optional stack without its setting, which goes into `bin/lib/stacks.sh` and `bin/teardown.sh`.
- The storage stacks export nothing, so `pai infra teardown --keep-data` can keep them.

## Alternatives considered

- **A separate app for each module.** The operator deploys the dependencies first, for no gain.
- **Settings on by default in `cdk.json`.** The standing-cost stacks would be the silent default.

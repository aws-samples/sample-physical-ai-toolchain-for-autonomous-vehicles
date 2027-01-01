# ADR-007: The operator CLI shows a plan by default and starts work only with `--yes`

**Status:** Accepted

## Context

Many `pai` commands bill, deploy, destroy, upload or write. The operator must see each one first, and an agent must
not start billed work alone.

## Decision

- Each command has one kind: `read`, `run`, `secret` or `offline`.
- A `run` command without `--yes` runs its checks and the launcher's dry run, prints the command to start, and
  stops. `--yes` has no environment variable, short form or default.
- By default, the [agent guard](../../AGENTS.md#agent-guard-claude-code) denies `--yes` and the secret commands to an
  agent.

## Consequences

- By default, an agent runs the plans and gives the `--yes` line to the operator.
- Each added command needs its kind, its guard row and a test.

## Alternatives considered

- **Make targets with `CONFIRM=1`.** An exported variable starts work with no visible choice.
- **A prompt.** A script can answer it.

For the CLI design, see [pai-cli.md](../design/pai-cli.md).

# ADR-009: The settings of a deployment live in `pai.toml`, and the gates stay CDK context

**Status:** Accepted. It amends [ADR-003](ADR-003-single-cdk-app-with-context-gates.md).

## Context

In the tracked `cdk.json`, a commit can carry one deployment's settings and account ID, and a reader cannot see
which settings exist.

## Decision

- `stacks/config.py` is the one schema: each setting's TOML key, context key, type, default and effect. A key
  without a context key is a runtime setting for the runners.
- The git-ignored `pai.toml` holds one deployment's settings. It is a copy of the tracked `pai.example.toml`
  (`pai config init --yes` writes the same file), and `pai config show` prints each value and its source.
- `app.py` checks `pai.toml` against the schema and passes it to CDK as context defaults. An unknown key or a wrong
  type stops the synth. `PAI_CONFIG` points to another file.
- A later source wins: the defaults, `pai.toml`, `cdk.json`, then `-c` on one `cdk` command.
- The CLI passes the settings to each process that it starts, so no bash script parses TOML.

## Consequences

- A test fails when the schema misses a context key.
- A deployment key in `cdk.json` wins over `pai.toml`, and `pai preflight` and `pai config show` warn about it.

## Alternatives considered

- **`pyproject.toml`.** Every deployment shares it.
- **Context keys renamed to the TOML keys.** The stack code and the tests name the context keys.

For the settings, see [naming-conventions.md](../naming-conventions.md#deployment-settings).

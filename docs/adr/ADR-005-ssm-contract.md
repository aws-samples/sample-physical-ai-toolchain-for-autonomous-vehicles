# ADR-005: Scripts and the CLI find resources through an SSM contract

**Status:** Accepted

## Context

Code outside CDK needs the names and IDs of the deployed resources. CloudFormation outputs change with the stack,
and code outside CloudFormation cannot import an export.

## Decision

- Each stack publishes the values that code outside CDK needs as SSM String parameters under
  `/pai-auto/<component>/<key>`. They hold no secrets.
- `CONTRACT` in `stacks/ssm_contract.py` lists the keys. `publish()` refuses another key, and a test compares the
  list with the templates.
- The launchers, the runners and the CLI read only the contract. The checks, deploy and teardown also read the
  stacks that they check or change.
- A stack that reads another stack's value at deploy time (`ssm_contract.read()`) needs `add_dependency`. The value
  resolves at deploy time, so deploy the reading stack again when the value changes.

## Consequences

- An added value is one line in `CONTRACT` and one `publish()` call.
- A value exists only after its stack deploys. Until then, a launcher stops and names the missing parameter.

## Alternatives considered

- **CloudFormation outputs.** Each reader needs a stack name, an output name and CloudFormation permissions.
- **Fixed resource names.** A deployment can bring its own bucket, and CloudFormation generates most IDs.

For the parameter names, see [naming-conventions.md](../naming-conventions.md).

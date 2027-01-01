# Deploy plans: refusals, the search runtime and the register probe

Read this when a deploy plan refuses, when its `note:` line names the search runtime, or when a deploy ends on the
register probe. [deploy-and-run.md "pai infra deploy"](../../../../docs/deploy-and-run.md#3-deploy) has the
full behaviour.

## The plan and its refusals

`pai infra deploy [STACK]... [--deps] [--allow-standing-cost]` prints the checks of `bin/deploy.sh` and the exact
`cdk deploy` line, and deploys nothing. A standing cost is a `WARNING:` line. Exit 1 is a refusal, with its reason:

- a gate missing from `pai.toml`;
- a wrong `pai.toml`;
- attach keys that differ from the deployed stacks;
- a named or deployed search runtime without its model or without an arm64 Docker.

Give the operator the plan's `start it:` line, and wait. Then run `pai smoke`.

## The first deploy with the search runtime on

The full deploy leaves `PhysicalAiAutoSearchRuntime` out, and its `note:` line gives the order:

1. `pai secrets set all`
2. `pai cache fill --models cosmos_embed1_448p`
3. `pai infra deploy PhysicalAiAutoSearchRuntime`

Run each as a plan and hand over its `start it:` line. The runtime builds an arm64 image: Docker with buildx and
`linux/arm64`.

## The register probe

A deploy with `PhysicalAiAutoDataLake` in it (all stacks, or named) ends with the write-once probe of the run
register.

- `register probe: … refused (AccessDenied)` means that it passed.
- An accepted put fails the deploy (exit 1, with the stacks deployed), and the deployment is not accepted. A data
  lake that `pai.toml` brings needs `DenyRegisterOverwrite` from its owner (a deny of `PutObject` on
  `catalog/runs/*` without `If-None-Match`: [run register](../../../../docs/design/s3-layout.md#run-register)), then
  the data lake deploy again ([`pai infra deploy`](../../../../docs/deploy-and-run.md#3-deploy)).
- Every start needs that register.

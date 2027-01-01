# Naming conventions

The names of the stacks, parameters, buckets, tags and settings of a deployment, and the rules for an added one.

> **Data loss:** keep each name from the first deploy to the teardown. A rename of a logical ID or a physical name
> replaces the resource. A stateful resource comes back empty, and a retained one stays behind.

## Stacks

- The stack ID and the stack name are `PhysicalAiAuto<Name>`. In a second GPU region, the CDK stack ID adds
  `-<region>`, and the stack name stays the same ([multi-region.md](multi-region.md)). Outside the data-lake region,
  the network stack ID is `PhysicalAiAutoNetwork-<region>`.
- The stacks find the network and the buckets through SSM parameters, not CloudFormation exports. So
  `pai infra teardown --keep-data` can keep the storage stacks.

## SSM parameters

`stacks/ssm_contract.py` defines every name. A stack publishes `/pai-auto/<component>/<key>`, where `<component>` is
its `Component` tag and `<key>` a noun in kebab case. Each value is a String with no secret. A stack also makes the
marker `/pai-auto/desktop-trigger`. Scripts write the other `/pai-auto/` parameters
([infra-ownership.md](infra-ownership.md#allowlisted-cli-and-sdk-writes)).

## Physical resource names

| Resource | Name |
|---|---|
| A resource that needs a name | `pai-auto-<component>[-<purpose>]`. The AgentCore runtime is `pai_auto_clip_search` (no hyphens) |
| An IAM role that a bucket policy names | `pai-auto-<component>-<purpose>-<region>`, 64 characters at most |
| An ECR image cache | `pai-auto/cache/<image>` |
| A log group | `/pai-auto/<purpose>`, or `/aws/events/pai-auto/<purpose>` for EventBridge |

An ECR repository and the S3 Vectors bucket keep their first encryption, so a change of encryption needs another name.

## Buckets

Each general-purpose bucket that the sample creates is in the account regional namespace, as
`pai-auto-<purpose>-<account>-<region>-an`, in 63 characters or fewer. The synth stops in `me-south-1` and
`me-central-1`, where S3 has no such namespace.

| Bucket | Purpose |
|---|---|
| `pai-auto-datalake-<account>-<region>-an` | The data lake |
| `pai-auto-restricted-<account>-<region>-an` | The data before anonymisation |
| `pai-auto-artifacts-<account>-<region>-an` | The artifacts bucket |
| `pai-auto-{datalake,restricted,artifacts}-access-logs-<account>-<region>-an` | The access logs |
| `pai-auto-lineage-<account>-<region>` | The lineage table bucket |

A change that would replace a bucket fails, and the bucket keeps its data
([teardown.md](teardown.md#keep-the-data-and-deploy-again)).

## Tags

`Project=pai-auto` is on every stack, with the [cost-allocation tags](cost-model.md#cost-allocation-tags). IAM
conditions, the budget and the teardown use it. Do not change it.

## Deployment settings

A deployment's settings are in the git-ignored `pai.toml`
([pai-toml-settings-reference.md](pai-toml-settings-reference.md)), not in `cdk.json`. The sections are `[global]`,
`[network]`, `[storage]` (with `[storage.lifecycle]` and `[storage.replica]`), `[ops]`, `[stages.<name>]`,
`[tools.<name>]` and `[ui]`. Keys are in snake case. The key that turns a stack on is `enabled`, and a number of days
ends in `_days`.

## CDK feature flags

`cdk.json` sets the recommended flags of the pinned `aws-cdk-lib`, except three that stay `false`:
`@aws-cdk/core:enableAdditionalMetadataCollection` (telemetry), `@aws-cdk/aws-lambda:useCdkManagedLogGroup` (it fails
on a log group that Lambda made) and `@aws-cdk/core:explicitStackTags` (it removes the stack tags). After an upgrade,
turn on a flag only if it replaces no stateful or named resource and changes no logical ID.

## CDK telemetry

All CDK telemetry is off. `cdk.json` sets `"versionReporting": false`, and `"cli-telemetry": false` in `context`. To
turn telemetry on, set both to `true`.

# An existing VPC, your own buckets and a second GPU region

Read this when the deployment attaches to an existing VPC, brings its own buckets, or puts the GPU stacks in another
region than the data lake. Decide each before the first deploy.

## Attach mode (an existing VPC)

With attach mode there is no `PhysicalAiAutoNetwork`: every stack uses the listed private subnets, and everything
runs in the VPC's region. Design: [network-attach.md](../../../../docs/design/network-attach.md).

1. Run `pai infra network-context --vpc-id <vpc-id> --subnets <subnet-a>,<subnet-b>`. It prints the `[network]`
   lines of `pai.toml`: `vpc_id` and `private_subnets` (AZ order). It refuses subnets that map public IPs or assign
   IPv6, two subnets in one AZ, and fewer than two AZs.
2. Put the lines in `pai.toml` (`[network]`) when the operator agrees. On a deployed stack set, only append subnets. Check with
   `pai config show`.
3. Run `pai preflight`: it checks egress, the routes to S3 and SSM, and DNS. DNS must be the Amazon resolver: the
   network's own DNS servers are an organisation item
   ([organisation-rollout.md](../../../../docs/organisation-rollout.md#security-hardening)). Then preview, plan and
   hand over the deploy (SKILL.md, tasks 4 and 5).

## Your own buckets

- `datalake_bucket` / `datalake_key_arn`, `restricted_bucket` / `restricted_key_arn` and `artifacts_bucket` /
  `artifacts_key_arn` go in `pai.toml` `[storage]`. The artifacts key's region is the artifacts bucket's GPU region.
  A deploy without them makes the bucket.
- The storage stack then makes no bucket, key or bucket policy for it, and its SSM contract keys point at it. The
  bucket's owner sets its policies.
- `pai preflight` checks with reads that each one exists, is encrypted with its key and is reachable.
- It fails while a brought data lake or restricted bucket sends no events to EventBridge: no upload starts a job. The
  owner turns the events on in the bucket's properties.
- For a brought restricted bucket, it warns for each read deny that its policy lacks, and prints the statement. Give
  it to the bucket's owner; the `[storage] raw_readers` roles can join its exempt list. It is a warning only: the
  bucket works without them, and the organisation decides
  ([organisation-rollout.md](../../../../docs/organisation-rollout.md)).

## A second GPU region

- `[global] gpu_regions = ["<primary>", "<second>"]`. The second region's stack IDs end in `-<region>`, and each
  region has its own `PhysicalAiAutoNetwork` and `PhysicalAiAutoArtifacts`.
- When the GPU stacks are in another region than the data lake, `pai infra gpu-bucket-context` prints the `pai.toml`
  lines of the artifacts bucket and its KMS key for `PhysicalAiAutoDataLake`, `PhysicalAiAutoLineage` and
  `PhysicalAiAutoSearchRuntime`.
- Copy the sections that you use into `pai.toml`:
  - `[storage.replica]` with `enabled = true`, `bucket` and `key_arn`, plus `sources` (it needs
    `[stages.anonymise] enabled = true`);
  - `[stages.lineage]` with `enabled = true`, `runs_bucket` and `runs_key_arn`;
  - `[stages.search-runtime]` with `model_bucket` and `model_key_arn`. A deploy of the runtime also needs them as
    `-c searchModelBucket=… -c searchModelKeyArn=…`.
- Runbook: [multi-region.md](../../../../docs/multi-region.md).

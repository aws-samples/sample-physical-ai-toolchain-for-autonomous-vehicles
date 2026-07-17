# ADR-001: S3 Bucket Naming Convention

**Date:** 2026-05-04  
**Status:** Accepted  

---

## Context

The IDP monorepo contains 7 modules (`curate`, `ncore`, `transfer`, `autolabelling`, `alpasim`, `nurec`, `fiftyone`), each deploying 1-5 S3 buckets. Prior to this decision, bucket names were inconsistent:

- Some used CDK auto-generated names with random suffixes (e.g., `idp-curate-aoss-outputbucket-yisk9qtxrg5s`)
- Some omitted the `idp-` prefix (e.g., `autolabelling-models-<YOUR_ACCOUNT_ID>-<REGION>`)
- Some had `{region}-{account}` ordering while others used `{account}-{region}`

This made it impossible to identify a bucket's owner module or purpose at a glance in the AWS console, complicated IAM wildcard policies, and created confusion during cross-module wiring.

## Decision

All IDP S3 buckets follow this naming convention:

```
idp-{module}-{purpose}-{account_id}-{region}
```

Where:
- **`idp-`** - monorepo prefix, always present
- **`{module}`** - the owning CDK module (`curate`, `ncore`, `transfer`, `autolabelling`, `alpasim`, `nurec`, `fiftyone`)
- **`{purpose}`** - a short, descriptive slug (`input`, `output`, `models`, `work`, `configs`, `enrichment`, `source`, `logs`)
- **`{account_id}`** - 12-digit AWS account ID (via `cdk.Aws.ACCOUNT_ID` or `self.account`)
- **`{region}`** - deployment region (via `cdk.Aws.REGION` or `self.region`)

### Examples

| Module | Bucket Name |
|--------|-------------|
| curate | `idp-curate-output-<YOUR_ACCOUNT_ID>-<REGION>` |
| curate | `idp-curate-source-<YOUR_ACCOUNT_ID>-<REGION>` |
| curate | `idp-curate-models-<YOUR_ACCOUNT_ID>-<REGION>` |
| curate | `idp-curate-enrichment-<YOUR_ACCOUNT_ID>-<REGION>` |
| ncore | `idp-ncore-input-<YOUR_ACCOUNT_ID>-<REGION>` |
| ncore | `idp-ncore-output-<YOUR_ACCOUNT_ID>-<REGION>` |
| transfer | `idp-transfer-input-<YOUR_ACCOUNT_ID>-<REGION>` |
| transfer | `idp-transfer-output-<YOUR_ACCOUNT_ID>-<REGION>` |
| transfer | `idp-transfer-models-<YOUR_ACCOUNT_ID>-<REGION>` |
| transfer | `idp-transfer-work-<YOUR_ACCOUNT_ID>-<REGION>` |
| transfer | `idp-transfer-configs-<YOUR_ACCOUNT_ID>-<REGION>` |
| autolabelling | `idp-autolabelling-models-<YOUR_ACCOUNT_ID>-<REGION>` |
| alpasim | `idp-alpasim-input-<YOUR_ACCOUNT_ID>-<REGION>` |
| alpasim | `idp-alpasim-output-<YOUR_ACCOUNT_ID>-<REGION>` |
| alpasim | `idp-alpasim-logs-<YOUR_ACCOUNT_ID>-<REGION>` (server access logs for the input/output buckets) |
| nurec | `idp-nurec-input-<YOUR_ACCOUNT_ID>-<REGION>` |
| nurec | `idp-nurec-output-<YOUR_ACCOUNT_ID>-<REGION>` |
| fiftyone | `idp-fiftyone-input-<YOUR_ACCOUNT_ID>-<REGION>` |
| fiftyone | `idp-fiftyone-output-<YOUR_ACCOUNT_ID>-<REGION>` |

## Implementation

CDK code uses `bucket_name=f"idp-{module}-{purpose}-{self.account}-{self.region}"` (or equivalent `cdk.Aws` tokens). Cross-module references use SSM parameters (`/idp/{module}/{purpose}-bucket`), so consumers never hardcode bucket names.

## Consequences

- **Positive:** Immediate identification of bucket owner/purpose in AWS console. IAM policies can use `idp-{module}-*` wildcards. Consistent cross-module pattern.
- **Positive:** SSM-based discovery means renaming only requires redeploying the producer stack - consumers resolve at deploy time.
- **Negative:** Changing a deployed bucket's physical name requires data migration (buckets use `RemovalPolicy.RETAIN`, so old bucket persists, new empty bucket is created on redeploy).
- **Negative:** 63-character S3 bucket name limit - current longest is 51 chars, safe margin.

## References

- Commits: `f189f9c`, `b685947`, `0a0e67b`, `76e1325`, `27ad064` (2026-05-04)
- SSM param convention: `/idp/{module}/{purpose}-bucket` (see each module's README → SSM I/O Contract)

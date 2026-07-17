# ADR: Event-Driven AOSS Access Policy Refresh

**Status:** Accepted  
**Date:** 2026-06-08  

## Context

The AOSS data access policy requires IAM role ARNs from multiple stacks
(`idp-curate-pipeline`, `idp-curate-enrichment`, `idp-ncore`, `idp-fiftyone`).
However, the `idp-curate-aoss` stack deploys **first** in the dependency chain —
before these downstream stacks exist.

Previously, this was handled by:
1. A "graceful skip" pattern — the Custom Resource skips missing SSM params
2. A mandatory second-pass redeploy of `idp-curate-aoss` after all stacks are up
3. The `deploy.sh` orchestrator running this second-pass automatically

**Problem:** The second-pass was fragile:
- Standalone `cdk deploy --all` in the curate module doesn't run it
- Manual deploys forget it
- The intra-module deploy order (aoss → enrichment → pipeline) means even
  `cdk deploy --all` within curate hits the race condition
- This has caused `AuthorizationException(403)` failures multiple times

## Decision

Add an **EventBridge rule** within `idp-curate-aoss` that watches for SSM
Parameter Store Change events and triggers the `AossPolicyFn` Lambda to
re-resolve all principals.

### Event Pattern

```json
{
  "source": ["aws.ssm"],
  "detail-type": ["Parameter Store Change"],
  "detail": {
    "name": [
      {"prefix": "/idp/curate/"},
      {"prefix": "/idp/fiftyone/"},
      {"prefix": "/idp/ncore/"}
    ],
    "operation": ["Create", "Update"]
  }
}
```

### Flow

```
Stack deploys → publishes role ARN to SSM
  → SSM emits "Parameter Store Change" event
    → EventBridge rule matches
      → AossPolicyFn Lambda invoked
        → Re-resolves ALL optional SSM params
          → Updates AOSS access policy
```

### Lambda Handler Changes

The handler now supports two invocation paths:
1. **CloudFormation Custom Resource** (via CR Provider framework) — existing path
2. **Direct EventBridge invocation** — new path, uses `event.get('ResourceProperties', event)`

## Consequences

### Positive
- **Self-healing:** No manual second-pass required regardless of deploy method
- **Order-independent:** Works for any deploy sequence (full, partial, manual)
- **Latency:** Policy updates within seconds of SSM param creation
- **Zero additional infra cost:** EventBridge rules are free; Lambda invocations are negligible

### Negative
- **Broader trigger:** Any `/idp/curate/*` SSM change fires the Lambda (not just role ARNs).
  This is harmless — "No changes detected" is handled gracefully — but adds ~1 extra
  Lambda invocation per SSM param published during deploy.
- **First-ever deploy:** The EventBridge rule doesn't exist until `idp-curate-aoss` is
  deployed. On the very first deploy in a clean account, the rule is created alongside
  the AOSS stack, so it will catch downstream params published in the same `cdk deploy --all`.

### Retained Safety Nets
- `deploy.sh` second-pass is kept as belt-and-suspenders
- The Custom Resource still runs on every deploy (ForceUpdate timestamp)
- The Lambda handles "No changes detected" without error

# IDP Cost Model

Consolidated per-module cost reference. All estimates use us-east-2 on-demand
pricing and are subject to AWS list-price changes.

---

## Summary Table

| Module | Idle Cost | Per-Run Cost | Notes |
|--------|-----------|-------------|-------|
| curate | ~$5.70/day (AOSS) | ~$7–$10/hr per pipeline run | AOSS is always-on; no scale-to-zero |
| ncore | $0/day | ~$0.50–1.00 per 1-hr clip | Fargate-only, per-execution billing |
| nurec | $0/day | ~$5–30 per clip | GPU instance size varies by scene complexity |
| autolabelling | $0/day | ~$1–2/hr serving; ~$25–40 per 4-hr training run | Training ASG default desired=1; override to 0 |
| transfer | $0/day | ~$3–8/GPU-hr × (GPUs × hours) | Pool choice (g7e vs g6e) dominates cost |
| alpasim | $0/day (quota-blocked) | ~$13–15/hr per session | g6e.12xlarge (4× L40S) |
| fiftyone | $0/day (if ASG scaled to 0) | ~$2–3/hr workstation | Workstation does NOT auto-scale to 0 |

---

## Per-Module Detail

### curate

**Idle:**
- AOSS collection: **~$0.24/hr = ~$5.70/day FIXED** (AOSS is always-on; no scale-to-zero)
- Pipeline GPU instance: $0/day when idle (launched on-demand per run, terminated at the end)
- Download EC2: $0/day when not running
- Lambdas / Step Functions: $0/day (per-invoke billing)
- S3 buckets: storage-only, variable

**Per-run:**
- Pipeline GPU `g6e.12xlarge` (4× L40S): ~$7–$10/hr
- Download EC2 `m7i.xlarge`: ~$0.20/hr
- Bedrock Claude/Nova invocations: per-token, negligible at small scale

**Rough total:** ~$5.70/day idle floor; +~$10–15/hr per active job.

### ncore

**Idle:**
- Fargate tasks: $0/day (per-execution billing)
- Lambdas (Resolve, Index): $0/day
- Step Functions: $0/day
- S3 output bucket: storage-only

**Per-run (typical 1-hour clip):**
- Convert Fargate 4 vCPU / 16 GB: ~$0.20/hr
- Validate Fargate 2 vCPU / 8 GB: ~$0.10/hr
- Lambda + SFN transitions: <$0.01/run

**Rough total:** $0/day idle; ~$0.50–1.00 per 1-hour clip.

### nurec

**Idle:**
- GPU ASG min=0: $0/day
- Step Functions + ECR: $0/day
- S3 buckets: storage-only

**Per-run (typical NCore V4 clip, 4-phase):**
- 1× g6e.2xlarge / g6e.4xlarge / g6e.8xlarge (L40S): ~$5–30 per clip
- SFN + Lambda glue: <$0.10/run

**Rough total:** $0/day idle; ~$5–30 per clip.

### autolabelling

**Idle:**
- Serving ASG min=0: $0/day (default desired=0)
- Training ASG min=0: $0/day (default desired=1 — override to 0 to avoid standing cost)
- S3 buckets: storage-only

**Per-run:**
- Serving `g6.xlarge` (L4): ~$1–2/hr
- Training `g6e.8xlarge` (L40S) typical 4-hr run: ~$25–40/run

**Rough total:** $0/day idle; ~$1–2/serving-hr; ~$25–40 per training run.

### transfer

**Idle:**
- GPU ASGs (both pools min=0): $0/day
- SFN / Lambda / CodeBuild / SSM: $0/day
- S3 buckets: storage-only (work-bucket accumulates intermediates)

**Per-run:**
- Singleview pool (g7e / B200): higher cost per GPU-hr
- Multiview-t1 pool (g6e / L40S): lower cost per GPU-hr
- Blended range: ~$3–8/GPU-hr
- ECR, S3 IO, SFN transitions: negligible

**Rough total:** $0/day idle; per-run = (~$3–8/GPU-hr) × (GPUs × hours).

### alpasim

**Idle:**
- ASG min=0: $0/day (quota-blocked, so effectively $0 today)
- S3 buckets: storage-only

**Per-run:**
- 1× `g6e.12xlarge` (48 vCPU, 4× L40S): ~$13–15/hr (~$310–360/day if 24h)
- GP3 500 GB root volume: ~$40/month (~$1.35/day)

**Rough total:** $0/day idle; ~$13–15/hr per simulation session.

### fiftyone

**Idle:**
- Annotation SFN + Fargate: $0/day
- Workstation EC2 `g6e.4xlarge`: $0/day **only if ASG scaled to 0**
- S3 buckets: storage-only

**Per-run:**
- `g6e.4xlarge` on-demand: ~$2–3/hr (1× L40S, 16 vCPU, 128 GB)
- Annotation Fargate per clip: negligible
- SFN transitions: <$0.01/run

**Rough total:** ~$0/day idle IF workstation scaled to 0, else ~$48–72/day running 24×7.

---

## Monthly Estimate (all modules deployed, typical usage)

| Scenario | Estimated Monthly Cost |
|----------|----------------------|
| All idle, AOSS deployed | ~$171/month (AOSS only) |
| Light usage (a few runs/week) | ~$300–500/month |
| Active development (daily runs) | ~$1,000–3,000/month |
| Heavy GPU workloads | $5,000+/month |

**Recommendation:** Destroy stacks when not actively in use — `./deploy.sh destroy --all`.
The AOSS ~$5.70/day floor cost is the only unavoidable charge while curate is deployed.

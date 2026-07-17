#!/usr/bin/env bash
set -euo pipefail
# Smoke test for curate — commands copied verbatim from modules/curate/README.md#smoke-test.
# Source of truth: modules/curate/README.md. If you edit here, update there.

R=${AWS_DEFAULT_REGION:-us-east-2}

# 1. Verify all stacks are healthy
for STACK in idp-curate-aoss idp-curate-image idp-curate-pipeline idp-curate-enrichment idp-curate-download; do
  aws cloudformation describe-stacks --stack-name "$STACK" \
    --region $R --query 'Stacks[0].StackStatus' --output text \
    | grep -qE '^(CREATE|UPDATE)_COMPLETE$'
done

# 2. Verify SSM params are populated under /idp/curate/ (>= 1)
c=$(aws ssm get-parameters-by-path --path /idp/curate/ --recursive --region $R \
  --query 'length(Parameters)' --output text --no-paginate | head -1); [[ "${c:-0}" -ge 1 ]]

# 3. AOSS collection health check
export AOSS_ENDPOINT=$(aws ssm get-parameter --name /idp/curate/aoss-endpoint \
  --region $R --query 'Parameter.Value' --output text)

python3 - <<'PY'
import os, boto3, requests
from requests_aws4auth import AWS4Auth
ep = os.environ["AOSS_ENDPOINT"]
s = boto3.Session()
c = s.get_credentials().get_frozen_credentials()
auth = AWS4Auth(c.access_key, c.secret_key, os.environ.get("AWS_DEFAULT_REGION", "us-east-2"), "aoss", session_token=c.token)
r = requests.get(f"{ep}/_cat/indices", auth=auth, timeout=10)
assert r.status_code == 200, f"AOSS health check failed: HTTP {r.status_code}"
print(r.status_code, r.text[:500])
PY
# Expected: HTTP 200 and the three indexes (av-clips-visual, av-clips-metadata,
# ncore-conversions) listed.

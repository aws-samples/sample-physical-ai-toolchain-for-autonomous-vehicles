#!/bin/bash
# =============================================================================
# preflight.sh — read-only checks before a deploy or a launch (preflight)
#
#   Tools / region / credentials / clock / CDK bootstrap / network / storage / GPU instance types / GPU quotas /
#   secrets / the HF account and the licence of each gated repository (only with a local HF_TOKEN) / the anonymisation
#   setup / the data-lake fill of the captions / the settings / the deploy status of the stacks / the term of each
#   dataset licence record (a warning)
#
# It creates and changes nothing, and never reads a secret value. The only call that is not a describe, list, get or
# head is the lambda invoke of PreflightCheck: it makes outbound GETs only and returns
# no values. The local HF licence check uses HF_TOKEN from the local shell. The token goes to scripts/hf_access.py
# on stdin, never as a command-line argument (ps).
#
# env: REGION (the GPU stacks) / SRC_REGION (the data lake, default REGION) / HF_TOKEN (optional) / PYTHON (the
#      CLI's Python, which has boto3: the clock check)
# Exit codes: bin/lib/checks.sh (0 = no FAIL / 10 = all SKIP / 4 = a FAIL / 2 = a precondition is missing)
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
# shellcheck source=bin/lib/checks.sh
. bin/lib/checks.sh
. bin/lib/gpu_types.sh
. bin/lib/cli.sh
CLI=$(pai_cli)

[ $# -eq 0 ] || { echo "usage: bin/preflight.sh   (env: REGION, SRC_REGION, HF_TOKEN)" >&2; exit 1; }

section "Tools"
command -v aws >/dev/null 2>&1 || precondition "aws CLI not found (install AWS CLI v2)"
pass "aws CLI $(aws --version 2>&1 | awk '{print $1}' | cut -d/ -f2)"
if command -v node >/dev/null 2>&1; then pass "node $(node --version)"; else warn "node not found (npx cdk needs Node.js 22+)"; fi
if command -v python3 >/dev/null 2>&1; then pass "python3 $("${PYTHON:-python3}" -c 'import sys; print(sys.version.split()[0])')"
else warn "python3 not found (the CDK app is Python)"; fi
if command -v session-manager-plugin >/dev/null 2>&1; then pass "session-manager-plugin ($CLI desktop connect, $CLI runs forward)"
else warn "session-manager-plugin not found (needed for $CLI desktop connect and $CLI runs forward)"; fi

section "Region and credentials"
if [ -n "${AWS_REGION:-}" ] && [ -n "${AWS_DEFAULT_REGION:-}" ] && [ "$AWS_REGION" != "$AWS_DEFAULT_REGION" ]; then
  fail "AWS_REGION=$AWS_REGION differs from AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION (docs/multi-region.md: set both)"
fi
resolve_regions
pass "REGION=$REGION SRC_REGION=$SRC_REGION"
require_aws
pass "credentials: ${CALLER_ARN##*:}"
# A run ID fixes the run's dt, so the allocator refuses a clock off the time of S3 by more than CLOCK_SKEW_S: the same
# check, as a read
LAKE=$(stack_output "$SRC_REGION" PhysicalAiAutoDataLake DataLakeBucket | grep -v None)
if [ -z "$LAKE" ]; then
  skip "clock: PhysicalAiAutoDataLake not deployed in $SRC_REGION (the check reads the time of its data lake bucket)"
else
  IFS=$'\t' read -r LEVEL MSG \
    < <("${PYTHON:-python3}" -I scripts/run_catalog.py clock --bucket "$LAKE" --region "$SRC_REGION" 2>/dev/null)
  case "${LEVEL:-}" in
    PASS) pass "$MSG" ;;
    FAIL) fail "$MSG" ;;
    WARN) warn "$MSG" ;;
    *) warn "the clock was not checked: scripts/run_catalog.py clock gave no result (PYTHON, the CLI's Python)" ;;
  esac
fi

section "CDK bootstrap"
for R in $(uniq_words "$REGION" "$SRC_REGION"); do
  report_stack "$R" CDKToolkit fail || echo "        -> npx cdk bootstrap aws://<account>/$R"
done

section "Network"
# Attach mode: stacks/network.py reads [network] with the synth's rules and decides from the describe-* JSON
# (docs/design/network-attach.md D9)
if ! command -v python3 >/dev/null 2>&1; then
  warn "network: python3 not found (it reads vpc_id / private_subnets of pai.toml [network])"
elif ! NETWORK=$("${PYTHON:-python3}" -I stacks/network.py check "$REGION" 2>&1); then
  fail "pai.toml [network] (vpc_id / private_subnets): $NETWORK"
elif [ -z "$NETWORK" ]; then
  skip "network: no [network] vpc_id in pai.toml, PhysicalAiAutoNetwork creates the VPC of each region"
elif [ "$REGION" != "$SRC_REGION" ]; then
  fail "network: attach mode puts every stack in one VPC in $REGION, but SRC_REGION=$SRC_REGION"
else
  VPC=$(head -n 1 <<<"$NETWORK")
  SUBNETS=$(tail -n +2 <<<"$NETWORK" | awk '{print $1}' | paste -sd, -)
  ND=$(mktemp -d "${TMPDIR:-/tmp}/pai-network.XXXXXX")
  trap 'rm -rf "$ND"' EXIT
  ec2json() {   # <name> <aws ec2 describe-… call>: <name>.json on success, <name>.err on failure
    local name="$1"; shift
    "$@" --region "$REGION" --output json > "$ND/$name.json" 2> "$ND/$name.err" || rm -f "$ND/$name.json"
  }
  ec2json vpcs aws ec2 describe-vpcs --vpc-ids "$VPC"
  ec2json dns-support aws ec2 describe-vpc-attribute --vpc-id "$VPC" --attribute enableDnsSupport
  ec2json dns-hostnames aws ec2 describe-vpc-attribute --vpc-id "$VPC" --attribute enableDnsHostnames
  ec2json dhcp-options aws ec2 describe-dhcp-options
  ec2json subnets aws ec2 describe-subnets --filters "Name=subnet-id,Values=$SUBNETS"
  ec2json route-tables aws ec2 describe-route-tables --filters "Name=vpc-id,Values=$VPC"
  ec2json nat-gateways aws ec2 describe-nat-gateways --filter "Name=vpc-id,Values=$VPC"
  ec2json prefix-lists aws ec2 describe-prefix-lists --filters "Name=prefix-list-name,Values=com.amazonaws.$REGION.s3"
  ec2json vpc-endpoints aws ec2 describe-vpc-endpoints --filters "Name=vpc-id,Values=$VPC"
  ec2json security-groups aws ec2 describe-security-groups --filters "Name=vpc-id,Values=$VPC"
  ec2json network-acls aws ec2 describe-network-acls --filters "Name=vpc-id,Values=$VPC"
  ec2json flow-logs aws ec2 describe-flow-logs --filter "Name=resource-id,Values=$VPC,$SUBNETS"
  N=0
  while IFS=$'\t' read -r LEVEL MSG; do
    N=$((N + 1))
    case "$LEVEL" in PASS) pass "$MSG" ;; FAIL) fail "$MSG" ;; *) warn "$MSG" ;; esac
  done < <("${PYTHON:-python3}" -I stacks/network.py preflight "$ND" "$REGION" "$(cut -d: -f5 <<<"$CALLER_ARN")")
  [ "$N" -gt 0 ] || fail "network: stacks/network.py preflight gave no result"
fi

section "Storage that the deployment brings (pai.toml)"
# The stacks put no policy on a bucket of the customer's own. A missing read deny of the restricted bucket is a warning
# with the statement to add, not a failure, so such a bucket works at once (docs/organisation-rollout.md).
if ! command -v python3 >/dev/null 2>&1; then
  warn "storage: python3 not found (it reads the storage keys of pai.toml)"
elif ! BYO=$("${PYTHON:-python3}" -I stacks/storage.py byo 2>&1); then
  fail "pai.toml [storage]: $BYO"
elif [ -z "$BYO" ]; then
  skip "storage: no bucket of its own in pai.toml, the storage stacks make every bucket"
else
  ACCOUNT_ID=$(cut -d: -f5 <<<"$CALLER_ARN")
  while IFS=$'\t' read -r WHAT B K R; do
    if ! aws s3api head-bucket --region "$R" --bucket "$B" --expected-bucket-owner "$ACCOUNT_ID" >/dev/null 2>&1; then
      fail "$WHAT: s3://$B does not exist in $R, is not this account's, or this account cannot reach it (head-bucket)"
      continue
    fi
    pass "$WHAT: s3://$B exists in $R and is reachable"
    ENC=$(aws s3api get-bucket-encryption --region "$R" --bucket "$B" --output text \
      --query 'ServerSideEncryptionConfiguration.Rules[0].ApplyServerSideEncryptionByDefault.[SSEAlgorithm,KMSMasterKeyID]' \
      2>/dev/null) || ENC=""
    case "$ENC" in
      aws:kms*"${K##*/}"*) pass "$WHAT: s3://$B is encrypted with its key (SSE-KMS)" ;;
      "") fail "$WHAT: cannot read the default encryption of s3://$B (s3:GetEncryptionConfiguration)" ;;
      *) fail "$WHAT: s3://$B is not encrypted with SSE-KMS and $K (got: $ENC)" ;;
    esac
    ST=$(aws kms describe-key --region "$R" --key-id "$K" --query KeyMetadata.KeyState --output text 2>/dev/null) || ST=""
    if [ "$ST" = Enabled ]; then pass "$WHAT: its KMS key is enabled"
    else fail "$WHAT: its KMS key $K is ${ST:-not readable (kms:DescribeKey)}"; fi
    [ "$WHAT" = artifacts ] && continue
    EB=$(aws s3api get-bucket-notification-configuration --region "$R" --bucket "$B" \
      --query EventBridgeConfiguration --output json 2>/dev/null) || EB=""
    case "$EB" in
      "") warn "$WHAT: cannot read the event notifications of s3://$B (s3:GetBucketNotification)" ;;
      null) fail "$WHAT: s3://$B does not send its events to EventBridge, so an upload starts no ingest job: turn on Amazon EventBridge in the bucket's properties (S3 console)" ;;
      *) pass "$WHAT: s3://$B sends its events to EventBridge (the ingest triggers)" ;;
    esac
    [ "$WHAT" = restricted ] || continue
    if POL=$(aws s3api get-bucket-policy --region "$R" --bucket "$B" --query Policy --output text 2>&1); then :
    else case "$POL" in *NoSuchBucketPolicy*) POL="" ;; *) POL="-" ;; esac; fi
    if [ "$POL" = - ]; then
      warn "restricted: cannot read the bucket policy of s3://$B (s3:GetBucketPolicy), so its read denies are not checked"
      continue
    fi
    while IFS=$'\t' read -r LEVEL MSG; do
      case "$LEVEL" in
        PASS) pass "$MSG" ;; STEP) printf '        %s\n' "$MSG" ;; *) warn "${MSG:-restricted: $LEVEL}" ;;
      esac
    done < <(printf '%s' "$POL" | "${PYTHON:-python3}" -I stacks/storage.py restricted-check "$B" "$ACCOUNT_ID" "$R" 2>&1)
  done <<<"$BYO"
fi

section "Data lake: no originals outside the restricted bucket"
# The data lake has no read deny on these prefixes, so any principal with GetObject on the lake can read a version
# there. JSON output runs the query once on the whole result: with text, a page of delete markers only has no version.
if [ -z "$LAKE" ]; then
  skip "data lake originals: PhysicalAiAutoDataLake not deployed in $SRC_REGION"
else
  for P in raw/ extracted/ runs/ncore/; do
    if ! K=$(aws s3api list-object-versions --region "$SRC_REGION" --bucket "$LAKE" --prefix "$P" --max-items 1 \
               --query 'Versions[0].Key' --output json 2>/dev/null); then
      warn "s3://$LAKE/$P: cannot list its versions (s3:ListBucketVersions)"
    elif [ -z "$K" ] || [ "$K" = null ]; then
      pass "s3://$LAKE/$P holds no version"
    else
      fail "s3://$LAKE/$P holds objects or older versions, and the data lake does not deny their reads: upload such a drive again ($CLI data upload puts it into the restricted bucket), then delete every version under $P"
    fi
  done
fi

section "GPU instance types"
if MISSING=$(gpu_types_missing "$SRC_REGION" "$REGION"); then
  [ -n "$MISSING" ] || pass "$(uniq_words "$REGION" "$SRC_REGION" | paste -sd' ' -): every GPU instance type that the deploy needs is offered"
else
  warn "could not read the instance types of each region (ec2:DescribeInstanceTypeOfferings)"
fi
while IFS=$'\t' read -r S R T; do
  [ -z "$S" ] || fail "$("${PYTHON:-python3}" -I bin/lib/checklist.py gpu-types-row "$S" "$R" "$T")"
done <<<"$MISSING"

section "GPU quotas ($REGION, vCPUs)"
quota() {   # <code>
  aws service-quotas get-service-quota --region "$REGION" --service-code ec2 --quota-code "$1" \
    --query 'Quota.Value' --output text 2>/dev/null | cut -d. -f1
}
G_OD=$(quota L-DB2E81BA); G_SPOT=$(quota L-3819A6DF); P_OD=$(quota L-417A185B); P_SPOT=$(quota L-7212CCBC)
check_quota() {   # <label> <value> <need> <why>
  case "$2" in ''|None|*[!0-9]*) warn "$1: could not read (service-quotas:GetServiceQuota)"; return 1 ;; esac
  if [ "$2" -ge "$3" ]; then pass "$1 = $2 (>= $3: $4)"; else warn "$1 = $2 (< $3: $4)"; fi
  [ "$2" -ge "$3" ]
}
G_OK=0
check_quota "G/VT on-demand (L-DB2E81BA)" "$G_OD" 16 "one g6e.4xlarge: NuRec / AlpaSim / desktop" && G_OK=1
check_quota "G/VT Spot (L-3819A6DF)" "$G_SPOT" 16 "one g6e.4xlarge on Spot" && G_OK=1
check_quota "G/VT Spot (L-3819A6DF)" "$G_SPOT" 48 "g6e.12xlarge: AlpaGym and the Alpamayo AlpaSim drivers" || true
# A quota that cannot be read (permissions, throttling) is not missing capacity
num() { case "$1" in ''|None|*[!0-9]*) return 1 ;; esac; }
if [ "$G_OK" = 0 ] && num "$G_OD" && num "$G_SPOT"; then
  fail "no G-family capacity: request L-DB2E81BA or L-3819A6DF >= 16 in $REGION (Stages 5-8 cannot launch)"
fi
check_quota "P on-demand (L-417A185B)" "$P_OD" 16 "p5.4xlarge for Cosmos (Transfer 2.5) (optional; g7e also works)" || true
check_quota "P Spot (L-7212CCBC)" "$P_SPOT" 192 "p5.48xlarge Alpamayo training (optional)" || true

section "Stacks"
BASE_UP=0; INGEST_UP=0; LAKE_FILL_UP=0
if [ -z "${NETWORK:-}" ]; then   # attach mode makes no network stack
  for R in $(uniq_words "$REGION" "$SRC_REGION"); do report_stack "$R" PhysicalAiAutoNetwork warn; done
fi
report_stack "$SRC_REGION" PhysicalAiAutoDataLake warn
report_stack "$SRC_REGION" PhysicalAiAutoIngest warn && INGEST_UP=1
# Made while a caption path runs: its own section below checks it
report_stack "$SRC_REGION" PhysicalAiAutoLakeCacheFill skip && LAKE_FILL_UP=1
report_stack "$REGION" PhysicalAiAutoArtifacts warn
report_stack "$REGION" PhysicalAiAutoBase warn && BASE_UP=1
for S in PhysicalAiAutoNuRec PhysicalAiAutoAlpamayo PhysicalAiAutoAlpaSim PhysicalAiAutoTransfer PhysicalAiAutoDesktop PhysicalAiAutoGpuBatch; do
  report_stack "$REGION" "$S" warn
done
# AgentCore VPC mode accepts some AZ IDs only, and the AZ name to ID mapping differs per account. The subnet number
# follows the pai.toml list in attach mode, else the AZ names (as CDK private_subnets).
search_runtime_subnets() {
  local ok order rows i=0 sid id
  ok=$("${PYTHON:-python3}" -I stacks/network.py agentcore-azs "$SRC_REGION" 2>/dev/null) \
    || { skip "search runtime: $SRC_REGION has no AgentCore Runtime V2 with VPC mode ([stages.search-runtime] enabled = true cannot be used)"; return; }
  if [ -n "${NETWORK:-}" ]; then
    order=$(tail -n +2 <<<"$NETWORK" | awk '{print $1}')
    # shellcheck disable=SC2086   # a list of subnet IDs
    rows=$(aws ec2 describe-subnets --region "$SRC_REGION" --subnet-ids $order \
      --query 'Subnets[].[SubnetId,AvailabilityZoneId]' --output text 2>/dev/null)
  else
    rows=$(aws ec2 describe-subnets --region "$SRC_REGION" \
      --filters "Name=tag:aws:cloudformation:stack-name,Values=PhysicalAiAutoNetwork" "Name=tag:aws-cdk:subnet-type,Values=Private" \
      --query 'sort_by(Subnets,&AvailabilityZone)[].[SubnetId,AvailabilityZoneId]' --output text 2>/dev/null)
    order=$(awk '{print $1}' <<<"$rows")
  fi
  [ -n "$rows" ] || { warn "search runtime: cannot read the ingest private subnets (ec2 describe-subnets)"; return; }
  for sid in $order; do
    id=$(awk -v s="$sid" '$1 == s {print $2}' <<<"$rows")
    case " $ok " in
      *" $id "*) pass "search runtime: ingest private subnet $i ($sid, $id) is in an AgentCore VPC zone ([stages.search-runtime] subnet = $i)" ;;
      *) warn "search runtime: ingest private subnet $i ($sid, ${id:-?}) is not in an AgentCore VPC zone ($ok): not [stages.search-runtime] subnet = $i" ;;
    esac
    i=$((i + 1))
  done
}
if report_stack "$SRC_REGION" PhysicalAiAutoSearch skip; then
  report_stack "$SRC_REGION" PhysicalAiAutoSearchRuntime skip
  search_runtime_subnets
fi
report_stack "$SRC_REGION" PhysicalAiAutoLineage skip
report_stack "$REGION" PhysicalAiAutoHyperPod skip

section "Credentials stored in AWS (values are never read)"
# CDK makes one version with a random value, and secrets set adds one. Not LastChangedDate: a tag change moves it too.
secret_set() {   # <label> <secret-id> <the words after secrets set> [<region> <stack>, default REGION PhysicalAiAutoBase]
  local nv r="${4:-$REGION}" st="${5:-PhysicalAiAutoBase}"
  [ -n "$2" ] && [ "$2" != None ] || { fail "$1: no such secret in $st ($r) — redeploy $st"; return; }
  nv=$(aws secretsmanager list-secret-version-ids --region "$r" --secret-id "$2" --include-deprecated \
    --query 'length(Versions)' --output text 2>/dev/null)
  if [ -z "$nv" ] || [ "$nv" = None ]; then fail "$1: list-secret-version-ids failed"
  elif [ "$nv" -ge 2 ]; then pass "$1 set after deploy ($nv versions)"
  else fail "$1 still holds the generated placeholder — run: $CLI secrets set $3"; fi
}
if [ "$BASE_UP" = 1 ]; then
  secret_set "NGC API key" "$(stack_resource "$REGION" PhysicalAiAutoBase NgcApiKey AWS::SecretsManager::Secret)" \
    "ngc --region $REGION"
  secret_set "HF token" "$(stack_resource "$REGION" PhysicalAiAutoBase HfToken AWS::SecretsManager::Secret)" \
    "hf --region $REGION"
else
  skip "NGC and HF secrets: PhysicalAiAutoBase not deployed in $REGION"
fi
# The data-lake fill's build reads LakeHfToken, and the check below reads only PhysicalAiAutoBase's secrets.
# secrets set hf writes both (--overwrite: HfToken has a value)
if [ "$LAKE_FILL_UP" = 1 ]; then
  secret_set "LakeHfToken (the HF token of the data-lake fill)" \
    "$(stack_resource "$SRC_REGION" PhysicalAiAutoLakeCacheFill LakeHfToken AWS::SecretsManager::Secret)" \
    "hf --overwrite --region $REGION --src-region $SRC_REGION" "$SRC_REGION" PhysicalAiAutoLakeCacheFill
else
  skip "LakeHfToken: PhysicalAiAutoLakeCacheFill not deployed in $SRC_REGION (it is made while a caption path runs; a data lake in another region: --src-region / SRC_REGION)"
fi

# From the runners' private subnets and GpuSg: their download hosts, HfToken and NgcApiKey
# (docs/design/network-attach.md D9)
# shellcheck source=bin/lib/net_check.sh
. bin/lib/net_check.sh
pai_net_check "$REGION"

section "Licences (Hugging Face: local check with this shell's HF_TOKEN)"
# For each gated repository, scripts/hf_access.py requests the first byte of a file that needs the licence, at the
# pinned revision (stacks/pins.py HF_GATED). It does not use README.md, .gitattributes or main: they can come back
# without the licence. Read with process substitution: a while loop after a pipe runs in a subshell and loses the
# PASS / FAIL counts.
if [ -n "${HF_TOKEN:-}" ] && command -v python3 >/dev/null 2>&1; then
  N=0
  while IFS=$'\t' read -r LEVEL MSG; do
    N=$((N + 1))
    case "$LEVEL" in PASS) pass "$MSG" ;; FAIL) fail "$MSG" ;; *) warn "$MSG" ;; esac
  done < <(printf '%s' "$HF_TOKEN" | "${PYTHON:-python3}" -I scripts/hf_access.py check 2>/dev/null)
  [ "$N" -gt 0 ] || warn "HF licences: scripts/hf_access.py gave no result"
else
  skip "HF licences: needs python3 and HF_TOKEN, the designated account's token (read -rs HF_TOKEN; export HF_TOKEN); the secret is not read"
fi
# The steps that need the NGC key (stages.py ngc_key): the NuRec renderer comes from private ECR
NGC_STAGES=$("${PYTHON:-python3}" -I stacks/sfn_runner/stages.py ngc-stages 2>/dev/null)
skip "NGC EULA of the NGC images that ${NGC_STAGES:-no stage} pull${NGC_STAGES:+ (only these steps need the NGC key)}: not checkable from the CLI — accept it on ngc.nvidia.com"
skip "VaVAM (AlpaSim default driver): weights are research-only (VideoActionModel Research-Only RAIL-M), see NOTICE"
skip "Isaac Sim EULA (desktop nurec-view): accepted interactively on first run"

section "Anonymisation (EgoBlur Gen2, $SRC_REGION)"
# Process substitution keeps the PASS / FAIL counts. The UI's Checks page shows the same steps
if command -v python3 >/dev/null 2>&1; then
  ANON_GATE=$("${PYTHON:-python3}" -I bin/lib/anonymise_setup.py gate)
  ANON_Q=$(stack_output "$SRC_REGION" PhysicalAiAutoIngest AnonymiseJobQueue | grep -v None)
  ANON_LAKE=$LAKE   # the data lake bucket of "Region and credentials"
  ANON_HAVE=""
  if [ -n "$ANON_LAKE" ] && { [ "$ANON_GATE" = on ] || [ -n "$ANON_Q" ]; }; then
    for K in $("${PYTHON:-python3}" -I bin/lib/anonymise_setup.py files); do
      aws s3api head-object --region "$SRC_REGION" --bucket "$ANON_LAKE" --key "models/anonymise/egoblur-gen2/$K" \
        >/dev/null 2>&1 && ANON_HAVE="$ANON_HAVE,$K"
    done
  fi
  while IFS=$'\t' read -r LEVEL MSG; do
    case "$LEVEL" in
      PASS) pass "$MSG" ;; WARN) warn "$MSG" ;; SKIP) skip "$MSG" ;; FAIL) fail "$MSG" ;;
      STEP) printf '        %s\n' "$MSG" ;;
    esac
  done < <("${PYTHON:-python3}" -I bin/lib/anonymise_setup.py preflight "$([ -n "$ANON_Q" ] && echo 1 || echo 0)" \
             "$([ -n "$ANON_LAKE" ] && echo 1 || echo 0)" "$SRC_REGION" "${ANON_HAVE#,}")
else
  skip "Anonymisation: needs python3 to read the settings"
fi

section "Data-lake fill of the captions ($SRC_REGION)"
# A caption job stores a caption only after the text check, which needs the word-list tar and the caption image. The
# image stays in this account's private ECR, so a registry replication rule that copies it is a warning
# (docs/design/cache-fill.md D9, D12).
if command -v python3 >/dev/null 2>&1; then
  CAPTION_JD=""
  [ "$INGEST_UP" = 1 ] \
    && CAPTION_JD=$(stack_resource "$SRC_REGION" PhysicalAiAutoIngest CaptionJobDef AWS::Batch::JobDefinition)
  checklist_lines < <({ facts_stacks "$SRC_REGION"; facts_params "$SRC_REGION"
                        facts_lake_fill "$SRC_REGION" "$LAKE" "$CAPTION_JD"; facts_registry "$SRC_REGION"; } \
                        | "${PYTHON:-python3}" -I bin/lib/checklist.py lake "$REGION" "$SRC_REGION") \
    || warn "data-lake fill: bin/lib/checklist.py gave no result"
else
  skip "Data-lake fill: needs python3 to read the settings"
fi

section "Dataset licences ($SRC_REGION)"
# The term of each public dataset's licence record (expires_days from the source's first import;
# docs/design/datasets.md D4): an ended term is a warning, never a FAIL. Reads the catalogue's licence and drive
# records (scripts/drive_catalog.py terms; boto3: PYTHON).
if [ -z "$LAKE" ]; then
  skip "dataset licences: PhysicalAiAutoDataLake not deployed in $SRC_REGION"
else
  while IFS=$'\t' read -r LEVEL MSG; do
    case "$LEVEL" in PASS) pass "$MSG" ;; WARN) warn "$MSG" ;; SKIP) skip "$MSG" ;; esac
  done < <("${PYTHON:-python3}" -I scripts/drive_catalog.py terms --bucket "$LAKE" --region "$SRC_REGION" 2>/dev/null \
             || printf 'WARN\t%s\n' "the licence terms were not read: scripts/drive_catalog.py terms gave no result (PYTHON)")
fi

section "Deployment settings (pai.toml)"
# pai.toml, cdk.json's deployment keys and the -c gates against the deployed stacks and SSM names (no value is read)
if command -v python3 >/dev/null 2>&1; then
  checklist_lines < <(for R in $(uniq_words "$REGION" "$SRC_REGION"); do facts_stacks "$R"; facts_params "$R"; done \
                        | "${PYTHON:-python3}" -I bin/lib/checklist.py gates "$REGION" "$SRC_REGION") \
    || warn "deployment settings: bin/lib/checklist.py gave no result"
else
  skip "Deployment settings: needs python3 to read the settings"
fi

finish

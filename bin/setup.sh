#!/bin/bash
# =============================================================================
# setup.sh — checks the first-time setup feature by feature and prints the next steps (setup, the UI's Checks page)
#
# Read-only, and it reads no secret value: the check Lambda tests the tokens and the network, else only each secret's
# version count is read. bin/lib/checklist.py makes the decisions and the text from the facts on its stdin.
#
# env: REGION (the GPU stacks) / SRC_REGION (the data lake, default REGION)
# Exit codes: bin/lib/checks.sh (0 = no FAIL / 10 = all SKIP / 4 = a FAIL / 2 = a precondition is missing)
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
# shellcheck source=bin/lib/checks.sh
. bin/lib/checks.sh
. bin/lib/gpu_types.sh

[ $# -eq 0 ] || { echo "usage: bin/setup.sh   (env: REGION, SRC_REGION)" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || precondition "python3 not found (bin/lib/checklist.py reads the results)"
resolve_regions
require_aws
export REGION SRC_REGION

FACTS=$(mktemp "${TMPDIR:-/tmp}/pai-setup.XXXXXX")
trap 'rm -f "$FACTS"' EXIT
fact() { local IFS=$'\t'; printf '%s\n' "$*" >> "$FACTS"; }
listed() { grep -q "^stack"$'\t'"$1"$'\t'"$2"$'\t' "$FACTS"; }   # <region> <stack>: the stack is in list-stacks

# 1 if there is an object, 0 if none, and no fact if the list fails (unread).
s3_object() {   # <gpu|lake> <region> <bucket> <prefix> [<--query>]
  local k
  k=$(aws s3api list-objects-v2 --region "$2" --bucket "$3" --prefix "$4" --max-items 1000 \
        --query "${5:-Contents[0].Key}" --output text 2>/dev/null) || return 0
  case "$k" in ''|None) fact object "$1" "$4" 0 ;; *) fact object "$1" "$4" 1 ;; esac
}
s3_keys() {   # <region> <bucket> <prefix>: one key per line; exit code 1 if the list fails
  local out
  out=$(aws s3api list-objects-v2 --region "$1" --bucket "$2" --prefix "$3" --query 'Contents[].Key' --output text \
    2>/dev/null) || return 1
  [ "$out" = None ] || tr '\t' '\n' <<<"$out"
}
quota_value() {   # <code>
  aws service-quotas get-service-quota --region "$REGION" --service-code ec2 --quota-code "$1" \
    --query 'Quota.Value' --output text 2>/dev/null
}
# CDK creates one version with a random value; secrets set adds one with the real key (as bin/preflight.sh).
secret_state() {   # <secret-id> [<region>, default REGION]
  local nv
  [ -n "$1" ] && [ "$1" != None ] || { echo missing; return; }
  nv=$(aws secretsmanager list-secret-version-ids --region "${2:-$REGION}" --secret-id "$1" --include-deprecated \
    --query 'length(Versions)' --output text 2>/dev/null)
  case "$nv" in ''|None|*[!0-9]*) echo unknown ;; *) if [ "$nv" -ge 2 ]; then echo set; else echo placeholder; fi ;; esac
}

for R in $(uniq_words "$REGION" "$SRC_REGION"); do
  facts_stacks "$R" >> "$FACTS"
  facts_params "$R" >> "$FACTS"
done
for Q in L-DB2E81BA L-3819A6DF; do fact quota "$Q" "$(quota_value "$Q")"; done
MISSING=$(gpu_types_missing "$SRC_REGION" "$REGION") || fact gputypes unread
while IFS=$'\t' read -r S R T; do [ -z "$S" ] || fact gputypes "$S" "$R" "$T"; done <<<"$MISSING"
for T in node session-manager-plugin; do
  if command -v "$T" >/dev/null 2>&1; then fact local "$T" 1; else fact local "$T" 0; fi
done

# The index fact: 1 when a search embed built the live index of the checkout's pins, 0 when none did, absent when a
# read fails.
if listed "$SRC_REGION" PhysicalAiAutoDataLake; then
  LAKE=$(stack_output "$SRC_REGION" PhysicalAiAutoDataLake DataLakeBucket)
  if [ -n "$LAKE" ] && [ "$LAKE" != None ]; then
    s3_object lake "$SRC_REGION" "$LAKE" clips/
    "${PYTHON:-python3}" -I bin/lib/search_index.py built "$LAKE" "$SRC_REGION" >/dev/null 2>&1
    case $? in 0) fact object lake runs/stage=search/ 1 ;; 3) fact object lake runs/stage=search/ 0 ;; esac
    while read -r K; do [ -z "$K" ] || fact object lake "$K" 1; done \
      < <(s3_keys "$SRC_REGION" "$LAKE" models/anonymise/egoblur-gen2/)
  fi
fi
# The data-lake fill (docs/design/cache-fill.md D12). The net check below does not read LakeHfToken, so its version count is read here.
CAPTION_JD=""
listed "$SRC_REGION" PhysicalAiAutoIngest \
  && CAPTION_JD=$(stack_resource "$SRC_REGION" PhysicalAiAutoIngest CaptionJobDef AWS::Batch::JobDefinition)
facts_lake_fill "$SRC_REGION" "${LAKE:-}" "$CAPTION_JD" >> "$FACTS"
if listed "$SRC_REGION" PhysicalAiAutoLakeCacheFill; then
  LAKE_HF=$(stack_resource "$SRC_REGION" PhysicalAiAutoLakeCacheFill LakeHfToken AWS::SecretsManager::Secret)
  case "$LAKE_HF" in
    "") fact secret lake-hf unknown ;;   # describe-stack-resources failed
    *) fact secret lake-hf "$(secret_state "$LAKE_HF" "$SRC_REGION")" ;;
  esac
fi
if listed "$REGION" PhysicalAiAutoArtifacts; then
  GPU=$(stack_output "$REGION" PhysicalAiAutoArtifacts ArtifactsBucket)
  if [ -n "$GPU" ] && [ "$GPU" != None ]; then
    s3_object gpu "$REGION" "$GPU" clips/
    if MARKERS=$(s3_keys "$REGION" "$GPU" cache-fill/markers/); then
      fact object gpu cache-fill/markers/ 1
      while read -r K; do [ -z "$K" ] || fact marker "${K##*/}"; done <<<"$MARKERS"
    fi
  fi
fi

# Unless net_check.sh exits 0 or 3, read the secrets' version counts: when it is missing or has no check Lambda (5),
# and after a network FAIL (4), for a key that no token FAIL line names.
NET_RC=""
if [ -f bin/lib/net_check.sh ]; then
  NET_OUT=$(bash bin/lib/net_check.sh 2>&1)
  NET_RC=$?
  fact net "$NET_RC"
  while IFS= read -r L; do fact netline "$L"; done <<<"$NET_OUT"
fi
case "$NET_RC" in
  0|3) ;;
  *)
    if listed "$REGION" PhysicalAiAutoBase; then
      fact secret ngc "$(secret_state "$(stack_resource "$REGION" PhysicalAiAutoBase NgcApiKey AWS::SecretsManager::Secret)")"
      fact secret hf "$(secret_state "$(stack_resource "$REGION" PhysicalAiAutoBase HfToken AWS::SecretsManager::Secret)")"
    fi ;;
esac

checklist_lines < <("${PYTHON:-python3}" -I bin/lib/checklist.py checklist "$REGION" "$SRC_REGION" < "$FACTS") \
  || fail "setup: bin/lib/checklist.py gave no result"
# A WARN when a Flywheel component's live version is not approved
flywheel_check "$REGION" "${GPU:-}"
finish

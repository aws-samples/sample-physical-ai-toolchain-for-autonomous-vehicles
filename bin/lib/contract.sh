# shellcheck shell=bash
# =============================================================================
# contract.sh — read the SSM parameter contract /pai-auto/<component>/<key> (stacks/ssm_contract.py).
# tests/test_ssm_contract.py checks that each key that a script reads is published.
#
#   . bin/lib/contract.sh
#   BUCKET=$(pai_get artifacts bucket)
#   bash bin/lib/contract.sh get|find <component> <key>
#
# PAI_REGION=<region> overrides AWS_REGION / AWS_DEFAULT_REGION, which the caller exports. String values only (no
# --with-decryption): secret values are never in this contract.
# =============================================================================

. "$(dirname "${BASH_SOURCE[0]}")/region.sh"

# The keys of the desktop's SecureString secrets /pai-auto/desktop/<instance-id>/<key>, for the operator only. Must
# match stacks/ssm_contract.py DESKTOP_SECRET_KEYS and scripts/desktop/lib.sh (tests/test_desktop_auth.py).
# pragma: allowlist nextline secret  the key names of the parameters, not their values
PAI_DESKTOP_SECRET_KEYS="dcv-token password cvat-password"

_pai_aws() { aws ${PAI_REGION:+--region "$PAI_REGION"} "$@"; }

_pai_ok() { [ -n "$1" ] && [ "$1" != None ]; }

# "<type> <status> <physical ID>" of each resource, from every page. The one list-stack-resources call of bin/:
# describe-stack-resources returns only the first 100, and PhysicalAiAutoBase with 4 or more AZs has more.
# --output text applies --query to each page, so a |[0] would print None for each page without a match.
pai_stack_resources() {   # <stack>
  _pai_aws cloudformation list-stack-resources --stack-name "$1" \
    --query "StackResourceSummaries[].[ResourceType,ResourceStatus,PhysicalResourceId]" --output text
}

# The ID of the stack's own VPC (only the network stack owns one), or nothing.
pai_stack_vpc() {   # <stack>
  local out
  out=$(pai_stack_resources "$1") || return
  awk '$1 == "AWS::EC2::VPC" && NF >= 3 && $3 != "None" { print $3; exit }' <<<"$out"
}

pai_get() {   # <component> <key>
  local v rc err
  [ $# -eq 2 ] || { echo "pai_get: <component> <key> only (got: $*)" >&2; return 2; }
  err=$(mktemp "${TMPDIR:-/tmp}/pai-get.XXXXXX") || return 2
  v=$(_pai_aws ssm get-parameter --name "/pai-auto/$1/$2" --query Parameter.Value --output text 2>"$err"); rc=$?
  # ParameterNotFound returns 1 silently: the caller names the stack. Any other error prints one line of its text,
  # never a value.
  if [ $rc -ne 0 ] && ! grep -q ParameterNotFound "$err"; then
    echo "warning: SSM /pai-auto/$1/$2: $(tr '\n' ' ' < "$err" | cut -c1-200)" >&2
  fi
  rm -f "$err"
  if [ $rc -ne 0 ] || ! _pai_ok "$v"; then return 1; fi
  printf '%s\n' "$v"
}

# The caller's error line when the data lake bucket cannot be read
pai_lake_missing() {   # <region>
  echo "the data lake bucket (SSM /pai-auto/datalake/bucket) could not be read in ${1:-the default region}: PhysicalAiAutoDataLake is not deployed there, or AWS was not reached (the warning above)"
}

# A key of an optional stack: 0 and the value, 1 if not found, or 2 on any other error, so that the caller does not
# take it for a missing key.
pai_find() {   # <component> <key>
  local v rc err
  err=$(mktemp "${TMPDIR:-/tmp}/pai-find.XXXXXX") || return 2
  v=$(_pai_aws ssm get-parameter --name "/pai-auto/$1/$2" --query Parameter.Value --output text 2>"$err"); rc=$?
  if [ $rc -eq 0 ] && _pai_ok "$v"; then rm -f "$err"; printf '%s\n' "$v"; return 0; fi
  if [ $rc -eq 0 ] || grep -q ParameterNotFound "$err"; then rm -f "$err"; return 1; fi
  echo "SSM /pai-auto/$1/$2: $(tr '\n' ' ' < "$err" | cut -c1-200)" >&2
  rm -f "$err"
  return 2
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  case "${1:-}" in
    get) shift; [ $# -eq 2 ] || { echo "usage: contract.sh get <component> <key>" >&2; exit 2; }
         pai_get "$@" ;;
    find) shift; [ $# -eq 2 ] || { echo "usage: contract.sh find <component> <key>" >&2; exit 2; }
          pai_find "$@" ;;
    *) echo "usage: contract.sh get|find <component> <key>" >&2
       exit 2 ;;
  esac
fi

# shellcheck shell=bash
# =============================================================================
# net_check.sh — run the check of the GPU subnets (the PreflightCheck Lambda of PhysicalAiAutoBase) and print its
# lines in the form of bin/lib/checks.sh
#
#   . bin/lib/checks.sh; . bin/lib/net_check.sh; pai_net_check <region> [<repo>,…]
#   bash bin/lib/net_check.sh [--repos <org/name>,…] [<region>]        # alone: no summary line
#
# --repos checks only those Hugging Face repositories, with the same rules as the runners. A licence that the token
# has not accepted is a FAIL, also for an "only" repository. It checks the HF token and the network, not the NGC key.
# Return value (exit code when run alone): 0 = no FAIL / 3 = a secret, token or licence FAIL / 4 = a network FAIL
#   (it wins over 3) / 5 = the check could not run, or a repository name is not valid
# lambda invoke is the only call that is not a describe / list / get: the function reads HfToken and NgcApiKey and
# writes nothing in AWS. Its name comes from the stack output, not get-parameter (tests/test_scripts.py).
# =============================================================================

_PAI_NET_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
. "$_PAI_NET_ROOT/bin/lib/cli.sh"
PAI_NET_TITLE="In-account check from the GPU subnets"
PAI_NET_WHAT="network, Hugging Face token and NGC key"

pai_net_check() {   # <region> [<org/name>,…]
  local r="$1" repos="${2:-}" what="$PAI_NET_WHAT" fn st vpc sg out pl err level msg x json="" n=0 net=0 cred=0 other=0 cli
  local -a _pai_repos
  if [ -n "$repos" ]; then
    what="network, Hugging Face token and the licences of ${repos//,/, }"
    IFS=, read -r -a _pai_repos <<<"$repos"
    for x in "${_pai_repos[@]}"; do
      [[ "$x" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] \
        || { section "$PAI_NET_TITLE: $what"; fail "in-account check: --repos: '$x' is not org/name"; return 5; }
      json="$json${json:+, }\"$x\""
    done
  fi
  fn=$(stack_output "$r" PhysicalAiAutoBase PreflightCheckFunctionName | grep -v None)
  if [ -z "$fn" ]; then
    section "$PAI_NET_TITLE: $what"
    case "$(stack_status "$r" PhysicalAiAutoBase)" in
      NONE) skip "in-account check: PhysicalAiAutoBase not deployed in $r (the check runs in its GPU subnets)" ;;
      ERROR) skip "in-account check: describe-stacks of PhysicalAiAutoBase ($r) failed (permissions or region?)" ;;
      *) skip "in-account check: PhysicalAiAutoBase in $r has no PreflightCheck function yet (deploy PhysicalAiAutoBase again)" ;;
    esac
    return 5
  fi
  read -r st vpc sg < <(aws lambda get-function-configuration --region "$r" --function-name "$fn" \
    --query '[State,VpcConfig.VpcId,VpcConfig.SecurityGroupIds[0]]' --output text 2>/dev/null)
  section "$PAI_NET_TITLE (${vpc:-?}, ${sg:-?}): $what"
  out=$(mktemp "${TMPDIR:-/tmp}/pai-net-check.XXXXXX") || return 5
  pl=$(mktemp "${TMPDIR:-/tmp}/pai-net-check-in.XXXXXX") || { rm -f "$out"; return 5; }
  if [ -n "$json" ]; then printf '{"repos": [%s]}' "$json" > "$pl"; else printf '{}' > "$pl"; fi
  if ! err=$(aws lambda invoke --region "$r" --function-name "$fn" --cli-read-timeout 90 --payload "fileb://$pl" "$out" \
             2>&1 >/dev/null); then
    rm -f "$out" "$pl"
    if [ -n "$st" ] && [ "$st" != Active ]; then
      warn "in-account check: $fn is $st (Lambda makes its network interface after a deploy and after 14 idle days): run it again in a few minutes"
    else
      fail "in-account check: invoking $fn failed ($(tail -n 1 <<<"$err" | cut -c1-200))"
    fi
    return 5
  fi
  rm -f "$pl"
  if ! command -v python3 >/dev/null 2>&1; then
    rm -f "$out"
    warn "in-account check: python3 not found (it reads the function's answer)"
    return 5
  fi
  # The Lambda does not know the CLI's name: add it to the command words in `…`.
  cli=$(pai_cli | sed 's/[&/\]/\\&/g')
  while IFS=$'\t' read -r level msg; do
    msg=$(printf '%s' "$msg" | sed "s/\`\([a-z][^\`]*\)\`/$cli \1/g")
    n=$((n + 1))
    case "$level" in
      PASS) pass "$msg" ;; WARN) warn "$msg" ;; SKIP) skip "$msg" ;;
      STEP) printf '        %s\n' "$msg" ;;
      FAIL) fail "$msg"
            case "$msg" in   # a timeout is 5: the check did not finish
              *"did not finish within the function's timeout"*) other=1 ;;
              network:*) net=1 ;; secret:*|token:*|licence:*) cred=1 ;; *) other=1 ;;
            esac ;;
    esac
  done < <("${PYTHON:-python3}" -I "$_PAI_NET_ROOT/containers/preflight_check/handler.py" preflight "$out")
  rm -f "$out"
  [ "$n" -gt 0 ] || { fail "in-account check: containers/preflight_check/handler.py gave no result"; return 5; }
  [ "$net" = 1 ] && return 4
  [ "$cred" = 1 ] && return 3
  [ "$other" = 1 ] && return 5
  return 0
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  set -uo pipefail
  # shellcheck source=bin/lib/checks.sh
  . "$(dirname "${BASH_SOURCE[0]}")/checks.sh"
  REPOS=""
  if [ "${1:-}" = --repos ]; then
    [ -n "${2:-}" ] || { echo "usage: bash bin/lib/net_check.sh [--repos <org/name>,…] [<region>]" >&2; exit 1; }
    REPOS="$2"; shift 2
  fi
  [ $# -le 1 ] || { echo "usage: bash bin/lib/net_check.sh [--repos <org/name>,…] [<region>]" >&2; exit 1; }
  command -v aws >/dev/null 2>&1 || { echo "net_check: aws CLI not found" >&2; exit 5; }
  R=${1:-$(pai_region)}
  [ -n "$R" ] || { echo "net_check: no region (set REGION=... or AWS_REGION)" >&2; exit 5; }
  pai_net_check "$R" "$REPOS"
  exit $?
fi

# shellcheck shell=bash
# =============================================================================
# secrets.sh — checks the HF token, the NGC key and the network before a billed launch (source it after contract.sh)
#
# pai_launch_check runs bin/lib/net_check.sh (its Lambda tests the tokens and the routes of the GPU subnets), then
# bin/lib/checklist.py launch decides:
# - A needed token that is not accepted stops the launch (exit 3, or a FAIL token: / secret: line with exit 4).
# - With exit 4, no route to huggingface.co, its CDN or nvcr.io stops the launch. Other FAIL lines and the licence
#   lines are WARNINGs.
# - net_check.sh --repos checks the HF_REPOS of a stage and each
#   org/name with the runner's rules. A licence that is not accepted stops the launch. A repository that only some
#   inputs read gives only a WARNING if that input is not set.
# - nonet is for work outside the VPC (CodeBuild): a network result does not stop it, a token FAIL does.
# - Without a net_check result, the version count decides: CDK creates the secret with one version, secrets set adds
#   one. The CDK placeholder stops the launch.
# The launchers do not call it with DRY_RUN=1. bin/cache_fill.py also reads pai_secret_state.
# =============================================================================
_PAI_SECRETS_LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

pai_secret_state() {   # <region> <secret-arn> -> set / placeholder / unknown (version count only, no value)
  local nv
  [ -n "$2" ] && [ "$2" != None ] || { echo unknown; return; }
  nv=$(aws secretsmanager list-secret-version-ids --region "$1" --secret-id "$2" --include-deprecated \
    --query 'length(Versions)' --output text 2>/dev/null)
  case "$nv" in
    ''|None|*[!0-9]*) echo unknown ;;
    *) if [ "$nv" -ge 2 ]; then echo set; else echo placeholder; fi ;;
  esac
}

pai_launch_check() {   # <what> <hf|ngc|stage|org/name,…> [nonet]
  local what="$1" spec="$2" network=1 region facts out rc="" k arn plan repos plain
  [ "${3:-}" = nonet ] && network=0
  region="${PAI_REGION:-${AWS_REGION:-${AWS_DEFAULT_REGION:-}}}"
  plan=$("${PYTHON:-python3}" -I "$_PAI_SECRETS_LIB/checklist.py" launch-plan "$spec") || return 1
  IFS=$'\t' read -r repos plain <<<"$plan"
  facts=""
  if [ -f "$_PAI_SECRETS_LIB/net_check.sh" ]; then
    # As setup calls it: from the repository root, with REGION. The rc of the last call decides if the version count
    # is needed.
    if [ "$repos" != - ]; then
      out=$(cd "$_PAI_SECRETS_LIB/../.." && REGION="$region" bash bin/lib/net_check.sh --repos "$repos" 2>&1); rc=$?
      facts="repos	$rc
$(printf '%s\n' "$out" | sed 's/^/reposline	/')"
    fi
    if [ "$plain" = 1 ]; then
      out=$(cd "$_PAI_SECRETS_LIB/../.." && REGION="$region" bash bin/lib/net_check.sh 2>&1); rc=$?
      facts="$facts
net	$rc
$(printf '%s\n' "$out" | sed 's/^/netline	/')"
    fi
  fi
  case "$rc" in
    0|3) ;;
    *) # Both keys (checklist.py picks). Also for exit 4: it covers a key that no token FAIL line names.
      for k in hf ngc; do
        arn=""
        case "$k" in
          hf) arn=$(pai_get base hf-secret-arn 2>/dev/null) ;;
          ngc) arn=$(pai_get base ngc-secret-arn 2>/dev/null) ;;
        esac
        facts="$facts
secret	$k	$(pai_secret_state "$region" "$arn")"
      done ;;
  esac
  printf '%s\n' "$facts" | "${PYTHON:-python3}" -I "$_PAI_SECRETS_LIB/checklist.py" launch "$region" "$spec" "$network" "$what"
}

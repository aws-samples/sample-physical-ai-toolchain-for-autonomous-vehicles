# shellcheck shell=bash
# =============================================================================
# cdk.sh — the pinned CDK CLI for bin/deploy.sh and bin/teardown.sh
#
#   . bin/lib/cdk.sh
#   pai_cdk_check || exit 1   # before the first npx cdk
#
# npm_config_yes=false (npx --no) stops npx cdk when the checkout has no CDK CLI. Without it, npx downloads the
# newest "cdk" package and runs it with the operator's credentials.
# =============================================================================
export npm_config_yes=false
_PAI_CDK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # a cd after the source reads the same files

pai_cdk_check() {
  local want have
  want=$(cd "$_PAI_CDK_ROOT" && "${PYTHON:-python3}" -I stacks/pins.py pins.env \
         | sed -n "s/^PIN_CDK_CLI_VERSION='\([0-9][0-9.]*\)'\$/\1/p")
  [ -n "$want" ] || { echo "ERROR: cannot read PIN_CDK_CLI_VERSION (${PYTHON:-python3} -I stacks/pins.py pins.env needs Python 3.11 or newer)" >&2; return 1; }
  have=$(cd "$_PAI_CDK_ROOT" && npx cdk --version 2>/dev/null | grep -m1 -oE '^[0-9]+\.[0-9]+\.[0-9]+')
  [ "$have" = "$want" ] && return 0
  echo "ERROR: the CDK CLI is ${have:-missing}, not the pinned $want (pins/npm/package.json): run make bootstrap, which installs it into node_modules/ of the checkout" >&2
  return 1
}

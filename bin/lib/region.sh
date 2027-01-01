# shellcheck shell=bash
# =============================================================================
# region.sh — the default region of bin/*.sh (the read-only bin/lib/checks.sh sources it)
#
#   . bin/lib/region.sh
#   REGION=$(pai_region)   # REGION > AWS_REGION > AWS_DEFAULT_REGION > the CLI profile (empty if none)
#
# No side effects: aws configure get reads the local configuration, not an AWS API.
# =============================================================================

pai_region() { echo "${REGION:-${AWS_REGION:-${AWS_DEFAULT_REGION:-$(aws configure get region 2>/dev/null)}}}"; }

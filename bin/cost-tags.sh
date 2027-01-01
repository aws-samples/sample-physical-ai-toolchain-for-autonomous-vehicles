#!/bin/bash
# =============================================================================
# cost-tags.sh — print the Billing state of the cost allocation tags (RUNTIME_KEYS in stacks/cost_tags.py), read only
#
#   bin/cost-tags.sh            # aws ce list-cost-allocation-tags (a read)
#   infra cost-tags
#
# Activation is infrastructure, so CDK does it (only CDK changes infrastructure: docs/infra-ownership.md):
#   set [ops] activate_cost_tags = true in pai.toml, then: pai infra deploy PhysicalAiAutoOps
#   (in an organisation, in the management (payer) account)
# A key shows in the list only after a resource has it (up to 24 hours).
# To activate a key that shows later, set another [ops] cost_tags_run value in pai.toml and deploy again.
# Cost reports count only the costs after a tag is active (docs/cost-model.md#cost-allocation-tags).
# It also shows RunLabel (LABEL_KEY in stacks/cost_tags.py), the --run-tag label of a run. That activation
# does not cover it, so its state does not change the exit code.
# Exit codes: 0 = all keys Active  1 = bad argument  3 = API failure  4 = a key is not active or has not shown yet
# =============================================================================
set -uo pipefail
. "$(dirname "$0")/lib/cli.sh"

# The order of RUNTIME_KEYS in stacks/cost_tags.py (tests/test_cost_tags.py).
KEYS=(Project Application Environment CostCenter Component Stage RunId)
LABEL_KEY=RunLabel
usage() { sed -n '2,/^# Exit codes/p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
case "${1:-}" in
  "") ;;
  -h|--help) usage 0 ;;
  --execute) echo "ERROR: PhysicalAiAutoOps activates the tags: set [ops] activate_cost_tags = true in pai.toml, then $(pai_cli) infra deploy PhysicalAiAutoOps" >&2; exit 1 ;;
  *) echo "unknown option: $1" >&2; usage 1 ;;
esac

# The Cost Explorer API is global (its endpoint is in us-east-1).
OUT=$(aws ce list-cost-allocation-tags --region us-east-1 --tag-keys "${KEYS[@]}" "$LABEL_KEY" \
  --query "CostAllocationTags[].[TagKey,Type,Status]" --output text 2>&1) || { echo "ERROR: $OUT" >&2; exit 3; }
[ -n "$OUT" ] && [ "$OUT" != None ] && echo "$OUT"
rc=0
for k in "${KEYS[@]}"; do
  st=$(awk -v k="$k" '$1 == k { print $3 }' <<< "$OUT")
  case "$st" in
    Active) ;;
    "") echo "  $k: not seen on a resource yet (up to 24 h after the first tagged resource)"; rc=4 ;;
    *) echo "  $k: $st"; rc=4 ;;
  esac
done
st=$(awk -v k="$LABEL_KEY" '$1 == k { print $3 }' <<< "$OUT")
case "$st" in
  Active) ;;
  "") echo "  $LABEL_KEY: not seen on a resource yet (only a run with --run-tag has it)" ;;
  *) echo "  $LABEL_KEY: $st (optional; [ops] activate_cost_tags does not cover it: activate it in the Billing console to group runs by label)" ;;
esac
[ $rc -eq 0 ] && echo "all ${#KEYS[@]} keys active" \
  || echo "activate with: set [ops] activate_cost_tags = true in pai.toml (to run it again: a new [ops] cost_tags_run value), then $(pai_cli) infra deploy PhysicalAiAutoOps"
exit $rc

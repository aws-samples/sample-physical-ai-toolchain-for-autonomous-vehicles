# shellcheck shell=bash
# =============================================================================
# cost-tags.sh — cost allocation tags of the resources made outside CloudFormation (instances, volumes, Spot requests,
# AMIs, snapshots). The keys are stacks/cost_tags.py RUNTIME_KEYS (docs/cost-model.md).
#
#   . bin/lib/cost-tags.sh
#   pai_run_tag <prefix>   -> RUN_TAG (the RunId value, default <prefix>-<UTC time>)
#   pai_run_label          -> RUN_LABEL (RUN_TAG as a label, when RunId is the run ID; may be empty)
#     Both exit 1 if RUN_TAG has a wrong format.
#   pai_cost_tags <project> <stage> <component> <run-id> [<launch-template-id>] [<label>]
#     -> PAI_TAGS (the content of Tags=[…]), PAI_TAG_ARGS (--tag-specifications of the instance and volume) and
#        PAI_SPOT_TAG_SPEC (for a Spot launch only). A label adds RunLabel next to RunId.
#
# Environment and CostCenter: PAI_ENVIRONMENT / PAI_COST_CENTER, else the SSM contract, else the launch template's
# tags (a deploy older than the contract), else the defaults. It reads only with ssm:GetParameter and
# ec2:DescribeLaunchTemplates.
# =============================================================================

PAI_PROJECT=pai-auto   # as stacks/constants.py PAI_PROJECT
PAI_APPLICATION=sample-physical-ai-autonomous-vehicle-toolchain
declare -F pai_get >/dev/null || . "$(dirname "${BASH_SOURCE[0]}")/contract.sh"
_PAI_TAG_VALUE='^[A-Za-z0-9._:/+@=-]{1,128}$'   # stacks/cost_tags.py VALUE_RE (the value goes into shorthand)

pai_run_tag() {   # <prefix>
  RUN_TAG="${RUN_TAG:-$1-$(date -u +%Y%m%dT%H%M%SZ)}"
  [[ "$RUN_TAG" =~ $_PAI_TAG_VALUE ]] \
    || { echo "ERROR: RUN_TAG must be 1-128 chars of [A-Za-z0-9._:/+@=-]" >&2; exit 1; }
}

pai_run_label() {
  RUN_LABEL="${RUN_TAG:-}"
  [ -z "$RUN_LABEL" ] || [[ "$RUN_LABEL" =~ $_PAI_TAG_VALUE ]] \
    || { echo "ERROR: RUN_TAG must be 1-128 chars of [A-Za-z0-9._:/+@=-]" >&2; exit 1; }
}

pai_cost_tags() {
  local project="$1" stage="$2" component="$3" run_id="$4" lt="${5:-}" label="${6:-}"
  local env="${PAI_ENVIRONMENT:-}" cc="${PAI_COST_CENTER:-}" lt_tags="" kv
  [ -n "$env" ] || env=$(pai_get base environment 2>/dev/null) || env=""
  [ -n "$cc" ] || cc=$(pai_get base cost-center 2>/dev/null) || cc=""
  if [ -n "$lt" ] && { [ -z "$env" ] || [ -z "$cc" ]; }; then
    lt_tags=$(aws ${PAI_REGION:+--region "$PAI_REGION"} ec2 describe-launch-templates --launch-template-ids "$lt" \
      --query 'LaunchTemplates[0].Tags[?Key==`Environment` || Key==`CostCenter`].[Key,Value]' \
      --output text 2>/dev/null) || lt_tags=""
    [ -n "$env" ] || env=$(awk '$1 == "Environment" {print $2}' <<<"$lt_tags")
    [ -n "$cc" ] || cc=$(awk '$1 == "CostCenter" {print $2}' <<<"$lt_tags")
  fi
  env="${env:-default}"; cc="${cc:-unassigned}"
  PAI_TAGS=""
  for kv in "Project=$project" "Application=$PAI_APPLICATION" "Environment=$env" "CostCenter=$cc" \
            "Component=$component" "Stage=$stage" "RunId=$run_id" ${label:+"RunLabel=$label"}; do
    [[ "${kv#*=}" =~ $_PAI_TAG_VALUE ]] || { echo "cost tag ${kv%%=*}=${kv#*=}: 1-128 chars of [A-Za-z0-9._:/+@=-]" >&2; return 1; }
    PAI_TAGS+="${PAI_TAGS:+,}{Key=${kv%%=*},Value=${kv#*=}}"
  done
  PAI_TAG_ARGS=(--tag-specifications "ResourceType=instance,Tags=[$PAI_TAGS]" "ResourceType=volume,Tags=[$PAI_TAGS]")
  PAI_SPOT_TAG_SPEC="ResourceType=spot-instances-request,Tags=[$PAI_TAGS]"
  echo "tags: Project=$project Application=$PAI_APPLICATION Environment=$env CostCenter=$cc Component=$component Stage=$stage RunId=$run_id${label:+ RunLabel=$label}"
}

pai_tag_spec() {   # <resource-type> [Key=Value …]  (call it after pai_cost_tags)
  local rtype="$1" tags="$PAI_TAGS" kv; shift
  for kv in "$@"; do
    [[ "${kv#*=}" =~ $_PAI_TAG_VALUE ]] || { echo "tag ${kv%%=*}: 1-128 chars of [A-Za-z0-9._:/+@=-]" >&2; return 1; }
    tags+=",{Key=${kv%%=*},Value=${kv#*=}}"
  done
  printf 'ResourceType=%s,Tags=[%s]\n' "$rtype" "$tags"
}

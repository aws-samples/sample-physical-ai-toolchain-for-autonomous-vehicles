# shellcheck shell=bash
# gpu_types.sh — the GPU instance types that the deploy needs and a region does not offer (source it). AWS Batch refuses
# a compute environment with a type that its region does not offer, and the stack then rolls back.

# gpu_types_missing <data-lake region> <GPU region>[,…] [<context key>=<value> …]
#   One line for each stack and region with a type that is not offered: <stack> <region> <type, type>, tab-separated.
#   Return 1: a list could not be read. GPU_TYPES_ONLY: a function that says if a stack in a region counts (<stack>
#   <region>); default: each stack of the settings.
gpu_types_missing() {
  local lake="$1" gpus="$2" rows stack side types region have t miss rc=0
  shift 2
  rows=$("${PYTHON:-python3}" -I bin/lib/checklist.py gpu-types "$@") || return 1
  while IFS=$'\t' read -r stack side types; do
    [ -n "$stack" ] || continue
    [ "$side" = lake ] && region="$lake" || region="${gpus//,/ }"
    for region in $region; do
      [ -z "${GPU_TYPES_ONLY:-}" ] || "$GPU_TYPES_ONLY" "$stack" "$region" || continue
      have=$(aws ec2 describe-instance-type-offerings --region "$region" --filters "Name=instance-type,Values=$types" \
               --query 'InstanceTypeOfferings[].InstanceType' --output text 2>/dev/null </dev/null) || { rc=1; continue; }
      have=" $(tr '\t\n' '  ' <<<"$have") "; miss=""
      for t in ${types//,/ }; do
        case "$have" in *" $t "*) ;; *) miss="$miss${miss:+, }$t" ;; esac
      done
      [ -z "$miss" ] || printf '%s\t%s\t%s\n' "$stack" "$region" "$miss"
    done
  done <<<"$rows"
  return $rc
}

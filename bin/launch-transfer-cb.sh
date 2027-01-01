#!/bin/bash
# =============================================================================
# launch-transfer-cb.sh — launch Stage 5 into a Capacity Blocks for ML reservation (surer than the capacity hunt)
#
# Usage:
#   1) Find an offering in a GPU region with PhysicalAiAutoBase and PhysicalAiAutoTransfer:
#      aws ec2 describe-capacity-block-offerings --region <gpu-region> \
#        --instance-type p5.4xlarge --instance-count 1 --capacity-duration-hours 24
#   2) Buy it by hand (the purchase bills). The script never buys:
#      aws ec2 purchase-capacity-block --region <gpu-region> \
#        --capacity-block-offering-id <cb-...> --instance-platform "Linux/UNIX"
#   3) At or after the start time, launch with this script:
#      ./bin/launch-transfer-cb.sh <cr-reservation-id> <region> [<subnet-id>]
#      The subnet must be a PhysicalAiAutoBase private subnet in the reservation's AZ (the default: the first).
#
# Notes:
#   - A Capacity Block launch needs --instance-market-options MarketType=capacity-block, else InvalidParameterValue.
#   - Before the reservation's start time, the dry run fails with "not active".
#   - The run's records go into the data lake of SRC_REGION before the launch. The user data reads the run ID from the
#     RunId tag (RUN_ID_FROM_TAG of stacks/launch_template.py).
# =============================================================================
set -uo pipefail
CR="${1:?usage: launch-transfer-cb.sh <cr-id> <region> [<subnet-id>]}"
REGION="${2:?region}"
SUBNET="${3:-}"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"
die() { echo "ERROR: $*" >&2; exit 1; }

. "$(dirname "$0")/lib/contract.sh"
. "$(dirname "$0")/lib/launch.sh"
LT=$(pai_get transfer launch-template-id) \
  || die "PhysicalAiAutoTransfer not deployed in $REGION (the GPU regions are [global] gpu_regions in pai.toml; docs/multi-region.md)"
VPC=$(pai_get base vpc-id) || die "PhysicalAiAutoBase VPC not found in $REGION"
BUCKET=$(pai_get artifacts bucket) || die "PhysicalAiAutoArtifacts not found in $REGION"

read -r CR_AZ CR_TYPE <<< "$(aws ec2 describe-capacity-reservations --capacity-reservation-ids "$CR" \
  --query 'CapacityReservations[0].[AvailabilityZone,InstanceType]' --output text 2>/dev/null)"
[ -n "${CR_AZ:-}" ] && [ "$CR_AZ" != None ] || die "capacity reservation $CR not found in $REGION"

# Private: no public IP, no IPv6
IDS=$(pai_get base private-subnet-ids) || IDS=""
PRIVATE=$(pai_private_subnets "$VPC" "$IDS" "$CR_AZ" | awk '{print $1}')
[ -n "$PRIVATE" ] || die "no PhysicalAiAutoBase private subnet in $CR_AZ (the reservation's AZ)"
if [ -z "$SUBNET" ]; then
  SUBNET=${PRIVATE%%[[:space:]]*}
else
  case " $(echo $PRIVATE) " in *" $SUBNET "*) ;; *) die "$SUBNET is not a PhysicalAiAutoBase private subnet in $CR_AZ: $PRIVATE" ;; esac
fi

. "$(dirname "$0")/lib/cost-tags.sh"
pai_run_tag transfer-cb
tags() {   # <run ID> -> TS (the tag specifications)
  pai_cost_tags "$PAI_PROJECT" 5 transfer "$1" "" "$RUN_TAG" >/dev/null || exit 1
  TS=("$(pai_tag_spec instance Name=pai-auto-transfer-cb)" "$(pai_tag_spec volume Name=pai-auto-transfer-cb)")
}
catalog() { "${PYTHON:-python3}" -I "$(dirname "$0")/../scripts/run_catalog.py" "$@"; }
RUN=$(catalog new) || die "no run ID: scripts/run_catalog.py new failed"   # the dry run's preview ID
tags "$RUN"
ARGS=(--region "$REGION"
  --launch-template "LaunchTemplateId=$LT,Version=\$Latest"
  --instance-type "${CR_TYPE:-p5.4xlarge}"
  --subnet-id "$SUBNET"
  --instance-market-options MarketType=capacity-block
  --capacity-reservation-specification "CapacityReservationTarget={CapacityReservationId=$CR}")
echo "reservation=$CR az=$CR_AZ type=${CR_TYPE:-p5.4xlarge} subnet=$SUBNET (private) lt=$LT"

echo "[dry-run]"
# A successful dry run exits 254, which fails aws | grep -q under pipefail: check the captured output
DRY=$(aws ec2 run-instances "${ARGS[@]}" --tag-specifications "${TS[@]}" --dry-run 2>&1)
if ! grep -q "DryRunOperation" <<< "$DRY"; then
  echo "dry-run failed — the reservation is not active yet (before its start time) or an option is wrong:"
  tail -2 <<< "$DRY"
  exit 1
fi
# A clock off by more than CLOCK_SKEW_S, or a record that cannot be written, stops here
REG_REGION="${SRC_REGION:-$REGION}"
REG_BUCKET=$(PAI_REGION="$REG_REGION" pai_get datalake bucket) \
  || die "no PhysicalAiAutoDataLake in $REG_REGION (SRC_REGION, the data lake's region): a start needs its register record: nothing launched"
RUN=$(catalog allocate --bucket "$REG_BUCKET" --lake-region "$REG_REGION" --region "$REGION" --job transfer \
  --launcher bin/launch-transfer-cb.sh --command transfer-cb --backend ec2 --require-register --label "$RUN_TAG") \
  || die "no run ID (above): nothing launched"
tags "$RUN"
echo "[launch]"
aws ec2 run-instances "${ARGS[@]}" --tag-specifications "${TS[@]}" --query 'Instances[0].{id:InstanceId,state:State.Name}' --output json \
  || die "run-instances failed (above)"
echo "RUN_ID=$RUN"
# The folder that the template's user data finds too
echo "RUN_URI=s3://$BUCKET/$(. "$(dirname "$0")/../scripts/run_paths.sh" && pai_run_dir artifacts transfer "$RUN")"

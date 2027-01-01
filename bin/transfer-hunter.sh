#!/bin/bash
# =============================================================================
# transfer-hunter.sh — hunt for GPU capacity for Stage 5, Cosmos (Transfer 2.5), in the deployed GPU regions only
#
# Usage:
#   ./bin/transfer-hunter.sh "YYYY-MM-DD HH:MM"   # the deadline, in UTC
#   REGION=<primary GPU region> TYPES="<type> …" ./bin/transfer-hunter.sh "…"
#
# It tries each of TYPES in each private subnet of each GPU region every 5 minutes, to the first hit or the deadline.
# The instance runs Stage 5 from the PhysicalAiAutoTransfer launch template, with the run ID of its RunId tag
# (stacks/launch_template.py RUN_ID_FROM_TAG). GPU_REGIONS="r1 r2" overrides /pai-auto/base/gpu-regions of REGION
# (docs/multi-region.md). It launches only into a PhysicalAiAutoBase private subnet with no public IP, never a
# default VPC. It does not refresh credentials: use some that last to the deadline. A hunt of a whole night can get
# nothing: for a fixed start, use bin/launch-transfer-cb.sh.
# macOS has no flock and bash 3.2: a mkdir lock and indexed arrays.
# =============================================================================
set -uo pipefail
DEADLINE_STR="${1:?usage: transfer-hunter.sh 'YYYY-MM-DD HH:MM' (UTC)}"
D="${HUNTER_DIR:-$HOME/transfer-hunter}"
LOG=$D/hunter.log
STATE=$D/hunter.state
mkdir -p "$D"

# GNU or BSD date. Without a deadline the hunt never ends.
if date -d "2000-01-01" +%s >/dev/null 2>&1; then
  DEADLINE=$(date -u -d "$DEADLINE_STR" +%s 2>/dev/null)
else
  DEADLINE=$(date -j -u -f "%Y-%m-%d %H:%M" "$DEADLINE_STR" +%s 2>/dev/null)
fi
[[ "${DEADLINE:-}" =~ ^[0-9]+$ ]] \
  || { echo "ERROR: deadline '$DEADLINE_STR' is not 'YYYY-MM-DD HH:MM' (UTC)" >&2; exit 1; }

# One hunter at a time. Take the lock of a dead holder.
if ! mkdir "$D/hunter.lockdir" 2>/dev/null; then
  OLDPID=$(cat "$D/hunter.lockdir/pid" 2>/dev/null)
  if [ -n "$OLDPID" ] && kill -0 "$OLDPID" 2>/dev/null; then
    echo "another hunter (pid $OLDPID) holds the lock"; exit 0
  fi
  rm -rf "$D/hunter.lockdir"; mkdir "$D/hunter.lockdir" || exit 0
fi
echo $$ > "$D/hunter.lockdir/pid"
trap 'rm -rf "$D/hunter.lockdir"' EXIT

TYPES="${TYPES:-g7e.2xlarge p5.4xlarge}"
. "$(dirname "$0")/lib/contract.sh"
. "$(dirname "$0")/lib/launch.sh"
# The hunt spans regions, so Environment / CostCenter do not come from the launch template's tags.
. "$(dirname "$0")/lib/cost-tags.sh"
. "$(dirname "$0")/lib/cli.sh"
CLI=$(pai_cli)
pai_run_tag transfer-hunt   # RUN_TAG: the run's label
pai_cost_tags "$PAI_PROJECT" 5 transfer "$RUN_TAG" "" "$RUN_TAG" >/dev/null || exit 1
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
catalog() { "${PYTHON:-python3}" -I "$REPO_DIR/scripts/run_catalog.py" "$@"; }

# --- GPU regions ------------------------------------------------------------------------------------------------
HOME_REGION=$(pai_region)
[ -n "$HOME_REGION" ] || { echo "ERROR: set REGION (a GPU region with PhysicalAiAutoBase)" >&2; exit 1; }
if [ -z "${GPU_REGIONS:-}" ]; then
  GPU_REGIONS=$(PAI_REGION="$HOME_REGION" pai_get base gpu-regions | tr ',' ' ') || GPU_REGIONS=""
  # A PhysicalAiAutoBase without base/gpu-regions in the contract: REGION only
  [ -n "$GPU_REGIONS" ] || GPU_REGIONS="$HOME_REGION"
fi

R_NAME=(); R_LT=(); R_SUBNETS=(); R_BUCKET=()
for R in $GPU_REGIONS; do
  LT=$(PAI_REGION="$R" pai_get transfer launch-template-id) \
    || { echo "WARNING: $R: PhysicalAiAutoTransfer not deployed — skipped ($CLI infra deploy PhysicalAiAutoTransfer…)" >&2; continue; }
  B=$(PAI_REGION="$R" pai_get artifacts bucket) \
    || { echo "WARNING: $R: PhysicalAiAutoArtifacts not found — skipped" >&2; continue; }
  VPC=$(PAI_REGION="$R" pai_get base vpc-id) \
    || { echo "WARNING: $R: PhysicalAiAutoBase VPC not found — skipped" >&2; continue; }
  IDS=$(PAI_REGION="$R" pai_get base private-subnet-ids) || IDS=""
  SUBNETS=$(PAI_REGION="$R" pai_private_subnets "$VPC" "$IDS" | awk '{print $1}' | tr '\n' ' ')
  [ -n "${SUBNETS// /}" ] \
    || { echo "WARNING: $R: no private subnets in $VPC — skipped" >&2; continue; }
  R_NAME+=("$R"); R_LT+=("$LT"); R_SUBNETS+=("$SUBNETS"); R_BUCKET+=("$B")
done
[ ${#R_NAME[@]} -gt 0 ] || { echo "ERROR: no GPU region with PhysicalAiAutoBase + PhysicalAiAutoTransfer ($GPU_REGIONS)" >&2; exit 1; }

# No data lake, no hunt: every start needs its register records. The run ID holds its start time, so a clock off by
# more than CLOCK_SKEW_S (stacks/sfn_runner/stages.py) stops the hunt.
REG_REGION="${SRC_REGION:-$HOME_REGION}"
REG_BUCKET=$(PAI_REGION="$REG_REGION" pai_get datalake bucket) || {
  echo "ERROR: no PhysicalAiAutoDataLake in $REG_REGION (SRC_REGION, the data lake's region): a start needs its register record ($CLI infra deploy PhysicalAiAutoDataLake): no hunt" >&2
  exit 1; }
IFS=$'\t' read -r CLK CLK_MSG < <(catalog clock --bucket "$REG_BUCKET" --region "$REG_REGION" 2>/dev/null)
[ "${CLK:-}" != FAIL ] || { echo "ERROR: $CLK_MSG (no hunt)" >&2; exit 1; }

hit() {   # <type> <region> <instance ID> <artifacts bucket>
  echo "[$(date -u '+%H:%M:%SZ')] HIT attempt#$ATTEMPT $1 $2 -> $3 run $RID" >> "$LOG"
  echo "HIT $3 $1 $2 $RID" > "$STATE"
  # Without its register and status records the runner stops at its claim, before any GPU work.
  catalog allocate --run-id "$RID" --bucket "$REG_BUCKET" --lake-region "$REG_REGION" --region "$2" --job transfer \
    --launcher bin/transfer-hunter.sh --command transfer-hunter --backend ec2 --require-register --label "$RUN_TAG" \
    > /dev/null || {
    echo "ERROR: run $RID has no register record (above): its instance $3 stops at its claim (shutdown -h +2)" >&2
    echo "FAILED $3 $1 $2 $RID" > "$STATE"
    exit 1; }
  echo "RUN_ID=$RID"
  # The template's user data finds the same folder (scripts/run_paths.sh).
  echo "RUN_URI=s3://$4/$(. "$REPO_DIR/scripts/run_paths.sh" && pai_run_dir artifacts transfer "$RID")"
  # NOTIFY=0 turns off the macOS notification (the tests' stub aws also gives a HIT).
  [ "${NOTIFY:-1}" = 1 ] && command -v osascript >/dev/null && osascript -e "display notification \"$1 @ $2 ($3)\" with title \"transfer-hunter\" subtitle \"HIT\"" 2>/dev/null
  exit 0
}

echo "HUNTING" > "$STATE"
echo "[$(date -u '+%H:%M:%SZ')] hunter start (deadline $DEADLINE_STR UTC) regions: ${R_NAME[*]} types: $TYPES" >> "$LOG"
echo "[$(date -u '+%H:%M:%SZ')] note: credentials are not refreshed; if they expire before the deadline," \
  "every try fails with ExpiredToken" >> "$LOG"
ATTEMPT=0
while true; do
  NOW=$(date +%s)
  if [ "$NOW" -ge "$DEADLINE" ]; then
    echo "[$(date -u '+%H:%M:%SZ')] deadline" >> "$LOG"; echo "TIMEOUT" > "$STATE"; exit 1
  fi
  # A new run ID for each sweep keeps its time near the start.
  RID=$(catalog new) || { echo "ERROR: no run ID: scripts/run_catalog.py new failed" >&2; exit 1; }
  pai_cost_tags "$PAI_PROJECT" 5 transfer "$RID" "" "$RUN_TAG" >/dev/null || exit 1
  TS=("$(pai_tag_spec instance Name=pai-auto-transfer-hunt)" "$(pai_tag_spec volume Name=pai-auto-transfer-hunt)")

  # --- Launch with the PhysicalAiAutoTransfer launch template ---
  i=0
  while [ $i -lt ${#R_NAME[@]} ]; do
    R=${R_NAME[$i]}
    for ITYPE in $TYPES; do
      for SN in ${R_SUBNETS[$i]}; do
        ATTEMPT=$((ATTEMPT+1))
        OUT=$(aws ec2 run-instances --region "$R" \
          --launch-template "LaunchTemplateId=${R_LT[$i]},Version=\$Latest" \
          --instance-type "$ITYPE" --subnet-id "$SN" \
          --tag-specifications "${TS[@]}" \
          --query 'Instances[0].InstanceId' --output text 2>&1)
        echo "$OUT" | grep -q "^i-" && hit "$ITYPE" "$R" "$OUT" "${R_BUCKET[$i]}"
      done
    done
    i=$((i+1))
  done

  echo "[$(date -u '+%H:%M:%SZ')] cycle done attempts=$ATTEMPT all ICE" >> "$LOG"
  sleep 300
done

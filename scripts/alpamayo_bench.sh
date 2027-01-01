#!/bin/bash
# =============================================================================
# alpamayo_bench.sh: the job dispatcher that the launch template's user data starts.
#
# The bench comes from the AlpamayoVersion tag, else from SCRIPT of s3://$BUCKET/code/config/alpamayo_job.env, else it
# is the 1.5 bench. The other Alpamayo* tags go only to the bench that reads them, which checks them
# (bin/launch-alpamayo.sh).
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
RUN_ID="${RUN_ID:-}"

# Billing guard: a failed dispatch must not leave the instance running
trap 'shutdown -h +2' EXIT

# --- The instance's tags (IMDSv2) ---
TOKEN=$(curl -sX PUT "http://169.254.169.254/latest/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 300")
IID=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-id)
get_tag() {
  aws ec2 describe-tags --filters "Name=resource-id,Values=$IID" "Name=key,Values=$1" \
    --query 'Tags[0].Value' --output text 2>/dev/null | grep -v None || true
}
VER=$(get_tag AlpamayoVersion)
TAG_ARGS=$(get_tag AlpamayoArgs)
TAG_SAVE=$(get_tag AlpamayoSaveSteps)
TAG_SAMPLES=$(get_tag AlpamayoSamples)
TAG_GPUS=$(get_tag AlpamayoGpus)
TAG_RESUME=$(get_tag AlpamayoResumeFrom)
TAG_RECIPE=$(get_tag AlpamayoRecipe)
TAG_RECIPE_VAL=$(get_tag AlpamayoRecipeVal)
TAG_FULL=$(get_tag AlpamayoFull)
TAG_CHECKPOINT=$(get_tag AlpamayoCheckpoint)

SCRIPT=""
ARGS=""
case "$VER" in
  1)        SCRIPT=alpamayo1_bench.sh ;;
  1.5)      SCRIPT=alpamayo15_bench.sh ;;
  2)        SCRIPT=alpamayo2super_bench.sh ;;
  2sft)     SCRIPT=alpamayo2super_sft.sh ;;
  2edge)    SCRIPT=alpamayo2edge_bench.sh ;;
  2edgesft) SCRIPT=alpamayo2edge_sft.sh ;;
  "")       : ;;  # the S3 job definition
  *) echo "unknown AlpamayoVersion tag: $VER (use 1 / 1.5 / 2 / 2sft / 2edge / 2edgesft)"; exit 1 ;;
esac

if [ -z "$SCRIPT" ]; then
  if aws s3 cp "s3://$BUCKET/code/config/alpamayo_job.env" /opt/alpamayo_job.env 2>/dev/null; then
    source /opt/alpamayo_job.env
  fi
  SCRIPT="${SCRIPT:-alpamayo15_bench.sh}"
fi
# Without words, each bench takes its own default TAG: the run ID names the folder, not the TAG
ARGS="${TAG_ARGS:-${ARGS:-}}"
SAVE_STEPS="${TAG_SAVE:-${SAVE_STEPS:-}}"
GPUS="${TAG_GPUS:-${GPUS:-}}"
if [ -n "$GPUS" ] && [ "$SCRIPT" != alpamayo2edge_sft.sh ]; then
  echo "WARNING: GPUS ignored: $SCRIPT takes no GPU count"; GPUS=""
fi
case "$SCRIPT" in alpamayo2super_bench.sh|alpamayo2edge_bench.sh)
  [ -n "$SAVE_STEPS" ] && { echo "WARNING: SAVE_STEPS ignored: $SCRIPT trains nothing and keeps no checkpoint"; SAVE_STEPS=""; } ;;
esac
[ -n "$TAG_SAMPLES" ] && [ "$SCRIPT" != alpamayo2edge_bench.sh ] \
  && { echo "WARNING: AlpamayoSamples ignored: $SCRIPT does not read a sample set"; TAG_SAMPLES=""; }
[ -n "$TAG_CHECKPOINT" ] && [ "$SCRIPT" != alpamayo2edge_bench.sh ] \
  && { echo "WARNING: AlpamayoCheckpoint ignored: $SCRIPT does not run a checkpoint"; TAG_CHECKPOINT=""; }
{ [ -n "$TAG_RECIPE" ] || [ -n "$TAG_RECIPE_VAL" ]; } && [ "$SCRIPT" != alpamayo2edge_sft.sh ] \
  && { echo "WARNING: AlpamayoRecipe ignored: $SCRIPT does not read recipe data"; TAG_RECIPE="" TAG_RECIPE_VAL=""; }
[ -n "$TAG_FULL" ] && [ "$SCRIPT" != alpamayo2edge_sft.sh ] \
  && { echo "WARNING: AlpamayoFull ignored: $SCRIPT is not the 2 Edge SFT"; TAG_FULL=""; }
[ -n "$TAG_RESUME" ] && [ -z "$SAVE_STEPS" ] \
  && { echo "WARNING: AlpamayoResumeFrom ignored: only an SFT bench with SAVE_STEPS resumes"; TAG_RESUME=""; }

echo "dispatch: RUN_ID=$RUN_ID SCRIPT=$SCRIPT ARGS=$ARGS (tag AlpamayoVersion='$VER')${SAVE_STEPS:+ SAVE_STEPS=$SAVE_STEPS}${TAG_RESUME:+ RESUME_FROM=$TAG_RESUME}${TAG_SAMPLES:+ A2E_SAMPLES=$TAG_SAMPLES}${GPUS:+ GPUS=$GPUS}${TAG_RECIPE:+ A2E_RECIPE=$TAG_RECIPE A2E_RECIPE_VAL=$TAG_RECIPE_VAL}${TAG_FULL:+ A2E_FULL=$TAG_FULL}${TAG_CHECKPOINT:+ A2E_CHECKPOINT=$TAG_CHECKPOINT}"
aws s3 cp "s3://$BUCKET/code/scripts/$SCRIPT" "/opt/$SCRIPT"
chmod +x "/opt/$SCRIPT"
trap - EXIT  # each bench owns its shutdown
exec env BUCKET="$BUCKET" RUN_ID="$RUN_ID" SAVE_STEPS="$SAVE_STEPS" RESUME_FROM="$TAG_RESUME" ${GPUS:+GPUS="$GPUS"} \
  A2E_SAMPLES="$TAG_SAMPLES" A2E_RECIPE="$TAG_RECIPE" A2E_RECIPE_VAL="$TAG_RECIPE_VAL" \
  A2E_CHECKPOINT="$TAG_CHECKPOINT" A2E_FULL="$TAG_FULL" "/opt/$SCRIPT" $ARGS

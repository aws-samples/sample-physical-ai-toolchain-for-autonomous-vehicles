#!/bin/bash
# The operator's recording -> NCore (V4) sequence: the PhysicalAiAutoIngest Fargate job of -c recordings=true.
# The Batch job timeout limits its life (billing guard). The bootstrap (stacks/ingest_stack.py _fargate_job) installs
# the CPU torch and INGEST_NCORE_PIP, and copies this script and its modules to /tmp.
# env: QC_BUCKET (the data lake), RESTRICTED_BUCKET, RUN_ID and the NCORE_* values (ncore_convert.py checks them)
# Arguments: --camera-source extracted|anonymised, fixed in the job definition
set -uo pipefail
BUCKET="${QC_BUCKET:?}"
RESTRICTED="${RESTRICTED_BUCKET:?}"
LOG=/tmp/ncore.log
RECORDS=/tmp/ncore-records.tsv
exec > >(tee -a "$LOG") 2>&1

# The values and the drive's fence before anything is written
OUT=$(python3 /tmp/ncore_convert.py prefix --catalog "$BUCKET") || exit 2
. /tmp/run_paths.sh && RUN_DIR=$(pai_run_dir restricted ncore "${RUN_ID:?}") \
  || { echo "FAIL: no run folder (run_paths.sh and layout.py of pipeline/ingest/)"; exit 2; }
S3OUT="s3://$RESTRICTED/${RUN_DIR%/}"
echo "run_id=$RUN_ID drive=$NCORE_DRIVE extraction=$NCORE_EXTRACT_RUN output=s3://$RESTRICTED/$OUT log=$S3OUT/"

# run_manifest_begin claims the run's status record first: without the claim the job stops
. /tmp/run_manifest.sh || { echo "FAIL: no /tmp/run_manifest.sh"; exit 1; }
run_manifest_begin ncore "$RUN_ID" "$S3OUT" "s3://$BUCKET/pipeline/ingest"
on_exit() {
  local rc=$?
  run_manifest_finish "$rc"
  aws s3 cp "$LOG" "$S3OUT/ncore.log" --quiet
}
trap on_exit EXIT

python3 /tmp/ncore_convert.py job --bucket "$RESTRICTED" --catalog "$BUCKET" --records "$RECORDS" "$@"
RC=$?
# ncore_convert.write_records: tab-separated, no empty fields
if [ -f "$RECORDS" ]; then
  while IFS=$'\t' read -r kind a b c; do
    case "$kind" in
      param) run_record param "$a" "$b" ;;
      code) run_record code "$a" "$b" "$c" ;;
      input) run_record input "$a" "$b" "" "" "$c" ;;
    esac
  done < "$RECORDS"
fi
run_record output "s3://$RESTRICTED/$OUT" ncore_sequence
echo "rc=$RC"
exit "$RC"

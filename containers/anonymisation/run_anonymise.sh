#!/bin/bash
# Stage 2 face and licence-plate anonymisation (the PhysicalAiAutoIngest GPU Batch job of -c anonymise=true).
# EventBridge starts it on each validated/*.mp4.qc.json. The run ID comes from the event's time and ID, so a Batch
# retry keeps it. The Batch job timeout limits its life. The bootstrap (stacks/ingest_stack.py) checks the sha256 of
# the models and demo images before it copies them to /tmp/models.
# env: BUCKET (the data lake), RESTRICTED_BUCKET, ANON_QC_KEY (maybe URL-encoded), PAI_EVENT_TIME, PAI_EVENT_ID,
#      ANON_MODELS_DIR, ANON_MODELS_URI, ANON_FACE_SHA256, ANON_LP_SHA256, AWS_DEFAULT_REGION
set -uo pipefail
BUCKET="${BUCKET:?}"
RESTRICTED="${RESTRICTED_BUCKET:?}"
MODELS="${ANON_MODELS_DIR:?}"
MODELS_URI="${ANON_MODELS_URI:?}"
REGION="${AWS_DEFAULT_REGION:?}"
CODE="s3://$BUCKET/pipeline/ingest"
LOG=/tmp/anonymise.log
exec > >(tee -a "$LOG") 2>&1

# --plan checks the key, the manifest and the drive before anything is written.
PLAN=$(python3 /tmp/anonymise.py --plan --bucket "$RESTRICTED" --catalog "$BUCKET" --qc-key "${ANON_QC_KEY:?}") || exit 1
IFS=$'\t' read -r QC_KEY SRC OUT PII_OUT <<< "$PLAN"
# Every start needs the run ID and its register and status records
RUN_ID=$(python3 -I /tmp/run_catalog.py derive --time "${PAI_EVENT_TIME:?}" --seed "${PAI_EVENT_ID:?}") \
  && python3 -I /tmp/run_catalog.py allocate --run-id "$RUN_ID" --bucket "$BUCKET" --lake-region "$REGION" \
    --region "$REGION" --job anonymise --wait-min 360 --launcher containers/anonymisation/run_anonymise.sh \
    --command anonymise-auto --backend batch --param "INGEST_KEY=$QC_KEY" --pii-out "${PII_OUT:?}" \
    --require-register > /dev/null \
  || { echo "FAIL: no run ID or no run records for this event: nothing is written"; exit 1; }
# The only folder of the restricted bucket that the job's role writes
. /tmp/run_paths.sh && RUN_DIR=$(pai_run_dir restricted anonymise "$RUN_ID") \
  || { echo "FAIL: no run folder (run_paths.sh and layout.py of pipeline/ingest/)"; exit 1; }
S3OUT="s3://$RESTRICTED/${RUN_DIR%/}"
echo "run_id=$RUN_ID qc=s3://$RESTRICTED/$QC_KEY output=$OUT log=$S3OUT/"

# run_manifest.sh claims the run's status record first. Without it the job stops.
aws s3 cp "$CODE/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { echo "FAIL: no run_manifest.sh in $CODE"; exit 1; }
run_manifest_begin anonymise "$RUN_ID" "$S3OUT" "$CODE"
on_exit() {
  local rc=$?
  run_manifest_finish "$rc"
  aws s3 cp "$LOG" "$S3OUT/anonymise.log" --quiet
}
trap on_exit EXIT

run_record input "s3://$RESTRICTED/$QC_KEY" qc_manifest
run_record input "$SRC" original
run_record input "$MODELS_URI/face.jit" face_model "sha256:${ANON_FACE_SHA256:?}"
run_record input "$MODELS_URI/lp.jit" lp_model "sha256:${ANON_LP_SHA256:?}"
# anonymise.py owns the settings and the egoblur version: one tab-separated record per line
while IFS=$'\t' read -r -a r; do run_record "${r[@]}"; done < <(python3 /tmp/anonymise.py --records)
run_record output "$OUT" anonymised_video
run_record output "$OUT.anon.json" anon_manifest

python3 /tmp/anonymise.py --bucket "$RESTRICTED" --catalog "$BUCKET" --qc-key "$QC_KEY" --models "$MODELS" \
  --run "$S3OUT/run.json"
RC=$?
echo "rc=$RC"
exit "$RC"

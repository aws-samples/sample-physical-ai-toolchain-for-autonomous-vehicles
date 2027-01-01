#!/bin/bash
#SBATCH --job-name=curator-caption
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=02:00:00
# =============================================================================
# sbatch_curator.sh: Stage 3b, the clip captions of containers/curation/run_caption.sh (Cosmos-Reason1-7B) as a Slurm
# job on HyperPod.
#
# PAI_NO_SHUTDOWN=1: the EC2 billing-guard shutdown of run_caption.sh would stop a shared worker node. --time is the
# limit (as shutdown +120 on EC2). Captions are stored by chunk, so a rerun skips what is done.
#
# To submit (on the controller node):
#   BUCKET=<data lake bucket (PhysicalAiAutoIngest)> \
#   CLIPS_INDEX=clips/source=<source>/drive_id=<drive>/window=4s/clips.json \
#     sbatch --export=ALL,BUCKET,CLIPS_INDEX scripts/hyperpod/sbatch_curator.sh
# It captions the first 8 windows ([stages.captions] windows does not reach it). Add MAX_CLIPS=<n> (0: every window)
# or LAKE_REGION=<Region> to --export.
# The cluster role reaches the data lake only with [stages.hyperpod] lake = true or lake_bucket. It reads
# pipeline/ingest/, clips/, catalog/drives/ and the word-list tar. It writes clips/*.captions.json, runs/stage=caption/
# and catalog/runs/.
# The run ID comes from the Slurm job (submit time, cluster name, job ID), so a requeue keeps it.
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?export BUCKET (the data lake bucket of PhysicalAiAutoIngest)}"
CLIPS_INDEX="${CLIPS_INDEX:?export CLIPS_INDEX (clips/source=…/drive_id=…/window=4s/clips.json of the drive)}"
# mktemp -d (0700, owned by the job user): users share the base, and another user must not replace these scripts.
BASE="${SLURM_TMPDIR:-/opt/dlami/nvme/work}"
WORK=$(mkdir -p "$BASE" && mktemp -d "$BASE/curator-${SLURM_JOB_ID:-manual}.XXXXXX") && cd "$WORK" && [ -O . ] \
  || { echo "FAIL: cannot create a work folder in $BASE"; exit 1; }

# IngestStack's BucketDeployment puts these under pipeline/ingest/
for f in run_caption.sh run_catalog.py layout.py stages.py; do
  aws s3 cp "s3://$BUCKET/pipeline/ingest/$f" "./$f" --quiet || { echo "FAIL: no pipeline/ingest/$f in s3://$BUCKET"; exit 1; }
done
chmod +x ./run_caption.sh
REGION="${AWS_DEFAULT_REGION:-${AWS_REGION:-$(aws configure get region 2>/dev/null)}}"
LAKE="${LAKE_REGION:-$REGION}"
# run_caption.sh stores no caption without the text check, so check the word-list tar before the run ID.
# The role reads its exact key (head-object needs s3:GetObject).
aws s3 cp "s3://$BUCKET/pipeline/ingest/lake_cache_manifest.json" ./lake_cache_manifest.json --quiet ${LAKE:+--region "$LAKE"} \
  && TAR_KEY=$(python3 -I -c 'import json, sys
print(json.load(open(sys.argv[1]))["models"]["cosmos_guardrail1_lists"]["key"])' ./lake_cache_manifest.json) \
  && aws s3api head-object --bucket "$BUCKET" --key "$TAR_KEY" ${LAKE:+--region "$LAKE"} > /dev/null \
  || { echo "FAIL: no word lists of the text check in s3://$BUCKET (pai cache fill --models cosmos_guardrail1_lists${LAKE:+ --src-region $LAKE}): no caption is stored, no run registered"; exit 3; }
SUBMIT=$(squeue -h -j "${SLURM_JOB_ID:?submit it with sbatch}" -o %V 2>/dev/null)
[ -n "$SUBMIT" ] && SUBMIT=$(date -u -d "$SUBMIT" +%Y-%m-%dT%H:%M:%SZ) \
  && RUN_ID=$(python3 -I ./run_catalog.py derive --time "$SUBMIT" --seed "${SLURM_CLUSTER_NAME:-}/$SLURM_JOB_ID") \
  && python3 -I ./run_catalog.py allocate --run-id "$RUN_ID" --bucket "$BUCKET" --lake-region "${LAKE_REGION:-$REGION}" \
    --region "$REGION" --job caption --wait-min 120 --launcher scripts/hyperpod/sbatch_curator.sh --command sbatch \
    --backend hyperpod --params-from-env --require-register > /dev/null \
  || { echo "FAIL: no run ID for SLURM job $SLURM_JOB_ID (above)"; exit 1; }
env BUCKET="$BUCKET" CLIPS_INDEX="$CLIPS_INDEX" RUN_ID="$RUN_ID" PAI_NO_SHUTDOWN=1 bash ./run_caption.sh

#!/bin/bash
# =============================================================================
# sfn_inbox.sh: passes the requests from Step Functions (the hyperpod backend of PhysicalAiAutoOrchestration) to SLURM.
#
# A systemd timer of on_create.sh runs it every minute on the controller node. A HyperPod node is reachable only
# through an SSM session (SendCommand cannot run sbatch), so S3 is the inbox (under s3://<bucket>/state/hyperpod/):
#   inbox/<run_id>.json   a request of submit_hyperpod (Lambda handler.py) -> sbatch pai-<run_id>, then submitted/
#   cancel/<run_id>.json  a stopped execution: a pending request goes to cancelled/, a submitted one gets scancel.
#     The marker stays until the job is gone.
#   jobs/<run_id>.json    {run_id, slurm_job_id, state, updated_at} until the state is final. poll_run of the runner
#     Lambda reads it (a final state without run.json fails the execution at once), and a claim in
#     scripts/run_catalog.py reads it as the proof that the job stopped.
# sbatch_<stage>.sh checks the request content (env) again with the same allowlist. This script reads only stage and
# run_id. A run ID is a lower-case ULID (RUN_ID_RE of stacks/layout.py): a request of another name is rejected, and a
# marker or job of another name is left alone.
#
# Used only with -c orchestrationHyperPod=true.
# =============================================================================
set -uo pipefail
systemctl is-active --quiet slurmctld 2>/dev/null || exit 0
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-$(cat /opt/pai-auto/region 2>/dev/null)}"
BUCKET="${BUCKET:-$(cat /opt/pai-auto/bucket 2>/dev/null)}"
[ -n "$BUCKET" ] || { echo "sfn_inbox: no bucket (/opt/pai-auto/bucket)"; exit 0; }
HERE=/opt/pai-auto
declare -A SBATCH=([alpagym]="$HERE/sbatch_alpagym.sh")
JOBS_DIR="${PAI_JOBS_DIR:-/var/lib/pai-auto/hyperpod-jobs}"
FINAL_STATES=" COMPLETED FAILED CANCELLED TIMEOUT NODE_FAIL PREEMPTED OUT_OF_MEMORY BOOT_FAIL "
mkdir -p "$JOBS_DIR"

job_record() {   # <run_id> <SLURM job ID, or empty> <state>
  local jid=null
  [ -n "$2" ] && jid="\"$2\""
  printf '{"run_id": "%s", "slurm_job_id": %s, "state": "%s", "updated_at": "%s"}\n' "$1" "$jid" "$3" \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    | aws s3 cp - "s3://$BUCKET/state/hyperpod/jobs/$1.json" --quiet --content-type application/json \
    || { echo "sfn_inbox: cannot write state/hyperpod/jobs/$1.json (next run)"; return 1; }
}
job_state() {   # <SLURM job ID> -> its state ("CANCELLED by 0" -> CANCELLED), or nothing while SLURM has none
  local s
  s=$(sacct -j "$1" -X -n -P -o State 2>/dev/null | head -n 1)
  [ -n "$s" ] || s=$(scontrol show job -o "$1" 2>/dev/null | grep -o 'JobState=[A-Z_]*' | cut -d= -f2)
  s="${s%% *}"
  [[ "$s" =~ ^[A-Z_]{1,32}$ ]] && echo "$s"
}

for key in $(aws s3api list-objects-v2 --bucket "$BUCKET" --prefix state/hyperpod/cancel/ \
    --query 'Contents[].Key' --output text 2>/dev/null | tr '\t' '\n' | grep '\.json$'); do
  rid=$(basename "$key" .json)
  [[ "$rid" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] || continue
  # Withdraw a pending request, or the loop below submits it and nothing then stops that PAI_NO_SHUTDOWN=1 job.
  if aws s3api head-object --bucket "$BUCKET" --key "state/hyperpod/inbox/$rid.json" >/dev/null 2>&1; then
    aws s3 mv "s3://$BUCKET/state/hyperpod/inbox/$rid.json" "s3://$BUCKET/state/hyperpod/cancelled/$rid.json" --quiet \
      || { echo "sfn_inbox: cannot withdraw pending $rid (keeping the cancel marker)"; continue; }
    echo "sfn_inbox: withdrew pending request $rid"
    job_record "$rid" "" CANCELLED
  fi
  scancel --name "pai-$rid" 2>/dev/null && echo "sfn_inbox: cancelled pai-$rid"
  # Keep the marker while the job is there (scancel failed, or the job is ending).
  if squeue --noheader --name "pai-$rid" 2>/dev/null | grep -q .; then
    echo "sfn_inbox: pai-$rid still queued/running (retrying the cancel next tick)"; continue
  fi
  # CANCELLED where SLURM keeps no final state
  if [ -f "$JOBS_DIR/$rid" ] && read -r jid _ < "$JOBS_DIR/$rid"; then
    st=$(job_state "$jid")
    [[ "$FINAL_STATES" == *" $st "* ]] || st=CANCELLED
    job_record "$rid" "$jid" "$st" && rm -f "$JOBS_DIR/$rid"
  fi
  aws s3 rm "s3://$BUCKET/$key" --quiet
done

for key in $(aws s3api list-objects-v2 --bucket "$BUCKET" --prefix state/hyperpod/inbox/ \
    --query 'Contents[].Key' --output text 2>/dev/null | tr '\t' '\n' | grep '\.json$'); do
  rid=$(basename "$key" .json)
  req=$(mktemp)
  aws s3 cp "s3://$BUCKET/$key" "$req" --quiet || { rm -f "$req"; continue; }
  stage=$(python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("stage","") if d.get("run_id")==sys.argv[2] else "")' "$req" "$rid" 2>/dev/null)
  rm -f "$req"
  dest="s3://$BUCKET/state/hyperpod/submitted/$rid.json"
  if ! [[ "$rid" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] || [ -z "$stage" ] || [ -z "${SBATCH[$stage]:-}" ]; then
    echo "sfn_inbox: rejected $key (stage '$stage')"
    aws s3 mv "s3://$BUCKET/$key" "s3://$BUCKET/state/hyperpod/rejected/$rid.json" --quiet
    continue
  fi
  # A cancel marker can come in after the listing.
  if aws s3api head-object --bucket "$BUCKET" --key "state/hyperpod/cancel/$rid.json" >/dev/null 2>&1; then
    echo "sfn_inbox: $rid was cancelled before submission"; continue
  fi
  # Already submitted (the last mv failed)
  if squeue --noheader --name "pai-$rid" 2>/dev/null | grep -q .; then
    aws s3 mv "s3://$BUCKET/$key" "$dest" --quiet; continue
  fi
  # Move before sbatch: on an idle cluster the job starts at once and reads PAI_REQUEST=$dest.
  aws s3 mv "s3://$BUCKET/$key" "$dest" --quiet || { echo "sfn_inbox: cannot move $key to submitted/"; continue; }
  JID=$(sbatch --parsable --job-name "pai-$rid" --export="ALL,BUCKET=$BUCKET,PAI_REQUEST=$dest" "${SBATCH[$stage]}") \
    || { echo "sfn_inbox: sbatch failed for $rid (back to inbox)"; aws s3 mv "$dest" "s3://$BUCKET/$key" --quiet; continue; }
  JID="${JID%%;*}"   # --parsable: <job ID>[;<cluster>]
  echo "sfn_inbox: $stage $rid -> slurm job $JID"
  echo "$JID -" > "$JOBS_DIR/$rid"
  job_record "$rid" "$JID" PENDING && echo "$JID PENDING" > "$JOBS_DIR/$rid"
done

# JOBS_DIR holds the followed jobs, so a run reads no record from S3
for f in "$JOBS_DIR"/*; do
  [ -f "$f" ] || continue
  rid=$(basename "$f")
  read -r jid last < "$f" || continue
  [[ "$rid" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ && "$jid" =~ ^[0-9]+$ ]] || { rm -f "$f"; continue; }
  st=$(job_state "$jid") || continue
  [ "$st" != "$last" ] || continue
  job_record "$rid" "$jid" "$st" || continue
  if [[ "$FINAL_STATES" == *" $st "* ]]; then rm -f "$f"; else echo "$jid $st" > "$f"; fi
done

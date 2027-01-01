#!/bin/bash
#SBATCH --job-name=alpagym
#SBATCH --nodes=1
#SBATCH --exclusive
# =============================================================================
# sbatch_alpagym.sh: Stage 7, AlpaGym closed-loop RL as a SLURM job on HyperPod.
#
# sfn_inbox.sh submits it (PAI_REQUEST: the request's S3 URI). It runs the run_alpagym.sh of EC2 with PAI_NO_SHUTDOWN=1
# (a shared node: the Step Functions wait limit and scancel are the billing guard), and with RUN_ID and RUN_REQUEST of
# the request, so the output folder and run.json are the same as on EC2.
# This script checks the env of the request with the same allowlist as ec2 (HYPERPOD_ENV in
# stacks/sfn_runner/stages.py).
#
# The NuRec renderer needs RT cores (ml.g6e.12xlarge or similar, not ml.p4d or ml.p5): set [stages.hyperpod] worker in
# pai.toml, then: pai infra deploy PhysicalAiAutoHyperPod --allow-standing-cost
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
REQ="${PAI_REQUEST:?}"
# A job that ends without run.json writes state/hyperpod/failed/<run_id>.json, so that poll_run fails the execution at
# once, not at the wait limit.
RID=$(basename "$REQ" .json)
[[ "$RID" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] || RID=""   # a lower-case ULID (RUN_ID_RE of stacks/layout.py)
REASON="job ended before run_alpagym.sh"
fail_marker() {
  local rc=$? d
  [ "$rc" -ne 0 ] && [ -n "$RID" ] || return 0
  # the run's folder from the deployed layout.py
  d=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/layout.py" "$d/layout.py" --quiet \
    && d=$(python3 -I "$d/layout.py" run-folders artifacts alpagym "$RID" | head -n 1) \
    && aws s3api head-object --bucket "$BUCKET" --key "${d}run.json" >/dev/null 2>&1 && return 0
  printf '{"run_id":"%s","exit_code":%d,"slurm_job":"%s","reason":"%s"}\n' "$RID" "$rc" "${SLURM_JOB_ID:-}" "$REASON" \
    | aws s3 cp - "s3://$BUCKET/state/hyperpod/failed/$RID.json" --quiet --content-type application/json \
    || echo "cannot write state/hyperpod/failed/$RID.json"
}
trap fail_marker EXIT
# A new 0700 job folder: in the shared base, another user could make a fixed name first and replace the scripts that
# this job runs as root.
BASE="${SLURM_TMPDIR:-/opt/dlami/nvme/work}"
REASON="cannot create a work folder in $BASE"
WORK=$(mkdir -p "$BASE" && mktemp -d "$BASE/alpagym-${SLURM_JOB_ID:-manual}.XXXXXX") && cd "$WORK" && [ -O . ] || exit 1
REASON="cannot read the request"
aws s3 cp "$REQ" req.json --quiet || { echo "cannot read $REQ"; exit 1; }
REASON="invalid request (stage / run_id / parameter not allowed)"
SECRET_ARN=$(aws ssm get-parameter --name /pai-auto/base/ngc-secret-arn --query Parameter.Value --output text 2>/dev/null) || SECRET_ARN=""
# Write only the allowlisted env, one NAME=value line each (quoted with shlex.quote). Any other key or a value of the
# wrong form fails the job.
python3 -I - req.json > env.sh <<'PY' || { echo "invalid request"; exit 1; }
import json, re, shlex, sys
d = json.load(open(sys.argv[1]))
allowed = {"SCENE_IDS": r"[A-Za-z0-9_,.-]*", "STEPS": r"[1-9][0-9]{0,5}", "EXPERIMENT": r"[A-Za-z0-9_.-]+",
           "NUREC_RUN": r"[A-Za-z0-9._-]{1,128}"}
rid = d.get("run_id", "")
if d.get("stage") != "alpagym" or not re.fullmatch(r"[0-7][0-9a-hjkmnp-tv-z]{25}", rid):
    sys.exit("bad stage / run_id")
print(f"RUN_ID={shlex.quote(rid)}")
for k, v in (d.get("params") or {}).items():
    if k not in allowed or not isinstance(v, str) or not re.fullmatch(allowed[k], v):
        sys.exit(f"parameter {k} not allowed")
    print(f"{k}={shlex.quote(v)}")
# The run's request (stages.py request, from the Lambda) for the identity of run.json: one quoted value, never code
req = d.get("request")
print(f"RUN_REQUEST={shlex.quote(req if isinstance(req, str) else '')}")
PY
set -a; . ./env.sh; set +a
[ "$RUN_ID" = "$RID" ] || { REASON="run_id differs from the request key"; exit 1; }
REASON="cannot fetch run_alpagym.sh"
aws s3 cp "s3://$BUCKET/code/scripts/run_alpagym.sh" ./run_alpagym.sh --quiet || exit 1
REASON="run_alpagym.sh exited without run.json"
# The clone, venvs, checkpoints and caches go to the NVMe job folder: the 10B checkpoint conversions fill the root
# volume, whose size HyperPod sets.
sudo -E env BUCKET="$BUCKET" SECRET_ARN="$SECRET_ARN" PAI_NO_SHUTDOWN=1 HOME=/root PAI_SCRATCH="$WORK" \
  HF_HOME="$WORK/hf" UV_CACHE_DIR="$WORK/uv-cache" bash ./run_alpagym.sh

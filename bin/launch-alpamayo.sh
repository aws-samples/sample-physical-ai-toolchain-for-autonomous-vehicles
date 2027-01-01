#!/bin/bash
# =============================================================================
# launch-alpamayo.sh — starts one Alpamayo bench instance on Spot: the Stage 7 benches (SFT, 2 Super), and the
# Alpamayo 2 Edge open-loop bench (2edge) of Stage 8 Validation
#
# GPU capacity differs by AZ and instance type, so it tries each type in each subnet until one instance starts.
#
# Usage (usually through the CLI: pai launch alpamayo-bench, the plan without --yes):
#   [ALPAMAYO_VERSION=1|1.5|2|2sft|2edge|2edgesft] [ALPAMAYO_ARGS="<tag> …"] [ALPAMAYO_SAMPLES=s3://…/] \
#     [ALPAMAYO_GPUS=1|4|8] [ALPAMAYO_SAVE_STEPS=<N> [RESUME_FROM=<run-id>]] [TYPES="<type> …"] [RUN_TAG=…] \
#     [ALPAMAYO_RECIPE=<name> ALPAMAYO_RECIPE_VAL=<YYYY-MM-DD>[,…]] [ALPAMAYO_CHECKPOINT_RUN=<run-id>] \
#     [ALPAMAYO_FULL=1] \
#     [DRY_RUN=1] bin/launch-alpamayo.sh [<LaunchTemplateId> <subnet-a,subnet-b,...>]
#   - Without arguments, the launch template and the PhysicalAiAutoBase private subnets come from the SSM contract.
#   - Each start is a new run, with its records in the data lake of SRC_REGION. The user data reads the run ID from
#     the RunId tag (RUN_ID_FROM_TAG of stacks/launch_template.py). The bench writes only its own run folder.
#   - ALPAMAYO_VERSION and ALPAMAYO_ARGS become the tags that scripts/alpamayo_bench.sh reads. Without a version, the
#     instance runs code/config/alpamayo_job.env. The first word of ALPAMAYO_ARGS is the run's label, not its folder.
#   - 2edge only: ALPAMAYO_SAMPLES (an operator sample set) and ALPAMAYO_CHECKPOINT_RUN (a 2edgesft run's last
#     checkpoint). 2edgesft only: ALPAMAYO_GPUS, ALPAMAYO_RECIPE with ALPAMAYO_RECIPE_VAL (the UTC days of val) and
#     ALPAMAYO_FULL=1 (the full PhysicalAI-AV training on 8 GPUs) (docs/design/alpamayo2-edge.md).
#   - ALPAMAYO_SAVE_STEPS (the SFT benches) saves a checkpoint every N steps, and RESUME_FROM continues a run that Spot
#     interrupted (docs/design/spot-resume.md).
#   - DRY_RUN=1, the plan: the checks, then run-instances --dry-run until one request would succeed. It starts nothing,
#     writes no record and skips the licence check.
# =============================================================================
set -uo pipefail
. "$(dirname "$0")/lib/contract.sh"
. "$(dirname "$0")/lib/launch.sh"
. "$(dirname "$0")/lib/secrets.sh"
. "$(dirname "$0")/lib/cli.sh"
. "$(dirname "$0")/lib/region.sh"
CLI=$(pai_cli)
REGION=$(pai_region)
[ -n "$REGION" ] && export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${ALPAMAYO_VERSION:-}" BENCH_ARGS="${ALPAMAYO_ARGS:-}" SAMPLES_S3="${ALPAMAYO_SAMPLES:-}" GPUS="${ALPAMAYO_GPUS:-}" SAVE="${ALPAMAYO_SAVE_STEPS:-}"
RESUME_FROM="${RESUME_FROM:-}"
RECIPE_NAME="${ALPAMAYO_RECIPE:-}" RECIPE_VAL="${ALPAMAYO_RECIPE_VAL:-}" CKPT_RUN="${ALPAMAYO_CHECKPOINT_RUN:-}" FULL="${ALPAMAYO_FULL:-}"
case "$VERSION" in
  ""|1|1.5|2|2sft|2edge|2edgesft) ;;
  *) echo "ERROR: ALPAMAYO_VERSION must be 1, 1.5, 2, 2sft, 2edge or 2edgesft (got '$VERSION')" >&2; exit 2 ;;
esac
[ -z "$BENCH_ARGS" ] || [[ "$BENCH_ARGS" =~ ^[A-Za-z0-9_.-]{1,64}( [A-Za-z0-9_.-]{1,64}){0,3}$ ]] \
  || { echo "ERROR: ALPAMAYO_ARGS must be 1-4 words of [A-Za-z0-9_.-] with one space between (got '$BENCH_ARGS')" >&2; exit 2; }
# The benches refuse other words, so a start with them would bill an instance that stops at once. 1 and 1.5 take
# '<TAG> [MODE]'.
A1_MODES=""
case "$VERSION" in 1|1.5) A1_MODES="z2off" ;; esac
A1_RE="^[A-Za-z0-9_-]{1,64}( ($A1_MODES))?\$"
[ -z "$A1_MODES" ] || [ -z "$BENCH_ARGS" ] || [[ "$BENCH_ARGS" =~ $A1_RE ]] \
  || { echo "ERROR: ALPAMAYO_ARGS for $VERSION must be '<tag> [$A1_MODES]', the tag 1-64 of [A-Za-z0-9_-] (got '$BENCH_ARGS')" >&2; exit 2; }
# 2edge: its TAG, then its words in any order, each once
if [ "$VERSION" = 2edge ] && [ -n "$BENCH_ARGS" ]; then
  read -r -a A2E_WORDS <<< "$BENCH_ARGS"
  A2E_OK=1 A2E_SEEN=" "
  [[ "${A2E_WORDS[0]}" =~ ^[A-Za-z0-9_-]{1,64}$ ]] || A2E_OK=0
  for w in "${A2E_WORDS[@]:1}"; do
    case "$w" in any-gpu|no-video|judge) ;; *) A2E_OK=0 ;; esac
    [[ "$A2E_SEEN" == *" $w "* ]] && A2E_OK=0
    A2E_SEEN+="$w "
  done
  [ "$A2E_OK" = 1 ] \
    || { echo "ERROR: ALPAMAYO_ARGS for 2edge must be '<tag> [any-gpu] [no-video] [judge]', the words in any order and each once, the tag 1-64 of [A-Za-z0-9_-] (got '$BENCH_ARGS')" >&2; exit 2; }
fi
# The tag holds only <name>/<sha256>: the bench reads the set from its own artifacts bucket (D10)
SAMPLES=""
if [ -n "$SAMPLES_S3" ]; then
  [ "$VERSION" = 2edge ] || { echo "ERROR: ALPAMAYO_SAMPLES is for ALPAMAYO_VERSION=2edge (got '$VERSION')" >&2; exit 2; }
  [[ "$SAMPLES_S3" =~ ^s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/datasets/alpamayo2edge/samples/([A-Za-z0-9_-]{1,64})/([0-9a-f]{64})/?$ ]] \
    || { echo "ERROR: ALPAMAYO_SAMPLES must be s3://<artifacts-bucket>/datasets/alpamayo2edge/samples/<name>/<sha256>/ (got '${SAMPLES_S3:0:200}')" >&2; exit 2; }
  SAMPLES_BUCKET="${BASH_REMATCH[1]}" SAMPLES="${BASH_REMATCH[2]}/${BASH_REMATCH[3]}"
fi
# The judge word (docs/design/alpamayo2-edge.md D12)
if [ "$VERSION" = 2edge ] && [[ " $BENCH_ARGS " == *" judge "* ]]; then
  echo "judge: AlpaJudge scores the reasoning texts after the bench (RB against the references${SAMPLES:+, RF on the samples with meta-action text}; a step after the bench, inside its billing guard): judge.jsonl"
  echo "WARNING: judge: use the RB scores for evaluation only; use them beyond that only when your legal team confirms that the terms allow it (THIRD_PARTY_LICENSES.md)" >&2
fi
# 2edgesft takes '<tag> [steps]', and only it takes a GPU count
[ "$VERSION" != 2edgesft ] || [ -z "$BENCH_ARGS" ] || [[ "$BENCH_ARGS" =~ ^[A-Za-z0-9_-]{1,64}(\ [1-9][0-9]{0,2})?$ ]] \
  || { echo "ERROR: ALPAMAYO_ARGS for 2edgesft must be '<tag> [steps]', the tag 1-64 of [A-Za-z0-9_-], the steps 1-999 (got '$BENCH_ARGS')" >&2; exit 2; }
if [ "$VERSION" = 2edgesft ]; then
  GPUS="${GPUS:-8}"
  case "$GPUS" in 1|4|8) ;; *) echo "ERROR: ALPAMAYO_GPUS must be 1, 4 or 8 (got '$GPUS')" >&2; exit 2 ;; esac
elif [ -n "$GPUS" ]; then
  echo "ERROR: ALPAMAYO_GPUS is for 2edgesft only: the other benches use the GPUs of their type" >&2; exit 2
fi
# A 2edgesft checkpoint for the 2 Edge bench (D15)
if [ -n "$CKPT_RUN" ]; then
  [ "$VERSION" = 2edge ] || { echo "ERROR: ALPAMAYO_CHECKPOINT_RUN is for ALPAMAYO_VERSION=2edge (got '$VERSION')" >&2; exit 2; }
  [[ "$CKPT_RUN" =~ ^[0-9a-z]{26}$ ]] \
    || { echo "ERROR: ALPAMAYO_CHECKPOINT_RUN must be the run ID of a 2edgesft run (its RUN_ID= line; got '${CKPT_RUN:0:100}')" >&2; exit 2; }
fi
# The recipe and its val days: both or neither (D14)
if [ -n "$RECIPE_NAME" ] || [ -n "$RECIPE_VAL" ]; then
  [ "$VERSION" = 2edgesft ] || { echo "ERROR: ALPAMAYO_RECIPE is for ALPAMAYO_VERSION=2edgesft (got '$VERSION')" >&2; exit 2; }
  [[ "$RECIPE_NAME" =~ ^[A-Za-z0-9_-]{1,64}$ ]] \
    || { echo "ERROR: ALPAMAYO_RECIPE must be the --name of data samples --format recipe, 1-64 of [A-Za-z0-9_-] (got '${RECIPE_NAME:0:100}')" >&2; exit 2; }
  [[ "$RECIPE_VAL" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}(,[0-9]{4}-[0-9]{2}-[0-9]{2}){0,15}$ ]] \
    || { echo "ERROR: ALPAMAYO_RECIPE_VAL must be the UTC days of the val recordings, YYYY-MM-DD[,…] (got '${RECIPE_VAL:0:100}')" >&2; exit 2; }
fi
# Six cameras and 8 GPUs, as upstream (D11)
[ "$FULL" != 0 ] || FULL=""
if [ -n "$FULL" ]; then
  [ "$FULL" = 1 ] || { echo "ERROR: ALPAMAYO_FULL must be 1 or 0 (got '${FULL:0:20}')" >&2; exit 2; }
  [ "$VERSION" = 2edgesft ] || { echo "ERROR: ALPAMAYO_FULL is for ALPAMAYO_VERSION=2edgesft (got '$VERSION')" >&2; exit 2; }
  [ -z "$RECIPE_NAME" ] || { echo "ERROR: ALPAMAYO_FULL trains on PhysicalAI-AV and ALPAMAYO_RECIPE on your recipe data: set one" >&2; exit 2; }
  [ "$GPUS" = 8 ] || { echo "ERROR: ALPAMAYO_FULL runs on 8 GPUs, the recipe's count (got ALPAMAYO_GPUS=$GPUS)" >&2; exit 2; }
  echo "full recipe: sft_joint on the recipe's PhysicalAI-AV clips (six cameras, about 195 GB from Hugging Face), then the base model and each checkpoint on its validation clips; the model files of the last checkpoint stay in model/ of the run folder. The results and the model are confidential (PhysicalAI-AV)"
fi
# Only the SFT benches keep a checkpoint (scripts/alpamayo_bench.sh ignores the tag for the others). A resume is a new
# run that names the interrupted one and saves too
if [ -n "$SAVE" ]; then
  case "$VERSION" in 1|1.5|2sft|2edgesft) ;;
    *) echo "ERROR: ALPAMAYO_SAVE_STEPS is for the SFT benches 1, 1.5, 2sft and 2edgesft (got '${VERSION:-<code/config/alpamayo_job.env>}')" >&2; exit 2 ;;
  esac
  [[ "$SAVE" =~ ^[1-9][0-9]{0,5}$ ]] || { echo "ERROR: ALPAMAYO_SAVE_STEPS must be a step count of 1-999999 (got '$SAVE')" >&2; exit 2; }
fi
if [ -n "$RESUME_FROM" ]; then
  [ -n "$SAVE" ] || { echo "ERROR: RESUME_FROM needs ALPAMAYO_SAVE_STEPS (an SFT bench that saves checkpoints continues one)" >&2; exit 2; }
  [[ "$RESUME_FROM" =~ ^[A-Za-z0-9_-]{1,80}$ ]] \
    || { echo "ERROR: RESUME_FROM must be the run ID of the interrupted run (its RUN_ID= line; got '${RESUME_FROM:0:100}')" >&2; exit 2; }
fi
# 2edge: one GPU of 16 GB or more with BF16 (L40S, RTX PRO 6000, L4, H100)
EDGE_TYPES="g6e.2xlarge g7e.2xlarge g6.2xlarge p5.4xlarge"
# 2edgesft: H100, A100 and L40S, all BF16 as the recipe asks; 8 GPUs is upstream's count, 4 and 1 are tries (D11)
EDGE_SFT_TYPES="p5.48xlarge:8 p4d.24xlarge:8 g6e.48xlarge:8 g6e.12xlarge:4 g6e.24xlarge:4 p5.4xlarge:1"
# The others: put p4d first for lower cost, or p5 first for speed.
DEFAULT_TYPES="p5.48xlarge p4d.24xlarge"
if [ "$VERSION" = 2edge ]; then DEFAULT_TYPES="$EDGE_TYPES"
elif [ "$VERSION" = 2edgesft ] && [ "$GPUS" != 8 ]; then
  DEFAULT_TYPES=$(for e in $EDGE_SFT_TYPES; do [ "${e#*:}" = "$GPUS" ] && printf '%s ' "${e%:*}"; done)
elif [ -n "$FULL" ]; then DEFAULT_TYPES="p5.48xlarge"   # six cameras: the memory of a 40 GB A100 is not measured
fi
read -ra TYPES_ARR <<< "${TYPES:-$DEFAULT_TYPES}"
[ ${#TYPES_ARR[@]} -gt 0 ] || { echo "ERROR: no instance type to try" >&2; exit 2; }
# EC2 gives the count of an untested type. Only NVIDIA GPUs on x86_64 count (the launch template's DLAMI and CUDA). A
# failed read prints its error code and returns 1, so that an AccessDenied or an expired session does not read as a
# type without GPUs
gpu_count() {
  local t=$1 e out n maker arch
  case " $EDGE_TYPES " in *" $t "*) echo 1; return 0 ;; esac
  for e in $EDGE_SFT_TYPES; do [ "${e%:*}" = "$t" ] && { echo "${e#*:}"; return 0; }; done
  out=$(aws ec2 describe-instance-types --instance-types "$t" --output text \
    --query "InstanceTypes[0].[GpuInfo.Gpus[0].Count, GpuInfo.Gpus[0].Manufacturer, join(',', ProcessorInfo.SupportedArchitectures)]" \
    2>&1) || { pai_error_code "$out"; return 1; }
  # A warning of the CLI on stderr can come before the answer
  read -r n maker arch <<< "$(grep -E $'^([0-9]+|None)\t' <<< "$out" | tail -n 1)"
  [[ "$n" =~ ^[0-9]+$ ]] && [ "$maker" = NVIDIA ] && [[ ",$arch," == *,x86_64,* ]] && echo "$n"
  return 0
}
# An untested type with the bench's GPU count is a test run, and the plan says so
if [ "$VERSION" = 2edge ] || [ "$VERSION" = 2edgesft ]; then
  if [ "$VERSION" = 2edge ]; then WANT=1 TESTED="$EDGE_TYPES" KEY=""
  else WANT="$GPUS" TESTED="$EDGE_SFT_TYPES" KEY=":$GPUS"; fi
  for t in "${TYPES_ARR[@]}"; do
    [[ "$t" =~ ^[a-z][a-z0-9-]*\.[a-z0-9-]+$ ]] || { echo "ERROR: TYPES: '${t:0:80}' is not an instance type name" >&2; exit 2; }
    case " $TESTED " in *" $t$KEY "*) continue ;; esac
    if ! N=$(gpu_count "$t"); then
      echo "ERROR: $t: cannot read its GPU count (ec2 describe-instance-types: ${N:-error}; InvalidInstanceType is a type that this region does not have)" >&2
      exit 1
    fi
    [ "$N" = "$WANT" ] || {
      echo "ERROR: $t: the $VERSION bench runs on $WANT NVIDIA GPU(s) on x86_64, and $t has ${N:-none}; the tested types are $TESTED" >&2
      exit 2
    }
    echo "WARNING: $t is not a tested type of the $VERSION bench ($TESTED): a test run, which can bill and fail" >&2
  done
fi

LT_ID="${1:-}"
if [ -z "$LT_ID" ]; then
  LT_ID=$(pai_get alpamayo launch-template-id) \
    || { echo "ERROR: no SSM contract alpamayo/launch-template-id: $CLI infra deploy PhysicalAiAutoAlpamayo" >&2; exit 1; }
fi
# An existing VPC can have public subnets, and the launch template sets no network interface, so the subnet decides
# the public IP: private subnets of the contract list only.
VPC=$(pai_get base vpc-id) || { echo "ERROR: PhysicalAiAutoBase VPC not found" >&2; exit 1; }
IDS=$(pai_get base private-subnet-ids) || IDS=""
PRIVATE=" $(pai_private_subnets "$VPC" "$IDS" | awk '{print $1}' | tr '\n' ' ')"
if [ -n "${2:-}" ]; then IFS=',' read -ra GIVEN <<< "$2"; else read -ra GIVEN <<< "$PRIVATE"; fi
SUBNETS=()
for sn in "${GIVEN[@]}"; do
  [ -n "$sn" ] || continue
  case "$PRIVATE " in *" $sn "*) SUBNETS+=("$sn") ;;
    *) echo "ERROR: $sn is not a PhysicalAiAutoBase private subnet (SSM contract base/private-subnet-ids):$PRIVATE" >&2
       exit 1 ;;
  esac
done
[ ${#SUBNETS[@]} -gt 0 ] || { echo "ERROR: no subnet given" >&2; exit 1; }
GPU_BUCKET=$(pai_get artifacts bucket) || { echo "ERROR: PhysicalAiAutoArtifacts not found" >&2; exit 1; }
if [ -n "$SAMPLES" ]; then
  [ "$SAMPLES_BUCKET" = "$GPU_BUCKET" ] \
    || { echo "ERROR: $SAMPLES_S3 is not in the artifacts bucket $GPU_BUCKET: the bench reads only its own bucket" >&2; exit 2; }
  aws s3api head-object --bucket "$GPU_BUCKET" --key "datasets/alpamayo2edge/samples/$SAMPLES/manifest.json" >/dev/null 2>&1 \
    || { echo "ERROR: no manifest.json at s3://$GPU_BUCKET/datasets/alpamayo2edge/samples/$SAMPLES/: $CLI data upload-samples <dir> --name ${SAMPLES%%/*} (a folder of your own), or $CLI data sync-samples --drive <drive> --run <ncore-run> --name ${SAMPLES%%/*} (a set of data samples)" >&2; exit 1; }
fi
# The highest model/checkpoint-<N>/ with a config.json and weights (the SFT uploads the last one)
CHECKPOINT=""
if [ -n "$CKPT_RUN" ]; then
  CK_DIR=$(. "$REPO_DIR/scripts/run_paths.sh" && pai_find_run artifacts alpamayo2edgesft "$CKPT_RUN" "$GPU_BUCKET") \
    || { echo "ERROR: ALPAMAYO_CHECKPOINT_RUN=$CKPT_RUN: no alpamayo2edgesft run of that ID in s3://$GPU_BUCKET/ (its RUN_ID= line)" >&2; exit 1; }
  CK_KEYS=$(aws s3api list-objects-v2 --bucket "$GPU_BUCKET" --prefix "${CK_DIR}model/" \
    --query "Contents[].Key" --output text 2>&1) \
    || { echo "ERROR: cannot list s3://$GPU_BUCKET/${CK_DIR}model/: $(pai_error_code "$CK_KEYS")" >&2; exit 1; }
  CK_N=$(tr '\t' '\n' <<< "$CK_KEYS" | sed -n 's#^.*/model/checkpoint-\([0-9]\{1,6\}\)/config\.json$#\1#p' | sort -n \
    | while read -r n; do tr '\t' '\n' <<< "$CK_KEYS" | grep -q "/model/checkpoint-$n/[^/]*\.safetensors$" && echo "$n"; done | tail -n 1)
  [ -n "$CK_N" ] \
    || { echo "ERROR: ALPAMAYO_CHECKPOINT_RUN=$CKPT_RUN: no model/checkpoint-<N>/ with config.json and weights in s3://$GPU_BUCKET/$CK_DIR (a run that ended before its upload)" >&2; exit 1; }
  CHECKPOINT="${CK_DIR}model/checkpoint-$CK_N"
  echo "checkpoint: s3://$GPU_BUCKET/$CHECKPOINT/ (in place of the weights of nvidia/Alpamayo2-Edge)"
fi
# The plan makes the run's split and the digest of the recipe.json files, which the run checks again before it reads
# the data
RECIPE="" RECIPE_URIS="" RECIPE_DRIVES=""
if [ -n "$RECIPE_NAME" ]; then
  # macOS can have shasum only (the same output form)
  command -v sha256sum >/dev/null 2>&1 || sha256sum() { shasum -a 256 "$@"; }
  RKEYS=$(aws s3api list-objects-v2 --bucket "$GPU_BUCKET" --prefix ncore/ \
    --query "Contents[?ends_with(Key, '/recipe/$RECIPE_NAME/recipe.json')].Key" --output text 2>&1) \
    || { echo "ERROR: cannot list ncore/ of s3://$GPU_BUCKET: $(pai_error_code "$RKEYS")" >&2; exit 1; }
  RKEYS=$(tr '\t' '\n' <<< "$RKEYS" | grep -E '^ncore/.+/recipe/[A-Za-z0-9_-]+/recipe\.json$' | sort)
  [ -n "$RKEYS" ] \
    || { echo "ERROR: no ncore/…/recipe/$RECIPE_NAME/recipe.json in s3://$GPU_BUCKET: $CLI data samples … --format recipe --name $RECIPE_NAME" >&2; exit 1; }
  RTMP=$(mktemp -d) n=0
  while read -r k; do
    n=$((n + 1))
    aws s3api get-object --bucket "$GPU_BUCKET" --key "$k" "$(printf '%s/%03d.json' "$RTMP" "$n")" >/dev/null 2>&1 \
      || { echo "ERROR: cannot read s3://$GPU_BUCKET/$k" >&2; rm -rf "$RTMP"; exit 1; }
    # The register holds up to 2048 characters of the NCore run folders (run.json lists all) and every drive (DRIVE),
    # so that pai data erase --drive finds the run and its checkpoint for any recipe size
    REC_KEY="${k%recipe/*/recipe.json}"
    # A recipe of a datasets/ folder names no drive: the register follows its dataset (ALPAMAYO_RECIPE)
    if [[ "$REC_KEY" == */drive_id=* ]]; then
      d="${REC_KEY#*/drive_id=}"; d="${d%%/*}"
      case " $RECIPE_DRIVES " in *" $d "*) ;; *) RECIPE_DRIVES+="${RECIPE_DRIVES:+ }$d" ;; esac
    fi
    [ $(( ${#RECIPE_URIS} + ${#REC_KEY} + 1 )) -le 2048 ] && RECIPE_URIS+="${RECIPE_URIS:+ }$REC_KEY" \
      || echo "note: the run register names the folders of the first recordings only (2048 characters) and every drive" >&2
    echo "recipe: s3://$GPU_BUCKET/${k%recipe.json}"
  done <<< "$RKEYS"
  # Fail closed: a run whose drives the register cannot name is a run that a drive's erasure would keep
  [ "${#RECIPE_DRIVES}" -le 2048 ] || { rm -rf "$RTMP"
    echo "ERROR: the drives of $RECIPE_NAME do not fit in the run register (2048 characters), so pai data erase --drive could not find this run: make a recipe of fewer drives: nothing launched" >&2
    exit 2; }
  [ -z "$RECIPE_DRIVES" ] || echo "register: $(wc -w <<< "$RECIPE_DRIVES" | tr -d ' ') drive(s) of the recipe (DRIVE), which pai data erase --drive follows"
  "${PYTHON:-python3}" -I "$REPO_DIR/scripts/alpamayo2edge/recipe_split.py" "$RTMP/split.json" --val-day "$RECIPE_VAL" \
    "$RTMP"/[0-9]*.json || { rm -rf "$RTMP"; echo "ERROR: the split of $RECIPE_NAME with val days $RECIPE_VAL (above): nothing launched" >&2; exit 2; }
  RECIPE="$RECIPE_NAME/$(sha256sum "$RTMP"/[0-9]*.json | cut -c1-64 | sort | sha256sum | cut -c1-64)"
  rm -rf "$RTMP"
  [[ "$RECIPE" =~ /[0-9a-f]{64}$ ]] \
    || { echo "ERROR: no sha256 digest of the recipe.json files (sha256sum or shasum): nothing launched" >&2; exit 1; }
fi
# version:script:stage:minutes. The stage is of stacks/layout.py OTHER_ARTIFACTS_STAGES (2 and 2sft share one). The
# minutes are the script's billing guard (shutdown -h +N), the register's completion wait
BENCHES="1:alpamayo1_bench.sh:alpamayo1:180 1.5:alpamayo15_bench.sh:alpamayo15:240
2:alpamayo2super_bench.sh:alpamayo2super:240 2sft:alpamayo2super_sft.sh:alpamayo2super:300
2edge:alpamayo2edge_bench.sh:alpamayo2edge:360 2edgesft:alpamayo2edge_sft.sh:alpamayo2edgesft:780"
SCRIPT="" STAGE="" BENCH_V="" WAIT_MIN=""
if [ -z "$VERSION" ]; then
  # As for the dispatcher: the SCRIPT of code/config/alpamayo_job.env
  SCRIPT=$(aws s3 cp "s3://$GPU_BUCKET/code/config/alpamayo_job.env" - 2>/dev/null \
    | sed -n "s/^SCRIPT=[\"']\{0,1\}\([a-z0-9_]*\.sh\)[\"']\{0,1\}$/\1/p" | tail -n 1)
  SCRIPT="${SCRIPT:-alpamayo15_bench.sh}"
fi
for e in $BENCHES; do
  IFS=: read -r v s st w <<< "$e"
  if [ "$v" = "$VERSION" ] || { [ -z "$VERSION" ] && [ "$s" = "$SCRIPT" ]; }; then
    BENCH_V="$v" SCRIPT="$s" STAGE="$st" WAIT_MIN="$w"
    break
  fi
done
[ -n "$STAGE" ] || { echo "ERROR: code/config/alpamayo_job.env runs $SCRIPT, which is no bench of $CLI launch alpamayo-bench" >&2; exit 1; }
JOB="alpamayo${BENCH_V/./}"   # the register's job: alpamayo1, alpamayo15, alpamayo2, alpamayo2sft, …
# The bench checks the saved state's identity (the same mode, steps and GPU count) before it continues
if [ -n "$RESUME_FROM" ]; then
  RF_DIR=$(. "$REPO_DIR/scripts/run_paths.sh" && pai_find_run artifacts "$STAGE" "$RESUME_FROM" "$GPU_BUCKET") \
    || { echo "ERROR: RESUME_FROM=$RESUME_FROM: no $STAGE run of that ID in s3://$GPU_BUCKET/ (its RUN_ID= line)" >&2; exit 1; }
  RF_SIZE=$(aws s3api head-object --bucket "$GPU_BUCKET" --key "${RF_DIR}resume/state.json" --query ContentLength \
    --output text 2>/dev/null) || RF_SIZE=""
  [[ "$RF_SIZE" =~ ^[1-9][0-9]*$ ]] \
    || { echo "ERROR: RESUME_FROM=$RESUME_FROM: no saved state in s3://$GPU_BUCKET/${RF_DIR}resume/ (the run saved nothing, or it succeeded and released it)" >&2; exit 1; }
  echo "resume: continues the saved state of s3://$GPU_BUCKET/$RF_DIR (the bench checks its identity)"
fi
# The run's label: RUN_TAG, else the first word of ALPAMAYO_ARGS
. "$(dirname "$0")/lib/cost-tags.sh"
pai_run_label
LABEL="${RUN_LABEL:-${BENCH_ARGS%% *}}"
echo "plan: AlpamayoVersion=${VERSION:-<code/config/alpamayo_job.env: $SCRIPT>} AlpamayoArgs=${BENCH_ARGS:-<default>}${GPUS:+ AlpamayoGpus=$GPUS}${SAVE:+ AlpamayoSaveSteps=$SAVE}${RESUME_FROM:+ AlpamayoResumeFrom=$RESUME_FROM}" \
     "${SAMPLES:+AlpamayoSamples=$SAMPLES }${CHECKPOINT:+AlpamayoCheckpoint=$CHECKPOINT }${RECIPE:+AlpamayoRecipe=$RECIPE AlpamayoRecipeVal=$RECIPE_VAL }${FULL:+AlpamayoFull=1 }types=${TYPES_ARR[*]} subnets=${SUBNETS[*]} launch-template=$LT_ID (Spot)"
# The HF token and the licence of the gated PhysicalAI-AV dataset that every bench reads, or the HF token only for a
# sample set, which reads nothing from the dataset (not in the plan, which starts nothing)
CHECK=nvidia/PhysicalAI-Autonomous-Vehicles
{ [ -z "$SAMPLES" ] && [ -z "$RECIPE" ]; } || CHECK=hf
DRY=(); [ "${DRY_RUN:-0}" = 1 ] && DRY=(--dry-run)
[ "${DRY_RUN:-0}" = 1 ] || pai_launch_check "$CLI launch alpamayo-bench" "$CHECK" || exit 1

# allocate checks this computer's clock against S3, then writes the run's records: any failure refuses the start
catalog() { "${PYTHON:-python3}" -I "$REPO_DIR/scripts/run_catalog.py" "$@"; }
if [ "${DRY_RUN:-0}" = 1 ]; then
  RUN=$(catalog new) || { echo "ERROR: no run ID: scripts/run_catalog.py new failed" >&2; exit 1; }
  echo "run ID: $RUN (a preview without a register record; the start gets its own)"
else
  REG_REGION="${SRC_REGION:-$REGION}"
  REG_BUCKET=$(PAI_REGION="$REG_REGION" pai_get datalake bucket) || {
    echo "ERROR: no PhysicalAiAutoDataLake in $REG_REGION (SRC_REGION, the data lake's region): a start needs its register record ($CLI infra deploy PhysicalAiAutoDataLake): nothing launched" >&2
    exit 1; }
  CAT=()
  [ -z "$RESUME_FROM" ] || CAT+=(--param "RESUME_FROM=$RESUME_FROM")
  [ -z "$SAMPLES_S3" ] || CAT+=(--param "ALPAMAYO_SAMPLES=$SAMPLES_S3")
  [ -z "$RECIPE_URIS" ] || CAT+=(--param "ALPAMAYO_RECIPE=$RECIPE_URIS")
  [ -z "$RECIPE_DRIVES" ] || CAT+=(--param "DRIVE=$RECIPE_DRIVES")
  [ -z "$CKPT_RUN" ] || CAT+=(--param "ALPAMAYO_CHECKPOINT_RUN=$CKPT_RUN")
  RUN=$(catalog allocate --bucket "$REG_BUCKET" --lake-region "$REG_REGION" --region "$REGION" --job "$JOB" \
    --stage "$STAGE" --wait-min "$WAIT_MIN" --launcher bin/launch-alpamayo.sh --command "launch alpamayo-bench" \
    --backend ec2 --require-register ${LABEL:+--label "$LABEL"} ${CAT[@]+"${CAT[@]}"}) \
    || { echo "ERROR: no run ID (above): nothing launched" >&2; exit 1; }
fi
RUN_DIR=$(. "$REPO_DIR/scripts/run_paths.sh" && pai_run_dir artifacts "$STAGE" "$RUN") \
  || { echo "ERROR: no run folder for $RUN (above): nothing launched" >&2; exit 1; }
echo "output: s3://$GPU_BUCKET/$RUN_DIR"
pai_cost_tags "$PAI_PROJECT" 7 alpamayo "$RUN" "$LT_ID" "$LABEL" || exit 1
INSTANCE_TAGS="$PAI_TAGS"
[ -n "$VERSION" ] && INSTANCE_TAGS+=",{Key=AlpamayoVersion,Value=$VERSION}"
[ -n "$BENCH_ARGS" ] && INSTANCE_TAGS+=",{Key=AlpamayoArgs,Value=$BENCH_ARGS}"
[ -n "$SAMPLES" ] && INSTANCE_TAGS+=",{Key=AlpamayoSamples,Value=$SAMPLES}"
[ -n "$RECIPE" ] && INSTANCE_TAGS+=",{Key=AlpamayoRecipe,Value=$RECIPE},{Key=AlpamayoRecipeVal,Value=$RECIPE_VAL}"
[ -n "$FULL" ] && INSTANCE_TAGS+=",{Key=AlpamayoFull,Value=1}"
[ -n "$CHECKPOINT" ] && INSTANCE_TAGS+=",{Key=AlpamayoCheckpoint,Value=$CHECKPOINT}"
[ -n "$GPUS" ] && INSTANCE_TAGS+=",{Key=AlpamayoGpus,Value=$GPUS}"
[ -n "$SAVE" ] && INSTANCE_TAGS+=",{Key=AlpamayoSaveSteps,Value=$SAVE}"
[ -n "$RESUME_FROM" ] && INSTANCE_TAGS+=",{Key=AlpamayoResumeFrom,Value=$RESUME_FROM}"
TAG_ARGS=(--tag-specifications "ResourceType=instance,Tags=[$INSTANCE_TAGS]" "ResourceType=volume,Tags=[$PAI_TAGS]"
          "$PAI_SPOT_TAG_SPEC")

for t in "${TYPES_ARR[@]}"; do
  for sn in "${SUBNETS[@]}"; do
    echo "try: $t @ $sn (Spot)"
    # Spot here too, as in the launch template: this stops an unwanted On-Demand start. Version=$Latest: a
    # CloudFormation update does not move the default version, so the instance would start with the old user data.
    if RES=$(aws ec2 run-instances \
      --launch-template "LaunchTemplateId=$LT_ID,Version=\$Latest" \
      --instance-type "$t" \
      --subnet-id "$sn" \
      --instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}' \
      ${DRY[@]+"${DRY[@]}"} "${TAG_ARGS[@]}" \
      --query 'Instances[0].InstanceId' --output text 2>&1); then
      echo "LAUNCHED: $RES ($t @ $sn)"
      # The declared lines (tests/test_run_id_line.py): the run ID, then its folder
      echo "RUN_ID=$RUN"
      echo "RUN_URI=s3://$GPU_BUCKET/$RUN_DIR"
      exit 0
    fi
    code=$(pai_error_code "$RES")
    if [ "${DRY_RUN:-0}" = 1 ] && [ "$code" = DryRunOperation ]; then
      echo "DRY_RUN ok: the request would have succeeded ($t @ $sn); nothing was launched"
      exit 0
    fi
    echo "  → ${code:-error}"
  done
done

echo "no capacity — retry later (e.g. every 15 min)"
exit 1

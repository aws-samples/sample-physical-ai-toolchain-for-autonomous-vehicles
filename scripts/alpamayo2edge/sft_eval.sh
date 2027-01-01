#!/bin/bash
# =============================================================================
# sft_eval.sh — evaluate the Alpamayo 2 Edge SFT recipe as its README does: the base model and every checkpoint, two
# seeds each, then one compare_evaluations against the base (docs/design/alpamayo2-edge.md D11, D14).
#
# A file of its own so that alpamayo2edge_sft.sh runs it under one time limit: the billing guard covers it however
# many checkpoints there are.
#
# Usage: sft_eval.sh <python> <eval-config> <gpus> <base-model-dir> <train-output-dir> <work-dir> <outputs-dir> \
#          [<recipe override> …]
# Output: <outputs-dir>/eval/<label>-seed<seed>/ and <outputs-dir>/comparison.json. Exit 0 only when every run and
#   the comparison ended well.
# =============================================================================
set -uo pipefail
[ $# -ge 7 ] || { echo "usage: sft_eval.sh <python> <eval-config> <gpus> <base> <train-output> <work> <outputs> [override …]" >&2; exit 2; }
PY=$1 CFG=$2 GPUS=$3 BASE=$4 TRAINED=$5 WORK=$6 OUTPUTS=$7
shift 7
[[ "$GPUS" =~ ^[1-9]$ ]] || { echo "sft_eval: GPUS must be 1-9 (got '$GPUS')" >&2; exit 2; }
SEEDS=(42 43)
mkdir -p "$WORK" "$OUTPUTS/eval"
# The base model first, then the checkpoints by step
LABELS=(base) CKPTS=("$BASE")
while read -r d; do
  [ -n "$d" ] && LABELS+=("$d") && CKPTS+=("$TRAINED/$d")
done < <(for p in "$TRAINED"/checkpoint-*/; do [ -d "$p" ] && basename "$p"; done | sort -t- -k2 -n)
[ ${#LABELS[@]} -ge 2 ] || echo "sft_eval: WARNING: no checkpoint in $TRAINED: only the base model is evaluated"

RUNS=() PIDS=() FAILED=0
run_one() {   # <slot> <label> <checkpoint> <seed> [override …]
  local gpu=$1 ckpt=$3 seed=$4 dir="$WORK/$2-seed$4"
  shift 4
  mkdir -p "$dir"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -m alpamayo2edge_sft.evaluate_hf --config-path pkg://alpamayo2edge_sft/configs \
    --config-name "$CFG" "evaluate.eval_ckpt=$ckpt" evaluate.max_eval_steps=-1 "seed=$seed" "$@" \
    "paths.output_dir=$dir" trainer.report_to=none > "$dir/eval.log" 2>&1
}
wait_all() {
  local i
  for i in "${!PIDS[@]}"; do wait "${PIDS[$i]}" || { echo "sft_eval: FAIL ${RUNS[$i]} (its eval.log)"; FAILED=1; }; done
  PIDS=() RUNS=()
}
slot=0
for i in "${!LABELS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    echo "sft_eval: ${LABELS[$i]} seed $seed on GPU $slot"
    run_one "$slot" "${LABELS[$i]}" "${CKPTS[$i]}" "$seed" "$@" &
    PIDS+=($!) RUNS+=("${LABELS[$i]}-seed$seed")
    slot=$((slot + 1))
    [ "$slot" -lt "$GPUS" ] || { wait_all; slot=0; }
  done
done
wait_all

# No find -printf and no associative array: the tests run this file with the bash and find of macOS too
run_dir() {   # <label> <seed>
  find "$WORK/$1-seed$2" -name evaluation_protocol.json 2>/dev/null | sort | head -n 1 | sed 's#/evaluation_protocol\.json$##'
}
for label in "${LABELS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    d=$(run_dir "$label" "$seed")
    dst="$OUTPUTS/eval/$label-seed$seed"
    mkdir -p "$dst"
    cp "$WORK/$label-seed$seed/eval.log" "$dst/" 2>/dev/null
    if [ -n "$d" ]; then
      for f in eval_results.json evaluation_protocol.json trajectory_summary.json; do cp "$d/$f" "$dst/" 2>/dev/null; done
    else
      echo "sft_eval: FAIL $label seed $seed: no evaluation_protocol.json"; FAILED=1
    fi
  done
done

# One call, so that all checkpoints share one event cohort
CMP=(--baseline)
for seed in "${SEEDS[@]}"; do d=$(run_dir base "$seed"); [ -n "$d" ] && CMP+=("$d"); done
NBASE=$(( ${#CMP[@]} - 1 )) N=0
for label in "${LABELS[@]:1}"; do
  C=(--candidate "$label")
  for seed in "${SEEDS[@]}"; do d=$(run_dir "$label" "$seed"); [ -n "$d" ] && C+=("$d"); done
  [ ${#C[@]} -eq $((2 + ${#SEEDS[@]})) ] && CMP+=("${C[@]}") && N=$((N + 1))
done
if [ "$NBASE" -eq ${#SEEDS[@]} ] && [ "$N" -gt 0 ]; then
  "$PY" -m alpamayo2edge_sft.compare_evaluations "${CMP[@]}" --means-only --output "$OUTPUTS/comparison.json" \
    > "$OUTPUTS/eval/comparison.log" 2>&1 || { echo "sft_eval: FAIL compare_evaluations (eval/comparison.log)"; FAILED=1; }
else
  echo "sft_eval: no comparison: it needs both seeds of the base model and of one checkpoint or more"
  [ ${#LABELS[@]} -lt 2 ] || FAILED=1
fi
exit "$FAILED"

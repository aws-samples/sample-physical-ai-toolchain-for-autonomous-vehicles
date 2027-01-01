# shellcheck shell=bash
# =============================================================================
# alpagym.sh — the AlpaGym lines of a plan, one text for every launch path
#
#   . bin/lib/alpagym.sh
#   pai_alpagym_own_scene_warning      # one WARNING line on stderr
#   pai_alpagym_own_scene_check <s3-bucket> <nurec run ID>…   # 1 and an ERROR for a scene of this pipeline's NuRec
#   pai_alpagym_training "the loop"    # what AlpaGym trains (stdout), a WARNING for the smoke experiment (stderr)
#
# AlpaGym runs its own AlpaSim (ALPAGYM_ALPASIM_REF, the commit that upstream AlpaGym pins) on its default NVIDIA
# scenes. The callers print these lines once, before any instance starts.
# =============================================================================
declare -F pai_cli >/dev/null || . "$(dirname "${BASH_SOURCE[0]}")/cli.sh"

# The runner's EXPERIMENT= line is the one copy of the default: AlpaGym's smoke experiment, whose YAML at ALPAGYM_REF
# trains PAI_ALPAGYM_SMOKE_STEPS (cosmos.train.max_num_steps). Check this value when ALPAGYM_REF or the runner's
# default changes (docs/design/pins.md).
PAI_ALPAGYM_RUNNER="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../scripts" 2>/dev/null && pwd)/run_alpagym.sh"
PAI_ALPAGYM_SMOKE_STEPS=1

pai_alpagym_own_scene_warning() {
  echo "WARNING: the sample runs AlpaGym on its default NVIDIA scenes (SCENE_IDS; docs/overview.md \"Tested on AWS\"). The plan refuses a scene of this pipeline's NuRec. To train on NVIDIA scenes: $(pai_cli) launch alpagym without --nurec-run or --nurec-runs" >&2
}

PAI_ALPAGYM_SCENE_WAY_OUT="Train on NVIDIA scenes"

# run_nurec.sh records params.nurec_ref for a NuRec built from its source. An unreadable run.json passes:
# run_alpagym.sh reads the release from the scene itself (own_scene_check_alpagym_nurec).
pai_alpagym_own_scene_check() {
  local b="$1" r ref; shift
  for r in "$@"; do
    ref=$(. "$(dirname "$PAI_ALPAGYM_RUNNER")/run_paths.sh" && d=$(pai_run_dir artifacts nurec "$r") \
      && aws s3 cp "s3://$b/${d}run.json" - 2>/dev/null </dev/null \
      | "${PYTHON:-python3}" -I -c 'import json,sys; print(json.load(sys.stdin)["params"].get("nurec_ref") or "")' 2>/dev/null) || ref=""
    [ -z "$ref" ] || { echo "ERROR: NuRec run $r is a scene of this pipeline's NuRec (${ref:0:12}), which the plan refuses for AlpaGym. $PAI_ALPAGYM_SCENE_WAY_OUT" >&2; return 1; }
  done
}

pai_alpagym_default_experiment() {
  local d
  d=$(sed -n 's/^EXPERIMENT="\${EXPERIMENT:-\([A-Za-z0-9_.-]*\)}".*/\1/p' "$PAI_ALPAGYM_RUNNER" 2>/dev/null)
  [ -n "$d" ] || { echo "ERROR: no default EXPERIMENT in $PAI_ALPAGYM_RUNNER" >&2; return 1; }
  echo "$d"
}

# Resolved as scripts/run_alpagym.sh does. The smoke experiment with no STEPS warns, it does not refuse.
pai_alpagym_training() {
  local d exp from steps
  d=$(pai_alpagym_default_experiment) || return 1
  exp="${EXPERIMENT:-$d}"; from="the runner's default"; [ -z "${EXPERIMENT:-}" ] || from="--experiment"
  if [ -n "${STEPS:-}" ]; then steps="$STEPS (--steps)"
  elif [ "$exp" = "$d" ]; then steps="$PAI_ALPAGYM_SMOKE_STEPS (the experiment's own)"
  else steps="the experiment's own (cosmos.train.max_num_steps of its YAML)"; fi
  echo "AlpaGym trains: experiment $exp ($from), steps $steps"
  [ "$exp" != "$d" ] || [ -n "${STEPS:-}" ] \
    || echo "WARNING: AlpaGym experiment $exp trains $PAI_ALPAGYM_SMOKE_STEPS step: ${1:-the run} is a smoke test of the flow, and a verdict on its weights says nothing about the driver. To train for real: --steps <N>" >&2
}

# shellcheck shell=bash
# =============================================================================
# hf_clips.sh — the plan check of the PhysicalAI-AV clips at their NCore revision
#
#   . bin/lib/hf_clips.sh
#   msg=$(pai_clip_check_stage <stage> <cli>) || die "$msg"               # launch <stage>
#   msg=$(pai_clip_check <cli> <revision or ""> <flag or -> <clip UUID>…) || die "$msg"   # pipeline run, improve
#
# A clip that the run's NCore commit does not have stops the plan and the start before any GPU work. Your own drives'
# clips and the default lists of autolabel-train are not checked. PAI_CLIP_CHECK=0 skips the read (the tests).
# =============================================================================
_PAI_CLIPS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

pai_clip_check() {   # <cli> <revision; empty = the pin> <flag that sets it; - = none> <clip UUID>…
  [ "$#" -gt 3 ] && [ "${PAI_CLIP_CHECK:-1}" != 0 ] || return 0
  "${PYTHON:-python3}" -I "$_PAI_CLIPS_ROOT/bin/lib/hf_clips.py" "$@"
}

pai_clip_check_stage() {   # <stage> <cli>; CLIP_ID, INPUT, TRAIN_CLIPS, EVAL_CLIPS, HF_DATASET_REV and HF_REVISION
  # hf_clips.py splits lists by spaces or commas
  if [ "$1" = autolabel-train ]; then
    [ -z "${TRAIN_CLIPS:-}${EVAL_CLIPS:-}" ] \
      || pai_clip_check "$2" "${HF_REVISION:-}" --hf-revision "${TRAIN_CLIPS:-}" "${EVAL_CLIPS:-}"
    return
  fi
  [ -n "${CLIP_ID:-}" ] || return 0
  case "$1" in
    nurec|transfer-mv|cosmos3|cosmos3-wsm) pai_clip_check "$2" "${HF_DATASET_REV:-}" --hf-dataset-rev "$CLIP_ID" ;;
    transfer|cosmos3-transfer)   # CLIP_ID with INPUT=ncore only (the launcher refuses it without)
      [ "${INPUT:-}" != ncore ] || pai_clip_check "$2" "${HF_DATASET_REV:-}" --hf-dataset-rev "$CLIP_ID" ;;
    autolabel) pai_clip_check "$2" "${HF_REVISION:-}" --hf-revision "$CLIP_ID" ;;
    # Without HF_REVISION the runner takes the auto-label run's commit: only a given revision is checked
    annotation) [ -z "${HF_REVISION:-}" ] || pai_clip_check "$2" "$HF_REVISION" --hf-revision "$CLIP_ID" ;;
  esac
}

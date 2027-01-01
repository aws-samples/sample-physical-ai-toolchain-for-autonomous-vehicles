# shellcheck shell=bash
# =============================================================================
# ncore_lidars.sh — the plan check of the LiDAR of an NCORE_S3 sequence for a LiDAR depth control
#
#   . bin/lib/ncore_lidars.sh
#   msg=$(pai_ncore_lidar_check_stage <stage> <cli>) || die "$msg"   # reads INPUT, NCORE_S3, *_CONTROL, NCORE_LIDAR
#
# A LiDAR depth control renders one LiDAR of the sequence. A sequence without a LiDAR, or with several and no
# NCORE_LIDAR, stops the plan and the start before any GPU work.
# =============================================================================
_PAI_LIDARS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

pai_ncore_lidar_check_stage() {   # <stage> <cli>
  [ -n "${NCORE_S3:-}" ] || return 0
  case "$1" in
    transfer|cosmos3-transfer)
      [ "${INPUT:-}" = ncore ] || return 0
      case "${NCORE_CONTROL:-preset}" in lidar|both) ;; *) return 0 ;; esac ;;
    transfer-mv) [ "${MV_CONTROL:-lidar}" = lidar ] || return 0 ;;
    *) return 0 ;;
  esac
  "${PYTHON:-python3}" -I "$_PAI_LIDARS_ROOT/bin/lib/ncore_lidars.py" "$2" "$1" "$NCORE_S3" "${NCORE_LIDAR:-}"
}

#!/bin/bash
# =============================================================================
# cache-fill.sh — fill the shared cache with CodeBuild, on the GPU side and on the data-lake side (bin/cache_fill.py)
#
#   cache fill [--models default|all|<key>,<key>] [--fill all|models|image|curator|nurec|scenario] [--force] [--yes]
#   cache status [--build <id>]          the latest build of each side, or the given build (read only)
#
# start-build bills build time, downloads from HF and writes to cache/, the data lake and ECR. DRY_RUN=1 only prints
# the plan (docs/design/cache-fill.md D8).
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
case "${1:-run}" in
  run|status) exec "${PYTHON:-python3}" -I bin/cache_fill.py "${1:-run}" ;;
  *) echo "usage: bin/cache-fill.sh [run|status]" >&2; exit 2 ;;
esac

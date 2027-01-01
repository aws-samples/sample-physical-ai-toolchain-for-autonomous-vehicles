# shellcheck shell=bash
# =============================================================================
# nurec_images.sh — the plan check of the NuRec images
#
#   . bin/lib/nurec_images.sh
#   if pai_nurec_image_needed <stage>; then msg=$(pai_nurec_image_check <region> <cli> <stage>) || die "$msg"; fi
#
# `pai cache fill --fill nurec` builds pai-auto/cache/nurec-run and pai-auto/cache/nurec-tools from NuRec's source
# into this account's ECR, tagged with the first 12 hex of NUREC_SRC_REF. The training of nurec uses both images, a
# NuRec renderer the run image. A missing image returns 1 with the line that names the fill. A failed read only warns:
# the runner checks again before it pulls.
# =============================================================================
_PAI_NUREC_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

pai_nurec_image_needed() {   # <stage>; RENDERER from the environment
  case "$1" in
    nurec|nurec-render|nurec-serve|alpasim-env) return 0 ;;
    alpasim) case "${RENDERER:-nurec}" in omnidreams|sim-auto) return 1 ;; esac ;;
    *) return 1 ;;
  esac
}

pai_nurec_image_check() {   # <region> <cli> [<stage>]
  local tag err repo repos=pai-auto/cache/nurec-run
  [ "${3:-}" = nurec ] && repos="pai-auto/cache/nurec-run pai-auto/cache/nurec-tools"
  tag=$("${PYTHON:-python3}" -I "$_PAI_NUREC_ROOT/stacks/pins.py" cache_manifest.json 2>/dev/null \
    | "${PYTHON:-python3}" -I -c 'import json, sys; print(json.load(sys.stdin)["nurec_images"]["commit"][:12])' 2>/dev/null)
  if ! [[ "$tag" =~ ^[0-9a-f]{12}$ ]]; then
    echo "WARNING: cannot read the NuRec commit of pins/ (stacks/pins.py cache_manifest.json): the runner checks the NuRec images" >&2
    return 0
  fi
  for repo in $repos; do
    err=$(aws ecr describe-images --region "$1" --repository-name "$repo" --image-ids "imageTag=$tag" 2>&1 >/dev/null) \
      && continue
    case "$err" in
      *ImageNotFoundException*|*RepositoryNotFoundException*)
        echo "the NuRec image $repo:$tag (built from NuRec's source) is not in ECR of $1: run \`$2 cache fill --fill nurec\` (its plan) and start the fill that it prints"
        return 1 ;;
    esac
    echo "WARNING: cannot check $repo:$tag in ECR (ecr:DescribeImages; the runner checks again)" >&2
  done
}

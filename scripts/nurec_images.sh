#!/bin/bash
# =============================================================================
# nurec_images.sh: the NuRec images that `pai cache fill --fill nurec` builds from source into this account's ECR,
# tagged with the first 12 hex of PIN_NUREC_SRC_REF. Source it after pins.env. NUREC_SRC_REF replaces the pin, but the
# fill builds only the pinned commit. On failure, NUREC_IMAGES_ERR holds the line to print.
# The images never leave the account: never tag or push them for another registry, account or region
# (THIRD_PARTY_LICENSES.md). Only the fill role pushes.
# =============================================================================
NUREC_FILL_CMD="pai cache fill --fill nurec"

nurec_images_refs() {   # run [tools]
  local k ref="${NUREC_SRC_REF:-${PIN_NUREC_SRC_REF:-}}" acct region
  NUREC_IMAGES_ERR=""
  [[ "$ref" =~ ^[0-9a-f]{40}$ ]] \
    || { NUREC_IMAGES_ERR="no NuRec commit (NUREC_SRC_REF, or PIN_NUREC_SRC_REF of pins.env: pai infra deploy PhysicalAiAutoBase)"; return 1; }
  NUREC_IMAGES_TAG=${ref:0:12}
  region="${AWS_DEFAULT_REGION:-${AWS_REGION:-$(aws configure get region 2>/dev/null)}}"
  [[ "$region" =~ ^[a-z]{2}(-[a-z]+)+-[0-9]$ ]] || { NUREC_IMAGES_ERR="no AWS region for the NuRec images in ECR (AWS_DEFAULT_REGION)"; return 1; }
  acct=$(aws sts get-caller-identity --query Account --output text 2>/dev/null) && [[ "$acct" =~ ^[0-9]{12}$ ]] \
    || { NUREC_IMAGES_ERR="cannot read the account (sts get-caller-identity) for the NuRec images in ECR"; return 1; }
  NUREC_IMAGES_REGION=$region NUREC_IMAGES_REGISTRY="$acct.dkr.ecr.$region.amazonaws.com"
  for k in "$@"; do
    case "$k" in
      run) NUREC_RUN_IMAGE="$NUREC_IMAGES_REGISTRY/pai-auto/cache/nurec-run:$NUREC_IMAGES_TAG" ;;
      tools) NUREC_TOOLS_IMAGE="$NUREC_IMAGES_REGISTRY/pai-auto/cache/nurec-tools:$NUREC_IMAGES_TAG" ;;
      *) NUREC_IMAGES_ERR="nurec_images_refs: unknown image '$k' (run|tools)"; return 1 ;;
    esac
  done
}

nurec_images_pull() {   # run [tools]; the ECR login stays for the runner's other pulls
  local k repo tag reg region dk need=() err
  read -ra dk <<< "${NUREC_DOCKER:-sudo docker}"
  nurec_images_refs "$@" || return 1
  tag=$NUREC_IMAGES_TAG reg=$NUREC_IMAGES_REGISTRY region=$NUREC_IMAGES_REGION
  for k in "$@"; do
    case $k in run) repo=pai-auto/cache/nurec-run ;; *) repo=pai-auto/cache/nurec-tools ;; esac   # checked by refs
    if ! err=$(aws ecr describe-images --repository-name "$repo" --image-ids "imageTag=$tag" 2>&1 >/dev/null); then
      case "$err" in
        *ImageNotFoundException*|*RepositoryNotFoundException*)
          NUREC_IMAGES_ERR="the NuRec image $repo:$tag (NuRec $tag, built from source) is not in ECR of $region: run \`$NUREC_FILL_CMD\` (its plan) and start the fill that it prints" ;;
        *) NUREC_IMAGES_ERR="cannot check $repo:$tag in ECR (ecr:DescribeImages): ${err:0:200}" ;;
      esac
      return 1
    fi
    need+=("$reg/$repo:$tag")
  done
  [ "${#need[@]}" -gt 0 ] || return 0
  aws ecr get-login-password | "${dk[@]}" login --username AWS --password-stdin "$reg" >/dev/null 2>&1 \
    || { NUREC_IMAGES_ERR="ECR login for the NuRec images failed"; return 1; }
  for k in "${need[@]}"; do
    timeout 30m "${dk[@]}" pull -q "$k" >/dev/null || { NUREC_IMAGES_ERR="docker pull $k failed"; return 1; }
  done
}

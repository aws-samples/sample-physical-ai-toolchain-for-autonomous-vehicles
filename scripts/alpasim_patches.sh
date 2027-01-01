#!/bin/bash
# =============================================================================
# alpasim_patches.sh — the patches that every use of the pinned AlpaSim commit gets (scripts/patches/,
#   docs/alpasim-patches.md). Source this file.
#   The repository pins an upstream AlpaSim commit and applies only the changes it needs, without a fork. The patches go
#   only on a tree at the pinned commit (ALPASIM_PATCHES_BASE = PIN_ALPASIM_PATCHES_BASE, the same as the default
#   ALPASIM_REF of run_alpasim.sh). On any other commit (ALLOW_UNPINNED=1), they are not applied and a warning shows.
#   Callers: run_alpasim.sh (launch alpasim, Step Functions, Batch, and the scene-edit worktree through
#   scene_edit_tree), cache_fill.sh (alpasim-base in CodeBuild), desktop_setup.sh (~/alpasim on the desktop) and
#   pai-install alpasim-scene-edit.
#   The patches also go into the alpasim-base image (COPY . /repo in the Dockerfile), so the image cache key includes
#   the patches. The ECR tag is <first 12 characters of the commit>[-nodcgm]-patch-<first 12 characters of the patch
#   sha256>. The patch list is the same as stacks/pins.py ALPASIM_PATCHES, and the ECR lifecycle rule of
#   stacks/base_stack.py keeps that tag.
#
#   alpasim_patches_world_model                   Add ALPASIM_WORLD_MODEL_PATCH to the list (a world-model renderer's
#                                                 run), on the pinned base only. Call it before alpasim_patches_fetch.
#   alpasim_patches_harmonizer                    Add ALPASIM_HARMONIZER_PATCH to the list (a HARMONIZER=1 run), the same
#                                                 way.
#   alpasim_patches_fetch <dir>                   Copy the listed patches from s3://$BUCKET/code/scripts/patches/ to <dir>.
#   alpasim_patches_fetch_extra <dir>             Copy there each patch of ALPASIM_EXTRA_PATCHES that the list does not
#                                                 have (run_alpasim.sh: a tree that jobs share).
#   alpasim_patches_restore <AlpaSim tree> <dir>  Reset the files that the patches change to the commit's content
#                                                 (do this before you switch to another commit).
#   alpasim_patches_apply <AlpaSim tree> <dir>    Apply the patches. If they are applied already, do nothing, so
#                                                 another Batch job on the same tree never sees unpatched files. Sets
#                                                 ALPASIM_PATCH_FILES (the applied patches), ALPASIM_PATCH_SUM and
#                                                 ALPASIM_PATCH_TAG (the image tag suffix; empty when not applied).
#   alpasim_patches_image_stale <image> <AlpaSim tree> <dir>
#                                                 True if the target files in /repo of the local image differ from the
#                                                 tree, or if it cannot check them. It runs nothing in the image
#                                                 (docker create + docker cp; docker is ALPASIM_DOCKER, default docker).
# =============================================================================
# The base commit of the patches comes from pins.env: the runners and the desktop load it before they source this
# file. Callers that use only the list (the refresh plan of bin/desktop.sh, scripts/desktop/lib.sh) source this file
# without pins.env, so the source step does not require it; alpasim_patches_apply does. The list holds file names in
# scripts/patches/ of this repository, the same as pins/pins.toml ALPASIM_PATCHES (a test checks this).
# A harness candidate (HARNESS: stacks/sfn_runner/stages.py HARNESS_PINS) gives its own base (ALPASIM_PATCHES_BASE) and
# list (ALPASIM_PATCH_LIST, names separated by spaces; empty for none): the pinned values of its pins/, as the default
# ALPASIM_REF of run_alpasim.sh. Its patches are files of code/scripts/patches/: a new patch file comes with a deploy.
ALPASIM_PATCHES_BASE="${ALPASIM_PATCHES_BASE:-${PIN_ALPASIM_PATCHES_BASE:-}}"
ALPASIM_PATCHES=(alpasim-0fceec9e-wrong-lane.patch alpasim-0fceec9e-ftheta-rectify.patch)
[ -z "${ALPASIM_PATCH_LIST+x}" ] || read -ra ALPASIM_PATCHES <<< "$ALPASIM_PATCH_LIST"
ALPASIM_PATCH_FILES=() ALPASIM_PATCH_SUM="" ALPASIM_PATCH_TAG=""
# The patch that a run of a world-model renderer (RENDERER=omnidreams or sim-auto of run_alpasim.sh) also gets: the
# video-model renderer logs the calibration of its cameras, so that the eval draws the driver's plan on the camera
# video. It is not in ALPASIM_PATCHES (pins/pins.toml), so the NuRec and recorded runs and the approved simulator keep
# their patches and image tag. The image of the longer list has its own cache tag, which the ECR lifecycle rule keeps
# (stacks/base_stack.py alpasim_world_model_tag and ALPASIM_WORLD_MODEL_PATCH, the same name)
ALPASIM_WORLD_MODEL_PATCH=alpasim-0fceec9e-video-model-cameras.patch
# The patch that a run with the NuRec Harmonizer (HARMONIZER=1 of run_alpasim.sh) also gets: NuRec's renderer applies
# its Harmonizer only to a render request that asks for it (RGBRenderRequest.apply_harmonizer). The patch adds the
# field and runtime.renderer.apply_harmonizer, which sets it on each request. It is not
# in ALPASIM_PATCHES either, for the same reason, and its image has its own cache tag (stacks/base_stack.py
# alpasim_harmonizer_tag and ALPASIM_HARMONIZER_PATCH, the same name)
ALPASIM_HARMONIZER_PATCH=alpasim-0fceec9e-harmonizer.patch

alpasim_patches_add() {   # <patch>: add it to the list once
  local p
  # A harness candidate's own base keeps its own list: the patch is for the pinned commit
  [ "$ALPASIM_PATCHES_BASE" = "${PIN_ALPASIM_PATCHES_BASE:-}" ] || return 0
  for p in ${ALPASIM_PATCHES[@]+"${ALPASIM_PATCHES[@]}"}; do [ "$p" != "$1" ] || return 0; done
  ALPASIM_PATCHES+=("$1")
}
alpasim_patches_world_model() { alpasim_patches_add "$ALPASIM_WORLD_MODEL_PATCH"; }
alpasim_patches_harmonizer() { alpasim_patches_add "$ALPASIM_HARMONIZER_PATCH"; }
# A Batch host runs its jobs in turn in the same ~/alpasim, and a job's list may lack a patch that the job before it
# added. With these patches in <dir> (alpasim_patches_fetch_extra), apply resets a tree that one of them does not
# apply to (any version of it is in the tree: their files are not the files of the listed patches), restore puts back
# their files and image_stale compares them.
ALPASIM_EXTRA_PATCHES=("$ALPASIM_WORLD_MODEL_PATCH" "$ALPASIM_HARMONIZER_PATCH")

alpasim_patches_unlisted() {   # each patch of ALPASIM_EXTRA_PATCHES that the list does not have, one per line
  local p q
  for q in "${ALPASIM_EXTRA_PATCHES[@]}"; do
    for p in ${ALPASIM_PATCHES[@]+"${ALPASIM_PATCHES[@]}"}; do [ "$p" != "$q" ] || continue 2; done
    echo "$q"
  done
}

alpasim_patches_fetch() {   # <dir>
  local p
  mkdir -p "$1" || return 1
  for p in ${ALPASIM_PATCHES[@]+"${ALPASIM_PATCHES[@]}"}; do
    [[ "$p" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*\.patch$ ]] || { echo "alpasim patches: '$p' is not a patch file name" >&2; return 1; }
    aws s3 cp "s3://${BUCKET:?}/code/scripts/patches/$p" "$1/$p" --quiet \
      || { echo "alpasim patches: cannot download code/scripts/patches/$p (pai infra deploy PhysicalAiAutoBase; a cache fill reads it only after pai infra deploy PhysicalAiAutoCacheFill)" >&2; return 1; }
  done
}

alpasim_patches_fetch_extra() {   # <dir>
  local p
  mkdir -p "$1" || return 1
  while IFS= read -r p; do
    aws s3 cp "s3://${BUCKET:?}/code/scripts/patches/$p" "$1/$p" --quiet \
      || { echo "alpasim patches: cannot download code/scripts/patches/$p (pai infra deploy PhysicalAiAutoBase)" >&2; return 1; }
  done < <(alpasim_patches_unlisted)
}

alpasim_patches_targets() {   # <dir> -> the files that the patches in <dir> change (relative to the tree, one per line)
  local p
  { for p in ${ALPASIM_PATCHES[@]+"${ALPASIM_PATCHES[@]}"}; do echo "$p"; done; alpasim_patches_unlisted; } \
    | while IFS= read -r p; do [ ! -f "$1/$p" ] || sed -n 's|^diff --git a/\([^ ]*\) b/.*|\1|p' "$1/$p"; done | sort -u
}

alpasim_patches_restore() {   # <AlpaSim tree> <dir>
  local f
  while IFS= read -r f; do
    [ -z "$f" ] || git -C "$1" checkout -q -- "$f" 2>/dev/null || true
  done < <(alpasim_patches_targets "$2")
}

alpasim_patches_apply() {   # <AlpaSim tree> <dir>
  local tree="$1" dir="$2" head p reset=0
  local -a missing=()
  ALPASIM_PATCH_FILES=() ALPASIM_PATCH_SUM="" ALPASIM_PATCH_TAG=""
  # Without a base commit, the compare below sees "another commit" and skips the patches without an error: stop.
  : "${ALPASIM_PATCHES_BASE:?pins.env not loaded (the runner loads it before sourcing alpasim_patches.sh)}"
  head=$(git -C "$tree" rev-parse HEAD 2>/dev/null) || { echo "alpasim patches: $tree is not a git checkout" >&2; return 1; }
  [ "${#ALPASIM_PATCHES[@]}" -gt 0 ] || return 0   # a candidate without patches: nothing to apply, no tag
  for p in "${ALPASIM_PATCHES[@]}"; do
    [ -s "$dir/$p" ] || { echo "alpasim patches: $dir/$p is missing" >&2; return 1; }
  done
  if [ "$head" != "$ALPASIM_PATCHES_BASE" ]; then
    alpasim_patches_restore "$tree" "$dir"
    echo "WARNING: the AlpaSim patches (${ALPASIM_PATCHES[*]}) are for ${ALPASIM_PATCHES_BASE:0:12}, not ${head:0:12}: not applied (docs/alpasim-patches.md)" >&2
    return 0
  fi
  # A patch applied already stays. If a missing one does not apply (a patch changed, or an apply stopped half way), or
  # the tree still has a patch that the list does not have (an earlier job's), reset the files of every patch and
  # apply them all again: the reset also undoes the patches before it.
  while IFS= read -r p; do
    if [ -f "$dir/$p" ] && ! git -C "$tree" apply --check "$dir/$p" >/dev/null 2>&1; then reset=1; fi
  done < <(alpasim_patches_unlisted)
  for p in "${ALPASIM_PATCHES[@]}"; do
    git -C "$tree" apply --reverse --check "$dir/$p" >/dev/null 2>&1 && continue
    missing+=("$p")
    git -C "$tree" apply --check "$dir/$p" >/dev/null 2>&1 || reset=1
  done
  if [ "$reset" = 1 ]; then
    alpasim_patches_restore "$tree" "$dir"
    missing=("${ALPASIM_PATCHES[@]}")
  fi
  for p in ${missing[@]+"${missing[@]}"}; do
    git -C "$tree" apply "$dir/$p" || { echo "alpasim patches: $p does not apply to AlpaSim $head" >&2; return 1; }
  done
  for p in "${ALPASIM_PATCHES[@]}"; do ALPASIM_PATCH_FILES+=("$dir/$p"); done
  ALPASIM_PATCH_SUM=$(cat "${ALPASIM_PATCH_FILES[@]}" | sha256sum | cut -c1-64)
  ALPASIM_PATCH_TAG="-patch-${ALPASIM_PATCH_SUM:0:12}"
}

alpasim_patches_image_stale() {   # <image> <AlpaSim tree> <dir>: 0 = differs or cannot check (remove it), 1 = same
  local img="$1" tree="$2" c f want got stale=1
  local -a d
  read -ra d <<< "${ALPASIM_DOCKER:-docker}"
  c=$("${d[@]}" create --entrypoint /pai-no-exec "$img" 2>/dev/null) || return 0
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    want=$(sha256sum < "$tree/$f" 2>/dev/null | cut -c1-64)
    got=$("${d[@]}" cp "$c:/repo/$f" - 2>/dev/null | tar -xO 2>/dev/null | sha256sum | cut -c1-64)
    [ -n "$want" ] && [ "$got" = "$want" ] || { stale=0; break; }
  done < <(alpasim_patches_targets "$3")
  "${d[@]}" rm -f "$c" >/dev/null 2>&1
  return "$stale"
}

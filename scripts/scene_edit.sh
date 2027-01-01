#!/bin/bash
# =============================================================================
# scene_edit.sh — shared functions for AlpaSim scene editing (SCENE_EDIT=1). Source it.
#   run_alpasim.sh (launch alpasim / Step Functions) and alpasim-drive / pai-install on the desktop share it.
#
#   ASSET_SWAP="4:12,0:7"       replace the look of object 4 with asset 12 of external_assets (launch nurec --harvest)
#                               (the edit_assets RPC of the renderer; the replacement PLY is scaled by ASSET_SWAP_SCALE,
#                               default 1 = no scaling)
#   EXCLUDE_OBJECTS="107,106"   remove objects (out of the traffic simulation, and sunk below the ground in the render)
#   NAV_TEXT="Turn left in 40m" fix the navigation instruction of Alpamayo (1.5) to free text (default: a text
#                               generated from the route)
#
# The patch is for the pinned AlpaSim commit (scripts/patches/alpasim-0fceec9e-scene-edit.patch; AlpaSim is
#   Apache-2.0, modified by Amazon; scripts/patches/NOTICE).
# The default path (no SCENE_EDIT) does not change: the patch goes into a separate directory (a git worktree), not
#   ~/alpasim, and the alpasim-base image gets a separate tag (alpasim-base:<version>-scene-edit-<first 12 sha256
#   characters of the applied patches>). The worktree starts from a commit, so the patches that the pinned commit
#   always gets (scripts/alpasim_patches.sh; ~/alpasim has them too) are applied again here (the later arguments of
#   scene_edit_tree).
#   AlpaSim RENDERER=recorded (scripts/log_replay.sh) also runs on the same patched tree and tag (without edit
#   overrides).
#
#   scene_edit_enabled                     true if SCENE_EDIT=1
#   scene_edit_validate <driver>           check the inputs (stop before any GPU use and before any download)
#   scene_edit_tree <alpasim> <dest> <patch> [<patch>…]   make a worktree at <dest> from the HEAD of <alpasim> and
#                                          apply the patches (idempotent). The later patches are the ones that the
#                                          pinned commit always gets (scripts/alpasim_patches.sh)
#   scene_edit_image <alpasim_dir>         set SCENE_EDIT_IMAGE (the tag of the patched alpasim-base)
#   scene_edit_wizard_args <alpasim_dir>   set SCENE_EDIT_ARGS (the wizard overrides) and SCENE_EDIT_IMAGE
#   scene_edit_prepare_usdz <usdz> <tool>  USDZ of a NuRec scene of this pipeline: check the IDs and scale the
#                                          replacement PLYs (in the run's copy only)
# Details and what the patch changes: docs/alpasim-scene-edit.md
# =============================================================================
# The AlpaSim commit that the patch is for (PIN_SCENE_EDIT_BASE; the same as the default ALPASIM_REF). The runners
# and the desktop load pins.env before they source this file. bin/run-gpu.sh sources it only for the checks, so the
# load does not require it (scene_edit_tree does).
SCENE_EDIT_BASE="${PIN_SCENE_EDIT_BASE:-}"
SCENE_EDIT_PATCH_NAME=alpasim-0fceec9e-scene-edit.patch
SCENE_EDIT_MARKER=.pai-scene-edit
# Only the Alpamayo (1.5) drivers read nav_text (Alpamayo (1), VaVAM and manual driving do not; the patch refuses
# Alpamayo 2)
SCENE_EDIT_NAV_DRIVERS="alpamayo1_5 alpamayo1_5_cfg_guidance alpamayo1_5_1cam"
type phase >/dev/null 2>&1 || phase() { echo "[scene-edit] $*"; }

scene_edit_enabled() { [ "${SCENE_EDIT:-0}" = 1 ]; }

# Regular expressions for the checks (pass them to [[ =~ ]] in a variable). A track ID is an ID of
# sequence_tracks.json (mostly digits).
SCENE_EDIT_SWAP_RE='^[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+(,[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+)*$'
SCENE_EDIT_IDS_RE='^[A-Za-z0-9_.-]+(,[A-Za-z0-9_.-]+)*$'
# NAV_TEXT: only characters that cannot form Hydra quotes, an OmegaConf interpolation (${…}) or shell special
# characters ("Turn left in 40m" and similar)
SCENE_EDIT_NAV_RE='^[A-Za-z0-9 ,.:;!?()/%+-]{1,160}$'
SCENE_EDIT_SCALE_RE='^[0-9]{1,2}([.][0-9]{1,3})?$'

scene_edit_validate() {   # <driver>
  local drv="${1:-}" p o r seen=" "
  case "${SCENE_EDIT:-0}" in 0|1) ;; *) phase "FAIL: SCENE_EDIT must be 0 or 1 (got '${SCENE_EDIT:-}')"; return 1 ;; esac
  if ! scene_edit_enabled; then
    # Default path: do nothing. If only edit values are passed, stop (so that a typo is not silently ignored).
    # Same rule as stacks/sfn_runner/stages.py scene_edit_errors: ASSET_SWAP_SCALE is also an edit value.
    [ -z "${ASSET_SWAP:-}${EXCLUDE_OBJECTS:-}${NAV_TEXT:-}${ASSET_SWAP_SCALE:-}" ] && return 0
    phase "FAIL: ASSET_SWAP / EXCLUDE_OBJECTS / NAV_TEXT / ASSET_SWAP_SCALE need SCENE_EDIT=1"; return 1
  fi
  [ -n "${ASSET_SWAP:-}${EXCLUDE_OBJECTS:-}${NAV_TEXT:-}" ] \
    || { phase "FAIL: SCENE_EDIT=1 needs ASSET_SWAP, EXCLUDE_OBJECTS or NAV_TEXT"; return 1; }
  if [ -n "${ASSET_SWAP:-}" ]; then
    [[ "$ASSET_SWAP" =~ $SCENE_EDIT_SWAP_RE ]] \
      || { phase "FAIL: ASSET_SWAP='$ASSET_SWAP' (expected original:replacement[,original:replacement])"; return 1; }
    for p in ${ASSET_SWAP//,/ }; do
      o="${p%%:*}"; r="${p#*:}"
      [ "$o" != "$r" ] || { phase "FAIL: ASSET_SWAP $p swaps a track with itself"; return 1; }
      [[ "$seen" != *" $o "* ]] || { phase "FAIL: ASSET_SWAP swaps track $o more than once"; return 1; }
      seen+="$o "
    done
  fi
  if [ -n "${EXCLUDE_OBJECTS:-}" ]; then
    [[ "$EXCLUDE_OBJECTS" =~ $SCENE_EDIT_IDS_RE ]] \
      || { phase "FAIL: EXCLUDE_OBJECTS='$EXCLUDE_OBJECTS' (expected id[,id])"; return 1; }
    for o in ${EXCLUDE_OBJECTS//,/ }; do
      [[ "$seen" != *" $o "* ]] || { phase "FAIL: track $o is both swapped and excluded"; return 1; }
    done
  fi
  if [ -n "${NAV_TEXT:-}" ]; then
    [[ "$NAV_TEXT" =~ $SCENE_EDIT_NAV_RE ]] \
      || { phase "FAIL: NAV_TEXT must be 1-160 characters of letters, digits, spaces and , . : ; ! ? ( ) / % + -"; return 1; }
    [[ " $SCENE_EDIT_NAV_DRIVERS " == *" $drv "* ]] \
      || { phase "FAIL: NAV_TEXT needs an Alpamayo (1.5) driver ($SCENE_EDIT_NAV_DRIVERS), got DRIVER=$drv"; return 1; }
  fi
  if [ -n "${ASSET_SWAP_SCALE:-}" ]; then
    [[ "$ASSET_SWAP_SCALE" =~ $SCENE_EDIT_SCALE_RE ]] && awk -v s="$ASSET_SWAP_SCALE" 'BEGIN { exit !(s >= 0.1 && s <= 10) }' \
      || { phase "FAIL: ASSET_SWAP_SCALE='$ASSET_SWAP_SCALE' (a number from 0.1 to 10; 1 = no scaling)"; return 1; }
    # The scale applies only to the replacement PLYs (as asset_swap_scale without asset_swap in
    # scripts/alpasim_batch.py)
    [ -n "${ASSET_SWAP:-}" ] || { phase "FAIL: ASSET_SWAP_SCALE needs ASSET_SWAP (it scales the swap assets only)"; return 1; }
  fi
  return 0
}

scene_edit_sha() { sha256sum "$1" 2>/dev/null | cut -c1-64; }

scene_edit_tree() {   # <alpasim clone> <worktree to make> <patch> [<patch always applied>…]
  local src="$1" dest="$2" patch="$3" head sum want p
  shift 3
  : "${SCENE_EDIT_BASE:?pins.env not loaded (the runner loads it before sourcing scene_edit.sh)}"
  [ -s "$patch" ] || { phase "FAIL: scene-edit patch $patch missing"; return 1; }
  for p in "$@"; do [ -s "$p" ] || { phase "FAIL: AlpaSim patch $p missing"; return 1; }; done
  head=$(git -C "$src" rev-parse HEAD 2>/dev/null) || { phase "FAIL: $src is not a git checkout"; return 1; }
  [ "$head" = "$SCENE_EDIT_BASE" ] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
    || { phase "FAIL: the scene-edit patch is for AlpaSim $SCENE_EDIT_BASE, not $head (ALLOW_UNPINNED=1 to try anyway)"; return 1; }
  # The key of the marker and the image tag is the sha256 of all applied patches (with only the scene-edit patch,
  # its own sha256)
  sum=$(cat "$patch" "$@" | sha256sum | cut -c1-64); want="$head $sum"
  if [ "$(cat "$dest/$SCENE_EDIT_MARKER" 2>/dev/null)" = "$want" ] && [ "$(git -C "$dest" rev-parse HEAD 2>/dev/null)" = "$head" ]; then
    phase "scene edit: reusing $dest (AlpaSim ${head:0:12} + patch ${sum:0:12})"
    scene_edit_dockerfile "$src" "$dest"; return
  fi
  # Rebuild (drop a worktree with older patches or another commit; never touch ~/alpasim itself)
  git -C "$src" worktree remove --force "$dest" >/dev/null 2>&1; rm -rf "$dest"; git -C "$src" worktree prune
  git -C "$src" worktree add -q --detach "$dest" "$head" || { phase "FAIL: git worktree add $dest"; return 1; }
  git -C "$dest" lfs pull >/dev/null 2>&1 || true
  git -C "$dest" apply --check "$patch" 2>/tmp/scene-edit-apply.err \
    || { cat /tmp/scene-edit-apply.err; phase "FAIL: scene-edit patch does not apply to AlpaSim $head"; return 1; }
  git -C "$dest" apply "$patch" || { phase "FAIL: git apply $patch"; return 1; }
  for p in "$@"; do
    git -C "$dest" apply --check "$p" 2>/tmp/scene-edit-apply.err \
      || { cat /tmp/scene-edit-apply.err; phase "FAIL: AlpaSim patch $p does not apply to AlpaSim $head"; return 1; }
    git -C "$dest" apply "$p" || { phase "FAIL: git apply $p"; return 1; }
  done
  echo "$want" > "$dest/$SCENE_EDIT_MARKER"
  phase "scene edit: AlpaSim ${head:0:12} + patch ${sum:0:12} in $dest"
  scene_edit_dockerfile "$src" "$dest"
}

# The worktree starts from a commit, so its Dockerfile is upstream's (with NVIDIA DCGM / dcgm-exporter). Copy the
# Dockerfile of the original clone (the version without DCGM from run_alpasim.sh and desktop_setup.sh; reason:
# scripts/alpasim_dockerfile.py) each time, so that the patched image follows the same rule (the patches do not touch
# the Dockerfile).
scene_edit_dockerfile() {   # <alpasim clone> <worktree>
  [ -f "$1/Dockerfile" ] || return 0
  cp "$1/Dockerfile" "$2/Dockerfile" || { phase "FAIL: cannot copy $1/Dockerfile into $2 (DCGM removal)"; return 1; }
}

# "a,b" -> "['a','b']" (a Hydra list of strings; the values are checked and contain no quotes)
scene_edit_hydra_list() { local IFS=, x out=""; for x in $1; do out+="${out:+,}'$x'"; done; echo "[$out]"; }

scene_edit_image() {   # <patched AlpaSim directory>
  local dir="$1" ver sum
  sum=$(cut -d' ' -f2 "$dir/$SCENE_EDIT_MARKER" 2>/dev/null)
  [ -n "$sum" ] || { phase "FAIL: $dir is not a scene-edit tree (no $SCENE_EDIT_MARKER)"; return 1; }
  ver=$(sed -n 's/^version *= *"\(.*\)"/\1/p' "$dir/pyproject.toml" | head -1)
  # The patch is part of the image (COPY . /repo), so it needs a tag other than the unpatched image (which
  # pull_policy=missing reuses)
  SCENE_EDIT_IMAGE="alpasim-base:${ver:-0}-scene-edit-${sum:0:12}"
}

scene_edit_wizard_args() {   # <patched AlpaSim directory>
  SCENE_EDIT_ARGS=(); SCENE_EDIT_IMAGE=""
  scene_edit_enabled || return 0
  scene_edit_image "$1" || return 1
  SCENE_EDIT_ARGS+=("defines.base_image=$SCENE_EDIT_IMAGE")
  # Not keys of base_config.yaml, so ++ (add or override). scene_edit_validate checked the values.
  [ -n "${ASSET_SWAP:-}" ] \
    && SCENE_EDIT_ARGS+=("++runtime.simulation_config.asset_replacements=$(scene_edit_hydra_list "$ASSET_SWAP")")
  [ -n "${EXCLUDE_OBJECTS:-}" ] \
    && SCENE_EDIT_ARGS+=("++runtime.simulation_config.excluded_object_ids=$(scene_edit_hydra_list "$EXCLUDE_OBJECTS")")
  [ -n "${NAV_TEXT:-}" ] && SCENE_EDIT_ARGS+=("++driver.model.nav_text='$NAV_TEXT'")
  return 0
}

scene_edit_prepare_usdz() {   # <USDZ of the NuRec scene (the run's copy)> <scene_edit_usdz.py>
  local usdz="$1" tool="$2" scale="${ASSET_SWAP_SCALE:-1}" srcs
  scene_edit_enabled && [ -n "${ASSET_SWAP:-}${EXCLUDE_OBJECTS:-}" ] || return 0
  python3 -I "$tool" check "$usdz" --swap "${ASSET_SWAP:-}" --exclude "${EXCLUDE_OBJECTS:-}" \
    || { python3 -I "$tool" assets "$usdz" || true; phase "FAIL: scene edit IDs do not match the scene (table above)"; return 1; }
  [ -n "${ASSET_SWAP:-}" ] || return 0
  if awk -v s="$scale" 'BEGIN { exit !(s == 1) }'; then phase "scene edit: asset PLYs not rescaled (ASSET_SWAP_SCALE=1)"; return 0; fi
  # Scale only the replacement PLYs (right of ":"). Skip a track that is already scaled.
  srcs=$(tr ',' '\n' <<<"$ASSET_SWAP" | cut -d: -f2 | sort -u | paste -sd, -)
  python3 -I "$tool" scale "$usdz" --tracks "$srcs" --scale "$scale" \
    || { phase "FAIL: could not rescale the swap assets $srcs"; return 1; }
}

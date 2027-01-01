#!/bin/bash
# =============================================================================
# run_cosmos3.sh: the Cosmos 3 GPU stage (docs/design/cosmos3.md D4). MODE selects the work. The modes share one
# checkout, the envs, the offline user that runs the third-party code and the run.json layout. A run writes to
# <run>/ = s3://$BUCKET/runs/stage=cosmos3/dt=<dt>/run_id=<RUN_ID>/: summary.json, run.json, cosmos3.log and the
# outputs of its mode
#
# MODE=predict (default, launch cosmos3, D5): Cosmos3-Nano (video2video) continues the 1 s before CONTEXT_END_S of a
#   real clip with a preset event
#   Inputs: one of CLIPS="s3://<bucket>/clips|datasets/….mp4 …" | CLIP_ID=<UUID> [HF_DATASET_REV] |
#   NCORE_S3=s3://<bucket>/datasets/…/. NCORE_CAMERA / CONTEXT_END_S=1-19 / PRESET (scripts/cosmos3_presets/, up to 4,
#   default cut_in) / SEED / NUM_STEPS / GUIDANCE / OFFLOAD_GUARDRAIL=0|1 / QUALITY_GATE=0|1 / NEGATIVE_PROMPT_S3
#   Spot interruption: start again with the same RUN_ID (class 3 of docs/design/spot-resume.md D1)
# MODE=wsm (launch cosmos3-wsm, D6): the map of a NuRec sample USDZ and a PhysicalAI-AV NCore clip -> RDS-HQ
#   (ncore_to_rds_hq.py) -> map alignment, review images, RDS-HQ write and validate_clip (rds_hq_write.py) -> the
#   NVIDIA WSM renderer
#   Inputs: CLIP_ID=<UUID> / HF_DATASET_REV / NCORE_START_S=0-10 / MV_VIEWS (ncore_plan.py VIEWS, default all 7) /
#   WSM_V3=0|1 (also controls/wsm3/ for Cosmos (Transfer 2.5) multiview). Runner only: MAP_DATASET_REV / MAP_ALIGN_MAX_M
#   Or SCENARIO_RUN=<a kept pai scenario preview> (route b of docs/scenario-builder.md), or NCORE_S3=<an NCore
#   sequence of your own drive> with SCENE_MAP=<its map.xodr under datasets/>
#   Outputs: map-alignment.json, rds-hq/, validation.json, controls/ and, for a clip, review/
# MODE=auto (launch cosmos3-auto, D7): the control videos of a WSM run (WSM_RUN) and a caption per view
#   (CAPTIONS_S3) -> Cosmos3-Nano-Transfer-Auto (text2video, 7 views, 720p, 297 frames, 8 GPUs). LIDAR_OUT=1 also
#   makes the LiDAR, with point clouds for POINTS_S3 of launch autolabel
#   Inputs: WSM_RUN (required) / CAPTIONS_S3=s3://<bucket>/datasets/…/ (one <camera>.json per view. Required for a
#   clip's WSM run. A scenario's default is its requested description) / PRESET (scripts/cosmos3_presets/auto/,
#   default night_rain) / SEED / GUIDANCE / OFFLOAD_GUARDRAIL=0|1 / LIDAR_OUT=0|1 / NEGATIVE_PROMPT_S3
# MODE=caption (launch cosmos3-caption): the Cosmos3-Nano reasoner captions the clips of Stage 3b
#   (containers/curation/caption.py) with the same settings, next to the Cosmos-Reason1-7B captions, for the operator
#   Inputs: CLIPS_PREFIX=clips/source=<s>/drive_id=<drive>/window=4s / CAMERA (both required) / MAX_CLIPS /
#   OFFLOAD_GUARDRAIL=0|1
#   Outputs: captions.json, compare.json and compare.md
# MODE=transfer (launch cosmos3-transfer, D4): the second transfer model of Stage 5 (Cosmos (Transfer 2.5) stays the
#   default until an A/B comparison decides). The presets of scripts/transfer_presets/ through the Nano transfer, with
#   edge, blur and LiDAR depth controls. Only scripts/cosmos3/transfer_map.py maps the presets
#   Inputs: one of CLIPS=… | INPUT=ncore CLIP_ID=<UUID> [HF_DATASET_REV] | INPUT=ncore NCORE_S3=…. NCORE_CAMERA /
#   NCORE_START_S / NCORE_SECONDS=1-20 (16 fps) / NCORE_CONTROL=preset|lidar|both / NCORE_LIDAR / NCORE_OUT=0|1
#   (operator data only) / PRESET (default real2real_snow, up to 4) / PROMPT_TEXT / SEED / NUM_STEPS / GUIDANCE /
#   OFFLOAD_GUARDRAIL=0|1 / QUALITY_GATE=0|1
# Guardrail: on, as NVIDIA provides it (the framework's text check and face blur at the pinned commit, design D2). No
#   setting turns it off. The runner checks the prompts with raise_on_error=True before the generation and uploads
#   outputs only with the guardrail evidence. Caption: text only. Transfer, and auto with LIDAR_OUT=1: the runner
#   blurs the videos and uploads only the blurred ones. Without scripts/cosmos3/framework-interface.json or
#   wsm-requirements.txt (D10), the run stops at once
# Negative prompt (D5, D7): the NVIDIA text, less the negative_prompt_drop clauses of a Transfer-Auto preset (an
#   unknown clause stops the run). A prediction request has none, so the framework default applies.
#   NEGATIVE_PROMPT_S3 replaces it for all presets and must pass the same text check
# The run writes only to runs/stage=cosmos3/ (Cosmos3InstanceRole, stacks/cosmos3_stack.py)
# WARNING: everything made from PhysicalAI-AV and the NuRec maps is confidential under the dataset licence
#    (THIRD_PARTY_LICENSES.md). Keep it in the artifacts bucket (private) and on the desktop only
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
MODE="${MODE:-predict}"
CLIP_ID="${CLIP_ID:-}"
SCENARIO_RUN="${SCENARIO_RUN:-}"
SCENE_MAP="${SCENE_MAP:-}"
NCORE_START_S="${NCORE_START_S:-0}"
# = transfer_map.py NCORE_FPS (= ncore_plan.SV_FPS), so the run reads the same frames as Cosmos (Transfer 2.5). A test
# compares them.
XFER_NCORE_FPS=16
WSM_V3="${WSM_V3:-0}"
NUREC_HF_DATASET=nvidia/PhysicalAI-Autonomous-Vehicles-NuRec
MAP_RELEASE=26.04_release   # = RELEASE of scripts/cosmos3/usdz_map.py
# The maximum offset of the two ego trajectories, in m (= wsm_scene.py MAP_ALIGN_MAX_M, docs/design/cosmos3.md check 8)
MAP_ALIGN_MAX_M="${MAP_ALIGN_MAX_M:-0.5}"
WSM_REL=.agents/skills/cookbooks/cosmos3/simulation/auto/wsm   # the renderer tree (OpenMDW-1.1, wsm/LICENSE)
# The inputs of each mode have the value rules of stacks/sfn_runner/stages.py. Predict:
CLIPS="${CLIPS:-}"
NCORE_S3="${NCORE_S3:-}"
NCORE_CAMERA="${NCORE_CAMERA:-camera_front_wide_120fov}"
CONTEXT_END_S="${CONTEXT_END_S:-2}"
OFFLOAD_GUARDRAIL="${OFFLOAD_GUARDRAIL:-0}"
QUALITY_GATE="${QUALITY_GATE:-1}"
# = COSMOS3_CLIP_PREFIXES of stages.py, the prefixes that Cosmos3InstanceRole reads
CLIP_PREFIXES="clips/ datasets/"
# Caption (plan.py caption-budget sets the MAX_CLIPS default)
CLIPS_PREFIX="${CLIPS_PREFIX:-}"
CAMERA="${CAMERA:-}"
MAX_CLIPS="${MAX_CLIPS:-}"
# Auto
WSM_RUN="${WSM_RUN:-}"
CAPTIONS_S3="${CAPTIONS_S3:-}"
LIDAR_OUT="${LIDAR_OUT:-0}"
# Negative prompt. NEG_MAX_BYTES = stages.py NEGATIVE_PROMPT_MAX_BYTES = plan.py NEGATIVE_OVERRIDE_MAX_BYTES.
NEGATIVE_PROMPT_S3="${NEGATIVE_PROMPT_S3:-}"
NEG_MAX_BYTES=4000

# Only the starter of the run sets RUN_ID
RUN_ID="${RUN_ID:-}"
# root owns the work directory (0755): the offline processes (FWUSER) read it and write only where allowed.
# PAI_SCRATCH = the NVMe instance store (stacks/sfn_runner/instance_store.sh), else /opt.
W="${PAI_SCRATCH:-/opt}/cosmos3"
install -d -m 0755 "$W" "$W/out"
# Outside the root home (0700), so that the offline processes can run the venvs
export UV_PYTHON_INSTALL_DIR="$W/uv-python"
LOG=$W/cosmos3.log
exec > >(tee -a "$LOG") 2>&1
# The user data's billing guard is shutdown -h +UD_GUARD_MIN. WSM sets its own 10 minutes before it, the other modes
# their plan.py budget plus GUARD_EXTRA_MIN (stages.py GUARD_EXTRA_STAGES).
[[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch cosmos3)"; sudo shutdown -h +2; exit 1; }
GUARD_EXTRA="${GUARD_EXTRA_MIN:-0}"
[[ "$GUARD_EXTRA" =~ ^-?[0-9]{1,4}$ ]] || { echo "FAIL: GUARD_EXTRA_MIN=$GUARD_EXTRA: expected whole minutes"; sudo shutdown -h +2; exit 1; }
# GUARD_MIN = budget + GUARD_EXTRA, at least 10 minutes
budget_guard() { GUARD_MIN=$(( GUARD_MIN + GUARD_EXTRA > 10 ? GUARD_MIN + GUARD_EXTRA : 10 )); }
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch cosmos3)"; sudo shutdown -h +2; exit 1; }
# The run's folder: the only one its role writes (scripts/run_paths.sh, layout.py)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts cosmos3 "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID mode=$MODE output=$S3/"
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin cosmos3 "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/cosmos3.log" --quiet || true; }
RAY_BIN=""
RAY_TOKEN=$W/ray-auth-token   # 0600, never in a log or argv
bg_stop() {
  [ -z "$RAY_BIN" ] || "$RAY_BIN" stop --force >/dev/null 2>&1
  rm -f "$RAY_TOKEN"
  RAY_BIN=""; return 0
}
trap 'RC_EXIT=$?; phase "EXIT trap"; bg_stop; run_manifest_finish "$RC_EXIT"; aws s3 cp "$LOG" "$S3/cosmos3.log" --quiet; sudo shutdown -h +2' EXIT
fail() { phase "FAIL: $*"; exit 1; }
retry3() { local i; for i in 1 2 3; do "$@" && return 0; sleep 15; done; return 1; }
# The pins, read after the billing guard and the trap (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || fail "no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)"
rm -f "$PINS_ENV"
# A moving ref of the NCore clips or NuRec maps only with ALLOW_UNPINNED=1
HF_DATASET_REV="${HF_DATASET_REV:-$PIN_HF_DATASET_REV}"
MAP_DATASET_REV="${MAP_DATASET_REV:-$PIN_MAP_DATASET_REV}"
# The WSM renderer and rds_hq_io. wsm-requirements.txt is for this commit.
COSMOS_FRAMEWORK_REPO=https://github.com/NVIDIA/cosmos-framework.git
COSMOS_FRAMEWORK_REF="${COSMOS_FRAMEWORK_REF:-$PIN_COSMOS_FRAMEWORK_REF}"
# The guardrail text model. The framework reads it without a revision, so refs/main of the local HF cache points to
# this one (D10). The Nano and Cosmos-Guardrail1 revisions are in scripts/cache_manifest.json.
QWEN3GUARD_REV="${QWEN3GUARD_REV:-$PIN_QWEN3GUARD_REV}"
# The RGB VAE of Nano and Transfer-Auto, at the revision of the framework's registry (Wan2.2/vae)
WAN_VAE_REPO=Wan-AI/Wan2.2-TI2V-5B WAN_VAE_FILE=Wan2.2_VAE.pth
WAN_VAE_REV="${WAN_VAE_REV:-$PIN_WAN_VAE_REV}"

TOOLS=$W/tools
mkdir -p "$TOOLS"
fetch_tools() {   # <a directory (ending in '/') or a file under scripts/>…
  local p
  for p in "$@"; do
    if [[ "$p" == */ ]]; then aws s3 cp "s3://$BUCKET/code/scripts/$p" "$TOOLS/$p" --recursive --quiet
    else aws s3 cp "s3://$BUCKET/code/scripts/$p" "$TOOLS/$p" --quiet; fi \
      || fail "cannot download scripts/${p%/} (pai infra deploy PhysicalAiAutoBase)"
  done
}
apt_need() {   # <package>… (waits for another apt to end)
  sudo apt-get -o DPkg::Lock::Timeout=600 update -q >/dev/null
  sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q "$@" >/dev/null \
    || fail "apt-get install $*"
}

# No LFS files: at the pinned commit, they are only doc images and example data
FW=$W/cosmos-framework
framework_checkout() {
  export GIT_LFS_SKIP_SMUDGE=1
  { git init -q "$FW" && git -C "$FW" remote add origin "$COSMOS_FRAMEWORK_REPO" \
      && retry3 git -C "$FW" fetch -q --depth 1 origin "$COSMOS_FRAMEWORK_REF" \
      && git -C "$FW" -c advice.detachedHead=false checkout -q FETCH_HEAD \
      && [ "$(git -C "$FW" rev-parse HEAD)" = "$COSMOS_FRAMEWORK_REF" ]; } \
    || fail "cannot check out $COSMOS_FRAMEWORK_REPO at $COSMOS_FRAMEWORK_REF"
  unset GIT_LFS_SKIP_SMUDGE
  run_record code cosmos-framework "$COSMOS_FRAMEWORK_REPO" "$COSMOS_FRAMEWORK_REF"
}

# The renderer venv: only the hash-pinned wsm-requirements.txt (for CPython 3.12), and no --seed (no unpinned pip).
# calmsize and antlr4-python3-runtime have only an sdist (D10): they build with the lock's setuptools and wheel.
WSM_DIR=$FW/$WSM_REL WSM_VENV=$W/wsm-venv
wsm_venv() {
  local lock="$TOOLS/cosmos3/wsm-requirements.txt" py="$WSM_VENV/bin/python" build="$W/wsm-build-requirements.txt"
  { awk '/^(setuptools|wheel)==/ { p = 1 } p { print; if (!/\\$/) p = 0 }' "$lock" > "$build" \
      && grep -q '^setuptools==' "$build" && grep -q '^wheel==' "$build" \
      && uv venv -q --python 3.12 "$WSM_VENV" \
      && uv pip install -q --python "$py" --require-hashes --no-deps --only-binary=:all: -r "$build" \
      && timeout 30m uv pip install -q --python "$py" --require-hashes --no-build-isolation \
           --only-binary=:all: --no-binary=calmsize --no-binary=antlr4-python3-runtime -r "$lock" \
      && uv pip install -q --python "$py" --no-deps --no-build-isolation "$WSM_DIR"; } \
    || fail "renderer environment (scripts/cosmos3/wsm-requirements.txt with --require-hashes, wheels only but calmsize and antlr4-python3-runtime, then $WSM_REL without deps)"
}

WC=("$TOOLS/cosmos3/wsm_controls.py")

# Print the path of an HF snapshot at a pinned revision in $HUB (only <file> if given)
hf_snapshot() {   # <repo> <revision> [<file>]
  local snap
  snap=$(timeout 60m uvx --with "huggingface_hub[hf_xet]==$PIN_HF_HUB_VERSION" python -I -c '
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], cache_dir=sys.argv[3], allow_patterns=sys.argv[4:] or None))
' "$1" "$2" "$HUB" ${3:+"$3"} | tail -1)
  [ -n "$snap" ] && [ -d "$snap" ] && [ "$(basename "$snap")" = "$2" ] && { [ -z "${3:-}" ] || [ -f "$snap/$3" ]; } || return 1
  echo "$snap"
}

# The framework's own hf CLI env, made here with the network: the offline processes use it but cannot make it (D10)
hf_cli_env() {   # [uv cache] (default $W/uv-cache)
  local cache=${1:-$W/uv-cache}
  ( cd "$FW" && UV_PROJECT_ENVIRONMENT="$W/hf-cli-env" UV_CACHE_DIR="$cache" timeout 10m \
      uv sync -q --locked --no-default-groups --python 3.13 --project cosmos_framework/utils/hf_cli ) \
    || fail "uv sync --locked of the framework's hf CLI (cosmos_framework/utils/hf_cli, above)"
}

# Third-party code (framework, renderer) runs in a network namespace with loopback only (design D2): its listeners
# (torchrun, NCCL / Gloo) stay inside, and it cannot reach IMDS, S3 or HF. An interface other than lo stops the run.
# It runs as FWUSER (no capabilities, no groups, no_new_privs), so only the memory lock limit is raised (NCCL, EFA).
# Its left-over processes stop before the runner reads what they wrote.
FWUSER=pai-fw FWHOME=$W/fw-home
offline() {   # <command>…
  local uid gid rc
  uid=$(id -u "$FWUSER") && gid=$(id -g "$FWUSER") || return 1
  unshare --net -- bash -c 'u=$1 g=$2; shift 2
    ip link set lo up && [ "$(ip -o link show | cut -d: -f2 | tr -d " " | paste -sd, -)" = lo ] && {
      ulimit -l unlimited 2>/dev/null
      exec setpriv --reuid="$u" --regid="$g" --clear-groups --inh-caps=-all --bounding-set=-all --no-new-privs -- "$@"; }' \
    offline "$uid" "$gid" "$@"
  rc=$?
  pkill -KILL -u "$FWUSER" 2>/dev/null
  return "$rc"
}
# The offline user: no login shell, only its own group (no sudo, no docker), and a copy of uv out of the root home
fw_user() {
  id -u "$FWUSER" >/dev/null 2>&1 \
    || useradd --system --user-group --no-create-home --home-dir "$FWHOME" --shell /usr/sbin/nologin "$FWUSER" \
    || fail "cannot create the system user $FWUSER"
  [ "$(id -Gn "$FWUSER")" = "$FWUSER" ] || fail "$FWUSER must be in its own group only (id -Gn: $(id -Gn "$FWUSER"))"
  install -d -o "$FWUSER" -g "$FWUSER" -m 0700 "$FWHOME" && install -D -m 0755 "$(command -v uv)" "$W/bin/uv" \
    || fail "home of $FWUSER, or uv for it"
}
# Root's PATH without the root home: there a missing command fails with EACCES, not ENOENT, and a probe that expects
# "not found" stops the run (torch runs nvcc --version and catches only FileNotFoundError).
fw_path() {
  local d out="$W/bin" IFS=:
  for d in $PATH; do case "$d" in ""|/root|/root/*) ;; *) out="$out:$d" ;; esac; done
  printf '%s\n' "$out"
}
# The only paths that the offline user can write. A <file> is made new and empty, so that no link goes into a runner
# directory.
fw_writes() {   # <directory>/ or <file>…
  local p
  for p in "$@"; do
    if [[ "$p" == */ ]]; then mkdir -p "$p" && chown -R "$FWUSER:$FWUSER" "$p"
    else install -o "$FWUSER" -g "$FWUSER" -m 0644 /dev/null "$p"; fi || fail "cannot hand $p to $FWUSER"
  done
}
# After the step: root owns the inodes again, so no later offline process can write through any path or hard link
fw_takeback() {   # <path>…
  chown -R root:root "$@" && chmod -R u=rwX,go=rX "$@" || fail "cannot take $* back from $FWUSER"
}
# The framework writes Cosmos3-Nano's converted sound tokenizer next to it at the first load. The offline user gets
# only that folder, for a model step only. Root takes it back, so a later step finds the converted files.
fw_nano_tokenizer() {   # hand|back
  local d="$W/hf-overlay/hub/models--nvidia--Cosmos3-Nano/snapshots/$NANO_REV/sound_tokenizer"
  [ -d "$d" ] && [ ! -L "$d" ] || fail "the HF overlay has no directory $d (plan.py hf-overlay --link-dir)"
  if [ "$1" = hand ]; then chown "$FWUSER:$FWUSER" "$d" || fail "cannot hand $d to $FWUSER"
  else fw_takeback "$d"; fi
}
# Renew the hf CLI env, its cache and the home before each offline step: a step never runs code or a cache that an
# earlier step changed
fw_fresh() {
  rm -rf "$W/hf-cli-env" "$W/uv-cache-fw" "$FWHOME" \
    && cp -a "$W/hf-cli-env.root" "$W/hf-cli-env" && cp -a "$W/uv-cache-fw.root" "$W/uv-cache-fw" \
    && install -d -o "$FWUSER" -g "$FWUSER" -m 0700 "$FWHOME" || fail "cannot renew the offline user's environment"
  fw_writes "$W/hf-cli-env/" "$W/uv-cache-fw/"
}
# Run one framework step offline from $FW. Returns its exit code
fw_step() {   # <minutes> <log> <command>…
  local min=$1 log=$2; shift 2
  ( cd "$FW" && offline timeout "${min}m" "$@" ) > "$log" 2>&1
}

# Record the negative prompt source (after PLAN). Reads at most the limit + 1 byte of an override.
NEG_FILE=""
negative_source() {
  if [ -z "$NEGATIVE_PROMPT_S3" ]; then run_record param negative_prompt_source nvidia; return 0; fi
  [[ "$NEGATIVE_PROMPT_S3" =~ ^s3://[a-z0-9.-]+/datasets/[A-Za-z0-9._/-]+\.txt$ ]] \
    && [[ "$NEGATIVE_PROMPT_S3" == "s3://$BUCKET/datasets/"* ]] && [[ "$NEGATIVE_PROMPT_S3" != *..* ]] \
    || fail "NEGATIVE_PROMPT_S3 must be a .txt object under s3://$BUCKET/datasets/"
  local ver sha
  NEG_FILE=$W/negative-override.txt
  ver=$(aws s3api get-object --bucket "$BUCKET" --key "${NEGATIVE_PROMPT_S3#s3://$BUCKET/}" --range "bytes=0-$NEG_MAX_BYTES" \
      "$NEG_FILE" --query VersionId --output text) || fail "cannot read $NEGATIVE_PROMPT_S3"
  sha=$(python3 -I "${PLAN[@]}" override --file "$NEG_FILE") || fail "NEGATIVE_PROMPT_S3 (above)"
  run_record param negative_prompt_source override
  run_record param negative_prompt_version_id "$ver"; run_record param negative_prompt_sha256 "$sha"
  run_record input "$NEGATIVE_PROMPT_S3" negative-prompt "sha256:$sha"
}
# The negative prompt per preset, before the text pre-check: <mode> [plan.py negative arguments]…
negative_plan() {
  local dropped
  dropped=$(python3 -I "${PLAN[@]}" negative --mode "$@" --texts "$W/texts.json" --out "$W/negative.json" \
      ${NEG_FILE:+--override "$NEG_FILE"} 2> "$W/negative.err") \
    || { cat "$W/negative.err"; fail "negative prompt: $(tail -1 "$W/negative.err" | cut -c1-400)"; }
  [ -n "$NEG_FILE" ] || run_record param negative_prompt_dropped "$dropped"
}
# Use an override only if the pre-check says pass (plan.py checks it too)
negative_passed() {
  [ -z "$NEG_FILE" ] || [ "$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], "not checked"))' \
      "$W/out/text-pass.json" NEGATIVE_PROMPT_S3)" = pass ] \
    || fail "text pre-check: NEGATIVE_PROMPT_S3 did not pass (text-pass.json): nothing is generated"
}

run_predict() {
  # --- 0. Inputs (before the downloads and the GPU setup) ---
  [ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] \
    || fail "disabling the Cosmos guardrails is not supported (OFFLOAD_GUARDRAIL=1 saves VRAM instead)"
  local n=0 v p ok
  for v in "$CLIPS" "$CLIP_ID" "$NCORE_S3"; do [ -z "$v" ] || n=$((n + 1)); done
  [ "$n" = 1 ] || fail "set exactly one of CLIPS, CLIP_ID, NCORE_S3"
  for v in $CLIPS; do
    ok=0; for p in $CLIP_PREFIXES; do [[ "$v" == "s3://$BUCKET/$p"* ]] && ok=1; done
    [ "$ok" = 1 ] && [[ "$v" != *..* ]] || fail "$v must be under s3://$BUCKET/clips/ or s3://$BUCKET/datasets/ (what Cosmos3InstanceRole reads)"
  done
  [ -z "$NCORE_S3" ] || { [[ "$NCORE_S3" == "s3://$BUCKET/datasets/"* || "$NCORE_S3" == "s3://$BUCKET/ncore/"* ]] && [[ "$NCORE_S3" != *..* ]]; } \
    || fail "NCORE_S3 must be under s3://$BUCKET/datasets/ or ncore/"
  [ -z "$CLIP_ID" ] || [[ "$CLIP_ID" =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]] \
    || fail "CLIP_ID must be a PhysicalAI-AV clip UUID"
  [[ "$HF_DATASET_REV" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
    || fail "HF_DATASET_REV='$HF_DATASET_REV' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"
  [[ "$NCORE_CAMERA" =~ ^[a-z][a-z0-9_]{1,63}$ ]] || fail "NCORE_CAMERA must be a camera ID of the NCore sequence ([a-z][a-z0-9_]{1,63})"
  [[ "$CONTEXT_END_S" =~ ^([1-9]|1[0-9])$ ]] || fail "CONTEXT_END_S must be 1-19 (the context is the second before it)"
  [ -z "${SEED:-}" ] || { [[ "$SEED" =~ ^[0-9]{1,10}$ ]] && [ "$SEED" -le 4294967295 ]; } \
    || fail "SEED must be an integer 0-4294967295"
  [ -z "${NUM_STEPS:-}" ] || { [[ "$NUM_STEPS" =~ ^[1-9][0-9]{0,2}$ ]] && [ "$NUM_STEPS" -le 200 ]; } \
    || fail "NUM_STEPS must be an integer 1-200"
  [ -z "${GUIDANCE:-}" ] || [[ "$GUIDANCE" =~ ^[0-7]$ ]] || fail "GUIDANCE must be an integer 0-7"
  case "$OFFLOAD_GUARDRAIL" in 0|1) ;; *) fail "OFFLOAD_GUARDRAIL must be 0 or 1" ;; esac
  case "$QUALITY_GATE" in 0|1) ;; *) fail "QUALITY_GATE must be 0 or 1" ;; esac
  [[ "$COSMOS_FRAMEWORK_REF" =~ ^[0-9a-f]{40}$ ]] || fail "COSMOS_FRAMEWORK_REF='$COSMOS_FRAMEWORK_REF' must be a 40-hex commit"
  [[ "$QWEN3GUARD_REV" =~ ^[0-9a-f]{40}$ ]] || fail "QWEN3GUARD_REV='$QWEN3GUARD_REV' must be a 40-hex commit"
  [[ "$WAN_VAE_REV" =~ ^[0-9a-f]{40}$ ]] || fail "WAN_VAE_REV='$WAN_VAE_REV' must be a 40-hex commit"
  fetch_tools cosmos3/ cosmos3_presets/ transfer_ncore/ transfer_spec.py quality_gate.py ncore_clip.sh fetch_verified.sh \
    hf_token.sh cache.sh
  PLAN=("$TOOLS/cosmos3/plan.py")
  IFACE="$TOOLS/cosmos3/framework-interface.json"
  OFL=(); [ "$OFFLOAD_GUARDRAIL" = 1 ] && OFL=(--offload)
  python3 -I "${PLAN[@]}" interface --file "$IFACE" --ref "$COSMOS_FRAMEWORK_REF" ${OFL[@]+"${OFL[@]}"}
  case $? in
    0) ;;
    3) fail "s3://$BUCKET/code/scripts/cosmos3/framework-interface.json is missing: the framework's CLI flags come from the pin step (docs/design/cosmos3.md D10)" ;;
    *) fail "scripts/cosmos3/framework-interface.json (above)" ;;
  esac
  PRESETS=$(python3 -I "${PLAN[@]}" presets "${PRESET:-}" --dir "$TOOLS/cosmos3_presets" --mode predict) \
    || fail "invalid PRESET (above; \`launch presets cosmos3\` lists them)"
  # Drop duplicates. A hash separates different URIs that give the same ID (transfer_spec.py clip-ids)
  if [ -n "$CLIPS" ]; then
    CLIP_TSV=$(printf '%s\n' "$CLIPS" | python3 -I "$TOOLS/transfer_spec.py" clip-ids) || fail "cannot parse CLIPS"
    NCLIP=$(grep -c . <<< "$CLIP_TSV")
  else
    CID=$(python3 -I "$TOOLS/transfer_ncore/ncore_plan.py" clip-id --clip-id "$CLIP_ID" --ncore-s3 "$NCORE_S3" \
      --camera "$NCORE_CAMERA") || fail "clip id (above)"
    NCLIP=1
  fi
  NSAMP=$(( NCLIP * $(tr ',' '\n' <<< "$PRESETS" | grep -c .) ))
  read -r GEN_MIN GUARD_MIN UPLOAD_MIN < <(python3 -I "${PLAN[@]}" budget --samples "$NSAMP") && [ -n "${UPLOAD_MIN:-}" ] \
    || fail "$NCLIP clip(s) x presets $PRESETS: over the sample cap (above)"
  # Billing guard
  budget_guard
  sudo shutdown -h +"$GUARD_MIN" 2>/dev/null || true
  GUARD_END=$(( $(date +%s) + GUARD_MIN * 60 ))
  echo "presets=$PRESETS samples=$NSAMP context=$((CONTEXT_END_S - 1))-${CONTEXT_END_S}s guard=+${GUARD_MIN}m"
  # Only run values: the lineage copies run.json out of the artifacts bucket. Sample values go into summary.json.
  run_record param mode "$MODE"; run_record param presets "$PRESETS"; run_record param context_end_s "$CONTEXT_END_S"
  [ -n "$CLIPS" ] || run_record param ncore_camera "$NCORE_CAMERA"
  run_record param offload_guardrail "$OFFLOAD_GUARDRAIL"; run_record param quality_gate "$QUALITY_GATE"
  for v in SEED NUM_STEPS GUIDANCE; do [ -z "${!v:-}" ] || run_record param "${v,,}" "${!v}"; done
  negative_source

  # --- 0b. The context video of a CLIPS input and the manifest, before the downloads: a clip shorter than
  #     CONTEXT_END_S stops the run here ---
  # Ubuntu's FFmpeg in /usr/bin (FFMPEG, FFPROBE of quality_gate.py)
  [ -x /usr/bin/ffprobe ] && [ -x /usr/bin/ffmpeg ] || apt_need ffmpeg
  MAN=$W/manifest.tsv FPS_TSV=$W/fps.tsv IN=$W/out/inputs
  : > "$MAN"; : > "$FPS_TSV"; mkdir -p "$IN" "$W/src"
  if [ -n "$CLIPS" ]; then
    while IFS=$'\t' read -r C CID; do
      phase "context: $C -> inputs/$CID.mp4"
      aws s3 cp "$C" "$W/src/$CID.mp4" --quiet < /dev/null || fail "cannot read $C"
      F=$(python3 -I "${PLAN[@]}" context --src "$W/src/$CID.mp4" --end-s "$CONTEXT_END_S" --out "$IN/$CID.mp4") \
        || fail "context of $C (above)"
      printf '%s\t%s\n' "$CID" "$F" >> "$FPS_TSV"
      run_record input "$C" "clip:$CID"
      for p in ${PRESETS//,/ }; do printf '%s\t%s\t%s\n' "$C" "$CID" "$p" >> "$MAN"; done
    done <<< "$CLIP_TSV"
    run_record param data_licence "source data licence of the input clips (PhysicalAI-AV-derived clips: NVIDIA AV dataset licence, derived outputs confidential, keep in the private bucket)"
  fi

  # --- 1. The HF token and licence (stop before the downloads), and the shared cache (read-only) ---
  export HOME="${HOME:-/root}"
  . "$TOOLS/fetch_verified.sh" && install_uv || fail "uv install (scripts/fetch_verified.sh)"
  . "$TOOLS/hf_token.sh" && hf_token_export \
    && hf_token_check nvidia/Cosmos-Guardrail1 ${CLIP_ID:+nvidia/PhysicalAI-Autonomous-Vehicles-NCore} \
    || fail "Hugging Face token or licence (the hf lines above)"
  run_record hf_account "$HF_ACCOUNT"   # run.json: the HF account whose licence the download used (name only, no token)
  # The run cannot write a cache that other stages read (ClientMount only)
  export PAI_CACHE_MODE=read-only
  . "$TOOLS/cache.sh"

  # --- 2. Downloads at the pinned revisions. The token ends here: the later processes do not get it ---
  [ -n "$CLIPS" ] || { . "$TOOLS/ncore_clip.sh" || fail "cannot load scripts/ncore_clip.sh"; }
  [ -z "$CLIP_ID" ] || ncore_clip_hf "$CLIP_ID" "$HF_DATASET_REV" "$W/clip" || exit 1
  HUB="${HF_HUB_CACHE:-$W/hf/hub}"   # outside the root home: the offline processes read the overlay link targets
  NANO_REV=$(pinned_rev nvidia/Cosmos3-Nano) && GUARDRAIL1_REV=$(pinned_rev nvidia/Cosmos-Guardrail1) \
    || fail "model revisions (scripts/cache_manifest.json, above)"
  phase "models: nvidia/Cosmos3-Nano@${NANO_REV:0:12}, nvidia/Cosmos-Guardrail1@${GUARDRAIL1_REV:0:12}, Qwen/Qwen3Guard-Gen-0.6B@${QWEN3GUARD_REV:0:12}, $WAN_VAE_FILE@${WAN_VAE_REV:0:12}"
  NANO_SNAP=$(hf_snapshot nvidia/Cosmos3-Nano "$NANO_REV") \
    && hf_snapshot nvidia/Cosmos-Guardrail1 "$GUARDRAIL1_REV" >/dev/null \
    && hf_snapshot Qwen/Qwen3Guard-Gen-0.6B "$QWEN3GUARD_REV" >/dev/null \
    && hf_snapshot "$WAN_VAE_REPO" "$WAN_VAE_REV" "$WAN_VAE_FILE" >/dev/null \
    || fail "model download at the pinned revisions (a 403 above = accept the model licence on huggingface.co)"
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  run_record model nvidia/Cosmos3-Nano "$NANO_REV" hf
  run_record model nvidia/Cosmos-Guardrail1 "$GUARDRAIL1_REV" hf
  run_record model Qwen/Qwen3Guard-Gen-0.6B "$QWEN3GUARD_REV" hf
  run_record model "$WAN_VAE_REPO" "$WAN_VAE_REV" hf

  # --- 3. The context video and the manifest rows of an NCore input ---
  if [ -z "$CLIPS" ]; then
    if [ -n "$NCORE_S3" ]; then
      aws s3 sync "${NCORE_S3%/}/" "$W/clip/" --only-show-errors || fail "cannot download $NCORE_S3"
      SRC="${NCORE_S3%/}/"
      run_record input "$SRC" ncore
      run_record param data_licence "source data licence of $SRC (if it is a copy of PhysicalAI-AV: NVIDIA AV dataset licence, derived outputs confidential, keep in the private bucket)"
    else
      SRC="hf://datasets/$NCORE_HF_DATASET/clips/$CLIP_ID/"
      run_record param data_licence "NVIDIA AV dataset licence: derived outputs confidential, keep in the private bucket"
    fi
    ls "$W/clip"/*.zarr.itar >/dev/null 2>&1 || fail "no .zarr.itar in the NCore clip"
    ncore_venv "$W/ncore-venv" || exit 1
    phase "context: $NCORE_CAMERA $((CONTEXT_END_S - 1))-${CONTEXT_END_S}s @30 fps -> inputs/$CID.mp4"
    "$NCORE_PY" -I "$TOOLS/transfer_ncore/ncore_to_mp4.py" --ncore-dir "$W/clip" --cameras "$NCORE_CAMERA" \
      --out-dir "$W/ncore" --timeline "$W/ncore/timeline.json" --fps 30 --start "$((CONTEXT_END_S - 1))" --seconds 1 \
      --min-frames 5 || fail "NCore -> mp4 (above)"
    F=$(python3 -I "${PLAN[@]}" context --src "$W/ncore/$NCORE_CAMERA.mp4" --out "$IN/$CID.mp4") || fail "context (above)"
    printf '%s\t%s\n' "$CID" "$F" >> "$FPS_TSV"
    for p in ${PRESETS//,/ }; do printf '%s\t%s\t%s\n' "$SRC" "$CID" "$p" >> "$MAN"; done
  fi

  # --- 4. The HF cache of the framework processes: an overlay with refs/main = the pinned revision where the code
  #     reads a model without one (Qwen3Guard, the Nano audio tokenizer). Then HF_HUB_OFFLINE=1: nothing reaches main
  #     on the Hub ---
  python3 -I "${PLAN[@]}" hf-overlay --hub "$HUB" --out "$W/hf-overlay/hub" \
    --copy "Qwen/Qwen3Guard-Gen-0.6B=$QWEN3GUARD_REV" --link "nvidia/Cosmos-Guardrail1=$GUARDRAIL1_REV" \
    --link-dir "nvidia/Cosmos3-Nano=$NANO_REV:sound_tokenizer" --link "$WAN_VAE_REPO=$WAN_VAE_REV" \
    || fail "HF overlay (above)"
  hf_cache_env "$W/hf-overlay"
  export HF_HUB_OFFLINE=1

  # --- 5. The framework env (pinned commit, uv.lock hashes, driver 580 or later for CUDA 13) ---
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  [[ "${DRIVER%%.*}" =~ ^[0-9]+$ ]] && [ "${DRIVER%%.*}" -ge 580 ] \
    || fail "NVIDIA driver '${DRIVER:-none}' is below 580 (CUDA 13, uv group cu130-train): use a DLAMI with a newer driver"
  run_record param driver "$DRIVER"
  phase "framework: cosmos-framework@${COSMOS_FRAMEWORK_REF:0:12} (uv sync --locked, cu130-train, guardrail extra)"
  framework_checkout
  ( cd "$FW" && COSMOS_TRAINING=0 COSMOS_INTERNAL=0 UV_CACHE_DIR="$W/uv-cache" timeout 40m \
      uv sync --locked --python 3.13 --group cu130-train --extra train --extra guardrail ) \
    || fail "uv sync --locked of cosmos-framework (above)"
  run_record param uv_group cu130-train
  # The hf CLI with its own cache, and root's copy of both for fw_fresh
  hf_cli_env "$W/uv-cache-fw"
  cp -a "$W/hf-cli-env" "$W/hf-cli-env.root" && cp -a "$W/uv-cache-fw" "$W/uv-cache-fw.root" \
    || fail "cannot keep root's copy of the framework's hf CLI environment"
  FWPY="$FW/.venv/bin/python"
  FWENV=(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE=1 HF_TOKEN_PATH="$FWHOME/no-hf-token" HF_MODULES_CACHE="$FWHOME/.cache/hf-modules" COSMOS_TRAINING=0 COSMOS_INTERNAL=0
         IMAGINAIRE_HF_CLI_ENVIRONMENT="$W/hf-cli-env" UV_OFFLINE=1 UV_CACHE_DIR="$W/uv-cache-fw"
         HOME="$FWHOME" XDG_CACHE_HOME="$FWHOME/.cache" TRITON_CACHE_DIR="$FWHOME/.triton"
         TORCHINDUCTOR_CACHE_DIR="$FWHOME/.inductor" PATH="$(fw_path)")
  fw_user

  # --- 6. The text pre-check of the requests' prompts with raise_on_error=True (design D2). A preset that does not
  #     pass is not generated ---
  python3 -I "${PLAN[@]}" texts --dir "$TOOLS/cosmos3_presets" --presets "$PRESETS" --out "$W/texts.json" \
    || fail "preset prompts (above)"
  negative_plan predict --dir "$TOOLS/cosmos3_presets" --presets "$PRESETS"
  phase "text pre-check: $PRESETS (raise_on_error=True)"
  fw_fresh; fw_writes "$W/out/text-pass.json"
  fw_step 30 "$W/text-pass.log" "${FWENV[@]}" "$FWPY" -I "$TOOLS/cosmos3/guardrail_pass.py" --interface "$IFACE" \
    --texts "$W/texts.json" --offload "$OFFLOAD_GUARDRAIL" --out "$W/out/text-pass.json"
  ok=$?
  fw_takeback "$W/out/text-pass.json"   # uploaded: the generation process cannot write it
  cat "$W/text-pass.log"
  [ "$ok" = 0 ] || fail "text pre-check (exit $ok, above): the guardrail text runner did not run, nothing is generated"
  negative_passed

  # --- 7. Generation (Nano video2video). Only plan.py makes the requests, with no guardrail key or flag ---
  NREQ=$(python3 -I "${PLAN[@]}" requests --manifest "$MAN" --dir "$TOOLS/cosmos3_presets" --inputs "$IN" --fps "$FPS_TSV" \
    --text-pass "$W/out/text-pass.json" --negative "$W/negative.json" --out "$W/requests.jsonl" ${SEED:+--seed "$SEED"} \
    ${GUIDANCE:+--guidance "$GUIDANCE"} ${NUM_STEPS:+--num-steps "$NUM_STEPS"}) || fail "requests (above)"
  RC=0 COVERAGE=none
  mkdir -p "$W/out/meta" "$W/gen"
  cp "$W/requests.jsonl" "$W/out/meta/requests.jsonl"   # as sent, with the negative prompt (design check 16)
  if [ "$NREQ" -gt 0 ]; then
    GEN_ARGS=$(python3 -I "${PLAN[@]}" argv --interface "$IFACE" --requests "$W/requests.jsonl" --out-dir "$W/gen" \
      --checkpoint "$NANO_SNAP" ${OFL[@]+"${OFL[@]}"}) || fail "framework arguments (above)"
    readarray -t GEN_ARGV <<< "$GEN_ARGS"
    LEFT=$(( (GUARD_END - UPLOAD_MIN * 60 - $(date +%s)) / 60 )); [ "$LEFT" -le "$GEN_MIN" ] || LEFT=$GEN_MIN
    [ "$LEFT" -ge 5 ] || fail "no time left for the generation before the billing guard (${LEFT}m)"
    phase "generate: $NREQ sample(s), Cosmos 3 (Nano) video2video, guardrails on (budget ${LEFT}m)"
    fw_fresh; fw_writes "$W/gen/"; fw_nano_tokenizer hand
    fw_step "$LEFT" "$W/out/infer.log" "${FWENV[@]}" "$FWPY" "${GEN_ARGV[@]}"
    RC=$?
    fw_nano_tokenizer back
    tail -60 "$W/out/infer.log"
    phase "generate done rc=$RC"

    # --- 8. Guardrail evidence (guardrails: true in setup_args.json, no FAILED_CHECK line). Without it, only meta/ and
    #     infer.log are uploaded ---
    # The offline user owns gen/: take no link
    [ -L "$W/gen/setup_args.json" ] || [ ! -f "$W/gen/setup_args.json" ] \
      || cp -P "$W/gen/setup_args.json" "$W/out/meta/setup_args-generate.json"
    COVERAGE=$(python3 -I "${PLAN[@]}" evidence --setup-args "$W/out/meta/setup_args-generate.json" \
        --log "$W/out/infer.log" --ref "$COSMOS_FRAMEWORK_REF") || {
      run_record param guardrails not_verified
      retry3 aws s3 sync "$W/out/meta/" "$S3/meta/" --only-show-errors --no-follow-symlinks
      retry3 aws s3 cp "$W/out/infer.log" "$S3/infer.log" --quiet --no-follow-symlinks
      fail "no evidence that the Cosmos guardrails ran (above): only meta/ and infer.log are uploaded"; }
    run_record param guardrails true
    [ "$COVERAGE" = text+face_blur ] \
      || phase "WARNING: guardrail coverage $COVERAGE: the coverage line of the pinned framework is not in the log (docs/design/cosmos3.md D2, check 3)"
  fi
  run_record param guardrail_coverage "$COVERAGE"; run_record param video_guardrail_by framework

  # --- 9. Move the outputs to outputs/<preset>/<clip_id>_<preset>.mp4 ---
  OUT_DIR=$W/out/outputs
  python3 -I "${PLAN[@]}" collect --interface "$IFACE" --gen "$W/gen" --manifest "$MAN" --outputs "$OUT_DIR" \
    --out "$W/collect.json" || fail "collect the outputs (above)"

  # --- 10. Quality gate: view_integrity of each prediction against its context (hallucination does not apply) ---
  QG=$W/gate; mkdir -p "$QG"
  if [ "$QUALITY_GATE" = 0 ]; then
    python3 -I -c 'import json, sys; json.dump({"status": "off", "reason": "QUALITY_GATE=0"}, open(sys.argv[1], "w"))' \
      "$QG/status.json"
    QG_NOTE="off: QUALITY_GATE=0"
  else
    qg_integrity cosmos3
    QG_NOTE=$(python3 -I "$TOOLS/quality_gate.py" decide --stage cosmos3 --gate "$QG" --manifest "$MAN" --outputs "$OUT_DIR") \
      || qg_status failed "decide failed"
  fi
  phase "quality gate: $QG_NOTE"
  while IFS= read -r QL; do
    readarray -td $'\t' QR < <(printf '%s' "$QL"); run_record "${QR[@]}"
  done < <(python3 -I "$TOOLS/quality_gate.py" records --gate "$QG" --s3 "$S3")

  # --- 11. Upload (confidential: to <run>/ only) and summary.json ---
  UP_OK=1
  for v in outputs inputs meta; do
    [ ! -d "$W/out/$v" ] || retry3 aws s3 sync "$W/out/$v/" "$S3/$v/" --only-show-errors --no-follow-symlinks \
      || { UP_OK=0; phase "WARN: $v/ upload failed"; }
  done
  for v in rejected scores; do
    [ ! -d "$QG/$v" ] || retry3 aws s3 sync "$QG/$v/" "$S3/$v/" --only-show-errors --no-follow-symlinks \
      || { UP_OK=0; phase "WARN: $v/ upload failed"; }
  done
  for v in infer.log text-pass.json; do
    [ ! -f "$W/out/$v" ] || retry3 aws s3 cp "$W/out/$v" "$S3/$v" --quiet --no-follow-symlinks \
      || { UP_OK=0; phase "WARN: $v upload failed"; }
  done
  read -r OK TOTAL < <(python3 -I "${PLAN[@]}" summary --run-id "$RUN_ID" --s3 "$S3" --manifest "$MAN" --outputs "$OUT_DIR" \
    --collect "$W/collect.json" --text-pass "$W/out/text-pass.json" --gate "$QG" --coverage "$COVERAGE" --upload-ok "$UP_OK" \
    --out "$W/out/summary.json")
  retry3 aws s3 cp "$W/out/summary.json" "$S3/summary.json" --quiet || { UP_OK=0; phase "WARN: summary upload failed"; }
  run_record output "$S3/outputs/" outputs; run_record output "$S3/inputs/" inputs; run_record output "$S3/summary.json" summary
  if [ "$RC" = 0 ] && [ "$UP_OK" = 1 ] && [ "${TOTAL:-0}" -gt 0 ] && [ "${OK:-0}" = "${TOTAL:-0}" ] && qg_passed; then
    phase "SUCCESS: $OK/$TOTAL prediction(s) in $S3/outputs/ (guardrail coverage $COVERAGE); quality gate $QG_NOTE"
  else
    qg_passed || phase "FAIL: the quality gate could not run an enforced check (quality gate $QG_NOTE)"
    phase "INCOMPLETE: rc=$RC videos=${OK:-0}/${TOTAL:-0} upload_ok=$UP_OK (summary.json, text-pass.json, infer.log); quality gate $QG_NOTE"
    exit 1
  fi
}

# The env of the adapters of an own road: the NCore venv (with pyarrow and defusedxml), the checkout and its rig
wsm_adapter_env() {
  local extra
  export HOME="${HOME:-/root}"
  . "$TOOLS/fetch_verified.sh" && install_uv || fail "uv install (scripts/fetch_verified.sh)"
  export PAI_CACHE_MODE=read-only
  . "$TOOLS/cache.sh"
  . "$TOOLS/ncore_clip.sh" || fail "cannot load scripts/ncore_clip.sh"
  : "${PIN_INGEST_NCORE_PIP:?pins.env not loaded}" "${PIN_MAP_TOOLS_PIP:?pins.env not loaded}"
  # shellcheck disable=SC2086  # one pin per word
  extra=$(printf '%s\n' $PIN_INGEST_NCORE_PIP $PIN_MAP_TOOLS_PIP | grep -E '^(pyarrow|defusedxml)==' | sort -u)
  [ "$(grep -c . <<< "$extra")" = 2 ] || fail "no pyarrow or defusedxml pin in pins.env (pai infra deploy PhysicalAiAutoBase)"
  read -ra NCV_PIP <<< "$PIN_NCORE_VENV_PIP"
  # shellcheck disable=SC2086  # one pin per word
  ncore_venv "$W/ncore-venv" "${NCV_PIP[@]}" $extra || exit 1
  framework_checkout
  WSM_RIG="$WSM_DIR/skills/scenario-to-rds-hq/assets/hyperion8.json"
  [ -f "$WSM_RIG" ] || fail "no hyperion8.json in the scenario-to-rds-hq skill of cosmos-framework@${COSMOS_FRAMEWORK_REF:0:12}"
}

# Steps 1 to 6 for SCENARIO_RUN: a kept scenario preview -> scene/, map/ and map-alignment.json (scenario_rds_hq.py,
# with a round trip that stops before the render). The run reads nothing of PhysicalAI-AV.
wsm_scenario() {
  local d f kind
  d=$(pai_find_run artifacts scenario "$SCENARIO_RUN" "$BUCKET") \
    || fail "SCENARIO_RUN=$SCENARIO_RUN: no folder of that scenario run in s3://$BUCKET/"
  phase "scenario: the preview s3://$BUCKET/$d (route b)"
  for f in input/scenario.json input/map.xodr preview/tracks.json preview/verdict.json; do
    aws s3 cp "s3://$BUCKET/$d$f" "$W/scenario/$f" --quiet || fail "cannot read $f of s3://$BUCKET/$d"
  done
  run_record input "s3://$BUCKET/${d}input/" scenario   # lineage: the preview run is the parent
  # A template or road (the only maps of route b) holds no dataset content: no data_licence note (the lineage walk
  # counts any note as confidential)
  kind=$(python3 -I -c 'import json, sys; print((json.load(open(sys.argv[1])).get("map") or {}).get("kind", ""))' \
    "$W/scenario/input/scenario.json") || kind=""
  case "$kind" in
    template|road) ;;
    *) fail "scenario.json map.kind '$kind': route b reads a road that compile makes (template or road)" ;;
  esac
  run_record param scenario_run "$SCENARIO_RUN"; run_record param scenario_map "$kind"
  wsm_adapter_env
  phase "scenario: RDS-HQ inputs of ${CAMS//,/ } (30 Hz, the Hyperion 8.1 rig), then the round trip"
  "$NCORE_PY" -I "$TOOLS/cosmos3/scenario_rds_hq.py" --run "$W/scenario" --rig "$WSM_RIG" --cameras "$CAMS" --out "$W" \
    > "$W/scenario-rds-hq.json" || {
      [ ! -s "$W/roundtrip.json" ] || retry3 aws s3 cp "$W/roundtrip.json" "$S3/roundtrip.json" --quiet
      fail "the scenario is no RDS-HQ input (above; roundtrip.json)"; }
  cat "$W/scenario-rds-hq.json"
  install -d "$W/out/scenario" && cp "$W/roundtrip.json" "$W/map-alignment.json" "$W/scene/timeline.json" "$W/out/" \
    && cp "$W/scenario/input/scenario.json" "$W/out/scenario/scenario.json" \
    || fail "cannot keep roundtrip.json, map-alignment.json, timeline.json and scenario.json"
  # the RDS-HQ clip name, the output names of cosmos3-auto (stages.py SCENARIO_CLIP)
  run_record param scenario_clip "$(python3 -I -c 'import json, sys; print(json.load(sys.stdin)["clip_id"])' < "$W/scenario-rds-hq.json")"
}

# Steps 1 to 6 for NCORE_S3 and SCENE_MAP: a sequence and its OpenDRIVE map -> scene/, map/ and map-alignment.json
# (sequence_rds_hq.py, with a map fit that stops before the render)
wsm_sequence() {
  local meta
  phase "sequence: $NCORE_S3 and its map $SCENE_MAP"
  aws s3 sync "${NCORE_S3%/}/" "$W/clip/" --only-show-errors || fail "cannot download $NCORE_S3"
  meta=$(cd "$W/clip" && ls -1 -- *.json 2>/dev/null)
  [ "$(grep -c . <<< "$meta")" = 1 ] || fail "expected exactly one sequence .json in $NCORE_S3, found: ${meta:-none}"
  ls "$W/clip"/*.zarr.itar >/dev/null 2>&1 || fail "no .zarr.itar in $NCORE_S3"
  aws s3 cp "$SCENE_MAP" "$W/map.xodr" --quiet || fail "cannot read $SCENE_MAP"
  run_record input "${NCORE_S3%/}/" ncore
  run_record input "$SCENE_MAP" map
  run_record param ncore_s3 "$NCORE_S3"; run_record param scene_map "$SCENE_MAP"
  run_record param ncore_start_s "$NCORE_START_S"
  run_record param data_licence "source data licence of ${NCORE_S3%/}/ and its map (if it is a copy of PhysicalAI-AV: NVIDIA AV dataset licence, derived outputs confidential, keep in the private bucket)"
  wsm_adapter_env
  phase "sequence: RDS-HQ inputs of ${CAMS//,/ } (30 Hz from +${NCORE_START_S}s, the Hyperion 8.1 rig), then the map fit"
  "$NCORE_PY" -I "$TOOLS/cosmos3/sequence_rds_hq.py" --meta "$W/clip/$meta" --map "$W/map.xodr" --rig "$WSM_RIG" \
    --cameras "$CAMS" --start "$NCORE_START_S" --out "$W" > "$W/sequence-rds-hq.json" || {
      [ ! -s "$W/map-alignment.json" ] || retry3 aws s3 cp "$W/map-alignment.json" "$S3/map-alignment.json" --quiet
      fail "the sequence and its map are no RDS-HQ input (above; map-alignment.json)"; }
  cat "$W/sequence-rds-hq.json"
  install -d "$W/out" && cp "$W/map-alignment.json" "$W/scene/timeline.json" "$W/out/" \
    || fail "cannot keep map-alignment.json and timeline.json"
  # the RDS-HQ clip name, the output names of cosmos3-auto (stages.py SEQUENCE_CLIP)
  run_record param sequence_clip "$(python3 -I -c 'import json, sys; print(json.load(sys.stdin)["clip_id"])' < "$W/sequence-rds-hq.json")"
}

run_wsm() {
  # Billing guard: 10 minutes before the user data's
  sudo shutdown -h +$(( UD_GUARD_MIN - 10 )) 2>/dev/null || true
  # --- 0. Inputs (before the GPU setup) ---
  local n=0 v
  for v in "$CLIP_ID" "$SCENARIO_RUN" "$NCORE_S3"; do [ -z "$v" ] || n=$((n + 1)); done
  [ "$n" = 1 ] || fail "set exactly one of CLIP_ID, SCENARIO_RUN and NCORE_S3"
  WSM_SOURCE=clip; [ -z "$SCENARIO_RUN" ] || WSM_SOURCE=scenario; [ -z "$NCORE_S3" ] || WSM_SOURCE=sequence
  [ -z "$SCENE_MAP" ] || [ "$WSM_SOURCE" = sequence ] || fail "SCENE_MAP is the map of an NCORE_S3 sequence"
  [ "$WSM_SOURCE" = clip ] || [ "$WSM_V3" = 0 ] \
    || fail "WSM_V3=1 needs CLIP_ID (the WSM V3 controls are the MV_CONTROL_S3 of transfer-mv, which takes the same clip)"
  if [ "$WSM_SOURCE" = scenario ]; then   # route b
    [[ "$SCENARIO_RUN" =~ ^[0-7][0-9a-hjkmnp-tv-z]{25}$ ]] || fail "SCENARIO_RUN must be the run ID of a pai scenario preview run"
  elif [ "$WSM_SOURCE" = sequence ]; then   # your own drive
    { [[ "$NCORE_S3" == "s3://$BUCKET/datasets/"* || "$NCORE_S3" == "s3://$BUCKET/ncore/"* ]] && [[ "$NCORE_S3" != *..* ]]; } \
      || fail "NCORE_S3 must be under s3://$BUCKET/datasets/ or ncore/"
    { [[ "$SCENE_MAP" =~ ^s3://[a-z0-9.-]+/datasets/[A-Za-z0-9._/-]+\.xodr$ ]] && [[ "$SCENE_MAP" == "s3://$BUCKET/datasets/"* ]] \
      && [[ "$SCENE_MAP" != *..* ]]; } || fail "SCENE_MAP must be the .xodr map of the NCORE_S3 sequence under s3://$BUCKET/datasets/"
    [[ "$NCORE_START_S" =~ ^[0-9]{1,4}$ ]] && [ "$NCORE_START_S" -le 3600 ] \
      || fail "NCORE_START_S must be 0-3600 (seconds after the sequence's first frame)"
  else
    [[ "$CLIP_ID" =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]] \
      || fail "CLIP_ID must be a PhysicalAI-AV clip UUID (a clip with NVIDIA's map in $NUREC_HF_DATASET)"
    [[ "$HF_DATASET_REV" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
      || fail "HF_DATASET_REV='$HF_DATASET_REV' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"
    [[ "$MAP_DATASET_REV" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
      || fail "MAP_DATASET_REV='$MAP_DATASET_REV' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"
    [[ "$NCORE_START_S" =~ ^[0-9]{1,2}$ ]] && [ "$NCORE_START_S" -le 10 ] || fail "NCORE_START_S must be 0-10 (297 frames inside the 20 s clip)"
  fi
  [[ "$COSMOS_FRAMEWORK_REF" =~ ^[0-9a-f]{40}$ ]] || fail "COSMOS_FRAMEWORK_REF='$COSMOS_FRAMEWORK_REF' must be a 40-hex commit"
  case "$WSM_V3" in 0|1) ;; *) fail "WSM_V3 must be 0 or 1" ;; esac
  WSM_VERSIONS=v4; [ "$WSM_V3" = 1 ] && WSM_VERSIONS="v4 v3"   # v3: MV_CONTROL=s3 of Cosmos (Transfer 2.5) multiview
  [[ "$MAP_ALIGN_MAX_M" =~ ^[0-9]+(\.[0-9]+)?$ ]] || fail "MAP_ALIGN_MAX_M must be a number of metres"
  fetch_tools cosmos3/ transfer_ncore/ annotation/ ncore_clip.sh fetch_verified.sh hf_token.sh cache.sh
  # The imports of scenario_rds_hq.py and sequence_rds_hq.py
  [ "$WSM_SOURCE" = clip ] || fetch_tools scenario/preview.py openscenario.py scene_edit_usdz.py \
    omnidreams_renderer/scene.py map_check.py
  # Without the pinned dependencies of the render step (D10), stop before the map and clip downloads
  [ -f "$TOOLS/cosmos3/wsm-requirements.txt" ] \
    || fail "s3://$BUCKET/code/scripts/cosmos3/wsm-requirements.txt is missing: the renderer's lock comes from the pin step (docs/design/cosmos3.md D10)"
  MV_VIEWS=$(python3 -I "$TOOLS/transfer_ncore/ncore_plan.py" views --views "${MV_VIEWS:-}" | cut -f1 | paste -sd, -) \
    && [ -n "$MV_VIEWS" ] || fail "invalid MV_VIEWS"
  CAMS=$(python3 -I "$TOOLS/transfer_ncore/ncore_plan.py" views --views "$MV_VIEWS" | cut -f2 | paste -sd, -)
  run_record param mode "$MODE"; run_record param views "$MV_VIEWS"; run_record param wsm_v3 "$WSM_V3"
  if [ "$WSM_SOURCE" = scenario ]; then
    echo "scenario=$SCENARIO_RUN views=$MV_VIEWS"
    wsm_scenario
  elif [ "$WSM_SOURCE" = sequence ]; then
    echo "sequence=$NCORE_S3 map=$SCENE_MAP start=${NCORE_START_S}s views=$MV_VIEWS"
    wsm_sequence
  else
    echo "clip=$CLIP_ID start=${NCORE_START_S}s views=$MV_VIEWS wsm_v3=$WSM_V3"
    run_record param clip_id "$CLIP_ID"; run_record param ncore_start_s "$NCORE_START_S"
    run_record param map_align_max_m "$MAP_ALIGN_MAX_M"
    run_record param data_licence "NVIDIA AV dataset licence (the clip) and NVIDIA AV NuRec dataset licence (the map): derived outputs confidential, keep in the private bucket"

    # --- 1. The HF token and licences (two gated datasets: the map and the clip; stop before the downloads) ---
    export HOME="${HOME:-/root}"
    . "$TOOLS/fetch_verified.sh" && install_uv || fail "uv install (scripts/fetch_verified.sh)"
    . "$TOOLS/hf_token.sh" && hf_token_export \
      && hf_token_check nvidia/PhysicalAI-Autonomous-Vehicles-NCore "$NUREC_HF_DATASET" \
      || fail "Hugging Face token or licence (the hf lines above)"
    run_record hf_account "$HF_ACCOUNT"   # run.json: the HF account whose licence the download used (name only, no token)
    # The shared cache of the clip's HF snapshot: read-only and optional
    export PAI_CACHE_MODE=read-only
    . "$TOOLS/cache.sh"

    # --- 2. The NVIDIA map (range reads). Without it, stop before the clip download of several GB ---
    phase "map: NVIDIA's map entries of $CLIP_ID ($NUREC_HF_DATASET@${MAP_DATASET_REV:0:12})"
    timeout 20m uvx --with "huggingface_hub==$PIN_HF_HUB_VERSION" python -I "$TOOLS/cosmos3/usdz_map.py" --clip "$CLIP_ID" \
      --revision "$MAP_DATASET_REV" --release "$MAP_RELEASE" --out "$W/map" > "$W/map.tsv"
    case $? in
      0) ;;
      3) fail "no NVIDIA map for clip $CLIP_ID ($NUREC_HF_DATASET sample_set/$MAP_RELEASE): an empty map is not 'no lanes' (your drives: docs/design/cosmos3.md \"Limits\")" ;;
      *) fail "cannot read the map entries (above)" ;;
    esac
    run_record input "hf://datasets/$NUREC_HF_DATASET/sample_set/$MAP_RELEASE/$CLIP_ID/$CLIP_ID.usdz" nurec-map "$MAP_DATASET_REV"
    run_record param map_entries "$(awk -F'\t' '{printf "%s%s=sha256:%s", (NR > 1 ? " " : ""), $1, $2}' "$W/map.tsv")"

    # --- 3. The clip and the NCore SDK. The token ends here ---
    . "$TOOLS/ncore_clip.sh" || fail "cannot load scripts/ncore_clip.sh"
    ncore_clip_hf "$CLIP_ID" "$HF_DATASET_REV" "$W/clip" || exit 1
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
    read -ra NCV_PIP <<< "$PIN_NCORE_VENV_PIP"   # pins/pip/ncore-venv (the pins of ncore_venv, and pillow)
    ncore_venv "$W/ncore-venv" "${NCV_PIP[@]}" || exit 1
    META="$W/clip/pai_$CLIP_ID.json"
    [ -f "$META" ] || fail "pai_$CLIP_ID.json missing in the clip"
    N2R=("$NCORE_PY" -I "$TOOLS/cosmos3/ncore_to_rds_hq.py")

    # --- 4. The RDS-HQ times and coordinates (the rig of frame 0 = world, 30 Hz, object tracks) ---
    phase "scene: ${CAMS//,/ } from +${NCORE_START_S}s"
    "${N2R[@]}" scene --meta "$META" --cameras "$CAMS" --start "$NCORE_START_S" --out "$W/scene" || fail "NCore -> scene (above)"
    cp "$W/scene/timeline.json" "$W/out/timeline.json"

    # --- 5. The map alignment: no estimate. The USDZ ego poses place the map, then the trajectory offset is checked ---
    phase "align: the USDZ rig trajectory against the clip's (max ${MAP_ALIGN_MAX_M} m)"
    "${N2R[@]}" align --scene "$W/scene" --rig-trajectories "$W/map/rig_trajectories.json" --max-m "$MAP_ALIGN_MAX_M" \
      --out "$W/out/map-alignment.json"
    case $? in
      0) ;;
      3) retry3 aws s3 cp "$W/out/map-alignment.json" "$S3/map-alignment.json" --quiet
         fail "the map does not line up with the clip (map-alignment.json above): wrong drive, time base or scale" ;;
      *) fail "map alignment (above)" ;;
    esac

    # --- 6. The review images: the RDS-HQ boxes on the recorded frames, a check of the conversion ---
    phase "review: first / mid / last frame of each camera"
    "${N2R[@]}" review --meta "$META" --scene "$W/scene" --out "$W/out/review" || fail "review frames (above)"
    retry3 aws s3 sync "$W/out/" "$S3/" --only-show-errors --no-follow-symlinks || fail "upload to $S3/"
    # The offset is measured from the clip, so it is not a run.json param
    run_record output "$S3/map-alignment.json" map-alignment
    run_record output "$S3/review/" review
  fi

  # --- 7. Render: NVIDIA's WSM renderer, offline as FWUSER, with Ray on 127.0.0.1 only (design D6, D10) ---
  # The calls and output names of the pinned commit (docs/design/cosmos3.md checks 5, 6 and 8)
  phase "renderer: cosmos-framework@${COSMOS_FRAMEWORK_REF:0:12}, WSM $WSM_VERSIONS"
  command -v ffprobe >/dev/null || apt_need ffmpeg
  [ -d "$FW/.git" ] || framework_checkout   # wsm_scenario checked it out for the rig
  wsm_venv

  # rds_hq_io, the renderer and its Ray write only rds-hq/, validation.json, render/ and their home
  fw_user
  WSMENV=(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH="$FWHOME/no-hf-token" HF_MODULES_CACHE="$FWHOME/.cache/hf-modules"
          HOME="$FWHOME" XDG_CACHE_HOME="$FWHOME/.cache" TRITON_CACHE_DIR="$FWHOME/.triton" PATH="$(fw_path)")
  phase "rds-hq: write and validate_clip (the map at frame 0, cuboids per frame)"
  fw_writes "$W/out/rds-hq/" "$W/out/validation.json"
  ( cd "$FW" && offline "${WSMENV[@]}" "$WSM_VENV/bin/python" -I "$TOOLS/cosmos3/rds_hq_write.py" --scene "$W/scene" \
      --map "$W/map" --alignment "$W/out/map-alignment.json" --rds-hq-io "$WSM_DIR/skills/scenario-to-rds-hq/scripts" \
      --out "$W/out" )
  ok=$?
  fw_takeback "$W/out/rds-hq" "$W/out/validation.json"
  # rds-hq/ is uploaded and rendered: take no link
  [ -z "$(find "$W/out/rds-hq" -type l -print -quit)" ] || fail "rds_hq_write.py wrote a symbolic link into rds-hq/"
  [ "$ok" = 0 ] || { [ -s "$W/out/validation.json" ] \
                       && retry3 aws s3 cp "$W/out/validation.json" "$S3/validation.json" --quiet --no-follow-symlinks
                     fail "RDS-HQ write or validate_clip (above, validation.json)"; }
  RDS_CID=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["clip_id"])' "$W/out/validation.json") \
    && [[ "$RDS_CID" =~ ^[A-Za-z0-9_-]{1,128}$ ]] || fail "no clip ID in validation.json"

  # Ray and the renders share one offline namespace. The head is on its 127.0.0.1, with token auth and no dashboard, so
  # only the renderer reaches it. The pinned Ray makes no token: root writes it, and bg_stop removes it. The renders run
  # in render/, where Hydra can write its run folder.
  rm -f "$RAY_TOKEN"; fw_writes "$W/render/"
  install -o "$FWUSER" -g "$FWUSER" -m 0600 /dev/null "$RAY_TOKEN" \
    && ( umask 077 && python3 -I -c 'import secrets, sys; open(sys.argv[1], "w").write(secrets.token_hex(32))' "$RAY_TOKEN" ) \
    || fail "cannot write the Ray token"
  export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH="$RAY_TOKEN" RAY_USAGE_STATS_ENABLED=0 RAY_ADDRESS=127.0.0.1:6379
  RAY_BIN="$WSM_VENV/bin/ray"
  phase "render: cosmos-auto-wm version $WSM_VERSIONS, then cosmos-auto-lidar-rangemap --export-control (the renderer's default LiDAR model), offline"
  # The Hydra defaults of cosmos-auto-wm are one front camera, 10 fps and 3 chunks of 100 frames: set them for scene/
  ( cd "$W/render" && offline "${WSMENV[@]}" W="$W" CAMS="$CAMS" RDS_CID="$RDS_CID" WSM_VENV="$WSM_VENV" \
      RAY_BIN="$RAY_BIN" WSM_VERSIONS="$WSM_VERSIONS" bash -c '
    "$RAY_BIN" start --head --node-ip-address=127.0.0.1 --port=6379 --include-dashboard=false --disable-usage-stats >/dev/null \
      || { echo "render: ray start (127.0.0.1, token authentication) failed"; exit 1; }
    rc=0
    for v in $WSM_VERSIONS; do
      echo "render: cosmos-auto-wm version=$v"
      timeout 45m "$WSM_VENV/bin/cosmos-auto-wm" input_root="$W/out/rds-hq" output_root="$W/render/$v" version="$v" \
        s3_spec=no_upload camera_type=ftheta "camera_spec.camera_list=[$CAMS]" input_fps_spec.input_pose_fps=30 \
        resolution_spec=resize_1280x720 output_frame_spec.target_render_fps=30 output_frame_spec.target_chunk_frame=297 \
        output_frame_spec.overlap_frame=0 output_frame_spec.max_chunk=1 skip_resume=true \
        || { echo "render: cosmos-auto-wm version=$v failed"; rc=1; break; }
    done
    [ "$rc" = 1 ] || timeout 30m "$WSM_VENV/bin/cosmos-auto-lidar-rangemap" --input-root "$W/out/rds-hq" \
        --output-root "$W/render/lidar" --clip-id "$RDS_CID" --export-control --no-vis \
      || { echo "render: cosmos-auto-lidar-rangemap failed"; rc=1; }
    "$RAY_BIN" stop --force >/dev/null 2>&1
    exit "$rc"' ) > "$W/render.log" 2>&1
  ok=$?
  bg_stop
  fw_takeback "$W/render"
  tail -60 "$W/render.log"
  [ "$ok" = 0 ] || fail "the render (render.log above)"
  # FWUSER wrote render/: collect nothing from a tree with a link (the copies would follow it)
  for v in $WSM_VERSIONS lidar; do
    [ -z "$(find "$W/render/$v" -type l -print -quit 2>/dev/null)" ] \
      || fail "the render wrote a symbolic link into render/$v/: nothing is collected"
  done
  for v in $WSM_VERSIONS; do
    python3 -I "${WC[@]}" collect --render "$W/render/$v" --cameras "$CAMS" --out "$W/out/controls/wsm${v#v}" \
      || fail "WSM $v controls (above: one 1280 x 720, 30 fps, 297-frame video per camera)"
  done
  python3 -I "${WC[@]}" lidar --render "$W/render/lidar" --out "$W/out/controls/lidar" || fail "LiDAR control (above)"
  run_record param wsm_versions "${WSM_VERSIONS// /,}"
  run_record param lidar_model "renderer default (Pandar128)"   # no lidar_sensor_config/ (docs/design/cosmos3.md D6)

  # --- 8. The WSM half of a clip's review images (virtual cameras have no recorded frames), summary.json, upload ---
  if [ "$WSM_SOURCE" = clip ]; then
    phase "review: the WSM 4 frame beside each review frame"
    "${N2R[@]}" review-wsm --review "$W/out/review" --controls "$W/out/controls/wsm4" || fail "review frames with WSM (above)"
  fi
  python3 -I "${WC[@]}" summary --scene "$W/scene" --validation "$W/out/validation.json" --controls "$W/out/controls" \
    --out "$W/out/summary.json" || fail "summary.json: the controls are incomplete (above)"
  retry3 aws s3 sync "$W/out/" "$S3/" --only-show-errors --no-follow-symlinks || fail "upload to $S3/"
  run_record output "$S3/rds-hq/" rds-hq
  run_record output "$S3/controls/" controls
  run_record output "$S3/summary.json" summary
  [ "$WSM_SOURCE" != scenario ] || { run_record output "$S3/roundtrip.json" roundtrip; run_record output "$S3/scenario/" scenario; }
  [ "$WSM_SOURCE" != sequence ] || run_record output "$S3/map-alignment.json" map-alignment
  local check=review/; [ "$WSM_SOURCE" != scenario ] || check=roundtrip.json; [ "$WSM_SOURCE" != sequence ] || check=map-alignment.json
  phase "SUCCESS: WSM controls in $S3/controls/ ($check before using them)"
}

run_auto() {
  # --- 0. Inputs (before the downloads and the GPU setup) ---
  [ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] \
    || fail "disabling the Cosmos guardrails is not supported (OFFLOAD_GUARDRAIL=1 saves VRAM instead)"
  [[ "$WSM_RUN" =~ ^[A-Za-z0-9_-]{1,80}$ ]] || fail "WSM_RUN must be the run ID of a finished cosmos3-wsm run"
  # CAPTIONS_S3: needed for a clip's WSM run (checked below), not for a scenario's
  [ -z "$CAPTIONS_S3" ] || { [[ "$CAPTIONS_S3" =~ ^s3://[a-z0-9.-]+/datasets/[A-Za-z0-9._/-]+$ ]] \
    && [[ "$CAPTIONS_S3" == "s3://$BUCKET/datasets/"* ]] && [[ "$CAPTIONS_S3" != *..* ]]; } \
    || fail "CAPTIONS_S3 must be a folder under s3://$BUCKET/datasets/ (one <camera>.json per view)"
  [ -z "${SEED:-}" ] || { [[ "$SEED" =~ ^[0-9]{1,10}$ ]] && [ "$SEED" -le 4294967295 ]; } \
    || fail "SEED must be an integer 0-4294967295"
  [ -z "${GUIDANCE:-}" ] || [[ "$GUIDANCE" =~ ^[0-7]$ ]] || fail "GUIDANCE must be an integer 0-7"
  case "$OFFLOAD_GUARDRAIL" in 0|1) ;; *) fail "OFFLOAD_GUARDRAIL must be 0 or 1" ;; esac
  case "$LIDAR_OUT" in 0|1) ;; *) fail "LIDAR_OUT must be 0 or 1" ;; esac
  [[ "$COSMOS_FRAMEWORK_REF" =~ ^[0-9a-f]{40}$ ]] || fail "COSMOS_FRAMEWORK_REF='$COSMOS_FRAMEWORK_REF' must be a 40-hex commit"
  [[ "$QWEN3GUARD_REV" =~ ^[0-9a-f]{40}$ ]] || fail "QWEN3GUARD_REV='$QWEN3GUARD_REV' must be a 40-hex commit"
  [[ "$WAN_VAE_REV" =~ ^[0-9a-f]{40}$ ]] || fail "WAN_VAE_REV='$WAN_VAE_REV' must be a 40-hex commit"
  fetch_tools cosmos3/ cosmos3_presets/ transfer_ncore/ fetch_verified.sh hf_token.sh cache.sh
  [ -n "$CAPTIONS_S3" ] || fetch_tools transfer_spec.py   # the text of a scenario (plan.py scenario-captions)
  # The control videos come from the render step: stop without its pinned dependencies
  [ -f "$TOOLS/cosmos3/wsm-requirements.txt" ] \
    || fail "s3://$BUCKET/code/scripts/cosmos3/wsm-requirements.txt is missing: the renderer's lock comes from the pin step (docs/design/cosmos3.md D10)"
  PLAN=("$TOOLS/cosmos3/plan.py")
  IFACE="$TOOLS/cosmos3/framework-interface.json"
  OFL=(); [ "$OFFLOAD_GUARDRAIL" = 1 ] && OFL=(--offload)
  python3 -I "${PLAN[@]}" interface --file "$IFACE" --ref "$COSMOS_FRAMEWORK_REF" ${OFL[@]+"${OFL[@]}"}
  case $? in
    0) ;;
    3) fail "s3://$BUCKET/code/scripts/cosmos3/framework-interface.json is missing: the framework's CLI flags come from the pin step (docs/design/cosmos3.md D10)" ;;
    *) fail "scripts/cosmos3/framework-interface.json (above)" ;;
  esac
  PDIR="$TOOLS/cosmos3_presets/auto"
  PRESETS=$(python3 -I "${PLAN[@]}" presets "${PRESET:-}" --dir "$PDIR" --mode auto) \
    || fail "invalid PRESET (above; \`launch presets cosmos3\` lists them)"
  read -r GEN_MIN GUARD_MIN UPLOAD_MIN < <(python3 -I "${PLAN[@]}" auto-budget --presets "$(tr ',' '\n' <<< "$PRESETS" | grep -c .)" \
    --lidar-out "$LIDAR_OUT") && [ -n "${UPLOAD_MIN:-}" ] || fail "presets $PRESETS: over the cap (above)"
  budget_guard
  sudo shutdown -h +"$GUARD_MIN" 2>/dev/null || true   # billing guard
  GUARD_END=$(( $(date +%s) + GUARD_MIN * 60 ))
  # This run uses the control videos, clip, start and views of WSM_RUN
  WSM_DIR=$(pai_find_run artifacts cosmos3 "$WSM_RUN" "$BUCKET") \
    || fail "WSM_RUN=$WSM_RUN: no folder of that cosmos3 run in s3://$BUCKET/"
  WSM_S3="s3://$BUCKET/${WSM_DIR%/}"
  aws s3 cp "$WSM_S3/run.json" "$W/wsm-run.json" --quiet \
    || fail "cannot read $WSM_S3/run.json (WSM_RUN must be a finished cosmos3-wsm run)"
  # A scenario's or sequence's run: CID is its RDS-HQ clip name, with no start
  IFS=$'\t' read -r VIEWS CID START_S SCN_RUN WSM_SRC < <(python3 -I "${PLAN[@]}" wsm-run --run-json "$W/wsm-run.json") \
    && [ -n "${WSM_SRC:-}" ] || fail "WSM_RUN=$WSM_RUN (above)"
  [ "$START_S" != - ] || START_S=""; [ "$SCN_RUN" != - ] || SCN_RUN=""
  [ -n "$CAPTIONS_S3" ] || [ -n "$SCN_RUN" ] \
    || fail "CAPTIONS_S3 is needed: WSM_RUN=$WSM_RUN is of a $([ "$WSM_SRC" = sequence ] && echo "sequence of your own" || echo "PhysicalAI-AV clip") (only a scenario's run has its own text)"
  CAMS=$(python3 -I "$TOOLS/transfer_ncore/ncore_plan.py" views --views "$VIEWS" | cut -f2 | paste -sd, -)
  [ -n "$CAMS" ] || fail "views $VIEWS of WSM_RUN"
  echo "wsm_run=$WSM_RUN clip=$CID${START_S:+ start=${START_S}s}${SCN_RUN:+ scenario=$SCN_RUN} views=$VIEWS presets=$PRESETS lidar_out=$LIDAR_OUT guard=+${GUARD_MIN}m"
  # The controls and the captions, on the instance only
  aws s3 sync "$WSM_S3/controls/wsm4/" "$W/controls/wsm4/" --only-show-errors || fail "cannot download $WSM_S3/controls/wsm4/"
  if [ "$LIDAR_OUT" = 1 ]; then
    { aws s3 sync "$WSM_S3/controls/lidar/" "$W/controls/lidar/" --only-show-errors \
        && aws s3 cp "$WSM_S3/timeline.json" "$W/timeline.json" --quiet; } \
      || fail "cannot download the LiDAR control and timeline.json of $WSM_S3"
  fi
  if [ -n "$CAPTIONS_S3" ]; then
    aws s3 sync "${CAPTIONS_S3%/}/" "$W/captions-in/" --only-show-errors || fail "cannot download $CAPTIONS_S3"
  else   # the scenario's requested caption, the same in every view
    aws s3 cp "$WSM_S3/scenario/scenario.json" "$W/scenario.json" --quiet || fail "cannot read $WSM_S3/scenario/scenario.json"
    python3 -I "${PLAN[@]}" scenario-captions --scenario "$W/scenario.json" --cameras "$CAMS" --out "$W/captions-in" \
      || fail "captions from the scenario's description and look (above)"
  fi
  python3 -I "${PLAN[@]}" auto-captions --dir "$PDIR" --presets "$PRESETS" --cameras "$CAMS" --captions "$W/captions-in" \
    --out "$W/out/captions" --texts "$W/texts.json" || fail "captions (above: CAPTIONS_S3 holds one <camera>.json per view)"
  # IDs and settings only (no caption text)
  run_record param mode "$MODE"; run_record param wsm_run "$WSM_RUN"; run_record param views "$VIEWS"
  run_record param presets "$PRESETS"; run_record param lidar_out "$LIDAR_OUT"
  run_record param offload_guardrail "$OFFLOAD_GUARDRAIL"
  for v in SEED GUIDANCE; do [ -z "${!v:-}" ] || run_record param "${v,,}" "${!v}"; done
  if [ -n "$SCN_RUN" ] || [ "$WSM_SRC" = sequence ]; then   # the terms of the WSM run
    if [ -n "$SCN_RUN" ]; then run_record param scenario_run "$SCN_RUN"; run_record param scenario_clip "$CID"
    else run_record param sequence_clip "$CID"; fi
    run_record param data_licence "$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["params"].get("data_licence", ""))' "$W/wsm-run.json")"
  else
    run_record param clip_id "$CID"; run_record param ncore_start_s "$START_S"
    run_record param data_licence "NVIDIA AV dataset licence (the clip) and NVIDIA AV NuRec dataset licence (the map): derived outputs confidential, keep in the private bucket"
  fi
  run_record input "$WSM_S3/controls/" wsm-controls   # lineage: WSM_RUN is the parent
  if [ -n "$CAPTIONS_S3" ]; then
    run_record input "${CAPTIONS_S3%/}/" captions
  else
    run_record param captions_from scenario
    run_record param scenario_look "$(python3 -I "$TOOLS/transfer_spec.py" scenario-prompt --look --scenario "$W/scenario.json")"
  fi
  negative_source

  # --- 1. The HF token and licence (stop before the downloads), and the shared cache (read-only) ---
  export HOME="${HOME:-/root}"
  . "$TOOLS/fetch_verified.sh" && install_uv || fail "uv install (scripts/fetch_verified.sh)"
  . "$TOOLS/hf_token.sh" && hf_token_export && hf_token_check nvidia/Cosmos-Guardrail1 \
    || fail "Hugging Face token or licence (the hf lines above)"
  run_record hf_account "$HF_ACCOUNT"   # run.json: the HF account whose licence the download used (name only, no token)
  export PAI_CACHE_MODE=read-only
  . "$TOOLS/cache.sh"

  # --- 2. The models at the pinned revisions, outside the root home. The token ends here ---
  HUB="${HF_HUB_CACHE:-$W/hf/hub}"
  TA_REV=$(pinned_rev nvidia/Cosmos3-Nano-Transfer-Auto) && GUARDRAIL1_REV=$(pinned_rev nvidia/Cosmos-Guardrail1) \
    || fail "model revisions (scripts/cache_manifest.json, above)"
  phase "models: nvidia/Cosmos3-Nano-Transfer-Auto@${TA_REV:0:12}, nvidia/Cosmos-Guardrail1@${GUARDRAIL1_REV:0:12}, Qwen/Qwen3Guard-Gen-0.6B@${QWEN3GUARD_REV:0:12}, $WAN_VAE_FILE@${WAN_VAE_REV:0:12}"
  TA_SNAP=$(hf_snapshot nvidia/Cosmos3-Nano-Transfer-Auto "$TA_REV") \
    && hf_snapshot nvidia/Cosmos-Guardrail1 "$GUARDRAIL1_REV" >/dev/null \
    && hf_snapshot Qwen/Qwen3Guard-Gen-0.6B "$QWEN3GUARD_REV" >/dev/null \
    && hf_snapshot "$WAN_VAE_REPO" "$WAN_VAE_REV" "$WAN_VAE_FILE" >/dev/null \
    || fail "model download at the pinned revisions (a 403 above = accept the model licence on huggingface.co)"
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  run_record model nvidia/Cosmos3-Nano-Transfer-Auto "$TA_REV" hf
  run_record model nvidia/Cosmos-Guardrail1 "$GUARDRAIL1_REV" hf
  run_record model Qwen/Qwen3Guard-Gen-0.6B "$QWEN3GUARD_REV" hf
  run_record model "$WAN_VAE_REPO" "$WAN_VAE_REV" hf

  # --- 3. The HF overlay, as for predict (the LiDAR VAE is read without a revision: refs/main = TA_REV) ---
  python3 -I "${PLAN[@]}" hf-overlay --hub "$HUB" --out "$W/hf-overlay/hub" \
    --copy "Qwen/Qwen3Guard-Gen-0.6B=$QWEN3GUARD_REV" --link "nvidia/Cosmos-Guardrail1=$GUARDRAIL1_REV" \
    --link "nvidia/Cosmos3-Nano-Transfer-Auto=$TA_REV" --link "$WAN_VAE_REPO=$WAN_VAE_REV" \
    || fail "HF overlay (above)"
  hf_cache_env "$W/hf-overlay"
  export HF_HUB_OFFLINE=1

  # --- 4. The framework env (8 GPUs, driver 580 or later) ---
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  [[ "${DRIVER%%.*}" =~ ^[0-9]+$ ]] && [ "${DRIVER%%.*}" -ge 580 ] \
    || fail "NVIDIA driver '${DRIVER:-none}' is below 580 (CUDA 13, uv group cu130-train): use a DLAMI with a newer driver"
  NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')
  [ "$NGPU" = 8 ] || fail "Cosmos 3 (Nano Transfer-Auto) runs on 8 GPUs (--cp-size 8); this instance has ${NGPU:-0} (COSMOS3_AUTO_TYPES)"
  run_record param driver "$DRIVER"; run_record param cp_size "$NGPU"
  command -v ffprobe >/dev/null || apt_need ffmpeg
  phase "framework: cosmos-framework@${COSMOS_FRAMEWORK_REF:0:12} (uv sync --locked, cu130-train, guardrail extra)"
  framework_checkout
  ( cd "$FW" && COSMOS_TRAINING=0 COSMOS_INTERNAL=0 UV_CACHE_DIR="$W/uv-cache" timeout 40m \
      uv sync --locked --python 3.13 --group cu130-train --extra train --extra guardrail ) \
    || fail "uv sync --locked of cosmos-framework (above)"
  run_record param uv_group cu130-train
  hf_cli_env "$W/uv-cache-fw"
  cp -a "$W/hf-cli-env" "$W/hf-cli-env.root" && cp -a "$W/uv-cache-fw" "$W/uv-cache-fw.root" \
    || fail "cannot keep root's copy of the framework's hf CLI environment"
  FWPY="$FW/.venv/bin/python"
  FWENV=(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE=1 HF_TOKEN_PATH="$FWHOME/no-hf-token" HF_MODULES_CACHE="$FWHOME/.cache/hf-modules" COSMOS_TRAINING=0 COSMOS_INTERNAL=0
         IMAGINAIRE_HF_CLI_ENVIRONMENT="$W/hf-cli-env" UV_OFFLINE=1 UV_CACHE_DIR="$W/uv-cache-fw"
         HOME="$FWHOME" XDG_CACHE_HOME="$FWHOME/.cache" TRITON_CACHE_DIR="$FWHOME/.triton"
         TORCHINDUCTOR_CACHE_DIR="$FWHOME/.inductor" PATH="$(fw_path)")
  # root keeps the framework venv and $W/uv-cache: no offline step can change the code of a later step (the face blur)
  fw_user
  fw_fresh; fw_writes "$W/out/text-pass.json"

  # --- 5. The negative prompt and the text pre-check of all captions and the override (raise_on_error=True) ---
  negative_plan auto --dir "$PDIR" --presets "$PRESETS" --interface "$IFACE" --checkout "$FW"
  phase "text pre-check: $PRESETS x ${CAMS//,/ } (raise_on_error=True)"
  ( cd "$FW" && offline "${FWENV[@]}" timeout 30m "$FWPY" -I "$TOOLS/cosmos3/guardrail_pass.py" --interface "$IFACE" \
      --texts "$W/texts.json" --offload "$OFFLOAD_GUARDRAIL" --out "$W/out/text-pass.json" ) > "$W/text-pass.log" 2>&1
  ok=$?
  fw_takeback "$W/out/text-pass.json"
  cat "$W/text-pass.log"
  [ "$ok" = 0 ] || fail "text pre-check (exit $ok, above): the guardrail text runner did not run, nothing is generated"
  negative_passed

  # --- 6. Generation: one torchrun process for all presets, so that the model loads once ---
  mkdir -p "$W/out/meta" && fw_fresh && fw_writes "$W/gen/"
  PASSED=$(python3 -I "${PLAN[@]}" auto-requests --dir "$PDIR" --presets "$PRESETS" --cameras "$CAMS" --clip-id "$CID" \
    --controls "$W/controls" --captions "$W/out/captions" --text-pass "$W/out/text-pass.json" --negative "$W/negative.json" \
    --lidar-out "$LIDAR_OUT" --out "$W/requests.jsonl" ${SEED:+--seed "$SEED"} ${GUIDANCE:+--guidance "$GUIDANCE"}) \
    || fail "requests (above)"
  cp "$W/requests.jsonl" "$W/out/meta/requests.jsonl"
  RC=0 COVERAGE=none GUARD_BY=framework DONE=""
  [ "$LIDAR_OUT" = 1 ] && GUARD_BY=runner
  if [ -n "$PASSED" ]; then
    GEN_ARGS=$(python3 -I "${PLAN[@]}" auto-argv --interface "$IFACE" --requests "$W/requests.jsonl" --out-dir "$W/gen" \
      --checkpoint "$TA_SNAP" --cp-size "$NGPU" ${OFL[@]+"${OFL[@]}"}) || fail "framework arguments (above)"
    readarray -t GEN_ARGV <<< "$GEN_ARGS"
    LEFT=$(( (GUARD_END - UPLOAD_MIN * 60 - $(date +%s)) / 60 )); [ "$LEFT" -le "$GEN_MIN" ] || LEFT=$GEN_MIN
    [ "$LEFT" -ge 5 ] || fail "no time left for the generation before the billing guard (${LEFT}m)"
    phase "generate: $PASSED, Cosmos 3 (Nano Transfer-Auto) on $NGPU GPUs (LIDAR_OUT=$LIDAR_OUT), guardrails on (budget ${LEFT}m)"
    # --local-addr: torchrun's store and MASTER_ADDR default to the host name, which does not resolve in the
    # loopback-only namespace (the ranks would wait 300 s and fail)
    ( cd "$FW" && offline "${FWENV[@]}" NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo timeout "${LEFT}m" \
        "$FW/.venv/bin/torchrun" --standalone --local-addr=127.0.0.1 --nproc-per-node="$NGPU" "${GEN_ARGV[@]}" ) \
      > "$W/out/infer.log" 2>&1
    RC=$?
    tail -60 "$W/out/infer.log"
    phase "generate done rc=$RC"
    # The offline process owns gen/: do not follow links
    [ ! -f "$W/gen/setup_args.json" ] || cp -P "$W/gen/setup_args.json" "$W/out/meta/setup_args-generate.json"
    LOGS=(--log "$W/out/infer.log")

    # --- 7. Camera + LiDAR: the runner blurs all views and collects only the presets that it could blur (D2) ---
    if [ "$LIDAR_OUT" = 1 ]; then
      python3 -I "${PLAN[@]}" auto-videos --interface "$IFACE" --gen "$W/gen" --clip-id "$CID" --presets "$PASSED" \
        --cameras "$CAMS" --blurred "$W/blurred" --out "$W/videos.tsv" || fail "face-blur list (above)"
      LEFT=$(( (GUARD_END - UPLOAD_MIN * 60 - $(date +%s)) / 60 ))
      [ "$LEFT" -ge 5 ] || fail "no time left for the runner's face blur before the billing guard (${LEFT}m)"
      phase "face blur: every view of $PASSED (the runner's pass on the joint camera + LiDAR output)"
      fw_fresh; fw_writes "$W/blurred/" "$W/out/meta/blur-pass.json"
      ( cd "$FW" && offline "${FWENV[@]}" timeout "${LEFT}m" "$FWPY" -I "$TOOLS/cosmos3/guardrail_pass.py" --interface "$IFACE" \
          --videos "$W/videos.tsv" --offload "$OFFLOAD_GUARDRAIL" --out "$W/out/meta/blur-pass.json" ) \
        > "$W/out/meta/blur-pass.log" 2>&1
      ok=$?
      fw_takeback "$W/out/meta/blur-pass.json"
      tail -20 "$W/out/meta/blur-pass.log"
      [ "$ok" = 0 ] || { RC=1; phase "WARN: the runner's face blur did not run (exit $ok): no view is uploaded"; }
      LOGS+=(--log "$W/out/meta/blur-pass.log")
    fi

    # --- 8. Guardrail evidence, as for predict ---
    COVERAGE=$(python3 -I "${PLAN[@]}" evidence --setup-args "$W/out/meta/setup_args-generate.json" "${LOGS[@]}" \
        --ref "$COSMOS_FRAMEWORK_REF") || {
      run_record param guardrails not_verified
      retry3 aws s3 sync "$W/out/meta/" "$S3/meta/" --only-show-errors --no-follow-symlinks
      retry3 aws s3 cp "$W/out/infer.log" "$S3/infer.log" --quiet --no-follow-symlinks
      fail "no evidence that the Cosmos guardrails ran (above): only meta/ and infer.log are uploaded"; }
    run_record param guardrails true
    [ "$COVERAGE" = text+face_blur ] \
      || phase "WARNING: guardrail coverage $COVERAGE: the coverage line of the pinned framework is not in the log (docs/design/cosmos3.md D2, check 3)"

    # --- 9. Only presets with all views (and LiDAR) go to outputs/<preset>/. Root takes them back at once, so that the
    #     LiDAR points step cannot change them ---
    BLUR=(); [ "$LIDAR_OUT" = 1 ] && BLUR=(--blurred "$W/blurred" --blur-pass "$W/out/meta/blur-pass.json")
    python3 -I "${PLAN[@]}" auto-collect --interface "$IFACE" --gen "$W/gen" --clip-id "$CID" --presets "$PASSED" \
      --cameras "$CAMS" --lidar-out "$LIDAR_OUT" --outputs "$W/out/outputs" --out "$W/collect.json" ${BLUR[@]+"${BLUR[@]}"} \
      || fail "collect the outputs (above)"
    [ ! -d "$W/out/outputs" ] || fw_takeback "$W/out/outputs"
    DONE=$(python3 -I -c 'import json, sys; print(",".join(p for p, r in json.load(open(sys.argv[1])).items() if r["ok"]))' \
      "$W/collect.json")

    # --- 10. The LiDAR points for POINTS_S3 of launch autolabel. The offline process writes only to an empty points/,
    #     and root copies only regular files with the expected names ---
    if [ "$LIDAR_OUT" = 1 ] && [ -n "$DONE" ]; then
      phase "points: LiDAR sweeps of $DONE (the framework's Pandar128 rays, the WSM timeline)"
      fw_fresh; fw_writes "$W/points/"
      ( cd "$FW" && offline "${FWENV[@]}" timeout 30m "$FWPY" -I "$TOOLS/cosmos3/lidar_points.py" \
          --interface "$IFACE" --timeline "$W/timeline.json" --outputs "$W/out/outputs" --points "$W/points" \
          --clip-id "$CID" --presets "$DONE" --out "$W/points/points.json" ) || phase "WARN: LiDAR points (above)"
      python3 -I "${PLAN[@]}" auto-points --points "$W/points" --outputs "$W/out/outputs" --clip-id "$CID" \
        --presets "$DONE" --out "$W/out/meta/points.json" || phase "WARN: LiDAR points: copy (above, meta/points.json)"
    fi
  fi
  run_record param guardrail_coverage "$COVERAGE"; run_record param video_guardrail_by "$GUARD_BY"
  # Transfer-Auto is not gated: transfer-mv runs view_integrity (docs/design/video-quality-gate.md D1)
  run_record param quality_gate_status off
  [ -f "$W/collect.json" ] || echo '{}' > "$W/collect.json"

  # --- 11. Upload (confidential: to <run>/ only) and summary.json ---
  UP_OK=1
  for v in outputs captions meta; do
    [ ! -d "$W/out/$v" ] || retry3 aws s3 sync "$W/out/$v/" "$S3/$v/" --only-show-errors --no-follow-symlinks \
      || { UP_OK=0; phase "WARN: $v/ upload failed"; }
  done
  for v in infer.log text-pass.json; do
    [ ! -f "$W/out/$v" ] || retry3 aws s3 cp "$W/out/$v" "$S3/$v" --quiet --no-follow-symlinks \
      || { UP_OK=0; phase "WARN: $v upload failed"; }
  done
  EXTRA=(); [ "$LIDAR_OUT" = 1 ] && EXTRA=(--blur-pass "$W/out/meta/blur-pass.json" --points "$W/out/meta/points.json")
  read -r OK TOTAL < <(python3 -I "${PLAN[@]}" auto-summary --run-id "$RUN_ID" --s3 "$S3" --clip-id "$CID" --views "$VIEWS" \
    --presets "$PRESETS" --cameras "$CAMS" --collect "$W/collect.json" --text-pass "$W/out/text-pass.json" \
    --coverage "$COVERAGE" --video-guardrail-by "$GUARD_BY" --lidar-out "$LIDAR_OUT" --upload-ok "$UP_OK" \
    --out "$W/out/summary.json" ${EXTRA[@]+"${EXTRA[@]}"})
  retry3 aws s3 cp "$W/out/summary.json" "$S3/summary.json" --quiet || { UP_OK=0; phase "WARN: summary upload failed"; }
  run_record output "$S3/outputs/" outputs; run_record output "$S3/captions/" captions; run_record output "$S3/summary.json" summary
  if [ "$RC" = 0 ] && [ "$UP_OK" = 1 ] && [ "${TOTAL:-0}" -gt 0 ] && [ "${OK:-0}" = "${TOTAL:-0}" ]; then
    phase "SUCCESS: $OK/$TOTAL preset(s) x ${CAMS//,/ } in $S3/outputs/ (guardrail coverage $COVERAGE, video guardrail by $GUARD_BY)"
  else
    phase "INCOMPLETE: rc=$RC presets=${OK:-0}/${TOTAL:-0} upload_ok=$UP_OK (summary.json, text-pass.json, infer.log, meta/)"
    exit 1
  fi
}

run_caption() {
  # --- 0. Inputs (before the downloads and the GPU setup) ---
  [ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] \
    || fail "disabling the Cosmos guardrails is not supported (OFFLOAD_GUARDRAIL=1 saves VRAM instead)"
  local p ok=0 name n=0
  CLIPS_PREFIX="${CLIPS_PREFIX%/}"
  # = WINDOW_FOLDER of stages.py, a folder that Cosmos3InstanceRole reads
  [[ "$CLIPS_PREFIX" =~ ^clips/source=[a-z0-9][a-z0-9-]{1,31}/drive_id=[a-z0-9][a-z0-9-]{2,62}/window=[1-9][0-9]{0,3}s$ ]] \
    || fail "CLIPS_PREFIX must be a drive's window folder clips/source=<source>/drive_id=<drive>/window=<L>s of s3://$BUCKET/"
  [[ "$CAMERA" =~ ^[a-z0-9][a-z0-9_-]{0,63}$ ]] || fail "CAMERA must be a camera ID of the drive (lower case, digits, '_-')"
  [ -z "$MAX_CLIPS" ] || [[ "$MAX_CLIPS" =~ ^[1-9][0-9]{0,2}$ ]] || fail "MAX_CLIPS must be a positive integer"
  case "$OFFLOAD_GUARDRAIL" in 0|1) ;; *) fail "OFFLOAD_GUARDRAIL must be 0 or 1" ;; esac
  [[ "$COSMOS_FRAMEWORK_REF" =~ ^[0-9a-f]{40}$ ]] || fail "COSMOS_FRAMEWORK_REF='$COSMOS_FRAMEWORK_REF' must be a 40-hex commit"
  [[ "$QWEN3GUARD_REV" =~ ^[0-9a-f]{40}$ ]] || fail "QWEN3GUARD_REV='$QWEN3GUARD_REV' must be a 40-hex commit"
  # plan.py imports transfer_ncore/ncore_plan.py, and its caption-collect uses layout.py
  fetch_tools cosmos3/ transfer_ncore/ fetch_verified.sh hf_token.sh cache.sh layout.py
  PLAN=("$TOOLS/cosmos3/plan.py")
  IFACE="$TOOLS/cosmos3/framework-interface.json"
  OFL=(); [ "$OFFLOAD_GUARDRAIL" = 1 ] && OFL=(--offload)
  python3 -I "${PLAN[@]}" interface --file "$IFACE" --ref "$COSMOS_FRAMEWORK_REF" ${OFL[@]+"${OFL[@]}"}
  case $? in
    0) ;;
    3) fail "s3://$BUCKET/code/scripts/cosmos3/framework-interface.json is missing: the framework's CLI flags come from the pin step (docs/design/cosmos3.md D10)" ;;
    *) fail "scripts/cosmos3/framework-interface.json (above)" ;;
  esac
  # The maximum clip count = stages.py COSMOS3_CAPTION_MAX_CLIPS
  read -r NCLIPS GEN_MIN GUARD_MIN UPLOAD_MIN < <(python3 -I "${PLAN[@]}" caption-budget --max-clips "$MAX_CLIPS") \
    && [ -n "${UPLOAD_MIN:-}" ] || fail "MAX_CLIPS=$MAX_CLIPS: over the cap (above)"
  budget_guard
  sudo shutdown -h +"$GUARD_MIN" 2>/dev/null || true   # billing guard
  GUARD_END=$(( $(date +%s) + GUARD_MIN * 60 ))
  echo "clips_prefix=$CLIPS_PREFIX camera=$CAMERA max_clips=$NCLIPS guard=+${GUARD_MIN}m"
  # No caption text in run.json
  run_record param mode "$MODE"; run_record param clips_prefix "$CLIPS_PREFIX"; run_record param camera "$CAMERA"
  run_record param max_clips "$NCLIPS"
  run_record param offload_guardrail "$OFFLOAD_GUARDRAIL"
  run_record param data_licence "source data licence of the input clips (PhysicalAI-AV-derived clips: NVIDIA AV dataset licence, derived outputs confidential, keep in the private bucket)"

  # --- 1. The clips (CAMERA of the first NCLIPS windows) and their Stage 3b captions, before the models. The clips
  #     stay on the instance ---
  SRC="s3://$BUCKET/$CLIPS_PREFIX"
  aws s3 cp "$SRC/clips.json" "$W/clips.json" --quiet \
    || fail "cannot read $SRC/clips.json (Stage 3a's clips in the artifacts bucket: \`data sync-clips --drive\` or [storage.replica] enabled = true)"
  CLIP_TSV=$(python3 -I "${PLAN[@]}" caption-plan --index "$W/clips.json" --camera "$CAMERA" --max-clips "$NCLIPS" \
    --out "$W/plan.json") || fail "$SRC/clips.json (above)"
  run_record input "$SRC/clips.json" clips_index
  mkdir -p "$W/clips" "$W/stage3b"
  while IFS=$'\t' read -r _ name; do
    [ -n "$name" ] || continue
    mkdir -p "$W/clips/${name%/*}" "$W/stage3b/${name%/*}"
    if aws s3 cp "$SRC/$name" "$W/clips/$name" --quiet < /dev/null; then run_record input "$SRC/$name" clip
    else phase "WARN: cannot download $SRC/$name (its caption_error says so)"; fi
    if aws s3 cp "$SRC/${name%.mp4}.captions.json" "$W/stage3b/${name%.mp4}.captions.json" --quiet < /dev/null 2>/dev/null; then
      run_record input "$SRC/${name%.mp4}.captions.json" stage3b-captions; n=$((n + 1))
    fi
  done <<< "$CLIP_TSV"
  ls "$W/clips"/clip=*/*.mp4 >/dev/null 2>&1 || fail "no clip of $SRC/clips.json could be downloaded"
  STAGE3B=()
  if [ "$n" -gt 0 ]; then
    STAGE3B=(--stage3b "$W/stage3b" --stage3b-uri "$SRC/clip=*/$CAMERA.captions.json")
  else
    phase "no Stage 3b $CAMERA.captions.json beside the clips in $SRC/: Cosmos 3 only"
  fi

  # --- 2. The HF token and licence (stop before the downloads), and the shared cache (read-only) ---
  export HOME="${HOME:-/root}"
  . "$TOOLS/fetch_verified.sh" && install_uv || fail "uv install (scripts/fetch_verified.sh)"
  . "$TOOLS/hf_token.sh" && hf_token_export && hf_token_check nvidia/Cosmos-Guardrail1 \
    || fail "Hugging Face token or licence (the hf lines above)"
  run_record hf_account "$HF_ACCOUNT"   # run.json: the HF account whose licence the download used (name only, no token)
  export PAI_CACHE_MODE=read-only
  . "$TOOLS/cache.sh"

  # --- 3. The models at the pinned revisions, less the generation side that a reasoner-only run does not make
  #     (inference/args.py reasoner_only_overrides). The token ends here ---
  HUB="${HF_HUB_CACHE:-$W/hf/hub}"
  NANO_REV=$(pinned_rev nvidia/Cosmos3-Nano) && GUARDRAIL1_REV=$(pinned_rev nvidia/Cosmos-Guardrail1) \
    || fail "model revisions (scripts/cache_manifest.json, above)"
  phase "models: nvidia/Cosmos3-Nano@${NANO_REV:0:12}, nvidia/Cosmos-Guardrail1@${GUARDRAIL1_REV:0:12}, Qwen/Qwen3Guard-Gen-0.6B@${QWEN3GUARD_REV:0:12}"
  NANO_SNAP=$(hf_snapshot nvidia/Cosmos3-Nano "$NANO_REV") \
    && hf_snapshot nvidia/Cosmos-Guardrail1 "$GUARDRAIL1_REV" >/dev/null \
    && hf_snapshot Qwen/Qwen3Guard-Gen-0.6B "$QWEN3GUARD_REV" >/dev/null \
    || fail "model download at the pinned revisions (a 403 above = accept the model licence on huggingface.co)"
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  run_record model nvidia/Cosmos3-Nano "$NANO_REV" hf
  run_record model nvidia/Cosmos-Guardrail1 "$GUARDRAIL1_REV" hf
  run_record model Qwen/Qwen3Guard-Gen-0.6B "$QWEN3GUARD_REV" hf

  # --- 4. The HF overlay, as for predict ---
  python3 -I "${PLAN[@]}" hf-overlay --hub "$HUB" --out "$W/hf-overlay/hub" \
    --copy "Qwen/Qwen3Guard-Gen-0.6B=$QWEN3GUARD_REV" --link "nvidia/Cosmos-Guardrail1=$GUARDRAIL1_REV" \
    --link-dir "nvidia/Cosmos3-Nano=$NANO_REV:sound_tokenizer" \
    || fail "HF overlay (above)"
  hf_cache_env "$W/hf-overlay"
  export HF_HUB_OFFLINE=1

  # --- 5. The framework env, as for predict (TorchCodec reads the videos with FFmpeg) ---
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  [[ "${DRIVER%%.*}" =~ ^[0-9]+$ ]] && [ "${DRIVER%%.*}" -ge 580 ] \
    || fail "NVIDIA driver '${DRIVER:-none}' is below 580 (CUDA 13, uv group cu130-train): use a DLAMI with a newer driver"
  run_record param driver "$DRIVER"
  command -v ffprobe >/dev/null || apt_need ffmpeg
  phase "framework: cosmos-framework@${COSMOS_FRAMEWORK_REF:0:12} (uv sync --locked, cu130-train, guardrail extra)"
  framework_checkout
  ( cd "$FW" && COSMOS_TRAINING=0 COSMOS_INTERNAL=0 UV_CACHE_DIR="$W/uv-cache" timeout 40m \
      uv sync --locked --python 3.13 --group cu130-train --extra train --extra guardrail ) \
    || fail "uv sync --locked of cosmos-framework (above)"
  run_record param uv_group cu130-train
  hf_cli_env "$W/uv-cache-fw"
  cp -a "$W/hf-cli-env" "$W/hf-cli-env.root" && cp -a "$W/uv-cache-fw" "$W/uv-cache-fw.root" \
    || fail "cannot keep root's copy of the framework's hf CLI environment"
  FWPY="$FW/.venv/bin/python"
  FWENV=(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE=1 HF_TOKEN_PATH="$FWHOME/no-hf-token" HF_MODULES_CACHE="$FWHOME/.cache/hf-modules" COSMOS_TRAINING=0 COSMOS_INTERNAL=0
         IMAGINAIRE_HF_CLI_ENVIRONMENT="$W/hf-cli-env" UV_OFFLINE=1 UV_CACHE_DIR="$W/uv-cache-fw"
         HOME="$FWHOME" XDG_CACHE_HOME="$FWHOME/.cache" TRITON_CACHE_DIR="$FWHOME/.triton"
         TORCHINDUCTOR_CACHE_DIR="$FWHOME/.inductor" PATH="$(fw_path)")
  fw_user

  # --- 6. The text pre-check of the caption prompt (design D2). If it does not pass, no clip is captioned ---
  python3 -I "${PLAN[@]}" caption-texts --out "$W/texts.json" || fail "caption prompt (above)"
  phase "text pre-check: the caption prompt (raise_on_error=True)"
  fw_fresh; fw_writes "$W/out/text-pass.json"
  fw_step 30 "$W/text-pass.log" "${FWENV[@]}" "$FWPY" -I "$TOOLS/cosmos3/guardrail_pass.py" --interface "$IFACE" \
    --texts "$W/texts.json" --offload "$OFFLOAD_GUARDRAIL" --out "$W/out/text-pass.json"
  ok=$?
  fw_takeback "$W/out/text-pass.json"
  cat "$W/text-pass.log"
  [ "$ok" = 0 ] || fail "text pre-check (exit $ok, above): the guardrail text runner did not run, nothing is captioned"

  # --- 7. Captions (the Nano reasoner. --keep-going: a refused clip does not stop the others). Upstream writes only
  #     text that passes to reasoner_text.txt. The uploaded infer.log has no refused text, and the raw log stays on
  #     the instance ---
  mkdir -p "$W/out/meta" "$W/gen"
  NREQ=$(python3 -I "${PLAN[@]}" caption-requests --plan "$W/plan.json" --clips "$W/clips" \
    --text-pass "$W/out/text-pass.json" --out "$W/requests.jsonl") || fail "requests (above)"
  cp "$W/requests.jsonl" "$W/out/meta/requests.jsonl"
  RC=0 COVERAGE=none
  T_START=$(date +%s.%N); T_END=$T_START
  : > "$W/infer.raw.log"
  if [ "$NREQ" -gt 0 ]; then
    GEN_ARGS=$(python3 -I "${PLAN[@]}" caption-argv --interface "$IFACE" --requests "$W/requests.jsonl" --out-dir "$W/gen" \
      --checkpoint "$NANO_SNAP" ${OFL[@]+"${OFL[@]}"}) || fail "framework arguments (above)"
    readarray -t GEN_ARGV <<< "$GEN_ARGS"
    LEFT=$(( (GUARD_END - UPLOAD_MIN * 60 - $(date +%s)) / 60 )); [ "$LEFT" -le "$GEN_MIN" ] || LEFT=$GEN_MIN
    [ "$LEFT" -ge 5 ] || fail "no time left for the captions before the billing guard (${LEFT}m)"
    phase "caption: $NREQ clip(s), Cosmos 3 Reasoner, guardrails on (budget ${LEFT}m)"
    fw_fresh; fw_writes "$W/gen/"; fw_nano_tokenizer hand
    T_START=$(date +%s.%N)
    fw_step "$LEFT" "$W/infer.raw.log" "${FWENV[@]}" "$FWPY" "${GEN_ARGV[@]}"
    RC=$?
    fw_nano_tokenizer back
    T_END=$(date +%s.%N)
    python3 -I "${PLAN[@]}" redact --log "$W/infer.raw.log" --out "$W/out/infer.log" >/dev/null \
      || fail "cannot redact infer.log (above): nothing is uploaded"
    tail -60 "$W/out/infer.log"
    phase "caption done rc=$RC"

    # --- 8. Guardrail evidence, as for predict (the scope is text with the reasoner-only line) ---
    [ -L "$W/gen/setup_args.json" ] || [ ! -f "$W/gen/setup_args.json" ] \
      || cp -P "$W/gen/setup_args.json" "$W/out/meta/setup_args-caption.json"
    COVERAGE=$(python3 -I "${PLAN[@]}" evidence --setup-args "$W/out/meta/setup_args-caption.json" \
        --log "$W/infer.raw.log" --ref "$COSMOS_FRAMEWORK_REF" --reasoner) || {
      run_record param guardrails not_verified
      retry3 aws s3 sync "$W/out/meta/" "$S3/meta/" --only-show-errors --no-follow-symlinks
      retry3 aws s3 cp "$W/out/infer.log" "$S3/infer.log" --quiet --no-follow-symlinks
      fail "no evidence that the Cosmos guardrails ran (above): only meta/ and infer.log are uploaded"; }
    run_record param guardrails true
    [ "$COVERAGE" = text ] \
      || phase "WARNING: guardrail coverage $COVERAGE: the reasoner-only line of the pinned framework is missing (docs/design/cosmos3.md D2)"
  fi
  run_record param guardrail_coverage "$COVERAGE"

  # --- 9. captions.json (the Stage 3b layout), compare.json and compare.md (no score) ---
  python3 -I "${PLAN[@]}" caption-collect --plan "$W/plan.json" --gen "$W/gen" --clips "$W/clips" --log "$W/infer.raw.log" \
    --bucket "$BUCKET" --clips-prefix "$CLIPS_PREFIX" --s3 "$S3" --run-id "$RUN_ID" --model-revision "$NANO_REV" \
    --started "$T_START" --ended "$T_END" --text-pass "$W/out/text-pass.json" --out-dir "$W/out" \
    ${STAGE3B[@]+"${STAGE3B[@]}"} || fail "collect the captions (above)"

  # --- 10. Upload (confidential: to <run>/ only) and summary.json ---
  UP_OK=1
  retry3 aws s3 sync "$W/out/meta/" "$S3/meta/" --only-show-errors --no-follow-symlinks \
    || { UP_OK=0; phase "WARN: meta/ upload failed"; }
  for name in captions.json compare.json compare.md infer.log text-pass.json; do
    [ ! -f "$W/out/$name" ] || retry3 aws s3 cp "$W/out/$name" "$S3/$name" --quiet --no-follow-symlinks \
      || { UP_OK=0; phase "WARN: $name upload failed"; }
  done
  read -r OK TOTAL < <(python3 -I "${PLAN[@]}" caption-summary --out-dir "$W/out" --run-id "$RUN_ID" --s3 "$S3" \
    --clips-prefix "$CLIPS_PREFIX" --text-pass "$W/out/text-pass.json" --coverage "$COVERAGE" --upload-ok "$UP_OK" \
    --out "$W/out/summary.json")
  retry3 aws s3 cp "$W/out/summary.json" "$S3/summary.json" --quiet || { UP_OK=0; phase "WARN: summary upload failed"; }
  run_record output "$S3/captions.json" captions; run_record output "$S3/compare.json" compare
  run_record output "$S3/compare.md" compare-md; run_record output "$S3/summary.json" summary
  # As for Stage 3b, one caption is a success (a clip without one has caption_error)
  if [ "$RC" = 0 ] && [ "$UP_OK" = 1 ] && [ "${OK:-0}" -gt 0 ]; then
    phase "SUCCESS: ${OK}/${TOTAL} clip(s) captioned in $S3/captions.json, side by side with Stage 3b in compare.md (guardrail coverage $COVERAGE)"
  else
    phase "INCOMPLETE: rc=$RC captions=${OK:-0}/${TOTAL:-0} upload_ok=$UP_OK (summary.json, text-pass.json, infer.log)"
    exit 1
  fi
}

# Write the quality gate status when decide does not (the status.json layout of scripts/quality_gate.py)
qg_status() {   # <status> <reason>
  QG_STATUS="$1" QG_NOTE="$1: $2"
  python3 -I -c 'import json, sys; json.dump({"status": sys.argv[1], "reason": sys.argv[2]}, open(sys.argv[3], "w"))' \
    "$1" "$2" "$QG/status.json"
}
# view_integrity of every output against its input, up to UPLOAD_MIN before the billing guard. A failure leaves no
# result, so decide reports failed.
qg_integrity() {   # <stage>
  local left=$(( GUARD_END - UPLOAD_MIN * 60 - $(date +%s) ))
  [ "$left" -le 1800 ] || left=1800
  [ "$left" -gt 60 ] || { echo "integrity: no time left" >> "$QG/errors.txt"; return 0; }
  phase "quality gate: view integrity (budget ${left}s)"
  timeout "${left}s" python3 -I "$TOOLS/quality_gate.py" integrity --stage "$1" --gate "$QG" --manifest "$MAN" \
    --inputs "$IN" --outputs "$OUT_DIR" || echo "integrity: exit $?" >> "$QG/errors.txt"
}
# An enforced check without a result (decide's status failed) fails the run. Rejects alone do not.
qg_passed() { case "$QG_NOTE" in failed:*) return 1 ;; esac; return 0; }

run_transfer() {
  # --- 0. Inputs (before the downloads and the GPU setup) ---
  [ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] \
    || fail "disabling the Cosmos guardrails is not supported (OFFLOAD_GUARDRAIL=1 saves VRAM instead)"
  local v p ok n
  INPUT="${INPUT:-clips}" NCORE_CONTROL="${NCORE_CONTROL:-preset}" NCORE_SECONDS="${NCORE_SECONDS:-10}"
  NCORE_OUT="${NCORE_OUT:-0}"
  case "$INPUT" in clips|ncore) ;; *) fail "INPUT=$INPUT (clips or ncore)" ;; esac
  n=0; for v in "$CLIPS" "$CLIP_ID" "$NCORE_S3"; do [ -z "$v" ] || n=$((n + 1)); done
  [ "$n" = 1 ] || fail "set exactly one of CLIPS, CLIP_ID, NCORE_S3"
  if [ "$INPUT" = clips ]; then
    [ -n "$CLIPS" ] || fail "CLIP_ID / NCORE_S3 need INPUT=ncore"
  else
    [ -z "$CLIPS" ] || fail "INPUT=ncore reads CLIP_ID / NCORE_S3, not CLIPS"
  fi
  for v in $CLIPS; do
    ok=0; for p in $CLIP_PREFIXES; do [[ "$v" == "s3://$BUCKET/$p"* ]] && ok=1; done
    [ "$ok" = 1 ] && [[ "$v" != *..* ]] || fail "$v must be under s3://$BUCKET/clips/ or s3://$BUCKET/datasets/ (what Cosmos3InstanceRole reads)"
  done
  [ -z "$NCORE_S3" ] || { [[ "$NCORE_S3" == "s3://$BUCKET/datasets/"* || "$NCORE_S3" == "s3://$BUCKET/ncore/"* ]] && [[ "$NCORE_S3" != *..* ]]; } \
    || fail "NCORE_S3 must be under s3://$BUCKET/datasets/ or ncore/"
  [ -z "$CLIP_ID" ] || [[ "$CLIP_ID" =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]] \
    || fail "CLIP_ID must be a PhysicalAI-AV clip UUID"
  [[ "$HF_DATASET_REV" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
    || fail "HF_DATASET_REV='$HF_DATASET_REV' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"
  [[ "$NCORE_CAMERA" =~ ^[a-z][a-z0-9_]{1,63}$ ]] || fail "NCORE_CAMERA must be a camera ID of the NCore sequence ([a-z][a-z0-9_]{1,63})"
  # The window is 1-20 s, as for Cosmos (Transfer 2.5) (transfer_map.py MAX_SECONDS)
  [[ "$NCORE_SECONDS" =~ ^[1-9][0-9]?$ ]] && [ "$NCORE_SECONDS" -le 20 ] \
    || fail "NCORE_SECONDS must be 1-20 (Cosmos 3 generates windows of up to 20 s in the framework's own chunks)"
  [[ "$NCORE_START_S" =~ ^(0|[1-9][0-9]{0,4})$ ]] || fail "NCORE_START_S must be whole seconds 0-99999"
  [ -z "$CLIP_ID" ] || [ $((NCORE_START_S + NCORE_SECONDS)) -le 20 ] \
    || fail "NCORE_START_S + NCORE_SECONDS must stay inside the 20 s PhysicalAI-AV clip"
  case "$NCORE_CONTROL" in preset|lidar|both) ;; *) fail "NCORE_CONTROL=$NCORE_CONTROL (preset, lidar or both)" ;; esac
  [ "$NCORE_CONTROL" = preset ] || [ "$INPUT" = ncore ] || fail "NCORE_CONTROL=$NCORE_CONTROL needs INPUT=ncore"
  [ -z "${NCORE_LIDAR:-}" ] || [[ "$NCORE_LIDAR" =~ ^[a-z][a-z0-9_]{1,63}$ ]] \
    || fail "NCORE_LIDAR must be a LiDAR ID of the NCore sequence ([a-z][a-z0-9_]{1,63})"
  case "$NCORE_OUT" in 0|1) ;; *) fail "NCORE_OUT must be 0 or 1" ;; esac
  [ "$NCORE_OUT" = 0 ] || { [ "$INPUT" = ncore ] && [ -n "$NCORE_S3" ]; } \
    || fail "NCORE_OUT=1 needs INPUT=ncore NCORE_S3=… (an NCORE_S3 sequence of your own data; outputs derived from a PhysicalAI-AV CLIP_ID stay in runs/)"
  [ -z "${SEED:-}" ] || { [[ "$SEED" =~ ^[0-9]{1,10}$ ]] && [ "$SEED" -le 4294967295 ]; } \
    || fail "SEED must be an integer 0-4294967295"
  [ -z "${NUM_STEPS:-}" ] || { [[ "$NUM_STEPS" =~ ^[1-9][0-9]{0,2}$ ]] && [ "$NUM_STEPS" -le 200 ]; } \
    || fail "NUM_STEPS must be an integer 1-200"
  [ -z "${GUIDANCE:-}" ] || [[ "$GUIDANCE" =~ ^[0-7]$ ]] || fail "GUIDANCE must be an integer 0-7"
  case "$OFFLOAD_GUARDRAIL" in 0|1) ;; *) fail "OFFLOAD_GUARDRAIL must be 0 or 1" ;; esac
  case "$QUALITY_GATE" in 0|1) ;; *) fail "QUALITY_GATE must be 0 or 1" ;; esac
  for v in COSMOS_FRAMEWORK_REF QWEN3GUARD_REV WAN_VAE_REV; do
    [[ "${!v}" =~ ^[0-9a-f]{40}$ ]] || fail "$v='${!v}' must be a 40-hex commit"
  done
  fetch_tools cosmos3/ transfer_presets/ transfer_ncore/ transfer_spec.py quality_gate.py ncore_clip.sh ncore_write.py \
    fetch_verified.sh hf_token.sh cache.sh
  PLAN=("$TOOLS/cosmos3/plan.py") XMAP=("$TOOLS/cosmos3/transfer_map.py")
  IFACE="$TOOLS/cosmos3/framework-interface.json" PDIR="$TOOLS/transfer_presets"
  OFL=(); [ "$OFFLOAD_GUARDRAIL" = 1 ] && OFL=(--offload)
  python3 -I "${PLAN[@]}" interface --file "$IFACE" --ref "$COSMOS_FRAMEWORK_REF" ${OFL[@]+"${OFL[@]}"}
  case $? in
    0) ;;
    3) fail "s3://$BUCKET/code/scripts/cosmos3/framework-interface.json is missing: the framework's CLI flags come from the pin step (docs/design/cosmos3.md D10)" ;;
    *) fail "scripts/cosmos3/framework-interface.json (above)" ;;
  esac
  # PROMPT_TEXT replaces the prompt of all presets. It goes in a file, never in argv or a log.
  PTF=(); [ -z "${PROMPT_TEXT:-}" ] || { printf '%s\n' "$PROMPT_TEXT" > "$W/prompt.txt"; PTF=(--prompt-text-file "$W/prompt.txt"); }
  PRESETS=$(python3 -I "${XMAP[@]}" presets "${PRESET:-}") || fail "invalid PRESET (above; \`launch presets transfer\` lists them)"
  # Before the downloads, refuse a preset that cannot map to Cosmos 3 (depth or seg control videos, Transfer 2.5 keys)
  python3 -I "${XMAP[@]}" check --dir "$PDIR" --presets "$PRESETS" --input "$INPUT" --ncore-control "$NCORE_CONTROL" \
    ${PTF[@]+"${PTF[@]}"} ${SEED:+--seed "$SEED"} ${GUIDANCE:+--guidance "$GUIDANCE"} ${NUM_STEPS:+--num-steps "$NUM_STEPS"} \
    || fail "preset for Cosmos 3 (above; docs/design/cosmos3.md D4, the preset mapping)"
  if [ -n "$CLIPS" ]; then
    CLIP_TSV=$(printf '%s\n' "$CLIPS" | python3 -I "$TOOLS/transfer_spec.py" clip-ids) || fail "cannot parse CLIPS"
    NCLIP=$(grep -c . <<< "$CLIP_TSV")
    # The length is not known before the download: use the maximum
    WIN_CHUNKS=$(python3 -I "${XMAP[@]}" frames --seconds 20 --fps "$XFER_NCORE_FPS" | cut -d' ' -f2)
  else
    CID=$(python3 -I "$TOOLS/transfer_ncore/ncore_plan.py" clip-id --clip-id "$CLIP_ID" --ncore-s3 "$NCORE_S3" \
      --camera "$NCORE_CAMERA") || fail "clip id (above)"
    NCLIP=1
    WIN_CHUNKS=$(python3 -I "${XMAP[@]}" frames --seconds "$NCORE_SECONDS" --fps "$XFER_NCORE_FPS" | cut -d' ' -f2) || fail "window (above)"
  fi
  NSAMP=$(( NCLIP * $(tr ',' '\n' <<< "$PRESETS" | grep -c .) ))
  read -r GEN_MIN GUARD_MIN UPLOAD_MIN < <(python3 -I "${XMAP[@]}" budget --samples "$NSAMP" --chunks "$WIN_CHUNKS" \
    --ncore "$([ "$INPUT" = ncore ] && echo 1 || echo 0)" --ncore-out "$NCORE_OUT") \
    && [ -n "${UPLOAD_MIN:-}" ] || fail "$NCLIP clip(s) x presets $PRESETS: over the sample cap (above)"
  budget_guard
  sudo shutdown -h +"$GUARD_MIN" 2>/dev/null || true   # billing guard
  GUARD_END=$(( $(date +%s) + GUARD_MIN * 60 ))
  echo "presets=$PRESETS samples=$NSAMP input=$INPUT control=$NCORE_CONTROL ncore_out=$NCORE_OUT guard=+${GUARD_MIN}m"
  run_record param mode "$MODE"; run_record param transfer_model cosmos3; run_record param presets "$PRESETS"
  run_record param input "$INPUT"; run_record param offload_guardrail "$OFFLOAD_GUARDRAIL"
  run_record param quality_gate "$QUALITY_GATE"
  for v in GUIDANCE SEED NUM_STEPS PROMPT_TEXT; do [ -z "${!v:-}" ] || run_record param "${v,,}" "${!v}"; done
  # The upstream chunk values of transfer_map.py
  run_record param chunk_frames 121; run_record param conditional_frames 1; run_record param max_window_s 20

  # --- 1. The HF token and licence (stop before the downloads), and the shared cache (read-only) ---
  export HOME="${HOME:-/root}"
  . "$TOOLS/fetch_verified.sh" && install_uv || fail "uv install (scripts/fetch_verified.sh)"
  . "$TOOLS/hf_token.sh" && hf_token_export \
    && hf_token_check nvidia/Cosmos-Guardrail1 ${CLIP_ID:+nvidia/PhysicalAI-Autonomous-Vehicles-NCore} \
    || fail "Hugging Face token or licence (the hf lines above)"
  run_record hf_account "$HF_ACCOUNT"   # run.json: the HF account whose licence the download used (name only, no token)
  export PAI_CACHE_MODE=read-only
  . "$TOOLS/cache.sh"

  # --- 2. Downloads at the pinned revisions. The token ends here ---
  [ -n "$CLIPS" ] || { . "$TOOLS/ncore_clip.sh" || fail "cannot load scripts/ncore_clip.sh"; }
  [ -z "$CLIP_ID" ] || ncore_clip_hf "$CLIP_ID" "$HF_DATASET_REV" "$W/clip" || exit 1
  HUB="${HF_HUB_CACHE:-$W/hf/hub}"
  NANO_REV=$(pinned_rev nvidia/Cosmos3-Nano) && GUARDRAIL1_REV=$(pinned_rev nvidia/Cosmos-Guardrail1) \
    || fail "model revisions (scripts/cache_manifest.json, above)"
  phase "models: nvidia/Cosmos3-Nano@${NANO_REV:0:12}, nvidia/Cosmos-Guardrail1@${GUARDRAIL1_REV:0:12}, Qwen/Qwen3Guard-Gen-0.6B@${QWEN3GUARD_REV:0:12}, $WAN_VAE_FILE@${WAN_VAE_REV:0:12}"
  NANO_SNAP=$(hf_snapshot nvidia/Cosmos3-Nano "$NANO_REV") \
    && hf_snapshot nvidia/Cosmos-Guardrail1 "$GUARDRAIL1_REV" >/dev/null \
    && hf_snapshot Qwen/Qwen3Guard-Gen-0.6B "$QWEN3GUARD_REV" >/dev/null \
    && hf_snapshot "$WAN_VAE_REPO" "$WAN_VAE_REV" "$WAN_VAE_FILE" >/dev/null \
    || fail "model download at the pinned revisions (a 403 above = accept the model licence on huggingface.co)"
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  run_record model nvidia/Cosmos3-Nano "$NANO_REV" hf
  run_record model nvidia/Cosmos-Guardrail1 "$GUARDRAIL1_REV" hf
  run_record model Qwen/Qwen3Guard-Gen-0.6B "$QWEN3GUARD_REV" hf
  run_record model "$WAN_VAE_REPO" "$WAN_VAE_REV" hf

  # --- 3. The input videos on the instance at XFER_NCORE_FPS (the rate of the budget), the window and the manifest ---
  [ -x /usr/bin/ffprobe ] && [ -x /usr/bin/ffmpeg ] || apt_need ffmpeg
  MAN=$W/manifest.tsv IN=$W/out/inputs IDS=""
  : > "$MAN"; mkdir -p "$IN" "$W/src"
  if [ -n "$CLIPS" ]; then
    while IFS=$'\t' read -r C CID; do
      phase "input: $C -> $CID.mp4 @${XFER_NCORE_FPS} fps"
      aws s3 cp "$C" "$W/src/$CID.mp4" --quiet < /dev/null || fail "cannot read $C"
      python3 -I "${XMAP[@]}" resample --src "$W/src/$CID.mp4" --out "$IN/$CID.mp4" || fail "resample $C (above)"
      rm -f "$W/src/$CID.mp4"
      run_record input "$C" "clip:$CID"
      IDS="$IDS,$CID"
      for p in ${PRESETS//,/ }; do printf '%s\t%s\t%s\n' "$C" "$CID" "$p" >> "$MAN"; done
    done <<< "$CLIP_TSV"
    run_record param data_licence "source data licence of the input clips (PhysicalAI-AV-derived clips: NVIDIA AV dataset licence, derived outputs confidential, keep in the private bucket)"
  else
    if [ -n "$NCORE_S3" ]; then
      aws s3 sync "${NCORE_S3%/}/" "$W/clip/" --only-show-errors || fail "cannot download $NCORE_S3"
      SRC="${NCORE_S3%/}/"
      run_record input "$SRC" ncore
      run_record param data_licence "source data licence of $SRC (if it is a copy of PhysicalAI-AV: NVIDIA AV dataset licence, derived outputs confidential, keep in the private bucket)"
    else
      SRC="hf://datasets/$NCORE_HF_DATASET/clips/$CLIP_ID/"   # ncore_clip_hf records the input
      run_record param data_licence "NVIDIA AV dataset licence: derived outputs confidential, keep in the private bucket"
    fi
    ls "$W/clip"/*.zarr.itar >/dev/null 2>&1 || fail "no .zarr.itar in the NCore clip"
    ncore_venv "$W/ncore-venv" || exit 1
    phase "input: $NCORE_CAMERA ${NCORE_START_S}+${NCORE_SECONDS}s @${XFER_NCORE_FPS} fps -> $CID.mp4"
    "$NCORE_PY" -I "$TOOLS/transfer_ncore/ncore_to_mp4.py" --ncore-dir "$W/clip" --cameras "$NCORE_CAMERA" \
      --out-dir "$W/ncore" --timeline "$W/ncore/timeline.json" --fps "$XFER_NCORE_FPS" --start "$NCORE_START_S" \
      --seconds "$NCORE_SECONDS" --min-frames "$XFER_NCORE_FPS" || fail "NCore -> mp4 (above)"
    cp "$W/ncore/$NCORE_CAMERA.mp4" "$IN/$CID.mp4"
    if [ "$NCORE_CONTROL" != preset ]; then
      # NCORE_LIDAR, else the sequence's only LiDAR (ncore_plan.py pick_lidar)
      ctl_lidar=$("$NCORE_PY" -I "$TOOLS/transfer_ncore/ncore_lidar_render.py" --ncore-dir "$W/clip" --pick-lidar \
        ${NCORE_LIDAR:+--lidar "$NCORE_LIDAR"}) \
        || fail "no LiDAR to render in the NCore sequence (above)"
      run_record param ncore_lidar "$ctl_lidar"
      phase "input: lidar depth control ($NCORE_CONTROL, $ctl_lidar)"
      "$NCORE_PY" -I "$TOOLS/transfer_ncore/ncore_lidar_render.py" --ncore-dir "$W/clip" --timeline "$W/ncore/timeline.json" \
        --camera "$NCORE_CAMERA" --lidar "$ctl_lidar" --out "$IN/$CID.lidar.mp4" || fail "lidar render (above)"
    fi
    run_record param ncore_camera "$NCORE_CAMERA"; run_record param ncore_seconds "$NCORE_SECONDS"
    run_record param ncore_start_s "$NCORE_START_S"; run_record param ncore_control "$NCORE_CONTROL"
    run_record param ncore_out "$NCORE_OUT"
    IDS=",$CID"
    for p in ${PRESETS//,/ }; do printf '%s\t%s\t%s\n' "$SRC" "$CID" "$p" >> "$MAN"; done
  fi
  python3 -I "${XMAP[@]}" window --inputs "$IN" --clip-ids "${IDS#,}" --out "$W/shapes.json" >/dev/null \
    || fail "input video (above)"

  # --- 4. The HF overlay, as for predict ---
  python3 -I "${PLAN[@]}" hf-overlay --hub "$HUB" --out "$W/hf-overlay/hub" \
    --copy "Qwen/Qwen3Guard-Gen-0.6B=$QWEN3GUARD_REV" --link "nvidia/Cosmos-Guardrail1=$GUARDRAIL1_REV" \
    --link-dir "nvidia/Cosmos3-Nano=$NANO_REV:sound_tokenizer" --link "$WAN_VAE_REPO=$WAN_VAE_REV" \
    || fail "HF overlay (above)"
  hf_cache_env "$W/hf-overlay"
  export HF_HUB_OFFLINE=1

  # --- 5. The framework env, as for predict ---
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  [[ "${DRIVER%%.*}" =~ ^[0-9]+$ ]] && [ "${DRIVER%%.*}" -ge 580 ] \
    || fail "NVIDIA driver '${DRIVER:-none}' is below 580 (CUDA 13, uv group cu130-train): use a DLAMI with a newer driver"
  run_record param driver "$DRIVER"
  phase "framework: cosmos-framework@${COSMOS_FRAMEWORK_REF:0:12} (uv sync --locked, cu130-train, guardrail extra)"
  framework_checkout
  ( cd "$FW" && COSMOS_TRAINING=0 COSMOS_INTERNAL=0 UV_CACHE_DIR="$W/uv-cache" timeout 40m \
      uv sync --locked --python 3.13 --group cu130-train --extra train --extra guardrail ) \
    || fail "uv sync --locked of cosmos-framework (above)"
  run_record param uv_group cu130-train
  hf_cli_env "$W/uv-cache-fw"
  cp -a "$W/hf-cli-env" "$W/hf-cli-env.root" && cp -a "$W/uv-cache-fw" "$W/uv-cache-fw.root" \
    || fail "cannot keep root's copy of the framework's hf CLI environment"
  FWPY="$FW/.venv/bin/python"
  FWENV=(env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE=1 HF_TOKEN_PATH="$FWHOME/no-hf-token" HF_MODULES_CACHE="$FWHOME/.cache/hf-modules" COSMOS_TRAINING=0 COSMOS_INTERNAL=0
         IMAGINAIRE_HF_CLI_ENVIRONMENT="$W/hf-cli-env" UV_OFFLINE=1 UV_CACHE_DIR="$W/uv-cache-fw"
         HOME="$FWHOME" XDG_CACHE_HOME="$FWHOME/.cache" TRITON_CACHE_DIR="$FWHOME/.triton"
         TORCHINDUCTOR_CACHE_DIR="$FWHOME/.inductor" PATH="$(fw_path)")
  fw_user
  # --- 6. The runner's text pre-check of the prompts (also PROMPT_TEXT) and the negative prompts, with
  #     raise_on_error=True (design D4). A preset that does not pass is not generated ---
  python3 -I "${XMAP[@]}" texts --dir "$PDIR" --presets "$PRESETS" --out "$W/texts.json" ${PTF[@]+"${PTF[@]}"} \
    || fail "preset prompts (above)"
  phase "text pre-check: $PRESETS, prompts and negative prompts (raise_on_error=True)"
  fw_fresh; fw_writes "$W/out/text-pass.json"
  fw_step 30 "$W/text-pass.log" "${FWENV[@]}" "$FWPY" -I "$TOOLS/cosmos3/guardrail_pass.py" --interface "$IFACE" \
    --texts "$W/texts.json" --offload "$OFFLOAD_GUARDRAIL" --out "$W/out/text-pass.json"
  ok=$?
  fw_takeback "$W/out/text-pass.json"
  cat "$W/text-pass.log"
  [ "$ok" = 0 ] || fail "text pre-check (exit $ok, above): the guardrail text runner did not run, nothing is generated"

  # --- 7. Generation (the Nano transfer). Only transfer_map.py makes the requests, with no guardrail key or flag ---
  NREQ=$(python3 -I "${XMAP[@]}" requests --manifest "$MAN" --dir "$PDIR" --inputs "$IN" --shapes "$W/shapes.json" \
    --text-pass "$W/out/text-pass.json" --ncore-control "$NCORE_CONTROL" --out "$W/requests.jsonl" ${PTF[@]+"${PTF[@]}"} \
    ${SEED:+--seed "$SEED"} ${GUIDANCE:+--guidance "$GUIDANCE"} ${NUM_STEPS:+--num-steps "$NUM_STEPS"}) || fail "requests (above)"
  RC=0 COVERAGE=none
  mkdir -p "$W/out/meta" "$W/gen" "$W/blurred"
  cp "$W/requests.jsonl" "$W/out/meta/requests.jsonl"; cp "$W/shapes.json" "$W/out/meta/window.json"
  echo '{}' > "$W/out/meta/blur-pass.json"
  if [ "$NREQ" -gt 0 ]; then
    GEN_ARGS=$(python3 -I "${PLAN[@]}" argv --interface "$IFACE" --requests "$W/requests.jsonl" --out-dir "$W/gen" \
      --checkpoint "$NANO_SNAP" ${OFL[@]+"${OFL[@]}"}) || fail "framework arguments (above)"
    readarray -t GEN_ARGV <<< "$GEN_ARGS"
    LEFT=$(( (GUARD_END - UPLOAD_MIN * 60 - $(date +%s)) / 60 )); [ "$LEFT" -le "$GEN_MIN" ] || LEFT=$GEN_MIN
    [ "$LEFT" -ge 5 ] || fail "no time left for the generation before the billing guard (${LEFT}m)"
    phase "generate: $NREQ sample(s), Cosmos 3 (Nano) transfer (budget ${LEFT}m)"
    fw_fresh; fw_writes "$W/gen/"; fw_nano_tokenizer hand
    fw_step "$LEFT" "$W/out/infer.log" "${FWENV[@]}" "$FWPY" "${GEN_ARGV[@]}"
    RC=$?
    fw_nano_tokenizer back
    tail -60 "$W/out/infer.log"
    phase "generate done rc=$RC"
    [ -L "$W/gen/setup_args.json" ] || [ ! -f "$W/gen/setup_args.json" ] \
      || cp -P "$W/gen/setup_args.json" "$W/out/meta/setup_args-generate.json"

    # --- 8. The runner's face blur of all videos. A sample that could not be blurred is not uploaded ---
    python3 -I "${XMAP[@]}" videos --interface "$IFACE" --gen "$W/gen" --manifest "$MAN" --blurred "$W/blurred" \
      --out "$W/videos.tsv" >/dev/null || fail "face-blur list (above)"
    : > "$W/out/meta/blur-pass.log"
    if [ -s "$W/videos.tsv" ]; then
      LEFT=$(( (GUARD_END - UPLOAD_MIN * 60 - $(date +%s)) / 60 ))
      [ "$LEFT" -ge 5 ] || fail "no time left for the runner's face blur before the billing guard (${LEFT}m)"
      phase "face blur: every generated video (the runner's pass)"
      fw_fresh; fw_writes "$W/blurred/" "$W/out/meta/blur-pass.json"
      fw_step "$LEFT" "$W/out/meta/blur-pass.log" "${FWENV[@]}" "$FWPY" -I "$TOOLS/cosmos3/guardrail_pass.py" \
        --interface "$IFACE" --videos "$W/videos.tsv" --offload "$OFFLOAD_GUARDRAIL" --out "$W/out/meta/blur-pass.json"
      ok=$?
      fw_takeback "$W/out/meta/blur-pass.json" "$W/blurred"
      tail -20 "$W/out/meta/blur-pass.log"
      [ "$ok" = 0 ] || { RC=1; echo '{}' > "$W/out/meta/blur-pass.json"; phase "WARN: the runner's face blur did not run (exit $ok): no video is uploaded"; }
    fi

    # --- 9. Guardrail evidence, as for predict, in the generation and blur logs ---
    COVERAGE=$(python3 -I "${PLAN[@]}" evidence --setup-args "$W/out/meta/setup_args-generate.json" \
        --log "$W/out/infer.log" --log "$W/out/meta/blur-pass.log" --ref "$COSMOS_FRAMEWORK_REF") || {
      run_record param guardrails not_verified
      retry3 aws s3 sync "$W/out/meta/" "$S3/meta/" --only-show-errors --no-follow-symlinks
      retry3 aws s3 cp "$W/out/infer.log" "$S3/infer.log" --quiet --no-follow-symlinks
      fail "no evidence that the Cosmos guardrails ran (above): only meta/ and infer.log are uploaded"; }
    run_record param guardrails true
    [ "$COVERAGE" = text+face_blur ] \
      || phase "WARNING: guardrail coverage $COVERAGE: the coverage line of the pinned framework is not in the log (docs/design/cosmos3.md D2, check 3)"
  fi
  run_record param guardrail_coverage "$COVERAGE"
  run_record param text_guardrail_by runner; run_record param video_guardrail_by runner

  # --- 10. Move only the blurred videos to outputs/<preset>/<clip_id>_<preset>.mp4 ---
  OUT_DIR=$W/out/outputs
  python3 -I "${XMAP[@]}" collect --manifest "$MAN" --blurred "$W/blurred" --blur-pass "$W/out/meta/blur-pass.json" \
    --outputs "$OUT_DIR" --out "$W/collect.json" || fail "collect the outputs (above)"

  # --- 11. Quality gate: view_integrity only. The Transfer checks need the Git LFS files of Cosmos Evaluator, which
  #     this runner does not fetch (design D4a, D10) ---
  QG=$W/gate; mkdir -p "$QG"
  if [ "$QUALITY_GATE" = 0 ]; then
    qg_status off QUALITY_GATE=0
  else
    qg_integrity cosmos3-transfer
    QG_NOTE=$(python3 -I "$TOOLS/quality_gate.py" decide --stage cosmos3-transfer --gate "$QG" --manifest "$MAN" \
      --outputs "$OUT_DIR") || qg_status failed "decide failed"
  fi
  phase "quality gate: $QG_NOTE"
  while IFS= read -r QL; do
    readarray -td $'\t' QR < <(printf '%s' "$QL"); run_record "${QR[@]}"
  done < <(python3 -I "$TOOLS/quality_gate.py" records --gate "$QG" --s3 "$S3")

  # --- 12. Upload (confidential: to <run>/ only, without the CLIPS inputs that S3 has) and summary.json ---
  UP_OK=1
  [ "$INPUT" = ncore ] || rm -rf "$IN"
  for v in outputs inputs meta; do
    [ ! -d "$W/out/$v" ] || retry3 aws s3 sync "$W/out/$v/" "$S3/$v/" --only-show-errors --no-follow-symlinks \
      || { UP_OK=0; phase "WARN: $v/ upload failed"; }
  done
  for v in rejected scores; do
    [ ! -d "$QG/$v" ] || retry3 aws s3 sync "$QG/$v/" "$S3/$v/" --only-show-errors --no-follow-symlinks \
      || { UP_OK=0; phase "WARN: $v/ upload failed"; }
  done
  for v in infer.log text-pass.json; do
    [ ! -f "$W/out/$v" ] || retry3 aws s3 cp "$W/out/$v" "$S3/$v" --quiet --no-follow-symlinks \
      || { UP_OK=0; phase "WARN: $v upload failed"; }
  done
  read -r OK TOTAL < <(python3 -I "${XMAP[@]}" summary --run-id "$RUN_ID" --s3 "$S3" --manifest "$MAN" --outputs "$OUT_DIR" \
    --collect "$W/collect.json" --text-pass "$W/out/text-pass.json" --blur-pass "$W/out/meta/blur-pass.json" \
    --shapes "$W/shapes.json" --gate "$QG" --coverage "$COVERAGE" --upload-ok "$UP_OK" --out "$W/out/summary.json")
  retry3 aws s3 cp "$W/out/summary.json" "$S3/summary.json" --quiet || { UP_OK=0; phase "WARN: summary upload failed"; }
  run_record output "$S3/outputs/" outputs; run_record output "$S3/summary.json" summary
  [ "$INPUT" = clips ] || run_record output "$S3/inputs/" inputs
  # The same frame count and fps as the input window? The condition of the NCORE_OUT=1 write back.
  run_record param frames_aligned "$(python3 -I -c 'import json, sys
s = [x for x in json.load(open(sys.argv[1]))["samples"] if "aligned" in x]
print("true" if s and all(x["aligned"] is True for x in s) else "false")' "$W/out/summary.json")"

  # --- 13. NCORE_OUT=1: outputs -> NCore (V4) sequences (ncore_from_mp4.py). An output without the frame count of
  #     timeline.json is refused. data sync-ncore transfer/<RUN_ID> also copies from runs/cosmos3/ ---
  NO_OK=1
  if [ "$NCORE_OUT" = 1 ]; then
    run_record output "$S3/ncore/" ncore
    NOD=$W/ncore-out
    for p in ${PRESETS//,/ }; do
      STEM="${CID}_${p}"; D="$NOD/$p/$STEM"; NOLOG="$NOD/$p/$STEM.log"
      mkdir -p "$NOD/$p"
      LEFT=$(( GUARD_END - UPLOAD_MIN * 60 - $(date +%s) ))
      if [ "$LEFT" -le 60 ]; then
        mkdir -p "$D"; python3 -I "$TOOLS/transfer_ncore/ncore_from_mp4.py" fail --checks "$D/checks.json" --reason no_time_left
        v=1
      else
        phase "ncore out: $p/$STEM (budget ${LEFT}s)"
        timeout "${LEFT}s" "$NCORE_PY" "$TOOLS/transfer_ncore/ncore_from_mp4.py" convert --ncore-dir "$W/clip" \
          --timeline "$W/ncore/timeline.json" --camera "$NCORE_CAMERA" --mp4 "$OUT_DIR/$p/$STEM.mp4" \
          --summary "$W/out/summary.json" --preset "$p" --stem "$STEM" --transfer-run "$RUN_ID" --ncore-s3 "$NCORE_S3" \
          --out-dir "$D" > "$NOLOG" 2>&1
        v=$?
        [ -f "$D/checks.json" ] || python3 -I "$TOOLS/transfer_ncore/ncore_from_mp4.py" fail --checks "$D/checks.json" --reason "exit_$v"
      fi
      if [ "$v" -eq 0 ] && ! retry3 aws s3 sync "$D/" "$S3/ncore/$p/$STEM/" --quiet --exclude checks.json; then
        python3 -I "$TOOLS/transfer_ncore/ncore_from_mp4.py" fail --checks "$D/checks.json" --reason upload; v=1
      fi
      retry3 aws s3 cp "$D/checks.json" "$S3/ncore/$p/$STEM/checks.json" --quiet || v=1
      [ ! -f "$NOLOG" ] || aws s3 cp "$NOLOG" "$S3/ncore/$p/$STEM.log" --quiet || true
      [ "$v" -eq 0 ] || NO_OK=0
      phase "ncore out: $p/$STEM $([ "$v" -eq 0 ] && echo PASS || echo FAIL) ($(tail -n 1 "$NOLOG" 2>/dev/null))"
      # State the forced frame rate: the frames written and dropped against the camera's rate (checks.json)
      FR=$(python3 -I "$TOOLS/transfer_ncore/ncore_from_mp4.py" frame-rate --checks "$D/checks.json")
      [ -z "$FR" ] || { phase "ncore out: $STEM $FR"; run_record param "ncore_out_frame_rate_$p" "$(python3 -I "$TOOLS/transfer_ncore/ncore_from_mp4.py" frame-rate --checks "$D/checks.json" --short)"; }
    done
  fi
  if [ "$NO_OK" = 1 ] && qg_passed && [ "$RC" = 0 ] && [ "$UP_OK" = 1 ] && [ "${TOTAL:-0}" -gt 0 ] && [ "${OK:-0}" = "${TOTAL:-0}" ]; then
    phase "SUCCESS: $OK/$TOTAL transfer video(s) in $S3/outputs/ (guardrail coverage $COVERAGE by the runner); quality gate $QG_NOTE"
  else
    [ "$NO_OK" = 1 ] || phase "FAIL: NCORE_OUT=1: a sequence did not pass (ncore/<preset>/<stem>/checks.json)"
    qg_passed || phase "FAIL: the quality gate could not run an enforced check (quality gate $QG_NOTE)"
    # The last FAIL: is the run's cause (run_manifest.py). A failed generation or face blur comes last: without a
    # video, the NCore write back fails too.
    [ "$RC" = 0 ] || phase "FAIL: the generation or the face blur failed (rc=$RC, videos ${OK:-0}/${TOTAL:-0}): see infer.log and meta/blur-pass.log"
    phase "INCOMPLETE: rc=$RC videos=${OK:-0}/${TOTAL:-0} upload_ok=$UP_OK (summary.json, text-pass.json, infer.log, meta/); quality gate $QG_NOTE"
    exit 1
  fi
}

case "$MODE" in
  predict|wsm|auto) "run_$MODE" ;;
  caption) run_caption ;;
  transfer) run_transfer ;;
  *) fail "MODE=$MODE (predict: cosmos3, wsm: cosmos3-wsm, auto: cosmos3-auto, caption: cosmos3-caption, transfer: cosmos3-transfer)" ;;
esac

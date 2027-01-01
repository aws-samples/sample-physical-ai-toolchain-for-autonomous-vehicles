#!/bin/bash
# =============================================================================
# run_nurec_render.sh: renders a NuRec scene with the cameras of a target rig and refines it with NVIDIA Harmonizer
# (launch nurec-render)
#
# Without RIG_JSON, it renders the scene's own rig (NuRec's skills/nurec/references/carline-adaptation.md,
# local-render.md).
# The Harmonizer runs unmodified in the NGC PyTorch image with --network none. The Cosmos video guardrail (content
#   safety and face blur) checks every harmonized frame, fail closed (scripts/nurec_render/harmonize.py). If the
#   Harmonizer cannot run with the guardrail, the runner keeps only the renders and writes the reason to run.json.
# Renders of a scene made from PhysicalAI-AV are confidential: they must not leave the artifacts bucket and the desktop.
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
SECRET_ARN="${SECRET_ARN:?NGC API key secret (PhysicalAiAutoBase NgcApiKey), for the NGC PyTorch of the Harmonizer}"
NUREC_RUN="${NUREC_RUN:-}" SCENE_USDZ="${SCENE_USDZ:-}" RIG_JSON="${RIG_JSON:-}"
HARMONIZE="${HARMONIZE:-temporal}"
RUN_ID="${RUN_ID:-}"
# PAI_SCRATCH: the NVMe instance store (stacks/sfn_runner/instance_store.sh), else /opt
W="${PAI_SCRATCH:-/opt}/nurec-render"
OUT=$W/out TOOLS=$W/tools
mkdir -p "$W" "$OUT" "$TOOLS"
LOG=$W/nurec-render.log
exec > >(tee -a "$LOG") 2>&1
# The billing guard ([stages.nurec-render] guard_min of pai.toml) is an estimate: check it against run.json's timings.
[[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch nurec-render)"; sudo shutdown -h +2; exit 1; }
sudo shutdown -h +"$UD_GUARD_MIN" 2>/dev/null || true
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch nurec-render)"; sudo shutdown -h +2; exit 1; }
# The run's folder, the only one its role writes (scripts/run_paths.sh)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts nurec-render "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/ scene=${NUREC_RUN:+nurec:$NUREC_RUN}${SCENE_USDZ} rig=${RIG_JSON:-scene} harmonize=$HARMONIZE"
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" "$TOOLS/run_manifest.sh" --quiet 2>/dev/null && . "$TOOLS/run_manifest.sh" \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
run_manifest_begin nurec-render "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
run_record param harmonize "$HARMONIZE"; run_record param rig "${RIG_JSON:-scene}"
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/nurec-render.log" --quiet || true; }
fail() { phase "FAIL: $*"; exit 1; }
( while sleep 60; do aws s3 cp "$LOG" "$S3/nurec-render.log" --quiet; done ) &
LOOP_PID=$!
trap 'RC_EXIT=$?; kill $LOOP_PID 2>/dev/null; phase "EXIT trap: syncing logs"; run_manifest_finish "$RC_EXIT"; sudo shutdown -h +2' EXIT
# The pins, generated from pins/ (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || fail "no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)"
rm -f "$PINS_ENV"
HARMONIZER_IMAGE="$PIN_HARMONIZER_IMAGE" HARMONIZER_REF="$PIN_HARMONIZER_REF"
HARMONIZER_REPO=nvidia/Harmonizer HARMONIZER_HF_REV="$PIN_HARMONIZER_HF_REV"
HARMONIZER_FILE=diffusion_harmonizer.pkl HARMONIZER_SHA256="$PIN_HARMONIZER_SHA256"
COSMOS_T2I_REPO=nvidia/Cosmos-Predict2-0.6B-Text2Image COSMOS_T2I_REV="$PIN_COSMOS_T2I_REV"
GUARDRAIL1_REPO=nvidia/Cosmos-Guardrail1 GUARDRAIL1_REV="$PIN_GUARDRAIL1_REV"
HF_HUB_PIP="huggingface_hub[hf_xet]==$PIN_HF_HUB_VERSION"
# After the trap, so that an exit on a bad value still shuts down. The rules of stacks/sfn_runner/stages.py.
case "$HARMONIZE" in temporal|nontemporal|0) ;; *) fail "HARMONIZE must be temporal, nontemporal or 0" ;; esac
[ -n "$NUREC_RUN" ] && [ -n "$SCENE_USDZ" ] && fail "set only one of NUREC_RUN, SCENE_USDZ"
[ -n "$NUREC_RUN$SCENE_USDZ" ] || fail "NUREC_RUN=<nurec run ID> or SCENE_USDZ=s3://$BUCKET/runs/….usdz is required"
[ -z "$NUREC_RUN" ] || [[ "$NUREC_RUN" =~ ^[A-Za-z0-9._-]{1,128}$ ]] || fail "NUREC_RUN must be a run ID"
[ -z "$SCENE_USDZ" ] || { [[ "$SCENE_USDZ" == "s3://$BUCKET/runs/"*.usdz ]] && [[ "$SCENE_USDZ" != *..* ]]; } \
  || fail "SCENE_USDZ must be a .usdz under s3://$BUCKET/runs/"
[ -z "$RIG_JSON" ] || { [[ "$RIG_JSON" =~ ^s3://$BUCKET/datasets/[A-Za-z0-9._/-]+\.json$ ]] && [[ "$RIG_JSON" != *..* ]]; } \
  || fail "RIG_JSON must be a .json under s3://$BUCKET/datasets/"
export HOME="${HOME:-/root}"

# --- 1. Scene and rig ------------------------------------------------------------------------------------------
for f in render_tools.py fetch_models.py harmonize.py harmonizer-requirements.txt harmonizer-build-requirements.txt; do
  aws s3 cp "s3://$BUCKET/code/scripts/nurec_render/$f" "$TOOLS/$f" --quiet || fail "scripts/nurec_render/$f not found (pai infra deploy PhysicalAiAutoBase)"
done
RT=(python3 -I "$TOOLS/render_tools.py")
if [ -n "$NUREC_RUN" ]; then
  NR_DIR=$(pai_find_run artifacts nurec "$NUREC_RUN" "$BUCKET") \
    || fail "NUREC_RUN=$NUREC_RUN: no folder of that nurec run in s3://$BUCKET/"
  # awk reads the whole listing: an exit at the first match closes the pipe, and aws prints "[Errno 32] Broken pipe"
  K=$(aws s3 ls "s3://$BUCKET/${NR_DIR}output/" --recursive \
    | awk '!k && /(artifacts|usd-out)\/last\.usdz$/ {k = $4} END {if (k) print k}')
  [ -n "$K" ] || fail "no artifacts/ or usd-out/last.usdz under s3://$BUCKET/${NR_DIR}output/"
  SCENE_USDZ="s3://$BUCKET/$K"
  run_record parent nurec "$NUREC_RUN" "s3://$BUCKET/$NR_DIR"
fi
phase "scene: $SCENE_USDZ"
mkdir -p "$W/scene" "$W/rig" "$W/render" "$OUT/scene"
aws s3 cp "$SCENE_USDZ" "$W/scene/scene.usdz" --only-show-errors || fail "cannot download $SCENE_USDZ"
run_record input "$SCENE_USDZ" scene
"${RT[@]}" scene "$W/scene/scene.usdz" "$OUT/scene" || fail "the scene is not a NuRec USDZ (above)"
if [ -n "$RIG_JSON" ]; then
  aws s3 cp "$RIG_JSON" "$W/rig/rig.json" --only-show-errors || fail "cannot download $RIG_JSON"
  run_record input "$RIG_JSON" rig
  RIG_CAMS=$("${RT[@]}" rig "$W/rig/rig.json") || fail "RIG_JSON is not a rig export-custom-rig-trajectory reads (above)"
  cp "$W/rig/rig.json" "$OUT/scene/rig.json"
  phase "rig: $(set -- $RIG_CAMS; echo $#) camera(s) from $RIG_JSON: $(echo $RIG_CAMS)"
fi

# --- 2. NuRec render -------------------------------------------------------------------------------------------
# Built by `pai cache fill --fill nurec` (scripts/nurec_images.sh)
aws s3 cp "s3://$BUCKET/code/scripts/nurec_images.sh" "$TOOLS/nurec_images.sh" --quiet && . "$TOOLS/nurec_images.sh" \
  || fail "no code/scripts/nurec_images.sh (pai infra deploy PhysicalAiAutoBase)"
phase "pull the NuRec run image (private ECR)"
nurec_images_pull run || fail "$NUREC_IMAGES_ERR"
run_record image "$NUREC_RUN_IMAGE"
# docker login keeps the NGC key in /root/.docker/config.json: log out after the one NGC pull (the Harmonizer).
ngc_logout() { sudo docker logout nvcr.io >/dev/null 2>&1 || true; }
NRE=(sudo docker run --rm --gpus all --shm-size=16g -v "$W/scene":/workdir/scene:ro -v "$W/rig":/workdir/rig:ro
  -v "$W/render":/workdir/render "$NUREC_RUN_IMAGE")
# The arguments differ between versions (the public docs show the latest): check --help first.
"${NRE[@]}" render --help > "$OUT/render-help.txt" 2>&1 || fail "the NuRec run image has no render command (render-help.txt)"
has() { grep -q -- "$1" "$2"; }
for flag in --artifact-path --output-dir; do has "$flag" "$OUT/render-help.txt" || fail "NuRec render has no $flag (render-help.txt)"; done
ARGS=(render --artifact-path /workdir/scene/scene.usdz --output-dir /workdir/render/out)
has --image-format "$OUT/render-help.txt" && ARGS+=(--image-format png)
has --image-scale "$OUT/render-help.txt" && ARGS+=(--image-scale 1.0)   # the native resolution of each camera
if [ -n "$RIG_JSON" ]; then
  "${NRE[@]}" export-custom-rig-trajectory --help > "$OUT/export-custom-rig-trajectory-help.txt" 2>&1 \
    || fail "NuRec ${PIN_NUREC_SRC_REF:0:12} has no export-custom-rig-trajectory: render the scene's own rig (no RIG_JSON)"
  for flag in --artifact-path --rig-json --output; do
    has "$flag" "$OUT/export-custom-rig-trajectory-help.txt" || fail "export-custom-rig-trajectory has no $flag"
  done
  has --custom-rig-trajectory "$OUT/render-help.txt" || fail "NuRec render has no --custom-rig-trajectory"
  phase "export-custom-rig-trajectory (the target rig's trajectory on this scene)"
  "${NRE[@]}" export-custom-rig-trajectory --artifact-path /workdir/scene/scene.usdz --rig-json /workdir/rig/rig.json \
    --output /workdir/render/custom_rig_trajectories.json > "$W/export.log" 2>&1 \
    || { tail -20 "$W/export.log"; fail "export-custom-rig-trajectory (export.log)"; }
  # The container can write $W/render: through a link, a root cp would send a host file to S3.
  [ ! -L "$W/render/custom_rig_trajectories.json" ] \
    || fail "export-custom-rig-trajectory wrote custom_rig_trajectories.json as a symbolic link (not copied)"
  python3 -I -m json.tool "$W/render/custom_rig_trajectories.json" >/dev/null \
    || { tail -20 "$W/export.log"; fail "export-custom-rig-trajectory (export.log)"; }
  sudo cp -P "$W/render/custom_rig_trajectories.json" "$OUT/scene/"
  ARGS+=(--custom-rig-trajectory /workdir/render/custom_rig_trajectories.json --no-replicate-training-views)
else
  has --replicate-training-views "$OUT/render-help.txt" && ARGS+=(--replicate-training-views)   # copy the training ISP
fi
phase "render ($([ -n "$RIG_JSON" ] && echo the target rig || echo the scene rig)): ${ARGS[*]:1}"
"${NRE[@]}" "${ARGS[@]}" > "$W/render.log" 2>&1; RC=$?
cp "$W/render.log" "$OUT/render.log"
[ "$RC" = 0 ] || { tail -20 "$W/render.log"; fail "NuRec render rc=$RC (render.log)"; }
sudo chown -R "$(id -u):$(id -g)" "$W/render"
CAMS_JSON=$("${RT[@]}" collect "$W/render/out" "$OUT/raw" "$OUT/timestamps.json") || fail "no rendered frames (above)"
# NuRec's metrics.yaml: not if it is a link (collect refuses a link at out/ itself)
if [ -L "$W/render/out/metrics.yaml" ]; then
  phase "WARNING: NuRec's metrics.yaml is a symbolic link (not copied)"
elif [ -f "$W/render/out/metrics.yaml" ]; then
  cp -P "$W/render/out/metrics.yaml" "$OUT/render-metrics.yaml"
fi
CAMS=$(python3 -I -c 'import json, sys; print(" ".join(sorted(json.loads(sys.argv[1])["cameras"])))' "$CAMS_JSON")
phase "rendered: $CAMS_JSON"
phase "upload: the raw frames"
aws s3 sync "$OUT/" "$S3/" --only-show-errors --no-follow-symlinks || fail "upload of the raw frames"

# --- 3. Harmonizer (HARMONIZE=temporal | nontemporal) ---------------------------------------------------------------
HZ_STATE=off HZ_REASON=""
hz_skip() { HZ_STATE=skipped HZ_REASON="$1"; phase "WARNING: harmonizer skipped, the raw renders are kept: $1"; }
harmonize() {
  local hz=$W/hz models=$W/hz/checkpoints pkl=$W/hz/weights rc
  mkdir -p "$hz" "$models" "$pkl" "$hz/work"
  aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" "$TOOLS/hf_token.sh" --quiet && . "$TOOLS/hf_token.sh" && hf_token_export \
    && hf_token_check "$COSMOS_T2I_REPO" "$GUARDRAIL1_REPO" \
    || { hz_skip "no Hugging Face token, or a licence of $COSMOS_T2I_REPO or $GUARDRAIL1_REPO not accepted (the hf lines above)"; return; }
  run_record hf_account "$HF_ACCOUNT"
  aws s3 cp "s3://$BUCKET/code/scripts/cache.sh" /opt/cache.sh --quiet && source /opt/cache.sh
  aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" "$TOOLS/fetch_verified.sh" --quiet && . "$TOOLS/fetch_verified.sh" && install_uv \
    || { hz_skip "uv install (scripts/fetch_verified.sh)"; return; }
  phase "harmonizer: code NVIDIA/harmonizer@${HARMONIZER_REF:0:7}, weights $HARMONIZER_REPO@${HARMONIZER_HF_REV:0:7}"
  { [ -d "$hz/src/.git" ] || git clone -q https://github.com/NVIDIA/harmonizer.git "$hz/src"; } \
    && git -C "$hz/src" checkout -q "$HARMONIZER_REF" || { hz_skip "git checkout NVIDIA/harmonizer@$HARMONIZER_REF"; return; }
  mkdir -p "$hz/src/src/checkpoints"   # the mount point inside the read-only mount
  run_record code harmonizer https://github.com/NVIDIA/harmonizer "$HARMONIZER_REF"
  # Checked against the Hub's record of the pinned version, and the .pkl against its pinned sha256
  fetch() { timeout 40m uvx --with "$HF_HUB_PIP" python -I "$TOOLS/fetch_models.py" "$@"; }
  fetch --repo "$HARMONIZER_REPO" --revision "$HARMONIZER_HF_REV" --dest "$pkl" --include "$HARMONIZER_FILE" \
    --pin "$HARMONIZER_FILE=$HARMONIZER_SHA256" && fetch --repo "$COSMOS_T2I_REPO" --revision "$COSMOS_T2I_REV" \
    --dest "$models/$COSMOS_T2I_REPO" --include model.pt --include tokenizer/tokenizer.pth \
    && fetch --repo "$GUARDRAIL1_REPO" --revision "$GUARDRAIL1_REV" --dest "$models/$GUARDRAIL1_REPO" \
      --include 'video_content_safety_filter/*' --include 'face_blur_filter/*' \
    || { hz_skip "the pinned weights could not be fetched and checked (the lines above)"; return; }
  run_record model "$HARMONIZER_REPO" "$HARMONIZER_HF_REV" hf; run_record model "$COSMOS_T2I_REPO" "$COSMOS_T2I_REV" hf
  run_record model "$GUARDRAIL1_REPO" "$GUARDRAIL1_REV" hf
  run_record attribution "Built on NVIDIA Cosmos"
  # The install container runs sdist setup.py files: its network cannot reach IMDS (the instance role's credentials),
  # and it can write only build/ and site/ (the weights and upstream's code are not mounted).
  phase "harmonizer: pull ${HARMONIZER_IMAGE%%@*} by digest (unmodified, never pushed) and install the pinned packages"
  # The key goes only to docker login, on stdin. No container gets it (docker copies an -e value into Config.Env).
  local ngc
  ngc=$(aws secretsmanager get-secret-value --secret-id "$SECRET_ARN" --query SecretString --output text) \
    && printf '%s' "$ngc" | sudo docker login nvcr.io -u '$oauthtoken' --password-stdin >/dev/null; rc=$?
  ngc=""
  [ "$rc" = 0 ] || { hz_skip "NGC login for $HARMONIZER_IMAGE (the NGC key: pai secrets set ngc)"; return; }
  timeout 30m sudo docker pull -q "$HARMONIZER_IMAGE" >/dev/null; rc=$?
  ngc_logout
  [ "$rc" = 0 ] || { hz_skip "docker pull $HARMONIZER_IMAGE"; return; }
  run_record image "$HARMONIZER_IMAGE"
  sudo docker network inspect pai-hz-install >/dev/null 2>&1 || sudo docker network create pai-hz-install >/dev/null
  local br; br="br-$(sudo docker network inspect -f '{{.Id}}' pai-hz-install | cut -c1-12)"
  sudo iptables -I DOCKER-USER -i "$br" -d 169.254.169.254 -j REJECT \
    || { hz_skip "cannot keep the install container off the instance metadata service (iptables)"; return; }
  # Prove the rule from a container on that network. 3 = reachable.
  timeout 2m sudo docker run --rm --network pai-hz-install "$HARMONIZER_IMAGE" python -I -S -c 'import socket, sys
s = socket.socket()
s.settimeout(3)
try:
    r = s.connect_ex(("169.254.169.254", 80))
except OSError:
    r = -1
sys.exit(3 if r == 0 else 0)' < /dev/null >/dev/null 2>&1
  rc=$?
  case "$rc" in
    0) ;;
    3) hz_skip "the install container still reaches the instance metadata service (169.254.169.254)"; return ;;
    *) hz_skip "cannot check that the install container is off the instance metadata service (probe rc=$rc)"; return ;;
  esac
  mkdir -p "$hz/build" "$hz/site"
  timeout 40m sudo docker run --rm --network pai-hz-install -v "$TOOLS":/req:ro -v "$hz/build":/hz/build \
    -v "$hz/site":/hz/site "$HARMONIZER_IMAGE" bash -c \
    'pip install -q --no-deps --require-hashes --target /hz/build -r /req/harmonizer-build-requirements.txt \
     && PYTHONPATH=/hz/build pip install -q --no-deps --require-hashes --no-build-isolation --target /hz/site \
          -r /req/harmonizer-requirements.txt' > "$W/pip.log" 2>&1 \
    || { tail -20 "$W/pip.log"; cp "$W/pip.log" "$OUT/"; hz_skip "the pinned packages did not install (pip.log)"; return; }
  sudo chown -R "$(id -u):$(id -g)" "$hz"
  # the 2 patches of upstream's Dockerfile.cosmos
  patch -s "$hz/site/cosmos_predict2/tokenizers/tokenizer.py" "$hz/src/tokenizer.patch" \
    && patch -s "$hz/site/cosmos_predict2/models/text2image_dit.py" "$hz/src/text2image_dit.patch" \
    || { hz_skip "upstream's cosmos_predict2 patches do not apply"; return; }
  phase "harmonize ($HARMONIZE, video guardrail on every frame; --network none)"
  sudo docker run --rm --gpus all --network none --shm-size=16g -e PYTHONPATH=/hz/site -e PYTHONDONTWRITEBYTECODE=1 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -v "$hz/src":/work:ro -v "$models":/work/src/checkpoints:ro \
    -v "$hz/site":/hz/site:ro -v "$pkl":/weights:ro -v "$TOOLS":/tools:ro -v "$OUT/raw":/raw:ro -v "$hz/work":/data \
    -w /work/src "$HARMONIZER_IMAGE" python /tools/harmonize.py --mode "$HARMONIZE" --raw /raw --work /data \
    --model "/weights/$HARMONIZER_FILE" --sha256 "$HARMONIZER_SHA256" --report /data/harmonize.json > "$W/harmonize.log" 2>&1
  rc=$?
  grep '^harmonize:' "$W/harmonize.log"
  cp "$W/harmonize.log" "$OUT/"
  # The container can write /data: through a link, a host file would go to S3.
  [ ! -L "$hz/work/harmonize.json" ] || { hz_skip "harmonize.json is a symbolic link (not copied)"; return; }
  [ -f "$hz/work/harmonize.json" ] && cp -P "$hz/work/harmonize.json" "$OUT/"
  # 3 = the weights differ from the pinned sha256, 4 = it does not run with the guardrail on (harmonize.json)
  if [ "$rc" = 3 ] || [ "$rc" = 4 ]; then
    hz_skip "$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get("reason", ""))' "$OUT/harmonize.json" 2>/dev/null)"
    return
  elif [ "$rc" != 0 ]; then
    tail -20 "$W/harmonize.log"; hz_skip "harmonize.py rc=$rc (harmonize.log)"; return
  fi
  local c n=0
  # A link anywhere in the container's tree: use no camera's result (mv moves links as they are)
  for c in $CAMS; do
    [ -z "$(sudo find "$hz/work/${c}_harmonized" -type l -print -quit 2>/dev/null)" ] \
      || { hz_skip "$c: the harmonized frames contain a symbolic link (not used)"; return; }
  done
  for c in $CAMS; do
    [ -d "$hz/work/${c}_harmonized" ] || continue
    mkdir -p "$OUT/harmonized" && sudo mv "$hz/work/${c}_harmonized" "$OUT/harmonized/$c" && n=$((n + 1))
  done
  HZ_STATE=done
  run_record param harmonize_guardrail "$(python3 -I -c 'import json, sys; g = json.load(open(sys.argv[1]))["guardrail"]; print(",".join(f"{k}:{v}" for k, v in g["video"].items()))' "$OUT/harmonize.json")"
  phase "harmonized: $n of $(set -- $CAMS; echo $#) camera(s) passed the guardrail (harmonize.json)"
}
if [ "$HARMONIZE" != 0 ]; then
  harmonize
  run_record param harmonize_state "$HZ_STATE"; [ -z "$HZ_REASON" ] || run_record param harmonize_reason "$HZ_REASON"
fi

# --- 4. Videos (one per camera, from harmonized if there) and the last upload ------------------------------------
# apt-get (many minutes on a new DLAMI) is only the fallback.
phase "video: $(set -- $CAMS; echo $#) camera(s) to mp4 (the FFmpeg of imageio-ffmpeg $PIN_IMAGEIO_FFMPEG_VERSION)"
FFMPEG=$TOOLS/bin/ffmpeg
aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" "$TOOLS/fetch_verified.sh" --quiet && . "$TOOLS/fetch_verified.sh" \
  && install_ffmpeg "$TOOLS/bin" || {
  phase "WARNING: no static FFmpeg (the lines above): apt-get install ffmpeg (many minutes on a new DLAMI)"
  { sudo apt-get -o DPkg::Lock::Timeout=600 update -q >/dev/null; \
    sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q ffmpeg >/dev/null; } \
    && FFMPEG=$(command -v ffmpeg) || fail "apt-get install ffmpeg"
}
mkdir -p "$OUT/video"
for c in $CAMS; do
  src="$OUT/raw/$c"; [ -d "$OUT/harmonized/$c" ] && src="$OUT/harmonized/$c"
  fps=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["fps"])' "$OUT/timestamps.json" "$c")
  # faststart: a browser plays the file while it loads
  "$FFMPEG" -nostdin -loglevel error -y -framerate "$fps" -i "$src/%06d.png" -c:v libx264 -crf 18 -pix_fmt yuv420p \
    -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -movflags +faststart "$OUT/video/$c.mp4" || fail "ffmpeg $c"
done
phase "upload: the videos and the other outputs"
aws s3 sync "$OUT/" "$S3/" --only-show-errors --no-follow-symlinks || fail "upload of the outputs"
run_record output "$S3/" render
phase "SUCCESS: $(set -- $CAMS; echo $#) camera(s) rendered, harmonizer $HZ_STATE${HZ_REASON:+ ($HZ_REASON)}"
# the trap does the last log sync and the shutdown

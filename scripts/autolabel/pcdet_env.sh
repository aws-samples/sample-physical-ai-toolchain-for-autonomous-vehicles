# shellcheck shell=bash
# =============================================================================
# pcdet_env.sh: the shared part of run_autolabel.sh and run_autolabel_train.sh. Source it after pins.env.
#
#   pcdet_checkpoint <s3 URI> <dir>   The checkpoint, sha256-checked (CHECKPOINT_SHA256 or <ckpt>.sha256; no pin only
#                                     with ALLOW_UNPINNED=1). Sets CKPT / CHECKPOINT_SHA256 / CKPT_PIN_SRC.
#   pcdet_python_env <venv>           A uv-managed CPython, torch and dependencies. Sets PY.
#   pcdet_build <OpenPCDet dir>       The pinned commit and its CUDA extensions, no patch (pcdet_compat.py adds shims at
#                                     run time). Sets CUDA_HOME.
# The caller must define: fail <msg> / phase <msg> / WORK / CODE / RUN_ID / S3 / OPENPCDET_BUILD_CACHE / ALLOW_UNPINNED
# =============================================================================
PCDET_NO_PINS="pins.env not loaded (the runner loads it before sourcing pcdet_env.sh)"
: "${PIN_OPENPCDET_COMMIT:?$PCDET_NO_PINS}" "${PIN_PCDET_TORCH_PIP:?$PCDET_NO_PINS}" \
  "${PIN_PCDET_TORCH_INDEX_URL:?$PCDET_NO_PINS}" "${PIN_PCDET_PIP:?$PCDET_NO_PINS}" "${PIN_TORCH_VERSION:?$PCDET_NO_PINS}" \
  "${PIN_SPCONV_VERSION:?$PCDET_NO_PINS}" "${PIN_NCORE_VERSION:?$PCDET_NO_PINS}"
OPENPCDET_REPO=https://github.com/open-mmlab/OpenPCDet.git
OPENPCDET_COMMIT="$PIN_OPENPCDET_COMMIT"   # Apache-2.0
PYTHON_VERSION=3.12
# The OpenPCDet CUDA extensions build against this torch (CUDA 12.6 wheels)
read -ra TORCH_PINS <<< "$PIN_PCDET_TORCH_PIP"
TORCH_VERSION="$PIN_TORCH_VERSION" TORCH_INDEX="$PIN_PCDET_TORCH_INDEX_URL" TORCH_CUDA="${PIN_PCDET_TORCH_INDEX_URL##*/}"
SPCONV_DIST=spconv-cu126 SPCONV_VERSION="$PIN_SPCONV_VERSION"
NCORE_VERSION="$PIN_NCORE_VERSION"
# opencv: pcdet.datasets imports cv2
read -ra PY_PINS <<< "$PIN_PCDET_PIP"

# --- Checkpoint (the same sha256 rule for inference and training) ---
pcdet_checkpoint() {
  local uri="$1" dir="$2" actual
  CKPT="$dir/$(basename "$uri")"
  aws s3 cp "$uri" "$CKPT" --quiet \
    || fail "checkpoint not found: $uri (no weights are shipped — upload your own CenterPoint checkpoint, see docs/autolabel.md)"
  # params.py has checked the format
  CHECKPOINT_SHA256=$(printf '%s' "${CHECKPOINT_SHA256:-}" | tr -d '[:space:]' | tr 'A-F' 'a-f')
  CKPT_PIN_SRC=env
  if [ -z "$CHECKPOINT_SHA256" ]; then
    # sha256sum format ("<hex>  <name>"); CRLF and upper case are accepted
    CHECKPOINT_SHA256=$(aws s3 cp "$uri.sha256" - 2>/dev/null | tr -d '\r' | awk '{print tolower($1); exit}')
    CKPT_PIN_SRC=sidecar
  fi
  actual=$(sha256sum "$CKPT" | awk '{print $1}')
  if [ -n "$CHECKPOINT_SHA256" ]; then
    [ "$CHECKPOINT_SHA256" = "$actual" ] || fail "checkpoint sha256 $actual != pinned $CHECKPOINT_SHA256 ($CKPT_PIN_SRC)"
    echo "checkpoint sha256 ok ($CKPT_PIN_SRC): $actual"
  elif [ "${ALLOW_UNPINNED:-0}" = 1 ]; then
    CKPT_PIN_SRC=unpinned; echo "WARNING: checkpoint not pinned (ALLOW_UNPINNED=1): $actual"
  else
    fail "checkpoint is not pinned: set CHECKPOINT_SHA256=$actual or upload $uri.sha256 (or ALLOW_UNPINNED=1)"
  fi
}

# --- Python environment (wheels in PIP_CACHE_DIR, the shared cache when it is writable) ---
pcdet_python_env() {
  local venv="$1"
  phase "python env: torch $TORCH_VERSION+$TORCH_CUDA, $SPCONV_DIST $SPCONV_VERSION, nvidia-ncore $NCORE_VERSION"
  # The CUDA extension and SharedArray builds need the Python.h of a uv-managed CPython. On 3.12, --seed installs only
  # pip: setuptools comes in as a torch dependency.
  uv venv --seed --python-preference only-managed --python "$PYTHON_VERSION" "$venv" >/dev/null || fail "uv venv"
  PY="$venv/bin/python"
  "$PY" -m pip install -q "${TORCH_PINS[@]}" --index-url "$TORCH_INDEX" || fail "pip install torch"
  printf '%s\n' "${TORCH_PINS[@]}" "${PY_PINS[@]}" > "$WORK/constraints.txt"
  "$PY" -m pip install -q -c "$WORK/constraints.txt" "${PY_PINS[@]}" || fail "pip install deps"
  "$PY" -c 'import torch; assert torch.cuda.is_available(); print("torch", torch.__version__, "cuda", torch.version.cuda)' \
    || fail "torch cannot see the GPU"
}

# --- OpenPCDet (the cache of the built tree is opt-in) ---
pcdet_build() {
  local pcd="$1" arch key cache_tgz="" c built=0
  arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')
  # The build needs nvcc of torch's CUDA major (a minor difference only warns). A DLAMI has several toolkits, and
  # /usr/local/cuda can point to 13.x.
  CUDA_HOME=""
  for c in /usr/local/cuda-12.6 $(ls -d /usr/local/cuda-12.* 2>/dev/null | sort -V -r); do
    [ -x "$c/bin/nvcc" ] && { CUDA_HOME=$c; break; }
  done
  [ -n "$CUDA_HOME" ] || fail "no CUDA 12.x toolkit with nvcc under /usr/local (found: $(ls -d /usr/local/cuda* 2>/dev/null | tr '\n' ' ')); torch $TORCH_VERSION+$TORCH_CUDA needs CUDA 12"
  key="openpcdet-${OPENPCDET_COMMIT:0:12}-torch$TORCH_VERSION-$TORCH_CUDA-${CUDA_HOME##*/}-sm${arch/./}-py$PYTHON_VERSION"
  if [ "${OPENPCDET_BUILD_CACHE:-0}" = 1 ] && [ -n "${HF_HOME:-}" ] && [ "${HF_HOME#/mnt/cache}" != "$HF_HOME" ]; then
    cache_tgz="/mnt/cache/autolabel/$key.tar.gz"
  fi
  if [ -n "$cache_tgz" ] && [ -f "$cache_tgz" ]; then
    phase "OpenPCDet: restoring build from cache ($key, OPENPCDET_BUILD_CACHE=1)"
    if mkdir -p "$pcd" && tar xzf "$cache_tgz" -C "$pcd" && pcdet_ok "$pcd"; then built=1
    else echo "cached build unusable — rebuilding"; rm -rf "$pcd"; fi
  fi
  if [ "$built" = 0 ]; then
    phase "OpenPCDet: build $OPENPCDET_COMMIT for sm_$arch"
    rm -rf "$pcd"
    git clone -q "$OPENPCDET_REPO" "$pcd" && git -C "$pcd" checkout -q "$OPENPCDET_COMMIT" || fail "git clone/checkout OpenPCDet"
    [ "$(git -C "$pcd" rev-parse HEAD)" = "$OPENPCDET_COMMIT" ] || fail "OpenPCDet HEAD is not the pinned commit"
    echo "CUDA_HOME=$CUDA_HOME ($("$CUDA_HOME/bin/nvcc" --version | tail -1))"
    (cd "$pcd" && CUDA_HOME="$CUDA_HOME" PATH="$(dirname "$PY"):$CUDA_HOME/bin:$PATH" TORCH_CUDA_ARCH_LIST="$arch" MAX_JOBS="$(nproc)" \
      "$PY" setup.py build_ext --inplace > "$WORK/build.log" 2>&1) \
      || { tail -40 "$WORK/build.log"; aws s3 cp "$WORK/build.log" "$S3/build.log" --quiet; fail "OpenPCDet CUDA extension build (see build.log)"; }
    pcdet_ok "$pcd" || fail "OpenPCDet import check after build"
    if [ -n "$cache_tgz" ]; then
      sudo mkdir -p /mnt/cache/autolabel
      # A parallel run must not read a partial file
      sudo tar czf "$cache_tgz.$RUN_ID.tmp" -C "$pcd" --exclude=./build --exclude=./.git . && sudo mv "$cache_tgz.$RUN_ID.tmp" "$cache_tgz" \
        && echo "[cache] saved $cache_tgz" || { sudo rm -f "$cache_tgz.$RUN_ID.tmp"; echo "[cache] save failed (ignored)"; }
    fi
  fi
  [ "$(cat "$pcd/pcdet/version.py" 2>/dev/null)" ] && cat "$pcd/pcdet/version.py"
  return 0
}

# Import check of the models and CUDA extensions. The log shows the reason for a failure.
pcdet_ok() { (cd "$1" && PYTHONPATH="$1" "$PY" "$CODE/autolabel_infer.py" --self-check 2>&1 | tail -15; exit "${PIPESTATUS[0]}"); }

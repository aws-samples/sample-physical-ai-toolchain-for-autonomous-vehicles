# shellcheck shell=bash
# a2er_driver.sh — the host side of the AlpaSim driver a2e_robotics_1cam: Alpamayo 2 Edge for Robotics in closed loop,
# for research or evaluation only (scripts/alpasim_a2er_driver/README.md). scripts/run_alpasim.sh sources it after
# scripts/driver_plugin.sh and scripts/alpasim_a2e_driver/a2e_driver.sh (a2e_driver_mount and A2E_MOUNT).
#
# No HF token reaches these steps (the model is not gated), and no upstream code runs on the host.

A2ER_DRIVERS=(a2e_robotics_1cam)
A2ER_DRIVER_DIR=/opt/alpasim_a2er_driver   # the downloaded scripts/alpasim_a2er_driver/
A2ER_REPO=https://github.com/NVlabs/alpamayo2-edge-robotics.git
# The indoor instruction when A2ER_INSTRUCTION is unset
A2ER_DEFAULT_INSTRUCTION="Move forward and follow the path ahead."

a2er_driver_is() { local d; for d in "${A2ER_DRIVERS[@]}"; do [ "$1" = "$d" ] && return 0; done; return 1; }

a2er_driver_register() {   # <driver_plugin.py>
  local out py="$1"
  rm -rf "$A2ER_DRIVER_DIR" && mkdir -p "$A2ER_DRIVER_DIR" \
    && timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/alpasim_a2er_driver/" "$A2ER_DRIVER_DIR/" --recursive --quiet \
    && timeout 1m aws s3 cp "s3://$BUCKET/code/scripts/alpasim_a2e_driver/build_wheel.py" "$A2ER_DRIVER_DIR/build_wheel.py" --quiet \
    || { phase "FAIL: no scripts/alpasim_a2er_driver/ or scripts/alpasim_a2e_driver/build_wheel.py (pai infra deploy PhysicalAiAutoBase)"; return 1; }
  out=$(timeout 2m python3 -I "$A2ER_DRIVER_DIR/build_wheel.py" --dist pai_a2e_robotics --src "$A2ER_DRIVER_DIR/plugin" \
      --out "$A2ER_DRIVER_DIR/dist") \
    || { phase "FAIL: cannot build the $DRIVER plugin wheel (the line above)"; return 1; }
  driver_plugin_builtin "$py" "${out%% *}"
}

a2er_driver_prepare() {   # <AlpaSim directory>
  local dir="$1" ref="${A2ER_REF:-${PIN_A2ER_REF:-}}" rev="${A2ER_REV:-${PIN_A2ER_REV:-}}" a2er code py scale hfh
  [[ "$ref" =~ ^[0-9a-f]{40}$ && "$rev" =~ ^[0-9a-f]{40}$ ]] \
    || { phase "FAIL: A2ER_REF and A2ER_REV must be 40-hex commits (pins.env)"; return 1; }
  : "${PIN_HF_CLI_CLICK_VERSION:?pins.env not loaded (the runner loads it before sourcing a2er_driver.sh)}" \
    "${PIN_HF_HUB_VERSION:?pins.env not loaded (the runner loads it before sourcing a2er_driver.sh)}"
  a2e_driver_mount "$dir" || return 1
  a2er="$A2E_MOUNT/pai-data/a2er" code="$A2E_MOUNT/pai-data/a2er/code" py="$A2E_MOUNT/pai-data/a2er/venv/bin/python"
  # A private, empty HF home. Every variable of cache.sh hf_cache_env points there, the token file too: the shared
  # cache's would win over HF_HOME
  hfh="$a2er/hf-home"
  rm -rf "$a2er" && mkdir -p "$hfh" || { phase "FAIL: cannot make $a2er"; return 1; }
  phase "$DRIVER: the worker venv from the uv.lock of NVlabs/alpamayo2-edge-robotics at ${ref:0:12}"
  { git init -q "$code" && git -C "$code" remote add origin "$A2ER_REPO" \
      && timeout 10m git -C "$code" fetch -q --depth 1 origin "$ref" \
      && git -C "$code" -c advice.detachedHead=false checkout -q FETCH_HEAD \
      && [ "$(git -C "$code" rev-parse HEAD)" = "$ref" ]; } \
    || { phase "FAIL: cannot check out $A2ER_REPO at $ref"; return 1; }
  # --locked refuses a lock that does not match pyproject.toml. --no-build: no build code runs. No extra (flash-attn),
  # no dev group, no project install: upstream's src/ goes on the worker's PYTHONPATH as it is
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN UV_PROJECT_ENVIRONMENT="$a2er/venv" UV_PYTHON_INSTALL_DIR="$a2er/python" \
      UV_PYTHON_PREFERENCE=only-managed timeout 25m "$HOME/.local/bin/uv" sync --directory "$code" --locked --no-dev \
      --no-install-project --no-build --python 3.12 \
    || { phase "FAIL: the worker venv (the uv.lock of $A2ER_REPO at $ref)"; return 1; }
  # The venv's torch and transformers only: upstream's package is imported in the driver container (worker.py)
  [ -f "$code/src/alpamayo2_edge_robotics/policy.py" ] \
    && env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$hfh" \
      HF_HUB_CACHE="$hfh/hub" HUGGINGFACE_HUB_CACHE="$hfh/hub" TRANSFORMERS_CACHE="$hfh/hub" \
      HF_DATASETS_CACHE="$hfh/datasets" HF_XET_CACHE="$hfh/xet" HF_TOKEN_PATH="$hfh/no-hf-token" timeout 5m "$py" -I -B -c 'import sys, torch, transformers; print("worker venv: python", sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__)' \
    || { phase "FAIL: the worker venv does not import torch and transformers, or $code has no src/alpamayo2_edge_robotics"; return 1; }
  cp "$A2ER_DRIVER_DIR/worker.py" "$a2er/worker.py" \
    && cp "$A2ER_DRIVER_DIR/plugin/pai_a2e_robotics/protocol.py" "$a2er/protocol.py" \
    || { phase "FAIL: cannot copy worker.py and protocol.py to $a2er"; return 1; }
  # model.py reads PAI_DRIVER_DATA_DIR/a2er/settings.json. The scale is the own scene's (prepare_own_scene puts it
  # there), else 1.0
  scale=$(timeout 1m python3 -I "$A2ER_DRIVER_DIR/settings.py" --out "$a2er/settings.json" --python "$py" \
      --src "$code/src" --worker "$a2er/worker.py" --mode "${A2ER_MODE:-indoor}" --instruction "${A2ER_INSTRUCTION:-}" \
      --default-instruction "$A2ER_DEFAULT_INSTRUCTION" --usdz "$HOME/own-usdz/scene.usdz" --ref "$ref" --rev "$rev") \
    || { phase "FAIL: cannot write $a2er/settings.json (the line above)"; return 1; }
  phase "$DRIVER: download nvidia/Alpamayo2-Edge-Robotics at ${rev:0:12} (about 5.3 GB; not gated, no token)"
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME="$hfh" HF_HUB_CACHE="$hfh/hub" HUGGINGFACE_HUB_CACHE="$hfh/hub" \
      TRANSFORMERS_CACHE="$hfh/hub" HF_DATASETS_CACHE="$hfh/datasets" HF_XET_CACHE="$hfh/xet" \
      HF_TOKEN_PATH="$hfh/no-hf-token" timeout 20m uvx \
      --with "click==$PIN_HF_CLI_CLICK_VERSION" "hf==$PIN_HF_HUB_VERSION" download nvidia/Alpamayo2-Edge-Robotics \
      --revision "$rev" --local-dir "$A2E_MOUNT/pai-weights" > /dev/null 2> /tmp/a2er-weights.log \
    || { tail -5 /tmp/a2er-weights.log; phase "FAIL: nvidia/Alpamayo2-Edge-Robotics download at $rev"; return 1; }
  rm -rf "$A2E_MOUNT/pai-weights/.cache" "$hfh"
  # As in a2e_driver_prepare
  DRIVER_PLUGIN_WEIGHTS_DIR="$dir/data/drivers/pai-weights" DRIVER_PLUGIN_DATA_DIR="$dir/data/drivers/pai-data"
  PAI_DRIVER_WEIGHTS="$DRIVER_PLUGIN_WEIGHTS_MOUNT" PAI_DRIVER_DATA="$DRIVER_PLUGIN_DATA_MOUNT"
  run_record model nvidia/Alpamayo2-Edge-Robotics "$rev" hf
  run_record code alpamayo2-edge-robotics "$A2ER_REPO" "$ref"
  run_record param driver_weights_path "$PAI_DRIVER_WEIGHTS"
  run_record param a2er_mode "${A2ER_MODE:-indoor}"
  if [ "${A2ER_MODE:-indoor}" = indoor ]; then
    run_record param a2er_instruction "${A2ER_INSTRUCTION:-$A2ER_DEFAULT_INSTRUCTION}"
  fi
  run_record param a2er_scale "${scale%%$'\t'*}"
  run_record param a2er_scale_from "${scale#*$'\t'}"
  run_record param licence_use research-only
  # steps.jsonl has the kind of each step
  run_record param a2er_replan "per kept frame (0.25 m real or 15 deg); plan held between; not the control step"
  phase "WARNING: $DRIVER: research or evaluation use only (NVIDIA OneWay Noncommercial License)"
  phase "WARNING: $DRIVER: this GPU ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)) is not validated for Alpamayo 2 Edge for Robotics"
}

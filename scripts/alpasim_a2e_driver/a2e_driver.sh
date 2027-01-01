# shellcheck shell=bash
# a2e_driver.sh — the host side of the AlpaSim drivers alpamayo2_edge and alpamayo2_edge_1cam: Alpamayo 2 Edge in
# closed loop (docs/design/alpamayo2-edge.md D13). scripts/run_alpasim.sh sources it after scripts/driver_plugin.sh.
#
# a2e_driver_register registers the plugin wheel as a custom driver, before the clone and the GPU set-up, so the
# driver gets every check of one: the IMDS block, and no HF token or HF cache in its container. a2e_driver_prepare
# fills /mnt/drivers. A venv holds absolute
# paths, so it sits at the same path on the host and in the container.
#
# The pinned AlpaSim has its own alpamayo2_edge driver: this plugin's config of that name is pai_alpamayo2_edge.

A2E_DRIVERS=(alpamayo2_edge alpamayo2_edge_1cam)
A2E_DRIVER_DIR=/opt/alpasim_a2e_driver   # the downloaded scripts/alpasim_a2e_driver/
A2E_MOUNT=/mnt/drivers                   # the wizard's mount point of data/drivers in the driver container
A2E_REPO=https://github.com/NVlabs/alpamayo2-edge.git
# The sampling of upstream's inference CLI at A2E_REF. The 512-token reasoning budget is the open-loop bench's
# (bench2edge.py). A2E_REASONING_TOKENS sets 64 to 4096
A2E_SAMPLING='{"top_p": 0.98, "temperature": 0.6, "diffusion_steps": 10}'
A2E_DEFAULT_REASONING_TOKENS=512
A2E_DEFAULT_NAV_TEXT="Continue straight"

a2e_driver_is() { local d; for d in "${A2E_DRIVERS[@]}"; do [ "$1" = "$d" ] && return 0; done; return 1; }

# The highest checkpoint-<N> with config.json and weights, from the keys on stdin: the rule of the bench's
# --checkpoint-run (bin/launch-alpamayo.sh). Exit 1 when there is none
a2e_checkpoint_pick() {
  local keys n best=""
  keys=$(cat)
  for n in $(sed -n 's#^.*/model/checkpoint-\([0-9]\{1,6\}\)/config\.json$#\1#p' <<< "$keys" | sort -n); do
    grep -q "/model/checkpoint-$n/[^/]*\.safetensors$" <<< "$keys" && best=$n
  done
  [ -n "$best" ] && printf '%s\n' "$best"
}

# The checkpoint comes from the run's own folder: only the Alpamayo role writes runs/stage=alpamayo2edgesft/. The
# trainer saves no generation_config.json, so that file alone comes from nvidia/Alpamayo2-Edge at A2E_REV, never a
# weight
a2e_checkpoint_fetch() {   # <weights folder> <A2E_REV>
  local dir keys n key sha
  : "${PIN_HF_CLI_CLICK_VERSION:?pins.env not loaded (the runner loads it before sourcing a2e_driver.sh)}" \
    "${PIN_HF_HUB_VERSION:?pins.env not loaded (the runner loads it before sourcing a2e_driver.sh)}"
  dir=$(pai_find_run artifacts alpamayo2edgesft "$A2E_CHECKPOINT_RUN" "$BUCKET") \
    || { phase "FAIL: A2E_CHECKPOINT_RUN=$A2E_CHECKPOINT_RUN: no alpamayo2edgesft run of that ID in s3://$BUCKET/"; return 1; }
  keys=$(timeout 2m aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "${dir}model/" --query "Contents[].Key" \
      --output text) \
    || { phase "FAIL: cannot list s3://$BUCKET/${dir}model/"; return 1; }
  n=$(tr '\t' '\n' <<< "$keys" | a2e_checkpoint_pick) \
    || { phase "FAIL: A2E_CHECKPOINT_RUN=$A2E_CHECKPOINT_RUN: no model/checkpoint-<N>/ with config.json and weights in s3://$BUCKET/$dir"; return 1; }
  key="${dir}model/checkpoint-$n"
  phase "$DRIVER: the fine-tuned model s3://$BUCKET/$key/ (alpamayo2edgesft run $A2E_CHECKPOINT_RUN)"
  timeout 20m aws s3 cp "s3://$BUCKET/$key/" "$1/" --recursive --quiet \
    && [ -s "$1/config.json" ] && ls "$1/"*.safetensors >/dev/null 2>&1 && grep -q '"Alpamayo2Edge"' "$1/config.json" \
    || { phase "FAIL: no Alpamayo2Edge checkpoint (config.json, *.safetensors) at s3://$BUCKET/$key/"; return 1; }
  timeout 5m uvx --with "click==$PIN_HF_CLI_CLICK_VERSION" "hf==$PIN_HF_HUB_VERSION" download nvidia/Alpamayo2-Edge \
      generation_config.json --revision "$2" --local-dir "$1" > /dev/null 2> /tmp/a2e-weights.log \
    || { tail -5 /tmp/a2e-weights.log; phase "FAIL: generation_config.json of nvidia/Alpamayo2-Edge at $2"; return 1; }
  sha=$(cat "$1/"*.safetensors | sha256sum | cut -c1-64)
  run_record model "s3://$BUCKET/$key/" "sha256:$sha" s3
  run_record parent alpamayo2edgesft "$A2E_CHECKPOINT_RUN" "s3://$BUCKET/$dir"
  run_record param a2e_checkpoint "$key"
}

a2e_driver_register() {   # <driver_plugin.py>
  local out py="$1"
  rm -rf "$A2E_DRIVER_DIR" && mkdir -p "$A2E_DRIVER_DIR" \
    && timeout 2m aws s3 cp "s3://$BUCKET/code/scripts/alpasim_a2e_driver/" "$A2E_DRIVER_DIR/" --recursive --quiet \
    && timeout 1m aws s3 cp "s3://$BUCKET/code/scripts/alpamayo2edge/samples.py" "$A2E_DRIVER_DIR/samples.py" --quiet \
    && timeout 1m aws s3 cp "s3://$BUCKET/code/scripts/alpamayo2edge/build-requirements.txt" \
      "$A2E_DRIVER_DIR/build-requirements.txt" --quiet \
    || { phase "FAIL: no scripts/alpasim_a2e_driver/ or scripts/alpamayo2edge/ (pai infra deploy PhysicalAiAutoBase)"; return 1; }
  out=$(timeout 2m python3 -I "$A2E_DRIVER_DIR/build_wheel.py" --src "$A2E_DRIVER_DIR/plugin" --out "$A2E_DRIVER_DIR/dist") \
    || { phase "FAIL: cannot build the $DRIVER plugin wheel (the line above)"; return 1; }
  driver_plugin_builtin "$py" "${out%% *}"
}

# /mnt/drivers as the real folder, data/drivers a link to it (Docker resolves the link of a bind mount)
a2e_driver_mount() {   # <AlpaSim directory>
  local link="$1/data/drivers"
  if [ -L "$link" ]; then
    [ "$(readlink "$link")" = "$A2E_MOUNT" ] || { phase "FAIL: $link links to $(readlink "$link"), not $A2E_MOUNT"; return 1; }
  elif [ -e "$link" ]; then
    rmdir "$link" 2>/dev/null || { phase "FAIL: $link is not empty (it must become a link to $A2E_MOUNT)"; return 1; }
  fi
  if [ -e "$A2E_MOUNT" ] && [ ! -d "$A2E_MOUNT" ]; then phase "FAIL: $A2E_MOUNT exists and is not a folder"; return 1; fi
  sudo mkdir -p "$A2E_MOUNT" && sudo chown "$(id -u):$(id -g)" "$A2E_MOUNT" && mkdir -p "$1/data" \
    && ln -sfn "$A2E_MOUNT" "$link" && mkdir -p "$A2E_MOUNT/pai-weights" "$A2E_MOUNT/pai-data" \
    || { phase "FAIL: cannot make $A2E_MOUNT and the link $link"; return 1; }
}

a2e_driver_prepare() {   # <AlpaSim directory>
  local dir="$1" ref="${A2E_REF:-${PIN_A2E_REF:-}}" rev="${A2E_REV:-${PIN_A2E_REV:-}}" a2e code py tools
  [[ "$ref" =~ ^[0-9a-f]{40}$ && "$rev" =~ ^[0-9a-f]{40}$ ]] \
    || { phase "FAIL: A2E_REF and A2E_REV must be 40-hex commits (pins.env)"; return 1; }
  a2e_driver_mount "$dir" || return 1
  a2e="$A2E_MOUNT/pai-data/a2e" code="$A2E_MOUNT/pai-data/a2e/code" py="$A2E_MOUNT/pai-data/a2e/venv/bin/python"
  rm -rf "$a2e" && mkdir -p "$a2e" || { phase "FAIL: cannot make $a2e"; return 1; }
  phase "$DRIVER: the worker venv from the uv.lock of NVlabs/alpamayo2-edge at ${ref:0:12}"
  { git init -q "$code" && git -C "$code" remote add origin "$A2E_REPO" \
      && timeout 10m git -C "$code" fetch -q --depth 1 origin "$ref" \
      && git -C "$code" -c advice.detachedHead=false checkout -q FETCH_HEAD \
      && [ "$(git -C "$code" rev-parse HEAD)" = "$ref" ]; } \
    || { phase "FAIL: cannot check out $A2E_REPO at $ref"; return 1; }
  # The bench's environment (D5). The build code never gets the HF token. --no-config: this folder is the AlpaSim
  # checkout, whose [tool.uv] constraint-dependencies are not pinned with ==, and --require-hashes refuses them
  tools="$a2e/build-tools.txt"
  awk '/^(setuptools|wheel)==/ { p = 1 } p { print; if (!/\\$/) p = 0 }' "$A2E_DRIVER_DIR/build-requirements.txt" > "$tools" \
    && grep -q '^setuptools==' "$tools" && grep -q '^wheel==' "$tools" \
    || { phase "FAIL: scripts/alpamayo2edge/build-requirements.txt has no setuptools and wheel"; return 1; }
  { env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN UV_PROJECT_ENVIRONMENT="$a2e/venv" UV_PYTHON_INSTALL_DIR="$a2e/python" \
      UV_PYTHON_PREFERENCE=only-managed timeout 25m "$HOME/.local/bin/uv" sync --directory "$code" --locked --no-dev \
      --no-install-project --no-install-package antlr4-python3-runtime --python 3.12 \
    && env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 5m "$HOME/.local/bin/uv" --no-config pip install -q --python "$py" \
      --require-hashes --no-deps --only-binary=:all: -r "$tools" \
    && env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 10m "$HOME/.local/bin/uv" --no-config pip install -q --python "$py" \
      --require-hashes --no-deps --no-build-isolation --only-binary=:all: --no-binary=antlr4-python3-runtime \
      -r "$A2E_DRIVER_DIR/build-requirements.txt"; } \
    || { phase "FAIL: the worker venv (the uv.lock of $A2E_REPO at $ref, then antlr4 with the pinned build tools)"; return 1; }
  timeout 5m env PYTHONPATH="$code/src" "$py" -B -c 'import sys, torch, transformers, alpamayo2_edge; print("worker venv: python", sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__)' \
    || { phase "FAIL: the worker venv does not import torch, transformers and alpamayo2_edge"; return 1; }
  cp "$A2E_DRIVER_DIR/worker.py" "$A2E_DRIVER_DIR/samples.py" "$a2e/" \
    && cp "$A2E_DRIVER_DIR/plugin/pai_alpamayo2_edge/protocol.py" "$a2e/protocol.py" \
    || { phase "FAIL: cannot copy worker.py, samples.py and protocol.py to $a2e"; return 1; }
  # model.py reads PAI_DRIVER_DATA_DIR/a2e/settings.json. A2E_CAMERA_MAP: the scene camera that alpamayo2_edge_1cam
  # takes as front wide. A2E_TELE_CROP: the front tele crop (own_scene_front_camera)
  timeout 1m python3 -I - "$a2e/settings.json" "$py" "$code/src" "$a2e/worker.py" "$ref" "$rev" \
    "$A2E_DEFAULT_NAV_TEXT" "$A2E_SAMPLING" "${A2E_TELE_CROP:-0.25}" "${A2E_CAMERA_MAP:-}" \
    "${A2E_REASONING_TOKENS:-$A2E_DEFAULT_REASONING_TOKENS}" <<'PY' \
    || { phase "FAIL: cannot write $a2e/settings.json"; return 1; }
import json, sys
out, python, src, worker, ref, rev, nav, sampling, crop, front, tokens = sys.argv[1:12]
doc = {"python": python, "src": src, "worker": worker, "default_nav_text": nav, "tele_crop_fraction": float(crop),
       "camera_map": {front: "camera_front_wide_120fov"} if front else {},
       "sampling": {**json.loads(sampling), "max_generation_length": int(tokens)},
       "pins": {"a2e_ref": ref, "a2e_rev": rev}}
with open(out, "w") as f:
    f.write(json.dumps(doc, indent=1) + "\n")
PY
  if [ -n "${A2E_CHECKPOINT_RUN:-}" ]; then
    a2e_checkpoint_fetch "$A2E_MOUNT/pai-weights" "$rev" || return 1
  else
    phase "$DRIVER: download nvidia/Alpamayo2-Edge at ${rev:0:12} (about 5.3 GB; not gated)"
    timeout 20m uvx --with "click==$PIN_HF_CLI_CLICK_VERSION" "hf==$PIN_HF_HUB_VERSION" download nvidia/Alpamayo2-Edge \
        --revision "$rev" --local-dir "$A2E_MOUNT/pai-weights" > /dev/null 2> /tmp/a2e-weights.log \
      || { tail -5 /tmp/a2e-weights.log; phase "FAIL: nvidia/Alpamayo2-Edge download at $rev"; return 1; }
  fi
  rm -rf "$A2E_MOUNT/pai-weights/.cache"
  # As driver_plugin_weights and driver_plugin_data set them for a custom driver (driver_plugin_wizard_args)
  DRIVER_PLUGIN_WEIGHTS_DIR="$dir/data/drivers/pai-weights" DRIVER_PLUGIN_DATA_DIR="$dir/data/drivers/pai-data"
  PAI_DRIVER_WEIGHTS="$DRIVER_PLUGIN_WEIGHTS_MOUNT" PAI_DRIVER_DATA="$DRIVER_PLUGIN_DATA_MOUNT"
  run_record model nvidia/Alpamayo2-Edge "$rev" hf
  run_record code alpamayo2-edge "$A2E_REPO" "$ref"
  run_record param driver_weights_path "$PAI_DRIVER_WEIGHTS"
  run_record param a2e_reasoning_tokens "${A2E_REASONING_TOKENS:-$A2E_DEFAULT_REASONING_TOKENS}"
  phase "WARNING: $DRIVER: NVIDIA validates Alpamayo 2 Edge on H100 only; this GPU ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)) is not validated (docs/design/alpamayo2-edge.md D13)"
}

#!/bin/bash
# =============================================================================
# ncore_clip.sh — download a PhysicalAI-AV NCore (V4) clip, and the Python env that reads it (source this file)
#   For run_transfer.sh and log_replay.sh. The caller supplies phase, run_record, uv, the HF token and pins.env.
# WARNING: the PhysicalAI-AV files and everything made from them are confidential under the dataset licence. Keep them
# in the artifacts bucket and on the desktop only.
# =============================================================================
NCORE_HF_DATASET=nvidia/PhysicalAI-Autonomous-Vehicles-NCore
NCORE_NO_PINS="pins.env not loaded (the runner loads it before sourcing ncore_clip.sh)"
: "${PIN_NCORE_VENV_PIP:?$NCORE_NO_PINS}" "${PIN_NCORE_TORCH_PIP:?$NCORE_NO_PINS}" \
  "${PIN_TORCH_CPU_INDEX_URL:?$NCORE_NO_PINS}" "${PIN_HF_HUB_VERSION:?$NCORE_NO_PINS}"
# A venv of its own, so that its versions do not conflict with the Cosmos and AlpaSim envs. A CPU torch reads clips.
read -ra NC_PINS <<< "$PIN_NCORE_VENV_PIP"
read -ra NC_TORCH_PINS <<< "$PIN_NCORE_TORCH_PIP"
type phase >/dev/null 2>&1 || phase() { echo "[ncore] $*"; }

ncore_clip_hf() {   # <clip UUID> <revision> <dir>
  local clip="$1" rev="$2" dest="$3" snap
  phase "ncore: download clip $clip ($NCORE_HF_DATASET@${rev:0:12})"
  # Not the CLI output: its format changes between versions.
  snap=$(timeout 30m uvx --with "huggingface_hub[hf_xet]==$PIN_HF_HUB_VERSION" python -c '
import os, sys
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
repo, clip, rev = sys.argv[1:4]
try:  # only the folder of the clip: snapshot_download lists every file of the dataset first, and that can time out
    files = [f.path for f in HfApi().list_repo_tree(repo, f"clips/{clip}", repo_type="dataset", revision=rev) if hasattr(f, "size")]
except EntryNotFoundError:
    sys.exit(print("absent"))
with ThreadPoolExecutor(8) as pool:
    got = list(pool.map(lambda f: hf_hub_download(repo, f, repo_type="dataset", revision=rev), files))
print(os.path.dirname(os.path.dirname(os.path.dirname(got[0]))) if got else "absent")
' "$NCORE_HF_DATASET" "$clip" "$rev" | tail -1)
  [ "$snap" != absent ] || { phase "FAIL: clip $clip not in $NCORE_HF_DATASET@$rev (newer clip = set HF_DATASET_REV)"; return 1; }
  [ -n "$snap" ] && [ -d "$snap/clips/$clip" ] \
    || { phase "FAIL: clip download (above; a 403 = accept the NVIDIA AV dataset licence on huggingface.co)"; return 1; }
  # HF cache files are symlinks to shared blobs
  mkdir -p "$dest" && cp -L "$snap/clips/$clip/"* "$dest/" || { phase "FAIL: copy clip files"; return 1; }
  # The snapshot name is the commit that the download got. A Spot resume uses it to get the same clip.
  NCORE_CLIP_REV=$(basename "$snap")
  run_record input "hf://datasets/$NCORE_HF_DATASET/clips/$clip/" "clip:$clip" "$NCORE_CLIP_REV"
}

ncore_venv() {   # <dir> [more pinned versions…]
  local dir="$1"; shift
  phase "ncore: python env (${NC_PINS[*]}, ${NC_TORCH_PINS[*]} cpu)"
  # --no-config: uv reads the working directory's pyproject.toml, and in cosmos-transfer2.5 its [tool.uv]
  # override-dependencies (numpy>=2.0.0) conflict with the pin.
  # Python 3.12: the torch of PIN_NCORE_TORCH_PIP has no cp314 wheel.
  uv venv -q --no-config --python 3.12 "$dir" >/dev/null || { phase "FAIL: uv venv"; return 1; }
  printf '%s\n' "${NC_TORCH_PINS[@]}" "${NC_PINS[@]}" > "$dir/ncore-constraints.txt"
  timeout 20m uv pip install -q --no-config --python "$dir/bin/python" "${NC_TORCH_PINS[@]}" \
      --index-url "$PIN_TORCH_CPU_INDEX_URL" \
    && timeout 20m uv pip install -q --no-config --python "$dir/bin/python" -c "$dir/ncore-constraints.txt" \
         "${NC_PINS[@]}" "$@" \
    || { phase "FAIL: pip install nvidia-ncore"; return 1; }
  NCORE_PY="$dir/bin/python"
  run_record param ncore_sdk "$(printf '%s\n' "${NC_PINS[@]}" | grep '^nvidia-ncore==')"
}

#!/bin/bash
# =============================================================================
# colmap_to_ncore.sh: converts a COLMAP model (undistorted PINHOLE) of a monocular video to NCore, the step before
#   NuRec training (docs/components.md). NCORE_CONVERTER=repo (the default) uses scripts/ncore_write.py; nvidia uses
#   the converter of NVIDIA/ncore (Apache 2.0), and you must fix the pose graph of step 3 by hand.
# Usage: [IMAGES_DIR=...] [NCORE_CONVERTER=repo|nvidia] colmap_to_ncore.sh <COLMAP_DIR> <OUT_DIR> [SSEG_DIR]
# =============================================================================
set -euo pipefail
COLMAP_DIR="${1:?path to colmap sparse dir}"
OUT_DIR="${2:?output ncore dir}"
SSEG_DIR="${3:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
NCORE_CONVERTER="${NCORE_CONVERTER:-repo}"
# the pins: /opt/pins.env on the desktop, else the copy in BUCKET (docs/pinned-dependencies.md)
PINS_ENV="${PAI_PINS_ENV:-/opt/pins.env}"
if [ -f "$PINS_ENV" ]; then
  [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] || { echo "FAIL: $PINS_ENV is incomplete (pai desktop refresh)" >&2; exit 1; }
  set -a; . "$PINS_ENV"; set +a
elif [ -n "${BUCKET:-}" ]; then
  PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
    && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
  rm -f "$PINS_ENV"
else
  echo "FAIL: no pins.env: run on the desktop (pai desktop refresh) or set BUCKET" >&2; exit 1
fi
# the step 3 patch spec is for this commit
NCORE_REF="${NCORE_REF:-$PIN_NCORE_REF}"
IMAGES_DIR="${IMAGES_DIR:-$(dirname "$COLMAP_DIR")/images}"
case "$NCORE_CONVERTER" in repo|nvidia) ;; *) echo "FAIL: NCORE_CONVERTER='$NCORE_CONVERTER' (repo or nvidia)"; exit 1 ;; esac

echo "=== step 1: bin -> txt + cleanup ==="
# The .bin files can be directly in sparse/. bin2txt deletes pycolmap's frames.txt/rigs.txt (their real times conflict
# with the synthetic timestamps), and stops when the .txt IDs differ from the .bin (an image without 2D points writes a
# blank line). PIN_COLMAP_PIP is the latest at NCORE_REF.
read -ra COLMAP_PINS <<< "$PIN_COLMAP_PIP"
pip install -q "${COLMAP_PINS[@]}"
python3 "$HERE/ncore_prep.py" bin2txt --colmap-dir "$COLMAP_DIR"

# =============================================================================
# steps 2-3: frames, intrinsics and the pose graph (a wrong graph fails training). The topology:
#   required  rig->world    : a dynamic edge (a pose per frame)
#   required  camera->rig   : a static identity edge (monocular: rig = camera). T_sensor_rig reads the pose from it.
#   forbidden camera->world : the pose graph is a tree.
#   A static pose is float32 (the export takes torch.float32).
# With NCORE_CONVERTER=nvidia, add these edges to its pose writer in tools/data_converter/colmap/ by hand (about 10
# lines): its line numbers change with each version.
# =============================================================================
if [ "$NCORE_CONVERTER" = repo ]; then
  echo "=== steps 2-3: the repo's writer (scripts/ncore_write.py): frames, intrinsics and the pose graph ==="
  [ -d "$IMAGES_DIR" ] || { echo "FAIL: IMAGES_DIR='$IMAGES_DIR' is not a directory (the undistorted images)"; exit 1; }
  # The same pins as scripts/run_annotation.sh. nvidia-ncore needs torch, but it only writes, so the CPU wheel is enough
  PYTHON_VERSION=3.12
  read -ra NCORE_PINS <<< "$PIN_NCORE_VENV_PIP"
  read -ra TORCH_PINS <<< "$PIN_NCORE_TORCH_PIP"
  . "$HERE/fetch_verified.sh" && install_uv || { echo "FAIL: uv install (scripts/fetch_verified.sh)"; exit 1; }
  VENV="$(mktemp -d "${TMPDIR:-/tmp}/pai-ncore.XXXXXX")"
  trap 'rm -rf "$VENV"' EXIT
  uv venv --seed --python-preference only-managed --python "$PYTHON_VERSION" "$VENV/env" >/dev/null
  "$VENV/env/bin/python" -m pip install -q "${TORCH_PINS[@]}" --index-url "$PIN_TORCH_CPU_INDEX_URL"
  printf '%s\n' "${TORCH_PINS[@]}" "${NCORE_PINS[@]}" > "$VENV/constraints.txt"
  "$VENV/env/bin/python" -m pip install -q -c "$VENV/constraints.txt" "${NCORE_PINS[@]}"
  "$VENV/env/bin/python" -I "$HERE/ncore_prep.py" ncore --colmap-dir "$COLMAP_DIR" --images-dir "$IMAGES_DIR" \
    --out "$OUT_DIR"
else
  echo "=== step 2: official converter (NVIDIA/ncore) ==="
  # A root run through SSM has no $HOME, and bazel fails: on EC2, run it with `systemd-run --uid=ubuntu`.
  [[ "$NCORE_REF" =~ ^[0-9a-f]{40}$ ]] || [ "${ALLOW_UNPINNED:-0}" = 1 ] \
    || { echo "FAIL: NCORE_REF='$NCORE_REF' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)"; exit 1; }
  [ -d ncore ] || git clone -q https://github.com/nvidia/ncore.git
  # by name, so that a shallow clone works too
  git -C ncore fetch -q origin "$NCORE_REF" 2>/dev/null || git -C ncore fetch -q --unshallow origin 2>/dev/null || git -C ncore fetch -q origin 2>/dev/null || true
  git -C ncore checkout -q "$NCORE_REF" || { echo "FAIL: cannot check out NVIDIA/ncore $NCORE_REF"; exit 1; }
  cd ncore
  bazel run //tools/data_converter/colmap:convert -- \
    --colmap-dir "$COLMAP_DIR" \
    --output-dir "$OUT_DIR" \
    --format colmap-v4
  cd ..
  echo "=== step 3: pose graph patch — see spec above (manual, ~10 lines) ==="
fi

echo "=== step 4: fused PLY (segment_id attached) ==="
# The lidarfree config requires fusion/fused_004.ply, of static classes only (no dynamic class, no traffic light).
# Without SSEG_DIR every point gets the road label.
mkdir -p "$OUT_DIR/fusion"
python3 "$HERE/ncore_prep.py" makeply --colmap-dir "$COLMAP_DIR" \
  --out "$OUT_DIR/fusion/fused_004.ply" ${SSEG_DIR:+--sseg-dir "$SSEG_DIR"}

echo "=== step 5: smoke check ==="
# With NCORE_CONVERTER=nvidia, check by hand that each image in undist/images has the COLMAP model's resolution (the
# default writer refuses one that differs).
ls -la "$OUT_DIR"
find "$OUT_DIR" -name "*.itar" -size -32k -exec echo "WARNING: suspicious tiny itar: {}" \;
echo "next: aws s3 sync --delete $OUT_DIR/ s3://<artifacts-bucket>/datasets/<folder>/ (operator credentials), then plan: pai launch nurec --dataset-s3 s3://<artifacts-bucket>/datasets/<folder>/ --lidar none"

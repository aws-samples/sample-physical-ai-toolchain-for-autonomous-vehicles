#!/bin/bash
# frames.sh: an autolabel run or NCore clip -> frames (scripts/annotation/extract_frames.py). pai-fiftyone load and
# pai-mcap source it, so both get the same frames and rules.
#   frames_extract <ref> <root> sets FRAMES_DIR=<root>/<name> (its old content is removed) and FRAMES_NAME.
#   env: CAMERAS FRAME_STEP MAX_FRAMES MIN_SCORE NO_LIDAR=1 NAME HF_REVISION
# The caller sets WORK, REPO, BUCKET and die.
HF_DATASET=nvidia/PhysicalAI-Autonomous-Vehicles-NCore
# shellcheck disable=SC1091
. "${PAI_DESKTOP_LIB:-${BASH_SOURCE[0]%/*}/../lib.sh}" && desktop_pins_load || return 1
# A bare clip UUID uses the runners' pinned commit: a branch moves.
HF_DATASET_COMMIT="$PIN_HF_DATASET_REV"
HF_HUB_VERSION="$PIN_HF_HUB_VERSION"
RUN_RE='^[A-Za-z0-9._-]{1,128}$'
CLIP_RE='^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'

nc_py() { pai-install ncore >/dev/null || die "pai-install ncore failed"; echo "$HOME/venvs/ncore/bin/python"; }

# The runners' code from S3, else the clone.
code_dir() {   # <sub> <file in it>
  local d="$WORK/code/$1"
  mkdir -p "$d"
  if [ -n "$BUCKET" ] && aws s3 cp "s3://$BUCKET/code/scripts/$1/" "$d/" --recursive --quiet 2>/dev/null \
     && [ -f "$d/$2" ]; then echo "$d"; return 0; fi
  [ -f "$REPO/scripts/$1/$2" ] && { echo "$REPO/scripts/$1"; return 0; }
  die "cannot read s3://$BUCKET/code/scripts/$1/ (redeploy PhysicalAiAutoBase) and no checkout at $REPO"
}

# The token is read in a subshell, so it does not stay in this shell.
fetch_clip() {   # <clip-uuid> <revision> <cameras> <lidar-id>
  local snap
  echo "downloading clip $1 ($HF_DATASET@$2, cameras $3, lidar $4) …" >&2
  # shellcheck disable=SC1091
  snap=$( { . /opt/hf_token.sh && hf_token_export; } || exit 3
    uvx --with "huggingface_hub[hf_xet]==$HF_HUB_VERSION" python -c '
import sys
from huggingface_hub import snapshot_download
repo, cid, rev, cams, lid = sys.argv[1:6]
pats = [f"clips/{cid}/pai_{cid}.json", f"clips/{cid}/pai_{cid}.ncore4.zarr.itar", f"clips/{cid}/pai_{cid}.ncore4-{lid}.zarr.itar"]
pats += ([f"clips/{cid}/pai_{cid}.ncore4-camera_*.zarr.itar"] if cams == "all"
         else [f"clips/{cid}/pai_{cid}.ncore4-{c}.zarr.itar" for c in cams.split(",")])
print(snapshot_download(repo_id=repo, repo_type="dataset", revision=rev, allow_patterns=pats))
' "$HF_DATASET" "$1" "$2" "$3" "$4" | tail -1)
  [ $? != 3 ] || die "no Hugging Face token (see above; needed for the gated $HF_DATASET)"
  [ -f "$snap/clips/$1/pai_$1.json" ] \
    || die "clip download failed (a 403 = accept the NVIDIA AV Dataset License on huggingface.co/datasets/$HF_DATASET)"
  echo "$snap/clips/$1/pai_$1.json"
}

sequence_uri_ok() {   # <s3 uri>
  [[ "$1" != *..* ]] && [[ "$1" == "s3://$BUCKET/datasets/"* || "$1" == "s3://$BUCKET/ncore/source="* ]]
}

frames_extract() {   # <ref> <root>
  local ref="${1:?usage: <autolabel run ID | clip UUID | pai_<clip>.json | s3://…/datasets/…/>}" root="${2:?frames root}"
  local cams="${CAMERAS:-all}" run="" meta="" clip="" rev="$HF_DATASET_COMMIT" lidar="lidar_top_360fov" name="" rdir=""
  [[ "$cams" =~ ^(all|[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*)$ ]] || die "CAMERAS must be all or camera IDs separated by commas"
  mkdir -p "$WORK"
  local seq_s3=""   # the label set's source
  if [[ "$ref" =~ $CLIP_RE ]]; then
    clip="$ref"; name="pai-clip-$ref"
  elif [[ "$ref" == *.json ]] && [ -f "$ref" ]; then
    meta="$ref"; name="pai-clip-$(basename "$ref" .json)"
  elif [[ "$ref" == s3://* ]]; then
    sequence_uri_ok "$ref" || die "S3 sequences must be under s3://$BUCKET/datasets/ or s3://$BUCKET/ncore/source=<source>/"
    local d="$WORK/sequences/$(echo "${ref#s3://$BUCKET/}" | tr -c 'A-Za-z0-9._-\n' '_')"
    mkdir -p "$d" && aws s3 sync "${ref%/}/" "$d/" --only-show-errors || die "cannot download $ref"
    meta=$(ls -1 "$d"/*.json 2>/dev/null); [ "$(echo "$meta" | grep -c .)" = 1 ] || die "expected one sequence .json in $ref"
    name="pai-clip-$(basename "$meta" .json)"; seq_s3="${ref%/}/"
  else
    [[ "$ref" =~ $RUN_RE ]] || die "not a run ID, clip UUID, .json or s3:// sequence: $ref"
    run="$ref"; name="pai-autolabel-$run"; rdir="$WORK/runs/autolabel/$run"
    mkdir -p "$rdir"
    local mnt="" f
    mnt=$(pai_run_mounted autolabel "$run") || mnt=""
    for f in manifest.json cuboids.json detections.jsonl; do
      if [ -n "$mnt" ] && [ -f "$mnt/$f" ]; then cp "$mnt/$f" "$rdir/$f"
      else pai_run_paths && pai_run_file artifacts autolabel "$run" "$BUCKET" "$f" "$rdir/$f" >/dev/null \
        || die "no $f in the autolabel run $run (s3://$BUCKET/runs/stage=autolabel/…)"; fi
    done
    # The GPU run role can write manifest.json: one word per field, so the tab-separated fields cannot shift.
    local t c u m l
    IFS=$'\t' read -r t c u m l < <(python3 -I - "$rdir/manifest.json" <<'PY'
import json, re, sys
i = (json.load(open(sys.argv[1])).get("input") or {})
v = [i.get(k) or "-" for k in ("type", "clip_id", "uri", "resolved_commit", "lidar_id")]
if not all(isinstance(x, str) and re.fullmatch(r"[^\s\x00-\x1f\x7f]{1,1024}", x) for x in v):
    sys.exit("manifest.json input: type, clip_id, uri, resolved_commit and lidar_id must each be one word")
print("\t".join(v))
PY
) && [ -n "$l" ] || die "cannot read the run's manifest.json (above)"
    [ "$t" = points ] && die "run $run used POINTS_S3 (no cameras / NCore clip): load the point clouds another way"
    # lidar_id goes into HF's allow_patterns and --lidar-id.
    if [ "$l" != - ]; then
      [[ "$l" =~ ^[A-Za-z0-9_.-]{1,128}$ ]] || die "the run's manifest.json lidar_id is not a sensor ID (letters, digits, '_', '.', '-')"
      lidar=$l
    fi
    # The same rules as for operator input. A clip passes only with the commit it was fetched at.
    if [ "$c" != - ]; then
      [[ "$c" =~ $CLIP_RE ]] || die "the run's manifest.json names no PhysicalAI-AV clip UUID"
      [[ "$m" =~ ^[0-9a-f]{40}$ ]] || [ -n "${HF_REVISION:-}" ] \
        || die "the run's manifest.json has no 40-hex resolved_commit (set HF_REVISION=<commit>)"
      clip=$c; rev=$m
    elif [ "$u" != - ]; then
      sequence_uri_ok "$u" || die "the run's sequence is not under s3://$BUCKET/datasets/ or s3://$BUCKET/ncore/source=<source>/"
      local d="$WORK/sequences/run-$run"
      mkdir -p "$d" && aws s3 sync "${u%/}/" "$d/" --only-show-errors || die "cannot download $u"
      meta=$(ls -1 "$d"/*.json 2>/dev/null); [ "$(echo "$meta" | grep -c .)" = 1 ] || die "expected one sequence .json in $u"
      seq_s3="${u%/}/"
    else die "no input clip in the run's manifest.json"; fi
  fi
  if [ -n "$clip" ]; then meta=$(fetch_clip "$clip" "${HF_REVISION:-$rev}" "$cams" "$lidar") || exit 1; fi
  [ -f "$meta" ] || die "no sequence meta JSON ($meta)"
  name="${NAME:-$name}"
  [[ "$name" =~ ^[A-Za-z0-9._-]+$ ]] || die "NAME may only contain letters, digits, '.', '_', '-'"
  local out="$root/$name" code py
  code=$(code_dir annotation extract_frames.py) || exit 1
  py=$(nc_py) || exit 1
  rm -rf "$out"; mkdir -p "$out"
  local args=(--meta "$meta" --out "$out" --cameras "$cams" --lidar-id "$lidar" --frame-step "${FRAME_STEP:-1}"
              --min-score "${MIN_SCORE:-0}")
  [ -n "$rdir" ] && args+=(--run-dir "$rdir")
  [ -n "${MAX_FRAMES:-}" ] && args+=(--max-frames "$MAX_FRAMES")
  [ "${NO_LIDAR:-0}" = 1 ] && args+=(--no-lidar)
  echo "extracting frames + projecting boxes → $out" >&2
  "$py" "$code/extract_frames.py" "${args[@]}" || die "extract_frames.py failed"
  # The label set names hf_commit, the snapshot of the clip.
  python3 -I -c 'import json, re, sys
m = re.search(r"/snapshots/([0-9a-f]{40})/clips/", sys.argv[4]) if sys.argv[2] else None
print(json.dumps({"autolabel_run": sys.argv[1] or None, "clip_id": sys.argv[2] or None, "revision": sys.argv[3],
                  "hf_commit": m.group(1) if m else None, "sequence_s3": sys.argv[6] or None, "meta": sys.argv[4],
                  "bucket": sys.argv[5]}))' "$run" "$clip" "${HF_REVISION:-$rev}" "$meta" "$BUCKET" "$seq_s3" > "$out/info.json"
  # shellcheck disable=SC2034   # the caller reads them
  FRAMES_DIR="$out" FRAMES_NAME="$name"
}

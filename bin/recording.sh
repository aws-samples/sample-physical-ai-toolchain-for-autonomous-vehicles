#!/bin/bash
# =============================================================================
# recording.sh — the copy of the NCore sequences of a transfer run; usually through the CLI
#
#   TRANSFER_RUN=<transfer run> [PRESET=<preset>] [REGION=<GPU region>] bin/recording.sh sync-ncore
#     (a launch transfer --ncore-out or launch cosmos3-transfer run)
#
# sync-ncore copies each PASS sequence to datasets/ncore/<seq>/<run>/ of the same bucket, with the operator's
#   credentials, and prints the launch nurec variables. DRY_RUN=1 copies nothing.
# =============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
. "$REPO_DIR/bin/lib/contract.sh"
. "$REPO_DIR/bin/lib/cli.sh"
CLI=$(pai_cli)

die() { echo "ERROR: $*" >&2; exit 2; }
dry_run() { [ "${DRY_RUN:-0}" = 1 ]; }
# aws s3 cp arguments: the last two are the source and the destination
s3_copy() {
  if dry_run; then echo "would copy: ${*: -2:1} -> ${*: -1}"; return; fi
  aws s3 cp --only-show-errors "$@"
}
PY="${PYTHON:-python3}"
TRANSFER_NCORE_PY="$REPO_DIR/scripts/transfer_ncore/ncore_from_mp4.py"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/pai-recording.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

sync_ncore() {
  [ -n "${TRANSFER_RUN:-}" ] || die "TRANSFER_RUN=<the RUN_ID of a transfer run with NCORE_OUT=1> is required (the NCore run of your recording: $CLI data ncore-export)"
  sync_transfer_ncore
}

# A run ID names one run, so only one folder exists. The GPU runners trust datasets/, and only the operator writes it.
sync_transfer_ncore() {
  local TR="$TRANSFER_RUN" P="${PRESET:-}" key rest preset stem dest dests="" n=0 first shift_us dir d pfx=""
  # The same rules as RUN_ID_RE in stages.py and the preset names of transfer_spec.py
  [[ "$TR" =~ ^[A-Za-z0-9_-]{1,80}$ ]] || die "TRANSFER_RUN=<the RUN_ID of the transfer run> (got '$TR')"
  [ -z "$P" ] || [[ "$P" =~ ^[a-z0-9_]{1,64}$ ]] || die "PRESET=<one preset of that run> (got '$P')"
  REGION=$(pai_region)
  DST=$(PAI_REGION="$REGION" pai_get artifacts bucket) \
    || { echo "ERROR: PhysicalAiAutoArtifacts not found${REGION:+ in $REGION}" >&2; exit 1; }
  # Only the checks.json files (sync-plan also checks the names)
  . "$REPO_DIR/scripts/run_paths.sh"
  for dir in transfer cosmos3; do
    for d in $(pai_run_dir artifacts "$dir" "$TR"); do
      FROM="s3://$DST/${d}ncore"
      aws s3 ls ${REGION:+--region "$REGION"} --recursive "$FROM/${P:+$P/}" > "$TMP/ls" 2>/dev/null || true
      awk '{print $4}' "$TMP/ls" | grep -E "^${d}ncore/[a-z0-9_]+/[A-Za-z0-9_][A-Za-z0-9_.-]*/checks\.json\$" \
        > "$TMP/checks" || true
      [ ! -s "$TMP/checks" ] || { pfx="${d}ncore/"; break 2; }
    done
  done
  [ -s "$TMP/checks" ] \
    || die "no ncore/${P:+$P/}<stem>/checks.json in a transfer or cosmos3 run folder of $TR in s3://$DST/: the run did not use NCORE_OUT=1 or has not finished, or TRANSFER_RUN / PRESET is wrong"
  while IFS= read -r key; do
    rest="${key#"$pfx"}"; preset="${rest%%/*}"; stem="${rest#*/}"; stem="${stem%/checks.json}"
    aws s3 cp --only-show-errors ${REGION:+--region "$REGION"} "s3://$DST/$key" "$TMP/transfer-checks.json" < /dev/null \
      || die "cannot read s3://$DST/$key"
    # PASS only, and only the files that checks.json lists
    if ! "$PY" -I "$TRANSFER_NCORE_PY" sync-plan --checks "$TMP/transfer-checks.json" --transfer-run "$TR" \
        --preset "$preset" --stem "$stem" --gpu-bucket "$DST" < /dev/null > "$TMP/plan" 2> "$TMP/plan.err"; then
      echo "not copied: $preset/$stem ($(tr '\n' ' ' < "$TMP/plan.err")): only a PASS sequence is copied; inspect $FROM/$preset/$stem/" >&2
      continue
    fi
    dest=$(sed -n 's/^DATASET_S3=//p' "$TMP/plan")
    case " $dests " in *" $dest "*) die "two sequences of $TR would go to $dest" ;; esac
    dests="$dests $dest"
    while read -r op f; do
      [ "$op" = copy ] || continue
      s3_copy ${REGION:+--region "$REGION"} "$FROM/$preset/$stem/$f" "$dest$f"
    done < "$TMP/plan"
    n=$((n + 1))
    if dry_run; then
      echo "dry run: would copy $(grep -c '^copy ' "$TMP/plan") files: $FROM/$preset/$stem/ -> $dest"
      continue
    fi
    echo "copied $(grep -c '^copy ' "$TMP/plan") files: $FROM/$preset/$stem/ -> $dest"
    grep -E '^(DATASET_S3|CAMERAS|LIDAR)=' "$TMP/plan"
    first=$(sed -n 's/^FIRST_RIG_POSE_US=//p' "$TMP/plan"); shift_us=$(sed -n 's/^SHIFT_US=//p' "$TMP/plan")
    echo "note: the world frame is the source sequence's, so its maps (SCENE_MAP) and labels still line up; alpasim's START_OFFSET_US counts from this sequence's first rig pose (t=$first us), $shift_us us after the source's: an offset picked on the source scene becomes START_OFFSET_US minus $shift_us"
  done < "$TMP/checks"
  [ "$n" -gt 0 ] || die "nothing copied: no PASS sequence under $FROM/ (reasons above)"
  if dry_run; then echo "dry run: nothing copied"; return; fi
  echo "next: $CLI launch nurec --dataset-s3 … --cameras … --lidar none (values above); AlpaSim adds a flat ground to a camera-only scene (--ground auto, docs/nurec-alpasim-extras.md §15)"
}

case "${1:-}" in
  sync-ncore) sync_ncore ;;
  *) die "usage: TRANSFER_RUN=<run> [PRESET=<p>] $0 sync-ncore" ;;
esac

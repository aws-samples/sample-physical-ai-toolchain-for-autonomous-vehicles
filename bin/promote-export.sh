#!/bin/bash
# =============================================================================
# promote-export.sh — promotes an Alpamayo export build (launch alpamayo-export --write-plugin) to an AlpaSim
#   driver (data promote-export; usually called through the CLI)
#
#   RUN=<run> [REGION=<GPU region>] [DRY_RUN=1] bin/promote-export.sh
#
# It copies the build to models/alpasim/alpamayo-edge/<run>/ of the same bucket with the operator's credentials: no
# role writes models/alpasim/. It never overwrites a promoted build. engines/sm120/ and runtime/ are checked by keys,
# sizes and SHA256SUMS only (tens of GB): alpamayo_edge checks every file at use against the wheel's export.json.
# =============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
. "$REPO_DIR/bin/lib/contract.sh"
. "$REPO_DIR/bin/lib/cli.sh"
CLI=$(pai_cli)

die() { echo "ERROR: $*" >&2; exit 2; }
dry_run() { [ "${DRY_RUN:-0}" = 1 ]; }
copy() {
  if dry_run; then echo "would run: aws $*"; return; fi
  echo "+ aws $*"
  aws "$@"
}
PY="${PYTHON:-python3}"
EXC="$REPO_DIR/scripts/alpamayo_export/export_check.py"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/pai-promote.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

RUN="${RUN:-}"
# As PROMOTE_RUN_ID of export_check.py, before any AWS call
[[ "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] \
  || die "RUN=<the RUN_ID of a launch alpamayo-export --write-plugin run> (got '$RUN')"
REGION=$(pai_region)
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"
BUCKET=$(pai_get artifacts bucket) \
  || { echo "ERROR: PhysicalAiAutoBase not found${REGION:+ in $REGION}" >&2; exit 1; }
# Also a folder with no object: the decision names the missing summary.json
. "$REPO_DIR/scripts/run_paths.sh"
SRC_DIR=$(pai_run_dir artifacts alpamayo-export "$RUN") || die "RUN=$RUN names no run (above)"
SRC_KEY="${SRC_DIR%/}"
DEST_KEY="models/alpasim/alpamayo-edge/$RUN"

# The decision reports a missing summary.json or export.json
for f in summary.json export.json; do
  aws s3 cp --only-show-errors "s3://$BUCKET/$SRC_KEY/$f" "$TMP/$f" 2>/dev/null || rm -f "$TMP/$f"
done
first=$(aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "$DEST_KEY/" --max-items 1 --query 'Contents[0].Key' \
  --output text) || die "cannot list s3://$BUCKET/$DEST_KEY/ (nothing was copied)"
existing=1
[ -n "$first" ] && [ "$first" != None ] || existing=0
"$PY" -I "$EXC" promote-plan --summary "$TMP/summary.json" --export "$TMP/export.json" --run-id "$RUN" \
  --bucket "$BUCKET" --folder "$SRC_DIR" --existing "$existing" > "$TMP/plan" \
  || die "refused (reasons above; nothing was copied): $CLI runs show alpamayo-export/$RUN"
val() { sed -n "s/^$1=//p" "$TMP/plan"; }
SOURCE=$(val SOURCE) DEST=$(val DEST) WHEEL=$(val WHEEL) WHEEL_SHA256=$(val WHEEL_SHA256)
ENGINES_SHA256=$(val ENGINES_SHA256) RUNTIME_SHA256=$(val RUNTIME_SHA256)

echo "promote: $SOURCE/ -> $DEST/"
echo "wheel: plugin/$WHEEL sha256 $WHEEL_SHA256"
echo "trees: engines/sm120/ sha256 $ENGINES_SHA256, runtime/ sha256 $RUNTIME_SHA256 (of their SHA256SUMS, export.json trees)"
echo "review first: $(val ACCURACY) (confidential: read it in the artifacts bucket, do not copy it out)"
echo "writes models/alpasim/ with your credentials: no role writes there"
copy s3 cp "$SOURCE/plugin/$WHEEL" "$DEST/$WHEEL" --checksum-algorithm SHA256 --only-show-errors
copy s3 sync "$SOURCE/engines/sm120/" "$DEST/engines/sm120/" --only-show-errors
copy s3 sync "$SOURCE/runtime/" "$DEST/runtime/" --only-show-errors
if dry_run; then
  echo "then checks: the copied wheel's sha256 against summary.json; engines/sm120/ and runtime/ key names and sizes against the source, their SHA256SUMS against export.json trees"
  echo "dry run: nothing copied"
  exit 0
fi

bad() { die "$* — do not use $DEST/: remove it with your credentials (aws s3 rm --recursive $DEST/) and promote again"; }
# The same value as --driver-plugin-sha256 of launch alpasim
aws s3 cp --only-show-errors "$DEST/$WHEEL" "$TMP/$WHEEL" || bad "cannot read the copied $WHEEL"
got=$("$PY" -I -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$TMP/$WHEEL")
[ "$got" = "$WHEEL_SHA256" ] || bad "the copied $WHEEL has sha256 $got, not summary.json's $WHEEL_SHA256"
echo "checked: $WHEEL sha256 $got"
for tree in engines/sm120 runtime; do
  want=$([ "$tree" = runtime ] && echo "$RUNTIME_SHA256" || echo "$ENGINES_SHA256")
  for side in "$SRC_KEY" "$DEST_KEY"; do
    aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "$side/$tree/" --query 'Contents[].[Key,Size]' --output text \
      > "$TMP/${side%%/*}.ls" || bad "cannot list s3://$BUCKET/$side/$tree/"
  done
  aws s3 cp --only-show-errors "$DEST/$tree/SHA256SUMS" "$TMP/SHA256SUMS" 2>/dev/null || rm -f "$TMP/SHA256SUMS"
  "$PY" -I "$EXC" promote-check --name "$tree" --source "$TMP/runs.ls" --source-prefix "$SRC_KEY/$tree/" \
    --dest "$TMP/models.ls" --dest-prefix "$DEST_KEY/$tree/" --sums "$TMP/SHA256SUMS" --digest "$want" \
    || bad "the copy of $tree/ differs (above)"
done
echo "promoted: $DEST/ (file contents are checked at use: alpamayo_edge checks every file of engines/sm120/ and runtime/ against the wheel's export.json before its loop starts)"
echo "next: $CLI $(val LAUNCH) --region $REGION"
echo "  $(val SCENES)"

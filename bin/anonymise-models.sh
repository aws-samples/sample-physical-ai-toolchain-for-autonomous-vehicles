#!/bin/bash
# =============================================================================
# anonymise-models.sh — gets the EgoBlur Gen2 models and self-test images ready, and puts them in the data lake.
#
#   DIR=<folder> bin/anonymise-models.sh stage               # data anonymise-stage
#   DIR=<folder> [DRY_RUN=1] bin/anonymise-models.sh upload  # data anonymise-upload (REGION = the data lake's region)
#
# stage uses no AWS. A model that differs from its pin and has no override stops it: Meta changed the file, or the
# download is bad. upload makes the same checks, then copies with the operator's credentials. The names, pins and fix
# steps are in bin/lib/anonymise_setup.py.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
. bin/lib/cli.sh
die() { echo "ERROR: $*" >&2; exit 2; }
HELP=bin/lib/anonymise_setup.py
FORM=https://www.projectaria.com/tools/egoblur/

DIR="${DIR:-}"
[ -n "$DIR" ] || die "set DIR=<folder with face.jit and lp.jit> (download the Gen 2 models from $FORM)"
[ -d "$DIR" ] || die "DIR=$DIR is not a folder"
command -v shasum >/dev/null 2>&1 || die "shasum not found (it ships with macOS and perl)"
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }

# Only stage downloads a missing self-test image.
check() {   # <fetch 0|1>
  local f name want url
  for f in face.jit lp.jit; do
    [ -f "$DIR/$f" ] || die "$DIR/$f missing: download the Gen 2 face and licence-plate models from $FORM (the links appear after you submit your email) and rename them face.jit and lp.jit"
  done
  while IFS=$'\t' read -r name want url; do
    if [ ! -f "$DIR/$name" ]; then
      [ "$1" = 1 ] || die "$DIR/$name missing: run $(pai_cli) data anonymise-stage --dir $DIR first"
      curl -fsSLo "$DIR/$name" "$url" || die "could not download $url"
    fi
    [ "$(sha "$DIR/$name")" = "$want" ] || die "$DIR/$name: its sha256 is not the one pinned in pins/pins.toml (ANON_SELFTEST_FACE_SHA256 / ANON_SELFTEST_LP_SHA256)"
    echo "ok    $name (pinned sha256)"
  done < <("${PYTHON:-python3}" -I "$HELP" selftest)
  FACE=$(sha "$DIR/face.jit"); LP=$(sha "$DIR/lp.jit")
  LINES=$("${PYTHON:-python3}" -I "$HELP" context "$FACE" "$LP") \
    || die "face.jit / lp.jit do not match (above): the anonymise job refuses a model whose sha256 differs"
  echo "ok    face.jit $FACE"
  echo "ok    lp.jit   $LP"
  echo
  echo "pai.toml (next to the other settings):"
  printf '%s\n' "$LINES" | sed 's/^/  /'
}

case "${1:-}" in
  stage)
    check 1
    echo
    echo "next: put that line into pai.toml, then $(pai_cli) data anonymise-upload --dir $DIR"
    ;;
  upload)
    check 0
    . bin/lib/contract.sh
    AWS_REGION=$(pai_region); export AWS_REGION
    [ -n "$AWS_REGION" ] || die "set SRC_REGION (the data lake's region)"
    LAKE=$(pai_get datalake bucket) \
      || die "$(pai_lake_missing "$AWS_REGION")"
    PREFIX=$("${PYTHON:-python3}" -I "$HELP" prefix)
    echo
    for f in $("${PYTHON:-python3}" -I "$HELP" files); do
      if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "[dry-run] aws s3 cp $DIR/$f s3://<data lake>/$PREFIX$f --region $AWS_REGION"
      else
        aws s3 cp --only-show-errors "$DIR/$f" "s3://$LAKE/$PREFIX$f" --region "$AWS_REGION" \
          || die "upload of $f failed"
        echo "uploaded $f"
      fi
    done
    [ "${DRY_RUN:-0}" = 1 ] && { echo "[dry-run] nothing was uploaded"; exit 0; }
    "${PYTHON:-python3}" -I "$HELP" next "$AWS_REGION"
    ;;
  *) die "usage: DIR=<folder> $0 stage | DIR=<folder> [DRY_RUN=1] $0 upload" ;;
esac

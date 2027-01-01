#!/bin/bash
# =============================================================================
# bootstrap-secrets.sh — stores the HF token and the NGC API key in each region (you can run it again)
#
#   secrets set [hf|ngc|all] --region us-east-2 [--overwrite] [--yes]
#   REGIONS="us-east-1 us-east-2" bin/bootstrap-secrets.sh          # one input for many regions
#   SRC_REGION=us-east-1 bin/bootstrap-secrets.sh hf                # the data-lake region of LakeHfToken
#   bin/bootstrap-secrets.sh hf < token.txt                         # not interactive: one value per stdin line
#
#   hf : HfToken of PhysicalAiAutoBase in each region of REGIONS, then LakeHfToken of PhysicalAiAutoLakeCacheFill in
#        SRC_REGION (skipped with one line where that stack is not deployed; HfToken is still written).
#   ngc: NgcApiKey of PhysicalAiAutoBase (docs/deploy-and-run.md).
#
# Values come only from a hidden prompt or stdin (for all: HF on line 1, NGC on line 2; an empty line skips one), and
# go to the AWS CLI and scripts/hf_access.py on stdin: never to argv (ps shows it), the environment or a file. It
# prints only names and versions.
#   - HF: whoami checks the token and prints its HF account. It
#     also checks the licence of each gated repository the same way as preflight (scripts/hf_access.py, a file at
#     the pinned revision), and warns if a licence is not accepted (a fine-grained token cannot read gated
#     repositories by default). SKIP_HF_CHECK=1 skips this.
# DRY_RUN=1 (the plan) reads no value and writes nothing: it prints each target's region and whether a value exists.
#
# Exit codes: 0 success / 1 usage error / 2 HF token invalid / 3 a value exists (OVERWRITE=1 needed) / 4 AWS error
# =============================================================================
set -uo pipefail
. "$(dirname "$0")/lib/contract.sh"
. "$(dirname "$0")/lib/cli.sh"

WHAT="${1:-${WHAT:-all}}"
case "$WHAT" in hf|ngc|all) ;; *) echo "usage: bootstrap-secrets.sh [hf|ngc|all]" >&2; exit 1 ;; esac
die() { local rc="$1"; shift; echo "ERROR: $*" >&2; exit "$rc"; }   # <exit code> <message>
REGIONS="${REGIONS:-$(pai_region)}"
[ -n "$REGIONS" ] || die 1 "set REGION or REGIONS"
SRC="${SRC_REGION:-$(pai_region)}"
case "$WHAT" in hf|all) [ -n "$SRC" ] || die 1 "set SRC_REGION (the data-lake region of LakeHfToken) or REGION" ;; esac
DRY="${DRY_RUN:-0}"
TAG=""; [ "$DRY" = 1 ] && TAG="[dry-run] "

command -v python3 >/dev/null || die 1 "python3 is required (builds the request JSON from stdin)"

# --- 1. Input -----------------------------------------------------------------
read_secret() {   # $1 = prompt. The result goes to REPLY_SECRET.
  REPLY_SECRET=""
  if [ -t 0 ]; then
    IFS= read -r -s -p "$1 (empty to skip): " REPLY_SECRET; echo >&2
  else
    IFS= read -r REPLY_SECRET || true
  fi
  REPLY_SECRET="${REPLY_SECRET//$'\r'/}"
  REPLY_SECRET="${REPLY_SECRET#"${REPLY_SECRET%%[![:space:]]*}"}"   # strip leading and trailing white space
  REPLY_SECRET="${REPLY_SECRET%"${REPLY_SECRET##*[![:space:]]}"}"
}
HF=""; NGC=""
if [ "$DRY" = 1 ]; then
  # Plan: a marker in place of each value (the check phase uses no value).
  case "$WHAT" in hf|all) HF=- ;; esac
  case "$WHAT" in ngc|all) NGC=- ;; esac
else
  case "$WHAT" in hf|all) read_secret "Hugging Face token"; HF="$REPLY_SECRET" ;; esac  # pragma: allowlist secret  a prompt; the value comes from stdin
  case "$WHAT" in ngc|all) read_secret "NGC API key"; NGC="$REPLY_SECRET" ;; esac  # pragma: allowlist secret  a prompt; the value comes from stdin
  [ -n "$HF$NGC" ] || die 1 "nothing to write (all values empty)"
  case "$HF$NGC" in *[[:space:]]*) die 1 "values must not contain whitespace" ;; esac
  # Stops a line shift (for example an empty first line) from writing the HF token into the NGC secret.
  [[ "$NGC" != hf_* ]] || die 1 "the NGC key looks like a Hugging Face token (hf_…); check the input order (HF first, then NGC)"
  # The runner (scripts/hf_token.sh) treats a value without the hf_ prefix as the CDK placeholder and ignores it.
  [ -z "$HF" ] || [[ "$HF" == hf_* ]] || die 1 "the Hugging Face token does not start with hf_"
fi

# --- 2. HF token check (no network gives only a warning) -------------------------
# Output: "<PASS|FAIL|WARN><TAB><message>". Exit code 2: the Hub refused the token (line 1 says why).
# Exit code 3: a licence is not accepted (the FAIL lines name it). The value is still written: the operator can
# accept a licence later.
if [ "$DRY" != 1 ] && [ -n "$HF" ] && [ "${SKIP_HF_CHECK:-0}" != 1 ]; then
  OUT=$(printf '%s' "$HF" | "${PYTHON:-python3}" -I "$(dirname "$0")/../scripts/hf_access.py" check); RC=$?
  [ "$RC" != 2 ] || die 2 "${OUT#*$'\t'}"
  while IFS=$'\t' read -r LEVEL MSG; do
    case "$LEVEL" in PASS) echo "hf: $MSG" ;; ?*) echo "WARN: $MSG" ;; esac
  done <<< "$OUT"
  case "$RC" in 0|3) ;; *) echo "WARN: could not check the Hugging Face token (scripts/hf_access.py exit $RC); continuing" ;; esac
fi

# --- 3. Write -----------------------------------------------------------------
# PHASE=check only checks for an existing value
put_secret() {   # <region> <secret-arn> <label> <value>
  local n v name="${2##*:secret:}"
  # A secret that CDK just created has one version (the generated value). Two or more: someone wrote a value.
  n=$(aws secretsmanager list-secret-version-ids --region "$1" --secret-id "$2" \
    --query 'length(Versions)' --output text 2>&1) || die 4 "$1: list-secret-version-ids failed: $n"
  if [ "$PHASE" = check ]; then
    if [ "$n" -gt 1 ] && [ "${OVERWRITE:-0}" != 1 ]; then
      [ "$DRY" = 1 ] && { echo "[dry-run] $1: $3 $name already has a value — a real run needs OVERWRITE=1"; return; }
      die 3 "$1: $3 $name already has a value (OVERWRITE=1 to replace)"
    fi
    echo "$TAG$1: would write $3 $name$([ "$n" -gt 1 ] && echo ", overwrite")"
    return
  fi
  v=$(printf '%s' "$4" \
    | aws secretsmanager put-secret-value --region "$1" --secret-id "$2" --secret-string file:///dev/stdin \
      --query VersionId --output text 2>&1) \
    || die 4 "$1: put-secret-value failed: ${v//"$4"/***}"
  echo "$1: $3 $name written (version $v)"
}
put_hf_secret() {   # $1 = region, $2 = value
  local arn
  arn=$(PAI_REGION="$1" pai_get base hf-secret-arn) \
    || die 4 "$1: no /pai-auto/base/hf-secret-arn (deploy PhysicalAiAutoBase first)"
  put_secret "$1" "$arn" "HF secret" "$2"
}
# The data-lake fill's build reads a secret of its own region. Only ParameterNotFound (no stack in SRC) skips it: any
# other error stops, so that a permission error never writes HfToken alone (docs/design/cache-fill.md D7).
LAKE_ARN=""
put_lake_hf_secret() {   # $1 = value
  if [ "$PHASE" = check ]; then
    local rc
    LAKE_ARN=$(PAI_REGION="$SRC" pai_find lake-cache-fill hf-secret-arn); rc=$?
    case "$rc" in
      0) ;;
      1) LAKE_ARN=""
         echo "$TAG$SRC: no LakeHfToken, PhysicalAiAutoLakeCacheFill is not deployed in $SRC — skipped. Deploy it with $(pai_cli) infra deploy PhysicalAiAutoLakeCacheFill --region $SRC, then run $(pai_cli) secrets set hf --overwrite --src-region $SRC; a data lake in another region: --src-region / SRC_REGION"
         return 0 ;;
      *) die 4 "$SRC: cannot read /pai-auto/lake-cache-fill/hf-secret-arn (the line above gives the AWS error)" ;;
    esac
  fi
  [ -z "$LAKE_ARN" ] || put_secret "$SRC" "$LAKE_ARN" "data-lake HF secret" "$1"
}
put_ngc_secret() {   # $1 = region, $2 = value
  local arn
  arn=$(PAI_REGION="$1" pai_get base ngc-secret-arn) \
    || die 4 "$1: no /pai-auto/base/ngc-secret-arn (deploy PhysicalAiAutoBase first)"
  put_secret "$1" "$arn" "NGC secret" "$2"
}

# Check every region and target first, then write: a stop in the middle never updates only some of them.
for PHASE in check write; do
  [ "$PHASE" = write ] && [ "$DRY" = 1 ] && break
  for R in $REGIONS; do
    [ -z "$HF" ] || put_hf_secret "$R" "$HF"
    [ -z "$NGC" ] || put_ngc_secret "$R" "$NGC"
  done
  [ -z "$HF" ] || put_lake_hf_secret "$HF"
done
HF=""; NGC=""; REPLY_SECRET=""
if [ "$DRY" = 1 ]; then echo "done (dry run, nothing written)"; else echo "done"; fi

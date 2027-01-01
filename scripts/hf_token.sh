#!/bin/bash
# =============================================================================
# hf_token.sh — read the Hugging Face token (the Secrets Manager secret HfToken of PhysicalAiAutoBase) and check the
# gated repository agreements before the GPU setup. Source this file.
#   The secret ARN comes only from the SSM contract /pai-auto/base/hf-secret-arn. The value must start with hf_, so the
#   CDK placeholder never goes to the Hub, and it never appears in output or argv. The export expands it, so a caller
#   must not turn on tracing (tests/test_hardening.py).
# =============================================================================

_hf_aws_code() {   # <file with the aws stderr> -> the AWS error code only, no values
  sed -n 's/.*An error occurred (\([A-Za-z]*\)).*/\1/p' "$1" | head -1
}

hf_token_export() {
  local arn code err
  err=$(mktemp) || return 1
  arn=$(aws ssm get-parameter --name /pai-auto/base/hf-secret-arn --query Parameter.Value --output text 2>"$err")
  if [ $? -ne 0 ] || [ -z "$arn" ] || [ "$arn" = None ]; then
    code=$(_hf_aws_code "$err"); rm -f "$err"
    echo "hf_token: cannot read /pai-auto/base/hf-secret-arn (${code:-no answer}): deploy PhysicalAiAutoBase in this region" >&2
    return 1
  fi
  if ! HF_TOKEN=$(aws secretsmanager get-secret-value --secret-id "$arn" --query SecretString --output text 2>"$err"); then
    code=$(_hf_aws_code "$err"); rm -f "$err"; unset HF_TOKEN
    case "$code" in AccessDenied*) code="$code: redeploy the stack of this role" ;; esac
    echo "hf_token: GetSecretValue on $arn failed (${code:-no answer})" >&2
    return 1
  fi
  rm -f "$err"
  if [[ "$HF_TOKEN" != hf_* ]]; then
    unset HF_TOKEN
    echo "hf_token: $arn holds no Hugging Face token (still the generated value?): run \`secrets set hf\`" >&2
    return 1
  fi
  export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
}

# Prints main's commit on the Hub (no token sent): 0 = <commit>, 1 = another, 2 = no answer after the retries
hf_main_is() {   # <repo> <commit>
  local main
  main=$(curl -fsS --retry 3 --retry-all-errors --max-time 30 "https://huggingface.co/api/models/$1/revision/main" 2>/dev/null \
    | python3 -I -c 'import json, sys; print(json.load(sys.stdin)["sha"])' 2>/dev/null) || main=""
  [[ "$main" =~ ^[0-9a-f]{40}$ ]] || return 2
  echo "$main"
  [ "$main" = "$2" ]
}

hf_main_pinned() {   # <repo> <commit> <pin name>
  local rc why fix="review the change, then move the pin (pai pins show $3)"
  HF_MAIN=$(hf_main_is "$1" "$2"); rc=$?
  case "$rc" in
    0) HF_MAIN_SOURCE=hf-main-at-start; return 0 ;;
    2) HF_MAIN_SOURCE=hf-main-unread why="main of $1 on the Hub is not readable, so it is not checked against $3 $2"
       fix="start the run again when huggingface.co answers" ;;
    *) HF_MAIN_SOURCE=hf-main-unpinned why="main of $1 on the Hub is $HF_MAIN, not $3 $2" ;;
  esac
  [ "${ALLOW_UNPINNED:-0}" != 1 ] || { echo "WARNING: $why (ALLOW_UNPINNED=1)"; return 0; }
  echo "FAIL: $why: $fix"
  return 1
}

# After the load, the commit in refs/main of the HF cache. loaded=1: the run made outputs, so it loaded the model. In a
# writable cache that runs share, refs/main is the newest load of any of them.
hf_loaded_pinned() {   # <repo> <commit> <pin name> [loaded]
  local ref="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--${1//\//--}/refs/main" why
  HF_LOADED=""
  if [ ! -s "$ref" ]; then
    [ "${4:-0}" = 1 ] || { echo "WARNING: the Hugging Face cache has no refs/main of $1: this run did not load it"; return 0; }
    why="the run made outputs, but the Hugging Face cache has no refs/main of $1, so its commit is not checked against $3 $2"
  else
    HF_LOADED=$(head -c 40 "$ref")
    [[ "$HF_LOADED" =~ ^[0-9a-f]{40}$ ]] || HF_LOADED="(not a commit)"
    [ "$HF_LOADED" != "$2" ] || return 0
    why="the run loaded $1 at $HF_LOADED, not $3 $2 (main moved after the check at the start)"
  fi
  [ "${ALLOW_UNPINNED:-0}" != 1 ] || { echo "WARNING: $why (ALLOW_UNPINNED=1)"; return 0; }
  echo "FAIL: $why: review the change, then move the pin (pai pins show $3)"
  return 1
}

# hf_access.py runner (no names = the token only). Returns 1 if the Hub rejects the token or an agreement is
# missing (a line names the licence and its page). Returns 0 if the Hub does not answer,
# the check times out or a part of it is missing: the downloads then decide.
hf_token_check() {   # [<repo>…], call after hf_token_export
  local dir out rc level msg
  HF_ACCOUNT=""   # empty = null in run.json
  dir=$(dirname "${BASH_SOURCE[0]}")
  if ! { aws s3 cp "s3://${BUCKET:-}/code/scripts/hf_access.py" "$dir/hf_access.py" --quiet \
         && aws s3 cp "s3://${BUCKET:-}/code/scripts/hf_gated.json" "$dir/hf_gated.json" --quiet; }; then
    echo "hf: WARN cannot download code/scripts/hf_access.py / hf_gated.json from s3://${BUCKET:-}/: licences not checked"
    return 0
  fi
  out=$(printf '%s' "$HF_TOKEN" | timeout 120 python3 -I "$dir/hf_access.py" runner --gated "$dir/hf_gated.json" "$@")
  rc=$?
  while IFS=$'\t' read -r level msg; do
    case "$level" in
      ACCOUNT) HF_ACCOUNT="$msg"; echo "hf: account $msg" ;;
      ?*) echo "hf: $level $msg" ;;
    esac
  done <<< "$out"
  case "$rc" in
    0) return 0 ;;
    2|3) echo "hf: FAIL stopping before the setup (see the Hugging Face lines above)"; return 1 ;;
    *) echo "hf: WARN the access check ended with exit $rc: the downloads decide"; return 0 ;;
  esac
}

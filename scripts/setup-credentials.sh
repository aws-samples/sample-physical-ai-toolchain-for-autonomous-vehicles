#!/usr/bin/env bash
# setup-credentials.sh — Bootstrap /idp/credentials and /idp/shared SSM parameters.
# Run ONCE before deploying any IDP modules. Safe to re-run with --overwrite.
set -euo pipefail
IFS=$'\n\t'

# Exit codes
readonly EXIT_OK=0
readonly EXIT_USAGE=1
readonly EXIT_KEYPAIR=2
readonly EXIT_EXISTS=3
readonly EXIT_AWS=4

# Defaults
IDP_REGION="us-east-2"
DRY_RUN=false
OVERWRITE=false
HF_TOKEN=""
NGC_API_KEY=""
KEY_NAME=""
ACCOUNT_ID=""
USER_IP=""

usage() {
    cat <<'EOF'
Usage: setup-credentials.sh [OPTIONS]

Bootstrap IDP SSM parameters and Secrets Manager secrets in AWS.

Creates the following resources:
  SSM String:       /idp/shared/region
  SSM String:       /idp/shared/account-id
  SSM String:       /idp/shared/key-pair-name
  SSM SecureString: /idp/credentials/hf-token
  SSM SecureString: /idp/credentials/ngc-api-key
  SSM SecureString: /idp/nurec/hf-token
  SSM SecureString: /idp/nurec/ngc-api-key
  Secrets Manager:  /idp/credentials/ngc-pull-secret

Required flags:
  --hf-token VALUE       HuggingFace API token (SecureString)
  --ngc-api-key VALUE    NVIDIA NGC API key (SecureString)
  --key-name NAME        EC2 key-pair name (must exist in region)
  --account-id VALUE     AWS account ID
  --user-ip CIDR         Your public IP in CIDR notation (e.g. 203.0.113.10/32)
                         Used by all modules for security-group ingress rules.

Optional flags:
  --region VALUE         AWS region (default: us-east-2)
  --overwrite            Allow updating existing parameters and secrets
  --dry-run              Print commands without executing
  --help, -h             Show this help and exit

Exit codes:
  0  Success
  1  Missing required flag or usage error
  2  EC2 key-pair not found
  3  SSM parameter exists and --overwrite not set
  4  AWS CLI error
EOF
    exit "${1:-$EXIT_OK}"
}

# Parse arguments
# Helper: ensure the option passed as $1 has a value in $2; error cleanly otherwise.
need_value() {
    if [[ $# -lt 2 || -z "${2:-}" || "$2" == --* ]]; then
        echo "Error: option '$1' requires a non-empty value." >&2
        exit "$EXIT_USAGE"
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --hf-token)    need_value "$@"; HF_TOKEN="$2"; shift 2 ;;
        --ngc-api-key) need_value "$@"; NGC_API_KEY="$2"; shift 2 ;;
        --key-name)    need_value "$@"; KEY_NAME="$2"; shift 2 ;;
        --account-id)  need_value "$@"; ACCOUNT_ID="$2"; shift 2 ;;
        --user-ip)     need_value "$@"; USER_IP="$2"; shift 2 ;;
        --region)      need_value "$@"; IDP_REGION="$2"; shift 2 ;;
        --overwrite)   OVERWRITE=true; shift ;;
        --dry-run)     DRY_RUN=true; shift ;;
        --help|-h)     usage ;;
        *)             echo "Error: unknown option '$1'" >&2; exit "$EXIT_USAGE" ;;
    esac
done

# Validate required flags
missing=()
[[ -z "$HF_TOKEN" ]]   && missing+=("--hf-token")
[[ -z "$NGC_API_KEY" ]] && missing+=("--ngc-api-key")
[[ -z "$KEY_NAME" ]]    && missing+=("--key-name")
[[ -z "$ACCOUNT_ID" ]]  && missing+=("--account-id")
[[ -z "$USER_IP" ]]     && missing+=("--user-ip")
if [[ ${#missing[@]} -gt 0 ]]; then
    echo "Error: missing required flags: ${missing[*]}" >&2
    echo "Run with --help for usage." >&2
    exit "$EXIT_USAGE"
fi

# Helper: put_param PATH VALUE TYPE DESCRIPTION
put_param() {
    local path="$1" value="$2" type="$3" description="$4"

    # Precheck for existing parameter
    if ! "$DRY_RUN"; then
        if aws ssm get-parameter --name "$path" --region "$IDP_REGION" >/dev/null 2>&1; then
            if ! "$OVERWRITE"; then
                echo "Error: parameter '$path' already exists. Use --overwrite to update." >&2
                exit "$EXIT_EXISTS"
            fi
        fi
    fi

    # Build command
    local cmd="aws ssm put-parameter --name '$path' --type '$type'"

    # Redact SecureString values in dry-run output
    if [[ "$type" == "SecureString" ]]; then
        local display_value="***REDACTED***"
    else
        local display_value="$value"
    fi

    local overwrite_flag=""
    if "$OVERWRITE"; then
        overwrite_flag=" --overwrite"
    fi

    if "$DRY_RUN"; then
        echo "[DRY-RUN] ${cmd} --value '${display_value}' --description '${description}' --region '${IDP_REGION}'${overwrite_flag}"
    else
        if ! aws ssm put-parameter \
            --name "$path" \
            --type "$type" \
            --value "$value" \
            --description "$description" \
            --region "$IDP_REGION" \
            ${overwrite_flag:+--overwrite}; then
            echo "Error: failed to put parameter '$path'" >&2
            exit "$EXIT_AWS"
        fi
        echo "✅ $path"
    fi
}

# Step 1: Validate EC2 key-pair exists
if "$DRY_RUN"; then
    echo "[DRY-RUN] aws ec2 describe-key-pairs --key-names '${KEY_NAME}' --region '${IDP_REGION}'"
else
    if ! aws ec2 describe-key-pairs --key-names "$KEY_NAME" --region "$IDP_REGION" >/dev/null 2>&1; then
        echo "Error: EC2 key-pair '${KEY_NAME}' not found in region '${IDP_REGION}'." >&2
        exit "$EXIT_KEYPAIR"
    fi
fi

# Step 2: Create SSM parameters in order
put_param "/idp/shared/region"        "$IDP_REGION" "String"       "IDP: /idp/shared/region"
put_param "/idp/shared/account-id"    "$ACCOUNT_ID" "String"       "IDP: /idp/shared/account-id"
put_param "/idp/shared/key-pair-name" "$KEY_NAME"   "String"       "IDP: /idp/shared/key-pair-name"
put_param "/idp/shared/user-ip"       "$USER_IP"    "String"       "IDP: /idp/shared/user-ip — operator public IP for SG ingress"
put_param "/idp/credentials/hf-token" "$HF_TOKEN"   "SecureString" "IDP: /idp/credentials/hf-token"
put_param "/idp/credentials/ngc-api-key" "$NGC_API_KEY" "SecureString" "IDP: /idp/credentials/ngc-api-key"

# Step 3: Create nurec-specific SSM parameters (mirrors of credentials)
# DEPRECATED ALIAS — canonical path is /idp/credentials/*. Retained as a
# backward-compat mirror only; new code MUST read /idp/credentials/*.
put_param "/idp/nurec/hf-token"    "$HF_TOKEN"   "SecureString" "IDP: /idp/nurec/hf-token (DEPRECATED mirror of /idp/credentials/hf-token)"
put_param "/idp/nurec/ngc-api-key" "$NGC_API_KEY" "SecureString" "IDP: /idp/nurec/ngc-api-key (DEPRECATED mirror of /idp/credentials/ngc-api-key)"

# FiftyOne DCV/CVAT shared password (auto-generated if not provided)
FIFTYONE_PASSWORD=$(openssl rand -base64 16 | tr -d '/+=' | head -c 20)
put_param "/idp/fiftyone/dcv-password" "$FIFTYONE_PASSWORD" "SecureString" "IDP: FiftyOne DCV + CVAT admin password"

# Step 4: Create Secrets Manager secret for NGC pull secret
# JSON uses literal "$oauthtoken" as username — NOT a shell expansion
NGC_PULL_SECRET_NAME="/idp/credentials/ngc-pull-secret"
NGC_PULL_SECRET_VALUE='{"username":"$oauthtoken","password":"'"${NGC_API_KEY}"'"}'

if "$DRY_RUN"; then
    echo "[DRY-RUN] aws secretsmanager create-secret/put-secret-value --name '${NGC_PULL_SECRET_NAME}' --secret-string '***REDACTED***' --region '${IDP_REGION}'"
else
    describe_rc=0
    describe_stderr=$(aws secretsmanager describe-secret --secret-id "$NGC_PULL_SECRET_NAME" --region "$IDP_REGION" 2>&1 >/dev/null) || describe_rc=$?
    if [[ $describe_rc -eq 0 ]]; then
        # Secret exists
        if ! "$OVERWRITE"; then
            echo "Error: secret '${NGC_PULL_SECRET_NAME}' already exists. Use --overwrite to update." >&2
            exit "$EXIT_EXISTS"
        fi
        if ! aws secretsmanager put-secret-value \
            --secret-id "$NGC_PULL_SECRET_NAME" \
            --secret-string "$NGC_PULL_SECRET_VALUE" \
            --region "$IDP_REGION"; then
            echo "Error: failed to update secret '${NGC_PULL_SECRET_NAME}'" >&2
            exit "$EXIT_AWS"
        fi
        echo "✅ ${NGC_PULL_SECRET_NAME} (updated)"
    elif echo "$describe_stderr" | grep -q 'ResourceNotFoundException'; then
        # Secret does not exist — create it
        if ! aws secretsmanager create-secret \
            --name "$NGC_PULL_SECRET_NAME" \
            --secret-string "$NGC_PULL_SECRET_VALUE" \
            --description "IDP: NGC container registry pull secret (nurec)" \
            --region "$IDP_REGION"; then
            echo "Error: failed to create secret '${NGC_PULL_SECRET_NAME}'" >&2
            exit "$EXIT_AWS"
        fi
        echo "✅ ${NGC_PULL_SECRET_NAME} (created)"
    else
        echo "ERROR: describe-secret failed unexpectedly: $describe_stderr" >&2
        exit $EXIT_AWS
    fi
fi

# Summary
if "$DRY_RUN"; then
    echo ""
    echo "Dry-run complete. No AWS calls were made."
else
    echo ""
    echo "Done. All IDP resources created in ${IDP_REGION}:"
    echo "  SSM: /idp/shared/region"
    echo "  SSM: /idp/shared/account-id"
    echo "  SSM: /idp/shared/key-pair-name"
    echo "  SSM: /idp/credentials/hf-token"
    echo "  SSM: /idp/credentials/ngc-api-key"
    echo "  SSM: /idp/nurec/hf-token"
    echo "  SSM: /idp/nurec/ngc-api-key"
    echo "  SSM: /idp/fiftyone/dcv-password"
    echo "  Secrets Manager: /idp/credentials/ngc-pull-secret"
fi

exit "$EXIT_OK"

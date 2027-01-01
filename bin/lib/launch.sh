# shellcheck shell=bash
# =============================================================================
# launch.sh — launch one instance from a launch template (bin/run-gpu.sh, bin/search.sh and bin/desktop.sh)
#
#   . bin/lib/launch.sh
#   SNAZ=$(pai_private_subnets <vpc-id> "$(pai_get base private-subnet-ids)")
#   OFFER=$(pai_offerings "<types>")
#   pai_reservation && pai_reservation_check <stage> <params> <wait> "$SNAZ"
#   pai_launch_first "<markets>" "<types>" "$SNAZ" "$OFFER" <lt-id> [-- <extra run-instances args>…]
#
# pai_launch_first tries markets × types × subnets in that order and stops at the first instance that starts (sets
# IID, t and market). When no try is left, it sets LAST_ERR and returns 1. Only an error Code of capacity_codes.txt
# (the Step Functions Lambda's list), not the message text, goes to the next try. Any other error but the vCPU quota
# exits 1: more tries cannot help. DRY_RUN=1 with --dry-run exits 0 at the first request that would succeed. The tags
# are PAI_TAG_ARGS of pai_cost_tags (bin/lib/cost-tags.sh).
# =============================================================================

_PAI_CAPACITY_CODES_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/stacks/sfn_runner/capacity_codes.txt"

pai_capacity_codes() {   # → the codes that go to the next try (space separated)
  [ -r "$_PAI_CAPACITY_CODES_FILE" ] || { echo "ERROR: $_PAI_CAPACITY_CODES_FILE not found" >&2; return 1; }
  grep -Ev '^[[:space:]]*(#|$)' "$_PAI_CAPACITY_CODES_FILE" | tr -s ' \n' ' '
}

pai_error_code() {   # <CLI output> → the Code of "An error occurred (<Code>)" (empty if none)
  sed -nE 's/.*An error occurred \(([A-Za-z0-9.]+)\).*/\1/p' <<<"$1" | head -1
}

# The same file as the Step Functions user data and the launch template default
_PAI_INSTANCE_STORE_SH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/stacks/sfn_runner/instance_store.sh"

# Puts the NVMe step after the first billing guard (shutdown -h +N), before the runner download and docker pull.
# Without a guard it fails and leaves the file as it is.
pai_instance_store_ud() {
  local out
  [ -r "$_PAI_INSTANCE_STORE_SH" ] || { echo "ERROR: $_PAI_INSTANCE_STORE_SH not found" >&2; return 1; }
  out=$(awk -v f="$_PAI_INSTANCE_STORE_SH" '{print} !done && /^shutdown -h [+]/ {while ((getline l < f) > 0) print l; done = 1}
    END {exit !done}' "$1") || { echo "ERROR: $1: no billing guard (shutdown -h +N) to put the instance-store step after" >&2; return 1; }
  printf '%s\n' "$out" > "$1"
}

# "<subnet-id> <az>" of the listed subnets of this VPC with no public IP or IPv6, in AZ order. A subnet outside the
# list is never used: an attached VPC can have other tiers and public subnets. A filter, not --subnet-ids: one missing
# ID fails that call. No list (a stack without the contract key): by the CDK tag.
pai_private_subnets() {   # <vpc-id> <subnet-ids> [<az>]
  local vpc="$1" ids="${2:-}" az="${3:-}" out id
  local filters=("Name=vpc-id,Values=$vpc" "Name=map-public-ip-on-launch,Values=false")
  if [ -n "$ids" ]; then filters+=("Name=subnet-id,Values=$ids")
  else filters+=("Name=tag:aws-cdk:subnet-type,Values=Private"); fi
  out=$(aws ${PAI_REGION:+--region "$PAI_REGION"} ec2 describe-subnets --filters "${filters[@]}" \
    --query 'Subnets[?AssignIpv6AddressOnCreation!=`true`].[SubnetId,AvailabilityZone]' --output text) || return 1
  for id in ${ids//,/ }; do
    case "$out" in *"$id"[[:space:]]*) ;;
      *) echo "warning: subnet $id (SSM contract private-subnet-ids) is not in $vpc, maps public IPs or assigns IPv6" \
           "addresses: not used" >&2 ;;
    esac
  done
  printf '%s\n' "$out" | awk -v az="$az" 'NF == 2 && (az == "" || $2 == az)' | sort -k2
}

# Sets RES_ID ("" for none) and RES_FROM from --reservation, else [global] gpu_reservation of pai.toml. Returns 1
# with ERROR on a value that is not a cr- ID or none.
pai_reservation() {
  local v="${RESERVATION:-}"
  RES_FROM=flag
  if [ -z "$v" ]; then
    RES_FROM=pai.toml
    v=$("${PYTHON:-python3}" -I "$_PAI_REPO_DIR/stacks/config.py" value gpuReservation) || return 1
  fi
  RES_ID=""
  [ "$v" != none ] || return 0
  local src="RESERVATION"
  [ "$RES_FROM" = flag ] || src="[global] gpu_reservation of pai.toml"
  [ -z "$v" ] || [[ "$v" =~ ^cr-[0-9a-f]{8,17}$ ]] \
    || { echo "ERROR: $src must be a capacity reservation ID (cr-…) or none, not '$v'" >&2; return 1; }
  RES_ID="$v"
}

# For a launch that a reservation cannot take: the pai.toml default steps aside, a --reservation returns 1.
pai_reservation_off() {   # <why>
  [ "${RES_FROM:-}" = pai.toml ] || return 1
  echo "NOTE: [global] gpu_reservation $RES_ID of pai.toml is not used: $1" >&2
  RES_ID=""
}

# Can RES_ID take the run? The runner Lambda's rules and Project tag (stages.py reservation_launch). Sets RES_TYPE,
# RES_AZ and RES_MARKET (on-demand or capacity-block), or returns 1 with the reason.
pai_reservation_check() {   # <stage> <params-json|-> <wait-min|-> <"<subnet-id> <az>" lines>
  local desc out code
  if ! desc=$(aws ec2 describe-capacity-reservations --capacity-reservation-ids "$RES_ID" --output json 2>&1); then
    code=$(pai_error_code "$desc")
    echo "ERROR: reservation $RES_ID: ${code:-not read} in ${AWS_REGION:-this region}: nothing started. To run" \
      "without it, give --reservation none" >&2
    return 1
  fi
  # shellcheck disable=SC2046  # the AZs of the subnets, one word each
  out=$(printf '%s' "$desc" | "${PYTHON:-python3}" -I "$_PAI_REPO_DIR/stacks/sfn_runner/stages.py" reservation \
    "$1" "$2" "$3" "${PAI_PROJECT:?bin/lib/cost-tags.sh sets it}" $(awk 'NF == 2 {print $2}' <<<"$4" | sort -u)) \
    || return 1
  read -r RES_TYPE RES_AZ RES_MARKET <<<"$out"
}

pai_offerings() {   # "<types>" → the "<type> <az>" pairs that AWS offers
  # shellcheck disable=SC2086
  aws ec2 describe-instance-type-offerings --location-type availability-zone \
    --filters "Name=instance-type,Values=$(echo $1 | tr ' ' ',')" \
    --query "InstanceTypeOfferings[].[InstanceType,Location]" --output text
}

# t and market are not local: the caller prints them with the launch result.
pai_launch_first() {   # <markets> <types> <snaz> <offer> <lt-id> [-- <extra run-instances args>…]
  local markets="$1" types="$2" snaz="$3" offer="$4" lt="$5" sn az RES MKT TS code codes quota=0 other=0
  shift 5; [ "${1:-}" = -- ] && shift
  IID=""; LAST_ERR=""
  codes=" $(pai_capacity_codes) " || exit 1
  for market in $markets; do
    for t in $types; do
      # FD 3: the aws calls in the loop must not read stdin.
      while read -r sn az <&3; do
        [ -n "$sn" ] || continue
        # A here-string, not echo | grep -q: under pipefail, echo takes SIGPIPE when grep exits at the first match.
        grep -q "^${t}[[:space:]]${az}$" <<<"$offer" || continue
        MKT=()
        [ "$market" = spot ] && MKT=(--instance-market-options \
          'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')
        # EC2 refuses a Capacity Block launch without the market type
        [ "$market" = capacity-block ] && MKT=(--instance-market-options MarketType=capacity-block)
        # One --tag-specifications: given twice, the CLI uses only the last one.
        TS=("${PAI_TAG_ARGS[@]}"); [ "$market" = spot ] && TS+=("$PAI_SPOT_TAG_SPEC")
        printf 'try %-12s %-11s %-9s ' "$t" "$az" "$market"
        # $Latest: a CloudFormation update of the launch template does not move its default version.
        if RES=$(aws ec2 run-instances --launch-template "LaunchTemplateId=$lt,Version=\$Latest" \
            --instance-type "$t" --subnet-id "$sn" --count 1 ${MKT[@]+"${MKT[@]}"} "$@" "${TS[@]}" \
            --query 'Instances[0].InstanceId' --output text 2>&1); then
          IID="$RES"; echo "→ launched"; return 0
        fi
        code=$(pai_error_code "$RES")
        echo "→ ${code:-error}"
        if [ "${DRY_RUN:-0}" = 1 ] && [ "$code" = DryRunOperation ]; then
          echo "DRY_RUN ok: request would have succeeded ($t, $market)"; exit 0
        fi
        LAST_ERR="$RES"
        [ -n "$code" ] && [[ "$codes" == *" $code "* ]] && { other=1; continue; }
        # A reserved launch has one try: any error returns 1 (ReservationCapacityExceeded is not in the list), and
        # the caller records the run as never started.
        [ -n "${RES_ID:-}" ] && { other=1; continue; }
        # The vCPU quota is per region and family: another AZ cannot help, a smaller type can
        [ "$code" = VcpuLimitExceeded ] && { quota=1; break; }
        echo "ERROR: $RES" >&2; exit 1
      done 3<<<"$snaz"
    done
  done
  # Only the quota stopped every try (the same text as QUOTA_HINT in handler.py)
  if [ "$quota" = 1 ] && [ "$other" = 0 ]; then
    echo "ERROR: VcpuLimitExceeded: the On-Demand vCPU quota of this instance family is used" \
      "up in this region, so other AZs cannot help; raise it or use another region" \
      "(docs/runbooks/gpu-quota-blocked.md)" >&2
    echo "ERROR: $LAST_ERR" >&2; exit 1
  fi
  return 1
}

# Is the deployed pins.env (<bucket>/<key> of <stack>) stale in a pin that its readers use? Then the GPU runs the old
# pins. Returns 0 if it differs at most in pins that no reader uses (a NOTE) and each generated file beside it is the
# checkout's render, else ERROR and 1. With <override hint>, ALLOW_STALE_SCRIPTS=1 gives a warning and 0. Needs CLI
# (docs/design/pins.md D4).
_PAI_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
_pai_names() {   # "A B C …" -> "A, B, C" (the first 6, then "… (<count>)")
  local n=0 out="" w
  for w in $1; do
    n=$((n + 1))
    [ "$n" -le 6 ] && out="${out:+$out, }$w"
  done
  [ "$n" -gt 6 ] && out="$out, … ($n)"
  printf '%s' "$out"
}
pai_require_pins() {
  local got out state names what="is missing" reads="" f moved=""
  got=$(aws s3 cp "s3://$1/$2" - 2>/dev/null) || got=""
  out=$(printf '%s' "$got" | "${PYTHON:-python3}" -I "$_PAI_REPO_DIR/stacks/pins.py" stale "$2") || true
  read -r state names <<<"$out"
  if [ "$state" = unused ]; then   # pins.env does not show what these files hold: compare each with its render
    for f in $("${PYTHON:-python3}" -I "$_PAI_REPO_DIR/stacks/pins.py" beside "$2"); do
      aws s3 cp "s3://$1/${2%pins.env}$f" - 2>/dev/null \
        | cmp -s - <("${PYTHON:-python3}" -I "$_PAI_REPO_DIR/stacks/pins.py" "$f") || moved="${moved:+$moved }$f"
    done
    [ -z "$moved" ] || { state=uses; names=$moved; }
  fi
  case "$state" in
    same) return 0 ;;
    unused)
      echo "NOTE: s3://$1/$2 differs only in pins that this launch does not read ($(_pai_names "$names")): \`$CLI infra deploy $3\` updates it" >&2
      return 0 ;;
    uses) what="holds other pins"; [ -z "$names" ] || reads="; its readers use $(_pai_names "$names")" ;;
    missing) ;;
    *) echo "ERROR: cannot render pins.env from the checkout's pins/ (${PYTHON:-python3} -I stacks/pins.py stale $2, Python 3.12 or newer): $CLI pins check" >&2
       return 1 ;;
  esac
  if [ -n "${4:-}" ] && [ "${ALLOW_STALE_SCRIPTS:-0}" = 1 ]; then
    echo "WARN: s3://$1/$2 is not the checkout's pins/ (ALLOW_STALE_SCRIPTS=1)" >&2
    return 0
  fi
  echo "ERROR: the pins changed since $3 was deployed: run \`$CLI infra deploy $3\` (s3://$1/$2 $what$reads; $CLI pins deployed names them)${4:+, or $4}" >&2
  return 1
}

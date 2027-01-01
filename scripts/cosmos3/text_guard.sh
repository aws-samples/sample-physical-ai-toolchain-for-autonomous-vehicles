#!/bin/bash
# =============================================================================
# text_guard.sh — the environment of the Cosmos text guardrail of scripts/cosmos3/text_guard.py (source this file)
#
#   text_guard_env <dir> <group>  the framework environment (CUDA group <group>) in an emptied <dir>, <dir>/group
#                                 last. It needs no NVIDIA driver and writes no model, so an image build runs it.
#   text_guard_setup <dir>        the word lists, the environment (or TG_PREBUILT=<env> of text_guard_env), Qwen3Guard
#                                 (refs/main = its pin: the framework reads it by name), then the launcher
#                                 <dir>/text-guard last: 0 only with the launcher. Cosmos-Guardrail1 is gated and no HF
#                                 token is used, so TG_GUARDRAIL1_SNAPSHOT must be a cache-fill copy.
#   text_guard_record <dir>       the run.json lines of the check (after a setup that returned 0)
#
# The launcher runs text_guard.py with env -i: no token, no AWS variable, HF_HUB_OFFLINE=1. Callers:
# run_rollout_judge.sh, run_caption.sh, caption.Dockerfile (text_guard_env only). They load pins.env, source
# fetch_verified.sh (else the uv on PATH must be PIN_UV_VERSION) and define run_record. Sourcing checks no pin, so it
# never stops the caller's shell: each function checks the pins that it reads. A failure prints one line and returns
# 1. No pin has an unpinned path, also not with ALLOW_UNPINNED=1. The tests also run this file with bash 3.2.
# =============================================================================
TG_NO_PINS="pins.env not loaded (the runner loads it before it calls text_guard.sh)"
TG_FRAMEWORK_REPO=https://github.com/NVIDIA/cosmos-framework.git
# The guardrail extra and one CUDA group's torch, no training extra
TG_UV_ARGS=(--no-default-groups --extra guardrail)
TG_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# snapshot_download at a pinned revision, without a token. argv: repo, revision, hub
TG_SNAPSHOT_PY='
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], cache_dir=sys.argv[3], token=False))
'

tg_fail() { echo "text guardrail: FAIL $*" >&2; return 1; }

tg_pins() {   # <PIN_ name>...: each one set, a 40-hex commit (PIN_HF_HUB_VERSION: a version)
  local v re what
  for v in "$@"; do
    [ -n "${!v:-}" ] || { tg_fail "$v is not set: $TG_NO_PINS"; return 1; }
    case $v in
      PIN_HF_HUB_VERSION) re='^[0-9]+(\.[0-9]+)+$' what="a version" ;;
      *) re='^[0-9a-f]{40}$' what="a 40-hex commit" ;;
    esac
    [[ "${!v}" =~ $re ]] || { tg_fail "$v is not $what (pins.env)"; return 1; }
  done
}

# The oldest NVIDIA driver of each CUDA group of the framework's uv.lock
# (https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/). The DLAMI of the EC2 runners has 570 or later.
tg_need() {   # <group>: the oldest driver major version of the group; 1 for another group
  case ${1:-} in cu130) echo 580 ;; cu128) echo 570 ;; *) return 1 ;; esac
}

tg_driver() {   # the major version of the NVIDIA driver, or nothing
  local v
  v=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  [ -n "$v" ] || v=$(grep -oE '[0-9]{3}\.[0-9]+(\.[0-9]+)?' /proc/driver/nvidia/version 2>/dev/null | head -1)
  v=${v%%.*}
  if [[ "$v" =~ ^[0-9]+$ ]]; then echo "$v"; fi
}

tg_tools() {   # git and curl; as root with apt-get (a Debian image) it installs the missing ones
  local need="" t
  for t in git curl; do command -v "$t" >/dev/null 2>&1 || need="$need $t"; done
  [ -n "$need" ] || return 0
  [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null 2>&1 || return 1
  # For a host that allows egress on 443 only: the Debian sources over HTTPS
  [ ! -f /etc/apt/sources.list.d/debian.sources ] \
    || sed -i -E 's#http://(deb|security)\.debian\.org#https://\1.debian.org#g' /etc/apt/sources.list.d/debian.sources
  # shellcheck disable=SC2086  # fixed words
  apt-get -o DPkg::Lock::Timeout=600 update -q >/dev/null \
    && DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -q --no-install-recommends $need >/dev/null
}

tg_uv() {   # <bin>: the pinned uv and uvx, copied into <bin>
  local bin=$1 uv uvx
  if declare -F install_uv >/dev/null; then
    install_uv >/dev/null || return 1
  else   # a build that installed uv itself: the uv on PATH, only at PIN_UV_VERSION
    [[ "${PIN_UV_VERSION:-}" =~ ^[0-9]+(\.[0-9]+)+$ ]] || return 1
    case "$(uv --version 2>/dev/null)" in "uv $PIN_UV_VERSION"|"uv $PIN_UV_VERSION "*) ;; *) return 1 ;; esac
  fi
  uv=$(command -v uv) && uvx=$(command -v uvx) && mkdir -p "$bin" && cp "$uv" "$uvx" "$bin/"
}

tg_retry3() { local i; for i in 1 2 3; do "$@" && return 0; sleep 15; done; return 1; }

tg_names_g1() {   # <checkout>: its guardrail code loads Cosmos-Guardrail1 at PIN_GUARDRAIL1_REV (GUARDRAIL1_CHECKPOINT)
  grep -rqF "$PIN_GUARDRAIL1_REV" "$1/cosmos_framework/auxiliary/guardrail" 2>/dev/null
}

tg_snapshot() {   # <dir> <repo> <revision> <env>: a repository that is not gated, no token (uvx and CPython of <env>)
  local dir=$1 repo=$2 rev=$3 fwenv=$4 snap
  snap=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_TELEMETRY=1 \
      HF_HUB_DISABLE_PROGRESS_BARS=1 HF_TOKEN_PATH="$dir/no-token" UV_CACHE_DIR="$dir/uv-cache-tools" \
      UV_PYTHON_INSTALL_DIR="$fwenv/python" timeout 30m \
      "$fwenv/bin/uvx" --with "huggingface_hub[hf_xet]==$PIN_HF_HUB_VERSION" python -I -c "$TG_SNAPSHOT_PY" \
      "$repo" "$rev" "$dir/hf/hub" < /dev/null | tail -1)
  [ -n "$snap" ] && [ -d "$snap" ] && [ "$(basename "$snap")" = "$rev" ]
}

tg_refs_main() {   # <hub> <repo> <revision>: refs/main = the revision
  local d="$1/models--${2//\//--}"
  mkdir -p "$d/refs" && printf '%s' "$3" > "$d/refs/main"
}

tg_built() {   # <env>: the group of an environment that text_guard_env finished in <env>, or 1
  local e=$1 g
  [[ "$e" == /?* ]] && g=$(cat "$e/group" 2>/dev/null) && tg_need "$g" >/dev/null \
    && [ -x "$e/cosmos-framework/.venv/bin/python" ] && [ -x "$e/bin/uv" ] && [ -x "$e/bin/uvx" ] \
    && [ -d "$e/hf-cli-env" ] && [ -d "$e/uv-cache-hf" ] && echo "$g"
}

text_guard_env() {   # <dir> <group>
  local dir=${1:-} group=${2:-} fw
  tg_pins PIN_COSMOS_FRAMEWORK_REF PIN_GUARDRAIL1_REV || return 1
  tg_need "$group" >/dev/null || { tg_fail "CUDA group '$group': cu128 or cu130"; return 1; }
  { [[ "$dir" == /?*/?* ]] && rm -rf "$dir" && mkdir -p "$dir" && chmod 0700 "$dir"; } \
    || { tg_fail "cannot make $dir (an absolute path below a folder)"; return 1; }
  tg_tools || { tg_fail "git and curl are missing (as root, apt-get installs them)"; return 1; }
  tg_uv "$dir/bin" \
    || { tg_fail "the pinned uv (scripts/fetch_verified.sh install_uv, else the uv on PATH at PIN_UV_VERSION)"; return 1; }
  echo "text guardrail: cosmos-framework@${PIN_COSMOS_FRAMEWORK_REF:0:12} (uv sync --locked, group $group, guardrail extra)"
  fw=$dir/cosmos-framework
  ( export GIT_LFS_SKIP_SMUDGE=1
    git init -q "$fw" && git -C "$fw" remote add origin "$TG_FRAMEWORK_REPO" \
      && tg_retry3 timeout 10m git -C "$fw" fetch -q --depth 1 origin "$PIN_COSMOS_FRAMEWORK_REF" \
      && git -C "$fw" -c advice.detachedHead=false checkout -q FETCH_HEAD \
      && [ "$(git -C "$fw" rev-parse HEAD)" = "$PIN_COSMOS_FRAMEWORK_REF" ] ) \
    || { tg_fail "cannot check out $TG_FRAMEWORK_REPO at PIN_COSMOS_FRAMEWORK_REF"; return 1; }
  # The offline load finds only the revision that the guardrail code names
  tg_names_g1 "$fw" || { tg_fail "the checkout's guardrail code does not name PIN_GUARDRAIL1_REV"; return 1; }
  # uv's CPython goes into <dir>/python, so that <dir> holds the whole environment
  ( cd "$fw" && COSMOS_TRAINING=0 COSMOS_INTERNAL=0 UV_CACHE_DIR="$dir/uv-cache" UV_PYTHON_INSTALL_DIR="$dir/python" \
      timeout 30m "$dir/bin/uv" sync -q --locked --python 3.13 "${TG_UV_ARGS[@]}" --group "$group" ) >&2 \
    || { tg_fail "uv sync --locked of cosmos-framework (its output: the setup log on this host)"; return 1; }
  # The framework runs its hf CLI for its model loads, offline in the launcher
  ( cd "$fw" && UV_PROJECT_ENVIRONMENT="$dir/hf-cli-env" UV_CACHE_DIR="$dir/uv-cache-hf" \
      UV_PYTHON_INSTALL_DIR="$dir/python" timeout 10m \
      "$dir/bin/uv" sync -q --locked --no-default-groups --python 3.13 --project cosmos_framework/utils/hf_cli ) >&2 \
    || { tg_fail "uv sync --locked of the framework's hf CLI (its output: the setup log on this host)"; return 1; }
  # The group file last: TG_PREBUILT takes only an environment that has it
  { [ -x "$fw/.venv/bin/python" ] && printf '%s\n' "$PIN_COSMOS_FRAMEWORK_REF" > "$dir/framework_ref" \
      && printf '%s\n' "$group" > "$dir/group"; } \
    || { tg_fail "no framework venv in $fw/.venv"; return 1; }
}

text_guard_setup() {   # <dir>
  local dir=${1:-} v drv group need fwenv copy hint hub snap py
  tg_pins PIN_COSMOS_FRAMEWORK_REF PIN_GUARDRAIL1_REV PIN_QWEN3GUARD_REV PIN_HF_HUB_VERSION || return 1
  # TG_PREBUILT if the driver runs its group, else the newest group that the driver runs
  drv=$(tg_driver)
  if [ -n "${TG_PREBUILT:-}" ]; then
    fwenv=$TG_PREBUILT
    group=$(tg_built "$fwenv") \
      || { tg_fail "TG_PREBUILT=$fwenv is not an environment of text_guard_env"; return 1; }
    { [ "$(cat "$fwenv/framework_ref" 2>/dev/null)" = "$PIN_COSMOS_FRAMEWORK_REF" ] \
        && tg_names_g1 "$fwenv/cosmos-framework"; } \
      || { tg_fail "TG_PREBUILT=$fwenv is not cosmos-framework at PIN_COSMOS_FRAMEWORK_REF with PIN_GUARDRAIL1_REV"; return 1; }
    need=$(tg_need "$group")
    { [ -n "$drv" ] && [ "$drv" -ge "$need" ]; } \
      || { tg_fail "NVIDIA driver '${drv:-none}': the CUDA group $group of TG_PREBUILT needs $need or later"; return 1; }
    echo "text guardrail: cosmos-framework@${PIN_COSMOS_FRAMEWORK_REF:0:12} of TG_PREBUILT (group $group, driver $drv)"
  else
    fwenv=$dir
    if [ -n "$drv" ] && [ "$drv" -ge 580 ]; then group=cu130
    elif [ -n "$drv" ] && [ "$drv" -ge 570 ]; then group=cu128
    else tg_fail "NVIDIA driver '${drv:-none}': the framework's CUDA groups need 570 or later"; return 1
    fi
  fi
  # The Blocklist reads these four folders of blocklist/
  copy=${TG_GUARDRAIL1_SNAPSHOT:-} hint=${TG_FILL_HINT:-pai cache fill --models cosmos_guardrail1 --fill models}
  { [ -n "$copy" ] && [ -d "$copy" ]; } \
    || { tg_fail "no copy of nvidia/Cosmos-Guardrail1 in TG_GUARDRAIL1_SNAPSHOT ($hint)"; return 1; }
  for v in custom exact_match whitelist nltk_data; do
    [ -n "$(ls -A "$copy/blocklist/$v" 2>/dev/null)" ] \
      || { tg_fail "the nvidia/Cosmos-Guardrail1 snapshot has no blocklist/$v"; return 1; }
  done
  # TG_PREBUILT is never removed: <dir> is neither in it nor above it
  if [ -z "${TG_PREBUILT:-}" ]; then
    text_guard_env "$dir" "$group" || return 1
  else
    { [[ "$dir" == /?*/?* && "${dir%/}/" != "${fwenv%/}/"* && "${fwenv%/}/" != "${dir%/}/"* ]] \
        && rm -rf "$dir" && mkdir -p "$dir" && chmod 0700 "$dir"; } \
      || { tg_fail "cannot make $dir (an absolute path below a folder, not in or above TG_PREBUILT)"; return 1; }
  fi
  hub=$dir/hf/hub
  snap=$hub/models--nvidia--Cosmos-Guardrail1/snapshots/$PIN_GUARDRAIL1_REV
  { mkdir -p "$dir/home" "${snap%/*}" && ln -sfn "$copy" "$snap" \
      && tg_refs_main "$hub" nvidia/Cosmos-Guardrail1 "$PIN_GUARDRAIL1_REV"; } \
    || { tg_fail "cannot link the copy of nvidia/Cosmos-Guardrail1 into $hub"; return 1; }
  tg_snapshot "$dir" Qwen/Qwen3Guard-Gen-0.6B "$PIN_QWEN3GUARD_REV" "$fwenv" \
    && tg_refs_main "$hub" Qwen/Qwen3Guard-Gen-0.6B "$PIN_QWEN3GUARD_REV" \
    || { tg_fail "Qwen/Qwen3Guard-Gen-0.6B at PIN_QWEN3GUARD_REV"; return 1; }
  py=$fwenv/cosmos-framework/.venv/bin/python
  { [ -x "$py" ] && [ -x "$fwenv/bin/uv" ] && cp "$TG_HERE/text_guard.py" "$dir/text_guard.py" \
      && printf '%s\n' "$group" > "$dir/group" \
      && {
        echo '#!/bin/bash'
        echo '# The Cosmos text guardrail (scripts/cosmos3/text_guard.sh): no token, no AWS variable, offline'
        printf 'cd %q || exit 2\n' "$dir"
        printf 'exec env -i PATH=%q HOME=%q LANG=C.UTF-8 XDG_CACHE_HOME=%q HF_HOME=%q HF_HUB_CACHE=%q' \
          "$fwenv/bin:/usr/bin:/bin" "$dir/home" "$dir/home/.cache" "$dir/hf" "$hub"
        printf ' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_TOKEN_PATH=%q' "$dir/no-token"
        printf ' IMAGINAIRE_HF_CLI_ENVIRONMENT=%q UV_OFFLINE=1 UV_CACHE_DIR=%q UV_PYTHON_INSTALL_DIR=%q' \
          "$fwenv/hf-cli-env" "$fwenv/uv-cache-hf" "$fwenv/python"
        printf ' COSMOS_TRAINING=0 COSMOS_INTERNAL=0'
        [ -z "${CUDA_VISIBLE_DEVICES:-}" ] || printf ' CUDA_VISIBLE_DEVICES=%q' "$CUDA_VISIBLE_DEVICES"
        [ -z "${LD_LIBRARY_PATH:-}" ] || printf ' LD_LIBRARY_PATH=%q' "$LD_LIBRARY_PATH"
        printf ' %q -I %q "$@"\n' "$py" "$dir/text_guard.py"
      } > "$dir/text-guard.part" && chmod 0700 "$dir/text-guard.part" && mv -f "$dir/text-guard.part" "$dir/text-guard"; } \
    || { tg_fail "cannot write the launcher $dir/text-guard"; return 1; }
  echo "text guardrail: ready (Cosmos-Guardrail1 @ ${PIN_GUARDRAIL1_REV:0:12}, Qwen3Guard-Gen-0.6B @ ${PIN_QWEN3GUARD_REV:0:12})"
}

text_guard_record() {   # <dir>
  local group
  [ -x "${1:-}/text-guard" ] && group=$(cat "$1/group" 2>/dev/null) || return 1
  tg_pins PIN_COSMOS_FRAMEWORK_REF PIN_GUARDRAIL1_REV PIN_QWEN3GUARD_REV || return 1
  run_record code cosmos-framework "$TG_FRAMEWORK_REPO" "$PIN_COSMOS_FRAMEWORK_REF"
  run_record model nvidia/Cosmos-Guardrail1 "$PIN_GUARDRAIL1_REV" hf
  run_record model Qwen/Qwen3Guard-Gen-0.6B "$PIN_QWEN3GUARD_REV" hf
  run_record param text_guardrail blocklist+qwen3guard
  run_record param text_guardrail_uv_group "$group"
}

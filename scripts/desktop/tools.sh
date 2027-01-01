#!/bin/bash
# =============================================================================
# tools.sh: the developer tools that every desktop has. Run it as root. desktop image bakes them into the AMI.
#
#   AWS CLI v2 (the DLAMI copy if present, else the official zip; the signature is checked against the pinned key
#   fingerprint) / session-manager-plugin / git, git-lfs, jq / Node.js LTS (PIN_NODE_VERSION) + aws-cdk CLI (for synth
#   / diff; the desktop role has no deploy permissions) / VS Code (Microsoft's apt) / Firefox (Mozilla's apt; the
#   Ubuntu 22.04 firefox is a snap, which is unstable in a DCV virtual session) / mpv, ffmpeg / GL and Vulkan checks
#   (mesa-utils, vulkan-tools) / zenity (the launchers' input dialogs) / yq (mikefarah, pinned version + sha256) /
#   light CLI tools (tree, htop, nvtop, tmux, ripgrep, fd, ncdu, sqlite3, zstd) / ristretto (image viewer) / fonts
#   (Noto CJK, color emoji, extra; a fontconfig that prefers the Japanese glyphs).
#   desktop_setup.sh installs the Japanese input (fcitx5-mozc) only with DESKTOP_JP_INPUT=1. pai-install installs the
#   large tools (Isaac Sim, FiftyOne, rerun, Lichtblick, ncore, usd-core) at their first use.
# A failure does not stop the other tools (it prints WARN). At the end, TOOLS_REV goes to /opt/desktop-tools.
# A signing key goes into apt only after its fingerprint is checked.
# =============================================================================
set -uo pipefail
export DEBIAN_FRONTEND=noninteractive
TOOLS_REV="${TOOLS_REV:?}"
# The pins (generated from pins/): /opt/pins.env (lib.sh desktop_pins_load)
# shellcheck disable=SC1091
. "${PAI_DESKTOP_LIB:-/opt/desktop/lib.sh}" && desktop_pins_load || exit 1
NODE_VERSION="${NODE_VERSION:-$PIN_NODE_VERSION}"   # LTS. If dist does not have it, use latest-v<major>.x of its major
NODE_MAJOR="${NODE_VERSION%%.*}"
CDK_CLI_VERSION="${CDK_CLI_VERSION:-$PIN_CDK_CLI_VERSION}"
YQ_VERSION="$PIN_YQ_VERSION"                 # github.com/mikefarah/yq
YQ_SHA256="$PIN_YQ_SHA256"                   # yq_linux_amd64 (the release digest)
MS_KEY_FPR="$PIN_MS_KEY_FPR"                 # packages.microsoft.com
MOZILLA_KEY_FPR="$PIN_MOZILLA_KEY_FPR"       # packages.mozilla.org
AWSCLI_KEY_FPR="$PIN_AWSCLI_KEY_FPR"         # AWS CLI Team <aws-cli@amazon.com> (the AWS CLI install guide)
APT=(apt-get -o DPkg::Lock::Timeout=600 -y -q)
WARN=0
warn() { echo "[tools] WARNING: $*"; WARN=$((WARN + 1)); }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
# shellcheck disable=SC1091
. /opt/fetch_verified.sh || warn "no /opt/fetch_verified.sh (desktop_setup.sh downloads it)"

# Check the key's fingerprint, then put the key in /etc/apt/keyrings.
add_key() {   # <url> <fingerprint> <keyring>
  curl -fsSL "$1" -o "$T/key" || return 1
  gpg --show-keys --with-colons "$T/key" 2>/dev/null | awk -F: '/^fpr:/ {print $10}' | grep -qx "$2" \
    || { echo "[tools] key fingerprint mismatch for $1"; return 1; }
  install -d -m 0755 /etc/apt/keyrings
  gpg --dearmor < "$T/key" > "$3.tmp" 2>/dev/null || cp "$T/key" "$3.tmp"
  install -m 0644 "$3.tmp" "$3"; rm -f "$3.tmp"
}

# Detached signature: 0 only if the primary key fingerprint of the signing key (the last field of gpgv's VALIDSIG) is
# the pinned value. Where the key came from does not matter: a signature by another key gives another VALIDSIG.
signed_by() {   # <file> <sig> <keyring> <fingerprint>
  gpgv --status-fd 1 --keyring "$3" "$2" "$1" 2>/dev/null | awk '$2 == "VALIDSIG" {print $NF}' | grep -qx "$4"
}

echo "[tools] apt: base tools"
"${APT[@]}" update >/dev/null || warn "apt update"
"${APT[@]}" install git git-lfs jq zenity xdg-utils mpv ffmpeg mesa-utils vulkan-tools unzip psmisc \
  >/dev/null || warn "apt base tools"
echo "[tools] apt: light CLI tools + image viewer"
"${APT[@]}" install tree htop nvtop tmux ripgrep fd-find ncdu sqlite3 zstd ristretto >/dev/null || warn "apt light tools"
command -v fdfind >/dev/null && ln -sf "$(command -v fdfind)" /usr/local/bin/fd   # Ubuntu names the package fdfind

echo "[tools] fonts: Noto CJK / color emoji / extra + fontconfig preference for Japanese"
"${APT[@]}" install fonts-noto-cjk fonts-noto-color-emoji fonts-noto-extra >/dev/null || warn "apt fonts"
# Prefer the Japanese glyphs in the default fonts, so that shared CJK characters do not show Chinese glyphs.
cat > /etc/fonts/conf.d/64-pai-ja.conf <<'EOF'
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<!-- Physical AI desktop (scripts/desktop/tools.sh): prefer the Japanese Noto CJK faces -->
<fontconfig>
  <alias><family>sans-serif</family><prefer><family>Noto Sans CJK JP</family></prefer></alias>
  <alias><family>serif</family><prefer><family>Noto Serif CJK JP</family></prefer></alias>
  <alias><family>monospace</family><prefer><family>Noto Sans Mono CJK JP</family></prefer></alias>
</fontconfig>
EOF
fc-cache -f >/dev/null 2>&1 || true

echo "[tools] yq $YQ_VERSION"
if ! /usr/local/bin/yq --version 2>/dev/null | grep -q "v$YQ_VERSION\$"; then
  fetch_verified "https://github.com/mikefarah/yq/releases/download/v$YQ_VERSION/yq_linux_amd64" "$YQ_SHA256" "$T/yq" \
    && install -m 0755 "$T/yq" /usr/local/bin/yq || warn "yq"
fi

echo "[tools] AWS CLI v2"
if ! aws --version 2>&1 | grep -q '^aws-cli/2'; then
  # Install the zip only after its signature is checked with the AWS CLI key. The key is only in the guide's text, so
  # get it from the key server by its fingerprint.
  if curl -fsSL https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o "$T/awscli.zip" \
     && curl -fsSL https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip.sig -o "$T/awscli.zip.sig" \
     && curl -fsSL "https://keyserver.ubuntu.com/pks/lookup?op=get&options=mr&search=0x$AWSCLI_KEY_FPR" -o "$T/awscli.asc" \
     && gpg --dearmor < "$T/awscli.asc" > "$T/awscli.gpg" 2>/dev/null \
     && signed_by "$T/awscli.zip" "$T/awscli.zip.sig" "$T/awscli.gpg" "$AWSCLI_KEY_FPR"; then
    unzip -q "$T/awscli.zip" -d "$T" && "$T/aws/install" --update >/dev/null || warn "AWS CLI v2"
  else
    warn "AWS CLI v2: download, or no signature by $AWSCLI_KEY_FPR"
  fi
fi

echo "[tools] session-manager-plugin"
if ! command -v session-manager-plugin >/dev/null; then
  curl -fsSL https://s3.amazonaws.com/session-manager-downloads/plugin/latest/ubuntu_64bit/session-manager-plugin.deb \
    -o "$T/smp.deb" && "${APT[@]}" install "$T/smp.deb" >/dev/null || warn "session-manager-plugin"
fi

echo "[tools] Node.js $NODE_MAJOR LTS + aws-cdk $CDK_CLI_VERSION"
if ! /opt/node/bin/node --version 2>/dev/null | grep -q "^v$NODE_MAJOR\."; then
  base="https://nodejs.org/dist/v$NODE_VERSION"
  curl -fsSL "$base/SHASUMS256.txt" -o "$T/SHASUMS256.txt" 2>/dev/null \
    || { base="https://nodejs.org/dist/latest-v$NODE_MAJOR.x"; curl -fsSL "$base/SHASUMS256.txt" -o "$T/SHASUMS256.txt"; }
  f=$(awk '/ node-v[0-9.]+-linux-x64\.tar\.xz$/ {print $2; exit}' "$T/SHASUMS256.txt" 2>/dev/null)
  if [ -n "$f" ] && curl -fsSL "$base/$f" -o "$T/$f" \
     && (cd "$T" && grep " $f\$" SHASUMS256.txt | sha256sum -c --quiet -); then
    rm -rf /opt/node && mkdir -p /opt/node && tar xJf "$T/$f" -C /opt/node --strip-components=1
    for b in node npm npx; do ln -sf "/opt/node/bin/$b" "/usr/local/bin/$b"; done
  else
    warn "Node.js download / checksum"
  fi
fi
if [ -x /opt/node/bin/npm ] && ! /opt/node/bin/cdk --version 2>/dev/null | grep -q "^$CDK_CLI_VERSION"; then
  /opt/node/bin/npm install -g --no-fund --no-audit "aws-cdk@$CDK_CLI_VERSION" >/dev/null 2>&1 \
    && ln -sf /opt/node/bin/cdk /usr/local/bin/cdk || warn "aws-cdk CLI"
fi

echo "[tools] VS Code (packages.microsoft.com)"
if ! command -v code >/dev/null; then
  add_key https://packages.microsoft.com/keys/microsoft.asc "$MS_KEY_FPR" /etc/apt/keyrings/packages.microsoft.gpg \
    && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/packages.microsoft.gpg] https://packages.microsoft.com/repos/code stable main" \
       > /etc/apt/sources.list.d/vscode.list \
    && "${APT[@]}" update >/dev/null && "${APT[@]}" install code >/dev/null || warn "VS Code"
fi

echo "[tools] Firefox (packages.mozilla.org, not the snap)"
if ! dpkg-query -W -f '${Version}' firefox 2>/dev/null | grep -qv snap; then
  add_key https://packages.mozilla.org/apt/repo-signing-key.gpg "$MOZILLA_KEY_FPR" /etc/apt/keyrings/packages.mozilla.org.gpg \
    && echo "deb [signed-by=/etc/apt/keyrings/packages.mozilla.org.gpg] https://packages.mozilla.org/apt mozilla main" \
       > /etc/apt/sources.list.d/mozilla.list \
    && printf 'Package: *\nPin: origin packages.mozilla.org\nPin-Priority: 1000\n' > /etc/apt/preferences.d/mozilla \
    && "${APT[@]}" update >/dev/null && "${APT[@]}" install --allow-downgrades firefox >/dev/null || warn "Firefox"
fi
command -v firefox >/dev/null && update-alternatives --set x-www-browser /usr/bin/firefox >/dev/null 2>&1

# On a failure, do not record tools_rev: the next boot, or a boot from the AMI, installs again.
[ "$WARN" = 0 ] || TOOLS_REV="partial"
printf 'tools_rev=%s\nnode=%s\ncdk=%s\ncode=%s\nfirefox=%s\nyq=%s\nwarnings=%s\n' "$TOOLS_REV" \
  "$(/opt/node/bin/node --version 2>/dev/null)" "$(/opt/node/bin/cdk --version 2>/dev/null | awk '{print $1}')" \
  "$(dpkg-query -W -f '${Version}' code 2>/dev/null)" "$(dpkg-query -W -f '${Version}' firefox 2>/dev/null)" \
  "$(/usr/local/bin/yq --version 2>/dev/null | awk '{print $NF}')" "$WARN" > /opt/desktop-tools
echo "[tools] done ($WARN warning(s))"

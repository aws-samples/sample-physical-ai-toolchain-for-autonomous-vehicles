# shellcheck shell=bash
# Puts Docker, containerd and /home/ubuntu on the NVMe instance store, after the billing guard and before the first
# docker pull. stages.py, bin/lib/launch.sh and stacks/launch_template.py insert this same content into user data.
# With no instance store or a failed mount it changes nothing, and PAI_SCRATCH stays unset.
pai_instance_store() {
  local s=/scratch dev m d t
  # shellcheck disable=SC2046
  set -- $(lsblk -dpno NAME,MODEL 2>/dev/null | awk '/Instance Storage/ {print $1}')
  if [ $# -eq 0 ]; then echo "[disk] no NVMe instance store: the root volume holds the work"; return 0; fi
  m=$(lsblk -nro MOUNTPOINT "$@" 2>/dev/null | grep -m1 '^/')
  if [ -n "$m" ]; then
    if [ "$m" != "$s" ] && ! { mkdir -p "$s" && mount --bind "$m" "$s"; }; then
      rmdir "$s" 2>/dev/null
      echo "[disk] bind of $m failed: the root volume holds the work"; return 0
    fi
  else
    dev=$1
    if [ $# -gt 1 ]; then
      if mdadm --create /dev/md0 --run --level=0 --raid-devices=$# "$@" </dev/null >/dev/null 2>&1; then dev=/dev/md0
      else echo "[disk] RAID 0 of $# devices failed: $1 only"; fi
    fi
    if ! { mkfs.xfs -f -q -K "$dev" && mkdir -p "$s" && mount -o noatime "$dev" "$s"; }; then
      rmdir "$s" 2>/dev/null
      echo "[disk] $dev not mounted: the root volume holds the work"; return 0
    fi
  fi
  # Stop docker.socket too. If it runs, the next docker command starts Docker again during the copy.
  systemctl stop docker.socket docker.service containerd.service 2>/dev/null
  for d in /var/lib/docker /var/lib/containerd /home/ubuntu; do
    t="$s/${d##*/}"
    mkdir -p "$d" "$t" && cp -a "$d/." "$t/" && chown --reference="$d" "$t" && chmod --reference="$d" "$t" \
      && mount --bind "$t" "$d" || echo "[disk] $d stays on the root volume"
  done
  systemctl start containerd.service docker.service 2>/dev/null
  mkdir -p "$s/uv-cache"
  export PAI_SCRATCH="$s" UV_CACHE_DIR="$s/uv-cache"
  echo "[disk] NVMe instance store ($# device(s)) at $s: Docker, containerd, /home/ubuntu, UV_CACHE_DIR, PAI_SCRATCH"
}
pai_instance_store

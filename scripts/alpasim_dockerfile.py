#!/usr/bin/env python3
"""alpasim_dockerfile.py — remove NVIDIA DCGM and DCGM-Exporter from the AlpaSim Dockerfile before the build.

The AlpaSim Dockerfile at ALPASIM_REF uses nvcr.io/nvidia/k8s/dcgm-exporter as a build stage.
It copies /usr/bin/dcgm-exporter and /etc/dcgm-exporter into the final image, and apt installs
datacenter-gpu-manager-4-cuda12 (DCGM). By default the build removes DCGM and dcgm-exporter; ALPASIM_DCGM_EXPORTER=1
keeps them (use it only after your legal team confirms the DCGM terms).

AlpaSim uses DCGM only for GPU metrics. If dcgm-exporter is missing, the wizard's
telemetry/resources/prometheus_sidecar.sh prints "GPU exporter disabled" and continues. The GPU use and VRAM graphs
are then empty.

Usage (standard library only; run_alpasim.sh, cache_fill.sh, desktop_setup.sh and run_alpagym.sh call it):
  python3 alpasim_dockerfile.py strip <Dockerfile>   Prints "stripped" when it removed DCGM, or "unchanged" when the
                                                    file had no DCGM, and exits 0. If DCGM stays in an unexpected
                                                    form, it writes nothing and exits 2 (do not build).
  python3 alpasim_dockerfile.py check <Dockerfile>   Exits 0 if the file has no DCGM, 1 if it has DCGM.
Only ALPASIM_DCGM_EXPORTER=1 keeps DCGM as upstream has it: the caller then does not call strip. Use it only after
your legal team confirms the DCGM terms. The cache tag then has no suffix, the same tag as an image
built with DCGM.
"""

from __future__ import annotations

import re
import sys

STRIPPED_TAG_SUFFIX = "-nodcgm"  # ECR tag of a stripped image: <12-character commit>-nodcgm
_DCGM = re.compile(r"dcgm|datacenter-gpu-manager", re.I)  # a line with only a package name also counts as DCGM
# The apt-get RUN lines that strip can remove whole: one DCGM package or one dcgm_lib command alone
_ALONE = re.compile(
    r'^\s*(datacenter-gpu-manager[\w.+:=~-]*|&&\s*dcgm_lib=.*|&&\s*ln\s+-sf\s+"\$dcgm_lib".*)\s*\\?\s*$'
)


def _instructions(lines: list[str]) -> list[list[str]]:
    """Split a Dockerfile into instructions, each with its '\\' continuation lines.

    A comment or an empty line is one unit.
    """
    out: list[list[str]] = []
    cur: list[str] = []
    for line in lines:
        cur.append(line)
        if line.rstrip("\n").endswith("\\") and not line.lstrip().startswith("#"):
            continue
        out.append(cur)
        cur = []
    if cur:
        out.append(cur)
    return out


def _code(text: str) -> str:
    return "".join(l for l in text.splitlines(keepends=True) if not l.lstrip().startswith("#"))


def strip(text: str) -> tuple[str, list[str]]:
    """Return the Dockerfile without DCGM and DCGM-Exporter, and the removed lines.

    Raise ValueError if DCGM appears in an unexpected form.
    """
    removed: list[str] = []
    kept: list[str] = []
    for ins in _instructions(text.splitlines(keepends=True)):
        joined = "".join(ins)
        head = ins[0].lstrip()
        if head.startswith("#") or not _DCGM.search(joined):
            kept.extend(ins)
            continue
        # The whole dcgm-exporter build stage
        if re.match(r"FROM\s+\S*dcgm-exporter\S*\s+AS\s+\S+\s*$", joined.strip(), re.I):
            removed.extend(ins)
            continue
        if re.match(r"COPY\s+--from=\S*dcgm\S*\s", head, re.I):
            removed.extend(ins)
            continue
        # A RUN that only adds counters
        if (
            head.upper().startswith("RUN")
            and "/etc/dcgm-exporter/" in joined
            and not re.search(r"apt-get|install", joined)
        ):
            removed.extend(ins)
            continue
        # The apt-get package line and the libdcgm symlink
        if head.upper().startswith("RUN") and "apt-get" in joined:
            for l in ins:
                if re.search(r"datacenter-gpu-manager|dcgm_lib", l) and not _ALONE.match(l):
                    # Removing a shared line would remove unrelated dependencies too
                    raise ValueError(f"DCGM shares a line with other packages / commands: {l.strip()[:200]}")
            body = [l for l in ins if not re.search(r"datacenter-gpu-manager|dcgm_lib", l)]
            removed.extend(l for l in ins if l not in body)
            if body and body[-1].rstrip("\n").endswith("\\"):
                raise ValueError("the apt-get RUN would end with a line continuation after removing DCGM")
            kept.extend(body)
            continue
        raise ValueError(f"unexpected DCGM reference: {joined.strip()[:200]}")
    out = "".join(kept)
    if _DCGM.search(_code(out)):
        left = [l.strip() for l in _code(out).splitlines() if _DCGM.search(l)]
        raise ValueError(f"DCGM still referenced after stripping: {left[:5]}")
    # No FROM left: strip removed every stage
    if not re.search(r"^FROM\s", out, re.M):
        raise ValueError("no FROM left")
    return out, removed


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] not in ("strip", "check"):
        print(__doc__.split("\n")[0], file=sys.stderr)
        print("usage: alpasim_dockerfile.py strip|check <Dockerfile>", file=sys.stderr)
        return 2
    path = argv[2]
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if argv[1] == "check":
        hits = [l.strip() for l in _code(text).splitlines() if _DCGM.search(l)]
        for h in hits:
            print(h)
        return 1 if hits else 0
    if not _DCGM.search(_code(text)):
        print("unchanged")
        return 0
    try:
        out, removed = strip(text)
    except ValueError as e:
        print(f"FAIL: {path}: {e}", file=sys.stderr)
        return 2
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    for l in removed:
        print(f"  removed: {l.rstrip()}", file=sys.stderr)
    print("stripped")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

#!/usr/bin/env python3
"""attention.py: the FlexAttention copy of the Sim-Auto checkpoint's config (RENDERER=sim-auto with the attention flex;
docs/design/generative-simulation.md D37). scripts/sim_auto_renderer/sim_auto.sh runs it on the host after the fetch,
with the host's python3 (standard library only):

  python3 -I attention.py flex <snapshot folder> <copy folder>

The released config.json runs the teacher-forcing replay of the checkpoint as maskless replay (multiview_maskless_kv).
The copy sets the two keys of FLEX: the replay on the FlexAttention block mask (multiview_flex_kv) and the multiview
attention on FlexAttention's Triton kernels (flex_triton). The replay policy, the rolling cache, the weights and every
other key stay the released ones. <copy folder> (new) gets that config.json and a relative link to each other entry of
the snapshot, so the generator reads the same files. A FLEX key that is missing or has another released value stops it.
stdout: "sha256<TAB><sha256 of the copy's config.json>", then one "change<TAB><key><TAB><released><TAB><copy>" per key.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

CONFIG = "config.json"
# (path in config.json) -> (the released value, the copy's value)
FLEX = {
    ("model", "config", "teacher_forcing_kv_implementation"): ("multiview_maskless_kv", "multiview_flex_kv"),
    ("model", "config", "multiview_attention", "backend"): ("maskless", "flex_triton"),
}


def flex_config(released: dict) -> tuple[dict, list[tuple[str, str, str]]]:
    """The released config with the values of FLEX, and each change as (dotted key, released value, copy's value).
    ValueError when a key is missing or its released value is another."""
    config = json.loads(json.dumps(released))
    changes = []
    for path, (was, new) in FLEX.items():
        node = config
        for key in path[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
        found = node.get(path[-1]) if isinstance(node, dict) else None
        if found != was:
            raise ValueError(f"{'.'.join(path)} is {found!r}, not the released {was!r}")
        node[path[-1]] = new
        changes.append((".".join(path), was, new))
    return config, changes


def write_copy(snapshot: Path, out: Path) -> tuple[str, list[tuple[str, str, str]]]:
    """<out> (made here) with the FlexAttention config.json and a relative link to every other entry of <snapshot>.
    Returns the sha256 of its config.json and the changes."""
    config, changes = flex_config(json.loads((snapshot / CONFIG).read_text(encoding="utf-8")))
    out.mkdir(parents=True)
    for entry in sorted(snapshot.iterdir()):
        if entry.name != CONFIG:
            os.symlink(os.path.relpath(entry, out), out / entry.name)
    data = (json.dumps(config, indent=2) + "\n").encode("utf-8")
    (out / CONFIG).write_bytes(data)
    return hashlib.sha256(data).hexdigest(), changes


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[0] != "flex":
        print(__doc__.split("\n\n", 1)[1], file=sys.stderr)
        return 2
    try:
        sha, changes = write_copy(Path(argv[1]), Path(argv[2]))
    except (OSError, ValueError) as e:  # json.JSONDecodeError is a ValueError
        print(f"attention: {e}", file=sys.stderr)
        return 1
    print(f"sha256\t{sha}")
    for key, was, new in changes:
        print(f"change\t{key}\t{was}\t{new}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

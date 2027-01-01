#!/usr/bin/env python3
"""search_index.py — the live search index of the checkout's pins, and whether a search embed built it (the standard
library, and the aws CLI with list-objects-v2 and get-object only)

  python3 -I bin/lib/search_index.py live
      The live index of the pinned model (containers/search/index_version.py index_name).
  python3 -I bin/lib/search_index.py built BUCKET REGION [INDEX]
      Exit 0 when a recent search_result.json names the live index (or INDEX), 3 when none does, 1 when a read
      fails. run_embed.sh writes the file only after it made the index.

bin/search.sh checks it before a billed search instance, and bin/setup.sh for its row, with the CLI's Python
(tests/test_scripts.py). The pipeline UI reads the same field.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "runs/stage=search/"
RESULT = "search_result.json"
NEWEST = 20  # files read, newest first (one per search embed)
RESULT_MAX = 1 << 20


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def live() -> str:
    """The live index of the checkout's pins."""
    iv, pins = _load("pai_index_version", "containers/search/index_version.py"), _load("pai_pins", "stacks/pins.py")
    return iv.index_name(pins.EMBED_MODEL_ID, pins.HF_MODELS[pins.EMBED_MODEL_ID])


def _aws(*args: str) -> str:
    got = subprocess.run(["aws", *args], capture_output=True, text=True)
    if got.returncode != 0:
        raise OSError((got.stderr or got.stdout).strip()[:300] or f"aws {args[0]} {args[1]} failed")
    return got.stdout


def built(bucket: str, region: str, index: str) -> str | None:
    """The newest search embed folder whose search_result.json names index, or None. OSError if a read fails."""
    listed = _aws(
        "s3api",
        "list-objects-v2",
        "--bucket",
        bucket,
        "--prefix",
        PREFIX,
        "--region",
        region,
        "--query",
        f"Contents[?ends_with(Key, '/{RESULT}')].Key",
        "--output",
        "text",
    )
    keys = [k for k in listed.split() if k != "None"]
    # dt=<date>/run_id=<ULID>: the keys sort by time, so the newest come last
    with tempfile.TemporaryDirectory() as d:
        dest = Path(d) / RESULT
        for key in sorted(keys, reverse=True)[:NEWEST]:
            _aws("s3api", "get-object", "--bucket", bucket, "--key", key, "--region", region, str(dest))
            try:
                doc = json.loads(dest.read_bytes()[:RESULT_MAX])
            except ValueError:
                continue  # a broken file proves no index
            if isinstance(doc, dict) and doc.get("index") == index:
                return key.rsplit("/", 1)[0] + "/"
    return None


def main(argv: list[str]) -> int:
    if argv == ["live"]:
        print(live())
        return 0
    if len(argv) in (3, 4) and argv[0] == "built":
        index = argv[3] if len(argv) == 4 else live()
        print(index)
        try:
            return 0 if built(argv[1], argv[2], index) else 3
        except OSError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
    print("usage: search_index.py live | built BUCKET REGION [INDEX]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

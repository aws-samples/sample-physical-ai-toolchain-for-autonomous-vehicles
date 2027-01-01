#!/usr/bin/env python3
"""pin.py: the pin steps of the search runtime (run locally with a network; not in the image;
docs/pinned-dependencies.md)

  python3 containers/search_runtime/pin.py lock    # requirements.in -> requirements.txt (uv; target file hashes only)
  python3 containers/search_runtime/pin.py files   # "file name" = "sha256" lines for [file.EMBED_TEXT_FILES] of
                                                   # pins/pins.toml

lock: only wheels for CPython 3.12 on Linux aarch64 (python:3.12-slim = Debian bookworm, glibc 2.36), from pypi.org.
files: the files that the text tower reads at the HF_MODELS commit of Cosmos-Embed1 (config, code, processor,
tokenizer, model.safetensors.index.json, and the shards where the index puts the text tower weights). An LFS file
uses the sha256 of the tree API; the other files are downloaded and hashed.
"""

import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from stacks import pins  # noqa: E402

GLIBC = 36
UV_ARGS = [
    "--python-platform",
    "aarch64-manylinux_2_28",
    "--python-version",
    "3.12",
    "--generate-hashes",
    "--only-binary",
    ":all:",
    "--index-url",
    "https://pypi.org/simple",
    "--no-header",
    "--no-annotate",
]
# The small files that the text tower reads (transformers AutoConfig / AutoProcessor / remote code, and the shard index)
TEXT_FILES = [
    "config.json",
    "configuration_embed1.py",
    "modeling_embed1.py",
    "modeling_outputs.py",
    "modeling_qformer.py",
    "modeling_utils.py",
    "modeling_vit.py",
    "preprocessing_embed1.py",
    "processor_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.txt",
    "model.safetensors.index.json",
]
TEXT_PREFIXES = ("qformer.bert.", "text_proj.")


def _get(url: str) -> bytes:
    # HTTPS only (the Hub's redirects to its file store too), through the https proxy of the environment if one is
    # set: any other URL type (file:, ftp:, data:, …) fails as unknown
    opener = urllib.request.OpenerDirector()
    for h in (
        urllib.request.ProxyHandler({k: v for k, v in urllib.request.getproxies().items() if k == "https"}),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPRedirectHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(h)
    with opener.open(url, timeout=120) as r:
        return r.read()


def wheel_fits(filename: str) -> bool:
    """Does the wheel install on CPython 3.12, Linux aarch64 (glibc 2.36)?"""
    m = re.fullmatch(r"[^-]+-[^-]+(?:-\d[^-]*)?-([^-]+)-([^-]+)-([^-]+)\.whl", filename)
    if not m:
        return False
    py, abi, plat = (set(t.split(".")) for t in m.groups())
    py_ok = bool(py & {"cp312", "py3", "py312"}) or (
        "abi3" in abi and any(re.fullmatch(r"cp3(\d+)", p) and int(p[3:]) <= 12 for p in py)
    )
    abi_ok = bool(abi & {"cp312", "abi3", "none"})
    plat_ok = any(
        p in ("any", "linux_aarch64", "manylinux2014_aarch64")
        or (re.fullmatch(r"manylinux_2_(\d+)_aarch64", p) and int(p.split("_")[2]) <= GLIBC)
        for p in plat
    )
    return py_ok and abi_ok and plat_ok


def lock() -> None:
    out = subprocess.run(
        ["uv", "pip", "compile", str(HERE / "requirements.in"), *UV_ARGS], check=True, capture_output=True, text=True
    ).stdout
    lines = [ln for ln in (HERE / "requirements.txt").read_text().splitlines() if ln.startswith("#")]
    for block in re.split(r"\n(?=[A-Za-z])", out.strip()):
        name, version = re.match(r"([A-Za-z0-9._-]+)==(\S+)", block).groups()
        meta = json.loads(_get(f"https://pypi.org/pypi/{name}/{version}/json"))
        keep = sorted(u["digests"]["sha256"] for u in meta["urls"] if wheel_fits(u["filename"]))
        if not keep or not set(keep) <= set(re.findall(r"sha256:([0-9a-f]{64})", block)):
            sys.exit(f"{name}=={version}: no wheel for the target (or a hash uv did not give)")
        lines.append(f"{name}=={version} \\")
        lines += [f"    --hash=sha256:{h}" + (" \\" if i < len(keep) - 1 else "") for i, h in enumerate(keep)]
    (HERE / "requirements.txt").write_text("\n".join(lines) + "\n")


def files() -> None:
    repo, rev = pins.EMBED_MODEL_ID, pins.HF_MODELS[pins.EMBED_MODEL_ID]
    tree = {e["path"]: e for e in json.loads(_get(f"https://huggingface.co/api/models/{repo}/tree/{rev}"))}
    index = json.loads(_get(f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors.index.json"))
    shards = sorted({v for k, v in index["weight_map"].items() if k.startswith(TEXT_PREFIXES)})
    out = {}
    for name in TEXT_FILES + shards:
        lfs = tree[name].get("lfs")
        out[name] = (
            lfs["oid"]
            if lfs
            else hashlib.sha256(_get(f"https://huggingface.co/{repo}/resolve/{rev}/{name}")).hexdigest()
        )
    print("[file.EMBED_TEXT_FILES]\n" + "".join(f"{json.dumps(k)} = {json.dumps(v)}\n" for k, v in out.items()), end="")


if __name__ == "__main__":
    {"lock": lock, "files": files}[sys.argv[1] if len(sys.argv) > 1 else ""]()

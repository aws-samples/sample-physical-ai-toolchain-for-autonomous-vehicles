#!/usr/bin/env python3
"""sim_auto_fetch.py: the pinned downloads of sim-auto-drive (pai-install sim-auto; generative-simulation.md D17).

  sim_auto_fetch.py --hf-home <app HF home> --guard-hf-home <guardrail HF home>

Run it with the python of the FlashDreams venv (its huggingface_hub). The revisions and sha256 values are the PIN_*
names of pins.env in the environment (pins/pins.toml). Into the app's own HF cache (never the shared one):
  - nvidia/Cosmos3-Nano-Sim-Auto at SIM_AUTO_HF_REV (the run passes its snapshot as --checkpoint);
  - the Qwen3-VL tokenizer files at QWEN3_VL_REV, the Wan2.2 VAE at WAN_VAE_REV and the 3 scene ZIPs of
    nvidia/omni-dreams-scenes at OMNI_DREAMS_SCENES_REV (each ZIP checked against its SIM_AUTO_SCENE_*_SHA256).
    FlashDreams reads these 3 repositories without a revision, so refs/main = the pin, and the app runs with
    HF_HUB_OFFLINE=1.
Into the guardrail worker's HF cache: nvidia/Cosmos-Guardrail1 at GUARDRAIL1_REV (gated: HF_TOKEN in the environment
of this step only) and Qwen/Qwen3Guard-Gen-0.6B at QWEN3GUARD_REV with refs/main = the pin (as run_cosmos3.sh does).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

SCENE_DIR = "scenes/synthetic-first-frames"
SCENES = {
    "clipgt-residential-iter1500.zip": "PIN_SIM_AUTO_SCENE_RESIDENTIAL_SHA256",
    "clipgt-residential-rain-iter1500.zip": "PIN_SIM_AUTO_SCENE_RAIN_SHA256",
    "clipgt-residential-snow-iter1500.zip": "PIN_SIM_AUTO_SCENE_SNOW_SHA256",
}
TOKENIZER_FILES = ["*.json", "*.txt", "*.jinja"]


def pin(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise SystemExit(f"sim_auto_fetch: {name} is not set (load pins.env first)")
    return value


def refs_main(hub: Path, repo: str, rev: str, kind: str = "model") -> None:
    """Point main to the pin, so that a load without a revision reads the pinned files offline."""
    d = hub / f"{kind}s--{repo.replace('/', '--')}" / "refs"
    d.mkdir(parents=True, exist_ok=True)
    (d / "main").write_text(rev)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_app(hub: Path) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    snapshot_download("nvidia/Cosmos3-Nano-Sim-Auto", revision=pin("PIN_SIM_AUTO_HF_REV"), cache_dir=hub)
    rev = pin("PIN_QWEN3_VL_REV")
    snapshot_download("Qwen/Qwen3-VL-8B-Instruct", revision=rev, allow_patterns=TOKENIZER_FILES, cache_dir=hub)
    refs_main(hub, "Qwen/Qwen3-VL-8B-Instruct", rev)
    rev = pin("PIN_WAN_VAE_REV")
    hf_hub_download("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", revision=rev, cache_dir=hub)
    refs_main(hub, "Wan-AI/Wan2.2-TI2V-5B", rev)
    rev = pin("PIN_OMNI_DREAMS_SCENES_REV")
    for name, sha_pin in SCENES.items():
        path = hf_hub_download(
            "nvidia/omni-dreams-scenes", f"{SCENE_DIR}/{name}", repo_type="dataset", revision=rev, cache_dir=hub
        )
        if sha256(path) != pin(sha_pin):
            os.remove(os.path.realpath(path))
            raise SystemExit(f"sim_auto_fetch: {name} does not match {sha_pin}; the file is deleted")
    refs_main(hub, "nvidia/omni-dreams-scenes", rev, kind="dataset")


def fetch_guard(hub: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download("nvidia/Cosmos-Guardrail1", revision=pin("PIN_GUARDRAIL1_REV"), cache_dir=hub)
    rev = pin("PIN_QWEN3GUARD_REV")
    snapshot_download("Qwen/Qwen3Guard-Gen-0.6B", revision=rev, cache_dir=hub)
    refs_main(hub, "Qwen/Qwen3Guard-Gen-0.6B", rev)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--hf-home", type=Path, required=True)
    ap.add_argument("--guard-hf-home", type=Path, required=True)
    args = ap.parse_args(argv)
    fetch_app(args.hf_home / "hub")
    fetch_guard(args.guard_hf_home / "hub")
    print("sim_auto_fetch: done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

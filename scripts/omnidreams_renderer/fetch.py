#!/usr/bin/env python3
"""fetch.py: the pinned downloads of the OmniDreams renderer (RENDERER=omnidreams; docs/design/generative-simulation.md
D7). scripts/alpasim_renderer.sh runs it on the host, the only step with the Hugging Face token:

  fetch.py --hf-home <renderer HF home> --guard-hf-home <guardrail HF home> --flashdreams <checkout>
           --guard-fetch <scripts/desktop/lib/sim_auto_fetch.py>

Run it with a python that has huggingface_hub (uvx --with huggingface_hub==PIN_HF_HUB_VERSION). The revisions and
sha256 values are the PIN_* names of pins.env in the environment (pins/pins.toml). Into the renderer's own HF cache
(never the shared one; the container mounts it read-only and runs offline):
  - the OmniDreams checkpoint at OMNIDREAMS_HF_REV: its sha256 is not public (a gated repository), so the file's Git
    LFS pointer, made from the sha256 computed here, must have the git blob ID OMNIDREAMS_DIT_LFS_BLOB and the size
    OMNIDREAMS_DIT_SIZE;
  - LightVAE and LightTAE at LIGHTX2V_HF_REV, each checked against LIGHTVAE_SHA256 / LIGHTTAE_SHA256;
  - nvidia/Cosmos-Reason1-7B at T25_REASON1_REV, the revision that FlashDreams' text encoder names: only the files
    that it reads (REASON1_FILES and the weight shards), each shard checked against OMNIDREAMS_REASON1_SHA256.
FlashDreams reads the first 3 from main, so refs/main = the pin. First the checkout must name exactly these files
(their URLs and the Reason1 revision): a FlashDreams that reads other files stops here, before any download. Into the
guardrail worker's cache: Cosmos-Guardrail1 and Qwen3Guard, with the desktop drive's code (sim_auto_fetch.py
fetch_guard). A file that does not match is deleted. stdout: one line per model for run.json,
"model<TAB><name><TAB><revision or sha256:…><TAB><source>".
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

DIT_REPO = "nvidia/omni-dreams-models"
DIT_FILE = "single_view/2b_res720p_30fps_i2v_hdmap_distilled.pt"
AE_REPO = "lightx2v/Autoencoders"
AE_FILES = {"lightvaew2_1.pth": "PIN_LIGHTVAE_SHA256", "lighttaew2_1.pth": "PIN_LIGHTTAE_SHA256"}
REASON1_REPO = "nvidia/Cosmos-Reason1-7B"
# The files besides the weight shards that FlashDreams' text encoder reads (from_pretrained, local_files_only). The
# snapshot takes only these and the shards
REASON1_FILES = (
    "model.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "chat_template.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
# The FlashDreams files that name what the server reads, and what each must contain
CODE = {
    "integrations_v2/omnidreams/config.py": [f"https://huggingface.co/{DIT_REPO}/resolve/main/{DIT_FILE}"],
    "flashdreams/flashdreams/recipes/wan/autoencoder/vae.py": [
        f"https://huggingface.co/{AE_REPO}/resolve/main/lightvaew2_1.pth"
    ],
    "flashdreams/flashdreams/recipes/taehv/__init__.py": [
        f"https://huggingface.co/{AE_REPO}/resolve/main/lighttaew2_1.pth"
    ],
    "flashdreams/flashdreams/infra/encoder/text/cosmos_reason1.py": [REASON1_REPO, "PIN_T25_REASON1_REV"],
}
LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize {size}\n"


def pin(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise SystemExit(f"fetch: {name} is not set (load pins.env first)")
    return value


def string_constants(text: str) -> set[str]:
    """The string constants of a Python file. Python joins adjacent literals into one constant, so a URL that the code
    splits over two lines is one value here."""
    return {n.value for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def code_check(checkout: Path) -> None:
    """The checkout reads exactly the pinned files (a PIN_ name stands for its value): each is a string constant of its
    file."""
    for rel, needles in CODE.items():
        try:
            consts = string_constants((checkout / rel).read_text(encoding="utf-8"))
        except (OSError, SyntaxError, ValueError):
            raise SystemExit(f"fetch: no {rel} in the FlashDreams checkout: FLASHDREAMS_GRPC_REF moved, check the pins")
        for n in needles:
            want = pin(n) if n.startswith("PIN_") else n
            if want not in consts:
                raise SystemExit(
                    f"fetch: {rel} does not name {want}: the renderer would read other files than the pins"
                )


def lfs_blob(sha256_hex: str, size: int) -> str:
    """The git blob ID of the Git LFS pointer of a file with this sha256 and size."""
    pointer = LFS_POINTER.format(sha=sha256_hex, size=size).encode()
    return hashlib.sha1(b"blob %d\0" % len(pointer) + pointer, usedforsecurity=False).hexdigest()


def lfs_matches(sha256_hex: str, size: int, blob: str, want_size: int) -> bool:
    """A file is the one of a revision when its size and the blob ID of its LFS pointer are those of the tree."""
    return size == want_size and lfs_blob(sha256_hex, size) == blob


def shard_pins(value: str) -> dict[str, str]:
    """OMNIDREAMS_REASON1_SHA256: "<file>=<sha256> …" -> {file: sha256}."""
    out = {}
    for item in value.split():
        name, sep, sha = item.partition("=")
        if not sep or not name or len(sha) != 64:
            raise SystemExit(f"fetch: OMNIDREAMS_REASON1_SHA256 holds {item!r}, not <file>=<sha256>")
        out[name] = sha
    return out


def reject(path: str, why: str) -> None:
    os.remove(os.path.realpath(path))
    raise SystemExit(f"fetch: {why}; the file is deleted")


def fetch_renderer(hub: Path, sf) -> list[tuple[str, str, str]]:
    from huggingface_hub import hf_hub_download, snapshot_download

    rows = []
    rev = pin("PIN_OMNIDREAMS_HF_REV")
    path = hf_hub_download(DIT_REPO, DIT_FILE, revision=rev, cache_dir=hub)
    sha = sf.sha256(path)
    if not lfs_matches(
        sha, os.path.getsize(path), pin("PIN_OMNIDREAMS_DIT_LFS_BLOB"), int(pin("PIN_OMNIDREAMS_DIT_SIZE"))
    ):
        reject(path, f"{DIT_FILE} is not the file of OMNIDREAMS_HF_REV (LFS blob or size)")
    sf.refs_main(hub, DIT_REPO, rev)
    rows.append((f"{DIT_REPO}/{DIT_FILE}", f"sha256:{sha}", f"hf@{rev}"))
    rev = pin("PIN_LIGHTX2V_HF_REV")
    for name, sha_pin in AE_FILES.items():
        path = hf_hub_download(AE_REPO, name, revision=rev, cache_dir=hub)
        if (sha := sf.sha256(path)) != pin(sha_pin):
            reject(path, f"{name} does not match {sha_pin[4:]}")
        rows.append((f"{AE_REPO}/{name}", f"sha256:{sha}", f"hf@{rev}"))
    sf.refs_main(hub, AE_REPO, rev)
    rev = pin("PIN_T25_REASON1_REV")
    shards = shard_pins(pin("PIN_OMNIDREAMS_REASON1_SHA256"))
    snap = Path(snapshot_download(REASON1_REPO, revision=rev, cache_dir=hub, allow_patterns=[*shards, *REASON1_FILES]))
    for name, want in shards.items():
        if (sha := sf.sha256(snap / name)) != want:
            reject(str(snap / name), f"{REASON1_REPO}/{name} does not match OMNIDREAMS_REASON1_SHA256")
        rows.append((f"{REASON1_REPO}/{name}", f"sha256:{sha}", f"hf@{rev}"))
    return rows


def load_sim_auto_fetch(path: Path):
    spec = importlib.util.spec_from_file_location("sim_auto_fetch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--hf-home", type=Path, required=True)
    ap.add_argument("--guard-hf-home", type=Path, required=True)
    ap.add_argument("--flashdreams", type=Path, required=True)
    ap.add_argument("--guard-fetch", type=Path, required=True)
    args = ap.parse_args(argv)
    code_check(args.flashdreams)
    sf = load_sim_auto_fetch(args.guard_fetch)
    rows = fetch_renderer(args.hf_home / "hub", sf)
    sf.fetch_guard(args.guard_hf_home / "hub")
    rows += [
        ("nvidia/Cosmos-Guardrail1", pin("PIN_GUARDRAIL1_REV"), "hf"),
        ("Qwen/Qwen3Guard-Gen-0.6B", pin("PIN_QWEN3GUARD_REV"), "hf"),
    ]
    for row in rows:
        print("\t".join(("model", *row)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

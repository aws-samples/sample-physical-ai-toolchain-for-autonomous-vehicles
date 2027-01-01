#!/usr/bin/env python3
"""fetch.py: the pinned downloads of the Sim-Auto renderer (RENDERER=sim-auto; docs/design/generative-simulation.md
D7, D36). scripts/sim_auto_renderer/sim_auto.sh runs it on the host, the only step with the Hugging Face token:

  fetch.py --hf-home <renderer HF home> --guard-hf-home <guardrail HF home> --alpasim <AlpaSim checkout>
           --cosmos <cosmos-framework checkout at SIM_AUTO_COSMOS_FRAMEWORK_REF>
           --guard-fetch <scripts/desktop/lib/sim_auto_fetch.py>

Run it with a python that has huggingface_hub (uvx --with huggingface_hub==PIN_HF_HUB_VERSION). The revisions and
sha256 values are the PIN_* names of pins.env in the environment (pins/pins.toml). Into the renderer's own HF cache
(never the shared one; the container mounts it read-only and runs offline):
  - nvidia/Cosmos3-Nano-Sim-Auto at SIM_AUTO_HF_REV without its images/ folder; the run passes the snapshot folder as
    the generator's --checkpoint. Each file of SIM_AUTO_CKPT_SHA256 (the weights) is checked against its sha256;
  - the tokenizer files of Qwen/Qwen3-VL-8B-Instruct at QWEN3_VL_REV and Wan2.2_VAE.pth of Wan-AI/Wan2.2-TI2V-5B at
    WAN_VAE_REV: the auxiliary models that the cosmos-framework of the generator registers (the framework finds each
    one by its revision, so refs/main is not needed; it is set as on the desktop drive).
First the code must name exactly these files: the Dockerfile of AlpaSim's src/cosmos3_sim_auto/ at ALPASIM_REF must pin the
commits of SIM_AUTO_COSMOS_FRAMEWORK_REF and SIM_AUTO_FLASHDREAMS_REF and the checkpoint revision must be
SIM_AUTO_HF_REV; the cosmos-framework checkout must register the two auxiliary revisions; and the adapter must have the
server bind and the seed rule that the image and the proxy rely on (D6, D36). Anything else stops here, before any download.
Into the guardrail worker's cache: Cosmos-Guardrail1 and Qwen3Guard, with the desktop drive's code (sim_auto_fetch.py
fetch_guard). A file that does not match is deleted. stdout: one line per model for run.json,
"model<TAB><name><TAB><revision or sha256:…><TAB><source>".
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import re
import sys
from pathlib import Path

CKPT_REPO = "nvidia/Cosmos3-Nano-Sim-Auto"
QWEN_REPO = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_FILES = ["*.json", "*.txt", "*.jinja"]
WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B"
WAN_FILE = "Wan2.2_VAE.pth"
# What the checkpoint's folder does not need: the card's images and videos
CKPT_IGNORE = ["images/*"]
# AlpaSim's files (relative to its checkout) and what each must hold (a PIN_ name stands for its value)
ADAPTER = "src/cosmos3_sim_auto"
BIND = 'add_insecure_port(f"[::]:{args.port}")'
SEED_RULE = "int(self.request.random_seed) or 1"
# The cosmos-framework file that registers the auxiliary models, and the repositories whose revisions it names
FRAMEWORK_CHECKPOINTS = "cosmos_framework/inference/common/checkpoints.py"


def pin(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise SystemExit(f"fetch: {name} is not set (load pins.env first)")
    return value


def string_constants(text: str) -> set[str]:
    """The string constants of a Python file (adjacent literals are one constant)."""
    return {n.value for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        raise SystemExit(
            f"fetch: cannot read {path}: AlpaSim or a checkout is not what the pins name, check ALPASIM_REF"
        )


def code_errors(alpasim: Path, cosmos: Path, env: dict[str, str] | None = None) -> list[str]:
    """The findings of the code check (empty when the checkouts are what the pins name). env: the PIN_ values
    (default: the process environment)."""
    env = os.environ if env is None else env
    err: list[str] = []

    def need(name: str) -> str:
        if not env.get(name):
            raise SystemExit(f"fetch: {name} is not set (load pins.env first)")
        return env[name]

    dockerfile = read(alpasim / ADAPTER / "Dockerfile")
    for var, name in (
        ("COSMOS_FRAMEWORK_REV", "PIN_SIM_AUTO_COSMOS_FRAMEWORK_REF"),
        ("FLASHDREAMS_REV", "PIN_SIM_AUTO_FLASHDREAMS_REF"),
    ):
        got = re.findall(rf"\b{var}=([0-9a-f]{{40}})\b", dockerfile)
        if got != [need(name)]:
            err.append(f"{ADAPTER}/Dockerfile pins {var} {got}, not {name[4:]} {need(name)}")
    rev = need("PIN_SIM_AUTO_HF_REV")
    for rel in ("data/auto-init.sh", "docs/renderers/cosmos3_sim_auto.md"):
        if rev not in read(alpasim / rel):
            err.append(f"{rel} does not name the checkpoint revision SIM_AUTO_HF_REV {rev}")
    server = read(alpasim / ADAPTER / "server.py")
    if server.count(BIND) != 1:
        err.append(f"{ADAPTER}/server.py has no single bind {BIND!r}: the image's loopback patch would not apply")
    if SEED_RULE not in server:
        err.append(
            f"{ADAPTER}/server.py has no seed rule {SEED_RULE!r}: the proxy's seed (request.random_seed 0) is not 1"
        )
    consts = string_constants(read(cosmos / FRAMEWORK_CHECKPOINTS))
    for repo, name in ((QWEN_REPO, "PIN_QWEN3_VL_REV"), (WAN_REPO, "PIN_WAN_VAE_REV")):
        if repo not in consts or need(name) not in consts:
            err.append(
                f"{FRAMEWORK_CHECKPOINTS} does not name {repo} at {name[4:]} {need(name)}: the generator would read other files"
            )
    return err


def code_check(alpasim: Path, cosmos: Path) -> None:
    err = code_errors(alpasim, cosmos)
    if err:
        raise SystemExit("fetch: " + "\nfetch: ".join(err))


def file_pins(value: str) -> dict[str, str]:
    """SIM_AUTO_CKPT_SHA256: "<file>=<sha256> …" -> {file: sha256}."""
    out = {}
    for item in value.split():
        name, sep, sha = item.partition("=")
        if not sep or not name or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise SystemExit(f"fetch: SIM_AUTO_CKPT_SHA256 holds {item!r}, not <file>=<sha256>")
        out[name] = sha
    return out


def reject(path: str, why: str) -> None:
    os.remove(os.path.realpath(path))
    raise SystemExit(f"fetch: {why}; the file is deleted")


def fetch_renderer(hub: Path, sf) -> list[tuple[str, str, str]]:
    from huggingface_hub import hf_hub_download, snapshot_download

    rows = []
    rev = pin("PIN_SIM_AUTO_HF_REV")
    snap = Path(snapshot_download(CKPT_REPO, revision=rev, cache_dir=hub, ignore_patterns=CKPT_IGNORE))
    for name, want in file_pins(pin("PIN_SIM_AUTO_CKPT_SHA256")).items():
        if not (snap / name).exists():
            raise SystemExit(f"fetch: {CKPT_REPO}/{name} is not in the snapshot of SIM_AUTO_HF_REV")
        if (sha := sf.sha256(str(snap / name))) != want:
            reject(str(snap / name), f"{CKPT_REPO}/{name} does not match SIM_AUTO_CKPT_SHA256")
        rows.append((f"{CKPT_REPO}/{name}", f"sha256:{sha}", f"hf@{rev}"))
    rows.append((CKPT_REPO, rev, "hf"))
    rev = pin("PIN_QWEN3_VL_REV")
    snapshot_download(QWEN_REPO, revision=rev, allow_patterns=QWEN_FILES, cache_dir=hub)
    sf.refs_main(hub, QWEN_REPO, rev)
    rows.append((QWEN_REPO, rev, "hf"))
    rev = pin("PIN_WAN_VAE_REV")
    hf_hub_download(WAN_REPO, WAN_FILE, revision=rev, cache_dir=hub)
    sf.refs_main(hub, WAN_REPO, rev)
    rows.append((f"{WAN_REPO}/{WAN_FILE}", rev, "hf"))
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
    ap.add_argument("--alpasim", type=Path, required=True)
    ap.add_argument("--cosmos", type=Path, required=True)
    ap.add_argument("--guard-fetch", type=Path, required=True)
    args = ap.parse_args(argv)
    code_check(args.alpasim, args.cosmos)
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

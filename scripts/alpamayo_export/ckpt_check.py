"""ckpt_check.py: checks the Alpamayo (1) checkpoint and the files of the base model
(docs/design/alpamayo-export.md D2, D4).

It stops before third-party code reads the checkpoint. The Edge-LLM exporter reads the config with
trust_remote_code=True, and the reference (NVlabs/alpamayo) instantiates the _target_ of config.json with hydra (it
also resolves OmegaConf ${…}). Standard library only.

  ckpt_check.py plan --listing JSON --prefix KEY     The output of aws s3api list-objects-v2 -> the files to download
                                                     (one per line). Stops on a file that is not allowed (it downloads
                                                     nothing).
  ckpt_check.py stage --src DIR --dst DIR            HF snapshot -> copies only the allowed files, as real files.
  ckpt_check.py check --dir DIR --base-config FILE --sums FILE [--sha256 HEX]
                                                     Checks the downloaded checkpoint. Writes SHA256SUMS to --sums and
                                                     prints the digest. With --sha256 (ALPAMAYO_CHECKPOINT_SHA256), the
                                                     digest must match.
  ckpt_check.py digest DIR                           The digest of a local checkpoint (the value for
                                                     ALPAMAYO_CHECKPOINT_SHA256).
  ckpt_check.py base-files --repo R                  The files other than weights to download from the base model
                                                     repository R (Qwen3-VL), one per line.
  ckpt_check.py base --hub DIR --repo R --rev REV    Checks that the HF cache snapshot holds exactly the files of R
                                                     and that no JSON file has auto_map, then sets refs/main = REV.
Exit codes: 0 = passed, 1 = a rule is broken (the reason is on stderr).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tree_digest  # noqa: E402

# R1's Hugging Face tree at the pinned revision, plus the top-level shards. No pickle weights, .py files or tokenizer
# code.
FIXED = ("config.json", "model.safetensors.index.json", "LICENSE", "README.md", ".gitattributes")
_SHARD = re.compile(r"[A-Za-z0-9._-]{1,200}\.safetensors")
# hf download --local-dir metadata: not downloaded, not copied
IGNORED = ".cache/huggingface/"
MODEL_TYPE = "alpamayo_r1"  # the only type that Edge-LLM exports
BASE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"  # the default of vlm_name_or_path (for the exporter and the reference)
HYDRA_KEYS = ("_target_", "_recursive_")
# The non-weight files of each base model repository at its pinned revision. No .py files (D4).
BASE_FILES = {
    # Read by the exporter and the reference model
    BASE_MODEL: (
        "config.json",
        "generation_config.json",
        "chat_template.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
    ),
    # helper.get_processor (BASE_PROCESSOR_NAME) of the reference only. At this revision AutoProcessor reads
    # processor_class from preprocessor_config.json, not config.json.
    "Qwen/Qwen3-VL-2B-Instruct": (
        "chat_template.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
    ),
}


class CheckError(ValueError):
    pass


def select(names: list[str]) -> list[str]:
    """The names of the allowed files (not the ones under .cache/huggingface/). Stops if there is any other file."""
    keep, bad = [], []
    for n in names:
        if n.startswith(IGNORED):
            continue
        (keep if n in FIXED or _SHARD.fullmatch(n) else bad).append(n)
    if bad:
        raise CheckError(
            "files outside the allowlist ("
            + ", ".join(FIXED)
            + " and top-level *.safetensors shards): "
            + ", ".join(sorted(bad)[:10])
        )
    return sorted(keep)


def _nodes(node, where: str = ""):
    """Every (location, key, value) in a JSON tree. The key of a list item is None."""
    if isinstance(node, dict):
        for k, v in node.items():
            here = f"{where}.{k}" if where else str(k)
            yield here, k, v
            yield from _nodes(v, here)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield f"{where}[{i}]", None, v
            yield from _nodes(v, f"{where}[{i}]")


def config_errors(cfg, base) -> list[str]:
    """The rules for config.json (base = the config.json of R1 at the pinned revision). A _target_ must be one of the
    values in base. A prefix rule is not enough: hydra follows a dotted name through attributes, so
    alpamayo_r1.helper.os.system would pass a prefix rule."""
    if not isinstance(cfg, dict):
        return ["config.json is not a JSON object"]
    err = []
    if cfg.get("model_type") != MODEL_TYPE:
        err.append(f"model_type {cfg.get('model_type')!r}, expected {MODEL_TYPE!r} (Edge-LLM exports alpamayo_r1 only)")
    if "vlm_name_or_path" in cfg and cfg["vlm_name_or_path"] != BASE_MODEL:
        err.append(
            f"vlm_name_or_path {cfg['vlm_name_or_path']!r}: leave it out or set exactly {BASE_MODEL!r} "
            "(null makes the exporter fall back to the root config)"
        )
    base_nodes = list(_nodes(base))
    targets = {v for _, k, v in base_nodes if k == "_target_"}
    underscore = set(HYDRA_KEYS) | {k for _, k, _ in base_nodes if isinstance(k, str) and k.startswith("_")}
    for where, k, v in _nodes(cfg):
        if k == "auto_map":
            err.append(f"{where}: auto_map (remote code) is not allowed")
        elif isinstance(k, str) and k.startswith("_") and k not in underscore:
            err.append(f"{where}: an underscore key that the pinned R1 config does not have")
        elif k == "_target_" and (not isinstance(v, str) or v not in targets):
            err.append(f"{where}: _target_ {v!r} is not one of the pinned R1 config's")
        if any(isinstance(s, str) and "${" in s for s in (k, v)):
            err.append(f"{where}: an OmegaConf interpolation ('${{') is not allowed")
    return err


def _json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise CheckError(f"{os.path.basename(path)}: not readable JSON ({e})") from e


def plan(listing: str, prefix: str) -> list[str]:
    doc = _json(listing)
    keys = [o.get("Key", "") for o in (doc.get("Contents") or [] if isinstance(doc, dict) else [])]
    names = select([k[len(prefix) :] for k in keys if k.startswith(prefix) and k != prefix])
    missing = [n for n in ("config.json", "model.safetensors.index.json") if n not in names]
    if missing:
        raise CheckError(f"no {', '.join(missing)} under {prefix} (a checkpoint in R1's Hugging Face layout)")
    return names


def stage(src: str, dst: str) -> list[str]:
    """Copies the snapshot files (links to the blobs of the HF cache) as real files."""
    names = [os.path.relpath(os.path.join(d, n), src).replace(os.sep, "/") for d, _, fs in os.walk(src) for n in fs]
    keep = select(names)
    os.makedirs(dst, exist_ok=True)
    for n in keep:
        shutil.copyfile(os.path.join(src, n), os.path.join(dst, n))
    return keep


def check(d: str, base_config: str, pinned: str | None = None) -> tuple[str, str]:
    """Checks the downloaded checkpoint. Returns (SHA256SUMS content, digest)."""
    names = tree_digest.files(d)
    keep = select(names)
    if set(names) != set(keep):
        raise CheckError("not staged by this check: " + ", ".join(sorted(set(names) - set(keep))[:10]))
    for n in ("config.json", "model.safetensors.index.json"):
        if n not in keep:
            raise CheckError(f"no {n}")
    index = _json(os.path.join(d, "model.safetensors.index.json"))
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map or not all(isinstance(v, str) for v in weight_map.values()):
        raise CheckError("model.safetensors.index.json has no weight_map of shard names")
    shards = set(weight_map.values())
    present = {n for n in keep if n.endswith(".safetensors")}
    err = [f"the index names a shard outside the allowlist: {s!r}" for s in sorted(shards) if not _SHARD.fullmatch(s)]
    err += [f"shard {s} is in the index but not in the checkpoint" for s in sorted(shards - present)]
    err += [f"{s} is not in the index" for s in sorted(present - shards)]
    err += config_errors(_json(os.path.join(d, "config.json")), _json(base_config))
    if err:
        raise CheckError("; ".join(err[:20]))
    text = tree_digest.sums(d, keep)
    got = tree_digest.digest(text)
    if pinned and got != pinned:
        raise CheckError(f"the checkpoint's digest is {got}, ALPAMAYO_CHECKPOINT_SHA256 is {pinned}")
    return text, got


def digest_of(d: str) -> str:
    return tree_digest.digest(tree_digest.sums(d, select(tree_digest.files(d))))


def base_files(repo: str) -> tuple[str, ...]:
    """The BASE_FILES of a repository. A repository without a list is not downloaded."""
    if repo not in BASE_FILES:
        raise CheckError(f"{repo}: no base file list (only {', '.join(sorted(BASE_FILES))})")
    return BASE_FILES[repo]


def base(hub: str, repo: str, rev: str) -> None:
    """Checks that the snapshot of the base model holds exactly the BASE_FILES of its repository and that no JSON file
    has auto_map. Then it sets refs/main to rev: the exporter and the reference read the model without a revision, so
    with HF_HUB_OFFLINE=1 they can see only this revision."""
    want = base_files(repo)
    root = os.path.join(hub, "models--" + repo.replace("/", "--"))
    snap = os.path.join(root, "snapshots", rev)
    names = {os.path.relpath(os.path.join(d, n), snap).replace(os.sep, "/") for d, _, fs in os.walk(snap) for n in fs}
    if names != set(want):
        raise CheckError(f"{repo}@{rev}: files {sorted(names)}, expected {sorted(want)}")
    for n in sorted(n for n in names if n.endswith(".json")):
        if any(k == "auto_map" for _, k, _ in _nodes(_json(os.path.join(snap, n)))):
            raise CheckError(f"{repo}@{rev}: {n} has auto_map (remote code)")
    os.makedirs(os.path.join(root, "refs"), exist_ok=True)
    with open(os.path.join(root, "refs", "main"), "w", encoding="utf-8") as f:
        f.write(rev)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--listing", required=True)
    p.add_argument("--prefix", required=True)
    p = sub.add_parser("stage")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p = sub.add_parser("check")
    p.add_argument("--dir", required=True)
    p.add_argument("--base-config", required=True)
    p.add_argument("--sums", required=True)
    p.add_argument("--sha256")
    p = sub.add_parser("digest")
    p.add_argument("dir")
    p = sub.add_parser("base-files")
    p.add_argument("--repo", required=True)
    p = sub.add_parser("base")
    p.add_argument("--hub", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--rev", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "plan":
            print("\n".join(plan(a.listing, a.prefix)))
        elif a.cmd == "stage":
            stage(a.src, a.dst)
        elif a.cmd == "check":
            text, got = check(a.dir, a.base_config, a.sha256)
            with open(a.sums, "w", encoding="utf-8") as f:
                f.write(text)
            print(got)
        elif a.cmd == "digest":
            print(digest_of(a.dir))
        elif a.cmd == "base-files":
            print("\n".join(base_files(a.repo)))
        else:
            base(a.hub, a.repo, a.rev)
    except (CheckError, tree_digest.TreeError) as e:
        print(f"ckpt_check: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""train_finetune.py — fine-tune the operator's CenterPoint checkpoint with OpenPCDet and export it for inference.

Subcommands:

  config   Write the training config from the base model config (centerpoint_pai_finetune_v3.yaml etc.;
           write_train_config): DATA_PATH, NUM_EPOCHS / BATCH_SIZE_PER_GPU / LR. It removes the classes with 0
           entries in the GT database from SAMPLE_GROUPS / PREPARE of gt_sampling (all of gt_sampling if no class
           is left). It sets the loss weights of the velocity head to 0, because the NCore GT has no velocity
           (a velocity of 0 in the labels would train the velocity head towards 0).
           The output is JSON (it also reads as YAML: OpenPCDet's cfg_from_yaml_file uses yaml.safe_load)
  init     Initial weights: load the checkpoint (run_autolabel_train.sh has checked its sha256) with
           weights_only=True and write back only {"model_state": state_dict}. OpenPCDet's --pretrained_model loads
           with the torch.load default, weights_only=True (not patched to weights_only=False)
  train    Install pcdet_compat, then run the pinned tools/train.py (unchanged) in the same process (runpy).
           The evaluation at the end of train.py (repeat_eval_ckpt) is not used: run_eval.py evaluates on the same
           path as inference
  export   Write the checkpoint of the last epoch as {"model_state": state_dict} only, with a sha256 sidecar
           (sha256sum format). The CLI's launch autolabel --checkpoint-s3 … can read it as it is
  check    Check the epoch checkpoint restored after a Spot interruption (the one that tools/train.py --ckpt
           continues from) with weights_only=True only. A file restored from S3 is never loaded with pickle.
           Prints {"epoch", "it"}. Returns 1 if the checkpoint cannot be used
One GPU (g6e.8xlarge = 1 L40S by default).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import runpy
import sys
import types
from pathlib import Path
from typing import Dict, List, Mapping, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcdet_compat  # noqa: E402
from pcdet_compat import VEL_HEAD  # noqa: E402


def write_train_config(
    base: Mapping,
    *,
    data_path: str,
    db_counts: Optional[Mapping[str, int]] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    zero_velocity_loss: bool = True,
) -> tuple[Dict, List[str]]:
    """Base config (dict) -> (training config, notes on the changes). The base dict does not change."""
    cfg = copy.deepcopy(dict(base))
    notes: List[str] = []
    dc = cfg["DATA_CONFIG"]
    dc["DATA_PATH"] = str(data_path)
    opt = cfg.setdefault("OPTIMIZATION", {})
    if epochs is not None:
        opt["NUM_EPOCHS"] = int(epochs)
    if batch_size is not None:
        opt["BATCH_SIZE_PER_GPU"] = int(batch_size)
    if lr is not None:
        opt["LR"] = float(lr)
    augs = (dc.get("DATA_AUGMENTOR") or {}).get("AUG_CONFIG_LIST") or []
    for aug in list(augs):
        if aug.get("NAME") != "gt_sampling" or db_counts is None:
            continue
        present = {c for c, n in db_counts.items() if n > 0}
        groups = [g for g in aug.get("SAMPLE_GROUPS", []) if str(g).split(":")[0] in present]
        dropped = [g for g in aug.get("SAMPLE_GROUPS", []) if g not in groups]
        if dropped:
            notes.append(f"gt_sampling: dropped SAMPLE_GROUPS {dropped} (no GT database entries)")
        prep = aug.get("PREPARE") or {}
        if "filter_by_min_points" in prep:
            prep["filter_by_min_points"] = [g for g in prep["filter_by_min_points"] if str(g).split(":")[0] in present]
        if groups:
            aug["SAMPLE_GROUPS"] = groups
        else:
            augs.remove(aug)
            notes.append("gt_sampling: removed (no class has GT database entries)")
    head = cfg["MODEL"]["DENSE_HEAD"]
    order = ((head.get("SEPARATE_HEAD_CFG") or {}).get("HEAD_ORDER")) or []
    weights = ((head.get("LOSS_CONFIG") or {}).get("LOSS_WEIGHTS") or {}).get("code_weights")
    if zero_velocity_loss and VEL_HEAD in order and weights:
        # code: center(2) center_z(1) dim(3) rot(2) vel(2) -> find the position of vel in the HEAD_ORDER order
        sizes = {k: int(v["out_channels"]) for k, v in head["SEPARATE_HEAD_CFG"]["HEAD_DICT"].items()}
        start = sum(sizes[k] for k in order[: order.index(VEL_HEAD)])
        w = list(weights)
        if len(w) >= start + sizes[VEL_HEAD]:
            for i in range(start, start + sizes[VEL_HEAD]):
                w[i] = 0.0
            head["LOSS_CONFIG"]["LOSS_WEIGHTS"]["code_weights"] = w
            notes.append(
                f"velocity loss weights code_weights[{start}:{start + sizes[VEL_HEAD]}] = 0 (no velocity in the NCore GT)"
            )
    return cfg, notes


def extract_state(ckpt) -> Dict:
    """Checkpoint contents -> state_dict ({"model_state": …} or the state_dict itself). ValueError for anything else"""
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model_state"), dict):
        state = ckpt["model_state"]
    elif isinstance(ckpt, dict) and ckpt and all(isinstance(k, str) for k in ckpt) and "model_state" not in ckpt:
        state = ckpt
    else:
        raise ValueError("checkpoint has no model_state / state_dict")
    if not state:
        raise ValueError("checkpoint state_dict is empty")
    return state


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sidecar(ckpt: Path) -> str:
    """<ckpt>.sha256 (sha256sum format "<hex>  <name>", the format that run_autolabel.sh reads for a sidecar)"""
    digest = sha256_file(ckpt)
    Path(f"{ckpt}.sha256").write_text(f"{digest}  {ckpt.name}\n")
    return digest


def _load(path: Path, allow_pickle: bool):
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as e:
        if not allow_pickle:
            raise RuntimeError(
                f"{path} is not loadable with weights_only=True ({type(e).__name__}: {e}); "
                "re-save it as {'model_state': state_dict} or set ALLOW_PICKLE=1 for a trusted checkpoint"
            ) from e
        print(f"WARNING: loading {path.name} with weights_only=False", file=sys.stderr)
        return torch.load(str(path), map_location="cpu", weights_only=False)  # nosec B614  # only init with ALLOW_PICKLE=1, or export of the checkpoint this job wrote itself


def cmd_config(a) -> int:
    import yaml

    base = yaml.safe_load(a.base.read_text())
    counts = json.loads(a.db_counts.read_text()) if a.db_counts else None
    cfg, notes = write_train_config(
        base,
        data_path=str(a.data),
        db_counts=counts,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        zero_velocity_loss=not a.keep_velocity_loss,
    )
    a.out.write_text(json.dumps(cfg, indent=1))
    Path(f"{a.out}.notes.json").write_text(json.dumps(notes, indent=1))
    for n in notes:
        print(f"config: {n}")
    return 0


def cmd_init(a) -> int:
    import torch

    state = extract_state(_load(a.checkpoint, a.allow_pickle))
    torch.save({"model_state": state}, str(a.out))
    print(json.dumps({"init_checkpoint": str(a.out), "tensors": len(state)}))
    return 0


def cmd_train(a) -> int:
    """Run tools/train.py in the same process (cwd = <OpenPCDet>/tools; _init_path adds '../' to sys.path)."""
    tools = a.openpcdet / "tools"
    pcdet_compat.install(training=True, model=True)  # pad the CenterHead targets with 0 for vel (7-column GT)
    # Skip the evaluation at the end of train.py (replace from test import repeat_eval_ckpt). run_eval.py evaluates.
    stub = types.ModuleType("test")
    stub.repeat_eval_ckpt = lambda *args, **kw: print("train.py evaluation skipped (run_eval.py evaluates the export)")
    sys.modules["test"] = stub
    os.chdir(tools)
    sys.path.insert(0, str(tools))
    sys.argv = [str(tools / "train.py"), *a.train_args]
    runpy.run_path(str(tools / "train.py"), run_name="__main__")
    return 0


_EPOCH = re.compile(r"checkpoint_epoch_(\d+)\.pth$")


def last_checkpoint(ckpt_dir: Path) -> Path:
    found = sorted(
        ((int(m.group(1)), p) for p in ckpt_dir.glob("checkpoint_epoch_*.pth") if (m := _EPOCH.search(p.name))),
        key=lambda t: t[0],
    )
    if not found:
        raise FileNotFoundError(f"no checkpoint_epoch_*.pth in {ckpt_dir}")
    return found[-1][1]


def cmd_export(a) -> int:
    import torch

    src = a.checkpoint if a.checkpoint.is_file() else last_checkpoint(a.checkpoint)
    # The training checkpoint that this job wrote itself (with the optimizer state). Allow pickle if weights_only
    # cannot load it.
    state = extract_state(_load(src, allow_pickle=True))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": state}, str(a.out))
    digest = write_sidecar(a.out)
    m = _EPOCH.search(src.name)
    print(
        json.dumps(
            {
                "checkpoint": str(a.out),
                "sha256": digest,
                "from": src.name,
                "epoch": int(m.group(1)) if m else None,
                "tensors": len(state),
            }
        )
    )
    return 0


def resume_point(ckpt) -> tuple[int, int]:
    """OpenPCDet training checkpoint (train_utils.checkpoint_state) -> (epoch, it). ValueError if a part that --ckpt
    needs to continue (model_state, optimizer_state, epoch, it) is missing"""
    if not (
        isinstance(ckpt, dict)
        and isinstance(ckpt.get("model_state"), dict)
        and ckpt["model_state"]
        and isinstance(ckpt.get("optimizer_state"), dict)
    ):
        raise ValueError("not an OpenPCDet training checkpoint (needs model_state and optimizer_state)")
    epoch, it = ckpt.get("epoch"), ckpt.get("it")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (epoch, it)) or epoch < 1:
        raise ValueError(f"epoch {epoch!r} / it {it!r} are not counts")
    return epoch, it


def cmd_check(a) -> int:
    try:
        epoch, it = resume_point(_load(a.checkpoint, allow_pickle=False))
    except (RuntimeError, ValueError) as e:
        print(f"resume check: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"checkpoint": str(a.checkpoint), "epoch": epoch, "it": it}))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("--base", type=Path, required=True)
    c.add_argument("--data", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--db-counts", type=Path)
    c.add_argument("--epochs", type=int)
    c.add_argument("--batch-size", type=int)
    c.add_argument("--lr", type=float)
    c.add_argument("--keep-velocity-loss", action="store_true")
    i = sub.add_parser("init")
    i.add_argument("--checkpoint", type=Path, required=True)
    i.add_argument("--out", type=Path, required=True)
    i.add_argument("--allow-pickle", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--openpcdet", type=Path, required=True)
    t.add_argument("train_args", nargs=argparse.REMAINDER, help="-- then the tools/train.py arguments")
    e = sub.add_parser("export")
    e.add_argument("--checkpoint", type=Path, required=True, help="a .pth or the ckpt/ directory (last epoch)")
    e.add_argument("--out", type=Path, required=True)
    k = sub.add_parser("check")
    k.add_argument("--checkpoint", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train" and a.train_args[:1] == ["--"]:
        a.train_args = a.train_args[1:]
    return {"config": cmd_config, "init": cmd_init, "train": cmd_train, "export": cmd_export, "check": cmd_check}[
        a.cmd
    ](a)


if __name__ == "__main__":
    sys.exit(main())

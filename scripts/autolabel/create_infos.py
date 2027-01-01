#!/usr/bin/env python3
"""create_infos.py — make the OpenPCDet info files and GT database from the output of prepare_training_data.py.

It calls create_custom_infos of OpenPCDet (pinned, not modified) after pcdet_compat.install(training=True). Output
(under --data):
  custom_infos_train.pkl / custom_infos_val.pkl / custom_dbinfos_train.pkl / gt_database/   (OpenPCDet writes them)
  dbinfos_counts.json   The GT database count per class, after filter_by_min_points of PREPARE. train_finetune.py
                        uses it to remove the classes with 0 entries from SAMPLE_GROUPS of gt_sampling.
The paths are arguments; --data overrides DATA_PATH of the config. custom_dbinfos_train.pkl gets a key for every
class of CLASS_NAMES, because DataBaseSampler reads every class of CLASS_NAMES (OpenPCDet stays unmodified). pickle
reads only the files that this job wrote.
"""

from __future__ import annotations

import argparse
import json
import pickle  # nosec B403 - this job's own freshly written OpenPCDet info files only
import sys
from pathlib import Path
from typing import Dict, List, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcdet_compat  # noqa: E402

DBINFOS = "custom_dbinfos_train.pkl"


def pad_dbinfos(dbinfos: Mapping[str, list], class_names: List[str]) -> Dict[str, list]:
    """dbinfos with a key for every class of CLASS_NAMES (an empty list for a class with no entry)."""
    out = {k: list(v) for k, v in dbinfos.items()}
    for c in class_names:
        out.setdefault(c, [])
    return out


def min_points_of(prepare_cfg: Mapping) -> Dict[str, int]:
    """PREPARE.filter_by_min_points ['car:5', …] → {'car': 5, …}"""
    out = {}
    for item in (prepare_cfg or {}).get("filter_by_min_points", []) or []:
        name, _, n = str(item).partition(":")
        out[name] = int(n or 0)
    return out


def db_counts(dbinfos: Mapping[str, list], min_points: Mapping[str, int]) -> Dict[str, int]:
    """The count per class after filter_by_min_points.

    The condition is the same as in OpenPCDet DataBaseSampler: num_points_in_gt >= min.
    """
    return {
        c: sum(1 for i in infos if int(i.get("num_points_in_gt", 0)) >= min_points.get(c, 0))
        for c, infos in dbinfos.items()
    }


def gt_sampling_cfg(data_cfg: Mapping) -> Mapping:
    for aug in (data_cfg.get("DATA_AUGMENTOR") or {}).get("AUG_CONFIG_LIST", []) or []:
        if aug.get("NAME") == "gt_sampling":
            return aug
    return {}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="model config (the training config's base)")
    ap.add_argument("--data", type=Path, required=True, help="prepare_training_data.py --output")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)

    pcdet_compat.install(training=True)
    import yaml
    from easydict import EasyDict
    from pcdet.datasets.custom.custom_dataset import create_custom_infos

    cfg = yaml.safe_load(a.config.read_text())
    data_cfg = EasyDict(cfg["DATA_CONFIG"])
    data_cfg.DATA_PATH = str(a.data)
    class_names = list(cfg["CLASS_NAMES"])
    for d in ("points", "labels", "ImageSets"):
        if not (a.data / d).is_dir():
            sys.exit(f"{a.data / d} missing (run prepare_training_data.py first)")
    create_custom_infos(
        dataset_cfg=data_cfg, class_names=class_names, data_path=a.data, save_path=a.data, workers=a.workers
    )
    db_path = a.data / DBINFOS
    with open(db_path, "rb") as f:
        dbinfos = pickle.load(f)  # nosec B301 - written by create_custom_infos above in this job
    padded = pad_dbinfos(dbinfos, class_names)
    with open(db_path, "wb") as f:
        pickle.dump(padded, f)
    counts = db_counts(padded, min_points_of(gt_sampling_cfg(cfg["DATA_CONFIG"]).get("PREPARE", {})))
    (a.data / "dbinfos_counts.json").write_text(json.dumps(counts, indent=1, sort_keys=True))
    for name in ("custom_infos_train.pkl", "custom_infos_val.pkl", DBINFOS):
        if not (a.data / name).exists():
            sys.exit(f"{name} was not written")
    print(json.dumps({"gt_database": counts}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

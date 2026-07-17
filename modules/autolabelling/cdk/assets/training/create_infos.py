#!/usr/bin/env python3
"""
create_infos.py — Generate OpenPCDet pickle info files for fine-tuning.

Must be run AFTER prepare_training_data.py. Creates:
  - /data/finetune/custom_infos_train.pkl
  - /data/finetune/custom_infos_val.pkl
  - /data/finetune/custom_dbinfos_train.pkl (GT database for augmentation)
  - /data/finetune/gt_database/ (GT object point clouds)

Usage:
    python3 create_infos.py
"""
import sys
import os
import numpy as np

# Monkey-patch
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'float'):
    np.float = float

sys.path.insert(0, "/data/openpcdet")
os.chdir("/data/openpcdet/tools")

from pathlib import Path
from easydict import EasyDict
import yaml

from pcdet.datasets.custom.custom_dataset import CustomDataset, create_custom_infos
from pcdet.utils import common_utils


def main():
    # Load our fine-tuning config
    config_path = "/data/configs/centerpoint_pai_finetune.yaml"
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    
    dataset_cfg = EasyDict(cfg['DATA_CONFIG'])
    class_names = cfg['CLASS_NAMES']
    data_path = Path(dataset_cfg.DATA_PATH)
    
    print(f"Data path: {data_path}")
    print(f"Class names: {class_names}")
    print(f"Checking directories...")
    
    for d in ['points', 'labels', 'ImageSets']:
        p = data_path / d
        if p.exists():
            count = len(list(p.iterdir()))
            print(f"  {d}/: {count} files")
        else:
            print(f"  {d}/: MISSING!")
            sys.exit(1)
    
    # Generate infos + GT database
    print("\nCreating infos...")
    create_custom_infos(
        dataset_cfg=dataset_cfg,
        class_names=class_names,
        data_path=data_path,
        save_path=data_path,
        workers=8,
    )
    
    # Verify output
    print("\nVerification:")
    for f in ['custom_infos_train.pkl', 'custom_infos_val.pkl', 'custom_dbinfos_train.pkl']:
        p = data_path / f
        if p.exists():
            size_mb = p.stat().st_size / (1024 * 1024)
            print(f"  ✓ {f}: {size_mb:.1f} MB")
        else:
            print(f"  ✗ {f}: MISSING")
    
    gt_db = data_path / 'gt_database'
    if gt_db.exists():
        count = len(list(gt_db.glob('*.bin')))
        print(f"  ✓ gt_database/: {count} files")
    
    print("\nDone!")


if __name__ == "__main__":
    main()

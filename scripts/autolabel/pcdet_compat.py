#!/usr/bin/env python3
"""pcdet_compat.py — run-time shims that run the pinned OpenPCDet for inference and training without changes to its
source.

This file applies no patch: the clone stays at the pinned commit with an empty git status, and the shims adapt it at
import time. No OpenPCDet (Apache-2.0) code is copied. The decision: docs/autolabel.md "Training" (OpenPCDet: shims,
not patches). What each shim adapts:

  DynamicPillarVFE:
  - fallback when torch_scatter is missing: install_torch_scatter_shim()
  inference and training:
  - argo2 import guard in datasets/__init__.py: install_argo2_stub()
  - np.int / np.float / np.bool, removed in numpy 1.24 (for example UPSAMPLE_STRIDES 0.5 in base_bev_backbone, and
    tools/train.py): install_numpy_aliases()
  - custom_dataset.get_label on an empty label file: patch_custom_dataset()
  - custom_dataset.create_groundtruth_database uses Path, which the module imports only in its __main__ block
    (create_infos.py builds the GT database with it): install_custom_dataset_path()
  - dataset.py retries frames without GT by recursion: the training data has no empty frames, and RECURSION_LIMIT
    raises the recursion limit.
  - database_sampler and a class that is missing from dbinfos or has 0 items: create_infos.py pads dbinfos with
    every class, and train_finetune.py removes the classes with 0 items from SAMPLE_GROUPS.
  - 9-column labels (with velocity) in custom_dataset: the labels keep 7 columns (get_infos also cuts to [:, :7]).
    patch_center_head_targets pads the regression targets with zeros to the prediction width (10, with vel), and
    train_finetune.py sets the velocity loss weight to 0. Without the padding, _reg_loss of CenterHead gets
    10 prediction columns and 8 mask columns.
  - torch.load(weights_only=False) in detector3d_template: not adopted, because pickle can run code. The initial
    weights are converted to a plain state_dict before use.
"""

from __future__ import annotations

import sys
import types

ARGO2_MODULE = "pcdet.datasets.argo2.argo2_dataset"
RECURSION_LIMIT = 10000  # the retry of a frame without GT recurses

# Aliases removed in numpy 1.24. The pinned OpenPCDet uses them in base_bev_backbone, database_sampler, box_utils and
# kitti_common.
_NUMPY_ALIASES = {"int": int, "float": float, "bool": bool}


def install_numpy_aliases(np_module=None) -> list[str]:
    """If np.int, np.float or np.bool is missing, set it to the built-in type. Return the names that it added."""
    if np_module is None:
        import numpy as np_module
    added = []
    for name, typ in _NUMPY_ALIASES.items():
        try:
            getattr(np_module, name)
        except AttributeError:
            setattr(np_module, name, typ)
            added.append(name)
    return added


def install_torch_scatter_shim() -> bool:
    """A torch_scatter substitute: only scatter_mean and scatter_max with dim=0, which DynamicPillarVFE uses.

    Return True if it added the substitute. It is differentiable, so training can use it (index_add_ /
    scatter_reduce).
    """
    try:
        import torch_scatter  # noqa: F401

        return False
    except Exception:
        pass
    import torch

    def _size(index, dim_size):
        return int(index.max().item()) + 1 if dim_size is None else int(dim_size)

    def scatter_mean(src, index, dim=0, dim_size=None):
        assert dim == 0, "shim supports dim=0 only"
        n = _size(index, dim_size)
        out = src.new_zeros((n,) + tuple(src.shape[1:]))
        out = out.index_add(0, index, src)
        cnt = torch.bincount(index, minlength=n).clamp_(min=1).to(src.dtype)
        return out / cnt.view(-1, *([1] * (src.dim() - 1)))

    def scatter_max(src, index, dim=0, dim_size=None):
        assert dim == 0, "shim supports dim=0 only"
        n = _size(index, dim_size)
        idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
        out = src.new_full((n,) + tuple(src.shape[1:]), float("-inf"))
        out = out.scatter_reduce(0, idx, src, reduce="amax", include_self=False)
        return out, None  # DynamicPillarVFE does not use argmax

    sys.modules["torch_scatter"] = types.SimpleNamespace(scatter_mean=scatter_mean, scatter_max=scatter_max)
    return True


def install_argo2_stub() -> bool:
    """Put an empty stand-in for argo2_dataset into sys.modules. Return True if it added it.

    The __init__ of pcdet.datasets imports every dataset, and argo2_dataset.py needs av2 and pandas. The pipeline does
    not use Argoverse 2.
    """
    if ARGO2_MODULE in sys.modules:
        return False
    try:
        import av2  # noqa: F401

        return False
    except ImportError:
        pass
    m = types.ModuleType(ARGO2_MODULE)

    class Argo2Dataset:  # noqa: D401 - placeholder only
        def __init__(self, *a, **k):
            raise RuntimeError("Argo2Dataset is stubbed out in autolabel (av2 not installed)")

    m.Argo2Dataset = Argo2Dataset
    sys.modules[ARGO2_MODULE] = m
    return True


def patch_custom_dataset(cls) -> bool:
    """CustomDataset.get_label: for an empty label file, return (0, 7) boxes and empty names.

    The original returns np.array([]), and [:, :7] then fails. cls is
    pcdet.datasets.custom.custom_dataset.CustomDataset (a fake of the same shape in the tests). A second call does
    nothing.
    """
    if getattr(cls.get_label, "_pai_patched", False):
        return False
    original = cls.get_label

    def get_label(self, idx):
        import numpy as np

        label_file = self.root_path / "labels" / ("%s.txt" % idx)
        if label_file.exists() and not label_file.read_text().strip():
            return np.zeros((0, 7), dtype=np.float32), np.array([], dtype=str)
        return original(self, idx)

    get_label._pai_patched = True
    cls.get_label = get_label
    return True


def install_custom_dataset_path(module) -> bool:
    """Give the custom_dataset module the name Path that create_groundtruth_database uses.

    At the pinned commit, the module imports pathlib.Path only under `if __name__ == '__main__'`, so a call from
    another module (create_infos.py) fails with NameError. module is pcdet.datasets.custom.custom_dataset (a fake in
    the tests). A module that has Path already is not changed.
    """
    if hasattr(module, "Path"):
        return False
    from pathlib import Path

    module.Path = Path
    return True


VEL_HEAD = "vel"


def patch_center_head_targets(cls) -> bool:
    """CenterHead.assign_target_of_single_head: pad the regression targets of GT without velocity with zeros.

    GT without velocity has 8 columns (x y z dx dy dz heading + class), and its regression targets have 8 columns
    (center 2 + center_z 1 + dim 3 + rot 2). The prediction width is the sum of out_channels of HEAD_ORDER: 10, with
    vel. The original code adds velocity to the targets only if gt_boxes has more than 9 columns, and the GT columns
    set the target width. With a vel head (centerpoint_pai_finetune_v3.yaml), regr * mask in _reg_loss then fails on
    a shape mismatch.
    Only the trailing vel head of HEAD_ORDER is padded. Any other width difference raises ValueError, so that training
    never uses wrong columns. The 0 in code_weights (train_finetune.py) cancels the loss of the padded targets. cls is
    a fake of the same shape in the tests. A second call does nothing.
    """
    if getattr(cls.assign_target_of_single_head, "_pai_patched", False):
        return False
    original = cls.assign_target_of_single_head

    def assign_target_of_single_head(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        ret_boxes = out[1]
        cfg = self.separate_head_cfg
        order = list(cfg.HEAD_ORDER)
        width = sum(int(cfg.HEAD_DICT[h]["out_channels"]) for h in order)
        have = int(ret_boxes.shape[-1])
        if have == width:
            return out
        vel = int(cfg.HEAD_DICT[VEL_HEAD]["out_channels"]) if VEL_HEAD in order else 0
        if not (order and order[-1] == VEL_HEAD and have == width - vel):
            raise ValueError(
                f"CenterHead targets have {have} columns, the heads {order} predict {width}; only a "
                f"trailing '{VEL_HEAD}' head can be padded (GT without velocity)"
            )
        full = ret_boxes.new_zeros(tuple(ret_boxes.shape[:-1]) + (width,))  # same dtype and device
        full[..., :have] = ret_boxes
        return (out[0], full, *out[2:])

    assign_target_of_single_head._pai_patched = True
    cls.assign_target_of_single_head = assign_target_of_single_head
    return True


def install(*, training: bool = False, model: bool = False) -> dict:
    """Call this before you import OpenPCDet, for inference and for training.

    training=True also patches CustomDataset and raises the recursion limit. model=True (training) also fixes the
    width of the CenterHead regression targets.
    """
    done = {
        "numpy_aliases": install_numpy_aliases(),
        "torch_scatter_shim": install_torch_scatter_shim(),
        "argo2_stub": install_argo2_stub(),
    }
    if training:
        if sys.getrecursionlimit() < RECURSION_LIMIT:
            sys.setrecursionlimit(RECURSION_LIMIT)
        from pcdet.datasets.custom import custom_dataset

        done["custom_dataset_get_label"] = patch_custom_dataset(custom_dataset.CustomDataset)
        done["custom_dataset_path"] = install_custom_dataset_path(custom_dataset)
    if model:  # training (train_finetune.py train). create_infos.py uses only the dataset and imports no model.
        from pcdet.models.dense_heads.center_head import CenterHead

        done["center_head_targets"] = patch_center_head_targets(CenterHead)
    return done

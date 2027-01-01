"""The checkpoint's action space, and Edge-LLM's output_trajectory as positions and rotations.

build makes only the TARGET class, without hydra. trajectory uses action_to_traj as R1's
sample_trajectories_from_data_with_vlm_rollout does. torch and alpamayo_r1 are imported inside the functions only: the
AlpaSim driver venv and the reference venv have them (docs/design/alpamayo-export.md D6, D7).
"""

from __future__ import annotations

import importlib

TARGET = "alpamayo_r1.action_space.unicycle_accel_curvature.UnicycleAccelCurvatureActionSpace"


def check_spec(spec) -> dict:
    if not isinstance(spec, dict) or spec.get("target") != TARGET or not isinstance(spec.get("params"), dict):
        raise ValueError(
            f"export.json action_space must be {{'target': {TARGET!r}, 'params': {{…}}}}, got {spec!r:.200}"
        )
    return spec


def build(spec):
    """Makes the TARGET class with the params of export.json."""
    spec = check_spec(spec)
    module, _, name = TARGET.rpartition(".")
    cls = getattr(importlib.import_module(module), name)
    return cls(**spec["params"])


def trajectory(space, accel_kappa, ego_history_xyz, ego_history_rot):
    """(positions (T, 3), rotations (T, 3, 3)) as numpy arrays, in the rig frame at t0."""
    import numpy as np
    import torch

    action = torch.as_tensor(np.asarray(accel_kappa, dtype=np.float32))
    n, dims = space.get_action_space_dims()
    if tuple(action.shape) != (n, dims):
        raise ValueError(f"output_trajectory has shape {tuple(action.shape)}, the action space takes ({n}, {dims})")
    hist_xyz = torch.as_tensor(np.asarray(ego_history_xyz, dtype=np.float32)).reshape(1, -1, 3)
    hist_rot = torch.as_tensor(np.asarray(ego_history_rot, dtype=np.float32)).reshape(1, -1, 3, 3)
    with torch.no_grad():
        xyz, rot = space.action_to_traj(action[None], hist_xyz, hist_rot)
    xyz, rot = xyz.float().cpu().reshape(-1, 3), rot.float().cpu().reshape(-1, 3, 3)
    if xyz.shape[0] != n or rot.shape[0] != n:
        raise ValueError(f"action_to_traj gave {xyz.shape[0]} positions and {rot.shape[0]} rotations, {n} expected")
    return xyz.numpy(), rot.numpy()

"""model.py: alpamayo_edge in AlpaSim's alpasim.models (docs/design/alpamayo-export.md D7).

It keeps Alpamayo1Model's input and output handling, so both drivers get the same input, and loads no PyTorch weights.
It stops before any inference when the AlpaSim internals, tree digests, SM or ready line do not match export.json.
An import does nothing: the AlpaSim driver-check imports the package without a GPU.
"""

from __future__ import annotations

import atexit
import logging
import os
import tempfile

from alpasim_driver.models.alpamayo1_model import Alpamayo1Model, AlpamayoBaseModel

from . import action_space, checks, edge_request, export_record, loop

logger = logging.getLogger(__name__)
DATA_DIR_ENV = "PAI_DRIVER_DATA_DIR"
DEFAULT_DATA_DIR = "/mnt/drivers/pai-data"


class _PassThroughProcessor:
    """apply_chat_template returns the messages unchanged (pai_action_loop does the tokenization)."""

    @staticmethod
    def apply_chat_template(messages, **_kwargs):
        return messages


class _Helper:
    """alpamayo_r1.helper's create_message, as the built-in driver. to_device keeps the history on the CPU."""

    def __init__(self, helper):
        self._helper = helper

    def create_message(self, *args, **kwargs):
        return self._helper.create_message(*args, **kwargs)

    @staticmethod
    def to_device(data, _device):
        return data


class _ActionSpaceModel:
    """A stand-in model that holds only the action_space that _init_common reads."""

    def __init__(self, space):
        self.action_space = space


class AlpamayoEdgeModel(Alpamayo1Model):
    """Alpamayo (1) on TensorRT Edge-LLM engines (the engines/ and runtime/ of one launch alpamayo-export run)."""

    @classmethod
    def _variant_init_kwargs(cls, model_cfg):
        # No CUDA-graph options: there is no PyTorch expert to capture here
        return {}

    @classmethod
    def from_config(cls, model_cfg, device, camera_ids, context_length, output_frequency_hz):
        record = export_record()
        err = checks.alpasim_errors(
            {"AlpamayoBaseModel": AlpamayoBaseModel, "Alpamayo1Model": Alpamayo1Model}, record.get("alpasim_ref", "?")
        )
        if err:
            raise RuntimeError("; ".join(err))
        return super().from_config(model_cfg, device, camera_ids, context_length, output_frequency_hz)

    def __init__(
        self,
        checkpoint_path,
        device,
        camera_ids,
        context_length=AlpamayoBaseModel.DEFAULT_CONTEXT_LENGTH,
        num_traj_samples=1,
        top_p=0.98,
        temperature=0.6,
        force_determinism=False,
        selection_strategy=None,
        max_num_distance_points=64,
        skip_first_n_distance_points=0,
    ):
        import torch
        from alpamayo_r1 import helper

        record = export_record()
        if num_traj_samples != 1:
            raise ValueError(
                f"alpamayo_edge returns one trajectory per step (num_trajectory_samples=1), not {num_traj_samples}"
            )
        x86, trees = record.get("x86") or {}, record.get("trees") or {}
        sm = x86.get("sm")
        engines = os.path.join(str(checkpoint_path), f"sm{sm}")
        runtime = os.environ.get(DATA_DIR_ENV) or DEFAULT_DATA_DIR
        err = checks.tree_errors(f"engines/sm{sm}", engines, trees.get(f"engines/sm{sm}")) + checks.tree_errors(
            "runtime", runtime, trees.get("runtime")
        )
        index = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability(index)
        if major * 10 + minor != sm:
            err.append(f"the GPU is SM{major * 10 + minor}, the engines are for SM{sm} (TYPES must be the export's)")
        if err:
            raise RuntimeError("; ".join(err))
        space = action_space.build(record.get("action_space"))
        seed = (record.get("loop") or {}).get("noise_seed")
        logger.info(
            "alpamayo_edge: starting pai_action_loop (engines %s, runtime %s, noise seed %s)", engines, runtime, seed
        )
        self._loop = loop.EdgeLoop(runtime, engines, seed, tensorrt=x86.get("tensorrt"), sm=sm, cuda_device=index)
        atexit.register(self._loop.close)
        logger.info("alpamayo_edge: %s", self._loop.ready)
        kwargs = {} if selection_strategy is None else {"selection_strategy": selection_strategy}
        self._init_common(
            model=_ActionSpaceModel(space),
            processor=_PassThroughProcessor(),
            helper_module=_Helper(helper),
            device=device,
            camera_ids=camera_ids,
            context_length=context_length,
            num_traj_samples=num_traj_samples,
            top_p=top_p,
            temperature=temperature,
            force_determinism=force_determinism,
            max_num_distance_points=max_num_distance_points,
            skip_first_n_distance_points=skip_first_n_distance_points,
            **kwargs,
        )
        self._space = space

    def _sampling(self) -> dict:
        # The same as the built-in driver, which passes no top_k (so 0).
        return {
            "temperature": self._temperature,
            "top_p": self._top_p,
            "top_k": 0,
            "max_generate_length": self.MAX_GENERATION_LENGTH,
        }

    def _run_inference(self, model_inputs, nav_text):
        import numpy as np
        import torch

        messages = model_inputs["tokenized_data"]  # the pass-through processor keeps the chat messages
        with tempfile.TemporaryDirectory(prefix="pai-edge-") as images:
            request, _info = edge_request.build(messages, model_inputs["ego_history_xyz"], self._sampling(), images)
            answer = self._loop.request(request)
        xyz, rot = action_space.trajectory(
            self._space,
            answer.get("output_trajectory"),
            model_inputs["ego_history_xyz"],
            model_inputs["ego_history_rot"],
        )
        # The form of the built-in driver: [batch=1, num_traj_sets=1, K=1, T, …]
        pred_xyz = torch.as_tensor(xyz)[None, None, None]
        pred_rot = torch.as_tensor(rot)[None, None, None]
        cot = np.empty((1, 1, 1), dtype=object)
        cot[0, 0, 0] = str(answer.get("output_text", ""))
        return pred_xyz, pred_rot, {"cot": cot}

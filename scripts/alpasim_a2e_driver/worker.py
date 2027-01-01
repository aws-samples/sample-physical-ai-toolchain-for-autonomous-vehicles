#!/usr/bin/env python3
"""worker.py — Alpamayo 2 Edge inference for the AlpaSim driver alpamayo2_edge (docs/design/alpamayo2-edge.md D13).

  worker.py --ckpt <dir>

The driver (pai_alpamayo2_edge.model, in AlpaSim's driver venv) starts it in the driver container with the Python of
the Alpamayo 2 Edge venv (upstream's uv.lock at A2E_REF: transformers 5.17.0, where AlpaSim's driver venv has 4.57.1)
and upstream's src/ on PYTHONPATH. It loads the model once from the local weights at A2E_REV, then answers one request
per driver step over the pipe of protocol.py: stdin the requests, the original stdout the answers. Everything else that
the libraries print goes to stderr (the driver's log). Each request is the rig of one step (the 22 frames of
frames.rig_frames, the ego history, the navigation text, the seed and the sampling settings). The worker builds
upstream's raw sample with samples.raw_from_frames (the layout of the bench's operator sets), checks it with upstream's
validate_sample, and runs upstream's prepare_model_inputs, predict and validate_predictions, as the bench does. The
answer: the candidates' positions and rotations in the rig frame at t0 ([K, 64, 3], [K, 64, 3, 3]) and their reasoning
texts. protocol.py and samples.py sit next to this file (scripts/alpasim_a2e_driver/a2e_driver.sh copies them). It
opens no socket and writes no file.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

WAYPOINTS = 64


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"a2e_{name}", Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cot_texts(cot) -> list[str]:
    out: list[str] = []

    def walk(x):
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)

    walk(cot)
    return out


def rig_from_request(header: dict, arrays: dict, names: tuple[str, ...]) -> dict:
    """Upstream camera name -> its (t_us, frame) list, from the request's camera list and its frames array
    ([22, H, W, 3], camera-major in the order of the list)."""
    frames, at, rig = arrays["frames"], 0, {}
    cams = header["cameras"]
    if [c["name"] for c in cams] != list(names):
        raise ValueError(f"the request's cameras {[c['name'] for c in cams]} are not upstream's {list(names)}")
    for c in cams:
        stamps = [int(t) for t in c["t_us"]]
        rig[c["name"]] = [(t, frames[at + k]) for k, t in enumerate(stamps)]
        at += len(stamps)
    if at != len(frames):
        raise ValueError(f"the request has {len(frames)} frames, its cameras name {at}")
    return rig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args(argv)
    protocol, samples = _load("protocol"), _load("samples")
    answers = os.fdopen(os.dup(1), "wb")  # the protocol's own copy of stdout; fd 1 goes to stderr
    os.dup2(2, 1)
    requests = sys.stdin.buffer
    import torch
    import transformers
    from alpamayo2_edge.checkpoint import load_model
    from alpamayo2_edge.helper import prepare_model_inputs, to_device
    from alpamayo2_edge.inference import _json_value, predict, validate_predictions
    from alpamayo2_edge.sample import CAMERA_PIXEL_BOUNDS, validate_sample

    t = time.perf_counter()
    model, _info = load_model(
        args.ckpt, device="cuda", dtype="bfloat16", attn_implementation="sdpa", local_files_only=True
    )
    protocol.send(
        answers,
        {
            "ready": True,
            "load_s": round(time.perf_counter() - t, 1),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
        },
    )
    names = tuple(name for _, name in samples.CAMERAS)
    while True:
        try:
            header, arrays = protocol.recv(requests)
        except EOFError:
            return 0
        try:
            raw = samples.raw_from_frames(
                rig_from_request(header, arrays, names),
                arrays["ego_history_xyz"],
                arrays["ego_history_rot"],
                header["nav_text"],
                int(header["t0_us"]),
                "alpasim",
                {"dataset": "AlpaSim rollout"},
                from_numpy=torch.from_numpy,
                pixel_bounds=CAMERA_PIXEL_BOUNDS,
            )
            validate_sample(raw)  # upstream's, at A2E_REF
            k = int(header["num_traj_samples"])
            settings = {
                "seed": int(header["seed"]),
                "top_p": float(header["top_p"]),
                "top_k": None,
                "temperature": float(header["temperature"]),
                "num_traj_sets": 1,
                "num_traj_samples": k,
                "max_generation_length": int(header["max_generation_length"]),
                "diffusion_kwargs": {"inference_step": int(header["diffusion_steps"])},
            }
            torch.cuda.synchronize()
            t = time.perf_counter()
            prepared = to_device(prepare_model_inputs(raw, model.config, model.tokenizer), device="cuda")
            xyz, rot, extra = predict(model, prepared, settings, "cuda")
            validate_predictions(xyz, rot, 1, k)
            torch.cuda.synchronize()
            infer_s = round(time.perf_counter() - t, 3)
            pos = xyz.detach().float().cpu().numpy().reshape(k, WAYPOINTS, 3)
            rots = rot.detach().float().cpu().numpy().reshape(k, WAYPOINTS, 3, 3)
            protocol.send(
                answers,
                {"ok": True, "infer_s": infer_s, "cot": cot_texts(_json_value(extra.get("cot")))},
                {"xyz": pos, "rot": rots},
            )
        except Exception as exc:  # one step's input or run; the driver reports it and stops the rollout
            protocol.send(answers, {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"})


if __name__ == "__main__":
    sys.exit(main())

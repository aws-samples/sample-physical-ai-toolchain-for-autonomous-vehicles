#!/usr/bin/env python3
"""harmonize.py — the Harmonizer step of launch nurec-render (runs in the NGC PyTorch container with --network none).

  harmonize.py --mode temporal|nontemporal --raw <parent of the per-camera PNG folders> --work <writable folder>
               --model <diffusion_harmonizer.pkl> --sha256 <pinned sha256> --report <harmonize.json>

It runs the upstream inference (src/ of NVIDIA/harmonizer, the cwd) as NVIDIA provides it, once per camera, into
<work>/<camera>_harmonized/.
  1. The .pkl weights are a pickle (torch.load): nothing loads them unless the sha256 matches the pin (else exit 3).
  2. The Cosmos video guardrail of cosmos-predict2 (content safety and face blur) checks every frame, and only frames
     that pass (blurred) stay. A blocked or failed camera's output is deleted (fail closed). Exit 4: the guardrail
     cannot be built, and the runner keeps only the renders. It never retries without the guardrail.
  3. temporal (default) conditions on the last 4 outputs (upstream --offset_list -1 -2 -3 -4). nontemporal is upstream
     --nontemporal. Both use the arguments of the upstream README (UPSTREAM_ARGS).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback

UPSTREAM_ARGS = ["--timestep", "250", "--resolution", "1024", "--use_sched"]
SUFFIX = "harmonized"
CHECKPOINTS = "checkpoints"  # default CHECKPOINTS_DIR of cosmos-predict2 (cwd = upstream src/)
# Each fails the camera. A copy of the video lines of GUARDRAIL_FAILED_CHECK in scripts/transfer_spec.py (the container
# gets only scripts/nurec_render/).
FAILED_CHECK = (
    "Failed to run safety classifier on frame_number",
    "No safety models found, returning safe",
    "No postprocessors found, returning original frames",
)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(report: str, out: dict) -> None:
    with open(report, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


def build_model(model_path: str):
    """Pix2Pix_Turbo with the upstream arguments and configuration."""
    import pix2pix_turbo_harmonizer as p
    import torch

    model = p.Pix2Pix_Turbo(
        pretrained_path=model_path,
        timestep=250,
        train_full_unet=True,
        freeze_vae=False,
        vae_skip_connection=False,
        use_sched=True,
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
    )
    return model


def guard_camera(presets, runner, out_dir: str) -> str:
    """Run the video guardrail on the frames in out_dir and overwrite them with the frames that pass. Returns pass or
    blocked. A FAILED_CHECK warning raises."""
    import numpy as np
    from imaginaire.utils import log  # the loguru logger of cosmos-predict2's guardrail modules
    from PIL import Image

    names = sorted(f for f in os.listdir(out_dir) if f.endswith(".png"))
    frames = np.stack([np.asarray(Image.open(os.path.join(out_dir, n)).convert("RGB")) for n in names])
    seen: list[str] = []
    sink = log.logger.add(
        lambda m: seen.append(m.record["message"]),
        level="WARNING",
        filter=lambda r: any(s in r["message"] for s in FAILED_CHECK),
    )
    try:
        done = presets.run_video_guardrail(frames, runner)
    finally:
        log.logger.remove(sink)
    if seen:
        raise RuntimeError(f"the video guardrail did not check every frame (upstream: {seen[0]})")
    if done is None:
        return "blocked"
    if getattr(done, "shape", None) != frames.shape:
        raise RuntimeError(f"the guardrail returned frames of shape {getattr(done, 'shape', None)}, not {frames.shape}")
    for n, img in zip(names, done):
        Image.fromarray(np.asarray(img, dtype=np.uint8)).save(os.path.join(out_dir, n))
    return "pass"


def causes(e: BaseException, depth: int = 4) -> str:
    """e and its causes, outermost first: a lazy import of transformers names the real failure only in its cause."""
    parts, seen = [], set()
    while e is not None and id(e) not in seen and len(parts) < depth:
        seen.add(id(e))
        parts.append(f"{type(e).__name__}: {e}")
        e = e.__cause__ or e.__context__
    return " <- ".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("temporal", "nontemporal"), required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args(argv)
    out: dict = {"mode": a.mode, "state": "failed", "guardrail": {"pipeline": "not built", "video": {}}, "cameras": {}}
    got = sha256(a.model)
    out["weights_sha256"] = got
    if got != a.sha256:
        out["reason"] = f"{os.path.basename(a.model)} sha256 {got} is not the pinned {a.sha256}: not loaded"
        write(a.report, out)
        print(out["reason"], file=sys.stderr)
        return 3
    sys.path.insert(0, os.getcwd())
    try:
        model = build_model(a.model)
        out["guardrail"]["pipeline"] = (
            "upstream: the Harmonizer pipeline as NVIDIA provides it; the runner's Cosmos video guardrail "
            "runs on every frame, fail closed"
        )
        from cosmos_predict2.auxiliary.guardrail.common import presets

        runner = presets.create_video_guardrail_runner(checkpoint_dir=CHECKPOINTS, offload_model_to_cpu=True)
    except Exception as e:  # noqa: BLE001  any failure to load upstream or the video guardrail: no guarded run
        out["state"] = "skipped"
        out["reason"] = f"the Harmonizer did not start with its video guardrail: {causes(e)}"[:2000]
        write(a.report, out)
        traceback.print_exc()  # harmonize.log gets the whole chain
        print(out["reason"], file=sys.stderr)
        return 4
    import inference_pix2pix_turbo_harmonizer as inf

    inf.Pix2Pix_Turbo = lambda **_: model  # upstream main() must not build the model again for each camera
    for cam in sorted(d for d in os.listdir(a.raw) if os.path.isdir(os.path.join(a.raw, d))):
        src, link = os.path.join(a.raw, cam), os.path.join(a.work, cam)
        # Upstream writes next to its input (<input>_harmonized), so link the input into a writable folder
        os.makedirs(link, exist_ok=True)
        frames = sorted(f for f in os.listdir(src) if f.endswith(".png"))
        for f in frames:
            if not os.path.lexists(os.path.join(link, f)):
                os.symlink(os.path.join(src, f), os.path.join(link, f))
        dst = f"{link}_{SUFFIX}"
        t0 = time.time()
        sys.argv = [
            "inference_pix2pix_turbo_harmonizer.py",
            "--input_image",
            link,
            "--model_path",
            a.model,
            "--model_identifier",
            SUFFIX,
            *UPSTREAM_ARGS,
        ] + (["--nontemporal"] if a.mode == "nontemporal" else [])
        try:
            inf.main()
            seconds = round(time.time() - t0, 1)
            verdict = guard_camera(presets, runner, dst)
        except Exception as e:  # noqa: BLE001  keep no output of that camera
            verdict = f"error: {type(e).__name__}: {e}"[:500]
            seconds = round(time.time() - t0, 1)
        if verdict != "pass":
            shutil.rmtree(dst, ignore_errors=True)
        out["guardrail"]["video"][cam] = verdict
        out["cameras"][cam] = {
            "frames": len(frames),
            "seconds": seconds,
            "ms_per_frame": round(1000 * seconds / max(len(frames), 1), 1),
            "guardrail": verdict,
        }
        print(f"harmonize: {cam} {len(frames)} frame(s) in {seconds} s, guardrail {verdict}", flush=True)
        write(a.report, {**out, "state": "running"})
    out["state"] = "done"
    write(a.report, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

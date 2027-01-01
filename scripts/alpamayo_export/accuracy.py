"""accuracy.py: the accuracy check of Alpamayo (1), the PyTorch reference side (docs/design/alpamayo-export.md D6).

  accuracy.py prepare --clips FILE --revision REV --out DIR
      Runs in the NVlabs/alpamayo venv, with the HF token (PhysicalAI-AV is gated). Reads each clip with
      load_physical_aiavdataset (t0_us = T0_US, PhysicalAIAVDatasetInterface(revision=REV)). Writes the camera frames
      as PNG (lossless), the ego history and the logged future to <clip>.npz, and the shapes to <clip>.json (on the
      instance only). Stops if a clip is not readable.
  accuracy.py reference --checkpoint DIR --data DIR --clips FILE --seed N --out FILE
      Runs in the same venv, offline (HF_HUB_OFFLINE=1). BF16 and sdpa, greedy text (top_k=1), one trajectory sample
      (the same as alpamayo1 in AlpaSim). The diffusion noise changes with the seed, so it runs twice, with SEED and
      SEED+1 (reference / reference_seed2). Writes JSONL with one line per clip and side (the predicted and logged xy,
      the reasoning text). A clip that fails gets error in its line.
  accuracy.py exported --wheel WHL --runtime DIR --engines DIR --data DIR --clips FILE --seed N --out FILE
                       --loop-out FILE --log FILE
      Runs in the same venv, for the exported side (design D6). Imports loop.py, edge_request.py and action_space.py
      from the plugin wheel (build_plugin.py), so it uses the same code as the AlpaSim driver. Checks the tree digests
      (D11), starts runtime/bin/pai_action_loop once with --noise-seed N, and sends one request per clip, made from
      the output of helper.create_message and the ego history. The action space of the checkpoint turns
      output_trajectory (acceleration and curvature) into positions. The settings are the same as the reference
      (greedy, the same maximum length). Adds one line per clip to --out (side exported, the seconds of one request).
      Writes the ready line and the result of the maps check to --loop-out, and the stderr of the loop to --log.
  accuracy.py settings                                                   The reference settings (one line, kept in
                                                                         the params of run.json).
  accuracy.py compare --per-clip FILE --clips FILE [--loop FILE] --out FILE
      Standard library only. Computes ADE / FDE (3.0 s and 6.4 s, xy, m) per side, the difference between the 2 seeds
      (seed_spread), the difference between the exported side and the reference (delta), the agreement of the
      reasoning text (the exact-match rate after special tokens and white space are normalised, and the difflib
      similarity), and the time of one request (latency_ms; the value on this instance type, not on Thor). There is
      no pass threshold (status measured; question 3 of the design). Prints
      "<status> <measured clips> <clips> <status of the exported side>".
The values made from PhysicalAI-AV (frames, trajectories, text, metrics) are confidential under the terms of the
dataset. They must not leave runs/alpamayo-export/<run>/accuracy/ and the desktop (and they do not go into run.json).
"""

from __future__ import annotations

import argparse
import copy
import difflib
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time

SCHEMA, VERSION = "physical-ai/alpamayo-accuracy", 2
# load_physical_aiavdataset's default t0 (µs) and step, read at the pinned revision
T0_US = 5_100_000
STEP_S = 0.1
# ADE / FDE horizons: name -> steps
HORIZONS = {"3s": 30, "6_4s": 64}
# Also in the run.json params and the summary.json settings
SETTINGS = {
    "top_p": 0.98,
    "top_k": 1,
    "temperature": 0.6,
    "num_traj_samples": 1,
    "max_generation_length": 256,
    "attn_implementation": "sdpa",
    "dtype": "bfloat16",
    "t0_us": T0_US,
}
SIDES = ("reference", "reference_seed2")
EXPORTED = "exported"
METRICS = tuple(f"{m}_{h}" for h in HORIZONS for m in ("ade", "fde"))
# Special tokens such as <|cot_start|>, removed before the texts are compared
_SPECIAL = re.compile(r"<\|[^|<>]{1,64}\|>")


def exported_sampling() -> dict:
    """The request settings of the exported side (the same as the reference: greedy text, the same maximum length)."""
    return {
        "temperature": SETTINGS["temperature"],
        "top_p": SETTINGS["top_p"],
        "top_k": SETTINGS["top_k"],
        "max_generate_length": SETTINGS["max_generation_length"],
    }


def read_clips(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [c for c in f.read().split() if c]


# --- prepare / reference (the NVlabs/alpamayo venv; torch, numpy and PIL are imported only here) -------------------
def prepare(clips: list[str], revision: str, out: str) -> None:
    import numpy as np
    import physical_ai_av
    from PIL import Image
    from alpamayo_r1.load_physical_aiavdataset import load_physical_aiavdataset

    print(f"physical_ai_av revision={revision}", flush=True)
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface(revision=revision)
    for clip in clips:
        data = load_physical_aiavdataset(clip, t0_us=T0_US, avdi=avdi)
        frames = data["image_frames"].cpu().numpy()  # [cameras, frames, 3, H, W]
        if frames.dtype != np.uint8 or frames.ndim != 5:
            raise SystemExit(
                f"{clip}: image_frames {frames.dtype} {frames.shape}, expected uint8 [cameras, frames, 3, H, W]"
            )
        d = os.path.join(out, clip)
        os.makedirs(d, exist_ok=True)
        for c in range(frames.shape[0]):
            for t in range(frames.shape[1]):
                Image.fromarray(frames[c, t].transpose(1, 2, 0)).save(os.path.join(d, f"c{c:02d}_f{t:02d}.png"))
        arrays = {k: data[k].cpu().numpy() for k in ("ego_history_xyz", "ego_history_rot", "ego_future_xyz")}
        np.savez(os.path.join(out, f"{clip}.npz"), **arrays)
        with open(os.path.join(out, f"{clip}.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "clip": clip,
                    "t0_us": T0_US,
                    "frames": list(frames.shape),
                    **{k: list(v.shape) for k, v in arrays.items()},
                },
                f,
            )
        print(f"{clip}: frames {list(frames.shape)}", flush=True)


def _sample(data: str, clip: str):
    import numpy as np
    import torch
    from PIL import Image

    with open(os.path.join(data, f"{clip}.json"), encoding="utf-8") as f:
        meta = json.load(f)
    cams, steps = meta["frames"][:2]
    frames = np.stack(
        [
            np.stack(
                [
                    np.asarray(Image.open(os.path.join(data, clip, f"c{c:02d}_f{t:02d}.png"))).transpose(2, 0, 1)
                    for t in range(steps)
                ]
            )
            for c in range(cams)
        ]
    )
    arrays = np.load(os.path.join(data, f"{clip}.npz"), allow_pickle=False)
    return meta, torch.from_numpy(frames), {k: torch.from_numpy(arrays[k]) for k in arrays.files}


def reference(checkpoint: str, data: str, clips: list[str], seed: int, out: str) -> None:
    import numpy as np
    import torch
    from alpamayo_r1 import helper
    from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1

    # pin: local-path — the checked checkpoint on the instance (ckpt_check.py)
    config = AlpamayoR1.config_class.from_pretrained(checkpoint)
    config.attn_implementation = SETTINGS["attn_implementation"]  # R1 asks for flash-attention 2 (lock: sdist only)
    # pin: local-path
    model = AlpamayoR1.from_pretrained(checkpoint, config=config, dtype=torch.bfloat16).to("cuda").eval()
    processor = helper.get_processor(model.tokenizer)
    with open(out, "w", encoding="utf-8") as f:
        for clip in clips:
            meta, frames, arrays = _sample(data, clip)
            gt = arrays["ego_future_xyz"].reshape(-1, 3)[:, :2].tolist()
            try:
                messages = helper.create_message(frames.flatten(0, 1))
                inputs = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=False,
                    continue_final_message=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                model_inputs = helper.to_device(
                    {
                        "tokenized_data": inputs,
                        "ego_history_xyz": arrays["ego_history_xyz"],
                        "ego_history_rot": arrays["ego_history_rot"],
                    },
                    "cuda",
                )
            except Exception as e:  # keep the reason in the clip's line
                for side in SIDES:
                    f.write(
                        json.dumps({"clip": clip, "side": side, "t0_us": meta["t0_us"], "error": repr(e)[:300]}) + "\n"
                    )
                continue
            for side, s in zip(SIDES, (seed, seed + 1)):
                rec = {"clip": clip, "side": side, "seed": s, "t0_us": meta["t0_us"]}
                try:
                    torch.manual_seed(s)
                    torch.cuda.manual_seed_all(s)
                    t = time.monotonic()
                    # R1 pops input_ids out of tokenized_data: a copy per seed keeps the input the same
                    seed_inputs = {**model_inputs, "tokenized_data": copy.copy(model_inputs["tokenized_data"])}
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                            data=seed_inputs,
                            top_p=SETTINGS["top_p"],
                            top_k=SETTINGS["top_k"],
                            temperature=SETTINGS["temperature"],
                            num_traj_samples=SETTINGS["num_traj_samples"],
                            max_generation_length=SETTINGS["max_generation_length"],
                            return_extra=True,
                        )
                    rec["seconds"] = round(time.monotonic() - t, 3)
                    rec["pred_xy"] = pred_xyz.float().cpu().numpy().reshape(-1, 3)[:, :2].tolist()
                    rec["gt_xy"] = gt
                    rec["cot"] = str(np.asarray(extra["cot"]).reshape(-1)[0])
                except Exception as e:
                    rec["error"] = repr(e)[:300]
                f.write(json.dumps(rec) + "\n")
                f.flush()
            print(f"{clip}: done", flush=True)


def exported(
    wheel: str, runtime: str, engines: str, data: str, clips: list[str], seed: int, out: str, loop_out: str, log: str
) -> None:
    sys.path.insert(0, wheel)  # from the plugin wheel (zip): the same bytes that the AlpaSim driver uses
    import pai_alpamayo_edge as edge
    from alpamayo_r1 import helper
    from pai_alpamayo_edge import action_space, checks, edge_request, loop

    record = edge.export_record()
    x86, trees = record.get("x86") or {}, record.get("trees") or {}
    err = checks.tree_errors("engines/sm120", engines, trees.get("engines/sm120")) + checks.tree_errors(
        "runtime", runtime, trees.get("runtime")
    )
    if err:
        raise SystemExit("; ".join(err))
    space = action_space.build(record.get("action_space"))
    info = {"wheel": os.path.basename(wheel), "seed": seed, "status": "failed"}
    try:
        with open(log, "ab") as lf, open(out, "a", encoding="utf-8") as f:
            t = time.monotonic()
            lp = loop.EdgeLoop(runtime, engines, seed, tensorrt=x86.get("tensorrt"), sm=x86.get("sm"), stderr=lf)
            info.update(ready=lp.ready, start_seconds=round(time.monotonic() - t, 3), maps_check="passed")
            try:
                for clip in clips:
                    meta, frames, arrays = _sample(data, clip)
                    rec = {"clip": clip, "side": EXPORTED, "seed": seed, "t0_us": meta["t0_us"]}
                    try:
                        messages = helper.create_message(frames.flatten(0, 1))
                        with tempfile.TemporaryDirectory(prefix="pai-edge-") as images:
                            request, req_info = edge_request.build(
                                messages, arrays["ego_history_xyz"], exported_sampling(), images
                            )
                            t = time.monotonic()
                            answer = lp.request(request)
                            rec["seconds"] = round(time.monotonic() - t, 3)
                        xyz, _rot = action_space.trajectory(
                            space, answer.get("output_trajectory"), arrays["ego_history_xyz"], arrays["ego_history_rot"]
                        )
                        rec["pred_xy"] = xyz[:, :2].tolist()
                        rec["gt_xy"] = arrays["ego_future_xyz"].reshape(-1, 3)[:, :2].tolist()
                        rec["cot"] = str(answer.get("output_text", ""))
                        prompt = str(answer.get("formatted_complete_request", ""))
                        rec["request"] = {**req_info, "prompt_has_cot_start": "<|cot_start|>" in prompt}
                    except loop.LoopError as e:  # the loop stopped (the maps check too): the run ends at this clip
                        rec["error"] = repr(e)[:300]
                        f.write(json.dumps(rec) + "\n")
                        raise
                    except Exception as e:
                        rec["error"] = repr(e)[:300]
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(f"{clip}: exported done", flush=True)
                info["status"] = "ran"
            finally:
                lp.close()
    except loop.LoopError as e:
        info["error"] = repr(e)[:300]
        if "is mapped from outside" in str(e):
            info["maps_check"] = "failed"
        raise SystemExit(f"pai_action_loop: {e}")
    finally:
        with open(loop_out, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1)


# --- compare (standard library only) -------------------------------------------------------------------------------
def metrics(pred: list, gt: list) -> dict[str, float]:
    """The ADE / FDE (m) of the predicted xy against the logged future (every 0.1 s, from the step after t0)."""
    out = {}
    for name, n in HORIZONS.items():
        if len(pred) < n or len(gt) < n:
            raise ValueError(f"{len(pred)} predicted and {len(gt)} logged steps, {n} needed for {name}")
        d = [math.dist(p[:2], g[:2]) for p, g in zip(pred[:n], gt[:n])]
        out[f"ade_{name}"] = sum(d) / n
        out[f"fde_{name}"] = d[-1]
    return out


def _stats(values: list[float]) -> dict | None:
    return {"mean": statistics.fmean(values), "p50": statistics.median(values), "max": max(values)} if values else None


def _difference(a: dict[str, dict], b: dict[str, dict], clips: list[str]) -> tuple[dict, int]:
    """(mean / abs_mean / abs_max of b − a per metric, the number of clips that both measured)."""
    both = [c for c in clips if c in a and c in b]
    out = {}
    for m in METRICS:
        d = [b[c][m] - a[c][m] for c in both]
        out[m] = (
            {
                "mean": statistics.fmean(d),
                "abs_mean": statistics.fmean(abs(x) for x in d),
                "abs_max": max(abs(x) for x in d),
            }
            if d
            else None
        )
    return out, len(both)


def normalise_text(text: str) -> str:
    return " ".join(_SPECIAL.sub(" ", text or "").split())


def text_agreement(ref: dict[str, str], exp: dict[str, str], clips: list[str]) -> dict | None:
    both = [c for c in clips if c in ref and c in exp]
    if not both:
        return None
    pairs = [(normalise_text(ref[c]), normalise_text(exp[c])) for c in both]
    return {
        "n": len(both),
        "exact_rate": sum(a == b for a, b in pairs) / len(pairs),
        "similarity_mean": statistics.fmean(difflib.SequenceMatcher(None, a, b).ratio() for a, b in pairs),
    }


def _percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(records: list[dict], clips: list[str], loop_info: dict | None = None) -> dict:
    per: dict[str, dict[str, dict]] = {s: {} for s in (*SIDES, EXPORTED)}
    texts: dict[str, dict[str, str]] = {s: {} for s in per}
    seconds: list[float] = []
    errors = []
    for r in records:
        if r.get("side") not in per or r.get("clip") not in clips:
            continue
        try:
            if r.get("error"):
                raise ValueError(r["error"])
            per[r["side"]][r["clip"]] = metrics(r["pred_xy"], r["gt_xy"])
            texts[r["side"]][r["clip"]] = str(r.get("cot", ""))
            if r["side"] == EXPORTED and isinstance(r.get("seconds"), (int, float)):
                seconds.append(float(r["seconds"]))
        except (KeyError, TypeError, ValueError) as e:
            errors.append({"clip": r["clip"], "side": r["side"], "error": str(e)[:300]})
    sides = {s: {m: _stats([v[m] for v in per[s].values()]) for m in METRICS} for s in SIDES}
    spread, paired = _difference(per[SIDES[0]], per[SIDES[1]], clips)
    measured = len(per[SIDES[0]])
    ran = any(r.get("side") == EXPORTED for r in records)
    n_exp = len(per[EXPORTED])
    exported = {
        "status": "measured" if n_exp else ("failed" if ran or loop_info else "not_run"),
        "n_measured": n_exp,
        **{m: _stats([v[m] for v in per[EXPORTED].values()]) for m in METRICS},
        "loop": loop_info,
    }
    delta, n_delta = _difference(per[SIDES[0]], per[EXPORTED], clips)
    return {
        "schema": SCHEMA,
        "v": VERSION,
        "status": "measured" if measured else "failed",
        "settings": SETTINGS,
        "horizons_s": {h: n * STEP_S for h, n in HORIZONS.items()},
        "n_clips": len(clips),
        "n_measured": measured,
        "n_paired": paired,
        **sides,
        "seed_spread": spread,
        EXPORTED: exported,
        "delta": delta if n_delta else None,
        "n_delta": n_delta,
        "text": text_agreement(texts[SIDES[0]], texts[EXPORTED], clips),
        "latency_ms": (
            {"p50": _percentile(seconds, 0.5) * 1000, "p95": _percentile(seconds, 0.95) * 1000, "n": len(seconds)}
            if seconds
            else None
        ),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--clips", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("reference")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--clips", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("exported")
    for k in ("wheel", "runtime", "engines", "data", "clips", "out", "loop-out", "log"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--seed", type=int, required=True)
    sub.add_parser("settings")
    p = sub.add_parser("compare")
    p.add_argument("--per-clip", required=True)
    p.add_argument("--clips", required=True)
    p.add_argument("--loop")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare(read_clips(a.clips), a.revision, a.out)
    elif a.cmd == "reference":
        reference(a.checkpoint, a.data, read_clips(a.clips), a.seed, a.out)
    elif a.cmd == "exported":
        exported(a.wheel, a.runtime, a.engines, a.data, read_clips(a.clips), a.seed, a.out, a.loop_out, a.log)
    elif a.cmd == "settings":
        print(" ".join(f"{k}={v}" for k, v in SETTINGS.items()))
    else:
        records = []
        if os.path.exists(a.per_clip):
            with open(a.per_clip, encoding="utf-8") as f:
                records = [json.loads(line) for line in f if line.strip()]
        loop_info = None
        if a.loop and os.path.exists(a.loop):
            with open(a.loop, encoding="utf-8") as f:
                loop_info = json.load(f)
        doc = summarize(records, read_clips(a.clips), loop_info)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
        print(f"{doc['status']} {doc['n_measured']} {doc['n_clips']} {doc[EXPORTED]['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

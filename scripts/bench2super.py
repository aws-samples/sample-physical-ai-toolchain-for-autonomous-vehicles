#!/usr/bin/env python3
"""Times one LoRA training step of Alpamayo 2 Super on a synthetic batch of the right shape (no data loading).

Only LoRA on the VLM: the release has the VLM's losses only, a frozen VLM gives no gradient, and the whole VLM with its
AdamW state does not fit one GPU.
Writes the JSON at --out, also {"ok": false, "error": ...} on a failure.
"""

import argparse, json, math, os, time, traceback
import torch


HISTORY_WAYPOINTS = 16  # _HISTORY_TRAJECTORY_WAYPOINTS of alpamayo2_super/config.py


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build_synthetic_batch(model, bs, device):
    cfg = model.config
    vlm_cfg = model.vlm.config
    text_cfg = getattr(vlm_cfg, "text_config", vlm_cfg)
    traj_ids = cfg.traj_ids

    # About a real sequence's length. fuse_traj_tokens needs exactly each trajectory's tokens as placeholders.
    seq_len = 1024
    n_hist, n_fut = cfg.tokens_per_history_traj, cfg.tokens_per_future_traj
    input_ids = torch.randint(100, min(text_cfg.vocab_size, 150000), (bs, seq_len), device=device)
    input_ids[:, 10 : 10 + n_hist] = traj_ids["history_pad"]
    input_ids[:, 200] = traj_ids["future_start"]
    input_ids[:, 201 : 201 + n_fut] = traj_ids["future_pad"]
    input_ids[:, 201 + n_fut] = traj_ids["future_end"]

    attention_mask = torch.ones_like(input_ids)
    tokenized = {"input_ids": input_ids, "attention_mask": attention_mask}

    def straight(first, last):  # a vehicle that drives 10 m/s straight on at 10 Hz: [B, n_traj, T, 3] and its rotations
        x = torch.arange(first, last + 1, device=device, dtype=torch.float32)
        xyz = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], dim=-1)
        rot = torch.eye(3, device=device).expand(len(x), 3, 3)
        return xyz.expand(bs, 1, -1, -1).clone(), rot.expand(bs, 1, -1, -1, -1).clone()

    # 16 history waypoints ending at the origin, then 64 future ones (6.4 s)
    hist_xyz, hist_rot = straight(1 - HISTORY_WAYPOINTS, 0)
    fut_xyz, fut_rot = straight(1, 64)
    traj_data = {
        "ego_history_xyz": hist_xyz,
        "ego_history_rot": hist_rot,
        "ego_future_xyz": fut_xyz,
        "ego_future_rot": fut_rot,
    }
    labels_mask = torch.ones_like(input_ids, dtype=torch.bool)
    return tokenized, traj_data, labels_mask


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="lora", choices=["lora"])
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--ckpt", default=os.path.expanduser("~/ckpt/a2s"))
    ap.add_argument("--out", default="/home/ubuntu/result2.json")
    return ap.parse_args()


def main(args):
    res = {"mode": args.mode, "bs": args.bs, "steps_target": args.steps}
    try:
        from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super
    except Exception:
        from alpamayo2_super.models import alpamayo2_super as m2

        Alpamayo2Super = getattr(m2, "Alpamayo2Super", None) or getattr(m2, "Alpamayo2SuperModel")

    log(f"loading checkpoint from {args.ckpt}")
    t0 = time.time()
    # pin: local-path — args.ckpt is a local directory (alpamayo2super_bench.sh got it with --revision "$A2S_REV")
    model = Alpamayo2Super.from_pretrained(args.ckpt, torch_dtype=torch.bfloat16)
    res["load_s"] = round(time.time() - t0, 1)
    log(f"loaded in {res['load_s']}s")

    n_params = sum(p.numel() for p in model.parameters())
    res["total_params"] = n_params
    log(f"total params: {n_params / 1e9:.2f}B")

    device = "cuda"
    from peft import LoraConfig, get_peft_model

    model.requires_grad_(False)  # the expert has no loss in forward()
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    # Gradient checkpointing on the VLM, as the model has none. With the base frozen, the inputs of the checkpointed
    # layers must require a gradient.
    model.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.vlm.enable_input_require_grads()
    model.vlm = get_peft_model(model.vlm, lcfg)
    log("LoRA applied to vlm (r=16, qkvo), gradient checkpointing on")

    model = model.to(device)
    model.train()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    res["trainable_params"] = trainable
    log(f"trainable: {trainable / 1e9:.3f}B ({100 * trainable / n_params:.1f}%)")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    tokenized, traj_data, labels_mask = build_synthetic_batch(model, args.bs, device)

    log("starting steps")
    times, losses = [], []
    for i in range(args.steps):
        torch.cuda.synchronize()
        t = time.time()
        out = model(tokenized_data=tokenized, traj_data=traj_data, labels_mask=labels_mask)
        loss = out.loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t
        times.append(dt)
        losses.append(float(loss))
        log(f"step {i + 1}/{args.steps}: {dt:.2f}s loss={losses[-1]:.4f}")

    if not all(math.isfinite(x) for x in losses):
        raise RuntimeError(f"the loss is not finite: {losses}")
    steady = times[len(times) // 2 :]
    res["sec_per_step"] = round(sum(steady) / len(steady), 2)
    res["all_step_times"] = [round(x, 2) for x in times]
    res["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    res["gpu_count"] = torch.cuda.device_count()
    res["gpu_name"] = torch.cuda.get_device_name(0)
    res["ok"] = True
    log(f"RESULT sec/step={res['sec_per_step']} peak_mem={res['peak_mem_gb']}GB")
    return res


if __name__ == "__main__":
    args = parse_args()
    try:
        r = main(args)
        json.dump(r, open(args.out, "w"), indent=1)
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        json.dump({"ok": False, "error": err[-3000:]}, open(args.out, "w"), indent=1)

#!/usr/bin/env python3
"""
train_finetune.py — Launch CenterPoint fine-tuning on PAI NCore data.

Prerequisites:
  1. prepare_training_data.py → /data/finetune/{points,labels,ImageSets}
  2. create_infos.py → /data/finetune/{custom_infos_*.pkl, gt_database/}

Usage:
    # Single GPU (sufficient for ~2,000 frames)
    python3 train_finetune.py

    # Multi-GPU (4x L4)
    python3 train_finetune.py --gpus 4

    # Resume from checkpoint
    python3 train_finetune.py --resume /data/finetune/output/ckpt/checkpoint_epoch_15.pth
"""
import argparse
import os
import sys
import subprocess

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size per GPU")
    parser.add_argument("--extra-tag", default="pai_finetune", help="Experiment tag")
    args = parser.parse_args()

    config = "/data/configs/centerpoint_pai_finetune.yaml"
    pretrained = "/data/weights/centerpoint_nuscenes.pth"
    openpcdet_dir = "/data/openpcdet"
    
    # Build command
    if args.gpus > 1:
        cmd = [
            "python3", "-m", "torch.distributed.launch",
            f"--nproc_per_node={args.gpus}",
            f"{openpcdet_dir}/tools/train.py",
        ]
    else:
        cmd = [
            "python3", f"{openpcdet_dir}/tools/train.py",
        ]
    
    cmd += [
        "--cfg_file", config,
        "--batch_size", str(args.batch_size * args.gpus),
        "--epochs", str(args.epochs),
        "--extra_tag", args.extra_tag,
        "--pretrained_model", pretrained,
        "--workers", "8",
    ]
    
    if args.resume:
        cmd += ["--ckpt", args.resume]
    
    print(f"Command: {' '.join(cmd)}")
    print(f"Config: {config}")
    print(f"Pre-trained: {pretrained}")
    print(f"GPUs: {args.gpus}")
    print(f"Batch size: {args.batch_size} × {args.gpus} = {args.batch_size * args.gpus}")
    print(f"Epochs: {args.epochs}")
    print()
    
    # Set environment
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(args.gpus))
    
    # Launch training
    os.chdir(f"{openpcdet_dir}/tools")
    # list args (shell=False); operator-run training CLI, args from argparse, env is os.environ
    # plus a computed CUDA_VISIBLE_DEVICES. No shell, no untrusted input (ARCC BSC1).
    result = subprocess.run(cmd, env=env)  # nosec B603  # list args, operator-provided args  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit,python.lang.security.audit.dangerous-subprocess-use-tainted-env-args
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()

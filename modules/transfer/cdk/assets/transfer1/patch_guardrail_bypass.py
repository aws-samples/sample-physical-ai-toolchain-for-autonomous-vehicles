#!/usr/bin/env python3
"""
patch_guardrail_bypass.py — Apply --disable_guardrail patches to Cosmos Transfer 1
==================================================================================

Patches transfer.py and transfer_multiview.py to add a --disable_guardrail flag
that skips Llama-Guard + blocklist guardrail checks. Required when the Cosmos-Guardrail1
checkpoint is excluded from the AMI to save ~52 GB disk.

Usage:
    python3 patch_guardrail_bypass.py /path/to/cosmos-transfer1

The script is idempotent — safe to run multiple times.
"""
import sys
import os


def patch_file(filepath: str, description: str) -> bool:
    """Apply guardrail bypass patch to a Cosmos Transfer 1 inference script."""
    if not os.path.exists(filepath):
        print(f"  SKIP: {filepath} not found")
        return False

    with open(filepath, "r") as f:
        content = f.read()

    if "disable_guardrail" in content:
        print(f"  SKIP: {description} already patched")
        return False

    # --- Patch 1: Add --disable_guardrail argument ---
    parse_args_line = "    cmd_args = parser.parse_args()"
    disable_guardrail_arg = """    parser.add_argument(
        "--disable_guardrail",
        action="store_true",
        help="Disable all guardrail safety checks (use when Llama-Guard not available)",
    )
"""

    if parse_args_line not in content:
        print(f"  WARN: Could not find parser.parse_args() in {description}")
        print(f"        Manual patch may be needed")
        return False

    content = content.replace(parse_args_line, disable_guardrail_arg + parse_args_line)

    # --- Patch 2: Pass disable_guardrail to pipeline constructors ---
    old_guardrail_line = "offload_guardrail_models=cfg.offload_guardrail_models,"
    new_guardrail_line = '''offload_guardrail_models=cfg.offload_guardrail_models,
            disable_guardrail=getattr(cfg, "disable_guardrail", False),'''

    if old_guardrail_line in content:
        content = content.replace(old_guardrail_line, new_guardrail_line, 1)
    else:
        print(f"  WARN: Could not find offload_guardrail_models line in {description}")

    # For multiview, also look for save_input_noise pattern
    save_input_noise_line = "save_input_noise=cfg.save_input_noise,"
    new_save_input_noise = '''save_input_noise=cfg.save_input_noise,
            disable_guardrail=getattr(cfg, "disable_guardrail", False),'''

    if save_input_noise_line in content and new_guardrail_line not in content:
        content = content.replace(save_input_noise_line, new_save_input_noise)

    # --- Patch 3: Add offload_tokenizer=True for multiview (prevents OOM on single L40S) ---
    if "transfer_multiview" in description:
        offload_network_line = "offload_network=cfg.offload_diffusion_transformer,"
        offload_tokenizer_line = "offload_tokenizer=True,"
        if offload_network_line in content and offload_tokenizer_line not in content:
            content = content.replace(
                offload_network_line,
                offload_network_line + "\n        " + offload_tokenizer_line
            )
            print(f"  OK: Added offload_tokenizer=True to multiview pipeline")

    with open(filepath, "w") as f:
        f.write(content)

    print(f"  OK: {description} patched")
    return True


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} /path/to/cosmos-transfer1")
        sys.exit(1)

    repo_dir = sys.argv[1]
    inference_dir = os.path.join(repo_dir, "cosmos_transfer1", "diffusion", "inference")

    if not os.path.isdir(inference_dir):
        print(f"ERROR: {inference_dir} not found")
        sys.exit(1)

    print(f"Applying guardrail bypass patches to {repo_dir}")

    patched = 0
    if patch_file(os.path.join(inference_dir, "transfer.py"), "transfer.py (single-view)"):
        patched += 1
    if patch_file(os.path.join(inference_dir, "transfer_multiview.py"), "transfer_multiview.py (multiview)"):
        patched += 1

    print(f"\nDone: {patched} file(s) patched")

    # Verify syntax
    for fname in ["transfer.py", "transfer_multiview.py"]:
        fpath = os.path.join(inference_dir, fname)
        if os.path.exists(fpath):
            try:
                compile(open(fpath).read(), fpath, "exec")
                print(f"  {fname} syntax OK")
            except SyntaxError as e:
                print(f"  {fname} SYNTAX ERROR: {e}")
                sys.exit(1)


if __name__ == "__main__":
    main()

# Design: NVIDIA Alpamayo export to NVIDIA TensorRT Edge-LLM

This record gives the decisions behind `pai launch alpamayo-export`, which exports NVIDIA Alpamayo
(`nvidia/Alpamayo-R1-10B`) or a fine-tune to TensorRT Edge-LLM ONNX and SM120 engines. For the steps, see
[Exported Alpamayo](../nurec-alpasim-extras.md#exported-alpamayo).

Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep them in
the artifacts bucket and on the desktop ([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

## Decisions

### D1. One G7e host

One run on one G7e instance does the export, the engines, the accuracy check and the plugin. Engines are tied to the
GPU and the TensorRT version, so they build on SM120, the G7e GPU that runs the plugin in NVIDIA AlpaSim.

### D2. Checkpoint check

A fine-tune comes only from `datasets/alpamayo/`. `ckpt_check.py` checks its files and config before third-party code
reads it, because the exporter loads the config with `trust_remote_code=True` and the reference instantiates its
`_target_` values.

### D3. Export

The export runs offline in a hash-locked venv. An engine build from the ONNX must use the same Edge-LLM release and the
`engine_build` options of `export.json`, because the custom-op schemas and plugins are specific to each release.

### D4. Base-model files

The runner stages only the non-weight files of the Qwen3-VL base model, because the exporter reads only its config,
processor and tokenizer. `ckpt_check.py base` refuses a snapshot with another file or an `auto_map`.

### D5. Engines on the AWS GPU

The graphs use Edge-LLM's custom ops, which TensorRT runs with Edge-LLM's plugin library, so the check runs engines
built from the same ONNX. The runner builds Edge-LLM with the pinned CUDA 13 and TensorRT, because the prebuilt wheel
libraries are for Ubuntu 24.04, not the 22.04 DLAMI.

### D6. Accuracy check

`--eval-clips` compares the engines with the PyTorch reference. The reference runs two seeds, because the diffusion
noise differs between the sides, so read `delta` next to `seed_spread`.

### D7. Runtime tree and driver plugin

The plugin's native files are one tree, `runtime/`, because the driver venv has CUDA 12 only and the accuracy check
runs the same bytes. `--write-plugin` needs `--eval-clips`, so the uploaded loop has passed its maps check. The driver
subclasses AlpaSim's `Alpamayo1Model` ([appendix](#appendix-upstream-facts-at-the-pins)).

### D8. Closed-loop comparison

Compare the plugin with `--driver alpamayo1` on the same `--scene-ids` and `--types`.

### D9. Writes and the token

The stage writes only `runs/stage=alpamayo-export/`. On the instance, only `--eval-clips` uses the HF token. The launch
still needs one.

### D10. Licence, data and the pin step

`onnx/` and `engines/sm120/` hold `LICENSE.OpenMDW-1.1` and a `NOTICE`. `runtime/`, a private copy of NVIDIA's
TensorRT and CUDA libraries, uploads only with `--write-plugin`. `run.json` holds no per-sample value, because the
lineage graph copies it. When `EDGE_LLM_REF`, `EDGE_LLM_VERSION` or `ALPAMAYO_R1_REF` moves, the pin step:

1. Runs the `command` of `ALPAMAYO_EXPORT_LOCK` with `-o export-requirements.txt`, then keeps only the target wheels'
   hashes, as the lock's header says.
2. Checks the [upstream facts](#appendix-upstream-facts-at-the-pins).
3. Reads the CUDA and TensorRT apt versions into `[apt]`.
4. Records each licence, or for one that it cannot settle sets `ALPAMAYO_EXPORT_BLOCKED` (refuses every export) or
   `ALPAMAYO_REFERENCE_BLOCKED` (refuses `--eval-clips`) in `stages.py` and the runner. Both are empty when all are
   settled.

Then run [check 1](#checks-after-deployment).

### D11. One tree digest

One module, `tree_digest.py`, writes and checks the `SHA256SUMS` of each tree, so the producer and the checker cannot
drift. `--alpamayo-checkpoint-sha256` takes the digest that
`python3 scripts/alpamayo_export/ckpt_check.py digest <dir>` prints.

### D12. Billing guards and Spot

`[stages.alpamayo-export] guard_min` sets the guard ([limits.md](../limits.md)). A lost instance relaunches once (on
direct EC2, only while `pai launch` follows the run) and runs again from the top, because every step can run again. A
run without `--eval-clips` costs about $1 on `g7e.4xlarge`.

## Checks after deployment

Keep the values private.

1. No `FALLBACK_LINES` line offline.
2. Peak host memory below 128 GiB.
3. Edge-LLM and the loop build for SM120.
4. On a straight clip, `output_trajectory` lies on the logged path.
5. Record the image tokens and the `<|cot_start|>` prefix.
6. `delta` against `seed_spread`.
7. The reference installs with `--no-dev` and runs with SDPA on SM120.
8. The `runtime/` maps check passes.
9. The plugin starts within 900 s, its loop within 600 s.
10. Plugin against `alpamayo1`.
11. A fine-tune exports.

## Questions for your deployment

1. Your legal team checks your use of an export
   ([licences and legal](../organisation-rollout.md#licences-and-legal)).
2. Your legal team clears an export trained on PhysicalAI-AV for a device.
3. You set the pass thresholds from check 6.
4. You decide who may write `datasets/alpamayo/`.
5. Your legal team confirms the copy of NVIDIA's libraries in `runtime/`.

## Appendix: upstream facts at the pins

At `ALPASIM_REF`: the `AlpamayoBaseModel` and `Alpamayo1Model` methods of
`scripts/alpamayo_export/plugin/pai_alpamayo_edge/checks.py`. At `EDGE_LLM_REF`: the custom ops, `action_inference`,
and the two expected lines that `FALLBACK_LINES` leaves out:

- `[Visual] Neither preprocessor_config.json nor processor_config.json found`
- `AutoConfig.from_pretrained failed … falling back to raw config.json`

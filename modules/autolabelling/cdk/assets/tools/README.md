# autolabelling/tools

Developer-only exploration and benchmarking scripts. **NOT** deployed
to Lambda or ECS at runtime — these are local-exec utilities for
manually inspecting NCore output data formats and validating
inference outputs.

- `download_hf_clips.py` — pull clips from HuggingFace for local dev
- `explore_ncore.py` — inspect NCore V4 zarr structure and fields
- `generate_visuals.py` — render point-cloud overlays for visual QA
- `infer_clip.py` — run inference on a single clip locally
- `run_benchmark.py` — measure training/serving throughput

Referenced by NAME (in comments) from `ncore_gt_converter.py`,
`ncore_to_openpcdet.py`, and `run_benchmark.py` — do not move or
rename files without updating those references.

Scripts retained as reference material.

# The NVIDIA AlpaSim driver `a2e_robotics_1cam`

The code in this folder runs NVIDIA Alpamayo 2 Edge for Robotics (`nvidia/Alpamayo2-Edge-Robotics`, code
`NVlabs/alpamayo2-edge-robotics`) as an AlpaSim closed-loop driver on `camera_front_wide_120fov`. It runs with the
NVIDIA Omniverse NuRec renderer only. For the commands and the rules of `--a2er-mode` and `--a2er-instruction`, see
[Alpamayo 2 Edge for Robotics](../../docs/nurec-alpasim-extras.md#alpamayo-2-edge-for-robotics-research-or-evaluation-only).

## Licence

The code is under Apache-2.0. The weights are under the NVIDIA OneWay Noncommercial License
([THIRD_PARTY_LICENSES.md](../../THIRD_PARTY_LICENSES.md)). Use the driver and its outputs for research or evaluation
only, not commercially. Each run records `licence_use research-only`.

Third-party licences apply, [NVIDIA's dataset terms](../../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.

## How it runs

As for the [Alpamayo 2 Edge driver](../alpasim_a2e_driver/README.md), the driver container holds two parts:

- `plugin/pai_a2e_robotics/`: a pure-Python driver plugin in AlpaSim's venv. `steps.py` picks the frames, decides
  when to predict and converts the waypoints. It loads no weights.
- `worker.py`: upstream's `WaypointPolicy` in its own venv, from the `uv.lock` at `A2ER_REF`. It reads one request
  per prediction from a pipe (`protocol.py`).

`a2er_driver.sh` builds both parts and downloads the weights at `A2ER_REV`. The model sees real metres: the plugin
divides scene metres by the scale of `data_info.json`, 1.0 when it states none.

## The two modes

- `indoor` (the default) follows `--a2er-instruction`. It keeps a frame after 0.25 m of movement or a 15-degree turn.
  AlpaSim drives the ego as a car, so the plugin makes each turn an arc with a radius of at least 0.5 m real and 4.3
  scene metres.
- `offroad` drives to a point 4 m ahead on AlpaSim's route, and keeps a frame for each 0.25 m of path.

The worker predicts when a call keeps a frame, and again when the held plan is 2 s old or has ended.

## Outputs

The run writes `driver/a2e_robotics/`: `config.json` (the mode, instruction and scale), `steps.jsonl` (one line for
each prediction, with the waypoints) and `frames/` (each kept frame).

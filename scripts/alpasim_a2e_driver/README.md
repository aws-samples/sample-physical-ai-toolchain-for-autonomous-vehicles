# The NVIDIA AlpaSim driver `alpamayo2_edge`

The code in this folder runs NVIDIA Alpamayo 2 Edge (`nvidia/Alpamayo2-Edge`) as an AlpaSim closed-loop driver. For
the operator steps, see [Alpamayo 2 Edge](../../docs/nurec-alpasim-extras.md#alpamayo-2-edge). For the design, see
[docs/design/alpamayo2-edge.md](../../docs/design/alpamayo2-edge.md).

Plan a run on the front wide camera of an NVIDIA Omniverse NuRec scene:

```bash
pai launch alpasim --driver alpamayo2_edge_1cam --nurec-run <nurec-run-id>
```

`--driver alpamayo2_edge` drives all six cameras.

## How it runs

The model needs another `transformers` version than AlpaSim's driver, so the driver container holds two parts:

- `plugin/pai_alpamayo2_edge/`: a pure-Python driver plugin in AlpaSim's Python environment. It loads no weights.
- `worker.py`: the model, from the `uv.lock` of `NVlabs/alpamayo2-edge` at `A2E_REF`. It reads one request per step
  from a pipe (`protocol.py`).

`a2e_driver.sh` builds both parts and downloads the weights at `A2E_REV`, or the last checkpoint of
`--a2e-checkpoint-run`. Then the steps of a [custom driver](../../docs/nurec-alpasim-extras.md#6-custom-drivers-plugins)
apply. The pinned AlpaSim has its own `alpamayo2_edge` config, so this plugin's model and six-camera config have the
name `pai_alpamayo2_edge`.

## Outputs

The run writes `driver/alpamayo2_edge/`: `rig.json` (the camera map and the pins) and `steps.jsonl` (the navigation
and reasoning text of each step).

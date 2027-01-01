# Runbook: NVIDIA AlpaSim fails on an NVIDIA Omniverse NuRec scene

Use this runbook when `pai launch alpasim --nurec-run <nurec-run-id>` or `--scene-usdz s3://…` fails on a scene that
`pai launch nurec` made.

Third-party licences apply, [NVIDIA's dataset terms](../../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.

## Symptom

- The plan refuses the run with an `ERROR:` line.
- `pai runs watch alpasim/<run-id>` ends with `exit=1`, and the log (`pai runs logs alpasim/<run-id>`) has a `FAIL` or
  `INCOMPLETE` line.
- The run succeeds, but the car stops on the way (step 5), or the map metrics are missing (step 4).

## Cause

The scene lacks something that the driver or an option needs. The message names it:

| Message (abridged) | Fix |
|---|---|
| `… needs the cameras …, which this scene does not have` | Step 3 |
| `FAIL: --driver … takes frames of at least 576x320` | Use `--driver alpamayo2_edge_1cam`, or `vavam` for research only ([licences](../../THIRD_PARTY_LICENSES.md)) |
| `no artifacts/ or usd-out/last.usdz under …` | Step 1 |
| `… needs a scene of your own` | Remove the option that the message names |
| `… differs from this checkout` | Step 2 |
| `FAIL: START_OFFSET_US=…` | Set `--start-offset-us` to at least the minimum in the message |
| `FAIL: map check of …` | Read the `FAIL <rule>` line above it, then step 4 |
| `FAIL MAP_DIRS: the scene already has clipgt/` | Remove `--scene-map`: the scene has its own map |
| `FAIL ROUTE_SNAP: …` | Step 5 |
| `TRAFFIC=catk needs a map …`, `missing metric 'offroad'` | Add a map (step 4) |

## Steps

1. Check that the NuRec run has the scene:

    ```bash
    pai runs files nurec/<nurec-run-id> | grep 'last.usdz'
    ```

    If the command prints nothing, the NuRec run did not finish. Follow
    [nurec-retry-aux-s3.md](nurec-retry-aux-s3.md).

2. If the deployed scripts differ from your checkout, deploy them:

    ```bash
    pai infra deploy PhysicalAiAutoBase
    ```

    If you drive with `alpasim-drive` on the desktop, also refresh the desktop:

    ```bash
    pai desktop refresh
    ```

3. If the scene lacks cameras, compare what the driver needs with the cameras that the message lists:

    | Driver | Cameras |
    |---|---|
    | NVIDIA Alpamayo with four cameras, such as `alpamayo1_5` | Front wide, front tele, cross left and cross right |
    | `alpamayo2_edge` | The same four, rear left and rear right |
    | `vavam` and the `_1cam` drivers | Front wide |

    Then do one of these:

    - Use a driver that needs one camera, such as `--driver alpamayo1_5_1cam`.
    - Run NuRec again without `--cameras`. For your own NVIDIA NCore data, give `--dataset-s3` in place of `--clip-id`.
      A NuRec run has only the cameras of its source.

    ```bash
    pai launch nurec --clip-id <clip-id>
    ```

4. If a map is missing or fails its check, prepare an OpenDRIVE map as
   [map input](../nurec-alpasim-extras.md#8-map-input-for-nurec-scenes) says. Check it with the start of the run before
   you launch. For a scene from your own drives:

    ```bash
    aws s3 cp s3://<artifacts-bucket>/<full-key-of-last.usdz> last.usdz
    pai map check --scene-usdz last.usdz --scene-map <map.xodr> --start-offset-us <us>
    ```

    Check: the command prints `PASS`. Check an NVIDIA PhysicalAI-AV scene on the desktop only, and do not copy it.

5. If the route snaps, the recorded path passes close to itself, and AlpaSim can take the later part for the current
   one. Start later with `--start-offset-us`, or reconstruct a time window without that part.

6. Launch again with the same command and the fix.

    Check: `pai runs watch alpasim/<run-id>` ends with `exit=0`.

## Prevention

- Run NuRec with the default cameras.
- Deploy `PhysicalAiAutoBase` after each change to `scripts/`.
- Check a map with `pai map check` before you launch.

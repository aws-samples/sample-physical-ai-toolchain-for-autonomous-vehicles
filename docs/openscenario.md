# OpenSCENARIO scenarios in NVIDIA AlpaSim

Script the other road users in an NVIDIA Omniverse NuRec scene with an OpenSCENARIO XML file, for example a lead car
that brakes. [esmini](https://github.com/esmini/esmini) turns the file into paths, and vehicles of the scene follow
them. To write a scenario from a description in words, see [scenario-builder.md](scenario-builder.md).

## Running it

You need:

- A NuRec scene (`--nurec-run` or `--scene-usdz`) with a road map, in its USDZ or from
  [`--scene-map`](nurec-alpasim-extras.md#8-map-input-for-nurec-scenes).
- An OpenSCENARIO file that uses only the [accepted elements](design/openscenario.md#subset). See the examples in
  `scripts/openscenario_examples/`.

The run uses EC2, the default, not `--backend batch`. It builds esmini first, which adds a few minutes. Third-party
licences apply, [NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.

1. Choose a vehicle of the scene for each road user in the file ([Binding tracks](#binding-tracks)). Here, `Lead` takes
   the vehicle with track ID 4.
2. Check the file on your computer:

   ```bash
   .venv/bin/python -I scripts/openscenario.py check scripts/openscenario_examples/lead_brake.xosc --tracks Lead:4
   ```

   Check: it prints `PASS`. This checks the file only. The run checks the scene after its GPU instance starts.

3. Upload it:

   ```bash
   aws s3 cp scripts/openscenario_examples/lead_brake.xosc s3://<artifacts-bucket>/datasets/scenarios/lead_brake.xosc
   ```

4. Run it:

   ```bash
   pai launch alpasim --nurec-run <id> --openscenario s3://<artifacts-bucket>/datasets/scenarios/lead_brake.xosc \
     --openscenario-tracks Lead:4
   ```

   Check: the run folder has `openscenario/report.json`. If the run stops before esmini, read
   `openscenario/prepare.json`.

A batch or library item takes `openscenario:` and `openscenario_tracks:`, with one scene and no `length_s`
([example](../scripts/alpasim_library.example.yaml)).

## Binding tracks

Each road user of the file takes the place of one vehicle of the scene (a track), because NuRec draws only what it
reconstructed. On the desktop:

1. List the tracks of a scene, `/mnt/runs/stage=nurec/…/last.usdz`:

   ```bash
   python3 -I scripts/scene_edit_usdz.py assets <scene.usdz>
   ```

2. Choose a track that:
   - is `CONTROLLABLE` and has a vehicle label,
   - ends 1 m or more from where it starts, and moves faster than 2 m/s at least once,
   - drives forward (along its x axis),
   - is not in `--exclude-objects`.

3. Check the binding. `--start-us <us>` sets another start:

   ```bash
   .venv/bin/python -I scripts/openscenario.py prepare <scene.usdz> scripts/openscenario_examples/cut_in.xosc \
     --tracks Cutter:4 --driver <driver> --work /tmp/osc
   ```

   Check: it prints `prepare PASS`. `prepare` refuses a scene whose map comes from `--scene-map`. For that scene, check
   the map with `pai map check`.

### When the events can start

At the start of a run, the vehicle follows the recording before the driver takes over (the force-GT window). Put the
events after that:

| Driver | Seconds |
|---|---|
| NVIDIA Alpamayo 2 Edge | 2.4 |
| VaVAM | 3 |
| `a2e_robotics_1cam` | 4 |
| The other drivers | 1.7 |

## Limits

- The scripted road users do not react to the driver.
- The checks refuse a map with a `+lat_0`/`+lon_0` geoReference. Move it into the frame of the scene first
  ([supplier maps](nurec-alpasim-extras.md#supplier-maps)).
- The AlpaSim instance builds esmini (MPL-2.0) and never pushes it. Its compiled-in `ControllerALKS_R157SM`
  (EUPL-1.2) is for your legal team ([THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md)).

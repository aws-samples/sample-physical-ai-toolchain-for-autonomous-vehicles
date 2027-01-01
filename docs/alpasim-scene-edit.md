# NVIDIA AlpaSim scene edit

Change an NVIDIA Omniverse NuRec scene for one simulation in NVIDIA AlpaSim: swap the look of an object, remove objects,
or tell the driver where to go. The scene itself stays as it is.

| To | Add to `--scene-edit` | On the desktop, with `SCENE_EDIT=1` |
|---|---|---|
| Give object 4 the look of asset 12 | `--asset-swap 4:12` | `ASSET_SWAP=4:12` |
| Change the size of the assets, 0.1 to 10, default 1 (NuRec scenes only) | `--asset-swap-scale <factor>` | `ASSET_SWAP_SCALE=<factor>` |
| Remove objects from the traffic and the images | `--exclude-objects 107,106` | `EXCLUDE_OBJECTS=107,106` |
| Give an `alpamayo1_5*` driver one instruction for the whole run, up to 160 characters | `--nav-text "Turn left in 40m"` | Not available |

- An asset is an object that
  [`--harvest`](nurec-alpasim-extras.md#2-asset-harvester--usdz-repackaging-pai-launch-nurec---harvest) harvested.
- An object that you swap or remove must end 1 m or more from where it starts.
- To make NVIDIA Alpamayo follow the instruction more strictly, use `--driver alpamayo1_5_cfg_guidance`. It needs about
  60 GB of GPU memory (G7e types).
- To see an edit on the recorded path, add `--ego logged`. `--renderer recorded` takes no swap or removal.

Third-party licences apply, [NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.
For an NVIDIA scene, find and check the objects on the desktop.

## Find and check the objects

1. On the desktop, install the tool:

   ```bash
   pai-install alpasim-scene-edit
   ```

2. List the objects and the assets, then check your edit:

   ```bash
   python3 ~/.cache/pai-scene-edit/scene_edit_usdz.py assets <scene.usdz>
   python3 ~/.cache/pai-scene-edit/scene_edit_usdz.py check <scene.usdz> --swap 4:12 --exclude 107
   ```

   Check: `check` prints no problem. For an NVIDIA scene, do not skip this: a run only logs a warning when the ID of a
   removed object is wrong.

## Run a scene edit

Each run builds its own AlpaSim image, which adds GPU time. It runs on EC2, the default, not with `--backend batch`.
Plan an edit of a harvested scene:

```bash
pai launch alpasim --scene-edit --driver alpamayo1_5 \
  --scene-usdz s3://<artifacts-bucket>/runs/stage=nurec/dt=<dt>/run_id=<id>/repackaged/repackaged.usdz \
  --asset-swap 4:12 --exclude-objects 107 --nav-text "Turn left in 40m"
```

Check: `run.json` of the run records the edit and the patch.

A [batch item](nurec-alpasim-extras.md#4-batch-runs-pai-launch-alpasim-batch) takes the same fields. Quote
`asset_swap: "4:12"`, because YAML 1.1 reads `4:12` as a number.

To drive the edited scene yourself, use `alpasim-drive` on the desktop. Its outputs stay in `~/drives/`:

```bash
SCENE_EDIT=1 ASSET_SWAP=4:12 alpasim-drive --usdz s3://<artifacts-bucket>/runs/stage=nurec/dt=<dt>/run_id=<id>/repackaged/repackaged.usdz
```

The edit is an [AlpaSim patch](alpasim-patches.md) of this sample.

## Checks after deployment

Run one asset swap on a NuRec scene with `--ego logged`, and one `alpasim-drive` with `SCENE_EDIT=1`. Check: the run
passes `edit_assets`, each swapped object fits the scene in size and look, and the drive starts with the edit.

# NVIDIA AlpaSim patches

This page is for people who change this repository. It lists the changes that the sample makes to NVIDIA AlpaSim, and
shows how to change or remove one.

The sample runs AlpaSim at one pinned commit (`ALPASIM_REF`,
[pinned-dependencies.md](pinned-dependencies.md#alpasim)), with the patches of `scripts/patches/`.
The patched files stay under Apache-2.0. Each one says that Amazon modified it, and
[scripts/patches/NOTICE](../scripts/patches/NOTICE) lists them.

## The patches

| Patch | Runs that get it | What it does |
|---|---|---|
| `alpasim-0fceec9e-wrong-lane.patch` | Every run at the pin | Wraps the heading difference of the `wrong_lane` scorer to (-π, π] |
| `alpasim-0fceec9e-ftheta-rectify.patch` | Every run at the pin | Lets the rectifier take a camera with only its pixel-to-angle polynomial |
| `alpasim-0fceec9e-video-model-cameras.patch` | `--renderer omnidreams`, `--renderer sim-auto` | Logs the camera calibration |
| `alpasim-0fceec9e-harmonizer.patch` | `--harmonizer` | Asks NVIDIA Omniverse NuRec for its Harmonizer on each frame |
| `alpasim-0fceec9e-scene-edit.patch` | `--scene-edit`, `--renderer recorded`, and with the next patch | Adds the [scene edit](alpasim-scene-edit.md) and the recorded frames |
| `alpasim-0fceec9e-logged-history.patch` | `--ego logged` with `alpamayo1`, `alpamayo1_5*` or `alpamayo2` | Seeds the ego history with the recorded poses. It goes on after the scene-edit patch |

## How a run gets them

The patches are part of the AlpaSim image. A run whose image is not in the cache builds it, which adds GPU time. Each
run with the scene-edit patch builds its own. The first world-model or `--harmonizer` run stores its image for the later
ones, but with `read_only = true` under `[tools.cache]`, each of these runs builds it.

Check: the run log prints `AlpaSim patches: …`.

**At another AlpaSim commit** (`ALLOW_UNPINNED=1`), a run skips the first two patches, and a run with `--harmonizer`
stops.

**A harness candidate**
([gate a component](pinned-dependencies.md#gate-a-component-of-the-flywheel-spec-before-the-deploy)) brings its
own patches. At another commit, it cannot use `--harmonizer`. Deploy its patches before it runs:

```bash
pai infra deploy PhysicalAiAutoBase
```

**NVIDIA AlpaGym** has its own AlpaSim pin (`ALPAGYM_ALPASIM_REF`), without these patches. The test of its checkpoint,
`pai launch alpasim --alpagym-run <run-id>`, has them.

## Change or remove a patch

The patches that every run gets are the list `ALPASIM_PATCHES`, in `pins/pins.toml` and in `scripts/alpasim_patches.sh`.
They are for the commit `ALPASIM_PATCHES_BASE`.

- **Remove one of these two:** remove its file, its tests, its entry in both lists, and its lines here, in `NOTICE` and
  in `THIRD_PARTY_LICENSES.md`.
- **Remove one of the other four:** only together with its feature.

Test the patches with an AlpaSim clone at the pin. Check: no test fails or skips.

```bash
ALPASIM_CLONE=<alpasim-clone> .venv/bin/python -m pytest tests/test_alpasim_patches.py tests/test_alpasim_scene_edit.py tests/test_alpasim_log_replay.py
```

### Regenerate the scene-edit patch

1. Clone AlpaSim at `SCENE_EDIT_BASE` (`pai pins show SCENE_EDIT_BASE`), and apply the patch:

   ```bash
   git clone https://github.com/NVlabs/alpasim.git
   cd alpasim
   git checkout <SCENE_EDIT_BASE>
   git apply <repo>/scripts/patches/alpasim-0fceec9e-scene-edit.patch
   ```

2. Edit `src/`, then write and test the patch:

   ```bash
   git add -A src/
   git diff --cached src/ > <repo>/scripts/patches/alpasim-0fceec9e-scene-edit.patch
   ALPASIM_CLONE=$PWD <repo>/.venv/bin/python -m pytest <repo>/tests/test_alpasim_scene_edit.py <repo>/tests/test_alpasim_log_replay.py
   ```

3. In the clone, run AlpaSim's `test_scene_edit.py`, `test_nav_text_override.py` and `test_validation.py`.

To move the patch to another `ALPASIM_REF`:

1. Port it as `alpasim-<first 8 of the commit>-scene-edit.patch`.
2. Change its name in `SCENE_EDIT_PATCH_NAME` of `scripts/scene_edit.sh`, on this page, in `NOTICE`, in
   `THIRD_PARTY_LICENSES.md` and in the tests.
3. Run `make test`.

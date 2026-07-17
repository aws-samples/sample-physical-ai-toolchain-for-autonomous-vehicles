# AlpaSim runtime patches

The AlpaSim runtime is **not vendored** into this repository. At deploy time
`bootstrap.sh` clones the upstream project, pins it to a specific commit, and
applies the patch in this directory. This keeps the repo free of redistributed
upstream source so it can ship under MIT-0.

## Upstream

| | |
|---|---|
| Project | NVIDIA AlpaSim |
| Repo | <https://github.com/NVlabs/alpasim> |
| License | Apache-2.0 |
| Pinned commit | `a5767fd37512638fba93c5aeef6dbfb03038ef94` (`a5767fd`, "Sync to public repo 03/04/2026") |

The pin is the single source of truth in `bootstrap.sh` (`ALPASIM_COMMIT`). The
patch file name encodes the same short SHA so the binding is explicit.

## What `alpasim-a5767fd.patch` contains

A single `git apply`-able diff against the pinned commit covering 22 files:

- **19 modifications** to upstream Apache-2.0 files (IDP runtime extensions:
  Fixer hooks, asset swap, bbox overlay alignment, eval scorers, manual driver).
- **3 new IDP-authored files** under `src/runtime/alpasim_runtime/services/`
  (`fixer_service.py`, `fixer_pb2.py`, `fixer_pb2_grpc.py`) — added as new files.

The patch reproduces the previously-vendored `patched-files/` overlay
byte-for-byte; no functional behavior changed in this conversion.

## How to regenerate (after bumping the pin or changing a patch)

```bash
# 1. Clone the upstream at the (new) pinned commit
git clone --filter=blob:none https://github.com/NVlabs/alpasim.git /tmp/alpasim-upstream
cd /tmp/alpasim-upstream
git checkout <PINNED_COMMIT>

# 2. Apply the current patch, make your edits under src/, then:
git add -A src/
git diff --cached src/ > /path/to/modules/alpasim/cdk/assets/patches/alpasim-<PINNED_COMMIT>.patch

# 3. Verify it applies cleanly on a pristine checkout
git reset --hard <PINNED_COMMIT> && git clean -fdx
git apply --check patches/alpasim-<PINNED_COMMIT>.patch
```

If you bump the commit, update `ALPASIM_COMMIT` in `bootstrap.sh`, rename the
patch file to match, and update the table above.

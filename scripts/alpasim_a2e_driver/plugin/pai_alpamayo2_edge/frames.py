"""The Alpamayo 2 Edge rig from AlpaSim's camera frames (docs/design/alpamayo2-edge.md D13).

The model reads six cameras and 22 frames: front wide and front tele at -2, -1, -0.5, -0.1 and 0 s, the cross and rear
cameras at -1, -0.1 and 0 s (scripts/alpamayo2edge/samples.py, the profile of upstream's loader). AlpaSim gives every
camera the same number of frames (its newest CONTEXT_LENGTH), so the driver asks for 2 s of frames at 10 Hz and picks
one frame per offset here: the newest frame at or before t0 + offset and less than FRAME_WINDOW_US before it,
the rule of upstream's loader. A frame that is missing is an error, never a resampled frame.

A slot without a rendered camera gets a source (slots):
  rendered   the camera of the same name;
  crop       front tele from a centre crop of the rendered front wide camera (CROP_FRACTION of its width and height,
             scaled back to its size);
  uniform    a grey frame of the front wide camera's size, at its picked times.
Front wide must be rendered. Standard library, numpy and Pillow only: the AlpaSim driver venv and the tests run it.
"""

from __future__ import annotations

from typing import Any

# (AlpaSim logical ID, upstream camera ID, upstream camera name), in upstream's _CAMERAS order (camera-major)
CAMERAS = (
    ("camera_cross_left_120fov", 0, "CAMERA_CROSS_LEFT_120FOV"),
    ("camera_front_wide_120fov", 1, "CAMERA_FRONT_WIDE_120FOV"),
    ("camera_cross_right_120fov", 2, "CAMERA_CROSS_RIGHT_120FOV"),
    ("camera_rear_left_70fov", 3, "CAMERA_REAR_LEFT_70FOV"),
    ("camera_rear_right_70fov", 5, "CAMERA_REAR_RIGHT_70FOV"),
    ("camera_front_tele_30fov", 6, "CAMERA_FRONT_TELE_30FOV"),
)
FRONT_WIDE, FRONT_TELE = "camera_front_wide_120fov", "camera_front_tele_30fov"
FRONT_OFFSETS_US = (-2_000_000, -1_000_000, -500_000, -100_000, 0)
OTHER_OFFSETS_US = (-1_000_000, -100_000, 0)
FRAME_WINDOW_US = 100_000
FRAME_INTERVAL_US = 100_000
# The fewest frames per camera that the rig needs: 2 s at 10 Hz and the frame of t0. The driver configs ask for more,
# so the oldest frame of the first plan has margin (docs/design/alpamayo2-edge.md D13)
CONTEXT_LENGTH = 21
# Front tele (30 degrees) from front wide (120 degrees) with an angle-linear (f-theta) lens: 30 / 120 of the width.
# A pinhole camera of hfov h needs tan(15 deg) / tan(h / 2) instead (settings.json tele_crop_fraction)
CROP_FRACTION = 0.25
UNIFORM_GREY = 128


class RigError(ValueError):
    """The frames cannot give the rig (a missing frame, an unknown camera, no front wide camera)."""


def offsets(logical_id: str) -> tuple[int, ...]:
    return FRONT_OFFSETS_US if logical_id in (FRONT_WIDE, FRONT_TELE) else OTHER_OFFSETS_US


def slot_names(camera_ids, camera_map: dict) -> dict[str, str]:
    """{AlpaSim camera: its slot} for the rendered cameras: the same name, or the slot that camera_map (settings.json)
    gives a scene camera of another name. A map that names a camera that is not rendered, a slot that is not in the
    rig, or two cameras for one slot is refused."""
    if not isinstance(camera_map, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in camera_map.items()
    ):
        raise RigError("camera_map of settings.json is not {scene camera: rig camera}")
    known = {c for c, _, _ in CAMERAS}
    if not set(camera_map) <= set(camera_ids) or not set(camera_map.values()) <= known:
        raise RigError(
            f"camera_map {camera_map} names a camera that is not rendered ({list(camera_ids)}) or not in the rig"
        )
    out = {c: camera_map.get(c, c) for c in camera_ids}
    if len(set(out.values())) != len(out):
        raise RigError(f"camera_map {camera_map} gives two rendered cameras ({list(camera_ids)}) one slot")
    return out


def plan_slots(camera_ids) -> dict[str, str]:
    """The source of each slot (logical ID -> rendered | crop | uniform) for the rendered cameras camera_ids."""
    known = {c for c, _, _ in CAMERAS}
    unknown = sorted(set(camera_ids) - known)
    if unknown:
        raise RigError(f"cameras {unknown} are not in the Alpamayo 2 Edge rig ({sorted(known)})")
    if FRONT_WIDE not in camera_ids:
        raise RigError(f"the Alpamayo 2 Edge rig needs {FRONT_WIDE} rendered")
    return {c: "rendered" if c in camera_ids else "crop" if c == FRONT_TELE else "uniform" for c, _, _ in CAMERAS}


def pick(frames: list[tuple[int, Any]], t0_us: int, want: tuple[int, ...], camera: str) -> list[tuple[int, Any]]:
    """One frame per offset of want, oldest first: the newest of frames ((timestamp_us, image), any order) at or before
    t0 + offset and less than FRAME_WINDOW_US before it."""
    ordered = sorted(frames, key=lambda f: f[0])
    out = []
    for off in want:
        target = t0_us + off
        got = [f for f in ordered if target - FRAME_WINDOW_US < f[0] <= target]
        if not got:
            have = ", ".join(f"{(t - t0_us) / 1e6:+.2f}" for t, _ in ordered[-4:])
            raise RigError(
                f"{camera}: no frame for t0 {off / 1e6:+.1f} s (at or before it and less than "
                f"{FRAME_WINDOW_US // 1000} ms before it; the newest frames are at {have} s): the camera "
                f"must render every {FRAME_INTERVAL_US // 1000} ms and the driver needs "
                f"{CONTEXT_LENGTH} frames"
            )
        out.append(got[-1])
    return out


def _crop(image, fraction: float):
    from PIL import Image
    import numpy as np

    h, w = image.shape[:2]
    cw, ch = max(1, round(w * fraction)), max(1, round(h * fraction))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return np.asarray(Image.fromarray(image[y0 : y0 + ch, x0 : x0 + cw]).resize((w, h), Image.Resampling.BILINEAR))


def rig_frames(
    camera_images: dict[str, list[tuple[int, Any]]],
    t0_us: int,
    slots: dict[str, str],
    crop_fraction: float = CROP_FRACTION,
) -> dict[str, list[tuple[int, Any]]]:
    """Upstream camera name -> its (t_us, RGB uint8 [H, W, 3]) frames at its offsets, from the rendered cameras'
    frames (camera_images: logical ID -> (timestamp_us, image)) and the slot sources (plan_slots)."""
    import numpy as np

    if not 0 < crop_fraction <= 1:
        raise RigError(f"tele_crop_fraction {crop_fraction} is not in (0, 1]")
    base = pick(camera_images[FRONT_WIDE], t0_us, FRONT_OFFSETS_US, FRONT_WIDE)
    shape = np.asarray(base[0][1]).shape
    by_offset = dict(zip(FRONT_OFFSETS_US, base))
    out = {}
    for logical, _, name in CAMERAS:
        want, src = offsets(logical), slots[logical]
        if src == "rendered":
            got = pick(camera_images[logical], t0_us, want, logical)
        elif src == "crop":
            got = [(t, _crop(np.asarray(a, dtype=np.uint8), crop_fraction)) for t, a in (by_offset[o] for o in want)]
        else:
            got = [(by_offset[o][0], np.full(shape, UNIFORM_GREY, dtype=np.uint8)) for o in want]
        got = [(int(t), np.ascontiguousarray(np.asarray(a, dtype=np.uint8))) for t, a in got]
        for t, a in got:
            if a.shape != shape:
                raise RigError(
                    f"{logical}: a frame of {a.shape[1]}x{a.shape[0]} px; upstream needs one size for all "
                    f"frames ({shape[1]}x{shape[0]} of {FRONT_WIDE})"
                )
        out[name] = got
    return out

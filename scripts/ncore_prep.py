#!/usr/bin/env python3
"""ncore_prep.py — the preparation for the COLMAP to NCore conversion

Subcommands:
  bin2txt   Convert the COLMAP .bin model to .txt. Read the .txt again as the NCore converter reads it, compare the
            IDs, and remove frames.txt and rigs.txt
  ncore     The .txt model from bin2txt and the undistorted images -> an NCore (V4) sequence
            (scripts/ncore_write.py). It also writes the pose graph (the spec of step 3 in colmap_to_ncore.sh). It
            needs nvidia-ncore and a CPU torch
  makeply   Make a binary PLY (fused_004.ply) with a segment_id (uint8) attribute from the SfM point cloud

What it does (for the pose graph and the other points, see scripts/colmap_to_ncore.sh):
  - It reads the COLMAP bin model of --colmap-dir: sparse/ or sparse/0
  - It removes frames.txt / rigs.txt (pycolmap's write_text writes them with the real capture times), which conflict
    with the synthetic timestamps
  - It stops if the IDs of the .txt model differ from the .bin
  - It writes fusion/fused_004.ply for the lidarfree config
  - It labels static classes only
  - WARNING: without --sseg-dir every point gets one label (road). Use --sseg-dir to project real labels

Usage:
  python3 ncore_prep.py bin2txt --colmap-dir /path/to/undist/sparse
  python3 ncore_prep.py ncore --colmap-dir /path/to/undist/sparse --images-dir /path/to/undist/images \
      --out /path/to/ncore_out [--sequence-id undist]
  python3 ncore_prep.py makeply --colmap-dir /path/to/undist/sparse \
      --out /path/to/ncore_out/fusion/fused_004.ply [--sseg-dir /path/to/sseg]
"""

import argparse
import os
import struct
import sys
from pathlib import Path

# ncore_write.py next to this file (also with python3 -I)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def text_model_ids(colmap_dir: Path) -> dict[str, set[int]]:
    """Collect the IDs in <name>.txt as the NCore converter reads them: stop at the first blank line and skip # lines.
    images.txt has 2 lines per image (the second is POINTS2D), so only an image with both lines read counts."""
    ids = {}
    for name in ("cameras", "images", "points3D"):
        lines = []
        with open(colmap_dir / f"{name}.txt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    break
                if not line.startswith("#"):
                    lines.append(line)
        if name == "images":
            lines = lines[0::2][: len(lines) // 2]
        ids[name] = {int(ln.split()[0]) for ln in lines}
    return ids


def bin2txt(colmap_dir: Path) -> None:
    import pycolmap

    rec = pycolmap.Reconstruction(str(colmap_dir))
    rec.write_text(str(colmap_dir))
    print(
        f"wrote txt model to {colmap_dir} "
        f"(cameras={len(rec.cameras)}, images={len(rec.images)}, points={len(rec.points3D)})"
    )
    # The converter must read every camera, image and point of the binary model
    want = {"cameras": set(rec.cameras), "images": set(rec.images), "points3D": set(rec.points3D)}
    got = text_model_ids(colmap_dir)
    bad = [
        f"{k}.txt: {len(got[k])} IDs read, the model has {len(want[k])} (first missing: {sorted(want[k] - got[k])[:5]})"
        for k in want
        if got[k] != want[k]
    ]
    if bad:
        empty = sorted(img.name for img in rec.images.values() if len(img.points2D) == 0)
        raise SystemExit(
            f"ERROR: the text model in {colmap_dir} does not match the binary model: {'; '.join(bad)}. "
            "An image without 2D points writes a blank POINTS2D line. Remove these images from the model and run "
            f"again: {empty}"
        )
    for name in ("frames.txt", "rigs.txt"):
        p = colmap_dir / name
        if p.exists():
            p.unlink()
            print(f"removed {name} (conflicts with synthetic timestamps)")


# --- A mono NCore sequence (the ncore subcommand) -----------------------------------------------------------
# Undistorted models only: COLMAP camera model -> (fx, fy, cx, cy)
UNDISTORTED = {"PINHOLE": lambda p: (p[0], p[1], p[2], p[3]), "SIMPLE_PINHOLE": lambda p: (p[0], p[0], p[1], p[2])}
MONO_CAMERA_ID = "camera1"  # launch nurec trains on the cameras of the meta JSON
FRAME_US = 1_000_000  # synthetic time: image i in name order at i s (a COLMAP model has no capture times)


def read_text_model(colmap_dir: Path) -> tuple[dict, list[dict]]:
    """The COLMAP text model that bin2txt wrote -> (cameras {id: {"model", "width", "height", "params"}},
    images [{"q": [qw qx qy qz], "t": [tx ty tz], "camera_id", "name"}]). images.txt has 2 lines per image, and the
    POINTS2D line of an image without 2D points is blank: skip only the # lines and pair the lines (do not stop at the
    first blank line)."""
    cams = {}
    for line in (colmap_dir / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            f = line.split()
            cams[int(f[0])] = {
                "model": f[1],
                "width": int(f[2]),
                "height": int(f[3]),
                "params": [float(x) for x in f[4:]],
            }
    lines = [
        ln for ln in (colmap_dir / "images.txt").read_text(encoding="utf-8").splitlines() if not ln.startswith("#")
    ]
    images = []
    for header in lines[0::2]:
        f = header.split(maxsplit=9)
        if len(f) != 10:
            raise SystemExit(f"ERROR: bad images.txt line: {header[:80]!r}")
        images.append(
            {"q": [float(x) for x in f[1:5]], "t": [float(x) for x in f[5:8]], "camera_id": int(f[8]), "name": f[9]}
        )
    return cams, images


def rig_to_world(q_wxyz, t):
    """COLMAP cam_from_world (quaternion w x y z and translation: x_cam = R x_world + t) -> the 4×4 rig -> world, its
    inverse (for a mono camera, rig = camera; the camera centre is −Rᵀ t)."""
    import numpy as np

    w, x, y, z = np.asarray(q_wxyz, float) / np.linalg.norm(q_wxyz)
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.T, -R.T @ np.asarray(t, float)
    return T


def mono_sequence(colmap_dir: Path, images_dir: Path, out: Path, sequence_id: str = "undist") -> dict:
    """A mono COLMAP model -> an NCore (V4) sequence (ncore_write.write_sequence; <out>/<sequence_id>.json and stores).

    The pose graph follows the spec of step 3 in colmap_to_ncore.sh: a dynamic rig -> world edge, a static identity
    camera1 -> rig (float32), and no direct camera -> world edge. world stays in the COLMAP coordinates
    (fused_004.ply uses the same coordinates). The camera is an OpenCV pinhole without distortion, each frame is the
    bytes of the image file, and masks and cuboids are empty.
    Refuses: more or less than one camera, a model that is not undistorted, an image whose size differs from the model
    (a distorted image in the set)."""
    import numpy as np
    from PIL import Image
    from ncore_write import write_sequence

    cams, images = read_text_model(colmap_dir)
    if len(cams) != 1:
        raise SystemExit(f"ERROR: one_camera_expected:{len(cams)}")
    ((cam_id, cam),) = cams.items()
    if cam["model"] not in UNDISTORTED:
        raise SystemExit(f"ERROR: undistorted_model_expected:{cam['model']}")
    if len(images) < 2:
        raise SystemExit(f"ERROR: two_images_expected:{len(images)}")
    images.sort(key=lambda im: im["name"])
    formats = []
    for im in images:
        with Image.open(images_dir / im["name"]) as img:
            size, fmt = img.size, (img.format or "").lower()
        if im["camera_id"] != cam_id:
            raise SystemExit(f"ERROR: image_camera:{im['name']}")
        if size != (cam["width"], cam["height"]):
            raise SystemExit(f"ERROR: image_size:{im['name']}")
        if fmt not in ("jpeg", "png"):
            raise SystemExit(f"ERROR: image_format:{im['name']}")
        formats.append(fmt)
    fx, fy, cx, cy = UNDISTORTED[cam["model"]](cam["params"])
    intrinsics = {
        "model": "opencv-pinhole",
        "resolution": [cam["width"], cam["height"]],
        "focal_length": [fx, fy],
        "principal_point": [cx, cy],
        "radial_coeffs": [0.0] * 6,
        "tangential_coeffs": [0.0] * 2,
        "thin_prism_coeffs": [0.0] * 4,
        "shutter_type": "global",
    }
    t_us = np.arange(len(images), dtype=np.uint64) * FRAME_US
    frames = (
        ((images_dir / im["name"]).read_bytes(), fmt, int(t), int(t)) for im, fmt, t in zip(images, formats, t_us)
    )
    return write_sequence(
        out,
        sequence_id,
        t_us,
        np.stack([rig_to_world(im["q"], im["t"]) for im in images]),
        {MONO_CAMERA_ID: np.eye(4, dtype=np.float32)},
        {MONO_CAMERA_ID: (intrinsics, frames)},
        {},
        {},
        {"source": "colmap", "images": len(images)},
    )


# NCore semantic class IDs (static classes only)
SEG_ROAD = 0
SEG_BUILDING = 1
SEG_VEGETATION = 2


def makeply(colmap_dir: Path, out: Path, sseg_dir: Path | None) -> None:
    import numpy as np
    import pycolmap

    rec = pycolmap.Reconstruction(str(colmap_dir))
    pts, cols, segs = [], [], []

    if sseg_dir is not None:
        # The majority label of the point's track in the masks: a PNG per image name, palette value = class ID
        from PIL import Image

        mask_cache: dict = {}

        def mask_for(image_name: str):
            if image_name not in mask_cache:
                p = sseg_dir / (Path(image_name).stem + ".png")
                mask_cache[image_name] = np.array(Image.open(p)) if p.exists() else None
            return mask_cache[image_name]

        for pt in rec.points3D.values():
            votes = []
            for el in pt.track.elements:
                img = rec.images[el.image_id]
                m = mask_for(img.name)
                if m is None:
                    continue
                uv = img.project_point(pt.xyz)
                if uv is None:
                    continue
                u, v = int(uv[0]), int(uv[1])
                if 0 <= v < m.shape[0] and 0 <= u < m.shape[1]:
                    votes.append(int(m[v, u]))
            # A point with only dynamic votes is dropped
            votes = [s for s in votes if s in (SEG_ROAD, SEG_BUILDING, SEG_VEGETATION)]
            if not votes:
                continue
            seg = max(set(votes), key=votes.count)
            pts.append(pt.xyz)
            cols.append(pt.color)
            segs.append(seg)
    else:
        print("WARNING: every point has the road label: give --sseg-dir to project the real labels.")
        for pt in rec.points3D.values():
            pts.append(pt.xyz)
            cols.append(pt.color)
            segs.append(SEG_ROAD)

    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(pts)
    with open(out, "wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {n}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                "property uchar segment_id\n"
                "end_header\n"
            ).encode()
        )
        for xyz, rgb, seg in zip(pts, cols, segs):
            # float32, as the header says
            f.write(struct.pack("<fff", *np.asarray(xyz, dtype=np.float32)))
            f.write(struct.pack("<BBBB", int(rgb[0]), int(rgb[1]), int(rgb[2]), seg))
    print(f"wrote {out} ({n} points, segment_id attached)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("bin2txt")
    p1.add_argument("--colmap-dir", type=Path, required=True)
    p3 = sub.add_parser("ncore")
    p3.add_argument("--colmap-dir", type=Path, required=True)
    p3.add_argument("--images-dir", type=Path, required=True)
    p3.add_argument("--out", type=Path, required=True)
    p3.add_argument("--sequence-id", default="undist")
    p2 = sub.add_parser("makeply")
    p2.add_argument("--colmap-dir", type=Path, required=True)
    p2.add_argument("--out", type=Path, required=True)
    p2.add_argument("--sseg-dir", type=Path, default=None)
    a = ap.parse_args()
    if a.cmd == "bin2txt":
        bin2txt(a.colmap_dir)
    elif a.cmd == "ncore":
        done = mono_sequence(a.colmap_dir, a.images_dir, a.out, a.sequence_id)
        print(
            f"wrote {a.out}/{a.sequence_id}.json and {len(done['paths'])} stores "
            f"({done['counts'][MONO_CAMERA_ID]['written']} frames of {MONO_CAMERA_ID})"
        )
    else:
        makeply(a.colmap_dir, a.out, a.sseg_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

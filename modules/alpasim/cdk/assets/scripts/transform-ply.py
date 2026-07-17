#!/usr/bin/env python3
"""
transform-ply.py — Apply scale correction to 3DGS PLY files for NRE asset swap

NRE's edit_assets gRPC path renders external PLYs at ~1.3x smaller scale
than checkpoint-embedded assets. This script applies the scale correction.

Note: Rotation is handled upstream in the NuRec pipeline (Phase 3) via
NVIDIA's orient_gaussians_for_nurec.py. This script only applies scale.

Usage:
    transform-ply.py <input.ply> <output.ply> [--scale 1.3]
    transform-ply.py assets/*.ply --in-place --scale 1.3
"""

import argparse
import sys
from pathlib import Path

import numpy as np


# Default scale factor to compensate for NRE rendering size difference
DEFAULT_SCALE = 1.3


def read_ply(path: str) -> tuple[list[str], np.ndarray, list[tuple[str, str]]]:
    """Read PLY file, return header lines, vertex data, and property info."""
    with open(path, "rb") as f:
        lines = []
        while True:
            line = f.readline().decode("utf-8").strip()
            lines.append(line)
            if line == "end_header":
                break

        props = []
        vertex_count = 0
        for line in lines:
            if line.startswith("element vertex"):
                vertex_count = int(line.split()[-1])
            elif line.startswith("property"):
                parts = line.split()
                props.append((parts[1], parts[2]))  # (type, name)

        type_map = {"float": "f4", "uchar": "u1", "int": "i4", "double": "f8"}
        dtype = [(name, type_map.get(t, "f4")) for t, name in props]

        data = np.frombuffer(f.read(), dtype=dtype, count=vertex_count)

    return lines, data, props


def write_ply(path: str, header_lines: list[str], data: np.ndarray) -> None:
    """Write PLY file."""
    with open(path, "wb") as f:
        for line in header_lines:
            f.write((line + "\n").encode("utf-8"))
        f.write(data.tobytes())


def transform_ply(input_path: str, output_path: str, scale_factor: float = DEFAULT_SCALE) -> dict:
    """
    Apply scale transformation to a PLY gaussian splat file.

    Args:
        input_path: Path to input PLY file.
        output_path: Path to output PLY file.
        scale_factor: Uniform scale factor (default 1.3).

    Returns:
        Dict with stats: vertices, bounds before/after.
    """
    header, data, props = read_ply(input_path)
    data = data.copy()

    # Get position columns
    x = data["x"].astype(np.float64)
    y = data["y"].astype(np.float64)
    z = data["z"].astype(np.float64)

    # Original bounds
    orig_bounds = {
        "x": (float(x.min()), float(x.max())),
        "y": (float(y.min()), float(y.max())),
        "z": (float(z.min()), float(z.max())),
    }

    # Apply scale to positions
    data["x"] = (x * scale_factor).astype(np.float32)
    data["y"] = (y * scale_factor).astype(np.float32)
    data["z"] = (z * scale_factor).astype(np.float32)

    # Scale gaussian covariances (log space)
    if scale_factor != 1.0:
        log_scale = np.log(scale_factor)
        for s in ["scale_0", "scale_1", "scale_2"]:
            if s in data.dtype.names:
                data[s] = data[s] + log_scale

    write_ply(output_path, header, data)

    # New bounds
    new_bounds = {
        "x": (float(data["x"].min()), float(data["x"].max())),
        "y": (float(data["y"].min()), float(data["y"].max())),
        "z": (float(data["z"].min()), float(data["z"].max())),
    }

    return {
        "vertices": len(data),
        "scale": scale_factor,
        "orig_bounds": orig_bounds,
        "new_bounds": new_bounds,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Apply NRE scale correction to 3DGS PLY files"
    )
    parser.add_argument("input", help="Input PLY file(s)", nargs="+")
    parser.add_argument(
        "-o", "--output",
        help="Output PLY file (only for single input; ignored with --in-place)"
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Modify files in place (creates .bak backup)"
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=DEFAULT_SCALE,
        help=f"Scale factor (default: {DEFAULT_SCALE})"
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress output"
    )

    args = parser.parse_args()

    if len(args.input) > 1 and not args.in_place:
        print("Error: Use --in-place for multiple input files", file=sys.stderr)
        sys.exit(1)

    if len(args.input) == 1 and not args.in_place and not args.output:
        print("Error: Specify --output or --in-place", file=sys.stderr)
        sys.exit(1)

    for input_path in args.input:
        if args.in_place:
            import shutil
            backup_path = input_path + ".bak"
            shutil.copy2(input_path, backup_path)
            output_path = input_path
        else:
            output_path = args.output

        stats = transform_ply(input_path, output_path, args.scale)

        if not args.quiet:
            print(
                f"Scaled {stats['vertices']} vertices (scale={stats['scale']:.3f}). "
                f"Bounds: X[{stats['new_bounds']['x'][0]:.3f},{stats['new_bounds']['x'][1]:.3f}] "
                f"Y[{stats['new_bounds']['y'][0]:.3f},{stats['new_bounds']['y'][1]:.3f}] "
                f"Z[{stats['new_bounds']['z'][0]:.3f},{stats['new_bounds']['z'][1]:.3f}]"
            )


if __name__ == "__main__":
    main()

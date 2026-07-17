#!/usr/bin/env python3
"""
prepare-usdz.py — Prepare a scene USDZ for asset swap operations

NRE's edit_assets gRPC API expects PLYs in a specific orientation and scale.
This script extracts the USDZ, transforms all external_assets PLYs, and repacks.

The transformation applies:
  - Rotation: NRE coordinate frame correction
  - Scale: 1.3x uniform (compensates for NRE rendering size difference)

Idempotency: Creates a .prepared marker inside external_assets/ after processing.
If marker exists, skips processing unless --force is specified.

Usage:
    prepare-usdz.py <scene.usdz>                    # Transform in-place
    prepare-usdz.py <scene.usdz> --output out.usdz  # Write to new file
    prepare-usdz.py <scene.usdz> --force            # Re-process even if marker exists
    prepare-usdz.py <scene.usdz> --scale 1.5        # Custom scale factor

Exit codes:
    0 — Success (transformed or already prepared)
    1 — Error
    2 — Already prepared (with --check-only)
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

DEFAULT_SCALE = 1.3
PREPARED_MARKER = ".prepared"


def check_prepared(usdz_path: Path) -> dict | None:
    """Check if USDZ has already been prepared. Returns marker data or None."""
    try:
        with zipfile.ZipFile(usdz_path, "r") as z:
            marker_path = f"external_assets/{PREPARED_MARKER}"
            if marker_path in z.namelist():
                return json.loads(z.read(marker_path).decode("utf-8"))
    except Exception:
        pass
    return None


def prepare_usdz(
    usdz_path: Path,
    output_path: Path | None = None,
    scale: float = DEFAULT_SCALE,
    force: bool = False,
    quiet: bool = False,
    tracks: list[str] | None = None,
) -> dict:
    """
    Prepare a USDZ for asset swap by scaling external_assets PLYs.

    Args:
        usdz_path: Path to input USDZ.
        output_path: Path to output USDZ (None = modify in-place).
        scale: Scale factor for transformation.
        force: Re-process even if already prepared.
        quiet: Suppress output.
        tracks: List of track IDs to transform. If None, transforms all.
                For asset swap, pass only the SOURCE track IDs from swap pairs.

    Returns:
        Dict with preparation stats.
    """
    usdz_path = Path(usdz_path).resolve()
    if output_path:
        output_path = Path(output_path).resolve()
    else:
        output_path = usdz_path

    # Check idempotency marker
    existing_marker = check_prepared(usdz_path)
    if existing_marker and not force:
        if not quiet:
            print(f"Already prepared (scale={existing_marker.get('scale', '?')}, "
                  f"date={existing_marker.get('date', '?')}). Use --force to re-process.")
        return {"status": "skipped", "marker": existing_marker}

    # Find transform-ply.py (same directory as this script)
    script_dir = Path(__file__).parent
    transform_script = script_dir / "transform-ply.py"
    if not transform_script.exists():
        # Try relative to working directory
        transform_script = Path("transform-ply.py")
    if not transform_script.exists():
        raise FileNotFoundError(
            f"transform-ply.py not found. Expected at {script_dir / 'transform-ply.py'}"
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        extract_dir = tmpdir / "extracted"

        # Extract USDZ
        if not quiet:
            print(f"Extracting {usdz_path.name}...")
        with zipfile.ZipFile(usdz_path, "r") as z:
            z.extractall(extract_dir)

        # Find and transform all PLYs in external_assets
        ext_assets = extract_dir / "external_assets"
        if not ext_assets.exists():
            raise ValueError(f"No external_assets/ directory in {usdz_path.name}")

        ply_files = list(ext_assets.glob("*/*.ply"))
        if not ply_files:
            raise ValueError(f"No PLY files found in external_assets/")

        # Filter to specific tracks if provided
        if tracks:
            ply_files = [p for p in ply_files if p.parent.name in tracks]
            if not ply_files:
                raise ValueError(f"No PLY files found for tracks: {tracks}")
            if not quiet:
                print(f"Scaling {len(ply_files)} PLY files for tracks {tracks} (scale={scale})...")
        else:
            if not quiet:
                print(f"Scaling {len(ply_files)} PLY files (scale={scale})...")

        transformed = []
        for ply_path in ply_files:
            track_id = ply_path.parent.name
            cmd = [
                    sys.executable,
                    str(transform_script),
                    str(ply_path),
                    "--in-place",
                    "--scale", str(scale),
                ]
            if quiet:
                cmd.append("--quiet")
            # list args (shell=False); sys.executable + transform script with a locally-globbed
            # PLY path and numeric scale, no shell (ARCC BSC1).
            result = subprocess.run(  # nosec B603  # list args, locally-derived paths  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
                cmd,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                print(f"Error transforming {ply_path}: {result.stderr}", file=sys.stderr)
                continue
            transformed.append(track_id)
            if not quiet:
                print(f"  Track {track_id}: {result.stdout.strip()}")

        # Write preparation marker
        marker_data = {
            "date": datetime.utcnow().isoformat() + "Z",
            "scale": scale,
            "tracks": transformed,
            "version": "1.0",
        }
        marker_path = ext_assets / PREPARED_MARKER
        marker_path.write_text(json.dumps(marker_data, indent=2))

        # Repack USDZ
        if not quiet:
            print(f"Repacking to {output_path.name}...")

        # Write to temp file first, then move (atomic for in-place)
        temp_output = tmpdir / "output.usdz"
        with zipfile.ZipFile(temp_output, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(extract_dir.rglob("*")):
                if f.is_file():
                    arcname = f.relative_to(extract_dir)
                    z.write(f, arcname)

        # Move to final destination
        shutil.move(str(temp_output), str(output_path))

    size_mb = output_path.stat().st_size / 1024 / 1024
    if not quiet:
        print(f"Done: {output_path} ({size_mb:.1f} MB)")

    return {
        "status": "prepared",
        "tracks": transformed,
        "scale": scale,
        "size_mb": size_mb,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a scene USDZ for asset swap operations"
    )
    parser.add_argument("usdz", help="Path to USDZ file")
    parser.add_argument(
        "-o", "--output",
        help="Output USDZ path (default: modify in-place)"
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=DEFAULT_SCALE,
        help=f"Scale factor (default: {DEFAULT_SCALE})"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-process even if already prepared"
    )
    parser.add_argument(
        "--tracks",
        help="Comma-separated track IDs to transform (default: all). "
             "For asset swap, pass only the source track IDs."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check if prepared without processing (exit 0=no, 2=yes)"
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress output"
    )

    args = parser.parse_args()
    usdz_path = Path(args.usdz)

    if not usdz_path.exists():
        print(f"Error: {usdz_path} not found", file=sys.stderr)
        sys.exit(1)

    if args.check_only:
        marker = check_prepared(usdz_path)
        if marker:
            if not args.quiet:
                print(f"Prepared: scale={marker.get('scale')}, date={marker.get('date')}")
            sys.exit(2)
        else:
            if not args.quiet:
                print("Not prepared")
            sys.exit(0)

    try:
        track_list = args.tracks.split(",") if args.tracks else None
        result = prepare_usdz(
            usdz_path,
            output_path=Path(args.output) if args.output else None,
            scale=args.scale,
            force=args.force,
            quiet=args.quiet,
            tracks=track_list,
        )
        if result["status"] == "skipped":
            sys.exit(0)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

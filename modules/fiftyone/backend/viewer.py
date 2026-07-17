#!/usr/bin/env python3
"""
viewer.py — NCore V4 interactive 3D viewer (viser-based) for FiftyOne instance.

Adapted from ncore/cdk/assets/convert-scripts/04_viewer.py.
Changes: ncore-src at /opt/fiftyone/ncore-src, data at /opt/fiftyone/s3ncore/ncore-v4
(S3 Mountpoint), python path uses FiftyOne venv, default port 8888.

Usage:
  # One-shot (foreground — Ctrl-C to stop):
  python3 /opt/fiftyone/viewer.py --clip-id <clip-id>

  # Daemon mode (background, PID at /tmp/viewer.pid):
  python3 /opt/fiftyone/viewer.py --clip-id <clip-id> --daemon

  # Stop daemon:
  python3 /opt/fiftyone/viewer.py --stop

  # Then open via SSH tunnel:
  ssh -i ~/.ssh/<your-key-pair>.pem -L 8888:localhost:8888 ubuntu@<IP>
  open http://localhost:8888

Optional args:
  --clip-id    clip UUID to visualise  (required unless --stop)
  --ncore-dir  NCore V4 base dir       (default: /opt/fiftyone/s3ncore/ncore-v4)
  --host       viewer bind host        (default: 0.0.0.0)
  --port       viewer port             (default: 8888)
  --daemon     run in background
  --stop       stop running daemon
"""
import argparse
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

NCORE_SRC    = Path("/opt/fiftyone/ncore-src")
PYTHON       = Path("/opt/fiftyone/venv/bin/python3")
PID_FILE     = Path("/tmp/viewer.pid")
LOG_FILE     = Path("/opt/fiftyone/viewer.log")
DEFAULT_DIR  = Path("/opt/fiftyone/s3ncore/ncore-v4")
DEFAULT_PORT = 8888

# Allowlist for the operator-supplied clip id before it is used in filesystem paths and passed
# to the viewer subprocess (ARCC BSC1). Accepts UUID / NCore clip-id shapes; the command is
# delivered as list args (shell=False) regardless. Valid clip ids are unaffected (req 3.8).
_CLIP_ID_RE = re.compile(r"^(?:pai_)?[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--clip-id",   default=None,             help="Clip UUID to visualise")
    p.add_argument("--ncore-dir", default=str(DEFAULT_DIR), help="NCore V4 base directory")
    # Configurable bind host; loopback by default (SSH tunnel access)
    p.add_argument("--host",      default=os.environ.get("IDP_BIND_HOST", "127.0.0.1"),
                   help="Viewer bind host")
    p.add_argument("--port",      type=int, default=DEFAULT_PORT, help="Viewer port")
    p.add_argument("--daemon",    action="store_true",       help="Run in background")
    p.add_argument("--stop",      action="store_true",       help="Stop running daemon")
    return p.parse_args()


def stop_daemon() -> None:
    if not PID_FILE.exists():
        print("No viewer daemon running (no PID file).")
        return
    pid = int(PID_FILE.read_text().strip())
    try:
        os.kill(pid, signal.SIGTERM)
        PID_FILE.unlink()
        print(f"Viewer daemon (PID {pid}) stopped.")
    except ProcessLookupError:
        print(f"Process {pid} not found — already stopped.")
        PID_FILE.unlink(missing_ok=True)


def list_clips(ncore_dir: Path) -> list[str]:
    if not ncore_dir.exists():
        return []
    return sorted(
        d.name.removeprefix("pai_")
        for d in ncore_dir.iterdir()
        if d.is_dir() and d.name.startswith("pai_")
    )


def main() -> None:
    args = parse_args()

    if args.stop:
        stop_daemon()
        return

    ncore_dir = Path(args.ncore_dir)

    # ── Resolve clip ──────────────────────────────────────────────────────────
    if not args.clip_id:
        clips = list_clips(ncore_dir)
        if not clips:
            print(f"ERROR: No clips found in {ncore_dir}")
            print("  Is the NCore S3 bucket mounted? (check: ls /opt/fiftyone/s3ncore/)")
            sys.exit(1)
        print(f"No --clip-id given. Available clips ({len(clips)}):")
        for i, c in enumerate(clips[:10], 1):
            print(f"  [{i}] {c}")
        if len(clips) > 10:
            print(f"  ... and {len(clips) - 10} more")
        clip_id = clips[0]
        print(f"\nUsing: {clip_id}")
    else:
        clip_id = args.clip_id

    if not _CLIP_ID_RE.match(str(clip_id)):  # ARCC BSC1: allowlist before clip_id reaches path/argv
        print(f"ERROR: invalid clip_id (failed allowlist): {clip_id!r}")
        sys.exit(1)

    clip_dir  = ncore_dir / f"pai_{clip_id}"
    meta_path = clip_dir  / f"pai_{clip_id}.json"

    if not meta_path.exists():
        print(f"ERROR: meta not found: {meta_path}")
        print(f"Available clips: {list_clips(ncore_dir)[:5]}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"NCore V4 Viewer")
    print(f"  Clip  : {clip_id}")
    print(f"  Meta  : {meta_path}")
    print(f"  URL   : http://localhost:{args.port}  (via SSH tunnel)")
    print(f"  Mode  : {'daemon' if args.daemon else 'foreground'}")
    print(f"{'='*60}\n")

    cli_script = NCORE_SRC / "tools" / "ncore_vis" / "cli.py"
    cmd = [
        str(PYTHON),
        str(cli_script),
        "--host",  args.host,
        "--port",  str(args.port),
        "v4",
        "--component-group", str(meta_path),
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(NCORE_SRC) + ":" + env.get("PYTHONPATH", "")

    print(f"Command: {' '.join(cmd)}\n")

    if args.daemon:
        # Kill any existing daemon first
        stop_daemon()
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "w") as log_f:
            # list args (shell=False); clip_id allowlist-validated above (ARCC BSC1).
            proc = subprocess.Popen(  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
                cmd, env=env, cwd=str(NCORE_SRC),
                stdout=log_f, stderr=log_f,
                start_new_session=True,
            )
        PID_FILE.write_text(str(proc.pid))
        print(f"Viewer daemon started (PID {proc.pid})")
        print(f"Log  : {LOG_FILE}")
        print(f"URL  : http://localhost:{args.port}  (SSH tunnel: ssh -L {args.port}:localhost:{args.port} ubuntu@<IP>)")
        print(f"Stop : python3 /opt/fiftyone/viewer.py --stop")
    else:
        print("Viewer running (Ctrl-C to stop) ...\n")
        try:
            # list args (shell=False); clip_id allowlist-validated above (ARCC BSC1).
            subprocess.run(cmd, env=env, cwd=str(NCORE_SRC))  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
        except KeyboardInterrupt:
            print("\nViewer stopped.")


if __name__ == "__main__":
    main()

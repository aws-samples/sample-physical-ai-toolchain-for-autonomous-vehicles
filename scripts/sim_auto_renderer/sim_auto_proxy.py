#!/usr/bin/env python3
"""sim_auto_proxy.py: the guardrail proxy of the Sim-Auto renderer (RENDERER=sim-auto;
docs/design/generative-simulation.md D36).

  sim_auto_proxy.py [--log-dir <dir>] <the arguments of guard_proxy.py>

It runs scripts/omnidreams_renderer/guard_proxy.py (the file next to it in the image, `/opt/pai-renderer/`) unchanged
(the text guardrail on each session's prompts, face blur on every frame, fail closed; D20) with three differences:
  - the gRPC stubs are AlpaSim's own (package alpasim_grpc.v0, compiled into /opt/wire of the generator's environment),
    not FlashDreams' omnidreams.impl.grpc.protos; both have the wire format of AlpaSim's video_model.proto;
  - the logs of the model server's processes (the launcher's cosmos.log and ludus.log under --log-dir) are copied
    line by line to this process's stderr, so they reach the renderer's log in the wizard's txt-logs (the container's
    only writable place is its own, and the run mounts nothing for writing). The files hold no prompt and no frame;
  - the model server (the launcher, the generator and Ludus) starts without LD_LIBRARY_PATH, so that each venv's torch
    loads the CUDA libraries of its own wheels, and one line names the libcublasLt of the generator's environment.
Run it with the python of the generator's environment (grpcio, numpy, Pillow).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUBS = "alpasim_grpc.v0"
WIRE = "/opt/wire"
# a line of a log file that is long is cut here (a traceback line is shorter)
MAX_LINE = 2000
# The nvidia/cuda base image puts the toolkit's /usr/local/cuda/lib64 (the cuBLAS of CUDA 13.2) on LD_LIBRARY_PATH,
# which the loader searches before a library's RUNPATH; the generator's torch takes the cuBLAS of its venv (the
# nvidia-cublas wheel). guard_proxy.py starts the server with this process's environment (the launcher passes it on to
# the generator and Ludus), so main() drops the variable first; the guard worker has its own (--guard-env)
TOOLKIT_LIBRARY_PATH = "LD_LIBRARY_PATH"
# One bf16 linear on the GPU (a cuBLASLt matmul, as the generator's first one), then the libcublasLt files that the
# process maps. The proxy waits PROBE_S at most, less than the runtime waits beyond the proxy's own start timeout
# (sim_auto.sh RENDERER_STARTUP_TIMEOUT_S, RENDERER_START_S)
PROBE = """\
import torch
x = torch.ones(16, 16, device="cuda", dtype=torch.bfloat16)
try:
    torch.nn.functional.linear(x, x, x[0])
    torch.cuda.synchronize()
    ok = "ok"
except RuntimeError as e:
    ok = "failed: " + (str(e).splitlines() or [""])[0][:200]
with open("/proc/self/maps") as f:
    lt = sorted({p[5].strip() for p in (line.split(None, 5) for line in f) if len(p) == 6 and "libcublasLt" in p[5]})
print(f"libcublasLt {', '.join(lt) or 'not mapped'} (torch {torch.__version__}, CUDA {torch.version.cuda}; a bf16 linear on the GPU: {ok})")
"""
PROBE_S = 120


def load_proxy():
    """The guard_proxy module that sits next to this file (the same file as scripts/omnidreams_renderer/guard_proxy.py)."""
    spec = importlib.util.spec_from_file_location("guard_proxy", HERE / "guard_proxy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tail_logs(folder: Path, stop: threading.Event) -> None:
    """Copy each new line of every *.log file under folder to stderr, with its file's name (until stop, then once
    more)."""
    offsets: dict[Path, int] = {}
    while True:
        done = stop.is_set()
        for path in sorted(folder.rglob("*.log")) if folder.is_dir() else []:
            try:
                with path.open("rb") as f:
                    f.seek(offsets.get(path, 0))
                    data = f.read()
            except OSError:
                continue
            end = data.rfind(b"\n") + 1 if not done else len(data)
            offsets[path] = offsets.get(path, 0) + end
            for line in data[:end].decode("utf-8", "replace").splitlines():
                print(f"[{path.parent.name}/{path.stem}] {line[:MAX_LINE]}", file=sys.stderr, flush=True)
        if done:
            return
        stop.wait(1.0)


def take_log_dir(args: list[str]) -> tuple[Path | None, list[str]]:
    """(the folder of --log-dir or None, the other arguments of guard_proxy.py)."""
    if "--log-dir" not in args:
        return None, args
    i = args.index("--log-dir")
    if i + 1 >= len(args):
        raise SystemExit("sim_auto_proxy: --log-dir needs a folder")
    return Path(args[i + 1]), args[:i] + args[i + 2 :]


def cublas_line(args: list[str], timeout_s: float = PROBE_S) -> str:
    """The libcublasLt that PROBE maps in the python of the server command (its first word after --) with this
    process's environment, or why it is not known. It never raises: the line is for the log only."""
    python = args[args.index("--") + 1] if "--" in args[:-1] else ""
    if not python:
        return "libcublasLt unknown: no server command"
    try:
        # nosemgrep: dangerous-subprocess-use-audit - the python of the renderer command, argv words, no shell
        r = subprocess.run(  # nosec B603  # the renderer command's python, no shell
            [python, "-I", "-c", PROBE],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return f"libcublasLt unknown: {type(e).__name__}"
    out = r.stdout.strip().splitlines()
    if r.returncode == 0 and out:
        return out[-1][:MAX_LINE]
    return f"libcublasLt unknown: {(r.stderr.strip().splitlines() or [f'exit {r.returncode}'])[-1][:300]}"


def main(argv: list[str] | None = None) -> int:
    log_dir, args = take_log_dir(list(sys.argv[1:] if argv is None else argv))
    if WIRE not in sys.path:
        sys.path.insert(0, WIRE)  # the interpreter runs with -I: no PYTHONPATH
    os.environ.pop(TOOLKIT_LIBRARY_PATH, None)
    print(f"sim_auto_proxy: {cublas_line(args)}", file=sys.stderr, flush=True)
    proxy = load_proxy()
    proxy.STUBS = STUBS
    stop = threading.Event()
    thread = None
    if log_dir is not None:
        thread = threading.Thread(target=tail_logs, args=(log_dir, stop), daemon=True)
        thread.start()
    try:
        return proxy.main(args)
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=5)


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())

"""loop.py: the client of pai_action_loop (docs/design/alpamayo-export.md D7). Standard library only.

After the ready line and after each request it reads /proc/<pid>/maps. A shared library from outside runtime/
(libs.py) stops the loop with LoopError.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import tempfile
import time

from . import libs

READY_TIMEOUT_S = 600  # the engine load, after the tree check, within the driver's 900 s start-up limit
REQUEST_TIMEOUT_S = 300  # one inference
BINARY = "bin/pai_action_loop"
PLUGIN = "lib/libNvInfer_edgellm_plugin.so.1"
SEED_MAX = 2**31 - 1
# The GPU selection only: no credentials, tokens or library paths go to the loop.
PASS_ENV = ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "CUDA_DEVICE_ORDER")
# The NVIDIA container's driver mounts stay when the parent LD_LIBRARY_PATH has them.
DRIVER_MOUNTS = ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib")


class LoopError(RuntimeError):
    pass


def maps_errors(maps_text: str, runtime_root: str) -> list[str]:
    """The shared libraries in /proc/<pid>/maps that came from outside runtime/ (libs.outside_reason)."""
    err, seen = [], set()
    for line in maps_text.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        path = parts[5].strip()
        if path.endswith(" (deleted)"):
            path = path[: -len(" (deleted)")]
        if not path.startswith("/") or path in seen or not libs.is_shared_object(path):
            continue
        seen.add(path)
        reason = libs.outside_reason(path, runtime_root)
        if reason:
            err.append(reason)
    return err


def parse_ready(line: str) -> dict:
    try:
        ready = json.loads(line)
    except ValueError as e:
        raise LoopError(f"pai_action_loop's first line is not JSON ({e}): {line[:200]!r}") from None
    if not (
        isinstance(ready, dict)
        and ready.get("ready") is True
        and isinstance(ready.get("tensorrt"), str)
        and isinstance(ready.get("sm"), int)
        and not isinstance(ready.get("sm"), bool)
    ):
        raise LoopError(f"pai_action_loop's first line is not a ready line: {line[:200]!r}")
    return ready


def ready_errors(ready: dict, tensorrt: str | None, sm: int | None) -> list[str]:
    """Checks that the TensorRT version (major.minor.patch) and the SM of the ready line equal x86 of export.json."""
    err = []
    if tensorrt is not None:
        want = ".".join(str(tensorrt).split(".")[:3])
        if ready.get("tensorrt") != want:
            err.append(f"pai_action_loop runs TensorRT {ready.get('tensorrt')}, the engines were built with {tensorrt}")
    if sm is not None and ready.get("sm") != sm:
        err.append(f"the GPU is SM{ready.get('sm')}, the engines are for SM{sm}")
    return err


def loop_env(runtime_root: str, parent: dict[str, str], cuda_device: int | None = None) -> dict[str, str]:
    """The loop's environment: LD_LIBRARY_PATH holds only runtime/lib and the parent's NVIDIA driver mounts."""
    inherited = [d for d in (parent.get("LD_LIBRARY_PATH") or "").split(":") if d in DRIVER_MOUNTS]
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": parent.get("HOME") or "/tmp",  # nosec B108  # only when the parent has no HOME; the loop runs in a single-tenant container or instance
        "LANG": "C.UTF-8",
        "LD_LIBRARY_PATH": ":".join([os.path.join(runtime_root, "lib"), *inherited]),
        "EDGELLM_PLUGIN_PATH": os.path.join(runtime_root, PLUGIN),
    }
    env.update({k: parent[k] for k in PASS_ENV if parent.get(k)})
    if cuda_device is not None:
        visible = [d for d in (parent.get("CUDA_VISIBLE_DEVICES") or "").split(",") if d.strip()]
        if visible:
            if not 0 <= cuda_device < len(visible):
                raise LoopError(
                    f"cuda:{cuda_device} is not one of CUDA_VISIBLE_DEVICES={parent['CUDA_VISIBLE_DEVICES']}"
                )
            env["CUDA_VISIBLE_DEVICES"] = visible[cuda_device].strip()
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    return env


def _proc_maps(pid: int) -> str:
    with open(f"/proc/{pid}/maps", encoding="utf-8", errors="replace") as f:
        return f.read()


def runnable(binary: str) -> tuple[str, str | None]:
    """(path to run, temporary folder to remove). aws s3 cp / sync drop the execute bit, so a binary without it runs
    from an unchanged copy with mode 0700."""
    if os.access(binary, os.X_OK):
        return binary, None
    tmp = tempfile.mkdtemp(prefix="pai-action-loop-")
    try:
        copy = os.path.join(tmp, os.path.basename(binary))
        shutil.copyfile(binary, copy)
        os.chmod(copy, 0o700)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return copy, tmp


class EdgeLoop:
    """One pai_action_loop process (it loads the engines once)."""

    def __init__(
        self,
        runtime_root: str,
        engines_root: str,
        seed: int,
        *,
        tensorrt: str | None = None,
        sm: int | None = None,
        cuda_device: int | None = None,
        stderr=None,
        parent_env=None,
        ready_timeout: float = READY_TIMEOUT_S,
        maps_reader=_proc_maps,
    ):
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= SEED_MAX:
            raise LoopError(f"noise seed {seed!r}: a whole number in 0..{SEED_MAX}")
        self.runtime_root = os.path.realpath(runtime_root)
        self._maps_reader = maps_reader
        self._buf = b""
        binary = os.path.join(self.runtime_root, BINARY)
        if not os.path.isfile(binary):
            raise LoopError(f"{binary} is missing (DRIVER_DATA must be the run's runtime/)")
        self._tmp = None
        try:
            exe, self._tmp = runnable(binary)
            cmd = [
                exe,
                "--engine-dir",
                os.path.join(engines_root, "llm"),
                "--multimodal-engine-dir",
                engines_root,
                "--noise-seed",
                str(seed),
            ]
            env = loop_env(self.runtime_root, dict(os.environ if parent_env is None else parent_env), cuda_device)
            # nosemgrep: dangerous-subprocess-use-audit - the run's own checked pai_action_loop build, no shell
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr,
                env=env,
                cwd=self.runtime_root,
                close_fds=True,
            )
        except BaseException as e:
            # No process, so close cannot remove the copy
            if self._tmp:
                shutil.rmtree(self._tmp, ignore_errors=True)
            if isinstance(e, OSError):
                raise LoopError(f"pai_action_loop did not start: {e}") from None
            raise
        try:
            self.ready = parse_ready(self._readline(ready_timeout))
            err = ready_errors(self.ready, tensorrt, sm)
            if err:
                raise LoopError("; ".join(err))
            self.check_maps()
        except BaseException:
            self.close()
            raise

    @property
    def pid(self) -> int:
        return self._proc.pid

    def _readline(self, timeout: float) -> str:
        deadline = time.monotonic() + timeout
        fd = self._proc.stdout.fileno()
        while b"\n" not in self._buf:
            left = deadline - time.monotonic()
            if left <= 0:
                raise LoopError(f"pai_action_loop gave no line within {timeout:.0f} s")
            ready, _, _ = select.select([fd], [], [], left)
            if not ready:
                continue
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                code = self._proc.poll()
                raise LoopError(f"pai_action_loop ended (exit {code if code is not None else '?'}) without a line")
            self._buf += chunk
        line, _, self._buf = self._buf.partition(b"\n")
        return line.decode("utf-8", errors="replace")

    def check_maps(self) -> None:
        err = maps_errors(self._maps_reader(self._proc.pid), self.runtime_root)
        if err:
            self.close()
            raise LoopError("; ".join(err[:5]))

    def request(self, request: dict, timeout: float = REQUEST_TIMEOUT_S) -> dict:
        if self._proc.poll() is not None:
            raise LoopError(f"pai_action_loop has ended (exit {self._proc.returncode})")
        self._proc.stdin.write((json.dumps(request, separators=(",", ":")) + "\n").encode("utf-8"))
        self._proc.stdin.flush()
        line = self._readline(timeout)
        try:
            answer = json.loads(line)
        except ValueError as e:
            raise LoopError(f"pai_action_loop's answer is not JSON ({e}): {line[:200]!r}") from None
        self.check_maps()
        if not isinstance(answer, dict):
            raise LoopError(f"pai_action_loop's answer is not an object: {line[:200]!r}")
        if "error" in answer:
            raise LoopError(f"pai_action_loop: {str(answer['error'])[:300]}")
        return answer

    def close(self) -> None:
        p = self._proc
        if p.poll() is None:
            try:
                p.stdin.close()
                p.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                p.kill()
                p.wait(timeout=30)
        for f in (p.stdin, p.stdout):
            try:
                f.close()
            except (OSError, AttributeError):
                pass
        if getattr(self, "_tmp", None):
            shutil.rmtree(self._tmp, ignore_errors=True)

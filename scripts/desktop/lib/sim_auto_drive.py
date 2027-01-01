#!/usr/bin/env python3
"""sim_auto_drive.py: FlashDreams' Interactive Drive of Cosmos3-Nano-Sim-Auto with the Cosmos guardrails (D18).

Run it with the python of the FlashDreams venv (pai-install sim-auto); sim-auto-drive starts it:

  sim_auto_drive.py --guard-python <cosmos-framework python> --guard-script <sim_auto_guard.py> [--guard-env K=V]…
                    --scene <built-in scene> --views 1|4|7 --port <port> --checkpoint <index.json> [--no-ui]

It starts the guardrail worker, opens the prepared scenes through FlashDreams' own loader (offline: pai-install put
the pinned ZIPs in the HF cache) and checks every text that the model can see: the prompt and the view captions of
each built-in scene (the UI can switch between them). A text that does not pass stops the start. Then it runs FlashDreams' runner with the client window
webrtc-guarded: the WebRTC window of FlashDreams that sends each frame through the worker's face blur before the
browser gets it. Every verdict but pass ends the run (fail closed). The server listens on 127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

APP = "interactive-drive-cosmos3-nano-sim-auto"
MODE = "webrtc-guarded"
LOOPBACK = ("127.0.0.1", "localhost")
SCENES = {
    "residential": "clipgt-residential-iter1500",
    "rain": "clipgt-residential-rain-iter1500",
    "snow": "clipgt-residential-snow-iter1500",
}


class GuardError(RuntimeError):
    """A check did not pass: nothing may be shown."""


class Guard:
    """The client side of sim_auto_guard.py (the protocol is in its docstring)."""

    def __init__(self, proc: subprocess.Popen):
        self._proc = proc
        if self._read().get("ready") is not True:
            raise GuardError("the guardrail worker did not start")

    @classmethod
    def spawn(cls, argv: list[str], env: dict[str, str]) -> Guard:
        # A variable program on purpose: the venv python that sim-auto-drive names
        # nosemgrep: dangerous-subprocess-use-audit - an absolute path from sim-auto-drive, argv words, no shell
        return cls(subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env))  # nosec B603  # an absolute path, no shell

    def _read(self) -> dict:
        def exact(n: int) -> bytes:
            data = b""
            while len(data) < n:
                chunk = self._proc.stdout.read(n - len(data))
                if not chunk:
                    raise GuardError(f"the guardrail worker ended (exit {self._proc.poll()})")
                data += chunk
            return data

        (n,) = struct.unpack(">I", exact(4))
        header = json.loads(exact(n))
        if header.get("verdict") == "pass" and "shape" in header:
            t, h, w, c = header["shape"]
            header["payload"] = exact(t * h * w * c)
        return header

    def _send(self, header: dict, payload: bytes = b"") -> dict:
        body = json.dumps(header).encode()
        try:
            self._proc.stdin.write(struct.pack(">I", len(body)) + body + payload)
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise GuardError("the guardrail worker is gone") from e
        return self._read()

    def text(self, text: str) -> str:
        return self._send({"op": "text", "text": text}).get("verdict", "error")

    def frames(self, frames):
        """uint8 [T, H, W, 3] numpy in, the same shape out with faces blurred. Raises unless the verdict is pass."""
        import numpy as np

        frames = np.ascontiguousarray(frames, dtype=np.uint8)
        if frames.ndim != 4 or frames.shape[3] != 3:
            raise GuardError("frames must be uint8 [T, H, W, 3]")
        reply = self._send({"op": "frames", "shape": list(frames.shape)}, frames.tobytes())
        if reply.get("verdict") != "pass":
            raise GuardError(f"face blur verdict: {reply.get('verdict', 'error')}")
        return np.frombuffer(reply["payload"], dtype=np.uint8).reshape(frames.shape)

    def close(self) -> None:
        try:
            self._proc.stdin.close()
            self._proc.wait(timeout=30)
        except Exception:
            self._proc.kill()


def scene_texts(sample: dict) -> list[str]:
    """The texts that the model reads from a prepared scene's sample.json: the prompt and every view caption."""
    texts = [sample.get("prompt", "")]
    texts += [v.get("caption", "") for v in (sample.get("multiview") or {}).get("views", [])]
    out = []
    for t in texts:
        if isinstance(t, str) and t.strip() and t not in out:
            out.append(t)
    if not out:
        raise GuardError("the scene has no prompt to check")
    return out


def check_texts(guard: Guard, texts: list[str]) -> None:
    for i, text in enumerate(texts):
        verdict = guard.text(text)
        print(f"sim_auto_drive: text {i + 1}/{len(texts)}: {verdict}", flush=True)
        if verdict != "pass":
            raise GuardError(f"text guardrail verdict: {verdict}")


def guarded_result(result, guard: Guard):
    """One UI-composited result of the v2 runtime (flashdreams.runtime_v2.step_result.StepResult) with its frames
    through the face blur. It keeps the layout (the WebRTC server checks it against the session), the dtype and the
    value range (float in [-1, 1], integer in [0, 255]), and takes the layouts that the WebRTC server takes."""
    import torch
    from flashdreams.runtime_v2.step_result import StepResult
    from flashdreams.runtime_v2.video_tensor import VideoTensorLayout as L

    out = result.read_output()  # ordered after the producer's CUDA event
    layout = result.output_layout
    one = {
        L.btchw: out.ndim == 5 and out.shape[0] == 1,
        L.bcthw: out.ndim == 5 and out.shape[0] == 1,
        L.bvtchw: out.ndim == 6 and tuple(out.shape[:2]) == (1, 1),
        L.tchw: out.ndim == 4,
    }
    if not one.get(layout, False):
        raise GuardError(f"cannot check a {layout} result of shape {tuple(out.shape)}")
    frames = {
        L.tchw: lambda: out,
        L.btchw: lambda: out[0],
        L.bcthw: lambda: out[0].permute(1, 0, 2, 3),
        L.bvtchw: lambda: out[0, 0],
    }[layout]()
    if frames.shape[1] != 3:
        raise GuardError("the face blur takes RGB frames")
    floating = frames.is_floating_point()
    u8 = ((frames.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8) if floating else frames.to(torch.uint8)
    blurred = guard.frames(u8.permute(0, 2, 3, 1).contiguous().cpu().numpy())
    t = torch.from_numpy(blurred.copy()).to(frames.device).permute(0, 3, 1, 2)
    t = t.to(frames.dtype) / 127.5 - 1.0 if floating else t.to(frames.dtype)
    back = {
        L.tchw: lambda: t,
        L.btchw: lambda: t.unsqueeze(0),
        L.bcthw: lambda: t.permute(1, 0, 2, 3).unsqueeze(0),
        L.bvtchw: lambda: t.unsqueeze(0).unsqueeze(0),
    }[layout]()
    return StepResult(
        step_index=result.step_index,
        output=back.contiguous(),
        frame_count=result.frame_count,
        output_layout=layout,
        metrics=result.metrics,
    )


def register_mode(guard: Guard) -> None:
    """Add webrtc-guarded to FlashDreams' client-window modes (the built-in webrtc window with the face blur)."""
    from flashdreams.runtime_v2 import client_window_factory as cwf
    from flashdreams.runtime_v2.webrtc_client_window import WebRTCClientWindow

    class GuardedWindow(WebRTCClientWindow):
        def write(self, result) -> None:
            super().write(guarded_result(result, guard))

    class GuardedMode(cwf.ClientWindowMode):
        name = MODE

        def add_arguments(self, parser: argparse.ArgumentParser) -> None:
            # Every mode's arguments go on one parser: --host and --port are the built-in webrtc mode's
            pass

        def check_arguments(self, parsed_args: argparse.Namespace) -> None:
            if parsed_args.host not in LOOPBACK:
                raise ValueError("webrtc-guarded serves on 127.0.0.1 only")

        def create(self, parsed_args: argparse.Namespace):
            self.check_arguments(parsed_args)
            return GuardedWindow(host="127.0.0.1", port=parsed_args.port)

        def starting(self, client_window) -> str | None:
            return f"Open {client_window.server.url} in a browser."

    if all(m.name != MODE for m in cwf._BUILTIN_MODES):
        cwf._BUILTIN_MODES = (*cwf._BUILTIN_MODES, GuardedMode())


def runner_argv(scene_dir: Path, views: int, port: int, checkpoint: str, no_ui: bool) -> list[str]:
    argv = [
        APP,
        "--mode",
        MODE,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--",
        "--scene",
        str(scene_dir),
        "--views",
        str(views),
        "--checkpoint",
        checkpoint,
    ]
    return argv + (["--no-ui"] if no_ui else [])


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--guard-python", required=True)
    ap.add_argument("--guard-script", required=True)
    ap.add_argument("--guard-env", action="append", default=[], help="K=V for the worker's environment")
    ap.add_argument("--scene", choices=sorted(SCENES), default="residential")
    ap.add_argument("--views", type=int, choices=(1, 4, 7), default=1)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--no-ui", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    env = {}
    for kv in args.guard_env:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            print(f"sim_auto_drive: --guard-env takes K=V (got {kv!r})", file=sys.stderr)
            return 2
        env[k] = v
    try:
        guard = Guard.spawn([args.guard_python, "-I", args.guard_script], env)
    except GuardError as e:
        print(f"sim_auto_drive: stopped: {e}", file=sys.stderr)
        return 3
    try:
        from cosmos3_nano_sim_auto.scenes import prepare_scene
        from flashdreams.runtime_v2.cli import entrypoint

        # The UI's scene picker can switch to any built-in scene during the drive: check the texts of all of them
        dirs = {name: Path(prepare_scene(Path(SCENES[name]))) for name in sorted(SCENES)}
        texts = []
        for d in dirs.values():
            texts += [t for t in scene_texts(json.loads((d / "sample.json").read_text())) if t not in texts]
        check_texts(guard, texts)
        scene_dir = dirs[args.scene]
        register_mode(guard)
        entrypoint(runner_argv(scene_dir, args.views, args.port, args.checkpoint, args.no_ui))
        return 0
    except GuardError as e:
        print(f"sim_auto_drive: stopped: {e}", file=sys.stderr)
        return 3
    finally:
        guard.close()


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())

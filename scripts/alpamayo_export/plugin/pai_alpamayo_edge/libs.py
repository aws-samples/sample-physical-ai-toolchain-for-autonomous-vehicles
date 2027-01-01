"""libs.py: the shared libraries that pai_action_loop may load from outside runtime/. Standard library only.

Only the C / C++ runtime and the NVIDIA driver libraries, so that the loop never loads the host's apt TensorRT, the
driver container's CUDA 12 or a venv library. runtime_tree.py and loop.py use this same rule
(docs/design/alpamayo-export.md D7).
"""

from __future__ import annotations

import os
import re

SYSTEM_DIRS = ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/lib64", "/usr/lib64", "/lib", "/usr/lib")
DRIVER_DIRS = SYSTEM_DIRS + ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib")
# glibc and the GCC C++ runtime
SYSTEM_LIBS = re.compile(
    r"ld-linux-x86-64\.so\.2|lib(?:c|m|mvec|dl|rt|pthread|util|resolv)\.so\.\d+|"
    r"libstdc\+\+\.so\.6(?:\.[0-9.]+)?|libgcc_s\.so\.1"
)
# The NVIDIA driver (some names carry the driver version: libnvidia-gpucomp.so.580.95.05)
DRIVER_LIBS = re.compile(r"libcuda\.so(?:\.\d+)*|libcudadebugger\.so(?:\.\d+)*|libnvidia-[a-z0-9_-]+\.so(?:\.\d+)*")
# The basename of a maps line path
SHARED_OBJECT = re.compile(r"[^/]+\.so(?:\.[0-9]+)*")


def is_shared_object(path: str) -> bool:
    return bool(SHARED_OBJECT.fullmatch(os.path.basename(path)))


def outside_reason(path: str, runtime_root: str) -> str | None:
    """Why a shared library path is not allowed, or None. Paths under runtime_root are allowed."""
    root = os.path.realpath(runtime_root)
    real = os.path.realpath(path)
    if os.path.commonpath([root, real]) == root:
        return None
    name, d = os.path.basename(path), os.path.dirname(path)
    if SYSTEM_LIBS.fullmatch(name) and d in SYSTEM_DIRS:
        return None
    if DRIVER_LIBS.fullmatch(name) and d in DRIVER_DIRS:
        return None
    return f"{path} is mapped from outside {runtime_root} (only the C / C++ runtime and the NVIDIA driver may be)"

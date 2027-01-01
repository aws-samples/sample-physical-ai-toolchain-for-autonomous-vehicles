"""edge_request.py: the pai_action_loop request for one inference (docs/design/alpamayo-export.md D6, D7).

Standard library, numpy and Pillow only. The AlpaSim plugin and the accuracy check use this same function. The
trajectory replaces the history placeholder, else it goes after the last image, as in upstream's example. The last
assistant message (the <|cot_start|> continuation) is not sent.
"""

from __future__ import annotations

import os
import re

HISTORY_STEPS = 16
# Edge-LLM's Alpamayo template writes 3 <|traj_history|> per point (cpp/chatTemplate/chatTemplate.cpp at the tag)
TRAJ_PLACEHOLDER = re.compile(r"<\|traj_history_start\|>(?:<\|traj_history\|>)*<\|traj_history_end\|>")
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "max_generate_length")


def _array(x):
    import numpy as np

    for attr in ("detach", "cpu", "numpy"):  # a torch tensor (also on the GPU)
        if hasattr(x, attr) and not isinstance(x, np.ndarray):
            x = getattr(x, attr)()
    return np.asarray(x)


def image_hwc(image):
    """A uint8 image as HWC (a 3-channel CHW image is transposed)."""
    import numpy as np

    a = _array(image)
    if a.dtype != np.uint8 or a.ndim != 3:
        raise ValueError(f"an image must be uint8 [3, H, W] or [H, W, 3], got {a.dtype} {list(a.shape)}")
    if a.shape[0] == 3 and a.shape[2] != 3:
        a = a.transpose(1, 2, 0)
    if a.shape[2] != 3:
        raise ValueError(f"an image must have 3 channels, got {list(a.shape)}")
    return np.ascontiguousarray(a)


def history_points(ego_history_xyz) -> list[list[float]]:
    """The past ego positions ((1, 1, 16, 3) or a similar shape) as 16 x [x, y, z]."""
    a = _array(ego_history_xyz).reshape(-1, 3)
    if a.shape[0] != HISTORY_STEPS:
        raise ValueError(f"the ego history has {a.shape[0]} points, Alpamayo (1) takes {HISTORY_STEPS}")
    return [[float(v) for v in p] for p in a.tolist()]


def _text(message) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "".join(str(c.get("text", "")) for c in content or [] if isinstance(c, dict) and c.get("type") == "text")


def build(messages: list, ego_history_xyz, sampling: dict, image_dir: str, png_level: int = 1) -> tuple[dict, dict]:
    """(request, info). info: images (count), trajectory (placeholder / after_images), dropped_assistant."""
    from PIL import Image

    missing = [k for k in SAMPLING_KEYS if k not in sampling]
    if missing:
        raise ValueError(f"sampling settings missing: {missing}")
    msgs = list(messages)
    dropped = None
    if msgs and isinstance(msgs[-1], dict) and msgs[-1].get("role") == "assistant":
        dropped = _text(msgs[-1])
        msgs = msgs[:-1]
    traj = {"type": "trajectory", "trajectory": history_points(ego_history_xyz)}
    out, n_images, placed = [], 0, None
    for m in msgs:
        role, content = m.get("role"), m.get("content")
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"message role {role!r}")
        items = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
        new = []
        for item in items:
            kind = item.get("type") if isinstance(item, dict) else None
            if kind == "image":
                path = os.path.join(image_dir, f"image_{n_images:03d}.png")
                Image.fromarray(image_hwc(item.get("image"))).save(path, format="PNG", compress_level=png_level)
                new.append({"type": "image", "image": path})
                n_images += 1
            elif kind == "text":
                text = str(item.get("text", ""))
                hits = list(TRAJ_PLACEHOLDER.finditer(text))
                if not hits:
                    new.append({"type": "text", "text": text})
                    continue
                if len(hits) > 1 or placed or role != "user":
                    raise ValueError("the trajectory placeholder may appear once, in a user message")
                before, after = text[: hits[0].start()], text[hits[0].end() :]
                new += [{"type": "text", "text": before}] if before else []
                new.append(traj)
                new += [{"type": "text", "text": after}] if after else []
                placed = "placeholder"
            else:
                raise ValueError(f"content type {kind!r} (Alpamayo takes text, image and trajectory)")
        out.append({"role": role, "content": new})
    if placed is None:
        users = [m for m in out if m["role"] == "user"]
        if not users:
            raise ValueError("no user message")
        content = users[-1]["content"]
        last = max((i for i, c in enumerate(content) if c["type"] == "image"), default=-1)
        content.insert(last + 1, traj)
        placed = "after_images"
    request = {"batch_size": 1, **{k: sampling[k] for k in SAMPLING_KEYS}, "requests": [{"messages": out}]}
    return request, {"images": n_images, "trajectory": placed, "dropped_assistant": dropped}

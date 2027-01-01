"""Cosmos-Embed1 video and text embeddings for Stage 4.

run_embed.sh, run_query.sh and the search runtime (load_text, CPU) share it, so the index and the queries use the same
model, preprocessing and normalisation.
"""

import contextlib
import os
import re
import sys
import traceback

# The runners pass the model and commit from pins.env. trust_remote_code runs only that commit's code, never main's
MODEL_ID = os.environ.get("EMBED_MODEL_ID", "nvidia/Cosmos-Embed1-448p")


def pinned_revision(env_var: str = "EMBED_MODEL_REVISION") -> str | None:
    """A 40-hex HF commit, else exit (ALLOW_UNPINNED=1 warns and goes on)"""
    rev = os.environ.get(env_var, "")
    if re.fullmatch(r"[0-9a-f]{40}", rev):
        return rev
    if os.environ.get("ALLOW_UNPINNED") == "1":
        print(
            f"[embed] WARN: {env_var}={rev or '(unset)'} is not a commit — ALLOW_UNPINNED=1, loading {rev or 'main'}",
            file=sys.stderr,
        )
        return rev or None
    print(
        f"[embed] FATAL: {env_var} must be a 40-hex Hugging Face commit (stacks/pins.py → pins.env; "
        "ALLOW_UNPINNED=1 to override)",
        file=sys.stderr,
    )
    sys.exit(2)


_processor = None
_model = None
_dtype = None
_device = "cuda"  # load_text sets cpu
# get_text_embeddings uses only these
TEXT_PREFIXES = ("qformer.bert.", "text_proj.")


def load(model_id: str = MODEL_ID) -> None:
    """Load the model, or print a diagnosis and exit"""
    global _processor, _model, _dtype
    if _model is not None:
        return
    revision = pinned_revision()
    try:
        from transformers import AutoModel, AutoProcessor

        _processor = AutoProcessor.from_pretrained(model_id, revision=revision, trust_remote_code=True)
        # FP32: the index and each query use the same dtype
        _model = AutoModel.from_pretrained(model_id, revision=revision, trust_remote_code=True).to(_device).eval()
        _dtype = next(_model.parameters()).dtype
        print(
            f"[embed] model loaded: {model_id}@{revision or 'main'}. public methods: "
            f"{[m for m in dir(_model) if 'embed' in m.lower() or 'encode' in m.lower()]}"
        )
    except Exception:
        traceback.print_exc()
        print("[embed] FATAL: model load failed — read the usage on the model card and fix the API calls")
        sys.exit(2)


def text_state(weights: dict) -> dict:
    """Only the shard's text tower tensors, floats as FP32"""
    return {k: (v.float() if v.is_floating_point() else v) for k, v in weights.items() if k.startswith(TEXT_PREFIXES)}


@contextlib.contextmanager
def _params_on_meta():
    """Put the parameters made here on the meta device (no memory). The buffers stay on the CPU."""
    import torch

    register = torch.nn.Module.register_parameter

    def on_meta(module, name, param):
        if param is not None and not param.is_meta:
            param = torch.nn.Parameter(param.to("meta"), requires_grad=param.requires_grad)
        register(module, name, param)

    torch.nn.Module.register_parameter = on_meta
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = register


def _build_empty(config, revision: str):
    """The model skeleton from the config, its parameters on meta"""
    from transformers import AutoModel

    with _params_on_meta():
        return AutoModel.from_config(config, trust_remote_code=True, code_revision=revision)


def load_text(model_id: str, revision: str, weights: dict, threads: int = 2) -> None:
    """Load only the text tower on the CPU, for the search runtime. The config, code and tokenizer must be this commit
    in the offline HF cache (server.py checks them). FP32, as the GPU index: BF16 swaps the ranks of close clips"""
    global _processor, _model, _dtype, _device
    import torch
    from transformers import AutoConfig, AutoProcessor

    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError(f"revision must be a 40-hex commit: {revision!r}")
    torch.set_num_threads(threads)
    state = text_state(weights)
    config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    model = _build_empty(config, revision)
    model.load_state_dict(state, strict=False, assign=True)
    del model.visual_encoder  # still on meta, not used
    left = [
        n
        for prefix, m in (("qformer.bert", model.qformer.bert), ("text_proj", model.text_proj))
        for n, p in m.named_parameters(prefix=prefix)
        if p.is_meta
    ]
    if not state or left:
        raise RuntimeError(f"text tower weights missing: {left[:5] or 'none in the shard'}")
    _processor = AutoProcessor.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    _model, _dtype, _device = model.eval(), torch.float32, "cpu"
    print(f"[embed] text tower loaded on cpu: {len(state)} tensors, {threads} threads")


def read_frames(path, n=8):
    import av

    frames = []
    with av.open(path, format="mp4") as c:  # lake clips are mp4: do not let the content select the demuxer
        stream = c.streams.video[0]
        total = stream.frames or 64
        step = max(total // n, 1)
        for i, f in enumerate(c.decode(stream)):
            if i % step == 0:
                frames.append(f.to_ndarray(format="rgb24"))
            if len(frames) >= n:
                break
    # The model takes exactly n frames: a shorter clip repeats its last one. This line does not change the frames
    # of a longer clip, so index_version.PREPROCESSING stays
    return frames + frames[-1:] * (n - len(frames))


def to_vec(out):
    import torch

    if torch.is_tensor(out):
        v = out
    else:
        v = None
        for attr in (
            "visual_proj",
            "text_proj",
            "video_embeddings",
            "text_embeddings",
            "pooler_output",
            "last_hidden_state",
        ):
            if hasattr(out, attr) and torch.is_tensor(getattr(out, attr)):
                v = getattr(out, attr)
                break
        if v is None and isinstance(out, (tuple, list)):
            v = next(x for x in out if torch.is_tensor(x))
        if v is None:
            raise TypeError(f"no tensor in output: {type(out)}")
    v = v.float().cpu().numpy().reshape(-1)
    return (v / ((v**2).sum() ** 0.5 + 1e-8)).tolist()


def to_model_inputs(inputs):
    import torch

    out = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            v = v.to(_device)
            if v.is_floating_point():
                v = v.to(_dtype)
        out[k] = v
    return out


def embed_video(path):
    import numpy as np
    import torch

    load()
    frames = read_frames(path)
    video = np.stack(frames).transpose(0, 3, 1, 2)  # T,C,H,W
    video = video[None, ...]  # B,T,C,H,W [0-255]
    # The processor needs an array in BTCHW shape: a list of frames gives ValueError
    inputs = to_model_inputs(_processor(videos=video, return_tensors="pt"))
    with torch.no_grad():
        out = _model.get_video_embeddings(**inputs)
    return to_vec(out)


def embed_text(q):
    import torch

    load()
    inputs = to_model_inputs(_processor(text=[q], return_tensors="pt"))
    with torch.no_grad():
        out = _model.get_text_embeddings(**inputs)
    return to_vec(out)

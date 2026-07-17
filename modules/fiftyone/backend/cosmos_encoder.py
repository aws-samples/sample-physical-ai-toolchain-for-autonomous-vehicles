"""Cosmos-Embed1-336p text encoder — loaded once, resident on GPU."""

from __future__ import annotations

import logging

import torch
from transformers import AutoModel, AutoProcessor

logger = logging.getLogger(__name__)

_encoder: CosmosTextEncoder | None = None


class CosmosTextEncoder:
    """Cosmos-Embed1-336p text encoder — loaded once, resident in GPU memory."""

    def __init__(
        self,
        model_name: str = "nvidia/Cosmos-Embed1-336p",
        device: str = "cuda",
    ) -> None:
        self._device = device
        self._model_name = model_name

        logger.info("Loading Cosmos-Embed1 model %s onto %s ...", model_name, device)
        self._model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device).eval()

        self._processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
        logger.info("Cosmos-Embed1 model loaded and ready on %s.", device)

    def encode(self, text: str) -> list[float]:
        """Encode a text query into a 768-dimensional L2-normalized vector."""
        if not text or not text.strip():
            raise ValueError("Query text must not be empty or whitespace-only.")

        inputs = self._processor(text=[text])
        input_ids = inputs["input_ids"].to(self._device)
        attention_mask = inputs["attention_mask"].to(self._device)

        with torch.no_grad():
            output = self._model.get_text_embeddings(input_ids, attention_mask)

        vec = output.text_proj[0]  # shape: (768,)
        return vec.float().cpu().tolist()

    def is_ready(self) -> bool:
        return (
            self._model is not None
            and self._processor is not None
            and torch.cuda.is_available()
        )


def get_encoder() -> CosmosTextEncoder:
    """Return the singleton encoder, creating it on first call."""
    global _encoder
    if _encoder is None:
        _encoder = CosmosTextEncoder()
    return _encoder

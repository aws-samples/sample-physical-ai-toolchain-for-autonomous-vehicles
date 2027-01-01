"""pai_alpamayo_edge: the AlpaSim driver alpamayo_edge, an Alpamayo (1) export on TensorRT Edge-LLM engines.

An import does nothing: the AlpaSim driver-check imports the package without a GPU or a network. The accuracy check
uses this wheel's loop.py and edge_request.py unchanged (docs/design/alpamayo-export.md D6, D7).
"""

from __future__ import annotations

import json
from importlib import resources

__all__ = ["export_record"]


def export_record() -> dict:
    """The export.json in this wheel."""
    return json.loads(resources.files(__name__).joinpath("export.json").read_text(encoding="utf-8"))

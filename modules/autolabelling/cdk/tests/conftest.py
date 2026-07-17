"""conftest.py — add autolabelling cdk dir to sys.path for autolabelling_cdk import."""
import sys
from pathlib import Path

_cdk_dir = str(Path(__file__).resolve().parent.parent)
if _cdk_dir not in sys.path:
    sys.path.insert(0, _cdk_dir)

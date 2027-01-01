"""Pass stdin through for_terminal of pipeline_cli/core/mask.py to stdout, or import for_terminal from here.

Its input is text that a desktop, a desktop role or a result.json wrote. mask.py loads by path, not through the
pipeline_cli package, so a python3 older than the CLI's also runs this filter.
"""

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_pai_mask_lines_mask", Path(__file__).resolve().parents[2] / "pipeline_cli" / "core" / "mask.py"
)
mask = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mask)
for_terminal = mask.for_terminal


def main() -> int:
    # Bytes in: bad UTF-8 is replaced, so it cannot stop the filter and the output
    for raw in sys.stdin.buffer:
        sys.stdout.buffer.write(for_terminal(raw.decode("utf-8", "replace")).encode("utf-8"))
        sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())

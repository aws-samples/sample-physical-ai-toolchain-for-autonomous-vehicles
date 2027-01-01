"""scripts/ncore_clip.sh and scripts/run_nurec.sh list only the folder of a PhysicalAI-AV clip."""

import re

import pytest

from helpers import ROOT, run_python

HUB = """
import os
class F:
    def __init__(self, path, size=None):
        self.path = path
        if size is not None:
            self.size = size
class HfApi:
    def list_repo_tree(self, repo, path, *, repo_type, revision):
        assert path == "clips/c1" or path == "clips/gone", path
        if path == "clips/gone":
            raise EntryNotFoundError(path)
        return [F("clips/c1/a.json", 1), F("clips/c1/b.itar", 2), F("clips/c1/sub")]
def hf_hub_download(repo, name, *, repo_type, revision):
    assert (repo, repo_type, revision) == ("org/set", "dataset", "rev1") and name != "clips/c1/sub"
    p = os.path.join(os.environ["SNAP"], name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").close()
    return p
from huggingface_hub.errors import EntryNotFoundError
"""


@pytest.mark.parametrize("script", ["scripts/ncore_clip.sh", "scripts/run_nurec.sh"])
def test_a_clip_download_lists_only_the_folder_of_the_clip(tmp_path, script):
    text = (ROOT / script).read_text()
    [code] = re.findall(r"python -c '\n(import os, sys\n.*?)\n' ", text, re.S)
    hub = tmp_path / "lib/huggingface_hub"
    hub.mkdir(parents=True)
    (hub / "__init__.py").write_text(HUB)
    (hub / "errors.py").write_text("class EntryNotFoundError(Exception):\n    pass\n")
    prog = tmp_path / "clip.py"
    prog.write_text(f"import sys\nsys.path.insert(0, {str(tmp_path / 'lib')!r})\n{code}\n")
    snap = tmp_path / "snapshots/abc"
    for clip, want in (("c1", str(snap)), ("gone", "absent")):
        r = run_python(
            prog, "org/set", clip, "rev1", capture_output=True, text=True, env={"SNAP": str(snap)}, timeout=60
        )
        assert (r.returncode, r.stdout.strip()) == (0, want), r.stderr
    assert sorted(p.name for p in (snap / "clips/c1").iterdir()) == ["a.json", "b.itar"]

"""The fine-tuned checkpoint of the Alpamayo 2 Edge bench: the plan, the dispatch and the bench's checks
(docs/design/alpamayo2-edge.md D15)."""

from __future__ import annotations

import re
import subprocess

import pytest

from helpers import ROOT, code_only, load_module
from stacks import layout
from test_alpamayo2_edge import BENCH, _launch

SET = "s3://gpu-bucket/datasets/alpamayo2edge/samples/set1/" + "ab" * 32 + "/"


def _sft_run():
    """A made-up 2edgesft run: (its ID, its folder)."""
    rid = layout.new_run_id(ms=1_700_000_000_000)
    return rid, layout.run_prefix("alpamayo2edgesft", rid)


def test_the_launcher_plans_the_last_checkpoint_of_the_run_and_tags_its_key(tmp_path):
    """A complete checkpoint has config.json and weights. Another bench or a failed lookup stops the plan before any
    request."""
    rid, folder = _sft_run()
    keys = " ".join(
        f"{folder}model/checkpoint-{n}/{f}"
        for n, files in ((33, ("config.json", "model.safetensors")), (99, ("config.json", "model.safetensors")),
                         (120, ("config.json",)))
        for f in files
    )  # fmt: skip
    env = {
        "ALPAMAYO_VERSION": "2edge",
        "ALPAMAYO_ARGS": "own-sft",
        "ALPAMAYO_SAMPLES": SET,
        "ALPAMAYO_CHECKPOINT_RUN": rid,
        "FAKE_RUNS": folder,
        "FAKE_CKPT_KEYS": keys,
    }
    r, calls = _launch(tmp_path, **env)
    assert r.returncode == 0 and "DRY_RUN ok" in r.stdout, (r.stdout, r.stderr)
    want = f"{folder}model/checkpoint-99"
    assert f"checkpoint: s3://gpu-bucket/{want}/" in r.stdout
    (ri,) = [c for c in calls if "run-instances" in c]
    instance = next(x for x in ri if x.startswith("ResourceType=instance,"))
    assert f"{{Key=AlpamayoCheckpoint,Value={want}}}" in instance, instance
    for bad, code in (
        ({"ALPAMAYO_VERSION": "2edgesft", "ALPAMAYO_ARGS": "s1", "ALPAMAYO_SAMPLES": ""}, 2),
        ({"ALPAMAYO_CHECKPOINT_RUN": "runs/x"}, 2),
        ({"FAKE_RUNS": ""}, 1),  # no run of that ID
        ({"FAKE_CKPT_KEYS": f"{folder}model/checkpoint-5/config.json"}, 1),  # no weights
    ):
        r, calls = _launch(tmp_path, **{**env, **bad})
        assert r.returncode == code and not [c for c in calls if "run-instances" in c], (bad, r.stderr)
    script = code_only((ROOT / "bin/launch-alpamayo.sh").read_text())
    assert 'CAT+=(--param "ALPAMAYO_CHECKPOINT_RUN=$CKPT_RUN")' in script  # the register names its parent


def test_the_bench_takes_only_a_checkpoint_key_of_a_2edgesft_run_and_keeps_its_own_weights(tmp_path):
    """Another key stops the bench after its billing guard. Only generation_config.json comes from the Hub. The
    dispatcher gives the tag to the 2 Edge bench only."""
    text = code_only((ROOT / BENCH).read_text())
    rid, folder = _sft_run()
    check = re.search(r'^CHECKPOINT="\$\{A2E_CHECKPOINT:-\}".*?^fi\n', text, re.M | re.S).group(0)
    part = tmp_path / "check.sh"
    part.write_text("A2E_CHECKPOINT=$1\nsudo() { :; }\n" + check + 'echo "[$CHECKPOINT_RUN]"\n')
    for key, ok in (
        (f"{folder}model/checkpoint-99", True),
        ("", True),
        (f"{folder}model/checkpoint-99/../../x", False),
        (f"runs/stage=alpamayo2edge/dt=2026-12-03/run_id={rid}/model/checkpoint-9", False),
        (f"{folder}outputs", False),
    ):
        r = subprocess.run(["bash", str(part), key], capture_output=True, text=True, timeout=30)
        assert (r.returncode == 0) == ok, (key, r.stdout)
        if ok:
            assert r.stdout.strip().endswith(f"[{rid if key else ''}]"), r.stdout
    (dl,) = [
        b for b in re.findall(r'^if \[ -n "\$CHECKPOINT" \]; then\n.*?^fi\n', text, re.M | re.S) if "ckpt/a2e" in b
    ]
    assert 'aws s3 cp "s3://$BUCKET/$CHECKPOINT/" "$HOME/ckpt/a2e/" --recursive' in dl
    assert "grep -q '\"Alpamayo2Edge\"'" in dl and "--only generation_config.json" in dl
    assert 'run_record model "s3://$BUCKET/$CHECKPOINT/" "sha256:$CKPT_SHA" s3' in dl
    assert 'run_record parent alpamayo2edgesft "$CHECKPOINT_RUN"' in text
    dispatch = (ROOT / "scripts/alpamayo_bench.sh").read_text()
    assert "TAG_CHECKPOINT=$(get_tag AlpamayoCheckpoint)" in dispatch
    assert re.search(
        r'\[ "\$SCRIPT" != alpamayo2edge_bench\.sh \] \\\n *&& \{ echo "WARNING: AlpamayoCheckpoint', dispatch
    )


@pytest.mark.parametrize("name", ["model.safetensors", "00000.safetensors", "model.safetensors.index.json", "a/b.json"])
def test_the_bench_download_only_takes_small_files_never_weights(tmp_path, name):
    """--only fills in the small files that a checkpoint lacks, so its own weights stay the ones that load."""
    b2e = load_module("bench2edge_ckpt", ROOT / "scripts/bench2edge.py")
    with pytest.raises(ValueError, match="never its weights"):
        b2e.download("0" * 40, str(tmp_path), [name])
    assert not any(tmp_path.iterdir())

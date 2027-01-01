"""`launch alpamayo-export`, offline: no GPU, upstream runtime, Hugging Face or AWS (docs/design/alpamayo-export.md)."""

from __future__ import annotations

import importlib
import io
import json
import os
import re
import secrets
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import pytest

import cfn
from helpers import (
    ALPASIM_PIN,
    CLI,
    alpasim_clone,
    cli_command,
    code_only,
    load_module,
    pins_env,
    run_python,
    script_default,
)
from stacks import pins
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
RUNNER = ROOT / "scripts/run_alpamayo_export.sh"
CODE = code_only(RUNNER.read_text())
EXPORT = ROOT / "scripts/alpamayo_export"
PLUGIN_SRC = EXPORT / "plugin"
TD = load_module("tree_digest", EXPORT / "tree_digest.py")
CC = load_module("ckpt_check", EXPORT / "ckpt_check.py")
EC = load_module("export_check", EXPORT / "export_check.py")
ACC = load_module("accuracy", EXPORT / "accuracy.py")
RT = load_module("runtime_tree", EXPORT / "runtime_tree.py")
LIBS = load_module("pai_edge_libs", PLUGIN_SRC / "pai_alpamayo_edge/libs.py")
BP = load_module("build_plugin", EXPORT / "build_plugin.py")
DP = load_module("driver_plugin", ROOT / "scripts/driver_plugin.py")

# The shape of R1's config.json at the pin, with its edge cases: a _target_ outside alpamayo_r1, "???" values and the
# action space twice
R1_ACTION_SPACE = {"_target_": "alpamayo_r1.action_space.UnicycleAccelCurvatureActionSpace", "n_waypoints": 64}
R1_CONFIG = {
    "model_type": "alpamayo_r1",
    "attn_implementation": "flash_attention_2",
    "min_pixels": 163840,
    "action_space_cfg": R1_ACTION_SPACE,
    "traj_tokenizer_cfg": {
        "_target_": "alpamayo_r1.action_space.discrete_action_space.DiscreteTrajectoryTokenizer",
        "action_space_cfg": R1_ACTION_SPACE,
    },
    "diffusion_cfg": {"_target_": "alpamayo_r1.diffusion.FlowMatching", "_recursive_": False, "x_dims": "???"},
    "action_in_proj_cfg": {"_target_": "torch.nn.Linear", "in_features": 2},
}
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


def _at(s: str) -> int:
    """The place of s in the runner's code, where it is once."""
    assert CODE.count(s) == 1, s
    return CODE.index(s)


def _show(clone: Path, rel: str) -> str:
    """A file of AlpaSim at the pinned patch base, from a local clone."""
    return subprocess.run(
        ["git", "-C", str(clone), "show", f"{pins.ALPASIM_PATCH_BASE}:{rel}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _tree(root, config=None, extra=None):
    """An R1-shaped Hugging Face tree."""
    root.mkdir(parents=True, exist_ok=True)
    files = {
        "config.json": json.dumps(R1_CONFIG if config is None else config),
        "model.safetensors.index.json": json.dumps({"weight_map": {"a": SHARDS[0], "b": SHARDS[1]}}),
        "LICENSE": "OpenMDW",
        "README.md": "card",
        ".gitattributes": "*.safetensors filter=lfs",
        **{s: s for s in SHARDS},
        **(extra or {}),
    }
    for name, body in files.items():
        if body is None:
            continue
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(body)
    return root


def _check(tmp_path, ckpt, pinned=None):
    base = tmp_path / "base-config.json"
    base.write_text(json.dumps(R1_CONFIG))
    return CC.check(str(ckpt), str(base), pinned)


def test_the_pinned_r1_tree_is_staged_and_checked(tmp_path):
    """hf download's metadata is neither staged nor in the digest, so a copy of the same files has the same digest."""
    src = _tree(tmp_path / "snapshot", extra={".cache/huggingface/download/config.json.metadata": "x"})
    kept = CC.stage(str(src), str(tmp_path / "ckpt"))
    assert sorted(kept) == sorted(
        ["config.json", "model.safetensors.index.json", "LICENSE", "README.md", ".gitattributes", *SHARDS]
    )
    assert not (tmp_path / "ckpt/.cache").exists()
    text, digest = _check(tmp_path, tmp_path / "ckpt")
    assert len(text.splitlines()) == len(kept) and digest == CC.digest_of(str(src))
    assert _check(tmp_path, tmp_path / "ckpt", pinned=digest)[1] == digest
    with pytest.raises(CC.CheckError, match="ALPAMAYO_CHECKPOINT_SHA256"):
        _check(tmp_path, tmp_path / "ckpt", pinned="0" * 64)
    # a fine-tune saved with the base model named explicitly
    ft = _tree(tmp_path / "ft", config={**R1_CONFIG, "vlm_name_or_path": CC.BASE_MODEL})
    assert _check(tmp_path, ft)[1]


@pytest.mark.parametrize(
    "change,match",
    [
        ({"extra": {"pytorch_model.bin": "pickle"}}, "allowlist"),
        ({"extra": {"modeling_alpamayo.py": "import os"}}, "allowlist"),
        ({"extra": {"sub/model-00003.safetensors": "x"}}, "allowlist"),
        ({"config": {**R1_CONFIG, "auto_map": {"AutoModel": "x.Y"}}}, "auto_map"),
        (
            {
                "config": {
                    **R1_CONFIG,
                    "action_space_cfg": {"_target_": "alpamayo_r1.helper.os.system", "command": "id"},
                }
            },
            "_target_",
        ),
        ({"config": {**R1_CONFIG, "diffusion_cfg": {"_target_": ["alpamayo_r1.diffusion.FlowMatching"]}}}, "_target_"),
        ({"config": {**R1_CONFIG, "diffusion_cfg": {**R1_CONFIG["diffusion_cfg"], "_args_": ["rm"]}}}, "underscore"),
        ({"config": {**R1_CONFIG, "vlm_name_or_path": None}}, "vlm_name_or_path"),
        ({"config": {**R1_CONFIG, "vlm_name_or_path": "/opt/another-vlm"}}, "vlm_name_or_path"),
        ({"config": {**R1_CONFIG, "min_pixels": "${oc.env:HF_TOKEN}"}}, "interpolation"),
        ({"config": {**R1_CONFIG, "model_type": "alpamayo_1_5"}}, "model_type"),
        ({"extra": {SHARDS[1]: None}}, "not in the checkpoint"),
        ({"extra": {"model-00009-of-00009.safetensors": "x"}}, "not in the index"),
    ],
)
def test_the_checkpoint_check_refuses_before_any_third_party_code(tmp_path, change, match):
    ckpt = _tree(tmp_path / "ckpt", **change)
    with pytest.raises(CC.CheckError, match=match):
        _check(tmp_path, ckpt)


def test_an_s3_checkpoint_is_listed_first_and_a_link_in_the_tree_is_refused(tmp_path):
    listing = tmp_path / "listing.json"
    keys = [
        "datasets/alpamayo/ft/",
        "datasets/alpamayo/ft/config.json",
        "datasets/alpamayo/ft/model.safetensors.index.json",
        *(f"datasets/alpamayo/ft/{s}" for s in SHARDS),
        "datasets/alpamayo/ft/.cache/huggingface/x",
    ]
    listing.write_text(json.dumps({"Contents": [{"Key": k} for k in keys]}))
    assert CC.plan(str(listing), "datasets/alpamayo/ft/") == sorted(
        ["config.json", "model.safetensors.index.json", *SHARDS]
    )
    listing.write_text(json.dumps({"Contents": [{"Key": k} for k in keys + ["datasets/alpamayo/ft/optimizer.pt"]]}))
    with pytest.raises(CC.CheckError, match="optimizer.pt"):
        CC.plan(str(listing), "datasets/alpamayo/ft/")
    ckpt = _tree(tmp_path / "ckpt")
    os.remove(ckpt / SHARDS[0])
    os.symlink("/etc/passwd", ckpt / SHARDS[0])
    with pytest.raises(CC.tree_digest.TreeError, match="symbolic link"):
        _check(tmp_path, ckpt)


@pytest.mark.parametrize("repo,rev", [pins.QWEN3_VL, pins.QWEN3_VL_2B])
def test_the_base_model_snapshot_is_exactly_its_files_and_main_points_at_the_pin(tmp_path, repo, rev):
    """A JSON file with auto_map is remote code (D4)."""
    hub = tmp_path / "hub"
    root = hub / ("models--" + repo.replace("/", "--"))
    snap = root / "snapshots" / rev
    snap.mkdir(parents=True)
    for n in CC.BASE_FILES[repo]:
        (snap / n).write_text("{}")
    CC.base(str(hub), repo, rev)
    assert (root / "refs/main").read_text() == rev
    for n in [n for n in CC.BASE_FILES[repo] if n.endswith(".json")]:
        (snap / n).write_text(json.dumps({"processor_class": "X", "auto_map": {"AutoProcessor": "processing.X"}}))
        with pytest.raises(CC.CheckError, match=f"{re.escape(n)} has auto_map"):
            CC.base(str(hub), repo, rev)
        (snap / n).write_text("{}")
    (snap / "processing.py").write_text("")
    with pytest.raises(CC.CheckError, match="files"):
        CC.base(str(hub), repo, rev)


def test_a_base_repository_without_a_file_list_is_never_fetched(capsys):
    """Only the two pinned Qwen3-VL repositories have file lists."""
    with pytest.raises(CC.CheckError, match="no base file list"):
        CC.base_files("Qwen/Qwen3-VL-4B-Instruct")
    assert CC.main(["base-files", "--repo", "Qwen/Qwen3-VL-4B-Instruct"]) == 1 and capsys.readouterr().out == ""
    assert CC.main(["base-files", "--repo", "Qwen/Qwen3-VL-2B-Instruct"]) == 0
    assert capsys.readouterr().out.split() == list(CC.BASE_FILES["Qwen/Qwen3-VL-2B-Instruct"])


def test_the_tree_digest_is_order_free_and_sees_every_byte_and_file(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, order in ((a, ("x/1", "y", "x/2")), (b, ("x/2", "y", "x/1"))):
        for n in order:
            (root / n).parent.mkdir(parents=True, exist_ok=True)
            (root / n).write_text(n)
    assert TD.write(str(a)) == TD.write(str(b))
    assert (a / TD.NAME).read_text().splitlines()[0].endswith("  x/1")
    (b / "y").write_text("Y")
    (a / "z").write_text("z")
    assert len({TD.write(str(a)), TD.write(str(b)), TD.digest(TD.sums(str(a), ["x/1", "x/2", "y"]))}) == 3


def _onnx(tmp_path, visual_config=None, preprocessor=True):
    """An exporter output tree."""
    d = tmp_path / "onnx"
    for p in EC.PARTS:
        (d / p).mkdir(parents=True)
        (d / p / "model.onnx").write_bytes(b"\x08\x07")
    (d / "llm/weights.bin").write_bytes(b"\0" * 8)
    if preprocessor:
        (d / "visual/preprocessor_config.json").write_text("{}")
    (d / "visual/config.json").write_text(json.dumps(visual_config or {}))
    (d / "llm/tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": [{"id": 151935}]})
    )
    return d


def test_the_export_checks_stop_on_a_missing_part_and_external_data_outside_onnx(tmp_path):
    """External data must be a regular file inside onnx/ (D3)."""
    d = _onnx(tmp_path)
    assert EC.part_errors(str(d)) == []
    os.remove(d / "action/model.onnx")
    assert EC.part_errors(str(d)) == ["onnx/action/ has no .onnx file"]
    model = str(d / "llm/model.onnx")
    assert EC.external_errors(model, ["weights.bin"], str(d)) == []
    (tmp_path / "outside.bin").write_bytes(b"x")
    for loc in ("../../outside.bin", "/etc/passwd", "", "missing.bin"):
        assert EC.external_errors(model, [loc], str(d)), loc


def test_the_visual_check_compares_the_vision_encoder_not_what_transformers_rewrites(tmp_path):
    """transformers' rewrites (model_type qwen3_vl_vision, defaults) pass (D3)."""
    encoder = {
        "depth": 27,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_heads": 16,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "out_hidden_size": 4096,
        "num_position_embeddings": 2304,
        "deepstack_visual_indexes": [8, 16, 24],
        "hidden_act": "gelu_pytorch_tanh",
        "in_channels": 3,
    }
    base = {"vision_config": {**encoder, "model_type": "qwen3_vl", "initializer_range": 0.02}}
    saved = {"vision_config": {**encoder, "model_type": "qwen3_vl_vision", "initializer_range": 0.02, "dtype": None}}
    assert EC.visual_errors(str(_onnx(tmp_path / "ok", visual_config=saved)), base) == []
    root = {"vision_config": {"model_type": "alpamayo_r1", "vocab_size": 155714, "hidden_size": 4096}}
    other = {"vision_config": {**saved["vision_config"], "deepstack_visual_indexes": [5, 11, 17]}}
    for name, cfg in (("none", {}), ("root", root), ("other", other)):
        assert EC.visual_errors(str(_onnx(tmp_path / name, visual_config=cfg)), base), name
    assert EC.visual_errors(str(_onnx(tmp_path / "no-processor", visual_config=saved, preprocessor=False)), base)
    assert EC.visual_errors(
        str(_onnx(tmp_path / "base", visual_config=saved)), {"vision_config": {"model_type": "x"}}
    ) == ["the pinned Qwen3-VL config.json has no vision_config with the encoder's keys"]


@pytest.mark.parametrize(
    "line",
    [
        "WARNING [Visual] Failed to save Alpamayo processor: OSError",
        "WARNING Failed to load VLM config from Qwen/Qwen3-VL-8B-Instruct (OSError); falling back to root config",
        "WARNING Failed to load Alpamayo tokenizer from Qwen/Qwen3-VL-8B-Instruct (OSError); retrying local cache",
        "WARNING Failed to build Alpamayo tokenizer: OSError",
        "WARNING Failed to load global checkpoint config from /ckpt: ValueError",
    ],
)
def test_the_export_log_stops_on_every_fallback_of_the_alpamayo_path(line):
    """The two expected warnings pass."""
    assert EC.log_errors(f"INFO start\n{line}\nINFO done") == [f"export log: {line}"]
    expected = (
        "WARNING [Visual] Neither preprocessor_config.json nor processor_config.json found at /ckpt\n"
        "WARNING AutoConfig.from_pretrained failed for /ckpt (ValueError); falling back to raw config.json.\n"
        "INFO [Visual] Saved Alpamayo processor sidecar files to onnx/visual"
    )
    assert EC.log_errors(expected) == []


def test_the_tokenizer_check_reads_the_alpamayo_tokenizer_in_onnx_llm(tmp_path):
    """The processor save writes the base tokenizer to onnx/visual/, so only onnx/llm/ shows the Alpamayo one. An id
    beyond the embedding table stops the run."""
    d = _onnx(tmp_path)
    (d / "visual/tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 151668}]})
    )
    info, err = EC.tokenizer_info(str(d), {"vocab_size": 151936})
    assert err == [] and info["file"] == "llm/tokenizer.json" and info["size"] == 151936 and info["matches_vocab_size"]
    assert info["files"] == ["llm/tokenizer.json", "visual/tokenizer.json"]
    assert EC.tokenizer_info(str(d), {"text_config": {"vocab_size": 100}})[1]
    os.remove(d / "llm/tokenizer.json")
    info, err = EC.tokenizer_info(str(d), {"vocab_size": 151936})
    assert err == ["onnx/llm/tokenizer.json is missing (the engine build copies it from onnx/llm/)"]
    assert info["size"] is None and info["files"] == ["visual/tokenizer.json"]
    (d / "llm/tokenizer.json").write_text(json.dumps({"model": {"vocab": {}}}))
    assert EC.tokenizer_info(str(d), {})[1] == ["onnx/llm/tokenizer.json: no token ids"]


def _path(points):
    return [[x, 0.0] for x in points]


def test_ade_and_fde_at_both_horizons_and_the_seed_spread_over_paired_clips():
    """In metres. A clip that failed on a side is counted, not averaged in."""
    gt = _path(range(1, 65))
    m = ACC.metrics(_path(x + 1.0 for x in range(1, 65)), gt)
    assert m == {"ade_3s": 1.0, "fde_3s": 1.0, "ade_6_4s": 1.0, "fde_6_4s": 1.0}
    drift = ACC.metrics(_path(x + 0.1 * i for i, x in enumerate(range(1, 65), 1)), gt)
    assert drift["fde_3s"] == pytest.approx(3.0) and drift["fde_6_4s"] == pytest.approx(6.4)
    assert drift["ade_3s"] == pytest.approx(sum(0.1 * i for i in range(1, 31)) / 30)
    with pytest.raises(ValueError, match="needed for 6_4s"):
        ACC.metrics(_path(range(40)), gt)
    clips = ["c1", "c2", "c3"]
    rec = [
        {"clip": "c1", "side": "reference", "pred_xy": gt, "gt_xy": gt},
        {"clip": "c1", "side": "reference_seed2", "pred_xy": _path(x + 2.0 for x in range(1, 65)), "gt_xy": gt},
        {"clip": "c2", "side": "reference", "pred_xy": _path(x + 1.0 for x in range(1, 65)), "gt_xy": gt},
        {"clip": "c2", "side": "reference_seed2", "error": "CUDA out of memory"},
        {"clip": "c3", "side": "reference", "pred_xy": _path(range(10)), "gt_xy": gt},
    ]
    s = ACC.summarize(rec, clips)
    assert (s["status"], s["n_clips"], s["n_measured"], s["n_paired"]) == ("measured", 3, 2, 1)
    assert s["reference"]["ade_6_4s"] == {"mean": 0.5, "p50": 0.5, "max": 1.0}
    assert s["seed_spread"]["fde_3s"] == {"mean": 2.0, "abs_mean": 2.0, "abs_max": 2.0}
    assert sorted((e["clip"], e["side"]) for e in s["errors"]) == [("c2", "reference_seed2"), ("c3", "reference")]
    assert s["exported"]["status"] == "not_run" and s["delta"] is None and s["text"] is None and s["latency_ms"] is None
    assert ACC.summarize([], clips)["status"] == "failed"


# Stand-ins for torch and alpamayo_r1: the model pops input_ids out of tokenized_data, as R1 does at the pin
_FAKE_R1 = {
    "torch/__init__.py": """import contextlib
bfloat16 = "bf16"
seeds = []
def manual_seed(s):
    seeds.append(s)
class cuda:
    manual_seed_all = staticmethod(lambda s: None)
no_grad = contextlib.nullcontext
autocast = lambda *a, **k: contextlib.nullcontext()
""",
    "alpamayo_r1/__init__.py": "",
    "alpamayo_r1/helper.py": """def get_processor(tok):
    class P:
        def apply_chat_template(self, messages, **kw):
            return {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}
    return P()
def create_message(frames):
    return []
def to_device(d, dev):
    return d
""",
    "alpamayo_r1/models/__init__.py": "",
    "alpamayo_r1/models/alpamayo_r1.py": """import numpy as np
import torch
class Pred:
    def __init__(self, a):
        self.a = a
    def float(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self.a
class AlpamayoR1:
    tokenizer = None
    class config_class:
        @staticmethod
        def from_pretrained(path):
            return type("C", (), {})()
    @classmethod
    def from_pretrained(cls, path, config, dtype):
        return cls()
    def to(self, dev):
        return self
    def eval(self):
        return self
    def sample_trajectories_from_data_with_vlm_rollout(self, data, **kw):
        input_ids = data["tokenized_data"].pop("input_ids")
        shift = float(len(input_ids) + torch.seeds[-1])
        return Pred(np.array([[x + shift, 0.0, 0.0] for x in range(64)])), None, {"cot": ["text"]}
""",
}


def test_both_reference_seeds_get_the_same_input_from_a_model_that_pops_input_ids(tmp_path):
    """R1 pops input_ids out of its input, so each seed needs its own copy, or the second seed fails on every clip."""
    fakes = tmp_path / "fakes"
    for rel, body in _FAKE_R1.items():
        (fakes / rel).parent.mkdir(parents=True, exist_ok=True)
        (fakes / rel).write_text(body)
    out = tmp_path / "reference.jsonl"
    script = tmp_path / "run_reference.py"
    script.write_text(f"""import sys
sys.path[:0] = [{str(fakes)!r}]
import importlib.util, numpy as np
spec = importlib.util.spec_from_file_location("accuracy", {str(EXPORT / "accuracy.py")!r})
acc = importlib.util.module_from_spec(spec); spec.loader.exec_module(acc)
class Frames:
    def flatten(self, a, b):
        return self
arrays = {{"ego_future_xyz": np.zeros((64, 3)), "ego_history_xyz": None, "ego_history_rot": None}}
def sample(data, clip):
    assert data == "data-dir", f"_sample got {{data!r}}, not the data folder"
    return {{"t0_us": acc.T0_US}}, Frames(), arrays
acc._sample = sample
acc.reference("ckpt", "data-dir", ["c1", "c2"], 5, {str(out)!r})
""")
    r = run_python("-I", script, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    rec = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(x["clip"], x["side"], x["seed"]) for x in rec] == [
        ("c1", "reference", 5),
        ("c1", "reference_seed2", 6),
        ("c2", "reference", 5),
        ("c2", "reference_seed2", 6),
    ]
    assert all("error" not in x for x in rec), rec
    s = ACC.summarize(rec, ["c1", "c2"])
    assert s["n_paired"] == 2 and s["seed_spread"]["fde_3s"]["abs_mean"] == pytest.approx(1.0)


def test_the_runner_checks_before_it_downloads_and_uploads_only_a_checked_export():
    """The HF token is read once, for the accuracy clips, and unset before the exporter and the reference, which run
    offline. No exporter option comes from the environment."""
    inputs = max(_at('[[ "$EDGE_LLM_REF" =~ ^[0-9a-f]{40}$ ]]'), _at('[ -f "$LOCK" ]'), _at('"EVAL_CLIPS: $c is not'))
    assert inputs < _at("hf_token_export") < _at('. "$TOOLS/cache.sh"')
    assert inputs < _at('hf_dl nvidia/Alpamayo-R1-10B "$A1_REV" 40m') and inputs < _at("list-objects-v2")
    unset = _at("unset HF_TOKEN HUGGING_FACE_HUB_TOKEN")
    assert _at('"${RPY[@]}" prepare') < unset < _at('"$EV/bin/trtedge" export') < _at('"${RPY[@]}" reference')
    for read in ("hf_token_export", "HF_TOKEN=", "HUGGING_FACE_HUB_TOKEN="):
        assert read not in CODE[unset:], f"{read} after the unset"
    assert _at("export HF_HUB_OFFLINE=1") < _at('"${RPY[@]}" reference')
    assert _at('aws s3 sync "$W/out/onnx/"') < _at('"${RPY[@]}" reference')
    check = _at('"${CC[@]}" check --dir "$CK"')
    assert _at('"${CC[@]}" plan --listing') < _at('aws s3 cp "$ALPAMAYO_CHECKPOINT$f"') < check
    assert check < _at('"${CC[@]}" base --hub') < _at("export HF_HUB_OFFLINE=1") < _at('"$EV/bin/trtedge" export')
    assert _at('"$EV/bin/trtedge" export') < _at('export_check.py" check') < _at('aws s3 sync "$W/out/onnx/"')
    assert _at('[ "$CHECK_RC" != 0 ]') < _at('aws s3 sync "$W/out/onnx/"')
    assert re.search(r"^EXPORT_OPTS=\(--max-kv-cache-capacity 4096\)$", CODE, re.M)
    assert "resume.sh" not in CODE, "class 3 (docs/design/spot-resume.md D1): a reclaim restarts the run"


def test_the_reference_reads_the_pinned_2b_processor_offline():
    """With EVAL_CLIPS, the 2B files are staged like the 8B files of every run (D4)."""
    body = re.search(r"^stage_base\(\) \{[^\n]*\n.*?^\}$", CODE, re.M | re.S).group(0)
    for s in (
        '"${CC[@]}" base-files --repo "$repo"',
        'hf_dl "$repo" "$rev" 10m "${files[@]}" --cache-dir "$QH/hub"',
        '"${CC[@]}" base --hub "$QH/hub" --repo "$repo" --rev "$rev"',
        'run_record model "$repo" "$rev" hf',
    ):
        assert body.count(s) == 1, s
    assert CODE.count("stage_base ") == 2
    every = CODE.index('\nstage_base "$QWEN3_VL_REPO" "$QWEN3_VL_REV"\n')
    clips = CODE.index('\n[ -z "$CLIPS" ] || stage_base "$QWEN3_VL_2B_REPO" "$QWEN3_VL_2B_REV"\n')
    assert _at("unset HF_TOKEN HUGGING_FACE_HUB_TOKEN") < CODE.index(body) < every < clips
    assert clips < _at("export HF_HUB_OFFLINE=1") < _at('"${RPY[@]}" reference')
    assert '[[ "$QWEN3_VL_2B_REV" =~ ^[0-9a-f]{40}$ ]] || fail' in CODE


def test_the_exporter_lock_is_hashed_pins_with_what_the_alpamayo_export_imports():
    """--require-hashes needs sha256 hashes on each name==version line. onnx is for export_check.py."""
    reqs, current = {}, None
    for line in (EXPORT / "export-requirements.txt").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = re.fullmatch(r"([a-z0-9][a-z0-9._-]*)==[0-9][^\s\\]* \\", line)
        h = re.fullmatch(r" {4}--hash=sha256:[0-9a-f]{64}( \\)?", line)
        assert m or (h and current is not None), line
        if m:
            current = reqs.setdefault(m.group(1), [])
        else:
            current.append(line)
    assert reqs and all(reqs.values())
    assert {"tensorrt-edgellm", "nvidia-modelopt", "torchvision", "pillow", "requests", "onnx", "transformers"} <= set(
        reqs
    )


def test_the_runner_waits_on_the_pin_steps_blockers_before_any_download():
    """The texts are those of Validate and bin/run-gpu.sh (stages.py). The reference blocker applies only with
    EVAL_CLIPS."""
    got = dict(re.findall(r'^(EXPORT_BLOCKED|REFERENCE_BLOCKED)="([^"]*)"$', CODE, re.M))
    assert got == {"EXPORT_BLOCKED": S.ALPAMAYO_EXPORT_BLOCKED, "REFERENCE_BLOCKED": S.ALPAMAYO_REFERENCE_BLOCKED}
    export = _at('[ -z "$EXPORT_BLOCKED" ] || fail "the export waits on the pin step: $EXPORT_BLOCKED')
    reference = _at('[ -z "$CLIPS" ] || [ -z "$REFERENCE_BLOCKED" ] \\\n  || fail "EVAL_CLIPS waits on the pin step')
    assert _at('"EVAL_CLIPS: $c is not') < export < reference < CODE.index('aws s3 cp "s3://$BUCKET/code/scripts/$p"')


def test_the_reference_environment_is_the_lock_without_flash_attn_and_the_dev_group():
    """No flash-attn: the reference runs with sdpa. The sync builds with unpinned build backends, so it runs without
    the HF token."""
    assert CODE.count("uv sync --locked --no-dev --no-install-package flash-attn )") == 1
    assert len(re.findall(r"timeout \w+ uv sync ", CODE)) == 1
    assert re.search(
        r'env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN UV_CACHE_DIR="\$W/uv-cache" \\\n\s+timeout 40m uv sync ', CODE
    )


def test_run_json_params_are_settings_and_identifiers_only():
    """The lineage copies run.json params out of the artifacts bucket: never a value measured from the export or the
    data."""
    keys = set(re.findall(r"run_record param (\w+)", CODE))
    assert keys == {
        "export_precision",
        "export_options",
        "edge_llm_version",
        "checkpoint_source",
        "licence_note",
        "checkpoint_sha256",
        "seed",
        "eval_settings",
        "data_licence",
        "write_plugin",
        "alpasim_ref",
    }, keys


# --- the native build, the engines and runtime/ (design D5, D7, D11) ----------------------------------------------
def _shell_array(text: str, name: str) -> list[str]:
    m = re.search(rf"^{name}=\(([^)]*)\)$", text, re.M | re.S)
    assert m, name
    return m.group(1).split()


def _cute_artifact(tmp_path, meta, listed=None):
    path = tmp_path / "cutedsl_x86_64_sm_120_cuda13.tar.gz"
    with tarfile.open(path, "w:gz") as tf:
        data = json.dumps(meta).encode()
        info = tarfile.TarInfo("sm_120/metadata.json")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    sha = TD.file_sha256(str(path))
    (tmp_path / f"{path.name}.sha256").write_text(f"{listed or sha}  {path.name}\n")
    return str(path), sha


def test_the_cute_dsl_artefact_is_the_pinned_one_for_the_cuda_major_and_sm120(tmp_path):
    """The check runs before cmake."""
    path, sha = _cute_artifact(tmp_path, {"cuda_version": "13", "gpu_arch": "sm_120", "groups": ["fmha", "gdn"]})
    assert RT.cute_dsl_check(path, sha, "13.2", 120) == (["fmha", "gdn"], [])
    assert "not the pinned" in RT.cute_dsl_check(path, "0" * 64, "13.2", 120)[1][0]
    assert "CUDA 13, the build uses CUDA 12.8" in RT.cute_dsl_check(path, sha, "12.8", 120)[1][0]
    assert "no readable sm_100/metadata.json" in RT.cute_dsl_check(path, sha, "13.2", 100)[1][-1]
    arch = tmp_path / "arch"
    arch.mkdir()
    path_100, sha_100 = _cute_artifact(arch, {"cuda_version": "13", "gpu_arch": "sm_100"})
    assert "the artefact is for sm_100, not sm_120" in RT.cute_dsl_check(path_100, sha_100, "13.2", 120)[1]
    other = tmp_path / "other"
    other.mkdir()
    path, sha = _cute_artifact(other, {"cuda_version": "13", "gpu_arch": "sm_120"}, listed="1" * 64)
    assert ".sha256 says 1111" in RT.cute_dsl_check(path, sha, "13.2", 120)[1][0]


def _runtime_fixture(tmp_path, version_of=None, needs=None, copyright_missing=(), extra=None):
    """A build tree, a checkout, fake NVIDIA libraries with soname links, and ldd / dpkg stand-ins that resolve like
    the loader (LD_LIBRARY_PATH first)."""
    build, checkout, nv, docs = (tmp_path / n for n in ("build", "checkout", "nv", "doc"))
    (build / "examples/pai_action_loop").mkdir(parents=True)
    (build / "examples/pai_action_loop/pai_action_loop").write_bytes(b"\x7fELF loop")
    (build / "libNvInfer_edgellm_plugin.so.1").write_bytes(b"\x7fELF plugin")
    for _name, rel, how in RT.LICENCES:
        (checkout / rel).parent.mkdir(parents=True, exist_ok=True)
        marker = how[1] if how else ""
        (checkout / rel).write_text(
            f"code\n{marker}\nlicence text of {rel}\n"
            if how and how[0] == "tail"
            else f"/* licence of {rel} {marker}\ncode\n"
        )
    nv.mkdir()
    real = {
        "libnvinfer.so.11": "libnvinfer.so.11.0.0",
        "libcudart.so.13": "libcudart.so.13.2.86",
        "libnvrtc.so.13": "libnvrtc.so.13.2.86",
        "libnvrtc-builtins.so.13.2": "libnvrtc-builtins.so.13.2.86",
    }
    owners = {
        "libnvinfer.so.11": "libnvinfer11",
        "libcudart.so.13": "cuda-cudart-13-2",
        "libnvrtc.so.13": "cuda-nvrtc-13-2",
    }
    for soname, (name, package) in (extra or {}).items():  # another library and the package it comes from
        real[soname], owners[soname] = name, package
    for soname, name in real.items():
        (nv / name).write_bytes(f"\x7fELF {name}".encode())
        (nv / soname).symlink_to(name)
    owners = {str(nv / real[s]): p for s, p in owners.items()}
    packages = {
        "libnvinfer11": "11.0.0.114-1+cuda13.2",
        "libnvonnxparsers11": "11.0.0.114-1+cuda13.2",
        "cuda-cudart-13-2": "13.2.86-1",
        "cuda-nvrtc-13-2": "13.2.86-1",
        "libcurand-13-2": "10.4.2.66-1",
    }
    for p in packages:
        if p not in copyright_missing:
            (docs / p).mkdir(parents=True)
            (docs / p / "copyright").write_text(f"licence of {p}\n")
    system = {
        "libc.so.6": "/lib/x86_64-linux-gnu/libc.so.6",
        "libstdc++.so.6": "/lib/x86_64-linux-gnu/libstdc++.so.6",
        "libcuda.so.1": "/lib/x86_64-linux-gnu/libcuda.so.1",
    }
    needs = needs or {
        "pai_action_loop": ["libnvinfer.so.11", "libcudart.so.13", "libc.so.6", "libstdc++.so.6", "libcuda.so.1"],
        "libNvInfer_edgellm_plugin.so.1": ["libnvrtc.so.13", "libcudart.so.13", "libcuda.so.1"],
        "libnvinfer.so.11": ["libc.so.6"],
        "libcudart.so.13": ["libc.so.6"],
        "libnvrtc.so.13": ["libc.so.6"],
        "libnvrtc-builtins.so.13.2": ["libc.so.6"],
    }
    calls = []

    def ldd(elf, library_path):
        calls.append((os.path.basename(elf), library_path))
        lines = []
        for soname in needs.get(os.path.basename(elf), []):
            found = next((f"{d}/{soname}" for d in library_path.split(":") if os.path.exists(f"{d}/{soname}")), None)
            found = found or system.get(soname)
            lines.append(f"\t{soname} => {found or 'not found'}" + (" (0x00007f0000000000)" if found else ""))
        return "\tlinux-vdso.so.1 (0x00007ffd00000000)\n" + "\n".join(lines) + "\n\t/lib64/ld-linux-x86-64.so.2 (0x0)\n"

    hooks = {
        "ldd": ldd,
        "owner": lambda p: owners.get(os.path.realpath(p)),
        "version": version_of or (lambda p: packages.get(p)),
        "files": lambda p: (
            [str(nv / "libnvrtc-builtins.so.13.2"), str(nv / real["libnvrtc-builtins.so.13.2"])]
            if p == "cuda-nvrtc-13-2"
            else []
        ),
        "doc_root": str(docs),
    }
    notice = EXPORT / "NOTICE"
    args = (str(checkout), str(build), str(tmp_path / "runtime"), str(notice), "13.2", str(nv), packages)
    return args, hooks, nv, real, calls


def test_runtime_holds_the_loop_its_plugin_and_unmodified_copies_of_the_pinned_runtime_libraries(tmp_path):
    """Unpatched byte copies (CUDA EULA 2.3). No C / C++ runtime, driver library or link, and lib/ alone resolves
    everything (D7, D11)."""
    args, hooks, nv, real, calls = _runtime_fixture(tmp_path)
    digest = RT.assemble(*args, **hooks)
    rt = tmp_path / "runtime"
    files = set(TD.files(str(rt)))
    assert digest == TD.digest((rt / "SHA256SUMS").read_text())
    libs = {f for f in files if f.startswith("lib/")}
    assert libs == {
        "lib/libNvInfer_edgellm_plugin.so.1",
        "lib/libnvinfer.so.11",
        "lib/libcudart.so.13",
        "lib/libnvrtc.so.13",
        "lib/libnvrtc-builtins.so.13.2",
    }
    assert {f for f in files if f.startswith("bin/")} == {"bin/pai_action_loop"}
    for soname, name in real.items():
        assert (rt / "lib" / soname).read_bytes() == (nv / name).read_bytes() and not (rt / "lib" / soname).is_symlink()
    manifest = json.loads((rt / "MANIFEST.json").read_text())
    assert manifest["packages"] == {
        "cuda-cudart-13-2": "13.2.86-1",
        "cuda-nvrtc-13-2": "13.2.86-1",
        "libnvinfer11": "11.0.0.114-1+cuda13.2",
    }
    assert {x["path"]: x["sha256"] for x in manifest["libraries"]}["lib/libnvinfer.so.11"] == TD.file_sha256(
        str(nv / real["libnvinfer.so.11"])
    )
    lic = {f for f in files if f.startswith("licences/")}
    assert {
        "licences/libnvinfer11.copyright",
        "licences/cuda-cudart-13-2.copyright",
        "licences/pai_action_loop.NOTICE",
        "licences/TensorRT-Edge-LLM.LICENSE",
        "licences/picojson.LICENSE",
        "licences/stb.LICENSE",
    } <= lic
    assert (rt / "licences/stb.LICENSE").read_text().startswith(RT.LICENCES[6][2][1])
    assert (rt / "licences/picojson.LICENSE").read_text().rstrip().endswith("*/")
    assert ("pai_action_loop", str(rt / "lib")) in calls, "the last check resolves with runtime/lib alone"
    assert not (rt / "lib/libc.so.6").exists() and not (rt / "lib/libcuda.so.1").exists()


@pytest.mark.parametrize(
    "change,match",
    [
        (
            {
                "extra": {"libcublas.so.13": ("libcublas.so.13.4.1.3", "libcublas-13-2")},
                "needs": {"pai_action_loop": ["libnvinfer.so.11", "libcublas.so.13"], "libnvinfer.so.11": []},
            },
            "libcublas.so.13 .* from libcublas-13-2, not one of the pinned runtime packages",
        ),
        (
            {"version_of": lambda p: {"libnvinfer11": "11.0.1.4-1+cuda13.2"}.get(p, "13.2.86-1")},
            "libnvinfer11 is installed at 11.0.1.4-1\\+cuda13.2, not the pinned 11.0.0.114",
        ),
        (
            {"needs": {"pai_action_loop": ["libnvinfer.so.11", "libmissing.so.1"], "libnvinfer.so.11": []}},
            "needs libmissing.so.1, which ldd does not find",
        ),
        ({"copyright_missing": ("cuda-cudart-13-2",)}, "cuda-cudart-13-2: no .*copyright"),
    ],
)
def test_runtime_refuses_what_is_not_a_pinned_runtime_package(tmp_path, change, match):
    args, hooks, *_ = _runtime_fixture(tmp_path, **change)
    with pytest.raises(RT.TreeError, match=match):
        RT.assemble(*args, **hooks)


def test_only_the_c_runtime_and_the_nvidia_driver_come_from_outside_runtime():
    """libs.py is the one rule of runtime_tree.py and loop.py's maps check. The driver may also come from NVIDIA's
    container mounts."""
    rt = "/mnt/drivers/pai-data"
    for ok in (
        f"{rt}/lib/libnvinfer.so.10",
        "/usr/lib/x86_64-linux-gnu/libc.so.6",
        "/lib64/ld-linux-x86-64.so.2",
        "/usr/lib/x86_64-linux-gnu/libstdc++.so.6.0.30",
        "/usr/lib/x86_64-linux-gnu/libgcc_s.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.580.95.05",
        "/usr/local/nvidia/lib64/libnvidia-ml.so.1",
        "/usr/lib/x86_64-linux-gnu/libnvidia-gpucomp.so.580.95.05",
    ):
        assert LIBS.outside_reason(ok, rt) is None, ok
    for bad in (
        "/usr/lib/x86_64-linux-gnu/libnvinfer.so.10.16.0",
        "/usr/local/cuda-12.4/targets/x86_64-linux/lib/libcudart.so.12",
        "/repo/.venv/lib/python3.12/site-packages/torch/lib/libc10.so",
        "/opt/libc.so.6",
        "/usr/local/nvidia/lib64/libnvinfer.so.10",
        "/mnt/drivers/pai-data-other/lib/libnvinfer.so.10",
    ):
        assert LIBS.outside_reason(bad, rt), bad
    assert LIBS.is_shared_object("/usr/lib/x86_64-linux-gnu/libcuda.so.580.95.05")
    assert not LIBS.is_shared_object("/usr/lib/locale/locale-archive") and not LIBS.is_shared_object("/dev/nvidia0")


def test_the_runtime_packages_are_the_pinned_runtime_packages_of_the_build():
    """No -dev package, each at the runner's pin for its family. NVRTC's builtins come from one of them."""
    installed = {
        p for n in ("CUDA_APT_PACKAGES", "CURAND_APT_PACKAGES", "TENSORRT_APT_PACKAGES") for p in _shell_array(CODE, n)
    }
    names = RT.runtime_packages(pins.EDGE_LLM_CUDA)
    assert set(names) <= installed and not [n for n in names if "-dev" in n]
    args = dict(re.findall(r'--package "([a-z0-9.+-]+)=\$(\w+)"', " ".join(_shell_array(CODE, "RUNTIME_PACKAGE_ARGS"))))
    assert set(args) == set(names)
    for name, var in args.items():
        want = (
            "TENSORRT_APT_VERSION"
            if name.startswith("libnv")
            else "CURAND_APT_VERSION"
            if name.startswith("libcurand")
            else "CUDA_APT_VERSION"
        )
        assert var == want, name
    assert {p for p, _ in RT.dlopened(pins.EDGE_LLM_CUDA)} <= set(names)


def test_the_native_build_runs_after_the_onnx_upload_and_before_the_reference():
    """D5: NVIDIA files are never patched or stripped."""
    assert (
        _at('aws s3 sync "$W/out/onnx/"')
        < _at("native_build && engines_build && runtime_build")
        < _at('aws s3 sync "$ENG/" "$S3/engines/sm120/"')
        < _at('"${RPY[@]}" reference')
    )
    assert (
        _at('"$CUDA_KEYRING_SHA256" "$W/cuda-keyring.deb"')
        < _at('--allow-downgrades "${a[@]}" cmake')
        < _at("submodule update --init --recursive")
        < _at('runtime_tree.py" cute-dsl')
        < _at('cmake -S "$EL" -B "$BUILD"')
        < _at('"$BUILD/examples/llm/llm_build"')
        < _at('runtime_tree.py" assemble')
    )
    kv = _shell_array(CODE, "LLM_BUILD_OPTS")
    assert kv[kv.index("--max-kv-cache-capacity") + 1] == "4096", "the export's KV cache capacity"
    assert re.search(r'^CUDA_KEYRING_SHA256="\$PIN_CUDA_KEYRING_SHA256"$', CODE, re.M)
    assert re.fullmatch(r"[0-9a-f]{64}", pins_env()["PIN_CUDA_KEYRING_SHA256"])
    for loop_var, version in (
        ("CUDA_APT_PACKAGES", "CUDA_APT_VERSION"),
        ("CURAND_APT_PACKAGES", "CURAND_APT_VERSION"),
        ("TENSORRT_APT_PACKAGES", "TENSORRT_APT_VERSION"),
    ):
        assert f'for p in "${{{loop_var}[@]}}"; do a+=("$p=${version}"); done' in CODE
    assert "patchelf" not in CODE and not re.search(r"\bstrip\b", CODE)


def test_the_action_loop_keeps_upstreams_licence_header_and_has_no_file_or_network_output():
    """Ported from Edge-LLM's action_inference.cpp at the pin, with a statement of the changes (D7)."""
    src = (EXPORT / "pai_action_loop.cpp").read_text()
    assert src.startswith(
        "/*\n * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. "
        "All rights reserved.\n * SPDX-License-Identifier: Apache-2.0\n"
    )
    assert "http://www.apache.org/licenses/LICENSE-2.0" in src and "Modified by Amazon.com" in src
    assert f"examples/multimodal/action_inference.cpp (tag commit {pins_env()['PIN_EDGE_LLM_REF']})" in src
    code = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    code = "\n".join(line.split("//")[0] for line in code.splitlines())
    for banned in ("ofstream", "fopen(", "socket(", "connect(", "bind(", "listen(", "system(", "popen(", "curl"):
        assert banned not in code, banned


def test_export_json_is_extended_without_changing_the_exports_record_and_needs_the_native_build(tmp_path):
    """summary.json is SUCCEEDED only when the engines and runtime/ were built."""
    f, out = tmp_path / "export.json", tmp_path / "summary.json"
    f.write_text(json.dumps({"status": "passed", "onnx": {"sha256": "a" * 64}, "licence_note": "n"}))
    meta = {"native": {"status": "built", "error": None}, "trees": {"engines/sm120": "b" * 64, "runtime": "c" * 64}}
    assert EC.main(["extend", "--export", str(f), "--meta", json.dumps(meta)]) == 0
    assert EC.main(["extend", "--export", str(f), "--meta", json.dumps({"status": "failed"})]) == 1
    assert json.loads(f.read_text())["status"] == "passed"
    run = [
        "summary",
        "--run-id",
        "r",
        "--s3",
        "s3://b/runs/alpamayo-export/r",
        "--export",
        str(f),
        "--upload-ok",
        "1",
        "--out",
        str(out),
        "--wheel",
        "/w/pai_alpamayo_edge-0.11.1-py3-none-any.whl",
        "--wheel-sha256",
        "d" * 64,
    ]
    EC.main(run)
    s = json.loads(out.read_text())
    assert s["status"] == "SUCCEEDED" and s["engines"] == {
        "uri": "s3://b/runs/alpamayo-export/r/engines/sm120/",
        "sha256": "b" * 64,
    }
    assert s["runtime"]["uri"] is None
    EC.main(["extend", "--export", str(f), "--meta", json.dumps({"native": {"status": "failed", "error": "cmake"}})])
    EC.main(run)
    assert json.loads(out.read_text())["status"] == "INCOMPLETE"


# --- the AlpaSim driver plugin, its loop client and the exported side's accuracy (design D6, D7) -------------------
def _export_record(**over):
    doc = {
        "schema": EC.SCHEMA,
        "status": "passed",
        "edge_llm": {"version": "0.11.1", "commit": "3" * 40},
        "native": {"status": "built", "error": None},
        "trees": {"engines/sm120": "a" * 64, "runtime": "b" * 64},
        "x86": {"tensorrt": "10.16.0.72", "sm": 120, "cuda": "13.2"},
        "action_space": {"target": EC.ACTION_SPACE_TARGET, "key": "action_space_cfg", "params": {"n_waypoints": 64}},
        "loop": {"noise_seed": 0},
        "alpasim_ref": ALPASIM_PIN,
    }
    doc.update(over)
    return doc


def _wheel(tmp_path, **over):
    f = tmp_path / "export.json"
    f.write_text(json.dumps(_export_record(**over)))
    return BP.build(str(PLUGIN_SRC), str(f), str(EXPORT / "tree_digest.py"), str(tmp_path / "plugin"))


def _pinned_configs(tmp_path):
    """AlpaSim's src/wizard/configs and src/driver/pyproject.toml at the pin (a local clone, else stand-ins)."""
    clone = alpasim_clone()
    if clone is not None:
        out = tmp_path / "pinned-clone"
        for rel in ("src/wizard/configs/driver", "src/driver"):
            (out / rel).mkdir(parents=True, exist_ok=True)
        names = subprocess.run(
            ["git", "-C", str(clone), "ls-tree", "--name-only", pins.ALPASIM_PATCH_BASE, "src/wizard/configs/driver/"],
            capture_output=True,
            text=True,
        ).stdout.split()
        for n in names:
            (out / n).write_text("{}\n")
        (out / "src/driver/pyproject.toml").write_text(_show(clone, "src/driver/pyproject.toml"))
        return out / "src/wizard/configs", out / "src/driver/pyproject.toml"
    d = tmp_path / "pinned"
    (d / "driver").mkdir(parents=True)
    for n in ("alpamayo1", "alpamayo_configs", "alpamayo1_5", "vavam"):
        (d / "driver" / f"{n}.yaml").write_text("{}\n")
    (tmp_path / "pyproject.toml").write_text('[project.entry-points."alpasim.models"]\nalpamayo1 = "x:Y"\n')
    return d, tmp_path / "pyproject.toml"


def test_the_plugin_wheel_passes_the_alpasim_plugin_checks_and_carries_its_export(tmp_path):
    """The wheel carries this run's export.json and the tree_digest.py that wrote the trees. The same inputs give the
    same sha256."""
    pytest.importorskip("yaml")
    whl, sha = _wheel(tmp_path)
    assert whl.name == "pai_alpamayo_edge-0.11.1-py3-none-any.whl" and re.fullmatch(r"[0-9a-f]{64}", sha)
    info, errors = DP.inspect_wheel(str(whl))
    assert not errors, errors
    assert info["models"] == {"alpamayo_edge": "pai_alpamayo_edge.model:AlpamayoEdgeModel"}
    assert (
        info["configs"] == "pai_alpamayo_edge.configs"
        and info["requires_dist"] == []
        and info["license"] == "Apache-2.0"
    )
    pinned, pyproject = _pinned_configs(tmp_path)
    model_type, errors = DP.check_configs(
        str(whl), info, str(tmp_path / "out"), "alpamayo_edge", str(pinned), str(pyproject)
    )
    assert not errors and model_type == "alpamayo_edge", errors
    assert sorted(p.name for p in (tmp_path / "out/driver").iterdir()) == [
        "alpamayo_edge.yaml",
        "alpamayo_edge_configs.yaml",
    ]
    with zipfile.ZipFile(whl) as zf:
        assert json.loads(zf.read("pai_alpamayo_edge/export.json")) == _export_record()
        assert zf.read("pai_alpamayo_edge/tree_digest.py") == (EXPORT / "tree_digest.py").read_bytes()
        assert not [n for n in zf.namelist() if n.endswith((".so", ".pyc")) or "__pycache__" in n]
    again = tmp_path / "again"
    again.mkdir()
    assert _wheel(again)[1] == sha
    assert (
        DP.plugin_errors(
            {
                "DRIVER_PLUGIN": f"s3://gpu-bucket/models/alpasim/alpamayo-edge/run-1/{whl.name}",
                "DRIVER_PLUGIN_SHA256": sha,
                "DRIVER": "alpamayo_edge",
            },
            "gpu-bucket",
        )
        == []
    )


@pytest.mark.parametrize(
    "over,match",
    [
        ({"status": "failed"}, "status is 'failed'"),
        ({"native": {"status": "failed"}}, "native build did not complete"),
        ({"trees": {"engines/sm120": "a" * 64}}, "no digest for runtime"),
        ({"loop": {"noise_seed": 2**31}}, "noise_seed"),
        ({"alpasim_ref": "main"}, "alpasim_ref must be a 40-hex commit"),
        ({"action_space": None}, "no action_space"),
    ],
)
def test_the_plugin_wheel_is_built_only_from_a_complete_export(tmp_path, over, match):
    with pytest.raises(BP.PluginError, match=match):
        _wheel(tmp_path, **over)


def test_the_plugin_driver_config_is_alpasims_alpamayo1_config_with_its_own_model(tmp_path):
    """CPU image decoding: the request writes PNG files. The pinned configs are compared only with a local AlpaSim
    clone."""
    yaml = pytest.importorskip("yaml")
    cfg_dir = PLUGIN_SRC / "pai_alpamayo_edge/configs/driver"
    mine = yaml.safe_load((cfg_dir / "alpamayo_edge.yaml").read_text())
    runtime = yaml.safe_load((cfg_dir / "alpamayo_edge_configs.yaml").read_text())
    assert (cfg_dir / "alpamayo_edge_configs.yaml").read_text().startswith("# @package _global_\n")
    assert mine["defaults"] == ["alpamayo_edge_configs", "_self_"] and set(runtime) == {"runtime"}
    assert (
        mine["model"]["model_type"] == "alpamayo_edge"
        and mine["model"]["checkpoint_path"] == "/mnt/drivers/pai-weights"
    )
    assert mine["model"]["num_trajectory_samples"] == 1 and mine["model"]["image_decode_device"] == "cpu"
    assert mine["inference"]["context_length"] == 4 and len(mine["inference"]["use_cameras"]) == 4
    clone = alpasim_clone()
    if clone is None:
        pytest.skip("no local AlpaSim clone with the pinned commit (set ALPASIM_CLONE); nothing is fetched")
    a1 = yaml.safe_load(_show(clone, "src/wizard/configs/driver/alpamayo1.yaml"))
    for key in ("inference", "route", "output_dir", "trajectory_optimizer", "host", "plot_debug_images"):
        assert mine[key] == a1[key], key
    for key in ("device", "force_determinism", "num_trajectory_samples", "trajectory_selection"):
        assert mine["model"][key] == a1["model"][key], key
    pinned_runtime = yaml.safe_load(_show(clone, "src/wizard/configs/driver/alpamayo_configs.yaml"))["runtime"]
    assert runtime["runtime"] == pinned_runtime


def _import_wheel(whl):
    """The wheel's AlpaSim-free modules, imported from the zip under fresh names."""
    sys.path.insert(0, str(whl))
    try:
        for name in [m for m in sys.modules if m == "pai_alpamayo_edge" or m.startswith("pai_alpamayo_edge.")]:
            del sys.modules[name]
        mods = {n: importlib.import_module(f"pai_alpamayo_edge.{n}") for n in ("checks", "loop", "edge_request")}
        mods["edge"] = importlib.import_module("pai_alpamayo_edge")
        return mods
    finally:
        sys.path.remove(str(whl))


def test_the_tree_checks_name_a_changed_an_extra_and_a_missing_file(tmp_path):
    """The digests must be export.json's before the loop starts (D11)."""
    m = _import_wheel(_wheel(tmp_path)[0])
    root = tmp_path / "engines"
    for n in ("llm/rank0.engine", "llm/config.json", "visual/visual.engine"):
        (root / n).parent.mkdir(parents=True, exist_ok=True)
        (root / n).write_text(n)
    want = TD.write(str(root))
    assert m["checks"].tree_errors("engines/sm120", str(root), want) == []
    assert m["edge"].export_record()["trees"] == {"engines/sm120": "a" * 64, "runtime": "b" * 64}
    (root / "llm/config.json").write_text("changed")
    (root / "llm/extra.so").write_text("x")
    (root / "visual/visual.engine").unlink()
    (err,) = m["checks"].tree_errors("engines/sm120", str(root), want)
    assert "changed: llm/config.json" in err and "extra: llm/extra.so" in err and "missing: visual/visual.engine" in err
    assert m["checks"].tree_errors("runtime", str(tmp_path / "absent"), want) == [
        f"runtime: {tmp_path / 'absent'} is not a directory"
    ]


_FAKE_ALPASIM = """
class AlpamayoBaseModel:
    DEFAULT_CONTEXT_LENGTH = 4
    MAX_GENERATION_LENGTH = 256
    @classmethod
    def from_config(cls, model_cfg, device, camera_ids, context_length, output_frequency_hz):
        return cls(checkpoint_path=model_cfg["checkpoint_path"], device=device, camera_ids=camera_ids,
                   context_length=context_length or 4, num_traj_samples=1)
    @classmethod
    def _variant_init_kwargs(cls, model_cfg):
        return {}
    def _init_common(self, *, model, processor, helper_module, device, camera_ids, context_length, num_traj_samples=1,
                     top_p=0.98, temperature=0.6, force_determinism=False, selection_strategy=None,
                     max_num_distance_points=64, skip_first_n_distance_points=0):
        self.started = True
    def predict(self, prediction_input):
        pass
    def _preprocess_images(self, camera_images):
        pass
    def _run_inference(self, model_inputs, nav_text):
        pass
class Alpamayo1Model(AlpamayoBaseModel):
    def _create_chat_message(self, image_frames, nav_text):
        pass
"""


def _from_config(tmp_path, whl, engines, runtime, alpasim=_FAKE_ALPASIM, sm=(12, 0)):
    """AlpamayoEdgeModel.from_config with stand-ins, in a subprocess so that nothing stays imported. A marker
    replaces the loop's start."""
    fakes = tmp_path / "fakes"
    files = {
        "alpasim_driver/__init__.py": "",
        "alpasim_driver/models/__init__.py": "",
        "alpasim_driver/models/alpamayo1_model.py": alpasim,
        "torch/__init__.py": f"class cuda:\n    current_device = staticmethod(lambda: 0)\n"
        f"    get_device_capability = staticmethod(lambda i: {sm!r})\n",
        "alpamayo_r1/__init__.py": "",
        "alpamayo_r1/helper.py": "def create_message(frames):\n    return []\n",
        "alpamayo_r1/action_space/__init__.py": "",
        "alpamayo_r1/action_space/unicycle_accel_curvature.py": "class UnicycleAccelCurvatureActionSpace:\n    def __init__(self, **kw):\n        self.kw = kw\n",
    }
    for rel, body in files.items():
        (fakes / rel).parent.mkdir(parents=True, exist_ok=True)
        (fakes / rel).write_text(body)
    script = tmp_path / "run_from_config.py"
    script.write_text(f"""import sys
sys.path[:0] = [{str(whl)!r}, {str(fakes)!r}]
import pai_alpamayo_edge.loop as loop
def started(*a, **k):
    print("LOOP STARTED", a[0], a[1], a[2], sorted(k))
    raise SystemExit(0)
loop.EdgeLoop = started
from pai_alpamayo_edge.model import AlpamayoEdgeModel
try:
    AlpamayoEdgeModel.from_config({{"checkpoint_path": {str(engines)!r}}}, None, ["camera_front_wide_120fov"], 4, 10)
except RuntimeError as e:
    print("REFUSED", e)
""")
    env = {"PATH": "/usr/bin:/bin", "PAI_DRIVER_DATA_DIR": str(runtime)}
    r = run_python("-I", script, capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _trees(tmp_path):
    engines, runtime = tmp_path / "engines", tmp_path / "runtime"
    for root, names in (
        (engines / "sm120", ("llm/rank0.engine", "visual/visual.engine", "action/action.engine")),
        (runtime, ("bin/pai_action_loop", "lib/libnvinfer.so.10")),
    ):
        for n in names:
            (root / n).parent.mkdir(parents=True, exist_ok=True)
            (root / n).write_text(n)
    return engines, runtime, TD.write(str(engines / "sm120")), TD.write(str(runtime))


def test_from_config_refuses_a_changed_tree_another_gpu_or_missing_alpasim_internals_before_the_loop(tmp_path):
    """D7: a missing method is named with the commit that the plugin follows."""
    engines, runtime, e_sha, r_sha = _trees(tmp_path)
    whl, _ = _wheel(tmp_path, trees={"engines/sm120": e_sha, "runtime": r_sha}, loop={"noise_seed": 7})
    out = _from_config(tmp_path, whl, engines, runtime)
    assert out.startswith(f"LOOP STARTED {runtime} {engines / 'sm120'} 7 ['cuda_device', 'sm', 'tensorrt']"), out
    (engines / "sm120/llm/rank0.engine").write_text("other weights")
    out = _from_config(tmp_path, whl, engines, runtime)
    assert out.startswith("REFUSED engines/sm120: the tree digest is") and "changed: llm/rank0.engine" in out, out
    (tmp_path / "w2").mkdir()
    whl2, _ = _wheel(tmp_path / "w2", trees={"engines/sm120": TD.write(str(engines / "sm120")), "runtime": r_sha})
    (runtime / "lib/libnvinfer.so.10").write_text("the host's TensorRT")
    assert "REFUSED runtime: the tree digest is" in _from_config(tmp_path, whl2, engines, runtime)
    (runtime / "lib/libnvinfer.so.10").write_text("lib/libnvinfer.so.10")
    assert "the GPU is SM89, the engines are for SM120" in _from_config(tmp_path, whl2, engines, runtime, sm=(8, 9))
    broken = _FAKE_ALPASIM.replace("def _preprocess_images", "def _renamed_preprocess")
    out = _from_config(tmp_path, whl2, engines, runtime, alpasim=broken)
    assert out.startswith(
        "REFUSED AlpaSim's driver lacks AlpamayoBaseModel._preprocess_images: alpamayo_edge follows "
        f"AlpaSim's internals at {ALPASIM_PIN}"
    ), out
    out = _from_config(
        tmp_path, whl2, engines, runtime, alpasim=_FAKE_ALPASIM.replace("helper_module, device", "helper, device")
    )
    assert "AlpamayoBaseModel._init_common(helper_module=…)" in out, out


def _fake_loop_runtime(tmp_path, ready=None, answer=None):
    """A runtime/ whose bin/pai_action_loop is a stand-in speaking the loop protocol (it echoes its environment)."""
    rt = tmp_path / "runtime"
    (rt / "bin").mkdir(parents=True)
    (rt / "lib").mkdir()
    ready = ready or {"ready": True, "tensorrt": "10.16.0", "sm": 120}
    answer = answer or {"output_text": "slow down", "output_trajectory": [[0.0, 0.0]] * 64}
    (rt / "bin/pai_action_loop").write_text(f"""#!{sys.executable}
import json, os, sys
print(json.dumps({ready!r}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    print(json.dumps({{**{answer!r}, "env": dict(os.environ), "argv": sys.argv[1:], "n": len(req["requests"])}}), flush=True)
""")
    (rt / "bin/pai_action_loop").chmod(0o755)
    return rt


def test_the_loop_runs_from_a_runtime_downloaded_without_mode_bits(tmp_path):
    """S3 keeps no file modes: the client runs a private 0700 copy and removes it on close."""
    L = _import_wheel(_wheel(tmp_path)[0])["loop"]
    rt = _fake_loop_runtime(tmp_path)
    binary = rt / "bin/pai_action_loop"
    binary.chmod(0o644)
    lp = L.EdgeLoop(str(rt), "/eng", 0, parent_env={"PATH": "/usr/bin:/bin"}, maps_reader=lambda pid: "")
    try:
        assert lp.request({"requests": [{}]})["n"] == 1
        copies = [p for p in Path(tempfile.gettempdir()).glob("pai-action-loop-*") if (p / "pai_action_loop").is_file()]
        assert any((c / "pai_action_loop").read_bytes() == binary.read_bytes() for c in copies), copies
    finally:
        lp.close()
    assert not Path(lp._tmp).exists() and oct(binary.stat().st_mode & 0o777) == "0o644"


def test_a_loop_that_cannot_start_raises_loop_error_and_leaves_no_copy(tmp_path, monkeypatch):
    L = _import_wheel(_wheel(tmp_path)[0])["loop"]
    rt = _fake_loop_runtime(tmp_path)
    binary = rt / "bin/pai_action_loop"
    binary.write_bytes(b"\x00not a program\n")
    binary.chmod(0o644)
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    with pytest.raises(L.LoopError, match="pai_action_loop did not start"):
        L.EdgeLoop(str(rt), "/eng", 0, parent_env={"PATH": "/usr/bin:/bin"}, maps_reader=lambda pid: "")
    assert list(tmp.iterdir()) == []


def test_the_loop_client_starts_with_its_own_environment_and_checks_ready_and_maps(tmp_path):
    """D7: no credentials reach the loop. ready's TensorRT and SM must be export.json's."""
    L = _import_wheel(_wheel(tmp_path)[0])["loop"]
    rt = _fake_loop_runtime(tmp_path)
    clean = f"7f00-7f01 r-xp 0 08:01 1 {rt}/lib/libnvinfer.so.10\n7f02-7f03 r-xp 0 08:01 2 /usr/lib/x86_64-linux-gnu/libc.so.6\n"
    fake_credentials = dict.fromkeys(("AWS_SECRET_ACCESS_KEY", "HF_TOKEN"), secrets.token_hex(8))
    parent = {
        "PATH": "/usr/bin:/bin",
        **fake_credentials,
        "CUDA_VISIBLE_DEVICES": "1,3",
        "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/local/nvidia/lib64",
        "HOME": "/root",
    }
    lp = L.EdgeLoop(
        str(rt),
        "/eng/sm120",
        7,
        tensorrt="10.16.0.72",
        sm=120,
        cuda_device=1,
        parent_env=parent,
        maps_reader=lambda pid: clean,
    )
    try:
        ans = lp.request({"requests": [{"messages": []}]})
    finally:
        lp.close()
    env = ans["env"]
    assert env["LD_LIBRARY_PATH"] == f"{os.path.realpath(rt)}/lib:/usr/local/nvidia/lib64"
    assert env["EDGELLM_PLUGIN_PATH"] == f"{os.path.realpath(rt)}/lib/libNvInfer_edgellm_plugin.so.1"
    assert env["CUDA_VISIBLE_DEVICES"] == "3" and "AWS_SECRET_ACCESS_KEY" not in env and "HF_TOKEN" not in env
    assert ans["argv"] == [
        "--engine-dir",
        "/eng/sm120/llm",
        "--multimodal-engine-dir",
        "/eng/sm120",
        "--noise-seed",
        "7",
    ]
    host = clean + "7f04-7f05 r-xp 0 08:01 3 /usr/lib/x86_64-linux-gnu/libnvinfer.so.10.16.0\n"
    with pytest.raises(L.LoopError, match="libnvinfer.so.10.16.0 is mapped from outside"):
        L.EdgeLoop(str(rt), "/eng", 0, parent_env={}, maps_reader=lambda pid: host)
    with pytest.raises(L.LoopError, match="runs TensorRT 10.16.0, the engines were built with 10.14.1.48"):
        L.EdgeLoop(str(rt), "/eng", 0, tensorrt="10.14.1.48", parent_env={}, maps_reader=lambda pid: clean)
    for bad in (-1, 2**31, True, "5"):
        with pytest.raises(L.LoopError, match="noise seed"):
            L.EdgeLoop(str(rt), "/eng", bad, parent_env={}, maps_reader=lambda pid: clean)
    err_rt = _fake_loop_runtime(
        tmp_path / "e", answer={"error": "TensorRT Edge LLM cannot handle this request. Fails."}
    )
    lp = L.EdgeLoop(str(err_rt), "/eng", 0, parent_env={}, maps_reader=lambda pid: "")
    try:
        with pytest.raises(L.LoopError, match="cannot handle this request"):
            lp.request({"requests": [{}]})
    finally:
        lp.close()
    assert (
        L.maps_errors(clean + "7f06-7f07 rw-p 0 00:00 0 [heap]\n7f08-7f09 r--p 0 08:01 4 /dev/nvidia0\n", str(rt)) == []
    )


def test_a_create_message_shaped_input_gives_the_upstream_request_shape(tmp_path):
    """The history replaces the trajectory placeholder as 16 [x, y, z] (D6, D7)."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    from PIL import Image

    m = _import_wheel(_wheel(tmp_path)[0])
    images = [np.full((3, 4, 6), i, dtype=np.uint8) for i in range(16)]  # [C, H, W], camera-major
    placeholder = "<|traj_history_start|>" + "<|traj_history|>" * 48 + "<|traj_history_end|>"
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "You are a driving assistant."}]},
        {
            "role": "user",
            "content": [{"type": "image", "image": im} for im in images]
            + [{"type": "text", "text": placeholder + "output the chain-of-thought reasoning."}],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "<|cot_start|>"}]},
    ]
    hist = np.arange(48, dtype=np.float32).reshape(1, 1, 16, 3)
    sampling = ACC.exported_sampling()
    (tmp_path / "img").mkdir()
    req, info = m["edge_request"].build(messages, hist, sampling, str(tmp_path / "img"))
    assert info == {"images": 16, "trajectory": "placeholder", "dropped_assistant": "<|cot_start|>"}
    assert req["batch_size"] == 1 and len(req["requests"]) == 1 and req["top_k"] == 1
    assert {k: req[k] for k in m["edge_request"].SAMPLING_KEYS} == sampling
    msgs = req["requests"][0]["messages"]
    assert [x["role"] for x in msgs] == ["system", "user"]
    user = msgs[1]["content"]
    assert [c["type"] for c in user] == ["image"] * 16 + ["trajectory", "text"]
    assert [int(np.asarray(Image.open(c["image"]))[0, 0, 0]) for c in user[:16]] == list(range(16))
    assert np.asarray(Image.open(user[0]["image"])).shape == (4, 6, 3)
    assert user[16]["trajectory"] == [[3.0 * i, 3.0 * i + 1, 3.0 * i + 2] for i in range(16)]
    assert user[17] == {"type": "text", "text": "output the chain-of-thought reasoning."}
    plain = [
        messages[0],
        {
            "role": "user",
            "content": messages[1]["content"][:16]
            + [{"type": "text", "text": "output the chain-of-thought reasoning."}],
        },
    ]
    req, info = m["edge_request"].build(plain, hist, sampling, str(tmp_path / "img"))
    assert info["trajectory"] == "after_images" and info["dropped_assistant"] is None
    assert [c["type"] for c in req["requests"][0]["messages"][1]["content"]] == ["image"] * 16 + ["trajectory", "text"]
    twice = [{"role": "user", "content": [{"type": "text", "text": placeholder * 2}]}]
    with pytest.raises(ValueError, match="once"):
        m["edge_request"].build(twice, hist, sampling, str(tmp_path / "img"))
    with pytest.raises(ValueError, match="16"):
        m["edge_request"].build(plain, hist[..., :8, :], sampling, str(tmp_path / "img"))


def test_the_action_space_is_one_fixed_class_taken_from_the_checkpoint_config():
    """The plugin builds that class only (D7)."""
    spec, err = EC.action_space(R1_CONFIG)
    assert err == [] and spec == {
        "target": EC.ACTION_SPACE_TARGET,
        "key": "action_space_cfg",
        "params": {"n_waypoints": 64},
    }
    assert f'TARGET = "{EC.ACTION_SPACE_TARGET}"' in (PLUGIN_SRC / "pai_alpamayo_edge/action_space.py").read_text()
    bad = json.loads(json.dumps(R1_CONFIG))
    bad["action_space_cfg"]["accel_mean"] = bad["traj_tokenizer_cfg"]["action_space_cfg"]["accel_mean"] = "???"
    assert EC.action_space(bad)[1] and EC.action_space(bad)[0] is None
    differ = json.loads(json.dumps(R1_CONFIG))
    differ["traj_tokenizer_cfg"]["action_space_cfg"]["n_waypoints"] = 32
    assert "differ" in EC.action_space(differ)[1][0] and EC.action_space(differ)[0] is None
    assert "no node" in EC.action_space({"model_type": "alpamayo_r1"})[1][0]


def test_the_comparison_reports_delta_text_and_latency_without_a_threshold():
    """The delta covers the clips that both sides measured (D6)."""
    gt = _path(range(1, 65))
    clips = ["c1", "c2"]
    rec = [
        {"clip": "c1", "side": "reference", "pred_xy": gt, "gt_xy": gt, "cot": "<|cot_start|>Slow down for the car."},
        {"clip": "c1", "side": "reference_seed2", "pred_xy": gt, "gt_xy": gt},
        {
            "clip": "c1",
            "side": "exported",
            "pred_xy": _path(x + 1.0 for x in range(1, 65)),
            "gt_xy": gt,
            "cot": "Slow down  for the car.",
            "seconds": 0.5,
        },
        {"clip": "c2", "side": "reference", "pred_xy": gt, "gt_xy": gt, "cot": "Turn left."},
        {"clip": "c2", "side": "exported", "pred_xy": gt, "gt_xy": gt, "cot": "Keep lane.", "seconds": 1.5},
    ]
    s = ACC.summarize(rec, clips, {"status": "ran", "maps_check": "passed"})
    assert s["status"] == "measured" and s["exported"]["status"] == "measured" and s["exported"]["n_measured"] == 2
    assert s["delta"]["ade_3s"] == {"mean": 0.5, "abs_mean": 0.5, "abs_max": 1.0} and s["n_delta"] == 2
    assert s["text"]["n"] == 2 and s["text"]["exact_rate"] == 0.5 and 0 < s["text"]["similarity_mean"] < 1
    assert s["latency_ms"] == {"p50": 1000.0, "p95": 1450.0, "n": 2}
    assert s["exported"]["loop"]["maps_check"] == "passed" and "threshold" not in json.dumps(s)
    failed = ACC.summarize(
        [r for r in rec if r["side"] != "exported"]
        + [{"clip": "c1", "side": "exported", "error": "LoopError('mapped from outside')"}],
        clips,
    )
    assert failed["exported"]["status"] == "failed" and failed["delta"] is None


def test_write_plugin_is_off_by_default_and_gates_the_outputs():
    """With WRITE_PLUGIN=1 the stage needs runtime/SHA256SUMS and the wheel among its outputs."""
    clip = "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0"
    assert S.validate_params("alpamayo-export", {"WRITE_PLUGIN": "0"}) == {}
    with pytest.raises(S.InvalidInput, match="WRITE_PLUGIN"):
        S.validate_params("alpamayo-export", {"WRITE_PLUGIN": "yes"})
    base = [
        ("onnx/SHA256SUMS", 1.0),
        ("export.json", 1.0),
        ("engines/sm120/SHA256SUMS", 1.0),
        ("summary.json", 1.0),
        ("accuracy/summary.json", 1.0),
    ]
    assert S.output_errors("alpamayo-export", {"EVAL_CLIPS": clip}, base, 0, 2) == []
    missing = S.output_errors("alpamayo-export", {"EVAL_CLIPS": clip, "WRITE_PLUGIN": "1"}, base, 0, 2)
    assert [e.split(":")[0] for e in missing] == [
        "runtime/SHA256SUMS",
        r"plugin/pai_alpamayo_edge-[0-9.]+-py3-none-any\.whl",
    ]
    done = base + [("runtime/SHA256SUMS", 1.0), ("plugin/pai_alpamayo_edge-0.11.1-py3-none-any.whl", 1.0)]
    assert S.output_errors("alpamayo-export", {"EVAL_CLIPS": clip, "WRITE_PLUGIN": "1"}, done, 0, 2) == []
    assert EC.PLUGIN_TYPES == tuple(S.ALPAMAYO_EXPORT_TYPES) and set(EC.PLUGIN_TYPES) <= set(
        S.DRIVER_TYPES["alpamayo1"]
    )


def test_the_runner_uploads_runtime_and_the_plugin_only_with_write_plugin_after_the_exported_side():
    """runtime/ is a private copy of NVIDIA's files (D10). The plugin follows run_alpasim.sh's AlpaSim commit."""
    assert script_default("scripts/run_alpamayo_export.sh", "WRITE_PLUGIN") == "0"
    assert script_default("scripts/run_alpamayo_export.sh", "ALPASIM_REF") == script_default(
        "scripts/run_alpasim.sh", "ALPASIM_REF"
    )
    inputs = _at('[[ "$WRITE_PLUGIN" =~ ^[01]$ ]] || fail')
    assert inputs < _at('[ "$WRITE_PLUGIN" = 0 ] || [ -n "$CLIPS" ]') < _at("for p in alpamayo_export/ cache.sh")
    assert (
        _at('runtime_tree.py" assemble')
        < _at('build_plugin.py" --src')
        < _at('driver_plugin.py" inspect "$WHL"')
        < _at('"${RPY[@]}" reference')
        < _at('"${RPY[@]}" exported --wheel "$WHL"')
        < _at("compare --per-clip")
        < _at('if [ "$WRITE_PLUGIN" = 1 ]; then')
        < _at('aws s3 sync "$RT/" "$S3/runtime/"')
        < _at('aws s3 cp "$WHL" "$S3/plugin/${WHL##*/}"')
    )
    branch = CODE[
        _at('if [ "$WRITE_PLUGIN" = 1 ]; then') : _at(
            'ST=$(python3 -I "$TOOLS/alpamayo_export/export_check.py" summary'
        )
    ]
    assert '[ -n "$WHL" ] && [ "${EXP_ST:-}" = measured ]' in branch
    assert CODE.count('"$S3/runtime/"') == 2 and CODE.count('"$S3/plugin/') == 2  # the upload and its run.json output
    assert '--write-plugin "$WRITE_PLUGIN" --plugin-uploaded "$PLUGIN_UP"' in CODE


def test_the_promotion_commands_reach_a_plugin_run_that_alpasims_rules_accept(tmp_path):
    """`data promote-export` runs with operator credentials only (D7)."""
    f, out = tmp_path / "export.json", tmp_path / "summary.json"
    f.write_text(json.dumps(_export_record(trees={"engines/sm120": "a" * 64, "runtime": "b" * 64})))
    sha = "c" * 64
    args = [
        "summary",
        "--run-id",
        "i-0123456789abcdef0",
        "--s3",
        "s3://gpu-bucket/runs/alpamayo-export/i-0123456789abcdef0",
        "--export",
        str(f),
        "--upload-ok",
        "1",
        "--out",
        str(out),
        "--write-plugin",
        "1",
        "--wheel",
        "/x/pai_alpamayo_edge-0.11.1-py3-none-any.whl",
        "--wheel-sha256",
        sha,
    ]
    EC.main(args + ["--plugin-uploaded", "0"])
    assert json.loads(out.read_text())["status"] == "INCOMPLETE" and "promotion" not in json.loads(out.read_text())
    EC.main(args + ["--plugin-uploaded", "1"])
    s = json.loads(out.read_text())
    assert s["status"] == "SUCCEEDED" and s["runtime"]["uri"].endswith("/runtime/")
    assert s["promotion"]["promote"] == "data promote-export i-0123456789abcdef0" and "copy" not in s["promotion"]
    cli_command(f"{CLI} {s['promotion']['promote']}")
    run = s["promotion"]["run"]
    cli_command(f"{CLI} {run}")
    env = {
        k.upper().replace("-", "_"): v
        for k, v in re.findall(r"--([a-z0-9-]+) (s3://\S+|[0-9a-f]{64}|alpamayo_edge)", run)
    }
    assert set(env) == {"DRIVER_PLUGIN", "DRIVER_PLUGIN_SHA256", "DRIVER", "DRIVER_WEIGHTS", "DRIVER_DATA"}
    assert DP.plugin_errors(env, "gpu-bucket") == []

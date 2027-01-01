"""The Tartan mode of the Alpamayo 2 Edge SFT: the plan, the dispatch, the runner's checks and sft_eval.sh
(docs/design/alpamayo2-edge.md D14)."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys

from helpers import ROOT, code_only, write_exe
from test_alpamayo2_edge import SFT, _launch

DAY = 86_400_000_000
T0 = 1_694_500_000_000_000  # a made-up Unix time (µs)
PREFIX = "ncore/source=tartan/drive_id=tartan-{0}/run_id=01m9000000000000000000000{0}/recipe/sft01/"


def _recipes(*days: int) -> dict:
    """{recipe.json key: its text}: one recording per day offset, each 400 s long."""
    out = {}
    for i, d in enumerate(days):
        rec = f"tartan-{i}"
        doc = {
            "format": "alpamayo2edge_sft/tartan",
            "recording": rec,
            "start_time_us": T0 + d * DAY,
            "end_time_us": T0 + d * DAY + 400_000_000,
            "files": {f"{rec}/{f}": "ab" * 32 for f in ("image_left_color.tar", "super_odom/odometry.npy")},
        }
        out[PREFIX.format(i) + "recipe.json"] = json.dumps(doc)
    return out


def _digest(recipes: dict) -> str:
    """The tag's digest: the sha256 of the sorted sha256 lines of the recipe.json files."""
    lines = sorted(hashlib.sha256(t.encode()).hexdigest() + "\n" for t in recipes.values())
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def _day(d: int) -> str:
    import datetime

    return datetime.datetime.fromtimestamp((T0 + d * DAY) / 1e6, datetime.timezone.utc).strftime("%Y-%m-%d")


def test_the_launcher_plans_the_recipe_data_and_tags_its_digest_and_val_days(tmp_path):
    """The plan reads the recipe.json files with the operator's credentials and makes the run's split. A split that
    the recipe would refuse stops the plan before any request."""
    recipes = _recipes(0, 3)
    env = {
        "ALPAMAYO_VERSION": "2edgesft",
        "ALPAMAYO_ARGS": "tartan01",
        "ALPAMAYO_RECIPE": "sft01",
        "ALPAMAYO_RECIPE_VAL": _day(3),
        "FAKE_RECIPES": json.dumps(recipes),
        "PYTHON": sys.executable,
    }
    r, calls = _launch(tmp_path, **env)
    assert r.returncode == 0 and "DRY_RUN ok" in r.stdout, (r.stdout, r.stderr)
    assert "split: 1 train, 1 val recordings" in r.stdout and f"recipe: s3://gpu-bucket/{PREFIX.format(0)}" in r.stdout
    (ri,) = [c for c in calls if "run-instances" in c]
    instance = next(x for x in ri if x.startswith("ResourceType=instance,"))
    assert f"{{Key=AlpamayoRecipe,Value=sft01/{_digest(recipes)}}}" in instance, instance
    assert f"{{Key=AlpamayoRecipeVal,Value={_day(3)}}}" in instance
    assert {"s3api", "get-object"} <= {w for c in calls for w in c[:2]}  # read, not copied anywhere
    for bad, code in (
        ({"FAKE_RECIPES": json.dumps(_recipes(0, 0))}, 2),  # val on the train recording's day
        ({"ALPAMAYO_RECIPE_VAL": _day(5)}, 2),  # no recording on that day
        ({"ALPAMAYO_RECIPE": "other"}, 1),  # no recipe data of that name
        ({"ALPAMAYO_RECIPE_VAL": ""}, 2),
        ({"ALPAMAYO_RECIPE": ""}, 2),
        ({"ALPAMAYO_RECIPE_VAL": "14-11-2023"}, 2),
        ({"ALPAMAYO_RECIPE": "sft/01"}, 2),
        ({"ALPAMAYO_VERSION": "2edge", "ALPAMAYO_ARGS": "e1"}, 2),
    ):
        r, calls = _launch(tmp_path, **{**env, **bad})
        assert r.returncode == code and not [c for c in calls if "run-instances" in c], (bad, r.stdout, r.stderr)
    script = code_only((ROOT / "bin/launch-alpamayo.sh").read_text())
    assert '{ [ -z "$SAMPLES" ] && [ -z "$RECIPE" ]; } || CHECK=hf' in script  # a start checks the HF token only
    assert 'CAT+=(--param "ALPAMAYO_RECIPE=$RECIPE_URIS")' in script  # the register records the folders (drives)


def test_the_launcher_plans_the_full_recipe_on_eight_h100_and_tags_it(tmp_path):
    """D11: a start checks the PhysicalAI-AV licence. ALPAMAYO_FULL=0 is the debug config, with no tag."""
    env = {"ALPAMAYO_VERSION": "2edgesft", "ALPAMAYO_ARGS": "full01", "ALPAMAYO_FULL": "1", "PYTHON": sys.executable}
    r, calls = _launch(tmp_path, **env)
    assert r.returncode == 0 and "types=p5.48xlarge subnets=" in r.stdout, (r.stdout, r.stderr)
    assert "confidential" in r.stdout
    (ri,) = [c for c in calls if "run-instances" in c]
    assert "{Key=AlpamayoFull,Value=1}" in next(x for x in ri if x.startswith("ResourceType=instance,"))
    for bad in (
        {"ALPAMAYO_RECIPE": "sft01", "ALPAMAYO_RECIPE_VAL": _day(3)},
        {"ALPAMAYO_VERSION": "2edge"},
        {"ALPAMAYO_GPUS": "4"},
        {"ALPAMAYO_FULL": "yes"},
    ):
        r, calls = _launch(tmp_path, **{**env, **bad})
        assert r.returncode == 2 and not [c for c in calls if "run-instances" in c], (bad, r.stdout, r.stderr)
    r, calls = _launch(tmp_path, **{**env, "ALPAMAYO_FULL": "0"})
    assert r.returncode == 0 and "AlpamayoFull" not in str(calls) and "p4d.24xlarge" in r.stdout


def test_the_runner_gives_each_mode_its_config_steps_and_sample_times(tmp_path):
    """The debug config needs the fixed sample time: its random times stop the training. The full recipe keeps its
    own 3 epochs unless steps are given."""
    text = (ROOT / SFT).read_text()
    steps = next(x for x in text.splitlines() if x.endswith("|| STEPS=20"))
    config = re.search(r"^CONFIG=sft_joint_single_node_debug.*?^fi\n", text, re.M | re.S).group(0)
    args = re.search(r"^  DATA_ARGS=\(\"data\.train_dataset.*?(?=^  # the downloaded data)", text, re.M | re.S).group(0)
    part = tmp_path / "mode.sh"
    part.write_text(
        "A2E_FULL=$1 STEPS=$2 A2E_RECIPE= PAI_DIR=/d MODEL_DIR=/m OUTDIR=/o\n"
        + f"{steps}\n{config}{args}"
        + 'echo "$CONFIG|$EVAL_CONFIG|${#LICENCES[@]}|${TRAIN_ARGS[*]}"\n'
    )
    base = "model.pretrained_model_name_or_path=/m data.train_dataset.local_dir=/d data.val_dataset.local_dir=/d"
    base += " paths.output_dir=/o trainer.report_to=none"
    split = "data.train_dataset.split=null data.val_dataset.split=null"  # no split column in the pinned release
    fixed = "data.train_dataset.random_keyframes=false data.train_dataset.use_default_keyframe=true"
    for full, n, want in (
        (
            "",
            "",
            f"sft_joint_single_node_debug||1|{base} trainer.max_steps=20 trainer.deepspeed=configs/deepspeed/zero3.json {fixed}",
        ),
        ("1", "", f"sft_joint|sft_eval_trajectory|1|{base} {split}"),
        ("1", "5", f"sft_joint|sft_eval_trajectory|1|{base} trainer.max_steps=5 {split}"),
    ):
        r = subprocess.run(["bash", str(part), full, n], capture_output=True, text=True, timeout=30)
        assert r.stdout.strip() == want, (full, n, r.stdout, r.stderr)


def test_the_runner_checks_the_digest_the_split_and_every_file_before_it_trains():
    """D14: the runner computes the digest as the plan does. The dispatcher gives the tags to the SFT only."""
    text = code_only((ROOT / SFT).read_text())
    launcher = code_only((ROOT / "bin/launch-alpamayo.sh").read_text())
    digest = "| cut -c1-64 | sort | sha256sum | cut -c1-64)"
    assert digest in text and digest in launcher
    order = [
        '[ "$GOT" = "$RECIPE_DIGEST" ]',
        '"$RS" "$SPLIT" --val-day "$A2E_RECIPE_VAL"',
        'L=$(timeout 1m python3 -I "$RS" files "$j")',
        '< "$WORK/recipe-data.list"',
        "sha256sum -c --quiet files.sha256",
        "alpamayo2edge_sft.prepare_driving_splits --dataset tartan",
        "timeout 180m torchrun",
        'timeout 150m bash "$HOME/sft_eval.sh"',
        'timeout 20m aws s3 cp "$WORK/model-out/" "$S3/model/"',
    ]
    idx = [text.index(s) for s in order]
    assert idx == sorted(idx), order
    assert "CONFIG=sft_joint_tartan EVAL_CONFIG=sft_eval_trajectory_tartan" in text
    assert "driving.split_audit.temporal_only=true" in text and "trainer.report_to=none" in text
    # the model files of the last checkpoint only, no optimizer state
    assert "! -name 'optimizer*'" in text and "-maxdepth 1 -type f" in text
    dispatch = (ROOT / "scripts/alpamayo_bench.sh").read_text()
    assert "TAG_RECIPE=$(get_tag AlpamayoRecipe)" in dispatch and "AlpamayoRecipe ignored" in dispatch
    assert re.search(r'\[ "\$SCRIPT" != alpamayo2edge_sft\.sh \] \\\n *&& \{ echo "WARNING: AlpamayoRecipe', dispatch)


_FAKE_PY = r"""
import json, os, sys
a = sys.argv[1:]
log = os.environ["FAKE_LOG"]
mod = a[a.index("-m") + 1]
open(log, "a").write(json.dumps({"mod": mod, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "argv": a}) + "\n")
if mod.endswith("evaluate_hf"):
    kv = dict(x.split("=", 1) for x in a if "=" in x and not x.startswith("-"))
    ckpt = os.path.basename(kv["evaluate.eval_ckpt"])
    if ckpt == os.environ.get("FAKE_FAIL"):
        sys.exit(1)
    d = os.path.join(kv["paths.output_dir"], f"{ckpt}-run")
    os.makedirs(d)
    for f in ("eval_results.json", "evaluation_protocol.json", "trajectory_summary.json", "trajectory_samples.jsonl"):
        open(os.path.join(d, f), "w").write("{}")
elif mod.endswith("compare_evaluations"):
    open(a[a.index("--output") + 1], "w").write(json.dumps(a))
"""


def _eval(tmp_path, gpus: str, ckpts: list[str], fail: str = ""):
    tmp_path.mkdir(parents=True, exist_ok=True)
    py, log = tmp_path / "py", tmp_path / "py.log"
    write_exe(tmp_path, "py", _FAKE_PY, shebang=f"#!{sys.executable}\n")
    log.write_text("")
    base, trained, work, outputs = (tmp_path / x for x in ("base", "train", "work", "outputs"))
    for c in ckpts:
        (trained / c).mkdir(parents=True)
    base.mkdir()
    r = subprocess.run(
        ["bash", str(ROOT / "scripts/alpamayo2edge/sft_eval.sh"), str(py), "sft_eval_trajectory_tartan", gpus,
         str(base), str(trained), str(work), str(outputs), "driving.data_root=/d"],
        capture_output=True, text=True, timeout=60, env={"PATH": "/usr/bin:/bin", "FAKE_LOG": str(log), "FAKE_FAIL": fail},
    )  # fmt: skip
    return r, [json.loads(x) for x in log.read_text().splitlines()], outputs


def test_the_evaluation_runs_the_base_and_each_checkpoint_with_two_seeds_and_one_comparison(tmp_path):
    """sft_eval.sh: one GPU per run, in waves of GPUS. Only each run's small files go in outputs/eval/. A failed run
    fails the helper."""
    r, calls, outputs = _eval(tmp_path, "4", ["checkpoint-20", "checkpoint-5"])
    assert r.returncode == 0, (r.stdout, r.stderr)
    evals = [c for c in calls if c["mod"].endswith("evaluate_hf")]
    got = [(c["gpu"], next(x for x in c["argv"] if x.startswith("seed="))) for c in evals]
    assert sorted(got) == sorted(
        [("0", "seed=42"), ("1", "seed=43"), ("2", "seed=42"), ("3", "seed=43"), ("0", "seed=42"), ("1", "seed=43")]
    )
    assert all("driving.data_root=/d" in c["argv"] and "trainer.report_to=none" in c["argv"] for c in evals)
    assert (outputs / "eval/checkpoint-5-seed43/evaluation_protocol.json").is_file()
    assert not (outputs / "eval/base-seed42/trajectory_samples.jsonl").exists()
    (cmp_,) = [c for c in calls if c["mod"].endswith("compare_evaluations")]
    argv = cmp_["argv"]
    assert "--means-only" in argv and argv.index("--baseline") < argv.index("--candidate")
    cands = [argv[i + 1] for i, x in enumerate(argv) if x == "--candidate"]
    assert cands == ["checkpoint-5", "checkpoint-20"] and (outputs / "comparison.json").is_file()
    r, calls, outputs = _eval(tmp_path / "f", "8", ["checkpoint-5"], fail="checkpoint-5")
    assert r.returncode == 1 and "FAIL checkpoint-5-seed42" in r.stdout, r.stdout


def test_the_register_names_every_drive_of_a_large_recipe_or_the_launch_stops(tmp_path):
    """ALPAMAYO_RECIPE holds at most 2048 characters, so DRIVE records every drive for pai data erase <DRIVE>."""
    env = {
        "ALPAMAYO_VERSION": "2edgesft",
        "ALPAMAYO_ARGS": "tartan01",
        "ALPAMAYO_RECIPE": "sft01",
        "ALPAMAYO_RECIPE_VAL": _day(40),
        "PYTHON": sys.executable,
    }
    recipes = _recipes(*range(29), 40)  # 29 train recordings, one val recording days later
    assert len(" ".join(k.rsplit("recipe/", 1)[0] for k in recipes)) > 2048
    r, _ = _launch(tmp_path, FAKE_RECIPES=json.dumps(recipes), **env)
    assert r.returncode == 0 and "register: 30 drive(s) of the recipe (DRIVE)" in r.stdout, (r.stdout, r.stderr)
    assert 'CAT+=(--param "DRIVE=$RECIPE_DRIVES")' in code_only((ROOT / "bin/launch-alpamayo.sh").read_text())
    # a recipe of a datasets/ folder names no drive (its dataset is the register's input)
    (k0, v0), (k1, v1) = _recipes(0, 40).items()
    folder = {"ncore/datasets/own01/recipe/sft01/recipe.json": v0, k1: v1}
    r, _ = _launch(tmp_path, FAKE_RECIPES=json.dumps(folder), **env)
    assert r.returncode == 0 and "register: 1 drive(s)" in r.stdout, (r.stdout, r.stderr)
    # 20 drives of some 120 characters each: more than DRIVE holds
    few = _recipes(*range(19), 40)
    long = {
        k.replace(f"drive_id=tartan-{i}/", f"drive_id=tartan-{i}-{'x' * 110}/"): v
        for i, (k, v) in enumerate(few.items())
    }
    r, calls = _launch(tmp_path, FAKE_RECIPES=json.dumps(long), **env)
    assert r.returncode == 2 and "do not fit in the run register" in r.stderr, (r.stdout, r.stderr)
    assert not [c for c in calls if "run-instances" in c]

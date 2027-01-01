"""Every remote model and code revision that the repository loads is a commit. Without a pin the runners and loaders
fail closed unless ALLOW_UNPINNED=1, caller overrides included (each pin is a commit: tests/test_pins.py)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

import cfn
from helpers import code_only, heredoc, load_module, run_bash, run_python, script_default, write_exe
from stacks import pins

ROOT = cfn.REPO_ROOT
MANIFEST = pins.cache_manifest()
COMMIT = re.compile(r"[0-9a-f]{40}")

# Not code of the repository (tmp/ is git-ignored scratch)
SKIP_DIRS = {
    ".git",
    "cdk.out",
    "node_modules",
    ".venv",
    ".venv-tracking",
    "venv",
    "__pycache__",
    "tests",
    ".claude",
    "docs",
    "tmp",
}
PY_CALL = re.compile(r"\b(from_pretrained|snapshot_download|hf_hub_download|SentenceTransformer)\(")
CLI_CALL = re.compile(r"(?:\bhf\b|\bhuggingface-cli\b)(?:==[0-9.]+)?['\"]?\s+download\b")
EXEMPT = "# pin: local-path"


def _code_files() -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            p = Path(dirpath) / name
            if (
                p.suffix in {".py", ".sh"}
                or name == "Makefile"
                or name.startswith("Dockerfile")
                or (p.parent.name == "bin" and not p.suffix)
            ):
                out.append(p)
    return out


def _in_comment(line: str, col: int) -> bool:
    return bool(re.search(r"(^|\s)#", line[:col]))


def _call_args(text: str, start: int) -> str:
    """Text of the call starting at the "(" at text[start] up to its matching ")" (bounded)."""
    depth = 0
    for i in range(start, min(len(text), start + 3000)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start : start + 3000]


def _logical_line(lines: list[str], idx: int, col: int) -> str:
    out, i = lines[idx][col:], idx
    while out.rstrip().endswith("\\") and i + 1 < len(lines):
        i += 1
        out += "\n" + lines[i]
    return out


def find_unpinned(files: list[Path]) -> list[str]:
    bad = []
    for path in files:
        text = path.read_text(errors="replace")
        rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path.name
        lines = text.splitlines()
        offsets, pos = [], 0
        for line in lines:
            offsets.append(pos)
            pos += len(line) + 1
        for idx, line in enumerate(lines):
            exempt = EXEMPT in line or (idx and EXEMPT in lines[idx - 1])
            for m in PY_CALL.finditer(line):
                if _in_comment(line, m.start()) or exempt:
                    continue
                args = _call_args(text, offsets[idx] + m.end() - 1)
                if not re.search(r"\brevision\s*=", args):
                    bad.append(f"{rel}:{idx + 1}: {m.group(1)}(...) without revision=")
            for m in CLI_CALL.finditer(line):
                if _in_comment(line, m.start()) or exempt:
                    continue
                if "--revision" not in _logical_line(lines, idx, m.start()):
                    bad.append(f"{rel}:{idx + 1}: download without --revision")
    return bad


# --- repo-wide scan -----------------------------------------------------------------------------------------
def test_no_hf_load_without_revision():
    files = _code_files()
    assert any(p.name == "cosmos_embed.py" for p in files) and any(p.name == "run_alpasim.sh" for p in files)
    assert find_unpinned(files) == []


def test_scanner_catches_unpinned_calls(tmp_path):
    cases = {
        "a.py": 'm = AutoModel.from_pretrained(\n    "x/y", trust_remote_code=True)\n',
        "b.py": "from huggingface_hub import snapshot_download\nsnapshot_download('x/y', repo_type='dataset')\n",
        "c.sh": "uvx 'hf==1.3.5' download nvidia/X \\\n  --quiet > /dev/null\n",
        "d.sh": "huggingface-cli download nvidia/X --local-dir /tmp/x\n",
        "e.py": "SentenceTransformer('sentence-transformers/x', device='cpu')\n",
    }
    ok = {
        "f.py": 'AutoModel.from_pretrained(\n    "x/y", revision=REV, trust_remote_code=True)\n',
        "g.sh": "uvx 'hf==1.3.5' download nvidia/X \\\n  --revision \"$REV\" > /dev/null\n",
        "h.py": "# pin: local-path — downloaded above\nModel.from_pretrained(args.ckpt)\n",
        "i.sh": "# hf download is done by cache_fill.sh; from_pretrained( in a comment\n",
    }
    for name, body in {**cases, **ok}.items():
        (tmp_path / name).write_text(body)
    bad = find_unpinned(sorted(tmp_path.iterdir()))
    assert sorted({b.split(":")[0].rsplit("/", 1)[-1] for b in bad}) == sorted(cases)


# --- stacks/pins.py ------------------------------------------------------------------------------------------
def test_the_caption_job_gets_the_ingest_pins(full_asm):
    jds = [
        jd
        for lid, jd in full_asm.resources("PhysicalAiAutoIngest", "AWS::Batch::JobDefinition").items()
        if lid.startswith("CaptionJobDef")
    ]
    assert len(jds) == 1
    env = {e["Name"]: e["Value"] for e in jds[0]["Properties"]["ContainerProperties"]["Environment"]}
    for k, v in pins.runtime_env("ingest").items():
        assert env.get(k) == v, k


# `aws s3 cp` of pins.env: file "$1" is s3://b/pipeline/<"$2">/pins.env (no file: no object)
PINS_STUB = (
    '_src=$1 _key=s3://b/pipeline/$2/pins.env\nphase() { echo "$*" >&2; }\n'
    'aws() { [ "$3" = "$_key" ] && [ -f "$_src" ] && cp "$_src" "$4"; }\n'
)


# The pins of run_caption.sh's text check (docs/design/cache-fill.md D9): no unpinned path, exit 3
CHECK_PINS = {
    "containers/curation/run_caption.sh": (
        "PIN_COSMOS_FRAMEWORK_REF",
        "PIN_GUARDRAIL1_REV",
        "PIN_QWEN3GUARD_REV",
        "PIN_HF_HUB_VERSION",
    )
}


@pytest.mark.parametrize(
    "path, component",
    [
        ("containers/search/run_embed.sh", "search"),
        ("containers/search/run_query.sh", "search"),
        ("containers/curation/run_caption.sh", "ingest"),
    ],
)
def test_runners_use_pins_and_fail_closed(tmp_path, path, component):
    """run_caption.sh stops with exit 3 without a pin of its text check, also with ALLOW_UNPINNED=1."""
    text = (ROOT / path).read_text()
    start = text.index('UNPINNED="${ALLOW_UNPINNED:-0}"')  # the load and its checks, up to the ALLOW_UNPINNED export
    block = text[start : text.rindex("\n", 0, text.index('ALLOW_UNPINNED="$UNPINNED"', start))] + "\necho continued\n"
    full, served = pins.env_file(), tmp_path / "pins.env"

    def load(body: str | None, **env) -> subprocess.CompletedProcess:
        served.unlink(missing_ok=True)
        if body is not None:
            served.write_text(body)
        env = {"PATH": os.environ["PATH"], "BUCKET": "b", "NEED_MODEL": "1", **env}
        return run_bash(PINS_STUB + block, served, component, env=env, capture_output=True, text=True, timeout=30)

    assert "continued" in load(full).stdout
    assert load(None).returncode == 1 and load(full.replace("PIN__END=1\n", "")).returncode == 1
    for k in pins.runtime_env(component):
        r = load("".join(f"{line}\n" for line in full.splitlines() if not line.startswith(f"{k}=")))
        assert r.returncode == 1 and k in r.stdout + r.stderr, k
    check = CHECK_PINS.get(path, ())
    for k in check:
        without = "".join(f"{line}\n" for line in full.splitlines() if not line.startswith(f"{k}="))
        for unpinned in ("0", "1"):
            r = load(without, ALLOW_UNPINNED=unpinned)
            assert r.returncode == 3 and k in r.stdout + r.stderr and "continued" not in r.stdout, (k, unpinned)
    if check:
        r = load(None, ALLOW_UNPINNED="1", MODEL_ID="x/y")
        assert r.returncode == 3 and check[0] in r.stdout and "continued" not in r.stdout, r.stdout + r.stderr
    loose = {k: pins.env()[k] for k in check}  # unpinned: only the pins of the check, from the environment
    assert "continued" in load(None, ALLOW_UNPINNED="1", EMBED_MODEL_ID="x/y", MODEL_ID="x/y", **loose).stdout
    # no floating torch / transformers installs, but for the ${PIN_…:-…} fallbacks
    assert not re.search(r"pip install (-q )?(torch|\"transformers)", code_only(text)), path


# --- loaders fail closed ---------------------------------------------------------------------------------------
def _caption_import(env: dict) -> subprocess.CompletedProcess:
    base = {k: v for k, v in os.environ.items() if k not in {"MODEL_REVISION", "ALLOW_UNPINNED"}}
    # -B: no __pycache__ in a BucketDeployment asset
    return run_python(
        "-B",
        "-c",
        "import caption; print(caption.MODEL_REVISION)",
        cwd=ROOT / "containers/curation",
        env={**base, **env},
        capture_output=True,
        text=True,
    )


def test_caption_requires_a_commit():
    rev = pins.HF_MODELS[pins.CAPTION_MODEL_ID]
    assert _caption_import({}).returncode != 0
    assert _caption_import({"MODEL_REVISION": "main"}).returncode != 0
    ok = _caption_import({"MODEL_REVISION": rev})
    assert ok.returncode == 0 and ok.stdout.strip() == rev
    loose = _caption_import({"ALLOW_UNPINNED": "1"})
    assert loose.returncode == 0 and loose.stdout.strip() == "None" and "ALLOW_UNPINNED=1" in loose.stderr


def test_cosmos_embed_requires_a_commit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "containers/search"))
    import cosmos_embed

    monkeypatch.delenv("ALLOW_UNPINNED", raising=False)
    monkeypatch.delenv("EMBED_MODEL_REVISION", raising=False)
    with pytest.raises(SystemExit):
        cosmos_embed.pinned_revision()
    monkeypatch.setenv("EMBED_MODEL_REVISION", "main")
    with pytest.raises(SystemExit):
        cosmos_embed.pinned_revision()
    rev = pins.HF_MODELS[pins.EMBED_MODEL_ID]
    monkeypatch.setenv("EMBED_MODEL_REVISION", rev)
    assert cosmos_embed.pinned_revision() == rev
    monkeypatch.delenv("EMBED_MODEL_REVISION")
    monkeypatch.setenv("ALLOW_UNPINNED", "1")
    assert cosmos_embed.pinned_revision() is None


def test_caption_enables_no_remote_code():
    """Cosmos-Reason1 is Qwen2.5-VL in transformers itself (no auto_map), so it needs no remote code."""
    assert "trust_remote_code=" not in code_only((ROOT / "containers/curation/caption.py").read_text())


def _pinned_rev(cache_rev_out: str, override: str = "", allow: str = "0") -> subprocess.CompletedProcess:
    """scripts/cache.sh's pinned_rev with a stubbed manifest lookup (cache_rev)."""
    text = (ROOT / "scripts/cache.sh").read_text()
    fn = re.search(r"^pinned_rev\(\) \{\n.*?^\}\n", text, re.M | re.S)
    assert fn, "scripts/cache.sh: pinned_rev() not found"
    with tempfile.TemporaryDirectory() as d:
        lib = Path(d) / "pinned_rev.sh"
        lib.write_text(fn.group(0))
        return subprocess.run(
            [
                "bash",
                "-c",
                '. "$1"; stub_rev=$2; cache_rev() { echo "$stub_rev"; }\nALLOW_UNPINNED=$3 pinned_rev nvidia/x "$4"',
                "_",
                str(lib),
                cache_rev_out,
                allow,
                override,
            ],
            capture_output=True,
            text=True,
        )


def test_pinned_rev_fails_closed_also_for_a_caller_override():
    rev = MANIFEST["models"]["alpamayo1_5"]["revision"]
    assert _pinned_rev(rev).stdout.strip() == rev
    assert _pinned_rev("").returncode != 0 and "FAIL" in _pinned_rev("").stderr
    assert _pinned_rev("main").returncode != 0
    loose = _pinned_rev("", allow="1")
    assert loose.returncode == 0 and loose.stdout.strip() == "main"
    assert _pinned_rev(rev, "a" * 40).stdout.strip() == "a" * 40
    bad = _pinned_rev(rev, "main")
    assert bad.returncode != 0 and "40-hex" in bad.stderr
    loose = _pinned_rev(rev, "main", allow="1")
    assert loose.returncode == 0 and loose.stdout.strip() == "main" and "WARN" in loose.stderr


@pytest.mark.parametrize("script", ["scripts/run_alpasim.sh", "scripts/run_alpagym.sh"])
def test_runners_use_the_shared_pinned_rev(script):
    code = code_only((ROOT / script).read_text()).replace('"', "")  # quotes dropped: the checks ignore quoting
    assert not re.search(r"^pinned_rev\(\)", code, re.M), f"{script}: use pinned_rev from scripts/cache.sh"
    if script.endswith("alpagym.sh"):
        assert "$(pinned_rev nvidia/Alpamayo-1.5-10B ${A15_REV:-})" in code, "A15_REV is not checked"
        assert "A15_REV=${A15_REV:-" not in code, "A15_REV has a default of its own"


# (script, variable) of each revision a caller can override; run_nurec.sh checks its list in one loop
CALLER_REVISIONS = [
    *(
        ("scripts/run_nurec.sh", v)
        for v in (
            "HF_DATASET_REV",
            "INSTANT_NUREC_REF",
            "INSTANT_NUREC_HF_REV",
            "AH_REF",
            "AH_HF_REV",
            "CRADIO_HF_REV",  # Asset Harvester's C-RADIO and DC-AE
            "DCAE_HF_REV",
        )
    ),
    ("scripts/run_alpasim.sh", "ALPASIM_REF"),
    ("scripts/run_alpagym.sh", "ALPAGYM_REF"),
    ("scripts/run_transfer.sh", "TRANSFER_REF"),
    ("scripts/run_transfer.sh", "HF_DATASET_REV"),
    ("scripts/run_transfer.sh", "EVALUATOR_REF"),
    ("scripts/run_cosmos3.sh", "HF_DATASET_REV"),
    ("scripts/run_cosmos3.sh", "MAP_DATASET_REV"),
    ("scripts/run_alpamayo_export.sh", "HF_DATASET_REV"),
    ("scripts/hyperpod/on_create.sh", "LCS_REF"),
    ("scripts/colmap_to_ncore.sh", "NCORE_REF"),
    ("scripts/alpamayo1_bench.sh", "RECIPES_REF"),
    ("scripts/alpamayo15_bench.sh", "RECIPES_REF"),
    ("scripts/alpamayo15_bench.sh", "A15_NOTEBOOK_REF"),
    ("scripts/alpamayo2super_bench.sh", "A2_REF"),
    ("scripts/alpamayo2super_bench.sh", "HF_DATASET_REV"),
    ("scripts/alpamayo2super_sft.sh", "RECIPES_REF"),
    ("scripts/alpamayo2super_sft.sh", "A2S_REV"),
    ("scripts/run_autolabel.sh", "HF_REVISION"),
    ("scripts/run_autolabel_train.sh", "HF_REVISION"),
]


# runners whose scripts/autolabel/params.py checks the revision: its arguments
PARAMS_CHECKED = {"scripts/run_autolabel.sh": [], "scripts/run_autolabel_train.sh": ["train"]}


@pytest.mark.parametrize("path,var", CALLER_REVISIONS)
def test_caller_revision_overrides_must_be_commits(path, var):
    """A branch or tag moves. params.py checks the autolabel value before its first use, and nothing sets it again."""
    text = code_only((ROOT / path).read_text()).replace('"', "")
    assert COMMIT.fullmatch(script_default(path, var)), f"{path}: {var} default"
    if path == "scripts/run_nurec.sh":
        loop = re.search(r"^for v in ([A-Z_ ]+); do\s+\[\[ \$\{!v\} =~ \^\[0-9a-f\]\{40\}\$ \]\]", text, re.M)
        assert loop and var in loop.group(1).split(), var
    elif path in PARAMS_CHECKED:
        args = PARAMS_CHECKED[path]
        for rev, unpinned, ok in ((script_default(path, var), "0", True), ("main", "0", False), ("main", "1", True)):
            r = run_python(
                "-I",
                ROOT / "scripts/autolabel/params.py",
                *args,
                capture_output=True,
                text=True,
                timeout=30,
                env={"PATH": "/usr/bin:/bin", var: rev, "ALLOW_UNPINNED": unpinned},
            )
            assert (r.returncode == 0) == ok and (ok or "40-hex" in r.stderr), (path, rev, unpinned, r.stderr)
        lines = text.replace("\\\n", " ").splitlines()
        call = r"params\.py" + "".join(f" {a}" for a in args) + r" \|\| fail"
        check = next(i for i, x in enumerate(lines) if re.search(call, x))
        assert f"{var}=${var}" in lines[check] and "ALLOW_UNPINNED=$ALLOW_UNPINNED" in lines[check], path
        default = next(i for i, x in enumerate(lines) if x.startswith(f"{var}=${{{var}:-"))
        assert [i for i, x in enumerate(lines) if re.fullmatch(rf"\s*{var}=\S+\s*(#.*)?", x)] == [default], path
        assert all(
            i > check for i, x in enumerate(lines) if re.search(rf"\$\{{?{var}\b", x) and i not in (default, check)
        )
    else:
        assert f"[[ ${var} =~ ^[0-9a-f]{{40}}$ ]] || [ ${{ALLOW_UNPINNED:-0}} = 1 ]" in text, (
            f"{path}: {var} not checked"
        )


def test_autolabel_and_annotation_take_a_dataset_branch_only_unpinned():
    """ALLOW_UNPINNED is in the stage's env list, so a check that passes with it never launches a runner without it."""
    from stacks.sfn_runner import stages

    al = load_module("autolabel_params_pin", ROOT / "scripts/autolabel/params.py")
    an = load_module("annotation_params_pin", ROOT / "scripts/annotation/params.py")
    rev, base = (
        pins.HF_DATASETS["nvidia/PhysicalAI-Autonomous-Vehicles-NCore"],
        {"AUTOLABEL_RUN": "01mcc5rm0000000000000000fm"},
    )
    for check in (
        al.validate,
        al.validate_train,
        an.validate,
        stages.autolabel_errors,
        stages.autolabel_train_errors,
        stages.annotation_errors,
    ):
        assert check({**base, "HF_REVISION": rev}) == [], check
        assert any("40-hex" in e for e in check({**base, "HF_REVISION": "main"})), check
        assert check({**base, "HF_REVISION": "main", "ALLOW_UNPINNED": "1"}) == [], check
    for stage in ("autolabel", "autolabel-train", "annotation"):
        assert {"HF_REVISION", "ALLOW_UNPINNED"} <= set(stages.STAGES[stage]["env"]), stage
    out = stages.validate_for("annotation", "ec2", {**base, "HF_REVISION": "main", "ALLOW_UNPINNED": "1"})
    assert "ALLOW_UNPINNED=1" in stages.user_data("annotation", bucket="b", run_id="r1", params=out["params"])


# --- script-level pins agree with the sources ------------------------------------------------------------------
def test_script_defaults_match_manifest_and_pins():
    by_repo = {m["repo_id"]: m["revision"] for m in MANIFEST["models"].values()}
    assert script_default("scripts/alpamayo1_bench.sh", "A1_REV") == by_repo["nvidia/Alpamayo-R1-10B"]
    assert script_default("scripts/alpamayo15_bench.sh", "A15_REV") == by_repo["nvidia/Alpamayo-1.5-10B"]
    assert script_default("scripts/alpamayo2super_bench.sh", "A2S_REV") == by_repo["nvidia/Alpamayo2-Super"]
    assert script_default("scripts/alpamayo2super_sft.sh", "A2S_REV") == by_repo["nvidia/Alpamayo2-Super"]
    # the 2 Super SFT has its own recipe commit: at the benches' commit its training stops when it saves the config
    recipes = {s: script_default(f"scripts/{s}.sh", "RECIPES_REF") for s in ("alpamayo15_bench", "alpamayo2super_sft")}
    assert recipes["alpamayo15_bench"] != recipes["alpamayo2super_sft"] == pins.env()["PIN_A2S_SFT_RECIPES_REF"]
    for path in ("scripts/run_nurec.sh", "scripts/run_transfer.sh", "scripts/run_cosmos3.sh"):
        assert script_default(path, "HF_DATASET_REV") == pins.HF_DATASETS["nvidia/PhysicalAI-Autonomous-Vehicles-NCore"]
    for path in ("scripts/run_autolabel.sh", "scripts/run_autolabel_train.sh"):
        assert script_default(path, "HF_REVISION") == pins.HF_DATASETS["nvidia/PhysicalAI-Autonomous-Vehicles-NCore"]
    assert (
        script_default("scripts/run_cosmos3.sh", "MAP_DATASET_REV")
        == pins.HF_DATASETS["nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"]
    )
    for path in ("scripts/alpamayo2super_bench.sh", "scripts/run_alpamayo_export.sh"):
        assert script_default(path, "HF_DATASET_REV") == pins.HF_DATASETS["nvidia/PhysicalAI-Autonomous-Vehicles"]
    # the benches' hf CLI installs are exact (tests/test_cache_supplychain.py) and never an upgrade
    for path in (
        "scripts/alpamayo1_bench.sh",
        "scripts/alpamayo15_bench.sh",
        "scripts/alpamayo2super_bench.sh",
        "scripts/alpamayo2super_sft.sh",
    ):
        assert "pip install -q -U" not in (ROOT / path).read_text(), path
    s4 = load_module("stage4_search", ROOT / "containers/search/stage4_search.py")
    assert s4._minilm_revision() == pins.HF_MODELS["sentence-transformers/all-MiniLM-L6-v2"]


def test_cosmos3_loads_the_pinned_models():
    """Cosmos-Guardrail1 is the revision that the framework loads and the licence check reads."""
    text = code_only((ROOT / "scripts/run_cosmos3.sh").read_text()).replace('"', "")
    by_repo = {m["repo_id"]: m["revision"] for m in MANIFEST["models"].values()}
    for repo in ("nvidia/Cosmos3-Nano", "nvidia/Cosmos3-Nano-Transfer-Auto", "nvidia/Cosmos-Guardrail1"):
        assert COMMIT.fullmatch(by_repo[repo]) and f"$(pinned_rev {repo})" in text, repo
    assert script_default("scripts/run_cosmos3.sh", "QWEN3GUARD_REV") == pins.QWEN3GUARD[1]
    assert f"hf_snapshot {pins.QWEN3GUARD[0]} $QWEN3GUARD_REV" in text
    gated = {e["repo"]: e["revision"] for e in pins.HF_GATED}
    assert by_repo["nvidia/Cosmos-Guardrail1"] == gated["nvidia/Cosmos-Guardrail1"]
    # the RGB VAE both models load (the framework's registry pins it in code): that one file at its pin
    assert script_default("scripts/run_cosmos3.sh", "WAN_VAE_REV") == pins.WAN22_VAE[1]
    assert f"WAN_VAE_REPO={pins.WAN22_VAE[0]}" in text and f"WAN_VAE_FILE={pins.WAN22_VAE[2]}" in text
    assert "hf_snapshot $WAN_VAE_REPO $WAN_VAE_REV $WAN_VAE_FILE" in text


def test_alpamayo_export_loads_the_pinned_models():
    """The Edge-LLM release is pinned once the pin step has written the exporter's lock."""
    path = "scripts/run_alpamayo_export.sh"
    text = code_only((ROOT / path).read_text())
    by_repo = {m["repo_id"]: m["revision"] for m in MANIFEST["models"].values()}
    assert COMMIT.fullmatch(by_repo["nvidia/Alpamayo-R1-10B"]) and "$(pinned_rev nvidia/Alpamayo-R1-10B)" in text
    assert script_default(path, "QWEN3_VL_REV") == pins.QWEN3_VL[1] and f"QWEN3_VL_REPO={pins.QWEN3_VL[0]}" in text
    assert script_default(path, "QWEN3_VL_2B_REV") == pins.QWEN3_VL_2B[1]
    assert f"QWEN3_VL_2B_REPO={pins.QWEN3_VL_2B[0]}" in text
    cc = load_module("ckpt_check", ROOT / "scripts/alpamayo_export/ckpt_check.py")
    assert set(cc.BASE_FILES) == {pins.QWEN3_VL[0], pins.QWEN3_VL_2B[0]} and cc.BASE_MODEL == pins.QWEN3_VL[0]
    assert COMMIT.fullmatch(script_default(path, "EDGE_LLM_REF")) and COMMIT.fullmatch(
        script_default(path, "ALPAMAYO_R1_REF")
    )
    lock = ROOT / "scripts/alpamayo_export/export-requirements.txt"
    if lock.exists():
        version = pins.env()["PIN_EDGE_LLM_VERSION"]
        assert re.search(rf"^tensorrt-edgellm(\[export\])?=={re.escape(version)}\s", lock.read_text(), re.M | re.I)


def test_alpamayo_export_native_build_pins():
    """CUDA and TensorRT at the exact apt versions of NVIDIA's index, CuTe DSL by its sha256 (design D5)."""
    path = "scripts/run_alpamayo_export.sh"
    text = code_only((ROOT / path).read_text())
    assert script_default(path, "CUDA_CTK_VERSION") == pins.EDGE_LLM_CUDA == "13.2"
    assert script_default(path, "CUDA_APT_VERSION") == pins.EDGE_LLM_CUDA_APT
    assert script_default(path, "CURAND_APT_VERSION") == pins.EDGE_LLM_CURAND_APT
    assert script_default(path, "TENSORRT_VERSION") == pins.EDGE_LLM_TENSORRT
    assert script_default(path, "TENSORRT_APT_VERSION") == pins.EDGE_LLM_TENSORRT_APT
    assert pins.EDGE_LLM_CUDA_APT.startswith(pins.EDGE_LLM_CUDA + ".") and pins.EDGE_LLM_CUDA_APT.endswith("-1")
    assert pins.EDGE_LLM_TENSORRT_APT == f"{pins.EDGE_LLM_TENSORRT}-1+cuda{pins.EDGE_LLM_CUDA}"
    suffix = "-" + pins.EDGE_LLM_CUDA.replace(".", "-")
    arrays = {}
    for name in ("CUDA_APT_PACKAGES", "CURAND_APT_PACKAGES", "TENSORRT_APT_PACKAGES"):
        m = re.search(rf"^{name}=\(([^)]*)\)$", text, re.M | re.S)
        arrays[name] = m.group(1).split()
    assert arrays["CUDA_APT_PACKAGES"] and all(
        p.endswith(suffix) or p.endswith(suffix + "-config-common") for p in arrays["CUDA_APT_PACKAGES"]
    )
    assert {"cuda-nvcc" + suffix, "cuda-cudart" + suffix, "cuda-nvrtc" + suffix} <= set(arrays["CUDA_APT_PACKAGES"])
    assert arrays["CURAND_APT_PACKAGES"] == ["libcurand" + suffix, "libcurand-dev" + suffix]
    major = pins.EDGE_LLM_TENSORRT.split(".")[0]  # the runtime packages carry the TensorRT major (libnvinfer11)
    assert major == "11", (
        "the pinned TensorRT major is 11: the fixes of NVIDIA's security bulletin (pins/pins.toml [apt])"
    )
    assert {f"libnvinfer{major}", f"libnvonnxparsers{major}", "libnvinfer-dev", "libnvonnxparsers-dev"} <= set(
        arrays["TENSORRT_APT_PACKAGES"]
    )
    name, sha = pins.EDGE_LLM_CUTE_DSL
    major = pins.EDGE_LLM_CUDA.split(".")[0]
    assert name == f"cutedsl_x86_64_sm_120_cuda{major}.tar.gz" and re.fullmatch(r"[0-9a-f]{64}", sha)
    assert re.search(rf"^CUTE_DSL_ARTIFACT={re.escape(name)}$", text, re.M)
    assert script_default(path, "CUTE_DSL_SHA256") == sha


def test_gated_repos_are_checked_at_the_runner_pins():
    """Each gated repository is checked at the runners' revision, on a payload file that needs the accepted licence.
    The licence name is the one of THIRD_PARTY_LICENSES.md."""
    by = {e["repo"]: e for e in pins.HF_GATED}
    transfer = ("nvidia/Cosmos-Transfer2.5-2B", "nvidia/Cosmos-Guardrail1", "nvidia/Cosmos-Predict2.5-2B")
    ncore, nurec = "nvidia/PhysicalAI-Autonomous-Vehicles-NCore", "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"
    pai = "nvidia/PhysicalAI-Autonomous-Vehicles"
    harmonizer = pins.COSMOS_PREDICT2_T2I[0]  # `launch nurec-render` (tests/test_nurec_render.py)
    omnidreams = "nvidia/omni-dreams-models"  # `launch alpasim --renderer omnidreams`
    assert set(by) == {*transfer, "nvidia/Cosmos-Reason2-8B", ncore, nurec, pai, harmonizer, omnidreams}
    licences = (ROOT / "THIRD_PARTY_LICENSES.md").read_text()
    for e in pins.HF_GATED:
        assert e["type"] in ("model", "dataset") and e["licence"] in licences, e
        assert e["payload"] and e["payload"].rsplit("/", 1)[-1] not in {"README.md", ".gitattributes", "config.json"}, e
    text = (ROOT / "scripts/run_transfer.sh").read_text()
    for repo in transfer:  # the T25_REVS record names the pin of the gated revision
        m = re.search(rf'"{re.escape(repo)}=\$(PIN_[A-Z0-9_]+)"', text)
        assert m and pins.env()[m.group(1)] == by[repo]["revision"], repo
    clip = script_default("scripts/run_nurec.sh", "CLIP_ID")
    assert by[ncore]["payload"] == f"clips/{clip}/pai_{clip}.json"
    for repo in (nurec, pai):  # the commit whose gate agreement the licence record read
        assert by[repo]["revision"] in licences, repo
    for repo in (ncore, nurec, pai):  # the runners' defaults: test_script_defaults_match_manifest_and_pins
        assert by[repo]["revision"] == pins.HF_DATASETS[repo], repo


def test_2super_inference_reads_the_pinned_dataset_and_local_weights(tmp_path):
    text = (ROOT / "scripts/alpamayo2super_bench.sh").read_text()
    (tmp_path / "physical_ai_av.py").write_text(
        "class PhysicalAIAVDatasetInterface:\n"
        "    def __init__(self, revision=None, *, cache_dir=None):\n"
        "        self.revision = revision\n"
    )
    (tmp_path / "alpamayo2_super").mkdir()
    (tmp_path / "alpamayo2_super/__init__.py").write_text("")
    # the harder case: the class imported by name at import time
    (tmp_path / "alpamayo2_super/inference_smoke.py").write_text(
        "import json, sys\n"
        "from physical_ai_av import PhysicalAIAVDatasetInterface as Interface\n"
        "def main():\n"
        "    print(json.dumps([Interface().revision, Interface('abc').revision, sys.argv[1:]]))\n"
    )
    rev = script_default("scripts/alpamayo2super_bench.sh", "HF_DATASET_REV")
    r = run_python(
        "-c",
        heredoc(text, "A2S_INFER", "PY"),
        "--model-id",
        "/ckpt",
        cwd=tmp_path,
        env={**os.environ, "HF_DATASET_REV": rev},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert f"physical_ai_av revision={rev}" in r.stdout
    assert json.loads(r.stdout.splitlines()[-1]) == [rev, "abc", ["--model-id", "/ckpt"]]
    code = code_only(text).replace("\\\n", " ").replace('"', "")  # one line per command, quotes dropped
    weights = re.search(r"--revision \$A2S_REV --local-dir (\S+)", code)
    run = next(line for line in code.splitlines() if "-c $A2S_INFER" in line)
    assert weights and f"--model-id {weights[1]}" in run and "HF_DATASET_REV=$HF_DATASET_REV" in run, run
    assert re.search(r"\btimeout \d+m\b", run), "the inference has no timeout (billing guard)"


def _hf_main(tmp_path, answer: str, call: str, **env) -> subprocess.CompletedProcess:
    """Run call after sourcing scripts/hf_token.sh; a fake curl answers answer (empty: a failed request)."""

    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    write_exe(bindir, "curl", f"echo \"$*\" >> \"{tmp_path}/curl.log\"\nprintf %s '{answer}'\n[ -n '{answer}' ]\n")
    return run_bash(
        f'. "{ROOT}/scripts/hf_token.sh"; {call}',
        env={"PATH": f"{bindir}:{os.environ['PATH']}", **env},
        capture_output=True,
        text=True,
        timeout=30,
    )


PIN, OTHER = "a" * 40, "b" * 40


@pytest.mark.parametrize(
    "answer, rc",
    [('{"sha": "%s"}' % PIN, 0), ('{"sha": "%s"}' % OTHER, 1), ("", 2), ('{"sha": "main"}', 2)],
    ids=["pinned", "moved", "no-answer", "not-a-commit"],
)
def test_hf_main_is_compares_main_on_the_hub_with_the_pin(tmp_path, answer, rc):
    r = _hf_main(tmp_path, answer, f"hf_main_is google/siglip-so400m-patch14-384 {PIN}")
    assert r.returncode == rc, r.stdout + r.stderr
    call = (tmp_path / "curl.log").read_text()
    assert "api/models/google/siglip-so400m-patch14-384/revision/main" in call and "--retry" in call
    assert "Authorization" not in call


@pytest.mark.parametrize(
    "answer, env, rc, source, line",
    [
        ('{"sha": "%s"}' % PIN, {}, 0, "hf-main-at-start", ""),
        ('{"sha": "%s"}' % OTHER, {}, 1, "hf-main-unpinned", "FAIL: main of"),
        ('{"sha": "%s"}' % OTHER, {"ALLOW_UNPINNED": "1"}, 0, "hf-main-unpinned", "WARNING: main of"),
        ("", {}, 1, "hf-main-unread", "FAIL: main of"),
        ("", {"ALLOW_UNPINNED": "1"}, 0, "hf-main-unread", "WARNING: main of"),
    ],
    ids=["pinned", "moved", "moved-unpinned", "no-answer", "no-answer-unpinned"],
)
def test_hf_main_pinned_stops_unless_main_is_the_pin(tmp_path, answer, env, rc, source, line):
    """The check at the start of a run. The source label for run.json says which case it was."""
    r = _hf_main(
        tmp_path,
        answer,
        f'hf_main_pinned google/siglip-so400m-patch14-384 {PIN} SIGLIP_REV; rc=$?; echo "rc=$rc source=$HF_MAIN_SOURCE"',
        **env,
    )
    assert f"rc={rc} source={source}" in r.stdout, r.stdout + r.stderr
    assert (line in r.stdout) if line else not [x for x in r.stdout.splitlines() if x.startswith(("FAIL", "WARNING"))]


def test_transfer_checks_the_siglip_of_its_guardrail_before_its_setup():
    text = code_only((ROOT / "scripts/run_transfer.sh").read_text())
    check = text.index('hf_main_pinned "$SIGLIP" "${PIN_SIGLIP_REV:-}" SIGLIP_REV')
    assert check < text.index('phase "setup: apt deps + uv + clone"')
    assert 'run_record model "$SIGLIP" "$HF_MAIN" "$HF_MAIN_SOURCE"' in text
    assert pins.value("SIGLIP_REV") and "SIGLIP_REV" in pins.env_file()


@pytest.mark.parametrize(
    "ref, env, rc, line",
    [
        (PIN, {}, 0, ""),
        (OTHER, {}, 1, "FAIL: the run loaded"),
        (OTHER, {"ALLOW_UNPINNED": "1"}, 0, "WARNING: the run"),
        (None, {}, 0, "WARNING: the Hugging Face cache has no refs/main"),
        (None, {"LOADED": "1"}, 1, "FAIL: the run made outputs, but"),
    ],
    ids=["pinned", "moved", "moved-unpinned", "not-loaded", "outputs-without-ref"],
)
def test_hf_loaded_pinned_checks_the_commit_that_the_load_wrote(tmp_path, ref, env, rc, line):
    """main can move between the check at the start and the load, so the refs/main it wrote must be the pin."""
    hub = tmp_path / "hub"
    if ref:
        (hub / "models--google--siglip-so400m-patch14-384/refs").mkdir(parents=True)
        (hub / "models--google--siglip-so400m-patch14-384/refs/main").write_text(ref)
    r = _hf_main(
        tmp_path,
        "",
        f'hf_loaded_pinned google/siglip-so400m-patch14-384 {PIN} SIGLIP_REV "${{LOADED:-0}}"; echo "rc=$?"',
        HF_HUB_CACHE=str(hub),
        **env,
    )
    assert f"rc={rc}" in r.stdout and ((line in r.stdout) if line else "WARNING" not in r.stdout), r.stdout + r.stderr
    text = code_only((ROOT / "scripts/run_transfer.sh").read_text())
    assert text.index('hf_loaded_pinned "$SIGLIP"') < text.index('retry3 aws s3 sync "$OUT_DIR/" "$S3/outputs/"')


# The models that compute Transfer 2.5's depth and seg controls, and their pins
VDA, SAM2, GDINO = (
    "depth-anything/Video-Depth-Anything-Small",
    "facebook/sam2-hiera-large",
    "IDEA-Research/grounding-dino-base",
)
T25_PINS = {VDA: "VIDEO_DEPTH_ANYTHING_REV", SAM2: "SAM2_REV", GDINO: "GROUNDING_DINO_REV"}
T25_CKPT = "nvidia/Cosmos-Transfer2.5-2B/general"
DEPTH_HUB = "cosmos_depth_models/video_depth_anything_vits"  # Video-Depth-Anything's own cache under HF_HOME
W = {"control_weight": 0.5}
LIDAR = "--control depth=/in/l.mp4 --control-mode only"  # the LiDAR depth of an NCore clip (NCORE_CONTROL=lidar)


def _transfer_controls(tmp_path, controls: dict, control_args: str = "", after: str = "", moved: str = "", **env):
    """run_transfer.sh's control blocks alone; the fake curl gives another commit than the pin for `moved`."""

    text = (ROOT / "scripts/run_transfer.sh").read_text()

    def block(start: str, end: str) -> str:
        return text[text.index(start) : text.index(end)]

    (tmp_path / "presets").mkdir(exist_ok=True)
    (tmp_path / "presets/p.json").write_text(json.dumps({"prompt": "p", **controls}))
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    write_exe(
        bindir,
        "curl",
        'url="${@: -1}"; echo "$url" >> "$T/curl.log"; sha=""\n'
        'case "$url" in *Video-Depth-Anything-Small/*) sha=$PIN_VIDEO_DEPTH_ANYTHING_REV ;;\n'
        "  *sam2-hiera-large/*) sha=$PIN_SAM2_REV ;; *grounding-dino-base/*) sha=$PIN_GROUNDING_DINO_REV ;; esac\n"
        f'[ -z "$T_MOVED" ] || [[ "$url" != *"/$T_MOVED/"* ]] || sha={OTHER}\n'
        'printf \'{"sha": "%s"}\' "$sha"\n',
    )
    script = (
        'set -uo pipefail\nphase() { echo "$1"; }\nrun_record() { echo "$*" >> "$T/records"; }\n'
        f'. "{ROOT}/scripts/hf_token.sh"\n'
        + block('T25_EARLY="" T25_COMPUTED=()', 'phase "setup: apt deps + uv + clone"')
        + block('T25_REVS=("nvidia/Cosmos-Transfer2.5-2B"', 'for m in "${T25_REVS[@]}"; do')
        + f"CONTROL_ARGS=({control_args})\n"
        + block('T25_LOADED=() T25_RAN=""', "# --- Resume after a Spot interruption")
        + block("T25_MODELS=(", 'resume_identity models "$v"')
        + f'echo "models=$v"\n{after}\n'
        + block('T25_RAN_COMPUTED=""', "# --- Quality gate: view_integrity first")
        + "echo DONE\n"
    )
    pinned = pins.env()
    run_env = {
        "PATH": f"{bindir}:{os.environ['PATH']}",
        **pinned,
        "TRANSFER_REF": pinned["PIN_TRANSFER_REF"],
        "MULTIVIEW": "0",
        "INPUT": "clips",
        "SCENARIO_RUN": "",
        "NCORE_CONTROL": "preset",
        "PRESETS": "p",
        "SPEC_PY": str(ROOT / "scripts/transfer_spec.py"),
        "SPEC_DIR": str(tmp_path),
        "T": str(tmp_path),
        "T_MOVED": moved,
        "HOME": str(tmp_path),
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_CACHE": str(tmp_path / "hf/hub"),
        **env,
    }
    r = run_bash(script, env=run_env, capture_output=True, text=True, timeout=60)
    rec = tmp_path / "records"
    return r, rec.read_text().splitlines() if rec.exists() else []


@pytest.mark.parametrize(
    "controls, control_args, env, records, curl, line",
    [
        ({"edge": W}, "", {}, [], [], ""),
        ({"edge": W}, LIDAR, {"INPUT": "ncore", "NCORE_CONTROL": "lidar"}, ["depth"], [], ""),
        ({"edge": W, "depth": W}, "", {}, [VDA, "blur", "depth", "seg"], [VDA], ""),
        (
            {"edge": W, "seg": {**W, "control_prompt": "car, road"}},
            "",
            {},
            [SAM2, GDINO, "blur", "depth", "seg"],
            [SAM2, GDINO],
            "",
        ),
        (
            {"edge": W, "seg": W},
            "--control depth=/in/d.mp4 --control seg=/in/s.mp4 --control-mode both",
            {"SCENARIO_RUN": "x", "SCENARIO_CONTROL": "both"},
            ["blur", "depth", "seg"],
            [],
            "",
        ),
        ({"edge": W, "depth": W}, "", {"TRANSFER_REF": "c" * 40}, [VDA, "blur", "depth", "seg"], [VDA], ""),
        ({"edge": W, "seg": W}, "", {"T_MOVED": SAM2}, [], [SAM2], f"FAIL: main of {SAM2}"),
        ({"depth": W}, "", {"T_DEPTH_FILE": "1"}, [], [], "not a download of this run"),
        ({"depth": W}, LIDAR, {}, [VDA, "depth"], [VDA], "not those checked before the setup ('depth')"),
        ({"edge": W, "depth": W}, "", {"MULTIVIEW": "1"}, [], [], ""),
    ],
    ids=[
        "edge",
        "lidar",
        "depth",
        "seg",
        "scenario-videos",
        "other-ref",
        "seg-moved",
        "depth-file",
        "inputs-differ",
        "multiview",
    ],
)
def test_transfer_records_the_control_checkpoints_and_checks_the_models_that_compute_controls(
    tmp_path, controls, control_args, env, records, curl, line
):
    """Each checkpoint goes under its own name, because pai runs diff keys models by name."""
    depth_file = tmp_path / "hf" / DEPTH_HUB / "video_depth_anything_vits.pth"
    if env.pop("T_DEPTH_FILE", ""):  # a weights file in the model's cache folder before the run
        depth_file.parent.mkdir(parents=True)
        depth_file.write_bytes(b"x")
    r, got = _transfer_controls(tmp_path, controls, control_args, **env)
    assert r.returncode == (1 if line else 0) and line in r.stdout, r.stdout + r.stderr
    pinned = pins.env()
    ours = env.get("TRANSFER_REF", pinned["PIN_TRANSFER_REF"]) == pinned["PIN_TRANSFER_REF"]
    want = []
    for name in records:
        if name in T25_PINS:
            want.append(f"model {name} {pinned['PIN_' + T25_PINS[name]]} hf-main-at-start")
        elif ours:
            rev = pinned[f"PIN_COSMOS_TRANSFER25_{name.upper()}_REV"]
            want.append(f"model {T25_CKPT}/{name} {rev} hf-pinned-by-transfer2.5")
        else:
            want.append(f"model {T25_CKPT}/{name}  unknown-for-this-TRANSFER_REF")
    assert got == want, r.stdout
    calls = (tmp_path / "curl.log").read_text().split() if curl else []
    assert calls == [f"https://huggingface.co/api/models/{m}/revision/main" for m in curl]
    if not line:
        models = r.stdout.split("models=", 1)[1].splitlines()[0]
        assert (models != "") == ours, models
        assert all(w.split(" ")[1] + "=" + w.split(" ")[2] in models for w in want if ours), models


def test_transfer_checks_the_control_models_on_the_hub_before_the_setup():
    """A moved main or a silent Hub stops the run before the billed setup."""
    text = code_only((ROOT / "scripts/run_transfer.sh").read_text())
    setup = text.index('phase "setup: apt deps + uv + clone"')
    for early in ('hf_main_pinned "$SIGLIP"', 'phase "fetch presets: $PRESETS"', 'hf_main_pinned "$repo"'):
        assert text.index(early) < setup, early
    for late in ("|| scenario_input", "prepare_ncore_input\n", 'T25_LOADED=() T25_RAN=""'):
        assert text.index(late) > setup, late


@pytest.mark.parametrize(
    "ran, refs, rc, line",
    [
        (",p", {VDA: (DEPTH_HUB, "pin"), SAM2: ("hub", "pin"), GDINO: ("hub", "pin")}, 0, ""),
        (",p", {VDA: ("hub", "pin"), SAM2: ("hub", "pin"), GDINO: ("hub", "pin")}, 1, f"no refs/main of {VDA}"),
        (
            ",p",
            {VDA: (DEPTH_HUB, "pin"), SAM2: ("hub", "moved"), GDINO: ("hub", "pin")},
            1,
            f"the run loaded {SAM2} at",
        ),
        ("", {}, 0, "WARNING: the Hugging Face cache has no refs/main"),
    ],
    ids=["pinned", "depth-in-the-default-cache", "sam2-moved", "not-run"],
)
def test_transfer_checks_the_commit_that_each_control_model_loaded_before_the_upload(tmp_path, ran, refs, rc, line):
    """A preset that exited 0 loaded the models, so a missing ref stops the run; one that did not run warns."""
    pinned = pins.env()
    for repo, (folder, which) in refs.items():
        ref = tmp_path / "hf" / folder / f"models--{repo.replace('/', '--')}/refs/main"
        ref.parent.mkdir(parents=True)
        ref.write_text(pinned["PIN_" + T25_PINS[repo]] if which == "pin" else OTHER)
    r, got = _transfer_controls(tmp_path, {"edge": W, "depth": W, "seg": W}, after=f'T25_RAN="{ran}"')
    assert ("DONE" in r.stdout) == (rc == 0) and line in r.stdout, r.stdout + r.stderr
    if rc == 0 and ran:
        for repo, param in ((VDA, "video_depth_anything"), (SAM2, "sam2"), (GDINO, "grounding_dino")):
            assert f"param {param}_loaded {pinned['PIN_' + T25_PINS[repo]]}" in got, got
    text = code_only((ROOT / "scripts/run_transfer.sh").read_text())
    assert text.index('T25_RAN_COMPUTED=""') < text.index('retry3 aws s3 sync "$OUT_DIR/" "$S3/outputs/"')


def test_2super_sft_downloads_the_cameras_of_its_eval_and_reports_a_failed_eval(tmp_path):
    """download_pai.py takes one chunk range a call. A failed evaluation keeps the exit code of a failed training."""
    text = (ROOT / "scripts/alpamayo2super_sft.sh").read_text()
    block = text[text.index("pai_chunks() {") : text.index("T_DL=$((")]
    write_exe(tmp_path, "python", 'echo "$*"\n')
    head = f'export PATH={tmp_path}:"$PATH" PAI_DIR=/d EVAL=$1; die() {{ echo "DIE $1"; exit 1; }}\n'
    for word, want in (("", ["0-1"]), ("eval", ["0-1", "99-100"])):
        r = run_bash(head + block, word, capture_output=True, text=True, timeout=30)
        calls = r.stdout.splitlines()
        assert [c.split("--chunk-ids ")[1].split()[0] for c in calls] == want, r.stdout + r.stderr
        assert [c.count(" camera_") - 1 for c in calls] == [1, 7][: len(want)], calls  # camera_intrinsics is not one
    check = next(x for x in text.splitlines() if "FAIL: eval rc=" in x)
    for rc, eval_rc, ade, want in (
        ("0", "0", "1.0", "0"),
        ("0", "1", "", "1"),
        ("0", "0", "", "1"),
        ("7", "1", "", "7"),
    ):
        script = f'phase() {{ :; }}; RC={rc} EVAL_RC={eval_rc} EVAL_ADE={ade}\n{check}\necho "$RC"\n'
        r = run_bash(script, capture_output=True, text=True, timeout=30)
        assert r.stdout.strip() == want, (rc, eval_rc, ade, r.stdout, r.stderr)

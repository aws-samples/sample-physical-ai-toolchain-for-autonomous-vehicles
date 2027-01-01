"""The Stage 3b caption image and the data-lake list of the cache fill (caption.Dockerfile, pins/cache.json). The
Dockerfile keeps the rules of THIRD_PARTY_LICENSES.md. Stubs replace curl, git and uv: no Docker, network or AWS."""

from __future__ import annotations

import hashlib
import io
import json
import platform
import re
import shutil
import sys
import tarfile

import pytest

from helpers import ROOT, SETTINGS_ENV, pins_env, run_bash, write_exe
from stacks import layout as L
from stacks import pins

DOCKERFILE = ROOT / pins.CAPTION_IMAGE_FILES["caption.Dockerfile"]
PINS = pins_env()
# The job's code is not in the image, so it never moves the tag
JOB_FILES = ("containers/curation/caption.py", "containers/curation/run_caption.sh")


def _instructions(text: str) -> list[str]:
    """The Dockerfile's instructions, each continued line joined, without comment lines."""
    out, cur = [], ""
    for line in text.splitlines():
        if not cur and (not line.strip() or line.lstrip().startswith("#")):
            continue
        cur += line[:-1] + " " if line.endswith("\\") else line
        if not line.endswith("\\"):
            out.append(cur.strip())
            cur = ""
    return out


INSTRUCTIONS = _instructions(DOCKERFILE.read_text())


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_tag_is_a_key_of_the_base_the_pins_of_the_build_and_its_files(tmp_path):
    img = pins.caption_image()
    assert img["repo"] == pins.CAPTION_IMAGE_REPO == "pai-auto/cache/caption"
    assert re.fullmatch(r"[0-9a-f]{12}", img["tag"]) and img["base"] == pins.PYTHON_312_SLIM
    assert set(pins.CAPTION_IMAGE_PINS) == {
        "UV_VERSION",
        "UV_SHA256",
        "COSMOS_FRAMEWORK_REF",
        "GUARDRAIL1_REV",
        "CAPTION_IMAGE_GROUP",
    }
    assert img["args"] == {f"PIN_{n}": pins.value(n) for n in pins.CAPTION_IMAGE_PINS}
    assert img["args"]["PIN_CAPTION_IMAGE_GROUP"] == pins.CAPTION_IMAGE_GROUP
    assert img["files"] == {n: _sha256(ROOT / p) for n, p in pins.CAPTION_IMAGE_FILES.items()}
    tag = pins.caption_tag(img["base"], img["args"], img["files"])
    assert tag == img["tag"]
    # the base digest, each build pin (the CUDA group too) and each build file move the tag
    digest = img["base"].rsplit("@sha256:", 1)[1]
    assert pins.caption_tag(img["base"].replace(digest, "0" * 64), img["args"], img["files"]) != tag
    for k, v in img["args"].items():
        assert pins.caption_tag(img["base"], {**img["args"], k: v + "0"}, img["files"]) != tag, k
    for n in img["files"]:
        assert pins.caption_tag(img["base"], img["args"], {**img["files"], n: "0" * 64}) != tag, n
    # a copy gives the same tag; a build file change moves it, a job code change does not
    root = tmp_path / "repo"
    for rel in (*pins.CAPTION_IMAGE_FILES.values(), *JOB_FILES):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, root / rel)
    assert pins.caption_image(root)["tag"] == tag
    for rel in JOB_FILES:
        (root / rel).write_text((ROOT / rel).read_text() + "\n# another line\n")
        assert pins.caption_image(root)["tag"] == tag, rel
    for rel in pins.CAPTION_IMAGE_FILES.values():
        (root / rel).write_text((ROOT / rel).read_text() + "\n# another line\n")
        assert pins.caption_image(root)["tag"] != tag, rel
        shutil.copyfile(ROOT / rel, root / rel)


def test_the_dockerfile_keeps_the_rules_of_the_image():
    """One base by digest, only the build files: no token, Hugging Face download, model, word list or CUDA call. The
    utility capability is for the nvidia-smi of the job's driver check. No rm removes a licence file."""
    words = [i.split(None, 1) for i in INSTRUCTIONS]
    assert [w for w in words if w[0] == "FROM"] == [["FROM", "${BASE_IMAGE}"]]
    assert "@sha256:" in pins.caption_image()["base"]
    assert {w[1].split("=")[0] for w in words if w[0] == "ARG"} == {
        "BASE_IMAGE",
        "CAPTION_IMAGE_TAG",
        *pins.caption_image()["args"],
    }
    assert ["ENV", "NVIDIA_DRIVER_CAPABILITIES=compute,utility"] in words
    assert not [w for w in words if w[0] == "ADD"]
    copied = {s for w in words if w[0] == "COPY" for s in w[1].split()[:-1]}
    assert copied | {"caption.Dockerfile"} == set(pins.CAPTION_IMAGE_FILES)
    code = "\n".join(INSTRUCTIONS)
    for word in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "huggingface.co",
        "hf download",
        "huggingface-cli",
        "snapshot_download",
        "hf_hub_download",
        "text_guard_setup",  # the word lists and Qwen3Guard: the job's setup, never the build's
        "Qwen3Guard",
        "Cosmos-Reason1",
        "blocklist",
        "torch.cuda",
        "nvidia-smi",
        "nvidia/cuda",
        "nvcr.io",
    ):
        assert word not in code, word
    assert "text_guard_env" in code
    removed = [t for args in re.findall(r"\brm\s+((?:-\w+\s+)*[^;&|]+)", code) for t in args.split() if t[0] != "-"]
    assert removed, "no rm found: the pattern no longer reads the Dockerfile"
    for t in removed:
        assert not re.search(r"/usr/share/doc|dist-info|LICENSE|NOTICE|ATTRIBUTIONS|licenses|cosmos-framework", t), t


# --- the build step, with stubs of curl, git and uv ----------------------------------------------------------------
UV = """[ "$1" != --version ] || { echo "uv $FAKE_UV_VERSION (stub)"; exit 0; }
echo "$*" >> "$LOGS/uv"
case " $* " in
  *" --project "*) mkdir -p "$UV_PROJECT_ENVIRONMENT" "$UV_CACHE_DIR" ;;
  *" sync "*) mkdir -p .venv/bin "$UV_CACHE_DIR" && ln -s "$PYTHON3" .venv/bin/python ;;
esac
"""
GIT = """echo "$*" >> "$LOGS/git"
if [ "$1" = init ]; then mkdir -p "$3"; exit 0; fi
d=$2; shift 2
case "$1" in
  -c) g="$d/cosmos_framework/auxiliary/guardrail/common"; mkdir -p "$g"
      echo "GUARDRAIL1_CHECKPOINT = '$PIN_GUARDRAIL1_REV'" > "$g/core.py" ;;
  rev-parse) echo "$PIN_COSMOS_FRAMEWORK_REF" ;;
esac
"""
CURL = """out="" url=""
while [ $# -gt 0 ]; do case "$1" in -o) out=$2; shift 2 ;; *) url=$1; shift ;; esac; done
echo "$url" >> "$LOGS/curl"
cp "$FAKE_UV_TGZ" "$out"
"""
APT = "git=1:2.47.3-0+deb13u1 curl=8.14.1-2 ca-certificates=20250419 procps=2:4.0.4-9"
# The build checks the archive with sha256sum (GNU coreutils; /sbin on macOS)
SHA256SUM = shutil.which("sha256sum") or shutil.which("sha256sum", path="/sbin:/usr/sbin")
needs_sha256sum = pytest.mark.skipif(SHA256SUM is None, reason="needs sha256sum (the build's check of the uv archive)")


def _uv_archive(path) -> str:
    """Writes a uv-x86_64-unknown-linux-gnu.tar.gz of the stub uv and uvx. Returns its sha256."""
    with tarfile.open(path, "w:gz") as tar:
        for name in ("uv", "uvx"):
            body = ("#!/bin/bash\n" + UV).encode()
            info = tarfile.TarInfo(f"uv-x86_64-unknown-linux-gnu/{name}")
            info.size, info.mode = len(body), 0o755
            tar.addfile(info, io.BytesIO(body))
    return _sha256(path)


def _build(tmp_path, **env):
    """Runs the text_guard_env RUN in a folder for /opt/pai-caption, with the build args and no other pin."""
    (run,) = [i[4:] for i in INSTRUCTIONS if i.startswith("RUN ") and "text_guard_env" in i]
    opt, logs, stubs = tmp_path / "opt", tmp_path / "logs", tmp_path / "stubs"
    for d in (opt, logs, stubs):
        d.mkdir()
    for name in ("text_guard.sh", "text_guard.py"):
        shutil.copyfile(ROOT / pins.CAPTION_IMAGE_FILES[name], opt / name)
    write_exe(stubs, "curl", CURL)
    write_exe(stubs, "git", GIT)
    write_exe(stubs, "timeout", 'shift; exec "$@"\n')
    write_exe(stubs, "uname", "echo x86_64\n")
    write_exe(stubs, "dpkg-query", f"printf '%s ' {APT}\n")
    write_exe(stubs, "python3", 'exec "$PYTHON3" "$@"\n')
    (stubs / "sha256sum").symlink_to(SHA256SUM)  # the real check of the archive
    img = pins.caption_image()
    full = {
        **SETTINGS_ENV,
        "PATH": f"{stubs}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "LOGS": str(logs),
        "OPT": str(opt),
        "PYTHON3": sys.executable,
        "FAKE_UV_VERSION": PINS["PIN_UV_VERSION"],
        "FAKE_UV_TGZ": str(tmp_path / "uv.tar.gz"),
        "BASE_IMAGE": img["base"],
        "CAPTION_IMAGE_TAG": img["tag"],
        **img["args"],
        "PIN_UV_SHA256": _uv_archive(tmp_path / "uv.tar.gz"),
        **env,
    }
    # As SHELL ["/bin/bash", "-o", "pipefail", "-c"]. $OPT is the folder of the COPY
    script = "set -o pipefail\n" + run.replace("/opt/pai-caption", '"$OPT"') + "\n"
    r = run_bash(script, capture_output=True, text=True, timeout=120, env=full)
    return r, opt, logs


@needs_sha256sum
def test_the_build_makes_an_environment_that_the_job_takes_as_tg_prebuilt(tmp_path):
    """The build keeps no download cache of its sync, and image.json records the build's inputs."""
    r, opt, logs = _build(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    v = PINS["PIN_UV_VERSION"]
    assert (logs / "curl").read_text().split() == [
        f"https://github.com/astral-sh/uv/releases/download/{v}/uv-x86_64-unknown-linux-gnu.tar.gz"
    ]
    # uv runs only the two locked syncs (the framework, its hf CLI): no uvx and no Hugging Face download
    syncs = (logs / "uv").read_text().splitlines()
    assert len(syncs) == 2 and all(c.startswith("sync ") and "--locked" in c for c in syncs), syncs
    assert not [c for c in syncs if "huggingface" in c or "snapshot" in c], syncs
    env = opt / "text-guard"
    built = run_bash(
        '. "$1"; tg_built "$2"',
        opt / "text_guard.sh",
        env,
        capture_output=True,
        text=True,
        timeout=30,
        env={**SETTINGS_ENV, "PATH": "/usr/bin:/bin"},
    )
    assert built.stdout.strip() == pins.CAPTION_IMAGE_GROUP, built.stderr
    assert not (env / "uv-cache").exists() and (env / "uv-cache-hf").is_dir()
    img = pins.caption_image()
    assert json.loads((opt / "image.json").read_text()) == {
        "tag": img["tag"],
        "base": pins.PYTHON_312_SLIM,
        "group": pins.CAPTION_IMAGE_GROUP,
        "framework_ref": PINS["PIN_COSMOS_FRAMEWORK_REF"],
        "uv": v,
        "python": platform.python_version(),
        "apt": APT.split(),
    }
    assert not [p for p in env.rglob("*") if "Guardrail1" in p.name or "Qwen3Guard" in p.name or p.name == "hf"]


@needs_sha256sum
@pytest.mark.parametrize(
    "env, said",
    [
        ({"PIN_UV_SHA256": "0" * 64}, "FAILED"),
        ({"CAPTION_IMAGE_TAG": ""}, "build args of lake_cache_manifest.json"),
        ({"PIN_UV_SHA256": ""}, "build args of lake_cache_manifest.json"),
        # a base by tag only: the build stops (the licence rule: the base by digest)
        ({"BASE_IMAGE": pins.PYTHON_312_SLIM.split("@", 1)[0]}, "build args of lake_cache_manifest.json"),
    ],
)
def test_the_build_stops_on_an_archive_that_is_not_the_pinned_uv_or_without_its_args(tmp_path, env, said):
    r, opt, logs = _build(tmp_path, **env)
    assert r.returncode != 0 and said in r.stdout + r.stderr, r.stdout + r.stderr
    assert not (logs / "git").exists() and not (opt / "image.json").exists()
    assert not (opt / "text-guard").exists()


# --- the data-lake list -------------------------------------------------------------------------------------------
def test_the_lake_list_is_pinned_and_no_key_is_on_both_sides(monkeypatch):
    """Each model is one tar at its model_rev key, with its fill marker; the GPU render has no lake section."""
    lake, gpu = pins.lake_manifest(), pins.cache_manifest()
    assert lake["default_models"] and set(lake["default_models"]) <= set(lake["models"])
    assert not set(lake["models"]) & set(gpu["models"]) and pins.LAKE not in gpu
    for key, m in lake["models"].items():
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"]) and re.fullmatch(r"nvidia/[\w.-]+", m["repo_id"]), key
        assert L.parse_key("datalake", m["key"])["template"] == "model_rev" and m["key"].endswith(".tar"), key
        assert m["marker"] == L.fill_marker_key(key, m["revision"], "datalake"), key
    assert lake["images"]["caption"] == pins.caption_image()
    assert lake["buildkit_image"] == gpu["buildkit_image"]
    doc = json.loads((ROOT / "pins/cache.json").read_text())
    both = json.loads(json.dumps(doc))
    both["lake"]["models"]["cosmos_guardrail1"] = doc["lake"]["models"]["cosmos_guardrail1_lists"]
    monkeypatch.setattr(pins, "_cache_json", lambda: both)
    with pytest.raises(ValueError, match="cosmos_guardrail1 is a model of both sides"):
        pins.lake_manifest()
    two = json.loads(json.dumps(doc))
    two["lake"]["models"]["cosmos_guardrail1_lists"]["include"] = ["blocklist/*", "other/*"]
    monkeypatch.setattr(pins, "_cache_json", lambda: two)
    with pytest.raises(ValueError, match="names 2 folders, not 1"):
        pins.lake_manifest()

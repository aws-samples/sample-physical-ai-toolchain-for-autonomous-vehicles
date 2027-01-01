"""The scenario preview image (scripts/scenario/Dockerfile) and its build by the GPU-side fill, offline with stubs.

The fill pushes only to the list's repository and refuses any image but its two pinned bases.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess

from helpers import ROOT
from stacks import pins
from test_cache_fill_lake import BUCKET, _calls, lake  # noqa: F401  (lake: the fixture of the fill's stubs)
from test_caption_image import _instructions

DOCKERFILE = ROOT / pins.SCENARIO_IMAGE_FILES["Dockerfile"]
LOCK = ROOT / pins.SCENARIO_IMAGE_FILES["requirements.txt"]


def _stages(text: str) -> list[list[str]]:
    """The instructions of each stage, without ARG lines (a stage declares its build args, the shell function has
    none)."""
    out: list[list[str]] = []
    for ins in _instructions(text):
        if ins.startswith("FROM "):
            out.append([])
        if not ins.startswith("ARG "):
            out[-1].append(ins)
    return out


def test_esmini_is_built_as_openscenario_sh_builds_it():
    names = {"PIN_UBUNTU_2204": "${PIN_UBUNTU_2204}", "PIN_ESMINI_REF": "$PIN_ESMINI_REF"}
    rendered = subprocess.run(
        ["bash", "-c", '. "$1"; openscenario_dockerfile', "_", str(ROOT / "scripts/openscenario.sh")],
        capture_output=True,
        text=True,
        env={**os.environ, **names, "PIN_ESMINI_FMT_REF": "$PIN_ESMINI_FMT_REF"},
        timeout=30,
        check=True,
    ).stdout
    want = _stages(rendered)[0]
    assert want[0] == "FROM ${PIN_UBUNTU_2204} AS build" and any("--network=none cmake -S" in i for i in want)
    assert _stages(DOCKERFILE.read_text())[0] == want


def test_the_run_stage_is_the_pinned_base_with_the_hash_lock_and_no_root():
    build, run = _stages(DOCKERFILE.read_text())
    assert run[0] == "FROM ${BASE_IMAGE}" and run[-1] == "USER 65534"
    assert [i for i in run if "--from=" in i] == ["COPY --from=build /esmini /usr/local/bin/esmini"]
    (pip,) = [i for i in run if "pip install" in i]
    assert "--require-hashes --only-binary=:all: -r /tmp/requirements.txt" in pip
    # the lock holds each version of the pip set, every requirement with its hashes
    lock = LOCK.read_text()
    assert all(f"\n{r} " in lock or f"\n{r}\n" in lock for r in pins._pip("scenario"))
    reqs = re.findall(r"^([a-z0-9-]+)==\S+ \\\n(?:\s+--hash=sha256:[0-9a-f]{64}(?: \\)?\n)+", lock, re.M)
    assert len(reqs) == len(re.findall(r"^[a-z0-9-]+==", lock, re.M)) > len(pins._pip("scenario"))


def test_the_tag_is_a_key_of_the_base_the_build_pins_and_the_files():
    img = pins.scenario_image()
    assert img["repo"] == pins.SCENARIO_IMAGE_REPO and img["base"] == pins.PYTHON_312_SLIM
    assert img["stages"] == {"build": "PIN_UBUNTU_2204"}
    assert img["args"] == {f"PIN_{n}": pins.value(n) for n in ("UBUNTU_2204", "ESMINI_REF", "ESMINI_FMT_REF")}
    assert img["files"] == {
        n: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for n, p in pins.SCENARIO_IMAGE_FILES.items()
    }
    assert img["tag"] == pins.caption_tag(img["base"], img["args"], img["files"])
    assert pins.cache_manifest()["images"]["scenario"] == img
    for k in img["args"]:
        assert pins.caption_tag(img["base"], {**img["args"], k: "x"}, img["files"]) != img["tag"], k


def _gpu_side(lk, dockerfile: str | None = None) -> dict:
    """The GPU side's code/scripts/ in the fake bucket. dockerfile: another Dockerfile, which the list names."""
    code = lk.bucket / "code/scripts"
    (code / "scenario").mkdir(parents=True)
    (code / "pins.env").write_text(pins.env_file())
    m = pins.cache_manifest()
    for name, rel in pins.SCENARIO_IMAGE_FILES.items():
        (code / "scenario" / name).write_bytes((ROOT / rel).read_bytes())
    if dockerfile is not None:
        (code / "scenario/Dockerfile").write_text(dockerfile)
        img = m["images"]["scenario"]
        img["files"]["Dockerfile"] = hashlib.sha256(dockerfile.encode()).hexdigest()
        img["tag"] = pins.caption_tag(img["base"], img["args"], img["files"])
    (code / "cache_manifest.json").write_text(json.dumps(m))
    return m["images"]["scenario"]


def test_the_fill_builds_the_scenario_image_from_its_checked_files_without_a_token(lake):  # noqa: F811
    img = _gpu_side(lake)
    r = lake.run(SIDE="gpu", FILL="scenario")
    assert r.returncode == 0, r.stdout + r.stderr
    (build,) = [c for c in _calls(lake) if c.startswith("docker buildx build ")]
    words = build.split()
    args = [words[i + 1] for i, w in enumerate(words) if w == "--build-arg"]
    assert args == [
        f"BASE_IMAGE={pins.PYTHON_312_SLIM}",
        f"SCENARIO_IMAGE_TAG={img['tag']}",
        *(f"{k}={v}" for k, v in sorted(img["args"].items())),
    ]
    assert words[words.index("-t") + 1].endswith(f".amazonaws.com/{pins.SCENARIO_IMAGE_REPO}:{img['tag']}")
    assert build.endswith(" token-env:") and sorted((lake.calls.parent / "calls.log.context").read_text().split()) == [
        "Dockerfile",
        "requirements.txt",
    ]
    assert f"s3 cp s3://{BUCKET}/code/scripts/scenario/Dockerfile " in lake.log.read_text()


def test_the_fill_refuses_a_scenario_image_that_takes_another_image(lake):  # noqa: F811
    text = DOCKERFILE.read_text()
    _gpu_side(lake, text.replace("COPY --from=build ", "COPY --from=busybox "))
    r = lake.run(SIDE="gpu", FILL="scenario")
    assert r.returncode == 2 and "takes an image other than ${BASE_IMAGE} and its build stages" in r.stdout + r.stderr
    assert not [c for c in _calls(lake) if c.startswith("docker ")]

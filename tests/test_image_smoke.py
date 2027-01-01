"""tools/image_smoke.py and .github/workflows/image-smoke.yml: a smoke run of every Batch job on the pinned Python
image."""

import re
from pathlib import Path

import yaml

from helpers import load_module
from stacks import pins

ROOT = Path(__file__).resolve().parent.parent
smoke = load_module("image_smoke", ROOT / "tools/image_smoke.py")


def test_the_plan_covers_every_job_on_the_python_image_with_its_install_and_code(full_asm):
    jobs = smoke.plan()
    want = {
        lid
        for tpl in full_asm.templates.values()
        for lid, r in tpl.get("Resources", {}).items()
        if r["Type"] == "AWS::Batch::JobDefinition"
        and r["Properties"].get("ContainerProperties", {}).get("Image") == pins.PYTHON_312_SLIM
    }
    assert {j["id"] for j in jobs} == want and len(want) >= 8
    for j in jobs:
        for step in j["install"].split(" && "):
            words = step.split()[2:]  # after "pip install"
            assert words and all(
                w in ("-q", "--index-url") or re.fullmatch(r"[\w.-]+==[\w.+-]+", w) or w.startswith("https://")
                for w in words
            ), (j["id"], step)
        assert all(src and Path(src).exists() for _, src in j["files"]), j["id"]
    python_jobs = [j for j in jobs if j["imports"]]
    assert {"QcJobDef", "SplitJobDef", "OuterJobDef"} <= {re.sub(r"[0-9A-F]{8}$", "", j["id"]) for j in python_jobs}
    for j in python_jobs:  # a file that the job downloads, or one in its code zip
        targets = [t for t, _ in j["files"]]
        assert all(i in targets or any(i.startswith(t + "/") for t in targets) for i in j["imports"]), j["id"]


def test_a_run_mounts_the_code_read_only_and_fails_when_a_job_fails(tmp_path):
    log = tmp_path / "docker.log"
    fake = tmp_path / "docker"
    fake.write_text(f'#!/bin/bash\necho "$@" >> {log}\n[[ "$*" != *fail-me* ]]\n')
    fake.chmod(0o755)
    src = tmp_path / "qc.py"
    src.write_text("")
    job = {
        "id": "QcJobDef",
        "stack": "S",
        "image": pins.PYTHON_312_SLIM,
        "install": "pip install -q av==1",
        "files": [["/opt/job/qc.py", str(src)]],
        "imports": ["/opt/job/qc.py"],
    }
    assert smoke.run([job], str(fake), "linux/amd64") == 0
    args = log.read_text()
    assert "--platform linux/amd64 -v " in args and ":/smoke:ro " + pins.PYTHON_312_SLIM in args
    assert (
        "pip install -q av==1 && mkdir -p /opt/job && cp -r /smoke/f0 /opt/job/qc.py && python3 -I /smoke/importer.py /opt/job/qc.py"
        in args
    )
    assert smoke.run([job, {**job, "id": "fail-me", "install": "pip install fail-me==1"}], str(fake), "x") == 1


def test_the_workflow_installs_the_dev_lock_and_runs_the_check():
    wf = yaml.safe_load((ROOT / ".github/workflows/image-smoke.yml").read_text())
    runs = [s["run"] for s in wf["jobs"]["image-smoke"]["steps"] if "run" in s]
    assert runs[-2:] == [
        "pip install --require-hashes --only-binary :all: -r requirements-dev-lock.txt",
        "python3 -I tools/image_smoke.py run",
    ]

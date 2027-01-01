#!/usr/bin/env python3
"""image_smoke.py: each Batch job on a pinned public Python image installs its pip pins and imports its code in that
image (.github/workflows/image-smoke.yml).

  python3 -I tools/image_smoke.py plan [--json]                   the jobs, from a synth of app.py (offline)
  python3 -I tools/image_smoke.py run [--docker D] [--platform P] [--job ID]...
                                                                  docker run per job: exit 1 if one fails

The jobs come from the templates of tests/cfn.py (every gate on), so the check reads what a deploy would run:
- the image: the job definitions whose image is pins.PYTHON_312_SLIM (the Fargate jobs of PhysicalAiAutoIngest,
  the CPU jobs of PhysicalAiAutoOrchestration and PhysicalAiAutoSearch, the GPU anonymise job);
- the install: the job command's leading `pip install` steps, word for word (a Dependabot move of a pin that has no
  wheel for the image, or that pip cannot resolve, fails here and not after a deploy);
- the code: the files that the command downloads from its stack's code prefix (the BucketDeployment's assets of the
  synth) or the code zip of CODE_KEY. Each Python file of a job whose command runs python3 is imported, as a module
  and not as __main__, after the install. A job that runs a shell script installs more itself (its runner's sets on
  the GPU host), so only its install is checked.
The NGC images and the images that the stacks or the fills build (the caption image of the data-lake fill) are out of
scope (licence; their builds run in the account).
Needs the development environment (aws_cdk, for the synth) and Docker with network access to pull the image and
PyPI. Standard library only otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_DOWNLOAD = re.compile(r"download_file\(os\.environ\['\w+'\],'([\w./-]+)','(/tmp/[\w.-]+)'\)")
_S3_CP = re.compile(r'aws s3 cp "s3://\$\w+/([\w./-]+)" ([\w./-]+)')
_ENTRY = re.compile(r"(?:^|&& )(?:exec )?(python3|bash)(?: -I)? (/tmp/[\w./-]+|/opt/[\w./-]+|/home/ubuntu/[\w./-]+)")
# The unzip folder of a code asset's job (stacks/orchestration_stack.py code_command)
_EXTRACT = re.compile(r"\.extractall\('(/[\w./-]+)'\)")
# Each file as a module under its stem, its folder first on sys.path (its siblings), as the job loads it. No __main__:
# no job starts
IMPORTER = r"""
import importlib.util, os, sys
for path in sys.argv[1:]:
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    print("imported", path)
"""


def _container(props: dict) -> dict:
    return props.get("ContainerProperties") or {}


def plan() -> list[dict]:
    """[{"id", "stack", "image", "install", "files": [[target, source]], "imports": [target]}] of the jobs on the
    pinned Python image. source is a path in the synth's assets; the synth's folder lives until the process exits."""
    sys.path[:0] = [str(ROOT / "tests"), str(ROOT)]
    import cfn  # noqa: PLC0415 (tests/cfn.py: the synth helper of the test suite)
    from stacks import pins  # noqa: PLC0415

    asm = cfn.synth(cfn.ALL_FLAGS)
    out = Path(asm.outdir)
    jobs = []
    for stack, tpl in sorted(asm.templates.items()):
        res = tpl.get("Resources", {})
        trees = {}  # the code prefix of a BucketDeployment -> its asset folders
        for r in res.values():
            if r["Type"] == "Custom::CDKBucketDeployment" and isinstance(
                r["Properties"].get("DestinationBucketKeyPrefix"), str
            ):
                trees[r["Properties"]["DestinationBucketKeyPrefix"]] = [
                    out / f"asset.{k.removesuffix('.zip')}" for k in r["Properties"]["SourceObjectKeys"]
                ]
        for lid, r in sorted(res.items()):
            c = _container(r["Properties"]) if r["Type"] == "AWS::Batch::JobDefinition" else {}
            if c.get("Image") != pins.PYTHON_312_SLIM:
                continue
            cmd = c["Command"][2]
            steps = [s.strip() for s in cmd.split("&&")]
            install = []
            for s in steps:
                if "pip install" not in s:
                    break
                install.append(s[s.index("pip install") :])
            env = {e["Name"]: e["Value"] for e in c.get("Environment", []) if isinstance(e.get("Value"), str)}
            files = []
            for key, target in [*_DOWNLOAD.findall(cmd), *_S3_CP.findall(cmd)]:
                prefix = next((p for p in trees if key.startswith(p)), None)
                src = next(
                    (
                        d / key.removeprefix(prefix)
                        for d in trees.get(prefix, [])
                        if (d / key.removeprefix(prefix)).is_file()
                    ),
                    None,
                )
                files.append([target, str(src) if src else None])
            if "CODE_KEY" in env:
                code = _EXTRACT.search(cmd)
                if not code:
                    raise SystemExit(f"{stack} {lid}: the command does not unzip the code of CODE_KEY (extractall)")
                files.append([code[1], str(out / f"asset.{env['CODE_KEY'].removesuffix('.zip')}")])
            entry = _ENTRY.search(cmd)
            imports = []
            if entry and entry.group(1) == "python3":
                imports = [t for t, _ in files if t.endswith(".py")] or [entry.group(2)]
            else:
                files = []  # a shell runner: its install only (its files and models need the job's bucket)
            jobs.append(
                {
                    "id": lid,
                    "stack": stack,
                    "image": c["Image"],
                    "install": " && ".join(install),
                    "files": files,
                    "imports": imports,
                }
            )
    return jobs


def run(jobs: list[dict], docker: str, platform: str) -> int:
    failed = []
    for job in jobs:
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            (stage / "importer.py").write_text(IMPORTER)
            copies = []
            for i, (target, src) in enumerate(job["files"]):
                if src is None:
                    print(f"FAIL {job['stack']} {job['id']}: {target} is not in the synth's assets")
                    failed.append(job["id"])
                    break
                name = f"f{i}"
                (shutil.copytree if Path(src).is_dir() else shutil.copyfile)(src, stage / name)
                copies.append(f"mkdir -p {Path(target).parent} && cp -r /smoke/{name} {target}")
            else:
                script = " && ".join(
                    [
                        job["install"] or "true",
                        *copies,
                        *(["python3 -I /smoke/importer.py " + " ".join(job["imports"])] if job["imports"] else []),
                    ]
                )
                cmd = [
                    docker,
                    "run",
                    "--rm",
                    "--platform",
                    platform,
                    "-v",
                    f"{stage}:/smoke:ro",
                    job["image"],
                    "bash",
                    "-ec",
                    script,
                ]
                print(f"== {job['stack']} {job['id']}", flush=True)
                # nosemgrep: dangerous-subprocess-use-audit - argv list from the repository's own synth
                if subprocess.run(cmd, check=False, timeout=1800).returncode != 0:
                    print(f"FAIL {job['stack']} {job['id']}")
                    failed.append(job["id"])
    print(
        f"{len(jobs) - len(failed)} of {len(jobs)} job(s) passed" + (f"; failed: {', '.join(failed)}" if failed else "")
    )
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").add_argument("--json", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--docker", default="docker")
    r.add_argument("--platform", default="linux/amd64", help="the platform of the jobs (Fargate: X86_64)")
    r.add_argument("--job", action="append", default=[], help="only this job definition (logical ID); repeatable")
    a = p.parse_args(argv)
    jobs = plan()
    if a.cmd == "plan":
        if a.json:
            print(json.dumps(jobs, indent=2))
        else:
            for j in jobs:
                print(
                    f"{j['stack']} {j['id']}: install {len(j['install'].split(' && ')) if j['install'] else 0} "
                    f"step(s), {len(j['files'])} file(s), imports {len(j['imports'])}"
                )
        return 0
    jobs = [j for j in jobs if not a.job or j["id"] in a.job]
    return run(jobs, a.docker, a.platform)


if __name__ == "__main__":
    sys.exit(main())

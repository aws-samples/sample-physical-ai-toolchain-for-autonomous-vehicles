#!/usr/bin/env python3
"""data_stage.py — the CLI's data stage: a local dataset copy, in the provider's layout, into its staged origin
raw/source=<source>/origin/ of the restricted bucket (docs/design/datasets.md D2). Optional: aws s3 sync fills the same.

  SOURCE=<source> DIR=<the dataset's folder> [REGION=<data-lake region>] [DRY_RUN=1] python3 -I bin/data_stage.py

The source's adapter (containers/dataset_import/dataset_adapters.py) must have a staged origin: the import job reads a
fetched origin itself. Links under DIR are refused, not followed. The adapter checks the layout without running code
from it. A file there with the same size is skipped. No pin: the job's run.json records each file that it reads.
DRY_RUN=1 writes nothing.
Exit codes: 0 done, 1 an AWS read or write failed, 2 refused.
"""

from __future__ import annotations

import importlib.util
import os
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The command name for hints, by path: -I puts no repository on sys.path
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DA = _load("pai_dataset_adapters", "containers/dataset_import/dataset_adapters.py")
DO = _load("pai_dataset_origin", "containers/dataset_import/dataset_origin.py")
L = DO.L


class Refused(Exception):
    """A reason not to stage (nothing is written)."""


def contract(component: str, key: str, region: str) -> str:
    """An SSM contract value (bin/lib/contract.sh), '' when unreadable."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", component, key], env=env, stdout=subprocess.PIPE, text=True
    )
    return got.stdout.strip() if got.returncode == 0 else ""


def local_files(path: str) -> dict:
    """{path under DIR: (Path, bytes)}; Refused for a link, a file that is not regular or a name the origin refuses."""
    if not path or not os.path.isabs(path):
        raise Refused("DIR: the absolute path of the dataset's folder")
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise Refused("DIR: a folder, not a symbolic link (links are not followed)")
    out, bad = {}, []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in [*dirnames, *filenames]:
            p = Path(dirpath, name)
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                raise Refused(f"{rel[:160]}: a symbolic link (links are not followed)")
            if name in filenames:
                if not p.is_file():
                    raise Refused(f"{rel[:160]}: not a regular file")
                if not L.origin_path_ok(rel):
                    bad.append(rel)
                else:
                    out[rel] = (p, p.stat().st_size)
    if bad:
        raise Refused(
            f"{len(bad)} names that the staged origin cannot take (a control character, a '\\', or a name "
            f"that the restricted bucket makes readable such as upload.json or rig.yaml), first "
            f"{bad[0][:120]!r}"
        )
    if not out:
        raise Refused(f"no file under {path}")
    return out


def main(environ=None, s3=None) -> int:
    environ = os.environ if environ is None else environ
    src, dry, region = environ.get("SOURCE", ""), environ.get("DRY_RUN") == "1", environ.get("REGION", "")
    try:
        adapter = DA.get(src)
        if adapter.origin != "staged":
            raise Refused(
                f"{src}: the import job reads its origin itself ({adapter.origin} from {adapter.upstream}); "
                "nothing to stage"
            )
        files = local_files(environ.get("DIR", ""))
        scenes, problems = adapter.scenes(DO.Listing.local(environ["DIR"]))
        if problems or not scenes:
            for line in (problems or ["no scene"])[:20]:
                print(f"  - {line}", file=sys.stderr)
            print(f"expected layout:\n{adapter.layout.rstrip()}", file=sys.stderr)
            raise Refused(f"{environ['DIR']} is not the layout of {src} (above)")
        bucket = contract("datalake", "restricted-bucket", region)
        if not bucket:
            print(
                "ERROR: the restricted bucket (SSM /pai-auto/datalake/restricted-bucket) could not be read: "
                "PhysicalAiAutoDataLake is not deployed there, or AWS was not reached",
                file=sys.stderr,
            )
            return 1
    except (Refused, DA.NoAdapter, DO.Refused, ValueError) as e:
        print(f"ERROR: {e} (nothing was written)", file=sys.stderr)
        return 2
    if s3 is None:
        import boto3

        s3 = boto3.client("s3", **({"region_name": region} if region else {}))
    try:
        there, _ = DO.Listing.s3(s3, bucket, src).list()
    except Exception as e:  # noqa: BLE001  an AWS call that failed
        print(f"ERROR: the listing of the staged origin failed: {str(e)[:300]} (nothing was written)", file=sys.stderr)
        return 1
    send = {rel: v for rel, v in files.items() if there.get(rel) != v[1]}
    say = "would " if dry else ""
    print(
        f"{src}: {len(scenes)} scenes in {len(files)} files ({sum(v[1] for v in files.values())} bytes) in the "
        f"layout of the adapter; {len(files) - len(send)} there with the same size are skipped"
    )
    for rel, (_, n) in sorted(send.items()):
        print(f"{say}upload: s3://{bucket}/{L.origin_key(src, rel)} ({n} bytes)")
    if dry:
        print("dry run: nothing written")
        return 0
    try:
        for rel, (p, _) in sorted(send.items()):
            with open(p, "rb") as f:
                s3.upload_fileobj(f, bucket, L.origin_key(src, rel), ExtraArgs={"ChecksumAlgorithm": "CRC32"})
    except Exception as e:  # noqa: BLE001  an AWS call that failed
        code = str(getattr(e, "response", {}).get("Error", {}).get("Code", "")) or type(e).__name__
        print(
            f"ERROR: {code}: {str(e)[:300]} (stage again: the files there with the same size are skipped)",
            file=sys.stderr,
        )
        return 1
    print(f"uploaded {len(send)} files to s3://{bucket}/{L.origin_key(src, '')}")
    print(f"next: {CLI} data import {src}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""The CLI's data erase: one drive, whole, in the three buckets (scripts/erase.py).

  DRIVE=<drive id> [PLAN_DIGEST=<digest of the plan>] [REGION=<GPU region>] [SRC_REGION=<data-lake region>] [DRY_RUN=1] \\
      python3 -I bin/data_erase.py

DRY_RUN=1 reads only: it prints what the erase would remove and the plan digest. Without it, the erase runs with the
operator's credentials and needs PLAN_DIGEST: a drive that changed since the plan is refused. To resume a stopped
erasure, run the plan again and start it with its new digest (the fence and the deletes change it). Every step is
idempotent.
Exit codes: 0 done (or the plan passed), 1 an AWS call failed, 2 refused.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ER = _load("pai_erase", "scripts/erase.py")
RC, L = ER.RC, ER.L


def contract(component: str, key: str, region: str) -> str:
    """An SSM contract value in region, '' when it cannot be read."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", component, key], env=env, stdout=subprocess.PIPE, text=True
    )
    return got.stdout.strip() if got.returncode == 0 else ""


def _boto3_clients():
    import boto3

    made = {}

    def client(service: str, region: str):
        if (service, region) not in made:
            made[(service, region)] = boto3.client(service, **({"region_name": region} if region else {}))
        return made[(service, region)]

    return client


def stores(gpu_region: str, lake_region: str, factory=None) -> dict:
    """The three buckets of the SSM contract, as erase stores."""
    make = factory or ER.Store
    lake = contract("datalake", "bucket", lake_region)
    restricted = contract("datalake", "restricted-bucket", lake_region)
    artifacts = contract("artifacts", "bucket", gpu_region)
    if not (lake and restricted):
        raise RC.Refused(
            f"the data lake buckets (SSM /pai-auto/datalake/bucket, restricted-bucket) could not be read "
            f"in {lake_region or 'the default region'}: PhysicalAiAutoDataLake is not deployed there, or "
            "AWS was not reached (the warning above)"
        )
    if not artifacts:
        raise RC.Refused(
            f"no artifacts bucket in {gpu_region or 'this region'}: deploy PhysicalAiAutoArtifacts "
            "(its clips/ and ncore/ copies are part of the drive)"
        )
    return {
        "restricted": make(restricted, lake_region),
        "datalake": make(lake, lake_region),
        "artifacts": make(artifacts, gpu_region),
    }


def main(environ=None, clients=None, store_factory=None, sleep=None, clock=None) -> int:
    environ = os.environ if environ is None else environ
    drive, digest = environ.get("DRIVE", ""), environ.get("PLAN_DIGEST", "")
    gpu, lake = environ.get("REGION", ""), environ.get("SRC_REGION") or environ.get("REGION", "")
    try:
        if not L.DRIVE_ID_RE.fullmatch(drive):
            raise RC.Refused(f"DRIVE={drive[:80]!r}: a drive ID")
        extra = {k: v for k, v in (("sleep", sleep), ("clock", clock)) if v}
        er = ER.Erasure(
            drive, stores(gpu, lake, store_factory), clients or _boto3_clients(), contract=contract, **extra
        )
        plan = er.plan()
        print("\n".join(er.plan_lines(plan)))
        if environ.get("DRY_RUN") == "1":
            print("dry run: nothing was changed")
            return 0
        if not digest:
            raise RC.Refused("PLAN_DIGEST: the digest of the plan above")
        counts = er.erase(digest)
        print(f"erased {drive}: {counts}")
        return 0
    except (RC.Refused, RC.LostClaim) as e:
        print(
            f"ERROR: {e} (the erasure stays as it is)",
            file=sys.stderr,
        )
        return 2
    except Exception as e:  # noqa: BLE001  an AWS call that failed
        print(
            f"ERROR: {getattr(e, '__class__', type(e)).__name__}: {str(e)[:300]} (every step is idempotent: to "
            "resume, run the plan again with its new digest)",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())

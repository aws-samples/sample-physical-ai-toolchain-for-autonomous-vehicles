#!/usr/bin/env python3
"""The CLI's runs cancel and runs repair: STAGE=<stage> RUN_ID=<run id> [REGION=<data-lake region>] [DRY_RUN=1].

cancel stops the run's compute, waits for its end, then writes `cancelled`; repair, after a crash, completes the final
status from run.json and tags the run's objects. Exit: 0 done, 1 an AWS call failed, 2 refused (nothing changed)."""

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


RS = _load("pai_run_stop", "scripts/run_stop.py")
RC, L = RS.RC, RS.L


def contract(component: str, key: str, region: str) -> str:
    """The SSM contract value in region, or '' when it cannot be read."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", component, key], env=env, stdout=subprocess.PIPE, text=True
    )
    return got.stdout.strip() if got.returncode == 0 else ""


def _bucket(stage: str, lake: str, run_region: str, lake_region: str) -> str | None:
    """The bucket of the stage's run folders: None for a stage that has none."""
    where = L.stage_bucket(stage)
    if where == "datalake":
        return lake
    if where == "restricted":
        return contract("datalake", "restricted-bucket", lake_region) or None
    if where == "artifacts":
        return contract("artifacts", "bucket", run_region) or None
    return None


def _setup(env):
    stage, run_id, region = env.get("STAGE", ""), env.get("RUN_ID", ""), env.get("REGION", "")
    if not L.status_stage_ok(stage) or not L.RUN_ID_RE.fullmatch(run_id):
        raise RS.RC.Refused(f"STAGE={stage[:40]!r} RUN_ID={run_id[:40]!r}: a stage and a run ID (a lower-case ULID)")
    lake = contract("datalake", "bucket", region)
    if not lake:
        raise RS.RC.Refused(
            f"the data lake bucket (SSM /pai-auto/datalake/bucket) could not be read in "
            f"{region or 'the default region'}: PhysicalAiAutoDataLake is not deployed there, or AWS "
            "was not reached (the warning above)"
        )
    return stage, run_id, region, lake


def main(argv=None, environ=None, clients=None, store_factory=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    environ = os.environ if environ is None else environ
    what = argv[0] if len(argv) == 1 else ""
    if what not in ("cancel", "repair"):
        print("usage: runs_stop.py cancel | repair (the env of the module doc)", file=sys.stderr)
        return 2
    factory = store_factory or RC.Boto3Store
    try:
        stage, run_id, region, lake = _setup(environ)
        store = factory(lake, region)
        rec, _ = RC.read_status(store, stage, run_id)
        bucket = _bucket(stage, lake, rec["region"], region)
        run_store = RS.run_store_of(bucket, rec["region"] if L.stage_bucket(stage) == "artifacts" else region, factory)
        if environ.get("DRY_RUN") == "1":
            lines = (
                RS.cancel_plan(rec, contract, clients or _boto3_clients())
                if what == "cancel"
                else RS.repair_plan(store, run_store, stage, run_id)
            )
            print("\n".join(lines))
            print("dry run: nothing was changed")
            return 0
        if what == "cancel":
            new = RS.cancel(store, run_store, stage, run_id, clients or _boto3_clients(), contract=contract)
            print(f"{stage}/{run_id}: {new['status']}")
        else:
            print("\n".join(RS.repair(store, run_store, stage, run_id)))
        return 0
    except (RC.Refused, RC.LostClaim) as e:
        print(f"ERROR: {e} (nothing more was changed)", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001  an AWS call that failed
        code = RS._code(e) or type(e).__name__
        print(f"ERROR: {code}: {str(e)[:300]}", file=sys.stderr)
        return 1


def _boto3_clients():
    import boto3

    made = {}

    def client(service: str, region: str):
        if (service, region) not in made:
            made[(service, region)] = boto3.client(service, **({"region_name": region} if region else {}))
        return made[(service, region)]

    return client


if __name__ == "__main__":
    sys.exit(main())

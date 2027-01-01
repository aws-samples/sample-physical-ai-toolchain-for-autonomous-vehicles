"""`runs forward`: the SSM port forward to a run that serves on its instance's loopback (`launch nurec-serve` and
`launch alpasim-env`). Data only: the command starts the session with the operator's credentials
(docs/nurec-alpasim-extras.md)."""

from __future__ import annotations

import json
import re

from pipeline_cli.core import hints, repo
from pipeline_cli.core.errors import BadKey, Forbidden
from pipeline_cli.lib.runs import state

stages = repo.stages()

# "port" is the server's own (scripts/alpasim_env/core.py PORT): tests/test_cli_forward.py compares them.
# alpasim-env's local port is not 8765 because pai ui listens there (ENV_LOCAL_PORT of pipeline_cli/ui)
FORWARDS = {
    "nurec-serve": {
        "file": "serve.json",
        "serving": "serving",
        "port": stages.NUREC_SERVE_PORT,
        "local": stages.NUREC_SERVE_PORT,
        # the venv of its hash lock
        "client": ".venv-serve/bin/python scripts/nurec_serve/client_example.py --alpasim <alpasim-clone> "
        "--out <folder> --port {port}",
    },
    "alpasim-env": {
        "file": "env.json",
        "serving": "ready",
        "port": 8765,
        "local": 18765,
        "client": "Env({port}) of scripts/alpasim_env/client.py in your trainer",
    },
}
_INSTANCE_ID = re.compile(r"i-[0-9a-f]{8,17}")


def target(reader, d: str, run_id: str) -> dict:
    """{stage, run_id, instance_id, region, port} of a run that serves, else Forbidden with the reason. The port is
    the stage's: the run's role writes the state file, so a file that names another port is refused."""
    spec = FORWARDS.get(d)
    if spec is None:
        raise Forbidden(f"{d}/{run_id}: runs forward takes a run of {' or '.join(FORWARDS)}")
    row = reader.run_status("gpu", d, run_id)
    if state(row.get("status")) != "running":
        raise Forbidden(
            f"{d}/{run_id} does not run ({row.get('status') or 'not known'}): a service ends with its run, "
            "and a new service is a new launch"
        )
    key = reader.run_base("gpu", d, run_id) + spec["file"]
    reader.check_key("gpu", key)
    raw = reader.read_json("gpu", key)
    doc = raw if isinstance(raw, dict) and not raw.get("_unreadable") else {}
    word = doc.get("state")
    if word != spec["serving"]:
        said = f"says {word[:20]!r}" if isinstance(word, str) else "is not there yet" if raw is None else "has no state"
        raise Forbidden(
            f"{d}/{run_id} runs, but its {spec['file']} {said}: wait for {spec['serving']} "
            f"({hints.cmd(['runs', 'logs', f'{d}/{run_id}'])})"
        )
    relaunch = row.get("relaunched_as")
    iid = relaunch or row.get("instance_id")
    if not (isinstance(iid, str) and _INSTANCE_ID.fullmatch(iid)):
        raise Forbidden(f"{d}/{run_id}: its instance is not known yet ({hints.cmd(['runs', 'list', d], json=True)})")
    if not relaunch and row.get("instance_state") != "running":
        # A lost Spot instance leaves its state file, and the execution runs on until the relaunch
        raise Forbidden(
            f"{d}/{run_id}: its instance {iid} is {row.get('instance_state') or 'not known'}, so the service does not "
            f"serve; a Spot relaunch may follow ({hints.cmd(['runs', 'watch', f'{d}/{run_id}'])})"
        )
    # A state file older than the instance's launch is an earlier attempt's. When EC2 no longer lists the first
    # instance, the relaunch has no relaunched_as
    launched = row.get("relaunch_launched") if relaunch else row.get("instance_launched")
    seen = (reader.head("gpu", key) or {}).get("modified") or ""
    if (relaunch or launched) and seen < (launched or "~"):
        how = f"was relaunched as {iid}" if relaunch else f"has a {spec['file']} older than its instance {iid}"
        raise Forbidden(f"{d}/{run_id} {how}, which does not serve yet: wait for {spec['serving']}")
    region = reader.aws.region_of("gpu")
    if doc.get("region") not in (None, "", region):
        raise BadKey(f"{d}/{run_id} serves in {str(doc['region'])[:30]!r}, not {region}: give --region")
    if str(doc.get("port")) != str(spec["port"]):
        raise BadKey(f"{spec['file']} of {d}/{run_id} names another port than the stage's {spec['port']}")
    return {"stage": d, "run_id": run_id, "instance_id": iid, "region": region, "port": spec["port"]}


def argv(t: dict, local: int) -> list[str]:
    """The AWS CLI's port forward of the instance's loopback port to `local`."""
    params = json.dumps({"portNumber": [str(t["port"])], "localPortNumber": [str(local)]}, separators=(",", ":"))
    return [
        "aws",
        "ssm",
        "start-session",
        "--region",
        t["region"],
        "--target",
        t["instance_id"],
        "--document-name",
        "AWS-StartPortForwardingSession",
        "--parameters",
        params,
    ]


def client(d: str, local: int) -> str:
    """The client's next step on the local port."""
    return FORWARDS[d]["client"].format(port=local)

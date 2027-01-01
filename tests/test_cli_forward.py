"""`pai runs forward` (pipeline_cli/lib/forward.py) with a fake reader and the fake runner."""

import json
import socket

import pytest
from click.testing import CliRunner

from helpers import ROOT, load_module
from pipeline_cli import cli
from pipeline_cli.commands import runs as runs_cmd
from pipeline_cli.core.errors import BadKey, Forbidden
from pipeline_cli.lib import forward

RUN = "01kbz8q3mfa4m9e2xk7v0w1y2z"
IID, NEW = "i-0123456789abcdef0", "i-1234567890abcdef0"  # test_repo_hygiene ALLOWED_INSTANCE_IDS


class _Aws:
    region = "us-east-2"

    def region_of(self, where):
        return self.region


class Reader:
    """The reads of forward.target."""

    def __init__(self, doc, status="RUNNING", modified="2026-01-01T00:10:00Z", **row):
        self.aws, self.doc, self.modified = _Aws(), doc, modified
        self.row = {
            "status": status,
            "instance_id": IID,
            "instance_state": "running",
            "instance_launched": "2026-01-01T00:00:00Z",
            **row,
        }

    def run_status(self, where, d, run_id):
        return self.row

    def run_base(self, where, d, run_id):
        return f"runs/stage={d}/dt=2026-01-01/run_id={run_id}/"

    def check_key(self, where, key):
        pass

    def read_json(self, where, key):
        return self.doc

    def head(self, where, key):
        return {"modified": self.modified}


SERVE = {"schema": "nurec-serve/1", "state": "serving", "region": "us-east-2", "port": 50051}
ENV = {"state": "ready", "region": "us-east-2", "port": "8765"}  # env.json: every value a string


def test_the_ports_are_the_stages_own():
    core = load_module("_t_fwd_env_core", ROOT / "scripts/alpasim_env/core.py")
    assert forward.FORWARDS["nurec-serve"]["port"] == forward.stages.NUREC_SERVE_PORT
    assert forward.FORWARDS["alpasim-env"]["port"] == core.PORT


@pytest.mark.parametrize("d,doc,port", [("nurec-serve", SERVE, 50051), ("alpasim-env", ENV, 8765)])
def test_a_run_that_serves_gives_its_instance_region_and_port(d, doc, port):
    t = forward.target(Reader(doc), d, RUN)
    assert t == {"stage": d, "run_id": RUN, "instance_id": IID, "region": "us-east-2", "port": port}


def test_a_spot_relaunch_is_forwarded_once_it_serves_again():
    row = {"relaunched_as": NEW, "relaunch_launched": "2026-01-01T00:05:00Z"}
    assert forward.target(Reader(SERVE, **row), "nurec-serve", RUN)["instance_id"] == NEW
    with pytest.raises(Forbidden, match="does not serve yet"):
        forward.target(Reader(SERVE, modified="2026-01-01T00:01:00Z", **row), "nurec-serve", RUN)


@pytest.mark.parametrize(
    "d,reader,refusal,said",
    [
        ("alpasim", Reader(SERVE), Forbidden, "takes a run of nurec-serve or alpasim-env"),
        ("nurec-serve", Reader(SERVE, status="SUCCEEDED"), Forbidden, "does not run (SUCCEEDED)"),
        ("nurec-serve", Reader({**SERVE, "state": "ended"}), Forbidden, "says 'ended'"),
        ("alpasim-env", Reader(None), Forbidden, "env.json is not there yet"),
        ("nurec-serve", Reader(SERVE, instance_id=None), Forbidden, "instance is not known yet"),
        # a lost Spot instance: the state file says serving until the relaunch
        ("nurec-serve", Reader(SERVE, instance_state="terminated"), Forbidden, "is terminated, so the service"),
        # the first attempt's file, after EC2 drops its instance
        ("nurec-serve", Reader(SERVE, instance_launched="2026-01-01T00:20:00Z"), Forbidden, "older than its instance"),
        ("alpasim-env", Reader({"_unreadable": True}), Forbidden, "env.json has no state"),
        ("nurec-serve", Reader({**SERVE, "region": "eu-west-1"}), BadKey, "give --region"),
        ("alpasim-env", Reader({**ENV, "port": "22"}), BadKey, "another port"),
    ],
)
def test_a_run_that_does_not_serve_is_refused_with_the_reason(d, reader, refusal, said):
    with pytest.raises(refusal, match=said.replace("(", r"\(").replace(")", r"\)")):
        forward.target(reader, d, RUN)


@pytest.fixture
def ready(cli_calls, no_aws, monkeypatch):
    monkeypatch.setenv("REGION", "us-east-2")
    monkeypatch.setattr(runs_cmd.shutil, "which", lambda name: f"/usr/local/bin/{name}")
    monkeypatch.setattr(runs_cmd, "_port_busy", lambda port: False)
    monkeypatch.setattr(runs_cmd, "Reader", lambda session: Reader(SERVE))
    return cli_calls


def test_forward_runs_the_session_on_the_local_port_and_prints_the_client(ready):
    r = CliRunner().invoke(cli.root, ["runs", "forward", f"nurec-serve/{RUN}", "--local-port", "50052"])
    assert r.exit_code == 0, r.output
    params = json.dumps({"portNumber": ["50051"], "localPortNumber": ["50052"]}, separators=(",", ":"))
    assert [c["argv"] for c in ready] == [
        ["aws", "ssm", "start-session", "--region", "us-east-2", "--target", IID]
        + ["--document-name", "AWS-StartPortForwardingSession", "--parameters", params]
    ]
    assert "127.0.0.1:50052" in r.output and "--port 50052" in r.output


def test_the_environment_api_goes_on_the_ui_s_local_port_not_on_pai_ui_s_own(ready, monkeypatch):
    from pipeline_cli.ui import results_alpasim

    monkeypatch.setattr(runs_cmd, "Reader", lambda session: Reader(ENV))
    r = CliRunner().invoke(cli.root, ["runs", "forward", f"alpasim-env/{RUN}"])
    assert r.exit_code == 0, r.output
    params = json.dumps({"portNumber": ["8765"], "localPortNumber": ["18765"]}, separators=(",", ":"))
    assert ready[0]["argv"][-1] == params and results_alpasim.ENV_LOCAL_PORT == 18765 and "Env(18765)" in r.output


def test_forward_needs_the_plugin_and_a_free_local_port(ready, monkeypatch):
    monkeypatch.setattr(runs_cmd.shutil, "which", lambda name: None)
    r = CliRunner().invoke(cli.root, ["runs", "forward", f"nurec-serve/{RUN}"])
    assert r.exit_code == 1 and "session-manager-plugin not found" in r.output and not ready
    monkeypatch.setattr(runs_cmd.shutil, "which", lambda name: f"/usr/local/bin/{name}")
    monkeypatch.setattr(runs_cmd, "_port_busy", lambda port: True)
    r = CliRunner().invoke(cli.root, ["runs", "forward", f"nurec-serve/{RUN}"])
    assert r.exit_code == 1 and "127.0.0.1:50051 is in use" in r.output and not ready


def test_a_held_port_is_in_use_and_the_time_wait_of_a_closed_forward_is_not():
    with socket.socket() as held:
        # As the Session Manager plugin (Go sets SO_REUSEADDR): Linux reuses a TIME_WAIT port if both sockets set it
        held.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        held.bind(("127.0.0.1", 0))
        held.listen()
        port = held.getsockname()[1]
        assert runs_cmd._port_busy(port)
        client = socket.create_connection(("127.0.0.1", port))
        conn, _ = held.accept()
        conn.close()  # the side that closes first keeps 127.0.0.1:port in TIME_WAIT
        client.close()
    assert not runs_cmd._port_busy(port)

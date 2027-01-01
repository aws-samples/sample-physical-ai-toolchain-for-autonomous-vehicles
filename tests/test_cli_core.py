"""The CLI's core (pipeline_cli/core; T1, T7, T10, T11 of docs/design/pai-cli.md), which the UI also uses. Offline."""

import ast
import json
import os
import re
import subprocess
import sys
import threading
import types
from secrets import token_hex

import click
import pytest
from botocore.stub import Stubber
from click.testing import CliRunner

from aws_fakes import FakeSSM
from helpers import CLI, run_python
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from pipeline_cli.core import contract, env, errors, kinds, mask, prefixes, repo, runner
from pipeline_cli.lib import cache, checks, sfn
from pipeline_cli.lib.reader import Reader


# --- T1: flag > shell > .env > the profile's region -------------------------------------------------------------
@pytest.mark.parametrize(
    "dotenv,shell,flags,want",
    [
        ("# local\nexport AWS_PROFILE=dev\n", {}, {}, ("eu-north-1", "eu-north-1", "dev")),
        ('AWS_PROFILE="dev"\nREGION=us-east-1\n', {}, {}, ("us-east-1", "us-east-1", "dev")),
        # any region key of the shell drops the .env's region keys: the scripts read REGION before AWS_REGION
        ("REGION=us-east-1\n", {"AWS_REGION": "us-west-2"}, {}, ("us-west-2", "us-west-2", None)),
        # the flags win; the .env's SRC_REGION stays when the region comes from elsewhere
        (
            "AWS_PROFILE=dev\nSRC_REGION=us-east-1\n",  # pragma: allowlist secret  .env text with a profile and a region
            {
                "REGION": "us-west-2",
                "AWS_PROFILE": "ops",
            },
            {"region": "ap-northeast-1", "profile": "qa"},
            ("ap-northeast-1", "us-east-1", "qa"),
        ),
        (
            "SRC_REGION=us-east-1\n",
            {"SRC_REGION": "eu-west-1", "REGION": "us-east-2"},
            {"src_region": "ca-central-1"},
            ("us-east-2", "ca-central-1", None),
        ),
        (None, {}, {}, ("ap-south-1", "ap-south-1", None)),  # DOTENV=/dev/null ignores the file
    ],
)
def test_env_resolve(tmp_path, dotenv, shell, flags, want):
    path = tmp_path / ".env"
    if dotenv is not None:
        path.write_text(dotenv)
    environ = {"DOTENV": str(path) if dotenv is not None else os.devnull, **shell}
    got = env.resolve(**flags, environ=environ, lookup={"dev": "eu-north-1", None: "ap-south-1"}.get)
    assert (got.region, got.src_region, got.profile) == want


def test_env_ignores_bad_dotenv_lines_and_refuses_bad_values(tmp_path, capsys):
    path = tmp_path / ".env"
    path.write_text("SRC_REGION=x;rm\nFLAGS=-c search=true\nREGION=us-east-1\n")
    got = env.resolve(environ={"DOTENV": str(path)}, lookup=lambda _: None)
    assert (got.region, got.src_region) == ("us-east-1", "us-east-1")
    err = capsys.readouterr().err
    assert "SRC_REGION" in err and "FLAGS" in err
    with pytest.raises(env.EnvError, match="no region"):
        env.resolve(environ={"DOTENV": os.devnull}, lookup=lambda _: None)
    for bad in ({"region": "us-east-1 --endpoint-url x"}, {"profile": "a b"}):
        with pytest.raises(env.EnvError):
            env.resolve(**bad, environ={"DOTENV": os.devnull, "REGION": "us-east-2"}, lookup=lambda _: None)


# --- T7: Click invariants over every command --------------------------------------------------------------------
_SECRET_VALUE_NAME = re.compile(r"(token|password|passwd|secret|api_?key|credentials?)$")
_BANNED_SETTINGS = {"auto_envvar_prefix", "default_map", "token_normalize_func"}
ENVVAR_OPTIONS = {("desktop", "launch", "PERSIST"): "DESKTOP_PERSIST"}  # the one documented shell default (D8)
# Offline commands that write a local file plan without --yes, as a run command does (ADR-007)
OFFLINE_WRITES = {("config", "init"), ("agent", "allow"), ("agent", "remove"), ("agent", "set")}


def test_click_invariants():
    leaves = 0
    for path, cmd in kinds.walk(cli.root):
        assert not _BANNED_SETTINGS & set(cmd.context_settings), path
        if isinstance(cmd, click.Group):
            assert cmd.params == [], f"{path}: groups take no options"
            continue
        leaves += 1
        assert cmd.kind in kinds.KINDS, path
        yes = [p for p in cmd.params if p.name == "yes" or "--yes" in (*p.opts, *p.secondary_opts)]
        assert path not in OFFLINE_WRITES or cmd.kind == kinds.OFFLINE, path
        if cmd.kind == kinds.RUN or path in OFFLINE_WRITES:
            assert len(yes) == 1, path
            assert yes[0].is_flag and yes[0].opts == ["--yes"] and yes[0].secondary_opts == [], path
            assert yes[0].envvar is None and not yes[0].allow_from_autoenv, path
        else:
            assert yes == [], f"{path}: only run commands accept --yes"
        if cmd.kind == kinds.RUN and path != ("ui",):  # ui serves until Ctrl-C
            assert any(p.opts == ["--json"] for p in cmd.params), f"{path}: a run command takes --json"
        for p in cmd.params:
            assert "-y" not in (*p.opts, *p.secondary_opts), path
            if isinstance(p, click.Option):
                assert p.envvar is None or ENVVAR_OPTIONS.get((*path, p.name)) == p.envvar, (path, p.name)
                assert p.is_flag or not _SECRET_VALUE_NAME.search(p.name.lower()), f"{path}: {p.name} takes a secret"
    assert leaves >= 4


# --- D10: Python 3.12 or newer (pyproject requires-python) --------------------------------------------------------
OLDEST = re.search(r'^requires-python = ">=(\d+\.\d+)"$', (repo.ROOT / "pyproject.toml").read_text(), re.M)[1]


def test_the_package_compiles_with_the_declared_minimum_grammar():
    # CI runs this on the minimum interpreter; a newer one parses with the minimum grammar
    floor = tuple(map(int, OLDEST.split(".")))
    sources = sorted((repo.ROOT / "pipeline_cli").rglob("*.py"))
    assert sources
    for path in sources:
        tree = ast.parse(path.read_bytes(), filename=str(path), feature_version=floor)
        compile(tree, str(path), "exec", dont_inherit=True)


def test_an_older_python_stops_at_import_with_one_line():
    fake = (
        "import sys; sys.version_info = (3, 11, 9, 'final', 0); sys.path.insert(0, sys.argv[1]); "
        "import pipeline_cli.cli"
    )
    r = run_python("-I", "-c", fake, repo.ROOT, capture_output=True, text=True, timeout=30)
    assert (r.returncode, r.stdout) == (1, "") and r.stderr == (
        f"pai needs Python {OLDEST} or newer (this is 3.11.9): `make bootstrap` makes .venv with the pinned Python "
        "(PYTHON_VERSION, pins/ci.toml)\n"
    ), r.stderr


# --- T10: the clean environment, argv without a shell, the plan line --------------------------------------------
# CLIP, SCENE, QUERY, TRANSFER_RUN: launcher keys an argument fills, which no option of that name carries
DROPPED = (
    "CONFIRM",
    "DRY_RUN",
    "PLAN",
    "PAI_REGION",
    "CLIP_S3",
    "BASH_ENV",
    "ENV",
    "NUREC_RUN",
    "CLIP",
    "SCENE",
    "QUERY",
    "TRANSFER_RUN",
)
# Fake secret values, made at run time (tests/AGENTS.md): the tests check where a value goes, not what it is
FAKE_HF_TOKEN = "hf_" + "a" * 34
FAKE_PASSWORD = token_hex(8)
KEPT = {
    "AWS_PROFILE": "ops",
    "HF_TOKEN": FAKE_HF_TOKEN,
    "MLFLOW_TRACKING_USERNAME": "u",
    "MLFLOW_TRACKING_PASSWORD": FAKE_PASSWORD,
}
PROBE = (
    "import json, os, sys; json.dump({'argv': sys.argv[2:], 'cwd': os.getcwd(), 'env': dict(os.environ)}, "
    "open(sys.argv[1], 'w'))"
)


def test_the_child_gets_a_clean_environment_and_argv_without_a_shell(tmp_path, monkeypatch):
    for k in (*DROPPED, "CLIP_ID"):
        monkeypatch.setenv(k, "1")
    for k, v in KEPT.items():
        monkeypatch.setenv(k, v)
    out, word = tmp_path / "child.json", "$(touch pwned); `touch pwned`"
    assert runner.run([sys.executable, "-c", PROBE, str(out), word], {"CLIP_ID": "given"}) == 0
    child = json.loads(out.read_text())
    assert child["argv"] == [word] and not (repo.ROOT / "pwned").exists()
    assert os.path.realpath(child["cwd"]) == os.path.realpath(repo.ROOT)
    assert not set(DROPPED) & set(child["env"]), set(DROPPED) & set(child["env"])
    assert {k: child["env"].get(k) for k in KEPT} == KEPT
    assert child["env"]["CLIP_ID"] == "given"
    assert (child["env"]["PYTHON"], child["env"]["PIPELINE_CLI"]) == (sys.executable, repo.cli_name())
    # static keys reach the child only without a profile: the launchers' aws CLI would rank them above AWS_PROFILE
    keys = {k: "x" for k in runner.STATIC_KEYS}
    for k, v in keys.items():
        monkeypatch.setenv(k, v)
    assert runner.run([sys.executable, "-c", PROBE, str(out)]) == 0
    assert keys.items() <= json.loads(out.read_text())["env"].items()
    assert runner.run([sys.executable, "-c", PROBE, str(out)], env=env.Env("us-east-2", "us-east-1", "other")) == 0
    child = json.loads(out.read_text())["env"]
    assert child["AWS_PROFILE"] == "other" and not keys.keys() & child.keys()


def test_the_bash_hints_name_the_cli_as_python_does(tmp_path):
    # bin/lib/cli.sh: PIPELINE_CLI, else the pyproject.toml key that repo.cli_name() reads, from any directory
    for extra, want in (({}, repo.cli_name()), ({"PIPELINE_CLI": "x -m pipeline_cli"}, "x -m pipeline_cli")):
        r = subprocess.run(
            ["bash", "-c", '. "$1"; cd /; pai_cli', "_", str(repo.ROOT / "bin/lib/cli.sh")],
            cwd=tmp_path,
            env={"PATH": os.environ["PATH"], **extra},
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert (r.returncode, r.stdout, r.stderr) == (0, want + "\n", "")


def test_a_plan_runs_the_dry_switch_and_prints_only_what_the_cli_sets(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        runner,
        "run",
        lambda argv, options, env=None, **kw: calls.append((list(argv), dict(options), set(kw["drop"]))) or 0,
    )
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    gpu = env.Env("us-east-2", "us-east-1", None)
    assert (
        runner.launch(
            ["bin/x.sh", "stage"], {"CLIP_ID": "c"}, yes=False, env=gpu, dry={"DRY_RUN": "1"}, start={"CONFIRM": "1"}
        )
        == 0
    )
    assert calls[-1] == (["bin/x.sh", "stage"], {"CLIP_ID": "c", "DRY_RUN": "1"}, {"DRY_RUN", "CONFIRM"})
    err = capsys.readouterr().err
    assert "CLIP_ID=c" in err and "REGION=us-east-2" in err and "HF_TOKEN" not in err
    runner.launch(
        ["bin/teardown.sh"], {}, yes=True, dry_args=["--plan"], start_args=["--execute"], start={"CONFIRM": "1"}
    )
    assert calls[-1][:2] == (["bin/teardown.sh", "--execute"], {"CONFIRM": "1"})
    assert capsys.readouterr().err == ""  # --yes prints no plan


# --- T11: the read-only session ---------------------------------------------------------------------------------
def test_the_read_only_session_refuses_writes_and_secret_reads(no_aws):
    aws = core_aws.session(env.Env("us-east-2", "us-east-1", None))
    for call in (
        lambda: aws.client("s3").put_object(Bucket="b", Key="runs/x", Body=b"x"),
        lambda: aws.client("secretsmanager", "lake").get_secret_value(SecretId="hf"),
        lambda: aws.client("ssm").get_parameter(Name="/x", WithDecryption=True),
    ):
        with pytest.raises(core_aws.ReadOnlyError):
            call()
    # botocore's standard mode: 3 retries, no client-side rate limit that would slow every later call. A hung read
    # times out instead of holding a UI thread
    config = aws.client("ssm").meta.config
    assert config.retries == {"mode": "standard", "total_max_attempts": 4}
    assert (config.connect_timeout, config.read_timeout) == (5, 15)
    with Stubber(aws.client("ssm")) as stub:  # a read passes the hook
        stub.add_response(
            "get_parameter", {"Parameter": {"Value": "bucket-1"}}, {"Name": contract.name("artifacts", "bucket")}
        )
        assert contract.get(aws, "artifacts", "bucket") == "bucket-1"


def test_the_session_counts_what_it_sends_to_aws_by_service(no_aws, monkeypatch):
    """`pai ui`'s line a minute: requests sent (retries too) by service, and those throttled."""
    from botocore.awsrequest import AWSResponse

    class Raw:  # the HTTP body that botocore reads
        def stream(self, **_):
            yield b'{"Parameter": {"Name": "/x", "Value": "v"}}'

    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(k, "test")  # signed, then answered here: nothing leaves the machine
    aws = core_aws.session(env.Env("us-east-2", "us-east-1", None))
    ssm = aws.client("ssm")
    ssm.meta.events.register("before-send", lambda **_: AWSResponse("https://ssm", 200, {}, Raw()))
    ssm.get_parameter(Name="/x"), ssm.get_parameter(Name="/x")
    aws.meter.handler("states")(response=(AWSResponse("https://states", 429, {}, Raw()), {}))  # a throttled attempt
    assert aws.meter.line() == "AWS calls in the last minute: 3 (ssm 2, states 1), throttled 1"
    assert aws.meter.line() is None  # a minute without calls: no line


def test_a_failed_aws_read_exits_1_with_one_masked_line(no_aws):
    """AccessDenied or no credentials: one line, escapes stripped and secrets redacted, not a traceback."""
    token = "hf_" + "A1b2" * 6
    aws = core_aws.session(env.Env("us-east-2", "us-east-1", None))

    @kinds.command(kind=kinds.READ, name="probe")
    def probe(env):  # what every read command does: a contract read through the read-only session
        contract.get(aws, "ops", "dashboard-name")

    with Stubber(aws.client("ssm")) as stub:
        stub.add_client_error("get_parameter", "AccessDenied", f"\x1b[31mdenied {token}")
        r = CliRunner().invoke(probe, ["--region", "us-east-2"])
    assert r.exit_code == 1 and r.output.count("\n") == 1 and "AccessDenied" in r.output, r.output
    assert token not in r.output and "\x1b" not in r.output


def test_a_refusal_exits_1_with_one_masked_line():
    """A core.errors ValueError (a bad key, ID or request) from any command."""
    token = "hf_" + "A1b2" * 6

    @kinds.command(kind=kinds.OFFLINE, name="probe")
    def probe():
        raise errors.BadKey(f"\x1b[31mbad run ID {token}")

    r = CliRunner().invoke(probe, [])
    assert r.exit_code == 1 and r.output.count("\n") == 1 and "bad run ID" in r.output, r.output
    assert token not in r.output and "\x1b" not in r.output


def test_a_plain_value_error_is_a_bug_and_keeps_its_traceback():
    @kinds.command(kind=kinds.OFFLINE, name="probe")
    def probe():
        json.loads("{")

    r = CliRunner().invoke(probe, [])
    assert isinstance(r.exception, json.JSONDecodeError) and "Error:" not in r.output, r.output


# --- The UI's core (P3, P4) ------------------------------------------------------------------------------------
ACCOUNT = "123456789012"
NUREC_SM = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-stage-nurec"
LOOP_SM = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-improve-loop"


def test_a_refusal_is_a_value_error_with_its_http_status(no_aws):
    """The UI answers 400 / 403 / 404 and checks the 403 classes first, though they are ValueErrors too."""
    other = f"arn:aws:states:us-east-2:{ACCOUNT}:execution:someone-elses:run-1"
    aws = core_aws.session(env.Env("us-east-2", "us-east-1", None))
    reader = Reader(aws)
    reader.state_machines = lambda: {"nurec-stage-state-machine-arn": NUREC_SM}  # this deployment's, no SSM
    cases = [
        (lambda: prefixes.check_key("www", "runs/x"), errors.BadKey, 400),
        (lambda: prefixes.check_key("gpu", "runs/x\n"), errors.BadKey, 400),
        (lambda: prefixes.check_key("gpu", "cache/hf/model.bin"), errors.KeyRefused, 403),
        (lambda: prefixes.check_key("gpu", "runs/desktop/i-0abc/home.tar"), errors.KeyRefused, 403),
        (lambda: reader.our_execution("arn:aws:states:x"), errors.BadKey, 400),
        (lambda: reader.our_execution(other), errors.NotOurExecution, 403),
        (lambda: contract.get(aws, "artifacts", "bucket"), errors.NotFound, 404),
    ]
    with Stubber(aws.client("ssm")) as stub:
        stub.add_client_error("get_parameter", "ParameterNotFound")
        for call, cls, status in cases:
            with pytest.raises(cls) as e:
                call()
            assert errors.status(e.value) == status
            assert isinstance(e.value, LookupError if status == 404 else ValueError)
    assert errors.status(KeyError("x")) is None and errors.status(RuntimeError("x")) is None


def test_mask_account_keeps_the_last_four_digits():
    text = f"arn:aws:iam::{ACCOUNT}:role/r in account {ACCOUNT}, clip 0f8e1c2a-1b2c-4d5e-8f90-{ACCOUNT}"
    assert mask.mask_account(text) == (
        f"arn:aws:iam::••••••••9012:role/r in account ••••••••9012, clip 0f8e1c2a-1b2c-4d5e-8f90-{ACCOUNT}"
    )


def test_a_secret_by_its_name_covers_aws_keys_and_leaves_plain_names():
    # mask.SECRET_NAME hides values by name in a Batch job's environment and a run's Input rows
    hidden = [
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "HF_TOKEN",
        "NGC_API_KEY",
        "DB_PASSWORD",
        "MY_CREDENTIAL",
        "GITHUB_PAT",
    ]
    shown = ["QC_KEY", "CLIP_ID", "PRESET", "CAMERAS", "KEYFRAMES", "PATH", "SPATIAL"]
    assert all(mask.SECRET_NAME.search(n) for n in hidden)
    assert not any(mask.SECRET_NAME.search(n) for n in shown)


SPAWN_PROBE = (
    "import json, os, sys; print(json.dumps({'argv': sys.argv[1:], 'env': dict(os.environ), "
    "'stdin': sys.stdin.read(), 'leader': os.getsid(0) == os.getpid()}))"
)


def test_spawn_starts_without_a_shell_in_its_own_session_with_the_allowlisted_environment(monkeypatch):
    for k, v in {
        "CLIP_ID": "leftover",
        "DRY_RUN": "1",
        "BASH_ENV": "/nonexistent/rc",
        "HF_TOKEN": FAKE_HF_TOKEN,
        "PAI_LEFTOVER": "x",
        "AWS_PROFILE": "ops",
        "HTTPS_PROXY": "http://proxy:3128",
    }.items():
        monkeypatch.setenv(k, v)
    word = "$(touch pwned); `touch pwned`"
    proc = runner.spawn(
        [sys.executable, "-c", SPAWN_PROBE, word], {"CLIP_ID": "given"}, env.Env("us-east-2", "us-east-1", None)
    )
    out, _ = proc.communicate(timeout=60)
    child = json.loads(out)
    assert proc.returncode == 0 and child["argv"] == [word] and not (repo.ROOT / "pwned").exists()
    assert child["stdin"] == "" and child["leader"]  # stdin /dev/null; a stop signals its own process group
    e = child["env"]
    assert not {"DRY_RUN", "BASH_ENV", "HF_TOKEN", "PAI_LEFTOVER"} & set(e), "only pass_env()'s allowlist is inherited"
    assert (e["CLIP_ID"], e["REGION"], e["SRC_REGION"], e["PYTHON"]) == (
        "given",
        "us-east-2",
        "us-east-1",
        sys.executable,
    )
    assert (e["AWS_PROFILE"], e["HTTPS_PROXY"]) == ("ops", "http://proxy:3128")
    r = runner.capture([sys.executable, "-c", "import sys; print('status'); sys.exit(3)"], timeout=60)
    assert (r.returncode, r.stdout) == (3, "status\n")
    with pytest.raises(subprocess.TimeoutExpired):
        runner.capture([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5)


def test_spawn_gives_the_child_a_text_on_stdin_that_it_reads_as_a_path():
    # the review page's labels (LABELS_FILE /dev/stdin): more than a pipe holds, so a thread writes it
    text = "x" * 200_000 + "\n"
    read = "import pathlib; print(len(pathlib.Path('/dev/stdin').read_text()))"
    proc = runner.spawn([sys.executable, "-I", "-c", read], stdin=text)
    assert (proc.stdout.read(), proc.wait(timeout=60)) == (f"{len(text)}\n", 0)


@pytest.mark.parametrize("bad", ["touch pwned", [], ["echo", 1]])
def test_the_runner_starts_an_argv_list_only_never_a_command_line(bad):
    for start in (runner.run, runner.spawn, lambda a: runner.capture(a, timeout=5), runner.exec_):
        with pytest.raises(TypeError):
            start(bad)
    assert not (repo.ROOT / "pwned").exists()


def test_a_repo_module_loads_without_leaving_its_folders_or_siblings_behind(monkeypatch):
    siblings = ("clip_index", "vector_index", "tag_schema", "recording_rig", "recording_s3")
    for m in siblings:
        monkeypatch.delitem(sys.modules, m, raising=False)
    # another test can leave a repository folder on sys.path: start without them, so the loader adds its own
    repo_dirs = (str(repo.ROOT / "containers"), str(repo.ROOT / "scripts"))
    monkeypatch.setattr(sys, "path", [p for p in sys.path if not p.startswith(repo_dirs)])
    path = list(sys.path)
    # query.py needs its folders on sys.path to load. ncore_convert.py puts its own there (scripts/ too)
    qs = repo.load.__wrapped__("containers/search/query.py", ("containers/search", "containers/search_tags"))
    nc = repo.load.__wrapped__("containers/recording/ncore_convert.py")
    assert sys.path == path
    assert not set(siblings) & set(sys.modules)
    assert qs.clip_index.EXAMPLE_KEY and nc.rig.DRIVE_ID  # the loaded modules keep their own references


def test_two_first_loads_at_once_take_turns_so_neither_drops_the_other_s_folder(monkeypatch, tmp_path):
    # pai ui's request threads can load two modules at once: if b ended while a loads, b would restore a sys.path
    # without a's folder, and a's import of its sibling would fail. So a starts only after b (b's wait for a ends at
    # its timeout)
    gate = types.SimpleNamespace(b_in=threading.Event(), a_in=threading.Event(), b_out=threading.Event())
    monkeypatch.setitem(sys.modules, "_load_gate", gate)
    monkeypatch.setattr(repo, "ROOT", tmp_path)
    tag = token_hex(4)
    (tmp_path / f"a_{tag}").mkdir()
    (tmp_path / f"a_{tag}" / f"sib_{tag}.py").write_text("X = 1\n")
    (tmp_path / f"a_{tag}" / "mod.py").write_text(
        f"import _load_gate as g\ng.a_in.set()\ng.b_out.wait(1)\nimport sib_{tag} as sib\n"
    )
    (tmp_path / f"b_{tag}.py").write_text("import _load_gate as g\ng.b_in.set()\ng.a_in.wait(1)\n")
    got, errs = {}, []

    def run(k, *args):
        try:
            got[k] = repo.load(*args)
        except Exception as e:  # noqa: BLE001  the test reports it
            errs.append(e)
        if k == "b":
            gate.b_out.set()

    tb = threading.Thread(target=run, args=("b", f"b_{tag}.py"))
    ta = threading.Thread(target=run, args=("a", f"a_{tag}/mod.py", (f"a_{tag}",)))
    tb.start()
    assert gate.b_in.wait(5)
    ta.start()
    tb.join(10)
    ta.join(10)
    assert not errs and got["a"].sib.X == 1 and set(got) == {"a", "b"}
    assert repo.load(f"a_{tag}/mod.py", (f"a_{tag}",)) is got["a"]  # still loaded once


def test_state_machines_are_read_by_name_ten_a_call(no_aws):
    from stacks.ssm_contract import CONTRACT

    # every state machine of the component (it also holds the digest of the library Report job's code)
    assert set(sfn.MACHINE_KEYS) == {k for k in CONTRACT["orchestration"] if k.endswith("-state-machine-arn")}
    aws = core_aws.session(env.Env("us-east-2", "us-east-1", None))
    published = {"improve-loop-state-machine-arn": LOOP_SM, "nurec-stage-state-machine-arn": NUREC_SM}
    names = [contract.name("orchestration", k) for k in sfn.MACHINE_KEYS]
    by_name = {contract.name("orchestration", k): v for k, v in published.items()}
    reader = Reader(aws)
    # LAKE_MACHINES: from the data-lake region's contract, one call per component
    lake_names = {
        c: [contract.name(c, k) for k, (kc, _d) in sfn.LAKE_MACHINES.items() if kc == c]
        for c in sorted({c for c, _d in sfn.LAKE_MACHINES.values()})
    }
    with Stubber(aws.client("ssm")) as stub, Stubber(aws.client("ssm", "lake")) as lake:  # by name, never decrypted
        for i in range(0, len(names), contract.BATCH):
            chunk = names[i : i + contract.BATCH]
            stub.add_response(
                "get_parameters",
                {
                    "Parameters": [{"Name": n, "Value": by_name[n]} for n in chunk if n in by_name],
                    "InvalidParameters": [n for n in chunk if n not in by_name],
                },
                {"Names": chunk},
            )
        for chunk in lake_names.values():
            lake.add_response("get_parameters", {"Parameters": [], "InvalidParameters": chunk}, {"Names": chunk})
        # every key's ARN comes from those calls
        assert [reader.machine_arn(k) for k in sfn.MACHINE_KEYS] == [published.get(k) for k in sfn.MACHINE_KEYS]
        stub.assert_no_pending_responses()
        lake.assert_no_pending_responses()
        assert reader.state_machines() == published
        # the values are kept: the machine of an execution needs no second read
        assert (
            reader.our_execution(LOOP_SM.replace(":stateMachine:", ":execution:") + ":x")
            == "improve-loop-state-machine-arn"
        )


def test_the_checks_run_only_their_read_only_scripts(cli_calls):
    tree = ast.parse((repo.ROOT / "tests/test_scripts.py").read_text())
    read_only = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "READ_ONLY_SCRIPTS"
    )
    assert set(checks.SCRIPTS.values()) <= set(read_only)
    for name, script in checks.SCRIPTS.items():
        assert cli.root.commands[name].kind == kinds.READ, name
        r = CliRunner().invoke(cli.root, [name, "--region", "us-east-2"])
        assert r.exit_code == 0 and cli_calls[-1]["argv"] == [script], (name, r.output)


def test_a_cache_fill_is_checked_before_it_starts():
    """The keys of both lists (the GPU list first): default and all select both sides, a key its own."""
    m = cache.manifest()
    lake = m["lake"]
    defaults = [*m["default_models"], *lake["default_models"]]
    assert lake["default_models"] and not set(lake["models"]) & set(m["models"])
    assert cache.fill_env() == ({"MODELS": "default", "FILL": "all", "FORCE": "0"}, defaults)
    assert cache.fill_env("all", "models", True)[1] == [*m["models"], *lake["models"]]
    assert cache.fill_env(fill="curator") == ({"MODELS": "default", "FILL": "curator", "FORCE": "0"}, [])
    key = lake["default_models"][0]
    assert cache.fill_env(f"{key},alpamayo1", "image") == (
        {"MODELS": f"{key},alpamayo1", "FILL": "image", "FORCE": "0"},
        [key, "alpamayo1"],
    )
    for bad in (
        ("nope",),
        ("alpamayo1;rm",),
        (f"default,{key}",),
        ("default", "everything"),
        ("default", "all", "1"),
    ):
        with pytest.raises(errors.BadKey):
            cache.fill_env(*bad)


def test_the_data_lake_fill_s_markers_and_tars_are_keys_that_a_read_may_open():
    lake = cache.manifest()["lake"]
    for m in (v for k, v in lake["models"].items() if not k.startswith("_")):
        prefixes.check_key("lake", m["key"])
        prefixes.check_key("lake", m["marker"])
        with pytest.raises(errors.KeyRefused):  # the artifacts bucket keeps its own list
            prefixes.check_key("gpu", m["marker"])
    for other in ("models/blocklist.tar", "cache-fill/blocklist.tar"):
        with pytest.raises(errors.KeyRefused):
            prefixes.check_key("lake", other)


# --- `cache status`: the latest build of each side, each in its own region ----------------------------------------
GPU_PROJECT, LAKE_PROJECT = "pai-auto-cache-fill", "pai-auto-lake-cache-fill"


class _CodeBuild:
    def __init__(self, builds: list[dict]):
        self.builds = builds  # newest first

    def list_builds_for_project(self, projectName, sortOrder):
        return {"ids": [b["id"] for b in self.builds if b["id"].startswith(projectName + ":")]}

    def batch_get_builds(self, ids):
        return {"builds": [b for b in self.builds if b["id"] in ids]}


class _SidesAws:
    """A GPU and a data-lake region with their SSM contract and builds; calls holds each client's (service, region)."""

    region, src_region = "us-east-2", "us-east-1"

    def __init__(self, params: dict[str, dict], builds: dict[str, list]):
        self.ssm = {r: FakeSSM(p) for r, p in params.items()}
        self.codebuild = {r: _CodeBuild(b) for r, b in builds.items()}
        self.calls: list[tuple[str, str]] = []

    def region_of(self, where):
        return {"gpu": self.region, "lake": self.src_region}.get(where, where)

    def client(self, service, where="gpu"):
        region = self.region_of(where)
        self.calls.append((service, region))
        return getattr(self, service)[region]


def _build(project: str, n: int, region: str) -> dict:
    return {
        "id": f"{project}:{n:08x}-0000-4000-8000-000000000000",
        "buildNumber": n,
        "buildStatus": "SUCCEEDED",
        "currentPhase": "COMPLETED",
        "buildComplete": True,
        "logs": {"deepLink": f"https://console.aws.amazon.com/cloudwatch/home?region={region}#logEvent:x"},
        "environment": {"environmentVariables": [{"name": "FILL", "value": "all", "type": "PLAINTEXT"}]},
    }


def _status(monkeypatch, fake, *args):
    monkeypatch.setattr(core_aws, "session", lambda _env: fake)
    argv = ["cache", "status", "--region", fake.region, "--src-region", fake.src_region, *args]
    return CliRunner().invoke(cli.root, argv)


def test_cache_status_shows_both_sides_and_takes_the_side_of_a_build_from_its_project(monkeypatch):
    gpu, lake = _build(GPU_PROJECT, 3, "us-east-2"), _build(LAKE_PROJECT, 4, "us-east-1")
    fake = _SidesAws(
        {
            "us-east-2": {contract.name("cache-fill", "project-name"): GPU_PROJECT},
            "us-east-1": {contract.name("lake-cache-fill", "project-name"): LAKE_PROJECT},
        },
        {"us-east-2": [gpu], "us-east-1": [lake]},
    )
    r = _status(monkeypatch, fake, "--json")
    assert r.exit_code == 0, r.output
    got = json.loads(r.output)
    assert set(got) == {"gpu", "lake"} and (got["gpu"]["id"], got["lake"]["id"]) == (gpu["id"], lake["id"])
    assert got["lake"]["build_url"].startswith("https://us-east-1.console.aws.amazon.com/codesuite/codebuild/")
    assert ("codebuild", "us-east-1") in fake.calls and ("codebuild", "us-east-2") in fake.calls
    r = _status(monkeypatch, fake)
    assert r.exit_code == 0, r.output
    assert "GPU side (PhysicalAiAutoCacheFill, us-east-2):" in r.output and gpu["id"] in r.output
    assert "data-lake side (PhysicalAiAutoLakeCacheFill, us-east-1):" in r.output and lake["id"] in r.output
    # --build: the side of its project, read in that side's region only
    fake.calls.clear()
    r = _status(monkeypatch, fake, "--build", lake["id"], "--json")
    assert r.exit_code == 0 and json.loads(r.output) == {"lake": got["lake"]}, r.output
    assert ("codebuild", "us-east-2") not in fake.calls
    r = _status(monkeypatch, fake, "--build", "other-project:00000005-0000-4000-8000-000000000000")
    assert r.exit_code == 1 and f"the ID of a {GPU_PROJECT} or {LAKE_PROJECT} build" in r.output
    # an ID of another form is refused before any read
    fake.calls.clear()
    r = _status(monkeypatch, fake, "--build", f"{GPU_PROJECT}:x; rm -rf /")
    assert r.exit_code == 1 and "is not a CodeBuild build ID" in r.output and not fake.calls, r.output


def test_cache_status_shows_the_setting_of_a_side_that_is_not_deployed(monkeypatch):
    lake_only = _SidesAws(
        {"us-east-2": {}, "us-east-1": {contract.name("lake-cache-fill", "project-name"): LAKE_PROJECT}},
        {"us-east-2": [], "us-east-1": []},
    )
    r = _status(monkeypatch, lake_only, "--json")
    assert r.exit_code == 0, r.output
    assert json.loads(r.output) == {
        "gpu": {
            "deployed": False,
            "stack": "PhysicalAiAutoCacheFill",
            "region": "us-east-2",
            "setting": "[tools.cache-fill] enabled = true in pai.toml",
            "deploy": f"{CLI} infra deploy PhysicalAiAutoCacheFill --region us-east-2",
        },
        "lake": None,
    }
    assert ("codebuild", "us-east-2") not in lake_only.calls
    r = _status(monkeypatch, lake_only)
    assert r.exit_code == 0, r.output
    assert (
        "GPU side: PhysicalAiAutoCacheFill is not deployed in us-east-2. It needs [tools.cache-fill] enabled = true in "
        f"pai.toml; deploy it with `{CLI} infra deploy PhysicalAiAutoCacheFill --region us-east-2`"
    ) in r.output
    assert "data-lake side (PhysicalAiAutoLakeCacheFill, us-east-1):\n  no builds yet" in r.output
    # neither side: both settings, the data-lake side with where its region comes from, and exit 1
    r = _status(monkeypatch, _SidesAws({"us-east-2": {}, "us-east-1": {}}, {"us-east-2": [], "us-east-1": []}))
    assert r.exit_code == 1, r.output
    assert "data-lake side: PhysicalAiAutoLakeCacheFill is not deployed in us-east-1. It needs [stages.captions]" in (
        r.output
    )
    hint = "a data lake in another region: --src-region / SRC_REGION"
    assert f"`{CLI} infra deploy PhysicalAiAutoLakeCacheFill --region us-east-1`; {hint}" in r.output

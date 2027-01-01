"""Offline checks of the shell / Python sources and the read-only contract of `preflight` / status / smoke."""

from __future__ import annotations

import io
import json
import os
import py_compile
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import types
import urllib.request
import zipfile
from pathlib import Path

import pytest

import cfn
from helpers import (
    SETTINGS_ENV,
    code_only,
    fake_aws_cli,
    fake_aws_env,
    load_module,
    tracked_files,
    write_exe,
    write_pins_env,
)
from helpers import fake_hf_hub as _hf_hub
from runners import RUNNERS
from stacks import layout, pins

ROOT = cfn.REPO_ROOT


@pytest.mark.parametrize("path", tracked_files("*.sh"))
def test_shell_syntax(path):
    r = subprocess.run(["bash", "-n", path], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("path", tracked_files("*.py"))
def test_python_compiles(path, tmp_path):
    py_compile.compile(str(ROOT / path), cfile=str(tmp_path / "x.pyc"), doraise=True)


# --- `preflight` / status / smoke must stay read-only ---------------------------------------------------
READ_ONLY_SCRIPTS = [
    "bin/lib/checks.sh",
    "bin/lib/gpu_types.sh",
    "bin/lib/region.sh",
    "bin/preflight.sh",
    "bin/status.sh",
    "bin/smoke.sh",
    "bin/lib/net_check.sh",
    "bin/setup.sh",
]
READ_ONLY_OP = re.compile(r"^(describe-|list-|get-|head-|batch-get-)")
# these return secret values or objects: never allowed
FORBIDDEN_OPS = {
    "get-secret-value",
    "get-parameter",
    "get-parameters",
    "get-parameters-by-path",
    "get-object",
    "get-login-password",
    "get-authorization-token",
}
_AWS_CALL = re.compile(r"\baws\s+([a-z][a-z0-9-]*)\s+([a-z][a-z0-9-]*)")
# the one call that is not a read: net_check.sh invokes the PreflightCheck Lambda, which reads the HF and NGC
# secrets, makes outbound GETs and changes nothing
NOT_A_READ_OK = {("bin/lib/net_check.sh", "lambda", "invoke")}


@pytest.mark.parametrize("path", READ_ONLY_SCRIPTS)
def test_check_scripts_are_read_only(path):
    code = code_only((ROOT / path).read_text())
    calls = _AWS_CALL.findall(code)
    assert calls or path.endswith("checks.sh"), f"{path}: no aws calls found (parser broken?)"
    if path == "bin/lib/checks.sh":  # it sources region.sh only, never contract.sh (get-parameter)
        sourced = [Path(s.strip('"')).name for s in re.findall(r"^\. (.*)$", code, re.M)]
        assert sourced == ["region.sh"], sourced
    for svc, op in calls:
        if (svc, op) in {("sts", "get-caller-identity"), ("configure", "get")} or (path, svc, op) in NOT_A_READ_OK:
            continue
        assert op not in FORBIDDEN_OPS, f"{path}: aws {svc} {op} reads secret values or objects"
        assert READ_ONLY_OP.match(op), f"{path}: aws {svc} {op} is not a read-only call"
    assert "--with-decryption" not in code, path
    assert "aws s3 " not in code.replace("aws s3api", ""), f"{path}: use s3api head-* (aws s3 cp/sync/rm write)"


# The UI's Checks page runs these scripts on a POST without --operate: besides the aws calls above, the only other
# programs they may start are the version probes and the read-only licence check. A command word is the first word
# after a shell separator or keyword, never a word inside a message
_COMMAND_WORD = re.compile(
    r"(?:^|[;&|]|\$\(|<\(|\b(?:then|do|else|if|elif|while|until)\b|!)[ \t]*"
    r"(?!(?:then|do|else|if|elif|while|until)\b)([a-z][\w.-]*)"
    r"(?=[ \t;)]|$)(?=(.*))",
    re.M,
)  # the rest of the line is looked at, not consumed
# programs that write, deploy, fetch or run other code: never a command of a read-only check script
_WRITE_TOOLS = {
    "npx",
    "npm",
    "curl",
    "wget",
    "docker",
    "kubectl",
    "eksctl",
    "helm",
    "git",
    "make",
    "cdk",
    "terraform",
    "pip",
    "pip3",
    "uv",
    "ssh",
    "scp",
    "rsync",
    "sudo",
    "tee",
    "dd",
    "bash",
    "sh",
    "eval",
    "exec",
    "source",
    "openssl",
    "nc",
}
# The python3 commands of the check scripts (test_check_helper_modules_start_no_program)
_PYTHON_OK = (
    "-I scripts/hf_access.py check",
    "-c 'import sys; print(sys.version.split()[0])'",
    "-I stacks/network.py check",
    "-I stacks/network.py preflight",
    "-I stacks/network.py agentcore-azs",
    "-I stacks/storage.py byo",
    "-I stacks/storage.py restricted-check",
    "-I bin/lib/anonymise_setup.py",
    "-I bin/lib/checklist.py",
    '-I "$_PAI_NET_ROOT/containers/preflight_check/handler.py" preflight',
    "-I stacks/sfn_runner/stages.py ngc-stages",  # prints the stages with ngc_key: no AWS call, no file
)
# the one other script that a check script may run: the token and network check
_SCRIPT_OK = {"bash": "bin/lib/net_check.sh"}
# The CLI's Python (it has boto3) runs only checks that never write, each with its own test: the clock, the Flywheel
# registry, the search index and the
# licence terms of the public datasets: ListObjectsV2 and GetObject of catalog/licences/ and ListObjectsV2 of
# catalog/drives/
_CLI_PYTHON = re.compile(r'"?\$\{?PYTHON\b[^"\s]*"?(.*)')
_CLI_PYTHON_OK = (
    "-I scripts/run_catalog.py clock ",
    "-I scripts/flywheel/registry.py check ",
    "-I bin/lib/search_index.py built ",
    "-I scripts/drive_catalog.py terms ",
)


def _command_words(code: str) -> list[tuple[str, str]]:
    return [(w, rest.strip()) for w, rest in _COMMAND_WORD.findall(code)]


def test_the_command_word_scan_finds_writes():
    found = {
        w
        for w, _ in _command_words(
            "x=1; npx cdk deploy\nif true; then curl -X POST u; fi\nY=$(git push)\n"
            'a && make deploy\n  docker run x | tee f\nwarn "run make credentials WHAT=x"'
        )
    }
    assert {"npx", "curl", "git", "make", "docker", "tee"} <= found and "credentials" not in found


@pytest.mark.parametrize("path", READ_ONLY_SCRIPTS)
def test_check_scripts_start_no_other_programs(path):
    code = code_only((ROOT / path).read_text())
    words = _command_words(code)
    assert words, f"{path}: no commands found (parser broken?)"
    for w, rest in words:
        if w in _SCRIPT_OK and rest.split()[:1] == [_SCRIPT_OK[w]]:
            continue
        assert w not in _WRITE_TOOLS, f"{path}: {w} {rest[:60]}"
        if w == "python3":
            assert rest.startswith(_PYTHON_OK), f"{path}: python3 {rest[:60]}"
        if w == "node":
            assert rest.startswith("--version"), f"{path}: node {rest[:60]}"
    for rest in _CLI_PYTHON.findall(code):
        assert rest.strip().startswith(_CLI_PYTHON_OK + _PYTHON_OK), f"{path}: $PYTHON {rest[:60]}"


def test_the_search_index_check_only_reads():
    calls = re.findall(r'_aws\(\s*"([a-z0-9]+)",\s*"([a-z0-9-]+)"', (ROOT / "bin/lib/search_index.py").read_text())
    assert sorted(calls) == [("s3api", "get-object"), ("s3api", "list-objects-v2")]


@pytest.mark.parametrize(
    "path", ["stacks/network.py", "stacks/storage.py", "bin/lib/anonymise_setup.py", "bin/lib/checklist.py"]
)
def test_check_helper_modules_start_no_program(path):
    # the check scripts run these: standard library only, and they start nothing
    src = (ROOT / path).read_text()
    top = {m.split(".")[0] for m in re.findall(r"^(?:import|from) ([\w.]+)", src, re.M)}
    assert top <= {"__future__", "ipaddress", "json", "re", "runpy", "sys", "pathlib", "dataclasses", "typing", "os"}, (
        top
    )
    assert not re.search(r"\b(subprocess|os\.system|os\.exec|os\.spawn|boto3|urllib)\b", src)


def _region_env(tmp_path, **env) -> dict:
    """A fake aws with the profile region `profile-region`. It records any other call in aws.calls."""
    e = fake_aws_env(
        tmp_path,
        f'''case "$*" in
      "configure get region") echo profile-region ;;
      *) echo "$*" >> "{tmp_path / "aws.calls"}"; exit 1 ;;
    esac
    ''',
    )
    e.pop("REGION")
    return {**e, **env}


@pytest.mark.parametrize("lib", ["bin/lib/region.sh", "bin/lib/contract.sh", "bin/lib/checks.sh"])
@pytest.mark.parametrize(
    "env,want",
    [
        ({"REGION": "r1", "AWS_REGION": "r2", "AWS_DEFAULT_REGION": "r3"}, "r1"),
        ({"AWS_REGION": "r2", "AWS_DEFAULT_REGION": "r3"}, "r2"),
        ({"AWS_DEFAULT_REGION": "r3"}, "r3"),
        ({}, "profile-region"),
    ],
    ids=["REGION", "AWS_REGION", "AWS_DEFAULT_REGION", "profile"],
)
def test_pai_region_is_one_function_for_every_lib(tmp_path, lib, env, want):
    """contract.sh and checks.sh source region.sh, with no AWS call on source."""
    r = subprocess.run(
        ["bash", "-c", '. "$1"; pai_region', "_", str(ROOT / lib)],
        env=_region_env(tmp_path, **env),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (r.returncode, r.stdout) == (0, f"{want}\n"), r.stderr
    assert not (tmp_path / "aws.calls").exists()


def test_resolve_regions_takes_pai_region(tmp_path):
    base = _region_env(tmp_path)

    def run(**env):
        return subprocess.run(
            ["bash", "-c", '. "$1/bin/lib/checks.sh"; resolve_regions; echo "$REGION $SRC_REGION"', "_", str(ROOT)],
            env={**base, **env},
            capture_output=True,
            text=True,
            timeout=30,
        )

    assert run(AWS_DEFAULT_REGION="r3").stdout == "r3 r3\n"
    assert run(REGION="r1", SRC_REGION="lake").stdout == "r1 lake\n"
    assert run().stdout == "profile-region profile-region\n"
    write_exe(tmp_path / "bin", "aws", "exit 1\n")  # no profile region either
    r = run()
    assert r.returncode == 2 and "no region" in r.stderr


@pytest.mark.parametrize("script", ["bin/preflight.sh", "bin/status.sh", "bin/smoke.sh"])
def test_check_scripts_without_aws_cli_exit_2(script, tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for tool in ("bash", "dirname", "awk", "cut", "grep", "printf", "cat", "tr"):
        t = shutil.which(tool)
        if t:
            os.symlink(t, bindir / tool)
    env = {"PATH": str(bindir), "HOME": str(tmp_path), "REGION": "us-east-2"}
    r = subprocess.run(["bash", script], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)  # bindir/bash
    assert r.returncode == 2, (r.returncode, r.stdout[-500:], r.stderr[-500:])


HF_ARN = "arn:aws:secretsmanager:r1:123456789012:secret:HfToken056A5198-AbCdEf"
FAKE_HF_TOKEN = "hf_" + "SECRETTOKEN"  # a fake token, built at run time (tests/AGENTS.md)


def _credentials(tmp_path, what: str, stdin: str, **extra):
    """bin/bootstrap-secrets.sh <what> against a fake aws: put-secret-value appends its stdin to aws.secrets, and the
    data-lake region has no PhysicalAiAutoLakeCacheFill. Returns (result, aws argv lines, put-parameter requests)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    calls, reqs, secrets = tmp_path / "aws.calls", tmp_path / "aws.requests", tmp_path / "aws.secrets"
    env = fake_aws_env(
        tmp_path,
        f"""\
        echo "$*" >> "{calls}"
        case "$*" in *"ssm get-parameter --name /pai-auto/base/hf-secret-arn "*) echo "{HF_ARN}"; exit ;; esac
        case "$*" in *"ssm get-parameter --name /pai-auto/lake-cache-fill/hf-secret-arn "*)
          echo "An error occurred (ParameterNotFound) when calling the GetParameter operation:" >&2; exit 254 ;; esac
        case "$1 $2" in
          "ssm describe-parameters") echo None ;;
          "ssm put-parameter") cat >> "{reqs}"; echo >> "{reqs}"; echo 1 ;;
          "secretsmanager list-secret-version-ids") echo 1 ;;
          "secretsmanager put-secret-value") cat >> "{secrets}"; echo >> "{secrets}"; echo v2 ;;
          *) exit 1 ;;
        esac
        """,
    )
    r = subprocess.run(
        ["bash", str(ROOT / "bin/bootstrap-secrets.sh"), what],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=60,
        env={**env, "REGIONS": "r1", "SKIP_HF_CHECK": "1", **extra},
    )
    text = calls.read_text() if calls.exists() else ""
    values = reqs.read_text().splitlines() if reqs.exists() else []
    puts = [l.split() for l in text.splitlines() if l.startswith("ssm put-parameter ")]
    put = [
        {
            "Name": a[a.index("--name") + 1],
            "Type": a[a.index("--type") + 1],
            "Overwrite": "--overwrite" in a,
            "Value": v,
        }
        for a, v in zip(puts, values)
    ]
    return r, text, put


def test_credentials_hf_writes_the_secret_from_stdin(tmp_path):
    """The token reaches neither argv nor the output. A value that the runners refuse is refused before any write."""
    r, calls, put = _credentials(tmp_path, "hf", FAKE_HF_TOKEN + "\n")
    assert r.returncode == 0 and not put, r.stdout + r.stderr
    assert (
        f"secretsmanager put-secret-value --region r1 --secret-id {HF_ARN} --secret-string file:///dev/stdin" in calls
    )
    assert (tmp_path / "aws.secrets").read_text().split() == [FAKE_HF_TOKEN]
    assert FAKE_HF_TOKEN not in calls + r.stdout + r.stderr
    r, calls, put = _credentials(tmp_path / "not-hf", "hf", "nvapi-SECRETKEY\n")
    assert r.returncode == 1 and "does not start with hf_" in r.stderr, r.stderr
    assert not put and "put-secret-value" not in calls and "SECRETKEY" not in calls


def test_check_lib_exit_codes(tmp_path):
    def run(body: str) -> int:
        s = tmp_path / "t.sh"
        s.write_text(f". {ROOT}/bin/lib/checks.sh\n{body}\nfinish\n")
        return subprocess.run(["bash", str(s)], capture_output=True).returncode

    assert run("pass a; skip b; warn c") == 0
    assert run("skip a; skip b") == 10
    assert run("pass a; fail b") == 4
    assert run("") == 10


def test_hf_gated_check(monkeypatch):
    """Each line reads the first byte of a payload that needs the accepted licence (never an open file such as
    README.md), at the pinned revision, with no redirect. A missing licence exits 3 and a rejected token 2. The token
    reaches no line, argv or URL."""
    ha = load_module("hf_access", ROOT / "scripts/hf_access.py")
    token = FAKE_HF_TOKEN
    seen = _hf_hub(
        ha, monkeypatch, token, lambda url: 403 if "/Cosmos-Guardrail1/" in url else 404 if "-NuRec/" in url else 302
    )
    rc, lines = ha.check(token, pins.HF_GATED)
    assert rc == 3 and len(lines) == 1 + len(pins.HF_GATED)
    assert lines[0][0] == "PASS" and "pai-pipeline" in lines[0][1] and "example.com" not in lines[0][1]
    for e, (level, msg) in zip(pins.HF_GATED, lines[1:]):
        if e["repo"] == "nvidia/Cosmos-Guardrail1":
            assert level == "FAIL" and all(x in msg for x in (e["repo"], e["licence"], "pai-pipeline")), msg
        elif e["repo"] == "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec":
            assert level == "FAIL" and "not found at the pinned revision" in msg, msg
        else:
            assert level == "PASS" and e["repo"] in msg, msg
    resolves = [(u, fb) for u, fb in seen if "/resolve/" in u]
    assert len(resolves) == len(pins.HF_GATED) and all(fb for _, fb in resolves)
    for e, (url, _) in zip(pins.HF_GATED, resolves):
        assert f"/{e['repo']}/resolve/{e['revision']}/" in url and ("/datasets/" in url) == (e["type"] == "dataset")
        assert url.endswith("/" + e["payload"]) and "/resolve/main/" not in url, url
        assert e["payload"].rsplit("/", 1)[-1] not in {"README.md", ".gitattributes", "config.json"}
    assert token not in repr(lines) + repr(seen)
    _hf_hub(ha, monkeypatch, token, lambda url: 404)
    assert ha.check(token, pins.HF_GATED)[0] == 0  # a stale pin is a FAIL line, not a missing licence

    # a repository only one command needs (HF_GATED "only") is a WARN in `preflight`, a FAIL for its runner
    only = [e for e in pins.HF_GATED if e.get("only")]
    assert {e["repo"]: e["only"] for e in only} == {
        pins.COSMOS_PREDICT2_T2I[0]: "`launch nurec-render`",
        "nvidia/omni-dreams-models": "`launch alpasim --renderer omnidreams`",
    }
    _hf_hub(ha, monkeypatch, token, lambda url: 403)
    rc, lines = ha.check(token, only)
    assert rc == 3 and [lvl for lvl, _ in lines[1:]] == ["WARN"] * len(only)
    assert all(f"needed only for {e['only']}" in msg for e, (_, msg) in zip(only, lines[1:]))
    assert [lvl for lvl, _ in ha.check(token, only, runner=True)[1][1:]] == ["FAIL"] * len(only)

    seen = _hf_hub(ha, monkeypatch, token, whoami=401)
    rc, lines = ha.check(token, pins.HF_GATED)
    assert (rc, [lvl for lvl, _ in lines], len(seen)) == (2, ["FAIL"], 1)

    req = urllib.request.Request("https://huggingface.co/x")
    assert ha._NoRedirect().redirect_request(req, None, 302, "Found", {}, "https://cdn.example/x") is None
    # both callers pipe the token on stdin, and neither asks for the main revision
    for path in ("bin/preflight.sh", "bin/bootstrap-secrets.sh"):
        code = code_only((ROOT / path).read_text())
        runs = [ln for ln in code.splitlines() if re.search(r'hf_access\.py"? check\b', ln)]
        piped = r'\|\s*(?:python3|"\$\{PYTHON:-python3\}") [^|]*hf_access\.py"? check(?: 2>/dev/null)?\)'
        assert runs and all(re.search(piped, ln) for ln in runs), f"{path}: the token goes on stdin, not on argv"
        assert "/resolve/main/" not in code, path


def test_hf_runner_check(monkeypatch, capsys, tmp_path):
    """The runner mode of scripts/hf_token.sh. A 404 is a WARN with exit 0: the runner downloads at its own revision.
    A payload's 401 or 403 exits 3, a rejected token 2."""
    ha = load_module("hf_access", ROOT / "scripts/hf_access.py")
    token = FAKE_HF_TOKEN
    gated = tmp_path / "hf_gated.json"
    gated.write_text(json.dumps(pins.HF_GATED))

    def run(*repos):
        monkeypatch.setattr(sys, "stdin", io.StringIO(token))
        rc = ha.main(["runner", "--gated", str(gated), *repos])
        out = capsys.readouterr()
        assert token not in out.out + out.err
        return rc, [tuple(line.split("\t", 1)) for line in out.out.splitlines()]

    reason, ncore = "nvidia/Cosmos-Reason2-8B", "nvidia/PhysicalAI-Autonomous-Vehicles-NCore"
    seen = _hf_hub(ha, monkeypatch, token, lambda url: 403 if "-NCore/" in url else 302)
    rc, lines = run(reason, ncore, "nvidia/No-Such-Repo")
    assert rc == 3 and lines[0] == ("ACCOUNT", "pai-pipeline")
    assert [lvl for lvl, _ in lines[1:]] == ["PASS", "FAIL", "WARN"] and "No-Such-Repo" in lines[3][1]
    assert len([u for u, _ in seen if "/resolve/" in u]) == 2
    _hf_hub(ha, monkeypatch, token, lambda url: 404)
    rc, lines = run(reason)
    assert rc == 0 and [lvl for lvl, _ in lines] == ["ACCOUNT", "WARN"] and "not found" in lines[1][1]
    seen = _hf_hub(ha, monkeypatch, token)
    assert run() == (0, [("ACCOUNT", "pai-pipeline")]) and len(seen) == 1
    # a write token is shown, not refused (docs/deploy-and-run.md)
    _hf_hub(ha, monkeypatch, token, role="write")
    rc, lines = run()
    assert rc == 0 and lines[1][0] == "WARN" and "write token" in lines[1][1]
    _hf_hub(ha, monkeypatch, token, whoami=None)
    rc, lines = run(reason)
    assert rc == 0 and [lvl for lvl, _ in lines] == ["WARN"]
    _hf_hub(ha, monkeypatch, token, whoami=401)
    assert run(reason)[0] == 2
    assert ha.main(["runner", str(gated)]) == 1  # usage


HF_CONTRACT_ARN = "arn:aws:secretsmanager:us-east-2:123456789012:secret:HfToken056A5198-AbCdEf"
# The placeholder that the secret holds before `secrets set hf`, and an HF_TOKEN that a runner inherits
FAKE_PLACEHOLDER = "x7Q!generatedPlaceholder"
FAKE_INHERITED = "inherited"


def _hf_token(tmp_path, body: str, secret: str = FAKE_HF_TOKEN, access: str = "", aws_error: str = ""):
    """Run `body` after scripts/hf_token.sh against a fake aws. The hf_access.py stub records its argv and stdin and
    runs the bash `access`. Returns (result, aws argv lines, the stub's records)."""
    stubs, rec = tmp_path / "stubs", tmp_path / "access.rec"
    stubs.mkdir(parents=True)
    stub = tmp_path / "hf_access_stub.py"
    (tmp_path / "access.sh").write_text(access or 'printf "ACCOUNT\\tpai-pipeline\\n"')
    stub.write_text(
        f"import subprocess, sys\nopen({str(rec)!r}, 'a').write(repr(sys.argv[1:]) + ' ' + sys.stdin.read() + '\\n')\n"
        f"sys.exit(subprocess.call(['bash', {str(tmp_path / 'access.sh')!r}]))\n"
    )
    calls = tmp_path / "aws.calls"
    write_exe(
        stubs,
        "aws",
        f"""\
        echo "$*" >> "{calls}"
        case "$*" in
          "ssm get-parameter --name /pai-auto/base/hf-secret-arn "*) echo "{HF_CONTRACT_ARN}" ;;
          "secretsmanager get-secret-value --secret-id {HF_CONTRACT_ARN} "*)
            [ -z "{aws_error}" ] || {{ echo "An error occurred ({aws_error}) when calling the GetSecretValue operation" >&2; exit 254; }}
            printf '%s\\n' "{secret}" ;;
          "s3 cp s3://gpu-bucket/code/scripts/hf_access.py "*) cp "{stub}" "$4" ;;
          "s3 cp s3://gpu-bucket/code/scripts/hf_gated.json "*) echo [] > "$4" ;;
          *) exit 1 ;;
        esac
        """,
    )
    write_exe(stubs, "timeout", 'shift; exec "$@"\n')  # not on every host; the helper's limit is not under test
    lib = tmp_path / "lib"
    lib.mkdir()
    shutil.copy(ROOT / "scripts/hf_token.sh", lib)
    script = tmp_path / "body.sh"  # $1: the folder of hf_token.sh
    script.write_text('set -uo pipefail; BUCKET=gpu-bucket; . "$1/hf_token.sh"\n' + body)
    r = subprocess.run(
        ["bash", str(script), str(lib)],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{stubs}:{os.environ['PATH']}", "HOME": str(tmp_path), "HF_TOKEN": FAKE_INHERITED},
    )
    return r, calls.read_text() if calls.exists() else "", rec.read_text() if rec.exists() else ""


def test_hf_token_export_reads_the_secret_of_the_contract(tmp_path):
    """The value goes into HF_TOKEN and HUGGING_FACE_HUB_TOKEN, never argv or output. The placeholder (no hf_ prefix)
    and a failing read return 1 with the fix and unset the inherited token."""
    show = 'printf "%s|%s\\n" "$(printenv HF_TOKEN)" "$(printenv HUGGING_FACE_HUB_TOKEN)"'
    r, calls, _ = _hf_token(tmp_path / "ok", f"hf_token_export || exit 9; {show}")
    assert (r.returncode, r.stdout) == (0, f"{FAKE_HF_TOKEN}|{FAKE_HF_TOKEN}\n"), r.stderr
    assert FAKE_HF_TOKEN not in calls + r.stderr
    assert f"--secret-id {HF_CONTRACT_ARN} --query SecretString" in calls
    for case, kw, want in (
        ("placeholder", {"secret": FAKE_PLACEHOLDER}, "run `secrets set hf`"),
        ("denied", {"aws_error": "AccessDeniedException"}, "AccessDeniedException: redeploy"),
    ):
        r, calls, _ = _hf_token(
            tmp_path / case, 'hf_token_export && exit 0; echo "rc=$? token=${HF_TOKEN-unset}"', **kw
        )
        assert r.stdout == "rc=1 token=unset\n" and want in r.stderr, (case, r.stdout, r.stderr)
        assert "x7Q!generated" not in r.stdout + r.stderr and "hf_access" not in calls


@pytest.mark.parametrize(
    "access,rc,account",
    [
        ('printf "ACCOUNT\\tpai-pipeline\\nPASS\\tok\\n"', 0, "pai-pipeline"),
        ('printf "WARN\\tcould not read the HF account\\n"', 0, ""),  # Hub rate-limited / down
        ('printf "ACCOUNT\\tpai-pipeline\\nFAIL\\tno licence\\n"; exit 3', 1, "pai-pipeline"),  # licence missing
        ('printf "FAIL\\tHugging Face rejected the token\\n"; exit 2', 1, ""),  # token revoked
        ("exit 124", 0, ""),  # the check timed out
    ],
    ids=["pass", "warn", "licence", "rejected", "timeout"],
)
def test_hf_token_check_stops_only_on_a_rejected_token_or_a_missing_licence(tmp_path, access, rc, account):
    """The token goes on stdin. On an unreachable Hub, a timeout or a WARN, the downloads decide. HF_ACCOUNT is empty
    when the Hub did not answer."""
    r, _, rec = _hf_token(
        tmp_path,
        'hf_token_export && hf_token_check nvidia/Cosmos-Reason2-8B; echo "rc=$? acct=$HF_ACCOUNT"',
        access=access,
    )
    assert r.stdout.splitlines()[-1] == f"rc={rc} acct={account}", r.stdout + r.stderr
    argv, stdin = rec.rsplit(" ", 1)
    assert stdin.strip() == FAKE_HF_TOKEN and FAKE_HF_TOKEN not in argv
    assert argv.startswith("['runner', '--gated', ") and argv.endswith("'nvidia/Cosmos-Reason2-8B']")


def test_runner_hf_checks_name_pinned_repositories():
    """A name missing from HF_GATED would only print a WARN and check nothing."""
    gated = {e["repo"] for e in pins.HF_GATED}
    found = set()
    for path in tracked_files("scripts/*.sh"):
        for line in code_only((ROOT / path).read_text()).splitlines():
            if "hf_token_check" in line or "HF_REPOS" in line:
                found |= set(re.findall(r"\bnvidia/[A-Za-z0-9._-]+", line))
    assert found and found <= gated, sorted(found - gated)


def test_usdz_graft_map_never_leaves_a_partial_usdz(tmp_path, monkeypatch):
    """bin/usdz-graft-map.py reuses and uploads an existing --out file, so a failed build must not leave one."""
    g = load_module("usdz_graft_map", ROOT / "bin/usdz-graft-map.py")
    rig = json.dumps({"world_to_nre": {"matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]}, "T_world_base": [1]})
    ours, donor, out = tmp_path / "ours.usdz", tmp_path / "donor.usdz", tmp_path / "out.usdz"
    with zipfile.ZipFile(ours, "w") as z:
        z.writestr("metadata.yaml", "scene_id: clipgt-abc\nuuid: x\n")
        z.writestr("rig_trajectories.json", rig)
    with zipfile.ZipFile(donor, "w") as z:
        z.writestr("rig_trajectories.json", rig)
        z.writestr("map.xodr", "MAPDATA")
    monkeypatch.setattr(g, "aws", lambda *a, region: shutil.copy(ours, a[3]))
    monkeypatch.setattr(g, "RangeFile", lambda url, headers: open(donor, "rb"))

    g.build("bucket", "key", "token", "release", str(out), "us-east-2")
    assert "map.xodr" in zipfile.ZipFile(out).namelist() and not (tmp_path / "out.usdz.part").exists()

    out.unlink()
    donor.write_bytes(donor.read_bytes().replace(b"MAPDATA", b"XAPDATA"))  # CRC error while the copy is written
    with pytest.raises(zipfile.BadZipFile):
        g.build("bucket", "key", "token", "release", str(out), "us-east-2")
    assert not out.exists()


def test_usdz_graft_map_keeps_the_hf_token_off_a_redirect_to_another_host():
    """The Hub answers a range read with a 302 to its CDN. The token stays only on a redirect to huggingface.co (a
    renamed repository)."""
    g = load_module("usdz_graft_map_hdr", ROOT / "bin/usdz-graft-map.py")
    token = "hf_" + "a" * 34
    req = g.range_request("https://huggingface.co/x.usdz", {"Authorization": f"Bearer {token}"}, "bytes=0-0")
    follow = lambda url: g.SameHostAuth().redirect_request(req, None, 302, "Found", {}, url)  # noqa: E731
    cdn, hub = follow("https://cdn.example/x"), follow("https://huggingface.co/datasets/y.usdz")
    assert not cdn.has_header("Authorization") and cdn.get_header("Range") == "bytes=0-0"
    assert hub.get_header("Authorization") == f"Bearer {token}"


def test_ncore_prep_bin2txt_stops_when_the_text_model_has_other_image_ids(tmp_path, monkeypatch):
    """An image without 2D points writes a blank POINTS2D line. bin2txt reads the .txt model again to check the IDs."""
    prep = load_module("ncore_prep", ROOT / "scripts/ncore_prep.py")
    points2d = {"a.jpg": [7], "b.jpg": [7], "c.jpg": [7]}

    class Reconstruction:  # the slice of pycolmap.Reconstruction that bin2txt uses
        def __init__(self, path):
            self.cameras, self.points3D = {1: None}, {7: None}
            self.images = {i: types.SimpleNamespace(name=n, points2D=p) for i, (n, p) in enumerate(points2d.items(), 1)}

        def write_text(self, path):
            d = Path(path)
            (d / "cameras.txt").write_text("# Camera list\n1 PINHOLE 640 480 500 500 320 240\n")
            (d / "images.txt").write_text(
                "# Image list with two lines of data per image:\n"
                + "".join(
                    f"{i} 1 0 0 0 0 0 0 1 {im.name}\n" + " ".join(f"10.0 20.0 {p}" for p in im.points2D) + "\n"
                    for i, im in self.images.items()
                )
            )
            (d / "points3D.txt").write_text("# 3D point list\n7 0 0 1 255 255 255 0.5 1 0 2 0\n")
            (d / "frames.txt").write_text("# Frame list\n")

    monkeypatch.setitem(sys.modules, "pycolmap", types.SimpleNamespace(Reconstruction=Reconstruction))
    prep.bin2txt(tmp_path)
    assert not (tmp_path / "frames.txt").exists()
    points2d["b.jpg"] = []
    with pytest.raises(SystemExit, match=r"images\.txt: 1 IDs read, the model has 3 .*\['b\.jpg'\]"):
        prep.bin2txt(tmp_path)


# --- containers/curation/run_caption.sh, offline: S3 is a folder (helpers.fake_aws_cli), every other tool a stub ---
CAPTION_INDEX = "clips/source=own/drive_id=drv1/window=4s/clips.json"
CAPTION_DIR = CAPTION_INDEX.removesuffix("clips.json") + "clip=000000/"
CAPTION_PINS = pins.env()
LAKE_LIST = json.loads(pins.LAKE_GENERATED["lake_cache_manifest.json"]())
LAKE_TAR = LAKE_LIST["models"]["cosmos_guardrail1_lists"]["key"]
WORD_LISTS = ("custom", "exact_match", "whitelist", "nltk_data")
# Each text holds a word that no tool prints by itself. One passes the stand-in check below, one does not
CAPTION_TEXTS = {
    CAPTION_DIR + "front.captions.json": "a wet road at dusk, zqxfront",
    CAPTION_DIR + "rear.captions.json": "an unsafe crossing, zqxrear",
}
# The stand-in of the framework's presets module. MODE runner gives no runner and mute a FAIL_LINES line: both exit 2
CHECK_PRESETS = """
MODE = {mode!r}
def create_text_guardrail_runner(offload_model_to_cpu=False, raise_on_error=False):
    if MODE == "runner":
        raise RuntimeError("cannot load Qwen3Guard")
    return "runner"
def run_text_guardrail(text, runner):
    print("checking:", text)  # a framework log line that names the text
    if MODE == "mute":
        print("Unexpected error occurred when running Qwen3Guard guardrail: CUDA error")
    return "unsafe" not in text
"""
# The stub of caption.py: plan prints FAKE_PLAN ("<windows> <clips>"), generate exits 2 at the --offset FAKE_STOP_AT
CAPTION_STUB = r"""
import json, os, sys
a = sys.argv[1:]
step, opt = a[0], {a[i][2:]: a[i + 1] for i in range(1, len(a) - 1, 2)}
with open(os.environ["FAKE_STEPS"], "a") as f:
    f.write(step + "\n")
if step in ("plan", "generate"):
    with open(os.environ["FAKE_STEPS"] + ".max", "a") as f:
        f.write(opt.get("max-clips", "-") + "\n")
texts = json.loads(os.environ["FAKE_TEXTS"])
if step == "plan":
    print(os.environ.get("FAKE_PLAN", "2 4"))
    sys.exit(0)
if step == "generate":
    with open(os.environ["FAKE_STEPS"] + ".args", "a") as f:
        f.write(f"{opt['offset']} {opt['windows']}\n")
    if opt["offset"] == os.environ.get("FAKE_STOP_AT"):
        sys.exit(2)
    json.dump(texts, open(os.path.join(opt["texts"], "texts.json"), "w"))
    json.dump({}, open(os.path.join(opt["texts"], "generated.json"), "w"))
    open(opt["record"], "w").write(f"input s3://lake/clips/x{opt['offset']}.mp4 clip\n")
    sys.exit(0)
v = json.load(open(opt["verdicts"]))
json.dump(v, open(opt["guardrail-out"], "w"))
passed = [k for k in texts if v.get(k) == "pass"]
with open(opt["record"], "w") as f:
    f.writelines(f"output s3://lake/{k} captions\n" for k in passed)
    f.write(f"param captions_checked {len(texts)}\nparam captions_withheld {len(texts) - len(passed)}\n")
sys.exit(0 if passed else 1)
"""


def _member(name: str, kind=tarfile.REGTYPE, size: int = 0, link: str = "") -> tarfile.TarInfo:
    m = tarfile.TarInfo(name)
    m.type, m.size, m.linkname, m.mode = kind, size, link, 0o755 if kind == tarfile.DIRTYPE else 0o644
    return m


def _lists_tar(path: Path, extra: tuple = ()) -> Path:
    """The tar of the data-lake fill, plus the extra (name, tarfile type, link name) members."""
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as t:
        for name in ("blocklist", *(f"blocklist/{n}" for n in WORD_LISTS)):
            t.addfile(_member(name, tarfile.DIRTYPE))
        for n in WORD_LISTS:
            data = f"word of {n}\n".encode()
            t.addfile(_member(f"blocklist/{n}/list", size=len(data)), io.BytesIO(data))
        for name, kind, link in extra:
            t.addfile(_member(name, kind, link=link))
    return path


def _caption_host(tmp_path: Path, image: bool, presets: str) -> dict:
    """The job's host in tmp_path: the stubs on each call, and the S3 folder, the tar, the script and the image's
    environment on the first call only, so that a test can change them. Two runs share HOME."""
    stubs, home, tmp, opt = (tmp_path / d for d in ("stubs", "home", "tmp", "opt/pai-caption"))
    tmp_path.mkdir(parents=True, exist_ok=True)
    if not (tmp_path / "fakebin").exists():
        fake_aws_cli(tmp_path)
    for d in (stubs, home, tmp):
        d.mkdir(parents=True, exist_ok=True)
    (tmp_path / "presets.py").write_text(CHECK_PRESETS.format(mode=presets))
    py = sys.executable
    # the framework venv's python, with the stand-in. It notes the mode of the check's log file
    write_exe(
        tmp_path,
        "check-python",
        '[ "$1" != -I ] || shift\nt=""; p=""\nfor a; do [ "$p" != --texts ] || t=$a; p=$a; done\n'
        f'[ -z "$t" ] || ls -l "${{t%/*}}/check.log" > "{tmp_path}/check-log.mode"\n'
        f'exec "{py}" -I "$@" --presets-module "{tmp_path}/presets.py"\n',
        plain=True,
    )
    write_exe(stubs, "sudo", f'echo "$*" >> "{tmp_path}/sudo.calls"\n')
    write_exe(stubs, "pip", f'echo "$*" >> "{tmp_path}/pip.log"\n')
    write_exe(stubs, "curl", 'case "$1" in -sf) exit 7 ;; esac\n')  # no IMDS
    write_exe(stubs, "nvidia-smi", 'echo "${FAKE_DRIVER:-580.95.05}"\n')
    write_exe(
        stubs,
        "timeout",
        'while [ "${1:-}" = -k ]; do shift 2; done; shift\n'
        'case " $* " in *"/text-guard check "*) [ -z "${FAKE_CHECK_TIMEOUT:-}" ] || exit 124 ;; esac\nexec "$@"\n',
    )
    write_exe(
        stubs,
        "python3",
        'case "$*" in *"version_info < (3, 12)"*) [ -z "${FAKE_OLD_PYTHON:-}" ] || exit 1 ;;\n'
        '  *"import torch"*) echo "torch 2.6.0 cuda True"; exit 0 ;; esac\n'
        f'exec "{py}" "$@"\n',
    )
    # git and uv as text_guard_env runs them
    write_exe(
        stubs,
        "git",
        f'echo "$*" >> "{tmp_path}/git.log"\nif [ "$1" = init ]; then mkdir -p "$3"; exit 0; fi\nd=$2; shift 2\n'
        'case "$1" in -c) g="$d/cosmos_framework/auxiliary/guardrail/common"; mkdir -p "$g"\n'
        '    echo "GUARDRAIL1_CHECKPOINT = \'$PIN_GUARDRAIL1_REV\'" > "$g/core.py" ;;\n'
        '  rev-parse) echo "$PIN_COSMOS_FRAMEWORK_REF" ;; esac\n',
    )
    write_exe(
        stubs,
        "uv",
        f'[ "$1" != --version ] || {{ echo "uv {CAPTION_PINS["PIN_UV_VERSION"]}"; exit 0; }}\n'
        'case " $* " in\n'
        f'  *" venv "*) echo "$*" >> "{tmp_path}/uv.log"; d="${{@: -1}}"\n'
        '    case " $* " in *" --clear "*) rm -rf "$d" ;;\n'
        '      *) [ ! -e "$d/pyvenv.cfg" ] || { echo "error: $d already exists, use --clear" >&2; exit 2; } ;; esac\n'
        '    mkdir -p "$d/bin" && touch "$d/pyvenv.cfg" && echo : > "$d/bin/activate" ;;\n'
        f'  *" --project "*) echo "$*" >> "{tmp_path}/uv-sync.log"; mkdir -p "$UV_PROJECT_ENVIRONMENT" "$UV_CACHE_DIR" ;;\n'
        f'  *" sync "*) echo "$*" >> "{tmp_path}/uv-sync.log"; mkdir -p .venv/bin\n'
        f'    cp "{tmp_path}/check-python" .venv/bin/python ;;\nesac\n',
        plain=True,
    )
    # the Qwen3Guard download. It notes the word lists that the setup got
    write_exe(
        stubs,
        "uvx",
        f'echo "$*" >> "{tmp_path}/uvx.log"\nls -ld "$TG_GUARDRAIL1_SNAPSHOT" > "{tmp_path}/lists.mode"\n'
        f'(cd "$TG_GUARDRAIL1_SNAPSHOT" && find . | sort) > "{tmp_path}/lists.find"\n'
        'shift 6; repo=$1 rev=$2 hub=$3; snap="$hub/models--${repo//\\//--}/snapshots/$rev"\n'
        'mkdir -p "$snap" && echo "$snap"\n',
        plain=True,
    )
    code = tmp_path / "s3/lake/pipeline/ingest"
    if code.exists():
        return _caption_env(tmp_path)
    code.mkdir(parents=True)
    write_pins_env(code / "pins.env")
    for name, src in (
        ("run_paths.sh", "scripts/run_paths.sh"),
        ("layout.py", "stacks/layout.py"),
        ("text_guard.sh", "scripts/cosmos3/text_guard.sh"),
        ("text_guard.py", "scripts/cosmos3/text_guard.py"),
    ):
        shutil.copy(ROOT / src, code / name)
    (code / "run_manifest.sh").write_text(
        f'run_manifest_begin() {{ :; }}\nrun_record() {{ printf "%s\\n" "$*" >> "{tmp_path}/records"; }}\n'
        f'run_manifest_finish() {{ echo "finish $1" >> "{tmp_path}/records"; }}\n'
    )
    (code / "fetch_verified.sh").write_text("install_uv() { :; }\n")
    (code / "lake_cache_manifest.json").write_text(json.dumps(LAKE_LIST))
    (code / "caption.py").write_text(CAPTION_STUB)
    for name in ("drive_catalog.py", "run_catalog.py", "s3_put.py"):
        (code / name).write_text("# the job's caption.py is a stub here\n")
    tar = tmp_path / "s3/lake" / LAKE_TAR
    tar.parent.mkdir(parents=True)
    _lists_tar(tar)
    if image:
        env = opt / "text-guard"
        g = env / "cosmos-framework/cosmos_framework/auxiliary/guardrail/common"
        g.mkdir(parents=True)
        (g / "core.py").write_text(f"GUARDRAIL1_CHECKPOINT = '{CAPTION_PINS['PIN_GUARDRAIL1_REV']}'\n")
        (env / "cosmos-framework/.venv/bin").mkdir(parents=True)
        shutil.copy(tmp_path / "check-python", env / "cosmos-framework/.venv/bin/python")
        (env / "bin").mkdir()
        for name in ("uv", "uvx"):
            shutil.copy(stubs / name, env / "bin" / name)
        (env / "hf-cli-env").mkdir()
        (env / "uv-cache-hf").mkdir()
        (env / "framework_ref").write_text(CAPTION_PINS["PIN_COSMOS_FRAMEWORK_REF"] + "\n")
        (env / "group").write_text("cu128\n")
        (opt / "image.json").write_text(json.dumps({"tag": "000000000abc", "python": "3.13.5", "group": "cu128"}))
    script = tmp_path / "run_caption.sh"
    # /tmp/ first: tmp_path itself may lie under /tmp (pytest --basetemp), and must not be rewritten again
    script.write_text(
        (ROOT / "containers/curation/run_caption.sh")
        .read_text()
        .replace("/tmp/", f"{tmp}/")  # nosec B108  # the pattern that moves the script's /tmp paths into tmp_path
        .replace("/home/ubuntu", str(home))
        .replace("/opt/pai-caption", str(opt))
    )
    return _caption_env(tmp_path)


def _caption_env(tmp_path: Path) -> dict:
    return {
        "FAKE_S3": str(tmp_path / "s3"),
        "FAKE_LOG": str(tmp_path / "aws.log"),
        **SETTINGS_ENV,
        "PATH": f"{tmp_path / 'stubs'}:{tmp_path / 'fakebin'}:/usr/bin:/bin",
        "HOME": str(tmp_path / "home"),
        "TMPDIR": str(tmp_path / "tmp"),
        "BUCKET": "lake",
        "CLIPS_INDEX": CAPTION_INDEX,
        "FAKE_STEPS": str(tmp_path / "steps"),
        "FAKE_TEXTS": json.dumps(CAPTION_TEXTS),
    }


def _caption_job(tmp_path, *, old_python=False, image=False, presets="", **env) -> types.SimpleNamespace:
    """Run run_caption.sh on _caption_host. old_python: python3 is older than 3.12, so the script makes a venv with
    uv, and the stub exits 2 on an existing venv without --clear. image: the job runs in the caption image."""
    host = _caption_host(tmp_path, image, presets)
    r = subprocess.run(
        ["bash", str(tmp_path / "run_caption.sh")],
        capture_output=True,
        text=True,
        timeout=120,
        env={**host, **({"FAKE_OLD_PYTHON": "1"} if old_python else {}), **env},
    )

    def lines(name):
        p = tmp_path / name
        return p.read_text().splitlines() if p.exists() else []

    uploads = {p.name: p for p in (tmp_path / "s3/lake/runs").rglob("*") if p.is_file()}
    return types.SimpleNamespace(
        r=r,
        out=r.stdout + r.stderr,
        sudo=lines("sudo.calls"),
        steps=lines("steps"),
        max_clips=lines("steps.max"),
        records=lines("records"),
        pip=lines("pip.log"),
        git=lines("git.log"),
        sync=lines("uv-sync.log"),
        uploads=uploads,
        home=tmp_path / "home",
    )


def _run_caption(tmp_path, old_python=False, rc=0, **env) -> list[str]:
    """The `sudo` calls of a _caption_job that ends with rc."""
    job = _caption_job(tmp_path, old_python=old_python, **env)
    assert job.r.returncode == rc, job.out
    return job.sudo


def test_run_caption_shuts_down_only_on_ec2(tmp_path):
    """On HyperPod (PAI_NO_SHUTDOWN=1) the guard would power off a shared SLURM worker, and on Batch the job timeout
    owns the lifetime."""
    rid = {"RUN_ID": "01kxyz0000000000000000abcd"}
    assert _run_caption(tmp_path / "ec2", **rid) == ["shutdown -h +120", "shutdown -h +2"]
    assert _run_caption(tmp_path / "hyperpod", PAI_NO_SHUTDOWN="1", **rid) == []
    assert _run_caption(tmp_path / "batch", AWS_BATCH_JOB_ID="job-1", **rid) == []
    assert _run_caption(tmp_path / "zero", PAI_NO_SHUTDOWN="0", **rid) == ["shutdown -h +120", "shutdown -h +2"]
    assert _run_caption(tmp_path / "none", rc=1) == ["shutdown -h +120", "shutdown -h +2"]
    assert _run_caption(tmp_path / "batch-none", rc=1, AWS_BATCH_JOB_ID="job-1") == []


def test_run_caption_makes_its_312_venv_per_run_and_removes_it(tmp_path):
    """A HyperPod node runs jobs one after another with the same HOME, so each run makes its own venv (--clear)."""
    for _ in range(2):
        assert _run_caption(tmp_path, old_python=True, PAI_NO_SHUTDOWN="1", RUN_ID="01kxyz0000000000000000abcd") == []
    made = [line.split() for line in (tmp_path / "uv.log").read_text().splitlines()]
    assert len(made) == 2 and made[0][-1] != made[1][-1] and all("--clear" in m for m in made), made
    assert not list((tmp_path / "home").glob("caption-venv*"))


RID = {"RUN_ID": "01kxyz0000000000000000abcd"}


def test_run_caption_refuses_tags_only_without_the_tags_writer(tmp_path):
    """TAGS=1 comes from the job definition. The job stops before the setup, and the run closes with exit 2."""
    job = _caption_job(tmp_path, AWS_BATCH_JOB_ID="job-1", TAGS_ONLY="1", **RID)
    assert job.r.returncode == 2 and "TAGS_ONLY=1 needs TAGS=1" in job.out, job.out
    assert job.steps == [] and job.git == [] and "finish 2" in job.records


def test_run_caption_stores_each_chunk_before_the_next_starts(tmp_path):
    """A stop in a later chunk keeps the first chunk's outputs, counts and verdicts. A whole run records the counts
    once, from the last store (store --totals sums them). A malformed MAX_CLIPS, CAPTION_WINDOWS or FORCE stops before
    the setup."""
    every = {"CAPTION_WINDOWS": "0", "PAI_NO_SHUTDOWN": "1", **RID}  # [stages.captions] windows = 0
    job = _caption_job(tmp_path / "stop", FAKE_PLAN="40 80", FAKE_STOP_AT="32", **every)
    assert job.r.returncode == 2 and job.steps == ["plan", "generate", "store", "generate"], job.out
    assert (tmp_path / "stop/steps.args").read_text().splitlines() == ["0 32", "32 32"]
    assert job.max_clips == ["-"] * 3 and "param max_clips all" in job.records
    front, _ = CAPTION_TEXTS
    assert {f"output s3://lake/{front} captions", "param captions_checked 2", "finish 2"} <= set(job.records)
    assert "text-guardrail.json" in job.uploads
    job = _caption_job(tmp_path / "all", FAKE_PLAN="40 80", MAX_CLIPS="40", PAI_NO_SHUTDOWN="1", **RID)
    assert job.r.returncode == 0 and job.steps == ["plan"] + ["generate", "store"] * 2, job.out
    assert [r for r in job.records if r.startswith("param captions_checked")] == ["param captions_checked 2"]
    assert "param max_clips 40" in job.records and "in 2 chunk(s) of up to 32 windows" in job.out
    for env in ({"MAX_CLIPS": "-1"}, {"MAX_CLIPS": "8x"}, {"CAPTION_WINDOWS": "08"}, {"FORCE": "yes"}):
        job = _caption_job(tmp_path / "bad", PAI_NO_SHUTDOWN="1", **RID, **env)
        assert job.r.returncode == 2 and job.steps == [] and job.pip == [], (env, job.out)


def test_run_caption_captions_max_clips_else_caption_windows_else_8_windows(tmp_path):
    """8 is the default of a start by hand or on HyperPod. 0 is every window: no --max-clips."""
    for name, env, want in (
        ("default", {}, "8"),
        ("setting", {"CAPTION_WINDOWS": "20"}, "20"),
        ("max", {"CAPTION_WINDOWS": "20", "MAX_CLIPS": "5"}, "5"),
        ("every", {"CAPTION_WINDOWS": "20", "MAX_CLIPS": "0"}, "-"),
    ):
        job = _caption_job(tmp_path / name, PAI_NO_SHUTDOWN="1", **RID, **env)
        assert job.r.returncode == 0 and job.max_clips == [want, want], (name, job.out)
        assert f"param max_clips {'all' if want == '-' else want}" in job.records, (name, job.records)


@pytest.mark.parametrize(
    "case, said",
    [
        # the fill of the data-lake region, the job's own
        ("no tar", f"s3://lake/{LAKE_TAR} (pai cache fill --models cosmos_guardrail1_lists --src-region us-west-2)"),
        ("no list", "no word lists at PIN_GUARDRAIL1_REV in pipeline/ingest/lake_cache_manifest.json"),
        ("other revision", "no word lists at PIN_GUARDRAIL1_REV in pipeline/ingest/lake_cache_manifest.json"),
        ("symlink", "blocklist/custom/link"),
        ("hard link", "blocklist/custom/hard"),
        ("device", "blocklist/custom/dev"),
        ("dot-dot", "blocklist/../escape"),
        ("absolute", "/etc/escape"),
        ("outside", "other/list"),
    ],
)
def test_run_caption_without_the_word_lists_stores_nothing(tmp_path, case, said):
    """A tar member must be a regular file or folder below blocklist/. Else, or without a list at PIN_GUARDRAIL1_REV,
    the job exits 3 before the setup."""
    _caption_host(tmp_path, False, "")
    tar = tmp_path / "s3/lake" / LAKE_TAR
    extra = {
        "symlink": ("blocklist/custom/link", tarfile.SYMTYPE, "/etc/passwd"),
        "hard link": ("blocklist/custom/hard", tarfile.LNKTYPE, "blocklist/custom/list"),
        "device": ("blocklist/custom/dev", tarfile.CHRTYPE, ""),
        "dot-dot": ("blocklist/../escape", tarfile.REGTYPE, ""),
        "absolute": ("/etc/escape", tarfile.REGTYPE, ""),
        "outside": ("other/list", tarfile.REGTYPE, ""),
    }
    if case == "no tar":
        tar.unlink()
    elif case == "no list":
        (tmp_path / "s3/lake/pipeline/ingest/lake_cache_manifest.json").unlink()
    elif case == "other revision":
        other = json.loads(json.dumps(LAKE_LIST))
        other["models"]["cosmos_guardrail1_lists"]["revision"] = "b" * 40
        (tmp_path / "s3/lake/pipeline/ingest/lake_cache_manifest.json").write_text(json.dumps(other))
    else:
        _lists_tar(tar, (extra[case],))
    job = _caption_job(tmp_path, PAI_NO_SHUTDOWN="1", AWS_DEFAULT_REGION="us-west-2", **RID)
    assert job.r.returncode == 3 and said in job.out and "no text check, so no caption is stored" in job.out, job.out
    assert job.steps == [] and job.pip == [] and job.git == [] and not (tmp_path / "uvx.log").exists()
    assert set(job.uploads) == {"caption.log"} and "finish 3" in job.records
    assert not list(job.home.glob("caption-*")) and not (tmp_path / "escape").exists()


@pytest.mark.parametrize(
    "image, driver, said",
    [
        (False, "560.35.03", "the framework's CUDA groups need 570 or later"),
        (True, "560.35.03", "the CUDA group cu128 of TG_PREBUILT needs 570 or later"),
    ],
)
def test_run_caption_stops_when_the_setup_of_the_check_fails(tmp_path, image, driver, said):
    """A setup that writes no launcher stops the job with exit 3, before the pip installs and the model."""
    job = _caption_job(tmp_path, image=image, FAKE_DRIVER=driver, PAI_NO_SHUTDOWN="1", **RID)
    assert job.r.returncode == 3 and said in job.out, job.out
    assert "text guardrail: the setup (above) did not write its launcher" in job.out
    assert job.steps == [] and job.pip == [] and set(job.uploads) == {"caption.log"}


def test_run_caption_sets_up_the_check_with_the_word_lists_of_the_tar(tmp_path):
    """The word lists go into a 0700 folder. The caption image's setup uses TG_PREBUILT, with no git and no uv sync."""
    host = _caption_job(tmp_path / "host", PAI_NO_SHUTDOWN="1", **RID)
    image = _caption_job(tmp_path / "image", image=True, PAI_NO_SHUTDOWN="1", **RID)
    assert any(f"fetch -q --depth 1 origin {CAPTION_PINS['PIN_COSMOS_FRAMEWORK_REF']}" in g for g in host.git)
    assert any("--locked" in s and "--extra guardrail" in s for s in host.sync)
    for d, job in (("host", host), ("image", image)):
        assert job.r.returncode == 0 and job.steps == ["plan", "generate", "store"], job.out
        assert (tmp_path / d / "lists.mode").read_text().startswith("drwx------")
        found = set((tmp_path / d / "lists.find").read_text().split())
        assert {f"./blocklist/{n}/list" for n in WORD_LISTS} <= found and not [f for f in found if f.endswith(".tar")]
        assert f"input s3://lake/{LAKE_TAR} word_lists" in job.records
    assert image.git == [] and image.sync == [] and "of TG_PREBUILT (group cu128" in image.out, image.out
    assert {"param caption_image_tag 000000000abc", "param text_guardrail_python 3.13.5"} <= set(image.records)
    assert not [r for r in host.records if r.startswith("param caption_image_tag")]


@pytest.mark.parametrize(
    "presets, env, said",
    [
        ("runner", {}, "the check ended with exit 2"),
        ("mute", {}, "the check ended with exit 2"),
        ("", {"FAKE_CHECK_TIMEOUT": "1"}, "the check ended with exit 124"),
    ],
)
def test_run_caption_stores_nothing_when_the_check_does_not_run(tmp_path, presets, env, said):
    """Exit 3: store does not run, so the run folder gets no verdicts."""
    job = _caption_job(tmp_path, presets=presets, PAI_NO_SHUTDOWN="1", **RID, **env)
    assert job.r.returncode == 3 and said in job.out and "nothing is stored" in job.out, job.out
    assert job.steps == ["plan", "generate"] and set(job.uploads) == {"caption.log"}


def test_run_caption_logs_no_text_and_records_the_check(tmp_path):
    """The framework's log of the check names each text, so it is a 0600 file that the job never uploads. On exit, a
    HyperPod node keeps none of the run's folders."""
    job = _caption_job(tmp_path, old_python=True, PAI_NO_SHUTDOWN="1", **RID)
    assert job.r.returncode == 0 and job.steps == ["plan", "generate", "store"] and job.sudo == [], job.out
    uploaded = {n: p.read_text() for n, p in job.uploads.items()}
    assert set(uploaded) == {"caption.log", "text-guardrail.json"}
    words = [w for t in CAPTION_TEXTS.values() for w in t.split()]
    for name, text in [("stdout", job.out), *uploaded.items()]:
        assert not [w for w in words if w.startswith("zqx") and w in text], name
    front, rear = CAPTION_TEXTS
    assert json.loads(uploaded["text-guardrail.json"]) == {front: "pass", rear: "blocked"}
    assert (tmp_path / "check-log.mode").read_text().startswith("-rw-------")
    rev = CAPTION_PINS
    for line in (
        f"code cosmos-framework https://github.com/NVIDIA/cosmos-framework.git {rev['PIN_COSMOS_FRAMEWORK_REF']}",
        f"model nvidia/Cosmos-Guardrail1 {rev['PIN_GUARDRAIL1_REV']} hf",
        f"model Qwen/Qwen3Guard-Gen-0.6B {rev['PIN_QWEN3GUARD_REV']} hf",
        "param text_guardrail blocklist+qwen3guard",
        "param text_guardrail_uv_group cu130",
        f"input s3://lake/{LAKE_TAR} word_lists",
        "param nvidia_driver 580.95.05",
        "param captions_checked 2",
        "param captions_withheld 1",
        f"output s3://lake/{front} captions",
        "finish 0",
    ):
        assert line in job.records, (line, job.records)
    assert [r for r in job.records if r.startswith("output ") and r.endswith(" text_guardrail")]
    assert not list(job.home.glob("caption-*")), sorted(p.name for p in job.home.iterdir())


class _CaptionS3:
    """The S3 calls of caption.py, and a delete that the job never calls."""

    def __init__(self, objects, tags=None):
        self.objects, self.puts, self.downloads, self.sent, self.tags = objects, {}, [], {}, tags or {}
        self.deleted = []

    def delete_object(self, Bucket, Key, **_):
        self.deleted.append(Key)

    def delete_objects(self, Bucket, Delete, **_):
        self.deleted += [o["Key"] for o in Delete["Objects"]]

    def get_object_tagging(self, Bucket, Key):
        tag = self.tags.get(Key)
        if isinstance(tag, Exception):
            raise tag
        return {"TagSet": [{"Key": "pai-pii", "Value": tag}] if tag else []}

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            e = Exception("NoSuchKey")
            e.response = {"Error": {"Code": "NoSuchKey"}}
            raise e
        return {"Body": types.SimpleNamespace(read=lambda n=-1: self.objects[Key]), "ETag": '"e"'}

    def download_file(self, bucket, key, local):
        self.downloads.append(key)
        Path(local).write_bytes(b"mp4")

    def put_object(self, Bucket, Key, Body, ContentType, Tagging=None, Metadata=None, **_):
        self.puts[Key] = json.loads(Body)
        self.sent[Key] = (Tagging, Metadata)


# The text check's pins in caption.py's environment (pins.env)
GUARD_ENV = {k: CAPTION_PINS[k] for k in ("PIN_COSMOS_FRAMEWORK_REF", "PIN_GUARDRAIL1_REV", "PIN_QWEN3GUARD_REV")}
GUARD = {
    "framework_ref": CAPTION_PINS["PIN_COSMOS_FRAMEWORK_REF"],
    "guardrail1_rev": CAPTION_PINS["PIN_GUARDRAIL1_REV"],
    "qwen3guard_rev": CAPTION_PINS["PIN_QWEN3GUARD_REV"],
}


def _check_texts(texts: Path, verdict=lambda key, text: "pass") -> Path:
    """The text check without the framework: verdict(key, text) per text, None for no verdict."""
    todo = json.loads((texts / "texts.json").read_text())
    out = texts / "verdicts.json"
    out.write_text(json.dumps({k: v for k, t in todo.items() if (v := verdict(k, t)) is not None}))
    return out


def _caption_drive(caption, classes=None, windows=3):
    """Drive drv1 with an active record and windows of two cameras. classes: the pai-pii tag per (window, camera)."""
    L = caption.drive_catalog().L
    key = L.clips_index_key("own", "drv1")
    record = json.dumps({"drive_id": "drv1", "source": "own", "status": "active"}).encode()
    index = {
        "drive_id": "drv1",
        "source": "own",
        "clips": [{"clip": k, "cameras": ["front", "rear"]} for k in range(windows)],
    }
    s3 = _CaptionS3(
        {L.drive_key("drv1"): record, key: json.dumps(index).encode()},
        {L.clip_file("own", "drv1", k, c): v for (k, c), v in (classes or {}).items()},
    )
    return L, key, record, index, s3


def test_caption_writes_one_file_beside_each_clip_of_the_first_windows(monkeypatch, tmp_path):
    """The drive's record must be active (the fence). generate writes nothing to S3. A missing or unreadable pai-pii
    tag stores as unredacted. Any other input stops generate before the model loads."""
    monkeypatch.setenv("ALLOW_UNPINNED", "1")
    caption = load_module("caption_index", ROOT / "containers/curation/caption.py")
    denied = Exception("AccessDenied")
    denied.response = {"Error": {"Code": "AccessDenied"}}
    classes = {(0, "front"): "redacted", (0, "rear"): None, (1, "front"): "unredacted", (1, "rear"): denied}
    L, key, record, index, s3 = _caption_drive(caption, classes)
    monkeypatch.setattr(caption, "caption_clip", lambda _p, _m, path: f"caption of {Path(path).name}")
    rec, env, texts = tmp_path / "rec.txt", {"AWS_REGION": "us-east-2", **GUARD_ENV}, tmp_path / "texts"
    texts.mkdir(mode=0o700)
    rid = "01kxyz0000000000000000abcd"
    assert caption.generate(s3, "lake", key, rid, 2, str(texts), record=str(rec), model=(None, None), env=env) == 0
    want = [L.clip_file("own", "drv1", k, c, "captions.json") for k in (0, 1) for c in ("front", "rear")]
    assert s3.puts == {} and s3.downloads == [w.replace(".captions.json", ".mp4") for w in want]
    assert [line.split()[0] for line in rec.read_text().splitlines()] == ["input"] * 4
    assert caption.store(s3, "lake", key, rid, str(texts), str(_check_texts(texts)), record=str(rec), env=env) == 0
    assert sorted(s3.puts) == sorted(want) and s3.deleted == []
    assert [s3.sent[w][0] for w in want] == ["pai-pii=redacted"] + ["pai-pii=unredacted"] * 3
    assert all(m["pai-run"] for _, m in s3.sent.values())
    doc = s3.puts[want[1]]
    assert (doc["clip_id"], doc["camera"], doc["run_id"]) == (L.clip_id("drv1", 0), "rear", rid)
    assert [{k: c[k] for k in ("name", "start_s", "end_s")} for c in doc["clips"]] == [
        {"name": "rear.mp4", "start_s": 0.0, "end_s": 4.0}
    ] and doc["clips"][0]["caption"]
    assert doc["schema_version"] == L.CAPTION_SCHEMA == 2
    assert doc["clips"][0]["text_guardrail"] == {"verdict": "pass", **GUARD}
    assert [line.split()[0] for line in rec.read_text().splitlines()] == ["output"] * 4 + ["param"] * 3
    monkeypatch.setattr(caption, "load_model", lambda: pytest.fail("the model loaded"))
    bad_camera = {**index, "clips": [{"clip": 0, "cameras": ["Front"]}]}
    for bucket, k, objects in (
        ("lake", key, {key: json.dumps({**index, "drive_id": "drv2"}).encode()}),
        ("lake", key, {key: json.dumps(bad_camera).encode()}),
        ("lake", L.clip_done_key("own", "drv1", "front"), {}),
        ("lake2", key, {key: json.dumps(index).encode()}),
    ):  # another bucket: no drive record there
        bad = _CaptionS3({L.drive_key("drv1"): record, **objects} if bucket == "lake" else objects)
        assert caption.generate(bad, bucket, k, rid, 2, str(texts), env=env) == 2
        assert bad.puts == {} and bad.downloads == []


def test_caption_store_keeps_only_passed_captions_and_withholds_the_rest(monkeypatch, tmp_path, capsys):
    """Any other caption overwrites the clip's earlier file with the withheld record, with no delete call. The texts
    stay in 0600 files. The prints and the verdicts file name keys and verdicts only."""
    monkeypatch.setenv("MODEL_REVISION", "a" * 40)
    monkeypatch.delenv("ALLOW_UNPINNED", raising=False)
    caption = load_module("caption_store", ROOT / "containers/curation/caption.py")
    L, key, _, _, s3 = _caption_drive(caption, windows=2)
    front, rear = (L.clip_file("own", "drv1", 0, c, "captions.json") for c in ("front", "rear"))
    late = L.clip_file("own", "drv1", 1, "front", "captions.json")
    earlier = {"model": "nvidia/Cosmos-Reason1-7B", "clips": [{"name": "rear.mp4", "caption": "an older text"}]}
    s3.objects[rear] = json.dumps(earlier).encode()
    monkeypatch.setattr(caption, "caption_clip", lambda _p, _m, path: f"zqx text of {Path(path).stem}")
    env, texts, rid = {"AWS_REGION": "us-east-2", **GUARD_ENV}, tmp_path / "texts", "01kxyz0000000000000000abcd"
    texts.mkdir(mode=0o700)
    monkeypatch.setattr(caption, "load_model", lambda: pytest.fail("the model loaded"))
    for pin in GUARD_ENV:  # no text check: nothing made, before the model loads
        assert caption.generate(s3, "lake", key, rid, 2, str(texts), env={**env, pin: "main"}) == 3
    assert caption.generate(s3, "lake", key, rid, 2, str(texts), camera=None, model=(None, None), env=env) == 0
    for name in ("texts.json", "generated.json"):
        assert stat.S_IMODE((texts / name).stat().st_mode) == 0o600, name
    assert caption.store(s3, "lake", key, rid, str(texts), str(texts / "missing.json"), env=env) == 3
    passed = _check_texts(texts)
    for pin in GUARD_ENV:
        assert caption.store(s3, "lake", key, rid, str(texts), str(passed), env={**env, pin: ""}) == 3
    other_run = "01kxyz0000000000000000zzzz"
    assert caption.store(s3, "lake", key, other_run, str(texts), str(passed), env=env) == 2
    (texts / "texts.json").rename(texts / "texts.json.away")  # the verdicts without the texts that the check got
    assert caption.store(s3, "lake", key, rid, str(texts), str(passed), env=env) == 3
    (texts / "texts.json.away").rename(texts / "texts.json")
    assert s3.puts == {}
    verdicts = _check_texts(texts, lambda k, t: {front: "pass", rear: "blocked"}.get(k))
    rec, out = tmp_path / "rec.txt", tmp_path / "text-guardrail.json"
    assert caption.store(s3, "lake", key, rid, str(texts), str(verdicts), str(rec), str(out), env=env) == 0
    assert sorted(s3.puts) == sorted([front, rear, late, L.clip_file("own", "drv1", 1, "rear", "captions.json")])
    assert s3.deleted == []
    stored = s3.puts[front]["clips"][0]
    assert stored["caption"] == "zqx text of 000000-front" and stored["text_guardrail"] == {"verdict": "pass", **GUARD}
    assert L.caption_text(s3.puts[front], "front.mp4") == stored["caption"]
    for k, verdict in ((rear, "blocked"), (late, "error")):
        doc = s3.puts[k]
        assert doc["schema_version"] == 2 and L.caption_text(doc, doc["clips"][0]["name"]) is None
        assert {f: doc["clips"][0][f] for f in ("caption", "withheld", "text_guardrail")} == {
            "caption": None,
            "withheld": L.TEXT_WITHHELD,
            "text_guardrail": {"verdict": verdict, **GUARD},
        }, k
    assert json.loads(out.read_text())[rear] == "blocked" and json.loads(out.read_text())[late] == "error"
    lines = rec.read_text().splitlines()
    assert f"output s3://lake/{front} captions" in lines and f"output s3://lake/{rear} captions-withheld" in lines
    assert "param captions_checked 4" in lines and "param captions_withheld 3" in lines
    assert "zqx" not in capsys.readouterr().out + out.read_text() + rec.read_text()
    # A pass counts only for the text that the check got at its key: another text there is error
    state = json.loads((texts / "generated.json").read_text())
    assert state["clips"][0]["caption"] == stored["caption"]
    state["clips"][0]["caption"] = "zqx a text that the check did not get"
    (texts / "generated.json").write_text(json.dumps(state))
    assert caption.store(s3, "lake", key, rid, str(texts), str(_check_texts(texts)), env=env) == 0
    assert s3.puts[front]["clips"][0]["text_guardrail"]["verdict"] == "error"
    assert L.caption_text(s3.puts[front], "front.mp4") is None and "zqx" not in json.dumps(s3.puts[front])
    # Every caption withheld and no clip failed: exit 0 with a warning
    none, rec = _check_texts(texts, lambda k, t: "blocked"), tmp_path / "none.txt"
    capsys.readouterr()
    assert caption.store(s3, "lake", key, rid, str(texts), str(none), str(rec), env=env) == 0
    assert L.caption_text(s3.puts[front], "front.mp4") is None and s3.deleted == []
    assert f"WARNING: {caption.ALL_WITHHELD}" in capsys.readouterr().out
    assert f"param warning {caption.ALL_WITHHELD}" in rec.read_text().splitlines()

    # A clip that failed in generate never hides behind it: exit 1
    def one_fails(_p, _m, path):
        if Path(path).stem == "000001-rear":
            raise RuntimeError("the decode failed")
        return f"zqx text of {Path(path).stem}"

    monkeypatch.setattr(caption, "caption_clip", one_fails)
    assert caption.generate(s3, "lake", key, rid, 2, str(texts), camera=None, model=(None, None), env=env) == 0
    assert json.loads((texts / "generated.json").read_text())["failed"] == 1
    none = _check_texts(texts, lambda k, t: "blocked")
    assert caption.store(s3, "lake", key, rid, str(texts), str(none), str(rec), env=env) == 1
    assert "param warning" not in rec.read_text()


@pytest.mark.parametrize("bench", ["scripts/alpamayo1_bench.sh", "scripts/alpamayo15_bench.sh"])
@pytest.mark.parametrize(
    "args, said",
    [
        (["a1'+__import__('os').system('id')+'"], "TAG must"),
        (["run02", "z2off'+'"], "MODE must"),
        (["run02", "zero3"], "MODE must"),
    ],
)
def test_alpamayo_benches_take_tag_and_mode_as_checked_words(tmp_path, bench, args, said):
    """TAG and MODE come from the AlpamayoArgs instance tag. A TAG that is not one word of [A-Za-z0-9_-], or an unknown
    MODE, stops the bench after its billing guard, before any download. result.json reads them from the environment
    of a quoted heredoc, never as Python text."""
    stubs, calls = tmp_path / "stubs", tmp_path / "calls"
    stubs.mkdir()
    for exe in ("sudo", "aws"):
        write_exe(stubs, exe, f'echo "{exe} $*" >> "{calls}"\n')
    env = {
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "BUCKET": "art",
        "RUN_ID": "01kxyz0000000000000000abcd",
    }
    r = subprocess.run(["bash", str(ROOT / bench), *args], capture_output=True, text=True, timeout=60, env=env)
    assert r.returncode == 1 and f"FAIL: {said}" in r.stdout, r.stdout + r.stderr
    got = calls.read_text().splitlines()  # the billing guard, then the stop: no download
    assert len(got) == 2 and re.fullmatch(r"sudo shutdown -h \+\d{3}", got[0]) and got[1] == "sudo shutdown -h +2", got
    heredocs = re.findall(r"\bpython3 - *<< *(\S+)", code_only((ROOT / bench).read_text()))
    assert heredocs and all(h.startswith("'") for h in heredocs), f"an unquoted heredoc expands $ in Python: {heredocs}"


def test_sbatch_curator_never_shuts_the_node_down():
    """Every shutdown of run_caption.sh goes through its guard, which skips it with PAI_NO_SHUTDOWN=1
    (test_run_caption_shuts_down_only_on_ec2)."""
    sb = (ROOT / "scripts/hyperpod/sbatch_curator.sh").read_text()
    assert re.search(r"^[^#\n]*\bPAI_NO_SHUTDOWN=1\b.*\bbash \./run_caption\.sh\b", sb, re.M), "a shared node stays up"
    assert re.search(r"^#SBATCH --time=", sb, re.M), "a time limit replaces the EC2 shutdown guard"
    rc = code_only((ROOT / "containers/curation/run_caption.sh").read_text())
    assert rc.count("sudo shutdown") == 1, "every shutdown goes through guard_shutdown"


def test_sbatch_curator_reads_the_word_lists_before_it_registers_a_run(tmp_path):
    """It heads the tar in the data lake's Region. Without it: exit 3, no run record, no run_caption.sh, no shutdown."""
    env, s3, log = fake_aws_cli(tmp_path)
    code = s3 / "lake/pipeline/ingest"
    code.mkdir(parents=True)
    for f in ("scripts/run_catalog.py", "stacks/layout.py", "stacks/sfn_runner/stages.py"):
        shutil.copy(ROOT / f, code / f.rsplit("/", 1)[1])
    (code / "lake_cache_manifest.json").write_text(json.dumps(LAKE_LIST))
    (code / "run_caption.sh").write_text(
        f'echo "caption run=$RUN_ID no_shutdown=$PAI_NO_SHUTDOWN" >> "{tmp_path}/ran"\n'
    )
    stubs, registered, calls = tmp_path / "fakebin", tmp_path / "allocate.args", tmp_path / "sudo.calls"
    write_exe(stubs, "squeue", 'echo "2026-11-12T10:00:00"\n')
    write_exe(stubs, "date", 'echo "2026-11-12T10:00:00Z"\n')  # GNU date -u -d (the node's)
    write_exe(stubs, "sudo", f'echo "$*" >> "{calls}"\n')
    write_exe(
        stubs,
        "python3",
        f'if [ "$3" = allocate ]; then echo "${{*:4}}" >> "{registered}"\n'
        '  while [ $# -gt 0 ]; do [ "$1" = --run-id ] && { echo "$2"; exit 0; }; shift; done; exit 1\n'
        f'fi\nexec "{sys.executable}" "$@"\n',
    )
    job = {
        **env,
        "BUCKET": "lake",
        "CLIPS_INDEX": CAPTION_INDEX,
        "SLURM_JOB_ID": "78",
        "SLURM_CLUSTER_NAME": "pai",
        "AWS_DEFAULT_REGION": "us-west-2",
        "LAKE_REGION": "us-east-2",
    }
    for work, has_tar in (("w1", False), ("w2", True)):
        if has_tar:
            (s3 / "lake" / LAKE_TAR).parent.mkdir(parents=True)
            _lists_tar(s3 / "lake" / LAKE_TAR)
        r = subprocess.run(
            ["bash", str(ROOT / "scripts/hyperpod/sbatch_curator.sh")],
            capture_output=True,
            text=True,
            timeout=60,
            env={**job, "SLURM_TMPDIR": str(tmp_path / work)},
        )
        heads = [line for line in log.read_text().splitlines() if line.startswith("s3api head-object")]
        assert heads[-1] == f"s3api head-object --bucket lake --key {LAKE_TAR} --region us-east-2", heads
        if not has_tar:
            # the fill of the data lake's region (LAKE_REGION)
            assert r.returncode == 3 and "cosmos_guardrail1_lists --src-region us-east-2)" in r.stdout, r.stdout
            assert not registered.exists() and not (tmp_path / "ran").exists() and not calls.exists()
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(registered.read_text().splitlines()) == 1 and "--lake-region us-east-2" in registered.read_text()
    assert (tmp_path / "ran").read_text().split()[2] == "no_shutdown=1" and not calls.exists()


def _bash_major() -> int:
    out = subprocess.run(["bash", "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True).stdout
    return int(out.strip() or 0)


@pytest.mark.skipif(_bash_major() < 4, reason="sfn_inbox.sh needs bash 4 (declare -A); the HyperPod controller has 5")
def test_sfn_inbox_keeps_the_job_record_until_the_state_is_final(tmp_path):
    """The runner Lambda's poll_run and the claim of the run's status record read state/hyperpod/jobs/<run_id>.json.
    A request withdrawn before sbatch shows CANCELLED with no job ID."""
    env, s3, log = fake_aws_cli(tmp_path)
    stubs = Path(env["PATH"].split(":")[0])
    write_exe(stubs, "systemctl", "exit 0\n")
    write_exe(stubs, "squeue", "exit 0\n")
    write_exe(stubs, "scancel", "exit 0\n")
    write_exe(stubs, "scontrol", "exit 1\n")
    write_exe(stubs, "sbatch", 'echo "77;pai-cluster"\n')
    write_exe(stubs, "sacct", f'cat "{tmp_path}/sacct"\n')
    rid, gone = layout.new_run_id(), layout.new_run_id()
    for r in (rid, gone):
        (s3 / "art/state/hyperpod/inbox").mkdir(parents=True, exist_ok=True)
        (s3 / f"art/state/hyperpod/inbox/{r}.json").write_text(json.dumps({"run_id": r, "stage": "alpagym"}))
    (s3 / "art/state/hyperpod/cancel").mkdir()
    (s3 / f"art/state/hyperpod/cancel/{gone}.json").write_text("{}")
    # a request whose run ID is no ULID (the runner Lambda's rule) is never submitted
    (s3 / "art/state/hyperpod/inbox/pai-1-alpagym.json").write_text(
        json.dumps({"run_id": "pai-1-alpagym", "stage": "alpagym"})
    )
    run_env = {
        **env,
        "BUCKET": "art",
        "AWS_DEFAULT_REGION": "us-west-2",
        "PAI_JOBS_DIR": str(tmp_path / "jobs"),
        "HOME": str(tmp_path),
    }
    os.symlink(shutil.which("bash"), stubs / "bash")  # the bash 4+ of _bash_major, before the /bin/bash of PATH

    def tick(state):
        (tmp_path / "sacct").write_text(state + "\n")
        r = subprocess.run(
            ["bash", str(ROOT / "scripts/hyperpod/sfn_inbox.sh")],
            env=run_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 0, r.stdout + r.stderr
        return json.loads((s3 / f"art/state/hyperpod/jobs/{rid}.json").read_text())

    rec = tick("RUNNING")
    assert (rec["run_id"], rec["slurm_job_id"], rec["state"]) == (rid, "77", "RUNNING")
    assert (s3 / "art/state/hyperpod/rejected/pai-1-alpagym.json").exists()
    assert [ln.split()[3] for ln in log.read_text().splitlines() if ln.startswith("s3 cp -")].count(
        f"s3://art/state/hyperpod/jobs/{rid}.json"
    ) == 2  # PENDING at sbatch, then the state of sacct
    withdrawn = json.loads((s3 / f"art/state/hyperpod/jobs/{gone}.json").read_text())
    assert (withdrawn["slurm_job_id"], withdrawn["state"]) == (None, "CANCELLED")
    assert tick("CANCELLED by 0")["state"] == "CANCELLED"
    assert tick("RUNNING")["state"] == "CANCELLED", "a final record is never written again"


# The runners take RUN_ID only from their starter: no IMDS, AWS_BATCH_JOB_ID or clock fallback
NO_RUN_ID = re.compile(
    r'^\[ -n "\$RUN_ID" \] \|\| \{ echo "FAIL: no RUN_ID: [^"]+"; '
    r"(?:sudo shutdown -h \+2|shutdown -h \+2|guard_shutdown \+2); exit 1; \}$",
    re.M,
)
ID_RUNNERS = sorted(p for p, row in RUNNERS.items() if row["run_id"] == "starter")


@pytest.mark.parametrize("path", ID_RUNNERS)
def test_a_runner_takes_its_run_id_only_from_its_starter(path):
    """The check comes after the billing guard (run_cosmos3.sh: of its user data) and before any write to runs/: a
    launch by hand bills minutes, not the guard's hours."""
    code = code_only((ROOT / path).read_text())
    assert "run_id()" not in code and "meta-data/instance-id" not in code and "date -u +%Y%m%dT" not in code, path
    assert not re.search(r"RUN_ID=.*AWS_BATCH_JOB_ID", code), path
    check = NO_RUN_ID.search(code)
    assert check and len(NO_RUN_ID.findall(code)) == 1, path
    guard = re.search(r"^[^#\n]*(?:shutdown -h \+(?!2\b)|guard_shutdown \+(?!2\b))", code, re.M)
    first_aws = re.search(r"\baws (?:s3|s3api|ssm)\b", code)
    if guard and (first_aws is None or guard.start() < first_aws.start()):
        assert guard.start() < check.start(), path
    assert not re.search(r"\baws s3 (?:cp|sync) [^\n]*s3://\$\{?BUCKET\}?/runs/", code[: check.start()]), path


@pytest.mark.parametrize("path", ["scripts/run_autolabel.sh", "scripts/run_alpagym.sh"])
def test_a_runner_without_a_run_id_stops_and_shuts_down(tmp_path, path):
    """It stops before any S3 request. Without UD_GUARD_MIN (the starter's guard) it stops before a guard of its own."""
    env, _s3, log = fake_aws_cli(tmp_path)
    calls = tmp_path / "shutdown.calls"
    write_exe(tmp_path / "fakebin", "sudo", f'echo "$*" >> "{calls}"\n')
    write_exe(tmp_path / "fakebin", "shutdown", f'echo "shutdown $*" >> "{calls}"\n')
    base = {**env, "BUCKET": "b", "PAI_SCRATCH": str(tmp_path / "scratch"), "HOME": str(tmp_path)}
    r = subprocess.run(
        ["bash", str(ROOT / path)], capture_output=True, text=True, timeout=60, env={**base, "UD_GUARD_MIN": "150"}
    )
    assert r.returncode == 1 and "FAIL: no RUN_ID" in r.stdout + r.stderr, r.stdout + r.stderr
    got = calls.read_text().splitlines()
    assert got[0] == "shutdown -h +150", got
    assert "shutdown -h +2" in got and log.read_text() == "", (got, log.read_text())
    calls.write_text("")
    r = subprocess.run(["bash", str(ROOT / path)], capture_output=True, text=True, timeout=60, env=base)
    assert r.returncode == 1 and "FAIL: no UD_GUARD_MIN" in r.stdout, r.stdout + r.stderr
    assert "FAIL: no RUN_ID" not in r.stdout, r.stdout
    assert calls.read_text().splitlines() == ["shutdown -h +2"] and log.read_text() == ""  # only the stop


def test_hf_resume_continues_a_trainer_only_from_the_saved_checkpoint(tmp_path, monkeypatch, capsys):
    """Trainer.train() with no checkpoint argument resumes from $PAI_RESUME_FROM: the SFT recipes call it without one.
    An explicit argument wins."""
    hr = load_module("hf_resume", ROOT / "scripts/hf_resume.py")
    got = []

    class Trainer:
        def train(self, resume_from_checkpoint=None, trial=None):
            got.append(resume_from_checkpoint)

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(Trainer=Trainer))
    (tmp_path / "recipe_train.py").write_text(
        "import sys, transformers\nassert __name__ == '__main__' and sys.argv[1:] == ['--config-name', 'x']\n"
        "transformers.Trainer().train()\ntransformers.Trainer().train('explicit')\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setenv("PAI_RESUME_FROM", "/w/restored/checkpoint-20")
    assert hr.main(["recipe_train", "--config-name", "x"]) == 0
    assert got == ["/w/restored/checkpoint-20", "explicit"]
    assert "[pai-resume] Trainer.train resumes from /w/restored/checkpoint-20" in capsys.readouterr().out

    class Fresh:
        def train(self, resume_from_checkpoint=None):
            got.append(resume_from_checkpoint)

    hr.patch(Fresh, environ={})
    Fresh().train()
    assert got[-1] is None


def _colmap_model(d: Path, cameras: str, images: dict[str, tuple], size=(8, 6)) -> None:
    """A COLMAP text model in d/sparse and its images in d/images. images: {name: (q, t, points)} in file order."""
    from PIL import Image

    (d / "sparse").mkdir(parents=True)
    (d / "images").mkdir()
    (d / "sparse/cameras.txt").write_text("# Camera list with one line of data per camera:\n" + cameras)
    (d / "sparse/images.txt").write_text(
        "# Image list with two lines of data per image:\n#   IMAGE_ID, ...\n"
        + "".join(
            f"{i} {' '.join(map(str, q))} {' '.join(map(str, t))} 1 {name}\n{points}\n"
            for i, (name, (q, t, points)) in enumerate(images.items(), 1)
        )
    )
    for name in images:
        Image.new("RGB", size, (40, 80, 120)).save(d / "images" / name)


def test_ncore_prep_colmap_poses(tmp_path, monkeypatch):
    """The mono pose graph (colmap_to_ncore.sh step 3): rig -> world is the inverse of COLMAP's cam_from_world. An
    image without 2D points keeps its blank POINTS2D line in the pairing. A model that is not one undistorted camera
    at one image size is refused."""
    import numpy as np

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    prep = load_module("ncore_prep", ROOT / "scripts/ncore_prep.py")
    import ncore_write

    got = {}

    def write_sequence(out, seq, t_us, T, static, cameras, lidars, masks, meta):
        got.update(
            seq=seq,
            t_us=t_us,
            T=T,
            static=static,
            lidars=lidars,
            cameras={c: (intr, list(frames)) for c, (intr, frames) in cameras.items()},
        )
        return {"paths": [], "meta": {}, "counts": {"camera1": {"written": 3, "outside": 0}}}

    monkeypatch.setattr(ncore_write, "write_sequence", write_sequence)
    c45 = np.sqrt(0.5)
    images = {
        "c.jpg": ((c45, 0, 0, c45), (1.0, 2.0, 3.0), "10 20 7"),  # 90° about z
        "a.jpg": ((1, 0, 0, 0), (0.0, 0.0, 0.0), "10 20 7"),
        "b.jpg": ((c45, c45, 0, 0), (0.0, -1.0, 0.5), ""),
    }  # no 2D points: a blank line
    _colmap_model(tmp_path / "undist", "1 PINHOLE 8 6 10.0 11.0 4.0 3.0\n", images)
    prep.mono_sequence(tmp_path / "undist/sparse", tmp_path / "undist/images", tmp_path / "out")

    assert got["seq"] == "undist" and got["t_us"].dtype == np.uint64 and got["t_us"].tolist() == [0, 10**6, 2 * 10**6]
    intr, frames = got["cameras"]["camera1"]
    assert [f[0] for f in frames] == [
        (tmp_path / "undist/images" / n).read_bytes() for n in ("a.jpg", "b.jpg", "c.jpg")
    ]
    assert [(f[1], f[2], f[3]) for f in frames] == [("jpeg", t, t) for t in (0, 10**6, 2 * 10**6)]
    assert (intr["model"], intr["focal_length"], intr["principal_point"], intr["resolution"]) == (
        "opencv-pinhole",
        [10.0, 11.0],
        [4.0, 3.0],
        [8, 6],
    )
    for T, name in zip(got["T"], ("a.jpg", "b.jpg", "c.jpg")):
        q, t, _ = images[name]
        w, x, y, z = q
        R = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        np.testing.assert_allclose(T[:3, :3], R.T, atol=1e-12)
        np.testing.assert_allclose(T[:3, 3], -R.T @ np.array(t), atol=1e-12)  # the camera centre in the world
    assert list(got["static"]) == ["camera1"] and got["static"]["camera1"].dtype == np.float32
    np.testing.assert_array_equal(got["static"]["camera1"], np.eye(4))
    assert got["lidars"] == {}

    two = "1 PINHOLE 8 6 10 11 4 3\n2 PINHOLE 8 6 10 11 4 3\n"
    for case, cameras, size, reason in (
        ("radial", "1 SIMPLE_RADIAL 8 6 10 4 3 0.1\n", (8, 6), "undistorted_model_expected:SIMPLE_RADIAL"),
        ("two", two, (8, 6), "one_camera_expected:2"),
        ("size", "1 PINHOLE 8 6 10 11 4 3\n", (10, 6), "image_size:a.jpg"),
    ):
        _colmap_model(tmp_path / case, cameras, images, size)
        with pytest.raises(SystemExit, match=reason):
            prep.mono_sequence(tmp_path / case / "sparse", tmp_path / case / "images", tmp_path / f"{case}-out")

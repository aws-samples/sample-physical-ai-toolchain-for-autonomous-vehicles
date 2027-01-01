"""`preflight`'s in-account check (containers/preflight_check/handler.py), its Lambda in the templates, and
bin/lib/net_check.sh, all on fakes."""

from __future__ import annotations

import base64
import datetime as dt
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import time
import types
import urllib.error
from secrets import token_hex

import pytest
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

import cfn
from helpers import CLI_FILES, CONFIG_FILES, fake_hf_hub, load_module, write_exe
from stacks import pins

ROOT = cfn.REPO_ROOT
H = load_module("preflight_check_handler", ROOT / "containers/preflight_check/handler.py")

FAKE_TOKEN = "hf_" + "S" * 26  # built at run time (tests/AGENTS.md)
NGC_KEY = "nvapi-FAKEKEY0123"  # short: not key-shaped for the hygiene scan
ARNS = {
    "HfToken": "arn:aws:secretsmanager:us-east-2:123456789012:secret:HfToken056A5198-AbCdEf",
    # pragma: allowlist nextline secret  a placeholder ARN: it names a secret and holds no value
    "NgcApiKey": "arn:aws:secretsmanager:us-east-2:123456789012:secret:NgcApiKeyDEDC4369-AbCdEf",
}
ENV = {"HF_SECRET_ARN": ARNS["HfToken"], "NGC_SECRET_ARN": ARNS["NgcApiKey"], "NGC_REPOSITORY": "nvidia/pytorch"}
# Wrong-format fakes, made at run time: no hf_ prefix, and a space (tests/AGENTS.md)
NOT_HF, NOT_NGC = token_hex(8), f"{token_hex(4)} {token_hex(4)}"
CDN = "cas-bridge.xethub.hf.co"
RELEASE_CDN = "release-assets.githubusercontent.com"


def _hf(path, headers):
    if path == "/api/whoami-v2":
        return 401
    assert headers.get("Authorization") == f"Bearer {FAKE_TOKEN}" and "/resolve/" in path, path
    return 302, f"https://{CDN}/xet/abc?X-Amz-Signature=SIGNED"


def _github(path, headers):
    if path == "/":
        return 200
    if "/latest/" in path:
        return 302, "/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz"
    return 302, f"https://{RELEASE_CDN}/github-production-release-asset/1?sig=SIGNED"


def _nvcr(path, headers, key=NGC_KEY):
    """Fake nvcr.io: /v2/ names its token service, which takes $oauthtoken:<key>."""
    if path == "/v2/":
        return 401, {"www-authenticate": 'Bearer realm="https://nvcr.io/token",service="registry"'}
    assert path == "/token?service=registry&scope=repository%3Anvidia%2Fpytorch%3Apull" and "Range" not in headers
    good = "Basic " + base64.b64encode(f"$oauthtoken:{key}".encode()).decode()
    return 200 if headers.get("Authorization") == good else 401


class _Sock(str):
    """A fake socket: the host it reached."""

    def close(self):
        pass


class Net:
    """A fake network. `over` maps a host to a fault name, a status, (status, location or headers), a function
    (path, headers) that returns one of these, or ("slow", s): a request with a timeout under s seconds times out."""

    def __init__(self, monkeypatch, over: dict | None = None):
        self.table = {h: ok[0] for h, _, ok, _ in H.TARGETS}
        self.table.update(
            {"huggingface.co": _hf, "github.com": _github, "nvcr.io": _nvcr, CDN: 206, RELEASE_CDN: 206, **(over or {})}
        )
        self.requests = []
        for name in ("_resolve", "_connect", "_handshake", "_request"):
            monkeypatch.setattr(H, name, getattr(self, name[1:]))

    def resolve(self, host):
        if self.table.get(host) == "dns":
            raise socket.gaierror(-2, "Name or service not known")
        return _Sock(host)

    def connect(self, ip):
        if self.table.get(ip) == "timeout":
            raise socket.timeout("timed out")
        return _Sock(ip)

    def handshake(self, sock, host):
        how = self.table.get(host)
        if how == "tls":
            raise ConnectionResetError(104, "Connection reset by peer")
        if how == "tls-timeout":
            raise socket.timeout("timed out")
        if how == "cert":
            e = ssl.SSLCertVerificationError(1, "certificate verify failed")
            e.verify_message = "self-signed certificate in certificate chain"
            raise e
        return _Sock(host)

    def request(self, tls, host, path, headers, timeout=H.STEP_TIMEOUT):
        self.requests.append((host, path, dict(headers), timeout))
        how = self.table[host]
        how = how(path, headers) if callable(how) else how
        if isinstance(how, tuple) and how[0] == "slow":
            if timeout < how[1]:
                raise TimeoutError("The read operation timed out")
            how = 206
        status, extra = how if isinstance(how, tuple) else (how, None)
        return status, (extra if isinstance(extra, dict) else {"location": extra} if extra else {})


@pytest.fixture
def hub(monkeypatch):
    """scripts/hf_access.py as the handler imports it, on the fake Hub (a read token of the designated account).
    Every payload is a 302 until hub.serve(payload). hub.calls lists the requests."""
    ha = load_module("hf_access", ROOT / "scripts/hf_access.py")
    monkeypatch.setitem(sys.modules, "hf_access", ha)
    state = types.SimpleNamespace(module=ha, calls=[])

    def serve(payload=lambda url: 302, **kw):
        state.calls = fake_hf_hub(ha, monkeypatch, FAKE_TOKEN, payload, **kw)

    state.serve = serve
    serve()
    return state


@pytest.fixture
def secrets(monkeypatch):
    """Fake Secrets Manager: both secrets set after the deploy (two versions). secrets.answers[(action, name)]
    replaces an answer, or raises."""
    state = types.SimpleNamespace(
        answers={
            ("GetSecretValue", "HfToken"): (200, json.dumps({"SecretString": FAKE_TOKEN}).encode()),
            ("GetSecretValue", "NgcApiKey"): (200, json.dumps({"SecretString": NGC_KEY}).encode()),
            ("DescribeSecret", "HfToken"): (
                200,
                b'{"VersionIdsToStages": {"a": ["AWSPREVIOUS"], "b": ["AWSCURRENT"]}}',
            ),
            ("DescribeSecret", "NgcApiKey"): (
                200,
                b'{"VersionIdsToStages": {"a": ["AWSPREVIOUS"], "b": ["AWSCURRENT"]}}',
            ),
        }
    )

    def call(region, action, arn):
        answer = state.answers[(action, next(n for n, a in ARNS.items() if a == arn))]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(H, "_secretsmanager", call)
    return state


def _by(lines, category, target=None):
    return [ln for ln in lines if ln["category"] == category and (target is None or ln["target"] == target)]


def test_a_working_path_passes_every_line_and_each_secret_reaches_its_service_only(monkeypatch, hub, secrets, capsys):
    net = Net(monkeypatch)
    lines = H.run(ENV, pins.HF_GATED)
    assert [ln["category"] for ln in lines] == sorted((ln["category"] for ln in lines), key=H.CATEGORIES.index)
    assert all(ln["level"] == "PASS" for ln in lines), [ln for ln in lines if ln["level"] != "PASS"]
    assert [ln["target"] for ln in _by(lines, "network")] == [h for h, *_ in H.TARGETS] + [RELEASE_CDN, CDN]
    assert "the download redirect of github.com" in _by(lines, "network", RELEASE_CDN)[0]["message"]
    assert [(ln["target"], ln["message"]) for ln in _by(lines, "secret")] == [
        ("HfToken", "read: a Hugging Face token (the value is not shown)"),
        ("NgcApiKey", "read: an NGC API key (the value is not shown)"),
    ]
    assert _by(lines, "token", "nvcr.io")[0]["message"] == (
        "NGC accepted the key for a pull of nvidia/pytorch (token exchange at nvcr.io/token)"
    )
    assert "pai-pipeline" in _by(lines, "token", "huggingface.co")[0]["message"]
    assert [ln["target"] for ln in _by(lines, "licence")] == [e["repo"] for e in pins.HF_GATED]
    # no credential to a download host, and no value or signed URL in the lines
    sent = {(h, hd["Authorization"].split()[0]) for h, _, hd, _ in net.requests if "Authorization" in hd}
    assert sent == {("huggingface.co", "Bearer"), ("nvcr.io", "Basic")}
    for value in (FAKE_TOKEN, NGC_KEY, "SIGNED"):
        assert value not in json.dumps(lines)
    printed = H.preflight_lines(lines)  # the operator side
    assert ("PASS", "secret: HfToken: read: a Hugging Face token (the value is not shown)") in printed
    assert ("PASS", "network: huggingface.co: " + _by(lines, "network", "huggingface.co")[0]["message"]) in printed
    assert not [p for p in printed if p[0] == "STEP"]
    assert FAKE_TOKEN not in repr(printed) + capsys.readouterr().out


@pytest.mark.parametrize(
    "host,how,level,start,step",
    [
        ("pypi.org", "dns", "FAIL", "DNS lookup failed (gaierror: Name or service not known)", "DHCP options"),
        ("pypi.org", "timeout", "FAIL", "TCP connect timed out on 443", "the GPU security group's egress on 443"),
        ("download.pytorch.org", "tls", "FAIL", "TLS handshake failed (ConnectionResetError", "allowlist"),
        ("sh.rustup.rs", "tls-timeout", "FAIL", "TLS handshake failed (no answer after the TCP connect)", "TLS SNI"),
        (
            "files.pythonhosted.org",
            "cert",
            "FAIL",
            "proxy or firewall answer: the TLS certificate of files.pythonhosted.org is not trusted (self-signed",
            "TLS-inspecting firewall",
        ),
        ("registry-1.docker.io", 407, "FAIL", "proxy or firewall answer: HTTP 407", "TLS-inspecting firewall"),
        ("registry-1.docker.io", 403, "WARN", "HTTP status 403 (expected 401)", "unexpected status"),
        ("registry-1.docker.io", 401, "PASS", "reachable in", None),
        ("pypi.org", ("slow", 6), "FAIL", "HTTP request failed: no answer 5 s after", "run the check again"),
    ],
    ids=["dns", "tcp-timeout", "tls-reset", "tls-timeout", "cert", "proxy-407", "403", "expected", "http-timeout"],
)
def test_each_failure_kind_is_one_line_with_its_next_step(monkeypatch, hub, secrets, host, how, level, start, step):
    Net(monkeypatch, {host: how})
    lines = H.run(ENV, pins.HF_GATED)
    got = _by(lines, "network", host)
    assert len(got) == 1 and got[0]["level"] == level and got[0]["message"].startswith(start), got
    assert [ln["level"] for ln in lines if ln is not got[0]] == ["PASS"] * (len(lines) - 1)
    printed = H.preflight_lines(got)
    assert printed[0][1] == f"network: {host}: {got[0]['message']}"
    assert (len(printed) == 1) if step is None else (printed[1][0] == "STEP" and step in printed[1][1]), printed


def test_a_download_redirect_to_a_host_that_fails_is_its_own_line(monkeypatch, hub, secrets):
    """An allowlist without the CDN of huggingface.co. The licence check does not follow the redirect, so it passes."""
    Net(monkeypatch, {CDN: "dns", RELEASE_CDN: "timeout"})
    lines = H.run(ENV, pins.HF_GATED)
    cdn = _by(lines, "network", CDN)[0]
    assert (
        cdn["level"] == "FAIL"
        and cdn["message"].startswith("DNS lookup failed")
        and "huggingface.co alone" in cdn["message"]
    ), cdn
    assert _by(lines, "network", RELEASE_CDN)[0]["message"].startswith("TCP connect timed out on 443")
    assert _by(lines, "network", "huggingface.co")[0]["level"] == "PASS"
    assert {ln["level"] for ln in _by(lines, "token") + _by(lines, "licence")} == {"PASS"}


def test_a_download_host_gets_time_for_its_first_byte(monkeypatch, hub, secrets):
    """The HF CDN reads a file that its edge does not hold from its origin before the first byte. TARGETS keep
    STEP_TIMEOUT."""
    slow = ("slow", H.STEP_TIMEOUT + 3)
    net = Net(monkeypatch, {CDN: slow, RELEASE_CDN: slow, "pypi.org": slow})
    lines = H.run(ENV, pins.HF_GATED)
    assert _by(lines, "network", CDN)[0]["level"] == "PASS"
    assert _by(lines, "network", RELEASE_CDN)[0]["level"] == "PASS"
    assert _by(lines, "network", "pypi.org")[0]["level"] == "FAIL"
    assert {w for h, _, _, w in net.requests if h in (CDN, RELEASE_CDN)} == {H.DOWNLOAD_TIMEOUT}


@pytest.mark.parametrize("host,token_target", [("huggingface.co", "huggingface.co"), ("nvcr.io", "nvcr.io")])
def test_a_network_fault_never_reads_as_a_token_fault(monkeypatch, hub, secrets, host, token_target):
    net = Net(monkeypatch, {host: "timeout"})
    if host == "huggingface.co":
        hub.serve(lambda url: pytest.fail(f"the Hub was asked: {url}"))
    lines = H.run(ENV, pins.HF_GATED)
    assert _by(lines, "network", host)[0]["level"] == "FAIL"
    assert {ln["level"] for ln in _by(lines, "secret")} == {"PASS"}
    assert [(ln["level"], ln["message"]) for ln in _by(lines, "token", token_target)] == [
        ("SKIP", f"not checked: network ({host} failed)")
    ]
    if host == "huggingface.co":
        assert not hub.calls and _by(lines, "licence") == [
            {
                "category": "licence",
                "target": "huggingface.co",
                "level": "SKIP",
                "message": "not checked: network (huggingface.co failed)",
            }
        ]
    else:
        assert (
            not [r for r in net.requests if r[0] == "nvcr.io"]
            and _by(lines, "token", "huggingface.co")[0]["level"] == "PASS"
        )


@pytest.mark.parametrize(
    "name,answer,start",
    [
        ("HfToken", (400, b'{"__type": "AccessDeniedException", "Message": "not authorized"}'), "AccessDenied: "),
        ("NgcApiKey", (400, b'{"__type": "ResourceNotFoundException"}'), "not found: "),
        ("HfToken", (200, b'{"SecretString": ""}'), "empty: "),
        ("HfToken", (200, json.dumps({"SecretString": NOT_HF}).encode()), "no Hugging Face token: "),
        ("NgcApiKey", (200, json.dumps({"SecretString": NOT_NGC}).encode()), "no NGC API key: "),
        ("NgcApiKey", urllib.error.URLError(socket.timeout("timed out")), "endpoint unreachable: secretsmanager."),
    ],
    ids=["access-denied", "not-found", "empty", "not-an-hf-token", "not-an-ngc-key", "unreachable"],
)
def test_each_secret_failure_has_its_message_and_stops_its_token_check(monkeypatch, hub, secrets, name, answer, start):
    net = Net(monkeypatch)
    secrets.answers[("GetSecretValue", name)] = answer
    lines = H.run(ENV, pins.HF_GATED)
    (got,) = _by(lines, "secret", name)
    assert got["level"] == "FAIL" and got["message"].startswith(start), got
    assert not any(w in json.dumps(lines) for w in (NOT_HF, *NOT_NGC.split()))
    assert H.preflight_lines([got])[1][0] == "STEP"
    if name == "HfToken":
        assert not hub.calls
        assert [ln["message"] for ln in _by(lines, "token", "huggingface.co") + _by(lines, "licence")] == [
            "not checked: secret"
        ] * 2
    else:
        assert not [r for r in net.requests if r[0] == "nvcr.io" and "Authorization" in r[2]]
        assert [ln["message"] for ln in _by(lines, "token", "nvcr.io")] == ["not checked: secret"]


def test_a_secret_that_still_holds_the_cdk_placeholder_says_so(monkeypatch, hub, secrets):
    """CDK makes each secret with one generated version. `secrets set` adds the next."""
    Net(monkeypatch)
    value = token_hex(8)
    secrets.answers[("GetSecretValue", "NgcApiKey")] = (200, json.dumps({"SecretString": value}).encode())
    secrets.answers[("DescribeSecret", "NgcApiKey")] = (200, b'{"VersionIdsToStages": {"a": ["AWSCURRENT"]}}')
    lines = H.run(ENV, pins.HF_GATED)
    assert _by(lines, "secret", "NgcApiKey")[0]["message"] == "still the CDK placeholder: run `secrets set ngc`"
    assert _by(lines, "token", "nvcr.io")[0]["message"] == "not checked: secret" and value not in json.dumps(lines)


def test_a_rejected_ngc_key_is_a_token_failure(monkeypatch, hub, secrets):
    Net(monkeypatch, {"nvcr.io": lambda path, headers: _nvcr(path, headers, key="another key")})
    lines = H.run(ENV, pins.HF_GATED)
    (got,) = _by(lines, "token", "nvcr.io")
    assert (got["level"], got["message"]) == ("FAIL", "NGC rejected the key (HTTP 401) for a pull of nvidia/pytorch")
    assert "`secrets set ngc --overwrite`" in H.preflight_lines([got])[1][1] and NGC_KEY not in json.dumps(lines)


def test_licence_lines_reuse_hf_access(monkeypatch, hub, secrets):
    """The token and licence lines are hf_access.py's check. A missing licence of an `only` repository is a WARN."""
    Net(monkeypatch)
    only = {e["repo"] for e in pins.HF_GATED if e.get("only")}
    hub.serve(lambda url: 403 if any(f"/{r}/" in url for r in only) or "/Cosmos-Guardrail1/" in url else 302)
    lines = H.run(ENV, pins.HF_GATED)
    _, out = hub.module.check(FAKE_TOKEN, pins.HF_GATED)
    got = [(ln["level"], ln["message"]) for ln in _by(lines, "token", "huggingface.co") + _by(lines, "licence")]
    # its own messages, and what needs the repository on a missing licence (`only` already says it)
    guard = next(e for e in pins.HF_GATED if e["repo"] == "nvidia/Cosmos-Guardrail1")
    assert got == [
        (lvl, msg + (f"; needed by {guard['used_by']}" if "/Cosmos-Guardrail1" in msg and lvl == "FAIL" else ""))
        for lvl, msg in out
    ]
    levels = {ln["target"]: ln["level"] for ln in _by(lines, "licence")}
    assert levels["nvidia/Cosmos-Guardrail1"] == "FAIL" and {levels[r] for r in only} == {"WARN"}
    assert "`launch transfer`" in guard["used_by"]
    steps = [s for lvl, s in H.preflight_lines(_by(lines, "licence")) if lvl == "STEP"]
    assert len(steps) == 1 + len(only) and "accept the licence" in steps[0]


def test_every_gated_repository_names_what_needs_it_and_the_cache_manifest_is_covered():
    """A pins/cache.json model is in HF_GATED at the same revision, or is marked "gated": false."""
    manifest = pins.cache_manifest()["models"]
    gated = {e["repo"]: e for e in pins.HF_GATED}
    for key, m in manifest.items():
        if m.get("gated") is False:
            assert m["repo_id"] not in gated, key
        else:
            assert gated[m["repo_id"]]["revision"] == m["revision"], key
    for e in pins.HF_GATED:
        assert bool(e.get("used_by")) != bool(e.get("only")), e["repo"]


def test_a_targeted_check_asks_only_the_named_repositories_by_the_runners_rule(monkeypatch, hub, secrets):
    """{"repos": […]} (net_check.sh --repos): a missing licence fails even for an `only` entry. No NGC key read."""
    net = Net(monkeypatch)
    t2i = pins.COSMOS_PREDICT2_T2I[0]
    hub.serve(lambda url: 403 if f"/{t2i}/" in url else 302)
    repos = [t2i, "nvidia/Cosmos-Reason2-8B", "nvidia/Alpamayo-R1-10B", "someone/else"]
    lines = H.run(ENV, pins.HF_GATED, repos=repos, not_gated=("nvidia/Alpamayo-R1-10B",))
    assert [(ln["target"], ln["level"]) for ln in _by(lines, "licence")] == [
        (t2i, "FAIL"),
        ("nvidia/Cosmos-Reason2-8B", "PASS"),
        ("nvidia/Alpamayo-R1-10B", "SKIP"),
        ("someone/else", "WARN"),
    ]
    resolves = {u.split("/resolve/")[0] for u, _ in hub.calls if "/resolve/" in u}
    assert resolves == {f"https://huggingface.co/{t2i}", "https://huggingface.co/nvidia/Cosmos-Reason2-8B"}
    assert [ln["target"] for ln in _by(lines, "secret")] == ["HfToken"] and not _by(lines, "token", "nvcr.io")
    assert not [r for r in net.requests if r[0] == "nvcr.io" and "Authorization" in r[2]]
    assert _by(lines, "token", "huggingface.co")[0]["message"] == "HF account: pai-pipeline"
    assert len(_by(lines, "network")) == len(H.TARGETS) + 2


def _deployed_handler(tmp_path):
    """The handler beside its data files, as in the Lambda's asset."""
    shutil.copy(ROOT / "containers/preflight_check/handler.py", tmp_path / "handler.py")
    (tmp_path / "hf_gated.json").write_text(json.dumps(pins.HF_GATED))
    (tmp_path / "not_gated.json").write_text("[]")
    return load_module("preflight_check_copy", tmp_path / "handler.py")


def test_the_handler_refuses_a_malformed_repos_event(tmp_path):
    h = _deployed_handler(tmp_path)
    for repos in ([], ["no-slash"], ["a/b c"], "a/b", [1]):
        out = h.handler({"repos": repos}, types.SimpleNamespace(get_remaining_time_in_millis=lambda: 60000))
        assert len(out) == 1 and out[0]["level"] == "FAIL" and out[0]["message"].startswith("the event's repos must"), (
            repos
        )


def test_the_handler_returns_what_it_has_before_the_function_times_out(tmp_path, monkeypatch, capsys):
    """It answers 3 s before the timeout, with a FAIL that names the running stage. The log holds no value."""
    h = _deployed_handler(tmp_path)

    def slow(env, entries, lines, state, repos, not_gated):
        lines.append(h._line("network", "pypi.org", "PASS", "reachable in 0.10 s (HTTP 200)"))
        state["stage"] = "token"
        time.sleep(3)

    monkeypatch.setattr(h, "run", slow)
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    out = h.handler({}, types.SimpleNamespace(get_remaining_time_in_millis=lambda: 4000))
    assert [(ln["category"], ln["level"]) for ln in out] == [("network", "PASS"), ("token", "FAIL")]
    assert out[1]["message"] == "did not finish within the function's timeout (the token checks were running)"
    assert "run `preflight` again" in H.preflight_lines(out)[-1][1]
    assert [json.loads(x) for x in capsys.readouterr().out.splitlines()] == out


def test_the_operator_side_reads_a_failed_function():
    assert H.preflight_lines({"errorType": "Sandbox.Timedout", "errorMessage": "Task timed out after 60.00 seconds"})[
        0
    ] == ("FAIL", "in-account check: the function failed (Sandbox.Timedout: Task timed out after 60.00 seconds)")
    assert H.preflight_lines([]) == [("FAIL", "in-account check: the function gave no lines")]


def test_the_secret_read_is_signed_like_botocore(monkeypatch):
    """The handler's SigV4 uses the standard library only."""
    # fake credentials, made at run time, with / and + as in a real secret key
    fake_secret_key = token_hex(17) + "/+"
    fake_session = "fake-session"
    for k, v in {
        "AWS_ACCESS_KEY_ID": "AKIDEXAMPLE",
        "AWS_SECRET_ACCESS_KEY": fake_secret_key,
        "AWS_SESSION_TOKEN": fake_session,
    }.items():
        monkeypatch.setenv(k, v)
    host, body = "secretsmanager.us-east-2.amazonaws.com", json.dumps({"SecretId": ARNS["HfToken"]}).encode()
    for action in ("GetSecretValue", "DescribeSecret"):
        mine = H._sigv4("us-east-2", host, action, body, dt.datetime(2026, 11, 4, 12, 0, tzinfo=dt.timezone.utc))
        req = AWSRequest(
            method="POST",
            url=f"https://{host}/",
            data=body,
            headers={k: v for k, v in mine.items() if k != "authorization"},
        )
        req.context["timestamp"] = mine["x-amz-date"]
        auth = SigV4Auth(Credentials("AKIDEXAMPLE", fake_secret_key, fake_session), "secretsmanager", "us-east-2")
        assert mine["authorization"].endswith(
            "Signature=" + auth.signature(auth.string_to_sign(req, auth.canonical_request(req)), req)
        ), action


# --- the Lambda in the templates -----------------------------------------------------------------------------------
def _fn(asm):
    t = asm.templates["PhysicalAiAutoBase"]
    (lid,) = [
        k for k, r in t["Resources"].items() if r["Type"] == "AWS::Lambda::Function" and k.startswith("PreflightCheck")
    ]
    return t, lid, t["Resources"][lid]["Properties"]


@pytest.mark.parametrize("attach", [False, True], ids=["created VPC", "attach"])
def test_the_lambda_runs_in_the_runners_private_subnets_with_their_security_group(default_asm, attach):
    asm = cfn.synth({**cfn.ALL_FLAGS, **cfn.ATTACH_CONTEXT}) if attach else default_asm
    t, _, props = _fn(asm)
    sgs = [k for k, r in t["Resources"].items() if r["Type"] == "AWS::EC2::SecurityGroup"]
    gpu_sg = next(k for k in sgs if cfn.base_id(k) == "GpuSg")
    assert len(sgs) == 2 and props["VpcConfig"]["SecurityGroupIds"] == [{"Fn::GetAtt": [gpu_sg, "GroupId"]}]
    contract = next(
        r["Properties"]["Value"]
        for r in t["Resources"].values()
        if r["Type"] == "AWS::SSM::Parameter" and r["Properties"]["Name"] == "/pai-auto/base/private-subnet-ids"
    )
    subnets = props["VpcConfig"]["SubnetIds"]
    if attach:
        assert subnets == [
            s.split(":")[0] for s in cfn.ATTACH_CONTEXT["vpcPrivateSubnets"].split(",")
        ] and contract == ",".join(subnets)
    else:
        # PhysicalAiAutoNetwork's subnets, from the SSM contract (stacks/network.py Shared)
        assert subnets == [x for x in contract["Fn::Join"][1] if x != ","]
        assert all(
            t["Parameters"][s["Fn::Select"][1]["Fn::Split"][1]["Ref"]]["Default"]
            == "/pai-auto/network/private-subnet-ids"
            for s in subnets
        )


def test_the_lambda_role_reads_the_two_pipeline_secrets_only(default_asm):
    t, lid, props = _fn(default_asm)
    role = cfn.role_logical_id(t, "PreflightCheckRole")
    assert props["Role"] == {"Fn::GetAtt": [role, "Arn"]}
    assert not cfn.managed_policy_arns(default_asm, "PhysicalAiAutoBase", "PreflightCheckRole")
    logs = next(k for k in t["Resources"] if k.startswith("PreflightCheckLogs"))
    hf, ngc = (next(k for k in t["Resources"] if cfn.base_id(k) == n) for n in ("HfToken", "NgcApiKey"))
    statements = cfn.statements_for_role(default_asm, "PhysicalAiAutoBase", "PreflightCheckRole")
    got = sorted(
        (
            st["Effect"],
            tuple(sorted(cfn.as_list(st["Action"]))),
            tuple(cfn.render(r) for r in cfn.as_list(st["Resource"])),
        )
        for st in statements
    )
    eni = [
        "ec2:AssignPrivateIpAddresses",
        "ec2:CreateNetworkInterface",
        "ec2:DeleteNetworkInterface",
        "ec2:DescribeNetworkInterfaces",
        "ec2:DescribeSubnets",
        "ec2:UnassignPrivateIpAddresses",
    ]
    # writes: the interfaces of this account and region, and the function's own subnets and security group
    ec2 = f"arn:aws:ec2:{cfn.TEST_REGION}:{cfn.TEST_ACCOUNT}:"
    own = (
        ec2 + "security-group/" + cfn.render(props["VpcConfig"]["SecurityGroupIds"][0]),
        *(ec2 + "subnet/" + cfn.render(s) for s in props["VpcConfig"]["SubnetIds"]),
    )
    assert got == sorted(
        [
            ("Allow", ("logs:CreateLogStream", "logs:PutLogEvents"), ("${%s.Arn}" % logs,)),
            ("Allow", ("ec2:CreateNetworkInterface",), (ec2 + "network-interface/*", *own)),
            (
                "Allow",
                ("ec2:AssignPrivateIpAddresses", "ec2:UnassignPrivateIpAddresses"),
                (ec2 + "network-interface/*",),
            ),
            # Lambda's check at CreateFunction accepts DeleteNetworkInterface only on "*"
            ("Allow", ("ec2:DeleteNetworkInterface",), ("*",)),
            ("Allow", ("ec2:DescribeNetworkInterfaces", "ec2:DescribeSubnets"), ("*",)),
            (
                "Allow",
                ("secretsmanager:DescribeSecret", "secretsmanager:GetSecretValue"),
                ("${%s}" % hf, "${%s}" % ngc),
            ),
            ("Allow", ("kms:Decrypt",), (f"arn:aws:kms:{cfn.TEST_REGION}:{cfn.TEST_ACCOUNT}:key/*",)),  # SecretsKey
            ("Deny", tuple(sorted(eni + ["ec2:DetachNetworkInterface"])), ("*",)),
        ]
    )
    assert next(st for st in statements if st["Effect"] == "Deny")["Condition"] == {
        "Null": {"lambda:SourceFunctionArn": "false"}
    }
    assert props["Environment"]["Variables"] == {
        "HF_SECRET_ARN": {"Ref": hf},
        "NGC_SECRET_ARN": {"Ref": ngc},
        "NGC_REPOSITORY": "nvidia/pytorch",  # the Harmonizer's NGC PyTorch: no NuRec image (built from source)
    }
    assert pins.HARMONIZER_IMAGE.startswith("nvcr.io/nvidia/pytorch:")
    assert props["Timeout"] == 60 and props["LoggingConfig"] == {"LogGroup": {"Ref": logs}}
    param = next(
        r["Properties"]
        for r in t["Resources"].values()
        if r["Type"] == "AWS::SSM::Parameter" and r["Properties"]["Name"] == "/pai-auto/base/preflight-check-function"
    )
    assert param["Value"] == {"Ref": lid}


def test_the_lambda_ships_the_runners_hf_access(default_asm):
    """The function holds the runners' own hf_access.py and HF_GATED table, byte for byte."""
    _, _, props = _fn(default_asm)
    asset = default_asm.outdir / ("asset." + props["Code"]["S3Key"].removesuffix(".zip"))
    assert sorted(p.name for p in asset.iterdir()) == ["handler.py", "hf_access.py", "hf_gated.json", "not_gated.json"]
    assert (asset / "handler.py").read_bytes() == (ROOT / "containers/preflight_check/handler.py").read_bytes()
    assert (asset / "hf_access.py").read_bytes() == (ROOT / "scripts/hf_access.py").read_bytes()
    assert json.loads((asset / "hf_gated.json").read_text()) == pins.HF_GATED
    manifest = pins.cache_manifest()["models"]
    assert json.loads((asset / "not_gated.json").read_text()) == sorted(
        m["repo_id"] for m in manifest.values() if m.get("gated") is False
    )
    assert props["Handler"] == "handler.handler"


# --- bin/lib/net_check.sh and the preflight section ----------------------------------------------------------------
_AWS = r"""
import json, os, sys
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(" ".join(a) + "\n")
opt = lambda k: a[a.index(k) + 1] if k in a else ""
if a == ["--version"]:
    print("aws-cli/2.15.0 Python/3.11"); sys.exit(0)
if a[:3] == ["configure", "get", "region"]:
    print("us-east-2"); sys.exit(0)
if a[:2] == ["sts", "get-caller-identity"]:
    print("arn:aws:sts::123456789012:assumed-role/Operator/me"); sys.exit(0)
if a[:2] == ["cloudformation", "describe-stacks"] and opt("--stack-name") == "PhysicalAiAutoBase" and os.environ.get("FAKE_BASE"):
    q = opt("--query")
    if "StackStatus" in q:
        print("CREATE_COMPLETE")
    else:
        print(os.environ.get("FAKE_FN", "None") if "PreflightCheckFunctionName" in q else "None")
    sys.exit(0)
if a[:2] == ["cloudformation", "describe-stacks"]:
    print(f"An error occurred (ValidationError): Stack with id {opt('--stack-name')} does not exist", file=sys.stderr)
    sys.exit(254)
if a[:2] == ["lambda", "get-function-configuration"]:
    print("Active\tvpc-0123456789abcdef0\tsg-0123456789abcdef0"); sys.exit(0)  # pragma: allowlist secret  placeholder VPC and security group IDs
if a[:2] == ["lambda", "invoke"]:
    open(os.environ["FAKE_LOG"], "a").write("payload " + open(opt("--payload")[len("fileb://"):]).read() + "\n")
    open(a[-1], "w").write(os.environ["FAKE_PAYLOAD"]); print('{"StatusCode": 200}'); sys.exit(0)
print("An error occurred (AccessDenied) when calling the operation", file=sys.stderr)
sys.exit(254)
"""
SECTION = "== In-account check from the GPU subnets"
FN = "PhysicalAiAutoBase-PreflightCheck8B0B8A53-abc"


def _line(category, target, level, message):
    return {"category": category, "target": target, "level": level, "message": message}


PAYLOAD = [
    _line("network", "huggingface.co", "PASS", "reachable in 0.21 s (HTTP 401)"),
    _line("network", "pypi.org", "FAIL", "TCP connect timed out on 443 after 5.0 s (pip / uv index)"),
    _line("secret", "HfToken", "PASS", "read: a Hugging Face token (the value is not shown)"),
    _line("secret", "NgcApiKey", "PASS", "read: an NGC API key (the value is not shown)"),
    _line(
        "token",
        "nvcr.io",
        "PASS",
        "NGC accepted the key for a pull of nvidia/pytorch (token exchange at nvcr.io/token)",
    ),
    _line("token", "huggingface.co", "PASS", "HF account: pai-pipeline"),
    _line(
        "licence",
        "nvidia/x",
        "FAIL",
        "pai-pipeline has not accepted the NVIDIA Open Model License for nvidia/x: https://huggingface.co/nvidia/x",
    ),
]


def _repo(tmp_path):
    repo = tmp_path / "repo"
    for rel in (
        "bin/preflight.sh",
        "bin/lib/checks.sh",
        "bin/lib/gpu_types.sh",
        "bin/lib/region.sh",
        "bin/lib/net_check.sh",
        "stacks/network.py",
        *CONFIG_FILES,
        "containers/preflight_check/handler.py",
        *CLI_FILES,
    ):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text((ROOT / rel).read_text())
    (repo / "cdk.json").write_text(json.dumps({"app": "python3 app.py", "context": {}}))
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    write_exe(bindir, "aws", _AWS, shebang=f"#!{sys.executable}\n")
    log = tmp_path / "aws.log"
    log.write_text("")
    env = {
        "PATH": f"{bindir}:{os.path.dirname(sys.executable)}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "REGION": "us-east-2",
        "FAKE_LOG": str(log),
    }
    return repo, env, log


def _section(stdout: str) -> tuple[str, list[str]]:
    _, _, rest = stdout.partition(SECTION)
    title, _, body = rest.partition("\n")
    return SECTION + title, [ln.strip() for ln in body.split("\n== ", 1)[0].splitlines() if ln.strip()]


def _net_check(tmp_path, *args, **env):
    repo, base, log = _repo(tmp_path)
    r = subprocess.run(
        ["bash", str(repo / "bin/lib/net_check.sh"), *args],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
        env={**base, **env},
    )
    calls = log.read_text().splitlines()
    return (
        r,
        [c for c in calls if c.startswith("lambda ")],
        [json.loads(c[8:]) for c in calls if c.startswith("payload ")],
    )


@pytest.mark.parametrize(
    "payload,code",
    [
        (PAYLOAD, 4),
        ([ln for ln in PAYLOAD if ln["category"] != "network"], 3),
        ([ln for ln in PAYLOAD if ln["level"] == "PASS"], 0),
        ({"errorType": "Sandbox.Timedout", "errorMessage": "Task timed out after 60.00 seconds"}, 5),
        (
            [
                _line(
                    "token",
                    "PreflightCheck",
                    "FAIL",
                    "did not finish within the function's timeout (the token checks were running)",
                )
            ],
            5,
        ),
    ],
    ids=["network-fail", "licence-fail", "all-pass", "function-error", "ran-out-of-time"],
)
def test_net_check_exit_codes(tmp_path, payload, code):
    """The launchers and `setup` read these codes: 0 no FAIL, 3 a secret, token or licence FAIL, 4 a network FAIL
    first, 5 not deployed or not invokable."""
    r, calls, sent = _net_check(tmp_path, FAKE_BASE="1", FAKE_FN=FN, FAKE_PAYLOAD=json.dumps(payload))
    assert r.returncode == code, (r.stdout, r.stderr)
    assert len(calls) == 2 and calls[1].startswith(f"lambda invoke --region us-east-2 --function-name {FN} ")
    assert sent == [{}] and "Summary:" not in r.stdout


def test_net_check_repos_sends_the_names_and_a_missing_licence_is_code_3(tmp_path):
    licence = [ln for ln in PAYLOAD if ln["category"] != "network"]
    r, _, sent = _net_check(
        tmp_path,
        "--repos",
        "nvidia/x,nvidia/Cosmos-Reason2-8B",
        FAKE_BASE="1",
        FAKE_FN=FN,
        FAKE_PAYLOAD=json.dumps(licence),
    )
    assert r.returncode == 3 and sent == [{"repos": ["nvidia/x", "nvidia/Cosmos-Reason2-8B"]}], r.stdout
    assert "licences of nvidia/x, nvidia/Cosmos-Reason2-8B" in _section(r.stdout)[0]
    r, calls, _ = _net_check(
        tmp_path / "x", "--repos", "nvidia/x,not a repo", FAKE_BASE="1", FAKE_FN=FN, FAKE_PAYLOAD="[]"
    )
    assert r.returncode == 5 and not calls and "--repos: 'not a repo' is not org/name" in r.stdout


def test_net_check_without_the_function_is_code_5_with_no_invoke(tmp_path):
    r, calls, _ = _net_check(tmp_path)
    assert r.returncode == 5 and not calls
    assert _section(r.stdout)[1] == [
        "SKIP  in-account check: PhysicalAiAutoBase not deployed in us-east-2 (the check runs in its GPU subnets)"
    ]
    r, calls, _ = _net_check(tmp_path / "x", FAKE_BASE="1")
    assert r.returncode == 5 and not calls
    assert _section(r.stdout)[1] == [
        "SKIP  in-account check: PhysicalAiAutoBase in us-east-2 has no PreflightCheck function "
        "yet (deploy PhysicalAiAutoBase again)"
    ]


def test_preflight_prints_the_in_account_lines_with_their_category_and_next_step(tmp_path):
    repo, env, log = _repo(tmp_path)
    r = subprocess.run(
        ["bash", str(repo / "bin/preflight.sh")],
        capture_output=True,
        text=True,
        timeout=120,
        env={**env, "FAKE_BASE": "1", "FAKE_FN": FN, "FAKE_PAYLOAD": json.dumps(PAYLOAD)},
    )
    title, lines = _section(r.stdout)
    assert r.returncode == 4
    assert title == SECTION + " (vpc-0123456789abcdef0, sg-0123456789abcdef0): network, Hugging Face token and NGC key"
    assert [ln[:6] + ln[6:].split(":")[0] for ln in lines if not ln.startswith("->")] == [
        "PASS  network",
        "FAIL  network",
        "PASS  secret",
        "PASS  secret",
        "PASS  token",
        "PASS  token",
        "FAIL  licence",
    ]
    assert lines[1] == "FAIL  network: pypi.org: TCP connect timed out on 443 after 5.0 s (pip / uv index)"
    assert lines[2].startswith("-> the way out of the GPU subnets") and lines[-1].startswith(
        "-> sign in to huggingface"
    )
    assert len([c for c in log.read_text().splitlines() if c.startswith("lambda invoke ")]) == 1
    # the local check keeps its own section and label
    assert (
        "\n== Licences (Hugging Face: local check with this shell's HF_TOKEN)\n  SKIP  HF licences: needs python3 and "
        "HF_TOKEN" in r.stdout
    )


def test_preflight_names_the_steps_that_still_need_the_ngc_key(capsys):
    """The NuRec renderer is in private ECR (pai cache fill --fill nurec), so render-only stages need no NGC key."""
    from stacks.sfn_runner import stages as S

    assert S._main(["stages.py", "ngc-stages"]) == 0
    out = capsys.readouterr().out.split()
    assert out == [k for k, v in S.STAGES.items() if v["ngc_key"]] and "nurec-render" in out, out
    assert not {"nurec-serve", "alpasim", "alpasim-env"} & set(out)
    assert "stacks/sfn_runner/stages.py ngc-stages" in (ROOT / "bin/preflight.sh").read_text()

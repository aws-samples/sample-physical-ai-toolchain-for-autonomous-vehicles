"""The preflight check from the GPU subnets (the PreflightCheck Lambda of PhysicalAiAutoBase;
docs/design/network-attach.md D9, P14).

It runs in the runners' private subnets with their security group (GpuSg), so it goes through the same egress, NAT,
network ACLs and DNS. It checks network, secret, token and licence in this order. An unreachable host makes its token
line "not checked: network", so a network fault does not look like a token fault. No value goes into a line or a log:
the HF token goes only to huggingface.co, the NGC key only to nvcr.io. In AWS it only reads the 2 secrets. The event
can be {"repos": ["org/name", …]} (bin/lib/net_check.sh --repos): network always checks everything.

  python3 -I containers/preflight_check/handler.py preflight <output of aws lambda invoke>
      The preflight display: "<LEVEL><TAB><category>: <target>: <message>" lines, and "STEP<TAB>-> …" after a FAIL or
      WARN, which bin/preflight.sh and bin/lib/net_check.sh read. Standard library only (python 3.9 or newer).
"""

from __future__ import annotations

import base64
import concurrent.futures as cf
import datetime as dt
import hashlib
import hmac
import http.client
import json
import os
import re
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CATEGORIES = ("network", "secret", "token", "licence")
STEP_TIMEOUT = 5  # seconds for each step: TCP, TLS, HTTP
# seconds for the first byte from a download host: a CDN edge without the file reads it from its origin first. The two
# download hosts run one after the other, inside the function timeout of 60 s
DOWNLOAD_TIMEOUT = 15
NET_DEADLINE = 25  # seconds for all TARGETS, which run in parallel (the function timeout is 60 s)
HF_TIMEOUT = 8  # seconds for one request of scripts/hf_access.py (30 on the runners)
OK = (200, 206)
REDIRECTS = (301, 302, 303, 307, 308)
USER_AGENT = "pai-auto-preflight"
TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]+")  # send only a value that starts with hf_ to the Hub, as scripts/hf_token.sh
REPO_RE = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")
MAX_REPOS = 50

# The failure steps (the first words of a line; STEPS finds the next step from them)
DNS, TCP, TLS, PROXY, HTTP = (
    "DNS lookup failed",
    "TCP connect",
    "TLS handshake failed",
    "proxy or firewall answer",
    "HTTP request failed",
)

# The runners' run-time https sources of scripts/ and containers/, not the desktop's: (host, path, good HTTP status,
# use). A GET asks for the first byte only.
TARGETS = [
    ("huggingface.co", "/api/whoami-v2", (401,), "Hugging Face Hub: gated models and datasets"),
    ("nvcr.io", "/v2/", (401,), "NGC images: NuRec training, Harmonizer, AlpaGym renderer, CUDA bases"),
    ("registry-1.docker.io", "/v2/", (401,), "Docker Hub: AlpaSim image build"),
    ("pypi.org", "/simple/pip/", OK, "pip / uv index"),
    ("files.pythonhosted.org", "/", (404,), "pip / uv packages"),  # the CDN gives 404 for /
    ("download.pytorch.org", "/whl/", OK, "PyTorch wheels"),
    ("github.com", "/", OK, "git clone of the upstream code"),
    ("raw.githubusercontent.com", "/", (301,), "raw files: Alpamayo (1.5), AlpaGym"),  # / is a 301 to github.com
    ("amazon-efs-utils.aws.com", "/efs-utils-installer.sh", OK, "S3 Files mount helper (scripts/cache.sh)"),
    ("developer.download.nvidia.com", "/compute/cuda/repos/", OK, "CUDA apt keyring: AlpaGym, Alpamayo export"),
    ("sh.rustup.rs", "/", OK, "Rust installer of AlpaSim's own Dockerfile: AlpaSim, AlpaGym image builds"),
    (
        "static.rust-lang.org",
        "/",
        OK,
        "rustup-init (scripts/fetch_verified.sh) and the Rust toolchain: AlpaSim, AlpaGym",
    ),
]
HUB, NGC = TARGETS[0][0], TARGETS[1][0]
# Redirect targets (download hosts that an allowlist often misses): the GitHub release (the uv of
# scripts/fetch_verified.sh). The Hugging Face download CDN is the redirect of an HF_GATED payload (it needs the token,
# so it comes after secret).
GITHUB_RELEASE = (
    "github.com",
    "/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz",
    "GitHub release downloads: uv (scripts/fetch_verified.sh)",
)
HF_DOWNLOAD = "Hugging Face downloads; an allowlist with huggingface.co alone passes the 302 and fails the download"

_CTX = ssl.create_default_context()
_CTX.minimum_version = ssl.TLSVersion.TLSv1_2


def _line(category: str, target: str, level: str, message: str) -> dict:
    return {"category": category, "target": target, "level": level, "message": message}


# --- Network (the tests replace these functions) ---------------------------------------------------------------
def _resolve(host: str) -> str:
    return socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]


def _connect(ip: str) -> socket.socket:
    return socket.create_connection((ip, 443), timeout=STEP_TIMEOUT)


def _handshake(sock: socket.socket, host: str):
    return _CTX.wrap_socket(sock, server_hostname=host)


def _request(tls, host: str, path: str, headers: dict, timeout: float = STEP_TIMEOUT) -> tuple[int, dict]:
    conn = http.client.HTTPSConnection(host, 443, timeout=timeout)
    conn.sock = tls  # DNS, TCP and TLS are done above (to tell the failures apart by step)
    tls.settimeout(timeout)  # the socket keeps the TCP step's timeout otherwise
    try:
        conn.request("GET", path, headers={"User-Agent": USER_AGENT, **headers})
        r = conn.getresponse()
        r.read(1)
        return r.status, {k.lower(): v for k, v in r.getheaders()}
    finally:
        conn.close()


def _reason(e: BaseException) -> str:
    """A short description of the exception (the class name and the OS or TLS error text only; no request content)"""
    if isinstance(e, urllib.error.URLError) and isinstance(e.reason, BaseException):
        e = e.reason
    text = getattr(e, "strerror", None) or getattr(e, "verify_message", None) or getattr(e, "reason", None)
    return f"{type(e).__name__}: {text}" if isinstance(text, str) and text else type(e).__name__


class Probe:
    """A GET to one host, step by step (DNS -> TCP 443 -> TLS -> HTTP). phase is the current step, for the line of the
    overall timeout. headers go to host only."""

    def __init__(
        self,
        host: str,
        path: str,
        ok: tuple = OK,
        use: str = "",
        headers: dict | None = None,
        first_byte: bool = True,
        wait: float = STEP_TIMEOUT,
    ):
        self.host, self.path, self.ok, self.use, self.wait = host, path, ok, use, wait
        self.headers = {**({"Range": "bytes=0-0"} if first_byte else {}), **(headers or {})}
        self.phase, self.fail, self.status, self.answer, self.seconds = DNS, None, None, {}, 0.0

    def run(self) -> Probe:
        t0, sock, tls = time.monotonic(), None, None
        try:
            self.phase = DNS
            ip = _resolve(self.host)
            self.phase = TCP
            sock = _connect(ip)
            self.phase = TLS
            tls = _handshake(sock, self.host)
            self.phase = HTTP
            self.status, self.answer = _request(tls, self.host, self.path, self.headers, self.wait)
        except Exception as e:  # noqa: BLE001 — map each step to a failure kind
            self.seconds = time.monotonic() - t0
            self.fail = self._failure(e)
            return self
        finally:
            for s in (tls, sock):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass
        self.seconds = time.monotonic() - t0
        if self.status == 407 or {"proxy-authenticate", "x-squid-error"} & set(self.answer):
            self.fail = f"{PROXY}: HTTP {self.status} from a proxy"
        return self

    def _failure(self, e: BaseException) -> str:
        t = f"{self.seconds:.1f} s"
        if self.phase == DNS:
            return f"{DNS} ({_reason(e)}) after {t}"
        if self.phase == TCP:
            if isinstance(e, (TimeoutError, socket.timeout)):
                return f"{TCP} timed out on 443 after {t}"
            if isinstance(e, ConnectionRefusedError):
                return f"{TCP} refused on 443 after {t}"
            return f"{TCP} failed on 443 ({_reason(e)}) after {t}"
        if self.phase == TLS:
            if isinstance(e, ssl.SSLCertVerificationError):
                return f"{PROXY}: the TLS certificate of {self.host} is not trusted ({e.verify_message}) after {t}"
            if isinstance(e, (TimeoutError, socket.timeout)):
                return f"{TLS} (no answer after the TCP connect) after {t}"
            return f"{TLS} ({_reason(e)}) after {t}"
        if isinstance(e, (TimeoutError, socket.timeout)):
            return f"{HTTP}: no answer {self.wait:.0f} s after the request (TimeoutError) after {t}"
        return f"{HTTP} after the TLS handshake ({_reason(e)}) after {t}"

    def line(self, note: str = "") -> dict:
        use = f" ({self.use})" if self.use else ""
        if self.fail:
            return _line("network", self.host, "FAIL", self.fail + use)
        if self.status in self.ok:
            return _line("network", self.host, "PASS", f"reachable in {self.seconds:.2f} s (HTTP {self.status}){note}")
        want = " or ".join(map(str, self.ok))
        return _line(
            "network",
            self.host,
            "WARN",
            f"HTTP status {self.status} (expected {want}) in {self.seconds:.2f} s{note}{use}",
        )


def probe_all(targets: list[tuple], deadline: float = NET_DEADLINE) -> list[dict]:
    """TARGETS in parallel. A target with no answer in deadline seconds is a FAIL of its step."""
    probes = [Probe(*t) for t in targets]
    pool = cf.ThreadPoolExecutor(max_workers=len(probes))
    futures = [pool.submit(p.run) for p in probes]
    cf.wait(futures, timeout=deadline)
    pool.shutdown(wait=False)
    out = []
    for p, f in zip(probes, futures):
        if not f.done():
            out.append(_line("network", p.host, "FAIL", f"{p.phase} (no answer in {deadline:.0f} s) ({p.use})"))
        else:
            out.append(p.line())
    return out


def download_host(origin: str, path: str, headers: dict, use: str) -> tuple[Probe | None, str]:
    """Follows up to 3 redirects inside origin (headers go to origin only), then reads the first byte from the first
    Location on another host: (that Probe | None, the reason if None). A signed URL never goes into a line."""
    host = origin
    for _ in range(3):
        p = Probe(host, path, headers=headers).run()
        loc = p.answer.get("location")
        if p.fail or p.status not in REDIRECTS or not loc:
            return None, p.fail or f"{host} answered HTTP {p.status} without a redirect"
        u = urllib.parse.urlsplit(urllib.parse.urljoin(f"https://{host}{path}", loc))
        if u.scheme != "https" or not u.hostname:
            return None, f"{host} redirects to a URL that is not https"
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        if u.hostname != host:
            return Probe(u.hostname, path, use=use, wait=DOWNLOAD_TIMEOUT).run(), ""
    return None, f"more than 3 redirects on {origin}"


def redirect_line(probe: Probe | None, why: str, label: str, origin: str) -> dict:
    if probe is None:
        return _line("network", label, "SKIP", f"not checked: {why}")
    return probe.line(f"; the download redirect of {origin}")


# --- Secrets Manager (a SigV4-signed JSON POST; standard library only) --------------------------------------------
# name: (env var of the ARN, the WHAT of secrets set, the value format, the text for a wrong format, the PASS text)
SECRETS = {
    "HfToken": (
        "HF_SECRET_ARN",
        "hf",
        TOKEN_RE,
        "no Hugging Face token: the value does not start with hf_",
        "a Hugging Face token",
    ),
    "NgcApiKey": (
        "NGC_SECRET_ARN",
        "ngc",
        re.compile(r"[!-~]+"),
        "no NGC API key: the value has spaces or characters outside printable ASCII",
        "an NGC API key",
    ),
}


def _sigv4(region: str, host: str, action: str, body: bytes, now: dt.datetime) -> dict:
    """The SigV4 headers of a Secrets Manager POST, signed with the Lambda's env credentials."""
    amz = now.strftime("%Y%m%dT%H%M%SZ")
    day = amz[:8]
    headers = {
        "content-type": "application/x-amz-json-1.1",
        "host": host,
        "x-amz-date": amz,
        "x-amz-target": f"secretsmanager.{action}",
    }
    if os.environ.get("AWS_SESSION_TOKEN"):
        headers["x-amz-security-token"] = os.environ["AWS_SESSION_TOKEN"]
    names = ";".join(sorted(headers))
    canonical = "\n".join(
        ["POST", "/", "", *(f"{k}:{headers[k]}" for k in sorted(headers)), "", names, hashlib.sha256(body).hexdigest()]
    )
    scope = f"{day}/{region}/secretsmanager/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    key = ("AWS4" + os.environ["AWS_SECRET_ACCESS_KEY"]).encode()
    for part in (day, region, "secretsmanager", "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    headers["authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={os.environ['AWS_ACCESS_KEY_ID']}/{scope}, "
        f"SignedHeaders={names}, Signature={signature}"
    )
    return headers


def _secretsmanager(region: str, action: str, arn: str) -> tuple[int, bytes]:
    """GetSecretValue / DescribeSecret: (HTTP status, body). OSError (URLError) if the endpoint is not reachable"""
    host = f"secretsmanager.{region}.amazonaws.com"
    body = json.dumps({"SecretId": arn}).encode()
    req = urllib.request.Request(
        f"https://{host}/",
        data=body,
        method="POST",
        headers=_sigv4(region, host, action, body, dt.datetime.now(dt.timezone.utc)),
    )
    # HTTPS only, no proxy: any other URL type (file:, ftp:, data:, …) fails as unknown
    opener = urllib.request.OpenerDirector()
    for h in (
        urllib.request.HTTPSHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(h)
    try:
        with opener.open(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _call(region: str, action: str, arn: str) -> tuple[int, dict]:
    status, body = _secretsmanager(region, action, arn)
    try:
        doc = json.loads(body or b"{}")
    except ValueError:
        doc = {}
    return status, doc if isinstance(doc, dict) else {}


def read_secret(name: str, arn: str) -> tuple[str | None, dict]:
    """(value | None, the secret line). The value never goes into the line"""
    _, what, shape, wrong, kind = SECRETS[name]
    region = os.environ.get("AWS_REGION", "")
    fail = lambda msg: (None, _line("secret", name, "FAIL", msg))  # noqa: E731
    try:
        status, doc = _call(region, "GetSecretValue", arn)
    except OSError as e:
        return fail(f"endpoint unreachable: secretsmanager.{region}.amazonaws.com ({_reason(e)})")
    if status != 200:
        code = str(doc.get("__type") or "").rsplit("#", 1)[-1]
        if code.startswith("AccessDenied"):
            return fail("AccessDenied: the function's role cannot read it (secretsmanager:GetSecretValue)")
        if code == "ResourceNotFoundException":
            return fail(f"not found: no such secret in {region}")
        return fail(f"Secrets Manager error: {code or f'HTTP {status}'}")
    value = doc.get("SecretString")
    value = value.strip() if isinstance(value, str) else ""
    # CDK puts a random value in one version at create time, and secrets set adds versions (the same rule as
    # list-secret-version-ids in bin/preflight.sh). If DescribeSecret does not answer, the value format decides.
    try:
        status, meta = _call(region, "DescribeSecret", arn)
    except OSError:
        status, meta = None, {}
    versions = meta.get("VersionIdsToStages") if status == 200 else None
    if isinstance(versions, dict) and len(versions) < 2:
        return fail(f"still the CDK placeholder: run `secrets set {what}`")
    if not value:
        return fail("empty: the secret holds no value")
    if not shape.fullmatch(value):
        return fail(f"{wrong} (still the generated value?)")
    return value, _line("secret", name, "PASS", f"read: {kind} (the value is not shown)")


def ngc_token_line(key: str, repository: str) -> dict:
    """The nvcr.io token exchange of docker login and pull, for repository:<NGC_REPOSITORY>:pull. The key goes to
    nvcr.io only."""
    hello = Probe(NGC, "/v2/", ok=(401,)).run()
    challenge = hello.answer.get("www-authenticate", "")
    realm, service = (re.search(rf'{k}="([^"]+)"', challenge) for k in ("realm", "service"))
    if hello.fail or not realm:
        return _line(
            "token", NGC, "WARN", f"could not check the NGC key: {hello.fail or 'nvcr.io named no token service'}"
        )
    u = urllib.parse.urlsplit(realm.group(1))
    if u.scheme != "https" or u.hostname != NGC:
        return _line(
            "token",
            NGC,
            "WARN",
            f"could not check the NGC key: its token service {u.hostname} is not {NGC} "
            "(the key is sent to nvcr.io only)",
        )
    query = urllib.parse.urlencode(
        {"service": service.group(1) if service else "registry", "scope": f"repository:{repository}:pull"}
    )
    basic = base64.b64encode(f"$oauthtoken:{key}".encode()).decode()
    p = Probe(NGC, f"{u.path or '/'}?{query}", headers={"Authorization": f"Basic {basic}"}, first_byte=False).run()
    if p.fail:
        return _line("token", NGC, "WARN", f"could not check the NGC key: {p.fail}")
    if p.status == 200:
        return _line(
            "token", NGC, "PASS", f"NGC accepted the key for a pull of {repository} (token exchange at {NGC}{u.path})"
        )
    if p.status in (401, 403):
        return _line("token", NGC, "FAIL", f"NGC rejected the key (HTTP {p.status}) for a pull of {repository}")
    return _line("token", NGC, "WARN", f"could not check the NGC key: its token service answered HTTP {p.status}")


# --- token and licence (scripts/hf_access.py check itself) ------------------------------------------------------------
def hf_lines(hf_access, token: str, entries: list[dict], runner: bool = False) -> list[dict]:
    """Splits the lines of hf_access.check into token lines and one licence line per entry; without the account, the
    licences are not checked. A missing-licence line gets used_by, except an only line, whose text names it."""
    hf_access.TIMEOUT = HF_TIMEOUT
    _, out = hf_access.check(token, entries, runner)
    licence = out[len(out) - len(entries) :] if entries and len(out) > len(entries) else []
    lines = [
        _line(
            "token", HUB, "PASS" if level == "ACCOUNT" else level, f"HF account: {msg}" if level == "ACCOUNT" else msg
        )
        for level, msg in out[: len(out) - len(licence)]
    ]
    for e, (level, msg) in zip(entries, licence):
        need = (
            ""
            if e.get("only") or level not in ("FAIL", "WARN") or not e.get("used_by")
            else f"; needed by {e['used_by']}"
        )
        lines.append(_line("licence", e["repo"], level, msg + need))
    if entries and not licence:
        lines.append(_line("licence", HUB, "SKIP", "not checked: token"))
    return lines


def hf_download_line(token: str, entries: list[dict]) -> dict:
    """Reads the first byte from the download CDN of the first HF_GATED payload that redirects off huggingface.co."""
    why = "no pinned payload"
    for e in entries:
        page = f"/{'datasets/' if e['type'] == 'dataset' else ''}{e['repo']}"
        path = f"{page}/resolve/{e['revision']}/{urllib.parse.quote(e['payload'])}"
        probe, why = download_host(HUB, path, {"Authorization": f"Bearer {token}"}, HF_DOWNLOAD)
        if probe is not None:
            return probe.line(f"; the download redirect of {e['repo']}")
    return _line(
        "network",
        "Hugging Face download host",
        "SKIP",
        f"not checked: no pinned payload redirected ({why}; see the licence lines)",
    )


def _sorted(lines: list[dict]) -> list[dict]:
    order = {c: i for i, c in enumerate(CATEGORIES)}
    return sorted(lines, key=lambda ln: order.get(ln["category"], len(order)))


def run(
    env: dict,
    entries: list[dict],
    lines: list | None = None,
    state: dict | None = None,
    repos: list[str] | None = None,
    not_gated: tuple = (),
) -> list[dict]:
    """The whole check. It appends to lines and sets state["stage"], so that handler can return the lines so far on a
    timeout. repos: only these repositories, by the runners' rule (no NGC check). not_gated: the repositories with
    "gated": false in pins/cache.json."""
    lines = [] if lines is None else lines
    state = {} if state is None else state
    state["stage"] = "network"
    lines += probe_all(TARGETS)
    failed = {ln["target"] for ln in lines if ln["level"] == "FAIL"}
    if GITHUB_RELEASE[0] in failed:
        lines.append(_line("network", "GitHub release download host", "SKIP", "not checked: github.com failed"))
    else:
        origin, path, use = GITHUB_RELEASE
        lines.append(redirect_line(*download_host(origin, path, {}, use), "GitHub release download host", origin))
    state["stage"] = "secret"
    keys = {"NgcApiKey": None}
    for name, (variable, *_) in SECRETS.items():
        if repos is not None and name != "HfToken":
            continue
        try:
            keys[name], line = read_secret(name, env.get(variable, ""))
        except Exception as e:  # noqa: BLE001 — do not show the exception text (it can contain the request)
            keys[name], line = None, _line("secret", name, "FAIL", f"Secrets Manager error: {type(e).__name__}")
        lines.append(line)
    state["stage"] = "token"
    if repos is not None:
        pass  # the given repositories only: no check of the NGC key
    elif NGC in failed:
        lines.append(_line("token", NGC, "SKIP", f"not checked: network ({NGC} failed)"))
    elif keys["NgcApiKey"] is None:
        lines.append(_line("token", NGC, "SKIP", "not checked: secret"))
    else:
        try:
            lines.append(ngc_token_line(keys["NgcApiKey"], env["NGC_REPOSITORY"]))
        except Exception as e:  # noqa: BLE001
            lines.append(_line("token", NGC, "FAIL", f"the NGC check stopped ({type(e).__name__})"))
    why = f"network ({HUB} failed)" if HUB in failed else "secret" if keys["HfToken"] is None else ""
    if why:
        lines += [
            _line("network", "Hugging Face download host", "SKIP", f"not checked: {why}"),
            _line("token", HUB, "SKIP", f"not checked: {why}"),
            _line("licence", HUB, "SKIP", f"not checked: {why}"),
        ]
    else:
        try:
            import hf_access  # Lambda: the same folder (stacks/base_stack.py adds scripts/hf_access.py)

            lines.append(hf_download_line(keys["HfToken"], entries))
            state["stage"] = "licence"
            if repos is None:
                lines += hf_lines(hf_access, keys["HfToken"], entries)
            else:
                table = {e["repo"]: e for e in entries}
                lines += hf_lines(hf_access, keys["HfToken"], [table[r] for r in repos if r in table], runner=True)
                lines += [
                    _line("licence", r, "SKIP", f"{r}: not gated (pins/cache.json), no licence to accept")
                    if r in not_gated
                    else _line("licence", r, "WARN", f"{r}: not in stacks/pins.py HF_GATED, not checked")
                    for r in repos
                    if r not in table
                ]
        except Exception as e:  # noqa: BLE001
            lines.append(_line("token", HUB, "FAIL", f"the Hugging Face check stopped ({type(e).__name__})"))
    state["stage"] = "done"
    return _sorted(lines)


def handler(event, context):
    """When the check does not end 3 s before the function timeout, it returns the lines so far and a FAIL for the
    running check, so that a slow Hub does not lose the network lines."""
    here = Path(__file__).resolve().parent
    entries = json.loads((here / "hf_gated.json").read_text(encoding="utf-8"))
    not_gated = tuple(json.loads((here / "not_gated.json").read_text(encoding="utf-8")))
    repos = event.get("repos") if isinstance(event, dict) else None
    if repos is not None and not (
        isinstance(repos, list)
        and 0 < len(repos) <= MAX_REPOS
        and all(isinstance(r, str) and REPO_RE.fullmatch(r) for r in repos)
    ):
        return [_line("licence", "repos", "FAIL", f"the event's repos must be 1 to {MAX_REPOS} names org/name")]
    lines, state = [], {}
    worker = threading.Thread(target=run, args=(dict(os.environ), entries, lines, state, repos, not_gated), daemon=True)
    worker.start()
    worker.join(max(1.0, context.get_remaining_time_in_millis() / 1000 - 3))
    out = _sorted(list(lines))
    if worker.is_alive():
        stage = state.get("stage", "network")
        out = _sorted(
            out
            + [
                _line(
                    stage,
                    "PreflightCheck",
                    "FAIL",
                    f"did not finish within the function's timeout (the {stage} checks were running)",
                )
            ]
        )
    for ln in out:  # CloudWatch Logs (the lines hold no values)
        print(json.dumps(ln, sort_keys=True))
    return out


# --- The preflight display ---------------------------------------------------------------------------------------
# The next step after a FAIL / WARN: per category, (regex of the text, step); the first match wins. {target}: the
# line's target.
STEPS = {
    "network": [
        (
            "^" + DNS,
            "DNS of the GPU subnets: the VPC's enableDnsSupport and DHCP options (the Amazon resolver: the "
            "security groups allow no port 53 to another DNS server)",
        ),
        (
            "^" + TCP,
            "the way out of the GPU subnets: the 0.0.0.0/0 route of their route tables (NAT gateway, transit "
            "gateway or firewall), the GPU security group's egress on 443, network ACLs (443 out, 1024-65535 "
            "back in)",
        ),
        (
            "^" + TLS,
            "a firewall or proxy that allows hosts by name (TLS SNI) does not allow {target}: add it to the "
            "allowlist of the GPU subnets",
        ),
        (
            "^" + PROXY,
            "a proxy or TLS-inspecting firewall answers for {target}: let the GPU subnets reach it directly "
            "(the runners use no proxy and trust public certificates only)",
        ),
        (
            "^" + HTTP + ": no answer",
            "{target} did not answer in time: run the check again (a slow answer passes the next time); if it "
            "repeats, a firewall or proxy holds the connection after the TLS handshake",
        ),
        (
            "^" + HTTP,
            "the connection to {target} broke after the TLS handshake: a firewall or proxy that inspects traffic",
        ),
        (
            "^HTTP status",
            "{target} answered with an unexpected status: run `preflight` again; if it stays, update "
            "the probe in containers/preflight_check/handler.py",
        ),
    ],
    "secret": [
        ("^AccessDenied", "the function's role reads HfToken: deploy PhysicalAiAutoBase again"),
        ("^not found", "deploy PhysicalAiAutoBase in this region, then run `secrets set hf`"),
        (
            "^endpoint unreachable",
            "the GPU subnets' path to Secrets Manager: the security group of its interface "
            "endpoint (443 from the subnets), or the egress above",
        ),
        (
            "^(still the CDK placeholder|empty|no Hugging Face token|no NGC API key)",
            "store the value: `secrets set hf` for HfToken, `secrets set ngc` for NgcApiKey",
        ),
    ],
    "token": [
        (
            "rejected the token| is a write token",
            "store a Read token of the designated account: `secrets set hf --overwrite` (README, Prerequisites)",
        ),
        ("^NGC rejected the key", "store a valid NGC API key: `secrets set ngc --overwrite` (README, Prerequisites)"),
    ],
    "licence": [
        (
            " has not accepted the ",
            "sign in to huggingface.co as the designated account and accept the licence on the page the line names",
        )
    ],
    "*": [
        (
            "did not finish within the function's timeout",
            "run `preflight` again; the function's log group is PhysicalAiAutoBase PreflightCheckLogs",
        )
    ],
}


def preflight_lines(payload) -> list[tuple[str, str]]:
    """The output of aws lambda invoke -> [(LEVEL | STEP, text)]"""
    if isinstance(payload, dict) and "errorMessage" in payload:
        return [
            (
                "FAIL",
                f"in-account check: the function failed ({payload.get('errorType') or 'error'}: "
                f"{str(payload['errorMessage'])[:200]})",
            ),
            (
                "STEP",
                "-> run `preflight` again; its log group is PhysicalAiAutoBase PreflightCheckLogs (a run of 60 s "
                "means a check hung)",
            ),
        ]
    if not isinstance(payload, list) or not payload:
        return [("FAIL", "in-account check: the function gave no lines")]
    out = []
    for ln in payload:
        ln = ln if isinstance(ln, dict) else {}
        cat, target, level, msg = (str(ln.get(k, "")) for k in ("category", "target", "level", "message"))
        # The licence text (scripts/hf_access.py) contains the repository name
        out.append(
            (
                level if level in ("PASS", "WARN", "FAIL", "SKIP") else "WARN",
                f"{cat}: {msg}" if cat == "licence" and target in msg else f"{cat}: {target}: {msg}",
            )
        )
        if level in ("FAIL", "WARN"):
            step = next((s for pattern, s in STEPS.get(cat, []) + STEPS["*"] if re.search(pattern, msg)), "")
            if step:
                out.append(("STEP", "-> " + step.replace("{target}", target)))
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] != "preflight":
        print("usage: handler.py preflight <aws lambda invoke output file>", file=sys.stderr)
        return 2
    try:
        payload = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = None
    for level, msg in preflight_lines(payload):
        print(f"{level}\t{msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

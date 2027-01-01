"""boto3 for the CLI: one lazy session, a client cache and the read-only hook (R11).

Run commands write through their launchers, never through boto3: the hook refuses writes, secret or credential reads
and WithDecryption.
"""

from __future__ import annotations

import copy
import re
import threading

from pipeline_cli.core.env import REGION_RE, Env

READ_PREFIXES = ("Describe", "List", "Get", "Head", "BatchGet", "Lookup", "Filter")
# Reads that hand out a secret: GetSecretValue, ecr GetAuthorizationToken, sts GetSessionToken, sso
# GetRoleCredentials, ec2 GetPasswordData.
SECRET_READS = re.compile(r"SecretValue|Token|Credential|PasswordData")
# The pool serves the UI's parallel reads. Not adaptive mode: one throttle slows every call of a client, and the UI
# reads a Region's S3 through one client (it answers a throttle with its kept values, lib/store.py BACKOFF_S). These
# short timeouts (botocore's default: 60 s) and 3 attempts hold a hung read for about a minute.
CLIENT_CONFIG = {
    "retries": {"mode": "standard", "max_attempts": 3},
    "connect_timeout": 5,
    "read_timeout": 15,
    "max_pool_connections": 32,
}


class ReadOnlyError(PermissionError):
    """A write or a secret read through a read-only session."""


def refused(service: str, operation: str, params: dict) -> str | None:
    """Why a read-only session refuses this call, else None."""
    if not operation.startswith(READ_PREFIXES):
        return f"{service}:{operation} is not a read"
    if SECRET_READS.search(operation):
        return f"{service}:{operation} returns a secret or a credential"
    if params.get("WithDecryption"):
        return f"{service}:{operation} with WithDecryption=True"
    return None


def _guard(params, model, **_):
    why = refused(model.service_model.service_name, model.name, params)
    if why:
        raise ReadOnlyError(f"read-only session: {why}")


def client_config():
    """CLIENT_CONFIG as a botocore Config, merged over the session's own."""
    from botocore.config import Config

    return Config(**copy.deepcopy(CLIENT_CONFIG))  # botocore rewrites the retries dict that it is given


# No usable credentials or settings: botocore's class names and each service's codes. A ^ anchors a word to the class
# name, not to a code.
_NO_CREDS = re.compile(
    r"ExpiredToken|TokenRetrieval|NoCredentials|PartialCredentials|CredentialRetrieval|SSOTokenLoad|"
    r"UnauthorizedSSOToken|InvalidClientTokenId|UnrecognizedClient|ProfileNotFound|ConfigNotFound|ConfigParseError|"
    r"^InvalidConfigError|NoRegionError|^SSOError|LoginTokenLoad|UnknownCredential|NoAuthToken|"
    r"InvalidAccessKeyId|SignatureDoesNotMatch|InvalidSignatureException|AuthFailure|\bInvalidToken\b"
)


def no_credentials(exc: BaseException) -> bool:
    """Whether a call failed for want of usable credentials or settings, not for what it asked."""
    return bool(_NO_CREDS.search(f"{type(exc).__name__} {code(exc) or ''}"))


def code(exc: BaseException) -> str | None:
    """The error code of a botocore ClientError (None for other exceptions)."""
    resp = getattr(exc, "response", None)
    if isinstance(resp, dict):
        return str(resp.get("Error", {}).get("Code") or "") or None
    return None


THROTTLE_CODES = frozenset(
    {
        "ThrottlingException",
        "Throttling",
        "ThrottledException",
        "TooManyRequestsException",
        "RequestLimitExceeded",
        "RequestThrottled",
        "RequestThrottledException",
        "SlowDown",
        "ProvisionedThroughputExceeded",
        "ProvisionedThroughputExceededException",
    }
)


def throttled(exc: BaseException) -> bool:
    """Whether AWS refused a call for its rate: a throttling error code, or HTTP 429."""
    resp = getattr(exc, "response", None)
    if not isinstance(resp, dict):
        return False
    return code(exc) in THROTTLE_CODES or (resp.get("ResponseMetadata") or {}).get("HTTPStatusCode") == 429


# `pai ui`'s word for each S3 read.
S3_OPS = {"ListObjectsV2": "list", "ListObjects": "list", "GetObject": "get", "HeadObject": "head"}


def _by_count(counts: dict[str, int]) -> list[tuple[str, int]]:
    return sorted(counts.items(), key=lambda x: (-x[1], x[0]))


class CallMeter:
    """The requests of one session's clients, each attempt and retry. Thread-safe: the UI's threads share the
    clients."""

    def __init__(self):
        self._lock = threading.Lock()
        self._sent: dict[str, int] = {}
        self._s3: dict[str, int] = {}
        self._throttled = 0

    def note(self, service: str, throttled: bool = False, operation: str | None = None) -> None:
        with self._lock:
            self._sent[service] = self._sent.get(service, 0) + 1
            self._throttled += bool(throttled)
            if service == "s3":
                op = S3_OPS.get(operation or "", "other")
                self._s3[op] = self._s3.get(op, 0) + 1

    def handler(self, service: str):
        """A needs-retry handler that counts each attempt. It returns None, so botocore's own retry handler decides."""

        def attempt(response=None, operation=None, **_):
            http, parsed = response if isinstance(response, tuple) else (None, {})
            status = getattr(http, "status_code", None)
            self.note(
                service,
                status == 429 or ((parsed or {}).get("Error") or {}).get("Code") in THROTTLE_CODES,
                getattr(operation, "name", None),
            )

        return attempt

    def take(self) -> tuple[dict[str, int], int, dict[str, int]]:
        """({service: requests}, throttled, {S3 word: requests}) since the last take, then reset to 0."""
        with self._lock:
            sent, throttled, s3 = self._sent, self._throttled, self._s3
            self._sent, self._throttled, self._s3 = {}, 0, {}
        return sent, throttled, s3

    def line(self) -> str | None:
        """`pai ui`'s line of the calls since the last line, or None."""
        sent, throttled, s3 = self.take()
        if not sent:
            return None
        ops = f" ({', '.join(f'{o} {n}' for o, n in _by_count(s3))})" if s3 else ""
        by = ", ".join(f"{s} {n}{ops if s == 's3' else ''}" for s, n in _by_count(sent))
        return f"AWS calls in the last minute: {sum(sent.values())} ({by}), throttled {throttled}"


class Aws:
    """Read-only clients for "gpu", "lake" ("restricted": the restricted bucket is there) or a named region. One lock
    guards the session and the clients: a boto3 Session is not thread-safe, its clients are."""

    def __init__(self, env: Env):
        self._env = env
        self._session = None
        self._clients: dict[tuple[str, str], object] = {}
        self._lock = threading.Lock()
        self.meter = CallMeter()

    @property
    def env(self) -> Env:
        return self._env

    @property
    def region(self) -> str | None:
        return self._env.region

    @property
    def src_region(self) -> str | None:
        return self._env.src_region

    def region_of(self, where: str) -> str:
        region = {"gpu": self.region, "lake": self.src_region, "restricted": self.src_region}.get(where, where)
        if not region or not REGION_RE.fullmatch(region):
            raise ValueError(f"no region for {where!r}")
        return region

    def client(self, service: str, where: str = "gpu"):
        key = (service, self.region_of(where))
        with self._lock:
            if key not in self._clients:
                if self._session is None:
                    import boto3

                    self._session = boto3.session.Session(profile_name=self._env.profile)
                c = self._session.client(service, region_name=key[1], config=client_config())
                c.meta.events.register("before-parameter-build", _guard)
                # Counted by the signing name (states for Step Functions).
                c.meta.events.register("needs-retry", self.meter.handler(c.meta.service_model.signing_name))
                self._clients[key] = c
            return self._clients[key]


def session(env: Env) -> Aws:
    return Aws(env)

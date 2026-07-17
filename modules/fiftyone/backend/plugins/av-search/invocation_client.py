"""invocation_client.py — Cached SSM parameter resolution + SFN/HTTP helpers.

This module provides runtime (NOT CDK synth-time) helpers for FiftyOne plugins
to discover and invoke downstream IDP modules via SSM parameters.

CRITICAL: Runtime vs Deploy-time Resolution
--------------------------------------------
Some SSM parameters (e.g. /idp/autolabelling/endpoint) are written at runtime
by EC2 instances, NOT by CDK SSMRegistry.publish(). These params do not exist
at synth/deploy time. Plugins MUST use ``get_param()`` from this module for
ALL runtime SSM reads — never ``SSMRegistry.get()`` which is deploy-time only.

The ``get_param()`` function caches values with a 300s TTL to avoid excessive
SSM API calls during operator execution.
"""
from __future__ import annotations

import json
import logging
import time
import urllib.request
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)

_ssm_cache: dict[str, tuple[str, float]] = {}
_CACHE_TTL = 300  # seconds


class ParamNotFoundError(Exception):
    """Raised when an SSM parameter does not exist."""


def _safe_urlopen(req, *, allowed=("https",), timeout):
    """Open ``req`` via ``urllib`` only if its URL scheme is in ``allowed``.

    SSRF mitigation (ARCC BSC12): validate the target scheme against a strict
    allowlist *before* opening — never a denylist. ``req`` may be a
    ``urllib.request.Request`` or a URL string; the scheme is read from
    ``req.full_url`` for a ``Request``. Raises ``ValueError`` for any scheme not
    in ``allowed`` (e.g. ``file:``/``ftp:``) before any network access occurs.

    Args:
        req: A ``urllib.request.Request`` or URL string to open.
        allowed: Permitted URL schemes (default ``("https",)``).
        timeout: Socket timeout in seconds, forwarded to ``urlopen``.

    Returns:
        The ``urlopen`` response object.

    Raises:
        ValueError: If the URL scheme is not in ``allowed``.
    """
    url = req.full_url if isinstance(req, urllib.request.Request) else req
    scheme = urlparse(url).scheme.lower()
    if scheme not in {a.lower() for a in allowed}:
        raise ValueError(
            f"Refusing to open URL with scheme {scheme!r}; allowed schemes: {tuple(allowed)!r}"
        )
    # Scheme validated against the allowlist above, so file:/ftp:/custom SSRF vectors are rejected.
    return urllib.request.urlopen(req, timeout=timeout)  # nosec B310  # scheme allowlisted above


def get_param(path: str) -> str:
    """Read an SSM parameter with caching (TTL 300s).

    Args:
        path: SSM parameter path (e.g. ``/idp/ncore/state-machine-arn``).

    Returns:
        The parameter value.

    Raises:
        ParamNotFoundError: If the parameter does not exist.
    """
    now = time.monotonic()
    cached = _ssm_cache.get(path)
    if cached and (now - cached[1]) < _CACHE_TTL:
        return cached[0]

    try:
        ssm = boto3.client("ssm")
        resp = ssm.get_parameter(Name=path, WithDecryption=True)
        value = resp["Parameter"]["Value"]
        _ssm_cache[path] = (value, now)
        return value
    except ClientError as e:
        if e.response["Error"]["Code"] == "ParameterNotFound":
            raise ParamNotFoundError(
                f"SSM parameter '{path}' not found — is the owning module deployed?"
            ) from e
        raise


def start_sfn(ssm_path: str, input_json: dict) -> str:
    """Resolve a state machine ARN from SSM and start an execution.

    Args:
        ssm_path: SSM path containing the state machine ARN.
        input_json: Execution input payload.

    Returns:
        The execution ARN.
    """
    arn = get_param(ssm_path)
    sfn_client = boto3.client("stepfunctions")
    resp = sfn_client.start_execution(
        stateMachineArn=arn,
        input=json.dumps(input_json),
    )
    logger.info("Started SFN execution: %s", resp["executionArn"])
    return resp["executionArn"]


def describe_sfn(execution_arn: str) -> dict:
    """Describe a Step Functions execution.

    Args:
        execution_arn: The execution ARN to describe.

    Returns:
        The describe_execution response dict.
    """
    sfn_client = boto3.client("stepfunctions")
    return sfn_client.describe_execution(executionArn=execution_arn)


def call_endpoint(ssm_path: str, payload: dict, retries: int = 3) -> dict:
    """Resolve an endpoint URL from SSM and POST a JSON payload.

    Args:
        ssm_path: SSM path containing the endpoint URL.
        payload: JSON-serializable request body.
        retries: Number of retry attempts on connection failure.

    Returns:
        Parsed JSON response.
    """
    import urllib.request

    url = get_param(ssm_path)
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
    )

    last_err = None
    for attempt in range(retries):
        try:
            # Endpoint URL is an SSM-resolved in-VPC service address that may be plain http;
            # allow http+https but reject file:/ftp:/custom schemes (ARCC BSC12 SSRF).
            resp = _safe_urlopen(req, allowed=("https", "http"), timeout=30)
            return json.loads(resp.read())
        except (ConnectionError, OSError) as e:
            last_err = e
            logger.warning("Endpoint %s attempt %d failed: %s", url, attempt + 1, e)
            time.sleep(1 * (attempt + 1))

    raise ConnectionError(
        f"Endpoint at '{url}' unreachable after {retries} attempts"
    ) from last_err

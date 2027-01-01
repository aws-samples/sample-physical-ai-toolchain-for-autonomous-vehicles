"""The library's refusals and misses, and the UI's HTTP status for each (P3).

A CLI command prints these as one line. Any other ValueError is a bug. Forbidden is a ValueError too, so status()
checks it first.
"""

from __future__ import annotations


class BadKey(ValueError):
    """Malformed input: a bucket alias, a key, an ID or a request field (400)."""


class Forbidden(ValueError):
    """Well-formed, but not allowed here, such as a read-only UI's start (403)."""


class KeyRefused(Forbidden):
    """A well-formed key outside the allowed prefixes or under a hidden one (403)."""


class NotOurExecution(Forbidden):
    """An execution of a state machine that is not one of this deployment's (403)."""


class NotFound(LookupError):
    """No such object, job or execution, or a stack that is not deployed (404)."""


class NotDeployed(NotFound):
    """A stack that is not deployed in a region (404). The UI turns it into the deploy command."""

    def __init__(self, stack: str, region: str | None, detail: str = ""):
        super().__init__(f"{stack} is not deployed in {region or 'this region'}{detail}")
        self.stack, self.region = stack, region


def status(exc: BaseException) -> int | None:
    """The HTTP status of a refusal or a miss, else None (the handler maps the rest)."""
    if isinstance(exc, Forbidden):
        return 403
    if isinstance(exc, NotFound):
        return 404
    if isinstance(exc, ValueError):
        return 400
    return None

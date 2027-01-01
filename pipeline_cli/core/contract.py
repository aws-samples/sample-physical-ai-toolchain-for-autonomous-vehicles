"""The SSM contract /pai-auto/<component>/<key> (stacks/ssm_contract.py), read from SSM only (R18).

By name only, never by path. It holds IDs, names and ARNs, no secrets: never WithDecryption.
"""

from __future__ import annotations

from pipeline_cli.core import repo
from pipeline_cli.core.aws import Aws, code
from pipeline_cli.core.errors import NotFound

PREFIX = repo.constants().PREFIX
BATCH = 10  # names per GetParameters call (the API's limit)


class ContractError(NotFound):
    """A contract key that is not published in that region."""


def name(component: str, key: str) -> str:
    return f"{PREFIX}/{component}/{key}"


def find(aws: Aws, component: str, key: str, where: str = "gpu") -> str | None:
    """The value, or None when the key is not published. Any other error raises."""
    try:
        value = aws.client("ssm", where).get_parameter(Name=name(component, key))["Parameter"]["Value"]
    except Exception as e:
        if code(e) == "ParameterNotFound":
            return None
        raise
    return _value(value)


def find_all(aws: Aws, component: str, keys: list[str], where: str = "gpu") -> dict[str, str | None]:
    """find() for several keys of one component: {key: value or None}. Any error other than a missing name raises."""
    names = {name(component, k): k for k in keys}
    out: dict[str, str | None] = dict.fromkeys(names.values())
    ssm, todo = aws.client("ssm", where), list(names)
    for i in range(0, len(todo), BATCH):
        for p in ssm.get_parameters(Names=todo[i : i + BATCH]).get("Parameters", []):
            if p.get("Name") in names:
                out[names[p["Name"]]] = _value(p.get("Value"))
    return out


def _value(value: str | None) -> str | None:
    return value if value and value != "None" else None


def get(aws: Aws, component: str, key: str, where: str = "gpu") -> str:
    value = find(aws, component, key, where)
    if value is None:
        raise ContractError(f"{name(component, key)} is not set in {aws.region_of(where)} (is the stack deployed?)")
    return value

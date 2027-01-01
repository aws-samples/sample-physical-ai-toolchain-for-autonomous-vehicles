"""Commands the CLI prints for a person to run next, always in plan form: a hint never carries --yes (R14)."""

from __future__ import annotations

import shlex

from pipeline_cli.core import repo


def prog() -> str:
    """The CLI's name (pyproject.toml [project.scripts], R7)."""
    return repo.cli_name()


def cmd(words: str | list[str] | tuple[str, ...], *args: str, **opts) -> str:
    """`<prog> <words> [args] --opt value …`; True → --opt, False → --no-opt, a list repeats it, None drops it."""
    parts = [*(words.split() if isinstance(words, str) else words)]
    for name, value in opts.items():
        flag = "--" + name.lower().replace("_", "-")
        if value is None:
            continue
        if value is True or value is False:
            parts.append(flag if value else "--no-" + flag[2:])
        else:
            for v in value if isinstance(value, (list, tuple)) else (value,):
                parts += [flag, str(v)]
    parts += [str(a) for a in args]
    # An agent copies hints, and --yes is the operator's to type.
    if any(p == "--yes" or p.startswith("--yes=") for p in parts) or any(n.lower() == "yes" for n in opts):
        raise ValueError("a hint never carries --yes")
    return " ".join([prog(), *map(shlex.quote, parts)])

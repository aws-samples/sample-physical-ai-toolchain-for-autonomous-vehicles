#!/usr/bin/env python3
"""text_guard.py: the Cosmos text guardrail on a text before this repository stores it (docs/design/cosmos3.md D2).

The check is the text guardrail of cosmos-framework at PIN_COSMOS_FRAMEWORK_REF, used as provided: the runner of
presets.create_text_guardrail_runner (Blocklist, then Qwen3Guard-Gen-0.6B) and presets.run_text_guardrail(text,
runner) (TEXT_CHECK, the text_check of framework-interface.json). This repository makes the runner with
raise_on_error=True. Only an explicit True is pass; any other value is blocked, and an exception is error. A runner
that cannot be made gives error for every text. The caller stores a text only when its verdict is pass.
FAIL_LINES: the framework's log lines that this runner treats as a failed check. After one such line, no verdict is
pass: check gives every key error (exit 2).

Run it in the framework venv (text_guard.sh writes the launcher):

  text_guard.py check --texts texts.json --out verdicts.json [--offload 0|1] [--presets-module PATH]

check: texts.json is {key: text}, verdicts.json is {key: verdict}. Exit 2 when the runner cannot be made or a
FAIL_LINES line was logged (every key is error), 1 for an input file that is not an object of texts, else 0.
guardrail_pass.py --texts uses the same verdict rule.
The outputs and the prints hold keys and verdicts only, never a text. The framework's log (stdout and stderr), which
can name a checked text, goes where the caller sends it: a 0600 file on the host that it never uploads
(scripts/run_rollout_judge.sh).
--presets-module is for the tests: a file that replaces the framework's module.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys

PRESETS_MODULE = "cosmos_framework.auxiliary.guardrail.common.presets"
TEXT_CHECK = "run_text_guardrail"
PASS, BLOCKED, ERROR = "pass", "blocked", "error"
# The pinned framework's log lines that count as a failed check (Transfer: scripts/transfer_spec.py
# GUARDRAIL_FAILED_CHECK)
FAIL_LINES = (
    "Error reading file",
    "No content-safety models configured",
    "Unexpected error occurred when running Qwen3Guard guardrail",
)


class LogWatch:
    """A text stream that writes through to stream and notes a FAIL_LINES line in what goes through (state["failed"]).
    The framework's log sink takes sys.stdout at import, so main() puts these in place before the import."""

    def __init__(self, stream, state: dict | None = None):
        self._stream, self._tail = stream, ""
        self.state = {"failed": False} if state is None else state

    def write(self, s):
        text = self._tail + str(s)
        if any(line in text for line in FAIL_LINES):
            self.state["failed"] = True
        self._tail = text[-256:]  # a line that comes in two writes
        return self._stream.write(s)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def load_presets(path: str | None):
    if not path:
        return importlib.import_module(PRESETS_MODULE)
    spec = importlib.util.spec_from_file_location("guardrail_presets_stand_in", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_runner(presets, offload: bool):
    return presets.create_text_guardrail_runner(offload_model_to_cpu=offload, raise_on_error=True)


def check_texts(presets, text_check: str, texts: dict[str, str], offload: bool) -> tuple[dict[str, str], int]:
    """Returns ({key: pass | blocked | error}, exit code). Fail closed: only an explicit True is pass."""
    try:
        runner = make_runner(presets, offload)
        check = getattr(presets, text_check)
    except Exception as e:  # no runner: not checked, so nothing is generated or stored
        print(f"ERROR: cannot create the text guardrail runner: {type(e).__name__}", file=sys.stderr)
        return {k: ERROR for k in texts}, 2
    out = {}
    for key, text in texts.items():
        try:
            out[key] = PASS if check(text, runner) is True else BLOCKED
        except Exception as e:
            print(f"{key}: {type(e).__name__} in {text_check}", file=sys.stderr)
            out[key] = ERROR
        print(f"{key}: {out[key]}")
    return out, 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("--offload", choices=["0", "1"], default="0")
    p.add_argument("--presets-module", default="")
    p.add_argument("--texts", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    state = {"failed": False}  # a FAIL_LINES line in the framework's log (LogWatch goes in before the import)
    sys.stdout, sys.stderr = LogWatch(sys.stdout, state), LogWatch(sys.stderr, state)
    try:
        with open(a.texts, encoding="utf-8") as f:
            todo = json.load(f)
    except (OSError, ValueError) as e:
        print(f"ERROR: cannot read --texts ({type(e).__name__})", file=sys.stderr)
        return 1
    if not isinstance(todo, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in todo.items()):
        print("ERROR: --texts must be a JSON object of texts", file=sys.stderr)
        return 1
    try:
        presets = load_presets(a.presets_module)
    except Exception as e:
        print(f"ERROR: cannot import the guardrail presets: {type(e).__name__}", file=sys.stderr)
        result, rc = {k: ERROR for k in todo}, 2
    else:
        result, rc = check_texts(presets, TEXT_CHECK, todo, a.offload == "1")
    if state["failed"]:
        print("ERROR: a FAIL_LINES line in the framework's log: every key is error")
        result, rc = {k: ERROR for k in todo}, 2
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())

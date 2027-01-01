#!/usr/bin/env python3
"""Setup of anonymisation (-c anonymise=true, EgoBlur Gen2): the preflight check text and the setup steps.

The texts and steps live only here: bin/preflight.sh prints the lines and the UI's Checks page builds its fixes from
them. Standard library only and no AWS call: bin/preflight.sh passes the stack outputs and head-object results.

python3 -I bin/lib/anonymise_setup.py …
  gate [<cdk.json>]     on, off or invalid
  files | prefix        the files of the data lake's model folder | the folder
  preflight <deployed 0|1> <lake 1|0> <region> <present files,…> [<cdk.json>]
                        "<PASS|WARN|SKIP|FAIL|STEP>\t<text>" lines. STEP: a setup step.
  selftest              "<name>\t<sha256>\t<URL>" per self-test image
  context <sha256 of face.jit> <sha256 of lp.jit> [<cdk.json>]
                        the pai.toml lines. A sha256 that is not its override or pin: the fix on stderr, exit 1.
"""

from __future__ import annotations

import re
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# stacks/pins.py is standard library only, so runpy loads it without the CDK.
_PINS = runpy.run_path(str(ROOT / "stacks/pins.py"))
MODEL_SHA256: dict[str, str] = _PINS["ANON_MODEL_SHA256"]
SELFTEST_SHA256: dict[str, str] = _PINS["ANON_SELFTEST_SHA256"]
SELFTEST_REF: str = _PINS["ANON_SELFTEST_REF"]

PREFIX = "models/anonymise/egoblur-gen2/"  # same as stacks/ingest_stack.py ANON_MODEL_PREFIX (a test compares them)
MODELS = {"face.jit": "anonymiseFaceSha256", "lp.jit": "anonymiseLpSha256"}  # file -> its override (context key)
FILES = (*MODELS, *SELFTEST_SHA256)
SHA256_RE = re.compile(r"[0-9a-f]{64}")  # as stacks/context.py SHA256_RE
FORM = "https://www.projectaria.com/tools/egoblur/"
LICENCE = "https://www.projectaria.com/tools/egoblur/license/"
DEMO = f"https://raw.githubusercontent.com/facebookresearch/EgoBlur/{SELFTEST_REF}/gen2/demo_assets/"
DOC = "docs/components.md#face-and-licence-plate-anonymisation"


# The settings and the gate rules (as app.py ctx_bool) live only in bin/lib/checklist.py.
_CHECKLIST = runpy.run_path(str(ROOT / "bin/lib/checklist.py"))
context = _CHECKLIST["context"]
setting = _CHECKLIST["setting"]
GATE_LINE = setting("anonymise")  # [stages.anonymise] enabled = true
CLI = _CHECKLIST["CLI"]


def gate(ctx: dict) -> str:
    """on, off or invalid (unset: off)."""
    return _CHECKLIST["gate"](ctx, "anonymise")


def commands(region: str) -> list[str]:
    """The commands of the steps. <folder> holds face.jit and lp.jit."""
    return [
        f"{CLI} data anonymise-stage --dir <folder>",
        f"{CLI} data anonymise-upload --dir <folder> --src-region {region}",
        f"{CLI} preflight",
        f"{CLI} infra diff PhysicalAiAutoDataLake PhysicalAiAutoIngest --region {region}",
        f"{CLI} infra deploy PhysicalAiAutoDataLake PhysicalAiAutoIngest --region {region}",
        f"{CLI} smoke",
    ]


def next_line(region: str) -> str:
    """What anonymise-upload prints at its end: the commands of step 5, plans only."""
    return "next: " + ", then ".join(commands(region)[2:])


def steps(region: str) -> list[str]:
    """The setup steps as text, in the same order as commands()."""
    return [
        f"1. Open {FORM} and submit your email (you accept the EgoBlur Model License Agreement, the Apache-2.0 text: "
        f"{LICENCE}). The page then lists the download links: download the Gen 2 face model and the Gen 2 licence-plate "
        "model (about 400 MB each) into one folder and rename them face.jit and lp.jit",
        f"2. {CLI} data anonymise-stage --dir <folder>: fetches the two self-test images at the pinned commit, checks every file "
        "against the sha256 pinned in pins/pins.toml and prints the line for pai.toml. If the models differ "
        "from the pins it stops and says what to do",
        f"3. Set {GATE_LINE} in pai.toml",
        f"4. {CLI} data anonymise-upload --dir <folder> --src-region {region} (it prints the plan first): the four "
        f"files to {PREFIX} in the data lake",
        f"5. {CLI} preflight, then {CLI} infra diff and {CLI} infra deploy PhysicalAiAutoDataLake PhysicalAiAutoIngest (the "
        f"read denies are on the data lake) with the gates they already have, then {CLI} smoke",
        f"Details: {DOC}",
    ]


def preflight(deployed: bool, lake: bool, region: str, present: set[str], ctx: dict) -> list[tuple[str, str]]:
    """Preflight's anonymisation lines. deployed: PhysicalAiAutoIngest has the anonymisation queue. lake: it exists."""
    g, out, head = gate(ctx), [], []
    if g == "invalid":
        return [("FAIL", f"cdk.json: anonymise={ctx.get('anonymise')!r} is not true or false (synth fails)")]
    if g == "off" and not deployed:
        return [
            (
                "SKIP",
                "Anonymisation off: camera video reaches clips/ unblurred. To blur faces and licence plates, "
                f"set {GATE_LINE} in pai.toml with the EgoBlur Gen2 models ({DOC})",
            )
        ]
    if g == "off":
        # The pai.toml line is the whole fix: no setup steps
        head.append(
            (
                "WARN",
                f"PhysicalAiAutoIngest ({region}) has anonymisation but pai.toml does not set [stages.anonymise] "
                f"enabled: a deploy without it removes it; set {GATE_LINE} in pai.toml",
            )
        )
    # An override is optional (else the pin applies). As in app.py, a bad one stops the synth.
    bad = [
        k
        for k in MODELS.values()
        if ctx.get(k) is not None and not (isinstance(ctx[k], str) and SHA256_RE.fullmatch(ctx[k]))
    ]
    if g == "on" and bad:
        out.append(
            (
                "FAIL",
                f"pai.toml: {' and '.join(bad)} not 64 lowercase hex (the override of the pinned sha256 of "
                f"{' and '.join(f for f, k in MODELS.items() if k in bad)}; synth fails; leave it out to "
                "use the pin)",
            )
        )
    if not lake:
        out.append(
            (
                "WARN",
                f"PhysicalAiAutoIngest ({region}) not deployed: deploy PhysicalAiAutoDataLake and PhysicalAiAutoIngest first, then "
                f"upload the models to {PREFIX}",
            )
        )
    elif missing := [f for f in FILES if f not in present]:
        out.append(
            (
                "FAIL",
                f"{PREFIX} in the data lake ({region}) lacks {', '.join(missing)}: each upload's "
                "anonymisation fails without them",
            )
        )
    else:
        out.append(("PASS", f"{PREFIX}: the {len(FILES)} files are in the data lake ({region})"))
    if g == "on" and lake and not deployed:
        out.append(
            (
                "WARN",
                f"pai.toml turns anonymise on, PhysicalAiAutoIngest ({region}) runs without it: deploy "
                f"PhysicalAiAutoDataLake PhysicalAiAutoIngest ({CLI} infra diff first)",
            )
        )
    # The steps only when a model-side line warns or fails
    if any(level in ("FAIL", "WARN") for level, _ in out):
        out += [("STEP", s) for s in steps(region)]
    return head + out


def context_lines(face: str, lp: str, ctx: dict) -> tuple[list[str], list[str]]:
    """The lines for pai.toml, and the files that differ from their override, else their pin.

    A difference fails the job's start check."""
    have = {"face.jit": face, "lp.jit": lp}
    differ = [
        f"differs: {k}: the settings have {ctx[k]}, {f} is {have[f]}"
        for f, k in MODELS.items()
        if ctx.get(k) is not None and ctx[k] != have[f]
    ]
    new = {f: k for f, k in MODELS.items() if ctx.get(k) is None and have[f] != MODEL_SHA256[f]}
    if new:
        differ += [f"{f}: sha256 {have[f]}, not the pinned {MODEL_SHA256[f]} (pins/pins.toml)" for f in new]
        differ += [
            "Either the download is wrong (incomplete or another file): download it again from "
            f"{FORM}. Or Meta has published new files: then put these lines into pai.toml next to "
            f"{GATE_LINE} (they override the pins) and tell the repository to update ANON_FACE_SHA256 "
            "and ANON_LP_SHA256 in pins/pins.toml:"
        ]
        differ += [f"  {setting(k, have[f])}" for f, k in new.items()]
    return [GATE_LINE], differ


def main(argv: list[str]) -> int:
    try:
        return _main(argv)
    except ValueError as e:  # a wrong pai.toml: its one line
        print(e, file=sys.stderr)
        return 1


def _main(argv: list[str]) -> int:
    cmd, args = (argv[0], argv[1:]) if argv else ("", [])
    if cmd == "gate" and len(args) <= 1:
        print(gate(context(Path(args[0]) if args else None)))
        return 0
    if cmd == "files" and not args:
        print("\n".join(FILES))
        return 0
    if cmd == "prefix" and not args:
        print(PREFIX)
        return 0
    if cmd == "next" and len(args) == 1:
        print(next_line(args[0]))
        return 0
    if cmd == "preflight" and len(args) in (4, 5) and args[0] in ("0", "1") and args[1] in ("0", "1"):
        present = {x for x in args[3].split(",") if x in FILES}
        ctx = context(Path(args[4]) if len(args) == 5 else None)
        for level, msg in preflight(args[0] == "1", args[1] == "1", args[2], present, ctx):
            print(f"{level}\t{msg}")
        return 0
    if cmd == "selftest" and not args:
        for n, h in SELFTEST_SHA256.items():
            print(f"{n}\t{h}\t{DEMO}{n}")
        return 0
    if cmd == "context" and len(args) in (2, 3) and all(SHA256_RE.fullmatch(a) for a in args[:2]):
        lines, differ = context_lines(args[0], args[1], context(Path(args[2]) if len(args) == 3 else None))
        for d in differ:
            print(d, file=sys.stderr)
        if differ:
            return 1
        print("\n".join(lines))
        return 0
    print(
        "usage: anonymise_setup.py gate [<cdk.json>] | files | prefix | next <region> | selftest | context <face sha256> <lp sha256> "
        "[<cdk.json>] | preflight <deployed 0|1> <lake 0|1> <region> <present,…> [<cdk.json>]",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

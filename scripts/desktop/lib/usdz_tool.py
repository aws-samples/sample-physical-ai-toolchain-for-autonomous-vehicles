#!/usr/bin/env python3
"""usdz_tool.py: a small CLI that inspects a USDZ (a NuRec last.usdz and others). pai-usdz runs it in the usd-core venv.

  info    <file>            root layer, defaultPrim, upAxis, metersPerUnit, prim count (per type), time range
  ls      <file>            the files in the package (name, size). Works without pxr (reads it as a zip)
  tree    <file> [depth]    the prim tree (default 3 levels)
  check   <file>            UsdUtils.ComplianceChecker (errors, warnings; NuRec's own prims can give warnings)
  cat     <file> [layer]    print a layer as usda text (default = the root layer)
  extract <file> <dir>      unpack the package into <dir> (refuses .. and absolute paths)
Read-only: it writes nothing, except the files that extract unpacks.
"""

from __future__ import annotations

import collections
import os
import sys
import zipfile


def _stage(path: str):
    from pxr import Usd  # usd-core (pai-install usd)

    stage = Usd.Stage.Open(path)
    if stage is None:
        sys.exit(f"cannot open {path}")
    return stage


def cmd_ls(path: str) -> None:
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            print(f"{i.file_size:>12}  {i.filename}")


def cmd_info(path: str) -> None:
    from pxr import UsdGeom

    stage = _stage(path)
    root = stage.GetRootLayer()
    print(f"root layer:     {root.identifier}")
    dp = stage.GetDefaultPrim()
    print(f"defaultPrim:    {dp.GetPath() if dp else '(none)'}")
    print(f"upAxis:         {UsdGeom.GetStageUpAxis(stage)}")
    print(f"metersPerUnit:  {UsdGeom.GetStageMetersPerUnit(stage)}")
    if stage.HasAuthoredTimeCodeRange():
        print(
            f"time codes:     {stage.GetStartTimeCode()} .. {stage.GetEndTimeCode()} "
            f"@ {stage.GetTimeCodesPerSecond()} /s"
        )
    types = collections.Counter(str(p.GetTypeName()) or "(untyped)" for p in stage.Traverse())
    print(f"prims:          {sum(types.values())}")
    for t, n in types.most_common():
        print(f"  {n:>8}  {t}")
    print(f"layers:         {len(stage.GetUsedLayers())}")


def cmd_tree(path: str, depth: str = "3") -> None:
    stage = _stage(path)
    limit = int(depth)
    for p in stage.Traverse():
        d = p.GetPath().pathElementCount
        if d <= limit:
            print(f"{'  ' * (d - 1)}{p.GetName()}  [{p.GetTypeName() or '-'}]")


def cmd_check(path: str) -> None:
    from pxr import UsdUtils

    c = UsdUtils.ComplianceChecker(
        arkit=False, skipARKitRootLayerCheck=False, rootPackageOnly=False, skipVariants=False, verbose=False
    )
    c.CheckCompliance(path)
    errors, warnings, failed = c.GetErrors(), c.GetWarnings(), c.GetFailedChecks()
    for kind, items in (("ERROR", errors), ("FAILED", failed), ("WARNING", warnings)):
        for m in items:
            print(f"{kind}: {m}")
    print(f"{len(errors)} error(s), {len(failed)} failed check(s), {len(warnings)} warning(s)")
    sys.exit(1 if errors or failed else 0)


def cmd_cat(path: str, layer: str | None = None) -> None:
    from pxr import Sdf

    ident = path if layer is None else f"{path}[{layer}]"  # a layer in the package (a name from pai-usdz ls)
    lay = Sdf.Layer.FindOrOpen(ident)
    if lay is None:
        sys.exit(f"cannot open layer {ident}")
    sys.stdout.write(lay.ExportToString())


# A runner role can write the USDZ, so extract must not fill the desktop volume. Limits, not measured sizes.
MAX_MEMBERS = 10_000
MAX_MEMBER_BYTES = 8 << 30
MAX_TOTAL_BYTES = 16 << 30


def cmd_extract(path: str, dest: str) -> None:
    dest = os.path.realpath(dest)
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        if len(infos) > MAX_MEMBERS:
            sys.exit(f"refusing to extract {len(infos)} members (max {MAX_MEMBERS})")
        targets = []
        for i in infos:
            target = os.path.realpath(os.path.join(dest, i.filename))
            if os.path.isabs(i.filename) or not target.startswith(dest + os.sep):
                sys.exit(f"refusing to extract {i.filename!r} outside {dest}")
            if i.file_size > MAX_MEMBER_BYTES:
                sys.exit(f"refusing to extract {i.filename!r}: {i.file_size} bytes (max {MAX_MEMBER_BYTES})")
            targets.append(target)
        if sum(i.file_size for i in infos) > MAX_TOTAL_BYTES:
            sys.exit(f"refusing to extract more than {MAX_TOTAL_BYTES} bytes in total")
        total = 0
        for i, target in zip(infos, targets):
            if i.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            # The caps apply to the bytes written too, not only to the sizes in the zip index.
            n = 0
            with z.open(i) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 20):
                    n += len(chunk)
                    total += len(chunk)
                    if n > MAX_MEMBER_BYTES or total > MAX_TOTAL_BYTES:
                        sys.exit(f"stopped: {i.filename!r} expands beyond the extract limits")
                    dst.write(chunk)
    print(f"extracted to {dest}")


COMMANDS = {
    "info": cmd_info,
    "ls": cmd_ls,
    "tree": cmd_tree,
    "check": cmd_check,
    "cat": cmd_cat,
    "extract": cmd_extract,
}


def main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[0] not in COMMANDS:
        sys.exit(__doc__.split("Read-only")[0].rstrip())
    COMMANDS[argv[0]](*argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])

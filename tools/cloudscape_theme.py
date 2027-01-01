#!/usr/bin/env python3
"""The Cloudscape theme files of the pipeline UI (bin/pipeline-ui/), from the npm tarballs that pins/ci.toml pins.

themes/cloudscape.css maps the UI's theme variables to Cloudscape design tokens as var(--cs-<token>). This tool
writes the values of those tokens, and only those, to themes/cloudscape-tokens.css, from index-visual-refresh.json of
@cloudscape-design/design-tokens (the token names are stable; the CSS variable names of Cloudscape's own CSS carry a
hash that changes between releases, so the UI never uses them). It also writes the Open Sans faces that
themes/cloudscape.css loads (fonts/open-sans-<weight>-normal.woff2), from the data: URLs of the @font-face rules of
@cloudscape-design/global-styles (the UI's CSP loads fonts from 'self' only), and the licence file of the design
tokens (Apache-2.0). The fonts are not under the package's licence: their own name table names SIL OFL 1.1 (the
banner of fonts.css still says Apache-2.0), so fonts/LICENSE-open-sans.txt is the OFL text, not written here. After
a pin move, check the fonts' copyright and licence URL again (THIRD_PARTY_LICENSES.md).

Each tarball is checked against its sha256 before it is read, and only the named members are read (nothing is
extracted to disk). Standard library only.

usage: python3 tools/cloudscape_theme.py           write the files (from the repository root; needs the network)
       python3 tools/cloudscape_theme.py --check   offline: the written files match the pins and cloudscape.css
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import sys
import tarfile
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UI = ROOT / "bin/pipeline-ui"
MAPPING = UI / "themes/cloudscape.css"
TOKENS_CSS = UI / "themes/cloudscape-tokens.css"
TOKENS_LICENSE = UI / "themes/LICENSE-cloudscape.txt"
WEIGHTS = (300, 400, 700)  # the Open Sans faces that cloudscape.css declares (light numbers, text, strong)
PACKAGES = {
    "tokens": ("@cloudscape-design/design-tokens", "CLOUDSCAPE_DESIGN_TOKENS"),
    "styles": ("@cloudscape-design/global-styles", "CLOUDSCAPE_GLOBAL_STYLES"),
}
# Where the contexts of the token file apply: the masthead takes Cloudscape's top navigation (dark in both modes), and
# what opens from it (the menu, popovers) takes the page's values again
CONTEXTS = {"top-navigation": ".ctx-bar"}
DEFAULT = ".ctx-default"
# The dark values: forced (data-mode dark) or from the system (data-mode auto); screen only, so a print stays light
DARK = (
    ("@media screen", ':root[data-mode="dark"]'),
    ("@media screen and (prefers-color-scheme: dark)", ':root[data-mode="auto"]'),
)
_USE = re.compile(r"var\(--cs-([a-z0-9-]+)")
_HEADER = re.compile(r"design-tokens (\S+) ")


def font_path(weight: int) -> Path:
    return UI / f"fonts/open-sans-{weight}-normal.woff2"


def pins(root: Path = ROOT) -> dict[str, tuple[str, str, str]]:
    """key -> (npm package, version, sha256 of the tarball) from pins/ci.toml."""
    tool = tomllib.loads((root / "pins/ci.toml").read_text())["tool"]
    return {k: (pkg, tool[f"{name}_VERSION"], tool[f"{name}_SHA256"]) for k, (pkg, name) in PACKAGES.items()}


def fetch(pkg: str, version: str, sha256: str, opener=urllib.request.urlopen) -> bytes:
    """The npm tarball of pkg@version, refused unless its sha256 is the pinned one."""
    url = f"https://registry.npmjs.org/{pkg}/-/{pkg.rsplit('/', 1)[-1]}-{version}.tgz"
    with opener(url, timeout=60) as r:
        data = r.read()
    if (got := hashlib.sha256(data).hexdigest()) != sha256:
        raise RuntimeError(f"{url}: sha256 {got}, not the pinned {sha256}")
    return data


def member(tgz: bytes, name: str) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(tgz), mode="r:gz") as tar:
        f = tar.extractfile(f"package/{name}")
        if f is None:
            raise RuntimeError(f"package/{name} is not a file in the tarball")
        return f.read()


def used(mapping_css: str) -> list[str]:
    """The token names that the mapping reads (var(--cs-<name>)), sorted."""
    return sorted(set(_USE.findall(mapping_css)))


def _base(v):
    return v if isinstance(v, str) else v.get("light", v.get("comfortable", v.get("default")))


def _block(selector: str, values: dict[str, str], indent: str = "") -> list[str]:
    return [f"{indent}{selector} {{", *(f"{indent}  --cs-{k}: {v};" for k, v in values.items()), f"{indent}}}"]


def render(data: dict, names: list[str], version: str) -> str:
    """themes/cloudscape-tokens.css: the light (and comfortable, motion on) values on :root and .ctx-default, the dark
    values for data-mode dark and for data-mode auto on a dark system (screen only, so a print stays light), the
    contexts on their selectors. A name that the token file lacks raises KeyError."""
    tokens = data["tokens"]
    vals = {n: tokens[n]["$value"] for n in names}
    dark = {n: v["dark"] for n, v in vals.items() if isinstance(v, dict) and "dark" in v}
    out = [
        f"/* GENERATED by tools/cloudscape_theme.py from @cloudscape-design/design-tokens {version} "
        "(index-visual-refresh.json;\n   Apache-2.0, LICENSE-cloudscape.txt). Do not edit: change the pin in "
        "pins/ci.toml or the var(--cs-...) names in\n   cloudscape.css and run the tool again */",
        *_block(f":root, {DEFAULT}", {n: _base(v) for n, v in vals.items()}),
    ]
    ctx = {
        sel: {n: data["contexts"][c]["tokens"][n]["$value"] for n in names if n in data["contexts"][c]["tokens"]}
        for c, sel in CONTEXTS.items()
    }
    for sel, cv in ctx.items():
        out += _block(sel, {n: _base(v) for n, v in cv.items()})  # all of them: inherited values would be the page's
    for media, root in DARK:
        out += [f"{media} {{", *_block(f"{root}, {root} {DEFAULT}", dark, "  ")]
        for sel, cv in ctx.items():
            cdark = {n: v["dark"] for n, v in cv.items() if isinstance(v, dict) and v.get("dark") != v.get("light")}
            if cdark:
                out += _block(f"{root} {sel}", cdark, "  ")
        out.append("}")
    motion = {n: v["disabled"] for n, v in vals.items() if isinstance(v, dict) and "disabled" in v}
    if motion:
        out += ["@media (prefers-reduced-motion: reduce) {", *_block(f":root, {DEFAULT}", motion, "  "), "}"]
    return "\n".join(out) + "\n"


def faces(fonts_css: str) -> dict[int, bytes]:
    """weight -> woff2 of each normal Open Sans face in WEIGHTS, from the data: URLs of the @font-face rules."""
    out = {}
    for body in re.findall(r"@font-face\s*\{(.*?)\}", fonts_css, re.S):
        w, style = re.search(r"font-weight:\s*(\d+)", body), re.search(r"font-style:\s*(\w+)", body)
        src = re.search(r"url\(['\"]?data:font/woff2;base64,([A-Za-z0-9+/=]+)", body)
        if w and style and src and style[1] == "normal" and int(w[1]) in WEIGHTS and "Open Sans" in body:
            out[int(w[1])] = base64.b64decode(src[1], validate=True)
    if missing := set(WEIGHTS) - set(out):
        raise RuntimeError(f"global-styles has no normal Open Sans face of weight {sorted(missing)}")
    return out


def check(root: Path = ROOT) -> list[str]:
    """Offline findings (empty: none): the token file names the pinned version and has every --cs- name that the
    mapping reads, and the fonts exist."""
    ui = root / "bin/pipeline-ui"
    text = (ui / "themes/cloudscape-tokens.css").read_text()
    out = []
    version = pins(root)["tokens"][1]
    if (m := _HEADER.search(text)) is None or m[1] != version:
        out.append(f"themes/cloudscape-tokens.css is not from design-tokens {version}: run tools/cloudscape_theme.py")
    have = set(re.findall(r"--cs-([a-z0-9-]+):", text))
    out += [
        f"themes/cloudscape.css reads --cs-{n}, which themes/cloudscape-tokens.css lacks: run the tool"
        for n in used((ui / "themes/cloudscape.css").read_text())
        if n not in have
    ]
    out += [
        f"{p.relative_to(ui)} is missing: run the tool"
        for p in (ui / f"fonts/open-sans-{w}-normal.woff2" for w in WEIGHTS)
        if not p.is_file()
    ]
    return out


def main(argv: list[str]) -> int:
    if argv[1:] == ["--check"]:
        problems = check()
        print("\n".join(problems) or "the Cloudscape theme files match the pins")
        return 1 if problems else 0
    if argv[1:]:
        print(__doc__.rsplit("usage:", 1)[1].strip(), file=sys.stderr)
        return 2
    p = pins()
    tokens, styles = (fetch(*p[k]) for k in ("tokens", "styles"))
    data = json.loads(member(tokens, "index-visual-refresh.json"))
    TOKENS_CSS.write_text(render(data, used(MAPPING.read_text()), p["tokens"][1]))
    for weight, woff2 in faces(member(styles, "fonts.css").decode()).items():
        font_path(weight).write_bytes(woff2)
    TOKENS_LICENSE.write_bytes(
        f"{p['tokens'][0]} {p['tokens'][1]} (npm)\n\n".encode()
        + member(tokens, "NOTICE").rstrip()
        + b"\n\n"
        + member(tokens, "LICENSE")
    )
    print(
        f"wrote {TOKENS_CSS.relative_to(ROOT)}, the Open Sans faces {', '.join(map(str, WEIGHTS))} and the tokens' "
        "licence; then update SHA256SUMS (pins/pins.toml PIPELINE_UI_SHA256SUMS), check the fonts' licence "
        "(THIRD_PARTY_LICENSES.md) and review git diff bin/pipeline-ui"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

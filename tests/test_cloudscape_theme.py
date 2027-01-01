"""The Cloudscape theme of the pipeline UI (tools/cloudscape_theme.py)."""

import hashlib
import io

import pytest
from helpers import ROOT, load_module

theme = load_module("cloudscape_theme", ROOT / "tools/cloudscape_theme.py")

DATA = {
    "tokens": {
        "color-a": {"$value": {"light": "#fff", "dark": "#000"}},
        "space-b": {"$value": {"comfortable": "16px", "compact": "12px"}},
        "font-c": {"$value": "Sans"},
    },
    "contexts": {
        "top-navigation": {
            "tokens": {"color-a": {"$value": {"light": "#111", "dark": "#111"}}, "font-c": {"$value": "Sans"}}
        }
    },
}


def test_the_committed_theme_files_match_the_pins_and_the_mapping():
    assert theme.check(ROOT) == []
    assert all(len(sha) == 64 for _, _, sha in theme.pins(ROOT).values()), "each tarball is pinned by its sha256"


def test_render_puts_light_dark_and_context_values_on_their_selectors():
    css = theme.render(DATA, ["color-a", "font-c", "space-b"], "9.9.9")
    root = css[css.index(":root, .ctx-default {") :].split("}")[0]
    assert "--cs-color-a: #fff;" in root and "--cs-space-b: 16px;" in root
    assert ".ctx-bar {\n  --cs-color-a: #111;\n  --cs-font-c: Sans;\n}" in css
    for media, sel in theme.DARK:
        block = css[css.index(f"{media} {{") :]
        assert block.index(f"  {sel}, {sel} .ctx-default {{\n    --cs-color-a: #000;\n  }}") < block.index("\n}")
    with pytest.raises(KeyError):
        theme.render(DATA, ["color-missing"], "9.9.9")


def test_a_tarball_with_another_sha256_is_refused():
    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    urls = []

    def opener(url, timeout):
        urls.append(url)
        return Resp(b"tgz")

    good = hashlib.sha256(b"tgz").hexdigest()
    assert theme.fetch("@scope/pkg", "1.2.3", good, opener=opener) == b"tgz"
    assert urls == ["https://registry.npmjs.org/@scope/pkg/-/pkg-1.2.3.tgz"]
    with pytest.raises(RuntimeError, match="not the pinned"):
        theme.fetch("@scope/pkg", "1.2.3", "0" * 64, opener=opener)

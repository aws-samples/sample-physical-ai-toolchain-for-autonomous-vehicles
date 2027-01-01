"""The diagrams (the Mermaid blocks of MERMAID_DOCS, every page of docs/diagrams/architecture.drawio) match the code."""

from __future__ import annotations

import html
import re

import defusedxml.ElementTree as ET
import pytest

import cfn

MERMAID_DOCS = [
    "docs/overview.md",
    "docs/components.md",
    "docs/flywheel-ops.md",
]
DRAWIO = "docs/diagrams/architecture.drawio"
# app.py's IDs are PhysicalAiAuto<Name>. A name without Auto matches too, so that an old name fails as unknown.
# "PhysicalAiAuto* stacks" and "PhysicalAI-AV" do not match
STACK_NAME = re.compile(r"(?<![A-Za-z0-9])(?:Pipeline|PhysicalAi)[A-Z][A-Za-z0-9]*(?![A-Za-z0-9*])")
MERMAID_BLOCK = re.compile(r"^```mermaid\n(.*?)^```", re.M | re.S)
# A run folder is runs/stage=<stage>/ (stacks/layout.py RUN_DIRS), runs/* a pattern. runs/desktop/ holds the
# desktop's label sets (stacks/desktop_stack.py LABELS_WRITE_PREFIX)
OLD_RUN_KEY = re.compile(r"runs/(?!stage=|\*|desktop/)[^\s\"'`)<]*")
# docs/AGENTS.md exports page N of the drawio with --page-index N
PAGE_IDS = ["arch", "lake", "gpu", "overview", "loop", "simple"]
# NVIDIA's family names, no model ID or version name (docs/writing-style.md)
NVIDIA_OLD_NAME = re.compile(
    r"Cosmos Transfer|Cosmos-Reason|Cosmos Reasoner|Cosmos-Embed1|NCore V4|Alpamayo 1\.5|Cosmos3-Nano"
)
# A name on a page and its full name; "NVIDIA AlpaGym, Alpamayo" gives the full name of both
NVIDIA_FULL_NAME = {
    "NuRec": "Omniverse NuRec",
    **{n: n for n in ("AlpaSim", "Alpamayo", "AlpaGym", "NCore", "PhysicalAI-AV", "OmniDreams")},
}


def diagram_text(path: str) -> str:
    text = (cfn.REPO_ROOT / path).read_text(encoding="utf-8")
    if path == DRAWIO:
        return text  # stored uncompressed, so the labels are plain text
    blocks = MERMAID_BLOCK.findall(text)
    assert blocks, f"{path}: no mermaid block"
    return "\n".join(blocks)


def drawio_pages() -> list:
    return ET.parse(cfn.REPO_ROOT / DRAWIO, forbid_dtd=True).getroot().findall("diagram")  # draw.io has no DTD


def drawio_page_text(page) -> str:
    """A drawio page's labels as plain text, in one line."""
    labels = (re.sub(r"<[^>]+>", " ", c.get("value") or "") for c in page.iter("mxCell"))
    return re.sub(r"\s+", " ", html.unescape(" ".join(labels)))


def diagram_labels(path: str) -> str:
    """The Mermaid blocks, or the labels of every drawio page."""
    if path != DRAWIO:
        return diagram_text(path)
    return "\n".join(c.get("value") or "" for page in drawio_pages() for c in page.iter("mxCell"))


@pytest.mark.parametrize("path", MERMAID_DOCS + [DRAWIO])
def test_each_diagram_names_the_stacks_settings_and_run_folders_of_the_code(full_asm, path):
    names = set(STACK_NAME.findall(diagram_text(path)))
    assert names, f"{path}: no stack name in its diagrams"
    unknown = sorted(names - set(full_asm.templates))
    assert not unknown, f"{path} names stacks that app.py does not define: {unknown}"
    labels = diagram_labels(path)
    assert "cdk.json" not in labels, f"{path}: a diagram names cdk.json; name the pai.toml section (ADR-009)"
    old = sorted(set(OLD_RUN_KEY.findall(labels)))
    assert not old, f"{path}: run folders without stage= (write runs/stage=<stage>/): {old}"


def test_drawio_page_1_names_every_stack(full_asm):
    """Page 1 (id arch) is the as-deployed diagram (docs/AGENTS.md)."""
    page1 = next((d for d in drawio_pages() if d.get("id") == "arch"), None)
    assert page1 is not None, f"{DRAWIO} has no page with the id arch"
    names = set(STACK_NAME.findall(" ".join(c.get("value") or "" for c in page1.iter("mxCell"))))
    missing = sorted(set(full_asm.templates) - names)
    assert not missing, f"{DRAWIO} page 1 does not name these stacks of app.py: {missing}"


def test_drawio_region_pages_name_the_stacks_of_their_region(full_asm):
    """The data lake's stacks are bin/lib/stacks.sh PAI_DATA_LAKE_STACKS."""
    pages = {d.get("id"): " ".join(c.get("value") or "" for c in d.iter("mxCell")) for d in drawio_pages()}
    expected = {"lake": cfn.LAKE_STACKS | cfn.NETWORK_STACKS, "gpu": set(full_asm.templates) - cfn.LAKE_STACKS}
    for page, stacks in expected.items():
        assert page in pages, f"{DRAWIO} has no page with the id {page}"
        missing = sorted(stacks - set(STACK_NAME.findall(pages[page])))
        assert not missing, f"{DRAWIO} page {page} does not name these stacks of its region: {missing}"


def test_drawio_pages_are_stored_uncompressed():
    """File > Properties > Compressed stays off, so that the tests and a diff read each page's labels."""
    pages = drawio_pages()
    assert pages, f"{DRAWIO}: no page"
    compressed = [d.get("name") for d in pages if d.find("mxGraphModel") is None]
    assert not compressed, f"{DRAWIO}: compressed pages {compressed}"


def test_drawio_pages_keep_the_order_of_the_png_exports():
    """Each PNG export takes its page by index (docs/AGENTS.md), so a moved page changes the wrong PNG."""
    assert [d.get("id") for d in drawio_pages()] == PAGE_IDS


def test_drawio_labels_use_nvidia_names():
    """A page that names an NVIDIA product also gives its full name (docs/writing-style.md)."""
    for page in drawio_pages():
        pid, text = page.get("id"), drawio_page_text(page)
        old = sorted(set(NVIDIA_OLD_NAME.findall(text)))
        assert not old, f"{DRAWIO} page {pid} names {old}: write the family name"
        for name, full in NVIDIA_FULL_NAME.items():
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", text):
                with_nvidia = rf"NVIDIA (?:[A-Za-z0-9 .-]{{1,30}}, )*{re.escape(full)}(?![A-Za-z0-9])"
                assert re.search(with_nvidia, text), f"{DRAWIO} page {pid} names {name} but not NVIDIA {full}"

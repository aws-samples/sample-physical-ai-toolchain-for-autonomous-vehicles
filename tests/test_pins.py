"""Tests of pins/ and its loader stacks/pins.py. The desktop's part is in tests/test_desktop_tools.py.
(docs/design/pins.md D1, D2, D8)
"""

import json
import re
import subprocess
from pathlib import Path

import pytest

from helpers import checkout_files, run_python, tracked_files
from pipeline_cli.lib import pins as lib
from runners import RUNNERS
from sfn_fakes import FakeEc2, FakeS3, use, validate
from stacks import layout as L
from stacks import pins
from stacks.sfn_runner import stages as S

ROOT = Path(__file__).resolve().parent.parent

# A runner's scheduled shutdown on a code line, not the stop of a failure branch (`… shutdown -h +2; exit 1; }`)
BILLING_GUARD = re.compile(
    r"^(?!.*(?:shutdown -h|guard_shutdown) \+\S+;\s*exit\b)[^#\n]*\b(?:shutdown -h|guard_shutdown) \+", re.M
)
PINS_ENV_LOAD = re.compile(r"^[^#\n]*\baws s3 cp [^\n]*pins\.env", re.M)
# A release-tag pin -> the pin of the commit that the tag must be at
RELEASE_TAGS = {"CURATOR_REF": "CURATOR_COMMIT", "CVAT_VERSION": "CVAT_COMMIT"}


def test_every_pin_parses_with_one_name_and_its_source_line():
    recs = pins.records()
    names = [r.name for r in recs]
    assert len(names) == len(set(names))
    assert {r.kind for r in recs} <= set(lib.KINDS)  # the kinds of `pai pins list --kind`
    values = {r.name: r.value for r in recs}
    for r in recs:
        path, line = r.source.rsplit(":", 1)
        assert r.value and (ROOT / path).is_file() and int(line) >= 1, r
        assert r.ecosystem in (None, "docker", "pip", "npm"), r
        if r.kind in ("git", "hf"):  # a commit, not a branch or tag; a release tag has the pin of its commit
            assert re.fullmatch(r"[0-9a-f]{40}", values[RELEASE_TAGS.get(r.name, r.name)]), r
    # every pins/ file is read
    assert pins.cache_manifest()["models"] and pins.compose_pins()["cvat"]["images"]
    sources = {r.source.rsplit(":", 1)[0] for r in recs} | {"pins/cache.json", "pins/compose.json"}
    for p in checkout_files(ROOT / "pins"):
        rel = p.relative_to(ROOT).as_posix()
        assert rel in sources or (p.name == ".python-version" and (p.parent / "requirements.txt").is_file()), rel


def test_pins_env_sources_in_bash_to_the_same_values(tmp_path):
    text = pins.env_file()
    f = tmp_path / "pins.env"
    f.write_text(text)
    assert text.splitlines()[-1] == "PIN__END=1"
    out = subprocess.run(
        ["bash", "-c", 'set -a; . "$1"; set +a; env', "_", str(f)],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin"},
    ).stdout
    got = dict(line.split("=", 1) for line in out.splitlines() if line.startswith("PIN_"))
    want = {**pins.env(), "PIN_SOURCE_SHA256": pins.source_sha256(), "PIN__END": "1"}
    assert got == want


# --- D8 test 4: one pins.env reaches the runners, the two named-key roles and Validate ----------------------------------
def _staged(asm, stack: str, cid: str, name: str) -> list[str]:
    """The text of `name` in the assets of the BucketDeployment `cid`."""
    (dep,) = [r for lid, r in asm.resources(stack, "Custom::CDKBucketDeployment").items() if lid.startswith(cid)]
    files = [asm.outdir / f"asset.{k.removesuffix('.zip')}" / name for k in dep["Properties"]["SourceObjectKeys"]]
    return [f.read_text() for f in files if f.is_file()]


def _reads(asm, stack: str, role: str) -> str:
    """The resources of the role's s3:GetObject statements, as one JSON text."""
    out = []
    for _, pol in asm.resources(stack, "AWS::IAM::Policy").items():
        if any(r.get("Ref", "").startswith(role) for r in pol["Properties"]["Roles"]):
            out += [
                s["Resource"]
                for s in pol["Properties"]["PolicyDocument"]["Statement"]
                if any(
                    a.startswith("s3:GetObject")
                    for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])
                )
            ]
    return json.dumps(out)


def test_one_pins_env_reaches_the_runners_the_roles_and_validate(full_asm, sfn_env):
    text = pins.env_file()
    for stack, cid in (
        ("PhysicalAiAutoBase", "Scripts"),
        ("PhysicalAiAutoIngest", "PipelineCode"),
        ("PhysicalAiAutoSearch", "SearchScripts"),
    ):
        assert _staged(full_asm, stack, cid, "pins.env") == [text], stack
    for stack, role in (
        ("PhysicalAiAutoCacheFill", "CacheFillRole"),
        ("PhysicalAiAutoAnnotation", "AnnotationInstanceRole"),
    ):
        assert "/scripts/pins.env" in _reads(full_asm, stack, role), role
    use(FakeEc2(), FakeS3(pins_env=False))
    with pytest.raises(S.InvalidInput, match=r"no code/scripts/pins\.env in s3://.*\(deploy PhysicalAiAutoBase\)"):
        validate("nurec", "ec2", {})


def test_the_ingest_deploy_puts_each_release_index_beside_its_pins_env(full_asm):
    """The index is pinned by its sha256, and no file of the job's own folder shadows the render."""
    import hashlib

    import cfn

    render = pins.DATASET_INDEXES["argoverse2.json"]()
    assert _staged(full_asm, "PhysicalAiAutoIngest", "PipelineCode", "argoverse2.json") == [render]
    tmpl = full_asm.templates["PhysicalAiAutoIngest"]
    jd = next(
        r
        for lid, r in tmpl["Resources"].items()
        if r["Type"] == "AWS::Batch::JobDefinition" and lid.startswith("DatasetImportJobDef")
    )
    command = cfn.render(jd["Properties"]["ContainerProperties"]["Command"]).replace('\\"', '"')
    assert "'pipeline/ingest/argoverse2.json','/tmp/argoverse2.json'" in command
    assert hashlib.sha256(render.encode()).hexdigest() == pins.value("ARGOVERSE2_INDEX_SHA256")
    assert not (ROOT / "containers/dataset_import/argoverse2.json").exists()


def test_runners_load_pins_env_after_their_billing_guard():
    """So a missing or incomplete pins.env stops the instance on that guard (D3)."""
    checked = set()
    for p in tracked_files():
        if not p.startswith(("scripts/", "containers/")) or not p.endswith(".sh"):
            continue
        text = (ROOT / p).read_text()
        load, guard = PINS_ENV_LOAD.search(text), BILLING_GUARD.search(text)
        if not load or not guard:
            continue
        checked.add(p)
        assert guard.start() < load.start(), f"{p}: pins.env is loaded before the runner's billing guard"
    # every runner that loads pins.env (tests/runners.py) is checked
    loads = {p for p, row in RUNNERS.items() if row["pins_env"]}
    assert loads <= checked, sorted(loads - checked)


def test_the_main_renders_the_lake_list_apart_from_the_gpu_list(tmp_path):
    """stacks/pins.py runs with -I from another folder (layout.py loads by path)."""

    def main(key):
        r = run_python("-I", ROOT / "stacks/pins.py", key, cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        return r.stdout

    text = main("lake_cache_manifest.json")
    assert text == pins.LAKE_GENERATED["lake_cache_manifest.json"]()
    rev = pins.value("GUARDRAIL1_REV")
    m = json.loads(text)["models"]["cosmos_guardrail1_lists"]
    assert (m["repo_id"], m["revision"], m["include"]) == ("nvidia/Cosmos-Guardrail1", rev, ["blocklist/*"])
    assert m["key"] == L.key_for("model_rev", family="nvidia", model="cosmos-guardrail1", rev=rev, path="blocklist.tar")
    assert m["key"] == f"models/family=nvidia/model=cosmos-guardrail1/rev={rev}/blocklist.tar"
    assert m["marker"] == L.key_for("fill_marker", "datalake", name="cosmos_guardrail1_lists", rev=rev)
    assert "lake" not in json.loads(main("cache_manifest.json"))
    assert main("hf_gated.json") == pins.GENERATED["hf_gated.json"]()
    assert set(pins.BESIDE["pipeline/ingest/pins.env"]) <= set(pins.LAKE_GENERATED)
    assert "lake_cache_manifest.json" not in pins.GENERATED


def test_the_repository_writes_every_pin_once_in_pins():
    """`pai pins check` on the repository (D8 rules 2 and 3)."""
    assert lib.check(ROOT) == []

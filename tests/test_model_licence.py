"""The licence of a model made from Alpamayo weights (scripts/lineage/model_licence.py) and the runners that ship it.
Offline, with a made-up snapshot."""

from __future__ import annotations

import hashlib
import json
import re

import pytest

from helpers import ROOT, code_only, load_module
from stacks import layout, pins

ML = load_module("model_licence", ROOT / "scripts/lineage/model_licence.py")
RM = load_module("run_manifest", ROOT / "scripts/lineage/run_manifest.py")
REV = "a" * 40
RUN = layout.new_run_id(ms=1_800_000_000_000, rnd=1)
LICENSE = b"OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)\n\nThe text of the licence.\n"
PIN = ML.LICENCES["openmdw-1.1"][1]
CARD = """---
license: openmdw-1.1
---
# A model

This model was developed by NVIDIA.

## License

**Model weights:** OpenMDW-1.1.

**Source code:** Apache License 2.0.

### Notices

Copyright of the made-up model.

## Use

This model is for tests only.
"""
OWN = f"s3://b/ncore/source=own/drive_id=drive-a/run_id={RUN}/recipe/sft01/"
INPUTS = [
    "hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec",
    OWN,
    OWN.replace("drive-a", "drive-b"),
    f"s3://b/runs/stage=alpagym/dt=2027-01-01/run_id={RUN}/driver/",
    # an NVIDIA scene under the key of another source: PhysicalAI-AV data
    "s3://b/clips/source=own/drive_id=drive-c/clipgt-01234567-89ab-cdef-0123-456789abcdef/",
]


@pytest.fixture(autouse=True)
def _pinned_text(monkeypatch):
    """The pin of the made-up licence text, as the runner loads pins.env."""
    monkeypatch.setenv(PIN, hashlib.sha256(LICENSE).hexdigest())


def _snapshot(tmp_path, license=LICENSE, card=CARD):
    snap = tmp_path / "snap"
    snap.mkdir()
    if license is not None:
        (snap / "LICENSE").write_bytes(license)
    (snap / "README.md").write_text(card)
    return snap


def _write(snap, out, inputs=INPUTS) -> int:
    args = ["write", "--snapshot", str(snap), "--model", "nvidia/Alpamayo-R1-10B", "--revision", REV]
    args += ["--run", f"alpamayo-export/{RUN}", "--made", "the onnx/ of an export", "--out", str(out)]
    return ML.main(args + [w for i in inputs for w in ("--input", i)])


def test_the_licence_files_name_the_base_model_its_card_and_the_source_of_each_input(tmp_path):
    """An input of unknown source makes the NOTICE ask to keep the model confidential (fail closed)."""
    out = tmp_path / "out"
    assert _write(_snapshot(tmp_path), out) == 0
    assert (out / "LICENSE.OpenMDW-1.1").read_bytes() == LICENSE
    notice = (out / "NOTICE").read_text()
    for want in (
        f"Base model:  nvidia/Alpamayo-R1-10B\nRevision:    {REV}",
        f"https://huggingface.co/nvidia/Alpamayo-R1-10B/blob/{REV}/README.md",
        "**Model weights:** OpenMDW-1.1.",
        "### Notices\n  Copyright of the made-up model.",
        "This model was developed by NVIDIA.",
        "Built on NVIDIA Cosmos",
        "Keep this model, its outputs and its benchmark results confidential",
        "own (2 inputs): the catalogue's source record catalog/sources/own.json",
        f"unless pai runs lineage alpamayo-export/{RUN} shows that none of this data is PhysicalAI-AV",
    ):
        assert want in notice, want
    assert "This model is for tests only." not in notice  # the next section of the same level
    block = json.loads((out / "licence.json").read_text())
    assert block["licence"] == "OpenMDW-1.1" and block["licence_sha256"] == hashlib.sha256(LICENSE).hexdigest()
    assert block["files"] == ["LICENSE.OpenMDW-1.1", "NOTICE"] and block["folders"] == []
    assert block["data"] == [
        {"source": "physicalai-av", "record": None, "confidential": True, "inputs": 2},
        {"source": "own", "record": "catalog/sources/own.json", "confidential": False, "inputs": 2},
        {"source": None, "record": None, "confidential": None, "inputs": 1},
    ]
    assert ML.SOURCE_RECORD.format("own") == layout.key_for("source", source="own")


@pytest.mark.parametrize(
    "license,card",
    [
        (LICENSE, CARD.replace("openmdw-1.1", "other")),  # a licence that the tool does not know
        (b"Apache License\nVersion 2.0\n", CARD),  # a LICENSE that is not the text of the card's licence
        (LICENSE + b"An added term.\n", CARD),  # the licence's first line, then another text than the pinned one
        (LICENSE, CARD.replace("## License", "## Terms")),  # no licence section
        (None, CARD),  # no LICENSE in the snapshot
        # a licence section or an origin line that the NOTICE cannot quote in full
        (LICENSE, CARD.replace("**Model weights:** OpenMDW-1.1.", "\n\n".join(f"Term {i}." for i in range(9)))),
        (LICENSE, CARD.replace("developed by NVIDIA.", "developed by NVIDIA. " + "x" * ML.MAX_LINE)),
    ],
)
def test_a_snapshot_that_does_not_check_writes_nothing(tmp_path, license, card):
    out = tmp_path / "out"
    assert _write(_snapshot(tmp_path, license, card), out) == 2
    assert _write(tmp_path / "missing", out) == 2  # a download that printed no folder
    assert not out.exists()


def test_the_licence_text_is_checked_against_its_pin_in_pins_env(tmp_path, monkeypatch):
    assert all(p in pins.env() for _name, p in ML.LICENCES.values())
    monkeypatch.delenv(PIN)
    out = tmp_path / "out"
    assert _write(_snapshot(tmp_path), out) == 2 and not out.exists()


def test_record_names_the_uploaded_folders_and_refuses_a_bad_one(tmp_path, capsys):
    """A folder outside the run, no folder or no licence.json prints nothing."""
    out = tmp_path / "out"
    assert _write(_snapshot(tmp_path), out) == 0
    capsys.readouterr()
    assert ML.main(["record", "--out", str(out), "--at", "onnx/", "--at", "engines/sm120/"]) == 0
    block = json.loads(capsys.readouterr().out)
    assert block == {**json.loads((out / "licence.json").read_text()), "folders": ["onnx/", "engines/sm120/"]}
    for bad in (["--at", "model/checkpoint-<N>/"], ["--at", "../x/"], []):
        assert ML.main(["record", "--out", str(out), *bad]) == 2, bad
    assert ML.main(["record", "--out", str(tmp_path / "none"), "--at", "onnx/"]) == 2
    assert capsys.readouterr().out == ""


def test_a_driver_from_an_earlier_driver_keeps_the_records_of_that_run(tmp_path):
    """--data-of joins the parent's records, so PhysicalAI-AV data of an earlier round stays confidential. A bad parent
    run.json is one input of unknown source (fail closed)."""
    parent = tmp_path / "run.json"
    earlier = [
        {"source": "physicalai-av", "record": None, "confidential": True, "inputs": 3},
        {"source": "own", "record": "catalog/sources/own.json", "confidential": False, "inputs": 1},
    ]
    parent.write_text(json.dumps({"licence": {"data": earlier}}))
    assert ML.data_records([OWN], ML.parent_records(str(parent))) == [
        {"source": "own", "record": "catalog/sources/own.json", "confidential": False, "inputs": 2},
        {"source": "physicalai-av", "record": None, "confidential": True, "inputs": 3},
    ]
    bad = {"source": "own", "record": "catalog/sources/other.json", "confidential": False, "inputs": 1}
    for doc in ("{not json", json.dumps({}), json.dumps({"licence": {"data": [bad]}})):
        parent.write_text(doc)
        assert ML.parent_records(str(parent)) == [ML.UNKNOWN], doc
    assert ML.parent_records(str(tmp_path / "missing.json")) == [ML.UNKNOWN]


def test_run_json_keeps_the_licence_block_and_skips_a_record_that_does_not_read():
    block = {"base_model": "nvidia/Alpamayo-R1-10B", "licence": "OpenMDW-1.1", "data": []}
    args = dict(run_uri="s3://b/runs/s/r/", started=None, exit_code=0, status=None, build_info=None, resolve=False)
    got = RM.build([["licence", json.dumps(block)]], stage="s", run_id="r", **args)
    assert got["licence"] == block
    assert "licence" not in RM.build([["licence", "{not json"]], stage="s", run_id="r", **args)


@pytest.mark.parametrize(
    "script,model,rev,gpu,uploads",
    [
        (
            "scripts/alpamayo2edge_sft.sh",
            "nvidia/Alpamayo2-Edge",
            "A2E_REV",
            "torchrun --standalone",
            {'"$MODEL_OUT/"': 'aws s3 cp "$WORK/model-out/" "$S3/model/"'},
        ),
        (
            "scripts/run_alpagym.sh",
            "nvidia/Alpamayo-1.5-10B",
            "A15_REV",
            'phase "train: ',
            {'"$DRV/"': 'aws s3 sync "$DRV/" "$S3/driver/" --quiet'},
        ),
        (
            "scripts/run_alpamayo_export.sh",
            "nvidia/Alpamayo-R1-10B",
            "A1_REV",
            'phase "export: trtedge export',
            {
                '"$W/out/onnx/"': 'export_check.py" check --onnx',
                '"$ENG/"': 'runtime_tree.py" sums "$ENG"',
            },
        ),
    ],
)
def test_each_runner_puts_the_licence_files_into_each_model_folder_before_its_upload(script, model, rev, gpu, uploads):
    """OpenMDW-1.1 asks a distribution to keep the licence and the notices of origin. The licence files come before
    the GPU work, so a refusal costs no training (AGENTS.md)."""
    code = code_only((ROOT / script).read_text())
    for helper in ("lineage/model_licence.py", "lineage/sources.py"):
        assert helper in code, (script, helper)
    model = re.escape(model)
    write = re.search(
        rf'model_licence\.py"? write --snapshot "\$\w+" --model {model} [^\n]*\n?\s*--revision "\${rev}"', code
    )
    assert write and write.start() < code.index(gpu, write.start()), script
    for folder, upload in uploads.items():
        copy = code.index(f'cp "$LIC"/LICENSE.* "$LIC/NOTICE" {folder}', write.start())
        assert copy < code.index(upload, copy), (script, folder)
    assert re.search(r'model_licence\.py"? record --out "\$LIC"', code), script

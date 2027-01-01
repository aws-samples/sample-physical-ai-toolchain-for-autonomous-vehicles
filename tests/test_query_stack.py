"""PhysicalAiAutoQuery (stacks/query_stack.py): the Glue tables and the Athena workgroup over the catalogue, offline."""

from __future__ import annotations

import json
import re

import pytest

import cfn
from helpers import ROOT, load_module
from stacks import layout as L
from stacks import query_stack as Q

STACK = "PhysicalAiAutoQuery"
rc = load_module("run_catalog", ROOT / "scripts/run_catalog.py")


def _tables(asm) -> dict:
    return {
        r["Properties"]["TableInput"]["Name"]: r["Properties"]["TableInput"]
        for r in asm.resources(STACK, "AWS::Glue::Table").values()
    }


def test_the_status_table_projects_the_stage_enum_and_the_date_range_without_a_crawler(full_asm):
    tables = _tables(full_asm)
    assert set(tables) == {"status", "runs", "drives"}
    status, runs, drives = (tables[n]["Parameters"] for n in ("status", "runs", "drives"))
    assert status["projection.enabled"] == "true"
    assert status["projection.stage.values"].split(",") == list(L.STATUS_STAGES)
    assert status["projection.dt.range"] == f"{Q.CATALOG_START},NOW"
    assert "catalog/status/stage=${stage}/dt=${dt}/" in json.dumps(status["storage.location.template"])
    assert (
        "catalog/runs/dt=${dt}/" in json.dumps(runs["storage.location.template"])
        and "projection.stage.type" not in runs
    )
    assert "projection.enabled" not in drives and not tables["drives"]["PartitionKeys"]
    for params in (status, runs):  # a date range with NOW, never a number of days (docs/design/s3-layout.md)
        assert not re.search(r"\d+\s*DAYS?", " ".join(map(str, params.values())), re.I)


def test_catalog_start_is_a_context_and_a_bad_date_stops_the_synth():
    asm = cfn.synth({"catalogStart": "2023-05-01"})
    assert _tables(asm)["runs"]["Parameters"]["projection.dt.range"] == "2023-05-01,NOW"
    with pytest.raises(RuntimeError, match=re.escape('[storage] catalog_start = "last year": expected YYYY-MM-DD')):
        cfn.synth({"catalogStart": "last year"})


def test_the_columns_are_fields_of_the_records_that_the_writers_make():
    """A column that no record has reads as null for ever."""
    reg = rc.register_record(
        L.new_run_id(ms=1_800_000_000_000, rnd=1),
        stage="nurec",
        job="nurec",
        region="us-west-2",
        launcher="bin/run-gpu.sh",
        command="launch nurec",
        backend="ec2",
        wait_min=60,
    )
    status = rc.status_new(reg)
    assert {c for c, _ in Q.RUNS_COLUMNS} <= set(reg)
    assert {c for c, _ in Q.STATUS_COLUMNS} <= set(status)


def test_the_workgroup_caps_a_query_and_writes_its_results_to_the_lake_under_the_key(full_asm):
    (wg,) = full_asm.resources(STACK, "AWS::Athena::WorkGroup").values()
    conf = wg["Properties"]["WorkGroupConfiguration"]
    assert wg["Properties"]["Name"] == "pai-auto" and conf["EnforceWorkGroupConfiguration"] is True
    assert conf["BytesScannedCutoffPerQuery"] == Q.BYTES_SCANNED_CUTOFF
    assert conf["ResultConfiguration"]["EncryptionConfiguration"]["EncryptionOption"] == "SSE_KMS"
    assert not full_asm.resources(STACK, "AWS::IAM::Role")  # the operator's credentials run the queries

"""The RUN_ID= and RUN_URI= lines of the starts: the stable interface for a caller from another repository.

RUN_ID=<id> is a ULID. RUN_URI= is runs/stage=<stage>/dt=<dt>/run_id=<id>/, the only folder that the run's role
writes. Both come once, after the start.
"""

import re

import pytest

import cfn
from stacks import layout
from test_gpu_regions import stub_aws  # noqa: F401 (the fixture: bin/ launchers against a stub aws CLI)

ROOT = cfn.REPO_ROOT
URI = re.compile(
    r"^RUN_URI=s3://[a-z0-9.-]+/runs/stage=[a-z0-9-]+/dt=[0-9]{4}-[0-9]{2}-[0-9]{2}/run_id="
    + layout.RUN_ID_RE.pattern.strip("^$")
    + "/$"
)


def test_run_gpu_prints_run_id_then_its_folder_after_launch():
    text = (ROOT / "bin/run-gpu.sh").read_text()
    launched = text.index('echo "launched $IID')
    run_id, uri = text.index('echo "RUN_ID=$RUN"'), text.index('echo "RUN_URI=s3://$BUCKET/$RUN_PREFIX"')
    assert launched < run_id < uri and text.count('echo "RUN_ID=') == 1, (
        "RUN_ID and RUN_URI come once, after the launch"
    )


def test_pipeline_run_prints_run_id_then_its_folder_only_after_start():
    text = (ROOT / "bin/pipeline-run.sh").read_text()
    assert text.count('echo "RUN_ID=') == 1
    started = text.index('echo "started: $ARN"')
    lines = '[ "$CMD" = stage ] && { echo "RUN_ID=$NAME"; echo "RUN_URI=s3://$BUCKET/$RUN_DIR"; }'
    assert text.index(lines) > started
    # RUN_DIR comes before the start, in the Stage line's folder family
    assert (
        'case "$STAGE" in transfer-mv) RUNS_DIR=transfer ;; cosmos3-*) RUNS_DIR=cosmos3 ;; *) RUNS_DIR="$STAGE" ;; esac'
        in text
    )
    folder = 'RUN_DIR=$(. scripts/run_paths.sh && pai_run_dir artifacts "$RUNS_DIR" "$NAME")'
    assert text.index(folder) < text.index("if ! ARN=$(aws stepfunctions start-execution")


def test_the_alpamayo_launcher_prints_run_id_then_its_folder_after_launch():
    """The run ID from run_catalog.py allocate is the instance's RunId tag."""
    text = (ROOT / "bin/launch-alpamayo.sh").read_text()
    assert text.count('echo "RUN_ID=') == 1 and text.count('echo "RUN_URI=') == 1
    launched, run_id = text.index('echo "LAUNCHED: $RES'), text.index('echo "RUN_ID=$RUN"')
    assert launched < run_id < text.index('echo "RUN_URI=s3://$GPU_BUCKET/$RUN_DIR"')
    folder = text.index('RUN_DIR=$(. "$REPO_DIR/scripts/run_paths.sh" && pai_run_dir artifacts "$STAGE" "$RUN")')
    assert (
        text.index("RUN=$(catalog allocate ") < folder < text.index('pai_cost_tags "$PAI_PROJECT" 7 alpamayo "$RUN" ')
    )


def test_data_ncore_prints_run_id_after_submit():
    # data ncore, ncore-export and samples: the allocated ID, once each after the submit (tests/test_recording.py)
    text = (ROOT / "bin/data_ncore.py").read_text()
    assert text.count('print(f"RUN_ID=') == 3
    for fn, rid in (("def cmd_ncore", "rid"), ("def cmd_export", "xid"), ("def cmd_samples", "xid")):
        body = text[text.index(fn) :]
        assert body.index(f'print(f"RUN_ID={{{rid}}}")') > body.index("_submit(") > body.index(f"{rid} = allocate(")


def test_make_search_prints_run_id_then_its_folder_after_the_start():
    # the instance path prints after the launch, the runtime after result.json (tests/test_search_runtime.py)
    text = (ROOT / "bin/search.sh").read_text()
    lines = 'echo "RUN_ID=$RUN_ID"\n{0}echo "RUN_URI=s3://$BUCKET/$RUN_DIR"'
    assert text.count('echo "RUN_ID=') == 2 and text.count('echo "RUN_URI=') == 2
    assert text.index(lines.format("")) > text.index('echo "launched $IID')
    assert 'pai_run_dir datalake search-query "$RUN_ID"' in text and 'OUT_KEY="${RUN_DIR}result.json"' in text
    runtime = text[text.index("runtime_query() {") : text.index('[ -z "$RT_ARN" ] || runtime_query')]
    assert runtime.index(lines.format("  ")) > runtime.index("s3://$BUCKET/${RUN_DIR}result.json")


@pytest.mark.parametrize(
    "script,args", [("transfer-hunter.sh", ["2099-01-01 00:00"]), ("launch-transfer-cb.sh", ["cr-0abc", "us-east-2"])]
)
def test_transfer_launchers_print_the_run_id_of_the_runid_tag_then_its_folder(stub_aws, tmp_path, script, args):
    """The user data reads RUN_ID from the RunId tag. Without a data lake nothing launches (--require-register)."""
    r, calls = stub_aws(script, *args, FAKE_NO_LAKE="1")
    assert r.returncode == 1 and "a start needs its register record" in r.stderr, r.stderr
    assert not [c for c in calls if "run-instances" in c and "--dry-run" not in c]
    r, calls = stub_aws(script, *args)
    assert r.returncode == 0, r.stderr
    lines = [line for line in r.stdout.splitlines() if line.startswith(("RUN_ID=", "RUN_URI="))]
    rid = lines[0].removeprefix("RUN_ID=") if lines else ""
    assert layout.RUN_ID_RE.fullmatch(rid), r.stdout
    want = f"RUN_URI=s3://pai-test-artifacts/{layout.run_prefix('transfer', rid, 'artifacts')}"
    assert lines == [f"RUN_ID={rid}", want] and URI.match(lines[1]), r.stdout
    launch = [c for c in calls if "run-instances" in c and "--dry-run" not in c][-1]
    assert f"{{Key=RunId,Value={rid}}}" in launch and "{Key=RunLabel,Value=transfer-" in launch, launch
    (alloc,) = (tmp_path / "allocate.log").read_text().splitlines()
    assert "--bucket pai-test-lake " in alloc and "--require-register" in alloc, alloc

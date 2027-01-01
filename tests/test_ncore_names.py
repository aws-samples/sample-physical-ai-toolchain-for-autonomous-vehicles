"""bin/run-gpu.sh's NCore sequence name check: no '.', so that NuRec finds <name>.aux.*."""

import re
import subprocess

import pytest

from helpers import ROOT, RUN_GPU, fake_aws_env, run_bash

# Fake aws: every SSM name gives the bucket; the dataset holds the sequence $SEQ
AWS = r"""case "$*" in
  *"get-parameter"*) echo gpu-bucket ;;
  *"s3 ls"*) for f in "$SEQ.json" "$SEQ.ncore4.zarr.itar"; do echo "2026-10-16 12:00:00      1234 $f"; done ;;
esac
"""


def _check(*names: str) -> subprocess.CompletedProcess:
    """check_ncore_names on an `aws s3 ls` listing of `names`."""
    func = re.search(r"^check_ncore_names\(\) \{.*?^\}", RUN_GPU.read_text(), re.S | re.M).group(0)
    listing = "\n".join(f"2026-10-16 12:00:00      1234 {n}" for n in names)
    return run_bash(func + '\ncheck_ncore_names "$1"\n', listing, capture_output=True, text=True)


@pytest.mark.parametrize("name", ["rec-0s-60s-x2.50", "a b"])
def test_names_with_other_characters_are_refused(name):
    r = _check(f"{name}.json", f"{name}.ncore4.zarr.itar")
    assert r.returncode == 1 and name in r.stderr


def test_only_sequences_are_checked():
    # Conversion records and an itar without a .json are not checked
    r = _check("own_ncore.v1.json", "seq_ok.json", "seq_ok.ncore4.zarr.itar", "orphan.x.ncore4.zarr.itar")
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("seq, refused", [("seq_ok", False), ("rec-0s-60s-x2.50", True)])
def test_a_nurec_launch_refuses_a_dataset_with_a_dotted_sequence_name(tmp_path, seq, refused):
    env = {**fake_aws_env(tmp_path, AWS), "DRY_RUN": "1", "DATASET_S3": "s3://gpu-bucket/datasets/own/", "SEQ": seq}
    r = subprocess.run(["bash", str(RUN_GPU), "nurec"], capture_output=True, text=True, timeout=120, env=env)
    out = r.stdout + r.stderr
    assert ("rename the NCore sequence" in r.stderr) == refused, out
    # a valid name gets past the check, up to the subnets that the fake lacks
    assert ("dataset: s3://gpu-bucket/datasets/own/" in r.stdout) != refused, out


def test_own_recording_sequence_names_pass(monkeypatch):
    # The names that ncore_write.py writes, which data sync-ncore copies
    monkeypatch.syspath_prepend(str(ROOT / "containers/recording"))
    import ncore_convert

    drive = "Drive_2-x"
    assert ncore_convert.rig.DRIVE_ID.fullmatch(drive)
    seq = ncore_convert.sequence_id(drive, 120, 20)
    stores = [f"{seq}.ncore4.zarr.itar", f"{seq}.ncore4-lidar_top.zarr.itar"]
    assert all(ncore_convert.store_pattern(seq).fullmatch(s) for s in stores)
    r = _check(f"{seq}.json", *stores)
    assert r.returncode == 0, r.stderr

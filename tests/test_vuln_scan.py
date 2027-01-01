"""tools/vuln_scan.py and .github/workflows/vulns.yml."""

import datetime as dt
import json
import re
from pathlib import Path

import pytest
import yaml

from helpers import load_module

ROOT = Path(__file__).resolve().parent.parent
vs = load_module("vuln_scan", ROOT / "tools/vuln_scan.py")


def test_the_scan_reads_every_pip_pin_and_only_the_public_images():
    t = vs.targets()
    sets = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "pins/pip").glob("*/requirements.txt"))
    assert t["gated"] == sets + list(vs.GATED_FILES)
    assert t["reported"] and all(f.startswith("scripts/") and f.endswith("requirements.txt") for f in t["reported"])
    names = re.findall(r"^FROM \S+ AS (\w+)", (ROOT / vs.PUBLIC_IMAGES).read_text(), re.M)
    assert [n for n, _ in t["images"]] == names and names
    assert not any("nvcr.io" in ref for _, ref in t["images"])


def _fake_trivy(tmp_path: Path, target: str) -> str:
    """A trivy that writes one fixable HIGH finding of `target` to the --output file."""
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "Results": [
                    {
                        "Target": target,
                        "Vulnerabilities": [
                            {
                                "PkgName": "torch",
                                "InstalledVersion": "2.6.0",
                                "FixedVersion": "2.10.0",
                                "VulnerabilityID": "CVE-0000-1",
                                "Severity": "HIGH",
                            }
                        ],
                    }
                ]
            }
        )
    )
    fake = tmp_path / "trivy"
    fake.write_text(f'#!/bin/bash\nwhile [ $# -gt 0 ]; do [ "$1" = --output ] && cp {report} "$2"; shift; done\n')
    fake.chmod(0o755)
    return str(fake)


def test_a_fixable_finding_fails_a_gated_file_and_warns_for_a_reported_one(tmp_path, capsys):
    t = vs.targets()
    gated, reported = t["gated"][0], t["reported"][0]
    assert vs.scan_pins(_fake_trivy(tmp_path, gated.replace("/", "__") + "/requirements.txt")) == 1
    assert f"FAIL {gated}: torch 2.6.0 CVE-0000-1 HIGH, fixed in 2.10.0" in capsys.readouterr().out
    assert vs.scan_pins(_fake_trivy(tmp_path, reported.replace("/", "__") + "/requirements.txt")) == 0
    assert f"WARN {reported}:" in capsys.readouterr().out


def test_every_suppression_says_why_and_ends_within_a_year():
    entries = yaml.safe_load((ROOT / vs.IGNOREFILE).read_text())["vulnerabilities"]
    for e in entries:
        assert re.fullmatch(r"(CVE-\d{4}-\d+|GHSA(-[0-9a-z]{4}){3})", e["id"]), e
        assert len(e.get("statement", "")) > 40, e
        end = e["expired_at"]
        assert isinstance(end, dt.date) and end <= dt.date.today() + dt.timedelta(days=366), e


def test_fetch_trivy_writes_nothing_unless_the_archive_matches_the_pin(tmp_path):
    with pytest.raises(SystemExit, match="sha256 mismatch"):
        vs.fetch_trivy(tmp_path / "bin", download=lambda url: b"not the release")
    assert not (tmp_path / "bin").exists()

    def refused(url):
        raise vs._bootstrap().Failed(f"refused {url} (https only)")

    with pytest.raises(SystemExit, match="https only"):
        vs.fetch_trivy(tmp_path / "bin", download=refused)
    assert not (tmp_path / "bin").exists()


def test_github_and_gitlab_fetch_the_pinned_trivy_then_scan():
    wf = yaml.safe_load((ROOT / ".github/workflows/vulns.yml").read_text())
    gl = yaml.safe_load((ROOT / ".gitlab-ci.yml").read_text())
    for job in ("pins", "images"):
        [run] = [s["run"] for s in wf["jobs"][job]["steps"] if "run" in s]
        lines = run.splitlines()
        assert lines[0] == 'python3 -I tools/vuln_scan.py fetch-trivy "$RUNNER_TEMP/trivy-bin"', job
        assert lines[1].startswith(f'python3 -I tools/vuln_scan.py {job} --trivy "$RUNNER_TEMP/trivy-bin/trivy"')
        script = gl[f"vulns-{job}"]["script"]
        assert script[0] == "python3 -I tools/vuln_scan.py fetch-trivy /tmp/trivy-bin"
        assert script[1].startswith(f"python3 -I tools/vuln_scan.py {job} --trivy /tmp/trivy-bin/trivy")
    # No runner tags, so a runner that takes untagged jobs runs them. A project adds its own in a file that includes
    # this one. Public ECR image, no secrets
    assert gl["default"]["image"].startswith("public.ecr.aws/")
    assert not [name for name, v in gl.items() if isinstance(v, dict) and "tags" in v]
    assert not {"variables", "secrets", "id_tokens"} & {k for v in [gl, *gl.values()] if isinstance(v, dict) for k in v}
    assert "AWS_" not in (ROOT / ".gitlab-ci.yml").read_text()

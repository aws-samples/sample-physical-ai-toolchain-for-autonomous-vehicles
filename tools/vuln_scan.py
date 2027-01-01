#!/usr/bin/env python3
"""vuln_scan.py: the known vulnerabilities of the pins, with Trivy (.github/workflows/vulns.yml, .gitlab-ci.yml).

  python3 -I tools/vuln_scan.py fetch-trivy DIR        DIR/trivy: the Linux x86_64 release of TRIVY_VERSION, written
                                                       only after its archive matches TRIVY_SHA256 (pins/ci.toml)
  python3 -I tools/vuln_scan.py targets [--json]       the files and images that the scan reads (offline)
  python3 -I tools/vuln_scan.py pins --trivy PATH      the pip files: exit 1 on a HIGH or CRITICAL finding with a
                                                       fixed version in a gated file that .trivyignore.yaml does not
                                                       hold; the other files are reported only
  python3 -I tools/vuln_scan.py images --trivy PATH    the public images: a Markdown report on stdout, exit 0

Gated: the pip files that Dependabot moves (pins/pip/<set>/requirements.txt, requirements.txt), the hash lock that
the workflows install and the search runtime's hash lock. A newer pin fixes a finding there, or an entry in
.trivyignore.yaml names its planned fix (the upgrade that removes the finding), until its expired_at. Reported only:
the hand-made hash locks of the runners (*requirements*.txt under scripts/, which follow upstream's pins) and the
images of pins/images/public/Dockerfile (their fix is an upstream release). The NGC images are never pulled outside
the account (THIRD_PARTY_LICENSES.md), so the scan never reads pins/images/ngc/.
Trivy finds a pip file only by the name requirements.txt, so each file is copied into a folder of its own first.
Trivy downloads its vulnerability database at each run; the database is data, not a pin. Standard library only.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRIVY_URL = "https://github.com/aquasecurity/trivy/releases/download/v{v}/trivy_{v}_Linux-64bit.tar.gz"
IGNOREFILE = ".trivyignore.yaml"
SEVERITIES = "HIGH,CRITICAL"
GATED_FILES = ("requirements.txt", "requirements-dev-lock.txt", "containers/search_runtime/requirements.txt")
PUBLIC_IMAGES = "pins/images/public/Dockerfile"
_FROM = re.compile(r"^FROM (\S+@sha256:[0-9a-f]{64}) AS (\w+)\s*$", re.M)
IMAGE_TIMEOUT_S = 1800  # one image (the largest are several GB)


@functools.cache
def _bootstrap():
    """tools/bootstrap.py, for its pin reader and its https-only download (the same as make bootstrap's uv)."""
    spec = importlib.util.spec_from_file_location("bootstrap", ROOT / "tools/bootstrap.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fetch_trivy(dest: Path, download=None) -> Path:
    """dest/trivy from the release archive of TRIVY_VERSION, after a check against TRIVY_SHA256. Only the member named
    trivy is written, and nothing at all on a mismatch or an error."""
    b = _bootstrap()
    pins = b.read_pins(ROOT)
    version, sha = pins["PIN_TRIVY_VERSION"], pins["PIN_TRIVY_SHA256"]
    url = TRIVY_URL.format(v=version)
    try:
        data = (download or b.download)(url)
    except b.Failed as e:
        raise SystemExit(str(e)) from None
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        raise SystemExit(f"sha256 mismatch for {url}: got {got}, the pin is {sha}; nothing written")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        member = tf.getmember("trivy")
        if not member.isfile():
            raise SystemExit(f"{url}: its trivy member is not a file; nothing written")
        binary = tf.extractfile(member).read()
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "trivy"
    out.write_bytes(binary)
    out.chmod(0o755)
    print(f"trivy {version} -> {out} (sha256 of the archive checked)")
    return out


def targets(root: Path = ROOT) -> dict:
    """{"gated": [file], "reported": [file], "images": [[name, ref]]}, paths relative to root."""
    gated = sorted(p.relative_to(root).as_posix() for p in (root / "pins/pip").glob("*/requirements.txt"))
    gated += [f for f in GATED_FILES if (root / f).is_file()]
    reported = sorted(
        p.relative_to(root).as_posix()
        for p in (root / "scripts").rglob("*requirements*.txt")
        if "--hash=sha256:" in p.read_text(encoding="utf-8")
    )
    images = [[name, ref] for ref, name in _FROM.findall((root / PUBLIC_IMAGES).read_text(encoding="utf-8"))]
    return {"gated": gated, "reported": reported, "images": images}


def _trivy(trivy: str, *args: str, timeout: int) -> dict:
    """One Trivy run with JSON output (exit code 0 even with findings)."""
    with tempfile.NamedTemporaryFile(suffix=".json") as out:
        cmd = [
            trivy,
            *args,
            "--scanners",
            "vuln",
            "--severity",
            SEVERITIES,
            "--ignore-unfixed",
            "--ignorefile",
            str(ROOT / IGNOREFILE),
            "--format",
            "json",
            "--output",
            out.name,
            "--quiet",
        ]
        # nosemgrep: dangerous-subprocess-use-audit - an argv list, no shell: the checked Trivy and pinned targets
        subprocess.run(cmd, check=True, timeout=timeout)
        return json.loads(Path(out.name).read_text(encoding="utf-8") or "{}")


def findings(report: dict) -> list[dict]:
    """The findings of a Trivy JSON report: target, package, installed and fixed version, ID, severity."""
    rows = []
    for result in report.get("Results") or []:
        for v in result.get("Vulnerabilities") or []:
            rows.append(
                {
                    "target": result.get("Target", ""),
                    "package": v.get("PkgName", ""),
                    "installed": v.get("InstalledVersion", ""),
                    "fixed": v.get("FixedVersion", ""),
                    "id": v.get("VulnerabilityID", ""),
                    "severity": v.get("Severity", ""),
                }
            )
    return rows


def scan_pins(trivy: str, root: Path = ROOT) -> int:
    t = targets(root)
    with tempfile.TemporaryDirectory() as stage:
        names = {}
        for rel in t["gated"] + t["reported"]:
            folder = Path(stage) / rel.replace("/", "__")
            folder.mkdir()
            shutil.copyfile(root / rel, folder / "requirements.txt")
            names[folder.name] = rel
        rows = findings(_trivy(trivy, "fs", stage, timeout=600))
    gated = set(t["gated"])
    failed = 0
    for r in sorted(rows, key=lambda r: (r["target"], r["package"], r["id"])):
        rel = names.get(r["target"].split("/", 1)[0], r["target"])
        gate = rel in gated
        failed += gate
        print(
            f"{'FAIL' if gate else 'WARN'} {rel}: {r['package']} {r['installed']} {r['id']} {r['severity']}, "
            f"fixed in {r['fixed']}"
        )
    print(f"{len(rows)} finding(s), {failed} in gated file(s) ({len(gated)} gated, {len(t['reported'])} reported)")
    if failed:
        print(
            f"Fix: move the pin (`pai pins show <name>`), or add the ID to {IGNOREFILE} with a statement that names "
            "its planned fix (the upgrade that removes the finding) and an expired_at",
            file=sys.stderr,
        )
    return 1 if failed else 0


def scan_images(trivy: str, root: Path = ROOT) -> int:
    print("| Image | CRITICAL | HIGH | Packages |\n|---|---|---|---|")
    for name, ref in targets(root)["images"]:
        try:
            rows = findings(
                _trivy(
                    trivy,
                    "image",
                    "--image-src",
                    "remote",
                    "--platform",
                    "linux/amd64",
                    "--timeout",
                    f"{IMAGE_TIMEOUT_S}s",
                    ref,
                    timeout=IMAGE_TIMEOUT_S + 60,
                )
            )
        except (subprocess.SubprocessError, json.JSONDecodeError) as e:
            print(f"| {name} | not scanned | | {type(e).__name__} |")
            continue
        finally:
            # the next image needs the disk: drop the layers, keep the database
            # nosemgrep: dangerous-subprocess-use-audit - an argv list, no shell: the checked Trivy binary
            subprocess.run([trivy, "clean", "--scan-cache"], check=False, capture_output=True, timeout=120)
        count = {s: sum(r["severity"] == s for r in rows) for s in ("CRITICAL", "HIGH")}
        packages = ", ".join(sorted({r["package"] for r in rows})[:8])
        print(f"| {name} | {count['CRITICAL']} | {count['HIGH']} | {packages} |")
    print(
        "\nHIGH and CRITICAL findings with a fixed version, after .trivyignore.yaml. A report only: move an image "
        "pin when its upstream has a fixed release (`pai pins outdated --kind image` names a newer or rebuilt tag), "
        "through Dependabot's pull request or the steps of `pai pins show NAME`."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-trivy").add_argument("dir", type=Path)
    t = sub.add_parser("targets")
    t.add_argument("--json", action="store_true")
    for name in ("pins", "images"):
        sub.add_parser(name).add_argument("--trivy", required=True, help="the path of the pinned trivy binary")
    a = p.parse_args(argv)
    if a.cmd == "fetch-trivy":
        fetch_trivy(a.dir)
        return 0
    if a.cmd == "targets":
        t = targets()
        if a.json:
            print(json.dumps(t, indent=2))
        else:
            print(
                "\n".join(
                    [
                        *(f"gated {f}" for f in t["gated"]),
                        *(f"reported {f}" for f in t["reported"]),
                        *(f"image {n} {r}" for n, r in t["images"]),
                    ]
                )
            )
        return 0
    return scan_pins(a.trivy) if a.cmd == "pins" else scan_images(a.trivy)


if __name__ == "__main__":
    sys.exit(main())

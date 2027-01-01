#!/usr/bin/env python3
"""fetch_node.py: the pinned Node.js of the synth of app.py (jsii) in the test job of .gitlab-ci.yml.

  python3 -I tools/fetch_node.py DIR    DIR/node: the Linux release of CI_NODE_VERSION for this machine (x64 or
                                        arm64), written only after its archive matches CI_NODE_SHA256_LINUX_<ARCH>
                                        (pins/ci.toml)

The GitHub workflows install the same version with actions/setup-node. jsii and the tests run node only, not npm, so
only the node binary of the archive is written. Standard library only.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import io
import platform
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NODE_URL = "https://nodejs.org/dist/v{v}/node-v{v}-linux-{arch}.tar.gz"
# (platform.system(), platform.machine()) -> the name of the release's platform
ARCHES = {("Linux", "x86_64"): "x64", ("Linux", "aarch64"): "arm64"}


@functools.cache
def _bootstrap():
    """tools/bootstrap.py, for its pin reader and its https-only download (as tools/vuln_scan.py fetch-trivy)."""
    spec = importlib.util.spec_from_file_location("bootstrap", ROOT / "tools/bootstrap.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fetch_node(dest: Path, host: tuple[str, str] | None = None, download=None) -> Path:
    """dest/node from the release archive of CI_NODE_VERSION for this Linux machine (host: its system and machine),
    after a check against its sha256 pin. Only the member <archive>/bin/node is written, and nothing at all on a
    mismatch or an error."""
    b = _bootstrap()
    host = host or (platform.system(), platform.machine())
    arch = ARCHES.get(host)
    if not arch:
        raise SystemExit(f"no Node.js pin for {' '.join(host)}: pins/ci.toml has Linux x64 and arm64; nothing written")
    pins = b.read_pins(ROOT)
    version, sha = pins["PIN_CI_NODE_VERSION"], pins[f"PIN_CI_NODE_SHA256_LINUX_{arch.upper()}"]
    url = NODE_URL.format(v=version, arch=arch)
    try:
        data = (download or b.download)(url)
    except b.Failed as e:
        raise SystemExit(str(e)) from None
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        raise SystemExit(f"sha256 mismatch for {url}: got {got}, the pin is {sha}; nothing written")
    name = f"node-v{version}-linux-{arch}/bin/node"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        member = tf.getmember(name)
        if not member.isfile():
            raise SystemExit(f"{url}: its {name} member is not a file; nothing written")
        binary = tf.extractfile(member).read()
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "node"
    out.write_bytes(binary)
    out.chmod(0o755)
    print(f"node {version} -> {out} (sha256 of the archive checked)")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dir", type=Path, help="the folder of the node binary (a folder of the PATH)")
    fetch_node(p.parse_args(argv).dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

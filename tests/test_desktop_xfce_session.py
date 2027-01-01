"""xfce_session_defaults() of desktop_setup.sh adds the shutdown settings to xfce4-session's package file.

Without that file's Failsafe session Xfce stops, and DCV's agent launcher never runs.
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import defusedxml.ElementTree as ET

import cfn
from helpers import bash_script, write_exe

SETUP = cfn.REPO_ROOT / "scripts/desktop_setup.sh"
MEMBER = "./etc/xdg/xfce4/xfconf/xfce-perchannel-xml/xfce4-session.xml"

# xfce4-session 4.16.0-1ubuntu2 (Ubuntu 22.04), abridged to the parts the session manager reads
PACKAGE_DEFAULT = """<?xml version="1.0" encoding="UTF-8"?>

<channel name="xfce4-session" version="1.0">
  <property name="general" type="empty">
    <property name="FailsafeSessionName" type="string" value="Failsafe"/>
    <property name="LockCommand" type="string" value=""/>
  </property>
  <property name="sessions" type="empty">
    <property name="Failsafe" type="empty">
      <property name="IsFailsafe" type="bool" value="true"/>
      <property name="Count" type="int" value="2"/>
      <property name="Client0_Command" type="array">
        <value type="string" value="xfwm4"/>
      </property>
      <property name="Client1_Command" type="array">
        <value type="string" value="xfce4-panel"/>
      </property>
    </property>
  </property>
</channel>
"""

# a file without the Failsafe session: a setup left only its own settings
REPLACED = """<?xml version="1.0" encoding="UTF-8"?>
<channel name="xfce4-session" version="1.0">
  <property name="shutdown" type="empty">
    <property name="LockScreen" type="bool" value="false"/>
  </property>
</channel>
"""


def _run(tmp: Path, target: Path, download_ok: bool = True) -> subprocess.CompletedProcess:
    stubs = tmp / "stubs"
    stubs.mkdir(exist_ok=True)
    deb = tmp / "pkg.tar"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        data = PACKAGE_DEFAULT.encode()
        info = tarfile.TarInfo(MEMBER)
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))
    deb.write_bytes(buf.getvalue())
    # apt-get download writes a .deb here; dpkg-deb --fsys-tarfile prints its data tar
    write_exe(
        stubs,
        "apt-get",
        'echo "apt-get $*" >> "$CALLS"\n'
        + ("touch xfce4-session_4.16.0-1ubuntu2_amd64.deb\n" if download_ok else "exit 100\n"),
    )
    write_exe(stubs, "dpkg-deb", f'[ "$1" = --fsys-tarfile ] && [ -f "$2" ] && exec cat {deb}\nexit 2\n')
    py = Path(sys.executable).parent
    (tmp / "tmpdir").mkdir(exist_ok=True)
    function = re.search(r"^xfce_session_defaults\(\) \{.*?^PY\n\}\n", SETUP.read_text(), re.S | re.M).group(0)
    script = bash_script(f'set -uo pipefail\n{function}xfce_session_defaults "$1"')
    return subprocess.run(
        ["bash", script, str(target)],
        cwd=tmp,
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{stubs}:{py}:/usr/bin:/bin", "CALLS": str(tmp / "calls.log"), "TMPDIR": str(tmp / "tmpdir")},
    )


def _props(path: Path) -> dict[str, str]:
    """property path (a/b/c) -> value"""
    out: dict[str, str] = {}

    def walk(e, prefix):
        for p in e.findall("property"):
            name = f"{prefix}{p.get('name')}"
            if p.get("value") is not None:
                out[name] = p.get("value")
            walk(p, name + "/")

    walk(ET.parse(path, forbid_dtd=True).getroot(), "")  # xfconf channel files have no DTD
    return out


def test_the_package_default_keeps_its_failsafe_session_and_gets_the_shutdown_settings(tmp_path):
    f = tmp_path / "xfce4-session.xml"
    f.write_text(PACKAGE_DEFAULT)
    r = _run(tmp_path, f)
    assert r.returncode == 0, r.stderr
    p = _props(f)
    assert p["general/FailsafeSessionName"] == "Failsafe" and p["sessions/Failsafe/IsFailsafe"] == "true"
    assert all(p[f"shutdown/{k}"] == "false" for k in ("LockScreen", "ShowSuspend", "ShowHibernate")), p
    assert not (tmp_path / "calls.log").exists(), "the package default needs no download"
    first = f.read_text()
    assert _run(tmp_path, f).returncode == 0 and f.read_text() == first, "a second run changes nothing"


def test_a_file_without_the_failsafe_session_is_restored_from_the_package(tmp_path):
    f = tmp_path / "xfce4-session.xml"
    f.write_text(REPLACED)
    r = _run(tmp_path, f)
    assert r.returncode == 0, r.stderr
    p = _props(f)
    assert p["general/FailsafeSessionName"] == "Failsafe" and p["shutdown/LockScreen"] == "false"
    assert "apt-get download -q xfce4-session" in (tmp_path / "calls.log").read_text()
    assert not list((tmp_path / "tmpdir").iterdir()), "the download directory is removed"


def test_without_the_package_the_file_is_left_alone(tmp_path):
    f = tmp_path / "xfce4-session.xml"
    f.write_text(REPLACED)
    r = _run(tmp_path, f, download_ok=False)
    assert r.returncode == 1 and f.read_text() == REPLACED
    assert '\nxfce_session_defaults "$XFX/xfce4-session.xml" \\\n' in SETUP.read_text(), "the setup does not call it"

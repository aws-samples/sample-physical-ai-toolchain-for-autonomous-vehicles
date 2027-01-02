"""The desktop session: the idle guard and the hard limit, the DCV console session, gl.sh, the stop, bin/desktop.sh,
pai-install and the PhysicalAiAutoDesktop stack. Scripts run against stubs on PATH."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
import types

import pytest

import cfn
from helpers import (
    CLI,
    UNSPECIFIED,
    bash_script,
    checkout_files,
    code_only,
    dcv_settings,
    git,
    heredoc,
    link_jq,
    needs_jq,
    pins_env,
    render_dcv_conf,
    run_bash,
    script_default,
    write_exe,
    write_pins_env,
)
from stacks import desktop_stack as ds
from stacks.base_stack import GPU_READ_PREFIXES

ROOT = cfn.REPO_ROOT
DESKTOP = ROOT / "scripts/desktop"
LIB = DESKTOP / "lib.sh"
SETUP = ROOT / "scripts/desktop_setup.sh"
DESKTOP_SH = ROOT / "bin/desktop.sh"
IID = "i-0123456789abcdef0"


# --- lib.sh on the box ----------------------------------------------------------------------------------------
@pytest.fixture
def box(tmp_path):
    """A fake desktop: /etc/default/desktop, /run/desktop, /var/lib/desktop under tmp, stub system commands."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    calls = tmp_path / "calls.log"
    run, state = tmp_path / "run", tmp_path / "state"
    run.mkdir()
    state.mkdir()
    (run / "iid").write_text(IID + "\n")
    (tmp_path / "boot_id").write_text("boot-b\n")
    (tmp_path / "loadavg").write_text("0.10 0.20 0.30 1/100 1\n")
    log = tmp_path / "desktop-setup.log"
    log.write_text("")

    def write_env(**kv):
        base = {
            "DESKTOP_IID": IID,
            "BUCKET": "bkt",
            "AWS_DEFAULT_REGION": "us-east-2",
            "AWS_REGION": "us-east-2",
            "IDLE_MINUTES": "30",
            "DESKTOP_HOURS": "8",
            "PERSIST": "0",
            "DCV_SESSION": "console",
            "SESSION": "desktop",
            "LOG": str(log),
            "S3_LOG": f"s3://bkt/desktop/logs/{IID}/desktop.log",
        }
        base.update(kv)
        (tmp_path / "default-desktop").write_text("".join(f"{k}={v}\n" for k, v in base.items()))

    write_env()
    for name in ("logger", "shutdown", "chown", "install", "usermod"):  # never a real account
        write_exe(stubs, name, f'echo "{name} $*" >> {calls}\n')
    # Stubs that get a secret on a pipe read their stdin, as the real commands do: under pipefail, an early exit gives
    # the writer SIGPIPE and a write fails at random.
    write_exe(stubs, "chpasswd", f'echo "chpasswd $*" >> {calls}; cat > /dev/null\n')
    write_exe(
        stubs,
        "aws",
        f"""\
        echo "aws $*" >> {calls}
        case "$*" in *file:///dev/stdin*) cat > /dev/null ;; esac
        if [ "$1 $2" = "s3 cp" ] && [ "$3" = --recursive ]; then   # aws s3 cp --recursive --quiet <src>/ <dst>/
          mkdir -p {tmp_path}/s3 && cp -R "$5"/. {tmp_path}/s3/
        elif [ "$1 $2" = "s3 cp" ] && [ -f "$3" ]; then              # the log upload: what S3 got last
          cp "$3" {tmp_path}/s3-log
        fi
        [ "$1 $2" = "sts get-caller-identity" ] && echo "${{FAKE_USERID:-AROATESTROLEID:{IID}}}"
        exit 0
        """,
    )
    write_exe(stubs, "timeout", 'shift; exec "$@"\n')
    write_exe(stubs, "sudo", '[ "$1" = -u ] && shift 2; [ "$1" = -H ] && shift; exec "$@"\n')
    write_exe(stubs, "nvidia-smi", 'printf "%b" "${FAKE_GPU:-0}\\n"\n')
    # pgrep: ubuntu's sshd is FAKE_SSHD. A console process runs while its marker is in up/, and its checks are recorded
    up = tmp_path / "up"
    up.mkdir()
    write_exe(
        stubs,
        "pgrep",
        f"""\
        case "$*" in
          *"sshd: ubuntu"*) [ -n "${{FAKE_SSHD:-}}" ] && {{ echo "$FAKE_SSHD"; exit 0; }} ;;
          "-u ubuntu -x xfce4-panel") echo "pgrep $*" >> {calls}; [ -e {up}/xfce4-panel ] && {{ echo 4301; exit 0; }} ;;
          "-u ubuntu -f dcv/dcv(xdg)?agentlauncher") echo "pgrep $*" >> {calls}
                                                    [ -e {up}/dcvagentlauncher ] && {{ echo 4302; exit 0; }} ;;
          "-u ubuntu -x dcvagent") echo "pgrep $*" >> {calls}; [ -e {up}/dcvagent ] && {{ echo 4303; exit 0; }} ;;
          "-u ubuntu -x xfconfd") echo "pgrep $*" >> {calls}   # runs for the count in xfconfd-left more checks
                                  n=$(cat {tmp_path}/xfconfd-left 2>/dev/null || echo 0)
                                  [ "$n" -gt 0 ] && {{ echo $((n - 1)) > {tmp_path}/xfconfd-left; echo 4300; exit 0; }} ;;
        esac
        exit 1
        """,
    )
    # xhost: records its arguments, DISPLAY and XAUTHORITY. The list is FAKE_XHOST
    write_exe(
        stubs,
        "xhost",
        f'echo "xhost ${{*:+$* }}DISPLAY=$DISPLAY XAUTHORITY=$XAUTHORITY" >> {calls}\n'
        '[ $# -gt 0 ] || printf "%b" "${FAKE_XHOST:-}"\n',
    )
    write_exe(stubs, "who", 'printf "%b" "${FAKE_WHO:-}"\n')
    # ss -Htnp state established: FAKE_SS lines "Recv-Q Send-Q Local:Port Peer:Port users:((...))"
    write_exe(stubs, "ss", 'printf "%b" "${FAKE_SS:-}"\n')
    # ps -o user=,args= -C Xorg: one "<user> <args>" line per Xorg (FAKE_XORG, \n-separated)
    write_exe(
        stubs, "ps", 'case "$*" in *Xorg*) [ -n "${FAKE_XORG:-}" ] && printf "%b\\n" "$FAKE_XORG" ;; esac; exit 0\n'
    )
    # loginctl: ubuntu's X11 session c2 on FAKE_LOGIN_DISPLAY. terminate-user writes the xfce4-session channel back, as
    # xfconfd does on the way out, and the reset must delete it
    xfconf = tmp_path / "home/.config/xfce4/xfconf/xfce-perchannel-xml"
    write_exe(
        stubs,
        "loginctl",
        'case "$1" in list-sessions) [ -n "${FAKE_LOGIN_DISPLAY:-}" ] && printf "c1 120 gdm seat0 tty1\\nc2 1000 ubuntu seat0 tty2\\n" ;;\n'
        '  show-session) case "$*" in *"-p Type"*) echo x11 ;; *"-p Display"*) [ "$2" = c2 ] && echo "$FAKE_LOGIN_DISPLAY" ;; esac ;;\n'
        f'  terminate-user) echo "loginctl $*" >> {calls}; mkdir -p {xfconf} && echo stale > {xfconf}/xfce4-session.xml ;;\n'
        "esac; exit 0\n",
    )
    # systemctl: user@1000.service is deactivating for user-active more reads, while xfconfd writes its channel back.
    # is-active counts deactivating as not active, as systemd does. gdm3's start records the channels left and runs
    # FAKE_ON_GDM_START
    write_exe(
        stubs,
        "systemctl",
        f"""\
        echo "systemctl $*" >> {calls}
        case "$1" in
          show) case "$*" in *"-p ActiveState"*) n=$(cat {tmp_path}/user-active 2>/dev/null || echo 0)
                  if [ "$n" -gt 0 ]; then echo $((n - 1)) > {tmp_path}/user-active
                    mkdir -p {xfconf} && echo stale > {xfconf}/xfce4-session.xml; echo deactivating
                  else echo inactive; fi ;; esac ;;
          is-active) exit 3 ;;
          start) [ "$2" = gdm3 ] && {{ echo "gdm3 starts with channels: $(ls {xfconf} 2>/dev/null | tr '\\n' ' ')" >> {calls}
                                       eval "${{FAKE_ON_GDM_START:-}}"; }} ;;
        esac
        exit 0
        """,
    )
    write_exe(stubs, "pkill", f'echo "pkill $*" >> {calls}\n')
    write_exe(stubs, "journalctl", f'echo "journalctl $*" >> {calls}; printf "%b" "${{FAKE_JOURNAL:-}}"\n')
    write_exe(stubs, "id", '[ "$*" = "-u ubuntu" ] && { echo 1000; exit 0; }; exec /usr/bin/id "$@"\n')
    write_exe(
        stubs,
        "dcv",
        f"""\
        echo "dcv $*" >> {calls}
        case "$1" in
          list-sessions) exit 0 ;;
          describe-session) exit 1 ;;
          create-session) case "$*" in *"--type console"*) [ -n "${{FAKE_CONSOLE_FAIL:-}}" ] \
              && {{ echo "Could not create session. Could not get the system bus" >&2; exit 1; }} ;; esac; exit 0 ;;
          list-connections) if [ "${{FAKE_NCONN:-0}}" -gt 0 ]; then echo '[{{"id": "1"}}]'; else echo '[]'; fi; exit 0 ;;
          *) exit 0 ;;
        esac
        """,
    )
    link_jq(stubs)
    env = {
        **os.environ,
        "PATH": f"{stubs}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "DESKTOP_ENV": str(tmp_path / "default-desktop"),
        "DESKTOP_RUN": str(run),
        "DESKTOP_STATE": str(state),
        "PAI_BOOT_ID_FILE": str(tmp_path / "boot_id"),
        "PAI_LOADAVG": str(tmp_path / "loadavg"),
        "PAI_NPROC": "16",
        "PAI_X11_DIR": str(tmp_path / "x11"),
        "PAI_HOME": str(tmp_path / "home"),
        "PAI_DESKTOP_LIB": str(LIB),
        "DESKTOP_PERM": str(tmp_path / "pai-desktop.perm"),
        "CONSOLE_WAIT_S": "0",
        "CONSOLE_READY_S": "0",
        "PAI_USER_STOP_WAIT_S": "0",
        "PAI_DCV_LOG_DIR": str(tmp_path / "dcvlog"),
        "PAI_XORG_LOG": str(tmp_path / "Xorg.0.log"),
        "PAI_REPO_DIR": str(tmp_path / "home/sample-physical-ai-autonomous-vehicle-toolchain"),
    }

    def sh(script: str, timeout: float = 60, **extra):
        # set -uo pipefail, as every caller of lib.sh
        code = bash_script('set -uo pipefail; . "$1"; shift; desktop_env_ok || exit 99\n' + script)
        return subprocess.run(
            ["bash", code, str(LIB)], env={**env, **extra}, capture_output=True, text=True, timeout=timeout
        )

    return types.SimpleNamespace(
        tmp=tmp_path,
        stubs=stubs,
        calls=calls,
        run=run,
        state=state,
        log=log,
        env=env,
        sh=sh,
        write_env=write_env,
        calls_text=lambda: calls.read_text() if calls.exists() else "",
    )


@pytest.mark.parametrize(
    "extra,why",
    [
        ({"FAKE_GPU": "5\\n35"}, "GPU 35% busy"),  # the busiest GPU counts
        ({"FAKE_SSHD": "4242"}, "SSH session"),
        ({"FAKE_WHO": "ubuntu   pts/1        2026-10-16 10:00 (127.0.0.1)\\n"}, "interactive login on pts/1"),
        # a browser tab through `desktop app`'s SSM port forward. ss -p cuts the process name to 15 characters
        (
            {"FAKE_SS": '0 0 127.0.0.1:43210 127.0.0.1:5151 users:(("ssm-session-wor",pid=4242,fd=12))\\n'},
            "desktop web app open (port 5151)",
        ),
        (
            {"FAKE_SS": '0 0 [::1]:51000 [::1]:8888 users:(("ssm-session-wor",pid=4242,fd=13))\\n'},
            "desktop web app open (port 8888)",
        ),
        # CDS (docker-proxy on 8890): a request in progress through the forward
        (
            {"FAKE_SS": '0 0 127.0.0.1:43212 127.0.0.1:8890 users:(("ssm-session-wor",pid=4242,fd=14))\\n'},
            "desktop web app open (port 8890)",
        ),
    ],
)
def test_busy_signals(box, extra, why):
    r = box.sh("desktop_busy", **extra)
    assert r.returncode == 0 and why in r.stdout, r.stdout + r.stderr


def test_busy_keepalive_and_load(box):
    (box.run / "keep-until").write_text(str(int(time.time()) + 600))
    r = box.sh("desktop_busy")
    assert r.returncode == 0 and "keep-alive" in r.stdout
    (box.run / "keep-until").write_text(str(int(time.time()) - 5))  # expired
    (box.tmp / "loadavg").write_text("9.0 8.0 5.00 3/400 1\n")  # 5.00 > 16 / 4
    r = box.sh("desktop_busy")
    assert r.returncode == 0 and "15-min load 5.00" in r.stdout


def test_not_busy_ignores_console_and_ssm_sessions(box):
    """An app's port counts only through the SSM port forward."""
    (box.tmp / "loadavg").write_text("9.0 8.0 4.00 3/400 1\n")
    r = box.sh(
        "desktop_busy",
        FAKE_GPU="20",
        FAKE_SS="0 0 10.0.0.5:22 10.0.0.9:51000\\n0 0 10.0.0.5:43210 52.1.2.3:443\\n"
        "0 0 127.0.0.1:51515 127.0.0.1:6379\\n"
        # FiftyOne's session client and the server's end of that stream
        '0 0 127.0.0.1:40000 127.0.0.1:5151 users:(("python3",pid=900,fd=30))\\n'
        '0 0 127.0.0.1:5151 127.0.0.1:40000 users:(("fiftyone",pid=901,fd=31))\\n'
        # the desktop's Firefox on ncore_vis
        '0 0 127.0.0.1:50000 127.0.0.1:8888 users:(("firefox",pid=902,fd=40))\\n'
        # an SSM shell session's worker talking to the SSM endpoint
        '0 0 10.0.0.5:43211 52.1.2.3:443 users:(("ssm-session-wor",pid=5,fd=3))\\n',
        FAKE_WHO="ubuntu   :0           2026-10-16 10:00 (:0)\\nubuntu   tty2  2026-10-16 10:00\\n"
        "ssm-user pts/0        2026-10-16 10:00\\n",
    )
    assert r.returncode == 1, r.stdout
    assert "ssm-session-worker" not in _lib_function("desktop_busy"), "an SSM shell session holds off the idle stop"


@pytest.mark.parametrize(
    "persist,last,renewed",
    [
        ("0", None, False),  # not persistent: one limit for the life of the instance
        ("1", "reboot boot-a", False),  # sudo reboot in the boot that set the limit
        ("1", "poweroff boot-a", True),  # a stop, then start-instances
        ("1", "unknown boot-a", True),  # no systemd job seen: a start
        ("1", "reboot boot-z", True),  # a stale record of another boot
        ("1", None, True),  # no record (crash, stop --force)
    ],
)
def test_only_a_persistent_start_renews_the_hard_limit(box, persist, last, renewed):
    """Once per boot, to now + DESKTOP_HOURS. An in-guest reboot keeps the hard limit and pai-extend's 1440-minute
    cap."""
    box.write_env(PERSIST=persist)
    (box.state / "deadline").write_text(f"{IID} 1000 boot-a\n")
    (box.run / "last-seen").write_text("1")
    if last:
        (box.state / "last-shutdown").write_text(last + "\n")
    r = box.sh(
        'desktop_renew_deadline && echo renewed; desktop_renew_deadline || echo same-boot; cat "$DESKTOP_STATE/deadline"'
    )
    iid, t, boot = r.stdout.split()[-3:]
    assert ("renewed" in r.stdout) is renewed and "same-boot" in r.stdout, r.stdout + r.stderr
    assert iid == IID and boot == ("boot-b" if persist == "1" else "boot-a")  # PERSIST=1 records the current boot
    if renewed:
        assert abs(int(t) - (time.time() + 8 * 3600)) < 120
        assert not (box.run / "last-seen").exists()  # the idle clock restarts with the new session
    else:
        assert t == "1000"


@pytest.mark.parametrize("persist,last,stops", [("1", None, False), ("1", "reboot boot-a", True), ("0", None, True)])
def test_guard_after_start_uses_the_new_session_limit(box, persist, last, stops):
    """desktop-guard.timer may run before desktop-session.service after start-instances, so with PERSIST=1 it renews
    a deadline of the previous boot."""
    box.write_env(PERSIST=persist)
    (box.state / "deadline").write_text(f"{IID} 1000 boot-a\n")
    if last:
        (box.state / "last-shutdown").write_text(f"{last}\n")
    r = subprocess.run(["bash", str(DESKTOP / "guard.sh")], env=box.env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert ("shutdown -h now" in box.calls_text()) is stops


class _X0:
    """/tmp/.X11-unix/X<n>: a real socket, outside tmp_path as AF_UNIX paths must be short."""

    def __init__(self, n: int = 0):
        self.n = n

    def __enter__(self):
        self.dir = tempfile.mkdtemp(prefix="x11", dir="/tmp")  # nosec B108  # mkdtemp: a private 0700 folder; /tmp keeps the socket path in the AF_UNIX limit
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.bind(os.path.join(self.dir, f"X{self.n}"))
        return self.dir

    def __exit__(self, *exc):
        self.sock.close()
        shutil.rmtree(self.dir, ignore_errors=True)


def test_console_session_is_created_on_the_gpu_xorg(box):
    with _X0() as x11:
        r = box.sh(
            "desktop_ensure_session && desktop_console_display && desktop_console_xauth",
            PAI_X11_DIR=x11,
            FAKE_XORG="ubuntu /usr/lib/xorg/Xorg vt1 -displayfd 3 -auth /run/user/1000/gdm/Xauthority -nolisten tcp :0",
        )
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == [":0", "/run/user/1000/gdm/Xauthority"]
    create = [l for l in box.calls_text().splitlines() if l.startswith("dcv create-session")]
    assert len(create) == 1 and "--type console --owner ubuntu" in create[0]
    assert f"--storage-root {box.tmp}/home/Transfers" in create[0] and create[0].endswith(" desktop")


def test_console_display_is_ubuntus_xorg_not_the_greeter(box):
    """After an Xfce Log Out, GDM can run the greeter and ubuntu's session as two Xorg servers with -displayfd
    (no :N)."""
    with _X0(1) as x11:
        r = box.sh(
            "desktop_console_display && desktop_console_xauth",
            PAI_X11_DIR=x11,
            FAKE_LOGIN_DISPLAY=":1",
            FAKE_XORG="gdm /usr/lib/xorg/Xorg vt1 -displayfd 3 -auth /run/user/120/gdm/Xauthority\\n"
            "ubuntu /usr/lib/xorg/Xorg vt2 -displayfd 3 -auth /run/user/1000/gdm/Xauthority",
        )
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == [":1", "/run/user/1000/gdm/Xauthority"]


@pytest.mark.parametrize(
    "installed,provides,ok",
    [
        ("nvidia-utils-570-server", True, True),  # apt -server driver without the Xorg module: install the same branch
        ("nvidia-utils-570-server", False, False),  # the install did not provide it
        ("", False, False),  # a runfile driver, not in dpkg
    ],
)
def test_ensure_nvidia_drv_installs_the_drivers_xorg_module_or_fails(tmp_path, installed, provides, ok):
    gl = (DESKTOP / "gl.sh").read_text()
    functions = gl[gl.index("NV_DRV_DIRS=") : gl.index("\n}\n", gl.index("ensure_nvidia_drv() {")) + 3]
    stubs = tmp_path / "bin"
    stubs.mkdir()
    drv = tmp_path / "drivers"
    drv.mkdir()
    log = tmp_path / "apt.log"
    write_exe(stubs, "dpkg-query", f'[ -n "{installed}" ] && echo "{installed} install ok installed"; exit 0\n')
    write_exe(
        stubs, "apt-get", f'echo "$*" >> {log}; {"touch " + str(drv / "nvidia_drv.so") if provides else "true"}\n'
    )
    script = bash_script("APT=(apt-get -y -q)\n" + functions + "\nensure_nvidia_drv")
    r = subprocess.run(
        ["bash", script],
        env={**os.environ, "PATH": f"{stubs}:/usr/bin:/bin", "PAI_NV_DRV_DIRS": str(drv)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (r.returncode == 0) is ok, r.stdout + r.stderr
    if installed:
        assert "xserver-xorg-video-nvidia-570-server" in log.read_text()
    if not ok:
        assert "FAIL: no NVIDIA Xorg driver" in r.stdout


def test_no_gpu_xorg_resets_the_console_once_then_falls_back_to_a_virtual_session(box):
    """The virtual session is for this boot only: gdm3 is stopped, not disabled or masked, so the next boot tries the
    console again."""
    (box.tmp / "pai-desktop.perm").write_text("[permissions]\n")
    r = box.sh("desktop_ensure_session && desktop_session_type")  # no Xorg on :0
    assert r.returncode == 0 and r.stdout.strip() == "virtual", r.stderr
    calls, log = box.calls_text(), box.log.read_text()
    (create,) = [l for l in calls.splitlines() if l.startswith("dcv create-session")]
    assert "--type virtual" in create and "--init /usr/local/bin/dcv-xfce" in create
    assert f"--permissions-file {box.tmp}/pai-desktop.perm" in create
    assert calls.count("loginctl terminate-user ubuntu") == 1 and calls.count("systemctl start gdm3") == 1
    assert "console session unavailable: no GPU Xorg display after 0 s (Xorg: ) — resetting the console once" in log
    assert log.index("resetting the console once") < log.index(
        "falling back to a virtual session after one console reset"
    )
    stop_after = calls.rindex("systemctl stop gdm3")
    assert calls.index("systemctl start gdm3") < calls.index("falling back to a virtual session") < stop_after
    assert stop_after < calls.index("dcv create-session --type virtual")
    assert not re.search(r"systemctl (disable|mask)[^\n]*gdm", calls)
    assert (box.run / "session-type").read_text().strip() == "virtual"
    # the DCV / Xorg / GDM tails go into the log first: the default desktop's disk goes at its terminate
    assert log.index("diagnostics (console fallback)") < log.index("DCV console session unavailable")


def test_console_create_failure_also_falls_back(box):
    with _X0() as x11:
        r = box.sh(
            "desktop_ensure_session", PAI_X11_DIR=x11, FAKE_XORG="ubuntu /usr/lib/xorg/Xorg :0", FAKE_CONSOLE_FAIL="1"
        )
    calls = box.calls_text()
    types = re.findall(r"^dcv create-session --type (\w+)", calls, re.M)  # not the logger line
    assert r.returncode == 0 and types == ["console", "console", "virtual"]  # one console reset in between
    creates = [m.start() for m in re.finditer(r"^dcv create-session", calls, re.M)]
    assert creates[0] < calls.index("loginctl terminate-user ubuntu") < creates[1]
    assert (
        "DCV console session unavailable: dcv create-session --type console failed: Could not create session"
        in box.log.read_text()
    )


def test_a_console_reset_can_bring_the_console_back(box):
    """The GPU Xorg comes up only after the reset: a one-off failure at boot."""
    with _X0() as x11:
        late = box.tmp / "x11-late"
        late.mkdir()
        r = box.sh(
            "desktop_ensure_session && desktop_session_type",
            PAI_X11_DIR=str(late),
            FAKE_XORG="ubuntu /usr/lib/xorg/Xorg :0",
            FAKE_ON_GDM_START=f"ln -s {x11}/X0 {late}/X0",
        )
    assert r.returncode == 0 and r.stdout.strip() == "console", r.stderr
    types = re.findall(r"^dcv create-session --type (\w+)", box.calls_text(), re.M)
    assert types == ["console"]
    log = box.log.read_text()
    assert "console session created after the console reset" in log and "falling back to a virtual" not in log
    assert "systemctl stop gdm3" in box.calls_text().split("systemctl start gdm3")[0]  # only the reset's own stop
    assert box.calls_text().count("systemctl stop gdm3") == 1


GREETER_XORG = "gdm /usr/lib/xorg/Xorg vt1 -displayfd 3 -auth /run/user/128/gdm/Xauthority -nolisten tcp"


@pytest.mark.parametrize("dcv_gl,greeter", [(True, True), (True, False), (False, False)])
def test_a_virtual_dcv_gl_session_waits_for_the_greeters_xorg(box, dcv_gl, greeter):
    """DCV-GL renders on the greeter's Xorg (:0). The wait is bounded by CONSOLE_WAIT_S, else a WARNING."""
    box.write_env(DCV_SESSION="virtual")
    write_exe(
        box.stubs,
        "dcvgladmin",
        f'echo "dcvgladmin $*" >> {box.calls}\n[ "$1" = status ] && [ -n "${{FAKE_DCVGL_ON:-}}" ]\n',
    )
    with _X0() as x11:
        late = box.tmp / "x11-late"
        late.mkdir()
        # the greeter's X socket appears during the first wait
        write_exe(
            box.stubs,
            "sleep",
            f'echo "sleep $*" >> {box.calls}\n' + (f"ln -sf {x11}/X0 {late}/X0\n" if greeter else ""),
        )
        r = box.sh(
            "desktop_ensure_session",
            PAI_X11_DIR=str(late),
            FAKE_XORG=GREETER_XORG,
            CONSOLE_WAIT_S="10",
            **({"FAKE_DCVGL_ON": "1"} if dcv_gl else {}),
        )
    assert r.returncode == 0, r.stderr
    calls, log = box.calls_text(), box.log.read_text()
    assert re.findall(r"^dcv create-session --type (\w+)", calls, re.M) == ["virtual"]
    create = calls.index("dcv create-session --type virtual")
    assert calls.index("dcvgladmin status") < create
    if not dcv_gl:
        assert "sleep" not in calls and "WARNING" not in log
    elif greeter:
        assert calls.count("sleep 5") == 1 and calls.index("sleep 5") < create and "WARNING" not in log
    else:
        assert calls.count("sleep 5") == 2 and calls.rindex("sleep 5") < create
        assert (
            "WARNING: DCV-GL: no GPU Xorg (GDM3 greeter) on :0 after 10 s — the virtual session is created anyway"
            in log
        )
        assert "FAIL" not in log
    assert "loginctl" not in calls and "gdm3" not in calls  # nothing of the console path


GDM_XORG = "ubuntu /usr/lib/xorg/Xorg vt1 -displayfd 3 -auth /run/user/1000/gdm/Xauthority -nolisten tcp :0"
XHOST_OK = "access control enabled, only authorized clients can connect\\nSI:localuser:ubuntu\\nSI:localuser:dcv\\n"


def _up(box, *names):
    for n in names:
        (box.tmp / "up" / n).touch()


def _ready(box, x11, **extra):
    """Prints the status of desktop_console_ready and DESKTOP_CONSOLE_MISS."""
    return box.sh(
        'desktop_console_ready; echo "rc=$? miss=[$DESKTOP_CONSOLE_MISS]"', PAI_X11_DIR=x11, FAKE_XORG=GDM_XORG, **extra
    )


@pytest.mark.parametrize("agent", ["dcvagentlauncher", "dcvagent"])  # the launcher, or the agent it started
def test_console_ready_when_xfce_reached_its_panel_and_the_dcv_agent_runs(box, agent):
    _up(box, "xfce4-panel", agent)
    with _X0() as x11:
        r = _ready(box, x11, FAKE_XHOST=XHOST_OK)
    assert r.returncode == 0 and r.stdout.strip() == "rc=0 miss=[]", r.stdout + r.stderr
    calls, log = box.calls_text(), box.log.read_text()
    assert "pgrep -u ubuntu -x xfce4-panel" in calls and "terminate-user" not in calls and "close-session" not in calls
    # diagnostic only, on ubuntu's display and -auth (GDM picks the display with -displayfd)
    assert "xhost DISPLAY=:0 XAUTHORITY=/run/user/1000/gdm/Xauthority" in calls and "xhost -local:" not in calls
    assert "console X :0: xhost lists SI:localuser:dcv" in log and "WARNING" not in log


def test_console_check_removes_a_grant_to_every_local_user(box):
    """DCV's GDM hook runs `xhost +local:` while DCV-GL is enabled. The console needs only the dcv user."""
    _up(box, "xfce4-panel", "dcvagent")
    with _X0() as x11:
        r = _ready(
            box,
            x11,
            FAKE_XHOST="access control enabled, only authorized clients can connect\\nLOCAL:\\nSI:localuser:dcv\\n",
        )
    assert r.stdout.strip() == "rc=0 miss=[]", r.stdout + r.stderr
    calls, log = box.calls_text(), box.log.read_text()
    assert "xhost -local: DISPLAY=:0 XAUTHORITY=/run/user/1000/gdm/Xauthority" in calls
    assert (
        "WARNING: console X :0 admitted every local user (xhost LOCAL:, DCV's grant when DCV-GL is enabled) — "
        "removed it (xhost -local:)"
    ) in log
    assert "FAIL" not in log


def test_gl_console_fails_while_dcv_gl_stays_enabled():
    """If `dcvgladmin disable` leaves DCV-GL on, DCV's GDM hook opens the console X to every local user. LightDM's
    Xorg would pass as the console X."""
    console = code_only((DESKTOP / "gl.sh").read_text()).split("\nconsole)\n")[1].split("\n  ;;\n")[0]
    reset = console.index("desktop_console_reset")
    assert console.index("ensure_nvidia_drv || exit 1") < console.index("nvidia-xconfig --"), "no driver check"
    assert console.index("systemctl disable --now lightdm") < reset, "LightDM's Xorg can stay up"
    branch = re.search(r"\bif dcvgladmin status\b.*?\n\s*fi\b", console, re.S)  # up to the branch's own fi
    assert branch and re.search(r"^\s*exit 1\b", branch.group(0), re.M), "no exit 1 while DCV-GL stays enabled"
    assert console.index("dcvgladmin disable") < branch.start(), "the status check comes before dcvgladmin disable"
    assert branch.end() < reset, "the check comes after GDM starts"
    assert "dcvgladmin enable" not in console, "the console turns DCV-GL on"


def test_docker_group_is_added_before_the_console_login():
    """GDM's automatic login starts in gl.sh console."""
    setup = code_only(SETUP.read_text())
    assert setup.index("usermod -aG docker") < setup.index("gl.sh console"), "ubuntu joins docker after the login"


def test_console_ready_skips_a_virtual_session(box):
    box.write_env(DCV_SESSION="virtual")
    r = box.sh('desktop_console_ready; echo "rc=$?"')
    assert r.stdout.strip() == "rc=0" and "pgrep" not in box.calls_text() and "xhost" not in box.calls_text()


def test_console_not_ready_is_reset_once_and_can_recover(box):
    """Xfce stopped before its autostart (the failsafe dialog)."""
    with _X0() as x11:
        r = _ready(box, x11, FAKE_ON_GDM_START=f"touch {box.tmp}/up/xfce4-panel {box.tmp}/up/dcvagentlauncher")
    assert r.stdout.strip() == "rc=0 miss=[]", r.stdout + r.stderr
    calls, log = box.calls_text(), box.log.read_text()
    order = [
        calls.index(x)
        for x in (
            "dcv close-session desktop",
            "systemctl stop gdm3",
            "loginctl terminate-user ubuntu",
            "systemctl start gdm3",
            "dcv create-session --type console",
        )
    ]
    assert order == sorted(order), calls
    assert calls.count("loginctl terminate-user ubuntu") == 1
    assert "console session not ready after 0 s (Xfce did not reach its panel: no xfce4-panel for ubuntu)" in log
    assert "console session ready after the console reset" in log and "WARNING" not in log


@pytest.mark.parametrize(
    "up,miss",
    [
        ((), "Xfce did not reach its panel: no xfce4-panel for ubuntu"),
        (("xfce4-panel",), "no DCV agent for ubuntu: neither dcvagentlauncher nor dcvagent runs"),
    ],
)
def test_console_still_not_ready_warns_with_the_check_and_diagnostics(box, up, miss):
    _up(box, *up)
    with _X0() as x11:
        r = _ready(box, x11)
    assert r.stdout.strip() == f"rc=1 miss=[{miss}]", r.stdout + r.stderr
    calls, log = box.calls_text(), box.log.read_text()
    assert calls.count("loginctl terminate-user ubuntu") == 1  # one reset, not a loop
    assert "console X :0: xhost does not list SI:localuser:dcv (diagnostic only)" in log
    warning = f"WARNING: DCV console session not ready: {miss} — it may still work"
    assert warning in log and log.index("diagnostics (console not ready)") < log.index(warning)
    assert "FAIL" not in log  # bin/desktop.sh gives up on a PHASE line with FAIL


@needs_jq
def test_console_not_ready_is_not_reset_under_a_connected_client(box):
    with _X0() as x11:
        r = _ready(box, x11, FAKE_NCONN="1")
    assert r.stdout.strip().startswith("rc=1 miss=[Xfce did not reach its panel"), r.stdout + r.stderr
    assert "terminate-user" not in box.calls_text() and "close-session" not in box.calls_text()
    assert "while a DCV client is connected — not resetting it" in box.log.read_text()


def test_console_ready_after_a_reset_that_fell_back_is_the_virtual_session(box):
    """The reset's own session creation can end in the virtual fallback."""
    with _X0() as x11:
        r = box.sh(
            'desktop_console_ready; echo "rc=$? miss=[$DESKTOP_CONSOLE_MISS] $(desktop_session_type)"',
            PAI_X11_DIR=x11,
            FAKE_XORG=GDM_XORG,
            FAKE_CONSOLE_FAIL="1",
        )
    assert r.stdout.strip() == "rc=0 miss=[] virtual", r.stdout + r.stderr
    log = box.log.read_text()
    assert "falling back to a virtual session" in log and "WARNING: DCV console session not ready" not in log
    assert box.calls_text().count("loginctl terminate-user ubuntu") == 1  # no second reset


def _session_ensure(box):
    """session-ensure.sh on the box with DCV_AUTH=none and ubuntu's Xorg on :0."""
    box.write_env(DCV_AUTH="none")
    with _X0() as x11:
        return subprocess.run(
            ["bash", str(DESKTOP / "session-ensure.sh")],
            capture_output=True,
            text=True,
            timeout=60,
            env={**box.env, "PAI_X11_DIR": x11, "FAKE_XORG": GDM_XORG},
        )


@pytest.mark.parametrize(
    "up,note",
    [
        (("xfce4-panel", "dcvagentlauncher"), ""),
        ((), " — console session not ready: Xfce did not reach its panel: no xfce4-panel for ubuntu"),
    ],
)
def test_session_ensure_checks_the_console_before_ready(box, up, note):
    """Every later boot. DESKTOP READY comes either way, as bin/desktop.sh waits for it."""
    _up(box, *up)
    r = _session_ensure(box)
    assert r.returncode == 0, r.stdout + r.stderr
    log = box.log.read_text()
    ready = (
        f"DESKTOP READY (boot boot-b, console session{note}; mounts, guards and session restored; "
        "DCV_AUTH=none: no DCV login)"
    )
    assert ready in log, log
    if note:
        assert log.index("WARNING: DCV console session not ready") < log.index("DESKTOP READY")
    else:
        assert "WARNING" not in log and "terminate-user" not in box.calls_text()


def test_session_ensure_leaves_the_first_setup_its_own_check(box):
    """The setup checks the console and writes READY itself, so the console is reset at most once."""
    (box.run / "setup-running").touch()
    r = _session_ensure(box)  # Xfce never reaches its panel: a console check would reset the console
    assert r.returncode == 0, r.stdout + r.stderr
    calls = box.calls_text()
    assert "dcv create-session --type console" in calls
    assert "xfce4-panel" not in calls and "terminate-user" not in calls, calls
    assert "DESKTOP READY" not in box.log.read_text()


def test_setup_ready_line_carries_the_auth_note():
    """bin/desktop.sh reads the DCV login from the note (test_desktop_auth.py)."""
    (line,) = [l for l in code_only(SETUP.read_text()).splitlines() if "DESKTOP READY" in l]
    assert "$(desktop_auth_note)" in line, line


# --- the in-session OpenGL check (desktop_setup.sh gl_session_check) ----------------------------------------------
NVIDIA_RENDERER = "NVIDIA L4/PCIe/SSE2"
VIRTUAL_JSON = (
    '{"id": "desktop", "type": "virtual", "x11-display": ":1", "x11-authority": "/run/user/1000/dcv/desktop.xauth"}'
)


def _gl_check(box, session_type: str, dcv_gl: str, glxinfo: bool = True, **extra):
    """desktop_setup.sh's gl_session_check. `dcv describe-session` prints FAKE_DCV_JSON, glxinfo prints FAKE_GLX and
    FAKE_GLX_ERR (stderr)."""
    m = re.search(r"^gl_session_check\(\) \{\n.*?^\}\n", SETUP.read_text(), re.S | re.M)
    assert m, "gl_session_check() not found in desktop_setup.sh"
    write_exe(
        box.stubs,
        "dcv",
        f'echo "dcv $*" >> {box.calls}\n'
        '[ "$1 $3" = "describe-session --json" ] && printf "%s" "${FAKE_DCV_JSON:-}"; exit 0\n',
    )
    if glxinfo:
        write_exe(
            box.stubs,
            "glxinfo",
            f'echo "glxinfo $* DISPLAY=$DISPLAY XAUTHORITY=$XAUTHORITY" >> {box.calls}\n'
            'printf "%b" "${FAKE_GLX:-}"; printf "%b" "${FAKE_GLX_ERR:-}" >&2\n',
        )
    write_exe(box.stubs, "dcvgladmin", f'echo "dcvgladmin $*" >> {box.calls}\n')
    write_exe(box.stubs, "sleep", f'echo "sleep $*" >> {box.calls}\n')
    script = (
        m.group(0) + f"U=ubuntu SESSION_TYPE={session_type} DCV_GL={dcv_gl}\n"
        f"virtual_display() {{ echo virtual_display >> {box.calls}; }}\n"
        'phase() { echo "[PHASE] $1" >> "$LOG"; }\ngl_session_check'
    )
    return box.sh(script, **extra)


@needs_jq
@pytest.mark.parametrize("renderer,disabled", [(NVIDIA_RENDERER, False), ("llvmpipe (LLVM 15.0.7, 256 bits)", True)])
def test_gl_check_reads_the_virtual_sessions_display_from_dcv(box, renderer, disabled):
    """Xdcv takes -displayfd, no :N. Only a renderer that was read and is not NVIDIA disables DCV-GL and the greeter's
    X server."""
    r = _gl_check(box, "virtual", "1", FAKE_DCV_JSON=VIRTUAL_JSON, FAKE_GLX=f"OpenGL renderer string: {renderer}\\n")
    assert r.returncode == 0, r.stderr
    calls, log = box.calls_text(), box.log.read_text()
    assert "dcv describe-session desktop --json" in calls
    assert "glxinfo -B DISPLAY=:1 XAUTHORITY=/run/user/1000/dcv/desktop.xauth" in calls
    assert f"OpenGL renderer in the virtual session (:1): {renderer}" in log
    assert ("virtual_display" in calls) is disabled
    assert ("WARNING: DCV-GL renderer is" in log) is disabled
    if disabled:
        assert log.index("OpenGL renderer in the virtual session") < log.index("WARNING: DCV-GL renderer is")
        assert "disabled DCV-GL and stopped the GDM3 greeter's X server (software OpenGL)" in log
    assert "sleep" not in calls


def test_gl_check_waits_for_the_display_only_so_long_and_then_leaves_dcv_gl_alone(box):
    r = _gl_check(box, "virtual", "1", FAKE_DCV_JSON='{"id": "desktop", "type": "virtual"}', GL_CHECK_WAIT_S="10")
    assert r.returncode == 0, r.stderr
    calls, log = box.calls_text(), box.log.read_text()
    assert calls.count("dcv describe-session desktop --json") == 3 and calls.count("sleep 5") == 2, calls
    assert (
        "GL check skipped: no X display for the virtual session after 10 s (no x11-display in dcv describe-session "
        "desktop --json) — DCV-GL left as is"
    ) in log
    assert "glxinfo" not in calls and "dcvgladmin" not in calls and "virtual_display" not in calls


@needs_jq
def test_gl_check_skips_with_glxinfos_error_when_no_renderer_was_read(box):
    """glxinfo's stderr goes on one line, without the FAIL that the launcher stops on."""
    r = _gl_check(
        box,
        "virtual",
        "1",
        FAKE_DCV_JSON=VIRTUAL_JSON,
        FAKE_GLX_ERR="Error: unable to open display :1\\nFAILED to connect\\n",
    )
    assert r.returncode == 0, r.stderr
    calls, log = box.calls_text(), box.log.read_text()
    phase = [l for l in log.splitlines() if "GL check skipped" in l]
    assert len(phase) == 1, log
    assert (
        "GL check skipped: glxinfo gave no OpenGL renderer on :1 (virtual session) — DCV-GL left as is: "
        "Error: unable to open display :1 failED to connect"
    ) in phase[0]
    assert "FAIL" not in log and "dcvgladmin" not in calls and "virtual_display" not in calls


def test_gl_check_falls_back_to_the_console_xorg(box):
    """A console session does not wait for x11-display. DCV-GL is not touched."""
    with _X0() as x11:
        r = _gl_check(
            box,
            "console",
            "0",
            FAKE_DCV_JSON='{"id": "desktop", "type": "console"}',
            PAI_X11_DIR=x11,
            FAKE_XORG="ubuntu /usr/lib/xorg/Xorg vt1 -displayfd 3 -auth /run/user/1000/gdm/Xauthority",
            FAKE_GLX=f"OpenGL renderer string: {NVIDIA_RENDERER}\\n",
        )
    assert r.returncode == 0, r.stderr
    calls = box.calls_text()
    assert "glxinfo -B DISPLAY=:0 XAUTHORITY=/run/user/1000/gdm/Xauthority" in calls
    assert f"OpenGL renderer in the console session (:0): {NVIDIA_RENDERER}" in box.log.read_text()
    assert "sleep" not in calls and "dcvgladmin" not in calls and "virtual_display" not in calls


@needs_jq
def test_gl_check_without_glxinfo_is_skipped(box):
    if shutil.which("glxinfo", path="/usr/bin:/bin"):
        pytest.skip("this machine has glxinfo on the stub PATH")
    r = _gl_check(box, "virtual", "1", glxinfo=False, FAKE_DCV_JSON=VIRTUAL_JSON)
    assert r.returncode == 0, r.stderr
    assert "GL check skipped: no glxinfo (mesa-utils) — DCV-GL left as is" in box.log.read_text()
    assert "dcvgladmin" not in box.calls_text() and "virtual_display" not in box.calls_text()


def test_virtual_display_stops_the_display_managers_and_dcv_gl(box):
    """The greeter's X server is open to every local user for DCV-GL. A stale NVIDIA xorg.conf moves aside."""
    conf = box.tmp / "xorg.conf"
    conf.write_text('Section "Device"\n    Driver         "nvidia"\nEndSection\n')
    vd = re.search(r"^virtual_display\(\) \{\n.*?^\}\n", SETUP.read_text(), re.S | re.M).group(0)
    write_exe(box.stubs, "dcvgladmin", f'echo "dcvgladmin $*" >> {box.calls}\n')
    r = box.sh(vd.replace("/etc/X11/xorg.conf", str(conf)) + "phase() { :; }\nvirtual_display")
    assert r.returncode == 0, r.stderr
    calls = box.calls_text()
    for dm in ("gdm3", "lightdm"):
        assert f"systemctl disable --now {dm}" in calls and f"systemctl mask {dm}" in calls, dm
    assert "dcvgladmin disable" in calls
    assert not conf.exists() and (box.tmp / "xorg.conf.pai-disabled").exists()


def test_session_creation_takes_one_lock(box):
    """The stub locks the shared file description as util-linux flock does."""
    write_exe(
        box.stubs,
        "flock",
        """\
        import fcntl, sys, time
        w, fd = float(sys.argv[2]), int(sys.argv[3])
        end = time.time() + w
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); sys.exit(0)
            except BlockingIOError:
                if time.time() > end: sys.exit(1)
                time.sleep(0.05)
        """,
        shebang="#!/usr/bin/env -S python3 -I\n",
    )
    write_exe(
        box.stubs,
        "dcv",
        f"""\
        echo "dcv $*" >> {box.calls}
        case "$1" in
          describe-session) [ -e {box.tmp}/session ] ;;
          create-session) sleep 0.5; touch {box.tmp}/session ;;
          *) exit 0 ;;
        esac
        """,
    )
    code = bash_script('set -uo pipefail; . "$1"; desktop_env_ok || exit 99; desktop_ensure_session')
    with _X0() as x11:
        env = {**box.env, "PAI_X11_DIR": x11, "FAKE_XORG": GDM_XORG}
        procs = [
            subprocess.Popen(
                ["bash", code, str(LIB)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            for _ in range(3)
        ]
        assert all(p.wait(timeout=60) == 0 for p in procs), [p.stderr.read() for p in procs]
    assert box.calls_text().count("dcv create-session") == 1


# --- gl.sh virtual-gl (DCV_SESSION=virtual DCV_GL=1): a GDM3 greeter on the GPU Xorg ------------------------------
@pytest.fixture
def gl_vgl(box):
    """gl.sh virtual-gl with /etc/X11 and /etc/gdm3 under tmp. run(**env) runs it with GDM's greeter Xorg on :0."""
    x11, gdm, dcvdir, drv = box.tmp / "etc-X11", box.tmp / "gdm3", box.tmp / "dcv", box.tmp / "drivers"
    for d in (x11, gdm / "Prime", dcvdir, drv):
        d.mkdir(parents=True)
    (gdm / "Prime/Default").write_text("#!/bin/sh\nexit 0\n")
    (drv / "nvidia_drv.so").write_text("")
    for n in ("nice-dcv-gl_2026.0.1234-1_amd64.ubuntu2204.deb", "nice-dcv-gltest_2026.0.400-1_amd64.ubuntu2204.deb"):
        (dcvdir / n).write_text("")
    conf = x11 / "xorg.conf"
    write_exe(box.stubs, "dpkg", '[ "$1 $2" = "-s gdm3" ] && [ -n "${FAKE_GDM3_INSTALLED:-}" ]\n')
    write_exe(box.stubs, "apt-get", f'echo "apt-get $*" >> {box.calls}\n')
    write_exe(
        box.stubs,
        "nvidia-xconfig",
        f"""\
        echo "nvidia-xconfig $*" >> {box.calls}
        for a; do case "$a" in --output-xconfig=*) out="${{a#*=}}" ;; esac; done
        for f in "$out" {x11}/XF86Config*; do [ -e "$f" ] && echo "nvidia-xconfig found an input file: $f" >> {box.calls}; done
        [ -n "${{FAKE_XCONFIG_FAIL:-}}" ] && exit 1
        printf 'Section "Device"\\n    Driver         "nvidia"\\n    BusID          "PCI:49:0:0"\\nEndSection\\n' > "$out"
        """,
    )
    write_exe(
        box.stubs,
        "dcvgladmin",
        f'echo "dcvgladmin $*" >> {box.calls}\n'
        '[ "$1" = enable ] && [ -n "${FAKE_GL_ENABLE_FAIL:-}" ] && exit 1; exit 0\n',
    )
    write_exe(box.stubs, "dcvgldiag", 'echo "Test 1: PASS"\n')
    write_exe(
        box.stubs,
        "dcvxgrantaccessinstaller",
        f'echo "dcvxgrantaccessinstaller $*" >> {box.calls}\n'
        f'printf "# BEGIN-DCV\\ndcvxgrantaccess\\n# END-DCV\\n" >> {gdm}/Prime/Default\n',
    )
    write_exe(
        box.stubs, "pgrep", '[ "$*" = "-x Xorg" ] && [ -z "${FAKE_NO_XORG:-}" ] && { echo 4100; exit 0; }; exit 1\n'
    )
    write_exe(box.stubs, "sleep", f'echo "sleep $*" >> {box.calls}\n')

    def run(**extra):
        with _X0() as sock:
            env = {
                **box.env,
                "PAI_XORG_CONF": str(conf),
                "PAI_GDM_DIR": str(gdm),
                "PAI_NV_DRV_DIRS": str(drv),
                "PAI_DCVX": str(box.stubs / "dcvxgrantaccessinstaller"),
                "PAI_X11_DIR": sock,
                "FAKE_XORG": "gdm /usr/lib/xorg/Xorg vt1 -displayfd 3 -auth /run/user/128/gdm/Xauthority -nolisten tcp",
                "FAKE_XHOST": "access control enabled, only authorized clients can connect\\nLOCAL:\\nSI:localuser:gdm\\n",
                "GL_XHOST_WAIT_S": "0",
                **extra,
            }
            return subprocess.run(
                ["bash", str(DESKTOP / "gl.sh"), "virtual-gl", str(dcvdir)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )

    return types.SimpleNamespace(run=run, conf=conf, x11=x11, gdm=gdm, dcvdir=dcvdir, box=box)


def test_virtual_gl_runs_a_gdm3_greeter_in_dcvs_documented_order(gl_vgl):
    """GDM3 with Wayland off and no automatic login."""
    box = gl_vgl.box
    gl_vgl.conf.write_text("console conf\n")
    (gl_vgl.x11 / "XF86Config").write_text("stale\n")
    r = gl_vgl.run()
    assert r.returncode == 0, r.stdout + r.stderr
    calls = box.calls_text()
    steps = (
        "install --no-install-recommends gdm3 xserver-xorg mesa-utils",
        "systemctl disable --now lightdm",
        "systemctl mask lightdm",
        "nvidia-xconfig --preserve-busid",
        f"install {gl_vgl.dcvdir}/nice-dcv-gl_",
        "dcvxgrantaccessinstaller install",
        "systemctl set-default graphical.target",
        "systemctl enable gdm3",
        "systemctl stop gdm3",
        "dcvgladmin disable",
        "dcvgladmin enable",
        "systemctl start gdm3",
        "xhost DISPLAY=:0 XAUTHORITY=/run/user/128/gdm/Xauthority",
    )
    at = [calls.index(s) for s in steps]
    assert at == sorted(at), calls
    assert "lightdm" not in "".join(l for l in calls.splitlines(True) if l.startswith("apt-get"))
    assert f"nvidia-xconfig --preserve-busid --enable-all-gpus --output-xconfig={gl_vgl.conf}\n" in calls
    assert "found an input file" not in calls and "connected-monitor" not in calls
    assert (gl_vgl.x11 / "xorg.conf.pai-prev").read_text() == "console conf\n"
    assert not (gl_vgl.x11 / "XF86Config").exists()
    assert (gl_vgl.x11 / "default-display-manager").read_text() == "/usr/sbin/gdm3\n"
    custom = (gl_vgl.gdm / "custom.conf").read_text()
    assert "\nWaylandEnable=false\n" in custom and "AutomaticLogin" not in custom and "TimedLogin" not in custom
    assert "X :0: xhost lists LOCAL:" in r.stdout and "WARNING" not in r.stdout, r.stdout


def test_virtual_gl_warns_when_the_x_server_does_not_list_local(gl_vgl):
    """DCV's post-installation check only warns, as the setup checks the renderer in the session again."""
    r = gl_vgl.run(
        FAKE_XHOST="access control enabled, only authorized clients can connect\\nSI:localuser:gdm\\n",
        GL_XHOST_WAIT_S="10",
        FAKE_GDM3_INSTALLED="1",
    )
    assert r.returncode == 0, r.stdout + r.stderr
    calls = gl_vgl.box.calls_text()
    assert calls.count("xhost DISPLAY=:0") == 3 and calls.count("sleep 5") == 2, calls
    assert (
        "[gl] WARNING: X :0: xhost does not list LOCAL: (DCV post-installation check for GPU sharing) — OpenGL in "
        "the virtual session may stay software-rendered: access control enabled"
    ) in r.stdout
    assert "install --no-install-recommends gdm3" not in calls  # already installed
    assert "dcvxgrantaccessinstaller install" in calls  # the hooks are written again all the same


@pytest.mark.parametrize(
    "env,message,started",
    [
        ({"FAKE_GL_ENABLE_FAIL": "1"}, "[gl] FAIL: dcvgladmin enable", False),
        ({"FAKE_NO_XORG": "1"}, "[gl] FAIL: the GPU Xorg (GDM3 greeter) did not start", True),
    ],
)
def test_virtual_gl_fails_so_the_setup_falls_back(gl_vgl, env, message, started):
    r = gl_vgl.run(**env)
    assert r.returncode == 1 and message in r.stdout, r.stdout + r.stderr
    assert ("systemctl start gdm3" in gl_vgl.box.calls_text()) is started


def test_virtual_gl_puts_the_old_xorg_conf_back_when_nvidia_xconfig_fails(gl_vgl):
    gl_vgl.conf.write_text("console conf\n")
    r = gl_vgl.run(FAKE_XCONFIG_FAIL="1")
    assert r.returncode == 1 and "[gl] FAIL: nvidia-xconfig" in r.stdout, r.stdout + r.stderr
    assert gl_vgl.conf.read_text() == "console conf\n" and not (gl_vgl.x11 / "xorg.conf.pai-prev").exists()
    assert "dcvgladmin" not in gl_vgl.box.calls_text()


def _channels(box, *names):
    d = box.tmp / "home/.config/xfce4/xfconf/xfce-perchannel-xml"
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / n).write_text("<channel/>\n")
    return d


def test_console_reset_ends_ubuntus_user_manager_before_gdm_starts(box):
    """A plain restart keeps xfconfd's cached channels, and xfconfd may write them back on the way out."""
    _channels(box, "xfce4-session.xml", "xfce4-screensaver.xml", "xfce4-power-manager.xml", "xfce4-panel.xml")
    (box.tmp / "user-active").write_text("2")  # user@1000 is deactivating for two reads
    (box.tmp / "xfconfd-left").write_text("1")  # and xfconfd outlives it by one check
    r = box.sh("desktop_console_reset", PAI_USER_STOP_WAIT_S="5")
    assert r.returncode == 0, r.stderr
    calls = box.calls_text()
    stop, end = calls.index("systemctl stop gdm3"), calls.index("loginctl terminate-user ubuntu")
    polls = [m.start() for m in re.finditer(r"^systemctl show -p ActiveState --value user@1000\.service$", calls, re.M)]
    xf = [m.start() for m in re.finditer(r"^pgrep -u ubuntu -x xfconfd$", calls, re.M)]
    start = calls.index("systemctl start gdm3")
    assert stop < end < polls[0] and len(polls) == 4 and polls[-1] < start, calls
    assert len(xf) == 2 and polls[2] < xf[0] and xf[-1] < start, calls
    # the channel that xfconfd wrote back is gone too
    assert "gdm3 starts with channels: xfce4-panel.xml \n" in calls
    assert "pkill" not in calls and "restart gdm3" not in calls and "is-active" not in calls


def test_console_reset_waits_for_the_user_only_so_long(box):
    (box.tmp / "user-active").write_text("99")
    t0 = time.monotonic()
    r = box.sh("desktop_console_reset", PAI_USER_STOP_WAIT_S="2")
    assert r.returncode == 0 and time.monotonic() - t0 < 10, r.stderr
    calls = box.calls_text()
    assert calls.count("systemctl show -p ActiveState --value user@1000.service") == 3
    warning = "WARNING: console reset: ubuntu has not ended after 2 s (user@1000.service: deactivating)"
    assert warning in calls and calls.index(warning) < calls.index("systemctl start gdm3")  # logger


def test_console_reset_keeps_ubuntus_processes_while_the_desktop_is_busy(box):
    """terminate-user ends every process of ubuntu: tmux and nohup jobs, docker run clients."""
    _channels(box, "xfce4-session.xml", "xfce4-panel.xml")
    r = box.sh("desktop_console_reset", FAKE_SSHD="4242")
    assert r.returncode == 0, r.stderr
    calls = box.calls_text()
    assert "terminate-user" not in calls and "pkill -u ubuntu -x xfconfd" in calls
    assert (
        calls.index("systemctl stop gdm3")
        < calls.index("pkill -u ubuntu -x xfconfd")
        < calls.index("systemctl start gdm3")
    )
    assert "gdm3 starts with channels: xfce4-panel.xml \n" in calls
    assert "console reset: the desktop is busy (SSH session (sshd pid 4242)" in calls  # logger


# --- gl.sh xorg (desktop-xorg.service): the console xorg.conf follows the GPU at every boot --------------------
# GNU sed -i for xorg_headless's two forms ("/re/d; /re/d" and "/re/a\TEXT") on a test machine without GNU sed (macOS)
_GNU_SED_I = r"""
import os, re, sys
args = sys.argv[1:]
if args[:1] != ["-i"]:
    os.execv(os.environ["REAL_SED"], ["sed", *args])
script, path = args[1], args[2]
lines = open(path).read().splitlines()
m = re.fullmatch(r"/((?:[^/\\]|\\.)*)/a\\(.*)", script, re.S)
if m:
    rx, text, out = re.compile(m.group(1)), m.group(2).replace("\\n", "\n"), []
    for line in lines:
        out.append(line)
        if rx.search(line):
            out.extend(text.split("\n"))
else:
    rxs = [re.compile(re.fullmatch(r"/(.*)/d", c.strip()).group(1)) for c in script.split(";")]
    out = [line for line in lines if not any(r.search(line) for r in rxs)]
open(path, "w").write("".join(line + "\n" for line in out))
"""


def _nvidia_conf(busids: list[str]) -> str:
    """What `nvidia-xconfig --enable-all-gpus --connected-monitor=DFP-0` writes: a Device and a Screen per GPU."""
    return "".join(
        f'Section "Device"\n    Identifier     "Device{i}"\n    Driver         "nvidia"\n'
        f'    VendorName     "NVIDIA Corporation"\n    BusID          "{b}"\nEndSection\n\n'
        f'Section "Screen"\n    Identifier     "Screen{i}"\n    Device         "Device{i}"\n'
        f'    Option         "ConnectedMonitor" "DFP-0"\n    SubSection     "Display"\n        Depth       24\n'
        f"    EndSubSection\nEndSection\n\n"
        for i, b in enumerate(busids)
    )


def _console_conf(busids: list[str], virtual: str = "3840 2160") -> str:
    """The xorg.conf gl.sh console leaves: nvidia-xconfig's file plus xorg_headless's options and virtual screen."""
    conf = _nvidia_conf(busids)
    conf = conf.replace(
        'Section "Device"\n',
        'Section "Device"\n    Option         "HardDPMS" "false"\n'
        '    Option         "AllowEmptyInitialConfiguration" "True"\n',
    )
    conf = conf.replace(
        'Section "Screen"\n', 'Section "Screen"\n    Option         "ModeValidation" "AllowNonEdidModes"\n'
    )
    return conf.replace('SubSection     "Display"\n', f'SubSection     "Display"\n        Virtual     {virtual}\n')


@pytest.fixture
def gl_xorg(box):
    """gl.sh xorg with /etc/X11/xorg.conf under tmp. The GPUs are FAKE_GPUS, nvidia-smi's bus IDs FAKE_SMI_BUS."""
    x11 = box.tmp / "etc-X11"
    x11.mkdir()
    conf = x11 / "xorg.conf"
    dev = (
        'Section "Device"\\n    Identifier     "Device%d"\\n    Driver         "nvidia"\\n'
        '    VendorName     "NVIDIA Corporation"\\n    BusID          "%s"\\nEndSection\\n\\n'
    )
    scr = (
        'Section "Screen"\\n    Identifier     "Screen%d"\\n    Device         "Device%d"\\n'
        '    Option         "ConnectedMonitor" "DFP-0"\\n    SubSection     "Display"\\n        Depth       24\\n'
        "    EndSubSection\\nEndSection\\n\\n"
    )
    write_exe(
        box.stubs,
        "nvidia-xconfig",
        f"""\
        case "$*" in
          *--query-gpu-info*) echo "nvidia-xconfig $*" >> {box.calls}
                              [ -n "${{FAKE_NOINFO:-}}" ] && exit 1
                              echo "Number of GPUs: $(echo ${{FAKE_GPUS:-}} | wc -w | tr -d ' ')"; n=0
                              for b in ${{FAKE_GPUS:-}}; do
                                printf '\\nGPU #%d:\\n  Name      : NVIDIA L4\\n  UUID      : GPU-0\\n  PCI BusID : %s\\n\\n  Number of Display Devices: 0\\n' "$n" "$b"
                                n=$((n + 1))
                              done; exit 0 ;;
        esac
        echo "nvidia-xconfig $*" >> {box.calls}
        for a; do case "$a" in --output-xconfig=*) out="${{a#*=}}" ;; esac; done
        for f in "$out" {x11}/XF86Config*; do [ -e "$f" ] && echo "nvidia-xconfig found an input file: $f" >> {box.calls}; done
        [ -n "${{FAKE_XCONFIG_FAIL:-}}" ] && exit 1
        : > "$out"; n=0
        for b in ${{FAKE_GPUS:-}}; do printf '{dev}{scr}' "$n" "$b" "$n" "$n" >> "$out"; n=$((n + 1)); done
        """,
    )
    write_exe(
        box.stubs,
        "nvidia-smi",
        'case "$*" in *pci.bus_id*) [ -n "${FAKE_SMI_BUS:-}" ] || exit 9\n'
        '  printf "%b" "$FAKE_SMI_BUS"; exit 0 ;; esac; printf "%b" "${FAKE_GPU:-0}\\n"\n',
    )
    real_sed = shutil.which("sed", path="/usr/bin:/bin")
    # real_sed: the same lookup in the same PATH
    sed = subprocess.run(["sed", "--version"], env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    if sed.returncode != 0 or "GNU" not in sed.stdout:
        (box.stubs / "gnu_sed_i.py").write_text(_GNU_SED_I)
        write_exe(box.stubs, "sed", f'exec python3 -I {box.stubs}/gnu_sed_i.py "$@"\n')

    def run(text: str | None, *args: str, **extra):
        if text is not None:
            conf.write_text(text)
        env = {**box.env, "PAI_XORG_CONF": str(conf), "REAL_SED": real_sed, **extra}
        return subprocess.run(
            ["bash", str(DESKTOP / "gl.sh"), "xorg", *args], env=env, capture_output=True, text=True, timeout=60
        )

    return types.SimpleNamespace(run=run, conf=conf, x11=x11, box=box)


def test_gl_xorg_rewrites_a_stale_busid_fresh_before_gdm(gl_xorg):
    """A persistent desktop started as another type. No old file may be nvidia-xconfig's input, as --preserve-busid
    would keep its BusID."""
    box = gl_xorg.box
    box.write_env(DCV_MAX_RES="2560x1600")
    (gl_xorg.x11 / "XF86Config-4").write_text("stale\n")
    old = _console_conf(["PCI:49:0:0"])
    r = gl_xorg.run(old, FAKE_GPUS="PCI:0:30:0")
    assert r.returncode == 0, r.stdout + r.stderr
    calls = box.calls_text()
    assert (
        f"nvidia-xconfig --preserve-busid --enable-all-gpus --connected-monitor=DFP-0 --output-xconfig={gl_xorg.conf}"
        in calls
    )
    assert "found an input file" not in calls, calls
    new = gl_xorg.conf.read_text()
    assert re.findall(r'BusID +"([^"]+)"', new) == ["PCI:0:30:0"]
    assert re.findall(r"^ *Virtual +(\d+ \d+)$", new, re.M) == ["2560 1600"]
    for opt in (
        '"HardDPMS" "false"',
        '"AllowEmptyInitialConfiguration" "True"',
        '"ModeValidation" "AllowNonEdidModes, ',
    ):
        assert new.count(opt) == 1, opt
    assert (gl_xorg.x11 / "xorg.conf.pai-prev").read_text() == old
    assert not (gl_xorg.x11 / "XF86Config-4").exists()
    assert "gl.sh xorg: the GPUs changed (1 → 1; BusID PCI:49:0:0 → PCI:0:30:0) — rewrote" in box.log.read_text()


def test_gl_xorg_leaves_a_matching_conf_alone(gl_xorg):
    old = _console_conf(["PCI:49:0:0"], virtual="2560 1440")
    r = gl_xorg.run(old, FAKE_GPUS="PCI:49:0:0")
    assert r.returncode == 0 and "matches the GPUs (PCI:49:0:0) — unchanged" in r.stdout, r.stdout + r.stderr
    assert gl_xorg.conf.read_text() == old and not (gl_xorg.x11 / "xorg.conf.pai-prev").exists()
    assert "--output-xconfig" not in gl_xorg.box.calls_text()


def test_gl_xorg_rewrites_when_the_gpu_count_changes_and_keeps_the_virtual_screen(gl_xorg):
    """Without DCV_MAX_RES the conf's virtual screen stays."""
    r = gl_xorg.run(_console_conf(["PCI:49:0:0"], virtual="2560 1440"), FAKE_GPUS="PCI:49:0:0 PCI:50:0:0")
    assert r.returncode == 0, r.stdout + r.stderr
    new = gl_xorg.conf.read_text()
    assert re.findall(r'BusID +"([^"]+)"', new) == ["PCI:49:0:0", "PCI:50:0:0"]
    assert re.findall(r"^ *Virtual +(\d+ \d+)$", new, re.M) == ["2560 1440"] * 2
    assert "the GPUs changed (1 → 2;" in gl_xorg.box.log.read_text()


@pytest.mark.parametrize(
    "smi,rewritten",
    [
        ("00000000:31:00.0\\n", False),  # hex 0x31 = PCI:49:0:0, as in the conf
        ("00000000:00:1E.0\\n", True),  # PCI:0:30:0
    ],
)
def test_gl_xorg_falls_back_to_nvidia_smis_bus_id(gl_xorg, smi, rewritten):
    old = _console_conf(["PCI:49:0:0"])
    r = gl_xorg.run(old, FAKE_NOINFO="1", FAKE_SMI_BUS=smi, FAKE_GPUS="PCI:0:30:0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (gl_xorg.conf.read_text() != old) is rewritten
    if rewritten:
        assert re.findall(r'BusID +"([^"]+)"', gl_xorg.conf.read_text()) == ["PCI:0:30:0"]


def test_gl_xorg_without_a_gpu_or_nvidia_xconfig_keeps_the_conf(gl_xorg):
    old = _console_conf(["PCI:49:0:0"])
    r = gl_xorg.run(old, FAKE_NOINFO="1")  # no bus id from either tool
    assert r.returncode == 1 and gl_xorg.conf.read_text() == old
    assert "WARNING: gl.sh xorg: cannot read the GPUs' bus IDs" in gl_xorg.box.log.read_text()
    r = gl_xorg.run(old, FAKE_GPUS="PCI:0:30:0", FAKE_XCONFIG_FAIL="1")  # the old file goes back
    assert r.returncode == 1 and gl_xorg.conf.read_text() == old, r.stdout + r.stderr
    assert "WARNING: gl.sh xorg: nvidia-xconfig failed — kept" in gl_xorg.box.log.read_text()


def test_gl_xorg_does_nothing_unless_the_desktop_is_console(gl_xorg):
    gl_xorg.box.write_env(DCV_SESSION="virtual")
    old = _console_conf(["PCI:49:0:0"])
    r = gl_xorg.run(old, FAKE_GPUS="PCI:0:30:0")
    assert r.returncode == 0 and "nothing to do" in r.stdout and gl_xorg.conf.read_text() == old, r.stdout + r.stderr
    assert "nvidia-xconfig" not in gl_xorg.box.calls_text()


def test_desktop_xorg_unit_holds_up_gdm_only_so_long():
    """GDM, the session and the idle watcher wait for it at every boot, and a oneshot has no start timeout by
    default."""
    t = re.search(r"^TimeoutStartSec=(\d+)$", (DESKTOP / "units/desktop-xorg.service").read_text(), re.M)
    assert t and int(t.group(1)) <= 300, "no bounded start"


def _units(text: str, verb: str) -> set[str]:
    """Units a `systemctl <verb> …` line or a `for u in …; do systemctl <verb> "$u"` loop of `text` names."""
    m = re.search(rf'for u in ([^;]+); do\n\s*systemctl {verb} "\$u"', text) or re.search(
        rf"systemctl {verb} ((?:desktop-\S+ (?:\\\n\s*)?)+)", text
    )
    assert m, verb
    return set(m.group(1).replace("\\\n", " ").split())


def test_every_desktop_unit_is_enabled_by_the_setup_and_handled_by_the_image():
    """The units hold the billing guards (hard limit, idle stop) and the secret deletes at stop."""
    installable = {
        p.name for p in checkout_files(DESKTOP / "units", recursive=False) if "\n[Install]\n" in p.read_text()
    }
    assert _units(_lib_function("desktop_units_apply"), "enable") == installable
    setup = code_only(SETUP.read_text())
    assert re.search(r"^desktop_units_apply --session\b", setup, re.M), "the setup does not install the units"
    text = DESKTOP_SH.read_text()
    restore = text.split("RESTORE='", 1)[1].split("'", 1)[0]
    assert _units(heredoc(text, "IMAGE_CLEAN", "CLEAN"), "disable") == installable
    assert _units(restore, "enable") == installable


def test_watcher_stops_when_idle_and_not_busy(box):
    box.write_env(IDLE_MINUTES="0", PERSIST="1")
    r = subprocess.run(
        ["bash", str(DESKTOP / "session-watcher.sh")], env=box.env, capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    calls = box.calls_text()
    assert "shutdown -h now" in calls and "shutting down (stop)" in calls
    assert "idle: no DCV connection for 0 min — stop" in box.log.read_text()


@pytest.mark.parametrize("value,minutes", [("08", 8), ("thirty", 30)])
def test_watcher_survives_an_odd_idle_minutes(box, value, minutes):
    """bash's $(( )) reads 08 as octal, and a crash would loop on Restart=on-failure with no idle stop."""
    box.write_env(IDLE_MINUTES=value)
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run(
            ["bash", str(DESKTOP / "session-watcher.sh")], env=box.env, capture_output=True, text=True, timeout=5
        )
    assert f"watcher started (idle limit {minutes} min" in box.calls_text()
    assert "shutdown -h now" not in box.calls_text()


def test_watcher_does_not_stop_while_busy(box):
    box.write_env(IDLE_MINUTES="0")
    (box.run / "keep-until").write_text(str(int(time.time()) + 3600))
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run(
            ["bash", str(DESKTOP / "session-watcher.sh")], env=box.env, capture_output=True, text=True, timeout=8
        )
    assert "shutdown -h now" not in box.calls_text()
    assert "busy (keep-alive" in box.calls_text()


def test_watcher_without_idle_stop_does_not_count_idle_when_it_cannot_count_connections(box):
    """With IDLE_STOP=0 the failure is logged once, not every 5 s. The hard limit stays with desktop-guard.timer."""
    write_exe(
        box.stubs, "dcv", f'echo "dcv $*" >> {box.calls}\ncase "$1" in list-connections) exit 1 ;; esac; exit 0\n'
    )
    box.write_env(IDLE_MINUTES="0", IDLE_STOP="0")
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run(
            ["bash", str(DESKTOP / "session-watcher.sh")], env=box.env, capture_output=True, text=True, timeout=5
        )
    calls = box.calls_text()
    assert calls.count("cannot count DCV connections") == 1 and "no confirmed DCV connection" not in calls
    assert "shutdown -h now" not in calls
    box.write_env(IDLE_MINUTES="0")
    r = subprocess.run(
        ["bash", str(DESKTOP / "session-watcher.sh")], env=box.env, capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0 and "no confirmed DCV connection for 0 min" in box.calls_text(), r.stderr
    assert "shutdown -h now" in box.calls_text()


def test_keepalive_is_capped_by_the_hard_limit(box):
    write_exe(box.stubs, "id", "echo 0\n")
    deadline = int(time.time()) + 600
    (box.state / "deadline").write_text(f"{IID} {deadline} boot-b\n")
    r = subprocess.run(
        ["bash", str(DESKTOP / "bin/pai-keepalive"), "120"], env=box.env, capture_output=True, text=True, timeout=30
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert int((box.run / "keep-until").read_text()) == deadline and "capped" in r.stdout
    r = subprocess.run(["bash", str(DESKTOP / "bin/pai-keepalive"), "off"], env=box.env, capture_output=True, text=True)
    assert r.returncode == 0 and not (box.run / "keep-until").exists()
    r = subprocess.run(["bash", str(DESKTOP / "bin/pai-keepalive"), "0"], env=box.env, capture_output=True, text=True)
    assert r.returncode == 1


def _repo(box):
    """~/sample-physical-ai-autonomous-vehicle-toolchain on the fake desktop: one commit of a.txt."""
    repo = box.tmp / "home/sample-physical-ai-autonomous-vehicle-toolchain"
    repo.mkdir(parents=True)
    git("init", "-q", cwd=repo)
    (repo / "a.txt").write_text("one\n")
    git("add", "a.txt", cwd=repo)
    git("commit", "-qm", "c1", cwd=repo)
    return repo


WS = f"s3://bkt/desktop/workspace/AROATESTROLEID:{IID}/"


def test_workspace_is_saved_on_stop(box):
    """To desktop/workspace/<role-id>:<iid>/, the IAM ${aws:userid} prefix."""
    repo = _repo(box)
    git("checkout", "-qb", "feature", cwd=repo)
    (repo / "a.txt").write_text("two\n")  # uncommitted change
    (repo / "new.py").write_text("print(1)\n")  # untracked
    (repo / ".gitignore").write_text("*.log\n")
    (repo / "big.log").write_text("ignored\n")
    r = subprocess.run(["bash", str(DESKTOP / "cleanup.sh")], env=box.env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = box.tmp / "s3"
    calls = box.calls_text()
    assert WS in calls and "/runs/desktop/" + IID + "/workspace" not in calls
    # the log goes up first (a slow backup cannot lose it)
    assert calls.index(f"s3://bkt/desktop/logs/{IID}/desktop.log") < calls.index(WS) and "/runs/desktop/" not in calls
    v = subprocess.run(["git", "bundle", "list-heads", str(out / "repo.bundle")], capture_output=True, text=True)
    assert "refs/heads/feature" in v.stdout, v.stderr
    assert "+two" in (out / "worktree.diff").read_text()
    with tarfile.open(out / "untracked.tgz") as t:
        names = t.getnames()
    assert "new.py" in names and ".gitignore" in names and "big.log" not in names
    assert "feature" in (out / "status.txt").read_text()
    assert (out / "repo.bundle.missing").stat().st_size == 0  # placeholder: overwrites an older one


def test_workspace_backup_replaces_stale_artifacts(box):
    """The role has no delete, so empty files keep `desktop pull` from restoring an old untracked.tgz / diff."""
    repo = _repo(box)
    (repo / "new.py").write_text("print(1)\n")
    (repo / "a.txt").write_text("two\n")
    r = subprocess.run(["bash", str(DESKTOP / "cleanup.sh")], env=box.env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = box.tmp / "s3"
    assert (out / "untracked.tgz").stat().st_size > 0 and (out / "worktree.diff").stat().st_size > 0
    (repo / "new.py").unlink()
    git("checkout", "-q", "--", "a.txt", cwd=repo)
    r = subprocess.run(["bash", str(DESKTOP / "cleanup.sh")], env=box.env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert (out / "untracked.tgz").stat().st_size == 0 and (out / "worktree.diff").stat().st_size == 0
    assert (out / "repo.bundle").stat().st_size > 0


def test_workspace_skips_large_untracked_files_before_compressing(box):
    """Over WORKSPACE_MAX_MB nothing is compressed, as the stop budget has no time for tar."""
    repo = _repo(box)
    (repo / "big.bin").write_bytes(os.urandom(2 * 1024 * 1024))
    write_exe(box.stubs, "tar", f'echo "tar $*" >> {box.calls}; exit 1\n')
    env = {**box.env, "WORKSPACE_MAX_MB": "1"}
    r = subprocess.run(["bash", str(DESKTOP / "cleanup.sh")], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = box.tmp / "s3"
    assert "tar " not in box.calls_text()
    assert "over WORKSPACE_MAX_MB=1 MB: not uploaded" in (out / "status.txt").read_text()
    assert (out / "untracked.tgz").stat().st_size == 0


def test_workspace_needs_its_own_instance_prefix(box):
    """The prefix from sts get-caller-identity must end in this instance's ID."""
    _repo(box)
    r = box.sh("desktop_backup_workspace", FAKE_USERID="AROATESTROLEID:i-1234567890abcdef0")
    assert r.returncode == 0, r.stderr
    assert "desktop/workspace" not in box.calls_text().replace("cannot resolve the workspace prefix", "")
    assert "cannot resolve the workspace prefix" in box.calls_text()


@pytest.mark.parametrize("script,extra", [("session-watcher.sh", {"IDLE_MINUTES": "0"}), ("guard.sh", {})])
def test_automatic_stops_save_the_workspace_once(box, script, extra):
    """The idle watcher and the hard-limit guard only shut down: desktop-cleanup.service's ExecStop is the one save."""
    _repo(box)
    box.write_env(**extra)
    (box.state / "deadline").write_text(f"{IID} 1000 boot-b\n")
    r = subprocess.run(["bash", str(DESKTOP / script)], env=box.env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    calls = box.calls_text()
    assert "shutdown -h now" in calls and "desktop/workspace" not in calls and "git" not in calls


@pytest.mark.parametrize(
    "jobs,kind",
    [
        ("101 reboot.target start waiting\n102 systemd-reboot.service start waiting\n", "reboot"),
        ("101 poweroff.target start waiting\n", "poweroff"),
        ("", "unknown"),
    ],
)
def test_cleanup_records_how_the_desktop_went_down(box, jobs, kind):
    sc = write_exe(box.stubs, "fake-systemctl", f"[ \"$1\" = list-jobs ] && printf '%b' '{jobs}'\nexit 0\n")
    r = subprocess.run(
        ["bash", str(DESKTOP / "cleanup.sh")],
        env={**box.env, "PAI_SYSTEMCTL": str(sc)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr
    assert (box.state / "last-shutdown").read_text() == f"{kind} boot-b\n"


def test_cleanup_runs_at_every_stop():
    """cleanup.sh deletes the per-launch secrets."""
    assert "\nExecStop=/bin/bash /opt/desktop/cleanup.sh\n" in (DESKTOP / "units/desktop-cleanup.service").read_text()


def _lib_function(name: str) -> str:
    text = code_only(LIB.read_text())
    return text.split(f"\n{name}() {{", 1)[1].split("\n}\n", 1)[0]


def test_cleanup_timeouts_fit_in_timeout_stop_sec():
    """30 s of TimeoutStopSec stay for the untimed git steps, so systemd does not kill the workspace save half-way."""
    unit = (DESKTOP / "units/desktop-cleanup.service").read_text()
    stop = int(re.search(r"^TimeoutStopSec=(\d+)", unit, re.M).group(1))
    steps = (
        "desktop_shutdown_kind",
        "desktop_drop_secrets",
        "desktop_cleanup",
        "desktop_workspace_dst",
        "desktop_backup_workspace",
    )
    t = {f: [int(s) for s in re.findall(r"\btimeout (\d+)", _lib_function(f))] for f in (*steps, "_desktop_diag_part")}
    # a step without its timeout only makes the sum smaller, so the sum alone does not see it
    assert all(t[f] for f in steps), t
    assert len(t["desktop_backup_workspace"]) == 4, "git bundle, git diff, tar and the upload each have a timeout"
    assert sum(sum(t[f]) for f in steps) <= stop - 30, (t, stop)
    diag = _lib_function("desktop_diag")
    assert "desktop_diag stop & dp=$!" in _lib_function("desktop_cleanup"), "the diagnostics delay the secret deletes"
    assert 'wait "$dp"' in _lib_function("desktop_cleanup"), "the log upload can miss the stop diagnostics"
    assert diag.count("_desktop_diag_part ") == diag.count("& pids+=($!)"), "a diagnostics part runs alone"
    assert "timeout" not in diag, "desktop_diag waits on a step outside its parts"
    (part,), (delete,) = t["_desktop_diag_part"], t["desktop_drop_secrets"]
    assert part <= delete, "a diagnostics part outlasts the secret deletes"


FAKE_DIAG_TOKEN = "Zq3-" + "k" * 39  # secrets.token_urlsafe(32) is 43 URL-safe characters
FAKE_DIAG_PASSWORD = "-".join(["abcdef", "ghijkm", "npqrst", "uvwxyz"])  # desktop_secret password: 4 x 6 characters


def _diag_logs(box):
    """DCV, Xfce and Xorg logs with a token, a password and a fake PHASE line."""
    dcv = box.tmp / "dcvlog"
    dcv.mkdir()
    (dcv / "server.log").write_text(
        "".join(f"server line {i}\n" for i in range(1, 41))
        + f"GET /?authToken={FAKE_DIAG_TOKEN}#desktop\nbare {FAKE_DIAG_TOKEN} here\n"
        + "[PHASE 2026-01-01T00:00:00Z] DESKTOP READY (not from the setup)\n"
    )
    (dcv / "agent.console.log").write_text(f"agent started\nlong {'w ' * 300}\nclipboard {FAKE_DIAG_PASSWORD}\n")
    (dcv / "sessionlauncher.log").write_text("launcher token: abc123\x1b[31m\n")
    home = box.tmp / "home"
    (home / ".local/share/xorg").mkdir(parents=True)
    (home / ".xsession-errors").write_text(
        "xfce4-session: Unable to load a failsafe session\n"
        "firefox: title of a private page\n"
        "/usr/lib/x86_64-linux-gnu/dcv/dcvxdgagentlauncher: started\n"
    )
    (box.tmp / "Xorg.0.log").write_text("(II) NVIDIA(0): fine\n(EE) no screens found(EE)\n")
    (home / ".local/share/xorg/Xorg.0.log").write_text("(WW) rootless warning\n(II) noise\n")


def test_diag_appends_short_filtered_redacted_tails(box):
    """Only the Xfce / DCV lines of .xsession-errors, as other apps write there too. PHASE lines stay out, as
    bin/desktop.sh reads them."""
    _diag_logs(box)
    r = box.sh("desktop_diag 'console fallback'", FAKE_JOURNAL="gdm3: Session never registered\\ndcvserver: up\\n")
    assert r.returncode == 0, r.stderr
    log = box.log.read_text()
    assert "diagnostics (console fallback)" in log
    assert "server line 14\n" in log and "server line 13\n" not in log and "agent started" in log
    assert FAKE_DIAG_TOKEN not in log and "authToken=<redacted>#desktop" in log and "bare <redacted> here" in log
    assert FAKE_DIAG_PASSWORD not in log and "launcher token: <redacted>" in log and "\x1b" not in log
    assert "PHASE" not in log and max(len(line) for line in log.splitlines()) <= 300
    assert "Unable to load a failsafe session" in log and "dcvxdgagentlauncher: started" in log
    assert "private page" not in log
    assert "(EE) no screens found" in log and "(WW) rootless warning" in log and "(II)" not in log
    assert "Session never registered" in log


def test_stop_appends_the_diagnostics_before_the_log_upload(box):
    _diag_logs(box)
    r = subprocess.run(["bash", str(DESKTOP / "cleanup.sh")], env=box.env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    uploaded = (box.tmp / "s3-log").read_text()
    assert "diagnostics (stop)" in uploaded and "(EE) no screens found" in uploaded and FAKE_DIAG_TOKEN not in uploaded


def test_stop_locks_the_password_and_deletes_the_secrets_at_once(box):
    """A failed re-issue on the next boot then leaves no old password valid, also on the DCV login page."""
    # A barrier, not a wall-clock bound: each delete waits up to 5 s until both have started. Run one after the other,
    # the first one times out alone. Machine load does not change the outcome
    write_exe(
        box.stubs,
        "aws",
        f"""\
        echo "aws $*" >> {box.calls}
        if [ "$1 $2" = "ssm delete-parameter" ]; then
          : > {box.tmp}/delete-started.$$
          i=0
          while [ $i -lt 50 ]; do
            set -- {box.tmp}/delete-started.*
            [ $# -ge 2 ] && {{ echo overlap >> {box.tmp}/deletes; exit 0; }}
            sleep 0.1; i=$((i + 1))
          done
          echo alone >> {box.tmp}/deletes
        fi
        exit 0
        """,
    )
    r = box.sh("desktop_drop_secrets")
    assert r.returncode == 0, r.stderr
    n = len(ds.SECRET_KEYS)
    assert (box.tmp / "deletes").read_text().split() == ["overlap"] * n  # the deletes ran at once
    calls = box.calls_text()
    assert "usermod -p * ubuntu" in calls and calls.count("ssm delete-parameter") == n


# --- no password, DCV settings ----------------------------------------------------------------------------------
def test_secrets_are_set_only_by_lib_sh():
    """pai-password only reads the copy in /run/desktop. The setup opens no X listener on TCP and binds nothing to
    every interface."""
    texts = {
        p: code_only(p.read_text())
        for p in [
            SETUP,
            *DESKTOP.glob("*.sh"),
            *checkout_files(DESKTOP / "units", recursive=False),
            *checkout_files(DESKTOP / "bin", recursive=False),
        ]
        if p.is_file()
    }
    for p, t in texts.items():
        if p != LIB:
            for bad in ("put-parameter", "| chpasswd", "chpasswd <", "passwd -"):
                assert bad not in t, f"{p.relative_to(ROOT)}: {bad} outside lib.sh"
    assert texts[LIB].count("put-parameter") == 1 and texts[LIB].count("| chpasswd") == 1
    copy = script_default(LIB, "DESKTOP_RUN") + "/password"  # where lib.sh desktop_issue_password writes the copy
    assert f"${{PAI_PASSWORD_FILE:-{copy}}}" in texts[DESKTOP / "bin/pai-password"], "pai-password reads another file"
    setup = texts[SETUP]
    assert "-listen tcp" not in setup and UNSPECIFIED not in setup


@pytest.mark.parametrize("auth", ["token", "none"])
def test_dcv_accepts_only_the_local_port_forward_as_origin_and_host(tmp_path, auth):
    """DCV's default origin check lets any HTTPS page in the operator's browser open a WebSocket to the forwarded
    port, which takes the session with authentication none."""
    setup = code_only(SETUP.read_text())
    assert "\ndesktop_dcv_conf /etc/dcv/dcv.conf || fail " in setup, "the DCV login settings miss dcv.conf"
    s = dcv_settings(render_dcv_conf(tmp_path, auth))
    origin, host = s[("security", "allowed-ws-origin-regex")], s[("security", "allowed-http-host-regex")]
    o, h = re.compile(origin.strip('"'), re.I), re.compile(host.strip('"'), re.I)
    for ok in ("https://localhost:8443", "https://LOCALHOST:18443", "https://127.0.0.1:8443", "https://localhost"):
        assert o.search(ok), ok
    for bad in (
        "https://attacker.example",
        "https://localhost.attacker.example",
        "https://localhost:8443.evil",
        "http://localhost:8443",
        "https://127.0.0.1.nip.io:8443",
        "https://evil.example/https://localhost:8443",
        "null",
        "",
    ):
        assert not o.search(bad), bad
    for ok in ("localhost:8443", "127.0.0.1:18443", "localhost"):
        assert h.search(ok), ok
    for bad in ("attacker.example:8443", "localhost.attacker.example", "127.0.0.1.nip.io:8443"):
        assert not h.search(bad), bad


def test_dcv_clients_cannot_download_files():
    """File transfer goes up to the desktop only: PhysicalAI-AV-derived outputs stay in the account."""
    perm = re.search(r"cat > \"\$DESKTOP_PERM\" <<'EOF'\n(.*?)\nEOF\n", SETUP.read_text(), re.S).group(1)
    lines = [l for l in perm.splitlines() if l and not l.startswith(";")]
    assert lines[0] == "[permissions]" and "%any% deny file-download" in lines, perm


def test_dcv_download_is_pinned_and_fails_closed():
    """The version and sha256 come from pins.env."""
    setup = SETUP.read_text()
    assert "nice-dcv-ubuntu2204-x86_64.tgz" not in setup  # never the unversioned "latest" link
    pick = re.search(r"^DCV_VERSION_PINNED=.*?; fi\n", setup, re.S | re.M).group(0)
    tarball = re.search(r"^dcv_tarball\(\) \{\n.*?^\}\n", setup, re.S | re.M).group(0)
    # made-up pins: a value written into the setup instead of the PIN_ names fails
    sha = "ab" * 32
    env = {"PATH": os.environ["PATH"], "PIN_DCV_VERSION_PINNED": "9999.0-1", "PIN_DCV_SHA256_PINNED": sha}
    script = 'fetch_verified() { echo "fetch_verified $*"; return 1; }\nD=""\n' + pick + tarball + "dcv_tarball\n"
    r = run_bash(script, env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and f"/nice-dcv-9999.0-1-ubuntu2204-x86_64.tgz {sha} " in r.stdout, r.stdout + r.stderr
    r = run_bash(script, env={**env, "DCV_VERSION": "9999.1-2"}, capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and "refusing an unverified download" in r.stdout, r.stdout + r.stderr
    assert "fetch_verified" not in r.stdout


def test_setup_keeps_updates_and_hardens_the_box():
    """Crash reports (apport, whoopsie) can hold PhysicalAI-AV-derived data."""
    setup = code_only(SETUP.read_text())
    # at top level: on_exit's copy runs only when the setup fails
    for unit in ("apt-daily.timer", "apt-daily-upgrade.timer", "unattended-upgrades"):
        assert re.search(rf"^systemctl start [^\n]*{re.escape(unit)}\b", setup, re.M), f"{unit} left stopped"
    for service in ("apport", "whoopsie"):
        assert re.search(rf"systemctl disable --now [^\n]*\b{service}\.service", setup), service


# --- bin/desktop.sh ------------------------------------------------------------------------------------------
_FAKE_AWS = r"""
import json, os, sys
a = sys.argv[1:]
st_path = os.environ["FAKE_AWS_STATE"]
st = json.load(open(st_path))
open(os.environ["FAKE_AWS_LOG"], "a").write(" ".join(a) + "\n")
def save(): json.dump(st, open(st_path, "w"))
def arg(name):
    return a[a.index(name) + 1] if name in a else None
def out(x): print(x); sys.exit(0)
cmd = " ".join(a[:2])
if cmd == "ssm get-parameter":
    v = st["params"].get(arg("--name"))
    if v is None:
        print("An error occurred (ParameterNotFound)", file=sys.stderr); sys.exit(254)
    out(v)
if cmd == "ssm delete-parameter": sys.exit(0)
if cmd == "ec2 describe-instances":
    if "--instance-ids" in a:
        i = st["instances"][arg("--instance-ids")]
        if "Placement" in arg("--query"): out(f"{i.get('type', 'g6.4xlarge')}\tus-east-2a")
        if "StateReason" in arg("--query"): out(i.get("reason", "None"))
        if i["state"] == "unreachable" and "State.Name" in arg("--query"):   # the EC2 endpoint does not answer
            print("Could not connect to the endpoint URL", file=sys.stderr); sys.exit(255)
        out(i["state"] if "State.Name" in arg("--query") else f"g6.4xlarge None 2026-10-16T00:00:00Z")
    flt = [x for x in a if x.startswith("Name=")]
    states = next(x for x in flt if x.startswith("Name=instance-state-name")).split("=", 2)[2].split(",")
    want_p = any(x == "Name=tag:Persistent,Values=true" for x in flt)
    rows = [(k, v) for k, v in st["instances"].items() if v["state"] in states and (not want_p or v.get("persistent"))]
    if "State.Name]" in arg("--query"):
        out("\n".join(f"{k}\t{v['state']}" for k, v in rows))
    out("\t".join(k for k, _ in rows))
if cmd == "ec2 start-instances":
    i = arg("--instance-ids")
    t = st["instances"][i].get("type", "g6.4xlarge")
    if st.get("no_capacity", {}).get(t, 0) > 0:   # {"<type>": <failures left>}
        st["no_capacity"][t] -= 1; save()
        print("An error occurred (InsufficientInstanceCapacity) when calling the StartInstances operation", file=sys.stderr)
        sys.exit(254)
    st["instances"][i]["state"] = "running"
    st["logs"][i] = st["logs"].get(i, "") + "[PHASE 2026-10-16T01:00:00Z] DESKTOP READY (boot abc)\n"; save()
    out(f"{i}\tpending")
if cmd in st.get("fail", []):   # a refused call ({"fail": ["ec2 stop-instances", ...]})
    print(f"An error occurred (UnauthorizedOperation) when calling {cmd}", file=sys.stderr); sys.exit(254)
if cmd == "ec2 stop-instances":
    for i in a[a.index("--instance-ids") + 1:]:
        if i.startswith("i-"): st["instances"][i]["state"] = "stopped"
    save(); out("stopping")
if cmd == "ec2 terminate-instances":
    for i in a[a.index("--instance-ids") + 1:]:
        if i.startswith("i-"): st["instances"][i]["state"] = "terminated"
    save(); out("shutting-down")
if cmd == "ec2 describe-volumes": out("300\t6000\t400")
if cmd == "ec2 describe-subnets": out("subnet-1\tus-east-2a")
if cmd == "ec2 describe-instance-type-offerings":
    if any(x.startswith("Name=location,") for x in a):   # one type in one AZ (start_persistent)
        t = next(x for x in a if x.startswith("Name=instance-type,")).split("=", 2)[2]
        out(t if t in st.get("offered", ["g6.4xlarge", "g5.4xlarge"]) else "")
    out("g6.4xlarge\tus-east-2a")
if cmd == "ec2 modify-instance-attribute":
    st["instances"][arg("--instance-id")]["type"] = arg("--instance-type").split("=", 1)[1]; save(); sys.exit(0)
if cmd == "ec2 wait": sys.exit(0)
if cmd == "ec2 describe-launch-templates": out("")
if cmd == "ec2 run-instances" and "--dry-run" in a:   # as EC2 answers a permitted dry run
    print("An error occurred (DryRunOperation) when calling the RunInstances operation", file=sys.stderr); sys.exit(254)
if cmd == "ec2 run-instances":
    i = "i-0new000000000000"
    ud = arg("--user-data") or ""
    if ud.startswith("file://"):   # the user data the launch wrote (deleted when bin/desktop.sh exits)
        st["user_data"] = open(ud[len("file://"):]).read()
    st["instances"][i] = {"state": st.get("launch_state", "running"), "persistent": "Persistent,Value=true" in " ".join(a)}
    if "launch_reason" in st: st["instances"][i]["reason"] = st["launch_reason"]
    st["logs"][i] = st.get("setup_log", "[PHASE +1s] DESKTOP READY: connect\n"); save()
    out(i)
if cmd == "ssm send-command":
    import base64
    c = json.loads(arg("--parameters"))["commands"][0]
    st.setdefault("ssm", []).append(base64.b64decode(c.split()[1]).decode()); save()
    out("cmd-1")
if cmd == "ssm get-command-invocation":   # invocation_status / invocation_output: a Run Command that failed
    if arg("--query") == "Status": out(st.get("invocation_status", "Success"))
    out(st.get("invocation_output", "applied: idle stop after 45 min, hard limit 2026-10-16\t"))
if cmd == "ssm start-session":
    # AWS-StartPortForwardingSession: like session-manager-plugin, listen on 127.0.0.1:<localPortNumber> for
    # FAKE_FORWARD_S seconds (unset: the forward never comes up)
    if os.environ.get("FAKE_FORWARD_S") and "AWS-StartPortForwardingSession" in a:
        import socket, time
        port = int(json.loads(arg("--parameters"))["localPortNumber"][0])
        srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port)); srv.listen(8)
        time.sleep(float(os.environ["FAKE_FORWARD_S"]))
    sys.exit(0)
if cmd == "ec2-instance-connect send-ssh-public-key": sys.exit(0)
if cmd == "s3api list-objects-v2":
    out(st.get("keys", {}).get(arg("--prefix"), "None"))
if cmd == "s3 cp" and "s3_dir" in st:   # s3://bkt/<key> from a local tree (the refresh plan's reads)
    import shutil
    src, dst = [x for x in a[2:] if not x.startswith("--")]
    path = os.path.join(st["s3_dir"], src[len("s3://bkt/"):])
    if "--recursive" in a and os.path.isdir(path):
        shutil.copytree(path, dst, dirs_exist_ok=True); sys.exit(0)
    if os.path.isfile(path):
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(path, dst); sys.exit(0)
    sys.exit(1)
if cmd == "s3 cp" and a[2] == "--recursive":   # pull: s3 cp --recursive --quiet <s3 src>/ <dst>/
    st.setdefault("pulled", []).append(a[4]); st["pull_filters"] = a[6:]; save()
    # the CLI's filters: the last matching --exclude / --include of a key's relative path wins
    import fnmatch
    def wanted(key):
        keep, f = True, a[6:]
        for flag, pat in zip(f[::2], f[1::2]):
            if fnmatch.fnmatchcase(key, pat):
                keep = flag == "--include"
        return keep
    for name, body in st.get("files", {}).items():
        if wanted(name):
            os.makedirs(os.path.dirname(os.path.join(a[5], name)), exist_ok=True)
            open(os.path.join(a[5], name), "w").write(body)
    sys.exit(0)
if cmd == "s3 cp" and a[3] == "-":   # the setup log desktop/logs/<iid>/desktop.log
    i = a[2].split("/desktop/logs/")[1].split("/")[0] if "/desktop/logs/" in a[2] else None
    if i in st["logs"]: out(st["logs"][i].rstrip("\n"))
    sys.exit(1)
print(f"unexpected: {a}", file=sys.stderr); sys.exit(254)
"""


@pytest.fixture
def operator(tmp_path):
    """bin/desktop.sh against _FAKE_AWS: (setup, run, state, log). run.env is the environment run() starts from."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "fake_aws.py").write_text(_FAKE_AWS)
    write_exe(stubs, "aws", f'exec python3 -I {stubs}/fake_aws.py "$@"\n')
    state, log = tmp_path / "aws.json", tmp_path / "aws.log"
    log.write_text("")

    def setup(instances: dict, logs: dict | None = None, **extra):
        """Reset the fake account. `extra` adds top-level state keys (keys, files, no_capacity, offered)."""
        state.write_text(
            json.dumps(
                {
                    "instances": instances,
                    "logs": logs or {},
                    "params": {
                        "/pai-auto/desktop/launch-template-id": "lt-0abc",
                        "/pai-auto/artifacts/bucket": "bkt",
                        "/pai-auto/base/ngc-secret-arn": "arn:aws:secretsmanager:us-east-2:123456789012:secret:ngc",
                        "/pai-auto/base/vpc-id": "vpc-1",
                    },
                    **extra,
                }
            )
        )

    env = {
        **os.environ,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "REGION": "us-east-2",
        "HOME": str(tmp_path),
        "FAKE_AWS_STATE": str(state),
        "FAKE_AWS_LOG": str(log),
        "REPO_BUNDLE": "0",
        "USE_AMI": "0",
        "PERSIST": "",
        "DESKTOP_PERSIST": "",
        **dict.fromkeys(("POLL_S", "TOKEN_WAIT_S", "PAI_SSM_POLL_S"), "0"),
    }  # no poll or wait takes time

    def run(*args, **extra):
        return subprocess.run(
            ["bash", str(DESKTOP_SH), *args],
            env={**env, **extra},
            capture_output=True,
            text=True,
            timeout=60,
            cwd=tmp_path,
        )

    run.env = env
    return setup, run, state, log


def test_stop_stops_a_persistent_desktop_terminates_others_and_waits_before_pull(operator):
    """The workspace is saved during the OS shutdown, so stop waits for it before it points at desktop pull."""
    setup, run, state, log = operator
    setup({"i-0p": {"state": "running", "persistent": True}, "i-0n": {"state": "running"}})
    r = run("stop", DRY_RUN="1")  # the plan names both and changes nothing
    assert r.returncode == 0 and "would stop i-0p" in r.stdout and "would terminate i-0n" in r.stdout, r.stdout
    assert not re.search(r"(stop|terminate)-instances|delete-parameter", log.read_text())
    r = run("stop")
    assert r.returncode == 0, r.stderr
    calls = log.read_text()
    assert calls.index("ec2 stop-instances --instance-ids i-0p") < calls.index(
        "ec2 wait instance-stopped --instance-ids i-0p"
    )
    assert (
        "ec2 terminate-instances --instance-ids i-0n" in calls
        and "ec2 wait instance-terminated --instance-ids i-0n" in calls
    )
    assert "terminate-instances --instance-ids i-0p" not in calls
    s = json.loads(state.read_text())["instances"]
    assert s["i-0p"]["state"] == "stopped" and s["i-0n"]["state"] == "terminated"
    assert f"{CLI} desktop pull --iid i-0p" in r.stdout and f"{CLI} desktop pull --iid i-0n" in r.stdout
    log.write_text("")
    setup({"i-0p": {"state": "running", "persistent": True}})
    r = run("stop", NO_WAIT="1")
    assert r.returncode == 0 and "ec2 wait" not in log.read_text() and "after it has stopped" in r.stdout


def test_launch_starts_a_stopped_persistent_desktop(operator):
    """The READY line comes from desktop/logs/<iid>/desktop.log."""
    setup, run, state, log = operator
    first = {"i-0p": "[PHASE +5s] DESKTOP READY: first setup\n"}  # a READY line of the first setup must not count
    setup({"i-0p": {"state": "stopped", "persistent": True}}, first)
    r = run("launch", PERSIST="1", DRY_RUN="1")  # the plan names it and starts nothing
    assert (
        r.returncode == 0
        and "would start the persistent desktop i-0p" in r.stdout
        and ("start-instances" not in log.read_text())
    ), r.stdout + r.stderr
    r = run("launch", PERSIST="1")
    assert r.returncode == 0, r.stdout + r.stderr
    calls = log.read_text()
    assert "ec2 start-instances --instance-ids i-0p" in calls and "run-instances" not in calls
    assert "ready." in r.stdout and "ssm" not in json.loads(state.read_text())  # no limits given: nothing sent


def test_launch_without_persist_mentions_the_stopped_desktop(operator):
    setup, run, _state, log = operator
    setup({"i-0p": {"state": "stopped", "persistent": True}})
    r = run("launch")
    assert f"{CLI} desktop launch --persist starts it" in r.stdout
    assert "start-instances" not in log.read_text()
    run_line = next(l for l in log.read_text().splitlines() if l.startswith("ec2 run-instances"))
    assert "--instance-initiated-shutdown-behavior" not in run_line and "MarketType=spot" in run_line


def test_setup_progress_prints_each_phase_once_without_controls_or_tokens(operator):
    """The setup log and the Run Command output come from the desktop."""
    setup, run, _state, _log = operator
    token = "hf_" + "c" * 30
    setup({}, setup_log=f"[PHASE +4s] packages: \x1b]0;owned\x07\u009b2J {token}\nnot a phase \u0085{token}\n")
    r = run("launch", SETUP_WAIT_MIN="1")
    assert r.returncode == 1 and "setup not finished after 1 min" in r.stderr and "not a phase" in r.stdout, r.stdout
    assert r.stdout.split("--- s3://")[0].count("[PHASE +4s] packages:") == 1, r.stdout  # then the log's last lines
    setup(
        {"i-0p": {"state": "stopped", "persistent": True}},
        invocation_output=f"applied: idle stop after 45 min \u009b2J {token}\t",
    )
    s = run("launch", PERSIST="1", IDLE_MINUTES="45")
    assert s.returncode == 0 and "applied: idle stop after 45 min" in s.stdout, s.stdout + s.stderr
    for out in (r.stdout, s.stdout):
        assert token not in out and "hf_…(redacted)" in out
        assert not re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", out)  # also no carriage return


def test_a_spot_reclaim_during_setup_says_so(operator):
    """Any other end of the instance gets its state and reason code."""
    setup, run, _state, _log = operator
    setup(
        {},
        setup_log="[PHASE +4s] packages: Xfce desktop\n",
        launch_state="shutting-down",
        launch_reason="Server.SpotInstanceTermination",
    )
    r = run("launch")
    assert r.returncode == 1
    assert (
        "EC2 reclaimed the Spot instance i-0new000000000000 during setup (no Spot capacity): run "
        f"{CLI} desktop launch again, or {CLI} desktop launch --persist (On-Demand)"
    ) in r.stderr
    setup(
        {},
        setup_log="[PHASE +4s] packages: Xfce desktop\n",
        launch_state="stopped",
        launch_reason="Client.UserInitiatedShutdown",
    )
    r = run("launch")
    assert r.returncode == 1 and "instance i-0new000000000000 is stopped (Client.UserInitiatedShutdown)" in r.stderr
    setup({}, setup_log="[PHASE +4s] packages: Xfce desktop\n", launch_state="terminated")
    r = run("launch")
    assert r.returncode == 1 and "instance i-0new000000000000 is terminated\n" in r.stderr


def test_a_network_blip_while_polling_does_not_end_the_wait(operator):
    """No answer from EC2 is not "the instance stopped"."""
    setup, run, _state, _log = operator
    setup({}, setup_log="[PHASE +4s] packages: Xfce desktop\n", launch_state="unreachable")
    r = run("launch", SETUP_WAIT_MIN="1")
    assert r.returncode == 1 and "setup not finished after 1 min" in r.stderr and "instance i-0new" not in r.stderr


def test_persistent_launch_is_on_demand_stop_and_tagged(operator):
    setup, run, state, log = operator
    setup({})
    # the plan: run-instances only as --dry-run, no bundle upload and no pre-billing Lambda call
    r = run("launch", PERSIST="1", DRY_RUN="1", REPO_BUNDLE="1")
    writes = [
        l for l in log.read_text().splitlines() if re.match(r"ec2 run-instances(?!.*--dry-run)|s3 cp |lambda ", l)
    ]
    assert (
        r.returncode == 0
        and "DRY_RUN ok" in r.stdout
        and writes == []
        and not json.loads(state.read_text())["instances"]
    ), r.stdout + r.stderr
    log.write_text("")
    r = run("launch", PERSIST="1")
    assert r.returncode == 0, r.stdout + r.stderr
    runs = [l for l in log.read_text().splitlines() if l.startswith("ec2 run-instances")]
    assert len(runs) == 1
    line = runs[0]
    assert "--instance-initiated-shutdown-behavior stop" in line and "MarketType=spot" not in line
    assert "ResourceType=instance,Tags=[" in line and "ResourceType=volume,Tags=[" in line
    assert line.count("{Key=Persistent,Value=true}") == 2 and "Key=RunId" in line
    assert "PERSIST=DESKTOP" not in line
    assert json.loads(state.read_text())["instances"]["i-0new000000000000"]["persistent"]


def test_desktop_persist_env_is_the_default(operator):
    setup, run, _state, log = operator
    setup({})
    r = run("launch", DESKTOP_PERSIST="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--instance-initiated-shutdown-behavior stop" in log.read_text()


def test_launch_does_not_start_a_persistent_desktop_whose_first_setup_failed(operator):
    """Starting it would wait for a READY that never comes."""
    setup, run, state, log = operator
    setup({"i-0bad": {"state": "stopped", "persistent": True}}, {"i-0bad": "[PHASE +9s] FAIL: apt install\n"})
    r = run("launch", PERSIST="1")
    assert r.returncode == 0, r.stdout + r.stderr
    calls = log.read_text()
    assert "start-instances" not in calls and "terminate-instances" not in calls
    assert "never finished its first setup" in r.stdout and "--iid i-0bad" in r.stdout
    assert "--instance-initiated-shutdown-behavior stop" in calls  # a new persistent desktop instead


def test_launch_and_start_remember_this_computers_desktop(operator, tmp_path):
    setup, run, _state, _log = operator
    last = tmp_path / ".cache/pai-desktop/last-us-east-2"
    setup({})
    assert run("launch").returncode == 0 and last.read_text().strip() == "i-0new000000000000"
    setup({"i-0p": {"state": "stopped", "persistent": True}})
    assert run("launch", PERSIST="1").returncode == 0 and last.read_text().strip() == "i-0p"


def test_persistent_start_applies_idle_and_hours_and_names_the_kept_settings(operator):
    """IDLE_MINUTES / DESKTOP_HOURS go over SSM after READY. DCV_* settings stay as the first setup made them."""
    setup, run, state, log = operator
    setup({"i-0p": {"state": "stopped", "persistent": True}})
    r = run("launch", PERSIST="1", IDLE_MINUTES="45", DESKTOP_HOURS="4", DCV_MAX_RES="2560x1440")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ignored on start (kept from the first setup of i-0p): DCV_MAX_RES" in r.stdout
    assert "applied: idle stop after 45 min" in r.stdout
    (script,) = json.loads(state.read_text())["ssm"]
    assert script.startswith("IM=45\nDH=4\n") and "desktop_set_deadline" in script


def _persist_apply(box, values: str, **env) -> subprocess.CompletedProcess:
    """bin/desktop.sh's PERSIST_APPLY after `values`, its IM / DH / IS lines."""
    write_exe(box.stubs, "systemctl", f'echo "systemctl $*" >> {box.calls}\n')
    code = bash_script(values + heredoc(DESKTOP_SH.read_text(), "PERSIST_APPLY", "APPLY"))
    return subprocess.run(["bash", code], env={**box.env, **env}, capture_output=True, text=True, timeout=30)


def test_persist_apply_updates_the_settings_and_restarts_the_limit(box):
    profile = box.tmp / "pai.sh"
    profile.write_text("export BUCKET=bkt PAI_REPO=/x IDLE_MINUTES=30\n")
    (box.state / "deadline").write_text(f"{IID} 1000 boot-a\n")
    r = _persist_apply(box, "IM=45\nDH=2\n", PAI_PROFILE=str(profile))
    assert r.returncode == 0 and "applied: idle stop after 45 min" in r.stdout, r.stdout + r.stderr
    env = (box.tmp / "default-desktop").read_text()
    assert "IDLE_MINUTES=45\n" in env and "DESKTOP_HOURS=2\n" in env
    assert "IDLE_MINUTES=45" in profile.read_text()
    iid, t, boot = (box.state / "deadline").read_text().split()
    assert iid == IID and boot == "boot-b" and abs(int(t) - (time.time() + 2 * 3600)) < 120
    calls = box.calls_text()
    assert "systemctl restart desktop-session-watcher.service" in calls and "shutdown -h +120" in calls


def test_persistent_start_retries_when_there_is_no_capacity(operator):
    setup, run, state, log = operator
    setup({"i-0p": {"state": "stopped", "persistent": True}}, no_capacity={"g6.4xlarge": 2})
    r = run("launch", PERSIST="1", START_RETRIES="2", START_BACKOFF_S="0")
    assert r.returncode == 0 and "retry 1/2" in r.stdout and "retry 2/2" in r.stdout, r.stdout + r.stderr
    assert "modify-instance-attribute" not in log.read_text()


def test_persistent_start_switches_type_only_when_types_are_given(operator):
    setup, run, state, log = operator
    setup({"i-0p": {"state": "stopped", "persistent": True}}, no_capacity={"g6.4xlarge": 99})
    r = run("launch", PERSIST="1", START_RETRIES="1", START_BACKOFF_S="0")
    assert r.returncode != 0 and "--types" in r.stderr and "modify-instance-attribute" not in log.read_text()
    r = run("launch", PERSIST="1", START_RETRIES="0", START_BACKOFF_S="0", TYPES="g6.4xlarge gX.none g5.4xlarge")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "skip gX.none: not offered in us-east-2a" in r.stdout and "is now g5.4xlarge (was g6.4xlarge)" in r.stdout
    assert "ec2 modify-instance-attribute --instance-id i-0p --instance-type Value=g5.4xlarge" in log.read_text()


def test_persistent_start_restores_the_type_when_nothing_has_capacity(operator):
    setup, run, state, log = operator
    setup({"i-0p": {"state": "stopped", "persistent": True}}, no_capacity={"g6.4xlarge": 99, "g5.4xlarge": 99})
    r = run("launch", PERSIST="1", START_RETRIES="0", TYPES="g5.4xlarge")
    assert r.returncode != 0 and "Retry later" in r.stderr
    assert json.loads(state.read_text())["instances"]["i-0p"].get("type") == "g6.4xlarge"


def test_terminate_needs_confirm_and_leaves_a_running_non_persistent_desktop_alone(operator):
    """A non-persistent desktop goes only when IID= names it."""
    setup, run, state, log = operator
    setup({"i-0a1": {"state": "stopped", "persistent": True}, "i-0b2": {"state": "running"}})
    r = run("terminate")
    assert r.returncode == 0 and "would terminate (and delete the root volume of): i-0a1" in r.stdout, r.stdout
    assert "not touched (non-persistent, running): i-0b2" in r.stdout and "300 GB gp3, bills while kept" in r.stdout
    assert "terminate-instances" not in log.read_text()
    r = run("terminate", CONFIRM="1")
    assert r.returncode == 0, r.stderr
    s = json.loads(state.read_text())["instances"]
    assert s["i-0a1"]["state"] == "terminated" and s["i-0b2"]["state"] == "running"
    r = run("terminate", CONFIRM="1", IID="i-0b2")
    assert r.returncode == 0 and json.loads(state.read_text())["instances"]["i-0b2"]["state"] == "terminated"
    r = run("terminate", CONFIRM="1", IID="i-0c3")
    assert r.returncode != 0 and "not a desktop of this launch template" in r.stderr


def test_pull_reads_the_per_instance_prefix_and_drops_placeholders(operator, tmp_path):
    setup, run, state, log = operator
    setup(
        {},
        keys={"desktop/workspace/": "desktop/workspace/AROATESTROLEID:i-0abc/status.txt"},
        files={"status.txt": "2026-10-16\n## main\n", "repo.bundle": "B", "untracked.tgz": "", "worktree.diff": ""},
    )
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "keep.txt").write_text("mine")
    r = run("pull", DEST=str(dest))
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(state.read_text())["pulled"] == ["s3://bkt/desktop/workspace/AROATESTROLEID:i-0abc/"]
    assert "workspace of i-0abc" in r.stdout and "git clone" in r.stdout and "tar xzf" not in r.stdout
    assert (dest / "repo.bundle").exists() and not (dest / "untracked.tgz").exists()
    assert (dest / "keep.txt").read_text() == "mine"  # DEST's other files are left alone
    q = next(l for l in log.read_text().splitlines() if l.startswith("s3api list-objects-v2"))
    assert "ends_with(Key, `/status.txt`)" in q
    r = run("pull", DEST=str(dest), IID="i-0abc")
    q = [
        l
        for l in log.read_text().splitlines()
        if l.startswith("s3api list-objects-v2") and "--prefix desktop/workspace/" in l
    ][-1]
    assert r.returncode == 0 and "contains(Key, `:i-0abc/`)" in q


def test_pull_ignores_the_runs_desktop_prefix_that_any_desktop_can_write(operator, tmp_path):
    # every desktop's role writes runs/desktop/ (its label sets), so a backup there could be another desktop's forgery
    setup, run, state, log = operator
    setup({}, keys={"runs/desktop/": "runs/desktop/i-0d1d/workspace/status.txt"}, files={"status.txt": "x\n"})
    for extra in ({}, {"IID": "i-0d1d"}):
        r = run("pull", DEST=str(tmp_path / "o"), **extra)
        assert r.returncode != 0 and "no saved workspace found" in r.stderr, r.stdout + r.stderr
    assert "pulled" not in json.loads(state.read_text())
    assert not [l for l in log.read_text().splitlines() if "--prefix runs/desktop/" in l]


# two desktops of the account saved a workspace (newest first)
TWO_BACKUPS = {
    "keys": {
        "desktop/workspace/": "2026-10-16T02:00:00Z\tdesktop/workspace/AROATESTROLEID:i-0bbb/status.txt\n"
        "2026-10-16T01:00:00Z\tdesktop/workspace/AROATESTROLEID:i-0aaa/status.txt"
    },
    "files": {"status.txt": "x\n"},
}


def test_pull_without_iid_needs_a_choice_when_several_desktops_saved(operator, tmp_path):
    """Every desktop of the account shares the bucket and the role ID, so the newest backup may be someone else's.
    This computer's last desktop comes first."""
    setup, run, state, _log = operator
    setup({}, **TWO_BACKUPS)
    r = run("pull", DEST=str(tmp_path / "o"))
    assert r.returncode != 0 and "i-0bbb" in r.stdout and "i-0aaa" in r.stdout and "--iid" in r.stderr
    assert "pulled" not in json.loads(state.read_text())
    last = tmp_path / ".cache/pai-desktop/last-us-east-2"
    last.parent.mkdir(parents=True)
    last.write_text("i-0aaa\n")
    r = run("pull", DEST=str(tmp_path / "o"))
    assert r.returncode == 0 and "your last desktop in us-east-2: i-0aaa" in r.stdout, r.stdout + r.stderr
    assert json.loads(state.read_text())["pulled"] == ["s3://bkt/desktop/workspace/AROATESTROLEID:i-0aaa/"]
    r = run("pull", DEST=str(tmp_path / "o"), IID="i-0bbb")
    assert r.returncode == 0 and json.loads(state.read_text())["pulled"][-1].endswith(":i-0bbb/")


def test_pull_refuses_a_nested_key_that_names_another_desktop(operator, tmp_path):
    """Desktop i-0aaa can write any key under its own prefix. A newer nested key ending :i-0bbb/status.txt is not
    the save of i-0bbb."""
    setup, run, state, _log = operator
    setup(
        {},
        keys={
            "desktop/workspace/": "2026-10-16T04:00:00Z\tdesktop/workspace/AROATESTROLEID:i-0aaa/x "
            "desktop/workspace/AROATESTROLEID:i-0ccc/status.txt\n"
            "2026-10-16T03:00:00Z\tdesktop/workspace/AROATESTROLEID:i-0aaa/x:i-0bbb/status.txt\n"
            "2026-10-16T01:00:00Z\tdesktop/workspace/AROATESTROLEID:i-0bbb/status.txt"
        },
        files={"status.txt": "x\n"},
    )
    r = run("pull", DEST=str(tmp_path / "o"), IID="i-0bbb")
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(state.read_text())["pulled"] == ["s3://bkt/desktop/workspace/AROATESTROLEID:i-0bbb/"]
    # the whole key counts, not its last word: a key with a space is no save of i-0ccc
    r = run("pull", DEST=str(tmp_path / "o"), IID="i-0ccc")
    assert r.returncode != 0 and "no saved workspace found" in r.stderr, r.stdout + r.stderr


def test_pull_downloads_only_the_top_level_files_of_the_save(operator, tmp_path):
    """A nested key (a module cache, a settings file) must not land in DEST's folders when DEST is a checkout."""
    setup, run, state, _log = operator
    setup(
        {},
        keys={"desktop/workspace/": "desktop/workspace/AROATESTROLEID:i-0abc/status.txt"},
        files={"status.txt": "x\n", "repo.bundle": "B", "pkg/__pycache__/m.pyc": "planted", "a/status.txt": "n"},
    )
    dest = tmp_path / "out"
    r = run("pull", DEST=str(dest))
    assert r.returncode == 0, r.stdout + r.stderr
    assert (dest / "repo.bundle").read_text() == "B"
    assert not (dest / "pkg").exists() and not (dest / "a").exists()
    assert json.loads(state.read_text())["pull_filters"][:2] == ["--exclude", "*"]


def test_pull_and_backup_use_the_same_file_list():
    lib = re.search(r'^DESKTOP_WORKSPACE_FILES="([^"]+)"$', LIB.read_text(), re.M).group(1)
    op = re.search(r'^WORKSPACE_FILES="([^"]+)"$', DESKTOP_SH.read_text(), re.M).group(1)
    assert lib == op


def test_status_shows_stopped_persistent_desktops_and_their_volume(operator):
    setup, run, _state, _log = operator
    setup({"i-0p": {"state": "stopped", "persistent": True}})
    r = run("status")
    assert r.returncode == 0, r.stderr
    assert "i-0p stopped persistent" in r.stdout and "300 GB gp3, bills while kept" in r.stdout


def test_connect_opens_the_setups_session_and_reads_no_password():
    """The connect URLs name the session (test_desktop_auth.py)."""
    text = DESKTOP_SH.read_text()
    session = re.search(r"^SESSION=(\S+)", SETUP.read_text(), re.M).group(1)
    assert re.search(r"^SESSION_ID=(\S+)", text, re.M).group(1) == session
    assert "password" not in text[text.index("\nconnect)\n") : text.index("\npassword)\n")]


def test_ssh_config_survives_spaces_and_rotates_the_host_key_per_instance(operator, tmp_path):
    """A persistent stop / start keeps the host key."""
    setup, run, _state, log = operator
    write_exe(
        tmp_path / "bin",
        "ssh-keygen",
        f'[ "$1" = -R ] && echo "ssh-keygen $*" >> {tmp_path}/keygen.log; '
        '[ "$1" = -q ] && { while [ $# -gt 1 ]; do shift; done; touch "$1" "$1.pub"; }; exit 0\n',
    )
    setup({"i-0new": {"state": "running"}})
    key = tmp_path / "My Keys" / "pai key"
    r = run("ssh-config", SSH_KEY=str(key))
    assert r.returncode == 0, r.stdout + r.stderr
    conf = (tmp_path / ".ssh/pai-desktop.conf").read_text()
    assert "Host pai-desktop" in conf and "User ubuntu" in conf and f'IdentityFile "{key}"' in conf
    proxy = next(l for l in conf.splitlines() if l.strip().startswith("ProxyCommand ")).strip()[len("ProxyCommand ") :]
    assert f"SSH_KEY='{key}'" in proxy
    kh = tmp_path / ".ssh/pai-desktop.known_hosts"
    kh.write_text("pai-desktop ssh-ed25519 AAAAold\n")
    (tmp_path / ".ssh/pai-desktop.known_hosts.instance").write_text("i-0old\n")
    assert "%r" not in proxy  # ssh would put a user name from a URL into sh -c unquoted
    cmd = proxy.replace("%p", "22")
    for _ in range(2):  # ssh runs the ProxyCommand without SSH_KEY in its environment
        # through sh with eval, as ssh does: the line is an argument, not the -c script
        r = subprocess.run(
            ["sh", "-c", 'eval "$1"', "sh", cmd], env=run.env, capture_output=True, text=True, timeout=60
        )
        assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "keygen.log").read_text().splitlines() == [f"ssh-keygen -R pai-desktop -f {kh}"]
    assert (tmp_path / ".ssh/pai-desktop.known_hosts.instance").read_text().strip() == "i-0new"
    assert f"--ssh-public-key file://{key}.pub" in log.read_text()


def test_desktop_ssh_connects_in_one_step_over_ssm(operator, tmp_path):
    """It reads no bucket and writes nothing into ~/.ssh/config."""
    setup, run, _state, log = operator
    write_exe(tmp_path / "bin", "session-manager-plugin", "exit 0\n")
    write_exe(tmp_path / "bin", "ssh", f'printf "%s\\n" "$@" > {tmp_path}/ssh.args\n')
    setup({"i-0new": {"state": "running"}})
    r = run("ssh", "nvidia-smi", "-L")
    assert r.returncode == 0, r.stdout + r.stderr
    conf = tmp_path / ".ssh/pai-desktop.conf"
    assert "ssh-proxy ubuntu %p" in conf.read_text() and (tmp_path / ".ssh/pai-desktop_ed25519.pub").exists()
    assert (tmp_path / "ssh.args").read_text().splitlines() == ["-F", str(conf), "pai-desktop", "nvidia-smi", "-L"]
    assert "i-0new" in r.stderr
    assert "PhysicalAiAutoBase" not in log.read_text() and "artifacts/bucket" not in log.read_text()
    assert not (tmp_path / ".ssh/config").exists()


def test_desktop_ssh_refuses_without_the_plugin_or_a_desktop(operator, tmp_path):
    setup, run, _state, log = operator
    write_exe(tmp_path / "bin", "ssh", "exit 0\n")
    setup({})
    r = run("ssh", PATH=f"{tmp_path / 'bin'}:/usr/bin:/bin")  # no session-manager-plugin on this PATH
    assert r.returncode != 0 and "session-manager-plugin not found" in r.stderr
    write_exe(tmp_path / "bin", "session-manager-plugin", "exit 0\n")
    r = run("ssh")
    assert r.returncode != 0 and f"no desktop running in us-east-2 ({CLI} desktop launch)" in r.stderr


def test_a_run_command_whose_state_cannot_be_read_ends_the_wait(operator):
    """No state comes back on missing permissions or an expired token."""
    setup, run, _state, log = operator
    setup({"i-0r": {"state": "running"}}, invocation_status="")
    r = run("refresh", PAI_SSM_POLL_S="0")
    assert r.returncode == 1 and "could not be read 12 times in a row" in r.stderr, r.stdout + r.stderr
    assert log.read_text().count("ssm get-command-invocation") == 12


def test_ssh_proxy_does_not_look_up_the_bucket(operator, tmp_path):
    setup, run, _state, log = operator
    setup({"i-0r": {"state": "running"}})
    r = run("ssh-proxy", "ubuntu", "22", SSH_KEY=str(tmp_path / "k"), PAI_KNOWN_HOSTS=str(tmp_path / "kh"))
    assert r.returncode == 0, r.stdout + r.stderr
    calls = log.read_text()
    assert "artifacts/bucket" not in calls and "desktop/launch-template-id" in calls and "AWS-StartSSHSession" in calls
    r = run("ssh-proxy", "x;id", "22", SSH_KEY=str(tmp_path / "k"), PAI_KNOWN_HOSTS=str(tmp_path / "kh"))
    assert r.returncode != 0 and "bad user or port" in r.stderr
    log.write_text("")
    run("password")  # reads the running desktop's parameter, never the bucket
    calls = log.read_text()
    assert "desktop/launch-template-id" in calls and "artifacts/bucket" not in calls


def test_image_of_a_persistent_desktop_needs_confirm(operator):
    """IMAGE_CLEAN wipes weights, scenes, tokens and the EULA marker from the live disk."""
    setup, run, _state, log = operator
    setup({"i-0p": {"state": "running", "persistent": True}}, {"i-0p": "[PHASE +5s] DESKTOP READY: x\n"})
    r = run("image", DRY_RUN="1")  # the plan lists what goes and runs nothing on the desktop
    assert (
        r.returncode == 0
        and "Hugging Face" in r.stdout
        and not re.search(r"ssm send-command|create-image", log.read_text())
    ), r.stdout + r.stderr
    r = run("image")
    assert r.returncode != 0 and "CONFIRM=1" in r.stdout and "Hugging Face" in r.stdout, r.stdout + r.stderr
    assert "ssm send-command" not in log.read_text()
    r = run("image", CONFIRM="1")
    assert "ssm send-command" in log.read_text()  # goes on to the image check (the fake stops at create-image)
    log.write_text("")
    setup({"i-0n": {"state": "running"}}, {"i-0n": "[PHASE +5s] DESKTOP READY: x\n"})
    run("image")
    assert "ssm send-command" in log.read_text()  # a non-persistent desktop needs no CONFIRM


# --- pai-install claude-code / kiro-cli ----------------------------------------------------------------------
# Bedrock model ARNs for the fake allow list (-c desktopBedrockModels)
PROFILE = f"arn:aws:bedrock:us-east-2:{cfn.TEST_ACCOUNT}:inference-profile/us.anthropic.example-v1:0"
FM = "arn:aws:bedrock:us-east-2::foundation-model/anthropic.example-v1:0"
SONNET = f"arn:aws:bedrock:us-east-2:{cfn.TEST_ACCOUNT}:inference-profile/us.anthropic.example-sonnet-v1:0"
HAIKU = f"arn:aws:bedrock:us-east-2:{cfn.TEST_ACCOUNT}:inference-profile/us.anthropic.example-haiku-v1:0"


def _claude_env(tmp_path, aws_body: str) -> dict:
    """PATH with a fake aws (`aws_body`) and a fake npm that installs a `claude` printing its version."""
    stubs = tmp_path / "bin"
    stubs.mkdir(exist_ok=True)
    write_exe(stubs, "aws", aws_body)
    write_exe(
        stubs,
        "npm",
        f'echo "npm $*" >> {tmp_path}/npm.log; mkdir -p "$HOME/.local/bin"; '
        f'printf "#!/bin/sh\\necho {pins_env()["PIN_CLAUDE_CODE_VERSION"]} (Claude Code)\\n" '
        '> "$HOME/.local/bin/claude"; '
        'chmod +x "$HOME/.local/bin/claude"\n',
    )
    return {
        **os.environ,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "AWS_REGION": "us-east-2",
        "PAI_DESKTOP_LIB": str(DESKTOP / "lib.sh"),
        "PAI_PINS_ENV": str(write_pins_env(tmp_path / "pins.env")),
    }


def _pai_install(env: dict, *args: str, **extra) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(DESKTOP / "bin/pai-install"), *args],
        env={**env, **extra},
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.fixture
def claude(tmp_path):
    arns = f"{PROFILE},{FM}"
    env = _claude_env(
        tmp_path,
        f'case "$*" in *desktop/bedrock-models*) [ -n "${{NO_BEDROCK:-}}" ] && exit 254; '
        f'echo "{arns}" ;; *) exit 254 ;; esac\n',
    )

    def run(*args, **extra):
        return _pai_install(env, *args, **extra)

    return run, tmp_path, arns


@needs_jq
def test_claude_code_uses_bedrock_without_changing_permissions(claude):
    run, home, arns = claude
    (home / ".claude").mkdir()
    (home / ".claude/settings.json").write_text(json.dumps({"theme": "dark", "env": {"FOO": "1"}}))
    r = run("claude-code")
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads((home / ".claude/settings.json").read_text())
    first = arns.split(",")[0]  # the inference profile. No Haiku listed → the background model is the main one
    assert s["env"] == {
        "FOO": "1",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "AWS_REGION": "us-east-2",
        "ANTHROPIC_MODEL": first,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": first,
        "ANTHROPIC_SMALL_FAST_MODEL": first,
    }
    assert s["theme"] == "dark" and "permissions" not in s
    assert f"@anthropic-ai/claude-code@{pins_env()['PIN_CLAUDE_CODE_VERSION']}" in (home / "npm.log").read_text()
    text = (DESKTOP / "bin/pai-install").read_text()
    assert "defaultMode" not in text and "bypassPermissions" not in text and "dangerously" not in text


def test_claude_code_needs_the_bedrock_opt_in(claude):
    run, home, _arns = claude
    r = run("claude-code", NO_BEDROCK="1")
    assert r.returncode == 1 and "[tools.desktop] bedrock = true" in r.stdout
    assert not (home / ".claude/settings.json").exists()
    r = run("claude-code", CLAUDE_MODEL="arn:aws:bedrock:us-east-2::foundation-model/other")
    assert r.returncode == 1 and "not in the allowed list" in r.stdout
    r = run("claude-code", CLAUDE_SMALL_MODEL="x")
    assert r.returncode == 1 and "CLAUDE_SMALL_MODEL=x is not in the allowed list" in r.stdout


@needs_jq
@pytest.mark.parametrize(
    "models,main,small",
    [
        ((FM, SONNET, HAIKU), SONNET, HAIKU),  # not a foundation model listed first
        ((HAIKU, SONNET), SONNET, HAIKU),  # not a Haiku listed first
        ((HAIKU,), HAIKU, HAIKU),  # only a Haiku: the main model too, with a note
    ],
)
def test_claude_code_picks_a_listed_inference_profile_and_a_listed_haiku(tmp_path, models, main, small):
    """allow_bedrock permits only the listed ARNs, never an unlisted default."""
    r = _pai_install(_claude_env(tmp_path, f'echo "{",".join(models)}"\n'), "claude-code")
    assert r.returncode == 0, r.stdout + r.stderr
    e = json.loads((tmp_path / ".claude/settings.json").read_text())["env"]
    assert (e["ANTHROPIC_MODEL"], e["ANTHROPIC_DEFAULT_HAIKU_MODEL"], e["ANTHROPIC_SMALL_FAST_MODEL"]) == (
        main,
        small,
        small,
    )
    assert ("the main model is Haiku" in r.stdout) is (main == HAIKU)


def test_kiro_cli_warns_that_content_leaves_the_account(tmp_path):
    """Kiro CLI uses the user's own Kiro service, not Bedrock in this account, so the notice names the
    PhysicalAI-AV-derived data that it must not read. The notice comes also when it is installed."""
    env = _claude_env(tmp_path, "exit 254\n")
    write_exe(tmp_path / "bin", "kiro-cli", "exit 0\n")  # installed: nothing is downloaded
    r = _pai_install(env, "kiro-cli")
    assert r.returncode == 0, r.stdout + r.stderr
    notice = " ".join(r.stdout.split())
    for needle in (
        "outside this AWS account",
        "PhysicalAI-AV-derived data",
        "~/pai-fiftyone",
        "~/pai-mcap",
        "IAM Identity Center",
    ):
        assert needle in notice, needle


def test_kiro_cli_runs_only_the_pinned_installer(tmp_path):
    stubs, ran = tmp_path / "bin", tmp_path / "ran"
    stubs.mkdir()
    served = write_exe(tmp_path, "installer", f'echo ran > "{ran}"\n', plain=True)
    write_exe(stubs, "curl", f'while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done; cp "{served}" "$out"\n')
    env = {
        **os.environ,
        "PATH": f"{stubs}:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(tmp_path / "home"),
        "PAI_DESKTOP_LIB": str(DESKTOP / "lib.sh"),
        "PAI_PINS_ENV": str(write_pins_env(tmp_path / "pins.env")),
        "PAI_FETCH_VERIFIED": str(ROOT / "scripts/fetch_verified.sh"),
    }
    r = _pai_install(env, "kiro-cli", KIRO_CLI_INSTALLER_SHA256=hashlib.sha256(served.read_bytes()).hexdigest())
    assert r.returncode == 0 and ran.exists(), r.stdout + r.stderr
    ran.unlink()
    r = _pai_install(env, "kiro-cli")  # the pinned sha256 is not that of the served file
    assert r.returncode != 0 and "sha256 mismatch" in r.stderr and not ran.exists(), r.stdout + r.stderr


def test_sim_auto_prints_the_licence_of_nvidias_scenes_before_the_first_download(tmp_path):
    """The NVIDIA Autonomous Vehicle Dataset License Agreement, at the pinned revision."""
    env = _claude_env(tmp_path, "exit 254\n")
    write_exe(tmp_path / "bin", "nvidia-smi", "echo 97887\n")  # a GPU with 80 GB or more
    write_exe(tmp_path / "bin", "git", 'echo "[git $1]"; exit 1\n')  # the first clone fails: nothing more runs
    r = _pai_install(env, "sim-auto")
    assert r.returncode == 1 and "cannot check out FlashDreams" in r.stdout, r.stdout + r.stderr
    rev = pins_env()["PIN_OMNI_DREAMS_SCENES_REV"]
    assert f"nvidia/omni-dreams-scenes at {rev}" in r.stdout and f"omni-dreams-scenes/blob/{rev}/LICENSE" in r.stdout
    assert r.stdout.index("NVIDIA Autonomous Vehicle Dataset License Agreement") < r.stdout.index("[git clone]")


# --- stack ---------------------------------------------------------------------------------------------------
def _lt(asm):
    (lt,) = asm.resources("PhysicalAiAutoDesktop", "AWS::EC2::LaunchTemplate").values()
    return lt["Properties"]["LaunchTemplateData"]


def test_root_volume_matches_the_cost_estimate_and_goes_with_the_instance(default_asm):
    """The volume's other settings: test_hardening.py."""
    (bdm,) = _lt(default_asm)["BlockDeviceMappings"]
    ebs, size = bdm["Ebs"], (ds.ROOT_VOLUME_GB, ds.ROOT_VOLUME_IOPS, ds.ROOT_VOLUME_THROUGHPUT)
    assert (ebs["VolumeSize"], ebs["Iops"], ebs["Throughput"]) == size
    assert 'ROOT_VOLUME="{} {} {}"'.format(*size) in DESKTOP_SH.read_text()
    assert ebs["DeleteOnTermination"] is True


def test_volume_initialization_rate_is_opt_in(default_asm):
    assert "VolumeInitializationRate" not in _lt(default_asm)["BlockDeviceMappings"][0]["Ebs"]
    asm = cfn.synth({"desktopVolumeInitRate": "200"})
    assert _lt(asm)["BlockDeviceMappings"][0]["Ebs"]["VolumeInitializationRate"] == 200
    with pytest.raises(RuntimeError, match=re.escape("[tools.desktop] volume_init_rate must be 100-300")):
        cfn.synth({"desktopVolumeInitRate": "50"})


def test_bedrock_is_opt_in_and_scoped_to_the_listed_models(default_asm):
    arns = [PROFILE, FM, "arn:aws:bedrock:us-west-2::foundation-model/anthropic.example-v1:0"]
    assert not [
        k
        for k in default_asm.resources("PhysicalAiAutoDesktop", "AWS::IAM::ManagedPolicy")
        if k.startswith("DesktopBedrockPolicy")
    ]
    asm = cfn.synth({"desktopBedrock": "true", "desktopBedrockModels": ",".join(arns)})
    (pol,) = [
        r
        for k, r in asm.resources("PhysicalAiAutoDesktop", "AWS::IAM::ManagedPolicy").items()
        if k.startswith("DesktopBedrockPolicy")
    ]
    (st,) = pol["Properties"]["PolicyDocument"]["Statement"]
    assert st["Effect"] == "Allow"
    assert sorted(cfn.as_list(st["Action"])) == ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
    assert sorted(cfn.as_list(st["Resource"])) == sorted(arns)
    names = {
        r["Properties"]["Name"]: r["Properties"]["Value"]
        for r in asm.resources("PhysicalAiAutoDesktop", "AWS::SSM::Parameter").values()
    }
    assert names["/pai-auto/desktop/bedrock-models"] == ",".join(arns)


@pytest.mark.parametrize("models", ["", "arn:aws:bedrock:us-east-2::foundation-model/*", "arn:aws:s3:::bucket/x"])
def test_bedrock_needs_explicit_model_arns(models):
    with pytest.raises(RuntimeError, match=re.escape("[tools.desktop] bedrock")):
        cfn.synth({"desktopBedrock": "true", "desktopBedrockModels": models})


def test_workspace_backup_is_per_instance_and_outside_runs(default_asm):
    """No GPU runner role can read the workspace prefix."""
    assert not [p for p in GPU_READ_PREFIXES if p.startswith("desktop/workspace") or p == "*"]
    stmts = [st for _lid, _r, st in cfn.iter_policy_statements(default_asm.templates["PhysicalAiAutoDesktop"])]
    hits = [
        (cfn.as_list(st["Action"]), cfn.render(r))
        for st in stmts
        for r in cfn.as_list(st.get("Resource"))
        if "desktop/workspace" in cfn.render(r)
    ]
    assert hits, "no workspace grant"
    for acts, res in hits:
        assert res.endswith("/desktop/workspace/${aws:userid}/*"), res
        assert all(a.startswith("s3:PutObject") or a.startswith("s3:Abort") for a in acts), acts
    # the repository bundle read must not reach the workspace copies or logs of other desktops
    reads = [
        cfn.render(r)
        for st in stmts
        if "s3:GetObject" in cfn.as_list(st["Action"])
        for r in cfn.as_list(st.get("Resource"))
    ]
    assert not [r for r in reads if r.endswith("/desktop/*")], reads


def test_stack_has_no_inbound_path(default_asm):
    """People reach the desktop through SSM only (test_hardening.py: no public IP)."""
    types = {r["Type"] for r in default_asm.templates["PhysicalAiAutoDesktop"]["Resources"].values()}
    assert not types & {
        "AWS::EC2::SecurityGroupIngress",
        "AWS::ElasticLoadBalancingV2::LoadBalancer",
        "AWS::EC2::EIP",
        "AWS::EC2::SecurityGroup",
    }


# --- Keep running while idle (IDLE_STOP=0): the hard limit always stays ---------------------------------------------
def test_no_idle_stop_reaches_the_setup_and_keeps_the_hard_limit(operator):
    """The user data's safety-net shutdown stays either way."""
    setup, run, state, _log = operator
    for extra, want in (
        ({}, ("IM=30", "DH=8", "IS=1")),
        ({"IDLE_STOP": "0", "DESKTOP_HOURS": "48"}, ("IM=30", "DH=48", "IS=0")),
    ):
        setup({})
        r = run("launch", **extra)
        assert r.returncode == 0, r.stdout + r.stderr
        ud = json.loads(state.read_text())["user_data"]
        assert all(f"\n{w}\n" in ud for w in want), ud[:400]
        assert 'IDLE_STOP="$IS" DESKTOP_HOURS="$DH"' in ud and "\nshutdown -h +720 " in ud


def test_the_hard_limit_is_bounded_and_never_off(operator):
    setup, run, _state, log = operator
    setup({})
    for hours in ("0", "169", "off"):
        r = run("launch", DESKTOP_HOURS=hours)
        assert r.returncode == 1 and "DESKTOP_HOURS" in r.stderr and "run-instances" not in log.read_text(), hours
    assert run("launch", IDLE_STOP="no").returncode == 1


def test_a_running_desktop_gets_no_idle_stop_through_the_apply_path(operator):
    """launch on a running desktop applies only the given limits. Without any it refuses."""
    setup, run, state, log = operator
    setup({"i-0r": {"state": "running"}})
    assert run("launch").returncode == 1
    plan = run("launch", IDLE_STOP="0", DRY_RUN="1")
    assert plan.returncode == 0 and "would apply IDLE_STOP=0 to the running desktop i-0r" in plan.stdout
    assert "ssm" not in json.loads(state.read_text())
    r = run("launch", IDLE_STOP="0")
    assert r.returncode == 0, r.stdout + r.stderr
    (script,) = json.loads(state.read_text())["ssm"]
    assert script.startswith("IM=''\nDH=''\nIS=0\nCLI=") and "run-instances" not in log.read_text()


def test_persist_apply_turns_idle_stop_off_and_keeps_the_deadline(box):
    profile = box.tmp / "pai.sh"
    profile.write_text("export BUCKET=bkt PAI_REPO=/x IDLE_MINUTES=30\n")
    deadline = int(time.time()) + 3600
    (box.state / "deadline").write_text(f"{IID} {deadline} boot-b\n")
    r = _persist_apply(box, "IM=\nDH=\nIS=0\nCLI=pai\n", PAI_PROFILE=str(profile))
    assert r.returncode == 0 and "applied: idle stop: off, hard limit at " in r.stdout, r.stdout + r.stderr
    assert "IDLE_STOP=0\n" in (box.tmp / "default-desktop").read_text() and "IDLE_STOP=0" in profile.read_text()
    assert (box.state / "deadline").read_text().split()[1] == str(deadline)  # the hard limit is untouched
    assert "systemctl restart desktop-session-watcher.service" in box.calls_text()


def test_persist_apply_of_the_hours_alone_restarts_the_watcher(box):
    """The watcher writes the limits line of `desktop status` when it starts, so a new hard limit restarts it."""
    (box.state / "deadline").write_text(f"{IID} 1000 boot-a\n")
    r = _persist_apply(box, "IM=\nDH=2\nIS=\nCLI=pai\n")
    assert r.returncode == 0 and "systemctl restart desktop-session-watcher.service" in box.calls_text(), r.stdout


def test_persist_apply_on_a_watcher_without_idle_stop_changes_nothing(box):
    """IDLE_STOP needs a watcher that reads it, and no limit may be half applied."""
    old = box.tmp / "old-desktop"
    old.mkdir()
    shutil.copy(LIB, old / "lib.sh")
    (old / "session-watcher.sh").write_text("# an older watcher\n")
    before = (box.tmp / "default-desktop").read_text()
    (box.state / "deadline").write_text(f"{IID} 1000 boot-a\n")
    r = _persist_apply(
        box, "IM=45\nDH=2\nIS=0\nCLI=pai\n", PAI_DESKTOP_LIB=str(old / "lib.sh"), PAI_PROFILE=str(box.tmp / "pai.sh")
    )
    want = f"FAIL: {old}/session-watcher.sh differs from this checkout: deploy PhysicalAiAutoBase, then pai desktop refresh"
    assert r.returncode == 1 and want in r.stdout and "nothing was changed" in r.stdout, r.stdout
    assert (box.tmp / "default-desktop").read_text() == before
    assert (box.state / "deadline").read_text() == f"{IID} 1000 boot-a\n" and "systemctl" not in box.calls_text()

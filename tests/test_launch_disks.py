"""Faster disks for the GPU launches: gp3 IOPS and throughput (stacks/launch_template.py) and the NVMe instance-store
step after the billing guard (stacks/sfn_runner/instance_store.sh). Stubs only: no test touches a real disk."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import cfn
from helpers import code_only, run_bash, write_exe
from stacks import desktop_stack, layout
from stacks.launch_template import INSTANCE_STORE, ROOT_IOPS, ROOT_THROUGHPUT, RUN_ID_FROM_TAG
from stacks.sfn_runner import stages as S
from test_orchestration_backends import _direct_launch

ROOT = cfn.REPO_ROOT
HELPER = ROOT / "stacks/sfn_runner/instance_store.sh"
LAUNCH_LIB = ROOT / "bin/lib/launch.sh"

# Templates whose own user data starts a runner. Not the desktop: PERSIST=1 stops it, and a stop empties an
# instance store
RUNNER_LTS = {
    ("PhysicalAiAutoAlpaSim", "AlpaSimLt"),
    ("PhysicalAiAutoCurate", "CurateLt"),
    ("PhysicalAiAutoTransfer", "TransferLt"),
    ("PhysicalAiAutoAutolabel", "AutolabelLt"),
    ("PhysicalAiAutoAutolabelTrain", "AutolabelTrainLt"),
    ("PhysicalAiAutoAlpamayo", "AlpamayoLt"),
}
BATCH_LTS = {
    ("PhysicalAiAutoGpuBatch", "GpuBatchLt"),
    ("PhysicalAiAutoGpuBatch", "GpuBatchPrefetchLt"),
    ("PhysicalAiAutoIngest", "AnonymiseLt"),
    ("PhysicalAiAutoIngest", "CaptionLt"),
    ("PhysicalAiAutoSearch", "EmbedHostLt"),
}
DESKTOP_LT = ("PhysicalAiAutoDesktop", "DesktopLt")
NOT_GPU = {("PhysicalAiAutoLineage", "RunnerLt")}  # t3.large lineage runner

EBS = "/dev/nvme0n1 Amazon Elastic Block Store\n"
STORE = "/dev/nvme{n}n1 Amazon EC2 NVMe Instance Storage\n"
BINDS = [
    ("/scratch/docker", "/var/lib/docker"),
    ("/scratch/containerd", "/var/lib/containerd"),
    ("/scratch/ubuntu", "/home/ubuntu"),
]


def _lts(asm):
    for stack, lid, r in asm.all_resources("AWS::EC2::LaunchTemplate"):
        yield (stack, cfn.base_id(lid)), r["Properties"]["LaunchTemplateData"]


def _user_data(d) -> str:
    ud = d.get("UserData")
    return cfn.render(ud["Fn::Base64"]) if isinstance(ud, dict) and "Fn::Base64" in ud else cfn.render(ud or "")


# --- (a) gp3 IOPS and throughput ------------------------------------------------------------------------------
def test_gpu_root_volumes_carry_the_provisioned_iops_and_throughput(full_asm):
    """The gp3 baseline is 3000 IOPS and 125 MiB/s. bin/desktop.sh prices a kept desktop volume from ROOT_VOLUME_*."""
    assert ROOT_IOPS > 3000 and ROOT_THROUGHPUT > 125
    seen = set()
    for key, d in _lts(full_asm):
        if key in NOT_GPU:
            continue
        want = (
            (desktop_stack.ROOT_VOLUME_IOPS, desktop_stack.ROOT_VOLUME_THROUGHPUT)
            if key == DESKTOP_LT
            else (ROOT_IOPS, ROOT_THROUGHPUT)
        )
        for b in d["BlockDeviceMappings"]:
            ebs = b["Ebs"]
            assert (ebs["VolumeType"], ebs.get("Iops"), ebs.get("Throughput")) == ("gp3", *want), (key, ebs)
            assert ebs["Iops"] <= 500 * ebs["VolumeSize"] and ebs["Throughput"] * 4 <= ebs["Iops"], (key, ebs)
        seen.add(key)
    assert RUNNER_LTS | BATCH_LTS | {DESKTOP_LT} <= seen, sorted(seen)


# --- (b) the instance-store helper, against stubs -------------------------------------------------------------
def _helper(tmp_path, devices: str, mounts: str = "", fail: str | None = None, lsblk: bool = True):
    """instance_store.sh with recording stubs; a stub whose `name args` matches `fail` exits 1."""
    box, calls = tmp_path / "box", tmp_path / "calls"
    box.mkdir()
    pattern = (fail or "@none@").replace(" ", "\\ ")  # one case pattern; * stays a glob
    for name in ("mdadm", "mkfs.xfs", "mkdir", "mount", "rmdir", "systemctl", "cp", "chown", "chmod"):
        write_exe(box, name, f'echo "{name} $*" >> "$CALLS"\ncase "{name} $*" in {pattern}) exit 1 ;; esac\n')
    write_exe(
        box,
        "lsblk",
        'case "$*" in *NAME,MODEL*) printf %s "$DEVICES" ;; *MOUNTPOINT*) printf %s "$MOUNTS" ;; esac\n'
        if lsblk
        else "exit 127\n",
    )
    # "bash" on this PATH is the caller's bash, not /bin/bash (bash 3.2 on macOS)
    (box / "bash").symlink_to(shutil.which("bash"))
    r = subprocess.run(
        [
            "bash",
            "-c",
            'set -uo pipefail\n. "$1"\n'
            'echo "PAI_SCRATCH=${PAI_SCRATCH-<unset>}"\necho "UV_CACHE_DIR=${UV_CACHE_DIR-<unset>}"\n',
            "_",
            str(HELPER),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{box}:/usr/bin:/bin", "CALLS": str(calls), "DEVICES": devices, "MOUNTS": mounts},
    )
    exports = dict(
        line.split("=", 1) for line in r.stdout.splitlines() if line.startswith(("PAI_SCRATCH=", "UV_CACHE_DIR="))
    )
    return r, (calls.read_text().splitlines() if calls.exists() else []), exports


UNSET = {"PAI_SCRATCH": "<unset>", "UV_CACHE_DIR": "<unset>"}
ON_SCRATCH = {"PAI_SCRATCH": "/scratch", "UV_CACHE_DIR": "/scratch/uv-cache"}


@pytest.mark.parametrize("devices,lsblk", [(EBS, True), ("", True), (EBS, False)], ids=["ebs-only", "none", "no-lsblk"])
def test_no_instance_store_changes_nothing(tmp_path, devices, lsblk):
    """No /scratch: the Alpamayo benches test for it."""
    r, calls, exports = _helper(tmp_path, devices, lsblk=lsblk)
    assert r.returncode == 0 and calls == [] and exports == UNSET, (r.stdout, r.stderr, calls)
    assert "[disk] no NVMe instance store: the root volume holds the work" in r.stdout


@pytest.mark.parametrize(
    "fail,mounts",
    [("mkfs.xfs*", ""), ("mount -o noatime*", ""), ("mount --bind /opt/dlami/nvme /scratch", "\n/opt/dlami/nvme\n")],
)
def test_a_store_that_does_not_mount_falls_back_to_the_root_volume(tmp_path, fail, mounts):
    r, calls, exports = _helper(tmp_path, EBS + STORE.format(n=1), mounts=mounts, fail=fail)
    assert r.returncode == 0 and exports == UNSET, (r.stdout, calls)
    assert not [c for c in calls if c.startswith("systemctl") or c.startswith("mount --bind /scratch/")], calls
    assert "the root volume holds the work" in r.stdout
    assert calls[-1] == "rmdir /scratch", "no empty /scratch is left behind (the Alpamayo benches test for it)"


def test_one_store_holds_docker_containerd_home_and_the_uv_cache(tmp_path):
    r, calls, exports = _helper(tmp_path, EBS + STORE.format(n=1))
    assert r.returncode == 0 and exports == ON_SCRATCH, (r.stdout, r.stderr)
    assert calls[:3] == [
        "mkfs.xfs -f -q -K /dev/nvme1n1",
        "mkdir -p /scratch",
        "mount -o noatime /dev/nvme1n1 /scratch",
    ]
    assert not [c for c in calls if "/dev/nvme0n1" in c], "the EBS root volume is never touched"
    stop = calls.index("systemctl stop docker.socket docker.service containerd.service")
    start = calls.index("systemctl start containerd.service docker.service")
    for src, dst in BINDS:
        copy, bind = calls.index(f"cp -a {dst}/. {src}/"), calls.index(f"mount --bind {src} {dst}")
        assert stop < copy < bind < start, (src, calls)
        assert f"chown --reference={dst} {src}" in calls and f"chmod --reference={dst} {src}" in calls
    assert "mkdir -p /scratch/uv-cache" in calls and "[disk] NVMe instance store (1 device(s)) at /scratch" in r.stdout


def test_several_stores_are_one_raid0_or_the_first_alone(tmp_path):
    (tmp_path / "raid").mkdir()
    devices = EBS + STORE.format(n=1) + STORE.format(n=2)
    r, calls, exports = _helper(tmp_path / "raid", devices)
    assert exports == ON_SCRATCH and calls[:2] == [
        "mdadm --create /dev/md0 --run --level=0 --raid-devices=2 /dev/nvme1n1 /dev/nvme2n1",
        "mkfs.xfs -f -q -K /dev/md0",
    ]
    (tmp_path / "single").mkdir()
    r, calls, exports = _helper(tmp_path / "single", devices, fail="mdadm*")
    assert exports == ON_SCRATCH and calls[1] == "mkfs.xfs -f -q -K /dev/nvme1n1", calls
    assert "[disk] RAID 0 of 2 devices failed: /dev/nvme1n1 only" in r.stdout


@pytest.mark.parametrize(
    "mounts,bind",
    [("\n/opt/dlami/nvme\n", ["mkdir -p /scratch", "mount --bind /opt/dlami/nvme /scratch"]), ("/scratch\n", [])],
)
def test_a_mounted_store_is_used_and_never_formatted(tmp_path, mounts, bind):
    """Mounted by the AMI or by anything before the user data."""
    r, calls, exports = _helper(tmp_path, EBS + STORE.format(n=1) + STORE.format(n=2), mounts=mounts)
    assert exports == ON_SCRATCH and not [c for c in calls if c.startswith(("mkfs", "mdadm"))], calls
    assert calls[: len(bind)] == bind and calls[len(bind)].startswith("systemctl stop"), calls


def test_a_directory_that_does_not_copy_stays_on_the_root_volume(tmp_path):
    r, calls, exports = _helper(tmp_path, EBS + STORE.format(n=1), fail="cp -a /var/lib/docker/.*")
    assert exports == ON_SCRATCH and "[disk] /var/lib/docker stays on the root volume" in r.stdout
    assert "mount --bind /scratch/docker /var/lib/docker" not in calls
    assert {f"mount --bind {s} {d}" for s, d in BINDS[1:]} <= set(calls)
    assert calls.index("systemctl start containerd.service docker.service") > calls.index(
        "mount --bind /scratch/ubuntu /home/ubuntu"
    ), "Docker starts again after the last bind"


def test_the_helper_keeps_the_billing_guards_and_traces_nothing():
    code = code_only(HELPER.read_text())
    assert "shutdown" not in code and not re.search(r"\bset\s+-[a-wyz]*x|\bbash\s+-[a-wyz]*x", code)
    assert "chown -R" not in code, "a recursive chown of /scratch would change Docker's data"
    assert len(HELPER.read_bytes()) < 3 * 1024, "the helper is in every runner's user data (16 KiB limit)"


# --- the helper in every runner's user data, right after the billing guard -----------------------------------
def _after_guard(ud: str, where: str) -> None:
    """The helper follows the first `shutdown -h +N` line directly, once, and nothing before it downloads or pulls."""
    helper = HELPER.read_text().rstrip("\n")
    lines = ud.splitlines()
    guard = next(i for i, line in enumerate(lines) if line.startswith("shutdown -h +"))
    assert "\n".join(lines[guard + 1 : guard + 1 + len(helper.splitlines())]) == helper, where
    assert ud.count(helper) == 1 and ud.count("pai_instance_store()") == 1, where
    before = ud[: ud.index(helper)]
    assert not [k for k in ("aws ", "docker ", "curl ") if k in before], (where, before)


@pytest.mark.parametrize("stage", sorted(S.STAGES))
def test_step_functions_user_data_runs_the_helper_after_the_guard(stage):
    params = {"transfer": {"PRESET": "snow", "CLIPS": "s3://b/clips/a.mp4"}, "transfer-mv": {"PRESET": "snow"}}
    ud = S.user_data(stage, bucket="b", run_id="r1", params=params.get(stage, {}))
    _after_guard(ud, stage)
    assert len(ud.encode()) < S.USER_DATA_MAX_BYTES


def test_launch_template_user_data_runs_the_helper_after_the_guard(full_asm):
    """A new runner template fails here until it runs the helper."""
    uds = {key: _user_data(d) for key, d in _lts(full_asm)}
    assert {key for key, ud in uds.items() if "setsid nohup" in ud} - {DESKTOP_LT} == RUNNER_LTS
    for key in RUNNER_LTS:
        _after_guard(uds[key], str(key))
        assert len(uds[key].encode()) < S.USER_DATA_MAX_BYTES, key
    assert "pai_instance_store" not in uds[DESKTOP_LT], "the desktop keeps its work on EBS (PERSIST=1 stops it)"
    assert INSTANCE_STORE == HELPER.read_text().rstrip("\n").splitlines()


# Their own user data takes the run ID from the RunId tag that their launchers allocate. Only Transfer writes boot
# logs: the Alpamayo benches upload their own.
BOOT_LOG_LTS = {("PhysicalAiAutoTransfer", "TransferLt")}
TAG_LTS = BOOT_LOG_LTS | {("PhysicalAiAutoAlpamayo", "AlpamayoLt")}


def test_the_transfer_and_alpamayo_templates_check_the_run_id_tag_before_any_aws_call(full_asm, tmp_path):
    """Only these templates put tags in IMDS."""
    block = "\n".join(RUN_ID_FROM_TAG)
    for key, d in _lts(full_asm):
        ud, tags = _user_data(d), (d.get("MetadataOptions") or {}).get("InstanceMetadataTags")
        if key in TAG_LTS:
            _after_guard(ud, str(key))
            assert ud.count(block) == 1 and "aws " not in ud[: ud.index(block)], key
            assert tags == "enabled", key
            if key in BOOT_LOG_LTS:
                # the boot logs go into the folder that layout.py gives for that run ID, never a shared one
                assert re.search(r'^RUN_DIR=\$\(.*run-folders \w+ transfer "\$RUN_ID"', ud, re.M), key
                assert re.search(r"^S3DBG=s3://\$BUCKET/\$\{RUN_DIR%/\}$", ud, re.M), (key, "the run's folder")
                assert set(re.findall(r"aws s3 cp \S+ (\S+)/[\w$-]+\.log\b", ud)) == {"$S3DBG"}, key
                assert "phase1" not in ud, key
        else:
            assert "tags/instance/RunId" not in ud and tags is None, key
    calls, rid = tmp_path / "shutdown.calls", layout.new_run_id(ms=1_800_000_000_000, rnd=7)
    write_exe(tmp_path, "shutdown", f'echo "shutdown $*" >> "{calls}"\n')
    (tmp_path / "run_id.sh").write_text(block + "\n")
    for tag, rc, out in ((rid, 0, f"{rid} 1\n"), ("i-0abc", 1, "no run ID")):
        write_exe(tmp_path, "curl", f'case "$*" in *RunId*) echo "{tag}" ;; *) echo token ;; esac\n')
        r = subprocess.run(
            ["bash", "-c", '. "$1"\necho "$RUN_ID $RUN_ATTEMPT"', "_", str(tmp_path / "run_id.sh")],
            capture_output=True,
            text=True,
            timeout=30,
            env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
        )
        assert r.returncode == rc and r.stdout.startswith(out), (tag, r.stdout, r.stderr)
    assert calls.read_text() == "shutdown -h +2\n", "only the tag that is not a ULID stops the instance"


def test_launcher_puts_the_helper_after_the_first_guard_or_fails(tmp_path):
    """bin/lib/launch.sh pai_instance_store_ud (bin/run-gpu.sh, bin/search.sh)."""
    ud = tmp_path / "ud.sh"
    body = (
        "#!/bin/bash\nB=bucket\nset -uo pipefail\nshutdown -h +90   # guard\nTOKEN=x\n"
        'aws s3 cp "s3://$B/code/scripts/run_x.sh" /opt/run_x.sh || { shutdown -h +2; exit 1; }\n'
    )
    ud.write_text(body)

    def run():
        return subprocess.run(
            ["bash", "-c", '. "$1"; pai_instance_store_ud "$2"', "_", str(LAUNCH_LIB), str(ud)],
            capture_output=True,
            text=True,
            timeout=30,
        )

    r = run()
    assert r.returncode == 0, r.stderr
    _after_guard(ud.read_text(), "pai_instance_store_ud")
    assert ud.read_text().replace(HELPER.read_text(), "") == body, "nothing else changes"
    ud.write_text("#!/bin/bash\necho no guard\n")
    r = run()
    assert r.returncode != 0 and "no billing guard" in r.stderr and ud.read_text() == "#!/bin/bash\necho no guard\n"


@pytest.mark.parametrize(
    "stage,make_vars",
    [
        ("nurec", {"CLIP_ID": "25cd4769-5dcf-4b53-a351-bf2c5deb6124", "ALLOW_STALE_SCRIPTS": "1"}),
        ("alpasim", {}),
        ("alpagym", {}),
    ],
)
def test_direct_launch_user_data_runs_the_helper_after_the_guard(tmp_path, stage, make_vars):
    """`launch <stage> --orch ec2` with DRY_RUN=1 and a stub aws."""
    r, env = _direct_launch(tmp_path, stage, **make_vars)
    assert r.returncode == 0 and env is not None and env["UD_GUARD_MIN"], r.stdout + r.stderr
    _after_guard((tmp_path / "user-data.sh").read_text(), f"run-gpu.sh {stage}")


# --- the Batch runners work in the host folders that their job definitions share ------------------------------
@pytest.mark.parametrize("runner,names", [("run_nurec.sh", ["WORK"])])
def test_batch_runners_work_in_host_folders_that_their_job_definition_shares(full_asm, runner, names):
    """A sibling container's -v resolves on the host, so on Batch the work folders mount from the same host path."""
    shared = set()
    for _stack, _lid, res in full_asm.all_resources("AWS::Batch::JobDefinition"):
        p = res["Properties"]
        pairs = [
            (c, t.get("Volumes")) for t in p.get("EcsProperties", {}).get("TaskProperties", []) for c in t["Containers"]
        ]
        if "ContainerProperties" in p:
            pairs.append((p["ContainerProperties"], p["ContainerProperties"].get("Volumes")))
        for c, volumes in pairs:
            if {e["Name"]: e["Value"] for e in c.get("Environment") or []}.get("RUNNER") == runner:
                host = {v["Name"]: v["Host"]["SourcePath"] for v in volumes or []}
                mounts = c.get("MountPoints") or []
                shared = {m["ContainerPath"] for m in mounts if host.get(m["SourceVolume"]) == m["ContainerPath"]}
    text = (ROOT / "scripts" / runner).read_text()
    script = "\n".join(re.search(rf"^{n}=.*$", text, re.M).group() for n in names) + '\nfor n; do echo "${!n}"; done\n'

    def folders(**env) -> list[str]:
        r = run_bash(script, *names, capture_output=True, text=True, timeout=30, env={"PATH": "/usr/bin:/bin", **env})
        assert r.returncode == 0 and len(r.stdout.split()) == len(names), (r.stdout, r.stderr)
        return r.stdout.split()

    assert shared and set(folders()) <= shared, (folders(), shared)
    assert all(f.startswith("/scratch/") for f in folders(PAI_SCRATCH="/scratch")), runner

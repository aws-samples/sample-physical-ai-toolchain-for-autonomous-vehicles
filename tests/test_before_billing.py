"""Checks before billed work, offline: the HF token, the NGC key and the licences that a launch needs.

The scripts run in a copy of bin/, so a fake net_check.sh exists only there."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error

import pytest

from helpers import (
    CLI,
    ROOT,
    SETTINGS_ENV,
    catalog_python,
    code_only,
    load_module,
    run_bash,
    write_exe,
    write_pins_env,
)
from stacks import pins
from stacks.sfn_runner import stages as S

# run-instances has no capacity: a launch that gets that far passed the check
GPU_AWS = r"""echo "$*" >> "$FAKE_LOG"
case "$*" in
  *"get-parameter"*"/artifacts/bucket"*) echo gpu-bucket ;;
  *"get-parameter"*"/base/hf-secret-arn"*) echo arn:aws:secretsmanager:us-east-2:123456789012:secret:HfToken-AbCdEf ;;
  *"get-parameter"*"/base/ngc-secret-arn"*) echo arn:aws:secretsmanager:us-east-2:123456789012:secret:NgcApiKey-AbCdEf ;;
  *"get-parameter"*"/nurec/launch-template-id"*) echo lt-0abc ;;
  *"get-parameter"*"/base/vpc-id"*) echo vpc-0abc ;;
  *"get-parameter"*"/base/gpu-regions"*) echo us-east-2 ;;
  *"get-parameter"*"/datalake/bucket"*) echo lake-bucket ;;
  *"get-parameter"*) echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
  *"list-secret-version-ids"*HfToken*) echo "${FAKE_HF:-2}" ;;
  *"list-secret-version-ids"*) echo "${FAKE_NGC:-2}" ;;
  *"list-objects-v2"*) echo 0 ;;
  *"s3 cp s3://gpu-bucket/code/scripts/pins.env -"*) cat "$FAKE_PINS_ENV" ;;
  *"describe-subnets"*) printf 'subnet-0a\tus-east-2a\n' ;;
  *"describe-instance-type-offerings"*)
    for a in "$@"; do case "$a" in Name=instance-type,Values=*)
      for t in $(echo "${a#*Values=}" | tr , ' '); do printf '%s\tus-east-2a\n' "$t"; done ;; esac; done ;;
  *"run-instances"*) echo "An error occurred (InsufficientInstanceCapacity) none" >&2; exit 254 ;;
  *"describe-instances"*|*"describe-launch-templates"*|*"s3 ls"*) ;;
  *) echo None ;;
esac
"""


def _tree(tmp_path, net: tuple[int, str] | None = None):
    """bin/ copied without net_check.sh. With `net`, a fake net_check.sh prints its text and exits with its code."""
    repo = tmp_path / "repo"
    shutil.copytree(
        ROOT / "bin", repo / "bin", ignore=shutil.ignore_patterns("__pycache__", "pipeline-ui", "net_check.sh")
    )
    for rel in ("scripts", "stacks", "app.py", "pipeline_cli", "pyproject.toml"):
        (repo / rel).symlink_to(ROOT / rel)
    (repo / "cdk.json").write_text(json.dumps({"app": "python3 app.py", "context": {}}))
    if net:
        (repo / "bin/lib/net_check.sh").write_text(f"cat <<'OUT'\n{net[1]}\nOUT\nexit {net[0]}\n")
    return repo


def _env(tmp_path, body: str, **env) -> tuple[dict, object]:
    bindir, log = tmp_path / "fakebin", tmp_path / "aws.log"
    bindir.mkdir(exist_ok=True)
    write_exe(bindir, "aws", body)
    write_exe(bindir, "sleep", "exit 0\n")
    catalog_python(bindir)  # allocate gives a run ID without S3
    log.write_text("")
    # SETTINGS_ENV: stacks/ is a link, so stacks/config.py would read the checkout's pai.toml
    return {
        "PATH": f"{bindir}:{os.path.dirname(sys.executable)}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "REGION": "us-east-2",
        "FAKE_LOG": str(log),
        "FAKE_PINS_ENV": str(write_pins_env(bindir / "pins.env")),  # the deployed pins.env: the checkout's
        "PYTHON": str(bindir / "python"),
        **SETTINGS_ENV,
        **env,
    }, log


def test_a_placeholder_token_stops_a_gpu_launch_before_run_instances(tmp_path):
    """Before its run ID too (no data lake lookup)."""
    repo = _tree(tmp_path)
    for hf, stopped in (("1", True), ("2", False)):
        env, log = _env(tmp_path, GPU_AWS, FAKE_HF=hf)
        r = subprocess.run(
            ["bash", str(repo / "bin/run-gpu.sh"), "nurec"], capture_output=True, text=True, timeout=120, env=env
        )
        calls = log.read_text().splitlines()
        assert len([c for c in calls if "list-secret-version-ids" in c]) == 2, calls
        launched = [c for c in calls if "run-instances" in c]
        if stopped:
            assert r.returncode == 1 and not launched, r.stdout + r.stderr
            assert not [c for c in calls if "datalake/bucket" in c], calls
            assert "ERROR: HF token still holds the generated placeholder" in r.stderr
            assert f"run: {CLI} secrets set hf --region us-east-2" in r.stderr
            assert f"ERROR: {CLI} launch nurec: nothing was launched" in r.stderr
        else:
            assert launched and "placeholder" not in r.stderr, r.stderr
            # the training pulls both NuRec images: the plan checks that ECR has each
            ecr = " ".join(c for c in calls if "describe-images" in c)
            assert "pai-auto/cache/nurec-run " in ecr and "pai-auto/cache/nurec-tools " in ecr, calls


def test_the_world_model_renderers_need_no_nurec_image():
    """omnidreams and sim-auto render with their own world model: a missing NuRec fill does not stop them."""
    script = '. "$1/bin/lib/nurec_images.sh"; shift; for r in "$@"; do RENDERER=$r pai_nurec_image_needed alpasim; echo "$r=$?"; done'
    r = run_bash(
        script, ROOT, "", "nurec", "recorded", "omnidreams", "sim-auto", capture_output=True, text=True, timeout=30
    )
    assert r.stdout.split() == ["=0", "nurec=0", "recorded=0", "omnidreams=1", "sim-auto=1"], r.stdout + r.stderr


def test_a_region_without_physicalaiautobase_stops_a_gpu_launch_at_its_lookups(tmp_path):
    """Every PhysicalAiAutoBase publishes base/gpu-regions."""
    repo = _tree(tmp_path)
    env, log = _env(tmp_path, GPU_AWS.replace('  *"get-parameter"*"/base/gpu-regions"*) echo us-east-2 ;;\n', ""))
    r = subprocess.run(
        ["bash", str(repo / "bin/run-gpu.sh"), "nurec"], capture_output=True, text=True, timeout=120, env=env
    )
    calls = log.read_text().splitlines()
    assert r.returncode == 1, r.stdout + r.stderr
    assert f"PhysicalAiAutoBase not deployed in us-east-2: {CLI} infra deploy PhysicalAiAutoBase" in r.stderr
    assert not [
        c for c in calls if any(w in c for w in ("list-secret-version-ids", "datalake/bucket", "run-instances"))
    ]


def _check(tmp_path, net, *args, hf="2") -> tuple[int, str, list[str]]:
    """pai_launch_check in a tree whose net_check.sh prints and exits as `net` (None: no net_check.sh)."""
    repo = _tree(tmp_path / f"t{len(list(tmp_path.iterdir()))}", net)
    env, log = _env(tmp_path, GPU_AWS, FAKE_HF=hf, AWS_REGION="us-east-2")
    r = subprocess.run(
        ["bash", "-c", '. bin/lib/contract.sh; . bin/lib/secrets.sh; pai_launch_check "$@"', "x", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    return r.returncode, r.stderr, log.read_text().splitlines()


def test_the_net_check_decides_first_and_exit_5_falls_back_to_the_versions(tmp_path):
    refused = (
        "  FAIL  token: Hugging Face rejected the HF token (HTTP 401)\n  PASS  secret: NGC API key set\n"
        "  WARN  licence: nvidia/Cosmos-Transfer2.5-2B not accepted for this token"
    )
    rc, err, calls = _check(tmp_path, (3, refused), f"{CLI} launch transfer", "transfer")
    assert rc == 1 and "ERROR: HF token was not accepted (net check)" in err and "FAIL  token: Hugging Face" in err
    assert f"run: {CLI} secrets set hf --region us-east-2" in err
    assert "WARNING: net check: WARN  licence: nvidia/Cosmos-Transfer2.5-2B" in err
    assert not [c for c in calls if "secretsmanager" in c]  # the net check's answer, no version count
    # a host the run needs stops it, another host warns. CodeBuild (nonet) is outside the VPC
    nvcr = "  FAIL  network: nvcr.io: TLS handshake failed\n  PASS  network: huggingface.co reachable"
    rc, err, _ = _check(tmp_path, (4, nvcr), f"{CLI} launch nurec", "nurec")
    assert rc == 1 and "cannot reach a host the run needs" in err and "  FAIL  network: nvcr.io" in err
    rc, err, _ = _check(tmp_path, (4, "  FAIL  network: github.com: connect timed out"), f"{CLI} launch nurec", "nurec")
    assert rc == 0 and "WARNING: net check: FAIL  network: github.com" in err
    rc, err, _ = _check(tmp_path, (4, nvcr), f"{CLI} cache fill", "hf", "nonet")
    assert rc == 0, err
    # exit 4 with a token FAIL stops, also without the network. A key that no token line names falls back to the
    # version counts
    both = "  FAIL  token: HF token still holds the CDK placeholder\n  FAIL  network: github.com: connect timed out"
    for args in ((f"{CLI} launch nurec", "nurec"), (f"{CLI} cache fill", "hf", "nonet")):
        rc, err, _ = _check(tmp_path, (4, both), *args)
        assert rc == 1 and "ERROR: HF token was not accepted (net check)" in err, err
    rc, err, _ = _check(
        tmp_path, (4, "  FAIL  network: github.com: connect timed out"), f"{CLI} launch nurec", "nurec", hf="1"
    )
    assert rc == 1 and "ERROR: HF token still holds the generated placeholder" in err, err
    # exit 5 or no net_check.sh: the version counts decide
    for net in ((5, "  SKIP  network: check Lambda not deployed"), None):
        rc, err, calls = _check(tmp_path, net, f"{CLI} launch nurec", "nurec", hf="1")
        assert rc == 1 and "ERROR: HF token still holds the generated placeholder" in err, err
        assert len([c for c in calls if "list-secret-version-ids" in c]) == 2
    rc, err, _ = _check(tmp_path, (5, ""), f"{CLI} launch nurec", "nurec")
    assert rc == 0 and "exit 5 (not deployed or not invokable)" in err


def test_hf_repos_are_the_repositories_each_runner_checks():
    """HF_REPOS (net_check.sh --repos) are the repositories whose missing licence stops the runner
    (`hf_token_check … || fail`)."""
    assert set(S.HF_REPOS) == set(S.STAGES)

    def resolve(runner: str, text: str, words: str, seen: frozenset) -> set[str]:
        out = set(re.findall(r"\$\{\w+:\+([\w./-]+)\}", words))
        words = re.sub(r"\$\{\w+:\+[^}]*\}", "", words)
        for var in set(re.findall(r"\$\{?(\w+)", words)) - seen:
            values = re.findall(rf"(?<![\w$]){var}\+?=(\([^)]*\)|\S+)", text)
            found = set().union(*(resolve(runner, text, v.strip("()"), seen | {var}) for v in values))
            assert found, f"{runner}: ${var} names no repository"
            out |= found
        literals = re.sub(r"\$\{[^}]*\}|\$\w+", "", words)
        return out | set(re.findall(r"(?<![\w$./-])[A-Za-z0-9-]+/[A-Za-z0-9._-]+", literals))

    for stage, spec in S.STAGES.items():
        text = code_only((ROOT / "scripts" / spec["runner"]).read_text()).replace("\\\n", " ")
        body = text
        if mode := spec.get("fixed_env", {}).get("MODE"):
            body = re.search(rf"^run_{mode}\(\) \{{\n(.*?)^\}}$", text, re.S | re.M).group(1)
        repos = set()
        for args, handler in re.findall(r"\bhf_token_check\b([^|\n]*)\|\|([^\n]*)", body):
            if re.match(r"\s*(fail|die)\b", handler) or re.search(r";\s*exit\s+[1-9]", handler):
                repos |= resolve(spec["runner"], text, args, frozenset())
        assert set(S.HF_REPOS[stage]) == repos, stage
    for stage, conds in S.HF_REPOS_SOME_INPUTS.items():
        assert set(conds) <= set(S.HF_REPOS[stage]), stage
        assert {re.split(r"!?=", c)[0] for c in conds.values()} <= set(S.STAGES[stage]["env"]), stage


# A fake net_check.sh that logs its arguments; --repos reports the licence of FAKE_LIC_REPO (default: the first
# repository) missing when FAKE_LIC=3
NET_LOG = r"""echo "net_check $*" >> "$FAKE_LOG"
if [ "${1:-}" = --repos ] && [ "${FAKE_LIC:-0}" = 3 ]; then
  r=${FAKE_LIC_REPO:-${2%%,*}}
  echo "  FAIL  licence: pai-bot has not accepted the NVIDIA licence for $r: https://huggingface.co/$r"
  echo "        -> sign in to huggingface.co as the designated account and accept the licence on that page"
  exit 3
fi
echo "  PASS  token: Hugging Face accepted the token"
exit 0
"""


def test_a_launch_checks_its_stages_licences_and_a_missing_one_refuses_only_a_run_that_reads_it(tmp_path):
    ncore = "nvidia/PhysicalAI-Autonomous-Vehicles-NCore"
    missing = f"FAIL  licence: pai-bot has not accepted the NVIDIA licence for {ncore}: https://huggingface.co/{ncore}"
    clip, own = {"CLIP_ID": "25cd4769-5dcf-4b53-a351-bf2c5deb6124"}, {"DATASET_S3": "s3://gpu-bucket/datasets/own/"}
    for n, (lic, inputs, stopped) in enumerate((("3", clip, True), ("3", own, False), ("0", clip, False))):
        repo = _tree(tmp_path / f"t{n}")
        (repo / "bin/lib/net_check.sh").write_text(NET_LOG)
        env, log = _env(tmp_path, GPU_AWS, FAKE_LIC=lic, **inputs)
        r = subprocess.run(
            ["bash", str(repo / "bin/run-gpu.sh"), "nurec"], capture_output=True, text=True, timeout=120, env=env
        )
        calls = log.read_text().splitlines()
        # nurec reads no NGC key (its images come from private ECR), so the licence call is the only one: no plain
        # call, which alone checks the NGC key
        assert [c for c in calls if c.startswith("net_check")] == [f"net_check --repos {ncore}"], calls
        launched = [c for c in calls if "run-instances" in c]
        # the run ID (its register record in the data lake) comes after the check
        lake = [n for n, c in enumerate(calls) if "datalake/bucket" in c]
        if stopped:
            assert r.returncode == 1 and not launched and not lake, r.stdout + r.stderr
            assert f"  {missing}" in r.stderr and "accept the licence on the page the line names" in r.stderr
            assert f"ERROR: {CLI} launch nurec: nothing was launched" in r.stderr
        elif lic == "3":  # an NCore sequence of the operator's drive never reads the PhysicalAI-AV clips
            assert launched and f"WARNING: net check: {missing} (needed only with CLIP_ID=…" in r.stderr, r.stderr
            assert "nothing was launched" not in r.stderr
        else:
            assert launched and "licence" not in r.stderr, r.stderr
    # the stages that read the NGC key still get the plain call
    cl = load_module("checklist", ROOT / "bin/lib/checklist.py")
    ngc = {s for s, spec in S.STAGES.items() if spec["ngc_key"]}
    assert {"nurec-render", "alpagym", "curate"} <= ngc and "nurec" not in ngc
    assert all(cl.launch_plan(s)[1] for s in ngc)


def test_a_pipeline_run_of_physicalai_av_clips_stops_without_the_ncore_licence(tmp_path):
    """`pipeline run --clip-ids` and `--clip-id` send CLIP_IDS and CLIP, not CLIP_ID."""
    ncore = "nvidia/PhysicalAI-Autonomous-Vehicles-NCore"
    aws = r"""echo "$*" >> "$FAKE_LOG"
case "$*" in
  *"get-parameter"*"/artifacts/bucket"*) echo gpu-bucket ;;
  *"get-parameter"*"-state-machine-arn"*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-x ;;
  *"get-parameter"*) echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
  *) echo None ;;
esac
"""
    clip = "25cd4769-5dcf-4b53-a351-bf2c5deb6124"
    for n, inputs in enumerate(({"CLIP_IDS": f"{clip} 11111111-2222-4333-8444-555555555555"}, {"CLIP": clip})):
        repo = _tree(tmp_path / f"t{n}")
        (repo / "bin/lib/net_check.sh").write_text(NET_LOG)
        env, log = _env(tmp_path, aws, FAKE_LIC="3", FAKE_LIC_REPO=ncore, **inputs)
        r = subprocess.run(
            ["bash", str(repo / "bin/pipeline-run.sh"), "run"], capture_output=True, text=True, timeout=120, env=env
        )
        assert r.returncode == 1 and f"ERROR: {CLI} pipeline run: nothing was launched" in r.stderr, r.stderr
        assert f"has not accepted the NVIDIA licence for {ncore}" in r.stderr
        assert not [c for c in log.read_text().splitlines() if "datalake/bucket" in c]


HERE, GONE = "100ae358-f548-49b8-af4d-c0afdbcfe9ed", "01d3588e-bca7-4a18-8e74-c6cfe9e996db"
EVAL = "c09d422d-19c3-43dc-9c84-107722901493"  # a default eval clip of scripts/run_autolabel_train.sh


def test_the_clip_check_refuses_only_a_clip_that_the_hub_says_its_revision_lacks():
    """Only a 404 EntryNotFound refuses. A Hub that does not answer only warns: the runner checks the clip again."""
    hc = load_module("hf_clips", ROOT / "bin/lib/hf_clips.py")
    rev, seen = pins.value("HF_DATASET_REV"), []

    class Hub:
        def open(self, req, timeout):
            seen.append(req)
            if GONE in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {"X-Error-Code": "EntryNotFound"}, None)
            return io.BytesIO(json.dumps([{"type": "file", "path": f"clips/{HERE}/pai_{HERE}.json"}]).encode())

    assert hc.check(CLI, "", "--hf-dataset-rev", [HERE], Hub())[0] == 0
    code, line = hc.check(CLI, "", "--hf-dataset-rev", [HERE, GONE], Hub())
    ncore = "nvidia/PhysicalAI-Autonomous-Vehicles-NCore"
    assert code == 1 and f"clip {GONE} is not in {ncore} at the pinned revision HF_DATASET_REV={rev}" in line, line
    assert f"https://huggingface.co/datasets/{ncore}/tree/{rev}/clips" in line and "--hf-dataset-rev <commit>" in line
    api = f"https://huggingface.co/api/datasets/{ncore}/tree/{rev}/clips/"
    assert [r.full_url for r in seen] == [api + HERE, api + HERE, api + GONE]
    assert not any(r.has_header("Authorization") for r in seen)
    # one argument with a list (TRAIN_CLIPS / EVAL_CLIPS of autolabel-train: spaces or commas)
    code, line = hc.check(CLI, "", "--hf-revision", [f"{HERE},{GONE}", ""], Hub())
    assert code == 1 and f"clip {GONE} is not in" in line and "--hf-revision <commit>" in line, line

    class Down:
        def open(self, req, timeout):
            raise urllib.error.URLError("no route")

    code, line = hc.check(CLI, "", "--hf-dataset-rev", [GONE], Down())
    assert code == 0 and line.startswith("WARNING: cannot read the tree") and "the runner checks the clip" in line


def test_both_launchers_stop_on_the_clip_check_before_the_run_id(tmp_path):
    """`pipeline run --clip-ids` checks only the clips that its LIMIT keeps."""
    stub = (
        'import json, os, sys\nopen(os.environ["FAKE_LOG"], "a").write("hf_clips " + json.dumps(sys.argv[1:]) + "\\n")\n'
        'print("clip not in the revision: nothing launched")\nsys.exit(1)\n'
    )
    sfn_aws = r"""echo "$*" >> "$FAKE_LOG"
case "$*" in
  *"get-parameter"*"/artifacts/bucket"*) echo gpu-bucket ;;
  *"get-parameter"*"-state-machine-arn"*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-x ;;
  *"get-parameter"*) echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
  *) echo None ;;
esac
"""
    rev = "a" * 40
    cases = (
        ("bin/run-gpu.sh", ["nurec"], GPU_AWS, {"CLIP_ID": GONE}, [CLI, "", "--hf-dataset-rev", GONE]),
        (
            "bin/pipeline-run.sh",
            ["stage", "nurec"],
            sfn_aws,
            {"CLIP_ID": GONE, "HF_DATASET_REV": rev},
            [CLI, rev, "--hf-dataset-rev", GONE],
        ),
        ("bin/pipeline-run.sh", ["run"], sfn_aws, {"CLIP_IDS": f"{GONE} {HERE}", "LIMIT": "1"}, [CLI, "", "-", GONE]),
        (
            "bin/pipeline-run.sh",
            ["stage", "autolabel-train"],
            sfn_aws,
            {"TRAIN_CLIPS": f"{HERE},{GONE}", "EVAL_CLIPS": EVAL},
            [CLI, "", "--hf-revision", f"{HERE},{GONE}", EVAL],
        ),
    )
    for n, (launcher, args, aws, inputs, checked) in enumerate(cases):
        repo = _tree(tmp_path / f"t{n}")
        (repo / "bin/lib/hf_clips.py").write_text(stub)
        env, log = _env(tmp_path / f"t{n}", aws, PAI_CLIP_CHECK="1", **inputs)
        r = subprocess.run(["bash", str(repo / launcher), *args], capture_output=True, text=True, timeout=120, env=env)
        calls = log.read_text().splitlines()
        assert r.returncode == 1 and "ERROR: clip not in the revision: nothing launched" in r.stderr, r.stderr
        assert f"hf_clips {json.dumps(checked)}" in calls, calls
        assert not [c for c in calls if "datalake/bucket" in c or "run-instances" in c or "start-execution" in c]


def test_curate_without_captions_does_not_stop_on_the_reason2_licence(monkeypatch):
    """Reason2-8B is read only for the captions."""
    cl = load_module("checklist", ROOT / "bin/lib/checklist.py")
    reason2 = "nvidia/Cosmos-Reason2-8B"
    monkeypatch.delenv("CAPTION", raising=False)
    assert cl.launch_repos("curate") == ((reason2,), {})
    monkeypatch.setenv("CAPTION", "1")
    assert cl.launch_repos("curate") == ((reason2,), {})
    monkeypatch.setenv("CAPTION", "0")
    assert cl.launch_repos("curate") == ((), {reason2: "CAPTION!=0"})


def test_a_bare_omnidreams_launch_checks_the_licences_that_its_defaults_read(monkeypatch):
    """Reason2-8B only warns with the default vavam, and stops a DRIVER=alpamayo1_5_1cam launch."""
    cl = load_module("checklist", ROOT / "bin/lib/checklist.py")
    stub = 'pai_launch_check() { printf "%s\\n" "DRIVER=${DRIVER:-}" "SCENE_IDS=${SCENE_IDS:-}"; }\nCLI=pai\n'
    run_gpu, pipeline = (ROOT / "bin/run-gpu.sh").read_text(), (ROOT / "bin/pipeline-run.sh").read_text()
    omni = r'\[ "\$\{RENDERER:-\}" = omnidreams \]; then\n.*?'
    launchers = (
        # the defaults: the driver, then its instance types
        re.search(rf"^  if {omni}^  fi$", run_gpu, re.S | re.M).group(0)
        + "\nJOB=alpasim\n"
        + re.search(rf'^  if \[ "\$JOB" = alpasim \] && {omni}^  fi$', run_gpu, re.S | re.M).group(0),
        "PARAMS=$(python3 -I stacks/sfn_runner/stages.py params alpasim) || exit 1\nSTAGE=alpasim\n"
        + re.search(rf'if \[ "\$STAGE" = alpasim \] && {omni}fi(?= ;;)', pipeline, re.S).group(0),
    )
    for driver, warned in (("", {"nvidia/Cosmos-Reason2-8B": "DRIVER=alpamayo1_5*"}), ("alpamayo1_5_1cam", {})):
        for code in launchers:
            path = f"{os.path.dirname(sys.executable)}:/usr/bin:/bin"
            env = {**SETTINGS_ENV, "PATH": path, "RENDERER": "omnidreams", "DRIVER": driver}
            r = run_bash(stub + code, capture_output=True, text=True, cwd=ROOT, env=env)
            assert r.returncode == 0, r.stdout + r.stderr
            monkeypatch.setenv("RENDERER", "omnidreams")
            for line in r.stdout.splitlines():
                monkeypatch.setenv(*line.split("=", 1))
            need, some = cl.launch_repos("alpasim")
            assert (set(need), some) == (set(S.HF_REPOS["alpasim"]) - set(warned), warned), code


def test_a_route_b_launch_checks_the_licences_of_its_renderer_and_no_nvidia_scene(monkeypatch):
    """TRANSFER_AUTO_RUN: the NuRec scenes, which a route b scene does not read, only warn (generative-simulation.md
    D49)."""
    cl = load_module("checklist_route_b", ROOT / "bin/lib/checklist.py")
    stub = (
        'pai_launch_check() { printf "%s\\n" "RENDERER=${RENDERER:-}" "DRIVER=${DRIVER:-}" "SCENE_IDS=${SCENE_IDS:-}"; }\n'
        'die() { echo "$*" >&2; exit 1; }\nCLI=pai\nREPO_DIR=.\n'
    )
    run_gpu, pipeline = (ROOT / "bin/run-gpu.sh").read_text(), (ROOT / "bin/pipeline-run.sh").read_text()
    world = r'\[ "\$\{RENDERER:-\}" = omnidreams \]; then\n.*?'
    back = r'\[ -n "\$\{TRANSFER_AUTO_RUN:-\}" \] && \[ -z "\$\{RENDERER:-\}" \]; then\n.*?'
    launchers = (
        # the renderer of the checked params, its defaults, then the check
        re.search(
            rf'^  if {back}^  if \[ "\$\{{RENDERER:-\}}" = sim-auto \]; then\n.*?^  fi$', run_gpu, re.S | re.M
        ).group(0)
        + "\nJOB=alpasim\n"
        + re.search(rf'^  if \[ "\$JOB" = alpasim \] && {world}^  fi$', run_gpu, re.S | re.M).group(0),
        "PARAMS=$(python3 -I stacks/sfn_runner/stages.py params alpasim) || exit 1\nSTAGE=alpasim\n"
        + re.search(rf'^  if \[ "\$STAGE" = alpasim \] && {back}^  fi$', pipeline, re.S | re.M).group(0)
        + "\n"
        + re.search(rf'if \[ "\$STAGE" = alpasim \] && {world}fi(?= ;;)', pipeline, re.S).group(0),
    )
    guard = "nvidia/Cosmos-Guardrail1"
    renderers = {"": ("sim-auto", (guard,)), "omnidreams": ("omnidreams", ("nvidia/omni-dreams-models", guard))}
    for given, (renderer, needed) in renderers.items():
        for code in launchers:
            path = f"{os.path.dirname(sys.executable)}:/usr/bin:/bin"
            env = {**SETTINGS_ENV, "PATH": path, "TRANSFER_AUTO_RUN": "01mcc5rm000000000000000021"}
            env.update({"RENDERER": given} if given else {})
            r = run_bash(stub + code, capture_output=True, text=True, cwd=ROOT, env=env)
            assert r.returncode == 0, r.stdout + r.stderr
            got = dict(line.split("=", 1) for line in r.stdout.splitlines())
            assert got == {"RENDERER": renderer, "DRIVER": S.OMNIDREAMS_DRIVER, "SCENE_IDS": ""}, code
            for k, v in got.items():
                monkeypatch.setenv(k, v)
            need, some = cl.launch_repos("alpasim")
            assert set(need) == set(needed) and S._NUREC in some, (need, some, code)


GUARD = "nvidia/Cosmos-Guardrail1"
# run-gpu.sh alpasim also reads the AlpaSim launch template
ALPASIM_AWS = GPU_AWS.replace(
    '  *"get-parameter"*) echo "An',
    '  *"get-parameter"*"/alpasim/launch-template-id"*) echo lt-0abc ;;\n  *"get-parameter"*) echo "An',
)
SFN_AWS = r"""echo "$*" >> "$FAKE_LOG"
case "$*" in
  *"get-parameter"*"/artifacts/bucket"*) echo gpu-bucket ;;
  *"get-parameter"*"-state-machine-arn"*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-x ;;
  *"get-parameter"*) echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
  *) echo None ;;
esac
"""


def test_a_sim_auto_launch_without_the_guardrail_licence_stops_before_billing(tmp_path):
    """run_alpasim.sh stops RENDERER=sim-auto without Cosmos-Guardrail1 on the instance, so the direct and the Step
    Functions start stop before it. The NuRec renderer does not read it: only a WARNING."""
    assert ALPASIM_AWS != GPU_AWS
    launchers = (("bin/run-gpu.sh", ["alpasim"], ALPASIM_AWS), ("bin/pipeline-run.sh", ["stage", "alpasim"], SFN_AWS))
    for n, ((launcher, args, aws), renderer) in enumerate((x, r) for x in launchers for r in ("sim-auto", "nurec")):
        repo = _tree(tmp_path / f"t{n}")
        (repo / "bin/lib/net_check.sh").write_text(NET_LOG)
        env, log = _env(
            tmp_path / f"t{n}", aws, FAKE_LIC="3", FAKE_LIC_REPO=GUARD, ALLOW_STALE_SCRIPTS="1", RENDERER=renderer
        )
        r = subprocess.run(["bash", str(repo / launcher), *args], capture_output=True, text=True, timeout=120, env=env)
        calls = log.read_text().splitlines()
        # the run ID (its register record in the data lake) and the GPU come after the check
        after = [c for c in calls if "datalake/bucket" in c or "run-instances" in c or "start-execution" in c]
        if renderer == "sim-auto":
            assert r.returncode == 1 and not after, (launcher, r.stderr)
            assert f"has not accepted the NVIDIA licence for {GUARD}" in r.stderr, r.stderr
            assert f"ERROR: {CLI} launch alpasim: nothing was launched" in r.stderr
        else:
            assert after and "nothing was launched" not in r.stderr, (launcher, r.stderr)
            assert f"{GUARD} (needed only with RENDERER=omnidreams or RENDERER=sim-auto:" in r.stderr, r.stderr


def test_a_library_batch_of_sim_auto_launches_stops_before_billing_without_the_guardrail_licence(tmp_path):
    """bin/pipeline_library.py runs the same check for each renderer of its launches."""
    lp = load_module("pipeline_library_guardrail", ROOT / "bin/pipeline_library.py")
    repo = _tree(tmp_path)
    (repo / "bin/lib/net_check.sh").write_text(NET_LOG)
    lp.ROOT = repo  # the copy with the fake net_check.sh; a module of its own (load_module)
    env, log = _env(tmp_path, GPU_AWS, FAKE_LIC="3", FAKE_LIC_REPO=GUARD)
    nurec = {"params": {"DRIVER": "vavam", "NUREC_RUN": "01mcc5rm000000000000000021"}}
    lp.require_licences(env, "us-east-2", [nurec])
    sim = {"params": {**nurec["params"], "RENDERER": "sim-auto"}}
    with pytest.raises(lp.Refused, match="the check before billing stopped the batch"):
        lp.require_licences(env, "us-east-2", [nurec, sim])
    # one check for each renderer: the NuRec one only warns, the sim-auto one needs the guardrail first
    checks = [c for c in log.read_text().splitlines() if c.startswith("net_check")]
    assert len(checks) == 3 and checks[-1].startswith(f"net_check --repos {GUARD},"), checks


def test_cache_fill_checks_the_licences_of_the_gated_models_it_fills(tmp_path):
    repo = _tree(tmp_path)
    (repo / "bin/lib/net_check.sh").write_text(NET_LOG)
    aws = """echo "$*" >> "$FAKE_LOG"
case "$*" in
  *"get-parameter"*"/cache-fill/project-name"*) echo PhysicalAiAutoCacheFill ;;
  *"start-build"*) echo build-1 ;;
  *) echo None ;;
esac
"""
    env, log = _env(tmp_path, aws, MODELS="alpamayo1,cosmos_guardrail1", FAKE_LIC="3")
    r = subprocess.run(
        ["bash", str(repo / "bin/cache-fill.sh"), "run"], capture_output=True, text=True, timeout=60, env=env
    )
    calls = log.read_text().splitlines()
    # alpamayo1 is "gated": false; the HF-only fill needs no plain call
    assert [c for c in calls if c.startswith("net_check")] == ["net_check --repos nvidia/Cosmos-Guardrail1"], calls
    assert r.returncode == 1 and not [c for c in calls if "start-build" in c], r.stdout + r.stderr
    assert f"ERROR: {CLI} cache fill: nothing was launched" in r.stderr


def test_a_placeholder_lake_token_stops_the_cache_fill_before_any_start_build(tmp_path):
    """The LakeHfToken check runs before the first start-build: the placeholder starts neither build."""
    repo = _tree(tmp_path)
    (repo / "bin/lib/net_check.sh").write_text(NET_LOG)
    aws = """echo "$*" >> "$FAKE_LOG"
case "$*" in
  *"get-parameter"*"/pai-auto/cache-fill/project-name"*) echo pai-auto-cache-fill ;;
  *"--region us-east-1 ssm get-parameter"*"/lake-cache-fill/project-name"*) echo pai-auto-lake-cache-fill ;;
  *"--region us-east-1 ssm get-parameter"*"/lake-cache-fill/hf-secret-arn"*)
    echo arn:aws:secretsmanager:us-east-1:123456789012:secret:LakeHfToken-AbCdEf ;;
  *"list-secret-version-ids --region us-east-1"*LakeHfToken*) echo "$FAKE_LAKE_HF" ;;
  *"start-build"*"pai-auto-lake-cache-fill"*) echo pai-auto-lake-cache-fill:00000001-0000-4000-8000-000000000000 ;;
  *"start-build"*) echo pai-auto-cache-fill:00000002-0000-4000-8000-000000000000 ;;
  *"get-parameter"*) echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
  *) echo None ;;
esac
"""
    m = pins.cache_manifest()
    gated = [m["models"][k]["repo_id"] for k in m["default_models"] if m["models"][k].get("gated") is not False]
    for lake_hf, stopped in (("1", True), ("2", False)):
        env, log = _env(tmp_path, aws, FAKE_LAKE_HF=lake_hf, SRC_REGION="us-east-1")
        r = subprocess.run(
            ["bash", str(repo / "bin/cache-fill.sh"), "run"], capture_output=True, text=True, timeout=60, env=env
        )
        calls = log.read_text().splitlines()
        # the GPU check as before: the licences of the gated models that the GPU side fills
        assert [c for c in calls if c.startswith("net_check")] == [f"net_check --repos {','.join(gated)}"], calls
        starts = [c for c in calls if "start-build" in c]
        if stopped:
            assert r.returncode == 1 and not starts, r.stdout + r.stderr
            assert "HF token: LakeHfToken of PhysicalAiAutoLakeCacheFill in us-east-1: placeholder" in r.stdout
            assert "ERROR: LakeHfToken of PhysicalAiAutoLakeCacheFill in us-east-1 still holds the" in r.stderr
            assert f"run: {CLI} secrets set hf --overwrite --src-region us-east-1" in r.stderr
            assert f"ERROR: {CLI} cache fill: nothing was launched" in r.stderr
        else:
            assert r.returncode == 0 and len(starts) == 2 and "placeholder" not in r.stderr, r.stdout + r.stderr
            assert "--region us-east-1 codebuild start-build" in starts[0] and "--region us-east-2" in starts[1]


def test_an_image_only_cache_fill_plans_no_models(tmp_path):
    repo = _tree(tmp_path)
    (repo / "bin/lib/net_check.sh").write_text(NET_LOG)
    aws = """echo "$*" >> "$FAKE_LOG"
case "$*" in
  *"get-parameter"*"/cache-fill/project-name"*) echo PhysicalAiAutoCacheFill ;;
  *) echo None ;;
esac
"""
    env, log = _env(tmp_path, aws, FILL="image")
    r = subprocess.run(
        ["bash", str(repo / "bin/cache-fill.sh"), "run"], capture_output=True, text=True, timeout=60, env=env
    )
    assert "no models: FILL=image" in r.stdout and "total ~" not in r.stdout, r.stdout + r.stderr  # no model list
    assert not [c for c in log.read_text().splitlines() if c.startswith("net_check")]  # no HF check either

"""Harness candidates of one component's pins and their gate (stacks/sfn_runner/stages.py, bin/run-gpu.sh,
scripts/alpasim_patches.sh, bin/flywheel.py candidate and gate). Offline, on made-up records."""

import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from aws_fakes import ulid_run
from helpers import ROOT, RUN_GPU, SETTINGS_ENV, batch_launch_env, load_module, run_bash, write_exe, write_pins_env
from sfn_fakes import FakeEc2, FakeS3, launch, use, validate
from test_flywheel import GOOD, spec_file
from test_orchestration_backends import _DIRECT_AWS
from test_run_catalog import FakeStore, rc

from pipeline_cli.lib import pins as lib_pins
from stacks import layout as L
from stacks import pins
from stacks.sfn_runner import stages as S

FW = load_module("fw_candidate_test", ROOT / "scripts/flywheel/registry.py")
RM = load_module("rm_candidate_test", ROOT / "scripts/lineage/run_manifest.py")
AB = load_module("ab_candidate_test", ROOT / "scripts/alpasim_batch.py")
PATCHES_SH = (ROOT / "scripts/alpasim_patches.sh").read_bytes()
SPEC = FW.SPEC
REGION, BUCKET = "us-east-2", "gpu-bucket"
CID = ulid_run(41)
REF, PATCH = "a" * 40, "alpasim-aaaaaaaa-made-up.patch"


def _key(over: dict) -> str:
    return SPEC.version_key({"pins": over})


def _records(over: dict, *, state: str = "candidate", pins_of=None, run_id: str = CID, key: str | None = None):
    """(candidate.json, record) of a simulator candidate, as bin/flywheel.py writes them."""
    key = key or _key(over)
    doc = {"v": 1, "run_id": run_id, "component": "simulator", "version_key": key, "overrides": over}
    rec = {
        "v": 1,
        "component": "simulator",
        "version_key": key,
        "pins": pins_of or sorted(over),
        "state": state,
        "events": [{"state": state}],
    }
    return doc, rec


def _s3(doc, rec, run_id: str = CID) -> FakeS3:
    objects = {}
    if doc is not None:
        objects[S.harness_doc_key(run_id)] = (json.dumps(doc).encode(), None)
    if rec is not None:
        objects[L.registry_key(rec["component"], rec["version_key"])] = (json.dumps(rec).encode(), None)
    return FakeS3(objects=objects)


def test_a_run_takes_only_the_allowlisted_pins_of_a_candidate_that_is_not_rejected(sfn_env):
    over = {"ALPASIM_REF": REF, "ALPASIM_PATCHES": PATCH}
    params = {"HARNESS": CID}
    nre = {"NUREC_SRC_REF": "b" * 40}
    for (doc, rec), why in (
        ((None, None), "no readable s3://"),
        ((_records(over)[0], None), "no registry record"),
        (_records(over, state="rejected"), "is rejected in the registry"),
        (_records({**over, "EMBED_MODEL_REVISION": "d" * 40}, pins_of=sorted(over)), "are not the pins of"),
        (_records({**over, "R2_REV": "d" * 40}), "no run can override R2_REV"),
        (_records(nre), "no run can override NUREC_SRC_REF"),  # the NuRec images change with a deploy
        (_records({**over, "ALPASIM_REF": "main"}), "not a pinned value"),
        (_records(over, key="e" * 64), "do not give the version"),
    ):
        use(FakeEc2(), _s3(doc, rec))
        with pytest.raises(S.InvalidInput, match=why):
            validate("alpasim", "ec2", params)
    use(FakeEc2(), _s3(*_records(over, state="approved")))  # not deployed yet: it still runs
    assert validate("alpasim", "ec2", params)["params"] == params
    # HARMONIZER=1's patch fits one AlpaSim commit; another commit would stop on the GPU instance
    commit = S.HARMONIZER_PATCH.split("-")[1] + "0" * 32
    for ref, ok in ((REF, False), (commit, True)):
        use(FakeEc2(), _s3(*_records({**over, "ALPASIM_REF": ref})))
        if ok:
            validate("alpasim", "ec2", {**params, "HARMONIZER": "1"})
            continue
        with pytest.raises(S.InvalidInput, match="HARMONIZER=1 needs alpasim-"):
            validate("alpasim", "ec2", {**params, "HARMONIZER": "1"})
    use(FakeEc2(), _s3(*_records(over)))
    with pytest.raises(S.InvalidInput, match=r"unknown parameter\(s\) \['HARNESS'\]"):  # only alpasim takes one
        validate("nurec", "ec2", params)
    ec2 = FakeEc2()
    use(ec2, _s3(*_records(over)))
    launch("alpasim", params)
    words = shlex.split(ec2.calls[0]["UserData"].split("setsid nohup env ", 1)[1].split(" AWS_DEFAULT_REGION=")[0])
    env = dict(w.split("=", 1) for w in words)
    harness = {v for _, v, _ in S.HARNESS_PINS.values()}
    assert {k: v for k, v in env.items() if k in harness} == {"ALPASIM_REF": REF, "ALPASIM_PATCH_LIST": PATCH}
    assert env["HARNESS"] == CID
    assert json.loads(env["RUN_REQUEST"])["params"] == params
    with pytest.raises(S.InvalidInput, match=r"\['HARNESS'\] not supported on batch"):
        S.validate_for("alpasim", "batch", params)
    # a candidate holds pin values only, so as a parent it does not change the run's PII class
    for extra, pii in (({"HARNESS": CID}, "redacted"), ({"NUREC_RUN": CID}, "unredacted")):
        p = rc.launch_params({"SCENE_IDS": "clipgt-a", **extra})
        inputs = rc.inputs_of(p, "alpasim")
        assert rc.pii_of(inputs, p) == pii and len(inputs["parents"]) == 1, extra


def _direct(tmp_path, doc, rec, deployed: Path = ROOT / "scripts", **extra) -> tuple:
    """bin/run-gpu.sh alpasim HARNESS=<CID> DRY_RUN=1 on a stub aws, then its user data on stub commands.

    Returns (run-gpu.sh result, the runner's environment or None)."""
    stub, box = tmp_path / "stub", tmp_path / "box"
    stub.mkdir(parents=True)
    box.mkdir()
    (tmp_path / "c.json").write_text(json.dumps(doc))
    (tmp_path / "r.json").write_text(json.dumps(rec))
    write_exe(
        stub,
        "aws",
        _DIRECT_AWS.replace(
            'case "$*" in\n',
            'case "$*" in\n'
            '  *"s3 cp s3://gpu-bucket/runs/stage=flywheel-candidate/"*) cp "$FAKE_CAND" "$4" ;;\n'
            '  *"s3 cp s3://gpu-bucket/registry/"*) cp "$FAKE_RECORD" "$4" ;;\n'
            '  *"s3 cp s3://gpu-bucket/code/scripts/alpasim_patches.sh -"*|'
            f'*"s3 cp s3://gpu-bucket/code/scripts/patches/{S.HARMONIZER_PATCH} -"*|'
            '*"s3 cp s3://gpu-bucket/code/scripts/lineage/run_manifest.py -"*) '
            'cat "$FAKE_DEPLOYED/${3#s3://gpu-bucket/code/scripts/}" ;;\n',
            1,
        ),
    )
    ud = tmp_path / "user-data.sh"
    r = subprocess.run(
        ["bash", str(RUN_GPU), "alpasim"],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": f"{stub}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "REGION": "us-east-2",
            "DRY_RUN": "1",
            "FAKE_UD": str(ud),
            "PYTHON": sys.executable,
            "HARNESS": CID,
            "FAKE_PINS_ENV": str(write_pins_env(stub / "pins.env")),
            "FAKE_CAND": str(tmp_path / "c.json"),
            "FAKE_RECORD": str(tmp_path / "r.json"),
            "FAKE_DEPLOYED": str(deployed),
            **SETTINGS_ENV,
            **extra,
        },
    )
    if r.returncode != 0 or not ud.exists():
        return r, None
    runner = tmp_path / "runner.env"
    for name, body in (
        ("curl", "echo us-east-2\n"),
        ("aws", "exit 0\n"),
        ("shutdown", "exit 0\n"),
        ("lsblk", "exit 0\n"),
        # setsid nohup env NAME=value … bash /opt/run_<stage>.sh: record the environment and the NAME=value words
        (
            "setsid",
            'env > "$RUNNER_ENV"; shift 2\n'
            'for a in "$@"; do [ "$a" = bash ] && break; echo "$a"; done >> "$RUNNER_ENV"\n',
        ),
    ):
        write_exe(box, name, body)
    script = ud.read_text().replace("/var/log/", f"{box}/").replace("/opt/", f"{box}/").replace(" 2>&1 &\n", " 2>&1\n")
    u = run_bash(
        script,
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{box}:/usr/bin:/bin", "RUNNER_ENV": str(runner)},
    )
    assert u.returncode == 0, u.stderr
    return r, dict(line.split("=", 1) for line in runner.read_text().splitlines() if "=" in line)


def test_the_runner_gets_exactly_the_overrides_and_the_patch_helper_takes_them(tmp_path):
    over = {"ALPASIM_REF": REF, "ALPASIM_PATCHES_BASE": REF, "ALPASIM_PATCHES": PATCH}
    r, env = _direct(tmp_path / "ok", *_records(over))
    assert r.returncode == 0 and "DRY_RUN ok" in r.stdout, r.stdout + r.stderr
    harness = {v for _, v, _ in S.HARNESS_PINS.values()}
    assert {k: v for k, v in env.items() if k in harness} == {
        "ALPASIM_REF": REF,
        "ALPASIM_PATCHES_BASE": REF,
        "ALPASIM_PATCH_LIST": PATCH,
    }
    assert env["HARNESS"] == CID
    r, env = _direct(tmp_path / "rejected", *_records(over, state="rejected"))
    assert r.returncode != 0 and env is None and "is rejected in the registry" in r.stderr
    r, env = _direct(tmp_path / "harmonizer", *_records(over), HARMONIZER="1")
    assert r.returncode != 0 and env is None and "HARMONIZER=1 needs alpasim-" in r.stderr, r.stderr
    old = tmp_path / "old-scripts"  # a deploy whose alpasim_patches.sh is not the checkout's
    (old / "lineage").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/lineage/run_manifest.py", old / "lineage/run_manifest.py")
    (old / "alpasim_patches.sh").write_bytes(PATCHES_SH + b"# another deploy\n")
    r, env = _direct(tmp_path / "old", *_records(over), deployed=old)
    assert r.returncode != 0 and env is None and "code/scripts/alpasim_patches.sh differs from the repo" in r.stderr

    stub = tmp_path / "patch-stub"
    stub.mkdir()
    write_exe(stub, "aws", 'echo "$3" >> "$AWS_LOG"; mkdir -p "$(dirname "$4")"; echo x > "$4"\n')
    show = '. scripts/alpasim_patches.sh && alpasim_patches_fetch "$D" && echo "base=$ALPASIM_PATCHES_BASE n=${#ALPASIM_PATCHES[@]}"'
    for extra, base, fetched in (
        ({}, pins.value("ALPASIM_PATCHES_BASE"), list(pins.ALPASIM_PATCHES)),
        ({"ALPASIM_PATCHES_BASE": REF, "ALPASIM_PATCH_LIST": PATCH}, REF, [PATCH]),
        ({"ALPASIM_PATCH_LIST": ""}, pins.value("ALPASIM_PATCHES_BASE"), []),
    ):
        log = tmp_path / f"aws-{len(fetched)}-{len(extra)}.log"
        out = run_bash(
            show,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            env={
                "PATH": f"{stub}:/usr/bin:/bin",
                "BUCKET": BUCKET,
                "AWS_LOG": str(log),
                "D": str(tmp_path / "patches"),
                "PIN_ALPASIM_PATCHES_BASE": pins.value("ALPASIM_PATCHES_BASE"),
                **extra,
            },
        )
        assert out.stdout.strip() == f"base={base} n={len(fetched)}", out.stderr
        got = log.read_text().split() if log.exists() else []
        assert got == [f"s3://{BUCKET}/code/scripts/patches/{p}" for p in fetched]


@pytest.fixture
def launcher(monkeypatch):
    mod = load_module("flywheel_candidate_launcher_test", ROOT / "bin/flywheel.py")
    mod.RC = rc  # so that the store's exceptions match
    monkeypatch.setattr(mod, "contract", lambda component, key, region: BUCKET)
    monkeypatch.setattr(mod, "pins_status", lambda: ("c" * 40, []))
    return mod


def _moved(*names: str) -> str:
    """The checkout's pins.env with these pins moved, as a deploy of an earlier commit left it."""
    text = pins.env_file()
    for n in names:
        text = text.replace(f"PIN_{n}='{pins.value(n)}'", f"PIN_{n}='" + "0" * 40 + "'")
    return text


def _approved(store, spec: dict, name: str, env_text: str, evidence: tuple = ()) -> str:
    """Approve the live version of env_text at init, then again with these evidence runs. Returns its key."""
    comp = SPEC.component(spec, name)
    key = SPEC.version_key(SPEC.pin_values(comp, FW.pins_env(env_text)))
    rec = FW.decide(
        FW.new_record(comp, key, {"from": "deployed"}, spec),
        "approved",
        evidence=[],
        at="2000-01-01T00:00:00Z",
        note=FW.INIT_NOTE,
        init=True,
    )
    if evidence:
        rec = FW.decide(
            rec, "approved", evidence=[{"run": r, "verdict": "PASS"} for r in evidence], at="2000-01-02T00:00:00Z"
        )
    store.objects[L.registry_key(name, key)] = (json.dumps(rec).encode(), '"r"', None)
    return key


def test_candidate_create_takes_committed_pins_of_one_component_and_records_their_values(
    tmp_path, launcher, monkeypatch, capsys
):
    path = spec_file(tmp_path, GOOD)
    spec = SPEC.load(path, pins)
    store = FakeStore(server_time=time.time())
    env = {
        "PAI_CONTEXT_JSON": json.dumps({"flywheelSpec": path}),
        "REGION": REGION,
        "COMPONENT": "simulator",
        "NOTE": "",
        "RETRY": "",
        "ALLOW_MULTIPLE": "",
    }
    factory = lambda bucket, region: store
    deployed = _moved("ALPASIM_REF")
    store.objects[FW.PINS_ENV_KEY] = (deployed.encode(), '"p"', None)
    _approved(store, spec, "simulator", deployed)
    patches = {launcher.PATCHES_KEY + p: (b"x", '"x"', None) for p in pins.ALPASIM_PATCHES}
    run = lambda e: (launcher.main(["candidate"], {**env, **e}, factory), capsys.readouterr())

    monkeypatch.setattr(launcher, "pins_status", lambda: ("c" * 40, ["pins/pins.toml"]))
    assert run({"DRY_RUN": "1"})[1].err.count("uncommitted or untracked") == 1
    monkeypatch.setattr(launcher, "pins_status", lambda: ("c" * 40, []))
    for e, why in (
        ({"COMPONENT": "nosuch"}, "has no component 'nosuch'"),
        ({"COMPONENT": "selector"}, "no run can override EMBED_MODEL_REVISION"),
        ({}, "is not deployed: a new patch file comes with a deploy"),
    ):
        code, out = run({**e, "DRY_RUN": "1"})
        assert code == 2 and why in out.err, out.err
    store.objects.update(patches)
    store.objects[FW.PINS_ENV_KEY] = (pins.env_file().encode(), '"p"', None)
    code, out = run({"DRY_RUN": "1"})
    assert code == 2 and "equal the deployed ones" in out.err
    store.objects[FW.PINS_ENV_KEY] = (_moved("ALPASIM_REF", "EMBED_MODEL_REVISION").encode(), '"p"', None)
    code, out = run({"DRY_RUN": "1"})
    assert code == 2 and "selector also differ" in out.err and "one change per Meta cycle" in out.err
    code, out = run({"DRY_RUN": "1", "ALLOW_MULTIPLE": "1"})
    assert code == 0 and "-> confounded" in out.out
    store.objects[FW.PINS_ENV_KEY] = (deployed.encode(), '"p"', None)
    code, out = run({"DRY_RUN": "1"})
    assert (
        code == 0 and "-> candidate" in out.out and f"ALPASIM_REF: {'0' * 40} -> {pins.value('ALPASIM_REF')}" in out.out
    )
    assert store.puts == [], "a plan or a refusal writes nothing"

    code, out = run({"NOTE": "AlpaSim at a newer commit"})
    assert code == 0, out.err
    rid = out.out.split("RUN_ID=", 1)[1].split()[0]
    doc = json.loads(store.objects[S.harness_doc_key(rid)][0])
    over = {"ALPASIM_REF": pins.value("ALPASIM_REF"), "ALPASIM_PATCHES": " ".join(pins.ALPASIM_PATCHES)}
    assert doc["overrides"] == over and doc["git_sha"] == "c" * 40
    rec = json.loads(store.objects[L.registry_key("simulator", _key(over))][0])
    assert rec["state"] == "candidate" and rec["events"][-1]["evidence"][0]["run"] == f"flywheel-candidate/{rid}"
    assert pins.value("ALPASIM_REF") not in json.dumps(rec)
    assert f"flywheel gate simulator --candidate flywheel-candidate/{rid}" in out.out
    assert S.harness_env("alpasim", rid, doc, rec) == {
        "ALPASIM_REF": over["ALPASIM_REF"],
        "ALPASIM_PATCH_LIST": over["ALPASIM_PATCHES"],
    }
    code, out = run({"DRY_RUN": "1"})
    assert code == 2 and "is candidate in the registry already" in out.err


@pytest.mark.parametrize(
    "rc_cand,verdict,decision",
    [(0, "GO", "registry approve"), (3, "NO-GO", "registry reject"), (6, "INCONCLUSIVE", "registry reject")],
)
def test_the_gate_exits_with_its_verdict_and_prints_the_owners_plan(
    tmp_path, launcher, monkeypatch, capsys, rc_cand, verdict, decision
):
    """gate.json holds no value, and the gate only prints the owner's plan: it never approves."""
    path = spec_file(tmp_path, GOOD)
    spec = SPEC.load(path, pins)
    store = FakeStore(server_time=time.time())
    store.objects[FW.PINS_ENV_KEY] = (pins.env_file().encode(), '"p"', None)
    _approved(store, spec, "simulator", pins.env_file())
    over = {"ALPASIM_REF": REF, "ALPASIM_PATCHES": PATCH}
    doc, rec = _records(over)
    store.objects[S.harness_doc_key(CID)] = (
        json.dumps({**doc, "state": "candidate", "git_sha": "c" * 40}).encode(),
        '"c"',
        None,
    )
    store.objects[L.registry_key("simulator", _key(over))] = (json.dumps(rec).encode(), '"r"', None)
    monkeypatch.setattr(launcher, "GATE_OUT", tmp_path / "gates")
    base_launch, cand_launch = ulid_run(51), ulid_run(52)
    for rid, commit, harness in ((base_launch, pins.value("ALPASIM_REF"), None), (cand_launch, REF, CID)):
        params = {"DRIVER": "vavam", **({"HARNESS": harness} if harness else {})}
        m = RM.build(
            [["param", "driver", "vavam"], ["code", "alpasim", "https://github.com/NVlabs/alpasim", commit]],
            stage="alpasim",
            run_id=rid,
            run_uri=f"s3://{BUCKET}/{L.run_prefix('alpasim', rid, 'artifacts')}",
            started=None,
            exit_code=0,
            status=None,
            build_info={"scripts_sha256": "d" * 64, "pins_sha256": "e" * 64},
            resolve=False,
            request=json.dumps({"stage": "alpasim", "params": params}),
        )
        store.objects[L.run_prefix("alpasim", rid, "artifacts") + "run.json"] = (json.dumps(m).encode(), '"l"', None)
    calls = []

    def batch(argv, env=None):  # alpasim_batch.py
        calls.append(argv)
        if "--plan" in argv:
            return 0
        if "--report" in argv:
            Path(argv[argv.index("--out") + 1]).mkdir(parents=True)
            return rc_cand
        out = argv[argv.index("--out") + 1]
        cand = "--harness" in argv
        print(f"RUN_ID={cand_launch if cand else base_launch}")  # the batch echoes its launch's line
        d = Path(out)
        d.mkdir(parents=True)
        bid = ulid_run(62 if cand else 61)
        (d / "run.json").write_text(json.dumps({"run_id": bid}))
        (d / "runs.json").write_text(
            json.dumps(
                [
                    {
                        "scenario": "s1",
                        "driver": "vavam",
                        "repeat": 1,
                        "status": "OK",
                        "run_id": cand_launch if cand else base_launch,
                    }
                ]
            )
        )
        if cand:
            assert argv[argv.index("--harness") + 1] == CID and "--no-values" in argv
            (d / "gate.json").write_text(
                json.dumps(
                    {
                        "verdict": verdict,
                        "metrics": [
                            {
                                "metric": "collision_any",
                                "tier": "required",
                                "stat": "new_events",
                                "pairs": 12,
                                "state": "FAIL",
                                "value": 0.123456,
                                "flips": {"pass_to_fail": [{"scenario": "s1"}], "fail_to_pass": []},
                            }
                        ],
                        "warm_up": {"baseline": [1.7], "candidate": [2.0], "same": False, "missing": []},
                        "graded_by": {"baseline": {}, "candidate": {"alpamayo2_edge": "plugin", "vavam": "other"}},
                    }
                )
            )
            return rc_cand
        return 0

    monkeypatch.setattr(launcher, "run_batch", batch)
    env = {
        "PAI_CONTEXT_JSON": json.dumps({"flywheelSpec": path}),
        "REGION": REGION,
        "COMPONENT": "simulator",
        "CANDIDATE": f"flywheel-candidate/{CID}",
        "REPORT": "",
    }
    factory = lambda bucket, region: store

    assert launcher.main(["gate"], {**env, "DRY_RUN": "1"}, factory) == 0
    out = capsys.readouterr().out
    assert "baseline: a new batch" in out and f"HARNESS={CID}" in out and store.puts == []
    assert calls == [[str(tmp_path / "library.yaml"), "--plan", "--harness", CID]]

    assert launcher.main(["gate"], env, factory) == rc_cand
    out = capsys.readouterr().out
    gid = out.split("RUN_ID=", 1)[1].split()[0]  # the gate's own run prints first
    got = json.loads(store.objects[L.run_prefix("flywheel-gate", gid, "artifacts") + "gate.json"][0])
    assert got["verdict"] == verdict and got["metrics"][0]["pass_to_fail"] == 1 and "value" not in got["metrics"][0]
    assert got["diff"]["line"] == "attributable: yes (1 change: harness candidate)", got["diff"]
    # another warm-up on the logged path is a warning, not a refusal
    assert got["warm_up"] == {"baseline": [1.7], "candidate": [2.0], "same": False, "missing": []}
    assert "  WARNING: Warm-up on the logged path: baseline 1.7 s, candidate 2 s: they differ" in out
    # so is a wizard-config.yaml without a warm-up (a newer AlpaSim renamed it)
    unknown = {**got, "warm_up": {"baseline": [1.7], "candidate": [], "same": None, "missing": ["candidate"]}}
    assert launcher.gate_lines(unknown)[-1].startswith(
        "  WARNING: Warm-up on the logged path: baseline 1.7 s, candidate unknown: a wizard-config.yaml of the candidate"
    )
    # alpasim_library.relative always writes the missing list: a warm_up without it is not read
    assert launcher.gate_warm_up({"warm_up": {"baseline": [1.7], "candidate": [2.0], "same": False}}) is None
    # a driver that ran as a plugin is named, and the state does not change
    assert got["graded_by"] == {"baseline": {}, "candidate": {"alpamayo2_edge": "plugin"}}
    assert f"  Graded by plugin: baseline none, candidate alpamayo2_edge: {launcher.MINING.AL.GRADED_NOTE}." in out
    assert launcher.gate_graded_by({"graded_by": {"candidate": {}}}) is None
    assert not [ln for ln in launcher.gate_lines({**got, "graded_by": None}) if "Graded by" in ln]
    assert "0.123" not in out and f"{decision} simulator {_key(over)} --evidence flywheel-gate/{gid}" in out
    assert "--yes" not in out

    # the re-gate (--report) is offline, gives the same verdict and takes this candidate only
    d = launcher.GATE_OUT / gid
    report = {**env, "REPORT": str(d)}
    assert launcher.main(["gate"], report, None) == rc_cand
    assert f"{_key(over)[:12]} (flywheel-candidate/{CID}): {verdict}" in capsys.readouterr().out
    assert calls[-1][1:5] == ["--report", str(d / "candidate"), "--baseline", str(d / "baseline")]
    for e, why in (
        ({"CANDIDATE": f"flywheel-candidate/{ulid_run(49)}"}, "not of flywheel-candidate/"),
        ({"DRY_RUN": "1"}, "has no plan"),
    ):
        assert launcher.main(["gate"], {**report, **e}, None) == 2
        assert why in capsys.readouterr().err

    # a checkout whose pins/ are not the deployed ones: its launches would refuse
    store.objects[FW.PINS_ENV_KEY] = (_moved("ALPASIM_REF").encode(), '"p"', None)
    assert launcher.main(["gate"], {**env, "DRY_RUN": "1"}, factory) == 2
    assert "check out the deployed commit" in capsys.readouterr().err
    store.objects[FW.PINS_ENV_KEY] = (pins.env_file().encode(), '"p"', None)
    if verdict == "GO":  # a gate approves this version only
        other = {**rec, "version_key": "f" * 64}
        store.objects[L.registry_key("simulator", "f" * 64)] = (json.dumps(other).encode(), '"o"', None)
        ask = {**env, "VERSION": "f" * 64, "EVIDENCE": f"flywheel-gate/{gid}", "NOTE": "", "OVERRIDE": "", "RETRY": ""}
        assert launcher.main(["approve"], {**ask, "DRY_RUN": "1"}, factory) == 2
        assert "a gate of another component version" in capsys.readouterr().err
        ask = {**ask, "VERSION": _key(over)}
        # the live version moved after the gate (another candidate landed): gate again, or override
        store.objects[FW.PINS_ENV_KEY] = (_moved("ALPASIM_REF").encode(), '"p"', None)
        assert launcher.main(["approve"], {**ask, "DRY_RUN": "1"}, factory) == 2
        assert "a gate against another live version" in capsys.readouterr().err
        assert launcher.main(["approve"], {**ask, "DRY_RUN": "1", "OVERRIDE": "why"}, factory) == 0
        store.objects[FW.PINS_ENV_KEY] = (pins.env_file().encode(), '"p"', None)
        gkey = L.run_prefix("flywheel-gate", gid, "artifacts") + "gate.json"
        body = store.objects[gkey]
        store.objects[gkey] = (
            json.dumps({**got, "diff": {**got["diff"], "verdict": "not comparable"}}).encode(),
            *body[1:],
        )
        assert launcher.main(["approve"], {**ask, "DRY_RUN": "1"}, factory) == 2
        assert "a gate whose runs are not comparable" in capsys.readouterr().err
        store.objects[gkey] = body
        assert launcher.main(["approve"], ask, factory) == 0
        assert "land the pin change in pins/" in capsys.readouterr().out
        assert json.loads(store.objects[L.registry_key("simulator", _key(over))][0])["state"] == "approved"


def test_a_pin_of_a_gated_component_is_gated_before_its_deploy(tmp_path, monkeypatch):
    rec = next(r for r in pins.records() if r.name == "ALPASIM_REF")
    monkeypatch.setenv("PAI_CONTEXT_JSON", "{}")  # no Spec
    assert lib_pins.show(pins, rec)["steps"][-1].startswith("Deploy (below)")
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": spec_file(tmp_path, GOOD)}))
    last = lib_pins.show(pins, rec)["steps"][-1]
    assert last.startswith("Candidate, gate, approve, then deploy") and "flywheel candidate create simulator" in last


SCRIPTS = "d" * 64  # the deployed scripts' digest (_build.json)


def _batch_evidence(
    store,
    n: int,
    lib_sha: str,
    contract: str,
    candidate: str | None,
    scripts: str = SCRIPTS,
    pins_sha: str | None = None,
    params: dict | None = None,
) -> str:
    """Store a PASS alpasim-batch run and its one launch, with these digests. Returns its reference."""
    rid, launch = ulid_run(n), ulid_run(n + 100)
    folder = L.run_prefix("alpasim-batch", rid, "artifacts")
    store.objects[folder + "run.json"] = (
        json.dumps(
            {
                "run_id": rid,
                "exit_code": 0,
                "params": {"library_sha256": lib_sha},
                "results": [{"runs": [launch]}],
                "harness": {"metric_contract": contract, "candidate": candidate},
            }
        ).encode(),
        '"b"',
        None,
    )
    store.objects[folder + "gates.json"] = (json.dumps({"status": "PASS"}).encode(), '"g"', None)
    store.objects[L.run_prefix("alpasim", launch, "artifacts") + "run.json"] = (
        json.dumps(
            {
                "run_id": launch,
                "harness": {"scripts_sha256": scripts, "pins_sha256": pins_sha or pins.source_sha256()},
                "request": {"stage": "alpasim", "params": params or {}},
            }
        ).encode(),
        '"l"',
        None,
    )
    return f"alpasim-batch/{rid}"


def test_a_batch_is_evidence_only_of_the_version_that_it_ran_and_the_gate_reuses_the_live_ones(
    tmp_path, launcher, monkeypatch, capsys
):
    path = spec_file(tmp_path, GOOD)
    spec = SPEC.load(path, pins)
    store = FakeStore(server_time=time.time())
    store.objects[FW.PINS_ENV_KEY] = (pins.env_file().encode(), '"p"', None)
    over = {"ALPASIM_REF": REF, "ALPASIM_PATCHES": PATCH}
    doc, rec = _records(over)
    store.objects[S.harness_doc_key(CID)] = (json.dumps(doc).encode(), '"c"', None)
    store.objects[L.registry_key("simulator", _key(over))] = (json.dumps(rec).encode(), '"r"', None)
    lib_sha, contract = SPEC.sha256_file(tmp_path / "library.yaml"), str(launcher.MINING.CONTRACT["version"])
    base, cand, other = (
        _batch_evidence(store, n, sha, contract, c)
        for n, sha, c in ((71, lib_sha, None), (72, lib_sha, CID), (73, "0" * 64, None))
    )
    older = _batch_evidence(store, 74, lib_sha, contract, None, scripts="e" * 64)
    cpu = _batch_evidence(store, 76, lib_sha, contract, None, params={"CPU_DECODE": "1"})
    stale = _batch_evidence(store, 75, lib_sha, contract, None, pins_sha="e" * 64)
    store.objects[launcher.BUILD_KEY] = (json.dumps({"scripts_sha256": SCRIPTS}).encode(), '"s"', None)
    factory = lambda bucket, region: store
    env = {
        "PAI_CONTEXT_JSON": json.dumps({"flywheelSpec": path}),
        "REGION": REGION,
        "COMPONENT": "simulator",
        "NOTE": "",
        "OVERRIDE": "",
        "RETRY": "",
        "DRY_RUN": "1",
    }
    live = _approved(store, spec, "simulator", pins.env_file())
    for version, ev, ok in (
        (_key(over), base, False),
        (_key(over), cand, True),
        (live, base, True),
        (live, cand, False),
        (live, older, True),
        (live, stale, False),
    ):
        code = launcher.main(["approve"], {**env, "VERSION": version, "EVIDENCE": ev}, factory)
        err = capsys.readouterr().err
        assert (code == 0) == ok, (version[:12], ev, err)
        assert ok or "a batch of another component version" in err
    assert launcher.main(["approve"], {**env, "VERSION": _key(over), "EVIDENCE": base, "OVERRIDE": "why"}, factory) == 0
    capsys.readouterr()

    calls = []
    monkeypatch.setattr(launcher, "run_batch", lambda argv, env=None: calls.append(argv) or 0)
    gate = {**env, "CANDIDATE": f"flywheel-candidate/{CID}", "REPORT": ""}
    # a gate compares batches of one image decode (--cpu-decode) only
    for evidence, decode, reused in (
        ((base, cand, other, older, cpu), "", base),
        ((cand, other, older, cpu), "", None),
        ((base, cpu), "1", cpu),
        ((base,), "1", None),
    ):
        _approved(store, spec, "simulator", pins.env_file(), evidence)
        assert launcher.main(["gate"], {**gate, "CPU_DECODE": decode}, factory) == 0
        out = capsys.readouterr().out
        assert ("image decode: the CPU, in both batches" in out) == bool(decode)
        assert (f"baseline: {reused} (" if reused else "baseline: a new batch") in out, out
        assert calls[-1][1:] == ["--plan", "--harness", CID, *(["--baseline", reused.split("/")[1]] if reused else [])]


def test_a_batch_hands_its_candidate_to_every_launch_and_records_it(tmp_path, monkeypatch):
    """A HARNESS of the shell never reaches a launch."""
    (run,) = AB.expand([{"scenes": ["clipgt-a"], "drivers": ["alpamayo1_5"]}])
    kw = dict(
        bucket=BUCKET,
        run_id=ulid_run(63),
        started=None,
        batch_file="lib.yaml",
        batch_copy="batch.yaml",
        batch_sha256="ab" * 32,
        region=None,
        resolve=False,
    )
    assert AB.batch_record([], [run], None, **kw)["harness"]["candidate"] is None
    assert AB.batch_record([], [run], None, **kw, harness=CID)["harness"]["candidate"] == CID
    monkeypatch.setenv("HARNESS", ulid_run(48))
    assert "HARNESS" not in batch_launch_env(AB, run, tmp_path, monkeypatch)
    assert batch_launch_env(AB, run, tmp_path, monkeypatch, harness=CID)["HARNESS"] == CID

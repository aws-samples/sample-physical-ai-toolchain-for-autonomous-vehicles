"""The Flywheel registry (scripts/flywheel/spec.py and registry.py), offline, on made-up runs."""

import json
import os
import shutil

import pytest
import yaml
from click.testing import CliRunner

from aws_fakes import run_key, sample_aws, ulid_run
from helpers import ROOT, load_module, run_bash
from test_run_catalog import FakeStore, Stale, rc

from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws, repo
from stacks import layout as L
from stacks import pins

FW = load_module("fw_registry_test", ROOT / "scripts/flywheel/registry.py")
SPEC = FW.SPEC
REGION, BUCKET = "us-east-2", "gpu-bucket"
LIBRARY = "scripts/alpasim_library.example.yaml"
SPLIT = "scripts/alpasim_split.example.csv"


class ListStore(FakeStore):
    """FakeStore with the listing of bin/flywheel.py Store."""

    def keys(self, prefix, limit=1000):
        return sorted(k for k in self.objects if k.startswith(prefix))[:limit]


def spec_file(tmp_path, components: str, library: str | None = None) -> str:
    """A Spec in tmp_path next to a copy of the example library (or the text `library`) and its split."""
    lib = tmp_path / "library.yaml"
    text = library if library is not None else (ROOT / LIBRARY).read_text()
    lib.write_text(text.replace("alpasim_split.example.csv", "split.csv"))
    shutil.copy(ROOT / SPLIT, tmp_path / "split.csv")
    path = tmp_path / "flywheel.yaml"
    path.write_text("flywheel:\n  name: test\n  version: 1\ncomponents:\n" + components)
    return str(path)


GOOD = (
    "  - name: simulator\n    role: simulator\n    pins: [ALPASIM_REF, ALPASIM_PATCHES]\n    library: library.yaml\n"
    "  - name: selector\n    role: selector\n    pins: [EMBED_MODEL_REVISION]\n"
    "  - name: policy\n    role: policy\n    artefact: alpagym_run\n"
)


def test_the_spec_refuses_what_breaks_a_rule(tmp_path):
    got = SPEC.load(spec_file(tmp_path, GOOD), pins)
    assert [(c["name"], c["pins"], c["artefact"]) for c in got["components"]] == [
        ("simulator", ["ALPASIM_REF", "ALPASIM_PATCHES"], None),
        ("selector", ["EMBED_MODEL_REVISION"], None),
        ("policy", None, "alpagym_run"),
    ]
    example = ROOT / "scripts/flywheel/flywheel.example.yaml"
    assert SPEC.load(example, pins)["name"] == "my-flywheel"
    # AlpaJudge's two checkpoints share their pins: the checkpoint is part of the version
    judge = "  - name: {n}\n    role: verifier\n    pins: [ALPAJUDGE_REF, ALPAJUDGE_REV]\n    checkpoint: {c}\n"
    two = GOOD + judge.format(n="rb", c="reference-based") + judge.format(n="rf", c="reference-free")
    rb, rf = (SPEC.component(SPEC.load(spec_file(tmp_path, two), pins), n) for n in ("rb", "rf"))
    keys = {SPEC.version_key(SPEC.pin_values(c, pins.env())) for c in (rb, rf)}
    assert len(keys) == 2 and SPEC.pin_values(rb, pins.env())["checkpoint"] == "reference-based"
    # a CLI without PyYAML reads the Spec with mini_yaml
    assert SPEC.MY.mini_yaml(example.read_text()) == yaml.safe_load(example.read_text())
    no_split = (ROOT / LIBRARY).read_text().replace("  split: alpasim_split.example.csv", "")
    for comps, library, why in [
        (GOOD.replace("EMBED_MODEL_REVISION", "NO_SUCH_PIN"), None, "no pin NO_SUCH_PIN"),
        (GOOD.replace("EMBED_MODEL_REVISION", "ALPASIM_REF"), None, "one component per pin"),
        (
            GOOD + judge.format(n="rb", c="reference-based") + judge.format(n="rb2", c="reference-based"),
            None,
            "one component per pin",
        ),
        (GOOD.replace("artefact: alpagym_run", "artefact: alpagym_run\n    checkpoint: x"), None, "checkpoint must be"),
        (GOOD, no_split, "needs split"),
        (GOOD, (ROOT / LIBRARY).read_text().split("gate_policy:")[0], "no gate_policy"),
        (GOOD.replace("role: selector", "role: judge"), None, "role must be one of"),
        (GOOD + "  - name: a\n   role: [unclosed\n", None, "not the YAML"),  # a parser error is one line too
    ]:
        with pytest.raises(SPEC.SpecError, match=why):
            SPEC.load(spec_file(tmp_path, comps, library), pins)


def test_the_human_gate_takes_pass_or_go_an_override_or_a_retry_and_keeps_each():
    spec = SPEC.load(ROOT / "scripts/flywheel/flywheel.example.yaml", pins)
    comp = SPEC.component(spec, "simulator")
    rec = FW.new_record(comp, "a" * 64, {"pins_sha256": "b" * 64, "from": "deployed"}, spec)
    passed, failed = {"run": "alpasim-batch/x", "verdict": "PASS"}, {"run": "alpasim-batch/y", "verdict": "NO-GO"}
    at = "2000-01-01T00:00:00Z"
    for weak in (failed, {**passed, "other": "a batch of another file than the library"}):
        with pytest.raises(FW.Refused, match="--override"):
            FW.decide(rec, "approved", evidence=[weak], at=at)
    with pytest.raises(FW.Refused, match="--evidence"):
        FW.decide(rec, "approved", evidence=[], at=at)
    with pytest.raises(FW.Refused, match="only for evidence that is not PASS"):
        FW.decide(rec, "approved", evidence=[passed], at=at, override="it looked fine")
    got = FW.decide(rec, "approved", evidence=[failed], at=at, override="the new event is a known simulator issue")
    assert got["state"] == "approved" and got["events"][-1]["override"].startswith("the new event")
    with pytest.raises(FW.Refused, match="--note"):
        FW.decide(got, "rejected", evidence=[failed], at=at)
    rejected = FW.decide(got, "rejected", evidence=[failed], at=at, note="a regression in the field")
    with pytest.raises(FW.Refused, match="--retry"):
        FW.decide(rejected, "approved", evidence=[passed], at=at)
    with pytest.raises(FW.Refused, match="cannot become rejected"):
        FW.decide(rejected, "rejected", evidence=[failed], at=at, note="again")
    again = FW.decide(rejected, "approved", evidence=[passed], at=at, retry="the patch is fixed")
    assert [e["state"] for e in again["events"]] == ["approved", "rejected", "approved"]
    assert again["events"][-1]["retry"] == "the patch is fixed"
    for bad in ("two\nlines", "a\x1b[31mcolour", "", "x" * (FW.TEXT_MAX + 1)):
        with pytest.raises(FW.Refused):
            FW.text("override", bad)
    # by the rule of the exit code, the relative verdict decides when the gates pass
    assert (
        FW.evidence_verdict(
            "alpasim-batch", {"exit_code": 0}, {"status": "PASS", "checks": [{}], "baseline": {"verdict": "NO-GO"}}
        )
        == "NO-GO"
    )
    assert FW.evidence_verdict("alpasim-batch", {"exit_code": 1}, {"status": "PASS"}) == "FAILED"
    assert FW.evidence_verdict("alpasim", {"exit_code": 0}, None) is None


@pytest.fixture
def launcher(monkeypatch):
    mod = load_module("flywheel_launcher_test", ROOT / "bin/flywheel.py")
    mod.RC = rc  # so that the store's exceptions match
    monkeypatch.setattr(mod, "contract", lambda component, key, region: BUCKET)
    return mod


def _batch(store, n: int, verdict: str, library_sha256: str | None = None) -> str:
    """A made-up alpasim-batch run and its launch on the store's deployed pins.env. Returns its ref."""
    rid, launch = ulid_run(n), ulid_run(n + 100)
    folder = L.run_prefix("alpasim-batch", rid, "artifacts")
    rj = {
        "stage": "alpasim-batch",
        "run_id": rid,
        "exit_code": 0,
        "params": {"library_sha256": library_sha256},
        "parents": [{"stage": "alpasim", "run_id": launch}],
    }
    sha = FW.pins_env(store.objects[FW.PINS_ENV_KEY][0].decode())["PIN_SOURCE_SHA256"]
    store.objects[L.run_prefix("alpasim", launch, "artifacts") + "run.json"] = (
        json.dumps({"run_id": launch, "harness": {"pins_sha256": sha}}).encode(),
        '"l"',
        None,
    )
    store.objects[folder + "run.json"] = (json.dumps(rj).encode(), '"r"', None)
    store.objects[folder + "gates.json"] = (json.dumps({"status": verdict, "checks": [{}]}).encode(), '"g"', None)
    return f"alpasim-batch/{rid}"


def test_the_launcher_plans_without_writing_then_init_a_deploy_and_the_approval(tmp_path, launcher, capsys):
    """After a deploy that moves a pin, check exits 4 until an approval, which goes with If-Match."""
    store = FakeStore()
    env = {"PAI_CONTEXT_JSON": json.dumps({"flywheelSpec": spec_file(tmp_path, GOOD)}), "REGION": REGION}
    factory = lambda bucket, region: store

    # a pin of a later component (selector) is not deployed: init refuses before its first write
    cut = "".join(x for x in pins.env_file().splitlines(True) if not x.startswith("PIN_EMBED_MODEL_REVISION="))
    store.objects[FW.PINS_ENV_KEY] = (cut.encode(), '"p0"', None)
    assert launcher.main(["init"], env, factory) == 2 and store.puts == []
    store.objects[FW.PINS_ENV_KEY] = (pins.env_file().encode(), '"p1"', None)
    assert launcher.main(["init"], {**env, "DRY_RUN": "1"}, factory) == 0 and store.puts == []
    assert "[dry-run] would write simulator" in capsys.readouterr().out
    assert launcher.main(["init"], env, factory) == 0
    made = {json.loads(store.objects[k][0])["component"]: json.loads(store.objects[k][0]) for k in store.puts}
    assert set(made) == {"simulator", "selector"}  # the artefact component has no deployed version
    assert made["simulator"]["state"] == "approved" and made["simulator"]["events"][0]["note"] == FW.INIT_NOTE
    assert pins.value("ALPASIM_REF") not in json.dumps(made)  # pin names, never their values
    assert FW.main(["check", BUCKET, REGION], env, factory) == 0
    n = len(store.puts)
    assert launcher.main(["init"], env, factory) == 0 and len(store.puts) == n  # a version keeps its record

    # a deploy that moves ALPASIM_REF: the live simulator version has no record
    moved = pins.env_file().replace(
        f"PIN_ALPASIM_REF='{pins.value('ALPASIM_REF')}'", "PIN_ALPASIM_REF='" + "0" * 40 + "'"
    )
    store.objects[FW.PINS_ENV_KEY] = (moved.encode(), '"p2"', None)
    comp = SPEC.component(SPEC.load(json.loads(env["PAI_CONTEXT_JSON"])["flywheelSpec"], pins), "simulator")
    live = SPEC.version_key(SPEC.pin_values(comp, FW.pins_env(moved)))
    capsys.readouterr()
    assert FW.main(["check", BUCKET, REGION], env, factory) == 4
    out = capsys.readouterr().out
    assert f"simulator {live[:12]}" in out
    assert out.rstrip().endswith(f"{repo.cli_name()} flywheel registry check")  # the CLI's name, not a literal
    # the CLI sends every text key, empty when not given (lib/flywheel.py decision_request)
    ask = {
        **env,
        "COMPONENT": "simulator",
        "VERSION": live,
        "EVIDENCE": _batch(store, 1, "FAIL"),
        "NOTE": "",
        "OVERRIDE": "",
        "RETRY": "",
    }
    n = len(store.puts)
    assert launcher.main(["approve"], {**ask, "DRY_RUN": "1"}, factory) == 2  # not PASS, no override
    assert launcher.main(["approve"], {**ask, "OVERRIDE": "known: the map of one scene", "DRY_RUN": "1"}, factory) == 0
    assert len(store.puts) == n, "a plan writes nothing"
    assert launcher.main(["approve"], {**ask, "OVERRIDE": "known: the map of one scene"}, factory) == 0
    key = L.registry_key("simulator", live)
    rec = json.loads(store.objects[key][0])
    assert rec["state"] == "approved" and rec["values_ref"]["from"] == "deployed"
    assert rec["events"][-1]["override"] == "known: the map of one scene"
    assert rec["events"][-1]["evidence"][0]["verdict"] == "FAIL"
    assert FW.main(["check", BUCKET, REGION], env, factory) == 0

    # a PASS of another library file needs an override, one of the Spec's does not
    capsys.readouterr()
    assert launcher.main(["approve"], {**ask, "EVIDENCE": _batch(store, 4, "PASS")}, factory) == 2
    assert "another file than the library library.yaml" in capsys.readouterr().err
    # a batch of a train library is never the evidence of an approval, also with an override
    train = _batch(store, 6, "PASS", SPEC.sha256_file(tmp_path / "library.yaml"))
    tkey = L.run_prefix("alpasim-batch", train.split("/")[1], "artifacts") + "run.json"
    doc = json.loads(store.objects[tkey][0])
    store.objects[tkey] = (json.dumps({**doc, "params": {**doc["params"], "split_set": "train"}}).encode(), '"r"', None)
    assert launcher.main(["approve"], {**ask, "EVIDENCE": train, "OVERRIDE": "it looked fine"}, factory) == 2
    assert "never the evidence of an approval" in capsys.readouterr().err
    ref = _batch(store, 5, "PASS", SPEC.sha256_file(tmp_path / "library.yaml"))
    before = dict(store.objects)
    assert launcher.main(["approve"], {**ask, "EVIDENCE": ref}, factory) == 0
    assert [e["state"] for e in json.loads(store.objects[key][0])["events"]] == ["approved", "approved"]
    # a decision on a stale record: its If-Match fails, exit 1
    stale = lambda bucket, region: Stale(store, before)
    assert launcher.main(["reject"], {**ask, "EVIDENCE": ref, "NOTE": "a regression"}, stale) == 1
    assert "changed since it was read" in capsys.readouterr().err
    assert launcher.main(["reject"], {**ask, "EVIDENCE": ref, "NOTE": "a regression"}, factory) == 0
    assert json.loads(store.objects[key][0])["state"] == "rejected"
    assert FW.main(["check", BUCKET, REGION], env, factory) == 4
    n = len(store.puts)
    # a key that is neither the deployed one nor a record's, and a control character, are refused
    for bad in ({"VERSION": "c" * 64}, {"NOTE": "a\nRUN_ID=forged"}):
        assert launcher.main(["approve"], {**ask, **bad, "EVIDENCE": _batch(store, 2, "PASS")}, factory) == 2
    assert "not the deployed version" in capsys.readouterr().err
    assert len(store.puts) == n
    # the Policy: an AlpaGym run that the evidence evaluated, its version from the listed driver/ digest
    gym, ref = ulid_run(9), _batch(store, 3, "PASS")
    key = L.run_prefix("alpasim-batch", ref.split("/")[1], "artifacts") + "run.json"
    driver = {
        "uri": f"s3://{BUCKET}/{run_key('alpagym', gym)}driver/",
        "name": f"alpagym_driver:{gym}",
        "resolved": True,
        "objects": [{"key": "w.safetensors", "etag": "e1"}],
    }
    store.objects[key] = (json.dumps({**json.loads(store.objects[key][0]), "inputs": [driver]}).encode(), '"r"', None)
    pol = {**ask, "COMPONENT": "policy", "VERSION": f"alpagym/{gym}", "EVIDENCE": ref}
    assert launcher.main(["approve"], pol, factory) == 0
    [rec] = [json.loads(store.objects[k][0]) for k in store.puts[n:]]
    assert rec["state"] == "approved" and rec["values_ref"]["run"] == f"alpagym/{gym}"
    assert rec["values_ref"]["digest"].startswith("list:")
    # by its key, the version is the record's AlpaGym run: a batch that evaluated other weights needs an override
    other, gym2 = _batch(store, 7, "PASS"), ulid_run(8)
    okey = L.run_prefix("alpasim-batch", other.split("/")[1], "artifacts") + "run.json"
    g2 = {**driver, "uri": driver["uri"].replace(gym, gym2), "name": f"alpagym_driver:{gym2}"}
    store.objects[okey] = (json.dumps({**json.loads(store.objects[okey][0]), "inputs": [g2]}).encode(), '"r"', None)
    capsys.readouterr()
    by_key = {**pol, "VERSION": rec["version_key"], "DRY_RUN": "1"}
    assert launcher.main(["approve"], {**by_key, "EVIDENCE": other}, factory) == 2
    assert "did not evaluate this version" in capsys.readouterr().err
    assert launcher.main(["approve"], by_key, factory) == 0


EXT = "ext7-acme-train"
EXTERNAL = (
    f"  - name: own-policy\n    role: policy\n    artefact: external_run\n    stage: {EXT}\n"
    "    continue: [acme, train, next]\n    options: [--mode=cutoff]\n"
)


def test_an_external_training_run_is_a_policy_version_of_its_models(tmp_path, launcher, capsys):
    """This repository gives the run no verdict, so its approval needs an override. continue: and options: are argv
    words, never --yes."""
    got = SPEC.component(SPEC.load(spec_file(tmp_path, GOOD + EXTERNAL), pins), "own-policy")
    assert (got["stage"], got["continue"], got["options"]) == (EXT, ["acme", "train", "next"], ["--mode=cutoff"])
    for bad, why in [
        (EXTERNAL.replace(EXT, "ext9-x"), "stage must be"),
        (EXTERNAL.replace("--mode=cutoff", "--yes"), "no --yes"),
        (EXTERNAL.replace("next]", "next; rm]"), "continue must list"),
        (GOOD.replace("pins: [EMBED_MODEL_REVISION]", f"pins: [EMBED_MODEL_REVISION]\n    stage: {EXT}"), "fields of"),
    ]:
        with pytest.raises(SPEC.SpecError, match=why):
            SPEC.load(spec_file(tmp_path, GOOD + bad if "fields of" not in why else bad), pins)
    store = FakeStore()
    store.objects[FW.PINS_ENV_KEY] = (pins.env_file().encode(), '"p1"', None)
    rid = ulid_run(31)
    models = [{"name": "acme/policy-r02", "revision": "sha256:" + "a" * 64, "source": "s3"}]
    folder = L.run_prefix(EXT, rid, "artifacts")
    store.objects[folder + "run.json"] = (
        json.dumps({"run_id": rid, "stage": EXT, "models": models}).encode(),
        '"r"',
        None,
    )
    env = {"PAI_CONTEXT_JSON": json.dumps({"flywheelSpec": spec_file(tmp_path, GOOD + EXTERNAL)}), "REGION": REGION}
    ask = {**env, "COMPONENT": "own-policy", "VERSION": f"{EXT}/{rid}", "EVIDENCE": f"{EXT}/{rid}"}
    ask.update(NOTE="", OVERRIDE="", RETRY="")
    factory = lambda bucket, region: store
    assert launcher.main(["approve"], ask, factory) == 2  # no verdict: the owner's override
    # nor does a PASS of a batch that never ran it gate it
    assert launcher.main(["approve"], {**ask, "EVIDENCE": _batch(store, 40, "PASS"), "DRY_RUN": "1"}, factory) == 2
    assert launcher.main(["approve"], {**ask, "OVERRIDE": "held-out reward up on every cell"}, factory) == 0
    [rec] = [json.loads(store.objects[k][0]) for k in store.puts]
    digest = SPEC.external_digest([["acme/policy-r02", "sha256:" + "a" * 64]])
    assert rec["values_ref"] == {"run": f"{EXT}/{rid}", "digest": digest}
    assert rec["version_key"] == SPEC.version_key(SPEC.artefact_values(got, rid, digest))
    # one more round: another version, so its key no longer names what the record approved
    store.objects[folder + "run.json"] = (
        json.dumps(
            {"run_id": rid, "stage": EXT, "models": [*models, {**models[0], "name": "acme/policy-r03"}]}
        ).encode(),
        '"r2"',
        None,
    )
    capsys.readouterr()
    by_key = {**ask, "VERSION": rec["version_key"], "OVERRIDE": "again", "DRY_RUN": "1"}
    assert launcher.main(["approve"], by_key, factory) == 2
    assert "other models than the record" in capsys.readouterr().err
    # ... but the version that the record approved can still be rejected by its key
    assert launcher.main(["reject"], {**by_key, "OVERRIDE": "", "NOTE": "worse held-out reward"}, factory) == 0
    # the CLI sends a run of the stage as VERSION
    from pipeline_cli.lib import flywheel as lib_flywheel  # noqa: PLC0415

    assert lib_flywheel.decision_request("own-policy", f"{EXT}/{rid}", f"{EXT}/{rid}", override="x")["VERSION"]


def test_baseline_approved_is_the_newest_passing_evidence_of_this_library_file(tmp_path, monkeypatch, cli_calls):
    """With reads only, and only a batch whose launches ran the deployed harness."""
    aws, asked = sample_aws(), []
    monkeypatch.setattr(core_aws, "session", lambda env, *_a, **_k: asked.append(env.region) or aws)
    path = spec_file(tmp_path, GOOD)
    # two GPU regions: the records are read in the home (first) one, the batches in --region
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": path, "gpuRegions": f"eu-west-1,{REGION}"}))
    lib_file = tmp_path / "library.yaml"
    sha = SPEC.sha256_file(lib_file)
    old, new, other, stale = (ulid_run(n, hours=h) for n, h in ((31, -3), (32, -2), (33, -1), (34, 0)))
    gpu, harness = aws.s3["gpu"].objects, {"scripts_sha256": "d" * 64, "pins_sha256": "c" * 64}
    gpu["code/scripts/lineage/_build.json"] = json.dumps(harness).encode()
    for n, (rid, lib_sha, pins_sha) in enumerate(
        ((old, sha, "c"), (new, sha, "c"), (other, "f" * 64, "c"), (stale, sha, "e"))
    ):  # stale: its launch from before a deploy
        launch = ulid_run(41 + n)
        gpu[run_key("alpasim-batch", rid, "run.json")] = json.dumps(
            {
                "stage": "alpasim-batch",
                "run_id": rid,
                "params": {"library_sha256": lib_sha},
                "parents": [{"stage": "alpasim", "run_id": launch}],
            }
        ).encode()
        gpu[run_key("alpasim", launch, "run.json")] = json.dumps(
            {"stage": "alpasim", "run_id": launch, "harness": {**harness, "pins_sha256": pins_sha * 64}}
        ).encode()
    spec = SPEC.load(path, pins)
    rec = FW.new_record(
        SPEC.component(spec, "simulator"), "a" * 64, {"pins_sha256": "b" * 64, "from": "deployed"}, spec
    )
    for rid in (old, new, other, stale):
        rec = FW.decide(
            rec, "approved", at="2000-01-01T00:00:00Z", evidence=[{"run": f"alpasim-batch/{rid}", "verdict": "PASS"}]
        )
    aws.s3["gpu"].objects[L.registry_key("simulator", "a" * 64)] = json.dumps(rec).encode()

    r = CliRunner().invoke(
        cli.root, ["launch", "alpasim-batch", str(lib_file), "--baseline", "approved", "--region", REGION]
    )
    assert r.exit_code == 0, r.output
    [call] = cli_calls
    assert call["argv"][call["argv"].index("--baseline") + 1] == new
    assert asked == [REGION, "eu-west-1"]
    aws.s3["gpu"].objects.pop(run_key("alpasim-batch", new, "run.json"))
    aws.s3["gpu"].objects.pop(run_key("alpasim-batch", old, "run.json"))
    r = CliRunner().invoke(
        cli.root, ["launch", "alpasim-batch", str(lib_file), "--baseline", "approved", "--region", REGION]
    )
    assert r.exit_code == 1 and "no approved version" in r.output
    # no pins.env deployed in the fake: the live versions are unknown, so check is not ok
    r = CliRunner().invoke(cli.root, ["flywheel", "registry", "check", "--region", REGION])
    assert r.exit_code == 4, r.output
    for words, want in (
        (["show", "simulator"], "a" * 64),
        (["show", "simulator", "a" * 64], new),
        (["list"], "approved=1"),
    ):
        r = CliRunner().invoke(cli.root, ["flywheel", "registry", *words, "--region", REGION])
        assert r.exit_code == 0 and want in r.output, r.output


def test_one_registry_in_the_home_gpu_region(tmp_path, launcher, monkeypatch):
    """init in the second region reads its own pins.env and writes the home (first) region's bucket."""
    second, home = FakeStore(), FakeStore()
    second.objects[FW.PINS_ENV_KEY] = (pins.env_file().encode(), '"p1"', None)
    buckets, stores = {REGION: BUCKET, "us-west-2": "second-bucket"}, {BUCKET: home, "second-bucket": second}
    for mod in (launcher, FW):
        monkeypatch.setattr(mod, "contract", lambda component, key, region: buckets[region])
    env = {
        "PAI_CONTEXT_JSON": json.dumps(
            {"flywheelSpec": spec_file(tmp_path, GOOD), "gpuRegions": f"{REGION},us-west-2"}
        ),
        "REGION": "us-west-2",
    }
    factory = lambda bucket, region: stores[bucket]
    assert launcher.main(["init"], env, factory) == 0
    assert second.puts == [] and len(home.puts) == 2
    assert FW.main(["check", "second-bucket", "us-west-2"], env, factory) == 0


def test_setup_and_smoke_print_one_flywheel_line_and_nothing_without_a_spec(tmp_path):
    """bin/lib/checks.sh flywheel_check: registry.py check exits 10 with no Spec, 4 with a version not approved."""
    fake = tmp_path / "python"
    fake.write_text('#!/bin/sh\necho "flywheel registry: 1 component(s) not approved"\nexit "$FAKE_RC"\n')
    fake.chmod(0o755)

    def run(rc_: int) -> str:
        r = run_bash(
            '. bin/lib/checks.sh\nflywheel_check "$1" "$2"',
            "us-east-2",
            "gpu-bucket",
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHON": str(fake), "FAKE_RC": str(rc_)},
        )
        return r.stdout + r.stderr

    assert run(10) == ""
    assert run(4).split("\n")[1:3] == [
        "== Flywheel registry (us-east-2)",
        "  WARN  flywheel registry: 1 component(s) not approved",
    ]

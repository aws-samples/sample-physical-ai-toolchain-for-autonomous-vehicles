"""A trained driver plugin as a Policy candidate (bin/flywheel.py candidate and approve, scripts/flywheel/spec.py
plugin_values). Offline, on made-up records (docs/design/byo-models.md D6, D7 step 4, D9)."""

import base64
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

from aws_fakes import sample_aws, ulid_run
from helpers import ROOT, build_wheel, load_module
from test_flywheel import ListStore
from test_run_catalog import rc

from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from stacks import layout as L
from stacks.sfn_runner import stages as S

FW = load_module("fw_policy_candidate_test", ROOT / "scripts/flywheel/registry.py")
PF = load_module("pf_policy_candidate_test", ROOT / "scripts/flywheel/policy_failures.py")
SPEC = FW.SPEC
REGION, BUCKET = "us-east-2", "gpu-bucket"
PLUGIN = f"s3://{BUCKET}/models/alpasim/my-driver/"
WHEEL = PLUGIN + "my_driver-1.0.0-py3-none-any.whl"
WEIGHTS, DATA = PLUGIN + "weights/w.safetensors", PLUGIN + "data/bank.zip"
REQS = PLUGIN + "my_driver-1.0.0-py3-none-any.requirements.txt"
NUREC = ulid_run(70)


TRAINED = dt.datetime.fromtimestamp(2_000_000_000, dt.timezone.utc)  # S3 LastModified of each object
EXPORTED = TRAINED - dt.timedelta(days=3)  # of an export's COMPLETE: older than the trained files


class PluginStore(ListStore):
    """The bucket with Store.head and download; `checksums` and `modified` override an object's head."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.checksums, self.modified, self.downloads = {}, {}, []

    def head(self, key):
        o = self.objects.get(key)
        if o is None:
            return None
        sha = base64.b64encode(hashlib.sha256(o[0]).digest()).decode()
        return {
            "size": len(o[0]),
            "checksum": self.checksums.get(key, sha),
            "type": "FULL_OBJECT",
            "modified": self.modified.get(key, TRAINED),
        }

    def download(self, key, path, limit):
        self.downloads.append(key)
        o = self.objects.get(key)
        if o is None or len(o[0]) > limit:
            raise rc.Refused(f"{key}: not there, or larger than {limit}")
        Path(path).write_bytes(o[0])


def _put(store, uri: str, body: bytes) -> str:
    store.objects[uri.removeprefix(f"s3://{BUCKET}/")] = (body, '"x"', None)
    return hashlib.sha256(body).hexdigest()


def export(store, name: str = "student", criteria: bool = True) -> str:
    """A complete policy-failures version of one row. Returns its DATASET_REF."""
    prefix = L.dataset_prefix(PF.KIND, name, 1)
    row = {
        "schema": PF.SCHEMA,
        "scene": f"nurec:{NUREC}",
        "scenario": None,
        "nurec_run": f"nurec/{NUREC}",
        "start_us": 0,
        "scene_source": None,
        "drive_ids": ["drive-one"],
        "clip_ids": [],
        "sources": [],
        "pii": "unredacted",
        "split": "train",
        "driver": {"name": "vavam"},
        "failure": {"metrics": {"collision_at_fault": 1.0}},
        "review": {"run": f"flywheel-review/{ulid_run(71)}", "kept": True, "note": None},
        "steps": {"prefix": f"{L.run_prefix('alpasim', ulid_run(72))}steps/clipgt-a/r0/", "sums_sha256": "c" * 64},
        "harness": {},
    }
    manifest = (json.dumps(row) + "\n").encode()
    crit = b'{"criteria": []}\n'
    sha = hashlib.sha256(manifest).hexdigest()
    version = {
        "v": 1,
        "kind": PF.KIND,
        "schema": PF.SCHEMA,
        "dataset": name,
        "version": "v001",
        "manifest": "manifest.jsonl",
        "manifest_sha256": sha,
        "criteria_sha256": hashlib.sha256(crit).hexdigest(),
    }
    files = {"version.json": json.dumps(version).encode(), "manifest.jsonl": manifest, "COMPLETE": f"{sha}\n".encode()}
    if criteria:
        files["criteria.json"] = crit
    for f, body in files.items():
        store.objects[prefix + f] = (body, '"x"', None)
    store.modified[prefix + "COMPLETE"] = EXPORTED
    return f"{PF.KIND}/{name}@v001#sha256:{sha}"


def spec_file(tmp_path) -> str:
    path = tmp_path / "flywheel.yaml"
    path.write_text(
        "flywheel:\n  name: test\n  version: 1\ncomponents:\n  - name: policy\n    role: policy\n"
        "    artefact: driver_plugin\n"
    )
    return str(path)


@pytest.fixture
def launcher(monkeypatch):
    mod = load_module("flywheel_policy_candidate_test", ROOT / "bin/flywheel.py")
    mod.RC = rc  # so that the store's exceptions match
    monkeypatch.setattr(mod, "contract", lambda component, key, region: BUCKET)
    return mod


@pytest.fixture
def world(tmp_path):
    """A bucket with a plugin and an export, and the candidate's env as the CLI sends it."""
    store = PluginStore(server_time=time.time())
    wheel = _put(store, WHEEL, build_wheel(tmp_path).read_bytes())
    weights = _put(store, WEIGHTS, b"made-up weights")
    env = {
        "PAI_CONTEXT_JSON": json.dumps({"flywheelSpec": spec_file(tmp_path)}),
        "REGION": REGION,
        "COMPONENT": "policy",
        "NOTE": "",
        "RETRY": "",
        "ALLOW_MULTIPLE": "",
        "DRIVER_PLUGIN": WHEEL,
        "DRIVER_PLUGIN_SHA256": wheel,
        "DRIVER": "my_driver",
        "DRIVER_WEIGHTS": WEIGHTS,
        "DRIVER_WEIGHTS_SHA256": weights,
        "DRIVER_DATA": "",
        "DRIVER_DATA_SHA256": "",
        "DRIVER_PLUGIN_REQUIREMENTS_SHA256": "",
        "TYPES": "",
        "TRAINED_ON": export(store),
    }
    return store, env


def _run(launcher, store, env: dict, capsys, verb: str = "candidate") -> tuple:
    code = launcher.main([verb], env, lambda bucket, region: store)
    out = capsys.readouterr()
    return code, out.out + out.err


def test_spec_plugin_values_pin_every_object_and_name_null_only_what_is_not_there():
    env = {"DRIVER_PLUGIN_SHA256": "a" * 64, "DRIVER": "my_driver", "DRIVER_WEIGHTS_SHA256": "b" * 64}
    assert SPEC.plugin_values(env) == {
        "driver_plugin": "a" * 64,
        "driver": "my_driver",
        "driver_weights": "b" * 64,
        "driver_data": None,
        "requirements": None,
    }
    for change, why in (
        ({"DRIVER_WEIGHTS_SHA256": ""}, "bytes of its driver weights"),
        ({"DRIVER_DATA": DATA}, "bytes of its data"),
        ({"DRIVER": "My-driver"}, "driver config name"),
        ({"DRIVER_PLUGIN_REQUIREMENTS_SHA256": "x"}, "64 lower-case hex"),
    ):
        with pytest.raises(SPEC.SpecError, match=why):
            SPEC.plugin_values({**env, **change})
    with_data = SPEC.plugin_values({**env, "DRIVER_DATA": DATA, "DRIVER_DATA_SHA256": "c" * 64})
    assert SPEC.version_key(with_data) != SPEC.version_key(SPEC.plugin_values(env))


def test_a_plugin_candidate_reads_everything_before_it_writes_its_values_and_export(tmp_path, launcher, world, capsys):
    """The checks that need no download come before the wheel's download."""
    store, env = world
    for change, why in (
        ({"DRIVER_PLUGIN": "", "DRIVER_PLUGIN_SHA256": ""}, "names its wheel"),
        ({"DRIVER_WEIGHTS": ""}, "names its weights"),
        ({"DRIVER_WEIGHTS": PLUGIN + "weights/", "DRIVER_WEIGHTS_SHA256": ""}, "not a prefix"),
        ({"DRIVER_DATA": DATA}, "bytes of its data"),
        ({"DRIVER": "alpamayo1_5"}, "built-in AlpaSim driver"),
        ({"DRIVER_PLUGIN": f"s3://other-bucket/models/alpasim/my-driver/{WHEEL.rsplit('/', 1)[1]}"}, "must be under"),
        ({"DRIVER_WEIGHTS_SHA256": "d" * 64}, "S3 SHA256"),
        ({"ALLOW_MULTIPLE": "1"}, "one component"),
        ({"TRAINED_ON": "policy-failures/student"}, "the DATASET_REF of a Policy export"),
        ({"TRAINED_ON": "policy-failures/student@v001#sha256:" + "e" * 64}, "not the one that TRAINED_ON recorded"),
        ({"TRAINED_ON": export(store, "nocrit", criteria=False)}, "no criteria.json"),
    ):
        code, out = _run(launcher, store, {**env, **change, "DRY_RUN": "1"}, capsys)
        assert code == 2 and why in out, (change, out)
    assert store.downloads == [], "each refusal above comes before the download of the wheel"
    # the S3 checksum is an early check; the sha256 of the downloaded wheel decides
    key = WHEEL.removeprefix(f"s3://{BUCKET}/")
    store.checksums[key] = None
    _put(store, WHEEL, b"not the wheel")
    code, out = _run(launcher, store, {**env, "DRY_RUN": "1"}, capsys)
    assert code == 2 and "not DRIVER_PLUGIN_SHA256" in out
    (tmp_path / "bad").mkdir()
    bad = _put(store, WHEEL, build_wheel(tmp_path / "bad", entry_points=None).read_bytes())
    code, out = _run(launcher, store, {**env, "DRIVER_PLUGIN_SHA256": bad, "DRY_RUN": "1"}, capsys)
    assert code == 2 and "the wheel is refused" in out and "alpasim.models" in out
    del store.checksums[key]
    _put(store, WHEEL, build_wheel(tmp_path).read_bytes())
    code, out = _run(launcher, store, {**env, "DRIVER": "other_driver", "DRY_RUN": "1"}, capsys)
    assert code == 2 and "has no my_driver/configs/driver/other_driver.yaml" in out, out
    req = _put(store, REQS, b"numpy==2.0.0 --hash=sha256:" + b"f" * 64 + b"\n")
    code, out = _run(launcher, store, {**env, "DRY_RUN": "1"}, capsys)
    assert code == 2 and "give its sha256" in out
    assert store.puts == [], "a plan or a refusal writes nothing"

    env = {**env, "DRIVER_PLUGIN_REQUIREMENTS_SHA256": req}
    code, out = _run(launcher, store, {**env, "DRY_RUN": "1"}, capsys)
    assert code == 0 and "-> candidate" in out and "no code of it ran" in out and "S3 SHA256 matches" in out, out
    assert store.puts == []
    code, out = _run(launcher, store, {**env, "NOTE": "the student after one round"}, capsys)
    assert code == 0, out
    rid = out.split("RUN_ID=", 1)[1].split()[0]
    doc = json.loads(store.objects[S.harness_doc_key(rid)][0])
    values = SPEC.plugin_values(env)
    key = SPEC.version_key(values)
    assert doc["artefact"] == "driver_plugin" and doc["values"] == values and doc["version_key"] == key
    assert doc["plugin"]["DRIVER_PLUGIN"] == WHEEL and doc["trained_on"]["ref"] == env["TRAINED_ON"]
    assert doc["trained_on"]["criteria_sha256"] == hashlib.sha256(b'{"criteria": []}\n').hexdigest()
    run = json.loads(store.objects[L.run_prefix("flywheel-candidate", rid) + "run.json"][0])
    pinned = {e["name"]: e.get("sha256") for e in run["inputs"]}
    assert {k: pinned.get(k) for k in ("driver_plugin", "driver_weights", "driver_plugin_requirements")} == {
        "driver_plugin": values["driver_plugin"],
        "driver_weights": values["driver_weights"],
        "driver_plugin_requirements": req,
    }, "run.json names each object of the version, as a plugin launch does"
    rec = json.loads(store.objects[L.registry_key("policy", key)][0])
    assert rec["state"] == "candidate" and rec["artefact"] == "driver_plugin"
    assert rec["values_ref"] == {"from": "candidate", "run": f"flywheel-candidate/{rid}"}
    with pytest.raises(S.InvalidInput, match="has no overrides"):  # not a harness candidate
        S.harness_env("alpasim", rid, doc, rec)
    code, out = _run(launcher, store, {**env, "DRY_RUN": "1"}, capsys)
    assert code == 2 and "is candidate in the registry already" in out


def test_the_test_wheel_built_again_later_is_the_pinned_bytes(tmp_path, monkeypatch):
    """The test above builds the wheel again after its pin."""
    first = build_wheel(tmp_path).read_bytes()
    later = time.time() + 3600
    monkeypatch.setattr(time, "time", lambda: later)
    assert build_wheel(tmp_path).read_bytes() == first


def test_a_plugin_candidate_keeps_its_types_outside_the_version_key(launcher, world, capsys):
    """--types takes only the types of `launch alpasim --types`."""
    store, env = world
    code, out = _run(launcher, store, {**env, "TYPES": "m7i.large", "DRY_RUN": "1"}, capsys)
    assert code == 2 and "TYPES" in out and "not allowed" in out
    assert store.downloads == [] and store.puts == [], "a refusal comes before the download and any write"

    code, out = _run(launcher, store, {**env, "TYPES": "g7e.8xlarge g7e.12xlarge"}, capsys)
    assert code == 0 and "instance types g7e.8xlarge g7e.12xlarge (--types" in out, out
    doc = json.loads(store.objects[S.harness_doc_key(out.split("RUN_ID=", 1)[1].split()[0])][0])
    assert doc["types"] == ["g7e.8xlarge", "g7e.12xlarge"]
    assert doc["version_key"] == SPEC.version_key(SPEC.plugin_values(env)), "the types are not a value of the version"


def test_a_plugin_candidate_refuses_an_export_that_is_not_older_than_its_trained_files(launcher, world, capsys):
    """The S3 LastModified times are compared before the wheel's download. A time that does not read refuses too
    (docs/design/byo-models.md D5)."""
    store, env = world
    done = L.dataset_prefix(PF.KIND, "student", 1) + "COMPLETE"
    for key, at, why in (
        (WEIGHTS, EXPORTED, "not newer than the COMPLETE"),
        (WHEEL, EXPORTED - dt.timedelta(hours=1), "not newer than the COMPLETE"),
        (done, None, "LastModified does not read"),
    ):
        key = key.removeprefix(f"s3://{BUCKET}/")
        old = store.modified.get(key, TRAINED)
        store.modified[key] = at
        code, out = _run(launcher, store, {**env, "DRY_RUN": "1"}, capsys)
        assert code == 2 and why in out, (key, out)
        store.modified[key] = old
    assert store.downloads == [] and store.puts == [], "each refusal comes before the download and any write"
    code, out = _run(launcher, store, env, capsys)
    assert code == 0 and "is older than the wheel and the weights" in out and "is your word" in out, out
    doc = json.loads(store.objects[S.harness_doc_key(out.split("RUN_ID=", 1)[1].split()[0])][0])
    assert doc["trained_on"]["complete_at"] == EXPORTED.isoformat(timespec="seconds")


def _launch(store, n: int, values: dict, renderer: str | None = None, **change) -> str:
    """A plugin launch's run.json as scripts/driver_plugin.sh records it. Returns its run ID."""
    rid = ulid_run(n)
    inputs = {
        "driver_plugin": (WHEEL, values["driver_plugin"]),
        "driver_weights": (WEIGHTS, values["driver_weights"]),
        **change,
    }
    doc = {
        "stage": "alpasim",
        "run_id": rid,
        "params": {
            "driver": values["driver"],
            "driver_source": "plugin",
            **({"renderer": renderer} if renderer else {}),
        },
        "inputs": [{"uri": u, "name": k, "sha256": s} for k, (u, s) in inputs.items() if u],
    }
    store.objects[L.run_prefix("alpasim", rid) + "run.json"] = (json.dumps(doc).encode(), '"l"', None)
    return rid


def _batch(store, n: int, labels: dict, verdict: str = "PASS", renderer: str = "nurec") -> str:
    """A library batch of these launches by driver label. Returns its ref."""
    rid = ulid_run(n)
    rj = {
        "stage": "alpasim-batch",
        "run_id": rid,
        "exit_code": 0,
        "params": {},
        "results": [
            {"scenario": "lib@1/s", "driver": d, "renderer": renderer, "runs": runs} for d, runs in labels.items()
        ],
    }
    folder = L.run_prefix("alpasim-batch", rid)
    store.objects[folder + "run.json"] = (json.dumps(rj).encode(), '"b"', None)
    store.objects[folder + "gates.json"] = (json.dumps({"status": verdict, "checks": [{}]}).encode(), '"g"', None)
    return f"alpasim-batch/{rid}"


def test_a_world_model_run_is_policy_evidence_only_where_the_library_names_its_renderer(launcher, world, capsys):
    """The library must name the renderer so that the baseline ran it too (docs/design/generative-simulation.md D34)."""
    store, env = world
    code, out = _run(launcher, store, env, capsys)
    cid = out.split("RUN_ID=", 1)[1].split()[0]
    values = SPEC.plugin_values(env)
    label = f"my_driver@candidate:{cid}"
    ask = {**env, "VERSION": f"flywheel-candidate/{cid}", "OVERRIDE": "", "NOTE": "", "RETRY": "", "DRY_RUN": "1"}
    world_run = _launch(store, 111, values, renderer="omnidreams")
    for evidence, ok in (
        (f"alpasim/{world_run}", False),
        (_batch(store, 110, {label: [world_run]}), False),
        (_batch(store, 112, {label: [_launch(store, 113, values, renderer="nurec")]}), True),
        (_batch(store, 114, {label: [world_run], "alpamayo1_5": [ulid_run(115)]}, renderer="omnidreams"), True),
    ):
        code, out = _run(launcher, store, {**ask, "EVIDENCE": evidence}, capsys, "approve")
        assert (code == 0) == ok, (evidence, out)
        assert ok or "param renderer 'omnidreams'" in out, out


def test_an_approval_binds_every_value_of_the_plugin_version_and_records_it_plugin_graded(
    launcher, world, capsys, monkeypatch
):
    store, env = world
    code, out = _run(launcher, store, env, capsys)
    cid = out.split("RUN_ID=", 1)[1].split()[0]
    values = SPEC.plugin_values(env)
    key, label = SPEC.version_key(values), f"my_driver@candidate:{cid}"
    ask = {**env, "VERSION": f"flywheel-candidate/{cid}", "OVERRIDE": "", "NOTE": "", "RETRY": ""}
    good = _batch(store, 90, {label: [_launch(store, 91, values)], "alpamayo1_5": [ulid_run(92)]})
    other = L.run_prefix("alpasim", _launch(store, 103, values)) + "run.json"  # it names another run
    store.objects[other] = (store.objects[other][0].replace(ulid_run(103).encode(), ulid_run(104).encode()), "", None)
    for evidence, why in (
        (_batch(store, 105, {label: [ulid_run(103)]}), "no run.json"),
        (
            _batch(store, 93, {label: [_launch(store, 94, values, driver_weights=(WEIGHTS, "e" * 64))]}),
            "driver_weights",
        ),
        (_batch(store, 95, {label: [_launch(store, 96, values, driver_data=(DATA, "f" * 64))]}), "names null"),
        (_batch(store, 97, {"my_driver": [_launch(store, 98, values)]}), "no launch of a driver"),
        (_batch(store, 99, {label: [_launch(store, 91, values), ulid_run(100)]}), "no run.json"),
    ):
        code, out = _run(launcher, store, {**ask, "EVIDENCE": evidence, "DRY_RUN": "1"}, capsys, "approve")
        assert code == 2 and "did not run every value" in out and why in out, (why, out)
    # by its key too, evidence that did not run every value is not this version's, unless the owner overrides
    by_key = {
        **ask,
        "VERSION": key,
        "EVIDENCE": _batch(store, 101, {label: [_launch(store, 102, {**values, "driver": "other"})]}),
    }
    code, out = _run(launcher, store, {**by_key, "DRY_RUN": "1"}, capsys, "approve")
    assert code == 2 and "did not run every value of this version" in out
    n = len(store.puts)
    code, out = _run(launcher, store, {**ask, "EVIDENCE": good}, capsys, "approve")
    assert code == 0 and "graded_by: plugin" in out, out
    rec = json.loads(store.objects[L.registry_key("policy", key)][0])
    assert [e["state"] for e in rec["events"]] == ["candidate", "approved"] and len(store.puts) == n + 1
    assert rec["events"][-1]["graded_by"] == "plugin" and rec["events"][-1]["evidence"][0]["verdict"] == "PASS"
    assert "graded_by" not in rec["events"][0]
    code, out = _run(launcher, store, {**ask, "VERSION": key, "EVIDENCE": good, "DRY_RUN": "1"}, capsys, "approve")
    assert code == 0 and "approved -> approved" in out

    fake = sample_aws()
    monkeypatch.setattr(core_aws, "session", lambda e, *_a, **_k: fake)
    monkeypatch.setenv("PAI_CONTEXT_JSON", env["PAI_CONTEXT_JSON"])
    fake.s3["gpu"].objects[L.registry_key("policy", key)] = json.dumps(rec).encode()
    for words in (["show", "policy"], ["show", "policy", key]):
        r = CliRunner().invoke(cli.root, ["flywheel", "registry", *words, "--region", REGION])
        assert r.exit_code == 0 and "graded_by: plugin" in r.output, r.output

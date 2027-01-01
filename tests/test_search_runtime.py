"""The Stage 4 search runtime (-c searchRuntime=true), offline. S3 Vectors searches: tests/test_search_vectors.py."""

import contextlib
import fnmatch
import hashlib
import http.client
import importlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import types
import urllib.error
import urllib.request

import numpy as np
import pytest

import cfn
from helpers import CLI, fake_aws_env, load_module, pins_env_text, run_python, write_exe, write_pins_env
from pipeline_cli.lib import runs
from stacks import layout, pins
from stacks.search_runtime_stack import DENIED_ACTIONS, IMAGE_FILES, RUNTIME_NAME, model_prefix

ROOT = cfn.REPO_ROOT
for d in ("containers/search_tags", "containers/search", "containers/search_runtime"):
    if str(ROOT / d) not in sys.path:
        sys.path.insert(0, str(ROOT / d))

STACK = "PhysicalAiAutoSearchRuntime"
GATE = {"search": "true", "searchRuntime": "true"}
ARN = f"arn:aws:bedrock-agentcore:us-east-2:{cfn.TEST_ACCOUNT}:runtime/pai_auto_clip_search-AbCdE12345"


@pytest.fixture(scope="module")
def asm() -> cfn.Assembly:
    return cfn.synth(GATE)


def _one(asm, rtype, stack=STACK):
    (res,) = asm.resources(stack, rtype).values()
    return res["Properties"]


# --- synth of the gate ---------------------------------------------------------------------------------------------
def test_the_runtime_is_vpc_only_v2_sigv4_with_a_small_environment(asm):
    p = _one(asm, "AWS::BedrockAgentCore::Runtime")
    assert p["AgentRuntimeName"] == RUNTIME_NAME and p["ProtocolConfiguration"] == "HTTP"
    assert "AuthorizerConfiguration" not in p  # no JWT entry: InvokeAgentRuntime with SigV4 only
    net = p["NetworkConfiguration"]
    assert net["NetworkMode"] == "VPC" and len(net["NetworkModeConfig"]["Subnets"]) == 1
    # entry 0 of network/private-subnet-ids by default
    assert net["NetworkModeConfig"]["Subnets"][0]["Fn::Select"][0] == 0
    assert p["PlatformVersion"] == "V2"
    assert p["LifecycleConfiguration"] == {"IdleRuntimeSessionTimeout": 300, "MaxLifetime": 3600}
    env = p["EnvironmentVariables"]
    assert json.loads(env["MODEL_FILES"]) == pins.EMBED_TEXT_FILES and env["MODEL_PREFIX"] == model_prefix()
    assert env["HF_HUB_OFFLINE"] == "1" and env["TRANSFORMERS_OFFLINE"] == "1"
    # 4 KB in all, each value within the property's 2,048 (a deploy-time value counted as 256 characters)
    sizes = {k: len(v) if isinstance(v, str) else 256 for k, v in env.items()}
    assert sum(len(k) + n for k, n in sizes.items()) < 4096 and max(sizes.values()) <= 2048, sizes
    assert "ContainerUri" in p["AgentRuntimeArtifact"]["ContainerConfiguration"]


def test_the_gate_needs_its_inputs():
    with pytest.raises(RuntimeError, match=re.escape("needs [stages.search] enabled = true")):
        cfn.synth({"searchRuntime": "true"})
    # a model cache in another region needs the explicit bucket and key
    with pytest.raises(RuntimeError, match=re.escape("set [stages.search-runtime] model_bucket")):
        cfn.synth({**GATE, "gpuRegions": "us-west-2"})
    other = cfn.synth(
        {
            **GATE,
            "gpuRegions": "us-west-2",
            "searchModelBucket": cfn.REPLICA_CONTEXT["replicaBucket"],
            "searchModelKeyArn": cfn.REPLICA_CONTEXT["replicaKeyArn"],
        }
    )
    text = json.dumps(cfn.statements_for_role(other, STACK, "SearchRuntimeRole"))
    assert "s3.us-west-2.amazonaws.com" in text and "pai-test-gpu-bucket/cache/hf/hub/" in text
    assert "PhysicalAiAutoBase" not in other.manifest["artifacts"][STACK].get("dependencies", [])
    for bad in ("3", "x"):  # the VPC of PhysicalAiAutoNetwork has 3 private subnets in TEST_REGION
        with pytest.raises(RuntimeError, match=re.escape("[stages.search-runtime] subnet = ")):
            cfn.synth({**GATE, "searchRuntimeSubnet": bad})
    second = _one(cfn.synth({**GATE, "searchRuntimeSubnet": "1"}), "AWS::BedrockAgentCore::Runtime")
    assert second["NetworkConfiguration"]["NetworkModeConfig"]["Subnets"][0]["Fn::Select"][0] == 1
    with pytest.raises(RuntimeError, match="not a region with AgentCore Runtime V2"):
        cfn.synth(GATE, region="us-west-1")  # AgentCore has V1 only there
    assert STACK in cfn.synth(GATE, region="eu-central-1").templates


def test_pipeline_search_keeps_its_resources_with_the_gate(asm):
    """The runtime adds nothing to PhysicalAiAutoSearch."""
    alone = cfn.synth({"search": "true"})
    assert set(alone.resources("PhysicalAiAutoSearch")) == set(asm.resources("PhysicalAiAutoSearch"))
    names = {r["Properties"]["Name"] for r in alone.resources("PhysicalAiAutoSearch", "AWS::SSM::Parameter").values()}
    assert {f"/pai-auto/search/{k}" for k in ("vector-bucket-name", "vector-index-arn", "vector-key-arn")} <= names


# --- IAM -------------------------------------------------------------------------------------------------------------
def test_the_runtime_role_is_least_privilege(asm):
    statements = cfn.statements_for_role(asm, STACK, "SearchRuntimeRole")
    assert all(cfn.is_allow(st) for st in statements)
    got = {
        (frozenset(cfn.as_list(st["Action"])), tuple(sorted(cfn.render(r) for r in cfn.as_list(st["Resource"]))))
        for st in statements
    }
    log = f"arn:aws:logs:us-east-2:{cfn.TEST_ACCOUNT}:log-group:"
    objects = "arn:aws:s3:::${SsmParameterValuepaiautoartifactsbucket"
    by_action = {a: res for acts, res in got for a in acts}
    assert set(by_action) == {
        "ecr:BatchCheckLayerAvailability",
        "ecr:BatchGetImage",
        "ecr:GetDownloadUrlForLayer",
        "ecr:GetAuthorizationToken",
        "logs:CreateLogGroup",
        "logs:DescribeLogStreams",
        "logs:CreateLogStream",
        "logs:PutLogEvents",
        "logs:DescribeLogGroups",
        "s3:GetObject",
        "kms:Decrypt",
        "s3vectors:QueryVectors",
        "s3vectors:GetVectors",
        "s3vectors:ListVectors",  # a filter alone (vector_index.filter_search)
    }
    assert by_action["ecr:GetAuthorizationToken"] == ("*",)
    assert by_action["ecr:BatchGetImage"][0].endswith(
        f":repository/cdk-hnb659fds-container-assets-{cfn.TEST_ACCOUNT}-us-east-2"
    )
    assert by_action["logs:PutLogEvents"] == (f"{log}/aws/bedrock-agentcore/runtimes/{RUNTIME_NAME}-*:log-stream:*",)
    assert by_action["logs:CreateLogGroup"] == (f"{log}/aws/bedrock-agentcore/runtimes/{RUNTIME_NAME}-*",)
    # the pinned text-tower files only: no listing, no other shard
    objs = by_action["s3:GetObject"]
    assert all(o.startswith(objects) for o in objs)
    assert sorted(o.split("/" + model_prefix(), 1)[1] for o in objs) == sorted(pins.EMBED_TEXT_FILES)
    assert (
        by_action["s3vectors:QueryVectors"] == by_action["s3vectors:GetVectors"] == by_action["s3vectors:ListVectors"]
        and "searchvectorindexarn" in by_action["s3vectors:QueryVectors"][0].lower()
    )
    kms = next(
        st
        for st in statements
        if "kms:Decrypt" in cfn.as_list(st["Action"])
        and st["Condition"]["StringEquals"]["kms:ViaService"].startswith("s3.")
    )
    # the bucket has an S3 Bucket Key: the encryption context is the bucket ARN (GetObject keeps the object scope)
    assert kms["Condition"]["StringEquals"]["kms:ViaService"] == "s3.us-east-2.amazonaws.com"
    assert (
        cfn.render(kms["Condition"]["StringEquals"]["kms:EncryptionContext:aws:s3:arn"])
        == objs[0].split("/" + model_prefix(), 1)[0]
    )
    trust = asm.resources(STACK)[cfn.role_logical_id(asm.templates[STACK], "SearchRuntimeRole")]
    (st,) = trust["Properties"]["AssumeRolePolicyDocument"]["Statement"]
    assert st["Principal"] == {"Service": "bedrock-agentcore.amazonaws.com"}
    assert st["Condition"]["StringEquals"] == {"aws:SourceAccount": cfn.TEST_ACCOUNT}
    # confused deputy: only this runtime, not any AgentCore resource of the account
    assert cfn.render(st["Condition"]["ArnLike"]["aws:SourceArn"]).endswith(
        f":bedrock-agentcore:us-east-2:{cfn.TEST_ACCOUNT}:runtime/{RUNTIME_NAME}-*"
    )
    assert cfn.managed_policy_arns(asm, STACK, "SearchRuntimeRole") == []


# The runtime's data-plane actions
SESSION_ACTIONS = [
    f"bedrock-agentcore:{a}"
    for a in (
        "InvokeAgentRuntime",
        "InvokeAgentRuntimeForUser",
        "InvokeAgentRuntimeCommand",
        "InvokeAgentRuntimeCommandShell",
        "InvokeAgentRuntimeWithWebSocketStream",
        "InvokeAgentRuntimeWithWebSocketStreamForUser",
        "StopRuntimeSession",
    )
]


def test_no_role_of_the_app_can_invoke_the_runtime(full_asm):
    """Only operators call the runtime (`search query`). Invoke* covers future actions too."""
    for stack, tmpl in full_asm.templates.items():
        for lid, _r, st in cfn.iter_policy_statements(tmpl):
            if not cfn.is_allow(st):
                continue
            assert "NotAction" not in st, (stack, lid)
            hits = [
                a
                for a in cfn.as_list(st.get("Action"))
                if a.lower().startswith("bedrock-agentcore:invoke")
                or any(fnmatch.fnmatchcase(i.lower(), a.lower()) for i in SESSION_ACTIONS)
            ]
            assert not hits, (stack, lid, hits)


def test_nobody_gets_a_command_or_a_shell_in_a_session(asm):
    """The command and shell actions can read the role's credentials from MMDS. InvokeAgentRuntime stays with IAM."""
    (pol,) = asm.resources(STACK, "AWS::BedrockAgentCore::ResourcePolicy").values()
    runtime_lid = next(iter(asm.resources(STACK, "AWS::BedrockAgentCore::Runtime")))
    arn = {"Fn::GetAtt": [runtime_lid, "AgentRuntimeArn"]}
    assert pol["Properties"]["ResourceArn"] == arn
    parts = pol["Properties"]["Policy"]["Fn::Join"][1]
    doc = json.loads("".join(p if isinstance(p, str) else json.dumps("RUNTIME_ARN")[1:-1] for p in parts))
    assert [p for p in parts if not isinstance(p, str)] == [arn]  # the one Resource is this runtime's ARN
    (st,) = doc["Statement"]
    assert (st["Effect"], st["Principal"], st["Resource"]) == ("Deny", "*", "RUNTIME_ARN") and "Condition" not in st
    assert sorted(st["Action"]) == sorted(DENIED_ACTIONS) and {
        "bedrock-agentcore:InvokeAgentRuntimeCommand",
        "bedrock-agentcore:InvokeAgentRuntimeCommandShell",
    } <= set(st["Action"])
    assert not [a for a in st["Action"] if fnmatch.fnmatchcase("bedrock-agentcore:invokeagentruntime", a.lower())]


# --- network: no public path -----------------------------------------------------------------------------------------
def test_no_inbound_path(asm):
    tmpl = asm.templates[STACK]
    sg_lid = next(k for k, r in tmpl["Resources"].items() if r["Type"] == "AWS::EC2::SecurityGroup")
    sg = tmpl["Resources"][sg_lid]["Properties"]
    assert "SecurityGroupIngress" not in sg
    assert [(e["IpProtocol"], e["FromPort"], e["ToPort"]) for e in sg["SecurityGroupEgress"]] == [("tcp", 443, 443)]
    rules = [r["Properties"] for _, _, r in asm.all_resources("AWS::EC2::SecurityGroupIngress")]
    assert not [r for r in rules if cfn.render(r.get("GroupId")) == "${%s.GroupId}" % sg_lid]  # nothing into it
    assert {r["Type"] for r in tmpl["Resources"].values()} <= {
        "AWS::EC2::SecurityGroup",
        "AWS::IAM::Role",
        "AWS::IAM::Policy",
        "AWS::BedrockAgentCore::Runtime",
        "AWS::BedrockAgentCore::ResourcePolicy",
        "AWS::SSM::Parameter",
        "AWS::CDK::Metadata",
        # RuntimeLogs: two Custom::AWS calls own the runtime's log group. Their Lambda (outside the VPC) logs to
        # DeployLogs
        "Custom::AWS",
        "AWS::Lambda::Function",
        "AWS::Logs::LogGroup",
    }


def test_the_image_context_holds_the_runtime_files_only(asm):
    """No weights and nothing else from containers/."""
    (name,) = [
        n for n, a in asm.manifest["artifacts"].items() if a["type"] == "cdk:asset-manifest" and n.startswith(STACK)
    ]
    am = json.loads((asm.outdir / asm.manifest["artifacts"][name]["properties"]["file"]).read_text())
    (img,) = am["dockerImages"].values()
    src = img["source"]
    assert src["platform"] == "linux/arm64" and src["dockerFile"] == "search_runtime/Dockerfile"
    # TAG_EXTENSION: the deployment's tag extension, {} without one
    assert src["dockerBuildArgs"] == {
        "BASE_IMAGE": pins.PYTHON_312_SLIM,
        "BERT_REV": pins.BERT_BASE_UNCASED[1],
        "TAG_EXTENSION": "{}",
    }
    ctx = asm.outdir / src["directory"]
    assert sorted(p.relative_to(ctx).as_posix() for p in ctx.rglob("*") if p.is_file()) == sorted(IMAGE_FILES)
    assert "nvcr.io" not in (ctx / "search_runtime/Dockerfile").read_text(), "no NGC image is built upon"


def test_the_images_clip_index_imports_without_layout_py(tmp_path):
    """load_metadata loads layout.py at its first call. In the image it stops before any read, so no caption reaches an
    index without the caption rule of stacks/layout.py."""
    assert not [f for f in IMAGE_FILES if f.endswith("layout.py")]
    app = tmp_path / "app"
    app.mkdir()
    for f in IMAGE_FILES:
        (app / f.rsplit("/", 1)[1]).write_bytes((ROOT / "containers" / f).read_bytes())
    (app / "tag_extension.json").write_text("{}")  # the Dockerfile's RUN printf of TAG_EXTENSION
    (app / "check.py").write_text(
        "import os, sys\n"
        "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # as server.py does under -I\n"
        "import clip_index, query\n"
        "try:\n"
        "    clip_index.load_metadata(None, 'lake')\n"
        "except ImportError as e:\n"
        "    print('ImportError:', e)\n"
    )
    r = run_python("-I", app / "check.py", capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert r.returncode == 0 and r.stdout.startswith("ImportError: layout.py"), r.stdout + r.stderr


# --- pins ------------------------------------------------------------------------------------------------------------
def test_the_model_files_and_the_lock_are_pinned():
    manifest = pins.cache_manifest()["models"]["cosmos_embed1_448p"]
    assert (manifest["repo_id"], manifest["revision"]) == (pins.EMBED_MODEL_ID, pins.HF_MODELS[pins.EMBED_MODEL_ID])
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in pins.EMBED_TEXT_FILES.values())
    assert "model.safetensors.index.json" in pins.EMBED_TEXT_FILES and "config.json" in pins.EMBED_TEXT_FILES
    assert [n for n in pins.EMBED_TEXT_FILES if n.endswith(".safetensors")] == ["model-00005-of-00005.safetensors"]
    bert = (ROOT / "containers/search_runtime/bert-base-uncased-config.json").read_bytes()
    assert hashlib.sha256(bert).hexdigest() == pins.BERT_BASE_UNCASED[2]
    lock = (ROOT / "containers/search_runtime/requirements.txt").read_text()
    blocks = re.split(r"\n(?=[A-Za-z])", lock.split("\n", 4)[-1].strip())
    reqs = dict(re.match(r"([A-Za-z0-9._-]+)==(\S+) \\", b).groups() for b in blocks)
    assert all(re.search(r"--hash=sha256:[0-9a-f]{64}", b) for b in blocks) and len(reqs) == len(blocks)
    assert not re.search(r"^\s*-(-index-url|-extra-index-url|e |-find-links)", lock, re.M), "PyPI only"
    for pkg in [
        *pins.TORCH_PIP,
        pins.TRANSFORMERS,
        *pins.S3VECTORS_PIP,
        *(p for p in pins.EMBED_PIP if not p.startswith("av==")),
    ]:
        name, version = pkg.split("==")
        assert reqs.get(name) == version, pkg
    assert "safetensors" in reqs and "av" not in reqs


# --- the CPU text tower (cosmos_embed.load_text) with a fake model ----------------------------------------------------
class FT:
    """A fake tensor."""

    def __init__(self, vals, floating=True, device="cpu", meta=False):
        self.vals, self.floating, self.device, self.is_meta, self.as_fp32 = list(vals), floating, device, meta, False

    def is_floating_point(self):
        return self.floating

    def float(self):
        t = FT(self.vals, True, self.device)
        t.as_fp32 = True
        return t

    def to(self, x):
        return FT(self.vals, self.floating, x) if x in ("cpu", "cuda", "meta") else self

    def cpu(self):
        return self

    def numpy(self):
        return np.array(self.vals, dtype=float)


class Part:
    def __init__(self, model, names):
        self.model, self.names = model, names

    def named_parameters(self, prefix):
        for n in self.names:
            yield n, types.SimpleNamespace(is_meta=f"{prefix}.{n}" not in self.model.loaded)


class FakeEmbed1:
    """CosmosEmbed1 with parameters on meta until load_state_dict(assign=True) fills them."""

    def __init__(self, text_names):
        self.loaded, self.calls, self.visual_encoder = {}, [], object()
        self.qformer = types.SimpleNamespace(bert=Part(self, [n for n in text_names if not n.startswith("text_proj")]))
        self.text_proj = Part(self, ["weight", "bias"])

    def load_state_dict(self, state, strict, assign):
        self.calls.append((sorted(state), strict, assign))
        self.loaded.update(state)

    def eval(self):
        return self

    def get_text_embeddings(self, input_ids, attention_mask):
        self.devices = (input_ids.device, attention_mask.device)
        return types.SimpleNamespace(text_proj=FT([3.0, 4.0]))


@pytest.fixture
def embed(monkeypatch):
    """cosmos_embed with fake torch and transformers: the test environment has no torch."""
    seen = {}
    torch = types.ModuleType("torch")
    torch.float32, torch.is_tensor = "float32", (lambda x: isinstance(x, FT))
    torch.set_num_threads = lambda n: seen.setdefault("threads", n)
    torch.no_grad = contextlib.nullcontext
    tf = types.ModuleType("transformers")
    tf.AutoConfig = types.SimpleNamespace(
        from_pretrained=lambda repo, revision, trust_remote_code: seen.setdefault("config", (repo, revision))
    )
    tf.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda repo, revision, trust_remote_code: seen.setdefault(
            "processor",
            lambda text, return_tensors: {"input_ids": FT([101, 7], floating=False), "attention_mask": FT([1.0, 1.0])},
        )
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    ce = load_module("cosmos_embed_under_test", ROOT / "containers/search/cosmos_embed.py")
    return ce, seen


REV = pins.HF_MODELS[pins.EMBED_MODEL_ID]
WEIGHTS = {
    "qformer.bert.embeddings.word_embeddings.weight": [0.5],
    "qformer.bert.embeddings.position_ids": [0],
    "text_proj.weight": [0.1],
    "text_proj.bias": [0.2],
    "vision_proj.weight": [0.3],
    "ln_vision.weight": [0.4],
}


def _weights():
    return {k: FT(v, floating=not k.endswith("position_ids")) for k, v in WEIGHTS.items()}


def test_the_text_tower_loads_fp32_on_cpu_and_embeds_normalised(embed, monkeypatch):
    ce, seen = embed
    assert ce._device == "cuda"  # the GPU runners' path is unchanged until load_text
    assert all(v.device == "cuda" for v in ce.to_model_inputs({"x": FT([1.0])}).values())
    model = FakeEmbed1(["embeddings.word_embeddings.weight", "embeddings.position_ids"])
    monkeypatch.setattr(ce, "_build_empty", lambda config, revision: seen.setdefault("code", revision) and model)
    ce.load_text(pins.EMBED_MODEL_ID, REV, _weights())
    assert seen["config"] == (pins.EMBED_MODEL_ID, REV) and seen["code"] == REV  # config and remote code at the pin
    ((keys, strict, assign),) = model.calls
    assert keys == sorted(k for k in WEIGHTS if k.startswith(("qformer.bert.", "text_proj.")))  # no visual weights
    assert (strict, assign) == (False, True)
    assert all(model.loaded[k].as_fp32 for k in keys if not k.endswith("position_ids"))
    assert not model.loaded["qformer.bert.embeddings.position_ids"].floating  # integer buffers stay integers
    assert not hasattr(model, "visual_encoder") and seen["threads"] == 2 and ce._dtype == "float32"
    v = ce.embed_text("rainy night pedestrian")
    assert model.devices == ("cpu", "cpu") and np.allclose(v, [0.6, 0.8]) and abs(np.linalg.norm(v) - 1) < 1e-6


def test_a_missing_text_weight_stops_the_load(embed, monkeypatch):
    ce, _ = embed
    model = FakeEmbed1(["embeddings.word_embeddings.weight", "embeddings.LayerNorm.weight"])  # not in the shard
    monkeypatch.setattr(ce, "_build_empty", lambda config, revision: model)
    with pytest.raises(RuntimeError, match="text tower weights missing"):
        ce.load_text(pins.EMBED_MODEL_ID, REV, _weights())
    with pytest.raises(ValueError, match="40-hex"):
        ce.load_text(pins.EMBED_MODEL_ID, "main", _weights())
    assert ce._model is None


# --- the AgentCore HTTP server (containers/search_runtime/server.py) -------------------------------------------------
@pytest.fixture
def server(monkeypatch, tmp_path):
    for m in ("server", "query", "clip_index", "vector_index", "cosmos_embed"):
        monkeypatch.delitem(sys.modules, m, raising=False)
    srv = importlib.import_module("server")
    yield srv
    for m in ("server", "query", "clip_index", "vector_index", "cosmos_embed"):
        sys.modules.pop(m, None)


class FakeS3:
    def __init__(self, objects):
        self.objects, self.keys = objects, []

    def get_object(self, Bucket, Key):
        self.keys.append(Key)
        if Key not in self.objects:
            raise LookupError("NoSuchKey")
        return {"Body": io.BytesIO(self.objects[Key])}


INDEX_JSON = json.dumps(
    {
        "weight_map": {
            "qformer.bert.a": "model-00005-of-00005.safetensors",
            "text_proj.weight": "model-00005-of-00005.safetensors",
            "visual_encoder.b": "model-00001-of-00005.safetensors",
        }
    }
).encode()
FILES = {"config.json": b"{}", "model.safetensors.index.json": INDEX_JSON, "model-00005-of-00005.safetensors": b"shard"}
PREFIX = "cache/hf/hub/models--nvidia--Cosmos-Embed1-448p/snapshots/rev/"


def _env(tmp_path, files=None):
    pinned = {n: hashlib.sha256(b).hexdigest() for n, b in FILES.items()} if files is None else files
    return {
        "MODEL_FILES": json.dumps(pinned),
        "MODEL_BUCKET": "gpu",
        "MODEL_PREFIX": PREFIX,
        "MODEL_REGION": "us-east-2",
        "EMBED_MODEL_ID": pins.EMBED_MODEL_ID,
        "EMBED_MODEL_REVISION": REV,
        "BERT_REV": pins.BERT_BASE_UNCASED[1],
        "HF_HOME": str(tmp_path / "hf"),
    }


def test_the_model_loads_only_the_pinned_files_after_their_hash_check(server, monkeypatch, tmp_path):
    """The checked files land in the offline Hugging Face cache, with the bundled bert-base-uncased config, before the
    text tower loads."""
    s3 = FakeS3({PREFIX + n: b for n, b in FILES.items()})
    loaded = []
    monkeypatch.setattr(server, "_tensors", lambda data: {"qformer.bert.a": data, "text_proj.weight": data})
    monkeypatch.setattr(server.cosmos_embed, "load_text", lambda m, r, w: loaded.append((m, r, sorted(w))))
    monkeypatch.setattr(server.cosmos_embed, "embed_text", lambda t: loaded.append(("warm-up", t)))
    server.load_model(_env(tmp_path), s3)
    assert sorted(s3.keys) == sorted(PREFIX + n for n in FILES)
    assert loaded[0] == (pins.EMBED_MODEL_ID, REV, ["qformer.bert.a", "text_proj.weight"]) and loaded[1][0] == "warm-up"
    hub = tmp_path / "hf/hub"
    snap = hub / "models--nvidia--Cosmos-Embed1-448p/snapshots" / REV
    assert sorted(p.name for p in snap.iterdir()) == ["config.json", "model.safetensors.index.json"]  # shard in memory
    bert = hub / "models--bert-base-uncased"
    assert (bert / "refs/main").read_text() == pins.BERT_BASE_UNCASED[1]
    cfg = (bert / "snapshots" / pins.BERT_BASE_UNCASED[1] / "config.json").read_bytes()
    assert hashlib.sha256(cfg).hexdigest() == pins.BERT_BASE_UNCASED[2]


@pytest.mark.parametrize("change", ["hash", "missing", "shard", "name", "revision"])
def test_a_changed_or_missing_file_stops_the_start(server, monkeypatch, change, tmp_path):
    """main() exits before any listener exists."""
    objects = {PREFIX + n: b for n, b in FILES.items()}
    env = _env(tmp_path)
    pinned = json.loads(env["MODEL_FILES"])
    if change == "hash":
        objects[PREFIX + "config.json"] = b'{"changed": true}'
    elif change == "missing":
        del objects[PREFIX + "config.json"]
    elif change == "shard":
        del pinned["model-00005-of-00005.safetensors"]
    elif change == "name":
        pinned["../escape.py"] = "0" * 64
    else:
        env["EMBED_MODEL_REVISION"] = "main"
    env["MODEL_FILES"] = json.dumps(pinned)
    monkeypatch.setattr(server.cosmos_embed, "load_text", lambda *a: pytest.fail("loaded a changed model"))
    with pytest.raises(server.LoadError):
        server.load_model(env, FakeS3(objects))
    boto3 = types.ModuleType("boto3")
    boto3.client = lambda *a, **k: FakeS3(objects)
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setattr(server, "serve", lambda *a: pytest.fail("listening without a model"))
    assert server.main([], env) == 2


class FakeIndex:
    """An s3vectors client with QueryVectors and GetVectors only. Any other call is an AttributeError."""

    indexes: list = []  # class-wide: each request makes a new client

    def __init__(self, calls, fail=None):
        self._calls, self._fail = calls, fail

    def query_vectors(self, **kw):
        self._calls.append(("query", "keyword" if "queryTexts" in kw else "vector"))
        self.indexes.append(kw["indexName"])
        if self._fail:
            raise self._fail
        hit = "clips/source=own/drive_id=drv2/window=4s/clip=000001/c7.mp4"
        return {
            "vectors": [
                {
                    "key": hit,
                    "distance": 0.2,
                    "metadata": {"clip_s3": f"s3://lake/{hit}"},
                    "scores": {"bm25Scores": [{"metadataKey": "caption", "score": 1.4}]},
                }
            ]
        }

    def get_vectors(self, keys, **kw):
        self._calls.append(("get", len(keys)))
        return {"vectors": [{"key": k, "data": {"float32": [0.1, 0.2]}} for k in keys]}


ENV = {"DATA_LAKE_BUCKET": "lake", "VECTOR_BUCKET": "vb"}


def test_main_loads_then_listens_on_loopback_and_builds_a_client_per_request(server, monkeypatch, capsys):
    calls, order, sessions = [], [], []
    boto3 = types.ModuleType("boto3")
    boto3.Session = lambda region_name=None: (
        sessions.append(region_name)
        or types.SimpleNamespace(client=lambda name: FakeIndex(calls) if name == "s3vectors" else pytest.fail(name))
    )
    boto3.client = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setattr(server, "load_model", lambda env, s3: order.append("load"))
    captured = {}

    def serve(app, host, port):
        order.append("serve")
        captured.update(app=app, host=host, port=port)
        return types.SimpleNamespace(serve_forever=lambda: None)

    monkeypatch.setattr(server, "serve", serve)
    env = {"MODEL_REGION": "us-east-2", "VECTOR_REGION": "us-east-2", **ENV}
    assert server.main([], env) == 0
    assert order == ["load", "serve"] and (captured["host"], captured["port"]) == ("127.0.0.1", 8080)
    app = captured["app"]
    for _ in range(2):
        out = app.invoke(json.dumps({"query": "a secret phrase", "mode": "keyword", "k": 3}).encode())
        assert out["hits"][0]["clip_s3"].endswith("clip=000001/c7.mp4") and out["sync"] is None
    # credentials captured in a V2 snapshot expire: a fresh session per request
    assert sessions == ["us-east-2"] * 2
    assert calls == [("query", "keyword")] * 2  # no write, list or index change
    out = app.invoke(
        json.dumps({"example": "clips/source=own/drive_id=drv1/window=4s/clip=000003/front.mp4", "k": 2}).encode()
    )
    assert "error" not in out and calls[-2:] == [("get", 1), ("query", "vector")]
    logs = capsys.readouterr().out
    assert (
        "a secret phrase" not in logs
        and "clips/source=own/drive_id=drv1/window=4s/clip=000003/front.mp4" not in logs
        and "s3://lake" not in logs
    )
    assert '"event": "invocation"' in logs and '"mode": "keyword"' in logs


@pytest.mark.parametrize(
    "request_body,needle",
    [
        ({"query": "x", "k": 101}, "k must be 1-100"),
        ({"query": "x", "filter": "tag_weather=sunny"}, "tag_weather"),
        (
            {"example": "clips/source=own/drive_id=drv1/window=4s/clip=000003/front.mp4", "mode": "hybrid"},
            "vector only",
        ),
        ({"example": "clips/../raw/x.mp4"}, "example must be"),
        ({"query": "x", "example": "clips/d/c/x.mp4"}, "exactly one"),
        ({"k": 3}, "give a query, an example or a filter"),
        ({"query": "x" * 1001}, "at most 1000"),
        ({"query": "x", "same_drive": True}, "same_drive"),
        ({"query": "x", "other": 1}, "unknown field"),
        ({"query": "x", "index": "other"}, "index 'other'"),
        ([1], "JSON object"),
    ],
)
def test_bad_requests_are_refused_before_any_search(server, request_body, needle):
    app = server.App(ENV, lambda: pytest.fail("searched"), lambda t: pytest.fail("embedded"))
    out = app.invoke(json.dumps(request_body).encode())
    assert out["error"] == "bad_request" and needle in out["message"], out


def test_the_runtime_searches_its_live_index_or_a_declared_label_of_its_contract(server, monkeypatch):
    """An undeclared label and an index of another contract are refused before any search."""
    import index_version

    rev = pins.HF_MODELS[pins.EMBED_MODEL_ID]
    live = index_version.index_name(pins.EMBED_MODEL_ID, rev)
    env = {
        **ENV,
        "EMBED_MODEL_ID": pins.EMBED_MODEL_ID,
        "EMBED_MODEL_REVISION": rev,
        "VECTOR_INDEXES": f"{live} {live}-b",
    }
    calls, FakeIndex.indexes = [], []
    app = server.App(env, lambda: FakeIndex(calls), lambda t: [1.0, 0.0])
    assert app.invoke(json.dumps({"query": "rain", "mode": "keyword"}).encode())["index"] == live
    assert (
        app.invoke(json.dumps({"query": "rain", "mode": "keyword", "index": f"{live}-b"}).encode())["index"]
        == f"{live}-b"
    )
    assert FakeIndex.indexes == [live, f"{live}-b"]
    other = index_version.index_name(pins.EMBED_MODEL_ID, "f" * 40)
    for index, needle in ((f"{live}-c", "index_versions"), (other, "another")):
        out = app.invoke(json.dumps({"query": "rain", "index": index}).encode())
        assert out["error"] == "bad_request" and (needle in out["message"] or "contract" in out["message"]), out
    assert FakeIndex.indexes == [live, f"{live}-b"]


def test_the_embed_machine_gives_the_index_label_to_the_embed_job(asm):
    """INDEX_VERSION is "" (the live index) when the input has none."""
    asl = cfn.state_machines(asm, "PhysicalAiAutoSearch")["pai-auto-embed"]["asl"]
    states = dict(cfn.iter_states(asl))
    for sid in ("EmbedSpot", "EmbedOnDemand"):
        env = {e["Name"]: e["Value.$"] for e in states[sid]["Parameters"]["ContainerOverrides"]["Environment"]}
        assert env == {"RUN_ID": "$.args.run_id", "INDEX_VERSION": "$.args.index_version"}, sid
    assert states["EmbedDefaults"]["Result"]["index_version"] == ""


def test_index_refusals_become_contract_codes(server):
    class Refused(Exception):
        def __init__(self, code):
            self.response = {"Error": {"Code": code}}

    for exc, code in (
        (Refused("AccessDeniedException"), "denied"),
        (Refused("NotFoundException"), "index_missing"),
        (Refused("ValidationException"), "rejected"),
        (ValueError("x"), "internal"),
    ):
        app = server.App(ENV, lambda e=exc: FakeIndex([], fail=e), lambda t: [1.0, 0.0])
        assert app.invoke(b'{"query": "rain", "mode": "vector"}')["error"] == code


def test_ping_and_invocations_over_http(server):
    """Errors answer with HTTP 200, which AgentCore passes to the caller."""
    app = server.App(ENV, lambda: FakeIndex([]), lambda t: [1.0, 0.0])
    srv = server.serve(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        host, port = srv.server_address
        assert host == "127.0.0.1"
        base, opener = f"http://{host}:{port}", urllib.request.OpenerDirector()  # plain HTTP only, no proxy
        for handler in (
            urllib.request.HTTPHandler(),
            urllib.request.HTTPDefaultErrorHandler(),
            urllib.request.HTTPErrorProcessor(),
        ):
            opener.add_handler(handler)
        with opener.open(f"{base}/ping", timeout=5) as r:
            assert (r.status, json.load(r)) == (200, {"status": "Healthy"})
        for body, check in (
            (b'{"query": "rain", "k": 2}', lambda o: o["mode"] == "hybrid" and o["hits"]),
            (b'{"query": "rain", "k": 0}', lambda o: o["error"] == "bad_request"),
        ):
            req = urllib.request.Request(f"{base}/invocations", data=body, headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=5) as r:
                assert r.status == 200 and check(json.load(r))
        conn = http.client.HTTPConnection(host, port, timeout=5)  # a chunked body, as a proxy may send it
        conn.request(
            "POST",
            "/invocations",
            body=iter([b'{"query": "rain",', b' "k": 1}']),
            encode_chunked=True,
            headers={"Content-Type": "application/json", "Transfer-Encoding": "chunked"},
        )
        out = json.load(conn.getresponse())
        conn.close()
        assert out["k"] == 1 and out["hits"], out
        # a chunk size that is not hex digits (-1 would read to the end of the connection, past the 64 KiB limit)
        for size in (b"-1", b"0x10", b"zz"):
            conn = http.client.HTTPConnection(host, port, timeout=5)
            conn.putrequest("POST", "/invocations")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.endheaders()
            conn.send(size + b"\r\n" + b'{"query": "rain"}')  # the connection stays open
            out = json.load(conn.getresponse())
            conn.close()
            assert out["error"] == "bad_request", (size, out)
        with pytest.raises(urllib.error.HTTPError) as e:
            opener.open(f"{base}/other", timeout=5)
        assert e.value.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


# --- `search query` with the runtime (bin/search.sh query against a fake aws) -------------------------------------------
# The runtime ARN answers only with $RT=1, else $SSM_ERROR or ParameterNotFound
_RUNTIME_AWS = """echo "$*" >> "$HOME/aws.log"
case "$*" in
  *"ssm get-parameter"*datalake/bucket*) echo lake ;;
  *"ssm get-parameter"*search-runtime/runtime-arn*)
    [ "${RT:-0}" = 1 ] && echo "$FAKE_RT_ARN" && exit 0
    [ -n "${SSM_ERROR:-}" ] && { echo "An error occurred ($SSM_ERROR) when calling the GetParameter operation" >&2
                                 exit 254; }
    echo "An error occurred (ParameterNotFound) when calling the GetParameter operation" >&2; exit 254 ;;
  *"s3api head-object --bucket lake --key clips/source=own/drive_id=drv1/window=4s/clip=000003/front.mp4"*) echo '{}' ;;
  "bedrock-agentcore invoke-agent-runtime "*)
    for a in "$@"; do case "$a" in fileb://*) cp "${a#fileb://}" "$HOME/payload.json" ;; esac; done
    cp "$HOME/answer.json" "${@: -1}"; echo 200 ;;
  "s3 cp "*" s3://lake/runs/stage=search-query/"*) cp "$3" "$HOME/saved.json" ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""
ANSWER = {
    "query": "rain",
    "example": None,
    "excluded_drive": None,
    "same_drive": False,
    "k": 3,
    "mode": "hybrid",
    "filter": "",
    "index": "clips-cosmos-embed1",
    "sync": None,
    "elapsed_s": 0.4,
    "attribution": "Built on NVIDIA Cosmos",
    "hits": [{"id": "clips/d2/cam/a.mp4", "clip_s3": "s3://lake/clips/d2/cam/a.mp4", "score": 0.8}],
}
# The CLI's Python for bin/search.sh: run_catalog.py calls log into $HOME/aws.log in order, the rest run for real
RUN = layout.new_run_id(ms=1_800_000_000_000, rnd=11)
# the only folder that the search writes
QDIR = layout.run_prefix("search-query", RUN, "datalake")
_PYTHON = r"""
import os, sys
a = sys.argv[1:]
if a[1:2] and a[1].endswith("run_catalog.py") and a[2:3] in (["allocate"], ["claim"], ["finish"]):
    with open(os.path.join(os.environ["HOME"], "aws.log"), "a") as f:
        f.write("run_catalog.py " + " ".join(a[2:]) + "\n")
    if a[2] == "claim" and os.environ.get("FAKE_NO_CLAIM"):
        sys.exit(1)
    print({"allocate": os.environ["FAKE_RUN_ID"], "claim": "1", "finish": ""}[a[2]])
    sys.exit(0)
os.execv(sys.executable, [sys.executable, *a])
"""


def _python(tmp_path) -> dict:
    """PYTHON and FAKE_RUN_ID for bin/search.sh: no test reaches boto3 or AWS."""
    return {
        "PYTHON": str(write_exe(tmp_path / "bin", "python", _PYTHON, shebang=f"#!{sys.executable}\n")),
        "FAKE_RUN_ID": RUN,
    }


def _search(tmp_path, answer=ANSWER, **make_vars):
    tmp_path.mkdir(parents=True, exist_ok=True)
    env = fake_aws_env(tmp_path, _RUNTIME_AWS)
    (tmp_path / "answer.json").write_text(json.dumps(answer))
    (tmp_path / "aws.log").write_text("")
    r = subprocess.run(
        ["bash", str(ROOT / "bin/search.sh"), "query"],
        env={**env, **_python(tmp_path), "FAKE_RT_ARN": ARN, **make_vars},
        capture_output=True,
        text=True,
        timeout=60,
    )
    return r, (tmp_path / "aws.log").read_text()


def test_search_query_calls_the_runtime_with_sigv4_and_saves_the_result(tmp_path):
    r, calls = _search(tmp_path, RT="1", QUERY="rain", K="3", RUN_TAG="bench-a")
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("search (runtime): ")
    (call,) = [c for c in calls.splitlines() if c.startswith("bedrock-agentcore invoke-agent-runtime")]
    assert f"--agent-runtime-arn {ARN} --qualifier DEFAULT " in call
    sid = re.search(r"--runtime-session-id (\S+)", call).group(1)
    assert len(sid) >= 33 and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", sid)
    assert json.loads((tmp_path / "payload.json").read_text()) == {
        "k": 3,
        "mode": "hybrid",
        "filter": "",
        "query": "rain",
    }
    # the run ID is allocated before the call, and both declared lines come after the write of result.json
    (alloc,) = [c for c in calls.splitlines() if c.startswith("run_catalog.py allocate")]
    assert "--bucket lake --lake-region us-east-2 --region us-east-2 --job search-query --wait-min 5 " in alloc
    assert "--command search query --backend runtime --require-register --label bench-a" in alloc
    assert calls.index("run_catalog.py allocate") < calls.index("bedrock-agentcore invoke-agent-runtime")
    # the search is its own attempt
    (claim,) = [c for c in calls.splitlines() if c.startswith("run_catalog.py claim")]
    assert f"--stage search-query --run-id {RUN} --bucket lake " in claim and "--compute none" in claim
    assert calls.index("run_catalog.py claim") < calls.index("bedrock-agentcore invoke-agent-runtime")
    (end,) = [c for c in calls.splitlines() if c.startswith("run_catalog.py finish")]
    assert f"--attempt 1 --exit-code 0 --evidence s3://lake/{QDIR}result.json" in end
    assert calls.index(f"s3://lake/{QDIR}result.json --content-type") < calls.index("run_catalog.py finish")
    out = r.stdout.splitlines()
    i = out.index(f"RUN_ID={RUN}")
    assert out[i + 1] == f"RUN_URI=s3://lake/{QDIR}"
    assert f"s3://lake/{QDIR}result.json" in calls
    saved = json.loads((tmp_path / "saved.json").read_text())
    assert saved == {**ANSWER, "run_id": RUN, "backend": "runtime"}
    assert "run-instances" not in calls and "s3://lake/clips/d2/cam/a.mp4" in r.stdout
    # the register reads the example clip as an input
    r, calls = _search(
        tmp_path / "ex",
        RT="1",
        QUERY_CLIP="s3://lake/clips/source=own/drive_id=drv1/window=4s/clip=000003/front.mp4",
        SAME_DRIVE="1",
    )
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path / "ex/payload.json").read_text()) == {
        "k": 10,
        "mode": "vector",
        "filter": "",
        "example": "clips/source=own/drive_id=drv1/window=4s/clip=000003/front.mp4",
        "same_drive": True,
    }
    assert (
        "--param QUERY_CLIP=clips/source=own/drive_id=drv1/window=4s/clip=000003/front.mp4" in calls
        and "--label" not in calls
    )
    # a filter alone goes to the same runtime
    r, calls = _search(tmp_path / "flt", RT="1", FILTER="camera=front")
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path / "flt/payload.json").read_text()) == {
        "k": 10,
        "mode": "filter",
        "filter": "camera=front",
    }
    # no claim of the status record: no call
    r, calls = _search(tmp_path / "noclaim", RT="1", QUERY="rain", FAKE_NO_CLAIM="1")
    assert r.returncode == 1 and "holds no claim of its status record" in r.stderr, r.stderr
    assert "invoke-agent-runtime" not in calls and "RUN_ID=" not in r.stdout


def test_dry_run_and_the_instance_path_never_call_the_runtime(tmp_path):
    r, calls = _search(tmp_path, RT="1", QUERY="rain", DRY_RUN="1")
    assert r.returncode == 0 and "[dry-run] aws bedrock-agentcore invoke-agent-runtime" in r.stdout, r.stderr
    assert "invoke-agent-runtime" not in calls and "s3 cp" not in calls and "run_catalog.py" not in calls
    assert not [ln for ln in r.stdout.splitlines() if ln.startswith("RUN_ID=")] and "RUN_ID=<run-id>" in r.stdout
    # the instance path: the fake aws stops it at the launch template
    for i, extra in enumerate(({"RT": "1", "RUNTIME": "0"}, {"RT": "1", "SYNC": "1"}, {})):
        r, calls = _search(tmp_path / str(i), QUERY="rain", **extra)
        assert "invoke-agent-runtime" not in calls, extra
        assert "PhysicalAiAutoSearch not deployed" in r.stderr or "embed-launch-template-id" in calls, (extra, r.stderr)
    r, calls = _search(tmp_path / "need", QUERY="rain", RUNTIME="1")
    assert r.returncode == 1 and f"{CLI} infra deploy PhysicalAiAutoSearchRuntime" in r.stderr
    r, _ = _search(tmp_path / "both", QUERY="rain", RUNTIME="1", SYNC="1", RT="1")
    assert r.returncode == 1 and "drop RUNTIME=1" in r.stderr


def test_the_filter_check_plans_with_a_python3_of_3_9(tmp_path):
    """macOS puts a python3 of 3.9 first on the PATH. The FILTER check runs with PYTHON, the other inline checks of
    bin/search.sh with that python3."""
    found = shutil.which("uv") and subprocess.run(
        ["uv", "python", "find", "--no-project", "3.9"], capture_output=True, text=True, timeout=30
    )
    if not found or found.returncode:
        pytest.skip("no Python 3.9 installed (uv python find 3.9)")
    (tmp_path / "py39").mkdir()
    write_exe(tmp_path / "py39", "python3", f'exec {shlex.quote(found.stdout.strip())} "$@"\n')
    ext = tmp_path / "tags.extension.yaml"
    ext.write_text("fields:\n  x_forklift: {kind: bool, description: a forklift is visible}\n")
    settings = json.dumps({"searchTagsExtension": str(ext)})
    for name, flt in (("good", "camera=front,rig=r1-r01,weather=rain,x_forklift=true"), ("bad", "camera=Bad")):
        path = f"{tmp_path / 'py39'}:{tmp_path / name / 'bin'}:{os.environ['PATH']}"
        r, _ = _search(
            tmp_path / name, RT="1", QUERY="rain", DRY_RUN="1", FILTER=flt, PATH=path, PAI_CONTEXT_JSON=settings
        )
        assert "Traceback" not in r.stderr, r.stderr
        if name == "good":
            assert r.returncode == 0 and f'"filter": "{flt}"' in r.stdout, r.stderr
        else:
            assert r.returncode == 1 and "ERROR: FILTER: camera: 'Bad' is not a camera name" in r.stderr, r.stderr


# The instance path's fake aws. run-instances without --dry-run launches only with $LAUNCH=1. $FAKE_INDEX: old (no
# index), none (the CLI prints None for no match) or fail, else an embed of $FAKE_LIVE_INDEX
_INSTANCE_AWS = r"""echo "$*" >> "$HOME/aws.log"
case "$*" in
  *"ssm get-parameter"*datalake/bucket*) echo lake ;;
  *"ssm get-parameter"*search/embed-launch-template-id*) echo lt-0search ;;
  *"ssm get-parameter"*ingest/vpc-id*) echo vpc-0lake ;;
  *"ssm get-parameter"*) echo "An error occurred (ParameterNotFound) when calling the GetParameter operation" >&2; exit 254 ;;
  *"s3api head-object --bucket lake --key pipeline/search/run_query.sh"*) echo '{}' ;;
  "s3 cp s3://lake/pipeline/search/pins.env -") [ -f "$FAKE_PINS_ENV" ] && cat "$FAKE_PINS_ENV" ;;
  "s3api list-objects-v2 --bucket lake --prefix runs/stage=search/ "*)
    case "${FAKE_INDEX:-}" in none) echo None ;; fail) echo "An error occurred (AccessDenied)" >&2; exit 254 ;;
                         *) echo runs/stage=search/dt=2027-01-15/run_id=01mcc5rm000000000000000006/search_result.json ;; esac ;;
  "s3api get-object --bucket lake --key runs/stage=search/dt=2027-01-15/run_id=01mcc5rm000000000000000006/search_result.json "*)
    case "${FAKE_INDEX:-}" in old) echo '{"query": "q", "hits": []}' ;; *) printf '{"index": "%s"}\n' "$FAKE_LIVE_INDEX" ;; esac \
      > "${@: -1}" ;;
  *"ec2 describe-subnets"*) printf 'subnet-0a\tus-east-2a\n' ;;
  *"ec2 describe-instance-type-offerings"*) printf 'g6.2xlarge\tus-east-2a\n' ;;
  *"ec2 describe-launch-templates"*) ;;
  *"ec2 run-instances"*)
    for a in "$@"; do case "$a" in file://*) cp "${a#file://}" "$HOME/user-data.sh" ;; esac; done
    case "$*" in *--dry-run*)
      echo "An error occurred (DryRunOperation) when calling the RunInstances operation: Request would have succeeded" >&2
      exit 254 ;; esac
    [ "${LAUNCH:-0}" = 1 ] || { echo "unexpected: $*" >&2; exit 1; }
    echo i-0123456789abcdef0 ;;
  *"ec2 describe-instances --instance-ids i-0123456789abcdef0 "*) echo terminated ;;
  "s3 cp s3://lake/runs/stage=search-query/"*"/query.log "*) echo "[PHASE +1s] fetch search code" > "$4" ;;
  "s3 cp s3://lake/runs/stage=search-query/"*"/result.json "*) cp "$HOME/result.json" "$4" ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""


def _instance_env(tmp_path):
    """fake_aws_env with _INSTANCE_AWS and the checkout's pins.env deployed."""
    return {
        **fake_aws_env(tmp_path, _INSTANCE_AWS),
        **_python(tmp_path),
        "FAKE_PINS_ENV": str(write_pins_env(tmp_path / "pins.env")),
        "FAKE_LIVE_INDEX": load_module("search_index_live", ROOT / "bin/lib/search_index.py").live(),
    }


def test_the_instance_path_s_dry_run_launches_nothing_and_warns_that_it_bills(tmp_path):
    """An explicit RUNTIME=0 gets a short note instead of the warning."""
    env = _instance_env(tmp_path)

    def plan(**extra):
        return subprocess.run(
            ["bash", str(ROOT / "bin/search.sh"), "query"],
            env={**env, "QUERY": "rain", "DRY_RUN": "1", **extra},
            capture_output=True,
            text=True,
            timeout=60,
        )

    r = plan()
    calls = (tmp_path / "aws.log").read_text().splitlines()
    assert r.returncode == 0 and r.stdout.startswith("search (instance): "), r.stderr
    assert "DRY_RUN ok: request would have succeeded" in r.stdout
    launches = [c for c in calls if "run-instances" in c]
    assert launches and all("--dry-run" in c for c in launches)
    assert not [ln for ln in r.stdout.splitlines() if ln.startswith("RUN_ID=")]
    # the one s3 cp reads the deployed pins.env
    assert [c for c in calls if c.startswith(("s3 cp", "bedrock-agentcore"))] == [
        "s3 cp s3://lake/pipeline/search/pins.env -"
    ]
    # no register record: the user data holds a preview run ID
    preview = re.search(r"^run ID: (\S+) \(a preview without a register record", r.stdout, re.M).group(1)
    assert layout.RUN_ID_RE.fullmatch(preview) and f"RID={preview}\n" in (tmp_path / "user-data.sh").read_text()
    assert not [c for c in calls if c.startswith("run_catalog.py")]
    assert "WARNING: the search runtime (PhysicalAiAutoSearchRuntime" in r.stderr and "billed, minutes" in r.stderr
    assert f"{CLI} infra deploy PhysicalAiAutoSearchRuntime" in r.stderr and "note:" not in r.stderr
    r = plan(RUNTIME="0")
    assert r.returncode == 0 and "WARNING" not in r.stderr, r.stderr
    assert (
        "note: RUNTIME=0 runs this search on a GPU search instance (billed, minutes; Spot, then On-Demand)" in r.stderr
    )


def test_the_instance_path_launches_with_the_run_id_that_it_allocates(tmp_path):
    """A user data that cannot download run_query.sh writes its log and stops the instance."""
    env = _instance_env(tmp_path)
    write_exe(tmp_path / "bin", "sleep", "exit 0\n")
    (tmp_path / "result.json").write_text(json.dumps(ANSWER))
    r = subprocess.run(
        ["bash", str(ROOT / "bin/search.sh"), "query"],
        env={**env, "QUERY": "rain", "RUN_TAG": "bench-a", "LAUNCH": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    calls = (tmp_path / "aws.log").read_text()
    assert r.returncode == 0, r.stdout + r.stderr
    (alloc,) = [c for c in calls.splitlines() if c.startswith("run_catalog.py allocate")]
    assert "--bucket lake --lake-region us-east-2 --region us-east-2 --job search-query --wait-min 100 " in alloc
    assert alloc.endswith("--backend ec2 --require-register --label bench-a")
    (launch,) = [c for c in calls.splitlines() if c.startswith("ec2 run-instances")]
    assert calls.index("run_catalog.py allocate") < calls.index("ec2 run-instances")
    assert f"{{Key=RunId,Value={RUN}}},{{Key=RunLabel,Value=bench-a}}" in launch
    ud = (tmp_path / "user-data.sh").read_text()
    assert f"RID={RUN}\n" in ud and f"RD={QDIR}\n" in ud
    # run_query.sh stops without RUN_ID: it gets the allocated ID, never one of the instance
    assert re.search(r'\bRUN_ID="?\$\{?RID\b', ud) and "IID" not in ud, "run_query.sh gets RUN_ID from RID"
    out = r.stdout.splitlines()
    i = out.index(f"RUN_ID={RUN}")
    assert out[i - 1].startswith("launched i-0123456789abcdef0 ") and out[i + 1] == f"RUN_URI=s3://lake/{QDIR}"
    log = runs.log_key_of("lake", "search-query", RUN)  # the log that `pai runs logs` and the UI open
    assert f"s3 cp s3://lake/{log} " in calls
    assert f"s3 cp s3://lake/{QDIR}result.json " in calls and f"--search-run {RUN} " in r.stdout
    # guard first, the log line, then a stop
    for name, body in (("shutdown", 'echo "shutdown $*" >> "$HOME/aws.log"\n'), ("curl", "echo x\n"), ("lsblk", "")):
        write_exe(tmp_path / "bin", name, body)
    (tmp_path / "aws.log").write_text("")
    boot = subprocess.run(["bash", str(tmp_path / "user-data.sh")], env=env, capture_output=True, text=True, timeout=30)
    lines = (tmp_path / "aws.log").read_text().splitlines()
    assert boot.returncode == 1 and f"s3 cp - s3://lake/{log}" in lines, lines
    assert lines[0].startswith("shutdown -h +") and lines[-1] == "shutdown -h +1", lines


@pytest.mark.parametrize(
    "extra,said",
    [
        ({"FAKE_INDEX": "none"}, "no search embed has built the index clips-cosmos-embed1-"),
        ({"FAKE_INDEX": "old"}, f"in this deployment: run {CLI} search embed first"),
        ({"FAKE_INDEX": "none", "INDEX": "clips-cosmos-embed1-" + "0" * 12 + "-b"}, "search embed --index-version"),
        ({"FAKE_INDEX": "fail"}, "cannot tell whether a search embed has built the live index"),
    ],
)
def test_no_search_instance_is_launched_without_the_live_index(tmp_path, extra, said):
    """It stops before a billed launch, also when the list fails."""
    env = _instance_env(tmp_path)
    r = subprocess.run(
        ["bash", str(ROOT / "bin/search.sh"), "query"],
        env={**env, "QUERY": "rain", **extra},
        capture_output=True,
        text=True,
        timeout=60,
    )
    calls = (tmp_path / "aws.log").read_text()
    assert r.returncode == 1 and said in r.stderr and "nothing was started" in r.stderr, r.stderr
    assert "s3api list-objects-v2 --bucket lake --prefix runs/stage=search/ " in calls
    assert "run-instances" not in calls and "RUN_ID=" not in r.stdout


def test_no_search_instance_is_launched_with_other_pins_than_the_checkout(tmp_path):
    """run_query.sh reads the deployed pipeline/search/pins.env. Another PIN_SOURCE_SHA256, or none, stops the
    launch."""
    env = _instance_env(tmp_path)
    other = tmp_path / "other.env"
    other.write_text(pins_env_text().replace(pins.source_sha256(), "0" * 64))
    for pins_file, what in ((other, "holds other pins"), (tmp_path / "none", "is missing")):
        r = subprocess.run(
            ["bash", str(ROOT / "bin/search.sh"), "query"],
            env={**env, "QUERY": "rain", "DRY_RUN": "1", "FAKE_PINS_ENV": str(pins_file)},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 1, r.stdout + r.stderr
        assert f"run `{CLI} infra deploy PhysicalAiAutoSearch` (s3://lake/pipeline/search/pins.env {what};" in r.stderr
        assert "run-instances" not in (tmp_path / "aws.log").read_text()


def test_an_unreadable_contract_stops_instead_of_launching_an_instance(tmp_path):
    """Only a ParameterNotFound means "no runtime"."""
    r, calls = _search(tmp_path, QUERY="rain", SSM_ERROR="AccessDeniedException")
    assert r.returncode == 1 and "nothing was started" in r.stderr and "AccessDeniedException" in r.stderr, r.stderr
    assert "embed-launch-template-id" not in calls and "invoke-agent-runtime" not in calls


def test_a_refused_runtime_stops_with_the_deploy_command(tmp_path):
    r, calls = _search(
        tmp_path, {"error": "denied", "message": "S3 Vectors refused the runtime role"}, RT="1", QUERY="rain"
    )
    assert r.returncode == 1 and f"{CLI} infra deploy PhysicalAiAutoSearch PhysicalAiAutoSearchRuntime" in r.stderr, (
        r.stderr
    )
    assert not [ln for ln in r.stdout.splitlines() if ln.startswith("RUN_ID=")] and "s3 cp" not in calls


# --- teardown (bin/teardown.sh, dry run against a fake aws) ----------------------------------------------------------
_TEARDOWN_AWS = """case "$1 $2" in
  "sts get-caller-identity") echo arn:aws:iam::123456789012:user/operator ;;
  "cloudformation list-stacks") echo "$FAKE_STACKS" ;;
  "batch describe-job-queues") echo '{"jobQueues": []}' ;;
  "cloudformation get-template") echo '{}' ;;
esac
"""


@pytest.mark.parametrize(
    "deployed,region",
    [("PhysicalAiAutoSearch", "us-west-1"), ("PhysicalAiAutoSearchRuntime\tPhysicalAiAutoSearch", cfn.TEST_REGION)],
)
def test_teardown_synthesizes_in_every_region_and_destroys_the_runtime_first(tmp_path, deployed, region):
    """The runtime synthesizes only in the AgentCore V2 regions: teardown adds its gate only when the stack exists."""
    env = {**fake_aws_env(tmp_path, _TEARDOWN_AWS), "FAKE_STACKS": deployed}
    r = subprocess.run(
        ["bash", str(ROOT / "bin/teardown.sh"), "--region", region],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    destroys = [ln.split("npx cdk destroy ", 1)[1] for ln in r.stdout.splitlines() if "[dry-run] npx cdk destroy" in ln]
    assert [d.split()[0] for d in destroys] == deployed.split("\t")
    flags = dict(re.findall(r"-c (\w+)=(\S+)", destroys[0]))
    assert (flags.get("searchRuntime") == "true") == ("PhysicalAiAutoSearchRuntime" in deployed)
    assert flags["gpuRegions"] == region
    if "PhysicalAiAutoSearchRuntime" not in deployed:  # the flags teardown passes, synthesized in a region without V2
        asm = cfn.synth(flags, region=region)
        assert "PhysicalAiAutoSearch" in asm.templates and STACK not in asm.templates

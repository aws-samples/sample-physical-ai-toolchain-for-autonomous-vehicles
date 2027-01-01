"""bin/lake_machine.py: the CLI's starts of the data lake region's GPU state machines (`launch caption`, `search
embed`). The start allocates the run ID and its records first, and a refused start closes the record. Offline."""

import contextlib
import io
import json
import re

import pytest

from helpers import ROOT, load_module

MOD = load_module("lake_machine", ROOT / "bin/lake_machine.py")
L = MOD.L
P = MOD.pins_module()
RID = L.new_run_id(ms=1_800_000_000_000, rnd=5)
SM = "arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-caption"
# The lake fill's list as this checkout's PhysicalAiAutoIngest ships it
LIST = "pipeline/ingest/lake_cache_manifest.json"
RENDER = P.LAKE_GENERATED["lake_cache_manifest.json"]()
LAKE = json.loads(RENDER)
TAR = LAKE["models"]["cosmos_guardrail1_lists"]["key"]
IMAGE = LAKE["images"]["caption"]
TAG = IMAGE["tag"]
CONTRACT = {
    ("datalake", "bucket"): "lake",
    ("ingest", "caption-state-machine-arn"): SM,
    ("ingest", "caption-job-queue"): "q-ondemand",
    ("ingest", "caption-spot-job-queue"): "q-spot",
    ("ingest", "caption-job-definition"): "caption-jd",
    ("ingest", "caption-image-tag"): TAG,
}
KEY = L.clips_index_key("own", "drv1")
FILL = f"{MOD.CLI} cache fill --models cosmos_guardrail1_lists"
DEPLOY = f"`{MOD.CLI} infra deploy PhysicalAiAutoIngest --region us-east-2`"
EMBED_SM = SM.replace("pai-auto-caption", "pai-auto-embed")
EMBED = {
    ("datalake", "bucket"): "lake",
    ("search", "embed-state-machine-arn"): EMBED_SM,
    ("search", "embed-spot-job-queue"): "q-spot",
    ("search", "embed-job-queue"): "q-ondemand",
    ("search", "embed-job-definition"): "embed-jd",
}
PINS = "a" * 64  # the checkout's PIN_SOURCE_SHA256 in these tests
# Shipped beside pins.env (stacks/pins.py BESIDE): missing unless a test gives them
SHIPPED = ("pipeline/ingest/hf_gated.json", LIST)


def _error(code: str) -> Exception:
    e = Exception(code)
    e.response = {"Error": {"Code": code}}
    return e


# 3 windows, one without a camera, which no plan counts
CLIPS = json.dumps(
    {
        "clips": [
            {"clip": 0, "cameras": ["front", "rear"]},
            {"clip": 1, "cameras": []},
            {"clip": 2, "cameras": ["front"]},
        ]
    }
)


class S3:
    """keys: the objects that exist (forbidden: 403). files: the deployed files beside pins.env (default: the lake
    list). clips: the drive's clips.json."""

    def __init__(self, keys, pins=PINS, body=None, files=None, forbidden=(), clips=CLIPS):
        self.keys, self.pins, self.body, self.forbidden = set(keys), pins, body, set(forbidden)
        self.files = {LIST: RENDER} if files is None else files
        self.heads, self.clips = [], clips

    def get_object(self, Bucket, Key):
        if Key in self.files:
            return {"Body": io.BytesIO(self.files[Key].encode())}
        if Key == KEY:
            return {"Body": io.BytesIO(self.clips.encode())}
        if Key in SHIPPED:
            raise _error("NoSuchKey")
        assert Key in ("pipeline/ingest/pins.env", "pipeline/search/pins.env"), Key
        body = self.body or f"PIN_X='1'\nPIN_SOURCE_SHA256='{self.pins}'\nPIN__END=1\n"
        return {"Body": io.BytesIO(body.encode())}

    def list_objects_v2(self, Bucket, Prefix, Delimiter):
        return {"CommonPrefixes": [{"Prefix": "clips/source=own/"}, {"Prefix": "clips/source=Bad!/"}]}

    def head_object(self, Bucket, Key):
        self.heads.append(Key)
        if Key in self.forbidden:
            raise _error("403")
        if Key not in self.keys:
            raise _error("404")
        return {}


class ECR:
    """The caption image repository. error: the error code of every call."""

    def __init__(self, tags=(TAG,), error=None):
        self.tags, self.error, self.calls = set(tags), error, []

    def describe_images(self, repositoryName, imageIds):
        self.calls.append((repositoryName, imageIds))
        if self.error:
            raise _error(self.error)
        assert repositoryName == IMAGE["repo"] and [list(i) for i in imageIds] == [["imageTag"]], imageIds
        tag = imageIds[0]["imageTag"]
        if tag not in self.tags:
            raise _error("ImageNotFoundException")
        return {"imageDetails": [{"imageTags": [tag]}]}


class SFN:
    def __init__(self, fail=False, running=()):
        self.started, self.fail, self.running = [], fail, running

    def list_executions(self, stateMachineArn, statusFilter, maxResults):
        assert statusFilter == "RUNNING"
        return {"executions": [{"name": n} for n in self.running]}

    def describe_state_machine(self, stateMachineArn):
        return {"definition": json.dumps({"StartAt": "x", "TimeoutSeconds": 36000})}

    def start_execution(self, **kw):
        if self.fail:
            e = Exception("denied")
            e.response = {"Error": {"Code": "AccessDeniedException"}}
            raise e
        self.started.append(kw)
        return {"executionArn": SM.replace(":stateMachine:", ":execution:") + ":" + kw["name"]}


class Batch:
    """The latest revision has TAGS=tags, a time limit of hours and CAPTION_WINDOWS=windows (None: unset)."""

    def __init__(self, tags, hours=8, windows="8"):
        self.tags, self.hours, self.windows = tags, hours, windows

    def describe_job_definitions(self, jobDefinitionName, status):
        assert (jobDefinitionName, status) == ("caption-jd", "ACTIVE")
        env = [{"name": "BUCKET", "value": "lake"}, {"name": "TAGS", "value": self.tags}]
        env += [{"name": "CAPTION_WINDOWS", "value": self.windows}] if self.windows is not None else []
        return {
            "jobDefinitions": [
                {
                    "revision": 3,
                    "timeout": {"attemptDurationSeconds": self.hours * 3600},
                    "containerProperties": {"environment": env},
                },
                {"revision": 2, "containerProperties": {"environment": []}},
            ]
        }


def _run(
    monkeypatch,
    env,
    contract=CONTRACT,
    keys=(KEY, TAR),
    fail=False,
    cmd="caption",
    running=(),
    pins=PINS,
    body=None,
    batch=None,
    files=None,
    forbidden=(),
    ecr=None,
    s3=None,
    seen=None,
):
    """By default a PhysicalAiAutoIngest at the checkout's pins and a filled lake fill. seen gets each client's
    (service, region)."""
    monkeypatch.setattr(MOD, "find", lambda c, k, r: contract.get((c, k)))
    monkeypatch.setattr(MOD, "checkout_pins_sha", lambda: PINS)
    allocated, cancelled = [], []
    monkeypatch.setattr(MOD.RC, "Boto3Store", lambda bucket, region: ("store", bucket, region))
    monkeypatch.setattr(
        MOD.RC, "allocate", lambda store, **kw: allocated.append((store, kw)) or type("A", (), {"run_id": RID})()
    )
    monkeypatch.setattr(MOD.RC, "cancel_unstarted", lambda store, runs, reason: cancelled.append((runs, reason)) or [])
    sfn, s3 = SFN(fail, running), s3 or S3(keys, pins, body, files, forbidden)
    fakes = {"stepfunctions": sfn, "batch": batch, "ecr": ecr or ECR()}
    seen = [] if seen is None else seen
    clients = lambda service, region: seen.append((service, region)) or fakes.get(service) or s3
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
        code = MOD.main([cmd], {"REGION": "us-east-2", **env}, clients)
    return code, allocated, sfn.started, cancelled, out.getvalue() + err.getvalue()


def test_launch_caption_plans_then_starts_the_caption_machine_with_its_run_id(monkeypatch):
    """The start allocates first, with the machine's time limit as the wait."""
    code, allocated, started, _, text = _run(monkeypatch, {"DRIVE": "drv1", "DRY_RUN": "1"})
    assert code == 0 and allocated == started == [], text
    assert f"s3://lake/{KEY}" in text and "pai-auto-caption" in text and "q-ondemand then q-spot" in text, text
    assert "caption-jd" in text
    code, allocated, started, _, text = _run(monkeypatch, {"DRIVE": "drv1", "RUN_TAG": "re-run"})
    assert code == 0, text
    ((store, kw),) = allocated
    assert store == ("store", "lake", "us-east-2")
    assert (kw["stage"], kw["job"], kw["backend"], kw["command"], kw["wait_min"], kw["label"], kw["params"]) == (
        "caption",
        "caption",
        "sfn-batch",
        "launch caption",
        600,
        "re-run",
        {"CLIPS_INDEX": KEY},
    )
    (x,) = started
    assert (x["stateMachineArn"], x["name"]) == (SM, RID)
    assert json.loads(x["input"]) == {"key": KEY, "run_id": RID, "label": "re-run"}
    lines = text.splitlines()
    assert f"RUN_ID={RID}" in lines and f"RUN_URI=s3://lake/{L.run_prefix('caption', RID, 'datalake')}" in lines
    assert any(x.startswith("started: arn:aws:states:") for x in lines)


def test_the_caption_plan_names_the_writer_of_the_tags(monkeypatch):
    """The caption job with TAGS=1, the Bedrock tags Lambda, both or none. An unreadable Lambda name is unknown: the
    line only informs, so the plan goes on."""

    class Unreadable(dict):
        def get(self, key, default=None):
            if key == ("search", "tags-function-name"):
                raise RuntimeError("cannot read /pai-auto/search/tags-function-name")
            return super().get(key, default)

    lam = {**CONTRACT, ("search", "tags-function-name"): "tags-fn"}
    for contract, tags, want in (
        (CONTRACT, "1", "tags: Cosmos Reason in this job"),
        (lam, "0", "tags: the Bedrock tags Lambda tags-fn"),
        (lam, "1", "both write the same files"),
        (CONTRACT, "0", "tags: none: set [stages.captions] tags = true"),
        (Unreadable(CONTRACT), "1", "; unknown for the Bedrock tags Lambda (RuntimeError"),
    ):
        code, allocated, started, _, text = _run(
            monkeypatch, {"DRIVE": "drv1", "DRY_RUN": "1"}, contract=contract, batch=Batch(tags)
        )
        assert code == 0 and allocated == started == [] and want in text, text


def test_launch_caption_tags_only_is_for_the_tags_writer_of_the_caption_job(monkeypatch):
    """With the Bedrock tags Lambda as the writer the plan names `search tags --drive`, and without a writer the
    setting. Neither records or starts anything."""
    code, allocated, started, _, text = _run(monkeypatch, {"DRIVE": "drv1", "TAGS_ONLY": "1"}, batch=Batch("1"))
    assert code == 0 and "tags-only: the stored captions stay" in text, text
    assert allocated[0][1]["params"] == {"CLIPS_INDEX": KEY, "TAGS_ONLY": "1"}
    assert json.loads(started[0]["input"]) == {"key": KEY, "tags_only": "1", "run_id": RID}
    lam = {**CONTRACT, ("search", "tags-function-name"): "tags-fn"}
    for contract, want in ((lam, f"`{MOD.CLI} search tags --drive drv1`"), (CONTRACT, "has no TAGS=1: set")):
        code, allocated, started, _, text = _run(
            monkeypatch, {"DRIVE": "drv1", "DRY_RUN": "1", "TAGS_ONLY": "1"}, contract=contract, batch=Batch("0")
        )
        assert code == 2 and allocated == started == [] and want in text, text


def test_the_caption_plan_counts_the_planned_windows_and_estimates_the_hours_against_the_job_limit(monkeypatch):
    """Windows: --max-clips N (0: every window), else the deployed CAPTION_WINDOWS, else every window at most. Above
    the limit the job keeps what fits, and the same command continues."""
    run_caption = (ROOT / "containers/curation/run_caption.sh").read_text()
    assert re.search(r"^CHUNK_WINDOWS=(\d+)$", run_caption, re.M).group(1) == str(MOD.CHUNK_WINDOWS)
    E, plan = MOD.ESTIMATE_S, {"DRIVE": "drv1", "DRY_RUN": "1"}
    drive = json.dumps({"clips": [{"clip": k, "cameras": ["a", "b", "c"]} for k in range(1000)]})
    code, _, _, _, text = _run(monkeypatch, plan, batch=Batch("1"), s3=S3((KEY, TAR), clips=drive))
    assert code == 0 and f"clips: the first 8 windows of s3://lake/{KEY}: 8 window(s), 24 clip(s)" in text, text
    assert "(CAPTION_WINDOWS of the deployed job definition, [stages.captions] windows; --max-clips 0 or" in text
    hours = (E["setup"] + E["chunk"] + 24 * (E["caption"] + E["tags"])) / 3600
    assert f"estimate: about {hours:.1f} h: 24 clip(s) at about 30 s each" in text and "Job limit: 8 h" in text, text
    assert "above the job limit" not in text
    code, _, _, _, text = _run(monkeypatch, {**plan, "MAX_CLIPS": "1"}, batch=Batch("0"))
    assert code == 0 and "the first 1 windows" in text and "1 window(s), 2 clip(s)" in text, text
    assert "(--max-clips; --max-clips 0 or" in text and f"2 clip(s) at about {E['caption']} s each (a caption)" in text
    for env, batch, src in (
        ({"MAX_CLIPS": "0"}, Batch("1", hours=2), "(--max-clips)"),
        ({}, Batch("1", hours=2, windows="0"), "(CAPTION_WINDOWS of the deployed job definition"),
        ({}, Batch("1", hours=2, windows=None), "(at most: the job definition was not readable"),
        ({}, None, "(at most: the job definition was not readable"),
    ):
        code, _, _, _, text = _run(monkeypatch, {**plan, **env}, batch=batch, s3=S3((KEY, TAR), clips=drive))
        assert code == 0 and f"clips: every window of s3://lake/{KEY}: 1000 window(s), 3000 clip(s)" in text, text
        assert src in text and f"{-(-1000 // MOD.CHUNK_WINDOWS)} chunk(s)" in text, (env, text)
        again = f"{MOD.CLI} launch caption --drive drv1" + (" --max-clips 0" if env else "")
        assert batch is None or f"keeps what fits in 2 h, and `{again}` again continues" in text, text


def test_launch_caption_sends_max_clips_and_force_to_the_machine(monkeypatch):
    """A bad count, a FORCE of another form and --force with --tags-only start nothing."""
    code, allocated, started, _, text = _run(monkeypatch, {"DRIVE": "drv1", "MAX_CLIPS": "4", "FORCE": "1"})
    assert code == 0 and "force: the job captions every planned clip again" in text, text
    assert allocated[0][1]["params"] == {"CLIPS_INDEX": KEY, "MAX_CLIPS": "4", "FORCE": "1"}
    assert json.loads(started[0]["input"]) == {"key": KEY, "max_clips": "4", "force": "1", "run_id": RID}
    code, allocated, started, _, text = _run(monkeypatch, {"DRIVE": "drv1", "MAX_CLIPS": "0"})
    assert code == 0 and json.loads(started[0]["input"]) == {"key": KEY, "max_clips": "0", "run_id": RID}, text
    for env, why in (
        ({"MAX_CLIPS": "-1"}, "0 (every window) or more"),
        ({"MAX_CLIPS": "08"}, "0 (every window) or more"),
        ({"FORCE": "yes"}, "1 (--force) or 0"),
        ({"FORCE": "1", "TAGS_ONLY": "1"}, "give one of the two"),
    ):
        code, allocated, started, _, text = _run(monkeypatch, {"DRIVE": "drv1", **env}, batch=Batch("1"))
        assert code == 2 and allocated == started == [] and why in text, (env, text)


def test_launch_caption_refuses_before_any_record(monkeypatch):
    """Each refusal names its fix."""
    no_machine = {k: v for k, v in CONTRACT.items() if k[1] != "caption-state-machine-arn"}
    for env, kw, why in (
        ({"DRIVE": "drv1"}, {"contract": no_machine}, "[stages.captions] enabled"),
        ({"DRIVE": "drv1"}, {"keys": ()}, "no clips.json of drive drv1"),
        ({"DRIVE": "../x"}, {}, "a drive ID"),
        ({"DRIVE": "drv1", "DRY_RUN": "1"}, {"pins": "b" * 64}, "infra deploy PhysicalAiAutoIngest"),
    ):
        code, allocated, started, _, text = _run(monkeypatch, env, **kw)
        assert code == 2 and allocated == started == [] and why in text, text
    assert "PhysicalAiAutoIngest" in _run(monkeypatch, {"DRIVE": "drv1"}, contract=no_machine)[4]


def test_a_refused_start_closes_the_allocated_caption_run(monkeypatch):
    code, allocated, started, cancelled, text = _run(monkeypatch, {"DRIVE": "drv1"}, fail=True)
    assert code == 1 and len(allocated) == 1 and started == [], text
    assert cancelled == [
        ([{"stage": "caption", "run_id": RID, "job": "caption"}], "never started: StartExecution failed")
    ]


def test_the_caption_plan_names_the_text_check_of_the_deployed_fill(monkeypatch):
    """The tar and the image are read in the data-lake region."""
    s3, ecr, seen = S3((KEY, TAR)), ECR(), []
    code, allocated, started, _, text = _run(monkeypatch, {"DRIVE": "drv1", "DRY_RUN": "1"}, s3=s3, ecr=ecr, seen=seen)
    assert code == 0 and allocated == started == [], text
    (line,) = [x for x in text.splitlines() if x.startswith("text check: ")]
    for want in (
        P.value("COSMOS_FRAMEWORK_REF"),
        P.value("GUARDRAIL1_REV"),
        P.value("QWEN3GUARD_REV"),
        f"{IMAGE['repo']}:{TAG}",
        f"s3://lake/{TAR}",
    ):
        assert want in line, line
    assert TAR in s3.heads and ecr.calls == [(IMAGE["repo"], [{"imageTag": TAG}])]
    assert {r for service, r in seen if service in ("s3", "ecr")} == {"us-east-2"}
    code, allocated, started, _, text = _run(monkeypatch, {"DRIVE": "drv1"})
    assert code == 0 and len(allocated) == len(started) == 1 and "text check: " in text, text


def test_launch_caption_refuses_without_the_data_lake_fill(monkeypatch):
    """A missing tar (also a 403) or image exits 2 and names the fill in plan form. No ECR repository names the
    deploy. Another read error exits 1."""

    class NoDetail(ECR):
        def describe_images(self, repositoryName, imageIds):
            super().describe_images(repositoryName, imageIds)
            return {"imageDetails": [{"imageTags": ["other"]}]}

    tar, image = f"s3://lake/{TAR}", f"{IMAGE['repo']}:{TAG}"
    for kw, wants in (
        ({"keys": (KEY,)}, (tar, "HeadObject 404", f"`{FILL} --src-region us-east-2`")),
        ({"forbidden": (TAR,)}, (tar, "HeadObject 403", f"`{FILL} --src-region us-east-2`")),
        ({"ecr": ECR(tags=())}, (image, f"`{FILL} --fill image --src-region us-east-2`")),
        ({"ecr": NoDetail()}, (image, f"`{FILL} --fill image --src-region us-east-2`")),
        ({"keys": (KEY,), "ecr": ECR(tags=())}, (tar, image, "makes them", f"`{FILL} --src-region us-east-2`")),
        ({"ecr": ECR(error="RepositoryNotFoundException")}, (IMAGE["repo"], DEPLOY)),
    ):
        for env in ({"DRIVE": "drv1", "DRY_RUN": "1"}, {"DRIVE": "drv1"}):
            code, allocated, started, cancelled, text = _run(monkeypatch, env, **kw)
            assert code == 2 and allocated == started == cancelled == [], text
            assert all(w in text for w in wants) and "--yes" not in text, text

    class Failing(S3):
        def head_object(self, Bucket, Key):
            if Key == TAR:
                raise _error("500")
            return super().head_object(Bucket, Key)

    for kw in ({"ecr": ECR(error="AccessDeniedException")}, {"s3": Failing((KEY, TAR))}):
        code, allocated, started, _, text = _run(monkeypatch, {"DRIVE": "drv1"}, **kw)
        assert code == 1 and allocated == started == [] and "cache fill" not in text, text


def test_the_caption_plan_reads_the_deployed_text_check_not_only_the_checkout(monkeypatch, tmp_path):
    """Same pins, but Ingest deployed from another text_guard.sh: the plan names the deploy, not a fill, and reads no
    image."""
    for name, rel in P.CAPTION_IMAGE_FILES.items():
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / rel).read_bytes() + (b"\n# another build\n" if name == "text_guard.sh" else b""))
    other = P.caption_image(root=tmp_path)
    assert other["tag"] != TAG and (other["base"], other["args"]) == (IMAGE["base"], IMAGE["args"])
    deployed = json.dumps({**LAKE, "images": {**LAKE["images"], "caption": other}}, indent=1) + "\n"
    old_tag = {**CONTRACT, ("ingest", "caption-image-tag"): other["tag"]}
    no_tag = {k: v for k, v in CONTRACT.items() if k[1] != "caption-image-tag"}
    for kw, wants in (
        ({"files": {LIST: deployed}, "contract": old_tag}, (other["tag"], TAG, DEPLOY)),
        ({"files": {LIST: deployed}}, (f"s3://lake/{LIST} is not the checkout's render", DEPLOY)),
        ({"contract": old_tag}, (f"the deployed caption image tag {other['tag']}, the checkout renders {TAG}", DEPLOY)),
        ({"files": {}}, (f"no s3://lake/{LIST}", DEPLOY)),
        ({"files": {LIST: "not json"}}, (f"no s3://lake/{LIST}", DEPLOY)),
        ({"contract": no_tag}, ("no /pai-auto/ingest/caption-image-tag", DEPLOY)),
    ):
        ecr = ECR(tags=(TAG, other["tag"]))
        code, allocated, started, _, text = _run(monkeypatch, {"DRIVE": "drv1", "DRY_RUN": "1"}, ecr=ecr, **kw)
        assert code == 2 and allocated == started == ecr.calls == [], text
        assert all(w in text for w in wants) and "cache fill" not in text and "--yes" not in text, text


def _with_pin(name: str, value: str) -> str:
    """The checkout's pins.env with another PIN_SOURCE_SHA256 and another value of one pin."""
    text, line = P.env_file(), re.compile(rf"^PIN_{name}='[^'\n]*'$", re.M)
    assert len(line.findall(text)) == 1, name
    return line.sub(f"PIN_{name}='{value}'", text.replace(P.source_sha256(), "b" * 64))


def test_a_deployed_pins_env_that_differs_in_a_pin_of_the_check_is_stale(monkeypatch):
    """A copy that differs only in a pin that no reader uses passes with a note while the files beside it are the
    checkout's renders."""
    check = ("COSMOS_FRAMEWORK_REF", "GUARDRAIL1_REV", "QWEN3GUARD_REV", "HF_HUB_VERSION", "PYTHON_312_SLIM")
    for name in dict.fromkeys((*check, *P.CAPTION_IMAGE_PINS)):
        ecr = ECR()
        code, allocated, started, _, text = _run(
            monkeypatch, {"DRIVE": "drv1", "DRY_RUN": "1"}, body=_with_pin(name, "0"), ecr=ecr
        )
        assert code == 2 and allocated == started == ecr.calls == [], text
        assert f"PIN_{name}" in text and "infra deploy PhysicalAiAutoIngest" in text, text
    renders = {f"pipeline/ingest/{f}": P.LAKE_GENERATED[f]() for f in P.BESIDE["pipeline/ingest/pins.env"]}
    body = _pins_env_of_another_flashdreams_ref()
    code, _, _, _, text = _run(monkeypatch, {"DRIVE": "drv1", "DRY_RUN": "1"}, body=body, files=renders)
    assert code == 0 and "note:" in text and "PIN_FLASHDREAMS_REF" in text and "text check: " in text, text
    for f in renders:
        older = {**renders, f: "{}\n"}
        code, allocated, _, _, text = _run(monkeypatch, {"DRIVE": "drv1", "DRY_RUN": "1"}, body=body, files=older)
        assert code == 2 and allocated == [] and f"its readers use {f.rpartition('/')[2]}" in text, text


def test_search_embed_starts_the_embed_machine_once_at_a_time(monkeypatch):
    """While an embed runs, a start is refused unless FORCE=1: both write the same index."""
    code, allocated, started, _, text = _run(monkeypatch, {"DRY_RUN": "1"}, contract=EMBED, cmd="embed")
    assert code == 0 and allocated == started == [], text
    assert "pai-auto-embed" in text and "q-spot then q-ondemand" in text and "embed-jd" in text, text
    vectors = {**EMBED, ("search", "vector-bucket-name"): "pai-auto-search-index"}
    code, _, _, _, text = _run(monkeypatch, {"DRY_RUN": "1"}, contract=vectors, cmd="embed")
    assert code == 0 and "into the S3 Vectors index of pai-auto-search-index" in text, text
    code, allocated, started, _, text = _run(monkeypatch, {"RUN_TAG": "nightly"}, contract=EMBED, cmd="embed")
    ((_store, kw),) = allocated
    assert (kw["stage"], kw["job"], kw["backend"], kw["command"], kw["label"], kw["params"]) == (
        "search",
        "embed",
        "sfn-batch",
        "search embed",
        "nightly",
        {},
    )
    (x,) = started
    assert (x["stateMachineArn"], x["name"]) == (EMBED_SM, RID)
    assert json.loads(x["input"]) == {"run_id": RID, "label": "nightly"}
    assert f"RUN_URI=s3://lake/{L.run_prefix('search', RID, 'datalake')}" in text.splitlines()
    # --index-version goes to the machine and the register record
    code, allocated, started, _, text = _run(monkeypatch, {"INDEX_VERSION": "b-2"}, contract=EMBED, cmd="embed")
    assert code == 0 and allocated[0][1]["params"] == {"INDEX_VERSION": "b-2"}, text
    assert json.loads(started[0]["input"])["index_version"] == "b-2"
    code, allocated, started, _, text = _run(monkeypatch, {"INDEX_VERSION": "B"}, contract=EMBED, cmd="embed")
    assert code == 2 and allocated == started == [], text
    # only a label that PhysicalAiAutoSearch declares (vector-indexes) starts
    live = "clips-cosmos-embed1-" + "0" * 12
    declared = {**EMBED, ("search", "vector-index-name"): live, ("search", "vector-indexes"): f"{live} {live}-b-2"}
    code, _, started, _, text = _run(monkeypatch, {"INDEX_VERSION": "b-2"}, contract=declared, cmd="embed")
    assert code == 0 and f"{live}-b-2" in text and len(started) == 1, text
    code, allocated, started, _, text = _run(monkeypatch, {"INDEX_VERSION": "c"}, contract=declared, cmd="embed")
    assert code == 2 and allocated == started == [] and "index_versions" in text, text
    code, allocated, started, _, text = _run(monkeypatch, {}, contract=EMBED, cmd="embed", running=["01other"])
    assert code == 2 and allocated == started == [] and "01other" in text and "FORCE=1" in text, text
    code, _, started, _, text = _run(monkeypatch, {"FORCE": "1"}, contract=EMBED, cmd="embed", running=["01other"])
    assert code == 0 and len(started) == 1, text
    code, allocated, started, _, text = _run(monkeypatch, {}, contract=EMBED, cmd="embed", pins="b" * 64)
    assert code == 2 and allocated == started == [] and "infra deploy PhysicalAiAutoSearch" in text, text


def _pins_env_of_another_flashdreams_ref() -> str:
    """The checkout's pins.env with another desktop FlashDreams commit, which no lake machine or launch reads."""
    P = MOD.pins_module()
    ref = f"PIN_FLASHDREAMS_REF='{P.value('FLASHDREAMS_REF')}'"
    return P.env_file().replace(P.source_sha256(), "b" * 64).replace(ref, "PIN_FLASHDREAMS_REF='" + "1" * 40 + "'")


def test_search_embed_plans_with_a_copy_that_differs_only_in_pins_its_readers_do_not_use(monkeypatch):
    body = _pins_env_of_another_flashdreams_ref()
    code, allocated, started, _, text = _run(monkeypatch, {"DRY_RUN": "1"}, contract=EMBED, cmd="embed", body=body)
    assert code == 0 and allocated == started == [] and "note:" in text and "PIN_FLASHDREAMS_REF" in text, text


def test_a_launch_copy_that_differs_only_in_unused_pins_is_stale_while_its_cache_manifest_is_older():
    """The launches read cache_manifest.json, which pins.env does not show (pipeline_library.py require_pins_at)."""
    P = MOD.pins_module()
    files = {
        "code/scripts/pins.env": _pins_env_of_another_flashdreams_ref(),
        **{f"code/scripts/{f}": P.GENERATED[f]() for f in P.BESIDE["code/scripts/pins.env"]},
    }

    class S3:
        def get_object(self, Bucket, Key):
            return {"Body": io.BytesIO(files[Key].encode())}

    args = (S3(), "gpu-bucket", "code/scripts/pins.env", "PhysicalAiAutoBase", "a launch of the batch")
    with contextlib.redirect_stderr(io.StringIO()) as err:
        MOD.require_pins_at(*args)
    assert "note:" in err.getvalue() and "PIN_FLASHDREAMS_REF" in err.getvalue(), err.getvalue()
    files["code/scripts/cache_manifest.json"] = "{}\n"
    with pytest.raises(MOD.Refused) as e:
        MOD.require_pins_at(*args)
    assert "infra deploy PhysicalAiAutoBase" in str(e.value) and "its readers use cache_manifest.json" in str(e.value)

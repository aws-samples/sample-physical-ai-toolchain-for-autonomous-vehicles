"""The S3 Vectors indexes of Stage 4, offline: the synth, and the job's writes, sync and searches on a fake client."""

import io
import json
import re
import sys

import pytest

import cfn
from stacks import layout

ROOT = cfn.REPO_ROOT
for d in ("containers/search_tags", "containers/search"):
    if str(ROOT / d) not in sys.path:
        sys.path.insert(0, str(ROOT / d))

import clip_index  # noqa: E402
import query  # noqa: E402
import tag_schema  # noqa: E402
import vector_index  # noqa: E402
from stacks import search_stack, stage_machine  # noqa: E402

GATE = {"search": "true", "searchRuntime": "true"}
KEY = "clips/source=own/drive_id=drv1/window=4s/clip=000003/front.mp4"
# The live index of the checkout's pins (containers/search/index_version.py)
LIVE = search_stack.LIVE_INDEX
OTHER = "clips/source=own/drive_id=drv2/window=4s/clip=000001/front.mp4"
# The revisions of the caption job's text check in a verdict (containers/curation/caption.py)
CHECK = {"framework_ref": "a" * 40, "guardrail1_rev": "b" * 40, "qwen3guard_rev": "c" * 40}


def checked_caption(text, verdict="pass", name="front.mp4") -> bytes:
    """A <camera>.captions.json after the text check: the caption if it passed, else the withheld record."""
    entry = {"name": name, "caption": text, "text_guardrail": {"verdict": verdict, **CHECK}}
    if verdict != "pass":
        entry.update(caption=None, withheld=layout.TEXT_WITHHELD)
    doc = {"schema_version": layout.CAPTION_SCHEMA, "model": "nvidia/Cosmos-Reason1-7B", "clips": [entry]}
    return json.dumps(doc).encode()


@pytest.fixture(scope="module")
def asm() -> cfn.Assembly:
    return cfn.synth(GATE)


def _statements(asm, stack, prefix):
    """{role logical ID: [(actions, resources)]} of every statement of the stack with an action of prefix"""
    out = {}
    for res in asm.resources(stack, "AWS::IAM::Policy").values():
        for st in res["Properties"]["PolicyDocument"]["Statement"]:
            acts = [a for a in cfn.as_list(st["Action"]) if a.startswith(prefix)]
            if acts:
                for role in res["Properties"]["Roles"]:
                    out.setdefault(role["Ref"], []).append(
                        (sorted(acts), [cfn.render(r) for r in cfn.as_list(st["Resource"])])
                    )
    return out


def test_one_kms_encrypted_index_that_each_role_reaches_only_as_its_job_needs(asm):
    """The index's own key: the service may only Decrypt, and only through S3 Vectors."""
    t = asm.templates["PhysicalAiAutoSearch"]
    (bucket,) = asm.resources("PhysicalAiAutoSearch", "AWS::S3Vectors::VectorBucket").values()
    (index,) = asm.resources("PhysicalAiAutoSearch", "AWS::S3Vectors::Index").values()
    ((key_lid, key),) = asm.resources("PhysicalAiAutoSearch", "AWS::KMS::Key").items()
    assert bucket["Properties"]["VectorBucketName"] == search_stack.VECTOR_BUCKET
    assert bucket["Properties"]["EncryptionConfiguration"] == {
        "SseType": "aws:kms",
        "KmsKeyArn": {"Fn::GetAtt": [key_lid, "Arn"]},
    }
    assert key["Properties"]["EnableKeyRotation"] is True
    svc = [
        s
        for s in key["Properties"]["KeyPolicy"]["Statement"]
        if s.get("Principal", {}).get("Service") == "indexing.s3vectors.amazonaws.com"
    ]
    assert [s["Action"] for s in svc] == ["kms:Decrypt"]
    assert svc[0]["Condition"]["StringEquals"] == {"aws:SourceAccount": cfn.TEST_ACCOUNT}
    p = index["Properties"]
    assert (p["IndexName"], p["DistanceMetric"], p["DataType"], p["Dimension"]) == (
        LIVE,
        "cosine",
        "float32",
        search_stack.VECTOR_DIM,
    )
    # the long text is non-filterable (fixed at create): the same keys as the job's code
    assert sorted(p["MetadataConfiguration"]["NonFilterableMetadataKeys"]) == vector_index.NON_FILTERABLE
    roles = _statements(asm, "PhysicalAiAutoSearch", "s3vectors:")
    job, inst = (cfn.role_logical_id(t, n) for n in ("EmbedJobRole", "EmbedRole"))
    assert sorted(roles) == sorted([job, inst])
    index_arn = ["${VectorStoreIndex.IndexArn}"]
    assert roles[job] == [(sorted(search_stack.VECTOR_WRITER_ACTIONS), index_arn)]
    assert roles[inst] == [(sorted(search_stack.VECTOR_QUERY_SYNC_ACTIONS), index_arn)]
    assert not {"s3vectors:DeleteVectors", "s3vectors:UpdateMetadataConfiguration"} & set(roles[inst][0][0])
    # the runtime decrypts with the published key (tests/test_search_runtime.py)
    keys = _statements(asm, "PhysicalAiAutoSearchRuntime", "kms:")
    assert [a for (a, r) in next(iter(keys.values())) if "vectorkeyarn" in r[0].lower()] == [["kms:Decrypt"]]
    for name in ("PhysicalAiAutoSearch", "PhysicalAiAutoSearchRuntime"):
        for res in asm.resources(name, "AWS::IAM::Policy").values():
            for st in res["Properties"]["PolicyDocument"]["Statement"]:
                if "s3vectors" in json.dumps(st.get("Condition", {})):
                    assert st["Condition"]["StringEquals"]["kms:ViaService"].startswith("s3vectors."), st
    env = next(iter(asm.resources("PhysicalAiAutoSearchRuntime", "AWS::BedrockAgentCore::Runtime").values()))
    assert {"VECTOR_BUCKET", "VECTOR_REGION", "VECTOR_INDEXES"} <= set(env["Properties"]["EnvironmentVariables"])
    job_def = next(iter(asm.resources("PhysicalAiAutoSearch", "AWS::Batch::JobDefinition").values()))
    job_env = job_def["Properties"]["ContainerProperties"]["Environment"]
    for name, value in (
        ("VECTOR_BUCKET", search_stack.VECTOR_BUCKET),
        ("VECTOR_INDEX", LIVE),
        ("VECTOR_INDEXES", LIVE),
    ):
        assert {"Name": name, "Value": value} in job_env
    # no OpenSearch resource (a standing cost) and no vector bucket policy (IAM alone grants the roles)
    for name in ("PhysicalAiAutoSearch", "PhysicalAiAutoSearchRuntime"):
        assert not [
            r
            for r in asm.resources(name).values()
            if "OpenSearch" in r["Type"] or r["Type"] == "AWS::S3Vectors::VectorBucketPolicy"
        ], name


def test_the_embed_limits_are_settings():
    """The machine's timeout follows the job's. A stall that is not below the timeout stops the synth."""

    def limits(**ctx):
        asm = cfn.synth({**GATE, **ctx})
        (job,) = asm.resources("PhysicalAiAutoSearch", "AWS::Batch::JobDefinition").values()
        (machine,) = asm.resources("PhysicalAiAutoSearch", "AWS::StepFunctions::StateMachine").values()
        env = {e["Name"]: e["Value"] for e in job["Properties"]["ContainerProperties"]["Environment"]}
        text = cfn.render(machine["Properties"]["DefinitionString"])
        total = int(re.findall(r'"TimeoutSeconds":(\d+)', text)[-1])
        return job["Properties"]["Timeout"]["AttemptDurationSeconds"], env["EMBED_STALL_S"], total

    default, own = limits(), limits(searchEmbedTimeoutHours="48", searchEmbedStallMinutes="90")
    assert default[:2] == (24 * 3600, "3600") and own[:2] == (48 * 3600, "5400")
    assert own[2] - default[2] == 24 * 3600 * stage_machine.BATCH_ATTEMPTS
    with pytest.raises(Exception, match="embed_stall_minutes = 60 must be less than embed_timeout_hours = 1"):
        cfn.synth({**GATE, "searchEmbedTimeoutHours": "1"})


def test_a_label_of_index_versions_is_one_more_declared_index_of_the_live_contract():
    """A label of another form stops the synth."""
    asm = cfn.synth({**GATE, "searchIndexVersions": "b-2"})
    t = asm.templates["PhysicalAiAutoSearch"]
    indexes = asm.resources("PhysicalAiAutoSearch", "AWS::S3Vectors::Index")
    assert sorted(indexes) == ["VectorStoreIndex", "VectorStoreIndexLabelBx2"]
    assert indexes["VectorStoreIndexLabelBx2"]["Properties"]["IndexName"] == f"{LIVE}-b-2"
    roles = _statements(asm, "PhysicalAiAutoSearch", "s3vectors:")
    both = ["${VectorStoreIndex.IndexArn}", "${VectorStoreIndexLabelBx2.IndexArn}"]
    for name in ("EmbedJobRole", "EmbedRole"):
        assert [res for (_, res) in roles[cfn.role_logical_id(t, name)]] == [both]
    job_env = next(iter(asm.resources("PhysicalAiAutoSearch", "AWS::Batch::JobDefinition").values()))["Properties"][
        "ContainerProperties"
    ]["Environment"]
    assert {"Name": "VECTOR_INDEXES", "Value": f"{LIVE} {LIVE}-b-2"} in job_env
    params = {
        r["Properties"]["Name"]: r["Properties"]["Value"]
        for r in asm.resources("PhysicalAiAutoSearch", "AWS::SSM::Parameter").values()
        if isinstance(r["Properties"].get("Value"), str)
    }
    assert params["/pai-auto/search/vector-indexes"] == f"{LIVE} {LIVE}-b-2"
    assert params["/pai-auto/search/vector-index-name"] == LIVE
    with pytest.raises(Exception, match="index_versions"):
        cfn.synth({**GATE, "searchIndexVersions": "B"})


def test_the_tag_extension_of_pai_toml_reaches_the_lambda_the_runners_and_the_runtime(tmp_path):
    """The index keeps its non-filterable keys, and a refused file names the setting."""
    ext = tmp_path / "tags.extension.yaml"
    ext.write_text("fields:\n  x_site_zone: {kind: enum, description: where on the site, values: {gate: the gate}}\n")
    want = search_stack.tag_extension(str(ext))
    assert json.loads(want)["fields"]["x_site_zone"]["kind"] == "enum"
    asm = cfn.synth(
        config=f'[stages.search]\nenabled = true\ntags = true\ntags_extension = "{ext}"\n'
        "[stages.search-runtime]\nenabled = true\n"
    )
    (fn,) = [
        r
        for r in asm.resources("PhysicalAiAutoSearch", "AWS::Lambda::Function").values()
        if r["Properties"].get("Handler") == "handler.handler"
    ]
    code = asm.outdir / f"asset.{fn['Properties']['Code']['S3Key'].removesuffix('.zip')}"
    assert (code / "tag_extension.json").read_text() == want
    (dep,) = [
        r
        for lid, r in asm.resources("PhysicalAiAutoSearch", "Custom::CDKBucketDeployment").items()
        if lid.startswith("SearchScripts")
    ]
    staged = [
        asm.outdir / f"asset.{k.removesuffix('.zip')}" / "tag_extension.json"
        for k in dep["Properties"]["SourceObjectKeys"]
    ]
    assert [f.read_text() for f in staged if f.is_file()] == [want]
    (name,) = [
        n
        for n, a in asm.manifest["artifacts"].items()
        if a["type"] == "cdk:asset-manifest" and n.startswith("PhysicalAiAutoSearchRuntime")
    ]
    am = json.loads((asm.outdir / asm.manifest["artifacts"][name]["properties"]["file"]).read_text())
    (img,) = am["dockerImages"].values()
    assert img["source"]["dockerBuildArgs"]["TAG_EXTENSION"] == want
    (index,) = asm.resources("PhysicalAiAutoSearch", "AWS::S3Vectors::Index").values()
    assert (
        sorted(index["Properties"]["MetadataConfiguration"]["NonFilterableMetadataKeys"]) == vector_index.NON_FILTERABLE
    )
    ext.write_text("fields:\n  site_zone: {kind: bool, description: no x_ prefix}\n")
    with pytest.raises(ValueError, match=r"^\[stages\.search\] tags_extension: "):
        search_stack.tag_extension(str(ext))


@pytest.mark.parametrize(
    "spec,expected",
    [
        ("", None),
        ("weather=rain|snow", {"tag_weather": {"$in": ["rain", "snow"]}}),
        # a list field: $eq per value (documented to match any element of a list)
        (
            "critical_objects=pedestrian|cyclist",
            {"$or": [{"tag_critical_objects": {"$eq": "pedestrian"}}, {"tag_critical_objects": {"$eq": "cyclist"}}]},
        ),
        (
            "tag_has_pedestrians=true,tag_scene_complexity=7-",
            {"$and": [{"tag_has_pedestrians": {"$eq": True}}, {"tag_scene_complexity": {"$gte": 7}}]},
        ),
        ("tag_scene_complexity=-3", {"tag_scene_complexity": {"$lte": 3}}),
        ("tag_scene_complexity=5", {"tag_scene_complexity": {"$gte": 5, "$lte": 5}}),
    ],
)
def test_the_tag_filter_is_an_s3_vectors_filter(spec, expected):
    assert tag_schema.parse_filter(clip_index.SCHEMA, spec) == expected


class FakeVectors:
    """The s3vectors calls of vector_index.py. A query answers in key order: by vector with distance rank / 10,
    by text with text_scores."""

    class exceptions:  # noqa: N801
        class ConflictException(Exception):
            pass

        class NotFoundException(Exception):
            pass

    def __init__(self, store=None, fields=(), dim=768, text_scores=None):
        self.store = {k: (d, dict(m)) for k, (d, m) in (store or {}).items()}
        self.fields, self.dim, self.calls = list(fields), dim, []
        self.text_scores = text_scores or {}
        self.indexes = set()

    def __getattribute__(self, name):
        attr = object.__getattribute__(self, name)
        if callable(attr) and not name.startswith("_") and name != "exceptions":

            def call(*a, **kw):
                if "indexName" in kw:
                    object.__getattribute__(self, "indexes").add(kw["indexName"])
                return attr(*a, **kw)

            return call
        return attr

    def get_index(self, **kw):
        return {
            "index": {
                "indexMode": "ENHANCED",
                "dimension": self.dim,
                "metadataConfiguration": {
                    "textSearchConfigurations": [{"metadataKey": k, "status": "ACTIVE"} for k in self.fields]
                },
            }
        }

    def update_metadata_configuration(self, add, **kw):
        self.calls.append(("update", [c["metadataKey"] for c in add["textSearchConfigurations"]]))

    def put_vectors(self, vectors, **kw):
        self.calls.append(("put", [v["key"] for v in vectors]))
        self.store.update({v["key"]: (v["data"]["float32"], v["metadata"]) for v in vectors})

    def list_vectors(self, maxResults, nextToken=None, returnData=False, returnMetadata=False, **kw):
        keys = sorted(self.store)
        i = int(nextToken or 0)
        page = keys[i : i + 1]  # one key per page: the loop follows nextToken
        return {
            "vectors": [
                {
                    "key": k,
                    **({"data": {"float32": self.store[k][0]}} if returnData else {}),
                    **({"metadata": self.store[k][1]} if returnMetadata else {}),
                }
                for k in page
            ],
            **({"nextToken": str(i + 1)} if i + 1 < len(keys) else {}),
        }

    def delete_vectors(self, keys, **kw):
        self.calls.append(("delete", sorted(keys)))
        for k in keys:
            self.store.pop(k)

    def get_vectors(self, keys, **kw):
        return {"vectors": [{"key": k, "data": {"float32": self.store[k][0]}} for k in keys if k in self.store]}

    def query_vectors(self, **kw):
        self.calls.append(("query", kw))
        assert not ("queryVector" in kw and "queryTexts" in kw), "one side per call: the fusion is ours"
        out = []
        for i, k in enumerate(sorted(self.store)):
            x = {"key": k, "metadata": {**self.store[k][1], "drive_prefix": "not a hit field"}}
            if "queryVector" in kw:
                x["distance"] = i / 10
            elif k in self.text_scores:
                x["scores"] = {
                    "bm25Scores": [
                        {"metadataKey": "caption", "score": self.text_scores[k]},
                        {"metadataKey": "tag_description_one_line", "score": 1.0},
                    ]
                }
            else:
                continue
            out.append(x)
        return {"vectors": out[: kw["topK"]]}


def test_the_embed_job_adds_the_text_fields_once_writes_every_clip_and_prunes_the_rest():
    v = FakeVectors(store={"clips/old-form/x.mp4": ([0.0], {}), OTHER: ([0.0], {})}, fields=["caption"])
    assert vector_index.ensure_index(v, "vb", LIVE, 768) == {
        "caption": "ACTIVE",
        "tag_description_one_line": "BUILDING",
    }
    assert v.calls == [("update", ["tag_description_one_line"])] and v.indexes == {LIVE}
    with pytest.raises(ValueError, match="dimension"):
        vector_index.ensure_index(v, "vb", LIVE, 256)
    rec = vector_index.record("lake", KEY, [1, 0], {"caption": "rain", "tag_weather": None, "tag_critical_objects": []})
    assert rec["metadata"] == {
        "caption": "rain",
        "clip_s3": f"s3://lake/{KEY}",
        "drive_prefix": "clips/source=own/drive_id=drv1/",
        "camera": KEY.rsplit("/", 1)[1][: -len(".mp4")],
        "source": "own",
    }
    assert vector_index.put(v, "vb", LIVE, [rec]) == 1
    assert vector_index.prune_stale(v, "vb", LIVE, [KEY, OTHER]) == 1 and sorted(v.store) == sorted([KEY, OTHER])
    with pytest.raises(ValueError):
        vector_index.prune_stale(v, "vb", LIVE, [])


def test_the_sync_writes_again_only_the_clips_whose_metadata_changed(monkeypatch):
    """A changed clip is written with its stored vector. A sidecar of a clip that is not embedded is counted."""
    same, changed, gone = KEY, OTHER, "clips/source=own/drive_id=drv3/window=4s/clip=000000/front.mp4"
    md = lambda k, **m: vector_index.metadata("lake", k, m)  # noqa: E731
    v = FakeVectors(
        store={
            same: ([1.0], md(same, caption="a")),
            changed: ([2.0], md(changed, caption="old")),
            gone: ([3.0], md(gone, caption="removed")),
            "clips/old-form/x.mp4": ([0.0], {}),
        }
    )
    new = "clips/source=own/drive_id=drv4/window=4s/clip=000000/front.mp4"
    docs = {same: {"caption": "a"}, changed: {"caption": "new"}, new: {"caption": "not embedded"}}
    assert vector_index.sync_metadata(v, "lake", "vb", LIVE, docs) == {
        "updated": 2,
        "unchanged": 1,
        "not_embedded": 1,
        "failed": 0,
    }
    assert v.calls == [("put", [changed, gone])]
    assert v.store[changed] == ([2.0], md(changed, caption="new")) and v.store[gone] == ([3.0], md(gone))
    v.calls.clear()
    assert vector_index.sync_metadata(v, "lake", "vb", LIVE, docs)["updated"] == 0 and v.calls == []
    # a full chunk is written while the listing goes on
    monkeypatch.setattr(vector_index, "PUT_CHUNK", 2)
    docs = {k: {"caption": "again"} for k in (same, changed, gone)}
    assert vector_index.sync_metadata(v, "lake", "vb", LIVE, docs)["updated"] == 3
    assert v.calls == [("put", [same, changed]), ("put", [gone])]


def test_a_clip_written_again_under_its_key_loses_the_vector_of_the_old_object():
    """An erase and a new upload: the same key, a new ETag. A vector from before the ETag takes the listing's and
    stays."""
    s3 = _LakeS3({KEY: b"", OTHER: b""})
    docs = clip_index.load_metadata(s3, "lake")
    assert docs[KEY]["clip_etag"] is None  # a listing without an ETag changes nothing
    docs[KEY]["clip_etag"] = docs[OTHER]["clip_etag"] = "new"
    md = {
        KEY: vector_index.metadata("lake", KEY, {"clip_etag": "old"}),
        OTHER: vector_index.metadata("lake", OTHER, {}),
    }
    v = FakeVectors(store={k: ([1.0], m) for k, m in md.items()})
    vector_index.sync_metadata(v, "lake", "vb", LIVE, docs)
    assert (v.store[KEY][1]["clip_etag"], v.store[OTHER][1]["clip_etag"]) == ("old", "new")
    assert vector_index.drop_changed(v, "vb", LIVE, docs) == ({OTHER}, 1) and set(v.store) == {OTHER}


def test_a_camera_condition_reaches_the_index_query_and_the_result():
    cam = "camera_front_wide_120fov"
    v = FakeVectors(store={KEY: ([1.0], vector_index.metadata("lake", KEY, {"camera_set": [cam]}))})
    req = query.check(query="rain", mode="keyword", filter=f"camera={cam}|front,weather=rain", live=LIVE)
    v.text_scores = {KEY: 1.0}
    out = query.run(v, "vb", req, "lake", lambda t: [1.0], "m")
    assert [c[1]["filter"] for c in v.calls if c[0] == "query"] == [
        {"$and": [{"camera": {"$in": [cam, "front"]}}, {"tag_weather": {"$in": ["rain"]}}]}
    ]
    assert out["filter"] == f"camera={cam}|front,weather=rain" and out["setup"] == {"camera": [[cam, "front"]]}
    assert {k: out["hits"][0].get(k) for k in ("camera", "source", "camera_set")} == {
        "camera": KEY.rsplit("/", 1)[1][: -len(".mp4")],
        "source": "own",
        "camera_set": [cam],
    }
    with pytest.raises(ValueError, match="not a camera name"):
        query.check(query="rain", filter="camera=camera front", live=LIVE)


def test_a_filter_matches_in_code_as_s3_vectors_filters_it():
    """As in the index, a list value matches when one element does and a missing key matches nothing. An unknown
    operator raises, so no filter is dropped."""
    flt = clip_index.parse_filter(clip_index.SCHEMA, "camera=front|back,rig=rig1,weather=rain,scene_complexity=5-")
    md = {"camera": "back", "rig": ["rig1-r02", "rig1"], "tag_weather": "rain", "tag_scene_complexity": 6}
    assert clip_index.matches(flt, md)
    for other in (
        {"camera": "left"},
        {"rig": ["rig2-r01", "rig2"]},
        {"tag_weather": "snow"},
        {"tag_scene_complexity": 4},
    ):
        assert not clip_index.matches(flt, {**md, **other}), other
    assert not clip_index.matches(flt, {k: x for k, x in md.items() if k != "tag_weather"})
    for bad in ({"camera": {"$regex": "f.*"}}, {"$not": [flt]}):
        with pytest.raises(ValueError, match="unknown filter operator"):
            clip_index.matches({"$or": [flt, bad]}, md)


class _Listing(FakeVectors):
    """ListVectors in reverse key order, two keys a page: S3 Vectors promises no order."""

    def list_vectors(self, maxResults, nextToken=None, **kw):
        self.calls.append(("list", sorted(a for a in kw if a.startswith("return"))))
        keys, i = sorted(self.store, reverse=True), int(nextToken or 0)
        return {
            "vectors": [
                {"key": x, **({"metadata": self.store[x][1]} if kw.get("returnMetadata") else {})}
                for x in keys[i : i + 2]
            ],
            **({"nextToken": str(i + 2)} if i + 2 < len(keys) else {}),
        }


def test_a_filter_alone_lists_the_first_k_matches_in_key_order_with_the_count_and_no_model():
    """It lists the metadata, never the data. Mode filter with a text is refused."""
    keys = [f"clips/source=own/drive_id=drv{d}/window=4s/clip=00000{c}/front.mp4" for d, c in ((2, 1), (1, 3), (3, 0))]
    keys += [f"clips/source=own/drive_id=drv1/window=4s/clip=00000{c}/front.mp4" for c in (0, 5)]
    md = lambda k, w: vector_index.metadata("lake", k, {"tag_weather": w, "caption": "wet road"})  # noqa: E731
    store = {k: ([1.0], md(k, "rain")) for k in keys}
    snow = "clips/source=own/drive_id=drv0/window=4s/clip=000000/front.mp4"
    v = _Listing(store={**store, snow: ([1.0], md(snow, "snow"))})
    req = query.check(filter="weather=rain", k=2, live=LIVE)
    assert req["mode"] == "filter"
    out = query.run(v, "vb", req, "lake", lambda t: pytest.fail("embedded"), "nvidia/Cosmos-Embed1-448p")
    assert (out["mode"], out["matched"], [h["id"] for h in out["hits"]]) == ("filter", 5, sorted(keys)[:2])
    assert [(h["score"], h["caption"]) for h in out["hits"]] == [(None, "wet road")] * 2
    assert v.calls and all(c == ("list", ["returnMetadata"]) for c in v.calls)
    for kw, needle in (
        ({}, "give a query, an example or a filter"),
        ({"filter": " , "}, "give a query, an example or a filter"),
        ({"query": "rain", "mode": "filter", "filter": "weather=rain"}, "mode filter takes a filter alone"),
        ({"filter": "weather=rain", "mode": "hybrid"}, "mode filter only"),
    ):
        with pytest.raises(ValueError, match=needle):
            query.check(live=LIVE, **kw)


class _LakeS3:
    """The data lake's sidecars for clip_index.load_metadata: one listing page and GetObject."""

    class exceptions:  # noqa: N801
        class NoSuchKey(Exception):
            pass

    def __init__(self, objects):
        self.objects = dict(objects)

    def get_paginator(self, name):
        objects = self.objects

        class Pages:
            def paginate(self, Bucket, Prefix):
                yield {"Contents": [{"Key": k} for k in sorted(objects) if k.startswith(Prefix)]}

        return Pages()

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise self.exceptions.NoSuchKey(Key)
        return {"Body": io.BytesIO(self.objects[Key])}


def test_a_sync_removes_the_caption_and_tags_of_a_clip_whose_file_became_a_withheld_record():
    """The caption job writes the record when the new text fails its text check."""
    one, two = KEY.rsplit("/", 1)[0] + "/", OTHER.rsplit("/", 1)[0] + "/"
    tags = json.dumps({"schema_version": "v1", "clips": {"front.mp4": {"tags": {"tag_weather": "rain"}}}}).encode()
    s3 = _LakeS3(
        {
            one + "front.captions.json": checked_caption("wet road"),
            one + "front.tags.json": tags,
            two + "front.captions.json": checked_caption("dry road"),
            two + "front.tags.json": tags,
        }
    )
    docs = clip_index.load_metadata(s3, "lake")
    embedded = {k: ([float(i)], vector_index.metadata("lake", k, docs[k])) for i, k in enumerate([KEY, OTHER])}
    v = FakeVectors(store=embedded)
    assert (v.store[KEY][1]["caption"], v.store[KEY][1]["tag_weather"]) == ("wet road", "rain")
    s3.objects[one + "front.captions.json"] = checked_caption("wet road", "blocked")
    got = vector_index.sync_metadata(v, "lake", "vb", LIVE, clip_index.load_metadata(s3, "lake"))
    assert (got["updated"], got["unchanged"], v.calls) == (1, 1, [("put", [KEY])])
    assert v.store[KEY] == ([0.0], vector_index.metadata("lake", KEY, {})) and "wet road" not in json.dumps(v.store)
    assert (v.store[OTHER][1]["caption"], v.store[OTHER][1]["tag_weather"]) == ("dry road", "rain")


def test_a_hybrid_search_fuses_one_vector_and_one_keyword_call_with_the_weights():
    """max(3k, 30) candidates a call. Vector and keyword modes are one call each."""
    a, b, c = (f"clips/source=own/drive_id=drv{i}/window=4s/clip=000000/front.mp4" for i in (1, 2, 3))
    v = FakeVectors(store={a: ([1.0], {}), b: ([1.0], {}), c: ([1.0], {})}, text_scores={b: 3.0, c: 9.0})
    embeds = []
    out = query.run(
        v,
        "vb",
        query.check(query="rain", k=2, live=LIVE),
        "lake",
        lambda t: embeds.append(t) or [1.0, 0.0],
        "nvidia/Cosmos-Embed1-448p",
    )
    assert out["index"] == LIVE and v.indexes == {LIVE}
    calls = [kw for (n, kw) in v.calls if n == "query"]
    assert [("queryVector" in kw, "queryTexts" in kw, kw["topK"]) for kw in calls] == [
        (True, False, 30),
        (False, True, 30),
    ]
    assert [t["metadataKey"] for t in calls[1]["queryTexts"]] == vector_index.TEXT_KEYS and embeds == ["rain"]
    # keyword: the sum of the fields
    vs, ks = {a: 1.0, b: 0.9, c: 0.8}, {b: 4.0, c: 10.0}
    want = {k: 0.6 * vs[k] + 0.4 * ks.get(k, 0) / 10.0 for k in vs}
    assert [h["id"] for h in out["hits"]] == sorted(want, key=want.get, reverse=True)[:2] == [c, b]
    assert out["hits"][0]["score"] == pytest.approx(want[c])
    assert out["hits"][0]["keyword_score"] == 10.0 and "drive_prefix" not in out["hits"][0]
    assert out["attribution"] == clip_index.COSMOS_ATTRIBUTION
    for mode, side in (("vector", "queryVector"), ("keyword", "queryTexts")):
        v.calls.clear()
        query.run(v, "vb", query.check(query="rain", k=2, mode=mode, live=LIVE), "lake", lambda t: [1.0], "m")
        assert [(side in kw, kw["topK"]) for (n, kw) in v.calls] == [(True, 2)]


@pytest.mark.parametrize("total, picked", [(6, [0, 1, 2, 3, 4, 5, 5, 5]), (16, [0, 2, 4, 6, 8, 10, 12, 14]), (0, [])])
def test_a_clip_with_fewer_frames_than_the_model_takes_repeats_its_last_one(monkeypatch, total, picked):
    """The model takes exactly 8 frames. Without the repeat the last clip of a drive never gets a vector."""
    import contextlib
    import types

    import cosmos_embed

    frames = [types.SimpleNamespace(to_ndarray=lambda format, i=i: i) for i in range(total)]
    video = types.SimpleNamespace(frames=total)
    clip = types.SimpleNamespace(streams=types.SimpleNamespace(video=[video]), decode=lambda stream: iter(frames))
    av = types.SimpleNamespace(open=lambda path, format: contextlib.nullcontext(clip))
    monkeypatch.setitem(sys.modules, "av", av)
    assert cosmos_embed.read_frames("clip.mp4") == picked

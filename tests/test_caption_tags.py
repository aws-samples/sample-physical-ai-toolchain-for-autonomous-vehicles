"""[stages.captions] tags: the Stage 3b caption job also tags each clip from its caption with Cosmos Reason, and stores
an entry only after its caption and free text pass the text check. Fakes replace the model and the verdicts."""

import json
import re
import types
from pathlib import Path

import cfn
import pytest
from helpers import load_module, pins_env

ROOT = cfn.REPO_ROOT
RID = "01kxyz0000000000000000abcd"
REV = "a" * 40
PINS = pins_env()
# The pins of the text check in the job's environment, and the revisions that each verdict record names
GUARD_ENV = {k: PINS[k] for k in ("PIN_COSMOS_FRAMEWORK_REF", "PIN_GUARDRAIL1_REV", "PIN_QWEN3GUARD_REV")}
REVS = {
    "framework_ref": PINS["PIN_COSMOS_FRAMEWORK_REF"],
    "guardrail1_rev": PINS["PIN_GUARDRAIL1_REV"],
    "qwen3guard_rev": PINS["PIN_QWEN3GUARD_REV"],
}


def _job(
    caption,
    s3,
    key,
    tmp_path,
    env,
    verdict=lambda key, text: "pass",
    record=None,
    max_clips=2,
    totals=None,
    model=(None, None),
    **chunk,
) -> tuple[int, dict]:
    """Runs generate, the check (verdict(key, text)) and store for one chunk, as run_caption.sh does; -> (rc, texts)."""
    texts = tmp_path / f"texts-{len(list(tmp_path.glob('texts-*')))}"
    texts.mkdir(mode=0o700)
    assert caption.generate(s3, "lake", key, RID, max_clips, str(texts), model=model, env=env, **chunk) == 0
    todo = json.loads((texts / "texts.json").read_text())
    (texts / "verdicts.json").write_text(json.dumps({k: verdict(k, t) for k, t in todo.items()}))
    out = str(tmp_path / "text-guardrail.json") if totals else None
    rc = caption.store(s3, "lake", key, RID, str(texts), str(texts / "verdicts.json"), record, out, env, totals)
    return rc, todo


class _S3:
    """The S3 calls of caption.py, with puts that it can read back."""

    def __init__(self, objects, tags):
        self.objects, self.tags, self.puts, self.sent = dict(objects), tags, [], {}

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            e = Exception("NoSuchKey")
            e.response = {"Error": {"Code": "NoSuchKey"}}
            raise e
        body = self.objects[Key]
        return {"Body": types.SimpleNamespace(read=lambda n=-1: body), "ETag": f'"{len(body)}"'}

    def get_object_tagging(self, Bucket, Key):
        tag = self.tags.get(Key)
        return {"TagSet": [{"Key": "pai-pii", "Value": tag}] if tag else []}

    def download_file(self, bucket, key, local):
        Path(local).write_bytes(b"mp4")

    def put_object(self, Bucket, Key, Body, ContentType, Tagging=None, Metadata=None, **_):
        self.objects[Key] = Body
        self.puts.append(Key)
        self.sent[Key] = Tagging
        return {"ETag": f'"{len(Body)}"'}


def test_the_caption_job_tags_each_caption_and_skips_an_unchanged_one(monkeypatch, tmp_path):
    """An invalid answer gets one retry, then an errors entry; a run again asks only for the clip that failed. The
    tags file has the Lambda's shape."""
    monkeypatch.setenv("MODEL_REVISION", REV)
    monkeypatch.delenv("ALLOW_UNPINNED", raising=False)
    caption = load_module("caption_tags_job", ROOT / "containers/curation/caption.py")
    L, T = caption.drive_catalog().L, caption.tag_schema()
    schema = T.load()
    key = L.clips_index_key("own", "drv1")
    index = {
        "drive_id": "drv1",
        "source": "own",
        "clips": [{"clip": 0, "cameras": ["front", "rear"]}, {"clip": 1, "cameras": ["front"]}],
    }
    record = json.dumps({"drive_id": "drv1", "source": "own", "status": "active"}).encode()
    s3 = _S3(
        {L.drive_key("drv1"): record, key: json.dumps(index).encode()},
        {L.clip_file("own", "drv1", 0, "front"): "redacted"},
    )
    monkeypatch.setattr(caption, "caption_clip", lambda _p, _m, path: f"caption of {Path(path).stem}")
    good = json.dumps(T.validate(schema, {"tag_weather": "rain", "tag_road_type": "urban"}))
    # The model often leaves out tag_road_type and tag_events: a left-out field takes its no-basis value.
    # A left-out boolean without its source field, or a reply with under half the fields, stays invalid
    full = json.loads(good)
    # (a text field other than the edge-case reason, which validate() empties without the edge-case flag)
    less = {k: v for k, v in full.items() if k not in ("tag_road_type", "tag_events", "tag_description_one_line")}
    got = caption.parse_tags(T, schema, json.dumps(less), 4.0)
    assert (got["tag_road_type"], got["tag_events"], got["tag_description_one_line"]) == ("unknown", [], "")
    # a left-out yes-or-no field follows from the reply's own road users, and only when the reply lists them
    no_bool = {k: v for k, v in full.items() if k not in ("tag_has_pedestrians", "tag_has_cyclists")}
    got = caption.parse_tags(T, schema, json.dumps({**no_bool, "tag_road_users": ["pedestrian"]}), 4.0)
    assert (got["tag_has_pedestrians"], got["tag_has_cyclists"]) == (True, False)
    # by the values that the entry stores: a lone string is a list of one, a kind outside the schema is unknown
    flags = ("tag_has_cyclists", "tag_has_vulnerable_road_users", "tag_edge_case")
    odd = {
        **{k: v for k, v in full.items() if k not in flags},
        "tag_road_users": "cyclist",
        "tag_edge_case_kind": "none",
    }
    got = caption.parse_tags(T, schema, json.dumps(odd), 4.0)
    assert [got[f] for f in flags] == [True, True, False]
    with pytest.raises(ValueError, match="missing tag_has_pedestrians"):
        caption.parse_tags(T, schema, json.dumps({k: v for k, v in no_bool.items() if k != "tag_road_users"}), 4.0)
    with pytest.raises(ValueError, match="missing tag_weather"):
        caption.parse_tags(T, schema, json.dumps({"tag_has_pedestrians": False}), 4.0)
    # the first reply is not filled: its retry names the left-out field, so a value that the model can give wins
    with pytest.raises(ValueError, match="missing tag_road_type"):
        caption.parse_tags(T, schema, json.dumps(less), 4.0, fill=False)
    # Infinity (and NaN) is not JSON, and 1e400 reads as infinity: such a reply is invalid and gets the retry
    with pytest.raises(ValueError, match="Infinity"):
        caption.parse_tags(
            T, schema, json.dumps({**json.loads(good), next(iter(schema["integers"])): float("inf")}), 4.0
        )
    k_int = next(iter(schema["integers"]))
    huge = json.dumps({**full, k_int: 0}).replace(f'"{k_int}": 0', f'"{k_int}": 1e400')
    with pytest.raises(ValueError, match="1e400 is not a finite number"):
        caption.parse_tags(T, schema, huge, 4.0)
    less_events = {k: v for k, v in json.loads(good).items() if k != "tag_events"}
    answers = {
        "000000-front": [good],
        # the retry's reply leaves out tag_events: it takes [] and the entry names it (run.json tags_filled)
        "000000-rear": ["no json here", "```json\n" + json.dumps(less_events) + "\n```"],
        "000001-front": ['{"tag_weather": "rain"}', '{"tags": {}}'],
    }
    prompts = []

    def reply(_processor, _model, prompt):
        prompts.append(prompt)
        clip = next(c for c in answers if f"caption of {c}" in prompt)
        return answers[clip][sum(f"caption of {clip}" in p for p in prompts) - 1]

    monkeypatch.setattr(caption, "reply", reply)
    rec, env = tmp_path / "rec.txt", {"AWS_REGION": "us-east-2", "TAGS": "1", **GUARD_ENV}
    assert _job(caption, s3, key, tmp_path, env, record=str(rec))[0] == 0
    assert len(prompts) == 5
    assert all("<caption>\ncaption of " in p and '"tag_weather"' in p and "JSON Schema" in p for p in prompts)
    assert "An earlier reply was not valid (no JSON object)" in prompts[2]
    tags = {(k, c): L.clip_file("own", "drv1", k, c, "tags.json") for k, c in ((0, "front"), (0, "rear"), (1, "front"))}
    docs = {kc: json.loads(s3.objects[k]) for kc, k in tags.items()}
    tagger = caption.Tagger(None, REVS)
    assert tagger.model == f"nvidia/Cosmos-Reason1-7B@{REV}"
    for (k, cam), doc in docs.items():
        cap_key = L.clip_file("own", "drv1", k, cam, "captions.json")
        assert doc == T.tags_file(
            schema,
            T.digest(schema),
            f"{T.PROMPT_VERSION}-reason1",
            "nvidia/Cosmos-Reason1-7B",
            cap_key,
            f'"{len(s3.objects[cap_key])}"',
            doc["clips"],
            doc["errors"],
            model_revision=REV,
        )
    for kc in ((0, "front"), (0, "rear")):
        (entry,) = docs[kc]["clips"].values()
        assert entry["fingerprint"] == tagger.fingerprint(f"caption of {kc[0]:06d}-{kc[1]}") and not docs[kc]["errors"]
        assert entry["tags"]["tag_weather"] == "rain" and entry["tags"]["tag_road_type"] == "urban"
        assert entry["text_guardrail"] == {"verdict": "pass", **REVS}
    assert "filled" not in docs[(0, "front")]["clips"]["front.mp4"]
    rear = docs[(0, "rear")]["clips"]["rear.mp4"]
    assert rear["filled"] == ["tag_events"] and rear["tags"]["tag_events"] == []
    assert "param tags_filled 1" in rec.read_text().splitlines()
    assert docs[(1, "front")]["clips"] == {}
    assert docs[(1, "front")]["errors"]["front.mp4"].startswith("ValueError: no valid tags after a retry: missing ")
    assert [s3.sent[tags[kc]] for kc in tags] == ["pai-pii=redacted", "pai-pii=unredacted", "pai-pii=unredacted"]
    assert sorted(line for line in rec.read_text().splitlines() if line.endswith(" tags")) == sorted(
        f"output s3://lake/{k} tags" for k in tags.values()
    )

    prompts.clear()
    answers["000001-front"] = [good]
    before = list(s3.puts)
    assert _job(caption, s3, key, tmp_path, env)[0] == 0
    assert len(prompts) == 1 and "caption of 000001-front" in prompts[0]
    assert [k for k in s3.puts[len(before) :] if k.endswith(".tags.json")] == [tags[(1, "front")]]
    assert json.loads(s3.objects[tags[(1, "front")]])["errors"] == {}


def _tags_drive(monkeypatch, name):
    """caption.py with TAGS=1 on drv1 (window 0, front and rear); the fake model's free text comes from `free`."""
    monkeypatch.setenv("MODEL_REVISION", REV)
    monkeypatch.delenv("ALLOW_UNPINNED", raising=False)
    caption = load_module(name, ROOT / "containers/curation/caption.py")
    L, T = caption.drive_catalog().L, caption.tag_schema()
    schema = T.load()
    key = L.clips_index_key("own", "drv1")
    index = {"drive_id": "drv1", "source": "own", "clips": [{"clip": 0, "cameras": ["front", "rear"]}]}
    record = json.dumps({"drive_id": "drv1", "source": "own", "status": "active"}).encode()
    s3 = _S3({L.drive_key("drv1"): record, key: json.dumps(index).encode()}, {})
    monkeypatch.setattr(caption, "caption_clip", lambda _p, _m, path: f"caption of {Path(path).stem}")
    prompts = []
    free = {"line": lambda clip: f"zqx line of {clip}", "reason": "zqx why"}

    def reply(_processor, _model, prompt):
        prompts.append(prompt)
        clip = re.search(r"caption of (\d{6}-\w+)", prompt).group(1)
        edge = {"tag_edge_case": True, "tag_edge_case_kind": schema["enums"]["tag_edge_case_kind"][0]}
        tags = {"tag_weather": "rain", "tag_description_one_line": free["line"](clip)}
        tags |= {**edge, "tag_edge_case_reason": free["reason"]} if free["reason"] else {"tag_edge_case": False}
        return json.dumps(T.validate(schema, tags))

    monkeypatch.setattr(caption, "reply", reply)
    return caption, L, s3, key, prompts, free


def test_the_free_text_of_an_entry_is_one_text_of_the_check(monkeypatch, tmp_path):
    """Free text (no enum closes it) goes to the check as one text at the tags key; an entry without it takes its
    caption's verdict."""
    caption, L, s3, key, prompts, free = _tags_drive(monkeypatch, "caption_tags_text")
    tagger = caption.Tagger(None, REVS)
    both = {"tag_description_one_line": " a road ", "tag_edge_case_reason": "a reason", "tag_weather": "rain"}
    assert tagger.text(both) == "a road\na reason"
    assert tagger.text({"tag_description_one_line": "", "tag_weather": "rain"}) == "" == tagger.text(None)
    env = {"AWS_REGION": "us-east-2", "TAGS": "1", **GUARD_ENV}
    rc, todo = _job(caption, s3, key, tmp_path, env)
    caps = {c: L.clip_file("own", "drv1", 0, c, "captions.json") for c in ("front", "rear")}
    tags = {c: L.clip_file("own", "drv1", 0, c, "tags.json") for c in ("front", "rear")}
    assert rc == 0 and todo == {
        caps["front"]: "caption of 000000-front",
        caps["rear"]: "caption of 000000-rear",
        tags["front"]: "zqx line of 000000-front\nzqx why",
        tags["rear"]: "zqx line of 000000-rear\nzqx why",
    }
    for c in ("front", "rear"):
        (entry,) = json.loads(s3.objects[tags[c]])["clips"].values()
        assert entry["text_guardrail"] == {"verdict": "pass", **REVS}
        assert entry["tags"]["tag_edge_case_reason"] == "zqx why"
    free.update(line=lambda clip: "", reason="")  # no free text: closed values only
    monkeypatch.setattr(caption, "caption_clip", lambda _p, _m, path: f"caption of {Path(path).stem} again")
    force = {**env, "FORCE": "1"}  # the stored captions are of the same setup: caption them again
    rc, todo = _job(caption, s3, key, tmp_path, force, lambda k, t: "pass" if k == caps["front"] else "blocked")
    assert rc == 0 and set(todo) == set(caps.values())
    (entry,) = json.loads(s3.objects[tags["front"]])["clips"].values()
    assert entry["text_guardrail"] == {"verdict": "pass", **REVS} and entry["tags"]["tag_weather"] == "rain"
    assert json.loads(s3.objects[tags["rear"]])["errors"] == {"rear.mp4": L.TEXT_WITHHELD}


def test_a_caption_or_text_without_a_pass_gives_the_errors_entry_and_no_tags(monkeypatch, tmp_path):
    """A blocked caption, or a passed one whose tags text is blocked or has no verdict; run.json names them
    tags-withheld."""
    caption, L, s3, key, prompts, free = _tags_drive(monkeypatch, "caption_tags_withheld")
    caps = {c: L.clip_file("own", "drv1", 0, c, "captions.json") for c in ("front", "rear")}
    tags = {c: L.clip_file("own", "drv1", 0, c, "tags.json") for c in ("front", "rear")}
    env, rec = {"AWS_REGION": "us-east-2", "TAGS": "1", **GUARD_ENV}, tmp_path / "rec.txt"
    for tags_verdict in ("blocked", None):
        verdicts = {caps["front"]: "blocked", caps["rear"]: "pass", tags["front"]: "pass", tags["rear"]: tags_verdict}
        # the second round captions again (FORCE=1): a clip blocked by the same check before is done otherwise
        run_env = env if tags_verdict == "blocked" else {**env, "FORCE": "1"}
        rc, _ = _job(caption, s3, key, tmp_path, run_env, lambda k, t: verdicts[k], record=str(rec))
        assert rc == 0, tags_verdict
        for c in ("front", "rear"):
            doc = json.loads(s3.objects[tags[c]])
            assert doc["clips"] == {} and doc["errors"] == {f"{c}.mp4": L.TEXT_WITHHELD}, (c, tags_verdict)
        assert json.loads(s3.objects[caps["front"]])["clips"][0]["withheld"] == L.TEXT_WITHHELD
        assert L.caption_text(json.loads(s3.objects[caps["rear"]]), "rear.mp4") == "caption of 000000-rear"
        lines = rec.read_text().splitlines()
        assert sorted(line for line in lines if "tags" in line.split()[-1]) == sorted(
            f"output s3://lake/{k} tags-withheld" for k in tags.values()
        )
        assert "param tags_withheld 2" in lines and "param captions_withheld 1" in lines
        assert not [p for p in s3.objects.values() if b"zqx" in p]


def test_a_stop_at_the_tags_fence_is_a_failure_also_when_every_caption_was_withheld(monkeypatch, tmp_path):
    """Exit 1 with no all-withheld warning; the verdicts file names only what the run wrote."""
    caption, L, s3, key, prompts, free = _tags_drive(monkeypatch, "caption_tags_fence")
    env = {"AWS_REGION": "us-east-2", "TAGS": "1", **GUARD_ENV}
    texts = tmp_path / "texts"
    texts.mkdir(mode=0o700)
    assert caption.generate(s3, "lake", key, RID, 2, str(texts), model=(None, None), env=env) == 0
    todo = json.loads((texts / "texts.json").read_text())
    (texts / "verdicts.json").write_text(json.dumps(dict.fromkeys(todo, "blocked")))
    real, rear, before = caption.drive_catalog(), L.clip_file("own", "drv1", 0, "rear", "captions.json"), len(s3.puts)

    class Fenced:  # the drive stops being active after the last caption write, before its tags write
        def __getattr__(self, name):
            return getattr(real, name)

        def fence(self, st, drive):
            if rear in s3.puts[before:]:
                raise real.RC.CatalogError("the drive is not active")
            return real.fence(st, drive)

    monkeypatch.setattr(caption, "drive_catalog", Fenced)
    out, rec = tmp_path / "applied.json", tmp_path / "rec.txt"
    rc = caption.store(s3, "lake", key, RID, str(texts), str(texts / "verdicts.json"), str(rec), str(out), env=env)
    assert rc == 1 and "param warning" not in rec.read_text()
    applied = json.loads(out.read_text())
    assert rear in applied and set(applied) <= set(s3.puts[before:])
    assert L.clip_file("own", "drv1", 0, "rear", "tags.json") not in s3.puts[before:]


def test_the_caption_job_drops_a_road_user_that_the_caption_does_not_name(monkeypatch):
    """The tags name the kind they left out; caption.py and tag_schema hold the same vulnerable kinds."""
    monkeypatch.setenv("MODEL_REVISION", REV)
    monkeypatch.delenv("ALLOW_UNPINNED", raising=False)
    caption = load_module("caption_tags_ground", ROOT / "containers/curation/caption.py")
    T = caption.tag_schema()
    reply = json.dumps(T.validate(T.load(), {"tag_road_users": ["car", "cyclist"], "tag_has_cyclists": True}))
    gone: list = []
    tags = caption.Tagger(lambda prompt: reply, REVS).tags("Cars wait at the light.", 4.0, ungrounded=gone)
    assert gone == ["cyclist"] and tags["tag_road_users"] == ["car"] and tags["tag_has_cyclists"] is False
    assert frozenset(caption.VULNERABLE) == T.VULNERABLE


def test_an_empty_caption_is_a_failed_clip(monkeypatch, tmp_path):
    """No reader counts a caption with no text (layout.caption_text), so it goes to no check and no store."""
    caption, L, s3, key, prompts, free = _tags_drive(monkeypatch, "caption_tags_empty")
    monkeypatch.setattr(
        caption, "caption_clip", lambda _p, _m, path: " \n" if "rear" in path else f"caption of {Path(path).stem}"
    )
    texts = tmp_path / "texts"
    texts.mkdir(mode=0o700)
    env = {"AWS_REGION": "us-east-2", **GUARD_ENV}
    assert caption.generate(s3, "lake", key, RID, 2, str(texts), model=(None, None), env=env) == 0
    state = json.loads((texts / "generated.json").read_text())
    assert state["failed"] == 1 and [c["camera"] for c in state["clips"]] == ["front"]
    front = L.clip_file("own", "drv1", 0, "front", "captions.json")
    assert list(json.loads((texts / "texts.json").read_text())) == [front]


def test_an_entry_is_unchanged_only_with_its_own_pass_under_the_same_three_revisions(monkeypatch, tmp_path):
    """Another revision, an entry from before the check or one without its own pass is tagged again."""
    caption, L, s3, key, prompts, free = _tags_drive(monkeypatch, "caption_tags_unchanged")
    tags = {c: L.clip_file("own", "drv1", 0, c, "tags.json") for c in ("front", "rear")}
    env = {"AWS_REGION": "us-east-2", "TAGS": "1", **GUARD_ENV}
    assert _job(caption, s3, key, tmp_path, env)[0] == 0 and len(prompts) == 2
    prompts.clear()
    before = len(s3.puts)
    assert _job(caption, s3, key, tmp_path, env)[0] == 0
    assert prompts == [] and not [k for k in s3.puts[before:] if k.endswith(".tags.json")]
    for pin in GUARD_ENV:  # another revision of the check: another fingerprint
        prompts.clear()
        other = {**env, pin: "b" * 40}
        assert _job(caption, s3, key, tmp_path, other)[0] == 0 and len(prompts) == 2, pin
        assert _job(caption, s3, key, tmp_path, env)[0] == 0
    for change in ({"text_guardrail": None}, {"text_guardrail": {"verdict": "error", **REVS}}):
        doc = json.loads(s3.objects[tags["front"]])
        entry = {**doc["clips"]["front.mp4"], **change}
        if entry["text_guardrail"] is None:  # an entry from before the check
            del entry["text_guardrail"]
        s3.objects[tags["front"]] = json.dumps({**doc, "clips": {"front.mp4": entry}}).encode()
        prompts.clear()
        assert _job(caption, s3, key, tmp_path, env)[0] == 0
        assert len(prompts) == 1 and "caption of 000000-front" in prompts[0], change
        assert json.loads(s3.objects[tags["front"]])["clips"]["front.mp4"]["text_guardrail"]["verdict"] == "pass"


def test_a_tags_only_run_tags_the_stored_captions_and_captions_nothing(monkeypatch, tmp_path, capsys):
    """TAGS_ONLY=1 (launch caption --tags-only): a withheld record is a failed clip; without TAGS=1 the job refuses."""
    caption, L, s3, key, prompts, free = _tags_drive(monkeypatch, "caption_tags_only")
    caps = {c: L.clip_file("own", "drv1", 0, c, "captions.json") for c in ("front", "rear")}
    tags = {c: L.clip_file("own", "drv1", 0, c, "tags.json") for c in ("front", "rear")}
    index = caption.index_of(key)
    for cam, verdict in (("front", "pass"), ("rear", "blocked")):  # the stored captions: one counts, one is withheld
        guard = caption.guard_record(verdict, REVS)
        doc = caption.captions_doc(index, 0, cam, "01old", f"caption of 000000-{cam}", 1.0, guard)
        s3.objects[caps[cam]] = json.dumps(doc).encode()
    s3.tags[L.clip_file("own", "drv1", 0, "front")] = "redacted"

    def never(*_):
        raise AssertionError("a tags-only run reads no video and captions nothing")

    monkeypatch.setattr(caption, "caption_clip", never)
    monkeypatch.setattr(s3, "download_file", never)
    env = {"AWS_REGION": "us-east-2", "TAGS": "1", "TAGS_ONLY": "1", **GUARD_ENV}
    texts, rec = tmp_path / "texts", tmp_path / "rec.txt"
    texts.mkdir(mode=0o700)
    assert caption.generate(s3, "lake", key, RID, 2, str(texts), record=str(rec), model=(None, None), env=env) == 0
    assert rec.read_text().splitlines() == ["param tags_only 1"] + [f"input s3://lake/{caps[c]} captions" for c in caps]
    assert json.loads((texts / "generated.json").read_text())["failed"] == 1
    todo = json.loads((texts / "texts.json").read_text())
    assert todo == {tags["front"]: "zqx line of 000000-front\nzqx why"} and len(prompts) == 1
    (texts / "verdicts.json").write_text(json.dumps(dict.fromkeys(todo, "pass")))
    before, etag = len(s3.puts), f'"{len(s3.objects[caps["front"]])}"'
    rc = caption.store(s3, "lake", key, RID, str(texts), str(texts / "verdicts.json"), str(rec), env=env)
    assert rc == 0 and s3.puts[before:] == [tags["front"]] and s3.sent[tags["front"]] == "pai-pii=redacted"
    doc = json.loads(s3.objects[tags["front"]])
    assert (doc["source"], doc["source_etag"]) == (caps["front"], etag) and not doc["errors"]
    assert doc["clips"]["front.mp4"]["text_guardrail"] == {"verdict": "pass", **REVS}
    assert f"output s3://lake/{tags['front']} tags" in rec.read_text().splitlines()
    prompts.clear()
    before = len(s3.puts)
    assert _job(caption, s3, key, tmp_path, env) == (0, {}) and prompts == [] and s3.puts[before:] == []
    no_tags = {k: v for k, v in env.items() if k != "TAGS"}
    empty = tmp_path / "empty"
    empty.mkdir(mode=0o700)
    capsys.readouterr()
    assert caption.generate(s3, "lake", key, RID, 2, str(empty), model=(None, None), env=no_tags) == 2
    assert not list(empty.iterdir()) and "[stages.captions] tags" in capsys.readouterr().err


def _windows_drive(monkeypatch, name, windows):
    """_tags_drive with `windows` front-camera windows: (caption, L, s3, key, the clips captioned, the tags prompts)."""
    caption, L, s3, key, prompts, free = _tags_drive(monkeypatch, name)
    index = {"drive_id": "drv1", "source": "own", "clips": [{"clip": k, "cameras": ["front"]} for k in range(windows)]}
    s3.objects[key] = json.dumps(index).encode()
    made = []
    monkeypatch.setattr(
        caption, "caption_clip", lambda _p, _m, path: made.append(Path(path).stem) or f"caption of {made[-1]}"
    )
    return caption, L, s3, key, made, prompts


def test_caption_py_plans_every_window_without_max_clips_and_max_clips_bounds_it(monkeypatch, tmp_path, capsys):
    """run_caption.sh passes --max-clips 0; a chunk takes the planned windows offset + 1 to offset + windows."""
    caption, L, s3, key, made, _ = _windows_drive(monkeypatch, "caption_windows_all", 40)
    assert caption.main(["plan", "--bucket", "lake", "--index", key], s3=s3) == 0
    assert caption.main(["plan", "--bucket", "lake", "--index", key, "--max-clips", "5"], s3=s3) == 0
    assert capsys.readouterr().out.splitlines()[-2:] == ["40 40", "5 5"]
    env = {"AWS_REGION": "us-east-2", **GUARD_ENV}
    assert _job(caption, s3, key, tmp_path, env, max_clips=0)[0] == 0 and len(made) == 40
    force, texts = {**env, "FORCE": "1"}, tmp_path / "texts"
    texts.mkdir(mode=0o700)
    for max_clips, chunk, want in ((3, {}, range(3)), (0, {"offset": 32, "windows": 32}, range(32, 40))):
        made.clear()
        assert (
            caption.generate(s3, "lake", key, RID, max_clips, str(texts), model=(None, None), env=force, **chunk) == 0
        )
        assert made == [f"{k:06d}-front" for k in want], (max_clips, chunk)


def test_a_run_again_keeps_the_captions_of_its_setup_and_force_captions_them_again(monkeypatch, tmp_path):
    """Same model, revision and prompt: captions_unchanged, and lost tags come from the stored caption."""
    caption, L, s3, key, made, prompts = _windows_drive(monkeypatch, "caption_windows_done", 2)
    caps = [L.clip_file("own", "drv1", k, "front", "captions.json") for k in range(2)]
    tags = [L.clip_file("own", "drv1", k, "front", "tags.json") for k in range(2)]
    env, rec = {"AWS_REGION": "us-east-2", "TAGS": "1", **GUARD_ENV}, tmp_path / "rec.txt"
    assert _job(caption, s3, key, tmp_path, env, max_clips=0)[0] == 0 and len(made) == len(prompts) == 2
    monkeypatch.setattr(caption, "load_model", lambda: pytest.fail("the model loaded"))
    made.clear(), prompts.clear()
    before = len(s3.puts)
    assert _job(caption, s3, key, tmp_path, env, record=str(rec), max_clips=0, model=None) == (0, {})
    assert made == prompts == [] and s3.puts[before:] == []
    lines = rec.read_text().splitlines()
    assert "param captions_unchanged 2" in lines and "param captions_checked 0" in lines
    del s3.objects[tags[1]]  # its tags are gone: tagged from the stored caption, which stays
    rc, todo = _job(caption, s3, key, tmp_path, env, max_clips=0)
    assert rc == 0 and made == [] and len(prompts) == 1 and s3.puts[before:] == [tags[1]] and list(todo) == [tags[1]]
    assert json.loads(s3.objects[tags[1]])["source_etag"] == f'"{len(s3.objects[caps[1]])}"'
    doc = json.loads(s3.objects[caps[0]])
    s3.objects[caps[0]] = json.dumps({**doc, "prompt": "another prompt"}).encode()
    assert _job(caption, s3, key, tmp_path, env, max_clips=0)[0] == 0 and made == ["000000-front"]
    made.clear()
    assert _job(caption, s3, key, tmp_path, {**env, "FORCE": "1"}, max_clips=0)[0] == 0
    assert made == ["000000-front", "000001-front"]


def test_a_caption_that_the_same_check_blocked_is_done_and_one_of_a_check_error_runs_again(monkeypatch, tmp_path):
    """Captioning is greedy, so the same setup and check would block the same caption again."""
    caption, L, s3, key, made, _ = _windows_drive(monkeypatch, "caption_windows_blocked", 2)
    caps = [L.clip_file("own", "drv1", k, "front", "captions.json") for k in range(2)]
    env, rec = {"AWS_REGION": "us-east-2", **GUARD_ENV}, tmp_path / "rec.txt"
    first = {caps[0]: "blocked", caps[1]: "error"}
    assert _job(caption, s3, key, tmp_path, env, lambda k, t: first[k], max_clips=0)[0] == 0
    assert all("withheld" in json.loads(s3.objects[c])["clips"][0] for c in caps)
    made.clear()
    before = len(s3.puts)
    assert _job(caption, s3, key, tmp_path, env, record=str(rec), max_clips=0)[0] == 0
    assert made == ["000001-front"] and s3.puts[before:] == [caps[1]]  # the error one only
    assert "param captions_unchanged 1" in rec.read_text().splitlines()
    made.clear()
    assert _job(caption, s3, key, tmp_path, {**env, "FORCE": "1"}, max_clips=0)[0] == 0
    assert made == ["000000-front", "000001-front"]


def test_each_chunk_stores_its_captions_and_the_counts_are_of_the_whole_run(monkeypatch, tmp_path):
    """A store writes before the next chunk starts, so a stop keeps them; --totals counts the run so far."""
    caption, L, s3, key, made, _ = _windows_drive(monkeypatch, "caption_windows_chunks", 3)
    caps = [L.clip_file("own", "drv1", k, "front", "captions.json") for k in range(3)]
    env, totals = {"AWS_REGION": "us-east-2", **GUARD_ENV}, str(tmp_path / "totals.json")
    first, second = tmp_path / "rec1.txt", tmp_path / "rec2.txt"
    rc, _ = _job(caption, s3, key, tmp_path, env, lambda k, t: "blocked", str(first), 0, totals, offset=0, windows=2)
    assert rc == 0 and s3.puts == caps[:2] and f"param warning {caption.ALL_WITHHELD}" in first.read_text()
    rc, _ = _job(caption, s3, key, tmp_path, env, record=str(second), max_clips=0, totals=totals, offset=2, windows=2)
    assert rc == 0 and s3.puts == caps and made == [f"{k:06d}-front" for k in range(3)]
    lines = second.read_text().splitlines()
    assert {"param captions_checked 3", "param captions_withheld 2", "param captions_unchanged 0"} <= set(lines)
    assert not [x for x in lines if x.startswith("param warning")]
    assert json.loads((tmp_path / "text-guardrail.json").read_text()) == dict(zip(caps, ["blocked"] * 2 + ["pass"]))


def _shipped(asm, prefix="PipelineCode") -> dict[str, str]:
    (dep,) = [
        r
        for lid, r in asm.resources("PhysicalAiAutoIngest", "Custom::CDKBucketDeployment").items()
        if lid.startswith(prefix)
    ]
    return {
        p.name: p.read_text(encoding="utf-8")
        for k in dep["Properties"]["SourceObjectKeys"]
        if isinstance(k, str)
        for p in (asm.outdir / f"asset.{k.removesuffix('.zip')}").iterdir()
        if p.is_file()
    }


def _job_env(asm) -> dict[str, str]:
    (jd,) = [
        r
        for lid, r in asm.resources("PhysicalAiAutoIngest", "AWS::Batch::JobDefinition").items()
        if lid.startswith("CaptionJobDef")
    ]
    return {e["Name"]: e["Value"] for e in jd["Properties"]["ContainerProperties"]["Environment"]}


def test_the_setting_gives_the_caption_job_tags_and_the_schema_with_the_extension(default_asm, tmp_path):
    """pipeline/ingest/ holds what tag_schema.py reads, with the deployment's extension as tag_extension.json."""
    from stacks import search_stack

    T = load_module("tag_schema_shipped", ROOT / "containers/search_tags/tag_schema.py")
    files = ("tag_schema.py", Path(T.SCHEMA_FILE).name, f"prompt_{T.PROMPT_VERSION}.txt")
    (downloads,) = re.findall(r"\|\| CODE\+=\(([^)]*)\)", (ROOT / "containers/curation/run_caption.sh").read_text())
    assert set(downloads.split()) == {*files, "tag_extension.json"}, downloads
    ext = tmp_path / "tags.extension.yaml"
    ext.write_text("fields:\n  x_site_zone: {kind: enum, description: where on the site, values: {gate: the gate}}\n")
    asm = cfn.synth(config=f'[stages.captions]\ntags = true\n[stages.search]\ntags_extension = "{ext}"\n')
    assert _job_env(asm)["TAGS"] == "1"
    shipped = _shipped(asm)
    for f in files:
        assert shipped[f] == (ROOT / "containers/search_tags" / f).read_text(encoding="utf-8"), f
    assert shipped["tag_extension.json"] == search_stack.tag_extension(str(ext))
    assert "x_site_zone" in shipped["tag_extension.json"]
    assert "TAGS" not in _job_env(default_asm)
    assert not {"tag_schema.py", "tag_extension.json"} & set(_shipped(default_asm))
    # the marker of the deploy guard (bin/lib/checklist.py CHANGES): only with the setting
    names = [
        {r["Properties"]["Name"] for r in a.resources("PhysicalAiAutoIngest", "AWS::SSM::Parameter").values()}
        for a in (asm, default_asm)
    ]
    assert "/pai-auto/ingest/caption-tags" in names[0] and "/pai-auto/ingest/caption-tags" not in names[1]


def test_the_tag_rules_name_no_age_or_health_of_a_person():
    """Both tag writers also tag PhysicalAI-AV clips, whose licence (clause 4.5(a)) forbids labelling the age or health
    of a person."""
    T = load_module("tag_schema_rules", ROOT / "containers/search_tags/tag_schema.py")
    rules = T.prompt(T.load(T.SCHEMA_FILE, extension={}))
    assert "tag_has_vulnerable_road_users" in rules
    assert not re.findall(r"child|wheelchair", rules, re.IGNORECASE)


@pytest.mark.parametrize(
    "ctx,err",
    [
        ({"captionTags": "true", "search": "true", "searchTags": "true"}, "both write <camera>.tags.json"),
        ({"captionTags": "true", "autoCaption": "false"}, "needs the caption job"),
    ],
)
def test_the_two_writers_of_the_tags_files_exclude_each_other(ctx, err):
    """The caption job and the Bedrock tags Lambda write the same <camera>.tags.json."""
    with pytest.raises(RuntimeError, match=err):
        cfn.synth(ctx)

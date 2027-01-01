"""The rollout judge's agreement check with people (scripts/flywheel/judge_check.py, bin/flywheel.py judge-*,
lib/rollout_judge.py). Offline, on made-up labels and outcomes."""

import hashlib
import json
import time

import pytest

from aws_fakes import FakeAws, ulid_run
from helpers import ROOT, load_module
from test_flywheel import ListStore
from test_run_catalog import rc

from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import rollout_judge as rj
from pipeline_cli.lib.reader import Reader
from stacks import layout as L

JC = load_module("judge_check_test", ROOT / "scripts/flywheel/judge_check.py")
AG = JC.AG
REGION, BUCKET = "us-east-2", "gpu-bucket"
BATCH = ulid_run(90)
LAUNCHES = [ulid_run(91 + i) for i in range(10)]
CRIT = {
    "version": 1,
    "min_items": 50,
    "min_fails": 20,
    "min_passes": 20,
    "min_scenes": 5,
    "min_stratum": 10,
    "min_family": 20,
    "fail_recall": 0.6,
    "pass_recall": 0.6,
    "inconclusive": 0.2,
}  # nosec B105  # limits, no secret
SAMPLE_ENV = {"SOURCE": f"alpasim-batch/{BATCH}", "N": "20", "SEED": "7", "NAME": "judge"}


def _batch() -> dict:
    """10 NVIDIA scenes of 6 rollouts, the first a scorer fail; two rollouts are excluded (no video, an error)."""
    put, runs = {}, []
    for i, lrid in enumerate(LAUNCHES):
        clip, folder = f"clipgt-s{i:02d}", L.run_prefix("alpasim", lrid, "artifacts")
        rows, outputs = [], []
        for r in range(6):
            fail = r == 0
            rows.append(
                {
                    "clipgt_id": clip,
                    "rollout_id": f"r{r}",
                    "status": "fail" if fail else "pass",
                    "metrics": {"collision_at_fault": float(fail), "offroad": 0.0},
                    **({"error": True} if (i, r) == (1, 4) else {}),
                }
            )
            if (i, r) != (0, 5):
                name = f"{clip}_r{r}_camera_front_wide_120fov_default.mp4"
                outputs.append(
                    {
                        "name": f"video:{clip}/r{r}/{name}",
                        "sha256": hashlib.sha256(f"{lrid}{r}".encode()).hexdigest(),
                        "uri": f"s3://{BUCKET}/{folder}videos/{clip}/r{r}/{name}",
                    }
                )
        runs.append(
            {
                "n": i,
                "run_id": lrid,
                "status": "OK",
                "scene": clip,
                "scenario": f"s{i:02d}",
                "driver": "alpamayo1_5",
                "repeat": 1,
                "per_rollout": rows,
                "record": {"scene_has_map": "1"},
                "s3": f"s3://{BUCKET}/{folder}",
            }
        )
        put[folder + "run.json"] = {"stage": "alpasim", "run_id": lrid, "status": "SUCCEEDED", "outputs": outputs}
        put[folder + "aggregate/results-summary.json"] = {"rollouts": rows, "metrics_results": [{"x": 1}]}
    bf = L.run_prefix("alpasim-batch", BATCH, "artifacts")
    put[bf + "run.json"] = {"stage": "alpasim-batch", "run_id": BATCH, "params": {}, "scenarios": []}
    put[bf + "runs.json"] = runs
    return put


@pytest.fixture
def launcher(monkeypatch):
    mod = load_module("flywheel_judge_launcher_test", ROOT / "bin/flywheel.py")
    mod.RC = rc  # so that the store's exceptions match
    monkeypatch.setattr(mod, "contract", lambda component, key, region: BUCKET)
    return mod


@pytest.fixture
def store() -> ListStore:
    s = ListStore(server_time=time.time())
    s.objects.update({k: (json.dumps(v).encode(), '"x"', None) for k, v in _batch().items()})
    return s


def _run(launcher, store, verb: str, env: dict, capsys) -> tuple:
    code = launcher.main([verb], {"REGION": REGION, **env}, lambda bucket, region: store)
    out = capsys.readouterr()
    got = {k: out.out.split(f"{k}=", 1)[1].split()[0] for k in ("RUN_ID", "DATASET_REF") if f"{k}=" in out.out}
    return code, out.out + out.err, got


def _sample(launcher, store, capsys) -> tuple:
    code, out, got = _run(launcher, store, "judge-sample", SAMPLE_ENV, capsys)
    assert code == 0, out
    key = L.run_prefix(JC.SAMPLE, got["RUN_ID"], "artifacts") + JC.SAMPLE_FILE
    return f"{JC.SAMPLE}/{got['RUN_ID']}", json.loads(store.objects[key][0]), out


def test_the_sample_is_seeded_stratified_split_by_scene_and_never_draws_an_excluded_rollout(launcher, store, capsys):
    """The scorer fails are drawn above their share. The plan prints no stratum count. A judge run of the sample
    judges exactly its rollouts."""
    docs = {k: json.loads(v[0]) for k, v in store.objects.items() if k.endswith(".json")}
    got = JC.CORE.items(f"alpasim-batch/{BATCH}", docs.get, {"alpamayo1_5": "qwen-vl"}, cap=False)
    scene_of = {f"alpasim/{lrid}": f"clipgt-s{i:02d}" for i, lrid in enumerate(LAUNCHES)}
    one, again = (JC.sample(got, 20, 7, scene_of) for _ in range(2))
    assert one == again and JC.sample(got, 20, 8, scene_of)["items"] != one["items"]
    picked = {(x["item"]["launch"], x["item"]["rollout"]) for x in one["items"]}
    assert len(picked) == 20 and not picked & {(f"alpasim/{LAUNCHES[0]}", 5), (f"alpasim/{LAUNCHES[1]}", 4)}
    assert [(s["status"], s["population"], s["drawn"]) for s in one["strata"]] == [("fail", 10, 10), ("pass", 48, 10)]
    parts = {}
    for x in one["items"]:
        parts.setdefault(x["scene"], set()).add(x["part"])
    assert all(len(p) == 1 for p in parts.values()) and len(one["scenes"]["dev"]) == int(JC.DEV_SHARE * len(parts))

    code, out, _ = _run(launcher, store, "judge-sample", {**SAMPLE_ENV, "DRY_RUN": "1"}, capsys)
    assert code == 0 and "sample     20 rollouts in 2 strata" in out and "population 58 of 60" in out, out
    assert not [k for k in store.puts if JC.SAMPLE in k] and " 48" not in out  # no stratum count
    ref, doc, _ = _sample(launcher, store, capsys)
    assert [x["id"] for x in doc["items"]] == [x["id"] for x in one["items"]]
    assert doc["items"][0]["facts"]["sources"] == ["physicalai-av"]  # for the erase (cycle._facts)
    docs = {k: json.loads(v[0]) for k, v in store.objects.items() if k.endswith(".json")}
    judged = JC.CORE.items(ref, docs.get, {})
    assert {(e["item"]["launch"], e["item"]["rollout"]) for e in judged["items"]} == picked
    code, out, _ = _run(launcher, store, "judge-sample", {**SAMPLE_ENV, "SOURCE": f"flywheel-mine/{BATCH}"}, capsys)
    assert code == 2 and "no sample of the rollouts" in out
    with pytest.raises(JC.Refused):  # one judge run judges at most MAX_ROLLOUTS
        JC.check_n_seed(JC.CORE.MAX_ROLLOUTS + 1, 7)


def test_labels_keep_every_label_and_a_changed_one_is_revised(launcher, store, capsys, tmp_path):
    """The blind labels file holds item IDs and videos only, and the plan counts no outcome."""
    ref, doc, _ = _sample(launcher, store, capsys)
    a, b = doc["items"][0]["id"], doc["items"][1]["id"]
    blank = [
        json.loads(x)
        for x in store.objects[L.run_prefix(JC.SAMPLE, ref.split("/")[1], "artifacts") + JC.TEMPLATE_FILE][0]
        .decode()
        .splitlines()
    ]
    assert [set(x) for x in blank] == [{"item", "video", "outcome", "mode", "fault"}] * 20
    assert [x["item"] for x in blank] == [x["id"] for x in doc["items"]]
    n = len(store.puts)
    code, out, _ = _run(
        launcher,
        store,
        "judge-labels",
        {"SAMPLE_RUN": ref, "LABELS": f"{a}:pass {b}:cannot-tell", "DRY_RUN": "1"},
        capsys,
    )
    assert code == 0 and len(store.puts) == n and "labels     2 rows" in out and "pass" not in out.split("labels")[-1]
    filled = tmp_path / "labels.jsonl"
    filled.write_text("".join(json.dumps({**x, "outcome": "pass" if x["item"] == a else None}) + "\n" for x in blank))
    code, out, got = _run(launcher, store, "judge-labels", {"SAMPLE_RUN": ref, "LABELS_FILE": str(filled)}, capsys)
    assert code == 0 and got["DATASET_REF"].startswith("verifier-labels/judge@v001#sha256:"), out
    assert "labels     1 rows" in out
    code, out, got = _run(
        launcher, store, "judge-labels", {"SAMPLE_RUN": ref, "LABELS": f"{a}:fail:collision:ego {b}:pass"}, capsys
    )
    assert code == 0 and "changed 1" in out, out
    rows = [
        json.loads(x)
        for x in store.objects[L.dataset_prefix(JC.KIND, "judge", 2) + "manifest.jsonl"][0].decode().splitlines()
    ]
    assert {r["id"]: (r["human"]["outcome"], r["revised"]) for r in rows} == {a: ("fail", True), b: ("pass", False)}
    assert all(r["kind"] == JC.ROW_KIND and r["sample_run"] == ref and "drive_ids" in r for r in rows)
    for words, why in (
        (f"{a}:fail", "needs its mode"),
        (f"{a}:fail:collision:not-ego", "is a pass"),
        ("0123456789ab:pass", "no rollout of the sample"),
    ):
        code, out, _ = _run(launcher, store, "judge-labels", {"SAMPLE_RUN": ref, "LABELS": words}, capsys)
        assert code == 2 and why in out, out


def _doc_rows():
    """12 scenes (two dev) of 10 rollouts, half scorer fails; in each stratum 4 of 5 labels agree with the scorers."""
    scenes, per, family = 12, 10, "qwen-vl"
    items, rows = [], []
    for j in range(scenes):
        launch = f"alpasim/{ulid_run(200 + j)}"
        for k in range(per):
            item = {"launch": launch, "rollout": k, "video_sha256": f"{j:032x}{k:032x}"}
            status = "fail" if k < per // 2 else "pass"
            human = status if k % 5 else ("pass" if status == "fail" else "fail")
            x = {
                "id": JC.item_id(item),
                "part": "dev" if j < 2 else "holdout",
                "scene": f"clipgt-{j}",
                "stratum": {"status": status, "family": family},
                "item": item,
            }
            items.append(x)
            rows.append(
                {
                    "kind": JC.ROW_KIND,
                    "id": x["id"],
                    "item": item,
                    "human": {"outcome": human, "mode": "collision" if human == "fail" else None, "fault": None},
                    "revised": False,
                }
            )
    strata = [
        {"status": s, "family": family, "population": p, "drawn": scenes * per // 2}
        for s, p in (("fail", 60), ("pass", 540))
    ]
    return {"items": items, "strata": strata, "seed": 7}, rows


def _judge(rows, wrong=()):
    """judge_rows that agree with each label, but the opposite on `wrong` IDs."""
    out = {}
    for r in rows:
        o = r["human"]["outcome"]
        o = ("pass" if o == "fail" else "fail") if r["id"] in wrong else o
        out[(r["item"]["launch"], r["item"]["rollout"])] = {
            "status": "judged",
            "outcome": o,
            "mode": "collision" if o == "fail" else None,
            "fault": None,
            "key": "k" + r["id"],
            "item": r["item"],
        }
    return out


def test_the_agreement_reads_the_holdout_only_and_gates_each_scorer_status_stratum():
    """Inconclusive counts against coverage, and an abstention on a human fail is a miss."""
    doc, rows = _doc_rows()
    rows[21]["revised"] = True  # a holdout row: a human fail of a scorer fail
    got = JC.evaluate(doc, rows, _judge(rows), CRIT)
    c = got["counts"]
    assert (c["labelled"], c["dev_left_out"], c["revised_left_out"], c["answered"]) == (120, 20, 1, 99)
    assert got["verdict"] == "PASS" and got["covered_families"] == ["qwen-vl"], got["checks"]
    assert got["weighted"]["accuracy"] == pytest.approx(1.0) and got["weighted"]["kappa"] == pytest.approx(1.0)
    held = [r for r in rows if r["id"] in {x["id"] for x in doc["items"] if x["part"] == "holdout"}]
    judged = _judge(rows)
    judged[(held[0]["item"]["launch"], held[0]["item"]["rollout"])]["outcome"] = "inconclusive"
    got = JC.evaluate(doc, rows, judged, CRIT)
    w = got["weighted"]
    assert got["counts"]["inconclusive"] == 1 and w["accuracy"] == pytest.approx(1.0) and w["coverage_accuracy"] < 1
    judged[(held[0]["item"]["launch"], held[0]["item"]["rollout"])] = {
        "status": "excluded",
        "excluded": "over-limit",
        "item": held[0]["item"],
    }
    with pytest.raises(JC.Refused, match="over-limit"):
        JC.evaluate(doc, rows, judged, CRIT)
    assert JC.evaluate(doc, rows, _judge(rows), {**CRIT, "min_items": 200})["verdict"] == "INSUFFICIENT_EVIDENCE"
    missed = {
        r["id"]
        for r in held
        if r["human"]["outcome"] == "fail"
        and next(x for x in doc["items"] if x["id"] == r["id"])["stratum"]["status"] == "pass"
    }
    got = JC.evaluate(doc, rows, _judge(rows, missed), CRIT)
    bad = [x for x in got["checks"] if x["state"] == "FAIL"]
    assert got["verdict"] == "FAIL" and [(x["check"], x["stratum"]) for x in bad] == [("fail_recall", "pass")]
    text = JC.lines(got)  # R-CONF: no n of a stratum's recall, which is a count by outcome
    assert all("rate" not in line and "0." not in line for line in text)
    assert [line for line in text if "]:" in line] and not [line for line in text if "]:" in line and "(n " in line]
    # 15 inconclusive of 39 human fails: under the pooled limit (15 of 99), but the stratum's fail recall misses
    judged = _judge(rows)
    for r in [
        r
        for r in held
        if r["human"]["outcome"] == "fail"
        and not r["revised"]
        and next(x for x in doc["items"] if x["id"] == r["id"])["stratum"]["status"] == "fail"
    ][:15]:
        judged[(r["item"]["launch"], r["item"]["rollout"])]["outcome"] = "inconclusive"
    got = JC.evaluate(doc, rows, judged, CRIT)
    assert [(x["check"], x.get("stratum")) for x in got["checks"] if x["state"] == "FAIL"] == [("fail_recall", "fail")]
    inc = next(x for x in got["checks"] if x["check"] == "inconclusive")
    assert got["verdict"] == "FAIL" and inc["state"] == "PASS"
    # a drawn stratum without holdout rows is no evidence, not left out
    unscored = {"status": "unscored", "family": "qwen-vl", "population": 3, "drawn": 3}
    got = JC.evaluate({**doc, "strata": [*doc["strata"], unscored]}, rows, _judge(rows), CRIT)
    assert got["verdict"] == "INSUFFICIENT_EVIDENCE" and {
        x["state"] for x in got["checks"] if x.get("stratum") == "unscored"
    } == {"INSUFFICIENT_EVIDENCE"}
    assert AG.kappa(20, 5, 10, 15) == pytest.approx(0.4)
    pairs = [(True, True)] * 20 + [(True, False)] * 5 + [(False, True)] * 10 + [(False, False)] * 15
    lo, hi = AG.kappa_interval(pairs, 1)
    assert lo < 0.4 < hi


def _judge_run(store, rid, sample_ref, rows, revision="1" * 40, contract="c" * 64):
    folder = L.run_prefix("rollout-judge", rid, "artifacts")
    store.objects[folder + "run.json"] = (
        json.dumps(
            {
                "stage": "rollout-judge",
                "run_id": rid,
                "params": {
                    "source_run": sample_ref,
                    "judge_model": "nvidia/Cosmos-Reason2-8B",
                    "judge_revision": revision,
                    "rollout_judge_contract": contract,
                    "judge_family": "qwen-vl",
                },
            }
        ).encode(),
        '"x"',
        None,
    )
    store.objects[folder + "outcomes.jsonl"] = ("\n".join(json.dumps(r) for r in rows).encode(), '"x"', None)


def test_a_holdout_keeps_its_criteria_and_an_approval_binds_the_judge_version(
    launcher, store, capsys, tmp_path, monkeypatch
):
    """A holdout drawn again under another name keeps its criteria too. The report's UI data is confidential, fail closed."""
    ref, doc, _ = _sample(launcher, store, capsys)
    words = " ".join(
        f"{x['id']}:{'fail:collision' if x['stratum']['status'] == 'fail' else 'pass'}" for x in doc["items"]
    )
    code, out, got = _run(launcher, store, "judge-labels", {"SAMPLE_RUN": ref, "LABELS": words}, capsys)
    assert code == 0, out
    jr = ulid_run(300)
    _judge_run(
        store,
        jr,
        ref,
        [
            {
                "status": "judged",
                "item": x["item"],
                "key": "k" * 64,
                "outcome": "fail" if x["stratum"]["status"] == "fail" else "pass",
            }
            for x in doc["items"]
        ],
    )
    crit = tmp_path / "c.yaml"
    crit.write_text("judge_criteria:\n" + "".join(f"  {k}: {v}\n" for k, v in CRIT.items()))
    env = {"LABELS": got["DATASET_REF"], "JUDGE_RUN": f"rollout-judge/{jr}", "CRITERIA": str(crit)}
    code, out, saved = _run(launcher, store, "judge-agreement", env, capsys)
    assert code == 0 and "verdict    INSUFFICIENT_EVIDENCE" in out and "contracts scored on this holdout: 1" in out, out
    report = json.loads(store.objects[L.run_prefix(JC.AGREEMENT, saved["RUN_ID"], "artifacts") + JC.AGREEMENT_FILE][0])
    assert report["criteria"]["sha256"] == hashlib.sha256(crit.read_bytes()).hexdigest()
    other = tmp_path / "d.yaml"
    other.write_text(crit.read_text().replace("min_items: 50", "min_items: 10"))
    code, out, _ = _run(launcher, store, "judge-agreement", {**env, "CRITERIA": str(other), "DRY_RUN": "1"}, capsys)
    assert code == 2 and "keeps its criteria" in out, out
    assert report["holdout"]["sha256"] == JC.holdout_key(doc)
    code, out, again = _run(launcher, store, "judge-sample", {**SAMPLE_ENV, "NAME": "judge2"}, capsys)
    assert code == 0, out
    code, out, got2 = _run(
        launcher, store, "judge-labels", {"SAMPLE_RUN": f"{JC.SAMPLE}/{again['RUN_ID']}", "LABELS": words}, capsys
    )
    assert code == 0, out
    batch_judge = ulid_run(302)
    _judge_run(store, batch_judge, f"alpasim-batch/{BATCH}", [])
    code, out, _ = _run(
        launcher,
        store,
        "judge-agreement",
        {
            "LABELS": got2["DATASET_REF"],
            "CRITERIA": str(other),
            "JUDGE_RUN": f"rollout-judge/{batch_judge}",
            "DRY_RUN": "1",
        },
        capsys,
    )
    assert code == 2 and "keeps its criteria" in out, out

    view = rj.agreement_view(Reader(FakeAws(gpu={k: v[0] for k, v in store.objects.items()})), saved["RUN_ID"])
    assert view["confidential"] is True and view["approve"] is None  # NVIDIA scenes; INSUFFICIENT_EVIDENCE
    monkeypatch.setattr(rj, "sample_confidential", lambda _reader, _doc: False)
    akey = L.run_prefix(JC.AGREEMENT, saved["RUN_ID"], "artifacts") + JC.AGREEMENT_FILE
    objects = {k: v[0] for k, v in store.objects.items()}
    objects[akey] = json.dumps({**report, "verdict": "PASS"}).encode()
    view = rj.agreement_view(Reader(FakeAws(gpu=objects)), saved["RUN_ID"])
    assert view["confidential"] is False and "registry approve rollout-judge" in view["approve"]
    del objects[L.run_prefix(JC.SAMPLE, ref.split("/")[1], "artifacts") + JC.SAMPLE_FILE]
    assert rj.agreement_view(Reader(FakeAws(gpu=objects)), saved["RUN_ID"])["confidential"] is True  # fail closed

    rec = {"stage": JC.AGREEMENT, "run_id": saved["RUN_ID"]}
    assert launcher.FW.evidence_verdict(JC.AGREEMENT, rec, {**report, "verdict": "PASS"}) == "PASS"
    comp = {"name": "rollout-judge", "pins": ["R2_REV"], "contract": "rollout_judge/contract.json", "artefact": None}
    evidence = {"run": f"{JC.AGREEMENT}/{saved['RUN_ID']}", "verdict": "PASS"}
    key = JC.judge_version(launcher.SPEC, report["judge"])
    record = {"agreement": {"judge": report["judge"]}}
    assert "other" not in launcher.bind(comp, evidence, record, key)
    assert "another judge version" in launcher.bind(comp, evidence, record, "e" * 64)["other"]
    batch = {"run": f"alpasim-batch/{BATCH}", "verdict": "PASS"}  # it measured the Policy, not the judge
    assert "agreement check" in launcher.bind(comp, batch, {}, key, key)["other"]


def test_a_review_s_labels_count_apart_from_the_blind_labels_and_never_in_the_verdict(
    launcher, store, capsys, tmp_path
):
    """A review's labels are biased: the reviewer saw the mining result."""
    ref, doc, _ = _sample(launcher, store, capsys)
    words = " ".join(f"{x['id']}:pass" for x in doc["items"])
    code, out, got = _run(launcher, store, "judge-labels", {"SAMPLE_RUN": ref, "LABELS": words}, capsys)
    assert code == 0, out
    jr, items = ulid_run(310), [x["item"] for x in doc["items"]]
    _judge_run(store, jr, ref, [{"status": "judged", "item": i, "key": "k" * 64, "outcome": "fail"} for i in items])
    crit = tmp_path / "c.yaml"
    crit.write_text("judge_criteria:\n" + "".join(f"  {k}: {v}\n" for k, v in CRIT.items()))
    env = {"LABELS": got["DATASET_REF"], "JUDGE_RUN": f"rollout-judge/{jr}", "CRITERIA": str(crit), "DRY_RUN": "1"}
    code, out, _ = _run(launcher, store, "judge-agreement", env, capsys)
    verdict = next(line for line in out.splitlines() if "verdict    " in line).removeprefix("[dry-run] ")
    rv = ulid_run(311)
    none = {"mode": None, "fault": None, "video_s": None, "note": None, "trigger": None}
    labels = [
        {**none, "key": "clipgt-a", **{k: items[0][k] for k in ("launch", "rollout")}, "outcome": "fail"},
        {**none, "key": "clipgt-a", **{k: items[1][k] for k in ("launch", "rollout")}, "outcome": "pass"},
        {**none, "key": "clipgt-b", "launch": f"alpasim/{ulid_run(312)}", "rollout": 0, "outcome": "fail"},
        {**none, "key": "clipgt-b", "launch": f"alpasim/{ulid_run(312)}", "rollout": 1, "outcome": "cannot-tell"},
    ]
    labels[0]["mode"] = labels[2]["mode"] = "collision"
    review = json.dumps({"v": 1, "labels": labels}).encode()
    store.objects[L.run_prefix("flywheel-review", rv, "artifacts") + "review.json"] = (review, '"x"', None)
    del env["DRY_RUN"]
    code, out, saved = _run(launcher, store, "judge-agreement", {**env, "REVIEW_RUN": f"flywheel-review/{rv}"}, capsys)
    assert code == 0 and verdict in out, out
    line = (
        f"review     flywheel-review/{rv}: 2 rollout(s) with a review label that the judge judged, out of the verdict"
    )
    assert line in out and "cannot tell 1, not judged 1" in out
    report = json.loads(store.objects[L.run_prefix(JC.AGREEMENT, saved["RUN_ID"], "artifacts") + JC.AGREEMENT_FILE][0])
    r = report["review"]
    assert (r["labels"], r["blind"], r["in_verdict"], "saw the mining result" in r["bias"]) == (
        "review",
        False,
        False,
        True,
    )
    assert [(r["measures"][m]["k"], r["measures"][m]["n"]) for m in ("fail_recall", "pass_recall")] == [(1, 1), (0, 1)]


def test_the_labelling_data_holds_the_judge_back_until_the_save_and_is_confidential_on_nvidia_scenes(
    launcher, store, capsys, monkeypatch
):
    """A sample of NuRec scenes of operator data is not confidential."""
    ref, doc, _ = _sample(launcher, store, capsys)
    a = doc["items"][0]
    assert _run(launcher, store, "judge-labels", {"SAMPLE_RUN": ref, "LABELS": f"{a['id']}:pass"}, capsys)[0] == 0
    jr = ulid_run(301)
    _judge_run(
        store,
        jr,
        ref,
        [{"status": "judged", "item": a["item"], "outcome": "fail", "mode": "stall", "fault": "ego", "key": "k" * 64}],
    )
    reader = Reader(FakeAws(gpu={k: v[0] for k, v in store.objects.items()}))
    got = rj.labels_view(reader, ref, f"rollout-judge/{jr}")
    by = {x["id"]: x for x in got["items"]}
    assert by[a["id"]]["reveal"] == {
        "scorers": a["stratum"]["status"],
        "judge": {"outcome": "fail", "mode": "stall", "fault": "ego"},
    }
    assert all(
        "reveal" not in x and set(x) == {"id", "part", "video", "label", "revised"}
        for i, x in by.items()
        if i != a["id"]
    )
    assert got["labels"]["version"] == "v001" and got["confidential"] is True
    assert got["layout"]["never"] == JC.contract()["layout"]["never"]  # it hides the scorers' metrics table
    monkeypatch.setattr(lib_bench, "nurec_confidential", lambda _reader, run_id, rec=None: False)
    assert rj.sample_confidential(reader, {"items": [{"scene": f"nurec:{BATCH}"}]}) is False
    assert rj.sample_confidential(reader, {"items": [{"scene": f"nurec:{BATCH}"}, {"scene": "clipgt-s01"}]}) is True

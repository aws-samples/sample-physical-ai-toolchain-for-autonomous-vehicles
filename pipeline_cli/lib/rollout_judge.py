"""The rollout judge for the CLI and UI: the `launch rollout-judge` plan, a run's rows, the agreement with people.
Reads only. The rules are scripts/rollout_judge/core.py (the GPU host runs it too) and scripts/flywheel/judge_check.py.
R-CONF: plan() and plan_lines() give counts and names only; the *_view() rows can be confidential, no CLI prints them.
"""

from __future__ import annotations

import json
import re

from pipeline_cli.core import aws as core_aws, hints, mask, repo
from pipeline_cli.core.errors import BadKey, NotFound
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import cache as lib_cache

CORE = repo.load("scripts/rollout_judge/core.py")
JC = repo.load("scripts/flywheel/judge_check.py")
DV = repo.load("scripts/dataset_version.py")
layout = repo.layout()
STAGE = "rollout-judge"
REVIEW = "flywheel-review"  # the --review-run of an agreement check
FILL_MARKERS = "cache-fill/markers/"  # scripts/cache_fill.sh: <key>@<rev> of each filled model
# The text guardrail of the milestone notes, read from the shared cache (repo ID, manifest key)
GUARD_MODEL, GUARD_KEY = "nvidia/Cosmos-Guardrail1", "cosmos_guardrail1"


def _read(reader):
    """core.py's read(key): a JSON document of the artifacts bucket, or None (missing or unreadable)."""

    def read(key: str):
        reader.check_key("gpu", key)
        doc = reader.read_json("gpu", key, max_bytes=CORE.READ_MAX)
        return None if isinstance(doc, dict) and doc.get("_unreadable") else doc

    return read


def _pins() -> dict:
    return repo.load("stacks/pins.py").env()


def reuse_keys(reader, runs: int = CORE.REUSE_RUNS) -> set:
    """The keys that the runner reuses: the judged_keys of the newest `runs` judge runs that have a summary.json."""
    out: set = set()
    seen = 0
    for _, prefix in sorted(reader.run_folders_listed("gpu", STAGE)["folders"], reverse=True):
        if seen >= runs:
            break
        doc = _read(reader)(prefix + CORE.SUMMARY_FILE)
        keys = doc.get("judged_keys") if isinstance(doc, dict) else None
        if not isinstance(keys, list):
            continue
        seen += 1
        out |= {k for k in keys if isinstance(k, str) and CORE.HEX64.fullmatch(k)}
    return out


def cached(reader, model: str, revision: str) -> bool | None:
    """Whether the shared cache holds the model at its revision (a fill marker); None when the markers do not list."""
    keys = [k for k, e in lib_cache.manifest()["models"].items() if e["repo_id"] == model and e["revision"] == revision]
    try:
        names = {
            o["key"][len(FILL_MARKERS) :]
            for o in reader.list_prefix("gpu", FILL_MARKERS, delimiter=False, ttl=30)["objects"]
        }
    except Exception:  # noqa: BLE001  (a plan line: the runner checks the cache itself and stops without the model)
        return None
    return any(f"{k}@{revision}" in names for k in keys)


def plan(reader, source: str, options: dict) -> dict:
    """The plan of a judge run of SOURCE_RUN: core.plan's counts and what the run uses.
    BadKey for a source that cannot be read."""
    pins = _pins()
    model, rev = pins["PIN_ROLLOUT_JUDGE_MODEL_ID"], pins["PIN_R2_REV"]
    family = pins["PIN_ROLLOUT_JUDGE_FAMILY"]
    most = options.get("MAX_ROLLOUTS")
    try:
        got = CORE.items(source, _read(reader), CORE.families(pins["PIN_POLICY_FAMILIES"]), int(most) if most else None)
    except CORE.Refused as e:
        raise BadKey(f"--source-run: {mask.for_terminal(str(e))}") from None
    contract = CORE.load_contract()
    csha, lsha = CORE.sha256_file(CORE.CONTRACT_PATH), CORE.sha256_file(CORE.LOCK_PATH)
    votes = int(options.get("VOTES") or contract["votes"]["n"])
    run = CORE.settings(votes, options.get("MILESTONES") or "auto", options.get("ORDER_CHECK") == "1")
    keys = [CORE.cache_key(e["item"]["video_sha256"], model, rev, csha, lsha, run) for e in got["items"]]
    reuse = reuse_keys(reader) if options.get("REUSE", "1") != "0" else set()
    out = CORE.plan(got, keys, reuse)
    out.update(
        model=model,
        revision=rev,
        cached=cached(reader, model, rev),
        guard_revision=pins["PIN_GUARDRAIL1_REV"],
        guard_cached=cached(reader, GUARD_MODEL, pins["PIN_GUARDRAIL1_REV"]),
        milestones=options.get("MILESTONES") or "auto",
        contract=csha,
        prompt_revision=contract["prompt_revision"],
        votes=votes,
        fps=contract["frames"]["fps"],
        panels=sorted(contract["layout"]["panels"]),
        judge_family=family,
        warnings=sorted({(w, f) for f in out["policy_families"] for w in (CORE.family_warning(family, f),) if w}),
    )
    return out


def plan_lines(p: dict) -> list[str]:
    """The plan's lines (counts and names only)."""
    ex = ", ".join(f"{k} {n}" for k, n in sorted(p["excluded"].items()))
    nr = ", ".join(f"{k} {n}" for k, n in sorted(p["not_read"].items()))
    cache = {
        True: "shared cache: present",
        False: f"shared cache: MISSING ({hints.cmd('cache fill')}; the run stops without it)",
        None: "shared cache: not read",
    }[p["cached"]]
    lines = [
        f"source     {p['source']}: {p['launches']} launches, {p['rollouts']} rollouts"
        + (f"; launches not read: {nr}" if nr else ""),
        f"judge      {p['judge']} rollouts; reuse {p['reuse']} (same key)" + (f"; excluded {ex}" if ex else ""),
        f"model      {p['model']} @ {p['revision'][:12]} ({cache})",
    ]
    if p.get("milestones", "auto") != "off":
        fill = hints.cmd("cache fill", models=GUARD_KEY, fill="models")  # the model only, no image build
        guard = {
            True: "shared cache: present",
            False: f"shared cache: MISSING: every milestone note is emptied; {fill}",
            None: "shared cache: not read",
        }[p.get("guard_cached")]
        lines.append(
            f"text check nvidia/Cosmos-Guardrail1 @ {p['guard_revision'][:12]} on the milestone notes, before the "
            f"upload ({guard})"
        )
    lines += [
        f"contract   {p['contract'][:12]} (prompt revision {p['prompt_revision']}; {p['votes']} votes; "
        f"{p['fps']:g} fps; {' + '.join(p['panels'])} panels, the metrics table never)",
    ]
    for w, f in p["warnings"]:
        what = "is built on the judge's model family" if w == CORE.SAME_FAMILY else "has no recorded family"
        drivers = "a policy" if f == "unknown" else f"the {f} policy"
        lines.append(f"WARNING    {w}: {drivers} {what}. Advisory; the agreement check scores each family apart")
    lines.append(f"estimate   about {p['estimate_min']} min of GPU time; not measured")
    lines.append("advisory   the outcomes never change a verdict (scripts/flywheel/metric_contract.json rollout_judge)")
    return [mask.for_terminal(x) for x in lines]


def judge_view(reader, run_id: str) -> dict:
    """The rows of one judge run (outcomes.jsonl); by_item: the index of each row not excluded, by "<launch>#<rollout>".
    confidential: lineage_confidential, fail closed. NotFound without outcomes.jsonl."""
    doc = reader.run_json("gpu", STAGE, run_id)
    base = reader.run_base("gpu", STAGE, run_id)
    key = base + CORE.OUTCOMES_FILE
    if reader.head("gpu", key) is None:
        raise NotFound(f"{STAGE}/{run_id}: no {CORE.OUTCOMES_FILE} (a run that has not ended?)")
    got = reader.text("gpu", key, False)  # the first TEXT_MAX bytes (a run of JUDGE_MAX_ROLLOUTS rows fits)
    if got["truncated"]:
        raise BadKey(f"{STAGE}/{run_id}: {CORE.OUTCOMES_FILE} is larger than one read")
    rows = []
    for line in got["text"].splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("status") in CORE.STATUSES and isinstance(row.get("item"), dict):
            rows.append(row)
    summary = _read(reader)(base + CORE.SUMMARY_FILE)
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    return {
        "run": f"{STAGE}/{run_id}",
        "source": params.get("source_run"),
        "tier": "advisory",
        "contract": params.get("rollout_judge_contract"),
        "summary": summary if isinstance(summary, dict) else None,
        "rows": rows,
        "by_item": {
            f"{r['item'].get('launch')}#{r['item'].get('rollout')}": i
            for i, r in enumerate(rows)
            if r["status"] != "excluded"
        },
        "confidential": lib_bench.lineage_confidential(reader, STAGE, run_id, doc),
    }


# --- the agreement check with people (scripts/flywheel/judge_check.py) ---
def _run(ref: str | None, stage: str, what: str) -> str:
    """<stage>/<run-id> of a reference of one stage (a bare run ID too). BadKey for any other."""
    try:
        got, rid = layout.parse_run_ref(ref or "", stage)
    except ValueError as e:
        raise BadKey(f"{what}: {e}") from None
    return f"{got}/{rid}"


def sample_request(batch: str, n: int, seed: int, name: str) -> dict[str, str]:
    """The env of bin/flywheel.py judge-sample.
    BadKey for what it refuses: a run of another stage (not a sample of the gated rollouts), a bad n, seed or name."""
    try:
        stage, rid = layout.parse_run_ref(batch)
    except ValueError as e:
        raise BadKey(f"BATCH: {e}") from None
    if stage not in JC.SOURCES:
        raise BadKey("BATCH: an alpasim-batch or alpasim run as <stage>/<run-id>")
    try:
        JC.check_n_seed(n, seed)
        layout.dataset_prefix(JC.KIND, name, 1)
    except (JC.Refused, ValueError) as e:
        raise BadKey(str(e)) from None
    return {"SOURCE": f"{stage}/{rid}", "N": str(n), "SEED": str(seed), "NAME": name}


def labels_request(sample_run: str, labels=(), labels_file: str | None = None) -> dict[str, str]:
    """The env of bin/flywheel.py judge-labels; the --label words are checked by the judge's closed lists.
    BadKey without a label, or for a word that the launcher refuses."""
    ref = _run(sample_run, JC.SAMPLE, "SAMPLE_RUN")
    c = JC.contract()
    try:
        for w in labels:
            JC.label_word(w, c)
    except JC.Refused as e:
        raise BadKey(str(e)) from None
    if not labels and not labels_file:
        raise BadKey("name the labels: --label ITEM:OUTCOME[:MODE[:FAULT]] (repeat it) or --labels FILE")
    return {"SAMPLE_RUN": ref, "LABELS": " ".join(labels), "LABELS_FILE": labels_file or ""}


def agreement_request(
    labels: str, judge_run: str, criteria: str, repeat_run: str | None = None, review_run: str | None = None
) -> dict[str, str]:
    """The env of bin/flywheel.py judge-agreement; review_run's single-rollout labels count apart from the verdict.
    BadKey for a labels reference without its version, a run of another stage, or a refused criteria file."""
    m = DV.ref_re(JC.KIND).fullmatch(labels or "")
    if not m or not m.group(2):
        raise BadKey(f"LABELS: {JC.KIND}/<name>@v<NNN>[#sha256:<hex>] (the DATASET_REF= of flywheel judge labels)")
    try:
        with open(criteria, encoding="utf-8") as f:
            JC.criteria(f.read(), criteria)
    except OSError as e:
        raise BadKey(f"--criteria {criteria}: {e.strerror or e}") from None
    except JC.Refused as e:
        raise BadKey(str(e)) from None
    return {
        "LABELS": labels,
        "JUDGE_RUN": _run(judge_run, STAGE, "--judge-run"),
        "CRITERIA": criteria,
        "REPEAT_RUN": _run(repeat_run, STAGE, "--repeat-run") if repeat_run else "",
        "REVIEW_RUN": _run(review_run, REVIEW, "--review-run") if review_run else "",
    }


class _Bytes:
    """The dataset_version.py store on the read-only Reader: get(key, limit) -> (body, None) or None; one Range read."""

    def __init__(self, reader):
        self.reader = reader

    def get(self, key: str, limit: int = DV.MANIFEST_MAX):
        self.reader.check_key("gpu", key)
        try:
            r = self.reader.aws.client("s3", "gpu").get_object(
                Bucket=self.reader.bucket_or_404("gpu"), Key=key, Range=f"bytes=0-{limit}"
            )
        except Exception as e:  # noqa: BLE001
            if core_aws.code(e) in ("NoSuchKey", "404", "NotFound"):
                return None
            if core_aws.code(e) != "InvalidRange":  # an empty object
                raise
            return b"", None
        return r["Body"].read(limit + 1), None


def sample_confidential(reader, doc: dict) -> bool:
    """Whether a sample and its labels and agreement runs are confidential, fail closed (lib/bench.py _own_scenes)."""
    scenes = sorted({str(x.get("scene")) for x in doc.get("items") or [] if isinstance(x, dict)})
    return not lib_bench._own_scenes(reader, {"scenarios": [{"scene": sc} for sc in scenes]})


def _sample(reader, sample_run: str) -> tuple[str, dict]:
    ref = _run(sample_run, JC.SAMPLE, "sample run")
    doc = reader.json_object("gpu", reader.run_base("gpu", JC.SAMPLE, ref.split("/", 1)[1]) + JC.SAMPLE_FILE)
    try:
        return ref, JC.check_sample(doc)
    except JC.Refused as e:
        raise BadKey(f"{ref}: {e}") from None


def _newest_labels(reader, name: str, ref: str) -> dict | None:
    """The newest open labels version of a sample; None without one, or when it holds other labels."""
    store = _Bytes(reader)
    base = layout.dataset_prefix(JC.KIND, name, 1).rsplit("version=", 1)[0]
    reader.check_key("gpu", base)
    found = set()
    for o in reader.list_prefix("gpu", base, delimiter=False)["objects"]:
        p = layout.parse_key("artifacts", o["key"])
        if p and p.get("version"):
            found.add(int(str(p["version"]).lstrip("v")))
    for n in sorted(found, reverse=True):
        prefix = layout.dataset_prefix(JC.KIND, name, n)
        if not DV.is_open(store, prefix):
            continue
        try:
            doc, _, rows, _ = DV.open_version(store, prefix, recorded_by="the newest version")
        except DV.Refused as e:
            raise BadKey(str(e)) from None
        if (doc.get("sample") or {}).get("run") != ref:
            return None
        return {
            "dataset": name,
            "version": doc["version"],
            "ref": DV.ref(JC.KIND, name, n, doc["manifest_sha256"]),
            "rows": [r for r in rows or [] if isinstance(r, dict) and r.get("kind") == JC.ROW_KIND],
        }
    return None


def labels_view(reader, sample_run: str, judge_run: str | None = None) -> dict:
    """The blind labels form of a sample and its newest labels version; labels_request saves it.
    Only a saved item has its reveal, and layout hides the metrics table: a person sees only what the judge sees."""
    ref, doc = _sample(reader, sample_run)
    labels = _newest_labels(reader, doc["name"], ref)
    saved = {r.get("id"): r for r in (labels or {}).get("rows", [])}
    jref = _run(judge_run, STAGE, "judge run") if judge_run else None
    judged = (
        JC.judge_rows("\n".join(json.dumps(r) for r in judge_view(reader, jref.split("/", 1)[1])["rows"]))
        if jref
        else {}
    )
    items = []
    for x in doc["items"]:
        row = saved.get(x["id"])
        out = {
            "id": x["id"],
            "part": x["part"],
            "video": x["item"].get("video"),
            "label": row.get("human") if row else None,
            "revised": bool(row and row.get("revised")),
        }
        if row:
            a = JC.answer(judged, x["item"]) if jref else None
            out["reveal"] = {
                "scorers": x["stratum"]["status"],
                "judge": None if a is None else {k: a[k] for k in ("outcome", "mode", "fault")},
            }
        items.append(out)
    c = JC.contract()
    return {
        "sample": ref,
        "name": doc["name"],
        "source": doc["source"].get("run"),
        "items": items,
        "labels": {k: v for k, v in labels.items() if k != "rows"} if labels else None,
        "judge_run": jref,
        "outcomes": c["outcomes"],
        "modes": c["modes"],
        "faults": ["ego", "unclear"],
        "layout": {k: c["layout"][k] for k in ("size", "panels", "never")},
        "confidential": sample_confidential(reader, doc),
        "command": hints.cmd(["flywheel", "judge", "labels"], ref, labels="FILE"),
    }


def _part(doc, key: str) -> dict:
    v = doc.get(key) if isinstance(doc, dict) else None
    return v if isinstance(v, dict) else {}


def _verdict(doc) -> str | None:
    return doc.get("verdict") if isinstance(doc, dict) else None


def _review_scenes(reader, ref: str) -> list[str]:
    """The scene keys of a review's labels of single rollouts (review.json labels)."""
    rid = _run(ref, REVIEW, "review run").split("/", 1)[1]
    doc = reader.json_object("gpu", reader.run_base("gpu", REVIEW, rid) + "review.json")
    labels = doc.get("labels") if isinstance(doc.get("labels"), list) else []
    return sorted({str(x.get("key")) for x in labels if isinstance(x, dict)})


def agreement_confidential(reader, doc) -> bool:
    """Whether an agreement report is confidential, fail closed: by its sample, and by its review's scenes, because
    the judge run also judges rollouts that the sample did not draw."""
    try:
        if sample_confidential(reader, _sample(reader, str(_part(doc, "sample").get("run") or ""))[1]):
            return True
        review = _part(doc, "review")
        if not review:
            return False
        scenes = _review_scenes(reader, str(review.get("run") or ""))
        return not lib_bench._own_scenes(reader, {"scenarios": [{"scene": sc} for sc in scenes]})
    except (BadKey, NotFound):
        return True


def short_of_labels(doc) -> bool:
    """Whether too few labels cause an INSUFFICIENT_EVIDENCE (flip_rate needs a repeat judge run, not labels)."""
    if not isinstance(doc, dict):
        return False
    checks = doc.get("checks") if isinstance(doc.get("checks"), list) else []
    return bool(doc.get("short")) or any(
        isinstance(x, dict) and x.get("state") == "INSUFFICIENT_EVIDENCE" and x.get("check") != "flip_rate"
        for x in checks
    )


def agreement_approve(doc, run_id: str) -> str | None:
    """The owner's approval plan (never --yes) of the judge version that a PASS scored; a bad key gives <version>."""
    if _verdict(doc) != "PASS":
        return None
    key = str(_part(doc, "judge").get("version_key") or "")
    return hints.cmd(
        ["flywheel", "registry", "approve", "rollout-judge"],
        key if re.fullmatch(r"[0-9a-f]{64}", key) else "<version>",
        evidence=f"{JC.AGREEMENT}/{run_id}",
    )


def agreement_labels_plan(doc) -> str | None:
    """The plan that saves more labels of the report's sample, when short_of_labels; None without a valid sample run."""
    if _verdict(doc) != "INSUFFICIENT_EVIDENCE" or not short_of_labels(doc):
        return None
    try:
        ref = _run(str(_part(doc, "sample").get("run") or ""), JC.SAMPLE, "sample run")
    except BadKey:
        return None
    return hints.cmd(["flywheel", "judge", "labels"], ref, labels="FILE")


def agreement_view(reader, run_id: str) -> dict:
    """The agreement report of a flywheel-agreement run, with confidential and approve (the plan on a PASS).
    NotFound without agreement.json. The run page reads the same file (ui/results_agreement.py)."""
    doc = reader.json_object("gpu", reader.run_base("gpu", JC.AGREEMENT, run_id) + JC.AGREEMENT_FILE)
    return {
        "run": f"{JC.AGREEMENT}/{run_id}",
        "report": doc,
        "confidential": agreement_confidential(reader, doc),
        "approve": agreement_approve(doc, run_id),
    }

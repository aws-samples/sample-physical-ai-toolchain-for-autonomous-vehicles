"""The Flywheel pages: components, decisions, the mining review, exports, Benchmarks, policy candidates and the
Promote of an Alpamayo export."""

from __future__ import annotations

import math
import re
import sys
import time
from pipeline_cli.core import hints, prefixes
from pipeline_cli.core.errors import BadKey, Forbidden, NotFound
from pipeline_cli.lib import promote
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import flywheel as lib_flywheel
from pipeline_cli.lib.runs import (
    HARNESS,
    name_time,
)
from pipeline_cli.lib.sfn import IMPROVE_MACHINE
from pipeline_cli.lib.store import KEEP, RARE_TTL, current_reads, version
from pipeline_cli.ui.common import (
    as_profile,
    aws_profile,
    layout,
    pins as common_pins,
    repo,
)
from pipeline_cli.ui.versions import tool_name, trained_words, upgrade_words, version_words
from pipeline_cli.ui.events import HANDOVER_SAY
from pipeline_cli.ui.app_common import BATCH, CANDIDATE, PF, _launch_cmd
from pipeline_cli.ui.results import EXT_BLOCK_DROP, _status_of, finish_results
from pipeline_cli.ui.results_alpasim import _metric_label, _metric_term, _stat_term
from pipeline_cli.ui.results_cosmos import THRESHOLD_TEXT, run_model
from pipeline_cli.ui.results_flywheel import REVIEW_REASON_WORDS, policy_version_view
from pipeline_cli.ui.results_words import AL, _clean, _count, odd_say


# Improve loops that the Training station lists (newest_loops)
LOOPS_SHOWN = 50
DV = repo.load("scripts/dataset_version.py")
EXPORT_DATASETS = 20  # datasets of each export kind
EXPORT_VERSIONS = 5  # newest versions of each dataset
EXPORT_MANIFEST_MAX = 16 << 20  # manifest.jsonl of a policy export that its page reads
_DATASET_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")  # stacks/layout.py _NAME
CANDIDATES_SHOWN = 4  # Policy candidates of one batch that its run page reads
PLUGIN_BATCHES = 30  # newest library batches read for a driver plugin's open version


# The CLI's launcher of the human gates (Approve, Reject, Save review). REVIEW_MAX: decisions per review
FLYWHEEL_LAUNCHER = [sys.executable, "-I", lib_flywheel.LAUNCHER]
REVIEW_MAX = 500
# Rollout labels per review save: they must fit the 64 KiB request body (server.py)
REVIEW_LABELS_MAX = 200


# Spec roles per stage (scripts/flywheel/spec.py ROLES). A verifier checks Stage 5 samples and Stage 8 reasoning
STEP_ROLES = {
    "search": ("selector",),
    "augmentation": ("generator", "verifier"),
    "reconstruction": ("reconstructor", "converter"),
    "training": ("policy",),
    "validation": ("simulator", "verifier", "eval"),
}
# The command that makes the first suite of each kind (lib/bench.py KINDS)
BENCH_FIRST = {
    "library": hints.cmd(["launch", "alpasim-batch"], "<library>.yaml"),
    "open-loop": _launch_cmd("alpamayo-bench", ALPAMAYO_VERSION="2edge", ALPAMAYO_ARGS="<tag>"),
    "transfer": _launch_cmd("transfer"),
    "autolabel": _launch_cmd("autolabel-train"),
    "export": _launch_cmd("alpamayo-export", EVAL_CLIPS="<uuid> <uuid>"),
    "reconstruction": _launch_cmd("nurec", DATASET_S3="s3://<artifacts-bucket>/datasets/<scene>/"),
    "retrieval": hints.cmd(["search", "eval"], "<eval-set>"),
}
BENCH_SUBJECTS = 2  # the subjects of one head-to-head (A's, then B's)


def bench_strip(d: dict) -> list[dict]:
    """The head-to-head's comparability strip. negative: the two are not comparable. A harness change is what is
    compared when both subjects are the same. Without runs diff, Changed is compare's line."""
    line, diff = d["line"], d.get("diff") or {}
    rows = {(r["part"], r["name"]): r for r in diff.get("rows") or []}
    suite = not line.startswith("not comparable: different suite")
    out = [
        {
            "part": "Suite",
            "kind": "ok" if suite else "negative",
            "word": f"same suite, {d['suite']['name']}" if suite else line.removeprefix("not comparable: "),
        }
    ]
    if not suite:
        return out
    if not diff:
        # A retrieval eval holds no run identity
        same, _, gap = line.removeprefix("comparable: ").partition("; not recorded: ")
        if gap:
            one = same.endswith("and index")
            return [
                *out,
                {
                    "part": "Index",
                    "kind": "ok",
                    "word": "the same on both sides" if one else "another on each side: the change that is compared",
                },
                {"part": "Not recorded", "kind": "caution", "word": gap},
            ]
        return [*out, {"part": "Changed", "kind": "ok" if line.startswith("attributable") else "caution", "word": line}]
    it, (a, b) = rows.get(("compute", "instance_type")), (d[s].get("instance_type") for s in ("a", "b"))
    out.append(
        {
            "part": "Instance type",
            "kind": "negative" if it else "ok" if a and b else "idle",
            "word": f"{it['a']} and {it['b']}" if it else f"same, {a}" if a and b else "not recorded",
        }
    )
    changed = [k for k in rows if k in HARNESS]
    one = d["a"]["subject"] == d["b"]["subject"]
    out.append(
        {
            "part": "Harness",
            "kind": "negative" if changed and not d["comparable"] and "harness" in line else "ok",
            "word": "same"
            if not changed
            else "changed, and the subjects differ"
            if not d["comparable"] and "harness" in line
            else "changed: the change that is compared"
            if one
            else "changed with the subject",
        }
    )
    ids = [d[s].get("identity") for s in ("a", "b")]
    gaps = [f"{s.upper()}: {', '.join(i['unresolved']) or '?'}" for s, i in zip("ab", ids) if i and not i["complete"]]
    out.append(
        {
            "part": "Identity",
            "kind": "caution" if gaps else "ok" if all(ids) else "idle",
            "word": f"incomplete ({'; '.join(gaps)})"
            if gaps
            else "complete on both sides"
            if all(ids)
            else "not recorded: only the recorded fields are compared",
        }
    )
    out.append(
        {
            "part": "Changed",
            "kind": "negative" if not d["comparable"] else "caution" if line.startswith("confounded") else "ok",
            "word": line,
        }
    )
    # a library's rollouts without evidence of some measures (NO_MAP, NO_ACTORS): left out of those measures' pairs
    out += [
        {
            "part": "Evidence",
            "kind": "caution",
            "word": f"{e['side'].upper()}: {e['rollouts']} of {e['of']} rollouts {e['state']}: {e['words']}",
        }
        for e in d.get("evidence") or []
    ]
    return out


def diff_strip(diff: dict) -> list[dict]:
    """bench_strip's Identity and Changed parts for two runs of one external stage (lib/runs.py diff)."""
    ids = [diff[s].get("identity") for s in ("a", "b")]
    gaps = [f"{s.upper()}: {', '.join(i['unresolved']) or '?'}" for s, i in zip("ab", ids) if i and not i["complete"]]
    v = diff["verdict"]
    return [
        {
            "part": "Identity",
            "kind": "caution" if gaps else "ok" if all(ids) else "idle",
            "word": f"incomplete ({'; '.join(gaps)})"
            if gaps
            else "complete on both sides"
            if all(ids)
            else "not recorded: only the recorded fields are compared",
        },
        {
            "part": "Changed",
            "kind": "negative" if v == "not comparable" else "caution" if v == "confounded" else "ok",
            "word": diff["line"],
        },
    ]


BENCH_ODD = 3  # most common ODD tags that a library board's result line names


def bench_holds(d: dict) -> dict | None:
    """A library suite's scenarios, split set and top ODD tags, from one batch: every run of a suite ran the same
    library file. d: lib.bench.board with keep, before bench_roles drops run.json."""
    if d.get("kind") != "library":
        return None
    doc = next((r["_doc"] for r in (*d["rows"], *d["not_comparable"]) if isinstance(r.get("_doc"), dict)), {})
    scs = [s for s in doc["scenarios"] if isinstance(s, dict)] if isinstance(doc.get("scenarios"), list) else []
    if not scs:
        return None
    tags: dict[str, int] = {}
    for s in scs:
        for t in dict.fromkeys(x for x in s["odd"] if isinstance(x, str)) if isinstance(s.get("odd"), list) else ():
            tags[t] = tags.get(t, 0) + 1
    p = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    return {
        "scenarios": len(scs),
        "set": p["split_set"] if p.get("split_set") in ("train", "validation", "gold") else None,
        "odd": [
            {"tag": _clean(t, 80), "say": _clean(odd_say(t), 80), "n": n}
            for t, n in sorted(tags.items(), key=lambda x: (-x[1], x[0]))[:BENCH_ODD]
        ],
    }


class FlywheelPages:
    """The Flywheel pages' methods of App."""

    # The band's last reads, the work at its last read, and when work last ran (monotonic)
    _flywheel_read: dict = {}
    _flywheel_live: tuple | None = None
    _flywheel_busy_at = -math.inf

    # --- Flywheel (#/flywheel, the Decision panel, the mining review) -------------------------------------------------
    # Reads give states, counts, names and IDs (R-CONF). The human gates run FLYWHEEL_LAUNCHER with the operator's
    # credentials after a passing plan
    def flywheel_view(self) -> dict:
        """The Flywheel band, page and step navigator. Kept 20 s while work runs, for RARE_TTL after it and without a
        Spec. Else RARE_TTL: then only a command writes its records. The start or end of that work, or of a launch
        (launch_wrote), builds it again from current reads."""

        def policy_exports() -> list[dict]:
            return [v for v in self.flywheel_exports()["versions"] if v["role"] == lib_flywheel.POLICY]

        def live_now() -> tuple | None:
            """The running work that writes the band's records. None when it does not read."""
            try:
                now = lib_flywheel.running_now(self)
            except Exception:  # noqa: BLE001  the build reads it again and says what failed
                return None
            runs = [x["arn"] for k in ("improve", "outer", "library", "transfer") for x in now[k]]
            live = tuple(sorted(runs + [b["run"] for b in now["batches"]]))
            if live:
                self._flywheel_busy_at = time.monotonic()
            return live

        def build() -> dict:
            with current_reads() as read:
                d = view()
                if d.get("setup"):
                    self._flywheel_live = live_now()  # overview read it just now
            self._flywheel_read = read
            return d

        def ttl(d) -> float:
            recent = time.monotonic() - self._flywheel_busy_at < RARE_TTL
            return 20 if recent or not d.get("setup") else RARE_TTL

        def view() -> dict:
            d = lib_flywheel.overview(self, policy_exports)
            # a Variants run's state from its Transfer runs: never a ✓ for a run that only started them
            if d.get("generate_runs"):
                runs = [{**g, "state": self.generate_outcome(g.get("transfer") or [])} for g in d["generate_runs"]]
                d = {**d, "generate_runs": runs}
            if d.get("setup"):
                d = {**d, "waiting": [self.gate_graded(w) if w["kind"] == "decide" else w for w in d["waiting"]]}
                d = self.named_upgrades(d)
            names = [c["component"] for c in d.get("components") or [] if c.get("artefact") == "driver_plugin"]
            if not d.get("setup") or not names:
                return d
            waits, n = self.plugin_waits(names)
            gated = [w for w in d["waiting"] if w["kind"] == "decide"]
            # A driver plugin's open version has no gate: the Meta loop does not count it as ungated
            meta = dict(d["loops"]["meta"])
            left = meta.pop("ungated", 0) - n
            loops = {**d["loops"], "meta": {**meta, **({"ungated": left} if left > 0 else {})}}
            d = lib_flywheel.decide_waits(d, waits)
            return {**d, "waiting": [*gated, *waits, *d["waiting"][len(gated) :]], "loops": loops}

        kept = self.cache.last(("flywheel",))
        if kept is not None and kept.get("setup"):  # without a Spec the band reads nothing that runs
            live = live_now()
            if live is not None and live != self._flywheel_live:  # work started or ended: build the band again
                self._flywheel_live = live
                self.cache.expire(("flywheel",), 0)  # the kept band answers once, while the build runs
        return {"operate": self.operate, **self.cache.get(("flywheel",), ttl, build)}

    def launch_wrote(self) -> None:
        """A launch that is not a plan ended: expire the band and the reads it was built from."""
        read = dict(self._flywheel_read)
        read[self.cache] = {*read.get(self.cache, ()), ("flywheel",)}
        for cache, keys in read.items():
            cache.expire_changing(keys)

    def flywheel_component(self, name: str) -> dict:
        """lib.flywheel.component_view with plugin waits, each gate's graded drivers and upgrade, and named versions."""
        c = lib_flywheel.component_view(self, name)
        waits = self.plugin_waits([name])[0] if c["artefact"] == "driver_plugin" else []
        comps = self.spec_components()
        gates = [{**self.gate_graded(g), "upgrade": self.gate_upgrade(g, comps)} for g in c.get("gates") or []]
        c = self.named_versions({**c, "gates": gates}, comps)
        policy = [
            {**p, "metric_say": _metric_term(p.get("metric")), "stat_say": _stat_term(p.get("stat"))}
            for p in c.get("policy") or []
        ]
        ext = self.external_runs(c["stage"]) if c.get("artefact") == "external_run" and c.get("stage") else None
        return {
            "operate": self.operate,
            **c,
            "policy": policy,
            "gates": gates,
            "plugin_waits": waits,
            **({"external": ext} if ext is not None else {}),
        }

    # --- an external Training stage's runs (docs/design/external-stages.md) -------------------------------------------
    EXTERNAL_RUNS = 10  # runs on an external_run component's page

    def external_runs(self, stage: str) -> dict:
        """The newest EXTERNAL_RUNS of a stage, each with a compare link to the run before it."""
        try:
            # one more than shown: the last row shown has its run before it too
            rows = sorted(self.runs(stage), key=lambda r: r["run_id"], reverse=True)[: self.EXTERNAL_RUNS + 1]
        except Exception as e:  # noqa: BLE001 - a denied or failed listing: the page says it, the rest still shows
            return {"stage": stage, "runs": [], "error": _clean(str(e), 300)}
        out = []
        for i, r in enumerate(rows[: self.EXTERNAL_RUNS]):
            prev = rows[i + 1]["run_id"] if i + 1 < len(rows) else None
            out.append(
                {
                    "run_id": r["run_id"],
                    "status": r.get("status"),
                    "started": name_time(r["run_id"]),
                    "compare": f"#/flywheel/compare/{stage}/{prev}/{r['run_id']}" if prev else None,
                }
            )
        return {"stage": stage, "runs": out}

    def continue_view(self, ref: str) -> dict:
        """The Next round form of an external run: the Spec's component, its options and the command to copy. why:
        continue_argv's refusal."""
        try:
            got = lib_flywheel.continue_argv(self, ref)
        except (BadKey, NotFound, Forbidden) as e:  # Forbidden: a Spec that others can write; the compare still shows
            return {"ref": ref, "why": _clean(str(e), 300)}
        comp = lib_flywheel.external_component(got["ref"].split("/")[0])
        return {
            "ref": got["ref"],
            "component": comp["name"],
            "options": comp["options"] or [],
            "command": hints.cmd(["flywheel", "continue"], got["ref"]),
            "argv": got["argv"],
            "status": got["status"],
        }

    def flywheel_compare(self, a: str, b: str) -> dict:
        """lib.flywheel.compare_external with each side's blocks as finish_results makes them (masked, cut, tables
        only), the strip and B's Next round form. The page shows the values, with the confidential tag."""
        d = lib_flywheel.compare_external(self, a, b)
        diff, sides = d["diff"], {}
        for s in ("a", "b"):
            # the reference's run ID: a run.json's run_id may be missing or name another run
            prefix = self.run_base("gpu", d["stage"], d[s]["ref"].split("/", 1)[1])
            # A block from S3 gives no command to copy and no place on the page (docs/design/external-stages.md D4)
            raw = [{k: v for k, v in x.items() if k not in EXT_BLOCK_DROP} for x in d[s]["blocks"]]
            fin = finish_results({"blocks": raw}, "gpu", prefix, set(), [])
            sides[s] = {"ref": d[s]["ref"], "status": _status_of(d[s]["status"]), "blocks": fin.get("blocks", [])}
        return {
            "operate": self.operate,
            "stage": d["stage"],
            **sides,
            # for the page's match by title
            "titles": list(dict.fromkeys(x["title"] for s in ("a", "b") for x in sides[s]["blocks"])),
            "line": diff["line"],
            "verdict": diff["verdict"],
            "rows": diff["rows"],
            "strip": diff_strip(diff),
            "notes": [*diff["notes"], *d["notes"]],
            "confidential": d["confidential"],
            "command": hints.cmd(["flywheel", "compare"], d["a"]["ref"], d["b"]["ref"]),
            "next": self.continue_view(d["b"]["ref"]),
        }

    def flywheel_continue(self, req: dict) -> dict:
        """Next round: the Spec's external command (as `pai flywheel continue`), its plan, or after a passing plan the
        start with --yes. One at a time, --operate only."""
        if not self.operate:
            raise Forbidden(f"read-only: start {hints.cmd('ui', operate=True)} to start a round here, or copy the plan")
        if (
            not isinstance(req, dict)
            or not {"run", "dry_run"} <= set(req) <= {"run", "options", "dry_run", "plan"}
            or not isinstance(req["run"], str)
            or not isinstance(req["dry_run"], bool)
            or not isinstance(req.get("options", []), list)
            or not all(isinstance(o, str) for o in req.get("options", []))
            # a start names the page's plan (its launch ID) and runs that plan's words
            or (not req["dry_run"] and (type(req.get("plan")) is not int))
            or (req["dry_run"] and "plan" in req)
        ):
            raise BadKey(
                'body must be {"run": <stage>/<run-id>, "options": [<word>, …], "dry_run": true|false} and, to start, '
                '"plan": <the launch ID of the plan that the page shows>'
            )
        got = lib_flywheel.continue_argv(self, req["run"], tuple(req.get("options", [])))
        argv, planned = got["argv"], []
        if not req["dry_run"]:
            # Launches.start still checks that the plan passed within 30 minutes
            same = [i for i in self.launches.list() if i.get("continue_argv") == argv]  # newest first
            dry = next((i for i in same if i["dry_run"]), None)
            # The page's plan must be the newest of this argv: another tab may have planned since
            if dry and dry["id"] != req["plan"]:
                raise Forbidden("this page shows an older plan of this round: Plan again, then start the new plan")
            # Never a start without a passed plan's own start words
            if dry is None or dry["exit_code"] != 0:
                raise Forbidden("run the same input with Dry run first (Plan: it must pass, within 30 minutes)")
            after = [i for i in same[: same.index(dry)] if not i["dry_run"]]
            # A start refused after that plan (its step moved on) needs a new plan: its words would be refused again
            if any(i["exit_code"] not in (None, 0) for i in after):
                raise Forbidden("the last start of this round was refused: Plan again, then start the new plan")
            # One plan, one start: the next round needs the plan of its own step
            if after:
                raise Forbidden("this plan started a round already: Plan again, then start the new plan")
            if dry.get("start_words") is None:  # no start line: the plan starts nothing now (a step at work, done)
                raise Forbidden("the plan starts nothing now: Plan again later")
            planned = dry["start_words"][len(argv) : -1]

        def ended(lines: list, code: int) -> dict:
            # start words: argv, the external start line's words, --yes. None when the plan starts nothing or
            # lib.flywheel.planned_words refuses a word
            if code != 0:
                return {"start_words": None}
            try:
                found = lib_flywheel.planned_from(lines, argv)
            except BadKey as e:
                return {"start_words": None, "start_why": _clean(str(e), 300)}
            return {"start_words": None if found is None else [*argv, *found, "--yes"]}

        return {
            "launch": self.launches.start(
                argv,
                {},
                self.aws.env,
                label=hints.cmd(["flywheel", "continue"], got["ref"]),
                dry_run=req["dry_run"],
                one_of="flywheel_continue",
                what=f"the next round of {got['ref']}",
                meta={
                    "flywheel_continue": got["ref"],
                    "continue_argv": argv,
                    "what": f"next round of {got['ref']}",
                },
                start_args=(*planned, "--yes"),
                ended=ended if req["dry_run"] else None,
            )
        }

    def flywheel_decision(self, gate: str) -> dict:
        """lib.flywheel.decision_view with the upgrade in words and, on stale evidence, the plan of the gate again."""
        d = lib_flywheel.decision_view(self, gate)
        up = self.gate_upgrade_at(self.run_base("gpu", lib_flywheel.GATE, d["gate"].partition("/")[2]))
        again = self.gate_again(d, (self.gate_doc(d["gate"]) or {}).get("candidate"))
        return {"operate": self.operate, **d, "upgrade": up, **again}

    @staticmethod
    def gate_again(d: dict, cand) -> dict:
        """commands with the plan of `flywheel gate` on the candidate, for stale evidence (the live version changed
        since the gate ran), else {}."""
        if not d.get("stale") or not isinstance(cand, str) or not cand:
            return {}
        gate = hints.cmd(["flywheel", "gate"], d["component"], candidate=cand)
        return {"commands": {**(d.get("commands") or {}), "gate": gate}}

    def flywheel_review_view(self, mine_run: str) -> dict:
        """lib.flywheel.review_view with words beside the keys, which stay for the review's own fields."""
        r = lib_flywheel.review_view(self, mine_run)

        def marks(f: dict) -> list:
            # the handover and the event under the video, as a run page's rollout has them
            vs, at = f.get("video_s"), f.get("at_s")
            if not isinstance(vs, (int, float)) or isinstance(vs, bool):
                return []
            say = _metric_label(f["metric"]) if isinstance(f.get("metric"), str) else "The failure"
            hand = (
                [{"at": round(vs - at, 1), "kind": "handover", "say": HANDOVER_SAY}]
                if isinstance(at, (int, float)) and not isinstance(at, bool) and 0 <= at <= vs
                else []
            )
            return [*hand, {"at": round(vs, 1), "kind": "event", "say": say}]

        scenes = [
            {
                **s,
                "odd_say": [odd_say(t) for t in s.get("odd") or []],
                "metric_say": [_metric_label(m) for m in s.get("metrics") or []],
                "rollouts": [
                    {
                        **f,
                        "metric_say": _metric_label(f["metric"]) if isinstance(f.get("metric"), str) else None,
                        "marks": marks(f),
                        # for its label's Rule that fired wrongly
                        "fired_say": [_metric_label(m) for m in f.get("fired") or []],
                    }
                    for f in s.get("rollouts") or []
                ],
            }
            for s in r.get("scenes") or []
        ]
        return {"operate": self.operate, **r, "scenes": scenes, "reason_say": REVIEW_REASON_WORDS}

    def flywheel_video(self, videos: str) -> dict:
        return lib_flywheel.rollout_video(self, videos)

    def flywheel_exports(self) -> dict:
        """The newest versions of each export kind. complete: COMPLETE holds version.json's manifest sha256, with no
        REVOKED. version.json and COMPLETE are read once: an export writes each once, a revoke only adds REVOKED."""

        def ref_of(doc: dict, field: str, stage: str) -> str | None:
            try:
                got = layout.parse_run_ref(doc[field], stage) if isinstance(doc.get(field), str) else (None, None)
            except ValueError:
                return None
            return f"{got[0]}/{got[1]}" if got[0] else None

        def row(role: str, kind: str, name: str, v: str) -> dict:
            prefix = layout.dataset_prefix(kind, name, int(v[1:]))
            # 5 s, so a revoke shows within the 30 s that the answer is kept
            ls = self.list_prefix("gpu", prefix, ttl=5, recheck=5, wait=True)
            there = {o["key"][len(prefix) :]: version(o) for o in ls["objects"]}
            doc = (
                self.json_at("gpu", prefix + "version.json", there["version.json"]) if "version.json" in there else None
            )
            doc = doc if isinstance(doc, dict) and not doc.get("_unreadable") else {}
            done = (
                self.cache.get(
                    ("bytes@", prefix + DV.DONE, there[DV.DONE]),
                    KEEP if there[DV.DONE] else 0,
                    lambda: self.read_bytes("gpu", prefix + DV.DONE, 1024),
                )
                if DV.DONE in there
                else None
            )
            sha = doc.get("manifest_sha256") if isinstance(doc.get("manifest_sha256"), str) else ""
            state = (
                "revoked"
                if DV.REVOKED in there
                else "open"
                if done is None
                else "complete"
                if re.fullmatch(r"[0-9a-f]{64}", sha) and done.decode("ascii", "replace").strip() == sha
                else "refused"
            )
            pii = doc.get("pii") if isinstance(doc.get("pii"), list) else []
            return {
                "role": role,
                "kind": kind,
                "dataset": name,
                "version": v,
                "state": state,
                "created_at": _clean(doc["created_at"], 40) if isinstance(doc.get("created_at"), str) else None,
                "rows": _count(doc.get("rows")),
                "refused": _count(doc.get("refused")),
                "pii": [_clean(p, 40) for p in pii if isinstance(p, str)][:8],
                "ref": DV.ref(kind, name, int(v[1:]), sha) if state == "complete" else None,
                "page": kind == PF.KIND,
                "review_run": ref_of(doc, "review_run", lib_flywheel.REVIEW) if kind == PF.KIND else None,
                "mine_run": ref_of(doc, "mine_run", lib_flywheel.MINE) if kind == PF.KIND else None,
            }

        def fetch() -> dict:
            todo = []
            for role, kind in layout.FLYWHEEL_EXPORTS.items():
                base = f"datasets/{kind}/"
                for p in self.list_prefix("gpu", base)["prefixes"][:EXPORT_DATASETS]:
                    name = p[len(base) :].removeprefix("dataset=").rstrip("/")
                    if p != f"{base}dataset={name}/" or not _DATASET_NAME.fullmatch(name):
                        continue
                    vs = [
                        x[len(p) :].removeprefix("version=").rstrip("/") for x in self.list_prefix("gpu", p)["prefixes"]
                    ]
                    todo += [(role, kind, name, v) for v in sorted(vs, reverse=True) if re.fullmatch(r"v[0-9]{3}", v)][
                        :EXPORT_VERSIONS
                    ]
            return {
                "versions": list(self.pool.map(lambda t: row(*t), todo)),
                "plan": hints.cmd(
                    ["flywheel", "export", "policy"],
                    review="flywheel-review/<run-id>",
                    criteria="<criteria.yaml>",
                    eval_library="<library.yaml>",
                ),
            }

        return self.cache.get(("flywheel-exports",), 30, fetch)

    def flywheel_export(self, ref: str) -> dict:
        """A policy-failures version, read with the trainer's reader (policy_failures.open_version: every row checked),
        with its state and, once it opens, its DATASET_REF."""
        m = re.fullmatch(r"([a-z0-9][a-z0-9_.-]{0,63})@v([0-9]{3})", ref or "")
        if not m:
            raise BadKey("ref: <dataset>@v<NNN> of a policy-failures version")
        name, n = m[1], int(m[2])
        prefix = layout.dataset_prefix(PF.KIND, name, n)

        def build() -> dict:
            got: dict = {}

            def get(key: str) -> bytes | None:
                if key not in got:
                    cap = EXPORT_MANIFEST_MAX if key.endswith("/manifest.jsonl") else prefixes.TEXT_MAX
                    body = self.read_bytes("gpu", key, cap)
                    if body is not None and len(body) > cap:
                        raise PF.Refused(
                            f"{key.rsplit('/', 1)[-1]} is larger than {cap >> 20} MiB: the page reads less"
                        )
                    got[key] = body
                return got[key]

            try:
                opened, why = PF.open_version(get, prefix), None
            except PF.Refused as e:
                opened, why = None, str(e)
            version = opened["version"] if opened else self.read_json("gpu", prefix + "version.json")
            if not opened and version is None:
                raise NotFound(f"no policy-failures version {name}@v{n:03d} ({prefix})")
            version = version if isinstance(version, dict) and not version.get("_unreadable") else {}
            state = (
                "complete"
                if opened
                else "revoked"
                if self.read_bytes("gpu", prefix + PF.REVOKED, 1024) is not None
                else "open"
                if self.read_bytes("gpu", prefix + PF.DONE, 1024) is None
                else "refused"
            )
            return {
                "kind": PF.KIND,
                "dataset": name,
                "version": f"v{n:03d}",
                "uri": f"s3://{self.bucket_or_404('gpu')}/{prefix}",
                "state": state,
                "why": _clean(why, 300) if why else None,
                "ref": DV.ref(PF.KIND, name, n, version["manifest_sha256"]) if opened else None,
                **policy_version_view(
                    version, opened["criteria"] if opened else None, opened["rows"] if opened else []
                ),
            }

        return self.cache.get(("flywheel-export", name, n), 60, build)

    def flywheel_decide(self, req: dict) -> dict:
        """The Decision panel: registry approve or reject with the gate run as evidence, by plan then write. One at a
        time, --operate only. The body names the gate (or a plugin's batch and candidate), never a component or
        version: gate.json gives those. The launcher checks each refusal again."""
        if not self.operate:
            raise Forbidden(f"read-only: start {hints.cmd('ui', operate=True)} to decide here, or copy the plan")
        plugin = isinstance(req, dict) and "batch" in req
        ids = {"batch", "candidate"} if plugin else {"gate"}
        if (
            not isinstance(req, dict)
            or not {*ids, "decision", "dry_run"} <= set(req)
            or not set(req) <= {*ids, "decision", "note", "override", "dry_run"}
            or req["decision"] not in ("approve", "reject")
            or not isinstance(req["dry_run"], bool)
        ):
            raise BadKey(
                'body must be {"gate": <flywheel-gate run>, or "batch": <alpasim-batch run> and "candidate": <its '
                'flywheel-candidate run>, "decision": "approve"|"reject", "note": …, "override": … (optional), '
                '"dry_run": true|false} and nothing else'
            )
        texts = self._texts(req, ("note", "override"))
        verb = req["decision"]
        view = (
            self.flywheel_plugin_decision(req["batch"], req["candidate"])
            if plugin
            else lib_flywheel.decision_view(self, req["gate"])
        )
        comp, key = view["component"], view["version"]
        evidence = view["batch"] if plugin else view["gate"]
        if not view[verb]:
            raise Forbidden(
                f"{comp} {key[:12]} is {view['state'] or 'not in the registry'}: it cannot be {verb}d "
                f"from this {'batch' if plugin else 'gate'} ({hints.cmd(['flywheel', 'registry', 'show'], comp)})"
            )
        if verb == "approve" and (view["stale"] or not view["comparable"]):
            raise Forbidden(
                "the approved live version changed since this gate ran: run the gate again"
                if view["stale"]
                else "this gate's runs are not comparable: reject it, or gate the candidate again"
            )
        if verb == "reject" and not texts["note"]:
            raise BadKey("note: a rejection needs a note (the record keeps it, so the same attempt is not repeated)")
        if verb == "reject" and texts["override"]:
            raise BadKey("override: only an approval takes an override")
        if verb == "approve" and view["override"] and not texts["override"]:
            raise BadKey(f"override: the verdict is {view['verdict'] or 'not GO'}: an approval needs the reason")
        env = lib_flywheel.decision_request(
            comp,
            view["candidate"] if plugin else key,
            evidence,
            texts["note"],
            texts["override"] if view["override"] else None,
        )
        return self._start(
            [*FLYWHEEL_LAUNCHER, verb],
            env,
            self.aws.env,
            hints.cmd(["flywheel", "registry", verb], comp, key[:12]),
            req["dry_run"],
            {"flywheel_decision": f"{comp} {key}", "what": f"{verb} {comp} {key[:12]} ({evidence})"},
            "a decision",
        )

    def flywheel_review(self, req: dict) -> dict:
        """Save review of one failure set, by plan then save. One at a time, --operate only. The launcher never keeps a
        held-out scene. Only the newest review counts, so labels carries that review's too. A review newer than base
        refuses the plan and the save: they would undo its decisions and labels."""
        if not self.operate:
            raise Forbidden(f"read-only: start {hints.cmd('ui', operate=True)} to save a review, or copy its plan")
        labels = req.get("labels", []) if isinstance(req, dict) else None
        if (
            not isinstance(req, dict)
            or not {"mine_run", "keep", "drop", "dry_run"} <= set(req)
            or not set(req) <= {"mine_run", "keep", "drop", "note", "labels", "base", "dry_run"}
            or not (req.get("base") is None or isinstance(req["base"], str))
            or not isinstance(req["dry_run"], bool)
            or not isinstance(req["keep"], list)
            or not isinstance(req["drop"], list)
            or not all(isinstance(x, str) for x in (*req["keep"], *req["drop"]))
            or len(req["keep"]) + len(req["drop"]) > REVIEW_MAX
            or not isinstance(labels, list)
            or not all(isinstance(x, dict) for x in labels)
        ):
            raise BadKey(
                'body must be {"mine_run": <flywheel-mine run>, "keep": [<scene>, …], "drop": '
                '["<scene>:<reason>", …], "note": … (optional), "labels": [{"launch": …, "rollout": …, "outcome": …}, '
                '…] (optional), "base": <flywheel-review run> (optional), "dry_run": true|false} and nothing else'
            )
        if len(labels) > REVIEW_LABELS_MAX:
            run = req["mine_run"] if isinstance(req["mine_run"], str) else "<mine-run>"
            raise BadKey(
                f"labels: at most {REVIEW_LABELS_MAX} from this page; save more in a terminal: "
                f"{hints.cmd(['flywheel', 'review'], run)} --keep … --drop … --labels FILE"
            )
        note = self._texts(req, ("note",))["note"]
        if not isinstance(req["mine_run"], str):
            raise BadKey("mine_run: a flywheel-mine run")
        body = (
            lib_flywheel.review_labels_body(self, req["mine_run"], req["keep"], req["drop"], labels) if labels else None
        )
        # On the launcher's stdin, never in a file of this computer: a PhysicalAI-AV rollout's labels are confidential
        env = lib_flywheel.review_request(req["mine_run"], req["drop"], req["keep"], note, stdin_labels=body)
        newest = lib_flywheel.newest_review_run(self, env["MINE_RUN"])
        if newest != req.get("base"):
            raise BadKey(
                f"{env['MINE_RUN']} has a newer review ({newest}) than the one that this page started from: reload the "
                "page in your browser, so that it starts from that review, then save again"
                if newest
                else f"the review that this page started from is not the newest review of {env['MINE_RUN']}: reload the "
                "page in your browser, then save again"
            )
        return self._start(
            [*FLYWHEEL_LAUNCHER, "review"],
            env,
            self.aws.env,
            hints.cmd(["flywheel", "review", env["MINE_RUN"]]),
            req["dry_run"],
            {
                "flywheel_review": env["MINE_RUN"],
                "what": f"{env['MINE_RUN']}: keep {len(req['keep'])}, drop {len(req['drop'])}"
                + (f", label {len(labels)}" if labels else ""),
            },
            "a review",
            stdin=body.decode() if body else None,
        )

    # --- Benchmarks (☰ Benchmarks, #/bench) ------------------------------------------------------------------------
    # A suite on PhysicalAI-AV data has the confidential tag and no CSV download (R-CONF)
    def bench_suites(self) -> dict:
        """lib.bench.suites (kept 30 s), and each kind with its count and first-suite command."""
        d = self.cache.get(("bench",), 30, lambda: lib_bench.suites(self))
        # Each suite's newest run with its state and result, so the table says how it did. One listing per stage folder
        listed: dict[tuple[str, str], dict] = {}

        def newest(s: dict) -> dict:
            stage, _, rid = str(s.get("newest") or "").partition("/")
            where = lib_bench.KINDS.get(s.get("kind"), {}).get("where", "gpu")
            if (stage, where) not in listed:
                try:
                    listed[(stage, where)] = {r["run_id"]: r for r in self.runs(stage, where)}
                except Exception:  # noqa: BLE001  the row keeps its run link; the run page says why it does not read
                    listed[(stage, where)] = {}
            r = listed[(stage, where)].get(rid) or {}
            return {**s, "newest_status": r.get("status"), "newest_result": r.get("result")}

        d = {**d, "suites": [newest(s) for s in d["suites"]]}
        kinds = [
            {
                "kind": k,
                "words": v["words"],
                "stage": v["stage"],
                "where": v.get("where", "gpu"),
                "count": sum(s["kind"] == k for s in d["suites"]),
                "first": BENCH_FIRST[k],
            }
            for k, v in lib_bench.KINDS.items()
        ]
        # Thresholds in words, so Fixed by reads "hallucination score ≥ 0.5", not a bare key (quality_gate.py)
        return {
            **d,
            "kinds": kinds,
            "thresholds_say": THRESHOLD_TEXT,
            "commands": [hints.cmd(["flywheel", "bench", "list"])],
        }

    def bench_board(self, suite: str, since: str = "") -> dict:
        """A suite's board with its CLI plan lines, each row's registry role and, for a plugin driver, graded_by."""
        if not isinstance(suite, str) or not re.fullmatch(r"[\w.@:+-]{1,120}", suite):
            raise BadKey("suite: the id or name of a suite, as Benchmarks lists it")

        def build() -> dict:
            raw = lib_bench.board(self, suite, since=since or None, keep=True)
            holds = bench_holds(raw)
            d = {**self.bench_roles(raw), **({"holds": holds} if holds else {})}
            if d["kind"] != "library":
                return d
            runs = sorted({r["run"] for r in (*d["rows"], *d["not_comparable"])})
            graded = dict(zip(runs, self.pool.map(self.batch_graded, runs)))
            mark = lambda rs: [{**r, "graded_by": "plugin"} if r["subject"] in graded[r["run"]] else r for r in rs]  # noqa: E731
            return {**d, "rows": mark(d["rows"]), "not_comparable": mark(d["not_comparable"])}

        d = self.cache.get(("bench", suite, since), 30, build)
        other = next((r["run"] for r in d["rows"] if not r["reference"]), None)
        return {
            **d,
            "commands": [
                hints.cmd(["flywheel", "bench", "show"], d["suite"]["id"]),
                *(
                    [hints.cmd(["flywheel", "bench", "compare"], d["reference"], other)]
                    if d.get("reference") and other
                    else []
                ),
            ],
        }

    def bench_roles(self, d: dict) -> dict:
        """A board (lib.bench.board with keep) with each row's role to the registry, by the first rule in said that
        fits. The rows drop what keep held. Names, states and IDs only."""
        weights = re.compile(r"[^@]+@([a-z][\w-]*):([0-9a-z]{26})")  # a driver with the weights of a run
        gyms = sorted(
            {
                m[2]
                for r in (*d["rows"], *d["not_comparable"])
                if (m := weights.fullmatch(str(r.get("subject") or ""))) and m[1] == "alpagym"
            }
        )
        starts = dict(zip(gyms, self.pool.map(self.trained_from, gyms)))
        try:
            fw = self.flywheel_view()
        except Exception:  # noqa: BLE001  no Spec or no registry: the rows keep their runs and subjects
            fw = {}
        comps = self.spec_components()
        artefacts = {n for n, c in comps.items() if c.get("artefact")}
        current = {c["component"]: c.get("current") for c in fw.get("components") or [] if c.get("current")}
        open_gates = [g for g in fw.get("gates") or [] if g.get("batch") and not g.get("decided")]
        gates = {g["batch"]: g for g in open_gates}
        bases = {}  # an open gate's baseline batch: the live version in words
        for g in open_gates:
            doc = self.gate_doc(g["run"]) or {}
            base = doc.get("baseline") if isinstance(doc.get("baseline"), dict) else {}
            words = self.live_words(comps.get(g.get("component")) or {}, g.get("candidate"), g.get("gate_live"))
            if isinstance(base.get("run"), str) and words:
                bases[base["run"]] = words
        try:
            recs = lib_flywheel.records(lib_flywheel.home(self))["records"] if fw.get("setup") else []
        except Exception:  # noqa: BLE001
            recs = []
        # the version whose values_ref is a trained driver's run (alpagym/<run-id>)
        trained = {
            rec["values_ref"]["run"]: rec
            for rec in recs
            if isinstance(rec.get("values_ref"), dict) and isinstance(rec["values_ref"].get("run"), str)
        }

        def own(rec: dict) -> str | None:
            if rec["state"] == "approved":
                return "current" if current.get(rec["component"]) == rec["version_key"] else "approved"
            return (
                "candidate" if rec["state"] in lib_flywheel.OPEN else "rejected" if rec["state"] == "rejected" else None
            )

        def role(r: dict) -> dict:
            m = weights.fullmatch(str(r.get("subject") or ""))
            start = starts.get(m[2]) if m and m[1] == "alpagym" else None
            return {**said(r, m), **({"trained_from": start} if start else {})}

        def said(r: dict, m) -> dict:
            doc, _ = r.pop("_doc", None), r.pop("_data", None)
            harness = doc.get("harness") if isinstance(doc, dict) and isinstance(doc.get("harness"), dict) else {}
            cand = harness.get("candidate") if isinstance(harness.get("candidate"), str) else None
            cand = cand if not cand or "/" in cand else f"{CANDIDATE}/{cand}"
            rec = trained.get(f"{m[1]}/{m[2]}") if m else None
            gate = gates.get(r["run"])
            if cand or gate:
                up = gate.get("upgrade") if gate else None
                if cand and not up:
                    c = self.candidate_doc(cand)
                    up = self.gate_upgrade({**c, "candidate": cand}) if c else None
                return {**r, "role": "candidate", **({"upgrade": up} if up else {})}
            if r["run"] in bases:
                return {**r, "role": "current", "version": bases[r["run"]]}
            if rec:
                comp, key = rec["component"], rec["version_key"]
                version = {"text": key[:12], "title": f"{comp} {key}", "href": f"#/flywheel/component/{comp}"}
                return {**r, "role": own(rec), **({"version": version} if comp in comps else {})}
            harnessed = any(c not in artefacts for c in r["approved"])
            return {**r, "role": ("current" if r["reference"] else "approved") if harnessed else None}

        return {**d, "rows": [role(r) for r in d["rows"]], "not_comparable": [role(r) for r in d["not_comparable"]]}

    def bench_sides(self, d: dict) -> dict:
        """A head-to-head's sides with their registry words from the suite's board, by run and subject."""
        try:
            board = self.bench_board(d["suite"]["id"])
        except Exception:  # noqa: BLE001  words only: the sides keep their runs and subjects
            return d
        keys = ("role", "upgrade", "version")
        said: dict = {}  # (run, subject): a row's words. (run, None): those that all the run's rows share
        for r in (*board["rows"], *board["not_comparable"]):
            words = {k: r[k] for k in keys if r.get(k)}
            said[(r["run"], r["subject"])] = words
            said[(r["run"], None)] = words if said.get((r["run"], None), words) == words else {}

        def side(s: dict) -> dict:
            return {**s, **said.get((s.get("ref"), s.get("subject") or None), {})}

        return {**d, "a": side(d["a"]), "b": side(d["b"])}

    def bench_compare(self, a: str, b: str = "", subjects: tuple = ()) -> dict:
        """lib.bench.compare of B against A (b empty: two subjects of one run), its strip and each flip's videos/."""
        if len(subjects) > BENCH_SUBJECTS or not all(isinstance(s, str) and 0 < len(s) <= 200 for s in subjects):
            raise BadKey("subject: at most two, A's then B's")
        d = lib_bench.compare(self, a, b or None, tuple(subjects))
        for m in d["metrics"]:
            for f in (x for w in ("pass_to_fail", "fail_to_pass") for x in (m.get("flips") or {}).get(w, [])):
                f.update(
                    {
                        f"videos_{s}": layout.run_prefix("alpasim", f[f"launch_{s}"], "artifacts") + "videos/"
                        if f.get(f"launch_{s}")
                        else None
                        for s in ("a", "b")
                    }
                )
        refs = [d["a"]["ref"], *([d["b"]["ref"]] if d["b"]["ref"] != d["a"]["ref"] else [])]
        return self.bench_sides(
            {
                **d,
                "strip": bench_strip(d),
                "commands": [
                    hints.cmd(["flywheel", "bench", "compare"], *refs, subject=list(subjects) or None),
                    *([hints.cmd(["runs", "diff"], *refs)] if len(refs) == 2 else []),
                ],
            }
        )

    def approved_runs(self) -> dict[str, list[str]]:
        """lib.flywheel.approved_runs, kept 30 s ({} when the registry does not read: no mark)."""
        try:
            return self.cache.get(("bench-approved",), 30, lambda: lib_flywheel.approved_runs(self))
        except Exception:  # noqa: BLE001  a badge, not the page: without the registry the run page shows no mark
            return {}

    def flywheel_of(self, sid: str | None) -> list[dict] | None:
        """A stage's Flywheel group (STEP_ROLES): each component's live version and state, or an artefact's newest
        approved run (current). None without a readable Spec."""
        roles = STEP_ROLES.get(sid or "")
        if not roles:
            return None
        try:
            v = self.flywheel_view()
        except Exception:  # noqa: BLE001  a badge: the band and the Flywheel page say why the Spec does not read
            return None
        if not v.get("setup") or v.get("error"):
            return None
        return [
            {k: c.get(k) for k in ("component", "role", "live", "state", "artefact", "current")}
            for c in v.get("components") or []
            if c.get("role") in roles
        ]

    def loop_verdict(self, children: list) -> dict | None:
        """An improve loop's verdict in states, kept 60 s. None without criteria or readable files."""
        run = next((c for c in children or [] if c.get("dir") == lib_flywheel.IMPROVE), None)
        if run is None:
            return None
        try:
            return self.cache.get(
                ("loop-verdict", run["run_id"]),
                60,
                lambda: lib_flywheel.verdict_summary(lib_flywheel.improve_verdict(self, children)),
            )
        except Exception:  # noqa: BLE001  the row keeps its run links; the verdict run's page says why
            return None

    def batch_vs(self, prefix: str) -> dict | None:
        """A library batch's verdict against its baseline (gates.json), and the approved components that ran that
        baseline. None without a baseline."""
        g = self._batch_file(prefix + "gates.json", 0)
        bl = g.get("baseline") if isinstance(g, dict) and isinstance(g.get("baseline"), dict) else {}
        rid, verdict = bl.get("run_id"), bl.get("verdict")
        if not (isinstance(rid, str) and prefixes.RUN_ID.fullmatch(rid) and verdict in lib_bench.P.VERDICTS):
            return None
        ref = f"{lib_bench.KINDS['library']['stage']}/{rid}"
        return {"verdict": verdict, "baseline": ref, "approved": self.approved_runs().get(ref, [])}

    # --- Graded by plugin (a driver that ran as a plugin: its code could change its metrics) --------------------------
    def _graded_drivers(self, ref, stage: str, name: str, side: str | None = None) -> set[str]:
        """The drivers that file name's graded_by marks plugin in run ref: gates.json {driver: plugin}, or one side of
        a gate.json. A gate.json is kept for good: a Flywheel run writes it once."""
        st, _, rid = ref.partition("/") if isinstance(ref, str) else ("", "", "")
        if st != stage or not prefixes.RUN_ID.fullmatch(rid):
            return set()
        key = layout.run_prefix(stage, rid, "artifacts") + name
        try:
            doc = self.get_json("gpu", key, ttl=KEEP) if stage == lib_flywheel.GATE else self._batch_file(key, 600)
        except Exception:  # noqa: BLE001  the row keeps its other marks
            return set()
        by = doc.get("graded_by") if isinstance(doc, dict) and isinstance(doc.get("graded_by"), dict) else {}
        by = by.get(side) if side and isinstance(by.get(side), dict) else ({} if side else by)
        return {d for d, x in by.items() if isinstance(d, str) and AL.DRIVER_RE.fullmatch(d) and x == AL.PLUGIN_GRADED}

    def _batch_file(self, key: str, ttl: float):
        """A library batch's gates.json, written before its end: kept for good once the batch is final (run_final),
        else ttl s (0: not kept)."""
        if self.run_final("gpu", key):
            return self.get_json("gpu", key, ttl=KEEP)
        return self.get_json("gpu", key, ttl=ttl) if ttl else self.read_json("gpu", key)

    def batch_graded(self, ref: str) -> set[str]:
        """A board row's mark: the plugin-graded drivers of a library batch (its gates.json graded_by)."""
        return self._graded_drivers(ref, lib_bench.KINDS["library"]["stage"], "gates.json")

    def gate_graded(self, g: dict) -> dict:
        """A gate row or decision with graded: its candidate batch's drivers that ran as plugins, if any."""
        got = self._graded_drivers(g.get("gate") or g.get("run"), lib_flywheel.GATE, "gate.json", "candidate")
        return {**g, "graded": ", ".join(sorted(got))} if got else g

    # --- Policy candidates (a trained driver plugin, byo-models D6-D7) ------------------------------------------------
    @staticmethod
    def candidate_labels(rj) -> dict[str, str]:
        """{candidate run ID: driver label} of the Policy candidates in a batch's run.json results[], in order."""
        rows = rj.get("results") if isinstance(rj, dict) and isinstance(rj.get("results"), list) else []
        out: dict[str, str] = {}
        for r in rows:
            x = r.get("driver") if isinstance(r, dict) else None
            if isinstance(x, str) and AL.DRIVER_RE.fullmatch(x) and AL.candidate_of(x):
                out.setdefault(AL.candidate_of(x), x)
        return out

    def policy_candidate(self, cid: str, quiet: bool = True) -> dict | None:
        """A Policy candidate, None unless a driver plugin's. quiet: also None on a failed read (a badge)."""

        def fetch() -> dict | None:
            reg = lib_flywheel.home(self)
            doc = reg.read_json("gpu", reg.run_base("gpu", CANDIDATE, cid) + "candidate.json")
            if not isinstance(doc, dict) or doc.get("artefact") != "driver_plugin":
                return None
            comp, key = doc.get("component"), doc.get("version_key")
            try:
                rkey = layout.registry_key(comp, key)
            except (ValueError, TypeError, KeyError):
                return None
            reg.check_key("gpu", rkey)
            rec = reg.read_json("gpu", rkey)
            ok = isinstance(rec, dict) and not lib_flywheel.FW.record_errors(rec, rkey)
            driver = (doc.get("values") if isinstance(doc.get("values"), dict) else {}).get("driver")
            return {
                "run": f"{CANDIDATE}/{cid}",
                "run_id": cid,
                "component": comp,
                "version": key,
                "driver": driver if isinstance(driver, str) and AL.DRIVER_RE.fullmatch(driver) else None,
                "state": rec["state"] if ok else None,
            }

        if not (isinstance(cid, str) and prefixes.RUN_ID.fullmatch(cid)):
            return None
        try:
            return self.cache.get(("policy-candidate", cid), 20, fetch)
        except Exception:  # noqa: BLE001  a badge: the candidate's run page says why it does not read
            if quiet:
                return None
            raise

    def batch_candidates(self, rj) -> list[dict]:
        """A batch's first CANDIDATES_SHOWN Policy candidates for its run page, each with its label."""
        got = self.candidate_labels(rj)
        ids = list(got)[:CANDIDATES_SHOWN]
        found = list(self.pool.map(self.policy_candidate, ids))
        return [
            {"label": got[cid], **(c or {"run": f"{CANDIDATE}/{cid}", "run_id": cid, "component": None, "state": None})}
            for cid, c in zip(ids, found)
        ]

    def plugin_waits(self, names) -> tuple[list[dict], int]:
        """(decisions that wait on a driver plugin's version, count of open versions of names). Such a version has no
        gate: it waits by the newest passing batch that ran its candidate (byo-models D7)."""
        want: dict[str, tuple[str, dict]] = {}  # candidate run ID -> (component, version row of registry show)
        n = 0
        for name in names:
            for v in lib_flywheel.show(self, name)["versions"]:
                if v["state"] not in lib_flywheel.OPEN:
                    continue
                n += 1
                ref = v.get("values_ref") if isinstance(v.get("values_ref"), dict) else {}
                for run in (ref.get("run"), *(e.get("run") for e in v["evidence"])):
                    stage, _, rid = str(run or "").partition("/")
                    if stage == CANDIDATE and prefixes.RUN_ID.fullmatch(rid):
                        want.setdefault(rid, (name, v))
        if not want:
            return [], n
        folders = sorted(self.run_folders_listed("gpu", BATCH)["folders"], reverse=True)[:PLUGIN_BATCHES]
        docs = list(self.pool.map(lambda f: self.get_json("gpu", f[1] + "run.json"), folders))
        out, done = [], set()
        for (rid, prefix), rj in zip(folders, docs):  # newest first: each open version once, by its newest batch
            if not isinstance(rj, dict) or rj.get("run_id") != rid:
                continue
            hits = [
                c for c in self.candidate_labels(rj) if c in want and (want[c][0], want[c][1]["version"]) not in done
            ]
            if not hits:
                continue
            verdict = lib_flywheel.FW.evidence_verdict(BATCH, rj, self.get_json("gpu", prefix + "gates.json"))
            if verdict not in lib_flywheel.FW.PASSING:
                continue
            for cid in hits:
                name, v = want[cid]
                if (name, v["version"]) in done:
                    continue
                done.add((name, v["version"]))
                out.append(
                    {
                        "kind": "decide",
                        "component": name,
                        "version": v["version"],
                        "state": v["state"],
                        "batch": f"{BATCH}/{rid}",
                        "candidate": f"{CANDIDATE}/{cid}",
                        "verdict": verdict,
                        "graded_by": "plugin",
                        "at": name_time(rid),
                    }
                )
        return out, n

    def flywheel_plugin_decision(self, batch, candidate) -> dict:
        """The Decision panel of a driver plugin's version on a batch that ran its candidate, in decision_view's form.
        The launcher checks again that each launch of the label ran every value of the version (byo-models D7).
        NotFound unless the batch's run.json names the candidate and its candidate.json is a driver plugin's."""
        if not all(isinstance(x, str) and prefixes.RUN_ID.fullmatch(x) for x in (batch, candidate)):
            raise BadKey("batch and candidate: the run IDs of an alpasim-batch run and of its Policy candidate")
        prefix = self.run_base("gpu", BATCH, batch)
        self.check_key("gpu", prefix)
        rj = self.read_json("gpu", prefix + "run.json")
        if not isinstance(rj, dict) or rj.get("run_id") != batch:
            raise NotFound(f"{BATCH}/{batch} has no run.json that names it: there is no evidence to decide on yet")
        if candidate not in self.candidate_labels(rj):
            raise NotFound(f"{BATCH}/{batch} ran no driver of {CANDIDATE}/{candidate} (<driver>@candidate:<run-id>)")
        c = self.policy_candidate(candidate, quiet=False)
        if c is None:
            raise NotFound(f"{CANDIDATE}/{candidate} has no candidate.json of a driver plugin")
        try:
            artefact = lib_flywheel.SPEC.component(lib_flywheel.spec(), c["component"])["artefact"]
        except lib_flywheel.SPEC.SpecError as e:
            raise BadKey(str(e)) from None
        if artefact != "driver_plugin":
            raise BadKey(f"{c['component']}: not a component with artefact: driver_plugin in the Spec")
        verdict = lib_flywheel.FW.evidence_verdict(BATCH, rj, self.read_json("gpu", prefix + "gates.json"))
        comp, ev, state = c["component"], f"{BATCH}/{batch}", c["state"]
        # A train-set batch ran on scenes that a driver may train on: never an approval's evidence, even with
        # --override (bin/flywheel.py refuses it). A reject stays possible
        params = rj.get("params") if isinstance(rj.get("params"), dict) else {}
        train = params.get("split_set") == "train"
        return {
            "operate": self.operate,
            "batch": ev,
            "candidate": c["run"],
            "component": comp,
            "version": c["version"],
            "driver": c["driver"],
            "verdict": verdict,
            "state": state,
            "graded_by": "plugin",
            # no gate: the batch is the evidence, so no live version to go stale and no pair to compare
            "stale": False,
            "comparable": True,
            "approve": state == "candidate" and not train,
            "reject": state in lib_flywheel.OPEN,
            "override": verdict not in lib_flywheel.FW.PASSING,
            "train": train,
            "commands": {
                "approve": hints.cmd(["flywheel", "registry", "approve"], comp, c["run"], evidence=ev),
                "reject": hints.cmd(["flywheel", "registry", "reject"], comp, c["run"], evidence=ev, note="<why>"),
            },
        }

    def gate_pair(self, prefix: str) -> dict | None:
        """A gate's baseline and candidate batches and the candidate's suite. None when one does not read."""
        g = self.read_json("gpu", prefix + "gate.json")
        refs = [
            ((g.get(k) or {}).get("run") if isinstance(g, dict) and isinstance(g.get(k), dict) else None)
            for k in ("baseline", "candidate_batch")
        ]
        stage = lib_bench.KINDS["library"]["stage"]
        if not all(
            isinstance(x, str) and x.partition("/")[0] == stage and prefixes.RUN_ID.fullmatch(x.partition("/")[2])
            for x in refs
        ):
            return None
        rj = self.read_json("gpu", layout.run_prefix(stage, refs[1].partition("/")[2], "artifacts") + "run.json")
        suite = lib_bench.suite_of("library", rj) if isinstance(rj, dict) else None
        return {"suite": suite["id"], "a": refs[0], "b": refs[1]} if suite else None

    # --- A pin component's versions in words (versions.py) ------------------------------------------------------------
    # The registry holds no pin value: a version's values come from the deployed pins.env, the checkout or its
    # candidate.json, whichever gives its version key
    def candidate_doc(self, ref) -> dict | None:
        """A candidate run's candidate.json (home GPU region), kept for good, a missing one too: the CLI writes it once,
        before the record that names the run. None when it does not read."""
        stage, _, cid = str(ref or "").partition("/")
        if stage != CANDIDATE or not prefixes.RUN_ID.fullmatch(cid):
            return None
        try:
            reg = lib_flywheel.home(self)
            key = reg.run_base("gpu", CANDIDATE, cid) + "candidate.json"
            doc = reg.get_json("gpu", key, ttl=KEEP, missing_ttl=KEEP)
        except Exception:  # noqa: BLE001  words only: the version keeps its key
            return None
        return doc if isinstance(doc, dict) and not doc.get("_unreadable") else None

    def spec_components(self) -> dict[str, dict]:
        """{name: the Spec's component} ({} when the Spec does not read: the pages say why)."""
        try:
            return {c["name"]: c for c in lib_flywheel.spec()["components"]}
        except Exception:  # noqa: BLE001
            return {}

    def deployed_values(self) -> dict | None:
        """{PIN_<name>: value} of the deployed pins.env (lib.flywheel.deployed), None when it does not read."""
        try:
            return lib_flywheel.deployed(self)[0]
        except Exception:  # noqa: BLE001
            return None

    def values_of(self, comp: dict, key, cand=None) -> dict | None:
        """{pin: value} of a pin component's version key, from the deployed pins.env, the checkout or the overrides of
        cand's candidate.json. Else None."""
        if not comp.get("pins") or not isinstance(key, str):
            return None
        for env in (self.deployed_values(), common_pins.env()):
            got = lib_flywheel.SPEC.pin_values(comp, env) if env else None
            if got and lib_flywheel.SPEC.version_key(got) == key:
                return got["pins"]
        doc = self.candidate_doc(cand)
        over = doc.get("overrides") if doc and doc.get("version_key") == key else None
        return {p: over[p] for p in comp["pins"] if p in over} if isinstance(over, dict) else None

    def upgrade_of(self, comp: dict, key, cand=None, live=None) -> dict | None:
        """A pin component's candidate version as an upgrade from the live values. None without its values."""
        new = self.values_of(comp, key, cand)
        if not new:
            return None
        words = upgrade_words(comp["pins"], self.live_values(comp, cand, live), new)
        return {**words, "component": comp["name"], "href": f"#/flywheel/component/{comp['name']}"} if words else None

    def live_values(self, comp: dict, cand=None, live=None) -> dict | None:
        """The live values in a candidate's candidate.json, else those of the gate's live version key."""
        doc = self.candidate_doc(cand) or {}
        old = doc.get("live") if isinstance(doc.get("live"), dict) else None
        return old if old is not None or not live else self.values_of(comp, live)

    def live_words(self, comp: dict, cand=None, live=None) -> dict | None:
        """The live version that a gate compared with, in words (AlpaSim v2026.12). None without its values."""
        words = version_words(comp.get("pins"), self.live_values(comp, cand, live)) if comp.get("pins") else None
        return {**words, "href": f"#/flywheel/component/{comp['name']}"} if words else None

    def gate_doc(self, ref) -> dict | None:
        """A gate run's gate.json, kept for good: the gate writes it once, last. None when it does not read."""
        stage, _, rid = str(ref or "").partition("/")
        if stage != lib_flywheel.GATE or not prefixes.RUN_ID.fullmatch(rid):
            return None
        try:
            g = self.get_json("gpu", self.run_base("gpu", stage, rid) + "gate.json", ttl=KEEP, missing_ttl=3600)
        except Exception:  # noqa: BLE001  words only
            return None
        return g if isinstance(g, dict) and not g.get("_unreadable") else None

    def gate_upgrade(self, g, comps: dict | None = None) -> dict | None:
        """upgrade_of a gate's version, from a gate row, a decision or gate.json. version keeps the key (title)."""
        comps = self.spec_components() if comps is None else comps
        c = comps.get(g.get("component")) if isinstance(g, dict) else None
        if not c or not c.get("pins"):
            return None
        key = g.get("version") or g.get("version_key")
        up = self.upgrade_of(c, key, g.get("candidate"), g.get("gate_live") or g.get("live_version_key"))
        return {**up, "version": key} if up else None

    def gate_upgrade_at(self, prefix: str) -> dict | None:
        """gate_upgrade of the gate.json under a gate run's prefix."""
        try:
            g = self.get_json("gpu", prefix + "gate.json", ttl=KEEP, missing_ttl=3600)
        except Exception:  # noqa: BLE001  words only: the page keeps the component and key
            return None
        return self.gate_upgrade(g) if isinstance(g, dict) and not g.get("_unreadable") else None

    def named_upgrades(self, d: dict) -> dict:
        """The overview with each pin upgrade in words (AlpaSim v2026.12 → 9b9b9b9b9b9b) and each component's version
        in use (named)."""
        comps = self.spec_components()
        gates = [{**g, "upgrade": self.gate_upgrade(g, comps)} for g in d.get("gates") or []]
        by_run = {g["run"]: g["upgrade"] for g in gates}

        def turn(steps: list) -> list:
            first = steps[0] if steps and steps[0].get("key") == "candidate" else None
            ref = first.get("ref") if first else None
            doc = self.candidate_doc(ref) if ref else None
            up = self.gate_upgrade({**doc, "candidate": ref}, comps) if doc else None
            return [{**first, "sub": up["text"], "upgrade": up}, *steps[1:]] if up else steps

        # an artefact's version in use (current) by its record's run
        runs = {}
        if any(c.get("current") and not c.get("live") for c in d.get("components") or []):
            try:
                recs = lib_flywheel.records(lib_flywheel.home(self))["records"]
            except Exception:  # noqa: BLE001  words only: the row keeps its key
                recs = []
            runs = {(r["component"], r["version_key"]): r.get("values_ref") for r in recs}

        def live(c: dict) -> dict:
            comp = comps.get(c.get("component")) or {}
            if not comp.get("pins"):
                art = self.artefact_words(runs.get((c.get("component"), c.get("current"))))
                return {**c, "named": art} if art else c
            got = self.values_of(comp, c.get("live")) if c.get("live") else None
            return {**c, "named": version_words(comp["pins"], got)} if got else c

        # stale evidence gets the plan of its gate again
        cand = {g["run"]: g.get("candidate") for g in gates}
        waiting = [
            {**w, "upgrade": by_run.get(w.get("gate")), **self.gate_again(w, cand.get(w.get("gate")))}
            if w["kind"] == "decide"
            else w
            for w in d["waiting"]
        ]
        st, tu = d.get("steps") or {}, d.get("turns") or {}
        return {
            **d,
            "components": [live(c) for c in d.get("components") or []],
            "gates": gates,
            "waiting": waiting,
            **({"steps": {**st, "meta": turn(st["meta"])}} if st.get("meta") else {}),
            **({"turns": {**tu, "meta": [turn(t) for t in tu["meta"]]}} if tu.get("meta") else {}),
        }

    def name_gate_line(self, d: str, info: dict) -> None:
        """A gate run's list Result names its upgrade in place of its component and key, and keeps the verdict."""
        line = info.get("result") if d == "flywheel-gate" else None
        up = self.gate_upgrade_at(info["prefix"]) if isinstance(line, dict) and info.get("prefix") else None
        if up:
            info["result"] = {**line, "text": up["text"], "href": up["href"]}

    def named_versions(self, c: dict, comps: dict) -> dict:
        """A component page's versions in words (named) and its tool (the first pin's, or an artefact's model)."""
        comp = comps.get(c["component"]) or {"name": c["component"], "pins": c.get("pins")}
        # the candidate run of each version: its evidence or values_ref, else a gate that names it
        cands = {g["version"]: g.get("candidate") for g in c.get("gates") or [] if g.get("candidate")}

        def cand_of(v: dict) -> str | None:
            ref = v.get("values_ref") if isinstance(v.get("values_ref"), dict) else {}
            runs = [str(e.get("run") or "") for e in v.get("evidence") or [] if isinstance(e, dict)]
            own = next((r for r in [*runs, str(ref.get("run") or "")] if r.startswith(CANDIDATE + "/")), None)
            return own or cands.get(v["version"])

        def named(v: dict) -> dict | None:
            if comp.get("pins"):
                return version_words(comp["pins"], self.values_of(comp, v["version"], cand_of(v)))
            return self.artefact_words(v.get("values_ref"))

        versions = [{**v, "named": named(v)} for v in c["versions"]]
        # an artefact's model: that of its version in use, else of the newest
        shown = next((v for v in versions if v.get("current")), versions[0] if versions else None)
        model = (shown.get("named") or {}).get("tool") if shown and not comp.get("pins") else None
        tool = tool_name(comp.get("pins")) or ({"name": model, "kind": "model"} if model else None)
        return {**c, "tool": tool, "versions": versions}

    def artefact_words(self, ref) -> dict | None:
        """An artefact version's run in words (Alpamayo (1.5) from AlpaGym …hwr1a). None for a Policy candidate (its
        page names it) or a ref that is not a run."""
        run = ref.get("run") if isinstance(ref, dict) and isinstance(ref.get("run"), str) else ""
        stage, _, rid = run.partition("/")
        if stage == CANDIDATE or not layout.STAGE_RE.fullmatch(stage) or not prefixes.RUN_ID.fullmatch(rid):
            return None
        try:
            reg = lib_flywheel.home(self)
            doc = reg.get_json("gpu", reg.run_base("gpu", stage, rid) + "run.json", missing_ttl=3600)
        except Exception:  # noqa: BLE001  words only: the version keeps its key
            doc = None
        return trained_words(run, run_model(doc) if isinstance(doc, dict) and not doc.get("_unreadable") else None)

    def trained_from(self, rid: str) -> str | None:
        """The run whose weights an AlpaGym run started from (run.json init_alpagym_run). None for the released weights
        or an unreadable run.json."""
        if not prefixes.RUN_ID.fullmatch(rid):
            return None
        try:
            doc = self.get_json("gpu", self.run_base("gpu", "alpagym", rid) + "run.json", missing_ttl=3600)
        except Exception:  # noqa: BLE001  words only: the row keeps its subject
            return None
        p = doc.get("params") if isinstance(doc, dict) and isinstance(doc.get("params"), dict) else {}
        init = p.get("init_alpagym_run")
        return f"alpagym/{init}" if isinstance(init, str) and prefixes.RUN_ID.fullmatch(init) else None

    def newest_loops(self) -> dict:
        """The newest LOOPS_SHOWN improve loops, from the one ListExecutions page that the line and the flywheel share,
        so a refresh lists them once."""
        page = self.execution_page(IMPROVE_MACHINE)
        return {"items": page["items"][:LOOPS_SHOWN], "more": page["more"] or len(page["items"]) > LOOPS_SHOWN}

    def evaluation_verdicts(self, alpasim: set[str]) -> dict[str, dict]:
        """{AlpaSim run ID: verdict} of the evaluations in the newest improve loops. {} without the state machine."""
        try:
            page = self.newest_loops()
        except Exception:  # noqa: BLE001  not deployed or not readable: the rows keep their run links
            return {}

        def one(x) -> list[tuple[str, dict]]:
            try:
                kids = (self.pipeline_children(IMPROVE_MACHINE, x["arn"]) or {}).get("runs", [])
            except Exception:  # noqa: BLE001
                return []
            hits = [c["run_id"] for c in kids if c.get("dir") == "alpasim" and c.get("run_id") in alpasim]
            v = self.loop_verdict(kids) if hits else None
            return [(r, v) for r in hits] if v else []

        return dict(p for got in self.pool.map(one, page["items"]) for p in got)

    # --- Promote an Alpamayo export build (the run page's Promote, --operate) -------------------------------------
    def promote_view(self, run_id: str) -> dict:
        """The Promote section of an alpamayo-export run: lib.promote.state and what the confirmation shows. A read:
        the page shows it with --operate only, and reads the accuracy file through its no-store text route."""
        st = promote.state(self, run_id)
        plan, region = st["plan"] or {}, self.aws.region
        launch = plan.get("launch")
        return {
            "run_id": st["run_id"],
            "ok": st["ok"],
            "promoted": st["promoted"],
            "reasons": st["reasons"],
            "source": plan.get("source"),
            "dest": plan.get("dest"),
            "wheel": plan.get("wheel"),
            "sha256": plan.get("sha256"),
            "accuracy": f"{st['folder']}accuracy/summary.json" if plan else None,
            "command": self.copy_cmd(["data", "promote-export", st["run_id"]]),
            "launch": as_profile(f"{hints.prog()} {launch} --region {region}", aws_profile()) if launch else None,
            "scenes": plan.get("scenes"),
            "writes": promote.WRITES,
        }

    def promote_export(self, req: dict) -> dict:
        """data promote-export with the operator's credentials: the dry run, or after a passing one the copy. One at a
        time, --operate only. Refused unless lib.promote.state passes, and the launcher checks again."""
        if not self.operate:
            raise Forbidden(f"read-only: start {hints.cmd('ui', operate=True)} to promote an export build")
        if not isinstance(req, dict) or set(req) != {"run", "dry_run"} or not isinstance(req["dry_run"], bool):
            raise BadKey('body must be {"run": <run ID>, "dry_run": true|false} and nothing else')
        view = self.promote_view(req["run"])
        if not view["ok"]:
            raise Forbidden("refused: " + "; ".join(view["reasons"]))
        run = view["run_id"]
        return {
            **self._start(
                [promote.LAUNCHER],
                {"RUN": run},
                self.aws.env,
                hints.cmd(["data", "promote-export", run]),
                req["dry_run"],
                {"promote": run, "what": f"{view['source']} → {promote.EXC.PLUGIN_PREFIX}/{run}/"},
                "a promotion",
            ),
            "promotion": view,
        }

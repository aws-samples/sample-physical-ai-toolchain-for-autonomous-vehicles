"""The Scenarios page: the scenario preview runs and the view of one (docs/scenario-builder.md).
It reads only and starts nothing, also with --operate: the next steps are plan lines to copy."""

from __future__ import annotations

from pipeline_cli.core import hints, prefixes
from pipeline_cli.core.errors import BadKey, NotFound
from pipeline_cli.lib import scenario as lib_scenario
from pipeline_cli.lib.store import KEEP
from pipeline_cli.ui.app_common import ended_key
from pipeline_cli.ui.results_scenario import (
    MEDIA,
    RECORD,
    SPEC,
    SPEC_MAX,
    VERDICT,
    effects,
    kind_word,
    outcome,
    record_out,
    verdict_out,
    videos_out,
)
from pipeline_cli.ui.results_words import COMMAND_MAX, _clean

D = lib_scenario.STAGE
LIST_MAX = 60
ALPASIM_SCAN = 200  # the newest AlpaSim runs whose run.json the view reads for its OPENSCENARIO input
LIVE_S = 30  # how long a live run's files are kept (the pages read again every 15 s)
ENDED_MISSING_S = 3600  # how long an ended run's missing file stays missing (a failed preview writes no verdict)
# The page's words for each route label of lib.scenario.next_steps
STEP_SAY = {
    "Transfer": "Make the preview photoreal with Cosmos: its front video is the input, the spec's description "
    "and look the prompt.",
    "Route a": "Drive it in AlpaSim on its scene: each actor plays its bound track.",
    "Route b": "Make its multiview world-scenario controls with Cosmos 3.",
}
STEP_RUN = {"Transfer": "Transfer", "Route a": "AlpaSim", "Route b": "Cosmos 3"}


class ScenarioPages:
    def _scenario_json(self, prefix: str, keep: tuple | None, name: str):
        """A file of a preview run, kept LIVE_S while it runs. After the end it is read again under keep: a live read
        can have kept a 'not there' before the verdict, which comes last."""
        key = prefix + name
        if keep is None:
            return self.get_json("gpu", key, ttl=LIVE_S, missing_ttl=LIVE_S)
        return self.cache.get(
            ("scenario-json", key, keep),
            lambda v: ENDED_MISSING_S if v is None else KEEP,
            lambda: self.read_json("gpu", key),
        )

    def scenarios(self) -> dict:
        """The newest LIST_MAX preview runs, each with its outcome lamp and PhysicalAI-AV tag."""
        rows = self.runs(D)

        def one(r: dict) -> dict:
            keep = ended_key(r)
            ended = keep is not None
            try:
                rec = record_out(self._scenario_json(r["prefix"], keep, RECORD))
                raw = self._scenario_json(r["prefix"], keep, VERDICT)
                v = verdict_out(raw)
            except Exception:  # noqa: BLE001  a read that fails leaves its row without values (the list does not fail)
                rec, raw, v = None, None, None
            try:
                conf = self.run_confidential("gpu", D, r["run_id"], self.get_json("gpu", r["prefix"] + "run.json"))
            except Exception:  # noqa: BLE001  fail closed
                conf = True
            return {
                "run_id": r["run_id"],
                "status": r["status"],
                "time": r.get("time"),
                "name": rec["name"] if rec else None,
                "description": rec["description"] if rec else "",
                "route_word": rec["route_word"] if rec else None,
                "kind_word": (v or {}).get("kind_word") or kind_word(((rec or {}).get("expect") or {}).get("kind")),
                "verdict": outcome(v, videos_out(raw, secret=True)) if v else None,
                "keep": v["keep"] if v else None,
                "confidential": conf,
                "ended": ended,
            }

        return {
            "runs": list(self.pool.map(one, rows[:LIST_MAX])),
            "more": max(0, len(rows) - LIST_MAX),
            "commands": [
                ["The templates, the example specs and the field table", hints.cmd(["scenario", "templates"])],
                ["Compile a spec and check it", hints.cmd(["scenario", "compile", "<spec.yaml>"])],
                [
                    "Preview the compiled folder (a CPU Batch job)",
                    hints.cmd(["scenario", "preview", "<compiled-folder>"]),
                ],
            ],
        }

    def scenario_children(self, run_id: str, xosc: str | None) -> list[dict]:
        """The runs made from a preview: its children, then the newest AlpaSim runs whose OPENSCENARIO input is xosc.
        Another preview of the same folder lists the same AlpaSim runs."""

        def uses(r: dict) -> bool:
            try:
                doc = self.get_json("gpu", r["prefix"] + "run.json")
            except Exception:  # noqa: BLE001  unreadable: not listed
                return False
            ins = doc.get("inputs") if isinstance(doc, dict) and isinstance(doc.get("inputs"), list) else []
            return any(isinstance(e, dict) and e.get("name") == "openscenario" and e.get("uri") == xosc for e in ins)

        def fetch() -> list[dict]:
            out = [{**c, "via": "parent"} for c in self.children(D, run_id)]
            if xosc:
                seen = {(c["dir"], c["run_id"]) for c in out}
                rows = [r for r in self.runs("alpasim")[:ALPASIM_SCAN] if ("alpasim", r["run_id"]) not in seen]
                out += [
                    {
                        "dir": "alpasim",
                        "run_id": r["run_id"],
                        "status": r["status"],
                        "time": r.get("time"),
                        **({"result": r["result"]} if r.get("result") else {}),
                        "via": "openscenario",
                    }
                    for r, ok in zip(rows, self.pool.map(uses, rows))
                    if ok
                ]
            return out

        return self.cache.get(("scenario-children", run_id, xosc), 60, fetch)

    def _next_steps(self, run_id: str, doc: dict, scenario: dict, bucket: str, keep: bool, clean: bool) -> list[dict]:
        """lib.scenario.next_steps as {say, run, cmd}, with no line that Validate refuses (clean). A line that _clean
        would change is not the command it names, so it is left out."""
        try:
            steps = lib_scenario.next_steps(run_id, doc, scenario, bucket, keep=keep, clean=clean)
            out = [
                {"say": STEP_SAY.get(route, route), "run": STEP_RUN.get(route, route), "cmd": cmd}
                for route, cmd in steps
            ]
        except (ValueError, KeyError, TypeError, AttributeError):
            return []
        return [s for s in out if _clean(s["cmd"], COMMAND_MAX) == s["cmd"]]

    def scenario(self, run_id: str) -> dict:
        """One preview run's view, with no plan lines before a verdict.
        The videos carry flags only for PhysicalAI-AV data."""
        if not prefixes.RUN_ID.fullmatch(run_id or ""):
            raise BadKey("bad run")
        prefix = self.run_base("gpu", D, run_id)
        self.check_key("gpu", prefix)
        info = self.run_row("gpu", D, run_id)
        keep = ended_key(info)
        ended = keep is not None
        objects = self.run_files("gpu", D, run_id, keep=keep)["objects"]
        names = {o["key"][len(prefix) :] for o in objects if o["key"].startswith(prefix)}
        if not names and not info.get("has_run_json") and not info.get("status"):  # a running preview has a status
            raise NotFound(f"no scenario preview run {run_id}")
        doc = self._scenario_json(prefix, keep, RECORD) if RECORD in names else None
        rec = record_out(doc)
        raw = self._scenario_json(prefix, keep, VERDICT) if VERDICT in names else None
        v = verdict_out(raw)
        run_doc = self.get_json("gpu", prefix + "run.json")
        rj = run_doc if isinstance(run_doc, dict) and not run_doc.get("_unreadable") else {}
        secret = self.run_confidential("gpu", D, run_id, run_doc)
        shown = videos_out(raw, secret) if v else None
        bucket = self.bucket_or_404("gpu")
        media = {k: prefix + rel for k, rel in MEDIA.items() if rel in names}
        ready = rec and v and "front" in media
        return {
            "run_id": run_id,
            "status": info.get("status"),
            "ended": ended,
            "prefix": prefix,
            "bucket_uri": f"s3://{bucket}/",
            "confidential": secret,
            "scenario": rec,
            "verdict": v,
            "outcome": outcome(v, shown) if v else None,
            "videos": shown,
            "effects": effects(rec),
            "spec": self._spec_text(prefix, ended) if SPEC in names else None,
            "media": media,
            "children": self.scenario_children(run_id, lib_scenario.compiled_xosc(rj)),
            "next": self._next_steps(run_id, rj, doc, bucket, v["keep"], shown["clean"]) if ready else [],
            "commands": [
                *([] if ended else [["Follow the run until it ends", hints.cmd(["runs", "watch", f"{D}/{run_id}"])]]),
                ["Check the run's files and print its verdict", hints.cmd(["scenario", "show", run_id])],
                ["The run's record and status", hints.cmd(["runs", "show", f"{D}/{run_id}"])],
            ],
        }

    def _spec_text(self, prefix: str, ended: bool) -> dict:
        """The run's input/scenario.yaml as redacted text, up to SPEC_MAX characters."""
        key = prefix + SPEC

        def fetch() -> dict:
            t = self.text("gpu", key, False)
            return {"key": key, "text": t["text"][:SPEC_MAX], "truncated": t["truncated"] or len(t["text"]) > SPEC_MAX}

        return self.cache.get(("scenario-spec", key), KEEP if ended else LIVE_S, fetch)

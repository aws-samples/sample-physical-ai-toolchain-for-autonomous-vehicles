"""App: what the page reads and starts, without HTTP (the tests call it directly)."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import urllib.parse
from pipeline_cli.core import aws as core_aws, hints, mask, prefixes
from pipeline_cli.core.errors import BadKey, Forbidden, NotFound
from pipeline_cli.lib import diskcache, launch as lib_launch
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import flywheel as lib_flywheel
from pipeline_cli.lib import follow as lib_follow
from pipeline_cli.lib import recording as lib_recording
from pipeline_cli.lib import rollout_judge as lib_rj
from pipeline_cli.lib import scenario as lib_scenario
from pipeline_cli.lib.reader import Reader
from pipeline_cli.lib.runs import (
    LAYOUT_BUCKET,
    local_ok,
    log_key_of,
    run_done,
    state,
    where_of,
)
from pipeline_cli.lib.sfn import IMPROVE_MACHINE
from pipeline_cli.lib.store import KEEP, CtxPool, Ttl, console, shared_reads
from pipeline_cli.ui.common import (
    QS,
    WITHHELD,
    as_profile,
    aws_profile,
    layout,
    pins,
    repo,
    stages,
)
from pipeline_cli.ui.checks import check_fix
from pipeline_cli.ui.launches import Checks, Launches
from pipeline_cli.ui.media import WARM_RUNS, Ahead, Parts, Warm, lead_video, video_cache_mb
from pipeline_cli.ui.app_common import (
    CAPTIONS_SUFFIX,
    IMPROVE_ENV,
    SHARED_S,
    STEPS,
    STEP_DIRS,
    UPLOADS,
    _held_of,
    io_kind,
)
from pipeline_cli.ui.app_data import DataPages
from pipeline_cli.ui.app_desktop import DesktopPages
from pipeline_cli.ui.app_flywheel import FlywheelPages
from pipeline_cli.ui.app_launch import LaunchPages
from pipeline_cli.ui.app_ops import OpsPages
from pipeline_cli.ui.app_runs import RunPages, input_refusal, refusal_words
from pipeline_cli.ui.app_scenarios import ScenarioPages
from pipeline_cli.ui.app_stations import StationPages
from pipeline_cli.ui.results import finish_line, results_spec
from pipeline_cli.ui.results_cosmos import run_model
from pipeline_cli.ui.results_flywheel import CONF_STEPS
from pipeline_cli.ui.results_words import _clean


def _list_model(doc) -> dict:
    """A run list row's model for the Input column, on one line and cut, or nothing."""
    m = run_model(doc)
    return {"model": mask.one_line(m, 80)} if m else {}


def vew_url() -> str | None:
    """The Open Virtual Engineering Workbench address (pai.toml [ui] vew_url). None when unset, not https:// or
    unreadable."""
    cfg = repo.config()
    try:
        url = cfg.effective().get("vewUrl")
    except cfg.ConfigError:
        return None
    return url if isinstance(url, str) and re.fullmatch(r"https://[^\s\x00-\x1f\x7f]+", url) else None


# Past its TTL, a kept read answers at once while a background read replaces it, except FRESH_GETS (server.py)
STALE_S = KEEP
# Final runs' texts, kept redacted in memory only (R-CONF masks each answer)
FINAL_TEXTS = 64
# How long a log's R-CONF decision is kept (as run_confidential's)
LOG_CONFIDENTIAL_S = 3600
# Keep-warm: read the line every WARM_EVERY_S while the page asked something in the last KEEP_WARM_S, so a page opened
# again finds recent values
KEEP_WARM_S = 10 * 60
WARM_EVERY_S = 120
NEW_DRIVE = "<new-drive-id>"


# The home line's groups and labels in order (pipeline.js buildLine)
PARTS = {"data": "Data", "generate": "Generate", "evaluate": "Train and evaluate", "release": "Release"}
# The pinned model's live search index (a digest of the pins, no AWS read)
LIVE_INDEX = QS.index_version.index_name(pins.EMBED_MODEL_ID, pins.HF_MODELS[pins.EMBED_MODEL_ID])
# Reviewed label sets (pai-fiftyone labels-export). Training reads only datasets/labels/<set>/: the operator copies
# them there, never this page
LABEL_SET = re.compile(r"runs/desktop/labels/(?!\.+/)([A-Za-z0-9._-]{1,128})/")
_STAGE_FOLDER = re.compile(r"runs/stage=([a-z0-9][a-z0-9-]{0,40})(?:/dt=[0-9]{4}-[0-9]{2}-[0-9]{2})?/")


def folder_place(where: str, prefix: str) -> dict | None:
    """A Browse folder's kind for its breadcrumb and Open button: {kind: run, dir, id, prefix} or {kind: stage, dir},
    else None."""
    got = layout.parse_run_folder(LAYOUT_BUCKET[where], prefix)
    if got:
        return {"kind": "run", "dir": got["stage"], "id": got["run_id"], "prefix": got["prefix"]}
    m = _STAGE_FOLDER.fullmatch(prefix)
    if not m or not layout.run_dir_ok(LAYOUT_BUCKET[where], m.group(1)):
        return None
    return {"kind": "stage", "dir": m.group(1)}


class App(StationPages, RunPages, DataPages, LaunchPages, FlywheelPages, DesktopPages, OpsPages, ScenarioPages, Reader):
    """The Reader's data with the page's lamps, commands and actions."""

    def __init__(
        self,
        aws: core_aws.Aws,
        *,
        operate: bool = False,
        pool_size: int = 16,
        tracker: str | None = None,
        stale: float = STALE_S,
    ):
        super().__init__(aws, pool_size=pool_size, stale=stale)
        self.operate = operate
        self.tracker = tracker
        # The read-only page's restart line. serve() adds the session's flags
        self.operate_cmd = hints.cmd("ui", operate=True)
        # Own pools: a station and a run page's other reads wait on the Reader's pool, so one shared pool would lock up
        # under overlapping requests
        self.step_pool = CtxPool(max_workers=len(STEPS))
        self.page_pool = CtxPool(max_workers=8)
        self.final_texts = Ttl(limit=FINAL_TEXTS)
        # Half the video cache for read-ahead parts, half for final runs' parts (media.py)
        video_mem = video_cache_mb() << 20
        self.video_parts = Parts(video_mem - video_mem // 2)
        self.video_ahead = Ahead(video_mem // 2)
        # Its own pool, apart from those that a page waits on
        self.warm_pool = CtxPool(max_workers=2)
        self.video_warm = Warm()
        # An ended launch can have written what the Flywheel band shows
        self.launches = Launches(self.launch_confidential, self.launch_wrote)
        self.checks = Checks()
        self.accounts: set[str] = set()  # the credentials' account IDs (health sets them), masked in every answer
        self._accounts_tried = -1e9
        self.last_request = -math.inf  # monotonic time of the last /api/ request, not LOCAL_GETS (touch)

    def mask_known(self, text: str) -> str:
        """Mask this credential's bare account ID to its last 4 digits. Inside an ARN or a name it stays for links and
        Copy ARN (js/dom.js masks ARNs). Only this ID, not any 12-digit number."""
        if not self.accounts and time.monotonic() - self._accounts_tried > 60:  # once a minute while unreachable
            self._accounts_tried = time.monotonic()
            self.health()
        for a in self.accounts:
            text = re.sub(rf"(?<![\w:%-]){a}(?![\w:-])", "••••••••" + a[-4:], text)
        return text

    def mask_everywhere(self, text: str) -> str:
        """Mask this credential's account ID anywhere, also in a name: for text the page never links or copies."""
        self.mask_known("")  # reads the account IDs when not known
        for a in self.accounts:
            text = text.replace(a, "••••••••" + a[-4:])
        return text

    def job(self, job_id: str) -> dict:
        """lib.jobs job: environment values masked as shown, the log masked everywhere and AlpaSim's result lines
        withheld as `pai runs job` does (R-CONF). A job without a run withholds them."""
        d = super().job(job_id)
        env = [{**e, "shown": self.mask_everywhere(str(e.get("value") or ""))} for e in d.get("environment") or []]
        log = self.mask_everywhere(d["log"]) if isinstance(d.get("log"), str) else d.get("log")
        run = d.get("run") or {}
        if log and run.get("b") and run.get("dir") and run.get("id"):
            log = self.log_text(run["b"], run["dir"], run["id"], log, inside=True)
        elif log:
            log = mask.results(log, True, lib_follow.JOB_WITHHELD, inside=True)
        return {**d, "environment": env, "log": log}

    def drive(self, name: str) -> dict:
        """lib.jobs drive with How to fix lines in the data lake's region: in the GPU region a deploy would make a
        second data lake (docs/multi-region.md)."""
        lake, stacks = self.aws.src_region, ["PhysicalAiAutoDataLake", "PhysicalAiAutoIngest"]
        fix = {
            "diff": self.copy_cmd(["infra", "diff", *stacks], region=lake),
            "deploy": self.copy_cmd(["infra", "deploy", *stacks], region=lake),
            "upload": {
                kind: self.copy_cmd(["data", "upload", path], **o, drive=NEW_DRIVE, src_region=lake)
                for kind, (path, o) in UPLOADS.items()
            },
            "follow": self.copy_cmd(["data", "status"], drive=NEW_DRIVE, src_region=lake),
        }
        return {**super().drive(name), "fix_cmds": fix}

    def copy_cmd(self, words: str | list[str], **opts) -> str:
        """A CLI command for the operator's terminal with this --region (unless opts name one) and --profile."""
        opts.setdefault("region", self.aws.region)
        return as_profile(hints.cmd(words, **opts), aws_profile())

    def aws_flags(self) -> str:
        """` --region <r> [--profile <p>]`: the end of the page's CLI commands to copy (CONFIG.aws_flags)."""
        r, p = self.aws.region, aws_profile()
        return (f" --region {r}" if r else "") + (f" --profile {p}" if p else "")

    def stop_cmd(self, what: str, d: str, run_id: str) -> str:
        """`runs cancel|repair <dir>/<run ID>` in the data lake's region (it holds the status record), this profile."""
        return as_profile(hints.cmd(["runs", what, f"{d}/{run_id}"], src_region=self.aws.src_region), aws_profile())

    def held_say(self, doc, entry: dict, drive: str | None, clip: int | None = None) -> dict:
        """A withheld caption's fields (_held_of), plus the caption plan on a verdict error."""
        why = _held_of(doc, entry)
        if why["verdict"] == "error" and isinstance(drive, str) and layout.DRIVE_ID_RE.fullmatch(drive):
            why["plan"] = self.caption_cmd(drive)
            why.update(drive=drive, **({"clip": clip} if isinstance(clip, int) else {}))
        return why

    def caption_cmd(self, drive: str) -> str:
        """`launch caption --drive <drive>` in the data-lake region, with this profile."""
        words = lib_launch.words(lib_launch.rows_of("caption"), {"DRIVE": drive})
        return as_profile(hints.cmd(["launch", "caption", *words], src_region=self.aws.src_region), aws_profile())

    def tags_cmd(self, drive: str) -> str:
        """`search tags --drive <drive>` in the data-lake region, with this profile."""
        return as_profile(hints.cmd("search tags", drive=drive, src_region=self.aws.src_region), aws_profile())

    def relaunch_cmds(self, rl: dict) -> dict:
        """An ended run again as plan lines to copy: cmd with its parameters, resume_cmd from its saved state. A line
        that fails Launch's Build checks is left out (cmd_refused)."""
        out: dict = {}
        for key, more in (("cmd", {}), ("resume_cmd", rl.get("resume"))):
            if key == "resume_cmd" and (not more or rl.get("resume_off")):
                continue
            try:
                plan = self._stage_plan({"stage": rl["stage"]}, "sfn", {**rl["params"], **more})
                # the S3 locations too: a line that the dry run refuses is no line to copy
                self._check_locations(plan.stage, plan.params)
            except (BadKey, KeyError, stages.InvalidInput, lib_launch.Refused) as e:
                # say which check failed (a KeyError's str() is the quoted key)
                why = f"its record has no {e.args[0]}" if isinstance(e, KeyError) and e.args else str(e)
                if isinstance(e, stages.InvalidInput):  # no input key: say that alone
                    why = input_refusal(rl["stage"], {**rl["params"], **more}, why)
                if key == "cmd":
                    out["refused_why"] = _clean(why, 300) if why else None
                    out["refused_say"] = _clean(refusal_words(rl["stage"], why), 300) if why else None
                continue
            out[key] = self.copy_cmd(plan.words)
        if "cmd" not in out:
            out["cmd_refused"] = True
        return out

    def runs(self, d: str, where: str = "gpu", since: str | None = None, status: str | None = None) -> list[dict]:
        """The Reader's runs, each allocated or lost one with its `runs cancel` to copy."""
        rows = super().runs(d, where, since, status)
        for r in rows:
            # also an overdue run: it may be stuck and still bill
            if (r["status"] in ("ALLOCATED", "LOST") or r.get("overdue")) and layout.RUN_ID_RE.fullmatch(r["run_id"]):
                r["cancel_cmd"] = self.stop_cmd("cancel", d, r["run_id"])
        return rows

    def add_logs(self, rows: list[dict]) -> None:
        """Set r["log_key"] of each overdue run whose log is in S3, in the caller's own copies of the rows."""
        for r in rows:
            if r.get("overdue") and layout.RUN_ID_RE.fullmatch(str(r.get("run_id") or "")):
                where, key = r["bucket"], log_key_of(r["bucket"], r["dir"], r["run_id"], r.get("prefix"))
                there = self.cache.get(
                    ("log-there", where, key, r["status"], r.get("finished")),
                    lambda v: KEEP if v else 20,
                    lambda where=where, key=key: bool(self.head_now(where, key)),
                )
                if there:
                    r["log_key"] = key

    def browse(self, where: str, prefix: str) -> dict:
        self.check_key(where, prefix)
        out = self.list_prefix(where, prefix)
        b = self.bucket_or_404(where)
        r = self.aws.region_of(where)
        m = LABEL_SET.fullmatch(prefix) if where == "gpu" else None
        place = folder_place(where, prefix)
        # an NCore sequence folder: the drive's original clips
        origin = self.folder_origin(prefix, out["objects"]) if where == "gpu" else None
        return {
            **out,
            "bucket": where,
            "prefix": prefix,
            "uri": f"s3://{b}/{prefix}",
            "console": console(r, f"s3/buckets/{b}?region={r}&prefix={urllib.parse.quote(prefix)}"),
            **({"place": place} if place else {}),
            **({"label_set": self.label_set(m.group(1), b)} if m else {}),
            **({"origin": origin} if origin else {}),
            **(
                {"captions": self.clip_captions(where, prefix, out["objects"])}
                if any(o["key"].endswith(CAPTIONS_SUFFIX) for o in out["objects"])
                else {}
            ),
        }

    def execution(self, arn: str) -> dict:
        """The Reader's execution with its run, a failed one's known fix and an ended improve loop's line to run again.
        The fix's commands come from the table only: the cause can be the run's text."""
        x = super().execution(arn)
        out = {**x, **self._execution_runs(x["machine"], x)}
        st = state(x.get("status"))
        if st == "failed":
            err = f"{x.get('error') or ''}: {x.get('cause') or ''}" if x.get("error") else ""
            fix = (
                check_fix("ERROR", err, "", self.aws.region, self.aws.src_region, aws_profile(), from_text=False)
                if err
                else None
            )
            if fix:
                out["fix"] = fix
        loop = x["machine"] == IMPROVE_MACHINE and st in ("ok", "failed")
        try:
            inp = json.loads(x.get("input") or "{}") if loop else None
        except ValueError:
            inp = None
        if isinstance(inp, dict):
            values = {
                k.upper(): str(v)
                for k, v in inp.items()
                if k.upper() in IMPROVE_ENV and isinstance(v, (str, int, float)) and not isinstance(v, bool)
            }
            # A line only when it carries all the input: without the criteria and search run files it would start hours
            # of GPU work with no Verdict. The launcher derives these keys again
            derived = {"run_ids", "label"}
            if inp.get("mine_run"):
                derived |= {"scene_ids", "nurec_runs", "review_run"}
            if inp.get("reward_file"):
                derived.add("reward_file_sha256")
            left = sorted(k for k in inp if k not in derived and k.upper() not in values)
            if left:
                out["again_note"] = (
                    "To run the loop again, start it from your own terminal with the same files: its input holds "
                    + ", ".join(left)
                    + ", which the page cannot pass on (the CLI reads --criteria and --search-run from your files)."
                )
            else:
                try:
                    out["again"] = self.copy_cmd(self._improve_plan(values).words)
                except (BadKey, KeyError, stages.InvalidInput, lib_launch.Refused):
                    pass
        return out

    # --- Runs (a run folder: Runs.run_base) -----------------------------------------------------------------------
    def _run_info(self, where: str, d: str, run_id: str, **kw) -> dict:
        """The Reader's run with the list's Result line, from a succeeded run's params or its first result file."""
        info = super()._run_info(where, d, run_id, **kw)
        if info["has_run_json"]:  # the Input column's model (the Reader's kept read)
            info.update(_list_model(self.get_json(where, info["prefix"] + "run.json")))
        spec = results_spec(d, info["params"]) if info["status"] == "SUCCEEDED" else None
        line = (
            finish_line(spec["line_params"](info["params"]))
            if spec and info["has_run_json"] and spec.get("line_params")
            else None
        )
        if line:
            info["result"] = line
        elif spec and spec.get("line"):
            self._file_line(info, where, info["prefix"], spec)
        self._failed_line(info, where, d, info["params"])
        self.name_gate_line(d, info)
        return info

    def _failed_line(self, info: dict, where: str, d: str, params) -> None:
        """A failed run without a reason gets its result file's failed line (line_failed), as on its run page."""
        spec = results_spec(d, params)
        if info["status"] != "FAILED" or info.get("failure_phase") or not (spec and spec.get("line_failed")):
            return
        self._file_line(info, where, info["prefix"], spec)
        if (info.get("result") or {}).get("kind") != "failed":
            info.pop("result", None)

    def _status_info(self, where: str, d: str, key: str) -> dict | None:
        """The Reader's run of a status record with the list's Result. A final GPU record reads run.json here once."""
        info = super()._status_info(where, d, key)
        if not info or not info.get("catalogue_final"):
            return info
        doc = None
        if where == "gpu":
            try:  # on disk unless it may hold PhysicalAI-AV-derived values
                doc = self.get_json(where, info["prefix"] + "run.json", ttl=KEEP, missing_ttl=3600, disk=local_ok)
            except Exception:  # noqa: BLE001  unreadable: no Input and no Result (the listing does not fail)
                doc = None
        params = doc["params"] if isinstance(doc, dict) and isinstance(doc.get("params"), dict) else {}
        if doc is not None:  # run_record writes strings: a value of another type is dropped
            info["params"] = {k: v for k, v in params.items() if isinstance(k, str) and isinstance(v, str)}
            info.update(_list_model(doc))
        if info["status"] != "SUCCEEDED":
            self._failed_line(info, where, d, params)
            return info
        spec = results_spec(d, params)
        line = finish_line(spec["line_params"](params)) if spec and params and spec.get("line_params") else None
        if line:
            info["result"] = line
        elif spec and spec.get("line"):
            self._file_line(info, where, info["prefix"], spec)
        self.name_gate_line(d, info)
        return info

    def _names_live_index(self, base: str) -> bool:
        """Whether a search embed's search_result.json names the live index (kept long)."""
        try:
            doc = self.get_json("lake", base + "search_result.json", ttl=3600, missing_ttl=3600)
        except Exception:  # noqa: BLE001  unreadable: no proof of the index
            return False
        return isinstance(doc, dict) and doc.get("index") == LIVE_INDEX

    def _file_line(self, info: dict, where: str, base: str, spec: dict) -> None:
        """A listing's Result line from an ended run's first result file, read once. Spec keys: line_file (another
        file), line_also (a second JSON file), line_missing (no first file), line_with (the line and the run's params)."""
        name, also = spec.get("line_file", spec["files"][0]), spec.get("line_also")
        key = base + name
        failed = []  # a failed second read or a missing first file: the line is kept an hour, not for good

        def more() -> tuple:
            try:
                return (self.read_json(where, base + also),) if also else ()
            except Exception:  # noqa: BLE001  unreadable: the line of the first file alone, not kept long
                failed.append(True)
                return (None,)

        def read() -> dict | None:
            try:
                first = (
                    self._text_or_unreadable(where, key) if name in spec.get("text", ()) else self.read_json(where, key)
                )
            except Exception:  # noqa: BLE001  unreadable: just no row (the listing does not fail)
                return None
            if first is None:
                # no result file: line_missing says so, as the run page does
                if spec.get("line_missing"):
                    failed.append(True)
                    return finish_line(spec["line_missing"](*more()))
                return None
            return finish_line(spec["line"](first, *more()))

        line = self.cache.get(("file-line", where, key), lambda v: KEEP if v and not failed else 3600, read)
        if line and spec.get("line_with"):  # outside the kept line, which holds only the files' facts
            line = spec["line_with"](line, info["params"])
        if line:
            info["result"] = line

    def lineage(self, where: str, d: str, run_id: str) -> dict:
        """Reader.lineage with each line's input and each source in words (io_kind)."""
        lin = super().lineage(where, d, run_id)
        for lv in (*lin["up"], *lin["down"]):
            for r in lv["runs"]:
                for t in r.get("to") or []:
                    if t.get("role"):
                        t["say"] = io_kind(t["role"])
        for s in lin["sources"]:
            s["say"] = io_kind(s.get("name"))
        return lin

    def overview(self) -> dict:
        """The Overview page: every drive's board and the ingest queues' job counts."""
        return {"drive_rows": self.drive_rows(), "queues": lib_recording.queue_counts(self)}

    def pipeline(self) -> dict:
        steps = list(self.step_pool.map(lambda s: self.step(s["id"], page=False), self.steps()))
        for s in steps:  # the band gets counts only: the step page fetches the listings
            # The first overdue run (billing that may be stuck). An aside part's is its own row's
            aside = {g["id"] for g in s.get("groups") or [] if g.get("aside")}
            od = next((r for r in s.get("runs") or [] if r.get("overdue") and r.get("group") not in aside), None)
            if od:
                s["overdue_run"] = {"bucket": od["bucket"], "dir": od["dir"], "id": od["run_id"]}
            for k in ("runs", "jobs", "drives", "loops", "evaluations", "brief", "folderless", "batches"):
                if k in s:
                    v = s.pop(k)
                    s[f"{k}_count"] = len(v) if isinstance(v, list) else 1
        # The drives by state, only from a kept drive table: the line never reads the drive records
        hit, rows = self.cache.peek(("ingest-rows",))
        drives = None
        if hit and isinstance(rows, dict):
            kinds = [(x.get("state") or {}).get("kind") for x in rows.get("drives") or [] if isinstance(x, dict)]
            drives = {k: kinds.count(k) for k in ("failed", "negative", "caution", "running", "ok") if kinds.count(k)}
        return {"steps": steps, "drives": drives}

    def attach_disk(self, environ=None) -> str:
        """Turn on the disk cache for this account and regions (one STS call). Returns the start-up line on it."""
        if not diskcache.enabled(environ):
            return f"Disk cache: off ({diskcache.ENV}=0): what pai ui reads is kept in memory only"
        try:
            ident = self.cache.get(("sts",), 60, lambda: self.aws.client("sts").get_caller_identity(), stale=False)
            folder = diskcache.folder_for(ident["Account"], (self.aws.region, self.aws.src_region), environ)
            self.cache.disk = diskcache.DiskCache(folder, root=diskcache.base(environ))
        except Exception as e:  # noqa: BLE001  no identity, or an unsafe folder: memory only
            why = core_aws.code(e) or mask.one_line(self.mask_known(str(e)), 160)
            return f"Disk cache: off ({why}): what pai ui reads is kept in memory only; restart pai ui to try again"
        self.cache.disk.prune_soon()
        return (
            f"Disk cache: {folder} (what no longer changes; Refresh everything in the menu, or Shift-click on Refresh, "
            f"empties it, {diskcache.ENV}=0 turns it off)"
        )

    def warm(self) -> None:
        """At start, read the drive table, the line and the run lists in the background for the first page. A failure
        is left out: the page reads again."""

        def listed(d: str) -> None:
            try:
                self.runs(d)
            except Exception:  # noqa: BLE001  the page reads it itself
                pass

        try:
            self.drive_rows()
        except Exception:  # noqa: BLE001  home and the Ingest page read it themselves
            pass
        try:
            self.pipeline()
            list(self.step_pool.map(listed, self.child_dirs()))
        except Exception:  # noqa: BLE001  also a pool that serve() shut down
            pass

    def touch(self) -> None:
        """The page asked something (an /api/ request, not LOCAL_GETS): keep warm for KEEP_WARM_S from now."""
        self.last_request = time.monotonic()

    def keep_warm_tick(self, now: float) -> bool:
        """One keep-warm turn: drop stale read-ahead videos, then read the line (not fresh: that holds the page's pools)
        and warm the lead videos. Nothing while AWS throttles. Never a plan, start or write. True when it read."""
        self.video_ahead.sweep(now)
        if now - self.last_request >= KEEP_WARM_S or self.cache.backoff():
            return False
        try:
            with shared_reads(SHARED_S):
                self.pipeline()
                self.warm_videos()
        except Exception:  # noqa: BLE001  also a pool that serve() shut down
            pass
        return True

    def warm_videos(self) -> int:
        """Warm the run page and first lead video part of each GPU stage's WARM_RUNS newest final runs, once until
        Refresh everything, in at most half the video cache (media.Warm). Returns the runs warmed."""
        if not self.video_warm.on(self.video_parts):
            return 0
        picks = []
        for d in sorted(STEP_DIRS["gpu"]):
            try:
                rows = self.runs(d)  # the station's runs, just read
            except Exception:  # noqa: BLE001  a stage that does not list: the next tick
                continue
            # Only the newest: a tick never goes further back in a stage's history
            newest = [(d, r["run_id"]) for r in rows if run_done(r)][:WARM_RUNS]
            picks += [p for p in newest if self.video_warm.due(p)]

        def one(p: tuple) -> bool:
            if time.monotonic() - self.last_request >= KEEP_WARM_S or self.cache.backoff():
                return False
            d, rid = p
            try:
                lead = lead_video("gpu", self.run(d, rid), d)
                if lead and lead["b"] == "gpu":
                    self.video_warm.video(self, "gpu", lead["key"])
            except Exception:  # noqa: BLE001  a run page or a part that does not read: a later tick
                self.video_warm.done(p, False)
                return False
            self.video_warm.done(p, True)
            return True

        return sum(self.warm_pool.map(one, picks))

    def forget_videos(self) -> None:
        """Refresh everything: forget the video parts and the warm."""
        self.video_parts.clear()
        self.video_ahead.clear()
        self.video_warm.forget()

    def keep_warm(self, stop: threading.Event) -> None:
        """serve()'s keep-warm loop (one daemon thread) until stop."""
        while not stop.wait(WARM_EVERY_S):
            self.keep_warm_tick(time.monotonic())

    def other_dirs(self) -> dict:
        """The run folders not in the page's steps (run_dirs)."""
        out = {}
        for where in ("gpu", "lake"):
            try:
                ds = self.run_dirs(where)
            except NotFound:
                ds = {}
            # an external stage is on its station (steps)
            out[where] = sorted(d for d in ds if d not in STEP_DIRS[where] and not layout.ext_stage(d))
        return out

    def dir_folders(self, where: str, d: str) -> list[dict]:
        """Stage d's run list folder with its S3 URI and console link."""
        b, r = self.bucket_or_404(where), self.aws.region_of(where)
        p = self.run_dirs(where).get(d) or f"runs/stage={d}/"
        return [
            {
                "prefix": p,
                "uri": f"s3://{b}/{p}",
                "console": console(r, f"s3/buckets/{b}?region={r}&prefix={urllib.parse.quote(p)}"),
            }
        ]

    def html(self, where: str, key: str) -> bytes:
        self.check_key(where, key)
        if prefixes.kind_of(key) != "html":
            raise Forbidden("not an HTML object")
        r = self.aws.client("s3", where).get_object(Bucket=self.bucket_or_404(where), Key=key)
        if (r.get("ContentLength") or 0) > prefixes.HTML_MAX:
            raise BadKey(f"larger than {prefixes.HTML_MAX >> 20} MiB: open it in the S3 console")
        # Mask ARNs too: the frame is another origin, and a report links no ARN
        html = self.mask_known(mask.redact(r["Body"].read(prefixes.HTML_MAX).decode("utf-8", errors="replace")))
        return mask.mask_arns(html).encode()

    def scene_confidential(self, run: str | None, scene: str | None = None) -> bool:
        """R-CONF (flywheel-ops D9) of a scene app's output (AlpaSim's result lines), fail closed: a NuRec run's scene
        follows the library rule, and a scene without one is confidential."""
        try:
            if scene and lib_bench.SRC.confidential_source(scene):
                return True
            if not run and scene and (key := lib_bench.AL.scene_key(scene)).startswith("nurec:"):
                run = key.removeprefix("nurec:")
            return lib_bench.nurec_confidential(self, run) if run else True
        except Exception:  # noqa: BLE001 - a decision that does not read keeps the lines out
            return True

    # --- The steps of an AlpaSim run (launch alpasim --keep-steps) ----------------------------------------------------
    # R-CONF: an NVIDIA or PhysicalAI-AV scene gets counts only. A frame streams only by a key in its rollout's
    # SHA256SUMS, whose sha256 run.json records
    def read_bytes(self, where: str, key: str, limit: int) -> bytes | None:
        """The first limit + 1 bytes of an object (one Range read, not kept): b"" for an empty one, None for none."""
        try:
            r = self.aws.client("s3", where).get_object(
                Bucket=self.bucket_or_404(where), Key=key, Range=f"bytes=0-{limit}"
            )
        except Exception as e:  # noqa: BLE001
            if core_aws.code(e) in ("NoSuchKey", "404", "NotFound"):
                return None
            if core_aws.code(e) == "InvalidRange":  # an empty object
                return b""
            raise
        return r["Body"].read(limit + 1)

    def check_stream(self, where: str, key: str) -> None:
        """Store.check_stream. A key under an AlpaSim run's steps/ streams only as a frame that steps_frame allows."""
        st = self._steps_key(key) if where == "gpu" else None
        if st:
            self.steps_frame(*st)
        super().check_stream(where, key)

    def text(self, where: str, key: str, tail: bool) -> dict:
        """Store.text, refused under a confidential AlpaSim run's steps/. A run folder's text goes through log_text,
        and a final run's text is read once. A CSV's tail keeps its cut first row: the charts drop it themselves."""
        st = self._steps_key(key) if where == "gpu" else None
        if st and self.steps_of(st[0])["confidential"]:
            raise Forbidden(CONF_STEPS)
        read = super().text
        if self.run_final(where, key):
            t = self.final_texts.get((where, key, bool(tail)), KEEP, lambda: read(where, key, tail))
        else:
            t = read(where, key, tail)
        run = layout.parse_run_folder(LAYOUT_BUCKET[where], key)
        if not run or not t["text"]:
            return t
        inside = bool(tail and t["truncated"]) and not key.lower().endswith((".csv", ".tsv"))
        text = t["text"].partition("\n")[2] if inside else t["text"]
        return {**t, "text": self.log_text(where, run["stage"], run["run_id"], text, inside)}

    def log_text(self, where: str, d: str, run_id: str, text: str, inside: bool = False) -> str:
        """R-CONF (flywheel-ops D9): on a confidential run, each block of AlpaSim's result lines becomes one WITHHELD
        line, as `pai runs logs` decides. One decision for the whole text, so a block over several lines is withheld
        whole. inside: the text starts inside the log, where a table may be open."""
        return mask.results(text, lambda: self.log_confidential(where, d, run_id), WITHHELD, inside)

    def log_confidential(self, where: str, d: str, run_id: str) -> bool:
        """lib.follow's decision, kept LOG_CONFIDENTIAL_S when clear and a minute when confidential. A read that fails
        is confidential and not kept."""
        try:
            return self.cache.get(
                ("log-confidential", where, d, run_id),
                lambda v: 60 if v else LOG_CONFIDENTIAL_S,
                lambda: lib_follow.lineage_decision(self, where, d, run_id),
            )
        except Exception:  # noqa: BLE001 - fail closed
            return True

    def launch_confidential(self, item: dict) -> bool:
        """lib.follow.confidential_run of a launch's run (its RUN_ID= line) for its output, fail closed before it."""
        rid, stage = item.get("run_id"), item.get("stage")
        if not rid or stage not in stages.STAGES:
            return True
        d = stages.runs_dir(stage)
        return lib_follow.confidential_run(self, where_of(d), d, rid)

    @staticmethod
    def _texts(req: dict, names: tuple[str, ...]) -> dict:
        """The body's owner texts by name (None when empty). A refusal names the field first."""
        out = {}
        for n in names:
            v = req.get(n)
            if v is not None and not isinstance(v, str):
                raise BadKey(f"{n}: a text")
            try:
                out[n] = lib_flywheel.FW.text(n, v or None)
            except lib_flywheel.FW.Refused:
                raise BadKey(f"{n}: 1 to {lib_flywheel.FW.TEXT_MAX} characters, no control characters") from None
        return out

    def run_confidential(self, where: str, d: str, run_id: str, doc) -> bool:
        """The run page's PhysicalAI-AV tag (R-CONF), fail closed and kept an hour: the rule of the run's kind, else the
        lineage walk (lib.bench.lineage_confidential)."""
        spec = lib_bench.KINDS["retrieval"]
        if (where, d) == (spec["where"], spec["stage"]):
            try:
                res = self.get_json(where, self.run_base(where, d, run_id) + spec["record"])
                return res is not None and lib_bench.confidential(
                    self, "retrieval", res if isinstance(res, dict) else {}
                )
            except Exception:  # noqa: BLE001  fail closed
                return True
        if (where, d) == ("gpu", lib_rj.JC.AGREEMENT):
            # before the run.json check: save_run writes agreement.json first, and run.json may never come
            try:
                a = self.read_json("gpu", layout.run_prefix(d, run_id, "artifacts") + lib_rj.JC.AGREEMENT_FILE)
                if not isinstance(a, dict) or a.get("_unreadable"):
                    return True
                return self.cache.get(("confidential", d, run_id), 3600, lambda: lib_rj.agreement_confidential(self, a))
            except Exception:  # noqa: BLE001  fail closed
                return True
        readable = isinstance(doc, dict) and not doc.get("_unreadable")
        if (where, d) == ("gpu", "scenario") and not readable:
            # a preview writes run.json after its videos (scripts/scenario/job.py): without it, fail closed
            return True
        if where != "gpu" or not readable:
            return False
        kind = lib_bench.STAGE_KIND.get(d)

        def test() -> bool:
            # a run of a preview: the preview's scene rule, which the walk does not know
            if any(
                self.ref_confidential(f"scenario/{p.get('run_id')}")
                for p in doc.get("parents") or []
                if isinstance(p, dict) and p.get("stage") == "scenario"
            ):
                return True
            if kind and lib_bench._where(d)[0] == "gpu":
                return lib_bench.confidential(self, kind, doc)
            if d == "flywheel-gate":
                g = self.read_json("gpu", layout.run_prefix(d, run_id, "artifacts") + "gate.json")
                return isinstance(g, dict) and self.ref_confidential((g.get("candidate_batch") or {}).get("run"))
            if d == lib_flywheel.CYCLE:  # the runs behind its verdict, gain and failure set
                c = self.read_json("gpu", layout.run_prefix(d, run_id, "artifacts") + "cycle.json")
                runs = c.get("runs") if isinstance(c, dict) and isinstance(c.get("runs"), list) else []
                return any(self.ref_confidential(r.get("run")) for r in runs if isinstance(r, dict))
            if d == lib_flywheel.IMPROVE and any(  # the loop's baseline and trained AlpaSim runs
                self.ref_confidential(f"{p.get('stage')}/{p.get('run_id')}")
                for p in doc.get("parents") or []
                if isinstance(p, dict)
            ):
                return True
            if d == "alpasim" and any(  # its scene_usdz is the output of these NuRec runs
                lib_bench.nurec_confidential(self, str(p.get("run_id") or ""))
                for p in doc.get("parents") or []
                if isinstance(p, dict) and p.get("stage") == "nurec"
            ):
                return True
            if d == lib_scenario.STAGE:  # a preview: `pai scenario show`'s rule
                rec = self.read_json("gpu", self.run_base("gpu", d, run_id) + lib_scenario.RECORD)
                rec = rec if isinstance(rec, dict) and not rec.get("_unreadable") else {}
                return lib_scenario.confidential(self, run_id, doc, rec)
            return lib_bench.lineage_confidential(self, d, run_id, doc)

        try:
            return self.cache.get(("confidential", d, run_id), 3600, test)
        except Exception:  # noqa: BLE001  fail closed: a record that does not read is marked
            return True

    def ref_confidential(self, ref) -> bool:
        """run_confidential of a run that another run names (<stage>/<run-id>). False for another stage or no run.json
        (a preview: True). A failed read raises: the caller fails closed."""
        stage, _, rid = str(ref or "").partition("/")
        if stage not in (
            lib_bench.KINDS["library"]["stage"],
            "alpasim",
            "nurec",
            "transfer",
            lib_flywheel.IMPROVE,
            "scenario",
        ) or not prefixes.RUN_ID.fullmatch(rid):
            return False
        rj = self.read_json("gpu", layout.run_prefix(stage, rid, "artifacts") + "run.json")
        return self.run_confidential("gpu", stage, rid, rj)

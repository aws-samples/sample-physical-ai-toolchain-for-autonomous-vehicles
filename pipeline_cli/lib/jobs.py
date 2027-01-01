"""The data lake's Batch jobs and its drives, read-only in the data-lake region. A drive with a catalogue record has
raw/ to extracted/ in the restricted bucket. Secrets in a job's environment are redacted."""

from __future__ import annotations

import os
import time
import urllib.parse

from pipeline_cli.core import aws as core_aws, mask, prefixes, repo
from pipeline_cli.core.errors import BadKey, Forbidden, NotFound
from pipeline_cli.lib.ingest import RECORDING_EXTS
from pipeline_cli.lib.runs import name_time, state
from pipeline_cli.lib.store import KEEP, console, iso

# Contract ingest/<key>. An unpublished queue has its -c gate off. A state machine's on-demand and Spot queues list as
# one (stacks/ingest_stack.py _gpu_queue)
QUEUES = {
    "ingest": ("job-queue-name",),
    "anonymise": ("anonymise-job-queue", "anonymise-spot-job-queue"),
    "caption": ("caption-job-queue", "caption-spot-job-queue"),
    "recording": ("recording-job-queue",),
    "dataset-import": ("dataset-import-job-queue",),
}
# What turns each queue on
QUEUE_GATES = {
    "ingest": "PhysicalAiAutoIngest",
    "anonymise": "[stages.anonymise] enabled = true",
    "caption": "[stages.captions] enabled = true",
    "recording": "[stages.recordings] enabled = true",
    "dataset-import": "[stages.dataset-import] enabled = true",
}
# What a job read: the keys that EventBridge or a state machine passes (stacks/ingest_stack.py), and data ncore's drive
JOB_INPUT_KEYS = ("QC_KEY", "ANON_QC_KEY", "SPLIT_QC_KEY", "PROBE_KEY", "RIG_KEY", "CAPTION_INDEX_KEY")
JOB_INPUT_ENV = ("QC_KEY", "SPLIT_QC_KEY", "ANON_QC_KEY", "PROBE_KEY", "RIG_KEY", "CAPTION_INDEX_KEY", "NCORE_DRIVE")
# Run folder in the restricted bucket, ULID from the launcher (the job's RUN_ID)
RESTRICTED_JOB_DIRS = ("ncore", "ncore-export")
# Batch's default, for a job definition without a log configuration (PhysicalAiAutoIngest's log to
# /pai-auto/batch/ingest)
BATCH_LOG_GROUP = "/aws/batch/job"
# s after a job's end: Batch never runs it again, but the last log lines can arrive just after the stop
JOB_SETTLED_S = 60
JOB_DAYS = 7
JOB_LIST_MAX = 300
_layout = repo.layout()
DRIVE_RECORDS = "catalog/drives/"  # stacks/layout.py drive_key
EXTRACTIONS_READ = 10  # the newest runs whose verdict.json a page reads


def _verdict_view(doc: dict | None) -> dict | None:
    """The fields of a verdict.json that the pages show, each text masked."""
    if not isinstance(doc, dict):
        return None
    words = lambda v: [mask.for_terminal(str(x))[:300] for x in v[:50]] if isinstance(v, list) else []  # noqa: E731
    return {
        "verdict": doc.get("verdict"),
        "run": doc.get("run") or doc.get("run_id"),
        "reasons": words(doc.get("reasons")),
        "warnings": words(doc.get("warnings")),
        "ncore_ready": doc.get("ncore_ready") is True,
        "ncore_blockers": words(doc.get("ncore_blockers")),
        "finished": doc.get("finished"),
        **({"current": doc["current"]} if "current" in doc else {}),
    }


def log_stream(j: dict) -> str | None:
    """A DescribeJobs entry's log stream: its container's, else its last attempt's."""
    return (j.get("container") or {}).get("logStreamName") or next(
        (a["container"].get("logStreamName") for a in reversed(j.get("attempts") or []) if a.get("container")), None
    )


def log_group(j: dict) -> str:
    """A DescribeJobs entry's log group."""
    options = ((j.get("container") or {}).get("logConfiguration") or {}).get("options") or {}
    return options.get("awslogs-group") or BATCH_LOG_GROUP


def logs_part(s: str) -> str:
    """A CloudWatch console URL part: percent-encoded twice, % as $25."""
    return urllib.parse.quote(s, safe="").replace("%", "$25")


class Jobs:
    """The Batch and drive reads of the Reader."""

    def queue_on(self, queue: str) -> bool:
        """Whether the queue's stack or gate is on, from the SSM contract."""
        if queue not in QUEUES:
            raise BadKey("unknown queue")
        return any(self.contract("ingest", k, where="lake") for k in QUEUES[queue])

    def jobs(self, queue: str) -> list[dict] | None:
        """The queue's jobs of the last JOB_DAYS days, newest first (None: the queue is off)."""
        if queue not in QUEUES:
            raise BadKey("unknown queue")
        names = [n for k in QUEUES[queue] if (n := self.contract("ingest", k, where="lake"))]
        if not names:
            return None

        def fetch():
            since = int((time.time() - JOB_DAYS * 86400) * 1000)
            batch = self.aws.client("batch", "lake")
            out = []
            for name in names:
                token, got = None, 0
                while got < JOB_LIST_MAX:
                    kw = {
                        "jobQueue": name,
                        "filters": [{"name": "AFTER_CREATED_AT", "values": [str(since)]}],
                        "maxResults": 100,
                    }
                    if token:
                        kw["nextToken"] = token
                    r = batch.list_jobs(**kw)
                    page = r.get("jobSummaryList", [])
                    got += len(page)
                    out += [
                        {
                            "id": j["jobId"],
                            "name": j.get("jobName"),
                            "status": j.get("status"),
                            "reason": j.get("statusReason"),
                            "created": iso(j.get("createdAt")),
                            "started": iso(j.get("startedAt")),
                            "stopped": iso(j.get("stoppedAt")),
                            "queue": queue,
                            "definition": j.get("jobDefinition"),
                        }
                        for j in page
                    ]
                    token = r.get("nextToken")
                    if not token:
                        break
            out.sort(key=lambda j: j["created"] or "", reverse=True)
            return out[:JOB_LIST_MAX]

        listed = self.cache.get(("jobs", queue), 15, fetch)
        ins = self.job_inputs(listed)
        # copies: the list is cached
        return [
            {
                **j,
                **({"input": x["input"]} if (x := ins.get(j["id"])) and x["input"] else {}),
                **({"has_log": True} if x and x["log"] else {}),
                **({"run_id": x["run_id"]} if x and x.get("run_id") else {}),
            }
            for j in listed
        ]

    def job_inputs(self, js: list[dict]) -> dict[str, dict]:
        """What each job read and whether it has a log stream. Kept for good for an ended job, 15 s for a running one.
        An unreadable chunk counts as nothing, so the list does not fail."""
        out, need = {}, []
        for j in js:
            hit, v = self.cache.recall(("job-input", j["id"]))
            if hit:
                out[j["id"]] = v
            else:
                need.append(j)
        batch = self.aws.client("batch", "lake")
        for n in range(0, len(need), 100):
            chunk = need[n : n + 100]
            ids = tuple(j["id"] for j in chunk)
            try:
                got = self.cache.get(
                    ("describe-jobs", ids), 15, lambda ids=ids: batch.describe_jobs(jobs=list(ids)).get("jobs", [])
                )
            except Exception:  # noqa: BLE001
                return out
            env = {
                x.get("jobId"): {
                    e.get("name"): e.get("value") for e in (x.get("container") or {}).get("environment") or []
                }
                for x in got
            }
            logs = {x.get("jobId"): bool(log_stream(x)) for x in got}
            # Kept for good only when the description says the job ended: a shared one can be older than the listing
            described = {x.get("jobId"): x.get("status") for x in got}
            for j in chunk:
                e = env.get(j["id"]) or {}
                rid = str(e.get("RUN_ID") or "")  # data ncore and ncore-export
                v = {
                    "input": next((mask.for_terminal(str(e[k]))[:300] for k in JOB_INPUT_ENV if e.get(k)), None),
                    "log": logs.get(j["id"], False),
                    "run_id": rid if _layout.RUN_ID_RE.fullmatch(rid) else None,
                }
                seen = described.get(j["id"])
                ended = state(j.get("status")) != "running" and bool(seen) and state(seen) != "running"
                if ended:
                    self.cache.remember(("job-input", j["id"]), KEEP, v)
                else:
                    self.cache.put(("job-input", j["id"]), 15, v)
                out[j["id"]] = v
        return out

    def job(self, job_id: str) -> dict:
        """One job of the PhysicalAiAutoIngest queues, its environment and log redacted."""
        if not prefixes.JOB_ID.fullmatch(job_id or ""):
            raise BadKey("bad job id")
        hit, kept = self.cache.peek(("job", job_id))
        if hit:
            return {**kept}
        r = self.aws.client("batch", "lake").describe_jobs(jobs=[job_id]).get("jobs", [])
        if not r:
            raise NotFound("no such job")
        j = r[0]
        names = [(q, self.contract("ingest", k, where="lake")) for q, ks in QUEUES.items() for k in ks]
        queue = next(
            (q for q, n in names if n and n in (j.get("jobQueue", "").rsplit("/", 1)[-1], j.get("jobQueue"))), None
        )
        if not queue:
            raise Forbidden("not a job of the PhysicalAiAutoIngest queues")
        c = j.get("container") or {}
        stream, group = log_stream(j), log_group(j)
        env = [
            {
                "name": e.get("name"),
                "value": "…(redacted)"
                if mask.SECRET_NAME.search(e.get("name") or "")
                else mask.redact(str(e.get("value"))),
            }
            for e in c.get("environment") or []
        ]
        region = self.aws.region_of("lake")
        # the page picks the job's stage by (queue, kind)
        kind = self.job_kind(queue, {"name": j.get("jobName"), "definition": j.get("jobDefinition")})
        out = {
            "id": job_id,
            "name": j.get("jobName"),
            "status": j.get("status"),
            "reason": j.get("statusReason"),
            "queue": queue,
            "kind": kind,
            "created": iso(j.get("createdAt")),
            "started": iso(j.get("startedAt")),
            "stopped": iso(j.get("stoppedAt")),
            "exit_code": c.get("exitCode"),
            "container_reason": c.get("reason"),
            "environment": env,
            "log_group": group,
            "log_stream": stream,
            "log": None,
            "console": {"batch": console(region, f"batch/home?region={region}#jobs/detail/{job_id}")},
        }
        inp = self._job_input(env)
        if inp:
            out["input"] = inp
        rid = next((str(e.get("value") or "") for e in c.get("environment") or [] if e.get("name") == "RUN_ID"), "")
        if kind in RESTRICTED_JOB_DIRS and _layout.RUN_ID_RE.fullmatch(rid):
            out["run"] = {"b": "restricted", "dir": kind, "id": rid}
        if stream:
            out["console"]["logs"] = console(
                region,
                "cloudwatch/home?region="
                + region
                + "#logsV2:log-groups/log-group/"
                + logs_part(group)
                + "/log-events/"
                + logs_part(stream),
            )
            try:
                ev = self.aws.client("logs", "lake").get_log_events(
                    logGroupName=group, logStreamName=stream, startFromHead=False, limit=1000
                )["events"]
                out["log"] = mask.redact("\n".join(e.get("message", "") for e in ev))
            except Exception as e:  # noqa: BLE001
                out["log_error"] = core_aws.code(e) or str(e)[:300]
        stopped = j.get("stoppedAt")
        if (
            j.get("status") in ("SUCCEEDED", "FAILED")
            and "log_error" not in out
            and isinstance(stopped, (int, float))
            and time.time() * 1000 - stopped > JOB_SETTLED_S * 1000
        ):
            self.cache.put(("job", job_id), KEEP, {**out})
        return out

    def _job_input(self, env: list[dict]) -> dict | None:
        """What a job read: its first readable or restricted input key, else data ncore's drive. A restricted key is
        only shown and linked, never read."""
        vals = {e.get("name"): str(e.get("value") or "") for e in env}
        for name in JOB_INPUT_KEYS:
            v = vals.get(name, "")
            if _layout.parse_key("restricted", v):
                return {"name": name, "key": v, "b": "restricted"}
            try:
                self.check_key("lake", v)
            except ValueError:
                continue
            return {"name": name, "key": v}
        drive = vals.get("NCORE_DRIVE", "")
        return {"name": "NCORE_DRIVE", "drive": drive} if prefixes.DRIVE.fullmatch(drive) else None

    def job_kind(self, queue: str, j: dict) -> str:
        """A job's kind, by job definition, else by the start of its name (<kind>-auto, ncore-<drive>,
        ncore-export-<drive>). Any other queue's kind is its name."""
        jd_name = lambda arn: (arn or "").rsplit("/", 1)[-1].split(":")[0]  # noqa: E731
        name = j.get("name") or ""
        if queue == "ingest":
            split_jd = jd_name(self.contract("ingest", "split-job-definition", where="lake"))
            if (split_jd and jd_name(j.get("definition")) == split_jd) or name.startswith("split"):
                return "split"
            return "probe" if name.startswith("probe") else "qc"
        if queue == "recording":
            export_jd = jd_name(self.contract("ingest", "ncore-export-job-definition", where="lake"))
            if (export_jd and jd_name(j.get("definition")) == export_jd) or name.startswith("ncore-export"):
                return "ncore-export"
            ncore_jd = jd_name(self.contract("ingest", "ncore-job-definition", where="lake"))
            return (
                "ncore"
                if (ncore_jd and jd_name(j.get("definition")) == ncore_jd) or name.startswith("ncore")
                else "recording"
            )
        return queue

    def drive_ids(self) -> tuple[list[str], list[str]]:
        """(drive record IDs, raw/<drive>/ folders without a record: drives copied in outside `pai data upload`)."""
        top = len(DRIVE_RECORDS)
        ids = [
            o["key"][top : -len(".json")]
            for o in self.list_prefix("lake", DRIVE_RECORDS)["objects"]
            if o["key"].endswith(".json") and _layout.DRIVE_ID_RE.fullmatch(o["key"][top : -len(".json")])
        ]
        older = [p[len("raw/") : -1] for p in self.list_prefix("lake", "raw/")["prefixes"]]
        return ids, [d for d in older if d not in ids and not d.startswith("source=")]

    def drives(self) -> list[str]:
        """The drive IDs, records first (drive_ids)."""
        ids, older = self.drive_ids()
        return [*ids, *older]

    def drive_record(self, name: str) -> dict | None:
        """The drive's catalogue record when it names its own ID and a source, else None."""
        if not _layout.DRIVE_ID_RE.fullmatch(name or ""):
            return None
        doc = self.get_json("lake", _layout.drive_key(name), ttl=30)
        ok = (
            isinstance(doc, dict)
            and doc.get("drive_id") == name
            and isinstance(doc.get("source"), str)
            and _layout.SOURCE_RE.fullmatch(doc["source"])
        )
        return doc if ok else None

    def source_private_places(self, source: str | None) -> bool:
        """Whether the source record says private_places: true. A missing or unreadable record is False: an ordinary
        drive needs no extra flag."""
        if not isinstance(source, str) or not _layout.SOURCE_RE.fullmatch(source):
            return False
        doc = self.get_json("lake", _layout.source_key(source), ttl=30)
        return isinstance(doc, dict) and doc.get("private_places") is True

    def extractions(self, source: str, name: str, limit: int = EXTRACTIONS_READ) -> list[dict]:
        """A drive's extraction runs, newest first, the newest limit with their verdict.json (None: none yet)."""
        base = _layout.drive_prefix("extracted", source, name)
        ids = sorted(
            (
                p[len(base) + len("run_id=") : -1]
                for p in self.list_prefix("restricted", base)["prefixes"]
                if p.startswith(base + "run_id=")
            ),
            reverse=True,
        )
        ids = [r for r in ids if _layout.RUN_ID_RE.fullmatch(r)]

        def one(rid: str) -> dict:
            doc = self.get_json("restricted", _layout.extracted_record_key(source, name, rid, "verdict.json"), ttl=30)
            return {"run_id": rid, "verdict": doc if isinstance(doc, dict) and not doc.get("_unreadable") else None}

        return [*self.pool.map(one, ids[:limit]), *({"run_id": r, "verdict": None} for r in ids[limit:])]

    def recording_verdict(self, name: str, rec: dict | None = None) -> dict | None:
        """The drive's newest recording verdict, None before the first. current: the newest PASS run, the one NCore
        takes."""
        rec = rec if rec is not None else self.drive_record(name)
        if rec is None:
            doc = self.get_json("lake", f"extracted/{name}/verdict.json", ttl=30)
            return doc if isinstance(doc, dict) and not doc.get("_unreadable") else None
        runs = [r for r in self.extractions(rec["source"], name) if r["verdict"] is not None]
        if not runs:
            return None
        current = next((r["run_id"] for r in runs if r["verdict"].get("verdict") == "PASS"), None)
        return {**runs[0]["verdict"], "run": runs[0]["run_id"], "current": current}

    def drive(self, name: str) -> dict:
        """One drive, file by file from raw/ to clips/. places: each tier's bucket alias and prefix (the page's
        links)."""
        rec = self.drive_record(name)
        if rec is not None:
            return self._layout_drive(name, rec)
        if not prefixes.DRIVE.fullmatch(name or ""):
            raise BadKey("bad drive")
        get = lambda p, delim=False: self.list_prefix("lake", f"{p}/{name}/", delimiter=delim)  # noqa: E731
        raw, val, qua, ano = self.pool.map(get, ("raw", "validated", "quarantine", "anonymised"))
        clips = get("clips", True)
        keys = lambda ls: {o["key"] for o in ls["objects"]}  # noqa: E731
        val_k, qua_k, ano_k = keys(val), keys(qua), keys(ano)
        clip_p = set(clips["prefixes"])
        files = []

        def row(rel: str, o: dict | None) -> dict:
            stem = os.path.splitext(rel.rsplit("/", 1)[-1])[0]
            clip_prefix = f"clips/{os.path.dirname(rel)}/{stem}/"
            qc = (
                "PASS"
                if f"validated/{rel}.qc.json" in val_k
                else "FAIL"
                if f"quarantine/{rel}.qc.json" in qua_k
                else None
            )
            return {
                "raw": o,
                "name": rel[len(f"{name}/") :],
                "qc": qc,
                "qc_key": f"validated/{rel}.qc.json"
                if qc == "PASS"
                else f"quarantine/{rel}.qc.json"
                if qc == "FAIL"
                else None,
                "anonymised_key": f"anonymised/{rel}" if f"anonymised/{rel}.anon.json" in ano_k else None,
                "clips_prefix": clip_prefix if clip_prefix in clip_p else None,
            }

        for o in raw["objects"]:
            if o["key"].endswith(".mp4"):
                files.append(row(o["key"][len("raw/") :], o))
        # A recording job's passed cameras: their video is in extracted/, not raw/
        have = {f["name"] for f in files}
        for k in sorted(val_k):
            rel = k[len("validated/") : -len(".qc.json")] if k.endswith(".mp4.qc.json") else ""
            if rel and rel[len(f"{name}/") :] not in have and "/" not in rel[len(f"{name}/") :]:
                files.append({**row(rel, None), "camera": True})
        # A recording's probe: raw/<drive>/<path> → extracted/<drive>/manifest/<path>.json
        manifests = keys(self.list_prefix("lake", f"extracted/{name}/manifest/", delimiter=False))
        recordings = [
            {
                **o,
                "manifest_key": m
                if (m := f"extracted/{name}/manifest/{o['key'][len(f'raw/{name}/') :]}.json") in manifests
                else None,
            }
            for o in raw["objects"]
            if o["key"].endswith(RECORDING_EXTS)
        ]
        verdict = _verdict_view(self.recording_verdict(name, rec=None))
        places = {
            t: ["lake", f"{t}/{name}/"] for t in ("raw", "validated", "quarantine", "anonymised", "clips", "extracted")
        }
        return {
            "drive": name,
            "uri": f"s3://{self.bucket('lake')}/raw/{name}/",
            "files": files,
            "recordings": recordings,
            "recording_verdict": verdict,
            "places": places,
            "truncated": raw["truncated"],
            **self.drive_conversions(name),
        }

    def _layout_drive(self, name: str, rec: dict) -> dict:
        """drive() of a drive with a catalogue record. A camera is cut when split wrote its done/<camera>.json.
        clips_index is there once every expected camera is cut; until then split_incomplete names the others."""
        src = rec["source"]
        P = lambda tier: _layout.drive_prefix(tier, src, name)  # noqa: E731
        listed = lambda wt: self.list_prefix(wt[0], P(wt[1]), delimiter=False)  # noqa: E731
        raw, val, qua, ano = self.pool.map(
            listed,
            (("restricted", "raw"), ("restricted", "validated"), ("restricted", "quarantine"), ("lake", "anonymised")),
        )
        keys = lambda ls: {o["key"] for o in ls["objects"]}  # noqa: E731
        val_k, qua_k, ano_k = keys(val), keys(qua), keys(ano)
        done = keys(self.list_prefix("lake", _layout.clips_prefix(src, name) + "done/", delimiter=False))
        index = _layout.clips_index_key(src, name)
        index = index if self.head("lake", index) else None

        def qc_of(rel: str) -> tuple:
            ok, bad = _layout.qc_key(True, src, name, rel), _layout.qc_key(False, src, name, rel)
            return ("PASS", ok) if ok in val_k else ("FAIL", bad) if bad in qua_k else (None, None)

        def cut(camera: str) -> bool:
            try:
                return _layout.clip_done_key(src, name, camera) in done
            except ValueError:  # a precise source's own file name, no camera ID
                return False

        def row(rel: str, o: dict | None) -> dict:
            qc, qc_key = qc_of(rel)
            anon = P("anonymised") + rel
            return {
                "raw": o,
                "name": rel,
                "qc": qc,
                "qc_key": qc_key,
                "anonymised_key": anon if anon + ".anon.json" in ano_k else None,
                "clips_prefix": _layout.clips_prefix(src, name) if cut(rel[: -len(".mp4")]) else None,
            }

        base = P("raw")
        files = [row(o["key"][len(base) :], o) for o in raw["objects"] if o["key"].endswith(".mp4")]
        # An extraction's passed cameras: the video is in extracted/
        have, vbase = {f["name"] for f in files}, P("validated")
        for k in sorted(val_k):
            rel = k[len(vbase) : -len(".qc.json")]
            if rel.endswith(".mp4") and "/" not in rel and rel not in have:
                files.append({**row(rel, None), "camera": True})
        recordings = [
            {**o, "manifest_key": qc_of(o["key"][len(base) :])[1]}
            for o in raw["objects"]
            if o["key"].endswith(RECORDING_EXTS)
        ]
        places = {t: ["restricted", P(t)] for t in ("raw", "validated", "quarantine", "extracted", "ncore")}
        places.update({"anonymised": ["lake", P("anonymised")], "clips": ["lake", P("clips")]})
        incomplete = (
            []
            if index
            else sorted(f["name"][: -len(".mp4")] for f in files if f["qc"] == "PASS" and not f["clips_prefix"])
        )
        return {
            "drive": name,
            "source": src,
            "uri": f"s3://{self.bucket('restricted')}/{base}",
            "files": files,
            "recordings": recordings,
            "recording_verdict": _verdict_view(self.recording_verdict(name, rec)),
            "places": places,
            "truncated": raw["truncated"],
            "clips_index": index,
            # also an imported drive's, whose clips come with no file of its own
            "clips_prefix": _layout.clips_prefix(src, name) if index else None,
            "split_incomplete": incomplete,
            **self.layout_conversions(src, name),
        }

    def layout_conversions(self, source: str, name: str) -> dict:
        """A layout drive's NCore conversions and its NCore jobs that still run. exported: the artifacts bucket holds
        the copy's checks.json, which data ncore-export writes last. Unreadable: ncore_error only, so the page shows."""
        base = _layout.drive_prefix("ncore", source, name)
        try:
            ids = sorted(
                (
                    p[len(base) + len("run_id=") : -1]
                    for p in self.list_prefix("restricted", base)["prefixes"]
                    if p.startswith(base + "run_id=")
                ),
                reverse=True,
            )
            jobs = self.jobs("recording")
        except Exception as e:  # noqa: BLE001
            return {
                "ncore_runs": [],
                "ncore_error": str(e)[:200] if isinstance(e, NotFound) else core_aws.code(e) or type(e).__name__,
            }
        ids = [r for r in ids if _layout.RUN_ID_RE.fullmatch(r)][:EXTRACTIONS_READ]

        def one(rid: str) -> dict:
            key = _layout.ncore_checks_key(source, name, rid)
            doc = self.get_json("restricted", key, ttl=30)
            doc = doc if isinstance(doc, dict) and not doc.get("_unreadable") else {}
            win = doc.get("window") if isinstance(doc.get("window"), dict) else {}
            word = lambda v: mask.one_line(v, 80) if isinstance(v, (str, int)) and not isinstance(v, bool) else None  # noqa: E731
            verdict = doc.get("verdict")
            try:
                copied = bool(self.head("gpu", key)) if verdict == "PASS" else None
            except Exception:  # noqa: BLE001  no artifacts bucket in this region: not known
                copied = None
            return {
                "run_id": rid,
                "b": "restricted",
                "time": name_time(rid),
                "status": "SUCCEEDED" if verdict == "PASS" else "FAILED" if verdict == "FAIL" else "RUNNING",
                "start_s": word(win.get("start_s")),
                "duration_s": word(win.get("duration_s")),
                "sequence_id": word(doc.get("sequence_id")),
                "recording_run": word(doc.get("recording_run")),
                "exported": copied,
            }

        out = list(self.pool.map(one, ids))
        out += [
            {"job_id": j["id"], "status": j["status"], "time": j["created"]}
            for j in jobs or []
            if j.get("name") == f"ncore-{name}"
            and state(j.get("status")) == "running"
            and prefixes.JOB_ID.fullmatch(j["id"] or "")
            and self.job_kind("recording", j) == "ncore"
        ]
        out.sort(key=lambda x: x["time"] or "", reverse=True)
        return {"ncore_runs": out}

    def drive_conversions(self, name: str) -> dict:
        """A raw/<drive>/ drive's NCore runs and its jobs without a run.json yet (bin/recording.sh names them
        ncore-<drive>). Unreadable: ncore_error only."""
        try:
            runs = self.runs("ncore", "restricted")
            jobs = self.jobs("recording")
        except Exception as e:  # noqa: BLE001
            return {
                "ncore_runs": [],
                "ncore_error": str(e)[:200] if isinstance(e, NotFound) else core_aws.code(e) or type(e).__name__,
            }
        out = []
        for r in runs:
            p = r.get("params") if isinstance(r.get("params"), dict) else {}
            if str(p.get("drive")) != name:
                continue
            word = lambda k: (
                mask.one_line(p[k], 80) if isinstance(p.get(k), (str, int)) and not isinstance(p.get(k), bool) else None
            )  # noqa: E731
            out.append(
                {
                    "run_id": r["run_id"],
                    "status": r["status"],
                    "time": r["time"],
                    "start_s": word("start_s"),
                    "duration_s": word("duration_s"),
                    "sequence_id": word("sequence_id"),
                    "recording_run": word("recording_run"),
                }
            )
        # A folder without run.json yet (a running conversion) shows as its job's row
        seen = {r["run_id"] for r in runs if r.get("has_run_json")}
        out += [
            {"job_id": j["id"], "status": j["status"], "time": j["created"]}
            for j in jobs or []
            if j.get("name") == f"ncore-{name}"
            and j["id"] not in seen
            and prefixes.JOB_ID.fullmatch(j["id"] or "")
            and self.job_kind("recording", j) == "ncore"
        ]
        out.sort(key=lambda x: x["time"] or "", reverse=True)
        return {"ncore_runs": out}

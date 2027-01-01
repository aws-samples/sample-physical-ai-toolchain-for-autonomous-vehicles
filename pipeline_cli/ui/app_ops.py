"""The operations pages: the connection, Step Functions graphs, recent activity, Agent guard, Pins, the shared cache
and the lineage build."""

from __future__ import annotations

import datetime as dt
import os
import re
from pipeline_cli.core import aws as core_aws, env as core_env, hints, mask
from pipeline_cli.core.errors import BadKey, Forbidden, NotFound
from pipeline_cli.lib import cache
from pipeline_cli.lib import agent_profile as lib_agent
from pipeline_cli.lib import pins as lib_pins
from pipeline_cli.lib.sfn import DIR_MACHINES, IMPROVE_MACHINE, MACHINE_STAGE
from pipeline_cli.lib.runs import state
from pipeline_cli.lib.store import KEEP, iso
from pipeline_cli.ui.common import (
    as_profile,
    aws_profile,
    repo,
)
from pipeline_cli.ui.checks import _deploy, _FixCtx, cli_words
from pipeline_cli.ui.app_common import ALPASIM_REPO, CURATOR_REPO, NUREC_REPOS, STAGE_GATES, alpasim_cache_tags
from pipeline_cli.ui.app_launch import nurec_image_users


# The image entries and tag of `cache fill --fill curator` (standard library only, no Dockerfile pin call)
CD = repo.load("scripts/curator_dockerfile.py")

# The shared cache (#/cache): states from the fill markers and ECR's describe-images
FILL_MARKERS = "cache-fill/markers/"  # scripts/cache_fill.sh DONE_PREFIX (<key>@<rev>; CacheFillRole writes)
CURATOR_GB = 43  # about 43 GB (bin/cache-fill.sh, stacks/curate_stack.py)
NUREC_COMPUTE = repo.load("bin/cache_fill.py").NUREC_COMPUTE  # the compute type of the NuRec build, which bills more
# The scenario preview image's ECR repository and the stack that makes it ([stages.scenario] enabled = true)
SCENARIO_REPO = repo.load("stacks/pins.py").SCENARIO_IMAGE_REPO
SCENARIO_STACK = repo.load("bin/cache_fill.py").REPO_STACK["scenario"]
CACHE_FILL_KEYS = {"models", "fill", "force", "dry_run"}
CACHE_SIDE_SAY = {"gpu": "GPU side", "lake": "Data-lake side"}  # page names of lib.cache SIDES
# Where each side's fill writes (the billing note and the confirmation)
CACHE_WRITES = {"gpu": "the artifacts bucket's cache/ and ECR", "lake": "the data lake's models/ and ECR"}
# The head's word when the caption image differs, as on its row (js/ops.js IMAGE_DIFFERS)
CACHE_IMAGE_DIFFERS = "Caption image: checkout differs"


def _build_stamp(builds: list[dict]) -> tuple | None:
    """The cache key of a side's ECR images: (ID, end) of its newest fill build, once every listed build ended. None
    while any runs: a whole fill's NuRec and Curator builds can end after its FILL=all build."""
    if not builds or any(b.get("status") == "IN_PROGRESS" or not b.get("end") for b in builds):
        return None
    return (builds[0]["id"], builds[0]["end"])


def _cache_head(entries: list[dict], needed: list[dict]) -> dict:
    """One deployed side's lamp and word in the Cache page's head. needed: what runs need by default. Another missing
    entry is only not filled. An unread entry is never cached."""
    n = lambda xs, s: sum(1 for x in xs if x and x["state"] == s)  # noqa: E731
    need, miss, stale, unk = n(needed, "missing"), n(entries, "missing"), n(entries, "stale"), n(entries, "unknown")
    kind, word = (
        ("caution", f"{need} missing that runs need")
        if need
        else ("idle", f"Default set cached · {miss} not filled")
        if miss
        else ("caution", f"{stale} stale")
        if stale
        else ("caution", CACHE_IMAGE_DIFFERS)
        if n(entries, "differs")
        else ("unknown", f"{unk} not read")
        if unk
        else ("ok", "Everything pinned is cached")
    )
    return {"kind": kind, "word": word}


AGENT_AUDIT = 20  # newest audit lines shown (`agent audit` shows more)
AGENT_SESSIONS = 10  # newest sessions shown (`agent profile --json` has all)
# `pins status` reads the internet (git ls-remote, the Hugging Face API): kept longer, and warm() never reads it
PINS_TTL_S = 600
BUILD_LAMP = {
    "SUCCEEDED": ("ok", "Succeeded"),
    "IN_PROGRESS": ("running", "Running"),
    "FAILED": ("failed", "Failed"),
    "FAULT": ("failed", "Fault"),
    "TIMED_OUT": ("failed", "Timed out"),
    "STOPPED": ("caution", "Stopped"),
}


class OpsPages:
    """The operations pages' methods of App."""

    # --- Connection --------------------------------------------------------------------------------------------------
    def health(self, fresh: bool = False) -> dict:
        """Whether the credentials reach STS, with only the account ID's last 4 digits. fresh: skip the 60 s memo, so
        the light changes at once on expired credentials."""
        if fresh:
            self.cache.drop(("sts",))
        try:
            ident = self.cache.get(("sts",), 60, lambda: self.aws.client("sts").get_caller_identity(), stale=False)
        except Exception as e:  # noqa: BLE001
            return {
                "connected": False,
                "error": core_aws.code(e) or type(e).__name__,
                "message": mask.mask_account(mask.redact(str(e)))[:300],
            }
        arn = ident.get("Arn") or ""
        acct = str(ident.get("Account") or (arn.split(":")[4] if arn.count(":") >= 5 else ""))
        if acct.isdigit() and len(acct) == 12:
            self.accounts.add(acct)
        masked = "••••••••" + acct[-4:] if acct else ""
        m = re.search(r":(assumed-role|user|role)/([^/]+)", arn)
        return {
            "connected": True,
            "account_masked": masked,
            "role": m.group(2) if m else "",
            "identity_masked": arn.replace(acct, masked) if acct else arn,
        }

    # --- Step Functions definitions (the page draws the graph) ------------------------------------------------------
    def statemachine(self, key: str) -> dict:
        """The Reader's state machine, or why it is not deployed and how to deploy it."""
        found = self.state_machine(key)
        if found:
            return found
        # Not deployed is a state, not a 404 that the browser would log. A loop without the stage's machine lacks its
        # gate (app.py makes gated stages' machines only). The fix is a deploy with the gate: bin/deploy.sh adds the
        # deployed flagged stacks' gates too, so no other stage machine goes
        if key in MACHINE_STAGE and self.machine_arn("loop-state-machine-arn"):
            flag = STAGE_GATES.get(MACHINE_STAGE[key])
            # the gate's pai.toml line (STAGE_GATES keeps the form of bin/pipeline-run.sh)
            gate = repo.config().line(*flag.removeprefix("-c ").split("=", 1)) if flag else None
            words = ["infra", "deploy", "PhysicalAiAutoOrchestration"]
            return {
                "key": key,
                "deployed": False,
                "gate_off": True,
                "gate": gate,
                "command": as_profile(hints.cmd(words, region=self.aws.region), aws_profile()),
                "message": (
                    f"PhysicalAiAutoOrchestration was deployed without {gate} in pai.toml: this stage's runs go "
                    "to direct EC2. To run them through Step Functions, set it in pai.toml and deploy it again"
                    if gate
                    else "PhysicalAiAutoOrchestration has no state machine for this stage: its runs go to direct "
                    "EC2. To run them through Step Functions, deploy it again"
                ),
            }
        return {
            "key": key,
            "deployed": False,
            "message": "Step Functions is not deployed ([stages.orchestration] enabled = true): runs go to direct EC2",
        }

    def step_machines(self, s: dict) -> list[str]:
        """Contract keys of the state machines that hold stage executions."""
        keys = [k for w, d in s["dirs"] if w == "gpu" for k in DIR_MACHINES.get(d, ())]
        if s.get("loops"):
            keys.insert(0, IMPROVE_MACHINE)
        return list(dict.fromkeys(keys))

    # --- Recent executions and jobs (the home page's chart) ----------------------------------------------------------
    def activity(self, days: int = 14, now: dt.datetime | None = None) -> dict:
        """The runs and jobs that started in the last DAYS days. Without credentials: no items and connected False, so
        the home chart shows its line, not an error box."""
        if not 1 <= days <= 60:
            raise BadKey("days must be 1-60")
        now = now or dt.datetime.now(dt.timezone.utc)
        since = (now - dt.timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            return self._activity(days, since)
        except Exception as e:
            if not core_aws.no_credentials(e):
                raise
            return {
                "days": days,
                "since": since,
                "items": [],
                "connected": False,
                "error": core_aws.code(e) or type(e).__name__,
                "message": mask.mask_account(mask.redact(str(e)))[:300],
            }

    def _activity(self, days: int, since: str) -> dict:
        took = lambda a, b: (
            (
                dt.datetime.fromisoformat(b.replace("Z", "+00:00"))  # noqa: E731
                - dt.datetime.fromisoformat(a.replace("Z", "+00:00"))
            ).total_seconds()
            if a and b
            else None
        )

        def station(s: dict) -> list[dict]:
            # A data-lake or restricted run also has a Batch job with its RUN_ID: one conversion never counts twice
            items: list[dict] = []
            lake_runs: set[str] = set()
            for where, d in s["dirs"]:
                try:
                    rs = self.runs(d, where, since[:10])  # only the dt partitions of the window
                except (NotFound, Forbidden):
                    continue
                if where in ("lake", "restricted"):
                    lake_runs |= {r["run_id"] for r in rs}
                items += [
                    {
                        "stage": s["id"],
                        "dir": d,
                        "bucket": where,
                        "kind": "run",
                        "time": r["time"],
                        "status": r["status"],
                        "duration_s": r.get("duration_s"),
                        # A running run's last update. time stays its start: the day that the chart counts it on
                        **(
                            {"updated": r.get("updated") or r.get("modified")}
                            if state(r["status"]) == "running" and (r.get("updated") or r.get("modified"))
                            else {}
                        ),
                    }
                    for r in rs
                    if r.get("time") and r["time"] >= since
                ]
            for queue, kind in s["queues"]:
                try:
                    js = self.jobs(queue) or []
                except NotFound:
                    continue
                items += [
                    {
                        "stage": s["id"],
                        "dir": None,
                        "bucket": "lake",
                        "kind": "job",
                        "time": j["created"],
                        "status": j["status"],
                        "duration_s": took(j.get("started"), j.get("stopped")),
                    }
                    for j in js
                    if (kind is None or self.job_kind(queue, j) == kind)
                    and j.get("created")
                    and j["created"] >= since
                    and j["id"] not in lake_runs
                    and j.get("run_id") not in lake_runs
                ]
            return items

        # The stations at once on step_pool, as pipeline(): their single reads run on the Reader's pool
        items = [i for got in self.step_pool.map(station, self.steps()) for i in got]
        items.sort(key=lambda i: i["time"])
        return {"days": days, "since": since, "items": items}

    # --- Agent guard (☰ Agent guard, #/agent) -----------------------------------------------------------------------
    # Local files only, no AWS. The page writes nothing: `agent allow|remove|set` need --yes, which only the operator
    # gives. The home folder shows as ~, and an audit line keeps only its decision, not the transcript path, the working
    # folder or the tool ID
    def agent_view(self) -> dict:
        """The Agent guard page: lib.agent_profile.status, newest audit lines and the CLI's plan lines (no --yes)."""
        whole = lib_agent.autonomy().LOG_COMMAND_MAX  # the guard's own limit: the page shows what the log holds

        # Escapes first, so none splits the home folder. Masks before the cut, so the cut never leaves part of one
        def text(v, n: int = 300):
            if not isinstance(v, str):
                return v
            s = mask.for_terminal(v).replace("\n", " ").replace("\t", " ")
            s = mask.mask_account(mask.mask_home(s))
            return s if len(s) <= n else s[: n - 1] + "…"

        # The guard cuts a long command before any mask: its last word can be part of a path or account ID that no
        # mask finds, so it goes
        def logged(v):
            if isinstance(v, str) and len(v) >= whole:
                v = v.rpartition(" ")[0] + " …"
            return text(v, whole)

        s = lib_agent.status()
        rows = lib_agent.audit(s["audit"], AGENT_AUDIT)
        # The guard refuses a bad state: the page shows the rest, not an error
        sessions = s["sessions"] if isinstance(s["sessions"], dict) else {}
        recent = sorted(
            ((k, u) for k, u in sessions.items() if isinstance(u, dict)), key=lambda kv: str(kv[1].get("updated"))
        )[-AGENT_SESSIONS:]
        keep = (
            "time",
            "mode",
            "permission_mode",
            "decision",
            "why",
            "session_id",
            "path",
            "region",
            "src_region",
            "rule",
            "job_hours",
            "command",
        )
        # A setup example for this deployment's regions and its plan lines
        gpu = self.aws.region
        lake = self.aws.src_region or gpu
        regions = list(dict.fromkeys([gpu, lake]))
        example = {
            "version": 1,
            "max_job_hours": 12,
            "otherwise": "ask",
            "allow": [
                {"command": "launch transfer", "regions": regions, "max_starts": 4, "job_hours": 2},
                {"command": "runs cancel", "regions": regions, "max_starts": 10, "job_hours": 0},
            ],
        }
        setup = {
            "regions": regions,
            "profile": example,
            "allow": [
                hints.cmd(
                    ["agent", "allow", *e["command"].split()],
                    region=e["regions"],
                    max_starts=e["max_starts"],
                    job_hours=e["job_hours"],
                )
                for e in example["allow"]
            ],
            "set": hints.cmd(["agent", "set"], max_job_hours=example["max_job_hours"], otherwise=example["otherwise"]),
            "check": hints.cmd(["agent", "profile"]),
            # The guard requires --region and --src-region once each and first, also when they name the same region
            "start": hints.cmd(["launch", "transfer"], region=gpu, src_region=lake, clips="<clip>"),
        }
        return {
            "paths": {k: text(s[k]) for k in ("profile", "state", "audit")},
            "valid": s["valid"],
            "error": text(s["error"]),
            "profile": s["profile_data"],
            "sessions": {
                text(k, 80): {
                    "starts": u.get("starts") or {},
                    "job_hours": u.get("job_hours"),
                    "updated": text(u.get("updated"), 40),
                }
                for k, u in recent
            },
            "sessions_last": AGENT_SESSIONS,
            "audit": [
                {k: logged(r.get(k)) if k in ("command", "path") else text(r.get(k)) for k in keep} for r in rows
            ],
            "audit_last": AGENT_AUDIT,
            # The start lines use .env's AWS_PROFILE, else this session's. In auto mode the guard refuses every start
            # when .env sets an AWS_PROFILE that the agent did not start with (agent_autonomy.dotenv_account)
            "aws_profile": aws_profile() or None,
            "dotenv_profile": core_env.read_dotenv(os.environ).get("AWS_PROFILE"),
            # the commands that the guard never allows, with reasons
            "never": sorted(lib_agent.autonomy().NEVER.items()),
            "setup": setup,
            "commands": [hints.cmd(["agent", "profile"]), hints.cmd(["agent", "audit"], last=100)],
            "writes": [
                hints.cmd(
                    ["agent", "allow"], "<command words>", region="<region>", max_starts="<n>", job_hours="<hours>"
                ),
                hints.cmd(["agent", "remove"], "<command words>"),
                hints.cmd(["agent", "set"], max_job_hours="<hours>", otherwise="ask"),
            ],
        }

    # --- Pins (☰ Pins, #/pins) -------------------------------------------------------------------------------------
    # lib.pins.status reads the upstream at URLs from pins/ only. The page gives plans: it changes no pin and deploys
    # nothing
    def pins_view(self, refresh: bool = False) -> dict:
        """The Pins page: lib.pins.status, kept PINS_TTL_S, with a lamp per deployed copy and plans in their regions."""
        if refresh:
            self.cache.drop(("pins",))
        d = self.cache.get(("pins",), PINS_TTL_S, lambda: lib_pins.status(self.aws, lib_pins.loader()))
        dep = d["deployed"]
        rows = [
            {
                **r,
                "lamp": self._pin_lamp(r["status"]),
                "deploy": self.copy_cmd(["infra", "deploy", r["stack"]], region=r["region"]) if r["deploy"] else None,
                "desktop": self.copy_cmd("desktop refresh") if r.get("desktop") else None,
            }
            for r in dep["rows"]
        ]
        rec = [
            {
                **x,
                "deploy": [self.copy_cmd(["infra", "deploy", *p["stacks"]], region=p["region"]) for p in x["deploy"]],
                "desktop": self.copy_cmd("desktop refresh") if x["desktop"] else None,
                "cache": self._fill_cmd(x["cache"]) if x["cache"] else None,
                "gate": self._pin_gate(x["gate"]),
            }
            for x in d["recommended"]
        ]
        up = {**d["upstream"], "heads": [{**x, "gate": self._pin_gate(x.get("gate"))} for x in d["upstream"]["heads"]]}
        if up.get("error"):
            # Offline, the held pins are still rows with their reason: pins/ alone says them
            up["held"] = [
                {
                    "name": r.name,
                    "kind": r.kind,
                    "pinned": lib_pins.text_value(r.value),
                    "hold": str(r.meta["hold"]),
                    "source": r.source,
                }
                for r in lib_pins.loader().records()
                if r.meta.get("hold")
            ]
        stale = bool(dep["error"]) or lib_pins.stale_copies(dep["rows"])  # the CLI's exit 1
        listed = {
            x["name"] for k in ("releases", "heads", "not_checked", "current_pins", "held") for x in up.get(k, [])
        }
        copies = {key: n for n, (*_, key) in enumerate(lib_pins.DEPLOYED)}
        return {
            **d,
            "deployed": {**dep, "rows": [{**r, "copy": copies.get(r.get("key"))} for r in rows], "stale": stale},
            "upstream": up,
            "recommended": rec,
            "notes": lib_pins.notes(lib_pins.loader(), listed),
            "commands": [self.copy_cmd(["pins", "status"])],
        }

    def pins_copy(self, n: str) -> dict:
        """One deployed pins.env copy for View. n indexes lib.pins.DEPLOYED, never a key, so only those fixed keys can
        be read. Not kept: a deploy changes it."""
        if not re.fullmatch(r"[0-9]", n or ""):
            raise BadKey(f"n: a pins.env copy, 0 to {len(lib_pins.DEPLOYED) - 1}")
        return lib_pins.copy_view(self.aws, lib_pins.loader(), int(n))

    def _fill_cmd(self, line: str) -> str:
        """lib.pins' cache fill line for this session, with the data lake's region for <data-lake-region>."""
        words = cli_words(line) or ["cache", "fill"]
        return self.copy_cmd([self.aws.src_region if w == "<data-lake-region>" else w for w in words])

    def _pin_gate(self, g: dict | None) -> dict | None:
        """A Spec component's gate with its plans for this session's --region and --profile."""
        return {**g, "commands": [c + self.aws_flags() for c in g["commands"]]} if g else None

    @staticmethod
    def _pin_lamp(state: str) -> str:
        """A deployed copy's lamp. idle: only pins that its readers do not use differ. caution: a deploy is due, a task
        and not a failure."""
        if state == "not deployed":
            return "inactive"
        return "ok" if state == "same" else "idle" if state == lib_pins.UNUSED else "caution"

    # --- Shared cache (☰ Cache) -------------------------------------------------------------------------------------
    def _builds(self, project: str, ids: list[str], where: str = "gpu") -> list[dict]:
        """The Reader's builds of one side, each with the page's lamp and word."""
        return [
            {**b, "lamp": lamp, "word": word}
            for b in self.builds(project, ids, where)
            for lamp, word in [BUILD_LAMP.get(b["status"], ("unknown", str(b["status"] or "Unknown")))]
        ]

    def _ecr_images(
        self,
        repo: str,
        errors: list[str],
        where: str = "gpu",
        stack: str = "PhysicalAiAutoBase",
        gone: set[str] | None = None,
        stamp: tuple | None = None,
    ) -> list[dict] | None:
        """Tagged images of a cache ECR repository: [] without it, None when unreadable, each with a text in errors.
        gone gets a missing repository. With a stamp (only the fill pushes) they are kept until that build changes,
        else 30 s."""

        def describe():
            ecr, imgs, kw = (
                self.aws.client("ecr", where),
                [],
                {"repositoryName": repo, "maxResults": 1000, "filter": {"tagStatus": "TAGGED"}},
            )
            for _ in range(5):
                r = ecr.describe_images(**kw)
                imgs += [
                    {
                        "tags": i.get("imageTags", []),
                        "size": i.get("imageSizeInBytes"),
                        "pushed": iso(i.get("imagePushedAt")),
                    }
                    for i in r.get("imageDetails", [])
                ]
                if not r.get("nextToken"):
                    break
                kw["nextToken"] = r["nextToken"]
            return imgs

        try:
            return self.cache.get(("ecr", where, repo, stamp), KEEP if stamp else 30, describe)
        except Exception as e:  # noqa: BLE001
            imgs = None if core_aws.code(e) != "RepositoryNotFoundException" else []
            if imgs is not None and gone is not None:
                gone.add(repo)
            errors.append(
                f"ECR {repo} does not exist{'' if where == 'gpu' else ' in ' + self.aws.region_of(where)}: deploy {stack}"
                if imgs is not None
                else f"{core_aws.code(e) or type(e).__name__}: could not describe the images of ECR {repo}"
            )
            return imgs

    def cache_contents(self, stamp: tuple | None = None) -> dict:
        """Each shared-cache entry's state: models by their fill markers (the next fill skips by them), images by the
        ECR tags that runners pull. cached: the pinned revision. stale: only another revision or tag."""
        nr = cache.manifest().get("nurec_images")
        nurec_on = isinstance(nr, dict) and isinstance(nr.get("commit"), str)
        # A fill of a gone repository's image stops, and a whole fill leaves its build out (bin/cache_fill.py)
        gone: set[str] = set()
        # errors per read, in the page's order
        errs: dict[str, list[str]] = {
            k: []
            for k in ["markers", ALPASIM_REPO, CURATOR_REPO, *(n for _, n in NUREC_REPOS if nurec_on), SCENARIO_REPO]
        }

        def read(k: str):
            if k == "markers":
                return self._fill_marks("gpu", errs[k], "the artifacts bucket")
            # AlpaSim runs push here too (scripts/run_alpasim.sh push_image): kept 30 s only
            if k == ALPASIM_REPO:
                return self._ecr_images(k, errs[k])
            stack = SCENARIO_STACK if k == SCENARIO_REPO else "PhysicalAiAutoBase"
            return self._ecr_images(k, errs[k], stack=stack, gone=gone, stamp=stamp)

        reads = dict(zip(errs, self.pool.map(read, list(errs))))
        errors = [e for k in errs for e in errs[k]]
        marks = reads["markers"]
        models = []
        for key, e in cache.manifest()["models"].items():
            got = None if marks is None else marks.get(key, {})
            state = "unknown" if got is None else "cached" if e["revision"] in got else "stale" if got else "missing"
            models.append(
                {
                    "key": key,
                    "repo_id": e["repo_id"],
                    "revision": e["revision"],
                    "approx_gb": e.get("approx_gb"),
                    "used_by": e.get("used_by", ""),
                    "default": key in cache.manifest()["default_models"],
                    "state": state,
                    "filled": (got or {}).get(e["revision"]),
                    "found": sorted(r for r in (got or {}) if r != e["revision"]),
                }
            )

        imgs = reads[ALPASIM_REPO]
        images = []
        for name, tag in alpasim_cache_tags().items():
            commit = cache.manifest()["alpasim_images"][name]
            hit = next((i for i in imgs or [] if tag in i["tags"]), None)
            found = sorted(t for i in imgs or [] for t in i["tags"] if t.startswith(commit[:12]) and t != tag)
            images.append(
                {
                    "name": name,
                    "commit": commit,
                    "tag": tag,
                    "used_by": f"{name}.sh",
                    "state": "unknown" if imgs is None else "cached" if hit else "stale" if found else "missing",
                    "size": hit and hit["size"],
                    "pushed": hit and hit["pushed"],
                    "found": found,
                }
            )
        # stale: only another tag of the same release
        cur, curator = reads[CURATOR_REPO], []
        for name, e in CD.entries(cache.manifest()).items():
            tag = CD.cache_tag(e)
            hit = next((i for i in cur or [] if tag in i["tags"]), None)
            found = sorted(t for i in cur or [] for t in i["tags"] if t.startswith(e["ref"] + "-") and t != tag)
            curator.append(
                {
                    "name": name,
                    "ref": e["ref"],
                    "commit": e["commit"],
                    "tag": tag,
                    "used_by": cache.manifest()["curator_images"][name].get("used_by"),
                    "state": "unknown" if cur is None else "cached" if hit else "stale" if found else "missing",
                    "size": hit and hit["size"],
                    "pushed": hit and hit["pushed"],
                    "found": found,
                    "no_repo": CURATOR_REPO in gone,
                }
            )
        # tagged with the pinned commit. stale: only another commit's tag
        nurec = []
        if nurec_on:
            tag = nr["commit"][:12]
            for word, name in NUREC_REPOS:
                imgs = reads[name]
                hit = next((i for i in imgs or [] if tag in i["tags"]), None)
                found = sorted(t for i in imgs or [] for t in i["tags"] if t != tag)
                nurec.append(
                    {
                        "name": f"nurec-{word}",
                        "repo": name,
                        "commit": nr["commit"],
                        "tag": tag,
                        "used_by": nurec_image_users(word),
                        "state": "unknown" if imgs is None else "cached" if hit else "stale" if found else "missing",
                        "size": hit and hit["size"],
                        "pushed": hit and hit["pushed"],
                        "found": found,
                        "no_repo": name in gone,
                    }
                )
        # tagged by its base, build args and files. stale: only another tag
        sc, imgs = cache.manifest()["images"]["scenario"], reads[SCENARIO_REPO]
        hit = next((i for i in imgs or [] if sc["tag"] in i["tags"]), None)
        found = sorted(t for i in imgs or [] for t in i["tags"] if t != sc["tag"])
        scenario = [
            {
                "name": "scenario",
                "tag": sc["tag"],
                "used_by": sc.get("used_by", ""),
                "state": "unknown" if imgs is None else "cached" if hit else "stale" if found else "missing",
                "size": hit and hit["size"],
                "pushed": hit and hit["pushed"],
                "found": found,
                "no_repo": SCENARIO_REPO in gone,
            }
        ]
        # PhysicalAiAutoScenario has its own gate: without its repository, no row and no error. js/ops.js cacheFillForm
        # reads the empty list as no_repo
        if SCENARIO_REPO in gone:
            scenario, errors = [], [e for e in errors if e not in errs[SCENARIO_REPO]]
        return {
            "models": models,
            "images": images,
            "curator": curator,
            "nurec": nurec,
            "scenario": scenario,
            "curator_gb": CURATOR_GB,
            "nurec_compute": NUREC_COMPUTE,
            "buildkit": cache.manifest().get("buildkit_image"),
            "errors": errors,
            "mode": self.contract("base", "cache-mode"),
            "bucket": self.bucket("gpu"),
            "repo": ALPASIM_REPO,
            "curator_repo": CURATOR_REPO,
            "scenario_repo": SCENARIO_REPO,
        }

    def _fill_marks(self, where: str, errors: list[str], bucket_say: str) -> dict | None:
        """One side's fill markers {key: {revision: modified}}, or None when the listing fails (text in errors)."""
        marks: dict = {}
        try:
            for o in self.list_prefix(where, FILL_MARKERS, delimiter=False, ttl=30)["objects"]:
                key, _, rev = o["key"][len(FILL_MARKERS) :].partition("@")
                marks.setdefault(key, {})[rev] = o["modified"]
        except Exception as e:  # noqa: BLE001  unreadable: the state is unknown (the page shows the error text)
            errors.append(
                str(e)
                if isinstance(e, NotFound)
                else f"{core_aws.code(e) or type(e).__name__}: could not list {FILL_MARKERS} in {bucket_say}"
            )
            return None
        return marks

    def lake_contents(self) -> dict:
        """The data-lake side of the cache: each model by its fill marker (its tar sits at its key, which the caption
        job reads) and the caption image."""
        m, errors, image_errors = cache.manifest()["lake"], [], []
        marks, image = self.pool.map(
            lambda f: f(),
            [
                lambda: self._fill_marks("lake", errors, "the data lake"),
                lambda: self.caption_image(image_errors),
            ],
        )
        models = []
        for key, e in m["models"].items():
            got = None if marks is None else marks.get(key, {})
            models.append(
                {
                    "key": key,
                    "repo_id": e["repo_id"],
                    "revision": e["revision"],
                    "approx_gb": e.get("approx_gb"),
                    "used_by": e.get("used_by", ""),
                    "default": key in m["default_models"],
                    "tar": e["key"],
                    "state": "unknown"
                    if got is None
                    else "cached"
                    if e["revision"] in got
                    else "stale"
                    if got
                    else "missing",
                    "filled": (got or {}).get(e["revision"]),
                    "found": sorted(r for r in (got or {}) if r != e["revision"]),
                }
            )
        return {"models": models, "image": image, "errors": errors + image_errors, "bucket": self.bucket("lake")}

    def caption_image(self, errors: list[str]) -> dict | None:
        """The deployed caption job's tag and its state in the data-lake region's ECR. None while PhysicalAiAutoIngest
        publishes no tag. differs: the deployed tag is cached and the checkout pins another. A deploy moves the caption
        job to that tag, and the job stores nothing until a fill builds it."""
        img = cache.manifest()["lake"]["images"]["caption"]
        tag = self.contract("ingest", "caption-image-tag", where="lake")
        if not tag:
            return None
        imgs = self._ecr_images(img["repo"], errors, "lake", "PhysicalAiAutoIngest")
        hit = next((i for i in imgs or [] if tag in i["tags"]), None)
        return {
            "name": "caption",
            "repo": img["repo"],
            "tag": tag,
            "pinned": img["tag"],
            "used_by": img.get("used_by", ""),
            "state": "unknown"
            if imgs is None
            else ("cached" if tag == img["tag"] else "differs")
            if hit
            else "stale"
            if imgs
            else "missing",
            "size": hit and hit["size"],
            "pushed": hit and hit["pushed"],
        }

    def _side_builds(self, side: str, project: str, want: str) -> tuple[list[dict], dict | None]:
        """One side's recent builds and the chosen one (want, else the newest). A just-started want can be newer than
        the kept listing: it is read again. NotFound when want is not a build of it."""
        where = cache.SIDES[side]["where"]
        ids = self.recent_builds(project, where)
        if want and want not in ids:
            self.cache.drop(("build-ids", project))
            ids = self.recent_builds(project, where)
        builds = self._builds(project, ids + ([want] if want and want not in ids else []), where) if ids or want else []
        chosen = next((b for b in builds if b["id"] == (want or ids[0])), None) if builds else None
        if want and not chosen:
            raise NotFound(f"no build {want} of {project} in {self.aws.region_of(where)}")
        return [b for b in builds if b["id"] in ids], chosen

    def cache_view(self, build: str = "") -> dict:
        """The Cache page of both sides. The GPU side is off by default, so the deployed sides come first. An unread
        data-lake side shows its error beside the GPU side."""
        r, src, prof = self.aws.region, self.aws.src_region, aws_profile()
        # BadKey: the ID of neither side's project
        want = self.build_side(build) if build else None

        def builds_of(side: str, proj: str | None) -> tuple[list[dict], dict | None]:
            return self._side_builds(side, proj, build if want == side else "") if proj else ([], None)

        # Builds first: the GPU side's builds key its images (_build_stamp)
        def gpu_side():
            proj = self.fill_project("gpu")
            got = builds_of("gpu", proj)
            return proj, got, self.cache_contents(_build_stamp(got[0]))

        def lake_side():
            try:
                proj = self.fill_project("lake")
            except Exception as e:  # noqa: BLE001  unreadable: that side's error, not the page's
                return None, ([], None), e
            got = builds_of("lake", proj)
            try:
                return proj, got, self.lake_contents()
            except Exception as e:  # noqa: BLE001
                return None, ([], None), e

        (project, (gpu_builds, gpu_chosen), contents), (lake_project, (lake_builds, lake_chosen), lake_read) = (
            self.page_pool.map(lambda f: f(), [gpu_side, lake_side])
        )
        if isinstance(lake_read, Exception):
            code = core_aws.code(lake_read) or type(lake_read).__name__
            why = f"{code}: could not read the data-lake side of the cache in {src}"
            lake = {"project": None, "region": src, "builds": [], "deploy": None, "models": [], "image": None}
            lake.update(errors=[why], bucket=None, unread=True)
        else:
            lake = {"project": lake_project, "region": src, "builds": [], "deploy": None, **lake_read}
        out = {
            "project": project,
            "region": r,
            "operate": self.operate,
            "contents": contents,
            "lake": lake,
            "builds": [],
            "build": None,
            "last": None,
            "side": want or "gpu",
            "deploy": None,
            "commands": [],
        }
        out["builds"], lake["builds"] = gpu_builds, lake_builds
        chosen, homes = {"gpu": gpu_chosen, "lake": lake_chosen}, {"gpu": (project, out), "lake": (lake_project, lake)}
        for name, (proj, home) in homes.items():
            spec = cache.SIDES[name]
            home["setting"] = spec["setting"]
            if not proj and not home.get("unread"):
                # The GPU side's line names its setting, so its fix leads only to the command
                fix = _deploy(spec["stack"], _FixCtx("", "", r, src), setting=spec["setting"], named=name == "gpu")
                home["deploy"] = fix and {**fix, "commands": [as_profile(x, prof) for x in fix["commands"]]}
        # Last fill: the newest build of either side (the GPU side's on a tie), shown unless build names one
        newest = [{**home["builds"][0], "side": name} for name, (_, home) in homes.items() if home["builds"]]
        out["last"] = max(newest, key=lambda b: b["start"] or "", default=None)
        side = want or (out["last"]["side"] if out["last"] else "lake" if lake_project and not project else "gpu")
        out["side"], out["build"] = side, chosen.get(side)
        up = {"gpu": bool(project), "lake": bool(lake_project)}
        out["order"] = sorted(homes, key=lambda s: not up[s])  # the deployed sides first, the GPU side first of two
        img = lake["image"]
        heads = {
            "gpu": _cache_head(
                [
                    *contents["models"],
                    *contents["images"],
                    *contents["curator"],
                    *contents["nurec"],
                    *contents["scenario"],
                ],
                # the NuRec stages and AlpaSim on a NuRec scene pull the NuRec images (scripts/nurec_images.sh)
                [*(m for m in contents["models"] if m["default"]), *contents["images"], *contents["nurec"]],
            ),
            "lake": _cache_head([*lake["models"], img], [*(m for m in lake["models"] if m["default"]), img]),
        }
        out["heads"] = [
            {
                "side": s,
                "label": CACHE_SIDE_SAY[s],
                **(
                    heads[s]
                    if up[s]
                    else {"kind": "unknown", "word": "Not read"}
                    if homes[s][1].get("unread")
                    # The caption path needs the data-lake side (the Cosmos text check's word lists). The GPU side
                    # is off by default
                    else {"kind": "caution", "word": "Not deployed: captions not checked"}
                    if s == "lake"
                    else {"kind": "inactive", "word": "Not deployed"}
                ),
            }
            for s in out["order"]
        ]
        if out["last"]:
            out["last"]["label"] = CACHE_SIDE_SAY[out["last"]["side"]]
        live = [s for s in out["order"] if up[s]]
        writes = [f"{CACHE_WRITES[s]} in {r if s == 'gpu' else src}" for s in live]
        out["writes"] = ", and to ".join(writes) or None
        out["billed"] = (
            None
            if not live
            else f"Each fill starts a billed CodeBuild build that writes to {out['writes']}."
            if len(live) == 1
            else f"Each fill starts a billed CodeBuild build on each side that it fills: they write to {out['writes']}."
        )
        # --src-region on every fill line while the data-lake side is deployed
        lake_opt = {"src_region": src} if lake_project else {}
        # rows: (say, command, kind fill|deploy|read), in the order to run them. A fill without model keys fills every
        # deployed side (bin/cache_fill.py). A caption image that differs gets its deploy, then its fill: before that
        # deploy, a data-lake fill builds the deployed tag again
        rows, both, gpu_only = [], [], []
        on = "Both sides" if lake_project else "GPU side"
        moved = bool(lake_project and img and img["state"] == "differs")
        listed = all(m["state"] == "cached" for m in lake["models"])
        held = [m["key"] for m in lake["models"] if m["state"] in ("missing", "stale")]
        lake_line = None
        if lake_project and (held or moved or (img and img["state"] in ("missing", "stale"))):
            # Data-lake keys select only that side. Its FILL=all fills the word lists and the caption image at the
            # deployed tag
            keys = held or [m["key"] for m in lake["models"] if m["default"]]
            lake_line = (
                "Then fill the data-lake side: its word lists are cached and skipped, so the build makes only the "
                "caption image at that tag"
                if moved and listed
                else "Then fill the data-lake side: the word lists of the Cosmos text check and the caption image at "
                "that tag"
                if moved
                else "Data-lake side only: the word lists of the Cosmos text check and the caption image",
                hints.cmd("cache fill", models=",".join(keys), region=r, src_region=src),
                "fill",
            )
        if moved:
            rows.append(
                (
                    f"Data-lake side: deploy PhysicalAiAutoIngest first. It moves the caption job to the checkout's tag "
                    f"{img['pinned']}; until the fill below ends, caption jobs store nothing",
                    hints.cmd(["infra", "deploy", "PhysicalAiAutoIngest"], region=src),
                    "deploy",
                )
            )
        if project:
            lack = [m["key"] for m in contents["models"] if m["state"] in ("missing", "stale")]
            every = [*contents["models"], *(lake["models"] if lake_project else [])]

            def about(ms: list[dict]) -> str:
                """(about N GB) of these models from approx_gb, with a count of the ones not measured."""
                gb, unmeasured = sum(m["approx_gb"] or 0 for m in ms), sum(m["approx_gb"] is None for m in ms)
                return f"(about {gb:g} GB{f', {unmeasured} not measured' if unmeasured else ''})"

            # A whole fill also starts the Curator, NuRec and scenario builds whose repository exists and whose image
            # ECR lacks. They bill apart, so the line says so (bin/cache_fill.py)
            def builds(xs: list[dict], word: str) -> list[str]:
                ok = xs and not any(i.get("no_repo") for i in xs) and any(i["state"] != "cached" for i in xs)
                return [word] if ok else []

            own = [
                *builds(contents["curator"], "the Curator image"),
                *builds(contents.get("nurec") or [], "the NuRec images"),
                *builds(contents.get("scenario") or [], "the scenario preview image"),
            ]
            own_and = " and ".join([", ".join(own[:-1]), own[-1]] if len(own) > 1 else own)
            own_say = f", and in builds of their own {own_and}" if own else ""
            defaults = [m for m in contents["models"] if m["default"]]
            wanted = [x for x in (*defaults, *contents["images"]) if x["state"] in ("missing", "stale")]
            default = hints.cmd("cache fill", region=r, **lake_opt)
            if moved and wanted:
                # The GPU side needs entries too: one fill of both sides after the deploy (fills run one at a time)
                n, word = len(wanted), "missing or stale" if any(x["state"] == "stale" for x in wanted) else "missing"
                lists = "" if listed else ", the word lists of the Cosmos text check"
                rows.append(
                    (
                        f"Then fill both sides: the GPU side's {n} {word} {'entry' if n == 1 else 'entries'}{lists} and "
                        "the caption image at that tag",
                        default,
                        "fill",
                    )
                )
                lake_line = None
            elif not moved:
                # size: the default models of each side that it fills
                lists = ", the word lists" if lake_project else ""
                took = about([m for m in every if m["default"]])
                rows.append((f"{on}: the default models {took}{lists} and the images{own_say}", default, "fill"))
            if lack:
                gpu_only.append(
                    (
                        "GPU side: the models without their pinned revision",
                        hints.cmd("cache fill", models=",".join(lack), fill="models", region=r),
                        "fill",
                    )
                )
            if any(i["state"] in ("missing", "stale") for i in contents["images"]):
                both.append(
                    (
                        f"{on}: the images only, without the Curator, NuRec and scenario images",
                        hints.cmd("cache fill", fill="image", region=r, **lake_opt),
                        "fill",
                    )
                )
            # Without its repository the fill stops: the errors say to deploy PhysicalAiAutoBase
            if any(i["state"] in ("missing", "stale") and not i.get("no_repo") for i in contents["curator"]):
                gpu_only.append(
                    (
                        f"GPU side: the Curator image only, a build of about {CURATOR_GB} GB",
                        hints.cmd("cache fill", fill="curator", region=r),
                        "fill",
                    )
                )
            # One NuRec build makes both images: it starts only while both repositories exist
            nurec = contents.get("nurec") or []
            if (
                nurec
                and not any(i.get("no_repo") for i in nurec)
                and any(i["state"] in ("missing", "stale") for i in nurec)
            ):
                gpu_only.append(
                    (
                        "GPU side: the NuRec images only, built from NuRec's source",
                        hints.cmd("cache fill", fill="nurec", region=r),
                        "fill",
                    )
                )
            # Without PhysicalAiAutoScenario the scenario fill stops too
            if any(i["state"] in ("missing", "stale") and not i.get("no_repo") for i in contents.get("scenario") or []):
                gpu_only.append(
                    (
                        "GPU side: the scenario preview image only",
                        hints.cmd("cache fill", fill="scenario", region=r),
                        "fill",
                    )
                )
            both.append(
                (
                    f"{on}: every model of the manifest {about(every)} and the images{own_say}",
                    hints.cmd("cache fill", models="all", region=r, **lake_opt),
                    "fill",
                )
            )
        # A deploy's fill comes right after it, else the data-lake line comes after both sides' lines
        tail = [lake_line, *both] if moved else [*both, lake_line]
        rows += [x for x in tail if x] + gpu_only
        lake_all = [*lake["models"], *([img] if img else [])]
        fills = any(k == "fill" for _, _, k in rows)
        out["nothing"] = (
            "Nothing to fill: every data-lake entry is cached."
            if lake_project and not fills and all(x["state"] == "cached" for x in lake_all)
            else None
        )
        if out["build"]:
            rows.append(
                (
                    "This build's state (read-only)",
                    hints.cmd(
                        "cache status",
                        build=out["build"]["id"],
                        region=r,
                        **({"src_region": src} if side == "lake" else {}),
                    ),
                    "read",
                )
            )
        out["commands"] = [{"say": s, "cmd": as_profile(c, prof), "kind": k} for s, c, k in rows]
        return out

    def lineage_build(self, req: dict) -> dict:
        """lineage build (bin/lineage.sh: one billed runner) after a passing dry run, which checks the permissions
        only. Never while a runner runs (the script checks too). The script, not this page, starts the instance."""
        if not self.operate:
            raise Forbidden(f"read-only: start {hints.cmd('ui', operate=True)} to build the lineage graph")
        if not isinstance(req.get("dry_run"), bool):
            raise BadKey("dry_run must be true or false")
        if not self.contract("lineage", "table-bucket-arn", where="lake"):
            raise Forbidden(
                f"PhysicalAiAutoLineage is not deployed ({hints.cmd(['infra', 'deploy', 'PhysicalAiAutoLineage'])} "
                "--allow-standing-cost)"
            )
        if not req["dry_run"] and self._lineage_runners():
            raise Forbidden("a lineage runner is still building the graph: one at a time")
        return self._start(
            ["bin/lineage.sh"],
            {},
            self.aws.env.lake(),
            hints.cmd("lineage build"),
            req["dry_run"],
            {"lineage": True},
            "a lineage build",
        )

    def cache_fill(self, req: dict) -> dict:
        """cache fill (bin/cache-fill.sh run: a billed CodeBuild build) after a passing dry run of the same input,
        which prints the start-build request only. Never while a build runs. The script, not this page, calls
        start-build."""
        if not self.operate:
            raise Forbidden(f"read-only: start {hints.cmd('ui', operate=True)} to fill the cache")
        if not isinstance(req, dict) or not set(req) <= CACHE_FILL_KEYS or not isinstance(req.get("dry_run"), bool):
            raise BadKey(
                'body must be {"models": …, "fill": …, "force": true|false, "dry_run": true|false} and nothing else'
            )
        env, keys = cache.fill_env(req.get("models", "default"), req.get("fill", "all"), req.get("force", False))
        if not req["dry_run"]:  # one fill at a time, on both sides
            for side, spec in cache.SIDES.items():
                project = self.fill_project(side)
                ids = self.recent_builds(project, spec["where"])[:1] if project else []
                if ids and (self._builds(project, ids, spec["where"]) or [{}])[0].get("status") == "IN_PROGRESS":
                    raise Forbidden(f"build {ids[0]} is still running: one fill at a time")
        # an image-only fill takes no --models
        models = env["FILL"] in ("all", "models")
        what = " ".join(
            [
                *([f"--models {env['MODELS']}"] if models else []),
                f"--fill {env['FILL']}",
                *(["--force"] if models and env["FORCE"] == "1" else []),
            ]
        )
        return self._start(
            ["bin/cache-fill.sh", "run"],
            env,
            self.aws.env,
            hints.cmd("cache fill"),
            req["dry_run"],
            {"cache_fill": True, "models": keys, "what": what},
            "a cache fill",
        )

"""The shared cache fill of the GPU and data-lake sides: their CodeBuild projects, a fill's checked env, and their
builds (read-only) (cache-fill D8)."""

from __future__ import annotations

import functools
import re
import urllib.parse

from pipeline_cli.core import hints, repo
from pipeline_cli.core.errors import BadKey, NotDeployed, NotFound
from pipeline_cli.lib.store import KEEP, console, iso

# bin/cache-fill.sh FILL. all with the default or all models also starts the GPU side's image builds when ECR lacks
# their images
FILLS = ("all", "models", "image", "curator", "nurec", "scenario")
BUILD_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,149}:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
MODELS = re.compile(r"[a-z0-9_,]{1,1024}")
RECENT_BUILDS = 10
# CodeBuild's deepLink is a link only in this shape
DEEP_LINK = re.compile(
    r"https://(?:[a-z0-9-]+\.)?console\.aws\.amazon\.com/cloudwatch/home\?region=[a-z0-9-]+#"
    r"[^\s\"'<>]{1,1500}"
)
# component: the contract key /pai-auto/<component>/project-name. bin/cache_fill.py has the same table
# (tests/test_cache_cli_sides.py)
SIDES = {
    "gpu": {
        "component": "cache-fill",
        "where": "gpu",
        "stack": "PhysicalAiAutoCacheFill",
        "setting": "[tools.cache-fill] enabled = true in pai.toml",
    },
    "lake": {
        "component": "lake-cache-fill",
        "where": "lake",
        "stack": "PhysicalAiAutoLakeCacheFill",
        "setting": "[stages.captions] enabled (the default) or the HyperPod captions ([stages.hyperpod] lake or "
        "lake_bucket), and [tools.lake-cache-fill] enabled = true (the default)",
        "hint": "a data lake in another region: --src-region / SRC_REGION",
    },
}


@functools.cache
def manifest() -> dict:
    """The shared cache's entries (pins/cache.json): the GPU list and, under "lake", the data-lake list."""
    pins = repo.load("stacks/pins.py")
    return {**pins.cache_manifest(), "lake": pins.lake_manifest()}


def fill_env(models: str = "default", fill: str = "all", force: bool = False) -> tuple[dict[str, str], list[str]]:
    """bin/cache-fill.sh run's env and the model keys it fills (GPU first), checked by the script's rules before any
    AWS call. The values go in the env, never as shell words. BadKey for a value the script would refuse."""
    if not isinstance(fill, str) or fill not in FILLS:
        raise BadKey("fill must be " + "|".join(FILLS))
    if not isinstance(force, bool):
        raise BadKey("force must be true or false")
    if not isinstance(models, str) or not MODELS.fullmatch(models):
        raise BadKey("models must be default, all or model keys (pins/cache.json)")
    env = {"MODELS": models, "FILL": fill, "FORCE": "1" if force else "0"}
    m = manifest()
    if fill == "curator":  # as bin/cache-fill.sh: the curator_images entries are checked, not model keys
        cd = repo.load("scripts/curator_dockerfile.py")
        try:
            cd.entries(m)
        except cd.Refused as e:
            raise BadKey(f"pins/cache.json: {e}") from None
        return env, []
    if fill in ("nurec", "scenario"):  # images only: no model keys
        return env, []
    known = {**m["models"], **m["lake"]["models"]}
    defaults = [*m["default_models"], *m["lake"]["default_models"]]
    keys = list(known) if models == "all" else defaults if models == "default" else models.split(",")
    bad = [k for k in keys if k not in known]
    if bad:
        raise BadKey(f"unknown model key(s) {bad}; known: {', '.join(sorted(known))}")
    return env, keys


class Builds:
    """The cache fill's CodeBuild builds of both sides, for the Reader."""

    def recent_builds(self, project: str, where: str = "gpu") -> list[str]:
        """The newest build IDs, newest first (kept 5 s)."""
        return self.cache.get(
            ("build-ids", project),
            5,
            lambda: (
                self.aws.client("codebuild", where)
                .list_builds_for_project(projectName=project, sortOrder="DESCENDING")
                .get("ids", [])[:RECENT_BUILDS]
            ),
        )

    def builds(self, project: str, ids: list[str], where: str = "gpu") -> list[dict]:
        """BatchGetBuilds in the order of ids, without the logs. Builds that all ended are kept for good, else 5 s."""

        def fetch():
            return self.aws.client("codebuild", where).batch_get_builds(ids=ids).get("builds", [])

        r = self.aws.region_of(where)
        out = []
        ended = lambda v: KEEP if v and all(b.get("buildComplete") for b in v) else 5  # noqa: E731
        for b in sorted(
            self.cache.get(("builds", tuple(ids)), ended, fetch),
            key=lambda b: ids.index(b["id"]) if b.get("id") in ids else len(ids),
        ):
            env = {
                v.get("name"): v.get("value")
                for v in (b.get("environment") or {}).get("environmentVariables") or []
                if v.get("name") in ("MODELS", "FILL", "FORCE") and v.get("type", "PLAINTEXT") == "PLAINTEXT"
            }
            deep = str((b.get("logs") or {}).get("deepLink") or "")
            out.append(
                {
                    "id": b["id"],
                    "number": b.get("buildNumber"),
                    "status": b.get("buildStatus"),
                    "phase": str(b.get("currentPhase") or "").replace("_", " ").capitalize() or None,
                    "start": iso(b.get("startTime")),
                    "end": iso(b.get("endTime")),
                    "params": env,
                    "build_url": console(
                        r,
                        f"codesuite/codebuild/projects/{project}/build/"
                        f"{urllib.parse.quote(b['id'], safe='')}/?region={r}",
                    ),
                    "logs_url": deep if DEEP_LINK.fullmatch(deep) else None,
                }
            )
        return out

    def fill_project(self, side: str) -> str | None:
        """The CodeBuild project of a side, from its region's contract. None while its stack is not there."""
        spec = SIDES[side]
        return self.contract(spec["component"], "project-name", spec["where"])

    def not_deployed(self, side: str) -> dict:
        spec = SIDES[side]
        region = self.aws.region_of(spec["where"])
        return {
            "deployed": False,
            "stack": spec["stack"],
            "region": region,
            "setting": spec["setting"],
            "deploy": hints.cmd(f"infra deploy {spec['stack']}", region=region),
            **({"hint": spec["hint"]} if "hint" in spec else {}),
        }

    def build_side(self, build_id: str) -> str:
        """The side whose project the build ID names. BadKey for any other ID."""
        if not isinstance(build_id, str) or not BUILD_ID.fullmatch(build_id):
            raise BadKey(f"{str(build_id)[:160]!r} is not a CodeBuild build ID (<project>:<uuid>)")
        project, names = build_id.partition(":")[0], []
        for side in SIDES:
            name = self.fill_project(side)
            if name == project:
                return side
            names += [name] if name else []
        raise BadKey(f"build: the ID of a {' or '.join(names) or 'cache fill'} build (<project>:<uuid>)")

    def build(self, build_id: str | None = None, side: str = "gpu") -> dict | None:
        """The latest build of a side, or build_id, or None. NotDeployed without the side's stack, NotFound without the
        build."""
        if build_id is not None:
            side = self.build_side(build_id)
        if side not in SIDES:
            raise BadKey(f"side must be {' or '.join(SIDES)}")
        spec = SIDES[side]
        project = self.fill_project(side)
        if not project:
            hint = f"; {spec['hint']}" if "hint" in spec else ""
            raise NotDeployed(spec["stack"], self.aws.region_of(spec["where"]), f": {spec['setting']}{hint}")
        ids = [build_id] if build_id else self.recent_builds(project, spec["where"])[:1]
        if not ids:
            return None
        found = self.builds(project, ids, spec["where"])
        if not found:
            raise NotFound(f"no build {ids[0]}")
        return found[0]

    def fill_status(self) -> dict:
        """The latest build of each side, None, or not_deployed()."""
        out = {}
        for side in SIDES:
            try:
                out[side] = self.build(side=side)
            except NotDeployed:
                out[side] = self.not_deployed(side)
        return out

"""`pai pins`, with no AWS and no network (docs/design/pins.md D6, D8)."""

import functools
import io
import json
import re
import shutil
import socket

import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber
from click.testing import CliRunner
from test_flywheel import GOOD, spec_file

from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from pipeline_cli.core import contract, env, hints, repo
from pipeline_cli.lib import pins as lib
from stacks import pins

# The load block every runner starts with, and the guard of a helper it sources
LOAD = (
    'PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet '
    '&& [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] && { set -a; . "$PINS_ENV"; set +a; } || exit 1\n'
)
GUARD = ': "${PIN_UV_VERSION:?pins.env not loaded (the runner loads it before sourcing helper.sh)}"\n'
BROKEN = GOOD + "  - name: a\n   role: [unclosed\n"  # a Flywheel Spec that does not parse


def _pins(*args):
    return CliRunner().invoke(cli.root, ["pins", *args])


@pytest.fixture
def no_network(monkeypatch, no_aws):
    def refuse(*_a, **_k):
        raise AssertionError("a pins command opened a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def test_the_offline_commands_read_pins_and_reach_nothing(no_network, monkeypatch):
    rows = json.loads(_pins("list", "--json").stdout)
    assert [r["name"] for r in rows] == [r.name for r in pins.records()]
    assert {r["kind"] for r in json.loads(_pins("list", "--kind", "hf", "--json").stdout)} == {"hf"}
    assert _pins("env").stdout == pins.env_file()

    shown = _pins("show", "pin_alpasim_ref")
    assert shown.exit_code == 0, shown.output
    for want in (
        pins.value("ALPASIM_REF"),
        "pins/pins.toml:",
        "PIN_ALPASIM_REF",
        "pins/cache.json:",
        "infra deploy PhysicalAiAutoBase",
        "desktop refresh",
        "cache fill",
        "upgrade (git)",
        "pins check",
    ):
        assert want in shown.stdout, want
    repo_url = next(r.meta["repo"] for r in pins.records() if r.name == "ALPASIM_REF")
    assert json.loads(_pins("show", "ALPASIM_REF", "--json").stdout)["upstream"] == repo_url
    image = json.loads(_pins("show", "PYTHON_312_SLIM", "--json").stdout)  # a constant the stacks read
    assert "stacks/ingest_stack.py" in [u["path"] for u in image["used_by"]]
    assert image["deploy"]["stacks"][:2] == ["PhysicalAiAutoBase", "PhysicalAiAutoIngest"]
    assert json.loads(_pins("show", "ingest-qc", "--json").stdout)["name"] == "INGEST_QC_PIP"  # a pip set's directory
    missing = _pins("show", "NO_SUCH_PIN")
    assert missing.exit_code == 1 and "no pin 'NO_SUCH_PIN'" in missing.output

    monkeypatch.setattr(lib, "check", lambda: ["scripts/x.sh:1: a finding"])
    found = _pins("check")
    assert (found.exit_code, found.stdout) == (1, "scripts/x.sh:1: a finding\n")


def test_a_ci_pin_is_a_record_outside_pins_env_and_needs_no_deploy(no_network, tmp_path):
    """pins/ci.toml: a change leaves PIN_SOURCE_SHA256 as it is, so no deployed copy goes stale."""
    ci = {r.name: r for r in pins.records() if r.meta.get("scope") == "ci"}
    assert {"GITLEAKS_VERSION", "GITLEAKS_SHA256"} <= set(ci), ci
    assert not set(pins.ci_env()) & set(pins.env())
    root = tmp_path / "repo"
    shutil.copytree(repo.ROOT / "pins", root / "pins")
    (root / "stacks").mkdir()
    shutil.copy(repo.ROOT / "stacks/pins.py", root / "stacks/pins.py")
    ci_toml = root / "pins/ci.toml"
    ci_toml.write_text(ci_toml.read_text().replace(f'"{pins.value("GITLEAKS_VERSION")}"', '"99.0.0"'))
    moved = lib.loader(root)
    assert moved.value("GITLEAKS_VERSION") == "99.0.0" and moved.env_file() == pins.env_file()
    shown = json.loads(_pins("show", "GITLEAKS_SHA256", "--json").stdout)
    assert (shown["pin"], shown["deploy"]["stacks"], shown["deploy"]["command"]) == (None, [], None)
    assert ".github/workflows/secrets.yml" in [u["path"] for u in shown["used_by"]]


def test_a_comment_only_change_of_pins_keeps_a_deployed_copy_the_same(no_network, tmp_path):
    """PIN_SOURCE_SHA256 stays, so no launch stops. A content change, or a Dockerfile parser directive, makes the copy
    stale."""
    root = tmp_path / "repo"
    shutil.copytree(repo.ROOT / "pins", root / "pins")
    (root / "stacks").mkdir()
    shutil.copy(repo.ROOT / "stacks/pins.py", root / "stacks/pins.py")
    p = root / "pins"
    toml = p / "pins.toml"
    toml.write_text("# a note added at the top\n" + toml.read_text())
    cache = p / "cache.json"
    data = json.loads(cache.read_text())
    data["_comment"] = "a reworded note"
    cache.write_text(json.dumps(data, indent=2) + "\n")
    req = sorted(p.glob("pip/*/requirements.txt"))[0]
    req.write_text("# a note added at the top\n" + req.read_text())
    docker = p / "images/ngc/Dockerfile"
    docker.write_text("# a note added at the top\n" + docker.read_text())
    moved = lib.loader(root)
    assert moved.source_sha256() == pins.source_sha256()
    assert moved.stale("code/scripts/pins.env", pins.env_file()) == ("same", [])
    changes = (
        (req, lambda t: "a-new-package==1.0\n" + t),
        (docker, lambda t: "# syntax=docker/dockerfile:1\n" + t),
        (toml, lambda t: t + '\n[test_extra]\nA_NEW_PIN = "1"\n'),
        (cache, lambda t: json.dumps({**json.loads(t), "a_new_key": 1}, indent=2) + "\n"),
    )
    for f, change in changes:
        before = f.read_text()
        f.write_text(change(before))
        if f.suffix in (".toml", ".json"):  # its values, not its bytes, move the sha256
            assert moved._content(f.name, f.read_bytes()).startswith(b"{"), f.name
        assert moved.source_sha256() != pins.source_sha256(), f.name
        assert moved.stale("code/scripts/pins.env", pins.env_file()) == ("uses", []), f.name
        f.write_text(before)
    # a comment line that a backslash continues is content
    assert moved._content("requirements.txt", b"a==1 \\\n# b\n") != moved._content("requirements.txt", b"a==1 \\\n")
    # a # line in a heredoc body is content, also when << starts a continued line
    heredoc = b"RUN \\\n<<EOF\n#!/bin/sh\nEOF\n"
    assert moved._content("Dockerfile", heredoc) == heredoc


def test_a_release_index_is_one_pin_and_a_broken_one_does_not_load(no_network, tmp_path):
    """pins/datasets/argoverse2.json: a reworded note moves neither sha256, one changed entry moves both."""
    root = tmp_path / "repo"
    shutil.copytree(repo.ROOT / "pins", root / "pins")
    (root / "stacks").mkdir()
    shutil.copy(repo.ROOT / "stacks/pins.py", root / "stacks/pins.py")
    path = root / "pins/datasets/argoverse2.json"
    doc = json.loads(path.read_text())
    pin = pins.value("ARGOVERSE2_INDEX_SHA256")
    path.write_text(json.dumps({**doc, "_comment": "a reworded note"}, indent=1))
    moved = lib.loader(root)
    assert (moved.source_sha256(), moved.value("ARGOVERSE2_INDEX_SHA256")) == (pins.source_sha256(), pin)
    log = sorted(doc["scenes"])[0]
    changed = {**doc["scenes"], log: {**doc["scenes"][log], "manifest_sha256": "0" * 64}}
    path.write_text(json.dumps({**doc, "scenes": changed}))
    moved = lib.loader(root)
    assert moved.source_sha256() != pins.source_sha256() and moved.value("ARGOVERSE2_INDEX_SHA256") != pin
    no_sha = json.dumps({**doc, "scenes": {**doc["scenes"], log: {"split": "val"}}})
    for broken in (no_sha, "5", "[{}]", '{"scenes": [1]}'):
        path.write_text(broken)
        assert lib.check(root)[0].startswith("pins/ does not load: pins/datasets/argoverse2.json"), broken[:40]


# --- check, in a copy of the checkout -----------------------------------------------------------------------------
def _dependabot(root, leave_out: str = "") -> None:
    by: dict[str, list[str]] = {}
    for d, eco in lib.dependabot_dirs(root).items():
        if d != leave_out:
            by.setdefault(eco, []).append(d)
    for eco, paths in lib.ROOT_READS.items():  # the copy's requirements*.txt, pyproject.toml
        if any((root / p).exists() for p in paths):
            by.setdefault(eco, []).append("/")
    lines = ["version: 2", "updates:"]
    for eco, dirs in by.items():
        lines += [
            f'  - package-ecosystem: "{eco}"',
            "    directories:",
            *(f'      - "{d}"' for d in dirs),
            "    schedule:",
            '      interval: "weekly"',
        ]
    (root / ".github").mkdir(exist_ok=True)
    (root / ".github/dependabot.yml").write_text("\n".join(lines) + "\n")


def test_check_finds_a_value_outside_pins_an_undefined_pin_a_late_load_and_a_missing_block(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(repo.ROOT / "pins", root / "pins")
    (root / "stacks").mkdir(parents=True)
    shutil.copy(repo.ROOT / "stacks/pins.py", root / "stacks/pins.py")
    for f in lib.ROOT_FILES:
        shutil.copy(repo.ROOT / f, root / f)
    scripts = root / "scripts"
    scripts.mkdir()
    (scripts / "run_ok.sh").write_text("#!/bin/bash\n" + LOAD + 'ALPASIM_REF="${ALPASIM_REF:-$PIN_ALPASIM_REF}"\n')
    (scripts / "helper.sh").write_text("# shellcheck shell=bash\n" + GUARD + 'echo "$PIN_UV_VERSION"\n')
    (root / "docs").mkdir()
    (root / "docs/notes.md").write_text(f"pinned at {pins.value('ALPASIM_REF')}\n")  # docs are allowed
    _dependabot(root)
    assert lib.check(root) == []

    ref, hub, boto3 = pins.value("ALPASIM_REF"), pins.value("HF_HUB_VERSION"), pins.value("BOTO3")
    index = json.loads(pins.DATASET_INDEXES["argoverse2.json"]())["scenes"]
    log = sorted(index)[0]  # a scene's manifest sha256 is a pin of its own
    (scripts / "run_a.sh").write_text(
        f'#!/bin/bash\nALPASIM_REF="${{ALPASIM_REF:-{ref}}}"\n'
        f'HF_HUB_VERSION="${{HF_HUB_VERSION:-{hub}}}"\npip install {boto3}\n'
        f"echo {index[log]['manifest_sha256']}\n"
    )
    (scripts / "run_b.sh").write_text("#!/bin/bash\n" + LOAD + 'echo "$PIN_NOT_A_PIN"\n')
    (scripts / "run_c.sh").write_text('#!/bin/bash\necho "$PIN_UV_VERSION"\n')
    _dependabot(root, leave_out="/pins/npm")
    (root / ".pre-commit-config.yaml").write_text("repos: []\n")  # after the blocks: no pre-commit block reads it
    found = lib.check(root)
    want = [
        "scripts/run_a.sh:2: ",
        "scripts/run_a.sh:3: HF_HUB_VERSION=",
        f"scripts/run_a.sh:4: {boto3}",
        f"scripts/run_a.sh:5: {index[log]['manifest_sha256'][:12]}… is pins/ datasets/argoverse2.json {log}",
        "scripts/run_b.sh:3: PIN_NOT_A_PIN is not a pin",
        "scripts/run_c.sh:2: PIN_UV_VERSION is used before",
        ".github/dependabot.yml: /pins/npm is in 0 blocks",
        ".github/dependabot.yml: / is in no pre-commit block",
    ]
    assert len(found) == len(want) and all(any(f.startswith(w) for f in found) for w in want), found

    with (root / "pins/images/public/Dockerfile").open("a") as f:
        f.write("FROM python:3.12\n")  # no digest: the loader refuses it
    [bad] = lib.check(root)
    assert bad.startswith("pins/ does not load: pins/images/public/Dockerfile:"), bad


# --- deployed: which copies are stale in a pin their readers use, with a stubbed session -------------------------
# The desktop's sim-auto-drive pins: no launch, caption or embed job reads them. AlpaSim reads SIM_AUTO_HF_REV
FLASHDREAMS = sorted(
    "PIN_" + n
    for n in (
        "FLASHDREAMS_REF",
        "TAEHV_REF",
        "TAEHV_SHA256",
        "OMNI_DREAMS_SCENES_REV",
        "SIM_AUTO_SCENE_RESIDENTIAL_SHA256",
        "SIM_AUTO_SCENE_RAIN_SHA256",
        "SIM_AUTO_SCENE_SNOW_SHA256",
    )
)


def _moved(*names: str) -> str:
    """The checkout's pins.env with these PIN_ names at another value, under another PIN_SOURCE_SHA256."""
    text = pins.env_file().replace(pins.source_sha256(), "0" * 64)
    for n in names:
        text, count = re.subn(rf"^{n}='[^']*'$", f"{n}='moved'", text, flags=re.M)
        assert count == 1, n
    return text


def test_a_deployed_copy_is_stale_only_in_the_pins_its_readers_use(monkeypatch):
    """A copy's readers are the files its stack ships with it. Another PIN_SOURCE_SHA256, or none, is stale."""
    for key in pins.COPIES:
        assert pins.stale(key, _moved(*FLASHDREAMS)) == ("unused", FLASHDREAMS), key
    assert pins.stale("code/scripts/pins.env", _moved(*FLASHDREAMS), True) == ("uses", FLASHDREAMS)
    # the pins of the files that Base writes beside its pins.env (stacks/pins.py GENERATED) are its readers' too
    assert {"PIN_CVAT_SERVER", "PIN_CURATOR_COMMIT", "PIN_EMBED_MODEL_REVISION"} <= pins.uses(
        "code/scripts/pins.env", True
    )
    assert pins.stale("pipeline/search/pins.env", _moved("PIN_EMBED_MODEL_REVISION", *FLASHDREAMS)) == (
        "uses",
        ["PIN_EMBED_MODEL_REVISION"],
    )
    # the dataset import reads its adapter pins without PIN_
    dataset = ["PIN_ARGOVERSE2_INDEX_SHA256", "PIN_BOREAS_AS_OF", "PIN_NCORE_NUSCENES_REF", "PIN_PAI_HF_DATASET_REV"]
    assert pins.stale("pipeline/ingest/pins.env", _moved(*dataset)) == ("uses", dataset)
    # a changed release index moves only its pin: no other copy's readers use it
    index = ["PIN_ARGOVERSE2_INDEX_SHA256"]
    assert pins.stale("code/scripts/pins.env", _moved(*index)) == ("unused", index)
    assert pins.stale("pipeline/search/pins.env", _moved()) == ("uses", [])
    assert pins.stale("code/scripts/pins.env", pins.env_file()) == ("same", [])
    assert pins.stale("code/scripts/pins.env", re.sub(r"^PIN_SOURCE_SHA256=.*$", "", pins.env_file(), flags=re.M)) == (
        "missing",
        [],
    )
    # an older generated file beside the copy keeps it stale
    renders = {f: pins.GENERATED[f]() for f in pins.BESIDE["code/scripts/pins.env"]}
    assert pins.stale("code/scripts/pins.env", _moved(*FLASHDREAMS), beside=renders.get) == ("unused", FLASHDREAMS)
    older = {**renders, "cache_manifest.json": "{}\n"}
    assert pins.stale("code/scripts/pins.env", _moved(*FLASHDREAMS), beside=older.get) == (
        "uses",
        ["cache_manifest.json"],
    )
    # an older or missing lake_cache_manifest.json (a build file of the caption image that no pin shows) is stale
    lake = {f: pins.LAKE_GENERATED[f]() for f in pins.BESIDE["pipeline/ingest/pins.env"]}
    assert pins.stale("pipeline/ingest/pins.env", _moved(*FLASHDREAMS), beside=lake.get) == ("unused", FLASHDREAMS)
    tag = pins.caption_image()["tag"]
    older = {**lake, "lake_cache_manifest.json": lake["lake_cache_manifest.json"].replace(tag, "0" * 12)}
    assert pins.stale("pipeline/ingest/pins.env", _moved(*FLASHDREAMS), beside=older.get) == (
        "uses",
        ["lake_cache_manifest.json"],
    )
    assert pins.stale("pipeline/ingest/pins.env", _moved(*FLASHDREAMS), beside={}.get) == (
        "uses",
        list(pins.BESIDE["pipeline/ingest/pins.env"]),
    )
    mod = lib.loader()
    for f in ("files", "_text"):  # one scan for all the shows
        monkeypatch.setattr(lib, f, functools.cache(getattr(lib, f)))
    others = set().union(*(pins.uses(k, True) for k, (stack, _) in pins.COPIES.items() if stack != lib.CARRIER))
    for name in sorted(others):
        dep = lib.show(mod, lib.find(mod, name))["deploy"]
        assert set(dep["copies"]) <= set(dep["stacks"]), (name, dep["copies"], dep["stacks"])
    # the lake section of pins/cache.json reaches PhysicalAiAutoIngest, the GPU list only PhysicalAiAutoBase
    assert lib.show(mod, lib.find(mod, "BUILDKIT_IMAGE"))["deploy"]["stacks"] == [lib.CARRIER, "PhysicalAiAutoIngest"]
    assert lib.show(mod, lib.find(mod, "A15_REV"))["deploy"]["stacks"] == [lib.CARRIER]
    # a model of both lists refills both sides and moves the tar key that three stacks' grants name
    dep = lib.show(mod, lib.find(mod, "GUARDRAIL1_REV"))["deploy"]
    grants = {"PhysicalAiAutoIngest", "PhysicalAiAutoLakeCacheFill", "PhysicalAiAutoHyperPod"}
    assert grants <= set(dep["stacks"]), dep["stacks"]
    assert dep["cache"] == (
        f"{repo.cli_name()} cache fill --models cosmos_guardrail1,cosmos_guardrail1_lists --src-region <data-lake-region>"
    )
    assert (
        lib.show(mod, lib.find(mod, "A15_REV"))["deploy"]["cache"]
        == f"{repo.cli_name()} cache fill --models alpamayo1_5"
    )
    # the Curator or NuRec images: one build, no models
    for name, own in (("CURATOR_REF", "curator"), ("NUREC_SRC_REF", "nurec"), ("NUREC_RUN_BASE_DIGEST", "nurec")):
        assert lib.show(mod, lib.find(mod, name))["deploy"]["cache"] == f"{repo.cli_name()} cache fill --fill {own}"
    # PhysicalAiAutoScenario reads the scenario image's tag at synth time. A base shared with the caption image keeps
    # the whole fill
    for name in ("ESMINI_REF", "SCENARIO_LOCK", "SCENARIO_PIP"):
        dep = lib.show(mod, lib.find(mod, name))["deploy"]
        assert dep["cache"] == f"{repo.cli_name()} cache fill --fill scenario", name
        assert "PhysicalAiAutoScenario" in dep["stacks"], name
    dep = lib.show(mod, lib.find(mod, "PYTHON_312_SLIM"))["deploy"]
    assert "PhysicalAiAutoScenario" in dep["stacks"] and "--fill" not in dep["cache"]
    assert "PhysicalAiAutoScenario" not in lib.show(mod, lib.find(mod, "CAPTION_PIP"))["deploy"]["stacks"]


def _body(text: str) -> dict:
    data = text.encode()
    return {"Body": StreamingBody(io.BytesIO(data), len(data))}


def _deployed(monkeypatch, copies: dict):
    """`pins deployed --json`; copies maps each key to its text (None: no object). Returns (exit code, {stack: row})."""
    session = core_aws.session(env.Env("us-east-2", "us-east-1", None))
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: session)
    ranged = {"Range": "bytes=0-1048575"}
    with (
        Stubber(session.client("ssm", "gpu")) as ssm_gpu,
        Stubber(session.client("ssm", "lake")) as ssm_lake,
        Stubber(session.client("s3", "gpu")) as s3_gpu,
        Stubber(session.client("s3", "lake")) as s3_lake,
    ):
        ssm_gpu.add_response(
            "get_parameter", {"Parameter": {"Value": "gpu-bucket"}}, {"Name": contract.name("artifacts", "bucket")}
        )
        ssm_lake.add_response(
            "get_parameter", {"Parameter": {"Value": "lake-bucket"}}, {"Name": contract.name("datalake", "bucket")}
        )
        ssm_lake.add_response(
            "get_parameter",
            {"Parameter": {"Value": "search.example"}},
            {"Name": contract.name("search", "vector-bucket-name")},
        )
        for key, text in copies.items():
            s3, bucket = (s3_gpu, "gpu-bucket") if key.startswith("code/") else (s3_lake, "lake-bucket")
            want = {"Bucket": bucket, "Key": key, **ranged}
            if text is None:
                s3.add_client_error("get_object", "NoSuchKey", http_status_code=404, expected_params=want)
            else:
                s3.add_response("get_object", _body(text), want)
        r = _pins("deployed", "--region", "us-east-2", "--src-region", "us-east-1", "--json")
        for s in (ssm_gpu, ssm_lake, s3_gpu, s3_lake):
            s.assert_no_pending_responses()
    return r.exit_code, {row["stack"]: row for row in json.loads(r.stdout)}


def test_deployed_names_the_stack_of_each_copy_that_differs_in_pins_its_readers_use(no_aws, monkeypatch):
    """The desktop's pins name the desktop refresh, but the launches do not stop. Unused pins need no deploy."""
    renders = {f"code/scripts/{f}": pins.GENERATED[f]() for f in pins.BESIDE["code/scripts/pins.env"]}
    lake = {f"pipeline/ingest/{f}": pins.LAKE_GENERATED[f]() for f in pins.BESIDE["pipeline/ingest/pins.env"]}
    code, rows = _deployed(
        monkeypatch,
        {
            "code/scripts/pins.env": _moved(*FLASHDREAMS),
            **renders,
            "pipeline/ingest/pins.env": _moved("PIN_CAPTION_MODEL_REVISION"),
            "pipeline/search/pins.env": None,
        },
    )
    base, ingest, search = rows["PhysicalAiAutoBase"], rows["PhysicalAiAutoIngest"], rows["PhysicalAiAutoSearch"]
    assert code == 1 and (base["status"], base["differs"], base["launches_stop"]) == (lib.USES, FLASHDREAMS, False)
    assert (base["deploy"], base["desktop"]) == (
        hints.cmd("infra deploy PhysicalAiAutoBase", region="us-east-2"),
        hints.cmd("desktop refresh"),
    )
    assert (ingest["status"], ingest["differs"], ingest["deploy"]) == (
        lib.USES,
        ["PIN_CAPTION_MODEL_REVISION"],
        hints.cmd("infra deploy PhysicalAiAutoIngest", region="us-east-1"),
    )
    assert search["status"].startswith("missing") and search["deploy"] == hints.cmd(
        "infra deploy PhysicalAiAutoSearch", region="us-east-1"
    )  # one region per deploy
    code, rows = _deployed(
        monkeypatch,
        {
            "code/scripts/pins.env": pins.env_file(),
            "pipeline/ingest/pins.env": _moved(*FLASHDREAMS),
            **lake,
            "pipeline/search/pins.env": _moved(*FLASHDREAMS),
        },
    )
    assert code == 0 and rows["PhysicalAiAutoBase"]["status"] == "same", rows
    for stack in ("PhysicalAiAutoIngest", "PhysicalAiAutoSearch"):
        assert (rows[stack]["status"], rows[stack]["differs"], rows[stack]["deploy"]) == (
            lib.UNUSED,
            FLASHDREAMS,
            None,
        ), rows[stack]
    manifest = "pipeline/ingest/lake_cache_manifest.json"
    code, rows = _deployed(
        monkeypatch,
        {
            "code/scripts/pins.env": pins.env_file(),
            "pipeline/ingest/pins.env": _moved(*FLASHDREAMS),
            **lake,
            manifest: lake[manifest].replace(pins.caption_image()["tag"], "0" * 12),
            "pipeline/search/pins.env": _moved(*FLASHDREAMS),
        },
    )
    assert code == 1 and (rows["PhysicalAiAutoIngest"]["status"], rows["PhysicalAiAutoIngest"]["differs"]) == (
        lib.USES,
        ["lake_cache_manifest.json"],
    )
    assert rows["PhysicalAiAutoIngest"]["deploy"] == hints.cmd("infra deploy PhysicalAiAutoIngest", region="us-east-1")


# --- outdated: a fake upstream, and offline ----------------------------------------------------------------------
def test_outdated_compares_with_the_upstream_and_stops_when_offline(no_network, monkeypatch):
    """A pin without a usable answer is not checked. A Hugging Face tree without expand=sha is megabytes."""
    hf = [r for r in pins.records() if r.kind == "hf"]
    first = {r.meta["repo"]: r.value for r in reversed(hf)}
    bad, big, moved = list(dict.fromkeys(r.meta["repo"] for r in hf))[:3]
    first[moved] = "f" * 40  # main has moved past every pin of this repository

    class Hub:
        def open(self, req, timeout):
            repo = req.full_url.split("/", 5)[5].removesuffix("/revision/main?expand=sha")
            if repo == bad:
                return io.BytesIO(b"not json")
            if repo == big or "?expand=sha" not in req.full_url:
                return io.BytesIO(b"0" * (lib.MAX_JSON + 1))
            return io.BytesIO(json.dumps({"sha": first[repo]}).encode())

    # a pin's tag counts only while upstream's tag names its commit
    own = {r.meta["repo"]: {} for r in pins.records() if r.kind == "git"}
    for r in pins.records():
        if r.kind == "git" and r.meta.get("tag"):
            own[r.meta["repo"]][f"refs/tags/{r.meta['tag']}"] = str(r.value)

    def ls_remote(url):
        if "rust-lang" in url:
            raise lib.Offline(f"git ls-remote {url} did not answer in 30 s")
        newer = {} if "alpasim" in url else {"refs/tags/v99.0.0": "e" * 40}
        return {"HEAD": "f" * 40, **own.get(url, {}), **newer}

    monkeypatch.setattr(lib, "_https_opener", Hub)
    monkeypatch.setattr(lib, "_ls_remote", ls_remote)
    monkeypatch.setattr(lib, "_registry_read", lambda value: {"_error": "the images have their own test"})
    rows = {r["name"]: r for r in lib.outdated(lib.loader())}
    esmini = rows["ESMINI_REF"]
    tag = next(r.meta["tag"] for r in pins.records() if r.name == "ESMINI_REF")
    assert (esmini["state"], esmini["status"], esmini["url"], esmini["compare"]) == (
        "release",
        "newer release v99.0.0",
        "https://github.com/esmini/esmini/releases/tag/v99.0.0",
        f"https://github.com/esmini/esmini/compare/{tag}...v99.0.0",
    )
    # the Pins page's columns
    assert (esmini["at"], esmini["step"], esmini["repo"]) == (tag, "major", "https://github.com/esmini/esmini")
    # AlpaGym's AlpaSim commit is on no tag. ALPASIM_REF has a release tag, so a moved HEAD alone is no upgrade
    alpasim_tag = next(r.meta["tag"] for r in pins.records() if r.name == "ALPASIM_REF")
    assert (rows["ALPAGYM_ALPASIM_REF"]["state"], rows["ALPAGYM_ALPASIM_REF"]["status"]) == (
        "head",
        f"HEAD has moved (no release tag at the pin); newest release {alpasim_tag}",
    )
    assert rows["ALPASIM_REF"]["state"] == "current"
    assert rows["CURATOR_REF"]["status"] == "newer release v99.0.0"
    # a held pin (pins.toml hold): no upgrade is asked
    held = rows["FLASHDREAMS_GRPC_REF"]
    assert held["state"] == "current" and held["status"].startswith("held: the last commit with the OmniDreams gRPC")
    assert held["hold"] == "the last commit with the OmniDreams gRPC server"
    assert "HEAD has moved" in held["status"] and rows["FLASHDREAMS_REF"]["state"] == "release"
    assert (rows["UV_VERSION"]["state"], rows["RUST_TOOLCHAIN"]["state"]) == ("release", "not-checked")
    for r in hf:
        want = (
            {"not checked: not JSON"}
            if r.meta["repo"] == bad
            else {"not checked: answer over 1 MiB"}
            if r.meta["repo"] == big
            else {"current" if r.value == first[r.meta["repo"]] else "main has moved"}
        )
        assert rows[r.name]["status"] in want, (r.name, rows[r.name])
    assert _pins("outdated", "--kind", "tool").exit_code == 0

    def offline(url):
        raise lib.Offline(f"{url.split('/')[2]} did not answer (timed out)")

    monkeypatch.setattr(lib, "_get_json", offline)
    r = _pins("outdated", "--kind", "hf")
    assert r.exit_code == 1 and "offline? huggingface.co did not answer" in r.output and "no AWS" in r.output


def test_a_newer_release_names_its_version_step():
    """A 0.y minor step is a major one (semver). A calendar version (a year first, or YY.MM) names no step, but a
    two-digit semver major (NCore's v19.5.1) does."""
    pairs = [("v2.83.0", "v3.0"), ("2.83.0", "2.84.0"), ("2.83", "2.83.1"), ("0.2.0", "0.3.0"), ("v19.5.1", "v20.1.0")]
    pairs += [("v2026.12", "v2027.02"), ("26.10", "26.11"), ("22.04", "24.04.1"), ("1.2", "1.2.0"), (None, "1")]
    assert [lib._step(a, b) for a, b in pairs] == ["major", "minor", "patch", "major", "major", *[None] * 5]
    steps = [
        lib._step(a, b, key=lambda t: lib._tag_key(t)[1])
        for a, b in (("25.10-py3", "25.11-py3"), ("15-alpine", "16-alpine"))
    ]
    assert steps == [None, "major"]  # image tags by their numbers


def test_a_pins_comment_gives_each_pin_its_own_first_sentence():
    """The Upstream table's description. A comment over several pins is the first one's: the others get none."""
    n = lib.notes(lib.loader(), {"A1_REV", "EDGE_LLM_REF", "VIDEO_DEPTH_ANYTHING_REV", "SAM2_REV", "CRADIO_HF_REV"})
    assert (n["A1_REV"]["short"], n["EDGE_LLM_REF"]["short"]) == (
        "The Alpamayo model of --alpamayo-version 1 and --driver alpamayo1",
        "TensorRT Edge-LLM",
    )
    assert n["VIDEO_DEPTH_ANYTHING_REV"]["short"].startswith("The models that the Cosmos code of TRANSFER_REF uses")
    assert (n["SAM2_REV"]["short"], n["SAM2_REV"]["with"]) == (None, "VIDEO_DEPTH_ANYTHING_REV")
    # a pin with no comment of its own gets its group head
    assert n["CRADIO_HF_REV"]["short"] == "The 2 models that the upstream code loads"


def test_outdated_names_a_newer_image_tag_and_a_rebuilt_tag(no_network, monkeypatch):
    """An anonymous pull token, the tag list in pages, a registry that wants a login. Nothing is pulled."""
    images = {
        lib._image(str(r.value))[1]: lib._image(str(r.value))
        for r in pins.records()
        if r.kind == "image" and lib._image(str(r.value))
    }
    redis = next(r for r in pins.records() if r.name == "CVAT_REDIS")
    _, repo_, tag, _digest = lib._image(str(redis.value))
    first, second = f"/v2/{repo_}/tags/list?n=1000", f"/v2/{repo_}/tags/list?n=1000&last=7.4.6-alpine"
    pages = {
        first: ([tag, "7.4.6-alpine", "7.4.7-rc1-alpine"], f'<{second}>; rel="next"'),
        second: (["8.0.1-alpine", "8.0.1"], ""),
    }

    def http(url, headers, method="GET"):
        host, path = url.split("/")[2], "/" + url.split("/", 3)[3]
        if "token" in path or "auth" in path:
            return (401, {}, b"") if host == "nvcr.io" else (200, {}, b'{"token": "t"}')
        assert headers["Authorization"] == "Bearer t" and method in ("GET", "HEAD"), (url, method)
        name = path.split("/v2/", 1)[1].rsplit("/tags/", 1)[0].rsplit("/manifests/", 1)[0]
        if method == "HEAD":
            return 200, {"Docker-Content-Digest": "sha256:" + "a" * 64 if name == repo_ else images[name][3]}, b""
        tags, link = pages[path] if name == repo_ else ([images[name][2]], "")
        return 200, {"Link": link} if link else {}, json.dumps({"tags": tags}).encode()

    monkeypatch.setattr(lib, "_http", http)
    rows = {r["name"]: r for r in lib.outdated(lib.loader(), "image")}
    assert (rows["CVAT_REDIS"]["state"], rows["CVAT_REDIS"]["status"]) == (
        "release",
        f"newer tag 8.0.1-alpine, in its own line 7.4.6-alpine; the tag {tag} names another digest now "
        "(aaaaaaaaaaaa): a rebuild",
    ), rows["CVAT_REDIS"]
    assert rows["CVAT_REDIS"]["url"] == "https://hub.docker.com/_/redis/tags"
    assert rows["HARMONIZER_IMAGE"]["status"] == "not checked: HTTP 401 (a login: read the registry's page)"
    assert rows["PYTHON_312_SLIM"]["status"] == "current"


def test_outdated_takes_a_pins_tag_only_while_upstreams_tag_names_the_commit(no_network, monkeypatch):
    """Else the pin is at no release, so a moved HEAD is reported."""
    rec = next(r for r in pins.records() if r.name == "ALPASIM_REF")
    for at, state in ((rec.value, "current"), ("e" * 40, "head"), (None, "head")):
        refs = {"HEAD": "f" * 40, **({f"refs/tags/{rec.meta['tag']}": at} if at else {})}
        monkeypatch.setattr(lib, "_ls_remote", lambda url, refs=refs: refs if "/NVlabs/alpasim" in url else {})
        rows = {r["name"]: r for r in lib.outdated(lib.loader(), kind="git")}
        assert rows["ALPASIM_REF"]["state"] == state, rows["ALPASIM_REF"]


# --- status: deployed, upstream, recommended and Dependabot in one read ---------------------------------------------
def test_status_recommends_each_newer_release_with_its_gate_and_deploy(no_network, monkeypatch, tmp_path):
    """The deploy plan has no --yes. A moved branch head is listed, not recommended. A pin that another pin decides
    (esmini's fmt gitlink) moves in that pin's entry."""
    (tmp_path / "bad").mkdir()
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": spec_file(tmp_path / "bad", BROKEN)}))
    d = lib.status(core_aws.session(env.Env("us-east-2", "us-east-2", None)), lib.loader(), upstream=False)
    assert d["deployed"]["error"] == "not read: NoCredentialsError" and "not the YAML" in d["spec_error"], d

    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"flywheelSpec": spec_file(tmp_path, GOOD)}))
    stale = {
        "stack": "PhysicalAiAutoIngest",
        "region": "us-east-2",
        "key": "pipeline/ingest/pins.env",
        "status": lib.USES,
        "differs": ["PIN_CAPTION_MODEL_REVISION"],
        "deploy": hints.cmd("infra deploy PhysicalAiAutoIngest"),
    }
    monkeypatch.setattr(lib, "deployed", lambda _aws, _mod: [stale])
    ref = pins.value("ALPASIM_REF")
    ref_tag = next(r.meta["tag"] for r in pins.records() if r.name == "ALPASIM_REF")
    transfer = next(r.meta["repo"] for r in pins.records() if r.name == "TRANSFER_REF")

    fmt = pins.value("ESMINI_FMT_REF")
    esmini_tag = next(r.meta["tag"] for r in pins.records() if r.name == "ESMINI_REF")

    def ls_remote(url):
        if url.endswith("/NVlabs/alpasim.git"):
            return {"HEAD": "f" * 40, f"refs/tags/{ref_tag}": ref, "refs/tags/v9999.1": "e" * 40}
        if url.endswith("/esmini/esmini.git"):
            return {f"refs/tags/{esmini_tag}": pins.value("ESMINI_REF"), "refs/tags/v99.0.0": "e" * 40}
        if url.endswith("/fmtlib/fmt.git"):
            return {"refs/tags/1.0.0": fmt, "refs/tags/99.0.0": "e" * 40}
        if url.endswith("/astral-sh/uv"):  # a tool that the data lake's jobs read too
            return {"refs/tags/99.0.0": "e" * 40}
        return {"HEAD": "f" * 40} if url == transfer else {}

    hub = {r.meta["repo"]: r.value for r in pins.records() if r.kind == "hf"}
    monkeypatch.setattr(lib, "_ls_remote", ls_remote)
    monkeypatch.setattr(lib, "_get_json", lambda url: {"sha": hub[url.split("/", 5)[5].split("/revision/")[0]]})
    monkeypatch.setattr(lib, "_registry_read", lambda value: {"tags": [], "digest": None})  # images: current
    r = _pins("status", "--region", "us-east-2", "--src-region", "us-east-1", "--json")
    d = json.loads(r.stdout)
    assert r.exit_code == 1 and {"deployed", "upstream", "recommended", "dependabot", "security"} <= set(d), r.output
    alpasim = next(x for x in d["recommended"] if x["name"] == "ALPASIM_REF")
    assert (alpasim["release"], alpasim["compare"]) == (
        "v9999.1",
        f"https://github.com/NVlabs/alpasim/compare/{ref_tag}...v9999.1",
    )
    assert re.fullmatch(r"THIRD_PARTY_LICENSES\.md:\d+ names `ALPASIM_REF`: .*", alpasim["licence"]), alpasim
    # the row that names the pin comes before the repository's (rustup's row names RUST_TOOLCHAIN)
    rust = lib._licence("rust-lang/rust", "99.0.0", lib._licence_texts(repo.ROOT), "RUST_TOOLCHAIN")
    assert rust.startswith("THIRD_PARTY_LICENSES.md:") and "`RUST_TOOLCHAIN`" in rust, rust
    gate = alpasim["gate"]
    assert (gate["component"], gate["commands"][0]) == ("simulator", hints.cmd("flywheel candidate create simulator"))
    assert (
        alpasim["deploy"]
        == [
            {
                "region": "us-east-2",
                "stacks": alpasim["stacks"],
                "command": hints.cmd(["infra", "deploy", *alpasim["stacks"]], region="us-east-2"),
            }
        ]
        and "--yes" not in r.stdout
    )
    uv = {p["region"]: p for p in next(x for x in d["recommended"] if x["name"] == "UV_VERSION")["deploy"]}
    assert "PhysicalAiAutoBase" in uv["us-east-2"]["stacks"] and "PhysicalAiAutoIngest" in uv["us-east-1"]["stacks"]
    assert uv["us-east-1"]["command"] == hints.cmd(["infra", "deploy", *uv["us-east-1"]["stacks"]], region="us-east-1")
    assert "TRANSFER_REF" in [x["name"] for x in d["upstream"]["heads"]]
    assert "TRANSFER_REF" not in [x["name"] for x in d["recommended"]]
    esmini = next(x for x in d["recommended"] if x["name"] == "ESMINI_REF")
    assert [w["name"] for w in esmini["with"]] == ["ESMINI_FMT_REF"], esmini
    assert "ESMINI_FMT_REF" not in [x["name"] for x in d["recommended"]]
    assert next(x for x in d["upstream"]["releases"] if x["name"] == "ESMINI_FMT_REF")["follows"] == "ESMINI_REF"

    def untagged(url):  # AlpaSim at an untagged commit, a release out
        return {"HEAD": "f" * 40, "refs/tags/v0.2.0": "e" * 40} if url.endswith("/NVlabs/alpasim.git") else {}

    # a move of ALPASIM_REF to a commit that no release names drops its tag (docs/design/pins.md)
    mod = lib.loader()
    recs = [
        r._replace(meta={k: v for k, v in r.meta.items() if k != "tag"}) if r.name == "ALPASIM_REF" else r
        for r in mod.records()
    ]
    monkeypatch.setattr(mod, "records", lambda: recs)
    monkeypatch.setattr(lib, "_ls_remote", untagged)
    r = _pins("status", "--region", "us-east-2", "--kind", "git")
    head = r.stdout.split("Branch heads moved", 1)[1].split("Recommended", 1)[0]
    assert f"https://github.com/NVlabs/alpasim/compare/{ref}...v0.2.0" in head, r.stdout
    assert "gate first: the component simulator" in head and hints.cmd("pins show ALPASIM_REF") in head, r.stdout

    def offline(url):
        raise lib.Offline(f"git ls-remote {url} did not answer in 30 s")

    monkeypatch.setattr(lib, "_ls_remote", offline)
    r = _pins("status", "--region", "us-east-2", "--kind", "git")
    assert r.exit_code == 1 and isinstance(r.exception, SystemExit), r.output  # the exit code, no traceback
    assert "not checked: offline?" in r.stdout and "PhysicalAiAutoIngest" in r.stdout, r.stdout
    assert "Security" in r.stdout and "tools/vuln_scan.py pins" in r.stdout, r.stdout


def test_status_shows_each_accepted_finding_with_its_end_and_state(tmp_path):
    """The Security part reads .trivyignore.yaml as PyYAML does."""
    import datetime
    import yaml

    real = (repo.ROOT / lib.TRIVYIGNORE).read_text()
    assert lib.accepted_findings(real) == [
        {"id": e["id"], "expired_at": str(e["expired_at"])} for e in yaml.safe_load(real)["vulnerabilities"]
    ]
    (tmp_path / lib.TRIVYIGNORE).write_text(
        "vulnerabilities:\n"
        "  - id: CVE-1-1  # a\n    statement: x\n    expired_at: 2027-01-10\n"
        "  - id: CVE-1-2\n    expired_at: 2026-12-31\n"
        "  - id: CVE-1-3\n    expired_at: 2026-12-01\n"
    )
    rows = lib.security(tmp_path, datetime.date(2027, 1, 1))["accepted"]
    assert [(r["id"], r["state"], r["days_left"]) for r in rows] == [
        ("CVE-1-1", "expires soon", 9),
        ("CVE-1-2", "expired", -1),
        ("CVE-1-3", "expired", -31),
    ]
    assert lib.security(tmp_path / "none")["error"] == ".trivyignore.yaml is missing"


def test_a_silent_git_host_is_one_reason_for_all_its_pins(monkeypatch):
    # so pai ui folds all the pins of that host into one row
    def slow(argv, env, timeout):
        raise lib.runner.TimeoutExpired(argv, timeout)

    monkeypatch.setattr(lib.runner, "capture", slow)
    with pytest.raises(lib.Offline, match=r"^github\.com did not answer \(git ls-remote https://github\.com/a/b, "):
        lib._ls_remote("https://github.com/a/b")

"""scripts/cache_fill.sh SIDE=lake: the word lists and the caption image, offline with stubs."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from helpers import CLI, ROOT, fake_aws_cli, write_exe
from stacks import pins

SCRIPT = ROOT / "scripts/cache_fill.sh"
BUCKET = "lake"
CODE = "pipeline/ingest"
REGION = "us-east-1"
ACCOUNT = "123456789012"
TOKEN = "hf_" + "t" * 34  # token-shaped, built at run time (tests/test_repo_hygiene.py)
LISTS = ("custom", "exact_match", "whitelist", "nltk_data")
MANIFEST = json.loads(pins.LAKE_GENERATED["lake_cache_manifest.json"]())
MODEL = MANIFEST["models"]["cosmos_guardrail1_lists"]
IMAGE = MANIFEST["images"]["caption"]

# fake hf: FAKE_HF_EMPTY leaves a folder empty, FAKE_HF_LINK adds a link. hf download --local-dir also writes a
# metadata folder beside blocklist/
_HF = """echo "hf $*" >> "$CALLS"
d=""
while [ $# -gt 0 ]; do [ "$1" = --local-dir ] && d=$2; shift; done
for v in custom exact_match whitelist nltk_data; do
  mkdir -p "$d/blocklist/$v/sub"
  [ "$v" = "${FAKE_HF_EMPTY:-}" ] || echo word > "$d/blocklist/$v/sub/list.txt"
done
mkdir -p "$d/.cache/huggingface" && echo meta > "$d/.cache/huggingface/x.metadata"
[ -z "${FAKE_HF_LINK:-}" ] || ln -s sub/list.txt "$d/blocklist/custom/link.txt"
"""
# fake docker: a push creates the tag, each call logs any token in its environment
_DOCKER = """echo "docker $* token-env:${HF_TOKEN+HF_TOKEN}${HUGGING_FACE_HUB_TOKEN+HUGGING_FACE_HUB_TOKEN}" >> "$CALLS"
case "$1 ${2:-}" in
  "login "*) cat > /dev/null ;;
  "buildx inspect") exit 1 ;;
  "buildx build")
    t=""; for a; do [ "$prev" = -t ] && t=$a; prev=$a; done
    ls "$a" > "$CALLS.context"
    mkdir -p "$FAKE_S3/_ecr" && touch "$FAKE_S3/_ecr/${t##*:}" ;;
esac
exit 0
"""
# what helpers.FAKE_AWS does not answer, and a 403 head-object of FAKE_403
_AWS = """case "$*" in
  "sts get-caller-identity"*) echo "$*" >> "$FAKE_LOG"; echo {account}; exit 0 ;;
  "ecr get-login-password"*) echo "$*" >> "$FAKE_LOG"; echo ecr-password; exit 0 ;;
  "ecr describe-images"*)
    echo "$*" >> "$FAKE_LOG"
    call="$*"
    [ -f "$FAKE_S3/_ecr/${{call##*imageTag=}}" ] && {{ echo '{{"imageDetails": [{{}}]}}'; exit 0; }}
    echo "An error occurred (ImageNotFoundException) when calling the DescribeImages operation" >&2; exit 254 ;;
  *head-object*"--key ${{FAKE_403:-none}}"*)
    echo "$*" >> "$FAKE_LOG"
    echo "An error occurred (403) when calling the HeadObject operation: Forbidden" >&2; exit 254 ;;
esac
exec "{real}" "$@"
"""
# The licence check: it records its argv and whether stdin held the token, and exits with FAKE_LIC
_HF_ACCESS = """import os, sys
got = "token" if sys.stdin.readline().strip() == os.environ.get("HF_TOKEN") else "other"
with open(os.environ["CALLS"], "a") as f:
    f.write("hf_access " + " ".join(sys.argv[1:]) + f" stdin={got}\\n")
print("ACCOUNT\\tpai-test")
rc = int(os.environ.get("FAKE_LIC", "0"))
if rc:
    print("FAIL\\tpai-test has not accepted the NVIDIA Open Model License for nvidia/Cosmos-Guardrail1")
sys.exit(rc)
"""


@pytest.fixture
def lake(tmp_path):
    env, s3, log = fake_aws_cli(tmp_path)
    fakebin, stubs, wrap = tmp_path / "fakebin", tmp_path / "stubs", tmp_path / "wrap"
    stubs.mkdir()
    wrap.mkdir()
    hf = write_exe(stubs, "hf", _HF, plain=True)
    pip = write_exe(stubs, "pip", 'echo "pip $*" >> "$CALLS"\n', plain=True)
    # -m venv makes a venv of the stubs, anything else runs this interpreter
    write_exe(
        fakebin,
        "python3",
        f'if [ "${{1:-}}" = -m ] && [ "${{2:-}}" = venv ]; then\n'
        f'  mkdir -p "$3/bin" && ln -sf "{hf}" "$3/bin/hf" && ln -sf "{pip}" "$3/bin/pip"; exit 0\nfi\n'
        f'exec "{sys.executable}" "$@"\n',
    )
    write_exe(fakebin, "timeout", 'shift; exec "$@"\n')  # macOS has no coreutils timeout
    write_exe(fakebin, "docker", _DOCKER)
    write_exe(wrap, "aws", _AWS.format(account=ACCOUNT, real=fakebin / "aws"))
    code = s3 / BUCKET / CODE
    code.mkdir(parents=True)
    (code / "pins.env").write_text(pins.env_file())
    for name, render in pins.LAKE_GENERATED.items():
        (code / name).write_text(render())
    (code / "hf_access.py").write_text(_HF_ACCESS)
    for name, rel in pins.CAPTION_IMAGE_FILES.items():
        (code / name).write_bytes((ROOT / rel).read_bytes())
    calls = tmp_path / "calls.log"
    calls.write_text("")
    env = {
        **env,
        "PATH": f"{wrap}:{fakebin}:/usr/bin:/bin",
        "HOME": str(tmp_path / "home"),
        "BUCKET": BUCKET,
        "SIDE": "lake",
        "AWS_REGION": REGION,
        "CODEBUILD_SRC_DIR": str(tmp_path / "src"),
        "HF_TOKEN": TOKEN,
        "IMAGE_REPO": IMAGE["repo"],
        "CALLS": str(calls),
    }

    def run(**extra) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(SCRIPT)],
            env={**env, **extra},
            capture_output=True,
            text=True,
            timeout=120,
        )

    return SimpleNamespace(run=run, s3=s3, bucket=s3 / BUCKET, code=code, log=log, calls=calls)


def _aws(lk) -> list[str]:
    return lk.log.read_text().splitlines()


def _calls(lk) -> list[str]:
    return lk.calls.read_text().splitlines()


def _puts(lk) -> list[str]:
    return [c for c in _aws(lk) if c.startswith("s3api put-object")]


def _no_token(lk, r) -> None:
    for text in (r.stdout, r.stderr, lk.log.read_text(), lk.calls.read_text()):
        assert TOKEN not in text


def _set_manifest(lk, img: dict) -> None:
    """The deployed list with another caption image entry."""
    (lk.code / "lake_cache_manifest.json").write_text(json.dumps({**MANIFEST, "images": {"caption": img}}, indent=1))


def test_the_lake_fill_checks_the_licence_first_and_writes_one_tar_then_its_marker(lake):
    r = lake.run(FILL="models")
    assert r.returncode == 0, r.stdout + r.stderr
    # code, pins.env and list come from the data lake's pipeline/ingest/ only
    reads = [c.split()[2] for c in _aws(lake) if c.startswith("s3 cp s3://")]
    assert reads and all(src.startswith(f"s3://{BUCKET}/{CODE}/") for src in reads), reads
    assert {src.rsplit("/", 1)[1] for src in reads} == {
        "pins.env",
        "lake_cache_manifest.json",
        "hf_access.py",
        "hf_gated.json",
    }
    # the licence check, with the token on stdin, before the one download of blocklist/* at the pin
    calls = [c for c in _calls(lake) if c.startswith(("hf_access", "hf "))]
    assert len(calls) == 2 and calls[0].startswith("hf_access runner --gated "), calls
    assert calls[0].endswith(f"hf_gated.json {MODEL['repo_id']} stdin=token")
    words = calls[1].split()
    assert words[:3] == ["hf", "download", MODEL["repo_id"]]
    assert words[words.index("--revision") + 1] == MODEL["revision"] == pins.value("GUARDRAIL1_REV")
    assert words[words.index("--include") + 1] == "blocklist/*" and words.count("--include") == 1
    puts = _puts(lake)
    assert len(puts) == 2 and f"--key {MODEL['key']} " in puts[0] and f"--key {MODEL['marker']} " in puts[1], puts
    with tarfile.open(lake.bucket / MODEL["key"]) as t:
        members = t.getmembers()
    assert all((m.isreg() or m.isdir()) and m.name.split("/")[0] == "blocklist" for m in members)
    assert {m.name for m in members if m.isreg()} == {f"blocklist/{v}/sub/list.txt" for v in LISTS}
    assert {(m.uid, m.gid) for m in members} == {(0, 0)}
    assert (lake.bucket / MODEL["marker"]).is_file()
    assert "[fill] done" in r.stdout
    _no_token(lake, r)


@pytest.mark.parametrize("code", [2, 3])
def test_a_refused_licence_check_downloads_nothing(lake, code):
    r = lake.run(FILL="models", FAKE_LIC=str(code))
    assert r.returncode == 1 and f"licence check of {MODEL['repo_id']} ended with exit {code}" in r.stdout
    assert "hf: FAIL" in r.stdout
    assert not [c for c in _calls(lake) if c.startswith("hf ")] and not _puts(lake)
    _no_token(lake, r)


def test_a_placeholder_token_never_reaches_the_hub(lake):
    r = lake.run(FILL="models", HF_TOKEN="generated-placeholder-value")  # nosec B106  # the CDK placeholder, no secret
    assert r.returncode == 1 and "holds no Hugging Face token" in r.stdout
    # LakeHfToken is in the build's region, the data-lake region
    assert f"run: {CLI} secrets set hf --overwrite --src-region {REGION})" in r.stdout
    assert not [c for c in _calls(lake) if c.startswith(("hf_access", "hf "))] and not _puts(lake)


@pytest.mark.parametrize("folder", LISTS)
def test_an_empty_word_list_folder_is_not_uploaded(lake, folder):
    r = lake.run(FILL="models", FAKE_HF_EMPTY=folder)
    assert r.returncode == 1 and f"blocklist/{folder} of the download is missing or empty" in r.stdout + r.stderr
    assert not _puts(lake)


def test_a_link_in_the_download_never_reaches_put_object(lake):
    r = lake.run(FILL="models", FAKE_HF_LINK="1")
    out = r.stdout + r.stderr
    assert r.returncode == 1 and "not a regular file or a folder below blocklist/" in out
    assert "blocklist/custom/link.txt" in out
    assert not _puts(lake) and not (lake.bucket / MODEL["key"]).exists()


@pytest.mark.parametrize(
    "have, extra, skip",
    [
        (("marker", "tar"), {}, True),
        (("marker",), {}, False),
        (("tar",), {}, False),
        (("marker", "tar"), {"FAKE_403": MODEL["key"]}, False),  # any head-object failure counts as missing
        (("marker", "tar"), {"FORCE": "1"}, False),
    ],
)
def test_a_model_is_skipped_only_when_its_marker_and_its_tar_are_there(lake, have, extra, skip):
    for what in have:
        p = lake.bucket / MODEL[{"marker": "marker", "tar": "key"}[what]]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("old")
    r = lake.run(FILL="models", **extra)
    assert r.returncode == 0, r.stdout + r.stderr
    downloads = [c for c in _calls(lake) if c.startswith("hf ")]
    if skip:
        assert "skip (FORCE=1 to redo)" in r.stdout and not downloads and not _puts(lake)
        assert not [c for c in _calls(lake) if c.startswith("hf_access")]
    else:
        assert len(downloads) == 1 and len(_puts(lake)) == 2
        assert (lake.bucket / MODEL["key"]).read_bytes() != b"old"


@pytest.mark.parametrize(
    "extra, says",
    [
        ({"FILL": "curator"}, "FILL=curator is for SIDE=gpu only"),
        ({"FILL": "image", "IMAGE_REPO": ""}, "needs IMAGE_REPO"),
        ({"SIDE": "both"}, "SIDE must be gpu|lake"),
    ],
)
def test_the_lake_side_refuses_what_it_does_not_fill_before_any_call(lake, extra, says):
    r = lake.run(**extra)
    assert r.returncode == 2 and says in r.stdout
    assert not _aws(lake) and not _calls(lake)


@pytest.mark.parametrize(
    "side, prefix, stack", [("gpu", "code/scripts", "PhysicalAiAutoBase"), ("lake", CODE, "PhysicalAiAutoIngest")]
)
def test_each_side_loads_the_pins_env_of_its_own_stack(lake, side, prefix, stack):
    (lake.code / "pins.env").unlink()
    r = lake.run(SIDE=side, FILL="models")
    assert r.returncode == 1 and f"no complete {prefix}/pins.env" in r.stderr and stack in r.stderr
    (call,) = _aws(lake)
    assert call.startswith(f"s3 cp s3://{BUCKET}/{prefix}/pins.env "), call


def test_the_image_build_gets_a_checked_context_the_pinned_base_and_no_token(lake):
    r = lake.run(FILL="all")
    assert r.returncode == 0, r.stdout + r.stderr
    calls = _calls(lake)
    docker = [c for c in calls if c.startswith("docker ")]
    # the models first (with the token), then every docker call without it
    assert calls.index(next(c for c in calls if c.startswith("hf "))) < calls.index(docker[0])
    assert docker and all(c.endswith(" token-env:") for c in docker), docker
    builds = [c for c in docker if c.startswith("docker buildx build ")]
    assert len(builds) == 1
    words = builds[0].split()
    args = [words[i + 1] for i, w in enumerate(words) if w == "--build-arg"]
    assert args == [
        f"BASE_IMAGE={pins.PYTHON_312_SLIM}",
        f"CAPTION_IMAGE_TAG={IMAGE['tag']}",
        *(f"{k}={v}" for k, v in sorted(IMAGE["args"].items())),
    ]
    assert IMAGE["tag"] == pins.caption_image()["tag"]
    registry = f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com"
    assert words[words.index("-t") + 1] == f"{registry}/{IMAGE['repo']}:{IMAGE['tag']}"
    assert "--push" in words and words[words.index("--builder") + 1] == "pai-builder"
    # the pinned BuildKit of the list
    create = next(c for c in docker if c.startswith("docker buildx create "))
    assert f"image={MANIFEST['buildkit_image']}" in create
    assert MANIFEST["buildkit_image"] == pins.value("BUILDKIT_IMAGE")
    # the context holds the list's files only
    assert sorted((lake.calls.parent / "calls.log.context").read_text().split()) == sorted(IMAGE["files"])
    assert {c.split()[2] for c in _aws(lake) if c.startswith("s3 cp s3://")} >= {
        f"s3://{BUCKET}/{CODE}/{n}" for n in IMAGE["files"]
    }
    aws = _aws(lake)
    looked = next(i for i, c in enumerate(aws) if c.startswith("ecr describe-images"))
    assert f"--repository-name {IMAGE['repo']} --image-ids imageTag={IMAGE['tag']}" in aws[looked]
    assert looked < next(i for i, c in enumerate(aws) if c.startswith("ecr get-login-password"))
    assert f"[image] caption: pushed {IMAGE['repo']}:{IMAGE['tag']}" in r.stdout
    _no_token(lake, r)


def test_an_existing_tag_is_skipped(lake):
    (lake.s3 / "_ecr").mkdir()
    (lake.s3 / "_ecr" / IMAGE["tag"]).touch()
    r = lake.run(FILL="image")
    assert r.returncode == 0 and "already in ECR — skip" in r.stdout, r.stdout + r.stderr
    assert not [c for c in _calls(lake) if c.startswith("docker ")]


def test_all_without_image_repo_fills_the_models_only(lake):
    r = lake.run(FILL="all", IMAGE_REPO="")
    assert r.returncode == 0 and "no IMAGE_REPO" in r.stdout, r.stdout + r.stderr
    assert len(_puts(lake)) == 2 and not [c for c in _calls(lake) if c.startswith("docker ")]


def _with(img: dict, **kw) -> dict:
    """img with kw changed, and its tag recomputed (pins.caption_tag)."""
    out = {**img, **kw}
    return {**out, "tag": pins.caption_tag(out["base"], out["args"], out["files"])}


def _other_base() -> str:
    digest = pins.PYTHON_312_SLIM.rsplit("@sha256:", 1)[1]
    return pins.PYTHON_312_SLIM.replace(digest, "0" * 64)


def _changed_file(lk) -> None:
    """A changed build file in pipeline/ingest/."""
    (lk.code / "text_guard.sh").write_text("echo changed\n")


def _second_from(lk) -> dict:
    """A Dockerfile with a second FROM, listed by its sha256."""
    df = lk.code / "caption.Dockerfile"
    df.write_text(df.read_text() + "FROM ${OTHER_IMAGE}\n")
    return _with(IMAGE, files={**IMAGE["files"], "caption.Dockerfile": hashlib.sha256(df.read_bytes()).hexdigest()})


def _another_image(template: str):
    """A Dockerfile with one FROM ${BASE_IMAGE} that still takes another image ({} is the Dockerfile)."""

    def change(lk) -> dict:
        df = lk.code / "caption.Dockerfile"
        df.write_text(template.format(df.read_text()))
        return _with(IMAGE, files={**IMAGE["files"], "caption.Dockerfile": hashlib.sha256(df.read_bytes()).hexdigest()})

    return change


def _other_group(lk) -> dict:
    """A build arg that is not its pin in pins.env."""
    group = IMAGE["args"]["PIN_CAPTION_IMAGE_GROUP"]
    return _with(IMAGE, args={**IMAGE["args"], "PIN_CAPTION_IMAGE_GROUP": group + "x"})


@pytest.mark.parametrize(
    "change, says",
    [
        (_changed_file, "text_guard.sh has sha256"),
        (lambda lk: _with(IMAGE, base=_other_base()), "is not the PYTHON_312_SLIM pin"),
        (_second_from, "must have one FROM ${BASE_IMAGE}"),
        (_another_image("{}COPY --from=busybox /bin/sh /x\n"), "takes an image other than ${BASE_IMAGE}"),
        (_another_image("{}RUN --mount=type=bind,from=busybox,target=/b true\n"), "takes an image other than"),
        (_another_image("# syntax=docker/dockerfile:1\n{}"), "takes an image other than ${BASE_IMAGE}"),
        (_other_group, "not its value in pins.env"),
        (lambda lk: {**IMAGE, "repo": IMAGE["repo"] + "-other"}, "is not the list's repository"),
        (lambda lk: {**IMAGE, "tag": "0" * 12}, "is not the key of its base, args and files"),
    ],
    ids=["file-sha256", "base", "second-from", "copy-from", "mount-from", "syntax", "build-arg", "repo", "tag"],
)
def test_the_image_is_not_built_from_anything_but_the_checked_list(lake, change, says):
    img = change(lake)
    if img is not None:
        _set_manifest(lake, img)
    r = lake.run(FILL="image")
    assert r.returncode == 2 and says in r.stdout + r.stderr, r.stdout + r.stderr
    assert "not built" in r.stdout + r.stderr
    assert not [c for c in _calls(lake) if c.startswith("docker ")]

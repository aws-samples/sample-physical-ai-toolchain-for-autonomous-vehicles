"""The shared cache and its CodeBuild fill, the pinned supply chain and the Step Functions capacity routes, offline."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

import cfn
from helpers import (
    SETTINGS_ENV,
    checkout_files,
    code_only,
    fake_aws_cli,
    load_module,
    pins_env,
    run_python,
    script_default,
    tracked_files,
    write_exe,
)
from pipeline_cli.lib import sfn as cli_sfn
from stacks import orchestration_stack, pins, stage_machine
from stacks.batch_compute import ONDEMAND_CAPACITY_WAIT, SPOT_CAPACITY_WAIT

ROOT = cfn.REPO_ROOT
MANIFEST = pins.cache_manifest()


def _manifest_file(tmp_path) -> str:
    """scripts/cache_manifest.json as rendered from pins/cache.json, in a file."""
    f = tmp_path / "cache_manifest.json"
    f.write_text(pins.GENERATED["cache_manifest.json"]())
    return str(f)


def _fns_file(tmp_path, text: str) -> str:
    f = tmp_path / "fns.sh"
    f.write_text(text + "\n")
    return str(f)


# --- manifest / pins ---------------------------------------------------------------------------------------
def test_manifest_revisions_are_pinned_commits():
    assert MANIFEST["default_models"] and set(MANIFEST["default_models"]) <= set(MANIFEST["models"])
    for key, m in MANIFEST["models"].items():
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"]), f"{key}: {m['revision']} (pin a commit)"
        assert re.fullmatch(r"nvidia/[\w.-]+", m["repo_id"]), key  # NVIDIA's repositories only
    for name, ref in MANIFEST["alpasim_images"].items():
        if not name.startswith("_"):
            assert re.fullmatch(r"[0-9a-f]{40}", ref), name


def test_manifest_matches_the_runners():
    """The runners' defaults equal the cache pins, so a read-only cache hits."""
    by_repo = {m["repo_id"]: m["revision"] for m in MANIFEST["models"].values()}
    assert by_repo["nvidia/instant-nurec"] == script_default("scripts/run_nurec.sh", "INSTANT_NUREC_HF_REV")
    assert by_repo["nvidia/asset-harvester"] == script_default("scripts/run_nurec.sh", "AH_HF_REV")
    for (repo, rev), pin in (
        (pins.HARMONIZER_WEIGHTS[:2], "PIN_HARMONIZER_HF_REV"),
        (pins.COSMOS_PREDICT2_T2I, "PIN_COSMOS_T2I_REV"),
    ):
        assert by_repo[repo] == rev == pins_env()[pin], repo
    assert MANIFEST["alpasim_images"]["run_alpasim"] == script_default("scripts/run_alpasim.sh", "ALPASIM_REF")
    assert MANIFEST["alpasim_images"]["run_alpasim"] == script_default("scripts/desktop_setup.sh", "ALPASIM_REF")
    assert 'HF_HUB_VERSION="$PIN_HF_HUB_VERSION"' in (ROOT / "scripts/run_autolabel.sh").read_text()
    # NuRec training pulls the images that the fill builds, tagged by the NuRec commit
    assert MANIFEST["nurec_images"]["commit"] == script_default("scripts/run_nurec.sh", "NUREC_SRC_REF")
    # every AlpaSim download is in the manifest, so the read-only cache hits
    for repo in re.findall(r"download (?:\"\$m\"|(nvidia/[\w.-]+))", (ROOT / "scripts/run_alpasim.sh").read_text()):
        assert not repo or repo in by_repo, repo


def test_runtime_hf_cli_versions_are_exact():
    for path in ("scripts/run_alpasim.sh", "scripts/run_nurec.sh"):
        text = (ROOT / path).read_text()
        assert not re.search(r"(hf|huggingface_hub(\[[\w,]+\])?)>=", text), f"{path}: unpinned HF CLI"


def _own_immutable_image(asm, stack: str, image: str) -> bool:
    """The stack's own IMMUTABLE caption or scenario image at its pinned tag; an in-account build has no synth-time
    digest (docs/design/cache-fill.md D5)."""
    tags = {img["repo"]: img["tag"] for img in (pins.caption_image(), pins.scenario_image())}
    repos = {
        lid: r["Properties"]
        for lid, r in asm.resources(stack, "AWS::ECR::Repository").items()
        if r["Properties"]["RepositoryName"] in tags
    }
    return any(
        p["ImageTagMutability"] == "IMMUTABLE" and image.endswith(f"/${{{lid}}}:{tags[p['RepositoryName']]}")
        for lid, p in repos.items()
    )


def _own_nurec_image(asm, image: str) -> bool:
    """A NuRec image of `pai cache fill --fill nurec`: IMMUTABLE, in PhysicalAiAutoBase, at the pinned commit's tag."""
    from stacks.base_stack import NUREC_REPOS, nurec_pinned_tag

    mutability = {
        r["Properties"]["RepositoryName"]: r["Properties"].get("ImageTagMutability")
        for r in asm.resources("PhysicalAiAutoBase", "AWS::ECR::Repository").values()
    }
    return any(
        image.endswith(f"/{repo}:{nurec_pinned_tag()}") and mutability.get(repo) == "IMMUTABLE" for repo in NUREC_REPOS
    )


def test_images_are_digest_pinned(full_asm):
    images = []
    for stack, lid, jd in full_asm.all_resources("AWS::Batch::JobDefinition"):
        p = jd["Properties"]
        if "ContainerProperties" in p:
            images.append((stack, lid, cfn.render(p["ContainerProperties"]["Image"]), False))
        for tp in (p.get("EcsProperties") or {}).get("TaskProperties", []):
            for c in tp["Containers"]:
                images.append((stack, lid, cfn.render(c["Image"]), bool(c.get("RepositoryCredentials"))))
    assert images
    own = []
    for stack, lid, image, has_creds in images:
        # no NGC pulls or registry credentials: the NuRec images are in private ECR
        assert not image.startswith("nvcr.io/") and not has_creds, (stack, lid, image)
        if _own_immutable_image(full_asm, stack, image) or _own_nurec_image(full_asm, image):
            own.append((stack, cfn.base_id(lid)))
            continue
        assert re.search(r":[\w.-]+@sha256:[0-9a-f]{64}$", image), f"{stack}/{lid}: not digest-pinned: {image}"
    # the jobs on images of their own repositories (D5)
    want = [
        ("PhysicalAiAutoGpuBatch", "NuRecAvBatch"),
        ("PhysicalAiAutoIngest", "CaptionJobDef"),
        ("PhysicalAiAutoScenario", "ScenarioJobDef"),
    ]
    assert sorted(set(own)) == want, own


def test_job_time_pip_installs_are_pinned(full_asm):
    text = json.dumps(full_asm.templates["PhysicalAiAutoIngest"]) + json.dumps(
        full_asm.templates["PhysicalAiAutoLineage"]
    )
    installs = re.findall(r"pip install -q ([^&\"\\]+?)(?: &&|\"|\\n)", text)
    assert len(installs) >= 3, installs
    for line in installs:
        tokens = line.split()
        if tokens[0] == "--index-url":  # the NCore job's CPU torch: a pinned index only
            assert tokens[1] in (pins.TORCH_INDEX_URL, pins.TORCH_CPU_INDEX_URL), line
            tokens = tokens[2:]
        for pkg in tokens:
            if pkg == "--no-deps":  # an option, not a package (the egoblur install)
                continue
            assert "==" in pkg, f"unpinned pip package {pkg!r} in {line!r}"


def test_buildkit_daemon_is_digest_pinned(tmp_path):
    """Not buildx's moving default tag: the BuildKit daemon is privileged and pushes with the role's ECR credentials."""
    img = MANIFEST["buildkit_image"]
    assert re.fullmatch(r"moby/buildkit:v\d+\.\d+\.\d+@sha256:[0-9a-f]{64}", img), img
    creates = []
    for path in tracked_files("*.sh"):
        for line in code_only((ROOT / path).read_text()).splitlines():
            if "buildx create" in line:
                creates.append(path)
                assert re.search(r'--driver-opt "image=\$(BK|bk)"', line), f"{path}: {line.strip()}"
    assert sorted(set(creates)) == ["scripts/cache_fill.sh", "scripts/run_alpasim.sh", "scripts/run_curate.sh"], creates
    for path in ("scripts/run_alpasim.sh", "scripts/run_curate.sh"):
        assert "BK=$(buildkit_image)" in (ROOT / path).read_text(), path
    assert 'get("buildkit_image", "")' in (ROOT / "scripts/cache_fill.sh").read_text()
    # cache.sh buildkit_image: the manifest's value, or fail closed without a digest
    fn = re.search(r"^buildkit_image\(\) \{.*?^\}", (ROOT / "scripts/cache.sh").read_text(), re.S | re.M).group(0)
    lib = _fns_file(tmp_path, fn)

    def run(manifest: dict) -> subprocess.CompletedProcess:
        m = tmp_path / "m.json"
        m.write_text(json.dumps(manifest))
        return subprocess.run(
            ["bash", "-c", 'CACHE_MANIFEST="$2"; . "$1"; buildkit_image', "_", lib, str(m)],
            capture_output=True,
            text=True,
            timeout=30,
        )

    r = run(MANIFEST)
    assert (r.returncode, r.stdout.strip()) == (0, img), r.stderr
    for bad in ({}, {"buildkit_image": "moby/buildkit:buildx-stable-1"}):
        r = run(bad)
        assert r.returncode == 1 and not r.stdout and "no digest-pinned buildkit_image" in r.stderr


_PIP_VALUE_FLAGS = {
    "--index-url",
    "--extra-index-url",
    "-i",
    "-c",
    "--constraint",
    "-r",
    "--requirement",
    "--python",
    "-p",
    "-e",
    "--editable",
    "--prefix",
    "--target",
}


def _script_pip_specs(text: str) -> list[tuple[str, str]]:
    """(spec, line) of each `pip install` and `pip_in <tool>` in a script, without options, $VARS and git+ sources."""
    joined, buf = [], ""
    for line in code_only(text).splitlines():
        if line.rstrip().endswith("\\"):
            buf += line.rstrip()[:-1] + " "
            continue
        joined.append(buf + line)
        buf = ""
    out = []
    for line in joined:
        if "pip_in()" in line:
            continue
        for seg in re.split(r"\|\||&&|\s\|\s|;", line):  # each command of the line (a || fallback too)
            m = re.search(r"(?:\bpip3?\s+install|\bpip_in\s+\S+)\s(.*)", seg)
            if not m or re.match(r"\s*\{?\s*(fail|phase|echo|die|warn|printf)\b", seg):  # a message, not a command
                continue
            skip = False
            for tok in re.split(r"\s[12]?>|\s#", m.group(1))[0].split():
                tok = tok.strip("\"'")
                if skip or not tok:
                    skip = False
                    continue
                if tok in _PIP_VALUE_FLAGS:
                    skip = True
                elif not (tok.startswith(("-", "git+", ".", "/")) or "$" in tok):
                    out.append((tok, line.strip()))
    return out


def test_script_pip_installs_are_pinned():
    """Exact versions: == or a stacks/pins.py variable."""
    paths = [p for p in tracked_files() if p.endswith(".sh") or p.startswith("scripts/desktop/bin/")]
    specs = {p: _script_pip_specs((ROOT / p).read_text(errors="ignore")) for p in paths}
    unpinned = [(p, s, l) for p, ss in specs.items() for s, l in ss if "==" not in s]
    assert not unpinned, unpinned
    # the pinned tool sets name exact versions (pins/, moved by Dependabot)
    for name, pkgs in (
        ("ALPAMAYO2SUPER_BENCH_PIP", {"peft"}),
        ("ALPAMAYO2SUPER_SFT_PIP", {"tqdm"}),
        ("ASSET_HARVESTER_PIP", {"nvidia-ncore", "xformers"}),
        ("COLMAP_PIP", {"pycolmap"}),
        ("PAI_INSTALL_NCORE_PIP", {"viser", "point-cloud-utils"}),
    ):
        exact = {s.split("==")[0] for s in pins_env()[f"PIN_{name}"].split() if re.fullmatch(r"[\w.-]+==[\w.+!-]+", s)}
        assert pkgs <= exact, name


def test_guard_script_pip_scanner_catches_unpinned_packages():
    text = (
        'uv pip install --quiet peft || pip install -q peft\npip_in ncore "nvidia-ncore==$V" viser \\\n  click==8.1.8\n'
    )
    assert [s for s, _ in _script_pip_specs(text)] == ["peft", "peft", "viser", "click==8.1.8"]
    ok = (
        'pip install -q -c c.txt "${PINS[@]}" -r req.txt --index-url https://x "torch==$T" -e ".[a]" "git+https://g@$R" '
        '|| fail "pip install torch"'
    )
    assert _script_pip_specs(ok) == []


# --- downloaded executables (scripts/fetch_verified.sh) ---------------------------------------------------
FETCH = ROOT / "scripts/fetch_verified.sh"
# Downloads outside fetch_verified, as (file, text on the line): reason. Any other download, or an entry that
# matches no line, fails the test (docs/pinned-dependencies.md).
ALLOWED_DOWNLOADS = {
    (
        "scripts/hf_token.sh",
        "huggingface.co/api/models/$1/revision/main",
    ): "hf_main_is: the JSON of a model's main commit on the Hub, compared with its pin (no file is saved or run)",
    (
        ".github/workflows/secrets.yml",
        "gitleaks/releases/download/v${PIN_GITLEAKS_VERSION}/",
    ): "gitleaks of the CI secrets scan (fetch_verified.sh needs the runners' pins): sha256sum -c with "
    "GITLEAKS_SHA256 before use",
    (
        "containers/curation/caption.Dockerfile",
        "uv/releases/download/$PIN_UV_VERSION/",
    ): "the pinned uv of the caption image build (fetch_verified.sh needs the runners' pins): sha256sum -c with "
    "PIN_UV_SHA256 before use",
    (
        "scripts/desktop/tools.sh",
        'curl -fsSL "$1" -o "$T/key"',
    ): "apt signing key, kept only with its pinned fingerprint",
    (
        "scripts/run_alpagym.sh",
        "raw.githubusercontent.com/NVlabs/alpasim/$ALPASIM_REV/",
    ): "text at a pinned commit, never run",
    ("scripts/alpamayo15_bench.sh", "nav_demo_samples.json"): "data at A15_NOTEBOOK_REF, never run",
    (
        "scripts/alpamayo2edge_bench.sh",
        "nav_demo_samples.json",
    ): "data at A15_NOTEBOOK_REF, never run (bench2edge.py load_events checks every event)",
    (
        "bin/anonymise-models.sh",
        'curl -fsSLo "$DIR/$name" "$url"',
    ): "EgoBlur self-test images at ANON_SELFTEST_REF, refused unless they match ANON_SELFTEST_SHA256, never run",
    # pin not recorded
    (
        "scripts/desktop/tools.sh",
        "awscli-exe-linux-x86_64.zip",
    ): "zip, .sig and key: installed only with a signature by AWSCLI_KEY_FPR (signed_by)",
    ("scripts/desktop/tools.sh", "session-manager-plugin.deb"): "pin not recorded",
    (
        "scripts/desktop/tools.sh",
        "SHASUMS256.txt",
    ): "pin not recorded (checked against SHASUMS256.txt from the same site)",
    ("scripts/desktop/tools.sh", '"$base/$f"'): "pin not recorded (checked against SHASUMS256.txt from the same site)",
    ("scripts/desktop/bin/pai-install", "api.github.com/repos/lichtblick-suite"): "pin not recorded",
    ("scripts/desktop/bin/pai-install", "lichtblick.deb"): "pin not recorded (the release digest when the API has one)",
}
_DOWNLOAD = re.compile(r"(?:^|[^\w-])(?:curl|wget)\s+[-\"'$h]")
_PROBE = re.compile(r"169\.254\.169\.254|169\.254\.170\.2|X-aws-ec2-metadata-token|-o /dev/null")  # IMDS, reachability
# a download piped into a shell, also through sudo, VAR=value or timeout
_PIPED_TO_SHELL = re.compile(
    r"\b(?:curl|wget)\s[^|]*\|\s*(?:sudo\s+(?:-\S+\s+)*)?(?:\w+=\S*\s+)*(?:timeout\s+\S+\s+)?"
    r"(?:ba|da|z)?sh\b"
)


def _fetch_env(tmp_path, served, **env):
    """Stubs first on PATH: a logging curl that serves `served` (exit 22 with CURL_FAIL=1), and uname x86_64 (the dev
    Macs are arm64)."""
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    write_exe(
        stubs,
        "curl",
        f"""\
        echo "$*" >> "{tmp_path}/curl.log"
        [ "${{CURL_FAIL:-0}}" = 1 ] && exit 22
        while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done
        cp "{served}" "$out"
        """,
    )
    write_exe(stubs, "uname", "echo x86_64\n")
    return {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"), **pins_env(), **env}


def _with_helper(env: dict, *call: str) -> subprocess.CompletedProcess:
    """Sources fetch_verified.sh, then runs `call` as argv words, not shell code."""
    return subprocess.run(
        ["bash", "-c", '. "$1"; shift; "$@"', "_", str(FETCH), *call],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_fetch_verified_keeps_only_the_pinned_bytes(tmp_path):
    """Nothing is fetched without a pin or over http; a refused download leaves no file."""
    served = tmp_path / "tool"
    served.write_bytes(b"#!/bin/sh\necho tool\n")
    sha = hashlib.sha256(served.read_bytes()).hexdigest()
    env, out, log = _fetch_env(tmp_path, served), tmp_path / "out", tmp_path / "curl.log"
    r = _with_helper(env, "fetch_verified", "https://example.com/tool", sha, str(out))
    assert r.returncode == 0 and out.read_bytes() == served.read_bytes(), r.stderr
    assert "--proto =https --proto-redir =https" in log.read_text()
    for url, pin, msg in (
        ("https://example.com/tool", "0" * 64, "sha256 mismatch"),
        ("https://example.com/tool", "", "no pinned sha256"),
        ("http://example.com/tool", sha, "https only"),
    ):
        out.unlink(missing_ok=True)
        log.write_text("")
        r = _with_helper(env, "fetch_verified", url, pin, str(out))
        assert r.returncode == 1 and msg in r.stderr, (url, pin, r.stderr)
        assert not out.exists() and not (tmp_path / "out.part").exists()
        assert bool(log.read_text()) == (msg == "sha256 mismatch"), "refused before downloading"
    # without pins.env (PIN_*) the helper stops when it is sourced
    r = _with_helper({k: v for k, v in env.items() if not k.startswith("PIN_")}, "echo", "sourced")
    assert r.returncode != 0 and "pins.env not loaded" in r.stderr and "sourced" not in r.stdout, r.stderr


def test_install_uv_installs_the_pinned_release(tmp_path):
    version = script_default("scripts/fetch_verified.sh", "UV_VERSION")
    assert re.fullmatch(r"[0-9a-f]{64}", script_default("scripts/fetch_verified.sh", "UV_SHA256"))
    archive = tmp_path / "uv.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:  # the release layout: uv-<target>/uv and uvx
        for name in ("uv", "uvx"):
            data = f"#!/bin/sh\necho {name} {version}\n".encode()
            info = tarfile.TarInfo(f"uv-x86_64-unknown-linux-gnu/{name}")
            info.size, info.mode = len(data), 0o755
            tf.addfile(info, io.BytesIO(data))
    env = _fetch_env(tmp_path, archive, UV_SHA256=hashlib.sha256(archive.read_bytes()).hexdigest())
    r = subprocess.run(
        ["bash", "-c", '. "$1"; install_uv && uv --version', "_", str(FETCH)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip().endswith(f"uv {version}"), r.stderr
    assert sorted(p.name for p in (tmp_path / "home/.local/bin").iterdir()) == ["uv", "uvx"]
    assert f"/releases/download/{version}/uv-x86_64-unknown-linux-gnu.tar.gz" in (tmp_path / "curl.log").read_text()
    # the pinned version is installed: nothing is downloaded
    assert _with_helper({**env, "CURL_FAIL": "1"}, "install_uv").returncode == 0
    # an archive with another sha256 installs nothing
    r = _with_helper({**env, "UV_SHA256": "0" * 64, "HOME": str(tmp_path / "fresh")}, "install_uv")
    assert r.returncode == 1 and "sha256 mismatch" in r.stderr and not (tmp_path / "fresh/.local/bin").exists()


def test_install_ffmpeg_takes_the_binary_of_the_pinned_wheel(tmp_path):
    """Only the static FFmpeg goes to <dir>/ffmpeg; a wheel with another sha256 installs nothing."""
    version = pins_env()["PIN_IMAGEIO_FFMPEG_VERSION"]
    wheel = tmp_path / "w.whl"
    with zipfile.ZipFile(wheel, "w") as z:  # the wheel's layout: imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v<N>
        z.writestr("imageio_ffmpeg/__init__.py", "")
        z.writestr("imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2", "#!/bin/sh\necho ffmpeg static\n")
    env = _fetch_env(tmp_path, wheel, IMAGEIO_FFMPEG_SHA256=hashlib.sha256(wheel.read_bytes()).hexdigest())
    r = subprocess.run(
        ["bash", "-c", '. "$1"; install_ffmpeg "$2" && "$2/ffmpeg"', "_", str(FETCH), str(tmp_path / "bin")],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip() == "ffmpeg static", r.stderr
    assert sorted(p.name for p in (tmp_path / "bin").iterdir()) == ["ffmpeg"]
    assert f"/imageio_ffmpeg-{version}-py3-none-manylinux2014_x86_64.whl" in (tmp_path / "curl.log").read_text()
    r = _with_helper({**env, "IMAGEIO_FFMPEG_SHA256": "0" * 64}, "install_ffmpeg", f"{tmp_path}/fresh")
    assert r.returncode == 1 and "sha256 mismatch" in r.stderr and not (tmp_path / "fresh/ffmpeg").exists()


@pytest.mark.parametrize(
    "helper,pin,args",
    [
        (
            "install_rust",
            "RUSTUP_INIT_SHA256",
            f"-y -q --default-toolchain {script_default('scripts/fetch_verified.sh', 'RUST_TOOLCHAIN')}",
        ),
        ("install_efs_utils", "EFS_UTILS_INSTALLER_SHA256", "--install"),
    ],
)
def test_installers_run_only_the_pinned_file(tmp_path, helper, pin, args):
    """rustup-init and the S3 Files mount helper's installer: fetch_verified downloads, not a script piped to sh."""
    system = "/usr/bin:/bin:/usr/sbin:/sbin"
    if shutil.which("cargo", path=system):
        pytest.skip("cargo on the system PATH: install_rust has nothing to do")
    ran = tmp_path / "ran"
    served = write_exe(tmp_path, "installer", f'echo "$*" >> "{ran}"\nmkdir -p "$HOME/.cargo/bin"\n', plain=True)
    env = _fetch_env(tmp_path, served, **{pin: hashlib.sha256(served.read_bytes()).hexdigest()})
    write_exe(tmp_path / "stubs", "sudo", 'exec "$@"\n')
    env["PATH"] = f"{tmp_path / 'stubs'}:{system}"
    r = _with_helper(env, helper)
    assert r.returncode == 0 and ran.read_text().strip() == args, r.stderr
    ran.unlink()
    r = _with_helper({**env, pin: "0" * 64, "HOME": str(tmp_path / "fresh")}, helper)
    assert r.returncode == 1 and "sha256 mismatch" in r.stderr and not ran.exists(), r.stderr


def _code(text: str) -> str:
    """`text` without comment-only lines, continuation lines joined."""
    return code_only(text).replace("\\\n", " ")


def _code_files() -> dict[str, str]:
    """_code of every tracked file except tests, docs, binaries and the helper itself."""
    out = {}
    for path in tracked_files():
        if path.startswith(("tests/", "docs/")) or path.endswith(".md") or path == "scripts/fetch_verified.sh":
            continue
        try:
            out[path] = _code((ROOT / path).read_text())
        except (UnicodeDecodeError, IsADirectoryError):
            continue
    return out


def test_downloaded_executables_are_verified():
    """Each download is a fetch_verified call with a pinned sha256 or an ALLOWED_DOWNLOADS entry."""
    files, helper = _code_files(), _code(FETCH.read_text())
    unlisted, used = [], set()
    for path, text in files.items():
        for line in text.splitlines():
            if not _DOWNLOAD.search(line) or _PROBE.search(line):
                continue
            hits = {k for k in ALLOWED_DOWNLOADS if k[0] == path and k[1] in line}
            used |= hits
            if not hits:
                unlisted.append(f"{path}: {line.strip()}")
    assert not unlisted, "download outside fetch_verified (pin it, or list it in ALLOWED_DOWNLOADS):\n" + "\n".join(
        unlisted
    )
    piped = [
        f"{path}: {line.strip()}"
        for path, text in files.items()
        for line in text.splitlines()
        if _PIPED_TO_SHELL.search(line)
    ]
    assert not piped, "download piped to a shell (fetch_verified the file, then run it):\n" + "\n".join(piped)
    assert not set(ALLOWED_DOWNLOADS) - used, f"stale ALLOWED_DOWNLOADS entries: {set(ALLOWED_DOWNLOADS) - used}"
    # each call passes a variable set to a 64-hex sha256 in its file or the helper
    calls = 0
    for path, text in {**files, "scripts/fetch_verified.sh": helper}.items():
        read = re.findall(r'\bfetch_verified\s+"?(\S+?)"?\s+"\$\{?(\w+)\}?"', text)
        assert len(read) == len(re.findall(r"\bfetch_verified\s+\S", text)), f"{path}: a call this check cannot read"
        calls += len(read)
        for url, var in read:
            assert url.startswith("https://"), (path, url)
            pinned = re.compile(rf'^\s*{var}(?:_PINNED)?=(?:"\$\{{{var}:-|")?(\$PIN_\w+|[0-9a-f]{{64}}\b)', re.M)
            m = pinned.search(text) or pinned.search(helper)
            v = m and (pins_env().get(m.group(1)[1:], "") if m.group(1).startswith("$") else m.group(1))
            assert v and re.fullmatch(r"[0-9a-f]{64}", v), f"{path}: {var} is not set to a pinned sha256"
    assert calls, "no fetch_verified call found"


def test_search_runners_get_the_same_helper(full_asm):
    """EmbedRole does not read scripts/: PhysicalAiAutoSearch deploys the helper under pipeline/search/ as well."""
    (dep,) = [
        r
        for lid, r in full_asm.resources("PhysicalAiAutoSearch", "Custom::CDKBucketDeployment").items()
        if lid.startswith("SearchScripts")
    ]
    shipped = {
        p.parent.name.removeprefix("asset.") + ".zip"
        for p in full_asm.outdir.glob("asset.*/fetch_verified.sh")
        if p.read_bytes() == FETCH.read_bytes() and len(list(p.parent.iterdir())) == 1
    }
    assert shipped & set(dep["Properties"]["SourceObjectKeys"])


def test_pinned_alpasim_tags_survive_the_count_rule(full_asm):
    """The runners', world-model and HARMONIZER=1 tags match higher-priority rules than the keep-5 count rule."""
    from stacks.base_stack import (
        ALPASIM_HARMONIZER_PATCH,
        ALPASIM_WORLD_MODEL_PATCH,
        alpasim_harmonizer_tag,
        alpasim_patch_tag,
        alpasim_pinned_tags,
        alpasim_world_model_tag,
    )

    (repo,) = [
        r
        for lid, r in full_asm.resources("PhysicalAiAutoBase", "AWS::ECR::Repository").items()
        if r["Properties"].get("RepositoryName") == "pai-auto/cache/alpasim-base"
    ]
    assert repo["Properties"]["ImageTagMutability"] == "IMMUTABLE"
    rules = sorted(
        json.loads(repo["Properties"]["LifecyclePolicy"]["LifecyclePolicyText"])["rules"],
        key=lambda r: r["rulePriority"],
    )
    *keep, count = rules
    tags = alpasim_pinned_tags()
    assert [r["selection"] for r in keep] == [
        {"tagStatus": "tagged", "tagPatternList": [t], "countType": "imageCountMoreThan", "countNumber": 1}
        for t in (*tags, alpasim_world_model_tag(), alpasim_harmonizer_tag())
    ]
    assert count["selection"] == {"tagStatus": "any", "countType": "imageCountMoreThan", "countNumber": 5}
    # the default tags are keyed by the always-on patches (scripts/alpasim_patches.sh); AlpaGym's get none
    images = MANIFEST["alpasim_images"]
    key = alpasim_patch_tag(images["run_alpasim"])
    assert re.fullmatch(r"-patch-[0-9a-f]{12}", key) and alpasim_patch_tag(images["run_alpagym"]) == ""
    assert tags == [images["run_alpasim"][:12] + "-nodcgm" + key, images["run_alpagym"][:12]]
    # a world-model run: the same commit, keyed by its own patch too
    wm_key = alpasim_patch_tag(images["run_alpasim"], (ALPASIM_WORLD_MODEL_PATCH,))
    assert alpasim_world_model_tag() == images["run_alpasim"][:12] + "-nodcgm" + wm_key and wm_key != key
    hmz_key = alpasim_patch_tag(images["run_alpasim"], (ALPASIM_HARMONIZER_PATCH,))
    assert alpasim_harmonizer_tag() == images["run_alpasim"][:12] + "-nodcgm" + hmz_key and hmz_key not in (key, wm_key)
    assert (
        'CACHE_TAG="$(git rev-parse --short=12 HEAD)$DCGM_TAG_SUFFIX$ALPASIM_PATCH_TAG"'
        in (ROOT / "scripts/run_alpasim.sh").read_text()
    )
    assert 'CACHE_TAG="${ALPASIM_REV:0:12}"' in (ROOT / "scripts/run_alpagym.sh").read_text()


def test_pinned_dependency_guide_names_every_pins_file_and_the_commands():
    """docs/pinned-dependencies.md repeats no value: the values are in pins/ and `pai pins list` prints them."""
    from pipeline_cli.cli import root
    from pipeline_cli.core import repo

    doc = (ROOT / "docs/pinned-dependencies.md").read_text()
    for p in checkout_files(ROOT / "pins"):
        rel = p.relative_to(ROOT).as_posix()
        if not rel.startswith("pins/pip/"):
            assert f"`{rel}`" in doc, rel
    assert "`pins/pip/<set>/requirements.txt`" in doc and "`.python-version`" in doc
    for name in root.commands["pins"].commands:
        assert f"{repo.cli_name()} pins {name}" in doc, name
    for kind in {r.kind for r in pins.records()}:
        assert f"`{kind}`" in doc, kind
    values = {
        v
        for r in pins.records()
        for v in (r.value if isinstance(r.value, list) else [r.value])
        if isinstance(v, str) and re.search(r"[0-9a-f]{40}|==", v)
    }
    assert [v for v in values if v in doc] == []


@pytest.mark.parametrize("ref", ["ab" * 20, "26.10", "main", "ab" * 6])
def test_the_nurec_images_are_those_of_a_full_nurec_commit(tmp_path, ref):
    """A tag, a branch or a short commit is refused before any pull."""
    stub = tmp_path / "bin"
    stub.mkdir()
    write_exe(stub, "aws", '[ "$1 $2" = "sts get-caller-identity" ] && echo 123456789012\n', plain=True)
    script = tmp_path / "refs.sh"
    script.write_text(
        f". {ROOT / 'scripts/nurec_images.sh'}\n"
        'nurec_images_refs run tools || { echo "ERR $NUREC_IMAGES_ERR"; exit 1; }\n'
        'echo "$NUREC_RUN_IMAGE $NUREC_TOOLS_IMAGE"\n'
    )
    env = {**SETTINGS_ENV, "PATH": f"{stub}:/usr/bin:/bin", "AWS_DEFAULT_REGION": "us-west-2", "NUREC_SRC_REF": ref}
    r = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
    if ref != "ab" * 20:
        assert r.returncode == 1 and r.stdout.startswith("ERR no NuRec commit"), r.stdout
        return
    reg = "123456789012.dkr.ecr.us-west-2.amazonaws.com/pai-auto/cache"
    assert r.returncode == 0 and r.stdout.split() == [f"{reg}/nurec-run:{ref[:12]}", f"{reg}/nurec-tools:{ref[:12]}"]


def test_asset_harvester_models_are_pinned_and_run_offline():
    """The runner pre-fetches C-RADIO and DC-AE, points refs/main at them and runs with HF_HUB_OFFLINE=1."""
    nurec = (ROOT / "scripts/run_nurec.sh").read_text()
    for var in ("CRADIO_HF_REV", "DCAE_HF_REV"):
        assert f'-e {var}="${var}"' in nurec, var
    assert "commit = os.path.basename(snapshot_download(repo, revision=rev)" in nurec and "f.write(commit)" in nurec
    assert (
        nurec.index("snapshot_download(repo, revision=rev)")
        < nurec.index("export HF_HUB_OFFLINE=1")
        < nurec.index("bash run.sh --data-root")
    )


# --- cache scripts (both modes) -------------------------------------------------------------------------------
def test_cache_sh_supports_both_modes():
    text = (ROOT / "scripts/cache.sh").read_text()
    assert "/pai-auto/base/cache-mode" in text
    assert 'case "$m" in read-only|writable)' in text
    # no parameter (an older stack) means writable. Other SSM errors fall back to read-only, which works on both
    # deployments: the caches are local and the shared cache is mounted read-only
    assert 'grep -q ParameterNotFound "$err" && m=writable || m=read-only' in text
    assert "mount -t overlay" not in text  # S3 Files under overlayfs fails directory copy-up (EIO)
    fill = (ROOT / "scripts/cache_fill.sh").read_text()
    assert "[0-9a-f]{40}" in fill, "cache_fill.sh must refuse unpinned revisions"
    assert "nvcr.io" not in code_only(fill), "NGC images are never handled by the fill job (licence)"


def test_cache_points_every_hf_and_torch_cache_name_at_one_root(tmp_path):
    """An inherited HF_HUB_CACHE or TRANSFORMERS_CACHE (read first by transformers 4.x) bypasses the shared cache."""
    text = (ROOT / "scripts/cache.sh").read_text()
    fn = re.search(r"^hf_cache_env\(\) \{.*?^\}", text, re.S | re.M).group(0)
    shared = "/c/hf"  # a token file here would be readable by every runner
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "HF_HUB_CACHE": "/elsewhere",
        "TRANSFORMERS_CACHE": "/elsewhere",
        "HF_TOKEN_PATH": f"{shared}/token",
    }
    r = subprocess.run(
        ["bash", "-c", '. "$1"; hf_cache_env "$2"; env', "_", _fns_file(tmp_path, fn), shared],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    names = {
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "HF_DATASETS_CACHE",
        "HF_XET_CACHE",
        "HF_TOKEN_PATH",
    }
    got = dict(line.split("=", 1) for line in r.stdout.splitlines() if line.split("=", 1)[0] in names)
    assert got == {
        "HF_HOME": "/c/hf",
        "HF_HUB_CACHE": "/c/hf/hub",
        "HUGGINGFACE_HUB_CACHE": "/c/hf/hub",
        "TRANSFORMERS_CACHE": "/c/hf/hub",
        "HF_DATASETS_CACHE": "/c/hf/datasets",
        "HF_XET_CACHE": "/c/hf/xet",
        "HF_TOKEN_PATH": f"{tmp_path}/.cache/huggingface/token",
    }, r.stderr
    mount = re.search(r"^cache_mount\(\) \{.*?^\}", text, re.S | re.M).group(0)
    assert "hf_cache_env /mnt/cache/hf" in mount and "TORCH_HOME=/mnt/cache/torch" in mount


@pytest.mark.parametrize("bind_ok", [True, False], ids=["bind-mount", "fall-back-link"])
def test_read_only_mode_links_only_marked_fills_and_downloads_the_rest_locally(tmp_path, bind_ok):
    """A bind mount, not a link: a container that mounts only HF_HOME cannot follow a link to /mnt/cache-shared. If
    the bind mount fails, the folder is a link, with one warning."""
    text = (ROOT / "scripts/cache.sh").read_text()
    fns = "\n".join(
        re.search(rf"^{name}\(\) \{{.*?^\}}", text, re.S | re.M).group(0)
        for name in ("cache_link_filled", "cache_mount")
    )
    shared, local = tmp_path / "shared", tmp_path / "cache"
    fns = fns.replace("/mnt/cache-shared", str(shared)).replace("/mnt/cache", str(local))
    a, b, c = "e" * 40, "f" * 40, "d" * 40
    hub = shared / "hf/hub"
    for repo, rev in (("org--a", a), ("org--b", b), ("org--c", "0" * 40)):
        (hub / f"models--{repo}/snapshots/{rev}").mkdir(parents=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "models": {
                    "a": {"repo_id": "org/a", "repo_type": "model", "revision": a},  # marked, snapshot present: linked
                    "b": {"repo_id": "org/b", "repo_type": "model", "revision": b},  # snapshot present, no marker
                    "c": {"repo_id": "org/c", "repo_type": "model", "revision": c},  # marked, another snapshot
                }
            }
        )
    )
    before = sorted(str(p) for p in shared.rglob("*"))
    stub, log = tmp_path / "stub", tmp_path / "calls"
    stub.mkdir()
    write_exe(
        stub,
        "aws",
        f'echo "aws $*" >> "{log}"\n'
        f'case "$*" in "s3 cp s3://b/code/scripts/cache_manifest.json "*) cp "{manifest}" "$4" ;;\n'
        f'  "s3 ls s3://b/cache-fill/markers/") printf "2026-11-08 10:00:00 20 a@{a}\\n2026-11-08 10:00:00 20 c@{c}\\n" ;;\n'
        "esac\n",
    )
    write_exe(stub, "mount.s3files", "exit 0\n")
    # mount records its target (a --bind fails with FAKE_BIND_FAIL); mountpoint answers from that record
    mounts = tmp_path / "mounts"
    write_exe(stub, "mountpoint", f'grep -qxF -- "${{@: -1}}" "{mounts}" 2>/dev/null\n')
    write_exe(stub, "timeout", 'shift; exec "$@"\n')
    write_exe(
        stub,
        "sudo",
        f'echo "sudo $*" >> "{log}"\n'
        f'case "$1" in mount) [ "$2" = --bind ] && [ -n "${{FAKE_BIND_FAIL:-}}" ] && exit 32\n'
        f'                    echo "${{@: -1}}" >> "{mounts}"; exit 0 ;;\n'
        '  umount) exit 0 ;; esac\nexec "$@"\n',
    )
    script = (
        'CACHE_MANIFEST="$2"\nhf_cache_env() { export HF_HOME="$1"; }\n'
        'cache_mode() { echo read-only; }\n. "$1"\ncache_mount\necho "HF_HOME=$HF_HOME PIP=$PIP_CACHE_DIR"\n'
        "cache_mount"
    )
    r = subprocess.run(
        ["bash", "-c", script, "_", _fns_file(tmp_path, fns), f"{tmp_path}/m.json"],
        capture_output=True,
        text=True,
        timeout=30,
        env={
            "PATH": f"{stub}:/usr/bin:/bin",
            "CACHE_FS_ID": "fs-1",
            "BUCKET": "b",
            "PAI_SCRATCH": str(tmp_path / "scratch"),
            "HOME": str(tmp_path),
            **({} if bind_ok else {"FAKE_BIND_FAIL": "1"}),
        },
    )
    calls = log.read_text()
    root = tmp_path / "scratch/pai-cache"
    a_shared, a_local = hub / "models--org--a", root / "hf/hub/models--org--a"
    assert f"mount -t s3files -o ro fs-1:/ {shared}" in calls and "overlay" not in calls, calls
    assert f"HF_HOME={root}/hf PIP={root}/pip" in r.stdout, r.stdout + r.stderr
    assert r.stdout.count("1 filled model(s) linked") == 2, r.stdout + r.stderr  # both calls count the model
    assert sorted(p.name for p in (root / "hf/hub").iterdir()) == ["models--org--a"]
    warning = "WARNING: no read-only bind mount of"
    if bind_ok:
        # a real folder, bound read-only; the second call finds the mount point
        assert a_local.is_dir() and not a_local.is_symlink()
        assert calls.count(f"mount --bind {a_shared} {a_local}") == 1, calls
        assert f"mount -o remount,bind,ro {a_local}" in calls and warning not in r.stderr, calls + r.stderr
    else:
        assert os.readlink(a_local) == str(a_shared)
        assert r.stderr.count(warning) == 1 and "remount" not in calls, r.stderr
    assert sorted(str(p) for p in shared.rglob("*")) == before


# Fake apt-get: --print-uris prints MD5Sum unless Acquire::ForceHash=SHA256 and adds a name that leaves the directory;
# install reuses an archive on a size match, with no hash check.
FAKE_APT = r"""
import hashlib, os, pathlib, sys
argv = sys.argv[1:]
log = open(os.environ["FAKE_APT_LOG"], "a")
opts = {argv[i + 1].split("=", 1)[0]: argv[i + 1].split("=", 1)[1] for i, a in enumerate(argv) if a == "-o"}
arc = pathlib.Path(opts["Dir::Cache::archives"])
skip = {i + 1 for i, a in enumerate(argv) if a == "-o"}
pkgs = [a for i, a in enumerate(argv) if i not in skip and not a.startswith("-") and a not in ("install", "-o")]
repo = pathlib.Path(os.environ["FAKE_REPO"])
files = {f.name.split("_")[0]: f for f in repo.iterdir()}
if "--print-uris" in argv:
    log.write("print-uris " + opts.get("Acquire::ForceHash", "MD5Sum") + "\n")
    for p in pkgs:
        f = files[p.split("=")[0]]
        if not ((arc / f.name).is_file() and (arc / f.name).stat().st_size == f.stat().st_size):
            h = hashlib.sha256(f.read_bytes()).hexdigest() if opts.get("Acquire::ForceHash") == "SHA256" \
                else "MD5Sum:" + hashlib.md5(f.read_bytes()).hexdigest()
            print(f"'http://repo/pool/{f.name}' {f.name} {f.stat().st_size} " + (h if h.startswith("MD5") else "SHA256:" + h))
    print("'http://repo/pool/evil.deb' ../evil.deb 4 SHA256:" + hashlib.sha256(b"evil").hexdigest())
    sys.exit(0)
log.write("install " + " ".join(pkgs) + (" timeout=" + os.environ["FAKE_TIMEOUT"] if os.environ.get("FAKE_TIMEOUT") else "") + "\n")
for p in pkgs:
    f = files[p.split("=")[0]]
    local = arc / f.name
    if local.is_file() and local.stat().st_size == f.stat().st_size:
        log.write(f"used {f.name} {hashlib.sha256(local.read_bytes()).hexdigest()}\n")
    else:
        local.write_bytes(f.read_bytes())
        log.write(f"downloaded {f.name}\n")
sys.exit(int(os.environ.get("FAKE_APT_RC", "0")))
"""


def _apt_box(tmp_path, mounted: bool = True):
    """apt_cached with /mnt/cache and /etc/os-release under tmp_path, and fakes of the system tools."""
    text = (ROOT / "scripts/cache.sh").read_text()
    fn = "\n".join(
        re.search(rf"^{name}\(\) \{{.*?\}}$", text, re.S | re.M).group(0)
        for name in ("_apt_sha256_ok", "_apt_size", "apt_cached")
    )
    mnt, osrel, repo, bindir = tmp_path / "mnt", tmp_path / "os-release", tmp_path / "repo", tmp_path / "bin"
    for d in (mnt, repo, bindir):
        d.mkdir()
    osrel.write_text('ID=ubuntu\nVERSION_ID="22.04"\n')
    fn = fn.replace("/mnt/cache", str(mnt)).replace("/etc/os-release", str(osrel))
    write_exe(bindir, "sudo", 'exec env "$@"\n')
    write_exe(bindir, "mountpoint", f"exit {0 if mounted else 1}\n")
    write_exe(bindir, "dpkg", "echo amd64\n")
    write_exe(bindir, "timeout", 'export FAKE_TIMEOUT="$1"; shift; exec "$@"\n')
    write_exe(bindir, "apt-get", FAKE_APT, shebang=f"#!{sys.executable}\n")
    pkgs = {
        "libcudnn9-cuda-12_9.27.0.42-1_amd64.deb": b"cudnn" * 1000,
        "cuda-nvcc-12-8_12.8.93-1_amd64.deb": b"nvcc" * 700,
    }
    for name, data in pkgs.items():
        (repo / name).write_bytes(data)
    shared = mnt / "apt/ubuntu2204-amd64"
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin:/usr/sbin:/sbin",
        "PAI_SCRATCH": str(tmp_path / "scratch"),
        "FAKE_REPO": str(repo),
        "FAKE_APT_LOG": str(tmp_path / "apt.log"),
    }

    lib = _fns_file(tmp_path, fn)

    def run(mode: str, *args: str, timeout: str = "", rc: int = 0) -> subprocess.CompletedProcess:
        (tmp_path / "apt.log").write_text("")
        # $1 functions, $2 cache mode, $3 APT_TIMEOUT (empty: none), then the apt-get arguments
        return subprocess.run(
            [
                "bash",
                "-c",
                'set -uo pipefail\n. "$1"\nPAI_CACHE_MODE="$2"\n_apt_timeout="$3"\n'
                'shift 3\nif [ -n "$_apt_timeout" ]; then\n'
                '  APT_TIMEOUT="$_apt_timeout" apt_cached --allow-downgrades "$@"\n'
                'else apt_cached --allow-downgrades "$@"; fi',
                "_",
                lib,
                mode,
                timeout,
                *args,
            ],
            env={**env, "FAKE_APT_RC": str(rc)},
            capture_output=True,
            text=True,
            timeout=60,
        )

    return run, shared, pkgs, tmp_path / "apt.log"


def test_apt_cached_writes_back_only_in_writable_mode(tmp_path):
    run, shared, pkgs, log = _apt_box(tmp_path)
    r = run("read-only", "libcudnn9-cuda-12=9.27.0.42-1", "cuda-nvcc-12-8")
    assert r.returncode == 0, r.stderr
    assert not shared.exists() and "0 of 2 file(s) from the cache, 0 written back (read-only)" in r.stderr
    assert "print-uris SHA256" in log.read_text()  # apt prints MD5Sum without Acquire::ForceHash
    shutil.rmtree(tmp_path / "scratch")  # each run is a fresh instance: an empty local archive
    r = run("writable", "libcudnn9-cuda-12=9.27.0.42-1", "cuda-nvcc-12-8")
    assert r.returncode == 0, r.stderr
    assert {p.name: p.read_bytes() for p in shared.iterdir()} == pkgs, "written back under their own names only"
    assert {oct(p.stat().st_mode & 0o777) for p in shared.iterdir()} == {"0o644"}  # root-squashed readers
    assert not (tmp_path / "mnt/apt/evil.deb").exists() and not (tmp_path / "scratch/evil.deb").exists()
    # the next run takes both from the cache, with their own bytes
    shutil.rmtree(tmp_path / "scratch")
    r = run("read-only", "libcudnn9-cuda-12=9.27.0.42-1", "cuda-nvcc-12-8")
    assert r.returncode == 0 and "2 of 2 file(s) from the cache, 0 written back (read-only)" in r.stderr, r.stderr
    used = sorted(l.split()[1:] for l in log.read_text().splitlines() if l.startswith("used "))
    assert used == sorted([n, hashlib.sha256(d).hexdigest()] for n, d in pkgs.items())
    assert "downloaded" not in log.read_text()


def test_apt_cached_never_hands_apt_a_file_whose_hash_differs(tmp_path):
    """apt reuses an archive on a size match alone, so a planted file of the right size is downloaded instead."""
    run, shared, pkgs, log = _apt_box(tmp_path)
    shared.mkdir(parents=True)
    good, bad = sorted(pkgs)
    (shared / good).write_bytes(pkgs[good])
    (shared / bad).write_bytes(b"x" * len(pkgs[bad]))
    for mode in ("read-only", "writable"):
        shutil.rmtree(tmp_path / "scratch", ignore_errors=True)
        r = run(mode, good.split("_")[0], bad.split("_")[0])
        assert (
            r.returncode == 0 and f"1 of 2 file(s) from the cache, {int(mode == 'writable')} written back" in r.stderr
        )
        calls = log.read_text()
        assert f"used {good} {hashlib.sha256(pkgs[good]).hexdigest()}" in calls and f"downloaded {bad}" in calls
        assert (shared / bad).read_bytes() == (b"x" * len(pkgs[bad]) if mode == "read-only" else pkgs[bad]), mode
        assert not list(shared.glob(".put.*")) and not list((tmp_path / "scratch/pai-apt.in").iterdir())


def test_apt_cached_without_the_cache_is_a_plain_install(tmp_path):
    run, shared, pkgs, log = _apt_box(tmp_path, mounted=False)
    r = run("writable", "cuda-nvcc-12-8", timeout="30m")
    assert r.returncode == 0 and "[apt-cache]" not in r.stderr, r.stderr
    assert log.read_text().splitlines() == [
        "install cuda-nvcc-12-8 timeout=30m",
        "downloaded cuda-nvcc-12-8_12.8.93-1_amd64.deb",
    ]
    assert not shared.exists()


def test_apt_cached_returns_apt_s_status_and_writes_nothing_after_a_failure(tmp_path):
    run, shared, pkgs, log = _apt_box(tmp_path)
    r = run("writable", "cuda-nvcc-12-8", rc=100)
    assert r.returncode == 100 and "0 written back" in r.stderr, r.stderr
    assert not shared.exists() or not list(shared.iterdir())


def test_runners_install_nvidia_packages_pinned_through_the_apt_cache():
    """AlpaGym and the Alpamayo export have no apt-get install outside apt_cached."""
    install = re.compile(r"\bapt-get\b[^\n\"]*\binstall -y")  # the command, not a message that names it
    gym = code_only((ROOT / "scripts/run_alpagym.sh").read_text()).replace("\\\n", " ")
    assert not install.search(gym), "AlpaGym: apt-get install outside apt_cached"
    assert 'CUDNN_APT_VER="${CUDNN_APT_VER:-$PIN_CUDNN_APT_VER}"' in gym
    assert 'CUDA_TOOLKIT_APT_VER="${CUDA_TOOLKIT_APT_VER:-$PIN_CUDA_TOOLKIT_APT_VER}"' in gym
    for pkg in (
        "libcudnn9-dev-cuda-12=$CUDNN_APT_VER",
        "libcudnn9-cuda-12=$CUDNN_APT_VER",
        "libcudnn9-headers-cuda-12=$CUDNN_APT_VER",
        "cuda-toolkit-12-8=$CUDA_TOOLKIT_APT_VER",
        "libnccl-dev=$PIN_NCCL_APT_VER",
        "libnccl2=$PIN_NCCL_APT_VER",
    ):
        assert re.search(rf"apt_cached [^\n]*{re.escape(pkg)}", gym), pkg
    for pin in ("PIN_CUDNN_APT_VER", "PIN_CUDA_TOOLKIT_APT_VER", "PIN_NCCL_APT_VER"):  # exact Debian versions
        assert re.fullmatch(r"[0-9][0-9.]*-[0-9]+(\+cuda[0-9.]+)?", pins_env()[pin]), pin
    exp = code_only((ROOT / "scripts/run_alpamayo_export.sh").read_text())
    native = exp[exp.index("native_build() {") :]
    native = native[: native.index("\n}\n")]
    assert 'APT_TIMEOUT="${NATIVE_TIMEOUT_MIN}m" apt_cached' in native and not install.search(native)


def test_buildkit_cache_exports_only_final_image_layers():
    """mode=max would put AlpaSim's NGC dcgm-exporter build stage in the ECR cache; NGC content is never mirrored."""
    exports = [
        (path, line)
        for path in tracked_files("*.sh")
        for line in code_only((ROOT / path).read_text()).splitlines()
        if "--cache-to" in line
    ]
    assert exports, "no --cache-to found"
    for path, line in exports:
        assert "mode=min" in line and "mode=max" not in line, f"{path}: {line.strip()}"


def test_cache_fill_project(full_asm):
    ((lid, p),) = full_asm.resources("PhysicalAiAutoCacheFill", "AWS::CodeBuild::Project").items()
    env = p["Properties"]["Environment"]
    assert env["PrivilegedMode"] is True and env["ComputeType"] == "BUILD_GENERAL1_LARGE"
    # HF_TOKEN: resolved from PhysicalAiAutoBase's secret at run time
    (tok,) = [v for v in env["EnvironmentVariables"] if v["Name"] == "HF_TOKEN"]
    assert tok["Type"] == "SECRETS_MANAGER" and "basehfsecretarn" in cfn.render(tok["Value"]), tok
    assert not [v for v in env["EnvironmentVariables"] if v["Type"] == "PARAMETER_STORE"]
    assert "VpcConfig" not in p["Properties"]
    assert "cache_fill.sh" in json.dumps(p["Properties"]["Source"])
    assert p["Properties"].get("EncryptionKey"), "logs / temp data under the artifacts bucket's KMS key"
    # the fill role reads the Dockerfile helpers
    template = json.dumps(full_asm.templates["PhysicalAiAutoCacheFill"])
    assert "scripts/alpasim_dockerfile.py" in template and "scripts/curator_dockerfile.py" in template


# --- Batch: the NuRec image prefetch, Transfer without docker, capacity queues ----------------------------------------
def _job_def(asm, name):
    jds = [
        r
        for _s, _l, r in asm.all_resources("AWS::Batch::JobDefinition")
        if r["Properties"].get("JobDefinitionName") == name
    ]
    assert len(jds) == 1, name
    return jds[0]["Properties"]


def test_nurec_av_prefetches_the_nurec_images_with_its_execution_role(full_asm):
    from stacks.base_stack import NUREC_REPOS, nurec_pinned_tag

    p = _job_def(full_asm, "pai-auto-nurecavbatch")
    (tp,) = p["EcsProperties"]["TaskProperties"]
    by_name = {c["Name"]: c for c in tp["Containers"]}
    runner, hold = by_name.pop("runner"), by_name.pop("hold")
    assert runner["Essential"] is True
    images = sorted(cfn.render(c["Image"]).rsplit("/", 1)[-1] for c in by_name.values())
    assert images == sorted(f"{r.rsplit('/', 1)[-1]}:{nurec_pinned_tag()}" for r in NUREC_REPOS)
    # the NuRec images are pulled, never started (they wait for a hold container that never completes), so their code
    # never runs with the task role
    assert hold["Essential"] is False and hold["Command"] == ["sleep", "infinity"] and hold["Image"] == pins.UBUNTU_2204
    for c in by_name.values():
        assert c["Essential"] is False and "RepositoryCredentials" not in c
        assert c["DependsOn"] == [{"ContainerName": "hold", "Condition": "COMPLETE"}]
    env = {e["Name"]: e["Value"] for e in runner["Environment"]}
    assert env["NUREC_PREPULLED"] == "1" and env["RUNNER"] == "run_nurec.sh"
    assert "SECRET_ARN" not in env and "NGC_PREPULLED" not in env
    assert not runner.get("DependsOn") and "RepositoryCredentials" not in runner
    assert cfn.render(tp["ExecutionRoleArn"]) != cfn.render(tp["TaskRoleArn"])
    # the execution role reads no secret, and pulls only the NuRec repositories
    stmts = cfn.statements_for_role(full_asm, "PhysicalAiAutoGpuBatch", "NuRecAvExecutionRole")
    assert not [st for st in stmts if any(a.startswith("secretsmanager:") for a in cfn.as_list(st["Action"]))]
    pulls = {
        cfn.render(r)
        for st in stmts
        if "ecr:BatchGetImage" in cfn.as_list(st["Action"])
        for r in cfn.as_list(st["Resource"])
    }
    assert pulls and all(any(r.endswith(f"repository/{repo}") for repo in NUREC_REPOS) for r in pulls), pulls
    assert p["Timeout"]["AttemptDurationSeconds"] <= 6 * 3600


def test_transfer_job_has_no_docker_socket(full_asm):
    p = _job_def(full_asm, "pai-auto-transferbatch")
    assert not p["ContainerProperties"].get("Volumes")
    env = {e["Name"]: e["Value"] for e in p["ContainerProperties"]["Environment"]}
    assert env["SHIM_DOCKER"] == "0" and env["RUNNER"] == "run_transfer.sh"


def test_step_functions_ces_pull_dependent_images_upfront(full_asm):
    """The NGC prefetch only works when the ECS agent pulls images of containers still waiting on dependsOn."""
    ces = full_asm.resources("PhysicalAiAutoGpuBatch", "AWS::Batch::ComputeEnvironment")
    queues = {
        q["Properties"]["JobQueueName"]: q["Properties"]
        for q in full_asm.resources("PhysicalAiAutoGpuBatch", "AWS::Batch::JobQueue").values()
    }
    lts = full_asm.resources("PhysicalAiAutoGpuBatch", "AWS::EC2::LaunchTemplate")
    (prefetch_lt,) = [l for l in lts if l.startswith("GpuBatchPrefetchLt")]
    assert "ECS_PULL_DEPENDENT_CONTAINERS_UPFRONT=true" in json.dumps(lts[prefetch_lt])
    for name in ("pai-auto-gpu-spot", "pai-auto-gpu-ondemand"):
        ce = cfn.render(queues[name]["ComputeEnvironmentOrder"][0]["ComputeEnvironment"])
        ce_lid = re.search(r"\$\{(\w+)\.ComputeEnvironmentArn\}|\$\{(\w+)\}", ce)
        lid = next(g for g in ce_lid.groups() if g)
        assert prefetch_lt in json.dumps(ces[lid]["Properties"]["ComputeResources"]["LaunchTemplate"]), name
    # the CLI / manual queue does not use the prefetch CEs
    for o in queues["pai-auto-gpu"]["ComputeEnvironmentOrder"]:
        assert "Prefetch" not in cfn.render(o["ComputeEnvironment"])


def test_capacity_queues_cancel_only_capacity_blocked_jobs(full_asm):
    queues = {
        q["Properties"]["JobQueueName"]: q["Properties"]
        for _l, q in full_asm.resources("PhysicalAiAutoGpuBatch", "AWS::Batch::JobQueue").items()
    }
    assert set(queues) == {
        "pai-auto-gpu",
        "pai-auto-gpu-spot",
        "pai-auto-gpu-ondemand",
        "pai-auto-transfer-spot",
        "pai-auto-transfer-ondemand",
    }
    assert not queues["pai-auto-gpu"].get("JobStateTimeLimitActions"), "the CLI / manual queue has no time-limit action"
    for name, q in queues.items():
        if name == "pai-auto-gpu":
            continue
        assert len(q["ComputeEnvironmentOrder"]) == 1, name
        (a,) = q["JobStateTimeLimitActions"]
        assert a == {
            "Action": "CANCEL",
            "MaxTimeSeconds": a["MaxTimeSeconds"],
            "State": "RUNNABLE",
            "Reason": "CAPACITY:INSUFFICIENT_INSTANCE_CAPACITY",
        }, (name, a)
        assert 600 <= a["MaxTimeSeconds"] <= 3600, name
        ce = cfn.render(q["ComputeEnvironmentOrder"][0]["ComputeEnvironment"])
        assert ("Spot" in ce) == name.endswith("-spot"), (name, ce)


# --- Step Functions --------------------------------------------------------------------------------------------
def _asl(asm, name: str) -> dict:
    return cfn.state_machines(asm)[name]["asl"]


@pytest.mark.parametrize(
    "machine,stages", [("pai-auto-loop", ["NuRec", "AlpaSim"]), ("pai-auto-transfer", ["Transfer"])]
)
def test_state_machine_capacity_policy(full_asm, machine, stages):
    states = dict(cfn.iter_states(_asl(full_asm, machine)))
    for sid in stages:
        # each submit runs in a Parallel beside its queue's clock; the Parallel catches the job's failure
        spot, od = states[f"{sid}SpotQueue"], states[f"{sid}OnDemandQueue"]
        for t in (states[f"{sid}Spot"], states[f"{sid}OnDemand"]):
            assert t["Resource"].endswith(":states:::batch:submitJob.sync")
            # only Batch API errors are retried, never runner failures (States.TaskFailed)
            for r in t.get("Retry", []):
                assert not {"States.ALL", "States.TaskFailed"} & set(r["ErrorEquals"]), (sid, r)
        for t in (spot, od):
            assert "Retry" not in t
            (c,) = t["Catch"]
            assert c["ErrorEquals"] == ["States.TaskFailed"]
        choice = states[spot["Catch"][0]["Next"]]
        # a capacity cancel (Batch's or the clock's) goes to on-demand; a reclaim goes to the check of its final reason
        assert [(c["StringMatches"], c["Next"]) for c in choice["Choices"]] == [
            (orchestration_stack.CAPACITY_REASON, f"{sid}OnDemandQueue"),
            (orchestration_stack.STALL_REASON, f"{sid}OnDemandQueue"),
            (orchestration_stack.SPOT_RECLAIM_REASON, f"{sid}SpotFinalReason"),
        ]
        assert choice["Default"] == f"{sid}Failed"
        assert states[f"{sid}SpotFinalReason"]["Next"] == f"{sid}SpotReclaimed?"
        final = states[f"{sid}SpotReclaimed?"]
        assert final["Choices"][0]["Next"] == f"{sid}OnDemandQueue" and final["Default"] == f"{sid}Failed"
        od_choice = states[od["Catch"][0]["Next"]]
        assert [c["Next"] for c in od_choice["Choices"]] == [f"{sid}OnDemandAttemptsLeft"] * 2
        left = states[f"{sid}OnDemandAttemptsLeft"]
        assert left["Choices"][0]["NumericLessThan"] == len(orchestration_stack.CAPACITY_BACKOFF_S)
        assert left["Default"] == f"{sid}CapacityExhausted"
        assert states[f"{sid}Wait"]["SecondsPath"] == f"$.{sid}Tries.wait"


def _batch_cause(final: str, *attempt_reasons: str) -> str:
    """The Cause of a failed submitJob.sync: the job JSON with its attempts and final StatusReason (the last attempt's,
    or that of a cancel before any attempt)."""
    attempts = [{"Container": {"ExitCode": 1}, "StatusReason": r} for r in attempt_reasons]
    return json.dumps({"Attempts": attempts, "JobName": "nurec-run", "Status": "FAILED", "StatusReason": final})


def _get(doc: dict, path: str):
    for k in path.removeprefix("$.").split("."):
        doc = doc[k]  # a KeyError = the runtime error of a missing path
    return doc


def _condition(c: dict, doc: dict) -> bool:
    """The ASL Choice rules that the capacity states use: Or, And, IsPresent, StringMatches."""
    if "Or" in c:
        return any(_condition(x, doc) for x in c["Or"])
    if "And" in c:
        return all(_condition(x, doc) for x in c["And"])
    if "IsPresent" in c:
        try:
            _get(doc, c["Variable"])
            return c["IsPresent"]
        except KeyError:
            return not c["IsPresent"]
    pattern = c["StringMatches"]  # any other rule fails here: the walk does not model it
    return re.fullmatch(".*".join(map(re.escape, pattern.split("*"))), _get(doc, c["Variable"]), re.S) is not None


def _route(states: dict, sid: str, cause: str) -> str:
    """Walk the Choice and Pass states from the Spot catch to the state that acts on the failed Spot job."""
    catch = states[f"{sid}SpotQueue"]["Catch"][0]
    doc = {catch["ResultPath"].removeprefix("$."): {"Error": "States.TaskFailed", "Cause": cause}}
    name = catch["Next"]
    while name not in (f"{sid}OnDemandQueue", f"{sid}Failed"):
        st = states[name]
        if st["Type"] == "Choice":
            name = next((r["Next"] for r in st["Choices"] if _condition(r, doc)), st["Default"])
            continue
        assert st["Type"] == "Pass", (name, st)
        out = {}
        for key, value in st["Parameters"].items():
            m = re.fullmatch(r"States\.StringToJson\((\$[\w.]+)\)", value)
            out[key.removesuffix(".$")] = json.loads(_get(doc, m[1])) if m else _get(doc, value)
        doc[st["ResultPath"].removeprefix("$.")] = out
        name = st["Next"]
    return name


RECLAIM = "Host EC2 (instance i-0123456789abcdef0) terminated."
RUNNER_EXIT = "Essential container in task exited"


@pytest.mark.parametrize(
    "cause,want",
    [
        # attempt 1 reclaimed, attempt 2 failed in the runner: the runner error, no billed on-demand run
        (_batch_cause(RUNNER_EXIT, RECLAIM, RUNNER_EXIT), "Failed"),
        # every attempt reclaimed: the Batch retries could not save it
        (_batch_cause(RECLAIM, RECLAIM, RECLAIM), "OnDemandQueue"),
        # a capacity cancel (no attempt)
        (_batch_cause("CAPACITY:INSUFFICIENT_INSTANCE_CAPACITY"), "OnDemandQueue"),
    ],
)
def test_only_a_final_spot_reclaim_goes_to_on_demand(full_asm, cause, want):
    for machine, sid in (("pai-auto-loop", "NuRec"), ("pai-auto-stage-nurec", "Nurec")):
        states = dict(cfn.iter_states(_asl(full_asm, machine)))
        assert _route(states, sid, cause) == f"{sid}{want}", machine


@pytest.mark.parametrize(
    "stack,machine,sid",
    [
        ("PhysicalAiAutoOrchestration", "pai-auto-loop", "NuRec"),
        ("PhysicalAiAutoOrchestration", "pai-auto-transfer", "Transfer"),
        ("PhysicalAiAutoOrchestration", "pai-auto-stage-nurec", "Nurec"),
        ("PhysicalAiAutoSearch", "pai-auto-embed", "Embed"),
    ],
)
def test_a_job_that_cannot_start_moves_on_without_the_batch_reason(full_asm, stack, machine, sid):
    """Batch leaves the reason empty when Spot requests fail, so the queue's time limit never acts. The clock beside
    each submit reads job states only. A job that started stays with its .sync submit."""
    states = dict(cfn.iter_states(cfn.state_machines(full_asm, stack)[machine]["asl"]))
    tick = stage_machine.CLOCK_TICK_S
    for q, wait in (("Spot", SPOT_CAPACITY_WAIT), ("OnDemand", ONDEMAND_CAPACITY_WAIT)):
        p, wait_s = f"{sid}{q}", int(wait.to_seconds())
        par, submit = states[f"{p}Queue"], states[f"{sid}{q}"]
        assert [b["StartAt"] for b in par["Branches"]] == [p, f"{p}Clock"] and submit["End"]
        assert par["Next"] == f"{sid}Done" and par["ResultSelector"]["JobId.$"] == "$[0].JobId"
        # the job of this submit: its name in its queue, and the running jobs of that queue
        job, running = states[f"{p}JobState"], states[f"{p}QueueState"]
        assert states[f"{p}Clock"]["Assign"]["job.$"] == submit["Parameters"]["JobName.$"]
        assert job["Arguments"] == {
            "JobQueue": submit["Parameters"]["JobQueue"],
            "Filters": [{"Name": "JOB_NAME", "Values": ["{% $job %}"]}],
        }
        assert running["Arguments"] == {
            "JobQueue": submit["Parameters"]["JobQueue"],
            "JobStatus": "RUNNING",
            "MaxResults": 1,
        }
        assert "StatusReason" not in json.dumps(par["Branches"][1])
        assert running["Assign"]["idle"] == "{% $count($states.result.JobSummaryList) > 0 ? 0 : $idle + 1 %}"
        stalled = states[f"{p}Stalled?"]
        assert [(c["Condition"], c["Next"]) for c in stalled["Choices"]] == [
            ("{% $count($waiting) = 0 %}", f"{p}ClockOff"),
            (f"{{% $idle >= {wait_s // tick} %}}", f"{p}Cancel"),
        ]
        assert stalled["Default"] == f"{p}Tick" and wait_s % tick == 0  # the cancel comes at the queue's wait
        assert states[f"{p}Cancel"]["Resource"].endswith(":states:::aws-sdk:batch:terminateJob")
        for st in (job, running, states[f"{p}Cancel"]):  # a failed read or cancel ends the clock, never the job
            assert st["Catch"] == [{"ErrorEquals": ["States.ALL"], "Next": f"{p}ClockOff"}]
    assert _route(states, sid, _batch_cause(states[f"{sid}SpotCancel"]["Arguments"]["Reason"])) == f"{sid}OnDemandQueue"
    assert _route(states, sid, _batch_cause(RUNNER_EXIT, RUNNER_EXIT)) == f"{sid}Failed"


def test_the_cli_knows_the_states_of_every_capacity_clock(full_asm):
    """A follow prints a clock's wait once by sfn.py's clock state names (the CLI cannot import stage_machine)."""
    clocks = 0
    for stack in full_asm.templates:
        for machine, sm in cfn.state_machines(full_asm, stack).items():
            states, clock = list(cfn.iter_states(sm["asl"])), set()
            for _n, st in states:
                subs = [
                    any(s.get("Resource", "").endswith(":batch:submitJob.sync") for s in b["States"].values())
                    for b in st.get("Branches") or []
                ]
                clock |= {
                    n
                    for b, sub in zip(st.get("Branches") or [], subs)
                    if any(subs) and not sub
                    for n, _s in cfn.iter_states(b)
                }
            assert {n for n, _s in states if cli_sfn.clock_state(n)} == clock, (stack, machine)
            clocks += bool(clock)
    assert clocks > 5, clocks


def test_loop_runs_nurec_then_own_scene_alpasim(full_asm):
    states = dict(cfn.iter_states(_asl(full_asm, "pai-auto-loop")))
    assert states["NuRecDone"]["Next"] == "AlpaSimInit"
    # NuRecAvBatch is a multi-container (ecsProperties) job: the overrides must name its runner container
    nurec = states["NuRecSpot"]["Parameters"]
    assert "ContainerOverrides" not in nurec
    (tp,) = nurec["EcsPropertiesOverride"]["TaskProperties"]
    (c,) = tp["Containers"]
    jd = _job_def(full_asm, "pai-auto-nurecavbatch")
    runner = [x["Name"] for x in jd["EcsProperties"]["TaskProperties"][0]["Containers"] if x["Essential"]]
    assert [c["Name"]] == runner
    sim = (ROOT / "scripts/run_alpasim.sh").read_text()
    # the folder of NUREC_RUN, of either form (scripts/run_paths.sh), then its USDZ
    assert 'pai_find_run artifacts nurec "$NUREC_RUN" "$BUCKET"' in sim and '"s3://$BUCKET/${NR_DIR}output/"' in sim, (
        "run_alpasim.sh resolves NUREC_RUN to the NuRec USDZ"
    )


def test_transfer_map_tolerates_single_clip_failures(full_asm):
    m = _asl(full_asm, "pai-auto-transfer")["States"]["TransferClips"]
    (clip,) = [s for s in m["ItemProcessor"]["States"].values() if s["Type"] == "Parallel"]
    assert clip["Catch"][0]["ErrorEquals"] == ["States.ALL"]


def test_orchestration_iam_is_scoped_to_named_job_definitions(full_asm):
    tmpl = full_asm.templates["PhysicalAiAutoOrchestration"]
    batch_actions = set()
    # the contract's queues and job definitions, the library Report job's (one name for both) or the Outer loop's
    named = (
        r":(job-queue/\$\{SsmParameterValue.+\}|job-definition/\$\{SsmParameterValue.+\}(:\*)?|"
        r"job-(queue|definition)/pai-auto-alpasim-library-report(:\*)?|job-definition/pai-auto-flywheel-outer(:\*)?)$"
    )
    for lid, _r, st in cfn.iter_policy_statements(tmpl):
        acts = [a for a in cfn.as_list(st["Action"]) if a.startswith("batch:")]
        batch_actions |= set(acts)
        for r in map(cfn.render, cfn.as_list(st["Resource"])):
            if "batch:SubmitJob" in acts:
                assert re.search(named, r), r
                assert not r.endswith("job-definition/*"), f"{lid}: SubmitJob on every job definition"
            if "batch:TerminateJob" in acts:
                assert r.endswith(":job/*"), r
            if "batch:TagResource" in acts:  # the job that is made, and the queue and job definition of the submit
                assert r.endswith(":job/*") or re.search(named, r), r
    # DescribeJobs (.sync polls) and ListJobs (the capacity clock) have no resource-level scoping.
    # TagResource: SubmitJob with cost-allocation Tags, keys limited by aws:TagKeys
    assert batch_actions == {
        "batch:SubmitJob",
        "batch:TerminateJob",
        "batch:DescribeJobs",
        "batch:ListJobs",
        "batch:TagResource",
    }, batch_actions


def test_teardown_stops_orchestration_and_cache_fill_first():
    """Running executions resubmit GPU jobs and builds write to the bucket, so they stop before the Batch jobs."""
    text = (ROOT / "bin/teardown.sh").read_text()
    stop_e, stop_b = text.index("stepfunctions stop-execution"), text.index("codebuild stop-build")
    first_cancel = text.index("batch terminate-job")
    assert stop_e < first_cancel and stop_b < first_cancel
    assert "PhysicalAiAutoOrchestration PhysicalAiAutoCacheFill" in text  # in STACK_ORDER_GPU


def test_teardown_stops_the_data_lake_machines(full_asm):
    text = (ROOT / "bin/teardown.sh").read_text()
    for stack in ("PhysicalAiAutoIngest", "PhysicalAiAutoSearch"):
        names = set(cfn.state_machines(full_asm, stack))
        line = re.search(rf'has {stack} && LAKE_SFN="(?:\$LAKE_SFN )?([a-z -]+)"', text)
        assert (set(line.group(1).split()) if line else set()) == names, stack


def test_pipeline_scripts_never_start_work_in_dry_run():
    assert 'exec "${PYTHON:-python3}" -I bin/cache_fill.py' in (ROOT / "bin/cache-fill.sh").read_text()
    for path, dry_check, write in (
        ("bin/pipeline-run.sh", 'if [ "${DRY_RUN:-0}" = 1 ]; then', "start-execution --state-machine-arn"),
        ("bin/cache_fill.py", "    if dry:\n        return 0\n", '"codebuild", "start-build"'),
    ):
        text = (ROOT / path).read_text()
        assert path.endswith(".sh") or text.count(write) == 1, f"{path}: one start-build call"
        assert text.index(dry_check) < text.index(write), f"{path}: DRY_RUN must be checked before the AWS write"


# --- NVIDIA DCGM / dcgm-exporter kept out of the AlpaSim image (scripts/alpasim_dockerfile.py) ---------------------
# A synthetic Dockerfile shaped like AlpaSim's at ALPASIM_REF; no upstream text is copied.
_DCGM_DOCKERFILE = (
    """\
# build: docker build -t alpasim-base .
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04 AS base-amd64
FROM nvcr.io/nvidia/pytorch:25.08-py3 AS base-arm64
FROM nvcr.io/nvidia/k8s/dcgm-exporter:4.4.1-4.6.0-ubuntu22.04@sha256:"""
    + "b7" * 32
    + """ AS dcgm-exporter
ARG TARGETARCH
FROM base-${TARGETARCH}

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
COPY --from=dcgm-exporter /usr/bin/dcgm-exporter /usr/bin/dcgm-exporter
COPY --from=dcgm-exporter /etc/dcgm-exporter /etc/dcgm-exporter
RUN printf '%s\\n' \\
    'DCGM_FI_DEV_FB_TOTAL, gauge, total framebuffer' \\
    >> /etc/dcgm-exporter/default-counters.csv

RUN apt-get update && apt-get install -y \\
    git \\
    prometheus-process-exporter \\
    datacenter-gpu-manager-4-cuda12 \\
    && dcgm_lib="$(find /usr/lib /lib -name libdcgm.so.4 -print -quit)" \\
    && ln -sf "$dcgm_lib" "$(dirname "$dcgm_lib")/libdcgm.so" \\
    && ldconfig \\
    && rm -rf /var/lib/apt/lists/*
COPY . /repo
"""
)


def _alpasim_dockerfile(tmp_path, text, cmd="strip"):
    path = tmp_path / "Dockerfile"
    path.write_text(text)
    r = run_python("-I", ROOT / "scripts/alpasim_dockerfile.py", cmd, path, capture_output=True, text=True, timeout=30)
    return r, path.read_text()


def test_alpasim_dockerfile_strip_removes_dcgm(tmp_path):
    r, out = _alpasim_dockerfile(tmp_path, _DCGM_DOCKERFILE)
    assert r.returncode == 0 and r.stdout.strip() == "stripped", r.stderr
    assert "dcgm" not in out.lower().replace("# build", "")
    for kept in (
        "FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04 AS base-amd64",
        "FROM base-${TARGETARCH}",
        "COPY --from=ghcr.io/astral-sh/uv:latest",
        "    prometheus-process-exporter \\\n    && ldconfig \\",
        "COPY . /repo",
    ):
        assert kept in out, kept
    r2, _ = _alpasim_dockerfile(tmp_path, out, "check")
    assert r2.returncode == 0
    # idempotent: a second strip changes nothing
    r3, out3 = _alpasim_dockerfile(tmp_path, out)
    assert r3.stdout.strip() == "unchanged" and out3 == out


def test_alpasim_dockerfile_fails_closed_on_unknown_layout(tmp_path):
    text = _DCGM_DOCKERFILE + 'ENV DCGM_EXPORTER_LISTEN=":9400"\n'
    r, out = _alpasim_dockerfile(tmp_path, text)
    assert r.returncode == 2 and "unexpected DCGM reference" in r.stderr and out == text  # nothing written
    r, _ = _alpasim_dockerfile(tmp_path, _DCGM_DOCKERFILE, "check")
    assert r.returncode == 1


def test_alpasim_dockerfile_detects_the_dcgm_package_alone(tmp_path):
    text = (
        "FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04\nRUN apt-get update && apt-get install -y \\\n    git \\\n"
        "    datacenter-gpu-manager-4-cuda12 \\\n    && rm -rf /var/lib/apt/lists/*\n"
    )
    r, _ = _alpasim_dockerfile(tmp_path, text, "check")
    assert r.returncode == 1
    r, out = _alpasim_dockerfile(tmp_path, text)
    assert (
        r.returncode == 0
        and r.stdout.strip() == "stripped"
        and "datacenter-gpu-manager" not in out
        and "    git \\" in out
    )


def test_alpasim_dockerfile_rejects_dcgm_on_a_shared_line(tmp_path):
    """Removing the whole physical line would also drop the other packages on it: fail closed."""
    text = _DCGM_DOCKERFILE.replace(
        "    datacenter-gpu-manager-4-cuda12 \\\n", "    curl datacenter-gpu-manager-4-cuda12 \\\n"
    )
    r, out = _alpasim_dockerfile(tmp_path, text)
    assert r.returncode == 2 and "shares a line" in r.stderr and out == text


def test_alpasim_builds_strip_dcgm_and_tag_the_variant():
    """Licence: the stripped image has its own tag, so an image with dcgm-exporter is never reused for it. AlpaGym's
    build, which it cannot strip, stops on DCGM."""
    suffix = load_module("alpasim_dockerfile", ROOT / "scripts/alpasim_dockerfile.py").STRIPPED_TAG_SUFFIX
    sim = (ROOT / "scripts/run_alpasim.sh").read_text()
    assert (
        sim.index("git checkout -q -- Dockerfile")
        < sim.index('git checkout -q "$ALPASIM_REF"')
        < sim.index("python3 /tmp/alpasim_dockerfile.py strip Dockerfile")
        < sim.index("docker buildx build")
    )
    assert f"DCGM_TAG_SUFFIX={suffix}" in sim
    fill = (ROOT / "scripts/cache_fill.sh").read_text()
    assert (
        fill.index('strip "$WORK/alpasim/Dockerfile"')
        < fill.index('tag="${ref:0:12}$suffix$ALPASIM_PATCH_TAG"')
        < fill.index("docker buildx build")
    )
    assert f"suffix={suffix}" in fill
    desk = (ROOT / "scripts/desktop_setup.sh").read_text()
    assert 'python3 /opt/alpasim_dockerfile.py strip "$UH/alpasim/Dockerfile"' in desk
    assert f"DCGM_TAG_SUFFIX={suffix}" in desk and "TAG=${ALPASIM_REF:0:12}$DCGM_TAG_SUFFIX$PATCH_TAG" in desk
    gym = (ROOT / "scripts/run_alpagym.sh").read_text()
    assert "python3 /tmp/alpasim_dockerfile.py check /tmp/alpasim-gym.Dockerfile" in gym
    assert "cannot read AlpaGym's alpasim-grpc revision" in gym  # an unparseable revision fails closed


def test_a_local_alpasim_image_with_dcgm_is_removed_without_running_it():
    """Licence: an image with dcgm-exporter, or one that cannot be checked, is removed; the check never starts it."""
    sim = (ROOT / "scripts/run_alpasim.sh").read_text()
    i = sim.index("contains NVIDIA dcgm-exporter (older build) — removing it")
    assert sim.index('CACHE_TAG="$(git rev-parse') < i < sim.index("docker buildx build")
    gym = (ROOT / "scripts/run_alpagym.sh").read_text()
    j = gym.index("contains NVIDIA dcgm-exporter (or cannot be checked) — removing it")
    assert gym.index('LOCAL_IMG="alpasim-base:$ALPASIM_VER"') < j < gym.index('ECR_URI=""; PULLED=0')
    for path in ("scripts/run_alpasim.sh", "scripts/run_alpagym.sh", "bin/desktop.sh"):
        text = (ROOT / path).read_text()
        assert "docker create --entrypoint /pai-no-exec" in text and "dcgm-exporter' -c" not in text, path


# --- Cosmos Curator image cache (ECR pai-auto/cache/cosmos-curate, scripts/curator_dockerfile.py) ---------------------
CURATOR = ROOT / "scripts/curator_dockerfile.py"
CURATOR_ENTRY = MANIFEST["curator_images"]["run_curate"]
CURATOR_PINNED = f"{CURATOR_ENTRY['base']}@{CURATOR_ENTRY['base_digest']}"
# The shape of upstream's rendered Dockerfile
_CURATOR_DOCKERFILE = f"""# syntax=docker/dockerfile:1
# Dockerfile template
ARG DEBIAN_FRONTEND=noninteractive
FROM {CURATOR_ENTRY["base"]} AS wheels-builder
RUN curl -fsSL https://pixi.sh/install.sh | sh
FROM {CURATOR_ENTRY["base"]} AS main
RUN apt-get update \\
    # a comment inside the continuation
    && apt-get install -y ca-certificates
COPY --from=wheels-builder /opt/pixi/bin/pixi /usr/local/bin/pixi
RUN --mount=type=bind,from=wheels-builder,source=/wheels-ready,target=/tmp/w \\
    --mount=type=cache,id=pixi-nvidia-wheels,target=/pixi-cache,readonly true
"""


def _curator(*args):
    return run_python("-I", CURATOR, *args, capture_output=True, text=True, timeout=30)


def test_curator_manifest_entry_is_pinned():
    """Built FROM nvidia/cuda, the Deep Learning Container License image that may live in a private ECR."""
    assert re.fullmatch(r"[0-9a-f]{40}", CURATOR_ENTRY["commit"])
    assert re.fullmatch(r"nvcr\.io/nvidia/cuda:[\w.-]+", CURATOR_ENTRY["base"])
    assert CURATOR_ENTRY["ref"] == script_default("scripts/run_curate.sh", "CURATOR_REF")


def test_curator_dockerfile_pins_the_base_and_refuses_other_images(tmp_path):
    m, df = _manifest_file(tmp_path), tmp_path / "Dockerfile"
    df.write_text(_CURATOR_DOCKERFILE)
    r = _curator("pin", str(df), m, "run_curate")
    assert (r.returncode, r.stdout.strip()) == (0, "pinned"), r.stderr
    out = df.read_text()
    assert out.count(f"FROM {CURATOR_PINNED} AS ") == 2 and "# syntax=" not in out
    assert out.replace(f"{CURATOR_PINNED}", CURATOR_ENTRY["base"]) == _CURATOR_DOCKERFILE.split("\n", 1)[1]
    # another image by FROM, COPY --from or RUN --mount from=: refused, nothing written
    for bad in (
        "FROM nvcr.io/nvidia/k8s/dcgm-exporter:4.4.1 AS dcgm\n",
        "COPY --from=nvcr.io/nvidia/pytorch:25.08 /a /b\n",
        "RUN --mount=type=bind,from=python:3.12,target=/x true\n",
        "FROM $BASE AS x\n",
    ):
        df.write_text(_CURATOR_DOCKERFILE + bad)
        r = _curator("pin", str(df), m, "run_curate")
        assert r.returncode == 2 and df.read_text() == _CURATOR_DOCKERFILE + bad, (bad, r.stderr)


def test_curator_cache_tag_is_the_stacks_tag(tmp_path):
    """The runner and the fill compute the tag with the helper; another release or a moved release tag gets none."""
    from stacks.base_stack import curator_pinned_tags

    m = _manifest_file(tmp_path)
    r = _curator("tag", m, CURATOR_ENTRY["ref"], CURATOR_ENTRY["commit"])
    assert r.returncode == 0 and [r.stdout.strip()] == curator_pinned_tags(), r.stderr
    assert _curator("tag", m, "v0.0.1", CURATOR_ENTRY["commit"]).returncode == 1
    assert _curator("tag", m, CURATOR_ENTRY["ref"], "0" * 40).returncode == 1


def test_curator_commit_of_a_pinned_release(tmp_path):
    """Exit 1 for another ref (the runner warns and builds it), 2 for an unreadable manifest (the runner stops)."""
    m = _manifest_file(tmp_path)
    r = _curator("commit", m, CURATOR_ENTRY["ref"])
    assert (r.returncode, r.stdout.strip()) == (0, CURATOR_ENTRY["commit"]), r.stderr
    r = _curator("commit", m, "v0.0.1")
    assert (r.returncode, r.stdout) == (1, "")
    assert _curator("commit", str(tmp_path / "missing.json"), CURATOR_ENTRY["ref"]).returncode == 2


def test_curator_image_repository(full_asm):
    from stacks.base_stack import curator_pinned_tags

    (repo,) = [
        r
        for r in full_asm.resources("PhysicalAiAutoBase", "AWS::ECR::Repository").values()
        if r["Properties"]["RepositoryName"] == "pai-auto/cache/cosmos-curate"
    ]
    p = repo["Properties"]
    assert p["ImageTagMutability"] == "IMMUTABLE" and p["ImageScanningConfiguration"] == {"ScanOnPush": True}
    rules = json.loads(p["LifecyclePolicy"]["LifecyclePolicyText"])["rules"]
    assert (
        rules[0]["selection"]["tagPatternList"] == curator_pinned_tags() and rules[0]["selection"]["countNumber"] == 1
    )


def test_the_code_names_the_ecr_caches_of_the_stack(full_asm):
    """CKV_AWS_136: the caches are KMS-encrypted, so they have their own names; another name is a silent cache miss
    and a failed push."""
    ingest = full_asm.resources("PhysicalAiAutoIngest", "AWS::ECR::Repository").values()
    assert [r["Properties"]["RepositoryName"] for r in ingest] == [pins.CAPTION_IMAGE_REPO]
    assert all(r["Properties"]["EncryptionConfiguration"] == {"EncryptionType": "KMS"} for r in ingest)
    repos = full_asm.resources("PhysicalAiAutoBase", "AWS::ECR::Repository").values()
    assert all(r["Properties"]["EncryptionConfiguration"] == {"EncryptionType": "KMS"} for r in repos)
    # a schema ID (pai-auto/<name>/v<N>) names a file format, not a repository
    named = {
        m
        for path in ("scripts/*.sh", "bin/*.sh", "pipeline_cli/*.py")
        for f in tracked_files(path)
        for m in re.findall(r"(?<![/\w])pai-auto/[a-z0-9][a-z0-9/-]*[a-z0-9]", code_only((ROOT / f).read_text()))
        if not re.search(r"/v\d+$", m)
    }
    assert named == {r["Properties"]["RepositoryName"] for r in repos}


def test_curator_fill_renders_with_a_rich_that_loads_console_only_on_request(tmp_path):
    """The fill calls image_app.build without upstream's CLI, which imports rich.console first."""
    fill = (ROOT / "scripts/cache_fill.sh").read_text()
    start = fill.index('"$WORK/curator-venv/bin/python" -I -c \'') + len('"$WORK/curator-venv/bin/python" -I -c \'')
    snippet = fill[start : fill.index('\' "$src" "$df"', start)]
    site, src = tmp_path / "site", tmp_path / "src"
    (site / "rich").mkdir(parents=True)
    (site / "rich" / "__init__.py").write_text("")
    (site / "rich" / "console.py").write_text("class Console:\n    pass\n")
    app = src / "cosmos_curate" / "client" / "image_cli"
    app.mkdir(parents=True)
    for d in (src / "cosmos_curate", src / "cosmos_curate" / "client", app):
        (d / "__init__.py").write_text("")
    (app / "image_app.py").write_text(
        "import rich\n\n\ndef build(curator_path, dockerfile_output_path, dry_run):\n"
        "    rich.console.Console()\n    open(dockerfile_output_path, 'w').write('FROM base\\n')\n"
    )
    df = tmp_path / "out.Dockerfile"
    r = run_python("-c", snippet, src, df, env={**os.environ, "PYTHONPATH": str(site)}, capture_output=True, text=True)
    assert r.returncode == 0 and df.read_text() == "FROM base\n", r.stderr


def test_curator_fill_and_runner_order():
    """The fill pushes only after the commit check and the base pin. The runner reads the NGC key only on a miss and
    never pushes."""
    fill = code_only((ROOT / "scripts/cache_fill.sh").read_text())
    f = fill[fill.index("fill_curator() {") :]
    assert (
        f.index('git clone -q --depth 1 --branch "$ref"')
        < f.index('rev-parse HEAD)" = "$commit"')
        < f.index("dry_run=True")
        < f.index('curator_dockerfile.py" pin "$df"')
        < f.index("--push")
    )
    cur = code_only((ROOT / "scripts/run_curate.sh").read_text())
    assert "docker push" not in cur and "PutImage" not in cur
    assert (
        cur.index('git clone --depth 1 --branch "$CURATOR_REF"')
        < cur.index("curator_dockerfile.py commit")
        < cur.index('[ "$CURATOR_HEAD" = "$PINNED_COMMIT" ]')
        < cur.index("submodule update")
        < cur.index("curator_dockerfile.py tag")
        < cur.index("docker pull")
        < cur.index('if [ "$IMAGE_SOURCE" = build ]')
        < cur.index("get-secret-value")
        < cur.index("cosmos-curate image build")
    )


def test_nurec_manifest_entry_is_pinned():
    e = pins.cache_manifest()["nurec_images"]
    assert e["commit"] == pins.value("NUREC_SRC_REF") and re.fullmatch(r"[0-9a-f]{40}", e["commit"])
    assert e["dev_deps"] == f"ghcr.io/nvidia/nurec/nurec_dev_deps:{e['release']}"
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", e["dev_deps_digest"])
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", e["run_base_digest"])


def test_nurec_image_repositories(full_asm):
    """No repository policy: no other account reads them."""
    from stacks.base_stack import NUREC_REPOS, nurec_pinned_tag

    repos = {
        r["Properties"]["RepositoryName"]: r["Properties"]
        for r in full_asm.resources("PhysicalAiAutoBase", "AWS::ECR::Repository").values()
    }
    for name in NUREC_REPOS:
        p = repos[name]
        assert p["ImageTagMutability"] == "IMMUTABLE" and p["ImageScanningConfiguration"] == {"ScanOnPush": True}
        assert "RepositoryPolicyText" not in p
        rules = json.loads(p["LifecyclePolicy"]["LifecyclePolicyText"])["rules"]
        assert rules[0]["selection"]["tagPatternList"] == [nurec_pinned_tag()]
    assert nurec_pinned_tag() == pins.value("NUREC_SRC_REF")[:12]


def test_nurec_fill_order():
    """The build comes after the commit and run-base checks, has no GPU or token, and pushes only to this account."""
    fill = code_only((ROOT / "scripts/cache_fill.sh").read_text())
    f = fill[fill.index("fill_nurec() {") : fill.index("\n}\n", fill.index("fill_nurec() {"))]
    assert (
        f.index("unset HF_TOKEN")
        < f.index("aws ecr describe-images")
        < f.index('git clone -q --branch "$release"')
        < f.index('rev-parse HEAD)" = "$commit"')
        < f.index('digest = \\"$base\\"')
        < f.index('BASE_IMAGE="$deps@$digest"')
        < f.index("build --output_groups=+tarball")
        < f.index('docker push -q "$reg/$repo:$tag"')
    )
    assert "--gpus" not in f and "HF_TOKEN=" not in f and "--env HF_TOKEN" not in f


# FILL=nurec fakes: git clones a checkout that names the pinned run base, docker logs each call and whether HF_TOKEN
# is set, and its Bazel run writes the two tarballs into the checkout (--workdir)
_NUREC_GIT = """case "$1" in
  clone) for d; do :; done; mkdir -p "$d/deps/docker"; printf 'digest = "%s"\\n' "$FAKE_BASE" > "$d/MODULE.bazel"
    echo 'ARG BASE_IMAGE' > "$d/deps/docker/Dockerfile-dev.build" ;;
  -C) echo "$FAKE_COMMIT" ;;
esac
"""
_NUREC_DOCKER = """echo "docker $* token-env:${HF_TOKEN+HF_TOKEN}" >> "$CALLS"
if [ "$1" = run ]; then
  for a; do [ "${prev:-}" = --workdir ] && w=$a; prev=$a; done
  for t in load_run_image_oci apps/load_nurec_tools_image_oci; do
    mkdir -p "$w/bazel-bin/$t" && touch "$w/bazel-bin/$t/tarball.tar"
  done
fi
[ "$1" != login ] || cat > /dev/null
"""
_NUREC_AWS = """case "$*" in
  "sts get-caller-identity"*) echo 123456789012 ;;
  "ecr get-login-password"*) echo ecr-password ;;
  "ecr describe-images"*) echo "An error occurred (ImageNotFoundException)" >&2; exit 254 ;;
  *) exec "{real}" "$@" ;;
esac
"""


def test_the_nurec_build_shares_no_network_with_the_build_container(tmp_path):
    """On the default bridge network the build steps cannot reach the build container's Docker API or 127.0.0.1. The
    ECR login comes only after the Bazel build."""
    env, s3, _ = fake_aws_cli(tmp_path)
    fakebin, wrap, calls = tmp_path / "fakebin", tmp_path / "wrap", tmp_path / "calls.log"
    wrap.mkdir()
    write_exe(fakebin, "python3", f'exec "{sys.executable}" "$@"\n')
    write_exe(fakebin, "git", _NUREC_GIT)
    write_exe(fakebin, "docker", _NUREC_DOCKER)
    write_exe(fakebin, "chown", "exit 0\n")
    write_exe(wrap, "aws", _NUREC_AWS.format(real=fakebin / "aws"))
    code = s3 / "art" / "code/scripts"
    code.mkdir(parents=True)
    (code / "pins.env").write_text(pins.env_file())
    (code / "cache_manifest.json").write_text(pins.GENERATED["cache_manifest.json"]())
    e = MANIFEST["nurec_images"]
    r = subprocess.run(
        ["bash", str(ROOT / "scripts/cache_fill.sh")],
        env={
            **env,
            "PATH": f"{wrap}:{fakebin}:/usr/bin:/bin",
            "HOME": str(tmp_path / "home"),
            "BUCKET": "art",
            "FILL": "nurec",
            "AWS_REGION": "us-east-2",
            "CODEBUILD_SRC_DIR": str(tmp_path / "src"),
            "HF_TOKEN": "hf_" + "t" * 34,
            "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI": "/v2/credentials/fake",
            "CALLS": str(calls),
            "FAKE_COMMIT": e["commit"],
            "FAKE_BASE": e["run_base_digest"],
        },
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0 and "[nurec] pushed pai-auto/cache/nurec-tools:" in r.stdout, r.stdout + r.stderr
    docker = [line.split() for line in calls.read_text().splitlines()]
    words = [w for c in docker for w in c]
    assert not [w for w in words if re.match(r"--(net(work)?\b|allow|privileged|pid|ipc)", w)], docker
    assert not [w for w in words if "docker.sock" in w or "HF_TOKEN" in w or "AWS_" in w], docker
    assert all(c[-1] == "token-env:" for c in docker), docker
    at = [c[1] for c in docker]
    assert at.index("buildx") < at.index("run") < at.index("login") < at.index("push") and at.count("push") == 2, at

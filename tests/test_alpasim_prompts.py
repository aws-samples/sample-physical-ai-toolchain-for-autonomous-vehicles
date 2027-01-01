"""The world-model session prompt: the one line of scripts/alpasim_prompts/<renderer>.txt, which a WIZ_EXTRA prompt
replaces. The runner, the launchers and the plan refuse a bad file with one rule, stages.py prompt_file_errors.
WIZ_EXTRA parity: test_alpasim_traffic.py and test_sim_auto_renderer.py (generative-simulation.md D48)."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pytest

import cfn
from helpers import run_bash
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
HELPERS = {
    "omnidreams": (ROOT / "scripts/alpasim_renderer.sh",),
    "sim-auto": (ROOT / "scripts/alpasim_renderer.sh", ROOT / "scripts/sim_auto_renderer/sim_auto.sh"),
}
PROMPTS = {
    "omnidreams": ROOT / "scripts/alpasim_prompts/omnidreams.txt",
    "sim-auto": ROOT / "scripts/alpasim_prompts/sim-auto.txt",
}
KEY, NEGATIVE = S.WORLD_MODEL_PROMPT_KEY, S.WORLD_MODEL_NEGATIVE_KEY
PATH = "/usr/bin:/bin:/usr/sbin:/sbin"


def _prompt(tmp: Path, renderer: str, content: bytes | None, env: dict | None = None, fetch: bool = False):
    """Run renderer_prompt and return the run, its RENDERER_PROMPT_ARGS and the run.json records.
    `fetch` loads the checkout's file through a stub aws. Else `content` is the file (None: no file)."""
    code, records = tmp / "code", tmp / "records.log"
    code.mkdir(exist_ok=True)
    records.write_text("")
    if content is not None:
        (code / f"{renderer}.txt").write_bytes(content)
    sources = "".join(f'. "${i}"\n' for i in range(1, len(HELPERS[renderer]) + 1))
    load = 'aws() { cp "$ROOT/scripts/${3#s3://b/code/scripts/}" "$4"; }\nrenderer_code || exit 1\n' if fetch else ""
    body = (
        'phase() { echo "[PHASE] $*"; }; run_record() { echo "$*" >> "$RECORDS"; }\n'
        + sources
        + "set -u\n"
        + load
        + 'renderer_prompt || exit 1\nprintf "ARG %s\\n" "${RENDERER_PROMPT_ARGS[@]}"\n'
        'printf "VAR %s\\n" "$RENDERER_PROMPT_KEY" "$RENDERER_PROMPT_NEGATIVE" "$RENDERER_HYDRA_SYNTAX"'
    )
    r = run_bash(
        body,
        *HELPERS[renderer],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": PATH,
            "RECORDS": str(records),
            "RENDERER_CODE": str(code),
            "BUCKET": "b",
            "ROOT": str(ROOT),
            **(env or {}),
        },
    )
    args = [x[4:] for x in r.stdout.splitlines() if x.startswith("ARG ")]
    return r, args, records.read_text().splitlines()


@pytest.mark.parametrize("renderer", S.WORLD_MODEL_RENDERERS)
def test_the_runner_gives_each_session_the_prompt_of_its_file(tmp_path, renderer):
    """The keys and Hydra's characters of the shell must match stages.py."""
    data = PROMPTS[renderer].read_bytes()
    text = data.decode("ascii").rstrip("\n")
    r, args, records = _prompt(tmp_path, renderer, None, fetch=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert args == [f'++{KEY}="{text}"']
    assert [x[4:] for x in r.stdout.splitlines() if x.startswith("VAR ")] == [KEY, NEGATIVE, S.HYDRA_UNQUOTED_SYNTAX]
    sha = hashlib.sha256(data).hexdigest()
    assert records == [f"param renderer_prompt alpasim_prompts/{renderer}.txt", f"param renderer_prompt_sha256 {sha}"]
    r, args, records = _prompt(tmp_path, renderer, data, {"WIZ_EXTRA": f'a=1;{KEY}="Rainy, wet street"'})
    assert r.returncode == 0 and args == [f'++{KEY}="{text}"'] and records == ["param renderer_prompt wiz_extra"]


@pytest.mark.parametrize(
    "content,ok",
    [
        (None, False),
        (b"", False),
        (b"  \n", False),
        (b"Rainy street\nat dusk\n", False),
        (b'A "rainy" street\n', False),
        (b"A rainy street \\ dusk\n", False),
        (b"A rainy street at ${dusk}\n", False),
        (b"A rainy street \xe2\x80\x94 dusk\n", False),  # an editor's long dash
        (b"A rainy\tstreet\n", False),
        (b"A rainy street; dusk, it's late (no sun)!", True),  # no final line end
        (b"Rainy street at dusk\r\n", True),  # Windows line end
    ],
)
def test_the_runner_and_the_launchers_take_the_same_prompt_files(tmp_path, content, ok):
    """One line of printable ASCII without '"', '\\' or '${': the wizard takes it in Hydra's double quotes."""
    r, args, _ = _prompt(tmp_path, "sim-auto", content)
    assert (r.returncode == 0) == ok, r.stdout
    if content is not None:
        assert (not S.prompt_file_errors("sim-auto", content)) == ok, content
    if ok:
        assert args == [f'++{KEY}="{content.decode().rstrip(chr(13) + chr(10))}"']
    else:
        fail = next(x for x in r.stdout.splitlines() if "FAIL:" in x)
        assert "scripts/alpasim_prompts/sim-auto.txt" in fail and "pai infra deploy PhysicalAiAutoBase" in fail, fail


def test_the_launchers_refuse_a_prompt_file_before_the_start(tmp_path):
    """bin/pipeline-run.sh makes the same call as bin/run-gpu.sh."""
    run_gpu = (ROOT / "bin/run-gpu.sh").read_text()
    check = re.search(r"^check_prompt_file\(\) \{.*?^\}$", run_gpu, re.M | re.S).group(0)
    (tmp_path / "alpasim_prompts").mkdir()
    for content, ok in ((b"A rainy street\n", True), (b"A rainy street \xe2\x80\x94 dusk\n", False)):
        (tmp_path / "alpasim_prompts/omnidreams.txt").write_bytes(content)
        r = run_bash(
            f'die() {{ echo "ERROR: $*" >&2; exit 1; }}\n{check}\ncheck_prompt_file omnidreams',
            capture_output=True,
            text=True,
            env={"PATH": PATH, "PYTHON": sys.executable, "REPO_DIR": str(ROOT), "SCRIPTS_DIR": str(tmp_path)},
        )
        assert (r.returncode == 0) == ok, r.stderr
        if not ok:
            assert "scripts/alpasim_prompts/omnidreams.txt: it holds " in r.stderr, r.stderr
            assert "not printable ASCII" in r.stderr and "deploy PhysicalAiAutoBase" in r.stderr, r.stderr


@pytest.mark.parametrize("renderer", [*S.WORLD_MODEL_RENDERERS, "nurec"])
def test_only_the_world_model_renderers_get_the_prompt_of_the_file(renderer):
    runner = (ROOT / "scripts/run_alpasim.sh").read_text()
    shell = re.search(r"^world_model_renderer\(\) .*$", runner, re.M).group(0)
    line = re.search(r'^.*WIZ_ARGS\+=\("\$\{RENDERER_PROMPT_ARGS\[@\]\}"\).*$', runner, re.M).group(0)
    r = run_bash(
        f'{shell}\nRENDERER_PROMPT_ARGS=(P)\nWIZ_ARGS=()\n{line}\necho "${{#WIZ_ARGS[@]}}"',
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "RENDERER": renderer},
    )
    assert r.stdout.split() == ["0" if renderer == "nurec" else "1"], r.stdout + r.stderr


def test_the_plan_names_the_prompt_file_and_how_to_change_it():
    from pipeline_cli.lib import launch as lib

    for renderer in S.WORLD_MODEL_RENDERERS:
        text = PROMPTS[renderer].read_text().rstrip("\n")
        line = lib.renderer_notes("alpasim", {"RENDERER": renderer})[1]
        start = text if len(text) <= 60 else text[:60] + "…"
        assert line.startswith(f'prompt     scripts/alpasim_prompts/{renderer}.txt: "{start}";'), line
        assert "infra deploy PhysicalAiAutoBase" in line and f"--wiz-extra '{KEY}=\"<text>\"'" in line, line
        assert f"RENDERER={renderer}: the plan refuses text_prompt_negative" in line and "--yes" not in line
        given = {"RENDERER": renderer, "WIZ_EXTRA": f'{KEY}="Rainy, wet street"'}
        line = lib.renderer_notes("alpasim", given)[1]
        replaced = f"prompt     the --wiz-extra prompt replaces scripts/alpasim_prompts/{renderer}.txt"
        assert line.startswith(replaced), line


@pytest.mark.parametrize("renderer", S.WORLD_MODEL_RENDERERS)
def test_the_launch_paths_refuse_a_prompt_that_fails_on_the_instance_or_changes_nothing(renderer):
    """The plan, bin/run-gpu.sh and Validate run this rule. An unquoted ',' makes a Hydra sweep, and the runner adds
    the '++' itself."""
    no_prompt = "without a positive prompt.*give a text"
    for item, why in (
        (f"{KEY}=Rainy, wet street", r'give the text in double quotes, .*text_prompt_positive="<text>"'),
        (f'{KEY}="He said "stop" now"', r"one pair of \".*no other \""),
        (f'{KEY}="Rainy street\\"', r"no other \" and no '\\' in it"),
        (f"{KEY}='Rainy \\ wet'", r"no other ' and no '\\' in it"),
        (f'{KEY}="Rainy, wet" ', r"nothing after it"),
        (f'{KEY}="Rainy; wet"', r"';' separates the WIZ_EXTRA items"),
        (f'{KEY}="Rainy street at ${{oc.env:HOME}}"', r"interpolation.*drop"),
        (f"+{KEY}=Rain", r"drop the '\+'"),
        (f"~{KEY}", no_prompt),
        (f"{KEY}=", no_prompt),
        (f'{KEY}="  "', no_prompt),
        (f"{KEY}=null", no_prompt),
        (f"{NEGATIVE}=blur, fog", r"the launch refuses text_prompt_negative .*drop it"),
    ):
        with pytest.raises(S.InvalidInput, match=why):
            S.validate_params("alpasim", {"RENDERER": renderer, "WIZ_EXTRA": item})
    for item in (
        f"{KEY}=Rainy street at dusk",
        f'{KEY}="Rainy, wet street"',
        f'{KEY}= "Rainy, wet street"',
        f"{KEY}='Rainy, wet street'",
        f'++{KEY}="Rainy, wet street"',
    ):
        S.validate_params("alpasim", {"RENDERER": renderer, "WIZ_EXTRA": item})

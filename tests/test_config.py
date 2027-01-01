"""The deployment settings (stacks/config.py). The CLI passes the settings to its scripts, which parse no TOML
(ADR-009)."""

from __future__ import annotations

import json
import os
import re
import tomllib

import cfn
import pytest
from click.testing import CliRunner
from helpers import CLI, ROOT, SETTINGS_ENV, fake_aws_cli, fake_aws_env, load_module, run_python

from pipeline_cli import cli
from pipeline_cli.core import hints, runner
from stacks import config, cost_tags, layout, log_groups, network, storage
from stacks.orchestration_stack import DEFAULT_MAX_RUNNING, DEFAULT_OUTER_CRON, DEFAULT_OUTER_MAX_LAUNCHES
from stacks.query_stack import CATALOG_START
from stacks.sfn_runner import stages

# The helpers of app.py and the stacks that read a context key by its name
READS = re.compile(
    r"\b(?:flag|off|ctx_bool|ctx_list|ctx_days|ctx_whole|ctx_log_days|sha256_ctx|ctx_float|try_get_context|_gate|"
    r'_value)\((?:[\w.]+, )?"(\w+)"'
)
PAIRS = re.compile(r'\bbucket_and_key\("(\w+)", "(\w+)"')
LOG_DAYS = re.compile(r'\("(?:default|security)", "(\w+)"')


def _read_keys() -> set[str]:
    # app.py reads each stage's guard by its generated key (GUARDS)
    keys = set(layout.LIFECYCLE_DEFAULTS) | {k for pair in storage.BYO_KEYS.values() for k in pair} | set(network.KEYS)
    keys |= {stages.guard_key(s) for s in stages.STAGES}
    for path in [ROOT / "app.py", *sorted((ROOT / "stacks").rglob("*.py"))]:
        text = path.read_text()
        keys |= set(READS.findall(text)) | {k for p in PAIRS.findall(text) for k in p} | set(LOG_DAYS.findall(text))
    return keys


def test_the_schema_has_every_context_key_that_the_app_and_the_stacks_read():
    # no stack reads a runtime-only setting
    assert _read_keys() - set(config.NOT_SETTINGS) == set(config.BY_CTX) - set(config.RUNTIME_ONLY)
    assert set(config.RUNTIME_ONLY) <= set(config.BY_CTX) and not _read_keys() & set(config.RUNTIME_ONLY)
    app = (ROOT / "app.py").read_text()
    for key in re.findall(r'\bflag\("(\w+)"\)', app):
        assert config.default(config.BY_CTX[key]) is False, key
    for key in re.findall(r'\boff\("(\w+)"\)', app):
        assert config.default(config.BY_CTX[key]) is True, key
    code = {
        "logRetentionDays": log_groups.DEFAULT_RETENTION_DAYS,
        "auditLogRetentionDays": log_groups.SECURITY_RETENTION_DAYS,
        "environment": cost_tags.DEFAULT_ENVIRONMENT,
        "costCenter": cost_tags.DEFAULT_COST_CENTER,
        "catalogStart": CATALOG_START,
        "orchestrationMaxRunning": DEFAULT_MAX_RUNNING,
        "flywheelScheduleCron": DEFAULT_OUTER_CRON,
        "flywheelScheduleMaxLaunches": DEFAULT_OUTER_MAX_LAUNCHES,
    }
    assert {k: config.default(config.BY_CTX[k]) for k in code} == code
    assert all(s.help and s.section in config.SECTIONS and s.type in config.TYPES for s in config.SETTINGS)


def test_every_gpu_stage_has_a_guard_setting_with_the_default_of_stages_py():
    """stages.py is the one place of the number. The context gets the same range check as pai.toml."""
    got = {
        s.section.removeprefix("stages."): (s.ctx, config.default(s)) for s in config.SETTINGS if s.key == "guard_min"
    }
    assert got == {st: (stages.guard_key(st), stages.default_guard(st)) for st in stages.STAGES}
    assert {st: stages.default_guard(st) for st in stages.STAGES if stages.STAGES[st]["ud_guard_min"]} == {
        st: spec["ud_guard_min"] for st, spec in stages.STAGES.items() if spec["ud_guard_min"]
    }
    assert stages.guards({"nurecGuardMin": "400"})["nurec"] == 400 == stages.guards({"nurecGuardMin": 400})["nurec"]
    with pytest.raises(stages.InvalidInput) as e:
        stages.guards({"cosmos3WsmGuardMin": "1441"})
    assert str(e.value) == "cosmos3WsmGuardMin='1441' ([stages.cosmos3-wsm] guard_min): expected 30 to 1440 minutes"


def test_the_example_is_the_render_and_sets_the_reference_setup():
    text = (ROOT / config.EXAMPLE).read_text()
    assert text == config.render(config.REFERENCE), "python3 stacks/config.py write"
    page = (ROOT / "docs/pai-toml-settings-reference.md").read_text()
    assert page == config.reference(), "python3 stacks/config.py write"
    assert config.check(tomllib.loads(text)) == config.REFERENCE
    # every setting once, in its section: set, or commented out with its default
    seen, section = [], None
    for line in text.splitlines():
        if m := re.fullmatch(r"\[([\w.-]+)\]", line):
            section = m[1]
        elif m := re.fullmatch(r"(?:# )?(\w+) = .+", line):
            seen.append((section, m[1]))
    assert seen == [(s.section, s.key) for s in config.SETTINGS]


def test_pai_toml_synths_as_the_same_c_and_c_wins_over_it():
    toml = cfn.synth(config="[stages.search]\nenabled = true\n[global]\nlog_retention_days = 60\n")
    given = cfn.synth({"search": "true", "logRetentionDays": "60"}, config="[global]\nlog_retention_days = 7\n")
    assert "PhysicalAiAutoSearch" in toml.templates
    assert toml.templates == given.templates


def test_a_wrong_pai_toml_stops_the_synth_with_one_line(tmp_path):
    bad = tmp_path / "pai.toml"
    bad.write_text("[stages.serach]\nenabled = true\n")
    r = run_python(
        "app.py",
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PAI_CONFIG": str(bad), "CDK_OUTDIR": str(tmp_path / "out")},
    )
    assert (r.returncode, r.stderr) == (
        1,
        "pai.toml: [stages.serach]: unknown section (pai.example.toml lists every section and setting)\n",
    )


@pytest.mark.parametrize(
    "text, line",
    [
        (
            "[stages.search]\nenable = true\n",
            "pai.toml: [stages.search] enable: unknown setting (pai.example.toml lists every setting)",
        ),
        ('[stages.search]\nenabled = "true"\n', 'pai.toml: [stages.search] enabled = "true": expected true or false'),
        (
            "[global]\nlog_retention_days = true\n",
            "pai.toml: [global] log_retention_days = true: expected a whole number",
        ),
        # a guard outside its range: transfer keeps the setup and 10 minutes of inference of one sample
        (
            "[stages.transfer]\nguard_min = 60\n",
            "pai.toml: [stages.transfer] guard_min = 60: expected 107 to 1440 minutes",
        ),
        # the judge keeps its setup (JUDGE_SETUP_MIN): no refusal after a billed setup
        (
            "[stages.rollout-judge]\nguard_min = 30\n",
            "pai.toml: [stages.rollout-judge] guard_min = 30: expected 45 to 1440 minutes",
        ),
        ("[stages\n", None),
    ],
)
def test_a_wrong_setting_is_one_line(text, line):
    with pytest.raises(config.ConfigError) as e:
        config.check(config.parse_toml(text))
    assert "\n" not in str(e.value) and (line is None or str(e.value) == line)


@pytest.fixture
def files(tmp_path, monkeypatch):
    """A pai.toml path (not written) and a cdk.json."""
    toml, cdk = tmp_path / "pai.toml", tmp_path / "cdk.json"
    monkeypatch.setenv("PAI_CONFIG", str(toml))
    monkeypatch.setenv("PAI_CDK_JSON", str(cdk))
    cdk.write_text(json.dumps({"app": "python3 app.py", "context": {"@aws-cdk/core:checkSecretUsage": True}}))
    return toml, cdk


def test_config_init_writes_only_with_yes_the_reference_setup(files):
    toml, cdk = files
    cdk.write_text(json.dumps({"context": {"@aws-cdk/core:checkSecretUsage": True, "lineage": False}}))
    plan = CliRunner().invoke(cli.root, ["config", "init"])
    assert plan.exit_code == 0 and not toml.exists(), plan.output
    assert "[stages.search] enabled = true" in plan.stdout
    assert plan.stderr == f"start it: {hints.prog()} config init --yes\n"
    done = CliRunner().invoke(cli.root, ["config", "init", "--yes"])
    assert done.exit_code == 0, done.output
    written = config.check(tomllib.loads(toml.read_text()))  # tomllib refuses a key twice
    assert config.to_context(written) == config.to_context(config.REFERENCE)  # a key of cdk.json stays there
    again = CliRunner().invoke(cli.root, ["config", "init", "--yes"])
    assert again.exit_code == 1 and "exists" in again.output


def test_config_show_names_where_each_value_comes_from(files):
    toml, cdk = files
    toml.write_text(
        "[stages.curate]\nenabled = true\n[global]\nlog_retention_days = 60\n[stages.search]\nenabled = true\n"
    )
    cdk.write_text(json.dumps({"context": {"logRetentionDays": "90"}}))
    r = CliRunner().invoke(cli.root, ["config", "show", "--json", "-c", "search=false"])
    assert r.exit_code == 0, r.output
    rows = {(x["section"], x["key"]): (x["value"], x["source"]) for x in json.loads(r.stdout)["settings"]}
    assert rows[("stages.curate", "enabled")] == (True, "pai.toml")
    assert rows[("global", "log_retention_days")] == (90, "cdk.json")
    assert rows[("stages.search", "enabled")] == (False, "-c")
    assert rows[("stages.lineage", "enabled")] == (False, "default")


def test_the_cli_passes_the_settings_and_its_scripts_parse_no_toml(files):
    toml, cdk = files
    toml.write_text("[stages.curate]\nenabled = true\n")
    cdk.write_text(json.dumps({"context": {"recordings": "true"}}))
    env = runner.child_env()
    assert json.loads(env["PAI_CONTEXT_JSON"]) == {"curate": True, "recordings": "true"}
    assert "PAI_CONFIG_ERROR" not in env
    read = ("-I", "bin/lib/checklist.py", "context")
    r = run_python(
        *read,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        env={**env, "PAI_CONFIG": str(toml.with_name("none.toml"))},
    )
    assert (r.returncode, r.stdout) == (0, "curate\ton\nrecordings\ton\n"), r.stderr
    toml.write_text("[stages.curate]\nenabled = 1\n")
    env = runner.child_env()
    assert "PAI_CONTEXT_JSON" not in env
    assert env["PAI_CONFIG_ERROR"] == "pai.toml: [stages.curate] enabled = 1: expected true or false"
    r = run_python(*read, cwd=ROOT, capture_output=True, text=True, timeout=60, env=env)
    assert (r.returncode, r.stderr) == (1, env["PAI_CONFIG_ERROR"] + "\n")


def test_an_environment_that_a_test_builds_reads_none_of_the_checkouts_settings(tmp_path):
    """A scratch environment adds helpers.SETTINGS_ENV: the checkout's pai.toml and .env never change a test."""
    assert {k: os.environ[k] for k in SETTINGS_ENV} == SETTINGS_ENV
    for env in (SETTINGS_ENV, fake_aws_env(tmp_path, ""), fake_aws_cli(tmp_path)[0]):
        assert str(config.config_path(ROOT, env)) == env["DOTENV"] == os.devnull, env


def test_setup_names_a_missing_or_wrong_pai_toml(files):
    toml, cdk = files
    checklist = load_module("checklist_settings", ROOT / "bin/lib/checklist.py")
    [(level, _, detail)] = checklist.settings_rows(None)
    assert (level, detail) == ("SKIP", [f"next: {CLI} config init"])
    cdk.write_text(json.dumps({"context": {"search": True}}))  # a deployment key still in cdk.json
    assert [r[0] for r in checklist.settings_rows(None)] == ["WARN"]
    toml.write_text("")
    assert [r[0] for r in checklist.settings_rows(None)] == ["PASS", "WARN"]
    assert checklist.settings_rows("pai.toml: [x]: unknown section")[0][0] == "FAIL"

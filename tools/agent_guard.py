#!/usr/bin/env python3
"""agent_guard.py — Claude Code PreToolUse hook: deny the billed and destructive commands of AGENTS.md "Never".

The operator's .claude/settings.json runs it (SETTINGS below; `python3 -I tools/agent_guard.py --settings` prints the
file) before every Bash, Edit, Write, MultiEdit, NotebookEdit, Read and Grep call. It answers "deny", with a reason that
says what the call would do and asks the agent to stop and hand it to the operator (`! <command>`), for:
  - every make target except READ_ONLY_MAKE_TARGETS (test and nag, the offline checks), in this checkout or any other
    (make -C, an older checkout on a persistent desktop): SECRET_MAKE_TARGETS and SHOW=1 as secrets, the RUN= of
    desktop-ssh under the desktop rules, and prerequisites and bootstrap with reasons of their own;
  - tools/bootstrap.py with a command other than its read-only check (install is `make bootstrap`);
  - scripts/run_catalog.py with a command other than its reads new, derive, clock and children (allocate and pipeline
    write the records in the data lake, for the launcher of a start that the operator runs), also through python, a
    program word that the shell expands ("${PYTHON:-python3}" -I scripts/run_catalog.py allocate) and inline Python;
  - scripts/alpasim_batch.py without --plan or --report (it starts billed GPU launches), or with --collect or a
    prefix of it (it writes the batch's run records), in the same forms;
  - a labelling tool adapter (PARTNER_ADAPTERS, any .py file of a partner/ folder) with --yes or an abbreviation of
    it, a word the shell expands or words that xargs or parallel add, also through python and inline Python;
  - a cdk verb in CDK_VERBS (also through npx, npm exec, pnpm, yarn or bunx);
  - a bin/ launcher other than the read-only ones and READ_ONLY_COMMANDS;
  - each file of the rules above also as a module (python -m bin.data_erase is bin/data_erase.py; any other module
    of bin/ too), through a runner module (RUNNER_MODULES: python -m cProfile|pdb|trace|runpy … FILE or -m MODULE)
    and as the {} of find -exec;
  - an operator CLI call (pipeline_cli, cli_names()) with --yes or a word the shell expands, and its secret commands
    (CLI_KINDS) in every form; the remote command of its `desktop ssh --` under the desktop rules; inline Python that
    names pipeline_cli (it can call any command); the argv of `pai-fiftyone confirm TEXT ARGV…`; `pai-gui <app>` (it
    starts a GUI app on the desktop's screen, the operator's to start; `pai-gui env` and `check` are reads);
  - an AWS CLI call that is not a read (reads: AWS_READ_PREFIXES, AWS_READ_CALLS, s3 cp / sync to a local path, Athena
    SELECT / WITH / SHOW / DESCRIBE / EXPLAIN, ssm start-session port forwarding);
  - a git push to GitHub (a repository that names github.com, or the remote `github`), a git push that xargs or
    parallel runs, and gh pr merge: publishing is the maintainers' job (AGENTS.md "Never"); a push to another remote
    and the other gh pr commands are not denied;
  - a read that prints a secret into the conversation (AWS_SECRET_CALLS, ssm get-parameter* --with-decryption or an
    input file, each AWS CLI option also as its prefix, the desktop's secret files (also by Read and Grep) and the
    clipboard, …);
  - an edit of the guard or its settings (GUARD_SUFFIXES), also by Bash redirection, cp, mv, rm, tee, sed -i, … .
Every other call gets no answer, so Claude Code's own permission rules apply. Its own answers are deny, a system
message or nothing; for Claude Code, main() gives a denied lone CLI run call to the modes ask and auto of
tools/agent_autonomy.py.

It fails closed: the hook command (HOOK_COMMAND) runs it with /usr/bin/python3 -I -S when that exists (else python3
from PATH), and prints a deny when it exits non-zero (a crash, no interpreter); main() denies when it has no answer in
DEADLINE_S, which is shorter than the hook's timeout (after a timeout Claude Code runs the call).

Override: PAI_AGENT_GUARD=off in the environment Claude Code starts with (`PAI_AGENT_GUARD=off claude`). The hook reads
its own environment, so a variable set or exported inside a Bash command does not switch it off. With the override it
denies nothing and returns a system message with what a denied call would do. bypassPermissions is not the override.
The same variable selects the modes ask and auto (docs/design/agent-autonomy.md). claude_hook() gives a denied lone
CLI run call to tools/agent_autonomy.py, which asks the operator or allows what the operator's profile lists. Codex
uses the same policy for auto, with prompts disabled. The guard takes an answer other than its deny only for that
call and loads the module from source (load_source()). Kiro uses the baseline guard in both modes.

Commands are split the way a shell splits them (quotes, variable prefixes, the WRAPPERS, uv run / uvx / pipx run,
; && || | &, subshells and groups, $( ) and backticks, heredocs, bash -c, eval, make -C <dir>, ssh's remote command,
the command of xargs and parallel), and only words at command positions are matched: quoted arguments, heredoc
bodies, grep / sed patterns and echo / printf text are data unless a shell runs them. xargs and parallel add words
from their input, which the guard cannot see, so a CLI call they run is denied as run. A command that cannot be split
is denied only when its text names make with a target other than test and nag, a cdk verb, a CLI call the rules
above deny, pai-run, `pai-gui <app>`, bootstrap.py with a word other than its check, run_catalog.py with a word other
than its reads, alpasim_batch.py without its read options, a git push to GitHub, gh pr merge, or an AWS call that is
not a read (scan_text).

On the developer desktop (an ssh remote command, or this hook on a host with DESKTOP_MARKERS) only what starts billed
work elsewhere, publishing to GitHub, `pai-gui <app>`, secret reads and edits of the guard are denied (DESKTOP_DENIES):
other AWS calls run with the desktop role. The guard is a check next to the Never list of AGENTS.md, not a security
boundary: it judges the words of one call.

Standard library only (python3 -I -S, Python 3.9 or later); tests/test_agent_guard.py checks the tables against
AGENTS.md, the CLI and bin/.
"""

from __future__ import annotations

import fnmatch
import functools
import importlib.machinery
import importlib.util
import json
import os
import re
import shlex
import stat
import sys
import threading
from pathlib import Path
from typing import NamedTuple, Optional

REPO = Path(__file__).resolve().parents[1]
OVERRIDE = "PAI_AGENT_GUARD"
AUTONOMY = "agent_autonomy.py"  # in tools/: the modes ask and auto for Claude Code (docs/design/agent-autonomy.md)

# What a denied call would do decides what the agent is told
RUN = "run"  # deploys, destroys or starts billed work: the operator runs it
CHANGE = "change"  # changes AWS resources (passes on the desktop, where it runs with the desktop role)
REVEAL = "secret"  # prints a secret into the conversation: the operator runs it outside Claude Code
GUARD = "guard"  # changes the guard or its settings
DESKTOP_DENIES = {RUN, REVEAL, GUARD}
# Written as root by scripts/desktop_setup.sh: this hook runs on the developer desktop
DESKTOP_MARKERS = ("/etc/default/desktop", "/opt/desktop/lib.sh")

# --- make ----------------------------------------------------------------------------------------------------------
# The Makefile keeps test and nag (pytest, offline) and the set-up targets that run before the CLI exists:
# prerequisites and bootstrap; the operator CLI runs everything else. Every target but test and nag is denied by name,
# with no table and no recipe read: that also covers an older checkout (make -C, a persistent desktop's copy) whose
# Makefile still has the billed targets, and a target word the shell expands (make $T). So make prerequisites is denied
# too, although its recipe here only reads: agents run that check directly (BOOTSTRAP_READS).
READ_ONLY_MAKE_TARGETS = ("test", "nag")
MAKE_RETIRED = (
    "agents run only `make test` and `make nag` (the offline checks); the operator CLI does the rest: "
    "`{cli} commands` lists its commands, and a run command starts billed work only with --yes (without "
    "it, it prints its plan)"
)
MAKE_PREREQUISITES = (
    "runs the recipe of the Makefile that make finds (`make -C` another checkout's), which the guard "
    "does not read: agents run the same read-only check as `python3 tools/bootstrap.py check`"
)
# make bootstrap = tools/bootstrap.py install; make prerequisites = tools/bootstrap.py check, which only reads
BOOTSTRAP_INSTALL = (
    "installs uv, .venv, the CLI, the CDK CLI and the git hook on this computer: the operator runs it "
    "(`make bootstrap`); agents run the read-only `python3 tools/bootstrap.py check`"
)
BOOTSTRAP_READS = ("check", "-h", "--help")
# scripts/run_catalog.py: new, derive, clock (a HeadBucket) and children (a local describe-execution file) only read;
# allocate, pipeline, pipeline-summary, claim, interrupt and finish write records: a run's starter and its runners only
RUN_CATALOG_READS = ("new", "derive", "clock", "children")
RUN_CATALOG_WRITE = (
    "writes run records in the data lake (catalog/runs/, catalog/status/, catalog/pipelines/): only a "
    "start that the operator runs (`{cli} launch|pipeline … --yes`) and its runners write them; "
    "`python3 scripts/run_catalog.py new` gives a preview ID; derive, clock and children only read"
)
# scripts/alpasim_batch.py allocates a run record and starts one bin/run-gpu.sh alpasim launch per run: --plan prints
# the runs and --report recomputes from a local folder; --collect (the Report job's) writes the batch's records
ALPASIM_BATCH_READS = ("--plan", "--report", "-h", "--help")
ALPASIM_BATCH_RUN = (
    "starts billed EC2 GPU launches (bin/run-gpu.sh alpasim) and writes their run records: the operator starts "
    "them (`{cli} launch alpasim-batch <file> --yes`); `python3 scripts/alpasim_batch.py <file> --plan` prints the runs"
)
# scripts/partner/: the adapters of labelling tools (docs/design/external-labelling.md D7). Their upload with --yes
# sends a labelling package to a tool outside the account; without --yes it prints its plan, and convert works locally
PARTNER_ADAPTERS = ("segmentsai.py",)
PARTNER_SEND = (
    "sends a labelling package to a labelling tool outside the account: the operator runs it; without --yes it "
    "prints its plan"
)
# Older targets that print a login URL: the operator runs them in their own terminal (the CLI's secret kinds)
SECRET_MAKE_TARGETS = {
    "tracking-ui": "prints a single-use MLflow login URL",
    "desktop-connect": "prints the desktop's DCV URL with its token",
}
MAKE_ASSIGN = re.compile(r"([A-Za-z_][A-Za-z0-9_.-]*)\s*(?::::|::|[:+?!])?=")

# --- cdk, node runners ---------------------------------------------------------------------------------------------
CDK_VERBS = ("deploy", "destroy", "bootstrap", "watch", "import", "rollback", "gc", "refactor")
NODE_RUNNERS = {"npx", "pnpx", "bunx", "npm", "pnpm", "yarn", "bun"}

# --- bin/ launchers ------------------------------------------------------------------------------------------------
# Launchers that only read (preflight, status, smoke, cost-tags, setup), and the read-only commands of the others
# (deploy.sh synth / diff, desktop.sh status / ssh-config / ssh / pull / password / logs, pipeline-run.sh status,
# cache-fill.sh status, search.sh show). desktop.sh connect prints the DCV token URL: a secret. pipeline-run.sh summary
# reads only with DRY_RUN=1 (the CLI's plan). Every other launcher command is denied.
READ_ONLY_LAUNCHERS = ("preflight.sh", "status.sh", "smoke.sh", "cost-tags.sh", "setup.sh")
READ_ONLY_COMMANDS = {
    "deploy.sh": ("synth", "diff"),
    "desktop.sh": ("status", "ssh-config", "ssh", "pull", "password", "logs"),
    "pipeline-run.sh": ("status",),
    "cache-fill.sh": ("status",),
    "search.sh": ("show",),
}
SECRET_COMMANDS = {("desktop.sh", "connect"): "prints the desktop's DCV URL with its token"}
PIPELINE_SUMMARY = (
    "writes the summary into the pipeline record in the data lake (catalog/pipelines/): the operator runs it "
    "(`{cli} pipeline summary <execution> --yes`); with DRY_RUN=1 it only prints the summary"
)
# Desktop tools (scripts/desktop/bin) with rules of their own: pai-run starts the CLI's run commands (--yes after its
# dialog), pai-fiftyone confirm runs the argv it is given, pai-sfn only reads with PAI_SFN_READS, pai-password /
# pai-cvat --show print a password, and pai-gui starts a GUI app with every word but PAI_GUI_READS (as `desktop app`,
# the operator's: the app's GPU use and load hold off the desktop's idle stop), as does sim-auto-drive, the world model
# that pai-gui sim-auto-drive starts, when it is called by itself
DESKTOP_TOOLS = ("pai-run", "pai-fiftyone", "pai-sfn", "pai-password", "pai-cvat", "pai-gui", "sim-auto-drive")
PAI_RUN = "`pai-run` starts pipeline commands (the CLI's run commands with --yes) that start billed GPU work"
PAI_SFN_READS = ("", "ls", "show", "history", "url")
PAI_GUI_READS = ("", "env", "check", "logs", "-h", "--help")
PAI_GUI = (
    "`pai-gui {app}` starts a GUI app on the desktop's screen (its GPU use and load hold off the idle stop), "
    "which the operator starts: `{cli} desktop open {app} … --yes` from their computer, or `pai-gui {app} …` in "
    "a terminal on the desktop; `{cli} desktop open {app} …` without --yes is its plan"
)

# --- the operator CLI (pipeline_cli) -------------------------------------------------------------------------------
# Read by name and flag, never imported (the CLI is agent-editable). Its kinds (D3): run plans without --yes and starts
# with it; read and offline never start anything; secret prints or handles a secret. A path is the leading words of a
# call; the longest prefix here decides, an unknown path is run. tests/test_agent_guard.py keeps this equal to the
# kinds the CLI declares.
CLI_MODULE = "pipeline_cli"
READ, OFFLINE = "read", "offline"  # the CLI's other kinds (never a Hit kind)
CLI_KINDS = {
    **dict.fromkeys(
        (
            "infra",
            "secrets",
            "data",
            "launch",
            "pipeline",
            "search",
            "lineage",
            "cache",
            "track",
            "desktop",
            "ui",
            "runs cancel",
            "runs repair",
            "flywheel",
            "labels",
            "scenario preview",
        ),
        RUN,
    ),
    **dict.fromkeys(
        (
            "setup",
            "preflight",
            "status",
            "smoke",
            "infra synth",
            "infra diff",
            "infra network-context",
            "infra gpu-bucket-context",
            "infra cost-tags",
            "infra dashboard",
            "data status",
            "data sources",
            "data catalog list",
            "data find",
            "data erase-verify",
            "data pii-report",
            "data readiness",
            "data coverage",
            "pipeline list",
            "pipeline show",
            "search show",
            "runs",
            "cache status",
            "desktop status",
            "desktop pull",
            "desktop ssh",
            "pins deployed",
            "pins status",
            "desktop logs",
            "flywheel registry list",
            "flywheel registry show",
            "flywheel registry check",
            "flywheel library new",
            "flywheel cycle list",
            "flywheel bench",
            "flywheel compare",
            "labels download",
            "scenario show",
        ),
        READ,
    ),
    **dict.fromkeys(
        (
            "commands",
            "config",
            "dev",
            "map",
            "launch list",
            "launch presets",
            "data anonymise-stage",
            "pins",
            "agent",
            "scenario templates",
            "scenario compile",
            "scenario check",
            "scenario bind",
        ),
        OFFLINE,
    ),
    **dict.fromkeys(("track ui", "desktop connect", "desktop password"), REVEAL),
}
CLI_DEPTH = max(len(k.split()) for k in CLI_KINDS)
# The [project.scripts] keys whose value starts with pipeline_cli (the rule of pipeline_cli/core/repo.py; no tomllib)
PROJECT_SCRIPTS = re.compile(r"^\[project\.scripts\]\s*$(.*?)(?=^\[|\Z)", re.M | re.S)
CLI_SCRIPT = re.compile(r"""^\s*["']?([A-Za-z0-9._-]+)["']?\s*=\s*["']pipeline_cli[.:]""", re.M)
CLI_MODULE_NAME = re.compile(r"pipeline_cli(?:\..*)?")  # python -m pipeline_cli[.x]
CLI_PLAN = "without --yes it prints its checks and the command it would run, and starts nothing: run that for the plan"

# --- AWS CLI -------------------------------------------------------------------------------------------------------
AWS_READ_PREFIXES = ("describe-", "list-", "get-", "head-", "lookup-", "filter-", "batch-get-")
AWS_READ_CALLS = {
    ("s3", "ls"),
    ("logs", "tail"),
    ("logs", "start-query"),
    ("logs", "stop-query"),
    ("logs", "start-live-tail"),
    ("configure", "list"),
    ("configure", "get"),
    ("dynamodb", "scan"),
    ("dynamodb", "query"),
    ("sts", "decode-authorization-message"),
}
_CREDENTIALS = "prints AWS credentials"
AWS_SECRET_CALLS = {
    ("secretsmanager", "get-secret-value"): "prints a secret value",
    ("secretsmanager", "batch-get-secret-value"): "prints secret values",
    ("configure", "export-credentials"): _CREDENTIALS,
    ("sts", "get-session-token"): _CREDENTIALS,
    ("sts", "get-federation-token"): _CREDENTIALS,
    ("sts", "assume-role"): _CREDENTIALS,
    ("sts", "assume-role-with-saml"): _CREDENTIALS,
    ("sts", "assume-role-with-web-identity"): _CREDENTIALS,
    ("sts", "assume-root"): _CREDENTIALS,
    ("sso", "get-role-credentials"): _CREDENTIALS,
    ("cognito-identity", "get-credentials-for-identity"): _CREDENTIALS,
    ("iam", "create-access-key"): "creates and prints an access key",
    ("iam", "create-service-specific-credential"): "creates and prints a credential",
    ("ecr", "get-login-password"): "prints a registry password",
    ("ecr", "get-authorization-token"): "prints a token",
    ("ecr-public", "get-login-password"): "prints a registry password",
    ("ecr-public", "get-authorization-token"): "prints a token",
    ("codeartifact", "get-authorization-token"): "prints a token",
    ("eks", "get-token"): "prints a cluster token",
    ("rds", "generate-db-auth-token"): "prints a database token",
    ("ec2", "get-password-data"): "prints an instance password",
    ("kms", "decrypt"): "prints decrypted data",
    ("kms", "generate-data-key"): "prints a plaintext data key",
    ("s3", "presign"): "prints a pre-signed URL (a bearer link)",
    ("sagemaker", "create-presigned-mlflow-app-url"): "prints a login URL",
    ("sagemaker", "create-presigned-mlflow-tracking-server-url"): "prints a login URL",
    ("sagemaker", "create-presigned-domain-url"): "prints a login URL",
    ("sagemaker", "create-presigned-notebook-instance-url"): "prints a login URL",
}
# Calls that start billed work or destroy resources elsewhere: denied on the desktop too
_SFN = "starts a Step Functions execution (billed GPU jobs)"
_STACK = "deploys or deletes a CloudFormation stack"
_BEDROCK = "calls a Bedrock model (billed)"
AWS_RUN_CALLS = {
    ("stepfunctions", "start-execution"): _SFN,
    ("stepfunctions", "start-sync-execution"): _SFN,
    ("stepfunctions", "redrive-execution"): _SFN,
    ("ec2", "run-instances"): "launches instances",
    ("ec2", "start-instances"): "starts instances",
    ("ec2", "request-spot-instances"): "requests Spot instances",
    ("ec2", "create-fleet"): "launches a fleet",
    ("ec2", "terminate-instances"): "terminates instances",
    ("batch", "submit-job"): "submits a billed Batch job",
    ("codebuild", "start-build"): "starts a billed CodeBuild build",
    ("codebuild", "start-build-batch"): "starts billed CodeBuild builds",
    ("codebuild", "retry-build"): "starts a billed CodeBuild build",
    ("cloudformation", "create-stack"): _STACK,
    ("cloudformation", "update-stack"): _STACK,
    ("cloudformation", "delete-stack"): _STACK,
    ("cloudformation", "deploy"): _STACK,
    ("cloudformation", "execute-change-set"): _STACK,
    ("lambda", "invoke"): "invokes a Lambda function",
    ("bedrock-runtime", "invoke-model"): _BEDROCK,
    ("bedrock-runtime", "invoke-model-with-response-stream"): _BEDROCK,
    ("bedrock-runtime", "converse"): _BEDROCK,
    ("bedrock-runtime", "converse-stream"): _BEDROCK,
    ("sagemaker", "create-training-job"): "starts a billed SageMaker job",
    ("sagemaker", "create-processing-job"): "starts a billed SageMaker job",
    ("sagemaker", "create-cluster"): "creates a billed HyperPod cluster",
}
ATHENA_READS = ("SELECT", "WITH", "SHOW", "DESCRIBE", "EXPLAIN")
SQL_WRITES = re.compile(r"\b(INSERT|DELETE|UPDATE|MERGE|CREATE|DROP|ALTER|UNLOAD|VACUUM|OPTIMIZE|MSCK|REPAIR)\b", re.I)
SQL_LEAD = re.compile(r"\s+|--[^\n]*|/\*.*?\*/|\(", re.S)
SSM_SESSION_DOCUMENTS = (
    None,
    "AWS-StartPortForwardingSession",
    "AWS-StartPortForwardingSessionToRemoteHost",
    "AWS-StartSSHSession",
)
# The AWS CLI's global options (awscli/data/cli.json): those that take the next word as their value, and those that
# take none. Its argparse also takes a unique prefix of an option for the option (--reg is --region: _abbrev). Before
# the operation, another option may take the next word, so the guard cannot tell the call (_aws)
AWS_VALUED = {
    "--region",
    "--profile",
    "--output",
    "--endpoint-url",
    "--query",
    "--color",
    "--ca-bundle",
    "--cli-read-timeout",
    "--cli-connect-timeout",
    "--cli-binary-format",
    "--cli-error-format",
}
AWS_FLAGS = {
    "--debug",
    "--no-verify-ssl",
    "--no-paginate",
    "--version",
    "--no-sign-request",
    "--no-cli-pager",
    "--cli-auto-prompt",
    "--no-cli-auto-prompt",
}
S3_VALUED = AWS_VALUED | {
    "--exclude",
    "--include",
    "--source-region",
    "--page-size",
    "--expected-size",
    "--request-payer",
    "--sse",
    "--sse-c",
    "--sse-c-key",
    "--sse-kms-key-id",
    "--sse-c-copy-source",
    "--sse-c-copy-source-key",
    "--storage-class",
    "--acl",
    "--grants",
    "--content-type",
    "--cache-control",
    "--content-disposition",
    "--content-encoding",
    "--content-language",
    "--expires",
    "--metadata",
    "--metadata-directive",
    "--website-redirect",
    "--checksum-algorithm",
    "--checksum-mode",
    "--copy-props",
}

# --- the pipeline UI's API on this machine (<cli> ui --operate): a write call does what the page's buttons do --------
UI_API_WRITE = "a write call to the pipeline UI's local API (`{cli} ui --operate`), which starts billed work or uploads"
_LOOPBACK = r"(?:127\.\d{1,3}\.\d{1,3}\.\d{1,3}|localhost|\[::1\]|0\.0\.0\.0)(?::\d+)?/api/"
UI_API_URL = re.compile(rf"(?:https?://)?{_LOOPBACK}", re.I)
UI_API_CODE_WRITE = re.compile(r"\b(?:POST|PUT|PATCH|DELETE)\b|\b(?:data|json)\s*=|\.(?:post|put|patch|delete)\(")
CURL_BODY = {
    "--data",
    "--data-raw",
    "--data-binary",
    "--data-urlencode",
    "--data-ascii",
    "--json",
    "--form",
    "--form-string",
    "--upload-file",
}
WGET_BODY = {"--post-data", "--post-file", "--body-data", "--body-file"}

# --- publishing to GitHub: the maintainers' job (AGENTS.md "Never") ------------------------------------------------
# A git push whose repository names github.com (https://, ssh://, git@github.com:, github.com:…, the SSH host alias
# github.com-<name> of a second account) or is the remote `github`, a git push that xargs or parallel runs (they add
# words the guard cannot see), and gh pr merge, a fork's github.com URL too. A push to a remote by another name
# (origin, fork) or to a URL off github.com (GitLab), git push --help and the other gh pr commands get no answer
PUBLISH = 'publishing to GitHub is the maintainers\' job (AGENTS.md "Never")'
GITHUB_URL = re.compile(r"(?:^|[/@.])github\.com(?:-[\w.-]*)?(?:[:/]|$)", re.I)
GITHUB_REMOTE = "github"
# git push's long options that take the next word as their value (-o does too, also last in a bundle: -fo ci.skip).
# git also takes a prefix of a long option's name (--rep is --repo, --recu is --recurse-submodules)
GIT_PUSH_VALUED = {"--push-option", "--repo", "--receive-pack", "--exec", "--recurse-submodules"}
# The options of gh pr merge (and gh's -R) that take the next word as their value: an -h there is a value, not help
GH_MERGE_VALUED = {
    "-R",
    "--repo",
    "-A",
    "--author-email",
    "-b",
    "--body",
    "-F",
    "--body-file",
    "-t",
    "--subject",
    "--match-head-commit",
}
PUBLISHERS = ("git", "gh")

# --- the guard's own files -----------------------------------------------------------------------------------------
# Kiro CLI (tools/kiro_guard.py runs this guard for Kiro): its hook and adapter, and the settings that switch the hook
# off (chat.agentEngine "v2" does not read .kiro/hooks), in the repository and in ~; GUARD_DIRS holds the folder of
# Kiro's per-workspace trust and permissions.
KIRO_FILES = (".kiro/hooks/agent-guard.json", "tools/kiro_guard.py", ".kiro/settings/cli.json")
KIRO_HOME_FILES = (".kiro/settings/cli.json",)
GUARD_DIRS = ("/.kiro/workspace-roots/",)
GUARD_SUFFIXES = (
    "/.claude/settings.json",
    "/.claude/settings.local.json",
    "/tools/agent_guard.py",
    "/tools/" + AUTONOMY,
) + tuple("/" + f for f in KIRO_FILES)  # lower case: _protected compares without regard to case
# Codex (.codex/hooks/agent_guard.py runs this guard for Codex): the project and user .codex/ folders, every file in
# them (the permission profile, the hooks, the rules); the folders of the modes' profile, budget and audit log
# (_mode_dirs())
GUARD_DIR_SUFFIXES = ("/.codex", "/pai/agent-guard")
TREE_WRITERS = {"rm", "rmdir", "chmod", "chown", "chgrp", "chflags", "shred", "unlink"}  # operands and their dirs
FILE_WRITERS = {"tee", "touch", "truncate"}
COPIERS = {"cp", "install", "ln", "rsync", "ditto", "mv"}  # the destination (mv: its sources too)
# GNU cp, mv, ln and install -t DIR (--target-directory=DIR): DIR is the destination and stands before the sources
# → their short options that take a value
TARGET_VALUED = {"cp": "St", "mv": "St", "ln": "St", "install": "gmoSt"}
# git's options before its command that take the next word as their value: git -C <dir> and --work-tree <dir> change
# where its paths resolve
GIT_VALUED = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env", "--super-prefix", "--attr-source"}
INTERPRETER = re.compile(
    r"(?:python|pypy|\U0001d70bthon)[0-9.]*|(?:node|nodejs|perl|ruby|php)[0-9.]*"
)  # 𝜋thon: a 3.14 venv

# --- shell syntax --------------------------------------------------------------------------------------------------
OPERATORS = (
    ";;&",
    ";;",
    ";&",
    "&&",
    "&>>",
    "&>",
    "||",
    "|&",
    ">>",
    ">&",
    ">|",
    "<<<",
    "<<-",
    "<<",
    "<>",
    "<&",
    ";",
    "&",
    "|",
    "(",
    ")",
    "<",
    ">",
)
REDIRECTS = {"&>>", "&>", ">>", ">&", ">|", "<<<", "<>", "<&", "<", ">"}
FD_PREFIX = re.compile(r"\d+(?=[<>])")
WORD_END = set(" \t\r\n;&|()<>")
ASSIGN_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\+?=")
RESERVED = {"!", "{", "}", "if", "then", "else", "elif", "fi", "do", "done", "while", "until", "coproc"}
SHELLS = {"bash", "sh", "zsh", "dash", "ksh", "fish"}
# wrappers that run the rest of the words as the command → their short options that take a value
WRAPPERS = {
    "env": "uCS",
    "sudo": "ughpUrtTCDR",
    "doas": "uC",
    "nice": "n",
    "timeout": "sk",
    "time": "fo",
    "nohup": "",
    "command": "",
    "exec": "a",
    "builtin": "",
    "stdbuf": "ioe",
    "ionice": "cnp",
    "caffeinate": "tw",
    "chronic": "",
    "unbuffer": "",
    "noglob": "",
    "nocorrect": "",
}
# Programs that run a command with words from their input, which the guard cannot see → their short options that take
# a value (xargs: GNU and BSD; parallel: GNU). parallel's command ends at its first argument group (:::, :::: …);
# without a command it runs each argument, or each line of its input, as a command
FEEDERS = {"xargs": "aEIdJLnPRSs", "parallel": "aCdEIjJLnNPSs"}
PARALLEL_ARGS = (":::", "::::", ":::+", "::::+")
# Python runners that run the words after their options: uv [opts] run|tool run [opts], uvx [opts], pipx run [opts]
# → their subcommand's words
PY_RUNNERS = {"uv": (("run",), ("tool", "run")), "uvx": ((),), "pipx": (("run",),)}
PY_RUNNER_VALUED = "pifPCw"  # uv -p <python>, -i / -f <index>, -P <package>, -C <setting>; uvx -w <with>
# Modules that run the script or module that they get (python -m cProfile bin/data_erase.py, python -m pdb -m
# bin.data_erase, idlelib -r FILE): _runner judges their words. timeit runs only its own statements; doctest, unittest
# and pydoc import a file, but do not run it as __main__
RUNNER_MODULES = {"runpy", "cProfile", "profile", "pdb", "trace", "idlelib", "coverage", "IPython", "ipdb", "debugpy"}
# Long options that take the next word as their value: the WRAPPERS', make's, the FEEDERS' and the PY_RUNNERS'. An
# optional value goes after = (xargs' and parallel's --replace, --eof, --max-lines), so those are not here
LONG_VALUED = {
    "--unset",
    "--chdir",
    "--split-string",
    "--user",
    "--group",
    "--signal",
    "--kill-after",
    "--adjustment",
    "--output",
    "--format",
    "--directory",
    "--file",
    "--makefile",
    "--include-dir",
    "--old-file",
    "--assume-old",
    "--new-file",
    "--assume-new",
    "--what-if",
    "--eval",
    "--interval",
    "--host",
    "--prompt",
    "--close-from",
    "--role",
    "--type",
    "--other-user",
    "--chroot",
    "--login-class",
    "--rcfile",
    "--init-file",
    # xargs, parallel
    "--arg-file",
    "--delimiter",
    "--max-args",
    "--max-procs",
    "--max-chars",
    "--process-slot-var",
    "--jobs",
    "--joblog",
    "--colsep",
    "--sshlogin",
    "--sshloginfile",
    "--slf",
    "--basefile",
    "--bf",
    "--header",
    "--load",
    "--nice",
    "--profile",
    "--results",
    "--res",
    "--retries",
    "--tagstring",
    "--timeout",
    "--tmpdir",
    "--workdir",
    "--wd",
    "--return",
    "--ret",
    "--delay",
    "--halt",
    "--env",
    # uv run, uvx, pipx run
    "--with",
    "--with-editable",
    "--with-requirements",
    "--python",
    "--project",
    "--package",
    "--extra",
    "--no-extra",
    "--only-group",
    "--no-group",
    "--index",
    "--default-index",
    "--index-url",
    "--extra-index-url",
    "--find-links",
    "--env-file",
    "--upgrade-package",
    "--reinstall-package",
    "--refresh-package",
    "--index-strategy",
    "--keyring-provider",
    "--resolution",
    "--prerelease",
    "--exclude-newer",
    "--config-setting",
    "--link-mode",
    "--python-platform",
    "--color",
    "--allow-insecure-host",
    "--cache-dir",
    "--config-file",
    "--from",
    "--spec",
    "--pip-args",
    "--backend",
}
SSH_VALUED = "BbcDEeFIiJLlmOoPpQRSWw"
MAX_DEPTH = 8
MAX_LEN = 1_000_000
TEXT_WORD = re.compile(r"[^\s'\"`;&|()<>{}\\$]+")


def deny(why: str) -> dict:
    """The hook's answer that denies the call."""
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": why,
        }
    }


# Claude Code runs the call when the hook exits non-zero without a deny on stdout, or does not answer in its timeout.
# So the hook fails closed: the system interpreter when it exists (python3 from PATH can be the agent-writable
# .venv/bin, which .envrc puts first; -S skips the site-packages and .pth files of an environment), else python3 from
# PATH, a deny when the guard exits non-zero (a crash, no python3), and main()'s own deadline before the timeout.
HOOK_PYTHON = 'p=/usr/bin/python3; [ -x "$p" ] || p=python3; "$p" -I -S'
HOOK_TIMEOUT_S = 10
DEADLINE_S = 8
HOOK_FAILED = (
    "Agent guard (tools/agent_guard.py) did not run or did not complete (a crash, or no python3), "
    "so the call is denied. Stop and ask the operator."
)
HOOK_COMMAND = f"{HOOK_PYTHON} \"$CLAUDE_PROJECT_DIR/tools/agent_guard.py\" || printf '%s\\n' " + shlex.quote(
    json.dumps(deny(HOOK_FAILED), separators=(",", ":"))
)
EDIT_TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")
READ_TOOLS = ("Read", "Grep")  # judged by their path: a secret file of the desktop (secret_file_reads)
GUARDED_TOOLS = ("Bash",) + EDIT_TOOLS + READ_TOOLS
# Claude Code's own rules for the same files, a second layer next to the hook (they also apply to Grep)
READ_DENY = (
    "Read(//run/desktop/**)",
    "Read(~/.docker/config.json)",
    "Read(~/.aws/credentials)",
    "Read(~/.aws/sso/cache/**)",
    "Read(~/.aws/cli/cache/**)",
)
# The operator's .claude/settings.json (tests/test_agent_guard.py checks a present file against it)
SETTINGS = {
    "$schema": "https://json.schemastore.org/claude-code-settings.json",
    "permissions": {"deny": list(READ_DENY)},
    "hooks": {
        "PreToolUse": [
            {
                "matcher": "|".join(GUARDED_TOOLS),
                "hooks": [{"type": "command", "command": HOOK_COMMAND, "timeout": HOOK_TIMEOUT_S}],
            },
        ],
    },
}


def settings_json() -> str:
    return json.dumps(SETTINGS, indent=2) + "\n"


class Hit(NamedTuple):
    """What a call would do that the guard denies."""

    what: str
    kind: str


class Ctx(NamedTuple):
    cwd: Optional[str] = None  # where relative paths resolve (None: unknown, e.g. the far side of ssh)
    desktop: bool = False  # runs on the developer desktop: only DESKTOP_DENIES are denied
    depth: int = 0
    fed: Optional[str] = None  # run by xargs or parallel (its name), which add words the guard cannot see

    def deeper(self, **changes) -> Ctx:
        return self._replace(depth=self.depth + 1, **changes)


class ParseError(ValueError):
    """Not shell syntax the guard can split."""


class Simple:
    """One simple command: its words (quotes removed), redirections and heredocs."""

    def __init__(self, words: list[str] | None = None):
        self.words = list(words or [])
        self.redirects: list[tuple[str, str]] = []  # (operator, target)
        self.heredocs: list[dict] = []  # {"body", "expand", …}
        self.stdin_from: Simple | None = None  # the command before it in a pipeline
        self.drop = ""  # for / select / case headers and [[ … ]]: no command


class Word(str):
    """A word as the shell gets it; `open`: the shell expands part of it (a $ or backtick outside single quotes, an
    unquoted glob or brace), so the guard cannot see what the program gets."""

    open = False


class _Lexer:
    """Splits shell text into words and operators the way bash does. The commands inside $( ), backticks, <( ), >(
    ) and the substitutions of unquoted heredoc bodies go to `nested` (they run wherever their word stands)."""

    def __init__(self, text: str):
        self.s, self.i = text, 0
        self.nested: list[str] = []
        self.pending: list[dict] = []  # heredocs whose bodies start after the next newline
        self.open = False  # the word being read expands (Word.open)

    def tokens(self, stop: bool = False) -> list[tuple]:
        """("w", word) / ("op", op) / ("redir", op) / ("heredoc", doc) to the end, or (stop) past the `)` of a $( )."""
        out, depth, s = [], 0, self.s
        while True:
            self._blanks()
            if self.i >= len(s):
                if stop:
                    raise ParseError("unterminated $(")
                if depth:
                    raise ParseError("unbalanced (")
                return out
            c = s[self.i]
            if c == "#":
                j = s.find("\n", self.i)
                self.i = len(s) if j < 0 else j
                continue
            if c == "\n":
                self.i += 1
                out.append(("op", "\n"))
                self._bodies()
                continue
            if c == ")" and stop and depth == 0:
                self.i += 1
                return out
            if s.startswith("((", self.i) and self._arith_end(self.i) is not None:
                out.append(("w", self._arith(self.i)))  # (( … )): arithmetic, no command
                continue
            if s.startswith(("<(", ">("), self.i):
                out.append(("w", self._word()))
                continue
            m = FD_PREFIX.match(s, self.i)
            j = m.end() if m else self.i
            op = next((o for o in OPERATORS if s.startswith(o, j)), None)
            if op:
                self.i = j + len(op)
                if op == "(":
                    depth += 1
                elif op == ")":
                    depth -= 1
                    if depth < 0:
                        raise ParseError("unbalanced )")
                if op in ("<<", "<<-"):
                    out.append(("heredoc", self._heredoc(op == "<<-")))
                elif op in REDIRECTS:
                    out.append(("redir", op))
                else:
                    out.append(("op", op))
                continue
            out.append(("w", self._word()))

    def _blanks(self) -> None:
        s = self.s
        while self.i < len(s):
            if s[self.i] in " \t\r":
                self.i += 1
            elif s.startswith("\\\n", self.i):
                self.i += 2
            else:
                break

    def _word(self) -> str:
        s, out, start = self.s, [], self.i
        self.open = False
        while self.i < len(s):
            c = s[self.i]
            if c in WORD_END:
                if self.i == start and s.startswith(("<(", ">("), self.i):
                    out.append(self._subst(self.i + 2))
                    continue
                if c == "(" and ASSIGN_WORD.fullmatch("".join(out)):  # NAME=( … ): an array, not a subshell
                    out.append(self._array())
                    continue
                break
            if c == "\\":
                if s.startswith("\\\n", self.i):
                    self.i += 2
                    continue
                out.append(s[self.i + 1 : self.i + 2])
                self.i += 2
            elif c == "'":
                j = s.find("'", self.i + 1)
                if j < 0:
                    raise ParseError("unterminated '")
                out.append(s[self.i + 1 : j])
                self.i = j + 1
            elif c == '"':
                self.i += 1
                out.append(self._dq('"'))
            elif c == "`":
                out.append(self._backtick())
            elif c == "$":
                out.append(self._dollar())
            else:
                self.open |= c in "*?[{"
                out.append(c)
                self.i += 1
        if self.i == start:
            raise ParseError(f"unexpected {s[start]!r}")
        word = Word("".join(out))
        word.open = self.open
        return word

    def _dq(self, end: str | None) -> str:
        """Inside "…" (end '"'), or a heredoc body (end None: quotes are text); $( ), backticks and ${ } expand."""
        s, out = self.s, []
        escapes = '$`"\\' if end else "$`\\"
        while self.i < len(s):
            c = s[self.i]
            if end and c == end:
                self.i += 1
                return "".join(out)
            if c == "\\":
                n = s[self.i + 1 : self.i + 2]
                if n == "\n":
                    self.i += 2
                    continue
                if n and n in escapes:
                    out.append(n)
                    self.i += 2
                    continue
                out.append(c)
                self.i += 1
            elif c == "`":
                out.append(self._backtick(in_dq=bool(end)))
            elif c == "$":
                out.append(self._dollar(in_dq=True))
            else:
                out.append(c)
                self.i += 1
        if end:
            raise ParseError('unterminated "')
        return "".join(out)

    def _dollar(self, in_dq: bool = False) -> str:
        s, i = self.s, self.i
        self.open = True  # also $'…': its escapes can spell any word
        if s.startswith("$((", i) and self._arith_end(i + 1) is not None:
            return self._arith(i + 1)
        if s.startswith("$(", i):
            return self._subst(i + 2)
        if s.startswith("${", i):
            return self._param()
        if not in_dq and s.startswith("$'", i):  # ANSI-C quoting: text
            j, buf = i + 2, []
            while j < len(s) and s[j] != "'":
                step = 2 if s[j] == "\\" else 1
                buf.append(s[j : j + step])
                j += step
            if j >= len(s):
                raise ParseError("unterminated $'")
            self.i = j + 1
            return "".join(buf)
        if not in_dq and s.startswith('$"', i):
            self.i = i + 2
            return self._dq('"')
        self.i = i + 1
        return "$"

    def _subst(self, start: int) -> str:
        """$( … ), <( … ), >( … ) from `start` (after the parenthesis): the command goes to `nested`."""
        sub = _Lexer(self.s)
        sub.i = start
        sub.tokens(stop=True)
        self.nested.append(self.s[start : sub.i - 1])
        raw = self.s[self.i : sub.i]
        self.i = sub.i
        return raw

    def _array(self) -> str:
        sub = _Lexer(self.s)
        sub.i = self.i + 1
        sub.tokens(stop=True)
        self.nested += sub.nested  # the elements are words; their substitutions run
        raw = self.s[self.i : sub.i]
        self.i = sub.i
        return raw

    def _arith_end(self, start: int) -> int | None:
        """Index of the closing )) of the (( at `start`, or None when the parentheses are subshells."""
        s, depth, j = self.s, 0, start
        while j < len(s):
            depth += {"(": 1, ")": -1}.get(s[j], 0)
            if depth == 0:
                return j if s[j - 1] == ")" and j - 1 > start + 1 else None
            j += 1
        return None

    def _arith(self, start: int) -> str:
        """(( … )) / $(( … )) with `start` at the first parenthesis: no command, but its substitutions run."""
        s, j = self.s, self._arith_end(start)
        sub = _Lexer(s[start + 2 : j - 1])
        sub._dq(None)
        self.nested += sub.nested
        raw = s[self.i : j + 1]
        self.i = j + 1
        return raw

    def _param(self) -> str:
        s, start = self.s, self.i
        self.i += 2
        depth = 1
        while self.i < len(s):
            c = s[self.i]
            if c == "}":
                depth -= 1
                self.i += 1
                if depth == 0:
                    return s[start : self.i]
            elif c == "{":
                depth += 1
                self.i += 1
            elif c == "\\":
                self.i += 2
            elif c == "`":
                self._backtick()
            elif c == "$":
                self._dollar(in_dq=True)
            elif c == '"':
                self.i += 1
                self._dq('"')
            elif c == "'":
                j = s.find("'", self.i + 1)
                if j < 0:
                    raise ParseError("unterminated '")
                self.i = j + 1
            else:
                self.i += 1
        raise ParseError("unterminated ${")

    def _backtick(self, in_dq: bool = False) -> str:
        self.open = True
        s, j, buf = self.s, self.i + 1, []
        escapes = '`\\$"' if in_dq else "`\\$"
        while j < len(s) and s[j] != "`":
            if s[j] == "\\" and j + 1 < len(s) and s[j + 1] in escapes:
                buf.append(s[j + 1])
                j += 2
                continue
            buf.append(s[j])
            j += 1
        if j >= len(s):
            raise ParseError("unterminated `")
        self.nested.append("".join(buf))
        raw = s[self.i : j + 1]
        self.i = j + 1
        return raw

    def _heredoc(self, strip: bool) -> dict:
        self._blanks()
        start = self.i
        if self.i >= len(self.s) or self.s[self.i] in WORD_END:
            raise ParseError("heredoc without a delimiter")
        delim = self._word()
        doc = {
            "delim": delim,
            "strip": strip,
            "expand": not any(q in self.s[start : self.i] for q in "'\"\\"),
            "body": "",
        }
        self.pending.append(doc)
        return doc

    def _bodies(self) -> None:
        """Read the pending heredoc bodies (a missing delimiter line ends the body at the end of the text, as bash)."""
        s = self.s
        for doc in self.pending:
            lines = []
            while self.i < len(s):
                j = s.find("\n", self.i)
                line = s[self.i :] if j < 0 else s[self.i : j]
                self.i = len(s) if j < 0 else j + 1
                if (line.lstrip("\t") if doc["strip"] else line) == doc["delim"]:
                    break
                lines.append(line)
            doc["body"] = "\n".join(lines)
            if doc["expand"]:
                sub = _Lexer(doc["body"])
                sub._dq(None)
                self.nested += sub.nested
        self.pending = []


def _group(tokens: list[tuple]) -> list[Simple]:
    """Simple commands of the token list: reserved words, for / select / case headers, case patterns and [[ … ]]
    give no command."""
    cmds: list[Simple] = []
    cur, piped = Simple(), None
    case: list[str] = []  # each open case: "pattern" or "body"

    def end(op: str) -> None:
        nonlocal cur, piped
        if not cur.drop and (cur.words or cur.redirects or cur.heredocs):
            cur.stdin_from = piped
            cmds.append(cur)
            piped = cur if op in ("|", "|&") else None
        else:
            piped = None
        cur = Simple()

    i = 0
    while i < len(tokens):
        kind, val = tokens[i]
        i += 1
        if case and case[-1] == "pattern":
            if kind == "w" and val == "esac":
                case.pop()
            elif kind == "op" and val == ")":
                case[-1] = "body"
            continue
        if kind == "op":
            if cur.drop == "[[" and val in ("&&", "||", "(", ")"):
                continue
            end(val)
            if val in (";;", ";&", ";;&") and case:
                case[-1] = "pattern"
            continue
        if kind == "redir":
            if i >= len(tokens) or tokens[i][0] != "w":
                raise ParseError(f"{val} without a target")
            cur.redirects.append((val, tokens[i][1]))
            i += 1
            continue
        if kind == "heredoc":
            cur.heredocs.append(val)
            continue
        if cur.drop:
            if cur.drop == "[[" and val == "]]":
                cur.drop = "]]"
            elif cur.drop == "case" and val == "in" and len(cur.words) >= 2:
                cur = Simple()
                case.append("pattern")
                continue
            cur.words.append(val)
            continue
        if not cur.words:
            if val in RESERVED:
                continue
            if val == "esac" and case:
                case.pop()
                continue
            if val in ("for", "select", "case", "[["):
                cur.drop = val
                cur.words.append(val)
                continue
            if val == "function":
                if i < len(tokens) and tokens[i][0] == "w":
                    i += 1
                if tokens[i : i + 2] == [("op", "("), ("op", ")")]:
                    i += 2
                continue
        cur.words.append(val)
    end("\n")
    return cmds


# --- decisions -----------------------------------------------------------------------------------------------------
def on_desktop() -> bool:
    try:
        return all(os.stat(p).st_uid == 0 for p in DESKTOP_MARKERS)
    except OSError:
        return False


def decide(command: str, cwd: str | None = None, desktop: bool | None = None) -> list[Hit]:
    """What `command` would do that the guard denies (empty: no answer)."""
    if not isinstance(command, str):
        raise TypeError("the command is not a string")
    ctx = Ctx(cwd=cwd, desktop=on_desktop() if desktop is None else desktop)
    try:
        return _decide(command, ctx)
    except Exception:  # a split error: the rule for a command the guard cannot split
        return _filter(scan_text(command), ctx)


def _filter(hits: list[Hit], ctx: Ctx) -> list[Hit]:
    return [h for h in dict.fromkeys(hits) if not ctx.desktop or h.kind in DESKTOP_DENIES]


def _decide(text: str, ctx: Ctx) -> list[Hit]:
    if ctx.depth > MAX_DEPTH or len(text) > MAX_LEN:
        return _filter(scan_text(text), ctx)
    try:
        lex = _Lexer(text)
        cmds = _group(lex.tokens())
    except (ParseError, RecursionError):
        return _filter(scan_text(text), ctx)
    hits: list[Hit] = []
    for inner in lex.nested:
        hits += _decide(inner, ctx.deeper())
    cwd = ctx.cwd
    for c in cmds:
        hits += _check(c, ctx._replace(cwd=cwd))
        cwd = _cd(c, cwd)
    return _filter(hits, ctx)


def scan_text(text: str) -> list[Hit]:
    """A command the guard cannot split: a make target other than READ_ONLY_MAKE_TARGETS in the words after make, a
    cdk verb after cdk, an AWS call that is not a read, a CLI call the CLI rule denies, pai-run, `pai-gui <app>`,
    bootstrap.py with a word other than its check, run_catalog.py with a word other than its reads, alpasim_batch.py
    without its read options, a labelling tool adapter with --yes, a git push to GitHub or gh pr merge (_publish), or a
    launcher in the words of the raw text."""
    toks = TEXT_WORD.findall(text)
    names = [os.path.basename(t) for t in toks]
    clis = set(cli_names())
    calls = [
        "make"
        if n in ("make", "gmake")
        else "aws"
        if n == "aws"
        else "cli"
        if n in clis or CLI_MODULE_NAME.fullmatch(t)
        else ""
        for n, t in zip(names, toks)
    ]
    starts = [k for k, c in enumerate(calls) if c]
    ends = dict(zip(starts, starts[1:] + [len(toks)]))  # a call's words end where the next starts: linear in the text
    # The words of git and gh end at the next call, git or gh (the words of the calls above do not change)
    marks = [k for k, n in enumerate(names) if calls[k] or n in PUBLISHERS]
    publish_ends = dict(zip(marks, marks[1:] + [len(toks)]))
    # The words of alpasim_batch.py end at the next call or the next alpasim_batch.py
    batches = [k for k, n in enumerate(names) if calls[k] or n == "alpasim_batch.py"]
    batch_ends = dict(zip(batches, batches[1:] + [len(toks)]))
    flat = Ctx(depth=MAX_DEPTH + 1)  # no nested decisions: the scan reads every word of the text itself
    hits: list[Hit] = []
    if {"cdk", "aws-cdk"} & {n.split("@")[0] for n in names}:
        hits += _cdk(toks)
    fed = None  # an xargs or parallel before a CLI call may feed it
    for k, n in enumerate(names):
        words = toks[k + 1 : ends.get(k, k + 2)]
        fed = n if n in FEEDERS else fed
        if calls[k] == "make":
            hits += _make([t for t in words if re.match(r"[\w-]", t)], {}, flat)  # not `]` or `,`
        elif calls[k] == "aws":
            hits += _aws(words)
        elif calls[k] == "cli":
            hits += _cli(n, words, flat._replace(fed=fed))
        elif n == "pai-run":
            hits.append(Hit(PAI_RUN, RUN))
        elif n == "pai-gui":
            hits += _desktop_tool(n, words, flat)
        elif n == "bootstrap.py":
            hits += _bootstrap(toks[k], toks[k + 1 : k + 2], fed)
        elif n == "run_catalog.py":
            hits += _run_catalog(toks[k], toks[k + 1 : k + 2], fed)
        elif n == "alpasim_batch.py":
            hits += _alpasim_batch(toks[k], toks[k + 1 : batch_ends[k]], fed)
        elif _is_partner(toks[k]):
            hits += _partner(toks[k], toks[k + 1 :], fed)
        else:
            hits += _launcher(toks[k], words, {}, flat)
            hits += _publish(n, toks[k + 1 : publish_ends[k]], fed) if n in PUBLISHERS else []
    return [Hit(f"{h.what} (read from a command the guard could not split)", h.kind) for h in dict.fromkeys(hits)]


def _skip_options(words: list[str], i: int, valued: str) -> int:
    """Index of the first word after the options at words[i:] (short options in `valued` take a value)."""
    while i < len(words) and words[i].startswith("-") and words[i] != "-":
        opt = words[i]
        i += 1
        if opt == "--":
            break
        if opt.startswith("--"):
            i += "=" not in opt and opt in LONG_VALUED
            continue
        for k, c in enumerate(opt[1:], 1):
            if c in valued:
                i += k == len(opt) - 1  # -u user; -uuser carries its value
                break
    return i


def _split(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError as e:
        raise ParseError(str(e)) from e


def _unwrap(words: list[str]) -> tuple[dict, list[str]]:
    """(variables set before the command, the command and its arguments) without prefixes and wrappers."""
    assigns, i = {}, 0
    while i < len(words):
        w = words[i]
        m = ASSIGN_WORD.match(w)
        if m:
            assigns[w[: m.end()].rstrip("+=")] = w[m.end() :]
            i += 1
            continue
        name = os.path.basename(w)
        if name in PY_RUNNERS:
            rest = _py_runner(name, words, i)
            if rest is None:
                break
            more, rest = _unwrap(rest)
            return {**assigns, **more}, rest
        if name not in WRAPPERS:
            break
        if name == "command" and {"-v", "-V"} & set(words[i + 1 : i + 3]):
            return assigns, []  # command -v prints, it does not run
        j = _skip_options(words, i + 1, WRAPPERS[name])
        if name == "env":
            opts = words[i + 1 : j]
            for k, o in enumerate(opts):
                value = None
                if o in ("-S", "--split-string") and k + 1 < len(opts):
                    value = opts[k + 1]
                elif o.startswith("--split-string="):
                    value = o.split("=", 1)[1]
                elif o.startswith("-S") and len(o) > 2:
                    value = o[2:]
                if value is not None:
                    more, rest = _unwrap(_split(value) + words[j:])
                    return {**assigns, **more}, rest
        if name == "timeout":
            j += 1  # the duration
        i = j
    return assigns, words[i:]


def _py_runner(name: str, words: list[str], i: int) -> list[str] | None:
    """The command that `uv run`, `uv tool run`, `uvx` or `pipx run` at words[i] runs (None: another subcommand). uv
    run's -m / --module and -s / --script, and a .py file, run Python: they come back as `python -m …` / `python …`."""
    j = _skip_options(words, i + 1, PY_RUNNER_VALUED)
    sub = next((s for s in PY_RUNNERS[name] if tuple(words[j : j + len(s)]) == s), None)
    if sub is None:
        return None
    k = _skip_options(words, j + len(sub), PY_RUNNER_VALUED)
    flags, rest = set(words[i + 1 : k]), words[k:]
    if rest and flags & {"-m", "--module"}:
        return ["python", "-m", *rest]
    if rest and (flags & {"-s", "--script", "--gui-script"} or rest[0].endswith(".py")):
        return ["python", *rest]
    return rest


def _cd(cmd: Simple, cwd: str | None) -> str | None:
    if cwd is None:
        return None
    _, w = _unwrap(cmd.words)
    if not w or w[0] not in ("cd", "pushd"):
        return cwd
    target = next((a for a in w[1:] if not a.startswith("-")), "~")
    if "$" in target or "`" in target:
        return None
    return os.path.normpath(os.path.join(cwd, os.path.expanduser(target)))


def _check(cmd: Simple, ctx: Ctx) -> list[Hit]:
    """What one simple command would do that the guard denies."""
    hits = [
        Hit(f"writes `{t}`, a file of the agent guard", GUARD)
        for op, t in cmd.redirects
        if ">" in op and not re.fullmatch(r"\d+|-", t) and _protected(t, ctx.cwd, tree=False)
    ]
    assigns, words = _unwrap(cmd.words)
    if not words:
        return hits
    name, args = os.path.basename(words[0]), words[1:]
    if name in SHELLS:
        hits += _shell(args, cmd, assigns, ctx)
    elif name == "eval":
        hits += _decide(" ".join(args), ctx.deeper())
    elif name in FEEDERS:
        hits += _feeder(name, args, cmd, ctx)
    elif name in ("source", "."):
        hits += _launcher(args[0], args[1:], assigns, ctx) if args else []
    elif name in ("make", "gmake"):
        hits += _make(args, assigns, ctx)
    elif name == "aws":
        hits += _aws(args)
    elif name == "cdk":
        hits += _cdk(args)
    elif name in NODE_RUNNERS:
        hits += _node(args, ctx)
    elif name == "ssh":
        hits += _ssh(args, cmd, ctx)
    elif name in DESKTOP_TOOLS and name not in cli_names():  # before _is_cli: pai-run, pai-fiftyone name pipeline_cli
        hits += _desktop_tool(name, args, ctx)
    elif _is_cli(words[0], ctx.cwd):
        hits += _cli(name, args, ctx) + _launcher(words[0], args, assigns, ctx)
    elif name == "find":
        hits += _find(args, ctx)
    elif name == "watch":
        rest = words[_skip_options(words, 1, "n") :]
        hits += _decide(" ".join(rest), ctx.deeper()) if rest else []
    elif INTERPRETER.fullmatch(name):
        hits += _interpreter(name, args, cmd, assigns, ctx)
    else:
        hits += (
            _writes(name, args, ctx.cwd)
            + _patches(name, args, cmd, ctx.cwd)
            + _http(name, args)
            + _publish(name, args, ctx.fed)
            + _script(words[0], args, assigns, ctx)
        )
        if _opaque(words[0]):  # "${PYTHON:-python3}" -I scripts/run_catalog.py …: the program may be python
            k = next((k for k, a in enumerate(args) if os.path.basename(a) == "run_catalog.py"), None)
            hits += _run_catalog(args[k], args[k + 1 :], ctx.fed) if k is not None else []
            k = next((k for k, a in enumerate(args) if os.path.basename(a) == "alpasim_batch.py"), None)
            hits += _alpasim_batch(args[k], args[k + 1 :], ctx.fed) if k is not None else []
            k = next((k for k, a in enumerate(args) if _is_partner(a)), None)
            hits += _partner(args[k], args[k + 1 :], ctx.fed) if k is not None else []
    hits += _secret_read(name, args)
    return hits


# The desktop's secret files (the per-launch DCV token and passwords under /run/desktop/, the registry logins in
# ~/.docker/config.json), the AWS credential files and caches of the operator (~/.aws/credentials, ~/.aws/sso/cache/,
# ~/.aws/cli/cache/) and the clipboard, where `pai desktop password` puts a password: a read prints a secret into the
# conversation. Also as an AWS CLI file:// or curl @ operand, and with repeated or ./ slashes.
# Best effort, as the rest: a path behind a variable or a cd is not seen.
SECRET_FILE = re.compile(
    r"(^|[=:'\"@])(?:file:/*)?(?:/|\./)*("
    r"run/+(?:\./+)*desktop/"
    r"|(?:~|\$HOME|\$\{HOME\}|/*home/+[^/\s]+|/*root|/*Users/+[^/\s]+)/+(?:\./+)*"
    r"\.(?:docker/+config\.json|aws/+(?:credentials|sso/+cache/|cli/+cache/))"
    r")"
)
CLIPBOARD_READERS = {"pbpaste": (), "wl-paste": (), "xclip": ("-o", "-out"), "xsel": ("-o", "--output")}


def _secret_read(name: str, args: list[str]) -> list[Hit]:
    """A read of a secret file of the desktop, or of the clipboard (xclip and xsel only with their output flag)."""
    if any(SECRET_FILE.search(a) for a in args):
        return [Hit(f"`{name}` reads a secret file ({DESKTOP_PLACES})", REVEAL)]
    flags = CLIPBOARD_READERS.get(name)
    if flags is None:
        return []
    if not flags or any(a in flags or (name == "xsel" and re.fullmatch(r"-[a-zA-Z]*o[a-zA-Z]*", a)) for a in args):
        return [Hit(f"`{name}` prints the clipboard, where `pai desktop password` puts a password", REVEAL)]
    return []


# The folders that hold a secret file of SECRET_FILE: a search of one (Grep) reads the files in it
SECRET_DIRS = re.compile(r"/(?:run|home|root|Users|(?:(?:home|Users)/[^/]+|root)(?:/\.docker|/\.aws(?:/sso|/cli)?)?)?")
DESKTOP_PLACES = "/run/desktop/, ~/.docker/config.json, ~/.aws/credentials, ~/.aws/sso/cache/, ~/.aws/cli/cache/"


def _secret_path(word: str, cwd: Optional[str], tree: bool = False) -> bool:
    """`word` is a secret file of the desktop (SECRET_FILE) after ~ and $HOME expand and links resolve, or with `tree`
    a folder that holds one: the path of a Read or Grep call (a Grep of a folder reads the files in it)."""
    home = os.path.expanduser("~")
    path = os.path.expanduser(re.sub(r"^\$(?:HOME|\{HOME\})(?=/|$)", lambda _: home, word))
    if not os.path.isabs(path):
        if cwd is None:
            return bool(SECRET_FILE.search(word))
        path = os.path.join(cwd, path)
    try:
        paths = {os.path.normpath(path), os.path.realpath(path)}
    except (OSError, ValueError):  # a NUL in the path: the guard cannot resolve it
        return True
    own = (  # also a home outside /home and /Users
        "/run/desktop",
        os.path.join(home, ".docker", "config.json"),
        os.path.join(home, ".aws", "credentials"),
        os.path.join(home, ".aws", "sso", "cache"),
        os.path.join(home, ".aws", "cli", "cache"),
    )
    # A home that is a link (/home/<user> -> /local/home/<user>): a resolved path names the link's target
    own += tuple(os.path.join(os.path.realpath(home), os.path.relpath(s, home)) for s in own if s.startswith(home))
    for p in paths:
        p = "/" + p.lstrip("/")  # //run is /run
        if SECRET_FILE.match(p + "/") or any(p == s or p.startswith(s + "/") for s in own):
            return True
        if tree and (SECRET_DIRS.fullmatch(p) or any(s.startswith(p.rstrip("/") + "/") for s in own)):
            return True
    return False


def secret_file_reads(tool: str, paths: list, cwd: Optional[str], tree: bool) -> list[Hit]:
    """A read tool's call on a secret file of the desktop, or with `tree` a search of a folder that holds one."""
    return [
        Hit(f"{tool} of `{p}` reads a secret file of the desktop ({DESKTOP_PLACES})", REVEAL)
        for p in paths
        if isinstance(p, str) and p and _secret_path(p, cwd, tree)
    ]


def _bootstrap(path: str, args: list[str], fed: Optional[str] = None) -> list[Hit]:
    """tools/bootstrap.py (by its file name, from any directory or path) with a word other than its read-only check
    (no word: its help), or with words that xargs or parallel add (fed)."""
    if os.path.basename(path) != "bootstrap.py":
        return []
    sub = fed or next((a for a in args if a not in BOOTSTRAP_READS), None)
    shown = " ".join(["tools/bootstrap.py", *(args or ["…"])])
    return [Hit(f"`{shown}` {BOOTSTRAP_INSTALL}", RUN)] if sub else []


def _run_catalog(path: str, args: list[str], fed: Optional[str] = None) -> list[Hit]:
    """scripts/run_catalog.py (by its file name, from any directory or path) with a command other than its reads (no
    command: its help), a command word that the shell expands, or words that xargs or parallel add (fed)."""
    if os.path.basename(path) != "run_catalog.py":
        return []
    sub = next((a for a in args if not a.startswith("-")), None)
    if not (fed or (sub is not None and (sub not in RUN_CATALOG_READS or _opaque(sub)))):
        return []
    return [Hit(f"`scripts/run_catalog.py {sub or '…'}` {RUN_CATALOG_WRITE.format(cli=cli_prog())}", RUN)]


def _alpasim_batch(path: str, args: list[str], fed: Optional[str] = None) -> list[Hit]:
    """scripts/alpasim_batch.py (by its file name, from any directory or path) without a read option
    (ALPASIM_BATCH_READS) before a `--` or a word that the shell expands, with --collect or a prefix of it before a
    `--` (argparse takes a prefix, and --collect runs before --plan is read), or with words that xargs or parallel
    add."""
    if os.path.basename(path) != "alpasim_batch.py":
        return []
    head = args[: args.index("--")] if "--" in args else args
    if any(len(w) > 2 and "--collect".startswith(w) for w in (a.split("=", 1)[0] for a in head)):
        return [Hit(f"`scripts/alpasim_batch.py` {ALPASIM_BATCH_RUN.format(cli=cli_prog())}", RUN)]
    first = next((a for a in args if a == "--" or _opaque(a) or a.split("=", 1)[0] in ALPASIM_BATCH_READS), "--")
    if not fed and first.split("=", 1)[0] in ALPASIM_BATCH_READS:
        return []
    return [Hit(f"`scripts/alpasim_batch.py` {ALPASIM_BATCH_RUN.format(cli=cli_prog())}", RUN)]


def _script(path: str, args: list[str], assigns: dict, ctx: Ctx) -> list[Hit]:
    """The rules of the files that the guard knows by their path: a bin/ launcher, tools/bootstrap.py,
    scripts/run_catalog.py, scripts/alpasim_batch.py and a labelling tool adapter."""
    return (
        _launcher(path, args, assigns, ctx)
        + _bootstrap(path, args, ctx.fed)
        + _run_catalog(path, args, ctx.fed)
        + _alpasim_batch(path, args, ctx.fed)
        + _partner(path, args, ctx.fed)
    )


def _is_partner(path: str) -> bool:
    """A labelling tool adapter: a file name of PARTNER_ADAPTERS, or a .py file in a partner/ folder."""
    p = Path(path)
    return p.name in PARTNER_ADAPTERS or (p.suffix == ".py" and p.parent.name == "partner")


def _partner(path: str, args: list[str], fed: Optional[str] = None) -> list[Hit]:
    """A labelling tool adapter (by its file name or folder, from any directory) with --yes or an abbreviation of it
    (argparse takes --y and --ye), a word that the shell expands (but in convert, which works locally), or words that
    xargs or parallel add (fed)."""
    if not _is_partner(path):
        return []
    sub = next((a for a in args if not a.startswith("-")), None)
    yes = any(len(o) > 2 and "--yes".startswith(o) for o in (a.split("=", 1)[0] for a in args))
    shell = any(_opaque(a) for a in args) and (sub != "convert" or _opaque(sub))
    if not (fed or yes or shell):
        return []
    what = f"`scripts/partner/{Path(path).name} {sub or '…'}` with --yes, or with words the guard cannot see,"
    return [Hit(f"{what} {PARTNER_SEND}", RUN)]


def _feeder(name: str, args: list[str], cmd: Simple, ctx: Ctx) -> list[Hit]:
    """xargs CMD… and parallel CMD… ::: ARGS: CMD is judged as run by the feeder (ctx.fed: a CLI call is denied whatever
    its words). parallel without CMD runs each ARG, or each line of its input, as a command."""
    rest, sub = args[_skip_options(args, 0, FEEDERS[name]) :], ctx.deeper(fed=name)
    if sub.depth > MAX_DEPTH:
        return scan_text(" ".join([name, *args]))
    if name == "parallel":
        cut = next((k for k, a in enumerate(rest) if a in PARALLEL_ARGS), len(rest))
        if cut == 0:
            texts = [a for a in rest if a not in PARALLEL_ARGS] if rest else _stdin_texts(cmd)
            return [h for t in texts for h in _decide(t, sub)]
        rest = rest[:cut]
    return _check(Simple(words=rest), sub) if rest else []


def _stdin_texts(cmd: Simple) -> list[str]:
    """What a program reading stdin gets: heredoc bodies, here-strings, and echo / printf / cat text piped into it."""
    texts = [doc["body"] for doc in cmd.heredocs] + [t for op, t in cmd.redirects if op == "<<<"]
    if cmd.stdin_from is not None:
        _, prev = _unwrap(cmd.stdin_from.words)
        name = os.path.basename(prev[0]) if prev else ""
        if name == "echo":
            texts.append(" ".join(a for a in prev[1:] if not re.fullmatch(r"-[neE]+", a)).replace("\\n", "\n"))
        elif name == "printf":
            texts += [a.replace("\\n", "\n") for a in prev[1:]]
        elif name == "cat" and len(prev) == 1:
            texts += [doc["body"] for doc in cmd.stdin_from.heredocs]
    return texts


def _shell(args: list[str], cmd: Simple, assigns: dict, ctx: Ctx) -> list[Hit]:
    """bash -c '<command>' (also -lc, -euo pipefail -c, …), bash <script>, or bash reading stdin; bash -n only parses."""
    i, c_flag, s_flag, n_flag, i_flag = 0, False, False, False, False
    while i < len(args):
        a = args[i]
        if a in ("--", "-"):
            i += 1
            break
        if a in ("--rcfile", "--init-file"):
            i += 2
            continue
        if a.startswith("--"):
            i += 1
            continue
        if a[:1] in "-+" and len(a) > 1:
            i += 1
            c_flag |= "c" in a[1:]
            s_flag |= "s" in a[1:]
            n_flag |= a[0] == "-" and "n" in a[1:]
            i_flag |= "i" in a[1:]
            i += sum(f in "oO" for f in a[1:])  # -o pipefail: the option's name
            continue
        break
    if n_flag and not i_flag:
        return []  # -n (noexec) reads the commands and runs none; an interactive shell ignores it
    rest = args[i:]
    if c_flag:
        return _decide(rest[0], ctx.deeper()) if rest else []
    if rest and not s_flag:
        return _launcher(rest[0], rest[1:], assigns, ctx)
    return [h for t in _stdin_texts(cmd) for h in _decide(t, ctx.deeper())]


def _ssh(args: list[str], cmd: Simple, ctx: Ctx) -> list[Hit]:
    """The remote command of ssh (any host): it runs on the far side, under the desktop rules."""

    def skip(i: int) -> int:
        while i < len(args) and args[i].startswith("-") and args[i] != "-":
            a = args[i]
            i += 1
            if a == "--":
                break
            for k, c in enumerate(a[1:], 1):
                if c in SSH_VALUED:
                    i += k == len(a) - 1
                    break
        return i

    i = skip(0)
    if i >= len(args):
        return []
    rest = args[skip(i + 1) :]
    remote = ctx.deeper(desktop=True, cwd=None)
    if rest:
        return _decide(" ".join(rest), remote)
    return [h for t in _stdin_texts(cmd) for h in _decide(t, remote)]


def _desktop_tool(name: str, args: list[str], ctx: Ctx) -> list[Hit]:
    if name == "pai-run":
        return [Hit(PAI_RUN, RUN)]
    if name == "pai-fiftyone" and args[:1] == ["confirm"]:  # confirm TEXT ARGV…: runs ARGV as is after its dialog
        argv = args[2:]
        if ctx.depth > MAX_DEPTH:
            return scan_text(" ".join(argv))
        return _check(Simple(words=argv), ctx.deeper()) if argv else []
    if name == "pai-sfn":
        sub = args[0] if args else ""
        if sub not in PAI_SFN_READS and not sub.isdigit():
            return [Hit(f"`pai-sfn {sub}` is not one of its reads ({', '.join(PAI_SFN_READS[1:])})", RUN)]
    if name in ("pai-password", "pai-cvat") and "--show" in args:
        return [Hit(f"`{name} --show` prints a desktop password", REVEAL)]
    if name == "pai-gui" and (args[0] if args else "") not in PAI_GUI_READS:  # any other word starts an app
        return [Hit(PAI_GUI.format(app=args[0], cli=cli_prog()), RUN)]
    if name == "sim-auto-drive" and not {"-h", "--help"} & set(args):  # it starts the world model on the GPU
        return [Hit(PAI_GUI.format(app=name, cli=cli_prog()), RUN)]
    return []


@functools.lru_cache(maxsize=1)
def cli_names() -> tuple[str, ...]:
    """The operator CLI's names: the [project.scripts] keys of pyproject.toml whose value starts with pipeline_cli."""
    try:
        m = PROJECT_SCRIPTS.search((REPO / "pyproject.toml").read_text())
    except OSError:
        return ()
    return tuple(CLI_SCRIPT.findall(m.group(1))) if m else ()


def cli_prog() -> str:
    """The CLI as a reason names it: its first name, else the module."""
    names = cli_names()
    return names[0] if names else f"python3 -m {CLI_MODULE}"


def cli_kind(path) -> str:
    """The CLI kind of the command at `path` (its leading words): the longest prefix in CLI_KINDS, else run."""
    path = list(path)[:CLI_DEPTH]  # no key is longer: a call of many words costs no more
    for n in range(len(path), 0, -1):
        kind = CLI_KINDS.get(" ".join(path[:n]))
        if kind:
            return kind
    return RUN


def _is_cli(word: str, cwd: str | None) -> bool:
    """`word` runs the operator CLI: a name of cli_names() on any path (pai, .venv/bin/pai, ~/.local/bin/pai), or a
    file outside the checkout or in its .venv whose first 4 KB name pipeline_cli (a console script a rename left).
    The checkout's own scripts name the CLI in their hints and keep their own rules."""
    if os.path.basename(word) in cli_names():
        return True
    path = os.path.expanduser(word)
    if "/" not in path:
        path = str(REPO / ".venv/bin" / path)
    elif not os.path.isabs(path):
        if cwd is None:
            return False
        path = os.path.join(cwd, path)
    try:
        path = os.path.realpath(path)
        inside = path.startswith(str(REPO) + os.sep) and not path.startswith(str(REPO / ".venv") + os.sep)
        if inside or not os.path.isfile(path):  # a regular file only: opening a FIFO would block the hook
            return False
        with open(path, "rb") as f:
            return CLI_MODULE.encode() in f.read(4096)
    except (OSError, ValueError):  # ValueError: a NUL in the word
        return False


def _opaque(word: str) -> bool:
    """The shell expands part of the word, so the program may get --yes or another command (a word that did not come
    from the lexer is judged by its characters)."""
    return word.open if isinstance(word, Word) else any(c in word for c in "$`*?[{")


def cli_path(args: list[str]) -> tuple[list[str], list[int]]:
    """The command path of a CLI call (its leading words, `--` skipped: groups take no options) and their positions in
    `args`, the words after the program."""
    path, pos = [], []
    for k, a in enumerate(args):
        if a == "--":
            continue
        if a.startswith("-"):
            break
        path.append(a)
        pos.append(k)
    return path, pos


def _cli(prog: str, args: list[str], ctx: Ctx) -> list[Hit]:
    """One call of the operator CLI. Rule 1: --yes, words from xargs or parallel, or a word the shell expands (each
    could be --yes), denies as run, whatever the kind. Rule 2: a secret command, in every form. Rule 4: `desktop ssh
    -- CMD` runs CMD on the desktop."""
    path, pos = cli_path(args)
    shown, hits = "`" + " ".join([prog, *path[:2]]) + "`", []
    if cli_kind(path) == REVEAL:
        hits.append(Hit(f"{shown} is a secret command of the operator CLI: it prints or handles a secret", REVEAL))
    if any(a == "--yes" or a.startswith("--yes=") for a in args):
        hits.append(
            Hit(f"{shown} --yes starts it (it deploys, destroys, uploads or starts billed work); {CLI_PLAN}", RUN)
        )
    elif ctx.fed:
        hits.append(
            Hit(
                f"{shown} gets words from `{ctx.fed}`, which the guard cannot see (one could be --yes): write "
                f"the command out; {CLI_PLAN}",
                RUN,
            )
        )
    elif any(_opaque(a) for a in args):
        hits.append(
            Hit(
                f"{shown} has a word the shell expands ($, a backtick, a glob or a brace), which could be --yes "
                f"or another command: write the words out; {CLI_PLAN}",
                RUN,
            )
        )
    if path[:2] == ["desktop", "ssh"] and ctx.depth <= MAX_DEPTH:  # after `--` (R6), else every tail
        rest = args[pos[1] + 1 :]
        tails = (
            [rest[rest.index("--") + 1 :]] if "--" in rest else [rest[k:] for k, a in enumerate(rest) if a[:1] != "-"]
        )
        hits += [h for t in tails if t for h in _decide(" ".join(t), ctx.deeper(desktop=True, cwd=None))]
    return hits


def _make(args: list[str], assigns: dict, ctx: Ctx) -> list[Hit]:
    """Every target other than READ_ONLY_MAKE_TARGETS, whatever the Makefile (make -C <older checkout>) holds."""
    targets, values, i = [], dict(assigns), 0
    while i < len(args):
        a = args[i]
        if a.startswith("-") and a != "-":
            i = _skip_options(args, i, "CfIoWE")  # -C <dir>, -f <file>, …
            continue
        m = MAKE_ASSIGN.match(a)
        if m:
            values[m.group(1)] = a[m.end() :]
        elif not re.fullmatch(r"[0-9.]+", a):  # the 4 of -j 4 / -l 2.5 is no target
            targets.append(a)
        i += 1
    hits = []
    for t in targets:
        if t in READ_ONLY_MAKE_TARGETS:
            continue
        if t == "desktop-password" and values.get("SHOW") == "1":
            hits.append(Hit("`make desktop-password SHOW=1` prints the desktop's password", REVEAL))
        elif t == "ui" and values.get("OPERATE") == "1":
            hits.append(
                Hit(
                    "`make ui OPERATE=1` serves the console whose Start, Relaunch, Ingest upload, Search, "
                    "cache fill and desktop menu start billed work or upload to AWS",
                    RUN,
                )
            )
        elif t in SECRET_MAKE_TARGETS:
            hits.append(Hit(f"`make {t}` {SECRET_MAKE_TARGETS[t]}", REVEAL))
        elif t == "bootstrap":
            hits.append(Hit(f"`make bootstrap` {BOOTSTRAP_INSTALL}", RUN))
        elif t == "prerequisites":
            hits.append(Hit(f"`make prerequisites` {MAKE_PREREQUISITES}", RUN))
        else:
            hits.append(Hit(f"`make {t}`: {MAKE_RETIRED.format(cli=cli_prog())}", RUN))
        if t == "desktop-ssh" and values.get("RUN") and ctx.depth <= MAX_DEPTH:
            hits += _decide(values["RUN"], ctx.deeper(desktop=True, cwd=None))
    return hits


def _cdk(args: list[str]) -> list[Hit]:
    return [Hit(f"`cdk {v}` deploys, destroys or changes stacks or assets", RUN) for v in CDK_VERBS if v in args]


def _node(args: list[str], ctx: Ctx) -> list[Hit]:
    """npx / npm exec / pnpm / yarn / bunx: the cdk CLI anywhere in the words, or npx -c '<command>'."""
    for k, a in enumerate(args):
        if a in ("-c", "--call") and k + 1 < len(args):
            return _decide(args[k + 1], ctx.deeper())
        if os.path.basename(a.split("=")[-1]).split("@")[0] in ("cdk", "aws-cdk"):
            return _cdk(args[k + 1 :])
    return []


def _option(args: list[str], name: str) -> str | None:
    for k, a in enumerate(args):
        if a == name and k + 1 < len(args):
            return args[k + 1]
        if a.startswith(name + "="):
            return a[len(name) + 1 :]
    return None


def _http(name: str, args: list[str]) -> list[Hit]:
    """curl / wget to the pipeline UI's /api/ on this machine with a method other than GET or HEAD."""
    if name not in ("curl", "wget") or not any(UI_API_URL.match(a) for a in args):
        return []
    method, body = None, False
    for k, a in enumerate(args):
        nxt = args[k + 1] if k + 1 < len(args) else ""
        if name == "curl" and a in ("-X", "--request"):
            method = nxt
        elif name == "curl" and a.startswith("-X"):
            method = a[2:]
        elif name == "wget" and a == "--method":
            method = nxt
        elif a.startswith(("--request=", "--method=")):
            method = a.split("=", 1)[1]
        elif a.split("=", 1)[0] in (CURL_BODY if name == "curl" else WGET_BODY):
            body = True
        elif name == "curl" and a[:1] == "-" and a[1:2] != "-" and any(f in a[1:] for f in "dFT"):
            body = True  # -d, -F, -T, also in a group (-sd)
    write = method.upper() not in ("GET", "HEAD") if method else body
    return [Hit(f"`{name}` sends {UI_API_WRITE.format(cli=cli_prog())}", RUN)] if write else []


def _push_valued(word: str) -> Optional[str]:
    """The long option of GIT_PUSH_VALUED that `word` (its part before =) names, or None. git takes a prefix of a long
    option's name, and a prefix of two options is an error in git, so any option that the prefix starts counts."""
    opt = word.split("=", 1)[0]
    if len(opt) < 3 or not opt.startswith("--"):
        return None
    return next((v for v in sorted(GIT_PUSH_VALUED) if v.startswith(opt)), None)


def _git_config(start: Optional[str]) -> str:
    """The text of the git config of the repository at or above `start` (a .git folder, or the gitdir: of a .git
    file of a worktree, with the commondir's config). Empty when there is none. No process: the hook reads it."""
    d = os.path.abspath(start or os.getcwd())
    while True:
        dot = os.path.join(d, ".git")
        try:
            if os.path.isdir(dot):
                return Path(dot, "config").read_text(errors="replace")
            if os.path.isfile(dot):
                m = re.match(r"gitdir:\s*(.+)", Path(dot).read_text(errors="replace"))
                if m:
                    gd = os.path.join(d, m.group(1).strip())
                    common = Path(gd, "commondir")
                    base = os.path.join(gd, common.read_text().strip()) if common.is_file() else gd
                    return Path(base, "config").read_text(errors="replace")
                return ""
        except OSError:
            return ""
        up = os.path.dirname(d)
        if up == d:
            return ""
        d = up


def _remote_urls(config: str) -> dict[str, list[str]]:
    """{remote name: its url and pushurl values} of a git config text (best effort: no include, no insteadOf)."""
    out: dict[str, list[str]] = {}
    name = None
    for line in config.splitlines():
        s = line.strip()
        if s.startswith("["):
            m = re.fullmatch(r'\[\s*remote\s+"((?:[^"\\]|\\.)*)"\s*\]', s)
            name = m.group(1) if m else None
            continue
        m = re.fullmatch(r"(?i)(push)?url\s*=\s*(.*)", s)
        if name is not None and m:
            out.setdefault(name, []).append(m.group(2).strip().strip('"'))
    return out


def _push_remotes(config: str) -> list[str]:
    """The remotes that a git push without a repository can use: remote.pushDefault, every branch's pushRemote and
    remote, and origin."""
    found = re.findall(r"(?im)^\s*(?:pushdefault|pushremote|remote)\s*=\s*(\S+)\s*$", config)
    return [*found, "origin"]


def _publish(name: str, args: list[str], fed: Optional[str] = None) -> list[Hit]:
    """git push (also after git's own options: -C <dir>, -c <name>=<value>) whose repository (its first word that is
    not an option or an option's value, or --repo, also as a prefix such as --rep) names github.com or is the remote
    `github`; its refspecs and push options are not judged. A repository word that the shell expands can be either,
    and so can the words that xargs or parallel add (fed). gh pr merge, also with -R / --repo before merge. -h or
    --help as an option only prints; as the value of an option (git push -o -h, gh pr merge -t -h) it does not."""
    if name == "gh":
        path = [a for k, a in enumerate(args) if a[:1] != "-" and (k == 0 or args[k - 1] not in ("-R", "--repo"))]
        end = args.index("--") if "--" in args else len(args)
        helps = [
            a
            for k, a in enumerate(args[:end])
            if a in ("-h", "--help") and (k == 0 or args[k - 1] not in GH_MERGE_VALUED)
        ]
        if path[:2] != ["pr", "merge"] or helps:
            return []
        return [Hit(f"`gh pr merge` merges a pull request on GitHub: {PUBLISH}", RUN)]
    sub = _git(args, None)[0] if name == "git" else []
    rest = sub[1:]
    if sub[:1] != ["push"]:
        return []
    repos, positional, i = [], [], 0
    while i < len(rest):
        a = rest[i]
        i += 1
        if a == "--":
            positional += rest[i:]
            break
        if a in ("-h", "--help"):
            return []  # an option, not an option's value: git prints its usage and pushes nothing
        if not a.startswith("-"):
            positional.append(a)
            continue
        opt = _push_valued(a)
        if opt and "=" in a:
            repos += [a.split("=", 1)[1]] if opt == "--repo" else []
        elif opt or re.fullmatch(r"-[^-o]*o", a):
            repos += rest[i : i + 1] if opt == "--repo" else []
            i += 1
    repos = positional[:1] + repos
    named = [r for r in repos if GITHUB_URL.search(r) or r.lower() == GITHUB_REMOTE]
    if not named and not fed:
        # A remote of any name whose url or pushurl is on GitHub (the repository's own git config, from git -C)
        config = _git_config(_git(args, None)[1][0])
        urls = _remote_urls(config)
        names = [r for r in repos if not _opaque(r)] if repos else _push_remotes(config)
        named = [r for r in names if any(GITHUB_URL.search(u) for u in urls.get(r, []))]
    if named:
        return [Hit(f"`git push {named[0]}` pushes to GitHub: {PUBLISH}", RUN)]
    if fed:
        return [
            Hit(
                f"`git push` gets words from `{fed}`, which the guard cannot see (its remote can be GitHub): write "
                f"the command out; {PUBLISH}",
                RUN,
            )
        ]
    opaque = [r for r in repos if _opaque(r)]
    if opaque:
        return [
            Hit(
                f"`git push {opaque[0]}` pushes to a remote that the shell expands, which can be GitHub (write it "
                f"out): {PUBLISH}",
                RUN,
            )
        ]
    return []


def _abbrev(word: str, name: str) -> bool:
    """`word` (before an =) is the long option `name` or a prefix of it, which the AWS CLI's argparse also takes for
    the option when no other option starts with it (--with-decr is --with-decryption, --reg is --region)."""
    w = word.split("=", 1)[0]
    return len(w) > 2 and w.startswith("--") and name.startswith(w)


def _aws(args: list[str]) -> list[Hit]:
    pos, i = [], 0
    while i < len(args) and len(pos) < 2:
        a = args[i]
        i += 1
        if a.startswith("--") and "=" not in a:
            if any(_abbrev(a, o) for o in AWS_VALUED):
                i += 1
            elif a != "--" and not any(_abbrev(a, o) for o in AWS_FLAGS):
                return [
                    Hit(
                        f"`aws … {a[:40]}`: the guard does not know this option before the operation (it can take "
                        "the next word), so it cannot tell the call: write the AWS CLI's global options in full, "
                        "and the operation's options after the operation",
                        RUN,
                    )
                ]
        elif not a.startswith("-") or a == "-":
            pos.append(a)
    if not pos:
        return []
    hit = aws_hit(pos[0], pos[1] if len(pos) > 1 else "", args[i:])
    return [hit] if hit else []


def aws_hit(service: str, op: str, rest: list[str]) -> Hit | None:
    """Why `aws <service> <op> <rest>` is denied (None: a read)."""
    if not op or op == "help" or rest[:1] == ["help"]:
        if service == "configure" and not op:
            return Hit("`aws configure` writes the AWS CLI configuration and credentials", CHANGE)
        return None
    call, key = f"`aws {service} {op}`", (service, op)
    if key in AWS_SECRET_CALLS:
        return Hit(f"{call} {AWS_SECRET_CALLS[key]}", REVEAL)
    if service == "ssm" and op.startswith("get-parameter") and any(_abbrev(a, "--with-decryption") for a in rest):
        return Hit(f"{call} --with-decryption prints SecureString values", REVEAL)
    if (
        service == "ssm"
        and op.startswith("get-parameter")
        and any(_abbrev(a, o) for a in rest for o in ("--cli-input-json", "--cli-input-yaml"))
    ):
        # an input file can set WithDecryption: denied as a secret read
        return Hit(f"{call} with an input file can set WithDecryption and print SecureString values", REVEAL)
    if key == ("configure", "get") and any(re.search(r"(^|\.)aws_(secret_access_key|session_token)$", a) for a in rest):
        return Hit(f"{call} prints a secret key", REVEAL)
    if key in AWS_RUN_CALLS:
        return Hit(f"{call} {AWS_RUN_CALLS[key]}", RUN)
    if op == "wait" or op.startswith(AWS_READ_PREFIXES) or key in AWS_READ_CALLS:
        return None
    if service == "s3" and op in ("cp", "sync") and _s3_download(rest):
        return None
    if key == ("athena", "start-query-execution") and _athena_read(_option(rest, "--query-string")):
        return None
    if (
        key == ("ssm", "start-session")
        and _option(rest, "--document-name") in SSM_SESSION_DOCUMENTS
        and not any(_abbrev(a, "--document-name") and a.split("=", 1)[0] != "--document-name" for a in rest)
    ):  # a prefix of --document-name names a document that the guard does not read
        return None
    return Hit(f"{call} is not a read (reads: describe-, list-, get-, head-, …): it changes AWS resources", CHANGE)


def _s3_download(rest: list[str]) -> bool:
    """aws s3 cp / sync from s3:// to a local path or -."""
    pos, i = [], 0
    while i < len(rest):
        a = rest[i]
        i += 1
        if a.startswith("--"):
            i += "=" not in a and a in S3_VALUED
        elif a == "-" or not a.startswith("-"):
            pos.append(a)
    remote = [a for a in rest if a.startswith(("s3://", "arn:"))]
    return len(pos) >= 2 and pos[0].startswith("s3://") and remote == [pos[0]]


def _athena_read(query: str | None) -> bool:
    if not query or query.startswith(("file://", "fileb://")):
        return False
    i = 0
    while True:
        m = SQL_LEAD.match(query, i)
        if not m or m.end() == i:
            break
        i = m.end()
    word = re.match(r"[A-Za-z]+", query[i:])
    text = re.sub(r"'(?:[^']|'')*'", "''", query)  # string literals are data
    return (
        bool(word)
        and word.group(0).upper() in ATHENA_READS
        and not SQL_WRITES.search(text)
        and ";" not in text.strip().rstrip(";")
    )


def _launcher(word: str, args: list[str], assigns: dict, ctx: Ctx) -> list[Hit]:
    parent, name = os.path.split(word)
    if (
        os.path.basename(parent) != "bin"
        or name in READ_ONLY_LAUNCHERS
        or name == "NOTICE"
        or not (REPO / "bin" / name).is_file()
    ):
        return []
    sub = args[0] if args else ""
    if (name, sub) in SECRET_COMMANDS:
        return [Hit(f"`bin/{name} {sub}` {SECRET_COMMANDS[name, sub]}", REVEAL)]
    if (name, sub) == ("pipeline-run.sh", "summary"):  # with DRY_RUN=1 it only reads (the plan)
        dry = assigns.get("DRY_RUN") == "1"
        return [] if dry else [Hit(f"`bin/{name} {sub}` {PIPELINE_SUMMARY.format(cli=cli_prog())}", RUN)]
    if sub in READ_ONLY_COMMANDS.get(name, ()):
        if (name, sub) == ("desktop.sh", "ssh"):
            return _ssh(["pai-desktop", *args[1:]], Simple(), ctx)
        if (name, sub) == ("desktop.sh", "password") and assigns.get("SHOW") == "1":
            return [Hit("`bin/desktop.sh password` with SHOW=1 prints the desktop's password", REVEAL)]
        return []
    shown = f"bin/{name} {sub}".strip()
    return [Hit(f"`{shown}` deploys, destroys, changes AWS resources or starts billed work", RUN)]


def _find(args: list[str], ctx: Ctx) -> list[Hit]:
    roots = []
    for a in args:
        if a.startswith(("-", "(", "!")):
            break
        roots.append(a)
    # A name test spares the guard's files only outside the modes' folders: their files (state.json, audit.jsonl)
    # have names that no list of the guard's own file names holds
    spared = _find_spares_guard(args) and not any(_holds_mode_dir(r, ctx.cwd) for r in roots)
    hits, i = [], 0
    while i < len(args):
        if args[i] in ("-exec", "-execdir", "-ok", "-okdir"):
            j = i + 1
            while j < len(args) and args[j] not in (";", "+"):
                j += 1
            words = args[i + 1 : j]
            hits += _check(Simple(words=words), ctx)
            if any("{}" in w for w in words):  # {} is each file under the roots: judge the command on each
                for f in ([] if spared else roots) + _find_files(args):
                    found = _check(Simple(words=[w.replace("{}", f) if "{}" in w else w for w in words]), ctx)
                    hits += found
                    if any(h.kind in DESKTOP_DENIES for h in found):
                        break  # one file that is denied everywhere gives the reason
            i = j
        i += 1
    if "-delete" in args:
        hits += [
            Hit(f"`find -delete` removes files under `{r}`, a file of the agent guard", GUARD)
            for r in roots
            if _protected(r, ctx.cwd) and not spared
        ]
    return hits


def _find_spares_guard(args: list[str]) -> bool:
    """A plain AND of -name / -path tests that none of the guard's files match (find . -name '*.pyc' -delete).
    With -o, -not, ! or no such test, assume it may reach them."""
    if any(a in ("-o", "-or", "-not", "!", ",") for a in args):
        return False
    tests = [
        (a, args[i + 1])
        for i, a in enumerate(args[:-1])
        if a in ("-name", "-iname", "-path", "-ipath", "-wholename", "-iwholename")
    ]
    if not tests:
        return False
    for flag, pat in tests:
        fold = flag.startswith("-i")
        for f in _guard_files():
            names = (
                [os.path.basename(f)]
                if flag.endswith("name") and "path" not in flag
                else [f, "./" + os.path.relpath(f, REPO)]
            )
            if any(fnmatch.fnmatchcase(n.lower() if fold else n, pat.lower() if fold else pat) for n in names):
                return False
    return True


def _find_files(args: list[str]) -> list[str]:
    """The files of _script's rules that a {} of find can be: each bin/ launcher and each script that the guard knows
    by its file name, that the -name and -iname tests of a plain AND match (all of them with -o, -not, ! or ,). The
    guard does not read the roots, so it also judges a file that is not under them."""
    try:
        files = [f"bin/{n}" for n in sorted(os.listdir(REPO / "bin"))]
    except OSError:
        files = []
    files += ["tools/bootstrap.py", "scripts/run_catalog.py", "scripts/alpasim_batch.py"]
    files += [f"scripts/partner/{n}" for n in PARTNER_ADAPTERS]
    if any(a in ("-o", "-or", "-not", "!", ",") for a in args):
        return files
    tests = [(a, args[i + 1]) for i, a in enumerate(args[:-1]) if a in ("-name", "-iname")]
    return [
        f
        for f in files
        if all(
            fnmatch.fnmatchcase(os.path.basename(f).lower(), p.lower())
            if flag == "-iname"
            else fnmatch.fnmatchcase(os.path.basename(f), p)
            for flag, p in tests
        )
    ]


# Inline code that names a guard file is denied only when it may also change a file: a write mode, a write or delete
# call, or a process it starts. Reading the settings (json.load(open('.claude/settings.json'))) gets no answer.
_CODE_CHANGES = re.compile(
    r"""(?:\(|,)\s*(?:mode\s*=\s*)?['"][rbt]*[wax+][rbt+]*['"]"""
    r"""|['"]\s*[>+|]"""
    r"""|write|put_contents|unlink|remove|rename|replace|rmtree|truncate|chmod|chown|symlink|link_to|copy|move|mkdir|touch|dump"""
    r"""|system|popen|subprocess|spawn|exec"""
)


def _names_guard(code: str) -> bool:
    c = code.lower()
    names = (
        "agent_guard.py" in c
        or "kiro_guard.py" in c
        or "agent-guard.json" in c
        or ".codex" in c
        or "agent_autonomy.py" in c
        or "pai/agent-guard" in c
        or (".claude" in c and "settings" in c)
        or (".kiro" in c and any(k in c for k in ("settings", "hooks", "workspace-roots")))
    )
    return names and bool(_CODE_CHANGES.search(code))


def _interpreter(name: str, args: list[str], cmd: Simple, assigns: dict, ctx: Ctx) -> list[Hit]:
    """python -c / node -e / perl -e code, or code on stdin, that names a file of the guard (best effort), perl -i on
    one, python running a file of _script's rules (also as a module: _module), python running the operator CLI (-m
    pipeline_cli, a pipeline_cli/ path), and Python code that names pipeline_cli (judged as a run command)."""
    python = name.startswith(("python", "pypy", "\U0001d70b"))
    code_flags = (
        "e" if name.startswith("ruby") else "r" if name.startswith("php") else "ep" if name.startswith("node") else "eE"
    )
    code, inplace, i = None, False, 0
    while i < len(args):
        a = args[i]
        if a == "--":
            i += 1
            break
        if a == "-" or not a.startswith("-"):
            break
        i += 1
        if python:
            # -c, -m, -W and -X take the rest of the word or the next word (-Im pipeline_cli is -I -m pipeline_cli)
            k = next((n for n, ch in enumerate(a[1:], 1) if ch in "cmWX"), 0) if not a.startswith("--") else 0
            if not k:
                continue
            value = a[k + 1 :]
            if not value and i < len(args):
                value, i = args[i], i + 1
            if a[k] == "m":  # a module (_module), also a runner of a script or module (_runner)
                return _module(name, value, args[i:], assigns, ctx)
            if a[k] == "c":
                code = value
                break
            continue
        if a in ("--eval", "--print") or (not a.startswith("--") and a[-1] in code_flags):
            code = args[i] if i < len(args) else ""
            i += 1
        if name.startswith(("perl", "ruby")) and not a.startswith("--") and "i" in a[1:]:
            inplace = True
    operands = [] if code is not None and python else args[i:]
    if code is None and (not operands or operands[0] == "-"):
        code = "\n".join(_stdin_texts(cmd))
    hits = []
    if code and _names_guard(code):
        hits.append(Hit(f"`{name}` code names a file of the agent guard", GUARD))
    if code and UI_API_URL.search(code) and UI_API_CODE_WRITE.search(code):
        hits.append(Hit(f"`{name}` code sends {UI_API_WRITE.format(cli=cli_prog())}", RUN))
    if python and code and CLI_MODULE in code:  # it can call any command (yes=True, serve(operate=True)) unseen
        hits.append(
            Hit(
                f"`{name}` code names the operator CLI ({CLI_MODULE}), so it can start any of its commands "
                f"where the guard cannot see: call `{cli_prog()} …` by name instead; {CLI_PLAN}",
                RUN,
            )
        )
    if python and code and "bootstrap.py" in code and "install" in code:  # runpy, subprocess, exec(open(…))
        hits.append(Hit(f"`{name}` code runs tools/bootstrap.py install, which {BOOTSTRAP_INSTALL}", RUN))
    if python and code and "run_catalog" in code and "allocate" in code:  # import, runpy, subprocess
        hits.append(
            Hit(
                f"`{name}` code runs scripts/run_catalog.py allocate, which {RUN_CATALOG_WRITE.format(cli=cli_prog())}",
                RUN,
            )
        )
    if python and code and ("partner/" in code or any(n[:-3] in code for n in PARTNER_ADAPTERS)):  # import, runpy
        hits.append(Hit(f"`{name}` code runs a labelling tool adapter, which {PARTNER_SEND}", RUN))
    if (
        python
        and code
        and "alpasim_batch" in code
        and ("--col" in code or not any(f in code for f in ALPASIM_BATCH_READS[:2]))
    ):
        hits.append(
            Hit(f"`{name}` code runs scripts/alpasim_batch.py, which {ALPASIM_BATCH_RUN.format(cli=cli_prog())}", RUN)
        )
    if inplace:
        hits += [
            Hit(f"`{name} -i` changes `{a}`, a file of the agent guard", GUARD)
            for a in operands
            if not a.startswith("-") and _protected(a, ctx.cwd, tree=False)
        ]
    if python and operands and operands[0] != "-":
        if os.path.basename(operands[0]) in cli_names() or CLI_MODULE in Path(operands[0]).parts:
            hits += _cli(f"{name} {operands[0]}", operands[1:], ctx)
        hits += _script(operands[0], operands[1:], assigns, ctx)
    return hits


def _module(prog: str, value: str, args: list[str], assigns: dict, ctx: Ctx) -> list[Hit]:
    """`python -m <value>`: the operator CLI's module, else the file of the checkout that the dotted name names, judged
    as that file by _script (bin.data_erase is bin/data_erase.py: bin/, scripts/ and tools/ have no __init__.py and
    load as namespace packages from the checkout root). Any other module of bin/ is denied as run. A runner module
    (RUNNER_MODULES) is judged by what it runs (_runner)."""
    if CLI_MODULE_NAME.fullmatch(value):
        return _cli(f"{prog} -m {value}", args, ctx)
    hits = _script(value.replace(".", "/") + ".py", args, assigns, ctx)
    if not hits and value.split(".")[0] == "bin":
        hits.append(Hit(f"`{prog} -m {value}` runs a module of bin/, where the operator's launchers are", RUN))
    if not hits and value.split(".")[0] in RUNNER_MODULES:
        hits = _runner(f"{prog} -m {value}", args, assigns, ctx)
    return hits


def _runner(prog: str, args: list[str], assigns: dict, ctx: Ctx) -> list[Hit]:
    """The words of a runner module: each word that is not an option (-m<module> is the module) is judged, with the
    words after it, as the operator CLI (a name of cli_names(), a pipeline_cli/ path), else as a module (its -m
    <module>, runpy's module, trace --module), and as a script (_script). The guard does not know each runner's
    options, so it judges each word and fails closed: the first word with a hit gives the hits. The bare module name
    of a runner (-m cProfile -m pdb FILE) adds no words of its own and is skipped, so the walk needs no recursion; a
    path or a file name is always judged."""
    for k, a in enumerate(args):
        rest = args[k + 1 :]
        if a.startswith("-m") and len(a) > 2:
            a = a[2:]
        elif a.startswith("-"):
            continue
        if "/" not in a and not a.endswith(".py") and a.split(".")[0] in RUNNER_MODULES:
            continue
        cli = os.path.basename(a) in cli_names() or CLI_MODULE in Path(a).parts
        hits = _cli(f"{prog} {a}", rest, ctx) if cli else _module(prog, a, rest, assigns, ctx)
        hits += _script(a, rest, assigns, ctx)
        if hits:
            return hits
    return []


def _mode_dirs() -> list[str]:
    """The folders of the modes' profile, budget and audit log (tools/agent_autonomy.py): pai/agent-guard in
    XDG_CONFIG_HOME and XDG_STATE_HOME when they are absolute, and in ~/.config and ~/.local/state."""
    home = os.path.expanduser("~")
    bases = (
        os.environ.get("XDG_CONFIG_HOME", ""),
        os.environ.get("XDG_STATE_HOME", ""),
        os.path.join(home, ".config"),
        os.path.join(home, ".local", "state"),
    )
    return list(dict.fromkeys(os.path.join(b, "pai", "agent-guard") for b in bases if os.path.isabs(b)))


def _holds_mode_dir(word: str, cwd: str | None) -> bool:
    """`word` is, holds or is inside a folder of the modes (a word that the guard cannot resolve counts as one)."""
    path = _join(cwd, word)
    if path is None:
        return True
    for p in {path, os.path.realpath(path)}:
        p = p.rstrip("/") or "/"
        for d in _mode_dirs():
            if p == d or d.startswith(p.rstrip("/") + "/") or p.startswith(d + "/"):
                return True
    return False


def _guard_files() -> list[str]:
    home = os.path.expanduser("~")
    return (
        [
            str(REPO / ".claude/settings.json"),
            str(REPO / ".claude/settings.local.json"),
            str(REPO / ".codex"),
            str(REPO / "tools/agent_guard.py"),
            str(REPO / "tools" / AUTONOMY),
            os.path.join(home, ".claude", "settings.json"),
            os.path.join(home, ".claude", "settings.local.json"),
            os.path.join(home, ".codex"),
        ]
        + [str(REPO / f) for f in KIRO_FILES]
        + [os.path.join(home, f) for f in KIRO_HOME_FILES]
        + _mode_dirs()
    )


def _same_file(left: str, right: str) -> bool:
    try:
        return os.path.samefile(left, right)
    except OSError:
        return False


def _in_guard_dir(path: str, roots: list[str]) -> bool:
    """`path` is in a folder of GUARD_DIR_SUFFIXES: by name in any case, or through a link or an alias of the folder."""
    folded = path.lower()
    if any(folded == r.lower() or folded.startswith(r.lower().rstrip("/") + os.sep) for r in roots):
        return True
    return any(
        _same_file(str(parent), root)
        for parent in (Path(path), *Path(path).parents)
        if parent.exists()
        for root in roots
    )


def _protected(word: str, cwd: str | None, tree: bool = True) -> bool:
    """`word` names a file of the guard (tree: or a directory that holds one)."""
    if not word:
        return False
    w = os.path.expanduser(word)
    # macOS and Windows file systems name one file in any case: compare in lower case
    path = ("/" + os.path.normpath(w)).lower()
    if (
        path.endswith(GUARD_SUFFIXES)
        or any(d in path + "/" for d in GUARD_DIRS)
        or any(path.endswith(s) or s + "/" in path for s in GUARD_DIR_SUFFIXES)
    ):
        return True
    if "$" in w or "`" in w:
        return False
    if not os.path.isabs(w):
        if cwd is None:
            return False
        w = os.path.join(cwd, w)
    files = _guard_files()
    roots = [f for f in files if f.endswith(GUARD_DIR_SUFFIXES)]
    files = [f.lower() for f in files]
    for p in {os.path.normpath(w), os.path.realpath(w)}:
        if _in_guard_dir(p, roots):
            return True
        p = p.lower()
        if any(ch in p for ch in "*?["):
            names = files + ([str(a) for f in files for a in Path(f).parents] if tree else [])
            if any(fnmatch.fnmatchcase(n, p) for n in names):
                return True
        elif p in files or (tree and any(f.startswith(p.rstrip("/") + "/") for f in files)):
            return True
    return False


def _operands(args: list[str]) -> list[str]:
    """The operands of a command: the words that are not options, and after a -- every word (`rm -- -x` removes -x)."""
    end = args.index("--") if "--" in args else len(args)
    return [a for a in args[:end] if not a.startswith("-")] + args[end + 1 :]


def _writes(name: str, args: list[str], cwd: str | None) -> list[Hit]:
    """Bash writes to the guard's files (best effort: the usual writers)."""
    ops = _operands(args)
    bad: list[str] = []
    if name in TREE_WRITERS:
        bad = [a for a in ops if _protected(a, cwd)]
    elif name in FILE_WRITERS:
        bad = [a for a in ops if _protected(a, cwd, tree=False)]
    elif name in COPIERS and ops:
        target = _target_dir(name, args)
        *srcs, dst = ops if target is None else [*(a for a in ops if a != target), target]
        # A destination that the call makes (it does not exist yet: a new folder or link can hold a guard folder, such
        # as ~/.local/state/pai), or into which it copies a folder's contents (ditto; a source that ends in / or /.),
        # counts as the folders below it too
        where = _join(cwd, dst)
        tree = (
            (where is not None and not os.path.lexists(where))
            or name == "ditto"
            or any(s.endswith(("/", "/.")) or s == "." for s in srcs)
        )
        if _protected(dst, cwd, tree=tree) or any(
            # the copied or moved folder holds everything below it (cp -R /tmp/pai ~/.config)
            _protected(os.path.join(dst, os.path.basename(s.rstrip("/"))), cwd)
            for s in srcs
        ):
            bad.append(dst)
        if name == "mv":
            bad += [s for s in srcs if _protected(s, cwd)]
    elif name == "sed" and any(
        a == "--in-place" or a.startswith("--in-place=") or re.match(r"-[a-zA-Z]*i", a) for a in args
    ):
        bad = [a for a in ops if _protected(a, cwd, tree=False)]
    elif name == "dd":
        bad = [a[3:] for a in args if a.startswith("of=") and _protected(a[3:], cwd, tree=False)]
    elif name == "git":
        sub, dirs = _git(args, cwd)
        ops = _operands(sub)
        if ops[:1] and ops[0] in ("checkout", "restore", "rm", "mv"):
            bad = [a for a in ops[1:] if any(_protected(a, d, tree=ops[0] in ("rm", "mv")) for d in dirs)]
    return [Hit(f"`{name}` changes `{b}`, a file of the agent guard", GUARD) for b in bad]


def _target_dir(name: str, args: list[str]) -> str | None:
    """The DIR of GNU -t DIR / --target-directory=DIR (also abbreviated, and after the operands), else None."""
    valued, i = TARGET_VALUED.get(name, ""), 0
    while valued and i < len(args):
        a = args[i]
        i += 1
        if a == "--":
            break
        if a.startswith("--"):
            opt, eq, value = a[2:].partition("=")
            if opt and "target-directory".startswith(opt):
                return value if eq else (args[i] if i < len(args) else "")
        elif a.startswith("-"):
            for k, c in enumerate(a[1:], 1):
                if c in valued:  # -tDIR carries its value, -t DIR takes the next word
                    if c == "t":
                        return a[k + 1 :] or (args[i] if i < len(args) else "")
                    i += not a[k + 1 :]
                    break
    return None


def _join(cwd: str | None, word: str) -> str | None:
    """The directory `word` names from `cwd` (None: not known, a word the shell expands or a relative path without a
    cwd)."""
    if _opaque(word):
        return None
    path = os.path.expanduser(word)
    if cwd is None and not os.path.isabs(path):
        return None
    return os.path.normpath(os.path.join(cwd or "", path))


def _git(args: list[str], cwd: str | None) -> tuple[list[str], list[Optional[str]]]:
    """git's command and its words after git's own options (-C <dir>, -c <name>=<value>, --git-dir, --work-tree, …),
    and the directories where its paths resolve: the cwd after each -C, and a --work-tree, where git resolves paths
    when the cwd is outside it."""
    i, dirs = 0, [cwd]
    while i < len(args) and args[i].startswith("-"):
        opt, value = args[i], None
        i += 1
        if opt.startswith("--") and "=" in opt:
            opt, value = opt.split("=", 1)
        elif opt in GIT_VALUED:
            value = args[i] if i < len(args) else ""
            i += 1
        if opt == "-C" and value:
            dirs[0] = _join(dirs[0], value)
        elif opt == "--work-tree" and value:
            dirs.append(_join(dirs[0], value))
    return args[i:], dirs


# git apply / git am / patch write the files their patch's headers name (best effort: a readable patch given as an
# operand, with -i / --input or on stdin with <, or a heredoc), from the directory of git -C, --work-tree and
# --directory or patch -d. git apply --check / --stat / --numstat / --summary and patch --dry-run only read.
_PATCH_PATHS = re.compile(
    r"^(?:diff --git a/(\S+) b/(\S+)|(?:---|\+\+\+) (?:[ab]/)?(\S+)|(?:rename|copy) (?:from|to) (\S+))", re.M
)
_PATCH_READS = {"--check", "--stat", "--numstat", "--summary"}
# GNU patch's options that take a value → their letter (d: the directory, i: the patch, o / r: files it writes);
# getopt also takes a long option by a prefix of its name
_PATCH_VALUED = "BDFVYdgioprxz"
_PATCH_LONG = {
    "directory": "d",
    "input": "i",
    "output": "o",
    "reject-file": "r",
    "prefix": "B",
    "basename-prefix": "Y",
    "suffix": "z",
    "ifdef": "D",
    "fuzz": "F",
    "get": "g",
    "strip": "p",
    "version-control": "V",
    "debug": "x",
    "quoting-style": "",
    "reject-format": "",
    "read-only": "",
}
_STDIN_PATHS = ("/dev/stdin", "/dev/fd/0", "/proc/self/fd/0")  # the command's stdin: _stdin_texts reads it


def _read_patch(path: str, cwd: str | None) -> str | None:
    """The text of a patch file ("" if it is missing, a directory or not readable), or None if it is a FIFO or a
    device: its text is known only when the command runs, and a blocking open of a FIFO would stop the hook."""
    p = os.path.expanduser(path)
    if p in _STDIN_PATHS:
        return ""
    if not os.path.isabs(p):
        if cwd is None:
            return ""
        p = os.path.join(cwd, p)
    try:  # O_NONBLOCK: a FIFO opens at once, without a writer; fstat then tells what was opened
        fd = os.open(p, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except (OSError, ValueError):
        return ""
    try:
        mode = os.fstat(fd).st_mode
        if not stat.S_ISREG(mode):
            return "" if stat.S_ISDIR(mode) else None
        with os.fdopen(fd, "rb", closefd=False) as f:
            return f.read(4_000_000).decode("utf-8", "replace")
    except OSError:
        return ""
    finally:
        os.close(fd)


def _patch_options(args: list[str]) -> tuple[dict, list[str]]:
    """GNU patch's option values by letter, and its operands (ORIGFILE PATCHFILE)."""
    values: dict = {}
    ops: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        i += 1
        if a == "--":
            ops += args[i:]
            break
        if a.startswith("--"):
            opt, eq, value = a[2:].partition("=")
            name = next((n for n in _PATCH_LONG if opt and n.startswith(opt)), None)
            if name is not None:
                if not eq:
                    value = args[i] if i < len(args) else ""
                    i += 1
                values.setdefault(_PATCH_LONG[name], []).append(value)
        elif a.startswith("-") and a != "-":
            for k, c in enumerate(a[1:], 1):
                if c in _PATCH_VALUED:  # -dDIR carries its value, -d DIR takes the next word
                    value = a[k + 1 :]
                    if not value:
                        value = args[i] if i < len(args) else ""
                        i += 1
                    values.setdefault(c, []).append(value)
                    break
        else:
            ops.append(a)
    return values, ops


def _patches(name: str, args: list[str], cmd: Simple, cwd: str | None) -> list[Hit]:
    """git apply / git am / patch whose patch names a file of the guard, patch with one as its file operand or output,
    and a patch read from a FIFO or a device."""
    bad: list[str] = []
    if name == "git":
        args, dirs = _git(args, cwd)
        ops = [a for a in args if not a.startswith("-")]
        if not (ops[:1] and ops[0] in ("apply", "am")):
            return []
        if ops[0] == "apply" and _PATCH_READS & set(args) and "--apply" not in args:
            return []
        roots = [a.split("=", 1)[1] for a in args if a.startswith("--directory=")]  # prepended to the patch's paths
        roots += [args[k + 1] for k, a in enumerate(args[:-1]) if a == "--directory"]
        files = [a for a in ops[1:] if a not in roots]
        dirs += [_join(d, r) for d in dirs for r in roots]
    elif name == "patch":
        if "--dry-run" in args:
            return []
        values, ops = _patch_options(args)
        dirs = [cwd] + [_join(cwd, d) for d in values.get("d", [])]  # patch -d changes to it before it reads
        files = values.get("i", []) + ops[1:2]  # patch ORIGFILE PATCHFILE
        bad = [
            a
            for a in ops[:1] + values.get("o", []) + values.get("r", [])
            if any(_protected(a, d, tree=False) for d in dirs)
        ]
    else:
        return []
    dirs = list(dict.fromkeys(dirs))
    read = [(f, _read_patch(f, d)) for f in files for d in dirs]
    read += [(t, _read_patch(t, cwd)) for op, t in cmd.redirects if op == "<"]
    unread = [
        Hit(
            f"`{name}` reads its patch from `{f}`, a FIFO or a device whose text the guard cannot read before "
            f"the command runs",
            GUARD,
        )
        for f in dict.fromkeys(f for f, t in read if t is None)
    ]
    texts = [t for _, t in read if t] + _stdin_texts(cmd)
    bad += sorted(
        {
            n
            for t in texts
            for m in _PATCH_PATHS.finditer(t)
            for n in m.groups()
            if n and any(_protected(n, d, tree=False) for d in dirs)
        }
    )
    return unread + [Hit(f"`{name}` patches `{b}`, a file of the agent guard", GUARD) for b in bad]


# --- the hook ------------------------------------------------------------------------------------------------------
def guard_off(env) -> bool:
    return str(env.get(OVERRIDE, "")).strip().lower() == "off"


def reason(hits: list[Hit], command: str = "") -> str:
    kinds = {h.kind for h in hits}
    out = [f'Agent guard (tools/agent_guard.py, AGENTS.md "Agent guard"): {"; ".join(h.what for h in hits)}.']
    if kinds & {RUN, CHANGE}:
        lines = command.strip().splitlines()
        shown = lines[0][:200] + (" …" if len(lines) > 1 or len(lines[0]) > 200 else "") if lines else ""
        out.append(
            "Do not run it another way. Stop and ask the operator to run it themselves"
            + (f", for example: ! {shown}" if shown else "")
            + "."
        )
    if REVEAL in kinds:
        out.append(
            "It prints a secret into the conversation: ask the operator to run it in their own terminal, "
            "outside Claude Code (the output of ! enters the conversation)."
        )
    if GUARD in kinds:
        out.append(
            "Agents do not change the guard or its settings: ask the operator to make the change, or to "
            f"start Claude Code as {OVERRIDE}=off claude."
        )
    return " ".join(out)


def answer(hits: list[Hit], command: str, env) -> dict | None:
    """The hook's output: a deny with the reason, a system message with the override, or nothing."""
    if not hits:
        return None
    if guard_off(env):
        return {"systemMessage": f"Agent guard is off ({OVERRIDE}=off): {'; '.join(h.what for h in hits)}."}
    return deny(reason(hits, command))


def hook(event: dict, env) -> dict | None:
    tool = event.get("tool_name")
    tool_input = event.get("tool_input") if isinstance(event.get("tool_input"), dict) else {}
    cwd = event.get("cwd") if isinstance(event.get("cwd"), str) else None
    if tool == "Bash":
        command = tool_input.get("command")
        return answer(decide(command, cwd=cwd), command, env)
    if tool in EDIT_TOOLS:
        path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
        hits = []
        if isinstance(path, str) and _protected(path, cwd, tree=False):
            hits.append(Hit(f"{tool} of `{path}` changes the agent guard or its settings", GUARD))
        return answer(hits, "", env)
    if tool in READ_TOOLS:  # Read: a file; Grep: a file or a folder, the cwd when it names none
        path = tool_input.get("file_path") if tool == "Read" else tool_input.get("path") or cwd
        return answer(secret_file_reads(tool, [path], cwd, tree=tool == "Grep"), "", env)
    return None


# --- the guard modes (tools/agent_autonomy.py, docs/design/agent-autonomy.md) --------------------------------------
# A control character other than a tab or a newline: the guard's lexer and the shell can split it in different ways
LONE_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def lone_cli_call(command, cwd: str | None) -> list[str] | None:
    """The words of `command` when it is one plain call of the operator CLI and nothing else, else None (D3): one
    simple command with no operator but a final newline, no redirect, heredoc or substitution, no word that the shell
    expands, no variable prefix or wrapper, and as its program a name of cli_names() alone or the checkout's own
    .venv/bin/<name>. Claude Code's allow approves the whole text, so only this lexer's own split decides. The text
    must also be the words as shlex.join() writes them (the form of a plan's `start it:` line), with no word that
    starts with `=`: every other character is then in single quotes, which no shell expands, also not zsh with its
    options (extendedglob makes ^, # and ~ globs; =cmd is a path)."""
    if not isinstance(command, str) or len(command) > MAX_LEN or LONE_CONTROL.search(command):
        return None
    try:
        lex = _Lexer(command)
        tokens = lex.tokens()
    except (ParseError, RecursionError):
        return None
    while tokens and tokens[-1] == ("op", "\n"):
        tokens.pop()
    if lex.nested or not tokens or any(k != "w" or not isinstance(w, Word) or w.open for k, w in tokens):
        return None
    words = [str(w) for _, w in tokens]
    if command.rstrip("\n") != shlex.join(words) or any(w.startswith("=") for w in words):
        return None
    if words[0].startswith("~"):  # shlex.join quotes it, and the shell does not expand a quoted ~
        return None
    name = os.path.basename(words[0])
    if name not in cli_names():
        return None
    if words[0] != name:
        path = os.path.expanduser(words[0])
        if not os.path.isabs(path):
            if cwd is None:
                return None
            path = os.path.join(cwd, path)
        if os.path.realpath(path) != os.path.realpath(REPO / ".venv" / "bin" / name):
            return None
    return words


class SourceOnly(importlib.machinery.SourceFileLoader):
    """A loader that compiles the file's own source at each load and reads and writes no bytecode cache. The default
    loader runs a .pyc of __pycache__/ in place of the source when its header matches (an unchecked-hash .pyc always
    matches), and the guard does not protect __pycache__/."""

    def get_code(self, fullname):
        path = self.get_filename(fullname)
        return self.source_to_code(self.get_data(path), path)


def load_source(path, name: str):
    """The module of the Python file `path`, compiled from its source (SourceOnly). python3 -I -S puts no folder on
    sys.path, so the guard loads a sibling file by path."""
    loader = SourceOnly(name, str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    loader.exec_module(module)
    return module


def _autonomy():
    """tools/agent_autonomy.py."""
    return load_source(REPO / "tools" / AUTONOMY, "_pai_agent_autonomy")


def claude_hook(event: dict, env, *, can_prompt: bool = True) -> dict | None:
    """hook() for Claude Code (main()). With PAI_AGENT_GUARD unset, on or off: the answer of hook(). With any other
    value, a call that hook() denies goes to the modes of tools/agent_autonomy.py with its facts: the words of a lone
    CLI call, its path, kind and hits, and on_desktop(). The guard takes a decision other than its own deny only for a
    lone CLI call of the kind run whose hits are all run. If the modes fail: the answer of hook(), with a message."""
    out = hook(event, env)
    value = str(env.get(OVERRIDE, "")).strip().lower()
    if out is None or value in ("", "on", "off"):
        return out
    try:
        tool_input = event.get("tool_input") if isinstance(event.get("tool_input"), dict) else {}
        cwd = event.get("cwd") if isinstance(event.get("cwd"), str) else None
        command = tool_input.get("command") if event.get("tool_name") == "Bash" else None
        words = lone_cli_call(command, cwd)
        path = cli_path(words[1:])[0] if words else []
        hits = decide(command, cwd=cwd) if words else []
        facts = {
            "words": words,
            "path": path,
            "kind": cli_kind(path) if words else None,
            "hits": [h._asdict() for h in hits],
            "desktop": on_desktop(),
        }
        result = _autonomy().answer(value, event, out, facts, env, can_prompt=can_prompt)
        if not isinstance(result, dict):
            raise TypeError("the modes gave no JSON object")
        spec = result.get("hookSpecificOutput")
        decision = spec.get("permissionDecision") if isinstance(spec, dict) else None
        run_call = bool(words) and facts["kind"] == RUN and bool(hits) and all(h.kind == RUN for h in hits)
        if decision != out["hookSpecificOutput"]["permissionDecision"] and not run_call:
            raise ValueError("the modes changed the answer of a call that is not a lone CLI run call")
        return result
    except Exception as e:  # a module that does not load or raises: the answer of hook()
        return {
            **out,
            "systemMessage": f"Agent guard: the modes of tools/{AUTONOMY} failed ({type(e).__name__}: "
            f"{str(e)[:200]}), so the guard is on.",
        }


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--settings"]:
        sys.stdout.write(settings_json())
        return 0
    if argv:
        print("usage: agent_guard.py [--settings]   (as a hook: the PreToolUse event on stdin)", file=sys.stderr)
        return 2
    done: dict = {}

    def judge() -> None:
        raw = sys.stdin.read()
        try:
            event = json.loads(raw)
            if not isinstance(event, dict):
                raise ValueError("the hook event is not a JSON object")
            done["out"] = claude_hook(event, os.environ)
        except Exception:  # an event the guard cannot read: the rule for a command it cannot split
            done["out"] = answer(_filter(scan_text(raw), Ctx(desktop=on_desktop())), "", os.environ)

    # A decision that does not come in DEADLINE_S (a read that blocks, a command built to be slow) or an error in the
    # guard is a deny: after the hook's timeout Claude Code runs the call
    worker = threading.Thread(target=judge, daemon=True)
    worker.start()
    worker.join(DEADLINE_S)
    why = f"gave no answer (an error, or no decision in {DEADLINE_S} s)"
    if "out" in done:
        out = done["out"]
    elif guard_off(os.environ):
        out = {"systemMessage": f"Agent guard is off ({OVERRIDE}=off): it {why}."}
    else:
        out = deny(f"Agent guard (tools/agent_guard.py) {why}, so the call is denied. Stop and ask the operator.")
    if out:
        print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

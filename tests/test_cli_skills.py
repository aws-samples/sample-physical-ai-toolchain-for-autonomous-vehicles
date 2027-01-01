"""The repo skills (.agents/skills/), AGENTS.md and the folder guides (<folder>/AGENTS.md) name real CLI commands.

The name comes from pyproject.toml (core.repo.cli_name()), so a renamed CLI or command fails here."""

import json
import re

import click

from pipeline_cli import cli
from pipeline_cli.core import kinds, repo

SKILLS = repo.ROOT / ".agents/skills"
CODE = re.compile(r"```[^\n]*\n(.*?)```|`([^`\n]+)`", re.S)
WORD = re.compile(r"[a-z][a-z0-9-]*")
COMMENT = re.compile(r"(?:^|\s)#.*")


def _commands(text: str, name: str) -> list[list[list[str]]]:
    """Each `<name> <words>` in the code of `text`, up to the first option, placeholder or punctuation. `test|nag` is
    two alternatives."""
    found = []
    for m in CODE.finditer(text):
        for line in (m.group(1) or m.group(2)).splitlines():
            tokens = COMMENT.sub("", line).split()
            for i, tok in enumerate(tokens):
                if tok.lstrip("'\"(").rsplit("/", 1)[-1] != name:  # pai, .venv/bin/pai, 'pai in ssh … '…'
                    continue
                words = []
                for t in tokens[i + 1 :]:
                    alts = t.rstrip("'\";)").split("|")
                    if not all(WORD.fullmatch(a) for a in alts):
                        break
                    words.append(alts)
                found.append(words)
    return found


def _unknown(words: list[list[str]]) -> str | None:
    """The first word that is not a subcommand of its group. Words after a leaf are its arguments."""
    paths = [((), cli.root)]
    for alts in words:
        nxt = []
        for path, cmd in paths:
            if not isinstance(cmd, click.Group):
                nxt.append((path, cmd))
                continue
            for w in alts:
                if w not in cmd.commands:
                    return " ".join((*path, w))
                nxt.append(((*path, w), cmd.commands[w]))
        paths = nxt
    return None


def test_every_command_the_skills_and_agents_md_write_is_a_command_of_the_cli():
    name = repo.cli_name()
    docs = sorted(SKILLS.glob("**/*.md"))
    assert SKILLS / "pai" / "SKILL.md" in docs, "the router skill .agents/skills/pai/SKILL.md is missing"
    guides = sorted(repo.ROOT.glob("*/AGENTS.md"))
    bad = []
    for path in [repo.ROOT / "AGENTS.md", *guides, *docs]:
        text = path.read_text()
        found = _commands(text, name)
        if path == repo.ROOT / "AGENTS.md" or path.name == "SKILL.md":
            assert found, f"{path.relative_to(repo.ROOT)} writes no `{name} …` command (a renamed CLI?)"
        bad += [f"{path.relative_to(repo.ROOT)}: {name} {u}" for w in found if (u := _unknown(w))]
    assert bad == [], "no such command:\n" + "\n".join(bad)


def test_every_skill_eval_names_a_command_of_its_kind_or_another_skill():
    """The skill-creator layout ({"skill_name", "evals": [{"id", "prompt", "expected_output", …}]})."""
    leaves = {" ".join(p): c.kind for p, c in kinds.walk(cli.root) if not isinstance(c, click.Group)}
    skills = {p.parent.name for p in SKILLS.glob("*/SKILL.md")}
    files = sorted(SKILLS.glob("*/evals/evals.json"))
    assert files
    bad = []
    for f in files:
        own, data = f.parent.parent.name, json.loads(f.read_text())
        ids = [e["id"] for e in data["evals"]]
        if data["skill_name"] != own or len(set(ids)) != len(ids):
            bad.append(f"{f.relative_to(repo.ROOT)}: skill_name {data['skill_name']!r}, ids {ids}")
        for e in data["evals"]:
            where = f"{f.relative_to(repo.ROOT)} #{e['id']}"
            if not (e["prompt"].strip() and e["expected_output"].strip()):
                bad.append(f"{where}: empty prompt or expected_output")
            elif "expected_skill" in e:
                if e["expected_skill"] not in skills - {own}:
                    bad.append(f"{where}: {e['expected_skill']!r} is not another skill")
            elif leaves.get(e["expected_path"]) != e["kind"]:
                bad.append(f"{where}: {e['expected_path']!r} is {leaves.get(e['expected_path'])}, not {e['kind']}")
    assert bad == []

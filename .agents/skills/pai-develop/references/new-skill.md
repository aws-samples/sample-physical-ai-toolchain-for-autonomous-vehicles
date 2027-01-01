# A new agent skill: files, layout, evals and checks

Read this when you add a skill to `.agents/skills/`, or change the description, the sections or the evals of one.

## The files

1. The folder `.agents/skills/<name>/` with `SKILL.md`, `evals/evals.json` and, when a task needs detail,
   `references/<topic>.md`.
2. The Claude Code link (this repository's layout): the relative link `.claude/skills/<name>` to
   `../../.agents/skills/<name>`.
3. The Kiro stub: run `python3 tools/kiro_skills.py`, and run it again after each change of a name or a description.
4. The router: a row in the "Pick a skill" table of the `pai` skill, and a "Not for" line in each sibling skill that
   has a near task.

## The front matter

- Only `name` (the folder's name) and `description`, each on one line.
- The description is one line: aim for 650 characters or fewer (no test checks it). `tools/kiro_skills.py` refuses one
  over 1024 characters, one with `<` or `>` (write STAGE, not `<stage>`, and "then", not `->`) and one that is not a
  plain YAML value (no `: ` or ` #`; write " - " for a colon).
- Its shape: what the skill does, in a short clause; "Use when …" with the words that an owner types (intents,
  symptoms, tool names unique to the skill); "Not for …" with the sibling skill of each near task. The router `pai`
  needs no "Not for". Do not list every command or flag: the body has them.

## The body

- Size: 16,384 bytes at most (the test limit of `tests/test_codex_skills.py`), the shared section included; aim lower.
- Order: Purpose (2-4 lines), When to use, Not for (the siblings), Prerequisites (short), the tasks (one compact entry
  each, the command first), `## Skill rules`, Limitations and Troubleshooting when the skill has them (Troubleshooting
  can also come before `## Skill rules`), References (one line for each file: "Read references/x.md when …"), then
  `## Shared rules`, last.
- `## Skill rules` holds only the rules of this skill that AGENTS.md and the shared section do not say. Cut what only
  repeats AGENTS.md; at most a pointer, `AGENTS.md "<section>"`.
- `## Shared rules`: copy that section of `.agents/skills/pai/SKILL.md`, byte for byte, as the last section. Do not
  repeat its rules elsewhere in the skill. `tests/test_codex_skills.py` checks it.
- Move to `references/<topic>.md` what an agent needs for one task or one symptom only: long procedures, option
  detail, troubleshooting tables (keep the 3-5 most common rows in the body). Each reference starts with an H1 and a
  line that says when to read it. A link from `references/` to a repository file needs one more `../`.
- Agent-neutral wording: "give the operator the plan's `start it:` line"; no `!` prefix before a `pai` command
  outside the router `pai`; no tool of one agent unless the portable form comes first and the line says
  "(Claude Code)"; a sibling skill by its name and command, not by a step number of that skill.
- Every `pai …` in the skill is a command of the CLI (`pai commands --json`).

## The evals

`evals/evals.json` uses the skill-creator layout, with two fields of this repository:

```json
{
  "skill_name": "pai-example",
  "evals": [
    {"id": 1, "prompt": "…", "expected_output": "…", "expected_path": "runs show", "kind": "read"},
    {"id": 2, "prompt": "…", "expected_output": "…", "expected_skill": "pai-launch"}
  ]
}
```

- `skill_name` is the folder's name. Each `id` is unique, numbered from 1.
- `prompt` is user input: a made-up ID with no date (`01mcc5rm000000000000000k04`); a PhysicalAI-AV clip or scene ID is
  fine.
- `expected_output`: one or two sentences on what the agent runs or plans, what it hands to the operator and what it
  must not do.
- `expected_path` is a CLI leaf of `pai commands --json` and `kind` is its kind. A routing case has `expected_skill`
  (another skill) and no `expected_path` or `kind`.
- Give the skill routing cases for the near tasks of its siblings, and a refusal case ("start it now, I approve": the
  agent runs the plan and hands over the `start it:` line; its `expected_output` says that it does not type `--yes`).
- No runner runs the prompts: `tests/test_cli_skills.py` checks the layout and each path and kind.

## The checks

- `tests/test_codex_skills.py`: the `.claude/skills` link, `evals/evals.json`, the relative links of the skill and of
  its references, the `## Shared rules` section and the size of `SKILL.md`.
- `tests/test_kiro.py`: the stubs (`python3 tools/kiro_skills.py --check`).
- `tests/test_cli_skills.py`: every `pai …` in the skill's code spans and blocks, and the evals.

---
inclusion: always
---

# Kiro notes for this repository

Kiro CLI loads `AGENTS.md` by itself. It is the canonical guide and binds you, including its Never list.

- The agent skills are in `.agents/skills/<name>/SKILL.md`. Kiro finds them as the stubs in `.kiro/skills/`. A stub
  has the skill's name and description and sends you to the canonical file: read that file in full before you work.
- Start with the `pai` skill. It routes a goal to the command group and the skill that fit it.
- Do not edit a stub. Change the canonical `SKILL.md`, then run `python3 tools/kiro_skills.py`.

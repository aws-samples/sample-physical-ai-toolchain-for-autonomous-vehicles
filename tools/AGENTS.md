# AGENTS.md: tools/

The agent guard, its adapters, the set-up and the checks of CI and the hooks. This file adds to the root
[AGENTS.md](../AGENTS.md), whose "Agent guard" section holds the guard's rules.

## CI and the hooks

- `.github/`: `dependabot.yml` (over `pins/`, the actions and the pre-commit hooks), `CODEOWNERS` and `workflows/`.
  Each workflow reads only (`contents: read`; CodeQL also writes `security-events`), uses no secret, has a timeout
  and pins each action by commit (`tests/test_dependabot.py`). On GitLab, `.gitlab-ci.yml` runs `make test` and the
  Trivy scans.
- `.pre-commit-config.yaml`: the checks at commit, commit-msg and pre-push, each pinned by commit.

## Codex

Codex reads the root `AGENTS.md` and finds the canonical skills in `.agents/skills/`. Trust the repository, then check
them with `/skills` and `/hooks`. On native Windows, a clone needs Developer Mode and
`git clone -c core.symlinks=true <repository-url>`, so that the links in `.claude/skills/` are symlinks.
`.codex/config.toml` selects the workspace permission profile; `.codex/hooks.json` runs the adapter of the canonical
guard for every supported `PreToolUse` event. To change the guard itself, the owner starts Codex with
`PAI_AGENT_GUARD=off codex`. In `auto` the adapter allows the profile's starts and denies one that needs a prompt; in
`ask` it denies.

## Kiro

Kiro CLI V3 reads the root `AGENTS.md` by itself, as steering that is always included. The skills and the guard are
the same as for Claude Code; Kiro reaches them through these files:

- `.kiro/skills/<name>/SKILL.md`: a stub for each skill (its name and description) that sends the agent to the
  canonical `.agents/skills/<name>/SKILL.md`. `python3 tools/kiro_skills.py` writes the stubs; do not edit them
  (`tests/test_kiro.py`).
- `.kiro/steering/pai.md` (always included): where the skills are, and the `pai` router.
- `.kiro/hooks/agent-guard.json`: a `PreToolUse` hook before every call of Kiro's `shell`, `write`, `read`, `code`
  and AWS tools. It runs `tools/kiro_guard.py`, which gives the call to `tools/agent_guard.py` and blocks what the guard
  denies. The rules and the override are the guard's: start Kiro as `PAI_AGENT_GUARD=off kiro-cli chat`. In `ask`
  and `auto` the adapter blocks as in mode on, because Kiro has no "ask" answer. Kiro blocks a call only on exit
  code 2, so the adapter blocks every call that it cannot judge. It also denies edits of the hook file, of itself and
  of Kiro's settings (`.kiro/settings/cli.json`, `~/.kiro/`).
- Kiro runs the hooks only in a trusted workspace, with the V3 engine, and when it starts in the repository's root
  folder: it reads the `.kiro/` of the folder where it starts.

# Guard modes ask and auto

Read this before you run a `start it:` line yourself in guard mode `ask` or `auto`, or when the operator asks about
`pai agent`. The modes and their checks: AGENTS.md "Agent guard" and the
[design](../../../../docs/design/agent-autonomy.md).

- The operator sets `PAI_AGENT_GUARD` when the agent starts. Start Codex with `PAI_AGENT_GUARD=auto codex`.
  Codex uses the same profile and session budget rules as Claude Code. Codex denies a start that needs a prompt.
  In Kiro, hand the `start it:` line to the operator.
- `ask`: the guard asks the operator in Claude Code's prompt. `auto`: the guard allows the starts of the operator's
  profile.
- The start: run the plan first, then its `start it:` line alone and as printed (no other quotes, no comment). It is
  one command: no `&&`, `|`, redirect, `$`, prefix or wrapper. To get the start's run and next command as JSON, plan
  with `--json`: the `start it:` line (and the plan's `start` field) then carries `--json`.
- For `auto`, the `start it:` line has the plan's `--region` and `--src-region` first after the command path, as the
  guard requires: keep that order. An untested `--types` requires a prompt in Claude Code and is denied in Codex.
- In Codex, the repository's permission profile has no network (`.codex/config.toml`). Run the `start it:` line with
  escalated sandbox permissions in its first call: the guard counts a start when it allows it, also when the sandbox
  then stops the command.
- If every start asks, run `pai agent audit`: it gives the reason of each answer. When the reason names `AWS_PROFILE`,
  restart the agent with the profile of `.env`. For Codex, use `AWS_PROFILE=<profile> PAI_AGENT_GUARD=auto codex`.
- If the guard asks, wait for the operator's answer. After a no, or a failed profile check, hand the `start it:` line
  to the operator.
- These stay denied in every mode: the secret commands, `pai secrets set`, the human gates,
  `pai flywheel registry init`, `pai ui`, `pai infra teardown`, `pai data erase`, `pai desktop stop|terminate`,
  `pai agent allow|remove|set` and guard edits. A GUI app on the desktop's screen (`pai desktop open`) is also the
  operator's in every mode: hand over its line.

## The profile (`pai agent`)

- `pai agent profile` and `pai agent audit` show the profile and the modes' decisions (offline; the agent runs them).
- `pai agent allow|remove|set` print the profile change; the operator writes it with `--yes`.
- `pai ui` shows the modes, the start line of each agent, the profile, the sessions' budgets and the audit log in
  ☰ Agent guard (`#/agent`, reads only).

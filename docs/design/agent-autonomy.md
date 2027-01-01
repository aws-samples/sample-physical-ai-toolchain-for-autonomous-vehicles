# Design: agent guard modes `ask` and `auto`

This record covers the modes `ask` and `auto` of the agent guard (`tools/agent_autonomy.py`), which hand some billed
`pai … --yes` starts to a coding agent. For their use, see
[the agent guard](../../AGENTS.md#agent-guard-claude-code). The profile of `auto` is
`${XDG_CONFIG_HOME:-~/.config}/pai/agent-guard/autonomy.json`.

## Decisions

### D1. Four modes

The hook reads `PAI_AGENT_GUARD` from the environment that the agent starts with: `on` (unset, the default), `off`,
`ask` or `auto`. Another value gives mode on. The operator sets it at the start, so a variable set inside a command
changes nothing.

### D2. Guard modes by agent

Claude Code has `ask` and `auto`. Codex has `auto` only: its hook cannot prompt, so a start that needs one gets a deny.
Kiro has neither, because its hook can only block a call or let it pass.

### D3. Lone calls only

The modes judge only a lone CLI call: one simple command as `shlex.join()` writes it (a plan's `start it:` line),
`pai` first, and one `--yes` as the guard's only match. Shell operators, redirects and wrappers make it something else,
because Claude Code's `allow` approves the whole text.

### D4. Never asked or allowed

Calls that another guard rule matches, calls on the developer desktop and the `NEVER` commands stay denied. The human
gates record the owner's decision, `secrets` takes a secret from the operator's terminal, `ui --operate` decides gates
unseen by the guard, `infra teardown`, `data erase` and `desktop stop|terminate` delete stacks, data or a disk,
and `agent` writes the profile.

### D5. Approval mode (`ask`)

`ask` prompts in the `default`, `acceptEdits` and `auto` permission modes, where a hook's `ask` shows a prompt, and
denies in the others. The operator's yes is the go, so `ask` makes no other check.

### D6. Full autonomy (`auto`) and the profile

`auto` allows a lone run call when every check passes:

1. Permission mode `default` or `auto`, and a clean checkout: HEAD on `origin/main` or an older commit, no changed
   file, no untracked file or ignored module in a code folder.
2. The event has a `session_id`.
3. A profile entry matches the leading words of the command (the longest wins).
4. `--region` and `--src-region` come once each, first after the command path, and are in the entry's `regions`.
5. No `--profile` or `--`, and no other `AWS_PROFILE` in `.env`.
6. The session budget has room (D7).

Else the answer is the profile's `otherwise` (`deny` by default, or `ask`). Check 1 is there because the agent
can change the code that the start runs. A `--types` outside the stage's tested types gets the prompt, because
`job_hours` prices the tested types only.

### D7. Session budget

An `allow` needs room under `max_starts` and `max_job_hours`, and counts when the guard answers, so the count is never
low. The guard counts allowed starts, not the bill, and each session starts with a full budget. Each stage's billing
guard bounds one run.

### D8. The audit log

The hook logs each `ask`, `allow` and failed check to `audit.jsonl` before it answers, and denies if it cannot. It logs
no other call, so it holds no secret command. An `ask` line records the prompt, not the answer.

### D9. Protected files

The guard denies agent edits of `tools/agent_autonomy.py` and the `pai/agent-guard` folders, and refuses a profile
that others can write.

### D10. Failures give mode on

If the module fails, or the profile is missing or invalid, the guard keeps its mode-on answer and adds a message.

### D11. The Inner loop

The modes do not judge results, so the reviews and approvals stay the operator's (D4). List `flywheel export` or
`flywheel cycle close` only if you review each export before it trains, because an unattended loop can carry a bad
result into the next dataset.

### D12. `pai agent` writes the profile

`pai agent profile` and `audit` show the profile and the decisions.
`pai agent allow <command> --region <region> --max-starts <n> --job-hours <h>`, `remove` and
`set --max-job-hours <h> --otherwise ask` write it only with `--yes`, which the guard denies to agents, so only the
operator writes it. A new profile has `max_job_hours` 0: set it before an entry with job-hours can start.

## Checks on a session

Before the first unattended use, check that `ask` prompts, that `auto` starts a profile call alone, and that an edit
in a code folder gives `otherwise`. Answer "no" to prompts. The `auto` check bills.

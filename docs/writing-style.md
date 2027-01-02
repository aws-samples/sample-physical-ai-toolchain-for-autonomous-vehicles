# Writing style

These rules apply to all public text: docs, figures, skills, code comments, `--help`, messages and commit messages.

## Write for the reader's task

- Each page serves one reader and one task, and says so in its first sentences.
- Open a page with one or two plain sentences that say what it covers. No pitch. Put costs and data rules in the
  section where they apply.
- Keep only what the reader needs to act: steps, commands, checks, costs, deleted data and private data. The code and
  `--help` hold how the code works inside.
- Name a failure only if a reader can meet it in normal use, with its fix.
- Read the code before you write what a command does, deletes, bills or needs, and before you give a default or a limit.
- When you shorten a text, keep the condition that makes it true ("only with `--keep-data`"). A short sentence that is
  wrong is worse than a long one.
- Put a note about deleted data, security or confidential data before its step.
- Say a fact once, on the page that owns it, and link to it from the other pages. The same holds for a figure: one idea
  has one figure in all the docs.
- When you change a command, a default or a version, search for every other place that names it: pages, `--help`, the
  UI, messages and skills.
- Tell the reader what to do for what they want. If a section has more than one case, use a table ("To", "Run"), not
  a paragraph that explains the exceptions.
- When you add a sentence, look for one that you can cut. If a section grows for a few readers only, move it to a page
  of its own and leave a link.

| Fact | Page that owns it |
|---|---|
| The plan rule: a run command prints its plan, and `--yes` starts it | README "How it works", [overview.md](overview.md#commands) |
| Stages and stacks, the tests on AWS, known limits | [overview.md](overview.md) |
| Settings of `pai.toml`, with their defaults | [pai-toml-settings-reference.md](pai-toml-settings-reference.md) |
| What bills, idle and per run | [cost-model.md](cost-model.md) |
| Billing guards, instance types, quotas, caps | [limits.md](limits.md) |
| Names of stacks, buckets, parameters, tags and IDs | [naming-conventions.md](naming-conventions.md) |
| Pinned versions | `pins/` and [pinned-dependencies.md](pinned-dependencies.md) |
| Dataset licences and the rules for their outputs | [datasets.md](datasets.md), `THIRD_PARTY_LICENSES.md` |
| Rollout and hardening actions | [organisation-rollout.md](organisation-rollout.md) |
| Stop all charges | [teardown.md](teardown.md) |

## Kinds of page

- The **README** is the entry point: what the sample is, the prerequisites, the Quick start and links. The detail, the
  full diagrams and the legal texts have their own pages.
- A **guide** gives numbered steps, each with its commands and a `Check:` line. The check quotes what the reader sees
  when the step worked, and it is true for each case that the step allows.
  - It follows one example from the first step to the last, in the order in which the reader works. The steps have
    plain names, not the numbers of internal stages.
  - The example works as it is written: the public ID of a dataset item, a query that fits the data, values that an
    earlier step prints. Run each command, or at least its plan, before you publish it.
  - After the example, it shows how to use the reader's own data, and names the step where they continue.
  - It ends when its task ends. Options and rare cases go to another page.
- A **reference** page gives tables and short definitions.
- A **runbook** for a fault has Symptom, Cause, Steps and Prevention.
- A **design record** says what it covers, then gives each decision as `### D<n>. <title>` and its reason.
- An **architecture decision record** ([adr/](adr/README.md)) holds one accepted decision.

## Simplified Technical English, about 80%

Write in [ASD-STE100](https://www.asd-ste100.org/) Simplified Technical English about 80% of the time. Break a rule
only when STE loses precision or hides a term that the reader must learn.

- Write one idea in each sentence: an instruction in 20 words or fewer, a description in 25 or fewer.
- Start an instruction with the verb, and put a condition first.
- Use the active voice, simple words and one word for one thing. "Must" is a requirement, "can" a possibility.
- Use no semicolons. A colon introduces a list, a command or an example, never a bare link.
- Keep code, commands, paths, identifiers and error text exact, in backticks. A line break never splits them.

## Commands in the docs

- A shell block holds only commands, one on each line, with no comment. Interactive zsh does not read `#` as a
  comment.
- Show a run command once, without `--yes`. The README's Quick start and the teardown also show the start.
- Do not repeat the plan rule, that a command is billed, or who approves it. Name a cost only where it goes on while
  nothing runs, or where the reader chooses between options.
- Put a command that asks for input last in its block.
- A block works where the reader runs it: it sets each variable that it uses, and the text says if it runs on the
  desktop.
- Give a command that a person can read and change. To change a file, show the lines to write, not a `sed` command.
- When the reader needs an account, a token, a licence or a model, link to the page where they get it, and name each
  item.

## Code details and IDs

- In a guide, name what the reader uses: the `pai` command, the flag, the `pai.toml` setting. Name the two or three
  options that the reader needs, and point to `--help` or `pai.example.toml`.
- Give a default in one place, and do not copy a pinned value.

## Claims, licences and third parties

- Make no claims ("secure", "safe", "compliant", "production-ready", "guaranteed", "verified"), rankings or
  comparisons.
- Give no legal reading, and no condition that the licence does not have. Link to the licence, and leave a decision to
  "your legal team".
- Point to third-party terms with one sentence, once on a page, with a link to the row in `THIRD_PARTY_LICENSES.md`.
- Say what this sample adds to third-party software, not what it lacks. Name a third-party product only if the sample
  installs, runs or reads it, never as an alternative.
- Cut a sentence that breaks a rule. Do not move it to a comment, a commit message or another page.
- Give no amount of money, estimate, price or price comparison. Say what bills and while it exists, link to
  [cost-model.md](cost-model.md), and for an amount to the [AWS Pricing Calculator](https://calculator.aws/). This
  holds for comments, messages and agent skills too.
- Give no run time, speed or score measured on a third-party dataset.
- List no controls, weaknesses or attack paths. A suspected weakness goes to [SECURITY.md](../SECURITY.md).

## Pages for coding agents

- A prompt that a reader copies is short: it names the file to read and says to follow it. The steps are in that file.
- Agents and people follow the same steps in the same order. An agent recommends the default, and asks before it
  changes a setting.

## Links and names of sections

- Before you rename, move or cut a heading, search for links to it, also from outside the repository, and for messages
  and comments that name it. Keep the old anchor with `<a id="old-name"></a>`.
- A generated page says so at its top, with the command that writes it. A test finds a stale copy.

## Time, history and internal references

- Write what is true of the code, with no history or words that date the text ("new", "now", "no longer"). The
  [roadmap](roadmap.md) names each planned feature in one line.
- Write no dates, run or account IDs, commit hashes or counts that change. Only `CHANGELOG.md`, the `NOTICE` files
  and `THIRD_PARTY_LICENSES.md` have dates.
- Write no issue numbers, review rounds, ticket IDs or names of people. An example uses a placeholder (`<run-id>`).

## NVIDIA's names

- Name NVIDIA's models and tools by family: NVIDIA Cosmos, Cosmos Curator, NVIDIA Cosmos Reason, Cosmos 3 Reasoner
  (Cosmos 3 in its reasoning role), Cosmos Embed, Cosmos 3, Cosmos Guardrail, NVIDIA OmniDreams, NVIDIA Omniverse
  NuRec, NVIDIA AlpaSim, NVIDIA Alpamayo, NVIDIA AlpaGym, NVIDIA TensorRT Edge-LLM, NVIDIA NCore and NVIDIA
  PhysicalAI-AV. Give the full name at the first mention on a page, then the short name (Cosmos Reason, NuRec,
  AlpaSim, Alpamayo, AlpaGym, NCore, the Cosmos guardrail).
- Where a specific model runs, add the exact model in code format: Cosmos Reason (`nvidia/Cosmos-Reason1-7B`), or the
  flag that picks it: Alpamayo (`--driver alpamayo1_5`).
- The UI and the figures give the family name, and the variant in brackets: Alpamayo (1.5).
- Name a Stage 5 run by its command: the `transfer` run, the `transfer-mv` run. Its model is Cosmos.

## Names in this sample

- The entries of `catalog/runs/` are the run register, each one a catalogue record. A run's own record is `run.json`.
- A setting that turns a stack on is `[stages.<name>] enabled`, `[tools.<name>] enabled` or `[ops] enabled`. A gate
  checks a result: the Flywheel gate, a quality gate, a regression gate.
- Write "data-lake region", "data-lake side", "the shared cache" and "Slurm".

## Code comments

A comment, in English, says why the code does something, or what a user of it must know, once and in as few words as
possible. It does not retell the code. For more, it names the docs page and the heading. It names no backlog item,
review item, review round or commit.

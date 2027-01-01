# The reasoning judge and the rollout judge

Read this before you plan a bench with the `judge` word, a `pai launch rollout-judge` run, or
`pai flywheel judge sample|labels|agreement`, or before you tell the owner what a judge score or outcome means. The
flags of `pai launch rollout-judge`: the `pai-launch` skill.

## The reasoning judge (AlpaJudge)

1. The Spec's `verifier` components `reasoning-judge-rb` and `reasoning-judge-rf` (pins `ALPAJUDGE_REF`,
   `ALPAJUDGE_REV`, each with its `checkpoint:`) and `video-verifier` (the quality gate's model) go through the
   registry like any pin component.
2. A bench with `--alpamayo-args '<tag> judge'` records each checkpoint's score contract (`pai runs show`: the params
   `judge_rb_contract`, `judge_rf_contract`).
   - On the open-loop board, each judge score carries its contract (`judge_rb_alignment@<contract>`).
   - `bench compare` says `judge RB scores not compared` when the contracts differ.
3. Judge scores are advisory (`scripts/flywheel/metric_contract.json` `judge`): they decide no verdict. Never present
   one as evidence of safe driving or as a gate result.
4. The `judge` word is off by default. Its scores are for evaluation only. Use them beyond that only when your legal
   team confirms that the terms allow it (`THIRD_PARTY_LICENSES.md`).

## The rollout judge (Cosmos Reason on AlpaSim videos)

1. `pai launch rollout-judge --source-run alpasim-batch/<run-id>` (or `alpasim/…`, `flywheel-mine/…`,
   `flywheel-label-sample/…`) writes advisory outcomes. It never changes a verdict. Plan it, and give the operator
   its `start it:` line.
2. The Spec's `rollout-judge` component (pins `R2_REV`, `contract: rollout_judge/contract.json`) shares its model,
   Cosmos Reason (`nvidia/Cosmos-Reason2-8B`), with `video-verifier`. The contract's sha256 is part of its version,
   so a prompt change is a new version.
3. A library's `gate_policy` takes `rollout_fail`, `rollout_fail_at_fault` or `rollout_mode_<mode>` at tier
   `advisory` only (`metric_contract.json` `rollout_judge`). `rollout_inconclusive` is refused.
   - Never raise that tier: `pairs.py` refuses a higher one, and a gate on the judge is an organisation step.
4. The outcomes of rollouts on PhysicalAI-AV or NVIDIA scenes are confidential: name counts and states only, never an
   outcome, a mode, a note or a rate.
   - No CLI read prints the rows: the owner reads `outcomes.jsonl` on the desktop.
   - Each milestone note passes the text check of Cosmos Guardrail (`nvidia/Cosmos-Guardrail1`) before the upload. A
     note that does not pass is empty (`note_guardrail`; `summary.json` `notes` counts them).
   - The plan's `text check` line says MISSING when the shared cache lacks the Cosmos guardrail. Then plan
     `pai cache fill --models cosmos_guardrail1 --fill models` for the operator.

## The agreement check with people

`pai flywheel judge sample|labels|agreement` checks the rollout judge against people. A PASS is evidence only.

1. The sample: plan `pai flywheel judge sample alpasim-batch/<run-id> --seed <s> --name <name>`. It draws a sealed
   sample of at most `JUDGE_MAX_ROLLOUTS`, never of a failure set. Then plan
   `pai launch rollout-judge --source-run flywheel-label-sample/<run-id>`.
2. The labels: the owner fills in the run folder's `labels.template.jsonl` without the judge's answer, with each
   DEFAULT video's metrics table (top right: the scorers' answer) covered.
   - Plan `pai flywheel judge labels flywheel-label-sample/<run-id> --labels FILE`. On the owner's word, give the
     operator its `start it:` line.
   - On NVIDIA or PhysicalAI-AV scenes, the videos and the file are confidential: do not read them into the
     conversation.
3. The agreement: the owner declares the criteria file (`scripts/flywheel/judge-criteria.example.yaml`). Plan
   `pai flywheel judge agreement verifier-labels/<name>@v<NNN> --judge-run rollout-judge/<run-id> --criteria FILE`.
   - It scores the holdout only. Its plan is the read: it prints the verdict (PASS, FAIL or INSUFFICIENT_EVIDENCE),
     each check's state and minimum and the counts, never a rate. The start saves `agreement.json`.
   - `--repeat-run rollout-judge/<run-id>` adds a second judge run of the same judge version (made with
     `--no-reuse`): the repeat flip rate. A criteria file with `flip_rate` and `min_repeat`, as the example file,
     needs it: without it the verdict cannot be PASS.
   - `--review-run flywheel-review/<run-id>` adds the review's labels of single rollouts in a block of their own,
     marked as review labels and never in the verdict: the reviewer saw the mining result. Its line prints counts
     only.
4. Its refusals:
   - A holdout keeps its first criteria file, also in a sample drawn again under another name.
   - A judge run of the batch with a holdout rollout over its limit is refused: judge the sample run.
5. On a PASS, give the owner the approve plan (`--evidence flywheel-agreement/<run-id>`). The tier stays `advisory`.
   Other evidence of the judge (a batch, a gate) needs an override: never suggest it.

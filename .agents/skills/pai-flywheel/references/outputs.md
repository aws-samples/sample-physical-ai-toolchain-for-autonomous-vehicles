# What the Flywheel commands print

Read this when a word or line of a Flywheel command's output is unclear, or before you tell the owner what it means.

What the words and lines of each command's output mean. The rules (who decides, what stays confidential, what to tell
the owner) are in [SKILL.md](../SKILL.md); `NO_MAP` and `NO_ACTORS` are in its
[Evidence profiles](../SKILL.md#evidence-profiles), and what each command prints for them in
[Evidence profiles](#evidence-profiles) below. The words of the Flywheel:
[docs/flywheel-ops.md](../../../../docs/flywheel-ops.md#words-used-on-this-page).

## gate

- **`indicative`.** A metric over fewer than 10 scenarios, or an event rate over fewer than 30 pairs. It does not
  change the verdict. The rollouts of one scene are not independent, so the result is a first look.
- **`WARNING: Warm-up on the logged path`.** The new AlpaSim ran another warm-up, or one that its
  `wizard-config.yaml` does not record (`unknown`). A delta can come from the warm-up.
- **`Graded by plugin`.** A driver of that batch ran as a plugin (an Alpamayo 2 Edge driver, or a Policy
  candidate's `<name>@candidate:<run-id>`; `graded_by: plugin`). It does not change the verdict.

## mine

- **Default rules.** Mining triggers on the ego's own events (`collision_at_fault`, `left_corridor_laterally`,
  `offroad` and `wrong_lane` with a map, `safety_monitor_triggered`), on a failed rollout and on `left_logged_path`:
  the miner counts a rollout that left the logged path (4 m) as a failure. The plan names the events that the video
  shows after that point, and the review starts at the first of them. Other contacts are context. A rear-only contact
  (`rear_only`) is no failure by default, and a progress or obstacle rule is context on it.
- **Rule files.** `--rules <file>` changes the rules: add `collision_rear`, set `left_logged_path: false`, or
  `fell_behind: {progress_rel_below: <limit>}`, or `all_of` groups, which trigger only when every limit breaks, such
  as at fault and fell behind (`scripts/flywheel/mine.example.yaml`). A rules file is `mine_rules: {version: 2}`; the
  tool refuses another version.
- **Event times.** Each mined failure names its rollout's video and the event time (`video`, `times`, `at_s`,
  `video_s`). They come from the GPU host's `rollout-facts.json`, in AlpaSim's scored window; a plugin run's come
  from its measure sandbox, and the gates of its driver say `graded_by: plugin`.
  The plan prints only how many failures have a time.

## review

- **Decisions.** Kept, dropped, undecided and held out, each scene by its ID.
- **Labels.** With `--labels`, one line of counts: the labelled rollouts, their scenes, how many have an event time
  and how many name the rule that fired wrongly. Never an outcome, a mode, a fault, a time or a note: they stay in
  `review.json`.
- **A refused line.** `the labels file, line <n>: …`: a rollout that is not a failure of the mine run, a value without
  an outcome, a value outside the rollout judge's lists, a time after the end of the rollout's video, a trigger that
  did not fire on the rollout. The owner fixes the file.

## library new

- **The scenes.** The scenes of one held-out set of the split, with the uuid of each NVIDIA scene that loaded and the
  ODD tags.
- **The split check.** For each scene from this pipeline's NuRec, the plan finds its drive from its runs. It refuses a
  drive in two sets (`drive <id>: scene <a> in train, scene <b> in gold`) and a row under another drive. A WARNING
  names a scene with no catalogue drive.
- **Variants.** A Cosmos (`--model transfer2.5`) variant's scene (the NuRec run of a synced `--ncore-out` sequence)
  stays only when its sample counts as a variant (the cycle's rule, [SKILL.md](../SKILL.md#cycle-records-and-exports));
  a note names the others. A Cosmos 3 sequence has no variant checks, so its scene stays.

## generate

- **Windows.** Each kept failure with an event time gives the window of `--seconds` (default 10) around its first
  event. A failure in the middle half of a job's window of its scene shares that job, so a longer `--seconds` merges
  more failures into one job.
- **Sources.** The NuRec dataset of a scene from this pipeline's NuRec (`nurec:<run-id>`), with `--ncore-out` on your
  own data only, so that the variant becomes an NCore sequence. Or the clip of an NVIDIA scene: the plan says to check
  the window.
- **Kept classes.** `KEEP_CLASSES` come from the window's clip tags, else from the scene's tracks. Without either, the
  job runs without the kept-object check.
- **`left out`.** A kept scene without an NCore source or an event time, with the reason. A failure has no event
  time when its mine run read no rollout facts (mine the batch again; if its launch wrote no `rollout-facts.json`,
  mine a batch of the deployed runner), or when its facts hold no event (a progress or path rule, such as
  `fell_behind`); the line counts each cause. A review label's `video_s` is the failure's time (the job line counts
  them: `at the review's event time`), and a scene whose failures the review labels pass is left out
  (`the review's labels leave no failure`: the line names no outcome).

## cycle close

- **Each run.** Its role, the verdict word, the metric count of the gain and what changed (`runs diff`, on stderr).
- **The verdict and the gain.** A named batch against a baseline gives them; the batch that the failures came from
  never does. Without such a batch, the improve loop's verdict run (a child of the execution) gives them.

## bench list

- **What makes one suite.** A library: its sha256, split seal and metric contract. Open loop: the events or the
  sample set. Transfer: the clip set and the quality gate's thresholds. Auto-label training and export: the eval set.
  Reconstruction: a NuRec input and its settings, with the NuRec run image as the subject. Retrieval: an eval set
  version of `pai search eval` (`pai-search`).
- **The name.** A library suite's name is `<name>@<version>`.
- **The runs.** Each suite's runs and the newest one.
- **PhysicalAI-AV.** One run on PhysicalAI-AV data is enough to mark the suite.
- **`approved: <component>`.** A run of the suite is a run of an approved version (the registry of the home GPU
  region; a note says when it does not read).

## bench show

- **The reference.** Its rows come first. It is the newest run of an approved version: a run that its approval names
  as evidence, or a batch of the harness gate that it names (`reference: … (approved: <component>)`). Else it is the
  newest run.
- **`not comparable`.** A run that differs from the reference in a part that is not the subject (another evaluation
  set or contract, instance type or harness) is listed apart, with that part. It is never ranked.
- **Event measures.** A rate, k of n with its Wilson 95 % interval, ranked by the bound on the worse side. A library
  row's N names its scenarios.
- **`indicative`.** A rate of fewer than 30 items, or a row or cell of fewer than 10 scenarios.
- **`time:`.** Each row's wall time, its instance-hours by type and purchase option and its GPU-hours, with no price.
  A library row counts its driver's launches that ran in the batch; reused launches count in their own batch. One
  scene's hours: `pai runs lineage nurec/<RUN_ID> --time`.
- **`--scenes`** (a library suite). One row per scenario, worst first by the Wilson lower bound of a driver's failing
  rollouts: k of n per event measure and per gate of the library, over the comparable batches. Only rollouts with
  evidence count. Then one row per ODD value, with its scenarios and each measure per driver. `--json` names the
  failing rollouts' video folders.

## bench compare

- **The third line.** The comparability and the attribution: `attributable: yes (1 change: …)`, `confounded: …`, or
  `not comparable: …` and no deltas. Two retrieval evals print `comparable: …` and what their records do not hold,
  with no attribution.
- **Per measure.** The pairs and the state: `BETTER`, `WORSE`, `UNCLEAR` (the 95 % interval holds 0),
  `INSUFFICIENT_EVIDENCE` (below 10 pairs) or `NO_INTERVAL` (one value per run). Then a library's scenarios,
  `indicative`, and the flips of event metrics with their scenarios and ODD tags.
- **`evidence:`.** The count of a side's rollouts that a library leaves out of some measures' pairs (`NO_MAP`,
  `NO_ACTORS`).
- **Comfort.** One of the batch's own measures, advisory, from the rollout log on the GPU host. An `own <measure>`
  line of a library gives the driver minus the log over the same scored window, with one estimator: the pairs, each
  side's mean and B − A, with no state. Lower is only smoother. `pai runs show alpasim-batch/<RUN_ID> --own` gives a
  batch's table.

## Evidence profiles

What `NO_MAP` and `NO_ACTORS` mean in each command, and what to tell the owner.

- One evidence profile per library. The plan's `evidence:` line names the profile of each scenario: a map or no map,
  and the tracks of each NuRec scene (its `run.json` `scene_tracks`). `gates.json` `evidence` shows what each scene
  had.
- A map measure on a scenario without a map gives `NO_MAP`. A collision or obstacle measure on a scene with no other
  road user in the scored window gives `NO_ACTORS`. Such a check has no evidence, so it is never a pass:
  - in a gate or a batch, it blocks a relative gate (no GO);
  - in `mine`, the rule is `not evaluable`: the scene is not free of such failures;
  - on a board (`bench show`), the cell has no value and no rank;
  - in `bench compare`, the `evidence:` line counts each side's rollouts that the library leaves out of some pairs.
- Tell the owner to put such scenes in a library of their own. A lidar scene from your drives gets tracks with
  `pai launch nurec --dataset-s3 <sequence> --autolabel-run autolabel/<run-id>` (`docs/nurec-alpasim-extras.md` §17,
  `pai-launch`). A camera-only scene from your drives stays without them (`params.scene_tracks` 0).

## launch alpasim-batch

What a start of `pai launch alpasim-batch` prints of a batch's results:

- It prints the tables of `summary.md` only when every scene is a NuRec reconstruction of operator data.
- On any other scene (an NVIDIA scene, PhysicalAI-AV data, or a scene whose source records do not read), it prints
  the path of `summary.md` and the relative gate's states. With `--parallel 1` it also prints one
  `[result lines withheld: …]` line for each block of AlpaSim's result lines (and of the drivers' reasoning text) in
  the runner log that it shows.
- Its `--report` prints only the path, for every batch.

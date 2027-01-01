# Benchmarks on fixed suites

Read this before you run `pai flywheel bench list`, `bench show` or `bench compare`, or before you tell the owner
which run, driver, model or preset is better. All three are reads: run them yourself. What each line means:
[outputs.md](outputs.md).

## List the suites

`pai flywheel bench list` (`--kind library|open-loop|transfer|autolabel|export|reconstruction|retrieval`,
`--since <YYYY-MM-DD>`) prints each suite that the run records name: its id and name, its runs, whether it is on
PhysicalAI-AV data, and `approved: <component>` ([outputs.md](outputs.md#bench-list)). A batch of a train library
(`set: train`) is no suite: it is a training batch to mine, never a comparison of drivers.

## Show a board

`pai flywheel bench show <suite>` takes the suite's id, or its name when one suite has it.

- It prints one row per run and subject (a driver label, the model, a preset, `baseline` or `finetuned`, the
  checkpoint, the reconstructor), with N and the run's state. A preset file of a run (`--preset-file`) is the subject
  `<name>@<sha256 prefix>`, so two files of one name stay two subjects. The reference's rows come first.
- Read the `not comparable` line first: those runs are never ranked. The reference, the ranking, `indicative` and
  the `time:` line: [outputs.md](outputs.md#bench-show). A `NO_MAP` or `NO_ACTORS` cell:
  [Evidence profiles](outputs.md#evidence-profiles).
- Tell the owner that an `indicative` row or cell is a first look, not a result.
- Which scenarios fail most (a library suite): `pai flywheel bench show <suite> --scenes`. Its `--json` names the
  failing rollouts' video folders: give the owner those paths.

## Compare two runs

`pai flywheel bench compare <stage>/<RUN_ID> <stage>/<RUN_ID>` compares B against A, item by item (a rollout, an
event, a clip).

- `--subject S` once compares one subject in both runs. Twice, it compares A's subject with B's. With one run, it
  compares two of its subjects, for example `alpamayo1_5` and `alpamayo1_5@alpagym:<run-id>`.
- Its third line is the comparability and the attribution. Then come each measure's pairs and state
  ([outputs.md](outputs.md#bench-compare)). A `not comparable` pair of runs has no deltas. The `evidence:` line:
  [Evidence profiles](outputs.md#evidence-profiles).
- Comfort (the `own <measure>` lines; `pai runs show alpasim-batch/<RUN_ID> --own`) is advisory, and no gate reads
  it: never call one driver better from it alone.

## Suites on PhysicalAI-AV data

On PhysicalAI-AV data (NVIDIA scenes, NuRec scenes of PhysicalAI-AV clips, the events, PhysicalAI-AV eval clips,
every export), the three commands print only these, in text and `--json`:

- states, N, the scenarios, `indicative`, counts, flips, run IDs and each row's time (k of n of an event measure is
  a value, so they do not print it; a row's time is no value);
- the run pages where `pai ui` shows the values.

Give the owner those words and counts. The owner sees the values in `pai ui`'s Benchmarks
([concepts.md](concepts.md#the-owners-views-in-pai-ui)).

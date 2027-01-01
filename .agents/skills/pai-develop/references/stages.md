# A stage env key, a stage, or an opt-in of an NVIDIA tool

Read this when you add a key to a stage's env, add a stage, give a stage its billing guard, or change how an NVIDIA
tool runs.

## A stage env key or a stage

- A key added to `STAGES[stage]["env"]` in `stacks/sfn_runner/stages.py` becomes `--<key-lower>` on
  `pai launch <stage>` with no CLI edit. `FORMATS` sets its type: `[01]` gives `--x/--no-x`, `a|b|c` a choice,
  `LOOKUP_LISTS` a repeatable flag, anything else a string. `stages.validate_params` in the launcher's dry run is the
  one gate (no Click `required`). Check with `pai launch <stage> --help` and `pai commands --json`.
- A new `STAGES` key gets `pai launch <stage>`, its `ROWS` entry (the table iterates `STAGES`) and its guard kind
  (the `launch` group is run) without a CLI edit; the stage itself needs its state machine and tests (AGENTS.md).
- Its billing guard is its `ud_guard_min` (minutes), the one place of the number. `stacks/config.py` makes its
  `[stages.<stage>] guard_min` setting from it (give the section a line in `SECTIONS`), then
  `python3 stacks/config.py write`. Its `bin/run-gpu.sh` block uses `shutdown -h +"$UGM"` and
  passes `UD_GUARD_MIN`; its runner sets its own guard from `UD_GUARD_MIN`, and without it stops at once with
  `FAIL: no UD_GUARD_MIN` (no number in either: `tests/test_orchestration_backends.py`).

## A change to an NVIDIA tool's behaviour

- NVIDIA's tools (AlpaSim, NuRec, Cosmos, AlpaGym) run with their shipped configs. Keep their defaults: a change to
  one is an opt-in flag, never a new default. Example: `CPU_DECODE` (`--cpu-decode` on `pai launch alpasim`,
  `alpasim-batch` and `pai pipeline improve`) sets AlpaSim's `driver.model.image_decode_device=cpu`.
- Make it a `[01]` stage env key ("A stage env key or a stage" above); the runner applies it and records it in
  `run.json`.
- Where the flag helps, the plan or the runner prints one line that recommends it, with the condition (for example:
  several scenes).
- Document it in the page of that tool (its row in the "Change one simulation" table of
  `docs/nurec-alpasim-extras.md` for AlpaSim): what it changes, when the plan recommends it, and that the
  default is NVIDIA's.
- An always-on change (a patch in `ALPASIM_PATCHES`, a pin) changes the approved simulator: it goes through
  `pai flywheel candidate create` and `pai flywheel gate`, and the owner approves it.

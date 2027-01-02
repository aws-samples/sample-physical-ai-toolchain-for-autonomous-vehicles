# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- The agent skill `pai-e2e-test`: an end-to-end test on AWS before a release, with its phases, a PASS rule for each, the
  phases that a changed part needs, and a result table.
- The progress of a `pai search embed`: the embed job replaces `progress.json` in its run folder after each group of
  clips (`containers/search/embed_progress.py`). `pai runs show` and `pai runs watch` (also `--json`) give the new
  clips done of all, the clips per minute, the estimated end and the skipped and refused clips, and after a stop the
  clips left; the run page of `pai ui` shows them as a bar. Deploy `PhysicalAiAutoSearch` for the job's part.

### Changed

- The docs, the messages of `pai` and `pai ui` say what bills and while it exists, without amounts. For an amount, they
  point to the [AWS Pricing Calculator](https://calculator.aws/). `pai desktop status` gives the size of a kept disk.
- The CI workflows and the development tools have later versions: checkout 7.0.1, setup-python 7.1.0, setup-node 7.2.0,
  CodeQL 4.39.7, dependency-review 5.0.1 and pytest-xdist 3.9.0.

### Fixed

- `pai ui`, **Launch**: the billing of a stage on AWS Batch gives the timeout of its Batch job and three attempts (a
  Spot retry, then one On-Demand), not the EC2 limit and two attempts. In a capacity reservation, the line of a passed
  dry run says that the reservation bills.
- `pai ui`, **Launch**: on a phone, a confirmation puts each label over its value, so a run or reservation ID keeps its
  line.
- `pai ui`, **Search**: the help shows the mark of an index run with skipped clips as the page does.
- `pai ui`: an AlpaSim run with no other road user in its scored window gives its collisions as **Not scored: no road
  users**, not as 0 collisions passed. The result of a run without road users or without a map names them and has no
  pass mark.
- `pai ui` and `pai data status`: a drive with an incomplete split says that the split waits, runs or failed, and gives
  the command that lists the Batch jobs.
- `pai ui`, **Agent guard**: mode `auto` says that the agent must start with the `AWS_PROFILE` that `.env` sets, and its
  start commands show the place of the profile when the page knows none.
- `pai desktop app`: the local proxy joins a response header over two lines into one.
- A split, quality check or probe job runs again after a Fargate Spot reclaim, up to four attempts in all, also when a
  reclaim ends an attempt during its start. An exit code of the job itself is final. Deploy `PhysicalAiAutoIngest`.
- A recording that turns too little for the clock check gets the warning `low_turning:<seconds>`. It stays ready for
  NCore when its data is complete and a normal camera delay explains the offset of the cameras. Deploy
  `PhysicalAiAutoIngest`.
- `pai launch alpasim --renderer sim-auto`, its Step Functions start and a scenario library batch stop before
  anything bills when the licence of `nvidia/Cosmos-Guardrail1` is not accepted, as `--renderer omnidreams` does.
  A condition of `HF_REPOS_SOME_INPUTS` can name more than one value (`RENDERER=omnidreams|sim-auto`).
- `pai launch transfer` refuses a `--preset` name that is no preset of `pai launch presets transfer` or of a
  `--preset-file` in its plan, not in the `Validate` state after the start; its help names real presets.

## [0.1.0] - 2027-01-01

### Added

- A sample AWS CDK app and the operator CLI `pai` for the autonomous vehicle and ADAS data loop in one AWS account,
  from drive recordings to closed-loop simulation, with NVIDIA Cosmos, NVIDIA Omniverse NuRec, NVIDIA Alpamayo and
  NVIDIA AlpaSim ([README](README.md)). `pai` shows the plan of every billed step before the step starts, and
  `pai ui` shows the runs, logs and outputs of each stage on a local page.
- The stages and tools of [Toolchain components](README.md#toolchain-components).
- Settings in `pai.toml` ([pai.example.toml](pai.example.toml)).

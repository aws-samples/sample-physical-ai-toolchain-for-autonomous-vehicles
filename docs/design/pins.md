# Design: one source for every pin (`pins/`)

This record covers where each pin lives, how stacks and runners read it, and what moves it. For the steps, see
[pinned-dependencies.md](../pinned-dependencies.md).

## Decisions

### D1. Layout

Images, pip sets and npm tools have their own files in `pins/`, in Dependabot's formats, and the other kinds are
sections of `pins/pins.toml`. The hash locks stay next to their code, because each compiles for its own platform or
closure.

#### Python versions

The repository needs CPython 3.12 or newer. The job images and the runner venvs with torch or NVIDIA wheels use 3.12,
the Lambdas and the video quality gate 3.13, `pai track log` the Python that runs the CLI, and an upstream with a
`uv.lock` its own Python.

### D2. Generated files

At synth, `stacks/pins.py` renders `pins.env` and the manifests, and git tracks none of them. So a Dependabot pull
request needs no regeneration step, and the next synth carries it to every reader. The module uses the standard
library only, because `bin/` and the tests load it by path.

### D3. Runners

Each runner copies its stack's `pins.env` on every run, so a reused host keeps no old pins. It sources the copy only
when the last line is `PIN__END=1`, so a cut-off copy never loads. The EXIT trap is set before the load, so
a failed load shuts the billed instance down.

### D4. Deployed copies

A direct launch stops, and names the stack to deploy, when the deployed `pins.env` is missing or differs in a pin that
its readers use, because the runner would bill the GPU with old pins. A change that `pins.env` does not show
(`cache.json`, a lock) counts as used. An unused pin gives a note, so it forces no deploy.

### D5. Dependabot

Dependabot moves the public images, pip sets, npm tools, actions, pre-commit hooks and `requirements-dev-lock.txt`. A
person moves the git commits, Hugging Face revisions, tools, apt versions and other hash locks, because each needs a
reading of the upstream change. No block reads `pins/images/ngc`, because the NGC registry needs a key and
`.github/dependabot.yml` holds no secret.

### D6. CLI

`pai pins` reads `pins/` through `stacks/pins.py`, changes nothing and has no `--yes`. Only `deployed` and `status`
read AWS. `status` recommends only a newer release, because without the history a commit cannot be ordered against a
tag.

### D7. Guidance

The reason for each value is a comment above it in `pins/`.

### D8. Tests

The code cites these test rules by number:

1. `pins/` loads, and `pins.env` is shell-safe.
2. One source: no value of `pins/` is written in code outside it.
3. Every `PIN_` name of a runner is in `pins.env`.
4. `PhysicalAiAutoBase`, `PhysicalAiAutoIngest` and `PhysicalAiAutoSearch` upload the same `pins.env`.
5. Each Dependabot directory of `pins/` but `pins/images/ngc` is in exactly one block.
6. D4 holds on the checkout.
7. Each release index matches its pin.

## Checks after deployment

`pai pins status` shows no copy that is missing or differs in pins its readers use. Launch plans with `--orch ec2` and
`--orch sfn` print no pins warning.

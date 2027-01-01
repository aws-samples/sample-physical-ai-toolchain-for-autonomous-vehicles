# What upstream has: who moves a pin, the states and the Recommended entries

Read this when a row of `pai pins outdated` or `pai pins status` is `head`, `not-checked` or held, when you need the
detail of a Recommended entry, or when you need to know whether Dependabot or a person moves a pin.

## Who moves a pin

- In `pins/`, Dependabot moves the public images, pip and npm only (outside it, the workflows' actions and the
  pre-commit hooks).
- A person moves the NGC images, git commits, Hugging Face revisions, tools, apt versions and the locks, after
  reading the upstream change.

## The states of `pai pins outdated`

`pai pins outdated` compares with release tags, the default branch, the Hub's `main` and an image's tags of the same
shape (its `head`: the pinned tag names another digest). It does not judge whether a newer one works here.

- `release`: a newer release than the pin's.
- `head`: a pin at no release tag (an untagged commit such as `ALPAGYM_ALPASIM_REF`) whose branch head moved. Offline it
  cannot order that commit against the newest release that it names, so read the compare page (`--json`, against
  that release) first. A pin whose `tag` upstream does not have, or names another commit, is `head` too: its commit
  moved without the tag, or upstream moved or removed the tag. Read both commits, then fix the pin's `tag` or its
  commit.
- `not-checked`: one upstream that did not answer or sent no usable answer. The other rows still count.
- A pin with `hold = "<why>"` in `pins/pins.toml` (such as `FLASHDREAMS_GRPC_REF`) is `current` with the hold in its
  status. Never move it to the head or a newer release.

## The Recommended entries of `pai pins status`

- Recommended has one entry for each newer release. Each entry gives:
  - the release and compare pages to read;
  - the licence row to check (a pointer, no judgement);
  - `gate first`, with the plans of `pai flywheel candidate create` and `pai flywheel gate`, when a component of the
    owner's Flywheel Spec holds the pin (SKILL.md "Upgrade a pin", the Flywheel gate);
  - `then`, the deploy plans (one for each region);
  - `steps` (`pai pins show NAME`).
- A moved branch head is listed, not recommended. Read its compare page first (against the newest release when there
  is one). A head of a Spec component's pin shows its gate.
- A pin that another pin decides (esmini's fmt gitlink, the Curator and CVAT commits: `FOLLOWS` in
  `pipeline_cli/lib/pins.py`) is a `with` line of that pin's entry, never an entry of its own.

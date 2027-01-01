# Pin failures: the other symptoms

Read this when a pin failure is not in the Debug table of SKILL.md. The guide's
[Debugging](../../../../docs/pinned-dependencies.md#debugging) gives the cause of each row too.

| Symptom | Read |
|---|---|
| a runner: `no complete code/scripts/pins.env`; Validate: `no code/scripts/pins.env` | `pai pins deployed`; `PhysicalAiAutoBase` is not deployed from this checkout: plan its deploy |
| a launch or `pai search embed`: `NOTE` / `note: … differs only in pins that … does not read` | it starts; `pai pins deployed` says what the readers of those pins (the desktop) need |
| `pai launch caption`: `the text check of PhysicalAiAutoIngest differs from the checkout's` | a pin or a build file of the caption image changed since the deploy: [deployed-copies.md](deployed-copies.md) "The data-lake side of the cache" |
| `pai launch caption`: `no text check for the captions in <region>` | the deploy ran but the fill did not: the fill line that it prints, as a plan |
| `manifest unknown`, an unknown digest or tag | resolve the tag's index digest again |
| NGC `401` | the account has no NGC key with pull rights |
| Hugging Face revision not found, or 401 / 403 | `pai pins outdated --kind hf`; a gated licence not accepted (`pai preflight`, the `pai-setup-deploy` skill) |

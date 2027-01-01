# Deployed copies and the data-lake side of the cache

Read this when `pai pins deployed` or a launch reports a stale `pins.env` copy, when a pin or a build file of the
caption image changes, or when `GUARDRAIL1_REV` moves.

## The deployed copies

- `pai pins deployed` compares the three deployed `pins.env` copies (`PhysicalAiAutoBase`, `PhysicalAiAutoIngest`,
  `PhysicalAiAutoSearch`) with the checkout's.
- A copy is stale only in a pin that its readers use (the files its stack ships with it; for `PhysicalAiAutoBase`,
  the launches and the desktop). "differs in pins it uses" names the stack to deploy (exit 1). "differs only in pins
  it does not use" needs no deploy.
- A change of comments only in `pins/` keeps a copy the same, and needs no deploy.
- A direct EC2 launch (`--orch ec2`, or no `PhysicalAiAutoOrchestration`), `pai launch alpasim-batch`,
  `pai pipeline library`, `pai search embed|query` and `pai launch caption` compare the deployed copy with the
  checkout. They stop on a stale copy ("the pins changed since PhysicalAiAutoBase was deployed", or the stack of
  their copy, with the pins), and only print a note for pins that no reader uses (such as the desktop's FlashDreams
  pins).
- `--allow-stale-scripts` turns that stop into a warning for one direct EC2 launch. Add it only when the owner asks
  for that launch.
- A Step Functions launch (`pai launch STAGE` with `PhysicalAiAutoOrchestration`, `pai pipeline run|improve`) checks
  only that `code/scripts/pins.env` exists, and runs with the deployed pins
  ([guide](../../../../docs/pinned-dependencies.md#deploying-after-a-change)).
- `pai pins status` shows the same rows in its Deployed part, next to the upstream and the recommended upgrades.

## The data-lake side of the cache

The guide's "Shared cache" and [docs/design/cache-fill.md](../../../../docs/design/cache-fill.md) D16 hold the
design. Each deploy and fill below is a plan: give the operator its `start it:` line.

- The caption image's tag is a key of its base (`PYTHON_312_SLIM`), its build args (`CAPTION_IMAGE_PINS` in
  `stacks/pins.py`) and its build files (`CAPTION_IMAGE_FILES`). A change of one of them gives another tag.
- A change of a build file alone does not show in `pai pins deployed`, and the caption plan refuses until the deploy.
  Plan `pai infra deploy PhysicalAiAutoIngest --region <data-lake region>`, then
  `pai cache fill --models cosmos_guardrail1_lists --fill image --src-region <data-lake region>`. Until that build
  ends, a caption job stores no caption.
- A move of `GUARDRAIL1_REV` also moves the key of the word lists, which the grants of the data-lake fill and of the
  caption readers name, and the caption image's tag. Deploy `PhysicalAiAutoIngest` and `PhysicalAiAutoLakeCacheFill`
  in the data-lake region, `PhysicalAiAutoHyperPod` in its GPU region with the HyperPod captions, and the stacks that
  `pai pins show GUARDRAIL1_REV` names.
- Then plan `pai cache fill --models cosmos_guardrail1,cosmos_guardrail1_lists --src-region <data-lake region>`. It
  fills both sides: the `cosmos_guardrail1` snapshot of the GPU cache, and the word lists and the caption image of
  the data lake.

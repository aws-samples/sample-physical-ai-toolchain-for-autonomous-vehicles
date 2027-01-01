# The data flywheel

## Why?

Most fleet recordings show routine driving that a model already handles well. It improves on the rare events in the long
tail: a car that cuts in at a merge, a construction zone, heavy snow. Teams that work on autonomous vehicles (AV) and
advanced driver-assistance systems (ADAS) lose too much time building and maintaining the infrastructure between the
tools that handle these events. This toolchain connects those tools for you, so your engineers can focus on data and
models:

- **Find (Stages 1–4):** check, anonymise, caption and index your drives or public datasets. Then search them in plain
  language with NVIDIA Cosmos.
- **Generate (Stages 5–6):** change the weather or the light with Cosmos, and rebuild real drives as 3D scenes with
  NVIDIA Omniverse NuRec.
- **Train and test (Stages 7–8):** train NVIDIA Alpamayo, and test it or your own driving model in closed loop with
  NVIDIA AlpaSim. The failures that you confirm feed the next round.

Start with one stage or deploy them all, and plug in your own tools and models. Coding agents can plan, orchestrate and
run the steps with the [skills](../.agents/skills) in this repository, while your engineers review the results and
approve each model.

## The loop

![The development loop of Stages 1–8](images/architecture-loop.png)

Stages 1–4 prepare the data. Stages 5–8 are the loop: each round starts where the driving model falls short. To run a
first round, see
[A first flywheel cycle on NVIDIA scenes](flywheel-ops.md#a-first-flywheel-cycle-on-nvidia-scenes).

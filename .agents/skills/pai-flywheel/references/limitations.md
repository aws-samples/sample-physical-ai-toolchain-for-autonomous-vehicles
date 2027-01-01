# Limitations of the Flywheel in this sample

Read this when the owner asks what the registry, a candidate, the benchmarks, the loops or the exports cannot do, or
when an approval's evidence looks older than the deploy. Organisation needs (separation of duties, more operators) are
items of [docs/organisation-rollout.md](../../../../docs/organisation-rollout.md).

- The registry is a sample registry for one operator: whoever runs the gate approves it. Separation of duties is an
  organisation rollout item. There is one registry, in the home GPU region; the live version and the evidence are
  those of `--region`.
- `approve` checks the evidence's verdict, library file and version. A batch counts for its harness candidate's
  version or, without one, for the live version. Thus a batch from before the last deploy also passes for the live
  version: name the batch that ran that version.
- A harness candidate takes pins only, and `HARNESS` runs on `alpasim` (EC2 only). A Policy candidate
  takes one driver plugin, its weights and its data (one object each).
- Benchmarks: a batch's run record holds the operator's checkout (its commit) as its harness, so batches of two
  commits are not comparable on a board. Compare one driver across them with `bench compare`. A retrieval run records
  no identity of `runs diff`: two runs of one index compare by their suite only.
- The improve loop does not close its cycle by itself: run `cycle close` after it. An export's manifest is JSON Lines.
- AlpaGym: the sample runs AlpaGym on its default NVIDIA scenes (`SCENE_IDS`). The plan refuses a scene of
  this pipeline's NuRec (`NUREC_RUN`): train on NVIDIA scenes. Evaluate the trained Policy on a
  library of scenes of your own. AlpaGym trains only the four-camera `alpamayo1_5`, so a library of mono scenes of
  your own (front-camera drivers only: `alpamayo1_5_1cam`, `alpamayo2_edge_1cam`, `vavam`) has no entry for it.
- The Outer loop runs evaluation and mining only, on the approved Policy's library; training stays the operator's. A
  refused start (no approved Policy with a PASS or GO batch of its library, more launches than
  `schedule_max_launches`) fails its Plan job: the machine's alarm reports it.
- Mining reads the split of a library batch only: an ordinary batch's scenes are not checked until the improve loop's
  `--scene-split`.
- Artefact versions: AlpaGym runs and driver plugins. No MLflow alias marks an approved Policy. A driver that the
  owner's trainer made from the policy export enters the Policy gate as a plugin candidate; the improve loop does not
  take it.

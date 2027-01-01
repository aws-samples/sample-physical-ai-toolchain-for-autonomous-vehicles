# Anonymisation models (once per deployment)

Read this file when you set up face and licence-plate blurring (`[stages.anonymise]`), or when an upload refuses
because the EgoBlur models are missing.

1. The operator goes to https://www.projectaria.com/tools/egoblur/, accepts the EgoBlur model licence and downloads
   the Gen 2 face and plate models into one folder. They rename them `face.jit` and `lp.jit`.
2. `pai data anonymise-stage --dir /abs/folder` (offline) checks each model. It uses the `face_sha256` / `lp_sha256`
   override under `[stages.anonymise]` in `pai.toml` when one is set, else the pin in `pins/pins.toml`. It fetches the
   two self-test images and prints the `pai.toml` line. If a model differs, it stops and prints the override lines.
3. The operator puts `enabled = true` under `[stages.anonymise]` (and any override) in the deployment's `pai.toml`.
4. `pai data anonymise-upload --dir /abs/folder` plans the four copies to `models/anonymise/egoblur-gen2/`.
5. Run `pai preflight` and `pai infra diff PhysicalAiAutoDataLake PhysicalAiAutoIngest`. Then run the plan
   `pai infra deploy PhysicalAiAutoDataLake PhysicalAiAutoIngest` and give the operator its `start it:` line (the
   `pai-setup-deploy` skill). After the deploy, run `pai smoke`.

Drives uploaded before the gate keep unblurred clips (`docs/components.md`, face and licence-plate anonymisation).

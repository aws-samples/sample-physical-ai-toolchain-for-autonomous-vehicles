# Regions, profile and .env

Read this when a command says `no region: pass --region`, runs in the wrong region or with the wrong profile, names
an ignored `.env` line, or when you want to set a variable for a launcher.

- `--region` (GPU region), `--src-region` (data-lake region, default `--region`) and `--profile` exist on every AWS
  command and go after the command: `pai status --region us-east-2`. Groups take no options.
- `pai infra synth|diff|deploy` take the data-lake region as `--region`; `[global] gpu_regions` names the GPU regions.
  With one region for both, there is no difference.
- Order: the flag, then the shell (`REGION`, `AWS_REGION`, `AWS_DEFAULT_REGION`; `SRC_REGION`; `AWS_PROFILE`), then
  `.env`, then the profile's region. No region is an error (`no region: pass --region`). An empty value
  (`AWS_PROFILE=` in the shell, `--profile ''`) counts as not set, so the `.env` profile still applies.
- `--profile <name>` uses another profile. To run without the `.env` profile (the default credential chain), use
  `DOTENV=/dev/null pai …` (it also drops the `.env` regions: give `--region`), or remove `AWS_PROFILE` from `.env`.
- `.env` in the repo root (git-ignored) may set only `AWS_PROFILE`, `AWS_REGION`, `AWS_DEFAULT_REGION`, `REGION` and
  `SRC_REGION`; other lines are named on stderr and ignored. `DOTENV=<path>` reads another file, `DOTENV=/dev/null`
  none. A region from the flag or the shell drops the `.env` region keys; its `SRC_REGION` stays.
- Commands on the data lake, such as search, caption, lineage and most of `pai data`, give their launcher the
  data-lake region. `--help` of a command says which one it uses.
- Only flags reach a launcher: an exported `CONFIRM`, `DRY_RUN`, `DRIVE`, `PRESET` … is dropped. `HF_TOKEN`, the
  `AWS_*` credentials and `MLFLOW_TRACKING_*` pass in the environment.
- `pai status --regions R,R` lists the regions that it names (default: `--region` and `--src-region`).

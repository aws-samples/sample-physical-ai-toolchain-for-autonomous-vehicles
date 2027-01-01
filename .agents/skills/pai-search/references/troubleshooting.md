# Troubleshooting pai search

Read this file when a `pai search` query, tags run, embed or eval fails, or a hit looks wrong. Read the "Read first"
column before you plan the fix. Each "plan" below: run the plan, then give the operator its `start it:` line.

| Symptom | Read first | Then |
|---|---|---|
| `no search embed has built the live index …` | `pai status` (is `PhysicalAiAutoSearch` there) | no embed yet, or none of these pins (a new embedding pin): plan `pai search embed` |
| `<clip> not indexed: run search embed` (example) | `pai search show <earlier RUN_ID>` | embed again, or pick an indexed clip |
| a hit `is not a data lake clip` (UI, `pai pipeline run --search-run`) | `pai search show <RUN_ID>` (the hit's `id`) | a vector of a deleted clip: plan `pai search embed` (it deletes such vectors) |
| `denied` (runtime) | the plan's path line | plan `pai infra deploy PhysicalAiAutoSearch PhysicalAiAutoSearchRuntime` (the runtime role's grant on the indexes) |
| `rejected` (runtime); a keyword or hybrid query fails (instance) | the time of the last `pai search embed` | the full-text fields still build for some minutes after the first embed of an index: search again in a few minutes |
| `index_missing`, `index … not found` | `pai status` | the index was made again (a new embedding pin gives a new index version): plan `pai search embed` |
| `PhysicalAiAutoSearch declares the live index …, these pins give …` (embed) | the `[index]` lines of `pai runs logs search/<RUN_ID>` | the deployed stack has other pins: plan `pai infra deploy PhysicalAiAutoSearch PhysicalAiAutoSearchRuntime`, then `pai search embed` |
| `declares no index of the label …` (`--index-version`, `--index`) | the plan's index line | add the label to `[stages.search] index_versions` in `pai.toml`, then plan `pai infra deploy PhysicalAiAutoSearch PhysicalAiAutoSearchRuntime` |
| `search eval`: `the search runtime is not deployed` | `pai status` | plan `pai infra deploy PhysicalAiAutoSearchRuntime` (after `pai cache fill --models cosmos_embed1_448p`) |
| `search eval`: `index … is not of the contract …` (`bad_request`) | the plan's `index:` line | `--index` names an index of another model: leave it out (the live index) or name a labelled one of the runtime's contract |
| `search embed` fails or waits | `pai pipeline show <RUN_ID>`, then the `[PHASE …]` lines of `pai runs logs search/<RUN_ID>` | a capacity wait goes on by itself (`GpuCapacityExhausted` at the end); the last phase names the failed step |
| `INCOMPLETE: no progress for <N> minutes` (embed) | the clip that the line names, in `pai runs logs search/<RUN_ID>` | the job hung and stopped itself; what it wrote stays: plan `pai search embed` again. If it stops at the same clip, that clip's file is the cause |
| `none of the <N> new clip(s) could be embedded` (embed) | the errors above that line in the log | an error of the model: its cause, then `pai search embed` again; an error of the clip file: the owner erases the drive or deletes the clip object |
| the runtime cannot load its model | `pai cache status` | plan `pai cache fill --models cosmos_embed1_448p` |
| wrong region, bucket not found | the plan's `region=` field | pass `--src-region <data-lake region>` |
| `search tags`: `no caption that counts in the first <N> <camera>.captions.json of …` | `pai data readiness <drive>` (the captions of its windows) | each file is a withheld record or holds no caption: plan `pai launch caption --drive <drive>` (`pai-launch`), then the tags |
| a clip of a withheld caption still shows its caption in a hit | the time of the last `pai search embed` | the index keeps the last sync: plan `pai search embed` |
| tagging fails or stops early | `aws logs describe-log-groups --log-group-name-prefix PhysicalAiAutoSearch-TagsFnLogs`, then `aws logs tail <name> --since 1h` | `--force-before`; failed events wait in the `TagsFailed` queue |
| a search instance stays up | `pai status` | it terminates itself (billing guard); `pai-inspect` |

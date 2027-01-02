# Keep the index current: tags, embed and sync

Read this file when you plan `pai search tags`, `pai search embed`, a `--sync` search or the fill of a labelled
index, or when you re-index after a deploy. Each command below is a plan: run it, then give the operator its
`start it:` line. Paths are relative to the repository root.

## Tags

- With the Bedrock writer (`[stages.search] tags`), an EventBridge rule gives each new `<camera>.captions.json` to
  the tag function. To tag a drive by hand or fill a backlog: `pai search tags --drive <drive>`. Its plan checks the
  tag function and the drive's captions files and calls nothing. Unchanged clips are skipped.
- `--force` tags every clip again. A forced run that ran out of time prints `force_before`: continue with
  `--force-before <that value>`.
- The plan stops when none of the first `TAGS_READS` caption files of the drive (`bin/search.sh`) holds a caption
  that counts. Then plan `pai launch caption --drive <drive>` (`pai-launch`) instead.
- The tag function sends Bedrock only a caption that counts. It counts the others as `skipped` and writes their tags
  files without the earlier tags.
- With the caption-job writer (`[stages.captions] tags`) there is no tag function:
  `pai launch caption --drive <drive> --tags-only` (`pai-launch`) writes the tags again from the stored captions, for
  the clips whose model pin, schema or extension changed (`--max-clips 0`: every window, not only the first ones);
  without `--tags-only` it also captions each clip without a stored caption of the pinned model and prompt (`--force`:
  every clip). Its plan's `tags:` line names the deployed writer, and `--tags-only` stops with another writer.
- Tags reach the index only at the next embed or `--sync` search (below).

## Embed

- `pai search embed` starts the `pai-auto-embed` state machine: one billed GPU Batch job, Spot then On-Demand.
- Its start prints `RUN_ID=<run-id>`, its folder `runs/stage=search/dt=<dt>/run_id=<RUN_ID>/` and, last,
  `next: pai runs watch search/<RUN_ID>`. Follow the run with that line (`pai-inspect`). `--wait` follows it in the
  operator's terminal instead.
- `--run-tag` is its label. It refuses to start while an embed runs; `--force` overrides.
- Each embed also deletes, from every index, the vectors of the clips that are not in the data lake.
- It embeds only the clips without a vector and writes them in groups. One run embeds all of them
  (hard limit `[stages.search] embed_timeout_hours`; it stops itself after `embed_stall_minutes` without progress).
  After a stopped run, plan `pai search embed` again: it embeds the rest. A higher limit is a `pai.toml` setting and a
  deploy of `PhysicalAiAutoSearch`.
- While it runs, `pai runs show search/<RUN_ID>` (`progress`, and one `embed:` line on stderr) and the `progress`
  lines of `pai runs watch` give the new clips done of all, the rate, the estimated end (UTC) and the skipped and
  refused clips, from the job's `progress.json`. After a stop they give the clips left.
- After a deploy that changes the embedding pins, the new index is empty until `pai search embed`.
- `--index-version <label>` fills a labelled index of the same contract. The label must be in
  `[stages.search] index_versions` of `pai.toml`, deployed with `PhysicalAiAutoSearch`; the plan refuses another label.

## Sync on the instance

- One `pai search query … --sync` on the search instance syncs the captions and tags into the index, as an embed
  does. `--sync` also selects the instance path. A query on the instance syncs first unless `--no-sync`.
- A sync embeds no clip: it counts a clip without a vector as `not_embedded` and skips it. A new clip needs
  `pai search embed`.
- The runtime only reads and never syncs.
- A sync takes a withheld record too: it removes that clip's caption and tags from the index.

## Re-index after a deploy

After a deploy of `PhysicalAiAutoSearch` that changes the tag schema or the rules version:

1. Tag again: `pai search tags --drive <drive>`, or `pai launch caption --drive <drive> --tags-only --max-clips 0` with
   `[stages.captions] tags` (after a deploy of `PhysicalAiAutoIngest` too). Both bill per model call.
2. Plan `pai search embed`, or, without a GPU, `pai search query "<text>" --mode keyword --sync` (a CPU instance; the
   sync writes only the changed vectors).

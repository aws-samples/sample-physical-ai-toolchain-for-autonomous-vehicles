# Add or extend the filters

Read this file when the owner asks to add a tag value, extend the tag schema, add a filter field or add a camera that
the Search form of `pai ui` offers. Paths are relative to the repository root.

Each change below except the tag extension is a code change of this repository (the `pai-develop` skill). Each needs
a deploy and a re-index ("Keep the index current" in SKILL.md, detail in [index-upkeep.md](index-upkeep.md)). Name
the values in this repository's words: never take values or wording from another project's taxonomy.

- **A deployment's own tag value or field, no code change:** a tag extension, the YAML file of
  `[stages.search] tags_extension` in `pai.toml` (a path relative to the checkout). Its format:
  `docs/search-tools.md`, the section on `pai search tags`. Limits: at most 8 `x_` fields, 16 values per `x_` field,
  64 new values and 16 KiB; each value and field has a one-line description of at most 120 characters. The synth
  checks it. Plan
  `pai infra deploy PhysicalAiAutoSearch PhysicalAiAutoSearchRuntime`, then tag again. With `[stages.captions] tags`
  the extension reaches the caption job with a deploy of `PhysicalAiAutoIngest`.
- No value or field of an extension may label the race, ethnicity, gender, age, health or another sensitive attribute
  of a person. The synth does not check the meaning: keep to this rule.
- The `x_` fields of the kinds `enum`, `multi` and `bool` filter like the base fields: for an extension field
  `x_site_zone`, `--filter 'x_site_zone=yard'`. A `text` field stays with the clip, but keyword search and `--filter`
  do not use it: the full-text fields are `caption` and `tag_description_one_line` only.
- A tag schema change (a tag extension, a schema version) changes the metadata only: the index keeps its name.
- **A tag value for every deployment:** add it to its field in `containers/search_tags/tag_schema_v2.json`, before
  `unknown` (an interaction kind into `relations.tag_interactions.kinds`; its actor is a value of `tag_road_users`).
  Add a rule to a new `prompt_v<N+1>.txt` when the name alone does not tell the meaning, raise `PROMPT_VERSION` in
  `tag_schema.py`, and change the file name in `stacks/ingest_stack.py` `CAPTION_TAG_FILES` and
  `containers/curation/run_caption.sh`. Values only add: never rename or remove one (an alias keeps an old name).
  The Search form of `pai ui` takes the new values from the schema by itself.
- **A new tag field** costs a metadata key of every vector: the base fields, the clip index's `CLIP_INDEX_KEYS` and a
  full extension fill the 50 keys of S3 Vectors, so prefer a value of a field that is there.
- **A setup field** (from the clip key, the window's listing or the drive record): `SETUP_FIELDS`, `META_FIELDS` or
  `KEY_FIELDS` and the value rule in `containers/search/clip_index.py` (`load_metadata` writes it, `parse_filter`
  checks it), `CLIP_INDEX_KEYS` in `tag_schema.py`, the largest-vector test in `tests/test_search_tools.py`, and a new
  read of the embed roles in `stacks/search_stack.py`.
- **A new NCore camera ID** comes with a dataset adapter's `cameras`: add it to `NCORE_CAMERAS`, the cameras that
  the Search form offers (a test compares them). A filter takes any camera name without it.
- Measured values (speeds, gaps, time to collision, harsh braking) never come from a caption: no tag value for them.
- The Search form of `pai ui` reads the tag schema and `setup_fields()` of `pipeline_cli/lib/search.py`.

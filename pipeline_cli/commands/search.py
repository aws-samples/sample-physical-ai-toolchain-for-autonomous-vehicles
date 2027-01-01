"""`search`: clip search, saved sets, tags, embeddings and retrieval evals, all in the data-lake region. The dry
runs of bin/search.sh and bin/lake_machine.py embed check the values."""

import sys

import click

from pipeline_cli.commands import launch as launch_cmd
from pipeline_cli.core import aws, kinds, mask, runner
from pipeline_cli.core.kinds import READ, RUN, command
from pipeline_cli.lib import launch as lib_launch
from pipeline_cli.lib import search as lib
from pipeline_cli.lib.reader import Reader

group = click.Group(
    "search",
    help="Search clips, show a search's results, save hits as a set, add tags and embeddings, "
    "and measure retrieval on an eval set. Every command "
    "runs in the data-lake region (--src-region, default --region).",
)
types_option = click.option(
    "--types", "TYPES", multiple=True, metavar="TYPE", help="Instance types to try, in order (repeat the flag)."
)
run_tag_option = click.option(
    "--run-tag",
    "RUN_TAG",
    help="The run's label: in its register record and its RunLabel cost-allocation tag; the RunId tag is the run ID.",
)
label_option = click.option(
    "--run-tag",
    "RUN_TAG",
    help="The search's label: in its register record, and on a "
    "search instance its RunLabel cost-allocation tag; the "
    "RunId tag is the run ID.",
)


@command(group, kind=RUN)
@click.argument("text", required=False)
@click.option(
    "--query-clip",
    "QUERY_CLIP",
    metavar="KEY",
    help="Search like this data-lake clip: "
    "clips/source=<s>/drive_id=<drive>/window=4s/clip=<NNNNNN>/<camera>.mp4 (instead of TEXT).",
)
@click.option(
    "--same-drive",
    "SAME_DRIVE",
    is_flag=True,
    help="With --query-clip: keep hits from the example's own drive (sends SAME_DRIVE=1).",
)
@click.option("-k", "--k", "K", metavar="N", help="Number of hits, 1-100 [default: 10].")
@click.option(
    "--mode",
    "MODE",
    type=click.Choice(("hybrid", "vector", "keyword", "filter")),
    help="[default: hybrid; vector with --query-clip; filter with only --filter or --camera, no TEXT]",
)
@click.option(
    "--filter",
    "FILTER",
    help="Tag and setup filter, e.g. 'tag_weather=rain|snow,tag_has_pedestrians=true' or "
    "'camera=camera_front_wide_120fov,rig=<rig>' (setup fields: camera, camera_set, source, vehicle, rig; rig=<rig> "
    "is any revision of the rig, rig=<rig>-r01 that revision).",
)
@click.option(
    "--camera",
    "cameras",
    multiple=True,
    metavar="CAMERA",
    help="Only hits of this camera: an NCore camera ID (camera_front_wide_120fov) or an own video's camera name; "
    "repeat the flag for any of several (adds camera=…|… to the filter).",
)
@click.option(
    "--index",
    "INDEX",
    metavar="NAME",
    help="A labelled index of the live index's contract, clips-cosmos-embed1-<contract>-LABEL (a label of "
    "[stages.search] index_versions) [default: the live index of the pinned model].",
)
@click.option(
    "--sync/--no-sync",
    "SYNC",
    default=None,
    help="Sync captions and tags into the index first, on a search instance (sends SYNC=1 / 0).",
)
@click.option(
    "--runtime/--no-runtime",
    "RUNTIME",
    default=None,
    help="Require the search runtime, or use a search instance (sends RUNTIME=1 / 0) [default: the runtime "
    "when deployed].",
)
@types_option
@label_option
def query(env, yes, text, cameras, **_):
    """Search clips by TEXT, like an example clip, or by a filter alone.

    bin/search.sh query: the search runtime when deployed, else a billed search instance. Prints
    RUN_ID=<id>, a ULID that `search show`, `search eval-set` and `pipeline run --search-run` take, then RUN_URI= of
    its folder, then the hits as `search show` prints them. Its result.json names the index that it searched and the
    filter's setup conditions. With only --filter or --camera (no TEXT, no --query-clip; mode filter) it lists the
    clips that match, with no ranking: the first K in clip key order, and the count of all matches. It needs no
    model, and it reads the metadata of the whole index."""
    opts = kinds.given()
    lib.check_request({"TEXT": text, "--query-clip": opts.get("QUERY_CLIP"), "--filter": opts.get("FILTER")})
    if cameras:  # each one camera name (with_cameras: BadKey otherwise)
        opts["FILTER"] = lib.with_cameras(opts.get("FILTER"), cameras)
    return runner.launch(["bin/search.sh", "query"], ({"QUERY": text} if text else {}) | opts, yes=yes, env=env.lake())


@command(group, kind=READ)
@click.argument("run_id")
@kinds.json_option
def show(env, run_id, as_json):
    """Show a search's saved result.

    result.json in the search's run folder in the data lake (runs/stage=search-query/dt=…/run_id=RUN_ID/); RUN_ID is
    the RUN_ID= line of `search query`. Per hit its rank, score, clip key, main tags and caption. A hit of a
    PhysicalAI-AV clip (an imported copy) gives its rank, score and clip key only, also with --json: `ui` shows its
    caption and tags. A hit of a drive of your recording whose verdict passed (NCore-ready) gets the nurec: plan of
    `data ncore` for the 20 s of the drive around it (its drive record, verdict and clips.json are read; text only)."""
    reader = Reader(aws.session(env))
    result = lib.read_result(reader, run_id)
    if as_json:
        kinds.print_json(lib.redact(result), masked=True)  # R-CONF: no caption or tag of a PhysicalAI-AV hit
        return
    try:
        lines = lib.format_result(result, lib.hit_scenes(reader, result))
    except (LookupError, TypeError, ValueError, AttributeError) as e:  # the search instance wrote it: not one
        raise click.ClickException(mask.one_line(f"{run_id}: result.json is not a search result ({e!r})")) from None
    click.echo(mask.for_terminal("\n".join(lines)))  # a machine that ran model code wrote it


@command(group, kind=RUN)
@click.option(
    "--drive",
    "DRIVE",
    metavar="DRIVE",
    required=True,
    help="The drive whose clip captions are tagged (its clips/source=…/drive_id=DRIVE/window=4s/).",
)
@click.option("--force", "FORCE", is_flag=True, help="Tag every clip again (sends FORCE=1).")
@click.option(
    "--force-before",
    "FORCE_BEFORE",
    metavar="TIME",
    help="Continue a forced tagging that ran out of time: the force_before it printed.",
)
def tags(env, yes, **_):
    """Tag a drive's clip captions with Bedrock.

    bin/search.sh tags ([stages.search] tags = true): the tag Lambda writes <camera>.tags.json beside each
    <camera>.captions.json of the drive's clips. A caption that the caption job's text check withheld gets no tags,
    and the plan stops when the first caption files of the drive hold no caption that counts. With [stages.captions]
    tags instead, the caption job writes the tags with Cosmos Reason and this Lambda is not deployed:
    `launch caption --drive DRIVE --tags-only` tags the drive again from its stored captions (its plan names the
    writer)."""
    return runner.launch(["bin/search.sh", "tags"], kinds.given(), yes=yes, env=env.lake())


@command(group, kind=RUN)
@click.option(
    "--wait/--no-wait",
    "WAIT",
    default=None,
    help="--wait follows the run to its end here. Without it the start returns, and its last line is the "
    "`runs watch` command (sends WAIT=1 / WAIT=0).",
)
@click.option("--force", "FORCE", is_flag=True, help="Start even when an embed run is still running (sends FORCE=1).")
@click.option(
    "--index-version",
    "INDEX_VERSION",
    metavar="LABEL",
    help="Fill the labelled index of the live index's contract, clips-cosmos-embed1-<contract>-LABEL, for "
    "`search eval --index`: a label of [stages.search] index_versions that PhysicalAiAutoSearch "
    "declares (sends INDEX_VERSION=LABEL).",
)
@run_tag_option
def embed(env, yes, **_):
    """Embed the data lake's clips into the search index.

    bin/lake_machine.py embed: the pai-auto-embed state machine of PhysicalAiAutoSearch runs Cosmos Embed (Embed1) as a
    billed GPU Batch job (Spot, then on-demand), into the S3 Vectors index. It embeds only the new and changed clips,
    until none is left ([stages.search] embed_timeout_hours is the hard limit; it stops after embed_stall_minutes
    without progress). A run after a stopped one embeds the rest. The live index is clips-cosmos-embed1-<contract>:
    its version is the digest of the pinned model, its revision and the preprocessing, so a new pin gets a new index
    (deploy PhysicalAiAutoSearch first) and an index never takes the vectors of another contract. Prints RUN_ID= and
    RUN_URI=, then `next: runs watch search/<run-id>`."""
    return launch_cmd.start(lib_launch.embed_request, kinds.given(), env=env, yes=yes)


@command(group, kind=RUN)
@click.argument("name")
@click.option(
    "--from",
    "sources",
    multiple=True,
    required=True,
    metavar="RUN_ID:RANKS",
    help="A search and the ranks of its hits to keep, e.g. 01h…:1,4,7 (repeat for each search).",
)
def save(env, yes, name, sources):
    """Save hits of one or more searches as a named set.

    bin/search_save.py: the set is a search of its own (a new RUN_ID in runs/stage=search-query/) whose result.json
    holds the named hits in that order, so `search show`, `pipeline run --search-run` and pai-fiftyone search-load on
    the desktop take it. It writes with your credentials: the register and status records and result.json. Prints
    RUN_ID=<id>."""
    return runner.launch(
        [sys.executable, "-I", "bin/search_save.py"], lib.set_request(name, sources), yes=yes, env=env.lake()
    )


@command(group, kind=RUN, name="eval-set")
@click.argument("name")
@click.option(
    "--relevant",
    "relevant",
    multiple=True,
    required=True,
    metavar="RUN_ID:RANKS",
    help="A search (text or example clip) and the ranks of its hits that are relevant to it, e.g. "
    "01h…:1,4 (repeat for each search).",
)
@click.option(
    "--not-relevant",
    "not_relevant",
    multiple=True,
    metavar="RUN_ID:RANKS",
    help="A search and the ranks of its hits that are not relevant (repeat for each search).",
)
def eval_set(env, yes, name, relevant, not_relevant):
    """Save your judgments of search hits as a retrieval eval set.

    bin/search_eval.py set: the next version of the eval set NAME in the data lake,
    datasets/retrieval-eval/dataset=NAME/version=v<NNN>/ (version.json, manifest.jsonl: one row per text query or
    example clip with its relevant and not-relevant clips, then COMPLETE). People judge the hits, so the set does not
    come from the model that it evaluates. It writes with your credentials. Prints DATASET=, DATASET_REF= (the
    version's reference retrieval-eval/NAME@v<NNN>#sha256:<manifest sha256>, which `search eval` takes) and the
    `search eval` plan line."""
    return runner.launch(
        [sys.executable, "-I", "bin/search_eval.py", "set"],
        lib.eval_set_request(name, relevant, not_relevant),
        yes=yes,
        env=env.lake(),
    )


@command(group, kind=RUN, name="eval")
@click.argument("eval_set", metavar="EVAL_SET")
@click.option(
    "--index",
    "INDEX",
    metavar="NAME",
    help="A labelled index of the live index's contract ([stages.search] index_versions, filled by "
    "`search embed --index-version`) [default: the search runtime's live index].",
)
@click.option("-k", "--k", "K", metavar="N", help="Hits per query that are scored, 1-100 [default: 10].")
@click.option("--run-tag", "RUN_TAG", help="The eval run's label, in its register record.")
def eval_(env, yes, eval_set, **_):
    """Measure how well an index finds the clips of an eval set.

    bin/search_eval.py run: each query of EVAL_SET (NAME@v<NNN>; the DATASET_REF= of `search eval-set`, which also
    refuses other manifest bytes; or NAME for its newest complete version that is not revoked) through the search
    runtime ([stages.search-runtime] enabled in pai.toml), the same search as `search query`: hybrid, vector and
    keyword text queries and example clips, with their filters. Then the retrieval metrics adapted from Cosmos
    Dataset Search's harness (NDCG@K over every relevant hit): Recall@1, Recall@K, Precision@K, F1@K, MRR and
    NDCG@K, in runs/stage=search-eval/ of the data lake. Prints the metrics, RUN_ID= and RUN_URI=;
    `flywheel bench show NAME@v<NNN>` compares the runs. On an eval with PhysicalAI-AV clips (an imported copy's too)
    it prints the counts only, and `ui` shows the metrics. The plan refuses an index that no finished `search embed`
    built (an empty index would score 0)."""
    return runner.launch(
        [sys.executable, "-I", "bin/search_eval.py", "run"],
        lib.eval_request(eval_set, kinds.given()),
        yes=yes,
        env=env.lake(),
    )


COMMANDS = (group,)

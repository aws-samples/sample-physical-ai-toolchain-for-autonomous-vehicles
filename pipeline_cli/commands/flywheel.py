"""`flywheel`: Flywheel Ops (lib/flywheel.py): the component registry and the owner's gates.

R-CONF (flywheel-ops D9): text from S3 goes through core.mask. A record holds no metric value. mine, review, library
new, generate, cycle, export and verdict print no metric value, gain, training row or event time. judge prints no
rate, interval or count by outcome, on any data. bench prints what lib.bench.redact() leaves of PhysicalAI-AV suites."""

from __future__ import annotations

import re
import shlex
import sys

import click

from pipeline_cli.core import aws, hints, kinds, mask, runner
from pipeline_cli.core.errors import BadKey
from pipeline_cli.core.kinds import READ, RUN, command
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import flywheel as lib
from pipeline_cli.lib import rollout_judge as rj
from pipeline_cli.lib import runs as lib_runs
from pipeline_cli.lib.reader import Reader

group = click.Group(
    "flywheel",
    help="Flywheel Ops: the registry of the components of your Spec and the human gate "
    "on their versions, harness candidates (version canaries) and their gate "
    "before a deploy, failure mining of AlpaSim runs and its review, Transfer "
    "variants of the kept failures, scenario "
    "library skeletons, cycle records, the training sets of each role, the "
    "held-out verdict of an improve loop, the rollout judge's agreement check with "
    "people, and benchmarks of subjects on fixed suites.",
)
registry = click.Group(
    "registry",
    help="The state of each component version (candidate, approved, rejected, retired, "
    "confounded) in registry/ of the artifacts bucket of the home GPU region (the "
    "first of [global] gpu_regions, else --region): list, show and check it; "
    "init, approve and reject write it with your credentials. The deployed "
    "pins.env and the evidence runs are those of --region.",
)
group.add_command(registry)
LAUNCHER = [sys.executable, "-I", lib.LAUNCHER]


def _echo(*lines: str) -> None:
    if lines:
        click.echo(mask.for_terminal("\n".join(lines)))


def _short(key: str | None) -> str:
    return key[:12] if key else "-"


@command(registry, kind=READ, name="list")
@kinds.json_option
def registry_list(env, as_json: bool) -> None:
    """Each component of the Spec: its live version (the deployed pins.env's), that version's state, and the number of
    its versions in each state."""
    d = lib.registry(Reader(aws.session(env)))
    if as_json:
        kinds.print_json(d, masked=True)
        return
    lines = [
        f"spec {d['spec']['name']} v{d['spec']['version']}  {d['spec']['path']}  (registry: {d['registry_region']})"
    ]
    for r in d["components"]:
        what = ",".join(r["pins"]) if r["pins"] else r["artefact"]
        counts = " ".join(f"{s}={n}" for s, n in r["versions"].items()) or "no records"
        live = f"live {_short(r['live'])} {r['state'] or '-'}" if r["live"] else (r["why"] or "live -")
        lines.append(f"{r['component']:<14} {r['role']:<13} {live:<32} {counts}  ({what})")
    lines += [f"invalid record: {k}" for k in d["invalid"]]
    if any(r["ok"] is False for r in d["components"]):
        lines.append("next: " + hints.cmd("flywheel registry check"))
    _echo(*lines)


@command(registry, kind=READ)
@click.argument("component")
@click.argument("version", required=False)
@kinds.json_option
def show(env, component: str, version: str | None, as_json: bool) -> None:
    """One component's versions, newest first (the live one marked), or one VERSION (its key) with every event: the
    state, when, the evidence runs and their verdict, graded_by (plugin: a driver plugin's version, whose code can
    change the metrics of its own run), the note, override or retry text."""
    d = lib.show(Reader(aws.session(env)), component, version)
    if as_json:
        kinds.print_json(d, masked=True)
        return
    if version is None:
        lines = [f"{d['component']} ({d['role']})  live {_short(d['live'])}"]
        for v in d["versions"]:
            ev = ", ".join(f"{e['run']} {e['verdict'] or '-'}" for e in v["evidence"]) or "-"
            lines.append(
                f"{'*' if v['live'] else ' '} {v['version']}  {v['state']:<10} {v['at'] or '-'}  {ev}"
                + (f"  graded_by: {v['graded_by']}" if v.get("graded_by") else "")
                + (f"  note: {v['note']}" if v["note"] else "")
            )
        if not d["versions"]:
            lines.append("no records: " + hints.cmd("flywheel registry init"))
        lines += [f"invalid record: {k}" for k in d["invalid"]]
        _echo(*lines)
        return
    rec = d["record"]
    lines = [
        f"{d['component']} {rec['version_key']}  {rec['state']}"
        + ("  (live)" if rec["version_key"] == d["live"] else ""),
        f"spec {rec['spec'].get('name')} v{rec['spec'].get('version')}  values {rec.get('values_ref')}",
    ]
    for e in rec["events"]:
        ev = ", ".join(f"{x.get('run')} {x.get('verdict') or '-'}" for x in e.get("evidence") or []) or "-"
        extra = "".join(f"  {k}: {e[k]}" for k in ("graded_by", "note", "override", "retry") if e.get(k))
        lines.append(f"  {e.get('at')}  {e.get('state'):<10} {ev}{extra}")
    if d.get("next"):
        lines.append(f"next: {d['next']}")
    _echo(*lines)


@command(registry, kind=READ)
@kinds.json_option
def check(env, as_json: bool) -> int:
    """Whether the live version of each component (the deployed pins.env's) is approved. Exit codes: 0 every live
    version is approved, 4 one is not (a deploy that skipped the gate, or no record yet)."""
    d = lib.live_check(Reader(aws.session(env)))
    if as_json:
        kinds.print_json(d, masked=True)
    else:
        _echo(
            *(
                f"{'ok ' if r['ok'] else '-  ' if r['ok'] is None else 'NOT'} {r['component']:<14} "
                f"{_short(r['live'])}  {r['state'] or '-'}  {r['why']}".rstrip()
                for r in d["rows"]
            ),
            d["line"],
        )
    return d["code"]


@command(registry, kind=RUN)
def init(env, yes: bool) -> int:
    """Record the deployed version of each pin component as approved ("baseline at init"), so that the first gate has
    a baseline.

    bin/flywheel.py init: one record per component that has none (If-None-Match); an artefact component is skipped.
    It writes with your credentials. The plan is its DRY_RUN=1: the reads, then each record it would write."""
    return runner.launch([*LAUNCHER, "init"], {}, yes=yes, env=env)


def _decision(verb: str, env, yes: bool, component: str, version: str, evidence: str, note, override, retry) -> int:
    req = lib.decision_request(component, version, evidence, note, override, retry)
    return runner.launch([*LAUNCHER, verb], req, yes=yes, env=env)


_evidence = click.option(
    "--evidence",
    required=True,
    metavar="STAGE/RUN_ID",
    help="The run that the decision rests on (an alpasim-batch: its gates' verdict).",
)
# R-CONF: words only, never a result value.
_NO_VALUE = " No result value of a suite on PhysicalAI-AV or NVIDIA scenes: registry show prints it as it is."
_note = click.option("--note", metavar="TEXT", help="Why (kept in the record)." + _NO_VALUE)
_retry = click.option(
    "--retry", metavar="TEXT", help="Why a rejected version is tried again (kept in the record)." + _NO_VALUE
)


@command(registry, kind=RUN)
@click.argument("component")
@click.argument("version")
@_evidence
@click.option(
    "--override",
    metavar="TEXT",
    help="Approve evidence that is not PASS or GO, or not a batch of the component's library and of this "
    "version; the reason is kept in the record." + _NO_VALUE,
)
@_note
@_retry
def approve(
    env,
    yes: bool,
    component: str,
    version: str,
    evidence: str,
    override: str | None,
    note: str | None,
    retry: str | None,
) -> int:
    """The human gate: approve one VERSION (its key; for an artefact component also the AlpaGym run that the evidence
    evaluated, the flywheel-candidate run of a driver plugin, or a run of an external_run component's stage) of
    COMPONENT.

    bin/flywheel.py approve: refuses, unless --override, evidence whose verdict is not PASS or GO, a batch that ran
    another version (its harness candidate's, else the deployed one; a batch from before a deploy that moved a pin
    ran other pins), for an artefact version given by its key
    evidence that did not evaluate its AlpaGym run and driver/ digest, or that did not run every value of a driver
    plugin's version (the driver and the sha256 of the wheel, weights, data and requirements file, in every launch of
    the candidate's label of a batch; the record keeps graded_by: plugin) and, for a component with a library, a batch of
    another library file, a gate of another version, a gate against a live version that is no longer deployed (gate
    it again) or a gate whose runs are not comparable; and a rejected version unless --retry. A batch of a train
    library (set: train) is never evidence, also with --override. A version without a
    record must be the deployed one (a version that is not deployed gets its record from `flywheel candidate
    create`). An approved version approved again adds its evidence (a batch that a later --baseline approved compares
    with). An approval of a version that is not live ends with the steps to land it: the pin change in pins/, then
    the deploy plan. An external run has no verdict of this repository: its approval needs --override, and a key whose
    run trained on since (other models in its run.json) is refused. It writes the record with your credentials
    (If-Match). The plan is its DRY_RUN=1: the transition
    and the evidence's verdict. Exit codes: 1 an AWS call failed or the record changed since the plan; 2 refused
    (nothing written)."""
    return _decision("approve", env, yes, component, version, evidence, note, override, retry)


@command(registry, kind=RUN)
@click.argument("component")
@click.argument("version")
@_evidence
@click.option(
    "--note",
    metavar="TEXT",
    required=True,
    help="Why (kept in the record, so the same attempt is not repeated)." + _NO_VALUE,
)
def reject(env, yes: bool, component: str, version: str, evidence: str, note: str) -> int:
    """The human gate: reject one VERSION of COMPONENT; the record keeps it with its evidence and note.

    bin/flywheel.py reject (If-Match). A later approval of a rejected version needs --retry. The plan is its
    DRY_RUN=1. Exit codes: 1 an AWS call failed or the record changed since the plan; 2 refused (nothing written)."""
    return _decision("reject", env, yes, component, version, evidence, note, None, None)


candidate = click.Group(
    "candidate",
    help="Candidates: a harness candidate is a version canary of one component, the "
    "values of its pins in your committed pins/, which alpasim and nurec runs with "
    "--harness take as their pin overrides next to the deployed version, so that a "
    "version is gated before its deploy. A Policy candidate is a trained driver "
    "plugin, which a scenario library runs as {driver, policy_candidate}. Runner "
    "script changes are no candidates: they need a deploy.",
)
group.add_command(candidate)


_S3_URI = "s3://<artifacts-bucket>/models/alpasim/<plugin>/…"


@command(candidate, kind=RUN)
@click.argument("component")
@click.option("--note", metavar="TEXT", help="Why (kept in candidate.json and the record)." + _NO_VALUE)
@_retry
@click.option(
    "--allow-multiple",
    is_flag=True,
    help="Take pins/ that also change another component of the Spec: the "
    "version is recorded confounded (its landing deploy moves both), "
    "never attributed to one component and never approved.",
)
@click.option("--driver-plugin", metavar="S3_URI", help=f"A driver_plugin component: the wheel ({_S3_URI}.whl).")
@click.option("--driver-plugin-sha256", metavar="HEX", help="The sha256sum of the wheel.")
@click.option("--driver", metavar="NAME", help="The driver config name that the wheel ships (driver/<NAME>.yaml).")
@click.option("--driver-weights", metavar="S3_URI", help=f"The weights: one object ({_S3_URI}).")
@click.option("--driver-weights-sha256", metavar="HEX", help="The sha256sum of the weights.")
@click.option("--driver-data", metavar="S3_URI", help=f"Optional: the plugin's data, one object ({_S3_URI}).")
@click.option("--driver-data-sha256", metavar="HEX", help="The sha256sum of the data.")
@click.option(
    "--driver-plugin-requirements-sha256",
    metavar="HEX",
    help="The sha256sum of <wheel stem>.requirements.txt next to the wheel (required when it is there).",
)
@click.option(
    "--types",
    multiple=True,
    metavar="TYPE",
    help="An instance type for the candidate's AlpaSim launches, in order (repeat; a type that launch alpasim --types "
    "takes). Kept in candidate.json, not in the version key. Default: the types of a plugin.",
)
@click.option(
    "--trained-on",
    metavar="DATASET_REF",
    help="The Policy export that the plugin trained on: policy-failures/<name>@v<NNN>#sha256:<hex> "
    "(the DATASET_REF= line of flywheel export policy). Its COMPLETE must be older than the wheel and the weights.",
)
def create(
    env,
    yes: bool,
    component: str,
    note: str | None,
    retry: str | None,
    allow_multiple: bool,
    driver_plugin: str | None,
    driver_plugin_sha256: str | None,
    driver: str | None,
    driver_weights: str | None,
    driver_weights_sha256: str | None,
    driver_data: str | None,
    driver_data_sha256: str | None,
    driver_plugin_requirements_sha256: str | None,
    types: tuple[str, ...],
    trained_on: str | None,
) -> int:
    """Make a candidate of COMPONENT in the home GPU region: a harness candidate of a pin component from the committed
    pins/ of this checkout, or a trained driver plugin of a component with artefact: driver_plugin (--driver-plugin
    and the options after it).

    bin/flywheel.py candidate refuses, for pins, uncommitted or untracked changes under pins/, a pin that no run can
    override (stacks/sfn_runner/stages.py HARNESS_PINS holds AlpaSim's commit and patches only), pins that equal the
    deployed ones, an AlpaSim patch file that is not deployed, and a change of another component without
    --allow-multiple. The plan (DRY_RUN=1) prints each pin's deployed and new value and the registry record it writes.
    For a driver plugin it checks the values with the runner's rules (one weights object, and the data as one object,
    each with its sha256), each object's S3 SHA256 checksum against its pin, the wheel's sha256 and contents with its
    driver/<NAME>.yaml of --driver (it downloads the wheel to a temporary folder and runs no code of it), --types
    as launch alpasim --types checks them and --trained-on, an export of `flywheel export policy` with its criteria.json,
    whose COMPLETE must be older than the wheel and the weights (S3 LastModified: the criteria existed before the
    trained files; that the trainer read no row before the export is your word); the plan makes every read and writes
    nothing.
    --yes allocates a flywheel-candidate run, saves its candidate.json (the values) and records the version as
    candidate (or confounded), with your credentials. Nothing deployed changes. Exit codes: 1 an AWS call failed or the
    record changed meanwhile; 2 refused (nothing written)."""
    plugin = {
        "DRIVER_PLUGIN": driver_plugin,
        "DRIVER_PLUGIN_SHA256": driver_plugin_sha256,
        "DRIVER": driver,
        "DRIVER_WEIGHTS": driver_weights,
        "DRIVER_WEIGHTS_SHA256": driver_weights_sha256,
        "DRIVER_DATA": driver_data,
        "DRIVER_DATA_SHA256": driver_data_sha256,
        "DRIVER_PLUGIN_REQUIREMENTS_SHA256": driver_plugin_requirements_sha256,
        "TYPES": " ".join(types),
        "TRAINED_ON": trained_on,
    }
    req = lib.candidate_request(component, note, retry, allow_multiple, plugin)
    return runner.launch([*LAUNCHER, "candidate"], req, yes=yes, env=env)


_cpu_decode = click.option(
    "--cpu-decode",
    "cpu_decode",
    is_flag=True,
    help="The built-in Alpamayo drivers decode the camera images on the CPU in every launch (AlpaSim's configs "
    "decode on the GPU): recommended with several rollouts per scene. Sends CPU_DECODE=1.",
)


@command(group, kind=RUN)
@click.argument("component")
@click.option(
    "--candidate",
    "cand",
    required=True,
    metavar="RUN",
    help="The flywheel-candidate run of COMPONENT (candidate create's RUN_ID=, or flywheel-candidate/<run-id>).",
)
@click.option(
    "--report",
    type=kinds.AbsPath(exists=True, file_okay=False),
    metavar="DIR",
    help="A gate's local folder (build/flywheel-gate/<run-id>/): gate its two batches again under the Spec's "
    "library file as it is now (a changed gate_policy), from local files only. Takes no --yes.",
)
@_cpu_decode
def gate(env, yes: bool, component: str, cand: str, report: str | None, cpu_decode: bool) -> int:
    """The harness gate: COMPONENT's candidate against its approved live version, on the component's scenario library,
    before any deploy.

    bin/flywheel.py gate: the baseline is reused when an approval of the live version names a PASS or GO batch of this
    library file and metric contract as its evidence whose launches ran the deployed scripts and pins (no deploy
    since) with the same image decode (--cpu-decode or not), else it is a new batch on the deployed version; then the
    candidate batch with HARNESS=<candidate> and the library's gate_policy against the baseline (scripts/alpasim_batch.py,
    from your computer). Run it from a checkout whose pins/ are the deployed ones: the candidate's values come from its
    record. The plan (DRY_RUN=1) checks the candidate, its record and the approved live version, and prints the batch
    plan and the pairs per metric. --yes runs the batches (each launch bills its GPU; a new AlpaSim commit builds its
    image on the first launch) and writes gate.json of a flywheel-gate run: both batch IDs, the verdict, each metric's
    state, pairs, scenarios (indicative under 10, or an event rate under 30 pairs: the verdict does not change) and
    flips, both batches' warm-ups on the logged path (a WARNING when they differ or a launch's wizard-config.yaml has
    none), the drivers of each batch that ran as plugins (graded_by, a Graded by plugin line: plugin code could change
    their metrics), and the runs diff of one baseline and one candidate launch; no metric value (pai ui
    shows them). It never approves: it prints the owner's approve or reject plan. It warns while an improve loop or a
    Transfer pipeline runs. A component whose pins are not AlpaSim's (a reconstructor) is refused. Exit codes: 0 GO, 3
    NO-GO, 6 INCONCLUSIVE, 1 a batch or an AWS call failed, 2 refused."""
    req, notes = lib.gate_request(None if report else Reader(aws.session(env)), component, cand, report)
    for n in notes:
        click.echo(mask.for_terminal(n), err=True)
    if report:
        if yes or cpu_decode:
            raise click.ClickException(f"--report starts nothing: drop {'--yes' if yes else '--cpu-decode'}")
        return runner.run([*LAUNCHER, "gate"], req, env)
    if cpu_decode:
        req = {**req, "CPU_DECODE": "1"}  # scripts/alpasim_batch.py passes it to each launch of both batches
    return runner.launch([*LAUNCHER, "gate"], req, yes=yes, env=env)


@command(group, kind=RUN)
@click.argument("ref", metavar="REF")
@click.option(
    "--rules",
    type=kinds.AbsPath(exists=True, dir_okay=False),
    help="A rules file (mine_rules: version 2, defaults, failed_rollouts, left_logged_path, metrics: <metric>: "
    "{worse_than: N} or {skip: true}, fell_behind: {progress_rel_below: N}, all_of: named groups of "
    "2 to 8 limits that trigger only together; scripts/flywheel/mine.example.yaml) instead of the "
    "default rules.",
)
def mine(env, yes: bool, ref: str, rules: str | None) -> int:
    """Mine the failures of an AlpaSim run: REF is an alpasim-batch run (its runs.json) or an alpasim run of one scene
    (its results-summary.json), as STAGE/RUN_ID.

    The default rules trigger on the ego's own events above 0: collision_at_fault (a front or side contact),
    left_corridor_laterally, offroad and wrong_lane (these two on a scene with a map), safety_monitor_triggered, a
    failed rollout, and left_logged_path: the miner counts a rollout that left the logged path (4 m) as a failure; the
    review starts at the first event that the video shows after that point, else at that point. A collision metric
    counts only on a rollout with another road user in its scored window. The other contacts are context, not
    a trigger: a rollout whose one contact is at the rear (rear_only) is no failure by default, and on it a progress
    or obstacle-distance rule of a rules file is context too. An all_of group of a rules file triggers only when
    every one of its limits breaks, and the failure names the group. One entry per scene: its failures (scenario,
    driver, repeat, rollout, launch and its videos/, the rollout's own video folder and, from the GPU host's
    rollout-facts.json, the time of each triggering event: at_s after the handover, video_s in the video), its NuRec
    sources and drives, and whether it may train.
    A scene without a map, or none of whose rollouts had another road user, cannot fire the rules that need them:
    these rules are not evaluable there (not_evaluable, with NO_MAP or NO_ACTORS), so the scene is not free of such
    failures. A scene in the validation or gold set of the batch's split (or whose NuRec source is) is held out: never
    a training candidate. Without a split the scenes are not checked here (the improve loop's --scene-split checks
    them).

    bin/flywheel.py mine: the plan (DRY_RUN=1) prints the triggers and the failure set (scene IDs, metric names and
    counts, never a metric value or an event time) with the rules that a scene cannot fire (<scene>  not evaluable:
    <rules> (NO_MAP); <rules> (NO_ACTORS)), --yes saves it as failures.json of a flywheel-mine run in the artifacts
    bucket (the values stay there: pai ui shows them), with your credentials. Exit codes: 1 an AWS call failed; 2
    refused (nothing written)."""
    return runner.launch([*LAUNCHER, "mine"], lib.mine_request(ref, rules), yes=yes, env=env)


@command(group, kind=RUN)
@click.argument("mine_run", metavar="MINE_RUN")
@click.option(
    "--drop",
    "drops",
    multiple=True,
    metavar="SCENE:REASON",
    help="A scene that does not go to training, with its reason: "
    + ", ".join(lib.MINING.REASONS)
    + " (other needs --note). Repeat for each scene.",
)
@click.option(
    "--keep",
    "keeps",
    multiple=True,
    metavar="SCENE",
    help="A training candidate that goes to training. Repeat for each scene.",
)
@click.option(
    "--note",
    metavar="TEXT",
    help="Why (kept in review.json); needed for the reason other. No result value "
    "of a suite on PhysicalAI-AV or NVIDIA scenes.",
)
@click.option(
    "--labels",
    "labels_file",
    type=kinds.AbsPath(exists=True, dir_okay=False),
    metavar="FILE",
    help="A label for each failure's rollout, one JSON object per line: {launch: alpasim/<run-id>, rollout: <index>} "
    "as failures.json names the failure, outcome (pass, fail, cannot-tell), for a fail its mode and a fault of ego "
    "or unclear (the rollout judge's lists), video_s (the event's second in the rollout's video), note, and trigger "
    "(on a rollout labelled pass or of a dropped scene: the rule that fired wrongly). On NVIDIA or PhysicalAI-AV "
    "scenes, keep the file on the desktop.",
)
def review(env, yes: bool, mine_run: str, drops: tuple, keeps: tuple, note: str | None, labels_file: str | None) -> int:
    """The human gate of the Inner loop: keep or drop each scene of a mine run's failure set (MINE_RUN, a
    flywheel-mine run), and label its rollouts.

    A scene is named as mine printed it. A held-out scene is never kept; a training candidate without a decision is
    undecided and blocks training. A label of one rollout says whether it is a real failure, its mode, fault and
    event time: generate takes the event time as the failure's window (a progress rule such as fell_behind has
    none), generate and the policy export leave out a rollout labelled pass, and the cycle record carries the labels.
    A rollout without a label keeps its scene's decision. The decisions and the labels are the owner's: an agent
    never writes them. A review names all its decisions and labels: a later review of the same mine run is a run of
    its own. bin/flywheel.py review: the plan (DRY_RUN=1) prints kept, dropped and undecided and counts of the
    labels, and refuses with its line number a label of an unknown rollout, a value without an outcome or outside the
    lists, or a time after the video (when the mine run recorded the video's length, from events v2 facts); --yes
    saves review.json of a flywheel-review run with your credentials. Exit codes: 1 an AWS call failed; 2 refused
    (nothing written)."""
    req = lib.review_request(mine_run, drops, keeps, note, labels_file)
    return runner.launch([*LAUNCHER, "review"], req, yes=yes, env=env)


@command(group, kind=RUN)
@click.option(
    "--review",
    "review_run",
    required=True,
    metavar="REVIEW_RUN",
    help="The flywheel-review run whose kept scenes give the variants (review's RUN_ID=, or flywheel-review/<run-id>).",
)
@click.option(
    "--preset",
    "presets",
    required=True,
    metavar="P[,P]",
    help="The Transfer presets of every job (launch presets transfer lists them).",
)
@click.option(
    "--seconds",
    type=click.IntRange(1, 20),
    metavar="S",
    help="The window of each job in whole seconds, with the event in its middle [default: 10, the "
    "runner's]. A longer window puts more near events into one job.",
)
def generate(env, yes: bool, review_run: str, presets: str, seconds: int | None) -> int:
    """Variants of a reviewed failure set: one Cosmos (Transfer 2.5) job per window of a kept failure, on its scene's
    NCore source.

    Each failure of a kept scene with an event time (mine's, from the GPU host's rollout facts) gives the window of
    --seconds around its first event, in the scene's source: the NuRec dataset of a NuRec scene of this pipeline
    (nurec:<run-id>; NCORE_S3, with --ncore-out on operator data only, so the variant becomes an NCore sequence; a
    PhysicalAI-AV copy's variants stay in runs/) or its clip input, an NVIDIA scene's clip (CLIP_ID; this assumes that
    clipgt-<uuid> is that clip on the same clock, docs/design/safety-evidence.md "Limits", so the plan says to check the
    window). A
    PhysicalAI-AV clip or copy is 20 s long. A failure
    whose event is in the middle half of a job's window of its scene shares that job. KEEP_CLASSES (the quality gate's kept-object check, so a variant that lost the failure's object does
    not count) come from the window's clip tags (tag_critical_objects, tag_has_pedestrians, tag_has_cyclists), else
    from the scene's tracks that its NuRec run counted; without either the job runs without the check. A kept scene
    without an NCore source or an event time is left out with the reason. More than 16 jobs is refused.

    bin/flywheel.py generate: the plan (DRY_RUN=1) prints each job (scene, source, window, failures, classes) and
    runs each job's own dry run (launch transfer on Step Functions:
    PhysicalAiAutoOrchestration). --yes allocates a flywheel-generate run, starts each job (each bills its GPU; the
    label flywheel-generate:<run-id>) and saves generate.json with each job's Transfer run, with your credentials. A
    start that fails stops the rest. Then name the run in cycle close: its Transfer runs are the cycle's generation.
    Exit codes: 1 an AWS call or a start failed; 2 refused (nothing written or started)."""
    return runner.launch([*LAUNCHER, "generate"], lib.generate_request(review_run, presets, seconds), yes=yes, env=env)


library = click.Group("library", help="Scenario libraries from Flywheel results.")
group.add_command(library)


@command(library, kind=READ)
@click.option("--mine-run", metavar="RUN", help="A flywheel-mine run: the scenes of its failure set.")
@click.option(
    "--search-run",
    metavar="RUN_ID",
    help="A search (pai search show): the scenes that the split lists for the drive of each hit.",
)
@click.option(
    "--split",
    required=True,
    type=kinds.AbsPath(exists=True, dir_okay=False),
    help="The drive,set,scene CSV that seals the library's scenes (alpasim_library.load_split).",
)
@click.option("--name", help="The library's name ([a-z][a-z0-9_-]{0,63}; default from the source run).")
def new(env, mine_run: str | None, search_run: str | None, split: str, name: str | None) -> None:
    """Print the YAML skeleton of a scenario library to stdout (redirect it into a file next to the split).

    One scenario per scene of one held-out set of the split (validation or gold: the set of the first scene): from
    --mine-run its failure scenes, with the uuid of each NVIDIA scene that loaded, their ODD tags, drivers and the
    event metrics as placeholder gates; from --search-run the split's scenes of each hit's drive (nurec:<run-id> or
    clipgt-…), with the ODD tags of the hit's tags.json. Scenes that AlpaSim does not run, or of another set, are
    left out with a note on stderr (in the error when no scene is left). Then plan it: launch alpasim-batch <file>."""
    d = lib.library_new(Reader(aws.session(env)), split=split, mine_run=mine_run, search_run=search_run, name=name)
    click.echo(mask.for_terminal(d["yaml"]), nl=False)
    for n in d["notes"]:
        click.echo(mask.for_terminal(f"note: {n}"), err=True)
    click.echo(
        "next: save it next to the split, then " + hints.cmd(["launch", "alpasim-batch"], "<file>.yaml"), err=True
    )


cycle = click.Group(
    "cycle",
    help="Cycle records: the runs of one loop iteration, from the failure set or the search "
    "to the verdict, in runs/stage=flywheel-cycle/ of the artifacts bucket of --region.",
)
group.add_command(cycle)


@command(cycle, kind=RUN)
@click.argument("items", nargs=-1, required=True, metavar="EXECUTION|REF...")
@click.option(
    "--outer",
    is_flag=True,
    help="The cycle of a scheduled Outer loop run whose Conclude job did not write it (loop outer): name its "
    "batch and its mine run. The batch is then the evaluation and the source of the failures.",
)
def close(env, yes: bool, items: tuple, outer: bool) -> int:
    """Record one cycle: the runs of one loop iteration, each as STAGE/RUN_ID (alpasim-batch, alpasim, alpagym,
    transfer, flywheel-mine, flywheel-review, flywheel-generate, search-query, nurec, improve), and at most one
    EXECUTION (a pipeline's name or ARN: its child runs, and the search of an improve loop's --search-run; of an ended
    execution, the runs that never started are left out, with a note on stderr).

    It adds the runs that these name: a review's mine run, a mine run's batch, a generate run's Transfer runs (the
    generation: each sample names the generate run), and the baseline of a named batch with a
    relative gate (that batch is the evaluation; its gate.json gives the gain and the verdict, NO-GO when the library's
    absolute gates are not PASS). Without such a batch, an improve loop's verdict run (improve/<run-id>, a child of
    its execution) gives them: its criteria with heldout.json's rows in place of the held-out ones, PASS as GO, FAIL as
    NO-GO, PENDING as no verdict yet (run `pai flywheel verdict`, then close again). The batch that the failures were
    mined from is not the evaluation (but with --outer, the scheduled Outer loop's cycle: the batch that it ran is
    both), and in a cycle with a training run an AlpaSim run of no trained weights (an improve loop's base run) is a
    baseline. What changed is `runs diff` of the evaluation batch against its baseline (on stderr). cycle.json holds
    the baseline, the selection (the failure set, the review, the search hits), each generated sample with its
    recorded conditions, the training run, the evaluation batches and their verdict, the gain per metric (or per
    criterion) and the judgments (the review); the register record names its runs and every drive in it, so pai data
    erase takes it with a drive. bin/flywheel.py
    cycle: the plan (DRY_RUN=1) prints run IDs, states and counts, never a gain; --yes saves cycle.json of a
    flywheel-cycle run with your credentials. Exit codes: 1 an AWS call failed; 2 refused (nothing written)."""
    req, notes = lib.cycle_request(Reader(aws.session(env)), items, outer)
    for n in notes:
        click.echo(mask.for_terminal(n), err=True)
    # The plan prints words from run.json files that third-party code writes.
    return runner.launch([*LAUNCHER, "cycle"], req, yes=yes, env=env, show=mask.for_terminal)


_since = click.option("--since", metavar="YYYY-MM-DD", help="Only the cycles of runs from this date (UTC) on.")


@command(cycle, kind=READ, name="list")
@_since
@kinds.json_option
def cycle_list(env, since: str | None, as_json: bool) -> None:
    """The cycle records, newest first: each with its loop, its verdict word and the steps that it ran and passed, and
    the funnel over them (mined, selected, generated, trained, improved: how many cycles ran each step and how many
    passed it). Run IDs, states and counts only: the gains are in cycle.json and pai ui."""
    d = lib.cycles(Reader(aws.session(env)), since)
    if as_json:
        kinds.print_json(d, masked=True)
        return
    marks = {True: "+", False: "x", None: "-"}
    lines = [
        f"{r['cycle']}  {r['loop']:<5}  {r['verdict'] or '-':<12}  "
        + " ".join(f"{s} {marks[r['stages'][s]]}" for s in lib.CY.FUNNEL)
        + f"  ({r['runs']} runs, changed {r['changed']})"
        for r in d["cycles"]
    ]
    if not d["cycles"]:
        lines.append("no cycle records: " + hints.cmd(["flywheel", "cycle", "close"], "EXECUTION|REF..."))
    else:
        lines.append(
            "funnel: "
            + ", ".join(f"{s} {v['passed']} of {v['ran']}" for s, v in d["funnel"].items())
            + f" ({len(d['cycles'])} cycles; + passed, x failed, - not run)"
        )
    lines += [f"invalid record: {k}" for k in d["invalid"]]
    if d["truncated"]:
        lines.append(f"only the newest {lib.CYCLES_MAX}: give --since")
    _echo(*lines)


ALLOW_UNREDACTED = "--allow-unredacted"


def _unredacted(text: str) -> str | None:
    """The start's flag that bin/flywheel.py's WARNING line for an unredacted policy version names, else None."""
    return (
        ALLOW_UNREDACTED
        if text.startswith("WARNING: ") and text.endswith(f": its start needs {ALLOW_UNREDACTED}")
        else None
    )


@command(group, kind=RUN)
@click.argument("role", type=click.Choice(sorted(lib.layout.FLYWHEEL_EXPORTS)))
@click.option("--since", metavar="YYYY-MM-DD", help="The cycles of runs from this date (UTC) on (not for policy).")
@click.option("--name", metavar="NAME", help=f"The dataset's name (default {lib.EXPORT_NAME}).")
@click.option("--review", metavar="REVIEW_RUN", help="policy: the complete review whose kept failures to export.")
@click.option(
    "--criteria",
    type=kinds.AbsPath(exists=True, dir_okay=False),
    help="policy: the verdict's criteria (criteria.example.yaml), sealed in the export with the held-out library.",
)
@click.option(
    "--eval-library",
    "library",
    type=kinds.AbsPath(exists=True, dir_okay=False),
    help="policy: the held-out scenario library of the criteria (a split with a validation or gold set), sealed in "
    "the export with the criteria.",
)
@click.option(
    ALLOW_UNREDACTED,
    is_flag=True,
    help="policy: accept a version of class unredacted. It gives the frames of your drives, which can show faces and "
    "number plates, to a trainer that can run outside the account. Without it the plan warns and adds it to its "
    "start line, and a start refuses before any write. Sends ALLOW_UNREDACTED=1, to the plan as well.",
)
def export(
    env,
    yes: bool,
    role: str,
    since: str | None,
    name: str | None,
    review: str | None,
    criteria: str | None,
    library: str | None,
    allow_unredacted: bool,
) -> int:
    """A training set of one ROLE: a dataset version datasets/<kind>/dataset=NAME/version=v<NNN>/ of the artifacts
    bucket. From the cycle records of --region since a date: selector (selector-pairs, a search's query, each hit and
    the sign of the cycle's verdict), generator (generator-prefs, each sample's conditions and verdict with the cycle's
    gain), verifier (verifier-labels, each reviewed scene with the rules' output and the human's keep or drop). From a
    complete review: policy (policy-failures, each kept failure of a NuRec scene of your data with the steps of its
    rollout, which its launch kept with --keep-steps: the frames the driver saw, its ego poses, route and plans, the
    recorded path and the cameras), with the criteria and the held-out library sealed in it for a trainer of your own
    (docs/design/byo-models.md).

    Each row of manifest.jsonl has drive_ids, clip_ids, sources, pii and split, so the erase of a drive and the split
    rules reach it. bin/flywheel.py export: the plan (DRY_RUN=1) prints the rows, the next version and the PII classes,
    never a row; --yes writes version.json (If-None-Match), manifest.jsonl (policy: and criteria.json), then COMPLETE
    last, with your credentials, and prints DATASET= and DATASET_REF=, the version's reference
    <kind>/NAME@v<NNN>#sha256:<manifest sha256>. A policy version of class unredacted is a WARNING line of the plan,
    and the start line then carries --allow-unredacted. Exit codes: 1 an AWS call failed or another export took the
    version; 2 refused (nothing written)."""
    req = lib.export_request(role, since, name, review, criteria, library, allow_unredacted)
    return runner.launch([*LAUNCHER, "export"], req, yes=yes, env=env, plan_adds=_unredacted)


@command(group, kind=RUN)
@click.argument("execution", metavar="EXECUTION")
@click.option(
    "--eval-library",
    "library",
    required=True,
    type=kinds.AbsPath(exists=True, dir_okay=False),
    help="The held-out scenario library that the loop's criteria declared (the same file: its sha256, split "
    "and seal are in criteria.json).",
)
@_cpu_decode
def verdict(env, yes: bool, execution: str, library: str, cpu_decode: bool) -> int:
    """The held-out part of an improve loop's verdict: the criteria of scope heldout of EXECUTION (an improve loop's
    name or ARN, started with --criteria and --eval-library) on the held-out library, from your computer.

    bin/flywheel.py verdict refuses another library file or split than criteria.json declares, a loop without such
    criteria, one whose verdict.json is not written yet, and a heldout.json that is there already. It runs one
    alpasim-batch of the library (scripts/alpasim_batch.py, its own run ID and folder) with two drivers: the loop's
    baseline driver and the loop's AlpaGym weights; then it writes heldout.json (each heldout criterion's target,
    measured value, N and PASS or FAIL) next to verdict.json with If-None-Match, with your credentials. It prints the
    batch's launches and the path of its summary.md (--no-values), then the states, N and counts, never a measured
    value (pai ui shows them). The plan (DRY_RUN=1) checks all that and prints the batch's plan (no AWS write). Exit
    codes: 1 the batch or an AWS call failed; 2 refused (nothing written)."""
    req = lib.verdict_request(Reader(aws.session(env)), execution, library)
    if cpu_decode:
        req = {**req, "CPU_DECODE": "1"}
    return runner.launch([*LAUNCHER, "verdict"], req, yes=yes, env=env)


judge = click.Group(
    "judge",
    help="The rollout judge's agreement check with people: a sealed sample of an AlpaSim "
    "batch's rollouts, the owner's labels of them (without the judge's answer), and the "
    "agreement of a judge "
    "run with those labels on the sample's holdout. The judge stays advisory in this "
    "sample: a PASS is evidence only, and a gate on it is an organisation step "
    "(docs/organisation-rollout.md). Nothing here is billed.",
)
group.add_command(judge)


@command(judge, kind=RUN, name="sample")
@click.argument("batch", metavar="BATCH")
@click.option(
    "--n",
    "n",
    type=int,
    default=120,
    show_default=True,
    help=f"The rollouts to draw (1 to {rj.JC.N_MAX}: the most that one judge run judges).",
)
@click.option("--seed", type=int, required=True, help="The seed of the draw and of the dev and holdout split.")
@click.option(
    "--name",
    required=True,
    metavar="NAME",
    help="The verifier-labels dataset of the labels ([a-z0-9][a-z0-9_.-]{0,63}).",
)
def judge_sample(env, yes: bool, batch: str, n: int, seed: int, name: str) -> int:
    """Draw and seal the sample of the agreement check: N rollouts of BATCH (an alpasim-batch run, or an alpasim run
    of one scene), like the rollouts that the judge will gate.

    bin/flywheel.py judge-sample: only rollouts that the judge can see (never an excluded one), stratified by the
    scorers' status and the policy family, the scorer fails drawn above their share (the check needs human fails),
    each stratum's population and draw counts recorded; each scene goes whole into dev (prompt work only) or holdout
    (the check). The plan (DRY_RUN=1) reads the batch and prints counts only (never a stratum's count, which counts
    the scorers' fails); --yes saves sample.json of a flywheel-label-sample run with your credentials, before any
    judge output is read. Then label it (judge labels) and judge it (launch rollout-judge --source-run
    flywheel-label-sample/<run-id>). Exit codes: 1 an AWS call failed; 2 refused (nothing written)."""
    req = rj.sample_request(batch, n, seed, name)
    return runner.launch([*LAUNCHER, "judge-sample"], req, yes=yes, env=env)


@command(judge, kind=RUN, name="labels")
@click.argument("sample_run", metavar="SAMPLE_RUN")
@click.option(
    "--label",
    "labels",
    multiple=True,
    metavar="ITEM:OUTCOME[:MODE[:FAULT]]",
    help="The owner's label of one sampled rollout (ITEM: its 12-hex ID in the sample): pass, cannot-tell, "
    "or fail with its mode and a fault of ego or unclear (the judge's closed lists). Repeat it.",
)
@click.option(
    "--labels",
    "labels_file",
    type=kinds.AbsPath(exists=True, dir_okay=False),
    metavar="FILE",
    help="A file of labels, one JSON object per line: {item, outcome, mode, fault}. Labelled without the "
    "judge's outcome; the DEFAULT video draws the scorers' metrics table (top right): cover it while "
    "you watch. On NVIDIA or PhysicalAI-AV scenes, keep the videos and the file on the desktop.",
)
def judge_labels(env, yes: bool, sample_run: str, labels: tuple, labels_file: str | None) -> int:
    """Save the owner's labels of the rollouts of SAMPLE_RUN (a flywheel-label-sample run) as the next version of
    its verifier-labels dataset. The labels are the owner's decision: an agent never writes an outcome, a mode or a
    fault.

    bin/flywheel.py judge-labels: a version holds every label of the sample so far (rows of kind rollout-outcome with
    the erase columns); a label that changes one of the version before is kept with revised: true and left out of the
    holdout's measures (after a save the judge can be seen). The plan (DRY_RUN=1) prints counts only, never a count
    by outcome; --yes writes version.json (If-None-Match), manifest.jsonl and COMPLETE last with your credentials,
    and prints DATASET_REF=. Exit codes: 1 an AWS call failed or another save took the version; 2 refused (nothing
    written)."""
    req = rj.labels_request(sample_run, labels, labels_file)
    return runner.launch([*LAUNCHER, "judge-labels"], req, yes=yes, env=env)


@command(judge, kind=RUN, name="agreement")
@click.argument("labels", metavar="LABELS")
@click.option(
    "--judge-run",
    required=True,
    metavar="RUN",
    help="A rollout-judge run of the sample (--source-run flywheel-label-sample/<run-id>), or of its batch "
    "when that run judged every holdout rollout (one past its limit is refused).",
)
@click.option(
    "--criteria",
    required=True,
    type=kinds.AbsPath(exists=True, dir_okay=False),
    metavar="FILE",
    help="The owner's criteria (scripts/flywheel/judge-criteria.example.yaml): the counts, the recall "
    "limits per scorer-status stratum, the inconclusive and flip limits, the family minimum. The first "
    "agreement run of a holdout binds it.",
)
@click.option(
    "--repeat-run",
    metavar="RUN",
    help="A second rollout-judge run of the same judge version with --no-reuse: the repeat flip rate.",
)
@click.option(
    "--review-run",
    metavar="REVIEW_RUN",
    help="A flywheel-review run with labels of single rollouts (review --labels): they count as human labels "
    "in a block of their own, marked as review labels and never in the verdict (the reviewer saw the "
    "mining result).",
)
def judge_agreement(
    env, yes: bool, labels: str, judge_run: str, criteria: str, repeat_run: str | None, review_run: str | None
) -> int:
    """The agreement of a judge run with the owner's labels LABELS (verifier-labels/<name>@v<NNN>#sha256:<hex>, the
    DATASET_REF= of judge labels), on the holdout of their sample only.

    bin/flywheel.py judge-agreement: dev rows and revised rows are left out (and counted); per scorer-status stratum
    that the sample drew the fail recall and the pass recall with their Wilson intervals (no answer is a miss; a drawn
    stratum without holdout rows has no evidence), the inconclusive rate, the flip rate, per mode and
    per policy family; accuracy, precision and kappa only weighted by the strata's population shares (the sample is
    enriched in fails), as information. The verdict: PASS, FAIL or INSUFFICIENT_EVIDENCE (below the counts). A
    holdout (its rollouts, also in a sample drawn again under another name) keeps the criteria file of its first
    agreement run: another one is refused. The plan (DRY_RUN=1) is the read and prints the verdict, each check's state
    and minimum and the counts of the rows read, never a rate, an interval or a count by outcome (agreement.json of
    the run holds them; on PhysicalAI-AV or NVIDIA scenes read it on the desktop); --yes saves agreement.json of a
    flywheel-agreement run with your credentials. --review-run adds the fail and pass recall of the judge on the
    rollouts that a review labelled, apart from the verdict, with the bias of those labels. A PASS is evidence only:
    the judge stays advisory in this sample, and a gate on it is an organisation step (docs/organisation-rollout.md).
    Exit codes: 1 an AWS call failed; 2 refused (nothing written)."""
    req = rj.agreement_request(labels, judge_run, criteria, repeat_run, review_run)
    return runner.launch([*LAUNCHER, "judge-agreement"], req, yes=yes, env=env)


bench = click.Group(
    "bench",
    help="Benchmarks: the runs of one fixed suite (a scenario library's batches, the "
    "Alpamayo 2 Edge bench on its events or a sample set, Transfer runs with the quality "
    "gate on one clip set, auto-label training on one eval set, Alpamayo exports on one "
    "eval set, search indexes on one retrieval eval set version) and their subjects, "
    "compared only where the runs are comparable (the identity of runs diff). Reads "
    "only. On PhysicalAI-AV data they print states, N, counts, flips, run IDs and each "
    "row's time; pai ui and the desktop show the values.",
)
group.add_command(bench)
_bench_since = click.option("--since", metavar="YYYY-MM-DD", help="Only the runs from this date (UTC) on.")
_metric = click.option(
    "--metric",
    "metrics",
    multiple=True,
    metavar="M",
    help="A measure to show (repeat it; default: the kind's main measures). library: a metric of "
    "scripts/flywheel/metric_contract.json; open-loop: min_ade_m, min_fde_m and the judge "
    "scores of its judge block (judge_rb_alignment, judge_rf_overall, …; each named "
    "<score>@<score contract>); transfer: rejected; autolabel: map or map@<IoU>; export: "
    "<ade|fde>_<3s|6_4s>_delta, latency_p50_ms, text_exact_rate; retrieval: recall_at_1, "
    "recall_at_k, precision_at_k, f1_at_k, mrr, ndcg.",
)


_DIGEST = re.compile(r"\b([0-9a-f]{12})[0-9a-f]{28,52}\b")  # a sha256 or git commit in text: its first 12 (--json: all)


def _g(v) -> str:
    return "-" if v is None else f"{v:.4g}"


def _parts(parts: list) -> str:
    return "; ".join(f"{k} {_DIGEST.sub(lambda m: m.group(1), v) if v else '-'}" for k, v in parts)


def _bench_echo(lines: list[str], notes: list[str]) -> None:
    _echo(*lines)
    for n in notes:
        click.echo(mask.for_terminal(f"note: {n}"), err=True)


def _data_line(d: dict) -> str:
    if not d["confidential"]:
        return "data: operator data (values shown)"
    return (
        f"data: confidential (PhysicalAI-AV): states, N, counts, run IDs and times only; the values: "
        f"{hints.cmd('ui')}, then {' and '.join(d['ui'])}, or the desktop"
    )


def _cell(v: dict) -> str:
    """A measure's cell: its state, else the mean, its 95 % interval and marks."""
    if v.get("state"):
        return v["state"]
    best = " best" if v.get("best") else ""
    if v.get("lower95") is None:
        return _g(v.get("mean")) + best
    marks = [
        *([f"{v['k']} of {v['n']}"] if v.get("interval") == "wilson" and "k" in v else []),
        *(w for w, on in (("N small", v.get("small_n")), ("indicative", v.get("indicative"))) if on),
    ]
    return (
        f"{_g(v['mean'])} [{_g(v['lower95'])}, {_g(v['upper95'])}]" + (f" ({', '.join(marks)})" if marks else "") + best
    )


def _n_word(r: dict) -> str:
    """A board row's N, with a library's scenario count."""
    n = "-" if r.get("n") is None else str(r["n"])
    if r.get("scenarios") is None:
        return n
    return f"{n} ({r['scenarios']} scenario{'' if r['scenarios'] == 1 else 's'}" + (
        ", indicative)" if r.get("indicative") else ")"
    )


def _state_word(r: dict) -> str:
    a = r.get("against")
    return str(r.get("state") or "-") + (
        f" ({a['verdict']} against {'the approved ' if a.get('approved') else ''}{a['run']})" if a else ""
    )


def _scene_word(v: dict, hidden: bool) -> str:
    """A scenes-view cell; a hidden (confidential) suite shows its n only."""
    if v.get("state"):
        return v["state"]
    if hidden or not v.get("n"):
        return f"n {v.get('n', 0)}" + (" (indicative)" if v.get("indicative") else "")
    return _cell(v)


def _gate_word(g: dict) -> str:
    lim = g.get("limit") or {}  # redact() drops it on a confidential suite
    return f"{g['metric']} {g['stat']} gate" + "".join(f" {k} {_g(x)}" for k, x in lim.items())


def _scenes_lines(d: dict, since: str | None) -> list[str]:
    """The text of `bench show --scenes`, from what redact() leaves."""
    s, hidden = d["suite"], d["confidential"]
    lines = [f"{s['name']}  {d['words']}  suite {s['id']}  {_parts(s['parts'])}", _data_line(d)]
    if d["reference"] is None:
        return [*lines, f"no run of this suite from {since} on: give an earlier --since"]
    order = (
        "worst first: the Wilson 95 % lower bound of a subject's failing rollouts"
        if d["order"] == "worst first"
        else f"by scenario ID (the values of each scenario: each batch's run page in {hints.cmd('ui')}, its "
        "gate checks)"
    )
    lines.append(
        f"scenes: {len(d['rows'])} scenario(s), each subject's rollouts of {len(d['runs'])} comparable "
        f"run(s) (reference {d['reference']}); {order}"
    )
    for r in d["rows"]:
        lines.append(f"  {r['scenario']}" + (f"  ({', '.join(r['odd'])})" if r["odd"] else ""))
        for subj, c in r["subjects"].items():
            cells = [f"{m} {_scene_word(v, hidden)}" for m, v in c["measures"].items()]
            cells += [f"{_gate_word(g)} {_scene_word(g, hidden)}" for g in c["gates"]]
            off = ", ".join(f"{k} {w}" for w, k in c["left_out"].items())
            lines.append(
                f"    {subj}  {c['n']} rollouts"
                + "".join(f"  {x}" for x in cells)
                + (f"  (left out: {off})" if off else "")
            )
    if d["odd"]:
        lines.append("by ODD value: its scenarios, then each measure per subject over their rollouts")
    for o in d["odd"]:
        lines.append(f"  {o['odd']}  {o['scenarios']} scenario{'' if o['scenarios'] == 1 else 's'}")
        for subj, c in o["subjects"].items():
            cells = [] if hidden else [f"{m['metric']} {_cell(c['values'][m['metric']])}" for m in d["metrics"]]
            lines.append(f"    {subj}  N {_n_word(c)}" + "".join(f"  {x}" for x in cells))
    if d["not_comparable"]:
        lines.append(
            f"not comparable with the reference, left out ({len(d['not_comparable'])}): "
            + "; ".join(f"{r['run']} {r['subject']}: {r['why']}" for r in d["not_comparable"])
        )
    if d["truncated"]:
        lines.append(f"only the newest {lib_bench.BOARD_RUNS} runs: give --since")
    return [*lines, "next: " + hints.cmd(["flywheel", "bench", "compare"], "REF", "REF")]


@command(bench, kind=READ, name="list")
@click.option("--kind", type=click.Choice(list(lib_bench.KINDS)), help="One suite kind [default: every kind].")
@_bench_since
@kinds.json_option
def bench_list(env, kind: str | None, since: str | None, as_json: bool) -> None:
    """The suites that the run records name, by kind: library (alpasim-batch of a scenario library), open-loop
    (alpamayo2edge), transfer (with the quality gate), autolabel (autolabel-train), export (alpamayo-export with its
    accuracy check), reconstruction (nurec with its quality phase), retrieval (search-eval in the data lake of
    --src-region: search eval). Each with its id, name, what makes it a suite (the library sha256, split and metric
    contract; the events or the sample set; the clip set and the gate's thresholds; the eval set; the NuRec input and
    its settings; the retrieval eval set version, top K and relevance), its runs, the
    newest, whether a run of it is on PhysicalAI-AV data and the components of an approved version with a run of it
    (approved: …; the registry of the home GPU region, a note when it does not read). The newest runs of each stage
    are read; --since reads fewer."""
    d = lib_bench.suites(Reader(aws.session(env)), kind, since)
    if as_json:
        kinds.print_json(d, masked=True)
        return
    lines = [
        f"{s['kind']:<9}  {s['name']}  suite {s['id']}  {s['runs']} run(s), newest {s['newest']} ({s['date']})  "
        f"{'confidential (PhysicalAI-AV)' if s['confidential'] else 'operator data'}"
        + (f"  approved: {', '.join(s['approved'])}" if s["approved"] else "")
        + "\n           "
        + _parts(s["parts"])
        for s in d["suites"]
    ]
    if not d["suites"]:
        lines.append(
            "no suite in the runs read: a library batch is the first, "
            + hints.cmd(["launch", "alpasim-batch"], "<library>.yaml")
        )
    else:
        lines.append("next: " + hints.cmd(["flywheel", "bench", "show"], "SUITE"))
    _bench_echo(lines, d["notes"])


@command(bench, kind=READ, name="show")
@click.argument("suite")
@_metric
@click.option("--subject", "subjects", multiple=True, metavar="S", help="Only this subject (repeat it).")
@click.option(
    "--scenes",
    is_flag=True,
    help="A library suite: the scenes view, one row per scenario, worst first, and one row per ODD value "
    "(key=value), in place of one row per run.",
)
@_bench_since
@kinds.json_option
def bench_show(
    env, suite: str, metrics: tuple, subjects: tuple, scenes: bool, since: str | None, as_json: bool
) -> None:
    """The board of one SUITE (its id or name, as bench list prints it): one row per run and subject, the reference's
    first, then newest first, with N, the run's state (a library batch: its gates and its verdict against a baseline)
    and, per measure, the mean and its 95 % interval over the items (rollouts, events, clips, validation frames; a
    run's one value for autolabel and export). A library counts a map measure only on scenes with a map and a
    collision or obstacle measure only on rollouts with another road user in the scored window: a cell without such a
    rollout says NO_MAP or NO_ACTORS and is not ranked.

    An event measure's cell is a share: k of n items with its Wilson 95 % interval, and best ranks shares by the
    bound on the worse side, so 5 of 5 does not rank above 87 of 100. A library row's N names its scenarios.
    "indicative": a share of fewer than 30 items, or a library row or cell of fewer than 10 scenarios (the rollouts of
    one scene are not independent); read it as a first look, not a result.

    Each row's time line: the wall time, the instance-hours by instance type and purchase option and the GPU-hours
    (run.json; a library row: its subject's launches that ran in the batch, from runs.json, from the first start to
    the last end; launches taken with --reuse count in their own batch). No price: multiply each type's hours by its
    hourly price (docs/cost-model.md). A time is no result value, so a confidential board shows it too.

    The reference is the newest run of an approved version (the registry: a run that its approval names as evidence,
    or a batch of the harness gate that it names), else the newest run. A run that differs from it in a part that is
    not the subject (runs diff: another stage, evaluation set or metric contract; another instance type; another
    harness, so a batch from another commit of the checkout) is listed apart as not comparable, with that part, and
    never ranked. The Alpamayo 2 Edge model and the NuRec images are pins, so another model or reconstructor comes with
    another harness; a run of one on another harness than its first ranked run is listed apart too. One run on
    PhysicalAI-AV data makes the
    board confidential: no value is printed (text and --json; N, the scenarios, indicative and the states stay, not
    k, a share or an interval), pai ui shows them.

    --scenes (a library suite): which scenarios fail most. Each subject's rollouts of the comparable runs (one
    harness, so the repeats of a scenario over batches add up; a launch reused with --reuse counts once), one row per
    scenario, worst first by the Wilson 95 % lower bound of a subject's failing rollouts: per subject its rollouts
    and, as k of n, the rollouts with the event of each event measure (the defaults, or --metric) and those beyond the
    limit of each gate of the library (gates.json; an upper95 gate: with the event). n counts only the rollouts with
    evidence of the measure: a scenario with none says NO_MAP or NO_ACTORS. Then one row per ODD value of the library
    (key=value): its scenarios and each measure per subject over their rollouts, as on the board. --json adds each
    subject's launches and up to 5 failing rollouts with their video folders. On PhysicalAI-AV data the rows go by
    scenario ID with their n and states only (no k of n, share, limit or failing rollout); each batch's run page in
    pai ui shows the values of its gate checks per scenario."""
    # R-CONF: the text and the JSON both come from what redact() leaves
    reader = Reader(aws.session(env))
    if scenes:
        d = lib_bench.redact(lib_bench.scenes(reader, suite, metrics, subjects, since))
        if as_json:
            kinds.print_json(d, masked=True)
            return
        _bench_echo(_scenes_lines(d, since), d["notes"])
        return
    d = lib_bench.redact(lib_bench.board(reader, suite, metrics, subjects, since))
    if as_json:
        kinds.print_json(d, masked=True)
        return
    s, cols = d["suite"], [] if d["confidential"] else d["metrics"]
    lines = [f"{s['name']}  {d['words']}  suite {s['id']}  {_parts(s['parts'])}", _data_line(d)]
    if d["reference"] is None:
        _bench_echo([*lines, f"no run of this suite from {since} on: give an earlier --since"], d["notes"])
        return
    lines.append(
        f"reference: {d['reference']} ("
        + (f"approved: {', '.join(d['approved'])}" if d["approved"] else "the newest run")
        + ")"
    )
    head = "".join(f"  {m['metric']}{'↑' if m.get('direction') == 'higher' else '↓'}" for m in cols)
    lines.append(f"  run  subject  N  state{head}")
    for r in d["rows"]:
        lines.append(
            f"{'*' if r['reference'] else ' '} {r['run']}  {r['subject']}  {_n_word(r)}  {_state_word(r)}"
            + "".join(f"  {_cell(r['values'][m['metric']])}" for m in cols)
            + (f"  renderer {r['renderer']}" if r.get("renderer") not in (None, "nurec") else "")
        )
        if r.get("time"):  # no result value: also on a confidential board
            lines.append("    time: " + lib_runs.time_line(r["time"], "launch" if d["kind"] == "library" else "run"))
    if d["not_comparable"]:
        lines.append(
            f"not comparable with the reference ({len(d['not_comparable'])}): "
            + "; ".join(f"{r['run']} {r['subject']}: {r['why']}" for r in d["not_comparable"])
        )
    if d["truncated"]:
        lines.append(f"only the newest {lib_bench.BOARD_RUNS} runs: give --since")
    lines.append("next: " + hints.cmd(["flywheel", "bench", "compare"], "REF", "REF"))
    _bench_echo(lines, d["notes"])


@command(bench, kind=READ, name="compare")
@click.argument("ref_a", metavar="REF")
@click.argument("ref_b", metavar="[REF]", required=False)
@click.option(
    "--subject",
    "subjects",
    multiple=True,
    metavar="S",
    help="A subject (a driver label, the model, a preset, baseline or finetuned, the checkpoint, the "
    "reconstructor, the search index): once for the same subject in both runs, twice for A's and then "
    "B's (one REF: two subjects of that run).",
)
@_metric
@kinds.json_option
def bench_compare(env, ref_a: str, ref_b: str | None, subjects: tuple, metrics: tuple, as_json: bool) -> None:
    """B against A, paired: REF is STAGE/RUN_ID (alpasim-batch, alpamayo2edge, transfer, autolabel-train,
    alpamayo-export, nurec, search-eval), the run's folder or RUN_URI=.

    Two runs of one suite pair their common subjects, or the --subject. A pair is the same item on both sides: a
    rollout (scenario, repeat, rollout index), an event (clip or sample, t0), a clip, a validation frame (camera, frame
    time) or a query. First the comparability: not comparable (another suite, stage, evaluation set or contract,
    another instance type, or, when the subjects differ, another harness; the Alpamayo 2 Edge model and the NuRec
    images are pins, so their harness comes with them) stops there.
    Then the attribution: one change (the subject, or what runs diff names) is attributable, more are confounded; a
    search-eval records no run identity, so it gets none. Per measure: the pairs, the state (BETTER or WORSE when the
    95 % interval of the paired delta, signed so that better is positive, leaves out 0; UNCLEAR when it holds 0;
    INSUFFICIENT_EVIDENCE below 10 pairs; NO_INTERVAL for autolabel and export, one value per run), a library's
    scenarios and "indicative" (an event rate of fewer than 30 pairs, or a library measure of fewer than 10 scenarios:
    the state does not change) and, for event metrics, each side's rate as k of n with its Wilson 95 % interval and
    the flips (pass to fail, fail to pass) with their scenarios and ODD tags. A library's rollout without
    evidence of a measure (its scene has no map: NO_MAP; no other road user in its scored window: NO_ACTORS) is left
    out of that measure's pairs, and an evidence line counts those rollouts per side. A library also gets its own
    measures (own: the comfort of each driver minus the log's over the same scored window, from the GPU host's
    rollout-facts.json; not AlpaSim's metrics, advisory, with pairs, each side's mean and B - A, and no state). On
    PhysicalAI-AV data no value is printed (text and --json): pai ui shows them. Each verdict exits 0 (--json:
    comparable)."""
    d = lib_bench.redact(lib_bench.compare(Reader(aws.session(env)), ref_a, ref_b, subjects, metrics))
    if as_json:
        kinds.print_json(d, masked=True)
        return
    lines = [
        f"{w}  {d[w]['ref']}  {d[w]['subject'] or 'every subject in both runs'}"
        + (f"  {d[w]['started']}" if d[w].get("started") else "")
        + (f"  N {d[w]['n']}  {_state_word(d[w])}" if "n" in d[w] else "")
        for w in ("a", "b")
    ]
    lines += [f"suite {d['suite']['name']} ({d['suite']['id']}): {d['line']}", _data_line(d)]
    lines += [
        f"evidence: {e['side'].upper()} {e['rollouts']} of {e['of']} rollouts {e['state']}: {e['words']} "
        "(left out of the pairs)"
        for e in d.get("evidence") or []
    ]
    summary = d.get("summary") or {}
    if summary:  # lean: when pairs are too few (values: not on PhysicalAI-AV data)
        lines += [f"verdict: {summary['line']}", *([f"         {summary['lean']}"] if summary.get("lean") else [])]
        if summary.get("indicative"):
            lines.append(
                f"         indicative (too few scenarios or {summary['items']}): " + ", ".join(summary["indicative"])
            )
    if not d["comparable"]:
        lines.append(
            "no deltas: the runs are not comparable (" + hints.cmd(["runs", "diff"], d["a"]["ref"], d["b"]["ref"]) + ")"
        )
    for m in d["metrics"]:
        dl = m.get("delta") or {}
        over = (
            f" of {m['scenarios']} scenario{'' if m['scenarios'] == 1 else 's'}"
            if m.get("scenarios") is not None
            else ""
        ) + (", indicative" if m.get("indicative") else "")
        line = (
            f"{m['metric']}"
            + (f" [{m['subject']}]" if m.get("subject") else "")
            + f" ({m.get('direction', '?')} is better): "
            + (f"{m['pairs']} pairs{over}, " if m.get("pairs") is not None else "")
            + m["state"]
        )
        if not d["confidential"]:
            rate = m.get("rate") if isinstance(m.get("rate"), dict) else {}

            def share(w: str) -> str:
                if not (
                    isinstance(rate.get("k"), dict)
                    and isinstance(rate.get("wilson"), dict)
                    and rate["wilson"].get(w)
                    and rate["wilson"][w][0] is not None
                ):
                    return ""
                lo, hi = rate["wilson"][w]
                return f" ({rate['k'][w]} of {rate['n']} [{_g(lo)}, {_g(hi)}])"

            line += (
                f"  A {_g(m.get('mean_a'))}{share('baseline')}  B {_g(m.get('mean_b'))}{share('candidate')}"
                f"  delta {_cell(dl)}"
            )
        flips = m.get("flips")
        if flips:
            line += f"  flips {len(flips['pass_to_fail'])} pass->fail / {len(flips['fail_to_pass'])} fail->pass"
        lines.append(line)
        for word in ("pass_to_fail", "fail_to_pass"):
            got = (flips or {}).get(word, [])
            for f in got[: lib_bench.FLIPS_SHOWN]:
                lines.append(
                    f"    {word.replace('_to_', '->')}  {f['scenario']}  {f['driver']}  repeat {f['repeat']}  "
                    f"rollout {f['rollout']}" + (f"  ({', '.join(f['odd'])})" if f["odd"] else "")
                )
            if len(got) > lib_bench.FLIPS_SHOWN:
                lines.append(f"    {len(got) - lib_bench.FLIPS_SHOWN} more {word.replace('_to_', '->')} (--json)")
    for o in d.get("own") or []:
        lines.append(
            f"own {o['measure']} (not AlpaSim's; advisory, lower is smoother): {o['pairs']} pairs"
            + (
                ""
                if d["confidential"]
                else f"  A {_g(o.get('mean_a'))}  B {_g(o.get('mean_b'))}  delta {_cell(o.get('delta') or {})}"
            )
        )
    _bench_echo(lines, d["notes"])


# --- the runs of an external Training stage (docs/design/external-stages.md) ------------------------------------------
def _table(block: dict, hidden: bool) -> list[str]:
    """A result.json block as text lines; hidden prints the lamp words only (R-CONF)."""
    st = block.get("status") if isinstance(block.get("status"), dict) else {}
    lines = [f"  {block.get('title') or '-'}: {st.get('word') or '-'}"]
    cols = [str(c) for c in block.get("columns") or []] if isinstance(block.get("columns"), list) else []
    if cols and not hidden:
        lines.append("    " + "  |  ".join(cols))
    for it in block.get("items") if isinstance(block.get("items"), list) else []:
        if not isinstance(it, dict):
            continue
        word = (it.get("status") or {}).get("word") if isinstance(it.get("status"), dict) else None
        raw = it.get("cells") if isinstance(it.get("cells"), list) else []
        cells = [] if hidden else [str(c.get("word") if isinstance(c, dict) else c) for c in raw]
        lines.append("    " + "  |  ".join([str(it.get("name") or "-"), *([f"[{word}]"] if word else []), *cells]))
    return lines


def _withheld(d: dict) -> dict:
    """R-CONF: on PhysicalAI-AV data the JSON keeps only what the text prints."""

    def lamp(v):
        return v if isinstance(v, dict) else None

    def block(b: dict) -> dict:
        items = b.get("items") if isinstance(b.get("items"), list) else []
        rows = [{"name": i.get("name"), "status": lamp(i.get("status"))} for i in items if isinstance(i, dict)]
        return {"title": b.get("title"), "status": lamp(b.get("status")), "items": rows}

    return {**d, **{s: {**d[s], "blocks": [block(b) for b in d[s]["blocks"]]} for s in ("a", "b")}}


@command(group, kind=READ)
@click.argument("ref_a", metavar="REF")
@click.argument("ref_b", metavar="REF")
@kinds.json_option
def compare(env, ref_a: str, ref_b: str, as_json: bool) -> None:
    """Two runs of one external stage (ext<N>-<name>) side by side: what differs, then each run's compared results.

    The first lines are `runs diff` of the two run.json files: one row per changed field and the verdict
    (`attributable: yes (1 change: …)`, `confounded: N changes (…)`, `not comparable: …` or `no change`). Then each
    block of result.json that the external tool marks "compare": true (a held-out reward by round, for example), A's
    then B's under each title. On PhysicalAI-AV data (either run's lineage) only the rows' lamp words print (text and
    --json); pai ui's compare page shows the values. REF is STAGE/RUN_ID, the run's folder or RUN_URI=."""
    reader = Reader(aws.session(env))
    d = lib.compare_external(reader, ref_a, ref_b)
    if as_json:
        kinds.print_json(_withheld(d) if d["confidential"] else d, masked=True)
        return
    diff = d["diff"]
    lines = [
        *(f"{s}  {diff[s]['ref']}  {diff[s]['status'] or '-'}  {diff[s]['identity_line']}" for s in ("a", "b")),
        *(
            f"{r['role']:<7}  {'.'.join(filter(None, (r['part'], r['name'])))}: {r['a'] or '-'} -> {r['b'] or '-'}"
            for r in diff["rows"]
        ),
        diff["line"],
    ]
    for title in d["titles"]:
        lines.append(f"{title}:")
        for s in ("a", "b"):
            got = [x for x in d[s]["blocks"] if str(x.get("title") or "")[:80] == title]
            lines.append(f" {s.upper()} {d[s]['ref']}" + ("" if got else ": none"))
            for x in got:
                lines += _table(x, d["confidential"])
    # From the refs: a run.json's own run_id may be missing.
    page = f"#/flywheel/compare/{d['stage']}/{d['a']['ref'].split('/', 1)[1]}/{d['b']['ref'].split('/', 1)[1]}"
    if d["confidential"]:
        lines.append(f"values withheld (PhysicalAI-AV data): {hints.cmd('ui')} shows them at {page}")
    else:
        lines.append(f"the page: {hints.cmd('ui')}, then {page}")
    _echo(*lines)
    for n in [*diff["notes"], *d["notes"]]:
        click.echo(mask.for_terminal(n), err=True)


@command(group, kind=RUN, name="continue")
@click.argument("ref", metavar="REF")
@click.option(
    "--option",
    "options",
    multiple=True,
    metavar="WORD",
    help="An extra word for the external tool's command, one of the component's options: in the Spec "
    "(--mode=cutoff, for example). Repeatable.",
)
@click.option(
    "--planned",
    metavar="WORDS",
    help="With --yes only: the words that the external plan's own start line adds (the step that it planned). The "
    "plan's start it: line carries them: only --step <name> and --round <n>. The start runs the plan again first "
    "and refuses other words (plan again).",
)
def continue_(env, yes: bool, ref: str, options: tuple, planned: str | None) -> int:
    """Plan the next round of a run of an external Training stage with the external tool's own command.

    The Spec's external_run component of the run's stage names that command (continue:) and the words that it takes
    (options:); nothing comes from S3. The run must be SUCCEEDED or RUNNING. It runs `<continue> --run <run-id> [WORD …]`: without
    --yes that command prints its own plan (what it writes, the instances, the drives, its cost estimate) and starts
    nothing. Its own start line folds into this command's start it: line (--planned: the words that it adds, such as
    the step that it planned). With --yes the command gets those words and --yes and starts the round, with your
    credentials. Exit codes: the external command's; 1 refused (no such component, an option that the Spec does not
    list, a run that failed or stopped, a program not on PATH, a Spec that group or others can write, --planned
    without --yes)."""
    got = lib.continue_argv(Reader(aws.session(env)), ref, options)
    argv = got["argv"]
    if planned and not yes:
        raise BadKey("--planned goes with --yes only: the plan finds the words itself")
    given = lib.planned_words(planned) if planned else []
    if not yes:
        # A trial stays RUNNING between rounds. The external plan says whether a step still works.
        click.echo(f"run: {got['ref']} is {got['status']}", err=True)
        click.echo(runner.plan_line(argv, {}, env), err=True)
    lines: list[str] = []

    def show(text: str) -> str:
        # The external start line names the external CLI with --yes: this command's start it: line replaces it. The
        # start's check plan prints nothing.
        return "" if yes or text.startswith("start it: ") else mask.for_terminal(text)

    code = runner.run(argv, {}, env, line=lines.append, show=show, merge=True)
    if code != 0:
        if yes:  # the start's check plan failed: its output says why
            for text in lines:
                click.echo(mask.for_terminal(text), err=True)
        return code
    words = lib.planned_from(lines, argv)
    if words is None:
        # No start line: a step is at work, or done.
        if yes:
            raise BadKey("the plan starts nothing now: plan again")
        click.echo("the plan starts nothing now: plan again later", err=True)
        return 0
    if yes:
        # A moved step or another word is refused before the start.
        if given != words:
            raise BadKey(
                f"--planned {shlex.join(given)!r} is not what the plan adds now ({shlex.join(words) or 'nothing'}): "
                "plan again"
            )
        return runner.launch(argv, {}, yes=True, env=env, dry={}, start_args=[*words, "--yes"], show=mask.for_terminal)
    if line := runner.again([f"--planned={shlex.join(words)}"] if words else []):
        click.echo(f"start it: {line}", err=True)
        # --json names the start, as runner.launch does.
        if (result := kinds.result()) is not None:
            result["start"] = line
    return 0


COMMANDS = (group,)

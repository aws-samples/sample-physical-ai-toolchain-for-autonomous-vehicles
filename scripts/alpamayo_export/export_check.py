"""export_check.py: checks the output of trtedge export, and writes export.json and summary.json
(docs/design/alpamayo-export.md D3, D11).

  export_check.py check --onnx DIR --log FILE --time FILE --checkpoint-config FILE --base-config FILE --options STR
                        --meta JSON --out FILE
      Runs with the python of the export venv (onnx reads each .onnx, without its external data). It stops if one of
      these is true: one of the 3 parts (llm / visual / action) has no .onnx; the log has a FALLBACK_LINES line;
      onnx/visual/preprocessor_config.json is missing; the vision_config of onnx/visual/config.json differs from the
      vision_config of the pinned Qwen3-VL config.json in the encoder shape keys (VISION_KEYS); the Alpamayo
      tokenizer onnx/llm/tokenizer.json is missing, or its IDs exceed the vocab_size of the checkpoint; the external
      data of an .onnx is not a regular file in onnx/; the tree has a symbolic link. If the check passes, it writes
      onnx/SHA256SUMS, puts the onnx/ digest into export.json (status passed) and prints the digest. If it stops, it
      writes export.json too (status failed, with the reasons).
  export_check.py extend --export FILE --meta JSON
      Standard library only. Adds the record of the native build (engine_build, x86, trees, native; design D5, D11)
      to export.json. It does not change the result of the export check (status, onnx and the other PROTECTED keys).
  export_check.py action-space --config FILE
      Standard library only. Prints the action space of the checkpoint's config.json in the form of export.json
      action_space: the keys that do not start with an underscore, of the node whose _target_ is in
      ACTION_SPACE_TARGETS. If there are 2 or more such nodes (for example a copy in the tokenizer), they must have
      the same values, and the shallowest one is used. A value can only be a JSON number, string or boolean, or a
      list of them; "???" and ${…} are rejected. The plugin and the accuracy check make only that class, without
      hydra (design D7).
  export_check.py summary --run-id R --s3 URI --export JSON [--accuracy JSON] --upload-ok 0|1 --out FILE
                          [--write-plugin 0|1 --plugin-uploaded 0|1 --wheel FILE --wheel-sha256 HEX]
      Writes summary.json (standard library only) and prints the status (SUCCEEDED / INCOMPLETE). The status is
      SUCCEEDED only if the native build (engines, runtime/, the plugin wheel) is complete, with --accuracy
      (EVAL_CLIPS) both the reference and the export are measured, and with WRITE_PLUGIN=1 runtime/ and the wheel are
      uploaded. The numbers are only in accuracy/summary.json. After an upload, it also writes the promotion: the
      data promote-export line that promotes to models/alpasim/, and the launch alpasim line.
  export_check.py promote-plan --summary FILE --export FILE --run-id R --bucket B --folder KEY --existing N
      Standard library only. The verdict and the plan of data promote-export (promote_plan: bin/promote-export.sh
      and pipeline_cli/lib/promote.py use the same rule; KEY is the run's folder that they found).
      If the run passes, it prints KEY=value lines (SOURCE, DEST, WHEEL, WHEEL_SHA256, ENGINES_SHA256,
      RUNTIME_SHA256, ACCURACY, LAUNCH, SCENES).
  export_check.py promote-check --name N --source FILE --source-prefix P --dest FILE --dest-prefix P --sums FILE
                                --digest HEX
      Standard library only. Checks a copied tree (engines/sm120/ or runtime/; promote_tree_errors). Each FILE is
      the output of aws s3api list-objects-v2 --query 'Contents[].[Key,Size]' --output text, and --sums is the
      SHA256SUMS in the destination.
Exit codes: 0 = passed, 1 = stopped (the reason is on stderr).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tree_digest  # noqa: E402

SCHEMA, VERSION = "physical-ai/alpamayo-export", 1
PARTS = ("llm", "visual", "action")
# The log lines that stop the check (scripts/export.py and checkpoint/checkpoint_utils.py at the pinned tag).
FALLBACK_LINES = (
    "[Visual] Failed",
    "Failed to load VLM config",
    "Failed to load Alpamayo tokenizer",
    "Failed to build Alpamayo tokenizer",
    "Failed to load global checkpoint config",
)
# No model_type: in the exporter's vision_config, transformers turns the base "qwen3_vl" into "qwen3_vl_vision".
VISION_KEYS = (
    "depth",
    "hidden_size",
    "intermediate_size",
    "num_heads",
    "patch_size",
    "spatial_merge_size",
    "temporal_patch_size",
    "out_hidden_size",
    "num_position_embeddings",
    "deepstack_visual_indexes",
    "hidden_act",
    "in_channels",
)
# Qwen3-VL plus the trajectory tokens: llm_build copies it from here. onnx/visual/tokenizer.json is the base one.
LLM_TOKENIZER = "llm/tokenizer.json"
# Must equal TARGET of the plugin's pai_alpamayo_edge/action_space.py (tests/test_alpamayo_export.py).
ACTION_SPACE_TARGET = "alpamayo_r1.action_space.unicycle_accel_curvature.UnicycleAccelCurvatureActionSpace"
# R1 at the pinned version writes the package's re-export. export.json always has ACTION_SPACE_TARGET.
ACTION_SPACE_TARGETS = (ACTION_SPACE_TARGET, "alpamayo_r1.action_space.UnicycleAccelCurvatureActionSpace")
# Only the operator writes models/alpasim/. G7e for the SM120 engines, as stacks/sfn_runner/stages.py
# ALPAMAYO_EXPORT_TYPES (tests/test_alpamayo_export.py).
PLUGIN_PREFIX = "models/alpasim/alpamayo-edge"
PLUGIN_DRIVER = "alpamayo_edge"
PLUGIN_TYPES = ("g7e.4xlarge", "g7e.8xlarge")
PLUGIN_SM = 120
# RUN_ID_RE of stages.py. It starts with a letter or digit, so it cannot look like an aws option.
PROMOTE_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
# The callers take it from pai_run_dir, which also checks that dt is the ID's date.
PROMOTE_FOLDER = re.compile(r"runs/stage=alpamayo-export/dt=[0-9]{4}-[0-9]{2}-[0-9]{2}/run_id=(?P<lid>[^/]+)/")
PLUGIN_WHEEL = re.compile(r"pai_alpamayo_edge-[0-9.]{1,20}-py3-none-any\.whl")
BUCKET_NAME = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
_SHA256 = re.compile(r"[0-9a-f]{64}")
# The AlpaSim wizard's default NVIDIA scene
EXAMPLE_SCENE = "clipgt-01d503d4-449b-46fc-8d78-9085e70d3554"
# export.json trees keys: the folders under runs/… (source) and models/… (destination)
PROMOTE_TREES = ("engines/sm120", "runtime")
# extend never changes the record of the export and its check.
PROTECTED = (
    "schema",
    "v",
    "status",
    "errors",
    "edge_llm",
    "command",
    "dtype",
    "checkpoint",
    "base_model",
    "onnx",
    "tokenizer",
    "max_rss_kb",
    "licence_note",
)


def _json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def part_errors(onnx_dir: str) -> list[str]:
    err = []
    for p in PARTS:
        d = os.path.join(onnx_dir, p)
        if not (os.path.isdir(d) and any(n.endswith(".onnx") for _, _, fs in os.walk(d) for n in fs)):
            err.append(f"onnx/{p}/ has no .onnx file")
    return err


def log_errors(text: str) -> list[str]:
    return [f"export log: {line.strip()[:200]}" for line in text.splitlines() if any(s in line for s in FALLBACK_LINES)]


def visual_errors(onnx_dir: str, base_config: dict) -> list[str]:
    """Checks that onnx/visual/ has the processor config, and that the vision_config of its config.json has the same
    values as the vision_config of the base model, for the VISION_KEYS that the base has."""
    err = []
    if not os.path.isfile(os.path.join(onnx_dir, "visual", "preprocessor_config.json")):
        err.append("onnx/visual/preprocessor_config.json is missing")
    want = (base_config or {}).get("vision_config")
    got = (_json(os.path.join(onnx_dir, "visual", "config.json")) or {}).get("vision_config")
    keys = [k for k in VISION_KEYS if k in want] if isinstance(want, dict) else []
    if not keys:
        err.append("the pinned Qwen3-VL config.json has no vision_config with the encoder's keys")
    elif not isinstance(got, dict):
        err.append("onnx/visual/config.json has no vision_config")
    else:
        diff = [k for k in keys if got.get(k) != want[k]]
        if diff:
            err.append(f"onnx/visual/config.json vision_config differs from Qwen3-VL's in {diff[:10]}")
    return err


def _token_ids(doc) -> list[int]:
    model = (doc or {}).get("model") or {}
    vocab = model.get("vocab")
    ids = (
        list(vocab.values()) if isinstance(vocab, dict) else list(range(len(vocab))) if isinstance(vocab, list) else []
    )
    ids += [t.get("id") for t in (doc or {}).get("added_tokens") or [] if isinstance(t, dict)]
    return [i for i in ids if isinstance(i, int) and not isinstance(i, bool)]


def tokenizer_info(onnx_dir: str, checkpoint_config: dict) -> tuple[dict, list[str]]:
    """The size of the Alpamayo tokenizer (LLM_TOKENIZER; the largest ID + 1) and the vocab_size of the checkpoint.
    Stops if the tokenizer is missing or an ID is past the embedding table. Padding can make the table larger, so the
    check only records whether the two are equal (design, "Checks after deployment" 1). The other tokenizer.json
    files (the base Qwen3-VL one in onnx/visual/) are only recorded in files."""
    cfg = checkpoint_config or {}
    vocab = cfg.get("vocab_size", (cfg.get("text_config") or {}).get("vocab_size"))
    paths = sorted(
        os.path.relpath(os.path.join(d, n), onnx_dir).replace(os.sep, "/")
        for d, _, fs in os.walk(onnx_dir)
        for n in fs
        if n == "tokenizer.json"
    )
    info = {
        "file": LLM_TOKENIZER,
        "files": paths,
        "vocab_size": vocab if isinstance(vocab, int) else None,
        "size": None,
    }
    if LLM_TOKENIZER not in paths:
        return info, [f"onnx/{LLM_TOKENIZER} is missing (the engine build copies it from onnx/llm/)"]
    info["size"] = max(_token_ids(_json(os.path.join(onnx_dir, LLM_TOKENIZER))), default=-1) + 1
    err = [] if info["size"] else [f"onnx/{LLM_TOKENIZER}: no token ids"]
    if info["vocab_size"] is not None:
        info["matches_vocab_size"] = info["size"] == info["vocab_size"]
        if info["size"] > info["vocab_size"]:
            err.append(
                f"the exported tokenizer has ids up to {info['size'] - 1}, the checkpoint's vocab_size is "
                f"{info['vocab_size']}"
            )
    return info, err


def external_errors(model: str, locations: list[str], root: str) -> list[str]:
    """Checks that the external data of an .onnx (location is relative to the .onnx) is a regular file in root."""
    err, top = [], os.path.realpath(root)
    rel = os.path.relpath(model, root)
    for loc in locations:
        target = os.path.join(os.path.dirname(model), loc)
        if not loc or os.path.isabs(loc) or "\\" in loc or ".." in loc.split("/"):
            err.append(f"{rel}: external data location {loc!r} must be a relative path without '..'")
        elif os.path.commonpath([top, os.path.realpath(target)]) != top or os.path.islink(target):
            err.append(f"{rel}: external data {loc!r} is outside onnx/ or a link")
        elif not os.path.isfile(target):
            err.append(f"{rel}: external data {loc!r} is missing")
    return err


def onnx_inventory(path: str) -> dict:
    """The record of one .onnx: the IR version, the opsets, the ops per domain, the external data locations and the
    graph inputs and outputs. It does not read the external data."""
    import onnx

    m = onnx.load(path, load_external_data=False)
    ops: dict[str, set[str]] = {}
    locations: set[str] = set()

    def tensor(t) -> None:
        if t.data_location == onnx.TensorProto.EXTERNAL:
            locations.add({e.key: e.value for e in t.external_data}.get("location", ""))

    def graph(g) -> None:
        for t in g.initializer:
            tensor(t)
        for s in g.sparse_initializer:
            tensor(s.values)
            tensor(s.indices)
        nodes(g.node)

    def nodes(ns) -> None:
        for n in ns:
            ops.setdefault(n.domain or "ai.onnx", set()).add(n.op_type)
            for a in n.attribute:
                if a.HasField("t"):
                    tensor(a.t)
                for t in a.tensors:
                    tensor(t)
                if a.HasField("g"):
                    graph(a.g)
                for g in a.graphs:
                    graph(g)

    graph(m.graph)
    for f in m.functions:
        nodes(f.node)

    def io(values) -> list[dict]:
        return [
            {
                "name": v.name,
                "elem_type": v.type.tensor_type.elem_type,
                "shape": [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim],
            }
            for v in values
        ]

    return {
        "ir_version": m.ir_version,
        "opsets": {o.domain or "ai.onnx": o.version for o in m.opset_import},
        "ops": {d: sorted(v) for d, v in sorted(ops.items())},
        "external_data": sorted(locations),
        "inputs": io(m.graph.input),
        "outputs": io(m.graph.output),
    }


def max_rss_kb(text: str) -> int | None:
    """The maximum resident set size in the output of GNU time -v (KB; the largest single process, this process or
    one of its children)."""
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text or "")
    return int(m.group(1)) if m else None


def check(a) -> int:
    onnx_dir = a.onnx
    meta = json.loads(a.meta)
    with open(a.log, encoding="utf-8", errors="replace") as f:
        log = f.read()
    try:
        with open(a.time, encoding="utf-8", errors="replace") as f:
            rss = max_rss_kb(f.read())
    except OSError:
        rss = None
    err = part_errors(onnx_dir) + log_errors(log) + visual_errors(onnx_dir, _json(a.base_config))
    tok, e = tokenizer_info(onnx_dir, _json(a.checkpoint_config))
    err += e
    models = {}
    try:
        names = tree_digest.files(onnx_dir)
    except tree_digest.TreeError as x:
        names, err = [], err + [f"onnx/: {x}"]
    for rel in sorted(n for n in names if n.endswith(".onnx")):
        path = os.path.join(onnx_dir, rel)
        try:
            inv = onnx_inventory(path)
        except Exception as x:  # an export failure: keep the reason
            err.append(f"onnx/{rel}: not readable by onnx ({type(x).__name__}: {str(x)[:120]})")
            continue
        err += external_errors(path, inv["external_data"], onnx_dir)
        models[rel] = inv
    total = sum(os.path.getsize(os.path.join(onnx_dir, n)) for n in names)
    doc = {
        "schema": SCHEMA,
        "v": VERSION,
        **meta,
        "dtype": "fp16",
        "command": f"trtedge export <checkpoint> <onnx> {a.options}".strip(),
        "onnx": {"files": len(names), "bytes": total, "models": models},
        "tokenizer": tok,
        "max_rss_kb": rss,
    }
    if err:
        doc.update(status="failed", errors=err)
    else:
        doc["onnx"]["sha256"] = tree_digest.write(onnx_dir)
        doc["status"] = "passed"
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    for x in err:
        print(f"export_check: {x}", file=sys.stderr)
    if not err:
        print(doc["onnx"]["sha256"])
    return 1 if err else 0


def _scalar(v) -> bool:
    return v is None or isinstance(v, (bool, int, float)) or (isinstance(v, str) and v != "???" and "${" not in v)


def action_space(config) -> tuple[dict | None, list[str]]:
    """(export.json action_space, errors)"""
    found = []

    def walk(node, where):
        if isinstance(node, dict):
            if node.get("_target_") in ACTION_SPACE_TARGETS:
                found.append((where, node))
            for k, v in node.items():
                walk(v, f"{where}.{k}" if where else str(k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{where}[{i}]")

    walk(config, "")
    if not found:
        return None, [f"config.json has no node with _target_ {' or '.join(ACTION_SPACE_TARGETS)}"]
    found.sort(key=lambda f: f[0].count("."))
    where, node = found[0]
    plain = {k: v for k, v in node.items() if k != "_target_"}
    differ = [w for w, n in found[1:] if {k: v for k, v in n.items() if k != "_target_"} != plain]
    if differ:
        return None, [
            f"config.json {where} and {', '.join(differ)}: the action-space nodes differ (one action space expected)"
        ]
    params, err = {}, []
    for k, v in node.items():
        if k.startswith("_"):
            continue
        if _scalar(v) or (isinstance(v, list) and all(_scalar(x) for x in v)):
            params[k] = v
        else:
            err.append(
                f"config.json {where}.{k}: only numbers, strings, booleans and their lists are taken (no node, "
                "'???' or interpolation)"
            )
    return (None if err else {"target": ACTION_SPACE_TARGET, "key": where, "params": params}), err


def extend(a) -> int:
    doc = _json(a.export)
    try:
        meta = json.loads(a.meta)
    except ValueError as e:
        meta, err = None, [f"--meta is not JSON ({e})"]
    else:
        err = [] if isinstance(meta, dict) else ["--meta must be a JSON object"]
    if not isinstance(doc, dict):
        err.append(f"{a.export} is not a readable export.json")
    err += [f"{k}: the export's own record is not changed" for k in sorted(set(meta or {}) & set(PROTECTED))]
    if err:
        for x in err:
            print(f"export_check: {x}", file=sys.stderr)
        return 1
    doc.update(meta)
    with open(a.export, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return 0


def launch_line(dest: str, wheel: str, sha256: str) -> str:
    """The launch alpasim words for the promoted destination (s3://<bucket>/models/alpasim/alpamayo-edge/<run>).
    The weights and the data are prefixes, so the words have no --driver-weights-sha256 / --driver-data-sha256
    (scripts/driver_plugin.py refuses a pin on a prefix). Before it starts, alpamayo_edge checks their content
    against the trees digests of the export.json in the wheel, and --driver-plugin-sha256 pins the wheel."""
    return (
        f"launch alpasim --driver-plugin {dest}/{wheel} --driver-plugin-sha256 {sha256} --driver {PLUGIN_DRIVER} "
        f"--driver-weights {dest}/engines/ --driver-data {dest}/runtime/ --types '{' '.join(PLUGIN_TYPES)}'"
    )


SCENES_HINT = (
    f"add --scene-ids <the scenes of the --driver alpamayo1 run to compare with>, for example {EXAMPLE_SCENE} "
    "(AlpaSim's default NVIDIA scene)"
)


def promotion(s3: str, run_id: str, wheel: str, sha256: str) -> dict:
    """The promotion from the run's folder to models/alpasim/alpamayo-edge/<run>/ (data promote-export,
    with operator credentials only), and the launch alpasim line that comes after it (design D7,
    docs/nurec-alpasim-extras.md §6 "Exported Alpamayo"). The commands are words only: the reader puts the CLI name
    in front."""
    m = re.fullmatch(r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/.+", s3)
    dest = f"s3://{m.group(1) if m else '<artifacts-bucket>'}/{PLUGIN_PREFIX}/{run_id}"
    return {
        "note": "with operator credentials only: no role writes models/alpasim/",
        "promote": f"data promote-export {run_id}",
        "run": launch_line(dest, wheel, sha256),
        "scenes": SCENES_HINT,
    }


def _doc(v) -> dict:
    return v if isinstance(v, dict) and not v.get("_unreadable") else {}


def promote_plan(
    summary, export, run_id: str, bucket: str, existing: int, folder: str
) -> tuple[dict | None, list[str]]:
    """The verdict and the plan of data promote-export (design D7). A run passes if it is a
    SUCCEEDED --write-plugin run, the wheel and runtime/ are uploaded, the accuracy is measured, summary.json and
    export.json have the same tree digests, the engines are SM120, and the destination
    (models/alpasim/alpamayo-edge/<run>/; existing = the number of objects there) is empty. A promoted build is never
    overwritten. The source is the run's folder that the caller found (folder: PROMOTE_FOLDER of this run ID) in the
    contract bucket; the destination comes from the bucket and the run ID. The URIs in the files are only compared
    with them: the text of a file never selects where the copy goes.
    Returns (plan, reasons). If the wheel name and sha256 are readable, it returns the plan also with reasons (the
    Promoted display uses it when the destination exists)."""
    if not PROMOTE_RUN_ID.fullmatch(run_id or ""):
        return None, [f"RUN_ID {run_id!r}: the RUN_ID of a launch alpamayo-export run ({PROMOTE_RUN_ID.pattern})"]
    if not BUCKET_NAME.fullmatch(bucket or ""):
        return None, [f"bucket {bucket!r} is not an S3 bucket name"]
    m = PROMOTE_FOLDER.fullmatch(folder or "")
    if not m or run_id != m["lid"]:
        return None, [f"folder {str(folder)[:120]!r} is not the folder of the alpamayo-export run {run_id}"]
    src, dest = f"s3://{bucket}/{folder[:-1]}", f"s3://{bucket}/{PLUGIN_PREFIX}/{run_id}"
    s = _doc(summary)
    if not s:
        return None, [f"no readable {src}/summary.json: the run has not finished, or RUN_ID is wrong"]
    obj = lambda d, k: d[k] if isinstance(d.get(k), dict) else {}  # noqa: E731
    plugin, rt, eng, acc = obj(s, "plugin"), obj(s, "runtime"), obj(s, "engines"), obj(s, "accuracy")
    err = []
    if s.get("run_id") != run_id:
        err.append(f"summary.json is of run {s.get('run_id')!r}, not {run_id}")
    if s.get("status") != "SUCCEEDED":
        err.append(f"status {s.get('status')}: only a SUCCEEDED run is promoted (summary.json)")
    if s.get("write_plugin") is not True:
        err.append("not a --write-plugin run: runtime/ and the wheel stayed on the instance")
    wheel = (
        plugin.get("wheel")
        if isinstance(plugin.get("wheel"), str) and PLUGIN_WHEEL.fullmatch(plugin["wheel"])
        else None
    )
    sha = (
        plugin.get("sha256") if isinstance(plugin.get("sha256"), str) and _SHA256.fullmatch(plugin["sha256"]) else None
    )
    if not (wheel and sha):
        err.append("summary.json has no plugin wheel and sha256 of build_plugin.py's form")
    elif plugin.get("uri") != f"{src}/plugin/{wheel}":
        err.append("plugin.uri is not set: the wheel was not uploaded")
    if rt.get("uri") != f"{src}/runtime/":
        err.append("runtime.uri is not set: runtime/ was not uploaded")
    if eng.get("uri") != f"{src}/engines/sm120/":
        err.append("summary.json has no engines/sm120/ of this run")
    if acc.get("status") != "measured":
        err.append(
            f"accuracy {acc.get('status') or 'not measured'}: promote a run whose accuracy/summary.json was "
            "measured, after reviewing it"
        )
    e = _doc(export)
    trees, x86 = obj(e, "trees"), obj(e, "x86")
    digests = {}
    for name, rec in zip(PROMOTE_TREES, (eng, rt)):
        want = trees.get(name)
        if not (isinstance(want, str) and _SHA256.fullmatch(want)):
            err.append(f"export.json has no trees digest of {name}/")
        elif rec.get("sha256") != want:
            err.append(f"summary.json's {name}/ digest is not export.json's")
        else:
            digests[name] = want
    if x86.get("sm") != PLUGIN_SM:
        err.append(f"export.json x86.sm is {x86.get('sm')}, not {PLUGIN_SM} (the --types {' '.join(PLUGIN_TYPES)})")
    if existing:
        err.append(
            f"{dest}/ already holds objects (promoted, or a copy that stopped part-way): a promoted build is "
            "never overwritten"
        )
    plan = (
        None
        if not (wheel and sha)
        else {
            "run_id": run_id,
            "source": src,
            "dest": dest,
            "wheel": wheel,
            "sha256": sha,
            "engines_sha256": digests.get("engines/sm120"),
            "runtime_sha256": digests.get("runtime"),
            "accuracy": f"{src}/accuracy/summary.json",
            "launch": launch_line(dest, wheel, sha),
            "scenes": SCENES_HINT,
        }
    )
    return plan, err


def listing(text: str, prefix: str) -> dict[str, int] | None:
    """The output of aws s3api list-objects-v2 --query 'Contents[].[Key,Size]' --output text -> {path relative to
    prefix: size}. An empty listing is one line "None". Returns None if a key is outside prefix or a line is not
    readable."""
    out = {}
    for line in text.splitlines():
        if line.strip() in ("", "None"):
            continue
        key, _, size = line.rpartition("\t")
        if not key.startswith(prefix) or not size.isdigit():
            return None
        out[key[len(prefix) :]] = int(size)
    return out


def promote_tree_errors(name: str, src: dict | None, dest: dict | None, sums: bytes | None, want: str) -> list[str]:
    """Checks a copied tree (engines/sm120 or runtime): the destination has the same keys and sizes as the source, the
    sha256 of the destination's SHA256SUMS is the trees digest of export.json, and the names that SHA256SUMS lists
    (plus SHA256SUMS) are all the keys of the destination. It does not read the bytes of each file (tens of GB):
    alpamayo_edge checks the sha256 of every file against the same digest when it uses the tree
    (plugin/pai_alpamayo_edge/checks.py tree_errors)."""
    if src is None or dest is None:
        return [f"{name}/: a listing is not readable"]
    if not src:
        return [f"{name}/: nothing in the source"]
    err = []
    size = sorted(k for k in set(src) & set(dest) if src[k] != dest[k])
    for word, keys in (
        ("missing", sorted(set(src) - set(dest))),
        ("extra", sorted(set(dest) - set(src))),
        ("of another size", size),
    ):
        if keys:
            err.append(f"{name}/: {len(keys)} file(s) {word} in the destination ({', '.join(keys[:5])})")
    if sums is None:
        return err + [f"{name}/{tree_digest.NAME} is not in the destination"]
    got = hashlib.sha256(sums).hexdigest()
    if got != want:
        err.append(f"{name}/{tree_digest.NAME} in the destination has sha256 {got}, not export.json's {want}")
    listed = {
        rel for line in sums.decode("utf-8", "replace").splitlines() for _, sep, rel in [line.partition("  ")] if sep
    }
    if listed | {tree_digest.NAME} != set(dest):
        err.append(f"{name}/: the destination's files are not the ones {tree_digest.NAME} lists")
    return err


def summary(a) -> int:
    exp = _json(a.export) or {}
    acc = (_json(a.accuracy) or {}) if a.accuracy else None
    native = exp.get("native") or {}
    trees = exp.get("trees") or {}
    wheel = os.path.basename(a.wheel) if a.wheel else None
    uploaded = bool(wheel) and a.plugin_uploaded == "1"
    exported = (acc or {}).get("exported") or {}
    ok = (
        exp.get("status") == "passed"
        and a.upload_ok == "1"
        and native.get("status") == "built"
        and bool(wheel)
        and (acc is None or (acc.get("status") == "measured" and exported.get("status") == "measured"))
        and (a.write_plugin != "1" or uploaded)
    )
    doc = {
        "run_id": a.run_id,
        "status": "SUCCEEDED" if ok else "INCOMPLETE",
        "onnx": f"{a.s3}/onnx/",
        "onnx_sha256": (exp.get("onnx") or {}).get("sha256"),
        "export": exp.get("status"),
        "checkpoint": exp.get("checkpoint"),
        "edge_llm": exp.get("edge_llm"),
        "native": {"status": native.get("status", "not_built"), "error": native.get("error")},
        "engines": (
            {"uri": f"{a.s3}/engines/sm120/", "sha256": trees["engines/sm120"]} if trees.get("engines/sm120") else None
        ),
        "runtime": (
            {
                "sha256": trees["runtime"],
                "uri": f"{a.s3}/runtime/" if uploaded else None,
                "note": None if uploaded else "on the instance only (WRITE_PLUGIN=0, design D10)",
            }
            if trees.get("runtime")
            else None
        ),
        "plugin": None
        if not wheel
        else {"wheel": wheel, "sha256": a.wheel_sha256, "uri": f"{a.s3}/plugin/{wheel}" if uploaded else None},
        "write_plugin": a.write_plugin == "1",
        "accuracy": None
        if acc is None
        else {
            "status": acc.get("status"),
            "n_clips": acc.get("n_clips"),
            "n_measured": acc.get("n_measured"),
            "exported": exported.get("status"),
            "file": f"{a.s3}/accuracy/summary.json",
        },
        "upload_ok": a.upload_ok == "1",
        "licence_note": exp.get("licence_note"),
    }
    if uploaded:
        doc["promotion"] = promotion(a.s3, a.run_id, wheel, a.wheel_sha256)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print(doc["status"])
    return 0


def _say(err: list[str]) -> int:
    for x in err:
        print(f"export_check: {x}", file=sys.stderr)
    return 1 if err else 0


def promote_plan_main(a) -> int:
    """Prints promote_plan as KEY=value lines for bin/promote-export.sh. Only values with a checked form go out."""
    plan, err = promote_plan(_json(a.summary), _json(a.export), a.run_id, a.bucket, a.existing, a.folder)
    if err or plan is None:
        return _say(err or ["no plan"])
    for k in ("source", "dest", "wheel", "sha256", "engines_sha256", "runtime_sha256", "accuracy", "launch", "scenes"):
        print(f"{'WHEEL_SHA256' if k == 'sha256' else k.upper()}={plan[k]}")
    return 0


def promote_check_main(a) -> int:
    def text(path):
        try:
            with open(path, encoding="utf-8") as f:
                return f.read()
        except OSError:
            return None

    try:
        with open(a.sums, "rb") as f:
            sums = f.read()
    except OSError:
        sums = None
    src, dest = (text(a.source), text(a.dest))
    err = promote_tree_errors(
        a.name,
        None if src is None else listing(src, a.source_prefix),
        None if dest is None else listing(dest, a.dest_prefix),
        sums,
        a.digest,
    )
    if not err:
        print(f"{a.name}/: {len(listing(dest, a.dest_prefix))} files, as the source and {tree_digest.NAME} list them")
    return _say(err)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    for k in ("onnx", "log", "time", "checkpoint-config", "base-config", "meta", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--options", default="")
    p = sub.add_parser("action-space")
    p.add_argument("--config", required=True)
    p = sub.add_parser("extend")
    p.add_argument("--export", required=True)
    p.add_argument("--meta", required=True)
    p = sub.add_parser("summary")
    for k in ("run-id", "s3", "export", "upload-ok", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--accuracy")
    p.add_argument("--write-plugin", choices=("0", "1"), default="0")
    p.add_argument("--plugin-uploaded", choices=("0", "1"), default="0")
    p.add_argument("--wheel")
    p.add_argument("--wheel-sha256")
    p = sub.add_parser("promote-plan")
    for k in ("summary", "export", "run-id", "bucket", "folder"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--existing", type=int, required=True)
    p = sub.add_parser("promote-check")
    for k in ("name", "source", "source-prefix", "dest", "dest-prefix", "sums", "digest"):
        p.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "action-space":
        spec, err = action_space(_json(a.config))
        for x in err:
            print(f"export_check: {x}", file=sys.stderr)
        if spec is not None:
            print(json.dumps(spec, sort_keys=True))
        return 0 if spec is not None else 1
    return {
        "check": check,
        "extend": extend,
        "summary": summary,
        "promote-plan": promote_plan_main,
        "promote-check": promote_check_main,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

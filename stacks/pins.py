"""The reader of the pinned supply chain values (pins/). Do not write values here: they live only in the files of
pins/, which Dependabot can read.

  pins/pins.toml                 git commits, HF revisions, tools, apt, file sha256 values, other values, and the
                                 references to the files below
  pins/images/{public,ngc}/Dockerfile   images (FROM <image>:<tag>@sha256:<digest> AS <name>; never built)
  pins/pip/<set>/requirements.txt    the == list for each place that installs with pip (.python-version is the
                                     Python of the set)
  pins/npm/package.json          the npm tools
  pins/cache.json, compose.json  the content of the shared cache and the compose policy of the desktop (a value
                                 "pin:<name>" points to the files above)
  pins/ci.toml                   the tools that only the CI workflows download (.github/workflows/); the format of
                                 pins.toml
  pins/datasets/<source>.json    the release index of a fetched dataset: {"scenes": {<scene ID>: {"manifest_sha256",
                                 ...}}}, written by its adapter's helper (never by hand). Its pin
                                 <SOURCE>_INDEX_SHA256 (kind file) is the sha256 of its canonical JSON without the
                                 note keys, so a note-only edit keeps it; DATASET_INDEXES renders that JSON, which the
                                 PhysicalAiAutoIngest deploy puts beside pipeline/ingest/pins.env for the import job

The stacks read the constants below (their names and types are stable). The runners get pins.env from env_file()
(PIN_<name>='<value>'). GENERATED: the generated files that PhysicalAiAutoBase puts in scripts/; LAKE_GENERATED: those
beside pipeline/ingest/pins.env, for the data-lake fill (bash reads one with python3 stacks/pins.py <key>). The
workflows read the pins of ci.toml with python3 stacks/pins.py ci.env: they are not in pins.env and not in its
PIN_SOURCE_SHA256, so a change there needs no deploy. records(): one (name, kind, value, location, Dependabot
ecosystem, origin) for each pin; pai pins reads it. stale(): whether a deployed copy
of pins.env (COPIES) differs from the checkout in a pin that its readers use (python3 stacks/pins.py stale <key>), or
in a generated file next to it that they read (BESIDE; python3 stacks/pins.py beside <key> names them).
Standard library only (bin/ and the tests load it by path). To change a value: docs/pinned-dependencies.md
"""

import ast
import collections
import functools
import hashlib
import json
import os
import re
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_PINS = _ROOT / "pins"
# The pins of the CI workflows only (meta scope "ci"): no runner reads them
CI_TOML = "ci.toml"

# One pin. source: where the value is written (<path from the repository root>:<line>). ecosystem: the Dependabot
# ecosystem that updates it (None if there is none). meta: its origin (repo, type, file, url, tag; ref for a reference).
Record = collections.namedtuple("Record", "name kind value source ecosystem meta")

_FROM = re.compile(
    r"FROM (?P<repo>[^\s:@]+):(?P<tag>[^\s:@]+)@(?P<digest>sha256:[0-9a-f]{64}) AS (?P<name>[a-z][a-z0-9_]*)"
)
_REQ = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?P<extras>\[[A-Za-z0-9_,.-]+\])?==(?P<version>[A-Za-z0-9.+!_-]+)"
)
_TEMPLATE = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")
_NAME = re.compile(r"[A-Z][A-Z0-9_]*")
# A release index of pins/datasets/: its file name, a scene ID, a manifest sha256
_INDEX_FILE = re.compile(r"[a-z0-9][a-z0-9-]*\.json")
_SCENE_ID = re.compile(r"[0-9A-Za-z][0-9A-Za-z_.-]{0,127}")
_SHA = re.compile(r"[0-9a-f]{64}")


def _rel(path: Path, line: int) -> str:
    return f"{path.relative_to(_ROOT).as_posix()}:{line}"


def _norm(pkg: str) -> str:
    return re.sub(r"[-_.]+", "-", pkg).lower()


def _images() -> dict[str, dict]:
    """The FROM lines of images/*/Dockerfile. Name (the AS name in upper case) -> repo, tag, digest, ref, source,
    ecosystem."""
    out = {}
    for path in sorted((_PINS / "images").glob("*/Dockerfile")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line.startswith("#"):
                continue
            m = _FROM.fullmatch(line.strip())
            if not m:
                raise ValueError(f"{_rel(path, n)}: not FROM <image>:<tag>@sha256:<digest> AS <name>")
            name = m["name"].upper()
            if name in out:
                raise ValueError(f"{_rel(path, n)}: {m['name']} twice")
            out[name] = {**m.groupdict(), "ref": f"{m['repo']}:{m['tag']}@{m['digest']}", "source": _rel(path, n)}
    return out


def _sets() -> dict[str, dict]:
    """pip/<set>/requirements.txt. Set name -> lines ([(line, requirement)]), options (--index-url and others),
    python, path."""
    out = {}
    for d in sorted(p for p in (_PINS / "pip").iterdir() if p.is_dir()):
        path = d / "requirements.txt"
        lines, options = [], {}
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            s = line.split(" #", 1)[0].strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("--"):
                opt, val = s.split(None, 1)
                options[opt] = (val, n)
            elif _REQ.fullmatch(s):
                lines.append((n, s))
            else:
                raise ValueError(f"{_rel(path, n)}: not <package>==<version>")
        if not lines:
            raise ValueError(f"{_rel(path, 1)}: no requirement")
        out[d.name] = {
            "path": path,
            "lines": lines,
            "options": options,
            "python": (d / ".python-version").read_text(encoding="utf-8").strip(),
        }
    return out


def _npm() -> dict[str, tuple[str, int]]:
    path = _PINS / "npm/package.json"
    text = path.read_text(encoding="utf-8")
    deps = json.loads(text)["dependencies"]
    lines = text.splitlines()
    return {pkg: (ver, next(i for i, l in enumerate(lines, 1) if f'"{pkg}":' in l)) for pkg, ver in deps.items()}


def _no_notes(obj):
    """obj without the note keys of a JSON file of pins/ (_comment, _<topic>_comment), at any depth."""
    if isinstance(obj, dict):
        return {k: _no_notes(v) for k, v in obj.items() if not (k.startswith("_") and k.endswith("comment"))}
    if isinstance(obj, list):
        return [_no_notes(v) for v in obj]
    return obj


def _canonical(doc) -> str:
    """The canonical JSON of a release index without its note keys: its pin is the sha256 of these bytes
    (containers/dataset_import/dataset_origin.py index_sha256 has the same rule)."""
    return json.dumps(_no_notes(doc), sort_keys=True, separators=(",", ":"))


def _indexes() -> dict[str, dict]:
    """pins/datasets/*.json, the release indexes: file name -> its document without notes. ValueError for a file
    that is not {"scenes": {<scene ID>: {"manifest_sha256": <64 hex>, ...: <text>}}} with at least one scene."""
    out = {}
    folder = _PINS / "datasets"
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else ():
        rel = path.relative_to(_ROOT).as_posix()
        try:
            doc = _no_notes(json.loads(path.read_text(encoding="utf-8")))
        except ValueError:
            raise ValueError(f"{rel}: not JSON") from None
        # A document or scenes that is not an object (a number, a list) is refused here, never a TypeError below
        scenes = doc.get("scenes") if isinstance(doc, dict) else None
        if not (_INDEX_FILE.fullmatch(path.name) and isinstance(doc, dict) and set(doc) == {"scenes"}) or not (
            isinstance(scenes, dict) and scenes
        ):
            raise ValueError(f"{rel}: a file name of [a-z0-9-] with one key scenes, a map of scene ID -> its pins")
        for k, v in scenes.items():
            if not (
                _SCENE_ID.fullmatch(k)
                and isinstance(v, dict)
                and all(isinstance(x, str) for x in v.values())
                and _SHA.fullmatch(v.get("manifest_sha256", ""))
            ):
                raise ValueError(f"{rel}: {k[:60]!r}: a scene ID with {{manifest_sha256: <64 hex>, ...: <text>}}")
        out[path.name] = doc
    return out


def _index_pin(fname: str) -> str:
    """The pin name of a release index (argoverse2.json -> ARGOVERSE2_INDEX_SHA256)."""
    return fname.removesuffix(".json").replace("-", "_").upper() + "_INDEX_SHA256"


def _set_name(name: str) -> str:
    """Set name -> its constant name (ingest-qc -> INGEST_QC_PIP)."""
    return name.replace("-", "_").upper() + "_PIP"


def _load() -> tuple[dict[str, Record], list[dict], dict[str, dict], dict[str, dict]]:
    images, sets, npm = _images(), _sets(), _npm()
    recs: dict[str, Record] = {}

    def add(r: Record) -> None:
        if not _NAME.fullmatch(r.name) or r.name in recs:
            raise ValueError(f"{r.source}: pin name {r.name!r} is not unique or not NAME")
        recs[r.name] = r

    def docker(img: dict) -> str | None:
        """The NGC images are in no Dependabot block (pipeline_cli/lib/pins.py NOT_DEPENDABOT)."""
        return None if img["source"].startswith("pins/images/ngc/") else "docker"

    for name, img in images.items():
        add(Record(name, "image", img["ref"], img["source"], docker(img), {}))
    for sname, s in sets.items():
        add(
            Record(
                _set_name(sname),
                "pip",
                [req for _, req in s["lines"]],
                _rel(s["path"], s["lines"][0][0]),
                "pip",
                {"set": sname, "options": {k: v for k, (v, _) in s["options"].items()}, "python": s["python"]},
            )
        )

    def ref(name: str, spec: str) -> tuple[str, str, str | None]:
        """Reference -> (value, location, ecosystem)."""
        kind, _, rest = spec.partition(":")
        if kind == "pip":
            sname, _, pkg = rest.partition(":")
            s = sets[sname]
            if pkg.startswith("--"):
                val, n = s["options"][pkg]
                return val, _rel(s["path"], n), "pip"
            whole = pkg.endswith("==")
            for n, req in s["lines"]:
                m = _REQ.fullmatch(req)
                if _norm(m["name"]) == _norm(pkg.removesuffix("==")):
                    return (req if whole else m["version"]), _rel(s["path"], n), "pip"
        elif kind == "image":
            iname, _, part = rest.partition(":")
            img = images[iname.upper()]
            return img[part], img["source"], docker(img)
        elif kind == "npm":
            ver, n = npm[rest]
            return ver, _rel(_PINS / "npm/package.json", n), "npm"
        raise ValueError(f"pins/: {name} = {spec!r} names nothing")

    gated = []
    for fname, scope in (("pins.toml", {}), (CI_TOML, {"scope": "ci"})):
        toml_path = _PINS / fname
        text = toml_path.read_text(encoding="utf-8")
        data = tomllib.loads(text)
        at = {}  # name -> line in the file
        for n, line in enumerate(text.splitlines(), 1):
            m = re.match(r"([A-Z][A-Z0-9_]*)\s*=", line) or re.match(r"\[[a-z]+\.([A-Z][A-Z0-9_]*)\]", line)
            if m:
                at.setdefault(m[1], n)
        gated += data.pop("hf_gated", [])
        for kind, table in data.items():
            for name, v in table.items():
                src = _rel(toml_path, at[name])
                if isinstance(v, dict) and "value" not in v:  # a map such as file name -> sha256
                    add(Record(name, kind, dict(v), src, None, dict(scope)))
                    continue
                meta = {**scope, **({k: x for k, x in v.items() if k != "value"} if isinstance(v, dict) else {})}
                val = v["value"] if isinstance(v, dict) else v
                eco = None
                if isinstance(val, str) and re.match(r"(pip|image|npm):", val):
                    meta["ref"] = val
                    val, src, eco = ref(name, val)
                add(Record(name, kind, val, src, eco, meta))

    for fname, doc in _INDEXES.items():
        sha = hashlib.sha256(_canonical(doc).encode("utf-8")).hexdigest()
        meta = {"file": fname, "index": True, "scenes": len(doc["scenes"])}
        add(Record(_index_pin(fname), "file", sha, f"pins/datasets/{fname}:1", None, meta))

    def expand(s):
        return _TEMPLATE.sub(lambda m: recs[m[1]].value, s) if isinstance(s, str) else s

    for name, r in recs.items():
        if r.kind != "pip":
            recs[name] = r._replace(value=expand(r.value), meta={k: expand(x) for k, x in r.meta.items()})
    return recs, gated, images, sets


_INDEXES = _indexes()
_RECS, _GATED, _IMAGES, _SETS = _load()
# The release indexes as the import job reads them (stacks/ingest_stack.py puts each one beside pipeline/ingest/
# pins.env): file name -> its canonical JSON, whose sha256 is the pin <SOURCE>_INDEX_SHA256
DATASET_INDEXES = {fname: functools.partial(_canonical, doc) for fname, doc in _INDEXES.items()}


def value(name: str):
    """The value of a pin (the name in pins/)."""
    return _RECS[name].value


def _repo(name: str) -> str:
    return _RECS[name].meta["repo"]


def _pip(name: str) -> list[str]:
    """The constant of a set. A requirement with [extras] gets single quotes for the shell, because pip_install puts
    it in a command as it is."""
    return [f"'{r}'" if "[" in r else r for r in value(_set_name(name))]


# --- Base images (Public ECR) ---
PYTHON_312_SLIM = value("PYTHON_312_SLIM")
UBUNTU_2204 = value("UBUNTU_2204")

# --- pip install at job start (pinned versions) ---
BOTO3 = value("BOTO3")
INGEST_QC_PIP = _pip("ingest-qc")
INGEST_SPLIT_PIP = _pip("ingest-split")
INGEST_CAPTION_PIP = _pip("ingest-caption")
ANON_PIP = _pip("anon")
ANON_NODEPS_PIP = _pip("anon-nodeps")
ANON_SELFTEST_REF = value("ANON_SELFTEST_REF")
ANON_SELFTEST_SHA256 = {
    _RECS[n].meta["file"]: value(n) for n in ("ANON_SELFTEST_FACE_SHA256", "ANON_SELFTEST_LP_SHA256")
}
ANON_MODEL_SHA256 = {_RECS[n].meta["file"]: value(n) for n in ("ANON_FACE_SHA256", "ANON_LP_SHA256")}
INGEST_RECORDING_PIP = _pip("ingest-recording")
TORCH_CPU_INDEX_URL = value("TORCH_CPU_INDEX_URL")
NCORE_TORCH_PIP = _pip("ncore-torch")
INGEST_NCORE_PIP = _pip("ingest-ncore")
DATASET_IMPORT_PIP = _pip("dataset-import")
# NCore's nuScenes converter in the dataset import job (pai data import nuscenes --ncore; IMPORT_NCORE_SET)
NCORE_NUSCENES_PIP = _pip("ncore-nuscenes")
# NCore's Argoverse 2 converter in the dataset import job (pai data import argoverse2 --ncore; IMPORT_NCORE_SET)
NCORE_AV2_PIP = _pip("ncore-av2")
# NCore's PhysicalAI-AV converter in the dataset import job (pai data import physicalai-av --ncore; IMPORT_NCORE_SET)
NCORE_PAI_PIP = _pip("ncore-pai")
LINEAGE_PIP = _pip("lineage")
TRACKING_PIP = _pip("tracking")
TRACKING_NODEPS_PIP = _pip("tracking-nodeps")
HF_HUB_VERSION = value("HF_HUB_VERSION")
HF_CLI_CLICK_VERSION = value("HF_CLI_CLICK_VERSION")

# --- Hugging Face models (search Stage 4, captions Stage 3b) ---
HF_MODELS = {_repo(n): value(n) for n in ("EMBED_MODEL_REVISION", "CAPTION_MODEL_REVISION", "MINILM_REVISION")}
EMBED_MODEL_ID = _repo("EMBED_MODEL_REVISION")
CAPTION_MODEL_ID = _repo("CAPTION_MODEL_REVISION")
EMBED_TEXT_FILES = value("EMBED_TEXT_FILES")
BERT_BASE_UNCASED = (_repo("BERT_REV"), value("BERT_REV"), value("BERT_CONFIG_SHA256"))
QWEN3GUARD = (_repo("QWEN3GUARD_REV"), value("QWEN3GUARD_REV"))
WAN22_VAE = (_repo("WAN_VAE_REV"), value("WAN_VAE_REV"), _RECS["WAN_VAE_REV"].meta["file"])
QWEN3_VL = (_repo("QWEN3_VL_REV"), value("QWEN3_VL_REV"))
QWEN3_VL_2B = (_repo("QWEN3_VL_2B_REV"), value("QWEN3_VL_2B_REV"))
EDGE_LLM_CUDA = value("CUDA_CTK_VERSION")
EDGE_LLM_CUDA_APT = value("CUDA_APT_VERSION")
EDGE_LLM_CURAND_APT = value("CURAND_APT_VERSION")
EDGE_LLM_TENSORRT = value("TENSORRT_VERSION")
EDGE_LLM_TENSORRT_APT = value("TENSORRT_APT_VERSION")
EDGE_LLM_CUTE_DSL = (_RECS["CUTE_DSL_SHA256"].meta["file"], value("CUTE_DSL_SHA256"))

# --- launch nurec-render ---
HARMONIZER_REF = value("HARMONIZER_REF")
HARMONIZER_WEIGHTS = (
    _repo("HARMONIZER_HF_REV"),
    value("HARMONIZER_HF_REV"),
    _RECS["HARMONIZER_HF_REV"].meta["file"],
    value("HARMONIZER_SHA256"),
)
COSMOS_PREDICT2_T2I = (_repo("COSMOS_T2I_REV"), value("COSMOS_T2I_REV"))
HARMONIZER_IMAGE = value("HARMONIZER_IMAGE")

# --- Hugging Face datasets ---
HF_DATASETS = {_repo(n): value(n) for n in ("HF_DATASET_REV", "PAI_HF_DATASET_REV", "MAP_DATASET_REV")}

# --- The verifier of the Stage 5 quality gate (the attribute check of scripts/quality_gate.py) and the models that
# caption the pipeline's data (Stage 3b, the Curator captions, launch cosmos3-caption). family (a meta field of [hf]):
# the model lineage. quality_gate.py records the verifier's family and warns when a captioner has it, because a
# verifier of the same family shares the blind spots of the models that made or described the data ---
ATTRIBUTE_PIN = "R2_REV"
CAPTION_PINS = ("CAPTION_MODEL_REVISION", "R2_REV", "COSMOS3_NANO_REV")


def verifier_env() -> dict[str, str]:
    """pins.env names of the attribute check's verifier: its model (the repo of ATTRIBUTE_PIN; its revision comes from
    the cache manifest, pinned_rev), its family and the captioners' families (space-separated)."""
    family = {n: _RECS[n].meta.get("family") for n in (ATTRIBUTE_PIN, *CAPTION_PINS)}
    missing = sorted(n for n, f in family.items() if not f)
    if missing:
        raise ValueError(
            f'pins/pins.toml: {", ".join(missing)} need family = "<lineage>" (stacks/pins.py ATTRIBUTE_PIN, '
            "CAPTION_PINS)"
        )
    return {
        "PIN_ATTRIBUTE_MODEL_ID": _repo(ATTRIBUTE_PIN),
        "PIN_ATTRIBUTE_MODEL_FAMILY": family[ATTRIBUTE_PIN],
        "PIN_CAPTION_FAMILIES": " ".join(sorted({family[n] for n in CAPTION_PINS})),
    }


# --- The rollout judge (scripts/rollout_judge/, launch rollout-judge): its model and family, and the Policies that it
# judges. POLICY_PINS: each built-in AlpaSim driver (stacks/sfn_runner/stages.py DRIVER_TYPES) -> the pin of its weights;
# a driver without a pin (vavam) or a plugin is of an unknown family. The judge warns same-family-as-policy for a
# Policy of its own family, and its agreement check scores each family apart ---
JUDGE_PIN = "R2_REV"
POLICY_PINS = {
    "alpamayo1": "A1_REV",
    "alpamayo1_5": "A15_REV",
    "alpamayo1_5_1cam": "A15_REV",
    "alpamayo1_5_cfg_guidance": "A15_REV",
    "alpamayo2": "A2S_REV",
    "alpamayo2_edge": "A2E_REV",
    "alpamayo2_edge_1cam": "A2E_REV",
}


def judge_env() -> dict[str, str]:
    """pins.env names of the rollout judge: its model (the repo of JUDGE_PIN; the revision comes from the cache
    manifest, pinned_rev), its family, and driver=family of each POLICY_PINS driver whose pin has a family."""
    fam = _RECS[JUDGE_PIN].meta.get("family")
    if not fam:
        raise ValueError(f'pins/pins.toml: {JUDGE_PIN} needs family = "<lineage>" (stacks/pins.py JUDGE_PIN)')
    pairs = [f"{d}={_RECS[p].meta['family']}" for d, p in sorted(POLICY_PINS.items()) if _RECS[p].meta.get("family")]
    return {
        "PIN_ROLLOUT_JUDGE_MODEL_ID": _repo(JUDGE_PIN),
        "PIN_ROLLOUT_JUDGE_FAMILY": fam,
        "PIN_POLICY_FAMILIES": " ".join(pairs),
    }


def _gated(e: dict) -> dict:
    r = _RECS[e["pin"]]
    out = {
        "repo": r.meta["repo"],
        "type": r.meta.get("type", "model"),
        "revision": r.value,
        "licence": e["licence"],
        "payload": e["payload"],
    }
    return {**out, **{k: e[k] for k in ("used_by", "only") if k in e}}


# --- The licence acceptance check of the gated HF repositories (scripts/hf_access.py; PhysicalAiAutoBase uploads it as
# code/scripts/hf_gated.json) ---
HF_GATED = [_gated(e) for e in _GATED]

# --- Search and caption runners ---
TORCH_INDEX_URL = value("TORCH_INDEX_URL")
TORCH_PIP = _pip("torch")
TRANSFORMERS = value("TRANSFORMERS")
EMBED_PIP = _pip("embed")
S3VECTORS_PIP = _pip("s3vectors")
CAPTION_PIP = _pip("caption")


def runtime_env(component: str) -> dict[str, str]:
    """The pinned values for the runners (run_embed.sh, run_query.sh, run_caption.sh).

    The stacks put the same values in pipeline/<component>/pins.env (BucketDeployment) and in the environment of
    the Batch jobs. A runner fails without PIN_* (it continues unpinned only with ALLOW_UNPINNED=1).
    """
    common = {"PIN_TORCH_INDEX_URL": TORCH_INDEX_URL, "PIN_TORCH_PIP": " ".join(TORCH_PIP)}
    if component == "search":
        return {
            **common,
            "PIN_EMBED_MODEL_ID": EMBED_MODEL_ID,
            "PIN_EMBED_MODEL_REVISION": HF_MODELS[EMBED_MODEL_ID],
            "PIN_EMBED_PIP": " ".join(EMBED_PIP),
            "PIN_S3VECTORS_PIP": " ".join(S3VECTORS_PIP),
        }
    if component == "ingest":
        return {
            **common,
            "PIN_CAPTION_MODEL_ID": CAPTION_MODEL_ID,
            "PIN_CAPTION_MODEL_REVISION": HF_MODELS[CAPTION_MODEL_ID],
            "PIN_CAPTION_PIP": " ".join(CAPTION_PIP),
        }
    raise ValueError(component)


def _all_env() -> dict[str, str]:
    """Every pin of pins/ as PIN_<name>, except the file name maps, the locks and the CI pins. A list becomes
    space-separated. Includes the values of runtime_env(), verifier_env() and judge_env()."""
    out = {}
    for r in _RECS.values():
        if r.kind == "lock" or isinstance(r.value, dict) or r.meta.get("scope") == "ci":
            continue
        out["PIN_" + r.name] = " ".join(r.value) if isinstance(r.value, list) else r.value
    for c in ("search", "ingest"):
        for k, v in runtime_env(c).items():
            if out.setdefault(k, v) != v:
                raise ValueError(f"{k}: runtime_env({c!r}) differs from pins/")
    for k, v in verifier_env().items():
        if out.setdefault(k, v) != v:
            raise ValueError(f"{k}: verifier_env() is also a pin of pins/")
    for k, v in judge_env().items():
        if out.setdefault(k, v) != v:
            raise ValueError(f"{k}: judge_env() is also a pin of pins/")
    return out


def env() -> dict[str, str]:
    """The names and values of PIN_* in pins.env (env_file() adds PIN_SOURCE_SHA256 and PIN__END)."""
    return _all_env()


def ci_env() -> dict[str, str]:
    """The CI pins (pins/ci.toml) as PIN_<name>: the workflows read them with python3 stacks/pins.py ci.env."""
    return {"PIN_" + r.name: r.value for r in _RECS.values() if r.meta.get("scope") == "ci"}


# A Dockerfile's parser directive looks like a comment but changes the build: it stays in _content()
_DIRECTIVE = re.compile(r"#\s*(syntax|escape|check)\s*=", re.I)
# A heredoc (<<EOF, <<-EOF, <<"EOF"), also on a continued line of a RUN, COPY or ADD: a body line that starts with # is
# content (#!/bin/sh, a shell comment that set -x prints), so a Dockerfile with << on a line that is not a comment
# counts with all its bytes
_HEREDOC = re.compile(r"^(?![ \t]*#).*<<", re.M)


def _content(name: str, data: bytes) -> bytes:
    """The part of a file of pins/ that can change a value, so that a comment-only change needs no deploy: a TOML
    file as its parsed data, a JSON file without its note keys, a requirements file or a Dockerfile without its
    full-line comments (a Dockerfile keeps its parser directives, and a line after a continued line stays). A
    Dockerfile with a heredoc, any other file, or one that does not parse counts with all its bytes."""
    try:
        text = data.decode("utf-8")
        if name.endswith(".toml"):
            return json.dumps(tomllib.loads(text), sort_keys=True, default=str).encode()
        if name.endswith(".json"):
            return json.dumps(_no_notes(json.loads(text)), sort_keys=True).encode()
        if name.endswith(".txt") or (name == "Dockerfile" and not _HEREDOC.search(text)):
            kept: list[str] = []
            for line in text.splitlines():
                s = line.lstrip()
                after = bool(kept) and kept[-1].rstrip().endswith("\\")
                if s.startswith("#") and not after and not (name == "Dockerfile" and _DIRECTIVE.match(s)):
                    continue
                kept.append(line)
            return "\n".join(kept).encode()
    except ValueError:  # UnicodeDecodeError, json.JSONDecodeError and tomllib.TOMLDecodeError are ValueErrors
        pass
    return data


def source_sha256() -> str:
    """The sha256 of the files of pins/ (in path order) that reach pins.env: all but ci.toml, each by its _content(),
    so a change of comments only keeps it. It compares the PIN_SOURCE_SHA256 of a deployed pins.env with the
    checkout (stale())."""
    h = hashlib.sha256()
    for p in sorted(
        p
        for p in _PINS.rglob("*")
        if p.is_file()
        and p.name != ".DS_Store"
        and "__pycache__" not in p.parts
        and p.relative_to(_PINS).as_posix() != CI_TOML
    ):
        data = p.read_bytes()
        h.update(p.relative_to(_PINS).as_posix().encode() + b"\0" + _content(p.name, data) + b"\0")
    return h.hexdigest()


def env_file(env: dict[str, str] | None = None) -> str:
    """Writes the pins in a form that bash can source. The values come from pins/ only, in single quotes as a safety
    measure.

    With env, only those names (runtime_env()). Without it, all of env(), PIN_SOURCE_SHA256 and a last line
    PIN__END=1 (the runners use this line to make sure that they read the whole file)."""
    full = env is None
    lines = ["# Generated file (stacks/pins.py). Do not edit it: a deploy overwrites it."]
    for k, v in (_all_env() | {"PIN_SOURCE_SHA256": source_sha256()} if full else env).items():
        assert re.fullmatch(r"PIN_[A-Z0-9_]+", k) and "'" not in v and "\n" not in v, k
        lines.append(f"{k}='{v}'")
    return "\n".join(lines + (["PIN__END=1"] if full else [])) + "\n"


def records() -> list[Record]:
    """Every pin: pins/, and the requirements*.txt and pyproject.toml at the repository root that Dependabot reads
    where they are."""
    out = list(_RECS.values())
    for rel in ("requirements.txt", "requirements-dev.txt"):
        path = _ROOT / rel
        reqs = [
            (n, s.split("#", 1)[0].strip())
            for n, s in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if _REQ.fullmatch(s.split("#", 1)[0].strip())
        ]
        if reqs:
            out.append(
                Record(
                    _set_name("root-" + rel.removesuffix(".txt")),
                    "pip",
                    [s for _, s in reqs],
                    _rel(path, reqs[0][0]),
                    "pip",
                    {},
                )
            )
    path = _ROOT / "pyproject.toml"
    deps = [d for d in tomllib.loads(path.read_text(encoding="utf-8"))["project"]["dependencies"] if _REQ.fullmatch(d)]
    n = next(i for i, l in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if "dependencies" in l)
    out.append(Record("PYPROJECT_PIP", "pip", deps, _rel(path, n), "pip", {}))
    return out


# --- The patches that always apply to the pinned AlpaSim commit (scripts/patches/) ---
ALPASIM_PATCH_BASE = value("ALPASIM_PATCHES_BASE")
ALPASIM_PATCHES = tuple(value("ALPASIM_PATCHES"))


def pip_install(pkgs: list[str], no_deps: bool = False, index_url: str | None = None) -> str:
    """A pip install of pinned versions, for a shell command. Use only the constants above; those with [extras] have
    quotes already. no_deps=True installs no dependencies (ANON_NODEPS_PIP). index_url: install from that index only
    (TORCH_CPU_INDEX_URL)."""
    return (
        "pip install -q "
        + (f"--index-url {index_url} " if index_url else "")
        + ("--no-deps " if no_deps else "")
        + " ".join(pkgs)
    )


def _resolve(x):
    """In the JSON of pins/, replaces "pin:<name>" with its value and "pin:<name>:<part>" with that part (for an
    image: image = <repo>:<tag>, digest, tag; else the origin's repo, type and others). Dictionary keys too. In models,
    {"pin": <name>} becomes repo_id, repo_type and revision."""
    if isinstance(x, dict):
        if isinstance(x.get("pin"), str):
            r, rest = _RECS[x["pin"]], {k: v for k, v in x.items() if k != "pin"}
            head = {"repo_id": r.meta["repo"], "repo_type": r.meta.get("type", "model")}
            gated = {"gated": rest.pop("gated")} if "gated" in rest else {}
            return {**head, **gated, "revision": r.value, **_resolve(rest)}
        return {_resolve(k): _resolve(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_resolve(v) for v in x]
    if isinstance(x, str) and x.startswith("pin:"):
        name, _, part = x[4:].partition(":")
        if not part:
            return value(name)
        if name in _IMAGES:
            img = _IMAGES[name]
            return {"image": f"{img['repo']}:{img['tag']}", "digest": img["digest"], "tag": img["tag"]}[part]
        r = _RECS[name]
        return r.meta.get(part, "model" if (r.kind, part) == ("hf", "type") else None) or _missing(x)
    return x


def _missing(x: str):
    raise ValueError(f"pins/: {x} names nothing")


LAKE = "lake"  # the section of pins/cache.json for the data-lake side of the cache fill


def _cache_json() -> dict:
    return json.loads((_PINS / "cache.json").read_text(encoding="utf-8"))


def cache_manifest() -> dict:
    """The content of the shared cache of the GPU side: pins/cache.json without its lake section, with its references
    resolved, and images.scenario is scenario_image() (s3://<artifacts-bucket>/code/scripts/cache_manifest.json)."""
    out = _resolve({k: v for k, v in _cache_json().items() if k != LAKE})
    out["images"]["scenario"] = scenario_image()
    return out


# --- The images that a fill builds from files of this repository: the caption image of Stage 3b (images.caption of
# the lake section of pins/cache.json; the data-lake fill) and the scenario preview image (images.scenario; the
# GPU-side fill). Each fill builds its image from these files (build context name -> repository path) and pushes it
# only to the account's private ECR repository. CAPTION_IMAGE_PINS: the pins that the caption build reads, its build
# args PIN_<name>; one of them is CAPTION_IMAGE_GROUP, the CUDA group of its framework environment ---
CAPTION_IMAGE_REPO = "pai-auto/cache/caption"
CAPTION_IMAGE_GROUP = value("CAPTION_IMAGE_GROUP")
CAPTION_IMAGE_FILES = {
    "caption.Dockerfile": "containers/curation/caption.Dockerfile",
    "text_guard.sh": "scripts/cosmos3/text_guard.sh",
    "text_guard.py": "scripts/cosmos3/text_guard.py",
}
SCENARIO_IMAGE_REPO = "pai-auto/cache/scenario"
# The GPU-side fill reads them from code/scripts/ (PhysicalAiAutoBase uploads scripts/), so each name is its path
# under scripts/scenario/
SCENARIO_IMAGE_FILES = {
    "Dockerfile": "scripts/scenario/Dockerfile",
    "requirements.txt": "scripts/scenario/requirements.txt",
}


def _image_args(entry: dict, name: str) -> dict:
    args = entry["args"]
    bad = sorted(k for k, v in args.items() if not (k.startswith("PIN_") and k[4:] in _RECS and v == "pin:" + k[4:]))
    if bad:
        raise ValueError(f'pins/cache.json: {name} image args {", ".join(bad)}: each is "PIN_<NAME>": "pin:<NAME>"')
    stages = entry.get("stages") or {}
    if any(a not in args or a[4:] not in _IMAGES for a in stages.values()):
        raise ValueError(f"pins/cache.json: each stage of the {name} image takes an image pin of its args")
    return args


CAPTION_IMAGE_PINS = tuple(k[4:] for k in _image_args(_cache_json()[LAKE]["images"]["caption"], "caption"))


def caption_tag(base: str, args: dict, files: dict) -> str:
    """The tag of a built image (caption, scenario): the first 12 hex digits of the sha256 over its base, its build
    args and the sha256 of each build file (canonical JSON). Another value of any of them gives another tag."""
    doc = json.dumps({"base": base, "args": args, "files": files}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(doc.encode()).hexdigest()[:12]


def _built_image(raw: dict, name: str, repo: str, file_map: dict, root: Path) -> dict:
    _image_args(raw, name)
    entry = _resolve(raw)
    files = {n: hashlib.sha256((root / p).read_bytes()).hexdigest() for n, p in sorted(file_map.items())}
    return {**entry, "repo": repo, "tag": caption_tag(entry["base"], entry["args"], files), "files": files}


def caption_image(root: Path = _ROOT) -> dict:
    """The caption image: images.caption of pins/cache.json with its references resolved (base, args), its ECR
    repository (repo), the sha256 of each file of CAPTION_IMAGE_FILES under root (files) and its tag (caption_tag)."""
    raw = _cache_json()[LAKE]["images"]["caption"]
    return _built_image(raw, "caption", CAPTION_IMAGE_REPO, CAPTION_IMAGE_FILES, root)


def scenario_image(root: Path = _ROOT) -> dict:
    """The scenario preview image, as caption_image() from images.scenario and SCENARIO_IMAGE_FILES; stages names its
    build stage and the build arg of that stage's base."""
    raw = _cache_json()["images"]["scenario"]
    return _built_image(raw, "scenario", SCENARIO_IMAGE_REPO, SCENARIO_IMAGE_FILES, root)


@functools.cache
def _layout():
    """stacks/layout.py, loaded by path: python3 -I stacks/pins.py runs without the repository on sys.path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_pai_pins_layout", Path(__file__).resolve().parent / "layout.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lake_manifest() -> dict:
    """The data-lake side of the cache fill: the lake section of pins/cache.json with its references resolved. Each
    model gets key (one tar of its include folder at the model_rev key of stacks/layout.py) and marker (its fill
    marker in the data lake), and images.caption is caption_image()
    (s3://<data-lake-bucket>/pipeline/ingest/lake_cache_manifest.json). A model key of both sides, or an include of
    more than one folder, raises ValueError."""
    data = _cache_json()
    out = _resolve(data[LAKE])
    L = _layout()
    for key, m in out["models"].items():
        if key.startswith("_"):
            continue
        if key in data["models"]:
            raise ValueError(f"pins/cache.json: {key} is a model of both sides")
        tops = {p.split("/", 1)[0] for p in m["include"]}
        if len(tops) != 1:
            raise ValueError(f"pins/cache.json: the include of the lake model {key} names {len(tops)} folders, not 1")
        family, _, model = m["repo_id"].lower().partition("/")
        tar = f"{tops.pop()}.tar"
        m["key"] = L.key_for("model_rev", "datalake", family=family, model=model, rev=m["revision"], path=tar)
        m["marker"] = L.fill_marker_key(key, m["revision"], "datalake")
    out["images"]["caption"] = caption_image()
    return out


def compose_pins() -> dict:
    """The compose policy of the desktop: pins/compose.json with its references resolved
    (scripts/desktop/compose_pins.json)."""
    data = json.loads((_PINS / "compose.json").read_text(encoding="utf-8"))
    return _resolve({k: v for k, v in data.items() if not k.startswith("_")})


# The generated files that PhysicalAiAutoBase puts in s3://<artifacts-bucket>/code/scripts/ (key -> content). bash reads one with
# python3 stacks/pins.py <key>. hf_gated.json: HF_GATED, which scripts/hf_access.py of the runners reads.
GENERATED = {
    "hf_gated.json": lambda: json.dumps(HF_GATED, indent=1, sort_keys=True) + "\n",
    "pins.env": env_file,
    "cache_manifest.json": lambda: json.dumps(cache_manifest(), indent=1) + "\n",
    "desktop/compose_pins.json": lambda: json.dumps(compose_pins(), indent=1) + "\n",
}
# The generated files beside pipeline/ingest/pins.env, for the data-lake fill (key -> content): its list and the caption
# image (lake_cache_manifest.json), and HF_GATED for its licence check before a download (hf_gated.json)
LAKE_GENERATED = {
    "hf_gated.json": GENERATED["hf_gated.json"],
    "lake_cache_manifest.json": lambda: json.dumps(lake_manifest(), indent=1) + "\n",
}
_RENDERS = {**GENERATED, **LAKE_GENERATED}  # every generated file by key: stale() and python3 stacks/pins.py <key>


# --- Which pins the readers of each deployed pins.env copy use (docs/design/pins.md D4). Computed on a call only and
# kept (functools.cache): every synth imports this module ---
# The copies: S3 key -> (the stack that uploads it, its module, whose shipped files are the copy's readers)
COPIES = {
    "code/scripts/pins.env": ("PhysicalAiAutoBase", "stacks/base_stack.py"),
    "pipeline/ingest/pins.env": ("PhysicalAiAutoIngest", "stacks/ingest_stack.py"),
    "pipeline/search/pins.env": ("PhysicalAiAutoSearch", "stacks/search_stack.py"),
}
# The generated files next to a copy that its readers read too (GENERATED and LAKE_GENERATED keys). pins.env does not
# show what they hold (the models and repositories of cache.json, the payloads and licences of [[hf_gated]], the
# sha256 of the caption image's build files), so a copy that differs only in unused pins is stale while one of them is
# not the checkout's render
BESIDE = {
    "code/scripts/pins.env": ("cache_manifest.json", "hf_gated.json"),
    "pipeline/ingest/pins.env": ("lake_cache_manifest.json", "hf_gated.json"),
}
# The files of code/scripts/ that only the desktop reads (scripts/desktop/, desktop_setup.sh) and its compose policy
DESKTOP = ("scripts/desktop", "pins/compose.json")
# The folders whose code reads pins.env by the pins' own names, not by their PIN_ names: the dataset import job
# (containers/dataset_import/dataset_origin.py read_pins; an adapter's origin_pins and PINS). A quoted pin name in
# one of their files is a read of that pin (by_name)
BY_NAME = ("containers/dataset_import",)
# What a stack module ships: Source.asset / Code.from_asset of a folder, or REPO / "<file or folder>"
SHIPPED = re.compile(r'(?:asset|from_asset)\(\s*"([^"]+)"|(?:REPO|REPO_ROOT|ROOT)\s*/\s*"([^"]+)"')
_PIN_WORD = re.compile(r"(?<![A-Za-z0-9_])PIN_[A-Z0-9_]*[A-Z0-9](?![A-Za-z0-9_])")
_QUOTED = re.compile(r"""["']([A-Z][A-Z0-9_]*[A-Z0-9])["']""")  # a quoted name, a pin's in a BY_NAME file
_PIN_REF = re.compile(r"pin:([A-Z][A-Z0-9_]*)(?::[a-z_]+)?")
_MAX_TEXT = 2 << 20  # bytes: a larger file is not code


@functools.cache
def constant_pins() -> dict[str, tuple[str, ...]]:
    """Each constant of this module -> the pins it reads: the names, or a pip set's directory, that it quotes, and
    the pins of the constants it is made of (the AST of this file)."""
    names = {r.name for r in records()}
    reads: dict[str, tuple[str, ...]] = {}
    for node in ast.parse(Path(__file__).read_text(encoding="utf-8")).body:
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and _NAME.fullmatch(node.targets[0].id)
        ):
            continue
        found = set()
        for n in ast.walk(node.value):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                found |= {c for c in (n.value, _set_name(n.value)) if c in names}
            elif isinstance(n, ast.Name):
                found |= set(reads.get(n.id, ()))
        if found:
            reads[node.targets[0].id] = tuple(sorted(found))
    return reads


def _refs(data) -> set[str]:
    """The PIN_ names of the "pin:<NAME>" values, keys and {"pin": <NAME>} entries of data (the JSON of a pins/
    file, or a part of it)."""
    out: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("pin"), str):
                out.add("PIN_" + x["pin"])
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str) and (m := _PIN_REF.fullmatch(x)):
            out.add("PIN_" + m[1])

    walk(data)
    return out


def by_name(rel: str) -> bool:
    """Whether the file at rel (from the repository root) reads pins.env by the pins' own names (BY_NAME)."""
    return rel.startswith(tuple(f"{d}/" for d in BY_NAME))


def _words(rel: str, desktop: bool) -> set[str]:
    """The PIN_ words of the text files under rel (a file or a folder; no bytecode, as the assets exclude it), and the
    PIN_ names of the quoted names of a by_name file, without the DESKTOP files unless desktop."""
    out: set[str] = set()
    top = _ROOT / rel
    paths = [top] if top.is_file() else []
    for d, dirs, names in os.walk(top):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        paths += [Path(d, n) for n in sorted(names) if not n.endswith(".pyc")]
    for p in paths:
        path = p.relative_to(_ROOT).as_posix()
        if not desktop and path.startswith(DESKTOP):
            continue
        try:
            if p.stat().st_size > _MAX_TEXT:
                continue
            data = p.read_bytes()
        except OSError:
            continue
        if b"\0" not in data[:8192]:
            text = data.decode("utf-8", errors="replace")
            out |= set(_PIN_WORD.findall(text))
            out |= {"PIN_" + n for n in _QUOTED.findall(text)} if by_name(path) else set()
    return out


@functools.cache
def uses(key: str, desktop: bool = False) -> frozenset[str]:
    """The PIN_ names that the readers of the copy at key use: the PIN_ words of every file its stack module ships
    (SHIPPED; the quoted pin names of a BY_NAME file; for PhysicalAiAutoBase the DESKTOP files only with desktop, the
    desktop's tools), the module's reads of
    this module's constants, runtime_env() and verifier_env(), HF_GATED (hf_gated.json), GENERATED (the pin:
    references of cache.json without its lake section, the HF_GATED pins of hf_gated.json; of compose.json only with
    desktop) and LAKE_GENERATED (the pin: references of the lake section, the HF_GATED pins). A name read in another
    way (built at run time) is not found: stale() errs towards "uses" where it can."""
    text = (_ROOT / COPIES[key][1]).read_text(encoding="utf-8")
    words: set[str] = set()
    for rel in sorted({p for pair in SHIPPED.findall(text) for p in pair if p}):
        words |= _words(rel, desktop)
    consts = constant_pins()
    for c in set(re.findall(r"\bpins\.([A-Z][A-Z0-9_]*)\b", text)):
        words |= {"PIN_" + p for p in consts.get(c, ())}
    for c in set(re.findall(r"\bpins\.runtime_env\(\s*[\"']([a-z]+)[\"']", text)):
        words |= set(runtime_env(c))
    if re.search(r"\bpins\.verifier_env\(", text):
        words |= set(verifier_env())
    if re.search(r"\bpins\.HF_GATED\b", text):
        words |= {"PIN_" + e["pin"] for e in _GATED}
    cache = _cache_json()
    if re.search(r"\bpins\.GENERATED\b", text):
        words |= _refs({k: v for k, v in cache.items() if k != LAKE}) | {"PIN_" + e["pin"] for e in _GATED}
        compose = json.loads((_PINS / "compose.json").read_text(encoding="utf-8"))
        words |= _refs(compose) if desktop else set()
    if re.search(r"\bpins\.LAKE_GENERATED\b", text):
        words |= _refs(cache[LAKE]) | {"PIN_" + e["pin"] for e in _GATED}
    return frozenset(words & set(_all_env()))


def stale(key: str, text: str, desktop: bool = False, beside=None) -> tuple[str, list[str]]:
    """A deployed copy (its text) against the checkout: ("same", []) at the checkout's PIN_SOURCE_SHA256;
    ("missing", []) without one; ("uses", names) when a value its readers use differs (uses(); a name on one side
    only differs too), and also with no differing value at all, because then pins/ changed where pins.env does not
    show it (cache.json, compose.json, a lock); ("unused", names) when only values that no reader uses differ.
    beside(name): the deployed text of a file of BESIDE[key] (None: missing). With it, a copy that differs only in
    unused pins is ("uses", the files that are not the checkout's render); without it, the caller compares them
    (bin/lib/launch.sh pai_require_pins)."""
    got = dict(re.findall(r"^(PIN_[A-Z0-9_]+)='([^'\n]*)'$", text, re.M))
    sha = got.pop("PIN_SOURCE_SHA256", None)
    if sha is None:
        return "missing", []
    if sha == source_sha256():
        return "same", []
    want = _all_env()
    diff = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
    used = [k for k in diff if k in uses(key, desktop)]
    if used or not diff:
        return "uses", used
    moved = [f for f in BESIDE.get(key, ()) if beside is not None and beside(f) != _RENDERS[f]()]
    return ("uses", moved) if moved else ("unused", diff)


if __name__ == "__main__":
    import sys

    # ci.env is for the workflows only: no stack uploads it
    files = {**_RENDERS, "ci.env": lambda: env_file(ci_env())}
    if sys.argv[1:2] == ["stale"] and len(sys.argv) == 3 and sys.argv[2] in COPIES:
        # the deployed copy on stdin -> "<state> <names…>"; exit 0 same or unused, 1 uses or missing
        state, names = stale(sys.argv[2], sys.stdin.read())
        print(" ".join([state, *names]))
        sys.exit(0 if state in ("same", "unused") else 1)
    if sys.argv[1:2] == ["beside"] and len(sys.argv) == 3 and sys.argv[2] in COPIES:
        # the generated files next to the copy, whose deployed text a launch compares with <key> of the list above
        print(" ".join(BESIDE.get(sys.argv[2], ())))
        sys.exit(0)
    if len(sys.argv) != 2 or sys.argv[1] not in files:
        print(
            f"usage: python3 stacks/pins.py {{{'|'.join(files)}}}, or stale|beside {{{'|'.join(COPIES)}}} (stale: "
            "< <deployed pins.env>)",
            file=sys.stderr,
        )
        sys.exit(2)
    sys.stdout.write(files[sys.argv[1]]())

#!/usr/bin/env python3
"""caption.py: Stage 3b. Writes AV captions for the clips of one drive (Cosmos Reason, on the GPU). It stores a
caption or a tag only after its text passed the Cosmos text guardrail.

This is Stage 3b (Captioning) of the official AV 3.0 blog.

Needs: one CUDA GPU (an L4 with 24 GB is enough: a 7-8B VLM fits in bf16). run_caption.sh installs torch.
The env var MODEL_ID can change the model (default: nvidia/Cosmos-Reason1-7B).
MODEL_REVISION (a 40-hex HF commit; run_caption.sh passes the stacks/pins.py value) is required.
Without it the script exits. Only with ALLOW_UNPINNED=1 does it print a warning and load main.

Input: the drive's clip index clips/source=<s>/drive_id=<id>/window=4s/clips.json in the data lake (split.py creates
it once, and its creation starts the auto captions: one job per drive). The job plans the first --max-clips windows
of the index (run_caption.sh: [stages.captions] windows, 8 by default; without it every window), every camera of each
(--camera: that camera only).
run_caption.sh works through the planned windows in chunks (--offset, --windows): the steps below for each chunk, so
the captions of a chunk are stored before the next chunk starts.
Three steps, each its own process, with the text check between generate and store (run_caption.sh,
docs/design/cache-fill.md D9, D10):
  plan      one line "<windows> <clips>": the planned windows and their clips (a window and camera each).
  generate  the caption of each planned clip of the chunk and, with TAGS=1, its tags, into the job's 0700 folder
            --texts (files 0600): texts.json, {key: text}, the input of the text check (scripts/cosmos3/text_guard.py
            check), and generated.json. It reads S3 and writes nothing to it. When it ends, the GPU is free for the
            check. A clip whose stored <camera>.captions.json holds a caption that counts (layout.caption_text) of this
            model, its revision and this prompt is done: generate keeps that caption, reads no video and loads no
            model for it (with TAGS=1 its tags follow the rules below). FORCE=1 captions it again.
  store     with the check's verdicts (--verdicts, {key: verdict}), clip=<NNNNNN>/<camera>.captions.json beside each
            clip that got a caption, in the Stage 3b shape with one clip, <camera>.mp4: {"schema_version", "model",
            "model_revision", "prompt", "clip_id", "drive_id", "source", "camera", "run_id", "clips": [{"name",
            "start_s", "end_s", "caption", "caption_s", "text_guardrail"}]} (schema_version: layout.CAPTION_SCHEMA;
            start_s and end_s: the window on the drive's time base; text_guardrail: the verdict and the three
            revisions of the check). A caption whose verdict is not pass (a key without a verdict, or a text other
            than the one that the check got at that key, is error) gives the withheld record: caption null and
            withheld "text-guardrail" (stacks/layout.py caption_text). It replaces an earlier caption of that clip
            and camera, so the job needs no delete. A caption that generate kept is not written again.
            --totals: the counts of the earlier chunks of the run, which store adds its own to; its params, warning
            and exit code are of the whole run so far.
A clip whose caption failed gets no file (the log names it). Each file has the pai-pii class of its clip
(clip_class). Each new file starts the tags Lambda (PhysicalAiAutoSearch, -c searchTags).
TAGS=1 ([stages.captions] tags, -c captionTags; the other writer of the tags, so the Lambda is not deployed): after
each caption, the loaded model also writes <camera>.tags.json beside it, from the caption text only (no second pass
over the video): one text-only reply with the tag schema, checked with tag_schema.validate, one retry, else an errors
entry. The file has the shape of the tags Lambda's (tag_schema.tags_file) and the class of the caption (clip_class).
The free-text values of an entry (the text fields of the schema, which no enum closes) are one text of the check. A
stored entry has its own text_guardrail pass. A caption or a text that does not pass gives the errors entry
"text-guardrail" and no tags. The fingerprint names this model, its revision and the three revisions of the check,
and a clip whose earlier entry has the fingerprint of its caption and its own pass is unchanged.
TAGS_ONLY=1 (launch caption --tags-only; only with TAGS=1, else exit 2): the tags again from the stored captions, for
a new tag schema or extension. generate reads each planned clip's <camera>.captions.json and takes the caption that
counts (layout.caption_text); it downloads no video and captions nothing, and a clip without such a caption is a
failed clip. Only the tags texts go to the check (the caption has its stored pass). store writes no captions file:
each tags file names the stored captions file and its ETag.
The fence (drive_catalog.fence): the drive's record must be active at the start of each step and before each write.
The prints name keys, verdicts and counts, never a text.

Usage:
  python3 caption.py plan --bucket B --index clips/source=…/drive_id=…/window=4s/clips.json [--max-clips N]
      [--camera C]
  python3 caption.py generate --bucket B --index … --run-id R --texts DIR [--max-clips N] [--camera C]
      [--offset N --windows K] [--record FILE]
  python3 caption.py store --bucket B --index … --run-id R --texts DIR --verdicts FILE [--guardrail-out FILE]
      [--totals FILE] [--record FILE]
--max-clips: the first N windows (default 0: every window). --offset N --windows K: the planned windows N + 1 to
N + K only (K 0: to the last).
--record: the run.json lines for run_caption.sh, one a line. generate: "input <uri> clip", "input <uri> captions" for
a caption that it kept (TAGS_ONLY=1: for each stored captions file that it read, and "param tags_only 1"). store:
"output <uri> captions" (a caption that passed), "output <uri> captions-withheld", with TAGS=1 "output <uri> tags"
and "output <uri> tags-withheld", "param <name> <count>" (captions_checked, captions_withheld, captions_unchanged
(the clips that were done; not with TAGS_ONLY=1) and, with TAGS=1, tags_withheld and tags_filled), and
"param warning <text>" when every caption was withheld.
--guardrail-out: {key: verdict} of each text that store applied, no text (with --totals: the file of the earlier
chunks, updated).
Exit codes: 0 one caption or more (generate: made or kept, store: stored), or store with every caption withheld by the
text check and no failed clip (a warning, ALL_WITHHELD), or with clips that were done and no failed clip, 1 none
(plan: no clip; store: none stored and a clip failed in generate or at its tags, or the fence stopped it), 2 an
index, a drive or a folder that the job refuses (nothing written), 3 no text check (its pins, or store without the
verdicts or texts.json: nothing written). TAGS_ONLY=1: 0 when one tags entry or more is tagged or unchanged, else 1.
"""

import argparse
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
import urllib.parse
from datetime import datetime, timezone
from functools import lru_cache

MODEL_ID = os.environ.get("MODEL_ID", "nvidia/Cosmos-Reason1-7B")
INDEX_MAX = 16 << 20  # bytes read of clips.json (about 100 per window)
TAGS_MAX = 1 << 20  # bytes read of an earlier <camera>.tags.json
CAPTIONS_MAX = 1 << 20  # bytes read of a stored <camera>.captions.json
# The reply rules below replace the tags Lambda's structured output. The fingerprint's prompt version is
# "<tag_schema.PROMPT_VERSION>-<TAGS_PROMPT>". A reply is a few hundred tokens.
TAGS_PROMPT = "reason1"
TAGS_MAX_NEW_TOKENS = 1024
TAGS_REPLY = (
    "\n\nReply with one JSON object and nothing else: no code fence, no text before or after it. It has "
    "every property of this JSON Schema, and each value is one that the schema allows:\n{schema}\n"
)
TAGS_RETRY = "\n\nAn earlier reply was not valid ({error}). Reply with the corrected JSON object only."
# The text check's pins (pins.env, which run_caption.sh checks before the setup): each verdict record names them
GUARD_PINS = {
    "framework_ref": "PIN_COSMOS_FRAMEWORK_REF",
    "guardrail1_rev": "PIN_GUARDRAIL1_REV",
    "qwen3guard_rev": "PIN_QWEN3GUARD_REV",
}
TEXTS_FILE, STATE_FILE = "texts.json", "generated.json"
ALL_WITHHELD = "Every caption was withheld by the text check; none stored."


def pinned_revision() -> str | None:
    """MODEL_REVISION (a 40-hex commit). The branch name main moves, so do not use it."""
    rev = os.environ.get("MODEL_REVISION", "")
    if re.fullmatch(r"[0-9a-f]{40}", rev):
        return rev
    if os.environ.get("ALLOW_UNPINNED") == "1":
        print(
            f"WARN: MODEL_REVISION={rev or '(unset)'} is not a commit — ALLOW_UNPINNED=1, loading {rev or 'main'}",
            file=sys.stderr,
        )
        return rev or None
    sys.exit(
        "FATAL: MODEL_REVISION must be a 40-hex Hugging Face commit "
        "(stacks/pins.py → pins.env / job environment; ALLOW_UNPINNED=1 to override)"
    )


MODEL_REVISION = pinned_revision()

PROMPT = (
    "You are analyzing dashcam footage for autonomous-vehicle development. "
    "Describe this driving clip densely and specifically: road type, lane "
    "dynamics, traffic participants (vehicles, pedestrians, cyclists), "
    "traffic signals/signs, weather and lighting, and any safety-critical "
    "events or unusual situations. Reply in 2-4 sentences."
)


class Refused(Exception):
    """An index or drive that the job does not take: it writes nothing."""


class NoCheck(Exception):
    """No text check (its pins, or no verdicts): the job writes nothing."""


@lru_cache(maxsize=None)
def drive_catalog():
    """scripts/drive_catalog.py next to this file (run_caption.sh puts it there), else in the checkout, by path. It
    loads run_catalog.py and stacks/layout.py."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "drive_catalog.py"), os.path.join(here, "..", "..", "scripts", "drive_catalog.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_pai_drive_catalog_caption", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("drive_catalog.py")


@lru_cache(maxsize=None)
def tag_schema():
    """containers/search_tags/tag_schema.py next to this file (run_caption.sh puts it there with tag_schema_v2.json,
    prompt_v4.txt and the deployment's tag_extension.json), else in the checkout, by path."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "tag_schema.py"), os.path.join(here, "..", "search_tags", "tag_schema.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_pai_tag_schema_caption", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("tag_schema.py")


def guard_revisions(env) -> dict:
    """{framework_ref, guardrail1_rev, qwen3guard_rev}: the pins of the text check, each a 40-hex commit. There is no
    unpinned path (also not with ALLOW_UNPINNED=1): NoCheck otherwise."""
    revs = {k: env.get(v, "") for k, v in GUARD_PINS.items()}
    bad = [GUARD_PINS[k] for k, v in revs.items() if not re.fullmatch(r"[0-9a-f]{40}", v)]
    if bad:
        raise NoCheck(f"{', '.join(bad)}: not a 40-hex commit (pins.env)")
    return revs


def guard_record(verdict: str, revisions: dict) -> dict:
    """The text_guardrail of a caption or a tags entry: its verdict and the revisions of the check."""
    return {"verdict": verdict, **revisions}


def verdict_of(verdicts: dict, checked: dict, key: str, text: str) -> str:
    """The verdict of the text that store would write at key: one of layout.TEXT_VERDICTS. Error for a key without
    one, and for a text that is not the text that the check got at key (checked: texts.json), so a verdict counts
    only for its own text."""
    L = drive_catalog().L
    v = verdicts.get(key)
    if checked.get(key) != text or not isinstance(v, str) or v not in L.TEXT_VERDICTS:
        return L.TEXT_VERDICTS[2]
    return v


def _write_private(path: str, doc) -> None:
    """A JSON file that only this user reads (0600): it can hold a text that the check did not pass."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)


def index_of(key: str) -> dict:
    """The clips.json key -> its parse_key values (source, drive_id, window). Refused for any other key."""
    p = drive_catalog().L.parse_key("datalake", key)
    if not p or p["template"] != "clips_index":
        raise Refused(f"not a drive's clips/source=…/drive_id=…/window=…/clips.json: {str(key)[:200]!r}")
    return p


def plan(index: dict, doc, max_clips: int = 0, camera: str | None = None) -> list[tuple[int, str]]:
    """(window, camera) of every window of clips.json (max_clips: the first max_clips windows only; 0: every one),
    every camera of each (camera: that one only). Refused if the index is not this drive's, or a window or camera
    breaks the key rules (no key is made of it)."""
    L = drive_catalog().L
    if not isinstance(doc, dict) or (doc.get("drive_id"), doc.get("source")) != (index["drive_id"], index["source"]):
        raise Refused("clips.json is not the index of its key's drive")
    out, windows = [], 0
    for c in doc.get("clips") if isinstance(doc.get("clips"), list) else []:
        k, cams = (c.get("clip"), c.get("cameras")) if isinstance(c, dict) else (None, None)
        if not isinstance(k, int) or isinstance(k, bool) or not isinstance(cams, list):
            raise Refused(f"clips.json: {str(c)[:120]!r} is not a window with its cameras")
        cams = [x for x in cams if camera is None or x == camera]
        for cam in cams:
            try:
                L.clip_file(index["source"], index["drive_id"], k, cam)
            except (TypeError, ValueError) as e:
                raise Refused(f"clips.json: {e}") from None
        if cams:
            out += [(k, cam) for cam in cams]
            windows += 1
        if max_clips and windows >= max_clips:
            break
    return out


def windows_of(todo: list[tuple[int, str]]) -> list[int]:
    """The windows of a plan, in its order."""
    return list(dict.fromkeys(k for k, _ in todo))


def chunk(todo: list[tuple[int, str]], offset: int = 0, windows: int = 0) -> list[tuple[int, str]]:
    """The clips of the plan todo in its windows offset + 1 to offset + windows (windows 0: to the last), in the order of
    todo: one chunk of run_caption.sh."""
    keep = set(windows_of(todo)[offset : offset + windows if windows else None])
    return [(k, cam) for k, cam in todo if k in keep]


def load_model():
    import torch
    from transformers import AutoProcessor

    # transformers 5.x removed AutoModelForVision2Seq
    try:
        from transformers import AutoModelForVision2Seq as ModelCls
    except ImportError:
        try:
            from transformers import AutoModelForImageTextToText as ModelCls
        except ImportError:
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
    # Cosmos-Reason1 is Qwen2.5-VL, built into transformers: no trust_remote_code, so code that a later commit adds
    # to the model repository cannot run.
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = ModelCls.from_pretrained(MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.bfloat16, device_map="cuda")
    return processor, model


def caption_clip(processor, model, video_path: str) -> str:
    import torch

    # The Qwen2.5-VL messages format, with qwen_vl_utils for the video input
    from qwen_vl_utils import process_vision_info

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": f"file://{video_path}", "fps": 2, "max_pixels": 512 * 384},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, kwargs = process_vision_info(messages, return_video_kwargs=True)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt", **kwargs
    ).to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    trimmed = out[:, inputs.input_ids.shape[1] :]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def reply(processor, model, prompt: str) -> str:
    """The model's reply to a text-only prompt: the tags come from the caption alone, not from the video."""
    import torch

    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], padding=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=TAGS_MAX_NEW_TOKENS, do_sample=False)
    trimmed = out[:, inputs.input_ids.shape[1] :]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def _no_constant(name: str):
    """NaN and Infinity are not JSON: a reply with one gets the retry (validate() cannot make an integer of them)."""
    raise ValueError(f"{name} is not a JSON value")


def _finite(text: str) -> float:
    """A number too large for a float (1e400) reads as infinity, which validate() cannot make an integer of either
    (OverflowError, not the retry): a reply with one gets the retry, as one with Infinity."""
    v = float(text)
    if v in (float("inf"), float("-inf")):
        raise ValueError(f"{text[:40]} is not a finite number")
    return v


# The model often leaves out fields such as tag_road_type. A left-out field takes the schema's no-basis value, in the
# retry's reply only: the retry names the field, so a value that the model can give is not lost to a default. Other
# booleans and integers stay required: a default would claim a value. A reply with fewer than TAGS_MIN_SHARE of the
# fields is not a tags reply.
TAGS_MIN_SHARE = 0.5
VULNERABLE = {"pedestrian", "cyclist", "motorcycle", "road_worker", "scooter_or_other"}
# field: (the reply field it follows from, the road users that make it true, or None: a kind other than unknown).
# A road user counts from every reply field that names one, so no derived value contradicts the reply.
TAGS_FROM_REPLY = {
    "tag_has_pedestrians": ("tag_road_users", {"pedestrian"}),
    "tag_has_cyclists": ("tag_road_users", {"cyclist"}),
    "tag_has_vulnerable_road_users": ("tag_road_users", VULNERABLE),
    "tag_edge_case": ("tag_edge_case_kind", None),
}
FLAG_USERS = {"tag_has_pedestrians": "pedestrian", "tag_has_cyclists": "cyclist"}


def parse_tags(
    T,
    schema: dict,
    text: str,
    window_s: float,
    filled: list | None = None,
    fill: bool = True,
    derived: list | None = None,
) -> dict:
    """The validated tags of a reply: its JSON object (after its reasoning, if any; from the first { to the last }, so a
    code fence or words around it do not count) with every field of the schema; with fill, a left-out enum, list,
    relation or text field takes its no-basis value and a left-out field of TAGS_FROM_REPLY its value from the reply
    (filled: gets the names of the no-basis fields, derived: of the fields that follow from the reply). ValueError
    otherwise."""
    text = text.rsplit("</think>", 1)[-1]
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < a:
        raise ValueError("no JSON object")
    doc = json.loads(text[a : b + 1], parse_constant=_no_constant, parse_float=_finite)
    if not isinstance(doc, dict):
        raise ValueError("not a JSON object")
    fields = T.fields(schema)
    none_given = {
        **{f: "unknown" for f, vals in schema["enums"].items() if "unknown" in vals},
        **{f: [] for f in [*schema["multi"], *(schema.get("relations") or {})]},
        **{f: "" for f in schema["text"]},
    }
    left_out = [f for f in fields if f not in doc]
    given = T.validate(schema, doc, present_only=True, window_s=window_s)
    users = {*given.get("tag_road_users", ()), *given.get("tag_critical_objects", ())}
    users |= {e.get("actor") for e in given.get("tag_interactions", ())}
    users |= {u for f, u in FLAG_USERS.items() if given.get(f) is True}
    for f, (src, words) in TAGS_FROM_REPLY.items():
        if f in left_out and src in doc:
            none_given[f] = given[src] != "unknown" if words is None else bool(users & words)
    missing = [f for f in left_out if f not in none_given]
    if not fill or len(fields) - len(left_out) < TAGS_MIN_SHARE * len(fields):
        missing = left_out
    if missing:
        raise ValueError(
            "missing " + ", ".join(missing[:6]) + (f" and {len(missing) - 6} more" if len(missing) > 6 else "")
        )
    doc = {**{f: none_given[f] for f in left_out}, **doc}
    if filled is not None:
        filled[:] = [f for f in left_out if f not in TAGS_FROM_REPLY]
    if derived is not None:
        derived[:] = [f for f in left_out if f in TAGS_FROM_REPLY]
    return T.validate(schema, doc, window_s=window_s)


class Tagger:
    """The search tags of the captions (TAGS=1): the tag schema with the deployment's extension, the prompt, the
    revisions of the text check, and generate (a prompt -> the model's reply)."""

    def __init__(self, generate, revisions: dict):
        T = self.T = tag_schema()
        self.schema = T.load()
        self.sha256 = T.digest(self.schema)
        self.version = f"{T.PROMPT_VERSION}-{TAGS_PROMPT}"
        self.model = f"{MODEL_ID}@{MODEL_REVISION or 'main'}"  # the fingerprint names it
        # and the check's revisions: an entry is unchanged only under the same check
        self.revisions = dict(revisions)
        self.checked_by = "text-guardrail " + " ".join(self.revisions[k] for k in GUARD_PINS)
        js = json.dumps(T.json_schema(self.schema), separators=(",", ":"), ensure_ascii=False)
        self.prompt = T.prompt(self.schema) + TAGS_REPLY.replace("{schema}", js)
        self.generate = generate

    def fingerprint(self, caption: str) -> str:
        return self.T.fingerprint(
            caption, self.version, self.schema["schema_version"], self.sha256, f"{self.model} {self.checked_by}"
        )

    def text(self, tags: dict) -> str:
        """The free-text values of an entry's tags (the text fields of the schema: no enum closes them) as one text of
        the check, "" when it has none. Its other values are closed values of the schema."""
        vals = (tags.get(k) for k in self.schema["text"]) if isinstance(tags, dict) else ()
        return "\n".join(v.strip() for v in vals if isinstance(v, str) and v.strip())

    def tags(
        self,
        caption: str,
        window_s: float,
        filled: list | None = None,
        derived: list | None = None,
        ungrounded: list | None = None,
    ) -> dict:
        """The validated tags of one caption; an invalid reply gets one retry that names its fault, then ValueError.
        filled and derived: get the fields that the retry's reply left out (parse_tags fills only the last attempt);
        ungrounded: the road-user kinds that the reply gave and the caption does not name (tag_schema.ground)"""
        prompt = self.T.with_caption(self.prompt, caption)
        error = None
        for attempt in range(2):
            text = self.generate(prompt if error is None else prompt + TAGS_RETRY.replace("{error}", error))
            try:
                tags = parse_tags(self.T, self.schema, text, window_s, filled, fill=attempt == 1, derived=derived)
            except ValueError as e:
                error = str(e)[:200]
                continue
            tags, dropped = self.T.ground(tags, caption)
            if ungrounded is not None:
                ungrounded[:] = dropped
            return tags
        raise ValueError(f"no valid tags after a retry: {error}")

    def entry(self, store, tags_key: str, name: str, caption: str, window_s: float):
        """(the clip's new entry, "tagged", None), (None, "failed", the error), or (None, "unchanged", None) when the
        clip's entry in the earlier file has the fingerprint of this caption and its own pass under the same three
        revisions of the check (an entry without its own pass is tagged again)."""
        fp = self.fingerprint(caption)
        try:
            got = store.get(tags_key, limit=TAGS_MAX)
            prev = json.loads(got[0]) if got and len(got[0]) <= TAGS_MAX else {}
        except Exception as e:
            print(f"{tags_key}: the earlier tags are not readable ({type(e).__name__}): tagging again")
            prev = {}
        old = (
            (prev.get("clips") or {}).get(name)
            if isinstance(prev, dict) and isinstance(prev.get("clips"), dict)
            else None
        )
        passed = guard_record(drive_catalog().L.TEXT_VERDICTS[0], self.revisions)
        if isinstance(old, dict) and old.get("fingerprint") == fp and old.get("text_guardrail") == passed:
            return None, "unchanged", None
        try:
            filled: list = []
            derived: list = []
            ungrounded: list = []
            tags = self.tags(caption, window_s, filled, derived, ungrounded)
        except Exception as e:  # the other clips go on
            return None, "failed", f"{type(e).__name__}: {str(e)[:300]}"
        stamp = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        # filled: no-basis values, so a reader tells them from the model's own "unknown". derived: real values that
        # follow from the reply (for search). ungrounded: road users that the caption does not name (not in the tags).
        marks = {
            **({"filled": filled} if filled else {}),
            **({"derived": derived} if derived else {}),
            **({"ungrounded": ungrounded} if ungrounded else {}),
        }
        return (
            {"fingerprint": fp, "tags": tags, "extracted_at": stamp, **marks},
            "tagged",
            None,
        )

    def file(self, source: str, source_etag, clips: dict, errors: dict) -> dict:
        """<camera>.tags.json of one clip: its entry, or an errors entry and no tags (an old entry is of another
        caption, model, schema or check, so it does not stay)."""
        return self.T.tags_file(
            self.schema,
            self.sha256,
            self.version,
            MODEL_ID,
            source,
            source_etag,
            clips,
            errors,
            model_revision=MODEL_REVISION,
        )


def clip_class(s3, bucket: str, key: str) -> str:
    """The PII class of a clip: its pai-pii tag. A tag that is missing, is not a class or cannot be read gives
    unredacted (stacks/layout.py: an untagged object counts as unredacted)."""
    L = drive_catalog().L
    try:
        tags = s3.get_object_tagging(Bucket=bucket, Key=key).get("TagSet") or []
    except Exception as e:  # fail closed: the caption gets the highest class
        code = (getattr(e, "response", None) or {}).get("Error", {}).get("Code") or type(e).__name__
        print(f"{key}: its {L.PII_TAG} tag is not readable ({code}): the caption is {L.PII_CLASSES[0]}")
        return L.PII_CLASSES[0]
    cls = next((t.get("Value") for t in tags if isinstance(t, dict) and t.get("Key") == L.PII_TAG), None)
    return cls if cls in L.PII_CLASSES else L.PII_CLASSES[0]


def captions_doc(index: dict, k: int, camera: str, run_id: str, caption: str, caption_s: float, guard: dict) -> dict:
    """<camera>.captions.json of window k: the Stage 3b shape with the one clip <camera>.mp4 and the verdict of its
    text (guard_record). A caption that did not pass is the withheld record: caption null and withheld."""
    L = drive_catalog().L
    passed = guard.get("verdict") == L.TEXT_VERDICTS[0]
    entry = {
        "name": f"{camera}.mp4",
        "start_s": float(k * L.WINDOW_SECONDS),
        "end_s": float((k + 1) * L.WINDOW_SECONDS),
        "caption": caption if passed else None,
        "caption_s": caption_s,
        "text_guardrail": guard,
    }
    if not passed:
        entry["withheld"] = L.TEXT_WITHHELD
    return {
        "schema_version": L.CAPTION_SCHEMA,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "prompt": PROMPT,
        "clip_id": L.clip_id(index["drive_id"], k),
        "drive_id": index["drive_id"],
        "source": index["source"],
        "camera": camera,
        "run_id": run_id,
        "clips": [entry],
    }


def _fenced_index(dc, store, key: str) -> dict:
    """The index of key, with the drive's record active and of the index's source (the fence). Refused or a
    CatalogError otherwise."""
    index = index_of(key)
    drive = dc.fence(store, index["drive_id"])
    if drive.get("source") != index["source"]:
        raise dc.Fenced(f"{index['drive_id']}: a drive of another source than {index['source']}")
    return index


def _planned(dc, store, bucket: str, key: str, max_clips: int, camera=None) -> tuple[dict, list[tuple[int, str]]]:
    """(the index, plan()) of the fenced drive's clips.json at key. Refused, ValueError or a CatalogError otherwise."""
    index = _fenced_index(dc, store, key)
    got = store.get(key, limit=INDEX_MAX)
    if got is None or len(got[0]) > INDEX_MAX:
        raise Refused(f"s3://{bucket}/{key}: missing or larger than {INDEX_MAX} bytes")
    return index, plan(index, json.loads(got[0]), max_clips, camera)


def plan_counts(s3, bucket: str, key: str, max_clips: int = 0, camera=None, env=None) -> int:
    """The one line "<windows> <clips>" of the plan on stdout, for the chunks of run_caption.sh. 1 when it has no
    clip, 2 refused."""
    dc = drive_catalog()
    env = os.environ if env is None else env
    store = dc.RC.Boto3Store(bucket, dc.RC.host_region(env) or "", client=s3)
    try:
        _, todo = _planned(dc, store, bucket, urllib.parse.unquote(key or ""), max_clips, camera)
    except (Refused, ValueError, dc.RC.CatalogError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"{len(windows_of(todo))} {len(todo)}")
    return 0 if todo else 1


def _stored(store, key: str):
    """(the stored <camera>.captions.json at key, its ETag), or None when there is none. ValueError for a file larger
    than CAPTIONS_MAX, without an ETag or that is not JSON."""
    got = store.get(key, limit=CAPTIONS_MAX)
    if got is None:
        return None
    if len(got[0]) > CAPTIONS_MAX or not isinstance(got[1], str):
        raise ValueError(f"larger than {CAPTIONS_MAX} bytes, or no ETag")
    return json.loads(got[0]), got[1]


def same_setup(doc) -> bool:
    """Whether a stored captions file is of this model, its revision and this prompt: then its caption that counts
    stays, and a run again skips the clip."""
    return isinstance(doc, dict) and (doc.get("model"), doc.get("model_revision"), doc.get("prompt")) == (
        MODEL_ID,
        MODEL_REVISION,
        PROMPT,
    )


def blocked_before(doc, camera: str, revisions: dict) -> bool:
    """Whether a stored captions file holds the clip's withheld record that the text check of these revisions blocked.
    Captioning is greedy (do_sample=False), so the same setup (same_setup) and check give the same blocked caption:
    the clip is done. A withheld record of a check that gave error (it did not run) is captioned again."""
    clips = doc.get("clips") if isinstance(doc, dict) and isinstance(doc.get("clips"), list) else []
    entry = next((c for c in clips if isinstance(c, dict) and c.get("name") == f"{camera}.mp4"), None)
    blocked = guard_record(drive_catalog().L.TEXT_VERDICTS[1], revisions)
    return isinstance(entry, dict) and "withheld" in entry and entry.get("text_guardrail") == blocked


def generate(
    s3,
    bucket: str,
    key: str,
    run_id: str,
    max_clips: int,
    texts: str,
    camera=None,
    record=None,
    model=None,
    env=None,
    offset: int = 0,
    windows: int = 0,
) -> int:
    """The captions of the planned clips of one drive's clips.json (offset, windows: one chunk of the planned windows)
    and, with TAGS=1 of env, their tags, into the folder texts: texts.json (each caption and each tags text by the
    key that store would write) and generated.json. A clip whose stored caption counts and is of the same setup
    (same_setup) keeps it, unless FORCE=1. With TAGS_ONLY=1 the tags only, of the stored captions that count. It
    writes nothing to S3. model: (processor, model), else load_model() at the first clip that needs it."""
    dc = drive_catalog()
    L, RC = dc.L, dc.RC
    env = os.environ if env is None else env
    tags_only = env.get("TAGS_ONLY") == "1"
    force = env.get("FORCE") == "1" and not tags_only
    if tags_only and env.get("TAGS") != "1":
        print(
            "refused: TAGS_ONLY=1 writes the tags of the caption job, which needs TAGS=1 ([stages.captions] tags = "
            "true in pai.toml, then a deploy of PhysicalAiAutoIngest)",
            file=sys.stderr,
        )
        return 2
    try:
        revisions = guard_revisions(env)
    except NoCheck as e:
        print(f"no text check: {e}", file=sys.stderr)
        return 3
    store = RC.Boto3Store(bucket, RC.host_region(env) or "", client=s3)
    key = urllib.parse.unquote(key or "")  # the event's key (keys hold no '%' or '+': layout.py)
    try:
        if not os.path.isdir(texts):
            raise Refused(f"--texts {texts}: not a folder")
        index, todo = _planned(dc, store, bucket, key, max_clips, camera)
    except (Refused, ValueError, RC.CatalogError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    planned = len(windows_of(todo))
    todo = chunk(todo, offset, windows)
    print(
        f"{len(todo)} clip(s) of {len(windows_of(todo))} window(s), from planned window {offset + 1} of {planned}, "
        f"of s3://{bucket}/{key}"
    )
    if not todo:
        return 1
    t0, held = time.time(), []

    def loaded():
        """(processor, model), loaded at the first clip that needs it: a chunk whose clips are done loads none. A
        model that does not load stops generate with exit 1 (no clip's failure catches it, so no clip loads again)."""
        if not held:
            t1 = time.time()
            print(f"loading {MODEL_ID}@{MODEL_REVISION or 'main'} ...")
            try:
                held.extend(model or load_model())
            except Exception as e:
                print(f"FAIL: the model did not load ({type(e).__name__}: {str(e)[:300]})", file=sys.stderr)
                raise SystemExit(1) from None
            print(f"model loaded in {time.time() - t1:.0f}s")
        return held

    tagger = None
    if env.get("TAGS") == "1":  # before the model loads: a missing schema stops the job without GPU time
        try:
            tagger = Tagger(lambda prompt: reply(*loaded(), prompt), revisions)
        except (OSError, ImportError, ValueError) as e:
            print(f"refused: TAGS=1 without the tag schema next to caption.py ({e})", file=sys.stderr)
            return 2
        print(
            f"tags: {tagger.model}, prompt {tagger.version}, schema {tagger.schema['schema_version']} "
            f"sha256 {tagger.sha256[:12]}"
        )
    lines, made, to_check, tag_counts, tags_s = [], [], {}, {"tagged": 0, "unchanged": 0, "failed": 0}, 0.0
    kept = 0  # done clips (not TAGS_ONLY=1): their stored caption stays
    if tags_only:
        lines.append("param tags_only 1")
    with tempfile.TemporaryDirectory() as td:
        for k, cam in todo:
            src = L.clip_file(index["source"], index["drive_id"], k, cam)
            out = L.clip_file(index["source"], index["drive_id"], k, cam, "captions.json")
            cap = got = None
            if not force:
                # A stored caption of the same setup makes the clip done. TAGS_ONLY=1 tags it, and the tags file
                # names its ETag.
                try:
                    got = _stored(store, out)
                except Exception as e:  # the other clips go on
                    print(f"{out}: ERROR {type(e).__name__}: {str(e)[:300]}" + ("" if tags_only else ": captioning"))
                    if tags_only:
                        continue
                if got is not None and (tags_only or same_setup(got[0])):
                    cap = L.caption_text(got[0], f"{cam}.mp4")
                if tags_only and got is not None:
                    lines.append(f"input s3://{bucket}/{out} captions")
                if tags_only and cap is None:
                    print(f"{out}: no caption that counts: skipped (--tags-only captions nothing)")
                    continue
                if cap is None and got is not None and same_setup(got[0]) and blocked_before(got[0], cam, revisions):
                    # Done: store writes nothing, so the withheld record and its tags errors entry stay
                    lines.append(f"input s3://{bucket}/{out} captions")
                    kept += 1
                    made.append({"window": k, "camera": cam, "caption": "", "captions_etag": got[1], "withheld": True})
                    print(f"{out}: blocked by the same text check before: done (--force captions it again)")
                    continue
            if cap is not None:
                if not tags_only:
                    lines.append(f"input s3://{bucket}/{out} captions")
                    kept += 1
                item = {"window": k, "camera": cam, "caption": cap, "captions_etag": got[1]}
                print(f"{out}: stored caption, {len(cap)} characters" + ("" if tags_only else ": done"))
            else:
                lines.append(f"input s3://{bucket}/{src} clip")
                pm = loaded()  # caption_s leaves out the model load
                local, t1 = os.path.join(td, f"{k:06d}-{cam}.mp4"), time.time()
                try:
                    s3.download_file(bucket, src, local)
                    cap = caption_clip(*pm, local)
                except Exception as e:  # one clip's failure does not stop the others
                    print(f"{src}: ERROR {str(e)[:300]}")
                    continue
                finally:
                    if os.path.exists(local):
                        os.remove(local)
                if not isinstance(cap, str) or not cap.strip():  # no text that a reader counts (layout.caption_text)
                    print(f"{src}: ERROR the model gave an empty caption")
                    continue
                to_check[out] = cap
                item = {"window": k, "camera": cam, "caption": cap, "caption_s": round(time.time() - t1, 1)}
                # Never log a text: the job log is outside the drive's erase, and a caption tells what the clip shows
                print(f"{out}: {len(cap)} characters")
            if tagger is not None:
                t2, tags_key = time.time(), L.clip_file(index["source"], index["drive_id"], k, cam, "tags.json")
                entry, outcome, error = tagger.entry(store, tags_key, f"{cam}.mp4", cap, float(L.WINDOW_SECONDS))
                item["tags"] = {"outcome": outcome, "entry": entry, "error": error}
                text = tagger.text(entry["tags"]) if entry is not None else ""
                if text:
                    to_check[tags_key] = text
                tag_counts[outcome] += 1
                tags_s += time.time() - t2
                print(f"{tags_key}: {outcome} in {time.time() - t2:.1f}s")  # never a text
            made.append(item)
    _write_private(os.path.join(texts, TEXTS_FILE), to_check)
    _write_private(
        os.path.join(texts, STATE_FILE),
        {
            "index": key,
            "run_id": run_id,
            "tags": tagger is not None,
            "tags_only": tags_only,
            "clips": made,
            "failed": len(todo) - len(made),
        },
    )
    if record:
        with open(record, "w", encoding="utf-8") as f:
            f.writelines(line + "\n" for line in lines)
    # The time split shows what a Spot interruption costs (docs/design/spot-resume.md D6)
    tags = {f"tags_{k}": v for k, v in tag_counts.items()} | {"tags_elapsed_s": round(tags_s, 1)} if tagger else {}
    print(
        json.dumps(
            {
                "made": len(made),
                "failed": len(todo) - len(made),
                "texts": len(to_check),
                **({"tags_only": True} if tags_only else {"captions_unchanged": kept}),
                **tags,
                "total_elapsed_s": round(time.time() - t0, 1),
            }
        )
    )
    return 0 if made else 1


def _read_state(texts: str, key: str, run_id: str) -> dict:
    """generated.json in the folder texts: of this index and run, each clip with its caption and a window and camera
    that make keys. Refused otherwise."""
    L = drive_catalog().L
    try:
        with open(os.path.join(texts, STATE_FILE), encoding="utf-8") as f:
            state = json.load(f)
    except (OSError, ValueError) as e:
        raise Refused(f"no {STATE_FILE} of caption.py generate in {texts} ({type(e).__name__})") from None
    if not isinstance(state, dict) or (state.get("index"), state.get("run_id")) != (key, run_id):
        raise Refused(f"{STATE_FILE} is not of this index and run")
    if not isinstance(state.get("tags"), bool):
        raise Refused(f"{STATE_FILE}: tags is not true or false")
    state.setdefault("tags_only", False)
    if not isinstance(state["tags_only"], bool) or (state["tags_only"] and not state["tags"]):
        raise Refused(f"{STATE_FILE}: tags_only is not true or false, or true without tags")
    failed = state.get("failed")
    if not isinstance(failed, int) or isinstance(failed, bool) or failed < 0:
        raise Refused(f"{STATE_FILE}: failed is not a count of clips")
    clips = state.get("clips")
    if not isinstance(clips, list) or not all(isinstance(c, dict) and isinstance(c.get("caption"), str) for c in clips):
        raise Refused(f"{STATE_FILE}: clips is not a list of captions")
    if state["tags_only"] and not all(isinstance(c.get("captions_etag"), str) for c in clips):
        raise Refused(f"{STATE_FILE}: a clip of tags_only without the ETag of its captions file")
    # captions_etag: generate found the clip done, so store does not write it again
    if not all(isinstance(c["captions_etag"], str) for c in clips if "captions_etag" in c):
        raise Refused(f"{STATE_FILE}: a captions_etag that is not text")
    index = index_of(key)
    for c in clips:
        k = c.get("window")
        if not isinstance(k, int) or isinstance(k, bool):
            raise Refused(f"{STATE_FILE}: a window that is not a number")
        try:
            L.clip_file(index["source"], index["drive_id"], k, c.get("camera"))
        except (TypeError, ValueError) as e:
            raise Refused(f"{STATE_FILE}: {e}") from None
    return state


# The counts of store --totals. failed: the clips that failed in generate or at their tags, and a stop at the fence
TOTALS = (
    "captions_checked",
    "captions_stored",
    "captions_withheld",
    "captions_unchanged",
    "tags_tagged",
    "tags_unchanged",
    "tags_failed",
    "tags_withheld",
    "tags_filled",
    "failed",
)


def _earlier(path, totals: bool):
    """The JSON object of an earlier chunk at path ({} or zero counts without the file): the counts of --totals
    (totals) or the verdicts of --guardrail-out. Refused for another file."""
    doc = {} if not totals else dict.fromkeys(TOTALS, 0)
    if not path or not os.path.exists(path):
        return doc
    try:
        with open(path, encoding="utf-8") as f:
            got = json.load(f)
    except (OSError, ValueError) as e:
        raise Refused(f"{path}: not readable ({type(e).__name__})") from None
    whole = lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0  # noqa: E731
    if not isinstance(got, dict) or (totals and (set(got) != set(doc) or not all(map(whole, got.values())))):
        raise Refused(f"{path}: not the {'counts' if totals else 'verdicts'} of an earlier chunk")
    return got


def store(
    s3,
    bucket: str,
    key: str,
    run_id: str,
    texts: str,
    verdicts: str,
    record=None,
    guardrail_out=None,
    env=None,
    totals=None,
):
    """With the check's verdicts ({key: verdict}), each caption of generate's folder texts: the caption with its pass,
    else the withheld record; with TAGS=1 the tags beside it. A text without a verdict, or other than the text that
    the check got at its key (texts.json), is error. A tags_only state (TAGS_ONLY=1 in generate), and a clip that
    generate found done, write the tags only, beside the stored caption. totals: the file of the counts of the earlier
    chunks, which store adds its own to; the params, the warning and the exit code are of the sum. Exit 3 (nothing
    written) without the verdicts, the texts of the check or the pins of the check."""
    dc = drive_catalog()
    L, RC = dc.L, dc.RC
    env = os.environ if env is None else env
    PASS, BLOCKED, ERROR = L.TEXT_VERDICTS
    try:
        revisions = guard_revisions(env)
        try:
            with open(verdicts, encoding="utf-8") as f:
                got = json.load(f)
            with open(os.path.join(texts, TEXTS_FILE), encoding="utf-8") as f:
                checked = json.load(f)
        except (OSError, ValueError) as e:
            raise NoCheck(f"the verdicts or the texts of the check are not readable ({type(e).__name__})") from None
        if not isinstance(got, dict) or not isinstance(checked, dict):
            raise NoCheck("the verdicts or the texts of the check are not an object")
    except NoCheck as e:
        print(f"no text check: {e}: nothing is stored", file=sys.stderr)
        return 3
    st = RC.Boto3Store(bucket, RC.host_region(env) or "", client=s3)
    key = urllib.parse.unquote(key or "")
    try:
        state = _read_state(texts, key, run_id)
        index = _fenced_index(dc, st, key)
        # store writes no tags file that generate did not make
        tagger = Tagger(None, revisions) if state["tags"] else None
        before, earlier = _earlier(totals, True), _earlier(guardrail_out if totals else None, False)
    except (Refused, ValueError, OSError, ImportError, RC.CatalogError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    lines, applied = [], {}
    counts = {"captions_checked": 0, "captions_stored": 0, "captions_withheld": 0, "captions_unchanged": 0}
    tag_counts = {"tagged": 0, "unchanged": 0, "failed": 0, "withheld": 0}
    filled_n = 0  # entries with a filled field
    stopped = False  # a fence stop is a failure, also when every caption was withheld
    for c in state["clips"]:
        k, cam = c["window"], c["camera"]
        src = L.clip_file(index["source"], index["drive_id"], k, cam)
        out = L.clip_file(index["source"], index["drive_id"], k, cam, "captions.json")
        if c.get("withheld") is True and not state["tags_only"]:
            # blocked_before: its withheld record and tags errors entry stay
            counts["captions_unchanged"] += 1
            print(f"{out}: unchanged (withheld)")
            continue
        if state["tags_only"] or "captions_etag" in c:
            # The stored caption stays, and the tags file names its ETag. Without TAGS_ONLY=1 the clip was done.
            passed, etag, pii = True, c["captions_etag"], None
            if not state["tags_only"]:
                counts["captions_unchanged"] += 1
                print(f"{out}: unchanged")
        else:
            v = verdict_of(got, checked, out, c["caption"])
            passed = v == PASS
            try:
                dc.fence(st, index["drive_id"])  # before the write that starts the tags Lambda
            except RC.CatalogError as e:
                print(f"stopped: {e}", file=sys.stderr)
                stopped = True
                break
            body = captions_doc(index, k, cam, run_id, c["caption"], c.get("caption_s"), guard_record(v, revisions))
            # A caption, also a withheld one, keeps the clip's class (it is not in layout.PII_OUT): it tells what the
            # clip shows.
            pii = L.pii_after("caption", clip_class(s3, bucket, src))
            put = dc.s3_put().put(
                s3,
                bucket,
                out,
                body=json.dumps(body, indent=1, ensure_ascii=False).encode(),
                pii=pii,
                run=run_id,
                content_type="application/json",
            )
            etag = put.get("ETag") if isinstance(put, dict) else None
            lines.append(f"output s3://{bucket}/{out} {'captions' if passed else 'captions-withheld'}")
            applied[out] = v  # after the write: the verdicts file names only what this run wrote
            counts["captions_checked"] += 1
            counts["captions_stored" if passed else "captions_withheld"] += 1
            print(f"{out}: {v}")  # never a text
        if tagger is None:
            continue
        name, tags_key = f"{cam}.mp4", L.clip_file(index["source"], index["drive_id"], k, cam, "tags.json")
        t = c.get("tags") if isinstance(c.get("tags"), dict) else {}
        entry = t.get("entry") if isinstance(t.get("entry"), dict) else None
        if passed and t.get("outcome") == "unchanged":
            tag_counts["unchanged"] += 1
            print(f"{tags_key}: unchanged")
            continue
        if pii is None:  # a stored caption: its clip's class
            # A captions file written after generate read it: these tags are of the old caption
            now = st.get(out, limit=CAPTIONS_MAX)
            if now is None or now[1] != etag:
                tag_counts["failed"] += 1
                print(f"{tags_key}: failed: {out} changed after it was read")
                continue
            pii = L.pii_after("caption", clip_class(s3, bucket, src))
        entries, errors = {}, {}
        if not passed:
            errors[name], outcome = L.TEXT_WITHHELD, "withheld"
        elif t.get("outcome") == "tagged" and entry is not None:
            # No free text: closed values only, so the caption's verdict holds
            text = tagger.text(entry.get("tags"))
            tv = verdict_of(got, checked, tags_key, text) if text else PASS
            if text:
                applied[tags_key] = tv
            if tv == PASS:
                entries[name], outcome = {**entry, "text_guardrail": guard_record(PASS, revisions)}, "tagged"
            else:
                errors[name], outcome = L.TEXT_WITHHELD, "withheld"
        else:
            errors[name], outcome = str(t.get("error") or "no tags")[:400], "failed"
        try:
            dc.fence(st, index["drive_id"])  # before the tags write too
        except RC.CatalogError as e:
            print(f"stopped: {e}", file=sys.stderr)
            applied.pop(tags_key, None)  # no tags file was written
            stopped = True
            break
        # The tags take the caption's class
        dc.s3_put().put(
            s3,
            bucket,
            tags_key,
            body=json.dumps(
                tagger.file(out, etag, entries, errors),
                indent=1,
                ensure_ascii=False,
            ).encode(),
            pii=pii,
            run=run_id,
            content_type="application/json",
        )
        lines.append(f"output s3://{bucket}/{tags_key} {'tags-withheld' if outcome == 'withheld' else 'tags'}")
        # Counted after the write: a fence stop is not counted
        tag_counts[outcome] += 1
        filled_n += bool(outcome == "tagged" and entries.get(name, {}).get("filled"))
        print(f"{tags_key}: {outcome}")  # never a text
    mine = {**counts, **{f"tags_{k}": v for k, v in tag_counts.items()}, "tags_filled": filled_n}
    mine["failed"] = state["failed"] + tag_counts["failed"] + stopped
    run = {k: before[k] + mine[k] for k in TOTALS}
    if totals:
        _write_private(totals, run)
    params = {k: run[k] for k in ("captions_checked", "captions_withheld")}
    if not state["tags_only"]:
        params["captions_unchanged"] = run["captions_unchanged"]
    if tagger is not None:
        params["tags_withheld"] = run["tags_withheld"]
        params["tags_filled"] = run["tags_filled"]
    # Every caption withheld and no failed clip: a warning, not a failure
    all_withheld = (
        not run["captions_stored"]
        and not run["captions_unchanged"]
        and run["captions_withheld"] > 0
        and not run["failed"]
    )
    if all_withheld:
        params["warning"] = ALL_WITHHELD
        print(f"WARNING: {ALL_WITHHELD}")
    if guardrail_out:
        with open(guardrail_out, "w", encoding="utf-8") as f:
            json.dump({**earlier, **applied}, f, indent=1, sort_keys=True)
    if record:
        with open(record, "w", encoding="utf-8") as f:
            f.writelines(line + "\n" for line in lines)
            f.writelines(f"param {k} {v}\n" for k, v in params.items())
    tags = {**{f"tags_{k}": v for k, v in tag_counts.items()}, "tags_filled": filled_n} if tagger else {}
    seen = {x: list(applied.values()).count(x) for x in (PASS, BLOCKED, ERROR)}
    print(json.dumps({**counts, **tags, "verdicts": seen}))  # counts only
    if totals:
        print("run so far: " + json.dumps(run))
    if state["tags_only"]:  # no caption stored: count the tags entries
        return 0 if run["tags_tagged"] or run["tags_unchanged"] else 1
    # Done clips and no failed clip: the drive has its captions
    return 0 if run["captions_stored"] or all_withheld or (run["captions_unchanged"] and not run["failed"]) else 1


def main(argv=None, s3=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan", help='one line "<windows> <clips>": the planned windows and their clips')
    gen = sub.add_parser("generate", help="the captions (and tags) into --texts; nothing goes to S3")
    keep = sub.add_parser("store", help="each caption (and its tags) with the verdict of the text check")
    for p in (pl, gen, keep):
        p.add_argument("--bucket", required=True)
        p.add_argument("--index", required=True, help="the drive's clips/…/window=4s/clips.json")
    for p in (gen, keep):
        p.add_argument("--run-id", required=True)
        p.add_argument("--texts", required=True, help="the job's 0700 folder of the texts (texts.json, generated.json)")
        p.add_argument("--record", help="write the run.json lines of this step to this file")
    for p in (pl, gen):
        p.add_argument("--max-clips", type=int, default=0, help="the first N windows of the index (0: every window)")
        p.add_argument("--camera", help="caption this camera only (default: every camera of each window)")
    gen.add_argument("--offset", type=int, default=0, help="pass over the first N planned windows (a chunk)")
    gen.add_argument("--windows", type=int, default=0, help="caption at most N planned windows (0: to the last)")
    keep.add_argument("--verdicts", required=True, help="the check's {key: verdict} (text_guard.py check --out)")
    keep.add_argument("--guardrail-out", help="write the {key: verdict} that store applied to this file")
    keep.add_argument("--totals", help="the counts of the earlier chunks of the run, which store adds its own to")
    args = ap.parse_args(argv)
    if args.cmd != "store" and args.max_clips < 0:
        ap.error("--max-clips must be 0 (every window) or more")
    if args.cmd == "generate" and min(args.offset, args.windows) < 0:
        ap.error("--offset and --windows must be 0 or more")
    if s3 is None:
        import boto3

        s3 = boto3.client("s3")
    if args.cmd == "plan":
        return plan_counts(s3, args.bucket, args.index, args.max_clips, args.camera)
    if args.cmd == "generate":
        return generate(
            s3,
            args.bucket,
            args.index,
            args.run_id,
            args.max_clips,
            args.texts,
            args.camera,
            args.record,
            offset=args.offset,
            windows=args.windows,
        )
    return store(
        s3,
        args.bucket,
        args.index,
        args.run_id,
        args.texts,
        args.verdicts,
        args.record,
        args.guardrail_out,
        totals=args.totals,
    )


if __name__ == "__main__":
    sys.exit(main())

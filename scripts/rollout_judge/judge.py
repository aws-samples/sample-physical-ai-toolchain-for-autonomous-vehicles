#!/usr/bin/env python3
"""judge.py: the rollout judge on the GPU host, in the venv of the hash lock requirements.txt next to this file.

judge.log holds counts, phases and error types only: never a reply, a note or a metric value. Cosmos-Reason2-8B at its
pinned revision loads in-process from the local HF cache only (HF_HUB_OFFLINE=1), bf16, with no trust_remote_code, no
device_map, no server and no port. The offline tests cannot check these calls. Built on NVIDIA Cosmos.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CORE = _load("_pai_rj_core", HERE / "core.py")
FRAMES = _load("_pai_rj_frames", HERE / "frames.py")


def load_model(model_id: str, revision: str):
    """(processor, model, torch) of the pinned revision from the local cache."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, revision=revision, local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, local_files_only=True, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    return processor, model, torch


class Model:
    def __init__(self, model_id: str, revision: str):
        self.processor, self.model, self.torch = load_model(model_id, revision)

    def _generate(
        self,
        messages,
        *,
        videos=None,
        meta=None,
        images=None,
        n=1,
        temperature=0.0,
        top_p=1.0,
        max_new_tokens=256,
        seed=0,
    ) -> list[str]:
        p, torch = self.processor, self.torch
        text = p.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        kw = {"text": [text], "return_tensors": "pt"}
        if videos is not None:
            kw.update(videos=videos, video_metadata=meta, do_sample_frames=False)
        if images is not None:
            kw["images"] = images
        inputs = p(**kw).to(self.model.device)
        gen = {"max_new_tokens": max_new_tokens, "num_return_sequences": n}
        gen.update(
            {"do_sample": True, "temperature": temperature, "top_p": top_p} if temperature > 0 else {"do_sample": False}
        )
        torch.manual_seed(seed)
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen)
        return p.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    def video(self, clip, fps: float, prompt: str, *, history=(), **gen) -> list[str]:
        """Replies about one clip (frames as an array n x h x w x 3); history: earlier (assistant, user) turns."""
        msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
        for said, asked in history:
            msgs += [
                {"role": "assistant", "content": [{"type": "text", "text": said}]},
                {"role": "user", "content": [{"type": "text", "text": asked}]},
            ]
        meta = [{"fps": fps, "total_num_frames": len(clip), "frames_indices": list(range(len(clip)))}]
        return self._generate(msgs, videos=[clip], meta=meta, **gen)

    def pictures(self, pics: list, prompt: str, **gen) -> str:
        msgs = [{"role": "user", "content": [*({"type": "image"} for _ in pics), {"type": "text", "text": prompt}]}]
        return self._generate(msgs, images=pics, **gen)[0]

    def peak_gib(self) -> float:
        return round(self.torch.cuda.max_memory_allocated() / 2**30, 1)


class Log:
    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, line: str) -> None:
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def _clip(raw: list[bytes], size, layout, fps: float, max_frames: int, hide_text: bool):
    import numpy as np

    idx, fps_eff = FRAMES.select(len(raw), fps, max_frames)
    parts = [FRAMES.compose(raw[i], size, layout, hide_text) for i in idx]
    (w, h) = parts[0][1]
    return np.stack([np.frombuffer(b, dtype=np.uint8).reshape(h, w, 3) for b, _ in parts]), fps_eff, (w, h)


def judge_one(m: Model, entry: dict, video: str, a, contract: dict, key: str, log) -> dict:
    layout, fr, vt = contract["layout"], contract["frames"], contract["votes"]
    item, t0 = entry["item"], time.monotonic()
    if FRAMES.check_name(item["video"], layout):
        return CORE.excluded_row(item, "no-video")
    hide = entry.get("driver_text") is not False
    size = FRAMES.video_size(a.ffmpeg, video)
    if size != tuple(layout["size"]):
        return CORE.excluded_row(item, "layout-changed")
    try:
        clip, fps, comp = _clip(
            FRAMES.decode(a.ffmpeg, video, fr["fps"], size), size, layout, fr["fps"], fr["max_frames"], hide
        )
    except (RuntimeError, ValueError, OSError) as e:
        log(f"decode error: {type(e).__name__}")
        return CORE.error_row(item, "decode")
    frames = {
        "source": layout["source"],
        "panels": ["camera", "map"],
        "fps": round(fps, 3),
        "n": len(clip),
        "size": list(comp),
        "driver_text_hidden": hide,
    }
    seconds = round(len(clip) / fps, 1) if fps else 0
    ask = CORE.prompt(contract, "judge", seconds=seconds)
    if hide:
        ask = CORE.prompt(contract, "driver_text") + "\n" + ask
    s = CORE.seed(key, "" if a.reuse_on else a.run_id)
    replies = m.video(
        clip,
        fps,
        ask,
        n=a.votes,
        temperature=vt["temperature"],
        top_p=vt["top_p"],
        max_new_tokens=vt["max_new_tokens"],
        seed=s,
    )
    votes, records = [], []
    for reply in replies:
        v, why = CORE.vote(reply, contract)
        repaired = False
        if v is None:
            fix = m.video(
                clip,
                fps,
                ask,
                history=[(reply, CORE.prompt(contract, "repair", why=why))],
                max_new_tokens=vt["repair_max_new_tokens"],
                seed=s,
            )[0]
            v, why2 = CORE.vote(fix, contract)
            repaired = True
            v = v if v is not None else {"invalid": why2 or why}
        votes.append(v)
        records.append(CORE.vote_record(v, repaired))
    decision = CORE.decide(votes, a.votes, contract)
    milestones = merr = order = None
    if CORE.wants_milestones(a.milestones, decision, contract):
        ms = contract["milestones"]
        q = CORE.prompt(
            contract,
            "milestones",
            outcome=decision["outcome"],
            mode_text=f", mode {decision['mode']}" if decision["mode"] else "",
            max=ms["max"],
            events=", ".join(contract["events"]),
            seconds=seconds,
            note_max=ms["note_max"],
        )
        reply = m.video(clip, fps, q, max_new_tokens=ms["max_new_tokens"], seed=s)[0]
        milestones, merr = CORE.check_milestones(
            CORE.parse_answer(reply), len(clip), fps, contract, decision["outcome"]
        )
        if milestones is None:
            fix = m.video(
                clip,
                fps,
                q,
                history=[(reply, f"Your answer does not follow the rules ({merr}). Give only the JSON object.")],
                max_new_tokens=ms["max_new_tokens"],
                seed=s,
            )[0]
            milestones, merr = CORE.check_milestones(
                CORE.parse_answer(fix), len(clip), fps, contract, decision["outcome"]
            )
    if a.order_check and decision["status"] == "judged":
        ok, why = CORE.order_applies(entry.get("motion_m"), contract)
        k = contract["order_check"]["frames"]
        later = CORE.order_frames(key, len(clip), k) if ok else None
        if later is None:
            order = {"applied": False, "reason": why or "too few frames"}
        else:
            reply = m.pictures(
                [clip[0], *(clip[i] for i in later)],
                CORE.prompt(contract, "order", last=k + 1),
                max_new_tokens=contract["order_check"]["max_new_tokens"],
                seed=s,
            )
            got = CORE.parse_order(CORE.parse_answer(reply), k)
            rho = CORE.spearman([float(i) for i in later], got) if got else None
            order = (
                {"applied": rho is not None, "rho": rho, "frames": k}
                if rho is not None
                else {"applied": False, "reason": "unparsable"}
            )
    return CORE.judged_row(
        entry,
        decision,
        records,
        judge_family=a.judge_family,
        key=key,
        frames=frames,
        sampled=s,
        milestones=milestones,
        milestones_error=merr,
        order=order,
        seconds=round(time.monotonic() - t0, 1),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="judge.py")
    ap.add_argument("--items", required=True)
    ap.add_argument("--reuse", default="")
    ap.add_argument("--videos", required=True, help="the local folder of the videos, by their bucket keys")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ffmpeg", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--judge-family", required=True)
    ap.add_argument("--votes", type=int, default=None)
    ap.add_argument("--milestones", default="auto", choices=CORE.MILESTONE_MODES)
    ap.add_argument("--order-check", type=int, default=0, choices=(0, 1))
    ap.add_argument("--reuse-on", type=int, default=1, choices=(0, 1))
    ap.add_argument("--run-id", required=True, help="with --reuse-on 0: the seed of this repeat's votes")
    a = ap.parse_args(argv)
    contract = CORE.load_contract()
    a.votes = a.votes or contract["votes"]["n"]
    if a.votes not in contract["votes"]["allowed"]:
        print(f"VOTES={a.votes}: one of {contract['votes']['allowed']}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "judge.log")
    got = json.loads(Path(a.items).read_text(encoding="utf-8"))
    csha, lsha = CORE.sha256_file(CORE.CONTRACT_PATH), CORE.sha256_file(CORE.LOCK_PATH)
    run_settings = CORE.settings(a.votes, a.milestones, bool(a.order_check))
    reuse = {}
    if a.reuse_on and a.reuse and Path(a.reuse).is_file():
        for line in Path(a.reuse).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            reuse.setdefault(row["key"], row)
    rows = list(got["excluded"])
    todo = []
    for entry in got["items"]:
        key = CORE.cache_key(entry["item"]["video_sha256"], a.model, a.revision, csha, lsha, run_settings)
        if key in reuse:
            rows.append(CORE.reused_row(reuse[key], entry, reuse[key]["reused_from"]))
        else:
            todo.append((entry, key))
    log(
        f"rollout judge: {len(got['items'])} rollouts, {len(rows) - len(got['excluded'])} reused, {len(todo)} to "
        f"judge, {len(got['excluded'])} excluded"
    )
    m = None
    if todo:
        t0 = time.monotonic()
        m = Model(a.model, a.revision)
        log(f"model loaded in {time.monotonic() - t0:.0f}s")
    for n, (entry, key) in enumerate(todo, 1):
        try:
            row = judge_one(m, entry, str(Path(a.videos) / entry["item"]["video"]), a, contract, key, log)
        except Exception as e:  # noqa: BLE001  (one rollout's failure is its error row; the run goes on)
            log(f"model error: {type(e).__name__}")
            row = CORE.error_row(entry["item"], "model")
        rows.append(row)
        if n % 10 == 0 or n == len(todo):
            log(f"judged {n} of {len(todo)}")
    with open(out / CORE.OUTCOMES_FILE, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    summary = CORE.summarize(
        rows,
        source=got["source"],
        contract_sha256=csha,
        not_read=got["not_read"],
        extra={
            "peak_gpu_gib": m.peak_gib() if m else None,
            "votes": a.votes,
            "milestones": a.milestones,
            "order_check": bool(a.order_check),
        },
    )
    (out / CORE.SUMMARY_FILE).write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    log(f"rows: {summary['status']}; excluded: {summary['excluded']}; errors: {summary['errors']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

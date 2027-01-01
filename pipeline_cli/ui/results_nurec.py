"""The Results of NuRec runs (reconstruction, render, render service), and the renderer and container check lines
(RUN_LINES) that AlpaSim runs show too."""

from __future__ import annotations

import re

from pipeline_cli.core import hints
from pipeline_cli.ui.common import (
    _REGION_PAT,
    as_profile,
    aws_profile,
    layout,
    stages,
)
from pipeline_cli.ui.results_words import (
    AB,
    _SHA_HEX,
    _clean,
    _count,
    _finite,
    _run_id,
    _short,
    _unreadable_note,
    fmt_s,
    sensor_word,
)


# --- AlpaSim runs (runs/alpasim/<id>/)
# stages.FORMATS TRAFFIC
TRAFFIC_WORDS = {
    "replay": "Replayed from the log",
    "catk": "Reactive (CATK)",
    "track_idm": "Logged paths, speeds that yield (track IDM)",
}
RENDERER_WORDS = {
    "nurec": "NuRec",
    "recorded": "Logged camera frames, after a NuRec pass",
    "omnidreams": "The OmniDreams world model makes the one front-wide camera",
    "sim-auto": "The Cosmos 3 (Nano Sim-Auto) world model makes the one front-wide camera",
}
EGO_WORDS = {"closed": "Closed loop", "logged": "Follows the logged path"}
# stages.DRIVER_TYPES in words, as parts.js driverName. A plugin's driver keeps its config's name
DRIVER_WORDS = {
    "vavam": "VaVAM",
    "vavam_video_model": "VaVAM",
    "alpamayo1": "Alpamayo (1)",
    "alpamayo1_5": "Alpamayo (1.5)",
    "alpamayo1_5_1cam": "Alpamayo (1.5) on the front-wide camera",
    "alpamayo1_5_cfg_guidance": "Alpamayo (1.5) with CFG guidance",
    "alpamayo2": "Alpamayo (2)",
    "alpamayo2_edge": "Alpamayo (2 Edge)",
    "alpamayo2_edge_1cam": "Alpamayo (2 Edge) on the front-wide camera",
    "a2e_robotics_1cam": "Alpamayo (2 Edge Robotics)",
    "manual": "Driven by hand",
}
# The alpagym_driver input of run_alpasim.sh (pai_find_run)
_ALPAGYM_DRIVER = re.compile(r"/runs/stage=alpagym/dt=[^/]+/run_id=([0-7][0-9a-hjkmnp-tv-z]{25})/driver/?$")
# run.json param a2e_checkpoint: an Alpamayo 2 Edge SFT run's checkpoint key (A2E_CHECKPOINT_RUN)
_A2E_CHECKPOINT = re.compile(r"(?:^|/)model/checkpoint-(\d{1,6})/?$")
# A driver on an AlpaGym run's weights (js/parts.js driverSay)
_TRAINED_DRIVER = re.compile(r"([^@]+)@alpagym:([0-7][0-9a-hjkmnp-tv-z]{25})")
# A Policy candidate's driver (scripts/alpasim_library.py CANDIDATE_TAG)
_CANDIDATE_DRIVER = re.compile(r"([^@]+)@candidate:([0-7][0-9a-hjkmnp-tv-z]{25})")


def driver_say(label) -> tuple[str, str | None]:
    """A driver label in words, as js/parts.js driverSay, and the AlpaGym run ID of its weights or None."""
    s = str(label or "")
    if trained := _TRAINED_DRIVER.fullmatch(s):
        return f"{DRIVER_WORDS.get(trained[1], trained[1])} from AlpaGym", trained[2]
    if cand := _CANDIDATE_DRIVER.fullmatch(s):
        return f"{DRIVER_WORDS.get(cand[1], cand[1])} candidate", None
    return DRIVER_WORDS.get(s, s), None


def driver_fact(label) -> list:
    """A batch's Driver fact, with a link to the AlpaGym run of its weights."""
    words, gym = driver_say(label)
    if gym:
        return [
            "Driver",
            f"{words.removesuffix(' AlpaGym')} alpagym/{gym}",
            {"b": "gpu", "dir": "alpagym", "run_id": gym},
        ]
    return ["Driver", words]


def driver_cell(label) -> str:
    """A driver in a batch table cell, with the short ID of its weights' run, so two runs of one config read apart."""
    s = str(label or "")
    run = _TRAINED_DRIVER.fullmatch(s) or _CANDIDATE_DRIVER.fullmatch(s)
    return f"{driver_say(s)[0]} {_short(run[2], 10)}" if run else driver_say(s)[0]


def _driver_facts(params: dict, doc: dict) -> list:
    """An AlpaSim run's driver facts, also of a plugin. Driver cameras: what it got on a scene of your own."""
    drv = params.get("driver")
    if not isinstance(drv, str) or not drv:
        return []
    src, dist = params.get("driver_source"), params.get("driver_plugin_dist")
    dist = dist if isinstance(dist, str) and dist else None
    name, trained = driver_say(drv)
    sha = lambda k: [_short(params.get(k)), {"copy": params.get(k)}] if params.get(k) else None  # noqa: E731
    ins = [e for e in doc.get("inputs") or [] if isinstance(e, dict)] if isinstance(doc.get("inputs"), list) else []
    gym = next(
        (
            m[1]
            for e in ins
            if e.get("name") == "alpagym_driver" and (m := _ALPAGYM_DRIVER.search(str(e.get("uri") or "")))
        ),
        trained,
    )
    # ALPAGYM_RUN records the weights as the alpagym_driver input (run_alpasim.sh)
    name = f"{name} from AlpaGym" if gym and not trained else name
    # A2E_CHECKPOINT_RUN: an SFT run's checkpoint, as the run's head says it
    ck = _A2E_CHECKPOINT.search(str(params.get("a2e_checkpoint") or ""))
    name = f"{name}, fine-tuned (checkpoint {int(ck[1])})" if ck else name
    lic = params.get("driver_plugin_license")
    cams = params.get("cameras")
    cams = cams if isinstance(cams, str) and cams not in ("driver", "wiz_extra", "renderer") else None
    plugin = src == "plugin"
    return [
        x
        for x in (
            ["Driver", f"{name}, a driver plugin" if plugin else name],
            ["Driver plugin", f"{dist}{f' ({lic})' if isinstance(lic, str) and lic else ''}"]
            if plugin and dist
            else None,
            ["Plugin model", params.get("driver_plugin_model_type")] if plugin else None,
            ["Plugin sha256", *sha("driver_plugin_sha256")] if plugin and sha("driver_plugin_sha256") else None,
            ["Weights sha256", *sha("driver_weights_sha256")] if sha("driver_weights_sha256") else None,
            ["Driver weights", f"alpagym/{gym}", {"b": "gpu", "dir": "alpagym", "run_id": gym}] if gym else None,
            ["Driver cameras", ", ".join(c for c in cams.split(",") if c)] if cams else None,
            ["Front camera", params.get("front_camera")] if params.get("front_camera") else None,
        )
        if x
    ]


# run.json params.container_imds (run_alpasim.sh alpasim_block_imds)
IMDS_WORDS = {
    "blocked": "Blocked: the run's containers cannot reach the instance metadata service (checked from a container)",
    "open-on-batch": "Open: a Batch job's containers can reach the instance metadata service",
}
# The page text names no review item
IMDS_OPEN = (
    "The containers of this Batch job could reach the instance metadata service (IMDS) and the job's credentials. "
    "An EC2 run drops that traffic before its first container"
)
GUARDRAIL_WORDS = {
    "cosmos-guardrail1": "Cosmos Guardrail: the text guardrail on the prompts of each session and face blur on every "
    "generated frame, fail closed"
}
# A world-model run's note, beside alpasim_batch's
WORLD_MODEL_RUN_NOTE = (
    f"{AB.WORLD_MODEL_NOTE} Its videos of PhysicalAI-AV scenes are confidential. Built on NVIDIA Cosmos."
)
# Runner lines that the page explains (run.json timings, guard_proxy.py): (id, pattern, lamp, words, log). The run
# page and the log view's marks (App.launch_spec log_marks) read it, so a pattern must work as a JavaScript RegExp
# too. A guardrail stop is a security stop: App.run offers no relaunch
GUARD_STOP = "guard-stop"
RUN_LINES = (
    (
        GUARD_STOP,
        r"guard_proxy: STOP",
        "failed",
        "A guardrail stop, which is a security stop: the Cosmos guardrails stopped the renderer on a prompt or a "
        "generated frame. Read why in wizard-output.log. The page offers no relaunch for it",
        "wizard-output.log",
    ),
    (
        "server-end",
        r"guard_proxy: END",
        "failed",
        "Not a security stop: the guardrail worker or the FlashDreams server of the renderer ended or did not start, "
        "or the proxy could not check a frame or the scene's camera, so the run failed. Read the renderer's log in the "
        "wizard's txt-logs, fix what it names, then launch again",
        "wizard-output.log",
    ),
    (
        "imds",
        # alpasim_block_imds FAIL lines only: a Batch refusal and a probe image pull name IMDS too
        r"FAIL: (cannot keep the containers off IMDS|a container still reaches IMDS|cannot check that the "
        r"containers are off IMDS|the Docker daemon does not answer)",
        "failed",
        "A security control: the containers of the run must not reach the instance metadata service (IMDS), so the "
        "run stops before its first container",
        "alpasim.log",
    ),
    ("imds-batch", r"WARNING: a Batch job: its containers can reach IMDS", "caution", IMDS_OPEN, "alpasim.log"),
    (
        "budget",
        r"FAIL: the billing guard leaves -?\d+ min",
        "failed",
        "The billing guard leaves too little time for what comes next: raise guard_min of [stages.alpasim] in "
        f"pai.toml, or fill the shared cache with the driver's weights first ({hints.cmd('cache fill')})",
        "alpasim.log",
    ),
    (
        "shared-gpu",
        r"the renderer and the driver share GPU 0",
        "idle",
        "One GPU: the renderer and the driver (VaVAM, Alpamayo (2 Edge) or a driver plugin) share GPU 0; Alpamayo "
        "(1.5) gets its own GPU",
        "alpasim.log",
    ),
    # Input errors of an own scene or a driver plugin (alpasim_renderer.sh), each with what to give
    (
        "scene-convert",
        r"FAIL: the scene cannot be converted for RENDERER=omnidreams",
        "failed",
        "The converter cannot use this scene from your drives: the scene: line above it in alpasim.log says why. "
        "Give what that line names (FRONT_CAMERA, START_OFFSET_US or NUREC_RUN), or run the scene with RENDERER=nurec",
        "alpasim.log",
    ),
    (
        "scene-why",
        # scripts/omnidreams_renderer/scene.py stderr: in the runner's log only, never a phase line
        r"(?:^|\n)scene: [A-Za-z_]\w*: ",
        "failed",
        "Why the converter cannot use the scene: give what this line names. No frame of the source near the start: "
        "NUREC_RUN=<run-id> takes the first frame from the NCore sequence of the scene's NuRec run",
        "alpasim.log",
    ),
    (
        "scene-frame",
        r"FAIL: RENDERER=omnidreams starts from the camera's frame at the rollout start",
        "failed",
        "The scene has no frame of the camera at the rollout start, and it is not the scene of a NuRec run: give "
        "NUREC_RUN=<run-id> (its NCore sequence has the frames), or a START_OFFSET_US at a frame of the scene",
        "alpasim.log",
    ),
    (
        "scene-start",
        r"FAIL: RENDERER=omnidreams starts an NVIDIA scene from its first frame",
        "failed",
        "The world model starts an NVIDIA scene from its first frame: drop START_OFFSET_US, or give a scene from your "
        "drives (NUREC_RUN)",
        "alpasim.log",
    ),
    (
        "scene-size",
        r"FAIL: DRIVER=\S+ takes frames of at least \d+x\d+ \(MIN_FRAME_HW of AlpaSim\), and RENDERER=omnidreams",
        "failed",
        "The driver gets the frames of the scene camera at that camera's own size, which is smaller than the driver "
        "takes: use DRIVER=vavam, or FRONT_CAMERA of a larger camera",
        "alpasim.log",
    ),
    (
        "scene-cameras",
        r"FAIL: RENDERER=omnidreams on a scene from your drives: .*drop WIZ_EXTRA",
        "failed",
        "The converter sets the one camera at the scene camera's own size: drop runtime.extra_cameras from WIZ_EXTRA",
        "alpasim.log",
    ),
    (
        "plugin-camera",
        r"FAIL: the driver plugin \S+ asks for another camera than the one \S+ of RENDERER=omnidreams",
        "failed",
        "The plugin's own driver config asks for another camera than the one camera of the renderer (the check: line "
        "above names it), so the run stopped before the renderer's downloads: give the plugin a driver config of that "
        "one camera, or run it with RENDERER=nurec",
        "alpasim.log",
    ),
    (
        "plugin-check",
        r"check: the driver plugin '[^']*' asks for another camera than the one",
        "failed",
        "What the plugin's driver config asks for, against the one camera of the renderer: its own config before the "
        "renderer's downloads, the composed config of the dry run before the wizard",
        "alpasim.log",
    ),
    (
        "dryrun",
        r"FAIL: the wizard's configs do not run the renderer that the runner set",
        "failed",
        "The wizard's dry-run configs do not run what the runner set, so the run stopped before the wizard: the check: "
        "line above says what differs (for a driver plugin, a camera other than the renderer's one camera)",
        "alpasim.log",
    ),
    # Warnings of an own scene or a plugin: the run goes on
    (
        "scene-fit",
        r"WARNING: the FTheta fit of ",
        "caution",
        "The FTheta camera of the scene differs from the scene camera's own model by more than the limit: between "
        "the FTheta camera that AlpaSim gives the driver and its frames (a driver that rectifies with it, such as "
        "VaVAM, is off by that much), or in our check of the backward polynomial that the server derives from the "
        "model's camera. renderer-scene.json camera.fit has the numbers",
        "alpasim.log",
    ),
    (
        "scene-shutter",
        r"WARNING: \S+ has a \S+ shutter: the video model's camera is global shutter",
        "caution",
        "The scene camera is not global shutter, and the video model's camera is: a warning, the run goes on",
        "alpasim.log",
    ),
    (
        "scene-distortion",
        r"WARNING: \S+ has an external distortion model, which the FTheta model leaves out",
        "caution",
        "The scene camera has an external distortion model (such as a windshield), which the FTheta camera leaves out: "
        "a warning, the run goes on",
        "alpasim.log",
    ),
    (
        "scene-map",
        r"WARNING: (?:no map \(SCENE_MAP or map\.xodr in the scene\)|map\.xodr gives no road boundary or lane line|"
        r"the scene's clipgt/ map has no road_boundary or lane_line)",
        "caution",
        "The world model gets no road or lane conditioning on this scene: give SCENE_MAP, a map that "
        f"{hints.cmd('map check')} passes. A warning, not a refusal",
        "alpasim.log",
    ),
    (
        "scene-black",
        r"WARNING: \d+ pixel\(s\) of \S+ have no ray in its own model or no pixel in the model's frame",
        "caution",
        "These pixels of the scene camera come back black in the driver's frames (renderer-scene.json "
        "camera.unmapped_px): a warning, the run goes on",
        "alpasim.log",
    ),
    (
        "plugin-gpu",
        r"WARNING: the driver plugin \S+ shares GPU 0 with the renderer",
        "caution",
        "A driver plugin on the renderer's GPU: if it needs more memory than the renderer leaves, launch on a type of 2 "
        f"GPUs ({' '.join(stages.OMNIDREAMS_ALPAMAYO_TYPES)})",
        "alpasim.log",
    ),
    (
        "keep-steps",
        r"WARNING: KEEP_STEPS=1: steps/ holds generated frames",
        "idle",
        f"The steps hold generated frames and stay in the run folder only: {hints.cmd('flywheel mine')} leaves "
        "world-model launches out, so the Policy export never takes them",
        "alpasim.log",
    ),
)
_RUN_LINE_RE = [(i, re.compile(p), kind, say, log) for i, p, kind, say, log in RUN_LINES]
_LINE_LAMP = {"failed": "Stopped the run", "caution": "Warning", "idle": "Note"}
# A world-model run's logs (scripts/alpasim_renderer.sh)
RENDERER_LOGS = ("alpasim.log", "wizard-output.log", "renderer-image-build.log")


def run_lines(doc) -> list[tuple[str, str, str, str, str]]:
    """The last run.json timings phase line of each RUN_LINES kind."""
    tm = doc.get("timings") if isinstance(doc, dict) and isinstance(doc.get("timings"), list) else []
    phases = [t["phase"] for t in tm if isinstance(t, dict) and isinstance(t.get("phase"), str)]
    out = []
    for i, rx, kind, say, log in _RUN_LINE_RE:
        hit = [p for p in phases if rx.search(p)]
        if hit:
            out.append((i, hit[-1], kind, say, log))
    return out


def guard_stopped(doc) -> bool:
    """A run that the Cosmos guardrails stopped: a security stop."""
    return any(i == GUARD_STOP for i, *_ in run_lines(doc))


def world_model(params) -> bool:
    return isinstance(params, dict) and params.get("renderer") in stages.WORLD_MODEL_RENDERERS


def _renderer_block(doc: dict, params: dict, names: set) -> dict | None:
    """The run's RUN_LINES with their words, and a world-model run's logs. None for a run with neither."""
    lines = run_lines(doc)
    if not lines and not world_model(params):
        return None
    kinds = {k for _, _, k, _, _ in lines}
    lamp = "failed" if "failed" in kinds else "caution" if "caution" in kinds else None
    return {
        "title": "Renderer and container checks",
        "columns": ["Line of the run"],
        "items": [
            {
                "name": line,
                "status": {"kind": kind, "word": _LINE_LAMP[kind]},
                "note": say,
                "files": [log] if log in names else [],
            }
            for _, line, kind, say, log in lines
        ],
        "files": [n for n in RENDERER_LOGS if n in names] if world_model(params) else [],
        **({"status": {"kind": lamp, "word": _LINE_LAMP[lamp]}} if lamp else {}),
    }


# gates.json evidence in words. GROUND=none: usdz_add_flat_ground.py does not open the scene, so its mesh is not known
EVIDENCE_SOURCE = {"nvidia": "NVIDIA scene", "nurec": "NuRec scene", "usdz": "your own USDZ"}
GROUND_WORDS = {
    "added": "flat ground added",
    "present": "ground mesh",
    "none": "ground as the scene has it (GROUND=none)",
}
CAMERA_WORDS = {"driver": "the driver's camera sizes", "wiz_extra": "cameras of the wizard overrides"}


def evidence_words(e: dict) -> str:
    def yes_no(k: str, yes: str, no: str, unknown: str | None = None) -> str | None:
        return yes if e.get(k) is True else no if e.get(k) is False else unknown

    cams = e.get("cameras") if isinstance(e.get("cameras"), str) else ""
    sized = [c for c in cams.split(",") if re.fullmatch(r"[A-Za-z0-9_]{1,96}=[0-9]{1,5}x[0-9]{1,5}", c)]
    words = [
        yes_no("map", "map", "no map", "map not recorded"),
        yes_no("actors", "other road users", "no other road user", "road users not recorded"),
        GROUND_WORDS.get(e.get("ground")),
        CAMERA_WORDS.get(cams)
        or (f"{len(sized)} camera{'s' if len(sized) != 1 else ''} at the scene's size" if sized else None),
        f"reconstruction {_clean(e['recon_quality'], 24)}" if isinstance(e.get("recon_quality"), str) else None,
        yes_no(
            "replay_offroad",
            "the logged drive leaves the road in the replay",
            "the logged drive stays on the road in the replay",
        ),
        EVIDENCE_SOURCE.get(e.get("source")),
    ]
    return ", ".join(w for w in words if w)


# run.json recon_quality (run_nurec.sh nurec_quality). Advisory: a failed validation is a caution, never a failed run
RECON_QUALITY = {
    "measured": ("ok", "Measured"),
    "failed": ("caution", "Not measured: the validation failed"),
    "absent": ("caution", "Not measured: no metrics"),
    "skipped_restored": ("idle", "Skipped: the training was restored"),
}
RECON_ABOUT = (
    "The fit of the scene on the logged camera views (NuRec validation), not novel-view quality: how well "
    "the scene renders the frames it was trained on. How to read PSNR: NVIDIA's Run NuRec Validation, "
    "docs.nvidia.com/nurec/nurec/run-validation.html"
)
TRAIN_STEPS = {"complete": "complete", "short": "short: the run ended INCOMPLETE", "unknown": "not known"}


PSNR_BETTER = " (higher is better)"


def _quality_block(p: dict, q) -> dict:
    """The Reconstruction quality block, with a row per camera."""
    kind, word = RECON_QUALITY.get(p.get("recon_quality"), ("idle", "Not recorded"))
    q = q if isinstance(q, dict) and not q.get("_unreadable") else {}
    agg = q.get("aggregated") if isinstance(q.get("aggregated"), dict) else {}
    stat = lambda m, k: _finite(agg[m].get(k)) if isinstance(agg.get(m), dict) else None  # noqa: E731
    fmt = lambda v, n: "" if v is None else f"{v:.{n}f}"  # noqa: E731
    frames = (
        [f for f in q.get("per_frame") or [] if isinstance(f, dict) and isinstance(f.get("camera"), str)]
        if isinstance(q.get("per_frame"), list)
        else []
    )
    steps = p.get("train_steps_state")
    reached, expected = (
        p.get(k) if isinstance(p.get(k), str) and p[k].isdigit() else "?"
        for k in ("train_steps_reached", "train_steps_expected")
    )
    psnr = stat("psnr_db", "mean")
    # No limit is set, so each measure names its good direction
    facts = [
        [
            "PSNR (dB)",
            None
            if psnr is None
            else f"mean {fmt(psnr, 2)}"
            + (f", worst {fmt(stat('psnr_db', 'min'), 2)}" if stat("psnr_db", "min") is not None else "")
            + PSNR_BETTER,
        ],
        [
            "SSIM",
            f"{fmt(stat('ssim', 'mean'), 3)} (higher is better, 1 = the same)"
            if stat("ssim", "mean") is not None
            else None,
        ],
        [
            "LPIPS",
            f"{fmt(stat('lpips', 'mean'), 3)} (lower is better, 0 = the same)"
            if stat("lpips", "mean") is not None
            else None,
        ],
        ["Frames", str(_count(q.get("frames"))) if _count(q.get("frames")) is not None else None],
        ["Training steps", f"{reached} of {expected} ({TRAIN_STEPS[steps]})" if steps in TRAIN_STEPS else None],
        # the NuRec commit that trained the scene (its images are built from source)
        [
            "NuRec commit",
            next(
                (
                    r[:12]
                    for r in (q.get("nurec_ref"), p.get("nurec_ref"))
                    if isinstance(r, str) and re.fullmatch(r"[0-9a-f]{40}", r)
                ),
                None,
            ),
        ],
    ]
    items = []
    cams = list(dict.fromkeys(f["camera"] for f in frames))
    for cam in cams:
        rows = [f for f in frames if f["camera"] == cam]
        vals = lambda m: [v for f in rows if (v := _finite(f.get(m))) is not None]  # noqa: E731
        ps = vals("psnr_db")
        items.append(
            {
                # as the tiles say it
                "name": _clean(sensor_word(cam, cams), 96),
                "name_title": _clean(cam, 96),
                "cells": [
                    str(len(rows)),
                    fmt(sum(ps) / len(ps), 2) if ps else "",
                    fmt(min(ps), 2) if ps else "",
                    *(fmt(sum(xs) / len(xs), 3) if (xs := vals(m)) else "" for m in ("ssim", "lpips")),
                ],
            }
        )
    return {
        "title": "Reconstruction quality",
        # A state only when the values are missing
        **({"status": {"kind": kind, "word": word}} if kind != "ok" else {}),
        "facts": [f for f in facts if f[1] is not None],
        "columns": ["Camera", "Frames", "PSNR mean (dB)", "PSNR min (dB)", "SSIM", "LPIPS"] if items else [],
        "items": items,
        "about": [RECON_ABOUT],
        # Open when measured: it says whether the scene is good
        **({"open": True} if items else {}),
    }


def _nurec_view_block(ctx: dict) -> dict | None:
    """Commands to look at a NuRec run's scene on the GPU workbench. No --yes: the plan resolves the scene and checks
    the app."""
    rid, region = _run_id(ctx), ctx.get("region") or ""
    names = ctx.get("names") or set()
    if not (
        any(n.endswith(".usdz") for n in names)
        and layout.RUN_ID_RE.fullmatch(rid)
        and re.fullmatch(_REGION_PAT, region)
    ):
        return None
    line = lambda app: as_profile(hints.cmd(["desktop", "open", app], nurec_run=rid, region=region), aws_profile())  # noqa: E731
    # In the Commands group, not the main column
    return {
        "title": "Look at the scene on the workbench",
        "place": "commands",
        "notes": [
            "Open the scene in the NuRec viewer on the GPU workbench's screen (the plan)",
            "Drive the scene in AlpaSim on the GPU workbench's screen (the plan)",
        ],
        "commands": [line("nurec-view"), line("alpasim-drive")],
    }


# run_nurec.sh HARVEST=1, as js/parts.js harvestSay. harvest_only 1 harvests the NuRec parent's scene, trains nothing
HARVEST_KIND = {"0": "Reconstruct and harvest assets", "1": "Harvest assets only"}
# The Step of a NuRec run that harvests, also after a reconstruction. Runs filters these apart from reconstructions
HARVEST_STEP = "Asset harvest"
HARVESTED_USDZ = "repackaged/repackaged.usdz"
_HARVEST_FILE = re.compile(r"harvest/assets/([A-Za-z0-9_.-]{1,64})/([A-Za-z0-9_.:-]{1,128})/[^/]+")
HARVEST_ABOUT = (
    "Asset Harvester makes a 3D asset of each object from the clip's camera views: a PLY of 3D Gaussians in "
    "harvest/assets/<class>/<track>/. repackaged.usdz is the scene with these assets in it. AlpaSim shows an asset "
    "only on an object that --asset-swap gives it (with --scene-edit): without it, the scene looks the same"
)


def harvest_kind(params) -> str | None:
    """None for a run that does not harvest."""
    p = params if isinstance(params, dict) else {}
    return HARVEST_KIND["1" if p.get("harvest_only") == "1" else "0"] if p.get("harvest") == "1" else None


def nurec_parent(doc) -> str | None:
    """The NuRec run whose scene this run harvested or drove (run.json parents)."""
    parents = doc.get("parents") if isinstance(doc, dict) and isinstance(doc.get("parents"), list) else []
    ids = (x.get("run_id") for x in parents if isinstance(x, dict) and x.get("stage") == "nurec")
    return next((r for r in ids if isinstance(r, str) and layout.RUN_ID_RE.fullmatch(r)), None)


_SWAP = re.compile(r"([A-Za-z0-9_.-]{1,40}):([A-Za-z0-9_.-]{1,40})")


HARVESTED_NOT_SHOWN = (
    "The scene holds harvested assets (repackaged.usdz), but no object takes one (--asset-swap): the render shows none"
)


def asset_swap(params: dict, doc: dict) -> tuple[list, str | None]:
    """The Asset swap fact (run_alpasim.sh SCENE_EDIT=1). A scene with assets and no swap gets only the note that it
    shows none."""
    pairs = [m.groups() for x in str(params.get("asset_swap") or "").split(",") if (m := _SWAP.fullmatch(x))]
    if not pairs:
        ins = doc.get("inputs") if isinstance(doc.get("inputs"), list) else []
        held = any(isinstance(e, dict) and str(e.get("uri") or "").endswith("/" + HARVESTED_USDZ) for e in ins)
        return [], HARVESTED_NOT_SHOWN if held else None
    said = ", ".join(f"object {o} → asset {a}" for o, a in pairs[:10]) + (" and more" if len(pairs) > 10 else "")
    scale = params.get("asset_swap_scale")
    text = said[:1].upper() + said[1:] + (f" · scale {_clean(scale, 8)}" if scale else "")
    src = nurec_parent(doc)
    link = [f"{text} · assets of nurec/{src}", {"b": "gpu", "dir": "nurec", "run_id": src}] if src else [text]
    return [["Asset swap", *link]], None


def _harvest_block(p: dict, doc: dict, ctx: dict) -> dict:
    """The Asset harvest block, a row per asset. A track asked for without an asset is a note: no view passed the
    parser's checks."""
    names = ctx.get("names") or set()
    files: dict[tuple[str, str], list[str]] = {}
    for n in sorted(names):
        if m := _HARVEST_FILE.fullmatch(n):
            files.setdefault((m.group(1), m.group(2)), []).append(n)
    assets = {k: v for k, v in files.items() if any(n.lower().endswith(".ply") for n in v)}
    asked = [t for t in str(p.get("harvest_tracks") or "").split(",") if t]
    # Asset Harvester drops a suffix "@…" of a track ID (scripts/run_nurec.sh compares the same way)
    missing = [t for t in asked if t.split("@")[0] not in {track for _, track in assets}]
    live, n = ctx.get("live"), len(assets)
    src = nurec_parent(doc) if p.get("harvest_only") == "1" else None
    kind = [
        "Run",
        f"{harvest_kind(p)}, from the scene of nurec/{src}" if src else harvest_kind(p),
        *([{"b": "gpu", "dir": "nurec", "run_id": src}] if src else []),
    ]
    tracks = ", ".join(_clean(t, 40) for t in asked[:10]) + (f" and {len(asked) - 10} more" if len(asked) > 10 else "")
    facts = [
        kind,
        ["Tracks", tracks or "Every track of the scene"],
        ["Assets", f"{n} PLY file{'s' if n != 1 else ''}, one per object, in harvest/assets/" if n else None],
        ["Scene with the assets", HARVESTED_USDZ if HARVESTED_USDZ in names else None],
    ]
    word = f"{n} asset{'s' if n != 1 else ''}"
    return {
        "title": "Asset harvest",
        **({} if live else {"status": {"kind": "ok", "word": word} if n else {"kind": "caution", "word": "No asset"}}),
        "facts": [f for f in facts if f[1]],
        "columns": ["Track", "Class"] if assets else [],
        "items": [
            {
                "name": _clean(track, 128),
                "cells": [_clean(cls, 64)],
                # the asset's video (its PLY is in Files)
                "files": [{"name": f, "label": f"the asset of track {track}"} for f in fs if f.endswith(".mp4")][:1],
            }
            for (cls, track), fs in sorted(assets.items(), key=lambda x: (x[0][1].zfill(12), x[0][0]))
        ],
        "notes": []
        if live or not missing
        else [f"No asset of track {', '.join(missing)}: no view passed the parser's checks (harvest.log)"],
        "about": [HARVEST_ABOUT],
        "open": True,
    }


def read_nurec(docs: dict, ctx: dict) -> dict:
    """`launch nurec`: the scene's road users (tracks of 3 s or more) and quality.json, which the CLI does not show
    (R-CONF). A scene without road users gives the collision and obstacle gates no evidence."""
    doc = docs.get("run.json") if isinstance(docs.get("run.json"), dict) else {}
    p = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    n = int(p["scene_tracks"]) if isinstance(p.get("scene_tracks"), str) and p["scene_tracks"].isdigit() else None
    by = [x.split(":") for x in str(p.get("scene_tracks_by_class") or "").split(",")]
    by_text = ", ".join(
        f"{c} {k}"
        for c, k in (x for x in by if len(x) == 2)
        if re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", c) and k.isdigit()
    )
    # Without a track count, the head says that the run wrote a scene
    outs = doc.get("outputs") if isinstance(doc.get("outputs"), list) else []
    scene = any(isinstance(o, dict) and str(o.get("uri") or "").endswith(".usdz") for o in outs)
    if n is None:
        status = {"kind": "ok", "word": "Scene written"} if scene else {"kind": "idle", "word": "Tracks not recorded"}
    elif n == 0:
        status = {"kind": "caution", "word": "No road users"}
    else:
        status = {"kind": "ok", "word": f"{n} track{'s' if n != 1 else ''}"}
    facts = [
        ["Other road users", f"{n} track{'s' if n != 1 else ''} of 3 s or more" if n is not None else None],
        ["By class", by_text or None],
    ]
    notes = (
        [
            "No track of 3 s or more: the collision and obstacle checks of a library on this scene will be No road "
            "users (NO_ACTORS). Put it in a library of its own"
        ]
        if n == 0
        else []
    )
    quality = _quality_block(p, docs.get("quality.json"))
    # No PSNR limit is set: a measured fit takes the neutral mark, never a ✓ with no reference
    psnr = next((v for k, v in quality.get("facts") or [] if k == "PSNR (dB)"), None)
    if psnr:
        mean, _, low = psnr.removeprefix("mean ").removesuffix(PSNR_BETTER).partition(", worst ")
        # No road users keeps its caution
        status = {
            "kind": "caution" if status["kind"] == "caution" else "idle",
            "word": f"PSNR {mean} dB mean"
            + (f", {low} dB worst" if low else "")
            + (f" · {status['word']}" if n is not None else ""),
        }
    elif (quality.get("status") or {}).get("kind") == "caution":
        status = {"kind": "caution", "word": f"{quality['status']['word']} · {status['word']}"}
    harvest = _harvest_block(p, doc, ctx) if p.get("harvest") == "1" else None
    only = harvest is not None and p.get("harvest_only") == "1"
    # A harvest only made assets, not a scene: the head counts them
    if only and harvest.get("status"):
        status = harvest["status"]
    return {
        "status": status,
        "facts": [f for f in facts if f[1] is not None],
        "columns": [],
        "items": [],
        "notes": notes,
        "blocks": [
            *([] if only else [quality]),
            *([harvest] if harvest else []),
            *[b for b in (_nurec_view_block(ctx),) if b],
        ],
    }


def line_nurec_params(params) -> dict | None:
    """A NuRec run's list Result when run.json params give it (a harvest or a caution). None: line_nurec reads
    quality.json."""
    if params.get("harvest") == "1" and params.get("harvest_only") == "1":
        return {"kind": "idle", "word": "Assets harvested"}
    if params.get("scene_tracks") == "0":
        return {"kind": "caution", "word": "No road users"}
    kind, word = RECON_QUALITY.get(params.get("recon_quality"), (None, None))
    return {"kind": kind, "word": word} if kind == "caution" else None


def line_nurec(q) -> dict | None:
    """A NuRec run's list Result from quality.json. None without a PSNR."""
    agg = q.get("aggregated") if isinstance(q, dict) and isinstance(q.get("aggregated"), dict) else {}
    stat = lambda m, k: _finite(agg[m].get(k)) if isinstance(agg.get(m), dict) else None  # noqa: E731
    psnr = stat("psnr_db", "mean")
    if psnr is None:
        return None
    lo, ssim = stat("psnr_db", "min"), stat("ssim", "mean")
    text = " · ".join(
        x
        for x in (f"worst {lo:.2f}\u00a0dB" if lo is not None else "", f"SSIM {ssim:.3f}" if ssim is not None else "")
        if x
    )
    # the neutral mark, as on the run page
    return {"kind": "idle", "word": f"PSNR {psnr:.2f}\u00a0dB", **({"text": text} if text else {})}


def line_nurec_render(params) -> dict | None:
    """`launch nurec-render`'s list Result from run.json params. A skipped Harmonizer kept raw renders that the
    operator did not ask for: a caution."""
    p = params if isinstance(params, dict) else {}
    st = p.get("harmonize_state")
    if st == "done":
        return {"kind": "ok", "word": "Harmonized", "text": ""}
    if st == "skipped":
        why = p.get("harmonize_reason")
        return {
            "kind": "caution",
            "word": "Harmonizer skipped",
            "text": f"raw renders kept: {why}" if isinstance(why, str) and why else "raw renders kept",
        }
    if p.get("harmonize") == "0":
        return {"kind": "ok", "word": "Raw renders", "text": "Harmonizer off"}
    return None


def _guard_words(hz) -> str | None:
    """harmonize.json's video guardrail by camera, in words. None without a camera."""
    gr = hz.get("guardrail") if isinstance(hz, dict) and isinstance(hz.get("guardrail"), dict) else {}
    video = gr.get("video") if isinstance(gr.get("video"), dict) else {}
    cam = lambda c: _clean(re.sub(r"_\d+fov$", "", str(c)).removeprefix("camera_").replace("_", " "), 40)  # noqa: E731
    ok = [cam(c) for c, v in video.items() if v == "pass"]
    bad = [cam(c) for c, v in video.items() if v != "pass"]
    if not video:
        return None
    if not bad:
        return f"Passed ({', '.join(ok)})"
    return f"Did not pass: {', '.join(bad)} (raw kept)" + (f"; passed: {', '.join(ok)}" if ok else "")


def read_nurec_render(docs: dict, ctx: dict) -> dict:
    """`launch nurec-render`: the Harmonizer's state and mode, and the whole reason of a skip."""
    doc = docs.get("run.json") if isinstance(docs.get("run.json"), dict) else {}
    p = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    line = line_nurec_render(p)
    mode, why = p.get("harmonize"), p.get("harmonize_reason")
    return {
        "status": {"kind": line["kind"], "word": line["word"]}
        if line
        else {"kind": "idle", "word": "Not yet" if ctx.get("live") else "Not recorded"},
        # The video guardrail fails closed: a camera that did not pass keeps its raw render
        "facts": [
            f
            for f in (
                ["Harmonizer", {"0": "Off", "1": "On"}.get(mode, mode)] if isinstance(mode, str) and mode else None,
                ["Cosmos guardrail", _guard_words(docs.get("harmonize.json"))],
            )
            if f and f[1]
        ],
        "columns": [],
        "items": [],
        "notes": [f"The raw renders are kept: {why}"]
        if p.get("harmonize_state") == "skipped" and isinstance(why, str) and why
        else [],
    }


# serve.json (run_nurec_serve.sh write_serve). guard: the stop without HOURS, 10 minutes before the billing guard
SERVE_SCHEMA = "nurec-serve/1"
SERVE_ENDS = {
    "idle": ("ok", "Stopped: idle"),
    "hours": ("ok", "Stopped: hours reached"),
    "guard": ("ok", "Stopped before the billing guard"),
    "renderer": ("failed", "Renderer ended"),
}
SERVE_SCENES = 8  # scene rows (a service takes up to stages.NUREC_SERVE_MAX_SCENES)
_SERVE_TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
_SCENE_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")  # the scene_id rule of scripts/own_scene.sh
_SERVE_IMAGE = re.compile(r"([a-z0-9][a-z0-9./_:-]{0,200})@sha256:([0-9a-f]{64})")


def _serve_time(v) -> str | None:
    """A serve.json time (…Z) in the page's form. None for any other value."""
    return f"{v[:10]} {v[11:19]} UTC" if isinstance(v, str) and _SERVE_TIME.fullmatch(v) else None


def _forward_cmd(stage: str, ctx: dict, local: int | None = None) -> str | None:
    """`runs forward <stage>/<run-id>` to copy (no --src-region: it reads the GPU region only). Built from the run
    folder's ID, never from a run file: the run's role writes those. The CLI finds the instance and refuses a run that
    does not serve."""
    rid = _run_id(ctx)
    if not layout.RUN_ID_RE.fullmatch(rid):
        return None
    words = hints.cmd(
        ["runs", "forward", f"{stage}/{rid}"], local_port=str(local) if local else None, region=ctx.get("region")
    )
    return as_profile(words, aws_profile())


def read_nurec_serve(docs: dict, ctx: dict) -> dict:
    """`launch nurec-serve`: the service of serve.json. The page shows the port forward to copy and starts nothing.
    serve.json holds no frame and no result value: the service takes scenes from the operator's drives only."""
    s = docs.get("serve.json")
    if not isinstance(s, dict) or s.get("_unreadable"):
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("serve.json")]}
    if s.get("schema") != SERVE_SCHEMA:
        return {
            "status": {"kind": "unknown", "word": "Other schema"},
            "notes": [f"serve.json: expected schema {SERVE_SCHEMA}"],
        }
    state, reason = s.get("state"), s.get("end_reason")
    serving = state == "serving" and bool(ctx.get("live"))
    end = SERVE_ENDS.get(reason) if state == "ended" else None
    idle, peak, conn, port = (_count(s.get(k)) for k in ("idle_minutes", "connections_peak", "connected_s", "port"))
    hours = s["hours"] if isinstance(s.get("hours"), str) and re.fullmatch(r"[1-9][0-9]?", s["hours"]) else None
    status = (
        {"kind": "running", "word": "Serving"}
        if serving
        else {"kind": end[0], "word": end[1]}
        if end
        else {"kind": "caution", "word": "End not recorded"}
        if state == "serving"
        else {"kind": "unknown", "word": "Ended" if state == "ended" else "Not known"}
    )
    line = _forward_cmd("nurec-serve", ctx) if serving else None
    stopped = {
        "idle": f"no connection for {idle} min" if idle else "no connection for its idle minutes",
        "hours": f"{hours} h after it was ready" if hours else "its hours after it was ready",
        "guard": "10 minutes before the billing guard",
        "renderer": "the renderer ended (renderer.log)",
    }.get(reason)
    p = (ctx.get("doc") or {}).get("params")
    served = p.get("served_s") if isinstance(p, dict) else None
    img = _SERVE_IMAGE.fullmatch(s["image"]) if isinstance(s.get("image"), str) else None
    facts = [
        ["Port forward", line, *([{"copy": line, "mono": True}] if line else [])],
        ["Idle stop", f"after {idle} min without a connection" if idle else None],
        ["Time limit", f"{hours} h after it is ready" if hours else "10 minutes before the billing guard"],
        ["Ends by", _serve_time(s.get("ends_by")) if serving else None],
        ["Stopped", stopped if end else None],
        ["Ready at", _serve_time(s.get("ready_at"))],
        ["Ended at", _serve_time(s.get("ended_at")) if state == "ended" else None],
        ["Served", fmt_s(int(served)) if end and isinstance(served, str) and served.isdigit() else None],
        # serve.json is written at a new peak and at the end: the connected time is whole only once it ended
        ["Connected", f"{fmt_s(conn)} (counted every 10 s)" if conn is not None and state == "ended" else None],
        ["Peak connections", str(peak) if peak is not None else None],
        ["Port", f"{port} on the instance's loopback" if port else None],
        ["Renderer image", f"{img.group(1)}@sha256:{img.group(2)[:12]}" if img else None],
    ]
    items = []
    for x in [x for x in (s.get("scenes") if isinstance(s.get("scenes"), list) else []) if isinstance(x, dict)][
        :SERVE_SCENES
    ]:
        run, sid, sha = x.get("nurec_run"), x.get("scene_id"), x.get("sha256")
        ok = isinstance(run, str) and bool(layout.RUN_ID_RE.fullmatch(run))
        items.append(
            {
                "name": run if ok else "?",
                "cells": [
                    sid if isinstance(sid, str) and _SCENE_ID.fullmatch(sid) else "",
                    sha[:12] if isinstance(sha, str) and _SHA_HEX.fullmatch(sha) else "",
                ],
                **({"link": {"b": "gpu", "dir": stages.runs_dir("nurec"), "run_id": run}} if ok else {}),
            }
        )
    notes = [
        *(
            [
                "Run the port forward in a terminal of the computer where your client runs, with your IAM credentials "
                f"(the Session Manager plugin of the AWS CLI): it puts port {stages.NUREC_SERVE_PORT} on "
                "127.0.0.1 there. This page starts nothing",
                "A client that keeps its gRPC channel open keeps the service; one that opens a connection for each "
                "request must not pause longer than the idle stop",
            ]
            if serving
            else []
        ),
        *(["No client connected while it served"] if end and conn == 0 else []),
        *(
            ["A request after the stop gets no answer: a new service is a new launch, with a new instance"]
            if end
            else []
        ),
    ]
    return {
        "status": status,
        "facts": [f for f in facts if f[1] is not None],
        "columns": ["NuRec run", "Scene", "sha256"] if items else [],
        "items": items,
        "notes": notes,
        "warnings": [
            *(
                [
                    "serve.json still says serving, but the run does not run: the runner wrote no end of the service "
                    "(nurec-serve.log)"
                ]
                if state == "serving" and not serving
                else []
            ),
            *(["The renderer ended while it served: renderer.log says why"] if reason == "renderer" else []),
        ],
        "files": [{"name": "renderer.log", "button": "Renderer log"}] if "renderer.log" in ctx.get("names", ()) else [],
    }


def line_nurec_serve(params) -> dict | None:
    """`launch nurec-serve`'s list Result from run.json params, which the runner records at its end."""
    p = params if isinstance(params, dict) else {}
    end = SERVE_ENDS.get(p.get("end_reason"))
    if not end:
        return None
    parts = [
        f"{word} {fmt_s(int(p[k]))}"
        for word, k in (("served", "served_s"), ("connected", "connected_s"))
        if isinstance(p.get(k), str) and p[k].isdigit()
    ]
    return {"kind": end[0], "word": end[1], "text": ", ".join(parts)}

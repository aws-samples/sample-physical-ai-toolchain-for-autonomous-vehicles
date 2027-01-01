#!/usr/bin/env python3
"""check.py: the checks of the OmniDreams renderer before its run (RENDERER=omnidreams;
docs/design/generative-simulation.md D8, D14). scripts/alpasim_renderer.sh calls it.

  python3 -I check.py scenes <scene_suites dir> <out.csv> <SCENE_IDS> [<SCENE_UUID>]
      every scene of the run is in public_2601_video_model or public_2604 of the pinned AlpaSim (with SCENE_UUID:
      that row), and <out.csv> (a scene suite file: clip_id, uuid, event_t0_us AUTO) gets their rows, each the row of the first of SUITES that has the
      scene: the wizard then runs that suite's own artifact of each scene, not the newest artifact of its ID
  python check.py dryrun <wizard log dir> --image <tag> --command <renderer command> --driver-gpu <n> --driver <preset>
                         [--plugin]
      the wizard's dry-run configs run what the runner set: the video_model renderer with the 8-frame chunks, one
      rollout at a time, the front-wide camera of the driver preset, and in docker-compose.yaml one renderer service of
      the image, on the compose bridge with no host port, no host access, no Hugging Face token, read-only mounts, GPU
      0 and exactly the renderer command; the driver on GPU <n>; no external service, and the runtime's one renderer
      address is that service's. --plugin: <preset> is a driver plugin's config, which must ask for exactly the one
      camera that the renderer makes (D32: the runtime's cameras, no extra camera, and the driver's use_cameras).
      The frame subsample of each preset of SUBSAMPLE (also the built-in Alpamayo 2 Edge plugin's, D35), and for every
      driver a warm-up (force_gt_duration_us) that holds the frames of its first plan. Needs PyYAML (uv run --with
      PIN_DRIVER_PLUGIN_PIP).
  python check.py plugin <the plugin's configs dir> <driver>
      D32 before the renderer's downloads: the same camera rules on what the plugin's own driver/<driver>.yaml sets
      after its defaults (its '# @package _global_' files: the runtime's cameras and extra cameras). Needs PyYAML.
Each finding is one line on stderr; the exit code is 1 when there is one.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

# As OMNIDREAMS_SUITES of stages.py, in pin order
SUITES = ("public_2601_video_model", "public_2604")
FRAME_US = 33_333  # one frame at 30 FPS, as AlpaSim's chunking presets
CHUNKS = {"fps": 30, "first_chunk_frames": 5, "chunk_frames": 8}  # +chunking=8frame (docs/renderers/omnidreams.md)
CAMERA = "camera_front_wide_120fov"
# Each preset's subsample of the 30 FPS frames: Alpamayo reads 10 Hz, VaVAM the latest frame. Alpamayo 2 Edge's own
# config (--plugin) also reads 10 Hz, as RENDERER_A2E_SUBSAMPLE of alpasim_renderer.sh (D35)
SUBSAMPLE = {"alpamayo1_5_1cam": 3, "vavam_video_model": 1, "alpamayo2_edge_1cam": 3}
# Service keys that reach the host (the list of scripts/driver_plugin.py)
HOST_KEYS = (
    "network_mode",
    "pid",
    "ipc",
    "uts",
    "userns_mode",
    "cgroup",
    "cgroup_parent",
    "privileged",
    "cap_add",
    "security_opt",
    "devices",
    "device_cgroup_rules",
    "sysctls",
    "volumes_from",
    "ports",
    "expose",
)
TOKENS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def scene_rows(suites_dir: Path, scene_ids: str, uuid: str = "") -> tuple[list[tuple[str, str]], list[str]]:
    """The (clip_id, uuid) row of each of the run's scenes (the first of SUITES that has the scene; with SCENE_UUID,
    the row of that artifact in any of them), and the findings. A suite is <suite id>.csv (clip_id, uuid, event_t0_us)
    in the pinned AlpaSim's data/scenes/scene_suites"""
    suites: dict[str, list[dict]] = {}
    for suite in SUITES:
        path = Path(suites_dir) / f"{suite}.csv"
        if path.is_file():
            with open(path, newline="", encoding="utf-8") as f:
                suites[suite] = list(csv.DictReader(f))
    if not suites:
        return [], [f"{suites_dir}: none of the suites {list(SUITES)} (the pinned AlpaSim has none)"]
    ids = list(dict.fromkeys(s.strip() for s in scene_ids.split(",") if s.strip()))
    if not ids:
        return [], ["no SCENE_IDS: RENDERER=omnidreams runs NVIDIA scenes of its suites"]
    known: dict[str, list[str]] = {}  # scene -> its artifacts, in the order of SUITES
    for rows in suites.values():
        for r in rows:
            known.setdefault(r["clip_id"], []).append(r["uuid"])
    err = [f"{s} is in none of the suites {list(SUITES)} of the pinned AlpaSim" for s in ids if s not in known]
    if uuid and not err and (len(ids) != 1 or uuid not in known[ids[0]]):
        err.append(f"SCENE_UUID {uuid} is not an artifact of {ids[0]} in the suites {list(SUITES)}")
    return ([] if err else [(s, uuid or known[s][0]) for s in ids]), err


def write_suite(out: Path, rows: list[tuple[str, str]]) -> None:
    """A scene suite file of the run; event_t0_us AUTO is the runtime's earliest valid hand-off, as in the suites"""
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["clip_id", "uuid", "event_t0_us"])
        w.writerows([s, u, "AUTO"] for s, u in rows)


def _get(doc, *keys):
    for k in keys:
        doc = doc.get(k) if isinstance(doc, dict) else None
    return doc


def _camera_findings(preset: str, found: dict) -> list[str]:
    """The D32 findings of what a plugin run sets: found may hold "cameras" (runtime.simulation_config.cameras),
    "extra" (runtime.extra_cameras) and "use" (the driver's inference.use_cameras); a key not in found is not checked."""
    err = []
    if "cameras" in found:
        cams = found["cameras"]
        ids = (
            [c.get("logical_id") for c in cams]
            if isinstance(cams, list) and all(isinstance(c, dict) for c in cams)
            else cams
        )
        if ids != [CAMERA]:
            err.append(f"runtime.simulation_config.cameras are {ids!r}, not the one {CAMERA}")
    if found.get("extra"):
        err.append("runtime.extra_cameras is set: the renderer makes no other camera and no other size")
    if "use" in found and found["use"] != [CAMERA]:
        err.append(f"the driver's inference.use_cameras is {found['use']!r}, not [{CAMERA!r}]")
    return [
        f"the driver plugin {preset!r} asks for another camera than the one {CAMERA} that RENDERER=omnidreams makes "
        f"({e}): give the plugin a driver config of that one camera, or run it with RENDERER=nurec"
        for e in err
    ]


def plugin_camera_errors(cfg: dict, driver: dict, preset: str) -> list[str]:
    """D32: a driver plugin beside the renderer asks for exactly the one camera that the renderer makes, else the run
    stops before the wizard: the runtime renders its cameras (runtime.simulation_config.cameras), registers its
    extra cameras (runtime.extra_cameras, which the video-model path takes only as a size that the principal point
    does not follow) and the driver reads its use_cameras."""
    inf = driver.get("inference") if isinstance(driver, dict) else None
    return _camera_findings(
        preset,
        {
            "cameras": _get(cfg, "runtime", "simulation_config", "cameras"),
            "extra": _get(cfg, "runtime", "extra_cameras"),
            "use": _get(inf, "use_cameras"),
        },
    )


_GLOBAL = re.compile(r"^#\s*@package\s+_global_\s*$", re.M)


def plugin_config_errors(configs: Path, preset: str) -> list[str]:
    """D32 before the renderer's downloads and build: what the plugin's own driver/<preset>.yaml sets, after its
    defaults in Hydra's order (_self_ last when not listed; a '# @package _global_' file sets runtime keys). What it
    leaves to AlpaSim's configs, the dry-run check reads later (plugin_camera_errors)."""
    import yaml  # uv run --with PIN_DRIVER_PLUGIN_PIP

    found: dict = {}

    def walk(name: str, seen: tuple) -> None:
        if name in seen:  # driver_plugin.py configs refused a cycle already
            return
        text = (configs / "driver" / f"{name}.yaml").read_text(encoding="utf-8")
        doc = yaml.safe_load(text) or {}
        if _GLOBAL.search(text):
            runtime = doc.get("runtime") if isinstance(doc.get("runtime"), dict) else {}
            sim = runtime.get("simulation_config") if isinstance(runtime.get("simulation_config"), dict) else {}
            if "cameras" in sim:
                found["cameras"] = sim["cameras"]
            if "extra_cameras" in runtime:
                found["extra"] = runtime["extra_cameras"]
            return
        order = [e for e in doc.get("defaults") or [] if isinstance(e, str)]
        for e in order if "_self_" in order else [*order, "_self_"]:
            if e != "_self_":
                walk(e, (*seen, name))
            elif isinstance(doc.get("inference"), dict) and "use_cameras" in doc["inference"]:
                found["use"] = doc["inference"]["use_cameras"]

    try:
        walk(preset, ())
    except (OSError, UnicodeDecodeError, AttributeError, TypeError, yaml.YAMLError) as e:
        return [f"{configs}/driver/{preset}.yaml: not readable ({type(e).__name__})"]
    # an interpolated value resolves only in the composed config, which the dry-run check reads
    return _camera_findings(preset, {k: v for k, v in found.items() if "${" not in str(v)})


def config_errors(cfg: dict, driver: dict, image: str, preset: str, plugin: bool = False) -> list[str]:
    err = []
    vm = _get(cfg, "runtime", "renderer", "video_model_config")
    vm = vm if isinstance(vm, dict) else {}
    if _get(cfg, "runtime", "renderer", "kind") != "video_model":
        err.append(f"runtime.renderer.kind is {_get(cfg, 'runtime', 'renderer', 'kind')!r}, not video_model")
    for k, want in CHUNKS.items():
        if vm.get(k) != want:
            err.append(f"runtime.renderer.video_model_config.{k} is {vm.get(k)!r}, not {want}")
    positive = vm.get("text_prompt_positive")
    if not isinstance(positive, str) or not positive.strip():
        err.append("runtime.renderer.video_model_config.text_prompt_positive is empty (the proxy refuses it)")
    step = _get(cfg, "runtime", "simulation_config", "control_timestep_us")
    if step != CHUNKS["chunk_frames"] * FRAME_US:
        err.append(f"runtime.simulation_config.control_timestep_us is {step!r}, not one chunk")
    n = _get(cfg, "runtime", "endpoints", "renderer", "n_concurrent_rollouts")
    if n != 1:
        err.append(f"runtime.endpoints.renderer.n_concurrent_rollouts is {n!r}, not 1")
    if _get(cfg, "wizard", "debug_flags", "use_localhost") is not False:
        err.append("wizard.debug_flags.use_localhost is not false (host networking is out of reach of the IMDS drop)")
    if _get(cfg, "wizard", "run_mode") != "ONESHOT":
        err.append(f"wizard.run_mode is {_get(cfg, 'wizard', 'run_mode')!r}, not ONESHOT")
    if _get(cfg, "wizard", "external_services"):
        err.append("wizard.external_services is set (a service outside the run, without the guardrail)")
    if _get(cfg, "services", "renderer", "image") != image:
        err.append(f"services.renderer.image is {_get(cfg, 'services', 'renderer', 'image')!r}, not {image}")
    inf = driver.get("inference") if isinstance(driver, dict) else None
    if plugin:  # its own config: the subsample is checked only for a preset of SUBSAMPLE
        err += plugin_camera_errors(cfg, driver, preset)
        if preset in SUBSAMPLE and _get(inf, "subsample_factor") != SUBSAMPLE[preset]:
            want = SUBSAMPLE[preset]
            err.append(f"the driver {preset!r} does not read the generated frames with subsample_factor {want}")
    elif preset not in SUBSAMPLE:
        err.append(f"the driver preset {preset!r} is none of {list(SUBSAMPLE)}")
    elif _get(inf, "use_cameras") != [CAMERA] or _get(inf, "subsample_factor") != SUBSAMPLE[preset]:
        err.append(f"the driver does not read the one {CAMERA} view with subsample_factor {SUBSAMPLE[preset]}")
    # the runner sets the warm-up of a built-in preset only
    return err + (warmup_errors(cfg, inf) if preset in SUBSAMPLE else [])


def warmup_errors(cfg: dict, inf) -> list[str]:
    """The driver plans only when its frame cache holds (context_length - 1) x subsample + 1 frames (AlpaSim
    frame_cache.min_frames_required): the frames of the force-GT time (the first chunk, then whole chunks, as AlpaSim's
    timing check takes) must hold them, else its first plan comes back empty. A driver config without an integer
    context_length is not checked."""
    ctx, sub = _get(inf, "context_length"), _get(inf, "subsample_factor")
    if not isinstance(ctx, int) or isinstance(ctx, bool):
        return []
    sub = sub if isinstance(sub, int) and not isinstance(sub, bool) and sub > 0 else 1
    gt = _get(cfg, "runtime", "simulation_config", "force_gt_duration_us")
    vm = _get(cfg, "runtime", "renderer", "video_model_config")
    vm = vm if isinstance(vm, dict) else {}
    first, chunk = vm.get("first_chunk_frames"), vm.get("chunk_frames")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (gt, first, chunk)):
        return [f"runtime.simulation_config.force_gt_duration_us is {gt!r}: no warm-up of whole chunks"]
    need = (ctx - 1) * sub + 1
    frames = first + chunk * max(0, (gt - first * FRAME_US) // (chunk * FRAME_US))
    if frames >= need:
        return []
    return [
        f"the warm-up (force_gt_duration_us {gt}) holds {frames} frames, the driver plans after {need} "
        f"(context_length {ctx}, subsample_factor {sub}): give the driver config a smaller context_length or "
        "subsample_factor, or run it with RENDERER=nurec"
    ]


def _gpus(svc: dict) -> list:
    devs = _get(svc, "deploy", "resources", "reservations", "devices") or []
    return [d for dev in devs if isinstance(dev, dict) for d in dev.get("device_ids") or []]


def command_matches(got, command: str) -> bool:
    """The compose writer's form of the renderer command (deployment/docker_compose.py at ALPASIM_REF): bash -c with
    a umask line, $ as $$, and the wizard's port for {port}."""
    if not (isinstance(got, list) and len(got) == 2 and got[0] == "-c" and isinstance(got[1], str)):
        return False
    want = re.escape("umask 0000\n" + command.replace("$", "$$")).replace(re.escape("{port}"), "[0-9]+")
    return re.fullmatch(want, got[1]) is not None


def compose_errors(compose: dict, image: str, command: str, driver_gpu: int) -> list[str]:
    services = compose.get("services") if isinstance(compose, dict) else None
    if not isinstance(services, dict):
        return ["docker-compose.yaml has no services"]
    mine = {n: s for n, s in services.items() if isinstance(s, dict) and s.get("image") == image}
    if len(mine) != 1:
        return [f"{len(mine)} services of docker-compose.yaml run {image}, not one"]
    (name, svc), err = next(iter(mine.items())), []
    for k in HOST_KEYS:
        if svc.get(k) not in (None, False, "", [], {}):
            err.append(f"{name}: {k}: {svc[k]!r} (the renderer stays on the compose bridge, no host port or access)")
    nets = compose.get("networks") if isinstance(compose.get("networks"), dict) else {}
    for n in svc.get("networks") or []:
        d = nets.get(n) if isinstance(nets.get(n), dict) else {}
        if (d.get("driver") or "bridge") != "bridge" or d.get("external"):
            err.append(f"{name}: network {n!r} is not a compose bridge network")
    if not svc.get("networks"):
        err.append(f"{name}: no compose network")
    # compose takes a list of K=V or a mapping (a key without a value passes the host's value through)
    raw = svc.get("environment") or []
    env = [k if v is None else f"{k}={v}" for k, v in raw.items()] if isinstance(raw, dict) else [str(e) for e in raw]
    if any(e.split("=", 1)[0] in TOKENS for e in env) or "HF_HUB_OFFLINE=1" not in env:
        err.append(f"{name}: the environment must run offline without the Hugging Face token")
    for v in svc.get("volumes") or []:
        if not isinstance(v, str) or not v.endswith(":ro"):
            err.append(f"{name}: volume {v!r} is not read-only")
    if _gpus(svc) != ["0"]:
        err.append(f"{name}: GPU {_gpus(svc)}, not 0")
    if not command_matches(svc.get("command"), command):
        err.append(f"{name}: the command is not the renderer command of the runner")
    drivers = [s for s in services.values() if isinstance(s, dict) and "alpasim_driver" in str(s.get("command"))]
    if not drivers or any(_gpus(s) != [str(driver_gpu)] for s in drivers):
        err.append(f"the driver does not run on GPU {driver_gpu}")
    return err


def network_errors(network: dict) -> list[str]:
    """The runtime's renderer addresses (generated-network-config.yaml): only the renderer service of the run, so
    that every session goes through the guardrail proxy."""
    ends = _get(network, "renderer", "endpoints")
    if isinstance(ends, list) and len(ends) == 1 and isinstance(ends[0], dict) and ends[0].get("managed") is True:
        return []
    return ["generated-network-config.yaml: the runtime's renderer is not exactly the renderer service of the run"]


def dryrun_errors(
    log_dir: Path, image: str, command: str, driver_gpu: int, preset: str, plugin: bool = False
) -> list[str]:
    import yaml  # uv run --with PIN_DRIVER_PLUGIN_PIP

    docs = {}
    for f in ("wizard-config.yaml", "driver-config.yaml", "docker-compose.yaml", "generated-network-config.yaml"):
        try:
            docs[f] = yaml.safe_load((log_dir / f).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
            return [f"{log_dir / f}: not readable ({type(e).__name__})"]
    return (
        config_errors(docs["wizard-config.yaml"] or {}, docs["driver-config.yaml"] or {}, image, preset, plugin)
        + compose_errors(docs["docker-compose.yaml"], image, command, driver_gpu)
        + network_errors(docs["generated-network-config.yaml"])
    )


def main(argv: list[str]) -> int:
    if len(argv) in (4, 5) and argv[0] == "scenes":
        rows, err = scene_rows(Path(argv[1]), argv[3], argv[4] if len(argv) == 5 else "")
        if not err:
            write_suite(Path(argv[2]), rows)
    elif len(argv) == 3 and argv[0] == "plugin":
        err = plugin_config_errors(Path(argv[1]), argv[2])
    elif (
        len(argv) in (10, 11)
        and argv[0] == "dryrun"
        and argv[2:9:2] == ["--image", "--command", "--driver-gpu", "--driver"]
        and argv[10:] in ([], ["--plugin"])
    ):
        err = dryrun_errors(Path(argv[1]), argv[3], argv[5], int(argv[7]), argv[9], argv[10:] == ["--plugin"])
    else:
        print(__doc__.split("\n\n", 1)[1], file=sys.stderr)
        return 2
    for e in err:
        print(f"check: {e}", file=sys.stderr)
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

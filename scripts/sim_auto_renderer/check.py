#!/usr/bin/env python3
"""check.py: the checks of the Sim-Auto renderer before its run (RENDERER=sim-auto;
docs/design/generative-simulation.md D8, D14, D36). scripts/sim_auto_renderer/sim_auto.sh calls it.

  python3 -I check.py scenes <scene_suites dir> <out.csv> <SCENE_IDS> [<SCENE_UUID>]
      the same as scripts/omnidreams_renderer/check.py scenes: every scene is in public_2601_video_model or public_2604
      of the pinned AlpaSim, and <out.csv> gets the row of each, so the wizard runs that suite's own artifact
  python check.py dryrun <wizard log dir> --image <tag> --command <renderer command> --driver-gpu <n> --driver <preset>
      the wizard's dry-run configs run what the runner set: the video_model renderer with the 12-frame chunks (first
      chunk 1 frame, 30 FPS, control step 399,996 us), one rollout at a time, the zero decision delay, the front-wide
      camera of the driver preset with its frame subsample, a warm-up (force_gt_duration_us) that holds the frames of
      its first plan, a positive prompt (which the proxy checks), and in docker-compose.yaml one renderer service of
      the image, on the compose bridge with no host port, no host access, no Hugging Face token, read-only mounts, GPU
      0 and exactly the renderer command; the driver on GPU <n>; with <n> above 0 no other service on GPU 0; no
      external service, and the runtime's one renderer address is that service's. Needs PyYAML (uv run --with PIN_DRIVER_PLUGIN_PIP).
Each finding is one line on stderr; the exit code is 1 when there is one. The rules that Sim-Auto shares with OmniDreams
(the suites, the compose and network checks, the warm-up rule) are those of scripts/omnidreams_renderer/check.py, which
sits next to this file on the instance as omnidreams_check.py.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAME_US = 33_333  # one frame at 30 FPS
# AlpaSim's chunking/cosmos3_sim_auto.yaml at ALPASIM_REF (tests/test_sim_auto_renderer.py reads it)
CHUNKS = {"fps": 30, "first_chunk_frames": 1, "chunk_frames": 12}
CONTROL_STEP_US = 399_996
CAMERA = "camera_front_wide_120fov"
# Each driver preset's subsample of the 30 FPS frames: Alpamayo reads 10 Hz, VaVAM the latest
SUBSAMPLE = {"alpamayo1_5_1cam": 3, "vavam_video_model": 1, "alpamayo2_edge_1cam": 3}


def omnidreams_check():
    """The module of scripts/omnidreams_renderer/check.py: next to this file as omnidreams_check.py (the instance), or in
    its own folder (the checkout)."""
    for path in (HERE / "omnidreams_check.py", HERE.parent / "omnidreams_renderer" / "check.py"):
        if path.is_file():
            spec = importlib.util.spec_from_file_location("omnidreams_check", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("check: no omnidreams_check.py next to check.py (pai infra deploy PhysicalAiAutoBase)")


oc = omnidreams_check()
SUITES = oc.SUITES


def config_errors(cfg: dict, driver: dict, image: str, preset: str) -> list[str]:
    err = []
    get = oc._get
    vm = get(cfg, "runtime", "renderer", "video_model_config")
    vm = vm if isinstance(vm, dict) else {}
    if get(cfg, "runtime", "renderer", "kind") != "video_model":
        err.append(f"runtime.renderer.kind is {get(cfg, 'runtime', 'renderer', 'kind')!r}, not video_model")
    for k, want in CHUNKS.items():
        if vm.get(k) != want:
            err.append(f"runtime.renderer.video_model_config.{k} is {vm.get(k)!r}, not {want}")
    positive = vm.get("text_prompt_positive")
    if not isinstance(positive, str) or not positive.strip():
        err.append("runtime.renderer.video_model_config.text_prompt_positive is empty (the proxy refuses it)")
    step = get(cfg, "runtime", "simulation_config", "control_timestep_us")
    if step != CONTROL_STEP_US or step != CHUNKS["chunk_frames"] * FRAME_US:
        err.append(f"runtime.simulation_config.control_timestep_us is {step!r}, not one chunk ({CONTROL_STEP_US})")
    if get(cfg, "runtime", "simulation_config", "planner_delay_us") != 0:
        err.append("runtime.simulation_config.planner_delay_us is not 0")
    n = get(cfg, "runtime", "endpoints", "renderer", "n_concurrent_rollouts")
    if n != 1:
        err.append(f"runtime.endpoints.renderer.n_concurrent_rollouts is {n!r}, not 1")
    if get(cfg, "runtime", "endpoints", "renderer", "skip") is not False:
        err.append("runtime.endpoints.renderer.skip is not false")
    if get(cfg, "wizard", "debug_flags", "use_localhost") is not False:
        err.append("wizard.debug_flags.use_localhost is not false (host networking is out of reach of the IMDS drop)")
    if get(cfg, "wizard", "run_mode") != "ONESHOT":
        err.append(f"wizard.run_mode is {get(cfg, 'wizard', 'run_mode')!r}, not ONESHOT")
    if get(cfg, "wizard", "external_services"):
        err.append("wizard.external_services is set (a service outside the run, without the guardrail)")
    if get(cfg, "services", "renderer", "image") != image:
        err.append(f"services.renderer.image is {get(cfg, 'services', 'renderer', 'image')!r}, not {image}")
    inf = driver.get("inference") if isinstance(driver, dict) else None
    if preset not in SUBSAMPLE:
        err.append(f"the driver preset {preset!r} is none of {list(SUBSAMPLE)}")
    elif get(inf, "use_cameras") != [CAMERA] or get(inf, "subsample_factor") != SUBSAMPLE[preset]:
        err.append(f"the driver does not read the one {CAMERA} view with subsample_factor {SUBSAMPLE[preset]}")
    # The warm-up must hold the first plan (OmniDreams' rule: its frames come from the first chunk and the whole chunks)
    return err + (oc.warmup_errors(cfg, inf) if preset in SUBSAMPLE else [])


def placement_errors(compose: dict, image: str, driver_gpu: int) -> list[str]:
    """With the driver on a GPU of its own (driver_gpu above 0), GPU 0 holds the renderer alone (its generator, Ludus and
    guardrail worker; D36): every other service that has a GPU in docker-compose.yaml has another one. On one GPU,
    every service shares GPU 0 (as OmniDreams)."""
    services = compose.get("services") if isinstance(compose, dict) else None
    if not isinstance(services, dict) or driver_gpu == 0:
        return []  # compose_errors names a compose file without services
    others = {n: s for n, s in services.items() if isinstance(s, dict) and s.get("image") != image}
    beside = sorted(n for n, s in others.items() if "0" in oc._gpus(s))
    if not beside:
        return []
    return [f"{', '.join(beside)} on GPU 0, beside the renderer (the runner gives the renderer GPU 0 alone)"]


def dryrun_errors(log_dir: Path, image: str, command: str, driver_gpu: int, preset: str) -> list[str]:
    import yaml  # uv run --with PIN_DRIVER_PLUGIN_PIP

    docs = {}
    for f in ("wizard-config.yaml", "driver-config.yaml", "docker-compose.yaml", "generated-network-config.yaml"):
        try:
            docs[f] = yaml.safe_load((log_dir / f).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
            return [f"{log_dir / f}: not readable ({type(e).__name__})"]
    return (
        config_errors(docs["wizard-config.yaml"] or {}, docs["driver-config.yaml"] or {}, image, preset)
        + oc.compose_errors(docs["docker-compose.yaml"], image, command, driver_gpu)
        + placement_errors(docs["docker-compose.yaml"], image, driver_gpu)
        + oc.network_errors(docs["generated-network-config.yaml"])
    )


def main(argv: list[str]) -> int:
    if len(argv) in (4, 5) and argv[0] == "scenes":
        rows, err = oc.scene_rows(Path(argv[1]), argv[3], argv[4] if len(argv) == 5 else "")
        err = [e.replace("RENDERER=omnidreams", "RENDERER=sim-auto") for e in err]
        if not err:
            oc.write_suite(Path(argv[2]), rows)
    elif (
        len(argv) == 10 and argv[0] == "dryrun" and argv[2:9:2] == ["--image", "--command", "--driver-gpu", "--driver"]
    ):
        err = dryrun_errors(Path(argv[1]), argv[3], argv[5], int(argv[7]), argv[9])
    else:
        print(__doc__.split("\n\n", 1)[1], file=sys.stderr)
        return 2
    for e in err:
        print(f"check: {e}", file=sys.stderr)
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

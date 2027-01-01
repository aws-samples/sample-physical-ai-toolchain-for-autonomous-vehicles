#!/usr/bin/env python3
"""compose_guard.py: rewrite and check the desktop's Docker Compose stacks (pai-cds, pai-cvat).

Standard library only (the DLAMI's python3.10; run it with python3 -I). The upstream compose files do not change.
The script rewrites `docker compose config --format json` (the resolved config) with the stack's policy from
compose_pins.json and checks the result. Only that result (~/pai-<stack>/compose.json) goes to
`docker compose -p <project> -f` (docs/design/desktop-search-and-labels.md D1).

  get --stack <s> --pins <json> <key>
      a policy value (a string as it is, a list one item per line)
  images --stack <s> --pins <json>
      the images to pull: "pull <repo>@sha256:…", and for an NGC base "ngc <ref> <digest>". Refuses if a digest is
      not recorded (the tag's index digest as a bare "sha256:…", without "<repo>@"). Recording one is a pin change
      (compose_pins.json)
  render --stack <s> --pins <json> --config <json> --images <json> [--var NAME=PATH …]
      --config: the JSON of upstream's config; --images: `docker image inspect` of the images (for their VOLUMEs);
      --var: the path of a $NAME in the policy. Writes the rewritten compose.json to stdout

The policy (one stack in compose_pins.json):
  drop          services to remove (also the depends_on entries that name them, and the networks and named volumes
                that only they use)
  add_services  services to add (long form; a bind source is $NAME)
  publish       service -> {container port: host port}, all on 127.0.0.1. No other port is published
  mounts        service -> {container path: named volume | $NAME (read-only bind) | null (remove)}
  env           service -> environment variables to override. "*" = every service that already has the variable
  env_remove    service -> name prefixes of environment variables to remove
  secrets       name -> {"file": $NAME/…, "services": [...]} (/run/secrets/<name> in those services; the value never
                goes into compose.json)
  env_files     $NAME/… (a KEY=value file) -> a marker variable. Services with that variable get the file as env_file
  exceptions    allow a host key (a host namespace and others) with this value for this service only
  binds         the places that bind mounts may come from ($NAME)
  images        tag -> digest. local_images are built locally (build: removed, pull_policy: never)
Refused: a host key without an exception (_COMPOSE_HOST_KEYS of scripts/driver_plugin.py, the same list as the
AlpaSim check); a bind outside the allowed places, of a host root (_HOST_MOUNTS) or of docker.sock; an anonymous
volume; an image VOLUME without a mount (it would stay forever); a second network; a port published beyond
127.0.0.1; an image without a digest; build:; an AWS key other than LocalStack's test; restart other than "no" (no
start before the IMDS block); PostgreSQL trust (a login without a password); secrets / configs / env_file
files outside the allowed places.
Exit codes: 0 = passed, 1 = refused (the reasons on stderr, nothing on stdout), 2 = usage error.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

LOOPBACK = "127.0.0.1"
AWS_KEYS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
AWS_TEST_VALUE = "test"  # LocalStack's default: it opens nothing outside the emulator
BRIDGE_OPT = "com.docker.network.bridge.name"
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_PINNED = re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}")
_PROJECT = re.compile(r"pai-[a-z]{1,10}")  # so the bridge name <project>0 fits the Linux limit of 15 characters


class PolicyError(Exception):
    """The policy and the input do not fit together (a usage error, exit code 2)."""


def _host_rules():
    """_COMPOSE_HOST_KEYS and _HOST_MOUNTS of scripts/driver_plugin.py. On the desktop the file is in the same
    directory (/usr/local/lib/pai, from desktop_setup.sh); in the repository it is in scripts/."""
    here = Path(__file__).resolve().parent
    for p in (here / "driver_plugin.py", here.parent.parent / "driver_plugin.py"):
        if p.is_file():
            spec = importlib.util.spec_from_file_location("pai_driver_plugin", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod._COMPOSE_HOST_KEYS, mod._HOST_MOUNTS
    raise SystemExit("compose_guard: driver_plugin.py not found next to compose_guard.py or in scripts/")


HOST_KEYS, HOST_MOUNTS = _host_rules()


def _repo(ref: str) -> str:
    """'quay.io/coreos/etcd:v3.5.5' -> 'quay.io/coreos/etcd' (the : of a registry port stays)."""
    ref = ref.split("@", 1)[0]
    name, _, tag = ref.rpartition(":")
    return name if name and "/" not in tag else ref


def _subst(value: str, var: dict[str, str]) -> str:
    if not value.startswith("$"):
        return value
    name, sep, rest = value[1:].partition("/")
    if name not in var:
        raise PolicyError(f"the policy uses ${name}: pass --var {name}=<path>")
    return var[name] + (sep + rest if sep else "")


def _under(path: str, root: str) -> bool:
    return os.path.commonpath([path, root]) == root


def _same(value, allowed) -> bool:
    if isinstance(value, list) and isinstance(allowed, list):
        return sorted(map(str, value)) == sorted(map(str, allowed))
    return value == allowed


def pinned_images(policy: dict) -> tuple[list[str], list[str]]:
    lines, err = [], []
    ngc = policy.get("ngc_base") or {}
    for ref, digest in sorted({**(policy.get("images") or {}), **ngc}.items()):
        if not (isinstance(digest, str) and _DIGEST.fullmatch(digest)):
            # The index digest, not the linux/amd64 one: docker pull records it in RepoDigests, where pai-install cds
            # checks it.
            err.append(
                f"{ref}: compose_pins.json has {json.dumps(digest)}, not the tag's index digest as a bare "
                f"sha256:<64 hex> (a pin change: docker buildx imagetools inspect {ref} "
                f"--format '{{{{json .Manifest}}}}' | jq -r .digest)"
            )
        elif ref in ngc:
            lines.append(f"ngc {ref} {digest}")
        else:
            lines.append(f"pull {_repo(ref)}@{digest}")
    return lines, err


def _uses(s: dict) -> tuple[set[str], set[str]]:
    """The networks and named volumes that a service uses. The config names each service's networks (a service
    without networks: joins compose's default; a service with network_mode joins none)."""
    nets = set(s.get("networks") or ({"default"} if not s.get("network_mode") else ()))
    return nets, {v.get("source") for v in s.get("volumes") or [] if v.get("type") == "volume"}


def render(config: dict, policy: dict, var: dict[str, str]) -> dict:
    """Apply the policy to upstream's config (errors() does the checks)."""
    project = policy["project"]
    out = copy.deepcopy(config)
    out["name"] = project
    services = out.setdefault("services", {})
    drop = set(policy.get("drop") or [])
    gone_nets, gone_vols = set(), set()
    for name in drop & set(services):
        nets, vols = _uses(services.pop(name))
        gone_nets |= nets
        gone_vols |= vols
    for s in services.values():
        dep = s.get("depends_on")
        if isinstance(dep, dict):
            s["depends_on"] = {k: v for k, v in dep.items() if k not in drop}
        elif isinstance(dep, list):
            s["depends_on"] = [d for d in dep if d not in drop]
        if not s.get("depends_on"):
            s.pop("depends_on", None)
    for name, svc in (policy.get("add_services") or {}).items():
        if name in services:
            raise PolicyError(f"add_services: {name} already exists upstream")
        svc = copy.deepcopy(svc)
        for v in svc.get("volumes") or []:
            if v.get("type") == "bind":
                v["source"] = _subst(v["source"], var)
        services[name] = svc
    for name in [
        *(policy.get("mounts") or {}),
        *(policy.get("env") or {}),
        *(policy.get("env_remove") or {}),
        *(policy.get("publish") or {}),
    ]:
        if name != "*" and name not in services:
            raise PolicyError(f"the policy names service {name}, which the config does not have")
    for name, mounts in (policy.get("mounts") or {}).items():
        s = services[name]
        vols = [v for v in s.get("volumes") or [] if v.get("target") not in mounts]
        for target, src in mounts.items():
            if src is None:
                continue
            if src.startswith("$"):
                vols.append({"type": "bind", "source": _subst(src, var), "target": target, "read_only": True})
            else:
                vols.append({"type": "volume", "source": src, "target": target})
                out.setdefault("volumes", {})[src] = {"name": f"{project}_{src}"}
        s["volumes"] = vols
    for name, prefixes in (policy.get("env_remove") or {}).items():
        environment = services[name].get("environment") or {}
        services[name]["environment"] = {k: v for k, v in environment.items() if not k.startswith(tuple(prefixes))}
    for name, env in (policy.get("env") or {}).items():
        for svc in services.values() if name == "*" else [services[name]]:
            environment = svc.get("environment") or {}
            # "*" changes only the services where upstream set the variable (it replaces the value, it adds nothing)
            environment.update(env if name != "*" else {k: v for k, v in env.items() if k in environment})
            svc["environment"] = environment
    for secret, spec in (policy.get("secrets") or {}).items():
        out.setdefault("secrets", {})[secret] = {"file": _subst(spec["file"], var)}
        for name in spec["services"]:
            if name not in services:
                raise PolicyError(f"secrets: {secret} names service {name}, which the config does not have")
            services[name].setdefault("secrets", []).append({"source": secret, "target": secret})
    for path, marker in (policy.get("env_files") or {}).items():
        path = _subst(path, var)
        users = [s for s in services.values() if marker in (s.get("environment") or {})]
        if not users:
            raise PolicyError(f"env_files: no service sets {marker} (the file {path} would reach nothing)")
        for s in users:
            s["env_file"] = [*(s.get("env_file") or []), path]
    publish = policy.get("publish") or {}
    local, images = policy.get("local_images") or [], policy.get("images") or {}
    for name, s in services.items():
        s.pop("ports", None)
        if name in publish:
            s["ports"] = [
                {"mode": "ingress", "target": int(t), "published": str(p), "host_ip": LOOPBACK, "protocol": "tcp"}
                for t, p in publish[name].items()
            ]
        s["restart"] = "no"
        (s.get("deploy") or {}).pop("restart_policy", None)
        img = s.get("image") or ""
        if img in local:
            s.pop("build", None)
            s["pull_policy"] = "never"
        elif isinstance(images.get(img), str) and _DIGEST.fullmatch(images[img]):
            s["image"] = f"{_repo(img)}@{images[img]}"
    # CDS's validate-env has no networks:, so compose adds default, which the check would refuse as a second network.
    for s in services.values():
        nets, vols = _uses(s)
        gone_nets -= nets
        gone_vols -= vols
    for key, gone in (("networks", gone_nets), ("volumes", gone_vols)):
        for name in gone:
            (out.get(key) or {}).pop(name, None)
    for n in (out.get("networks") or {}).values():
        if isinstance(n, dict):
            n.setdefault("driver_opts", {})[BRIDGE_OPT] = f"{project}0"
    return out


def _image_volumes(inspect: list) -> dict[str, set[str]]:
    vols: dict[str, set[str]] = {}
    for im in inspect if isinstance(inspect, list) else []:
        paths = set(((im.get("Config") or {}).get("Volumes")) or {})
        for ref in (im.get("RepoTags") or []) + (im.get("RepoDigests") or []):
            vols[ref] = paths
    return vols


def errors(cfg: dict, policy: dict, inspect: list, var: dict[str, str]) -> list[str]:
    """Whether the rewritten config meets the desktop's rules (the list of what fails)."""
    project = policy["project"]
    roots = [os.path.realpath(_subst(b, var)) for b in policy.get("binds") or []]
    exceptions = policy.get("exceptions") or {}
    local = policy.get("local_images") or []
    image_vols = _image_volumes(inspect)
    err: list[str] = []
    nets = cfg.get("networks") or {}
    if len(nets) != 1:
        err.append(f"networks {sorted(nets)}: exactly one network (its bridge {project}0 carries the IMDS drop)")
    for n, d in nets.items():
        d = d or {}
        if (d.get("driver") or "bridge") != "bridge" or d.get("external"):
            err.append(f"network {n}: not a bridge network that compose creates")
        if (d.get("driver_opts") or {}).get(BRIDGE_OPT) != f"{project}0":
            err.append(f"network {n}: bridge name is not {project}0")
    for v, d in (cfg.get("volumes") or {}).items():
        d = d or {}
        # A named volume of the local driver with driver_opts (o: bind, device: /) mounts any host path.
        if d.get("driver_opts") or (d.get("driver") or "local") != "local" or d.get("external"):
            err.append(f"volume {v}: driver options, another driver or an external volume (only plain named volumes)")

    def bind_ok(src: str) -> bool:
        real = os.path.realpath(src)
        return (
            not HOST_MOUNTS.fullmatch(real.rstrip("/") or "/")
            and "docker.sock" not in real
            and any(_under(real, r) for r in roots)
        )

    for name, s in sorted((cfg.get("services") or {}).items()):
        allowed = exceptions.get(name) or {}
        for k in HOST_KEYS:
            v = s.get(k)
            if v in (None, False, "", [], {}):
                continue
            if k not in allowed or not _same(v, allowed[k]):
                err.append(f"{name}: {k}: {v!r} (not the policy's exception for {name})")
        targets = set()
        for v in s.get("volumes") or []:
            targets.add(v.get("target"))
            kind = v.get("type")
            if kind == "volume" and not v.get("source"):
                err.append(f"{name}: anonymous volume at {v.get('target')} (nothing would remove it)")
            elif kind == "bind" and not bind_ok(v.get("source") or "/"):
                err.append(f"{name}: bind mount of {v.get('source')} (only under {', '.join(roots) or 'nothing'})")
            elif kind not in ("volume", "bind", "tmpfs"):
                err.append(f"{name}: volume type {kind!r}")
        img = s.get("image") or ""
        if "build" in s:
            err.append(f"{name}: build: (upstream build steps run in pai-install only, never in up)")
        if img in local:
            if s.get("pull_policy") != "never":
                err.append(f"{name}: local image {img} without pull_policy: never")
        elif not _PINNED.fullmatch(img):
            err.append(f"{name}: image {img!r} has no sha256 digest in compose_pins.json")
        if img not in image_vols:
            err.append(f"{name}: image {img!r} was not inspected (its VOLUMEs are unknown)")
        for path in sorted(image_vols.get(img, set()) - targets):
            err.append(f"{name}: image VOLUME {path} has no mount (an anonymous volume would outlive purge)")
        for p in s.get("ports") or []:
            if p.get("host_ip") != LOOPBACK or not p.get("published"):
                err.append(f"{name}: port {p.get('target')} published on {p.get('host_ip') or 'every interface'}")
        env = s.get("environment") or {}
        for k in AWS_KEYS:
            if k in env and env[k] != AWS_TEST_VALUE:
                err.append(f"{name}: {k} is set (containers get no AWS credentials, only LocalStack's test keys)")
        if str(env.get("POSTGRES_HOST_AUTH_METHOD", "")).lower() == "trust":
            err.append(f"{name}: POSTGRES_HOST_AUTH_METHOD=trust (a login without a password)")
        for f in s.get("env_file") or []:
            f = f.get("path") if isinstance(f, dict) else f
            if not bind_ok(f or "/"):
                err.append(f"{name}: env_file {f} (only under {', '.join(roots) or 'nothing'})")
        if s.get("restart") != "no":
            err.append(f'{name}: restart {s.get("restart")!r} (must be "no")')
    for kind in ("configs", "secrets"):
        for n, d in (cfg.get(kind) or {}).items():
            f = (d or {}).get("file")
            if f and not bind_ok(f):
                err.append(f"{kind} {n}: file {f} (only under {', '.join(roots) or 'nothing'})")
    return err


def _fail(err: list[str]) -> int:
    for e in err:
        print(f"compose_guard: {e}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="compose_guard.py", description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("get", "images", "render"):
        p = sub.add_parser(cmd)
        p.add_argument("--stack", required=True)
        p.add_argument("--pins", required=True)
        if cmd == "get":
            p.add_argument("key")
        if cmd == "render":
            p.add_argument("--config", required=True)
            p.add_argument("--images", required=True)
            p.add_argument("--var", action="append", default=[])
    a = ap.parse_args(argv)
    try:
        policy = json.loads(Path(a.pins).read_text(encoding="utf-8"))[a.stack]
    except (OSError, ValueError, KeyError) as e:
        print(f"compose_guard: no stack {a.stack!r} in {a.pins} ({e})", file=sys.stderr)
        return 2
    if not _PROJECT.fullmatch(str(policy.get("project", ""))):
        print(f"compose_guard: project {policy.get('project')!r} is not pai-<name>", file=sys.stderr)
        return 2
    if a.cmd == "get":
        v = policy.get(a.key)
        if v is None or isinstance(v, dict):
            print(f"compose_guard: {a.key} is not a value of {a.stack}", file=sys.stderr)
            return 2
        print("\n".join(v) if isinstance(v, list) else v)
        return 0
    if a.cmd == "images":
        lines, err = pinned_images(policy)
        if err:
            return _fail(err)
        print("\n".join(lines))
        return 0
    var = {}
    for item in a.var:
        name, sep, path = item.partition("=")
        if not (sep and re.fullmatch(r"[A-Z][A-Z0-9_]*", name) and path.startswith("/")):
            print(f"compose_guard: --var {item!r} is not NAME=/absolute/path", file=sys.stderr)
            return 2
        var[name] = path
    try:
        config = json.loads(Path(a.config).read_text(encoding="utf-8"))
        inspect = json.loads(Path(a.images).read_text(encoding="utf-8"))
        out = render(config, policy, var)
        err = errors(out, policy, inspect, var)
    except (OSError, ValueError, PolicyError) as e:
        print(f"compose_guard: {e}", file=sys.stderr)
        return 2
    if err:
        return _fail(err)
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())

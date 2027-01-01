#!/usr/bin/env python3
"""The import adapter of nuScenes: source nuscenes, form frames, origin fetched.

A scene is one scene of the mini split in v1.0-mini.tgz. The provider blurs faces and plates, so the source is pii
redacted. The bucket keeps no versions: the job reads the archive with IfMatch on its pinned ETag and refuses a
changed one before it uses a byte. Standard library at import, for python3 -I (docs/design/datasets.md D2, D3, D11).
"""

from __future__ import annotations

import json
import statistics
import tarfile
import zlib
from pathlib import Path, PurePosixPath

import dataset_adapters as A

BUCKET, REGION = "motional-nuscenes", "ap-northeast-1"
KEY = "public/v1.0/v1.0-mini.tgz"
UPSTREAM = f"s3://{BUCKET}/{KEY}"
VERSION = "v1.0-mini"  # the table folder of the archive
SIZE_PIN, ETAG_PIN = "NUSCENES_MINI_SIZE", "NUSCENES_MINI_ETAG"
# NCore's sensor ID -> the table channel (front first)
CAMERAS = {
    "camera_front": "CAM_FRONT",
    "camera_front_left": "CAM_FRONT_LEFT",
    "camera_front_right": "CAM_FRONT_RIGHT",
    "camera_back": "CAM_BACK",
    "camera_back_left": "CAM_BACK_LEFT",
    "camera_back_right": "CAM_BACK_RIGHT",
}
LIDAR_CHANNEL = "LIDAR_TOP"
SIZE = (1600, 900)  # each camera frame (the dataset paper; each sample_data's width and height)
# The whole mini split: mini_train and mini_val of the devkit's python-sdk/nuscenes/utils/splits.py
SCENES = (
    "scene-0061",
    "scene-0103",
    "scene-0553",
    "scene-0655",
    "scene-0757",
    "scene-0796",
    "scene-0916",
    "scene-1077",
    "scene-1094",
    "scene-1100",
)
_JPEG = b"\xff\xd8\xff"
_PNG = b"\x89PNG\r\n\x1a\n"

PROFILE = {
    "cameras": [
        {"id": cam, "lens": "pinhole", "width": SIZE[0], "height": SIZE[1], "fps": 12, "extrinsic": True}
        for cam in CAMERAS
    ],
    "camera_coverage": "surround",
    "lidar": {"count": 1, "beams": [32], "rate_hz": 20, "deskewed": True},
    "radar": {"count": 5},
    "imu": {"present": True},
    "gnss": {"present": True},
    "ego_pose": {"frame": "local"},
    "time_sync": "hardware_trigger",
    "labels": {"cuboids_3d": True, "tracks": True},
    "actors": {"track_ids_persist": True},
    "map": {"native": True, "format": "dataset_raster", "georef": "local"},
    "anonymisation": "blurred_by_provider",
}


def channels_of(want: dict) -> set:
    """The channels that the stream keeps: the plan's cameras, and with --ncore every camera and LIDAR_TOP."""
    cams = (want or {}).get("cameras") or list(CAMERAS)
    out = {CAMERAS[c] for c in cams if c in CAMERAS}
    if (want or {}).get("ncore"):
        out |= set(CAMERAS.values()) | {LIDAR_CHANNEL}
    return out


def member_wanted(name: str, channels) -> bool:
    """Whether the import uses the member: a table, a map PNG or a file of one of the channels."""
    p = PurePosixPath(name).parts
    if len(p) == 2:
        return (p[0] == VERSION and p[1].endswith(".json")) or (p[0] == "maps" and p[1].endswith(".png"))
    return len(p) == 3 and p[0] in ("samples", "sweeps") and p[1] in channels


def jpeg_check(path) -> None:
    """ValueError unless the file is a JPEG of SIZE that PIL reads as RGB (its SOI marker, then PIL)."""
    with open(path, "rb") as f:
        head = f.read(3)
    if head != _JPEG:
        raise ValueError("not a JPEG")
    from PIL import Image

    try:
        with Image.open(path, formats=["JPEG"]) as im:
            got = (im.format, im.mode, im.size)
    except Exception:  # noqa: BLE001  PIL raises OSError and others for a file that is no JPEG
        got = None
    if got != ("JPEG", "RGB", SIZE):
        raise ValueError(f"not an RGB JPEG of {SIZE[0]} x {SIZE[1]}")


def png_check(path) -> None:
    """ValueError unless the file starts as a PNG (its signature and IHDR): a map file of the map table."""
    with open(path, "rb") as f:
        head = f.read(16)
    if len(head) < 16 or head[:8] != _PNG or head[12:16] != b"IHDR":
        raise ValueError("the map file is not a PNG")


def _rate(ts: list) -> float:
    return round(1e6 / statistics.median(b - a for a, b in zip(ts, ts[1:])), 3)


def from_first_keyframe(frames: list) -> list:
    """A channel's frames from its first keyframe on: NCore's converter starts at the scene's first sample."""
    first = next((i for i, sd in enumerate(frames) if sd["is_key_frame"]), 0)
    return frames[first:]


def scene_index(tables, root: Path, name: str, channels) -> dict:
    """scene.json of one scene: token, time base, camera frames [UTC µs, path], frame counts, map file and measured
    facts. ValueError for a frame file that is missing or of another size."""
    scene = tables.scene(name)
    t0 = tables.time_base_us(name, CAMERAS.values())

    def files(channel: str) -> list:
        rows = []
        for sd in tables.frames(name, channel):
            rel = tables.path(sd)
            p = root / rel
            if p.is_symlink() or not p.is_file():
                raise ValueError(f"{rel[:120]}: not in the archive")
            if channel != LIDAR_CHANNEL and (sd["width"], sd["height"]) != SIZE:
                raise ValueError(f"{rel[:120]}: {sd['width']} x {sd['height']}, not {SIZE[0]} x {SIZE[1]}")
            rows.append([sd["timestamp"], str(p)])
        return rows

    cameras = {cam: files(ch) for cam, ch in CAMERAS.items() if ch in channels}
    if LIDAR_CHANNEL in channels:
        files(LIDAR_CHANNEL)
    counts = {ch: len(from_first_keyframe(tables.frames(name, ch))) for ch in (*CAMERAS.values(), LIDAR_CHANNEL)}
    lidar = tables.frames(name, LIDAR_CHANNEL)
    facts: dict = {}
    if len(lidar) > 1:
        ts = [sd["timestamp"] for sd in lidar]
        xyz = [tables.pose(sd)["translation"] for sd in lidar]
        facts = {
            "ego_pose": {
                "rate_hz": _rate(ts),
                "start_s": round((ts[0] - t0) / 1e6, 3),
                "end_s": round((ts[-1] - t0) / 1e6, 3),
                "largest_gap_s": round(max(b - a for a, b in zip(ts, ts[1:])) / 1e6, 3),
            },
            "trajectory": {"rate_hz": _rate(ts), "horizon_s": round((ts[-1] - ts[0]) / 1e6, 3)},
            "distance_m": round(sum(sum((p - q) ** 2 for p, q in zip(a, b)) ** 0.5 for a, b in zip(xyz, xyz[1:])), 1),
        }
    tracks = tables.tracks(name)
    facts["actors"] = {"cuboids": bool(tracks), "tracks": len(tracks)}
    if tracks:
        facts["actors"]["median_track_s"] = round(
            statistics.median((t[-1] - t[0]) / 1e6 for _, t in tracks.values()), 3
        )
    rel = tables.map_file(name)
    mp = root / rel if rel else None
    return {
        "root": str(root),
        "token": scene["token"],
        "t0_us": t0,
        "cameras": cameras,
        "counts": counts,
        "tracks": len(tracks),
        "map": str(mp) if mp is not None and mp.is_file() and not mp.is_symlink() else "",
        "facts": facts,
    }


class NuScenes(A.Adapter):
    source, form, origin, upstream = "nuscenes", "frames", "fetched", UPSTREAM
    origin_pins = {"size": SIZE_PIN, "etag": ETAG_PIN}
    cameras = tuple(CAMERAS)
    shard_scenes = 10  # each shard streams the whole archive: one shard for the mini split
    ncore, ncore_pip = True, "ncore-nuscenes"
    modification = "re-encoded from the JPEG frames to MP4 (H.264)"
    profile = PROFILE

    def upstream_client(self):
        """An S3 client of the public bucket that signs nothing (no credentials leave the job)."""
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config

        return boto3.client(
            "s3",
            region_name=REGION,
            config=Config(signature_version=UNSIGNED, retries={"max_attempts": 5, "mode": "standard"}),
        )

    def scenes(self, pinned) -> tuple:
        if not (pinned.pins.get("size") and pinned.pins.get("etag")):
            return [], [f"no pins {SIZE_PIN} and {ETAG_PIN} of {UPSTREAM}"]
        return [A.Scene(s) for s in SCENES], []

    def shard_bytes(self, pinned):
        size = str(pinned.pins.get("size", ""))
        return int(size) if size.isdigit() else None

    def plan_lines(self, pinned, scene_ids: list) -> list:
        return [
            f"read: each shard streams the whole {KEY.rsplit('/', 1)[1]} once from s3://{BUCKET} in {REGION}, unsigned "
            "(a data lake in another Region reads it across Regions: data transfer)"
        ]

    def _body(self, s3, etag: str):
        """GetObject of the archive, IfMatch on the pinned ETag. Refused for another ETag or no key."""
        import dataset_origin as O

        try:
            return s3.get_object(Bucket=BUCKET, Key=KEY, IfMatch=f'"{etag}"')["Body"]
        except Exception as e:  # noqa: BLE001  botocore's error
            code = O.error_code(e)
            if code in ("PreconditionFailed", "412", "NoSuchKey", "404"):
                raise O.Refused(
                    f"{UPSTREAM}: not the pinned archive ({code}): read the upstream change, then pin its size and "
                    f"ETag again ({SIZE_PIN}, {ETAG_PIN})"
                ) from None
            raise

    def read_archive(self, origin, root: Path, channels) -> list:
        """Stream the archive once into root, member_wanted only. Refused for an archive that is not the pinned tar.gz:
        none of its files is used then."""
        import dataset_origin as O

        size, etag = str(origin.pins.get("size", "")), str(origin.pins.get("etag", ""))
        if not size.isdigit():
            raise O.Refused(f"{SIZE_PIN}: no size in bytes")
        body = self._body(self.upstream_client(), etag)
        try:
            with origin.verify_etag(UPSTREAM, body, etag, int(size)) as stream:
                with tarfile.open(fileobj=stream, mode="r|gz") as tar:
                    got = O.extract(tar, root, lambda n: member_wanted(n, channels))
        except (tarfile.TarError, EOFError, zlib.error) as e:  # a read timeout or a full disk is no bad archive
            raise O.Refused(f"{UPSTREAM}: not a tar.gz archive that reads to its end ({type(e).__name__})") from None
        return got

    def fetch(self, origin, scenes: list, work: Path) -> list:
        import dataset_nutables as NT

        want = [sc for sc in scenes if sc.id in SCENES]
        if not want:
            return []  # the job records each scene as not in the origin
        root, channels = work / "nuscenes", channels_of(origin.want)
        self.read_archive(origin, root, channels)  # Refused: the shard fails, nothing is written
        try:
            tables, problem = NT.Tables(root / VERSION), ""
        except ValueError as e:
            tables, problem = None, f"the tables of {VERSION}: {str(e)[:240]}"
        out = []
        for sc in want:
            d = work / "scenes" / sc.id
            d.mkdir(parents=True)
            why, index = problem, {}
            if not why:
                try:
                    index = scene_index(tables, root, sc.id, channels)
                except ValueError as e:
                    why = str(e)[:300]
            (d / "scene.json").write_text(json.dumps({"problem": why, **index}))
            t0 = index.get("t0_us")
            out.append(
                A.Fetched(
                    sc,
                    str(d),
                    None if t0 is None else t0 * 1000,
                    {
                        "dataset": "nuScenes",
                        "version": VERSION,
                        "split": "mini",
                        "anonymisation": "faces and licence plates blurred by the provider (the dataset paper)",
                    },
                )
            )
        return out

    def _scene(self, fetched) -> dict:
        scene = json.loads((Path(fetched.dir) / "scene.json").read_text())
        if scene["problem"]:
            raise ValueError(scene["problem"])
        return scene

    def streams(self, fetched, cameras: list) -> dict:
        scene, out = self._scene(fetched), {}
        for cam in [c for c in self.cameras if c in cameras]:
            rows = scene["cameras"].get(cam)
            if not rows:
                continue  # the job refuses the scene: it lacks a camera of the plan
            frames = []
            for i, (t_us, path) in enumerate(rows):
                try:
                    jpeg_check(path)
                except (OSError, ValueError) as e:
                    raise ValueError(f"frame {i} of {cam}: {str(e)[:80]}") from None
                frames.append(A.Frame((t_us - scene["t0_us"]) * 1000, path))
            out[cam] = A.Camera(frames=tuple(frames))
        return out

    def measure(self, fetched) -> dict:
        return self._scene(fetched)["facts"]

    def maps(self, fetched, out_dir: Path):
        """The provider's raster map, byte for byte. No map.xodr: the raster holds no lanes."""
        scene = self._scene(fetched)
        if not scene["map"]:
            return None  # the job refuses the scene: the source holds a native map (its profile)
        png_check(scene["map"])
        return A.SceneMap(native=((Path(scene["map"]).name, scene["map"]),))

    def to_ncore(self, fetched, out_dir: Path, meta: dict):
        import adapter_nuscenes_ncore as NN  # next to this module (the job's /tmp)

        scene = json.loads((Path(fetched.dir) / "scene.json").read_text())
        cameras = {c: CAMERAS[c] for c in self.cameras}
        return NN.to_ncore(scene, fetched.scene.id, out_dir, cameras, meta.get("licence", {}))


ADAPTER = NuScenes()

#!/usr/bin/env python3
"""The import adapter of NVIDIA PhysicalAI-AV: source physicalai-av, form mp4, origin fetched from the Hugging Face Hub.

One clip is one drive with no date: its times count from the clip start. The nurec maps fall under the NVIDIA
Autonomous Vehicles NuRec Dataset License Agreement. No code of the dataset runs. Standard library at import
(docs/design/datasets.md D2).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import dataset_adapters as A

SOURCE = "physicalai-av"
REPOS = {
    "raw": "nvidia/PhysicalAI-Autonomous-Vehicles",
    "ncore": "nvidia/PhysicalAI-Autonomous-Vehicles-NCore",
    "nurec": "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec",
}
PINS = {"raw": "PAI_HF_DATASET_REV", "ncore": "HF_DATASET_REV", "nurec": "MAP_DATASET_REV"}
# The front camera first (--cameras front), then the others of the dataset card
CAMERAS = (
    "camera_front_wide_120fov",
    "camera_front_tele_30fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
    "camera_rear_tele_30fov",
)
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# Release 26.11 removed this clip (accident footage); licence §1 asks for the updated version
WITHDRAWN = frozenset({"b7546427-a80c-4982-889a-a1c73d7a10cc"})
CLIP_INDEX, FEATURES = "clip_index.parquet", "features.csv"
# The chunk layout of features.csv: the import compares it and never uses it as a format string
CHUNK = "camera/{camera}/{camera}.chunk_{{chunk_id:04d}}.zip"
MEMBERS = {"video": "{{clip_id}}.{camera}.mp4", "frame_timestamps": "{{clip_id}}.{camera}.timestamps.parquet"}
# sample_set/<release>/ of MAP_DATASET_REV (= scripts/cosmos3/usdz_map.py RELEASE)
NUREC_RELEASE = "26.04_release"
MAP_MEMBER = re.compile(r"clipgt/[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}\.parquet")
XODR, RIG = "map.xodr", "rig_trajectories.json"
SENSOR = r"[a-z0-9][a-z0-9_]{0,63}"
# Size caps (limits, not measured sizes)
MP4_MAX = 512 << 20  # one camera's 20 s video (about 15 MB)
PARQUET_MAX = 16 << 20  # a timestamps.parquet (about 600 rows)
INDEX_MAX = 256 << 20  # clip_index.parquet (about 11 MB)
FEATURES_MAX = 1 << 20  # features.csv (about 7 KB)
META_MAX = 1 << 20  # the NCore sequence meta (about 4 KB)
MAP_MEMBER_MAX = 256 << 20  # a member of the USDZ's map
MAP_TOTAL_MAX = 1 << 30
READERS = 4  # chunks read at the same time
# One framecrc line of a packet of the copied video stream (stream 0 of the output): <stream>, <dts>, <pts>, …
_PACKET = re.compile(r"0,\s*-?[0-9]+,")
_VIDEO = re.compile(r"Stream #0:[0-9]+[^\n]*: Video: ([a-z0-9_]+)")
# The clip writer decodes these with the pinned FFmpeg and encodes H.264
CODECS = ("h264", "hevc")

PROFILE = {
    "cameras": [{"id": c, "lens": "f-theta", "extrinsic": True} for c in CAMERAS],
    "camera_coverage": "surround",
    "lidar": {"count": 1, "beams": [128], "rate_hz": 10, "point_times": True},
    "gnss": {"present": False},
    "ego_pose": {"rate_hz": 100, "frame": "local"},
    "ego_box": True,
    "labels": {"cuboids_3d": True, "tracks": True},
    "actors": {"track_ids_persist": True},
    "anonymisation": "blurred_by_provider",
}


def _name_ok(name: str) -> bool:
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and ".." not in p.parts and "\\" not in name and "\0" not in name


def _extract(z: zipfile.ZipFile, info: zipfile.ZipInfo, dest: Path, cap: int) -> tuple:
    """Extract one member to dest (never the member's own name), capped as it reads, its CRC-32 checked by zipfile.
    Returns (sha256, bytes)."""
    import dataset_origin as O

    if info.file_size > cap:
        raise O.Refused(f"the member {info.filename[:120]!r} is larger than {cap >> 20} MiB")
    dest.parent.mkdir(parents=True, exist_ok=True)
    h, n = hashlib.sha256(), 0
    try:
        with z.open(info) as src, open(dest, "xb") as out:
            for block in iter(lambda: src.read(1 << 20), b""):
                n += len(block)
                if n > cap:
                    raise O.Refused(f"the member {info.filename[:120]!r} expands beyond {cap >> 20} MiB")
                h.update(block)
                out.write(block)
    except zipfile.BadZipFile as e:
        raise O.Refused(f"the member {info.filename[:120]!r}: {str(e)[:80]}") from None
    return h.hexdigest(), n


def _index(z: zipfile.ZipFile, what: str) -> dict:
    """{name: ZipInfo} of a zip index whose every name is a relative path without '..' (else the shard is refused)."""
    import dataset_origin as O

    infos = z.infolist()
    bad = [i.filename for i in infos if not _name_ok(i.filename)]
    if bad:
        raise O.Refused(f"{what}: the zip index names {bad[0][:120]!r} (an absolute name, '..' or a backslash)")
    out: dict = {}
    for i in infos:
        out.setdefault(i.filename, []).append(i)
    return out


def _one(index: dict, name: str, what: str):
    import dataset_origin as O

    got = index.get(name) or []
    if len(got) > 1:
        raise O.Refused(f"{what}: the zip index lists {name[:120]!r} {len(got)} times")
    return got[0] if got else None


def probe(mp4: str) -> tuple:
    """(codec name or "", frame count) of an MP4: the packet lines of a framecrc stream copy, as the wheel's FFmpeg
    prints no frame= for a stream copy."""
    import dataset_clips as C

    sp = C.split()
    r = sp._ffmpeg(
        sp.ffmpeg_bin(), "-hide_banner", "-f", "mp4", "-i", mp4, "-map", "0:v:0", "-c", "copy", "-f", "framecrc", "-"
    )
    frames = sum(1 for line in r.stdout.splitlines() if _PACKET.match(line))
    if r.returncode != 0 or not frames:
        raise ValueError(f"the mp4 does not probe (ffmpeg exit {r.returncode}, {frames} packets)")
    codec = _VIDEO.search(r.stderr)
    return (codec.group(1) if codec else ""), frames


def timestamps(path: str) -> list:
    """The frame times (µs after the clip start) of a timestamps.parquet. ValueError unless frame_index 0, 1, … with
    increasing times."""
    import pyarrow.parquet as pq

    try:
        t = pq.read_table(path, columns=["frame_index", "timestamp"])
    except Exception as e:  # noqa: BLE001  pyarrow raises several types for a file that is not this parquet
        raise ValueError(f"its timestamps.parquet does not read ({type(e).__name__})") from None
    idx, ts = t.column("frame_index").to_pylist(), t.column("timestamp").to_pylist()
    if (
        not ts
        or idx != list(range(len(idx)))
        or any(not isinstance(x, int) for x in ts)
        or any(b <= a for a, b in zip(ts, ts[1:]))
    ):
        raise ValueError("its timestamps.parquet is not frame_index 0, 1, … with increasing times")
    return ts


class NvidiaAv(A.Adapter):
    source, form, origin = SOURCE, "mp4", "fetched"
    upstream = "hf://datasets/" + REPOS["raw"]
    origin_pins, repos = dict(PINS), dict(REPOS)
    cameras = CAMERAS
    scene_pattern = UUID.pattern
    withdrawn = WITHDRAWN
    # About 15 MB a camera a clip, and up to 4 GB of NCore with --ncore: 20 clips fit the job's 200 GiB disk
    shard_scenes = 20
    ncore, ncore_pip = True, "ncore-pai"
    modification = "re-encoded from the provider's MP4 (H.264 or HEVC) to MP4 (H.264)"
    profile = PROFILE

    # --- the operator's plan (python3 -I, the trees without a token: folders and sizes) ----------------------------
    @staticmethod
    def _folders(origin, role: str, path: str) -> set:
        import dataset_origin as O

        try:
            return {PurePosixPath(f).name for f in origin.tree(role, path)["folders"]}
        except O.Missing:
            return set()

    def scenes(self, origin) -> tuple:
        ids = sorted(i for i in self._folders(origin, "ncore", "clips") if UUID.fullmatch(i) and i not in WITHDRAWN)
        return [A.Scene(i) for i in ids], ([] if ids else [f"no clips/<uuid>/ folder in {REPOS['ncore']}"])

    def plan_lines(self, origin, scene_ids: list) -> list:
        ncore = self._folders(origin, "ncore", "clips")
        maps = self._folders(origin, "nurec", f"sample_set/{NUREC_RELEASE}")
        n, none = len(scene_ids), [s for s in scene_ids if s not in maps]
        return [
            f"cameras: the chunk zips of {REPOS['raw']} at {PINS['raw']} (ranged reads of each clip's members; the "
            f"job finds each clip in {CLIP_INDEX})",
            f"ncore: {sum(s in ncore for s in scene_ids)} of {n} clips have an NCore (V4) copy in {REPOS['ncore']} "
            f"at {PINS['ncore']} (copied and checked with --ncore; for the others, the job converts the raw data with "
            "NVIDIA NCore's converter)",
            f"maps: {n - len(none)} of {n} clips have a NuRec scene in {REPOS['nurec']} at {PINS['nurec']} "
            f"({NUREC_RELEASE}; its map.xodr and clipgt/*.parquet, under the NVIDIA Autonomous Vehicles NuRec "
            "Dataset License Agreement)"
            + (f"; no map for {len(none)}: {', '.join(none[:5])}{' …' if len(none) > 5 else ''}" if none else ""),
        ]

    # --- the job -----------------------------------------------------------------------------------------------------
    def fetch(self, origin, scenes: list, work: Path) -> list:
        cams = [c for c in origin.want.get("cameras") or CAMERAS[:1] if c in CAMERAS]
        want = [s for s in scenes if UUID.fullmatch(s.id) and s.id not in WITHDRAWN]
        index = self._clip_index(origin, work, {s.id for s in want})
        self._check_features(origin, work, cams)
        maps = self._folders(origin, "nurec", f"sample_set/{NUREC_RELEASE}")
        held = [s for s in want if s.id in index]
        state = {
            s.id: {"chunk": index[s.id][0], "valid": index[s.id][1], "cameras": {}, "ncore": None, "nurec": None}
            for s in held
        }
        valid = [s for s in held if index[s.id][1]]  # streams() refuses the others: nothing more of them is read
        # One ranged view of each chunk for all its clips of the shard
        groups: dict = {}
        for s in valid:
            for cam in cams:
                groups.setdefault((cam, index[s.id][0]), []).append(s.id)
        with ThreadPoolExecutor(READERS) as pool:
            for got in pool.map(lambda g: self._chunk(origin, work, g[0], g[1], groups[g]), sorted(groups)):
                for uuid, cam, rec in got:
                    state[uuid]["cameras"][cam] = rec
        for s in valid:
            if origin.want.get("ncore"):
                nc = state[s.id]["ncore"] = self._ncore(origin, s.id, work / s.id / "ncore")
                if "none" in nc:
                    nc.update(self._raw(origin, s.id, index[s.id][0], work / s.id / "raw"))
            if s.id in maps:
                state[s.id]["nurec"] = self._nurec(origin, s.id, work / s.id / "nurec")
        out = []
        for s in held:
            d = work / s.id
            d.mkdir(parents=True, exist_ok=True)
            st = state[s.id]
            (d / "scene.json").write_text(json.dumps(st))
            nurec = st["nurec"] or {}
            out.append(
                A.Fetched(
                    s,
                    str(d),
                    None,
                    {
                        "dataset": "NVIDIA PhysicalAI-Autonomous-Vehicles",
                        "chunk": st["chunk"],
                        "members": {
                            cam: {k: c[k] for k in ("mp4_sha256", "timestamps_sha256") if k in c}
                            for cam, c in st["cameras"].items()
                        },
                        **(
                            {"nurec_scene": {k: nurec[k] for k in ("usdz", "bytes", "sha256", "members")}}
                            if nurec
                            else {}
                        ),
                        "anonymisation": "NVIDIA states reasonable efforts to anonymize the dataset (licence 4.9); "
                        "not checked by this pipeline",
                    },
                )
            )
        return out

    @staticmethod
    def _clip_index(origin, work: Path, ids: set) -> dict:
        """{clip UUID: (chunk, valid)} of the shard's clips that clip_index.parquet holds."""
        import dataset_origin as O
        import pyarrow.parquet as pq

        e = origin.entry("raw", CLIP_INDEX)
        if e["size"] > INDEX_MAX:
            raise O.Refused(f"{CLIP_INDEX}: more than {INDEX_MAX >> 20} MiB")
        path = origin.download("raw", CLIP_INDEX, work / CLIP_INDEX, e)
        t = pq.read_table(path)
        if not {"clip_id", "chunk"} <= set(t.column_names):
            raise O.Refused(f"{CLIP_INDEX}: no clip_id and chunk columns")
        valid = t.column("clip_is_valid").to_pylist() if "clip_is_valid" in t.column_names else [True] * t.num_rows
        out = {}
        for cid, chunk, ok in zip(t.column("clip_id").to_pylist(), t.column("chunk").to_pylist(), valid):
            if cid in ids:
                if not (isinstance(chunk, int) and 0 <= chunk <= 99999):
                    raise O.Refused(f"{CLIP_INDEX}: the chunk of a clip is not a chunk number")
                out[cid] = (chunk, ok is True)
        return out

    @staticmethod
    def _check_features(origin, work: Path, cams: list) -> None:
        """features.csv at the pin gives each camera of the plan the layout of CHUNK and MEMBERS."""
        import dataset_origin as O

        e = origin.entry("raw", FEATURES)
        if e["size"] > FEATURES_MAX:
            raise O.Refused(f"{FEATURES}: more than {FEATURES_MAX >> 10} KiB")
        path = origin.download("raw", FEATURES, work / FEATURES, e)
        with open(path, newline="", encoding="utf-8") as f:
            rows = {r.get("feature"): r for r in csv.DictReader(f)}
        for cam in cams:
            r = rows.get(cam) or {}
            try:
                files = json.loads(r.get("clip_files_in_zip") or "null")
            except ValueError:
                files = None
            want = {k: v.format(camera=cam) for k, v in MEMBERS.items()}
            if (
                r.get("chunk_path") != CHUNK.format(camera=cam)
                or not isinstance(files, dict)
                or any(files.get(k) != v for k, v in want.items())
            ):
                raise O.Refused(f"{FEATURES}: the camera {cam} is not in the layout of chunks that the import reads")

    @staticmethod
    def _chunk(origin, work: Path, cam: str, chunk: int, uuids: list) -> list:
        """[(uuid, camera, its record)] of one camera chunk: each clip's two members, or why it has none."""
        path = CHUNK.format(camera=cam).format(chunk_id=chunk)
        out = []
        with origin.ranged("raw", path) as f, zipfile.ZipFile(f) as z:
            index = _index(z, path)
            for uuid in uuids:
                names = {k: v.format(camera=cam).format(clip_id=uuid) for k, v in MEMBERS.items()}
                infos = {k: _one(index, n, path) for k, n in names.items()}
                if None in infos.values():
                    missing = [names[k] for k, i in infos.items() if i is None]
                    out.append((uuid, cam, {"missing": f"the chunk holds no {missing[0]}"}))
                    continue
                rec = {}
                for k, cap, ext in (("video", MP4_MAX, "mp4"), ("frame_timestamps", PARQUET_MAX, "timestamps")):
                    dest = work / uuid / "cameras" / (f"{cam}.mp4" if ext == "mp4" else f"{cam}.timestamps.parquet")
                    sha, n = _extract(z, infos[k], dest, cap)
                    origin.member("raw", path, names[k], n, sha)
                    rec[ext], rec[f"{ext}_sha256"] = str(dest), sha
                out.append((uuid, cam, rec))
        return out

    @staticmethod
    def _ncore(origin, uuid: str, dest: Path) -> dict:
        """The clip's NCore (V4) copy: each file checked, nothing else in the folder, the meta's IDs and stores. {dir,
        files, …}, {"none": …} without a copy, or {"error": …} that refuses the scene."""
        import dataset_origin as O

        seq = f"pai_{uuid}"
        try:
            listing = origin.tree("ncore", f"clips/{uuid}")
        except O.Missing:
            return {"none": f"no NCore (V4) copy of the clip in {REPOS['ncore']}"}
        files = {PurePosixPath(p).name: (p, e) for p, e in listing["files"].items()}
        stores = re.compile(rf"{re.escape(seq)}\.ncore4(?:-{SENSOR})?\.zarr\.itar")
        other = sorted(n for n in files if n != f"{seq}.json" and not stores.fullmatch(n))
        if other or listing["folders"] or f"{seq}.json" not in files or f"{seq}.ncore4.zarr.itar" not in files:
            return {
                "error": f"ncore: clips/{uuid}/ is not {seq}.json with its stores"
                + (f" ({other[0][:80]!r})" if other else "")
            }

        def get(name: str) -> None:
            origin.download("ncore", files[name][0], dest / name, files[name][1])

        with ThreadPoolExecutor(READERS) as pool:
            list(pool.map(get, sorted(files)))
        try:
            meta = json.loads((dest / f"{seq}.json").read_bytes()[: META_MAX + 1])
        except ValueError:
            return {"error": "ncore: the sequence meta is not JSON"}
        if not isinstance(meta, dict) or meta.get("sequence_id") != seq:
            return {"error": f"ncore: the sequence meta's sequence_id is not {seq}"}
        if (meta.get("generic_meta_data") or {}).get("source_clip_id") != uuid:
            return {"error": "ncore: the sequence meta's source_clip_id is not the clip"}
        listed = [st.get("path") for st in meta.get("component_stores") or () if isinstance(st, dict)]
        names = sorted(n for n in files if n != f"{seq}.json")
        if sorted(listed) != names:
            return {"error": "ncore: the sequence meta's component stores are not the store files"}
        for st in meta["component_stores"]:
            md5 = st.get("md5")
            if md5 is not None:
                h = hashlib.md5(usedforsecurity=False)  # the meta's own digest of the store
                with open(dest / st["path"], "rb") as f:
                    for block in iter(lambda: f.read(8 << 20), b""):
                        h.update(block)
                if h.hexdigest() != md5:
                    return {"error": f"ncore: the md5 of {st['path'][:80]} is not the sequence meta's"}
        sensors = {
            kind: sorted(
                {
                    s
                    for st in meta["component_stores"]
                    if isinstance(st, dict)
                    for s in ((st.get("components") or {}).get(kind) or {})
                }
            )
            for kind in ("cameras", "lidars")
        }
        return {
            "dir": str(dest),
            "files": sorted(files),
            "sequence_id": seq,
            **sensors,
            "meta": meta if len(json.dumps(meta)) <= 64 << 10 else {"component_stores": meta["component_stores"]},
        }

    @staticmethod
    def _raw(origin, uuid: str, chunk: int, dest: Path) -> dict:
        """The raw files that NCore's converter reads for a clip without a copy: {"raw": folder}, or {"unfit": why}. A
        bad file leaves only this clip without a sequence, and it keeps its camera clips."""
        import http.client

        import adapter_physicalai_av_ncore as PN
        import dataset_origin as O

        try:
            return {"raw": PN.fetch_raw(origin, uuid, chunk, CAMERAS, dest)["root"]}
        except (PN.Unfit, O.Refused, O.Missing, zipfile.BadZipFile, OSError, http.client.HTTPException) as e:
            shutil.rmtree(dest, ignore_errors=True)
            return {"unfit": f"no NCore sequence: {str(e)[:280] or type(e).__name__}"}

    @staticmethod
    def _nurec(origin, uuid: str, dest: Path):
        """NVIDIA's map of the clip from its NuRec scene's USDZ, by ranges, or None when the USDZ has no map."""
        import dataset_origin as O

        path = f"sample_set/{NUREC_RELEASE}/{uuid}/{uuid}.usdz"
        try:
            e = origin.entry("nurec", path)
        except O.Missing:
            return None
        got = {
            "usdz": path,
            "bytes": e["size"],
            "sha256": e.get("sha256"),
            "members": {},
            "native": [],
            "xodr": "",
            "rig": {},
        }
        with origin.ranged("nurec", path, e) as f, zipfile.ZipFile(f) as z:
            index = _index(z, path)
            picked = [_one(index, n, path) for n in sorted(index) if MAP_MEMBER.fullmatch(n) or n in (XODR, RIG)]
            if sum(i.file_size for i in picked) > MAP_TOTAL_MAX:
                raise O.Refused(f"{path}: the map members are larger than {MAP_TOTAL_MAX >> 20} MiB in total")
            if not any(i.filename != RIG for i in picked):
                return None
            for i in picked:
                sha, n = _extract(z, i, dest / i.filename, MAP_MEMBER_MAX)
                origin.member("nurec", path, i.filename, n, sha)
                got["members"][i.filename] = sha
        got["native"] = [[n, str(dest / n)] for n in sorted(got["members"]) if MAP_MEMBER.fullmatch(n)]
        rig = twb = None
        if RIG in got["members"]:
            try:
                doc = json.loads((dest / RIG).read_bytes())
                trajs = doc.get("rig_trajectories") if isinstance(doc, dict) else None
                rig = trajs[0] if isinstance(trajs, list) and len(trajs) == 1 and isinstance(trajs[0], dict) else None
                twb = doc.get("T_world_base") if rig else None
            except ValueError:
                rig = None
        if XODR in got["members"]:
            if rig:
                got["xodr"], got["rig"], got["twb"] = str(dest / XODR), rig, twb
            else:  # no poses to check it against: the map stays, as the source's own file
                got["native"].append([XODR, str(dest / XODR)])
        return got

    @staticmethod
    def _scene(fetched) -> dict:
        return json.loads((Path(fetched.dir) / "scene.json").read_text())

    def streams(self, fetched, cameras: list) -> dict:
        scene = self._scene(fetched)
        if not scene["valid"]:
            raise ValueError(f"{CLIP_INDEX} marks the clip not valid (clip_is_valid)")
        if isinstance(scene.get("ncore"), dict) and "error" in scene["ncore"]:
            raise ValueError(scene["ncore"]["error"])
        out = {}
        for cam in cameras:
            c = scene["cameras"].get(cam)
            if not c or "missing" in c:
                raise ValueError(f"{cam}: {(c or {}).get('missing', 'not read')}")
            ts = timestamps(c["timestamps"])
            codec, frames = probe(c["mp4"])
            if codec not in CODECS:
                raise ValueError(f"{cam}: the mp4's video stream is {codec or 'of no known codec'}, not H.264 or HEVC")
            if frames != len(ts):
                raise ValueError(f"{cam}: {frames} frames in the mp4, {len(ts)} rows in its timestamps.parquet")
            out[cam] = A.Camera(video=c["mp4"], t0_ns=ts[0] * 1000)
        return out

    def maps(self, fetched, out_dir: Path):
        """NVIDIA's map, never discarded. A map.xodr moves into the rig poses' frame as AlpaSim's map loader moves it
        (T_world_base), and NVIDIA's file stays byte for byte as native/map.xodr (docs/design/datasets.md D11)."""
        nurec = self._scene(fetched).get("nurec")
        if not nurec or not (nurec["native"] or nurec["xodr"]):
            return None
        native, xodr = [tuple(x) for x in nurec["native"]], nurec["xodr"]
        if xodr:
            import dataset_maps as M

            try:
                moved = M.scene_frame(Path(xodr), nurec["rig"], nurec.get("twb"), out_dir / "scene_frame" / XODR)
            except M.NotMoved as e:
                print(
                    f"{A.drive_id(SOURCE, fetched.scene.id)}: {XODR} not moved into the scene frame ({e}): kept as "
                    f"native/{XODR} only"
                )
                native.append((XODR, xodr))
                xodr = ""
            else:
                if str(moved) != xodr:
                    native.append((XODR, xodr))
                    xodr = str(moved)
        return A.SceneMap(native=tuple(native), xodr=xodr, rig=nurec["rig"] if xodr else {})

    def read_back(self, meta: Path, cameras: list, lidars: list) -> list:
        """The reasons (none: PASS) of a copied sequence's read-back: the meta's sensors, each with frames, and finite
        poses at the first and last frame."""
        import numpy as np
        from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4

        reasons = []
        try:
            loader = SequenceLoaderV4(SequenceComponentGroupsReader([meta]))
            if sorted(loader.camera_ids) != sorted(cameras):
                reasons.append("read_back:camera_ids")
            if sorted(loader.lidar_ids) != sorted(lidars):
                reasons.append("read_back:lidar_ids")
            for sid in cameras:
                cam = loader.get_camera_sensor(sid)
                if cam.frames_count < 1:
                    reasons.append(f"read_back:frames:{sid}")
                    continue
                t = cam.frames_timestamps_us
                ends = np.array([t[0][1], t[-1][0]], dtype=t.dtype)
                for node in ("rig", sid):
                    if not np.isfinite(loader.pose_graph.evaluate_poses(node, "world", ends)).all():
                        reasons.append(f"read_back:pose:{node}")
            for sid in lidars:
                if loader.get_lidar_sensor(sid).frames_count < 1:
                    reasons.append(f"read_back:frames:{sid}")
        except Exception as e:  # noqa: BLE001  a sequence that does not open or read is a FAIL
            return [f"read_back:{type(e).__name__}"]
        return sorted(set(reasons))

    def to_ncore(self, fetched, out_dir: Path, meta: dict):
        nc = self._scene(fetched).get("ncore")
        if nc and "raw" in nc:
            import adapter_physicalai_av_ncore as PN

            drive, uuid = A.drive_id(SOURCE, fetched.scene.id), fetched.scene.id
            print(f"{drive}: {nc['none']}: NVIDIA NCore's converter makes it from the raw dataset")
            doc = {
                "drive": drive,
                "origin": {
                    "repo": REPOS["raw"],
                    "copy": "converted by this import from the raw dataset: not a copy of the provider's",
                },
                "licence": {**meta.get("licence", {}), "modification": PN.MODIFICATION},
            }
            return PN.to_ncore(Path(nc["raw"]), uuid, CAMERAS, CAMERAS[0], out_dir, doc)
        if not nc or "dir" not in nc:
            if nc:
                why = nc.get("unfit") or nc.get("none", "no NCore (V4) copy")
                print(f"{A.drive_id(SOURCE, fetched.scene.id)}: {why}: camera clips only")
            return None
        seq, uuid = nc["sequence_id"], fetched.scene.id
        (out_dir / "sequence").mkdir(parents=True, exist_ok=True)
        for name in nc["files"]:  # the checked files, moved (one copy on the disk)
            os.replace(Path(nc["dir"]) / name, out_dir / "sequence" / name)
        reasons = self.read_back(out_dir / "sequence" / f"{seq}.json", nc["cameras"], nc["lidars"])
        files = []
        for name in nc["files"]:
            h, n = hashlib.sha256(), 0
            with open(out_dir / "sequence" / name, "rb") as f:
                for block in iter(lambda: f.read(8 << 20), b""):
                    h.update(block)
                    n += len(block)
            files.append({"path": f"sequence/{name}", "bytes": n, "sha256": h.hexdigest()})
        verdict = "FAIL" if reasons else "PASS"
        doc = {
            "schema": "physical-ai/ncore-checks",
            "schema_version": 1,
            "verdict": verdict,
            "reasons": reasons,
            "warnings": [],
            "drive": A.drive_id(SOURCE, uuid),
            "sequence_id": seq,
            "origin": {
                "repo": REPOS["ncore"],
                "path": f"clips/{uuid}/",
                "copy": "the provider's NCore (V4) copy, checked and unchanged",
            },
            "sensors": {"cameras": nc["cameras"], "lidars": nc["lidars"]},
            "sequence_meta": nc["meta"],
            "files": files,
            "bev_video": None,
        }
        if not reasons:  # the front camera and the first lidar from above, into checks/ (never a FAIL)
            import adapter_ncore as NC  # standard library at import

            NC.check_videos(doc, out_dir / "sequence" / f"{seq}.json", out_dir, CAMERAS[0])
        (out_dir / "checks").mkdir(parents=True, exist_ok=True)
        (out_dir / "checks" / "checks.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        return {"verdict": verdict, "reasons": reasons}


ADAPTER = NvidiaAv()

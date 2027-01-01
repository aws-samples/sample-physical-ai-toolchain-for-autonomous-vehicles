"""The PhysicalAI-AV import, offline: a fake Hub in the process and made-up repositories (docs/design/datasets.md D2,
D11)."""

import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import types
import urllib.error
import zipfile
from email.message import Message

import pytest
import yaml

import cfn
from helpers import RIG_Z, ROOT, SETTINGS_ENV, load_module, xodr_road
from test_dataset_import import ARTS, GPU, IM, LAKE, RESTRICTED, A, C, J, Launcher, dc
from test_dataset_import import _setup as import_setup
from test_dataset_import import fake_check_videos

import adapter_physicalai_av as P  # test_dataset_import puts containers/dataset_import on sys.path
import adapter_physicalai_av_ncore as PN
import dataset_maps as MP

L, RC = dc.L, dc.RC
SRC, CAM = "physicalai-av", "camera_front_wide_120fov"
UUID = "00000000-0000-4000-8000-000000000001"  # in -NCore and -NuRec
OTHER = "00000000-0000-4000-8000-0000000000a2"  # in neither: a raw clip only
DID = A.drive_id(SRC, UUID)
REV = {"raw": "1" * 40, "ncore": "2" * 40, "nurec": "3" * 40}
TOKEN = "hf_" + "t" * 34  # built at run time (tests/AGENTS.md)
CDN = "https://cdn.example.test/"
RECORDS = yaml.safe_load((ROOT / "containers/dataset_import/physicalai-av.records.example.yaml").read_text())
SOURCE = {**RECORDS["sources"][0], "allowed_regions": ["us-east-2", GPU]}
LICENCE = RECORDS["licences"][0]


# --- a fake Hub: the tree API and the resolve redirect to a CDN with Range reads --------------------------------------
class Answer(io.BytesIO):
    def __init__(self, body: bytes, status=200, headers=None, url=""):
        super().__init__(body)
        self.status, self._url, self.headers = status, url, Message()
        for k, v in (headers or {}).items():
            self.headers[k] = v

    def geturl(self):
        return self._url

    def getcode(self):
        return self.status


class Hub:
    """repos {role: {path: bytes}} at REV. A redirect to the CDN carries only Request.headers, as urllib's does."""

    PAGE = 2  # the real tree API: 1000

    def __init__(self, files: dict, plain=("features.csv",)):
        self.files, self.plain, self.calls, self.cdn = files, plain, [], {}

    def entry(self, role, path):
        data = self.files[role][path]
        if path.rsplit("/", 1)[-1] in self.plain or path.endswith(f"pai_{UUID}.json"):
            git = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
            return {"type": "file", "path": path, "size": len(data), "oid": git}
        sha = hashlib.sha256(data).hexdigest()
        return {
            "type": "file",
            "path": path,
            "size": len(data),
            "oid": "f" * 40,
            "lfs": {"oid": sha, "size": len(data)},
        }

    def _role(self, repo, commit):
        role = next((r for r, name in P.REPOS.items() if name == repo), None)
        if role is None or commit != REV[role]:
            raise urllib.error.HTTPError("x", 404, "Not Found", Message(), None)
        return role

    def open(self, req, timeout=None):
        url = req.full_url
        self.calls.append((url, dict(req.headers), dict(req.unredirected_hdrs)))
        hub = "https://huggingface.co/"
        if url.startswith(CDN):
            assert "Authorization" not in req.headers and not req.unredirected_hdrs, "the token reached the CDN"
            return self._range(self.cdn[url], req.headers.get("Range"), url)
        assert url.startswith(hub)
        rest = url[len(hub) :].split("?")[0]
        authed = req.unredirected_hdrs.get("Authorization") == f"Bearer {TOKEN}"
        assert "Authorization" not in req.headers, "a header that a redirect would carry"
        if rest.startswith("api/datasets/"):
            return self._tree(url, rest[len("api/datasets/") :], authed)
        repo, _, tail = rest[len("datasets/") :].partition("/resolve/")
        org, name = repo.split("/")
        commit, _, path = tail.partition("/")
        role = self._role(f"{org}/{name}", commit)
        if not authed:
            h = Message()
            h["X-Error-Code"] = "GatedRepo"
            raise urllib.error.HTTPError(url, 401, "Unauthorized", h, None)
        if path not in self.files[role]:
            raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)
        signed = f"{CDN}{hashlib.sha256(path.encode()).hexdigest()}?sig=abc"
        self.cdn[signed] = self.files[role][path]
        self.calls.append((signed, dict(req.headers), {}))
        assert "Authorization" not in req.headers
        return self._range(self.cdn[signed], req.headers.get("Range"), signed)

    @staticmethod
    def _range(data, rng, url):
        if not rng:
            return Answer(data, 200, {"Content-Length": str(len(data))}, url)
        a, z = (int(x) for x in rng.split("=")[1].split("-"))
        z = min(z, len(data) - 1)
        return Answer(data[a : z + 1], 206, {"Content-Range": f"bytes {a}-{z}/{len(data)}"}, url)

    def _tree(self, url, rest, authed):
        repo_tail, _, rest = rest.partition("/tree/")
        commit, _, path = rest.partition("/")
        path = path.replace("%2F", "/").split("?")[0]
        role = self._role(repo_tail, commit)
        cursor = int(url.split("cursor=")[1]) if "cursor=" in url else 0
        names = sorted(
            {
                p[len(path) + 1 :].split("/")[0] if path else p.split("/")[0]
                for p in self.files[role]
                if not path or p.startswith(path + "/")
            }
        )
        if not names:
            raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)
        out = []
        for n in names[cursor : cursor + self.PAGE]:
            full = f"{path}/{n}" if path else n
            e = (
                self.entry(role, full)
                if full in self.files[role]
                else {"type": "directory", "path": full, "size": 0, "oid": "d" * 40}
            )
            if "lfs" in e and not authed:  # a gated repository hides the sha256
                e = {**e, "lfs": {**e["lfs"], "oid": "*" * 64}}
            out.append(e)
        more = cursor + self.PAGE < len(names)
        base = url.split("?")[0]
        headers = (
            {"Link": f'<{base}?expand=false&recursive=false&limit=1000&cursor={cursor + self.PAGE}>; rel="next"'}
            if more
            else {}
        )
        return Answer(json.dumps(out).encode(), 200, headers, url)


# --- the made-up repositories -----------------------------------------------------------------------------------------
def _parquet(columns: dict) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    buf = io.BytesIO()
    pq.write_table(pa.table(columns), buf)
    return buf.getvalue()


def _zip(members: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for name, data in members.items():
            z.writestr(zipfile.ZipInfo(name), data)
    return buf.getvalue()


def _features() -> bytes:
    lines = ["feature,directory,chunk_path,clip_files_in_zip"]
    for cam in P.CAMERAS:
        files = json.dumps(
            {
                "video": f"{{clip_id}}.{cam}.mp4",
                "frame_timestamps": f"{{clip_id}}.{cam}.timestamps.parquet",
                "blurred_boxes": f"{{clip_id}}.{cam}.blurred_boxes.parquet",
            }
        ).replace('"', '""')
        lines.append(f'{cam},camera,camera/{cam}/{cam}.chunk_{{chunk_id:04d}}.zip,"{files}"')
    return ("\n".join(lines) + "\n").encode()


def _mp4(tmp_path, frames: int, encoder: str = "libx264") -> bytes:
    out = tmp_path / "testsrc.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x36:rate=30",
            "-frames:v",
            str(frames),
            "-c:v",
            encoder,
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(out),
        ],
        check=True,
        timeout=120,
    )
    return out.read_bytes()


def _rig():
    return {
        "T_rig_world_timestamps_us": [i * 100_000 for i in range(61)],
        "T_rig_worlds": [[[1, 0, 0, float(x)], [0, 1, 0, 0], [0, 0, 1, RIG_Z], [0, 0, 0, 1]] for x in range(61)],
    }


NATIVE = b"PAR1 lanes of NVIDIA's map \x00\xff PAR1"


def _repos(mp4=b"mp4 bytes", rows=246, chunk_extra=None, ncore_extra=None, meta=None):
    """{role: {path: bytes}}. UUID and OTHER are in chunk 0 of the front camera."""
    ts = _parquet({"frame_index": list(range(rows)), "timestamp": [33_333 * i for i in range(rows)]})
    members = {}
    for clip in (UUID, OTHER):
        members |= {
            f"{clip}.{CAM}.mp4": mp4,
            f"{clip}.{CAM}.timestamps.parquet": ts,
            f"{clip}.{CAM}.blurred_boxes.parquet": b"boxes",
        }
    raw = {
        "clip_index.parquet": _parquet({"clip_id": [UUID, OTHER], "chunk": [0, 0], "clip_is_valid": [True, True]}),
        "features.csv": _features(),
        f"camera/{CAM}/{CAM}.chunk_0000.zip": _zip({**members, **(chunk_extra or {})}),
    }
    seq = f"pai_{UUID}"
    stores = {
        f"{seq}.ncore4.zarr.itar": os.urandom(64),
        f"{seq}.ncore4-{CAM}.zarr.itar": os.urandom(96),
        f"{seq}.ncore4-lidar_top_360fov.zarr.itar": os.urandom(80),
    }
    doc = meta or {
        "sequence_id": seq,
        "generic_meta_data": {"source_clip_id": UUID, "source_repo_id": P.REPOS["raw"], "source_revision": REV["raw"]},
        "component_stores": [
            {
                "path": n,
                "md5": hashlib.md5(b, usedforsecurity=False).hexdigest(),
                "components": (
                    {"cameras": {CAM: {}}}
                    if CAM in n
                    else {"lidars": {"lidar_top_360fov": {}}}
                    if "lidar" in n
                    else {"poses": {}}
                ),
            }
            for n, b in stores.items()
        ],
    }
    ncore = {
        f"clips/{UUID}/{seq}.json": json.dumps(doc).encode(),
        **{f"clips/{UUID}/{n}": b for n, b in {**stores, **(ncore_extra or {})}.items()},
    }
    usdz = _zip(
        {
            "metadata.yaml": b"scene_id: clipgt-x\n",
            "map.xodr": xodr_road().encode(),
            "clipgt/lanes.parquet": NATIVE,
            "rig_trajectories.json": json.dumps({"rig_trajectories": [_rig()]}).encode(),
            "frames/0.jpg": b"\xff\xd8\xff",
        }
    )
    nurec = {
        f"sample_set/{P.NUREC_RELEASE}/{UUID}/{UUID}.usdz": usdz,
        f"sample_set/{P.NUREC_RELEASE}/{UUID}/{CAM}.mp4": b"preview",
    }
    return {"raw": raw, "ncore": ncore, "nurec": nurec}


def _setup(tmp_path, scene=UUID, ncore=False, revision=REV):
    """No staged origin, pins.env of REV and the HF token in the job's environment."""
    pins = {P.PINS[r]: v for r, v in REV.items()}
    s3, env, run_id, path = import_setup(tmp_path, LICENCE, {}, SOURCE, scene, pins, ncore=ncore, revision=revision)
    return s3, {**env, "HF_TOKEN": TOKEN, "IMPORT_NCORE_SET": P.ADAPTER.ncore_pip}, run_id, path


def _run(s3, env, pins, hub) -> int:
    return J.run_job(
        s3,
        LAKE,
        RESTRICTED,
        env=env,
        clients=lambda region: s3,
        adapter_of={SRC: P.ADAPTER}.__getitem__,
        pins_path=str(pins),
        hub=hub,
    )


def _fake_video(monkeypatch, frames=246, duration=8.2, codec="h264"):
    """The probe, the duration and the cut, without ffmpeg."""
    sp = C.split()
    monkeypatch.setattr(P, "probe", lambda mp4: (codec, frames))
    monkeypatch.setattr(sp, "ffmpeg_bin", lambda: "/usr/bin/false")
    monkeypatch.setattr(sp, "probe_duration", lambda ff, src: duration)
    monkeypatch.setattr(
        sp,
        "cut",
        lambda ff, src, spans, out: [
            (out.mkdir(parents=True, exist_ok=True), (out / f"{k:06d}.mp4").write_bytes(b"clip")) for k, *_ in spans
        ],
    )


def _run_json(s3, run_id):
    return s3.json(LAKE, L.run_prefix(J.STAGE, run_id) + "run.json")


# --- the tests -----------------------------------------------------------------------------------------------------
def _encoders() -> str:
    if not shutil.which("ffmpeg"):
        return ""
    return subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=60).stdout


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg on this computer (the job has the pinned wheel's)")
@pytest.mark.parametrize("encoder", ["libx264", "libx265"])  # the provider's videos: H.264 or HEVC (P.CODECS)
def test_an_imported_clip_gets_its_camera_clips_and_nvidias_map_and_the_token_goes_only_to_the_hub(
    tmp_path, monkeypatch, capsys, encoder
):
    if encoder not in _encoders():
        pytest.skip(f"this computer's ffmpeg has no {encoder}")
    """Any clip of the raw dataset: its front camera's MP4 and timestamps by ranged reads of the chunk (the members
    only, each with its sha256 in run.json and the sidecar), cut into two 4 s clips of the data lake (pii redacted) with
    done/ and clips.json; NVIDIA's map of its NuRec scene kept byte for byte under maps/ with its check. The HF token is
    out of the environment before any subprocess, never in argv, a log, run.json or an object; it reaches
    huggingface.co only (the tree API, which shows a gated file's sha256 only with it, and the resolve requests), never
    the CDN."""
    hub = Hub(_repos(mp4=_mp4(tmp_path, 246, encoder)))
    s3, env, run_id, pins = _setup(tmp_path)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    sp = C.split()
    monkeypatch.setattr(sp, "ffmpeg_bin", lambda: shutil.which("ffmpeg"))
    seen, real = [], sp._ffmpeg
    monkeypatch.setattr(sp, "_ffmpeg", lambda ff, *a: (seen.append((a, dict(os.environ))), real(ff, *a))[1])
    assert _run(s3, env, pins, hub) == 0
    clips = L.clips_prefix(SRC, DID)
    assert s3.keys(LAKE, clips) == [
        clips + p
        for p in (
            f"clip=000000/{CAM}.json",
            f"clip=000000/{CAM}.mp4",
            f"clip=000001/{CAM}.json",
            f"clip=000001/{CAM}.mp4",
            "clips.json",
            f"done/{CAM}.json",
        )
    ]
    side = s3.json(LAKE, clips + f"clip=000000/{CAM}.json")
    member = hub.files["raw"][f"camera/{CAM}/{CAM}.chunk_0000.zip"]
    with zipfile.ZipFile(io.BytesIO(member)) as z:
        mp4_sha = hashlib.sha256(z.read(f"{UUID}.{CAM}.mp4")).hexdigest()
    assert side["origin"]["scene"] == UUID and side["origin"]["revision"] == REV
    assert (
        side["origin"]["members"][CAM]["mp4_sha256"] == mp4_sha
        and side["licence"]["licence_record"] == LICENCE["licence_record"]
    )
    assert {t for b, k, t in s3.puts if b == LAKE and "/clip=" in k} == {"pai-pii=redacted"}
    drive = s3.json(LAKE, L.drive_key(DID))
    assert (
        "date" not in drive and "month" not in drive and drive["measured"]["map"] == {"native_files": 1, "xodr": True}
    )
    base = L.drive_prefix("maps", SRC, DID, run_id)
    assert s3.keys(ARTS) == [base + "map.xodr", base + "map_check.json", base + "native/clipgt/lanes.parquet"]
    assert s3.objects[(ARTS, base + "native/clipgt/lanes.parquet")][0] == NATIVE
    assert json.loads(s3.objects[(ARTS, base + "map_check.json")][0])["verdict"] == "PASS"
    run = _run_json(s3, run_id)
    reads = {r["uri"]: r["sha256"] for r in run["params"]["read"]}
    chunk = f"hf://datasets/{P.REPOS['raw']}@{REV['raw']}/camera/{CAM}/{CAM}.chunk_0000.zip"
    assert reads[f"{chunk}#{UUID}.{CAM}.mp4"] == mp4_sha
    usdz = f"hf://datasets/{P.REPOS['nurec']}@{REV['nurec']}/sample_set/{P.NUREC_RELEASE}/{UUID}/{UUID}.usdz"
    assert reads[f"{usdz}#clipgt/lanes.parquet"] == hashlib.sha256(NATIVE).hexdigest()
    assert run["params"]["origin"] == "fetched" and run["params"]["revision"] == REV
    # the token's one way
    assert seen and all("HF_TOKEN" not in e and TOKEN not in json.dumps(a) for a, e in seen)
    assert "HF_TOKEN" not in os.environ and "HF_TOKEN" not in env
    out = capsys.readouterr()
    assert TOKEN not in out.out + out.err and not [k for (b, k), o in s3.objects.items() if TOKEN.encode() in o[0]]
    authed = [u for u, _, un in hub.calls if "Authorization" in un]
    assert authed and all(u.startswith("https://huggingface.co/") for u in authed)
    assert [u for u, _, _ in hub.calls if u.startswith(CDN)]  # the CDN got requests, none with the token


def _enu_twb(lat: float, lon: float) -> list:
    """T_world_base (world -> ECEF) of an east, north, up world at (lat, lon, height 0)."""
    G = load_module("map_georef", ROOT / "scripts/map_georef.py")
    la, lo = math.radians(lat), math.radians(lon)
    e, n = (
        (-math.sin(lo), math.cos(lo), 0.0),
        (-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)),
    )
    u, t = (math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)), G.geodetic_to_ecef(lat, lon, 0.0)
    return [[e[i], n[i], u[i], t[i]] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]


@pytest.mark.parametrize("twb", [True, False])
def test_nvidias_map_with_a_georeference_moves_into_its_scene_frame_or_stays_native(tmp_path, capsys, twb):
    """The map moves with the USDZ's T_world_base, as AlpaSim's map loader moves it. Without a T_world_base nothing
    can move it."""
    src = xodr_road(header="<geoReference><![CDATA[+proj=tmerc +lat_0=45 +lon_0=9 +=alt_0=0]]></geoReference>")
    work = tmp_path / "work"
    (work / "scene").mkdir(parents=True)
    (work / "scene/map.xodr").write_text(src)
    (work / "scene/lanes.parquet").write_bytes(NATIVE)
    nurec = {
        "native": [["clipgt/lanes.parquet", str(work / "scene/lanes.parquet")]],
        "xodr": str(work / "scene/map.xodr"),
        "rig": _rig(),
        "twb": _enu_twb(45.0, 9.0) if twb else None,
    }
    (work / "scene/scene.json").write_text(json.dumps({"nurec": nurec}))
    fetched = types.SimpleNamespace(dir=str(work / "scene"), scene=types.SimpleNamespace(id=UUID))
    run_id = L.new_run_id()
    got = MP.prepare(P.ADAPTER, fetched, work / "map", work, SRC, DID, run_id)
    files = {key.split(f"run_id={run_id}/", 1)[1]: path for _, key, path in got.files}
    assert files["native/map.xodr"].read_text() == src and files["native/clipgt/lanes.parquet"].read_bytes() == NATIVE
    if not twb:
        assert "map.xodr" not in files and got.verdict == "" and "T_WORLD_BASE" in capsys.readouterr().out
        return
    record = json.loads(got.check)
    assert record["verdict"] == "PASS" and record["poses"] == 61, record
    assert "geoReference" not in files["map.xodr"].read_text()


def test_a_map_that_alpasim_moves_by_a_height_that_is_not_a_number_is_not_kept_as_it_is(tmp_path):
    """The map check fails a <geoReference> on +lat_0 / +lon_0 alone. A +alt_0 that is not finite cannot be moved, so
    the map is not given back as it is."""
    xodr = tmp_path / "map.xodr"
    xodr.write_text(xodr_road(header="<geoReference>+proj=tmerc +lat_0=45 +lon_0=9 +alt_0=nan</geoReference>"))
    with pytest.raises(MP.NotMoved, match="GEO_REFERENCE"):
        MP.scene_frame(xodr, _rig(), _enu_twb(45.0, 9.0), tmp_path / "moved.xodr")


@pytest.mark.parametrize("case", ["copied", "flipped byte", "md5", "extra file", "sequence_id", "other revision"])
def test_the_ncore_v4_copy_is_copied_only_as_the_trees_bytes_with_its_checks_last(tmp_path, monkeypatch, case):
    """sequence/ first and checks/checks.json last, after the read-back. Each refusal comes before any write."""
    seq = f"pai_{UUID}"
    repos = _repos(
        ncore_extra={"rename_clip_folders.py": b"print()"} if case == "extra file" else None,
        meta={"sequence_id": "pai_other", "generic_meta_data": {"source_clip_id": UUID}, "component_stores": []}
        if case == "sequence_id"
        else None,
    )
    if case == "md5":
        doc = json.loads(repos["ncore"][f"clips/{UUID}/{seq}.json"])
        doc["component_stores"][0]["md5"] = "0" * 32
        repos["ncore"][f"clips/{UUID}/{seq}.json"] = json.dumps(doc).encode()
    hub = Hub(repos)
    if case == "flipped byte":  # the tree gives the hash of other bytes than the CDN serves
        tree_entry, store = hub.entry, f"clips/{UUID}/{seq}.ncore4.zarr.itar"
        good = repos["ncore"][store]
        hub.entry = lambda role, path: (
            tree_entry(role, path)
            if path != store
            else {
                **tree_entry(role, path),
                "lfs": {"oid": hashlib.sha256(bytes([good[0] ^ 1]) + good[1:]).hexdigest(), "size": len(good)},
            }
        )
    s3, env, run_id, pins = _setup(
        tmp_path, ncore=True, revision={**REV, "ncore": "4" * 40} if case == "other revision" else REV
    )
    _fake_video(monkeypatch)
    monkeypatch.setattr(P.ADAPTER, "read_back", lambda meta, cams, lids: [], raising=False)
    entry = {
        "camera": CAM,
        "lidar": "lidar_top_360fov",
        "camera_video": f"checks/camera_{CAM}.mp4",
        "lidar_video": "checks/lidar_bev_lidar_top_360fov.mp4",
    }
    videos = fake_check_videos(monkeypatch, entry)
    assert _run(s3, env, pins, hub) == (0 if case == "copied" else 1)
    params = _run_json(s3, run_id)["params"]
    if case != "copied":
        assert not s3.keys(ARTS, "ncore/") and not s3.keys(LAKE, "clips/") and not s3.keys(LAKE, "catalog/drives/")
        why = {
            "flipped byte": "not the file of the tree",
            "other revision": "other origin revisions",
            "md5": "md5",
            "extra file": "is not pai_",
            "sequence_id": "sequence_id",
        }[case]
        shard = case in ("flipped byte", "other revision")  # else the scene is refused
        assert why in (params["reasons"][0] if shard else params["failed"][UUID])
        return
    base = L.drive_prefix("ncore", SRC, DID, run_id)
    puts = [k for b, k, _ in s3.puts if b == ARTS and k.startswith(base)]
    assert puts[-1] == base + "checks/checks.json" and sorted(puts[:-1]) == sorted(
        [base + entry["camera_video"], base + entry["lidar_video"]]
        + [base + "sequence/" + p.rsplit("/", 1)[1] for p in repos["ncore"]]
    )
    assert all(s3.objects[(ARTS, base + "sequence/" + p.rsplit("/", 1)[1])][0] == b for p, b in repos["ncore"].items())
    checks = s3.json(ARTS, base + "checks/checks.json")
    assert (checks["verdict"], checks["sequence_id"], checks["drive"]) == ("PASS", seq, DID)
    assert checks["sensors"] == {"cameras": [CAM], "lidars": ["lidar_top_360fov"]}
    assert checks["bev_video"] == entry and checks["warnings"] == [] and videos[0][0].name == f"{seq}.json"
    assert videos[0][2] == CAM  # not camera_front_tele_30fov
    assert params["profile"]["drives"][DID]["checks"]["ncore"]["verdict"] == "PASS"


def _raw_of(repos, clip=OTHER, without=""):
    """The raw features that NCore's converter reads, in chunk 0."""
    raw = repos["raw"]
    rows = _parquet({"clip_id": [UUID, clip], "value": [1, 2]})
    for f in PN.CALIBRATION:
        raw[f"calibration/{f}/{f}.chunk_0000.parquet"] = rows
    for name in PN.METADATA:
        raw[f"metadata/{name}.parquet"] = rows
    for folder, f in (("labels", "egomotion.offline"), ("labels", "obstacle.offline"), ("lidar", PN.LIDAR)):
        raw[f"{folder}/{f}/{f}.chunk_0000.zip"] = _zip({} if f == without else {f"{clip}.{f}.parquet": f.encode()})
    for cam in P.CAMERAS[1:]:
        members = {f"{clip}.{cam}.mp4": b"mp4", f"{clip}.{cam}.timestamps.parquet": b"ts"}
        raw[f"camera/{cam}/{cam}.chunk_0000.zip"] = _zip(members)
    return repos


@pytest.mark.parametrize("without", ["", "obstacle chunk", PN.LIDAR, "bad zip"])
def test_a_clip_without_an_ncore_copy_is_converted_from_its_raw_files(tmp_path, monkeypatch, capsys, without):
    """The raw files go into the folders of NCore's download tool. Without the lidar, camera clips only."""
    import pyarrow.parquet as pq

    seen = {}

    def convert(raw, uuid, out):
        root = raw / uuid
        seen["files"] = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        seen["rows"] = pq.read_table(root / "calibration/vehicle_dimensions.parquet").column("clip_id").to_pylist()
        (out / f"pai_{uuid}").mkdir(parents=True)
        (out / f"pai_{uuid}" / f"pai_{uuid}.json").write_text("{}")
        return {"tool": "NCore"}

    frames = {**dict.fromkeys(P.CAMERAS, 600), PN.LIDAR: 200}
    read = {"cameras": list(P.CAMERAS), "lidars": [PN.LIDAR], "frames": frames, "lidar_columns": {PN.LIDAR: 3600}}
    read |= {"finite": True, "vehicle_bbox": {"dim": [5, 2, 2]}, "cuboids": {"observations": 0, "tracks": 0}}
    monkeypatch.setattr(PN, "convert", convert)
    monkeypatch.setattr(PN.NC, "read_back", lambda meta: read)
    videos = {"camera": CAM, "lidar": PN.LIDAR, "camera_video": "checks/c.mp4", "lidar_video": "checks/l.mp4"}
    fake_check_videos(monkeypatch, videos)
    _fake_video(monkeypatch)
    s3, env, run_id, pins = _setup(tmp_path, scene=OTHER, ncore=True)
    repos = _raw_of(_repos(), without=without)
    if without == "obstacle chunk":  # the converter does without cuboids
        del repos["raw"]["labels/obstacle.offline/obstacle.offline.chunk_0000.zip"]
    if without == "bad zip":  # costs the clip its sequence, not the shard
        repos["raw"]["labels/egomotion.offline/egomotion.offline.chunk_0000.zip"] = b"not a zip"
    assert _run(s3, env, pins, Hub(repos)) == 0, _run_json(s3, run_id)["params"]
    base = L.drive_prefix("ncore", SRC, P.A.drive_id(SRC, OTHER), run_id)
    if without in (PN.LIDAR, "bad zip"):
        assert s3.keys(LAKE, "clips/")
        assert not s3.keys(ARTS, "ncore/") and "camera clips only" in capsys.readouterr().out and not seen
        return
    checks = s3.json(ARTS, base + "checks/checks.json")
    assert (checks["verdict"], checks["warnings"], checks["sensors"]) == ("PASS", ["cuboids:none"], frames)
    assert "converted by this import" in checks["origin"]["copy"] and checks["origin"]["repo"] == P.REPOS["raw"]
    assert checks["licence"]["modification"] == PN.MODIFICATION and checks["licence"]["attribution"]
    assert seen["rows"] == [OTHER]
    assert {
        "calibration/lidar_intrinsics.offline.parquet",
        f"labels/{OTHER}.egomotion.offline.parquet",
        f"lidar/{OTHER}.{PN.LIDAR}.parquet",
        *(f"camera/{OTHER}.{c}.mp4" for c in P.CAMERAS),
        "metadata/provenance.json",
    } <= seen["files"]
    assert (ARTS, f"{base}sequence/pai_{OTHER}.json") in s3.objects


def test_the_converter_loads_only_its_pinned_files_and_decodes_on_the_cpu(tmp_path, monkeypatch):
    """The modules that need a GPU or download the dataset are stubs."""
    av = pytest.importorskip("av")
    import numpy as np

    from stacks import pins

    assert pins._RECS["NCORE_PAI_REF"].meta["tag"] == "v" + pins.value("NCORE_VERSION")
    files = {rel: b"" for rel, _ in PN.SOURCES}
    files["tools/data_converter/pai/converter.py"] = (
        b"import PyNvVideoCodec as nvc\nfrom tools.debug import breakpoint\n"
        b"from tools.data_converter.pai.pai_remote.remote import HFRemote\nfrom tools.data_converter.pai import utils\n"
    )
    sha = lambda b: hashlib.sha256(b).hexdigest()
    values = {"NCORE_PAI_REF": "c" * 40, **{name: sha(files[rel]) for rel, name in PN.SOURCES}}
    get = lambda url, limit: files[url.split("c" * 40 + "/")[1]]
    monkeypatch.setattr(PN.NC, "_get", get)
    monkeypatch.setattr(PN, "_CONVERTER", None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = set(sys.modules)
    try:
        conv = PN._converter(values)
        with pytest.raises(RuntimeError, match="not used"):
            conv.HFRemote()
        video = tmp_path / "v.mp4"
        with av.open(str(video), "w") as out:
            s = out.add_stream("mpeg4", rate=10)
            s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
            for v in (40, 120, 200):
                frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), v, np.uint8), format="rgb24")
                out.mux(s.encode(frame))
            out.mux(s.encode())
        d = conv.nvc.SimpleDecoder(str(video), use_device_memory=False, output_color_type=conv.nvc.OutputColorType.RGB)
        got = [np.from_dlpack(d[i]) for i in range(3)]
        assert [g.shape for g in got] == [(48, 64, 3)] * 3
        assert [abs(int(g.mean()) - v) < 6 for g, v in zip(got, (40, 120, 200))] == [True] * 3
        with pytest.raises(IndexError):
            d[0]
    finally:
        for name in set(sys.modules) - before:
            if name.split(".")[0] in ("tools", "PyNvVideoCodec"):
                del sys.modules[name]
    with pytest.raises(PN.O.Refused, match="not the bytes of its pin"):
        PN.prepare({**values, "NCORE_PAI_UTILS_SHA256": "0" * 64}, tmp_path / "bad", get)


@pytest.mark.parametrize(
    "case", ["frames", "codec", "dotdot member", "oversize member", "not held", "gate not accepted"]
)
def test_a_clip_whose_video_is_not_its_timestamps_or_a_chunk_with_a_bad_member_writes_nothing(
    tmp_path, monkeypatch, case
):
    """A token whose account has not accepted the gate refuses the shard, because the Hub hides the sha256."""
    hub = Hub(_repos(chunk_extra={"../escape.mp4": b"x"} if case == "dotdot member" else None))
    s3, env, run_id, pins = _setup(
        tmp_path, scene="00000000-0000-4000-8000-0000000000ff" if case == "not held" else UUID
    )
    _fake_video(monkeypatch, frames=245 if case == "frames" else 246, codec="av1" if case == "codec" else "hevc")
    if case == "oversize member":
        monkeypatch.setattr(P, "MP4_MAX", 4)
    if case == "gate not accepted":
        env["HF_TOKEN"] = "hf_" + "o" * 34
    assert _run(s3, env, pins, hub) == 1
    assert not s3.keys(LAKE, "clips/") and not s3.keys(LAKE, "catalog/drives/") and not s3.keys(ARTS)
    params = _run_json(s3, run_id)["params"]
    why = {
        "frames": "245 frames in the mp4, 246 rows",
        "codec": "the mp4's video stream is av1, not H.264 or HEVC",
        "dotdot member": "'..'",
        "oversize member": "larger than",
        "not held": "the origin does not hold the scene",
        "gate not accepted": "hides the sha256",
    }[case]
    assert why in (params["reasons"] + list(params["failed"].values()))[0]


def test_the_probe_counts_the_copied_packets_not_the_stats_line(monkeypatch):
    """The pinned wheel's FFmpeg prints no frame= in its stats line for a stream copy."""
    sp = C.split()
    head = "#tb 0: 1/15360\n#media_type 0: video\n#codec_id 0: h264\n"
    packets = "".join(f"0, {512 * i - 1024:10d}, {512 * i:10d}, 512, 3593, 0x8e2b92b9\n" for i in range(246))
    stderr = "  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p, 1920x1080\n"
    stderr += "size=N/A time=00:00:20.46 bitrate=N/A speed= 512x\n"  # FFmpeg 7.1: no frame= for -c copy
    seen = []

    def ffmpeg(stdout, code=0):
        def run(ff, *args):
            seen.append(args)
            return types.SimpleNamespace(returncode=code, stdout=stdout, stderr=stderr)

        monkeypatch.setattr(sp, "_ffmpeg", run)

    monkeypatch.setattr(sp, "ffmpeg_bin", lambda: "/usr/bin/false")
    ffmpeg(head + packets)
    assert P.probe("clip.mp4") == ("h264", 246)
    assert seen[-1][-6:] == ("0:v:0", "-c", "copy", "-f", "framecrc", "-")
    stderr = stderr.replace("Video: h264 (High) (avc1 / 0x31637661)", "Video: hevc (Main) (hvc1 / 0x31637668)")
    ffmpeg(head + packets)
    assert P.probe("clip.mp4") == ("hevc", 246) and "hevc" in P.CODECS
    for out, code in ((head, 0), (head + packets, 1)):
        ffmpeg(out, code)
        with pytest.raises(ValueError, match="the mp4 does not probe"):
            P.probe("clip.mp4")


def test_the_plan_reads_the_public_trees_and_refuses_a_withdrawn_clip_a_moving_revision_and_no_token(
    tmp_path, monkeypatch, capsys
):
    """The plan lists the trees with no token. The NCore clips are the default scenes, and --scenes takes any clip
    UUID."""
    hub = Hub(_repos())
    s3 = Launcher()
    lake = RC.Boto3Store(LAKE, "us-east-2", client=s3)
    dc.create(lake, "sources", dc.canonical(SOURCE))
    dc.create(lake, "licences", dc.canonical(LICENCE))
    values = {
        ("datalake", "bucket"): LAKE,
        ("datalake", "restricted-bucket"): RESTRICTED,
        ("artifacts", "bucket"): ARTS,
        ("ingest", "dataset-import-job-queue"): "queue",
        ("ingest", "dataset-import-job-definition"): "jobdef",
        ("base", "hf-secret-arn"): "arn:aws:secretsmanager:us-east-2:123456789012:secret:HfToken",
    }
    monkeypatch.setattr(IM, "contract", lambda c, k, r, verb="get": values.get((c, k), ""))
    monkeypatch.setattr(IM, "pin_value", lambda name: {v: REV[r] for r, v in P.PINS.items()}.get(name))
    store = IM.DC.Store(LAKE, "us-east-2", client=s3)
    env = {**SETTINGS_ENV, "SOURCE": SRC, "REGION": GPU, "SRC_REGION": "us-east-2", "DRY_RUN": "1"}
    run = lambda **e: IM.main({**env, **e}, lambda service, region: s3, store, hub)
    # refused until the lineage checks treat imported copies as confidential: open once confidential_source() exists
    checks, covers = tmp_path / "sources.py", IM.confidential_checks_cover_imports
    monkeypatch.setattr(IM, "confidential_checks_cover_imports", lambda: covers(checks))
    assert run() == 2 and "waits for the confidentiality checks" in capsys.readouterr().err
    checks.write_text("def confidential_source(key):\n    return True\n", encoding="utf-8")
    assert run() == 0
    out = capsys.readouterr().out
    assert f"origin: fetched hf://datasets/{P.REPOS['raw']} (pinned: PAI_HF_DATASET_REV={REV['raw']}" in out
    assert "scenes: 1 (every scene of the origin)" in out and "ncore: 1 of 1 clips" in out
    assert (
        "warning:" not in out and "term: physicalai-av-l001: a term of 365 days from the first import (none yet)" in out
    )
    assert not [u for u, h, un in hub.calls if "Authorization" in h or "Authorization" in un]
    assert run(SCENES=f"{UUID},{OTHER}") == 0
    out = capsys.readouterr().out
    assert "ncore: 1 of 2 clips" in out and f"no map for 1: {OTHER}" in out
    for refused, why in (
        ({"SCENES": "b7546427-a80c-4982-889a-a1c73d7a10cc"}, "withdrawn by the provider"),
        ({"SCENES": "not-a-clip"}, "not in the origin"),
    ):
        assert run(**refused) == 2 and why in capsys.readouterr().err
    monkeypatch.setattr(IM, "pin_value", lambda name: "main" if name == "MAP_DATASET_REV" else REV["raw"])
    assert run() == 2 and "a branch or a tag moves" in capsys.readouterr().err
    values.pop(("base", "hf-secret-arn"))
    assert run() == 2 and "no /pai-auto/base/hf-secret-arn" in capsys.readouterr().err


def test_the_records_the_pins_and_the_import_job_of_a_hub_origin(full_asm):
    """A PhysicalAI-AV source of another pii class is refused. Only the execution role reads the HF token, with
    SecretsKey through Secrets Manager."""
    from stacks import pins

    assert dc.validate("sources", dc.canonical({**SOURCE, "pii": "unredacted"}))
    assert {r: pins._repo(name) for r, name in P.PINS.items()} == P.REPOS
    tmpl = full_asm.templates["PhysicalAiAutoIngest"]
    jd = next(
        r
        for lid, r in tmpl["Resources"].items()
        if r["Type"] == "AWS::Batch::JobDefinition" and lid.startswith("DatasetImportJobDef")
    )
    props = jd["Properties"]["ContainerProperties"]
    assert [s["Name"] for s in props["Secrets"]] == ["HF_TOKEN"] and "basehfsecretarn" in cfn.render(props["Secrets"])
    command = cfn.render(props["Command"])
    # every pip install without the token: the job's set, the CPU torch, the NCore set and the converters' sets
    assert command.count("pip install") == command.count("env -u HF_TOKEN pip install") == 6
    assert "env -u HF_TOKEN python3 -c" in command and "&& python3 /tmp/dataset_import.py" in command
    statements = cfn.allow_statements_for_role(full_asm, "PhysicalAiAutoIngest", "DatasetImportContainerExecutionRole")
    secrets = [st for st in statements if any(a.startswith("secretsmanager:") for a in cfn.as_list(st["Action"]))]
    assert len(secrets) == 1 and "basehfsecretarn" in cfn.render(secrets[0]["Resource"])
    assert [
        st["Condition"]["StringEquals"]["kms:ViaService"]
        for st in statements
        if "kms:Decrypt" in cfn.as_list(st["Action"])
    ] == [f"secretsmanager.{cfn.TEST_REGION}.amazonaws.com"]
    other = cfn.synth({"datasetImport": "true", "gpuRegions": "us-west-2"})
    jd = next(
        r
        for lid, r in other.templates["PhysicalAiAutoIngest"]["Resources"].items()
        if r["Type"] == "AWS::Batch::JobDefinition" and lid.startswith("DatasetImportJobDef")
    )
    assert "Secrets" not in jd["Properties"]["ContainerProperties"]

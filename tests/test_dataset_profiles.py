"""Dataset profiles: the vocabulary of stacks/modalities.py, declared and measured facts, `pai data sources` (D10)."""

import ast
import datetime as dt
import json
import os
import re
import types

import pytest
from aws_fakes import T0, FakeAws, FakeSSM
from click.testing import CliRunner

from helpers import ROOT, load_module
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws, env, prefixes, repo
from pipeline_cli.lib import reader as reader_mod, sources as lib_sources

M = load_module("modalities_under_test", ROOT / "stacks/modalities.py")
U = M.UNKNOWN
DA = repo.load("containers/dataset_import/dataset_adapters.py")  # as the CLI loads it: by path


def _literal(path, name: str):
    """A module-level literal, read without running the module (one imports numpy, one changes sys.path)."""
    tree = ast.parse((ROOT / path).read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, (ast.Assign, ast.AnnAssign))
        and name in {getattr(t, "id", None) for t in (n.targets if isinstance(n, ast.Assign) else [n.target])}
    )
    return ast.literal_eval(node.value)


def _sources(lake: dict, gpu=None, **kw) -> dict:
    """sources() of made-up buckets ({key: JSON value})."""
    fake = FakeAws(
        lake={k: json.dumps(v).encode() for k, v in lake.items()},
        gpu={k: json.dumps(v).encode() for k, v in (gpu or {}).items()},
    )
    return lib_sources.sources(reader_mod.Reader(fake), **kw)


def test_the_vocabulary_takes_the_repositorys_own_cameras_classes_and_shutters():
    frames = load_module("a2e_frames", ROOT / "scripts/alpasim_a2e_driver/plugin/pai_alpamayo2_edge/frames.py")
    assert M.ALPAMAYO_CAMERAS == tuple(c[0] for c in frames.CAMERAS)
    assert list(M.ACTOR_CLASSES) == list(_literal("scripts/autolabel/ncore_gt_converter.py", "NCORE_TO_NUSCENES"))
    assert M.SHUTTERS == _literal("containers/recording/recording_rig.py", "SHUTTERS")


def test_a_profile_takes_only_facts_of_the_vocabulary_and_leaves_the_rest_unknown():
    got = M.declared({"cameras": [{"id": "front", "lens": "fisheye"}], "lidar": {"count": 0}})
    assert got["cameras"] == [
        {
            "id": "front",
            "lens": "fisheye",
            "width": U,
            "height": U,
            "fps": U,
            "shutter": U,
            "readout_us": U,
            "extrinsic": U,
        }
    ]
    assert got["radar"] == got["map"] == got["signals"] == U and got["lidar"]["beams"] == U
    row = M.presence(got)
    assert (row["cameras"], row["lidar"], row["radar"], row["map"]) == (True, False, U, U)
    for bad in (
        {"cameras": [{"id": "front", "lens": "wide"}]},
        {"radar": {"count": -1}},
        {"sensors": {}},
        {"actors": {"classes": ["car", "unicorn"]}},
        {"cameras": [{"lens": "pinhole"}]},
        {"signals": {"speed": True}},
    ):
        assert M.declared_errors(bad), bad
    with pytest.raises(ValueError):
        M.declared({"lidar": {"deskewed": "yes"}})
    # a check needs its verdict, uri and sha256. total counts the unknown values
    with pytest.raises(ValueError):
        M.measured({"checks": {"ncore": {"verdict": "PASS"}}})
    a = M.measured(
        {"windows": 5, "duration_s": 19.9, "checks": {"ncore": M.check("PASS", "s3://arts/k.json", "a" * 64)}}
    )
    b = M.measured({"windows": 4, "checks": {"ncore": M.check("FAIL", "s3://arts/j.json", "b" * 64)}})
    t = M.total([a, b])
    assert (t["drives"], t["windows"], t["duration_s"], t["distance_m"]) == (2, 9, 19.9, U)
    assert t["missing"] == {"duration_s": 1, "distance_m": 2}
    assert (t["checks"], t["nurec_ready"]) == ({"ncore": dict.fromkeys(("PASS", "FAIL"), 1)}, 1)


def test_zod_declares_what_its_format_documents_and_an_adapter_with_a_guess_is_refused(tmp_path, monkeypatch):
    p = DA.profile_of(DA.get("zod"))
    assert p["derives"] == {"camera_clips": True, "ncore_v4": False}
    assert M.alpamayo_cameras(p["declared"]) == ["camera_front_wide_120fov"]
    d = p["declared"]
    assert d["cameras"][0]["lens"] == "fisheye"
    assert d["cameras"][0]["fps"] == U and d["lidar"]["deskewed"] == U and d["map"] == U  # the format leaves them open
    row = M.presence(p["declared"])
    assert (row["cameras"], row["lidar"], row["imu"], row["ego_pose"], row["radar"], row["cuboids_3d"]) == (
        True,
        True,
        True,
        True,
        U,
        U,
    )
    # a pose of an unknown source but a named frame is there, never Unknown beside its details
    av2 = DA.profile_of(DA.get("argoverse2"))["declared"]
    assert av2["ego_pose"]["source"] == U and M.presence(av2)["ego_pose"] is True
    assert M.presence({"ego_pose": dict.fromkeys(("source", "rate_hz", "frame"), U)})["ego_pose"] == U
    (tmp_path / "adapter_guess.py").write_text(
        (ROOT / "containers/dataset_import/adapter_zod.py")
        .read_text()
        .replace('source, form, origin, layout = "zod"', 'source, form, origin, layout = "guess"')
        .replace('"anonymisation": "blurred_by_provider"', '"anonymisation": "probably"')
    )
    monkeypatch.setattr(DA, "HERE", str(tmp_path))
    monkeypatch.setitem(DA.ADAPTERS, "guess", "adapter_guess.py")
    with pytest.raises(DA.NoAdapter, match="anonymisation"):
        DA.get("guess")


def test_an_own_sources_profile_comes_from_its_catalogue_rig():
    """What the rig.yaml of render_rig does not list stays unknown."""
    dc = load_module("drive_catalog_profiles", ROOT / "scripts/drive_catalog.py")
    rev = {
        "rig_id": "kit",
        "rig_rev": 1,
        "poses": "odom",
        "sensors": {
            "cam": {"type": "camera", "topic": "/cam", "rate_hz": 10},
            "back": {
                "type": "camera",
                "topic": "/back",
                "rate_hz": 30,
                "intrinsics": "/back/info",
                "shutter": "rolling_top_to_bottom",
                "readout_us": 18000,
            },
            "imu": {"type": "imu", "topic": "/imu", "rate_hz": 100},
            "odom": {"type": "odometry", "topic": "/odom", "rate_hz": 50},
        },
    }
    cal = {
        "calibration_id": "kit-cal001",
        "rig_id": "kit",
        "rig_rev": 1,
        "kind": "offline",
        "valid_from": "2026-01-01T00:00:00Z",
        "intrinsics": {
            "cam": {
                "model": "opencv-pinhole",
                "width": 1920,
                "height": 1080,
                "fx": 1000.0,
                "fy": 1000.0,
                "cx": 960.0,
                "cy": 540.0,
            }
        },
        "transforms": [{"parent": "kit_base", "child": "cam", "xyz": [0.1, 0, 0], "quat_xyzw": [0, 0, 0, 1]}],
    }
    mount = {
        "mount_id": "kit-m001",
        "rig_id": "kit",
        "rig_rev": 1,
        "vehicle_id": "van01",
        "start": "2026-01-01T00:00:00Z",
    }
    vehicle = {
        "vehicle_id": "van01",
        "platform": "car",
        "vehicle_bbox": {"centroid": [1.4, 0.0, 0.75], "dim": [4.8, 1.9, 1.5]},
    }
    got = M.from_rig(dc.render_rig(rev, cal, mount, vehicle))
    cam, back = got["cameras"]
    assert (cam["lens"], cam["width"], cam["fps"], cam["shutter"], cam["readout_us"], cam["extrinsic"]) == (
        "pinhole",
        1920,
        10,
        "global",
        None,
        True,
    )
    assert (back["lens"], back["shutter"], back["readout_us"], back["extrinsic"]) == (
        U,
        "rolling_top_to_bottom",
        18000,
        U,
    )
    assert got["imu"] == {"present": True, "rate_hz": 100} and got["ego_pose"]["rate_hz"] == 50
    assert (got["ego_box"], got["lidar"], got["radar"], got["map"]) == (True, U, U, U)
    assert M.from_rig(dc.render_rig(rev, cal, mount, {"vehicle_id": "van01", "platform": "car"}))["ego_box"] is False


# --- pai data sources (lib/sources.py) --------------------------------------------------------------------------------
CAM = "camera_front_wide_120fov"
DAY = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
RUN = repo.layout().new_run_id(ms=int(DAY.timestamp() * 1000), rnd=7)
# the caption job's text check (containers/curation/caption.py guard_record)
CHECK = {"framework_ref": "a" * 40, "guardrail1_rev": "b" * 40, "qwen3guard_rev": "c" * 40}


def _caption(camera: str, verdict: str = "pass", text: str = "A made-up caption.") -> dict:
    """A <camera>.captions.json after the text check: withheld (caption null) unless the verdict is pass."""
    L, entry = repo.layout(), {"name": f"{camera}.mp4", "caption": text}
    entry["text_guardrail"] = {"verdict": verdict, **CHECK}
    if verdict != "pass":
        entry.update(caption=None, withheld=L.TEXT_WITHHELD)
    return {"schema_version": L.CAPTION_SCHEMA, "model": "nvidia/Cosmos-Reason1-7B", "clips": [entry]}


def _run_json(with_map: bool = False) -> dict:
    """run.json of a made-up ZOD import."""
    drives = {
        "zod-000001": M.measured(
            {
                "windows": 5,
                "duration_s": 19.9,
                "checks": {
                    "ncore": M.check("PASS", "s3://arts/ncore/checks.json", "a" * 64),
                    **({"map": M.check("PASS", "s3://arts/maps/map_check.json", "b" * 64)} if with_map else {}),
                },
            }
        ),
        "zod-000002": M.measured({"windows": 4, "duration_s": 15.0}),
        "zod-000003": M.measured({"windows": 3, "duration_s": 12.0}),
    }
    return {
        "run_id": RUN,
        "status": "SUCCEEDED",
        "outputs": [
            {"name": "clips", "uri": f"s3://lake-bucket/clips/source=zod/drive_id={d}/window=4s/"} for d in drives
        ],
        "params": {
            "source": "zod",
            "profile": {**DA.profile_of(DA.get("zod")), "drives": drives, "total": M.total(drives.values())},
        },
    }


def test_data_sources_sums_each_drive_once_with_its_checks_licence_term_and_tag_values(monkeypatch):
    """It only reads, skips an erased drive and leaves the free text of the tags out."""
    clip = f"clips/source=zod/drive_id=zod-000001/window=4s/clip=000000/{CAM}"
    drives = {
        "a1b2c3d4e5f6": {  # pragma: allowlist secret  a made-up drive ID
            "source": "own",
            "status": "active",
            "kind": "video",
            "duration_s": 30.0,
        },
        "zod-000001": {"source": "zod", "status": "active", "kind": "import"},
        "zod-000002": {"source": "zod", "status": "active", "kind": "import"},
        "zod-000003": {"source": "zod", "status": "erased"},  # erased after its import: not counted
    }
    tags = {
        "tag_weather": "rain",
        "tag_critical_objects": ["cyclist", "bus"],
        "tag_has_pedestrians": False,
        "tag_scene_complexity": 4,
        "tag_description_one_line": "A wet road with a cyclist.",
    }
    lake = {
        **{
            f"catalog/sources/{src}.json": {"source": src, "pii": pii, "allowed_regions": ["us-east-1"]}
            for src, pii in (("own", "unredacted"), ("zod", "redacted"))
        },
        # one day from the first drive record's listing time: ended
        "catalog/licences/zod-l001.json": {
            "licence_record": "zod-l001",
            "source": "zod",
            "licence_id": "CC-BY-SA-4.0",
            "url": "https://example.com/licence",
            "attribution": "Made-up attribution",
            "expires_days": 1,
        },
        repo.layout().run_prefix("dataset-import", RUN) + "run.json": _run_json(),
        **{f"catalog/drives/{did}.json": {"drive_id": did, **doc} for did, doc in drives.items()},
        clip + ".mp4": {},
        clip + ".captions.json": _caption(CAM),
        clip + ".tags.json": {"schema_version": "v1", "clips": {f"{CAM}.mp4": {"tags": tags}}},
        clip.replace("000000", "000001") + ".mp4": {},
        # a second tagged clip: its cyclist counts too
        **{
            clip.replace("000000", "000002") + suffix: doc
            for suffix, doc in (
                (".mp4", {}),
                (".captions.json", _caption(CAM, text="A cyclist rides past.")),
                (
                    ".tags.json",
                    {"schema_version": "v1", "clips": {f"{CAM}.mp4": {"tags": {"tag_critical_objects": ["cyclist"]}}}},
                ),
            )
        },
    }
    fake = FakeAws(lake={k: json.dumps(v).encode() for k, v in lake.items()})
    real = core_aws.session(env.Env("us-east-2", "us-east-1", None))
    assert [real.region_of(w) for w in ("gpu", "lake", "restricted")] == ["us-east-2", "us-east-1", "us-east-1"]
    # the lake's bucket names are in --src-region, the artifacts bucket's in --region
    lake_ssm = FakeSSM(
        {"/pai-auto/datalake/bucket": "lake-bucket", "/pai-auto/datalake/restricted-bucket": "restricted-bucket"}
    )
    ssm = {"gpu": FakeSSM({"/pai-auto/artifacts/bucket": "gpu-bucket"}), "lake": lake_ssm, "restricted": lake_ssm}
    client = fake.client
    monkeypatch.setattr(fake, "client", lambda svc, where="gpu": ssm[where] if svc == "ssm" else client(svc, where))
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: fake)
    r = CliRunner().invoke(cli.root, ["data", "sources", "--region", "us-east-2", "--src-region", "us-east-1"])
    assert r.exit_code == 0, r.output
    assert {m for _, m in fake.calls} <= {"get_parameter", "list_objects_v2", "get_object"}, fake.calls
    lake_names = {"/pai-auto/datalake/bucket", "/pai-auto/datalake/restricted-bucket"}
    assert {c["Name"] for c in lake_ssm.calls} == lake_names
    assert [c["Name"] for c in ssm["gpu"].calls] == ["/pai-auto/artifacts/bucket"]
    out = r.output
    assert "zod  pii redacted  licence zod-l001 CC-BY-SA-4.0 https://example.com/licence  term ended 2026-10-31" in out
    assert "drives 2 · windows 9 · duration 34.9 s · distance unknown m · NuRec-ready 1 · checks ncore PASS 1" in out
    assert "captions: 2 of 3 windows · tagged 2" in out and "profile: import run " + RUN in out
    assert "    tag_critical_objects: cyclist 2, bus 1\n" in out and "tag_has_pedestrians: false 1" in out
    assert "tag_description_one_line" not in out and "copies: clips in lake (2)" in out
    assert "own  pii unredacted" in out and "drives 1 · windows unknown · duration 30 s" in out
    # a re-import without --ncore: the newer facts count, and the older NCore check stays, as its sequence does
    again = _run_json()
    again["run_id"] = newer = repo.layout().new_run_id(ms=int(DAY.timestamp() * 1000) + 3_600_000, rnd=8)
    again["params"]["profile"]["drives"] = {"zod-000001": M.measured({"windows": 6, "duration_s": 19.9})}
    fake.s3["lake"].objects[repo.layout().run_prefix("dataset-import", newer) + "run.json"] = json.dumps(again).encode()
    old = repo.layout().run_prefix("dataset-import", RUN) + "run.json"
    fake.s3["lake"].objects[old] = json.dumps(_run_json(with_map=True)).encode()
    r = CliRunner().invoke(cli.root, ["data", "sources", "--region", "us-east-2", "--src-region", "us-east-1"])
    assert "drives 2 · windows 10 ·" in r.output and "NuRec-ready 1 · checks ncore PASS 1" in r.output, r.output
    assert "map PASS" not in r.output  # the older run's map is not the drive's map
    # a run.json over 1 MiB counts, and one that does not read gets a note
    for body, ready, said in (
        (b" " * (prefixes.TEXT_MAX + 1) + json.dumps(_run_json()).encode(), 1, False),
        (b"not JSON", 0, True),
    ):
        fake.s3["lake"].objects[old] = body
        r = CliRunner().invoke(cli.root, ["data", "sources", "--region", "us-east-2", "--src-region", "us-east-1"])
        assert f"NuRec-ready {ready}" in r.output, r.output
        assert ("the run.json of 1 import runs does not read" in r.output) == said, r.output


def test_data_sources_takes_an_own_sources_profile_from_its_rig_and_else_the_adapters():
    """The rig is the one that the drive's mount names."""
    lake = {
        "catalog/sources/own.json": {"source": "own", "pii": "unredacted"},
        "catalog/sources/zod.json": {"source": "zod", "pii": "redacted"},
        "catalog/drives/a1b2c3d4e5f6.json": {
            "drive_id": "a1b2c3d4e5f6",
            "source": "own",
            "status": "active",
            "kind": "recording",
            "duration_s": 12.5,
            "mounts": [{"mount_id": "kit-m001", "rig_id": "kit", "rig_rev": 1}],
        },
        "catalog/rig-revisions/kit-r01.json": {
            "rig_id": "kit",
            "rig_rev": 1,
            "sensors": {
                "cam": {"type": "camera", "topic": "/cam", "rate_hz": 10},
                "imu": {"type": "imu", "topic": "/imu", "rate_hz": 100},
            },
        },
        "catalog/mounts/kit-m001.json": {
            "mount_id": "kit-m001",
            "rig_id": "kit",
            "rig_rev": 1,
            "vehicle_id": "van01",
            "start": "2026-01-01T00:00:00Z",
        },
        "catalog/vehicles/van01.json": {
            "vehicle_id": "van01",
            "platform": "car",
            "vehicle_bbox": {"centroid": [1.4, 0, 0.75], "dim": [4.8, 1.9, 1.5]},
        },
    }
    d = _sources(lake)
    own, zod = d["sources"]
    assert (own["of"], own["profile"]["derives"]["ncore_v4"], own["counts"]["duration_s"]) == (
        "rig kit-r01",
        True,
        12.5,
    )
    assert (own["presence"]["imu"], own["presence"]["ego_box"], own["presence"]["lidar"]) == (True, True, U)
    assert zod["of"] == "the adapter" and zod["counts"]["drives"] == 0 and zod["licence"] is None
    assert zod["alpamayo_cameras"] == [CAM] and d["matrix"] == list(M.MATRIX)


def test_data_sources_gives_the_v2_tag_distribution_of_v1_and_v2_tags():
    """A v1 entry adds only the v2 alias of its ego manoeuvre. A field lists every value, 0 included. Free text is left
    out, and a field outside the schema counts its words."""
    ts = repo.tag_schema()
    v1 = {
        "schema_version": "v1",
        "clips": {
            f"{CAM}.mp4": {
                "tags": {
                    "tag_weather": "rain",
                    "tag_ego_maneuver": "left_turn",
                    "tag_description_one_line": "A wet road.",
                }
            }
        },
    }
    v2 = {
        "schema_version": "v2",
        "schema_sha256": ts.digest(ts.load()),
        "clips": {
            f"{CAM}.mp4": {
                "tags": {
                    "tag_weather": "clear",
                    "tag_ego_lateral": "turn_left",
                    "tag_junction": "crossroads",
                    "tag_interactions": [{"kind": "crossing_ego_path", "actor": "pedestrian"}],
                    "tag_edge_case": True,
                    "tag_edge_case_kind": "vru_in_ego_path",
                    "tag_edge_case_reason": "A child runs out.",
                    "x_site": "yard",
                }
            }
        },
    }
    clip = "clips/source=zod/drive_id=zod-000001/window=4s/clip={:06d}/" + CAM + ".tags.json"
    lake = {"catalog/sources/zod.json": {"source": "zod", "pii": "redacted"}, clip.format(0): v1, clip.format(1): v2}
    # tags count only beside a caption that counts (stacks/layout.py tags_count)
    lake |= {clip.format(n).replace(".tags.json", ".captions.json"): _caption(CAM, "pass") for n in (0, 1)}
    (zod,) = _sources(lake)["sources"]
    t = zod["tags"]
    dist = {d["field"]: d for d in t["distribution"]}
    assert (dist["tag_ego_lateral"]["clips"], dist["tag_ego_lateral"]["values"]["turn_left"]) == (2, 2)
    assert dist["tag_junction"]["clips"] == 1 and dist["tag_junction"]["values"] == {
        **dict.fromkeys(ts.load()["enums"]["tag_junction"], 0),
        "crossroads": 1,
    }
    assert (
        dist["tag_interactions"]["kind"] == "relation" and dist["tag_interactions"]["values"]["crossing_ego_path"] == 1
    )
    assert dist["tag_edge_case"]["values"] == {"true": 1, "false": 0} and dist["tag_weather"]["group"] == "environment"
    assert "tag_description_one_line" not in dist and "tag_edge_case_reason" not in t["fields"]
    assert t["fields"]["x_site"] == {"yard": 1} and t["schema_versions"] == {"v1": 1, "v2": 1}
    assert t["schema_sha256"] == {ts.digest(ts.load()): 1}


def test_data_sources_counts_only_the_captions_that_count_and_samples_tags_beside_them(monkeypatch):
    """Only a caption that passed the text check counts (stacks/layout.py caption_text). A tags entry with its own
    blocked verdict does not count. Past CAPTION_READS caption files the coverage is truncated."""
    base = "clips/source=zod/drive_id=zod-000001/window=4s/clip={:06d}/" + CAM

    def tags(weather, **entry):
        return {"schema_version": "v1", "clips": {f"{CAM}.mp4": {"tags": {"tag_weather": weather}, **entry}}}

    windows = [
        (_caption(CAM, "pass"), tags("rain", text_guardrail={"verdict": "pass", **CHECK})),
        (_caption(CAM, "blocked"), tags("snow")),
        (_caption(CAM), tags("fog", text_guardrail={"verdict": "blocked", **CHECK})),
        (_caption(CAM), tags("clear")),
    ]
    lake = {"catalog/sources/zod.json": {"source": "zod", "pii": "redacted"}, base.format(4) + ".mp4": {}}
    for n, (caps, tag) in enumerate(windows):
        b = base.format(n)
        lake |= {b + ".mp4": {}, b + ".captions.json": caps, b + ".tags.json": tag}
    (zod,) = _sources(lake)["sources"]
    assert zod["captions"] == {"windows": 5, "captioned": 3, "tagged": 3, "truncated": False}
    t = zod["tags"]
    assert (t["files"], t["of"], t["clips"], t["fields"]["tag_weather"]) == (3, 3, 2, {"clear": 1, "rain": 1})
    monkeypatch.setattr(lib_sources, "CAPTION_READS", 2)
    (zod,) = _sources(lake)["sources"]
    assert zod["captions"] == {"windows": 5, "captioned": 1, "tagged": 1, "truncated": True}
    assert zod["tags"]["fields"]["tag_weather"] == {"rain": 1}


def test_a_drive_record_past_the_read_cap_still_starts_the_licence_term(monkeypatch):
    # the term starts from the listing time of a record past DRIVES_MAX
    monkeypatch.setattr(lib_sources, "DRIVES_MAX", 1)
    drive = {"source": "zod", "status": "active"}
    lake = {
        "catalog/sources/zod.json": {"source": "zod", "pii": "redacted"},
        "catalog/licences/zod-l001.json": {"licence_record": "zod-l001", "source": "zod", "expires_days": 1},
        **{f"catalog/drives/{did}.json": {"drive_id": did, **drive} for did in ("zod-000001", "zod-000002")},
    }
    fake = FakeAws(lake={k: json.dumps(v).encode() for k, v in lake.items()})
    fake.s3["lake"].modified["catalog/drives/zod-000002.json"] = T0 - dt.timedelta(days=3)
    d = lib_sources.sources(reader_mod.Reader(fake), now=T0)
    (zod,) = d["sources"]
    assert zod["licence"]["term_end"] == (T0 - dt.timedelta(days=2)).strftime("%Y-%m-%d")
    assert "1 of 2 drive records are read" in d["notes"]


def test_data_sources_reads_each_record_and_caption_once_for_each_write():
    """An object is read once for each version (LastModified and ETag) of its listing."""
    cap = "clips/source=zod/drive_id=zod-000001/window=4s/clip=000000/" + CAM
    lake = {
        "catalog/sources/zod.json": {"source": "zod", "pii": "redacted"},
        "catalog/drives/zod-000001.json": {"drive_id": "zod-000001", "source": "zod", "status": "active"},
        cap + ".mp4": {},
        cap + ".captions.json": _caption(CAM),
        cap + ".tags.json": {"schema_version": "v1", "clips": {f"{CAM}.mp4": {"tags": {"tag_weather": "rain"}}}},
    }
    fake = FakeAws(lake={k: json.dumps(v).encode() for k, v in lake.items()})
    reader = reader_mod.Reader(fake)
    gets = lambda: sum(1 for c in fake.calls if c == ("s3", "get_object"))  # noqa: E731
    (zod,) = lib_sources.sources(reader)["sources"]
    assert zod["captions"]["captioned"] == 1 and gets() >= 4
    reader.cache.expire(("list", "lake", "clips/source=zod/", False, lib_sources.CLIP_KEYS, None), 0, wait=True)
    first = gets()
    lib_sources.sources(reader)
    assert gets() == first  # the listing again, no object
    fake.s3["lake"].objects[cap + ".captions.json"] = json.dumps(_caption(CAM, "blocked")).encode()
    fake.s3["lake"].modified[cap + ".captions.json"] = T0 + dt.timedelta(hours=1)
    reader.cache.expire(("list", "lake", "clips/source=zod/", False, lib_sources.CLIP_KEYS, None), 0, wait=True)
    (zod,) = lib_sources.sources(reader)["sources"]
    assert gets() == first + 1 and zod["captions"]["captioned"] == 0
    # a second write in the same second: the same LastModified, another ETag
    fake.s3["lake"].objects[cap + ".captions.json"] = json.dumps(_caption(CAM)).encode()
    reader.cache.expire(("list", "lake", "clips/source=zod/", False, lib_sources.CLIP_KEYS, None), 0, wait=True)
    (zod,) = lib_sources.sources(reader)["sources"]
    assert gets() == first + 2 and zod["captions"]["captioned"] == 1


# --- the fixture of the UI tests (tests/test_pipeline_ui.py) ----------------------------------------------------------
FIXTURE = ROOT / "tests/fixtures/data_sources.example.json"
NOW = dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc)


def _shape(v):
    """The keys and value types of a JSON document. Any sha256 key is one key, so another tag schema digest keeps the
    shape."""
    if isinstance(v, dict):
        return {"<sha256>" if re.fullmatch("[0-9a-f]{64}", k) else k: _shape(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_shape(x) for x in v]
    return "number" if isinstance(v, (int, float)) and not isinstance(v, bool) else type(v).__name__


def _example_lake() -> tuple:
    """A made-up lake and artifacts bucket of three sources. No value comes from a real drive."""
    L, ts = repo.layout(), repo.tag_schema()
    gpu: dict = {}
    lake = {
        f"catalog/sources/{s}.json": {"source": s, "pii": p, "allowed_regions": ["us-east-2"]}
        for s, p in (("own", "unredacted"), ("boreas", "unredacted"), ("argoverse2", "redacted"))
    }
    lake |= {
        "catalog/licences/boreas-l001.json": {
            "licence_record": "boreas-l001",
            "source": "boreas",
            "licence_id": "CC-BY-4.0",
            "url": "https://example.com/licences/boreas",
            "attribution": "Made-up attribution of the Boreas data.",
            "notice": "Made-up notice: write to removal@example.com to remove personal data.",
            "citation": ["Made-up citation of the Boreas paper.", "Made-up citation of the Boreas Road Trip paper."],
            "expires_days": None,
        },
        "catalog/licences/argoverse2-l001.json": {
            "licence_record": "argoverse2-l001",
            "source": "argoverse2",
            "licence_id": "Example-Non-Commercial-1.0",
            "url": "https://example.com/licences/argoverse2",
            "attribution": "Made-up attribution of the Argoverse 2 data.",
            "citation": "Made-up citation of the Argoverse 2 paper.",
            "expires_days": 365,
        },
    }
    # the operator's drive and its rig
    lake |= {
        "catalog/drives/a1b2c3d4e5f6.json": {
            "drive_id": "a1b2c3d4e5f6",
            "source": "own",
            "status": "active",
            "kind": "recording",
            "duration_s": 42.5,
            "mounts": [{"mount_id": "kit-m001", "rig_id": "kit", "rig_rev": 1}],
        },
        "catalog/rig-revisions/kit-r01.json": {
            "rig_id": "kit",
            "rig_rev": 1,
            "poses": "odom",
            "sensors": {
                CAM: {"type": "camera", "topic": "/cam", "rate_hz": 30},
                "imu": {"type": "imu", "topic": "/imu", "rate_hz": 100},
                "odom": {"type": "odometry", "topic": "/odom", "rate_hz": 50},
            },
        },
        "catalog/mounts/kit-m001.json": {
            "mount_id": "kit-m001",
            "rig_id": "kit",
            "rig_rev": 1,
            "vehicle_id": "van01",
            "start": "2026-01-01T00:00:00Z",
        },
        "catalog/vehicles/van01.json": {
            "vehicle_id": "van01",
            "platform": "car",
            "vehicle_bbox": {"centroid": [1.4, 0, 0.75], "dim": [4.8, 1.9, 1.5]},
        },
    }

    def check(verdict, uri):
        return M.check(verdict, uri, ("a" if verdict == "PASS" else "b") * 64)

    def run(src, ms, facts, outputs, origin):
        run_id = L.new_run_id(ms=ms, rnd=7)
        keys = {"ncore": lambda d: L.ncore_checks_key(src, d, run_id), "map": lambda d: L.map_check_key(src, d, run_id)}
        drives = {}
        for d, f in facts.items():
            f = dict(f)
            frame = f.pop("frame", None)
            drives[d] = M.measured(
                {**f, "checks": {k: check(v, f"s3://gpu-bucket/{keys[k](d)}") for k, v in f["checks"].items()}}
            )
            # the checks.json of the NCore pointer, with its frame block
            gpu[keys["ncore"](d)] = {
                "verdict": f["checks"]["ncore"],
                "reasons": [],
                **({"frame": frame} if frame else {}),
            }
            # the map_check.json of a map pointer (dataset_maps.check_record)
            if f["checks"].get("map") in ("FAIL", "WARN"):
                gpu[keys["map"](d)] = {
                    "schema": "physical-ai/map-check",
                    "verdict": "PASS",
                    "fails": [],
                    "warns": [
                        {"rule": "LANE_UNION", "text": "the ego box leaves the lanes at 3 of 198 scored pose(s)"}
                    ],
                }
        for d in drives:
            lake[f"catalog/drives/{d}.json"] = {"drive_id": d, "source": src, "status": "active", "kind": "import"}
        lake[L.run_prefix("dataset-import", run_id) + "run.json"] = {
            "run_id": run_id,
            "status": "SUCCEEDED",
            "inputs": [{"name": "origin", "uri": origin[1]}],
            "outputs": [{"name": n, "uri": uri(d, run_id)} for d in drives for n, uri in outputs],
            "params": {
                "source": src,
                "origin": origin[0],
                "profile": {**DA.profile_of(DA.get(src)), "drives": drives, "total": M.total(drives.values())},
            },
        }

    ms = int(DAY.timestamp() * 1000)
    run(
        "boreas",
        ms,
        {
            "boreas-example-a": {
                "windows": 5,
                "duration_s": 20.0,
                "distance_m": 212.4,
                "lidar": {"scans": 200, "rate_hz": 10.0},
                "checks": {"ncore": "PASS"},
            },
            "boreas-example-b": {
                "windows": 5,
                "duration_s": 19.9,
                "distance_m": 180.0,
                "lidar": {"scans": 198, "rate_hz": 9.95},
                "checks": {"ncore": "FAIL"},
            },
        },
        [
            ("raw", lambda d, r: f"s3://restricted-bucket/{L.drive_prefix('raw', 'boreas', d)}"),
            ("ncore", lambda d, r: f"s3://gpu-bucket/{L.drive_prefix('ncore', 'boreas', d, r)}"),
        ],
        ("fetched", "s3://example-public-bucket/"),
    )
    run(
        "argoverse2",
        ms + 1000,
        {
            "argoverse2-0a1b2c3d4e5f": {
                "windows": 5,
                "duration_s": 19.8,
                "distance_m": 160.2,
                "lidar": {"count": 2, "frames": 198, "rate_hz": 10.0},
                "actors": {
                    "cuboids": True,
                    "tracks": 41,
                    "median_track_s": 12.5,
                    "counts": {"bicycle": 2, "pedestrian": 9, "car": 30},
                },
                "checks": {"ncore": "PASS", "map": "PASS"},
                "frame": {
                    "poses": 198,
                    "of": 198,
                    "max_translation_m": 0.0004,
                    "max_rotation": 2e-07,
                    "tolerance_m": 0.05,
                },
            },
            "argoverse2-1a2b3c4d5e6f": {
                "windows": 5,
                "duration_s": 19.9,
                "distance_m": 95.0,
                "lidar": {"count": 2, "frames": 199, "rate_hz": 10.0},
                "actors": {"cuboids": True, "tracks": 17, "median_track_s": 8.0, "counts": {"trailer": 5, "car": 12}},
                "checks": {"ncore": "PASS", "map": "WARN"},
                "frame": {
                    "poses": 199,
                    "of": 199,
                    "max_translation_m": 0.0011,
                    "max_rotation": 3e-07,
                    "tolerance_m": 0.05,
                },
            },
        },
        [
            ("clips", lambda d, r: f"s3://lake-bucket/{L.clips_prefix('argoverse2', d)}"),
            ("ncore", lambda d, r: f"s3://gpu-bucket/{L.drive_prefix('ncore', 'argoverse2', d, r)}"),
            *(
                (n, lambda d, r: f"s3://gpu-bucket/{L.drive_prefix('maps', 'argoverse2', d, r)}")
                for n in ("map-native", "map-xodr", "map-check")
            ),
        ],
        ("fetched", "s3://example-argoverse-bucket/"),
    )
    # captions of each source, tags of Argoverse 2
    clip = "clips/source={}/drive_id={}/window=4s/clip={:06d}/{}"
    lake |= {
        clip.format("own", "a1b2c3d4e5f6", 0, CAM + ".mp4"): {},  # pragma: allowlist secret  a made-up drive ID
        **{
            clip.format("boreas", "boreas-example-a", n, "camera_front" + ext): {}
            for n, ext in ((0, ".mp4"), (1, ".mp4"))
        },
        clip.format("boreas", "boreas-example-a", 0, "camera_front.captions.json"): _caption("camera_front"),
    }
    wcam = "ring_front_center"
    v1 = {
        "tag_weather": "overcast",
        "tag_time_of_day": "afternoon",
        "tag_road_type": "urban",
        "tag_ego_maneuver": "stopping",
        "tag_traffic_density": "moderate",
        "tag_critical_objects": ["pedestrian"],
        "tag_has_pedestrians": True,
        "tag_scene_complexity": 5,
        "tag_description_one_line": "Made-up: the ego stops before a crossing.",
    }
    v2 = [
        {
            "tag_road_type": "urban",
            "tag_junction": "crossroads",
            "tag_lane_count": "two",
            "tag_temporary_structure": ["cones"],
            "tag_road_surface": "wet",
            "tag_road_edge": "curb",
            "tag_infrastructure": ["traffic_light", "crosswalk"],
            "tag_traffic_light_state": "green",
            "tag_weather": "rain",
            "tag_time_of_day": "dusk",
            "tag_lighting": "low_sun",
            "tag_visibility_limiter": ["rain_spray"],
            "tag_traffic_density": "moderate",
            "tag_critical_objects": ["cyclist"],
            "tag_road_users": ["car", "cyclist"],
            "tag_has_pedestrians": False,
            "tag_has_cyclists": True,
            "tag_has_vulnerable_road_users": True,
            "tag_ego_lateral": "turn_left",
            "tag_ego_longitudinal": "decelerating",
            "tag_interactions": [{"kind": "crossing_ego_path", "actor": "cyclist", "t_start_s": 1.2, "t_end_s": 2.8}],
            "tag_edge_case": True,
            "tag_edge_case_kind": "vru_in_ego_path",
            "tag_edge_case_reason": "Made-up: a cyclist crosses the ego's path.",
            "tag_events": [{"kind": "turn_left", "t_start_s": 0.4, "t_end_s": 3.6}],
            "tag_risk_indicators": ["occluded_object"],
            "tag_scene_complexity": 7,
            "tag_description_one_line": "Made-up: a left turn in the rain.",
            "x_site": "depot",
        },
        {
            "tag_road_type": "highway",
            "tag_junction": "none",
            "tag_lane_count": "three_plus",
            "tag_weather": "clear",
            "tag_time_of_day": "midday",
            "tag_lighting": "daylight",
            "tag_traffic_density": "light",
            "tag_road_users": ["car", "truck"],
            "tag_has_pedestrians": False,
            "tag_ego_lateral": "lane_keeping",
            "tag_ego_longitudinal": "cruising",
            "tag_interactions": [{"kind": "lead_braking", "actor": "truck", "t_start_s": 0.0, "t_end_s": 1.5}],
            "tag_edge_case": False,
            "tag_scene_complexity": 3,
            "tag_description_one_line": "Made-up: a highway with light traffic.",
        },
    ]
    digest = ts.digest(ts.load())
    for n, (version, tags) in enumerate((("v1", v1), ("v2", v2[0]), ("v2", v2[1]))):
        base = clip.format("argoverse2", "argoverse2-0a1b2c3d4e5f", n, wcam)
        lake |= {
            base + ".mp4": {},
            base + ".captions.json": _caption(wcam, "pass"),
            base + ".tags.json": {
                "schema_version": version,
                **({"schema_sha256": digest} if version == "v2" else {}),
                "clips": {wcam + ".mp4": {"tags": tags}},
            },
        }
    return lake, gpu


def _example_sources() -> dict:
    """sources() of the made-up lake, as `pai data sources --json` prints it."""
    lake, gpu = _example_lake()
    return json.loads(json.dumps(_sources(lake, gpu, now=NOW), default=str))


def test_the_ui_fixture_of_data_sources_has_the_keys_and_types_of_sources():
    """A change of sources() fails here. UPDATE_SNAPSHOTS=1 writes the fixture again."""
    got = _example_sources()
    if os.environ.get("UPDATE_SNAPSHOTS") == "1":
        FIXTURE.parent.mkdir(exist_ok=True)
        FIXTURE.write_text(json.dumps(got, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert _shape(json.loads(FIXTURE.read_text(encoding="utf-8"))) == _shape(got), (
        "sources() gives another document: write the fixture again with UPDATE_SNAPSHOTS=1 make test and review "
        "git diff tests/fixtures"
    )


def test_data_sources_gives_the_licence_notice_and_a_list_only_for_more_than_one_citation():
    av2, boreas, _own = _example_sources()["sources"]
    assert boreas["licence"]["notice"] == "Made-up notice: write to removal@example.com to remove personal data."
    assert boreas["licence"]["citation"] == [
        "Made-up citation of the Boreas paper.",
        "Made-up citation of the Boreas Road Trip paper.",
    ]
    assert av2["licence"]["citation"] == "Made-up citation of the Argoverse 2 paper."


def test_data_sources_gives_the_origin_kind_of_each_source_from_its_run_its_adapter_or_its_uploads():
    """With nothing to tell, the origin is unknown."""
    av2, boreas, own = _example_sources()["sources"]
    assert (boreas["origin"], own["origin"], av2["origin"]) == ("s3_public", "upload", "s3_public")
    srcs = ("other", "physicalai-av", "tartan", "zod")
    lake = {f"catalog/sources/{s}.json": {"source": s, "pii": "redacted"} for s in srcs}
    assert [s["origin"] for s in _sources(lake)["sources"]] == [U, "hf", "https_public", "staged"]


def test_total_sums_the_lidar_and_actors_of_the_drives_that_give_them():
    """The rate counts only when it is the same. A value that no drive gives is unknown."""
    a = M.measured(
        {
            "lidar": {"count": 5, "frames": 198, "rate_hz": 10.0},
            "actors": {"cuboids": True, "tracks": 3, "counts": {"car": 2, "pedestrian": 1}},
        }
    )
    b = M.measured({"lidar": {"scans": 50, "rate_hz": 9.9}, "actors": {"cuboids": False, "tracks": 0}})
    c = M.measured({"windows": 1})
    t = M.total([a, b, c])
    assert t["lidar"] == {"drives": 2, "frames": 198, "scans": 50, "rate_hz": U}
    assert t["actors"] == {"drives": 2, "cuboids": 1, "tracks": 3, "counts": {"car": 2, "pedestrian": 1}}
    assert M.total([a, a])["lidar"]["rate_hz"] == 10.0
    assert M.total([c])["lidar"] == {"drives": 0, "frames": U, "scans": U, "rate_hz": U}
    assert M.total([c])["actors"] == {"drives": 0, "cuboids": U, "tracks": U, "counts": U}
    doc = _example_sources()
    av2, _boreas, _own = doc["sources"]
    assert av2["counts"]["lidar"] == {"drives": 2, "frames": 397, "scans": U, "rate_hz": 10.0}
    assert av2["counts"]["actors"] == {
        "drives": 2,
        "cuboids": 2,
        "tracks": 58,
        "counts": {"bicycle": 2, "car": 42, "pedestrian": 9, "trailer": 5},
    }
    assert "  actors of 2 drives: cuboids in 2 · tracks 58 (bicycle 2, car 42, pedestrian 9, trailer 5)" in (
        lib_sources.lines(doc)
    )


def test_the_frame_of_an_ncore_check_is_not_that_of_another_runs_map():
    """No check compares the checks of two runs, so the drive has no frame. With both of one run the frame is read
    (here unknown: not in the bucket)."""
    check = lambda what, run: M.check("PASS", f"s3://arts/{what}/source=zod/drive_id=d/run_id={run}/c.json", "a" * 64)
    pool = types.SimpleNamespace(map=lambda f, xs: map(f, xs))
    frame = lambda run: lib_sources._drive_rows(
        types.SimpleNamespace(pool=pool),
        "zod",
        {"d": {"checks": {"ncore": check("ncore", "A"), "map": check("maps", run)}}},
        {},
        [],
        U,
    )[0]["frame"]
    assert (frame("B"), frame("A")) == (None, U)


def test_an_import_record_over_the_read_limit_is_read_at_its_version():
    """A failed run's next attempt writes its run.json again: a page that is open shows the newer one."""
    seen, at = [], iter(["t1", "t2"])
    reader = types.SimpleNamespace(
        run_folders_listed=lambda *_: {"folders": [("x", "runs/x/")], "cut": False},
        pool=types.SimpleNamespace(map=lambda f, xs: map(f, xs)),
        check_key=lambda *_: None,
        get_json=lambda *_: {"_unreadable": True},
        head=lambda *_: {"modified": next(at)},
        json_at=lambda where, key, version, limit: seen.append((version, limit)) or {"params": {}},
    )
    assert [lib_sources._runs(reader)[2] for _ in range(2)] == [0, 0]
    assert seen == [("t1", lib_sources.RUN_JSON_MAX), ("t2", lib_sources.RUN_JSON_MAX)]


def test_data_sources_lists_each_drive_with_its_checks_and_the_frame_of_its_ncore_checks(monkeypatch):
    """The frame is null without a frame block, and unknown past FRAME_READS reads, with a note."""
    av2, boreas, own = _example_sources()["sources"]
    w0 = av2["drives"][0]
    assert (w0["drive_id"], w0["ncore"]["verdict"], w0["map"]["verdict"]) == ("argoverse2-0a1b2c3d4e5f", "PASS", "PASS")
    assert w0["ncore"]["uri"].endswith("/checks/checks.json") and w0["ncore"]["sha256"] == "a" * 64
    assert w0["frame"] == {"poses": 198, "of": 198, "max_translation_m": 0.0004, "tolerance_m": 0.05}
    assert [(d["ncore"]["verdict"], d["frame"]) for d in boreas["drives"]] == [("PASS", None), ("FAIL", None)]
    assert own["drives"] == [{"drive_id": "a1b2c3d4e5f6", "ncore": None, "map": None, "frame": None}]
    # a map check that did not pass gives its first rule, for the map.xodr cell
    w1 = av2["drives"][1]
    assert (w1["map"]["verdict"], w1["map"]["reason"]) == (
        "WARN",
        "The ego box leaves the lanes at 3 of 198 scored pose(s) (LANE_UNION)",
    )
    assert "reason" not in w0["map"]
    monkeypatch.setattr(lib_sources, "FRAME_READS", 1)
    doc = _example_sources()
    assert [d["frame"] == U for d in doc["sources"][0]["drives"]] == [False, True]
    assert "argoverse2: the frame of the first 1 of 2 NCore checks is read" in doc["notes"]

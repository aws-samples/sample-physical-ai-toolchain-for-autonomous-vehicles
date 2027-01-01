"""scripts/lineage/sources.py: the PhysicalAI-AV forms and the walk over a run's ancestors. Offline, made-up IDs."""

import pytest

from helpers import ROOT, load_module
from stacks import layout

SRC = load_module("lineage_sources", ROOT / "scripts/lineage/sources.py")
UUID = "a1b2c3d4-0000-4000-8000-000000000000"
DRIVE = f"physicalai-av-{UUID}"
RUN = layout.new_run_id(ms=1_800_000_000_000, rnd=1)
OWN_CLIP = "clips/source=own/drive_id=drive-a/window=4s/clip=000001"

PHYSICALAI_AV = [
    # the word between "=", "/", "-" and "."
    f"clips/source=physicalai-av/drive_id={DRIVE}/window=4s/clip=000001/camera_front.mp4",
    f"catalog/drives/{DRIVE}.json",
    "catalog/sources/physicalai-av.json",
    DRIVE,
    "physicalai-av@" + "0" * 40,  # the register's dataset: "@" after the word
    # an S3 URI is judged by its key
    f"s3://gpu-bucket/ncore/source=physicalai-av/drive_id={DRIVE}/run_id={RUN}/checks/checks.json",
    # a Transfer clip name: "_" is no letter or digit
    f"clip:source_physicalai-av_drive_id_{DRIVE}_window_4s_clip_000001_camera_front",
    # NVIDIA's datasets, a clip UUID, an NVIDIA scene
    f"hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NCore/clips/{UUID}/",
    "s3://gpu-bucket/cache/hf/hub/datasets--nvidia--PhysicalAI-Autonomous-Vehicles/snapshots/r/camera/a.mp4",
    f"clip:{UUID}",
    f"clipgt-{UUID}",
]
OWN = [
    f"{OWN_CLIP}/camera_front.mp4",
    "s3://physicalai-av-bucket/" + OWN_CLIP + "/a.mp4",  # a bucket name is no source
    "clip:c0",
    "hf://nvidia/Cosmos-Transfer2.5-2B",  # an NVIDIA model, not a dataset
    UUID,
    None,
]


@pytest.mark.parametrize("value", PHYSICALAI_AV)
def test_every_physicalai_av_form_is_confidential(value):
    assert SRC.confidential_source(value)


@pytest.mark.parametrize("value", OWN)
def test_own_forms_and_bucket_names_are_not(value):
    assert not SRC.confidential_source(value)


def _rid(n: int) -> str:
    return layout.new_run_id(ms=1_800_000_000_000, rnd=100 + n)


def test_the_walk_follows_data_fails_closed_and_takes_data_licence_as_a_hint():
    """A missing record, a failed read or a chain past MAX_DEPTH is confidential. A data_licence note counts only when
    no run of the walk names a source."""
    records: dict = {}

    def read(stage, run_id):
        if stage == "broken":
            raise OSError("AccessDenied")
        return records.get(run_id, (None, None))

    def run(rid, *inputs, licence=False, parents=(), register=None):
        records[rid] = (
            register,
            {
                "run_id": rid,
                "inputs": [{"name": n, "uri": u} for n, u in inputs],
                "params": {"data_licence": "x"} if licence else {},
                "parents": [{"stage": s, "run_id": r} for s, r in parents],
            },
        )
        return rid

    def why(stage, rid):
        return SRC.reason(SRC.ancestors(stage, rid, read))

    pv = run(_rid(1), ("ncore", f"s3://b/ncore/source=physicalai-av/drive_id={DRIVE}/run_id={_rid(2)}/sequence/"))
    nurec = run(_rid(3), ("dataset", f"s3://b/datasets/ncore/seq-a-snow/{pv}/"))
    assert (
        why("nurec", nurec) == f"transfer/{pv} read s3://b/ncore/source=physicalai-av/drive_id={DRIVE}/run_id="
        f"{_rid(2)}/sequence/"
    )
    gym = run(_rid(4), register={"run_id": _rid(4), "sources": ["physicalai-av"], "scene_ids": [f"clipgt-{UUID}"]})
    scene = run(_rid(10), register={"run_id": _rid(10), "sources": ["own"]})
    own_usdz = f"s3://b/runs/stage=nurec/dt=2026-01-01/run_id={scene}/output/a/last.usdz"
    sim = run(_rid(5), ("scene_usdz", own_usdz), parents=[("alpagym", gym)])
    assert why("alpasim", sim) is None
    assert why("alpasim", run(_rid(6), parents=[("nurec", _rid(7))])).endswith("no register record and no run.json")
    assert "did not read (OSError)" in why("alpasim", run(_rid(8), parents=[("broken", _rid(9))]))
    chain = [run(_rid(20))]
    for i in range(SRC.MAX_DEPTH + 1):
        chain.append(run(_rid(21 + i), parents=[("transfer", chain[-1])]))
    assert "levels of ancestors" in why("transfer", chain[-1])
    own = run(_rid(40), ("ncore", f"s3://b/ncore/source=own/drive_id=drive-a/run_id={_rid(41)}/"), licence=True)
    records[_rid(41)] = ({"run_id": _rid(41), "sources": ["own"], "drive_ids": ["drive-a"]}, None)
    copied = run(_rid(42), ("ncore", "s3://b/datasets/ncore/hand-copy/r1/"), licence=True)
    assert why("transfer", own) is None and "data_licence" in why("transfer", copied)


def test_an_alpasim_run_whose_params_name_nvidia_scenes_is_confidential_without_their_inputs():
    """A WARNING path of run_alpasim.sh leaves run.json without the scenes' inputs, so a run without its own scene
    counts as NVIDIA scenes (fail closed). AlpaGym weights are no scene."""

    def why(stage, params, inputs=(), parents=()):
        doc = {"run_id": RUN, "inputs": list(inputs), "params": params, "parents": list(parents)}
        nurec = {"run_id": RUN, "inputs": [], "params": {}, "parents": []}
        return SRC.reason(SRC.ancestors(stage, RUN, lambda s, _r: (None, doc if s == stage else nurec)))

    weights = [{"stage": "alpagym", "run_id": RUN}]
    for stage, runner in (("alpasim", {"driver": "vavam"}), ("alpagym", {"experiment": "e"})):
        for params in ({"suite": "public_2601_video_model"}, {"scene_ids": "clipgt-a,clipgt-b"}, runner):
            assert SRC.NVIDIA_SCENES in (why(stage, params) or ""), (stage, params)
        assert SRC.NVIDIA_SCENES in (why(stage, runner, parents=weights) or ""), stage
    assert why("alpasim", {"scene_ids": "own-scene-1"}) is None and why("transfer", {"suite": "x"}) is None
    usdz = [{"uri": f"s3://b/runs/stage=nurec/dt=2026-01-01/run_id={RUN}/output/a/last.usdz", "name": "scene_usdz"}]
    assert why("alpasim", {"driver": "vavam"}, inputs=usdz) is None
    # a scene outside a NuRec run folder is no own scene (fail closed)
    deep = f"s3://b/datasets/tmp/runs/stage=nurec/dt=2026-01-01/run_id={RUN}/x.usdz"  # a runs/ folder copied deeper
    for uri in (f"s3://b/runs/desktop/labels/{UUID}.usdz", "s3://b/scenes/own/scene.usdz", deep):
        assert SRC.NVIDIA_SCENES in (why("alpasim", {"driver": "vavam"}, [{"uri": uri, "name": "scene_usdz"}]) or "")
    assert why("alpasim", {"driver": "vavam"}, parents=[{"stage": "nurec", "run_id": RUN}]) is None
    assert why("alpagym", {"experiment": "e", "nurec_runs": RUN}) is None


def test_the_scene_that_an_alpasim_run_builds_from_a_route_b_scenario_is_followed():
    """route_b_scene.py writes the scene into the AlpaSim run's folder, so the walk follows its Transfer-Auto run."""
    ta, sim = _rid(60), _rid(61)
    records: dict = {}

    def run(rid, inputs=(), params=None, parents=()):
        doc = {"run_id": rid, "inputs": list(inputs), "params": params or {}, "parents": list(parents)}
        records[rid] = (None, doc)

    def alpasim(folder=sim, parents=({"stage": "cosmos3", "run_id": ta},), name="scene/scene.usdz"):
        scene = {"name": "scene_usdz", "uri": f"s3://b/{layout.run_prefix('alpasim', folder)}{name}"}
        run(sim, [scene], {"driver": "vavam", "transfer_auto_run": ta}, parents)
        return SRC.reason(SRC.ancestors("alpasim", sim, lambda _s, r: records.get(r, (None, None))))

    run(ta)
    assert alpasim() is None
    run(ta, [{"name": "ncore", "uri": f"s3://b/ncore/source=physicalai-av/drive_id={DRIVE}/run_id={_rid(62)}/"}])
    assert "source=physicalai-av" in alpasim() and SRC.NVIDIA_SCENES not in alpasim()
    run(ta)
    assert SRC.NVIDIA_SCENES in alpasim(folder=_rid(63)) and SRC.NVIDIA_SCENES in alpasim(parents=())
    assert SRC.NVIDIA_SCENES in alpasim(name="other.usdz")

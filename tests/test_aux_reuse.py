"""NuRec aux reuse across runs (resume.py reuse-find / reuse-index, run_nurec.sh).

Another run's aux/ is used only for the same aux identity and unchanged files."""

from __future__ import annotations

import json
import os
import re
import shutil

import pytest

from helpers import ROOT, fake_aws_cli, load_module, run_bash, run_python

rs = load_module("resume", ROOT / "scripts/resume.py")
DIGEST = "sha256:" + "1" * 64
ROWS = [
    ("request", "CLIP_ID=c1"),
    ("request", "DATASET_S3="),
    ("request", "CAMERAS=a,b"),
    ("request", "AUX_ARGS=--store-meta"),
    ("inputs", "rev:" + "a" * 40),
    ("images", DIGEST),  # the ID of the NuRec tools image
    ("code", "c" * 64),
]
AUX_FILES = {"seq.aux.zarr.itar": b"aux-data", "seq.aux-meta.json": b"{}"}
# the reuse index, outside the run folders
INDEX = "state/reuse/stage=nurec/name=aux"
RUN = "01mcc5rm0000000000000000fm"  # a made-up run that generated and indexed its aux/
FOLDER = f"runs/stage=nurec/dt=2027-01-15/run_id={RUN}/"


@pytest.fixture()
def s3(tmp_path, monkeypatch):
    env, root, log = fake_aws_cli(tmp_path)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return root / "gpu-bucket", log


def _generated(bucket, tmp_path, run: str, rows=ROWS) -> str | None:
    """A run that generated aux/, uploaded it and indexed it."""
    root = tmp_path / f"aux-{run}"
    root.mkdir()
    for name, data in AUX_FILES.items():
        (root / name).write_bytes(data)
        dst = bucket / f"{rs.layout().run_prefix('nurec', run)}aux/{name}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
    return rs.reuse_index(
        "gpu-bucket", "nurec", "aux", rs.identity(rows), run, "aux/", str(root), str(tmp_path / f"index-{run}.json")
    )


def _find(tmp_path, rows=ROWS, dest="dest"):
    d = tmp_path / dest
    d.mkdir(exist_ok=True)
    return rs.reuse_find("gpu-bucket", "nurec", "aux", rs.identity(rows), str(d), str(tmp_path / "read.json")), d


def test_a_run_of_the_same_aux_identity_reuses_the_indexed_aux(s3, tmp_path):
    bucket, _ = s3
    assert _generated(bucket, tmp_path, RUN) is None
    index = json.loads((bucket / f"{INDEX}/{rs.identity(ROWS)['sha256']}.json").read_text())
    assert (index["run_id"], index["prefix"], index["identity"]["request"]["CAMERAS"]) == (RUN, "aux/", "a,b")
    assert sorted(f[:2] for f in index["files"]) == sorted([n, len(d)] for n, d in AUX_FILES.items())
    (src, folder, why, n), dest = _find(tmp_path)
    assert (src, folder, why, n) == (RUN, FOLDER, "", 2)
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == AUX_FILES


@pytest.mark.parametrize("part", ["request", "images"])
def test_never_across_a_different_identity(s3, tmp_path, part):
    bucket, _ = s3
    _generated(bucket, tmp_path, RUN)
    rows = [(p, v + "x" if p == part else v) for p, v in ROWS]
    (src, _folder, why, _n), dest = _find(tmp_path, rows)
    assert src is None and why == "no earlier run with this identity" and not list(dest.iterdir())


def test_an_incomplete_identity_neither_reuses_nor_indexes(s3, tmp_path):
    bucket, _ = s3
    rows = [(p, "" if p == "images" else v) for p, v in ROWS]  # an image pulled by tag only (ALLOW_UNPINNED=1)
    assert _generated(bucket, tmp_path, RUN, rows).startswith("identity incomplete: images")
    assert not (bucket / "state").exists()
    (src, _folder, why, _n), _ = _find(tmp_path, rows)
    assert src is None and why.startswith("identity incomplete")


def test_changed_or_missing_source_files_are_not_used(s3, tmp_path):
    bucket, _ = s3
    _generated(bucket, tmp_path, RUN)
    (bucket / FOLDER / "aux/seq.aux.zarr.itar").write_bytes(b"aux-DATA")  # same size, other ETag
    (src, _folder, why, _n), dest = _find(tmp_path)
    assert src is None and "seq.aux.zarr.itar missing or changed" in why and not list(dest.iterdir())
    (bucket / FOLDER / "aux/seq.aux.zarr.itar").unlink()
    (src, _folder, why, _n), _ = _find(tmp_path, dest="dest2")
    assert src is None and "missing or changed" in why


def test_an_index_is_written_only_after_every_file_is_uploaded(s3, tmp_path):
    bucket, _ = s3
    root = tmp_path / "aux-r2"
    root.mkdir()
    for name, data in AUX_FILES.items():
        (root / name).write_bytes(data)
    (bucket / FOLDER / "aux").mkdir(parents=True)
    (bucket / FOLDER / "aux/seq.aux-meta.json").write_bytes(b"{}")  # the other file did not make it
    why = rs.reuse_index("gpu-bucket", "nurec", "aux", rs.identity(ROWS), RUN, "aux/", str(root), str(tmp_path / "i"))
    assert why.startswith(f"not uploaded to s3://gpu-bucket/{FOLDER}aux/: seq.aux.zarr.itar")
    assert not (bucket / "state").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"run_id": "../alpasim/r1"},
        {"prefix": "../r9/aux/"},
        {"prefix": "aux"},
        {"prefix": "resume/sets/a/"},
        {"stage": "alpasim"},
        {"name": "seed"},
        {"v": 2},
        {"schema": "x"},
        {"files": [["../../datasets/x", 3, "e" * 32]]},
        {"files": [["x", 3]]},
        {"files": [["x", 3, 'a"b']]},
        {"files": []},
        {"identity": {"sha256": "0" * 64, "parts": {}}},
    ],
)
def test_an_index_that_breaks_the_rules_is_not_used(s3, tmp_path, change):
    """Any role that writes runs/nurec/* can write an index: it may name only its stage, identity and run files
    (not its resume state)."""
    bucket, _ = s3
    _generated(bucket, tmp_path, RUN)
    key = bucket / f"{INDEX}/{rs.identity(ROWS)['sha256']}.json"
    key.write_text(json.dumps({**json.loads(key.read_text()), **change}))
    (src, _folder, why, _n), dest = _find(tmp_path)
    assert src is None and why.startswith(f"s3://gpu-bucket/{INDEX}/") and not list(dest.iterdir()), why


def test_the_cli_prints_the_identity_and_the_source(s3, tmp_path):
    bucket, _ = s3
    _generated(bucket, tmp_path, RUN)
    parts = tmp_path / "aux-identity.tsv"
    parts.write_text("".join(f"{p}\t{v}\n" for p, v in ROWS))

    def find(stage: str):
        args = ["--parts", parts, "--bucket", "gpu-bucket", "--stage", stage, "--name", "aux", "--dest", tmp_path / "d"]
        return run_python(
            "-I", ROOT / "scripts/resume.py", "reuse-find", *args, capture_output=True, text=True, timeout=60
        )

    r = find("nurec")
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [
        f"identity={rs.identity(ROWS)['sha256']} 1",
        f"source={RUN}",
        f"folder={FOLDER}",
        "files=2",
    ]
    r = find("Nurec/..")
    assert r.returncode == 2 and "stage" in r.stderr


NUREC = (ROOT / "scripts/run_nurec.sh").read_text()


def _runner_functions(*names: str) -> str:
    out = []
    for name in names:
        m = re.search(rf"^{name}\(\) \{{.*\}}$", NUREC, re.M) or re.search(
            rf"^{name}\(\) \{{.*?^\}}$", NUREC, re.S | re.M
        )
        assert m, name
        out.append(m.group(0))
    return "\n".join(out)


def _nurec(start: str, end: str) -> str:
    """run_nurec.sh from `start` up to `end` (not included)."""
    i = NUREC.index(start)
    return NUREC[i : NUREC.index(end, i)]


# nurec_recipe, from its inputs to its first call
RECIPE = _nurec('NRE_CONFIG_GIVEN="${NRE_CONFIG:-}"', "\nnurec_recipe\n") + "\nnurec_recipe\n"


def test_the_runner_glue_reuses_only_the_same_aux_identity_and_records_it(s3, tmp_path):
    """r1 indexes, r2 (same identity) reuses, r3 (other cameras) generates, r4 (AUX_REUSE=0) uses no index."""
    bucket, _ = s3
    (bucket / "code/scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/resume.py", bucket / "code/scripts/resume.py")
    shutil.copy(ROOT / "stacks/layout.py", bucket / "code/scripts/layout.py")  # PhysicalAiAutoBase deploys it there
    fns = _runner_functions("aux_py", "aux_gen", "aux_identity_parts", "aux_reuse_find", "aux_reuse_index")
    script = f'''
        set -uo pipefail
        BUCKET=gpu-bucket CLIP_ID=c1 DATASET_S3= AUX_ARGS=--store-meta AUX_INPUT=rev:{"a" * 40} MANIFEST=pai_c1.json
        phase() {{ echo "PHASE $*"; }}
        run_record() {{ echo "$*" >> "$WORK/records"; }}
        NUREC_TOOLS_ID={DIGEST}
        aux() {{ echo "generated by $RUN_ID" > "$AUX/seq.aux.zarr.itar"; echo '{{}}' > "$AUX/seq.aux-meta.json"; }}
        {fns}
        run() {{
          RUN_ID=$1 CAMERAS=$2 WORK="{tmp_path}/w-$1" AUX_REUSE=${{3:-1}} AUX_IDENTITY=""
          S3=s3://gpu-bucket/runs/stage=nurec/dt=2027-01-15/run_id=$RUN_ID AUX=$WORK/aux AUX_RU=$WORK/aux-reuse
          mkdir -p "$AUX" "$AUX_RU" && aws s3 cp s3://gpu-bucket/code/scripts/resume.py "$AUX_RU/resume.py" --quiet \
            && aws s3 cp s3://gpu-bucket/code/scripts/layout.py "$AUX_RU/layout.py" --quiet
          if aux_reuse_find; then echo "$1: reused $(cat "$AUX/seq.aux.zarr.itar")"
          else
            aux_gen
            for f in "$AUX"/*; do aws s3 cp "$f" "$S3/aux/${{f##*/}}" --quiet; done
            aux_reuse_index; echo "$1: generated"
          fi
        }}
        run 01mcc5rm0000000000000000g8 a,b; run 01mcc5rm0000000000000000g9 a,b; run 01mcc5rm0000000000000000ga a,c
        run 01mcc5rm0000000000000000gb a,b 0
    '''
    env = {**os.environ, "PATH": os.environ["PATH"] + ":/usr/sbin:/sbin"}
    r = run_bash(script, capture_output=True, text=True, timeout=120, env=env)
    lines = [x for x in r.stdout.splitlines() if re.match(r"01\w{24}: ", x)]
    assert lines == [
        "01mcc5rm0000000000000000g8: generated",
        "01mcc5rm0000000000000000g9: reused generated by 01mcc5rm0000000000000000g8",
        "01mcc5rm0000000000000000ga: generated",
        "01mcc5rm0000000000000000gb: generated",
    ], r.stdout + r.stderr
    assert "PHASE aux: reusing 2 file(s) of run 01mcc5rm0000000000000000g8 (the same aux identity" in r.stdout
    rec = (tmp_path / "w-01mcc5rm0000000000000000g9/records").read_text().splitlines()
    assert (
        "input s3://gpu-bucket/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm0000000000000000g8/aux/ aux" in rec
        and "param aux_reused_from 01mcc5rm0000000000000000g8" in rec
    )
    ident = [x for x in rec if x.startswith("param aux_identity ")]
    assert len(ident) == 1 and re.fullmatch(r"param aux_identity [0-9a-f]{64}", ident[0])
    assert ident == [
        x
        for x in (tmp_path / "w-01mcc5rm0000000000000000g8/records").read_text().splitlines()
        if x.startswith("param aux_identity ")
    ]
    assert not any(
        "aux_reused_from" in x for x in (tmp_path / "w-01mcc5rm0000000000000000ga/records").read_text().splitlines()
    )
    # r4 has r1's identity: its index would replace r1's owner
    assert sorted(json.loads(p.read_text())["run_id"] for p in (bucket / INDEX).iterdir()) == [
        "01mcc5rm0000000000000000g8",
        "01mcc5rm0000000000000000ga",
    ]
    assert not (tmp_path / "w-01mcc5rm0000000000000000gb/records").exists(), "AUX_REUSE=0 looked up the index"


def test_aux_reuse_is_a_0_or_1_option_of_the_nurec_state_outside_the_resume_identity():
    """Not in the resume identity, so a run continues its state whatever AUX_REUSE is (test_spot_resume.py)."""
    from stacks.sfn_runner import stages as S

    assert "AUX_REUSE" in S.STAGES["nurec"]["env"] and S.FORMATS["AUX_REUSE"] == "[01]"
    assert "AUX_REUSE" not in S.RESUME_IDENTITY_ENV["nurec"]


def test_aux_s3_turns_the_aux_reuse_off():
    # AUX_S3 names the aux/ to use: no index lookup or write
    assert 'if [ -n "$AUX_S3" ]; then\n  AUX_REUSE=0\n' in NUREC


def _nurec_defaults(env: dict) -> tuple[str, str, str]:
    """The (NRE_CONFIG, NRE_OVERRIDES, AUX_ARGS) that scripts/run_nurec.sh resolves for these variables."""
    lidar = next(line for line in NUREC.splitlines() if line.startswith('LIDAR="${LIDAR:-'))
    script = lidar + "\n" + RECIPE + 'printf "%s\\n%s\\n%s" "$NRE_CONFIG" "$NRE_OVERRIDES" "$AUX_ARGS"\n'
    out = run_bash(script, env={"PATH": os.environ["PATH"], **env}, capture_output=True, text=True, check=True).stdout
    return tuple(out.split("\n"))


def test_the_recipe_follows_the_lidar_and_explicit_values_win():
    """car2sim_6cam's road is a lidar ground mesh. InstantNuRec's point cloud is used only with INSTANT_NUREC=1."""
    lidar = ("configs/apps/prod/Hyperion-8.1/car2sim_6cam.yaml", "", "--store-meta --no-seg-logits --lidar-seg-camvis")
    assert _nurec_defaults({}) == (lidar[0], f"{_INIT}lidar_rig_trajectory", lidar[2])
    assert _nurec_defaults({"INSTANT_NUREC": "1"}) == lidar
    # the lidar start without a seed (car2sim_6cam's own start reads the seed's PLY) comes before the operator's
    # overrides, unless they set or delete the background initialization
    road = "model/gaussians/initialization@model.layers.road.initialization=random"
    assert _nurec_defaults({"NRE_OVERRIDES": road})[1] == f"{_INIT}lidar_rig_trajectory;{road}"
    assert _nurec_defaults({"NRE_OVERRIDES": road, "INSTANT_NUREC": "1"})[1] == road
    assert _nurec_defaults({"NRE_OVERRIDES": road, "NRE_CONFIG": "configs/own.yaml"})[1] == road
    for own in (f"{road};{_INIT}random", f"~{_INIT[:-1]}"):
        assert _nurec_defaults({"NRE_OVERRIDES": own})[1] == own
    cfg, ovr, aux = _nurec_defaults({"LIDAR": "none"})
    assert cfg == "configs/apps/Alpasim/alpasim_3dgut.yaml"
    assert ovr.split(";") == [
        "logger=dummy",
        "model/gaussians/initialization@model.layers.background.initialization=random",
        "dataset.n_train_sample_lidar_rays=0",
        "loss.lidar.lambda_=0.0",
        "checkpoint.artifact.enabled=true",
        "checkpoint.artifact.rig_trajectories.enabled=true",
        "checkpoint.artifact.sequence_tracks.enabled=true",
        "checkpoint.artifact.mesh.generic.enabled=false",
        "checkpoint.artifact.mesh.ground.enabled=false",
    ]
    assert aux == "--store-meta --no-lidar-seg-camvis --no-ego-mask"
    assert _nurec_defaults(
        {"LIDAR": "none", "NRE_CONFIG": "configs/x.yaml", "NRE_OVERRIDES": "a=1", "AUX_ARGS": "--store-meta"}
    ) == ("configs/x.yaml", "a=1", "--store-meta")


ONE_CAMERA = ["camera_front_wide_120fov"]
# more than car2sim_6cam's 6, with 3 of the 4 Alpamayo driver cameras late in the list
EIGHT_CAMERAS = [
    "camera_rear_left_70fov",
    "camera_a",
    "camera_cross_left_120fov",
    "camera_b",
    "camera_front_wide_120fov",
    "camera_c",
    "camera_front_tele_30fov",
    "camera_d",
]


@pytest.mark.parametrize(
    "seq,given,want,fails",
    [
        (ONE_CAMERA, "", "camera_front_wide_120fov", False),  # unset: the sequence's own cameras
        (ONE_CAMERA, "camera_front_wide_120fov", "camera_front_wide_120fov", False),
        (ONE_CAMERA, "camera_front_wide_120fov,camera_front_tele_30fov", "", True),  # a camera that the sequence lacks
        # more than 6: the driver cameras first, then the others in list order
        (
            EIGHT_CAMERAS,
            "",
            "camera_front_wide_120fov,camera_front_tele_30fov,camera_cross_left_120fov,"
            "camera_rear_left_70fov,camera_a,camera_b",
            False,
        ),
        # a PhysicalAI-AV sequence (7 cameras): the 6 of the Alpamayo 2 Edge driver
        (
            [
                "camera_cross_left_120fov",
                "camera_cross_right_120fov",
                "camera_front_tele_30fov",
                "camera_front_wide_120fov",
                "camera_rear_tele_30fov",
                "camera_rear_left_70fov",
                "camera_rear_right_70fov",
            ],
            "",
            "camera_front_wide_120fov,camera_front_tele_30fov,camera_cross_left_120fov,camera_cross_right_120fov,"
            "camera_rear_left_70fov,camera_rear_right_70fov",
            False,
        ),
        # an ID that is not a sensor ID would reach NuRec's Hydra overrides
        (["camera_front_wide_120fov", "camera_x,dataset.path=/x"], "", "", True),
    ],
)
def test_an_own_sequence_trains_on_its_own_cameras_and_a_given_list_must_be_part_of_it(
    tmp_path, seq, given, want, fails
):
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "seq.json").write_text(
        json.dumps(
            {
                "component_stores": [
                    {"path": "seq.ncore4.zarr.itar", "components": {}},
                    {"path": "seq.ncore4-cam.zarr.itar", "components": {"cameras": {c: {} for c in seq}}},
                ]
            }
        )
    )
    script = (
        f'DS={ds}; MANIFEST=seq.json; CAMERAS_GIVEN="{given}"; CAMERAS="${{CAMERAS_GIVEN:-nvidia-default}}"; '
        'phase() { echo "[PHASE] $*"; }; run_record() { :; }\n'
        + _nurec("  SEQ_CAMERAS=", "  run_record param cameras")
        + '\necho "CAMERAS=$CAMERAS"'
    )
    r = run_bash(script, capture_output=True, text=True)
    out = r.stdout + r.stderr
    if fails:
        assert r.returncode != 0 and (
            "does not have" in out and "camera_front_wide_120fov" in out or "is not [A-Za-z0-9_]{1,96}" in out
        ), out
    else:
        assert r.returncode == 0 and f"CAMERAS={want}" in out.splitlines(), out


@pytest.mark.parametrize(
    "first_error,retried",
    [
        # normal lines name the cameras and CUDA. The error is about the path
        ("loading camera sensor groups: camera_front_wide_120fov\nCUDA device 0\nValueError: not a json file", True),
        ("ValueError: Camera sensor 'camera_front_tele_30fov' not available in loaded camera sensor groups", False),
        ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", False),
    ],
)
def test_the_aux_step_retries_the_other_path_only_after_a_path_error_and_keeps_the_first_log(
    tmp_path, first_error, retried
):
    # the manifest path fails with first_error; the .zarr.itar path passes
    script = (
        f'WORK={tmp_path}; MANIFEST=seq.json; phase() {{ echo "[PHASE] $*"; }}\n'
        'aux() { if [ "$1" = seq.json ]; then printf "%s\\n" "$FIRST" > "$2"; return 1; fi; echo ok > "$2"; }\n'
        + _runner_functions("aux_gen")
        + "\naux_gen"
    )
    r = run_bash(
        script, env={"PATH": os.environ["PATH"], "FIRST": first_error}, capture_output=True, text=True, timeout=60
    )
    assert (r.returncode == 0) == retried, r.stdout + r.stderr
    assert (tmp_path / "aux.log").read_text().strip() == first_error
    assert (tmp_path / "aux2.log").exists() == retried


def _sequence_meta(tmp_path, lidars):
    ds = tmp_path / "ds"
    ds.mkdir()
    stores = [
        {"path": "seq.ncore4.zarr.itar", "components": {}},
        {"path": "seq.ncore4-cam.zarr.itar", "components": {"cameras": {"camera_front_wide_120fov": {}}}},
        *({"path": f"seq.ncore4-{l}.zarr.itar", "components": {"lidars": {l: {}}}} for l in lidars),
    ]
    (ds / "seq.json").write_text(json.dumps({"component_stores": stores}))
    return ds


@pytest.mark.parametrize(
    "lidars,given,want_lidar,want_cfg",
    [
        ([], "", "", "configs/apps/Alpasim/alpasim_3dgut.yaml"),  # camera-only data: the camera-only recipe
        (["lidar_front"], "", "lidar_front", "configs/apps/prod/Hyperion-8.1/car2sim_6cam.yaml"),  # its own lidar ID
        ([], "none", "", "configs/apps/Alpasim/alpasim_3dgut.yaml"),
    ],
)  # a given LIDAR is kept
def test_an_own_sequence_without_a_lidar_trains_on_the_cameras_only(tmp_path, lidars, given, want_lidar, want_cfg):
    """Training stops on a lidar that the data lacks, so the sequence's meta .json sets the recipe."""
    ds = _sequence_meta(tmp_path, lidars)
    lidar = _nurec('LIDAR_GIVEN="${LIDAR:-}"', "EPOCHS=")
    derive = _nurec('if [ -n "$DATASET_S3" ] && [ -z "$LIDAR_GIVEN" ]; then', 'echo "run_id=$RUN_ID')
    # aws: `s3 ls <prefix>/` lists the folder, `s3 cp <key> -` prints the file
    aws = (
        f'aws() {{ if [ "$2" = ls ]; then for f in {ds}/*; do echo "2026-01-01 00:00:00 1 ${{f##*/}}"; done; '
        f'else cat "{ds}/${{3##*/}}"; fi; }}; sudo() {{ :; }}\n'
    )
    script = (
        aws
        + f"DATASET_S3=s3://b/ds/; LIDAR={given!r}\n"
        + lidar
        + RECIPE
        + derive
        + 'echo "LIDAR=$LIDAR"; echo "CFG=$NRE_CONFIG"\n'
    )
    r = run_bash(script, env={"PATH": os.environ["PATH"]}, capture_output=True, text=True)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and f"LIDAR={want_lidar}" in out.splitlines() and f"CFG={want_cfg}" in out.splitlines(), (
        out
    )


@pytest.mark.parametrize(
    "lidars, given, refused",
    [
        ([], "lidar_top_360fov", "lidar_top_360fov is not a lidar of the sequence (its lidars: none"),
        (["lidar_a", "lidar_b", "lidar_c"], "lidar_b", None),  # one lidar of the sequence (NuRec trains on one)
        (["lidar_a", "lidar_b"], "lidar_d", "lidar_d is not a lidar of the sequence"),
    ],
)
def test_a_given_lidar_that_the_sequence_does_not_have_stops_before_the_aux_step(tmp_path, lidars, given, refused):
    ds = _sequence_meta(tmp_path, lidars)
    block = _nurec("  # A given LIDAR must be a lidar of the sequence", '  run_record input "${DATASET_S3%/}/" dataset')
    script = f'DS={ds}; MANIFEST=seq.json; LIDAR=$1; phase() {{ echo "[PHASE] $*"; }}\n' + block + "echo PASSED\n"
    r = run_bash(script, given, capture_output=True, text=True)
    if refused:
        assert r.returncode != 0 and refused in r.stdout, r.stdout + r.stderr
    else:
        assert r.returncode == 0 and "PASSED" in r.stdout, r.stdout + r.stderr


_INIT = "model/gaussians/initialization@model.layers.background.initialization="


def _recipe_functions() -> str:
    """The runner's nurec_init_override, nurec_recipe_params and nurec_seed_init."""
    text = (ROOT / "scripts/run_nurec.sh").read_text()
    assert re.search(r"^nurec_recipe_params$", text, re.M) and re.search(r"^    nurec_seed_init$", text, re.M)
    return re.search(r"^NRE_INIT_RE=.*?^nurec_seed_init\(\) \{.*?^\}\n", text, re.S | re.M).group(0)


def test_the_runner_records_the_depth_of_its_recipe_and_its_overrides():
    """Two runs with the same cameras and lidar can start from another point cloud."""
    fn = _recipe_functions()
    random = f"logger=dummy;{_INIT}random"
    cases = (  # aux_args, the overrides in use, the operator's (empty: the recipe's default), aux_s3, what run.json has
        ("--store-meta --no-lidar-seg-camvis --no-ego-mask", random, "", "", ["none", "random", random, "false"]),
        (
            "--store-meta --depth-backend depthanythingv2",
            "logger=dummy",
            "logger=dummy",
            "",
            ["depthanythingv2", "default", "logger=dummy", "true"],
        ),
        (
            "--store-meta --depth-backend=depthanythingv2",
            "logger=dummy",
            "logger=dummy",
            "s3://b/aux/x/",
            ["supplied", "default", "logger=dummy", "true"],
        ),
        ("--store-meta --no-seg-logits --lidar-seg-camvis", "", "", "", ["none", "default", None, "false"]),
    )
    for aux_args, overrides, given_by, aux_s3, (depth, init, recorded, given) in cases:
        script = (
            'run_record() { printf "%s|%s|%s\\n" "$@"; }\n'
            "AUX_ARGS=$1 NRE_OVERRIDES=$2 NRE_OVERRIDES_GIVEN=$3 AUX_S3=$4\n" + fn + "nurec_recipe_params\n"
        )
        r = run_bash(script, aux_args, overrides, given_by, aux_s3, capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, r.stderr
        want = (
            [f"param|depth|{depth}", f"param|init|{init}"]
            + ([f"param|nre_overrides|{recorded}"] if recorded else [])
            + [f"param|nre_overrides_given|{given}"]
        )
        assert r.stdout.splitlines() == want, (aux_args, overrides, aux_s3, r.stdout)


@pytest.mark.parametrize(
    "overrides, seed, init",
    [
        ("", "", "lidar_rig_trajectory"),  # INSTANT_NUREC=1 whose seed failed: the lidar along the rig trajectory
        (f"logger=dummy;{_INIT}random", "", "random"),  # the camera-only default
        ("", "new", "instant-nurec"),  # INSTANT_NUREC=1 with a seed (new, or saved by an earlier attempt)
        (f"{_INIT}nrm_ply", "saved", "nrm_ply"),  # the user's override wins over a seed
        (f"{_INIT}random;dataset.n_train_sample_lidar_rays=0;{_INIT}nrm_ply", "", "nrm_ply"),  # the last one wins
        (f"{_INIT}random;~{_INIT}random", "", "default"),  # a delete puts the config's own initialization back
        (f"~{_INIT}random", "", "default"),  # a delete alone sets no initialization
        (f"++{_INIT}nrm_ply", "", "nrm_ply"),  # Hydra's force-add form
    ],
)
def test_the_runner_records_the_background_initialization_that_the_training_uses(overrides, seed, init):
    """run.json keeps the last value of a param, so a seed records instant-nurec after the start's init, unless
    NRE_OVERRIDES sets the initialization."""
    script = (
        'run_record() { printf "%s|%s|%s\\n" "$@"; }\nNRE_OVERRIDES=$1 SEED=$2 INSTANT_NUREC=1\n'
        + _recipe_functions()
        + "nurec_recipe_params\nnurec_seed_init\n"
    )
    r = run_bash(script, overrides, seed, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    recorded = [line.split("|")[2] for line in r.stdout.splitlines() if line.startswith("param|init|")]
    assert recorded[-1] == init, (overrides, seed, r.stdout)

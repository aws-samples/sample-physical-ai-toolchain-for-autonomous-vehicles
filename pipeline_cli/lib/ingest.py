"""The upload refusals that the CLI and the UI's Ingest form share, and the argv of `data sync-clips`. Only names are
read here, never a file's content: the launcher's dry run checks the catalogue and the rig against the recording.
"""

from __future__ import annotations

import os
import re
import sys
from types import ModuleType

from pipeline_cli.core import hints, repo
from pipeline_cli.core.errors import BadKey

RECORDING_EXTS = (".mcap", ".bag", ".db3")
VIDEO_EXTS = (".mp4", ".mov", ".m4v")  # any case; uploaded as raw/…/<camera>.mp4
SCAN_MAX = 10000  # entries looked at, so a mistyped / stops
_PAI_AV = re.compile(r"physicalai-autonomous-vehicles", re.I)  # the HF dataset and its cache
_CTRL = re.compile(r"[\x00-\x1f\x7f]")
_UTC = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)"
)  # run_catalog.py
LAUNCHER = "bin/data_upload.py"
UPLOAD_ARGS = ("source", "drive", "vehicle", "mount", "calibration", "camera", "start", "rig")  # read upper-cased
# Every key is set (empty when not given), so a value exported in the caller's shell never reaches the launcher
UPLOAD_KEYS = ("FILE", "DIR", *(k.upper() for k in UPLOAD_ARGS))


class Refused(BadKey):
    """A path, drive or run the data lake does not take; nothing was called."""


def rig() -> ModuleType:
    """containers/recording/recording_rig.py (stdlib only at import): the jobs' own rules."""
    return repo.load("containers/recording/recording_rig.py")


def check_drive(drive: str) -> str:
    if not rig().DRIVE_ID.fullmatch(drive or "") or len(drive) > 128:
        raise Refused(f"drive: letters, digits, _ and -, not starting with _ or - (got {drive!r})")
    return drive


def pai_av_route() -> str:
    """Why PhysicalAI-AV data never goes up from this computer, and how the GPU stages read it."""
    p = hints.prog()
    return (
        "PhysicalAI-AV data is not uploaded from this computer: what is made from it is confidential and stays in "
        "the account's private buckets and on the desktop (THIRD_PARTY_LICENSES.md). The GPU stages fetch a "
        f"PhysicalAI-AV clip by its ID at the pinned revision: {p} launch nurec --clip-id <uuid>, {p} launch "
        f"transfer --input ncore --clip-id <uuid> or {p} launch autolabel --clip-id <uuid>; {p} data import "
        "physicalai-av --scenes <uuid> brings it into the clip layout from Hugging Face"
    )


def has_recording(folder: str) -> bool:
    """A recording file under the folder, by name only. Links and OS files (._<name>) do not count."""
    seen, os_file = 0, rig().OS_FILES.fullmatch
    for root, dirs, files in os.walk(folder):
        if any(
            f.lower().endswith(RECORDING_EXTS) and not os_file(f) and not os.path.islink(os.path.join(root, f))
            for f in files
        ):
            return True
        seen += len(dirs) + len(files)
        if seen > SCAN_MAX:
            raise Refused(
                f"path: more than {SCAN_MAX} entries and no recording file yet: give the recording's own folder"
            )
    return False


def linked(path: str) -> bool:
    """A symbolic link in any part of an absolute path (realpath reads the links, never a file)."""
    return os.path.realpath(path) != os.path.normpath(path)


def _rule(what: str, value: str, check) -> None:
    try:
        check(value)
    except ValueError:
        raise Refused(f"{what}: {value!r} breaks its rule (stacks/layout.py)") from None


def upload_command(
    path: str,
    source: str | None = None,
    drive: str | None = None,
    vehicle: str | None = None,
    mount: str | None = None,
    calibration: str | None = None,
    camera: str | None = None,
    start: str | None = None,
    rig: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    """(argv, env) of bin/data_upload.py for one video or one recording, checked before any AWS call. No source: the
    launcher's built-in policy."""
    given = {
        "path": path,
        "source": source,
        "drive": drive,
        "vehicle": vehicle,
        "mount": mount,
        "calibration": calibration,
        "camera": camera,
        "start": start,
        "rig": rig,
    }
    for key, x in given.items():
        if x is not None and (not isinstance(x, str) or len(x) > 1024 or _CTRL.search(x)):
            raise Refused(f"{key}: text without control characters, at most 1024 characters")
    v = {k: x or "" for k, x in given.items()}
    if not os.path.isabs(v["path"]):
        raise Refused("path must be an absolute path on this computer, starting with /")
    # the path as given, links not resolved
    if _PAI_AV.search(v["path"]) or v["source"] == "physicalai-av":
        raise Refused(pai_av_route())
    if linked(v["path"]):
        raise Refused(
            "path has a symbolic link in it (the file or folder, or a folder above it): give the path that "
            "the link points to (links are not followed)"
        )
    lay = repo.layout()
    if v["rig"] and (not os.path.isabs(v["rig"]) or linked(v["rig"]) or not os.path.isfile(v["rig"])):
        raise Refused("rig: the recording's rig.yaml, an existing file by its absolute path (links are not followed)")
    for key, check in (
        ("source", lay.source_key),
        ("drive", lay.drive_key),
        ("vehicle", lay.vehicle_key),
        ("mount", lambda x: lay.key_for("mount", mount_id=x)),
        ("calibration", lambda x: lay.key_for("calibration", calibration_id=x)),
    ):
        if v[key]:
            _rule(key, v[key], check)
    env = {**dict.fromkeys(UPLOAD_KEYS, ""), **{k.upper(): v[k] for k in UPLOAD_ARGS}}
    ext = os.path.splitext(v["path"])[1].lower()
    if os.path.isfile(v["path"]) and ext not in RECORDING_EXTS:
        if ext not in VIDEO_EXTS:
            raise Refused(
                "path: a single file must be a video (.mp4, .mov or .m4v) or one .mcap, .db3 or .bag "
                "recording; a recording of several files is its folder"
            )
        if v["mount"] or v["calibration"] or v["rig"]:
            raise Refused("rig, mount and calibration are for a recording: a video drive has no rig")
        if not re.fullmatch(lay._FIELDS["camera"], v["camera"]):
            raise Refused(
                "camera: the video's camera ID (lower-case letters, digits, _ and -); the file becomes <camera>.mp4"
            )
        if v["start"] and not _UTC.fullmatch(v["start"]):
            raise Refused("start: the video's UTC start, YYYY-MM-DDThh:mm:ssZ")
        return [sys.executable, "-I", LAUNCHER], {**env, "FILE": v["path"]}
    if os.path.isfile(v["path"]) or os.path.isdir(v["path"]):
        if os.path.isdir(v["path"]) and not has_recording(v["path"]):
            raise Refused(
                "path: the folder has no .mcap, .db3 or .bag file (a video goes up on its own: give the video file)"
            )
        if v["camera"] or v["start"]:
            raise Refused("camera and start are for a video: a recording's own start is its time base")
        if v["rig"] and (v["mount"] or v["calibration"]):
            raise Refused("rig, or mount and calibration: a recording has its own rig file or the catalogue's")
        if not (v["rig"] or v["vehicle"] or v["mount"]):
            raise Refused(
                "rig: the recording's rig.yaml (docs/design/multi-sensor-ingest.md#rig-file), or vehicle or "
                "mount for the rig that the catalogue's mount renders (data catalog list --type mounts)"
            )
        return [sys.executable, "-I", LAUNCHER], {**env, "DIR": v["path"]}
    raise Refused("path: no such file or folder on this computer")


def clips_prefix(record: dict | None, drive: str) -> str:
    """The folder of a drive's clips: its window folder with a catalogue record, else clips/<drive>/ (a drive copied
    in outside `pai data upload`)."""
    if record is not None:
        return repo.layout().clips_prefix(record["source"], drive)
    return f"clips/{check_drive(drive)}/"


def sync_clips_argv(src_bucket: str, dst_bucket: str, prefix: str, src_region: str, region: str) -> list[str]:
    """aws s3 sync of a drive's clips folder from the data lake into the same keys of the artifacts bucket. Of a
    clips/<drive>/ folder it takes only the JSON that launch cosmos3-caption compares with."""
    if not prefix.startswith("clips/") or not prefix.endswith("/") or ".." in prefix or _CTRL.search(prefix):
        raise Refused(f"prefix: a drive's clips/…/ folder (got {prefix[:80]!r})")
    keep = (
        ["--include", "*.mp4", "--include", "*.json"]
        if "/window=" in prefix
        else [
            "--include",
            "*.mp4",
            "--include",
            "manifest.json",
            "--include",
            "*/manifest.json",
            "--include",
            "captions.json",
            "--include",
            "*/captions.json",
        ]
    )
    return [
        "aws",
        "s3",
        "sync",
        f"s3://{src_bucket}/{prefix}",
        f"s3://{dst_bucket}/{prefix}",
        "--source-region",
        src_region,
        "--region",
        region,
        "--exclude",
        "*",
        *keep,
    ]


# A public dataset's import: stage a local copy, then import its scenes (docs/design/datasets.md D2)
STAGE_LAUNCHER = "bin/data_stage.py"
IMPORT_LAUNCHER = "bin/data_import.py"


def _dataset_source(source: str) -> str:
    """A source ID by its rule (the launcher refuses one without an adapter)."""
    if not isinstance(source, str) or not repo.layout().SOURCE_RE.fullmatch(source):
        raise BadKey(f"{str(source)[:40]!r}: a source ID (lower-case letters, digits and -, 2 to 32)")
    return source


def stage_command(source: str, path: str) -> tuple[list[str], dict[str, str]]:
    """(argv, env) of bin/data_stage.py. The launcher's dry run checks the folder against the adapter's layout."""
    if not os.path.isabs(path) or linked(path):
        raise BadKey("the path must be absolute, without a symbolic link in it (links are not followed)")
    return [sys.executable, "-I", STAGE_LAUNCHER], {"SOURCE": _dataset_source(source), "DIR": path}


def import_command(source: str) -> tuple[list[str], dict[str, str]]:
    """(argv, env) of bin/data_import.py for one source. Its dry run checks the catalogue, the staged origin and
    the deployment."""
    return [sys.executable, "-I", IMPORT_LAUNCHER], {"SOURCE": _dataset_source(source)}

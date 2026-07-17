"""CVAT REST API client for the AV annotation loop."""

import json
import os
import time
import defusedxml.ElementTree as ET  # hardened XML parser (XXE / entity-expansion safe) — ARCC BSC12

import requests

# CVAT credentials: env vars > annotation_config.json > hardcoded defaults.
# On a fresh CDK deploy, install_cvat.sh writes the password (from SSM) into
# ~/.fiftyone/annotation_config.json. The systemd service also gets CVAT_PASSWORD
# as an env var.  Hardcoded defaults exist only for local dev / testing.

def _load_cvat_config() -> dict:
    """Read CVAT config from ~/.fiftyone/annotation_config.json (written by bootstrap)."""
    path = os.path.expanduser("~/.fiftyone/annotation_config.json")
    try:
        with open(path) as f:
            cfg = json.load(f)
        return cfg.get("backends", {}).get("cvat", {})
    except Exception:
        return {}

_CVAT_CFG = _load_cvat_config()

CVAT_URL = os.environ.get("CVAT_URL", _CVAT_CFG.get("url", "http://localhost:8181"))
CVAT_USERNAME = os.environ.get("CVAT_USERNAME", _CVAT_CFG.get("username", "admin"))
CVAT_PASSWORD = os.environ.get("CVAT_PASSWORD", _CVAT_CFG.get("password", ""))

ANNOTATION_CLASSES = [
    "vehicle", "pedestrian", "cyclist", "motorcycle", "truck",
    "bus", "traffic_light", "traffic_sign", "construction_cone", "barrier",
]

CAMERAS = [
    "camera_front_wide_120fov",
    "camera_front_tele_30fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
    "camera_rear_tele_30fov",
]


def server_file_path(clip_id: str, camera: str) -> str:
    return f"s3ncore/{clip_id}/{camera}.mp4"


class CVATClient:
    """Thin wrapper around the CVAT REST API (v2)."""

    def __init__(self, url=None, username=None, password=None):
        self.url = (url or CVAT_URL).rstrip("/")
        self.username = username or CVAT_USERNAME
        self.password = password or CVAT_PASSWORD
        self.session = requests.Session()
        self._authenticate()

    def _authenticate(self):
        resp = self.session.post(
            f"{self.url}/api/auth/login",
            json={"username": self.username, "password": self.password},
        )
        resp.raise_for_status()
        token = resp.json().get("key")
        if token:
            self.session.headers["Authorization"] = f"Token {token}"

    def create_project(self, name: str, labels: list[str]) -> int:
        resp = self.session.post(
            f"{self.url}/api/projects",
            json={
                "name": name,
                "labels": [{"name": lbl} for lbl in labels],
            },
        )
        resp.raise_for_status()
        return resp.json()["id"]

    def create_task(self, project_id: int, name: str, server_file_path: str) -> int:
        # Step 1: create the task shell
        resp = self.session.post(
            f"{self.url}/api/tasks",
            json={
                "name": name,
                "project_id": project_id,
            },
        )
        resp.raise_for_status()
        task_id = resp.json()["id"]

        # Step 2: attach the video from the server share
        resp = self.session.post(
            f"{self.url}/api/tasks/{task_id}/data",
            json={
                "server_files": [server_file_path],
                "image_quality": 70,
                "use_zip_chunks": True,
            },
        )
        resp.raise_for_status()
        return task_id

    def create_3d_task(
        self,
        project_id: int,
        name: str,
        share_dir_path: str,
    ) -> int:
        """Create a CVAT 3D point-cloud task from server share files.

        Args:
            project_id: CVAT project ID.
            name: Task name.
            share_dir_path: Path relative to CVAT share root (e.g. 'cvat-export/batch1/clip_id').

        Returns:
            task_id
        """
        # Step 1: create the 3D task shell
        resp = self.session.post(
            f"{self.url}/api/tasks",
            json={
                "name": name,
                "project_id": project_id,
                "dimension": "3d",
            },
        )
        resp.raise_for_status()
        task_id = resp.json()["id"]

        # Step 2: attach data from server share
        resp = self.session.post(
            f"{self.url}/api/tasks/{task_id}/data",
            json={
                "server_files": [share_dir_path],
                "image_quality": 100,
                "sorting_method": "natural",
            },
        )
        resp.raise_for_status()

        # Step 3: wait for data processing to finish (status=annotation AND size>0)
        deadline = time.time() + 120
        while time.time() < deadline:
            status = self.get_task_status(task_id)
            if status["status"] in ("completed", "annotation") and status["size"] > 0:
                break
            if status["status"] == "failed":
                raise RuntimeError(f"CVAT task {task_id} data processing failed")
            time.sleep(3)

        return task_id

    def upload_cuboids_json(
        self,
        task_id: int,
        cuboid_tracks: dict[str, list[tuple[int, dict]]],
        label_map: dict[str, int],
        source: str = "auto",
        method: str = "PUT",
    ) -> int:
        """Upload 3D cuboid annotations via JSON API (not XML).

        Args:
            task_id: CVAT task ID
            cuboid_tracks: {track_id: [(frame_idx, {x,y,z,l,w,h,rz,class})]}
            label_map: {label_name: label_id} from CVAT project
            source: annotation source tag (e.g. "ncore", "centerpoint_v3")
            method: "PUT" to replace all annotations, "PATCH" to append

        Returns:
            Number of tracks uploaded
        """
        tracks = []
        for track_id, frames in cuboid_tracks.items():
            label_name = frames[0][1]["class"]
            label_id = label_map.get(label_name)
            if not label_id:
                continue
            shapes = []
            for frame_idx, cub in frames:
                # CVAT 3D cuboid: 16-point array [cx,cy,cz, rx,ry,rz, W,H,L, 0,0,0,0,0,0,0]
                points = [
                    cub["x"], cub["y"], cub["z"],
                    0, 0, cub["rz"],
                    cub["l"], cub["w"], cub["h"],
                    0, 0, 0, 0, 0, 0, 0,
                ]
                shapes.append({
                    "type": "cuboid",
                    "occluded": False,
                    "outside": False,
                    "frame": frame_idx,
                    "points": points,
                    "rotation": 0,
                    "attributes": [],
                })
            tracks.append({
                "frame": 0,
                "label_id": label_id,
                "group": 0,
                "source": source,
                "shapes": shapes,
                "attributes": [],
            })

        if not tracks:
            return 0

        payload = {"version": 0, "tags": [], "shapes": [], "tracks": tracks}
        if method.upper() == "PATCH":
            resp = self.session.patch(
                f"{self.url}/api/tasks/{task_id}/annotations",
                params={"action": "create"},
                json=payload,
            )
        else:
            resp = self.session.put(
                f"{self.url}/api/tasks/{task_id}/annotations",
                json=payload,
            )
        resp.raise_for_status()
        return len(tracks)

    def upload_cuboids_shapes(
        self,
        task_id: int,
        cuboid_tracks: dict[str, list[tuple[int, dict]]],
        label_map: dict[str, int],
        source: str = "auto",
    ) -> int:
        """Upload 3D cuboids as per-frame shapes (no interpolation).

        Unlike upload_cuboids_json (which uses tracks), this creates
        independent shapes per frame. Use for model predictions that
        have no temporal tracking — each detection lives on exactly
        one frame with no carry-over to adjacent frames.

        Always PATCHes (appends) — never replaces existing annotations.

        Returns:
            Number of shapes uploaded
        """
        shapes = []
        for track_id, frames in cuboid_tracks.items():
            label_name = frames[0][1]["class"]
            label_id = label_map.get(label_name)
            if not label_id:
                continue
            for frame_idx, cub in frames:
                points = [
                    cub["x"], cub["y"], cub["z"],
                    0, 0, cub["rz"],
                    cub["l"], cub["w"], cub["h"],
                    0, 0, 0, 0, 0, 0, 0,
                ]
                shapes.append({
                    "type": "cuboid",
                    "occluded": False,
                    "frame": frame_idx,
                    "label_id": label_id,
                    "source": source,
                    "points": points,
                    "rotation": 0,
                    "attributes": [],
                })

        if not shapes:
            return 0

        payload = {"version": 0, "tags": [], "shapes": shapes, "tracks": []}
        resp = self.session.patch(
            f"{self.url}/api/tasks/{task_id}/annotations",
            params={"action": "create"},
            json=payload,
        )
        resp.raise_for_status()
        return len(shapes)

    def get_label_map(self, project_id: int) -> dict[str, int]:
        """Get {label_name: label_id} for a CVAT project."""
        resp = self.session.get(
            f"{self.url}/api/labels", params={"project_id": project_id}
        )
        resp.raise_for_status()
        return {l["name"]: l["id"] for l in resp.json().get("results", [])}

    def get_task_status(self, task_id: int) -> dict:
        resp = self.session.get(f"{self.url}/api/tasks/{task_id}")
        resp.raise_for_status()
        data = resp.json()
        return {
            "status": data.get("status"),
            "size": data.get("size", 0),
        }

    def export_annotations(self, task_id: int, fmt: str = "CVAT for video 1.1") -> bytes:
        """Export annotations as XML bytes via CVAT 2.x async export API.

        Flow: POST dataset/export → poll /api/requests/{rq_id} → download zip → extract XML.
        """
        import io
        import zipfile

        # Step 1: Initiate export
        resp = self.session.post(
            f"{self.url}/api/tasks/{task_id}/dataset/export",
            params={"format": fmt},
        )
        if resp.status_code not in (200, 201, 202):
            resp.raise_for_status()

        rq_id = resp.json().get("rq_id", "")
        if not rq_id:
            raise RuntimeError(f"No rq_id returned for task {task_id} export")

        # Step 2: Poll until finished
        deadline = time.time() + 60
        result_url = ""
        while time.time() < deadline:
            poll = self.session.get(f"{self.url}/api/requests/{rq_id}")
            poll.raise_for_status()
            data = poll.json()
            status = data.get("status")
            if status == "finished":
                result_url = data.get("result_url", "")
                break
            if status == "failed":
                raise RuntimeError(f"CVAT export failed for task {task_id}: {data}")
            time.sleep(2)
        else:
            raise TimeoutError(f"Annotation export for task {task_id} timed out after 60s")

        # Step 3: Download the zip
        if not result_url:
            raise RuntimeError(f"No result_url for task {task_id}")
        dl_url = result_url if result_url.startswith("http") else f"{self.url}{result_url}"
        dl = self.session.get(dl_url)
        dl.raise_for_status()

        # Step 4: Extract annotations.xml from the zip
        z = zipfile.ZipFile(io.BytesIO(dl.content))
        xml_names = [n for n in z.namelist() if n.endswith(".xml")]
        if not xml_names:
            raise RuntimeError(f"No XML file in CVAT export for task {task_id}")
        return z.read(xml_names[0])

    def delete_project(self, project_id: int):
        resp = self.session.delete(f"{self.url}/api/projects/{project_id}")
        resp.raise_for_status()


def parse_cvat_xml(xml_bytes: bytes) -> dict:
    """Parse CVAT Video XML into {frame_num: [{"label", "bbox_abs": [x,y,w,h], "track_id", "occluded", "keyframe"}]}.

    Skips boxes with outside="1".
    """
    root = ET.fromstring(xml_bytes)
    frames = {}
    for track in root.iter("track"):
        label = track.get("label", "")
        track_id = int(track.get("id", 0))
        for box in track.iter("box"):
            if box.get("outside") == "1":
                continue
            frame_num = int(box.get("frame", 0))
            xtl = float(box.get("xtl", 0))
            ytl = float(box.get("ytl", 0))
            xbr = float(box.get("xbr", 0))
            ybr = float(box.get("ybr", 0))
            frames.setdefault(frame_num, []).append({
                "label": label,
                "bbox_abs": [xtl, ytl, xbr - xtl, ybr - ytl],
                "track_id": track_id,
                "occluded": box.get("occluded") == "1",
                "keyframe": box.get("keyframe") == "1",
            })
    return frames


def load_annotations_into_sample(sample, parsed: dict) -> int:
    """Load parsed CVAT annotations as frame-level Detections onto a FiftyOne video sample.

    Handles metadata computation, bbox normalization, and saving.
    Returns label count loaded.

    Args:
        sample: FiftyOne Sample (video, from a GroupDataset).
        parsed: output of parse_cvat_xml() — {frame_num: [{label, bbox_abs, track_id, ...}]}.
    """
    import fiftyone as fo

    if not parsed:
        return 0

    # Compute metadata if missing (needed for bbox normalization)
    if not sample.metadata or not sample.metadata.frame_width:
        sample.compute_metadata()

    fw = sample.metadata.frame_width if sample.metadata else None
    fh = sample.metadata.frame_height if sample.metadata else None
    label_count = 0

    for frame_num, boxes in parsed.items():
        fo_frame_num = frame_num + 1  # FiftyOne frames are 1-indexed
        detections = []
        for box in boxes:
            x, y, w, h = box["bbox_abs"]
            if fw and fh:
                rel_box = [x / fw, y / fh, w / fw, h / fh]
            else:
                rel_box = [x, y, w, h]
            det = fo.Detection(
                label=box["label"],
                bounding_box=rel_box,
            )
            det["track_id"] = box["track_id"]
            det["occluded"] = box["occluded"]
            det["keyframe"] = box["keyframe"]
            detections.append(det)
            label_count += 1
        sample.frames[fo_frame_num]["detections"] = fo.Detections(
            detections=detections
        )

    sample.save()
    return label_count

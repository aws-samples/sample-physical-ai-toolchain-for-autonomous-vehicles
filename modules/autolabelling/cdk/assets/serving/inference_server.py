"""
CenterPoint V3 inference server — FastAPI on port 8080.

Endpoints:
  GET  /health        -> {status, model, gpu}
  POST /predict       -> JSON body with points array
  POST /predict/file  -> multipart .npy or .bin point cloud upload
"""
import io
import os
import sys
import tempfile

import numpy as np
import torch
from easydict import EasyDict
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel, Field

# ── Numpy compat shims ───────────────────────────────────────────────────────
if not hasattr(np, "int"): np.int = int
if not hasattr(np, "float"): np.float = float

# Add OpenPCDet to path
sys.path.insert(0, "/opt/openpcdet")

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.models import build_network
from pcdet.utils import common_utils

# ── Config paths ─────────────────────────────────────────────────────────────
MODEL_CFG = "/opt/model/centerpoint_pai_finetune_v3.yaml"
MODEL_CKPT = "/opt/model/centerpoint_v3_epoch20_inference.pth"

# ── Dataset stub (no real dataset needed for inference) ──────────────────────
class DatasetStub:
    class_names = [
        "car", "truck", "construction_vehicle", "bus", "trailer",
        "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
    ]
    point_cloud_range = np.array([-51.2, -51.2, -5.0, 51.2, 51.2, 3.0])
    grid_size = np.array([512, 512, 1])
    voxel_size = np.array([0.2, 0.2, 8.0])
    depth_downsample_factor = None
    point_feature_encoder = EasyDict({"num_point_features": 5})


# ── Model loading ────────────────────────────────────────────────────────────
def load_model():
    cfg_from_yaml_file(MODEL_CFG, cfg)
    dataset = DatasetStub()
    model = build_network(model_cfg=cfg.MODEL, num_class=len(dataset.class_names), dataset=dataset)
    model.cuda().eval()
    ckpt = torch.load(MODEL_CKPT, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    return model


model = load_model()
device_name = torch.cuda.get_device_name(0)

app = FastAPI(title="CenterPoint V3 Inference")


# ── Request/response schemas ────────────────────────────────────────────────
class PredictRequest(BaseModel):
    points: list[list[float]]
    score_threshold: float = Field(default=0.3, ge=0.0, le=1.0)


class Detection(BaseModel):
    class_name: str
    score: float
    box: list[float]


class PredictResponse(BaseModel):
    detections: list[Detection]
    count: int


# ── Inference logic ──────────────────────────────────────────────────────────
def run_inference(points: np.ndarray, score_threshold: float) -> PredictResponse:
    if points.ndim != 2 or points.shape[1] < 4:
        raise ValueError(f"Expected Nx4+ point cloud, got shape {points.shape}")
    # Pad to 5 columns (x, y, z, intensity, timestamp) if needed
    if points.shape[1] == 4:
        points = np.hstack([points, np.zeros((len(points), 1), dtype=np.float32)])
    points = points[:, :5].astype(np.float32)

    # OpenPCDet expects batch_idx as column 0: [batch_idx, x, y, z, intensity, timestamp]
    batch_points = np.hstack([np.zeros((len(points), 1), dtype=np.float32), points])

    input_dict = {
        "points": torch.from_numpy(batch_points).cuda(),
        "batch_size": 1,
        "frame_id": np.array(["inference"]),
    }

    with torch.no_grad():
        pred_dicts, _ = model(input_dict)

    pred = pred_dicts[0]
    scores = pred["pred_scores"].cpu().numpy()
    boxes = pred["pred_boxes"].cpu().numpy()
    labels = pred["pred_labels"].cpu().numpy()

    detections = []
    for i in range(len(scores)):
        if scores[i] >= score_threshold:
            detections.append(Detection(
                class_name=DatasetStub.class_names[int(labels[i]) - 1],
                score=round(float(scores[i]), 4),
                box=boxes[i].tolist(),
            ))

    return PredictResponse(detections=detections, count=len(detections))


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model": "centerpoint_v3", "gpu": device_name}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    points = np.array(req.points, dtype=np.float32)
    return run_inference(points, req.score_threshold)


@app.post("/predict/file", response_model=PredictResponse)
async def predict_file(
    file: UploadFile = File(...),
    score_threshold: float = 0.3,
):
    content = await file.read()
    filename = file.filename or ""

    if filename.endswith(".npy"):
        points = np.load(io.BytesIO(content))
    elif filename.endswith(".bin"):
        points = np.frombuffer(content, dtype=np.float32)
        # Reshape: assume 4 or 5 features per point
        cols = 5 if len(points) % 5 == 0 else 4
        points = points.reshape(-1, cols)
    else:
        raise ValueError(f"Unsupported file type: {filename}. Use .npy or .bin")

    return run_inference(points, score_threshold)


if __name__ == "__main__":
    import uvicorn
    # Behind ALB/SG — must accept non-loopback traffic; ingress restricted by Security Group
    bind_host = os.environ.get("IDP_BIND_HOST", "0.0.0.0")
    uvicorn.run(app, host=bind_host, port=8080)

#!/usr/bin/env python3
"""
Phase 2 Deployment Test: Fine-tuned CenterPoint on original 5 S3 clips.
Direct comparison with Phase 1 baseline (3.6% mAP@0.5).
"""
import sys, os
import numpy as np
if not hasattr(np, 'int'): np.int = int
if not hasattr(np, 'float'): np.float = float

sys.path.insert(0, '/data/openpcdet')
os.chdir('/data/openpcdet/tools')

import torch
import time
import json
import logging
from pathlib import Path
from scipy.spatial.transform import Rotation
sys.path.insert(0, "/data/src")
from ncore_to_openpcdet import NCoreLiDARConverter
from ncore_gt_converter import NCoreCuboidConverter

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger(__name__)

FINETUNE_CFG = '/data/configs/centerpoint_pai_finetune.yaml'
FINETUNE_CKPT = '/data/openpcdet/output/data/configs/centerpoint_pai_finetune/pai_finetune_v3/ckpt/checkpoint_epoch_30.pth'
NCORE_DIR = Path('/data/ncore-v4')
RESULTS_DIR = Path('/data/results/phase2')

CLIP_IDS = [
    'pai_0f5ecc6b-45ff-5b34-b15a-5c2a60ae40e6',
    'pai_198f726f-0f5b-5f4a-8eca-a8039d58dec7',
    'pai_323ae648-2837-5e76-9c4a-4df46211e4cc',
    'pai_55862f60-b3e1-5c0b-aad3-b60566810a44',
    'pai_6843addb-b6ef-5f61-8677-ec2b7df6f1f5',
]

# NuScenes class index -> benchmark class: 0=Vehicle, 1=Pedestrian, 2=Cyclist, -1=skip
NUSCENES_TO_BENCH = {
    0: 0,   # car -> Vehicle
    1: 0,   # truck -> Vehicle
    2: 0,   # construction_vehicle -> Vehicle
    3: 0,   # bus -> Vehicle
    4: 0,   # trailer -> Vehicle
    5: -1,  # barrier -> skip
    6: 2,   # motorcycle -> Cyclist
    7: 2,   # bicycle -> Cyclist
    8: 1,   # pedestrian -> Pedestrian
    9: -1,  # traffic_cone -> skip
}

# NCore class -> benchmark class
NCORE_TO_BENCH = {
    'automobile': 0, 'car': 0, 'other_vehicle': 0, 'bus': 0,
    'heavy_truck': 0, 'truck': 0, 'trailer': 0, 'train_or_tram_car': 0,
    'person': 1, 'pedestrian': 1,
    'rider': 2, 'motorcycle': 2, 'bicycle': 2,
}

def iou_3d(boxes_a, boxes_b):
    """Compute 3D IoU between [M,7] and [N,7] boxes (axis-aligned approx)."""
    M, N = len(boxes_a), len(boxes_b)
    if M == 0 or N == 0:
        return np.zeros((M, N))
    
    iou = np.zeros((M, N))
    for i in range(M):
        xa, ya, za, dxa, dya, dza = boxes_a[i, :6]
        for j in range(N):
            xb, yb, zb, dxb, dyb, dzb = boxes_b[j, :6]
            
            x_overlap = max(0, min(xa+dxa/2, xb+dxb/2) - max(xa-dxa/2, xb-dxb/2))
            y_overlap = max(0, min(ya+dya/2, yb+dyb/2) - max(ya-dya/2, yb-dyb/2))
            z_overlap = max(0, min(za+dza/2, zb+dzb/2) - max(za-dza/2, zb-dzb/2))
            
            intersection = x_overlap * y_overlap * z_overlap
            vol_a = dxa * dya * dza
            vol_b = dxb * dyb * dzb
            union = vol_a + vol_b - intersection
            
            iou[i, j] = intersection / max(union, 1e-8)
    return iou

def compute_ap(pred_boxes_list, pred_scores_list, gt_boxes_list, iou_thresh):
    """Compute AP for one class across all frames."""
    # Flatten predictions with frame indices
    all_scores = []
    all_tp = []
    total_gt = sum(len(g) for g in gt_boxes_list)
    
    if total_gt == 0:
        return 0.0
    
    for frame_idx, (preds, scores, gts) in enumerate(zip(pred_boxes_list, pred_scores_list, gt_boxes_list)):
        if len(preds) == 0:
            continue
        if len(gts) == 0:
            all_scores.extend(scores.tolist())
            all_tp.extend([False] * len(scores))
            continue
        
        ious = iou_3d(preds, gts)
        matched_gt = set()
        
        sorted_idx = np.argsort(-scores)
        for idx in sorted_idx:
            all_scores.append(float(scores[idx]))
            best_gt = np.argmax(ious[idx])
            if ious[idx, best_gt] >= iou_thresh and best_gt not in matched_gt:
                all_tp.append(True)
                matched_gt.add(best_gt)
            else:
                all_tp.append(False)
    
    if not all_scores:
        return 0.0
    
    # Sort by score descending
    sorted_idx = np.argsort(-np.array(all_scores))
    tp = np.array(all_tp)[sorted_idx].astype(float)
    
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(1 - tp)
    precision = cum_tp / (cum_tp + cum_fp)
    recall = cum_tp / total_gt
    
    # 11-point interpolation
    ap = 0.0
    for r_thresh in np.arange(0, 1.1, 0.1):
        prec_at_recall = precision[recall >= r_thresh]
        if len(prec_at_recall) > 0:
            ap += np.max(prec_at_recall) / 11.0
    return ap


def load_model():
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.models import build_network
    from pcdet.datasets import build_dataloader
    from pcdet.utils import common_utils

    cfg_from_yaml_file(FINETUNE_CFG, cfg)
    logger = common_utils.create_logger()
    
    test_set, _, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
        batch_size=1, dist=False, workers=4, logger=logger, training=False
    )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
    model.load_params_from_file(filename=FINETUNE_CKPT, to_cpu=False, logger=log)
    model.cuda()
    model.eval()
    log.info(f'Model loaded: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params')
    return model, cfg, test_set


def infer_frame(model, dataset, points):
    from pcdet.models import load_data_to_gpu
    from pcdet.datasets import DatasetTemplate
    
    input_dict = {'points': points, 'frame_id': 0}
    data_dict = dataset.prepare_data(data_dict=input_dict)
    data_dict = DatasetTemplate.collate_batch([data_dict])
    load_data_to_gpu(data_dict)
    
    with torch.no_grad():
        t0 = time.time()
        pred_dicts, _ = model(data_dict)
        torch.cuda.synchronize()
        latency = (time.time() - t0) * 1000
    
    pred = pred_dicts[0]
    return (
        pred['pred_boxes'].cpu().numpy(),
        pred['pred_scores'].cpu().numpy(),
        pred['pred_labels'].cpu().numpy() - 1,  # 1-indexed -> 0-indexed
        latency,
    )


def load_ncore_gt(clip_dir):
    """Load NCore GT cuboids and LiDAR using Phase 1 converters."""
    json_path = list(clip_dir.glob('*.json'))[0]
    
    lidar_conv = NCoreLiDARConverter(json_path)
    cuboid_conv = NCoreCuboidConverter(json_path)
    
    sensor_id = 'lidar_top_360fov'
    
    frames_gt = []
    frames_points = []
    
    for frame_idx, points, ts_start, ts_end in lidar_conv.iter_frames(sensor_id):
        # Get GT using existing converter
        gt = cuboid_conv.get_frame_gt(ts_start, ts_end)
        gt_boxes = gt['boxes_lidar']  # [M, 7]
        gt_names = gt['names']        # [M] str
        
        # Map class names to benchmark taxonomy
        boxes = []
        labels = []
        for i, name in enumerate(gt_names):
            # Map Waymo names back to benchmark (Vehicle=car/truck, Pedestrian=pedestrian, Cyclist=cyclist)
            if name in ('Car', 'Truck', 'Bus', 'Vehicle'):
                bench_cls = 0  # Vehicle
            elif name == 'Pedestrian':
                bench_cls = 1
            elif name == 'Cyclist':
                bench_cls = 2
            else:
                continue
            boxes.append(gt_boxes[i])
            labels.append(bench_cls)
        
        frames_gt.append({
            'boxes': np.array(boxes).reshape(-1, 7) if boxes else np.zeros((0, 7)),
            'labels': np.array(labels, dtype=int) if labels else np.array([], dtype=int),
        })
        
        # Add timestamp column to points
        timestamps = np.zeros((points.shape[0], 1), dtype=np.float32)
        points_5 = np.hstack([points, timestamps]).astype(np.float32)
        frames_points.append(points_5)
    
    return frames_gt, frames_points


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    log.info('=== Phase 2 Deployment Test ===')
    model, cfg, dataset = load_model()
    
    all_preds = []  # list of lists per class per frame
    all_gts = []
    all_latencies = []
    CLASS_NAMES = ['Vehicle', 'Pedestrian', 'Cyclist']
    
    for clip_id in CLIP_IDS:
        clip_dir = NCORE_DIR / clip_id
        short_id = clip_id.split('_')[1][:8]
        log.info(f'\n--- Clip: {short_id} ---')
        
        gt_frames, frames_points = load_ncore_gt(clip_dir)
        n_frames = len(frames_points)
        
        for frame_idx in range(n_frames):
            points = frames_points[frame_idx]
            
            boxes, scores, labels, latency = infer_frame(model, dataset, points)
            all_latencies.append(latency)
            
            # Map NuScenes labels to benchmark taxonomy
            bench_labels = np.array([NUSCENES_TO_BENCH.get(int(l), -1) for l in labels])
            valid = bench_labels >= 0
            
            all_preds.append({
                'boxes': boxes[valid], 'scores': scores[valid], 'labels': bench_labels[valid],
            })
            all_gts.append(gt_frames[frame_idx])
            
            if frame_idx % 50 == 0:
                n_valid = valid.sum()
                n_gt = len(gt_frames[frame_idx]['labels'])
                log.info(f'  Frame {frame_idx}/{n_frames}: {n_valid} preds, {n_gt} GTs, {latency:.1f}ms')
    
    # Compute mAP
    log.info(f'\n=== Results ({len(all_preds)} frames) ===')
    results = {'latency': {}, 'per_iou': {}}
    
    for iou_thresh in [0.3, 0.5, 0.7]:
        per_class = {}
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            pred_boxes_list = []
            pred_scores_list = []
            gt_boxes_list = []
            
            for pred, gt in zip(all_preds, all_gts):
                pm = pred['labels'] == cls_idx
                gm = gt['labels'] == cls_idx
                pred_boxes_list.append(pred['boxes'][pm] if pm.any() else np.zeros((0,7)))
                pred_scores_list.append(pred['scores'][pm] if pm.any() else np.array([]))
                gt_boxes_list.append(gt['boxes'][gm] if gm.any() else np.zeros((0,7)))
            
            n_gt = sum(len(g) for g in gt_boxes_list)
            n_pred = sum(len(p) for p in pred_boxes_list)
            
            if n_gt == 0:
                per_class[cls_name] = 0.0
                log.info(f'  {cls_name} AP@{iou_thresh}: N/A (no GT)')
                continue
            
            ap = compute_ap(pred_boxes_list, pred_scores_list, gt_boxes_list, iou_thresh)
            per_class[cls_name] = float(ap)
            log.info(f'  {cls_name} AP@{iou_thresh}: {ap:.4f} ({n_pred} preds, {n_gt} GTs)')
        
        mean_ap = np.mean(list(per_class.values()))
        log.info(f'  mAP@{iou_thresh}: {mean_ap:.4f}')
        results['per_iou'][str(iou_thresh)] = {'per_class': per_class, 'mAP': float(mean_ap)}
    
    lats = np.array(all_latencies)
    results['latency'] = {
        'mean_ms': float(lats.mean()), 'median_ms': float(np.median(lats)),
        'min_ms': float(lats.min()), 'max_ms': float(lats.max()),
        'p95_ms': float(np.percentile(lats, 95)),
    }
    log.info(f'\nLatency: mean={lats.mean():.1f}ms, p95={np.percentile(lats, 95):.1f}ms')
    
    with open(RESULTS_DIR / 'deployment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    log.info(f'Saved to {RESULTS_DIR}/deployment_results.json')

if __name__ == '__main__':
    main()

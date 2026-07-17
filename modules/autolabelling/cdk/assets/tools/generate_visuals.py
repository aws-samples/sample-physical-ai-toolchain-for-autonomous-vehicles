#!/usr/bin/env python3
"""
Generate BEV visual comparisons: GT (green) vs Fine-Tuned Predictions (red).
Samples N frames per clip, outputs PNG images.
"""
import sys, os
import numpy as np
if not hasattr(np, 'int'): np.int = int
if not hasattr(np, 'float'): np.float = float

sys.path.insert(0, '/data/openpcdet')
sys.path.insert(0, '/data/src')
os.chdir('/data/openpcdet/tools')

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger(__name__)

from ncore_to_openpcdet import NCoreLiDARConverter
from ncore_gt_converter import NCoreCuboidConverter

FINETUNE_CFG = '/data/configs/centerpoint_pai_finetune.yaml'
FINETUNE_CKPT = '/data/openpcdet/output/data/configs/centerpoint_pai_finetune/pai_finetune_v3/ckpt/checkpoint_epoch_30.pth'
NCORE_DIR = Path('/data/ncore-v4')
OUT_DIR = Path('/data/results/phase2/visuals')

CLIP_IDS = [
    'pai_0f5ecc6b-45ff-5b34-b15a-5c2a60ae40e6',
    'pai_198f726f-0f5b-5f4a-8eca-a8039d58dec7',
    'pai_323ae648-2837-5e76-9c4a-4df46211e4cc',
    'pai_55862f60-b3e1-5c0b-aad3-b60566810a44',
    'pai_6843addb-b6ef-5f61-8677-ec2b7df6f1f5',
]

NUSCENES_TO_BENCH = {
    0: ('Vehicle', '#ff4444'),
    1: ('Vehicle', '#ff4444'),
    2: ('Vehicle', '#ff4444'),
    3: ('Vehicle', '#ff4444'),
    4: ('Vehicle', '#ff4444'),
    5: (None, None),
    6: ('Cyclist', '#ff44ff'),
    7: ('Cyclist', '#ff44ff'),
    8: ('Pedestrian', '#ffaa00'),
    9: (None, None),
}

NCORE_TO_BENCH = {
    'automobile': 'Vehicle', 'car': 'Vehicle', 'other_vehicle': 'Vehicle',
    'bus': 'Vehicle', 'heavy_truck': 'Vehicle', 'truck': 'Vehicle',
    'trailer': 'Vehicle', 'train_or_tram_car': 'Vehicle',
    'person': 'Pedestrian', 'pedestrian': 'Pedestrian',
    'rider': 'Cyclist', 'motorcycle': 'Cyclist', 'bicycle': 'Cyclist',
}

GT_COLORS = {'Vehicle': '#00cc44', 'Pedestrian': '#00aaff', 'Cyclist': '#44ff44'}
PRED_COLORS = {'Vehicle': '#ff4444', 'Pedestrian': '#ffaa00', 'Cyclist': '#ff44ff'}

# BEV range
BEV_RANGE = 80  # meters from center


def draw_rotated_box(ax, cx, cy, dx, dy, heading, color, linewidth=1.5, linestyle='-', alpha=0.8):
    """Draw a rotated rectangle on the BEV plot."""
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    
    # Half dimensions
    hdx, hdy = dx / 2, dy / 2
    
    # Corner offsets (before rotation)
    corners = np.array([
        [-hdx, -hdy],
        [ hdx, -hdy],
        [ hdx,  hdy],
        [-hdx,  hdy],
        [-hdx, -hdy],  # close the box
    ])
    
    # Rotate
    rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    rotated = corners @ rot.T
    
    # Translate
    xs = rotated[:, 0] + cx
    ys = rotated[:, 1] + cy
    
    ax.plot(xs, ys, color=color, linewidth=linewidth, linestyle=linestyle, alpha=alpha)
    
    # Draw heading arrow
    arrow_len = max(dx, dy) * 0.4
    ax.arrow(cx, cy, arrow_len * cos_h, arrow_len * sin_h,
             head_width=0.3, head_length=0.2, fc=color, ec=color, alpha=alpha * 0.7)


def plot_bev_frame(points, gt_boxes, gt_names, pred_boxes, pred_scores, pred_labels,
                   title, out_path, score_thresh=0.3):
    """Generate a single BEV comparison image."""
    fig, axes = plt.subplots(1, 2, figsize=(24, 12), facecolor='#1a1a2e')
    
    for ax_idx, (ax, show_what) in enumerate(zip(axes, ['GT Only', 'GT + Predictions'])):
        ax.set_facecolor('#0d0d1a')
        
        # Plot point cloud (subsample for speed)
        mask = (np.abs(points[:, 0]) < BEV_RANGE) & (np.abs(points[:, 1]) < BEV_RANGE)
        pts = points[mask]
        if len(pts) > 50000:
            idx = np.random.choice(len(pts), 50000, replace=False)
            pts = pts[idx]
        
        # Color by intensity
        intensity = pts[:, 3] if pts.shape[1] > 3 else np.ones(len(pts))
        intensity = np.clip(intensity / max(intensity.max(), 1e-6), 0.1, 1.0)
        
        ax.scatter(pts[:, 0], pts[:, 1], s=0.3, c=intensity, cmap='gray', alpha=0.5, rasterized=True)
        
        # Draw GT boxes (green-ish)
        for i in range(len(gt_boxes)):
            name = gt_names[i] if i < len(gt_names) else 'Vehicle'
            color = GT_COLORS.get(name, '#00cc44')
            draw_rotated_box(ax, gt_boxes[i, 0], gt_boxes[i, 1],
                           gt_boxes[i, 3], gt_boxes[i, 4], gt_boxes[i, 6],
                           color=color, linewidth=2, linestyle='-')
        
        # Draw predictions (red-ish) — only on right panel
        if show_what == 'GT + Predictions':
            for i in range(len(pred_boxes)):
                if pred_scores[i] < score_thresh:
                    continue
                label = int(pred_labels[i])
                info = NUSCENES_TO_BENCH.get(label, (None, None))
                cls_name = info[0]
                if cls_name is None:
                    continue
                color = PRED_COLORS.get(cls_name, '#ff4444')
                draw_rotated_box(ax, pred_boxes[i, 0], pred_boxes[i, 1],
                               pred_boxes[i, 3], pred_boxes[i, 4], pred_boxes[i, 6],
                               color=color, linewidth=1.5, linestyle='--', alpha=0.9)
                
                # Score label
                ax.text(pred_boxes[i, 0] + 1, pred_boxes[i, 1] + 1,
                       f'{pred_scores[i]:.2f}', color=color, fontsize=6, alpha=0.7)
        
        ax.set_xlim(-BEV_RANGE, BEV_RANGE)
        ax.set_ylim(-BEV_RANGE, BEV_RANGE)
        ax.set_aspect('equal')
        ax.set_xlabel('X (m)', color='white', fontsize=10)
        ax.set_ylabel('Y (m)', color='white', fontsize=10)
        ax.tick_params(colors='white', labelsize=8)
        ax.set_title(show_what, color='white', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.1, color='white')
        
        # Ego vehicle marker
        ax.plot(0, 0, marker='^', color='cyan', markersize=10, zorder=10)
    
    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='none', edgecolor='#00cc44', linewidth=2, label='GT Vehicle'),
        mpatches.Patch(facecolor='none', edgecolor='#00aaff', linewidth=2, label='GT Pedestrian'),
        mpatches.Patch(facecolor='none', edgecolor='#44ff44', linewidth=2, label='GT Cyclist'),
        mpatches.Patch(facecolor='none', edgecolor='#ff4444', linewidth=2, linestyle='--', label='Pred Vehicle'),
        mpatches.Patch(facecolor='none', edgecolor='#ffaa00', linewidth=2, linestyle='--', label='Pred Pedestrian'),
        mpatches.Patch(facecolor='none', edgecolor='#ff44ff', linewidth=2, linestyle='--', label='Pred Cyclist'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=6,
              facecolor='#1a1a2e', edgecolor='white', labelcolor='white', fontsize=10)
    
    fig.suptitle(title, color='white', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info(f'  Saved: {out_path}')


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
    return model, cfg, test_set


def infer_frame(model, dataset, points):
    from pcdet.models import load_data_to_gpu
    from pcdet.datasets import DatasetTemplate
    import time
    
    input_dict = {'points': points, 'frame_id': 0}
    data_dict = dataset.prepare_data(data_dict=input_dict)
    data_dict = DatasetTemplate.collate_batch([data_dict])
    load_data_to_gpu(data_dict)
    
    with torch.no_grad():
        pred_dicts, _ = model(data_dict)
        torch.cuda.synchronize()
    
    pred = pred_dicts[0]
    return (
        pred['pred_boxes'].cpu().numpy(),
        pred['pred_scores'].cpu().numpy(),
        pred['pred_labels'].cpu().numpy() - 1,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_PER_CLIP = 4  # sample 4 frames per clip = 20 images total
    
    log.info('=== Generating Visual Comparisons ===')
    model, cfg, dataset = load_model()
    
    for clip_id in CLIP_IDS:
        clip_dir = NCORE_DIR / clip_id
        short_id = clip_id.split('_')[1][:8]
        log.info(f'\n--- Clip: {short_id} ---')
        
        json_path = list(clip_dir.glob('*.json'))[0]
        lidar_conv = NCoreLiDARConverter(json_path)
        cuboid_conv = NCoreCuboidConverter(json_path)
        
        sensor_id = 'lidar_top_360fov'
        n_frames = lidar_conv.frames_count(sensor_id)
        
        # Sample frames evenly
        sample_indices = np.linspace(10, n_frames - 10, FRAMES_PER_CLIP, dtype=int)
        
        all_frames = list(lidar_conv.iter_frames(sensor_id))
        
        for frame_idx, points, ts_start, ts_end in all_frames:
            if frame_idx not in sample_indices:
                continue
            
            # GT
            gt = cuboid_conv.get_frame_gt(ts_start, ts_end)
            gt_boxes = gt['boxes_lidar']
            gt_names = list(gt['names'])
            
            # Remap Waymo names to benchmark
            bench_names = []
            for n in gt_names:
                if n in ('Car', 'Truck', 'Bus', 'Vehicle'):
                    bench_names.append('Vehicle')
                elif n == 'Pedestrian':
                    bench_names.append('Pedestrian')
                elif n == 'Cyclist':
                    bench_names.append('Cyclist')
                else:
                    bench_names.append('Vehicle')
            
            # Prepare points with timestamp
            timestamps = np.zeros((points.shape[0], 1), dtype=np.float32)
            points_5 = np.hstack([points, timestamps]).astype(np.float32)
            
            # Inference
            pred_boxes, pred_scores, pred_labels = infer_frame(model, dataset, points_5)
            
            title = f'Clip {short_id} — Frame {frame_idx}/{n_frames}  |  {len(gt_boxes)} GT, {(pred_scores > 0.3).sum()} Preds (score>0.3)'
            out_path = OUT_DIR / f'{short_id}_frame{frame_idx:04d}.png'
            
            plot_bev_frame(points_5, gt_boxes, bench_names,
                          pred_boxes, pred_scores, pred_labels,
                          title, out_path, score_thresh=0.3)
    
    n_imgs = len(list(OUT_DIR.glob("*.png")))
    log.info("Done! %d images in %s" % (n_imgs, OUT_DIR))

if __name__ == '__main__':
    main()

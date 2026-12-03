"""Robustness benchmark + error analysis for any detector callable: frames -> list of (N,5) arrays."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .core.metrics import average_precision, iou_matrix, recall_at_conf
from .corruptions import NAMES, corrupt_batch


def corruption_matrix(detect, frames, boxes, severities=(0.33, 0.66, 1.0), names=NAMES) -> dict:
    base = average_precision(detect(frames), boxes, 0.5)
    rows = {"clean": {"1.0": round(base, 3)}}
    for n in names:
        rows[n] = {str(s): round(average_precision(detect(corrupt_batch(frames, n, s)), boxes, 0.5), 3) for s in severities}
    worst = min(((n, min(v.values())) for n, v in rows.items() if n != "clean"), key=lambda t: t[1])
    return {"mAP50": rows, "clean": round(base, 3), "worst_corruption": worst[0], "worst_mAP50": worst[1]}


def failure_buckets(preds, boxes, conf=0.4, iou_thr=0.5) -> dict:
    """Recall by object size and by occlusion (overlap with another GT box), plus FP count. Explains *why* misses happen."""
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    stats = {"small": [0, 0], "medium": [0, 0], "large": [0, 0], "occluded": [0, 0], "isolated": [0, 0]}
    fps = 0
    for p, g in zip(preds, boxes):
        p = np.asarray(p).reshape(-1, 5); p = p[p[:, 4] >= conf]; g = np.asarray(g).reshape(-1, 4)
        ious = iou_matrix(g, p[:, :4]) if len(g) and len(p) else np.zeros((len(g), len(p)))
        gg = iou_matrix(g, g) - np.eye(len(g)) if len(g) else np.zeros((0, 0))
        for k, b in enumerate(g):
            a = area(b); size = "small" if a < 200 else "medium" if a < 450 else "large"
            occ = "occluded" if len(g) > 1 and gg[k].max() > 0.05 else "isolated"
            hit = len(p) > 0 and ious[k].max() >= iou_thr
            for key in (size, occ):
                stats[key][1] += 1; stats[key][0] += int(hit)
        matched = (ious.max(0) >= iou_thr) if ious.size else np.zeros(len(p), bool)
        fps += int((~matched).sum()) if len(p) else 0
    out = {k: {"recall": round(v[0] / max(v[1], 1), 3), "n": v[1]} for k, v in stats.items()}
    out["false_positives"] = fps
    return out


def worst_frames(preds, boxes, k=6, conf=0.4):
    """Indices of frames with most errors (FN + FP), for visual review."""
    score = []
    for i, (p, g) in enumerate(zip(preds, boxes)):
        p = np.asarray(p).reshape(-1, 5); p = p[p[:, 4] >= conf]; g = np.asarray(g).reshape(-1, 4)
        iou = iou_matrix(g, p[:, :4]) if len(g) and len(p) else np.zeros((len(g), len(p)))
        fn = int((iou.max(1) < 0.5).sum()) if len(g) and len(p) else len(g)
        fp = int((iou.max(0) < 0.5).sum()) if len(g) and len(p) else len(p)
        score.append((fn + fp, i))
    return [i for s, i in sorted(score, reverse=True)[:k] if s > 0]


def save_montage(frames, preds, boxes, idx, path, conf=0.4, scale=2):
    tiles = []
    for i in idx:
        im = cv2.resize(frames[i].copy(), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        for b in np.asarray(boxes[i]).reshape(-1, 4): cv2.rectangle(im, tuple((b[:2] * scale).astype(int)), tuple((b[2:] * scale).astype(int)), (0, 255, 0), 1)
        for b in np.asarray(preds[i]).reshape(-1, 5):
            if b[4] >= conf: cv2.rectangle(im, tuple((b[:2] * scale).astype(int)), tuple((b[2:4] * scale).astype(int)), (0, 0, 255), 1)
        tiles.append(im)
    if tiles:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        cols = min(3, len(tiles)); rows = [np.hstack(tiles[r:r + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[r:r + cols]))) for r in range(0, len(tiles), cols)]
        cv2.imwrite(str(path), np.vstack(rows))

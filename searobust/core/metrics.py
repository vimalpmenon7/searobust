"""Detection metrics (VOC all-point AP) implemented from scratch and unit-tested."""
from __future__ import annotations

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, np.float32).reshape(-1, 4), np.asarray(b, np.float32).reshape(-1, 4)
    tl = np.maximum(a[:, None, :2], b[None, :, :2]); br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]).clip(0) * (x[:, 3] - x[:, 1]).clip(0)
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def average_precision(preds: list[np.ndarray], gts: list[np.ndarray], iou_thr: float = 0.5) -> float:
    """preds[i]: (N,5) x1,y1,x2,y2,score for image i; gts[i]: (M,4). Greedy match by score, all-point AP."""
    records, n_gt = [], sum(len(g) for g in gts)
    if n_gt == 0:
        return 0.0
    for p, g in zip(preds, gts):
        p = np.asarray(p, np.float32).reshape(-1, 5)
        order = np.argsort(-p[:, 4]); p = p[order]
        taken = np.zeros(len(g), bool)
        ious = iou_matrix(p[:, :4], g) if len(g) and len(p) else np.zeros((len(p), len(g)))
        for i in range(len(p)):
            hit = False
            if len(g):
                j = int(np.argmax(np.where(taken, -1, ious[i])))
                if ious[i, j] >= iou_thr and not taken[j]:
                    taken[j] = hit = True
            records.append((p[i, 4], hit))
    if not records:
        return 0.0
    records.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in records]); fp = np.cumsum([not r[1] for r in records])
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1e-9)
    mrec, mpre = np.concatenate([[0], rec, [1]]), np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def map_range(preds, gts, thrs=tuple(np.arange(0.5, 0.96, 0.05))) -> dict:
    aps = [average_precision(preds, gts, t) for t in thrs]
    return {"mAP50": round(aps[0], 4), "mAP50_95": round(float(np.mean(aps)), 4)}


def recall_at_conf(preds, gts, conf: float = 0.4, iou_thr: float = 0.5) -> tuple[float, float]:
    """(recall, precision) at a fixed confidence threshold."""
    tp = fp = fn = 0
    for p, g in zip(preds, gts):
        p = np.asarray(p, np.float32).reshape(-1, 5); p = p[p[:, 4] >= conf]
        ious = iou_matrix(p[:, :4], g) if len(p) and len(g) else np.zeros((len(p), len(g)))
        used = set()
        for i in np.argsort(-p[:, 4]) if len(p) else []:
            j = int(np.argmax(ious[i])) if len(g) else -1
            if j >= 0 and ious[i, j] >= iou_thr and j not in used:
                used.add(j); tp += 1
            else:
                fp += 1
        fn += len(g) - len(used)
    return tp / max(tp + fn, 1), tp / max(tp + fp, 1)

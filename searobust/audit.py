"""Dataset audit: catch the mistakes that make results look better than they are.

* near-duplicate leakage between splits via perceptual dHash (+ Hamming distance);
* label sanity (degenerate / out-of-bounds / duplicate boxes, objects-per-image distribution).
"""
from __future__ import annotations

import cv2
import numpy as np


def dhash(img: np.ndarray, hash_size: int = 8) -> int:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = cv2.resize(g, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def near_duplicates(train: np.ndarray, test: np.ndarray, max_dist: int = 4) -> dict:
    """Fraction of test images that have a near-duplicate in train. Cross-split duplicates inflate test scores."""
    th = [dhash(x) for x in train]
    dup = 0; worst = []
    for i, x in enumerate(test):
        h = dhash(x); d = min(hamming(h, t) for t in th)
        if d <= max_dist:
            dup += 1; worst.append((i, d))
    return {"test_images": len(test), "with_near_duplicate_in_train": dup, "leak_rate": round(dup / max(len(test), 1), 3),
            "examples": worst[:5]}


def label_audit(boxes: list[np.ndarray], size: int = 128) -> dict:
    issues = {"degenerate": 0, "out_of_bounds": 0, "duplicate_boxes": 0, "empty_images": 0}
    counts = []
    for b in boxes:
        b = np.asarray(b).reshape(-1, 4); counts.append(len(b))
        if not len(b):
            issues["empty_images"] += 1; continue
        issues["degenerate"] += int(((b[:, 2] - b[:, 0] < 2) | (b[:, 3] - b[:, 1] < 2)).sum())
        issues["out_of_bounds"] += int(((b < -1) | (b > size)).any(1).sum())
        issues["duplicate_boxes"] += len(b) - len({tuple(np.round(r, 0)) for r in b})
    return {**issues, "objects_per_image_mean": round(float(np.mean(counts)), 2), "objects_per_image_max": int(max(counts))}

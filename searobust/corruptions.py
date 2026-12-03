from __future__ import annotations

import cv2
import numpy as np

from .core.sim import apply_condition

NAMES = ("fog", "dusk", "glare", "noise", "blur", "jpeg", "low_res")


def corrupt(img: np.ndarray, name: str, severity: float, rng: np.random.Generator) -> np.ndarray:
    """severity in (0, 1]."""
    if name in ("fog", "dusk", "glare", "noise", "blur"):
        return apply_condition(img, name, rng, severity)
    if name == "jpeg":
        q = int(95 - 85 * severity)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if name == "low_res":
        s = max(0.25, 1 - 0.6 * severity); h, w = img.shape[:2]
        small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    raise ValueError(f"unknown corruption {name}")


def corrupt_batch(frames: np.ndarray, name: str, severity: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([corrupt(f, name, severity, rng) for f in frames])

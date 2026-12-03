"""Procedural maritime video simulator (no external data needed).

Vessels have persistent identities (hull/stripe/cabin colours), move with noisy constant velocity, occlude each
other and are rendered over a procedural sea. `apply_condition` adds weather/lighting domain shifts. Ground-truth
boxes and track ids come for free, which lets every metric below be computed exactly. It is a stand-in for real
footage (e.g. Singapore Maritime); swap `make_sequence` for a real loader to use real data.
"""
from __future__ import annotations

import cv2
import numpy as np

CONDITIONS = ("calm", "rough", "fog", "dusk", "glare")
HULLS = [(40, 40, 200), (230, 230, 230), (30, 140, 230), (60, 60, 60), (200, 120, 30), (40, 190, 220)]
KINDS = {0: (14, 7), 1: (28, 9), 2: (20, 6)}  # (width, hull height) at mid-depth: small, cargo, patrol


def _sea(rng: np.random.Generator, size: int, rough: bool) -> np.ndarray:
    y = np.linspace(0, 1, size, dtype=np.float32)[:, None]
    img = np.stack([150 - 60 * y, 110 - 30 * y, 60 - 10 * y], -1) * np.ones((1, size, 1), np.float32)
    horizon = int(size * 0.28)
    img[:horizon] = np.array([205, 190, 170], np.float32)               # sky (BGR)
    xs = np.arange(size, dtype=np.float32)[None, :]
    amp = 14.0 if rough else 5.0
    for f, ph in zip((0.15, 0.31, 0.62), rng.uniform(0, 6.28, 3)):
        img[horizon:] += (amp * np.sin(f * xs + 6 * y[horizon:] * f * 10 + ph))[..., None]
    img[horizon:] += rng.normal(0, 3 if not rough else 6, img[horizon:].shape)
    if rough:                                                            # whitecaps: hard distractors
        for _ in range(int(size * 0.35)):
            cx, cy = int(rng.integers(0, size)), int(rng.integers(horizon + 2, size))
            cv2.line(img, (cx, cy), (cx + int(rng.integers(2, 6)), cy), (235, 235, 235), 1)
    return np.clip(img, 0, 255)


def _draw_vessel(img, v, size):
    cx, by = v["x"], v["y"]
    depth = 0.6 + 0.9 * (by / size)
    w, h = KINDS[v["kind"]][0] * depth, KINDS[v["kind"]][1] * depth
    hull = np.array([[cx - w / 2, by - h], [cx + w / 2, by - h], [cx + 0.38 * w, by], [cx - 0.38 * w, by]], np.int32)
    cv2.fillPoly(img, [hull], v["hull"])
    cv2.line(img, (int(cx - w / 2), int(by - h * 0.55)), (int(cx + w / 2), int(by - h * 0.55)), v["stripe"], max(1, int(h / 4)))
    cw, ch = 0.35 * w, 0.9 * h
    cab = (int(cx - w * 0.15 - cw / 2 + v["cab_off"] * w), int(by - h - ch), int(cx - w * 0.15 + cw / 2 + v["cab_off"] * w), int(by - h))
    cv2.rectangle(img, cab[:2], cab[2:], v["cabin"], cv2.FILLED)
    x1, y1 = min(cx - w / 2, cab[0]), cab[1]
    x2, y2 = max(cx + w / 2, cab[2]), by
    return np.array([max(0, x1), max(0, y1), min(size - 1, x2), min(size - 1, y2)], np.float32)


def apply_condition(img: np.ndarray, cond: str, rng: np.random.Generator, severity: float = 1.0) -> np.ndarray:
    out = img.astype(np.float32)
    if cond == "fog":
        a = 0.55 * severity
        out = (1 - a) * out + a * 200
    elif cond == "dusk":
        out = out * (1 - 0.6 * severity) * np.array([1.15, 1.0, 0.85], np.float32)
    elif cond == "glare":
        h, w = out.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        for _ in range(2):
            cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.35, 0.95) * h
            out += 255 * severity * np.exp(-(((xx - cx) / (w * 0.09)) ** 2 + ((yy - cy) / (h * 0.06)) ** 2))[..., None]
    elif cond == "noise":
        out += rng.normal(0, 25 * severity, out.shape)
    elif cond == "blur":
        k = int(2 * round(1 + 3 * severity) + 1)
        out = cv2.GaussianBlur(out, (k, k), 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_sequence(seed: int, n_frames: int = 30, size: int = 128, condition: str = "calm", n_vessels: tuple[int, int] = (2, 5)):
    """Returns frames (T,H,W,3 uint8) and gt: list over frames of [(track_id, x1,y1,x2,y2), ...]."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(n_vessels[0], n_vessels[1] + 1))
    vessels = []
    for i in range(n):
        vr = np.random.default_rng(seed * 1000 + i)
        vessels.append(dict(id=i, kind=int(vr.integers(0, 3)), x=float(vr.uniform(15, size - 15)),
                            y=float(vr.uniform(0.4, 0.92) * size), vx=float(vr.choice([-1, 1]) * vr.uniform(0.5, 2.0)),
                            vy=float(vr.uniform(-0.25, 0.25)), hull=HULLS[int(vr.integers(len(HULLS)))],
                            stripe=HULLS[int(vr.integers(len(HULLS)))], cabin=tuple(int(c) for c in vr.integers(120, 255, 3)),
                            cab_off=float(vr.uniform(-0.2, 0.2))))
    sea_cond = condition if condition in ("rough",) else "calm"
    base = _sea(rng, size, rough=(sea_cond == "rough"))
    frames, gts = [], []
    for _ in range(n_frames):
        img = base.copy().astype(np.uint8)
        gt = []
        for v in sorted(vessels, key=lambda v: v["y"]):                    # far to near painter's order
            v["x"] += v["vx"] + rng.normal(0, 0.15); v["y"] += v["vy"] + rng.normal(0, 0.1)
            if not 10 < v["x"] < size - 10: v["vx"] *= -1; v["x"] = float(np.clip(v["x"], 10, size - 10))
            if not 0.38 * size < v["y"] < 0.95 * size: v["vy"] *= -1; v["y"] = float(np.clip(v["y"], 0.38 * size, 0.95 * size))
            gt.append((v["id"], *_draw_vessel(img, v, size).tolist()))
        frames.append(apply_condition(img, condition, rng) if condition in CONDITIONS[2:] else img)
        gts.append(sorted(gt))
    return np.stack(frames), gts

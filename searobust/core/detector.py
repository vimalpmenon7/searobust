"""Tiny CenterNet-style detector: stride-4 heatmap + box size + sub-pixel offset heads."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDE = 4


def _block(i, o, s=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, padding=d, dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class TinyCenterNet(nn.Module):
    def __init__(self, width: int = 24):
        super().__init__()
        w = width
        self.body = nn.Sequential(_block(3, w, 2), _block(w, 2 * w, 2), _block(2 * w, 2 * w), _block(2 * w, 3 * w, 1, 2),
                                  _block(3 * w, 3 * w, 1, 4), _block(3 * w, 2 * w))
        self.hm, self.wh, self.off = (nn.Conv2d(2 * w, c, 1) for c in (1, 2, 2))
        self.hm.bias.data.fill_(-2.19)                                   # focal-loss prior

    def forward(self, x):
        f = self.body(x)
        return self.hm(f), self.wh(f), self.off(f)


def normalize(frames: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255.0).sub(0.5).div(0.25)


def make_targets(boxes_per_img: list[np.ndarray], size: int):
    n, o = len(boxes_per_img), size // STRIDE
    hm = np.zeros((n, 1, o, o), np.float32); wh = np.zeros((n, 2, o, o), np.float32)
    off = np.zeros((n, 2, o, o), np.float32); mask = np.zeros((n, 1, o, o), np.float32)
    yy, xx = np.mgrid[0:o, 0:o]
    for i, boxes in enumerate(boxes_per_img):
        for x1, y1, x2, y2 in boxes:
            cx, cy = (x1 + x2) / 2 / STRIDE, (y1 + y2) / 2 / STRIDE
            ix, iy = min(int(cx), o - 1), min(int(cy), o - 1)
            sx, sy = max((x2 - x1) / STRIDE / 6, 0.6), max((y2 - y1) / STRIDE / 6, 0.6)
            hm[i, 0] = np.maximum(hm[i, 0], np.exp(-((xx - ix) ** 2 / (2 * sx ** 2) + (yy - iy) ** 2 / (2 * sy ** 2))))
            hm[i, 0, iy, ix] = 1.0
            wh[i, :, iy, ix] = [(x2 - x1) / size, (y2 - y1) / size]
            off[i, :, iy, ix] = [cx - ix, cy - iy]; mask[i, 0, iy, ix] = 1
    return [torch.from_numpy(a) for a in (hm, wh, off, mask)]


def focal_loss(logit, gt, a=2, b=4):
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    pl = -(((1 - p) ** a) * torch.log(p) * pos).sum()
    nl = -(((1 - gt) ** b) * (p ** a) * torch.log(1 - p) * (1 - pos)).sum()
    return (pl + nl) / pos.sum().clamp(min=1)


def loss_fn(out, tgt):
    hm, wh, off = out; thm, twh, toff, mask = tgt
    n = mask.sum().clamp(min=1)
    l_hm = focal_loss(hm, thm)
    l_wh = (F.l1_loss(wh, twh, reduction="none") * mask).sum() / n * 10
    l_off = (F.l1_loss(off, toff, reduction="none") * mask).sum() / n
    return l_hm + l_wh + l_off, {"hm": l_hm.item(), "wh": l_wh.item(), "off": l_off.item()}


def decode(hm, wh, off, size: int, conf: float = 0.05, topk: int = 40) -> list[np.ndarray]:
    """Network outputs (torch or numpy) -> list over images of (N,5) x1,y1,x2,y2,score."""
    hm, wh, off = (torch.as_tensor(t) for t in (hm, wh, off))
    p = torch.sigmoid(hm)
    peaks = p * (F.max_pool2d(p, 3, 1, 1) == p).float()
    n, _, o, _ = p.shape
    res = []
    for i in range(n):
        sc, idx = peaks[i].flatten().topk(min(topk, o * o))
        keep = sc > conf
        sc, idx = sc[keep], idx[keep]
        ys, xs = (idx // o).float(), (idx % o).float()
        dx, dy = off[i, 0].flatten()[idx], off[i, 1].flatten()[idx]
        w, h = wh[i, 0].flatten()[idx] * size, wh[i, 1].flatten()[idx] * size
        cx, cy = (xs + dx) * STRIDE, (ys + dy) * STRIDE
        b = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, sc], 1)
        res.append(b.numpy().astype(np.float32))
    return res


@torch.no_grad()
def predict(model, frames: np.ndarray, conf: float = 0.05, batch: int = 64) -> list[np.ndarray]:
    model.eval(); out = []
    for i in range(0, len(frames), batch):
        hm, wh, off = model(normalize(frames[i:i + batch]))
        out += decode(hm, wh, off, frames.shape[1], conf)
    return out

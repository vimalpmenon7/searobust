"""One command, full audit.   python -m searobust.report --calm weights/detector_calm.pt --mixed weights/detector_mixed.pt"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .audit import label_audit, near_duplicates
from .core.detector import TinyCenterNet, predict
from .core.sim import make_sequence
from .quantize import compare
from .robustness import corruption_matrix, failure_buckets, save_montage, worst_frames


def load(p):
    m = TinyCenterNet(); m.load_state_dict(torch.load(p, map_location="cpu")); return m.eval()


def frames_for(seeds, n, cond):
    fs, bs = [], []
    for s in seeds:
        f, g = make_sequence(s, n, 128, cond); fs.append(f); bs += [np.array([b[1:] for b in fr], np.float32).reshape(-1, 4) for fr in g]
    return np.concatenate(fs), bs


def leakage_demo() -> dict:
    """Same data, two split strategies. Random *frame* split leaks near-identical neighbouring frames; scene split does not."""
    frames, _ = frames_for(range(3000, 3012), 20, "calm"); scene = np.repeat(np.arange(12), 20)
    rng = np.random.default_rng(0); idx = rng.permutation(len(frames)); cut = int(.8 * len(idx))
    rand_tr, rand_te = frames[idx[:cut]], frames[idx[cut:]]
    scene_tr, scene_te = frames[scene < 9], frames[scene >= 9]
    return {"random_frame_split": near_duplicates(rand_tr, rand_te), "scene_split": near_duplicates(scene_tr, scene_te)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calm", required=True); ap.add_argument("--mixed", required=True); ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    calm, mixed = load(a.calm), load(a.mixed)
    x, b = frames_for(range(2000, 2012), 12, "calm")
    rep = {"leakage_audit": leakage_demo(), "label_audit": label_audit(b)}
    rep["robustness"] = {"calm_trained": corruption_matrix(lambda f: predict(calm, f), x, b),
                         "mixed_trained": corruption_matrix(lambda f: predict(mixed, f), x, b)}
    xr, br = frames_for(range(2000, 2012), 12, "rough")
    pr = predict(calm, xr)
    rep["failure_buckets_calm_model_on_rough_sea"] = failure_buckets(pr, br)
    save_montage(xr, pr, br, worst_frames(pr, br), out / "worst_frames_rough.png")
    rep["quantization"] = compare(calm, frames_for(range(0, 4), 16, "calm")[0], x, b, str(out))
    json.dump(rep, open(out / "report.json", "w"), indent=2); print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

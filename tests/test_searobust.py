import numpy as np
import pytest

from searobust.audit import dhash, hamming, label_audit, near_duplicates
from searobust.core.detector import TinyCenterNet
from searobust.core.sim import make_sequence
from searobust.corruptions import NAMES, corrupt, corrupt_batch
from searobust.report import leakage_demo
from searobust.robustness import corruption_matrix, failure_buckets, save_montage, worst_frames


def test_dhash_identical_vs_different_and_robust_to_small_noise():
    f, _ = make_sequence(1, 2); g, _ = make_sequence(9, 2)
    assert hamming(dhash(f[0]), dhash(f[0])) == 0
    noisy = np.clip(f[0].astype(int) + np.random.default_rng(0).integers(-3, 4, f[0].shape), 0, 255).astype(np.uint8)
    assert hamming(dhash(f[0]), dhash(noisy)) <= 4 < hamming(dhash(f[0]), dhash(g[0])) + 4


def test_random_frame_split_leaks_but_scene_split_does_not():
    rep = leakage_demo()
    assert rep["random_frame_split"]["leak_rate"] > 0.5
    assert rep["scene_split"]["leak_rate"] < 0.1


def test_label_audit_flags_problems():
    boxes = [np.array([[10, 10, 11, 30], [10, 10, 40, 40], [10, 10, 40, 40]], np.float32), np.zeros((0, 4), np.float32),
             np.array([[-10, 5, 30, 40]], np.float32)]
    r = label_audit(boxes)
    assert r["degenerate"] == 1 and r["duplicate_boxes"] == 1 and r["empty_images"] == 1 and r["out_of_bounds"] == 1


@pytest.mark.parametrize("name", NAMES)
def test_every_corruption_changes_image_and_keeps_shape(name):
    img = make_sequence(2, 1)[0][0]
    out = corrupt(img, name, 1.0, np.random.default_rng(0))
    assert out.shape == img.shape and out.dtype == np.uint8 and np.abs(out.astype(int) - img).mean() > 0.5


def test_corruption_severity_is_monotonic():
    img = make_sequence(2, 1)[0]
    d = [np.abs(corrupt_batch(img, "noise", s).astype(int) - img).mean() for s in (0.33, 0.66, 1.0)]
    assert d[0] < d[1] < d[2]
    with pytest.raises(ValueError):
        corrupt(img[0], "nope", 1.0, np.random.default_rng(0))


def test_failure_buckets_hand_checked():
    gt = [np.array([[0, 0, 10, 10], [50, 50, 90, 90]], np.float32)]           # small isolated + large isolated
    pred = [np.array([[50, 50, 90, 90, .9], [100, 0, 110, 10, .9]], np.float32)]  # finds large, FP elsewhere
    r = failure_buckets(pred, gt)
    assert r["small"]["recall"] == 0.0 and r["large"]["recall"] == 1.0 and r["false_positives"] == 1
    assert worst_frames(pred, gt) == [0]


def test_corruption_matrix_with_oracle_and_blind_detector(tmp_path):
    frames, g = make_sequence(4, 6); boxes = [np.array([b[1:] for b in fr], np.float32) for fr in g]
    oracle = lambda f: [np.c_[b, np.ones(len(b))] for b in boxes]
    blind = lambda f: [np.zeros((0, 5), np.float32) for _ in boxes]
    assert corruption_matrix(oracle, frames, boxes, names=("fog",))["clean"] == 1.0
    assert corruption_matrix(blind, frames, boxes, names=("fog",))["clean"] == 0.0
    save_montage(frames, oracle(frames), boxes, [0, 1], tmp_path / "m.png")
    assert (tmp_path / "m.png").stat().st_size > 0


def test_int8_quantization_pipeline_runs_and_reports(tmp_path):
    from searobust.quantize import compare
    m = TinyCenterNet().eval()
    f, g = make_sequence(6, 12); boxes = [np.array([b[1:] for b in fr], np.float32) for fr in g]
    rep = compare(m, f, f, boxes, str(tmp_path))
    assert rep["int8"]["size_kb"] < rep["fp32"]["size_kb"] and rep["fp32"]["mean_ms"] > 0 and "speedup_int8_vs_fp32" in rep

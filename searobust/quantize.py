"""ONNX FP32 -> INT8 (static, QDQ) with calibration, then measure accuracy AND speed after quantization.

Quantization is only worth shipping if both are measured on the target hardware: INT8 can be slower than FP32 on
CPUs without VNNI, and can silently cost accuracy. This reports both so the decision is evidence-based.
"""
from __future__ import annotations

import os
import time

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

from .core.detector import decode, normalize
from .core.metrics import average_precision


def export_fp32(model, path: str, size: int = 128):
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 3, size, size), path, input_names=["image"], output_names=["hm", "wh", "off"],
                      dynamic_axes={"image": {0: "batch"}}, opset_version=17, dynamo=False)


class _Reader(CalibrationDataReader):
    def __init__(self, frames: np.ndarray, n: int = 64):
        self.it = iter([{"image": normalize(frames[i:i + 1]).numpy()} for i in range(min(n, len(frames)))])

    def get_next(self):
        return next(self.it, None)


def quantize(fp32: str, int8: str, calib_frames: np.ndarray):
    quantize_static(fp32, int8, _Reader(calib_frames), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)


def evaluate_onnx(path: str, frames: np.ndarray, boxes, size=128) -> float:
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    preds = []
    for i in range(0, len(frames), 32):
        hm, wh, off = s.run(None, {"image": normalize(frames[i:i + 32]).numpy()})
        preds += decode(hm, wh, off, size, 0.05)
    return average_precision(preds, boxes, 0.5)


def latency(path: str, frames: np.ndarray, n: int = 100) -> dict:
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); x = normalize(frames[:1]).numpy()
    for _ in range(10): s.run(None, {"image": x})
    t = []
    for _ in range(n):
        a = time.perf_counter(); s.run(None, {"image": x}); t.append((time.perf_counter() - a) * 1000)
    return {"mean_ms": round(float(np.mean(t)), 2), "p95_ms": round(float(np.percentile(t, 95)), 2)}


def compare(model, calib_frames, test_frames, test_boxes, workdir="results") -> dict:
    os.makedirs(workdir, exist_ok=True)
    fp32, int8 = f"{workdir}/det_fp32.onnx", f"{workdir}/det_int8.onnx"
    export_fp32(model, fp32); quantize(fp32, int8, calib_frames)
    rep = {}
    for name, p in (("fp32", fp32), ("int8", int8)):
        rep[name] = {"mAP50": round(evaluate_onnx(p, test_frames, test_boxes), 4), "size_kb": round(os.path.getsize(p) / 1024, 1),
                     **latency(p, test_frames)}
    rep["mAP50_drop"] = round(rep["fp32"]["mAP50"] - rep["int8"]["mAP50"], 4)
    rep["speedup_int8_vs_fp32"] = round(rep["fp32"]["mean_ms"] / rep["int8"]["mean_ms"], 2)
    return rep

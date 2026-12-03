# SeaRobust: Dataset Audit, Robustness Benchmark, Failure Mining and INT8 Quantization

A detector's headline mAP hides three things that matter in the field: **leakage** (test frames the model has effectively
seen), **fragility** (weather/sensor shifts) and **where it fails**. SeaRobust measures all three for any detector
(`frames -> [(N,5) boxes]`) and then checks the deployment step (INT8) on **accuracy and speed**.

> **Data note.** Uses the procedural maritime simulator vendored from MariTrack (`searobust/core/`); numbers validate the
> tooling and the relative effects, not real-world accuracy.

## Findings (`python -m searobust.report`, results in `results/report.json`)
**1. Leakage audit (perceptual dHash, Hamming <= 4):** the same 240 frames split two ways.

| Split | Test frames with a near-duplicate in train |
|---|---|
| random **frame** split | **100%** |
| scene split | 0% |

A random frame split of video silently inflates test scores; the audit catches it. (Label audit also checks degenerate/out-of-bounds/duplicate boxes.)

**2. Robustness (mAP@0.5 vs corruption severity 0.33 / 0.66 / 1.0):**

| Corruption | calm-only model | mixed-condition model |
|---|---|---|
| fog | 0.950 / **0.017** / **0.000** | 0.947 / 0.945 / 0.928 |
| glare | 0.944 / 0.869 / 0.770 | 0.949 / 0.950 / 0.938 |
| blur | 0.947 / 0.935 / 0.931 | 0.951 / 0.926 / 0.914 |
| JPEG compression | 0.938 / 0.933 / 0.856 | 0.942 / 0.931 / 0.854 |
| noise, dusk, low-res | all >= 0.915 | all >= 0.915 |

The calm-only model has a cliff between fog severity 0.33 and 0.66, a failure the clean-set mAP (0.953) never reveals.
Mixed training removes it; both models share the same weakness to heavy JPEG (0.85).

**3. Failure buckets (calm model on rough sea):** recall isolated 0.987 vs **occluded 0.777**; medium 0.881 vs large 1.000;
17 false positives (whitecaps). `worst_frames_rough.png` shows the worst frames (green GT, red predictions).
Occlusion, not weather, is the next thing to fix.

**4. INT8 static quantization (ONNX Runtime, QDQ, per-channel, 64-image calibration):**

| | mAP50 | size | latency (batch 1, CPU) |
|---|---|---|---|
| FP32 | 0.9532 | 555 KB | 2.39 ms |
| INT8 | 0.9518 | 156 KB | 0.88 ms |

-0.14 pt mAP, 3.6x smaller, 2.7x faster **on this CPU**; speed-ups vary by hardware, so the script always measures.

## Run
```bash
pip install -r requirements.txt
python -m pytest -q   # 14 tests
python -m searobust.report --calm weights/detector_calm.pt --mixed weights/detector_mixed.pt
```
Plug in your own model: write `detect(frames) -> list of (N,5) arrays` and call `corruption_matrix`, `failure_buckets`, `near_duplicates`.

## Honest limitations
- Synthetic scenes; corruption severities are simple parametric models, not physically calibrated fog/glare.
- Quantization speed-up is single-machine, tiny model, CPU only; TensorRT/GPU not tested.

# Final Baseline Benchmark Report

Recorded from `python scripts/baseline_eval.py` on the final codebase.

## Command

```powershell
python scripts/baseline_eval.py
# Or with real local images:
python scripts/baseline_eval.py --dataset path/to/manifest.json --json-out final_results.json
```

## Observed Metrics (Built-In Synthetic Suite)

- **Environment**: Local Windows host (`Python 3.14.3`, `OpenCV 5.1.0`), `Tesseract OCR = not installed`, `DeepFace = not installed`.
- **MRZ Mode**: `pipeline_plus_ground_truth_lines` (evaluates ROI localization/deskewing, glare/illumination preprocessing, and ICAO 9303 parsing).

| Metric | Value |
| :--- | :--- |
| MRZ Cases Evaluated | 5 (`td3_clean`, `td3_tilted_uneven`, `td1_clean`, `td1_uneven_lighting`, `td2_clean`) |
| MRZ ROI Detection Rate | 100.00% (5/5) |
| MRZ Format Accuracy (TD1/TD2/TD3) | 100.00% (5/5) |
| MRZ Field-Level Accuracy (all 9 fields) | 100.00% |
| MRZ Checksum Pass Rate | 100.00% (5/5) |
| MRZ Avg Latency | 18.69 ms (`16.76ms` - `19.88ms`) |
| No-Face Guard Accuracy | 100.00% (1/1) |
| ArcFace Match Accuracy | N/A (0 face pairs evaluated with DeepFace) |
| Face Crop Latency (cold Haar load) | 3410.42 ms |

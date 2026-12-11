# Week 1 Baseline Evaluation Report

Baseline numbers recorded at the end of Week 1 (`e07ef17` + `scripts/baseline_eval.py`) before starting Week 2.

## How to Run

```powershell
# Built-in synthetic suite (uses live Tesseract OCR automatically if installed)
python scripts/baseline_eval.py

# Evaluate against real local MRZ and face-pair images via JSON manifest
python scripts/baseline_eval.py --dataset path/to/manifest.json --json-out baseline_results.json
```

### Manifest Format (`--dataset`)

```json
{
  "mrz_cases": [
    {
      "name": "passport_01",
      "image_path": "images/passport_01.jpg",
      "expected_format": "TD3",
      "expected_fields": {
        "document_type": "P",
        "issuing_country": "IND",
        "surname": "DEMO",
        "given_names": "NAME",
        "document_number": "J1234567",
        "nationality": "IND",
        "date_of_birth": "900101",
        "sex": "M",
        "expiration_date": "300101"
      }
    }
  ],
  "face_cases": [
    {
      "name": "pair_01",
      "doc_path": "images/passport_01.jpg",
      "ref_path": "images/selfie_01.jpg",
      "expect_face_found": true,
      "expected_match": true
    }
  ]
}
```

## Recorded Week 1 Numbers (Built-In Synthetic Suite)

- **Environment**: Local Windows host (`Python 3.14.3`, `OpenCV 5.1.0`), `Tesseract OCR = not installed`, `DeepFace = not installed`.
- **MRZ Mode**: `pipeline_plus_ground_truth_lines` (measures `locate_and_deskew_mrz_roi` + `preprocess_for_ocr` + `parse_mrz` end-to-end across 5 synthetic TD1/TD2/TD3 cases including tilt and uneven lighting; live Tesseract OCR accuracy requires running on a host with `tesseract` installed).

| Metric | Week 1 Value |
| :--- | :--- |
| MRZ Cases Evaluated | 5 (`td3_clean`, `td3_tilted_uneven`, `td1_clean`, `td1_uneven_lighting`, `td2_clean`) |
| MRZ ROI Detection Rate | 100.00% (5/5) |
| MRZ Format Accuracy (TD1/TD2/TD3) | 100.00% (5/5) |
| MRZ Field-Level Accuracy (all 9 fields) | 100.00% |
| MRZ Checksum Pass Rate | 100.00% (5/5) |
| MRZ Avg Latency | 19.45 ms (`17.91ms` - `21.03ms`) |
| No-Face Guard Accuracy | 100.00% (1/1) |
| ArcFace Match Accuracy | N/A (0 labeled face pairs evaluated; requires `--dataset` + `deepface`) |
| Face Crop Latency (cold Haar load) | 3052.76 ms |

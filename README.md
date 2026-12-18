# Passport and Identity Document Verification System

A local verification tool for checking passports (MRZ) and non-MRZ identity documents (national ID cards, driver licenses, and visas). It combines OCR-based field extraction, ICAO 9303 check-digit validation, Error Level Analysis (ELA) for image tampering checks, and optional 1:1 face comparison using ArcFace.

## Team

- **Ithyaash** (`@ithyaash3090`) - Repository Owner
- **Aswanth Jain** (`@aswanthjainc`) - Collaborator

## Current Features

- **MRZ Passport & ID Verification (`POST /api/v1/verify-mrz`)**:
  - Automatic MRZ ROI localization and perspective deskewing (`locate_and_deskew_mrz_roi`).
  - Glare reduction, morphological illumination normalization, CLAHE, bilateral denoising, and adaptive thresholding (`preprocess_for_ocr`).
  - Supports **TD1** (3x30 IDs), **TD2** (2x36 travel docs), and **TD3** (2x44 passports) with ICAO 9303 check-digit validation, OCR confusion recovery, ISO 3166-1 alpha-3 country validation, date sanity/expiry checks, and optional VIZ cross-verification (`cross_check_viz=true`).
- **Non-MRZ Document Verification (`POST /api/v1/verify-non-mrz`)**:
  - Runs general OCR text extraction on non-MRZ documents and extracts candidate document numbers, dates, and text lines.
- **Image Quality and Tampering Checks**:
  - Evaluates image resolution, sharpness (Laplacian variance), specular glare hotspots, and clipped document edges (`check_image_quality`).
  - Runs Error Level Analysis (ELA) to flag localized JPEG compression anomalies (`analyze_error_level`).
- **Face Comparison (Optional)**:
  - Automatically crops the holder portrait from the uploaded document (`face_utils.py`) before running 1:1 DeepFace ArcFace cosine comparison against a webcam capture or uploaded reference photo.
- **Dashboard (`app.py`)**:
  - Streamlit interface for MRZ and Non-MRZ modes, surfacing country validity, expiry status, VIZ cross-check, quality warnings, cropped portrait preview, and ArcFace match results.

## Officer Demo Walkthrough

1. Start the FastAPI backend (`uvicorn main:app --reload --host 0.0.0.0 --port 8000`) and Streamlit UI (`streamlit run app.py`).
2. Select **Passport (MRZ)** or **Non-MRZ Document** in the dashboard.
3. Upload a document image (or generate synthetic samples with `python create_sample.py`).
4. Optionally select **Webcam** or **Upload Photo** for 1:1 ArcFace face matching.
5. Click **Run Verification** and review MRZ/ID checksums, ISO country & expiry status, image quality warnings, ELA tampering score, and face match distance.
6. Run `python scripts/baseline_eval.py` to reproduce the benchmark numbers recorded in [docs/final_benchmark.md](docs/final_benchmark.md).

## Project Structure

```text
.
├── app.py                  # Streamlit frontend
├── main.py                 # FastAPI backend (MRZ, Non-MRZ, ELA, quality checks)
├── create_sample.py        # Generates synthetic MRZ and non-MRZ test images
├── requirements.txt        # Python dependencies
├── ROADMAP.md              # Multi-phase, week-by-week development plan
└── tests/
    └── test_verification.py
```

## Setup and Installation

### Prerequisites

1. Python 3.10 or newer.
2. Tesseract OCR installed on your system:
   - **Windows**: Install from UB Mannheim Tesseract builds and ensure `tesseract.exe` is in `PATH` or `C:\Program Files\Tesseract-OCR\tesseract.exe` (or set `TESSERACT_CMD`).
   - **Linux (Debian/Ubuntu)**: `sudo apt install tesseract-ocr`
   - **macOS**: `brew install tesseract`

### Install Dependencies

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the Application

Start the FastAPI backend and Streamlit frontend in two separate terminals:

Terminal 1 (Backend):
```powershell
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Terminal 2 (Frontend):
```powershell
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Running with Docker (Offline Container Bundle)

Build and start both the FastAPI backend (`8000`) and Streamlit frontend (`8501`) with Tesseract OCR pre-installed:

```powershell
docker compose up --build
```

## Running Tests

```powershell
pytest -v
```

## Branch and Pull Request Workflow

- All models and services run **100% locally and offline** (local FastAPI + Streamlit, no external APIs or API keys).
- **No direct pushes or direct merges to `main` are allowed.**
- Every issue (Week 1 and all upcoming weeks) must be implemented in a separate branch and submitted as a **Pull Request (PR)** targeting `main`.
- Every PR must be reviewed and approved by the Repository Owner (**Ithyaash**, `@ithyaash3090`) before being merged into `main`.

## Development Roadmap

Work is organized into five phases spanning 10 weeks, tracked via GitHub Milestones and Issues. See [ROADMAP.md](ROADMAP.md) for the full breakdown.

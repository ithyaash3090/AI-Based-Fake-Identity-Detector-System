# Passport and Identity Document Verification System

A local verification tool for checking passports (MRZ) and non-MRZ identity documents (national ID cards, driver licenses, and visas). It combines OCR-based field extraction, ICAO 9303 check-digit validation, Error Level Analysis (ELA) for image tampering checks, and optional 1:1 face comparison using ArcFace.

## Team

- **Ithyaash** (`@ithyaash3090`) - Repository Owner
- **Aswanth Jain** (`@aswanthjainc`) - Collaborator

## Current Features

- **MRZ Passport Verification (`POST /api/v1/verify-mrz`)**:
  - Extracts TD3 passport MRZ lines using Tesseract OCR.
  - Parses document type, issuing country, surname, given names, document number, nationality, date of birth, sex, and expiration date.
  - Validates ICAO 9303 Modulus 10 check digits (document number, DOB, expiry, personal number, and composite check digit).
- **Non-MRZ Document Verification (`POST /api/v1/verify-non-mrz`)**:
  - Runs general OCR text extraction on non-MRZ documents.
  - Extracts candidate document numbers, dates, and text lines.
- **Image Quality and Tampering Checks**:
  - Evaluates image resolution and sharpness (Laplacian variance).
  - Runs Error Level Analysis (ELA) to flag localized JPEG compression anomalies.
- **Face Comparison (Optional)**:
  - Compares the document photo against a webcam capture or uploaded reference photo using DeepFace (ArcFace, cosine distance).
- **Dashboard (`app.py`)**:
  - Streamlit interface to switch between MRZ and Non-MRZ modes, upload documents, optionally run face comparison, and inspect extracted fields.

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

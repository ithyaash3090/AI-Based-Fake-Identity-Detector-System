# Development Roadmap

Project: Passport and Identity Document Verification System
Repository Owner: Ithyaash (`@ithyaash3090`)
Collaborator: Aswanth Jain (`@aswanthjainc`)

## Workflow Rules (All Phases & Weeks)

- **Offline Architecture**: Local FastAPI + Streamlit only; no external/cloud APIs or API keys.
- **PR-Only Merges**: Direct pushes or direct merges to `main` are not allowed for any issue.
- **Review Requirement**: Every issue must be submitted as a Pull Request (PR) from a feature branch and reviewed by `@ithyaash3090` before merging into `main`.
- **Weekly Cadence**: Issues are opened week by week (Week 1, Week 2, etc.) rather than all at once.

---

## Phase 1: Core MRZ Extraction and ICAO 9303 Validation (Weeks 1 - 2)

- **Week 1**:
  - Robust MRZ region-of-interest (ROI) detection and perspective deskewing using OpenCV.
  - Support for TD1 (3-line ID cards) and TD2 (2-line 36-char) formats in addition to TD3 passports.
- **Week 2**:
  - Image preprocessing pipeline (adaptive thresholding, morphological closing, glare reduction) to improve OCR accuracy on real camera photos.
  - Cross-validation of country codes against ISO 3166-1 alpha-3 table and date sanity checks (expired document detection, valid DOB).

## Phase 2: Non-MRZ Document Verification Pipeline (Weeks 3 - 4)

- **Week 3**:
  - Document type classification (National ID, Driver License, Visa, Generic Document) using layout heuristics or template matching.
  - Improved key-value field extraction (Name, ID Number, DOB, Issue Date, Expiry Date, Address) for non-MRZ documents.
- **Week 4**:
  - Format-specific regex and checksum validators for common non-MRZ IDs.
  - Multi-language OCR support and confidence scoring per extracted field.

## Phase 3: Image Tampering Detection and Quality Checks (Weeks 5 - 6)

- **Week 5**:
  - Calibrate ELA thresholds against a dataset of authentic vs. edited PNG/JPEG documents and add visual ELA heatmap output to the API and UI.
  - EXIF and metadata consistency checks (detecting editing software signatures like Photoshop/GIMP).
- **Week 6**:
  - Copy-move / splicing artifact detection and screen-recapture (moire pattern) detection.
  - Glare, occlusion, and cropping checks with actionable feedback for the user.

## Phase 4: Face Comparison, Audit Logging, and UI Improvements (Weeks 7 - 8)

- **Week 7**:
  - Automatic face crop from the uploaded passport/ID card before running ArcFace comparison instead of passing the full document image.
  - Basic liveness / anti-spoofing check on webcam captures.
- **Week 8**:
  - Local SQLite audit log storing verification timestamps, document mode, check results, and anonymized hash of checked documents.
  - History view and CSV/JSON export in the Streamlit UI.

## Phase 5: Testing, Benchmarking, and Deployment Packaging (Weeks 9 - 10)

- **Week 9**:
  - End-to-end integration tests with synthetic and sample datasets, plus accuracy/latency benchmarking.
  - GitHub Actions CI workflow running `pytest` and linting on pull requests.
- **Week 10**:
  - Dockerfile and `docker-compose.yml` bundling Tesseract, FastAPI, and Streamlit.
  - Final documentation, demo script, and project presentation prep.

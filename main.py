import io
import os
import re
import shutil
from typing import Optional

import cv2
import numpy as np
import pytesseract
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageChops, ImageEnhance


def configure_tesseract() -> Optional[str]:
    """Locate the Tesseract OCR executable from env, PATH, or default Windows paths."""
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and os.path.isfile(env_cmd):
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return env_cmd

    which_cmd = shutil.which("tesseract")
    if which_cmd:
        pytesseract.pytesseract.tesseract_cmd = which_cmd
        return which_cmd

    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            "Programs",
            "Tesseract-OCR",
            "tesseract.exe",
        ),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return path

    return None


TESSERACT_PATH = configure_tesseract()

app = FastAPI(
    title="Passport and Document Verification API",
    description="Backend API for MRZ passport validation, non-MRZ document checks, and ELA tampering detection.",
    version="1.0.0",
)


def calculate_icao_check_digit(mrz_string: str) -> int:
    """Calculate the ICAO 9303 Modulus 10 check digit for an MRZ field."""
    weights = [7, 3, 1]
    total = 0

    for i, char in enumerate(mrz_string):
        if char == "<" or not char.isalnum():
            val = 0
        elif char.isdigit():
            val = int(char)
        elif char.isalpha():
            val = ord(char.upper()) - 55
        else:
            val = 0

        total += val * weights[i % 3]

    return total % 10


def fix_mrz_digits(text: str) -> str:
    """Fix common OCR letter-to-digit misreads in numeric MRZ fields."""
    mapping = {
        "O": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "L": "1",
        "Z": "2",
        "S": "5",
        "B": "8",
    }
    return "".join(mapping.get(c, c) for c in text)


def parse_td3_mrz(mrz_lines: list[str]) -> dict:
    """Parse two-line TD3 passport MRZ and validate ICAO 9303 check digits."""
    line1 = mrz_lines[-2].ljust(44, "<")[:44]
    line2 = mrz_lines[-1].ljust(44, "<")[:44]

    doc_type = line1[0:2].replace("<", "")
    issuing_country = line1[2:5].replace("<", "")
    name_section = line1[5:44]
    name_parts = name_section.split("<<", 1)
    surname = name_parts[0].replace("<", " ").strip()
    given_names = name_parts[1].replace("<", " ").strip() if len(name_parts) > 1 else ""

    raw_doc_num = line2[0:9]
    doc_num_check = fix_mrz_digits(line2[9])
    nationality = line2[10:13].replace("<", "")
    raw_dob = line2[13:19]
    dob_check = fix_mrz_digits(line2[19])
    sex = line2[20]
    raw_expiry = line2[21:27]
    expiry_check = fix_mrz_digits(line2[27])
    personal_number = line2[28:42]
    personal_check = fix_mrz_digits(line2[42])
    composite_check = fix_mrz_digits(line2[43])

    dob = fix_mrz_digits(raw_dob)
    expiry = fix_mrz_digits(raw_expiry)

    calc_num_check = str(calculate_icao_check_digit(raw_doc_num))
    calc_dob_check = str(calculate_icao_check_digit(dob))
    calc_exp_check = str(calculate_icao_check_digit(expiry))
    calc_personal_check = str(calculate_icao_check_digit(personal_number))

    composite_input = line2[0:10] + line2[13:20] + line2[21:43]
    calc_composite_check = str(calculate_icao_check_digit(composite_input))

    num_valid = calc_num_check == doc_num_check
    dob_valid = calc_dob_check == dob_check
    exp_valid = calc_exp_check == expiry_check
    personal_valid = (
        True
        if personal_number == "<" * 14 and personal_check in ("<", "0")
        else calc_personal_check == personal_check
    )
    composite_valid = calc_composite_check == composite_check

    core_valid = num_valid and dob_valid and exp_valid

    return {
        "mrz_lines": [line1, line2],
        "extracted_fields": {
            "document_type": doc_type,
            "issuing_country": issuing_country,
            "surname": surname,
            "given_names": given_names,
            "document_number": raw_doc_num.replace("<", ""),
            "nationality": nationality,
            "date_of_birth": dob,
            "sex": sex if sex != "<" else "Unspecified",
            "expiration_date": expiry,
        },
        "mrz_validation_results": {
            "document_number_checksum": "PASS"
            if num_valid
            else f"FAIL (calc {calc_num_check} vs read {doc_num_check})",
            "dob_checksum": "PASS"
            if dob_valid
            else f"FAIL (calc {calc_dob_check} vs read {dob_check})",
            "expiry_checksum": "PASS"
            if exp_valid
            else f"FAIL (calc {calc_exp_check} vs read {expiry_check})",
            "personal_number_checksum": "PASS"
            if personal_valid
            else f"FAIL (calc {calc_personal_check} vs read {personal_check})",
            "composite_checksum": "PASS"
            if composite_valid
            else f"FAIL (calc {calc_composite_check} vs read {composite_check})",
            "mrz_checksum_status": "VALID" if core_valid else "CHECKSUM FAILED",
        },
        "mrz_passed": core_valid,
    }


def analyze_error_level(image_bytes: bytes, quality: int = 95) -> dict:
    """Run Error Level Analysis (ELA) to detect localized JPEG recompression anomalies."""
    original = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    buffer = io.BytesIO()
    original.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    resaved = Image.open(buffer)

    ela_image = ImageChops.difference(original, resaved)
    extrema = ela_image.getextrema()
    max_diff = max(ex[1] for ex in extrema) or 1

    scale = 255.0 / max_diff
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)

    ela_np = np.array(ela_image)
    mean_ela_score = float(np.mean(ela_np))
    max_ela_score = float(np.max(ela_np))
    std_ela_score = float(np.std(ela_np))

    is_tampered = mean_ela_score > 35.0 or std_ela_score > 40.0

    return {
        "mean_error_score": round(mean_ela_score, 2),
        "max_error_score": round(max_ela_score, 2),
        "variance_score": round(std_ela_score, 2),
        "ela_tamper_detected": is_tampered,
        "ela_status": "POSSIBLE ALTERATION" if is_tampered else "NORMAL",
    }


def check_image_quality(image: np.ndarray) -> dict:
    """Evaluate image resolution and sharpness using Laplacian variance."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    low_resolution = width < 600 or height < 400
    is_blurry = blur_score < 50.0

    return {
        "width": int(width),
        "height": int(height),
        "sharpness_score": round(blur_score, 2),
        "low_resolution": low_resolution,
        "is_blurry": is_blurry,
        "quality_status": "PASS" if not (low_resolution or is_blurry) else "LOW QUALITY",
    }


def extract_non_mrz_fields(raw_text: str) -> dict:
    """Extract basic structured candidates (dates, ID numbers, lines) from non-MRZ OCR text."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    date_matches = re.findall(
        r"\b(?:\d{2}[/-]\d{2}[/-]\d{4}|\d{4}[/-]\d{2}[/-]\d{2})\b", raw_text
    )
    id_matches = re.findall(r"\b[A-Z0-9]{6,16}\b", raw_text.upper())
    # Keep alphanumeric tokens that contain at least one digit to reduce false positives on plain words
    candidate_ids = [token for token in id_matches if any(ch.isdigit() for ch in token)]

    return {
        "line_count": len(lines),
        "dates_found": list(dict.fromkeys(date_matches)),
        "candidate_id_numbers": list(dict.fromkeys(candidate_ids)),
        "extracted_lines": lines[:25],
    }


def _decode_image_or_400(contents: bytes) -> np.ndarray:
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file uploaded.")
    return image


def _require_tesseract() -> None:
    global TESSERACT_PATH
    if not TESSERACT_PATH:
        TESSERACT_PATH = configure_tesseract()
    if not TESSERACT_PATH:
        raise HTTPException(
            status_code=503,
            detail="Tesseract OCR executable not found. Install Tesseract OCR or set TESSERACT_CMD.",
        )


@app.get("/")
@app.get("/health")
def health_check():
    tesseract_cmd = TESSERACT_PATH or configure_tesseract()
    return {
        "status": "ok",
        "tesseract_available": tesseract_cmd is not None,
        "tesseract_path": tesseract_cmd,
        "opencv_version": cv2.__version__,
    }


@app.post("/api/v1/verify-mrz")
async def verify_passport_mrz(file: UploadFile = File(...)):
    """Extract passport MRZ, verify ICAO 9303 check digits, and run ELA tampering checks."""
    contents = await file.read()
    image = _decode_image_or_400(contents)
    ela_results = analyze_error_level(contents)
    quality_results = check_image_quality(image)

    _require_tesseract()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w < 1200:
        gray = cv2.resize(gray, (1200, int(h * (1200 / w))))

    ocr_config = r"--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
    raw_ocr_text = pytesseract.image_to_string(gray, config=ocr_config)

    mrz_lines = []
    for line in raw_ocr_text.splitlines():
        cleaned = re.sub(r"[^A-Z0-9<]", "", line.strip().upper())
        if "<" in cleaned and len(cleaned) >= 20:
            mrz_lines.append(cleaned)

    if len(mrz_lines) < 2:
        return {
            "success": False,
            "document_mode": "mrz",
            "message": "MRZ lines could not be extracted from the image.",
            "image_quality": quality_results,
            "ela_image_forensics": ela_results,
            "raw_text_detected": raw_ocr_text,
        }

    parsed = parse_td3_mrz(mrz_lines)
    overall_passed = parsed["mrz_passed"] and not ela_results["ela_tamper_detected"]

    return {
        "success": True,
        "document_mode": "mrz",
        "mrz_lines_detected": parsed["mrz_lines"],
        "extracted_fields": parsed["extracted_fields"],
        "mrz_validation_results": parsed["mrz_validation_results"],
        "image_quality": quality_results,
        "ela_image_forensics": ela_results,
        "overall_document_integrity": "PASS" if overall_passed else "FLAGGED",
    }


@app.post("/api/v1/verify-non-mrz")
async def verify_non_mrz_document(file: UploadFile = File(...)):
    """Inspect a non-MRZ document (ID card, driver license, etc.) using OCR, quality checks, and ELA."""
    contents = await file.read()
    image = _decode_image_or_400(contents)
    ela_results = analyze_error_level(contents)
    quality_results = check_image_quality(image)

    _require_tesseract()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w < 1200:
        gray = cv2.resize(gray, (1200, int(h * (1200 / w))))

    raw_ocr_text = pytesseract.image_to_string(gray, config=r"--psm 6")
    extracted = extract_non_mrz_fields(raw_ocr_text)

    has_text = extracted["line_count"] > 0
    overall_passed = has_text and not ela_results["ela_tamper_detected"]

    return {
        "success": has_text,
        "document_mode": "non_mrz",
        "extracted_fields": extracted,
        "image_quality": quality_results,
        "ela_image_forensics": ela_results,
        "overall_document_integrity": "PASS" if overall_passed else "FLAGGED",
    }

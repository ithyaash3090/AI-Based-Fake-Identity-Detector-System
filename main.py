import io
import os
import re
import shutil
from typing import Optional

import cv2
import numpy as np
import pytesseract
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, ImageChops, ImageEnhance

from audit_log import fetch_verification_history, record_verification
from forensics import analyze_error_level_with_heatmap, inspect_image_metadata
from mrz_validation import validate_mrz_country_code, validate_mrz_dates
from non_mrz_pipeline import (
    classify_non_mrz_document,
    compute_ocr_confidence,
    extract_structured_non_mrz_fields,
    validate_non_mrz_dates,
)

# Tuned Tesseract OCR defaults for ICAO 9303 MRZ recognition (Issue #16):
# PSM 6 assumes a uniform block of text (2-3 MRZ lines) with OEM 3 LSTM+Legacy.
OCR_TARGET_MIN_WIDTH = 1200
MRZ_OCR_CONFIG = (
    r"--psm 6 --oem 3 "
    r"-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
)
NON_MRZ_OCR_CONFIG = r"--psm 6 --oem 3"

# Calibrated image quality thresholds (Issue #22)
MIN_DOC_WIDTH = 600
MIN_DOC_HEIGHT = 380
BLUR_VARIANCE_THRESHOLD = 45.0

# OCR preprocessing parameters (Issue #17)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
BILATERAL_D = 5
BILATERAL_SIGMA_COLOR = 50
BILATERAL_SIGMA_SPACE = 50
ADAPTIVE_THRESH_BLOCK_SIZE = 31
ADAPTIVE_THRESH_C = 11

DIGIT_CONFUSION_MAP = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}

ALPHA_CONFUSION_MAP = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}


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
    """Fix common OCR letter-to-digit misreads in numeric-only MRZ fields."""
    return "".join(DIGIT_CONFUSION_MAP.get(c, c) for c in text.upper())


def fix_mrz_alpha(text: str) -> str:
    """Fix common OCR digit-to-letter misreads in alphabetic-only MRZ fields."""
    return "".join(ALPHA_CONFUSION_MAP.get(c, c) for c in text.upper())


def _normalize_sex_marker(raw_sex: str) -> str:
    cleaned = fix_mrz_alpha(raw_sex)
    if cleaned in ("M", "F"):
        return cleaned
    return "Unspecified"


def _ensure_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA image to 2D uint8 grayscale, or copy if already grayscale."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")
    if image.ndim == 2:
        gray = image.copy()
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _resize_to_min_width(
    gray: np.ndarray, min_width: int = OCR_TARGET_MIN_WIDTH
) -> np.ndarray:
    """Upscale a grayscale image proportionally if its width is below min_width."""
    h, w = gray.shape[:2]
    if 0 < w < min_width:
        scale = min_width / float(w)
        return cv2.resize(
            gray, (min_width, max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC
        )
    return gray


def normalize_illumination_and_glare(gray: np.ndarray) -> np.ndarray:
    """Suppress specular glare hotspots and uneven camera shadows via morphological division."""
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, bg_kernel)
    background = np.maximum(background, 1).astype(np.uint8)
    illumination_norm = cv2.divide(gray, background, scale=255)

    # Inpaint small specular glare hotspots (>= 252) using neighboring stroke context
    glare_mask = (gray >= 252).astype(np.uint8) * 255
    glare_ratio = float(np.count_nonzero(glare_mask)) / float(gray.size or 1)
    if 0.0 < glare_ratio < 0.15:
        median_fill = cv2.medianBlur(illumination_norm, 7)
        illumination_norm = np.where(glare_mask > 0, median_fill, illumination_norm)

    return illumination_norm


def preprocess_for_ocr(
    image: np.ndarray,
    *,
    apply_threshold: bool = True,
    apply_glare_reduction: bool = True,
) -> np.ndarray:
    """Normalize illumination/glare, contrast (CLAHE), denoise, and binarize for OCR."""
    gray = _ensure_grayscale(image)
    if apply_glare_reduction:
        gray = normalize_illumination_and_glare(gray)

    # Stretch dynamic range only when image is non-constant so blank inputs stay uniform
    if int(gray.max()) > int(gray.min()):
        normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    else:
        normalized = gray

    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE
    )
    enhanced = clahe.apply(normalized)

    denoised = cv2.bilateralFilter(
        enhanced,
        d=BILATERAL_D,
        sigmaColor=BILATERAL_SIGMA_COLOR,
        sigmaSpace=BILATERAL_SIGMA_SPACE,
    )

    if not apply_threshold:
        return denoised

    return cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        ADAPTIVE_THRESH_BLOCK_SIZE,
        ADAPTIVE_THRESH_C,
    )


def locate_and_deskew_mrz_roi(image: np.ndarray) -> tuple[np.ndarray, bool, float]:
    """Locate the MRZ strip using morphological operations and deskew it if tilted."""
    gray = _resize_to_min_width(_ensure_grayscale(image))
    h, w = gray.shape

    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 9))
    band_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 35))

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, rect_kernel)

    grad_x = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    grad_x = np.absolute(grad_x)
    max_val = float(np.max(grad_x))
    if max_val > 0:
        grad_x = (255.0 * (grad_x - float(np.min(grad_x))) / max_val).astype("uint8")
    else:
        grad_x = grad_x.astype("uint8")

    grad_x = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, rect_kernel)
    _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, band_kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_rect = None
    best_area = 0.0

    for cnt in contours:
        rect = cv2.minAreaRect(cnt)
        (_, cy), (rw, rh), _ = rect
        long_side = max(rw, rh)
        short_side = max(1.0, min(rw, rh))
        aspect = long_side / short_side
        width_coverage = long_side / float(w)
        area = long_side * short_side

        if width_coverage >= 0.35 and aspect >= 3.0 and cy >= h * 0.35 and area > best_area:
            best_area = area
            best_rect = rect

    if best_rect is None:
        return gray, False, 0.0

    (cx, cy), (rw, rh), angle = best_rect
    if rw < rh:
        rw, rh = rh, rw
        angle += 90.0

    if angle > 45.0:
        angle -= 90.0
    elif angle < -45.0:
        angle += 90.0

    if abs(angle) > 0.5:
        rot_matrix = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rotated = cv2.warpAffine(
            gray,
            rot_matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        rotated = gray
        angle = 0.0

    pad_x = int(rw * 0.04)
    pad_y = int(rh * 0.25)
    x1 = max(0, int(cx - rw / 2) - pad_x)
    y1 = max(0, int(cy - rh / 2) - pad_y)
    x2 = min(w, int(cx + rw / 2) + pad_x)
    y2 = min(h, int(cy + rh / 2) + pad_y)

    roi = rotated[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[0] < 20 or roi.shape[1] < 200:
        return gray, False, 0.0

    return roi, True, round(float(angle), 2)


def _parse_mrz_name(name_section: str) -> tuple[str, str]:
    """Split an MRZ name field (SURNAME<<GIVEN<NAMES) and fix OCR alpha misreads."""
    name_parts = name_section.split("<<", 1)
    surname = fix_mrz_alpha(name_parts[0].replace("<", " ")).strip()
    given_names = (
        fix_mrz_alpha(name_parts[1].replace("<", " ")).strip()
        if len(name_parts) > 1
        else ""
    )
    return surname, given_names


def _resolve_extended_doc_number(
    raw_doc_num: str, raw_check: str, optional_data: str
) -> tuple[str, str, str]:
    """Handle standard 9-char and extended >9-char TD1/TD2 document numbers."""
    if raw_check == "<":
        extra = optional_data.split("<", 1)[0]
        if len(extra) >= 2:
            full_doc_num = raw_doc_num + extra[:-1]
            return full_doc_num, full_doc_num, fix_mrz_digits(extra[-1])
    return raw_doc_num, raw_doc_num.replace("<", ""), fix_mrz_digits(raw_check)


def _format_checksum_result(valid: bool, calc: str, read: str) -> str:
    return "PASS" if valid else f"FAIL (calc {calc} vs read {read})"


def _build_mrz_result(
    *,
    mrz_format: str,
    mrz_lines: list[str],
    doc_type: str,
    issuing_country: str,
    surname: str,
    given_names: str,
    doc_num_for_checksum: str,
    display_doc_num: str,
    doc_num_check: str,
    nationality: str,
    dob: str,
    dob_check: str,
    sex: str,
    expiry: str,
    expiry_check: str,
    composite_input: str,
    composite_check: str,
    personal_number: Optional[str] = None,
    personal_check: Optional[str] = None,
    strict_composite: bool = False,
) -> dict:
    """Validate ICAO 9303 check digits, country codes, and dates; build MRZ payload."""
    calc_num_check = str(calculate_icao_check_digit(doc_num_for_checksum))
    calc_dob_check = str(calculate_icao_check_digit(dob))
    calc_exp_check = str(calculate_icao_check_digit(expiry))
    calc_composite_check = str(calculate_icao_check_digit(composite_input))

    num_valid = calc_num_check == doc_num_check
    dob_valid = calc_dob_check == dob_check
    exp_valid = calc_exp_check == expiry_check
    composite_valid = calc_composite_check == composite_check

    if personal_number is not None and personal_check is not None:
        calc_personal_check = str(calculate_icao_check_digit(personal_number))
        personal_valid = (
            True
            if personal_number == "<" * 14 and personal_check in ("<", "0")
            else calc_personal_check == personal_check
        )
        personal_status = _format_checksum_result(
            personal_valid, calc_personal_check, personal_check
        )
    else:
        personal_status = "N/A"

    core_valid = (
        num_valid
        and dob_valid
        and exp_valid
        and (composite_valid if strict_composite else True)
    )

    issuing_country_valid = validate_mrz_country_code(issuing_country)
    nationality_valid = validate_mrz_country_code(nationality)
    date_validation = validate_mrz_dates(dob, expiry)

    return {
        "mrz_format": mrz_format,
        "mrz_lines": mrz_lines,
        "extracted_fields": {
            "document_type": doc_type,
            "issuing_country": issuing_country,
            "surname": surname,
            "given_names": given_names,
            "document_number": display_doc_num,
            "nationality": nationality,
            "date_of_birth": dob,
            "sex": sex,
            "expiration_date": expiry,
        },
        "mrz_validation_results": {
            "document_number_checksum": _format_checksum_result(
                num_valid, calc_num_check, doc_num_check
            ),
            "dob_checksum": _format_checksum_result(
                dob_valid, calc_dob_check, dob_check
            ),
            "expiry_checksum": _format_checksum_result(
                exp_valid, calc_exp_check, expiry_check
            ),
            "personal_number_checksum": personal_status,
            "composite_checksum": _format_checksum_result(
                composite_valid, calc_composite_check, composite_check
            ),
            "issuing_country_valid": issuing_country_valid,
            "nationality_valid": nationality_valid,
            "mrz_checksum_status": "VALID" if core_valid else "CHECKSUM FAILED",
        },
        "date_validation": date_validation,
        "mrz_passed": core_valid,
    }


def detect_mrz_format(mrz_lines: list[str]) -> str:
    """Detect MRZ format (TD1: 3x30, TD2: 2x36, TD3: 2x44) by line count and length."""
    if len(mrz_lines) < 2:
        raise ValueError("At least 2 MRZ lines are required to detect MRZ format.")

    if len(mrz_lines) >= 3 and all(27 <= len(line) <= 33 for line in mrz_lines[-3:]):
        return "TD1"
    if all(40 <= len(line) <= 48 for line in mrz_lines[-2:]):
        return "TD3"
    if all(33 <= len(line) <= 39 for line in mrz_lines[-2:]):
        return "TD2"

    if len(mrz_lines) >= 3:
        avg_last_3 = sum(len(line) for line in mrz_lines[-3:]) / 3.0
        if avg_last_3 <= 33.0:
            return "TD1"

    avg_last_2 = sum(len(line) for line in mrz_lines[-2:]) / 2.0
    if avg_last_2 <= 39.5:
        return "TD2"
    return "TD3"


def parse_td1_mrz(mrz_lines: list[str], *, strict_composite: bool = False) -> dict:
    """Parse three-line TD1 ID card MRZ (3x30) and validate ICAO 9303 check digits."""
    if len(mrz_lines) < 3:
        raise ValueError("TD1 MRZ parsing requires 3 lines.")

    line1 = mrz_lines[-3].ljust(30, "<")[:30]
    line2 = mrz_lines[-2].ljust(30, "<")[:30]
    line3 = mrz_lines[-1].ljust(30, "<")[:30]

    doc_type = fix_mrz_alpha(line1[0:2].replace("<", ""))
    issuing_country = fix_mrz_alpha(line1[2:5].replace("<", ""))
    raw_doc_num = line1[5:14]
    raw_doc_check = line1[14]
    optional_data_1 = line1[15:30]

    doc_num_checksum_input, display_doc_num, doc_num_check = _resolve_extended_doc_number(
        raw_doc_num, raw_doc_check, optional_data_1
    )

    dob = fix_mrz_digits(line2[0:6])
    dob_check = fix_mrz_digits(line2[6])
    sex = _normalize_sex_marker(line2[7])
    expiry = fix_mrz_digits(line2[8:14])
    expiry_check = fix_mrz_digits(line2[14])
    nationality = fix_mrz_alpha(line2[15:18].replace("<", ""))
    optional_data_2 = line2[18:29]
    composite_check = fix_mrz_digits(line2[29])

    surname, given_names = _parse_mrz_name(line3)

    # TD1 composite covers line1[5:30] + line2[0:7] + line2[8:15] + line2[18:29]
    composite_doc_check = raw_doc_check if raw_doc_check == "<" else fix_mrz_digits(raw_doc_check)
    composite_input = (
        raw_doc_num
        + composite_doc_check
        + optional_data_1
        + dob
        + dob_check
        + expiry
        + expiry_check
        + optional_data_2
    )

    return _build_mrz_result(
        mrz_format="TD1",
        mrz_lines=[line1, line2, line3],
        doc_type=doc_type,
        issuing_country=issuing_country,
        surname=surname,
        given_names=given_names,
        doc_num_for_checksum=doc_num_checksum_input,
        display_doc_num=display_doc_num,
        doc_num_check=doc_num_check,
        nationality=nationality,
        dob=dob,
        dob_check=dob_check,
        sex=sex,
        expiry=expiry,
        expiry_check=expiry_check,
        composite_input=composite_input,
        composite_check=composite_check,
        strict_composite=strict_composite,
    )


def parse_td2_mrz(mrz_lines: list[str], *, strict_composite: bool = False) -> dict:
    """Parse two-line TD2 travel document MRZ (2x36) and validate ICAO 9303 check digits."""
    if len(mrz_lines) < 2:
        raise ValueError("TD2 MRZ parsing requires 2 lines.")

    line1 = mrz_lines[-2].ljust(36, "<")[:36]
    line2 = mrz_lines[-1].ljust(36, "<")[:36]

    doc_type = fix_mrz_alpha(line1[0:2].replace("<", ""))
    issuing_country = fix_mrz_alpha(line1[2:5].replace("<", ""))
    surname, given_names = _parse_mrz_name(line1[5:36])

    raw_doc_num = line2[0:9]
    raw_doc_check = line2[9]
    nationality = fix_mrz_alpha(line2[10:13].replace("<", ""))
    dob = fix_mrz_digits(line2[13:19])
    dob_check = fix_mrz_digits(line2[19])
    sex = _normalize_sex_marker(line2[20])
    expiry = fix_mrz_digits(line2[21:27])
    expiry_check = fix_mrz_digits(line2[27])
    optional_data = line2[28:35]
    composite_check = fix_mrz_digits(line2[35])

    doc_num_checksum_input, display_doc_num, doc_num_check = _resolve_extended_doc_number(
        raw_doc_num, raw_doc_check, optional_data
    )

    # TD2 composite covers line2[0:10] + line2[13:20] + line2[21:35]
    composite_doc_check = raw_doc_check if raw_doc_check == "<" else fix_mrz_digits(raw_doc_check)
    composite_input = (
        raw_doc_num
        + composite_doc_check
        + dob
        + dob_check
        + expiry
        + expiry_check
        + optional_data
    )

    return _build_mrz_result(
        mrz_format="TD2",
        mrz_lines=[line1, line2],
        doc_type=doc_type,
        issuing_country=issuing_country,
        surname=surname,
        given_names=given_names,
        doc_num_for_checksum=doc_num_checksum_input,
        display_doc_num=display_doc_num,
        doc_num_check=doc_num_check,
        nationality=nationality,
        dob=dob,
        dob_check=dob_check,
        sex=sex,
        expiry=expiry,
        expiry_check=expiry_check,
        composite_input=composite_input,
        composite_check=composite_check,
        strict_composite=strict_composite,
    )


def parse_td3_mrz(mrz_lines: list[str], *, strict_composite: bool = False) -> dict:
    """Parse two-line TD3 passport MRZ (2x44) and validate ICAO 9303 check digits."""
    if len(mrz_lines) < 2:
        raise ValueError("TD3 MRZ parsing requires 2 lines.")

    line1 = mrz_lines[-2].ljust(44, "<")[:44]
    line2 = mrz_lines[-1].ljust(44, "<")[:44]

    doc_type = fix_mrz_alpha(line1[0:2].replace("<", ""))
    issuing_country = fix_mrz_alpha(line1[2:5].replace("<", ""))
    surname, given_names = _parse_mrz_name(line1[5:44])

    raw_doc_num = line2[0:9]
    doc_num_check = fix_mrz_digits(line2[9])
    nationality = fix_mrz_alpha(line2[10:13].replace("<", ""))
    dob = fix_mrz_digits(line2[13:19])
    dob_check = fix_mrz_digits(line2[19])
    sex = _normalize_sex_marker(line2[20])
    expiry = fix_mrz_digits(line2[21:27])
    expiry_check = fix_mrz_digits(line2[27])
    personal_number = line2[28:42]
    personal_check = fix_mrz_digits(line2[42])
    composite_check = fix_mrz_digits(line2[43])

    # Composite input covers document number + check, DOB + check, expiry + personal + check
    composite_input = (
        raw_doc_num
        + doc_num_check
        + dob
        + dob_check
        + expiry
        + expiry_check
        + personal_number
        + personal_check
    )

    return _build_mrz_result(
        mrz_format="TD3",
        mrz_lines=[line1, line2],
        doc_type=doc_type,
        issuing_country=issuing_country,
        surname=surname,
        given_names=given_names,
        doc_num_for_checksum=raw_doc_num,
        display_doc_num=raw_doc_num.replace("<", ""),
        doc_num_check=doc_num_check,
        nationality=nationality,
        dob=dob,
        dob_check=dob_check,
        sex=sex,
        expiry=expiry,
        expiry_check=expiry_check,
        composite_input=composite_input,
        composite_check=composite_check,
        personal_number=personal_number,
        personal_check=personal_check,
        strict_composite=strict_composite,
    )


def parse_mrz(mrz_lines: list[str], *, strict_composite: bool = False) -> dict:
    """Detect MRZ format (TD1, TD2, or TD3) and parse with ICAO 9303 validation."""
    mrz_format = detect_mrz_format(mrz_lines)
    if mrz_format == "TD1":
        return parse_td1_mrz(mrz_lines, strict_composite=strict_composite)
    if mrz_format == "TD2":
        return parse_td2_mrz(mrz_lines, strict_composite=strict_composite)
    return parse_td3_mrz(mrz_lines, strict_composite=strict_composite)


def analyze_error_level(
    image_bytes: bytes,
    quality: int = 95,
    *,
    include_heatmap: bool = False,
) -> dict:
    """Run Error Level Analysis (ELA) to detect localized JPEG recompression anomalies."""
    return analyze_error_level_with_heatmap(
        image_bytes,
        quality=quality,
        include_heatmap=include_heatmap,
    )


def check_image_quality(image: np.ndarray) -> dict:
    """Evaluate image resolution and sharpness using calibrated Laplacian variance."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Normalize width to 1000px for blur measurement so high-res phone photos compare fairly
    if width > 0 and width != 1000:
        norm_gray = cv2.resize(gray, (1000, max(1, int(height * (1000.0 / width)))))
    else:
        norm_gray = gray

    blur_score = float(cv2.Laplacian(norm_gray, cv2.CV_64F).var())
    low_resolution = width < MIN_DOC_WIDTH or height < MIN_DOC_HEIGHT
    is_blurry = blur_score < BLUR_VARIANCE_THRESHOLD

    glare_ratio = float(np.count_nonzero(gray >= 248)) / float(gray.size)
    has_glare = float(np.median(gray)) < 235.0 and glare_ratio > 0.03

    border_strips = [
        norm_gray[:4, :],
        norm_gray[-4:, :],
        norm_gray[:, :4],
        norm_gray[:, -4:],
    ]
    clipped_sides = sum(1 for strip in border_strips if float(np.mean(strip < 80)) > 0.12)
    cropped_edges = clipped_sides >= 2

    warnings = []
    if low_resolution:
        warnings.append(
            f"Low resolution ({width}x{height}); minimum recommended is {MIN_DOC_WIDTH}x{MIN_DOC_HEIGHT}."
        )
    if is_blurry:
        warnings.append(
            f"Image appears blurry (sharpness {blur_score:.1f} < {BLUR_VARIANCE_THRESHOLD})."
        )
    if has_glare:
        warnings.append(
            f"Specular glare detected ({glare_ratio * 100:.1f}% hotspot area); recapture without flash."
        )
    if cropped_edges:
        warnings.append(
            "Document edges appear clipped; ensure all four corners are visible."
        )

    return {
        "width": int(width),
        "height": int(height),
        "sharpness_score": round(blur_score, 2),
        "blur_threshold": BLUR_VARIANCE_THRESHOLD,
        "low_resolution": low_resolution,
        "is_blurry": is_blurry,
        "glare_ratio": round(glare_ratio, 4),
        "has_glare": has_glare,
        "cropped_edges": cropped_edges,
        "warnings": warnings,
        "quality_status": "PASS"
        if not (low_resolution or is_blurry or has_glare or cropped_edges)
        else "LOW QUALITY",
    }


ID_NUMBER_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "national_id": [
        ("alpha2_digits", re.compile(r"^[A-Z]{2}\d{6,10}$")),
        ("digits_12", re.compile(r"^\d{12}$")),
        ("alpha1_digits", re.compile(r"^[A-Z]\d{7,9}$")),
    ],
    "driver_license": [
        ("state_dl", re.compile(r"^[A-Z]{2}\d{2}[A-Z0-9]{6,12}$")),
        ("alpha_digits_dl", re.compile(r"^[A-Z]{1,3}\d{6,12}$")),
    ],
    "visa": [
        ("visa_alnum", re.compile(r"^[A-Z]{1,2}\d{7,8}$")),
        ("visa_numeric", re.compile(r"^\d{8,9}$")),
    ],
    "generic": [
        ("alnum_with_digit", re.compile(r"^(?=.*\d)[A-Z0-9]{6,16}$")),
    ],
}


def validate_non_mrz_id_numbers(
    candidate_ids: list[str], subtype: str = "auto"
) -> dict:
    """Validate extracted non-MRZ ID numbers against modular regex patterns per subtype."""
    normalized_subtype = subtype.strip().lower() if subtype else "auto"
    if normalized_subtype == "auto":
        subtypes_to_check = ["national_id", "driver_license", "visa"]
    elif normalized_subtype in ID_NUMBER_PATTERNS:
        subtypes_to_check = [normalized_subtype]
    else:
        subtypes_to_check = ["generic"]

    matched_patterns: list[dict[str, str]] = []
    for raw_id in candidate_ids:
        cleaned = re.sub(r"[\s-]+", "", raw_id.upper())
        for sub in subtypes_to_check:
            for pattern_name, pattern in ID_NUMBER_PATTERNS[sub]:
                if pattern.match(cleaned):
                    matched_patterns.append(
                        {
                            "id_number": raw_id,
                            "subtype": sub,
                            "pattern_name": pattern_name,
                        }
                    )
                    break

    return {
        "id_format_valid": len(matched_patterns) > 0,
        "matched_patterns": matched_patterns,
        "checked_candidates": len(candidate_ids),
    }


def extract_non_mrz_fields(raw_text: str) -> dict:
    """Extract basic structured candidates (dates, ID numbers, lines) from non-MRZ OCR text."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    date_matches = re.findall(
        r"\b(?:\d{2}[/-]\d{2}[/-]\d{4}|\d{4}[/-]\d{2}[/-]\d{2})\b", raw_text
    )
    id_matches = re.findall(r"\b[A-Z0-9]{6,16}\b", raw_text.upper())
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


def _ocr_to_str(image: np.ndarray, config: str) -> str:
    """Run Tesseract OCR and return text as a string."""
    result = pytesseract.image_to_string(image, config=config)
    if isinstance(result, bytes):
        return result.decode("utf-8", errors="ignore")
    return result if isinstance(result, str) else str(result)


def _extract_mrz_lines(ocr_text: str) -> list[str]:
    """Clean OCR output into MRZ candidate lines, splitting merged lines and trimming border noise."""
    lines: list[str] = []
    for raw_line in ocr_text.splitlines():
        cleaned = re.sub(r"[^A-Z0-9<]", "", raw_line.strip().upper())
        if "<" not in cleaned or len(cleaned) < 20:
            continue

        # Trim 1-2 stray border characters before standard MRZ header markers (P<, I<, A<, C<, V<)
        header_match = re.match(r"^[A-Z0-9]{1,2}([PIACV]<[A-Z0-9<]{18,})$", cleaned)
        if header_match:
            cleaned = header_match.group(1)

        # Split accidentally merged 2-line TD3 (84-88 chars), 2-line TD2 (70-74 chars), or 3-line TD1 (89-93 chars)
        if 89 <= len(cleaned) <= 93 and cleaned.startswith(("I<", "A<", "C<")):
            lines.extend([cleaned[0:30], cleaned[30:60], cleaned[60:90]])
        elif 84 <= len(cleaned) <= 92:
            lines.extend([cleaned[0:44], cleaned[44:88]])
        elif 70 <= len(cleaned) <= 76:
            lines.extend([cleaned[0:36], cleaned[36:72]])
        else:
            lines.append(cleaned)

    return lines


@app.get("/")
@app.get("/health")
def health_check():
    tesseract_cmd = TESSERACT_PATH or configure_tesseract()
    tesseract_ver = None
    if tesseract_cmd:
        try:
            tesseract_ver = str(pytesseract.get_tesseract_version())
        except Exception:
            tesseract_ver = None

    return {
        "status": "ok",
        "tesseract_available": tesseract_cmd is not None,
        "tesseract_path": tesseract_cmd,
        "tesseract_version": tesseract_ver,
        "ocr_config": MRZ_OCR_CONFIG,
        "opencv_version": cv2.__version__,
    }


def _format_mrz_date_variants(yymmdd: str) -> list[str]:
    """Build common visual date representations (YYMMDD, DD/MM/YYYY, YYYY-MM-DD) for VIZ matching."""
    if len(yymmdd) != 6 or not yymmdd.isdigit():
        return []
    yy, mm, dd = yymmdd[0:2], yymmdd[2:4], yymmdd[4:6]
    return [
        yymmdd,
        f"{dd}{mm}{yy}",
        f"{dd}/{mm}/",
        f"{dd}-{mm}-",
        f"-{mm}-{dd}",
        f"{dd}.{mm}.",
    ]


def cross_verify_mrz_with_viz(image: np.ndarray, mrz_fields: dict) -> dict:
    """Cross-check MRZ document number and dates against upper Visual Inspection Zone OCR."""
    h, w = image.shape[:2]
    viz_crop = image[0 : max(1, int(h * 0.68)), 0:w]
    viz_gray = _resize_to_min_width(_ensure_grayscale(viz_crop))
    viz_prep = preprocess_for_ocr(viz_gray)
    viz_text = _ocr_to_str(viz_prep, config=NON_MRZ_OCR_CONFIG).upper()
    viz_compact = re.sub(r"[^A-Z0-9]", "", viz_text)

    if not viz_compact:
        return {
            "viz_checked": False,
            "document_number_matched": False,
            "dob_matched": False,
            "expiry_matched": False,
            "cross_check_status": "NO VIZ TEXT",
        }

    doc_num = re.sub(r"[^A-Z0-9]", "", str(mrz_fields.get("document_number", "")).upper())
    doc_matched = bool(doc_num) and doc_num in viz_compact

    dob_variants = _format_mrz_date_variants(str(mrz_fields.get("date_of_birth", "")))
    dob_matched = any(v in viz_text or v in viz_compact for v in dob_variants)

    exp_variants = _format_mrz_date_variants(str(mrz_fields.get("expiration_date", "")))
    exp_matched = any(v in viz_text or v in viz_compact for v in exp_variants)

    matches = sum([doc_matched, dob_matched, exp_matched])
    if matches == 3:
        status = "MATCH"
    elif matches >= 1:
        status = "PARTIAL"
    else:
        status = "MISMATCH"

    return {
        "viz_checked": True,
        "document_number_matched": doc_matched,
        "dob_matched": dob_matched,
        "expiry_matched": exp_matched,
        "cross_check_status": status,
    }


@app.post("/api/v1/verify-mrz")
async def verify_passport_mrz(
    file: UploadFile = File(...),
    flag_expired: bool = Query(default=False),
    strict_composite: bool = Query(default=False),
    cross_check_viz: bool = Query(default=False),
    include_ela_heatmap: bool = Query(default=False),
):
    """Extract passport MRZ (with ROI deskewing), verify ICAO 9303 check digits, and run forensics."""
    contents = await file.read()
    image = _decode_image_or_400(contents)
    ela_results = analyze_error_level(contents, include_heatmap=include_ela_heatmap)
    metadata_results = inspect_image_metadata(contents)
    quality_results = check_image_quality(image)

    _require_tesseract()

    roi_gray, roi_detected, deskew_angle = locate_and_deskew_mrz_roi(image)
    preprocessed_roi = preprocess_for_ocr(roi_gray)
    raw_ocr_text = _ocr_to_str(preprocessed_roi, config=MRZ_OCR_CONFIG)
    mrz_lines = _extract_mrz_lines(raw_ocr_text)

    # Fall back to full-image OCR if ROI extraction missed lines (including clipped 3-line TD1)
    needs_fallback = len(mrz_lines) < 2 or (
        len(mrz_lines) == 2 and all(len(line) <= 32 for line in mrz_lines)
    )
    if needs_fallback and roi_detected:
        full_gray = _resize_to_min_width(_ensure_grayscale(image))
        preprocessed_full = preprocess_for_ocr(full_gray)
        fallback_ocr_text = _ocr_to_str(preprocessed_full, config=MRZ_OCR_CONFIG)
        fallback_lines = _extract_mrz_lines(fallback_ocr_text)
        if len(fallback_lines) >= len(mrz_lines):
            raw_ocr_text = fallback_ocr_text
            mrz_lines = fallback_lines

    if len(mrz_lines) < 2:
        fail_payload = {
            "success": False,
            "document_mode": "mrz",
            "message": "MRZ lines could not be extracted from the image.",
            "mrz_roi_detected": roi_detected,
            "deskew_angle_deg": deskew_angle,
            "image_quality": quality_results,
            "ela_image_forensics": ela_results,
            "metadata_forensics": metadata_results,
            "raw_text_detected": raw_ocr_text,
        }
        try:
            record_verification(
                document_mode="mrz",
                image_bytes=contents,
                overall_status="EXTRACTION_FAILED",
                summary={"message": fail_payload["message"]},
            )
        except Exception:
            pass
        return fail_payload

    parsed = parse_mrz(mrz_lines, strict_composite=strict_composite)
    viz_cross_check = (
        cross_verify_mrz_with_viz(image, parsed["extracted_fields"])
        if cross_check_viz
        else {"viz_checked": False, "cross_check_status": "SKIPPED"}
    )
    date_val = parsed["date_validation"]
    expiry_ok = True if not flag_expired else not date_val["is_expired"]
    overall_passed = (
        parsed["mrz_passed"]
        and not ela_results["ela_tamper_detected"]
        and not metadata_results["editor_detected"]
        and date_val["dates_syntactically_valid"]
        and expiry_ok
    )
    integrity_status = "PASS" if overall_passed else "FLAGGED"

    try:
        record_verification(
            document_mode="mrz",
            image_bytes=contents,
            overall_status=integrity_status,
            mrz_format=parsed["mrz_format"],
            summary={
                "mrz_checksum_status": parsed["mrz_validation_results"]["mrz_checksum_status"],
                "ela_status": ela_results["ela_status"],
                "metadata_status": metadata_results["metadata_status"],
                "date_status": date_val["date_status"],
            },
        )
    except Exception:
        pass

    return {
        "success": True,
        "document_mode": "mrz",
        "mrz_format": parsed["mrz_format"],
        "mrz_roi_detected": roi_detected,
        "deskew_angle_deg": deskew_angle,
        "mrz_lines_detected": parsed["mrz_lines"],
        "extracted_fields": parsed["extracted_fields"],
        "mrz_validation_results": parsed["mrz_validation_results"],
        "date_validation": date_val,
        "viz_cross_check": viz_cross_check,
        "image_quality": quality_results,
        "ela_image_forensics": ela_results,
        "metadata_forensics": metadata_results,
        "overall_document_integrity": integrity_status,
    }


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 polygon points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def locate_and_deskew_document_roi(
    image: np.ndarray,
) -> tuple[np.ndarray, bool, float]:
    """Detect card/document boundary via contours, perspective-warp/deskew it, or fall back."""
    gray = _ensure_grayscale(image)
    h, w = gray.shape
    total_area = float(h * w)
    if total_area <= 0:
        return _resize_to_min_width(gray), False, 0.0

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    best_cnt = None
    for cnt in contours:
        area_ratio = cv2.contourArea(cnt) / total_area
        if 0.15 <= area_ratio <= 0.95:
            best_cnt = cnt
            break

    if best_cnt is None:
        return _resize_to_min_width(gray), False, 0.0

    peri = cv2.arcLength(best_cnt, True)
    approx = cv2.approxPolyDP(best_cnt, 0.02 * peri, True)

    if len(approx) == 4:
        ordered = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
        tl, tr, br, bl = ordered
        width_top = float(np.linalg.norm(tr - tl))
        width_bot = float(np.linalg.norm(br - bl))
        max_w = max(int(width_top), int(width_bot))
        height_left = float(np.linalg.norm(bl - tl))
        height_right = float(np.linalg.norm(br - tr))
        max_h = max(int(height_left), int(height_right))

        if max_w >= 100 and max_h >= 60:
            dst = np.array(
                [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
                dtype=np.float32,
            )
            matrix = cv2.getPerspectiveTransform(ordered, dst)
            warped = cv2.warpPerspective(
                gray, matrix, (max_w, max_h), flags=cv2.INTER_CUBIC
            )
            angle = float(np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0])))
            return _resize_to_min_width(warped), True, round(angle, 2)

    (cx, cy), (rw, rh), angle = cv2.minAreaRect(best_cnt)
    if rw < rh:
        rw, rh = rh, rw
        angle += 90.0
    if angle > 45.0:
        angle -= 90.0
    elif angle < -45.0:
        angle += 90.0

    if abs(angle) > 0.5:
        rot_matrix = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rotated = cv2.warpAffine(
            gray, rot_matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
    else:
        rotated = gray
        angle = 0.0

    x1 = max(0, int(cx - rw / 2))
    y1 = max(0, int(cy - rh / 2))
    x2 = min(w, int(cx + rw / 2))
    y2 = min(h, int(cy + rh / 2))
    cropped = rotated[y1:y2, x1:x2]
    if cropped.size == 0 or cropped.shape[0] < 60 or cropped.shape[1] < 100:
        return _resize_to_min_width(gray), False, 0.0

    return _resize_to_min_width(cropped), True, round(float(angle), 2)


@app.post("/api/v1/verify-non-mrz")
async def verify_non_mrz_document(
    file: UploadFile = File(...),
    document_subtype: str = Query(default="auto"),
    flag_expired: bool = Query(default=False),
    include_ela_heatmap: bool = Query(default=False),
):
    """Inspect a non-MRZ document (ID card, driver license, visa) with ROI crop, classification, ID validation, OCR, and forensics."""
    contents = await file.read()
    image = _decode_image_or_400(contents)
    ela_results = analyze_error_level(contents, include_heatmap=include_ela_heatmap)
    metadata_results = inspect_image_metadata(contents)
    quality_results = check_image_quality(image)

    _require_tesseract()

    doc_gray, doc_roi_detected, deskew_angle = locate_and_deskew_document_roi(image)
    preprocessed = preprocess_for_ocr(doc_gray)
    raw_ocr_text = _ocr_to_str(preprocessed, config=NON_MRZ_OCR_CONFIG)
    extracted = extract_non_mrz_fields(raw_ocr_text)
    classification = classify_non_mrz_document(raw_ocr_text)
    structured = extract_structured_non_mrz_fields(raw_ocr_text)
    date_val = validate_non_mrz_dates(structured)
    ocr_conf = compute_ocr_confidence(preprocessed, config=NON_MRZ_OCR_CONFIG)

    if extracted["line_count"] == 0 and doc_roi_detected:
        full_gray = _resize_to_min_width(_ensure_grayscale(image))
        fallback_text = _ocr_to_str(
            preprocess_for_ocr(full_gray), config=NON_MRZ_OCR_CONFIG
        )
        fallback_extracted = extract_non_mrz_fields(fallback_text)
        if fallback_extracted["line_count"] > 0:
            extracted = fallback_extracted

    id_validation = validate_non_mrz_id_numbers(
        extracted["candidate_id_numbers"], subtype=document_subtype
    )

    has_text = extracted["line_count"] > 0
    expiry_ok = True if not flag_expired else not date_val["is_expired"]
    overall_passed = (
        has_text
        and not ela_results["ela_tamper_detected"]
        and not metadata_results["editor_detected"]
        and date_val["dates_valid"]
        and expiry_ok
    )
    integrity_status = "PASS" if overall_passed else "FLAGGED"

    try:
        record_verification(
            document_mode="non_mrz",
            image_bytes=contents,
            overall_status=integrity_status,
            summary={
                "line_count": extracted["line_count"],
                "document_subtype": classification["document_subtype"],
                "ela_status": ela_results["ela_status"],
                "metadata_status": metadata_results["metadata_status"],
                "date_status": date_val["date_status"],
            },
        )
    except Exception:
        pass

    return {
        "success": has_text,
        "document_mode": "non_mrz",
        "document_roi_detected": doc_roi_detected,
        "deskew_angle_deg": deskew_angle,
        "document_subtype": classification["document_subtype"],
        "classification_confidence": classification["classification_confidence"],
        "id_format_valid": id_validation["id_format_valid"],
        "id_validation": id_validation,
        "extracted_fields": extracted,
        "structured_fields": structured,
        "date_validation": date_val,
        "ocr_confidence": ocr_conf,
        "image_quality": quality_results,
        "ela_image_forensics": ela_results,
        "metadata_forensics": metadata_results,
        "overall_document_integrity": integrity_status,
    }


@app.get("/api/v1/history")
def get_verification_history(limit: int = Query(default=50, ge=1, le=500)):
    """Return recent verification audit log entries from the local SQLite database."""
    entries = fetch_verification_history(limit=limit)
    return {"count": len(entries), "entries": entries}

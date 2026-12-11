"""Offline non-MRZ document classification, structured field extraction, date normalization, and OCR confidence."""

import re
from datetime import date, datetime
from typing import Optional

import numpy as np
import pytesseract

SUBTYPE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Driver License": (
        "DRIVER LICENSE",
        "DRIVING LICENCE",
        "DRIVER'S LICENSE",
        "DL NO",
        "LICENSE NO",
        "LICENCE NO",
        "CLASS",
        "VEHICLE",
    ),
    "Visa": (
        "VISA",
        "ENTRY",
        "NUMBER OF ENTRIES",
        "VISA TYPE",
        "DURATION OF STAY",
        "MULTIPLE",
    ),
    "National ID": (
        "NATIONAL IDENTITY",
        "IDENTITY CARD",
        "NATIONAL ID",
        "CITIZENSHIP",
        "ID CARD",
        "IDENTIFICATION CARD",
        "ID NUMBER",
    ),
}


def classify_non_mrz_document(raw_text: str) -> dict:
    """Classify a non-MRZ document into National ID, Driver License, Visa, or Generic Document."""
    upper_text = raw_text.upper()
    best_subtype = "Generic Document"
    best_hits = 0

    for subtype, keywords in SUBTYPE_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in upper_text)
        if hits > best_hits:
            best_hits = hits
            best_subtype = subtype

    if best_hits == 0:
        confidence = 0.25
    else:
        confidence = min(0.98, round(0.55 + best_hits * 0.15, 2))

    return {
        "document_subtype": best_subtype,
        "classification_confidence": confidence,
    }


def extract_structured_non_mrz_fields(raw_text: str) -> dict:
    """Extract labeled fields (name, document number, DOB, issue/expiry dates) from OCR text."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    joined = "\n".join(lines)

    name_match = re.search(
        r"(?:FULL\s+NAME|NAME|HOLDER)\s*[:\-]\s*([A-Z][A-Z .'-]{1,60})",
        joined,
        flags=re.IGNORECASE,
    )
    doc_match = re.search(
        r"(?:ID\s*(?:NO|NUMBER)|LICENSE\s*(?:NO|NUMBER)|DL\s*NO|VISA\s*(?:NO|NUMBER)|DOCUMENT\s*(?:NO|NUMBER))\s*[:\-]\s*([A-Z0-9-]{5,20})",
        joined,
        flags=re.IGNORECASE,
    )
    dob_match = re.search(
        r"(?:DOB|DATE\s+OF\s+BIRTH|BIRTH\s*DATE)\s*[:\-]\s*(\d{2,4}[/-]\d{2}[/-]\d{2,4})",
        joined,
        flags=re.IGNORECASE,
    )
    issue_match = re.search(
        r"(?:ISSUE\s*DATE|ISSUED|DATE\s+OF\s+ISSUE)\s*[:\-]\s*(\d{2,4}[/-]\d{2}[/-]\d{2,4})",
        joined,
        flags=re.IGNORECASE,
    )
    expiry_match = re.search(
        r"(?:EXPIRY|EXPIRATION(?:\s*DATE)?|VALID\s*UNTIL|EXP)\s*[:\-]\s*(\d{2,4}[/-]\d{2}[/-]\d{2,4})",
        joined,
        flags=re.IGNORECASE,
    )

    return {
        "full_name": name_match.group(1).strip() if name_match else None,
        "document_number": doc_match.group(1).strip().upper() if doc_match else None,
        "date_of_birth": dob_match.group(1).strip() if dob_match else None,
        "issue_date": issue_match.group(1).strip() if issue_match else None,
        "expiration_date": expiry_match.group(1).strip() if expiry_match else None,
    }


def normalize_non_mrz_date(raw_date: Optional[str]) -> Optional[str]:
    """Normalize common non-MRZ date strings into ISO YYYY-MM-DD, or return None if invalid."""
    if not raw_date:
        return None
    cleaned = raw_date.strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y", "%m-%d-%Y"):
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def validate_non_mrz_dates(
    structured_fields: dict,
    *,
    reference_date: Optional[date] = None,
) -> dict:
    """Validate normalized non-MRZ DOB, issue date, and expiration date."""
    ref = reference_date or date.today()
    warnings: list[str] = []

    raw_dob = structured_fields.get("date_of_birth")
    raw_issue = structured_fields.get("issue_date")
    raw_exp = structured_fields.get("expiration_date")

    dob_iso = normalize_non_mrz_date(raw_dob)
    issue_iso = normalize_non_mrz_date(raw_issue)
    exp_iso = normalize_non_mrz_date(raw_exp)

    dates_valid = True
    is_expired = False

    if raw_dob and dob_iso is None:
        dates_valid = False
        warnings.append(f"Unrecognized date of birth format: '{raw_dob}'.")
    elif dob_iso is not None and date.fromisoformat(dob_iso) > ref:
        dates_valid = False
        warnings.append(f"Date of birth ({dob_iso}) is in the future.")

    if raw_issue and issue_iso is None:
        dates_valid = False
        warnings.append(f"Unrecognized issue date format: '{raw_issue}'.")

    if raw_exp and exp_iso is None:
        dates_valid = False
        warnings.append(f"Unrecognized expiration date format: '{raw_exp}'.")
    elif exp_iso is not None:
        exp_dt = date.fromisoformat(exp_iso)
        if exp_dt < ref:
            is_expired = True
            warnings.append(f"Document expired on {exp_iso}.")
        if issue_iso is not None and exp_dt <= date.fromisoformat(issue_iso):
            dates_valid = False
            warnings.append("Expiration date is on or before issue date.")

    if not dates_valid:
        date_status = "INVALID"
    elif is_expired:
        date_status = "EXPIRED"
    elif dob_iso or issue_iso or exp_iso:
        date_status = "VALID"
    else:
        date_status = "NOT FOUND"

    return {
        "dob_iso": dob_iso,
        "issue_date_iso": issue_iso,
        "expiration_iso": exp_iso,
        "is_expired": is_expired,
        "dates_valid": dates_valid,
        "date_status": date_status,
        "warnings": warnings,
    }


def compute_ocr_confidence(
    image: np.ndarray,
    *,
    config: str,
    low_threshold: float = 60.0,
) -> dict:
    """Compute mean OCR word confidence using pytesseract.image_to_data."""
    try:
        data = pytesseract.image_to_data(
            image, config=config, output_type=pytesseract.Output.DICT
        )
    except Exception:
        return {
            "available": False,
            "mean_confidence": None,
            "word_count": 0,
            "low_confidence": False,
        }

    texts = data.get("text", [])
    confs = data.get("conf", [])
    scores: list[float] = []
    for txt, conf in zip(texts, confs):
        if not str(txt).strip():
            continue
        try:
            val = float(conf)
        except (TypeError, ValueError):
            continue
        if val >= 0.0:
            scores.append(val)

    if not scores:
        return {
            "available": True,
            "mean_confidence": 0.0,
            "word_count": 0,
            "low_confidence": True,
        }

    mean_conf = round(sum(scores) / len(scores), 2)
    return {
        "available": True,
        "mean_confidence": mean_conf,
        "word_count": len(scores),
        "low_confidence": mean_conf < low_threshold,
    }

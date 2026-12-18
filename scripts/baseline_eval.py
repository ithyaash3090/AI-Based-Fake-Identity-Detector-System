"""Week 1 accuracy and latency baseline evaluator for MRZ extraction and face matching."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import face_utils  # noqa: E402
import main  # noqa: E402

MRZ_FIELD_KEYS = (
    "document_type",
    "issuing_country",
    "surname",
    "given_names",
    "document_number",
    "nationality",
    "date_of_birth",
    "sex",
    "expiration_date",
)


def _render_mrz_image(
    mrz_lines: list[str],
    *,
    header: str = "TRAVEL DOCUMENT",
    angle_deg: float = 0.0,
    uneven_lighting: bool = False,
) -> np.ndarray:
    """Render a synthetic document image containing the supplied MRZ lines."""
    img = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, header, (50, 80), font, 1.0, (0, 0, 0), 2)

    start_y = 430 if len(mrz_lines) == 3 else 475
    font_scale = 0.72 if len(mrz_lines[0]) >= 40 else 0.85
    for idx, line in enumerate(mrz_lines):
        cv2.putText(
            img, line, (40, start_y + idx * 45), font, font_scale, (0, 0, 0), 2
        )

    if abs(angle_deg) > 0.0:
        rot = cv2.getRotationMatrix2D((500, 300), angle_deg, 1.0)
        img = cv2.warpAffine(img, rot, (1000, 600), borderValue=(255, 255, 255))

    if uneven_lighting:
        gradient = np.linspace(0.45, 1.0, 1000, dtype=np.float32)[None, :, None]
        img = np.clip(img.astype(np.float32) * gradient, 0, 255).astype(np.uint8)

    return img


def build_default_mrz_cases() -> list[dict[str, Any]]:
    """Build deterministic TD1, TD2, and TD3 synthetic test cases with ground truth."""
    td3_lines = [
        "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
        "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02",
    ]
    td3_expected = {
        "document_type": "P",
        "issuing_country": "IND",
        "surname": "DEMO",
        "given_names": "NAME",
        "document_number": "J1234567",
        "nationality": "IND",
        "date_of_birth": "900101",
        "sex": "M",
        "expiration_date": "300101",
    }

    td1_lines = [
        "I<UTOD231458907<<<<<<<<<<<<<<<",
        "7408122F1204159UTO<<<<<<<<<<<6",
        "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
    ]
    td1_expected = {
        "document_type": "I",
        "issuing_country": "UTO",
        "surname": "ERIKSSON",
        "given_names": "ANNA MARIA",
        "document_number": "D23145890",
        "nationality": "UTO",
        "date_of_birth": "740812",
        "sex": "F",
        "expiration_date": "120415",
    }

    td2_lines = [
        "I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<",
        "D231458907UTO7408122F1204159<<<<<<<6",
    ]

    return [
        {
            "name": "td3_clean",
            "expected_format": "TD3",
            "image": _render_mrz_image(td3_lines, header="PASSPORT"),
            "ground_truth_lines": td3_lines,
            "expected_fields": td3_expected,
        },
        {
            "name": "td3_tilted_uneven",
            "expected_format": "TD3",
            "image": _render_mrz_image(
                td3_lines, header="PASSPORT", angle_deg=6.0, uneven_lighting=True
            ),
            "ground_truth_lines": td3_lines,
            "expected_fields": td3_expected,
        },
        {
            "name": "td1_clean",
            "expected_format": "TD1",
            "image": _render_mrz_image(td1_lines, header="NATIONAL ID CARD"),
            "ground_truth_lines": td1_lines,
            "expected_fields": td1_expected,
        },
        {
            "name": "td1_uneven_lighting",
            "expected_format": "TD1",
            "image": _render_mrz_image(
                td1_lines, header="NATIONAL ID CARD", uneven_lighting=True
            ),
            "ground_truth_lines": td1_lines,
            "expected_fields": td1_expected,
        },
        {
            "name": "td2_clean",
            "expected_format": "TD2",
            "image": _render_mrz_image(td2_lines, header="TRAVEL DOCUMENT"),
            "ground_truth_lines": td2_lines,
            "expected_fields": td1_expected,
        },
    ]


def build_default_face_cases() -> list[dict[str, Any]]:
    """Build default no-face document guard cases when no local face dataset is supplied."""
    blank_doc = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    cv2.putText(
        blank_doc,
        "TEXT ONLY DOCUMENT",
        (100, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 0),
        2,
    )
    cam_img = np.ones((300, 300, 3), dtype=np.uint8) * 200
    return [
        {
            "name": "text_only_no_face_guard",
            "doc_image": blank_doc,
            "ref_image": cam_img,
            "expect_face_found": False,
            "expected_match": False,
        }
    ]


def load_manifest_cases(
    manifest_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load MRZ and face evaluation cases from a local JSON manifest."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent

    mrz_cases: list[dict[str, Any]] = []
    for item in data.get("mrz_cases", []):
        img_path = base_dir / item["image_path"]
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Could not load MRZ image: {img_path}")
        mrz_cases.append(
            {
                "name": item.get("name", img_path.name),
                "expected_format": item.get("expected_format"),
                "image": img,
                "ground_truth_lines": item.get("ground_truth_lines"),
                "expected_fields": item.get("expected_fields", {}),
            }
        )

    face_cases: list[dict[str, Any]] = []
    for item in data.get("face_cases", []):
        doc_path = base_dir / item["doc_path"]
        ref_path = base_dir / item["ref_path"]
        doc_img = cv2.imread(str(doc_path))
        ref_img = cv2.imread(str(ref_path))
        if doc_img is None or ref_img is None:
            raise FileNotFoundError(f"Could not load face pair: {doc_path}, {ref_path}")
        face_cases.append(
            {
                "name": item.get("name", doc_path.name),
                "doc_image": doc_img,
                "ref_image": ref_img,
                "expect_face_found": bool(item.get("expect_face_found", True)),
                "expected_match": bool(item.get("expected_match", True)),
            }
        )

    return mrz_cases, face_cases


def _run_mrz_pipeline(
    image: np.ndarray,
    *,
    use_live_ocr: bool,
    ground_truth_lines: Optional[list[str]] = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    roi_gray, roi_detected, deskew_angle = main.locate_and_deskew_mrz_roi(image)
    preprocessed_roi = main.preprocess_for_ocr(roi_gray)

    if use_live_ocr:
        raw_text = main._ocr_to_str(preprocessed_roi, config=main.MRZ_OCR_CONFIG)
        mrz_lines = main._extract_mrz_lines(raw_text)
        needs_fallback = len(mrz_lines) < 2 or (
            len(mrz_lines) == 2 and all(len(line) <= 32 for line in mrz_lines)
        )
        if needs_fallback and roi_detected:
            full_gray = main._resize_to_min_width(main._ensure_grayscale(image))
            preprocessed_full = main.preprocess_for_ocr(full_gray)
            fb_text = main._ocr_to_str(preprocessed_full, config=main.MRZ_OCR_CONFIG)
            fb_lines = main._extract_mrz_lines(fb_text)
            if len(fb_lines) >= len(mrz_lines):
                mrz_lines = fb_lines
    else:
        mrz_lines = list(ground_truth_lines or [])

    if len(mrz_lines) < 2:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "extracted": False,
            "mrz_format": None,
            "roi_detected": roi_detected,
            "deskew_angle": deskew_angle,
            "extracted_fields": {},
            "mrz_passed": False,
            "latency_ms": round(elapsed_ms, 2),
        }

    parsed = main.parse_mrz(mrz_lines)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "extracted": True,
        "mrz_format": parsed["mrz_format"],
        "roi_detected": roi_detected,
        "deskew_angle": deskew_angle,
        "extracted_fields": parsed["extracted_fields"],
        "mrz_passed": bool(parsed["mrz_passed"]),
        "latency_ms": round(elapsed_ms, 2),
    }


def evaluate_mrz_cases(
    cases: list[dict[str, Any]], *, use_live_ocr: bool
) -> dict[str, Any]:
    """Evaluate MRZ extraction accuracy, checksum pass rate, and latency."""
    field_hits = {key: 0 for key in MRZ_FIELD_KEYS}
    field_totals = {key: 0 for key in MRZ_FIELD_KEYS}
    checksum_passes = 0
    format_matches = 0
    format_totals = 0
    latencies: list[float] = []
    case_results: list[dict[str, Any]] = []

    for case in cases:
        outcome = _run_mrz_pipeline(
            case["image"],
            use_live_ocr=use_live_ocr,
            ground_truth_lines=case.get("ground_truth_lines"),
        )
        latencies.append(outcome["latency_ms"])
        if outcome["mrz_passed"]:
            checksum_passes += 1

        expected_fmt = case.get("expected_format")
        if expected_fmt:
            format_totals += 1
            if outcome["mrz_format"] == expected_fmt:
                format_matches += 1

        expected_fields = case.get("expected_fields", {})
        matched_fields = 0
        compared_fields = 0
        for key in MRZ_FIELD_KEYS:
            if key in expected_fields:
                compared_fields += 1
                field_totals[key] += 1
                if outcome["extracted_fields"].get(key) == expected_fields[key]:
                    matched_fields += 1
                    field_hits[key] += 1

        case_results.append(
            {
                "name": case["name"],
                "mrz_format": outcome["mrz_format"],
                "roi_detected": outcome["roi_detected"],
                "matched_fields": matched_fields,
                "compared_fields": compared_fields,
                "mrz_passed": outcome["mrz_passed"],
                "latency_ms": outcome["latency_ms"],
            }
        )

    per_field_accuracy = {
        key: round((field_hits[key] / field_totals[key]) * 100.0, 2)
        if field_totals[key] > 0
        else 0.0
        for key in MRZ_FIELD_KEYS
    }
    total_hits = sum(field_hits.values())
    total_compared = sum(field_totals.values())
    total_cases = len(cases)

    return {
        "ocr_mode": "live_tesseract" if use_live_ocr else "pipeline_plus_ground_truth_lines",
        "total_cases": total_cases,
        "overall_field_accuracy_pct": round((total_hits / total_compared) * 100.0, 2)
        if total_compared > 0
        else 0.0,
        "per_field_accuracy_pct": per_field_accuracy,
        "format_accuracy_pct": round((format_matches / format_totals) * 100.0, 2)
        if format_totals > 0
        else 0.0,
        "checksum_pass_rate_pct": round((checksum_passes / total_cases) * 100.0, 2)
        if total_cases > 0
        else 0.0,
        "checksum_passes": checksum_passes,
        "avg_latency_ms": round(sum(latencies) / total_cases, 2) if total_cases > 0 else 0.0,
        "cases": case_results,
    }


def evaluate_face_cases(
    cases: list[dict[str, Any]], *, verify_fn_override: Optional[Any] = None
) -> dict[str, Any]:
    """Evaluate portrait cropping, no-face guard behavior, and optional ArcFace accuracy."""
    if verify_fn_override is not None:
        deepface_available = True
        verify_fn = verify_fn_override
    else:
        try:
            from deepface import DeepFace

            deepface_available = True
            verify_fn = DeepFace.verify
        except ImportError:
            deepface_available = False
            verify_fn = None

    latencies: list[float] = []
    face_detect_correct = 0
    guard_correct = 0
    guard_total = 0
    arcface_correct = 0
    arcface_evaluated = 0
    case_results: list[dict[str, Any]] = []

    for case in cases:
        t0 = time.perf_counter()
        crop_res = face_utils.crop_document_face(case["doc_image"])
        expect_face = bool(case.get("expect_face_found", True))
        found_ok = crop_res["face_found"] == expect_face
        if found_ok:
            face_detect_correct += 1

        matched: Optional[bool] = None
        distance: Optional[float] = None
        if not expect_face:
            guard_total += 1
            if not crop_res["face_found"]:
                guard_correct += 1
                matched = False
        elif crop_res["face_found"] and verify_fn is not None:
            comp = face_utils.compare_document_face(
                case["doc_image"], case["ref_image"], verify_fn=verify_fn
            )
            matched = bool(comp["matched"])
            distance = comp["distance"]
            arcface_evaluated += 1
            if matched == bool(case.get("expected_match", True)):
                arcface_correct += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)
        case_results.append(
            {
                "name": case["name"],
                "face_found": crop_res["face_found"],
                "expected_face_found": expect_face,
                "matched": matched,
                "distance": distance,
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    total = len(cases)
    return {
        "deepface_available": deepface_available,
        "total_cases": total,
        "face_detection_accuracy_pct": round((face_detect_correct / total) * 100.0, 2)
        if total > 0
        else 0.0,
        "no_face_guard_accuracy_pct": round((guard_correct / guard_total) * 100.0, 2)
        if guard_total > 0
        else None,
        "arcface_evaluated_cases": arcface_evaluated,
        "arcface_match_accuracy_pct": round(
            (arcface_correct / arcface_evaluated) * 100.0, 2
        )
        if arcface_evaluated > 0
        else None,
        "avg_latency_ms": round(sum(latencies) / total, 2) if total > 0 else 0.0,
        "cases": case_results,
    }


def format_baseline_report(mrz_summary: dict[str, Any], face_summary: dict[str, Any]) -> str:
    """Format a readable console summary for Week 1 baseline metrics."""
    lines = [
        "=== Week 1 Baseline Evaluation ===",
        f"MRZ Mode              : {mrz_summary['ocr_mode']}",
        f"MRZ Cases             : {mrz_summary['total_cases']}",
        f"MRZ Field Accuracy    : {mrz_summary['overall_field_accuracy_pct']:.2f}%",
        f"MRZ Format Accuracy   : {mrz_summary['format_accuracy_pct']:.2f}%",
        (
            f"MRZ Checksum Pass Rate: {mrz_summary['checksum_pass_rate_pct']:.2f}% "
            f"({mrz_summary['checksum_passes']}/{mrz_summary['total_cases']})"
        ),
        f"MRZ Avg Latency       : {mrz_summary['avg_latency_ms']:.2f} ms",
        "Field-Level Accuracy:",
    ]
    for key, pct in mrz_summary["per_field_accuracy_pct"].items():
        lines.append(f"  - {key:18s}: {pct:6.2f}%")

    lines.append("MRZ Per-Case Results:")
    for item in mrz_summary["cases"]:
        lines.append(
            f"  - {item['name']:20s} fmt={str(item['mrz_format']):4s} "
            f"roi={str(item['roi_detected']):5s} "
            f"fields={item['matched_fields']}/{item['compared_fields']} "
            f"checksum={item['mrz_passed']} latency={item['latency_ms']:.2f}ms"
        )

    guard_acc = (
        f"{face_summary['no_face_guard_accuracy_pct']:.2f}%"
        if face_summary.get("no_face_guard_accuracy_pct") is not None
        else "N/A"
    )
    arcface_acc = (
        f"{face_summary['arcface_match_accuracy_pct']:.2f}% "
        f"({face_summary['arcface_evaluated_cases']} pairs)"
        if face_summary["arcface_match_accuracy_pct"] is not None
        else "N/A (0 face pairs evaluated with DeepFace)"
    )
    lines.extend(
        [
            "",
            f"Face Cases            : {face_summary['total_cases']} (DeepFace={face_summary['deepface_available']})",
            f"Face Detection Acc    : {face_summary['face_detection_accuracy_pct']:.2f}%",
            f"No-Face Guard Acc     : {guard_acc}",
            f"ArcFace Match Acc     : {arcface_acc}",
            f"Face Avg Latency      : {face_summary['avg_latency_ms']:.2f} ms",
        ]
    )
    return "\n".join(lines)


def build_week2_validation_cases() -> list[dict[str, Any]]:
    """Build Week 2 cases covering ISO country checks, expiry status, and tilted scans."""
    return [
        {
            "name": "td3_valid_country_and_expiry",
            "lines": [
                "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
                "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02",
            ],
            "image": _render_mrz_image(
                [
                    "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
                    "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02",
                ],
                angle_deg=7.0,
            ),
            "expect_country_valid": True,
            "expect_expired": False,
            "expect_roi_detected": True,
        },
        {
            "name": "td1_expired_document",
            "lines": [
                "I<UTOD231458907<<<<<<<<<<<<<<<",
                "7408122F1204159UTO<<<<<<<<<<<6",
                "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
            ],
            "image": _render_mrz_image(
                [
                    "I<UTOD231458907<<<<<<<<<<<<<<<",
                    "7408122F1204159UTO<<<<<<<<<<<6",
                    "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
                ]
            ),
            "expect_country_valid": True,
            "expect_expired": True,
            "expect_roi_detected": True,
        },
        {
            "name": "td3_invalid_country_code",
            "lines": [
                "P<ZZZDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
                "J1234567<9ZZZ9001011M3001019<<<<<<<<<<<<<<02",
            ],
            "image": _render_mrz_image(
                [
                    "P<ZZZDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
                    "J1234567<9ZZZ9001011M3001019<<<<<<<<<<<<<<02",
                ]
            ),
            "expect_country_valid": False,
            "expect_expired": False,
            "expect_roi_detected": True,
        },
    ]


def evaluate_week2_cases(cases: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    """Evaluate Week 2 country, expiry, and tilted-ROI checks."""
    eval_cases = cases if cases is not None else build_week2_validation_cases()
    passed = 0
    for case in eval_cases:
        parsed = main.parse_mrz(case["lines"])
        _, roi_detected, _ = main.locate_and_deskew_mrz_roi(case["image"])
        country_ok = (
            parsed["mrz_validation_results"]["issuing_country_valid"]
            and parsed["mrz_validation_results"]["nationality_valid"]
        )
        expired = parsed["date_validation"]["is_expired"]
        if (
            country_ok == case["expect_country_valid"]
            and expired == case["expect_expired"]
            and roi_detected == case["expect_roi_detected"]
        ):
            passed += 1

    total = len(eval_cases)
    acc = round((passed / total) * 100.0, 2) if total else 0.0
    return {"total_cases": total, "passed_cases": passed, "accuracy_pct": acc}


def build_non_mrz_cases() -> list[dict[str, Any]]:
    """Build synthetic non-MRZ ID card, driver license, and visa evaluation cases."""
    return [
        {
            "name": "national_id_sample",
            "expected_subtype": "national_id",
            "raw_text": (
                "NATIONAL IDENTITY CARD\n"
                "ID NUMBER: ID98765432\n"
                "DOB: 01/01/1990\n"
                "EXPIRY: 01/01/2030"
            ),
            "expected_id": "ID98765432",
            "expected_dates": ["01/01/1990", "01/01/2030"],
        },
        {
            "name": "driver_license_sample",
            "expected_subtype": "driver_license",
            "raw_text": (
                "DRIVER LICENSE\n"
                "DL NO: KA0120200012345\n"
                "DOB: 15/05/1992\n"
                "VALID TILL: 15/05/2032"
            ),
            "expected_id": "KA0120200012345",
            "expected_dates": ["15/05/1992", "15/05/2032"],
        },
        {
            "name": "visa_sample",
            "expected_subtype": "visa",
            "raw_text": (
                "ENTRY VISA\n"
                "VISA NO: V12345678\n"
                "ISSUE DATE: 10/01/2025\n"
                "EXPIRY: 10/01/2027"
            ),
            "expected_id": "V12345678",
            "expected_dates": ["10/01/2025", "10/01/2027"],
        },
    ]


def _classify_non_mrz_text(raw_text: str) -> str:
    upper = raw_text.upper()
    if "DRIVER" in upper or "LICENSE" in upper or "DL NO" in upper:
        return "driver_license"
    if "VISA" in upper:
        return "visa"
    if "IDENTITY" in upper or "NATIONAL" in upper or "ID NUMBER" in upper:
        return "national_id"
    return "generic"


def evaluate_non_mrz_cases(
    cases: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Evaluate non-MRZ subtype classification and ID/date field extraction accuracy."""
    eval_cases = cases if cases is not None else build_non_mrz_cases()
    subtype_hits = 0
    id_hits = 0
    date_hits = 0
    latencies: list[float] = []

    for case in eval_cases:
        t0 = time.perf_counter()
        extracted = main.extract_non_mrz_fields(case["raw_text"])
        detected_subtype = _classify_non_mrz_text(case["raw_text"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        if detected_subtype == case["expected_subtype"]:
            subtype_hits += 1
        if case["expected_id"] in extracted["candidate_id_numbers"]:
            id_hits += 1
        if all(d in extracted["dates_found"] for d in case["expected_dates"]):
            date_hits += 1

    total = len(eval_cases)
    return {
        "total_cases": total,
        "subtype_accuracy_pct": round((subtype_hits / total) * 100.0, 2) if total else 0.0,
        "id_extraction_accuracy_pct": round((id_hits / total) * 100.0, 2) if total else 0.0,
        "date_extraction_accuracy_pct": round((date_hits / total) * 100.0, 2) if total else 0.0,
        "avg_latency_ms": round(sum(latencies) / total, 2) if total else 0.0,
    }


def run_baseline(
    dataset_path: Optional[Path] = None,
    *,
    offline_ocr: bool = False,
    json_out: Optional[Path] = None,
) -> tuple[dict[str, Any], int]:
    """Run Week 1 MRZ and face evaluation and optionally export JSON metrics."""
    if dataset_path is not None:
        mrz_cases, face_cases = load_manifest_cases(dataset_path)
    else:
        mrz_cases = build_default_mrz_cases()
        face_cases = build_default_face_cases()

    tesseract_ready = main.configure_tesseract() is not None
    use_live_ocr = tesseract_ready and not offline_ocr
    if not tesseract_ready and not offline_ocr:
        print(
            "[INFO] Tesseract OCR not found; running ROI/preprocessing + parser baseline "
            "using ground-truth MRZ lines."
        )

    mrz_summary = evaluate_mrz_cases(mrz_cases, use_live_ocr=use_live_ocr)
    face_summary = evaluate_face_cases(face_cases)
    week2_summary = evaluate_week2_cases()
    non_mrz_summary = evaluate_non_mrz_cases()
    report_dict = {
        "mrz": mrz_summary,
        "face": face_summary,
        "week2": week2_summary,
        "non_mrz": non_mrz_summary,
    }

    print(format_baseline_report(mrz_summary, face_summary))
    if json_out is not None:
        json_out.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
        print(f"Saved JSON baseline report to {json_out}")

    return report_dict, 0


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional path to local evaluation manifest JSON.",
    )
    parser.add_argument(
        "--offline-ocr",
        action="store_true",
        help="Skip live Tesseract invocation and evaluate ROI/preprocessing + parser directly.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON metrics.",
    )
    args = parser.parse_args()
    _, code = run_baseline(
        dataset_path=args.dataset,
        offline_ocr=args.offline_ocr,
        json_out=args.json_out,
    )
    return code


if __name__ == "__main__":
    sys.exit(cli())

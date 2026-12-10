"""Compare raw grayscale vs preprocessed OCR accuracy on synthetic test images."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytesseract

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import main  # noqa: E402

EXPECTED_L1 = "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"
EXPECTED_L2 = "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02"


def _base_passport() -> np.ndarray:
    img = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "PASSPORT / PASSEPORT", (50, 80), font, 1.0, (0, 0, 0), 2)
    cv2.putText(img, EXPECTED_L1, (40, 480), font, 0.75, (0, 0, 0), 2)
    cv2.putText(img, EXPECTED_L2, (40, 530), font, 0.75, (0, 0, 0), 2)
    return img


def build_test_scenarios() -> dict[str, np.ndarray]:
    """Generate clean, low-contrast, uneven-lighting, and noisy passport images."""
    clean = _base_passport()

    # Low contrast: compress intensity into [110, 175]
    low_contrast = np.clip(clean.astype(np.float32) * 0.25 + 110.0, 0, 255).astype(np.uint8)

    # Uneven lighting: strong horizontal shadow gradient from dark left to bright right
    h, w = clean.shape[:2]
    gradient = np.linspace(0.32, 1.0, w, dtype=np.float32)[None, :, None]
    uneven = np.clip(clean.astype(np.float32) * gradient, 0, 255).astype(np.uint8)

    # Uneven lighting + sensor noise
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 14.0, size=uneven.shape).astype(np.float32)
    noisy_uneven = np.clip(uneven.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return {
        "clean": clean,
        "low_contrast": low_contrast,
        "uneven_lighting": uneven,
        "noisy_uneven": noisy_uneven,
    }


def _char_accuracy(expected: str, actual: str) -> float:
    if not actual:
        return 0.0
    matches = sum(1 for a, b in zip(expected, actual) if a == b)
    return matches / float(len(expected))


def _evaluate_ocr(image_2d: np.ndarray) -> tuple[float, bool, float]:
    t0 = time.perf_counter()
    text = pytesseract.image_to_string(image_2d, config=main.MRZ_OCR_CONFIG)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    lines = main._extract_mrz_lines(text)
    if len(lines) < 2:
        return 0.0, False, elapsed_ms

    l1_acc = _char_accuracy(EXPECTED_L1, lines[-2].ljust(44, "<")[:44])
    l2_acc = _char_accuracy(EXPECTED_L2, lines[-1].ljust(44, "<")[:44])
    parsed = main.parse_td3_mrz(lines)
    return (l1_acc + l2_acc) / 2.0, bool(parsed["mrz_passed"]), elapsed_ms


def run_comparison() -> int:
    scenarios = build_test_scenarios()
    has_tesseract = main.configure_tesseract() is not None

    if not has_tesseract:
        print("Tesseract OCR not found on this machine. Measuring preprocessing latency only.")

    for name, bgr_img in scenarios.items():
        roi_gray, _, _ = main.locate_and_deskew_mrz_roi(bgr_img)
        t0 = time.perf_counter()
        preprocessed = main.preprocess_for_ocr(roi_gray)
        prep_ms = (time.perf_counter() - t0) * 1000.0

        if not has_tesseract:
            fg_ratio = float(np.mean(preprocessed == 0)) * 100.0
            print(
                f"[{name:15s}] preprocess_time={prep_ms:5.1f}ms "
                f"foreground_pct={fg_ratio:4.1f}% (Tesseract not installed)"
            )
            continue

        raw_acc, raw_pass, raw_ms = _evaluate_ocr(roi_gray)
        prep_acc, prep_pass, ocr_ms = _evaluate_ocr(preprocessed)
        print(
            f"[{name:15s}] "
            f"raw_acc={raw_acc * 100:5.1f}% checksum={raw_pass} ({raw_ms:5.1f}ms) | "
            f"prep_acc={prep_acc * 100:5.1f}% checksum={prep_pass} "
            f"(prep={prep_ms:4.1f}ms, ocr={ocr_ms:5.1f}ms)"
        )

    return 0


if __name__ == "__main__":
    sys.exit(run_comparison())

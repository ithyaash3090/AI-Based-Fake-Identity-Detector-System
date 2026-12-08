"""Benchmark Tesseract PSM modes (6, 7, 11) and target widths on synthetic MRZ images."""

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


def _build_synthetic_passport() -> np.ndarray:
    img = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "PASSPORT / PASSEPORT", (50, 80), font, 1.0, (0, 0, 0), 2)
    cv2.putText(img, EXPECTED_L1, (40, 480), font, 0.75, (0, 0, 0), 2)
    cv2.putText(img, EXPECTED_L2, (40, 530), font, 0.75, (0, 0, 0), 2)
    return img


def run_benchmark() -> int:
    if not main.configure_tesseract():
        print("Tesseract OCR not found on this machine. Install Tesseract to run live OCR benchmarks.")
        return 0

    img = _build_synthetic_passport()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    for psm in (6, 7, 11):
        for target_w in (1000, 1200, 1600):
            h, w = gray.shape
            resized = cv2.resize(gray, (target_w, int(h * (target_w / w))))
            cfg = (
                f"--psm {psm} --oem 3 "
                "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
            )
            t0 = time.perf_counter()
            text = pytesseract.image_to_string(resized, config=cfg)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            lines = main._extract_mrz_lines(text)
            matched = len(lines) >= 2 and lines[-2][:15] == EXPECTED_L1[:15]
            print(f"PSM={psm:2d} width={target_w}: lines={len(lines)} matched={matched} time={elapsed_ms:.1f}ms")

    return 0


if __name__ == "__main__":
    sys.exit(run_benchmark())

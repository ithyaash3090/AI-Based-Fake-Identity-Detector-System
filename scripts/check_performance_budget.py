import io
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import main  # noqa: E402

# Budgets (milliseconds)
HEALTH_BUDGET_MS = 200.0
ELA_BUDGET_MS = 500.0
MRZ_ENDPOINT_BUDGET_MS = 500.0
NON_MRZ_ENDPOINT_BUDGET_MS = 500.0


def _sample_image_bytes() -> bytes:
    img = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    cv2.putText(img, "PASSPORT SAMPLE", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def main_budget_check() -> int:
    client = TestClient(main.app)
    img_bytes = _sample_image_bytes()

    # 1. Health endpoint latency budget
    t0 = time.perf_counter()
    res = client.get("/health")
    health_ms = (time.perf_counter() - t0) * 1000.0
    assert res.status_code == 200, f"/health returned {res.status_code}"
    assert health_ms <= HEALTH_BUDGET_MS, f"/health latency {health_ms:.1f}ms > {HEALTH_BUDGET_MS}ms"

    # 2. ELA latency budget
    t0 = time.perf_counter()
    ela = main.analyze_error_level(img_bytes)
    ela_ms = (time.perf_counter() - t0) * 1000.0
    assert "mean_error_score" in ela
    assert ela_ms <= ELA_BUDGET_MS, f"ELA latency {ela_ms:.1f}ms > {ELA_BUDGET_MS}ms"

    # 3. ICAO 9303 MRZ parsing accuracy & endpoint budget
    mock_mrz = (
        "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n"
        "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02\n"
    )
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string", return_value=mock_mrz
    ):
        t0 = time.perf_counter()
        res_mrz = client.post(
            "/api/v1/verify-mrz",
            files={"file": ("passport.png", img_bytes, "image/png")},
        )
        mrz_ms = (time.perf_counter() - t0) * 1000.0

    assert res_mrz.status_code == 200
    assert res_mrz.json()["mrz_validation_results"]["mrz_checksum_status"] == "VALID"
    assert mrz_ms <= MRZ_ENDPOINT_BUDGET_MS, f"MRZ endpoint {mrz_ms:.1f}ms > {MRZ_ENDPOINT_BUDGET_MS}ms"

    # 4. Non-MRZ endpoint budget
    mock_non_mrz = "NATIONAL IDENTITY CARD\nID NUMBER: ID98765432\nDOB: 01/01/1990"
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string", return_value=mock_non_mrz
    ):
        t0 = time.perf_counter()
        res_non = client.post(
            "/api/v1/verify-non-mrz",
            files={"file": ("id_card.png", img_bytes, "image/png")},
        )
        non_mrz_ms = (time.perf_counter() - t0) * 1000.0

    assert res_non.status_code == 200
    assert res_non.json()["success"] is True
    assert non_mrz_ms <= NON_MRZ_ENDPOINT_BUDGET_MS, (
        f"Non-MRZ endpoint {non_mrz_ms:.1f}ms > {NON_MRZ_ENDPOINT_BUDGET_MS}ms"
    )

    print(
        f"Performance budgets passed: "
        f"health={health_ms:.1f}ms, ela={ela_ms:.1f}ms, "
        f"verify-mrz={mrz_ms:.1f}ms, verify-non-mrz={non_mrz_ms:.1f}ms"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main_budget_check())

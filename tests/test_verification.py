import io
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main

client = TestClient(main.app)


def _make_png_bytes(width: int = 1000, height: int = 600) -> bytes:
    img = np.ones((height, width, 3), dtype=np.uint8) * 255
    cv2.putText(img, "TEST DOCUMENT", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _make_tilted_passport_image(angle_deg: float = 8.0) -> np.ndarray:
    img = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "PASSPORT", (50, 90), font, 1.0, (0, 0, 0), 2)
    cv2.putText(img, "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<", (40, 460), font, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02", (40, 515), font, 0.7, (0, 0, 0), 2)

    rot = cv2.getRotationMatrix2D((500, 300), angle_deg, 1.0)
    return cv2.warpAffine(img, rot, (1000, 600), borderValue=(255, 255, 255))


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "opencv_version" in data
    assert "tesseract_available" in data
    assert data["ocr_config"] == main.MRZ_OCR_CONFIG


def test_icao_check_digit_and_td3_parsing():
    line1 = "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"
    line2 = "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02"
    parsed = main.parse_td3_mrz([line1, line2])

    assert parsed["mrz_passed"] is True
    assert parsed["mrz_validation_results"]["mrz_checksum_status"] == "VALID"
    fields = parsed["extracted_fields"]
    assert fields["document_type"] == "P"
    assert fields["issuing_country"] == "IND"
    assert fields["surname"] == "DEMO"
    assert fields["given_names"] == "NAME"
    assert fields["document_number"] == "J1234567"
    assert fields["nationality"] == "IND"
    assert fields["date_of_birth"] == "900101"
    assert fields["sex"] == "M"
    assert fields["expiration_date"] == "300101"


def test_fix_mrz_digits_and_alpha_separation():
    assert main.fix_mrz_digits("O1LZSBG") == "0112586"
    assert main.fix_mrz_alpha("1ND05") == "INDOS"

    # Simulate OCR misreads: '1ND' in alpha fields, 'O'/'I' in numeric DOB/expiry
    noisy_l1 = "P<1NDDEM0<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"
    noisy_l2 = "J1234567<91ND9OO1O11M3OO1O19<<<<<<<<<<<<<<02"
    parsed = main.parse_td3_mrz([noisy_l1, noisy_l2])

    assert parsed["mrz_passed"] is True
    assert parsed["extracted_fields"]["issuing_country"] == "IND"
    assert parsed["extracted_fields"]["nationality"] == "IND"
    assert parsed["extracted_fields"]["surname"] == "DEMO"
    assert parsed["extracted_fields"]["date_of_birth"] == "900101"
    assert parsed["extracted_fields"]["expiration_date"] == "300101"


def test_mrz_roi_localization_and_fallback():
    tilted = _make_tilted_passport_image(8.0)
    roi, detected, angle = main.locate_and_deskew_mrz_roi(tilted)
    assert detected is True
    assert roi.size > 0
    assert abs(angle) > 0.0

    blank = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    fallback_roi, detected_blank, angle_blank = main.locate_and_deskew_mrz_roi(blank)
    assert detected_blank is False
    assert angle_blank == 0.0
    assert fallback_roi.shape[1] >= 1000


def test_image_quality_sharp_vs_blurry_and_low_res():
    sharp = np.ones((700, 1100, 3), dtype=np.uint8) * 255
    for y in range(100, 600, 50):
        cv2.putText(sharp, "SHARP TEXT LINE 12345", (80, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    sharp_res = main.check_image_quality(sharp)
    assert sharp_res["quality_status"] == "PASS"
    assert sharp_res["is_blurry"] is False
    assert sharp_res["low_resolution"] is False
    assert sharp_res["warnings"] == []

    blurry = cv2.GaussianBlur(sharp, (31, 31), 10.0)
    blurry_res = main.check_image_quality(blurry)
    assert blurry_res["quality_status"] == "LOW QUALITY"
    assert blurry_res["is_blurry"] is True
    assert len(blurry_res["warnings"]) >= 1

    low_res_img = np.ones((240, 320, 3), dtype=np.uint8) * 255
    low_res = main.check_image_quality(low_res_img)
    assert low_res["low_resolution"] is True
    assert low_res["quality_status"] == "LOW QUALITY"


def test_ela_returns_expected_keys():
    png_bytes = _make_png_bytes()
    ela = main.analyze_error_level(png_bytes)
    assert "mean_error_score" in ela
    assert "max_error_score" in ela
    assert "variance_score" in ela
    assert isinstance(ela["ela_tamper_detected"], bool)
    assert ela["ela_status"] in ("NORMAL", "POSSIBLE ALTERATION")


def test_extract_non_mrz_fields():
    sample_text = "NATIONAL IDENTITY CARD\nID NUMBER: ID98765432\nDOB: 01/01/1990\nEXPIRY: 01/01/2030"
    extracted = main.extract_non_mrz_fields(sample_text)
    assert extracted["line_count"] == 4
    assert "01/01/1990" in extracted["dates_found"]
    assert "01/01/2030" in extracted["dates_found"]
    assert "ID98765432" in extracted["candidate_id_numbers"]


def test_verify_mrz_endpoint_with_mocked_ocr():
    png_bytes = _make_png_bytes(1200, 800)
    mock_ocr = (
        "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n"
        "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02\n"
    )
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string", return_value=mock_ocr
    ):
        response = client.post(
            "/api/v1/verify-mrz",
            files={"file": ("passport.png", png_bytes, "image/png")},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["document_mode"] == "mrz"
    assert "mrz_roi_detected" in body
    assert "deskew_angle_deg" in body
    assert body["mrz_validation_results"]["mrz_checksum_status"] == "VALID"
    assert body["overall_document_integrity"] == "PASS"


def test_verify_non_mrz_endpoint_with_mocked_ocr():
    png_bytes = _make_png_bytes(1000, 700)
    mock_ocr = "NATIONAL IDENTITY CARD\nID NUMBER: ID98765432\nDOB: 01/01/1990"
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string", return_value=mock_ocr
    ):
        response = client.post(
            "/api/v1/verify-non-mrz",
            files={"file": ("id_card.png", png_bytes, "image/png")},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["document_mode"] == "non_mrz"
    assert "ID98765432" in body["extracted_fields"]["candidate_id_numbers"]
    assert body["overall_document_integrity"] == "PASS"


def test_invalid_image_returns_400():
    response = client.post(
        "/api/v1/verify-mrz",
        files={"file": ("bad.png", b"not-an-image", "image/png")},
    )
    assert response.status_code == 400


def test_preprocess_for_ocr_output_properties():
    low_contrast = np.full((300, 600, 3), 150, dtype=np.uint8)
    cv2.putText(
        low_contrast,
        "PASSPORT 12345",
        (40, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (115, 115, 115),
        2,
    )

    binary = main.preprocess_for_ocr(low_contrast)
    assert binary.shape == (300, 600)
    assert binary.dtype == np.uint8
    assert set(np.unique(binary).tolist()).issubset({0, 255})

    gray_input = cv2.cvtColor(low_contrast, cv2.COLOR_BGR2GRAY)
    denoised = main.preprocess_for_ocr(gray_input, apply_threshold=False)
    assert denoised.shape == (300, 600)
    assert denoised.dtype == np.uint8
    assert int(denoised.max()) - int(denoised.min()) > int(gray_input.max()) - int(gray_input.min())


def test_preprocess_for_ocr_uneven_lighting_and_noise():
    base = np.ones((200, 800), dtype=np.uint8) * 255
    cv2.putText(base, "LEFT SHADOW", (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 3)
    cv2.putText(base, "RIGHT BRIGHT", (450, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 3)

    # Darken left side significantly compared to right side and add sensor noise
    gradient = np.linspace(0.30, 1.0, 800, dtype=np.float32)[None, :]
    rng = np.random.default_rng(7)
    noisy = np.clip(
        base.astype(np.float32) * gradient + rng.normal(0.0, 8.0, size=base.shape),
        0,
        255,
    ).astype(np.uint8)

    result = main.preprocess_for_ocr(noisy)
    left_band = result[70:130, 35:320]
    right_band = result[70:130, 445:740]

    # Both shadowed and bright text regions must retain dark strokes and bright background
    assert 0.02 < float(np.mean(left_band == 0)) < 0.45
    assert 0.02 < float(np.mean(right_band == 0)) < 0.45


def test_preprocess_for_ocr_edge_cases():
    blank_white = np.ones((120, 240, 3), dtype=np.uint8) * 255
    processed_blank = main.preprocess_for_ocr(blank_white)
    assert processed_blank.shape == (120, 240)
    assert np.all(processed_blank == 255)

    try:
        main.preprocess_for_ocr(np.array([], dtype=np.uint8))
        assert False, "Expected ValueError for empty image"
    except ValueError:
        pass


def test_endpoints_apply_ocr_preprocessing():
    png_bytes = _make_png_bytes(1000, 600)
    mock_mrz = (
        "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n"
        "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02\n"
    )
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.preprocess_for_ocr", wraps=main.preprocess_for_ocr
    ) as spy_prep, patch("main.pytesseract.image_to_string", return_value=mock_mrz):
        res_mrz = client.post(
            "/api/v1/verify-mrz",
            files={"file": ("passport.png", png_bytes, "image/png")},
        )
        assert res_mrz.status_code == 200
        assert spy_prep.call_count >= 1

    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.preprocess_for_ocr", wraps=main.preprocess_for_ocr
    ) as spy_prep, patch(
        "main.pytesseract.image_to_string", return_value="ID NUMBER: ID98765432"
    ):
        res_non = client.post(
            "/api/v1/verify-non-mrz",
            files={"file": ("id.png", png_bytes, "image/png")},
        )
        assert res_non.status_code == 200
        assert spy_prep.call_count == 1

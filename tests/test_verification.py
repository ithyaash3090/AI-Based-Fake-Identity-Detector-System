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
import face_utils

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


def test_crop_document_face_selects_largest_and_pads():
    doc = np.ones((600, 1000, 3), dtype=np.uint8) * 240
    boxes = [(40, 40, 40, 40), (120, 150, 140, 140)]

    with patch("face_utils._detect_boxes", return_value=boxes):
        res = face_utils.crop_document_face(doc)

    assert res["face_found"] is True
    assert res["bbox"] == (120, 150, 140, 140)
    assert res["padded_bbox"] == (85, 101, 295, 325)
    assert res["cropped_face"] is not None
    assert res["cropped_face"].shape == (224, 210, 3)


def test_crop_document_face_no_face_returns_clear_message():
    text_only_doc = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    cv2.putText(
        text_only_doc,
        "TEXT ONLY DOCUMENT",
        (100, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 0),
        2,
    )
    res = face_utils.crop_document_face(text_only_doc)
    assert res["face_found"] is False
    assert res["cropped_face"] is None
    assert "no face detected" in res["message"].lower()


def test_compare_document_face_skips_arcface_when_no_face():
    doc = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    cam = np.ones((300, 300, 3), dtype=np.uint8) * 200
    calls = []

    def fake_verify(**kwargs):
        calls.append(kwargs)
        return {"verified": True, "distance": 0.25}

    res = face_utils.compare_document_face(doc, cam, verify_fn=fake_verify)
    assert res["face_found"] is False
    assert res["matched"] is False
    assert res["distance"] is None
    assert len(calls) == 0
    assert "no face detected" in res["message"].lower()


def test_compare_document_face_passes_cropped_portrait_to_arcface():
    doc = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    cam = np.ones((300, 300, 3), dtype=np.uint8) * 200
    captured = {}

    def fake_verify_match(**kwargs):
        captured["img1_shape"] = kwargs["img1_path"].shape
        return {"verified": True, "distance": 0.31}

    with patch("face_utils._detect_boxes", return_value=[(100, 100, 120, 120)]):
        res = face_utils.compare_document_face(doc, cam, verify_fn=fake_verify_match)

    assert res["face_found"] is True
    assert res["matched"] is True
    assert res["distance"] == 0.31
    assert captured["img1_shape"] != doc.shape
    assert captured["img1_shape"] == res["cropped_face"].shape

    def fake_verify_mismatch(**kwargs):
        return {"verified": True, "distance": 0.78}

    with patch("face_utils._detect_boxes", return_value=[(100, 100, 120, 120)]):
        res_mismatch = face_utils.compare_document_face(
            doc, cam, verify_fn=fake_verify_mismatch
        )
    assert res_mismatch["matched"] is False
    assert "mismatch" in res_mismatch["message"].lower()

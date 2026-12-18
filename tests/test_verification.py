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
from scripts import baseline_eval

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


def test_detect_mrz_format_td1_td2_td3_and_noisy_headers():
    td1_lines = [
        "I<UTOD231458907<<<<<<<<<<<<<<<",
        "7408122F1204159UTO<<<<<<<<<<<6",
        "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
    ]
    td2_lines = [
        "I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<",
        "D231458907UTO7408122F1204159<<<<<<<6",
    ]
    td3_lines = [
        "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
        "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02",
    ]

    assert main.detect_mrz_format(td1_lines) == "TD1"
    assert main.detect_mrz_format(td2_lines) == "TD2"
    assert main.detect_mrz_format(td3_lines) == "TD3"

    # A noisy extra line above a 2-line TD3/TD2 or 3-line TD1 must not skew format detection
    noisy = "NOISY<HEADER<LINE<<<<<<"
    assert main.detect_mrz_format([noisy] + td3_lines) == "TD3"
    assert main.detect_mrz_format([noisy] + td2_lines) == "TD2"
    assert main.detect_mrz_format([noisy] + td1_lines) == "TD1"


def test_td1_mrz_parsing_checksums_and_ocr_recovery():
    l1 = "I<UTOD231458907<<<<<<<<<<<<<<<"
    l2 = "7408122F1204159UTO<<<<<<<<<<<6"
    l3 = "ERIKSSON<<ANNA<MARIA<<<<<<<<<<"
    parsed = main.parse_mrz([l1, l2, l3])

    assert parsed["mrz_format"] == "TD1"
    assert parsed["mrz_passed"] is True
    assert parsed["mrz_validation_results"]["document_number_checksum"] == "PASS"
    assert parsed["mrz_validation_results"]["dob_checksum"] == "PASS"
    assert parsed["mrz_validation_results"]["expiry_checksum"] == "PASS"
    assert parsed["mrz_validation_results"]["composite_checksum"] == "PASS"
    assert parsed["mrz_validation_results"]["personal_number_checksum"] == "N/A"
    assert parsed["extracted_fields"]["document_type"] == "I"
    assert parsed["extracted_fields"]["issuing_country"] == "UTO"
    assert parsed["extracted_fields"]["document_number"] == "D23145890"
    assert parsed["extracted_fields"]["date_of_birth"] == "740812"
    assert parsed["extracted_fields"]["sex"] == "F"
    assert parsed["extracted_fields"]["expiration_date"] == "120415"
    assert parsed["extracted_fields"]["nationality"] == "UTO"
    assert parsed["extracted_fields"]["surname"] == "ERIKSSON"
    assert parsed["extracted_fields"]["given_names"] == "ANNA MARIA"

    # OCR confusion recovery (0/O and 1/I in alpha/numeric fields)
    noisy_td1 = [
        "1<UT0D231458907<<<<<<<<<<<<<<<",
        "74O8122F12O4159UT0<<<<<<<<<<<6",
        "ER1KSS0N<<ANNA<MAR1A<<<<<<<<<<",
    ]
    recovered = main.parse_td1_mrz(noisy_td1)
    assert recovered["mrz_passed"] is True
    assert recovered["extracted_fields"]["issuing_country"] == "UTO"
    assert recovered["extracted_fields"]["nationality"] == "UTO"
    assert recovered["extracted_fields"]["date_of_birth"] == "740812"
    assert recovered["extracted_fields"]["surname"] == "ERIKSSON"
    assert recovered["extracted_fields"]["given_names"] == "ANNA MARIA"

    # Tampered TD1 document number fails checksum
    tampered = ["I<UTOD231458997<<<<<<<<<<<<<<<", l2, l3]
    failed = main.parse_td1_mrz(tampered)
    assert failed["mrz_passed"] is False
    assert failed["mrz_validation_results"]["mrz_checksum_status"] == "CHECKSUM FAILED"


def test_td1_extended_document_number():
    ext_doc = "D2314589012"
    ext_check = str(main.calculate_icao_check_digit(ext_doc))
    l1 = f"I<UTOD23145890<12{ext_check}" + "<" * 12
    l2 = "7408122F1204159UTO<<<<<<<<<<<0"
    l3 = "ERIKSSON<<ANNA<MARIA<<<<<<<<<<"
    parsed = main.parse_td1_mrz([l1, l2, l3])
    assert parsed["extracted_fields"]["document_number"] == ext_doc
    assert parsed["mrz_validation_results"]["document_number_checksum"] == "PASS"


def test_td2_mrz_parsing_checksums_and_ocr_recovery():
    l1 = "I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<"
    l2 = "D231458907UTO7408122F1204159<<<<<<<6"
    parsed = main.parse_mrz([l1, l2])

    assert parsed["mrz_format"] == "TD2"
    assert parsed["mrz_passed"] is True
    assert parsed["mrz_validation_results"]["document_number_checksum"] == "PASS"
    assert parsed["mrz_validation_results"]["dob_checksum"] == "PASS"
    assert parsed["mrz_validation_results"]["expiry_checksum"] == "PASS"
    assert parsed["mrz_validation_results"]["composite_checksum"] == "PASS"
    assert parsed["mrz_validation_results"]["personal_number_checksum"] == "N/A"
    assert parsed["extracted_fields"]["document_type"] == "I"
    assert parsed["extracted_fields"]["issuing_country"] == "UTO"
    assert parsed["extracted_fields"]["surname"] == "ERIKSSON"
    assert parsed["extracted_fields"]["given_names"] == "ANNA MARIA"
    assert parsed["extracted_fields"]["document_number"] == "D23145890"
    assert parsed["extracted_fields"]["nationality"] == "UTO"
    assert parsed["extracted_fields"]["date_of_birth"] == "740812"
    assert parsed["extracted_fields"]["sex"] == "F"
    assert parsed["extracted_fields"]["expiration_date"] == "120415"

    # OCR confusion recovery and tampered checksum failure
    noisy_td2 = [
        "1<UT0ER1KSS0N<<ANNA<MAR1A<<<<<<<<<<<",
        "D231458907UT074O8122F12O4159<<<<<<<6",
    ]
    recovered = main.parse_td2_mrz(noisy_td2)
    assert recovered["mrz_passed"] is True
    assert recovered["extracted_fields"]["surname"] == "ERIKSSON"

    tampered = [l1, "D231458997UTO7408122F1204159<<<<<<<6"]
    failed = main.parse_td2_mrz(tampered)
    assert failed["mrz_passed"] is False
    assert failed["mrz_validation_results"]["mrz_checksum_status"] == "CHECKSUM FAILED"


def test_verify_mrz_endpoint_supports_td1_and_td2():
    png_bytes = _make_png_bytes(1000, 600)

    td1_ocr = (
        "I<UTOD231458907<<<<<<<<<<<<<<<\n"
        "7408122F1204159UTO<<<<<<<<<<<6\n"
        "ERIKSSON<<ANNA<MARIA<<<<<<<<<<\n"
    )
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string", return_value=td1_ocr
    ):
        res_td1 = client.post(
            "/api/v1/verify-mrz",
            files={"file": ("id_td1.png", png_bytes, "image/png")},
        )
    assert res_td1.status_code == 200
    body_td1 = res_td1.json()
    assert body_td1["success"] is True
    assert body_td1["mrz_format"] == "TD1"
    assert body_td1["mrz_validation_results"]["mrz_checksum_status"] == "VALID"
    assert body_td1["overall_document_integrity"] == "PASS"

    td2_ocr = (
        "I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<\n"
        "D231458907UTO7408122F1204159<<<<<<<6\n"
    )
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string", return_value=td2_ocr
    ):
        res_td2 = client.post(
            "/api/v1/verify-mrz",
            files={"file": ("travel_td2.png", png_bytes, "image/png")},
        )
    assert res_td2.status_code == 200
    body_td2 = res_td2.json()
    assert body_td2["success"] is True
    assert body_td2["mrz_format"] == "TD2"
    assert body_td2["mrz_validation_results"]["mrz_checksum_status"] == "VALID"
    assert body_td2["overall_document_integrity"] == "PASS"

    # Clipped TD1 ROI (only 2 short lines) triggers full-image fallback to recover 3 lines
    tilted_bytes = cv2.imencode(".png", _make_tilted_passport_image(4.0))[1].tobytes()
    partial_roi_ocr = (
        "7408122F1204159UTO<<<<<<<<<<<6\n"
        "ERIKSSON<<ANNA<MARIA<<<<<<<<<<\n"
    )
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string", side_effect=[partial_roi_ocr, td1_ocr]
    ) as mock_ocr:
        res_fallback = client.post(
            "/api/v1/verify-mrz",
            files={"file": ("clipped_td1.png", tilted_bytes, "image/png")},
        )
    assert res_fallback.status_code == 200
    assert mock_ocr.call_count == 2
    assert res_fallback.json()["mrz_format"] == "TD1"
    assert res_fallback.json()["mrz_validation_results"]["mrz_checksum_status"] == "VALID"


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


def test_baseline_eval_mrz_and_report(tmp_path):
    cases = baseline_eval.build_default_mrz_cases()
    assert len(cases) == 5

    # Test with mocked live Tesseract OCR returning each case's ground-truth MRZ lines
    mock_outputs = ["\n".join(c["ground_truth_lines"]) for c in cases]
    with patch("main.pytesseract.image_to_string", side_effect=mock_outputs):
        mrz_summary = baseline_eval.evaluate_mrz_cases(cases, use_live_ocr=True)

    assert mrz_summary["total_cases"] == 5
    assert mrz_summary["overall_field_accuracy_pct"] == 100.0
    assert mrz_summary["format_accuracy_pct"] == 100.0
    assert mrz_summary["checksum_pass_rate_pct"] == 100.0

    # Test offline-ocr baseline mode + JSON export
    out_json = tmp_path / "baseline.json"
    with patch("main.configure_tesseract", return_value=None):
        report, code = baseline_eval.run_baseline(offline_ocr=True, json_out=out_json)
    assert code == 0
    assert out_json.is_file()
    assert report["mrz"]["checksum_pass_rate_pct"] == 100.0
    assert report["face"]["no_face_guard_accuracy_pct"] == 100.0
    assert report["face"]["arcface_match_accuracy_pct"] is None


def test_baseline_eval_face_cases_and_manifest(tmp_path):
    doc_img = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    ref_img = np.ones((300, 300, 3), dtype=np.uint8) * 200
    doc_file = tmp_path / "doc.png"
    ref_file = tmp_path / "ref.png"
    cv2.imwrite(str(doc_file), doc_img)
    cv2.imwrite(str(ref_file), ref_img)

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        (
            '{"mrz_cases": [], "face_cases": ['
            '{"name": "pair1", "doc_path": "doc.png", "ref_path": "ref.png", '
            '"expect_face_found": true, "expected_match": true}'
            "]}"
        ),
        encoding="utf-8",
    )
    mrz_cases, face_cases = baseline_eval.load_manifest_cases(manifest)
    assert mrz_cases == []
    assert len(face_cases) == 1

    with patch("face_utils._detect_boxes", return_value=[(100, 100, 120, 120)]):
        face_summary = baseline_eval.evaluate_face_cases(
            face_cases,
            verify_fn_override=lambda **kwargs: {"verified": True, "distance": 0.28},
        )
    assert face_summary["face_detection_accuracy_pct"] == 100.0
    assert face_summary["arcface_evaluated_cases"] == 1
    assert face_summary["arcface_match_accuracy_pct"] == 100.0


def test_iso_country_code_validation():
    import mrz_validation

    assert mrz_validation.validate_mrz_country_code("IND") is True
    assert mrz_validation.validate_mrz_country_code("USA") is True
    assert mrz_validation.validate_mrz_country_code("UTO") is True
    assert mrz_validation.validate_mrz_country_code("XXX") is True
    assert mrz_validation.validate_mrz_country_code("ZZZ") is False
    assert mrz_validation.validate_mrz_country_code("") is False

    parsed = main.parse_td3_mrz(
        [
            "P<ZZZDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
            "J1234567<9ZZZ9001011M3001019<<<<<<<<<<<<<<02",
        ]
    )
    assert parsed["mrz_validation_results"]["issuing_country_valid"] is False
    assert parsed["mrz_validation_results"]["nationality_valid"] is False


def test_mrz_date_sanity_and_expiry_checks():
    from datetime import date
    import mrz_validation

    ref = date(2026, 12, 11)
    valid = mrz_validation.validate_mrz_dates("900101", "300101", reference_date=ref)
    assert valid["dob_iso"] == "1990-01-01"
    assert valid["expiration_iso"] == "2030-01-01"
    assert valid["date_status"] == "VALID"
    assert valid["is_expired"] is False

    expired = mrz_validation.validate_mrz_dates("740812", "120415", reference_date=ref)
    assert expired["is_expired"] is True
    assert expired["date_status"] == "EXPIRED"
    assert expired["dates_syntactically_valid"] is True

    bad_calendar = mrz_validation.validate_mrz_dates("901332", "300101", reference_date=ref)
    assert bad_calendar["dates_syntactically_valid"] is False
    assert bad_calendar["date_status"] == "INVALID"

    # Endpoint flags expired document when flag_expired=true
    png_bytes = _make_png_bytes(1000, 600)
    expired_td1 = (
        "I<UTOD231458907<<<<<<<<<<<<<<<\n"
        "7408122F1204159UTO<<<<<<<<<<<6\n"
        "ERIKSSON<<ANNA<MARIA<<<<<<<<<<\n"
    )
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string", return_value=expired_td1
    ):
        res_flagged = client.post(
            "/api/v1/verify-mrz?flag_expired=true",
            files={"file": ("expired.png", png_bytes, "image/png")},
        )
    assert res_flagged.status_code == 200
    assert res_flagged.json()["date_validation"]["is_expired"] is True
    assert res_flagged.json()["overall_document_integrity"] == "FLAGGED"


def test_composite_check_digit_strict_and_lenient():
    # Valid TD3 except last digit (composite check digit) tampered from 2 -> 9
    tampered_composite = [
        "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
        "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<09",
    ]
    strict_res = main.parse_td3_mrz(tampered_composite, strict_composite=True)
    assert strict_res["mrz_passed"] is False
    assert strict_res["mrz_validation_results"]["mrz_checksum_status"] == "CHECKSUM FAILED"
    assert strict_res["mrz_validation_results"]["composite_checksum"].startswith("FAIL")

    lenient_res = main.parse_td3_mrz(tampered_composite, strict_composite=False)
    assert lenient_res["mrz_passed"] is True

    png_bytes = _make_png_bytes(1000, 600)
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string",
        return_value="\n".join(tampered_composite),
    ):
        res_strict = client.post(
            "/api/v1/verify-mrz?strict_composite=true",
            files={"file": ("tampered.png", png_bytes, "image/png")},
        )
    assert res_strict.status_code == 200
    assert res_strict.json()["mrz_validation_results"]["mrz_checksum_status"] == "CHECKSUM FAILED"
    assert res_strict.json()["overall_document_integrity"] == "FLAGGED"


def test_extract_mrz_lines_handles_merged_and_noisy_borders():
    merged_td3 = (
        "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"
        "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02"
    )
    noisy_ocr = f"XX{merged_td3}\n"
    extracted = main._extract_mrz_lines(noisy_ocr)
    assert len(extracted) == 2
    assert extracted[0] == "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"
    assert extracted[1] == "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02"

    merged_td2 = (
        "I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<"
        "D231458907UTO7408122F1204159<<<<<<<6"
    )
    extracted_td2 = main._extract_mrz_lines(merged_td2)
    assert len(extracted_td2) == 2
    assert len(extracted_td2[0]) == 36
    assert len(extracted_td2[1]) == 36


def test_glare_and_illumination_normalization():
    # Create uneven shadow + small white glare hotspot
    base = np.linspace(60, 220, 600, dtype=np.uint8)[None, :]
    gray = np.repeat(base, 300, axis=0)
    gray[100:120, 200:220] = 255  # small specular glare spot
    norm = main.normalize_illumination_and_glare(gray)
    assert norm.shape == gray.shape
    assert norm.dtype == np.uint8
    # Uniform background should have reduced left-to-right shadow variance
    assert float(np.std(norm[:, :50])) <= float(np.std(gray)) + 20.0


def test_viz_cross_verification_match_and_mismatch():
    img = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    fields = {
        "document_number": "J1234567",
        "date_of_birth": "900101",
        "expiration_date": "300101",
    }

    with patch(
        "main.pytesseract.image_to_string",
        return_value="PASSPORT NO: J1234567\nDOB: 01/01/1990\nEXP: 01/01/2030",
    ):
        res_match = main.cross_verify_mrz_with_viz(img, fields)
    assert res_match["viz_checked"] is True
    assert res_match["document_number_matched"] is True
    assert res_match["dob_matched"] is True
    assert res_match["expiry_matched"] is True
    assert res_match["cross_check_status"] == "MATCH"

    with patch(
        "main.pytesseract.image_to_string",
        return_value="PASSPORT NO: X9999999\nDOB: 05/05/1985",
    ):
        res_mismatch = main.cross_verify_mrz_with_viz(img, fields)
    assert res_mismatch["cross_check_status"] == "MISMATCH"

    png_bytes = _make_png_bytes(1000, 600)
    mrz_ocr = (
        "P<INDDEMO<<NAME<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n"
        "J1234567<9IND9001011M3001019<<<<<<<<<<<<<<02\n"
    )
    viz_ocr = "PASSPORT NO: J1234567\nDOB: 01/01/1990\nEXP: 01/01/2030"
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string", side_effect=[mrz_ocr, viz_ocr]
    ):
        res_ep = client.post(
            "/api/v1/verify-mrz?cross_check_viz=true",
            files={"file": ("passport.png", png_bytes, "image/png")},
        )
    assert res_ep.status_code == 200
    assert res_ep.json()["viz_cross_check"]["cross_check_status"] == "MATCH"


def test_week2_baseline_eval_cases():
    summary = baseline_eval.evaluate_week2_cases()
    assert summary["total_cases"] == 3
    assert summary["accuracy_pct"] == 100.0


def test_image_quality_glare_and_cropped_edges():
    normal = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    cv2.putText(normal, "NORMAL DOC", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    res_normal = main.check_image_quality(normal)
    assert res_normal["has_glare"] is False
    assert res_normal["cropped_edges"] is False

    glare_doc = np.full((600, 1000, 3), 120, dtype=np.uint8)
    cv2.circle(glare_doc, (500, 300), 140, (255, 255, 255), -1)
    res_glare = main.check_image_quality(glare_doc)
    assert res_glare["has_glare"] is True
    assert any("glare" in w.lower() for w in res_glare["warnings"])

    clipped_doc = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    clipped_doc[:4, :] = 0
    clipped_doc[:, :4] = 0
    res_clipped = main.check_image_quality(clipped_doc)
    assert res_clipped["cropped_edges"] is True
    assert any("clipped" in w.lower() for w in res_clipped["warnings"])


def test_non_mrz_baseline_eval_cases():
    summary = baseline_eval.evaluate_non_mrz_cases()
    assert summary["total_cases"] == 3
    assert summary["subtype_accuracy_pct"] == 100.0
    assert summary["id_extraction_accuracy_pct"] == 100.0
    assert summary["date_extraction_accuracy_pct"] == 100.0


def test_validate_non_mrz_id_numbers_by_subtype():
    nat_res = main.validate_non_mrz_id_numbers(["ID98765432"], subtype="national_id")
    assert nat_res["id_format_valid"] is True
    assert nat_res["matched_patterns"][0]["subtype"] == "national_id"

    dl_res = main.validate_non_mrz_id_numbers(["KA0120200012345"], subtype="driver_license")
    assert dl_res["id_format_valid"] is True
    assert dl_res["matched_patterns"][0]["subtype"] == "driver_license"

    visa_res = main.validate_non_mrz_id_numbers(["V12345678"], subtype="visa")
    assert visa_res["id_format_valid"] is True
    assert visa_res["matched_patterns"][0]["subtype"] == "visa"

    bad_res = main.validate_non_mrz_id_numbers(["NOTANID", "123"], subtype="national_id")
    assert bad_res["id_format_valid"] is False
    assert bad_res["matched_patterns"] == []


def test_verify_non_mrz_reports_id_format_valid():
    png_bytes = _make_png_bytes(1000, 700)
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string",
        return_value="DRIVER LICENSE\nDL NO: KA0120200012345",
    ):
        res = client.post(
            "/api/v1/verify-non-mrz?document_subtype=driver_license",
            files={"file": ("dl.png", png_bytes, "image/png")},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["id_format_valid"] is True
    assert body["id_validation"]["matched_patterns"][0]["subtype"] == "driver_license"


def test_document_roi_detection_on_tilted_card_and_fallback():
    scene = np.full((700, 1000, 3), 40, dtype=np.uint8)
    card = np.ones((300, 500, 3), dtype=np.uint8) * 240
    cv2.putText(card, "NATIONAL ID", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    scene[200:500, 250:750] = card
    rot = cv2.getRotationMatrix2D((500, 350), 7.0, 1.0)
    tilted_scene = cv2.warpAffine(scene, rot, (1000, 700), borderValue=(40, 40, 40))

    roi, detected, angle = main.locate_and_deskew_document_roi(tilted_scene)
    assert detected is True
    assert roi.shape[1] >= main.OCR_TARGET_MIN_WIDTH
    assert abs(angle) > 0.0

    blank = np.ones((600, 1000, 3), dtype=np.uint8) * 255
    fallback_roi, detected_blank, angle_blank = main.locate_and_deskew_document_roi(blank)
    assert detected_blank is False
    assert angle_blank == 0.0
    assert fallback_roi.shape[1] >= main.OCR_TARGET_MIN_WIDTH


def test_verify_non_mrz_returns_roi_metadata_and_fallback():
    scene = np.full((700, 1000, 3), 40, dtype=np.uint8)
    scene[180:520, 200:800] = 245
    scene_bytes = cv2.imencode(".png", scene)[1].tobytes()

    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string",
        side_effect=["", "NATIONAL IDENTITY CARD\nID NUMBER: ID98765432"],
    ) as mock_ocr:
        res = client.post(
            "/api/v1/verify-non-mrz",
            files={"file": ("card.png", scene_bytes, "image/png")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["document_roi_detected"] is True
    assert "deskew_angle_deg" in body
    assert mock_ocr.call_count == 2
    assert body["success"] is True


def test_ela_heatmap_and_metadata_editor_detection():
    import base64
    from PIL import PngImagePlugin
    import forensics

    png_bytes = _make_png_bytes(800, 500)
    ela_res = forensics.analyze_error_level_with_heatmap(png_bytes, include_heatmap=True)
    assert "ela_heatmap_base64" in ela_res
    decoded = base64.b64decode(ela_res["ela_heatmap_base64"])
    assert decoded[:4] == b"\x89PNG"

    clean_meta = forensics.inspect_image_metadata(png_bytes)
    assert clean_meta["editor_detected"] is False
    assert clean_meta["metadata_status"] == "CLEAN"

    # Embed a Photoshop Software tag into a PNG and verify detection
    img = Image.new("RGB", (200, 120), color=(255, 255, 255))
    info = PngImagePlugin.PngInfo()
    info.add_text("Software", "Adobe Photoshop CC 2024")
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    edited_meta = forensics.inspect_image_metadata(buf.getvalue())
    assert edited_meta["editor_detected"] is True
    assert edited_meta["metadata_status"] == "SUSPICIOUS METADATA"
    assert "photoshop" in edited_meta["matched_editors"]


def test_face_liveness_check():
    # Sharp textured face-like image should pass liveness
    live_img = np.full((200, 200, 3), 140, dtype=np.uint8)
    rng = np.random.default_rng(42)
    noise = rng.integers(-25, 25, size=(200, 200, 3))
    live_img = np.clip(live_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.circle(live_img, (100, 100), 60, (40, 40, 40), 2)
    live_res = face_utils.check_face_liveness(live_img)
    assert live_res["liveness_passed"] is True
    assert live_res["liveness_status"] == "PASS"

    # Flat uniform image should fail liveness as suspect spoof
    flat_img = np.full((200, 200, 3), 180, dtype=np.uint8)
    spoof_res = face_utils.check_face_liveness(flat_img)
    assert spoof_res["liveness_passed"] is False
    assert spoof_res["liveness_status"] == "SUSPECT SPOOF"


def test_sqlite_audit_log_and_history_endpoint(tmp_path, monkeypatch):
    import audit_log

    db_file = tmp_path / "test_audit.db"
    monkeypatch.setenv("DOCGUARD_AUDIT_DB", str(db_file))

    png_bytes = _make_png_bytes(1000, 700)
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string",
        return_value="NATIONAL ID\nID NUMBER: ID98765432",
    ):
        res = client.post(
            "/api/v1/verify-non-mrz?include_ela_heatmap=true",
            files={"file": ("id.png", png_bytes, "image/png")},
        )
    assert res.status_code == 200
    assert "ela_heatmap_base64" in res.json()["ela_image_forensics"]
    assert res.json()["metadata_forensics"]["metadata_status"] == "CLEAN"

    hist = client.get("/api/v1/history?limit=10")
    assert hist.status_code == 200
    entries = hist.json()["entries"]
    assert len(entries) >= 1
    assert entries[0]["document_mode"] == "non_mrz"
    assert entries[0]["overall_status"] == "PASS"
    assert len(audit_log.fetch_verification_history(db_path=db_file)) >= 1


def test_docker_files_present_and_configured():
    root = Path(__file__).resolve().parent.parent
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    assert "tesseract-ocr" in dockerfile
    assert "uvicorn main:app" in compose
    assert "streamlit run app.py" in compose


def test_non_mrz_subtype_classification():
    import non_mrz_pipeline

    id_res = non_mrz_pipeline.classify_non_mrz_document("NATIONAL IDENTITY CARD\nID NUMBER: ID123456")
    assert id_res["document_subtype"] == "National ID"
    assert id_res["classification_confidence"] >= 0.7

    dl_res = non_mrz_pipeline.classify_non_mrz_document("DRIVING LICENCE\nDL NO: DL998877\nCLASS: B")
    assert dl_res["document_subtype"] == "Driver License"

    visa_res = non_mrz_pipeline.classify_non_mrz_document("VISA TYPE: TOURIST\nNUMBER OF ENTRIES: MULTIPLE")
    assert visa_res["document_subtype"] == "Visa"

    gen_res = non_mrz_pipeline.classify_non_mrz_document("SOME RANDOM TEXT")
    assert gen_res["document_subtype"] == "Generic Document"


def test_non_mrz_structured_extraction_and_date_validation():
    from datetime import date
    import non_mrz_pipeline

    sample = (
        "NATIONAL IDENTITY CARD\n"
        "NAME: DEMO USER\n"
        "ID NUMBER: ID98765432\n"
        "DOB: 01/01/1990\n"
        "ISSUE DATE: 15/01/2020\n"
        "EXPIRY: 15/01/2030\n"
    )
    fields = non_mrz_pipeline.extract_structured_non_mrz_fields(sample)
    assert fields["full_name"] == "DEMO USER"
    assert fields["document_number"] == "ID98765432"
    assert fields["date_of_birth"] == "01/01/1990"
    assert fields["issue_date"] == "15/01/2020"
    assert fields["expiration_date"] == "15/01/2030"

    ref = date(2026, 12, 11)
    dval = non_mrz_pipeline.validate_non_mrz_dates(fields, reference_date=ref)
    assert dval["dob_iso"] == "1990-01-01"
    assert dval["issue_date_iso"] == "2020-01-15"
    assert dval["expiration_iso"] == "2030-01-15"
    assert dval["date_status"] == "VALID"
    assert dval["is_expired"] is False

    expired_fields = dict(fields, expiration_date="01/01/2022")
    dval_exp = non_mrz_pipeline.validate_non_mrz_dates(expired_fields, reference_date=ref)
    assert dval_exp["is_expired"] is True
    assert dval_exp["date_status"] == "EXPIRED"


def test_non_mrz_ocr_confidence_and_endpoint():
    import non_mrz_pipeline

    img = np.ones((200, 400), dtype=np.uint8) * 255
    fake_dict = {"text": ["NATIONAL", "ID", " ", "12345"], "conf": [92, 85, -1, 45]}
    with patch("non_mrz_pipeline.pytesseract.image_to_data", return_value=fake_dict):
        conf = non_mrz_pipeline.compute_ocr_confidence(img, config="--psm 6")
    assert conf["available"] is True
    assert conf["word_count"] == 3
    assert conf["mean_confidence"] == 74.0
    assert conf["low_confidence"] is False

    png_bytes = _make_png_bytes(1000, 700)
    mock_ocr = "DRIVER LICENSE\nNAME: ALEX DOE\nDL NO: DL554433\nDOB: 10/05/1992\nEXPIRY: 10/05/2020"
    with patch.object(main, "TESSERACT_PATH", "mocked-tesseract"), patch(
        "main.pytesseract.image_to_string", return_value=mock_ocr
    ), patch("non_mrz_pipeline.pytesseract.image_to_data", return_value=fake_dict):
        res = client.post(
            "/api/v1/verify-non-mrz?flag_expired=true",
            files={"file": ("dl.png", png_bytes, "image/png")},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["document_subtype"] == "Driver License"
    assert body["structured_fields"]["document_number"] == "DL554433"
    assert body["date_validation"]["is_expired"] is True
    assert body["ocr_confidence"]["mean_confidence"] == 74.0
    assert body["overall_document_integrity"] == "FLAGGED"

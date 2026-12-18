import base64
import csv
import io
import json
import os

import cv2
import numpy as np
import requests
import streamlit as st
from deepface import DeepFace
from PIL import Image

from face_utils import compare_document_face

st.set_page_config(
    page_title="Document Verification Dashboard",
    layout="wide",
)

st.title("Passport and Identity Document Verification")
st.markdown(
    "Offline MRZ passport validation, non-MRZ document checks, image forensics, liveness/face matching, and audit history."
)
st.markdown("---")

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")

tab_verify, tab_history = st.tabs(["Document Verification", "Audit History"])

with tab_verify:
    doc_mode = st.radio(
        "Document Type",
        options=["Passport (MRZ)", "Non-MRZ Document"],
        horizontal=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Step 1: Upload Document Image")
        uploaded_doc = st.file_uploader(
            "Choose Document Image (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_doc:
            doc_image = Image.open(uploaded_doc)
            st.image(doc_image, caption="Uploaded Document", use_container_width=True)

    with col2:
        st.subheader("Step 2: Face Comparison (Optional)")
        face_source = st.radio(
            "Reference Face Source",
            options=["None", "Webcam", "Upload Photo"],
            horizontal=True,
        )
        comparison_bytes = None

        if face_source == "Webcam":
            camera_image = st.camera_input("Capture Photo")
            if camera_image:
                comparison_bytes = camera_image.getvalue()
        elif face_source == "Upload Photo":
            uploaded_face = st.file_uploader(
                "Choose Reference Face Image (JPG/PNG)",
                type=["jpg", "jpeg", "png"],
                key="face_uploader",
            )
            if uploaded_face:
                face_img = Image.open(uploaded_face)
                st.image(face_img, caption="Reference Face", use_container_width=True)
                uploaded_face.seek(0)
                comparison_bytes = uploaded_face.read()

    st.markdown("---")

    if st.button("Run Verification"):
        if not uploaded_doc:
            st.error("Please upload a document image to proceed.")
        else:
            endpoint = (
                f"{API_BASE_URL}/api/v1/verify-mrz?cross_check_viz=true&include_ela_heatmap=true"
                if doc_mode == "Passport (MRZ)"
                else f"{API_BASE_URL}/api/v1/verify-non-mrz?include_ela_heatmap=true"
            )

            with st.spinner("Running document checks..."):
                uploaded_doc.seek(0)
                raw_doc_bytes = uploaded_doc.read()
                files = {"file": (uploaded_doc.name, raw_doc_bytes, uploaded_doc.type)}

                try:
                    response = requests.post(endpoint, files=files, timeout=30)
                    if response.status_code >= 400:
                        detail = response.json().get("detail", response.text)
                        st.error(f"API Error ({response.status_code}): {detail}")
                        st.stop()
                    api_result = response.json()
                except requests.exceptions.RequestException:
                    st.error(
                        f"Cannot connect to API server at {API_BASE_URL}. "
                        "Start the backend with: uvicorn main:app --reload"
                    )
                    st.stop()

                st.subheader("Verification Results")
                m1, m2, m3, m4 = st.columns(4)

                ela_info = api_result.get("ela_image_forensics", {})
                meta_info = api_result.get("metadata_forensics", {})
                ela_status = ela_info.get("ela_status", "N/A")
                meta_status = meta_info.get("metadata_status", "N/A")
                quality_status = api_result.get("image_quality", {}).get("quality_status", "N/A")
                overall = api_result.get("overall_document_integrity", "FAILED")

                if doc_mode == "Passport (MRZ)":
                    mrz_status = api_result.get("mrz_validation_results", {}).get(
                        "mrz_checksum_status", "EXTRACTION FAILED"
                    )
                    m1.metric("MRZ Checksum", mrz_status)
                else:
                    line_count = api_result.get("extracted_fields", {}).get("line_count", 0)
                    m1.metric("OCR Lines Extracted", line_count)

                m2.metric("ELA Compression", ela_status)
                m3.metric("Metadata Check", meta_status)
                m4.metric("Overall Status", f"{overall} (Quality: {quality_status})")

                if doc_mode == "Passport (MRZ)" and api_result.get("mrz_validation_results"):
                    mrz_val = api_result["mrz_validation_results"]
                    date_val = api_result.get("date_validation", {})
                    viz_val = api_result.get("viz_cross_check", {})

                    w1, w2, w3 = st.columns(3)
                    country_ok = (
                        mrz_val.get("issuing_country_valid", False)
                        and mrz_val.get("nationality_valid", False)
                    )
                    w1.metric("ISO Country Codes", "VALID" if country_ok else "CHECK CODE")
                    w2.metric(
                        "Expiry Status",
                        date_val.get("date_status", "N/A"),
                        delta=date_val.get("expiration_iso"),
                    )
                    w3.metric("VIZ Cross-Check", viz_val.get("cross_check_status", "N/A"))

                    for warn in date_val.get("warnings", []):
                        st.warning(warn)

                for warn in meta_info.get("warnings", []):
                    st.warning(warn)

                if doc_mode != "Passport (MRZ)":
                    subtype = api_result.get(
                        "document_subtype",
                        api_result.get("extracted_fields", {}).get("document_subtype", "generic"),
                    )
                    ocr_conf_raw = api_result.get("ocr_confidence")
                    ocr_conf = (
                        ocr_conf_raw.get("mean_confidence")
                        if isinstance(ocr_conf_raw, dict)
                        else ocr_conf_raw
                    )
                    non_mrz_date_val = api_result.get("date_validation", {})
                    id_valid = api_result.get("id_format_valid")

                    n1, n2, n3 = st.columns(3)
                    n1.metric("Document Subtype", str(subtype).replace("_", " ").title())
                    n2.metric(
                        "OCR Confidence",
                        f"{float(ocr_conf):.1f}%" if ocr_conf is not None else "N/A",
                    )
                    n3.metric(
                        "ID / Date Status",
                        non_mrz_date_val.get(
                            "date_status",
                            "VALID" if id_valid else ("INVALID" if id_valid is False else "N/A"),
                        ),
                    )

                    if ocr_conf is not None and float(ocr_conf) < 60.0:
                        st.warning(
                            f"Low OCR confidence ({float(ocr_conf):.1f}% < 60.0%). "
                            "Consider uploading a sharper, glare-free photo."
                        )

                    for warn in non_mrz_date_val.get("warnings", []):
                        st.warning(warn)

                    structured = api_result.get("structured_fields")
                    if structured:
                        st.subheader("Structured Fields")
                        st.json(structured)

                for q_warn in api_result.get("image_quality", {}).get("warnings", []):
                    st.warning(q_warn)

                heatmap_b64 = ela_info.get("ela_heatmap_base64")
                if heatmap_b64:
                    with st.expander("ELA Forensics Heatmap"):
                        heatmap_bytes = base64.b64decode(heatmap_b64)
                        st.image(
                            Image.open(io.BytesIO(heatmap_bytes)),
                            caption="Error Level Analysis (ELA) Difference Map",
                            use_container_width=True,
                        )

                if api_result.get("extracted_fields"):
                    st.subheader("Extracted Fields")
                    st.json(api_result["extracted_fields"])

                with st.expander("View Full JSON Response"):
                    st.json(api_result)

                if comparison_bytes:
                    st.markdown("---")
                    st.subheader("Face Comparison and Liveness Result (ArcFace)")

                    doc_bgr = cv2.imdecode(np.frombuffer(raw_doc_bytes, np.uint8), cv2.IMREAD_COLOR)
                    cam_bgr = cv2.imdecode(np.frombuffer(comparison_bytes, np.uint8), cv2.IMREAD_COLOR)

                    if doc_bgr is None or cam_bgr is None:
                        st.error("Could not decode one of the images. Please upload valid JPG or PNG files.")
                    else:
                        try:
                            face_result = compare_document_face(
                                doc_bgr,
                                cam_bgr,
                                verify_fn=DeepFace.verify,
                            )
                            liveness = face_result.get("liveness", {})
                            if liveness:
                                l1, l2 = st.columns(2)
                                l1.metric("Liveness Check", liveness.get("liveness_status", "N/A"))
                                l2.metric("Liveness Score", liveness.get("liveness_score", 0.0))
                                if not liveness.get("liveness_passed", True):
                                    st.warning(liveness.get("reason", "Liveness check flagged."))

                            if not face_result["face_found"]:
                                st.warning(face_result["message"])
                            else:
                                cropped_rgb = cv2.cvtColor(
                                    face_result["cropped_face"], cv2.COLOR_BGR2RGB
                                )
                                st.image(
                                    cropped_rgb,
                                    caption="Cropped Document Portrait",
                                    width=200,
                                )
                                if face_result["matched"]:
                                    st.success(face_result["message"])
                                else:
                                    st.error(face_result["message"])
                        except Exception as exc:
                            st.error(f"Face matching error: {exc}")

with tab_history:
    st.subheader("Local Verification Audit History")
    limit = st.slider("Records to load", min_value=10, max_value=200, value=50, step=10)

    try:
        hist_resp = requests.get(f"{API_BASE_URL}/api/v1/history?limit={limit}", timeout=10)
        if hist_resp.status_code == 200:
            entries = hist_resp.json().get("entries", [])
            if not entries:
                st.info("No verification records logged yet.")
            else:
                table_rows = [
                    {
                        "id": e["id"],
                        "created_at": e["created_at"],
                        "document_mode": e["document_mode"],
                        "mrz_format": e.get("mrz_format") or "-",
                        "overall_status": e["overall_status"],
                        "document_sha256": e["document_sha256"][:16] + "...",
                    }
                    for e in entries
                ]
                st.dataframe(table_rows, use_container_width=True)

                csv_buf = io.StringIO()
                writer = csv.DictWriter(
                    csv_buf,
                    fieldnames=[
                        "id",
                        "created_at",
                        "document_mode",
                        "mrz_format",
                        "overall_status",
                        "document_sha256",
                    ],
                )
                writer.writeheader()
                for e in entries:
                    writer.writerow(
                        {
                            "id": e["id"],
                            "created_at": e["created_at"],
                            "document_mode": e["document_mode"],
                            "mrz_format": e.get("mrz_format") or "",
                            "overall_status": e["overall_status"],
                            "document_sha256": e["document_sha256"],
                        }
                    )

                d1, d2 = st.columns(2)
                d1.download_button(
                    "Download CSV",
                    data=csv_buf.getvalue(),
                    file_name="verification_history.csv",
                    mime="text/csv",
                )
                d2.download_button(
                    "Download JSON",
                    data=json.dumps(entries, indent=2),
                    file_name="verification_history.json",
                    mime="application/json",
                )
        else:
            st.error(f"Could not fetch audit history ({hist_resp.status_code}).")
    except requests.exceptions.RequestException:
        st.warning("Start the FastAPI backend to view local SQLite audit history.")

"""Offline OpenCV portrait detection and cropping helpers for identity documents."""

import os
from typing import Callable, Optional

import cv2
import numpy as np

PRIMARY_CASCADE_NAME = "haarcascade_frontalface_default.xml"
SECONDARY_CASCADE_NAME = "haarcascade_frontalface_alt2.xml"
NO_FACE_MESSAGE = (
    "No face detected on the uploaded document. "
    "Please upload a clearer, upright photo showing the holder portrait."
)


def _load_cascade(filename: str) -> Optional[cv2.CascadeClassifier]:
    """Load an OpenCV Haar cascade XML file if present and valid."""
    cascade_dir = getattr(cv2.data, "haarcascades", "")
    cascade_path = os.path.join(cascade_dir, filename)
    if not cascade_path or not os.path.isfile(cascade_path):
        return None
    classifier = cv2.CascadeClassifier(cascade_path)
    return None if classifier.empty() else classifier


def _detect_boxes(
    classifier: Optional[cv2.CascadeClassifier],
    gray: np.ndarray,
    min_neighbors: int,
    min_size: tuple[int, int],
) -> list[tuple[int, int, int, int]]:
    if classifier is None:
        return []
    raw = classifier.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )
    if raw is None or len(raw) == 0:
        return []
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in raw]


def _apply_portrait_padding(
    bbox: tuple[int, int, int, int], img_width: int, img_height: int
) -> tuple[int, int, int, int]:
    """Expand a tight face box into a passport-style portrait crop clamped to image bounds."""
    x, y, fw, fh = bbox
    pad_x = int(fw * 0.25)
    pad_top = int(fh * 0.35)
    pad_bottom = int(fh * 0.25)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_top)
    x2 = min(img_width, x + fw + pad_x)
    y2 = min(img_height, y + fh + pad_bottom)
    return x1, y1, x2, y2


def crop_document_face(image_bgr: np.ndarray) -> dict:
    """Detect and crop the primary holder portrait from a document BGR image."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Uploaded document image is empty.")

    height, width = image_bgr.shape[:2]
    gray = (
        image_bgr.copy()
        if image_bgr.ndim == 2
        else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    )
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_gray = clahe.apply(gray)

    min_face_px = max(28, int(min(height, width) * 0.05))
    min_size = (min_face_px, min_face_px)

    primary = _load_cascade(PRIMARY_CASCADE_NAME)
    secondary = _load_cascade(SECONDARY_CASCADE_NAME)

    detector_used: Optional[str] = None
    candidates = _detect_boxes(primary, enhanced_gray, min_neighbors=5, min_size=min_size)
    if candidates:
        detector_used = PRIMARY_CASCADE_NAME
    else:
        candidates = _detect_boxes(
            secondary, enhanced_gray, min_neighbors=4, min_size=min_size
        )
        if candidates:
            detector_used = SECONDARY_CASCADE_NAME

    # Fallback pass for low-resolution thumbnails: upscale 2x and relax minNeighbors
    if not candidates and max(height, width) < 800 and primary is not None:
        upscaled = cv2.resize(
            enhanced_gray, (width * 2, height * 2), interpolation=cv2.INTER_CUBIC
        )
        scaled_boxes = _detect_boxes(
            primary,
            upscaled,
            min_neighbors=3,
            min_size=(min_face_px * 2, min_face_px * 2),
        )
        if scaled_boxes:
            candidates = [(x // 2, y // 2, w // 2, h // 2) for (x, y, w, h) in scaled_boxes]
            detector_used = f"{PRIMARY_CASCADE_NAME} (upscaled)"

    if not candidates:
        return {
            "face_found": False,
            "cropped_face": None,
            "bbox": None,
            "padded_bbox": None,
            "detector": None,
            "message": NO_FACE_MESSAGE,
        }

    # Choose the largest detected face box to avoid small watermark/hologram portraits
    best_bbox = max(candidates, key=lambda box: box[2] * box[3])
    x1, y1, x2, y2 = _apply_portrait_padding(best_bbox, width, height)
    cropped = image_bgr[y1:y2, x1:x2]

    if cropped.size == 0:
        return {
            "face_found": False,
            "cropped_face": None,
            "bbox": None,
            "padded_bbox": None,
            "detector": None,
            "message": NO_FACE_MESSAGE,
        }

    return {
        "face_found": True,
        "cropped_face": cropped,
        "bbox": best_bbox,
        "padded_bbox": (x1, y1, x2, y2),
        "detector": detector_used,
        "message": "Holder portrait detected and cropped.",
    }


def check_face_liveness(face_bgr: np.ndarray) -> dict:
    """Lightweight offline liveness heuristic using sharpness and micro-texture variance."""
    if face_bgr is None or face_bgr.size == 0:
        return {
            "liveness_passed": False,
            "liveness_score": 0.0,
            "liveness_status": "SUSPECT SPOOF",
            "reason": "Empty face image provided.",
        }

    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (160, 160))
    lap_var = float(cv2.Laplacian(resized, cv2.CV_64F).var())

    # High-pass micro-texture energy helps separate flat/blurry screen replays from live captures
    blur_low = cv2.GaussianBlur(resized, (5, 5), 0)
    high_freq_std = float(np.std(resized.astype(np.float32) - blur_low.astype(np.float32)))

    # Normalize combined score into [0, 1]
    sharp_norm = min(1.0, lap_var / 120.0)
    texture_norm = min(1.0, high_freq_std / 12.0)
    liveness_score = round(0.55 * sharp_norm + 0.45 * texture_norm, 3)

    liveness_passed = lap_var >= 25.0 and high_freq_std >= 2.5
    reason = (
        "Live facial texture and sharpness within expected range."
        if liveness_passed
        else "Low micro-texture or sharpness; possible printed photo or screen replay."
    )
    return {
        "liveness_passed": liveness_passed,
        "liveness_score": liveness_score,
        "liveness_status": "PASS" if liveness_passed else "SUSPECT SPOOF",
        "reason": reason,
    }


def compare_document_face(
    doc_bgr: np.ndarray,
    cam_bgr: np.ndarray,
    verify_fn: Optional[Callable[..., dict]] = None,
    threshold: float = 0.65,
) -> dict:
    """Crop the document portrait first, check liveness, then compare via ArcFace."""
    liveness = check_face_liveness(cam_bgr)
    crop_result = crop_document_face(doc_bgr)
    if not crop_result["face_found"] or crop_result["cropped_face"] is None:
        return {
            "success": False,
            "face_found": False,
            "matched": False,
            "distance": None,
            "cropped_face": None,
            "bbox": None,
            "padded_bbox": None,
            "liveness": liveness,
            "message": crop_result["message"],
        }

    if verify_fn is None:
        from deepface import DeepFace

        verify_fn = DeepFace.verify

    doc_face_rgb = cv2.cvtColor(crop_result["cropped_face"], cv2.COLOR_BGR2RGB)
    cam_rgb = cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2RGB)

    result = verify_fn(
        img1_path=doc_face_rgb,
        img2_path=cam_rgb,
        model_name="ArcFace",
        detector_backend="opencv",
        enforce_detection=False,
        distance_metric="cosine",
    )

    is_verified = bool(result.get("verified", False))
    distance = round(float(result.get("distance", 1.0)), 4)
    matched = is_verified and distance < threshold

    return {
        "success": True,
        "face_found": True,
        "matched": matched,
        "distance": distance,
        "cropped_face": crop_result["cropped_face"],
        "bbox": crop_result["bbox"],
        "padded_bbox": crop_result["padded_bbox"],
        "liveness": liveness,
        "message": (
            f"Face match confirmed (cosine distance: {distance})"
            if matched
            else f"Face mismatch (cosine distance: {distance})"
        ),
    }

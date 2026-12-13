"""Offline image forensics: ELA heatmap generation and EXIF/PNG editor metadata inspection."""

import base64
import io
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageEnhance

KNOWN_EDITOR_SIGNATURES = (
    "photoshop",
    "adobe",
    "gimp",
    "canva",
    "lightroom",
    "illustrator",
    "paint.net",
    "pixlr",
    "snapseed",
    "picsart",
    "affinity",
)


def encode_ela_heatmap_base64(ela_image: Image.Image) -> str:
    """Encode an enhanced ELA PIL image as a base64 PNG string."""
    buf = io.BytesIO()
    ela_image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def analyze_error_level_with_heatmap(
    image_bytes: bytes,
    *,
    quality: int = 95,
    include_heatmap: bool = False,
) -> dict[str, Any]:
    """Run Error Level Analysis (ELA) and optionally return a base64 PNG heatmap."""
    original = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    buffer = io.BytesIO()
    original.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    resaved = Image.open(buffer)

    ela_image = ImageChops.difference(original, resaved)
    extrema = ela_image.getextrema()
    max_diff = max(ex[1] for ex in extrema) or 1

    scale = 255.0 / max_diff
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)

    ela_np = np.array(ela_image)
    mean_ela_score = float(np.mean(ela_np))
    max_ela_score = float(np.max(ela_np))
    std_ela_score = float(np.std(ela_np))
    is_tampered = mean_ela_score > 35.0 or std_ela_score > 40.0

    result: dict[str, Any] = {
        "mean_error_score": round(mean_ela_score, 2),
        "max_error_score": round(max_ela_score, 2),
        "variance_score": round(std_ela_score, 2),
        "ela_tamper_detected": is_tampered,
        "ela_status": "POSSIBLE ALTERATION" if is_tampered else "NORMAL",
    }
    if include_heatmap:
        result["ela_heatmap_base64"] = encode_ela_heatmap_base64(ela_image)
    return result


def inspect_image_metadata(image_bytes: bytes) -> dict[str, Any]:
    """Inspect EXIF and PNG text metadata for editing software signatures."""
    img = Image.open(io.BytesIO(image_bytes))
    software_candidates: list[str] = []

    exif = img.getexif()
    if exif:
        # 305: Software, 11: ProcessingSoftware
        for tag_id in (305, 11):
            val = exif.get(tag_id)
            if val:
                software_candidates.append(str(val))

    for key in ("Software", "software", "Creator", "Producer", "XML:com.adobe.xmp"):
        val = img.info.get(key)
        if val:
            software_candidates.append(str(val))

    combined = " | ".join(software_candidates).strip()
    lowered = combined.lower()
    matched_editors = [sig for sig in KNOWN_EDITOR_SIGNATURES if sig in lowered]
    editor_detected = len(matched_editors) > 0

    warnings: list[str] = []
    if editor_detected:
        warnings.append(
            f"Image metadata references editing software ({', '.join(matched_editors)})."
        )

    return {
        "software_tag": combined or None,
        "matched_editors": matched_editors,
        "editor_detected": editor_detected,
        "metadata_status": "SUSPICIOUS METADATA" if editor_detected else "CLEAN",
        "warnings": warnings,
    }

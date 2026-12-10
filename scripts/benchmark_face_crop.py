"""Benchmark ArcFace cosine distance before vs after cropping the document holder portrait."""

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from face_utils import crop_document_face  # noqa: E402


def run_benchmark(doc_path: str, ref_path: str) -> int:
    doc_bgr = cv2.imread(doc_path)
    ref_bgr = cv2.imread(ref_path)
    if doc_bgr is None:
        print(f"Could not read document image: {doc_path}")
        return 1
    if ref_bgr is None:
        print(f"Could not read reference image: {ref_path}")
        return 1

    t0 = time.perf_counter()
    crop_res = crop_document_face(doc_bgr)
    crop_ms = (time.perf_counter() - t0) * 1000.0

    if not crop_res["face_found"] or crop_res["cropped_face"] is None:
        print(f"Crop failed ({crop_ms:.1f}ms): {crop_res['message']}")
        return 0

    print(
        f"Cropped portrait bbox={crop_res['bbox']} padded={crop_res['padded_bbox']} "
        f"using {crop_res['detector']} in {crop_ms:.1f}ms"
    )

    try:
        from deepface import DeepFace
    except ImportError:
        print("DeepFace is not installed in this environment. Install requirements.txt for ArcFace metrics.")
        return 0

    doc_rgb = cv2.cvtColor(doc_bgr, cv2.COLOR_BGR2RGB)
    cropped_rgb = cv2.cvtColor(crop_res["cropped_face"], cv2.COLOR_BGR2RGB)
    ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)

    t0 = time.perf_counter()
    before = DeepFace.verify(
        img1_path=doc_rgb,
        img2_path=ref_rgb,
        model_name="ArcFace",
        detector_backend="opencv",
        enforce_detection=False,
        distance_metric="cosine",
    )
    before_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    after = DeepFace.verify(
        img1_path=cropped_rgb,
        img2_path=ref_rgb,
        model_name="ArcFace",
        detector_backend="opencv",
        enforce_detection=False,
        distance_metric="cosine",
    )
    after_ms = (time.perf_counter() - t0) * 1000.0

    before_dist = float(before.get("distance", 1.0))
    after_dist = float(after.get("distance", 1.0))
    print(
        f"Before crop: distance={before_dist:.4f} verified={before.get('verified')} ({before_ms:.1f}ms)"
    )
    print(
        f"After crop : distance={after_dist:.4f} verified={after.get('verified')} ({after_ms:.1f}ms)"
    )
    print(f"Distance delta (after - before): {after_dist - before_dist:+.4f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc", help="Path to uploaded passport/ID image")
    parser.add_argument("--ref", help="Path to reference selfie image")
    args = parser.parse_args()

    if not args.doc or not args.ref:
        print("Usage: python scripts/benchmark_face_crop.py --doc <document_image> --ref <selfie_image>")
        return 0

    return run_benchmark(args.doc, args.ref)


if __name__ == "__main__":
    sys.exit(main())

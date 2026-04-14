"""
inference.py
------------
Inference pipeline for Bangladeshi Taka Note Detection.
Loads the trained YOLOv8 model (Phase-1 weights: best.pt) and runs
object detection on a single image, returning detected denomination names,
confidence scores, and bounding box coordinates.
"""

import io
import os
import logging
from pathlib import Path
from typing import List, Dict, Any

from PIL import Image
from ultralytics import YOLO

# ── Logging ──────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Model path (relative to project root) ────────────────────────────────────
MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/best.pt"))

# ── Class names (Phase-1 denomination labels) ─────────────────────────────────
# These match the training YAML produced in Phase-1.
# Order must match the integer indices used during training.
DEFAULT_CLASS_NAMES = [
    "taka_2",
    "taka_5",
    "taka_10",
    "taka_20",
    "taka_50",
    "taka_100",
    "taka_200",
    "taka_500",
    "taka_1000",
    "coin_2t",
    "coin_5t",
]

# ── Singleton model loader ────────────────────────────────────────────────────
_model: YOLO | None = None


def load_model() -> YOLO:
    """
    Load the YOLOv8 model once and cache it.
    Raises FileNotFoundError if best.pt is missing.
    """
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{MODEL_PATH}'. "
                "Copy your Phase-1 best.pt into the model/ directory."
            )
        logger.info(f"Loading model from {MODEL_PATH}")
        _model = YOLO(str(MODEL_PATH))
        logger.info("Model loaded successfully.")
    return _model


def run_inference(
    image_bytes: bytes,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> List[Dict[str, Any]]:
    """
    Run YOLOv8 object detection on raw image bytes.

    Parameters
    ----------
    image_bytes    : Raw bytes of a JPEG or PNG image.
    conf_threshold : Minimum confidence score to keep a detection (0–1).
    iou_threshold  : IoU threshold for Non-Maximum Suppression (0–1).

    Returns
    -------
    List of dicts, each containing:
        - "class"      : Denomination label string (e.g. "taka_100")
        - "confidence" : Float, rounded to 4 decimal places
        - "bbox"       : [x1, y1, x2, y2] in pixel coordinates (xyxy format)
    """
    model = load_model()

    # Decode bytes → PIL Image
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Run inference
    results = model(
        image,
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False,
    )[0]

    # Build response list
    detections: List[Dict[str, Any]] = []
    for box in results.boxes:
        class_id = int(box.cls[0])
        # Use model's built-in names if available, else fall back to defaults
        class_name = (
            results.names.get(class_id, DEFAULT_CLASS_NAMES[class_id])
            if results.names
            else DEFAULT_CLASS_NAMES[class_id]
        )
        detections.append(
            {
                "class": class_name,
                "confidence": round(float(box.conf[0]), 4),
                "bbox": [round(float(v), 2) for v in box.xyxy[0].tolist()],
                # bbox format: [x_min, y_min, x_max, y_max]
            }
        )

    logger.info(f"Inference complete — {len(detections)} detection(s) found.")
    return detections


# ── Quick standalone test ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python inference.py <path_to_image>")
        sys.exit(1)

    img_path = sys.argv[1]
    with open(img_path, "rb") as f:
        raw = f.read()

    preds = run_inference(raw)
    if not preds:
        print("No denominations detected.")
    else:
        print(f"{'Class':<15} {'Confidence':>10}  {'BBox (x1,y1,x2,y2)'}")
        print("-" * 65)
        for p in preds:
            bb = ", ".join(f"{v:.1f}" for v in p["bbox"])
            print(f"{p['class']:<15} {p['confidence']:>10.4f}  [{bb}]")

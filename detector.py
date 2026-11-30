"""
Computer-vision defect detection and cropping.

Modes:
1. YOLO mode: Uses a custom-trained model specified by YOLO_WEIGHTS.
2. Manifest fallback: Uses the bounding box provided by manifest.json.
3. Full-frame fallback: Uses the complete image if no box is provided.
"""

import os
import math

from dataclasses import dataclass
from pathlib import Path

from PIL import Image


_YOLO = None
_YOLO_PATH = None


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    bbox: tuple[int, int, int, int]

    # yolo, manifest_bbox or full_frame
    source: str = "full_frame"


def _normalise_bbox(bbox, image: Image.Image):
    """
    Validate bounding-box coordinates and clamp them
    to the image boundaries.
    """

    if bbox is None:
        raise ValueError("Bounding box cannot be None.")

    try:
        values = list(bbox)
    except TypeError as exc:
        raise ValueError("Bounding box must contain four coordinates.") from exc

    if len(values) != 4:
        raise ValueError(
            "Bounding box must contain x0, y0, x1, y1."
        )

    try:
        x0, y0, x1, y1 = [float(v) for v in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("Bounding-box coordinates must be numeric.") from exc

    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        raise ValueError("Bounding-box coordinates must be finite.")

    # Round outward to avoid accidentally removing edge pixels.
    x0 = math.floor(x0)
    y0 = math.floor(y0)
    x1 = math.ceil(x1)
    y1 = math.ceil(y1)

    # Clamp coordinates within the image.
    x0 = max(0, min(image.width, x0))
    y0 = max(0, min(image.height, y0))
    x1 = max(0, min(image.width, x1))
    y1 = max(0, min(image.height, y1))

    if x1 <= x0 or y1 <= y0:
        raise ValueError(
            f"Invalid bounding box after clipping: {(x0, y0, x1, y1)}"
        )

    return x0, y0, x1, y1


def _yolo():
    """Load and cache the configured custom YOLO model."""

    global _YOLO, _YOLO_PATH

    weights = os.getenv("YOLO_WEIGHTS", "").strip()

    # No trained model configured: use fallback mode.
    if not weights:
        return None

    weights_path = Path(weights).expanduser()

    if not weights_path.is_file():
        raise FileNotFoundError(
            f"YOLO weights not found: {weights_path}"
        )

    if _YOLO is not None and _YOLO_PATH == weights_path:
        return _YOLO

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "YOLO_WEIGHTS is configured, but Ultralytics is not installed. "
            "Run: pip install 'ultralytics>=8.3'"
        ) from exc

    _YOLO = YOLO(str(weights_path))
    _YOLO_PATH = weights_path

    return _YOLO


def _fallback_detection(image, fallback_bbox=None):
    """Create an explicitly labelled fallback detection."""

    if fallback_bbox is not None:

        bbox = _normalise_bbox(fallback_bbox, image)

        return Detection(
            label="manifest_bbox",
            score=0.0,
            bbox=bbox,
            source="manifest_bbox",
        )

    return Detection(
        label="full_frame",
        score=0.0,
        bbox=(0, 0, image.width, image.height),
        source="full_frame",
    )


def detect(
    image: Image.Image,
    fallback_bbox=None,
    conf: float | None = None,
    imgsz: int | None = None,
) -> list[Detection]:
    """
    Detect defect regions.

    If custom YOLO weights are available, use YOLO predictions.
    Otherwise use the supplied manifest bounding box or full frame.
    """

    if image.width <= 0 or image.height <= 0:
        raise ValueError("Input image has invalid dimensions.")

    model = _yolo()

    if model is not None:

        threshold = float(
            conf if conf is not None
            else os.getenv("YOLO_CONF", "0.25")
        )

        image_size = int(
            imgsz if imgsz is not None
            else os.getenv("YOLO_IMGSZ", "640")
        )

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("YOLO confidence must be between 0 and 1.")

        if image_size < 32:
            raise ValueError("YOLO image size must be at least 32.")

        results = model.predict(
            source=image.convert("RGB"),
            conf=threshold,
            imgsz=image_size,
            verbose=False,
        )

        detections = []

        if results:

            result = results[0]
            boxes = result.boxes

            if boxes is not None:

                for box in boxes:

                    try:
                        class_id = int(box.cls.item())
                        score = float(box.conf.item())

                        raw_bbox = box.xyxy[0].tolist()

                        bbox = _normalise_bbox(raw_bbox, image)

                        names = result.names

                        if isinstance(names, dict):
                            label = names.get(
                                class_id,
                                str(class_id)
                            )
                        else:
                            label = (
                                names[class_id]
                                if class_id < len(names)
                                else str(class_id)
                            )

                        if not math.isfinite(score):
                            continue

                        detections.append(
                            Detection(
                                label=str(label),
                                score=score,
                                bbox=bbox,
                                source="yolo",
                            )
                        )

                    except (ValueError, TypeError, IndexError):
                        # Skip invalid model predictions.
                        continue

        if detections:
            return sorted(
                detections,
                key=lambda item: item.score,
                reverse=True
            )

    # No usable YOLO prediction: use the supplied fallback.
    return [
        _fallback_detection(
            image,
            fallback_bbox=fallback_bbox
        )
    ]


def crop_to_defect(
    image: Image.Image,
    det: Detection,
    margin: float = 0.08,
) -> Image.Image:
    """
    Crop the detected region with a configurable margin.

    Margin 0.08 means approximately 8% additional width
    and height around the bounding box.
    """

    if not 0.0 <= margin <= 1.0:
        raise ValueError("Crop margin must be between 0 and 1.")

    x0, y0, x1, y1 = _normalise_bbox(
        det.bbox,
        image
    )

    box_width = x1 - x0
    box_height = y1 - y0

    margin_x = math.ceil(box_width * margin)
    margin_y = math.ceil(box_height * margin)

    left = max(0, x0 - margin_x)
    top = max(0, y0 - margin_y)

    right = min(
        image.width,
        x1 + margin_x
    )

    bottom = min(
        image.height,
        y1 + margin_y
    )

    if right <= left or bottom <= top:
        raise ValueError("Generated crop has invalid dimensions.")

    crop = image.crop(
        (left, top, right, bottom)
    )

    if crop.width == 0 or crop.height == 0:
        raise ValueError("Empty crop generated.")

    return crop